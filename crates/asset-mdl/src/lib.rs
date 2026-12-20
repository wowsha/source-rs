//! StudioMDL reader for static props (MDL + VVD + VTX), LOD0 only.
//!
//! Format sources, in trust order: shipped HL2 bytes, the Source SDK 2013
//! headers (`public/studio.h`, `public/optimize.h` — note the SDK ships the
//! VTX layout as `optimize.h`, there is no `optimized_model.h`), and
//! noclip.website `Studio.ts`. See `docs/FORMATS.md` §11 for the summary.
//!
//! # Files and versions (all verified against the shipped install)
//!
//! * **MDL**: magic `IDST`, version accepted in `44..=49`. A census of all
//!   2209 `.mdl` files in `hl2_misc` found 44 ×2114, 45 ×6, 46 ×9, 47 ×2,
//!   48 ×78, 49 ×0 — 44 dominates, 48 is the only other version present in
//!   quantity, and the 44–49 family (noclip's supported set) is accepted as
//!   a whole.
//! * **VVD**: magic `IDSV` (the same fourCC family as the VTX *concept*,
//!   but the VVD is the vertex file), version `4`, 48-byte vertex records.
//!   Its header checksum must equal the MDL checksum.
//! * **VTX**: **no magic** — the first `u32` is the version, `7`
//!   (`OPTIMIZED_MODEL_FILE_VERSION`) in `public/optimize.h`. Its checksum
//!   must also equal the MDL checksum. The per-strip-vertex record is
//!   9 bytes; strip-group headers are 25 bytes and strip headers 27 bytes,
//!   both packed (`#pragma pack(1)` in the SDK). MDL ≥ 49 adds 8 bytes of
//!   topology fields per strip group and per strip (noclip reads them at
//!   strip-group +0x18/+0x1C and strip +0x1B/+0x1F, i.e. where the flags
//!   byte sits in the pre-49 layout — we ignore both flags and topology
//!   data, only the +8 stride matters for locating following records).
//!
//! # What is extracted
//!
//! LOD 0 only (the first LOD of every submodel). DX90 `.vtx` files encode
//! each mesh's triangles as *trilists* in its strip-group index arrays;
//! tristrip-flagged strips are rejected. One [`ModelMesh`] is returned per
//! distinct material, in first-appearance order; meshes (across body
//! parts and submodels) sharing a material are merged with rebased
//! indices.
//!
//! Vertex positions/normals/UVs come from the VVD record named by each
//! VTX vertex's `origMeshVertID`, with the VVD fixup table applied (SDK
//! `Studio_LoadVertexes` semantics for root LOD 0: fixup runs are copied
//! consecutively from their `sourceVertexID`, so MDL-space index `dst`
//! in `[copyDst, copyDst+count)` maps to `copySrc + (dst-copyDst)`;
//! indices outside every run pass through unchanged).
//!
//! # Material names
//!
//! The MDL texture table stores bare names (e.g. `Oil_Drum001a`) that are
//! resolved against the `$cdmaterials` search dirs at render time. This
//! crate has no filesystem, so it cannot search those dirs the way the
//! engine/noclip do; instead `material` is the texture name joined onto
//! the **first** `$cdmaterials` entry (backslashes normalized to `/`,
//! stored case preserved, a leading `materials/` stripped if present) —
//! e.g. `models/props_c17/Oil_Drum001a`. VTX LOD0 material replacements
//! are applied the same way. Downstream lookup lowercases before
//! appending `materials/` + `.vmt`, matching engine filesystem semantics.
//!
//! # UV convention
//!
//! VVD `(s, t)` texcoords are passed through **unchanged** (`uv = [s, t]`,
//! no V flip), matching noclip and this workspace's BSP texinfo path
//! (`engine-world` emits `v_texel / height` directly). Verified against a
//! real texture: in `oil_drum001a.vtf` the drum-side band occupies file
//! rows `v ≈ 0.00–0.62`, and `oildrum001`'s side vertices map exactly
//! onto it unflipped (top rim z=45 → v=0.004, bottom z=0 → v=0.618).
//! Some shipped UVs sit marginally outside `0..1` (e.g. 1.001); textures
//! are expected to repeat-wrap.
//!
//! # Bones
//!
//! No bone transforms are applied: VVD vertices are taken as model-space
//! positions. Shipped static props carry a single identity root bone
//! (verified: all 82 distinct `models/props_*` models referenced by
//! `d1_trainstation_01` have bone 0 at the origin with identity
//! quaternion). Models whose bind pose is non-identity are dynamic/
//! skinned content that needs the full bone hierarchy to place — out of
//! scope for M5 static props — so their root pose is deliberately not
//! applied (applying only the root would still be wrong without skinning).
//!
//! # Robustness
//!
//! Every read is bounds-checked with checked offset/count arithmetic; no
//! `unsafe`, no allocation sized by an unchecked count (arrays are
//! validated against the input length before any `with_capacity`), and
//! indices are capped against their strip group's vertex count.
//! Malformed input yields [`MdlError`], never a panic.

#![forbid(unsafe_code)]

pub mod studio;

use std::collections::HashMap;

use thiserror::Error;

pub mod phy;

pub use phy::{PhyCollision, PhyError, PhyHull, PhyPlane};

#[derive(Debug, Clone, Default)]
pub struct ModelMesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
    /// Resolved material name: texture-table name joined onto the first
    /// `$cdmaterials` dir, `/`-separated, case as stored, no `materials/`
    /// prefix and no extension (e.g. `models/props_c17/Oil_Drum001a`). See
    /// the module docs for the resolution rule and its limitation.
    pub material: String,
}

#[derive(Debug, Error)]
pub enum MdlError {
    #[error("file too short")]
    TooShort,
    #[error("bad magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported MDL version {0}")]
    UnsupportedVersion(i32),
    #[error("corrupt model: {0}")]
    Corrupt(String),
}

// ---- layout constants (SDK `studio.h` / `optimize.h`, noclip `Studio.ts`) ----

/// Smallest MDL header we read: up to and including `bodypartindex` @0xEC.
const MDL_HEADER_MIN: usize = 0xF0;
const VVD_HEADER_SIZE: usize = 0x40;
const VTX_HEADER_SIZE: usize = 0x24;
const MDL_BONE_STRIDE: usize = 0xD8; // mstudiobone_t
const MDL_TEXTURE_STRIDE: usize = 0x40; // mstudiotexture_t
const MDL_BODYPART_STRIDE: usize = 0x10; // mstudiobodyparts_t
const MDL_MODEL_STRIDE: usize = 0x94; // mstudiomodel_t (32-bit file layout)
const MDL_MESH_STRIDE: usize = 0x74; // mstudiomesh_t (32-bit file layout)
const VVD_VERTEX_STRIDE: usize = 48; // mstudiovertex_t
const VTX_VERTEX_STRIDE: usize = 9; // OptimizedModel::Vertex_t, packed
const VTX_MESH_STRIDE: usize = 9; // OptimizedModel::MeshHeader_t, packed
const VTX_STRIP_GROUP_STRIDE: usize = 0x19; // StripGroupHeader_t, packed
const VTX_STRIP_STRIDE: usize = 0x1B; // StripHeader_t, packed
const VTX_TOPOLOGY_EXTRA: usize = 8; // MDL >= 49 topology fields

fn corrupt(message: String) -> MdlError {
    MdlError::Corrupt(message)
}

// ---- checked primitive reads ----

fn u8_at(data: &[u8], off: usize, ctx: &str) -> Result<u8, MdlError> {
    data.get(off).copied().ok_or_else(|| {
        corrupt(format!(
            "truncated {ctx}: byte at {off} outside {}-byte file",
            data.len()
        ))
    })
}

fn u16_at(data: &[u8], off: usize, ctx: &str) -> Result<u16, MdlError> {
    let b = data
        .get(
            off..off
                .checked_add(2)
                .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?,
        )
        .ok_or_else(|| {
            corrupt(format!(
                "truncated {ctx}: u16 at {off} outside {}-byte file",
                data.len()
            ))
        })?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(data: &[u8], off: usize, ctx: &str) -> Result<u32, MdlError> {
    let b = data
        .get(
            off..off
                .checked_add(4)
                .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?,
        )
        .ok_or_else(|| {
            corrupt(format!(
                "truncated {ctx}: u32 at {off} outside {}-byte file",
                data.len()
            ))
        })?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn i32_at(data: &[u8], off: usize, ctx: &str) -> Result<i32, MdlError> {
    Ok(u32_at(data, off, ctx)? as i32)
}

fn f32_at(data: &[u8], off: usize, ctx: &str) -> Result<f32, MdlError> {
    Ok(f32::from_bits(u32_at(data, off, ctx)?))
}

/// NUL-terminated string at `off` (relative-offset bases are handled by
/// callers via [`rel`]). Lossy UTF-8: model strings are ASCII in shipped
/// files, and a lossy decode can never panic on adversarial bytes.
fn cstr_at(data: &[u8], off: usize, ctx: &str) -> Result<String, MdlError> {
    let rest = data.get(off..).ok_or_else(|| {
        corrupt(format!(
            "{ctx} string offset {off} outside {}-byte file",
            data.len()
        ))
    })?;
    let end = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| corrupt(format!("unterminated {ctx} string at {off}")))?;
    Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
}

/// `base + delta` for a signed relative offset, checked.
fn rel(base: usize, delta: i32, ctx: &str) -> Result<usize, MdlError> {
    let sum = i64::try_from(base)
        .unwrap_or(i64::MAX)
        .checked_add(i64::from(delta));
    match sum {
        Some(v) if v >= 0 => {
            usize::try_from(v).map_err(|_| corrupt(format!("{ctx} offset overflow")))
        }
        _ => Err(corrupt(format!(
            "{ctx}: negative offset (base {base}, delta {delta})"
        ))),
    }
}

/// Validate `count` records of `stride` bytes starting at `start` against
/// a buffer length; returns the end offset. No allocation happens before
/// this passes.
fn check_array(
    start: usize,
    count: usize,
    stride: usize,
    buf_len: usize,
    ctx: &str,
) -> Result<usize, MdlError> {
    let total = count
        .checked_mul(stride)
        .ok_or_else(|| corrupt(format!("{ctx} size overflow")))?;
    let end = start
        .checked_add(total)
        .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?;
    if end > buf_len {
        return Err(corrupt(format!(
            "{ctx}: {count} records x {stride} bytes at {start} runs past end of {buf_len}-byte file"
        )));
    }
    Ok(end)
}

/// Non-negative `i32` count field → `usize`.
fn count_i32(value: i32, ctx: &str) -> Result<usize, MdlError> {
    usize::try_from(value).map_err(|_| corrupt(format!("{ctx} is negative ({value})")))
}

fn normalize_seps(s: &str) -> String {
    s.replace('\\', "/")
}

/// Join a texture/replacement name onto the first `$cdmaterials` dir.
/// See the module docs for the exact rule.
fn join_material(cd_dir: Option<&str>, tex: &str) -> String {
    let tex_n = normalize_seps(tex);
    let tex_n = tex_n.trim_start_matches('/');
    let joined = match cd_dir {
        Some(cd) if !cd.is_empty() => {
            let cd_n = normalize_seps(cd);
            let already = cd_n.len() <= tex_n.len()
                && tex_n
                    .get(..cd_n.len())
                    .is_some_and(|pre| pre.eq_ignore_ascii_case(&cd_n));
            if already {
                tex_n.to_string()
            } else if cd_n.ends_with('/') {
                format!("{cd_n}{tex_n}")
            } else {
                format!("{cd_n}/{tex_n}")
            }
        }
        _ => tex_n.to_string(),
    };
    let stripped = match joined.get(..10) {
        Some(pre) if pre.eq_ignore_ascii_case("materials/") => &joined[10..],
        _ => &joined[..],
    };
    stripped.trim_start_matches('/').to_string()
}

// ---- VVD fixups ----

#[derive(Debug, Clone, Copy)]
struct Fixup {
    copy_src: usize,
    copy_dst: usize,
    count: usize,
}

/// MDL-space vertex index → VVD-space index (SDK `Studio_LoadVertexes`
/// with root LOD 0; noclip's `fixupRemappingSearch`). Ranges are in
/// ascending `copy_dst` order, so the scan can stop early.
fn remap_vertex(fixups: &[Fixup], dst_idx: usize) -> usize {
    for fix in fixups {
        if dst_idx < fix.copy_dst {
            break;
        }
        if dst_idx < fix.copy_dst + fix.count {
            return fix.copy_src + (dst_idx - fix.copy_dst);
        }
    }
    dst_idx
}

/// Options for [`load_meshes_with_options`]: skin family, LOD and
/// bodygroup/submodel selection.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MeshLoadOptions {
    /// Skin family index (clamped to 0 when out of range / no families).
    pub skin: usize,
    /// LOD index (clamped to the last LOD present).
    pub lod: usize,
    /// Per-body-part submodel selection (the `body` entity key / Hammer
    /// bodygroup value). Missing entries default to submodel 0. Values out
    /// of range fall back to submodel 0.
    pub bodygroups: Vec<u8>,
    /// Legacy mode: merge every submodel of every body part instead of
    /// selecting one submodel per body part. `load_meshes` keeps this on
    /// for backwards compatibility; prop rendering uses `false`.
    pub all_submodels: bool,
}

/// Parse MDL + VVD + VTX bytes into LOD0 meshes (one per material),
/// merging all submodels of every body part (legacy `load_meshes`
/// behaviour; skin family 0).
pub fn load_meshes(mdl: &[u8], vvd: &[u8], vtx: &[u8]) -> Result<Vec<ModelMesh>, MdlError> {
    let options = MeshLoadOptions {
        all_submodels: true,
        ..MeshLoadOptions::default()
    };
    load_meshes_with_options(mdl, vvd, vtx, &options)
}

/// Parse MDL + VVD + VTX bytes selecting skin family, LOD and bodygroup
/// submodels (one mesh per material merged across selected submodels).
pub fn load_meshes_with_options(
    mdl: &[u8],
    vvd: &[u8],
    vtx: &[u8],
    options: &MeshLoadOptions,
) -> Result<Vec<ModelMesh>, MdlError> {
    // ---------- MDL header ----------
    if mdl.len() < 8 {
        return Err(MdlError::TooShort);
    }
    let mdl_magic: [u8; 4] = [mdl[0], mdl[1], mdl[2], mdl[3]];
    if mdl_magic != *b"IDST" {
        return Err(MdlError::BadMagic(mdl_magic));
    }
    let mdl_version = i32_at(mdl, 0x04, "mdl version")?;
    if !(44..=49).contains(&mdl_version) {
        return Err(MdlError::UnsupportedVersion(mdl_version));
    }
    if mdl.len() < MDL_HEADER_MIN {
        return Err(MdlError::TooShort);
    }
    let checksum = u32_at(mdl, 0x08, "mdl checksum")?;
    // Header flags @0x98 carry STUDIOHDR_FLAGS_STATIC_PROP (0x10) in shipped
    // props; placement is static regardless, so the value is not needed.
    let _mdl_flags = u32_at(mdl, 0x98, "mdl flags")?;

    // Bones: validated for shape, otherwise unused (see module docs on the
    // root-bone pose; shipped static props are identity single bones).
    let num_bones = count_i32(i32_at(mdl, 0x9C, "mdl numbones")?, "mdl numbones")?;
    let bone_index = count_i32(i32_at(mdl, 0xA0, "mdl boneindex")?, "mdl boneindex")?;
    if num_bones > 0 {
        check_array(
            bone_index,
            num_bones,
            MDL_BONE_STRIDE,
            mdl.len(),
            "mdl bones",
        )?;
    }

    let num_textures = count_i32(i32_at(mdl, 0xCC, "mdl numtextures")?, "mdl numtextures")?;
    let texture_index = count_i32(i32_at(mdl, 0xD0, "mdl textureindex")?, "mdl textureindex")?;
    let num_cd = count_i32(i32_at(mdl, 0xD4, "mdl numcdtextures")?, "mdl numcdtextures")?;
    let cd_index = count_i32(
        i32_at(mdl, 0xD8, "mdl cdtextureindex")?,
        "mdl cdtextureindex",
    )?;
    let num_skinref = count_i32(i32_at(mdl, 0xDC, "mdl numskinref")?, "mdl numskinref")?;
    let num_skin_families = count_i32(
        i32_at(mdl, 0xE0, "mdl numskinfamilies")?,
        "mdl numskinfamilies",
    )?;
    let skin_index = count_i32(i32_at(mdl, 0xE4, "mdl skinindex")?, "mdl skinindex")?;
    let num_body_parts = count_i32(i32_at(mdl, 0xE8, "mdl numbodyparts")?, "mdl numbodyparts")?;
    let body_part_index = count_i32(i32_at(mdl, 0xEC, "mdl bodypartindex")?, "mdl bodypartindex")?;

    check_array(
        texture_index,
        num_textures,
        MDL_TEXTURE_STRIDE,
        mdl.len(),
        "mdl textures",
    )?;
    check_array(cd_index, num_cd, 4, mdl.len(), "mdl cdtextures")?;
    check_array(
        body_part_index,
        num_body_parts,
        MDL_BODYPART_STRIDE,
        mdl.len(),
        "mdl body parts",
    )?;
    let skin_count = num_skinref
        .checked_mul(num_skin_families)
        .ok_or_else(|| corrupt("mdl skin table size overflow".to_string()))?;
    check_array(skin_index, skin_count, 2, mdl.len(), "mdl skin table")?;

    // $cdmaterials search dirs (absolute string offsets from file start).
    let mut cd_dirs: Vec<String> = Vec::with_capacity(num_cd);
    for i in 0..num_cd {
        let off = count_i32(
            i32_at(mdl, cd_index + i * 4, "mdl cdtexture offset")?,
            "mdl cdtexture offset",
        )?;
        cd_dirs.push(cstr_at(mdl, off, "mdl cdtexture")?);
    }
    let first_cd = cd_dirs.first().map(String::as_str);

    // Base material names from the texture table.
    let mut base_materials: Vec<String> = Vec::with_capacity(num_textures);
    for i in 0..num_textures {
        let rec = texture_index + i * MDL_TEXTURE_STRIDE;
        let name_off = rel(
            rec,
            i32_at(mdl, rec, "mdl texture name offset")?,
            "mdl texture name",
        )?;
        let tex_name = cstr_at(mdl, name_off, "mdl texture")?;
        base_materials.push(join_material(first_cd, &tex_name));
    }

    // Skin table (family-major u16s). Out-of-range skin requests fall back
    // to family 0 (matching noclip's `if (skin >= len) skin = 0`).
    let mut skin_refs: Vec<u16> = Vec::with_capacity(skin_count);
    for i in 0..skin_count {
        skin_refs.push(u16_at(mdl, skin_index + i * 2, "mdl skinref")?);
    }
    let skin_family = if num_skin_families > 0 && options.skin < num_skin_families {
        options.skin
    } else {
        0
    };
    let texture_for_skinref = |skinref: usize| -> Result<usize, MdlError> {
        let tex_idx = if num_skin_families > 0 && num_skinref > 0 {
            if skinref >= num_skinref {
                return Err(corrupt(format!(
                    "mesh skinref {skinref} >= numskinref {num_skinref}"
                )));
            }
            usize::from(skin_refs[skin_family * num_skinref + skinref])
        } else {
            skinref
        };
        if tex_idx >= base_materials.len() {
            return Err(corrupt(format!(
                "texture index {tex_idx} out of range ({} textures)",
                base_materials.len()
            )));
        }
        Ok(tex_idx)
    };

    // ---------- VVD header ----------
    if vvd.len() < 8 {
        return Err(MdlError::TooShort);
    }
    let vvd_magic: [u8; 4] = [vvd[0], vvd[1], vvd[2], vvd[3]];
    if vvd_magic != *b"IDSV" {
        return Err(MdlError::BadMagic(vvd_magic));
    }
    let vvd_version = i32_at(vvd, 0x04, "vvd version")?;
    if vvd_version != 4 {
        return Err(MdlError::UnsupportedVersion(vvd_version));
    }
    if vvd.len() < VVD_HEADER_SIZE {
        return Err(MdlError::TooShort);
    }
    let vvd_checksum = u32_at(vvd, 0x08, "vvd checksum")?;
    if vvd_checksum != checksum {
        return Err(corrupt(format!(
            "vvd checksum {vvd_checksum:#010x} != mdl checksum {checksum:#010x}"
        )));
    }
    let vvd_num_lods = count_i32(i32_at(vvd, 0x0C, "vvd numLODs")?, "vvd numLODs")?;
    if vvd_num_lods == 0 {
        return Err(corrupt("vvd numLODs is 0".to_string()));
    }
    let num_fixups = count_i32(i32_at(vvd, 0x30, "vvd numFixups")?, "vvd numFixups")?;
    let fixup_table_start = count_i32(
        i32_at(vvd, 0x34, "vvd fixupTableStart")?,
        "vvd fixupTableStart",
    )?;
    let vertex_data_start = count_i32(
        i32_at(vvd, 0x38, "vvd vertexDataStart")?,
        "vvd vertexDataStart",
    )?;
    // tangentDataStart @0x3C: tangents are not part of the output.

    check_array(
        fixup_table_start,
        num_fixups,
        12,
        vvd.len(),
        "vvd fixup table",
    )?;
    if vertex_data_start > vvd.len() {
        return Err(corrupt(format!(
            "vvd vertexDataStart {vertex_data_start} past end of {}-byte file",
            vvd.len()
        )));
    }
    let mut fixups: Vec<Fixup> = Vec::with_capacity(num_fixups);
    let mut copy_dst: usize = 0;
    for i in 0..num_fixups {
        let rec = fixup_table_start + i * 12;
        let lod = i32_at(vvd, rec, "vvd fixup lod")?;
        // SDK Studio_LoadVertexes: entries with lod < rootLOD are skipped
        // without advancing the target. Root LOD here is 0, so only
        // (corrupt) negative lods are skipped.
        if lod < 0 {
            continue;
        }
        let copy_src = count_i32(
            i32_at(vvd, rec + 4, "vvd fixup sourceVertexID")?,
            "vvd fixup sourceVertexID",
        )?;
        let count = count_i32(
            i32_at(vvd, rec + 8, "vvd fixup numVertexes")?,
            "vvd fixup numVertexes",
        )?;
        // Source run must address real vertex records.
        let run_bytes = count
            .checked_mul(VVD_VERTEX_STRIDE)
            .ok_or_else(|| corrupt("vvd fixup source overflow".to_string()))?;
        let src_bytes = copy_src
            .checked_mul(VVD_VERTEX_STRIDE)
            .ok_or_else(|| corrupt("vvd fixup source overflow".to_string()))?;
        let src_end = vertex_data_start
            .checked_add(src_bytes)
            .and_then(|b| b.checked_add(run_bytes))
            .ok_or_else(|| corrupt("vvd fixup range overflow".to_string()))?;
        if src_end > vvd.len() {
            return Err(corrupt(format!(
                "vvd fixup {i}: source run [{copy_src}, {}) past end of {}-byte file",
                copy_src + count,
                vvd.len()
            )));
        }
        fixups.push(Fixup {
            copy_src,
            copy_dst,
            count,
        });
        copy_dst = copy_dst
            .checked_add(count)
            .ok_or_else(|| corrupt("vvd fixup destination overflow".to_string()))?;
    }

    // ---------- VTX header (no magic; first u32 is the version) ----------
    if vtx.len() < 4 {
        return Err(MdlError::TooShort);
    }
    let vtx_version = i32_at(vtx, 0x00, "vtx version")?;
    if vtx_version != 7 {
        return Err(MdlError::UnsupportedVersion(vtx_version));
    }
    if vtx.len() < VTX_HEADER_SIZE {
        return Err(MdlError::TooShort);
    }
    let vtx_checksum = u32_at(vtx, 0x10, "vtx checksum")?;
    if vtx_checksum != checksum {
        return Err(corrupt(format!(
            "vtx checksum {vtx_checksum:#010x} != mdl checksum {checksum:#010x}"
        )));
    }
    let vtx_num_lods = count_i32(i32_at(vtx, 0x14, "vtx numLODs")?, "vtx numLODs")?;
    if vtx_num_lods != vvd_num_lods {
        return Err(corrupt(format!(
            "vtx numLODs {vtx_num_lods} != vvd numLODs {vvd_num_lods}"
        )));
    }
    let mat_repl_offset_raw = i32_at(vtx, 0x18, "vtx materialReplacementListOffset")?;
    let vtx_num_body_parts = count_i32(i32_at(vtx, 0x1C, "vtx numBodyParts")?, "vtx numBodyParts")?;
    if vtx_num_body_parts != num_body_parts {
        return Err(corrupt(format!(
            "vtx numBodyParts {vtx_num_body_parts} != mdl numbodyparts {num_body_parts}"
        )));
    }
    let vtx_body_part_offset = count_i32(
        i32_at(vtx, 0x20, "vtx bodyPartOffset")?,
        "vtx bodyPartOffset",
    )?;
    check_array(
        vtx_body_part_offset,
        vtx_num_body_parts,
        8,
        vtx.len(),
        "vtx body parts",
    )?;

    // Per-LOD material names: base names with that LOD's VTX replacements
    // applied.
    let mut lod_materials: Vec<Vec<String>> = Vec::with_capacity(vtx_num_lods);
    if mat_repl_offset_raw != 0 {
        let list_base = count_i32(mat_repl_offset_raw, "vtx materialReplacementListOffset")?;
        check_array(
            list_base,
            vtx_num_lods,
            8,
            vtx.len(),
            "vtx material replacement list",
        )?;
        for lod_idx in 0..vtx_num_lods {
            let list_off = list_base + lod_idx * 8;
            let num_replacements = count_i32(
                i32_at(vtx, list_off, "vtx numReplacements")?,
                "vtx numReplacements",
            )?;
            let repl_base = rel(
                list_off,
                i32_at(vtx, list_off + 4, "vtx replacementOffset")?,
                "vtx replacementOffset",
            )?;
            check_array(
                repl_base,
                num_replacements,
                6,
                vtx.len(),
                "vtx material replacements",
            )?;
            let mut materials = base_materials.clone();
            for i in 0..num_replacements {
                let rec = repl_base + i * 6;
                let material_id = i16::from_le_bytes([
                    u8_at(vtx, rec, "vtx replacement materialID")?,
                    u8_at(vtx, rec + 1, "vtx replacement materialID")?,
                ]);
                let material_id = usize::try_from(material_id).map_err(|_| {
                    corrupt(format!(
                        "vtx material replacement {i}: negative materialID {material_id}"
                    ))
                })?;
                if material_id >= materials.len() {
                    return Err(corrupt(format!(
                        "vtx material replacement {i}: materialID {material_id} out of range ({} materials)",
                        materials.len()
                    )));
                }
                let name_off = rel(
                    rec,
                    i32_at(vtx, rec + 2, "vtx replacement name offset")?,
                    "vtx replacement name",
                )?;
                let repl_name = cstr_at(vtx, name_off, "vtx replacement material")?;
                materials[material_id] = join_material(first_cd, &repl_name);
            }
            lod_materials.push(materials);
        }
    } else {
        for _ in 0..vtx_num_lods {
            lod_materials.push(base_materials.clone());
        }
    }
    let selected_lod = options.lod.min(vtx_num_lods.saturating_sub(1));
    let selected_materials = &lod_materials[selected_lod];

    let topology_extra = if mdl_version >= 49 {
        VTX_TOPOLOGY_EXTRA
    } else {
        0
    };
    let strip_group_stride = VTX_STRIP_GROUP_STRIDE + topology_extra;
    let strip_stride = VTX_STRIP_STRIDE + topology_extra;

    // ---------- walk body parts → models → LOD0 meshes ----------
    let mut out: Vec<ModelMesh> = Vec::new();
    let mut by_material: HashMap<String, usize> = HashMap::new();

    for bp in 0..num_body_parts {
        let mdl_bp = body_part_index + bp * MDL_BODYPART_STRIDE;
        let mdl_num_models = count_i32(
            i32_at(mdl, mdl_bp + 0x04, "mdl bodypart nummodels")?,
            "mdl bodypart nummodels",
        )?;
        let selected_submodel: Option<usize> = if options.all_submodels || mdl_num_models == 0 {
            None
        } else {
            let wanted = usize::from(options.bodygroups.get(bp).copied().unwrap_or(0));
            Some(if wanted < mdl_num_models { wanted } else { 0 })
        };
        let mdl_models_base = rel(
            mdl_bp,
            i32_at(mdl, mdl_bp + 0x0C, "mdl bodypart modelindex")?,
            "mdl bodypart models",
        )?;
        check_array(
            mdl_models_base,
            mdl_num_models,
            MDL_MODEL_STRIDE,
            mdl.len(),
            "mdl models",
        )?;

        let vtx_bp = vtx_body_part_offset + bp * 8;
        let vtx_num_models = count_i32(
            i32_at(vtx, vtx_bp, "vtx bodypart numModels")?,
            "vtx bodypart numModels",
        )?;
        if vtx_num_models != mdl_num_models {
            return Err(corrupt(format!(
                "body part {bp}: vtx numModels {vtx_num_models} != mdl nummodels {mdl_num_models}"
            )));
        }
        let vtx_models_base = rel(
            vtx_bp,
            i32_at(vtx, vtx_bp + 4, "vtx bodypart modelOffset")?,
            "vtx bodypart models",
        )?;
        check_array(vtx_models_base, vtx_num_models, 8, vtx.len(), "vtx models")?;

        for m in 0..mdl_num_models {
            if selected_submodel.is_some_and(|selected| selected != m) {
                continue;
            }
            let mdl_model = mdl_models_base + m * MDL_MODEL_STRIDE;
            let mdl_num_meshes = count_i32(
                i32_at(mdl, mdl_model + 0x48, "mdl model nummeshes")?,
                "mdl model nummeshes",
            )?;
            let mdl_meshes_base = rel(
                mdl_model,
                i32_at(mdl, mdl_model + 0x4C, "mdl model meshindex")?,
                "mdl model meshes",
            )?;
            check_array(
                mdl_meshes_base,
                mdl_num_meshes,
                MDL_MESH_STRIDE,
                mdl.len(),
                "mdl meshes",
            )?;
            let mdl_vertex_index = i32_at(mdl, mdl_model + 0x54, "mdl model vertexindex")?;
            if mdl_vertex_index < 0 || mdl_vertex_index % 48 != 0 {
                return Err(corrupt(format!(
                    "body part {bp} model {m}: vertexindex {mdl_vertex_index} not a multiple of 48"
                )));
            }
            let first_vertex = (mdl_vertex_index / 48) as usize;

            let vtx_model = vtx_models_base + m * 8;
            let vtx_model_num_lods = count_i32(
                i32_at(vtx, vtx_model, "vtx model numLODs")?,
                "vtx model numLODs",
            )?;
            if vtx_model_num_lods != vtx_num_lods {
                return Err(corrupt(format!(
                    "body part {bp} model {m}: vtx model numLODs {vtx_model_num_lods} != file numLODs {vtx_num_lods}"
                )));
            }
            let vtx_lods_base = rel(
                vtx_model,
                i32_at(vtx, vtx_model + 4, "vtx model lodOffset")?,
                "vtx model LODs",
            )?;
            check_array(vtx_lods_base, vtx_num_lods, 12, vtx.len(), "vtx model LODs")?;

            let vtx_lod = vtx_lods_base + selected_lod * 12;
            let vtx_num_meshes = count_i32(
                i32_at(vtx, vtx_lod, "vtx LOD numMeshes")?,
                "vtx LOD numMeshes",
            )?;
            if vtx_num_meshes != mdl_num_meshes {
                return Err(corrupt(format!(
                    "body part {bp} model {m}: vtx LOD{selected_lod} numMeshes {vtx_num_meshes} != mdl nummeshes {mdl_num_meshes}"
                )));
            }
            let vtx_meshes_base = rel(
                vtx_lod,
                i32_at(vtx, vtx_lod + 4, "vtx LOD meshOffset")?,
                "vtx LOD meshes",
            )?;
            check_array(
                vtx_meshes_base,
                vtx_num_meshes,
                VTX_MESH_STRIDE,
                vtx.len(),
                "vtx meshes",
            )?;

            for mesh_idx in 0..mdl_num_meshes {
                let mdl_mesh = mdl_meshes_base + mesh_idx * MDL_MESH_STRIDE;
                let skinref = count_i32(
                    i32_at(mdl, mdl_mesh, "mdl mesh material")?,
                    "mdl mesh material",
                )?;
                let mdl_mesh_vertex_offset = count_i32(
                    i32_at(mdl, mdl_mesh + 0x0C, "mdl mesh vertexoffset")?,
                    "mdl mesh vertexoffset",
                )?;
                let material = selected_materials[texture_for_skinref(skinref)?].clone();

                let vtx_mesh = vtx_meshes_base + mesh_idx * VTX_MESH_STRIDE;
                let num_strip_groups = count_i32(
                    i32_at(vtx, vtx_mesh, "vtx mesh numStripGroups")?,
                    "vtx mesh numStripGroups",
                )?;
                let strip_groups_base = rel(
                    vtx_mesh,
                    i32_at(vtx, vtx_mesh + 4, "vtx mesh stripGroupHeaderOffset")?,
                    "vtx mesh strip groups",
                )?;
                check_array(
                    strip_groups_base,
                    num_strip_groups,
                    strip_group_stride,
                    vtx.len(),
                    "vtx strip groups",
                )?;

                let mut mesh = ModelMesh {
                    material: material.clone(),
                    ..ModelMesh::default()
                };

                for g in 0..num_strip_groups {
                    let sg = strip_groups_base + g * strip_group_stride;
                    let num_verts = count_i32(
                        i32_at(vtx, sg, "vtx strip group numVerts")?,
                        "vtx strip group numVerts",
                    )?;
                    let vert_base = rel(
                        sg,
                        i32_at(vtx, sg + 4, "vtx strip group vertOffset")?,
                        "vtx strip group verts",
                    )?;
                    check_array(
                        vert_base,
                        num_verts,
                        VTX_VERTEX_STRIDE,
                        vtx.len(),
                        "vtx strip group verts",
                    )?;
                    let num_indices = count_i32(
                        i32_at(vtx, sg + 8, "vtx strip group numIndices")?,
                        "vtx strip group numIndices",
                    )?;
                    if num_indices % 3 != 0 {
                        return Err(corrupt(format!(
                            "body part {bp} model {m} mesh {mesh_idx} strip group {g}: numIndices {num_indices} not a multiple of 3"
                        )));
                    }
                    let index_base = rel(
                        sg,
                        i32_at(vtx, sg + 12, "vtx strip group indexOffset")?,
                        "vtx strip group indices",
                    )?;
                    check_array(
                        index_base,
                        num_indices,
                        2,
                        vtx.len(),
                        "vtx strip group indices",
                    )?;
                    let num_strips = count_i32(
                        i32_at(vtx, sg + 16, "vtx strip group numStrips")?,
                        "vtx strip group numStrips",
                    )?;
                    let strip_base = rel(
                        sg,
                        i32_at(vtx, sg + 20, "vtx strip group stripOffset")?,
                        "vtx strip group strips",
                    )?;
                    check_array(
                        strip_base,
                        num_strips,
                        strip_stride,
                        vtx.len(),
                        "vtx strips",
                    )?;
                    // DX90 strips are trilists; a tristrip would need
                    // retriangulation, which we do not do.
                    for s in 0..num_strips {
                        let strip_flags =
                            u8_at(vtx, strip_base + s * strip_stride + 0x12, "vtx strip flags")?;
                        if strip_flags != 1 {
                            return Err(corrupt(format!(
                                "body part {bp} model {m} mesh {mesh_idx} strip group {g} strip {s}: flags {strip_flags:#x} is not IS_TRILIST (1)"
                            )));
                        }
                    }

                    let mesh_vert_base = mesh.positions.len();
                    for v in 0..num_verts {
                        let rec = vert_base + v * VTX_VERTEX_STRIDE;
                        let orig_id =
                            usize::from(u16_at(vtx, rec + 4, "vtx vertex origMeshVertID")?);
                        let model_vert = mdl_mesh_vertex_offset
                            .checked_add(orig_id)
                            .ok_or_else(|| corrupt("mdl mesh vertex index overflow".to_string()))?;
                        let global_vert = first_vertex
                            .checked_add(model_vert)
                            .ok_or_else(|| corrupt("vvd vertex index overflow".to_string()))?;
                        let vvd_idx = remap_vertex(&fixups, global_vert);
                        let vbase =
                            vertex_data_start
                                .checked_add(vvd_idx.checked_mul(VVD_VERTEX_STRIDE).ok_or_else(
                                    || corrupt("vvd vertex offset overflow".to_string()),
                                )?)
                                .ok_or_else(|| corrupt("vvd vertex offset overflow".to_string()))?;
                        let pos = [
                            f32_at(vvd, vbase + 16, "vvd position")?,
                            f32_at(vvd, vbase + 20, "vvd position")?,
                            f32_at(vvd, vbase + 24, "vvd position")?,
                        ];
                        let normal = [
                            f32_at(vvd, vbase + 28, "vvd normal")?,
                            f32_at(vvd, vbase + 32, "vvd normal")?,
                            f32_at(vvd, vbase + 36, "vvd normal")?,
                        ];
                        let uv = [
                            f32_at(vvd, vbase + 40, "vvd uv")?,
                            f32_at(vvd, vbase + 44, "vvd uv")?,
                        ];
                        mesh.positions.push(pos);
                        mesh.normals.push(normal);
                        mesh.uv.push(uv);
                    }

                    for i in 0..num_indices {
                        let idx = usize::from(u16_at(vtx, index_base + i * 2, "vtx index")?);
                        if idx >= num_verts {
                            return Err(corrupt(format!(
                                "body part {bp} model {m} mesh {mesh_idx} strip group {g}: index {idx} out of range ({num_verts} verts)"
                            )));
                        }
                        let global_idx = mesh_vert_base + idx;
                        mesh.indices.push(
                            u32::try_from(global_idx)
                                .map_err(|_| corrupt("mesh index overflow".to_string()))?,
                        );
                    }
                }

                if mesh.positions.is_empty() {
                    continue;
                }
                debug_assert_eq!(mesh.positions.len(), mesh.normals.len());
                debug_assert_eq!(mesh.positions.len(), mesh.uv.len());

                match by_material.get(&material) {
                    Some(&existing) => {
                        let target = &mut out[existing];
                        let base = u32::try_from(target.positions.len())
                            .map_err(|_| corrupt("merged mesh index overflow".to_string()))?;
                        target.positions.extend(mesh.positions);
                        target.normals.extend(mesh.normals);
                        target.uv.extend(mesh.uv);
                        target.indices.extend(mesh.indices.iter().map(|i| i + base));
                    }
                    None => {
                        by_material.insert(material, out.len());
                        out.push(mesh);
                    }
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    // ---------- synthetic trio builder ----------

    const CHECKSUM: u32 = 0x1234_5678;

    #[derive(Clone, Copy)]
    struct VertSpec {
        pos: [f32; 3],
        normal: [f32; 3],
        uv: [f32; 2],
    }

    impl VertSpec {
        const fn new(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Self {
            VertSpec { pos, normal, uv }
        }
    }

    #[derive(Clone)]
    struct MeshSpec {
        skinref: usize,
        orig_ids: Vec<u16>,
        indices: Vec<u16>,
    }

    struct TrioSpec {
        mdl_version: i32,
        /// Physical VVD vertex order.
        verts: Vec<VertSpec>,
        meshes: Vec<MeshSpec>,
        textures: Vec<String>,
        cd: String,
        /// (lod, sourceVertexID, numVertexes)
        fixups: Vec<(i32, i32, i32)>,
    }

    fn default_spec() -> TrioSpec {
        TrioSpec {
            mdl_version: 44,
            verts: vec![
                VertSpec::new([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], [0.25, 0.75]),
                VertSpec::new([4.0, 5.0, 6.0], [0.0, 1.0, 0.0], [0.5, 0.25]),
                VertSpec::new([7.0, 8.0, 9.0], [1.0, 0.0, 0.0], [0.75, 0.125]),
            ],
            meshes: vec![MeshSpec {
                skinref: 0,
                orig_ids: vec![2, 0, 1],
                indices: vec![0, 1, 2],
            }],
            textures: vec!["tri_mat".to_string()],
            cd: "models/test/".to_string(),
            fixups: Vec::new(),
        }
    }

    fn ensure(buf: &mut Vec<u8>, len: usize) {
        if buf.len() < len {
            buf.resize(len, 0);
        }
    }

    fn w_u8(buf: &mut Vec<u8>, off: usize, v: u8) {
        ensure(buf, off + 1);
        buf[off] = v;
    }

    fn w_u16(buf: &mut Vec<u8>, off: usize, v: u16) {
        ensure(buf, off + 2);
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn w_i16(buf: &mut Vec<u8>, off: usize, v: i16) {
        w_u16(buf, off, v as u16);
    }

    fn w_u32(buf: &mut Vec<u8>, off: usize, v: u32) {
        ensure(buf, off + 4);
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn w_i32(buf: &mut Vec<u8>, off: usize, v: i32) {
        w_u32(buf, off, v as u32);
    }

    fn w_f32(buf: &mut Vec<u8>, off: usize, v: f32) {
        w_u32(buf, off, v.to_bits());
    }

    fn w_magic(buf: &mut Vec<u8>, off: usize, magic: &[u8; 4]) {
        ensure(buf, off + 4);
        buf[off..off + 4].copy_from_slice(magic);
    }

    fn append_str(buf: &mut Vec<u8>, s: &str) -> usize {
        let off = buf.len();
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        off
    }

    fn build_trio(spec: &TrioSpec) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        // ---- MDL ----
        let mut mdl = vec![0u8; MDL_HEADER_MIN];
        let num_meshes = spec.meshes.len();
        let num_textures = spec.textures.len();
        let bp_off = mdl.len();
        mdl.resize(bp_off + MDL_BODYPART_STRIDE, 0);
        let model_off = mdl.len();
        mdl.resize(model_off + MDL_MODEL_STRIDE, 0);
        let meshes_off = mdl.len();
        mdl.resize(meshes_off + MDL_MESH_STRIDE * num_meshes, 0);
        let bone_off = mdl.len();
        mdl.resize(bone_off + MDL_BONE_STRIDE, 0);
        let tex_off = mdl.len();
        mdl.resize(tex_off + MDL_TEXTURE_STRIDE * num_textures, 0);
        let cd_off = mdl.len();
        mdl.resize(cd_off + 4, 0);
        let skin_off = mdl.len();
        mdl.resize(skin_off + 2 * num_textures.max(1), 0);
        // Strings: cd, body-part name, bone name, then texture names LAST
        // (so that every proper prefix truncation cuts something needed).
        let cd_str_off = append_str(&mut mdl, &spec.cd);
        let bp_name_off = append_str(&mut mdl, "Body");
        let bone_name_off = append_str(&mut mdl, "root");
        let mut tex_name_offs = Vec::with_capacity(num_textures);
        for t in &spec.textures {
            tex_name_offs.push(append_str(&mut mdl, t));
        }

        w_magic(&mut mdl, 0, b"IDST");
        w_i32(&mut mdl, 0x04, spec.mdl_version);
        w_u32(&mut mdl, 0x08, CHECKSUM);
        w_u32(&mut mdl, 0x98, 0x10); // flags: static prop
        w_i32(&mut mdl, 0x9C, 1);
        w_i32(&mut mdl, 0xA0, bone_off as i32);
        w_i32(&mut mdl, 0xCC, num_textures as i32);
        w_i32(&mut mdl, 0xD0, tex_off as i32);
        w_i32(&mut mdl, 0xD4, 1);
        w_i32(&mut mdl, 0xD8, cd_off as i32);
        w_i32(&mut mdl, 0xDC, num_textures as i32);
        w_i32(&mut mdl, 0xE0, 1);
        w_i32(&mut mdl, 0xE4, skin_off as i32);
        w_i32(&mut mdl, 0xE8, 1);
        w_i32(&mut mdl, 0xEC, bp_off as i32);

        w_i32(&mut mdl, bp_off, (bp_name_off - bp_off) as i32);
        w_i32(&mut mdl, bp_off + 4, 1);
        w_i32(&mut mdl, bp_off + 8, 0);
        w_i32(&mut mdl, bp_off + 12, (model_off - bp_off) as i32);

        mdl[model_off..model_off + 3].copy_from_slice(b"tri");
        let total_logical: usize = spec
            .meshes
            .iter()
            .map(|mesh| {
                mesh.orig_ids
                    .iter()
                    .max()
                    .map_or(0, |m| usize::from(*m) + 1)
            })
            .sum();
        w_i32(&mut mdl, model_off + 0x48, num_meshes as i32);
        w_i32(&mut mdl, model_off + 0x4C, (meshes_off - model_off) as i32);
        w_i32(&mut mdl, model_off + 0x50, total_logical as i32);
        w_i32(&mut mdl, model_off + 0x54, 0); // vertexindex
        w_i32(&mut mdl, model_off + 0x58, 0); // tangentsindex

        let mut vert_off = 0usize;
        for (i, mesh) in spec.meshes.iter().enumerate() {
            let base = meshes_off + i * MDL_MESH_STRIDE;
            let logical = mesh
                .orig_ids
                .iter()
                .max()
                .map_or(0, |m| usize::from(*m) + 1);
            w_i32(&mut mdl, base, mesh.skinref as i32);
            w_i32(&mut mdl, base + 8, logical as i32);
            w_i32(&mut mdl, base + 0x0C, vert_off as i32);
            w_i32(&mut mdl, base + 0x34, logical as i32); // numLODVertexes[0]
            vert_off += logical;
        }

        w_i32(&mut mdl, bone_off, (bone_name_off - bone_off) as i32);
        w_i32(&mut mdl, bone_off + 4, -1);
        w_f32(&mut mdl, bone_off + 0x20, 0.0);
        w_f32(&mut mdl, bone_off + 0x24, 0.0);
        w_f32(&mut mdl, bone_off + 0x28, 0.0);
        w_f32(&mut mdl, bone_off + 0x2C, 0.0);
        w_f32(&mut mdl, bone_off + 0x30, 0.0);
        w_f32(&mut mdl, bone_off + 0x34, 0.0);
        w_f32(&mut mdl, bone_off + 0x38, 1.0);

        for (i, name_off) in tex_name_offs.iter().enumerate() {
            let rec = tex_off + i * MDL_TEXTURE_STRIDE;
            w_i32(&mut mdl, rec, (name_off - rec) as i32);
        }
        w_i32(&mut mdl, cd_off, cd_str_off as i32);
        for i in 0..num_textures {
            w_u16(&mut mdl, skin_off + i * 2, i as u16);
        }

        // ---- VVD ----
        let mut vvd = vec![0u8; VVD_HEADER_SIZE];
        for &(lod, src, count) in &spec.fixups {
            let rec = vvd.len();
            vvd.resize(rec + 12, 0);
            w_i32(&mut vvd, rec, lod);
            w_i32(&mut vvd, rec + 4, src);
            w_i32(&mut vvd, rec + 8, count);
        }
        let vertex_data_start = vvd.len();
        for v in &spec.verts {
            let base = vvd.len();
            vvd.resize(base + VVD_VERTEX_STRIDE, 0);
            w_f32(&mut vvd, base, 1.0);
            w_f32(&mut vvd, base + 4, 0.0);
            w_f32(&mut vvd, base + 8, 0.0);
            w_u8(&mut vvd, base + 15, 1); // numBones
            for (k, p) in v.pos.iter().enumerate() {
                w_f32(&mut vvd, base + 16 + k * 4, *p);
            }
            for (k, n) in v.normal.iter().enumerate() {
                w_f32(&mut vvd, base + 28 + k * 4, *n);
            }
            for (k, t) in v.uv.iter().enumerate() {
                w_f32(&mut vvd, base + 40 + k * 4, *t);
            }
        }
        let tangent_data_start = vvd.len();
        vvd.resize(tangent_data_start + 16 * spec.verts.len(), 0);

        w_magic(&mut vvd, 0, b"IDSV");
        w_i32(&mut vvd, 0x04, 4);
        w_u32(&mut vvd, 0x08, CHECKSUM);
        w_i32(&mut vvd, 0x0C, 1); // numLODs
        w_i32(&mut vvd, 0x10, spec.verts.len() as i32);
        w_i32(&mut vvd, 0x30, spec.fixups.len() as i32);
        w_i32(&mut vvd, 0x34, VVD_HEADER_SIZE as i32);
        w_i32(&mut vvd, 0x38, vertex_data_start as i32);
        w_i32(&mut vvd, 0x3C, tangent_data_start as i32);

        // ---- VTX ----
        let topology_extra = if spec.mdl_version >= 49 {
            VTX_TOPOLOGY_EXTRA
        } else {
            0
        };
        let sg_stride = VTX_STRIP_GROUP_STRIDE + topology_extra;
        let strip_stride = VTX_STRIP_STRIDE + topology_extra;
        let mut vtx = vec![0u8; VTX_HEADER_SIZE];
        let bp_off = vtx.len();
        vtx.resize(bp_off + 8, 0);
        let model_off = vtx.len();
        vtx.resize(model_off + 8, 0);
        let lod_off = vtx.len();
        vtx.resize(lod_off + 12, 0);

        // Mesh headers form one contiguous array; strip-group data follows.
        let first_mesh_off = vtx.len();
        vtx.resize(first_mesh_off + VTX_MESH_STRIDE * spec.meshes.len(), 0);
        for (mesh_idx, mesh) in spec.meshes.iter().enumerate() {
            let mesh_off = first_mesh_off + mesh_idx * VTX_MESH_STRIDE;
            let sg_off = vtx.len();
            vtx.resize(sg_off + sg_stride, 0);
            let vert_off = sg_off + sg_stride;
            vtx.resize(vert_off + VTX_VERTEX_STRIDE * mesh.orig_ids.len(), 0);
            for (vi, orig) in mesh.orig_ids.iter().enumerate() {
                let rec = vert_off + vi * VTX_VERTEX_STRIDE;
                w_u8(&mut vtx, rec, 0);
                w_u8(&mut vtx, rec + 1, 1);
                w_u8(&mut vtx, rec + 2, 2);
                w_u8(&mut vtx, rec + 3, 1); // numBones
                w_u16(&mut vtx, rec + 4, *orig);
            }
            let index_off = vert_off + VTX_VERTEX_STRIDE * mesh.orig_ids.len();
            vtx.resize(index_off + 2 * mesh.indices.len(), 0);
            for (ii, idx) in mesh.indices.iter().enumerate() {
                w_u16(&mut vtx, index_off + ii * 2, *idx);
            }
            let strip_off = index_off + 2 * mesh.indices.len();
            vtx.resize(strip_off + strip_stride, 0);

            w_i32(&mut vtx, mesh_off, 1); // numStripGroups
            w_i32(&mut vtx, mesh_off + 4, (sg_off - mesh_off) as i32);
            w_i32(&mut vtx, sg_off, mesh.orig_ids.len() as i32);
            w_i32(&mut vtx, sg_off + 4, sg_stride as i32);
            w_i32(&mut vtx, sg_off + 8, mesh.indices.len() as i32);
            w_i32(
                &mut vtx,
                sg_off + 12,
                (sg_stride + VTX_VERTEX_STRIDE * mesh.orig_ids.len()) as i32,
            );
            w_i32(&mut vtx, sg_off + 16, 1); // numStrips
            w_i32(
                &mut vtx,
                sg_off + 20,
                (sg_stride + VTX_VERTEX_STRIDE * mesh.orig_ids.len() + 2 * mesh.indices.len())
                    as i32,
            );
            w_u8(&mut vtx, sg_off + 24, 2); // flags: hw-skinned (ignored)
            w_i32(&mut vtx, strip_off, mesh.indices.len() as i32);
            w_i32(&mut vtx, strip_off + 4, 0);
            w_i32(&mut vtx, strip_off + 8, mesh.orig_ids.len() as i32);
            w_i32(&mut vtx, strip_off + 12, 0);
            w_i16(&mut vtx, strip_off + 16, 1);
            w_u8(&mut vtx, strip_off + 18, 1); // IS_TRILIST
            w_i32(&mut vtx, strip_off + 19, 0);
            w_i32(&mut vtx, strip_off + 23, strip_stride as i32);
        }
        let mat_repl_off = vtx.len();
        vtx.resize(mat_repl_off + 8, 0); // numReplacements=0, offset=8

        w_i32(&mut vtx, 0x00, 7);
        w_i32(&mut vtx, 0x04, 24);
        w_u16(&mut vtx, 0x08, 53);
        w_u16(&mut vtx, 0x0A, 9);
        w_i32(&mut vtx, 0x0C, 3);
        w_u32(&mut vtx, 0x10, CHECKSUM);
        w_i32(&mut vtx, 0x14, 1);
        w_i32(&mut vtx, 0x18, mat_repl_off as i32);
        w_i32(&mut vtx, 0x1C, 1);
        w_i32(&mut vtx, 0x20, bp_off as i32);
        w_i32(&mut vtx, bp_off, 1);
        w_i32(&mut vtx, bp_off + 4, (model_off - bp_off) as i32);
        w_i32(&mut vtx, model_off, 1);
        w_i32(&mut vtx, model_off + 4, (lod_off - model_off) as i32);
        w_i32(&mut vtx, lod_off, num_meshes as i32);
        w_i32(&mut vtx, lod_off + 4, (first_mesh_off - lod_off) as i32);

        (mdl, vvd, vtx)
    }

    fn expected_triangle() -> Vec<ModelMesh> {
        // orig_ids [2,0,1] over verts A,B,C => output order C,A,B.
        vec![ModelMesh {
            positions: vec![[7.0, 8.0, 9.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            normals: vec![[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
            uv: vec![[0.75, 0.125], [0.25, 0.75], [0.5, 0.25]],
            indices: vec![0, 1, 2],
            material: "models/test/tri_mat".to_string(),
        }]
    }

    #[test]
    fn synthetic_triangle_exact() {
        let spec = default_spec();
        let (mdl, vvd, vtx) = build_trio(&spec);
        let meshes = load_meshes(&mdl, &vvd, &vtx).expect("synthetic trio parses");
        assert_eq!(meshes.len(), 1);
        let expected = expected_triangle();
        assert_eq!(meshes[0].positions, expected[0].positions);
        assert_eq!(meshes[0].normals, expected[0].normals);
        assert_eq!(meshes[0].uv, expected[0].uv);
        assert_eq!(meshes[0].indices, expected[0].indices);
        assert_eq!(meshes[0].material, expected[0].material);
    }

    #[test]
    fn synthetic_v48_and_v49_topology_stride() {
        for version in [48, 49] {
            let mut spec = default_spec();
            spec.mdl_version = version;
            let (mdl, vvd, vtx) = build_trio(&spec);
            let meshes = load_meshes(&mdl, &vvd, &vtx).expect("v48/v49 trio parses");
            assert_eq!(meshes.len(), 1, "version {version}");
            assert_eq!(
                meshes[0].positions,
                expected_triangle()[0].positions,
                "version {version}"
            );
            assert_eq!(meshes[0].indices, vec![0, 1, 2], "version {version}");
        }
    }

    #[test]
    fn synthetic_fixup_remapping() {
        let mut spec = default_spec();
        // Physical VVD order B,C,A; fixups rebuild logical A,B,C:
        // logical 0 <- physical 2 (A), logical 1..3 <- physical 0..2 (B,C).
        let a = spec.verts[0];
        spec.verts = vec![spec.verts[1], spec.verts[2], a];
        spec.fixups = vec![(0, 2, 1), (0, 0, 2)];
        spec.meshes[0].orig_ids = vec![0, 1, 2];
        let (mdl, vvd, vtx) = build_trio(&spec);
        let meshes = load_meshes(&mdl, &vvd, &vtx).expect("fixup trio parses");
        assert_eq!(meshes.len(), 1);
        assert_eq!(
            meshes[0].positions,
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            "fixups must reorder physical verts into logical A,B,C"
        );
        assert_eq!(meshes[0].uv, vec![[0.25, 0.75], [0.5, 0.25], [0.75, 0.125]]);
    }

    #[test]
    fn synthetic_material_grouping() {
        let mut spec = default_spec();
        spec.verts = (0..6)
            .map(|i| {
                VertSpec::new(
                    [i as f32, 0.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [i as f32 * 0.125, 0.0],
                )
            })
            .collect();
        spec.meshes = vec![
            MeshSpec {
                skinref: 0,
                orig_ids: vec![0, 1, 2],
                indices: vec![0, 1, 2],
            },
            MeshSpec {
                skinref: 0,
                orig_ids: vec![0, 1, 2],
                indices: vec![0, 1, 2],
            },
        ];
        let (mdl, vvd, vtx) = build_trio(&spec);
        let meshes = load_meshes(&mdl, &vvd, &vtx).expect("two-mesh same-material trio parses");
        assert_eq!(meshes.len(), 1, "same-material meshes merge");
        assert_eq!(meshes[0].positions.len(), 6);
        assert_eq!(meshes[0].indices, vec![0, 1, 2, 3, 4, 5]);

        // Different skinrefs -> separate meshes.
        spec.textures = vec!["mat_a".to_string(), "mat_b".to_string()];
        spec.meshes[1].skinref = 1;
        let (mdl, vvd, vtx) = build_trio(&spec);
        let meshes = load_meshes(&mdl, &vvd, &vtx).expect("two-material trio parses");
        assert_eq!(meshes.len(), 2);
        assert_eq!(meshes[0].material, "models/test/mat_a");
        assert_eq!(meshes[1].material, "models/test/mat_b");
        assert_eq!(meshes[1].positions[0], [3.0, 0.0, 0.0]);
    }

    #[test]
    fn malformed_headers_and_counts() {
        let spec = default_spec();
        let (mdl, vvd, vtx) = build_trio(&spec);

        // Bad magics (MDL and VVD; VTX has no magic, its version word is below).
        let mut bad = mdl.clone();
        bad[0] = b'X';
        assert!(matches!(
            load_meshes(&bad, &vvd, &vtx),
            Err(MdlError::BadMagic(_))
        ));
        let mut bad = vvd.clone();
        bad[0] = b'X';
        assert!(matches!(
            load_meshes(&mdl, &bad, &vtx),
            Err(MdlError::BadMagic(_))
        ));

        // Wrong versions.
        for (which, version) in [(0, 43), (0, 50), (1, 5), (2, 6)] {
            let (mut m, mut d, mut t) = (mdl.clone(), vvd.clone(), vtx.clone());
            match which {
                0 => w_i32(&mut m, 0x04, version),
                1 => w_i32(&mut d, 0x04, version),
                _ => w_i32(&mut t, 0x00, version),
            }
            assert!(
                matches!(load_meshes(&m, &d, &t), Err(MdlError::UnsupportedVersion(v)) if v == version),
                "file {which} version {version} must be UnsupportedVersion"
            );
        }

        // Checksum mismatch.
        let mut bad = vvd.clone();
        w_u32(&mut bad, 0x08, CHECKSUM ^ 1);
        assert!(load_meshes(&mdl, &bad, &vtx).is_err());
        let mut bad = vtx.clone();
        w_u32(&mut bad, 0x10, CHECKSUM ^ 1);
        assert!(load_meshes(&mdl, &vvd, &bad).is_err());

        // Absurd counts/offsets in the MDL header.
        for off in [0xCCusize, 0xD4, 0xE8] {
            let mut bad = mdl.clone();
            w_i32(&mut bad, off, i32::MAX);
            assert!(
                load_meshes(&bad, &vvd, &vtx).is_err(),
                "mdl count at {off:#x} = i32::MAX"
            );
        }
        let mut bad = mdl.clone();
        w_i32(&mut bad, 0xEC, i32::MAX); // bodypartindex
        assert!(load_meshes(&bad, &vvd, &vtx).is_err());

        // Absurd VTX counts: strip-group count huge.
        let mut bad = vtx.clone();
        // vtx mesh record is at 36+8+8+12 = 64 in the synthetic layout.
        w_i32(&mut bad, 64, i32::MAX);
        assert!(
            load_meshes(&mdl, &vvd, &bad).is_err(),
            "numStripGroups = i32::MAX"
        );

        // Index out of range: set the single strip index to 999.
        let mut bad_spec = default_spec();
        bad_spec.meshes[0].indices = vec![0, 1, 999];
        let (m2, d2, t2) = build_trio(&bad_spec);
        assert!(
            load_meshes(&m2, &d2, &t2).is_err(),
            "index 999 with 3 verts"
        );

        // origMeshVertID out of range (points past the VVD vertex block).
        let mut bad_spec = default_spec();
        bad_spec.meshes[0].orig_ids = vec![0, 1, 300];
        let (m2, d2, t2) = build_trio(&bad_spec);
        assert!(
            load_meshes(&m2, &d2, &t2).is_err(),
            "origMeshVertID 300 with 3 verts"
        );

        // Absurd fixup source.
        let mut bad_spec = default_spec();
        bad_spec.fixups = vec![(0, 1_000_000, 3)];
        let (m2, d2, t2) = build_trio(&bad_spec);
        assert!(load_meshes(&m2, &d2, &t2).is_err(), "fixup source past VVD");

        // Empty inputs.
        assert!(matches!(
            load_meshes(&[], &vvd, &vtx),
            Err(MdlError::TooShort)
        ));
        assert!(load_meshes(&mdl, &[], &vtx).is_err());
        assert!(load_meshes(&mdl, &vvd, &[]).is_err());
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % (n.max(1) as u64)) as usize
        }
    }

    #[test]
    fn truncation_and_corruption_never_panic() {
        let spec = default_spec();
        let (mdl, vvd, vtx) = build_trio(&spec);

        // Every proper MDL prefix cuts needed data (texture names are last).
        for len in 0..mdl.len() {
            assert!(
                load_meshes(&mdl[..len], &vvd, &vtx).is_err(),
                "mdl prefix {len}"
            );
        }
        // Every proper VTX prefix cuts needed data (material list is last).
        for len in 0..vtx.len() {
            assert!(
                load_meshes(&mdl, &vvd, &vtx[..len]).is_err(),
                "vtx prefix {len}"
            );
        }
        // VVD prefixes that cut the vertex block must error; prefixes that
        // only cut the (unused) tangent tail may succeed but must not panic.
        let vertex_end = 64 + 3 * 48;
        for len in 0..vertex_end {
            assert!(
                load_meshes(&mdl, &vvd[..len], &vtx).is_err(),
                "vvd prefix {len}"
            );
        }
        for len in vertex_end..=vvd.len() {
            let _ = load_meshes(&mdl, &vvd[..len], &vtx);
        }

        // LCG-driven random truncations of all three files at once.
        let mut lcg = Lcg(0x853c_49e6_748f_ea9b);
        for _ in 0..2000 {
            let m = &mdl[..lcg.below(mdl.len())];
            let d = &vvd[..lcg.below(vvd.len())];
            let t = &vtx[..lcg.below(vtx.len())];
            let _ = load_meshes(m, d, t);
        }
        // LCG-driven random byte corruption of full-length files.
        for _ in 0..2000 {
            let (mut m, mut d, mut t) = (mdl.clone(), vvd.clone(), vtx.clone());
            for _ in 0..1 + lcg.below(8) {
                let (buf, off) = match lcg.below(3) {
                    0 => {
                        let off = lcg.below(m.len());
                        (&mut m, off)
                    }
                    1 => {
                        let off = lcg.below(d.len());
                        (&mut d, off)
                    }
                    _ => {
                        let off = lcg.below(t.len());
                        (&mut t, off)
                    }
                };
                buf[off] ^= (1 + lcg.below(255)) as u8;
            }
            let _ = load_meshes(&m, &d, &t);
        }
    }

    // ---------- HL2_DIR-gated real-content tests ----------

    fn hl2_dir() -> Option<PathBuf> {
        std::env::var_os("HL2_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    }

    fn open_misc(hl2: &std::path::Path) -> asset_vpk::VpkArchive {
        let dir_vpk = hl2.join("hl2").join("hl2_misc_dir.vpk");
        asset_vpk::VpkArchive::open(&dir_vpk)
            .unwrap_or_else(|e| panic!("opening {}: {e}", dir_vpk.display()))
    }

    fn load_hl2_model(
        archive: &asset_vpk::VpkArchive,
        model_path: &str,
    ) -> Result<Vec<ModelMesh>, String> {
        let lower = model_path.replace('\\', "/").to_lowercase();
        let base = lower
            .strip_suffix(".mdl")
            .ok_or_else(|| format!("not an .mdl path: {model_path}"))?;
        let mdl = archive
            .read_path(&format!("{base}.mdl"))
            .map_err(|e| e.to_string())?;
        let vvd = archive
            .read_path(&format!("{base}.vvd"))
            .map_err(|e| e.to_string())?;
        let vtx_path = if archive.find(&format!("{base}.dx90.vtx")).is_some() {
            format!("{base}.dx90.vtx")
        } else {
            format!("{base}.vtx")
        };
        let vtx = archive.read_path(&vtx_path).map_err(|e| e.to_string())?;
        load_meshes(&mdl, &vvd, &vtx).map_err(|e| e.to_string())
    }

    fn assert_meshes_sane(model: &str, meshes: &[ModelMesh]) {
        assert!(!meshes.is_empty(), "{model}: expected at least one mesh");
        let mut verts = 0usize;
        let mut indices = 0usize;
        for mesh in meshes {
            assert!(!mesh.material.is_empty(), "{model}: empty material name");
            assert_eq!(
                mesh.positions.len(),
                mesh.normals.len(),
                "{model}: normals parallel"
            );
            assert_eq!(mesh.positions.len(), mesh.uv.len(), "{model}: uv parallel");
            assert_eq!(mesh.indices.len() % 3, 0, "{model}: indices multiple of 3");
            for p in &mesh.positions {
                assert!(
                    p.iter().all(|c| c.is_finite()),
                    "{model}: non-finite position {p:?}"
                );
            }
            for p in &mesh.normals {
                assert!(
                    p.iter().all(|c| c.is_finite()),
                    "{model}: non-finite normal {p:?}"
                );
            }
            for p in &mesh.uv {
                assert!(
                    p.iter().all(|c| c.is_finite()),
                    "{model}: non-finite uv {p:?}"
                );
            }
            for i in &mesh.indices {
                assert!(
                    (*i as usize) < mesh.positions.len(),
                    "{model}: index {i} out of range"
                );
            }
            verts += mesh.positions.len();
            indices += mesh.indices.len();
        }
        assert!(verts > 0, "{model}: no vertices");
        assert!(indices >= 3, "{model}: no triangles");
    }

    #[test]
    fn hl2_reference_props() {
        let Some(hl2) = hl2_dir() else {
            eprintln!("HL2_DIR unset: skipping real-content reference-prop test");
            return;
        };
        let archive = open_misc(&hl2);
        // (path, expected LOD0 strip vertices, expected triangles) — counted
        // from the shipped DX90 VTX strip groups.
        let cases: [(&str, usize, usize); 4] = [
            ("models/props_trainstation/Ceiling_Truss001a.mdl", 764, 622),
            ("models/props_wasteland/prison_lamp001b.mdl", 224, 262),
            ("models/props_trainstation/BenchOutdoor01a.mdl", 490, 348),
            ("models/props_c17/oildrum001.mdl", 270, 252),
        ];
        for (path, want_verts, want_tris) in cases {
            let meshes = load_hl2_model(&archive, path)
                .unwrap_or_else(|e| panic!("{path}: load failed: {e}"));
            assert_meshes_sane(path, &meshes);
            let verts: usize = meshes.iter().map(|m| m.positions.len()).sum();
            let tris: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
            eprintln!(
                "{path}: {} mesh(es), {verts} verts, {tris} tris, materials {:?}",
                meshes.len(),
                meshes
                    .iter()
                    .map(|m| m.material.as_str())
                    .collect::<Vec<_>>()
            );
            assert_eq!(verts, want_verts, "{path}: LOD0 vertex count");
            assert_eq!(tris, want_tris, "{path}: LOD0 triangle count");
        }
    }

    #[test]
    fn hl2_trainstation_props_census() {
        let Some(hl2) = hl2_dir() else {
            eprintln!("HL2_DIR unset: skipping trainstation props census");
            return;
        };
        let bsp_path = hl2.join("hl2").join("maps").join("d1_trainstation_01.bsp");
        let bsp_bytes = std::fs::read(&bsp_path)
            .unwrap_or_else(|e| panic!("reading {}: {e}", bsp_path.display()));
        let bsp = asset_bsp::BspFile::parse(&bsp_bytes).expect("parse d1_trainstation_01.bsp");
        let static_props = bsp
            .static_props()
            .expect("parse prps")
            .expect("prps sub-lump present");

        let mut models: BTreeSet<String> = BTreeSet::new();
        for entry in &static_props.dict {
            let normalized = entry.replace('\\', "/").to_lowercase();
            if normalized.contains("models/props_") {
                models.insert(normalized);
            }
        }
        eprintln!(
            "trainstation_01 references {} distinct models/props_* models",
            models.len()
        );
        assert!(
            !models.is_empty(),
            "expected props_* models in the prps dictionary"
        );

        let archive = open_misc(&hl2);
        let mut failures: Vec<String> = Vec::new();
        let mut total_verts = 0usize;
        let mut total_tris = 0usize;
        for model in &models {
            match load_hl2_model(&archive, model) {
                Ok(meshes) => {
                    let verts: usize = meshes.iter().map(|m| m.positions.len()).sum();
                    let tris: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
                    total_verts += verts;
                    total_tris += tris;
                    if meshes.is_empty() || verts == 0 || tris == 0 {
                        failures.push(format!(
                            "{model}: parsed but empty ({} meshes, {verts} verts, {tris} tris)",
                            meshes.len()
                        ));
                    }
                }
                Err(e) => failures.push(format!("{model}: {e}")),
            }
        }
        let ok = models.len() - failures.len();
        eprintln!(
            "census: {ok}/{} models/props_* parsed ({:.1}%), {total_verts} verts, {total_tris} tris total",
            models.len(),
            100.0 * ok as f64 / models.len() as f64
        );
        for f in &failures {
            eprintln!("  FAILED: {f}");
        }
        assert!(
            failures.is_empty(),
            "{}/{} trainstation props failed to parse:\n{}",
            failures.len(),
            models.len(),
            failures.join("\n")
        );
    }
}
