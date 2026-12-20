//! StudioMDL animation tables and skinned mesh extraction.
//!
//! [`crate::load_meshes`] stays the small static-prop entry point (LOD0,
//! merged by material, no bone weights). This module adds the parsed
//! tables needed by the animation runtime ([`parse_tables`]) and a richer
//! mesh extractor ([`load_studio_meshes`]) that keeps body-part/submodel
//! identity, skinref indices and per-vertex bone influences.
//!
//! Format sources, in trust order: shipped HL2 bytes (census of all 2209
//! `hl2_misc` `.mdl` files: versions 44–48), Source SDK 2013 headers
//! (`public/studio.h`, `public/optimize.h`) read as a layout
//! specification, and noclip.website `Studio.ts` for semantic
//! cross-checks. All code here is original Rust.
//!
//! # Version handling
//!
//! MDL versions `44..=49` are accepted. `mstudioseqdesc_t` has stride 0xD4
//! for every shipped version 44–48 (verified against real sequences in v44
//! weapons and v48 NPCs), bones 0xD8, animdesc 0x64, events 0x50,
//! attachments 0x5C, pose parameters 0x14.
//!
//! `mstudioanimdesc_t.sectionframes` is only meaningful for version >= 46
//! (Source zeroes sectioned data from older files); for older versions
//! sections are ignored and animblock/animindex are used as-is. VTX strip
//! groups/strips grow by 8 bytes for MDL version >= 49. Header fields newer
//! than the v44 layout (`studiohdr2index`, fixed-point flex scale) are not
//! read; tables through anim blocks are at stable offsets in every shipped
//! version.
//!
//! # Skinned vertex extraction
//!
//! VVD vertices carry three weights + bone indices (48-byte records).
//! VTX strip vertices select a weight slot (`boneWeightIndex`) and a
//! hardware bone slot (`boneID`). For `IS_HWSKINNED` strip groups the
//! slot maps to a global bone through the strip's cumulative
//! `BoneStateChange` table; otherwise the slot is the global bone. We
//! resolve every strip's references into fresh output vertices using its
//! own table, so multi-strip meshes and per-strip table differences are
//! handled without relying on shared hardware slots.
//!
//! Every offset/count is bounds-checked with checked arithmetic; no
//! `unsafe`; malformed bytes return [`StudioError`], never panic.

use thiserror::Error;

use crate::{
    Fixup, MDL_BODYPART_STRIDE, MDL_BONE_STRIDE, MDL_HEADER_MIN, MDL_MESH_STRIDE, MDL_MODEL_STRIDE,
    MDL_TEXTURE_STRIDE, VTX_HEADER_SIZE, VTX_MESH_STRIDE, VTX_STRIP_GROUP_STRIDE, VTX_STRIP_STRIDE,
    VTX_TOPOLOGY_EXTRA, VTX_VERTEX_STRIDE, VVD_HEADER_SIZE, VVD_VERTEX_STRIDE, cstr_at,
    join_material, normalize_seps, rel, remap_vertex,
};

#[derive(Debug, Error)]
pub enum StudioError {
    #[error("file too short")]
    TooShort,
    #[error("bad magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported version {0}")]
    UnsupportedVersion(i32),
    #[error("corrupt studio data: {0}")]
    Corrupt(String),
}

fn corrupt(message: impl Into<String>) -> StudioError {
    StudioError::Corrupt(message.into())
}

impl From<crate::MdlError> for StudioError {
    fn from(error: crate::MdlError) -> Self {
        corrupt(error.to_string())
    }
}

// ---- checked primitive reads ----

fn u8_at(data: &[u8], off: usize, ctx: &str) -> Result<u8, StudioError> {
    data.get(off)
        .copied()
        .ok_or_else(|| corrupt(format!("truncated {ctx}: byte at {off} outside file")))
}

fn u16_at(data: &[u8], off: usize, ctx: &str) -> Result<u16, StudioError> {
    let end = off
        .checked_add(2)
        .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?;
    let b = data
        .get(off..end)
        .ok_or_else(|| corrupt(format!("truncated {ctx}: u16 at {off} outside file")))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn i16_at(data: &[u8], off: usize, ctx: &str) -> Result<i16, StudioError> {
    Ok(u16_at(data, off, ctx)? as i16)
}

fn u32_at(data: &[u8], off: usize, ctx: &str) -> Result<u32, StudioError> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?;
    let b = data
        .get(off..end)
        .ok_or_else(|| corrupt(format!("truncated {ctx}: u32 at {off} outside file")))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn i32_at(data: &[u8], off: usize, ctx: &str) -> Result<i32, StudioError> {
    Ok(u32_at(data, off, ctx)? as i32)
}

fn f32_at(data: &[u8], off: usize, ctx: &str) -> Result<f32, StudioError> {
    Ok(f32::from_bits(u32_at(data, off, ctx)?))
}

fn f32x3_at(data: &[u8], off: usize, ctx: &str) -> Result<[f32; 3], StudioError> {
    Ok([
        f32_at(data, off, ctx)?,
        f32_at(data, off + 4, ctx)?,
        f32_at(data, off + 8, ctx)?,
    ])
}

fn f32x4_at(data: &[u8], off: usize, ctx: &str) -> Result<[f32; 4], StudioError> {
    Ok([
        f32_at(data, off, ctx)?,
        f32_at(data, off + 4, ctx)?,
        f32_at(data, off + 8, ctx)?,
        f32_at(data, off + 12, ctx)?,
    ])
}

fn f32x12_at(data: &[u8], off: usize, ctx: &str) -> Result<[f32; 12], StudioError> {
    let mut out = [0.0f32; 12];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = f32_at(data, off + i * 4, ctx)?;
    }
    Ok(out)
}

/// Non-negative `i32` count → `usize`.
fn count_i32(value: i32, ctx: &str) -> Result<usize, StudioError> {
    usize::try_from(value).map_err(|_| corrupt(format!("{ctx} is negative ({value})")))
}

/// Validate `count` records of `stride` bytes at `start`; returns end offset.
fn check_array(
    start: usize,
    count: usize,
    stride: usize,
    len: usize,
    ctx: &str,
) -> Result<usize, StudioError> {
    let total = count
        .checked_mul(stride)
        .ok_or_else(|| corrupt(format!("{ctx} size overflow")))?;
    let end = start
        .checked_add(total)
        .ok_or_else(|| corrupt(format!("{ctx} offset overflow")))?;
    if end > len {
        return Err(corrupt(format!(
            "{ctx}: {count} records x {stride} bytes at {start} runs past end of {len}-byte file"
        )));
    }
    Ok(end)
}

/// Validate a header table with count at `count_off` and absolute offset
/// at `index_off`. An offset of -1 is tolerated when the count is 0.
fn table_span(
    data: &[u8],
    count_off: usize,
    index_off: usize,
    stride: usize,
    count_ctx: &str,
    ctx: &str,
) -> Result<(usize, usize), StudioError> {
    let count = count_i32(i32_at(data, count_off, count_ctx)?, count_ctx)?;
    if count == 0 {
        return Ok((0, 0));
    }
    let base = count_i32(i32_at(data, index_off, ctx)?, ctx)?;
    check_array(base, count, stride, data.len(), ctx)?;
    Ok((base, count))
}

/// Checked relative offset (`base + delta`) with this module's error type.
fn rel_data(_data: &[u8], base: usize, delta: i32, ctx: &str) -> Result<usize, StudioError> {
    Ok(rel(base, delta, ctx)?)
}

fn cstr_rel(data: &[u8], base: usize, delta: i32, ctx: &str) -> Result<String, StudioError> {
    if delta == 0 {
        return Ok(String::new());
    }
    let off = rel(base, delta, ctx)?;
    Ok(cstr_at(data, off, ctx)?)
}

fn cstr_abs(data: &[u8], off: usize, ctx: &str) -> Result<String, StudioError> {
    cstr_at(data, off, ctx).map_err(|e| corrupt(format!("{ctx}: {e}")))
}

// ---- strided record views ----

const BONE_CONTROLLER_STRIDE: usize = 0x38;
const HITBOX_SET_STRIDE: usize = 0x0C;
const HITBOX_STRIDE: usize = 0x44;
const ANIMDESC_STRIDE: usize = 0x64;
const ANIM_BLOCK_STRIDE: usize = 0x08;
const MOVEMENT_STRIDE: usize = 0x24;
const EVENT_STRIDE: usize = 0x50;
const ATTACHMENT_STRIDE: usize = 0x5C;
const SEQDESC_STRIDE: usize = 0xD4;
const AUTOLAYER_STRIDE: usize = 0x18;
const IKLOCK_STRIDE: usize = 0x20;
const IKCHAIN_STRIDE: usize = 0x10;
const IKLINK_STRIDE: usize = 0x1C;
const POSEPARAM_STRIDE: usize = 0x14;
const FLEXDESC_STRIDE: usize = 0x04;
const FLEXCONTROLLER_STRIDE: usize = 0x14;
const FLEXRULE_STRIDE: usize = 0x0C;
const INCLUDE_MODEL_STRIDE: usize = 0x08;
const ANIMSECTION_STRIDE: usize = 0x08;
const EYEBALL_STRIDE: usize = 0xAC;

/// `mstudiomesh_t.materialtype` value marking an eyeball surface mesh; its
/// `materialparam` is the index into the owning submodel's eyeball table.
pub const MESH_MATERIAL_TYPE_EYEBALL: i32 = 1;

// ---- public table types ----

#[derive(Debug, Clone, PartialEq)]
pub struct Bone {
    pub name: String,
    pub parent: i32,
    pub bone_controller: [i32; 6],
    pub pos: [f32; 3],
    pub quat: [f32; 4],
    pub rot: [f32; 3],
    pub pos_scale: [f32; 3],
    pub rot_scale: [f32; 3],
    /// Row-major 3x4 bind pose → bone-local transform (12 floats).
    pub pose_to_bone: [f32; 12],
    pub q_alignment: [f32; 4],
    pub flags: i32,
    pub proc_type: i32,
    pub proc_index: i32,
    pub physics_bone: i32,
    pub surface_prop: String,
    pub contents: i32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneController {
    pub bone: i32,
    pub kind: i32,
    pub start: f32,
    pub end: f32,
    pub rest: i32,
    pub input_field: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Hitbox {
    pub bone: i32,
    pub group: i32,
    pub bb_min: [f32; 3],
    pub bb_max: [f32; 3],
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HitboxSet {
    pub name: String,
    pub hitboxes: Vec<Hitbox>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceEvent {
    /// Cycle position in `[0, 1]`.
    pub cycle: f32,
    /// Raw event id (`AE_*` numeric space).
    pub event: i32,
    pub event_type: i32,
    pub options: String,
    pub event_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AutoLayer {
    pub sequence: i16,
    pub pose: i16,
    pub flags: i32,
    pub start: f32,
    pub peak: f32,
    pub tail: f32,
    pub end: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IkLock {
    pub chain: i32,
    pub pos_weight: f32,
    pub local_q_weight: f32,
    pub flags: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IkChain {
    pub name: String,
    pub link_type: i32,
    pub bones: Vec<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Movement {
    pub end_frame: i32,
    pub motion_flags: i32,
    pub v0: f32,
    pub v1: f32,
    pub angle: f32,
    pub vector: [f32; 3],
    pub position: [f32; 3],
}

/// One `mstudioseqdesc_t` with its referenced sub-tables decoded.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceDesc {
    pub label: String,
    pub activity_name: String,
    pub flags: i32,
    /// Raw activity id stored in the file (runtime remap is up to the game).
    pub activity: i32,
    pub act_weight: i32,
    pub events: Vec<SequenceEvent>,
    pub bb_min: [f32; 3],
    pub bb_max: [f32; 3],
    pub num_blends: i32,
    /// Blend grid (row-major `groupsize[0] * groupsize[1]`) of anim indices.
    pub anim_indices: Vec<i32>,
    pub movements: Vec<Movement>,
    pub group_size: [i32; 2],
    pub param_index: [i32; 2],
    pub param_start: [f32; 2],
    pub param_end: [f32; 2],
    pub param_parent: i32,
    pub fade_in_time: f32,
    pub fade_out_time: f32,
    pub local_entry_node: i32,
    pub local_exit_node: i32,
    pub node_flags: i32,
    pub entry_phase: f32,
    pub exit_phase: f32,
    pub last_frame: f32,
    pub next_seq: i32,
    pub pose: i32,
    pub num_ik_rules: i32,
    pub auto_layers: Vec<AutoLayer>,
    pub weight_list: Vec<f32>,
    pub pose_keys: Vec<f32>,
    pub ik_locks: Vec<IkLock>,
    pub key_values: Vec<u8>,
    pub cycle_pose_index: i32,
    pub activity_modifiers: Vec<String>,
}

impl SequenceDesc {
    pub fn is_looping(&self) -> bool {
        self.flags & SEQ_FLAG_LOOPING != 0
    }

    /// Clamped blend-grid anim index at grid cell `(x, y)`.
    pub fn anim_at(&self, x: i32, y: i32) -> i32 {
        let gx = self.group_size[0];
        let gy = self.group_size[1];
        if gx <= 0 || gy <= 0 || self.anim_indices.is_empty() {
            return 0;
        }
        let cx = x.clamp(0, gx - 1);
        let cy = y.clamp(0, gy - 1);
        let idx = (cy as usize) * (gx as usize) + cx as usize;
        self.anim_indices.get(idx).copied().unwrap_or(0)
    }
}

pub const SEQ_FLAG_LOOPING: i32 = 0x01;
pub const SEQ_FLAG_AUTOADVANCE: i32 = 0x40;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimSection {
    pub anim_block: i32,
    pub anim_index: i32,
}

/// One `mstudioanimdesc_t`. Track data lives in the MDL (block 0) or in
/// an external `.ani` file (block > 0), resolved by the caller.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimDesc {
    /// File offset of this `mstudioanimdesc_t` record (needed to resolve
    /// `anim_block == 0` track offsets relative to the record).
    pub record_offset: usize,
    pub name: String,
    pub fps: f32,
    pub flags: i32,
    pub num_frames: i32,
    pub anim_block: i32,
    pub anim_index: i32,
    pub section_frames: i32,
    pub sections: Vec<AnimSection>,
    pub num_movements: i32,
    pub num_ik_rules: i32,
    pub num_local_hierarchy: i32,
    pub zero_frame_span: i16,
    pub zero_frame_count: i16,
    pub zero_frame_index: i32,
}

pub const ANIM_FLAG_LOOPING: i32 = 0x01;
pub const ANIM_FLAG_DELTA: i32 = 0x04;
pub const ANIM_FLAG_ALLZEROS: i32 = 0x08;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimBlock {
    pub data_start: u32,
    pub data_end: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Attachment {
    pub name: String,
    pub flags: u32,
    pub local_bone: i32,
    /// Row-major 3x4 local attachment transform (12 floats).
    pub local: [f32; 12],
}

/// One `mstudioeyeball_t` record from a body-part submodel.
#[derive(Debug, Clone, PartialEq)]
pub struct Eyeball {
    pub name: String,
    pub body_part: u16,
    pub submodel: u16,
    /// Bone whose local space defines `origin`/`up`/`forward`.
    pub bone: i32,
    /// Eye center in the eyeball bone's local space.
    pub origin: [f32; 3],
    /// Horizontal gaze offset (Source `zoffset`).
    pub z_offset: f32,
    pub radius: f32,
    /// Up vector in the eyeball bone's local space.
    pub up: [f32; 3],
    /// Forward vector in the eyeball bone's local space.
    pub forward: [f32; 3],
    /// Texture-table index field (`texture`; often 0/unused in shipped files).
    pub texture: i32,
    pub iris_scale: f32,
    pub upper_flex_desc: [i32; 3],
    pub lower_flex_desc: [i32; 3],
    pub upper_target: [f32; 3],
    pub lower_target: [f32; 3],
    pub upper_lid_flex_desc: i32,
    pub lower_lid_flex_desc: i32,
    pub non_facs: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PoseParam {
    pub name: String,
    pub flags: i32,
    pub start: f32,
    pub end: f32,
    pub looping_range: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlexDesc {
    pub name: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlexController {
    pub name: String,
    pub kind: String,
    pub min: f32,
    pub max: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FlexRule {
    pub flex: i32,
    pub num_ops: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyPartInfo {
    pub name: String,
    pub base: i32,
    pub num_models: i32,
}

/// All studio tables decoded from one MDL file (no external `.ani` or
/// include-model resolution — that is the animation runtime's job).
#[derive(Debug, Clone, PartialEq)]
pub struct StudioTables {
    pub version: i32,
    pub checksum: u32,
    pub name: String,
    pub flags: u32,
    pub eye_position: [f32; 3],
    pub illum_position: [f32; 3],
    pub hull_min: [f32; 3],
    pub hull_max: [f32; 3],
    pub view_bb_min: [f32; 3],
    pub view_bb_max: [f32; 3],
    pub bones: Vec<Bone>,
    pub bone_controllers: Vec<BoneController>,
    pub hitbox_sets: Vec<HitboxSet>,
    pub anims: Vec<AnimDesc>,
    pub sequences: Vec<SequenceDesc>,
    pub attachments: Vec<Attachment>,
    pub flex_descs: Vec<FlexDesc>,
    pub flex_controllers: Vec<FlexController>,
    pub flex_rules: Vec<FlexRule>,
    pub ik_chains: Vec<IkChain>,
    pub pose_params: Vec<PoseParam>,
    /// Resolved material names per texture-table entry (joined onto the
    /// first `$cdmaterials` dir, see the crate docs).
    pub materials: Vec<String>,
    /// Raw texture names per texture-table entry (before joining onto a
    /// `$cdmaterials` search dir). Engines search every entry of
    /// `cd_materials` for these names; with multiple dirs the first-dir
    /// join in `materials` may not be the real VMT location.
    pub raw_texture_names: Vec<String>,
    pub cd_materials: Vec<String>,
    /// Flattened skin table: `skin_families * num_skin_ref` u16 texture indices.
    pub skin_table: Vec<u16>,
    pub num_skin_ref: usize,
    pub num_skin_families: usize,
    pub body_parts: Vec<BodyPartInfo>,
    /// Decoded eyeball records from every body-part submodel, in table order.
    pub eyeballs: Vec<Eyeball>,
    pub include_models: Vec<String>,
    pub anim_block_name: String,
    pub anim_blocks: Vec<AnimBlock>,
    pub surface_prop: String,
    pub key_values: Vec<u8>,
    pub mass: f32,
    pub contents: i32,
}

impl StudioTables {
    pub fn skin_family_count(&self) -> usize {
        self.num_skin_families
    }

    /// Resolve a mesh `skinref` (the MDL mesh `material` field) to a
    /// resolved material name for skin family `skin`.
    pub fn material_for_skin_ref(&self, skin_ref: usize, skin: usize) -> Option<&str> {
        let tex = if self.num_skin_ref > 0 && self.num_skin_families > 0 {
            if skin_ref >= self.num_skin_ref {
                return None;
            }
            let family = skin.min(self.num_skin_families - 1);
            let idx = family
                .checked_mul(self.num_skin_ref)?
                .checked_add(skin_ref)?;
            usize::from(*self.skin_table.get(idx)?)
        } else {
            skin_ref
        };
        self.materials.get(tex).map(String::as_str)
    }

    pub fn bone_index(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    pub fn attachment_index(&self, name: &str) -> Option<usize> {
        self.attachments
            .iter()
            .position(|a| a.name.eq_ignore_ascii_case(name))
    }
}

/// Parse the MDL studio header and all animation/skeleton/material tables.
pub fn parse_tables(mdl: &[u8]) -> Result<StudioTables, StudioError> {
    if mdl.len() < 8 {
        return Err(StudioError::TooShort);
    }
    let magic: [u8; 4] = [mdl[0], mdl[1], mdl[2], mdl[3]];
    if magic != *b"IDST" {
        return Err(StudioError::BadMagic(magic));
    }
    let version = i32_at(mdl, 0x04, "mdl version")?;
    if !(44..=49).contains(&version) {
        return Err(StudioError::UnsupportedVersion(version));
    }
    if mdl.len() < MDL_HEADER_MIN {
        return Err(StudioError::TooShort);
    }
    let checksum = u32_at(mdl, 0x08, "mdl checksum")?;
    // The name field is a fixed 64-byte buffer, not necessarily NUL-terminated.
    let name = {
        let raw = mdl.get(0x0C..0x0C + 64).unwrap_or(&[]);
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        String::from_utf8_lossy(&raw[..end]).into_owned()
    };
    let eye_position = f32x3_at(mdl, 0x50, "mdl eyeposition")?;
    let illum_position = f32x3_at(mdl, 0x5C, "mdl illumposition")?;
    let hull_min = f32x3_at(mdl, 0x68, "mdl hull_min")?;
    let hull_max = f32x3_at(mdl, 0x74, "mdl hull_max")?;
    let view_bb_min = f32x3_at(mdl, 0x80, "mdl view_bbmin")?;
    let view_bb_max = f32x3_at(mdl, 0x8C, "mdl view_bbmax")?;
    let flags = u32_at(mdl, 0x98, "mdl flags")?;

    // ---- header table spans (offsets may be -1 when the count is 0) ----
    let (bone_index, num_bones) =
        table_span(mdl, 0x9C, 0xA0, MDL_BONE_STRIDE, "numbones", "bones")?;
    let (bone_controller_index, num_bone_controllers) = table_span(
        mdl,
        0xA4,
        0xA8,
        BONE_CONTROLLER_STRIDE,
        "numbonecontrollers",
        "bone controllers",
    )?;
    let (hitbox_set_index, num_hitbox_sets) = table_span(
        mdl,
        0xAC,
        0xB0,
        HITBOX_SET_STRIDE,
        "numhitboxsets",
        "hitbox sets",
    )?;
    let (local_anim_index, num_local_anims) = table_span(
        mdl,
        0xB4,
        0xB8,
        ANIMDESC_STRIDE,
        "numlocalanim",
        "anim descs",
    )?;
    let (local_seq_index, num_local_seqs) = table_span(
        mdl,
        0xBC,
        0xC0,
        SEQDESC_STRIDE,
        "numlocalseq",
        "sequence descs",
    )?;
    let (texture_index, num_textures) = table_span(
        mdl,
        0xCC,
        0xD0,
        MDL_TEXTURE_STRIDE,
        "numtextures",
        "textures",
    )?;
    let (cd_index, num_cd) = table_span(mdl, 0xD4, 0xD8, 4, "numcdtextures", "cd textures")?;
    let num_skin_ref = count_i32(i32_at(mdl, 0xDC, "numskinref")?, "numskinref")?;
    let num_skin_families = count_i32(i32_at(mdl, 0xE0, "numskinfamilies")?, "numskinfamilies")?;
    let skin_count = num_skin_ref
        .checked_mul(num_skin_families)
        .ok_or_else(|| corrupt("skin table size overflow"))?;
    let (skin_index, _) = if skin_count == 0 {
        (0, 0)
    } else {
        let base = count_i32(i32_at(mdl, 0xE4, "skinindex")?, "skinindex")?;
        check_array(base, skin_count, 2, mdl.len(), "skin table")?;
        (base, skin_count)
    };
    let (body_part_index, num_body_parts) = table_span(
        mdl,
        0xE8,
        0xEC,
        MDL_BODYPART_STRIDE,
        "numbodyparts",
        "body parts",
    )?;
    let (attachment_index, num_attachments) = table_span(
        mdl,
        0xF0,
        0xF4,
        ATTACHMENT_STRIDE,
        "numlocalattachments",
        "attachments",
    )?;
    let (flex_desc_index, num_flex_desc) = table_span(
        mdl,
        0x104,
        0x108,
        FLEXDESC_STRIDE,
        "numflexdesc",
        "flex descs",
    )?;
    let (flex_controller_index, num_flex_controllers) = table_span(
        mdl,
        0x10C,
        0x110,
        FLEXCONTROLLER_STRIDE,
        "numflexcontrollers",
        "flex controllers",
    )?;
    let (flex_rule_index, num_flex_rules) = table_span(
        mdl,
        0x114,
        0x118,
        FLEXRULE_STRIDE,
        "numflexrules",
        "flex rules",
    )?;
    let (ik_chain_index, num_ik_chains) = table_span(
        mdl,
        0x11C,
        0x120,
        IKCHAIN_STRIDE,
        "numikchains",
        "ik chains",
    )?;
    let (pose_param_index, num_pose_params) = table_span(
        mdl,
        0x12C,
        0x130,
        POSEPARAM_STRIDE,
        "numlocalposeparameters",
        "pose params",
    )?;

    let surface_prop_index = i32_at(mdl, 0x134, "surfacepropindex")?;
    let surface_prop = if surface_prop_index > 0 {
        cstr_abs(mdl, surface_prop_index as usize, "surfaceprop").unwrap_or_default()
    } else {
        String::new()
    };
    let key_value_index = i32_at(mdl, 0x138, "keyvalueindex")?;
    let key_value_size = i32_at(mdl, 0x13C, "keyvaluesize")?;
    let key_values = if key_value_size > 0 && key_value_index >= 0 {
        let start = key_value_index as usize;
        let end = start
            .checked_add(key_value_size as usize)
            .ok_or_else(|| corrupt("keyvalues range overflow"))?;
        mdl.get(start..end)
            .ok_or_else(|| corrupt("keyvalues run past end of file"))?
            .to_vec()
    } else {
        Vec::new()
    };
    let mass = f32_at(mdl, 0x148, "mass")?;
    let contents = i32_at(mdl, 0x14C, "contents")?;

    let (include_model_index, num_include_models) = table_span(
        mdl,
        0x150,
        0x154,
        INCLUDE_MODEL_STRIDE,
        "numincludemodels",
        "include models",
    )?;

    // ---- external animation blocks ----
    let anim_block_name_index = i32_at(mdl, 0x15C, "szanimblocknameindex")?;
    let anim_block_name =
        if anim_block_name_index > 0 && (anim_block_name_index as usize) < mdl.len() {
            cstr_abs(mdl, anim_block_name_index as usize, "animblock name").unwrap_or_default()
        } else {
            String::new()
        };
    let (anim_block_index, num_anim_blocks) = table_span(
        mdl,
        0x160,
        0x164,
        ANIM_BLOCK_STRIDE,
        "numanimblocks",
        "anim blocks",
    )?;

    // ================= decode tables =================

    let mut bones = Vec::with_capacity(num_bones);
    for i in 0..num_bones {
        let rec = bone_index + i * MDL_BONE_STRIDE;
        let mut bone_controller = [0i32; 6];
        for (k, slot) in bone_controller.iter_mut().enumerate() {
            *slot = i32_at(mdl, rec + 8 + k * 4, "bone controller")?;
        }
        let surface_prop = {
            let off = i32_at(mdl, rec + 0xB0, "bone surfaceprop")?;
            if off == 0 {
                String::new()
            } else {
                cstr_rel(mdl, rec, off, "bone surfaceprop").unwrap_or_default()
            }
        };
        bones.push(Bone {
            name: cstr_rel(mdl, rec, i32_at(mdl, rec, "bone name")?, "bone name")?,
            parent: i32_at(mdl, rec + 4, "bone parent")?,
            bone_controller,
            pos: f32x3_at(mdl, rec + 0x20, "bone pos")?,
            quat: f32x4_at(mdl, rec + 0x2C, "bone quat")?,
            rot: f32x3_at(mdl, rec + 0x3C, "bone rot")?,
            pos_scale: f32x3_at(mdl, rec + 0x48, "bone pos scale")?,
            rot_scale: f32x3_at(mdl, rec + 0x54, "bone rot scale")?,
            pose_to_bone: f32x12_at(mdl, rec + 0x60, "bone pose_to_bone")?,
            q_alignment: f32x4_at(mdl, rec + 0x90, "bone alignment")?,
            flags: i32_at(mdl, rec + 0xA0, "bone flags")?,
            proc_type: i32_at(mdl, rec + 0xA4, "bone proctype")?,
            proc_index: i32_at(mdl, rec + 0xA8, "bone procindex")?,
            physics_bone: i32_at(mdl, rec + 0xAC, "bone physicsbone")?,
            surface_prop,
            contents: i32_at(mdl, rec + 0xB4, "bone contents")?,
        });
    }

    let mut bone_controllers = Vec::with_capacity(num_bone_controllers);
    for i in 0..num_bone_controllers {
        let rec = bone_controller_index + i * BONE_CONTROLLER_STRIDE;
        bone_controllers.push(BoneController {
            bone: i32_at(mdl, rec, "bonecontroller bone")?,
            kind: i32_at(mdl, rec + 4, "bonecontroller type")?,
            start: f32_at(mdl, rec + 8, "bonecontroller start")?,
            end: f32_at(mdl, rec + 12, "bonecontroller end")?,
            rest: i32_at(mdl, rec + 16, "bonecontroller rest")?,
            input_field: i32_at(mdl, rec + 20, "bonecontroller inputfield")?,
        });
    }

    let mut hitbox_sets = Vec::with_capacity(num_hitbox_sets);
    for i in 0..num_hitbox_sets {
        let rec = hitbox_set_index + i * HITBOX_SET_STRIDE;
        let name = cstr_rel(
            mdl,
            rec,
            i32_at(mdl, rec, "hitboxset name")?,
            "hitboxset name",
        )?;
        let count = count_i32(i32_at(mdl, rec + 4, "hitboxset count")?, "hitboxset count")?;
        let base = if count > 0 {
            let delta = i32_at(mdl, rec + 8, "hitboxset index")?;
            if delta == 0 {
                return Err(corrupt("hitboxset: zero hitbox offset with non-zero count"));
            }
            let base = rel_data(mdl, rec, delta, "hitboxset index")?;
            check_array(base, count, HITBOX_STRIDE, mdl.len(), "hitboxes")?;
            base
        } else {
            0
        };
        let mut hitboxes = Vec::with_capacity(count);
        for j in 0..count {
            let hb = base + j * HITBOX_STRIDE;
            let hb_name_off = i32_at(mdl, hb + 0x20, "hitbox name")?;
            let hb_name = if hb_name_off == 0 {
                String::new()
            } else {
                cstr_rel(mdl, hb, hb_name_off, "hitbox name").unwrap_or_default()
            };
            hitboxes.push(Hitbox {
                bone: i32_at(mdl, hb, "hitbox bone")?,
                group: i32_at(mdl, hb + 4, "hitbox group")?,
                bb_min: f32x3_at(mdl, hb + 8, "hitbox bbmin")?,
                bb_max: f32x3_at(mdl, hb + 0x14, "hitbox bbmax")?,
                name: hb_name,
            });
        }
        hitbox_sets.push(HitboxSet { name, hitboxes });
    }

    // ---- materials / cd dirs ----
    let mut cd_materials = Vec::with_capacity(num_cd);
    for i in 0..num_cd {
        let off = count_i32(
            i32_at(mdl, cd_index + i * 4, "cd texture offset")?,
            "cd texture offset",
        )?;
        cd_materials.push(cstr_abs(mdl, off, "cd texture")?);
    }
    let first_cd = cd_materials.first().map(String::as_str);
    let mut materials = Vec::with_capacity(num_textures);
    let mut raw_texture_names = Vec::with_capacity(num_textures);
    for i in 0..num_textures {
        let rec = texture_index + i * MDL_TEXTURE_STRIDE;
        let name_off = i32_at(mdl, rec, "texture name offset")?;
        let tex_name = if name_off == 0 {
            String::new()
        } else {
            cstr_rel(mdl, rec, name_off, "texture name")?
        };
        materials.push(join_material(first_cd, &tex_name));
        raw_texture_names.push(tex_name);
    }
    let mut skin_table = Vec::with_capacity(num_skin_ref * num_skin_families);
    for i in 0..num_skin_ref * num_skin_families {
        skin_table.push(u16_at(mdl, skin_index + i * 2, "skinref")?);
    }

    // ---- body part names + model eyeballs ----
    let mut body_parts = Vec::with_capacity(num_body_parts);
    let mut eyeballs: Vec<Eyeball> = Vec::new();
    for i in 0..num_body_parts {
        let rec = body_part_index + i * MDL_BODYPART_STRIDE;
        let num_models_raw = i32_at(mdl, rec + 4, "bodypart nummodels")?;
        body_parts.push(BodyPartInfo {
            name: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec, "bodypart name")?,
                "bodypart name",
            )?,
            base: i32_at(mdl, rec + 8, "bodypart base")?,
            num_models: num_models_raw,
        });
        let num_models = count_i32(num_models_raw, "bodypart nummodels")?;
        if num_models == 0 {
            continue;
        }
        let models_base = rel_data(
            mdl,
            rec,
            i32_at(mdl, rec + 0x0C, "bodypart modelindex")?,
            "bodypart models",
        )?;
        check_array(
            models_base,
            num_models,
            MDL_MODEL_STRIDE,
            mdl.len(),
            "mdl models",
        )?;
        for m in 0..num_models {
            let model_rec = models_base + m * MDL_MODEL_STRIDE;
            let num_model_eyeballs = count_i32(
                i32_at(mdl, model_rec + 0x64, "model numeyeballs")?,
                "model numeyeballs",
            )?;
            if num_model_eyeballs == 0 {
                continue;
            }
            let eyeball_base = rel_data(
                mdl,
                model_rec,
                i32_at(mdl, model_rec + 0x68, "model eyeballindex")?,
                "model eyeballs",
            )?;
            check_array(
                eyeball_base,
                num_model_eyeballs,
                EYEBALL_STRIDE,
                mdl.len(),
                "model eyeballs",
            )?;
            let body_part = u16::try_from(i).unwrap_or(u16::MAX);
            let submodel = u16::try_from(m).unwrap_or(u16::MAX);
            for e in 0..num_model_eyeballs {
                let er = eyeball_base + e * EYEBALL_STRIDE;
                let origin = f32x3_at(mdl, er + 0x08, "eyeball org")?;
                let up = f32x3_at(mdl, er + 0x1C, "eyeball up")?;
                let forward = f32x3_at(mdl, er + 0x28, "eyeball forward")?;
                let mut upper_flex_desc = [0i32; 3];
                let mut lower_flex_desc = [0i32; 3];
                for k in 0..3 {
                    upper_flex_desc[k] = i32_at(mdl, er + 0x44 + k * 4, "eyeball upperflexdesc")?;
                    lower_flex_desc[k] = i32_at(mdl, er + 0x50 + k * 4, "eyeball lowerflexdesc")?;
                }
                let mut upper_target = [0.0f32; 3];
                let mut lower_target = [0.0f32; 3];
                for k in 0..3 {
                    upper_target[k] = f32_at(mdl, er + 0x5C + k * 4, "eyeball uppertarget")?;
                    lower_target[k] = f32_at(mdl, er + 0x68 + k * 4, "eyeball lowertarget")?;
                }
                eyeballs.push(Eyeball {
                    name: cstr_rel(mdl, er, i32_at(mdl, er, "eyeball name")?, "eyeball name")?,
                    body_part,
                    submodel,
                    bone: i32_at(mdl, er + 0x04, "eyeball bone")?,
                    origin,
                    z_offset: f32_at(mdl, er + 0x14, "eyeball zoffset")?,
                    radius: f32_at(mdl, er + 0x18, "eyeball radius")?,
                    up,
                    forward,
                    texture: i32_at(mdl, er + 0x34, "eyeball texture")?,
                    iris_scale: f32_at(mdl, er + 0x3C, "eyeball irisscale")?,
                    upper_flex_desc,
                    lower_flex_desc,
                    upper_target,
                    lower_target,
                    upper_lid_flex_desc: i32_at(mdl, er + 0x74, "eyeball upperlidflexdesc")?,
                    lower_lid_flex_desc: i32_at(mdl, er + 0x78, "eyeball lowerlidflexdesc")?,
                    non_facs: u8_at(mdl, er + 0x8C, "eyeball nonfacs")? != 0,
                });
            }
        }
    }

    // ---- attachments ----
    let mut attachments = Vec::with_capacity(num_attachments);
    for i in 0..num_attachments {
        let rec = attachment_index + i * ATTACHMENT_STRIDE;
        attachments.push(Attachment {
            name: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec, "attachment name")?,
                "attachment name",
            )?,
            flags: u32_at(mdl, rec + 4, "attachment flags")?,
            local_bone: i32_at(mdl, rec + 8, "attachment bone")?,
            local: f32x12_at(mdl, rec + 0x0C, "attachment local")?,
        });
    }

    // ---- flexes ----
    let mut flex_descs = Vec::with_capacity(num_flex_desc);
    for i in 0..num_flex_desc {
        let rec = flex_desc_index + i * FLEXDESC_STRIDE;
        flex_descs.push(FlexDesc {
            name: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec, "flexdesc name")?,
                "flexdesc name",
            )?,
        });
    }
    let mut flex_controllers = Vec::with_capacity(num_flex_controllers);
    for i in 0..num_flex_controllers {
        let rec = flex_controller_index + i * FLEXCONTROLLER_STRIDE;
        flex_controllers.push(FlexController {
            kind: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec, "flexcontroller type")?,
                "flexcontroller type",
            )?,
            name: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec + 4, "flexcontroller name")?,
                "flexcontroller name",
            )?,
            min: f32_at(mdl, rec + 12, "flexcontroller min")?,
            max: f32_at(mdl, rec + 16, "flexcontroller max")?,
        });
    }
    let mut flex_rules = Vec::with_capacity(num_flex_rules);
    for i in 0..num_flex_rules {
        let rec = flex_rule_index + i * FLEXRULE_STRIDE;
        flex_rules.push(FlexRule {
            flex: i32_at(mdl, rec, "flexrule flex")?,
            num_ops: i32_at(mdl, rec + 4, "flexrule numops")?,
        });
    }

    // ---- IK chains ----
    let mut ik_chains = Vec::with_capacity(num_ik_chains);
    for i in 0..num_ik_chains {
        let rec = ik_chain_index + i * IKCHAIN_STRIDE;
        let name = cstr_rel(mdl, rec, i32_at(mdl, rec, "ikchain name")?, "ikchain name")?;
        let link_type = i32_at(mdl, rec + 4, "ikchain linktype")?;
        let num_links = count_i32(
            i32_at(mdl, rec + 8, "ikchain numlinks")?,
            "ikchain numlinks",
        )?;
        let mut links = Vec::with_capacity(num_links);
        if num_links > 0 {
            let links_base = rel_data(
                mdl,
                rec,
                i32_at(mdl, rec + 12, "ikchain linkindex")?,
                "ikchain linkindex",
            )?;
            check_array(links_base, num_links, IKLINK_STRIDE, mdl.len(), "ik links")?;
            for j in 0..num_links {
                links.push(i32_at(mdl, links_base + j * IKLINK_STRIDE, "ik link bone")?);
            }
        }
        ik_chains.push(IkChain {
            name,
            link_type,
            bones: links,
        });
    }

    // ---- pose params ----
    let mut pose_params = Vec::with_capacity(num_pose_params);
    for i in 0..num_pose_params {
        let rec = pose_param_index + i * POSEPARAM_STRIDE;
        pose_params.push(PoseParam {
            name: cstr_rel(
                mdl,
                rec,
                i32_at(mdl, rec, "poseparam name")?,
                "poseparam name",
            )?,
            flags: i32_at(mdl, rec + 4, "poseparam flags")?,
            start: f32_at(mdl, rec + 8, "poseparam start")?,
            end: f32_at(mdl, rec + 12, "poseparam end")?,
            looping_range: f32_at(mdl, rec + 16, "poseparam loop")?,
        });
    }

    // ---- include models ----
    let mut include_models = Vec::with_capacity(num_include_models);
    for i in 0..num_include_models {
        let rec = include_model_index + i * INCLUDE_MODEL_STRIDE;
        let name_delta = i32_at(mdl, rec + 4, "include model name")?;
        let path = if name_delta == 0 {
            String::new()
        } else {
            cstr_rel(mdl, rec, name_delta, "include model name")?
        };
        if !path.is_empty() {
            include_models.push(normalize_seps(&path));
        }
    }

    // ---- anim blocks ----
    let mut anim_blocks = Vec::with_capacity(num_anim_blocks);
    for i in 0..num_anim_blocks {
        let rec = anim_block_index + i * ANIM_BLOCK_STRIDE;
        anim_blocks.push(AnimBlock {
            data_start: u32_at(mdl, rec, "animblock datastart")?,
            data_end: u32_at(mdl, rec + 4, "animblock dataend")?,
        });
    }

    // ---- anim descs ----
    let mut anims = Vec::with_capacity(num_local_anims);
    for i in 0..num_local_anims {
        let rec = local_anim_index + i * ANIMDESC_STRIDE;
        let name = cstr_rel(mdl, rec, i32_at(mdl, rec + 4, "anim name")?, "anim name")?;
        let fps = f32_at(mdl, rec + 8, "anim fps")?;
        let anim_flags = i32_at(mdl, rec + 0x0C, "anim flags")?;
        let num_frames = i32_at(mdl, rec + 0x10, "anim numframes")?;
        let num_movements = i32_at(mdl, rec + 0x14, "anim nummovements")?;
        let anim_block = i32_at(mdl, rec + 0x34, "anim block")?;
        let anim_index = i32_at(mdl, rec + 0x38, "anim index")?;
        let num_ik_rules = i32_at(mdl, rec + 0x3C, "anim numikrules")?;
        let num_local_hierarchy = i32_at(mdl, rec + 0x48, "anim numlocalhierarchy")?;
        let section_frames_raw = i32_at(mdl, rec + 0x54, "anim sectionframes")?;
        // Sectioned animation data is only compatible with version >= 46.
        let section_frames = if version >= 46 { section_frames_raw } else { 0 };
        let mut sections = Vec::new();
        if section_frames > 0 && num_frames > 0 {
            let section_offset = rel_data(
                mdl,
                rec,
                i32_at(mdl, rec + 0x50, "anim sectionindex")?,
                "anim sectionindex",
            )?;
            let count = (num_frames / section_frames).max(0) as usize + 2;
            check_array(
                section_offset,
                count,
                ANIMSECTION_STRIDE,
                mdl.len(),
                "anim sections",
            )?;
            for s in 0..count {
                let srec = section_offset + s * ANIMSECTION_STRIDE;
                sections.push(AnimSection {
                    anim_block: i32_at(mdl, srec, "anim section block")?,
                    anim_index: i32_at(mdl, srec + 4, "anim section index")?,
                });
            }
        }
        anims.push(AnimDesc {
            record_offset: rec,
            name,
            fps,
            flags: anim_flags,
            num_frames,
            anim_block,
            anim_index,
            section_frames,
            sections,
            num_movements,
            num_ik_rules,
            num_local_hierarchy,
            zero_frame_span: if version >= 47 {
                i16_at(mdl, rec + 0x58, "anim zeroframespan")?
            } else {
                0
            },
            zero_frame_count: if version >= 47 {
                i16_at(mdl, rec + 0x5A, "anim zeroframecount")?
            } else {
                0
            },
            zero_frame_index: if version >= 47 {
                i32_at(mdl, rec + 0x5C, "anim zeroframeindex")?
            } else {
                0
            },
        });
    }

    // ---- sequences ----
    let mut sequences = Vec::with_capacity(num_local_seqs);
    for i in 0..num_local_seqs {
        let rec = local_seq_index + i * SEQDESC_STRIDE;
        let label = cstr_rel(mdl, rec, i32_at(mdl, rec + 4, "seq label")?, "seq label")?;
        let activity_name = cstr_rel(
            mdl,
            rec,
            i32_at(mdl, rec + 8, "seq activity name")?,
            "seq activity name",
        )?;
        let flags = i32_at(mdl, rec + 0x0C, "seq flags")?;
        let activity = i32_at(mdl, rec + 0x10, "seq activity")?;
        let act_weight = i32_at(mdl, rec + 0x14, "seq actweight")?;
        let num_events = count_i32(i32_at(mdl, rec + 0x18, "seq numevents")?, "seq numevents")?;
        let mut events = Vec::with_capacity(num_events);
        if num_events > 0 {
            let ev_base = rel_data(
                mdl,
                rec,
                i32_at(mdl, rec + 0x1C, "seq eventindex")?,
                "seq eventindex",
            )?;
            check_array(ev_base, num_events, EVENT_STRIDE, mdl.len(), "seq events")?;
            for e in 0..num_events {
                let er = ev_base + e * EVENT_STRIDE;
                let options_raw = mdl
                    .get(er + 0x0C..er + 0x0C + 64)
                    .ok_or_else(|| corrupt("event options truncated"))?;
                let opt_end = options_raw.iter().position(|&b| b == 0).unwrap_or(64);
                let options = String::from_utf8_lossy(&options_raw[..opt_end]).into_owned();
                let name_off = i32_at(mdl, er + 0x4C, "event name offset")?;
                let event_name = if name_off == 0 {
                    String::new()
                } else {
                    cstr_rel(mdl, er, name_off, "event name").unwrap_or_default()
                };
                events.push(SequenceEvent {
                    cycle: f32_at(mdl, er, "event cycle")?,
                    event: i32_at(mdl, er + 4, "event id")?,
                    event_type: i32_at(mdl, er + 8, "event type")?,
                    options,
                    event_name,
                });
            }
        }
        let bb_min = f32x3_at(mdl, rec + 0x20, "seq bbmin")?;
        let bb_max = f32x3_at(mdl, rec + 0x2C, "seq bbmax")?;
        let num_blends = i32_at(mdl, rec + 0x38, "seq numblends")?;
        let group_size = [
            i32_at(mdl, rec + 0x44, "seq groupsize0")?,
            i32_at(mdl, rec + 0x48, "seq groupsize1")?,
        ];
        let grid_len = if group_size[0] > 0 && group_size[1] > 0 {
            count_i32(group_size[0], "seq groupsize0")?
                .checked_mul(count_i32(group_size[1], "seq groupsize1")?)
                .ok_or_else(|| corrupt("seq blend grid overflow"))?
        } else {
            0
        };
        let mut anim_indices = Vec::with_capacity(grid_len);
        if grid_len > 0 {
            let ai_delta = i32_at(mdl, rec + 0x3C, "seq animindexindex")?;
            let ai_base = rel_data(mdl, rec, ai_delta, "seq animindexindex")?;
            check_array(ai_base, grid_len, 2, mdl.len(), "seq anim index grid")?;
            for k in 0..grid_len {
                anim_indices.push(i32::from(i16_at(mdl, ai_base + k * 2, "seq anim index")?));
            }
        }
        let mut movements = Vec::new();
        let movement_delta = i32_at(mdl, rec + 0x40, "seq movementindex")?;
        // movements are keyed by movementindex in seqdesc; count comes from
        // numblends (one movement entry per blend).
        if movement_delta != 0 && num_blends > 0 {
            let count = count_i32(num_blends, "seq numblends")?;
            if let Ok(mov_base) = rel_data(mdl, rec, movement_delta, "seq movementindex")
                && check_array(mov_base, count, MOVEMENT_STRIDE, mdl.len(), "seq movements").is_ok()
            {
                for k in 0..count {
                    let mr = mov_base + k * MOVEMENT_STRIDE;
                    movements.push(Movement {
                        end_frame: i32_at(mdl, mr, "movement endframe")?,
                        motion_flags: i32_at(mdl, mr + 4, "movement flags")?,
                        v0: f32_at(mdl, mr + 8, "movement v0")?,
                        v1: f32_at(mdl, mr + 12, "movement v1")?,
                        angle: f32_at(mdl, mr + 16, "movement angle")?,
                        vector: f32x3_at(mdl, mr + 20, "movement vector")?,
                        position: f32x3_at(mdl, mr + 32, "movement position")?,
                    });
                }
            }
        }
        let param_index = [
            i32_at(mdl, rec + 0x4C, "seq paramindex0")?,
            i32_at(mdl, rec + 0x50, "seq paramindex1")?,
        ];
        let param_start = [
            f32_at(mdl, rec + 0x54, "seq paramstart0")?,
            f32_at(mdl, rec + 0x58, "seq paramstart1")?,
        ];
        let param_end = [
            f32_at(mdl, rec + 0x5C, "seq paramend0")?,
            f32_at(mdl, rec + 0x60, "seq paramend1")?,
        ];
        let param_parent = i32_at(mdl, rec + 0x64, "seq paramparent")?;
        let fade_in_time = f32_at(mdl, rec + 0x68, "seq fadein")?;
        let fade_out_time = f32_at(mdl, rec + 0x6C, "seq fadeout")?;
        let local_entry_node = i32_at(mdl, rec + 0x70, "seq entrynode")?;
        let local_exit_node = i32_at(mdl, rec + 0x74, "seq exitnode")?;
        let node_flags = i32_at(mdl, rec + 0x78, "seq nodeflags")?;
        let entry_phase = f32_at(mdl, rec + 0x7C, "seq entryphase")?;
        let exit_phase = f32_at(mdl, rec + 0x80, "seq exitphase")?;
        let last_frame = f32_at(mdl, rec + 0x84, "seq lastframe")?;
        let next_seq = i32_at(mdl, rec + 0x88, "seq nextseq")?;
        let pose = i32_at(mdl, rec + 0x8C, "seq pose")?;
        let num_ik_rules = i32_at(mdl, rec + 0x90, "seq numikrules")?;
        let num_auto_layers = count_i32(
            i32_at(mdl, rec + 0x94, "seq numautolayers")?,
            "seq numautolayers",
        )?;
        let mut auto_layers = Vec::with_capacity(num_auto_layers);
        if num_auto_layers > 0 {
            let al_delta = i32_at(mdl, rec + 0x98, "seq autolayerindex")?;
            let al_base = rel_data(mdl, rec, al_delta, "seq autolayerindex")?;
            check_array(
                al_base,
                num_auto_layers,
                AUTOLAYER_STRIDE,
                mdl.len(),
                "seq autolayers",
            )?;
            for k in 0..num_auto_layers {
                let ar = al_base + k * AUTOLAYER_STRIDE;
                auto_layers.push(AutoLayer {
                    sequence: i16_at(mdl, ar, "autolayer sequence")?,
                    pose: i16_at(mdl, ar + 2, "autolayer pose")?,
                    flags: i32_at(mdl, ar + 4, "autolayer flags")?,
                    start: f32_at(mdl, ar + 8, "autolayer start")?,
                    peak: f32_at(mdl, ar + 12, "autolayer peak")?,
                    tail: f32_at(mdl, ar + 16, "autolayer tail")?,
                    end: f32_at(mdl, ar + 20, "autolayer end")?,
                });
            }
        }
        let weight_delta = i32_at(mdl, rec + 0x9C, "seq weightlistindex")?;
        let mut weight_list = Vec::new();
        if weight_delta != 0 {
            let w_base = rel_data(mdl, rec, weight_delta, "seq weightlistindex")?;
            if check_array(w_base, num_bones, 4, mdl.len(), "seq weightlist").is_ok() {
                for k in 0..num_bones {
                    weight_list.push(f32_at(mdl, w_base + k * 4, "seq weight")?);
                }
            }
        }
        let pose_key_delta = i32_at(mdl, rec + 0xA0, "seq posekeyindex")?;
        let mut pose_keys = Vec::new();
        if pose_key_delta != 0 && grid_len > 0 {
            let pk_base = rel_data(mdl, rec, pose_key_delta, "seq posekeyindex")?;
            // pose keys are indexed as [param][groupsize[0]]
            let gx = count_i32(group_size[0], "seq groupsize0")?;
            if check_array(pk_base, gx * 2, 4, mdl.len(), "seq pose keys").is_ok() {
                for k in 0..gx * 2 {
                    pose_keys.push(f32_at(mdl, pk_base + k * 4, "seq pose key")?);
                }
            }
        }
        let num_ik_locks = count_i32(i32_at(mdl, rec + 0xA4, "seq numiklocks")?, "seq numiklocks")?;
        let mut ik_locks = Vec::with_capacity(num_ik_locks);
        if num_ik_locks > 0 {
            let il_delta = i32_at(mdl, rec + 0xA8, "seq iklockindex")?;
            let il_base = rel_data(mdl, rec, il_delta, "seq iklockindex")?;
            check_array(
                il_base,
                num_ik_locks,
                IKLOCK_STRIDE,
                mdl.len(),
                "seq iklocks",
            )?;
            for k in 0..num_ik_locks {
                let lr = il_base + k * IKLOCK_STRIDE;
                ik_locks.push(IkLock {
                    chain: i32_at(mdl, lr, "iklock chain")?,
                    pos_weight: f32_at(mdl, lr + 4, "iklock posweight")?,
                    local_q_weight: f32_at(mdl, lr + 8, "iklock localqweight")?,
                    flags: i32_at(mdl, lr + 12, "iklock flags")?,
                });
            }
        }
        let kv_delta = i32_at(mdl, rec + 0xAC, "seq keyvalueindex")?;
        let kv_size = count_i32(
            i32_at(mdl, rec + 0xB0, "seq keyvaluesize")?,
            "seq keyvaluesize",
        )?;
        let key_values = if kv_delta != 0 && kv_size > 0 {
            let kv_base = rel_data(mdl, rec, kv_delta, "seq keyvalueindex")?;
            let end = kv_base
                .checked_add(kv_size)
                .ok_or_else(|| corrupt("seq keyvalues overflow"))?;
            mdl.get(kv_base..end)
                .map(|s| s.to_vec())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let cycle_pose_index = i32_at(mdl, rec + 0xB4, "seq cycleposeindex")?;
        let am_delta = i32_at(mdl, rec + 0xB8, "seq activitymodifierindex")?;
        let num_activity_modifiers = count_i32(
            i32_at(mdl, rec + 0xBC, "seq numactivitymodifiers")?,
            "seq numactivitymodifiers",
        )?;
        let mut activity_modifiers = Vec::with_capacity(num_activity_modifiers);
        if am_delta != 0 && num_activity_modifiers > 0 {
            let am_base = rel_data(mdl, rec, am_delta, "seq activitymodifierindex")?;
            if check_array(
                am_base,
                num_activity_modifiers,
                4,
                mdl.len(),
                "activity modifiers",
            )
            .is_ok()
            {
                for k in 0..num_activity_modifiers {
                    let off = i32_at(mdl, am_base + k * 4, "activity modifier name")?;
                    if off != 0
                        && let Ok(rec_base) =
                            rel_data(mdl, am_base + k * 4, off, "activity modifier name")
                    {
                        activity_modifiers
                            .push(cstr_at(mdl, rec_base, "activity modifier").unwrap_or_default());
                    }
                }
            }
        }
        sequences.push(SequenceDesc {
            label,
            activity_name,
            flags,
            activity,
            act_weight,
            events,
            bb_min,
            bb_max,
            num_blends,
            anim_indices,
            movements,
            group_size,
            param_index,
            param_start,
            param_end,
            param_parent,
            fade_in_time,
            fade_out_time,
            local_entry_node,
            local_exit_node,
            node_flags,
            entry_phase,
            exit_phase,
            last_frame,
            next_seq,
            pose,
            num_ik_rules,
            auto_layers,
            weight_list,
            pose_keys,
            ik_locks,
            key_values,
            cycle_pose_index,
            activity_modifiers,
        });
    }

    Ok(StudioTables {
        version,
        checksum,
        name,
        flags,
        eye_position,
        illum_position,
        hull_min,
        hull_max,
        view_bb_min,
        view_bb_max,
        bones,
        bone_controllers,
        hitbox_sets,
        anims,
        sequences,
        attachments,
        flex_descs,
        flex_controllers,
        flex_rules,
        ik_chains,
        pose_params,
        materials,
        raw_texture_names,
        cd_materials,
        skin_table,
        num_skin_ref,
        num_skin_families,
        body_parts,
        eyeballs,
        include_models,
        anim_block_name,
        anim_blocks,
        surface_prop,
        key_values,
        mass,
        contents,
    })
}

// ===========================================================================
// Skinned mesh extraction
// ===========================================================================

/// One skinned mesh with resolved bone influences.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SkinnedMesh {
    pub body_part: u16,
    pub submodel: u16,
    /// Raw MDL mesh material field (skinref index; see
    /// [`StudioTables::material_for_skin_ref`]).
    pub skin_ref: u16,
    /// Index into [`StudioTables::eyeballs`] when the MDL mesh has
    /// `materialtype == 1` (an eyeball surface mesh).
    pub eyeball_index: Option<u16>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub bone_indices: Vec<[u16; 4]>,
    pub bone_weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
}

/// Output of [`load_studio_meshes`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StudioMeshSet {
    pub meshes: Vec<SkinnedMesh>,
    /// LOD0 VTX material replacements: `(texture_id, resolved_name)`.
    pub material_replacements: Vec<(u16, String)>,
}

struct VvdVertex {
    weights: [f32; 3],
    bones: [u8; 3],
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

impl Default for VvdVertex {
    fn default() -> Self {
        Self {
            weights: [0.0; 3],
            bones: [0; 3],
            position: [0.0; 3],
            normal: [0.0; 3],
            uv: [0.0; 2],
        }
    }
}

/// Extract all LOD0 skinned meshes (one per bodypart/model/mesh) with
/// resolved per-vertex bone indices and normalized weights.
pub fn load_studio_meshes(
    mdl: &[u8],
    vvd: &[u8],
    vtx: &[u8],
) -> Result<StudioMeshSet, StudioError> {
    let tables = parse_tables(mdl)?;
    let checksum = tables.checksum;
    let num_bones = tables.bones.len();
    let mdl_version = tables.version;

    // ---- VVD header ----
    if vvd.len() < 8 {
        return Err(StudioError::TooShort);
    }
    let vvd_magic: [u8; 4] = [vvd[0], vvd[1], vvd[2], vvd[3]];
    if vvd_magic != *b"IDSV" {
        return Err(StudioError::BadMagic(vvd_magic));
    }
    let vvd_version = i32_at(vvd, 0x04, "vvd version")?;
    if vvd_version != 4 {
        return Err(StudioError::UnsupportedVersion(vvd_version));
    }
    if vvd.len() < VVD_HEADER_SIZE {
        return Err(StudioError::TooShort);
    }
    let vvd_checksum = u32_at(vvd, 0x08, "vvd checksum")?;
    if vvd_checksum != checksum {
        return Err(corrupt(format!(
            "vvd checksum {vvd_checksum:#010x} != mdl checksum {checksum:#010x}"
        )));
    }
    let vvd_num_lods = count_i32(i32_at(vvd, 0x0C, "vvd numLODs")?, "vvd numLODs")?;
    if vvd_num_lods == 0 {
        return Err(corrupt("vvd numLODs is 0"));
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
    if num_fixups > 0 {
        check_array(fixup_table_start, num_fixups, 12, vvd.len(), "vvd fixups")?;
    }
    if vertex_data_start > vvd.len() {
        return Err(corrupt("vvd vertexDataStart past end"));
    }
    let mut fixups: Vec<Fixup> = Vec::with_capacity(num_fixups);
    let mut copy_dst = 0usize;
    for i in 0..num_fixups {
        let rec = fixup_table_start + i * 12;
        let lod = i32_at(vvd, rec, "vvd fixup lod")?;
        if lod < 0 {
            continue;
        }
        let copy_src = count_i32(i32_at(vvd, rec + 4, "vvd fixup src")?, "vvd fixup src")?;
        let count = count_i32(i32_at(vvd, rec + 8, "vvd fixup count")?, "vvd fixup count")?;
        let run_bytes = count
            .checked_mul(VVD_VERTEX_STRIDE)
            .ok_or_else(|| corrupt("vvd fixup overflow"))?;
        let src_end = vertex_data_start
            .checked_add(
                copy_src
                    .checked_mul(VVD_VERTEX_STRIDE)
                    .ok_or_else(|| corrupt("vvd fixup overflow"))?,
            )
            .and_then(|b| b.checked_add(run_bytes))
            .ok_or_else(|| corrupt("vvd fixup overflow"))?;
        if src_end > vvd.len() {
            return Err(corrupt("vvd fixup source run past end"));
        }
        fixups.push(Fixup {
            copy_src,
            copy_dst,
            count,
        });
        copy_dst = copy_dst
            .checked_add(count)
            .ok_or_else(|| corrupt("vvd fixup destination overflow"))?;
    }
    // Source orders fixups by copy_dst; remap_vertex assumes ascending order.
    fixups.sort_by_key(|f| f.copy_dst);

    let read_vvd_vertex = |global_vert: usize| -> Result<VvdVertex, StudioError> {
        let vvd_idx = remap_vertex(&fixups, global_vert);
        let base = vertex_data_start
            .checked_add(
                vvd_idx
                    .checked_mul(VVD_VERTEX_STRIDE)
                    .ok_or_else(|| corrupt("vvd vertex offset overflow"))?,
            )
            .ok_or_else(|| corrupt("vvd vertex offset overflow"))?;
        if base + VVD_VERTEX_STRIDE > vvd.len() {
            return Err(corrupt(format!(
                "vvd vertex {vvd_idx} (global {global_vert}) past end of file"
            )));
        }
        Ok(VvdVertex {
            weights: [
                f32_at(vvd, base, "vvd weight0")?,
                f32_at(vvd, base + 4, "vvd weight1")?,
                f32_at(vvd, base + 8, "vvd weight2")?,
            ],
            bones: [
                u8_at(vvd, base + 12, "vvd bone0")?,
                u8_at(vvd, base + 13, "vvd bone1")?,
                u8_at(vvd, base + 14, "vvd bone2")?,
            ],
            position: f32x3_at(vvd, base + 16, "vvd position")?,
            normal: f32x3_at(vvd, base + 28, "vvd normal")?,
            uv: [
                f32_at(vvd, base + 40, "vvd uv s")?,
                f32_at(vvd, base + 44, "vvd uv t")?,
            ],
        })
    };

    // ---- VTX header ----
    if vtx.len() < 4 {
        return Err(StudioError::TooShort);
    }
    let vtx_version = i32_at(vtx, 0x00, "vtx version")?;
    if vtx_version != 7 {
        return Err(StudioError::UnsupportedVersion(vtx_version));
    }
    if vtx.len() < VTX_HEADER_SIZE {
        return Err(StudioError::TooShort);
    }
    let vtx_checksum = u32_at(vtx, 0x10, "vtx checksum")?;
    if vtx_checksum != checksum {
        return Err(corrupt(format!(
            "vtx checksum {vtx_checksum:#010x} != mdl checksum {checksum:#010x}"
        )));
    }
    let vtx_num_lods = count_i32(i32_at(vtx, 0x14, "vtx numLODs")?, "vtx numLODs")?;
    if vtx_num_lods != vvd_num_lods {
        return Err(corrupt("vtx numLODs != vvd numLODs"));
    }
    let mat_repl_offset_raw = i32_at(vtx, 0x18, "vtx materialReplacementListOffset")?;
    let vtx_num_body_parts = count_i32(i32_at(vtx, 0x1C, "vtx numBodyParts")?, "vtx numBodyParts")?;
    if vtx_num_body_parts != tables.body_parts.len() {
        return Err(corrupt(format!(
            "vtx numBodyParts {vtx_num_body_parts} != mdl numbodyparts {}",
            tables.body_parts.len()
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

    // LOD0 material replacements (texture id -> resolved material name).
    let first_cd = tables.cd_materials.first().map(String::as_str);
    let mut material_replacements = Vec::new();
    if mat_repl_offset_raw != 0 {
        let list_off = count_i32(mat_repl_offset_raw, "vtx materialReplacementListOffset")?;
        check_array(list_off, 1, 8, vtx.len(), "vtx material replacement list")?;
        let num_replacements = count_i32(
            i32_at(vtx, list_off, "vtx numReplacements")?,
            "vtx numReplacements",
        )?;
        let repl_base = rel_data(
            vtx,
            list_off,
            i32_at(vtx, list_off + 4, "vtx replacementOffset")?,
            "vtx replacementOffset",
        )?;
        if num_replacements > 0 {
            check_array(
                repl_base,
                num_replacements,
                6,
                vtx.len(),
                "vtx material replacements",
            )?;
            for i in 0..num_replacements {
                let rec = repl_base + i * 6;
                let material_id = i16_at(vtx, rec, "vtx replacement materialID")?;
                if material_id < 0 || material_id as usize >= tables.materials.len() {
                    continue;
                }
                let name = cstr_rel(
                    vtx,
                    rec,
                    i32_at(vtx, rec + 2, "vtx replacement name offset")?,
                    "vtx replacement name",
                )?;
                material_replacements.push((material_id as u16, join_material(first_cd, &name)));
            }
        }
    }

    let topology_extra = if mdl_version >= 49 {
        VTX_TOPOLOGY_EXTRA
    } else {
        0
    };
    let strip_group_stride = VTX_STRIP_GROUP_STRIDE + topology_extra;
    let strip_stride = VTX_STRIP_STRIDE + topology_extra;

    // ---- walk body parts -> models -> meshes ----
    let mut out_meshes: Vec<SkinnedMesh> = Vec::new();

    // Locate the body-part table base once (parse_tables validated it).
    let body_part_index = count_i32(i32_at(mdl, 0xEC, "bodypartindex")?, "bodypartindex")?;
    for bp in 0..tables.body_parts.len() {
        let mdl_bp = body_part_index + bp * MDL_BODYPART_STRIDE;
        let mdl_num_models = count_i32(
            i32_at(mdl, mdl_bp + 0x04, "bodypart nummodels")?,
            "bodypart nummodels",
        )?;
        let mdl_models_base = if mdl_num_models > 0 {
            let base = rel_data(
                mdl,
                mdl_bp,
                i32_at(mdl, mdl_bp + 0x0C, "bodypart modelindex")?,
                "bodypart models",
            )?;
            check_array(
                base,
                mdl_num_models,
                MDL_MODEL_STRIDE,
                mdl.len(),
                "mdl models",
            )?;
            base
        } else {
            0
        };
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
        let vtx_models_base = if vtx_num_models > 0 {
            let base = rel_data(
                vtx,
                vtx_bp,
                i32_at(vtx, vtx_bp + 4, "vtx bodypart modelOffset")?,
                "vtx bodypart models",
            )?;
            check_array(base, vtx_num_models, 8, vtx.len(), "vtx models")?;
            base
        } else {
            0
        };

        for m in 0..mdl_num_models {
            let mdl_model = mdl_models_base + m * MDL_MODEL_STRIDE;
            let mdl_num_meshes = count_i32(
                i32_at(mdl, mdl_model + 0x48, "mdl model nummeshes")?,
                "mdl model nummeshes",
            )?;
            let mdl_meshes_base = if mdl_num_meshes > 0 {
                let base = rel_data(
                    mdl,
                    mdl_model,
                    i32_at(mdl, mdl_model + 0x4C, "mdl model meshindex")?,
                    "mdl model meshes",
                )?;
                check_array(
                    base,
                    mdl_num_meshes,
                    MDL_MESH_STRIDE,
                    mdl.len(),
                    "mdl meshes",
                )?;
                base
            } else {
                0
            };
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
                return Err(corrupt("vtx model numLODs mismatch"));
            }
            let vtx_lods_base = rel_data(
                vtx,
                vtx_model,
                i32_at(vtx, vtx_model + 4, "vtx model lodOffset")?,
                "vtx model LODs",
            )?;
            check_array(vtx_lods_base, vtx_num_lods, 12, vtx.len(), "vtx model LODs")?;
            let vtx_lod0 = vtx_lods_base;
            let vtx_num_meshes = count_i32(
                i32_at(vtx, vtx_lod0, "vtx LOD numMeshes")?,
                "vtx LOD numMeshes",
            )?;
            if vtx_num_meshes != mdl_num_meshes {
                return Err(corrupt("vtx LOD numMeshes mismatch"));
            }
            let vtx_meshes_base = if vtx_num_meshes > 0 {
                let base = rel_data(
                    vtx,
                    vtx_lod0,
                    i32_at(vtx, vtx_lod0 + 4, "vtx LOD meshOffset")?,
                    "vtx LOD meshes",
                )?;
                check_array(
                    base,
                    vtx_num_meshes,
                    VTX_MESH_STRIDE,
                    vtx.len(),
                    "vtx meshes",
                )?;
                base
            } else {
                0
            };

            for mesh_idx in 0..mdl_num_meshes {
                let mdl_mesh = mdl_meshes_base + mesh_idx * MDL_MESH_STRIDE;
                let skin_ref_raw = i32_at(mdl, mdl_mesh, "mdl mesh material")?;
                let skin_ref = u16::try_from(skin_ref_raw.clamp(0, u16::MAX as i32))
                    .map_err(|_| corrupt("mesh material out of range"))?;
                let material_type = i32_at(mdl, mdl_mesh + 0x18, "mdl mesh materialtype")?;
                let material_param = i32_at(mdl, mdl_mesh + 0x1C, "mdl mesh materialparam")?;
                let eyeball_index =
                    if material_type == MESH_MATERIAL_TYPE_EYEBALL && material_param >= 0 {
                        Some(u16::try_from(material_param).unwrap_or(u16::MAX))
                    } else {
                        None
                    };
                let mdl_mesh_vertex_offset = count_i32(
                    i32_at(mdl, mdl_mesh + 0x0C, "mdl mesh vertexoffset")?,
                    "mdl mesh vertexoffset",
                )?;

                let vtx_mesh = vtx_meshes_base + mesh_idx * VTX_MESH_STRIDE;
                let num_strip_groups = count_i32(
                    i32_at(vtx, vtx_mesh, "vtx mesh numStripGroups")?,
                    "vtx mesh numStripGroups",
                )?;
                let strip_groups_base = if num_strip_groups > 0 {
                    let base = rel_data(
                        vtx,
                        vtx_mesh,
                        i32_at(vtx, vtx_mesh + 4, "vtx mesh stripGroupHeaderOffset")?,
                        "vtx mesh strip groups",
                    )?;
                    check_array(
                        base,
                        num_strip_groups,
                        strip_group_stride,
                        vtx.len(),
                        "vtx strip groups",
                    )?;
                    base
                } else {
                    0
                };

                let mut mesh = SkinnedMesh {
                    body_part: u16::try_from(bp).unwrap_or(u16::MAX),
                    submodel: u16::try_from(m).unwrap_or(u16::MAX),
                    skin_ref,
                    eyeball_index,
                    ..SkinnedMesh::default()
                };

                for g in 0..num_strip_groups {
                    let sg = strip_groups_base + g * strip_group_stride;
                    let num_verts = count_i32(
                        i32_at(vtx, sg, "stripgroup numVerts")?,
                        "stripgroup numVerts",
                    )?;
                    let vert_base = if num_verts > 0 {
                        let base = rel_data(
                            vtx,
                            sg,
                            i32_at(vtx, sg + 4, "stripgroup vertOffset")?,
                            "stripgroup verts",
                        )?;
                        check_array(
                            base,
                            num_verts,
                            VTX_VERTEX_STRIDE,
                            vtx.len(),
                            "stripgroup verts",
                        )?;
                        base
                    } else {
                        0
                    };
                    let num_indices = count_i32(
                        i32_at(vtx, sg + 8, "stripgroup numIndices")?,
                        "stripgroup numIndices",
                    )?;
                    let index_base = if num_indices > 0 {
                        let base = rel_data(
                            vtx,
                            sg,
                            i32_at(vtx, sg + 12, "stripgroup indexOffset")?,
                            "stripgroup indices",
                        )?;
                        check_array(base, num_indices, 2, vtx.len(), "stripgroup indices")?;
                        base
                    } else {
                        0
                    };
                    let num_strips = count_i32(
                        i32_at(vtx, sg + 16, "stripgroup numStrips")?,
                        "stripgroup numStrips",
                    )?;
                    let strip_base = if num_strips > 0 {
                        let base = rel_data(
                            vtx,
                            sg,
                            i32_at(vtx, sg + 20, "stripgroup stripOffset")?,
                            "stripgroup strips",
                        )?;
                        check_array(base, num_strips, strip_stride, vtx.len(), "strips")?;
                        base
                    } else {
                        0
                    };
                    let group_flags = u8_at(vtx, sg + 24, "stripgroup flags")?;
                    let is_hw_skinned = group_flags & 0x02 != 0;

                    // Cumulative hardware bone slot → global bone table.
                    let mut hw_table: Vec<u16> = (0..256u16).collect();

                    for s in 0..num_strips {
                        let strip = strip_base + s * strip_stride;
                        let strip_num_indices =
                            count_i32(i32_at(vtx, strip, "strip numIndices")?, "strip numIndices")?;
                        let strip_index_offset = count_i32(
                            i32_at(vtx, strip + 4, "strip indexOffset")?,
                            "strip indexOffset",
                        )?;
                        let strip_flags = u8_at(vtx, strip + 0x12, "strip flags")?;
                        let num_bone_changes = count_i32(
                            i32_at(vtx, strip + 0x13, "strip numBoneStateChanges")?,
                            "strip numBoneStateChanges",
                        )?;
                        if num_bone_changes > 0 {
                            let bone_change_offset = rel_data(
                                vtx,
                                strip,
                                i32_at(vtx, strip + 0x17, "strip boneStateChangeOffset")?,
                                "strip boneStateChangeOffset",
                            )?;
                            check_array(
                                bone_change_offset,
                                num_bone_changes,
                                8,
                                vtx.len(),
                                "bone state changes",
                            )?;
                            for c in 0..num_bone_changes {
                                let rec = bone_change_offset + c * 8;
                                let hw_id = count_i32(
                                    i32_at(vtx, rec, "bone change hardwareID")?,
                                    "bone change hardwareID",
                                )?;
                                let bone_id = i32_at(vtx, rec + 4, "bone change boneID")?;
                                if hw_id < hw_table.len() && bone_id >= 0 {
                                    hw_table[hw_id] = u16::try_from(bone_id).unwrap_or(0);
                                }
                            }
                        }
                        if strip_num_indices == 0 {
                            continue;
                        }
                        let idx_start = index_base
                            .checked_add(
                                strip_index_offset
                                    .checked_mul(2)
                                    .ok_or_else(|| corrupt("strip index overflow"))?,
                            )
                            .ok_or_else(|| corrupt("strip index overflow"))?;
                        let idx_end = idx_start
                            .checked_add(
                                strip_num_indices
                                    .checked_mul(2)
                                    .ok_or_else(|| corrupt("strip index overflow"))?,
                            )
                            .ok_or_else(|| corrupt("strip index overflow"))?;
                        if idx_end > index_base + num_indices * 2 || idx_end > vtx.len() {
                            return Err(corrupt(format!(
                                "body {bp} model {m} mesh {mesh_idx} stripgroup {g} strip {s}: index range [{strip_index_offset}, {}) exceeds group indices {num_indices}",
                                strip_index_offset + strip_num_indices
                            )));
                        }
                        let group_indices: Vec<u16> = (0..strip_num_indices)
                            .map(|k| u16_at(vtx, idx_start + k * 2, "strip index"))
                            .collect::<Result<_, _>>()?;

                        // Convert strip topology into a triangle list of
                        // group-local vertex indices.
                        let tris: Vec<u16> = match strip_flags {
                            0x01 => {
                                if group_indices.len() % 3 != 0 {
                                    return Err(corrupt("trilist index count not a multiple of 3"));
                                }
                                group_indices
                            }
                            0x02 => {
                                // Triangle strip → triangle list with
                                // alternating winding; 0xFFFF restarts.
                                let mut tris =
                                    Vec::with_capacity(group_indices.len().saturating_mul(3));
                                let mut run: Vec<u16> = Vec::new();
                                for &idx in &group_indices {
                                    if idx == 0xFFFF {
                                        run.clear();
                                        continue;
                                    }
                                    run.push(idx);
                                    if run.len() >= 3 {
                                        let a = run[run.len() - 3];
                                        let b = run[run.len() - 2];
                                        let c = run[run.len() - 1];
                                        if (run.len() - 3) % 2 == 0 {
                                            tris.extend_from_slice(&[a, b, c]);
                                        } else {
                                            tris.extend_from_slice(&[a, c, b]);
                                        }
                                    }
                                }
                                tris
                            }
                            other => {
                                // Unknown/unsupported strip topology: skip.
                                let _ = other;
                                continue;
                            }
                        };
                        if tris.is_empty() {
                            continue;
                        }

                        // Emit strip-local output vertices keyed by
                        // group-local vertex index.
                        let mut local_map: Vec<Option<u32>> = vec![None; num_verts];
                        let mut local_indices = Vec::with_capacity(tris.len());
                        for tri_idx in tris {
                            let gi = usize::from(tri_idx);
                            if gi >= num_verts {
                                return Err(corrupt(format!(
                                    "body {bp} model {m} mesh {mesh_idx}: strip vertex index {gi} >= num_verts {num_verts}"
                                )));
                            }
                            let out_idx = match local_map[gi] {
                                Some(existing) => existing,
                                None => {
                                    let rec = vert_base + gi * VTX_VERTEX_STRIDE;
                                    let vtx_bone_weight_index = [
                                        u8_at(vtx, rec, "vtx boneWeightIndex0")?,
                                        u8_at(vtx, rec + 1, "vtx boneWeightIndex1")?,
                                        u8_at(vtx, rec + 2, "vtx boneWeightIndex2")?,
                                    ];
                                    let vtx_num_bones = u8_at(vtx, rec + 3, "vtx numBones")?;
                                    let orig_id =
                                        usize::from(u16_at(vtx, rec + 4, "vtx origMeshVertID")?);
                                    let vtx_bone_id = [
                                        u8_at(vtx, rec + 6, "vtx boneID0")?,
                                        u8_at(vtx, rec + 7, "vtx boneID1")?,
                                        u8_at(vtx, rec + 8, "vtx boneID2")?,
                                    ];
                                    let model_vert = mdl_mesh_vertex_offset
                                        .checked_add(orig_id)
                                        .ok_or_else(|| corrupt("mdl mesh vertex index overflow"))?;
                                    let global_vert = first_vertex
                                        .checked_add(model_vert)
                                        .ok_or_else(|| corrupt("vvd vertex index overflow"))?;
                                    let vv = read_vvd_vertex(global_vert)?;

                                    let mut out_weights = [0.0f32; 4];
                                    let mut out_bones = [0u16; 4];
                                    let use_count = usize::from(vtx_num_bones.min(3));
                                    let mut total = 0.0f32;
                                    for k in 0..use_count {
                                        let wi = usize::from(vtx_bone_weight_index[k]);
                                        let w = if wi < 3 { vv.weights[wi] } else { 0.0 };
                                        if !w.is_finite() || w <= 0.0 {
                                            continue;
                                        }
                                        let raw_bone = if is_hw_skinned {
                                            hw_table
                                                .get(usize::from(vtx_bone_id[k]))
                                                .copied()
                                                .unwrap_or(0)
                                        } else {
                                            u16::from(vtx_bone_id[k])
                                        };
                                        let bone = if usize::from(raw_bone) < num_bones {
                                            raw_bone
                                        } else {
                                            0
                                        };
                                        out_bones[k] = bone;
                                        out_weights[k] = w;
                                        total += w;
                                    }
                                    if total <= 0.0 {
                                        // Fallback: VVD bone 0 with weight 1.
                                        let bone = if usize::from(vv.bones[0]) < num_bones {
                                            u16::from(vv.bones[0])
                                        } else {
                                            0
                                        };
                                        out_bones = [bone, 0, 0, 0];
                                        out_weights = [1.0, 0.0, 0.0, 0.0];
                                    } else {
                                        for w in &mut out_weights {
                                            *w /= total;
                                        }
                                        // Sort by descending weight for stable
                                        // shader loops (optional, keeps the
                                        // first influence meaningful).
                                        let mut pairs: [(f32, u16); 4] = [
                                            (out_weights[0], out_bones[0]),
                                            (out_weights[1], out_bones[1]),
                                            (out_weights[2], out_bones[2]),
                                            (out_weights[3], out_bones[3]),
                                        ];
                                        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
                                        for (k, (w, b)) in pairs.iter().enumerate() {
                                            out_weights[k] = *w;
                                            out_bones[k] = *b;
                                        }
                                    }

                                    let new_idx = mesh.positions.len() as u32;
                                    mesh.positions.push(vv.position);
                                    mesh.normals.push(vv.normal);
                                    mesh.uv.push(vv.uv);
                                    mesh.bone_indices.push(out_bones);
                                    mesh.bone_weights.push(out_weights);
                                    local_map[gi] = Some(new_idx);
                                    new_idx
                                }
                            };
                            local_indices.push(out_idx);
                        }
                        mesh.indices.extend(local_indices);
                    }
                }

                if mesh.indices.is_empty() {
                    continue;
                }
                debug_assert_eq!(mesh.positions.len(), mesh.normals.len());
                debug_assert_eq!(mesh.positions.len(), mesh.uv.len());
                debug_assert_eq!(mesh.positions.len(), mesh.bone_indices.len());
                debug_assert_eq!(mesh.positions.len(), mesh.bone_weights.len());
                out_meshes.push(mesh);
            }
        }
    }

    Ok(StudioMeshSet {
        meshes: out_meshes,
        material_replacements,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Minimal synthetic MDL builder for table parsing. Uses the real
    // table strides so offset bugs show up as wrong decoded values.
    const CHECKSUM: u32 = 0xCAFE_F00D;

    fn w_u16(buf: &mut Vec<u8>, off: usize, v: u16) {
        if buf.len() < off + 2 {
            buf.resize(off + 2, 0);
        }
        buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn w_i32(buf: &mut Vec<u8>, off: usize, v: i32) {
        if buf.len() < off + 4 {
            buf.resize(off + 4, 0);
        }
        buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn w_u32(buf: &mut Vec<u8>, off: usize, v: u32) {
        w_i32(buf, off, v as i32);
    }

    fn w_f32(buf: &mut Vec<u8>, off: usize, v: f32) {
        w_u32(buf, off, v.to_bits());
    }

    fn append_str(buf: &mut Vec<u8>, s: &str) -> usize {
        let off = buf.len();
        buf.extend_from_slice(s.as_bytes());
        buf.push(0);
        off
    }

    #[test]
    fn synthetic_tables_parse() {
        // Build a tiny v48 MDL with one bone, one sequence, one anim desc,
        // one event, one attachment and one pose parameter. The full v48
        // header is 0x198 bytes (tables start after it).
        let mut mdl = vec![0u8; 0x198];
        mdl[0..4].copy_from_slice(b"IDST");
        w_i32(&mut mdl, 0x04, 48);
        w_u32(&mut mdl, 0x08, CHECKSUM);
        mdl[0x0C..0x0C + 17].copy_from_slice(b"synthetic_model\0\0");
        w_f32(&mut mdl, 0x50, 1.0); // eyeposition.x
        w_u32(&mut mdl, 0x98, 0x4);
        w_i32(&mut mdl, 0x9C, 1); // numbones
        // Layout regions.
        let bone_off = align4(mdl.len());
        mdl.resize(bone_off + MDL_BONE_STRIDE, 0);
        let anim_off = align4(mdl.len());
        mdl.resize(anim_off + ANIMDESC_STRIDE, 0);
        let seq_off = align4(mdl.len());
        mdl.resize(seq_off + SEQDESC_STRIDE, 0);
        let att_off = align4(mdl.len());
        mdl.resize(att_off + ATTACHMENT_STRIDE, 0);
        let pose_off = align4(mdl.len());
        mdl.resize(pose_off + POSEPARAM_STRIDE, 0);
        let ev_off = align4(mdl.len());
        mdl.resize(ev_off + EVENT_STRIDE, 0);
        let tex_off = align4(mdl.len());
        mdl.resize(tex_off + MDL_TEXTURE_STRIDE, 0);
        let cd_off = align4(mdl.len());
        mdl.resize(cd_off + 4, 0);
        let skin_off = align4(mdl.len());
        mdl.resize(skin_off + 2, 0);
        let bp_off = align4(mdl.len());
        mdl.resize(bp_off + MDL_BODYPART_STRIDE, 0);
        let model_off = align4(mdl.len());
        mdl.resize(model_off + MDL_MODEL_STRIDE, 0);
        let eye_off = align4(mdl.len());
        mdl.resize(eye_off + EYEBALL_STRIDE, 0);
        let ab_off = align4(mdl.len());
        mdl.resize(ab_off + ANIM_BLOCK_STRIDE, 0);
        let inc_off = align4(mdl.len());
        mdl.resize(inc_off + INCLUDE_MODEL_STRIDE, 0);
        let bone_name = append_str(&mut mdl, "root");
        let anim_name = append_str(&mut mdl, "idle");
        let seq_label = append_str(&mut mdl, "idle01");
        let seq_activity = append_str(&mut mdl, "ACT_IDLE");
        let att_name = append_str(&mut mdl, "muzzle");
        let ev_name = append_str(&mut mdl, "AE_CL_PLAYSOUND");
        let tex_name = append_str(&mut mdl, "tex_a");
        let cd_name = append_str(&mut mdl, "models\\test\\");
        let bp_name = append_str(&mut mdl, "body");
        let eye_name = append_str(&mut mdl, "eyeball_l");
        let ab_name = append_str(&mut mdl, "models/test.ani");
        let inc_name = append_str(&mut mdl, "models/include.mdl");
        let anim_grid_off = align4(mdl.len());
        mdl.resize(anim_grid_off + 2, 0);
        let suffix = append_str(&mut mdl, "surfaceprop_test");

        // Header table pointers.
        w_i32(&mut mdl, 0xA0, bone_off as i32);
        w_i32(&mut mdl, 0xAC, 0); // hitboxsets
        w_i32(&mut mdl, 0xB4, 1); // numlocalanim
        w_i32(&mut mdl, 0xB8, anim_off as i32);
        w_i32(&mut mdl, 0xBC, 1); // numlocalseq
        w_i32(&mut mdl, 0xC0, seq_off as i32);
        w_i32(&mut mdl, 0xCC, 1); // numtextures
        w_i32(&mut mdl, 0xD0, tex_off as i32);
        w_i32(&mut mdl, 0xD4, 1); // cd
        w_i32(&mut mdl, 0xD8, cd_off as i32);
        w_i32(&mut mdl, 0xDC, 1); // numskinref
        w_i32(&mut mdl, 0xE0, 1); // numskinfamilies
        w_i32(&mut mdl, 0xE4, skin_off as i32);
        w_i32(&mut mdl, 0xE8, 1); // bodyparts
        w_i32(&mut mdl, 0xEC, bp_off as i32);
        w_i32(&mut mdl, 0xF0, 1); // attachments
        w_i32(&mut mdl, 0xF4, att_off as i32);
        w_i32(&mut mdl, 0x12C, 1); // pose params
        w_i32(&mut mdl, 0x130, pose_off as i32);
        w_i32(&mut mdl, 0x134, suffix as i32);
        w_i32(&mut mdl, 0x148, 0x42A0_0000); // mass 80.0
        w_i32(&mut mdl, 0x14C, 6); // contents
        w_i32(&mut mdl, 0x150, 1); // include models
        w_i32(&mut mdl, 0x154, inc_off as i32);
        w_i32(&mut mdl, 0x15C, ab_name as i32);
        w_i32(&mut mdl, 0x160, 1); // anim blocks
        w_i32(&mut mdl, 0x164, ab_off as i32);

        // Bone record.
        w_i32(&mut mdl, bone_off, (bone_name - bone_off) as i32);
        w_i32(&mut mdl, bone_off + 4, -1);
        for k in 0..6 {
            w_i32(&mut mdl, bone_off + 8 + k * 4, -1);
        }
        w_f32(&mut mdl, bone_off + 0x20, 1.0);
        w_f32(&mut mdl, bone_off + 0x24, 2.0);
        w_f32(&mut mdl, bone_off + 0x28, 3.0);
        w_f32(&mut mdl, bone_off + 0x38, 1.0);
        w_f32(&mut mdl, bone_off + 0x48, 0.5);
        w_f32(&mut mdl, bone_off + 0x54, 0.25);
        for k in 0..12 {
            w_f32(&mut mdl, bone_off + 0x60 + k * 4, k as f32);
        }
        w_i32(&mut mdl, bone_off + 0xA0, 0x400);
        w_i32(&mut mdl, bone_off + 0xB4, 7);

        // Anim desc.
        w_i32(&mut mdl, anim_off + 4, (anim_name as i32) - anim_off as i32);
        w_f32(&mut mdl, anim_off + 8, 30.0);
        w_i32(&mut mdl, anim_off + 0x10, 10);
        w_i32(&mut mdl, anim_off + 0x34, 1);
        w_i32(&mut mdl, anim_off + 0x38, 24);
        w_i32(&mut mdl, anim_off + 0x54, 0);

        // Sequence.
        w_i32(&mut mdl, seq_off + 4, (seq_label as i32) - seq_off as i32);
        w_i32(
            &mut mdl,
            seq_off + 8,
            (seq_activity as i32) - seq_off as i32,
        );
        w_i32(&mut mdl, seq_off + 0x0C, SEQ_FLAG_LOOPING);
        w_i32(&mut mdl, seq_off + 0x10, 1);
        w_i32(&mut mdl, seq_off + 0x14, 3);
        w_i32(&mut mdl, seq_off + 0x18, 1); // events
        w_i32(&mut mdl, seq_off + 0x1C, (ev_off as i32) - seq_off as i32);
        w_f32(&mut mdl, seq_off + 0x20, -1.0);
        w_f32(&mut mdl, seq_off + 0x2C, 2.0);
        w_i32(&mut mdl, seq_off + 0x38, 1);
        w_i32(
            &mut mdl,
            seq_off + 0x3C,
            (anim_grid_off as i32) - seq_off as i32,
        );
        w_i32(&mut mdl, seq_off + 0x44, 1);
        w_i32(&mut mdl, seq_off + 0x48, 1);
        w_i32(&mut mdl, seq_off + 0x4C, -1);
        w_i32(&mut mdl, seq_off + 0x50, -1);
        w_f32(&mut mdl, seq_off + 0x68, 0.2);
        w_f32(&mut mdl, seq_off + 0x6C, 0.15);
        w_i32(&mut mdl, seq_off + 0x94, 0);
        w_i32(&mut mdl, seq_off + 0x9C, 0);
        w_i32(&mut mdl, seq_off + 0xA0, 0);
        w_i32(&mut mdl, seq_off + 0xB4, 0);

        // Event.
        w_f32(&mut mdl, ev_off, 0.5);
        w_i32(&mut mdl, ev_off + 4, 2);
        w_i32(&mut mdl, ev_off + 8, 1);
        mdl[ev_off + 0x0C..ev_off + 0x10].copy_from_slice(b"opt ");
        w_i32(&mut mdl, ev_off + 0x4C, (ev_name as i32) - ev_off as i32);

        // Attachment.
        w_i32(&mut mdl, att_off, (att_name as i32) - att_off as i32);
        w_u32(&mut mdl, att_off + 4, 3);
        w_i32(&mut mdl, att_off + 8, 0);
        for k in 0..12 {
            w_f32(&mut mdl, att_off + 0x0C + k * 4, (k as f32) * 0.5);
        }

        // Pose param.
        w_i32(&mut mdl, pose_off, (seq_activity as i32) - pose_off as i32);
        w_i32(&mut mdl, pose_off + 4, 1);
        w_f32(&mut mdl, pose_off + 8, -1.0);
        w_f32(&mut mdl, pose_off + 12, 120.0);
        w_f32(&mut mdl, pose_off + 16, 360.0);

        // Texture, cd, skin, bodypart, model, anim block, include model.
        w_i32(&mut mdl, tex_off, (tex_name as i32) - tex_off as i32);
        w_i32(&mut mdl, cd_off, cd_name as i32);
        w_u16(&mut mdl, skin_off, 0);
        w_i32(&mut mdl, bp_off, (bp_name as i32) - bp_off as i32);
        w_i32(&mut mdl, bp_off + 4, 1);
        w_i32(&mut mdl, bp_off + 8, 1);
        w_i32(&mut mdl, bp_off + 12, (model_off as i32) - bp_off as i32);
        // One eyeball on the submodel.
        w_i32(&mut mdl, model_off + 0x64, 1); // numeyeballs
        w_i32(
            &mut mdl,
            model_off + 0x68,
            (eye_off as i32) - model_off as i32,
        );
        w_i32(&mut mdl, eye_off, (eye_name as i32) - eye_off as i32);
        w_i32(&mut mdl, eye_off + 0x04, 0); // bone
        w_f32(&mut mdl, eye_off + 0x08, 1.25); // org
        w_f32(&mut mdl, eye_off + 0x0C, -2.5);
        w_f32(&mut mdl, eye_off + 0x10, 3.75);
        w_f32(&mut mdl, eye_off + 0x14, 0.1); // zoffset
        w_f32(&mut mdl, eye_off + 0x18, 0.5); // radius
        w_f32(&mut mdl, eye_off + 0x1C, 0.0); // up
        w_f32(&mut mdl, eye_off + 0x20, 1.0);
        w_f32(&mut mdl, eye_off + 0x24, 0.0);
        w_f32(&mut mdl, eye_off + 0x28, 1.0); // forward
        w_f32(&mut mdl, eye_off + 0x2C, 0.0);
        w_f32(&mut mdl, eye_off + 0x30, 0.0);
        w_i32(&mut mdl, eye_off + 0x34, 2); // texture
        w_f32(&mut mdl, eye_off + 0x3C, 1.5); // iris_scale
        w_i32(&mut mdl, eye_off + 0x44, 7); // upperflexdesc[0]
        w_i32(&mut mdl, eye_off + 0x50, 8); // lowerflexdesc[0]
        w_f32(&mut mdl, eye_off + 0x5C, 0.4); // uppertarget[0]
        w_f32(&mut mdl, eye_off + 0x68, -0.3); // lowertarget[0]
        w_i32(&mut mdl, eye_off + 0x74, 9);
        w_i32(&mut mdl, eye_off + 0x78, 10);
        mdl[eye_off + 0x8C] = 1; // non_facs
        w_u16(&mut mdl, anim_grid_off, 0);
        w_u32(&mut mdl, ab_off, 416);
        w_u32(&mut mdl, ab_off + 4, 1024);
        w_i32(&mut mdl, inc_off + 4, (inc_name as i32) - inc_off as i32);

        let tables = parse_tables(&mdl).expect("synthetic tables parse");
        assert_eq!(tables.version, 48);
        assert_eq!(tables.checksum, CHECKSUM);
        assert_eq!(tables.name, "synthetic_model");
        assert_eq!(tables.eye_position[0], 1.0);
        assert_eq!(tables.mass.to_bits(), 0x42A0_0000);
        assert_eq!(tables.contents, 6);
        assert_eq!(tables.surface_prop, "surfaceprop_test");
        assert_eq!(tables.bones.len(), 1);
        assert_eq!(tables.bones[0].name, "root");
        assert_eq!(tables.bones[0].parent, -1);
        assert_eq!(tables.bones[0].pos, [1.0, 2.0, 3.0]);
        assert_eq!(tables.bones[0].quat, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(tables.bones[0].pose_to_bone[11], 11.0);
        assert_eq!(tables.bones[0].surface_prop, "");
        assert_eq!(tables.anims.len(), 1);
        assert_eq!(tables.anims[0].name, "idle");
        assert_eq!(tables.anims[0].num_frames, 10);
        assert_eq!(tables.sequences.len(), 1);
        let seq = &tables.sequences[0];
        assert_eq!(seq.label, "idle01");
        assert_eq!(seq.activity_name, "ACT_IDLE");
        assert!(seq.is_looping());
        assert_eq!(seq.act_weight, 3);
        assert_eq!(seq.events.len(), 1);
        assert_eq!(seq.events[0].cycle, 0.5);
        assert_eq!(seq.events[0].event, 2);
        assert_eq!(seq.events[0].options, "opt");
        assert_eq!(seq.events[0].event_name, "AE_CL_PLAYSOUND");
        assert_eq!(seq.anim_indices, vec![0]);
        assert_eq!(seq.anim_at(0, 0), 0);
        assert_eq!(seq.fade_in_time, 0.2);
        assert_eq!(seq.fade_out_time, 0.15);
        assert_eq!(tables.attachments.len(), 1);
        assert_eq!(tables.attachments[0].name, "muzzle");
        assert_eq!(tables.attachments[0].local_bone, 0);
        assert_eq!(tables.attachments[0].local[3], 1.5);
        assert_eq!(tables.pose_params.len(), 1);
        assert_eq!(tables.pose_params[0].start, -1.0);
        assert_eq!(tables.pose_params[0].end, 120.0);
        assert_eq!(tables.pose_params[0].looping_range, 360.0);
        assert_eq!(tables.materials, vec!["models/test/tex_a".to_string()]);
        assert_eq!(
            tables.material_for_skin_ref(0, 0),
            Some("models/test/tex_a")
        );
        assert_eq!(
            tables.include_models,
            vec!["models/include.mdl".to_string()]
        );
        assert_eq!(tables.anim_block_name, "models/test.ani");
        assert_eq!(
            tables.anim_blocks,
            vec![AnimBlock {
                data_start: 416,
                data_end: 1024
            }]
        );
        assert_eq!(tables.body_parts.len(), 1);
        assert_eq!(tables.body_parts[0].name, "body");
        assert_eq!(tables.eyeballs.len(), 1);
        let eye = &tables.eyeballs[0];
        assert_eq!(eye.name, "eyeball_l");
        assert_eq!(eye.body_part, 0);
        assert_eq!(eye.submodel, 0);
        assert_eq!(eye.bone, 0);
        assert_eq!(eye.origin, [1.25, -2.5, 3.75]);
        assert_eq!(eye.z_offset, 0.1);
        assert_eq!(eye.radius, 0.5);
        assert_eq!(eye.up, [0.0, 1.0, 0.0]);
        assert_eq!(eye.forward, [1.0, 0.0, 0.0]);
        assert_eq!(eye.texture, 2);
        assert_eq!(eye.iris_scale, 1.5);
        assert_eq!(eye.upper_flex_desc[0], 7);
        assert_eq!(eye.lower_flex_desc[0], 8);
        assert_eq!(eye.upper_target[0], 0.4);
        assert_eq!(eye.lower_target[0], -0.3);
        assert_eq!(eye.upper_lid_flex_desc, 9);
        assert_eq!(eye.lower_lid_flex_desc, 10);
        assert!(eye.non_facs);

        // Corrupt eyeball counts must return an error, never allocate/panic.
        let mut bad_eyes = mdl.clone();
        w_i32(&mut bad_eyes, model_off + 0x64, i32::MAX);
        assert!(parse_tables(&bad_eyes).is_err());
    }

    fn align4(v: usize) -> usize {
        (v + 3) & !3
    }

    #[test]
    fn malformed_mdl_never_panics() {
        let mut mdl = vec![0u8; MDL_HEADER_MIN];
        mdl[0..4].copy_from_slice(b"IDST");
        w_i32(&mut mdl, 0x04, 48);
        // Huge counts must error, not allocate or panic.
        for off in [0x9Cusize, 0xB4, 0xBC, 0xCC, 0xE8] {
            let mut bad = mdl.clone();
            w_i32(&mut bad, off, i32::MAX);
            assert!(parse_tables(&bad).is_err(), "offset {off:#x}");
        }
        // Random truncation / byte flips on a synthetic-rich buffer must
        // never panic.
        let spec_tables = {
            let mut buf = vec![0u8; 256];
            buf[0..4].copy_from_slice(b"IDST");
            w_i32(&mut buf, 0x04, 44);
            buf
        };
        for len in 0..spec_tables.len() {
            let _ = parse_tables(&spec_tables[..len]);
        }
        assert!(matches!(parse_tables(&[]), Err(StudioError::TooShort)));
        let mut bad_magic = mdl.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            parse_tables(&bad_magic),
            Err(StudioError::BadMagic(_))
        ));
        w_i32(&mut mdl, 0x04, 99);
        assert!(matches!(
            parse_tables(&mdl),
            Err(StudioError::UnsupportedVersion(99))
        ));
    }

    // ---------- HL2_DIR-gated real-content tests ----------

    fn hl2_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("HL2_DIR")
            .filter(|v| !v.is_empty())
            .map(std::path::PathBuf::from)
    }

    fn open_misc(hl2: &std::path::Path) -> asset_vpk::VpkArchive {
        let dir_vpk = hl2.join("hl2").join("hl2_misc_dir.vpk");
        asset_vpk::VpkArchive::open(&dir_vpk)
            .unwrap_or_else(|e| panic!("opening {}: {e}", dir_vpk.display()))
    }

    fn load_parts(
        archive: &asset_vpk::VpkArchive,
        model_path: &str,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let base = model_path
            .replace('\\', "/")
            .to_lowercase()
            .strip_suffix(".mdl")
            .map(str::to_string)
            .expect("model path ends with .mdl");
        let mdl = archive.read_path(&format!("{base}.mdl")).expect("mdl");
        let vvd = archive.read_path(&format!("{base}.vvd")).expect("vvd");
        let vtx_path = if archive.find(&format!("{base}.dx90.vtx")).is_some() {
            format!("{base}.dx90.vtx")
        } else {
            format!("{base}.vtx")
        };
        let vtx = archive.read_path(&vtx_path).expect("vtx");
        (mdl, vvd, vtx)
    }

    #[test]
    fn hl2_real_models_tables_and_meshes() {
        let Some(hl2) = hl2_dir() else {
            eprintln!("HL2_DIR unset: skipping real-model studio table test");
            return;
        };
        let archive = open_misc(&hl2);
        // (path, version, bones, sequences, attachments, min meshes)
        let cases: [(&str, i32, usize, usize, usize, usize); 8] = [
            ("models/weapons/v_crowbar.mdl", 44, 13, 9, 1, 3),
            ("models/weapons/v_pistol.mdl", 46, 41, 15, 2, 2),
            ("models/weapons/v_smg1.mdl", 44, 30, 12, 2, 1),
            ("models/weapons/v_shotgun.mdl", 44, 27, 14, 2, 1),
            ("models/zombie/classic.mdl", 48, 55, 52, 7, 2),
            ("models/combine_soldier.mdl", 46, 44, 1, 6, 1),
            ("models/headcrab.mdl", 48, 21, 15, 0, 1),
            ("models/antlion.mdl", 48, 35, 39, 4, 1),
        ];
        for (path, version, bones, seqs, attachments, min_meshes) in cases {
            let (mdl, vvd, vtx) = load_parts(&archive, path);
            let tables = parse_tables(&mdl).unwrap_or_else(|e| panic!("{path}: tables: {e}"));
            assert_eq!(tables.version, version, "{path}: version");
            assert_eq!(tables.bones.len(), bones, "{path}: bones");
            assert_eq!(tables.sequences.len(), seqs, "{path}: sequences");
            assert_eq!(tables.attachments.len(), attachments, "{path}: attachments");
            let meshes = load_studio_meshes(&mdl, &vvd, &vtx)
                .unwrap_or_else(|e| panic!("{path}: meshes: {e}"));
            assert!(
                meshes.meshes.len() >= min_meshes,
                "{path}: {} meshes < {min_meshes}",
                meshes.meshes.len()
            );
            for mesh in &meshes.meshes {
                assert!(!mesh.positions.is_empty(), "{path}: empty mesh");
                assert_eq!(mesh.positions.len(), mesh.normals.len());
                assert_eq!(mesh.positions.len(), mesh.uv.len());
                assert_eq!(mesh.positions.len(), mesh.bone_indices.len());
                assert_eq!(mesh.positions.len(), mesh.bone_weights.len());
                assert_eq!(mesh.indices.len() % 3, 0, "{path}: indices mod 3");
                assert!(
                    tables
                        .material_for_skin_ref(usize::from(mesh.skin_ref), 0)
                        .is_some(),
                    "{path}: skin_ref {} unresolved",
                    mesh.skin_ref
                );
                for (bi, bw) in mesh.bone_indices.iter().zip(&mesh.bone_weights) {
                    let total: f32 = bw.iter().sum();
                    assert!(
                        (total - 1.0).abs() < 1e-3,
                        "{path}: weights sum {total} for {bi:?}"
                    );
                    assert!(bw.iter().all(|w| w.is_finite() && *w >= 0.0));
                    for (k, &bone) in bi.iter().enumerate() {
                        if bw[k] > 0.0 {
                            assert!(
                                usize::from(bone) < tables.bones.len(),
                                "{path}: bone {bone} out of range ({})",
                                tables.bones.len()
                            );
                        }
                    }
                }
                for tri in mesh.indices.chunks_exact(3) {
                    for &i in tri {
                        assert!(
                            (i as usize) < mesh.positions.len(),
                            "{path}: index {i} out of range"
                        );
                    }
                }
                for p in &mesh.positions {
                    assert!(p.iter().all(|v| v.is_finite()), "{path}: non-finite pos");
                }
            }
            // Sequences reference valid anims or -1 placeholders.
            for seq in &tables.sequences {
                for &a in &seq.anim_indices {
                    assert!(
                        a >= -1 && (a as usize) < tables.anims.len() || a < 0,
                        "{path}: seq {} anim {a} out of range ({} anims)",
                        seq.label,
                        tables.anims.len()
                    );
                }
            }
            eprintln!(
                "{path}: v{} bones={} seqs={} anims={} meshes={} mats={:?}",
                tables.version,
                tables.bones.len(),
                tables.sequences.len(),
                tables.anims.len(),
                meshes.meshes.len(),
                tables.materials
            );
        }

        // Standards: version 47 model if any is present in the VPK; the
        // target models above cover 44, 46 and 48. Also verify the include
        // model is listed.
        let (mdl, _, _) = load_parts(&archive, "models/combine_soldier.mdl");
        let tables = parse_tables(&mdl).expect("combine tables");
        assert_eq!(
            tables.include_models,
            vec!["models/combine_soldier_anims.mdl".to_string()]
        );
        let (mdl, _, _) = load_parts(&archive, "models/zombie/classic.mdl");
        let tables = parse_tables(&mdl).expect("zombie tables");
        assert_eq!(tables.anim_block_name, "models/Zombie/Classic.ani");
        assert_eq!(tables.anim_blocks.len(), 17);
        assert!(
            tables
                .sequences
                .iter()
                .any(|s| s.activity_name == "ACT_MELEE_ATTACK1" && s.act_weight > 0)
        );
    }

    #[test]
    fn hl2_real_eyeballs_and_eye_meshes() {
        let Some(hl2) = hl2_dir() else {
            eprintln!("HL2_DIR unset: skipping real eyeball test");
            return;
        };
        let archive = open_misc(&hl2);
        let eye_cases: [(&str, usize, &[&str]); 5] = [
            (
                "models/humans/group01/male_01.mdl",
                2,
                &["dark_eyeball_l", "dark_eyeball_r"],
            ),
            ("models/gman.mdl", 2, &["eyeball_l", "eyeball_r"]),
            ("models/breen.mdl", 2, &["eyeball_l", "eyeball_r"]),
            ("models/alyx.mdl", 2, &["eyeball_l", "eyeball_r"]),
            (
                "models/vortigaunt.mdl",
                4,
                &[
                    "uprighteyeball",
                    "vort_eye",
                    "upmideyeball",
                    "uplefteyeball",
                ],
            ),
        ];
        for (path, expected_eyes, expected_textures) in eye_cases {
            let (mdl, vvd, vtx) = load_parts(&archive, path);
            let tables = parse_tables(&mdl).unwrap_or_else(|e| panic!("{path}: tables: {e}"));
            assert_eq!(
                tables.eyeballs.len(),
                expected_eyes,
                "{path}: eyeball count"
            );
            for eye in &tables.eyeballs {
                assert!(!eye.name.is_empty() || eye.bone >= 0, "{path}: eye record");
                assert!(
                    eye.origin.iter().all(|v| v.is_finite()),
                    "{path}: eye origin non-finite"
                );
                assert!(
                    eye.up.iter().all(|v| v.is_finite())
                        && eye.forward.iter().all(|v| v.is_finite()),
                    "{path}: eye basis non-finite"
                );
                assert!(
                    eye.radius.is_finite() && eye.radius > 0.0,
                    "{path}: eye radius {}",
                    eye.radius
                );
                assert!(
                    eye.iris_scale.is_finite() && eye.iris_scale > 0.0,
                    "{path}: eye iris_scale {}",
                    eye.iris_scale
                );
                assert!(
                    usize::try_from(eye.bone)
                        .ok()
                        .is_some_and(|bone| bone < tables.bones.len()),
                    "{path}: eye bone {} out of range",
                    eye.bone
                );
            }
            for material in expected_textures {
                assert!(
                    tables
                        .raw_texture_names
                        .iter()
                        .any(|name| name.eq_ignore_ascii_case(material)),
                    "{path}: missing eye texture name {material}"
                );
            }
            let meshes = load_studio_meshes(&mdl, &vvd, &vtx)
                .unwrap_or_else(|e| panic!("{path}: meshes: {e}"));
            let mut linked = Vec::new();
            for mesh in &meshes.meshes {
                if let Some(index) = mesh.eyeball_index {
                    assert!(
                        usize::from(index) < tables.eyeballs.len(),
                        "{path}: eyeball mesh index {index} out of range"
                    );
                    linked.push(index);
                }
            }
            linked.sort_unstable();
            linked.dedup();
            assert_eq!(
                linked.len(),
                expected_eyes,
                "{path}: expected one eye mesh per eyeball"
            );
        }
        for (path, expected_textures) in [
            ("models/police.mdl", &["metrocop_sheet"][..]),
            ("models/combine_soldier.mdl", &["combinesoldiersheet"][..]),
            ("models/zombie/classic.mdl", &["Zombie_Classic_sheet"][..]),
        ] {
            let (mdl, vvd, vtx) = load_parts(&archive, path);
            let tables = parse_tables(&mdl).unwrap_or_else(|e| panic!("{path}: tables: {e}"));
            assert!(
                tables.eyeballs.is_empty(),
                "{path}: unexpected eyeballs {}",
                tables.eyeballs.len()
            );
            for material in expected_textures {
                assert!(
                    tables
                        .raw_texture_names
                        .iter()
                        .any(|name| name.eq_ignore_ascii_case(material)),
                    "{path}: missing sheet texture name {material}"
                );
            }
            let meshes = load_studio_meshes(&mdl, &vvd, &vtx)
                .unwrap_or_else(|e| panic!("{path}: meshes: {e}"));
            assert!(
                meshes
                    .meshes
                    .iter()
                    .all(|mesh| mesh.eyeball_index.is_none()),
                "{path}: unexpected eye-linked mesh"
            );
        }
    }
}
