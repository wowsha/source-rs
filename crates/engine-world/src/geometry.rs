//! Brush-face -> triangle construction for M1 (flat shaded).
//!
//! Algorithm (`docs/WORLD.md` §3, `docs/FORMATS.md` §3.1):
//! - take model 0's face range and walk each face's `surfedge` list,
//!   resolving signed edge indices (`docs/WORLD.md` §3.1):
//!   `e = surfedge[i]`; edge index = `abs(e)`; vertex =
//!   `edges[abs(e)].v[e >= 0 ? 0 : 1]`; positions come from `dvertex`.
//! - degenerate faces (< 3 vertices, i.e. `numedges < 3`) are skipped
//!   silently and counted in [`WorldStats::skipped`]; malformed
//!   references (surfedge/edge/vertex index out of range, negative
//!   counts) abort with [`WorldError::Geometry`], never a panic.
//! - triangulate as a fan from vertex 0: `(v0, vi, vi+1)`.
//!   Assumption (documented, `docs/WORLD.md` §3.2): a brush face is the
//!   intersection of a convex brush with a plane, hence a convex planar
//!   polygon, which a fan triangulates correctly from any vertex. If a
//!   retail map ever violates convexity, the documented fallback is an
//!   ear-clipping triangulator behind this same interface.
//! - winding is emitted in stored surfedge order, unflipped
//!   (`docs/WORLD.md` §3.1 point 2). Note `docs/FORMATS.md` §3.2
//!   reports the stored order as clockwise from the visible side, so
//!   the renderer milestone must pick its `front_face` accordingly;
//!   flipping belongs there, not in the walk.
//! - faces are grouped into [`MeshChunk`]s by resolved material name
//!   (texinfo -> texdata -> texture-name string table, normalized to
//!   lowercase with `/` separators), in stable alphabetical material
//!   order, coloured by a deterministic hash of the material name
//!   (no RNG). Positions stay in Hammer units, Z-up, exactly as
//!   stored; indices are `u32`.
//! - per-vertex UVs are filled parallel to `positions`
//!   (`uv.len() == positions.len()` is an invariant of every emitted
//!   chunk, debug-asserted): texture texel coordinates are
//!   `dot(pos, texvec.xyz) + texvec.w` (`docs/FORMATS.md` §3.4), then
//!   divided by the texdata width/height. No lightmap scale is applied
//!   here. A zero texdata dimension yields `0.0` for that component
//!   (never a divide-by-zero) and counts the vertex in
//!   [`WorldStats::uv_missing`].
//!
//! M2 scope notes: displacement faces (`dispinfo >= 0`) are still
//! emitted as their flat base polygon — displacement grids replace
//! them in a later milestone (`docs/WORLD.md` §3.3). A face whose
//! texinfo/texdata/name chain does not resolve (out-of-range index,
//! empty lumps, bad name) still emits geometry under a synthetic
//! fallback material name `texinfo/<index>` with zero UVs counted in
//! `uv_missing`, rather than aborting the whole map for one bad face;
//! shipped HL2 maps resolve every face.

use std::collections::BTreeMap;

use asset_bsp::BspFile;
use engine_core::scene::{MeshChunk, RenderScene};

use crate::WorldError;

/// Counts from one [`build_scene_with_stats`] run.
///
/// `faces` is the number of faces in model 0's range that were
/// considered (emitted + [`skipped`](WorldStats::skipped));
/// `triangles` is the number of triangles emitted; `materials` is the
/// number of chunks emitted (one per distinct material name, plus any
/// synthetic fallback chunks); `uv_missing` is the number of emitted
/// vertices whose UV had at least one component fall back to `0.0`
/// (zero texdata dimension or unresolvable texinfo/texdata).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorldStats {
    pub faces: usize,
    pub skipped: usize,
    pub triangles: usize,
    pub materials: usize,
    pub uv_missing: usize,
}

/// Deterministic flat colour for a material name, each channel in
/// `0.2..=0.9`. FNV-1a over the name bytes, then the same SplitMix-style
/// finalizer M1 used per texinfo — no RNG, stable across runs and
/// platforms, so debug screenshots keep a stable per-material palette.
fn color_for_material(material: &str) -> [f32; 3] {
    let mut hash: u32 = 0x811c_9dc5;
    for &byte in material.as_bytes() {
        hash ^= u32::from(byte);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let mut z = hash.wrapping_add(0x9e37_79b9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
    z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
    z ^= z >> 16;
    let channel = |bits: u32| 0.2 + 0.7 * ((bits & 0xff) as f32 / 255.0);
    [channel(z), channel(z >> 8), channel(z >> 16)]
}

/// Normalize a stored texture name for material lookup/grouping:
/// trimmed, backslashes become `/`, ASCII-lowercased. Shipped names
/// are uppercase with `/` (`CONCRETE/CONCRETEWALL071B` ->
/// `concrete/concretewall071b`); the engine's filesystem/VMT lookup is
/// case-insensitive, and the normalized form is what
/// `MeshChunk.material` carries (the single material slot; the stored
/// original case is not retained).
fn normalize_material_name(raw: &str) -> String {
    raw.trim().replace('\\', "/").to_ascii_lowercase()
}

/// Synthetic material name for a face whose texinfo/texdata/name chain
/// does not resolve. Deterministic, non-empty, and distinct per
/// texinfo so malformed faces do not silently merge into a real
/// material chunk.
fn fallback_material_name(texinfo_index: i32) -> String {
    format!("texinfo/{texinfo_index}")
}

/// One texinfo resolved through its texdata record: grouping material,
/// texture axes, and texdata dimensions (0 when the texdata record is
/// missing/invalid, which forces the per-component UV fallback).
struct ResolvedTexInfo {
    material: String,
    texture_s: [f32; 4],
    texture_t: [f32; 4],
    width: i32,
    height: i32,
}

fn resolve_texinfos(
    bsp: &BspFile,
    tex_infos: &[asset_bsp::TexInfo],
    tex_datas: &[asset_bsp::TexData],
) -> Vec<ResolvedTexInfo> {
    tex_infos
        .iter()
        .enumerate()
        .map(|(index, texinfo)| {
            let texdata = usize::try_from(texinfo.texdata)
                .ok()
                .and_then(|i| tex_datas.get(i));
            let material = texdata
                .and_then(|td| bsp.texture_name(td.name_index).ok())
                .map(normalize_material_name)
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| fallback_material_name(index as i32));
            ResolvedTexInfo {
                material,
                texture_s: texinfo.texture_s(),
                texture_t: texinfo.texture_t(),
                width: texdata.map_or(0, |td| td.width),
                height: texdata.map_or(0, |td| td.height),
            }
        })
        .collect()
}

/// Texture UV for one vertex: texel coords `dot(pos, vec.xyz) + vec.w`
/// (`docs/FORMATS.md` §3.4) divided by the texdata dimensions. A
/// non-positive width/height yields `0.0` for that component only and
/// marks the vertex missing (no divide-by-zero). Returns the UV and
/// whether any component fell back.
fn vertex_uv(position: [f32; 3], resolved: &ResolvedTexInfo) -> ([f32; 2], bool) {
    let s = resolved.texture_s;
    let t = resolved.texture_t;
    let u_texel = position[0] * s[0] + position[1] * s[1] + position[2] * s[2] + s[3];
    let v_texel = position[0] * t[0] + position[1] * t[1] + position[2] * t[2] + t[3];
    let mut missing = false;
    let u = if resolved.width > 0 {
        u_texel / resolved.width as f32
    } else {
        missing = true;
        0.0
    };
    let v = if resolved.height > 0 {
        v_texel / resolved.height as f32
    } else {
        missing = true;
        0.0
    };
    ([u, v], missing)
}

fn geometry_error(message: String) -> WorldError {
    WorldError::Geometry(message)
}

/// Build a flat-shaded scene from BSP bytes.
///
/// `data` is the whole `.bsp` file. Returns chunks grouped by material
/// name (alphabetical), each with per-vertex UVs parallel to its
/// positions and a deterministic debug colour per material.
pub fn build_scene(data: &[u8]) -> Result<RenderScene, WorldError> {
    Ok(build_scene_with_stats(data)?.0)
}

/// [`build_scene`] plus [`WorldStats`] (faces considered, degenerate
/// faces skipped, triangles/materials emitted, vertices with fallback
/// UVs).
pub fn build_scene_with_stats(data: &[u8]) -> Result<(RenderScene, WorldStats), WorldError> {
    let bsp = BspFile::parse(data)?;
    let vertices = bsp.vertices()?;
    let edges = bsp.edges()?;
    let surf_edges = bsp.surf_edges()?;
    let faces = bsp.faces()?;
    let models = bsp.models()?;
    let tex_infos = bsp.tex_infos()?;
    let tex_datas = bsp.tex_datas()?;
    // Resolve every texinfo through texdata -> name once, up front.
    // Unresolvable chains fall back per-texinfo (see module docs)
    // rather than failing here.
    let resolved_texinfos = resolve_texinfos(&bsp, tex_infos, tex_datas);

    let Some(model0) = models.first() else {
        return Err(geometry_error(
            "bsp has no models (need model 0)".to_string(),
        ));
    };
    let first_face = usize::try_from(model0.firstface).map_err(|_| {
        geometry_error(format!(
            "model 0 has negative firstface {}",
            model0.firstface
        ))
    })?;
    let num_faces = usize::try_from(model0.numfaces).map_err(|_| {
        geometry_error(format!("model 0 has negative numfaces {}", model0.numfaces))
    })?;
    let face_end = first_face.checked_add(num_faces).ok_or_else(|| {
        geometry_error(format!(
            "model 0 face range {first_face}..+{num_faces} overflows"
        ))
    })?;
    if face_end > faces.len() {
        return Err(geometry_error(format!(
            "model 0 face range {first_face}..{face_end} exceeds {} faces",
            faces.len()
        )));
    }

    let mut stats = WorldStats::default();
    // BTreeMap: chunks come out sorted by material name (stable
    // alphabetical order), deterministically.
    let mut chunks: BTreeMap<String, MeshChunk> = BTreeMap::new();

    for (face_index, face) in faces.iter().enumerate().skip(first_face).take(num_faces) {
        stats.faces += 1;

        if face.numedges < 0 {
            return Err(geometry_error(format!(
                "face {face_index} has negative numedges {}",
                face.numedges
            )));
        }
        let numedges = face.numedges as usize;
        if numedges < 3 {
            stats.skipped += 1;
            continue;
        }

        let firstedge = usize::try_from(face.firstedge).map_err(|_| {
            geometry_error(format!(
                "face {face_index} has negative firstedge {}",
                face.firstedge
            ))
        })?;
        let surfedge_end = firstedge.checked_add(numedges).ok_or_else(|| {
            geometry_error(format!(
                "face {face_index} surfedge range {firstedge}..+{numedges} overflows"
            ))
        })?;
        if surfedge_end > surf_edges.len() {
            return Err(geometry_error(format!(
                "face {face_index} surfedge range {firstedge}..{surfedge_end} \
                 exceeds {} surfedges",
                surf_edges.len()
            )));
        }
        let face_surfedges = &surf_edges[firstedge..surfedge_end];

        let mut polygon: Vec<[f32; 3]> = Vec::with_capacity(numedges);
        for &surfedge in face_surfedges {
            let edge_index = surfedge.checked_abs().ok_or_else(|| {
                geometry_error(format!(
                    "face {face_index} surfedge {surfedge} has no representable edge index"
                ))
            })?;
            let edge = edges.get(edge_index as usize).ok_or_else(|| {
                geometry_error(format!(
                    "face {face_index} surfedge {surfedge} references edge \
                     {edge_index} out of range ({} edges)",
                    edges.len()
                ))
            })?;
            let vertex_index = usize::from(if surfedge >= 0 { edge.v[0] } else { edge.v[1] });
            let vertex = vertices.get(vertex_index).ok_or_else(|| {
                geometry_error(format!(
                    "face {face_index} edge {edge_index} references vertex \
                     {vertex_index} out of range ({} vertices)",
                    vertices.len()
                ))
            })?;
            polygon.push(vertex.position);
        }

        let texinfo_index = i32::from(face.texinfo);
        let resolved = usize::try_from(texinfo_index)
            .ok()
            .and_then(|i| resolved_texinfos.get(i));
        let material = resolved.map_or_else(
            || fallback_material_name(texinfo_index),
            |r| r.material.clone(),
        );
        // UVs parallel to the polygon positions (chunk invariant:
        // uv.len() == positions.len(), debug-asserted below).
        let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(polygon.len());
        for &position in &polygon {
            match resolved {
                Some(r) => {
                    let (uv, missing) = vertex_uv(position, r);
                    if missing {
                        stats.uv_missing += 1;
                    }
                    uvs.push(uv);
                }
                None => {
                    stats.uv_missing += 1;
                    uvs.push([0.0, 0.0]);
                }
            }
        }

        let chunk = chunks.entry(material.clone()).or_insert_with(|| MeshChunk {
            positions: Vec::new(),
            uv: Vec::new(),
            indices: Vec::new(),
            color: color_for_material(&material),
            material: Some(material),
            texture: None,
            lm_uv: Vec::new(),
            lightmap_page: None,
        });
        let base = u32::try_from(chunk.positions.len()).map_err(|_| {
            geometry_error(format!(
                "chunk for material {} exceeds u32 vertex indices",
                chunk.material.as_deref().unwrap_or("?")
            ))
        })?;
        chunk.positions.extend_from_slice(&polygon);
        chunk.uv.extend(uvs);
        debug_assert_eq!(
            chunk.uv.len(),
            chunk.positions.len(),
            "MeshChunk.uv must stay parallel to positions"
        );
        for i in 1..polygon.len() - 1 {
            chunk
                .indices
                .extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
        }
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        stats.triangles += polygon.len() - 2;
    }

    for chunk in chunks.values() {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
    }
    stats.materials = chunks.len();
    let scene = RenderScene {
        chunks: chunks.into_values().collect(),
        ..Default::default()
    };
    Ok((scene, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use asset_bsp::HEADER_SIZE;

    // ---------- synthetic BSP builder ----------

    fn put_at(buf: &mut [u8], at: usize, bytes: &[u8]) {
        buf[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn face_record(firstedge: i32, numedges: i16, texinfo: i16) -> Vec<u8> {
        let mut rec = vec![0u8; 56];
        put_at(&mut rec, 4, &firstedge.to_le_bytes());
        put_at(&mut rec, 8, &numedges.to_le_bytes());
        put_at(&mut rec, 10, &texinfo.to_le_bytes());
        put_at(&mut rec, 12, &(-1i16).to_le_bytes()); // dispinfo
        put_at(&mut rec, 16, &[0, 255, 255, 255]); // styles
        put_at(&mut rec, 20, &(-1i32).to_le_bytes()); // lightofs
        rec
    }

    fn model_record(firstface: i32, numfaces: i32) -> Vec<u8> {
        let mut rec = vec![0u8; 48];
        put_at(&mut rec, 40, &firstface.to_le_bytes());
        put_at(&mut rec, 44, &numfaces.to_le_bytes());
        rec
    }

    /// One 72-byte texinfo record with the given texture axes/flags/
    /// texdata index (lightmap axes zeroed; unused by the UV path).
    fn texinfo_record(s: [f32; 4], t: [f32; 4], flags: i32, texdata: i32) -> Vec<u8> {
        let mut rec = Vec::with_capacity(72);
        for v in s.iter().chain(t.iter()) {
            rec.extend_from_slice(&v.to_le_bytes());
        }
        rec.extend_from_slice(&[0u8; 32]); // lightmap vecs
        rec.extend_from_slice(&flags.to_le_bytes());
        rec.extend_from_slice(&texdata.to_le_bytes());
        assert_eq!(rec.len(), 72);
        rec
    }

    /// One 32-byte texdata record (reflectivity zero; view dims = dims).
    fn texdata_record(name_index: i32, width: i32, height: i32) -> Vec<u8> {
        let mut rec = Vec::with_capacity(32);
        rec.extend_from_slice(&[0u8; 12]); // reflectivity
        for v in [name_index, width, height, width, height] {
            rec.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(rec.len(), 32);
        rec
    }

    /// (string-data lump 43, string-table lump 44) for `names`.
    fn string_lumps(names: &[&str]) -> (Vec<u8>, Vec<u8>) {
        let mut data = Vec::new();
        let mut table = Vec::new();
        for name in names {
            table.extend_from_slice(&(data.len() as i32).to_le_bytes());
            data.extend_from_slice(name.as_bytes());
            data.push(0);
        }
        (data, table)
    }

    /// Assemble a BSP from raw lump payloads plus explicit
    /// texinfo/texdata records and texture names. Faces are
    /// `(firstedge, numedges, texinfo)`; models are `(firstface,
    /// numfaces)`. Lump 43 (string data, arbitrary length) is written
    /// last so every lump offset stays 4-byte aligned, as vbsp writes
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn make_bsp_textured(
        vertices: &[[f32; 3]],
        edges: &[[u16; 2]],
        surfedges: &[i32],
        faces: &[(i32, i16, i16)],
        models: &[(i32, i32)],
        texinfo_records: &[Vec<u8>],
        texdata_records: &[Vec<u8>],
        names: &[&str],
    ) -> Vec<u8> {
        let mut vertex_bytes = Vec::new();
        for v in vertices {
            for c in v {
                vertex_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut edge_bytes = Vec::new();
        for e in edges {
            for idx in e {
                edge_bytes.extend_from_slice(&idx.to_le_bytes());
            }
        }
        let mut surfedge_bytes = Vec::new();
        for s in surfedges {
            surfedge_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let mut face_bytes = Vec::new();
        for &(firstedge, numedges, texinfo) in faces {
            face_bytes.extend_from_slice(&face_record(firstedge, numedges, texinfo));
        }
        let mut model_bytes = Vec::new();
        for &(firstface, numfaces) in models {
            model_bytes.extend_from_slice(&model_record(firstface, numfaces));
        }
        let texinfo_bytes: Vec<u8> = texinfo_records.concat();
        let texdata_bytes: Vec<u8> = texdata_records.concat();
        let (string_data, string_table) = string_lumps(names);

        let lumps: Vec<(usize, Vec<u8>)> = vec![
            (asset_bsp::LUMP_VERTEXES, vertex_bytes),
            (asset_bsp::LUMP_TEXINFO, texinfo_bytes),
            (asset_bsp::LUMP_TEXDATA, texdata_bytes),
            (asset_bsp::LUMP_FACES, face_bytes),
            (asset_bsp::LUMP_EDGES, edge_bytes),
            (asset_bsp::LUMP_SURFEDGES, surfedge_bytes),
            (asset_bsp::LUMP_MODELS, model_bytes),
            (asset_bsp::LUMP_TEXDATA_STRING_TABLE, string_table),
            (asset_bsp::LUMP_TEXDATA_STRING_DATA, string_data),
        ];
        let total: usize = lumps.iter().map(|(_, b)| b.len()).sum();
        let mut file = vec![0u8; HEADER_SIZE + total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut off = HEADER_SIZE;
        for (idx, bytes) in &lumps {
            assert_eq!(off % 4, 0, "lump {idx} offset must stay 4-aligned");
            let base = 8 + idx * 16;
            put_at(&mut file, base, &(off as i32).to_le_bytes());
            put_at(&mut file, base + 4, &(bytes.len() as i32).to_le_bytes());
            put_at(&mut file, off, bytes);
            off += bytes.len();
        }
        file
    }

    /// Baseline builder for tests that do not care about texturing:
    /// one texinfo (scale 0.25, texdata 0), one texdata named
    /// `DEV/DEFAULT` (64x128). Faces must reference texinfo 0.
    fn make_bsp(
        vertices: &[[f32; 3]],
        edges: &[[u16; 2]],
        surfedges: &[i32],
        faces: &[(i32, i16, i16)],
        models: &[(i32, i32)],
    ) -> Vec<u8> {
        make_bsp_textured(
            vertices,
            edges,
            surfedges,
            faces,
            models,
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
        )
    }

    /// A unit quad in the XY plane (Z-up), walked with mixed surfedge
    /// signs so both directions are exercised:
    /// `-2` picks `v[1]`, `-4` picks `v[1]`; the rest are forward.
    fn quad_parts() -> ([[f32; 3]; 4], [[u16; 2]; 5], [i32; 4]) {
        let vertices = [
            [0.0, 0.0, 0.0],
            [128.0, 0.0, 0.0],
            [128.0, 128.0, 0.0],
            [0.0, 128.0, 0.0],
        ];
        let edges = [
            [0, 0], // edge 0: unused dummy, as in shipped files
            [0, 1], // forward  -> vertex 0
            [2, 1], // reversed -> vertex 1 (v[1])
            [2, 3], // forward  -> vertex 2
            [0, 3], // reversed -> vertex 3 (v[1])
        ];
        let surfedges = [1, -2, 3, -4];
        (vertices, edges, surfedges)
    }

    #[test]
    fn synthetic_quad_one_chunk_two_triangles_exact_positions() {
        let (vertices, edges, surfedges) = quad_parts();
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 0)], &[(0, 1)]);

        let (scene, stats) = build_scene_with_stats(&bytes).expect("quad builds");
        assert_eq!(
            stats,
            WorldStats {
                faces: 1,
                skipped: 0,
                triangles: 2,
                materials: 1,
                uv_missing: 0
            }
        );
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions, vertices);
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(scene.triangle_count(), 2);
        assert_eq!(chunk.material.as_deref(), Some("dev/default"));
        // Baseline texinfo scale 0.25, texdata 64x128, zero offsets:
        // (0,0,0)->(0,0), (128,0,0)->(32/64, 0), (128,128,0)->(0.5,
        // 32/128), (0,128,0)->(0, 0.25).
        assert_eq!(
            chunk.uv,
            vec![[0.0, 0.0], [0.5, 0.0], [0.5, 0.25], [0.0, 0.25]]
        );
        assert_eq!(chunk.uv.len(), chunk.positions.len());
        for c in chunk.color {
            assert!((0.2..=0.9).contains(&c), "colour channel {c} out of range");
        }
        assert_eq!(chunk.color, color_for_material("dev/default"));

        // Thin wrapper agrees, and colour is deterministic across builds.
        let scene2 = build_scene(&bytes).expect("wrapper builds");
        assert_eq!(scene2.chunks.len(), 1);
        assert_eq!(scene2.chunks[0].color, chunk.color);
        assert_eq!(scene2.chunks[0].positions, chunk.positions);
        assert_eq!(scene2.chunks[0].uv, chunk.uv);
        assert_eq!(scene2.chunks[0].indices, chunk.indices);
    }

    #[test]
    fn uv_hand_computed_with_scale_and_offset() {
        let (vertices, edges, surfedges) = quad_parts();
        // Scale 0.25 on both axes, texdata 64x128, offsets S.w=16,
        // T.w=-32. Hand computation per FORMATS.md §3.4,
        // u = (0.25*x + 16)/64, v = (0.25*y - 32)/128:
        //   (0,0,0)     -> (16/64, -32/128) = (0.25, -0.25)
        //   (128,0,0)   -> (48/64, -0.25)   = (0.75, -0.25)
        //   (128,128,0) -> (0.75, 0/128)    = (0.75, 0.0)
        //   (0,128,0)   -> (0.25, 0.0)
        // All values are exact binary fractions.
        let bytes = make_bsp_textured(
            &vertices,
            &edges,
            &surfedges,
            &[(0, 4, 0)],
            &[(0, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 16.0],
                [0.0, 0.25, 0.0, -32.0],
                2048,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["CONCRETE/WALL"],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.uv_missing, 0);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.material.as_deref(), Some("concrete/wall"));
        assert_eq!(
            chunk.uv,
            vec![[0.25, -0.25], [0.75, -0.25], [0.75, 0.0], [0.25, 0.0]]
        );
        assert_eq!(chunk.uv.len(), chunk.positions.len());
    }

    #[test]
    fn zero_texdata_dimension_gives_zero_uv_not_panic() {
        let (vertices, edges, surfedges) = quad_parts();
        let textured = |width: i32, height: i32| {
            make_bsp_textured(
                &vertices,
                &edges,
                &surfedges,
                &[(0, 4, 0)],
                &[(0, 1)],
                &[texinfo_record(
                    [0.25, 0.0, 0.0, 0.0],
                    [0.0, 0.25, 0.0, 0.0],
                    0,
                    0,
                )],
                &[texdata_record(0, width, height)],
                &["DEV/ZERO"],
            )
        };

        // Width 0 only: u falls back to 0, v still computes
        // (32/128 = 0.25 at y=128); every vertex counts as missing.
        let (scene, stats) = build_scene_with_stats(&textured(0, 128)).expect("builds");
        assert_eq!(stats.uv_missing, 4);
        assert_eq!(
            scene.chunks[0].uv,
            vec![[0.0, 0.0], [0.0, 0.0], [0.0, 0.25], [0.0, 0.25]]
        );
        for uv in &scene.chunks[0].uv {
            assert!(uv.iter().all(|c| c.is_finite()), "uv {uv:?} finite");
        }

        // Both zero: whole UV is 0.
        let (scene, stats) = build_scene_with_stats(&textured(0, 0)).expect("builds");
        assert_eq!(stats.uv_missing, 4);
        assert_eq!(scene.chunks[0].uv, vec![[0.0, 0.0]; 4]);
    }

    #[test]
    fn unresolvable_texinfo_falls_back_without_aborting() {
        let (vertices, edges, surfedges) = quad_parts();
        // Face references texinfo 7; only texinfo 0 exists.
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 7)], &[(0, 1)]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.materials, 1);
        assert_eq!(stats.uv_missing, 4);
        assert_eq!(scene.chunks.len(), 1);
        assert_eq!(scene.chunks[0].material.as_deref(), Some("texinfo/7"));
        assert_eq!(scene.chunks[0].uv, vec![[0.0, 0.0]; 4]);
        assert_eq!(scene.chunks[0].positions, vertices);
    }

    #[test]
    fn texinfos_sharing_a_material_name_merge_into_one_chunk() {
        let (vertices, edges, _surfedges) = quad_parts();
        // Two texinfos -> two texdata records whose names differ only
        // by case; after normalization they are the same material, so
        // both faces land in one chunk.
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let bytes = make_bsp_textured(
            &vertices,
            &edges,
            &surfedges,
            &[(0, 4, 0), (4, 4, 1)],
            &[(0, 2)],
            &[
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 1),
            ],
            &[texdata_record(0, 64, 128), texdata_record(1, 64, 128)],
            &["CONCRETE/WALLA", "concrete\\walla"],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.faces, 2);
        assert_eq!(stats.triangles, 4);
        assert_eq!(stats.materials, 1);
        assert_eq!(stats.uv_missing, 0);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.material.as_deref(), Some("concrete/walla"));
        let mut expected_positions = vertices.to_vec();
        expected_positions.extend_from_slice(&vertices);
        assert_eq!(chunk.positions, expected_positions);
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        assert_eq!(chunk.uv.len(), chunk.positions.len());
        assert_eq!(chunk.uv.len(), 8);
    }

    #[test]
    fn two_materials_make_two_chunks_in_alphabetical_order() {
        let (vertices, edges, _surfedges) = quad_parts();
        // texinfo 0 -> "zzzz/second", texinfo 1 -> "aaaa/first";
        // faces appear z-first in the file, chunks must still come
        // out alphabetical by material name.
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let bytes = make_bsp_textured(
            &vertices,
            &edges,
            &surfedges,
            &[(0, 4, 0), (4, 4, 1)],
            &[(0, 2)],
            &[
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 1),
            ],
            &[texdata_record(0, 64, 128), texdata_record(1, 64, 128)],
            &["ZZZZ/SECOND", "AAAA/FIRST"],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.faces, 2);
        assert_eq!(stats.triangles, 4);
        assert_eq!(stats.materials, 2);
        assert_eq!(scene.chunks.len(), 2);
        assert_eq!(scene.chunks[0].material.as_deref(), Some("aaaa/first"));
        assert_eq!(scene.chunks[1].material.as_deref(), Some("zzzz/second"));
        for chunk in &scene.chunks {
            assert_eq!(chunk.positions, vertices);
            assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
            assert_eq!(chunk.uv.len(), chunk.positions.len());
        }
        // Each chunk carries its own deterministic per-material colour.
        assert_eq!(scene.chunks[0].color, color_for_material("aaaa/first"));
        assert_eq!(scene.chunks[1].color, color_for_material("zzzz/second"));
    }

    #[test]
    fn degenerate_face_is_skipped_and_counted() {
        let (vertices, edges, surfedges) = quad_parts();
        // Second face has only 2 edges (a degenerate digon): dropped,
        // counted, and the quad still builds.
        let bytes = make_bsp(
            &vertices,
            &edges,
            &surfedges,
            &[(0, 4, 0), (0, 2, 0)],
            &[(0, 2)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(
            stats,
            WorldStats {
                faces: 2,
                skipped: 1,
                triangles: 2,
                materials: 1,
                uv_missing: 0
            }
        );
        assert_eq!(scene.chunks.len(), 1);
        assert_eq!(scene.chunks[0].positions, vertices);
        assert_eq!(scene.triangle_count(), 2);
    }

    #[test]
    fn out_of_range_surfedge_is_typed_error_not_panic() {
        let (vertices, edges, _surfedges) = quad_parts();
        // Edge index 99 does not exist (only 5 edges, indices 0..=4).
        let bytes = make_bsp(&vertices, &edges, &[1, -2, 3, 99], &[(0, 4, 0)], &[(0, 1)]);
        match build_scene(&bytes) {
            Err(WorldError::Geometry(msg)) => {
                assert!(msg.contains("edge 99"), "unexpected message: {msg}");
            }
            other => panic!("expected typed Geometry error, got {other:?}"),
        }
        // i32::MIN as a surfedge must not overflow `abs` (checked_abs).
        let bytes = make_bsp(
            &vertices,
            &edges,
            &[i32::MIN, -2, 3, -4],
            &[(0, 4, 0)],
            &[(0, 1)],
        );
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
        // Face whose surfedge walk runs past the surfedges lump.
        let bytes = make_bsp(&vertices, &edges, &[1, -2, 3, -4], &[(3, 4, 0)], &[(0, 1)]);
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
    }

    #[test]
    fn out_of_range_vertex_index_is_typed_error_not_panic() {
        let (vertices, mut edges, surfedges) = quad_parts();
        edges[1] = [99, 1]; // forward edge 1 picks v[0] = vertex 99 of 4
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 0)], &[(0, 1)]);
        match build_scene(&bytes) {
            Err(WorldError::Geometry(msg)) => {
                assert!(msg.contains("vertex 99"), "unexpected message: {msg}");
            }
            other => panic!("expected typed Geometry error, got {other:?}"),
        }
    }

    #[test]
    fn missing_model_and_bad_face_range_are_typed_errors() {
        let (vertices, edges, surfedges) = quad_parts();
        // No models at all.
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 0)], &[]);
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
        // Model 0 claims 2 faces but only 1 exists.
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 0)], &[(0, 2)]);
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
        // Negative numfaces.
        let bytes = make_bsp(&vertices, &edges, &surfedges, &[(0, 4, 0)], &[(0, -1)]);
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
    }

    // ---------- real HL2 content (HL2_DIR-gated) ----------

    fn hl2_maps_dir() -> Option<std::path::PathBuf> {
        let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
        [
            root.join("hl2").join("maps"),
            root.join("maps"),
            root.clone(),
        ]
        .into_iter()
        .find(|cand| cand.is_dir())
    }

    #[test]
    fn hl2_trainstation_geometry() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_trainstation_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read trainstation");
        let start = std::time::Instant::now();
        let (scene, stats) = build_scene_with_stats(&bytes).expect("trainstation builds");
        let elapsed = start.elapsed();
        eprintln!(
            "d1_trainstation_01: faces={} skipped={} triangles={} chunks={} build={}ms",
            stats.faces,
            stats.skipped,
            stats.triangles,
            scene.chunks.len(),
            elapsed.as_millis()
        );
        // Top materials by triangle count (diagnostic + report fodder).
        let mut by_triangles: Vec<(&str, usize)> = scene
            .chunks
            .iter()
            .map(|c| {
                (
                    c.material.as_deref().expect("material set"),
                    c.indices.len() / 3,
                )
            })
            .collect();
        by_triangles.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        for (rank, (name, tris)) in by_triangles.iter().take(10).enumerate() {
            eprintln!("  top{:>2}: {:>6} tris  {name}", rank + 1, tris);
        }

        assert!(stats.faces > 5_000, "faces {}", stats.faces);
        assert!(stats.triangles > 10_000, "triangles {}", stats.triangles);
        assert_eq!(stats.skipped, 0);
        assert_eq!(scene.triangle_count(), stats.triangles);
        assert_eq!(stats.materials, scene.chunks.len());
        assert_eq!(stats.uv_missing, 0, "every trainstation face resolves UVs");
        assert!(stats.materials > 100, "materials {}", stats.materials);

        let materials: Vec<&str> = scene
            .chunks
            .iter()
            .map(|c| c.material.as_deref().expect("material set"))
            .collect();
        // Chunks are in stable alphabetical material order.
        assert!(
            materials.windows(2).all(|w| w[0] < w[1]),
            "material order not strictly ascending"
        );
        // Names look like HL2 materials: normalized lowercase with '/'.
        for name in &materials {
            assert!(!name.is_empty(), "empty material name");
            assert_eq!(*name, name.to_ascii_lowercase(), "material {name}");
            assert!(!name.contains('\\'), "material {name}");
            assert!(name.contains('/'), "material {name} has no '/'");
            assert!(
                !name.starts_with("texinfo/"),
                "unresolved fallback material {name}"
            );
        }
        assert!(
            materials.iter().any(|m| m.starts_with("concrete/")),
            "expected a concrete/... material"
        );
        assert!(
            materials.iter().any(|m| m.starts_with("metal/")),
            "expected a metal/... material"
        );

        for chunk in &scene.chunks {
            for pos in &chunk.positions {
                for c in pos {
                    assert!(c.is_finite(), "non-finite coordinate {c}");
                    assert!(
                        (-20_000.0..=20_000.0).contains(c),
                        "coordinate {c} outside ±20000"
                    );
                }
            }
            assert_eq!(chunk.indices.len() % 3, 0);
            // UV invariant: parallel to positions, all finite.
            assert_eq!(
                chunk.uv.len(),
                chunk.positions.len(),
                "material {:?}",
                chunk.material
            );
            for uv in &chunk.uv {
                assert!(
                    uv.iter().all(|c| c.is_finite()),
                    "non-finite uv {uv:?} in {:?}",
                    chunk.material
                );
            }
        }
    }

    #[test]
    fn hl2_smoke_five_maps() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        for name in [
            "d1_trainstation_01.bsp",
            "d1_canals_01.bsp",
            "d2_coast_01.bsp",
            "d3_c17_01.bsp",
            "d3_citadel_02.bsp",
        ] {
            let path = maps.join(name);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let bytes = std::fs::read(&path).expect("read map");
            let start = std::time::Instant::now();
            let (scene, stats) =
                build_scene_with_stats(&bytes).unwrap_or_else(|e| panic!("{name} builds: {e}"));
            let elapsed = start.elapsed();
            eprintln!(
                "{name}: faces={} skipped={} triangles={} chunks={} build={}ms",
                stats.faces,
                stats.skipped,
                stats.triangles,
                scene.chunks.len(),
                elapsed.as_millis()
            );
            assert!(stats.faces > 0, "{name}: no faces");
            assert!(stats.triangles > 0, "{name}: no triangles");
            assert_eq!(scene.triangle_count(), stats.triangles, "{name}");
            assert_eq!(stats.materials, scene.chunks.len(), "{name}");
            for chunk in &scene.chunks {
                assert_eq!(chunk.uv.len(), chunk.positions.len(), "{name}");
                assert!(
                    chunk.material.as_deref().is_some_and(|m| !m.is_empty()),
                    "{name}: material set"
                );
            }
        }
    }
}
