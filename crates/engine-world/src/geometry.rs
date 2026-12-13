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
//! - faces are grouped into [`MeshChunk`]s by texinfo index (one chunk
//!   per texinfo, in ascending texinfo order), coloured by a
//!   deterministic hash of the index (no RNG). Positions stay in
//!   Hammer units, Z-up, exactly as stored; indices are `u32`.
//!
//! M1 scope notes: the `TEXINFO` lump itself is not consulted (the
//! texinfo index is only a grouping/colour key until materials land),
//! and displacement faces (`dispinfo >= 0`) are emitted as their flat
//! base polygon — displacement grids replace them in a later milestone
//! (`docs/WORLD.md` §3.3).

use std::collections::BTreeMap;

use asset_bsp::BspFile;
use engine_core::scene::{MeshChunk, RenderScene};

use crate::WorldError;

/// Counts from one [`build_scene_with_stats`] run.
///
/// `faces` is the number of faces in model 0's range that were
/// considered (emitted + [`skipped`](WorldStats::skipped));
/// `triangles` is the number of triangles emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorldStats {
    pub faces: usize,
    pub skipped: usize,
    pub triangles: usize,
}

/// Deterministic flat colour for a texinfo index, each channel in
/// `0.2..=0.9`. A SplitMix-style integer finalizer over the index —
/// no RNG, stable across runs and platforms.
fn color_for_texinfo(texinfo: i32) -> [f32; 3] {
    let mut z = (texinfo as u32).wrapping_add(0x9e37_79b9);
    z = (z ^ (z >> 16)).wrapping_mul(0x85eb_ca6b);
    z = (z ^ (z >> 13)).wrapping_mul(0xc2b2_ae35);
    z ^= z >> 16;
    let channel = |bits: u32| 0.2 + 0.7 * ((bits & 0xff) as f32 / 255.0);
    [channel(z), channel(z >> 8), channel(z >> 16)]
}

fn geometry_error(message: String) -> WorldError {
    WorldError::Geometry(message)
}

/// Build a flat-shaded scene from BSP bytes.
///
/// `data` is the whole `.bsp` file. Returns chunks with one colour per
/// texinfo so faces from different materials are visually distinguishable.
pub fn build_scene(data: &[u8]) -> Result<RenderScene, WorldError> {
    Ok(build_scene_with_stats(data)?.0)
}

/// [`build_scene`] plus [`WorldStats`] (faces considered, degenerate
/// faces skipped, triangles emitted).
pub fn build_scene_with_stats(data: &[u8]) -> Result<(RenderScene, WorldStats), WorldError> {
    let bsp = BspFile::parse(data)?;
    let vertices = bsp.vertices()?;
    let edges = bsp.edges()?;
    let surf_edges = bsp.surf_edges()?;
    let faces = bsp.faces()?;
    let models = bsp.models()?;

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
    // BTreeMap: chunks come out sorted by texinfo index, deterministically.
    let mut chunks: BTreeMap<i32, MeshChunk> = BTreeMap::new();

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

        let texinfo = i32::from(face.texinfo);
        let chunk = chunks.entry(texinfo).or_insert_with(|| MeshChunk {
            positions: Vec::new(),
            indices: Vec::new(),
            color: color_for_texinfo(texinfo),
            ..Default::default()
        });
        let base = u32::try_from(chunk.positions.len()).map_err(|_| {
            geometry_error(format!(
                "chunk for texinfo {texinfo} exceeds u32 vertex indices"
            ))
        })?;
        chunk.positions.extend_from_slice(&polygon);
        for i in 1..polygon.len() - 1 {
            chunk
                .indices
                .extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
        }
        stats.triangles += polygon.len() - 2;
    }

    let scene = RenderScene {
        chunks: chunks.into_values().collect(),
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

    /// Assemble a BSP from raw lump payloads. Faces are
    /// `(firstedge, numedges, texinfo)`; models are `(firstface, numfaces)`.
    /// Every record size is a multiple of 4, so lump offsets stay
    /// 4-byte aligned (as vbsp writes them).
    fn make_bsp(
        vertices: &[[f32; 3]],
        edges: &[[u16; 2]],
        surfedges: &[i32],
        faces: &[(i32, i16, i16)],
        models: &[(i32, i32)],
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
        // One zeroed texinfo record; build_scene only uses texinfo as a key.
        let texinfo_bytes = vec![0u8; 72];

        let lumps: [(usize, Vec<u8>); 6] = [
            (asset_bsp::LUMP_VERTEXES, vertex_bytes),
            (asset_bsp::LUMP_TEXINFO, texinfo_bytes),
            (asset_bsp::LUMP_FACES, face_bytes),
            (asset_bsp::LUMP_EDGES, edge_bytes),
            (asset_bsp::LUMP_SURFEDGES, surfedge_bytes),
            (asset_bsp::LUMP_MODELS, model_bytes),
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
                triangles: 2
            }
        );
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions, vertices);
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(scene.triangle_count(), 2);
        for c in chunk.color {
            assert!((0.2..=0.9).contains(&c), "colour channel {c} out of range");
        }

        // Thin wrapper agrees, and colour is deterministic across builds.
        let scene2 = build_scene(&bytes).expect("wrapper builds");
        assert_eq!(scene2.chunks.len(), 1);
        assert_eq!(scene2.chunks[0].color, chunk.color);
        assert_eq!(scene2.chunks[0].positions, chunk.positions);
        assert_eq!(scene2.chunks[0].indices, chunk.indices);
    }

    #[test]
    fn groups_by_texinfo_in_ascending_order() {
        let (vertices, edges, _surfedges) = quad_parts();
        // Two faces over the same quad walk, texinfo 1 first in the file,
        // texinfo 0 second: chunks must come out sorted by texinfo.
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let bytes = make_bsp(
            &vertices,
            &edges,
            &surfedges,
            &[(0, 4, 1), (4, 4, 0)],
            &[(0, 2)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.faces, 2);
        assert_eq!(stats.triangles, 4);
        assert_eq!(scene.chunks.len(), 2);
        for chunk in &scene.chunks {
            assert_eq!(chunk.positions, vertices);
            assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
        }
        // Chunk order is ascending texinfo (0 before 1), each with its
        // own deterministic colour.
        assert_eq!(scene.chunks[0].color, color_for_texinfo(0));
        assert_eq!(scene.chunks[1].color, color_for_texinfo(1));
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
                triangles: 2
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
        assert!(stats.faces > 5_000, "faces {}", stats.faces);
        assert!(stats.triangles > 10_000, "triangles {}", stats.triangles);
        assert_eq!(stats.skipped, 0);
        assert_eq!(scene.triangle_count(), stats.triangles);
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
        }
    }
}
