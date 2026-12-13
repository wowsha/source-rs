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
//! M3 scope notes: face lightmaps are packed into atlas pages
//! (see `lightmap` module) and chunks are grouped by
//! `(material, lightmap_page)` — a chunk carries one page index, so
//! unlit faces form their own `None`-page chunks and lit faces split
//! by page. `lm_uv` is parallel to `positions` exactly when the
//! chunk has a page, empty otherwise. Animated styles and bump
//! sample sets are not accumulated yet (style 0 only).
//!
//! M5 scope notes: brush entities (models 1..n, mapped from entity
//! `model "*N"` keys) are emitted at spawn pose in addition to
//! model 0, after all model-0 faces, into the same
//! `(material, lightmap_page)` chunks. Stored brush-model verts are
//! model-local (VBSP subtracts the entity origin; `dmodel.mins/maxs`
//! bound the local verts), so emitted positions are
//! `T(origin)·R(angles)·local` with the Source `AngleMatrix`
//! convention (`crate::transform`), while texture/lightmap UVs are
//! computed from the *local* polygon — texinfo axes and offsets are
//! stored in model-local space too (verified on shipped bytes: luxel
//! coords from local positions land inside each face's
//! `mins..mins+size` span, from world positions they are off by
//! `axis·origin`). `MeshChunk` carries no normal buffer, so there
//! are no normals to rotate. See `WorldStats` for the brush counts.
//!
//! M2 scope notes: displacement faces (`dispinfo >= 0`) are still
//! emitted as their flat base polygon — displacement grids replace
//! them in a later milestone (`docs/WORLD.md` §3.3). A face whose
//! texinfo/texdata/name chain does not resolve (out-of-range index,
//! empty lumps, bad name) still emits geometry under a synthetic
//! fallback material name `texinfo/<index>` with zero UVs counted in
//! `uv_missing`, rather than aborting the whole map for one bad face;
//! shipped HL2 maps resolve every face.

use std::collections::{BTreeMap, HashSet};

use asset_bsp::{BspFile, DFace, DModel, EntityEntry};
use engine_core::scene::{MeshChunk, RenderScene};
use glam::{Mat4, Vec3};

use crate::WorldError;
use crate::lightmap::{self, LightmapAtlas};
use crate::transform::entity_transform;

/// Counts from one [`build_scene_with_stats`] run.
///
/// `faces` is the number of faces considered across model 0 and all
/// emitted brush models (model-0 faces = `faces - brush_faces`);
/// `triangles` is the number of triangles emitted in total
/// (model-0 triangles = `triangles - brush_triangles`);
/// `materials` is the number of **distinct** material names emitted
/// (chunks may outnumber it: chunks split by lightmap page, see
/// module docs); `uv_missing` is the number of emitted vertices
/// whose UV had at least one component fall back to `0.0` (zero
/// texdata dimension or unresolvable texinfo/texdata);
/// `lightmap_pages` is the number of atlas pages built; `luxels`
/// is the total number of style-0 luxels packed into those pages;
/// `lm_missing` is the number of faces that claimed samples
/// (`lightofs >= 0`) but could not be packed (empty styles,
/// bad/negative size, block outside the lighting lump, rect larger
/// than a page, or unresolvable texinfo). Faces with `lightofs < 0`
/// are unlit by definition and never count missing.
///
/// Brush-entity counts (M5): `brush_models` is the number of distinct
/// models 1..n placed from entities and processed (including models
/// that turn out to have zero faces); `brush_faces` /
/// `brush_triangles` are the faces considered / triangles emitted
/// from those models. `brush_skipped` counts brush candidates that
/// were *not* processed: unparseable `model "*…"` strings, `*0`,
/// indexes with no such model, models already claimed by an earlier
/// entity, `prop_*` entities (studio models, not brushes), models
/// with a bad face range, and `func_breakable_surf` /
/// `func_areaportal` models that produce no visible geometry.
/// Entities whose `model` does not start with `*` (`.mdl` paths,
/// sprites) are not brush candidates and never count here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct WorldStats {
    pub faces: usize,
    pub skipped: usize,
    pub triangles: usize,
    pub materials: usize,
    pub uv_missing: usize,
    pub lightmap_pages: usize,
    pub luxels: usize,
    pub lm_missing: usize,
    pub brush_models: usize,
    pub brush_faces: usize,
    pub brush_triangles: usize,
    pub brush_skipped: usize,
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
    lightmap_s: [f32; 4],
    lightmap_t: [f32; 4],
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
                lightmap_s: texinfo.lightmap_s(),
                lightmap_t: texinfo.lightmap_t(),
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

/// One brush entity's spawn placement: model index plus the
/// `T(origin)·R(angles)` transform applied to its local verts.
struct BrushPlacement {
    model_index: usize,
    transform: Mat4,
}

/// Parse a brush-model reference `"*<n>"`. Anything else (studio
/// model paths, sprites, plain numbers, garbage) is `None` — callers
/// treat a `*`-prefixed but unparseable/index-less value as a skipped
/// brush candidate rather than an error, so one bad entity key never
/// loses the map. Whitespace around the value and index is tolerated
/// (Hammer never writes it; hand-authored maps might).
fn parse_brush_model_index(model: &str) -> Option<usize> {
    let digits = model.trim().strip_prefix('*')?;
    digits.trim().parse::<usize>().ok()
}

/// Whether a model range would emit at least one triangle (a face
/// with >= 3 edges). Ranges that are negative, overflowing or past
/// the faces lump count as no geometry here; the caller re-validates
/// the range before emitting.
fn model_has_visible_geometry(model: &DModel, faces: &[DFace]) -> bool {
    let Ok(first) = usize::try_from(model.firstface) else {
        return false;
    };
    let Ok(count) = usize::try_from(model.numfaces) else {
        return false;
    };
    let Some(end) = first.checked_add(count) else {
        return false;
    };
    faces
        .get(first..end)
        .is_some_and(|range| range.iter().any(|f| f.numedges >= 3))
}

/// Finite-or-default for an authored vector: a `NaN`/`inf` component
/// (reachable via the `"inf"`/`"NaN"` spellings `f32::from_str`
/// accepts) would poison every emitted position, so the whole
/// vector falls back to zero, matching a missing key.
fn finite_or_zero(v: [f32; 3]) -> [f32; 3] {
    if Vec3::from_array(v).is_finite() {
        v
    } else {
        [0.0, 0.0, 0.0]
    }
}

/// Map entities to brush placements in entity-lump encounter order
/// (first entity wins per model index; duplicates are skipped, as
/// the collision builder treats them). Returns the placements and
/// the number of brush candidates skipped — see [`WorldStats`] for
/// exactly what counts. Classnames are matched case-insensitively;
/// a missing classname is treated as a generic brush candidate (the
/// engine's generic entity fallback renders any `*N` model).
/// `func_door`/`func_brush`/`func_wall`/`func_rotating` and every
/// other mapped class render at spawn pose; only `prop_*` (studio
/// models) and geometry-less `func_breakable_surf` /
/// `func_areaportal` are skipped.
fn brush_placements(
    entities: &[EntityEntry],
    models: &[DModel],
    faces: &[DFace],
) -> (Vec<BrushPlacement>, usize) {
    let mut placements: Vec<BrushPlacement> = Vec::new();
    let mut placed: HashSet<usize> = HashSet::new();
    let mut skipped = 0usize;
    for entity in entities {
        let Some(model_str) = entity.get_str("model") else {
            continue;
        };
        if !model_str.trim().starts_with('*') {
            continue; // .mdl path / sprite / plain number: not a brush candidate
        }
        let Some(model_index) = parse_brush_model_index(model_str).filter(|&i| i > 0) else {
            skipped += 1;
            continue;
        };
        let Some(model) = models.get(model_index) else {
            skipped += 1;
            continue;
        };
        let classname = entity.classname().unwrap_or("").trim().to_ascii_lowercase();
        if classname.starts_with("prop_") || placed.contains(&model_index) {
            skipped += 1;
            continue;
        }
        // Trigger volumes are never drawn (their brush faces use the orange
        // `tools/toolstrigger` material). The same goes for portals, occluders
        // and `func_lod` (distance-only geometry with no LOD fade yet).
        let always_invisible = classname.starts_with("trigger_")
            || matches!(
                classname.as_str(),
                "func_areaportal" | "func_areaportalwindow" | "func_occluder" | "func_lod"
            );
        if always_invisible {
            skipped += 1;
            continue;
        }
        if classname == "func_breakable_surf" && !model_has_visible_geometry(model, faces) {
            skipped += 1;
            continue;
        }
        let origin = finite_or_zero(entity.origin().unwrap_or([0.0, 0.0, 0.0]));
        let angles = finite_or_zero(entity.angles().unwrap_or([0.0, 0.0, 0.0]));
        placements.push(BrushPlacement {
            model_index,
            transform: entity_transform(origin, angles),
        });
        placed.insert(model_index);
    }
    (placements, skipped)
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
    // Lighting bytes: prefer LDR (lump 8) while M3 has no HDR tonemap — HDR
    // luxels are linear and need exposure/tonemap or they read too dark.
    // Both lumps share the ColorRGBExp32 encoding; revisit at M7.
    let lighting_ldr = bsp.lighting()?;
    let lighting: &[u8] = if lighting_ldr.is_empty() {
        bsp.lighting_hdr()?
    } else {
        lighting_ldr
    };
    let mut atlas = LightmapAtlas::default();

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
    // BTreeMap: chunks come out sorted by (material name, lightmap
    // page) — stable alphabetical order, deterministically. A chunk
    // carries a single page index, so lit faces of one material split
    // across pages and unlit faces (`None`) form their own chunks.
    let mut chunks: BTreeMap<(String, Option<u32>), MeshChunk> = BTreeMap::new();

    // Emission order (M5): every model-0 face first, in index order,
    // with no transform; then brush-model faces in entity encounter
    // order, each face range in index order. Model-0 faces therefore
    // keep their exact pre-M5 chunk prefixes (positions, UVs, lm_uvs
    // and atlas rects) when a map has brush entities, and the whole
    // model-0 path is byte-identical when it has none. A malformed
    // entity lump loses only the brush transforms (identity
    // placements are not invented), never model 0.
    let entities = bsp.entities().unwrap_or_default();
    let (placements, skipped) = brush_placements(&entities, models, faces);
    stats.brush_skipped = skipped;
    // (face index, spawn transform, is-brush-model face)
    let mut jobs: Vec<(usize, Option<Mat4>, bool)> =
        Vec::with_capacity(num_faces + placements.len() * 4);
    jobs.extend((first_face..face_end).map(|i| (i, None, false)));
    for placement in &placements {
        let model = &models[placement.model_index];
        let range = usize::try_from(model.firstface)
            .ok()
            .zip(usize::try_from(model.numfaces).ok())
            .and_then(|(first, count)| first.checked_add(count).map(|end| (first, end)))
            .filter(|&(_first, end)| end <= faces.len());
        let Some((first, end)) = range else {
            stats.brush_skipped += 1;
            continue;
        };
        stats.brush_models += 1;
        jobs.extend((first..end).map(|i| (i, Some(placement.transform), true)));
    }

    for &(face_index, transform, is_brush) in &jobs {
        let face = &faces[face_index];
        stats.faces += 1;
        if is_brush {
            stats.brush_faces += 1;
        }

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

        // Lightmap: pack style-0 luxels for claimed faces
        // (`lightofs >= 0`). Unlit faces keep `lightmap_page = None`
        // (renderer falls back to white); claimed-but-unpackable
        // faces count in `lm_missing` and stay unlit.
        let mut lm_uvs: Vec<[f32; 2]> = Vec::new();
        let mut lightmap_page: Option<u32> = None;
        if face.lightofs() >= 0 {
            let packed = match resolved {
                Some(r) => lightmap::pack_face(&mut atlas, face, lighting).map(|rect| {
                    let uvs = lightmap::face_lm_uvs(
                        &polygon,
                        r.lightmap_s,
                        r.lightmap_t,
                        face,
                        rect,
                        atlas.page_size(),
                    );
                    (rect, uvs)
                }),
                None => None,
            };
            match packed {
                Some((rect, uvs)) => {
                    stats.luxels += (rect.width as usize) * (rect.height as usize);
                    lightmap_page = Some(rect.page);
                    lm_uvs = uvs;
                }
                None => stats.lm_missing += 1,
            }
        }

        let chunk = chunks
            .entry((material.clone(), lightmap_page))
            .or_insert_with(|| MeshChunk {
                positions: Vec::new(),
                uv: Vec::new(),
                indices: Vec::new(),
                color: color_for_material(&material),
                material: Some(material),
                texture: None,
                lm_uv: Vec::new(),
                lightmap_page,
                alpha_test: None,
            });
        let base = u32::try_from(chunk.positions.len()).map_err(|_| {
            geometry_error(format!(
                "chunk for material {} exceeds u32 vertex indices",
                chunk.material.as_deref().unwrap_or("?")
            ))
        })?;
        // Positions only: brush-model verts are model-local and are
        // placed by the entity spawn transform. UVs/lm_uvs above were
        // computed from the local polygon on purpose — texinfo axes
        // are stored in that same local space (module docs).
        match transform {
            None => chunk.positions.extend_from_slice(&polygon),
            Some(mat) => chunk.positions.extend(
                polygon
                    .iter()
                    .map(|p| mat.transform_point3(Vec3::from_array(*p)).to_array()),
            ),
        }
        chunk.uv.extend(uvs);
        chunk.lm_uv.extend(lm_uvs);
        debug_assert_eq!(
            chunk.uv.len(),
            chunk.positions.len(),
            "MeshChunk.uv must stay parallel to positions"
        );
        debug_assert!(
            chunk.lightmap_page.is_none() || chunk.lm_uv.len() == chunk.positions.len(),
            "MeshChunk.lm_uv must stay parallel to positions when lit"
        );
        for i in 1..polygon.len() - 1 {
            chunk
                .indices
                .extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
        }
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        stats.triangles += polygon.len() - 2;
        if is_brush {
            stats.brush_triangles += polygon.len() - 2;
        }
    }

    for chunk in chunks.values() {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        debug_assert!(
            (chunk.lightmap_page.is_some() && chunk.lm_uv.len() == chunk.positions.len())
                || (chunk.lightmap_page.is_none() && chunk.lm_uv.is_empty()),
            "MeshChunk lm_uv/page invariant violated"
        );
    }
    stats.materials = chunks
        .keys()
        .map(|(name, _)| name.as_str())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let pages = atlas.into_pages();
    stats.lightmap_pages = pages.len();
    let scene = RenderScene {
        chunks: chunks.into_values().collect(),
        lightmap_pages: pages,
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
        face_record_lit(
            firstedge,
            numedges,
            texinfo,
            [0, 255, 255, 255],
            -1,
            [0, 0],
            [0, 0],
        )
    }

    /// Face record with explicit lightmap fields (offsets per
    /// `docs/FORMATS.md` §2.1: styles @16, lightofs @20, mins @28,
    /// size @36 — size is count-1 per axis).
    fn face_record_lit(
        firstedge: i32,
        numedges: i16,
        texinfo: i16,
        styles: [u8; 4],
        lightofs: i32,
        mins: [i32; 2],
        size: [i32; 2],
    ) -> Vec<u8> {
        let mut rec = vec![0u8; 56];
        put_at(&mut rec, 4, &firstedge.to_le_bytes());
        put_at(&mut rec, 8, &numedges.to_le_bytes());
        put_at(&mut rec, 10, &texinfo.to_le_bytes());
        put_at(&mut rec, 12, &(-1i16).to_le_bytes()); // dispinfo
        put_at(&mut rec, 16, &styles);
        put_at(&mut rec, 20, &lightofs.to_le_bytes());
        put_at(&mut rec, 28, &mins[0].to_le_bytes());
        put_at(&mut rec, 32, &mins[1].to_le_bytes());
        put_at(&mut rec, 36, &size[0].to_le_bytes());
        put_at(&mut rec, 40, &size[1].to_le_bytes());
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
        texinfo_record_lm(s, t, [0.0; 4], [0.0; 4], flags, texdata)
    }

    /// Texinfo record with explicit lightmap axes (@32/@48).
    fn texinfo_record_lm(
        s: [f32; 4],
        t: [f32; 4],
        lm_s: [f32; 4],
        lm_t: [f32; 4],
        flags: i32,
        texdata: i32,
    ) -> Vec<u8> {
        let mut rec = Vec::with_capacity(72);
        for v in s
            .iter()
            .chain(t.iter())
            .chain(lm_s.iter())
            .chain(lm_t.iter())
        {
            rec.extend_from_slice(&v.to_le_bytes());
        }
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
        let mut face_bytes = Vec::new();
        for &(firstedge, numedges, texinfo) in faces {
            face_bytes.extend_from_slice(&face_record(firstedge, numedges, texinfo));
        }
        make_bsp_core(
            vertices,
            edges,
            surfedges,
            &face_bytes,
            models,
            texinfo_records,
            texdata_records,
            names,
            &[],
        )
    }

    /// Builder for lightmap tests: explicit face records plus extra
    /// raw lumps (lighting 8 / HDR 53; lengths must stay 4-aligned and
    /// are written before the string-data lump).
    #[allow(clippy::too_many_arguments)]
    fn make_bsp_lit(
        vertices: &[[f32; 3]],
        edges: &[[u16; 2]],
        surfedges: &[i32],
        face_records: &[Vec<u8>],
        models: &[(i32, i32)],
        texinfo_records: &[Vec<u8>],
        texdata_records: &[Vec<u8>],
        names: &[&str],
        extra_lumps: &[(usize, Vec<u8>)],
    ) -> Vec<u8> {
        let face_bytes: Vec<u8> = face_records.concat();
        make_bsp_core(
            vertices,
            edges,
            surfedges,
            &face_bytes,
            models,
            texinfo_records,
            texdata_records,
            names,
            extra_lumps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_bsp_core(
        vertices: &[[f32; 3]],
        edges: &[[u16; 2]],
        surfedges: &[i32],
        face_bytes_in: &[u8],
        models: &[(i32, i32)],
        texinfo_records: &[Vec<u8>],
        texdata_records: &[Vec<u8>],
        names: &[&str],
        extra_lumps: &[(usize, Vec<u8>)],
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
        let face_bytes = face_bytes_in;
        let mut model_bytes = Vec::new();
        for &(firstface, numfaces) in models {
            model_bytes.extend_from_slice(&model_record(firstface, numfaces));
        }
        let texinfo_bytes: Vec<u8> = texinfo_records.concat();
        let texdata_bytes: Vec<u8> = texdata_records.concat();
        let (string_data, string_table) = string_lumps(names);

        let mut lumps: Vec<(usize, Vec<u8>)> = vec![
            (asset_bsp::LUMP_VERTEXES, vertex_bytes),
            (asset_bsp::LUMP_TEXINFO, texinfo_bytes),
            (asset_bsp::LUMP_TEXDATA, texdata_bytes),
            (asset_bsp::LUMP_FACES, face_bytes.to_vec()),
            (asset_bsp::LUMP_EDGES, edge_bytes),
            (asset_bsp::LUMP_SURFEDGES, surfedge_bytes),
            (asset_bsp::LUMP_MODELS, model_bytes),
            (asset_bsp::LUMP_TEXDATA_STRING_TABLE, string_table),
        ];
        // Extra lumps (lighting etc.) before string data so offsets
        // stay 4-aligned; their lengths must be multiples of 4.
        for (idx, bytes) in extra_lumps {
            assert_eq!(bytes.len() % 4, 0, "extra lump {idx} must be 4-aligned");
            lumps.push((*idx, bytes.clone()));
        }
        lumps.push((asset_bsp::LUMP_TEXDATA_STRING_DATA, string_data));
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
                uv_missing: 0,
                lightmap_pages: 0,
                luxels: 0,
                lm_missing: 0,
                brush_models: 0,
                brush_faces: 0,
                brush_triangles: 0,
                brush_skipped: 0
            }
        );
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions, vertices);
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(scene.triangle_count(), 2);
        assert_eq!(chunk.material.as_deref(), Some("dev/default"));
        // Builder faces are unlit (lightofs -1): no page, no lm_uv.
        assert_eq!(chunk.lightmap_page, None);
        assert!(chunk.lm_uv.is_empty());
        assert!(scene.lightmap_pages.is_empty());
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
                uv_missing: 0,
                lightmap_pages: 0,
                luxels: 0,
                lm_missing: 0,
                brush_models: 0,
                brush_faces: 0,
                brush_triangles: 0,
                brush_skipped: 0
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

    // ---------- brush entities (M5 synthetic) ----------

    /// Entity-lump bytes padded to a 4-byte multiple (the synthetic
    /// builder requires 4-aligned lump lengths).
    fn entities_bytes(text: &str) -> Vec<u8> {
        let mut bytes = text.as_bytes().to_vec();
        while bytes.len() % 4 != 0 {
            bytes.push(b'\n');
        }
        bytes
    }

    #[test]
    fn brush_entity_yaw90_transforms_positions_uvs_stay_local() {
        let (vertices, edges, _) = quad_parts();
        // Two identical quads: face 0 in model 0, face 1 in model 1
        // owned by a func_door at origin (10,20,30) yawed 90 degrees.
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let entities = entities_bytes(
            "{\n\"classname\" \"worldspawn\"\n}\n\
             {\n\"classname\" \"func_door\"\n\"model\" \"*1\"\n\
             \"origin\" \"10 20 30\"\n\"angles\" \"0 90 0\"\n}\n",
        );
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record(0, 4, 0), face_record(4, 4, 0)],
            &[(0, 1), (1, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[(asset_bsp::LUMP_ENTITIES, entities)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("brush quad builds");
        assert_eq!(stats.faces, 2);
        assert_eq!(stats.brush_faces, 1);
        assert_eq!(stats.triangles, 4);
        assert_eq!(stats.brush_triangles, 2);
        assert_eq!(stats.brush_models, 1);
        assert_eq!(stats.brush_skipped, 0);
        assert_eq!(scene.chunks.len(), 1, "same material merges both faces");
        let chunk = &scene.chunks[0];
        // Model-0 quad is byte-identical to the stored verts.
        assert_eq!(&chunk.positions[0..4], &vertices[..]);
        // Yaw +90 (Rz90: x,y -> -y,x) then translate by (10,20,30),
        // hand-computed from the local quad (0,0,0),(128,0,0),
        // (128,128,0),(0,128,0). Tolerance covers f32 cos(90deg) != 0.
        let expected = [
            [10.0, 20.0, 30.0],
            [10.0, 148.0, 30.0],
            [-118.0, 148.0, 30.0],
            [-118.0, 20.0, 30.0],
        ];
        for (got, want) in chunk.positions[4..8].iter().zip(expected.iter()) {
            for c in 0..3 {
                assert!(
                    (got[c] - want[c]).abs() < 1e-3,
                    "brush vertex {got:?} vs hand-computed {want:?}"
                );
            }
        }
        // UVs come from the LOCAL polygon (texinfo axes are stored in
        // model-local space): identical to the model-0 face's UVs.
        assert_eq!(&chunk.uv[4..8], &chunk.uv[0..4]);
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        assert_eq!(chunk.uv.len(), chunk.positions.len());
    }

    #[test]
    fn brush_entity_bad_model_strings_and_skips_do_not_panic() {
        let (vertices, edges, _) = quad_parts();
        // Five quads; models: 0:(face0) 1:(face1) 2:(face2) 3:(face3)
        // 4:(no faces). Face 4 exists in the lump but belongs to no
        // emitted range.
        let mut surfedges = Vec::new();
        let mut face_records = Vec::new();
        for i in 0..5i32 {
            surfedges.extend_from_slice(&[1, -2, 3, -4]);
            face_records.push(face_record(i * 4, 4, 0));
        }
        let entities = entities_bytes(
            "{\n\"classname\" \"worldspawn\"\n}\n\
             {\n\"classname\" \"func_door\"\n\"model\" \"*1\"\n\
             \"origin\" \"1000 0 0\"\n\"angles\" \"0 0 0\"\n}\n\
             {\n\"classname\" \"func_door\"\n\"model\" \"*1\"\n\
             \"origin\" \"2000 0 0\"\n}\n\
             {\n\"classname\" \"func_brush\"\n\"model\" \"*abc\"\n}\n\
             {\n\"classname\" \"func_brush\"\n\"model\" \"*99\"\n}\n\
             {\n\"classname\" \"func_brush\"\n\"model\" \"*0\"\n}\n\
             {\n\"classname\" \"prop_static\"\n\"model\" \"*2\"\n}\n\
             {\n\"classname\" \"prop_dynamic\"\n\"model\" \"models/props_x.mdl\"\n}\n\
             {\n\"classname\" \"func_wall\"\n\"model\" \"*2\"\n\
             \"origin\" \"inf 0 0\"\n}\n\
             {\n\"classname\" \"func_breakable_surf\"\n\"model\" \"*3\"\n}\n\
             {\n\"classname\" \"func_areaportal\"\n\"model\" \"*4\"\n}\n",
        );
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &face_records,
            &[(0, 1), (1, 1), (2, 1), (3, 1), (4, 0)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[(asset_bsp::LUMP_ENTITIES, entities)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("bad entities do not abort");
        // Placed: *1 (first func_door), *2 (func_wall, inf origin
        // sanitized to identity), *3 (func_breakable_surf has real
        // faces, so the conditional skip does not fire). Skipped:
        // duplicate *1, *abc, *99 (no such model), *0, prop_static
        // *2, func_areaportal *4 (no faces). The .mdl prop is not a
        // brush candidate at all.
        assert_eq!(stats.brush_models, 3, "stats {stats:?}");
        assert_eq!(stats.brush_skipped, 6, "stats {stats:?}");
        assert_eq!(stats.faces, 4);
        assert_eq!(stats.brush_faces, 3);
        assert_eq!(stats.triangles, 8);
        assert_eq!(stats.brush_triangles, 6);
        assert_eq!(stats.skipped, 0);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions.len(), 16);
        assert_eq!(&chunk.positions[0..4], &vertices[..], "model 0 unchanged");
        let shifted: Vec<[f32; 3]> = vertices
            .iter()
            .map(|v| [v[0] + 1000.0, v[1], v[2]])
            .collect();
        assert_eq!(&chunk.positions[4..8], &shifted[..], "first *1 entity wins");
        assert_eq!(
            &chunk.positions[8..12],
            &vertices[..],
            "inf origin sanitizes to identity, no angles key"
        );
        assert_eq!(
            &chunk.positions[12..16],
            &vertices[..],
            "missing origin/angles keys are identity"
        );
        for pos in &chunk.positions {
            assert!(pos.iter().all(|c| c.is_finite()), "finite {pos:?}");
        }
        assert_eq!(chunk.uv.len(), chunk.positions.len());
    }

    // ---------- lightmaps (M3 synthetic) ----------

    /// One lit quad: world 0..128 in X/Y, lightmap vectors 1/64 per
    /// unit with `w = 1.0` on both axes, face mins `[1,1]`, stored
    /// size `[1,1]` (a 2x2 luxel block). So `dot + w - mins` spans
    /// `0..2` — dropping either the `+w` term or the mins subtraction
    /// shifts every lm_uv asserted below.
    fn lit_quad_bytes(extra_lumps: &[(usize, Vec<u8>)]) -> Vec<u8> {
        let (vertices, edges, surfedges) = quad_parts();
        make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_lit(
                0,
                4,
                0,
                [0, 255, 255, 255],
                0,
                [1, 1],
                [1, 1],
            )],
            &[(0, 1)],
            &[texinfo_record_lm(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [1.0 / 64.0, 0.0, 0.0, 1.0],
                [0.0, 1.0 / 64.0, 0.0, 1.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/LIT"],
            extra_lumps,
        )
    }

    fn page_pixel(page: &engine_core::scene::LightmapPage, x: usize, y: usize) -> [u8; 4] {
        let i = (y * page.width as usize + x) * 4;
        [
            page.rgba8[i],
            page.rgba8[i + 1],
            page.rgba8[i + 2],
            page.rgba8[i + 3],
        ]
    }

    #[test]
    fn lit_quad_decodes_luxels_packs_and_lm_uv() {
        // 2x2 luxels, row-major (s fastest):
        //   (0,0) exp 0:  [255,0,0,0]     -> (255,0,0)
        //   (1,0) exp -1: [0,255,0,255]   -> (0,128,0)  (0.5*255=127.5->128)
        //   (0,1) exp +1: [0,0,128,1]     -> (0,0,255)  (128*2/255>1 clamps)
        //   (1,1) exp 0:  [128,64,32,0]   -> (128,64,32)
        let lighting: Vec<u8> =
            [255, 0, 0, 0, 0, 255, 0, 255, 0, 0, 128, 1, 128, 64, 32, 0].to_vec();
        let bytes = lit_quad_bytes(&[(asset_bsp::LUMP_LIGHTING, lighting)]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("lit quad builds");
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(stats.luxels, 4);
        assert_eq!(stats.lm_missing, 0);
        assert_eq!(stats.materials, 1);
        assert_eq!(scene.lightmap_pages.len(), 1);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.lightmap_page, Some(0));
        assert_eq!(chunk.lm_uv.len(), chunk.positions.len());
        // Hand-computed (see lit_quad_bytes): continuous luxel coords
        // clamped to the rect's texel-centre range [0.5, 1.5] (raw
        // far-edge coords are 2.5), atlas = (0 + coord)/1024.
        let p = 1024.0f32;
        assert_eq!(
            chunk.lm_uv,
            vec![
                [0.5 / p, 0.5 / p],
                [1.5 / p, 0.5 / p],
                [1.5 / p, 1.5 / p],
                [0.5 / p, 1.5 / p],
            ]
        );
        for uv in &chunk.lm_uv {
            assert!(uv.iter().all(|c| (0.0..=1.0).contains(c)), "lm_uv {uv:?}");
        }
        let page = &scene.lightmap_pages[0];
        assert_eq!((page.width, page.height), (1024, 1024));
        assert_eq!(page.rgba8.len(), 1024 * 1024 * 4);
        assert_eq!(page_pixel(page, 0, 0), [255, 0, 0, 255]);
        assert_eq!(page_pixel(page, 1, 0), [0, 128, 0, 255]);
        assert_eq!(page_pixel(page, 0, 1), [0, 0, 255, 255]);
        assert_eq!(page_pixel(page, 1, 1), [128, 64, 32, 255]);
        // 1-luxel padding after the rect (right and below) is
        // edge-replicated, so edge filtering blends the face's own
        // edge colour, never black padding or a neighbour rect.
        assert_eq!(page_pixel(page, 2, 0), [0, 128, 0, 255]);
        assert_eq!(page_pixel(page, 0, 2), [0, 0, 255, 255]);
        assert_eq!(page_pixel(page, 2, 2), [128, 64, 32, 255]);
        assert_eq!(page_pixel(page, 3, 0), [0, 0, 0, 0]);
    }

    #[test]
    fn ldr_lump_preferred_over_hdr_with_hdr_fallback() {
        // Production policy (geometry.rs): LDR (lump 8) first while
        // M3 has no HDR tonemap; HDR (lump 53) only as fallback.
        let ldr = [255u8, 0, 0, 0].repeat(4);
        let hdr = [0u8, 255, 0, 0].repeat(4);
        let bytes = lit_quad_bytes(&[
            (asset_bsp::LUMP_LIGHTING, ldr),
            (asset_bsp::LUMP_LIGHTING_HDR, hdr.clone()),
        ]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(stats.luxels, 4);
        assert_eq!(page_pixel(&scene.lightmap_pages[0], 0, 0), [255, 0, 0, 255]);

        // LDR absent/empty -> HDR block is used.
        let bytes = lit_quad_bytes(&[(asset_bsp::LUMP_LIGHTING_HDR, hdr)]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(page_pixel(&scene.lightmap_pages[0], 0, 0), [0, 255, 0, 255]);
    }

    #[test]
    fn lit_and_unlit_faces_of_one_material_split() {
        let (vertices, edges, _) = quad_parts();
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let lighting = [64u8, 128, 192, 0].repeat(4);
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[
                face_record_lit(0, 4, 0, [0, 255, 255, 255], 0, [1, 1], [1, 1]),
                face_record(4, 4, 0), // unlit: lightofs -1
            ],
            &[(0, 2)],
            &[texinfo_record_lm(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [1.0 / 64.0, 0.0, 0.0, 1.0],
                [0.0, 1.0 / 64.0, 0.0, 1.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/LIT"],
            &[(asset_bsp::LUMP_LIGHTING, lighting)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.materials, 1, "one distinct material");
        assert_eq!(scene.chunks.len(), 2, "split by (material, page)");
        // Key order (name, None) sorts before (name, Some(_)).
        assert_eq!(scene.chunks[0].lightmap_page, None);
        assert!(scene.chunks[0].lm_uv.is_empty());
        assert_eq!(scene.chunks[1].lightmap_page, Some(0));
        assert_eq!(scene.chunks[1].lm_uv.len(), 4);
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(stats.lm_missing, 0);
    }

    #[test]
    fn many_lit_faces_overflow_to_multiple_pages() {
        let (vertices, edges, face_surfedges) = quad_parts();
        const FACES: usize = 300;
        const LUXELS_PER_FACE: usize = 64 * 64; // stored size [63,63]
        let mut surfedges = Vec::with_capacity(FACES * 4);
        let mut face_records = Vec::with_capacity(FACES);
        for i in 0..FACES {
            surfedges.extend_from_slice(&face_surfedges);
            face_records.push(face_record_lit(
                (i * 4) as i32,
                4,
                0,
                [0, 255, 255, 255],
                (i * LUXELS_PER_FACE * 4) as i32,
                [0, 0],
                [63, 63],
            ));
        }
        let mut lighting = vec![0u8; FACES * LUXELS_PER_FACE * 4];
        for px in lighting.chunks_exact_mut(4) {
            px.copy_from_slice(&[128, 64, 32, 0]);
        }
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &face_records,
            &[(0, FACES as i32)],
            &[texinfo_record_lm(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [0.5, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/LIT"],
            &[(asset_bsp::LUMP_LIGHTING, lighting)],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert!(stats.lightmap_pages >= 2, "pages {}", stats.lightmap_pages);
        assert_eq!(stats.lightmap_pages, scene.lightmap_pages.len());
        assert_eq!(stats.luxels, FACES * LUXELS_PER_FACE);
        assert_eq!(stats.lm_missing, 0);
        assert_eq!(stats.faces, FACES);
        assert_eq!(stats.triangles, FACES * 2);
        assert!(scene.chunks.len() >= 2, "chunks split across pages");
        for chunk in &scene.chunks {
            assert!(chunk.lightmap_page.is_some());
            assert_eq!(chunk.lm_uv.len(), chunk.positions.len());
            for uv in &chunk.lm_uv {
                assert!(uv.iter().all(|c| (0.0..=1.0).contains(c)), "lm_uv {uv:?}");
            }
        }
    }

    // ---------- direct-vs-atlas lightmap audit (HL2-gated) ----------

    /// For every lit model-0 face of d1_trainstation_01: compare
    /// (a) every raw luxel decoded straight from the lighting lump
    /// against the production atlas texel at the face's packed rect,
    /// and (b) per-vertex samples — direct (nearest + bilinear over
    /// the face's own block) vs the scene's `lm_uv` sampled in the
    /// production atlas (nearest + bilinear). Reports the global max
    /// errors, the worst 10 faces, and every `metal/metalgate001a`
    /// (spawn gate) face with its direct-data mean. Regression
    /// assertions: packing integrity and interior bilinear sampling
    /// stay within rounding (<=1 LSB); gate faces obey the same bound
    /// (their brightness is whatever the lump data says — printed).
    #[test]
    fn hl2_lightmap_direct_vs_atlas() {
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
        let (scene, stats) = build_scene_with_stats(&bytes).expect("trainstation builds");
        let bsp = BspFile::parse(&bytes).expect("parse");
        let faces = bsp.faces().expect("faces");
        let vertices = bsp.vertices().expect("vertices");
        let edges = bsp.edges().expect("edges");
        let surf_edges = bsp.surf_edges().expect("surfedges");
        let tex_infos = bsp.tex_infos().expect("texinfos");
        let tex_datas = bsp.tex_datas().expect("texdatas");
        let resolved_texinfos = resolve_texinfos(&bsp, tex_infos, tex_datas);
        // Mirror production lump choice (geometry.rs): LDR preferred.
        let lighting_ldr = bsp.lighting().expect("lighting");
        let lighting: &[u8] = if lighting_ldr.is_empty() {
            bsp.lighting_hdr().expect("lighting hdr")
        } else {
            lighting_ldr
        };
        let model0 = bsp.models().expect("models")[0];
        let first_face = model0.firstface as usize;
        let num_faces = model0.numfaces as usize;

        // Independent luxel decode (not `lightmap::decode_luxel`):
        // byte * 2^(signed exp) / 255, clamped, rounded.
        let direct_decode = |luxel: [u8; 4]| -> [u8; 3] {
            let scale = 2f32.powi(i32::from(luxel[3] as i8)) / 255.0;
            [
                ((f32::from(luxel[0]) * scale).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((f32::from(luxel[1]) * scale).clamp(0.0, 1.0) * 255.0).round() as u8,
                ((f32::from(luxel[2]) * scale).clamp(0.0, 1.0) * 255.0).round() as u8,
            ]
        };
        let bilinear = |get: &dyn Fn(i32, i32) -> [f64; 3], x: f32, y: f32| -> [f64; 3] {
            let x0 = x.floor() as i32;
            let y0 = y.floor() as i32;
            let fx = f64::from(x - x0 as f32);
            let fy = f64::from(y - y0 as f32);
            let c00 = get(x0, y0);
            let c10 = get(x0 + 1, y0);
            let c01 = get(x0, y0 + 1);
            let c11 = get(x0 + 1, y0 + 1);
            let mut out = [0.0f64; 3];
            for c in 0..3 {
                out[c] = c00[c] * (1.0 - fx) * (1.0 - fy)
                    + c10[c] * fx * (1.0 - fy)
                    + c01[c] * (1.0 - fx) * fy
                    + c11[c] * fx * fy;
            }
            out
        };

        struct FaceReport {
            face: usize,
            material: String,
            rect: crate::lightmap::PackedRect,
            lightofs: i32,
            style0: u8,
            max_luxel_diff: u8,
            max_vertex_nearest_diff: u8,
            max_vertex_bilinear_diff: f64,
            clamped_verts: usize,
            direct_block_mean: [f64; 3],
        }

        let mut sim = LightmapAtlas::new(crate::lightmap::LIGHTMAP_PAGE_SIZE);
        let mut cursors: BTreeMap<(String, Option<u32>), usize> = BTreeMap::new();
        let mut reports: Vec<FaceReport> = Vec::new();
        let mut global_max_luxel = 0u8;
        let mut global_max_nearest = 0u8;
        let mut global_max_bilinear = 0f64;
        let mut page_edge_rects = 0usize;

        for (face_index, face) in faces.iter().enumerate().skip(first_face).take(num_faces) {
            if face.numedges < 3 {
                continue;
            }
            let numedges = face.numedges as usize;
            let firstedge = face.firstedge as usize;
            let mut polygon: Vec<[f32; 3]> = Vec::with_capacity(numedges);
            for j in 0..numedges {
                let se = surf_edges[firstedge + j];
                let edge = &edges[se.unsigned_abs() as usize];
                let vi = if se >= 0 { edge.v[0] } else { edge.v[1] } as usize;
                polygon.push(vertices[vi].position);
            }
            let texinfo_index = i32::from(face.texinfo);
            let resolved = usize::try_from(texinfo_index)
                .ok()
                .and_then(|i| resolved_texinfos.get(i));
            let material = resolved.map_or_else(
                || fallback_material_name(texinfo_index),
                |r| r.material.clone(),
            );
            // Production packs only here: lightofs>=0, resolved texinfo.
            let rect_opt = if face.lightofs() >= 0 && resolved.is_some() {
                lightmap::pack_face(&mut sim, face, lighting)
            } else {
                None
            };
            let page_key = rect_opt.map(|r| r.page);
            let chunk = scene
                .chunks
                .iter()
                .find(|c| {
                    c.material.as_deref() == Some(material.as_str()) && c.lightmap_page == page_key
                })
                .unwrap_or_else(|| {
                    panic!("face {face_index}: no chunk for ({material}, {page_key:?})")
                });
            let cursor = cursors.entry((material.clone(), page_key)).or_insert(0);
            assert_eq!(
                &chunk.positions[*cursor..*cursor + polygon.len()],
                polygon.as_slice(),
                "face {face_index} ({material}): chunk positions mismatch"
            );
            let scene_lm: &[[f32; 2]] = if page_key.is_some() {
                &chunk.lm_uv[*cursor..*cursor + polygon.len()]
            } else {
                &[]
            };
            *cursor += polygon.len();

            let Some(rect) = rect_opt else { continue };
            let r = resolved.expect("resolved checked above");
            let page = &scene.lightmap_pages[rect.page as usize];
            let (pw, ph) = (page.width as usize, page.height as usize);
            if rect.x + rect.width == page.width || rect.y + rect.height == page.height {
                page_edge_rects += 1;
            }
            let w = rect.width as usize;
            let h = rect.height as usize;
            let start = face.lightofs() as usize;
            let block = &lighting[start..start + w * h * 4];
            let direct_px = |i: usize, j: usize| -> [u8; 3] {
                let s = (j * w + i) * 4;
                direct_decode([block[s], block[s + 1], block[s + 2], block[s + 3]])
            };
            // (a) Packing integrity: every luxel at its rect texel.
            let mut face_max_luxel = 0u8;
            let mut block_sum = [0f64; 3];
            for j in 0..h {
                for i in 0..w {
                    let d = direct_px(i, j);
                    for c in 0..3 {
                        block_sum[c] += f64::from(d[c]);
                    }
                    let aoff = ((rect.y as usize + j) * pw + rect.x as usize + i) * 4;
                    for (c, &dv) in d.iter().enumerate() {
                        let diff = dv.abs_diff(page.rgba8[aoff + c]);
                        face_max_luxel = face_max_luxel.max(diff);
                    }
                }
            }
            global_max_luxel = global_max_luxel.max(face_max_luxel);
            // (b) Per-vertex sampling via the scene's lm_uv.
            let mins = face.lightmap_mins();
            let mut face_max_nearest = 0u8;
            let mut face_max_bilinear = 0f64;
            let mut clamped_verts = 0usize;
            for (pos, uv) in polygon.iter().zip(scene_lm.iter()) {
                let cont = |vec: [f32; 4], min: i32| {
                    pos[0] * vec[0] + pos[1] * vec[1] + pos[2] * vec[2] + vec[3] - min as f32 + 0.5
                };
                let cx = cont(r.lightmap_s, mins[0]);
                let cy = cont(r.lightmap_t, mins[1]);
                if !(0.0..=w as f32).contains(&cx) || !(0.0..=h as f32).contains(&cy) {
                    clamped_verts += 1;
                }
                let ccx = cx.clamp(0.0, w as f32);
                let ccy = cy.clamp(0.0, h as f32);
                // Nearest direct vs nearest atlas (floor of uv*page).
                let ix = ((ccx.floor() as i32).clamp(0, w as i32 - 1)) as usize;
                let iy = ((ccy.floor() as i32).clamp(0, h as i32 - 1)) as usize;
                let d = direct_px(ix, iy);
                let ax = ((uv[0] * pw as f32) as i32).clamp(0, pw as i32 - 1) as usize;
                let ay = ((uv[1] * ph as f32) as i32).clamp(0, ph as i32 - 1) as usize;
                let aoff = (ay * pw + ax) * 4;
                for (c, &dv) in d.iter().enumerate() {
                    face_max_nearest = face_max_nearest.max(dv.abs_diff(page.rgba8[aoff + c]));
                }
                // Bilinear over the block vs bilinear over the atlas,
                // only where the footprint stays inside the rect.
                let bx = ccx - 0.5;
                let by = ccy - 0.5;
                let axf = uv[0] * pw as f32 - 0.5;
                let ayf = uv[1] * ph as f32 - 0.5;
                let in_rect = bx >= 0.0
                    && by >= 0.0
                    && (bx.floor() as i32 + 1) < w as i32
                    && (by.floor() as i32 + 1) < h as i32
                    && (axf.floor() as i32) >= rect.x as i32
                    && (ayf.floor() as i32) >= rect.y as i32
                    && (axf.floor() as i32 + 1) < (rect.x + rect.width) as i32
                    && (ayf.floor() as i32 + 1) < (rect.y + rect.height) as i32;
                if in_rect {
                    let direct_b = bilinear(
                        &|x, y| {
                            let v = direct_px(
                                x.clamp(0, w as i32 - 1) as usize,
                                y.clamp(0, h as i32 - 1) as usize,
                            );
                            [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])]
                        },
                        bx,
                        by,
                    );
                    let atlas_b = bilinear(
                        &|x, y| {
                            let xx = x.clamp(0, pw as i32 - 1) as usize;
                            let yy = y.clamp(0, ph as i32 - 1) as usize;
                            let o = (yy * pw + xx) * 4;
                            [
                                f64::from(page.rgba8[o]),
                                f64::from(page.rgba8[o + 1]),
                                f64::from(page.rgba8[o + 2]),
                            ]
                        },
                        axf,
                        ayf,
                    );
                    for c in 0..3 {
                        face_max_bilinear = face_max_bilinear.max((direct_b[c] - atlas_b[c]).abs());
                    }
                }
            }
            global_max_nearest = global_max_nearest.max(face_max_nearest);
            global_max_bilinear = global_max_bilinear.max(face_max_bilinear);
            let n = (w * h) as f64;
            reports.push(FaceReport {
                face: face_index,
                material: material.clone(),
                rect,
                lightofs: face.lightofs(),
                style0: face.styles()[0],
                max_luxel_diff: face_max_luxel,
                max_vertex_nearest_diff: face_max_nearest,
                max_vertex_bilinear_diff: face_max_bilinear,
                clamped_verts,
                direct_block_mean: [block_sum[0] / n, block_sum[1] / n, block_sum[2] / n],
            });
        }
        // Every model-0 vertex accounted for exactly once by the
        // walk, as a strict prefix of its chunk: brush-model faces
        // are appended after all model-0 faces (M5), so a chunk may
        // carry an unwalked brush tail beyond the cursor.
        for chunk in &scene.chunks {
            let key = (
                chunk.material.clone().expect("material"),
                chunk.lightmap_page,
            );
            let walked = cursors.get(&key).copied().unwrap_or(0);
            assert!(
                walked <= chunk.positions.len(),
                "chunk {key:?} walked {walked} > {} positions",
                chunk.positions.len()
            );
        }

        reports.sort_by_key(|r| {
            std::cmp::Reverse((r.max_vertex_nearest_diff, r.max_vertex_bilinear_diff as i64))
        });
        eprintln!(
            "direct-vs-atlas: lit_faces={} max_luxel_diff={} max_vertex_nearest_diff={} \
             max_vertex_bilinear_diff(interior)={:.2}",
            reports.len(),
            global_max_luxel,
            global_max_nearest,
            global_max_bilinear
        );
        for r in reports.iter().take(10) {
            eprintln!(
                "  worst face {} mat={} page={} rect=({},{},{}x{}) lightofs={} style0={} \
                 luxel_diff={} nearest_diff={} bilinear_diff={:.2} clamped_verts={} \
                 direct_mean={:.1}/{:.1}/{:.1}",
                r.face,
                r.material,
                r.rect.page,
                r.rect.x,
                r.rect.y,
                r.rect.width,
                r.rect.height,
                r.lightofs,
                r.style0,
                r.max_luxel_diff,
                r.max_vertex_nearest_diff,
                r.max_vertex_bilinear_diff,
                r.clamped_verts,
                r.direct_block_mean[0],
                r.direct_block_mean[1],
                r.direct_block_mean[2]
            );
        }
        let mut gate_faces = 0usize;
        for r in reports
            .iter()
            .filter(|r| r.material == "metal/metalgate001a")
        {
            gate_faces += 1;
            eprintln!(
                "  gate face {} page={} rect=({},{},{}x{}) lightofs={} style0={} \
                 direct_mean={:.2}/{:.2}/{:.2} (bytes) luxel_diff={} nearest_diff={} \
                 bilinear_diff={:.2} clamped_verts={}",
                r.face,
                r.rect.page,
                r.rect.x,
                r.rect.y,
                r.rect.width,
                r.rect.height,
                r.lightofs,
                r.style0,
                r.direct_block_mean[0],
                r.direct_block_mean[1],
                r.direct_block_mean[2],
                r.max_luxel_diff,
                r.max_vertex_nearest_diff,
                r.max_vertex_bilinear_diff,
                r.clamped_verts
            );
            assert!(
                r.max_luxel_diff <= 1 && r.max_vertex_bilinear_diff <= 1.0,
                "gate face {} direct-vs-atlas mismatch",
                r.face
            );
        }
        assert!(gate_faces > 0, "gate faces found");
        assert!(
            global_max_luxel <= 1,
            "packing integrity: max luxel diff {global_max_luxel}"
        );
        assert!(
            global_max_bilinear <= 1.0,
            "interior bilinear direct-vs-atlas max diff {global_max_bilinear}"
        );
        eprintln!(
            "direct-vs-atlas summary: stats pages={} luxels={} lm_missing={} gate_faces={} \
             page_edge_rects={}",
            stats.lightmap_pages, stats.luxels, stats.lm_missing, gate_faces, page_edge_rects
        );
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
            "d1_trainstation_01: faces={} skipped={} triangles={} chunks={} materials={} \
             lm_pages={} luxels={} lm_missing={} build={}ms",
            stats.faces,
            stats.skipped,
            stats.triangles,
            scene.chunks.len(),
            stats.materials,
            stats.lightmap_pages,
            stats.luxels,
            stats.lm_missing,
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
        // Distinct materials; chunks split further by lightmap page.
        let distinct: std::collections::BTreeSet<&str> = scene
            .chunks
            .iter()
            .map(|c| c.material.as_deref().expect("material set"))
            .collect();
        assert_eq!(stats.materials, distinct.len());
        assert!(
            scene.chunks.len() >= stats.materials,
            "chunks {} < materials {}",
            scene.chunks.len(),
            stats.materials
        );
        assert_eq!(stats.uv_missing, 0, "every trainstation face resolves UVs");
        assert!(stats.materials > 100, "materials {}", stats.materials);
        // Lightmaps: pages built, luxels packed, nothing claimed missing.
        assert!(stats.lightmap_pages > 0, "no lightmap pages");
        assert_eq!(stats.lightmap_pages, scene.lightmap_pages.len());
        assert!(stats.luxels > 0, "no luxels packed");
        assert_eq!(stats.lm_missing, 0, "trainstation lit faces all pack");

        let materials: Vec<&str> = scene
            .chunks
            .iter()
            .map(|c| c.material.as_deref().expect("material set"))
            .collect();
        // Chunks are in stable alphabetical material order (a material
        // repeats adjacently across its lightmap pages).
        assert!(
            materials.windows(2).all(|w| w[0] <= w[1]),
            "material order not non-decreasing"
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
            // Lightmap invariant: lit chunks carry parallel lm_uv in
            // [0,1] on a valid page; unlit chunks carry none.
            match chunk.lightmap_page {
                Some(page_index) => {
                    assert!(
                        (page_index as usize) < scene.lightmap_pages.len(),
                        "chunk {:?} page {page_index} out of range",
                        chunk.material
                    );
                    assert_eq!(
                        chunk.lm_uv.len(),
                        chunk.positions.len(),
                        "material {:?}",
                        chunk.material
                    );
                    for uv in &chunk.lm_uv {
                        assert!(
                            uv.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
                            "lm_uv {uv:?} outside [0,1] in {:?}",
                            chunk.material
                        );
                    }
                }
                None => assert!(
                    chunk.lm_uv.is_empty(),
                    "unlit chunk {:?} carries lm_uv",
                    chunk.material
                ),
            }
        }

        // Brightness sanity: sample every lit vertex's nearest texel
        // through lm_uv — interior samples must be neither pure white
        // nor pure black overall (and vary).
        let (page_min, page_mean, page_max) = {
            let mut sum = 0u64;
            let mut n = 0u64;
            let mut lo = 255u8;
            let mut hi = 0u8;
            for page in &scene.lightmap_pages {
                for px in page.rgba8.chunks_exact(4) {
                    for &v in &px[..3] {
                        sum += u64::from(v);
                        n += 1;
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                }
            }
            (lo, sum as f64 / n.max(1) as f64, hi)
        };
        let mut sum = 0u64;
        let mut n = 0u64;
        let mut lo = 255u8;
        let mut hi = 0u8;
        let mut black = 0u64;
        let mut white = 0u64;
        for chunk in &scene.chunks {
            if let Some(page_index) = chunk.lightmap_page {
                let page = &scene.lightmap_pages[page_index as usize];
                for uv in &chunk.lm_uv {
                    let x = ((uv[0] * page.width as f32) as i32).clamp(0, page.width as i32 - 1)
                        as usize;
                    let y = ((uv[1] * page.height as f32) as i32).clamp(0, page.height as i32 - 1)
                        as usize;
                    let base = (y * page.width as usize + x) * 4;
                    for &v in &page.rgba8[base..base + 3] {
                        sum += u64::from(v);
                        n += 1;
                        lo = lo.min(v);
                        hi = hi.max(v);
                        black += u64::from(v == 0);
                        white += u64::from(v == 255);
                    }
                }
            }
        }
        let sampled_mean = sum as f64 / n.max(1) as f64;
        eprintln!(
            "lightmap brightness: pages(global) min={} mean={:.2} max={}; \
             sampled(via lm_uv) n={} min={} mean={:.2} max={} black={:.1}% white={:.1}%",
            page_min,
            page_mean,
            page_max,
            n,
            lo,
            sampled_mean,
            hi,
            black as f64 * 100.0 / n.max(1) as f64,
            white as f64 * 100.0 / n.max(1) as f64
        );
        assert!(n > 0, "no lit vertices sampled");
        assert!(
            (1.0..254.0).contains(&sampled_mean),
            "sampled mean {sampled_mean} looks pure black/white"
        );
        assert!(hi > lo, "sampled lightmap has no variation");
        assert!(
            (black as f64) < 0.9 * n as f64 && (white as f64) < 0.9 * n as f64,
            "sampled lightmap almost all black or white"
        );
    }

    /// M5 brush entities on the reference map: brush models add
    /// triangles on top of an unchanged model-0 prefix. Regression
    /// baseline (pre-M5 production run): model 0 = 6976 faces /
    /// 19541 triangles. Prints the 10 largest brush entities by
    /// triangle count with classnames (report fodder).
    #[test]
    fn hl2_trainstation_brush_entities() {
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
        let (scene, stats) = build_scene_with_stats(&bytes).expect("trainstation builds");
        let bsp = BspFile::parse(&bytes).expect("parse");
        let models = bsp.models().expect("models");
        let faces = bsp.faces().expect("faces");
        let entities = bsp.entities().expect("entities");

        // Independent model-0 fan count straight from the lumps.
        let model0 = models[0];
        let m0_first = model0.firstface as usize;
        let m0_count = model0.numfaces as usize;
        let m0_tris: usize = faces[m0_first..m0_first + m0_count]
            .iter()
            .filter(|f| f.numedges >= 3)
            .map(|f| (f.numedges - 2) as usize)
            .sum();
        assert_eq!(m0_tris, 19_541, "model-0 fan count drifted");
        assert_eq!(
            stats.faces - stats.brush_faces,
            m0_count,
            "model-0 faces considered changed"
        );
        assert_eq!(
            stats.faces - stats.brush_faces,
            6_976,
            "model-0 regression: faces"
        );
        assert_eq!(
            stats.triangles - stats.brush_triangles,
            19_541,
            "model-0 regression: triangles"
        );
        assert!(stats.brush_models > 0, "no brush models processed");
        assert!(stats.brush_triangles > 0, "no brush triangles emitted");
        assert_eq!(scene.triangle_count(), stats.triangles);
        assert_eq!(stats.uv_missing, 0, "every face (incl. brush) resolves UVs");
        assert_eq!(stats.lm_missing, 0, "every claimed face packs, incl. brush");
        for chunk in &scene.chunks {
            assert_eq!(chunk.uv.len(), chunk.positions.len());
            for pos in &chunk.positions {
                assert!(
                    pos.iter().all(|c| c.is_finite()),
                    "non-finite position {pos:?} in {:?}",
                    chunk.material
                );
            }
        }

        // Per-entity brush triangle table (fan count per model),
        // independent of the production counters above.
        let mut rows: Vec<(usize, usize, String)> = Vec::new();
        for entity in &entities {
            let Some(model_str) = entity.get_str("model") else {
                continue;
            };
            let Some(index) = parse_brush_model_index(model_str) else {
                continue;
            };
            if index == 0 || index >= models.len() {
                continue;
            }
            let classname = entity.classname().unwrap_or("").to_ascii_lowercase();
            let invisible = classname.starts_with("prop_")
                || classname.starts_with("trigger_")
                || matches!(
                    classname.as_str(),
                    "func_areaportal" | "func_areaportalwindow" | "func_occluder" | "func_lod"
                );
            if invisible {
                continue;
            }
            let model = &models[index];
            let first = model.firstface as usize;
            let count = model.numfaces as usize;
            let tris: usize = faces[first..first + count]
                .iter()
                .filter(|f| f.numedges >= 3)
                .map(|f| (f.numedges - 2) as usize)
                .sum();
            rows.push((tris, index, classname));
        }
        let mapped_tris: usize = rows.iter().map(|r| r.0).sum();
        rows.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        eprintln!(
            "brush entities: models_total={} brush_models={} brush_skipped={} \
             brush_faces={} brush_triangles={} mapped_entities={} mapped_tris={} \
             world_tris={} total_tris={}",
            models.len(),
            stats.brush_models,
            stats.brush_skipped,
            stats.brush_faces,
            stats.brush_triangles,
            rows.len(),
            mapped_tris,
            stats.triangles - stats.brush_triangles,
            stats.triangles
        );
        for (rank, (tris, index, classname)) in rows.iter().take(10).enumerate() {
            eprintln!(
                "  brush top{:>2}: model *{index:<3} {:>5} tris  {classname}",
                rank + 1,
                tris
            );
        }
        // Trigger volumes, areaportals, occluders and func_lod are never drawn,
        // so they must be counted as skips; everything else that is mapped must
        // be processed.
        assert!(
            stats.brush_skipped > 0,
            "trigger/lod/portal models must be skipped, got {}",
            stats.brush_skipped
        );
        assert_eq!(stats.brush_models, rows.len(), "processed == mapped models");
        assert_eq!(
            stats.brush_triangles, mapped_tris,
            "production brush triangles vs independent fan count"
        );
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
                "{name}: faces={} skipped={} triangles={} chunks={} lm_pages={} luxels={} \
                 lm_missing={} build={}ms",
                stats.faces,
                stats.skipped,
                stats.triangles,
                scene.chunks.len(),
                stats.lightmap_pages,
                stats.luxels,
                stats.lm_missing,
                elapsed.as_millis()
            );
            assert!(stats.faces > 0, "{name}: no faces");
            assert!(stats.triangles > 0, "{name}: no triangles");
            assert_eq!(scene.triangle_count(), stats.triangles, "{name}");
            assert!(
                stats.materials <= scene.chunks.len(),
                "{name}: materials {} > chunks {}",
                stats.materials,
                scene.chunks.len()
            );
            assert!(stats.lightmap_pages > 0, "{name}: no lightmap pages");
            assert_eq!(stats.lightmap_pages, scene.lightmap_pages.len(), "{name}");
            assert!(stats.luxels > 0, "{name}: no luxels packed");
            for chunk in &scene.chunks {
                assert_eq!(chunk.uv.len(), chunk.positions.len(), "{name}");
                assert!(
                    chunk.material.as_deref().is_some_and(|m| !m.is_empty()),
                    "{name}: material set"
                );
                match chunk.lightmap_page {
                    Some(page_index) => {
                        assert!(
                            (page_index as usize) < scene.lightmap_pages.len(),
                            "{name}: page out of range"
                        );
                        assert_eq!(chunk.lm_uv.len(), chunk.positions.len(), "{name}");
                        for uv in &chunk.lm_uv {
                            assert!(
                                uv.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)),
                                "{name}: lm_uv {uv:?}"
                            );
                        }
                    }
                    None => assert!(chunk.lm_uv.is_empty(), "{name}: unlit lm_uv"),
                }
            }
        }
    }
}
