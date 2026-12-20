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
//! M3/P1 scope notes: face lightmaps are packed into atlas pages
//! (see `lightmap` module) and chunks are grouped by
//! `(material, lightmap_page)` — a chunk carries one page index, so
//! unlit faces form their own `None`-page chunks and lit faces split
//! by page. `lm_uv` is parallel to `positions` exactly when the
//! chunk has a page, empty otherwise. Lighting prefers the HDR lump
//! (53, noclip `BSPFile.ts:1123`) with LDR (8) fallback; **every**
//! light style block is accumulated × its style intensity and
//! RGBM-packed (range 0..6). BUMPLIGHT faces' extra directional
//! slices are stepped over correctly; bumped-lightmap shading itself
//! (P10) is not implemented yet.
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
//! M6 scope notes — displacements (`docs/WORLD.md` §3.3,
//! `docs/FORMATS.md` §4): a face with `dispinfo >= 0` is *not*
//! emitted as its flat base polygon; it is replaced by the
//! tessellated `2^power + 1` grid (power 2/3/4 → 5/9/17 verts per
//! side), bilinearly interpolated from the face's four corners
//! rotated so the corner nearest `dispinfo.start_position` is grid
//! (0,0), then displaced by `CDispVert.vector * dist` per grid
//! vertex. Texture UVs use the same texinfo formula as flat faces
//! but evaluated at the *pre-displacement* base point (noclip's
//! walk; displaced points share the same in-plane axes for planar
//! faces, and a normal-direction offset must not slide UVs).
//! Lightmap UVs reuse the face's packed rect with per-grid-vertex
//! fractions (`tx * stored_size + 0.5` — see
//! `lightmap::disp_face_lm_uvs`), *not* texinfo projection of the
//! displaced positions and *not* lump-34 sample positions; lump-32
//! lightmap alphas never affect placement (they are empty in
//! shipped HL2 anyway).
//! Terrain blend: each grid vertex's `CDispVert.alpha` (Hammer
//! Paint Alpha, 0..255 float scale — verified on shipped coast/
//! trainstation bytes) becomes a `[0, 1]` weight in
//! `MeshChunk.blend` (0 = base texture, 1 = second texture;
//! `texture2` stays `None` here — the asset layer resolves it
//! from the material). This is HL2 v20's only blend source:
//! lump 50 is water overlays, lump 63 (`LUMP_DISP_MULTIBLEND`,
//! v21+) and any `ddispinfo` multiblend-offset field do not exist
//! in the 176-byte HL2 record (see `asset-bsp`). Displacement
//! faces therefore emit into blend chunks split from flat-face
//! chunks by the chunk key's `has_blend` component; flat chunks
//! keep `blend` empty and blend chunks keep it parallel to
//! `positions`.
//! Triangle diagonal: lump 48 (`CDispTri`) stores tags only, no
//! indices/diagonal, so when it is present it is used to skip
//! REMOVE-tagged triangles in tri-walk order, and the diagonal is
//! regenerated per SDK `GenerateCollisionSurface` (alternating
//! TL-to-BR / BL-to-TR by grid vertex index parity). Invalid power
//! (outside 2..=4), out-of-range dispinfo/vert/tri indexes, a
//! non-quad displacement face, or non-finite displaced positions
//! abort with [`WorldError::Geometry`].
//!
//! M6 scope notes — detail sprites (`docs/FORMATS.md` §6A.3): each
//! `prpd` sprite record becomes one upright descriptor quad in its own
//! chunk (material = worldspawn `detailmaterial`, default
//! `detail/detailsprites`; `alpha_test = Some(0.5)`;
//! `lightmap_page = None`; UVs = the sprite-dict atlas rect). The
//! stored quad is a static yaw-free descriptor: width along world +X,
//! height along world +Z from the record origin (the sprite's planted
//! base), scaled by the record `scale`, vertices in canonical
//! `BL, BR, TR, TL` order (the 0.5u normal lift and lightmap tint are
//! applied to the descriptor). Chunks are tagged
//! [`SurfaceKind::Sprite`] (M7b): the renderer's billboard pass
//! (`engine-render/src/billboards.rs`) reinterprets each four-vertex
//! descriptor as a per-frame `SCREEN_ALIGNED_VERTICAL` billboard —
//! planted base anchor fixed, width along the horizontal camera right
//! vector, world +Z up — so geometry stays static/cached while sprites
//! rotate with the camera and never go edge-on. The descriptor quad
//! doubles as the static culling AABB and tint-sampling source. Each
//! sprite is tinted by the nearest luxel of its paired face's packed
//! lightmap at the record origin (fallback mid-grey, never forced
//! white), with chunks split into 8-levels-per-channel tint buckets
//! carrying the bucket-centre colour in `MeshChunk.tint` (`color` stays
//! the debug colour, `vertex_light` stays empty).
//! Records with non-finite origin/scale, a bad sprite index, or an
//! atlas rect outside `[0, 1]` (`SpriteDef::atlas_rect_inside`) are
//! skipped and counted; model-type records (`type == 0`) are
//! skipped and counted in `detail_model_skipped` (MDL loading is
//! outside this crate's geometry builder), as are shape types 2/3.
//! Atlas-rect audit (DEFECT 1): the base HL2
//! `materials/detail/detailsprites.vtf` is 512x512 and every coast dict
//! rect samples a grass/weed/shrub tuft inside it; 7 of coast's 8
//! distinct rects are grass tufts/shrubs and the 8th (tile 288,288,
//! 589 placements) is the pale seed-head grass tuft
//! `coastline_redgrass01` Model7 genuinely compiles in. The earlier
//! "all sunflowers instead of grass" symptom was an asset-mount bug, not
//! a UV remap: Lost Coast ships a different 1024x1024 detailsprites
//! atlas (sunflowers/reeds) and `engine-assets` mounted `lostcoast/`
//! above `hl2/` for every map, so coast's normalized dict UVs sampled
//! the wrong atlas. Mounts are now game-aware (`engine-assets`
//! `AssetDb::open` = base `hl2` + `platform`; `open_for_map` adds a
//! campaign only for maps under it), and the `engine-assets` gated test
//! `hl2_detail_sprite_atlas_is_base_game_grass_not_lost_coast_sunflowers`
//! pins the resolved 512 atlas/coast rect coverage. Regression tests in
//! `asset-bsp` and below pin the coast rect set and bounds.
//!
//! M7 scope notes — sky/fog/water/overlays (`docs/WORLD.md` §7–§10):
//! - **2D sky**: `RenderScene.sky` carries the worldspawn `skyname`
//!   (with any `_hdr` suffix stripped) as `material_base`, a
//!   `sky_camera` origin/scale when present, and `faces = [None; 6]`
//!   for the asset layer to resolve; a missing `skyname` with no
//!   `sky_camera` leaves `sky = None`. **3D sky geometry** (P21):
//!   the `sky_camera` entity's origin is queried through the BSP node
//!   tree to find its leaf and `dleaf.area` (Source's areaportal
//!   area partition, the exact selector the SDK commits to
//!   `m_skybox3d.area` in `SkyCamera.cpp` and renders through area
//!   bits in `CSkyboxView::DrawInternal`). Every model-0 face
//!   referenced by a leaf in that area (via `LEAFFACES`) is emitted
//!   into `SkyDesc.chunks` instead of the main scene, with positions
//!   translated by `-sky_camera.origin` (skybox space); UVs and
//!   lightmap UVs are computed from the original BSP polygon before
//!   the translation, and sky faces share the scene lightmap atlas
//!   and material contract. This replaces the cheap leaf signals
//!   (`LEAF_FLAGS_SKY` marks most outdoor leaves whose PVS contains
//!   sky; the sky_camera leaf's own PVS covers one leaf). Maps whose
//!   `sky_camera` falls in area 0 (no areaportal partition) extract
//!   no 3D sky rather than misclassifying the playable world. Skybox-shell faces
//!   (`SURF_SKY`/`tools/toolsskybox`) and tool-material faces
//!   (`TOOLS/*` editor materials, see [`is_tool_material`]) are
//!   skipped in the face loop (model 0 and brush models alike)
//!   and counted in `skipped` / `tool_faces_skipped` — drawing
//!   them tiles editor-only textures across the world (the
//!   orange `TOOLS/TOOLSTRIGGER` plane bug).
//! - **Fog**: the selected `env_fog_controller` populates
//!   `RenderScene.fog`: the first controller, overridden by a master
//!   (`spawnflags` bit 0), matching noclip's player fog selection;
//!   `fogenable` must be authored non-zero (missing = disabled, as
//!   noclip `!!Number`), `fogmaxdensity` defaults to 1.0, colour is
//!   `fogcolor` normalised to 0..1. `color_correction` presence is
//!   noted only (logged, not applied).
//! - **Sun / tonemap / light environment (M7b)**: the first present
//!   `env_sun` populates `RenderScene.sun` per the SDK `CSun`
//!   semantics (see [`env_sun`]): with `use_angles`, the direction
//!   toward the sun is the negation of `SetupLightNormalFromProps`
//!   over the separate `pitch`/`angle` keys (falling back to the
//!   `angles` yaw/pitch), `color` is `rendercolor` normalised to
//!   0..1 times `hdrcolorscale`, and `size` defaults to 16; with
//!   `use_angles = 0` the direction points from the `target` entity
//!   to the sun entity. The first present `env_tonemap_controller`
//!   populates `RenderScene.tonemap` (see [`env_tonemap`]: the
//!   `exposure` / `percent_target` / `min_log_lum` / `max_log_lum` /
//!   `rate` / `bloom_scale` keys over sane defaults; percent values above 1 are the
//!   authored-percent form and scale by 1/100). `light_environment`
//!   `_light`/`_ambient` colours are read for logging only (see
//!   [`light_environment_summary`]) — baked lightmaps already carry
//!   that light, so nothing is duplicated into them. Detail-sprite
//!   chunks are tagged [`SurfaceKind::Sprite`] (instead of opaque)
//!   so the renderer can camera-face them; the chunk key already
//!   carried the surface kind, so sprite chunks never merge with
//!   opaque ones. Water material-driven fog is not read (no VMT
//!   access here); water faces/chunks keep their geometry and are
//!   counted in [`WorldStats::water_faces`] /
//!   [`WorldStats::water_triangles`] only. World-light records
//!   (`dworldlight_t`, via `asset_bsp::BspFile::world_lights`) for
//!   prop lighting are parsed in `asset-bsp` now and counted in
//!   [`WorldStats::world_lights`]; consuming them waits for a
//!   `RenderScene` field (engine-core is frozen for this milestone).
//! - **Water**: faces tag as [`SurfaceKind::Water`] when any of: the
//!   brush entity is `func_water_analog`; texinfo flags carry
//!   `SURF_WATER` (0x20 per the M7 brief; the SDK names 0x20
//!   `SURF_NOPORTAL` and shipped HL2 sets it on no faces — verified
//!   0 in `d1_canals_01`/`d1_trainstation_01`) or `SURF_WARP` (0x08,
//!   which VBSP sets exactly on `%compileWater` materials, SDK
//!   `textures.cpp`); or the resolved material name contains
//!   `water`. The material *shader* family (`Water`/`Refract` VMTs)
//!   is not visible at this layer (no VMT access in the world
//!   builder), so name/flag/classname heuristics are the detection;
//!   the chunk key includes the surface kind so water and opaque
//!   faces sharing a material never merge. Underwater detection is
//!   out of scope.
//! - **Overlays** (lump 45): each referenced face polygon is
//!   projected into overlay basis space (`dot(v-origin, basisU/V)`,
//!   basis decoded from the packed `uv_points` per the SDK/noclip
//!   encoding), Sutherland–Hodgman clipped to the overlay rect
//!   (opposite corners `uv_points[0]`/`[2]`), and emitted as its own
//!   translucent chunk (material from the overlay's texinfo, falling
//!   back to each face's material; overlay UVs from `flU`/`flV`;
//!   no lightmap). Displacement faces use their flat walk polygon
//!   (may sink under the grid on bumpy ground — `docs/WORLD.md` §7.2
//!   v1 policy). Bad face indexes, zero counts and degenerate
//!   basis/rect/UV data skip the face/overlay, never abort the map.
//!
//! A face whose
//! texinfo/texdata/name chain does not resolve (out-of-range index,
//! empty lumps, bad name) still emits geometry under a synthetic
//! fallback material name `texinfo/<index>` with zero UVs counted in
//! `uv_missing`, rather than aborting the whole map for one bad face;
//! shipped HL2 maps resolve every face.

use std::collections::{BTreeMap, HashSet};

use asset_bsp::{
    BspFile, CDispTri, CDispVert, DDispInfo, DFace, DLeaf, DModel, DOVerlay, DetailProps,
    EntityEntry,
};
use engine_core::scene::{
    FogParams, FogVolume, MeshChunk, RenderScene, SkyDesc, SunDesc, SurfaceKind, TonemapDesc,
    UnderwaterVolume,
};
use glam::{Mat4, Vec3};

use crate::WorldError;
use crate::lightmap::{self, LightmapAtlas};
use crate::transform::entity_transform;
use crate::visibility::{ChunkCull, SceneCull, VisibilityWorld};

/// Counts from one [`build_scene_with_stats`] run.
///
/// `faces` is the number of faces considered across model 0 and all
/// emitted brush models (model-0 faces = `faces - brush_faces`);
/// `triangles` is the number of triangles emitted in total across
/// the whole scene (flat faces + displacement grids + detail
/// sprite quads; model-0 face triangles =
/// `triangles - brush_triangles - detail_triangles`);
/// `displacement_faces` / `displacement_triangles` count the
/// displacement faces replaced by grids and the triangles those
/// grids emitted (a subset of `faces` / `triangles`, after
/// REMOVE-tag filtering);
/// `detail_sprites` / `detail_triangles` count emitted `prpd`
/// sprite quads and their triangles (also a subset of
/// `triangles`); `detail_model_skipped` counts `prpd` model-type
/// records skipped for lack of MDL loading in this builder, and
/// `detail_skipped` counts every `prpd` record not emitted
/// (model/shape types, bad sprite index, non-finite or
/// non-positive-scale records, degenerate sprite dims);
/// `materials` is the number of **distinct** material names emitted
/// (chunks may outnumber it: chunks split by lightmap page, see
/// module docs); `uv_missing` is the number of emitted vertices
/// whose UV had at least one component fall back to `0.0` (zero
/// texdata dimension or unresolvable texinfo/texdata);
/// `lightmap_pages` is the number of atlas pages built; `luxels`
/// is the total number of (all-style-accumulated) luxels packed into
/// those pages;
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
///
/// M7 counts: `water_faces` / `water_triangles` count the faces /
/// emitted triangles tagged [`SurfaceKind::Water`] (a subset of
/// `faces` / `triangles`); `overlays` is the number of lump-45
/// overlays that emitted at least one triangle and `overlay_tris`
/// the triangles they emitted (also subsets — `triangles` is the
/// scene total, so model-0 triangles =
/// `triangles - brush_triangles - detail_triangles - overlay_tris`).
/// M7b: `world_lights` counts the parsed `dworldlight_t` records
/// (HDR lump preferred, see `asset_bsp::BspFile::world_lights`);
/// they are not consumed by the static scene yet.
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
    pub displacement_faces: usize,
    pub displacement_triangles: usize,
    pub detail_sprites: usize,
    pub detail_triangles: usize,
    pub detail_model_skipped: usize,
    pub detail_skipped: usize,
    pub water_faces: usize,
    pub water_triangles: usize,
    pub overlays: usize,
    pub overlay_tris: usize,
    /// Faces skipped because their material is an editor tool
    /// material ([`is_tool_material`]); sky-shell skips count in
    /// `skipped` instead. Neither emits triangles.
    pub tool_faces_skipped: usize,
    /// Referenced faces skipped during overlay generation
    /// (tool/sky faces via [`face_never_drawn`], whole overlays
    /// whose own material is never-drawn or whose UV rect is
    /// degenerate/absurd — counted per referenced face). Overlay
    /// faces skipped for clipping/malformed reasons do not count.
    pub overlay_faces_skipped: usize,
    /// Parsed `dworldlight_t` records (M7b; counted only — prop
    /// lighting consumption is later work, see module docs).
    pub world_lights: usize,
    /// Model-0 faces routed to the 3D skybox region (sky_camera leaf
    /// area) rather than the main scene.
    pub sky_faces: usize,
    /// Triangles emitted into `SkyDesc.chunks` (excluded from
    /// `triangles`, which stays the main scene total).
    pub sky_triangles: usize,
    /// Chunks emitted into `SkyDesc.chunks`.
    pub sky_chunks: usize,
}

/// Per-chunk breakable brush-model ownership table parallel to
/// `RenderScene::chunks`: `Some(model)` means the chunk contains only faces
/// of that breakable brush model (`func_breakable`/`func_breakable_surf`,
/// `model "*N"`), `None` means normal world/non-breakable geometry.
pub type BreakableChunkOwners = Vec<Option<u32>>;

type BuildSceneResult = (
    RenderScene,
    WorldStats,
    Option<SceneCull>,
    BreakableChunkOwners,
    lightmap::LightmapStyleAnimator,
);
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

/// Texinfo flag bit the M7 brief names `SURF_WATER` (0x20). Honest
/// caveat (module docs): SDK 2013 `bspflags.h` calls 0x20
/// `SURF_NOPORTAL`, and shipped HL2 water texinfos do not set it
/// (0 faces in the surveyed canals/trainstation maps set 0x20 at
/// all) — the name heuristic and `SURF_WARP` below are what
/// actually identify shipped water. The bit is still honoured as
/// specified so brief-conformant content tags correctly.
const SURF_WATER_BRIEF: i32 = 0x20;
/// `SURF_WARP` (SDK `bspflags.h`): VBSP sets it (with `SURF_NOSHADOWS`
/// / `SURF_NODECALS`) on every `%compileWater` material, which in
/// shipped HL2 is exactly the `Water`-shader surface set
/// (`d1_canals_01`: the same 26 faces carry `0x8` and a `water`
/// material name).
const SURF_WARP: i32 = 0x08;

/// Editor tool materials whose faces are never drawn (Hammer
/// `TOOLS/*` brushes: triggers, clips, portals, occluders, nodraw
/// blockers). Compared case-insensitively against the resolved
/// (already lowercased) material name. `tools/toolsskybox` is
/// handled by the sky-skip beside this list; `tools/toolsblack`
/// is deliberately absent (shipped HL2 uses it for real black
/// geometry, e.g. 180 model-0 faces in trainstation).
const TOOL_MATERIALS_NEVER_DRAWN: [&str; 9] = [
    "tools/toolstrigger",
    "tools/toolsinvisible",
    "tools/toolsnodraw",
    "tools/toolsplayerclip",
    "tools/toolsnpcclip",
    "tools/toolsblockbullets",
    "tools/toolsblocklight",
    "tools/toolsareaportal",
    "tools/toolsoccluder",
];

fn is_tool_material(material: &str) -> bool {
    TOOL_MATERIALS_NEVER_DRAWN
        .iter()
        .any(|tool| material.eq_ignore_ascii_case(tool))
}

/// `SURF_SKY` texinfo flag bit (SDK `bspflags.h`).
const SURF_SKY_FLAG: i32 = 0x4;

/// Sky-shell face: `SURF_SKY` flag or the `tools/toolsskybox`
/// material. Never world geometry (see the main face loop).
fn is_sky_shell(material: &str, flags: i32) -> bool {
    flags & SURF_SKY_FLAG != 0 || material.eq_ignore_ascii_case("tools/toolsskybox")
}

/// The one never-drawn predicate shared by every face consumer
/// (main face loop, overlay generation): editor tool materials
/// and sky shells alike. Consumers keep their own counters; this
/// only decides drawability.
fn face_never_drawn(material: &str, flags: i32) -> bool {
    is_sky_shell(material, flags) || is_tool_material(material)
}

/// Chunk-map key component for the surface kind (the scene's
/// [`SurfaceKind`] has no `Ord`): opaque chunks sort before water
/// chunks of the same `(material, lightmap_page)`, and the two
/// never merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ChunkSurface {
    Opaque,
    Water,
    Sprite,
}

impl From<SurfaceKind> for ChunkSurface {
    fn from(surface: SurfaceKind) -> Self {
        match surface {
            SurfaceKind::Opaque => ChunkSurface::Opaque,
            SurfaceKind::Water => ChunkSurface::Water,
            SurfaceKind::Sprite => ChunkSurface::Sprite,
            SurfaceKind::DecalModulate => ChunkSurface::Opaque,
        }
    }
}

/// Chunk-map key: `(material, lightmap_page, surface, has_blend)` plus,
/// in culling mode, the spatial cell (`1024u` grid, floor-divided) the
/// face's world-space centroid falls in. Non-culling builds use
/// `cell = None`, preserving the historical chunk grouping exactly.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ChunkKey {
    material: String,
    lightmap_page: Option<u32>,
    surface: ChunkSurface,
    has_blend: bool,
    cell: Option<[i32; 3]>,
    /// `Some(model)` only in breakable-chunk builds: isolates all faces of a
    /// `func_breakable`/`func_breakable_surf` brush model so the runtime can
    /// hide that model's chunks when it breaks. Always `None` otherwise.
    breakable_model: Option<usize>,
}

/// World builder spatial cell edge for culling chunks (Hammer units,
/// `docs/WORLD.md` §3.4 / `docs/RENDERER.md`).
pub const CULL_CELL_SIZE: f32 = 1024.0;

/// Spatial cell of one face after the same world transform used to emit
/// its positions (sky-box origin subtraction / brush-model transform).
fn emitted_cull_cell(
    points: &[[f32; 3]],
    transform: Option<Mat4>,
    sky_origin: Option<[f32; 3]>,
) -> [i32; 3] {
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for p in points {
        let world = match (transform, sky_origin) {
            (Some(mat), _) => mat.transform_point3(Vec3::from_array(*p)).to_array(),
            (None, Some(origin)) => [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]],
            (None, None) => *p,
        };
        if world.iter().all(|c| c.is_finite()) {
            for axis in 0..3 {
                sum[axis] += f64::from(world[axis]);
            }
            count += 1;
        }
    }
    if count == 0 {
        return [0, 0, 0];
    }
    let cell = |axis: usize| -> i32 {
        (sum[axis] / count as f64 / f64::from(CULL_CELL_SIZE)).floor() as i32
    };
    [cell(0), cell(1), cell(2)]
}

/// Merge one face's PVS cluster set into a chunk accumulator.
#[derive(Debug, Clone, Default)]
struct FaceCullMeta {
    clusters: Vec<u16>,
    always_visible: bool,
}

impl FaceCullMeta {
    fn merge(&mut self, clusters: Option<&[u16]>) {
        match clusters {
            Some(list) if !list.is_empty() => {
                for &cluster in list {
                    if !self.clusters.contains(&cluster) {
                        self.clusters.push(cluster);
                    }
                }
            }
            _ => self.always_visible = true,
        }
    }

    fn build(self, positions: &[[f32; 3]]) -> ChunkCull {
        let cull = ChunkCull::from_positions(positions);
        if self.always_visible || self.clusters.is_empty() {
            cull.always_visible_pvs()
        } else {
            cull.with_clusters(self.clusters)
        }
    }
}

/// Whether a normalized material name indicates water. The world
/// builder has no VMT access, so the `Water`/`Refract` *shader*
/// family cannot be read here; shipped HL2 water materials are
/// named `water/...` or contain a `water` token
/// (`nature/water_canals_city_beneath`, plus its synthetic cubemap
/// copy `maps/<map>/nature/water_canals_city_<x>_<y>_<z>`), which
/// is the load-bearing heuristic. Substring match on the
/// already-lowercased name; false positives would need a texture
/// with `water` in its name that is not a water surface.
fn material_name_indicates_water(material: &str) -> bool {
    material.contains("water")
}

/// Surface kind for one face (module docs list the signals):
/// `func_water_analog` brush models are water wholesale; otherwise
/// texinfo water flags or a water-indicating material name tag the
/// face. `translucent` stays `false` for water chunks — the
/// surface kind is the routing signal for the renderer's water
/// pass.
fn face_surface_kind(
    resolved: Option<&ResolvedTexInfo>,
    material: &str,
    is_water_brush: bool,
) -> SurfaceKind {
    if is_water_brush {
        return SurfaceKind::Water;
    }
    if let Some(resolved) = resolved {
        if resolved.flags & (SURF_WATER_BRIEF | SURF_WARP) != 0 {
            return SurfaceKind::Water;
        }
    }
    if material_name_indicates_water(material) {
        return SurfaceKind::Water;
    }
    SurfaceKind::Opaque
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
    /// Raw `texinfo_t.flags` (`SURF_*` bits; water detection, see
    /// [`face_surface_kind`]).
    flags: i32,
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
                flags: texinfo.flags,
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
pub(crate) struct BrushPlacement {
    pub(crate) model_index: usize,
    pub(crate) transform: Mat4,
    /// `func_water_analog`: every face of this model is water
    /// regardless of material/flags (M7, module docs).
    pub(crate) is_water: bool,
    /// `func_breakable`/`func_breakable_surf`: faces can be emitted into
    /// dedicated per-model chunks so the runtime can hide them when broken.
    pub(crate) is_breakable: bool,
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
pub(crate) fn brush_placements(
    entities: &[EntityEntry],
    models: &[DModel],
    faces: &[DFace],
    skip_models: &HashSet<usize>,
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
        if skip_models.contains(&model_index) {
            // Dynamic gameplay brush entity: rendered/collided from the
            // live entity transform by the runtime instead of baked here.
            skipped += 1;
            continue;
        }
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
            is_water: classname == "func_water_analog",
            is_breakable: matches!(classname.as_str(), "func_breakable" | "func_breakable_surf"),
        });
        placed.insert(model_index);
    }
    (placements, skipped)
}

/// One tessellated displacement grid (all in model-local space,
/// like flat polygon positions before any brush transform):
/// displaced positions, their pre-displacement base points (for
/// texinfo UVs), grid fractions `(tx, ty)` per vertex (for lightmap
/// UVs), per-vertex terrain-blend weights in `[0, 1]` (Paint Alpha
/// from `CDispVert::blend_weight`, parallel to `positions`), and
/// local triangle indices (grid space, before the chunk base
/// offset; REMOVE-tagged triangles already filtered out).
pub(crate) struct DispGrid {
    pub(crate) positions: Vec<[f32; 3]>,
    pub(crate) base_positions: Vec<[f32; 3]>,
    pub(crate) fractions: Vec<[f32; 2]>,
    pub(crate) blend: Vec<f32>,
    pub(crate) indices: Vec<[u32; 3]>,
}

/// Build the displacement grid replacing one quad face.
///
/// Corners are the face-walk polygon (must be exactly 4), rotated
/// so the corner nearest `info.start_position` is first
/// (`asset_bsp::disp_start_corner`); rows then interpolate
/// `corners[0] -> corners[1]` (left edge) and `corners[3] ->
/// corners[2]` (right edge), columns interpolate between the rows
/// — noclip's walk (`docs/FORMATS.md` §4.2). Grid vertex `(x, y)`
/// uses `disp_verts[disp_vert_start + y * side + x]`, displaced by
/// `vector * dist`.
///
/// Triangles: lump 48 carries tags only, so when `disp_tris` is
/// non-empty it is range-checked (against `info.disp_tri_start` /
/// `tri_count`) and used to drop REMOVE-tagged triangles in
/// tri-walk order; the diagonal itself is regenerated per SDK
/// `CCoreDispInfo::GenerateCollisionSurface`: quad grid-vertex
/// index `ndx = y * side + x` odd → TL-to-BR
/// `(a, a+side, a+1)`, `(a+1, a+side, a+side+1)`; even → BL-to-TR
/// `(a, a+side, a+side+1)`, `(a, a+side+1, a+1)`. Both diagonals
/// keep the flat face's winding orientation.
///
/// Every malformed input (invalid power, out-of-range
/// dispinfo/vert/tri indexes are checked by the caller for the
/// dispinfo index itself, non-quad face, non-finite displacement
/// data or result) is a typed [`WorldError::Geometry`] naming the
/// face — never a panic, never a silently flat face.
pub(crate) fn displacement_grid(
    face_index: usize,
    info: &DDispInfo,
    corners: &[[f32; 3]],
    disp_verts: &[CDispVert],
    disp_tris: &[CDispTri],
) -> Result<DispGrid, WorldError> {
    let err = |msg: String| geometry_error(format!("face {face_index}: {msg}"));
    let Some(subdiv) = info.subdivisions() else {
        return Err(err(format!(
            "displacement power {} invalid (expected 2..=4)",
            info.power
        )));
    };
    let side = subdiv + 1;
    let vert_count = side * side;
    let tri_count = 2 * subdiv * subdiv;
    if corners.len() != 4 {
        return Err(err(format!(
            "displacement face has {} corners, expected 4",
            corners.len()
        )));
    }
    let vert_start = usize::try_from(info.disp_vert_start).map_err(|_| {
        err(format!(
            "disp vert start {} is negative",
            info.disp_vert_start
        ))
    })?;
    let vert_end = vert_start.checked_add(vert_count).ok_or_else(|| {
        err(format!(
            "disp vert range {vert_start}..+{vert_count} overflows"
        ))
    })?;
    if vert_end > disp_verts.len() {
        return Err(err(format!(
            "disp verts {vert_start}..{vert_end} exceed {} disp verts",
            disp_verts.len()
        )));
    }
    // Lump 48 present? Then its per-disp range must fit exactly.
    let tags: Option<&[CDispTri]> = if disp_tris.is_empty() {
        None
    } else {
        let tri_start = usize::try_from(info.disp_tri_start).map_err(|_| {
            err(format!(
                "disp tri start {} is negative",
                info.disp_tri_start
            ))
        })?;
        let tri_end = tri_start.checked_add(tri_count).ok_or_else(|| {
            err(format!(
                "disp tri range {tri_start}..+{tri_count} overflows"
            ))
        })?;
        if tri_end > disp_tris.len() {
            return Err(err(format!(
                "disp tris {tri_start}..{tri_end} exceed {} disp tris",
                disp_tris.len()
            )));
        }
        Some(&disp_tris[tri_start..tri_end])
    };

    let mut corners4 = [corners[0], corners[1], corners[2], corners[3]];
    let start = asset_bsp::disp_start_corner(&corners4, info.start_position);
    if start != 0 {
        corners4.rotate_left(start);
    }

    let mut positions = Vec::with_capacity(vert_count);
    let mut base_positions = Vec::with_capacity(vert_count);
    let mut fractions = Vec::with_capacity(vert_count);
    let mut blend = Vec::with_capacity(vert_count);
    for y in 0..side {
        let ty = y as f32 / subdiv as f32;
        let left = lerp3(corners4[0], corners4[1], ty);
        let right = lerp3(corners4[3], corners4[2], ty);
        for x in 0..side {
            let tx = x as f32 / subdiv as f32;
            let base = lerp3(left, right, tx);
            let dv = &disp_verts[vert_start + y * side + x];
            if !dv.vector.iter().all(|c| c.is_finite()) || !dv.dist.is_finite() {
                return Err(err(format!(
                    "disp vert {} has non-finite vector/dist",
                    vert_start + y * side + x
                )));
            }
            let pos = dv.displaced_position(base);
            if !pos.iter().all(|c| c.is_finite()) {
                return Err(err(format!(
                    "disp vert {} displaced position {pos:?} is non-finite",
                    vert_start + y * side + x
                )));
            }
            positions.push(pos);
            base_positions.push(base);
            fractions.push([tx, ty]);
            // Paint Alpha -> [0,1] blend weight (asset-bsp docs
            // verify the shipped 0..255 float scale; non-finite
            // alphas degrade to 0.0 here rather than aborting —
            // only vector/dist/position finiteness is fatal above).
            blend.push(dv.blend_weight());
        }
    }

    let mut indices = Vec::with_capacity(tri_count);
    for y in 0..subdiv {
        for x in 0..subdiv {
            let a = (y * side + x) as u32;
            let w = side as u32;
            let quad_tris: [[u32; 3]; 2] = if ((y * side + x) % 2) == 1 {
                // TL-to-BR (SDK odd ndx).
                [[a, a + w, a + 1], [a + 1, a + w, a + w + 1]]
            } else {
                // BL-to-TR (SDK even ndx; also noclip's uniform choice).
                [[a, a + w, a + w + 1], [a, a + w + 1, a + 1]]
            };
            let quad_index = y * subdiv + x;
            for (k, tri) in quad_tris.iter().enumerate() {
                if let Some(tags) = tags {
                    if tags[quad_index * 2 + k].is_remove() {
                        continue;
                    }
                }
                indices.push(*tri);
            }
        }
    }
    Ok(DispGrid {
        positions,
        base_positions,
        fractions,
        blend,
        indices,
    })
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Worldspawn `detailmaterial` (normalized like every other
/// material name), defaulting to `detail/detailsprites` when the
/// worldspawn entity or the key is missing/empty. The first
/// worldspawn entity wins (shipped maps have exactly one, first).
fn detail_material_for(entities: &[EntityEntry]) -> String {
    for entity in entities {
        let is_worldspawn = entity
            .classname()
            .is_some_and(|c| c.trim().eq_ignore_ascii_case("worldspawn"));
        if !is_worldspawn {
            continue;
        }
        if let Some(raw) = entity.get_str("detailmaterial") {
            let normalized = normalize_material_name(raw);
            if !normalized.is_empty() {
                return normalized;
            }
        }
        break;
    }
    "detail/detailsprites".to_string()
}

/// Finite `f32` entity key (`None` when missing/unparseable; NaN/inf
/// spellings the parser accepts are rejected so they cannot poison
/// fog/sky values).
fn entity_f32(entity: &EntityEntry, key: &str) -> Option<f32> {
    entity
        .get_str(key)
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

/// `i32` entity key as `f32`-tolerant parse (spawnflags/fogenable are
/// authored as plain integers; `"1.0"` spellings parse too).
fn entity_i32(entity: &EntityEntry, key: &str) -> Option<i32> {
    entity
        .get_str(key)
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v as i32)
}

/// `fogcolor` ("r g b") normalized to 0..1: components authored
/// above 1 are the shipped 0..255 form and scale by 1/255; values
/// already in 0..1 pass through. Missing/malformed/non-finite data
/// falls back to white (noclip's `vmtParseColor` default) with any
/// parseable leading components kept. fogcolor2/fogdir/fogblend
/// (sky blending) are not represented in [`FogParams`].
fn fog_color(entity: &EntityEntry) -> [f32; 3] {
    entity_color(entity, "fogcolor")
}

/// `"r g b"` colour key normalised to 0..1: components authored
/// above 1 are the shipped 0..255 form and scale by 1/255; values
/// already in 0..1 pass through. Missing/malformed/non-finite data
/// falls back to white with any parseable leading components kept.
/// Colours stay in display (gamma-encoded) units here, exactly like
/// [`FogParams::color`]; linearisation is the renderer's job.
fn entity_color(entity: &EntityEntry, key: &str) -> [f32; 3] {
    let mut color = [1.0f32; 3];
    let Some(raw) = entity.get_str(key) else {
        return color;
    };
    let values: Vec<f32> = raw
        .split_whitespace()
        .filter_map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect();
    for (slot, value) in color.iter_mut().zip(values.iter()) {
        *slot = *value;
    }
    let scale = if values.iter().any(|v| *v > 1.0) {
        1.0 / 255.0
    } else {
        1.0
    };
    for component in color.iter_mut() {
        *component = (*component * scale).clamp(0.0, 1.0);
    }
    color
}

/// Selected fog state from `env_fog_controller` entities (M7 + P7),
/// matching noclip's `player.getMasterFogController` /
/// `env_fog_controller.fillFogParams` (`EntitySystem.ts:724,2463`):
/// the first controller wins, overridden by a master controller
/// (`spawnflags` bit 0); a disabled controller is still selected with
/// `enabled = false` (noclip encodes that as maxdensity 0, a fog
/// no-op). `fogenable` is a truthy numeric key: absent/`"0"` means
/// disabled (noclip `!!Number(...)`; all shipped controllers author
/// it). `fogmaxdensity` defaults to 1.0, distances to 0.0, and the
/// colour comes from `fogcolor` (the LDR key noclip reads; authors
/// also emit `fogcolor_hdr`, which noclip ignores). `fogcolor2` /
/// `fogdir` / `fogblend` sky blending is not represented in
/// [`FogParams`] (noclip leaves it TODO too). Load-time selection only:
/// per-area switching (`fog_volume`, `setfogcontroller`) is later work.
fn env_fog_controller_params(entity: &EntityEntry) -> (bool, Option<String>, FogParams) {
    let enabled = entity_f32(entity, "fogenable").is_some_and(|v| v != 0.0);
    let params = FogParams {
        enabled,
        color: fog_color(entity),
        start: entity_f32(entity, "fogstart").unwrap_or(0.0),
        end: entity_f32(entity, "fogend").unwrap_or(0.0),
        max_density: entity_f32(entity, "fogmaxdensity").unwrap_or(1.0),
    };
    let is_master = entity_i32(entity, "spawnflags").is_some_and(|f| f & 0x01 != 0);
    let targetname = entity
        .get_str("targetname")
        .map(|n| n.trim().to_ascii_lowercase())
        .filter(|n| !n.is_empty());
    (is_master, targetname, params)
}

fn env_fog(entities: &[EntityEntry]) -> Option<FogParams> {
    let mut first: Option<FogParams> = None;
    let mut master: Option<FogParams> = None;
    for entity in entities {
        let is_fog = entity
            .classname()
            .is_some_and(|c| c.trim().eq_ignore_ascii_case("env_fog_controller"));
        if !is_fog {
            continue;
        }
        let (is_master, _target, params) = env_fog_controller_params(entity);
        if first.is_none() {
            first = Some(params);
        }
        if is_master && master.is_none() {
            master = Some(params);
        }
    }
    master.or(first)
}

/// `fog_volume` brush entities (P39): world-space AABB of the referenced
/// brush model transformed by the entity's spawn transform, paired with
/// the named `env_fog_controller` parameters (`fogname`; first controller
/// with that targetname wins, `None` = fall back to the map's base fog).
fn fog_volumes_from_entities(entities: &[EntityEntry], models: &[DModel]) -> Vec<FogVolume> {
    let controllers: Vec<(String, FogParams)> = entities
        .iter()
        .filter(|e| entity_is(e, "env_fog_controller"))
        .filter_map(|e| {
            let (_master, target, params) = env_fog_controller_params(e);
            target.map(|name| (name, params))
        })
        .collect();
    let mut volumes = Vec::new();
    for entity in entities {
        if !entity_is(entity, "fog_volume") {
            continue;
        }
        let Some(model_index) = entity
            .get_str("model")
            .and_then(parse_brush_model_index)
            .filter(|&index| index > 0)
        else {
            continue;
        };
        let Some(model) = models.get(model_index) else {
            continue;
        };
        if model
            .mins
            .iter()
            .chain(model.maxs.iter())
            .any(|v| !v.is_finite())
        {
            continue;
        }
        let origin = finite_or_zero(entity.origin().unwrap_or([0.0, 0.0, 0.0]));
        let angles = finite_or_zero(entity.angles().unwrap_or([0.0, 0.0, 0.0]));
        let transform = entity_transform(origin, angles);
        let mut mins = [f32::INFINITY; 3];
        let mut maxs = [f32::NEG_INFINITY; 3];
        for xi in 0..2 {
            for yi in 0..2 {
                for zi in 0..2 {
                    let corner = [
                        if xi == 0 {
                            model.mins[0]
                        } else {
                            model.maxs[0]
                        },
                        if yi == 0 {
                            model.mins[1]
                        } else {
                            model.maxs[1]
                        },
                        if zi == 0 {
                            model.mins[2]
                        } else {
                            model.maxs[2]
                        },
                    ];
                    let p = transform.transform_point3(Vec3::from_array(corner));
                    for axis in 0..3 {
                        mins[axis] = mins[axis].min(p[axis]);
                        maxs[axis] = maxs[axis].max(p[axis]);
                    }
                }
            }
        }
        if mins.iter().chain(maxs.iter()).any(|v| !v.is_finite()) {
            continue;
        }
        let fog = entity
            .get_str("fogname")
            .map(|n| n.trim().to_ascii_lowercase())
            .filter(|n| !n.is_empty())
            .and_then(|name| {
                controllers
                    .iter()
                    .find(|(target, _)| *target == name)
                    .map(|(_, params)| *params)
            });
        volumes.push(FogVolume { mins, maxs, fog });
    }
    volumes
}

/// Leaf-water underwater volumes (P39): leaves referencing valid
/// `dleafwaterdata_t` records become camera-inside AABBs with the surface
/// material name resolved through the leaf surface texinfo.
fn underwater_volumes_from_bsp(
    bsp: &BspFile,
    resolved_texinfos: &[ResolvedTexInfo],
) -> Vec<UnderwaterVolume> {
    let Ok(water_data) = bsp.leaf_water_data() else {
        return Vec::new();
    };
    if water_data.is_empty() {
        return Vec::new();
    }
    let Ok(leaves) = bsp.leaves() else {
        return Vec::new();
    };
    let mut volumes = Vec::new();
    for leaf in &leaves {
        let id = leaf.leaf_water_data_id;
        if id < 0 {
            continue;
        }
        let Some(data) = water_data.get(id as usize) else {
            continue;
        };
        if !data.surface_z.is_finite() || !data.min_z.is_finite() {
            continue;
        }
        let mins = leaf.mins.map(f32::from);
        let maxs = leaf.maxs.map(f32::from);
        if mins.iter().chain(maxs.iter()).any(|v| !v.is_finite()) {
            continue;
        }
        let surface_material = usize::try_from(data.surface_texinfo)
            .ok()
            .and_then(|index| resolved_texinfos.get(index))
            .map(|resolved| resolved.material.clone());
        volumes.push(UnderwaterVolume {
            mins,
            maxs,
            surface_z: data.surface_z,
            min_z: data.min_z,
            surface_material,
            fog: None,
        });
    }
    volumes
}

/// Whether `classname` matches (case-insensitive, trimmed).
fn entity_is(entity: &EntityEntry, classname: &str) -> bool {
    entity
        .classname()
        .is_some_and(|c| c.trim().eq_ignore_ascii_case(classname))
}

/// First `sky_camera` entity's origin and inverse scale, plus the
/// raw entity scale (default 16). `scale` is `1 / entity_scale`, the
/// engine-core `SkyDesc.scale` convention.
#[derive(Debug, Clone, Copy, PartialEq)]
struct SkyCamera {
    origin: [f32; 3],
    scale: f32,
}

fn first_sky_camera(entities: &[EntityEntry]) -> Option<SkyCamera> {
    let entity = entities.iter().find(|e| entity_is(e, "sky_camera"))?;
    let origin = finite_or_zero(entity.origin().unwrap_or([0.0, 0.0, 0.0]));
    let entity_scale = entity_f32(entity, "scale")
        .filter(|s| *s > 0.0)
        .unwrap_or(16.0);
    Some(SkyCamera {
        origin,
        scale: 1.0 / entity_scale,
    })
}

/// The 3D-skybox partition of a map: the `sky_camera` origin (the
/// translation into skybox space) and the areaportal leaf area that owns
/// the skybox geometry/entities. `area > 0`; absent when the map has no
/// `sky_camera` or the camera is in the main area 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyRegion {
    pub origin: [f32; 3],
    pub area: i16,
}

fn model0_headnode(models: &[DModel]) -> i32 {
    models
        .first()
        .map(|model| model.headnode)
        .filter(|&headnode| headnode >= 0)
        .unwrap_or(0)
}

fn leaf_area_at(bsp: &BspFile, models: &[DModel], point: [f32; 3]) -> Option<i16> {
    let leaf_index = leaf_index_at(bsp, model0_headnode(models), point)?;
    let leaves = bsp.leaves().ok()?;
    leaves.get(leaf_index).map(DLeaf::area)
}

fn sky_region_for_camera(
    bsp: &BspFile,
    models: &[DModel],
    camera: &SkyCamera,
) -> Option<SkyRegion> {
    let area = leaf_area_at(bsp, models, camera.origin)?;
    (area > 0).then_some(SkyRegion {
        origin: camera.origin,
        area,
    })
}

/// The map's 3D-skybox region (`sky_camera` origin + leaf area), if the
/// map has a `sky_camera` outside the main area 0. Used by the app layer
/// to route skybox static props/brush entities/detail geometry into the
/// scaled sky prepass instead of the main scene.
pub fn sky_region(bsp: &BspFile) -> Option<SkyRegion> {
    let entities = bsp.entities().ok()?;
    let camera = first_sky_camera(&entities)?;
    let models = bsp.models().ok()?;
    sky_region_for_camera(bsp, models, &camera)
}

/// Whether `point` lies in a leaf belonging to `region`'s areaportal area.
pub fn sky_region_contains(bsp: &BspFile, region: &SkyRegion, point: [f32; 3]) -> bool {
    if point.iter().any(|v| !v.is_finite()) {
        return false;
    }
    let Ok(models) = bsp.models() else {
        return false;
    };
    leaf_area_at(bsp, models, point) == Some(region.area)
}

/// Leaf containing `point` via the BSP node tree (same traversal as
/// noclip `BSPFile.queryPoint`: `dot(plane.normal, p) - plane.dist >= 0`
/// takes `children[0]`). Returns `None` on malformed/cyclic trees.
fn leaf_index_at(bsp: &BspFile, headnode: i32, point: [f32; 3]) -> Option<usize> {
    let nodes = bsp.nodes().ok()?;
    let planes = bsp.planes().ok()?;
    let mut node_index = headnode;
    let mut steps = 0usize;
    while node_index >= 0 {
        steps += 1;
        if steps > nodes.len().saturating_add(1) {
            return None; // cycle defence on malformed trees
        }
        let node = nodes.get(usize::try_from(node_index).ok()?)?;
        let plane = planes.get(usize::try_from(node.planenum).ok()?)?;
        let dot =
            plane.normal[0] * point[0] + plane.normal[1] * point[1] + plane.normal[2] * point[2]
                - plane.dist;
        node_index = if dot >= 0.0 {
            node.children[0]
        } else {
            node.children[1]
        };
    }
    let leaf_index = node_index.checked_neg()? - 1;
    usize::try_from(leaf_index).ok()
}

/// Skybox face set: model-0 faces referenced by leaves whose
/// `dleaf.area` equals the `sky_camera`'s leaf area. Empty when the
/// camera leaf is invalid, solid (area < 0), or in main area 0.
fn sky_face_indices(bsp: &BspFile, models: &[DModel], camera_origin: [f32; 3]) -> HashSet<usize> {
    let mut faces = HashSet::new();
    let Some(headnode) = models
        .first()
        .map(|m| m.headnode)
        .filter(|&h| h >= 0)
        .or(Some(0))
    else {
        return faces;
    };
    let Some(leaf_index) = leaf_index_at(bsp, headnode, camera_origin) else {
        return faces;
    };
    let Ok(leaves) = bsp.leaves() else {
        return faces;
    };
    let Some(leaf) = leaves.get(leaf_index) else {
        return faces;
    };
    let area = leaf.area();
    if area <= 0 {
        return faces;
    }
    let Ok(leaf_faces) = bsp.leaf_faces() else {
        return faces;
    };
    for leaf in &leaves {
        if leaf.area() != area {
            continue;
        }
        let first = usize::from(leaf.first_leafface);
        let count = usize::from(leaf.num_leaffaces);
        let Some(end) = first.checked_add(count) else {
            continue;
        };
        let Some(slice) = leaf_faces.get(first..end) else {
            continue;
        };
        for &face in slice {
            faces.insert(usize::from(face));
        }
    }
    faces
}

/// 2D/3D sky descriptor from worldspawn `skyname` plus the first
/// `sky_camera` (M7 task 1, 3D geometry P21): `material_base` is the
/// skyname with any `_hdr` suffix stripped (`sky_day01_01_hdr` ->
/// `sky_day01_01`; face textures
/// `skybox/<base>{rt,lf,bk,ft,up,dn}` are the asset layer's to
/// resolve, hence `faces = [None; 6]`). `scale` is
/// `1 / sky_camera.scale` (shipped value 16, so 1/16; a missing or
/// bad key also defaults to 1/16) and `camera` its origin (world
/// origin when no `sky_camera`). Returns `None` only when neither
/// a usable `skyname` nor a `sky_camera` exists. `chunks` carries
/// the skybox-space geometry extracted from the sky_camera leaf area
/// (positions offset by `-camera`).
fn sky_desc(entities: &[EntityEntry], chunks: Vec<MeshChunk>) -> Option<SkyDesc> {
    let mut material_base: Option<String> = None;
    for entity in entities {
        if !entity_is(entity, "worldspawn") {
            continue;
        }
        if let Some(raw) = entity.get_str("skyname") {
            let trimmed = raw.trim();
            let base = trimmed.strip_suffix("_hdr").unwrap_or(trimmed);
            if !base.is_empty() {
                material_base = Some(base.to_string());
            }
        }
        break;
    }
    let sky_camera = first_sky_camera(entities);
    if material_base.is_none() && sky_camera.is_none() {
        return None;
    }
    let (camera, scale) = sky_camera.map_or(([0.0; 3], 1.0 / 16.0), |c| (c.origin, c.scale));
    Some(SkyDesc {
        material_base: material_base.unwrap_or_default(),
        faces: [None; 6],
        scale,
        camera,
        chunks,
    })
}

/// Presence-only `color_correction` note (M7 task 2, kept in M7b):
/// a correction LUT is renderer work and `RenderScene` has no field
/// for it, so presence is detected and logged here. Returns the
/// `color_correction` count. (`env_tonemap_controller` is no longer
/// presence-only — see [`env_tonemap`].)
fn note_color_correction(entities: &[EntityEntry]) -> usize {
    let correction = entities
        .iter()
        .filter(|e| entity_is(e, "color_correction"))
        .count();
    if correction > 0 {
        eprintln!(
            "engine-world: color_correction x{correction} present; presence \
             only in world half (correction LUT application is renderer work)"
        );
    }
    correction
}

/// Direction toward the sun for a `use_angles` `env_sun`, following
/// the SDK server `CSun::Activate` (`game/server/sun.cpp` +
/// `SetupLightNormalFromProps` in `public/map_utils.cpp`): the
/// light's travel direction is
/// `(cos yaw_eff * cos pitch_eff, sin yaw_eff * cos pitch_eff,
/// sin pitch_eff)` where `pitch_eff`/`yaw_eff` come from the
/// separate `pitch`/`angle` keys when non-zero and fall back to the
/// `angles` pitch/yaw otherwise (roll is ignored, as in the SDK);
/// the sun direction is its negation. Shipped HL2 maps rely on the
/// separate keys: `d2_coast_01` authors `angles "0 235 0"` with
/// `pitch "-25"`, so the sun sits 25 degrees up — reading only
/// `angles` would put it on the horizon. For a level sun
/// (`pitch_eff == 0`) this is exactly `-forward` from `angles` in
/// the `crate::transform` convention (yaw 0 -> `(-1, 0, 0)`, yaw 90
/// -> `(0, -1, 0)`); the `angle` key's `ANGLE_UP`/`ANGLE_DOWN`
/// sentinels (-1/-2) collapse the horizontal part to zero as in the
/// SDK. A degenerate result (zero-length light direction, only
/// reachable via the sentinels with `pitch_eff == 0`) falls back to
/// straight up.
fn sun_direction_from_angles(entity: &EntityEntry) -> [f32; 3] {
    let angles = finite_or_zero(entity.angles().unwrap_or([0.0, 0.0, 0.0]));
    let yaw_key = entity_f32(entity, "angle");
    let pitch_key = entity_f32(entity, "pitch");
    let pitch_eff = pitch_key.filter(|p| *p != 0.0).unwrap_or(angles[0]);
    let light_dir = if matches!(yaw_key, Some(-1.0) | Some(-2.0)) {
        Vec3::new(0.0, 0.0, pitch_eff.to_radians().sin())
    } else {
        let yaw_eff = yaw_key.filter(|y| *y != 0.0).unwrap_or(angles[1]);
        let (sy, cy) = yaw_eff.to_radians().sin_cos();
        let (sp, cp) = pitch_eff.to_radians().sin_cos();
        Vec3::new(cy * cp, sy * cp, sp)
    };
    let toward_sun = -light_dir;
    if toward_sun.length() > 1e-6 {
        toward_sun.normalize().to_array()
    } else {
        [0.0, 0.0, 1.0]
    }
}

/// Direction toward the sun for a `use_angles = 0` `env_sun` (SDK
/// `CSun::Activate` else-branch): from the entity named by the
/// `target` key toward the sun entity's origin. When no such
/// target exists (or it shares the sun's origin) the SDK keeps the
/// constructor default direction `(0, 0, 1)`.
fn sun_direction_from_target(entity: &EntityEntry, entities: &[EntityEntry]) -> [f32; 3] {
    let origin = Vec3::from_array(finite_or_zero(entity.origin().unwrap_or([0.0, 0.0, 0.0])));
    if let Some(target_name) = entity
        .get_str("target")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        if let Some(target) = entities.iter().find(|e| {
            e.targetname()
                .is_some_and(|name| name.trim().eq_ignore_ascii_case(target_name))
        }) {
            let target_origin =
                Vec3::from_array(finite_or_zero(target.origin().unwrap_or([0.0, 0.0, 0.0])));
            let delta = origin - target_origin;
            if delta.length() > 1e-6 {
                return delta.normalize().to_array();
            }
        }
    }
    [0.0, 0.0, 1.0]
}

/// Sun billboard state from the first present `env_sun` (M7b):
/// there is no load-time off key for `env_sun` in the SDK datadesc
/// (`m_bOn` defaults true and only inputs toggle it), so the first
/// `env_sun` entity is the enabled one. `color` is the
/// `rendercolor` key normalised to 0..1 (display units, like fog)
/// multiplied by `hdrcolorscale` (default 1.0 when absent — shipped
/// maps author `.5`); `size` defaults to 16 (SDK constructor
/// default). Direction: see [`sun_direction_from_angles`] /
/// [`sun_direction_from_target`].
fn env_sun(entities: &[EntityEntry]) -> Option<SunDesc> {
    let entity = entities.iter().find(|e| entity_is(e, "env_sun"))?;
    let direction = if entity_i32(entity, "use_angles") == Some(0) {
        sun_direction_from_target(entity, entities)
    } else {
        sun_direction_from_angles(entity)
    };
    let scale = entity_f32(entity, "hdrcolorscale")
        .filter(|s| *s >= 0.0)
        .unwrap_or(1.0);
    let base = entity_color(entity, "rendercolor");
    let color = [base[0] * scale, base[1] * scale, base[2] * scale];
    let size = entity_f32(entity, "size")
        .filter(|s| *s > 0.0)
        .unwrap_or(16.0);
    Some(SunDesc {
        direction,
        color,
        size,
    })
}

/// Tonemap state from the first present `env_tonemap_controller`
/// (M7b). The SDK 2013 controller has no load-time keyfields (state
/// arrives via inputs), and shipped HL2 controllers are bare
/// (`targetname`/`classname` only), so presence is the enable signal
/// and every field falls back to a sane default: `exposure` 1.0,
/// `percent_target` 0.5, `min_log_lum` -8.0, `max_log_lum` -1.0,
/// `rate` 1.0, `bloom_scale` 1.0. Authored keys override: `exposure`,
/// `percent_target`, `min_log_lum`, `max_log_lum`, `rate`, `bloom_scale`
/// (also spelled `bloomscale`). A `percent_target` above 1
/// is the authored whole-percent form (Source's
/// `mat_tonemap_percent_target` default is 60, i.e. 60%) and scales
/// by 1/100 into the stored fraction, mirroring the fog colour
/// heuristic. Application (including any auto-exposure histogram)
/// is renderer work.
fn env_tonemap(entities: &[EntityEntry]) -> Option<TonemapDesc> {
    let entity = entities
        .iter()
        .find(|e| entity_is(e, "env_tonemap_controller"))?;
    let percent_target = match entity_f32(entity, "percent_target") {
        Some(v) if v > 1.0 => v / 100.0,
        Some(v) => v,
        None => 0.5,
    };
    Some(TonemapDesc {
        exposure: entity_f32(entity, "exposure").unwrap_or(1.0),
        percent_target,
        min_log_lum: entity_f32(entity, "min_log_lum").unwrap_or(-8.0),
        max_log_lum: entity_f32(entity, "max_log_lum").unwrap_or(-1.0),
        rate: entity_f32(entity, "rate").unwrap_or(1.0),
        bloom_scale: entity_f32(entity, "bloom_scale")
            .or_else(|| entity_f32(entity, "bloomscale"))
            .unwrap_or(1.0),
    })
}

/// First three components of a `"r g b [intensity]"` light colour
/// key (`_light` / `_ambient` family), normalised like
/// [`entity_color`]. The trailing intensity component shipped maps
/// carry (e.g. `"255 244 213 700"`) is not part of the colour.
fn light_color_key(entity: &EntityEntry, key: &str) -> Option<[f32; 3]> {
    let raw = entity.get_str(key)?;
    let values: Vec<f32> = raw
        .split_whitespace()
        .filter_map(|t| t.trim().parse::<f32>().ok().filter(|v| v.is_finite()))
        .collect();
    if values.len() < 3 {
        return None;
    }
    let rgb = [values[0], values[1], values[2]];
    // The HDR keys ship as the -1 sentinel when unused; never report
    // that as a colour.
    if rgb == [-1.0, -1.0, -1.0] {
        return None;
    }
    let scale = if rgb.iter().any(|v| *v > 1.0) {
        1.0 / 255.0
    } else {
        1.0
    };
    Some([
        (rgb[0] * scale).clamp(0.0, 1.0),
        (rgb[1] * scale).clamp(0.0, 1.0),
        (rgb[2] * scale).clamp(0.0, 1.0),
    ])
}

/// `light_environment` summary for logging (M7b): how many exist and
/// the first one's sun/ambient colours (HDR key preferred when it is
/// not the `-1` sentinel, else the LDR key). The colours are
/// already baked into the face lightmaps by VRAD, so they are read
/// for diagnostics only and never duplicated into lightmaps.
fn light_environment_summary(
    entities: &[EntityEntry],
) -> (usize, Option<[f32; 3]>, Option<[f32; 3]>) {
    let mut count = 0usize;
    let mut light: Option<[f32; 3]> = None;
    let mut ambient: Option<[f32; 3]> = None;
    for entity in entities
        .iter()
        .filter(|e| entity_is(e, "light_environment"))
    {
        count += 1;
        if count == 1 {
            light =
                light_color_key(entity, "_lightHDR").or_else(|| light_color_key(entity, "_light"));
            ambient = light_color_key(entity, "_ambientHDR")
                .or_else(|| light_color_key(entity, "_ambient"));
        }
    }
    (count, light, ambient)
}

fn note_light_environments(entities: &[EntityEntry]) {
    let (count, light, ambient) = light_environment_summary(entities);
    if count > 0 {
        eprintln!(
            "engine-world: light_environment x{count} (first sun={light:?} \
             ambient={ambient:?}; baked into lightmaps, not duplicated)"
        );
    }
}

/// Everything sprite placement needs beyond the `prpd` records:
/// the record's leaf -> LEAFFACES pairing data, face polygons,
/// planes, texinfo lightmap axes, packed face rects, and the atlas
/// (for tint sampling). Bundled so emission stays one call.
struct DetailSpriteContext<'a> {
    leaves: &'a [asset_bsp::DLeaf],
    leaf_faces: &'a [u16],
    faces: &'a [DFace],
    vertices: &'a [asset_bsp::DVertex],
    edges: &'a [asset_bsp::DEdge],
    surfedges: &'a [i32],
    planes: &'a [asset_bsp::DPlane],
    resolved_texinfos: &'a [ResolvedTexInfo],
    face_rects: &'a std::collections::HashMap<usize, lightmap::PackedRect>,
    atlas: &'a LightmapAtlas,
}

/// Tint used when no lit face can be paired/sampled: mid-grey,
/// deliberately not white (unlit-white sprites read as sparkle
/// noise against lit terrain).
const SPRITE_FALLBACK_TINT: [f32; 3] = [0.5, 0.5, 0.5];

/// Point-in-convex-polygon test in the plane's dominant-axis 2D
/// projection (even-odd ray cast). Projections of planar convex
/// faces along their dominant axis are area-preserving enough
/// that containment there matches containment on the face.
fn point_in_face_polygon_2d(origin: Vec3, normal: Vec3, polygon: &[[f32; 3]]) -> bool {
    let a = normal.abs();
    let drop = if a.x >= a.y && a.x >= a.z {
        0
    } else if a.y >= a.z {
        1
    } else {
        2
    };
    let proj = |p: Vec3| -> (f32, f32) {
        match drop {
            0 => (p.y, p.z),
            1 => (p.x, p.z),
            _ => (p.x, p.y),
        }
    };
    let (px, py) = proj(origin);
    let mut inside = false;
    let mut prev = proj(Vec3::from_array(polygon[polygon.len() - 1]));
    for vertex in polygon {
        let cur = proj(Vec3::from_array(*vertex));
        if (cur.1 > py) != (prev.1 > py)
            && px < (prev.0 - cur.0) * (py - cur.1) / (prev.1 - cur.1) + cur.0
        {
            inside = !inside;
        }
        prev = cur;
    }
    inside
}

/// Pair a sprite record with the face it sits on: among the
/// record leaf's LEAFFACES whose (world) polygon contains the
/// origin in dominant-axis projection, the one whose plane is
/// nearest. Returns `(face_index, outward_plane_normal)` —
/// outward per the `side` flip, the convention collision terrain
/// uses. `None` (caller falls back to +Z / unlit tint) when the
/// leaf or its faces are missing/malformed, or none contain the
/// point. Displacement faces pair by their flat polygon/plane
/// (approximation; the grid bulge is ignored in v1).
fn sprite_surface(
    ctx: &DetailSpriteContext,
    origin: Vec3,
    leaf_index: u16,
) -> Option<(usize, Vec3)> {
    let leaf = ctx.leaves.get(usize::from(leaf_index))?;
    let first = usize::from(leaf.first_leafface);
    let count = usize::from(leaf.num_leaffaces);
    let face_refs = ctx.leaf_faces.get(first..first.checked_add(count)?)?;
    let mut best: Option<(f32, usize, Vec3)> = None;
    for &face_ref in face_refs {
        let face_index = usize::from(face_ref);
        let Some(face) = ctx.faces.get(face_index) else {
            continue;
        };
        let Some(polygon) = overlay_face_polygon(face, ctx.vertices, ctx.edges, ctx.surfedges)
        else {
            continue;
        };
        let Some(plane) = ctx.planes.get(usize::from(face.planenum)) else {
            continue;
        };
        let raw_normal = Vec3::from_array(plane.normal);
        let len = raw_normal.length();
        if !raw_normal.is_finite() || !plane.dist.is_finite() || len <= 1e-6 {
            continue;
        }
        let plane_normal = raw_normal / len;
        let outward = if face.side != 0 {
            -plane_normal
        } else {
            plane_normal
        };
        if !point_in_face_polygon_2d(origin, outward, &polygon) {
            continue;
        }
        let plane_dist = (plane_normal.dot(origin) - plane.dist / len).abs();
        if best.is_none_or(|(d, _, _)| plane_dist < d) {
            best = Some((plane_dist, face_index, outward));
        }
    }
    best.map(|(_, face_index, normal)| (face_index, normal))
}

/// Sprite tint: the nearest luxel of the paired face's packed
/// lightmap at `origin` (texinfo lightmap axes, the same formula
/// as `face_lm_uvs`), or [`SPRITE_FALLBACK_TINT`] when the face
/// is unlit/unpacked/unresolvable.
fn sprite_tint(ctx: &DetailSpriteContext, origin: Vec3, paired: Option<(usize, Vec3)>) -> [f32; 3] {
    let Some((face_index, _)) = paired else {
        return SPRITE_FALLBACK_TINT;
    };
    let (Some(face), Some(rect)) = (ctx.faces.get(face_index), ctx.face_rects.get(&face_index))
    else {
        return SPRITE_FALLBACK_TINT;
    };
    let texinfo_index = usize::try_from(i32::from(face.texinfo)).ok();
    let Some(resolved) = texinfo_index.and_then(|i| ctx.resolved_texinfos.get(i)) else {
        return SPRITE_FALLBACK_TINT;
    };
    let mins = face.lightmap_mins();
    let texel_index = |axis_s: [f32; 4], mins_i: i32, count: u32| -> u32 {
        // Continuous texel coord (texel centres at i+0.5), clamped
        // to the texel-centre range; nearest texel is its floor.
        let raw = origin.x * axis_s[0] + origin.y * axis_s[1] + origin.z * axis_s[2] + axis_s[3]
            - mins_i as f32
            + 0.5;
        let clamped = if raw.is_finite() {
            raw.clamp(0.5, (count as f32 - 0.5).max(0.5))
        } else {
            0.0
        };
        (clamped.floor() as i64).clamp(0, i64::from(count.saturating_sub(1))) as u32
    };
    let tx = texel_index(resolved.lightmap_s, mins[0], rect.width);
    let ty = texel_index(resolved.lightmap_t, mins[1], rect.height);
    ctx.atlas
        .texel_linear(*rect, tx, ty)
        .unwrap_or(SPRITE_FALLBACK_TINT)
}

/// 8-levels-per-channel tint bucket key + its centre colour.
fn tint_bucket(color: [f32; 3]) -> ((u8, u8, u8), [f32; 3]) {
    let quantize = |c: f32| (c.clamp(0.0, 1.0) * 7.0).round() as u8;
    let key = (quantize(color[0]), quantize(color[1]), quantize(color[2]));
    let centre = |q: u8| (f32::from(q) + 0.5) / 8.0;
    (key, [centre(key.0), centre(key.1), centre(key.2)])
}

/// Emit `prpd` sprite records as static upright descriptor quads
/// grouped into tint-bucket chunks (see module docs for the
/// convention, the 0.5u normal lift, and tint sampling), updating
/// the `detail_*` counters in `stats` (including `triangles`,
/// which grows by the emitted sprite triangles). Returns one
/// chunk per tint bucket (empty when no sprite was emitted).
/// `alpha_test = Some(0.5)`, `translucent = false`,
/// `surface = SurfaceKind::Sprite` throughout: the renderer's
/// billboard pass (`engine-render/src/billboards.rs`) converts each
/// four-vertex descriptor quad into a per-frame camera-facing
/// `SCREEN_ALIGNED_VERTICAL` billboard (fixed planted base anchor,
/// width along the horizontal camera right vector, world +Z up)
/// without re-emitting scene geometry. Sprite chunks are emitted
/// separately from the face chunks (whose map key already carries
/// the surface kind), so they can never merge with opaque chunks of
/// the same material.
///
/// Descriptor quad per sprite, lifted origin = planted base centre:
/// `BL=(ox-hw, oy, oz)`, `BR=(ox+hw, oy, oz)`,
/// `TR=(ox+hw, oy, oz+h)`, `TL=(ox-hw, oy, oz+h)` with
/// `hw = |sprite.half_width| * scale`, `h = |sprite.height| *
/// scale` (shipped dict entries store `bottom - top` negative in
/// the TL/LR field order, hence the magnitude), triangles
/// `(BL,BR,TR)`, `(BL,TR,TL)`, UVs `(u0,v1)`, `(u1,v1)`,
/// `(u1,v0)`, `(u0,v0)` — top verts take `v0`, matching noclip's
/// sprite texcoords. The renderer derives anchor `((BL+BR)/2)`,
/// half-width `|BR-BL|/2` and height `|TL-BL|` from these four
/// positions (canonical `BL,BR,TR,TL` order is part of the
/// `SurfaceKind::Sprite` contract). Per-record `angles` and
/// `sway_amount` are ignored in v1 (vertical billboards face the
/// camera; sway is not emitted yet). Model records (`type == 0`)
/// cannot be emitted here — they need MDL loading outside this
/// builder — and are counted in `detail_model_skipped`; shape
/// records (2/3) and records with a bad sprite index or
/// non-finite/non-positive placement are counted in
/// `detail_skipped` (model records count in both).
fn emit_detail_sprites(
    ctx: &DetailSpriteContext,
    detail_props: &DetailProps,
    material: &str,
    stats: &mut WorldStats,
) -> Result<Vec<MeshChunk>, WorldError> {
    let mut buckets: BTreeMap<(u8, u8, u8), MeshChunk> = BTreeMap::new();
    let mut sprites = 0usize;
    for prop in &detail_props.props {
        if prop.detail_type == 0 {
            stats.detail_model_skipped += 1;
            stats.detail_skipped += 1;
            continue;
        }
        if prop.detail_type != 1 {
            stats.detail_skipped += 1;
            continue;
        }
        let Some(sprite) = detail_props.sprites.get(prop.dict_index as usize) else {
            stats.detail_skipped += 1;
            continue;
        };
        let scale = prop.scale;
        let half_width = sprite.half_width().abs();
        let height = sprite.height().abs();
        let sprite_finite = [sprite.tlx, sprite.tly, sprite.lrx, sprite.lry]
            .iter()
            .all(|c| c.is_finite())
            && sprite.texcoord().iter().all(|c| c.is_finite());
        // Atlas-bounds guard: shipped HL2 rects are all inside
        // [0, 1] (see SpriteDef::atlas_rect_inside); anything else
        // would sample outside detail/detailsprites and is skipped
        // like any other malformed record.
        if !prop.origin.iter().all(|c| c.is_finite())
            || !scale.is_finite()
            || scale <= 0.0
            || !sprite_finite
            || !sprite.atlas_rect_inside()
            || half_width <= 0.0
            || height <= 0.0
        {
            stats.detail_skipped += 1;
            continue;
        }
        let hw = half_width * scale;
        let h = height * scale;
        let origin = Vec3::from_array(prop.origin);
        // Surface pairing via the record's leaf: lift 0.5u along
        // the face normal (fallback +Z) and tint from that face's
        // lightmap (fallback mid-grey).
        let paired = sprite_surface(ctx, origin, prop.leaf);
        let normal = paired.map_or(Vec3::Z, |(_, n)| n);
        let lifted = origin + normal * 0.5;
        let tint = sprite_tint(ctx, origin, paired);
        let (ox, oy, oz) = (lifted.x, lifted.y, lifted.z);
        let quad = [
            [ox - hw, oy, oz],
            [ox + hw, oy, oz],
            [ox + hw, oy, oz + h],
            [ox - hw, oy, oz + h],
        ];
        if !quad.iter().all(|p| p.iter().all(|c| c.is_finite())) {
            stats.detail_skipped += 1;
            continue;
        }
        let [u0, v0, u1, v1] = sprite.texcoord();
        let (key, bucket_color) = tint_bucket(tint);
        let chunk = buckets.entry(key).or_insert_with(|| MeshChunk {
            positions: Vec::new(),
            uv: Vec::new(),
            indices: Vec::new(),
            // `color` stays the per-material debug colour (as on
            // every other chunk); the baked lightmap bucket colour
            // lives in `tint`, which the textured pipeline applies.
            color: color_for_material(material),
            material: Some(material.to_string()),
            texture: None,
            lm_uv: Vec::new(),
            lightmap_page: None,
            alpha_test: Some(0.5),
            blend: Vec::new(),
            texture2: None,
            tint: Some(bucket_color),
            vertex_light: Vec::new(),
            translucent: false,
            surface: SurfaceKind::Sprite,
            ..Default::default()
        });
        let base = u32::try_from(chunk.positions.len()).map_err(|_| {
            geometry_error("detail sprite chunk exceeds u32 vertex indices".to_string())
        })?;
        chunk.positions.extend_from_slice(&quad);
        chunk
            .uv
            .extend_from_slice(&[[u0, v1], [u1, v1], [u1, v0], [u0, v0]]);
        chunk
            .indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        sprites += 1;
    }
    stats.detail_sprites += sprites;
    stats.detail_triangles += sprites * 2;
    stats.triangles += sprites * 2;
    let chunks: Vec<MeshChunk> = buckets.into_values().collect();
    for chunk in &chunks {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        debug_assert!(chunk.lm_uv.is_empty() && chunk.lightmap_page.is_none());
        debug_assert_eq!(chunk.alpha_test, Some(0.5));
        debug_assert!(!chunk.translucent);
        debug_assert_eq!(chunk.surface, SurfaceKind::Sprite);
        debug_assert!(chunk.tint.is_some(), "sprite bucket colour in tint");
        debug_assert!(chunk.vertex_light.is_empty());
    }
    Ok(chunks)
}

/// Decoded overlay basis + UV rect (see [`overlay_basis`]).
struct OverlayBasis {
    origin: [f32; 3],
    basis_u: Vec3,
    basis_v: Vec3,
    /// Rect in projected (pu, pv) space: opposite corners are
    /// `uv_points[0]` (pu0, pv0) and `uv_points[2]` (pu1, pv1).
    pu0: f32,
    pv0: f32,
    pu_span: f32,
    pv_span: f32,
    pu_min: f32,
    pu_max: f32,
    pv_min: f32,
    pv_max: f32,
    fl_u: [f32; 2],
    fl_v: [f32; 2],
}

/// Decode a [`DOVerlay`]'s placement basis per the SDK VBSP encoding
/// (`overlay.cpp` / noclip `BSPFile.ts`): BasisU is packed into the
/// z components of `uv_points[0..3]`, BasisV is
/// `normal × BasisU` (negated when `uv_points[3].z == 1.0`), and
/// `uv_points[i].x/y` are the corner coordinates along (U, V) from
/// `origin`. Returns `None` for non-finite data, a (near-)zero
/// basis, or a degenerate rect (`uv_points[0] == uv_points[2]` on
/// either axis) — the caller skips such overlays entirely.
fn overlay_basis(overlay: &DOVerlay) -> Option<OverlayBasis> {
    let origin = overlay.origin;
    let normal = Vec3::from_array(overlay.basis_normal);
    let basis_u = Vec3::new(
        overlay.uv_points[0][2],
        overlay.uv_points[1][2],
        overlay.uv_points[2][2],
    );
    let finite = Vec3::from_array(origin).is_finite()
        && normal.is_finite()
        && basis_u.is_finite()
        && overlay
            .uv_points
            .iter()
            .all(|p| p.iter().all(|c| c.is_finite()))
        && overlay.fl_u.iter().all(|c| c.is_finite())
        && overlay.fl_v.iter().all(|c| c.is_finite());
    if !finite {
        return None;
    }
    let mut basis_v = normal.cross(basis_u);
    if overlay.uv_points[3][2] == 1.0 {
        basis_v = -basis_v;
    }
    if basis_u.length() <= 1e-9 || basis_v.length() <= 1e-9 {
        return None;
    }
    let (pu0, pv0) = (overlay.uv_points[0][0], overlay.uv_points[0][1]);
    let (pu1, pv1) = (overlay.uv_points[2][0], overlay.uv_points[2][1]);
    let pu_span = pu1 - pu0;
    let pv_span = pv1 - pv0;
    if pu_span == 0.0 || pv_span == 0.0 {
        return None;
    }
    // Sanity bound: shipped overlay rects are at most a few
    // hundred units across; a corrupt record spanning thousands
    // of units would decal the whole sky/ground. Physical extent
    // = span along a basis axis times that axis' length (bases
    // are unit in shipped files, so this is normally the span).
    const OVERLAY_MAX_RECT_UNITS: f32 = 4096.0;
    let width = pu_span.abs() * basis_u.length();
    let height = pv_span.abs() * basis_v.length();
    if !width.is_finite()
        || !height.is_finite()
        || width > OVERLAY_MAX_RECT_UNITS
        || height > OVERLAY_MAX_RECT_UNITS
    {
        return None;
    }
    Some(OverlayBasis {
        origin,
        basis_u,
        basis_v,
        pu0,
        pv0,
        pu_span,
        pv_span,
        pu_min: pu0.min(pu1),
        pu_max: pu0.max(pu1),
        pv_min: pv0.min(pv1),
        pv_max: pv0.max(pv1),
        fl_u: overlay.fl_u,
        fl_v: overlay.fl_v,
    })
}

/// One face vertex projected into overlay (pu, pv) space, carrying
/// its 3D position for exact edge interpolation during clipping.
struct OverlayVert {
    pos: [f32; 3],
    pu: f32,
    pv: f32,
}

impl OverlayVert {
    fn coord(&self, use_u: bool) -> f32 {
        if use_u { self.pu } else { self.pv }
    }

    fn lerp(&self, other: &OverlayVert, t: f32) -> OverlayVert {
        let mix = |a: f32, b: f32| a + (b - a) * t;
        OverlayVert {
            pos: [
                mix(self.pos[0], other.pos[0]),
                mix(self.pos[1], other.pos[1]),
                mix(self.pos[2], other.pos[2]),
            ],
            pu: mix(self.pu, other.pu),
            pv: mix(self.pv, other.pv),
        }
    }
}

/// Sutherland–Hodgman clip of `poly` against one rect edge
/// (`pu >= bound` / `pu <= bound` when `use_u`, likewise for `pv`).
/// Order and winding are preserved; intersections interpolate all
/// fields linearly (exact on the face plane).
fn clip_overlay_edge(
    poly: Vec<OverlayVert>,
    use_u: bool,
    bound: f32,
    keep_above: bool,
) -> Vec<OverlayVert> {
    if poly.is_empty() {
        return poly;
    }
    let inside = |v: &OverlayVert| {
        if keep_above {
            v.coord(use_u) >= bound
        } else {
            v.coord(use_u) <= bound
        }
    };
    let mut out = Vec::with_capacity(poly.len() + 1);
    for i in 0..poly.len() {
        let cur = &poly[i];
        let prev = &poly[(i + poly.len() - 1) % poly.len()];
        let (cur_in, prev_in) = (inside(cur), inside(prev));
        if cur_in != prev_in {
            let denom = cur.coord(use_u) - prev.coord(use_u);
            let t = if denom != 0.0 {
                (bound - prev.coord(use_u)) / denom
            } else {
                0.0
            };
            out.push(prev.lerp(cur, t));
        }
        if cur_in {
            out.push(OverlayVert {
                pos: cur.pos,
                pu: cur.pu,
                pv: cur.pv,
            });
        }
    }
    out
}

/// Face polygon for overlay clipping (surfedge walk, same
/// convention as the main emission loop). Overlay-local duplicate
/// returning `None` on any malformed reference — a bad referenced
/// face skips that overlay face only, never aborts the map (the
/// main loop still validates every *emitted* face strictly).
fn overlay_face_polygon(
    face: &DFace,
    vertices: &[asset_bsp::DVertex],
    edges: &[asset_bsp::DEdge],
    surfedges: &[i32],
) -> Option<Vec<[f32; 3]>> {
    let firstedge = usize::try_from(face.firstedge).ok()?;
    let numedges = usize::try_from(face.numedges).ok()?;
    if numedges < 3 {
        return None;
    }
    let end = firstedge.checked_add(numedges)?;
    let range = surfedges.get(firstedge..end)?;
    let mut polygon = Vec::with_capacity(numedges);
    for &surfedge in range {
        let edge_index = usize::try_from(surfedge.checked_abs()?).ok()?;
        let edge = edges.get(edge_index)?;
        let vertex_index = usize::from(if surfedge >= 0 { edge.v[0] } else { edge.v[1] });
        polygon.push(vertices.get(vertex_index)?.position);
    }
    Some(polygon)
}

/// Emit overlays (lump 45) as translucent chunks (module docs):
/// one chunk per (overlay, material) — normally one per overlay,
/// since its texinfo names the material; faces of an overlay whose
/// texinfo index is out of range fall back to each face's own
/// material. Referenced faces that are never drawn (tool/sky,
/// [`face_never_drawn`]), overlays whose own material is
/// never-drawn, and overlays with degenerate/absurd UV rects
/// (see [`overlay_basis`]) are skipped and counted in
/// `stats.overlay_faces_skipped`. Updates `stats.overlays`
/// (overlays emitting >= 1 triangle) / `stats.overlay_tris` /
/// `stats.triangles`.
#[allow(clippy::too_many_arguments)]
fn emit_overlays(
    overlays: &[DOVerlay],
    faces: &[DFace],
    vertices: &[asset_bsp::DVertex],
    edges: &[asset_bsp::DEdge],
    surfedges: &[i32],
    resolved_texinfos: &[ResolvedTexInfo],
    face_transforms: &std::collections::HashMap<usize, Mat4>,
    sky_faces: &HashSet<usize>,
    stats: &mut WorldStats,
) -> Vec<MeshChunk> {
    let mut chunks: Vec<MeshChunk> = Vec::new();
    for overlay in overlays {
        if overlay.face_count() == 0 {
            continue;
        }
        let Some(basis) = overlay_basis(overlay) else {
            // Degenerate/non-finite/absurd UV rect: skip the whole
            // overlay, counted per referenced face.
            stats.overlay_faces_skipped += overlay.referenced_faces().len();
            continue;
        };
        let overlay_resolved = usize::try_from(overlay.texinfo)
            .ok()
            .and_then(|i| resolved_texinfos.get(i));
        let overlay_material = overlay_resolved.map(|r| r.material.clone());
        // An overlay whose own material is never drawn (tool/sky)
        // would emit a tool-textured decal: skip it whole.
        if let Some(r) = overlay_resolved {
            if face_never_drawn(&r.material, r.flags) {
                stats.overlay_faces_skipped += overlay.referenced_faces().len();
                continue;
            }
        }
        let mut local: BTreeMap<String, MeshChunk> = BTreeMap::new();
        let mut overlay_tris = 0usize;
        for &face_ref in overlay.referenced_faces() {
            let Ok(face_index) = usize::try_from(face_ref) else {
                continue; // malformed reference: skip this face
            };
            let Some(face) = faces.get(face_index) else {
                continue; // out-of-range reference: skip this face
            };
            // Never-drawn faces (tool/sky) must not host decals
            // either: the overlay path walks faces independently
            // of the chunk builders, so without this check a
            // trigger-brush face becomes a giant tool decal.
            let face_resolved = usize::try_from(i32::from(face.texinfo))
                .ok()
                .and_then(|i| resolved_texinfos.get(i));
            let face_material = face_resolved.map_or_else(
                || fallback_material_name(i32::from(face.texinfo)),
                |r| r.material.clone(),
            );
            if face_never_drawn(&face_material, face_resolved.map_or(0, |r| r.flags))
                || sky_faces.contains(&face_index)
            {
                stats.overlay_faces_skipped += 1;
                continue;
            }
            let Some(polygon) = overlay_face_polygon(face, vertices, edges, surfedges) else {
                continue;
            };
            // Brush-model faces are model-local like in the main
            // loop; overlay planes are world-space, so place first.
            let world_polygon: Vec<[f32; 3]> = match face_transforms.get(&face_index) {
                Some(mat) => polygon
                    .iter()
                    .map(|p| mat.transform_point3(Vec3::from_array(*p)).to_array())
                    .collect(),
                None => polygon,
            };
            let origin = Vec3::from_array(basis.origin);
            let mut clipped: Vec<OverlayVert> = world_polygon
                .iter()
                .map(|&pos| {
                    let d = Vec3::from_array(pos) - origin;
                    OverlayVert {
                        pos,
                        pu: d.dot(basis.basis_u),
                        pv: d.dot(basis.basis_v),
                    }
                })
                .collect();
            clipped = clip_overlay_edge(clipped, true, basis.pu_min, true);
            clipped = clip_overlay_edge(clipped, true, basis.pu_max, false);
            clipped = clip_overlay_edge(clipped, false, basis.pv_min, true);
            clipped = clip_overlay_edge(clipped, false, basis.pv_max, false);
            // Drop consecutive duplicates (Sutherland–Hodgman emits
            // a polygon vertex lying exactly on a clip edge twice,
            // once per adjacent edge) and a closing duplicate, as
            // with the face walk hygiene in the module docs.
            let mut deduped: Vec<OverlayVert> = Vec::with_capacity(clipped.len());
            for vert in clipped {
                if deduped
                    .last()
                    .is_some_and(|last: &OverlayVert| last.pos == vert.pos)
                {
                    continue;
                }
                deduped.push(vert);
            }
            if deduped.len() > 1
                && deduped
                    .first()
                    .is_some_and(|f: &OverlayVert| f.pos == deduped[deduped.len() - 1].pos)
            {
                deduped.pop();
            }
            let clipped = deduped;
            if clipped.len() < 3 {
                continue;
            }
            if !clipped.iter().all(|v| v.pos.iter().all(|c| c.is_finite())) {
                continue;
            }
            let material = match &overlay_material {
                Some(m) => m.clone(),
                None => {
                    let texinfo_index = i32::from(face.texinfo);
                    usize::try_from(texinfo_index)
                        .ok()
                        .and_then(|i| resolved_texinfos.get(i))
                        .map_or_else(
                            || fallback_material_name(texinfo_index),
                            |r| r.material.clone(),
                        )
                }
            };
            let chunk = local.entry(material.clone()).or_insert_with(|| MeshChunk {
                positions: Vec::new(),
                uv: Vec::new(),
                lm_uv: Vec::new(),
                lightmap_page: None,
                indices: Vec::new(),
                color: color_for_material(&material),
                material: Some(material),
                texture: None,
                alpha_test: None,
                blend: Vec::new(),
                texture2: None,
                tint: None,
                vertex_light: Vec::new(),
                translucent: true,
                surface: SurfaceKind::Opaque,
                ..Default::default()
            });
            let Ok(base) = u32::try_from(chunk.positions.len()) else {
                continue;
            };
            for vert in &clipped {
                chunk.positions.push(vert.pos);
                let fu = (vert.pu - basis.pu0) / basis.pu_span;
                let fv = (vert.pv - basis.pv0) / basis.pv_span;
                chunk.uv.push([
                    basis.fl_u[0] + fu * (basis.fl_u[1] - basis.fl_u[0]),
                    basis.fl_v[0] + fv * (basis.fl_v[1] - basis.fl_v[0]),
                ]);
            }
            for i in 1..clipped.len() - 1 {
                chunk
                    .indices
                    .extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
                overlay_tris += 1;
            }
        }
        if overlay_tris == 0 {
            continue;
        }
        stats.overlays += 1;
        stats.overlay_tris += overlay_tris;
        stats.triangles += overlay_tris;
        for chunk in local.into_values() {
            debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
            debug_assert!(chunk.translucent && chunk.alpha_test.is_none());
            debug_assert!(chunk.lightmap_page.is_none() && chunk.lm_uv.is_empty());
            chunks.push(chunk);
        }
    }
    chunks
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
/// UVs). Light styles use [`lightmap::default_style_intensities`].
pub fn build_scene_with_stats(data: &[u8]) -> Result<(RenderScene, WorldStats), WorldError> {
    build_scene_with_stats_and_style_intensities(data, &lightmap::default_style_intensities())
}

/// [`build_scene_with_stats`] excluding dynamically simulated brush models
/// (see [`crate::dynamic::dynamic_brush_model_indices`]) from the static
/// scene. Excluded entities' brush faces are not emitted; the runtime
/// renders them from live transforms via [`build_brush_model_meshes`].
pub fn build_scene_with_stats_excluding(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats), WorldError> {
    build_scene_with_stats_and_style_intensities_excluding(
        data,
        &lightmap::default_style_intensities(),
        skip_models,
    )
}

/// [`build_scene`] with an explicit light-style intensity table (P1):
/// each face accumulates every listed style block multiplied by
/// `style_intensities[style_id]` before RGBM packing. Shipped HL2 maps
/// use style 0 plus animated ids ≥ 32, whose default intensity is 1.0;
/// passing a live table lets callers animate/flicker styles and rebuild.
pub fn build_scene_with_style_intensities(
    data: &[u8],
    style_intensities: &lightmap::StyleIntensities,
) -> Result<RenderScene, WorldError> {
    Ok(build_scene_with_stats_and_style_intensities(data, style_intensities)?.0)
}

/// [`build_scene_with_stats`] with an explicit light-style intensity
/// table; see [`build_scene_with_style_intensities`].
pub fn build_scene_with_stats_and_style_intensities(
    data: &[u8],
    style_intensities: &lightmap::StyleIntensities,
) -> Result<(RenderScene, WorldStats), WorldError> {
    build_scene_with_stats_and_style_intensities_excluding(data, style_intensities, &HashSet::new())
}

/// [`build_scene_with_stats_and_style_intensities`] excluding dynamic brush
/// models from the static scene.
pub fn build_scene_with_stats_and_style_intensities_excluding(
    data: &[u8],
    style_intensities: &lightmap::StyleIntensities,
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats), WorldError> {
    let (scene, stats, _, _, _) =
        build_scene_impl(data, style_intensities, false, skip_models, false)?;
    Ok((scene, stats))
}

/// [`build_scene_with_stats_excluding`] that additionally isolates every
/// `func_breakable`/`func_breakable_surf` brush model's faces into chunks
/// keyed by that model index, and returns a chunk-owner table parallel to
/// `scene.chunks` (`Some(model_index)` for chunks exclusively owned by a
/// breakable brush model, `None` for world/non-breakable geometry). The
/// runtime can mask out those chunks when the brush breaks without
/// rebuilding GPU scene buffers; all other chunk grouping is unchanged.
pub fn build_scene_with_stats_excluding_with_breakable_chunks(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats, BreakableChunkOwners), WorldError> {
    let (scene, stats, _, owners, _) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        false,
        skip_models,
        true,
    )?;
    Ok((scene, stats, owners))
}

/// Non-culling scene build with the runtime light-style animator (P1):
/// returns the same scene/stats as [`build_scene_with_stats_excluding`]
/// plus a [`lightmap::LightmapStyleAnimator`] holding per-face raw light
/// blocks and atlas rects so animated styles can repack lightmap pages
/// without rebuilding geometry.
pub fn build_scene_with_stats_excluding_with_lightmap(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats, lightmap::LightmapStyleAnimator), WorldError> {
    let (scene, stats, _, _, animator) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        false,
        skip_models,
        false,
    )?;
    Ok((scene, stats, animator))
}

/// Culling-enabled variant of [`build_scene_with_stats`] (M8 P38).
///
/// World face chunks are split by a [`CULL_CELL_SIZE`] spatial grid cell
/// (on top of the regular `(material, lightmap_page, surface, blend)`
/// split) so each chunk has a tight AABB and a compact cluster union
/// derived from `LEAFFACES`. Returns a [`SceneCull`] whose `chunks`
/// vector is parallel to `scene.chunks`; the app appends metadata for
/// the prop chunks it spawns afterwards. Non-culling callers keep the
/// exact historical chunking.
pub fn build_scene_with_culling(
    data: &[u8],
) -> Result<(RenderScene, WorldStats, SceneCull), WorldError> {
    build_scene_with_culling_excluding(data, &HashSet::new())
}

/// Culling-enabled scene build excluding dynamic brush models from the
/// static geometry (the runtime renders those from live transforms).
pub fn build_scene_with_culling_excluding(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats, SceneCull), WorldError> {
    let (scene, stats, cull, _, _) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        true,
        skip_models,
        false,
    )?;
    Ok((
        scene,
        stats,
        cull.expect("build_scene_impl(true) returns culling"),
    ))
}

/// [`build_scene_with_culling_excluding`] that also isolates breakable
/// brush-model faces into per-model chunks and returns the chunk-owner
/// table described on [`build_scene_with_stats_excluding_with_breakable_chunks`].
pub fn build_scene_with_culling_excluding_with_breakable_chunks(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<(RenderScene, WorldStats, SceneCull, BreakableChunkOwners), WorldError> {
    let (scene, stats, cull, owners, _) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        true,
        skip_models,
        true,
    )?;
    Ok((
        scene,
        stats,
        cull.expect("build_scene_impl(true) returns culling"),
        owners,
    ))
}

/// Culling-enabled scene build returning the runtime light-style animator
/// (see [`build_scene_with_stats_excluding_with_lightmap`]).
pub fn build_scene_with_culling_excluding_with_lightmap(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<
    (
        RenderScene,
        WorldStats,
        SceneCull,
        lightmap::LightmapStyleAnimator,
    ),
    WorldError,
> {
    let (scene, stats, cull, _, animator) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        true,
        skip_models,
        false,
    )?;
    Ok((
        scene,
        stats,
        cull.expect("build_scene_impl(true) returns culling"),
        animator,
    ))
}

/// Non-culling scene build that both isolates breakable brush chunks (with
/// owners) and returns the runtime light-style animator.
pub fn build_scene_with_stats_excluding_with_breakable_chunks_and_lightmap(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<
    (
        RenderScene,
        WorldStats,
        BreakableChunkOwners,
        lightmap::LightmapStyleAnimator,
    ),
    WorldError,
> {
    let (scene, stats, _, owners, animator) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        false,
        skip_models,
        true,
    )?;
    Ok((scene, stats, owners, animator))
}

/// Culling-enabled variant of
/// [`build_scene_with_stats_excluding_with_breakable_chunks_and_lightmap`].
pub fn build_scene_with_culling_excluding_with_breakable_chunks_and_lightmap(
    data: &[u8],
    skip_models: &HashSet<usize>,
) -> Result<
    (
        RenderScene,
        WorldStats,
        SceneCull,
        BreakableChunkOwners,
        lightmap::LightmapStyleAnimator,
    ),
    WorldError,
> {
    let (scene, stats, cull, owners, animator) = build_scene_impl(
        data,
        &lightmap::default_style_intensities(),
        true,
        skip_models,
        true,
    )?;
    Ok((
        scene,
        stats,
        cull.expect("build_scene_impl(true) returns culling"),
        owners,
        animator,
    ))
}

fn build_scene_impl(
    data: &[u8],
    style_intensities: &lightmap::StyleIntensities,
    split_for_culling: bool,
    skip_models: &HashSet<usize>,
    split_breakable_chunks: bool,
) -> Result<BuildSceneResult, WorldError> {
    let bsp = BspFile::parse(data)?;
    let vertices = bsp.vertices()?;
    let edges = bsp.edges()?;
    let surf_edges = bsp.surf_edges()?;
    let faces = bsp.faces()?;
    let models = bsp.models()?;
    let tex_infos = bsp.tex_infos()?;
    let tex_datas = bsp.tex_datas()?;
    // Displacement lumps (26/33/48): empty slices on maps without
    // displacements; malformed lengths are typed BspErrors here.
    let disp_infos = bsp.disp_infos()?;
    let disp_verts = bsp.disp_verts()?;
    let disp_tris = bsp.disp_tris()?;
    // Culling metadata (M8): per-face cluster unions from LEAFFACES +
    // BSP lump-4 PVS. Only built in the culling variant; the historical
    // builder path leaves these empty.
    let visibility = split_for_culling.then(|| VisibilityWorld::from_bsp(&bsp));
    let face_clusters: Vec<Option<Vec<u16>>> = visibility
        .as_ref()
        .map(|vis| vis.face_clusters(faces.len(), bsp.leaf_faces().unwrap_or(&[])))
        .unwrap_or_default();
    // Resolve every texinfo through texdata -> name once, up front.
    // Unresolvable chains fall back per-texinfo (see module docs)
    // rather than failing here.
    let resolved_texinfos = resolve_texinfos(&bsp, tex_infos, tex_datas);
    // Lighting bytes: prefer HDR (lump 53) with LDR (lump 8) fallback,
    // matching noclip (`BSPFile.ts:1123-1131`). Both lumps share the
    // ColorRGBExp32 encoding; the HDR lump holds linear-light values
    // (lower raw mid-tones than the gamma-ish LDR bake) ready for the
    // linear-light renderer. Shipped v20 maps carry both.
    let lighting_hdr = bsp.lighting_hdr()?;
    let lighting: &[u8] = if lighting_hdr.is_empty() {
        bsp.lighting()?
    } else {
        lighting_hdr
    };
    let mut atlas = LightmapAtlas::default();
    let mut animated_faces: Vec<lightmap::AnimatedLightmapFace> = Vec::new();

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
    // Key includes the surface kind (M7): water and opaque faces
    // of one material (and one lightmap page) never merge. The
    // trailing `has_blend` component (terrain-blend split) keeps
    // displacement faces — whose chunks carry per-vertex Paint
    // Alpha weights parallel to positions — out of flat-face
    // chunks, whose `blend` stays empty.
    let mut chunks: BTreeMap<ChunkKey, MeshChunk> = BTreeMap::new();
    // 3D skybox chunks live in the same key space but a separate map:
    // their positions are translated into skybox space (-sky_camera
    // origin) before emission, so they can never merge with main-world
    // chunks even if they share a material/lightmap page.
    let mut sky_chunks: BTreeMap<ChunkKey, MeshChunk> = BTreeMap::new();
    // Per-face-chunk PVS cluster accumulator (culling build only).
    let mut chunk_meta: BTreeMap<ChunkKey, FaceCullMeta> = BTreeMap::new();
    // Packed lightmap rect per emitted face, for detail-sprite
    // tint sampling at their placement points (below).
    let mut face_rects: std::collections::HashMap<usize, lightmap::PackedRect> =
        std::collections::HashMap::new();

    // Emission order (M5): every model-0 face first, in index order,
    // with no transform; then brush-model faces in entity encounter
    // order, each face range in index order. Model-0 faces therefore
    // keep their exact pre-M5 chunk prefixes (positions, UVs, lm_uvs
    // and atlas rects) when a map has brush entities, and the whole
    // model-0 path is byte-identical when it has none. A malformed
    // entity lump loses only the brush transforms (identity
    // placements are not invented), never model 0.
    let entities = bsp.entities().unwrap_or_default();
    let sky_camera = first_sky_camera(&entities);
    let sky_region_info =
        sky_camera.and_then(|camera| sky_region_for_camera(&bsp, models, &camera));
    let mut sky_face_set: HashSet<usize> = sky_camera
        .map(|camera| sky_face_indices(&bsp, models, camera.origin))
        .unwrap_or_default();
    let (placements, skipped) = brush_placements(&entities, models, faces, skip_models);
    stats.brush_skipped = skipped;
    // (face index, spawn transform, is-brush-model face,
    // is-func_water_analog face, breakable brush owner, skybox origin)
    type FaceJob = (
        usize,
        Option<Mat4>,
        bool,
        bool,
        Option<usize>,
        Option<[f32; 3]>,
    );
    let mut jobs: Vec<FaceJob> = Vec::with_capacity(num_faces + placements.len() * 4);
    jobs.extend((first_face..face_end).map(|i| (i, None, false, false, None, None)));
    // Face -> spawn transform for overlay clipping (brush-model
    // faces are model-local; overlay planes are world-space).
    let mut face_transforms: std::collections::HashMap<usize, Mat4> =
        std::collections::HashMap::new();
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
        let breakable_owner =
            (split_breakable_chunks && placement.is_breakable).then_some(placement.model_index);
        // Brush entities in the sky_camera leaf area (e.g. scaled skybox
        // buildings from a func_brush/func_detail-style model) render in
        // the scaled 3D sky prepass translated by -sky_camera.origin,
        // never in the main scene.
        let placement_origin = placement.transform.transform_point3(Vec3::ZERO).to_array();
        let sky_origin = sky_region_info.and_then(|region| {
            (leaf_area_at(&bsp, models, placement_origin) == Some(region.area))
                .then_some(region.origin)
        });
        if sky_origin.is_some() {
            for i in first..end {
                sky_face_set.insert(i);
            }
        }
        jobs.extend((first..end).map(|i| {
            (
                i,
                Some(placement.transform),
                true,
                placement.is_water,
                breakable_owner,
                sky_origin,
            )
        }));
        for i in first..end {
            face_transforms.insert(i, placement.transform);
        }
    }

    for &(face_index, transform, is_brush, is_water_brush, breakable_model, brush_sky_origin) in
        &jobs
    {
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

        // Displacement faces replace the flat polygon with a grid
        // (never both — the base face must not z-fight underneath).
        let disp_grid: Option<DispGrid> = if face.dispinfo >= 0 {
            let disp_index = face.dispinfo as usize;
            let info = disp_infos.get(disp_index).ok_or_else(|| {
                geometry_error(format!(
                    "face {face_index} dispinfo {disp_index} out of range ({} disp infos)",
                    disp_infos.len()
                ))
            })?;
            Some(displacement_grid(
                face_index, info, &polygon, disp_verts, disp_tris,
            )?)
        } else {
            None
        };

        let texinfo_index = i32::from(face.texinfo);
        let resolved = usize::try_from(texinfo_index)
            .ok()
            .and_then(|i| resolved_texinfos.get(i));
        let material = resolved.map_or_else(
            || fallback_material_name(texinfo_index),
            |r| r.material.clone(),
        );
        // Sky shell faces are not world geometry (see the brush-entity loop):
        // Source hides SURF_SKY / tools/toolsskybox faces; drawing them with
        // normal UV sampling tiles a sky texture across the whole sky.
        if is_sky_shell(&material, resolved.map_or(0, |r| r.flags)) {
            stats.skipped += 1;
            continue;
        }
        // Editor tool materials (triggers/clips/portals/...) are
        // never drawn: their faces exist only for Hammer/engine
        // logic, and tiling the orange tool texture across the
        // world is the classic live-session bug this guards.
        if is_tool_material(&material) {
            stats.tool_faces_skipped += 1;
            continue;
        }
        // UVs parallel to the emitted positions (chunk invariant:
        // uv.len() == positions.len(), debug-asserted below). Flat
        // faces use the polygon positions; displacement grids use
        // the pre-displacement base points (same texinfo formula,
        // module docs).
        let uv_source: &[[f32; 3]] = match &disp_grid {
            Some(grid) => &grid.base_positions,
            None => &polygon,
        };
        let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(uv_source.len());
        for &position in uv_source {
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

        // Lightmap: pack all-style accumulated RGBM luxels for claimed
        // faces (`lightofs >= 0`). Unlit faces keep `lightmap_page =
        // None` (renderer falls back to white); claimed-but-unpackable
        // faces count in `lm_missing` and stay unlit.
        let mut lm_uvs: Vec<[f32; 2]> = Vec::new();
        let mut lightmap_page: Option<u32> = None;
        if face.lightofs() >= 0 {
            let packed = match resolved {
                Some(r) => {
                    // BUMPLIGHT faces (`SURF_BUMPLIGHT` 0x800) store four
                    // sample slices per style; step over the basis slices
                    // when locating styles 1+ (primary slice only here).
                    let has_bumpmap_samples = r.flags & 0x800 != 0;
                    let rect = lightmap::pack_face_with_style(
                        &mut atlas,
                        face,
                        lighting,
                        style_intensities,
                        has_bumpmap_samples,
                    );
                    rect.map(|rect| {
                        // Displacement grids map their (tx, ty) fractions
                        // over the same packed rect (module docs); flat
                        // faces project through the texinfo lm axes.
                        let uvs = match &disp_grid {
                            Some(grid) => {
                                lightmap::disp_face_lm_uvs(&grid.fractions, rect, atlas.page_size())
                            }
                            None => lightmap::face_lm_uvs(
                                &polygon,
                                r.lightmap_s,
                                r.lightmap_t,
                                face,
                                rect,
                                atlas.page_size(),
                            ),
                        };
                        if let Some(record) =
                            lightmap::record_animated_face(face, rect, has_bumpmap_samples)
                        {
                            animated_faces.push(record);
                        }
                        (rect, uvs)
                    })
                }
                None => None,
            };
            match packed {
                Some((rect, uvs)) => {
                    stats.luxels += (rect.width as usize) * (rect.height as usize);
                    lightmap_page = Some(rect.page);
                    lm_uvs = uvs;
                    face_rects.insert(face_index, rect);
                }
                None => stats.lm_missing += 1,
            }
        }

        let surface = face_surface_kind(resolved, &material, is_water_brush);
        let has_blend = disp_grid.is_some();
        let is_sky_face =
            brush_sky_origin.is_some() || (!is_brush && sky_face_set.contains(&face_index));
        let sky_origin = if let Some(origin) = brush_sky_origin {
            Some(origin)
        } else if is_sky_face {
            Some(sky_camera.map_or([0.0; 3], |camera| camera.origin))
        } else {
            None
        };
        let emit_positions_pre: &[[f32; 3]] = match &disp_grid {
            Some(grid) => &grid.positions,
            None => &polygon,
        };
        let cell = (split_for_culling && !is_sky_face)
            .then(|| emitted_cull_cell(emit_positions_pre, transform, sky_origin));
        let key = ChunkKey {
            material: material.clone(),
            lightmap_page,
            surface: surface.into(),
            has_blend,
            cell,
            breakable_model,
        };
        let side_chunks = if is_sky_face {
            &mut sky_chunks
        } else {
            &mut chunks
        };
        let chunk = side_chunks.entry(key.clone()).or_insert_with(|| MeshChunk {
            positions: Vec::new(),
            uv: Vec::new(),
            indices: Vec::new(),
            color: color_for_material(&material),
            material: Some(material),
            texture: None,
            lm_uv: Vec::new(),
            lightmap_page,
            alpha_test: None,
            blend: Vec::new(),
            texture2: None,
            tint: None,
            vertex_light: Vec::new(),
            translucent: false,
            surface,
            ..Default::default()
        });
        debug_assert_eq!(chunk.surface, surface);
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
        // Displacement grids are model-local too (corners + local
        // disp offsets), so the same transform applies. 3D-skybox
        // faces are model-0 world geometry (transform is None) and
        // are translated by -sky_camera origin into skybox space.
        let emit_positions: &[[f32; 3]] = match &disp_grid {
            Some(grid) => &grid.positions,
            None => &polygon,
        };
        if let Some(origin) = sky_origin {
            // Skybox faces (model-0 world or brush entities in the
            // sky_camera area) are translated into skybox space after
            // their entity transform; skybox control geometry is authored
            // at 1/sky_camera.scale.
            match transform {
                None => chunk.positions.extend(
                    emit_positions
                        .iter()
                        .map(|p| [p[0] - origin[0], p[1] - origin[1], p[2] - origin[2]]),
                ),
                Some(mat) => chunk.positions.extend(emit_positions.iter().map(|p| {
                    let world = mat.transform_point3(Vec3::from_array(*p));
                    [
                        world.x - origin[0],
                        world.y - origin[1],
                        world.z - origin[2],
                    ]
                })),
            }
        } else {
            match transform {
                None => chunk.positions.extend_from_slice(emit_positions),
                Some(mat) => chunk.positions.extend(
                    emit_positions
                        .iter()
                        .map(|p| mat.transform_point3(Vec3::from_array(*p)).to_array()),
                ),
            }
        }
        chunk.uv.extend(uvs);
        chunk.lm_uv.extend(lm_uvs);
        // Terrain blend: displacement grids contribute their
        // per-vertex Paint Alpha weights (parallel to positions);
        // flat faces contribute nothing, keeping their chunks'
        // `blend` empty (the has_blend key split guarantees the
        // two never mix in one chunk).
        if let Some(grid) = &disp_grid {
            chunk.blend.extend_from_slice(&grid.blend);
        }
        debug_assert_eq!(
            chunk.uv.len(),
            chunk.positions.len(),
            "MeshChunk.uv must stay parallel to positions"
        );
        debug_assert!(
            chunk.blend.is_empty() || chunk.blend.len() == chunk.positions.len(),
            "MeshChunk.blend must stay parallel to positions when present"
        );
        debug_assert!(
            chunk.lightmap_page.is_none() || chunk.lm_uv.len() == chunk.positions.len(),
            "MeshChunk.lm_uv must stay parallel to positions when lit"
        );
        let emitted_tris = match &disp_grid {
            Some(grid) => {
                for tri in &grid.indices {
                    chunk
                        .indices
                        .extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
                }
                grid.indices.len()
            }
            None => {
                for i in 1..polygon.len() - 1 {
                    chunk.indices.extend_from_slice(&[
                        base,
                        base + i as u32,
                        base + (i + 1) as u32,
                    ]);
                }
                polygon.len() - 2
            }
        };
        if split_for_culling && !is_sky_face {
            let entry = chunk_meta.entry(key).or_default();
            if is_brush {
                entry.merge(None);
            } else {
                entry.merge(
                    face_clusters
                        .get(face_index)
                        .and_then(|clusters| clusters.as_deref()),
                );
            }
        }
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        if is_sky_face {
            stats.sky_faces += 1;
            stats.sky_triangles += emitted_tris;
        } else {
            stats.triangles += emitted_tris;
            if surface == SurfaceKind::Water {
                stats.water_faces += 1;
                stats.water_triangles += emitted_tris;
            }
            if is_brush {
                stats.brush_triangles += emitted_tris;
            }
        }
        if disp_grid.is_some() {
            stats.displacement_faces += 1;
            stats.displacement_triangles += emitted_tris;
        }
    }

    for chunk in chunks.values() {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        debug_assert!(
            chunk.blend.is_empty() || chunk.blend.len() == chunk.positions.len(),
            "MeshChunk blend invariant violated"
        );
        debug_assert!(
            (chunk.lightmap_page.is_some() && chunk.lm_uv.len() == chunk.positions.len())
                || (chunk.lightmap_page.is_none() && chunk.lm_uv.is_empty()),
            "MeshChunk lm_uv/page invariant violated"
        );
    }
    // Detail sprites (prpd): extra chunks after all faces, in
    // their own tint-bucket chunks so `alpha_test` can never merge
    // with a flat face chunk sharing the material name. A missing
    // game lump yields no chunks; a malformed one is a typed Bsp
    // error. Missing leaves/leaf-faces/planes degrade pairing to
    // the +Z lift / fallback tint.
    let mut sprite_chunks: Vec<MeshChunk> = Vec::new();
    if let Some(detail_props) = bsp.detail_props()? {
        let leaves = bsp.leaves().unwrap_or_default();
        let leaf_faces = bsp.leaf_faces().unwrap_or(&[]);
        let planes = bsp.planes().unwrap_or(&[]);
        let ctx = DetailSpriteContext {
            leaves: &leaves,
            leaf_faces,
            faces,
            vertices,
            edges,
            surfedges: surf_edges,
            planes,
            resolved_texinfos: &resolved_texinfos,
            face_rects: &face_rects,
            atlas: &atlas,
        };
        let material = detail_material_for(&entities);
        sprite_chunks = emit_detail_sprites(&ctx, &detail_props, &material, &mut stats)?;
    }

    // Pair every chunk with its culling metadata (when requested) and
    // breakable-brush owner before the final sort, so the parallel
    // `SceneCull::chunks` / owner vectors stay aligned with
    // `RenderScene::chunks`.
    let mut entries: Vec<(MeshChunk, Option<ChunkCull>, Option<u32>)> = Vec::new();
    if split_for_culling {
        for (key, chunk) in chunks {
            let meta = chunk_meta.remove(&key).unwrap_or_default();
            let meta = meta.build(&chunk.positions);
            let owner = if split_breakable_chunks {
                key.breakable_model.and_then(|m| u32::try_from(m).ok())
            } else {
                None
            };
            entries.push((chunk, Some(meta), owner));
        }
    } else {
        for (key, chunk) in chunks {
            let owner = if split_breakable_chunks {
                key.breakable_model.and_then(|m| u32::try_from(m).ok())
            } else {
                None
            };
            entries.push((chunk, None, owner));
        }
    }
    for chunk in &sprite_chunks {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
    }
    for chunk in sprite_chunks {
        let meta = split_for_culling.then(|| {
            let mut meta = ChunkCull::from_positions(&chunk.positions).always_visible_pvs();
            // Detail sprites are yaw billboards expanded per frame by the
            // renderer (width along camera-right, not fixed world +X): the
            // descriptor quad only spans X, so widen the horizontal AABB by
            // the largest sprite half-width to keep frustum culling safe
            // for any camera yaw.
            if meta.has_bounds {
                let max_half_width = chunk
                    .positions
                    .chunks_exact(4)
                    .map(|q| {
                        let dx = q[1][0] - q[0][0];
                        let dy = q[1][1] - q[0][1];
                        let dz = q[1][2] - q[0][2];
                        ((dx * dx + dy * dy + dz * dz).sqrt() * 0.5).max(0.0)
                    })
                    .filter(|v| v.is_finite())
                    .fold(0.0f32, f32::max);
                meta.bounds_min[1] -= max_half_width;
                meta.bounds_max[1] += max_half_width;
            }
            meta
        });
        entries.push((chunk, meta, None));
    }
    // Overlays (lump 45): translucent chunks after all faces, in
    // lump order. A malformed lump length is a typed Bsp error like
    // every other lump; per-overlay/per-face damage skips locally.
    let overlay_chunks = emit_overlays(
        bsp.overlays()?,
        faces,
        vertices,
        edges,
        surf_edges,
        &resolved_texinfos,
        &face_transforms,
        &sky_face_set,
        &mut stats,
    );
    for chunk in overlay_chunks {
        let meta = split_for_culling
            .then(|| ChunkCull::from_positions(&chunk.positions).always_visible_pvs());
        entries.push((chunk, meta, None));
    }
    // Re-establish the documented (material, page) chunk order with
    // the sprite/overlay chunks included. Tie-breaks keep it
    // deterministic: opaque before water, opaque before
    // translucent (stable sort alone would also preserve the
    // insertion order above).
    entries.sort_by(|(a, _, _), (b, _, _)| {
        a.material
            .cmp(&b.material)
            .then_with(|| a.lightmap_page.cmp(&b.lightmap_page))
            .then_with(|| ChunkSurface::from(a.surface).cmp(&ChunkSurface::from(b.surface)))
            .then_with(|| a.translucent.cmp(&b.translucent))
    });
    let mut chunk_vec: Vec<MeshChunk> = Vec::with_capacity(entries.len());
    let mut cull_chunks: Vec<ChunkCull> = Vec::with_capacity(entries.len());
    let mut chunk_owners: Vec<Option<u32>> = Vec::with_capacity(entries.len());
    for (chunk, meta, owner) in entries {
        chunk_vec.push(chunk);
        chunk_owners.push(owner);
        if let Some(meta) = meta {
            cull_chunks.push(meta);
        }
    }
    debug_assert_eq!(chunk_owners.len(), chunk_vec.len());
    stats.materials = chunk_vec
        .iter()
        .filter_map(|c| c.material.as_deref())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let pages = atlas.into_pages();
    stats.lightmap_pages = pages.len();
    // World lights are parsed now (prop-lighting input) and counted;
    // consuming them needs a RenderScene field (module docs).
    stats.world_lights = bsp.world_lights()?.len();
    let mut sky_chunk_vec: Vec<MeshChunk> = sky_chunks.into_values().collect();
    sky_chunk_vec.sort_by(|a, b| {
        a.material
            .cmp(&b.material)
            .then_with(|| a.lightmap_page.cmp(&b.lightmap_page))
            .then_with(|| ChunkSurface::from(a.surface).cmp(&ChunkSurface::from(b.surface)))
            .then_with(|| a.translucent.cmp(&b.translucent))
    });
    for chunk in &sky_chunk_vec {
        debug_assert_eq!(chunk.uv.len(), chunk.positions.len());
        debug_assert!(
            (chunk.lightmap_page.is_some() && chunk.lm_uv.len() == chunk.positions.len())
                || (chunk.lightmap_page.is_none() && chunk.lm_uv.is_empty()),
            "sky chunk lm_uv/page invariant violated"
        );
    }
    stats.sky_chunks = sky_chunk_vec.len();
    // M7/M7b env state (module docs): fog selection, 2D/3D sky
    // descriptor, sun billboard, tonemap controller, plus
    // presence-only notes (color correction, light environments).
    let _ = note_color_correction(&entities);
    note_light_environments(&entities);
    let cull = if split_for_culling {
        let world = visibility.expect("culling build constructed the visibility world");
        debug_assert_eq!(cull_chunks.len(), chunk_vec.len());
        Some(SceneCull {
            world,
            chunks: cull_chunks,
        })
    } else {
        None
    };
    let animator = lightmap::LightmapStyleAnimator::new(
        if animated_faces.is_empty() {
            Vec::new()
        } else {
            lighting.to_vec()
        },
        animated_faces,
        *style_intensities,
    );
    let scene = RenderScene {
        chunks: chunk_vec,
        lightmap_pages: pages,
        fog: env_fog(&entities),
        fog_volumes: fog_volumes_from_entities(&entities, models),
        underwater_volumes: underwater_volumes_from_bsp(&bsp, &resolved_texinfos),
        sky: sky_desc(&entities, sky_chunk_vec),
        sun: env_sun(&entities),
        tonemap: env_tonemap(&entities),
        ..Default::default()
    };
    Ok((scene, stats, cull, chunk_owners, animator))
}

/// Build local-space render meshes for one brush model (`model "*N"`).
///
/// Used by the gameplay runtime to draw dynamically simulated brush
/// entities (train cars, train doors, hinged turnstile) through the dynamic
/// model pass: positions/normals/UVs/indices/material names are emitted in
/// model-local space (the caller applies the entity's live transform).
/// Lightmaps are not sampled (the dynamic pass shades with ambient + sun);
/// tool/sky faces and displacements are skipped/approximated by the flat
/// base polygon. A malformed/out-of-range model index returns a typed
/// [`WorldError::Geometry`] error rather than panicking.
pub fn build_brush_model_meshes(
    data: &[u8],
    model_index: usize,
) -> Result<Vec<MeshChunk>, WorldError> {
    let bsp = BspFile::parse(data)?;
    let vertices = bsp.vertices()?;
    let edges = bsp.edges()?;
    let surf_edges = bsp.surf_edges()?;
    let faces = bsp.faces()?;
    let models = bsp.models()?;
    let planes = bsp.planes()?;
    let tex_infos = bsp.tex_infos()?;
    let tex_datas = bsp.tex_datas()?;
    let resolved_texinfos = resolve_texinfos(&bsp, tex_infos, tex_datas);
    let Some(model) = models.get(model_index) else {
        return Err(geometry_error(format!(
            "brush model *{model_index} out of range ({} models)",
            models.len()
        )));
    };
    let first = usize::try_from(model.firstface)
        .map_err(|_| geometry_error(format!("model *{model_index} has negative firstface")))?;
    let count = usize::try_from(model.numfaces)
        .map_err(|_| geometry_error(format!("model *{model_index} has negative numfaces")))?;
    let end = first
        .checked_add(count)
        .ok_or_else(|| geometry_error(format!("model *{model_index} face range overflows")))?;
    if end > faces.len() {
        return Err(geometry_error(format!(
            "model *{model_index} face range {first}..{end} exceeds {} faces",
            faces.len()
        )));
    }
    let mut chunks: BTreeMap<String, MeshChunk> = BTreeMap::new();
    for (face_index, face) in faces.iter().enumerate().take(end).skip(first) {
        if face.numedges < 3 {
            continue;
        }
        let numedges = face.numedges as usize;
        let firstedge = usize::try_from(face.firstedge).map_err(|_| {
            geometry_error(format!(
                "model *{model_index} face {face_index} has negative firstedge"
            ))
        })?;
        let edge_end = firstedge.checked_add(numedges).ok_or_else(|| {
            geometry_error(format!(
                "model *{model_index} face {face_index} edge range overflows"
            ))
        })?;
        let Some(face_surfedges) = surf_edges.get(firstedge..edge_end) else {
            continue;
        };
        let mut polygon: Vec<[f32; 3]> = Vec::with_capacity(numedges);
        let mut valid = true;
        for &surfedge in face_surfedges {
            let Some(edge_index) = surfedge.checked_abs() else {
                valid = false;
                break;
            };
            let Some(edge) = edges.get(edge_index as usize) else {
                valid = false;
                break;
            };
            let vertex_index = usize::from(if surfedge >= 0 { edge.v[0] } else { edge.v[1] });
            let Some(vertex) = vertices.get(vertex_index) else {
                valid = false;
                break;
            };
            polygon.push(vertex.position);
        }
        if !valid || polygon.len() < 3 {
            continue;
        }
        let texinfo_index = i32::from(face.texinfo);
        let resolved = usize::try_from(texinfo_index)
            .ok()
            .and_then(|i| resolved_texinfos.get(i));
        let material = resolved.map_or_else(
            || fallback_material_name(texinfo_index),
            |r| r.material.clone(),
        );
        if is_sky_shell(&material, resolved.map_or(0, |r| r.flags)) || is_tool_material(&material) {
            continue;
        }
        let plane_normal = planes
            .get(usize::from(face.planenum))
            .map(|plane| {
                let n = Vec3::from_array(plane.normal);
                let len = n.length();
                if n.is_finite() && len > 1e-6 {
                    if face.side != 0 { -n / len } else { n / len }
                } else {
                    Vec3::Z
                }
            })
            .unwrap_or(Vec3::Z);
        let mut uvs = Vec::with_capacity(polygon.len());
        for &position in &polygon {
            let uv = match resolved {
                Some(r) => vertex_uv(position, r).0,
                None => [0.0, 0.0],
            };
            uvs.push(uv);
        }
        let surface = face_surface_kind(resolved, &material, false);
        let chunk = chunks.entry(material.clone()).or_insert_with(|| MeshChunk {
            positions: Vec::new(),
            uv: Vec::new(),
            indices: Vec::new(),
            color: color_for_material(&material),
            material: Some(material),
            surface,
            ..Default::default()
        });
        let base = chunk.positions.len() as u32;
        chunk.positions.extend_from_slice(&polygon);
        chunk.uv.extend_from_slice(&uvs);
        chunk
            .normals
            .extend(std::iter::repeat_n(plane_normal.to_array(), polygon.len()));
        for i in 1..(polygon.len() as u32 - 1) {
            chunk
                .indices
                .extend_from_slice(&[base, base + i, base + i + 1]);
        }
    }
    Ok(chunks
        .into_values()
        .filter(|c| !c.indices.is_empty())
        .collect())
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

    /// Face record for a displacement face (dispinfo >= 0) with
    /// explicit lightmap fields (offsets as in `face_record_lit`).
    #[allow(clippy::too_many_arguments)]
    fn face_record_disp(
        firstedge: i32,
        numedges: i16,
        texinfo: i16,
        dispinfo: i16,
        styles: [u8; 4],
        lightofs: i32,
        mins: [i32; 2],
        size: [i32; 2],
    ) -> Vec<u8> {
        let mut rec = face_record_lit(firstedge, numedges, texinfo, styles, lightofs, mins, size);
        put_at(&mut rec, 12, &dispinfo.to_le_bytes());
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
                brush_skipped: 0,
                displacement_faces: 0,
                displacement_triangles: 0,
                detail_sprites: 0,
                detail_triangles: 0,
                detail_model_skipped: 0,
                detail_skipped: 0,
                water_faces: 0,
                water_triangles: 0,
                overlays: 0,
                overlay_tris: 0,
                tool_faces_skipped: 0,
                overlay_faces_skipped: 0,
                world_lights: 0,
                sky_faces: 0,
                sky_triangles: 0,
                sky_chunks: 0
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

    /// M8 P38: culling build splits world face chunks by 1024u spatial
    /// cell and returns one metadata entry per chunk; the historical
    /// build_scene_with_stats path keeps one merged material chunk.
    #[test]
    fn culling_build_splits_world_chunks_by_spatial_cell() {
        let quad1 = [
            [0.0f32, 0.0, 0.0],
            [128.0, 0.0, 0.0],
            [128.0, 128.0, 0.0],
            [0.0, 128.0, 0.0],
        ];
        let quad2 = [
            [2048.0f32, 0.0, 0.0],
            [2176.0, 0.0, 0.0],
            [2176.0, 128.0, 0.0],
            [2048.0, 128.0, 0.0],
        ];
        let mut vertices = Vec::new();
        vertices.extend_from_slice(&quad1);
        vertices.extend_from_slice(&quad2);
        let edges = [
            [0u16, 0],
            [0, 1],
            [2, 1],
            [2, 3],
            [0, 3],
            [4, 5],
            [6, 5],
            [6, 7],
            [4, 7],
        ];
        let surfedges = [1, -2, 3, -4, 5, -6, 7, -8];
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record(0, 4, 0), face_record(4, 4, 0)],
            &[(0, 2)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[],
        );
        let (merged, _) = build_scene_with_stats(&bytes).expect("merged build");
        assert_eq!(merged.chunks.len(), 1, "legacy build merges same material");
        let (split, stats, cull) = build_scene_with_culling(&bytes).expect("culling build");
        assert_eq!(stats.triangles, 4);
        assert_eq!(split.chunks.len(), 2, "two cells -> two chunks");
        assert_eq!(cull.chunks.len(), split.chunks.len());
        assert!(split.chunks.iter().all(|chunk| chunk.indices.len() == 6));
        let mut bounds: Vec<[f32; 3]> = cull.chunks.iter().map(|c| c.bounds_min).collect();
        bounds.sort_by(|a, b| a[0].total_cmp(&b[0]));
        assert!(bounds[0][0] < 1.0 && bounds[1][0] > 2047.0, "{bounds:?}");
        // No BSP nodes/LEAFFACES in this synthetic map: faces get no
        // cluster data and are conservatively always-PVS, frustum-tested.
        assert!(
            cull.chunks
                .iter()
                .all(|c| c.pv_always_visible && c.has_bounds)
        );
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
                brush_skipped: 0,
                displacement_faces: 0,
                displacement_triangles: 0,
                detail_sprites: 0,
                detail_triangles: 0,
                detail_model_skipped: 0,
                detail_skipped: 0,
                water_faces: 0,
                water_triangles: 0,
                overlays: 0,
                overlay_tris: 0,
                tool_faces_skipped: 0,
                overlay_faces_skipped: 0,
                world_lights: 0,
                sky_faces: 0,
                sky_triangles: 0,
                sky_chunks: 0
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

    #[test]
    fn tagged_build_isolates_breakable_brush_chunks_and_keeps_other_brush_chunks() {
        let (vertices, edges, _) = quad_parts();
        // Four quads sharing one material: model 0 (world), *1 func_door
        // (non-breakable), *2 func_breakable, *3 func_breakable_surf.
        let mut surfedges = Vec::new();
        let mut face_records = Vec::new();
        for i in 0..4usize {
            surfedges.extend_from_slice(&[1, -2, 3, -4]);
            face_records.push(face_record((i * 4) as i32, 4, 0));
        }
        let entities = entities_bytes(
            "{\n\"classname\" \"worldspawn\"\n}\n\
             {\n\"classname\" \"func_door\"\n\"model\" \"*1\"\n}\n\
             {\n\"classname\" \"func_breakable\"\n\"model\" \"*2\"\n}\n\
             {\n\"classname\" \"func_breakable_surf\"\n\"model\" \"*3\"\n}\n",
        );
        let models = &[(0, 1), (1, 1), (2, 1), (3, 1)];
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &face_records,
            models,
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

        // Legacy build keeps the historical single merged chunk + total
        // triangle count; non-breakable brushes are untouched by the split.
        let (legacy, legacy_stats) = build_scene_with_stats(&bytes).expect("legacy scene");
        assert_eq!(legacy_stats.triangles, 8);
        assert_eq!(legacy.chunks.len(), 1);
        assert_eq!(legacy.chunks[0].positions.len(), 16);

        let (scene, stats, owners) =
            build_scene_with_stats_excluding_with_breakable_chunks(&bytes, &HashSet::new())
                .expect("tagged scene");
        assert_eq!(stats.triangles, legacy_stats.triangles);
        assert_eq!(owners.len(), scene.chunks.len());
        assert_eq!(scene.chunks.len(), 3, "world+door, *2 and *3 split apart");
        // World + func_door share an untagged chunk (4 + 4 vertices), while
        // each breakable model owns a dedicated single-quad chunk.
        let mut untagged_vertices = 0usize;
        let mut owner_models = Vec::new();
        for (chunk, owner) in scene.chunks.iter().zip(owners.iter()) {
            assert_eq!(chunk.uv.len(), chunk.positions.len());
            match owner {
                None => untagged_vertices += chunk.positions.len(),
                Some(model) => {
                    owner_models.push(*model);
                    assert_eq!(chunk.positions.len(), 4);
                    assert_eq!(chunk.indices.len(), 6);
                }
            }
        }
        assert_eq!(untagged_vertices, 8, "world + func_door stay together");
        owner_models.sort_unstable();
        assert_eq!(owner_models, vec![2, 3]);
        assert!(stats.brush_models == legacy_stats.brush_models);
        assert!(stats.brush_triangles == legacy_stats.brush_triangles);

        // Culling build keeps owner/cull metadata parallel to the chunks.
        let (scene, stats, cull, owners) =
            build_scene_with_culling_excluding_with_breakable_chunks(&bytes, &HashSet::new())
                .expect("tagged culling scene");
        assert_eq!(stats.triangles, legacy_stats.triangles);
        assert_eq!(scene.chunks.len(), 3);
        assert_eq!(owners.len(), scene.chunks.len());
        assert_eq!(cull.chunks.len(), scene.chunks.len());
        assert_eq!(owners.iter().filter(|owner| owner.is_some()).count(), 2);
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
        // 2x2 luxels, row-major (s fastest), RGBM-packed (scale 6):
        //   (0,0) exp 0:  [255,0,0,0]   -> linear (1,0,0)      -> [252,0,0,43]
        //   (1,0) exp -1: [0,255,0,255] -> linear (0,0.5,0)    -> [0,246,0,22]
        //   (0,1) exp +1: [0,0,128,1]   -> linear (0,0,1.004)  -> saturates to 1.0 [0,0,252,43]
        //   (1,1) exp 0:  [128,64,32,0] -> linear (.502,.251,.125) -> [247,123,61,22]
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
        assert_eq!(page_pixel(page, 0, 0), [252, 0, 0, 43]);
        assert_eq!(page_pixel(page, 1, 0), [0, 246, 0, 22]);
        assert_eq!(page_pixel(page, 0, 1), [0, 0, 253, 43]);
        assert_eq!(page_pixel(page, 1, 1), [247, 123, 61, 22]);
        // Decoded linear values approximate the original luxels.
        let lin = |p: [u8; 4]| lightmap::unpack_rgbm(p);
        assert!(lin(page_pixel(page, 0, 0))[0] > 0.99);
        assert!((lin(page_pixel(page, 1, 0))[1] - 0.5).abs() < 0.01);
        assert!(lin(page_pixel(page, 0, 1))[2] > 0.99);
        // 1-luxel padding after the rect (right and below) is
        // edge-replicated, so edge filtering blends the face's own
        // edge colour, never black padding or a neighbour rect.
        assert_eq!(page_pixel(page, 2, 0), [0, 246, 0, 22]);
        assert_eq!(page_pixel(page, 0, 2), [0, 0, 253, 43]);
        assert_eq!(page_pixel(page, 2, 2), [247, 123, 61, 22]);
        assert_eq!(page_pixel(page, 3, 0), [0, 0, 0, 0]);
    }

    #[test]
    fn hdr_lump_preferred_over_ldr_with_ldr_fallback() {
        // Production policy (P1): HDR (lump 53) first, matching noclip
        // (`BSPFile.ts:1123`); LDR (lump 8) only as fallback.
        let ldr = [255u8, 0, 0, 0].repeat(4);
        let hdr = [0u8, 255, 0, 0].repeat(4);
        let bytes = lit_quad_bytes(&[
            (asset_bsp::LUMP_LIGHTING, ldr.clone()),
            (asset_bsp::LUMP_LIGHTING_HDR, hdr.clone()),
        ]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(stats.luxels, 4);
        assert_eq!(
            page_pixel(&scene.lightmap_pages[0], 0, 0),
            [0, 252, 0, 43],
            "HDR lump wins over LDR"
        );

        // HDR absent/empty -> LDR block is used.
        let bytes = lit_quad_bytes(&[(asset_bsp::LUMP_LIGHTING, ldr)]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.lightmap_pages, 1);
        assert_eq!(page_pixel(&scene.lightmap_pages[0], 0, 0), [252, 0, 0, 43]);
    }

    #[test]
    fn hdr_luxel_range_and_all_styles_accumulate() {
        // HDR luxel with exp +1 (linear > 1) plus a second style block:
        // style 0 = 128 * 2^1 / 255 ≈ 1.004, style 37 = 255 * 2^0 / 255 = 1.0;
        // default intensities sum to ≈ 2.004, which RGBM must preserve
        // beyond 1.0 (old decode/pack clamped to 1 and read style 0 only).
        let lighting = [
            128, 0, 0, 1, // style 0: linear R ≈ 1.004
            0, 0, 255, 0, // style 37: linear B = 1.0
        ];
        let (vertices, edges, surfedges) = quad_parts();
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_lit(
                0,
                4,
                0,
                [0, 37, 255, 255],
                0,
                [0, 0],
                [0, 0],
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
            &[(asset_bsp::LUMP_LIGHTING_HDR, lighting.to_vec())],
        );
        let (scene, _) = build_scene_with_stats(&bytes).expect("builds");
        let px = page_pixel(&scene.lightmap_pages[0], 0, 0);
        let lin = lightmap::unpack_rgbm(px);
        assert!(
            lin[0] > 0.95 && lin[2] > 0.95,
            "both styles must accumulate: {lin:?} (packed {px:?})"
        );

        // Explicit style intensities: style 37 at 0.25 keeps B ≈ 0.25
        // while style 0 stays at 1.0; scaling both to 2 doubles R.
        let mut styles = lightmap::default_style_intensities();
        styles[37] = 0.25;
        let (scene, _) = build_scene_with_stats_and_style_intensities(&bytes, &styles)
            .expect("builds with styles");
        let lin = lightmap::unpack_rgbm(page_pixel(&scene.lightmap_pages[0], 0, 0));
        assert!((lin[0] - 1.004).abs() < 0.03, "R {lin:?}");
        assert!((lin[2] - 0.25).abs() < 0.03, "B {lin:?}");
        styles[0] = 2.0;
        styles[37] = 0.0;
        let (scene, _) = build_scene_with_stats_and_style_intensities(&bytes, &styles)
            .expect("builds with styles");
        let lin = lightmap::unpack_rgbm(page_pixel(&scene.lightmap_pages[0], 0, 0));
        assert!(
            (lin[0] - 2.008).abs() < 0.05,
            "style 0 x2 must preserve HDR range: {lin:?}"
        );
        assert!(lin[2] < 0.01, "style 37 off: {lin:?}");
    }

    #[test]
    fn bumplight_style_stride_skips_basis_slices() {
        // SURF_BUMPLIGHT (0x800) face: each style has four slices.
        // style 0 primary = red; its 3 basis slices are green poison;
        // style 37 primary = blue. Only primary slices may be packed.
        let lighting = [
            255, 0, 0, 0, // style 0 slice 0 (primary): red
            0, 255, 0, 0, // style 0 slice 1
            0, 255, 0, 0, 0, 255, 0, 0, 0, 0, 255, 0, // style 37 slice 0 (primary): blue
            0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0,
        ];
        let (vertices, edges, surfedges) = quad_parts();
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_lit(
                0,
                4,
                0,
                [0, 37, 255, 255],
                0,
                [0, 0],
                [0, 0],
            )],
            &[(0, 1)],
            &[texinfo_record_lm(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [1.0 / 64.0, 0.0, 0.0, 1.0],
                [0.0, 1.0 / 64.0, 0.0, 1.0],
                0x800,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/LIT"],
            &[(asset_bsp::LUMP_LIGHTING_HDR, lighting.to_vec())],
        );
        let (scene, _) = build_scene_with_stats(&bytes).expect("bumplight face builds");
        let lin = lightmap::unpack_rgbm(page_pixel(&scene.lightmap_pages[0], 0, 0));
        assert!(lin[0] > 0.95, "red primary slice: {lin:?}");
        assert!(lin[2] > 0.95, "blue style 37 primary slice: {lin:?}");
        assert!(lin[1] < 0.02, "basis slices must not leak: {lin:?}");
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

    // ---------- displacements + detail sprites (M6 synthetic) ----------

    /// 176-byte ddispinfo record with the given power/starts/startPos.
    fn dispinfo_record(
        power: i32,
        vert_start: i32,
        tri_start: i32,
        start_position: [f32; 3],
    ) -> Vec<u8> {
        let mut rec = vec![0u8; 176];
        for (i, c) in start_position.iter().enumerate() {
            put_at(&mut rec, i * 4, &c.to_le_bytes());
        }
        put_at(&mut rec, 12, &vert_start.to_le_bytes());
        put_at(&mut rec, 16, &tri_start.to_le_bytes());
        put_at(&mut rec, 20, &power.to_le_bytes());
        rec
    }

    /// `n` disp verts: vector (0,0,1), dist = index (so grid z is
    /// known exactly), alpha 0.
    fn disp_verts_bytes(n: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(n * 20);
        for i in 0..n {
            for c in [0.0f32, 0.0, 1.0] {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
            bytes.extend_from_slice(&0.0f32.to_le_bytes());
        }
        bytes
    }

    fn disp_tri_tags_bytes(tags: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(tags.len() * 2);
        for t in tags {
            bytes.extend_from_slice(&t.to_le_bytes());
        }
        bytes
    }

    /// One-quad BSP whose sole face is displacement `face_dispinfo`
    /// (unlit), with one dispinfo record and `n_verts` disp verts /
    /// optional lump-48 tags as extra lumps.
    #[allow(clippy::too_many_arguments)]
    fn disp_bsp(
        power: i32,
        face_dispinfo: i16,
        vert_start: i32,
        tri_start: i32,
        start_position: [f32; 3],
        tags: Option<Vec<u16>>,
    ) -> Vec<u8> {
        let (vertices, edges, surfedges) = quad_parts();
        let mut extra: Vec<(usize, Vec<u8>)> = vec![
            (
                asset_bsp::LUMP_DISPINFO,
                dispinfo_record(power, vert_start, tri_start, start_position),
            ),
            (asset_bsp::LUMP_DISP_VERTS, disp_verts_bytes(25)),
        ];
        if let Some(tags) = tags {
            extra.push((asset_bsp::LUMP_DISP_TRIS, disp_tri_tags_bytes(&tags)));
        }
        make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_disp(
                0,
                4,
                0,
                face_dispinfo,
                [0, 255, 255, 255],
                -1,
                [0, 0],
                [0, 0],
            )],
            &[(0, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &extra,
        )
    }

    #[test]
    fn synthetic_power2_displacement_exact_grid_and_indices() {
        // Quad corners (surfedge order): c0(0,0) c1(128,0) c2(128,128)
        // c3(0,128). startPosition = c2, so the rotated ring is
        // [c2, c3, c0, c1]: grid row 0 runs c2->c3 (y=128, x 128->0),
        // last row runs c1->c0 (y=0). Disp vert i lifts z by i.
        let bytes = disp_bsp(2, 0, 0, 0, [128.0, 128.0, 0.0], None);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("disp quad builds");
        assert_eq!(stats.faces, 1);
        assert_eq!(stats.displacement_faces, 1);
        assert_eq!(stats.displacement_triangles, 32);
        assert_eq!(stats.triangles, 32, "flat base face must not be emitted");
        assert_eq!(stats.materials, 1);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions.len(), 25, "5x5 grid, no flat quad appended");
        // Independent expected grid.
        let rotated = [
            [128.0, 128.0, 0.0],
            [0.0, 128.0, 0.0],
            [0.0, 0.0, 0.0],
            [128.0, 0.0, 0.0],
        ];
        let mut expected = Vec::new();
        for y in 0..5 {
            let ty = y as f32 / 4.0;
            let left = lerp3(rotated[0], rotated[1], ty);
            let right = lerp3(rotated[3], rotated[2], ty);
            for x in 0..5 {
                let base = lerp3(left, right, x as f32 / 4.0);
                expected.push([base[0], base[1], (y * 5 + x) as f32]);
            }
        }
        assert_eq!(chunk.positions, expected);
        // Spot-check corners exactly: grid (0,0)=c2+(z0), (4,4)=c0+z24.
        assert_eq!(chunk.positions[0], [128.0, 128.0, 0.0]);
        assert_eq!(chunk.positions[24], [0.0, 0.0, 24.0]);
        // SDK alternating diagonal: quad0 ndx0 even BLtoTR
        // (0,5,6)(0,6,1); quad1 ndx1 odd TLtoBR (1,6,2)(2,6,7);
        // quad(0,1) ndx5 odd (5,10,6)(6,10,11).
        assert_eq!(chunk.indices.len(), 96);
        assert_eq!(&chunk.indices[0..6], &[0, 5, 6, 0, 6, 1][..]);
        assert_eq!(&chunk.indices[6..12], &[1, 6, 2, 2, 6, 7][..]);
        assert_eq!(&chunk.indices[24..30], &[5, 10, 6, 6, 10, 11][..]);
        // UVs from pre-displacement base points (texinfo 0.25 scale,
        // texdata 64x128): first vert base c2 -> (32/64, 32/128);
        // last vert base c0 -> (0,0) despite z=24 displacement.
        assert_eq!(chunk.uv.len(), 25);
        assert_eq!(chunk.uv[0], [0.5, 0.25]);
        assert_eq!(chunk.uv[24], [0.0, 0.0]);
        assert_eq!(stats.uv_missing, 0);
        assert_eq!(chunk.lightmap_page, None);
        assert!(chunk.lm_uv.is_empty());
    }

    #[test]
    fn synthetic_displacement_remove_tag_skips_one_triangle() {
        // Lump 48 present: tag 0 = REMOVE (32) drops the first
        // triangle only; the other 31 tris keep walk order.
        let mut tags = vec![0u16; 32];
        tags[0] = asset_bsp::DISPTRI_TAG_REMOVE;
        let bytes = disp_bsp(2, 0, 0, 0, [0.0, 0.0, 0.0], Some(tags));
        let (scene, stats) = build_scene_with_stats(&bytes).expect("builds");
        assert_eq!(stats.displacement_triangles, 31);
        assert_eq!(stats.triangles, 31);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.indices.len(), 93);
        assert_eq!(&chunk.indices[0..3], &[0, 6, 1][..], "first kept tri");
    }

    #[test]
    fn synthetic_displacement_malformed_is_typed_error_not_panic() {
        // power 0 and 5 are outside the shipped 2..=4 range.
        for power in [0, 5] {
            let bytes = disp_bsp(power, 0, 0, 0, [0.0, 0.0, 0.0], None);
            match build_scene(&bytes) {
                Err(WorldError::Geometry(msg)) => {
                    assert!(msg.contains(&format!("power {power}")), "{msg}");
                }
                other => panic!("power {power}: expected Geometry error, got {other:?}"),
            }
        }
        // Face references dispinfo 5; only dispinfo 0 exists.
        let bytes = disp_bsp(2, 5, 0, 0, [0.0, 0.0, 0.0], None);
        match build_scene(&bytes) {
            Err(WorldError::Geometry(msg)) => {
                assert!(msg.contains("dispinfo 5 out of range"), "{msg}");
            }
            other => panic!("expected Geometry error, got {other:?}"),
        }
        // Disp vert start 20 + 25 verts runs past the 25-vert lump.
        let bytes = disp_bsp(2, 0, 20, 0, [0.0, 0.0, 0.0], None);
        match build_scene(&bytes) {
            Err(WorldError::Geometry(msg)) => {
                assert!(msg.contains("disp verts 20..45"), "{msg}");
            }
            other => panic!("expected Geometry error, got {other:?}"),
        }
        // Negative vert start.
        let bytes = disp_bsp(2, 0, -1, 0, [0.0, 0.0, 0.0], None);
        assert!(matches!(build_scene(&bytes), Err(WorldError::Geometry(_))));
        // Tri start 30 + 32 tags runs past a present 32-tag lump 48.
        let bytes = disp_bsp(2, 0, 0, 30, [0.0, 0.0, 0.0], Some(vec![0u16; 32]));
        match build_scene(&bytes) {
            Err(WorldError::Geometry(msg)) => {
                assert!(msg.contains("disp tris 30..62"), "{msg}");
            }
            other => panic!("expected Geometry error, got {other:?}"),
        }
    }

    #[test]
    fn synthetic_lit_displacement_lm_uv_uses_grid_fractions() {
        // Lit p2 disp: stored LM size [4,4] (5x5 luxels). Grid
        // fractions map tx*4+0.5 / ty*4+0.5 into the packed rect at
        // the origin; texinfo lm axes (identity here) must not move
        // the result (offsets/mins differ from the flat formula).
        let (vertices, edges, surfedges) = quad_parts();
        let lighting = vec![128u8; 5 * 5 * 4];
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_disp(
                0,
                4,
                0,
                0,
                [0, 255, 255, 255],
                0,
                [7, 9],
                [4, 4],
            )],
            &[(0, 1)],
            &[texinfo_record_lm(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[
                (asset_bsp::LUMP_LIGHTING, lighting),
                (
                    asset_bsp::LUMP_DISPINFO,
                    dispinfo_record(2, 0, 0, [0.0, 0.0, 0.0]),
                ),
                (asset_bsp::LUMP_DISP_VERTS, disp_verts_bytes(25)),
            ],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("lit disp builds");
        assert_eq!(stats.luxels, 25);
        assert_eq!(stats.lm_missing, 0);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.lightmap_page, Some(0));
        assert_eq!(chunk.lm_uv.len(), 25);
        let p = 1024.0f32;
        assert_eq!(chunk.lm_uv[0], [0.5 / p, 0.5 / p], "grid (0,0)");
        // Grid (x=2,y=1) -> index 7, fractions (0.5, 0.25).
        assert_eq!(chunk.lm_uv[7], [2.5 / p, 1.5 / p]);
        assert_eq!(chunk.lm_uv[24], [4.5 / p, 4.5 / p], "grid (4,4)");
    }

    /// 52-byte prpd record (offsets per docs/FORMATS.md §6A.3).
    fn detail_prop_record(
        origin: [f32; 3],
        dict_index: u16,
        detail_type: u8,
        scale: f32,
    ) -> Vec<u8> {
        let mut rec = Vec::with_capacity(52);
        for c in origin {
            rec.extend_from_slice(&c.to_le_bytes());
        }
        for c in [0.0f32; 3] {
            rec.extend_from_slice(&c.to_le_bytes()); // angles (ignored)
        }
        rec.extend_from_slice(&dict_index.to_le_bytes());
        rec.extend_from_slice(&1u16.to_le_bytes()); // leaf
        rec.extend_from_slice(&[255, 255, 255, 0]); // lighting
        rec.extend_from_slice(&0i32.to_le_bytes()); // lightStyles
        rec.extend_from_slice(&[0u8; 5]); // styleCount/sway/shapeAngle/shapeSize/orientation
        rec.extend_from_slice(&[0u8; 3]); // pad
        rec.push(detail_type);
        rec.extend_from_slice(&[0u8; 3]); // pad
        rec.extend_from_slice(&scale.to_le_bytes());
        assert_eq!(rec.len(), 52);
        rec
    }

    /// BSP with one flat quad face plus a `prpd` game lump holding
    /// two sprite-dict entries and three records (2 sprites at
    /// scales 2 and 1, 1 model-type). Worldspawn detailmaterial is
    /// mixed-case to exercise normalization.
    fn detail_sprite_bsp() -> Vec<u8> {
        let (vertices, edges, surfedges) = quad_parts();
        let entities = entities_bytes(
            "{\n\"classname\" \"worldspawn\"\n\"detailmaterial\" \"Detail/DetailSprites\"\n}\n",
        );
        // prpd payload: 0 models, 2 sprites, 3 records.
        let mut prpd = Vec::new();
        prpd.extend_from_slice(&0u32.to_le_bytes());
        prpd.extend_from_slice(&2u32.to_le_bytes());
        for v in [-8.0f32, 16.0, 8.0, 0.0, 0.0, 0.0, 0.5, 0.5] {
            prpd.extend_from_slice(&v.to_le_bytes());
        }
        for v in [-4.0f32, 8.0, 4.0, 0.0, 0.5, 0.5, 1.0, 1.0] {
            prpd.extend_from_slice(&v.to_le_bytes());
        }
        prpd.extend_from_slice(&3u32.to_le_bytes());
        prpd.extend_from_slice(&detail_prop_record([10.0, 20.0, 30.0], 0, 1, 2.0));
        prpd.extend_from_slice(&detail_prop_record([100.0, 0.0, 0.0], 1, 1, 1.0));
        prpd.extend_from_slice(&detail_prop_record([0.0, 0.0, 0.0], 0, 0, 1.0));
        // Vertex/edge/... blobs (same shapes as make_bsp_core).
        let mut vertex_bytes = Vec::new();
        for v in &vertices {
            for c in v {
                vertex_bytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut edge_bytes = Vec::new();
        for e in &edges {
            for idx in e {
                edge_bytes.extend_from_slice(&idx.to_le_bytes());
            }
        }
        let mut surfedge_bytes = Vec::new();
        for s in &surfedges {
            surfedge_bytes.extend_from_slice(&s.to_le_bytes());
        }
        let texinfo_bytes = texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0);
        let texdata_bytes = texdata_record(0, 64, 128);
        let face_bytes = face_record(0, 4, 0);
        let model_bytes = model_record(0, 1);
        let (string_data, string_table) = string_lumps(&["DEV/DEFAULT"]);

        // Assemble in a fixed lump order; the game-lump entry's
        // fileofs is absolute, computed from the prefix lengths.
        let mut lumps: Vec<(usize, Vec<u8>)> = vec![
            (asset_bsp::LUMP_ENTITIES, entities),
            (asset_bsp::LUMP_VERTEXES, vertex_bytes),
            (asset_bsp::LUMP_TEXINFO, texinfo_bytes),
            (asset_bsp::LUMP_TEXDATA, texdata_bytes),
            (asset_bsp::LUMP_FACES, face_bytes),
            (asset_bsp::LUMP_EDGES, edge_bytes),
            (asset_bsp::LUMP_SURFEDGES, surfedge_bytes),
            (asset_bsp::LUMP_MODELS, model_bytes),
        ];
        let game_offset = HEADER_SIZE + lumps.iter().map(|(_, b)| b.len()).sum::<usize>();
        let prpd_offset = game_offset + 4 + 16;
        let mut game_bytes = Vec::new();
        game_bytes.extend_from_slice(&1i32.to_le_bytes());
        game_bytes.extend_from_slice(b"prpd");
        game_bytes.extend_from_slice(&0u16.to_le_bytes());
        game_bytes.extend_from_slice(&4u16.to_le_bytes());
        game_bytes.extend_from_slice(&(prpd_offset as i32).to_le_bytes());
        game_bytes.extend_from_slice(&(prpd.len() as i32).to_le_bytes());
        game_bytes.extend_from_slice(&prpd);
        lumps.push((asset_bsp::LUMP_GAME_LUMP, game_bytes));
        lumps.push((asset_bsp::LUMP_TEXDATA_STRING_TABLE, string_table));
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

    #[test]
    fn synthetic_two_detail_sprites_exact_quads_uvs_and_skip_count() {
        let bytes = detail_sprite_bsp();
        let (scene, stats) = build_scene_with_stats(&bytes).expect("sprite bsp builds");
        assert_eq!(stats.detail_sprites, 2);
        assert_eq!(stats.detail_triangles, 4);
        assert_eq!(stats.detail_model_skipped, 1, "one type-0 record");
        assert_eq!(stats.detail_skipped, 1);
        assert_eq!(stats.triangles, 2 + 4, "flat quad + 2 sprite quads");
        assert_eq!(stats.materials, 2);
        assert_eq!(scene.chunks.len(), 2);
        let chunk = scene
            .chunks
            .iter()
            .find(|c| c.material.as_deref() == Some("detail/detailsprites"))
            .expect("detail sprite chunk");
        assert_eq!(chunk.alpha_test, Some(0.5));
        assert_eq!(chunk.surface, SurfaceKind::Sprite, "billboard chunks");
        assert_eq!(chunk.lightmap_page, None);
        assert!(chunk.lm_uv.is_empty());
        assert_eq!(chunk.positions.len(), 8);
        assert_eq!(chunk.indices.len(), 12);
        // Sprite 0: hw=8, h=16, scale 2 at (10,20,30). The emitted
        // positions are the canonical static descriptor quad (`BL, BR, TR,
        // TL`: width along +X, height along +Z from the planted base) that
        // `engine-render` converts into a per-frame camera-facing vertical
        // billboard (`billboards.rs`); `anchor` is derived as `(BL+BR)/2`,
        // `half_width = |BR-BL|/2`, `height = |TL-BL|`. Sprite 1: hw=4,
        // h=8, scale 1 at (100,0,0). This BSP has no leaves/planes, so
        // pairing falls back to the +Z lift (+0.5) and the mid-grey tint
        // bucket (centre 4.5/8 per channel).
        assert_eq!(
            chunk.positions,
            vec![
                [-6.0, 20.0, 30.5],
                [26.0, 20.0, 30.5],
                [26.0, 20.0, 62.5],
                [-6.0, 20.0, 62.5],
                [96.0, 0.0, 0.5],
                [104.0, 0.0, 0.5],
                [104.0, 0.0, 8.5],
                [96.0, 0.0, 8.5],
            ]
        );
        assert_eq!(
            chunk.tint,
            Some([0.5625, 0.5625, 0.5625]),
            "unpaired sprites tint mid-grey bucket in `tint`, never forced white"
        );
        assert_eq!(
            chunk.color,
            color_for_material("detail/detailsprites"),
            "`color` stays the per-material debug colour"
        );
        assert!(
            chunk.vertex_light.is_empty(),
            "sprites carry no per-vertex light"
        );
        assert_eq!(
            chunk.uv,
            vec![
                [0.0, 0.5],
                [0.5, 0.5],
                [0.5, 0.0],
                [0.0, 0.0],
                [0.5, 1.0],
                [1.0, 1.0],
                [1.0, 0.5],
                [0.5, 0.5],
            ]
        );
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]);
        // The flat face chunk is unaffected.
        let flat = scene
            .chunks
            .iter()
            .find(|c| c.material.as_deref() == Some("dev/default"))
            .expect("flat chunk");
        assert_eq!(flat.positions.len(), 4);
        assert_eq!(flat.alpha_test, None);
        assert_eq!(flat.surface, SurfaceKind::Opaque, "flat faces stay opaque");
    }

    #[test]
    fn detail_material_defaults_without_worldspawn_key() {
        assert_eq!(detail_material_for(&[]), "detail/detailsprites");
        let entities = vec![EntityEntry {
            fields: asset_kv::KvObject {
                entries: vec![(
                    "classname".to_string(),
                    asset_kv::KvValue::Str("info_player_start".to_string()),
                )],
            },
        }];
        assert_eq!(detail_material_for(&entities), "detail/detailsprites");
    }

    // ---------- sky / fog / water / overlays (M7 synthetic) ----------

    /// 352-byte `doverlay_t` record (offsets `docs/FORMATS.md` §2.12).
    #[allow(clippy::too_many_arguments)]
    fn overlay_record(
        texinfo: i16,
        faces: &[i32],
        fl_u: [f32; 2],
        fl_v: [f32; 2],
        uv_points: [[f32; 3]; 4],
        origin: [f32; 3],
        normal: [f32; 3],
    ) -> Vec<u8> {
        let mut rec = vec![0u8; 352];
        put_at(&mut rec, 0, &0i32.to_le_bytes()); // nId
        put_at(&mut rec, 4, &texinfo.to_le_bytes());
        put_at(&mut rec, 6, &(faces.len() as u16 & 0x3fff).to_le_bytes());
        for (i, f) in faces.iter().enumerate() {
            put_at(&mut rec, 8 + i * 4, &f.to_le_bytes());
        }
        put_at(&mut rec, 264, &fl_u[0].to_le_bytes());
        put_at(&mut rec, 268, &fl_u[1].to_le_bytes());
        put_at(&mut rec, 272, &fl_v[0].to_le_bytes());
        put_at(&mut rec, 276, &fl_v[1].to_le_bytes());
        for (k, p) in uv_points.iter().enumerate() {
            for (c, v) in p.iter().enumerate() {
                put_at(&mut rec, 280 + k * 12 + c * 4, &v.to_le_bytes());
            }
        }
        for (c, v) in origin.iter().enumerate() {
            put_at(&mut rec, 328 + c * 4, &v.to_le_bytes());
        }
        for (c, v) in normal.iter().enumerate() {
            put_at(&mut rec, 340 + c * 4, &v.to_le_bytes());
        }
        rec
    }

    /// Quad-face BSP (the `quad_parts` square per face) with an
    /// entity lump and optional overlay records, for M7 tests.
    #[allow(clippy::too_many_arguments)]
    fn m7_test_bsp(
        faces: &[(i32, i16, i16)],
        models: &[(i32, i32)],
        texinfo_records: &[Vec<u8>],
        texdata_records: &[Vec<u8>],
        names: &[&str],
        entities: &str,
        overlays: &[Vec<u8>],
    ) -> Vec<u8> {
        let (vertices, edges, _) = quad_parts();
        let mut surfedges = Vec::new();
        let mut face_records = Vec::new();
        for &(firstedge, numedges, texinfo) in faces {
            surfedges.extend_from_slice(&[1, -2, 3, -4]);
            face_records.push(face_record(firstedge, numedges, texinfo));
        }
        let mut extra = vec![(asset_bsp::LUMP_ENTITIES, entities_bytes(entities))];
        if !overlays.is_empty() {
            extra.push((asset_bsp::LUMP_OVERLAYS, overlays.concat()));
        }
        make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &face_records,
            models,
            texinfo_records,
            texdata_records,
            names,
            &extra,
        )
    }

    /// Single-quad BSP with the baseline texinfo and the given
    /// entity text (fog/sky tests).
    fn env_quad_bsp(entities: &str) -> (RenderScene, WorldStats) {
        let bytes = m7_test_bsp(
            &[(0, 4, 0)],
            &[(0, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            entities,
            &[],
        );
        build_scene_with_stats(&bytes).expect("env quad builds")
    }

    fn fog_entity(c: &str) -> String {
        format!("{{\n\"classname\" \"env_fog_controller\"\n{c}}}\n")
    }

    #[test]
    fn fog_selection_and_defaults_match_noclip() {
        let plain = fog_entity(
            "\"spawnflags\" \"0\"\n\"fogenable\" \"1\"\n\
                        \"fogcolor\" \"255 0 0\"\n\"fogstart\" \"100\"\n\
                        \"fogend\" \"2000\"\n\"fogmaxdensity\" \"0.5\"\n",
        );
        // Master: enabled, no fogmaxdensity (defaults 1.0).
        let master = fog_entity(
            "\"spawnflags\" \"1\"\n\"fogenable\" \"1\"\n\
             \"fogcolor\" \"0 128 255\"\n\
             \"fogstart\" \"512\"\n\"fogend\" \"4096\"\n",
        );
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";

        // Master wins over an earlier plain enabled controller.
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{plain}{master}"));
        let fog = scene.fog.expect("master fog selected");
        assert!(fog.enabled, "fogenable=1 enables fog");
        assert!((fog.color[0] - 0.0).abs() < 1e-6, "color {:?}", fog.color);
        assert!(
            (fog.color[1] - 128.0 / 255.0).abs() < 1e-6,
            "color {:?}",
            fog.color
        );
        assert!((fog.color[2] - 1.0).abs() < 1e-6, "color {:?}", fog.color);
        assert_eq!(fog.start, 512.0);
        assert_eq!(fog.end, 4096.0);
        assert_eq!(fog.max_density, 1.0, "missing fogmaxdensity defaults to 1");

        // No master: the *first* controller wins even when disabled
        // (noclip selects by entity order and encodes disabled as
        // maxdensity 0; the renderer treats enabled=false the same way).
        let disabled = fog_entity(
            "\"fogenable\" \"0\"\n\"fogcolor\" \"0 0 0\"\n\
             \"fogstart\" \"1\"\n\"fogend\" \"2\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{disabled}{plain}"));
        let fog = scene.fog.expect("first controller selected");
        assert!(!fog.enabled, "disabled first controller disables fog");
        assert_eq!(fog.start, 1.0);
        assert_eq!(fog.end, 2.0);

        // First controller enabled, no master: plain wins.
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{plain}"));
        let fog = scene.fog.expect("plain fog selected");
        assert!(fog.enabled);
        assert_eq!(fog.start, 100.0);
        assert_eq!(fog.end, 2000.0);
        assert_eq!(fog.max_density, 0.5);
        assert!((fog.color[0] - 1.0).abs() < 1e-6, "color {:?}", fog.color);

        // Missing fogenable is disabled (noclip `!!Number(undefined)`).
        let missing_enable = fog_entity(
            "\"spawnflags\" \"0\"\n\"fogcolor\" \"0 0 0\"\n\
             \"fogstart\" \"3\"\n\"fogend\" \"4\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{missing_enable}"));
        let fog = scene.fog.expect("controller still selected");
        assert!(!fog.enabled, "missing fogenable means disabled");
        assert_eq!(fog.start, 3.0);

        // Disabled master still wins, carrying enabled=false.
        let dead_master = fog_entity(
            "\"spawnflags\" \"1\"\n\"fogenable\" \"0\"\n\
             \"fogcolor\" \"9 9 9\"\n\"fogstart\" \"7\"\n\"fogend\" \"8\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{plain}{dead_master}"));
        let fog = scene.fog.expect("disabled master selected");
        assert!(!fog.enabled, "master fogenable=0 lands in enabled");
        assert_eq!(fog.start, 7.0);

        // No controllers at all: None.
        let (scene, _) = env_quad_bsp(worldspawn);
        assert!(scene.fog.is_none(), "no controllers -> None");
    }

    #[test]
    fn fog_color_scales_255_form_and_passes_unit_form() {
        let with_color = |raw: &str| {
            vec![EntityEntry {
                fields: asset_kv::KvObject {
                    entries: vec![(
                        "fogcolor".to_string(),
                        asset_kv::KvValue::Str(raw.to_string()),
                    )],
                },
            }]
        };
        let c = fog_color(&with_color("255 206 139")[0]);
        assert!((c[0] - 1.0).abs() < 1e-6, "{c:?}");
        assert!((c[1] - 206.0 / 255.0).abs() < 1e-6, "{c:?}");
        assert!((c[2] - 139.0 / 255.0).abs() < 1e-6, "{c:?}");
        assert_eq!(fog_color(&with_color("0.25 0.5 1")[0]), [0.25, 0.5, 1.0]);
        assert_eq!(fog_color(&with_color("0 0 0")[0]), [0.0, 0.0, 0.0]);
        assert_eq!(fog_color(&with_color("")[0]), [1.0, 1.0, 1.0]);
    }

    #[test]
    fn sky_desc_from_worldspawn_skyname_and_sky_camera() {
        // skyname with _hdr suffix + sky_camera: scale 1/16.
        let entities = "{\n\"classname\" \"worldspawn\"\n\
                        \"skyname\" \"sky_day01_01_hdr\"\n}\n\
                        {\n\"classname\" \"sky_camera\"\n\
                        \"origin\" \"100 200 300\"\n\"scale\" \"16\"\n}\n";
        let (scene, _) = env_quad_bsp(entities);
        let sky = scene.sky.expect("sky desc present");
        assert_eq!(sky.material_base, "sky_day01_01", "_hdr suffix stripped");
        assert_eq!(sky.faces, [None; 6], "faces left for the asset layer");
        assert!((sky.scale - 1.0 / 16.0).abs() < 1e-7, "scale {}", sky.scale);
        assert_eq!(sky.camera, [100.0, 200.0, 300.0]);
        assert!(
            sky.chunks.is_empty(),
            "3D sky extraction deferred (module docs)"
        );

        // No _hdr suffix, no sky_camera: world origin, default scale.
        let entities = "{\n\"classname\" \"worldspawn\"\n\
                        \"skyname\" \"sky_dust\"\n}\n";
        let (scene, _) = env_quad_bsp(entities);
        let sky = scene.sky.expect("skyname-only sky desc");
        assert_eq!(sky.material_base, "sky_dust");
        assert_eq!(sky.camera, [0.0, 0.0, 0.0]);
        assert!((sky.scale - 1.0 / 16.0).abs() < 1e-7);

        // Neither skyname nor sky_camera: no sky.
        let (scene, _) = env_quad_bsp("{\n\"classname\" \"worldspawn\"\n}\n");
        assert!(scene.sky.is_none());
    }

    fn sun_entity(c: &str) -> String {
        format!("{{\n\"classname\" \"env_sun\"\n{c}}}\n")
    }

    fn tonemap_entity(c: &str) -> String {
        format!("{{\n\"classname\" \"env_tonemap_controller\"\n{c}}}\n")
    }

    fn assert_dir_close(got: [f32; 3], want: [f32; 3], what: &str) {
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() < 1e-5,
                "{what}: direction[{i}] {g} != {w} (got {got:?}, want {want:?})"
            );
        }
    }

    #[test]
    fn env_sun_yaw_zero_and_ninety_are_minus_forward() {
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";
        // Yaw 0: forward (+X) negated -> toward (-1, 0, 0). Colour is
        // rendercolor/255 folded with hdrcolorscale 0.5.
        let sun = sun_entity(
            "\"use_angles\" \"1\"\n\"angles\" \"0 0 0\"\n\
             \"rendercolor\" \"255 0 128\"\n\"size\" \"24\"\n\"hdrcolorscale\" \"0.5\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{sun}"));
        let sun = scene.sun.expect("env_sun selected");
        assert_dir_close(sun.direction, [-1.0, 0.0, 0.0], "yaw 0");
        assert_eq!(sun.color[0], 0.5);
        assert_eq!(sun.color[1], 0.0);
        assert!(
            (sun.color[2] - 128.0 / 255.0 * 0.5).abs() < 1e-6,
            "{:?}",
            sun.color
        );
        assert_eq!(sun.size, 24.0);

        // Yaw 90: forward (+Y) negated -> toward (0, -1, 0).
        let sun = sun_entity("\"use_angles\" \"1\"\n\"angles\" \"0 90 0\"\n");
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{sun}"));
        let sun = scene.sun.expect("env_sun selected");
        assert_dir_close(sun.direction, [0.0, -1.0, 0.0], "yaw 90");

        // Bare env_sun: SDK defaults (white, size 16, level direction
        // from yaw 0/pitch 0).
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{}", sun_entity("")));
        let sun = scene.sun.expect("bare env_sun selected");
        assert_dir_close(sun.direction, [-1.0, 0.0, 0.0], "bare defaults");
        assert_eq!(sun.color, [1.0, 1.0, 1.0]);
        assert_eq!(sun.size, 16.0);

        // No env_sun at all: no sun.
        let (scene, _) = env_quad_bsp(worldspawn);
        assert!(scene.sun.is_none(), "no env_sun -> None");
    }

    #[test]
    fn env_sun_pitch_key_lifts_sun_like_shipped_coast() {
        // d2_coast_01 authors angles "0 235 0" with a separate
        // pitch key "-25" (SDK SetupLightNormalFromProps): light
        // travel = (cos235*cos25, sin235*cos25, -sin25)-signed, so
        // toward-sun = (0.5198, 0.7424, 0.4226) hand-computed from
        // cos235=-0.573576, sin235=-0.819152, cos25=0.906308,
        // sin25=0.422618.
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";
        let sun = sun_entity(
            "\"use_angles\" \"1\"\n\"angles\" \"0 235 0\"\n\"pitch\" \"-25\"\n\
             \"rendercolor\" \"255 244 213\"\n\"size\" \"24\"\n\"HDRColorScale\" \".5\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{sun}"));
        let sun = scene.sun.expect("coast-like env_sun");
        assert_dir_close(sun.direction, [0.51984, 0.7424, 0.42262], "coast pitch key");
        let len =
            (sun.direction[0].powi(2) + sun.direction[1].powi(2) + sun.direction[2].powi(2)).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "unit direction, len {len}");
        assert_eq!(sun.color[0], 0.5);
        assert!(
            (sun.color[1] - 244.0 / 255.0 * 0.5).abs() < 1e-6,
            "{:?}",
            sun.color
        );
        assert!(
            (sun.color[2] - 213.0 / 255.0 * 0.5).abs() < 1e-6,
            "{:?}",
            sun.color
        );
        assert_eq!(sun.size, 24.0);
    }

    #[test]
    fn env_sun_target_path_and_first_wins() {
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";
        // use_angles=0: direction from target origin to sun origin.
        let sun =
            sun_entity("\"use_angles\" \"0\"\n\"origin\" \"100 0 0\"\n\"target\" \"the_target\"\n");
        let target = "{\n\"classname\" \"info_target\"\n\"targetname\" \"the_target\"\n\
                      \"origin\" \"0 0 0\"\n}\n";
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{sun}{target}"));
        let sun = scene.sun.expect("target-path env_sun");
        assert_dir_close(sun.direction, [1.0, 0.0, 0.0], "target path");

        // use_angles=0 with no resolvable target: SDK default (0,0,1).
        let sun = sun_entity("\"use_angles\" \"0\"\n\"target\" \"missing\"\n");
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{sun}"));
        assert_dir_close(
            scene.sun.expect("fallback env_sun").direction,
            [0.0, 0.0, 1.0],
            "target fallback",
        );

        // First env_sun wins.
        let first = sun_entity("\"use_angles\" \"1\"\n\"angles\" \"0 0 0\"\n");
        let second = sun_entity("\"use_angles\" \"1\"\n\"angles\" \"0 90 0\"\n");
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{first}{second}"));
        assert_dir_close(
            scene.sun.expect("first env_sun wins").direction,
            [-1.0, 0.0, 0.0],
            "first wins",
        );
    }

    #[test]
    fn env_tonemap_defaults_and_overrides() {
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";
        // Bare controller (the shipped HL2 form): all defaults.
        let bare = tonemap_entity("\"targetname\" \"tonemap_controller\"\n");
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{bare}"));
        let tm = scene.tonemap.expect("bare tonemap controller selected");
        assert_eq!(tm.exposure, 1.0);
        assert_eq!(tm.percent_target, 0.5);
        assert_eq!(tm.min_log_lum, -8.0);
        assert_eq!(tm.max_log_lum, -1.0);
        assert_eq!(tm.rate, 1.0);

        // Overrides; percent_target in authored whole-percent form
        // (60) scales to the 0.60 fraction.
        let full = tonemap_entity(
            "\"exposure\" \"1.5\"\n\"percent_target\" \"60\"\n\
             \"min_log_lum\" \"-5\"\n\"max_log_lum\" \"0\"\n\"rate\" \"2.5\"\n",
        );
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{full}"));
        let tm = scene.tonemap.expect("full tonemap controller selected");
        assert_eq!(tm.exposure, 1.5);
        assert!(
            (tm.percent_target - 0.6).abs() < 1e-6,
            "{}",
            tm.percent_target
        );
        assert_eq!(tm.min_log_lum, -5.0);
        assert_eq!(tm.max_log_lum, 0.0);
        assert_eq!(tm.rate, 2.5);

        // Fraction-form percent_target passes through untouched.
        let frac = tonemap_entity("\"percent_target\" \"0.25\"\n");
        let (scene, _) = env_quad_bsp(&format!("{worldspawn}{frac}"));
        assert_eq!(
            scene.tonemap.expect("fraction percent").percent_target,
            0.25
        );

        // Absent: no tonemap.
        let (scene, _) = env_quad_bsp(worldspawn);
        assert!(scene.tonemap.is_none(), "no controller -> None");
    }

    #[test]
    fn light_environment_summary_reads_first_sun_and_ambient() {
        let mk = |pairs: &[(&str, &str)]| EntityEntry {
            fields: asset_kv::KvObject {
                entries: pairs
                    .iter()
                    .map(|(k, v)| (k.to_string(), asset_kv::KvValue::Str(v.to_string())))
                    .collect(),
            },
        };
        // Coast-like keys: HDR sentinel ignored, LDR colours read,
        // trailing intensity component dropped.
        let first = mk(&[
            ("classname", "light_environment"),
            ("_light", "255 244 213 700"),
            ("_lightHDR", "-1 -1 -1 1"),
            ("_ambient", "187 206 213 100"),
            ("_ambientHDR", "-1 -1 -1 1"),
        ]);
        let second = mk(&[("classname", "light_environment"), ("_light", "1 2 3")]);
        let (count, light, ambient) = light_environment_summary(&[first, second]);
        assert_eq!(count, 2);
        let light = light.expect("first sun colour");
        assert_eq!(light[0], 1.0);
        assert!((light[1] - 244.0 / 255.0).abs() < 1e-6, "{light:?}");
        assert!((light[2] - 213.0 / 255.0).abs() < 1e-6, "{light:?}");
        let ambient = ambient.expect("first ambient colour");
        assert!((ambient[0] - 187.0 / 255.0).abs() < 1e-6, "{ambient:?}");
        assert!((ambient[1] - 206.0 / 255.0).abs() < 1e-6, "{ambient:?}");
        assert!((ambient[2] - 213.0 / 255.0).abs() < 1e-6, "{ambient:?}");

        let (count, light, ambient) = light_environment_summary(&[]);
        assert_eq!((count, light, ambient), (0, None, None));
    }

    #[test]
    fn water_faces_split_chunks_by_surface_kind() {
        // texinfo 0: SURF_WATER bit (0x20) only, material test/same.
        // texinfo 1: plain, same material test/same (must not merge).
        // texinfo 2: plain flags, water-named material.
        // texinfo 3: SURF_WARP (0x08), plain-named material.
        let bytes = m7_test_bsp(
            &[(0, 4, 0), (4, 4, 1), (8, 4, 2), (12, 4, 3)],
            &[(0, 4)],
            &[
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0x20, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 1),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0x08, 2),
            ],
            &[
                texdata_record(0, 64, 64),
                texdata_record(1, 64, 64),
                texdata_record(2, 64, 64),
            ],
            &["TEST/SAME", "WATER/NAMEONLY", "TEST/WARP"],
            "{\n\"classname\" \"worldspawn\"\n}\n",
            &[],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("water quad builds");
        assert_eq!(stats.faces, 4);
        assert_eq!(stats.water_faces, 3, "0x20 + name + 0x08 faces");
        assert_eq!(stats.water_triangles, 6);
        let kinds: Vec<(String, SurfaceKind)> = scene
            .chunks
            .iter()
            .map(|c| (c.material.clone().expect("material"), c.surface))
            .collect();
        assert_eq!(
            kinds,
            vec![
                ("test/same".to_string(), SurfaceKind::Opaque),
                ("test/same".to_string(), SurfaceKind::Water),
                ("test/warp".to_string(), SurfaceKind::Water),
                ("water/nameonly".to_string(), SurfaceKind::Water),
            ],
            "same-material opaque/water faces must not merge"
        );
        for chunk in &scene.chunks {
            assert_eq!(chunk.positions.len(), 4, "one quad per chunk");
            assert!(!chunk.translucent, "surface kind is the water signal");
        }
    }

    #[test]
    fn water_brush_model_faces_are_water() {
        // Model 1 is a func_water_analog: water wholesale even
        // though its material/flags are plain (same material as
        // model 0's opaque face -> separate chunks by kind).
        let bytes = m7_test_bsp(
            &[(0, 4, 0), (4, 4, 0)],
            &[(0, 1), (1, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            "{\n\"classname\" \"worldspawn\"\n}\n\
             {\n\"classname\" \"func_water_analog\"\n\"model\" \"*1\"\n}\n",
            &[],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("water brush builds");
        assert_eq!(stats.brush_models, 1);
        assert_eq!(stats.water_faces, 1);
        assert_eq!(stats.water_triangles, 2);
        assert_eq!(scene.chunks.len(), 2, "opaque + water chunks split");
        assert_eq!(scene.chunks[0].surface, SurfaceKind::Opaque);
        assert_eq!(scene.chunks[1].surface, SurfaceKind::Water);
        assert_eq!(
            scene.chunks[0].material, scene.chunks[1].material,
            "same material, split by surface kind"
        );
    }

    /// Overlay test BSP: texinfo 0 = dev/default face material,
    /// texinfo 1 = decals/poster01 overlay material.
    fn overlay_test_bsp(overlays: &[Vec<u8>]) -> Vec<u8> {
        m7_test_bsp(
            &[(0, 4, 0)],
            &[(0, 1)],
            &[
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 1),
            ],
            &[texdata_record(0, 64, 128), texdata_record(1, 64, 64)],
            &["DEV/DEFAULT", "DECALS/POSTER01"],
            "{\n\"classname\" \"worldspawn\"\n}\n",
            overlays,
        )
    }

    #[test]
    fn overlay_on_tool_face_or_absurd_rect_is_skipped() {
        // texinfo 0: dev/default, 1: tools/toolstrigger,
        // 2: decals/poster01 (the overlay's own material).
        let texinfos: Vec<Vec<u8>> = (0..3)
            .map(|td| texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, td))
            .collect();
        let texdatas: Vec<Vec<u8>> = (0..3).map(|n| texdata_record(n, 64, 64)).collect();
        let names = ["DEV/DEFAULT", "TOOLS/TOOLSTRIGGER", "DECALS/POSTER01"];
        let worldspawn = "{\n\"classname\" \"worldspawn\"\n}\n";
        let good_uv = [
            [0.0, 0.0, 1.0],
            [0.0, 64.0, 0.0],
            [64.0, 64.0, 0.0],
            [64.0, 0.0, 0.0],
        ];

        // Case A: overlay references a trigger-material face. The
        // main loop skips the face (tool_faces_skipped) and the
        // overlay path must skip it too — no orange decal chunk.
        let overlay = overlay_record(
            2,
            &[0],
            [0.0, 1.0],
            [0.0, 1.0],
            good_uv,
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let bytes = m7_test_bsp(
            &[(0, 4, 1)],
            &[(0, 1)],
            &texinfos,
            &texdatas,
            &names,
            worldspawn,
            &[overlay],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("tool overlay builds");
        assert_eq!(stats.tool_faces_skipped, 1, "main loop skips the tool face");
        assert_eq!(stats.overlay_faces_skipped, 1, "overlay path skips it too");
        assert_eq!(stats.overlays, 0);
        assert_eq!(stats.overlay_tris, 0);
        assert_eq!(stats.triangles, 0);
        assert!(
            scene.chunks.iter().all(|c| !c.translucent),
            "no translucent tool decal emitted"
        );
        assert!(
            scene.chunks.iter().all(|c| !c
                .material
                .as_deref()
                .is_some_and(|m| m.eq_ignore_ascii_case("tools/toolstrigger"))),
            "no toolstrigger material anywhere"
        );

        // Case B: sane dev face, absurd 8192-unit overlay rect:
        // the face still draws, the overlay is skipped whole.
        let huge = overlay_record(
            2,
            &[0],
            [0.0, 1.0],
            [0.0, 1.0],
            [
                [0.0, 0.0, 1.0],
                [0.0, 8192.0, 0.0],
                [8192.0, 8192.0, 0.0],
                [8192.0, 0.0, 0.0],
            ],
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let bytes = m7_test_bsp(
            &[(0, 4, 0)],
            &[(0, 1)],
            &texinfos,
            &texdatas,
            &names,
            worldspawn,
            &[huge],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("huge overlay builds");
        assert_eq!(
            stats.overlay_faces_skipped, 1,
            "absurd rect counted per face"
        );
        assert_eq!(stats.overlays, 0);
        assert_eq!(stats.triangles, 2, "the dev face itself still draws");
        assert!(scene.chunks.iter().all(|c| !c.translucent));
    }

    #[test]
    fn overlay_quad_clips_to_exact_square() {
        // Face: 128x128 quad at z=0. Overlay: origin (32,32,0),
        // BasisU=(1,0,0) (packed in uv z's), BasisV=(0,1,0) =
        // normal(0,0,1) x U, rect pu/pv in [0,64].
        let overlay = overlay_record(
            1,
            &[0],
            [0.0, 1.0],
            [0.0, 1.0],
            [
                [0.0, 0.0, 1.0],
                [0.0, 64.0, 0.0],
                [64.0, 64.0, 0.0],
                [64.0, 0.0, 0.0],
            ],
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let bytes = overlay_test_bsp(&[overlay]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("overlay builds");
        assert_eq!(stats.overlays, 1);
        assert_eq!(stats.overlay_tris, 2);
        assert_eq!(stats.triangles, 4, "face quad + overlay quad");
        assert_eq!(scene.triangle_count(), 4);
        let chunk = scene
            .chunks
            .iter()
            .find(|c| c.translucent)
            .expect("translucent overlay chunk");
        assert_eq!(chunk.material.as_deref(), Some("decals/poster01"));
        assert_eq!(chunk.alpha_test, None);
        assert_eq!(chunk.lightmap_page, None);
        assert!(chunk.lm_uv.is_empty());
        assert_eq!(chunk.surface, SurfaceKind::Opaque);
        // Hand-derived Sutherland–Hodgman result (module docs):
        // face projected to pu/pv in [-32,96]^2, clipped to
        // [0,64]^2; boundary vertices land exactly on the rect.
        assert_eq!(
            chunk.positions,
            vec![
                [32.0, 96.0, 0.0],
                [32.0, 32.0, 0.0],
                [96.0, 32.0, 0.0],
                [96.0, 96.0, 0.0],
            ]
        );
        assert_eq!(
            chunk.uv,
            vec![[0.0, 1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
        );
        assert_eq!(chunk.indices, vec![0, 1, 2, 0, 2, 3]);
        assert_eq!(chunk.uv.len(), chunk.positions.len());
        // The opaque face chunk is untouched.
        let face_chunk = scene
            .chunks
            .iter()
            .find(|c| c.material.as_deref() == Some("dev/default"))
            .expect("face chunk");
        assert!(!face_chunk.translucent);
        assert_eq!(face_chunk.positions.len(), 4);
    }

    #[test]
    fn malformed_overlays_are_skipped_without_aborting() {
        let good_basis = [
            [0.0, 0.0, 1.0],
            [0.0, 64.0, 0.0],
            [64.0, 64.0, 0.0],
            [64.0, 0.0, 0.0],
        ];
        let bad_face = overlay_record(
            1,
            &[999],
            [0.0, 1.0],
            [0.0, 1.0],
            good_basis,
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let zero_faces = overlay_record(
            1,
            &[],
            [0.0, 1.0],
            [0.0, 1.0],
            good_basis,
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        // Degenerate rect: uv_points[0].x == uv_points[2].x.
        let bad_uv = overlay_record(
            1,
            &[0],
            [0.0, 1.0],
            [0.0, 1.0],
            [
                [0.0, 0.0, 1.0],
                [0.0, 64.0, 0.0],
                [0.0, 64.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            [32.0, 32.0, 0.0],
            [0.0, 0.0, 1.0],
        );
        let bytes = overlay_test_bsp(&[bad_face, zero_faces, bad_uv]);
        let (scene, stats) = build_scene_with_stats(&bytes).expect("malformed overlays build");
        assert_eq!(stats.overlays, 0);
        assert_eq!(stats.overlay_tris, 0);
        assert_eq!(stats.triangles, 2, "only the face quad");
        assert!(
            scene.chunks.iter().all(|c| !c.translucent),
            "no overlay chunk emitted"
        );
    }

    #[test]
    fn tool_material_faces_are_skipped_and_never_chunked() {
        // Face materials: dev/default (drawn), TOOLS/TOOLSTRIGGER
        // and TOOLS/TOOLSPLAYERCLIP (editor tools: skipped).
        // Mixed stored case exercises case-insensitive matching
        // on top of name normalization.
        let bytes = m7_test_bsp(
            &[(0, 4, 0), (4, 4, 1), (8, 4, 2)],
            &[(0, 3)],
            &[
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 0),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 1),
                texinfo_record([0.25, 0.0, 0.0, 0.0], [0.0, 0.25, 0.0, 0.0], 0, 2),
            ],
            &[
                texdata_record(0, 64, 64),
                texdata_record(1, 64, 64),
                texdata_record(2, 64, 64),
            ],
            &["DEV/DEFAULT", "Tools/ToolsTrigger", "TOOLS/TOOLSPLAYERCLIP"],
            "{\n\"classname\" \"worldspawn\"\n}\n",
            &[],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("tool quad builds");
        assert_eq!(stats.faces, 3);
        assert_eq!(stats.tool_faces_skipped, 2, "trigger + playerclip faces");
        assert_eq!(stats.skipped, 0, "tool skips use their own counter");
        assert_eq!(stats.triangles, 2, "only the dev/default quad emits");
        assert_eq!(scene.chunks.len(), 1);
        assert_eq!(scene.chunks[0].material.as_deref(), Some("dev/default"));
        assert!(
            scene
                .chunks
                .iter()
                .all(|c| !is_tool_material(c.material.as_deref().unwrap_or(""))),
            "no tool material may reach a chunk"
        );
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
        // Mirror production lump choice (geometry.rs): HDR preferred, LDR fallback.
        let lighting_hdr = bsp.lighting_hdr().expect("lighting hdr");
        let lighting: &[u8] = if lighting_hdr.is_empty() {
            bsp.lighting().expect("lighting")
        } else {
            lighting_hdr
        };
        let model0 = bsp.models().expect("models")[0];
        let disp_infos = bsp.disp_infos().expect("disp infos");
        let first_face = model0.firstface as usize;
        let num_faces = model0.numfaces as usize;

        // Independent luxel decode (not `lightmap::decode_luxel_linear`):
        // byte * 2^(signed exp) / 255, unclamped linear f64.
        let direct_decode = |luxel: [u8; 4]| -> [f64; 3] {
            let scale = 2f64.powi(i32::from(luxel[3] as i8)) / 255.0;
            [
                f64::from(luxel[0]) * scale,
                f64::from(luxel[1]) * scale,
                f64::from(luxel[2]) * scale,
            ]
        };
        // Independent RGBM pack (noclip `packRGBM`, scale 6).
        let pack_rgbm_ref = |rgb: [f64; 3]| -> [u8; 4] {
            let sat = |v: f64| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
            let c = [sat(rgb[0] / 6.0), sat(rgb[1] / 6.0), sat(rgb[2] / 6.0)];
            let max_c = c[0].max(c[1]).max(c[2]).max(1.0e-6);
            let alpha = (max_c * 255.0).ceil().clamp(1.0, 255.0) as u8;
            let mul = f64::from(alpha) / 255.0;
            let byte = |v: f64| (sat(v / mul) * 255.0) as u8;
            [byte(c[0]), byte(c[1]), byte(c[2]), alpha]
        };
        let unpack_rgbm_ref = |px: [u8; 4]| -> [f64; 3] {
            let a = f64::from(px[3]) / 255.0;
            let s = a * 6.0 / 255.0;
            [
                f64::from(px[0]) * s,
                f64::from(px[1]) * s,
                f64::from(px[2]) * s,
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
            max_luxel_diff: f64,
            max_vertex_nearest_diff: f64,
            max_vertex_bilinear_diff: f64,
            clamped_verts: usize,
            direct_block_mean: [f64; 3],
        }

        let mut sim = LightmapAtlas::new(crate::lightmap::LIGHTMAP_PAGE_SIZE);
        let mut cursors: BTreeMap<(String, Option<u32>), usize> = BTreeMap::new();
        let mut reports: Vec<FaceReport> = Vec::new();
        let mut global_max_luxel = 0f64;
        let mut global_max_nearest = 0f64;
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
            // The sealed sky shell is not world geometry: Source hides faces
            // whose texinfo is SURF_SKY (0x4) or whose material is the skybox
            // tool. Drawing them produces a flat sky-textured slab across the
            // real sky.
            let is_sky_face = resolved.is_some_and(|r| {
                r.flags & 0x4 != 0 || r.material.eq_ignore_ascii_case("tools/toolsskybox")
            });
            if is_sky_face || is_tool_material(&material) {
                continue;
            }
            // Production packs only here: lightofs>=0, resolved texinfo.
            let rect_opt = if face.lightofs() >= 0 && resolved.is_some() {
                let has_bumpmap = resolved.is_some_and(|r| r.flags & 0x800 != 0);
                lightmap::pack_face_with_style(
                    &mut sim,
                    face,
                    lighting,
                    &lightmap::default_style_intensities(),
                    has_bumpmap,
                )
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
            // M6: displacement faces emit a full grid, not the flat
            // polygon (trainstation faces 6973-6975, power 3 -> 81
            // verts). Cursor advances by the emitted count; packing
            // integrity (a) below still covers them, while the
            // texinfo-projection vertex audit (b) is flat-only
            // (disp lm_uvs come from grid fractions, by design).
            let is_disp = face.dispinfo >= 0;
            let emitted_len = if is_disp {
                disp_infos[face.dispinfo as usize]
                    .vert_count()
                    .expect("valid disp power")
            } else {
                polygon.len()
            };
            let cursor = cursors.entry((material.clone(), page_key)).or_insert(0);
            if is_disp {
                let slice = &chunk.positions[*cursor..*cursor + emitted_len];
                assert_eq!(slice.len(), emitted_len);
                for pos in slice {
                    assert!(pos.iter().all(|c| c.is_finite()), "disp grid finite");
                }
            } else {
                assert_eq!(
                    &chunk.positions[*cursor..*cursor + polygon.len()],
                    polygon.as_slice(),
                    "face {face_index} ({material}): chunk positions mismatch"
                );
            }
            let scene_lm: &[[f32; 2]] = if page_key.is_some() {
                &chunk.lm_uv[*cursor..*cursor + emitted_len]
            } else {
                &[]
            };
            *cursor += emitted_len;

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
            let styles = face.styles();
            let has_bumpmap = r.flags & 0x800 != 0;
            let slices = if has_bumpmap { 4usize } else { 1usize };
            let style_stride = w * h * 4 * slices;
            let linear_px = |i: usize, j: usize| -> [f64; 3] {
                let s = (j * w + i) * 4;
                let mut sum = [0f64; 3];
                for slot in 0..styles.len() {
                    let o = start + slot * style_stride + s;
                    let d = direct_decode([
                        lighting[o],
                        lighting[o + 1],
                        lighting[o + 2],
                        lighting[o + 3],
                    ]);
                    for c in 0..3 {
                        sum[c] += d[c];
                    }
                }
                // RGBM saturates at 6.0; clamp the reference to the
                // representable range so bilinear comparisons stay linear.
                [sum[0].min(6.0), sum[1].min(6.0), sum[2].min(6.0)]
            };
            // Reference packed bytes (used only to keep the independent
            // packer exercised); comparisons below use unpacked linear
            // values because RGBM alpha rounding can encode the same
            // linear value two ways ([255,..,1] vs [127,..,2]).
            let _direct_px = |i: usize, j: usize| -> [u8; 4] { pack_rgbm_ref(linear_px(i, j)) };
            let atlas_px = |i: usize, j: usize| -> [f64; 3] {
                let o = ((rect.y as usize + j) * pw + rect.x as usize + i) * 4;
                unpack_rgbm_ref([
                    page.rgba8[o],
                    page.rgba8[o + 1],
                    page.rgba8[o + 2],
                    page.rgba8[o + 3],
                ])
            };
            // (a) Packing integrity: every packed luxel at its rect texel
            // matches the independently decoded all-style linear value
            // within RGBM quantisation noise.
            let mut face_max_luxel = 0f64;
            let mut block_sum = [0f64; 3];
            for j in 0..h {
                for i in 0..w {
                    let lin = linear_px(i, j);
                    let got = atlas_px(i, j);
                    for c in 0..3 {
                        block_sum[c] += lin[c];
                        face_max_luxel = face_max_luxel.max((lin[c] - got[c]).abs());
                    }
                }
            }
            global_max_luxel = global_max_luxel.max(face_max_luxel);
            // (b) Per-vertex sampling via the scene's lm_uv.
            let mins = face.lightmap_mins();
            let mut face_max_nearest = 0f64;
            let mut face_max_bilinear = 0f64;
            let mut clamped_verts = 0usize;
            // Flat faces only: disp grids use grid-fraction lm_uvs,
            // not texinfo projection (see cursor note above).
            let sample_positions: &[[f32; 3]] = if is_disp { &[] } else { &polygon };
            for (pos, uv) in sample_positions.iter().zip(scene_lm.iter()) {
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
                let d = linear_px(ix, iy);
                let ax = ((uv[0] * pw as f32) as i32).clamp(0, pw as i32 - 1) as usize;
                let ay = ((uv[1] * ph as f32) as i32).clamp(0, ph as i32 - 1) as usize;
                let aoff = (ay * pw + ax) * 4;
                let a = unpack_rgbm_ref([
                    page.rgba8[aoff],
                    page.rgba8[aoff + 1],
                    page.rgba8[aoff + 2],
                    page.rgba8[aoff + 3],
                ]);
                for c in 0..3 {
                    face_max_nearest = face_max_nearest.max((d[c] - a[c]).abs());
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
                            linear_px(
                                x.clamp(0, w as i32 - 1) as usize,
                                y.clamp(0, h as i32 - 1) as usize,
                            )
                        },
                        bx,
                        by,
                    );
                    let atlas_b = bilinear(
                        &|x, y| {
                            let xx = x.clamp(0, pw as i32 - 1) as usize;
                            let yy = y.clamp(0, ph as i32 - 1) as usize;
                            let o = (yy * pw + xx) * 4;
                            unpack_rgbm_ref([
                                page.rgba8[o],
                                page.rgba8[o + 1],
                                page.rgba8[o + 2],
                                page.rgba8[o + 3],
                            ])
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
            std::cmp::Reverse((
                (r.max_vertex_nearest_diff * 1000.0) as i64,
                (r.max_vertex_bilinear_diff * 1000.0) as i64,
            ))
        });
        eprintln!(
            "direct-vs-atlas: lit_faces={} max_luxel_diff={:.4} max_vertex_nearest_diff={:.4} \
             max_vertex_bilinear_diff(interior)={:.4}",
            reports.len(),
            global_max_luxel,
            global_max_nearest,
            global_max_bilinear
        );
        for r in reports.iter().take(10) {
            eprintln!(
                "  worst face {} mat={} page={} rect=({},{},{}x{}) lightofs={} style0={} \
                 luxel_diff={:.4} nearest_diff={:.4} bilinear_diff={:.4} clamped_verts={} \
                 direct_mean={:.3}/{:.3}/{:.3}",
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
                 direct_mean={:.3}/{:.3}/{:.3} (linear) luxel_diff={:.4} nearest_diff={:.4} \
                 bilinear_diff={:.4} clamped_verts={}",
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
                r.max_luxel_diff <= 0.04 && r.max_vertex_bilinear_diff <= 0.05,
                "gate face {} direct-vs-atlas mismatch (luxel diff {:.4}, bilinear {:.4})",
                r.face,
                r.max_luxel_diff,
                r.max_vertex_bilinear_diff
            );
        }
        assert!(gate_faces > 0, "gate faces found");
        assert!(
            global_max_luxel <= 0.04,
            "packing integrity: max RGBM luxel diff {global_max_luxel:.4}"
        );
        assert!(
            global_max_bilinear <= 0.05,
            "interior bilinear direct-vs-atlas max diff {global_max_bilinear:.4}"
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
            "d1_trainstation_01: faces={} skipped={} tool_skipped={} triangles={} chunks={} \
             materials={} lm_pages={} luxels={} lm_missing={} build={}ms",
            stats.faces,
            stats.skipped,
            stats.tool_faces_skipped,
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
        // 298 SURF_SKY/toolsskybox shell faces (verified census)
        // are hidden by the sky-skip; nothing else degenerates.
        assert_eq!(stats.skipped, 298, "sky-shell faces skipped");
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
        // Brightness sanity in linear RGBM-unpacked units (0..6): every
        // lit vertex's nearest texel through lm_uv must be neither pure
        // black nor saturated overall (and vary).
        let (page_min, page_mean, page_max) = {
            let mut sum = 0f64;
            let mut n = 0u64;
            let mut lo = f64::INFINITY;
            let mut hi = 0f64;
            for page in &scene.lightmap_pages {
                for px in page.rgba8.chunks_exact(4) {
                    let lin = lightmap::unpack_rgbm([px[0], px[1], px[2], px[3]]);
                    for v in lin {
                        sum += f64::from(v);
                        n += 1;
                        lo = lo.min(f64::from(v));
                        hi = hi.max(f64::from(v));
                    }
                }
            }
            (lo, sum / n.max(1) as f64, hi)
        };
        let mut sum = 0f64;
        let mut n = 0u64;
        let mut lo = f64::INFINITY;
        let mut hi = 0f64;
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
                    let lin = lightmap::unpack_rgbm([
                        page.rgba8[base],
                        page.rgba8[base + 1],
                        page.rgba8[base + 2],
                        page.rgba8[base + 3],
                    ]);
                    for v in lin {
                        sum += f64::from(v);
                        n += 1;
                        lo = lo.min(f64::from(v));
                        hi = hi.max(f64::from(v));
                        black += u64::from(v <= 0.002);
                        white += u64::from(v >= 5.9);
                    }
                }
            }
        }
        let sampled_mean = sum / n.max(1) as f64;
        eprintln!(
            "lightmap brightness (linear RGBM): pages(global) min={:.3} mean={:.3} max={:.3}; \
             sampled(via lm_uv) n={} min={:.3} mean={:.3} max={:.3} black={:.1}% saturated={:.1}%",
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
            sampled_mean > 0.001 && sampled_mean < 5.9,
            "sampled mean {sampled_mean} looks pure black/saturated"
        );
        assert!(hi > lo, "sampled lightmap has no variation");
        assert!(
            (black as f64) < 0.5 * n as f64 && (white as f64) < 0.5 * n as f64,
            "sampled lightmap almost all black or saturated"
        );
    }

    /// M5 brush entities on the reference map: brush models add
    /// triangles on top of an unchanged model-0 prefix. Regression
    /// baseline (pre-M5 production run): model 0 = 6976 faces /
    /// 19541 flat-fan triangles. M6 note: trainstation *does* have
    /// displacements (3x power-3 model-0 faces 6973-6975, contra
    /// the M6 brief's "no displacements" premise), so production
    /// model-0 triangles = fan - 3*2 flat + 3*128 grid = 19919,
    /// plus 2020 detail-sprite triangles in the scene total.
    /// Prints the 10 largest brush entities by triangle count with
    /// classnames (report fodder).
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
        // M6: model-0 production triangles replace the 3 flat disp
        // quads (2 tris each) with power-3 grids (128 tris each);
        // detail sprites are scene triangles outside both counts.
        let disp_infos = bsp.disp_infos().expect("disp infos");
        let (m0_disp_faces, m0_disp_grid_tris) = faces[m0_first..m0_first + m0_count]
            .iter()
            .filter(|f| f.dispinfo >= 0)
            .fold((0usize, 0usize), |(n, tris), f| {
                let info = &disp_infos[f.dispinfo as usize];
                let tags = bsp.disp_tris_for(info).expect("disp tris");
                let removes = tags.iter().filter(|t| t.is_remove()).count();
                (n + 1, tris + info.tri_count().expect("tri count") - removes)
            });
        assert_eq!(m0_disp_faces, 3, "trainstation model-0 displacements");
        assert_eq!(m0_disp_grid_tris, 384);
        // Hidden faces (SURF_SKY / toolsskybox / editor tool
        // materials) emit no triangles: subtract their fan tris
        // independently resolved from the lumps.
        let tex_infos = bsp.tex_infos().expect("texinfos");
        let tex_datas = bsp.tex_datas().expect("texdatas");
        let hidden_face = |f: &DFace| -> bool {
            let Ok(ti) = usize::try_from(i32::from(f.texinfo)) else {
                return false;
            };
            let Some(texinfo) = tex_infos.get(ti) else {
                return false;
            };
            if texinfo.flags & 0x4 != 0 {
                return true;
            }
            let material = usize::try_from(texinfo.texdata)
                .ok()
                .and_then(|i| tex_datas.get(i))
                .and_then(|td| bsp.texture_name(td.name_index).ok())
                .map(|n| n.replace('\\', "/").to_ascii_lowercase())
                .unwrap_or_default();
            material == "tools/toolsskybox" || is_tool_material(&material)
        };
        let fan_tris = |f: &DFace| -> usize {
            usize::try_from(f.numedges)
                .ok()
                .and_then(|n| n.checked_sub(2))
                .filter(|_| f.numedges >= 3)
                .unwrap_or(0)
        };
        let m0_hidden_tris: usize = faces[m0_first..m0_first + m0_count]
            .iter()
            .filter(|f| hidden_face(f))
            .map(fan_tris)
            .sum();
        eprintln!(
            "trainstation hidden: model0 fan tris {m0_tris}, hidden fan tris {m0_hidden_tris}, \
             tool_faces_skipped={}",
            stats.tool_faces_skipped
        );
        assert_eq!(
            stats.triangles - stats.brush_triangles - stats.detail_triangles - stats.overlay_tris,
            m0_tris - m0_hidden_tris - 3 * 2 + m0_disp_grid_tris,
            "model-0 regression: triangles (fan - hidden - flat disp + grid)"
        );
        assert_eq!(stats.displacement_faces, 3);
        assert_eq!(stats.displacement_triangles, 384);
        assert_eq!(stats.detail_sprites, 1010);
        assert_eq!(stats.detail_triangles, 2020);
        assert_eq!(stats.detail_model_skipped, 0);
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
                .filter(|f| f.numedges >= 3 && !hidden_face(f))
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
            stats.triangles - stats.brush_triangles - stats.detail_triangles - stats.overlay_tris,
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

    /// M6 coast displacements: the grid replaces every disp face
    /// (211 on d2_coast_01), REMOVE tags filtered, all finite,
    /// indices in range, build time printed.
    #[test]
    fn hl2_coast_displacements() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let mut found = None;
        for name in ["d2_coast_01.bsp", "d2_coast_03.bsp"] {
            let path = maps.join(name);
            if path.exists() {
                let bytes = std::fs::read(&path).expect("read coast map");
                if !bytes.is_empty() {
                    found = Some((name, bytes));
                    break;
                }
            }
        }
        let Some((name, bytes)) = found else {
            eprintln!("skipping: no coast map found");
            return;
        };
        let start = std::time::Instant::now();
        let (scene, stats) = build_scene_with_stats(&bytes).expect("coast builds");
        let elapsed = start.elapsed();
        let bsp = BspFile::parse(&bytes).expect("parse coast");
        let infos = bsp.disp_infos().expect("disp infos");
        // Independent expected grid triangles: tri_count per disp
        // minus REMOVE-tagged tris in its lump-48 slice.
        let mut expected_tris = 0usize;
        for info in infos {
            let tags = bsp.disp_tris_for(info).expect("disp tris");
            let removes = tags.iter().filter(|t| t.is_remove()).count();
            expected_tris += info.tri_count().expect("tri count") - removes;
        }
        eprintln!(
            "{name}: disp_faces={} disp_tris={} expected_tris={} total_tris={} \
             detail_sprites={} build={}ms",
            stats.displacement_faces,
            stats.displacement_triangles,
            expected_tris,
            stats.triangles,
            stats.detail_sprites,
            elapsed.as_millis()
        );
        assert!(!infos.is_empty(), "{name}: expected displacements");
        // All shipped coast displacement faces are model-0 faces
        // (verified census), so production counts cover all infos.
        assert_eq!(stats.displacement_faces, infos.len(), "{name}");
        assert_eq!(stats.displacement_triangles, expected_tris, "{name}");
        assert!(stats.displacement_triangles > 0, "{name}");
        if name == "d2_coast_01.bsp" {
            assert_eq!(infos.len(), 211);
            assert_eq!(stats.displacement_triangles, 10_592);
        }
        assert_eq!(scene.triangle_count(), stats.triangles, "{name}");
        for chunk in &scene.chunks {
            assert_eq!(
                chunk.uv.len(),
                chunk.positions.len(),
                "{name} {:?}",
                chunk.material
            );
            for pos in &chunk.positions {
                assert!(
                    pos.iter().all(|c| c.is_finite()),
                    "{name}: non-finite position {pos:?} in {:?}",
                    chunk.material
                );
            }
            let max_index = chunk.indices.iter().max().copied().unwrap_or(0);
            assert!(
                chunk.indices.is_empty() || (max_index as usize) < chunk.positions.len(),
                "{name}: index {max_index} out of range in {:?}",
                chunk.material
            );
            match chunk.lightmap_page {
                Some(page_index) => {
                    assert!(
                        (page_index as usize) < scene.lightmap_pages.len(),
                        "{name}: page out of range"
                    );
                    assert_eq!(chunk.lm_uv.len(), chunk.positions.len(), "{name}");
                }
                None => assert!(chunk.lm_uv.is_empty(), "{name}: unlit lm_uv"),
            }
        }
    }

    /// M6 trainstation detail sprites: 1010 sprite records ->
    /// alpha-tested tint-bucket chunks (4040 verts / 2020 tris
    /// total), material from worldspawn `detailmaterial`, zero
    /// model records. Sprite-fix update: chunks split by 8-level
    /// lightmap tint buckets (never forced white).
    #[test]
    fn hl2_trainstation_detail_sprites() {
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
        let bsp = BspFile::parse(&bytes).expect("parse trainstation");
        let dp = bsp
            .detail_props()
            .expect("detail props")
            .expect("prpd present");
        assert_eq!(dp.props.len(), 1010);
        assert_eq!(
            dp.props.iter().filter(|p| p.detail_type == 1).count(),
            1010,
            "all trainstation detail records are sprites"
        );
        assert_eq!(dp.props.iter().filter(|p| p.detail_type == 0).count(), 0);
        eprintln!(
            "trainstation details: sprites={} tris={} model_skipped={} skipped={} \
             build={}ms",
            stats.detail_sprites,
            stats.detail_triangles,
            stats.detail_model_skipped,
            stats.detail_skipped,
            elapsed.as_millis()
        );
        assert_eq!(stats.detail_sprites, 1010);
        assert_eq!(stats.detail_triangles, 2020);
        assert_eq!(stats.detail_model_skipped, 0);
        assert_eq!(stats.detail_skipped, 0);
        let sprite_chunks: Vec<&MeshChunk> = scene
            .chunks
            .iter()
            .filter(|c| c.alpha_test.is_some())
            .collect();
        assert!(
            !sprite_chunks.is_empty(),
            "at least one tint-bucket sprite chunk"
        );
        eprintln!(
            "sprite tint buckets: {} chunk(s), sample tints {:?}, debug colors {:?}",
            sprite_chunks.len(),
            sprite_chunks
                .iter()
                .take(5)
                .map(|c| c.tint)
                .collect::<Vec<_>>(),
            sprite_chunks
                .iter()
                .take(5)
                .map(|c| c.color)
                .collect::<Vec<_>>()
        );
        // Every sprite chunk: same material/alpha-test, no lightmap,
        // bucket tint in `tint` (never full white), debug hash in
        // `color`, no per-vertex light.
        for chunk in &sprite_chunks {
            assert_eq!(chunk.material.as_deref(), Some("detail/detailsprites"));
            assert_eq!(chunk.alpha_test, Some(0.5));
            assert_eq!(chunk.surface, SurfaceKind::Sprite, "billboard chunks");
            assert!(!chunk.translucent);
            assert_eq!(chunk.lightmap_page, None);
            assert!(chunk.lm_uv.is_empty());
            assert_eq!(chunk.uv.len(), chunk.positions.len());
            assert!(chunk.tint.is_some(), "sprite chunk must carry tint");
            assert!(
                chunk.tint != Some([1.0, 1.0, 1.0]),
                "sprite tint must not be forced white: {:?}",
                chunk.tint
            );
            assert!(
                chunk.vertex_light.is_empty(),
                "sprite chunks carry no vertex_light"
            );
            assert_eq!(
                chunk.color,
                color_for_material("detail/detailsprites"),
                "`color` stays the debug colour on sprite chunks"
            );
            for pos in &chunk.positions {
                assert!(pos.iter().all(|c| c.is_finite()), "sprite pos {pos:?}");
            }
            for uv in &chunk.uv {
                assert!(uv.iter().all(|c| c.is_finite()), "sprite uv {uv:?}");
            }
        }
        assert_eq!(
            sprite_chunks
                .iter()
                .map(|c| c.positions.len())
                .sum::<usize>(),
            4040,
            "1010 sprites x 4 verts across tint buckets"
        );
        let tris: usize = sprite_chunks.iter().map(|c| c.indices.len() / 3).sum();
        assert_eq!(tris, 2020);
        // 1010 sprites x 2 tris = 2020 tris (6060 indices); the
        // brief's ">3600 triangles" cannot mean sprite tris alone
        // at this census — total scene triangles exceed it easily.
        assert!(stats.detail_sprites > 900);
        assert!(scene.triangle_count() > 3600);
        assert_eq!(scene.triangle_count(), stats.triangles);
    }

    /// M7 trainstation: 22 lump-45 overlays (decals) emit
    /// translucent chunks, 2D sky from worldspawn, first-enabled
    /// fog controller present.
    #[test]
    fn hl2_trainstation_m7_overlays_sky_fog() {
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
        let bsp = BspFile::parse(&bytes).expect("parse trainstation");
        let lump_overlays = bsp.overlays().expect("overlay lump").len();
        let fog = scene.fog;
        let sky = scene.sky.as_ref();
        eprintln!(
            "trainstation M7: lump_overlays={} overlays={} overlay_tris={} \
             water_tris={} fog={fog:?} sky_base={:?} sky_scale={:?} sky_chunks={}",
            lump_overlays,
            stats.overlays,
            stats.overlay_tris,
            stats.water_triangles,
            sky.map(|s| s.material_base.as_str()),
            sky.map(|s| s.scale),
            sky.map_or(0, |s| s.chunks.len()),
        );
        assert_eq!(lump_overlays, 22, "verified lump-45 census");
        assert_eq!(
            stats.overlays, 22,
            "all trainstation overlays still emit after tool/sky overlay skips"
        );
        eprintln!(
            "trainstation overlay_faces_skipped={}",
            stats.overlay_faces_skipped
        );
        assert!(
            stats.overlay_tris > 0,
            "overlay tris: {}",
            stats.overlay_tris
        );
        assert_eq!(scene.triangle_count(), stats.triangles);
        // Translucent chunks are exactly the overlay emission.
        let translucent_tris: usize = scene
            .chunks
            .iter()
            .filter(|c| c.translucent)
            .map(|c| c.indices.len() / 3)
            .sum();
        assert_eq!(translucent_tris, stats.overlay_tris);
        for chunk in scene.chunks.iter().filter(|c| c.translucent) {
            assert_eq!(chunk.alpha_test, None, "overlay alpha_test");
            assert_eq!(chunk.lightmap_page, None, "overlay lightmap");
            assert!(chunk.lm_uv.is_empty());
            assert_eq!(chunk.uv.len(), chunk.positions.len());
            for uv in &chunk.uv {
                assert!(uv.iter().all(|c| c.is_finite()), "overlay uv {uv:?}");
            }
        }
        // 2D sky: skyname sky_day01_01_hdr -> base without _hdr.
        let sky = sky.expect("trainstation sky desc");
        assert_eq!(sky.material_base, "sky_day01_01");
        assert_eq!(sky.faces, [None; 6]);
        assert!(sky.chunks.is_empty(), "no sky_camera on trainstation");
        // Fog: first enabled controller (fog_gman, verified bytes:
        // start 2000, end 8000, color 0 0 0, fogenable 1).
        let fog = fog.expect("trainstation fog selected");
        assert!(fog.enabled);
        assert_eq!(fog.start, 2000.0);
        assert_eq!(fog.end, 8000.0);
        assert_eq!(fog.color, [0.0, 0.0, 0.0]);
        assert_eq!(fog.max_density, 1.0);
    }

    /// M7 canals: water faces (nature/water_canals_city_* +
    /// SURF_WARP) tag as SurfaceKind::Water with triangles > 0;
    /// single fog controller and sky_camera-based 2D sky present.
    #[test]
    fn hl2_canals_m7_water_fog_sky() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_canals_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read canals");
        let (scene, stats) = build_scene_with_stats(&bytes).expect("canals builds");
        let water_tris: usize = scene
            .chunks
            .iter()
            .filter(|c| c.surface == SurfaceKind::Water)
            .map(|c| c.indices.len() / 3)
            .sum();
        let water_materials: Vec<&str> = scene
            .chunks
            .iter()
            .filter(|c| c.surface == SurfaceKind::Water)
            .map(|c| c.material.as_deref().expect("material set"))
            .collect();
        eprintln!(
            "canals M7: water_faces={} water_tris={} (stats {}) materials={water_materials:?} \
             overlays={} overlay_tris={} fog={:?} sky={:?}",
            stats.water_faces,
            water_tris,
            stats.water_triangles,
            stats.overlays,
            stats.overlay_tris,
            scene.fog,
            scene.sky.as_ref().map(|s| (
                s.material_base.as_str(),
                s.scale,
                s.camera,
                s.chunks.len()
            )),
        );
        assert!(water_tris > 0, "canals water triangles");
        assert_eq!(water_tris, stats.water_triangles);
        assert!(stats.water_faces > 0, "canals water faces");
        assert_eq!(scene.triangle_count(), stats.triangles);
        for chunk in &scene.chunks {
            assert_eq!(chunk.uv.len(), chunk.positions.len(), "canals invariant");
        }
        // Fog: the single controller (verified bytes: start 2048,
        // end 30000, color 255 206 139, maxdensity 1, enabled).
        let fog = scene.fog.expect("canals fog present");
        assert!(fog.enabled);
        assert_eq!(fog.start, 2048.0);
        assert_eq!(fog.end, 30000.0);
        assert!((fog.color[0] - 1.0).abs() < 1e-6, "color {:?}", fog.color);
        assert!(
            (fog.color[1] - 206.0 / 255.0).abs() < 1e-6,
            "color {:?}",
            fog.color
        );
        assert!(
            (fog.color[2] - 139.0 / 255.0).abs() < 1e-6,
            "color {:?}",
            fog.color
        );
        assert_eq!(fog.max_density, 1.0);
        // Sky: skyname sky_day01_04_hdr; sky_camera origin/scale 16.
        let sky = scene.sky.as_ref().expect("canals sky desc");
        assert_eq!(sky.material_base, "sky_day01_04");
        assert!((sky.scale - 1.0 / 16.0).abs() < 1e-7, "scale {}", sky.scale);
        assert!(
            (sky.camera[0] - 9374.99).abs() < 0.01,
            "camera {:?}",
            sky.camera
        );
        assert!(
            (sky.camera[1] + 5560.06).abs() < 0.01,
            "camera {:?}",
            sky.camera
        );
        assert!(
            (sky.camera[2] + 4380.0).abs() < 0.01,
            "camera {:?}",
            sky.camera
        );
        assert!(
            !sky.chunks.is_empty(),
            "canals sky_camera area extracts 3D skybox chunks"
        );
        assert!(
            stats.sky_triangles > 0 && stats.sky_chunks == sky.chunks.len(),
            "sky stats agree with desc: {stats:?}"
        );
        for chunk in &sky.chunks {
            assert_eq!(chunk.uv.len(), chunk.positions.len());
            assert!(
                chunk.material.as_deref() != Some("tools/toolsskybox"),
                "skybox shell never drawn even in 3D sky"
            );
        }
    }

    /// P21 HL2: 3D skybox extraction from the `sky_camera` leaf area.
    /// Coast (`d2_coast_01`, area 2) and Citadel (`d3_citadel_01`,
    /// area 3) both have sealed skybox areas whose non-shell faces
    /// land in `SkyDesc.chunks` with positions offset by `-camera`,
    /// zero faces left behind at 1x in the main scene, and shared
    /// lightmap/material contract invariants.
    #[test]
    fn hl2_coast_citadel_3d_skybox_extraction() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        for (name, expected_camera, min_sky_tris) in [
            ("d2_coast_01.bsp", [6784.0f32, -9664.0, -3072.0], 200usize),
            ("d3_citadel_01.bsp", [-4002.0, -5048.0, -2048.0], 100usize),
        ] {
            let path = maps.join(name);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let bytes = std::fs::read(&path).expect("read map");
            let (scene, stats) = build_scene_with_stats(&bytes).expect("map builds");
            let sky = scene.sky.as_ref().expect("sky desc present");
            assert_eq!(sky.camera, expected_camera, "{name}: sky_camera origin");
            assert!((sky.scale - 1.0 / 16.0).abs() < 1e-7, "{name}: scale");
            assert!(!sky.chunks.is_empty(), "{name}: sky chunks extracted");
            assert_eq!(stats.sky_chunks, sky.chunks.len(), "{name}: stats chunks");
            assert!(stats.sky_faces > 0, "{name}: sky faces");
            assert!(
                stats.sky_triangles >= min_sky_tris,
                "{name}: sky triangles {}",
                stats.sky_triangles
            );
            assert_eq!(scene.triangle_count(), stats.triangles, "{name}");
            let sky_tris: usize = sky.chunks.iter().map(|chunk| chunk.indices.len() / 3).sum();
            assert_eq!(sky_tris, stats.sky_triangles, "{name}");
            let mut max_abs = 0.0f32;
            for chunk in &sky.chunks {
                assert_eq!(chunk.uv.len(), chunk.positions.len(), "{name}");
                assert!(
                    chunk
                        .material
                        .as_deref()
                        .is_some_and(|m| m != "tools/toolsskybox" && !is_tool_material(m)),
                    "{name}: sky shell/tool material leaked: {:?}",
                    chunk.material
                );
                for pos in &chunk.positions {
                    assert!(pos.iter().all(|c| c.is_finite()), "{name}: finite sky pos");
                    max_abs = max_abs
                        .max(pos[0].abs())
                        .max(pos[1].abs())
                        .max(pos[2].abs());
                }
                if let Some(page) = chunk.lightmap_page {
                    assert!((page as usize) < scene.lightmap_pages.len());
                    assert_eq!(chunk.lm_uv.len(), chunk.positions.len());
                } else {
                    assert!(chunk.lm_uv.is_empty());
                }
            }
            // Skybox-space coordinates are offsets around the
            // sky_camera origin, not world coordinates: coast stays
            // within ~2.7k; citadel's gigantic tower skybox reaches
            // ~7.8k but is still well inside the ~20k world span.
            assert!(
                max_abs < 12000.0,
                "{name}: sky coords not offset? {max_abs}"
            );
            eprintln!(
                "{name}: sky_faces={} sky_tris={} sky_chunks={} sky_materials={:?} max_abs={max_abs}",
                stats.sky_faces,
                stats.sky_triangles,
                stats.sky_chunks,
                sky.chunks
                    .iter()
                    .filter_map(|c| c.material.as_deref())
                    .collect::<std::collections::BTreeSet<_>>()
            );
        }
    }

    /// M7b HL2: coast `env_sun` (angles "0 235 0" + pitch "-25",
    /// rendercolor 255 244 213, HDRColorScale .5, size 24) and its
    /// bare `env_tonemap_controller`; trainstation has a bare
    /// tonemap controller but NO `env_sun`; detail-sprite chunks are
    /// Sprite-tagged billboards; world-light census (lump 54 =
    /// lump 15 bytes / 88); pre-existing overlay/water/terrain
    /// counts unchanged.
    #[test]
    fn hl2_env_sun_tonemap_sprites_worldlights() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        // --- d2_coast_01 ---
        let coast = maps.join("d2_coast_01.bsp");
        if coast.exists() {
            let bytes = std::fs::read(&coast).expect("read coast");
            let (scene, stats) = build_scene_with_stats(&bytes).expect("coast builds");
            let sun = scene.sun.expect("coast env_sun present");
            eprintln!(
                "coast M7b: sun direction={:?} color={:?} size={} tonemap={:?} \
                 sprite_chunks={} detail_sprites={} world_lights={} \
                 overlays={} water_faces={} displacement_faces={}",
                sun.direction,
                sun.color,
                sun.size,
                scene.tonemap,
                scene
                    .chunks
                    .iter()
                    .filter(|c| c.surface == SurfaceKind::Sprite)
                    .count(),
                stats.detail_sprites,
                stats.world_lights,
                stats.overlays,
                stats.water_faces,
                stats.displacement_faces,
            );
            assert_dir_close(sun.direction, [0.51984, 0.7424, 0.42262], "coast sun");
            assert_eq!(sun.color[0], 0.5);
            assert!(
                (sun.color[1] - 244.0 / 255.0 * 0.5).abs() < 1e-6,
                "{:?}",
                sun.color
            );
            assert!(
                (sun.color[2] - 213.0 / 255.0 * 0.5).abs() < 1e-6,
                "{:?}",
                sun.color
            );
            assert_eq!(sun.size, 24.0);
            let tm = scene.tonemap.expect("coast tonemap controller present");
            assert_eq!(
                (
                    tm.exposure,
                    tm.percent_target,
                    tm.min_log_lum,
                    tm.max_log_lum,
                    tm.rate
                ),
                (1.0, 0.5, -8.0, -1.0, 1.0),
                "bare coast controller -> defaults"
            );
            assert_eq!(stats.world_lights, 62, "coast lump54 5456 bytes / 88");
            // Sprite billboards: tagged, alpha-tested, tris accounted.
            let sprite_chunks: Vec<&MeshChunk> = scene
                .chunks
                .iter()
                .filter(|c| c.surface == SurfaceKind::Sprite)
                .collect();
            assert!(!sprite_chunks.is_empty(), "coast sprite chunks > 0");
            assert!(stats.detail_sprites > 0, "coast detail sprites > 0");
            for chunk in &sprite_chunks {
                assert_eq!(chunk.alpha_test, Some(0.5));
                assert!(!chunk.translucent);
                assert!(chunk.tint.is_some(), "coast sprite chunk tint set");
                assert!(chunk.vertex_light.is_empty());
            }
            assert_eq!(
                sprite_chunks
                    .iter()
                    .map(|c| c.indices.len() / 3)
                    .sum::<usize>(),
                stats.detail_triangles,
                "sprite chunk tris == detail_triangles"
            );
            // Existing counts unchanged in kind: terrain still
            // tessellates, water stats still agree with chunks.
            assert!(stats.displacement_faces > 0, "coast terrain present");
            let water_tris: usize = scene
                .chunks
                .iter()
                .filter(|c| c.surface == SurfaceKind::Water)
                .map(|c| c.indices.len() / 3)
                .sum();
            assert_eq!(water_tris, stats.water_triangles, "coast water unchanged");
            assert_eq!(scene.triangle_count(), stats.triangles);
        } else {
            eprintln!("skipping: {} not found", coast.display());
        }
        // --- d1_trainstation_01 ---
        let station = maps.join("d1_trainstation_01.bsp");
        if station.exists() {
            let bytes = std::fs::read(&station).expect("read trainstation");
            let (scene, stats) = build_scene_with_stats(&bytes).expect("trainstation builds");
            eprintln!(
                "trainstation M7b: sun={:?} tonemap={:?} sprite_chunks={} \
                 world_lights={} overlays={}",
                scene.sun,
                scene.tonemap,
                scene
                    .chunks
                    .iter()
                    .filter(|c| c.surface == SurfaceKind::Sprite)
                    .count(),
                stats.world_lights,
                stats.overlays,
            );
            assert!(
                scene.sun.is_none(),
                "trainstation has no env_sun (verified census)"
            );
            let tm = scene
                .tonemap
                .expect("trainstation tonemap controller present");
            assert_eq!(
                (
                    tm.exposure,
                    tm.percent_target,
                    tm.min_log_lum,
                    tm.max_log_lum,
                    tm.rate
                ),
                (1.0, 0.5, -8.0, -1.0, 1.0),
                "bare trainstation controller -> defaults"
            );
            assert_eq!(stats.world_lights, 535, "trainstation lump54 47080 / 88");
            assert_eq!(stats.overlays, 22, "overlay census unchanged");
            assert!(
                scene
                    .chunks
                    .iter()
                    .any(|c| c.surface == SurfaceKind::Sprite),
                "trainstation sprite chunks > 0"
            );
            assert_eq!(scene.triangle_count(), stats.triangles);
        } else {
            eprintln!("skipping: {} not found", station.display());
        }
    }

    /// Tool-material faces never reach chunks (live orange
    /// TOOLS/TOOLSTRIGGER plane bug): coast has trigger/tool
    /// brush faces in the lump; none may be drawn.
    #[test]
    fn hl2_coast_no_tool_material_chunks() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d2_coast_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read coast");
        let (scene, stats) = build_scene_with_stats(&bytes).expect("coast builds");
        eprintln!(
            "coast tools: tool_faces_skipped={} sky_skipped={} triangles={} chunks={} \
             overlays={} overlay_tris={} overlay_faces_skipped={}",
            stats.tool_faces_skipped,
            stats.skipped,
            stats.triangles,
            scene.chunks.len(),
            stats.overlays,
            stats.overlay_tris,
            stats.overlay_faces_skipped
        );
        for chunk in &scene.chunks {
            assert_eq!(chunk.uv.len(), chunk.positions.len(), "coast invariant");
            let material = chunk.material.as_deref().expect("material set");
            assert!(
                !material.eq_ignore_ascii_case("tools/toolstrigger"),
                "no TOOLS/TOOLSTRIGGER chunk may be drawn (incl. overlays): {material}"
            );
            assert!(
                !is_tool_material(material),
                "tool material chunk must never be drawn: {material}"
            );
            assert_ne!(
                material, "tools/toolsskybox",
                "skybox shell must never be drawn"
            );
        }
        assert_eq!(scene.triangle_count(), stats.triangles);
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

    // ---------- terrain blend (Paint Alpha) ----------

    /// Disp verts with explicit per-vertex alphas (0..255 scale):
    /// vector (0,0,1), dist = index, alpha as given.
    fn disp_verts_bytes_alphas(alphas: &[f32]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(alphas.len() * 20);
        for (i, &alpha) in alphas.iter().enumerate() {
            for c in [0.0f32, 0.0, 1.0] {
                bytes.extend_from_slice(&c.to_le_bytes());
            }
            bytes.extend_from_slice(&(i as f32).to_le_bytes());
            bytes.extend_from_slice(&alpha.to_le_bytes());
        }
        bytes
    }

    /// One-quad displacement BSP with custom disp-vert bytes.
    fn disp_bsp_with_verts(verts: Vec<u8>) -> Vec<u8> {
        let (vertices, edges, surfedges) = quad_parts();
        make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[face_record_disp(
                0,
                4,
                0,
                0,
                [0, 255, 255, 255],
                -1,
                [0, 0],
                [0, 0],
            )],
            &[(0, 1)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[
                (
                    asset_bsp::LUMP_DISPINFO,
                    dispinfo_record(2, 0, 0, [0.0, 0.0, 0.0]),
                ),
                (asset_bsp::LUMP_DISP_VERTS, verts),
            ],
        )
    }

    #[test]
    fn synthetic_displacement_paint_alpha_becomes_blend_weights() {
        // 25 grid verts painted 0, 255/24, ..., 255 (0..255 scale):
        // blend weights must be alpha/255 in grid order, parallel
        // to positions/uv.
        let alphas: Vec<f32> = (0..25).map(|i| i as f32 * 255.0 / 24.0).collect();
        let bytes = disp_bsp_with_verts(disp_verts_bytes_alphas(&alphas));
        let (scene, stats) = build_scene_with_stats(&bytes).expect("disp builds");
        assert_eq!(stats.displacement_faces, 1);
        assert_eq!(scene.chunks.len(), 1);
        let chunk = &scene.chunks[0];
        assert_eq!(chunk.positions.len(), 25);
        assert_eq!(chunk.uv.len(), 25);
        assert_eq!(chunk.blend.len(), 25, "blend parallel to positions");
        for (i, &w) in chunk.blend.iter().enumerate() {
            let expected = i as f32 / 24.0;
            assert!(
                (w - expected).abs() < 1e-6,
                "vert {i}: blend {w} != {expected}"
            );
            assert!((0.0..=1.0).contains(&w));
        }
        assert_eq!(chunk.blend[0], 0.0);
        assert_eq!(chunk.blend[24], 1.0);
    }

    #[test]
    fn synthetic_flat_and_disp_same_material_split_blend_chunks() {
        // Same material/page: the flat face's chunk keeps `blend`
        // empty; the displacement face gets its own chunk with
        // parallel weights (chunk-key has_blend split).
        let (vertices, edges, _) = quad_parts();
        let surfedges = [1, -2, 3, -4, 1, -2, 3, -4];
        let alphas: Vec<f32> = (0..25).map(|i| i as f32 * 255.0 / 24.0).collect();
        let bytes = make_bsp_lit(
            &vertices,
            &edges,
            &surfedges,
            &[
                face_record_disp(0, 4, 0, 0, [0, 255, 255, 255], -1, [0, 0], [0, 0]),
                face_record(4, 4, 0),
            ],
            &[(0, 2)],
            &[texinfo_record(
                [0.25, 0.0, 0.0, 0.0],
                [0.0, 0.25, 0.0, 0.0],
                0,
                0,
            )],
            &[texdata_record(0, 64, 128)],
            &["DEV/DEFAULT"],
            &[
                (
                    asset_bsp::LUMP_DISPINFO,
                    dispinfo_record(2, 0, 0, [0.0, 0.0, 0.0]),
                ),
                (asset_bsp::LUMP_DISP_VERTS, disp_verts_bytes_alphas(&alphas)),
            ],
        );
        let (scene, stats) = build_scene_with_stats(&bytes).expect("mixed builds");
        assert_eq!(stats.displacement_faces, 1);
        assert_eq!(scene.chunks.len(), 2, "flat + blend chunks split");
        let flat = scene
            .chunks
            .iter()
            .find(|c| c.blend.is_empty())
            .expect("flat chunk with empty blend");
        let blended = scene
            .chunks
            .iter()
            .find(|c| !c.blend.is_empty())
            .expect("disp chunk with blend weights");
        assert_eq!(flat.positions.len(), 4);
        assert_eq!(blended.positions.len(), 25);
        assert_eq!(blended.blend.len(), blended.positions.len());
        assert_eq!(blended.uv.len(), blended.positions.len());
        assert_eq!(blended.blend[24], 1.0);
    }

    /// HL2-gated (DEFECT 1 regression, geometry half): coast's
    /// emitted sprite UV rects must be exactly the 8 distinct
    /// `detail/detailsprites` rects from the shipped dict
    /// (identified via base-HL2 512² atlas crops + `detail.vbsp`
    /// coastline sets; see the asset-bsp audit test), inside `[0, 1]`,
    /// with the shipped per-rect placement counts. The
    /// (0.563477,0.563477) seed-head grass tile (589) is genuine shipped
    /// `coastline_redgrass01` Model7 content, not a remapping bug; the
    /// earlier sunflower appearance came from Lost Coast's 1024² atlas
    /// overriding base HL2 in `engine-assets` (fixed by game-aware mounts,
    /// pinned by the `engine-assets` gated atlas test).
    #[test]
    fn hl2_coast_sprite_rects_match_dict_and_bounds() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d2_coast_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read coast");
        let (scene, stats) = build_scene_with_stats(&bytes).expect("coast builds");
        assert_eq!(stats.detail_sprites, 16_731);
        assert_eq!(stats.detail_skipped, 0);
        let mut rects: std::collections::BTreeMap<(i64, i64, i64, i64), usize> =
            std::collections::BTreeMap::new();
        for chunk in &scene.chunks {
            assert!(chunk.blend.is_empty() || chunk.blend.len() == chunk.positions.len());
            if chunk.alpha_test != Some(0.5) {
                continue;
            }
            assert_eq!(chunk.material.as_deref(), Some("detail/detailsprites"));
            assert!(chunk.blend.is_empty(), "sprite chunks carry no blend");
            for quad in chunk.uv.chunks_exact(4) {
                let u0 = quad.iter().map(|q| q[0]).fold(f32::INFINITY, f32::min);
                let u1 = quad.iter().map(|q| q[0]).fold(f32::NEG_INFINITY, f32::max);
                let v0 = quad.iter().map(|q| q[1]).fold(f32::INFINITY, f32::min);
                let v1 = quad.iter().map(|q| q[1]).fold(f32::NEG_INFINITY, f32::max);
                for q in quad {
                    assert!(
                        (0.0..=1.0).contains(&q[0]) && (0.0..=1.0).contains(&q[1]),
                        "sprite UV {q:?} outside atlas [0,1]"
                    );
                }
                let key = (
                    (u0 * 1e6).round() as i64,
                    (v0 * 1e6).round() as i64,
                    (u1 * 1e6).round() as i64,
                    (v1 * 1e6).round() as i64,
                );
                *rects.entry(key).or_default() += 1;
            }
        }
        let expected: [((i64, i64, i64, i64), usize); 8] = [
            ((977, 977, 249_023, 249_023), 1619), // tile (0,0): sprites 4+8
            ((977, 563_477, 249_023, 811_523), 585), // tile (0,288): sprite 9
            ((282_227, 977, 530_273, 249_023), 4053), // tile (144,0): sprite 3
            ((282_227, 282_227, 530_273, 530_273), 3413), // tile (144,144): sprites 1+5
            ((282_227, 563_477, 530_273, 811_523), 1198), // tile (144,288): sprite 6
            ((563_477, 977, 811_523, 249_023), 4224), // tile (288,0): sprite 0
            ((563_477, 282_227, 811_523, 530_273), 1050), // tile (288,144): sprite 2
            ((563_477, 563_477, 811_523, 811_523), 589), // tile (288,288): sprite 7
        ];
        assert_eq!(
            rects.len(),
            expected.len(),
            "distinct coast rects: {rects:?}"
        );
        for (key, count) in expected {
            assert_eq!(rects.get(&key), Some(&count), "rect {key:?}");
        }
        eprintln!(
            "coast sprites: {} quads, {} distinct atlas rects, all inside [0,1]",
            stats.detail_sprites,
            rects.len()
        );
    }

    /// HL2-gated (DEFECT 2): coast and trainstation displacement
    /// chunks must carry non-empty Paint Alpha blend weights in
    /// `[0, 1]`, parallel to positions; flat chunks stay empty.
    /// Prints coverage stats.
    #[test]
    fn hl2_disp_blend_weights_coast_and_trainstation() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        for name in ["d2_coast_01.bsp", "d1_trainstation_01.bsp"] {
            let path = maps.join(name);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let bytes = std::fs::read(&path).expect("read map");
            let (scene, stats) = build_scene_with_stats(&bytes).expect("map builds");
            let mut blend_chunks = 0usize;
            let mut blend_verts = 0usize;
            let mut nonzero = 0usize;
            let mut intermediate = 0usize;
            let mut full = 0usize;
            for chunk in &scene.chunks {
                assert_eq!(chunk.uv.len(), chunk.positions.len(), "{name}");
                assert!(
                    chunk.blend.is_empty() || chunk.blend.len() == chunk.positions.len(),
                    "{name}: blend/positions parallel invariant"
                );
                if chunk.blend.is_empty() {
                    continue;
                }
                blend_chunks += 1;
                for &w in &chunk.blend {
                    assert!((0.0..=1.0).contains(&w), "{name}: blend {w} outside [0,1]");
                    blend_verts += 1;
                    if w > 0.0 {
                        nonzero += 1;
                    }
                    if w > 0.0 && w < 1.0 {
                        intermediate += 1;
                    }
                    if w == 1.0 {
                        full += 1;
                    }
                }
            }
            eprintln!(
                "{name}: disp_faces={} blend_chunks={} blend_verts={} nonzero={} \
                 intermediate={} full={}",
                stats.displacement_faces, blend_chunks, blend_verts, nonzero, intermediate, full
            );
            assert!(
                blend_chunks > 0,
                "{name}: some displacement chunk has blend"
            );
            assert!(blend_verts > 0 && nonzero > 0, "{name}: painted weights");
            assert!(intermediate > 0, "{name}: gradient weights exist");
            if name == "d1_trainstation_01.bsp" {
                // 3 power-3 disps x 81 verts; shipped census:
                // 75 nonzero Paint Alpha verts (asset-bsp audit).
                assert_eq!(stats.displacement_faces, 3);
                assert_eq!(blend_verts, 243, "trainstation: all 3 disp grids blended");
                assert_eq!(nonzero, 75, "trainstation: shipped nonzero census");
            }
            if name == "d2_coast_01.bsp" {
                assert_eq!(stats.displacement_faces, 211);
                assert!(full > 0, "coast: fully second-texture verts exist");
            }
        }
    }

    // ---------- P39: fog_volume entities + leaf-water underwater volumes ----------

    fn kv_entity(pairs: &[(&str, &str)]) -> EntityEntry {
        EntityEntry {
            fields: asset_kv::KvObject {
                entries: pairs
                    .iter()
                    .map(|(k, v)| (k.to_string(), asset_kv::KvValue::Str(v.to_string())))
                    .collect(),
            },
        }
    }

    #[test]
    fn fog_volumes_from_entities_transform_brush_models_and_resolve_targets() {
        let brush = DModel {
            mins: [-10.0, -20.0, -30.0],
            maxs: [10.0, 20.0, 30.0],
            origin: [0.0; 3],
            headnode: -1,
            firstface: 0,
            numfaces: 0,
        };
        let model0 = DModel {
            mins: [-1.0; 3],
            maxs: [1.0; 3],
            origin: [0.0; 3],
            headnode: 0,
            firstface: 0,
            numfaces: 0,
        };
        let entities = vec![
            kv_entity(&[
                ("classname", "env_fog_controller"),
                ("targetname", "Alpha"),
                ("spawnflags", "0"),
                ("fogenable", "1"),
                ("fogcolor", "255 0 0"),
                ("fogstart", "10"),
                ("fogend", "100"),
            ]),
            kv_entity(&[
                ("classname", "fog_volume"),
                ("model", "*1"),
                ("origin", "100 200 300"),
                ("angles", "0 0 0"),
                ("fogname", "alpha"),
            ]),
            kv_entity(&[
                ("classname", "fog_volume"),
                ("model", "*1"),
                ("origin", "0 0 0"),
                ("angles", "0 90 0"),
                ("fogname", "missing"),
            ]),
            // Model 0 / missing / unparsable models are skipped.
            kv_entity(&[("classname", "fog_volume"), ("model", "*0")]),
            kv_entity(&[("classname", "fog_volume"), ("model", "nope")]),
        ];
        let volumes = fog_volumes_from_entities(&entities, &[model0, brush]);
        assert_eq!(volumes.len(), 2, "only the two valid brush volumes");
        assert_eq!(volumes[0].mins, [90.0, 180.0, 270.0]);
        assert_eq!(volumes[0].maxs, [110.0, 220.0, 330.0]);
        let fog = volumes[0]
            .fog
            .expect("targetname match is case-insensitive");
        assert!(fog.enabled);
        assert_eq!(fog.color, [1.0, 0.0, 0.0]);
        assert_eq!(fog.start, 10.0);
        assert_eq!(fog.end, 100.0);
        // Unknown fogname -> None (base fog fallback), rotated AABB swaps
        // the 20-wide x extent with the 40-wide y extent around the origin.
        assert!(volumes[1].fog.is_none());
        assert!((volumes[1].mins[0] + 20.0).abs() < 1e-4, "{:?}", volumes[1]);
        assert!((volumes[1].maxs[0] - 20.0).abs() < 1e-4);
        assert!((volumes[1].mins[1] + 10.0).abs() < 1e-4);
        assert!((volumes[1].maxs[1] - 10.0).abs() < 1e-4);
        assert_eq!(volumes[1].mins[2], -30.0);
        assert_eq!(volumes[1].maxs[2], 30.0);
    }

    /// P39 HL2 content: shipped `d1_canals_06` carries ten leaf-water
    /// records in lump 36 (120 bytes) referenced by leaf
    /// `leaf_water_data_id`; the scene builder turns referenced leaves
    /// into finite underwater volumes with resolved surface materials.
    #[test]
    fn hl2_canals_underwater_volumes_extracted() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_canals_06.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read canals_06");
        let (scene, _) = build_scene_with_stats(&bytes).expect("canals_06 builds");
        let volumes = &scene.underwater_volumes;
        assert!(
            !volumes.is_empty(),
            "canals_06 lump 36 records must produce underwater volumes"
        );
        let named = volumes
            .iter()
            .filter(|v| v.surface_material.as_deref().is_some_and(|m| !m.is_empty()))
            .count();
        eprintln!(
            "canals_06 underwater volumes={} named={} first={:?}",
            volumes.len(),
            named,
            volumes.first()
        );
        assert!(named > 0, "surface texinfo resolves to a material name");
        for volume in volumes {
            assert!(volume.mins.iter().all(|v| v.is_finite()));
            assert!(volume.maxs.iter().all(|v| v.is_finite()));
            assert!(volume.surface_z.is_finite() && volume.min_z.is_finite());
            for axis in 0..3 {
                assert!(
                    volume.mins[axis] <= volume.maxs[axis],
                    "inverted underwater leaf bbox {volume:?}"
                );
            }
            assert!(
                volume.surface_z >= volume.min_z,
                "water surface below leaf floor {volume:?}"
            );
            assert!(volume.fog.is_none(), "fog is wired by the app from VMTs");
        }
    }

    /// P21 routing helper: on `d2_coast_01` the `sky_camera` leaf area
    /// (area 2) contains the sky_camera origin and excludes a main-world
    /// info_player_start spot; non-finite queries are rejected.
    #[test]
    fn hl2_coast_sky_region_contains_skybox_and_excludes_main_world() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d2_coast_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read coast");
        let bsp = BspFile::parse(&bytes).expect("coast parses");
        let region = sky_region(&bsp).expect("coast has a 3D skybox region");
        assert_eq!(region.area, 2);
        assert_eq!(region.origin, [6784.0, -9664.0, -3072.0]);
        assert!(
            sky_region_contains(&bsp, &region, region.origin),
            "sky_camera origin lies in its own leaf area"
        );
        assert!(!sky_region_contains(&bsp, &region, [f32::NAN, 0.0, 0.0]));
        let entities = bsp.entities().expect("entities");
        let spawn = entities
            .iter()
            .find(|e| entity_is(e, "info_player_start"))
            .and_then(|e| e.origin())
            .unwrap_or([0.0, 0.0, 0.0]);
        assert!(
            !sky_region_contains(&bsp, &region, spawn),
            "main-world spawn {spawn:?} must not be routed into the sky"
        );
    }
}
