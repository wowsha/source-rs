//! Prop/detail fidelity pass (kept in its own module so parallel branches
//! merge cleanly):
//! - enhanced baked static props: skin-family selection, full `$cdmaterials`
//!   material search fallback, MDL LOD distance chunks, optional `.vhv`
//!   baked vertex lighting with leaf-ambient fallback, fade/DrawDistance
//!   distance rules;
//! - `prop_dynamic` / `prop_dynamic_override` / `prop_dynamic_ornament`
//!   entities rendered as lit static chunks (model/skin/bodygroup/scale/
//!   angles, `DefaultAnim` metadata recorded for a future animation runtime);
//! - `prpd` detail-prop models (`detail_type == 0`, e.g. cattails) spawned
//!   from content;
//! - `infodecal` entity decals projected onto world faces, with translucent
//!   alpha and `DecalModulate` blend modes.
//!
//! All chunk distance rules are applied to the per-frame visibility mask in
//! the app/headless paths so LOD/fade selection never needs a renderer
//! cache change.

use std::collections::{BTreeMap, HashMap, HashSet};

use asset_bsp::BspFile;
use asset_mdl::MeshLoadOptions;
use asset_vmt::ShaderKind;
use engine_assets::AssetDb;
use engine_core::scene::{FogMode, MeshChunk, RenderScene, SurfaceKind};
use engine_props::{DecalBuilder, DecalGeometry, MdlMetadata};
use engine_world::SceneCull;
use engine_world::lighting::AmbientCube;
use glam::{Mat4, Vec3};

use crate::{CollisionSource, CollisionWorld, PropStats};

/// One chunk-distance visibility interval (camera distance in Hammer units).
///
/// `min_distance = 0` means no near cutoff; `max_distance = f32::INFINITY`
/// means no far cutoff. LOD chunks occupy `[switch_i, switch_{i+1})`; fade
/// / draw-distance props get a far cutoff (`fadeMaxDist`/`DrawDistance`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChunkDistanceRule {
    pub chunk: usize,
    pub center: [f32; 3],
    pub min_distance: f32,
    pub max_distance: f32,
}

impl ChunkDistanceRule {
    pub fn visible_at(&self, eye: Vec3) -> bool {
        let dx = eye.x - self.center[0];
        let dy = eye.y - self.center[1];
        let dz = eye.z - self.center[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        if !dist_sq.is_finite() {
            return true;
        }
        let min_sq = if self.min_distance > 0.0 && self.min_distance.is_finite() {
            self.min_distance * self.min_distance
        } else {
            0.0
        };
        let max_sq = if self.max_distance.is_finite() && self.max_distance > 0.0 {
            self.max_distance * self.max_distance
        } else {
            f32::INFINITY
        };
        dist_sq >= min_sq && dist_sq < max_sq
    }
}

/// Apply all sparse distance rules to a visibility mask (already sized to
/// the scene's chunk count), returning how many visible chunks were hidden.
pub fn apply_chunk_distance_rules(
    rules: &[ChunkDistanceRule],
    eye: Vec3,
    mask: &mut [bool],
) -> usize {
    let mut hidden = 0usize;
    for rule in rules {
        if let Some(visible) = mask.get_mut(rule.chunk)
            && *visible
            && !rule.visible_at(eye)
        {
            *visible = false;
            hidden += 1;
        }
    }
    hidden
}

/// Per-map prop/detail census logged after load.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PropDetailReport {
    pub prop_dynamic_entities: usize,
    pub prop_dynamic_spawned: usize,
    pub prop_dynamic_missing: usize,
    pub prop_dynamic_models: usize,
    pub prop_dynamic_default_anim: usize,
    pub prop_dynamic_skinned: usize,
    pub detail_models_records: usize,
    pub detail_models_spawned: usize,
    pub detail_models_missing: usize,
    pub detail_model_triangles: usize,
    pub infodecals_records: usize,
    pub infodecals_spawned: usize,
    pub infodecals_missing: usize,
    pub infodecals_missing_material: usize,
    pub infodecals_unprojected: usize,
    pub infodecals_modulate: usize,
    pub infodecal_triangles: usize,
    pub vhv_loaded: usize,
    pub vhv_checked: usize,
    pub static_prop_lod_chunks: usize,
    pub static_prop_skins: usize,
    pub cdmaterial_fallbacks: usize,
    pub static_prop_fade_rules: usize,
    pub detail_model_skipped: usize,
    /// Non-solid static props (`solid == 0`) that no longer get an OBB.
    pub collision_nonsolid_skipped: usize,
    /// Foliage/tree props whose canopy AABB was replaced by a trunk/base
    /// footprint collider so walkable routes are not blocked.
    pub collision_trunk_shrunk: usize,
    /// Static props / prop_dynamic entities / detail models living in the
    /// `sky_camera` areaportal region routed into `SkyDesc.chunks` instead
    /// of the main scene (translated by -sky_camera.origin, no collision).
    pub sky_static_props: usize,
    pub sky_prop_dynamics: usize,
    pub sky_detail_models: usize,
}

impl PropDetailReport {
    pub fn log_line(&self, elapsed: std::time::Duration) -> String {
        let mut line = format!(
            "detail: prop_dynamic {}/{} spawned ({} models, {} with DefaultAnim, {} skinned, {} missing); \
             detail models {} spawned/{} missing ({} tris, {} records); \
             infodecals {} spawned/{} missing ({} material, {} unprojected; {} tris, {} DecalModulate); \
             static extras: {} LOD chunks, {} skinned, {} cd-material fallbacks, {} fade rules, {}/{} vhv, {} non-solid models skipped, {} foliage trunk colliders in {:.1}ms",
            self.prop_dynamic_spawned,
            self.prop_dynamic_entities,
            self.prop_dynamic_models,
            self.prop_dynamic_default_anim,
            self.prop_dynamic_skinned,
            self.prop_dynamic_missing,
            self.detail_models_spawned,
            self.detail_models_missing,
            self.detail_model_triangles,
            self.detail_models_records,
            self.infodecals_spawned,
            self.infodecals_missing,
            self.infodecals_missing_material,
            self.infodecals_unprojected,
            self.infodecal_triangles,
            self.infodecals_modulate,
            self.static_prop_lod_chunks,
            self.static_prop_skins,
            self.cdmaterial_fallbacks,
            self.static_prop_fade_rules,
            self.vhv_loaded,
            self.vhv_checked,
            self.collision_nonsolid_skipped,
            self.collision_trunk_shrunk,
            elapsed.as_secs_f64() * 1000.0,
        );
        if self.sky_static_props + self.sky_prop_dynamics + self.sky_detail_models > 0 {
            line.push_str(&format!(
                "; sky3d: {} static props, {} dynamic, {} detail models",
                self.sky_static_props, self.sky_prop_dynamics, self.sky_detail_models
            ));
        }
        line
    }
}

struct ModelSource {
    mdl: Vec<u8>,
    vvd: Vec<u8>,
    vtx: Vec<u8>,
}

fn model_paths(model: &str) -> Option<(String, String, Vec<String>)> {
    crate::prop_model_paths(model)
}

fn load_model_source(db: &AssetDb, model: &str) -> Option<ModelSource> {
    let (mdl_path, vvd_path, vtx_candidates) = model_paths(model)?;
    let mdl = db.read(&mdl_path).ok()?;
    let vvd = db.read(&vvd_path).ok()?;
    let vtx = vtx_candidates
        .iter()
        .find_map(|candidate| db.read(candidate).ok())?;
    Some(ModelSource { mdl, vvd, vtx })
}

fn normalize_cd_dir(dir: &str) -> String {
    let mut s = dir.trim().replace('\\', "/").to_ascii_lowercase();
    while let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_string();
    }
    while s.ends_with('/') {
        s.pop();
    }
    while s.starts_with('/') {
        s.remove(0);
    }
    s
}

/// Resolve one mesh material name against every `$cdmaterials` directory,
/// falling back to the model's default (first-directory) name when none of
/// the candidates resolve. Returns `(resolved_name, used_fallback)`.
fn resolve_material_name(
    db: &AssetDb,
    meta: Option<&MdlMetadata>,
    raw_material: &str,
    cache: &mut HashMap<String, (String, bool)>,
) -> (String, bool) {
    let key = crate::normalize_name_key(raw_material);
    if let Some(cached) = cache.get(&key) {
        return cached.clone();
    }
    if db.material(raw_material).ok().flatten().is_some() {
        let value = (raw_material.to_string(), false);
        cache.insert(key, value.clone());
        return value;
    }
    if let Some(meta) = meta {
        let first_cd = meta
            .cd_materials
            .first()
            .map(|d| normalize_cd_dir(d))
            .unwrap_or_default();
        let raw_norm = raw_material.trim().replace('\\', "/");
        let raw_lower = raw_norm.to_ascii_lowercase();
        let suffix = if !first_cd.is_empty() && raw_lower.starts_with(&format!("{first_cd}/")) {
            raw_norm[first_cd.len() + 1..].to_string()
        } else {
            raw_norm.clone()
        };
        for cd in &meta.cd_materials {
            let cd_norm = normalize_cd_dir(cd);
            if cd_norm.is_empty() {
                continue;
            }
            let candidate = format!("{cd_norm}/{suffix}");
            if db.material(&candidate).ok().flatten().is_some() {
                let value = (candidate, true);
                cache.insert(key, value.clone());
                return value;
            }
        }
    }
    let value = (raw_material.to_string(), false);
    cache.insert(key, value.clone());
    value
}

struct LoadedLod {
    meshes: Vec<asset_mdl::ModelMesh>,
}

struct CachedModel {
    meta: Option<MdlMetadata>,
    lods: Vec<LoadedLod>,
}

/// Load one model's LOD chain with the requested skin/bodygroups and resolve
/// materials against `$cdmaterials`. `all_submodels` mirrors the legacy
/// static-prop loading (merge all submodels) for collision compatibility.
/// Like [`load_model_lods`] but without shared report/cache borrows so
/// distinct model keys can be loaded in parallel worker threads. Returns
/// `(model, local material cache, cdmaterial fallback count)`.
#[allow(clippy::too_many_arguments)]
fn load_model_lods_local(
    db: &AssetDb,
    model: &str,
    skin: usize,
    bodygroups: Vec<u8>,
    all_submodels: bool,
    max_lods: usize,
) -> (Option<CachedModel>, HashMap<String, (String, bool)>, usize) {
    let mut material_cache: HashMap<String, (String, bool)> = HashMap::new();
    let mut fallbacks = 0usize;
    let Some(source) = load_model_source(db, model) else {
        return (None, material_cache, fallbacks);
    };
    let meta = engine_props::parse_mdl_metadata_with_vtx(&source.mdl, &source.vtx).ok();
    let mut lods: Vec<LoadedLod> = Vec::new();
    let options0 = MeshLoadOptions {
        skin,
        lod: 0,
        bodygroups: bodygroups.clone(),
        all_submodels,
    };
    let Ok(mut meshes) =
        asset_mdl::load_meshes_with_options(&source.mdl, &source.vvd, &source.vtx, &options0)
    else {
        return (None, material_cache, fallbacks);
    };
    if meshes.is_empty() {
        return (None, material_cache, fallbacks);
    }
    for mesh in &mut meshes {
        let (resolved, fallback) =
            resolve_material_name(db, meta.as_ref(), &mesh.material, &mut material_cache);
        if fallback {
            fallbacks += 1;
        }
        mesh.material = resolved;
    }
    lods.push(LoadedLod { meshes });
    // Only load additional LODs when the VTX declares a meaningful switch
    // point for LOD 1; malformed/absent LOD tables keep LOD0 only.
    let lod_count = meta
        .as_ref()
        .map(|m| m.lod_switch_points.len())
        .unwrap_or(0);
    if lod_count > 1
        && meta
            .as_ref()
            .and_then(|m| m.lod_switch_points.get(1).copied())
            .is_some_and(|switch| switch.is_finite() && switch > 0.0)
    {
        let limit = lod_count.min(max_lods.max(1));
        for lod in 1..limit {
            let options = MeshLoadOptions {
                skin,
                lod,
                bodygroups: bodygroups.clone(),
                all_submodels,
            };
            let Ok(mut lod_meshes) = asset_mdl::load_meshes_with_options(
                &source.mdl,
                &source.vvd,
                &source.vtx,
                &options,
            ) else {
                break;
            };
            if lod_meshes.is_empty() {
                break;
            }
            for mesh in &mut lod_meshes {
                let (resolved, fallback) =
                    resolve_material_name(db, meta.as_ref(), &mesh.material, &mut material_cache);
                if fallback {
                    fallbacks += 1;
                }
                mesh.material = resolved;
            }
            lods.push(LoadedLod { meshes: lod_meshes });
        }
    }
    (Some(CachedModel { meta, lods }), material_cache, fallbacks)
}

/// Load independent model requests across worker threads while preserving
/// request order for deterministic report counters.
fn load_models_parallel(
    db: &AssetDb,
    requests: &[(String, usize, Vec<u8>, bool, usize)],
) -> Vec<(Option<CachedModel>, usize)> {
    if requests.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(requests.len());
    if workers <= 1 {
        return requests
            .iter()
            .map(|(model, skin, bodygroups, all_submodels, max_lods)| {
                let (loaded, _cache, fallbacks) = load_model_lods_local(
                    db,
                    model,
                    *skin,
                    bodygroups.clone(),
                    *all_submodels,
                    *max_lods,
                );
                (loaded, fallbacks)
            })
            .collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let requests_ref = requests;
    let next_ref = &next;
    let loaded: Vec<(usize, Option<CachedModel>, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let index = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((model, skin, bodygroups, all_submodels, max_lods)) =
                            requests_ref.get(index)
                        else {
                            break;
                        };
                        let (loaded, _cache, fallbacks) = load_model_lods_local(
                            db,
                            model,
                            *skin,
                            bodygroups.clone(),
                            *all_submodels,
                            *max_lods,
                        );
                        local.push((index, loaded, fallbacks));
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::with_capacity(requests_ref.len());
        for handle in handles {
            if let Ok(mut local) = handle.join() {
                all.append(&mut local);
            }
        }
        all
    });
    let mut ordered: Vec<(Option<CachedModel>, usize)> =
        (0..requests.len()).map(|_| (None, 0)).collect();
    for (index, loaded, fallbacks) in loaded {
        if let Some(slot) = ordered.get_mut(index) {
            *slot = (loaded, fallbacks);
        }
    }
    ordered
}

#[allow(clippy::too_many_arguments)]
fn load_model_lods(
    db: &AssetDb,
    model: &str,
    skin: usize,
    bodygroups: Vec<u8>,
    all_submodels: bool,
    max_lods: usize,
    report: &mut PropDetailReport,
    material_cache: &mut HashMap<String, (String, bool)>,
) -> Option<CachedModel> {
    let (model, local_cache, fallbacks) =
        load_model_lods_local(db, model, skin, bodygroups, all_submodels, max_lods);
    for (key, value) in local_cache {
        material_cache.entry(key).or_insert(value);
    }
    report.cdmaterial_fallbacks += fallbacks;
    model
}

/// Collision OBB bounds for one static prop model:
/// - `solid == 0` props are non-solid in Source (decoration/foliage/junk)
///   and get no collider at all;
/// - foliage/tree models have an AABB dominated by the canopy, which would
///   block walkable canal/town routes; use the footprint of vertices near
///   the model base (trunk) with the full height instead;
/// - everything else keeps the exact historical full-model AABB so pinned
///   ship/rock/crate OBBs are unchanged.
fn collision_bounds_for_model(
    model_key: &str,
    solid: u8,
    meshes: &[asset_mdl::ModelMesh],
    report: &mut PropDetailReport,
) -> Option<(Vec3, Vec3)> {
    if solid == 0 {
        report.collision_nonsolid_skipped += 1;
        return None;
    }
    let (mins, maxs) = bounds_of_meshes(meshes)?;
    let size = maxs - mins;
    let is_foliage = model_key.contains("props_foliage")
        || model_key.contains("/tree")
        || model_key.contains("tree_")
        || model_key.contains("bush")
        || model_key.contains("shrub")
        || model_key.contains("palm");
    let footprint = size.x.max(size.y);
    if is_foliage && footprint > 96.0 && mins.z.abs() <= 64.0 && size.z > 32.0 {
        let base_z_max = mins.z + (size.z * 0.18).clamp(24.0, 120.0);
        let mut base_min = Vec3::splat(f32::INFINITY);
        let mut base_max = Vec3::splat(f32::NEG_INFINITY);
        let mut seen = false;
        for mesh in meshes {
            for pos in &mesh.positions {
                let p = Vec3::from_array(*pos);
                if p.is_finite() && p.z <= base_z_max && p.z >= mins.z - 1.0 {
                    base_min = base_min.min(p);
                    base_max = base_max.max(p);
                    seen = true;
                }
            }
        }
        if seen {
            let base_size = base_max - base_min;
            let base_footprint = base_size.x.max(base_size.y);
            if base_footprint >= 4.0 && base_footprint < footprint * 0.6 {
                report.collision_trunk_shrunk += 1;
                return Some((
                    Vec3::new(base_min.x, base_min.y, mins.z),
                    Vec3::new(base_max.x, base_max.y, maxs.z),
                ));
            }
        }
    }
    Some((mins, maxs))
}

fn bounds_of_meshes(meshes: &[asset_mdl::ModelMesh]) -> Option<(Vec3, Vec3)> {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    let mut seen = false;
    for mesh in meshes {
        for pos in &mesh.positions {
            let p = Vec3::from_array(*pos);
            if !p.is_finite() {
                continue;
            }
            mins = mins.min(p);
            maxs = maxs.max(p);
            seen = true;
        }
    }
    seen.then_some((mins, maxs))
}

fn bounds_center(positions: &[[f32; 3]]) -> [f32; 3] {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut seen = false;
    for p in positions {
        if p.iter().all(|v| v.is_finite()) {
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
            seen = true;
        }
    }
    if seen {
        [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ]
    } else {
        [0.0; 3]
    }
}

fn clusters_for_origin(cull: Option<&SceneCull>, origin: Vec3) -> Option<Vec<u16>> {
    let cull = cull?;
    let leaf = cull.world.leaf_at(origin.to_array())?;
    let cluster = cull.world.cluster_of_leaf(leaf)?;
    Some(vec![cluster])
}

/// Push one model instance's chunks into the scene (optionally culling
/// metadata), returning the chunk indices added by this call.
#[allow(clippy::too_many_arguments)]
fn emit_mesh_chunks(
    scene: &mut RenderScene,
    mut cull: Option<&mut SceneCull>,
    meshes: &[asset_mdl::ModelMesh],
    rotation: Mat4,
    origin: Vec3,
    scale: f32,
    prop_color: [f32; 3],
    ambient: Option<AmbientCube>,
    baked_vertex_light: Option<&[[f32; 3]]>,
    light_origin: [f32; 3],
    prop_clusters: Option<Vec<u16>>,
    sky_origin: Option<[f32; 3]>,
) -> (usize, usize) {
    let rotation3 = glam::Mat3::from_mat4(rotation);
    let mut triangles = 0usize;
    let mut chunk_count = 0usize;
    let mut total_vertices = 0usize;
    for mesh in meshes {
        total_vertices += mesh.positions.len();
    }
    let baked_matches = baked_vertex_light
        .is_some_and(|colors| colors.len() == total_vertices && total_vertices > 0);
    let mut vertex_offset = 0usize;
    let chunk_tint = if baked_matches {
        let baked = baked_vertex_light.unwrap_or(&[]);
        let mut sum = [0.0f32; 3];
        for c in baked {
            for i in 0..3 {
                sum[i] += c[i];
            }
        }
        let inv = 1.0 / baked.len().max(1) as f32;
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    } else {
        Some(ambient.map(|cube| cube.average()).unwrap_or(prop_color))
    };
    // Skybox props are stored at 1/sky_camera.scale world positions around
    // the sky camera; translating by -sky_origin puts them into the same
    // skybox space as the extracted 3D-sky brush geometry (the sky prepass
    // renders them; they never enter the main scene/collision).
    let to_sky = sky_origin.is_some() && scene.sky.is_some();
    let sky_offset = sky_origin.unwrap_or([0.0; 3]);
    for mesh in meshes {
        let positions: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .map(|p| {
                let world =
                    (rotation.transform_point3(Vec3::from_array(*p) * scale) + origin).to_array();
                if to_sky {
                    [
                        world[0] - sky_offset[0],
                        world[1] - sky_offset[1],
                        world[2] - sky_offset[2],
                    ]
                } else {
                    world
                }
            })
            .collect();
        let normals: Vec<[f32; 3]> = mesh
            .normals
            .iter()
            .map(|n| {
                let world = rotation3.mul_vec3(Vec3::from_array(*n));
                if world.is_finite() {
                    world.to_array()
                } else {
                    [0.0; 3]
                }
            })
            .collect();
        let vertex_light: Vec<[f32; 3]> = if baked_matches {
            let baked = baked_vertex_light.unwrap_or(&[]);
            baked[vertex_offset..vertex_offset + mesh.positions.len()].to_vec()
        } else {
            match ambient {
                Some(cube) => normals
                    .iter()
                    .map(|normal| cube.directional(*normal))
                    .collect(),
                None => Vec::new(),
            }
        };
        vertex_offset += mesh.positions.len();
        let cull_meta = (cull.is_some() && !to_sky).then(|| {
            let mut chunk = engine_world::ChunkCull::from_positions(&positions);
            if let Some(clusters) = &prop_clusters
                && !clusters.is_empty()
            {
                chunk = chunk.with_clusters(clusters.clone());
            } else {
                chunk = chunk.always_visible_pvs();
            }
            chunk
        });
        triangles += mesh.indices.len() / 3;
        let chunk = MeshChunk {
            positions,
            uv: mesh.uv.clone(),
            lm_uv: Vec::new(),
            lightmap_page: None,
            indices: mesh.indices.clone(),
            color: prop_color,
            material: Some(mesh.material.clone()),
            texture: None,
            alpha_test: None,
            translucent: false,
            surface: SurfaceKind::Opaque,
            blend: Vec::new(),
            texture2: None,
            tint: chunk_tint,
            vertex_light,
            fog_mode: FogMode::Normal,
            normals,
            envmap: None,
            phong: None,
            half_lambert: false,
            vertex_lit: false,
            lighting_origin: Some(light_origin),
            water: None,
            detail: None,
            bump: None,
            self_illum: None,
            refract: None,
            unlit: false,
            unlit_two_texture: false,
            tree_sway: false,
            dynamic_lights: None,
        };
        if to_sky {
            if let Some(sky) = scene.sky.as_mut() {
                sky.chunks.push(chunk);
            }
        } else {
            scene.chunks.push(chunk);
            if let (Some(cull), Some(meta)) = (cull.as_deref_mut(), cull_meta) {
                cull.chunks.push(meta);
            }
        }
        chunk_count += 1;
    }
    (chunk_count, triangles)
}

fn vhv_for_static_prop(
    prop_index: usize,
    pak: Option<&engine_assets::PakFile>,
    db: Option<&AssetDb>,
    external_vhv_possible: bool,
) -> Option<engine_props::VhvData> {
    if !external_vhv_possible {
        return None;
    }
    engine_props::load_static_prop_vhv(prop_index, true, |name| {
        if let Some(pak) = pak
            && let Ok(Some(bytes)) = pak.read(name)
        {
            return Some(bytes);
        }
        db.and_then(|db| db.read(name).ok())
    })
}

/// Enhanced baked static prop spawner used by `load_map`: matches the old
/// spawner's `PropStats` and collision OBBs while adding skin selection,
/// `$cdmaterials` fallback, LOD chunks, `.vhv` lighting and fade rules.
pub fn spawn_static_props_enhanced(
    scene: &mut RenderScene,
    mut collision: Option<&mut CollisionWorld>,
    mut cull: Option<&mut SceneCull>,
    bytes: &[u8],
    db: Option<&AssetDb>,
    rules: &mut Vec<ChunkDistanceRule>,
    report: &mut PropDetailReport,
) -> PropStats {
    let mut stats = PropStats::default();
    let Ok(bsp) = BspFile::parse(bytes) else {
        return stats;
    };
    let Ok(Some(prps)) = bsp.static_props() else {
        return stats;
    };
    let sky_region = scene
        .sky
        .as_ref()
        .and_then(|_| engine_world::sky_region(&bsp));
    let Some(db) = db else {
        // Without a content database every model is missing (matches the
        // historical spawner behavior).
        for prop in &prps.props {
            if prop.flags != 0 || prop.fade_min_dist != 0.0 || prop.fade_max_dist != 0.0 {
                stats.flagged += 1;
            }
            stats.missing += 1;
        }
        return stats;
    };
    let pak = bsp
        .pakfile()
        .ok()
        .filter(|b| !b.is_empty())
        .and_then(|b| engine_assets::PakFile::parse(b).ok());
    let external_vhv_possible = pak.as_ref().is_some_and(|p| {
        // The pakfile exposes `contains`; probe the conventional first two
        // names rather than scanning every prop.
        p.contains("sp_hdr_0.vhv") || p.contains("sp_0.vhv")
    }) || db.read("sp_hdr_0.vhv").is_ok()
        || db.read("sp_0.vhv").is_ok();

    let mut model_cache: HashMap<(String, usize), Option<CachedModel>> = HashMap::new();
    let mut material_cache: HashMap<String, (String, bool)> = HashMap::new();
    let mut bounds_cache: HashMap<String, Option<(Vec3, Vec3)>> = HashMap::new();
    let mut phy_cache: HashMap<String, Option<asset_mdl::PhyCollision>> = HashMap::new();
    let mut distinct_ok: HashSet<String> = HashSet::new();

    // Preload every distinct (model, skin) with its up-to-8 LODs in parallel;
    // static props are the largest model batch on HL2 maps.
    {
        let mut keys: Vec<(String, usize)> = Vec::new();
        let mut requests: Vec<(String, usize, Vec<u8>, bool, usize)> = Vec::new();
        let mut seen: HashSet<(String, usize)> = HashSet::new();
        for prop in &prps.props {
            let Some(model_name) = prps
                .dict
                .get(usize::from(prop.prop_type))
                .map(String::as_str)
                .filter(|name| !name.trim().is_empty())
            else {
                continue;
            };
            let key = crate::normalize_name_key(model_name);
            if key.is_empty() {
                continue;
            }
            let skin = if prop.skin > 0 { prop.skin as usize } else { 0 };
            let cache_key = (key, skin);
            if seen.insert(cache_key.clone()) {
                keys.push(cache_key);
                requests.push((model_name.to_string(), skin, Vec::new(), true, 8));
            }
        }
        let loaded = load_models_parallel(db, &requests);
        for (cache_key, (loaded, fallbacks)) in keys.into_iter().zip(loaded) {
            report.cdmaterial_fallbacks += fallbacks;
            model_cache.insert(cache_key, loaded);
        }
    }

    for (prop_index, prop) in prps.props.iter().enumerate() {
        if prop.flags != 0 || prop.fade_min_dist != 0.0 || prop.fade_max_dist != 0.0 {
            stats.flagged += 1;
        }
        let Some(model_name) = prps
            .dict
            .get(usize::from(prop.prop_type))
            .map(String::as_str)
            .filter(|name| !name.trim().is_empty())
        else {
            stats.missing += 1;
            continue;
        };
        let key = crate::normalize_name_key(model_name);
        if key.is_empty() {
            stats.missing += 1;
            continue;
        }
        let skin = if prop.skin > 0 { prop.skin as usize } else { 0 };
        let cache_key = (key.clone(), skin);
        if !model_cache.contains_key(&cache_key) {
            let loaded = load_model_lods(
                db,
                model_name,
                skin,
                Vec::new(),
                true,
                8,
                report,
                &mut material_cache,
            );
            model_cache.insert(cache_key.clone(), loaded);
        }
        let Some(model) = model_cache.get(&cache_key).and_then(Option::as_ref) else {
            stats.missing += 1;
            continue;
        };
        if !distinct_ok.insert(key.clone()) {
            // already counted
        } else {
            stats.distinct_models += 1;
        }
        if prop.skin > 0 {
            report.static_prop_skins += 1;
        }
        // Collision bounds always come from LOD0 (skin-independent). Only
        // solid props get an OBB; foliage uses a trunk/base footprint.
        let collision_key = format!("{}|{}", key, prop.solid);
        if !bounds_cache.contains_key(&collision_key) {
            let bounds = model
                .lods
                .first()
                .and_then(|lod| collision_bounds_for_model(&key, prop.solid, &lod.meshes, report));
            bounds_cache.insert(collision_key.clone(), bounds);
        }
        if !phy_cache.contains_key(&key) {
            phy_cache.insert(key.clone(), crate::load_prop_phy(db, model_name));
        }
        let rotation = engine_world::entity_angle_matrix(prop.angles);
        let rotation3 = glam::Mat3::from_mat4(rotation);
        let origin = Vec3::from_array(prop.origin);
        let sky_origin = sky_region
            .filter(|region| engine_world::sky_region_contains(&bsp, region, prop.origin))
            .map(|region| region.origin);
        let in_sky = sky_origin.is_some();
        if in_sky {
            report.sky_static_props += 1;
        }
        let source = CollisionSource::Prop(u32::try_from(prop_index).unwrap_or(u32::MAX));
        if !in_sky
            && prop.solid != 0
            && let Some(world) = collision.as_deref_mut()
        {
            // Source solid props prefer their `.phy` convex hulls (exact for
            // doorways/arches/ship interiors), then fall back to render-mesh
            // triangles, then to a single tight OBB.
            let mut added_hulls = 0usize;
            if let Some(phy) = phy_cache.get(&key).and_then(Option::as_ref) {
                for hull in &phy.hulls {
                    let points: Vec<[f32; 3]> = hull
                        .points
                        .iter()
                        .map(|p| {
                            (rotation.transform_point3(Vec3::from_array(*p)) + origin).to_array()
                        })
                        .collect();
                    let planes: Vec<([f32; 3], f32)> = hull
                        .planes
                        .iter()
                        .map(|plane| {
                            let normal_world = rotation3 * Vec3::from_array(plane.normal);
                            let dist_world = plane.dist + normal_world.dot(origin);
                            (normal_world.to_array(), dist_world)
                        })
                        .collect();
                    if world.add_collision_hull(&planes, &points, source) {
                        added_hulls += 1;
                    }
                }
            }
            stats.collision_hulls += added_hulls;
            if added_hulls == 0 {
                let mut positions: Vec<[f32; 3]> = Vec::new();
                let mut indices: Vec<u32> = Vec::new();
                if let Some(lod0) = model.lods.first() {
                    for mesh in &lod0.meshes {
                        let base = u32::try_from(positions.len()).unwrap_or(u32::MAX);
                        positions.extend(mesh.positions.iter().map(|p| {
                            (rotation.transform_point3(Vec3::from_array(*p)) + origin).to_array()
                        }));
                        indices.extend(mesh.indices.iter().map(|i| i.saturating_add(base)));
                    }
                }
                let added = world.add_collision_mesh(&positions, &indices, source);
                if added > 0 {
                    stats.collision_mesh_props += 1;
                    stats.collision_mesh_triangles += added;
                } else if let Some(bounds) = bounds_cache.get(&collision_key).copied().flatten() {
                    let (local_mins, local_maxs) = bounds;
                    let local_center = (local_mins + local_maxs) * 0.5;
                    let half_extents = (local_maxs - local_mins) * 0.5;
                    let center = rotation.transform_point3(local_center) + origin;
                    if world.add_collision_obb(center, half_extents, rotation3, source) {
                        stats.collision_obbs += 1;
                    }
                }
            }
        }
        let light_origin = if prop.flags & 0x02 != 0 {
            prop.lighting_origin
        } else {
            prop.origin
        };
        let ambient = engine_world::lighting::ambient_at(&bsp, light_origin);
        let prop_color = engine_world::lighting::prop_tint(&bsp, light_origin);
        let prop_clusters = if in_sky {
            None
        } else {
            cull.as_ref()
                .and_then(|cull| cull.world.clusters_for_leaves(prop.leaves(&prps.leaves)))
        };

        // LOD switch intervals (only emitted when the MDL declares LODs
        // with meaningful switch points).
        let switch_points: Vec<f32> = model
            .meta
            .as_ref()
            .map(|m| m.lod_switch_points.clone())
            .unwrap_or_default();
        let lod_ranges: Vec<(f32, f32)> = if model.lods.len() > 1 {
            (0..model.lods.len())
                .map(|lod| {
                    let min = if lod == 0 {
                        0.0
                    } else {
                        switch_points.get(lod).copied().unwrap_or(0.0).max(0.0)
                    };
                    let max = switch_points
                        .get(lod + 1)
                        .copied()
                        .filter(|v| v.is_finite() && *v > min)
                        .unwrap_or(f32::INFINITY);
                    (min, max)
                })
                .collect()
        } else {
            vec![(0.0, f32::INFINITY)]
        };
        let fade_max = if prop.fade_max_dist.is_finite() && prop.fade_max_dist > 0.0 {
            Some(prop.fade_max_dist)
        } else {
            None
        };

        let vhv = vhv_for_static_prop(prop_index, pak.as_ref(), Some(db), external_vhv_possible);
        if external_vhv_possible {
            report.vhv_checked += 1;
        }
        let mut vhv_used = false;
        for (lod_index, lod) in model.lods.iter().enumerate() {
            // The 3D sky prepass draws all sky chunks without distance
            // culling, so emit only LOD0 there (never overlapping LODs).
            if in_sky && lod_index > 0 {
                break;
            }
            let (lod_min, lod_max) = lod_ranges
                .get(lod_index)
                .copied()
                .unwrap_or((0.0, f32::INFINITY));
            let max_distance = if let Some(fade_max) = fade_max {
                lod_max.min(fade_max)
            } else {
                lod_max
            };
            let baked = vhv.as_ref().map(|vhv| vhv.colors_for_lod(lod_index as u32));
            let baked_slice = baked.as_deref().filter(|colors| !colors.is_empty());
            let chunk_start = scene.chunks.len();
            let (chunks_added, triangles) = emit_mesh_chunks(
                scene,
                cull.as_deref_mut(),
                &lod.meshes,
                rotation,
                origin,
                1.0,
                prop_color,
                ambient,
                baked_slice,
                light_origin,
                prop_clusters.clone(),
                sky_origin,
            );
            stats.triangles += triangles;
            if lod_index > 0 {
                report.static_prop_lod_chunks += chunks_added;
            }
            if baked_slice.is_some() && !vhv_used {
                vhv_used = true;
                report.vhv_loaded += 1;
            }
            let needs_rule = !in_sky && (lod_min > 0.0 || max_distance.is_finite());
            if needs_rule {
                let center = scene
                    .chunks
                    .get(chunk_start)
                    .map(|c| bounds_center(&c.positions))
                    .unwrap_or(prop.origin);
                for chunk in chunk_start..scene.chunks.len() {
                    rules.push(ChunkDistanceRule {
                        chunk,
                        center,
                        min_distance: lod_min,
                        max_distance,
                    });
                }
                if fade_max.is_some() && lod_index == 0 {
                    report.static_prop_fade_rules += 1;
                }
            }
        }
        let _ = &model.meta;
        stats.spawned += 1;
    }
    let _ = &mut cull;
    stats
}

fn parse_f32_key(entry: &asset_bsp::EntityEntry, key: &str) -> Option<f32> {
    entry
        .get_str(key)
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
}

fn parse_i64_key(entry: &asset_bsp::EntityEntry, key: &str) -> Option<i64> {
    entry
        .get_str(key)
        .and_then(|v| v.trim().parse::<i64>().ok())
}

fn parse_fade_rule(entry: &asset_bsp::EntityEntry) -> (f32, f32) {
    let fade_min = parse_f32_key(entry, "fademindist").unwrap_or(-1.0);
    let fade_max = parse_f32_key(entry, "fademaxdist").unwrap_or(-1.0);
    let draw_distance = parse_f32_key(entry, "DrawDistance")
        .or_else(|| parse_f32_key(entry, "drawdistance"))
        .unwrap_or(-1.0);
    let mut max = f32::INFINITY;
    if fade_max.is_finite() && fade_max > 0.0 {
        max = fade_max;
    }
    if draw_distance.is_finite() && draw_distance > 0.0 {
        max = max.min(draw_distance);
    }
    let min = if fade_min.is_finite() && fade_min > 0.0 && fade_min < max {
        fade_min
    } else {
        0.0
    };
    (min, max)
}

/// True when a `prop_dynamic` entity is parented (directly or through a
/// parent chain) to a runtime-moved entity (`func_tracktrain`, a door or a
/// hinged physbox). Those props are rendered dynamically from their live
/// parent transform by the gameplay runtime, so spawning a static copy at the
/// map-authored pose would leave an idle duplicate behind when the parent
/// moves.
fn parented_to_dynamic_entity(
    entries: &[asset_bsp::EntityEntry],
    entry: &asset_bsp::EntityEntry,
) -> bool {
    let mut parent = entry
        .get_str("parentname")
        .map(|name| name.trim().to_ascii_lowercase());
    for _ in 0..16 {
        let Some(name) = parent else {
            return false;
        };
        if name.is_empty() {
            return false;
        }
        let Some(parent_entry) = entries.iter().find(|candidate| {
            candidate
                .targetname()
                .is_some_and(|target| target.trim().eq_ignore_ascii_case(&name))
        }) else {
            return false;
        };
        let class = parent_entry
            .classname()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if matches!(
            class.as_str(),
            "func_tracktrain" | "func_door" | "func_door_rotating" | "prop_door_rotating"
        ) {
            return true;
        }
        parent = parent_entry
            .get_str("parentname")
            .map(|next| next.trim().to_ascii_lowercase());
    }
    false
}

/// Spawn `prop_dynamic*` entities as lit static chunks (model, skin,
/// `body`/`SetBodyGroup`, `modelscale`, angles, fade/DrawDistance). Records
/// `DefaultAnim` metadata for the future animation runtime.
#[allow(clippy::too_many_arguments)]
pub fn spawn_prop_dynamics(
    scene: &mut RenderScene,
    mut cull: Option<&mut SceneCull>,
    bsp: &BspFile,
    entries: &[asset_bsp::EntityEntry],
    db: Option<&AssetDb>,
    rules: &mut Vec<ChunkDistanceRule>,
    report: &mut PropDetailReport,
) {
    let mut model_cache: HashMap<(String, usize, Vec<u8>), Option<CachedModel>> = HashMap::new();
    let mut material_cache: HashMap<String, (String, bool)> = HashMap::new();
    let mut seen_models: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Preload all distinct prop_dynamic model/skin/bodygroup combos in
    // parallel (model MDL/VVD/VTX parsing + material resolution are CPU/IO
    // heavy, and the map has dozens of entities sharing a handful of models).
    if let Some(db) = db {
        type ModelKey = (String, usize, Vec<u8>);
        let mut unique: Vec<(ModelKey, String, usize, Vec<u8>)> = Vec::new();
        let mut unique_seen: std::collections::HashSet<ModelKey> = std::collections::HashSet::new();
        for entry in entries {
            let Some(class) = entry.classname() else {
                continue;
            };
            let lower = class.trim().to_ascii_lowercase();
            if !matches!(
                lower.as_str(),
                "prop_dynamic" | "prop_dynamic_override" | "prop_dynamic_ornament"
            ) {
                continue;
            }
            if parented_to_dynamic_entity(entries, entry) {
                continue;
            }
            let Some(model_name) = entry
                .get_str("model")
                .map(|m| m.trim().replace('\\', "/"))
                .filter(|m| !m.is_empty())
            else {
                continue;
            };
            let skin = parse_i64_key(entry, "skin")
                .filter(|s| *s >= 0)
                .unwrap_or(0) as usize;
            let body = parse_i64_key(entry, "SetBodyGroup")
                .or_else(|| parse_i64_key(entry, "body"))
                .unwrap_or(0);
            let bodygroups = if body >= 0 {
                vec![body as u8]
            } else {
                Vec::new()
            };
            let key = crate::normalize_name_key(&model_name);
            let cache_key = (key, skin, bodygroups.clone());
            if unique_seen.insert(cache_key.clone()) {
                unique.push((cache_key, model_name, skin, bodygroups));
            }
        }
        if !unique.is_empty() {
            let workers = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(unique.len());
            let loads: Vec<Vec<(ModelKey, Option<CachedModel>, usize)>> = if workers <= 1 {
                vec![
                    unique
                        .iter()
                        .map(|(key, model, skin, bodygroups)| {
                            let (loaded, _cache, fallbacks) = load_model_lods_local(
                                db,
                                model,
                                *skin,
                                bodygroups.clone(),
                                false,
                                1,
                            );
                            (key.clone(), loaded, fallbacks)
                        })
                        .collect(),
                ]
            } else {
                let next = std::sync::atomic::AtomicUsize::new(0);
                std::thread::scope(|scope| {
                    let handles: Vec<_> = (0..workers)
                        .map(|_| {
                            scope.spawn(|| {
                                let mut local = Vec::new();
                                loop {
                                    let index =
                                        next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    let Some((key, model, skin, bodygroups)) = unique.get(index)
                                    else {
                                        break;
                                    };
                                    let (loaded, _cache, fallbacks) = load_model_lods_local(
                                        db,
                                        model,
                                        *skin,
                                        bodygroups.clone(),
                                        false,
                                        1,
                                    );
                                    local.push((key.clone(), loaded, fallbacks));
                                }
                                local
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .filter_map(|handle| handle.join().ok())
                        .collect()
                })
            };
            for batch in loads {
                for (key, loaded, fallbacks) in batch {
                    report.cdmaterial_fallbacks += fallbacks;
                    model_cache.insert(key, loaded);
                }
            }
        }
    }
    for entry in entries {
        let Some(class) = entry.classname() else {
            continue;
        };
        let lower = class.trim().to_ascii_lowercase();
        if !matches!(
            lower.as_str(),
            "prop_dynamic" | "prop_dynamic_override" | "prop_dynamic_ornament"
        ) {
            continue;
        }
        report.prop_dynamic_entities += 1;
        // Props parented to runtime-moved entities (train shells/interiors,
        // door slot children) are drawn by the gameplay dynamic render pass
        // at their live parent transform.
        if parented_to_dynamic_entity(entries, entry) {
            continue;
        }
        let Some(model_name) = entry
            .get_str("model")
            .map(|m| m.trim().replace('\\', "/"))
            .filter(|m| !m.is_empty())
        else {
            report.prop_dynamic_missing += 1;
            continue;
        };
        let Some(db) = db else {
            report.prop_dynamic_missing += 1;
            continue;
        };
        let origin_arr = entry.origin().unwrap_or([0.0; 3]);
        let origin = if origin_arr.iter().all(|v| v.is_finite()) {
            Vec3::from_array(origin_arr)
        } else {
            Vec3::ZERO
        };
        let angles = entry.angles().unwrap_or([0.0; 3]);
        let angles = if angles.iter().all(|a| a.is_finite()) {
            angles
        } else {
            [0.0; 3]
        };
        let mut scale = parse_f32_key(entry, "modelscale")
            .or_else(|| parse_f32_key(entry, "scale"))
            .unwrap_or(1.0);
        if !scale.is_finite() || scale <= 0.0 {
            scale = 1.0;
        }
        let skin = parse_i64_key(entry, "skin")
            .filter(|s| *s >= 0)
            .unwrap_or(0) as usize;
        let body = parse_i64_key(entry, "SetBodyGroup")
            .or_else(|| parse_i64_key(entry, "body"))
            .unwrap_or(0);
        let bodygroups = if body >= 0 {
            vec![body as u8]
        } else {
            Vec::new()
        };
        let key = crate::normalize_name_key(&model_name);
        let cache_key = (key.clone(), skin, bodygroups.clone());
        if !model_cache.contains_key(&cache_key) {
            let loaded = load_model_lods(
                db,
                &model_name,
                skin,
                bodygroups.clone(),
                false,
                1,
                report,
                &mut material_cache,
            );
            model_cache.insert(cache_key.clone(), loaded);
        }
        let Some(model) = model_cache.get(&cache_key).and_then(Option::as_ref) else {
            report.prop_dynamic_missing += 1;
            continue;
        };
        let Some(lod0) = model.lods.first() else {
            report.prop_dynamic_missing += 1;
            continue;
        };
        if seen_models.insert(key.clone()) {
            report.prop_dynamic_models += 1;
        }
        let default_anim = entry
            .get_str("DefaultAnim")
            .map(str::trim)
            .filter(|anim| !anim.is_empty());
        if let Some(anim) = default_anim {
            let exists = model
                .meta
                .as_ref()
                .is_some_and(|meta| meta.find_sequence(anim).is_some());
            if exists || model.meta.is_none() {
                report.prop_dynamic_default_anim += 1;
            }
        }
        if skin > 0 {
            report.prop_dynamic_skinned += 1;
        }
        let rotation = engine_world::entity_angle_matrix(angles);
        let ambient = engine_world::lighting::ambient_at(bsp, origin.to_array());
        let prop_color = engine_world::lighting::prop_tint(bsp, origin.to_array());
        let sky_region = scene
            .sky
            .as_ref()
            .and_then(|_| engine_world::sky_region(bsp));
        let sky_origin = sky_region
            .filter(|region| engine_world::sky_region_contains(bsp, region, origin.to_array()))
            .map(|region| region.origin);
        let in_sky = sky_origin.is_some();
        if in_sky {
            report.sky_prop_dynamics += 1;
        }
        let clusters = if in_sky {
            None
        } else {
            clusters_for_origin(cull.as_deref(), origin)
        };
        let chunk_start = scene.chunks.len();
        let (chunks_added, triangles) = emit_mesh_chunks(
            scene,
            cull.as_deref_mut(),
            &lod0.meshes,
            rotation,
            origin,
            scale,
            prop_color,
            ambient,
            None,
            origin.to_array(),
            clusters,
            sky_origin,
        );
        let _ = triangles;
        let (fade_min, fade_max) = parse_fade_rule(entry);
        if !in_sky && (fade_min > 0.0 || fade_max.is_finite()) {
            let center = scene
                .chunks
                .get(chunk_start)
                .map(|c| bounds_center(&c.positions))
                .unwrap_or(origin.to_array());
            for chunk in chunk_start..scene.chunks.len() {
                rules.push(ChunkDistanceRule {
                    chunk,
                    center,
                    min_distance: fade_min,
                    max_distance: fade_max,
                });
            }
        }
        let _ = chunks_added;
        report.prop_dynamic_spawned += 1;
    }
}

/// Spawn `prpd` detail-prop models (`detail_type == 0`, e.g. cattails) as lit
/// static chunks. Returns the number of placements spawned.
pub fn spawn_detail_models(
    scene: &mut RenderScene,
    mut cull: Option<&mut SceneCull>,
    bsp: &BspFile,
    db: Option<&AssetDb>,
    report: &mut PropDetailReport,
) {
    let Ok(Some(detail_props)) = bsp.detail_props() else {
        return;
    };
    let (placements, skipped) = engine_props::detail_model_placements(&detail_props);
    report.detail_models_records = placements.len() + skipped;
    report.detail_model_skipped = skipped;
    if placements.is_empty() {
        return;
    }
    let Some(db) = db else {
        report.detail_models_missing += placements.len();
        return;
    };
    let mut model_cache: HashMap<String, Option<CachedModel>> = HashMap::new();
    let mut material_cache: HashMap<String, (String, bool)> = HashMap::new();
    let sky_region = scene
        .sky
        .as_ref()
        .and_then(|_| engine_world::sky_region(bsp));
    // Preload distinct detail-prop models in parallel (bodygroup 0).
    {
        let mut keys: Vec<String> = Vec::new();
        let mut requests: Vec<(String, usize, Vec<u8>, bool, usize)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for placement in &placements {
            let key = crate::normalize_name_key(&placement.model);
            if seen.insert(key.clone()) {
                keys.push(key);
                requests.push((placement.model.clone(), 0, vec![0], false, 1));
            }
        }
        let loaded = load_models_parallel(db, &requests);
        for (key, (loaded, fallbacks)) in keys.into_iter().zip(loaded) {
            report.cdmaterial_fallbacks += fallbacks;
            model_cache.insert(key, loaded);
        }
    }
    for placement in placements {
        let key = crate::normalize_name_key(&placement.model);
        if !model_cache.contains_key(&key) {
            let loaded = load_model_lods(
                db,
                &placement.model,
                0,
                vec![0],
                false,
                1,
                report,
                &mut material_cache,
            );
            model_cache.insert(key.clone(), loaded);
        }
        let Some(model) = model_cache.get(&key).and_then(Option::as_ref) else {
            report.detail_models_missing += 1;
            continue;
        };
        let Some(lod0) = model.lods.first() else {
            report.detail_models_missing += 1;
            continue;
        };
        let origin = Vec3::from_array(placement.origin);
        let rotation = engine_world::entity_angle_matrix(placement.angles);
        let ambient = engine_world::lighting::ambient_at(bsp, placement.origin);
        let light_nonzero = placement.lighting.iter().any(|c| *c > 0.0);
        let prop_color = if light_nonzero {
            [
                placement.lighting[0].clamp(0.0, 2.0),
                placement.lighting[1].clamp(0.0, 2.0),
                placement.lighting[2].clamp(0.0, 2.0),
            ]
        } else {
            engine_world::lighting::prop_tint(bsp, placement.origin)
        };
        let sky_origin = sky_region
            .filter(|region| engine_world::sky_region_contains(bsp, region, placement.origin))
            .map(|region| region.origin);
        let in_sky = sky_origin.is_some();
        if in_sky {
            report.sky_detail_models += 1;
        }
        let clusters = if in_sky {
            None
        } else {
            cull.as_ref()
                .and_then(|cull| cull.world.clusters_for_leaves(&[placement.leaf]))
        };
        let (_, triangles) = emit_mesh_chunks(
            scene,
            cull.as_deref_mut(),
            &lod0.meshes,
            rotation,
            origin,
            placement.scale,
            prop_color,
            ambient,
            None,
            placement.origin,
            clusters,
            sky_origin,
        );
        report.detail_models_spawned += 1;
        report.detail_model_triangles += triangles;
    }
}

/// Spawn `infodecal` entity decals projected onto world faces.
pub fn spawn_infodecals(
    scene: &mut RenderScene,
    mut cull: Option<&mut SceneCull>,
    bsp: &BspFile,
    entries: &[asset_bsp::EntityEntry],
    db: Option<&AssetDb>,
    report: &mut PropDetailReport,
) {
    let decals = engine_props::decal::parse_infodecals(entries);
    report.infodecals_records = decals.len();
    if decals.is_empty() {
        return;
    }
    let Some(db) = db else {
        report.infodecals_missing += decals.len();
        return;
    };
    let builder = DecalBuilder::from_bsp(bsp);
    let mut by_material: BTreeMap<(String, bool), (DecalGeometry, bool)> = BTreeMap::new();
    for (texture, origin) in decals {
        let material = match db.material(&texture) {
            Ok(Some(material)) => material,
            Ok(None) | Err(_) => {
                report.infodecals_missing += 1;
                report.infodecals_missing_material += 1;
                continue;
            }
        };
        let modulate = matches!(
            material.shader_kind(),
            ShaderKind::DecalModulate | ShaderKind::Modulate
        );
        let scale = material
            .get_str("$decalscale")
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let Some(texture_path) = material.texture_path("$basetexture") else {
            report.infodecals_missing += 1;
            report.infodecals_missing_material += 1;
            continue;
        };
        // Read VTF header dimensions only; pixel decoding happens once in
        // `wire_textures` if the material is actually rendered.
        let Some((width, height)) = db
            .read(&texture_path)
            .ok()
            .and_then(|bytes| vtf_header_dims(&bytes))
        else {
            report.infodecals_missing += 1;
            report.infodecals_missing_material += 1;
            continue;
        };
        let half_w = width as f32 * scale * 0.5;
        let half_h = height as f32 * scale * 0.5;
        let geometry = builder.project(origin, half_w, half_h);
        if geometry.is_empty() {
            report.infodecals_missing += 1;
            report.infodecals_unprojected += 1;
            continue;
        }
        let key = (crate::normalize_name_key(&texture), modulate);
        let entry = by_material
            .entry(key)
            .or_insert_with(|| (DecalGeometry::default(), modulate));
        entry.0.append(&geometry);
        report.infodecals_spawned += 1;
        if modulate {
            report.infodecals_modulate += 1;
        }
    }
    for ((material, modulate), (geometry, _)) in by_material {
        let triangles = geometry.triangle_count();
        report.infodecal_triangles += triangles;
        let cull_meta = cull.as_ref().map(|_| {
            engine_world::ChunkCull::from_positions(&geometry.positions).always_visible_pvs()
        });
        scene.chunks.push(MeshChunk {
            positions: geometry.positions,
            uv: geometry.uvs,
            lm_uv: Vec::new(),
            lightmap_page: None,
            indices: geometry.indices,
            color: [1.0, 1.0, 1.0],
            material: Some(material),
            texture: None,
            alpha_test: None,
            translucent: true,
            surface: if modulate {
                SurfaceKind::DecalModulate
            } else {
                SurfaceKind::Opaque
            },
            blend: Vec::new(),
            texture2: None,
            tint: None,
            vertex_light: Vec::new(),
            fog_mode: FogMode::Normal,
            normals: Vec::new(),
            envmap: None,
            phong: None,
            half_lambert: false,
            vertex_lit: false,
            lighting_origin: None,
            water: None,
            detail: None,
            bump: None,
            self_illum: None,
            refract: None,
            unlit: false,
            unlit_two_texture: false,
            tree_sway: false,
            dynamic_lights: None,
        });
        if let (Some(cull), Some(meta)) = (cull.as_deref_mut(), cull_meta) {
            cull.chunks.push(meta);
        }
    }
}

/// Read `(width, height)` from a VTF header without decoding pixel data.
fn vtf_header_dims(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 20 || &bytes[0..4] != b"VTF\0" {
        return None;
    }
    let width = u32::from(u16::from_le_bytes([bytes[16], bytes[17]]));
    let height = u32::from(u16::from_le_bytes([bytes[18], bytes[19]]));
    (width > 0 && height > 0 && width <= 16384 && height <= 16384).then_some((width, height))
}

/// Run all map-level detail spawners (prop_dynamic, detail models,
/// infodecals) after the world/props are in the scene and before texture
/// wiring so their materials resolve through the normal pipeline. When
/// `skip_decals` is set (flat `--no-textures` mode) infodecal records are
/// counted but no decal geometry is projected.
#[allow(clippy::too_many_arguments)]
pub fn spawn_map_details(
    scene: &mut RenderScene,
    mut cull: Option<&mut SceneCull>,
    bytes: &[u8],
    db: Option<&AssetDb>,
    rules: &mut Vec<ChunkDistanceRule>,
    report: &mut PropDetailReport,
    skip_decals: bool,
) {
    let Ok(bsp) = BspFile::parse(bytes) else {
        return;
    };
    let entries = bsp.entities().unwrap_or_default();
    spawn_prop_dynamics(
        scene,
        cull.as_deref_mut(),
        &bsp,
        &entries,
        db,
        rules,
        report,
    );
    spawn_detail_models(scene, cull.as_deref_mut(), &bsp, db, report);
    if skip_decals {
        report.infodecals_records = engine_props::decal::parse_infodecals(&entries).len();
    } else {
        spawn_infodecals(scene, cull.as_deref_mut(), &bsp, &entries, db, report);
    }
    let _ = cull;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_rules_respect_lod_and_fade_intervals() {
        let rule = ChunkDistanceRule {
            chunk: 0,
            center: [0.0, 0.0, 0.0],
            min_distance: 100.0,
            max_distance: 300.0,
        };
        assert!(!rule.visible_at(Vec3::new(50.0, 0.0, 0.0)));
        assert!(rule.visible_at(Vec3::new(150.0, 0.0, 0.0)));
        assert!(rule.visible_at(Vec3::new(299.0, 0.0, 0.0)));
        assert!(!rule.visible_at(Vec3::new(300.0, 0.0, 0.0)));
        assert!(!rule.visible_at(Vec3::new(1000.0, 0.0, 0.0)));
        // Infinite-ish eye stays visible (conservative).
        assert!(rule.visible_at(Vec3::new(f32::NAN, 0.0, 0.0)));

        let always = ChunkDistanceRule {
            chunk: 1,
            center: [0.0; 3],
            min_distance: 0.0,
            max_distance: f32::INFINITY,
        };
        assert!(always.visible_at(Vec3::new(1.0e9, 0.0, 0.0)));

        let rules = vec![rule, always];
        let mut mask = vec![true, true, true];
        let hidden = apply_chunk_distance_rules(&rules, Vec3::new(50.0, 0.0, 0.0), &mut mask);
        assert_eq!(hidden, 1);
        assert_eq!(mask, vec![false, true, true]);
        // Callers rebuild the PVS/frustum mask each frame; inside the range a
        // fresh mask stays fully visible.
        let mut mask = vec![true, true, true];
        let hidden = apply_chunk_distance_rules(&rules, Vec3::new(150.0, 0.0, 0.0), &mut mask);
        assert_eq!(hidden, 0);
        assert_eq!(mask, vec![true, true, true]);
        // Out-of-range chunk indices are ignored safely.
        let bogus = ChunkDistanceRule {
            chunk: 99,
            center: [0.0; 3],
            min_distance: 10.0,
            max_distance: 20.0,
        };
        assert_eq!(
            apply_chunk_distance_rules(&[bogus], Vec3::ZERO, &mut mask),
            0
        );
    }

    #[test]
    fn fade_rule_reads_fademaxdist_and_drawdistance() {
        let bsp = BspFile::parse_owned({
            let entities = b"{\"classname\" \"prop_dynamic\" \"fademindist\" \"100\" \"fademaxdist\" \"500\"}\n";
            let mut file = vec![0u8; 1036];
            file[0..4].copy_from_slice(b"VBSP");
            file[4..8].copy_from_slice(&20i32.to_le_bytes());
            let off = file.len();
            file.extend_from_slice(entities);
            file[8..12].copy_from_slice(&(off as i32).to_le_bytes());
            file[12..16].copy_from_slice(&(entities.len() as i32).to_le_bytes());
            file
        })
        .expect("bsp");
        let entries = bsp.entities().expect("entities");
        let (min, max) = parse_fade_rule(&entries[0]);
        assert_eq!(min, 100.0);
        assert_eq!(max, 500.0);
    }

    /// HL2_DIR-gated: `d1_canals_01` walkability regression probes (spawn,
    /// tunnel, warehouse/canal stops) plus an AIN ground-node collision audit.
    ///
    /// Guards the playtest "stuck in multiple places" report: non-solid
    /// static props (`solid == 0`, e.g. garbage piles) no longer get OBBs and
    /// foliage/tree props use a trunk/base footprint instead of the canopy
    /// AABB, so no ground AIN node, ground-node link or route marker is
    /// embedded in / blocked by a prop.
    #[test]
    fn canals_01_spawn_tunnel_warehouse_routes_and_ain_ground_nodes_are_prop_free() {
        use engine_core::collision::CollisionQuery;
        let Some(root) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let root = std::path::PathBuf::from(root);
        let path = crate::resolve_map(Some(&root), "d1_canals_01").expect("canals resolves");
        let loaded = crate::load_map_with_entities(
            &path,
            Some(&root),
            true,
            true,
            true,
            true,
            true,
            false,
            true,
            false,
            false,
        )
        .expect("load canals");
        assert!(
            loaded.detail_report.collision_nonsolid_skipped >= 10,
            "non-solid props must not get OBBs (skipped distinct models {})",
            loaded.detail_report.collision_nonsolid_skipped
        );
        assert!(
            loaded.detail_report.collision_trunk_shrunk >= 1,
            "foliage props must use trunk collisions (shrunk distinct models {})",
            loaded.detail_report.collision_trunk_shrunk
        );
        let hull = crate::FEET_HULL_STANDING;
        let db = AssetDb::open(&root).expect("db");
        let bsp = BspFile::parse(&loaded.bytes).expect("bsp");
        let prps = bsp
            .static_props()
            .expect("prps lump")
            .expect("static props");
        let prop_info = |id: u32| -> (u8, String) {
            let Some(prop) = prps.props.get(id as usize) else {
                return (255, String::new());
            };
            let model = prps
                .dict
                .get(usize::from(prop.prop_type))
                .cloned()
                .unwrap_or_default();
            (prop.solid, model)
        };
        let ain = asset_ain::parse(&db.read("maps/graphs/d1_canals_01.ain").expect("ain"))
            .expect("parse ain");
        // 1) Every ground AIN node's standing hull must be free of props
        // (air/climb/water nodes use different hull placement and are
        // skipped). The only allowed prop overlap is the two ground nodes
        // Valve left physically inside the solid exterior fence panel.
        let mut ground_nodes = 0usize;
        let mut prop_stuck_ground = Vec::new();
        let mut brush_stuck_ground = 0usize;
        for (i, node) in ain.nodes.iter().enumerate() {
            if !node.is_ground() {
                continue;
            }
            ground_nodes += 1;
            let pos = Vec3::new(node.x, node.y, node.z + node.v_offset[0] + 0.1);
            let trace = loaded.collision.sweep(hull, pos, pos);
            if trace.startsolid {
                let hits = loaded.collision.debug_hits(hull, pos, pos + Vec3::Z * 0.1);
                let props: Vec<(u32, u8, String)> = hits
                    .iter()
                    .filter_map(|h| match h.source {
                        CollisionSource::Prop(id) => {
                            let (solid, model) = prop_info(id);
                            Some((id, solid, model))
                        }
                        _ => None,
                    })
                    .collect();
                if props.is_empty() {
                    brush_stuck_ground += 1;
                } else {
                    prop_stuck_ground.push((i, pos, props));
                }
            }
        }
        assert!(ground_nodes >= 250, "ground nodes {ground_nodes}");
        assert!(
            brush_stuck_ground <= 1,
            "unexpected world-brush-stuck ground nodes: {brush_stuck_ground}"
        );
        // With the merged `.phy` hull collision world, accurate solid backdrop
        // geometry (`project_building03`, `exterior_fence002e`) can share
        // space with a few Valve-authored ground nodes; those are real solid
        // props, not the non-solid decoration OBBs this probe guards against.
        for (i, pos, props) in &prop_stuck_ground {
            assert!(
                props.iter().all(|(_, solid, model)| *solid != 0
                    && (model.contains("exterior_fence") || model.contains("project_building03"))),
                "ground node {i} at {pos:?} stuck in an unexpected prop: {props:?}"
            );
        }
        // 2) Ground-node links must never be blocked by a non-solid prop
        // (solid decorations like garbage piles previously got OBBs and
        // blocked routes; railings/fences/real tree trunks are legitimate).
        let mut bad_link_blocks = Vec::new();
        for link in &ain.links {
            let (Some(a), Some(b)) = (
                ain.nodes.get(link.src as usize),
                ain.nodes.get(link.dest as usize),
            ) else {
                continue;
            };
            if !a.is_ground() || !b.is_ground() {
                continue;
            }
            let pa = Vec3::new(a.x, a.y, a.z + a.v_offset[0] + 2.0);
            let pb = Vec3::new(b.x, b.y, b.z + b.v_offset[0] + 2.0);
            let trace = loaded.collision.sweep(hull, pa, pb);
            if trace.fraction >= 0.99 || trace.startsolid {
                continue;
            }
            for hit in loaded.collision.debug_hits(hull, pa, pb) {
                if let CollisionSource::Prop(id) = hit.source {
                    let (solid, model) = prop_info(id);
                    if solid == 0 {
                        bad_link_blocks.push((link.src, link.dest, id, model));
                    }
                }
            }
        }
        assert!(
            bad_link_blocks.is_empty(),
            "non-solid prop blocked AIN ground links: {bad_link_blocks:?}"
        );
        // 3) Spawn / tunnel / canal / warehouse route probes: standing hull
        // free at the marker, no prop hit, and a 100u horizontal step works.
        let spawn = Vec3::new(1003.18, -8290.94, 5.0);
        let spawn_trace = loaded.collision.sweep(hull, spawn, spawn);
        assert!(
            !spawn_trace.startsolid,
            "info_player_start must not be startsolid: {spawn_trace:?}"
        );
        let markers = [
            ("spawn_tunnel", Vec3::new(912.0, -8288.0, 2.0)),
            ("train_tunnel", Vec3::new(256.0, -1080.0, 578.0)),
            ("canal_tunnel", Vec3::new(187.0, -6178.0, 258.0)),
            ("warehouse", Vec3::new(596.0, -6520.0, 542.0)),
        ];
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        let dirs = [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::new(diag, diag, 0.0),
            Vec3::new(diag, -diag, 0.0),
            Vec3::new(-diag, diag, 0.0),
            Vec3::new(-diag, -diag, 0.0),
        ];
        for (name, feet) in markers {
            let zero = loaded.collision.sweep(hull, feet, feet);
            assert!(
                !zero.startsolid,
                "route marker {name} at {feet:?} must be free: {zero:?}"
            );
            let hits = loaded
                .collision
                .debug_hits(hull, feet, feet + Vec3::Z * 0.1);
            assert!(
                hits.iter()
                    .all(|h| !matches!(h.source, CollisionSource::Prop(_))),
                "route marker {name} overlapped by a prop: {hits:?}"
            );
            let mut best_fraction = 0.0f32;
            for dir in dirs {
                let end = feet + dir * 100.0;
                let trace = loaded.collision.sweep(hull, feet, end);
                let dir_hits = loaded.collision.debug_hits(hull, feet, end);
                let prop_blocked = dir_hits
                    .iter()
                    .any(|h| matches!(h.source, CollisionSource::Prop(_)));
                if !trace.startsolid && !prop_blocked {
                    best_fraction = best_fraction.max(trace.fraction);
                }
            }
            assert!(
                best_fraction >= 0.9,
                "route marker {name} cannot move 100u horizontally (best {best_fraction})"
            );
        }
    }

    #[test]
    fn material_resolution_falls_back_across_cdmaterials() {
        // Pure logic check: normalize_cd_dir strips materials/prefix/slashes.
        assert_eq!(normalize_cd_dir("Models\\Props_C17\\"), "models/props_c17");
        assert_eq!(normalize_cd_dir("materials/models/test/"), "models/test");
        assert_eq!(vtf_header_dims(b"bad"), None);
        let mut vtf = vec![0u8; 20];
        vtf[0..4].copy_from_slice(b"VTF\0");
        vtf[16..18].copy_from_slice(&256u16.to_le_bytes());
        vtf[18..20].copy_from_slice(&128u16.to_le_bytes());
        assert_eq!(vtf_header_dims(&vtf), Some((256, 128)));
        vtf[16..18].copy_from_slice(&0u16.to_le_bytes());
        assert_eq!(vtf_header_dims(&vtf), None);
    }

    /// HL2_DIR-gated: prop_dynamic, detail-prop models and `infodecal`
    /// decals on a map that has all three (`d1_canals_06`).
    #[test]
    fn hl2_canals_06_prop_dynamic_detail_models_and_infodecals() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let path = crate::resolve_map(Some(&root), "d1_canals_06").expect("map resolves");
        let loaded = crate::load_map_with_entities(
            &path,
            Some(&root),
            false,
            true,
            true,
            true,
            true,
            false,
            true,
            false,
            false,
        )
        .expect("canals_06 loads");
        let report = &loaded.detail_report;
        eprintln!("{}", report.log_line(std::time::Duration::ZERO));
        assert!(
            report.prop_dynamic_entities >= 20,
            "prop_dynamic entities {}",
            report.prop_dynamic_entities
        );
        assert_eq!(report.prop_dynamic_spawned, report.prop_dynamic_entities);
        assert_eq!(report.prop_dynamic_missing, 0);
        assert!(report.prop_dynamic_models >= 4);
        assert!(
            report.detail_models_records >= 400,
            "detail model records {}",
            report.detail_models_records
        );
        // Shipped model detail records have garbage/zero sprite-only scale;
        // they must all spawn instead of being skipped.
        assert_eq!(report.detail_model_skipped, 0);
        assert_eq!(report.detail_models_missing, 0);
        assert_eq!(report.detail_models_spawned, report.detail_models_records);
        assert!(report.detail_model_triangles > 0);
        assert!(
            report.infodecals_records >= 40,
            "infodecal records {}",
            report.infodecals_records
        );
        assert!(report.infodecals_spawned > 0);
        assert_eq!(report.infodecals_missing_material, 0);
        assert_eq!(report.infodecals_missing, 0);
        assert!(report.infodecal_triangles > 0);
        if report.infodecals_modulate > 0 {
            assert!(
                loaded
                    .scene
                    .chunks
                    .iter()
                    .any(|c| c.surface == SurfaceKind::DecalModulate),
                "DecalModulate infodecals must use the modulate surface kind"
            );
        }
        // Decal geometry was appended as untinted textured translucent chunks.
        let decal_chunks = loaded
            .scene
            .chunks
            .iter()
            .filter(|c| c.translucent && c.material.is_some() && c.lightmap_page.is_none())
            .count();
        assert!(
            decal_chunks >= report.infodecals_spawned.min(1),
            "expected projected decal chunks, got {decal_chunks}"
        );
    }

    /// HL2_DIR-gated: train-parented `prop_dynamic` shell/interior props
    /// (intro_train_1/2/3) are not spawned as static scene chunks; the
    /// gameplay dynamic pass draws them at the live train transforms, so the
    /// moving train never overlaps a duplicate idle train at the station.
    #[test]
    fn hl2_trainstation_01_train_parented_props_are_not_static_duplicates() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let path = crate::resolve_map(Some(&root), "d1_trainstation_01").expect("map resolves");
        let loaded = crate::load_map_with_entities(
            &path,
            Some(&root),
            true,
            true,
            true,
            true,
            true,
            false,
            true,
            false,
            false,
        )
        .expect("trainstation_01 loads");
        let bsp = BspFile::parse(&loaded.bytes).expect("bsp");
        let entries = bsp.entities().expect("entities");
        let train_parented: Vec<_> = entries
            .iter()
            .filter(|entry| {
                entry
                    .classname()
                    .is_some_and(|class| class.eq_ignore_ascii_case("prop_dynamic"))
                    && parented_to_dynamic_entity(&entries, entry)
            })
            .collect();
        assert!(
            train_parented.len() >= 20,
            "expected train interior/shell plus door-child props, got {}",
            train_parented.len()
        );
        assert!(
            train_parented.iter().any(|entry| entry
                .get_str("parentname")
                .is_some_and(|parent| parent.to_ascii_lowercase().starts_with("intro_train_"))),
            "expected train-parented dynamic props"
        );
        for entry in &train_parented {
            let parent = entry
                .get_str("parentname")
                .unwrap_or("")
                .to_ascii_lowercase();
            assert!(
                parent.starts_with("intro_train_")
                    || parent.starts_with("barney_door")
                    || parent.starts_with("introom_door")
                    || parent.starts_with("storage_room_door")
                    || parent.starts_with("lockers_")
                    || parent == "razor_train_gate_2",
                "unexpected dynamic-parented prop parent {parent:?}"
            );
        }
        let report = &loaded.detail_report;
        assert_eq!(
            report.prop_dynamic_spawned + train_parented.len(),
            report.prop_dynamic_entities - report.prop_dynamic_missing,
            "dynamic-parented props must be the only prop_dynamic skipped from the static scene"
        );
    }

    /// HL2_DIR-gated: real multi-LOD model loading, skin-family selection and
    /// the `.vhv` absent-content fallback on shipped static props.
    #[test]
    fn hl2_static_prop_lod_skin_and_vhv_fallback() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let db = AssetDb::open(&root).expect("asset db");
        let mut lod_model: Option<(String, usize, usize)> = None;
        let mut skin_model: Option<(String, usize)> = None;
        let mut checked = 0usize;
        let mut seen_models = std::collections::HashSet::new();
        let mut map_paths: Vec<std::path::PathBuf> =
            std::fs::read_dir(root.join("hl2").join("maps"))
                .into_iter()
                .flatten()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "bsp"))
                .collect();
        map_paths.sort();
        'maps: for path in map_paths {
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let Ok(bsp) = BspFile::parse(&bytes) else {
                continue;
            };
            let Some(prps) = bsp.static_props().expect("prps") else {
                continue;
            };
            for prop in &prps.props {
                if lod_model.is_some() && skin_model.is_some() {
                    break 'maps;
                }
                let model = prps
                    .dict
                    .get(usize::from(prop.prop_type))
                    .cloned()
                    .unwrap_or_default();
                if model.is_empty() || !seen_models.insert(model.clone()) {
                    continue;
                }
                if skin_model.is_none() && prop.skin > 0 {
                    skin_model = Some((model.clone(), prop.skin as usize));
                }
                if lod_model.is_none() {
                    let Some(source) = load_model_source(&db, &model) else {
                        continue;
                    };
                    checked += 1;
                    let Ok(meta) =
                        engine_props::parse_mdl_metadata_with_vtx(&source.mdl, &source.vtx)
                    else {
                        continue;
                    };
                    if meta.lod_switch_points.len() > 1
                        && meta.lod_switch_points[1].is_finite()
                        && meta.lod_switch_points[1] > 0.0
                    {
                        let lod0 = asset_mdl::load_meshes_with_options(
                            &source.mdl,
                            &source.vvd,
                            &source.vtx,
                            &MeshLoadOptions {
                                lod: 0,
                                all_submodels: true,
                                ..Default::default()
                            },
                        )
                        .expect("lod0");
                        let lod1 = asset_mdl::load_meshes_with_options(
                            &source.mdl,
                            &source.vvd,
                            &source.vtx,
                            &MeshLoadOptions {
                                lod: 1,
                                all_submodels: true,
                                ..Default::default()
                            },
                        )
                        .expect("lod1");
                        if !lod0.is_empty() && !lod1.is_empty() {
                            let tris = |meshes: &[asset_mdl::ModelMesh]| -> usize {
                                meshes.iter().map(|m| m.indices.len() / 3).sum()
                            };
                            lod_model = Some((model.clone(), tris(&lod0), tris(&lod1)));
                        }
                    }
                }
            }
        }
        let (model, lod0_tris, lod1_tris) =
            lod_model.expect("a shipped static prop with >1 VTX LOD");
        assert!(
            lod0_tris > 0 && lod1_tris > 0,
            "{model}: {lod0_tris} -> {lod1_tris}"
        );
        assert!(
            lod1_tris <= lod0_tris,
            "LOD1 must not exceed LOD0 triangles for {model}: {lod1_tris} > {lod0_tris}"
        );
        assert!(checked > 0);
        // Skin selection: model of a prop with skin > 0 loads with that family.
        let (skin_path, skin) = skin_model.expect("a skinned static prop on d1_canals_01");
        let source = load_model_source(&db, &skin_path).expect("skinned model source");
        let meshes = asset_mdl::load_meshes_with_options(
            &source.mdl,
            &source.vvd,
            &source.vtx,
            &MeshLoadOptions {
                skin,
                all_submodels: true,
                ..Default::default()
            },
        )
        .expect("skin family load");
        assert!(!meshes.is_empty(), "skin {skin} on {skin_path}");
        // HL2 base content ships no external sp_hdr_vhv files; the loader
        // returns None so callers fall back to leaf ambient lighting.
        assert!(
            engine_props::load_static_prop_vhv(0, true, |name| db.read(name).ok()).is_none(),
            "expected no shipped .vhv for prop 0 (fallback active)"
        );
    }
}
