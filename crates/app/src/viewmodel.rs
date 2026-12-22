//! First-person weapon viewmodel + animated studio-model app helpers.
//!
//! Owns the active weapon viewmodel (`models/weapons/v_*.mdl` from the
//! weapon catalog / scripts): loads the studio model through `engine-anim`,
//! converts its skinned meshes/materials into `engine-render`'s
//! [`SkinnedModelData`], drives its animation state machine from
//! [`CombatSnapshot`] / `CombatEvent` (`reloading`, `shots_fired`,
//! `switching`, `last_event`), and produces a camera-local skinned frame
//! rendered in the dedicated viewmodel pass (separate 54° projection and
//! cleared depth, so it never clips into world geometry).
//!
//! # NPC integration (parallel agent)
//!
//! The same helpers and renderer types drive world NPCs:
//!
//! ```ignore
//! # use std::sync::Arc;
//! # use engine_anim::{AnimInstance, StudioModel};
//! # use engine_assets::AssetDb;
//! # use engine_render::skinned::{SkinnedDraw, SkinnedFrame, SkinnedPass};
//! # use glam::{Mat4, Quat, Vec3};
//! # fn demo(db: &AssetDb) {
//! // 1. Load once (resolves include models and external .ani blocks).
//! let model = Arc::new(crate::viewmodel::load_studio_model(db, "models/zombie/classic.mdl").unwrap());
//! // 2. Convert to GPU-facing CPU data once (cached by the renderer).
//! let gpu_data = crate::viewmodel::build_skinned_model(&model, Some(db));
//! // 3. Per NPC: animation instance.
//! let mut anim = AnimInstance::new(Arc::clone(&model));
//! anim.play_activity("ACT_IDLE"); // or play_any_activity(&["ACT_RUN_RIFLE", "ACT_RUN"])
//! // 4. Per frame: choose activity / advance, then build draws.
//! anim.advance(1.0 / 60.0);
//! let entity = Mat4::from_rotation_translation(Quat::from_rotation_z(0.0), Vec3::new(100.0, 0.0, 0.0));
//! let models = [gpu_data];
//! let draws = [SkinnedDraw {
//!     model: 0,
//!     skin: 0,
//!     bodygroups: &[],
//!     bone_matrices: anim.skinning_matrices(),
//!     model_matrix: entity,
//!     clip_from_model: None,
//!     pass: SkinnedPass::World,
//!     tint: [0.55, 0.55, 0.55],
//!     sun_scale: 0.85,
//!     fog: true,
//! }];
//! let frame = SkinnedFrame { models: &models, draws: &draws };
//! // Pass `&frame` to Renderer::render_rgba_with_scene / WindowRenderer::render_with_scene.
//! # }
//! ```
//!
//! Attachments (`anim.attachment_matrix("eyes")`, `"muzzle"`, ...) and
//! activity/sequence lookup (`StudioModel::sequence_by_activity`,
//! `select_weighted_sequence`, `sequence_duration`) live in `engine-anim`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use engine_anim::{AnimError, AnimInstance, StudioModel, normalize_asset_path};
use engine_assets::{AssetDb, eye_material_textures, material_base_texture};
use engine_combat::{CombatEvent, CombatSnapshot, WeaponCatalog, WeaponId};
use engine_core::scene::{Camera, TextureData};
use engine_render::skinned::{
    SkinnedDraw, SkinnedEyeball, SkinnedFrame, SkinnedMaterial, SkinnedMeshData, SkinnedModelData,
    SkinnedPass, SkinnedVertex, viewmodel_clip_from_model, viewmodel_model_matrix,
};
use glam::{Mat4, Vec3};

/// Viewmodel vertical FOV (Source `viewmodel_fov 54`).
pub const VIEWMODEL_FOV_DEG: f32 = 54.0;
const VIEWMODEL_NEAR: f32 = 0.1;
const VIEWMODEL_FAR: f32 = 64.0;
/// Ambient light tint for the viewmodel pass (bright enough to read in
/// shadowed interiors without being unlit).
const VIEWMODEL_TINT: [f32; 3] = [0.82, 0.82, 0.84];
/// Fraction of the scene sun applied to the viewmodel.
const VIEWMODEL_SUN_SCALE: f32 = 0.32;

// ===========================================================================
// Studio model loading + skinned-data conversion (shared with NPC runtime)
// ===========================================================================

/// Load an HL2 studio model (MDL + VVD + DX90 VTX) from `db`, resolving
/// include models and external `.ani` blocks through the same database.
pub fn load_studio_model(db: &AssetDb, model_path: &str) -> Result<StudioModel, AnimError> {
    let normalized = normalize_asset_path(model_path);
    let stem = normalized
        .strip_suffix(".mdl")
        .unwrap_or(&normalized)
        .to_string();
    let read = |path: &str| db.read(path).ok();
    let mdl = read(&format!("{stem}.mdl"))
        .ok_or_else(|| AnimError::Invalid(format!("missing {stem}.mdl")))?;
    let vvd = read(&format!("{stem}.vvd"))
        .ok_or_else(|| AnimError::Invalid(format!("missing {stem}.vvd")))?;
    let vtx = read(&format!("{stem}.dx90.vtx"))
        .or_else(|| read(&format!("{stem}.vtx")))
        .ok_or_else(|| AnimError::Invalid(format!("missing {stem}.dx90.vtx / .vtx")))?;
    let mut resolver = |path: &str| read(path);
    StudioModel::load(&mdl, &vvd, &vtx, &mut resolver)
}

/// Convert an `engine-anim` [`StudioModel`] into the renderer's plain
/// CPU model data: skinned vertices, per-bodypart/submodel meshes and
/// per-skin materials resolved through `db` (or neutral fallbacks when
/// no database/material is available). Used by the viewmodel and reusable
/// for NPC models.
#[allow(dead_code)] // public helper for NPC runtime integration
pub fn build_skinned_model(model: &StudioModel, db: Option<&AssetDb>) -> SkinnedModelData {
    build_skinned_model_impl(model, db, |_| {})
}

/// Convert with a callback invoked once per material name whose base
/// texture could not be resolved (the original viewmodel controller logs
/// each missing material once).
pub fn build_skinned_model_logged(
    model: &StudioModel,
    db: Option<&AssetDb>,
    mut on_missing: impl FnMut(&str),
) -> SkinnedModelData {
    build_skinned_model_impl(model, db, |name| on_missing(name))
}

fn fallback_texture(name: &str) -> TextureData {
    TextureData {
        name: name.to_string(),
        width: 1,
        height: 1,
        rgba8: vec![180, 180, 190, 255],
        mips: Vec::new(),
    }
}

/// Procedural sclera fallback for eye materials whose shipped texture is
/// unavailable: a soft off-white sphere shading instead of an opaque
/// gray/black blob.
fn procedural_sclera_texture(name: &str) -> TextureData {
    const SIZE: u32 = 32;
    let mut rgba8 = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let u = (x as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let v = (y as f32 + 0.5) / SIZE as f32 * 2.0 - 1.0;
            let r = (u * u + v * v).sqrt().min(1.0);
            let shade = 1.0 - 0.16 * r * r;
            let vein = (u * 9.0 + v * 5.0).sin() * (v * 7.0 - u * 3.0).cos();
            let vein = if r > 0.45 {
                (vein - 0.75).max(0.0) * 18.0
            } else {
                0.0
            };
            rgba8.extend_from_slice(&[
                (228.0 * shade + vein).clamp(0.0, 255.0) as u8,
                (220.0 * shade - vein * 0.4).clamp(0.0, 255.0) as u8,
                (210.0 * shade - vein * 0.5).clamp(0.0, 255.0) as u8,
                255,
            ]);
        }
    }
    TextureData {
        name: name.to_string(),
        width: SIZE,
        height: SIZE,
        rgba8,
        mips: Vec::new(),
    }
}

/// Procedural radial iris/pupil fallback texture: transparent outside the
/// iris disc, fibrous blue-gray ring, dark limbal edge and black pupil.
fn procedural_iris_texture(name: &str) -> TextureData {
    const SIZE: u32 = 64;
    let mut rgba8 = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let u = (x as f32 + 0.5) / SIZE as f32 - 0.5;
            let v = (y as f32 + 0.5) / SIZE as f32 - 0.5;
            let rho = (u * u + v * v).sqrt() * 2.0;
            let angle = v.atan2(u);
            let fiber = 0.78 + 0.22 * (angle * 13.0).sin() * (rho * 17.0).cos();
            let (r, g, b, a) = if rho >= 1.0 {
                (0.0, 0.0, 0.0, 0.0)
            } else if rho < 0.30 {
                (8.0, 9.0, 12.0, 255.0)
            } else if rho < 0.84 {
                let t = (rho - 0.30) / 0.54;
                let ring = (1.0 - t * 0.35) * fiber;
                (62.0 * ring, 104.0 * ring, 158.0 * ring, 255.0)
            } else {
                let t = (rho - 0.84) / 0.16;
                let edge = 1.0 - t;
                (30.0 * edge, 42.0 * edge, 58.0 * edge, 255.0)
            };
            rgba8.extend_from_slice(&[r as u8, g as u8, b as u8, a as u8]);
        }
    }
    TextureData {
        name: name.to_string(),
        width: SIZE,
        height: SIZE,
        rgba8,
        mips: Vec::new(),
    }
}

fn build_skinned_model_impl(
    model: &StudioModel,
    db: Option<&AssetDb>,
    mut on_missing: impl FnMut(&str),
) -> SkinnedModelData {
    let skin_count = model.skin_family_count();
    // Distinct texture-table ids referenced by meshes across every skin.
    let mut texture_ids: Vec<usize> = Vec::new();
    for mesh_idx in 0..model.meshes.len() {
        for skin in 0..skin_count {
            if let Some(tex_id) = model.mesh_texture_id(mesh_idx, skin)
                && !texture_ids.contains(&tex_id)
            {
                texture_ids.push(tex_id);
            }
        }
    }
    if texture_ids.is_empty() {
        texture_ids.push(0);
    }
    // Texture-table entries used by eyeball surface meshes get a procedural
    // sclera/iris fallback when content or the eye material is missing.
    let mut eye_texture_ids: HashSet<usize> = HashSet::new();
    for (mesh_idx, mesh) in model.meshes.iter().enumerate() {
        if mesh.eyeball_index.is_none() {
            continue;
        }
        for skin in 0..skin_count {
            if let Some(tex_id) = model.mesh_texture_id(mesh_idx, skin) {
                eye_texture_ids.insert(tex_id);
            }
        }
    }
    let mut materials = Vec::with_capacity(texture_ids.len());
    let mut material_index_by_tex: HashMap<usize, u32> = HashMap::new();
    for (slot, &tex_id) in texture_ids.iter().enumerate() {
        let candidates: &[String] = model
            .material_candidates
            .get(tex_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let fallback_name = model
            .materials
            .get(tex_id)
            .cloned()
            .unwrap_or_else(|| format!("material{tex_id}"));
        let valid_texture = |texture: Option<TextureData>| {
            texture.filter(|tex| tex.width > 0 && tex.height > 0 && !tex.rgba8.is_empty())
        };
        let mut chosen_name: Option<String> = None;
        let mut chosen_texture: Option<TextureData> = None;
        let mut chosen_vmt: Option<asset_vmt::VmtMaterial> = None;
        if let Some(db) = db {
            // Studio material resolution searches each `$cdmaterials`
            // directory for `<dir>/<texture-name>.vmt`. Prefer the first
            // candidate whose material has a decodable base texture, then
            // one with any VMT. Eye shaders resolve their sclera/iris slots
            // and platform-conditional VMTs fall back to their DX90 branch.
            for cand in candidates {
                let Some(mat) = db.material(cand).ok().flatten() else {
                    continue;
                };
                let eye_info = eye_material_textures(&mat);
                let base_name = eye_info
                    .as_ref()
                    .and_then(|info| info.base_texture.clone())
                    .or_else(|| material_base_texture(&mat));
                let texture = valid_texture(
                    base_name
                        .as_deref()
                        .and_then(|name| db.texture_data_by_name(name).ok().flatten()),
                );
                if texture.is_some() {
                    chosen_name = Some(cand.clone());
                    chosen_texture = texture;
                    chosen_vmt = Some(mat);
                    break;
                }
                if chosen_name.is_none() {
                    chosen_name = Some(cand.clone());
                    chosen_vmt = Some(mat);
                }
            }
        }
        let display_name = chosen_name.unwrap_or(fallback_name);
        let vmt_eye = chosen_vmt.as_ref().and_then(eye_material_textures);
        let is_eye = vmt_eye.is_some() || eye_texture_ids.contains(&tex_id);
        let (alpha_test, translucent, additive) = match &chosen_vmt {
            Some(mat) => {
                let alpha_test = if mat.is_alpha_tested() {
                    mat.alpha_test_reference().unwrap_or(0.5).clamp(0.01, 1.0)
                } else {
                    0.0
                };
                (alpha_test, mat.is_translucent(), mat.is_additive())
            }
            None => (0.0, false, false),
        };
        let mut iris: Option<TextureData> = None;
        if let Some(info) = &vmt_eye {
            if let (Some(db), Some(iris_name)) = (db, info.iris_texture.as_deref()) {
                iris = valid_texture(db.texture_data_by_name(iris_name).ok().flatten());
            }
        }
        if is_eye && iris.is_none() {
            iris = Some(procedural_iris_texture(&format!("{display_name}#iris")));
        }
        let mut base_missing = false;
        let texture = match valid_texture(chosen_texture) {
            Some(tex) => tex,
            None => {
                base_missing = true;
                if is_eye {
                    procedural_sclera_texture(&format!("{display_name}#sclera"))
                } else {
                    fallback_texture(&display_name)
                }
            }
        };
        if base_missing {
            on_missing(&display_name);
        }
        materials.push(SkinnedMaterial {
            name: display_name,
            texture,
            alpha_test,
            translucent,
            additive,
            iris,
        });
        material_index_by_tex.insert(tex_id, slot as u32);
    }
    if materials.is_empty() {
        materials.push(SkinnedMaterial::opaque(
            "viewmodel-fallback",
            fallback_texture("viewmodel-fallback"),
        ));
    }

    let eyeball_bind_poses = model.eyeball_bind_poses();
    let mut meshes = Vec::with_capacity(model.meshes.len());
    for (mesh_idx, src) in model.meshes.iter().enumerate() {
        if src.positions.is_empty() || src.indices.is_empty() {
            continue;
        }
        let count = src
            .positions
            .len()
            .min(src.normals.len())
            .min(src.uv.len())
            .min(src.bone_indices.len())
            .min(src.bone_weights.len());
        let mut vertices = Vec::with_capacity(count);
        for i in 0..count {
            vertices.push(SkinnedVertex {
                position: src.positions[i],
                normal: src.normals[i],
                uv: src.uv[i],
                bone_indices: src.bone_indices[i],
                bone_weights: src.bone_weights[i],
            });
        }
        let mut material_by_skin = Vec::with_capacity(skin_count);
        for skin in 0..skin_count {
            let idx = model
                .mesh_texture_id(mesh_idx, skin)
                .and_then(|tex_id| material_index_by_tex.get(&tex_id).copied())
                .unwrap_or(0);
            material_by_skin.push(idx);
        }
        let eyeball = src.eyeball_index.and_then(|eyeball_index| {
            let pose = eyeball_bind_poses
                .get(usize::from(eyeball_index))
                .copied()
                .flatten()?;
            Some(SkinnedEyeball {
                bone: u16::try_from(pose.bone).unwrap_or(u16::MAX),
                origin: pose.origin.to_array(),
                up: pose.up.to_array(),
                forward: pose.forward.to_array(),
                iris_scale: pose.iris_scale,
                z_offset: pose.z_offset,
                radius: pose.radius,
            })
        });
        meshes.push(SkinnedMeshData {
            body_part: src.body_part,
            submodel: src.submodel,
            vertices,
            indices: src.indices.clone(),
            material_by_skin,
            eyeball,
        });
    }
    SkinnedModelData {
        name: model.name.clone(),
        materials,
        meshes,
        num_skins: skin_count,
    }
}

/// Fallback built-in viewmodel path when the loaded weapon definition has
/// no `viewmodel` key (e.g. `WeaponCatalog::builtin()` without scripts).
pub fn default_viewmodel_path(id: WeaponId) -> &'static str {
    id.default_viewmodel()
}

// ===========================================================================
// Viewmodel animation state machine
// ===========================================================================

/// One-shot viewmodel animations layered over the looping idle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OneShot {
    Draw,
    Holster,
    Fire,
    FireSecondary,
    Reload,
}

struct ActiveViewmodel {
    weapon: WeaponId,
    model: Arc<StudioModel>,
    gpu: SkinnedModelData,
    anim: AnimInstance,
    one_shot: Option<OneShot>,
}

/// Player motion sampled by the host each frame to drive viewmodel sway,
/// weapon bob, velocity inertia and landing dip.
#[derive(Debug, Clone, Copy, Default)]
pub struct ViewmodelMotionInput {
    /// Player velocity along the horizontal view forward (units/sec).
    pub velocity_forward: f32,
    /// Player velocity along the camera right vector (units/sec).
    pub velocity_right: f32,
    /// Vertical player velocity (units/sec, positive up).
    pub vertical_velocity: f32,
    pub on_ground: bool,
    /// Mouse look delta this frame in degrees (Source convention: positive
    /// yaw turns left, positive pitch looks down).
    pub look_delta_yaw_deg: f32,
    pub look_delta_pitch_deg: f32,
}

/// Spring-damped procedural viewmodel pose (camera-local Source model space:
/// +X forward, +Y left, +Z up).
#[derive(Debug, Clone, Copy, Default)]
struct ViewmodelMotionState {
    sway_yaw: f32,
    sway_yaw_vel: f32,
    sway_pitch: f32,
    sway_pitch_vel: f32,
    vel_forward: f32,
    vel_right: f32,
    bob_phase: f32,
    bob_amount: f32,
    dip: f32,
    dip_vel: f32,
    was_on_ground: bool,
    last_air_z: f32,
    started: bool,
}

fn spring_to(
    value: &mut f32,
    velocity: &mut f32,
    target: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
) {
    let accel = (target - *value) * stiffness - *velocity * damping;
    *velocity += accel * dt;
    *value += *velocity * dt;
}

impl ViewmodelMotionState {
    fn step(&mut self, dt: f32, input: &ViewmodelMotionInput) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.1);
        let turn_yaw = input.look_delta_yaw_deg / dt;
        let turn_pitch = input.look_delta_pitch_deg / dt;
        // Counter-rotate against the look turn rate while it is happening;
        // the spring settles the weapon back to rest when the mouse stops.
        let target_yaw = (-turn_yaw * 0.012).clamp(-8.0, 8.0);
        let target_pitch = (-turn_pitch * 0.012).clamp(-8.0, 8.0);
        for _ in 0..2 {
            let h = dt * 0.5;
            spring_to(
                &mut self.sway_yaw,
                &mut self.sway_yaw_vel,
                target_yaw,
                140.0,
                16.0,
                h,
            );
            spring_to(
                &mut self.sway_pitch,
                &mut self.sway_pitch_vel,
                target_pitch,
                140.0,
                16.0,
                h,
            );
            spring_to(&mut self.dip, &mut self.dip_vel, 0.0, 120.0, 14.0, h);
        }
        self.sway_yaw = self.sway_yaw.clamp(-12.0, 12.0);
        self.sway_pitch = self.sway_pitch.clamp(-12.0, 12.0);
        self.dip = self.dip.clamp(-2.5, 1.2);

        let k = 1.0 - (-12.0 * dt).exp();
        let vf = if input.velocity_forward.is_finite() {
            input.velocity_forward
        } else {
            0.0
        };
        let vr = if input.velocity_right.is_finite() {
            input.velocity_right
        } else {
            0.0
        };
        self.vel_forward += (vf - self.vel_forward) * k;
        self.vel_right += (vr - self.vel_right) * k;

        let speed = (vf * vf + vr * vr).sqrt();
        let target_amount = if input.on_ground && speed > 1.0 {
            (speed / 320.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.bob_amount += (target_amount - self.bob_amount) * (1.0 - (-9.0 * dt).exp());
        if input.on_ground && speed > 1.0 {
            self.bob_phase = (self.bob_phase + speed * dt * 0.032) % std::f32::consts::TAU;
        } else if self.bob_amount < 0.005 {
            self.bob_amount = 0.0;
        }

        if !input.on_ground {
            self.last_air_z = input.vertical_velocity;
        } else if self.started && !self.was_on_ground {
            if self.last_air_z < -40.0 {
                let fall = self.last_air_z.abs().clamp(0.0, 900.0);
                self.dip_vel -= (fall / 450.0).clamp(0.0, 1.8) * 7.0;
            }
            self.last_air_z = 0.0;
        }
        if !self.started {
            self.started = true;
        }
        self.was_on_ground = input.on_ground;
    }

    fn local_transform(&self) -> Mat4 {
        let bob_v = (self.bob_phase * 2.0).sin() * 0.55 * self.bob_amount;
        let bob_h = self.bob_phase.sin() * 0.38 * self.bob_amount;
        // Inertia: weapon lags acceleration opposite the motion direction.
        let forward = (-self.vel_forward * 0.0022).clamp(-1.8, 1.8);
        let left = (self.vel_right * 0.0016 + bob_h).clamp(-1.8, 1.8) + self.sway_yaw * 0.02;
        let up = (bob_v + self.dip).clamp(-2.6, 1.4);
        let yaw_rad = self.sway_yaw.to_radians();
        let pitch_rad = self.sway_pitch.to_radians();
        let roll_rad = (-self.sway_yaw * 0.35 - self.vel_right * 0.0075).to_radians();
        Mat4::from_translation(Vec3::new(forward, left, up))
            * Mat4::from_rotation_z(yaw_rad)
            * Mat4::from_rotation_y(pitch_rad)
            * Mat4::from_rotation_x(roll_rad)
    }

    #[cfg(test)]
    fn translation(&self) -> Vec3 {
        self.local_transform().w_axis.truncate()
    }
}

/// Cached combined model array for world NPC draws plus the active
/// viewmodel model. Rebuilt only when the world model slice or the active
/// viewmodel model changes, so large CPU mesh data is not cloned per frame.
#[derive(Default)]
struct CombinedSkinnedCache {
    models: Vec<SkinnedModelData>,
    world_ptrs: Vec<usize>,
    viewmodel_ptr: Option<usize>,
    viewmodel_generation: u64,
}

/// Per-app first-person viewmodel controller. Missing content/models or
/// `--no-viewmodel` degrade to rendering no viewmodel (log once).
pub struct ViewmodelController {
    enabled: bool,
    visible: bool,
    paths: [Option<String>; WeaponId::COUNT],
    content: Option<PathBuf>,
    db: Option<AssetDb>,
    db_opened: bool,
    cache: HashMap<WeaponId, Option<(Arc<StudioModel>, SkinnedModelData)>>,
    logged: HashSet<String>,
    active: Option<ActiveViewmodel>,
    current_weapon: Option<WeaponId>,
    was_switching: bool,
    was_reloading: bool,
    last_shots: u32,
    motion: ViewmodelMotionState,
    combined: CombinedSkinnedCache,
    /// Bumped whenever the active weapon model changes so the combined
    /// world+viewmodel model cache refreshes even if an allocation reuses an
    /// address.
    model_generation: u64,
}

impl ViewmodelController {
    /// Controller that renders nothing (e.g. `--no-viewmodel`).
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            visible: false,
            paths: std::array::from_fn(|_| None),
            content: None,
            db: None,
            db_opened: true,
            cache: HashMap::new(),
            logged: HashSet::new(),
            active: None,
            current_weapon: None,
            was_switching: false,
            was_reloading: false,
            last_shots: 0,
            motion: ViewmodelMotionState::default(),
            combined: CombinedSkinnedCache::default(),
            model_generation: 0,
        }
    }

    /// Build a controller from the loaded weapon catalog + content root.
    /// Model paths come from each `WeaponDef.viewmodel` (shipped scripts)
    /// with built-in fallbacks for the default catalog.
    pub fn from_catalog(catalog: &WeaponCatalog, content: Option<&Path>, enabled: bool) -> Self {
        let mut paths: [Option<String>; WeaponId::COUNT] = std::array::from_fn(|_| None);
        for id in WeaponId::ALL {
            let path = catalog
                .def(id)
                .viewmodel
                .clone()
                .filter(|p| !p.trim().is_empty())
                .unwrap_or_else(|| default_viewmodel_path(id).to_string());
            paths[id.index()] = Some(path);
        }
        if !enabled {
            let mut disabled = Self::disabled();
            disabled.paths = paths;
            disabled.content = content.map(Path::to_path_buf);
            return disabled;
        }
        Self {
            enabled: true,
            visible: false,
            paths,
            content: content.map(Path::to_path_buf),
            db: None,
            db_opened: false,
            cache: HashMap::new(),
            logged: HashSet::new(),
            active: None,
            current_weapon: None,
            was_switching: false,
            was_reloading: false,
            last_shots: 0,
            motion: ViewmodelMotionState::default(),
            combined: CombinedSkinnedCache::default(),
            model_generation: 0,
        }
    }

    #[allow(dead_code)] // usage introspection
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Whether the viewmodel should currently be drawn by the host (set
    /// from walk-mode / playing / alive state).
    pub fn is_visible(&self) -> bool {
        self.enabled && self.visible && self.active.is_some()
    }

    pub fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_weapon(&self) -> Option<WeaponId> {
        self.active.as_ref().map(|a| a.weapon)
    }

    /// True when a viewmodel model is loaded for the current weapon.
    pub fn has_active_model(&self) -> bool {
        self.active.is_some()
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_one_shot(&self) -> Option<OneShot> {
        self.active.as_ref().and_then(|a| a.one_shot)
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_sequence(&self) -> Option<usize> {
        self.active.as_ref().and_then(|a| a.anim.sequence())
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_sequence_label(&self) -> Option<&str> {
        let active = self.active.as_ref()?;
        let seq = active.anim.sequence()?;
        active.model.sequences().get(seq).map(|s| s.label.as_str())
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_model_name(&self) -> Option<&str> {
        self.active.as_ref().map(|a| a.model.name.as_str())
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn active_skinning_matrices(&self) -> Option<&[glam::Mat4]> {
        self.active.as_ref().map(|a| a.anim.skinning_matrices())
    }

    fn log_once(&mut self, key: String, message: String) {
        if self.logged.insert(key) {
            eprintln!("viewmodel: {message}");
        }
    }

    fn ensure_db(&mut self) -> Option<&AssetDb> {
        if !self.db_opened {
            self.db_opened = true;
            if let Some(root) = self.content.clone() {
                match AssetDb::open(&root) {
                    Ok(db) => self.db = Some(db),
                    Err(error) => {
                        eprintln!(
                            "viewmodel: failed to open content {} ({error}); viewmodel disabled",
                            root.display()
                        );
                    }
                }
            }
        }
        self.db.as_ref()
    }

    fn load_weapon(&mut self, id: WeaponId) -> Option<(Arc<StudioModel>, SkinnedModelData)> {
        if let Some(cached) = self.cache.get(&id) {
            return cached.clone();
        }
        let Some(path) = self.paths[id.index()].clone() else {
            self.cache.insert(id, None);
            return None;
        };
        if self.content.is_none() {
            self.log_once(
                format!("no-content:{}", id.classname()),
                format!("no content root available; no viewmodel for {}", id.label()),
            );
            self.cache.insert(id, None);
            return None;
        }
        let Some(db) = self.ensure_db() else {
            self.cache.insert(id, None);
            return None;
        };
        let model = match load_studio_model(db, &path) {
            Ok(model) => model,
            Err(error) => {
                self.log_once(
                    format!("missing:{path}"),
                    format!(
                        "could not load {path} ({error}); no viewmodel for {}",
                        id.label()
                    ),
                );
                self.cache.insert(id, None);
                return None;
            }
        };
        let mut missing = Vec::new();
        let gpu =
            build_skinned_model_logged(&model, Some(db), |name| missing.push(name.to_string()));
        for name in missing {
            self.log_once(
                format!("texmiss:{name}"),
                format!("material texture missing for {name}; using fallback colour"),
            );
        }
        let model = Arc::new(model);
        let stats = model.stats.clone();
        eprintln!(
            "viewmodel: loaded {path} for {} ({} bones, {} sequences, {} anims, {} meshes, {} materials)",
            id.label(),
            stats.num_bones,
            stats.num_sequences,
            stats.num_animations,
            stats.num_meshes,
            gpu.materials.len()
        );
        let entry = (model, gpu);
        self.cache.insert(id, Some(entry.clone()));
        Some(entry)
    }

    fn start_one_shot(active: &mut ActiveViewmodel, kind: OneShot) -> bool {
        let candidates: &[&str] = match (kind, active.weapon) {
            (OneShot::Draw, _) => &["ACT_VM_DRAW"],
            (OneShot::Holster, _) => &["ACT_VM_HOLSTER"],
            (OneShot::Fire, WeaponId::Crowbar) => {
                &["ACT_VM_HITCENTER", "ACT_VM_MISSCENTER", "ACT_VM_HITKILL"]
            }
            (OneShot::FireSecondary, WeaponId::Crowbar) => {
                &["ACT_VM_MISSCENTER", "ACT_VM_HITCENTER", "ACT_VM_HITKILL"]
            }
            (OneShot::Fire, _) => &["ACT_VM_PRIMARYATTACK", "ACT_VM_RECOIL1"],
            (OneShot::FireSecondary, _) => &[
                "ACT_VM_SECONDARYATTACK",
                "ACT_VM_PRIMARYATTACK",
                "ACT_VM_RECOIL1",
            ],
            (OneShot::Reload, _) => &["ACT_VM_RELOAD", "ACT_SHOTGUN_RELOAD_START"],
        };
        if active.anim.play_any_activity(candidates) {
            active.anim.set_looping(false);
            active.one_shot = Some(kind);
            true
        } else {
            false
        }
    }

    fn play_idle(active: &mut ActiveViewmodel) -> bool {
        let played = if active.anim.play_activity("ACT_VM_IDLE") {
            true
        } else if let Some(seq) = active
            .model
            .sequences()
            .iter()
            .position(|seq| seq.is_looping())
        {
            active.anim.play_sequence(seq)
        } else {
            false
        };
        if played {
            active.anim.set_looping(true);
        }
        active.one_shot = None;
        played
    }

    /// Advance the viewmodel state machine from a combat snapshot and
    /// integrate animation time by `dt` seconds (no player motion; used by
    /// screenshots and tests).
    pub fn update(&mut self, dt: f32, snapshot: &CombatSnapshot) {
        self.update_with_motion(dt, snapshot, &ViewmodelMotionInput::default());
    }

    /// Like [`Self::update`] plus player motion driving the sway/bob/inertia
    /// spring pose.
    pub fn update_with_motion(
        &mut self,
        dt: f32,
        snapshot: &CombatSnapshot,
        motion: &ViewmodelMotionInput,
    ) {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(0.1)
        } else {
            0.0
        };
        if dt > 0.0 {
            self.motion.step(dt, motion);
        }
        if !self.enabled {
            self.visible = false;
            self.current_weapon = snapshot.weapon;
            self.last_shots = snapshot.shots_fired;
            return;
        }
        let weapon_changed = snapshot.weapon != self.current_weapon;
        if weapon_changed {
            self.current_weapon = snapshot.weapon;
            self.active = snapshot.weapon.and_then(|id| {
                let (model, gpu) = self.load_weapon(id)?;
                Some(ActiveViewmodel {
                    weapon: id,
                    anim: AnimInstance::new(Arc::clone(&model)),
                    model,
                    gpu,
                    one_shot: None,
                })
            });
            self.model_generation = self.model_generation.wrapping_add(1);
            self.last_shots = snapshot.shots_fired;
            self.was_switching = snapshot.switching;
            self.was_reloading = snapshot.reloading;
            if let Some(active) = &mut self.active {
                if snapshot.switching {
                    // Drawing phase after a switch: play the draw one-shot.
                    if !Self::start_one_shot(active, OneShot::Draw) {
                        Self::play_idle(active);
                    }
                } else {
                    Self::play_idle(active);
                }
                if dt > 0.0 {
                    active.anim.advance(dt);
                }
            }
            return;
        }

        let Some(active) = &mut self.active else {
            self.last_shots = snapshot.shots_fired;
            self.was_switching = snapshot.switching;
            self.was_reloading = snapshot.reloading;
            return;
        };

        // Beginning of a holster (switch requested, weapon still active).
        if snapshot.switching
            && !self.was_switching
            && snapshot.weapon == Some(active.weapon)
            && active.one_shot != Some(OneShot::Draw)
        {
            let _ = Self::start_one_shot(active, OneShot::Holster);
        }

        // A trigger pull / swing / throw increments `shots_fired`.
        let shots = snapshot.shots_fired;
        if shots > self.last_shots {
            self.last_shots = shots;
            if !snapshot.reloading && !snapshot.switching && snapshot.alive {
                let secondary = matches!(
                    snapshot.last_event,
                    Some(CombatEvent::Fired {
                        weapon,
                        secondary: true,
                        ..
                    }) if weapon == active.weapon
                );
                let kind = if secondary {
                    OneShot::FireSecondary
                } else {
                    OneShot::Fire
                };
                let _ = Self::start_one_shot(active, kind);
            }
        }

        // Reload starts on entering the reload state and repeats while the
        // reload timer is still running (e.g. shell-by-shell shotgun).
        if snapshot.reloading && active.one_shot != Some(OneShot::Reload) {
            let _ = Self::start_one_shot(active, OneShot::Reload);
        }

        if dt > 0.0 {
            active.anim.advance(dt);
        }

        let mut return_to_idle = false;
        if let Some(kind) = active.one_shot {
            match kind {
                OneShot::Reload => {
                    if snapshot.reloading {
                        if active.anim.is_finished() {
                            let _ = Self::start_one_shot(active, OneShot::Reload);
                        }
                    } else {
                        return_to_idle = true;
                    }
                }
                _ => {
                    if active.anim.is_finished() {
                        return_to_idle = true;
                    }
                }
            }
        }
        if return_to_idle {
            active.one_shot = None;
            Self::play_idle(active);
        }
        self.was_switching = snapshot.switching;
        self.was_reloading = snapshot.reloading;
    }

    /// Invoke `f` with a renderer-ready viewmodel frame when the viewmodel
    /// is visible and loaded. Returns `None` when nothing should be drawn.
    #[allow(dead_code)] // preserved standalone viewmodel helper (tests/introspection)
    pub fn with_skinned<R>(
        &self,
        camera: &Camera,
        f: impl FnOnce(&SkinnedFrame<'_>) -> R,
    ) -> Option<R> {
        if !self.is_visible() {
            return None;
        }
        let active = self.active.as_ref()?;
        let local = self.motion.local_transform();
        let draws = [SkinnedDraw {
            model: 0,
            skin: 0,
            bodygroups: &[],
            bone_matrices: active.anim.skinning_matrices(),
            model_matrix: viewmodel_model_matrix(camera) * local,
            clip_from_model: Some(
                viewmodel_clip_from_model(camera, VIEWMODEL_FOV_DEG, VIEWMODEL_NEAR, VIEWMODEL_FAR)
                    * local,
            ),
            pass: SkinnedPass::Viewmodel,
            tint: VIEWMODEL_TINT,
            sun_scale: VIEWMODEL_SUN_SCALE,
            fog: false,
        }];
        let models = std::slice::from_ref(&active.gpu);
        let frame = SkinnedFrame {
            models,
            draws: &draws,
        };
        Some(f(&frame))
    }

    /// Build a combined skinned frame from world NPC draws plus the active
    /// viewmodel draw and pass it to `f`. Always invokes `f`: when the
    /// viewmodel is hidden the world frame is passed through unchanged.
    /// The combined model data array is cached across frames and refreshed
    /// only when the world model list or active weapon model changes.
    pub fn with_combined_world_skinned<R>(
        &mut self,
        camera: &Camera,
        world: &SkinnedFrame<'_>,
        f: impl FnOnce(&SkinnedFrame<'_>) -> R,
    ) -> R {
        if !self.is_visible() {
            return f(world);
        }
        let Self {
            active,
            motion,
            combined,
            model_generation,
            ..
        } = self;
        let Some(active) = active.as_ref() else {
            return f(world);
        };
        let generation = *model_generation;
        let world_model_count = world.models.len();
        let viewmodel_ptr = (&active.gpu as *const SkinnedModelData) as usize;
        let world_matches = combined.world_ptrs.len() == world_model_count
            && combined
                .world_ptrs
                .iter()
                .zip(world.models.iter())
                .all(|(ptr, model)| *ptr == (model as *const SkinnedModelData) as usize);
        if !world_matches {
            // World NPC model set changed (new model path loaded): refresh
            // the cached clones and invalidate the viewmodel slot.
            combined.models.clear();
            combined.models.reserve(world_model_count + 1);
            combined.models.extend(world.models.iter().cloned());
            combined.world_ptrs.clear();
            combined.world_ptrs.extend(
                world
                    .models
                    .iter()
                    .map(|model| (model as *const SkinnedModelData) as usize),
            );
            combined.viewmodel_ptr = None;
        }
        let viewmodel_matches = combined.viewmodel_ptr == Some(viewmodel_ptr)
            && combined.viewmodel_generation == generation
            && combined.models.len() == world_model_count + 1;
        if !viewmodel_matches {
            // Only the active weapon changed: replace the appended viewmodel
            // model slot; world NPC model data stays cached.
            if combined.models.len() > world_model_count {
                combined.models.truncate(world_model_count);
            }
            combined.models.push(active.gpu.clone());
            combined.viewmodel_ptr = Some(viewmodel_ptr);
            combined.viewmodel_generation = generation;
        }
        let local = motion.local_transform();
        let mut draws: Vec<SkinnedDraw<'_>> = Vec::with_capacity(world.draws.len() + 1);
        for draw in world.draws {
            draws.push(SkinnedDraw {
                model: draw.model,
                skin: draw.skin,
                bodygroups: draw.bodygroups,
                bone_matrices: draw.bone_matrices,
                model_matrix: draw.model_matrix,
                clip_from_model: draw.clip_from_model,
                pass: draw.pass,
                tint: draw.tint,
                sun_scale: draw.sun_scale,
                fog: draw.fog,
            });
        }
        draws.push(SkinnedDraw {
            model: world_model_count,
            skin: 0,
            bodygroups: &[],
            bone_matrices: active.anim.skinning_matrices(),
            model_matrix: viewmodel_model_matrix(camera) * local,
            clip_from_model: Some(
                viewmodel_clip_from_model(camera, VIEWMODEL_FOV_DEG, VIEWMODEL_NEAR, VIEWMODEL_FAR)
                    * local,
            ),
            pass: SkinnedPass::Viewmodel,
            tint: VIEWMODEL_TINT,
            sun_scale: VIEWMODEL_SUN_SCALE,
            fog: false,
        });
        let frame = SkinnedFrame {
            models: &combined.models,
            draws: &draws,
        };
        f(&frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_combat::{CombatState, FrameInput, NoTargets, NoWorld};

    fn snapshot_with(combat: &CombatState) -> CombatSnapshot {
        combat.snapshot()
    }

    #[test]
    fn disabled_controller_never_visible_and_missing_content_is_graceful() {
        let catalog = WeaponCatalog::builtin();
        let mut controller = ViewmodelController::from_catalog(&catalog, None, false);
        assert!(!controller.is_enabled());
        controller.set_visible(true);
        let combat = CombatState::with_loadout(catalog.clone());
        let snap = snapshot_with(&combat);
        controller.update(0.016, &snap);
        assert!(!controller.is_visible());
        assert!(controller.active_weapon().is_none());
        assert!(controller.with_skinned(&dummy_camera(), |_| ()).is_none());

        // Enabled but no content root: loading fails gracefully (no panic).
        let mut no_content = ViewmodelController::from_catalog(&catalog, None, true);
        no_content.set_visible(true);
        no_content.update(0.016, &snap);
        assert!(no_content.active_weapon().is_none());
        assert!(!no_content.is_visible());
    }

    #[test]
    fn motion_sway_bob_inertia_and_landing_dip() {
        // Mouse look sway: sustained turn right (negative yaw delta)
        // counter-rotates the weapon, then the spring settles back to rest.
        let dt = 1.0 / 60.0;
        let mut sway = ViewmodelMotionState::default();
        for _ in 0..10 {
            sway.step(
                dt,
                &ViewmodelMotionInput {
                    look_delta_yaw_deg: -4.0,
                    look_delta_pitch_deg: 2.0,
                    ..Default::default()
                },
            );
        }
        assert!(sway.sway_yaw > 0.2, "yaw sway {}", sway.sway_yaw);
        assert!(sway.sway_pitch < -0.1, "pitch sway {}", sway.sway_pitch);
        let peak = sway.sway_yaw.abs();
        for _ in 0..120 {
            sway.step(dt, &ViewmodelMotionInput::default());
        }
        assert!(
            sway.sway_yaw.abs() < peak * 0.1,
            "sway should settle: {} vs {}",
            sway.sway_yaw,
            peak
        );

        // Ground bob + forward inertia.
        let mut bob = ViewmodelMotionState::default();
        let mut max_bob = 0.0f32;
        for _ in 0..120 {
            bob.step(
                dt,
                &ViewmodelMotionInput {
                    velocity_forward: 300.0,
                    on_ground: true,
                    ..Default::default()
                },
            );
            max_bob = max_bob.max(bob.translation().z.abs());
        }
        assert!(max_bob > 0.15, "bob should be visible: {max_bob}");
        assert!(
            bob.translation().x < -0.3,
            "forward motion lags the weapon back: {:?}",
            bob.translation()
        );

        // Strafing adds lateral lag + roll.
        let strafe_before = bob.local_transform();
        for _ in 0..20 {
            bob.step(
                dt,
                &ViewmodelMotionInput {
                    velocity_right: 250.0,
                    on_ground: true,
                    ..Default::default()
                },
            );
        }
        assert!(
            bob.translation().y > 0.15,
            "right strafe lags the weapon left: {:?}",
            bob.translation()
        );
        assert_ne!(strafe_before, bob.local_transform());

        // Landing dip after falling.
        let mut land = ViewmodelMotionState::default();
        land.step(
            dt,
            &ViewmodelMotionInput {
                on_ground: false,
                vertical_velocity: -400.0,
                ..Default::default()
            },
        );
        let mut min_z = 0.0f32;
        for _ in 0..40 {
            land.step(
                dt,
                &ViewmodelMotionInput {
                    on_ground: true,
                    ..Default::default()
                },
            );
            min_z = min_z.min(land.translation().z);
        }
        assert!(min_z < -0.15, "landing should dip the weapon: {min_z}");
        assert!(
            land.local_transform()
                .to_cols_array()
                .iter()
                .all(|v| v.is_finite())
        );
    }

    fn dummy_camera() -> Camera {
        Camera {
            eye: glam::Vec3::ZERO,
            forward: glam::Vec3::X,
            up: glam::Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 16.0 / 9.0,
            znear: 1.447,
            zfar: 16384.0,
        }
    }

    #[test]
    fn fallback_viewmodel_paths_cover_all_weapons() {
        for id in WeaponId::ALL {
            assert!(default_viewmodel_path(id).ends_with(".mdl"));
            let catalog = WeaponCatalog::builtin();
            let controller = ViewmodelController::from_catalog(&catalog, None, true);
            assert_eq!(
                controller.paths[id.index()].as_deref(),
                Some(default_viewmodel_path(id))
            );
        }
    }

    /// HL2_DIR-gated: load the real weapon viewmodels, drive the state
    /// machine through switch/fire/reload transitions and verify the
    /// animation sequences change and remain finite.
    #[test]
    fn hl2_viewmodel_state_machine_follows_combat_snapshot() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let content = PathBuf::from(hl2_dir);
        let catalog = WeaponCatalog::load_from_content(&content);
        let mut combat = CombatState::with_loadout(catalog.clone());
        combat.give_all();
        combat.refill_all_ammo();
        let _ = combat.take_events();
        let mut controller = ViewmodelController::from_catalog(&catalog, Some(&content), true);
        controller.set_visible(true);

        // Step helper mimicking the app's fixed-step combat + render dt.
        let dt = 1.0 / 60.0;
        let step = |combat: &mut CombatState, controller: &mut ViewmodelController, dt: f32| {
            let input = FrameInput::new(glam::Vec3::ZERO, glam::Vec3::X);
            combat.step(dt, &input, &NoWorld, &mut NoTargets);
            let _ = combat.take_events();
            let snap = combat.snapshot();
            controller.update(dt, &snap);
        };

        // Initial load: default active weapon (crowbar) idle animation.
        step(&mut combat, &mut controller, dt);
        assert_eq!(controller.active_weapon(), Some(WeaponId::Crowbar));
        assert!(controller.is_visible());
        assert_eq!(controller.active_one_shot(), None);
        assert_eq!(
            controller.active_sequence_label(),
            Some("idle01"),
            "crowbar starts on its looping idle"
        );

        // Switch to pistol (slot 2): holster -> draw -> idle.
        combat.select_slot(2);
        let mut saw_holster = false;
        let mut saw_draw = false;
        let mut saw_pistol = false;
        for _ in 0..180 {
            step(&mut combat, &mut controller, dt);
            if controller.active_one_shot() == Some(OneShot::Holster) {
                saw_holster = true;
            }
            if controller.active_weapon() == Some(WeaponId::Pistol) {
                saw_pistol = true;
                if controller.active_one_shot() == Some(OneShot::Draw) {
                    saw_draw = true;
                }
                if controller.active_one_shot().is_none() && !combat.snapshot().switching {
                    break;
                }
            }
        }
        assert!(saw_pistol, "switched to pistol viewmodel");
        assert!(saw_holster, "crowbar holster one-shot played");
        assert!(saw_draw, "pistol draw one-shot played");
        let snap = combat.snapshot();
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert!(!snap.switching);
        assert_eq!(controller.active_one_shot(), None);
        assert_eq!(
            controller.active_sequence_label(),
            Some("idle01"),
            "pistol returns to idle after draw"
        );
        let mats = controller.active_skinning_matrices().expect("pistol pose");
        assert!(!mats.is_empty());
        assert!(
            mats.iter()
                .all(|m| m.to_cols_array().iter().all(|v| v.is_finite()))
        );
        // Viewmodel frame closure yields one viewmodel draw with the
        // 54-degree projection override (camera-local matrices).
        let cam = dummy_camera();
        let seen = controller.with_skinned(&cam, |frame| {
            assert_eq!(frame.models.len(), 1);
            assert_eq!(frame.draws.len(), 1);
            let draw = &frame.draws[0];
            assert_eq!(draw.pass, SkinnedPass::Viewmodel);
            assert!(draw.clip_from_model.is_some());
            assert!(!draw.fog);
            assert_eq!(draw.bone_matrices.len(), mats.len());
            frame.models[0].meshes.len()
        });
        assert_eq!(seen, Some(2), "pistol viewmodel has two meshes");

        // Combined frame carries world NPC draws first and the viewmodel
        // draw appended at the next model slot.
        let world_model = SkinnedModelData {
            name: "synthetic-world".to_string(),
            ..Default::default()
        };
        let world_bones = [glam::Mat4::IDENTITY];
        let world_draws = [SkinnedDraw {
            model: 0,
            skin: 0,
            bodygroups: &[],
            bone_matrices: &world_bones,
            model_matrix: glam::Mat4::IDENTITY,
            clip_from_model: None,
            pass: SkinnedPass::World,
            tint: [1.0, 1.0, 1.0],
            sun_scale: 0.0,
            fog: true,
        }];
        let world_frame = SkinnedFrame {
            models: std::slice::from_ref(&world_model),
            draws: &world_draws,
        };
        controller.with_combined_world_skinned(&cam, &world_frame, |frame| {
            assert_eq!(frame.models.len(), 2);
            assert_eq!(frame.draws.len(), 2);
            assert_eq!(frame.draws[0].pass, SkinnedPass::World);
            assert_eq!(frame.draws[0].model, 0);
            assert_eq!(frame.draws[1].pass, SkinnedPass::Viewmodel);
            assert_eq!(frame.draws[1].model, 1);
            assert_eq!(frame.models[0].name, "synthetic-world");
            assert_eq!(frame.models[1].meshes.len(), 2);
        });

        // Fire: shots_fired increments -> primary attack one-shot.
        combat.select_slot(1); // back to crowbar first? keep pistol
        // Wait for any switch back to finish if select_slot(1) changed weapon.
        for _ in 0..120 {
            step(&mut combat, &mut controller, dt);
            if !combat.snapshot().switching {
                break;
            }
        }
        // Select pistol again if needed.
        if combat.snapshot().weapon != Some(WeaponId::Pistol) {
            combat.select_slot(2);
            for _ in 0..180 {
                step(&mut combat, &mut controller, dt);
                if combat.snapshot().weapon == Some(WeaponId::Pistol)
                    && !combat.snapshot().switching
                {
                    break;
                }
            }
        }
        let before_shots = combat.snapshot().shots_fired;
        let input_fire = FrameInput {
            origin: glam::Vec3::ZERO,
            forward: glam::Vec3::X,
            fire_primary: true,
            fire_secondary: false,
        };
        combat.step(dt, &input_fire, &NoWorld, &mut NoTargets);
        let _ = combat.take_events();
        let snap = combat.snapshot();
        assert!(snap.shots_fired > before_shots, "pistol fired");
        controller.update(dt, &snap);
        assert_eq!(controller.active_one_shot(), Some(OneShot::Fire));
        assert_eq!(
            controller.active_sequence_label(),
            Some("fire"),
            "pistol fire sequence"
        );
        // Let the fire animation finish -> back to idle.
        for _ in 0..120 {
            controller.update(dt, &snap);
            if controller.active_one_shot().is_none() {
                break;
            }
        }
        assert_eq!(controller.active_one_shot(), None);
        assert_eq!(controller.active_sequence_label(), Some("idle01"));

        // Reload: trigger via combat and advance until it starts.
        combat.trigger_reload();
        let snap = combat.snapshot();
        assert!(snap.reloading);
        controller.update(dt, &snap);
        assert_eq!(controller.active_one_shot(), Some(OneShot::Reload));
        assert_eq!(controller.active_sequence_label(), Some("reload"));
        // Advance combat past the reload + controller until idle resumes.
        for _ in 0..300 {
            step(&mut combat, &mut controller, dt);
            if !combat.snapshot().reloading && controller.active_one_shot().is_none() {
                break;
            }
        }
        assert!(!combat.snapshot().reloading);
        assert_eq!(controller.active_one_shot(), None);
        assert_eq!(controller.active_sequence_label(), Some("idle01"));
    }

    /// HL2_DIR-gated: all four weapon viewmodels load and build GPU data.
    #[test]
    fn hl2_all_weapon_viewmodels_build_skinned_data() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = match AssetDb::open(PathBuf::from(hl2_dir)) {
            Ok(db) => db,
            Err(error) => panic!("open HL2 content: {error}"),
        };
        for id in WeaponId::ALL {
            let path = default_viewmodel_path(id);
            let model = load_studio_model(&db, path).unwrap_or_else(|e| panic!("load {path}: {e}"));
            let gpu = build_skinned_model(&model, Some(&db));
            assert!(!gpu.meshes.is_empty(), "{path}: no meshes");
            assert!(!gpu.materials.is_empty(), "{path}: no materials");
            assert!(
                gpu.meshes
                    .iter()
                    .all(|m| !m.vertices.is_empty() && !m.indices.is_empty()),
                "{path}: empty mesh"
            );
            assert!(
                gpu.meshes
                    .iter()
                    .all(|m| m.indices.iter().all(|&i| (i as usize) < m.vertices.len())),
                "{path}: index out of range"
            );
            assert!(
                gpu.materials.iter().all(|m| !m.texture.rgba8.is_empty()),
                "{path}: material texture empty"
            );
            assert!(
                model.stats.bad_tracks == 0,
                "{path}: bad tracks {}",
                model.stats.bad_tracks
            );
            assert!(
                gpu.materials
                    .iter()
                    .any(|m| m.texture.width > 1 && m.texture.height > 1),
                "{path}: no real base texture resolved (materials {:?})",
                gpu.materials
                    .iter()
                    .map(|m| format!("{}:{}x{}", m.name, m.texture.width, m.texture.height))
                    .collect::<Vec<_>>()
            );
            println!(
                "{path}: {} bones, {} seqs, {} meshes, materials {:?}",
                model.bones().len(),
                model.sequences().len(),
                gpu.meshes.len(),
                gpu.materials
                    .iter()
                    .map(|m| format!("{}:{}x{}", m.name, m.texture.width, m.texture.height))
                    .collect::<Vec<_>>()
            );
        }
    }

    /// HL2_DIR-gated (and GPU-gated): the real headless screenshot path
    /// renders the weapon viewmodel by default and omits it with
    /// `--no-viewmodel`; differing pixels must be concentrated in the
    /// lower part of the frame where the viewmodel sits.
    #[test]
    fn hl2_screenshot_viewmodel_ab_changes_lower_frame() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        match engine_render::Renderer::new_headless() {
            Ok(renderer) => drop(renderer),
            Err(engine_render::RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(error) => panic!("headless renderer probe failed: {error}"),
        }
        let content = PathBuf::from(hl2_dir);
        let map_path = crate::resolve_map(Some(&content), "d1_trainstation_01")
            .expect("resolve d1_trainstation_01");
        let weapon_catalog = crate::combat::load_weapon_catalog(Some(&content));
        // Load with --skip-intro semantics so this viewmodel A/B probe
        // isolates the first-person weapon pass instead of the opening
        // G-Man point_viewcontrol cinematic (where viewmodels are hidden).
        let mut loaded = crate::load_map_with_entities(
            &map_path,
            Some(&content),
            true,
            false,
            false,
            true,
            true,
            false,
            false,
            false,
            true,
        )
        .expect("load trainstation for screenshot A/B");
        let width = 320u32;
        let height = 180u32;
        let tmp = std::env::temp_dir();
        let pid = std::process::id();
        let on_path = tmp.join(format!("source_rs_vm_on_{pid}.ppm"));
        let off_path = tmp.join(format!("source_rs_vm_off_{pid}.ppm"));
        let make_args = |out: &Path, no_viewmodel: bool| {
            let mut argv: Vec<String> = vec![
                "source-rs".to_string(),
                "--map".to_string(),
                "d1_trainstation_01".to_string(),
                "--screenshot".to_string(),
                out.to_string_lossy().into_owned(),
                "--width".to_string(),
                width.to_string(),
                "--height".to_string(),
                height.to_string(),
                "--no-textures".to_string(),
                "--skip-intro".to_string(),
            ];
            if no_viewmodel {
                argv.push("--no-viewmodel".to_string());
            }
            <crate::Args as clap::Parser>::parse_from(argv)
        };
        let args_on = make_args(&on_path, false);
        let args_off = make_args(&off_path, true);
        crate::run_screenshot(
            &args_on,
            &mut loaded,
            0,
            &weapon_catalog,
            Some(content.as_path()),
        )
        .expect("viewmodel screenshot");
        crate::run_screenshot(
            &args_off,
            &mut loaded,
            0,
            &weapon_catalog,
            Some(content.as_path()),
        )
        .expect("no-viewmodel screenshot");
        let read_rgb = |path: &Path| -> Vec<u8> {
            let bytes = std::fs::read(path).expect("read ppm screenshot");
            let mut newlines = 0usize;
            let mut data_start = 0usize;
            for (i, b) in bytes.iter().enumerate() {
                if *b == b'\n' {
                    newlines += 1;
                    if newlines == 3 {
                        data_start = i + 1;
                        break;
                    }
                }
            }
            assert!(data_start > 0, "PPM header newline count");
            bytes[data_start..].to_vec()
        };
        let on = read_rgb(&on_path);
        let off = read_rgb(&off_path);
        let _ = std::fs::remove_file(&on_path);
        let _ = std::fs::remove_file(&off_path);
        assert_eq!(on.len(), (width * height * 3) as usize);
        assert_eq!(off.len(), on.len());
        let mut diff = 0usize;
        let mut max_delta = 0u8;
        let mut min_x = width;
        let mut min_y = height;
        let mut max_x = 0u32;
        let mut max_y = 0u32;
        for i in 0..(width * height) as usize {
            let pa = &on[i * 3..i * 3 + 3];
            let pb = &off[i * 3..i * 3 + 3];
            let delta = pa
                .iter()
                .zip(pb)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            if delta > 8 {
                diff += 1;
                max_delta = max_delta.max(delta);
                let x = (i as u32) % width;
                let y = (i as u32) / width;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
        println!(
            "viewmodel A/B: {diff} differing pixels ({:.2}%), max delta {max_delta}, bbox x[{min_x},{max_x}] y[{min_y},{max_y}]",
            100.0 * diff as f64 / (width * height) as f64
        );
        assert!(
            diff > 200,
            "viewmodel screenshot should visibly differ from --no-viewmodel ({diff} pixels)"
        );
        assert!(
            max_delta > 30,
            "viewmodel pixels should differ strongly, max delta {max_delta}"
        );
        assert!(
            max_y > height / 2,
            "viewmodel should occupy the lower part of the frame: bbox y [{min_y},{max_y}]"
        );
    }

    /// HL2_DIR-gated (and GPU-gated): a real HL2 NPC model (zombie) loaded
    /// through the public helpers renders through the world skinned pass
    /// and its idle/walk animations produce different GPU frames.
    #[test]
    fn hl2_npc_model_renders_animated_through_skinned_pass() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let mut renderer = match engine_render::Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(engine_render::RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(error) => panic!("headless renderer probe failed: {error}"),
        };
        let content = PathBuf::from(hl2_dir);
        let db = AssetDb::open(&content).expect("open HL2 content");
        let model = Arc::new(
            load_studio_model(&db, "models/zombie/classic.mdl").expect("load zombie model"),
        );
        assert_eq!(model.stats.bad_tracks, 0);
        let gpu = build_skinned_model(&model, Some(&db));
        assert_eq!(gpu.name, model.name);
        let mut anim = AnimInstance::new(Arc::clone(&model));
        assert!(anim.play_activity("ACT_IDLE"));
        anim.advance(0.1);

        let width = 128u32;
        let height = 128u32;
        let camera = Camera {
            eye: glam::Vec3::new(130.0, 0.0, 42.0),
            forward: glam::Vec3::NEG_X,
            up: glam::Vec3::Z,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 1.0,
            zfar: 1000.0,
        };
        let scene = engine_core::scene::RenderScene::default();
        let particles = engine_render::particles::ParticleFrame::default();
        let render = |renderer: &mut engine_render::Renderer,
                      anim: &AnimInstance,
                      gpu: &SkinnedModelData|
         -> Vec<u8> {
            let models = std::slice::from_ref(gpu);
            let draws = [SkinnedDraw {
                model: 0,
                skin: 0,
                bodygroups: &[],
                bone_matrices: anim.skinning_matrices(),
                model_matrix: glam::Mat4::IDENTITY,
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint: [0.85, 0.85, 0.85],
                sun_scale: 0.25,
                fog: false,
            }];
            let frame = SkinnedFrame {
                models,
                draws: &draws,
            };
            renderer
                .render_rgba_with_scene(&scene, &camera, width, height, &particles, &frame, None)
                .expect("npc skinned render")
        };
        let baseline = renderer
            .render_rgba_with_scene(
                &scene,
                &camera,
                width,
                height,
                &particles,
                &engine_render::skinned::SkinnedFrame::default(),
                None,
            )
            .expect("baseline render");
        let idle_img = render(&mut renderer, &anim, &gpu);
        assert_eq!(renderer.skinned_stats().draws_world, 1);
        let differ = |a: &[u8], b: &[u8]| -> usize {
            a.chunks_exact(4)
                .zip(b.chunks_exact(4))
                .filter(|(pa, pb)| {
                    pa[0]
                        .abs_diff(pb[0])
                        .max(pa[1].abs_diff(pb[1]))
                        .max(pa[2].abs_diff(pb[2]))
                        > 8
                })
                .count()
        };
        let covered = differ(&baseline, &idle_img);
        assert!(
            covered > 300,
            "zombie model should cover a meaningful part of the frame ({covered} pixels)"
        );
        assert!(anim.play_activity("ACT_WALK"));
        anim.advance(0.2);
        let walk_img = render(&mut renderer, &anim, &gpu);
        let moved = differ(&idle_img, &walk_img);
        assert!(
            moved > 50,
            "idle vs walk GPU frames should differ ({moved} pixels)"
        );
        println!(
            "npc GPU render: {covered} model pixels over clear, idle-vs-walk {moved} differing pixels"
        );
    }
}
