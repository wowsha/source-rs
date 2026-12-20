//! App-side vehicle bridge for `prop_vehicle_jeep` / `prop_vehicle_airboat`:
//! - spawns vehicles from the map's parsed entity system and loads their
//!   shipped MDLs into the shared gameplay dynamic-model palette (placeholder
//!   hull boxes when content is unavailable);
//! - builds the `WaterField` from the map's water chunks for airboat buoyancy;
//! - proximity prompt + `E` enter/exit, moving the player controller with the
//!   vehicle and restoring it to a collision-free exit position (or the
//!   pre-entry pose) on exit;
//! - chase camera with mouse orbit, driving input, HUD/console/F4 status and
//!   vehicle sound events through the existing `AudioSystem` API.

use std::collections::{HashMap, HashSet};

use engine_assets::AssetDb;
use engine_core::scene::{Camera, RenderScene, SurfaceKind};
use engine_entities::EntitySystem;
use engine_player::PlayerController;
use engine_render::{DynamicModel, DynamicModelInstance, DynamicModelMesh};
use engine_vehicle::{
    Vehicle, VehicleEvent, VehicleExit, VehicleInput, VehicleKind, VehicleSystem, WaterField,
};
use engine_world::CollisionWorld;
use glam::Vec3;
use winit::keyboard::KeyCode;

use crate::App;

/// Driver id used for the local player seat.
pub const PLAYER_DRIVER_ID: u32 = 1;
/// Default third-person chase distance behind the vehicle.
const CHASE_DISTANCE: f32 = 430.0;
/// Default camera pitch-down angle (degrees) for the chase camera.
const DEFAULT_ORBIT_PITCH_DEG: f32 = 12.0;
/// Clamp for the chase camera pitch orbit (Source positive = look down).
const MIN_ORBIT_PITCH_DEG: f32 = -15.0;
const MAX_ORBIT_PITCH_DEG: f32 = 55.0;

/// App vehicle runtime: simulation + render model indices + driving state.
#[derive(Debug, Clone)]
pub struct VehicleRuntime {
    sim: VehicleSystem,
    /// Model indices into the vehicle model list returned from [`Self::new`].
    model_indices: Vec<Option<u32>>,
    /// Base index of the vehicle models inside the shared gameplay palette.
    model_base: u32,
    /// Currently driven vehicle index (player seat).
    active: Option<usize>,
    orbit_yaw_deg: f32,
    orbit_pitch_deg: f32,
    /// Player pose saved on entry as a safe exit fallback.
    prior_player: Option<(Vec3, f32, f32)>,
    notices: Vec<String>,
    /// Counters for logs/tests.
    real_models: usize,
    placeholder_models: usize,
    water_chunks: usize,
}

impl Default for VehicleRuntime {
    fn default() -> Self {
        Self::empty()
    }
}

impl VehicleRuntime {
    pub fn empty() -> Self {
        Self {
            sim: VehicleSystem::new(),
            model_indices: Vec::new(),
            model_base: 0,
            active: None,
            orbit_yaw_deg: 0.0,
            orbit_pitch_deg: DEFAULT_ORBIT_PITCH_DEG,
            prior_player: None,
            notices: Vec::new(),
            real_models: 0,
            placeholder_models: 0,
            water_chunks: 0,
        }
    }

    /// Spawn vehicles from `entities`, build the water field from `scene`
    /// water chunks, and build dynamic models (real MDL when `db` provides
    /// them, placeholder hull boxes otherwise). Returns the runtime and the
    /// models to append to the shared gameplay palette; call
    /// [`Self::set_model_base`] with the returned palette index.
    pub fn new(
        entities: &EntitySystem,
        db: Option<&AssetDb>,
        scene: &RenderScene,
    ) -> (Self, Vec<DynamicModel>) {
        let mut water = WaterField::new();
        let mut water_chunks = 0usize;
        for chunk in &scene.chunks {
            if chunk.surface != SurfaceKind::Water {
                continue;
            }
            let added = water.add_water_mesh(&chunk.positions, &chunk.indices);
            if added > 0 {
                water_chunks += 1;
            }
        }
        let sim = VehicleSystem::from_entities_with_water(entities, water);

        let mut models = Vec::new();
        let mut model_cache: HashMap<String, u32> = HashMap::new();
        let mut model_indices = Vec::with_capacity(sim.vehicles.len());
        let mut real_models = 0usize;
        let mut placeholder_models = 0usize;
        for vehicle in &sim.vehicles {
            let key = vehicle.model.trim().replace('\\', "/").to_ascii_lowercase();
            let local = if let Some(&index) = model_cache.get(&key) {
                index
            } else {
                let real = db.and_then(|db| crate::gameplay::build_real_model(db, &vehicle.model));
                let model = match real {
                    Some(model) => {
                        real_models += 1;
                        model
                    }
                    None => {
                        placeholder_models += 1;
                        placeholder_vehicle_model(vehicle)
                    }
                };
                let index = models.len() as u32;
                models.push(model);
                model_cache.insert(key, index);
                index
            };
            model_indices.push(Some(local));
        }
        let jeeps = sim
            .vehicles
            .iter()
            .filter(|v| v.kind == VehicleKind::Jeep)
            .count();
        let airboats = sim.vehicles.len() - jeeps;
        if !sim.vehicles.is_empty() {
            eprintln!(
                "[gameplay] vehicles: {} (jeep={}, airboat={}), models={} (real={}, placeholder={}), water_chunks={}, water_tris={}",
                sim.vehicles.len(),
                jeeps,
                airboats,
                models.len(),
                real_models,
                placeholder_models,
                water_chunks,
                sim.water.triangle_count(),
            );
        }
        let runtime = Self {
            sim,
            model_indices,
            model_base: 0,
            active: None,
            orbit_yaw_deg: 0.0,
            orbit_pitch_deg: DEFAULT_ORBIT_PITCH_DEG,
            prior_player: None,
            notices: Vec::new(),
            real_models,
            placeholder_models,
            water_chunks,
        };
        (runtime, models)
    }

    pub fn set_model_base(&mut self, base: u32) {
        self.model_base = base;
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.sim.vehicles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sim.is_empty()
    }

    #[cfg(test)]
    pub fn vehicles(&self) -> &[Vehicle] {
        &self.sim.vehicles
    }

    pub fn sim(&self) -> &VehicleSystem {
        &self.sim
    }

    #[cfg(test)]
    pub fn active_index(&self) -> Option<usize> {
        self.active
    }

    pub fn is_driving(&self) -> bool {
        self.active.is_some()
    }

    pub fn active_vehicle(&self) -> Option<&Vehicle> {
        self.active.and_then(|index| self.sim.vehicle(index))
    }

    #[cfg(test)]
    pub fn real_model_count(&self) -> usize {
        self.real_models
    }

    #[cfg(test)]
    pub fn placeholder_model_count(&self) -> usize {
        self.placeholder_models
    }

    #[cfg(test)]
    pub fn water_chunk_count(&self) -> usize {
        self.water_chunks
    }

    pub fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    /// Append dynamic render instances for every vehicle using the shared
    /// gameplay palette indices.
    pub fn append_instances(&self, out: &mut Vec<DynamicModelInstance>) {
        for (index, vehicle) in self.sim.vehicles.iter().enumerate() {
            let Some(Some(local)) = self.model_indices.get(index) else {
                continue;
            };
            let tint = if vehicle.destroyed {
                [0.32, 0.28, 0.26]
            } else {
                [1.0, 1.0, 1.0]
            };
            out.push(DynamicModelInstance {
                model: self.model_base.saturating_add(*local),
                transform: vehicle.render_transform(),
                tint,
            });
        }
    }

    /// World point used to measure proximity to vehicles from the player.
    pub fn player_point(player: &PlayerController) -> Vec3 {
        player.state.position + Vec3::Z * 36.0
    }

    /// True when `E` should be intercepted (driving or near a vehicle) so the
    /// existing hold-Use interactables do not fire at the same time.
    pub fn blocks_use(&self, point: Vec3) -> bool {
        self.active.is_some() || self.sim.nearest_in_range(point).is_some()
    }

    /// Persistent HUD prompt text when near a vehicle or driving one.
    pub fn proximity_prompt(&self, point: Vec3) -> Option<String> {
        if let Some(index) = self.active {
            let vehicle = self.sim.vehicle(index)?;
            return Some(format!("Press E to exit {}", vehicle_label(vehicle)));
        }
        let index = self.sim.nearest_in_range(point)?;
        let vehicle = self.sim.vehicle(index)?;
        Some(format!("Press E to drive {}", vehicle_label(vehicle)))
    }

    /// Enter the nearest vehicle within range; returns true on success.
    pub fn enter_nearest(
        &mut self,
        point: Vec3,
        player: &mut PlayerController,
        collision: &CollisionWorld,
    ) -> bool {
        if self.active.is_some() {
            return false;
        }
        let Some(index) = self.sim.nearest_in_range(point) else {
            return false;
        };
        if self.sim.enter(index, PLAYER_DRIVER_ID).is_err() {
            return false;
        }
        let prior = (player.state.position, player.yaw, player.pitch);
        self.prior_player = Some(prior);
        self.active = Some(index);
        self.orbit_yaw_deg = 0.0;
        self.orbit_pitch_deg = DEFAULT_ORBIT_PITCH_DEG;
        if let Some(v) = self.sim.vehicle(index) {
            let label = vehicle_label(v);
            self.notices.push(format!("entered {label}"));
        }
        self.sync_player(player);
        let _ = collision;
        true
    }

    /// Exit the active vehicle, restoring the player to a collision-free
    /// position beside it (or the pre-entry pose if none is clear).
    pub fn exit_active(
        &mut self,
        player: &mut PlayerController,
        collision: &CollisionWorld,
    ) -> bool {
        let Some(index) = self.active.take() else {
            return false;
        };
        let exit: Option<VehicleExit> = self.sim.exit(index);
        let prior = self.prior_player.take();
        let (yaw, orbit_pitch) = match self.sim.vehicle(index) {
            Some(v) => (v.yaw_deg + self.orbit_yaw_deg, self.orbit_pitch_deg),
            None => (player.yaw, player.pitch),
        };
        let label = self
            .sim
            .vehicle(index)
            .map(vehicle_label)
            .unwrap_or_else(|| "vehicle".to_string());
        let hull = crate::FEET_HULL_STANDING;
        let mut clear_exit: Option<Vec3> = None;
        if let Some(exit) = exit {
            'candidates: for candidate in exit.candidates {
                for lift in [0.0f32, 18.0, 36.0, 72.0] {
                    let p = candidate + Vec3::Z * lift;
                    let trace = collision.trace_hull(hull, p, p);
                    if !trace.startsolid && !trace.allsolid && trace.fraction >= 1.0 {
                        clear_exit = Some(p);
                        break 'candidates;
                    }
                }
            }
        }
        // A clear spot beside the vehicle wins; if boxed in, restore the
        // exact pre-entry position and view angles.
        let (exit_pos, exit_yaw, exit_pitch) = match clear_exit {
            Some(pos) => (Some(pos), yaw, orbit_pitch.clamp(-30.0, 30.0)),
            None => match prior {
                Some((pos, prior_yaw, prior_pitch)) => (Some(pos), prior_yaw, prior_pitch),
                None => (None, yaw, orbit_pitch.clamp(-30.0, 30.0)),
            },
        };
        if let Some(pos) = exit_pos
            && pos.is_finite()
        {
            player.state.position = pos;
        }
        player.state.velocity = Vec3::ZERO;
        player.state.on_ground = false;
        player.state.ducked = false;
        if exit_yaw.is_finite() {
            player.yaw = wrap_degrees(exit_yaw);
        }
        if exit_pitch.is_finite() {
            player.pitch = exit_pitch;
        }
        self.orbit_yaw_deg = 0.0;
        self.orbit_pitch_deg = DEFAULT_ORBIT_PITCH_DEG;
        self.notices.push(format!("left {label}"));
        true
    }

    fn sync_player(&self, player: &mut PlayerController) {
        let Some(index) = self.active else {
            return;
        };
        let Some(v) = self.sim.vehicle(index) else {
            return;
        };
        player.state.position = v.position;
        player.state.velocity = v.velocity;
        player.state.on_ground = v.on_ground || v.in_water;
        player.state.ducked = false;
        player.yaw = wrap_degrees(v.yaw_deg + self.orbit_yaw_deg);
        player.pitch = self.orbit_pitch_deg.clamp(-30.0, 30.0);
    }

    /// Advance every vehicle one fixed step (the active vehicle uses
    /// `active_input`), sync the player with the driven vehicle and handle a
    /// destroyed active vehicle by ejecting the player.
    pub fn step_fixed(
        &mut self,
        dt: f32,
        active_input: VehicleInput,
        collision: &CollisionWorld,
        player: &mut PlayerController,
    ) -> Vec<VehicleEvent> {
        if self.sim.vehicles.is_empty() {
            return Vec::new();
        }
        let mut inputs = vec![VehicleInput::default(); self.sim.vehicles.len()];
        if let Some(index) = self.active
            && let Some(slot) = inputs.get_mut(index)
        {
            *slot = active_input;
        }
        let events = self.sim.step_all(&inputs, dt, collision);
        let active_destroyed = events.iter().any(|event| {
            matches!(event, VehicleEvent::Destroyed { vehicle } if Some(*vehicle) == self.active)
        });
        if active_destroyed {
            self.exit_active(player, collision);
            self.notices.push("vehicle destroyed".to_string());
        } else {
            self.sync_player(player);
        }
        events
    }

    /// Mouse-look orbit while driving (degrees from Source mouse counts).
    pub fn look(&mut self, dx: f64, dy: f64) {
        if self.active.is_none() {
            return;
        }
        let delta_yaw = -(dx as f32) * crate::MOUSE_DEG_PER_COUNT;
        let delta_pitch = (dy as f32) * crate::MOUSE_DEG_PER_COUNT;
        if delta_yaw.is_finite() {
            self.orbit_yaw_deg = wrap_degrees(self.orbit_yaw_deg + delta_yaw);
        }
        if delta_pitch.is_finite() {
            self.orbit_pitch_deg = (self.orbit_pitch_deg + delta_pitch)
                .clamp(MIN_ORBIT_PITCH_DEG, MAX_ORBIT_PITCH_DEG);
        }
    }

    /// Third-person chase camera while driving.
    pub fn camera(&self, fov_y_deg: f32, aspect: f32) -> Option<Camera> {
        let index = self.active?;
        let vehicle = self.sim.vehicle(index)?;
        let yaw = vehicle.yaw_deg + self.orbit_yaw_deg;
        let forward = engine_vehicle::look_forward(yaw, self.orbit_pitch_deg);
        let target = vehicle.position + Vec3::Z * 68.0;
        let eye = target - forward * CHASE_DISTANCE + Vec3::Z * 24.0;
        Some(Camera {
            eye,
            forward,
            up: Vec3::Z,
            fov_y_deg,
            aspect: aspect.max(0.0001),
            znear: 1.0,
            zfar: 30000.0,
        })
    }

    /// Compact status line for F2 / logs.
    pub fn status_line(&self) -> String {
        let active = self
            .active
            .and_then(|index| self.sim.vehicle(index).map(|v| (index, v)))
            .map(|(index, v)| {
                format!(
                    "{}#{} speed={:.0} health={:.0} boost={:.2} water={}",
                    v.kind.label(),
                    index,
                    v.forward_speed(),
                    v.health,
                    v.boost,
                    v.in_water
                )
            })
            .unwrap_or_else(|| "none".to_string());
        format!(
            "[vehicle] models(real={}, placeholder={}) water_chunks={} driving={} {}",
            self.real_models,
            self.placeholder_models,
            self.water_chunks,
            active,
            self.sim.summary_line()
        )
    }

    /// Multi-line dump lines for F4.
    pub fn dump_lines(&self) -> Vec<String> {
        let mut lines = self.sim.dump_lines();
        lines.push(format!(
            "[vehicle] app: model_base={} models={} real={} placeholder={} water_chunks={} driving={:?}",
            self.model_base,
            self.model_indices.len(),
            self.real_models,
            self.placeholder_models,
            self.water_chunks,
            self.active
        ));
        lines
    }
}

fn vehicle_label(vehicle: &Vehicle) -> String {
    if vehicle.targetname.is_empty() {
        match vehicle.kind {
            VehicleKind::Jeep => "jeep".to_string(),
            VehicleKind::Airboat => "airboat".to_string(),
        }
    } else {
        format!("{} ({})", vehicle.kind.label(), vehicle.targetname)
    }
}

fn placeholder_vehicle_model(vehicle: &Vehicle) -> DynamicModel {
    let hull = vehicle.config.hull;
    let mins = hull.mins.min(hull.maxs);
    let maxs = hull.mins.max(hull.maxs);
    let (positions, normals, uv, indices) = crate::gameplay::box_mesh(mins, maxs);
    let color = match vehicle.kind {
        VehicleKind::Jeep => [0.34, 0.42, 0.27],
        VehicleKind::Airboat => [0.58, 0.36, 0.20],
    };
    let path = vehicle.model.trim().replace('\\', "/");
    DynamicModel {
        key: format!("placeholder:{path}"),
        revision: 1,
        meshes: vec![DynamicModelMesh {
            material: format!("placeholder/{path}"),
            positions,
            normals,
            uv,
            indices,
            texture: None,
            color,
        }],
    }
}

fn wrap_degrees(mut deg: f32) -> f32 {
    deg = deg.rem_euclid(360.0);
    if deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

/// Held-key set -> one vehicle driving input sample.
pub fn vehicle_input(held: &HashSet<KeyCode>) -> VehicleInput {
    let mut input = VehicleInput::default();
    if held.contains(&KeyCode::KeyW) {
        input.throttle += 1.0;
    }
    if held.contains(&KeyCode::KeyS) {
        input.throttle -= 1.0;
    }
    if held.contains(&KeyCode::KeyA) {
        input.steer += 1.0;
    }
    if held.contains(&KeyCode::KeyD) {
        input.steer -= 1.0;
    }
    let brake = held.contains(&KeyCode::Space);
    input.brake = brake;
    input.handbrake = brake;
    input.boost = held.contains(&KeyCode::ShiftLeft) || held.contains(&KeyCode::ShiftRight);
    input
}

/// `E` key entry/exit. Returns true when the key was consumed by a vehicle
/// (driving, entering, or exiting) so other `E` handlers do not fire.
impl App {
    pub fn vehicle_toggle_enter(&mut self) -> bool {
        if self.story_locked() {
            return false;
        }
        if self.vehicles.is_driving() {
            if self.vehicles.exit_active(&mut self.player, &self.collision) {
                self.combat.clear_inputs();
                self.stepper.reset();
                self.held.clear();
                self.drain_vehicle_notices();
                return true;
            }
            return false;
        }
        if self.mode != crate::CameraMode::Walk {
            return false;
        }
        let point = VehicleRuntime::player_point(&self.player);
        if self
            .vehicles
            .enter_nearest(point, &mut self.player, &self.collision)
        {
            self.leave_gravity_gun();
            self.combat.clear_inputs();
            self.stepper.reset();
            self.held.clear();
            self.drain_vehicle_notices();
            return true;
        }
        false
    }

    /// Exit the driven vehicle if any (e.g. before toggling to fly mode).
    pub fn vehicle_exit_if_driving(&mut self) {
        if self.vehicles.is_driving() {
            if self.vehicles.exit_active(&mut self.player, &self.collision) {
                self.combat.clear_inputs();
                self.stepper.reset();
                self.held.clear();
            }
            self.drain_vehicle_notices();
        }
    }

    /// Fixed-step vehicle update called from the walk simulation loop.
    pub fn vehicle_step_fixed(&mut self, dt: f32) {
        if self.vehicles.is_empty() {
            return;
        }
        let active_input = if self.vehicles.is_driving() && !self.story_locked() {
            vehicle_input(&self.held)
        } else {
            VehicleInput::default()
        };
        let events = self
            .vehicles
            .step_fixed(dt, active_input, &self.collision, &mut self.player);
        self.handle_vehicle_events(&events);
        self.drain_vehicle_notices();
    }

    fn drain_vehicle_notices(&mut self) {
        for notice in self.vehicles.take_notices() {
            eprintln!("[vehicle] {notice}");
            self.ui.hud.notify(notice.clone());
            self.ui.log_info(notice);
        }
    }

    fn handle_vehicle_events(&mut self, events: &[VehicleEvent]) {
        for event in events {
            match event {
                VehicleEvent::Entered { vehicle, .. } => {
                    let Some(v) = self.vehicles.sim().vehicle(*vehicle) else {
                        continue;
                    };
                    let sound = match v.kind {
                        VehicleKind::Jeep => "ATV_engine_start",
                        VehicleKind::Airboat => "Airboat_engine_start",
                    };
                    self.play_vehicle_sound(sound, v.position, 1.0, "vehicle.enter");
                }
                VehicleEvent::Exited {
                    vehicle, position, ..
                } => {
                    let kind = self
                        .vehicles
                        .sim()
                        .vehicle(*vehicle)
                        .map(|v| v.kind)
                        .unwrap_or(VehicleKind::Jeep);
                    let sound = match kind {
                        VehicleKind::Jeep => "ATV_engine_stop",
                        VehicleKind::Airboat => "Airboat_engine_stop",
                    };
                    self.play_vehicle_sound(sound, *position, 1.0, "vehicle.exit");
                }
                VehicleEvent::BoostStarted { vehicle } => {
                    let Some(v) = self.vehicles.sim().vehicle(*vehicle) else {
                        continue;
                    };
                    self.play_vehicle_sound("ATV_turbo_on", v.position, 1.0, "vehicle.boost");
                }
                VehicleEvent::BoostStopped { vehicle } => {
                    let Some(v) = self.vehicles.sim().vehicle(*vehicle) else {
                        continue;
                    };
                    self.play_vehicle_sound("ATV_turbo_off", v.position, 0.8, "vehicle.boost");
                }
                VehicleEvent::Impact {
                    vehicle,
                    speed,
                    position,
                    ..
                } => {
                    let Some(v) = self.vehicles.sim().vehicle(*vehicle) else {
                        continue;
                    };
                    let (sound, volume) = match v.kind {
                        VehicleKind::Jeep => (
                            if *speed > 250.0 {
                                "ATV_impact_heavy"
                            } else {
                                "ATV_impact_medium"
                            },
                            1.0,
                        ),
                        VehicleKind::Airboat => (
                            if v.in_water {
                                "Airboat_impact_splash"
                            } else if *speed > 250.0 {
                                "Airboat_impact_hard"
                            } else {
                                "Airboat_impact_soft"
                            },
                            1.0,
                        ),
                    };
                    self.play_vehicle_sound(sound, *position, volume, "vehicle.impact");
                }
                VehicleEvent::EnteredWater { vehicle } => {
                    if let Some(v) = self.vehicles.sim().vehicle(*vehicle) {
                        self.play_vehicle_sound(
                            "Airboat_impact_splash",
                            v.position,
                            0.9,
                            "vehicle.water",
                        );
                    }
                }
                VehicleEvent::LeftWater { vehicle } => {
                    if let Some(v) = self.vehicles.sim().vehicle(*vehicle) {
                        self.play_vehicle_sound(
                            "Airboat_water_stopped",
                            v.position,
                            0.8,
                            "vehicle.water",
                        );
                    }
                }
                VehicleEvent::Damaged { .. } => {}
                VehicleEvent::Destroyed { vehicle } => {
                    let kind = self
                        .vehicles
                        .sim()
                        .vehicle(*vehicle)
                        .map(|v| v.kind)
                        .unwrap_or(VehicleKind::Jeep);
                    if let Some(v) = self.vehicles.sim().vehicle(*vehicle) {
                        let sound = match kind {
                            VehicleKind::Jeep => "ATV_impact_heavy",
                            VehicleKind::Airboat => "Airboat_impact_hard",
                        };
                        self.play_vehicle_sound(sound, v.position, 1.0, "vehicle.destroyed");
                    }
                    let text = format!("{} destroyed!", kind.label());
                    eprintln!("[vehicle] {text}");
                    self.ui.hud.notify(text.clone());
                    self.ui.log_info(text);
                }
            }
        }
    }

    fn play_vehicle_sound(
        &mut self,
        name: &str,
        position: Vec3,
        volume: f32,
        reason: &'static str,
    ) {
        let event = crate::audio::SoundEvent::new(name)
            .at(position)
            .volume(volume)
            .reason(reason);
        self.audio.play_sound_event(&event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::RenderScene;
    use engine_world::collision::CollisionSource;
    use glam::Mat3;

    fn flat_world() -> CollisionWorld {
        let mut world = CollisionWorld::empty();
        world.add_collision_obb(
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(4000.0, 4000.0, 50.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(0),
        );
        world.finalize();
        world
    }

    fn synthetic_entities() -> EntitySystem {
        EntitySystem::from_entity_lump_text(
            r#"
            { "classname" "prop_vehicle_jeep" "targetname" "test_jeep" "model" "models/buggy.mdl"
              "origin" "0 0 0" "angles" "0 0 0" }
            { "classname" "prop_vehicle_airboat" "targetname" "test_boat" "model" "models/airboat.mdl"
              "origin" "600 0 0" "angles" "0 180 0" }
            "#,
        )
        .expect("entity lump")
    }

    #[test]
    fn synthetic_spawn_placeholder_models_prompt_enter_drive_exit() {
        let entities = synthetic_entities();
        let scene = RenderScene::default();
        let (mut runtime, models) = VehicleRuntime::new(&entities, None, &scene);
        assert_eq!(runtime.len(), 2);
        assert_eq!(runtime.real_model_count(), 0);
        assert_eq!(runtime.placeholder_model_count(), 2);
        assert_eq!(models.len(), 2);
        assert!(models.iter().all(|m| m.key.starts_with("placeholder:")));
        runtime.set_model_base(10);
        let mut instances = Vec::new();
        runtime.append_instances(&mut instances);
        assert_eq!(instances.len(), 2);
        assert_eq!(instances[0].model, 10);
        assert_eq!(instances[1].model, 11);

        let world = flat_world();
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        let point = VehicleRuntime::player_point(&player);
        assert!(runtime.blocks_use(point));
        let prompt = runtime.proximity_prompt(point).unwrap();
        assert!(prompt.contains("Press E to drive jeep"), "{prompt}");
        assert!(runtime.enter_nearest(point, &mut player, &world));
        assert!(runtime.is_driving());
        assert_eq!(runtime.active_index(), Some(0));
        assert!(runtime.proximity_prompt(point).unwrap().contains("exit"));
        let before = runtime.vehicles()[0].position;
        let mut moved = false;
        for _ in 0..240 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut player,
            );
        }
        let after = runtime.vehicles()[0].position;
        assert!(
            after.x > before.x + 100.0,
            "jeep drove: {before:?} -> {after:?}"
        );
        assert!(
            (player.state.position - after).length() < 0.01,
            "player follows vehicle"
        );
        moved |= player.state.velocity.length() > 10.0;
        assert!(moved, "player controller has vehicle velocity");
        // Exit restores a collision-free standing position.
        assert!(runtime.exit_active(&mut player, &world));
        assert!(!runtime.is_driving());
        assert!(
            (player.state.position - after).length() > 20.0,
            "player placed beside the vehicle, not inside it"
        );
        let trace = world.trace_hull(
            crate::FEET_HULL_STANDING,
            player.state.position,
            player.state.position,
        );
        assert!(!trace.startsolid, "exit position is clear");
        let notices = runtime.take_notices();
        assert!(notices.iter().any(|n| n.contains("entered")));
        assert!(notices.iter().any(|n| n.contains("left")));
        assert!(runtime.status_line().contains("jeep=1"));
        assert!(runtime.dump_lines().len() >= 4);
    }

    #[test]
    fn vehicle_input_maps_keys_and_is_sanitized() {
        let mut held = HashSet::new();
        held.insert(KeyCode::KeyW);
        held.insert(KeyCode::KeyA);
        held.insert(KeyCode::Space);
        held.insert(KeyCode::ShiftLeft);
        let input = vehicle_input(&held);
        assert_eq!(input.throttle, 1.0);
        assert_eq!(input.steer, 1.0);
        assert!(input.brake && input.handbrake && input.boost);
        held.clear();
        held.insert(KeyCode::KeyS);
        held.insert(KeyCode::KeyD);
        let input = vehicle_input(&held);
        assert_eq!(input.throttle, -1.0);
        assert_eq!(input.steer, -1.0);
        assert!(!input.brake && !input.boost);
    }

    #[test]
    fn exit_falls_back_to_pre_entry_pose_when_boxed_in() {
        let entities = synthetic_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        // Solid box around the vehicle sides so exit candidates are blocked.
        let mut world = flat_world();
        world.add_collision_obb(
            Vec3::new(0.0, 0.0, 100.0),
            Vec3::new(80.0, 100.0, 100.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(1),
        );
        world.finalize();
        let entry = Vec3::new(150.0, 0.0, 0.0);
        let mut player = PlayerController::new(entry);
        player.yaw = 33.0;
        player.pitch = -7.0;
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        assert!(runtime.exit_active(&mut player, &world));
        assert!(
            (player.state.position - entry).length() < 0.01,
            "fallback restores pre-entry position: {:?}",
            player.state.position
        );
        assert!((player.yaw - 33.0).abs() < 1e-3);
    }

    fn hl2_root() -> Option<std::path::PathBuf> {
        let root = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from)?;
        root.join("hl2").is_dir().then_some(root)
    }

    fn load_map_fixture(
        root: &std::path::Path,
        map: &str,
    ) -> Option<(CollisionWorld, RenderScene, EntitySystem, AssetDb)> {
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        let bytes = std::fs::read(&path).ok()?;
        let collision = CollisionWorld::from_bytes(&bytes).ok()?;
        let scene = engine_world::build_scene(&bytes).ok()?;
        let entities = EntitySystem::from_map_bytes(&bytes).ok()?;
        let db = AssetDb::open_for_map(root, &path).ok()?;
        Some((collision, scene, entities, db))
    }

    #[test]
    fn real_map_coast_01_jeep_spawns_real_model_drives_and_exits() {
        let Some(root) = hl2_root() else {
            eprintln!("HL2_DIR unset: skipping vehicle coast_01 content test");
            return;
        };
        let Some((collision, scene, entities, db)) = load_map_fixture(&root, "d2_coast_01") else {
            eprintln!("d2_coast_01 unavailable: skipping vehicle coast_01 content test");
            return;
        };
        let (mut runtime, models) = VehicleRuntime::new(&entities, Some(&db), &scene);
        assert_eq!(runtime.len(), 1, "d2_coast_01 has one prop_vehicle_jeep");
        let jeep = &runtime.vehicles()[0];
        assert_eq!(jeep.kind, VehicleKind::Jeep);
        assert_eq!(jeep.targetname, "jeep");
        assert_eq!(jeep.model, "models/buggy.mdl");
        assert!(
            runtime.real_model_count() >= 1,
            "shipped buggy MDL should load from content"
        );
        assert_eq!(runtime.placeholder_model_count(), 0);
        assert_eq!(models.len(), 1);
        assert!(
            models[0].key.contains("models/buggy.mdl"),
            "{}",
            models[0].key
        );
        assert!(!models[0].meshes.is_empty(), "buggy model has meshes");
        let spawn = runtime.vehicles()[0].position;
        eprintln!(
            "coast_01 jeep: model meshes={} tris={} spawn={:?} yaw={:.1}",
            models[0].meshes.len(),
            models[0]
                .meshes
                .iter()
                .map(|m| m.indices.len() / 3)
                .sum::<usize>(),
            spawn,
            runtime.vehicles()[0].yaw_deg
        );
        let mut player = PlayerController::new(spawn + Vec3::new(0.0, 40.0, 8.0));
        let point = VehicleRuntime::player_point(&player);
        assert!(
            runtime.enter_nearest(point, &mut player, &collision),
            "player near spawned jeep enters it (spawn {spawn:?})"
        );
        for _ in 0..120 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &collision,
                &mut player,
            );
        }
        let driven = runtime.vehicles()[0].position;
        assert!(
            (driven - spawn).length() > 20.0,
            "jeep moves on the real coast map: {spawn:?} -> {driven:?}"
        );
        assert!(
            (player.state.position - driven).length() < 0.01,
            "player moved with jeep"
        );
        assert!(runtime.exit_active(&mut player, &collision));
        assert!(player.state.position.is_finite());
        let trace = collision.trace_hull(
            crate::FEET_HULL_STANDING,
            player.state.position,
            player.state.position,
        );
        assert!(!trace.startsolid, "exit position clear on coast map");
    }

    #[test]
    fn real_map_load_registers_vehicle_models_in_dynamic_frame() {
        let Some(root) = hl2_root() else {
            eprintln!("HL2_DIR unset: skipping vehicle load_map integration test");
            return;
        };
        let path = root.join("hl2").join("maps").join("d2_coast_01.bsp");
        if !path.is_file() {
            eprintln!("d2_coast_01 unavailable: skipping vehicle load_map integration test");
            return;
        }
        let mut loaded = crate::load_map(
            &path,
            Some(&root),
            true,
            true,
            true,
            true,
            true,
            false,
            false,
        )
        .expect("d2_coast_01 loads with entities");
        assert_eq!(loaded.vehicles.len(), 1, "coast_01 jeep spawned");
        assert!(loaded.vehicles.real_model_count() >= 1);
        let mut instances = Vec::new();
        loaded.vehicles.append_instances(&mut instances);
        assert_eq!(instances.len(), 1);
        let gameplay = loaded.gameplay.as_mut().expect("gameplay runtime");
        gameplay.set_external_instances(instances);
        let frame = gameplay.dynamic_frame_with_interact();
        assert!(
            frame
                .models
                .iter()
                .any(|m| m.key.contains("models/buggy.mdl")),
            "buggy MDL registered in shared dynamic palette"
        );
        assert!(
            frame.instances.iter().any(|i| {
                frame
                    .models
                    .get(i.model as usize)
                    .is_some_and(|m| m.key.contains("models/buggy.mdl"))
            }),
            "vehicle instance appended to the rendered dynamic frame"
        );
        let dump = loaded.vehicles.dump_lines().join("\n");
        assert!(dump.contains("models/buggy.mdl"), "{dump}");
    }

    #[test]
    fn real_map_canals_07_airboat_spawns_with_water_and_drives() {
        let Some(root) = hl2_root() else {
            eprintln!("HL2_DIR unset: skipping vehicle canals_07 content test");
            return;
        };
        let Some((collision, scene, entities, db)) = load_map_fixture(&root, "d1_canals_07") else {
            eprintln!("d1_canals_07 unavailable: skipping vehicle canals_07 content test");
            return;
        };
        let (mut runtime, models) = VehicleRuntime::new(&entities, Some(&db), &scene);
        let airboat_index = runtime
            .vehicles()
            .iter()
            .position(|v| v.kind == VehicleKind::Airboat)
            .expect("d1_canals_07 has prop_vehicle_airboat");
        {
            let boat = &runtime.vehicles()[airboat_index];
            assert_eq!(boat.model, "models/airboat.mdl");
            assert_eq!(boat.targetname, "global_newgame_spawner_airboat");
        }
        assert!(
            runtime.real_model_count() >= 1,
            "shipped airboat MDL should load from content"
        );
        assert!(
            runtime.water_chunk_count() > 0,
            "canals map has water surface chunks"
        );
        assert!(
            runtime.sim().water.triangle_count() > 0,
            "water field populated from scene water chunks"
        );
        assert!(
            models.iter().any(|m| m.key.contains("models/airboat.mdl")),
            "airboat model in palette"
        );
        let spawn = runtime.vehicles()[airboat_index].position;
        eprintln!(
            "canals_07 airboat: spawn={:?} water_tris={} water_chunks={} vehicles={}",
            spawn,
            runtime.sim().water.triangle_count(),
            runtime.water_chunk_count(),
            runtime.len()
        );
        // Let the airboat settle into the canal water first.
        let mut warm_player = PlayerController::new(spawn);
        for _ in 0..240 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput::default(),
                &collision,
                &mut warm_player,
            );
        }
        let settled = runtime.vehicles()[airboat_index].position;
        let (in_water, depth, on_ground) = {
            let boat = &runtime.vehicles()[airboat_index];
            (boat.in_water, boat.water_depth, boat.on_ground)
        };
        eprintln!(
            "canals_07 airboat settled: pos={settled:?} in_water={in_water} depth={depth:.1} on_ground={on_ground}"
        );
        assert!(
            in_water,
            "airboat floats in canal water (pos {settled:?}, water depth {depth}, on_ground {on_ground})"
        );
        let mut player = PlayerController::new(settled + Vec3::new(20.0, 20.0, 8.0));
        let point = VehicleRuntime::player_point(&player);
        assert!(
            runtime.enter_nearest(point, &mut player, &collision),
            "enter airboat"
        );
        for _ in 0..180 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &collision,
                &mut player,
            );
        }
        let driven = runtime.vehicles()[airboat_index].position;
        assert!(
            (driven - settled).length() > 20.0,
            "airboat drives on canals water: {settled:?} -> {driven:?}"
        );
        assert!(runtime.exit_active(&mut player, &collision));
        assert!(player.state.position.is_finite());
    }
}
