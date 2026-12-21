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

use engine_ai::{DamageInfo, NpcWorld};
use engine_assets::AssetDb;
use engine_core::ids::EntityId;
use engine_core::scene::{Camera, RenderScene, SurfaceKind};
use engine_entities::EntitySystem;
#[cfg(test)]
use engine_entities::PLAYER_ENTITY;
use engine_interact::InteractWorld;
use engine_player::PlayerController;
use engine_render::{DynamicModel, DynamicModelInstance, DynamicModelMesh};
use engine_vehicle::{
    DynamicObstacle, DynamicObstacleKind, DynamicObstacleQuery, NoDynamicObstacles, Vehicle,
    VehicleEvent, VehicleExit, VehicleInput, VehicleKind, VehicleSystem, WaterField, WaterQuery,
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
/// Vehicle destruction blast radius / damage (Hammer units, HP).
const VEHICLE_EXPLOSION_RADIUS: f32 = 280.0;
const VEHICLE_EXPLOSION_DAMAGE: f32 = 90.0;
/// Dynamic prop impact damage ramps above this closing speed (u/s).
const VEHICLE_PROP_DAMAGE_MIN_SPEED: f32 = 90.0;
/// Breakable prop damage per excess u/s of vehicle closing speed.
const VEHICLE_PROP_DAMAGE_PER_SPEED: f32 = 0.22;
/// NPC vehicle-hit damage ramps above this closing speed (u/s).
const VEHICLE_NPC_DAMAGE_MIN_SPEED: f32 = 35.0;
const VEHICLE_NPC_DAMAGE_PER_SPEED: f32 = 0.55;
/// Maximum dynamic event impulses/speed considered sane from the solver.
const MAX_DYNAMIC_HIT_SPEED: f32 = 4000.0;
/// Exit search constants.
const EXIT_LOCAL_START_UP: f32 = 96.0;
const EXIT_LOCAL_DROP: f32 = 176.0;
const EXIT_RING_START_UP: f32 = 256.0;
const EXIT_RING_DROP: f32 = 256.0;
const EXIT_RING_MAX_RADIUS: f32 = 1600.0;
const EXIT_RING_STEP: f32 = 104.0;
const EXIT_RING_DIRECTIONS: usize = 16;
/// Feet must be at least this far above a local water surface to count as
/// dry ground (avoid placing the player in submerged canal/ocean floors).
const EXIT_WATER_CLEARANCE: f32 = 2.0;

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
    prop_impacts: usize,
    npc_impacts: usize,
    prop_break_hits: usize,
    /// Model key -> local model index (preloaded for every map vehicle
    /// entity, including latent template sources so runtime clones resolve).
    model_cache: HashMap<String, u32>,
}

/// Dynamic obstacle query adapter combining physics props and live NPCs.
pub struct PhysicsVehicleObstacles<'a> {
    pub physics: Option<&'a crate::physics::PhysicsRuntime>,
    pub npc_world: Option<&'a NpcWorld>,
}

impl DynamicObstacleQuery for PhysicsVehicleObstacles<'_> {
    fn obstacles_in_aabb(&self, mins: Vec3, maxs: Vec3, out: &mut Vec<DynamicObstacle>) {
        if let Some(physics) = self.physics {
            for prop in physics.vehicle_prop_obstacles(mins, maxs) {
                out.push(DynamicObstacle {
                    id: prop.prop_index as u64,
                    kind: DynamicObstacleKind::Prop,
                    mins: prop.mins,
                    maxs: prop.maxs,
                    velocity: prop.velocity,
                    mass: prop.mass,
                });
            }
        }
        if let Some(npc_world) = self.npc_world {
            for npc in npc_world.npcs() {
                if !npc.alive {
                    continue;
                }
                let hull = npc.hull();
                let omin = npc.position + hull.mins.min(hull.maxs);
                let omax = npc.position + hull.mins.max(hull.maxs);
                if omax.x < mins.x
                    || omin.x > maxs.x
                    || omax.y < mins.y
                    || omin.y > maxs.y
                    || omax.z < mins.z
                    || omin.z > maxs.z
                {
                    continue;
                }
                out.push(DynamicObstacle {
                    id: npc.id.0 as u64,
                    kind: DynamicObstacleKind::Npc,
                    mins: omin,
                    maxs: omax,
                    velocity: npc.velocity,
                    mass: 80.0,
                });
            }
        }
    }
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
            prop_impacts: 0,
            npc_impacts: 0,
            prop_break_hits: 0,
            model_cache: HashMap::new(),
        }
    }

    /// Spawn vehicles from `entities`, build the water field from `scene`
    /// water chunks, and build dynamic models (real MDL when `db` provides
    /// them, placeholder hull boxes otherwise). Returns the runtime and the
    /// models to append to the shared gameplay palette; call
    /// [`Self::set_model_base`] with the returned palette index.
    #[allow(dead_code)]
    pub fn new(
        entities: &EntitySystem,
        db: Option<&AssetDb>,
        scene: &RenderScene,
    ) -> (Self, Vec<DynamicModel>) {
        Self::new_with_collision(entities, db, scene, None)
    }

    /// Like [`Self::new`] with an optional collision world used to relocate a
    /// template-spawned airboat whose authored origin is sealed inside brush
    /// geometry to the nearest clear playable water surface.
    pub fn new_with_collision(
        entities: &EntitySystem,
        db: Option<&AssetDb>,
        scene: &RenderScene,
        collision: Option<&CollisionWorld>,
    ) -> (Self, Vec<DynamicModel>) {
        let mut water = WaterField::new();
        let mut water_chunks = 0usize;
        for chunk in &scene.chunks {
            let slime = chunk
                .material
                .as_deref()
                .is_some_and(is_toxic_slime_material);
            if chunk.surface != SurfaceKind::Water && !slime {
                continue;
            }
            let added = water.add_water_mesh(&chunk.positions, &chunk.indices);
            if added > 0 {
                water_chunks += 1;
            }
        }

        let mut models = Vec::new();
        let mut model_cache: HashMap<String, u32> = HashMap::new();
        let mut real_models = 0usize;
        let mut placeholder_models = 0usize;
        // Preload models for every map vehicle entity, including latent
        // template sources, so runtime template clones can resolve a palette
        // index without needing the content DB at spawn time.
        for entity in entities.entities() {
            let Some(vehicle) = Vehicle::from_entity(entity) else {
                continue;
            };
            let key = vehicle_model_key(&vehicle.model);
            if model_cache.contains_key(&key) {
                continue;
            }
            let real = db.and_then(|db| crate::gameplay::build_real_model(db, &vehicle.model));
            let model = match real {
                Some(model) => {
                    real_models += 1;
                    model
                }
                None => {
                    placeholder_models += 1;
                    placeholder_vehicle_model(&vehicle)
                }
            };
            let index = models.len() as u32;
            models.push(model);
            model_cache.insert(key, index);
        }

        let mut runtime = Self {
            sim: VehicleSystem {
                vehicles: Vec::new(),
                water,
            },
            model_indices: Vec::new(),
            model_base: 0,
            active: None,
            orbit_yaw_deg: 0.0,
            orbit_pitch_deg: DEFAULT_ORBIT_PITCH_DEG,
            prior_player: None,
            notices: Vec::new(),
            real_models,
            placeholder_models,
            water_chunks,
            prop_impacts: 0,
            npc_impacts: 0,
            prop_break_hits: 0,
            model_cache,
        };
        runtime.rebuild_vehicle_list(entities, collision, true);
        let jeeps = runtime
            .sim
            .vehicles
            .iter()
            .filter(|v| v.kind == VehicleKind::Jeep)
            .count();
        let airboats = runtime.sim.vehicles.len() - jeeps;
        if !runtime.sim.vehicles.is_empty() {
            eprintln!(
                "[gameplay] vehicles: {} (jeep={}, airboat={}), models={} (real={}, placeholder={}), water_chunks={}, water_tris={}",
                runtime.sim.vehicles.len(),
                jeeps,
                airboats,
                models.len(),
                real_models,
                placeholder_models,
                water_chunks,
                runtime.sim.water.triangle_count(),
            );
        }
        (runtime, models)
    }

    /// Reconcile the simulated vehicle list with the entity world so runtime
    /// template-spawned vehicles enter play (and a materialized fallback
    /// template source is replaced by its spawned clone).
    pub fn sync_spawned_from_entities(
        &mut self,
        entities: &EntitySystem,
        collision: Option<&CollisionWorld>,
    ) -> bool {
        self.rebuild_vehicle_list(entities, collision, false)
    }

    fn rebuild_vehicle_list(
        &mut self,
        entities: &EntitySystem,
        collision: Option<&CollisionWorld>,
        initial: bool,
    ) -> bool {
        let old_vehicles = self.sim.vehicles.clone();
        let old_active_entity = self
            .active
            .and_then(|index| self.sim.vehicle(index))
            .and_then(|vehicle| vehicle.entity);
        let old_ids: Vec<Option<EntityId>> =
            old_vehicles.iter().map(|vehicle| vehicle.entity).collect();
        let mut new_vehicles: Vec<Vehicle> = Vec::new();
        let mut new_model_indices: Vec<Option<u32>> = Vec::new();
        let mut new_ids: Vec<Option<EntityId>> = Vec::new();
        for entity in entities.entities() {
            if !include_vehicle_entity(entities, entity.id) {
                continue;
            }
            let Some(mut vehicle) = Vehicle::from_entity(entity) else {
                continue;
            };
            let preserved = old_vehicles
                .iter()
                .position(|old| old.entity == Some(entity.id))
                .map(|old_index| {
                    (
                        old_vehicles[old_index].clone(),
                        self.model_indices.get(old_index).copied().flatten(),
                    )
                });
            if let Some((old, old_model)) = preserved {
                vehicle = old;
                let key = vehicle_model_key(&vehicle.model);
                let local = self.model_cache.get(&key).copied().or(old_model);
                new_vehicles.push(vehicle);
                new_model_indices.push(local);
                new_ids.push(Some(entity.id));
                continue;
            }
            if vehicle.kind == VehicleKind::Airboat
                && is_template_vehicle(entities, entity.id)
                && let Some(position) =
                    relocate_embedded_airboat(&vehicle, collision, &self.sim.water)
            {
                eprintln!(
                    "[gameplay] airboat template spawn relocated from ({:.1},{:.1},{:.1}) to playable water ({:.1},{:.1},{:.1})",
                    vehicle.position.x,
                    vehicle.position.y,
                    vehicle.position.z,
                    position.x,
                    position.y,
                    position.z
                );
                vehicle.position = position;
                vehicle.velocity = Vec3::ZERO;
                if !initial {
                    self.notices
                        .push("relocated template airboat to playable water".to_string());
                }
            }
            let key = vehicle_model_key(&vehicle.model);
            let local = self
                .model_cache
                .get(&key)
                .copied()
                .or_else(|| self.model_indices.first().copied().flatten());
            new_vehicles.push(vehicle);
            new_model_indices.push(local);
            new_ids.push(Some(entity.id));
        }
        if !initial && old_ids == new_ids && old_vehicles.len() == new_vehicles.len() {
            return false;
        }
        self.sim.vehicles = new_vehicles;
        self.model_indices = new_model_indices;
        self.active = old_active_entity.and_then(|id| {
            self.sim
                .vehicles
                .iter()
                .position(|vehicle| vehicle.entity == Some(id))
        });
        if self.active.is_none() {
            self.prior_player = None;
        }
        true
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

    #[cfg(test)]
    pub fn prop_impact_count(&self) -> usize {
        self.prop_impacts
    }

    #[cfg(test)]
    pub fn npc_impact_count(&self) -> usize {
        self.npc_impacts
    }

    #[cfg(test)]
    pub fn prop_break_hit_count(&self) -> usize {
        self.prop_break_hits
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

    /// Exit the active vehicle, restoring the player to a safe collision-free
    /// standing position beside it (or the pre-entry pose when boxed in). If
    /// the vehicle is over water/air with no safe footing and no safe prior
    /// pose, the driver stays seated and a notice is queued.
    pub fn exit_active(
        &mut self,
        player: &mut PlayerController,
        collision: &CollisionWorld,
    ) -> bool {
        self.exit_active_internal(player, collision, false)
    }

    /// Force an exit even when no safe footing exists (used when a destroyed
    /// vehicle ejects its driver).
    pub fn exit_active_forced(
        &mut self,
        player: &mut PlayerController,
        collision: &CollisionWorld,
    ) -> bool {
        self.exit_active_internal(player, collision, true)
    }

    fn exit_active_internal(
        &mut self,
        player: &mut PlayerController,
        collision: &CollisionWorld,
        forced: bool,
    ) -> bool {
        let Some(index) = self.active else {
            return false;
        };
        let Some(vehicle) = self.sim.vehicle(index).cloned() else {
            self.active = None;
            self.prior_player = None;
            return false;
        };
        let label = vehicle_label(&vehicle);
        let orbit_yaw = self.orbit_yaw_deg;
        let orbit_pitch = self.orbit_pitch_deg;
        let prior = self.prior_player;
        let hull = crate::FEET_HULL_STANDING;
        let exit_candidates = vehicle.exit_candidates();
        let mut any_local_clear = false;
        let mut safe_local = None;
        for candidate in exit_candidates {
            let clear_lift = [0.0f32, 18.0, 36.0, 72.0].into_iter().any(|lift| {
                let p = candidate + Vec3::Z * lift;
                let trace = collision.trace_hull(hull, p, p);
                !trace.startsolid && !trace.allsolid && trace.fraction >= 1.0
            });
            any_local_clear |= clear_lift;
            if safe_local.is_none()
                && let Some(feet) = exit_footing(
                    collision,
                    &self.sim.water,
                    hull,
                    candidate.x,
                    candidate.y,
                    vehicle.position.z,
                    EXIT_LOCAL_START_UP,
                    EXIT_LOCAL_DROP,
                )
            {
                safe_local = Some(feet);
            }
        }
        let prior_clear =
            prior.is_some_and(|(pos, _, _)| prior_pose_safe(collision, &self.sim.water, hull, pos));
        enum ExitPlan {
            Position(Vec3),
            Prior,
            None,
        }
        let mut plan = if let Some(feet) = safe_local {
            ExitPlan::Position(feet)
        } else if !any_local_clear && prior_clear {
            // Boxed in beside the vehicle: restore the exact pre-entry pose.
            ExitPlan::Prior
        } else if let Some(feet) = ring_exit_search(&vehicle, collision, &self.sim.water, hull) {
            ExitPlan::Position(feet)
        } else if prior_clear {
            ExitPlan::Prior
        } else {
            ExitPlan::None
        };
        if matches!(plan, ExitPlan::None) && forced {
            // Destroyed vehicle ejection must always succeed: use the old
            // collision-free lifted candidate if one exists, else the
            // pre-entry pose, else the vehicle's top centre.
            let mut fallback = None;
            'clear: for candidate in vehicle.exit_candidates() {
                for lift in [0.0f32, 18.0, 36.0, 72.0] {
                    let p = candidate + Vec3::Z * lift;
                    let trace = collision.trace_hull(hull, p, p);
                    if !trace.startsolid && !trace.allsolid && trace.fraction >= 1.0 {
                        fallback = Some(p);
                        break 'clear;
                    }
                }
            }
            plan = if let Some(p) = fallback {
                ExitPlan::Position(p)
            } else if prior.is_some() {
                ExitPlan::Prior
            } else {
                let hull_top = vehicle
                    .config
                    .hull
                    .mins
                    .max(vehicle.config.hull.maxs)
                    .z
                    .max(16.0);
                ExitPlan::Position(vehicle.position + Vec3::Z * hull_top)
            };
        }
        if matches!(plan, ExitPlan::None) {
            self.notices.push(format!("no safe place to exit {label}"));
            return false;
        }
        let _exit: Option<VehicleExit> = self.sim.exit(index);
        self.active = None;
        self.prior_player = None;
        let (yaw, orbit_pitch) = (
            wrap_degrees(vehicle.yaw_deg + orbit_yaw),
            orbit_pitch.clamp(-30.0, 30.0),
        );
        let (exit_pos, exit_yaw, exit_pitch) = match plan {
            ExitPlan::Position(pos) => (Some(pos), yaw, orbit_pitch),
            ExitPlan::Prior => match prior {
                Some((pos, prior_yaw, prior_pitch)) => (Some(pos), prior_yaw, prior_pitch),
                None => (None, yaw, orbit_pitch),
            },
            ExitPlan::None => (None, yaw, orbit_pitch),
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
        self.step_fixed_internal(dt, active_input, collision, player, &NoDynamicObstacles)
    }

    /// Fixed-step update with explicit dynamic obstacles (props/NPCs).
    #[allow(dead_code)]
    pub fn step_fixed_with_obstacles(
        &mut self,
        dt: f32,
        active_input: VehicleInput,
        collision: &CollisionWorld,
        player: &mut PlayerController,
        obstacles: &dyn DynamicObstacleQuery,
    ) -> Vec<VehicleEvent> {
        self.step_fixed_internal(dt, active_input, collision, player, obstacles)
    }

    fn step_fixed_internal(
        &mut self,
        dt: f32,
        active_input: VehicleInput,
        collision: &CollisionWorld,
        player: &mut PlayerController,
        obstacles: &dyn DynamicObstacleQuery,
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
        let events = self
            .sim
            .step_all_with_obstacles(&inputs, dt, collision, obstacles);
        let active_destroyed = events.iter().any(|event| {
            matches!(event, VehicleEvent::Destroyed { vehicle } if Some(*vehicle) == self.active)
        });
        if active_destroyed {
            self.exit_active_forced(player, collision);
            self.notices.push("vehicle destroyed".to_string());
        } else {
            self.sync_player(player);
        }
        events
    }

    /// Step with physics props and live NPCs as dynamic obstacles and route
    /// impact events through the existing physics / interact / NPC paths:
    /// impulses wake/push prop bodies, breakables take speed-scaled damage via
    /// the normal target-damage path, NPCs are hurt/knocked via `damage_npc`
    /// (their Died events spawn ragdolls through gameplay's normal pump).
    #[allow(clippy::too_many_arguments)]
    pub fn step_fixed_with_physics(
        &mut self,
        dt: f32,
        active_input: VehicleInput,
        collision: &CollisionWorld,
        player: &mut PlayerController,
        physics: Option<&mut crate::physics::PhysicsRuntime>,
        npc_world: &mut NpcWorld,
        interact: &mut InteractWorld,
    ) -> Vec<VehicleEvent> {
        if self.sim.vehicles.is_empty() {
            return Vec::new();
        }
        let events = {
            let query = PhysicsVehicleObstacles {
                physics: physics.as_deref(),
                npc_world: Some(&*npc_world),
            };
            self.step_fixed_internal(dt, active_input, collision, player, &query)
        };
        self.route_dynamic_impacts(&events, physics, npc_world, interact, collision);
        events
    }

    fn route_dynamic_impacts(
        &mut self,
        events: &[VehicleEvent],
        mut physics: Option<&mut crate::physics::PhysicsRuntime>,
        npc_world: &mut NpcWorld,
        interact: &mut InteractWorld,
        collision: &CollisionWorld,
    ) {
        for event in events {
            let VehicleEvent::DynamicImpact {
                vehicle,
                obstacle,
                kind,
                speed,
                position,
                normal,
                impulse,
            } = event
            else {
                continue;
            };
            let Some(vehicle_ref) = self.sim.vehicle(*vehicle) else {
                continue;
            };
            let vehicle_position = vehicle_ref.position;
            let attacker = vehicle_ref.driver.map(|_| engine_ai::PLAYER_ID);
            let direction = (-*normal).normalize_or_zero();
            match kind {
                DynamicObstacleKind::Prop => {
                    let Some(physics) = physics.as_deref_mut() else {
                        continue;
                    };
                    let prop_index = *obstacle as usize;
                    let Some(routed_index) =
                        physics.apply_vehicle_prop_hit(prop_index, *impulse, *position)
                    else {
                        continue;
                    };
                    self.prop_impacts = self.prop_impacts.saturating_add(1);
                    let breakable = interact
                        .props
                        .get(routed_index)
                        .is_some_and(|prop| prop.breakable.is_some() && prop.alive);
                    let damage = ((*speed - VEHICLE_PROP_DAMAGE_MIN_SPEED).max(0.0)
                        * VEHICLE_PROP_DAMAGE_PER_SPEED)
                        .clamp(0.0, 320.0);
                    if breakable && damage > 0.0 {
                        crate::physics::damage_prop_from_physics(
                            interact,
                            routed_index,
                            damage,
                            *position,
                            direction,
                            engine_combat::WeaponId::Crowbar,
                        );
                        self.prop_break_hits = self.prop_break_hits.saturating_add(1);
                    }
                }
                DynamicObstacleKind::Npc => {
                    let npc_id = EntityId(*obstacle as u32);
                    let damage = ((*speed - VEHICLE_NPC_DAMAGE_MIN_SPEED).max(0.0)
                        * VEHICLE_NPC_DAMAGE_PER_SPEED)
                        .clamp(0.0, 300.0);
                    if damage <= 0.0 {
                        continue;
                    }
                    let info = DamageInfo {
                        amount: damage,
                        attacker,
                        attacker_position: Some(vehicle_position),
                        damage_type: 0,
                        direction,
                    };
                    let Some(result) = npc_world.damage_npc(npc_id, &info) else {
                        continue;
                    };
                    if result.applied > 0.0 {
                        self.npc_impacts = self.npc_impacts.saturating_add(1);
                    }
                    if result.applied > 0.0
                        && !result.killed
                        && direction.length_squared() > 0.01
                        && let Some(origin) = npc_world.npc(npc_id).map(|npc| npc.position)
                    {
                        let push = direction * speed.clamp(0.0, MAX_DYNAMIC_HIT_SPEED) * 0.045;
                        let push = push.clamp_length_max(36.0);
                        let trace =
                            collision.trace_hull(crate::FEET_HULL_STANDING, origin, origin + push);
                        let delta = if trace.startsolid || trace.allsolid {
                            Vec3::ZERO
                        } else if trace.fraction < 1.0 {
                            trace.end - origin
                        } else {
                            push
                        };
                        if delta.length_squared() > 0.01 {
                            npc_world.shove_npc(npc_id, delta);
                        }
                    }
                }
            }
        }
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
            "[vehicle] models(real={}, placeholder={}) water_chunks={} impacts(prop={}, npc={}, break={}) driving={} {}",
            self.real_models,
            self.placeholder_models,
            self.water_chunks,
            self.prop_impacts,
            self.npc_impacts,
            self.prop_break_hits,
            active,
            self.sim.summary_line()
        )
    }

    /// Multi-line dump lines for F4.
    pub fn dump_lines(&self) -> Vec<String> {
        let mut lines = self.sim.dump_lines();
        lines.push(format!(
            "[vehicle] app: model_base={} models={} real={} placeholder={} water_chunks={} impacts(prop={}, npc={}, break={}) driving={:?}",
            self.model_base,
            self.model_indices.len(),
            self.real_models,
            self.placeholder_models,
            self.water_chunks,
            self.prop_impacts,
            self.npc_impacts,
            self.prop_break_hits,
            self.active
        ));
        lines
    }
}

fn vehicle_model_key(model: &str) -> String {
    model.trim().replace('\\', "/").to_ascii_lowercase()
}

fn is_toxic_slime_material(material: &str) -> bool {
    let lower = material.to_ascii_lowercase();
    lower.contains("toxicslime") || lower.contains("/slime")
}

/// Whether `id` is a latent template source or a clone spawned from one.
fn is_template_vehicle(entities: &EntitySystem, id: EntityId) -> bool {
    entities.is_template_source(id) || entities.template_source_of(id).is_some()
}

/// Include live vehicles and (only until a spawn clone exists) a latent
/// template source as a fallback so direct map consumers still see a vehicle
/// for maps that rely on template spawning without an explicit maker.
fn include_vehicle_entity(entities: &EntitySystem, id: EntityId) -> bool {
    !entities.is_template_source(id) || !entities.template_source_has_spawned(id)
}

/// If an airboat hull is embedded in brush geometry at its template spawn
/// point, search outward for the nearest clear water surface and return that
/// position; otherwise return None.
fn relocate_embedded_airboat(
    vehicle: &Vehicle,
    collision: Option<&CollisionWorld>,
    water: &WaterField,
) -> Option<Vec3> {
    use engine_vehicle::WaterQuery;
    let collision = collision?;
    let trace = collision.trace_hull(vehicle.hull(), vehicle.position, vehicle.position);
    if !trace.startsolid && !trace.allsolid {
        return None;
    }
    if water.is_empty() || !vehicle.position.is_finite() {
        return None;
    }
    for radius in [
        0.0f32, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0, 8192.0,
    ] {
        let steps = if radius <= 0.0 {
            1
        } else {
            ((radius * 2.0) / 64.0).ceil() as i32
        };
        for gx in 0..=steps {
            for gy in 0..=steps {
                if radius > 0.0 && gx != 0 && gy != 0 && gx != steps && gy != steps {
                    continue;
                }
                let x = if radius <= 0.0 {
                    vehicle.position.x
                } else {
                    vehicle.position.x - radius + gx as f32 * (radius * 2.0 / steps as f32)
                };
                let y = if radius <= 0.0 {
                    vehicle.position.y
                } else {
                    vehicle.position.y - radius + gy as f32 * (radius * 2.0 / steps as f32)
                };
                let probe = Vec3::new(x, y, vehicle.position.z);
                let Some(surface_z) = water.water_height(probe) else {
                    continue;
                };
                let candidate = Vec3::new(x, y, surface_z - 2.0);
                if !candidate.is_finite() {
                    continue;
                }
                let trace = collision.trace_hull(vehicle.hull(), candidate, candidate);
                if !trace.startsolid && !trace.allsolid {
                    return Some(candidate);
                }
            }
        }
    }
    None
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

/// Find a clear, non-submerged standing footing at `(x, y)` near
/// `reference_z` using a downward swept trace of the player's standing hull.
#[allow(clippy::too_many_arguments)]
fn exit_footing(
    collision: &CollisionWorld,
    water: &WaterField,
    hull: engine_core::collision::Hull,
    x: f32,
    y: f32,
    reference_z: f32,
    start_up: f32,
    drop: f32,
) -> Option<Vec3> {
    if !x.is_finite() || !y.is_finite() || !reference_z.is_finite() {
        return None;
    }
    let start = Vec3::new(x, y, reference_z + start_up);
    let end = Vec3::new(x, y, reference_z - drop);
    let trace = collision.trace_hull(hull, start, end);
    if trace.startsolid || trace.allsolid || trace.fraction >= 1.0 {
        return None;
    }
    let normal = trace.normal;
    if !normal.is_finite() || normal.z < 0.5 {
        return None;
    }
    let feet = trace.end;
    if !feet.is_finite() {
        return None;
    }
    let check = collision.trace_hull(hull, feet, feet);
    if check.startsolid || check.allsolid {
        return None;
    }
    if let Some(surface) = WaterQuery::water_height(water, Vec3::new(feet.x, feet.y, feet.z))
        && feet.z < surface - EXIT_WATER_CLEARANCE
    {
        return None;
    }
    Some(feet)
}

fn prior_pose_safe(
    collision: &CollisionWorld,
    water: &WaterField,
    hull: engine_core::collision::Hull,
    position: Vec3,
) -> bool {
    if !position.is_finite() {
        return false;
    }
    let trace = collision.trace_hull(hull, position, position);
    if trace.startsolid || trace.allsolid {
        return false;
    }
    if let Some(surface) = WaterQuery::water_height(water, position)
        && position.z < surface - EXIT_WATER_CLEARANCE
    {
        return false;
    }
    let Some(feet) = exit_footing(
        collision,
        water,
        hull,
        position.x,
        position.y,
        position.z,
        EXIT_LOCAL_START_UP,
        EXIT_LOCAL_DROP,
    ) else {
        return false;
    };
    (feet.z - position.z).abs() <= EXIT_LOCAL_START_UP
}

fn ring_exit_search(
    vehicle: &Vehicle,
    collision: &CollisionWorld,
    water: &WaterField,
    hull: engine_core::collision::Hull,
) -> Option<Vec3> {
    let half_x = vehicle
        .config
        .hull
        .mins
        .x
        .min(vehicle.config.hull.maxs.x)
        .abs()
        .max(
            vehicle
                .config
                .hull
                .mins
                .x
                .max(vehicle.config.hull.maxs.x)
                .abs(),
        );
    let half_y = vehicle
        .config
        .hull
        .mins
        .y
        .min(vehicle.config.hull.maxs.y)
        .abs()
        .max(
            vehicle
                .config
                .hull
                .mins
                .y
                .max(vehicle.config.hull.maxs.y)
                .abs(),
        );
    let base_radius = half_x.max(half_y) + 34.0 + EXIT_RING_STEP;
    let mut radius = base_radius;
    while radius <= EXIT_RING_MAX_RADIUS {
        for direction in 0..EXIT_RING_DIRECTIONS {
            let angle = direction as f32 / EXIT_RING_DIRECTIONS as f32 * std::f32::consts::TAU;
            let (sin, cos) = angle.sin_cos();
            let x = vehicle.position.x + cos * radius;
            let y = vehicle.position.y + sin * radius;
            if let Some(feet) = exit_footing(
                collision,
                water,
                hull,
                x,
                y,
                vehicle.position.z,
                EXIT_RING_START_UP,
                EXIT_RING_DROP,
            ) {
                return Some(feet);
            }
        }
        radius += EXIT_RING_STEP;
    }
    None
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
            self.drain_vehicle_notices();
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
            if self
                .vehicles
                .exit_active_forced(&mut self.player, &self.collision)
            {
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
        let events = if let Some(gameplay) = self.gameplay.as_mut() {
            gameplay.step_vehicles_fixed(
                &mut self.vehicles,
                dt,
                active_input,
                &self.collision,
                &mut self.player,
            )
        } else {
            self.vehicles
                .step_fixed(dt, active_input, &self.collision, &mut self.player)
        };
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
                VehicleEvent::DynamicImpact {
                    vehicle,
                    kind,
                    speed,
                    position,
                    ..
                } => {
                    if *speed < 60.0 {
                        continue;
                    }
                    let Some(v) = self.vehicles.sim().vehicle(*vehicle) else {
                        continue;
                    };
                    let (sound, volume) = match (v.kind, kind) {
                        (VehicleKind::Jeep, _) => (
                            if *speed > 250.0 {
                                "ATV_impact_heavy"
                            } else {
                                "ATV_impact_medium"
                            },
                            0.85,
                        ),
                        (VehicleKind::Airboat, _) => (
                            if v.in_water {
                                "Airboat_impact_splash"
                            } else if *speed > 250.0 {
                                "Airboat_impact_hard"
                            } else {
                                "Airboat_impact_soft"
                            },
                            0.85,
                        ),
                    };
                    self.play_vehicle_sound(sound, *position, volume, "vehicle.dynamic_impact");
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
                    let Some((kind, position)) = self
                        .vehicles
                        .sim()
                        .vehicle(*vehicle)
                        .map(|v| (v.kind, v.position + Vec3::Z * 28.0))
                    else {
                        continue;
                    };
                    let sound = match kind {
                        VehicleKind::Jeep => "ATV_impact_heavy",
                        VehicleKind::Airboat => "Airboat_impact_hard",
                    };
                    self.play_vehicle_sound(sound, position, 1.0, "vehicle.destroyed");
                    let player_position = self.player.state.position;
                    if let Some(gameplay) = self.gameplay.as_mut() {
                        gameplay.apply_vehicle_explosion(
                            position,
                            VEHICLE_EXPLOSION_RADIUS,
                            VEHICLE_EXPLOSION_DAMAGE,
                            player_position,
                        );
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
    use crate::physics::{PhysicsPlayer, PhysicsRuntime};
    use engine_ai::{NpcClass, NpcEvent};
    use engine_core::ids::EntityId;
    use engine_core::scene::RenderScene;
    use engine_interact::{BreakableInfo, PhysicsProp};
    use engine_world::collision::CollisionSource;
    use glam::{Mat3, Quat};

    const DT: f32 = 1.0 / 120.0;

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

    fn synthetic_jeep_entities() -> EntitySystem {
        EntitySystem::from_entity_lump_text(
            r#"{ "classname" "prop_vehicle_jeep" "targetname" "test_jeep"
                  "model" "models/buggy.mdl" "origin" "0 0 0" "angles" "0 0 0" }"#,
        )
        .expect("jeep entity lump")
    }

    fn synthetic_airboat_entities() -> EntitySystem {
        EntitySystem::from_entity_lump_text(
            r#"{ "classname" "prop_vehicle_airboat" "targetname" "test_boat"
                  "model" "models/airboat.mdl" "origin" "0 0 0" "angles" "0 0 0" }"#,
        )
        .expect("airboat entity lump")
    }

    fn flat_water_surface(surface_z: f32) -> WaterField {
        let mut water = WaterField::new();
        let positions = [
            [-4000.0, -4000.0, surface_z],
            [4000.0, -4000.0, surface_z],
            [4000.0, 4000.0, surface_z],
            [-4000.0, 4000.0, surface_z],
        ];
        assert_eq!(water.add_water_mesh(&positions, &[0, 1, 2, 0, 2, 3]), 2);
        water
    }

    fn test_physics_prop(
        id: u32,
        center: Vec3,
        half: f32,
        mass: f32,
        breakable: Option<BreakableInfo>,
    ) -> PhysicsProp {
        PhysicsProp {
            entity: EntityId(id),
            classname: "prop_physics".to_string(),
            targetname: String::new(),
            model: "models/props_junk/wood_crate001a.mdl".to_string(),
            origin_spawn: center - Vec3::Z * half,
            center,
            velocity: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            angular_velocity: Vec3::ZERO,
            local_mins: Vec3::new(-half, -half, 0.0),
            local_maxs: Vec3::new(half, half, half * 2.0),
            mass,
            restitution: 0.2,
            friction: 7.0,
            on_ground: true,
            asleep: false,
            sleep_timer: 0.0,
            alive: true,
            breakable,
            loot: None,
            burning: false,
            burn_timer: 0.0,
        }
    }

    fn physics_player(player: &PlayerController) -> PhysicsPlayer {
        PhysicsPlayer {
            feet: player.state.position,
            velocity: player.state.velocity,
            eye: player.state.eye_position(),
            forward: Vec3::X,
            hull: crate::FEET_HULL_STANDING,
        }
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

    #[test]
    fn synthetic_vehicle_pushes_prop_with_existing_body() {
        let world = flat_world();
        let entities = synthetic_jeep_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        let mut interact = InteractWorld::default();
        interact.props.push(test_physics_prop(
            1,
            Vec3::new(240.0, 0.0, 16.0),
            16.0,
            25.0,
            None,
        ));
        let mut physics = PhysicsRuntime::new(&world, &mut interact);
        let body_before = physics.prop_body(0).expect("prop body bound");
        let bodies_before = physics.world.body_count();
        let mut npcs = NpcWorld::new();
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        let start_center = interact.props[0].center;
        for _ in 0..220 {
            runtime.step_fixed_with_physics(
                DT,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut player,
                Some(&mut physics),
                &mut npcs,
                &mut interact,
            );
            physics.step(DT, physics_player(&player), &mut npcs, &mut interact);
        }
        assert!(runtime.prop_impact_count() >= 1, "prop was hit");
        assert_eq!(
            physics.prop_body(0),
            Some(body_before),
            "vehicle impact must reuse the existing prop body"
        );
        assert_eq!(physics.live_prop_count(), 1, "no duplicate prop bodies");
        assert!(
            physics.world.body_count() <= bodies_before + 1,
            "only the player proxy body may be added: {} -> {}",
            bodies_before,
            physics.world.body_count()
        );
        assert!(
            interact.props[0].center.x > start_center.x + 10.0,
            "prop pushed forward: {:?} -> {:?}",
            start_center,
            interact.props[0].center
        );
        assert!(
            runtime.vehicles()[0].dynamic_hits >= 1,
            "vehicle counted the dynamic impact"
        );
    }

    #[test]
    fn synthetic_vehicle_breaks_breakable_prop_at_speed() {
        let world = flat_world();
        let entities = synthetic_jeep_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        let mut interact = InteractWorld::default();
        interact.props.push(test_physics_prop(
            2,
            Vec3::new(150.0, 0.0, 16.0),
            16.0,
            20.0,
            Some(BreakableInfo {
                health: 10.0,
                max_health: 10.0,
                material: 0,
                is_crate: false,
                explosive: false,
            }),
        ));
        let mut physics = PhysicsRuntime::new(&world, &mut interact);
        let mut npcs = NpcWorld::new();
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        for _ in 0..220 {
            runtime.step_fixed_with_physics(
                DT,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut player,
                Some(&mut physics),
                &mut npcs,
                &mut interact,
            );
            physics.step(DT, physics_player(&player), &mut npcs, &mut interact);
            if !interact.props[0].alive {
                break;
            }
        }
        assert!(
            !interact.props[0].alive,
            "breakable prop should shatter from the vehicle impact"
        );
        assert!(runtime.prop_break_hit_count() >= 1);
        let events = interact.drain_events();
        assert!(
            events.iter().any(|event| matches!(
                event,
                engine_interact::InteractEvent::BreakableBroken { .. }
            )),
            "existing interact breakable event path fires: {events:?}"
        );
    }

    #[test]
    fn synthetic_vehicle_hurts_kills_npc_and_queues_ragdoll_events() {
        let world = flat_world();
        let entities = synthetic_jeep_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        let mut interact = InteractWorld::default();
        let mut physics = PhysicsRuntime::new(&world, &mut interact);
        let mut npcs = NpcWorld::new();
        let npc_id = EntityId(7001);
        npcs.spawn_npc(
            npc_id,
            NpcClass::Citizen,
            Vec3::new(260.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        for _ in 0..220 {
            runtime.step_fixed_with_physics(
                DT,
                VehicleInput {
                    throttle: 1.0,
                    ..Default::default()
                },
                &world,
                &mut player,
                Some(&mut physics),
                &mut npcs,
                &mut interact,
            );
            physics.step(DT, physics_player(&player), &mut npcs, &mut interact);
            if npcs.npc(npc_id).is_some_and(|npc| !npc.alive) {
                break;
            }
        }
        assert!(runtime.npc_impact_count() >= 1, "NPC was hit");
        let npc = npcs.npc(npc_id).expect("npc").clone();
        assert!(!npc.alive, "citizen killed by vehicle impact");
        assert_eq!(npc.health, 0.0);
        assert!(
            npc.death_impulse.x > 0.0,
            "death impulse / ragdoll knock along vehicle travel: {:?}",
            npc.death_impulse
        );
        let events = npcs.drain_events();
        assert!(events.iter().any(|event| matches!(
            event,
            NpcEvent::Died { id, .. } if *id == npc_id
        )));
        let dead = npc;
        assert!(
            physics.spawn_ragdoll(&dead),
            "existing physics ragdoll spawn succeeds for vehicle kill"
        );
        assert_eq!(physics.ragdoll_count(), 1);
        assert!(!physics.ragdoll_render_parts().is_empty());
    }

    #[test]
    fn synthetic_vehicle_nonlethal_npc_hit_damages_and_shoves() {
        let world = flat_world();
        let entities = synthetic_jeep_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        let mut interact = InteractWorld::default();
        let mut physics = PhysicsRuntime::new(&world, &mut interact);
        let mut npcs = NpcWorld::new();
        let npc_id = EntityId(7002);
        npcs.spawn_npc(
            npc_id,
            NpcClass::Citizen,
            Vec3::new(70.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let start_x = npcs.npc(npc_id).unwrap().position.x;
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        runtime.sim.vehicles[0].velocity = Vec3::new(70.0, 0.0, 0.0);
        for _ in 0..20 {
            runtime.step_fixed_with_physics(
                DT,
                VehicleInput::default(),
                &world,
                &mut player,
                Some(&mut physics),
                &mut npcs,
                &mut interact,
            );
            physics.step(DT, physics_player(&player), &mut npcs, &mut interact);
        }
        let npc = npcs.npc(npc_id).expect("npc");
        assert!(npc.alive, "slow hit should not kill a citizen");
        assert!(
            npc.health < npc.max_health,
            "slow hit should still hurt: {} / {}",
            npc.health,
            npc.max_health
        );
        assert_eq!(runtime.npc_impact_count(), 1);
        assert!(
            npc.position.x > start_x + 0.5,
            "non-lethal hit should shove the NPC: {} -> {}",
            start_x,
            npc.position.x
        );
        let events = npcs.drain_events();
        assert!(
            events
                .iter()
                .any(|event| matches!(event, NpcEvent::Damaged { id, .. } if *id == npc_id))
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, NpcEvent::Died { .. }))
        );
    }

    #[test]
    fn synthetic_exit_safe_on_water_air_blocked_and_forced() {
        // Open water with a submerged floor: normal exit refuses and keeps
        // the driver seated (safe), forced exit still succeeds.
        let world = flat_world();
        let entities = synthetic_airboat_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        runtime.sim.water = flat_water_surface(100.0);
        runtime.sim.vehicles[0].position = Vec3::new(0.0, 0.0, 86.0);
        let mut player = PlayerController::new(Vec3::new(20.0, 20.0, 86.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        assert!(
            !runtime.exit_active(&mut player, &world),
            "must not place the player underwater"
        );
        assert!(runtime.is_driving(), "refused exit keeps the seat");
        let notices = runtime.take_notices();
        assert!(
            notices
                .iter()
                .any(|notice| notice.contains("no safe place to exit")),
            "{notices:?}"
        );
        assert!(runtime.exit_active_forced(&mut player, &world));
        assert!(!runtime.is_driving());
        assert!(player.state.position.is_finite());

        // Airborne high above the floor: same refusal; pre-entry airborne
        // pose is not considered safe support either.
        let mut air = VehicleRuntime::new(&entities, None, &scene).0;
        air.sim.vehicles[0].position = Vec3::new(0.0, 0.0, 1000.0);
        let mut air_player = PlayerController::new(Vec3::new(10.0, 0.0, 1000.0));
        assert!(air.enter_nearest(
            VehicleRuntime::player_point(&air_player),
            &mut air_player,
            &world
        ));
        assert!(!air.exit_active(&mut air_player, &world));
        assert!(air.is_driving());

        // Water + dry shore: the ring search finds the bank and lands the
        // player on solid, non-submerged ground.
        let mut shore_world = CollisionWorld::empty();
        shore_world.add_collision_obb(
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(4000.0, 4000.0, 50.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(0),
        );
        shore_world.add_collision_obb(
            Vec3::new(280.0, 0.0, 55.0),
            Vec3::new(100.0, 300.0, 55.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(9),
        );
        shore_world.finalize();
        let mut shore = VehicleRuntime::new(&entities, None, &scene).0;
        shore.sim.water = flat_water_surface(100.0);
        shore.sim.vehicles[0].position = Vec3::new(0.0, 0.0, 86.0);
        let mut shore_player = PlayerController::new(Vec3::new(20.0, 20.0, 86.0));
        assert!(shore.enter_nearest(
            VehicleRuntime::player_point(&shore_player),
            &mut shore_player,
            &world
        ));
        assert!(
            shore.exit_active(&mut shore_player, &shore_world),
            "dry bank in the ring search should be found"
        );
        assert!(!shore.is_driving());
        assert!(
            shore_player.state.position.x >= 170.0,
            "player placed on the dry bank: {:?}",
            shore_player.state.position
        );
        assert!(
            shore_player.state.position.z >= 100.0,
            "player placed above the water surface: {:?}",
            shore_player.state.position
        );
    }

    #[test]
    fn synthetic_destroyed_vehicle_ejects_driver_and_emits_events() {
        let mut world = flat_world();
        world.add_collision_obb(
            Vec3::new(300.0, 0.0, 100.0),
            Vec3::new(50.0, 1000.0, 100.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(1),
        );
        world.finalize();
        let entities = synthetic_jeep_entities();
        let scene = RenderScene::default();
        let (mut runtime, _) = VehicleRuntime::new(&entities, None, &scene);
        let mut player = PlayerController::new(Vec3::new(10.0, 0.0, 0.0));
        assert!(runtime.enter_nearest(VehicleRuntime::player_point(&player), &mut player, &world));
        runtime.sim.vehicles[0].health = 1.0;
        runtime.sim.vehicles[0].velocity = Vec3::new(900.0, 0.0, 0.0);
        let mut saw_destroyed = false;
        for _ in 0..120 {
            let events = runtime.step_fixed(DT, VehicleInput::default(), &world, &mut player);
            if events
                .iter()
                .any(|event| matches!(event, VehicleEvent::Destroyed { vehicle } if *vehicle == 0))
            {
                saw_destroyed = true;
                break;
            }
        }
        assert!(saw_destroyed, "wall crash destroys low-health jeep");
        assert!(runtime.vehicles()[0].destroyed);
        assert!(!runtime.is_driving(), "destroyed vehicle ejects the driver");
        assert!(player.state.position.is_finite());
        let trace = world.trace_hull(
            crate::FEET_HULL_STANDING,
            player.state.position,
            player.state.position,
        );
        assert!(!trace.startsolid, "forced ejection leaves player clear");
        let notices = runtime.take_notices();
        assert!(
            notices
                .iter()
                .any(|notice| notice.contains("vehicle destroyed"))
        );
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
        let mut max_pitch = 0.0f32;
        let mut max_tilt = 0.0f32;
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
            let v = &runtime.vehicles()[0];
            max_pitch = max_pitch.max(v.suspension_pitch_deg.abs());
            let render = v.render_transform();
            let render_fwd = render.x_axis.truncate().normalize_or_zero();
            max_tilt = max_tilt.max(1.0 - v.orientation().x_axis.dot(render_fwd).abs());
        }
        assert!(
            max_pitch > 0.05,
            "coast jeep suspension pitch under acceleration: {max_pitch}"
        );
        assert!(
            max_tilt > 1e-5,
            "coast jeep render transform includes suspension tilt: {max_tilt}"
        );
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

        // Vehicle destruction blast routes through the real map's physics
        // world and hurts NPCs via the shared radial explosion path.
        let victim = EntityId(9_900_001);
        let blast_center = Vec3::new(100.0, 100.0, 36.0);
        let victim_feet = Vec3::new(100.0, 100.0, 0.0);
        gameplay
            .npc_world_mut()
            .spawn_npc(victim, NpcClass::Citizen, victim_feet, 0.0, None, "");
        let health_before = gameplay.npc_world().npc(victim).expect("npc").health;
        let explosions_before = gameplay
            .physics()
            .expect("physics runtime")
            .explosion_events;
        gameplay.apply_vehicle_explosion(
            blast_center,
            VEHICLE_EXPLOSION_RADIUS,
            VEHICLE_EXPLOSION_DAMAGE,
            Vec3::new(9000.0, 9000.0, 9000.0),
        );
        let after = gameplay.npc_world().npc(victim).expect("npc");
        assert!(
            after.health < health_before,
            "vehicle explosion damages nearby NPCs: {health_before} -> {}",
            after.health
        );
        assert!(
            gameplay
                .physics()
                .expect("physics runtime")
                .explosion_events
                > explosions_before,
            "vehicle explosion applies physics blast to the existing world"
        );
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
        // Floating hover bob/tilt is deterministic and applied to the render
        // transform while the airboat rests on real canal water.
        let mut min_heave = f32::INFINITY;
        let mut max_heave = f32::MIN;
        let mut max_pitch = 0.0f32;
        let mut max_roll = 0.0f32;
        let mut max_render_offset = 0.0f32;
        for _ in 0..120 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput::default(),
                &collision,
                &mut warm_player,
            );
            let boat = &runtime.vehicles()[airboat_index];
            min_heave = min_heave.min(boat.suspension_heave);
            max_heave = max_heave.max(boat.suspension_heave);
            max_pitch = max_pitch.max(boat.suspension_pitch_deg.abs());
            max_roll = max_roll.max(boat.suspension_roll_deg.abs());
            max_render_offset =
                max_render_offset.max((boat.render_transform().w_axis.z - boat.position.z).abs());
        }
        assert!(
            max_heave - min_heave > 0.2,
            "canals airboat hover bob heave range {min_heave}..{max_heave}"
        );
        assert!(max_pitch > 0.05, "canals airboat hover pitch {max_pitch}");
        assert!(max_roll > 0.05, "canals airboat hover roll {max_roll}");
        assert!(
            max_render_offset > 0.05,
            "canals airboat render transform applies hover heave: {max_render_offset}"
        );
        let settled = runtime.vehicles()[airboat_index].position;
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
        if let Some(surface) = WaterQuery::water_height(&runtime.sim.water, player.state.position) {
            assert!(
                player.state.position.z >= surface - 1.0,
                "canals airboat exit must not leave the player submerged: feet {} vs water {}",
                player.state.position.z,
                surface
            );
        }
        let trace = collision.trace_hull(
            crate::FEET_HULL_STANDING,
            player.state.position,
            player.state.position,
        );
        assert!(!trace.startsolid, "canals airboat exit position clear");
    }

    #[test]
    fn synthetic_template_airboat_spawn_relocates_and_replaces_fallback() {
        let mut entities = EntitySystem::from_entity_lump_text(
            r#"
            { "classname" "point_template" "targetname" "boat_tmpl" "origin" "0 0 0"
              "template01" "boat_src" }
            { "classname" "prop_vehicle_airboat" "targetname" "boat_src"
              "model" "models/airboat.mdl" "origin" "100 0 0" "angles" "0 0 0" }
            "#,
        )
        .expect("entity lump");
        let scene = RenderScene::default();
        let world = flat_world();
        let (mut runtime, models) =
            VehicleRuntime::new_with_collision(&entities, None, &scene, Some(&world));
        assert_eq!(runtime.len(), 1);
        assert_eq!(models.len(), 1);
        let source_id = entities.find_by_name("boat_src")[0];
        assert!(entities.is_template_source(source_id));
        assert_eq!(runtime.vehicles()[0].entity, Some(source_id));
        assert!((runtime.vehicles()[0].position - Vec3::new(100.0, 0.0, 0.0)).length() < 1e-3);

        let tmpl = entities.find_by_name("boat_tmpl")[0];
        let cloned =
            entities.spawn_template_from(tmpl, Vec3::new(300.0, 400.0, 0.0), [0.0, 90.0, 0.0]);
        assert_eq!(cloned.len(), 1);
        let clone_id = cloned[0];
        assert_ne!(clone_id, source_id);
        assert!(!entities.is_template_source(clone_id));

        assert!(runtime.sync_spawned_from_entities(&entities, Some(&world)));
        assert_eq!(runtime.len(), 1, "fallback source replaced, no duplicate");
        let boat = &runtime.vehicles()[0];
        assert_eq!(boat.entity, Some(clone_id));
        assert!((boat.position - Vec3::new(400.0, 400.0, 0.0)).length() < 1e-3);
        assert!((boat.yaw_deg - 90.0).abs() < 1e-3);

        // Re-syncing with no new spawns is a no-op (no duplicates).
        assert!(!runtime.sync_spawned_from_entities(&entities, Some(&world)));
        assert_eq!(runtime.len(), 1);

        let spawn = runtime.vehicles()[0].position;
        let mut player = PlayerController::new(spawn + Vec3::new(0.0, 40.0, 8.0));
        let point = VehicleRuntime::player_point(&player);
        assert!(runtime.enter_nearest(point, &mut player, &world));
        for _ in 0..180 {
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
        let driven = runtime.vehicles()[0].position;
        assert!(
            (driven - spawn).length() > 20.0,
            "spawned template airboat drives: {spawn:?} -> {driven:?}"
        );
    }

    fn load_gameplay_fixture(
        root: &std::path::Path,
        map: &str,
    ) -> Option<(
        Vec<u8>,
        CollisionWorld,
        RenderScene,
        AssetDb,
        crate::gameplay::Gameplay,
    )> {
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        let bytes = std::fs::read(&path).ok()?;
        let collision = CollisionWorld::from_bytes(&bytes).ok()?;
        let scene = engine_world::build_scene(&bytes).ok()?;
        let db = AssetDb::open_for_map(root, &path).ok()?;
        let gameplay = crate::gameplay::Gameplay::new_with_options(
            &bytes,
            Some(&db),
            map,
            crate::gameplay::GameplayOptions::default(),
        )
        .ok()?;
        Some((bytes, collision, scene, db, gameplay))
    }

    #[test]
    fn real_map_canals_06_global_newgame_template_spawns_playable_airboat() {
        let Some(root) = hl2_root() else {
            eprintln!("HL2_DIR unset: skipping template airboat canals_06 probe");
            return;
        };
        let Some((_bytes, collision, scene, db, mut gameplay)) =
            load_gameplay_fixture(&root, "d1_canals_06")
        else {
            eprintln!("d1_canals_06 unavailable: skipping template airboat canals_06 probe");
            return;
        };
        assert!(
            gameplay.entities().is_template_source(
                gameplay
                    .entities()
                    .find_by_name("global_newgame_spawner_airboat")[0]
            ),
            "airboat source should be a latent template entity"
        );
        let spawned = gameplay.spawned_template_entities().to_vec();
        let airboat_clone = spawned
            .iter()
            .copied()
            .find(|id| {
                gameplay
                    .entities()
                    .entity(*id)
                    .is_some_and(|e| e.classname == "prop_vehicle_airboat")
            })
            .expect("global_newgame_template OnNewGame spawned airboat clone");
        let clone_entity = gameplay.entities().entity(airboat_clone).expect("clone");
        assert_eq!(clone_entity.targetname, "global_newgame_spawner_airboat");
        assert!(!gameplay.entities().is_template_source(airboat_clone));
        // Template-spawned pickups enter the interactable world.
        let pistol_clone = spawned
            .iter()
            .copied()
            .find(|id| {
                gameplay
                    .entities()
                    .entity(*id)
                    .is_some_and(|e| e.classname == "weapon_pistol")
            })
            .expect("weapon_pistol clone spawned");
        assert!(
            gameplay
                .interact()
                .expect("interact runtime")
                .world()
                .pickups
                .iter()
                .any(|pickup| pickup.entity == Some(pistol_clone)),
            "template-spawned pickup registered"
        );
        // StoryEvent::TemplateSpawn reflects the spawn request.
        let events = gameplay.drain_story_events();
        assert!(events.iter().any(|event| matches!(
            event,
            engine_story::StoryEvent::TemplateSpawn { templates, .. }
                if templates.iter().any(|t| t == "global_newgame_spawner_airboat")
        )));

        let (mut runtime, _models) = VehicleRuntime::new_with_collision(
            gameplay.entities(),
            Some(&db),
            &scene,
            Some(&collision),
        );
        assert_eq!(runtime.len(), 1, "only the spawned airboat exists");
        let airboat_index = runtime
            .vehicles()
            .iter()
            .position(|v| v.kind == VehicleKind::Airboat)
            .expect("spawned airboat in vehicle runtime");
        assert_eq!(
            runtime.vehicles()[airboat_index].entity,
            Some(airboat_clone)
        );
        assert!(runtime.real_model_count() >= 1);
        let spawn = runtime.vehicles()[airboat_index].position;
        let trace = collision.trace_hull(runtime.vehicles()[airboat_index].hull(), spawn, spawn);
        assert!(
            !trace.startsolid,
            "template airboat spawn is clear of brush geometry (relocated from embedded source): {spawn:?}"
        );
        eprintln!("canals_06 template airboat spawn={spawn:?}");
        let mut player = PlayerController::new(spawn);
        for _ in 0..240 {
            runtime.step_fixed(
                1.0 / 120.0,
                VehicleInput::default(),
                &collision,
                &mut player,
            );
        }
        let settled = runtime.vehicles()[airboat_index].position;
        let boat = &runtime.vehicles()[airboat_index];
        eprintln!(
            "canals_06 template airboat settled={settled:?} in_water={} depth={:.1}",
            boat.in_water, boat.water_depth
        );
        assert!(
            boat.in_water,
            "template airboat appears in playable water: {settled:?}"
        );
        let mut player = PlayerController::new(settled + Vec3::new(20.0, 20.0, 8.0));
        let point = VehicleRuntime::player_point(&player);
        assert!(runtime.enter_nearest(point, &mut player, &collision));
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
            "template-spawned airboat drives on canals_06: {settled:?} -> {driven:?}"
        );
    }

    #[test]
    fn real_map_canals_07_env_entity_maker_relocation_and_canals_05_fallback_sync() {
        let Some(root) = hl2_root() else {
            eprintln!("HL2_DIR unset: skipping template airboat env_entity_maker probe");
            return;
        };
        // canals_07: global_newgame_entmaker ForceSpawn on OnNewGame relocates
        // the global_newgame_template group to the maker origin.
        if let Some((_bytes, collision, scene, db, gameplay)) =
            load_gameplay_fixture(&root, "d1_canals_07")
        {
            let entities = gameplay.entities();
            let tmpl = entities.find_by_name("global_newgame_template")[0];
            let maker = entities.find_by_name("global_newgame_entmaker")[0];
            let template_origin = entities.entity(tmpl).unwrap().world_origin;
            let maker_origin = entities.entity(maker).unwrap().world_origin;
            let clone_id = gameplay
                .spawned_template_entities()
                .iter()
                .copied()
                .find(|id| {
                    entities
                        .entity(*id)
                        .is_some_and(|e| e.classname == "prop_vehicle_airboat")
                })
                .expect("env_entity_maker spawned airboat clone");
            let source_id = entities.template_source_of(clone_id).expect("clone source");
            let source = entities.entity(source_id).expect("source entity");
            let clone = entities.entity(clone_id).expect("clone entity");
            let expected = source.world_origin + (maker_origin - template_origin);
            assert!(
                (clone.world_origin - expected).length() < 0.05,
                "clone relocated to maker anchor: got {:?}, expected {:?}",
                clone.world_origin,
                expected
            );
            let (runtime, _models) =
                VehicleRuntime::new_with_collision(entities, Some(&db), &scene, Some(&collision));
            assert_eq!(runtime.len(), 1);
            assert_eq!(runtime.vehicles()[0].entity, Some(clone_id));
            assert!((runtime.vehicles()[0].position - expected).length() < 0.1);
        } else {
            eprintln!("d1_canals_07 unavailable: skipping env_entity_maker relocation probe");
        }

        // canals_05: template_airboat is spawned by a trigger ForceSpawn
        // output; before that a fallback source vehicle stands in, and the
        // runtime replaces it with the clone without duplicating.
        if let Some((_bytes, collision, scene, db, mut gameplay)) =
            load_gameplay_fixture(&root, "d1_canals_05")
        {
            let source_id = gameplay
                .entities()
                .entities()
                .iter()
                .find(|e| e.classname == "prop_vehicle_airboat")
                .map(|e| e.id)
                .expect("canals_05 airboat template source");
            assert!(gameplay.entities().is_template_source(source_id));
            let cloned_already = gameplay.spawned_template_entities().iter().any(|id| {
                gameplay
                    .entities()
                    .entity(*id)
                    .is_some_and(|e| e.classname == "prop_vehicle_airboat")
            });
            if !cloned_already {
                assert!(!gameplay.entities().template_source_has_spawned(source_id));
                let (mut runtime, _models) = VehicleRuntime::new_with_collision(
                    gameplay.entities(),
                    Some(&db),
                    &scene,
                    Some(&collision),
                );
                assert_eq!(runtime.len(), 1);
                assert_eq!(runtime.vehicles()[0].entity, Some(source_id));
                let tmpl = gameplay.entities().find_by_name("template_airboat")[0];
                gameplay.entities_mut().accept_input(
                    tmpl,
                    "ForceSpawn",
                    "",
                    PLAYER_ENTITY,
                    PLAYER_ENTITY,
                );
                let view = crate::gameplay::PlayerView {
                    position: Vec3::new(7097.48, 1586.24, -446.047),
                    velocity: Vec3::ZERO,
                    eye: Vec3::new(7097.48, 1586.24, -382.047),
                    hull: crate::FEET_HULL_STANDING,
                };
                gameplay.step(1.0 / 120.0, view, &collision);
                let boat_clone = gameplay
                    .spawned_template_entities()
                    .iter()
                    .copied()
                    .find(|id| {
                        gameplay
                            .entities()
                            .entity(*id)
                            .is_some_and(|e| e.classname == "prop_vehicle_airboat")
                    })
                    .expect("point_template ForceSpawn spawned airboat clone");
                assert!(runtime.sync_spawned_from_entities(gameplay.entities(), Some(&collision)));
                assert_eq!(runtime.len(), 1);
                assert_eq!(runtime.vehicles()[0].entity, Some(boat_clone));
                // The generated mutant template spawns NPCs and registers them.
                let manhack_tmpl = gameplay.entities().find_by_name("template_manhacks_spiral")[0];
                gameplay.entities_mut().accept_input(
                    manhack_tmpl,
                    "ForceSpawn",
                    "",
                    PLAYER_ENTITY,
                    PLAYER_ENTITY,
                );
                gameplay.step(1.0 / 120.0, view, &collision);
                let manhack_clone = gameplay
                    .spawned_template_entities()
                    .iter()
                    .copied()
                    .find(|id| {
                        gameplay
                            .entities()
                            .entity(*id)
                            .is_some_and(|e| e.classname == "npc_manhack")
                    })
                    .expect("template manhack spawned");
                assert!(
                    gameplay.npc_world().npc(manhack_clone).is_some(),
                    "spawned template NPC registered in NpcWorld"
                );
            }
        } else {
            eprintln!("d1_canals_05 unavailable: skipping template fallback probe");
        }
    }
}
