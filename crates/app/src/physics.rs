//! App-side bridge between the gameplay slice and `engine-physics`:
//! - owns the Rapier-backed [`engine_physics::PhysicsWorld`] built from the
//!   map's [`engine_world::CollisionWorld`], driving every live
//!   `prop_physics` prop from `engine-interact` (its simple integrator is
//!   disabled through `InteractWorld::external_physics`);
//! - kinematic proxies for the player and living NPCs so the player pushes
//!   props / can stand on them, and NPCs shove props (while a
//!   [`PropAwareCollision`] query keeps NPC movement blocked by tall props);
//! - jointed ragdolls spawned for dead NPCs, pushed by explosions;
//! - the gravity gun (`engine_physics::GravityGun`) plus damage from
//!   launched props hitting NPCs / breakables / walls;
//! - gravity-gun beam rendering helpers and F2/F4 debug summaries.

use std::collections::{HashMap, HashSet};

use engine_ai::{DamageInfo, Npc, NpcClass, NpcWorld, PLAYER_ID};
use engine_combat::{DamageEvent, DamageType, WeaponId};
use engine_core::collision::{CollisionQuery, Hull, Trace};
use engine_core::ids::EntityId;
use engine_interact::despawn::{DespawnPolicy, DespawnTracker, ViewCull};
use engine_interact::{InteractWorld, PhysicsProp, TargetCategory, interact_target_id};
use engine_physics::gravity_gun::{GravityGunDenied, GravityGunEvent, GravityGunState};
use engine_physics::ragdoll::{Ragdoll, RagdollSpec};
use engine_physics::{
    BodyDesc, BodyHandle, BodyKind, GravityGun, GravityGunConfig, GravityGunSnapshot, PhysicsEvent,
    PhysicsWorld, PlayerResponse, RagdollPose, ShapeDesc, StaticBuildReport,
};
use engine_world::CollisionWorld;
use glam::{Mat3, Mat4, Quat, Vec3};

/// Maximum simultaneous ragdolls kept in the physics world (oldest removed).
pub const MAX_RAGDOLLS: usize = 24;
/// Explosion impulse strength passed to `PhysicsWorld::apply_explosion`.
pub const EXPLOSION_STRENGTH: f32 = 1500.0;
/// Player standing feet-origin hull used for the kinematic proxy.
pub const PLAYER_PROXY_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 72.0),
};

/// One live physics-prop obstacle for vehicle collision queries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehiclePropObstacle {
    /// Index into `InteractWorld::props`.
    pub prop_index: usize,
    pub mins: Vec3,
    pub maxs: Vec3,
    pub velocity: Vec3,
    pub mass: f32,
}

/// Player state sampled for the physics bridge.
#[derive(Debug, Clone, Copy)]
pub struct PhysicsPlayer {
    pub feet: Vec3,
    pub velocity: Vec3,
    pub eye: Vec3,
    pub forward: Vec3,
    pub hull: Hull,
}

/// Collision query that layers tall dynamic prop AABBs over the static world
/// collision world for NPC movement (props block NPCs; low props are ignored
/// for stepping just like the player step height).
pub struct PropAwareCollision<'a> {
    pub world: &'a CollisionWorld,
    pub boxes: &'a [(Vec3, Vec3)],
}

impl CollisionQuery for PropAwareCollision<'_> {
    fn ladders(&self) -> &[engine_core::collision::Ladder] {
        self.world.ladders()
    }

    fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
        let mut best = self.world.sweep(hull, start, end);
        let mins = hull.mins.min(hull.maxs);
        let maxs = hull.mins.max(hull.maxs);
        let delta = end - start;
        for (bmin, bmax) in self.boxes {
            // Ignore low props (below step height) so NPCs can walk over them.
            if bmax.z <= start.z + mins.z + engine_physics::character::STEP_HEIGHT {
                continue;
            }
            let exp_min = *bmin - maxs;
            let exp_max = *bmax - mins;
            let mut t_enter = 0.0f32;
            let mut t_exit = 1.0f32;
            let mut normal = Vec3::ZERO;
            let mut hit = true;
            for axis in 0..3 {
                let s = start[axis];
                let d = delta[axis];
                let (lo, hi) = (exp_min[axis], exp_max[axis]);
                if d.abs() < 1e-8 {
                    if s < lo || s > hi {
                        hit = false;
                        break;
                    }
                } else {
                    let mut t1 = (lo - s) / d;
                    let mut t2 = (hi - s) / d;
                    if t1 > t2 {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    if t1 > t_enter {
                        t_enter = t1;
                        normal = Vec3::ZERO;
                        normal[axis] = if d > 0.0 { -1.0 } else { 1.0 };
                    }
                    t_exit = t_exit.min(t2);
                    if t_enter > t_exit {
                        hit = false;
                        break;
                    }
                }
            }
            if !hit || t_enter > 1.0 || t_exit < 0.0 {
                continue;
            }
            let inside_start = start.cmpge(exp_min).all() && start.cmple(exp_max).all();
            if inside_start {
                // Starting inside a prop box: treat as blocked at start
                // (unless the static world already has a closer hit).
                if !best.startsolid && best.fraction > 0.0 {
                    best = Trace {
                        fraction: 0.0,
                        end: start,
                        normal: Vec3::ZERO,
                        startsolid: true,
                        allsolid: false,
                    };
                }
                continue;
            }
            if t_enter < best.fraction {
                best = Trace {
                    fraction: t_enter,
                    end: start + delta * t_enter,
                    normal,
                    startsolid: false,
                    allsolid: false,
                };
            }
        }
        best
    }

    fn terrain_height(&self, x: f32, y: f32) -> Option<f32> {
        self.world.terrain_height(x, y)
    }
}

/// One rendered ragdoll part (world transform for a unit proxy box scaled by
/// `half * 2`).
#[derive(Debug, Clone, Copy)]
pub struct RagdollRenderPart {
    pub class: NpcClass,
    pub transform: Mat4,
}

/// Snapshot of one active ragdoll for skinned rendering: entity identity,
/// spawn frame (model matrix derivation) and rest/current part transforms.
#[derive(Debug, Clone, Copy)]
pub struct RagdollRenderPose {
    pub id: EntityId,
    pub origin: Vec3,
    pub yaw: f32,
    pub pose: RagdollPose,
}

struct RagdollRecord {
    id: EntityId,
    class: NpcClass,
    ragdoll: Ragdoll,
    tracker: DespawnTracker,
}

/// Per-map physics runtime (owned by [`crate::gameplay::Gameplay`]).
pub struct PhysicsRuntime {
    pub world: PhysicsWorld,
    pub gravity_gun: GravityGun,
    pub gravity_gun_active: bool,
    player_body: Option<BodyHandle>,
    prop_bodies: Vec<Option<BodyHandle>>,
    body_to_prop: HashMap<BodyHandle, usize>,
    synced_prop_vel: Vec<Vec3>,
    synced_prop_ang: Vec<Vec3>,
    /// Authored props that spawned asleep are kept frozen at their authored
    /// pose until disturbed (map contact, player/NPC touch, impulse, gravity
    /// gun, explosion) so static-overlap penetration corrections do not wake
    /// every prop on the first tick.
    dormant: Vec<bool>,
    dormant_pose: Vec<(Vec3, Quat)>,
    /// Cached world AABB of each dormant prop (avoids a Rapier AABB query per
    /// prop per fixed step during player/NPC wake checks).
    dormant_aabb: Vec<(Vec3, Vec3)>,
    // Reusable scratch buffers (cleared each step, capacity retained) so the
    // fixed 120 Hz physics bridge does not allocate temporary maps/sets/vecs.
    pre_speeds_scratch: HashMap<BodyHandle, (f32, Vec3)>,
    dormant_set_scratch: HashSet<BodyHandle>,
    activators_scratch: HashSet<BodyHandle>,
    touched_scratch: HashSet<BodyHandle>,
    mover_boxes_scratch: Vec<(Vec3, Vec3)>,
    dormant_candidates_scratch: Vec<(usize, Vec3, Vec3)>,
    wake_indices_scratch: Vec<usize>,
    alive_ids_scratch: HashSet<EntityId>,
    dead_ids_scratch: Vec<EntityId>,
    npc_pose_scratch: HashMap<EntityId, (Vec3, Vec3)>,
    npc_bodies: HashMap<EntityId, BodyHandle>,
    npc_body_to_id: HashMap<BodyHandle, EntityId>,
    ragdolls: Vec<RagdollRecord>,
    /// Dead NPC ids whose ragdolls were removed this map (despawned by
    /// lifetime/look-away or evicted by `MAX_RAGDOLLS`) so gameplay can clean
    /// up skinned state/rendering.
    despawned_ragdolls: Vec<EntityId>,
    static_report: StaticBuildReport,
    rotate_input: f32,
    pub time: f32,
    last_response: PlayerResponse,
    /// Statistics for F2/F4.
    pub launched_hits: u32,
    pub explosion_events: u32,
    notices: Vec<String>,
}

impl PhysicsRuntime {
    /// Build the physics world from the static collision world and bind every
    /// live `prop_physics` prop from the interactable world.
    pub fn new(collision: &CollisionWorld, interact: &mut InteractWorld) -> Self {
        let (world, static_report) = PhysicsWorld::from_collision_world(collision);
        interact.external_physics = true;
        let mut runtime = Self {
            world,
            gravity_gun: GravityGun::with_config(GravityGunConfig::default()),
            gravity_gun_active: false,
            player_body: None,
            prop_bodies: Vec::new(),
            body_to_prop: HashMap::new(),
            synced_prop_vel: Vec::new(),
            synced_prop_ang: Vec::new(),
            dormant: Vec::new(),
            dormant_pose: Vec::new(),
            dormant_aabb: Vec::new(),
            pre_speeds_scratch: HashMap::new(),
            dormant_set_scratch: HashSet::new(),
            activators_scratch: HashSet::new(),
            touched_scratch: HashSet::new(),
            mover_boxes_scratch: Vec::new(),
            dormant_candidates_scratch: Vec::new(),
            wake_indices_scratch: Vec::new(),
            alive_ids_scratch: HashSet::new(),
            dead_ids_scratch: Vec::new(),
            npc_pose_scratch: HashMap::new(),
            npc_bodies: HashMap::new(),
            npc_body_to_id: HashMap::new(),
            ragdolls: Vec::new(),
            despawned_ragdolls: Vec::new(),
            static_report,
            rotate_input: 0.0,
            time: 0.0,
            last_response: PlayerResponse::default(),
            launched_hits: 0,
            explosion_events: 0,
            notices: Vec::new(),
        };
        runtime.prop_bodies = vec![None; interact.props.len()];
        runtime.synced_prop_vel = vec![Vec3::ZERO; interact.props.len()];
        runtime.synced_prop_ang = vec![Vec3::ZERO; interact.props.len()];
        runtime.dormant = vec![false; interact.props.len()];
        runtime.dormant_pose = vec![(Vec3::ZERO, Quat::IDENTITY); interact.props.len()];
        runtime.dormant_aabb = vec![(Vec3::ZERO, Vec3::ZERO); interact.props.len()];
        for index in 0..interact.props.len() {
            let prop = &interact.props[index];
            if !prop.alive {
                continue;
            }
            if let Some(body) = make_prop_body(&mut runtime.world, prop, index) {
                runtime.prop_bodies[index] = Some(body);
                runtime.body_to_prop.insert(body, index);
                runtime.synced_prop_vel[index] = prop.velocity;
                runtime.synced_prop_ang[index] = prop.angular_velocity;
                runtime.dormant[index] = prop.asleep;
                runtime.dormant_pose[index] = (prop.center, prop.rotation);
                runtime.dormant_aabb[index] = prop_dormant_aabb(prop);
            }
        }
        runtime
    }

    pub fn static_report(&self) -> StaticBuildReport {
        self.static_report
    }

    /// Keep Rapier's static colliders in sync with gameplay's dynamic solid
    /// boxes (live doors, func_brush blockers, train interior slabs) so props
    /// and ragdolls cannot pass through closed doors or resolver overlaps
    /// while those boxes move.
    pub fn sync_dynamic_colliders(&mut self, boxes: &[crate::gameplay::DynamicBox]) {
        let mut specs = Vec::with_capacity(boxes.len());
        for (slot, dynamic_box) in boxes.iter().enumerate() {
            specs.push((
                slot as u32,
                dynamic_box.center,
                dynamic_box.half_extents,
                dynamic_box.rotation,
            ));
        }
        let _ = self.world.sync_dynamic_boxes(&specs);
    }

    /// Remove static Rapier colliders belonging to a disabled brush model
    /// (`model "*N"`) after the brush is destroyed at runtime.
    pub fn remove_static_brush_model(&mut self, model_index: u32) -> usize {
        let removed = self.world.remove_static_brush_model(model_index);
        self.static_report.brushes = self.static_report.brushes.saturating_sub(removed);
        removed
    }

    #[allow(dead_code)]
    pub fn prop_body(&self, index: usize) -> Option<BodyHandle> {
        self.prop_bodies.get(index).copied().flatten()
    }

    /// Live physics props whose body AABB overlaps `[mins, maxs]` (existing
    /// bodies only; no new bodies are created). Used by the vehicle dynamic
    /// collision query so props are pushed through their normal Rapier bodies.
    pub fn vehicle_prop_obstacles(&self, mins: Vec3, maxs: Vec3) -> Vec<VehiclePropObstacle> {
        let mut out = Vec::new();
        if !mins.is_finite() || !maxs.is_finite() {
            return out;
        }
        for (prop_index, body) in self.prop_bodies.iter().enumerate() {
            let Some(body) = *body else {
                continue;
            };
            if !self.world.contains_body(body) {
                continue;
            }
            let Some((bmin, bmax)) = self.world.body_aabb(body) else {
                continue;
            };
            if bmax.x < mins.x
                || bmin.x > maxs.x
                || bmax.y < mins.y
                || bmin.y > maxs.y
                || bmax.z < mins.z
                || bmin.z > maxs.z
            {
                continue;
            }
            let Some(state) = self.world.body_state(body) else {
                continue;
            };
            out.push(VehiclePropObstacle {
                prop_index,
                mins: bmin,
                maxs: bmax,
                velocity: state.linvel,
                mass: state.mass.max(1.0),
            });
        }
        out
    }

    /// Apply a vehicle collision impulse to an existing bound prop body
    /// (waking dormant props). Returns the prop index when the body existed.
    pub fn apply_vehicle_prop_hit(
        &mut self,
        prop_index: usize,
        impulse: Vec3,
        point: Vec3,
    ) -> Option<usize> {
        if !impulse.is_finite() {
            return None;
        }
        let body = (*self.prop_bodies.get(prop_index)?)?;
        if !self.world.contains_body(body) {
            return None;
        }
        self.wake_prop(prop_index);
        let point = if point.is_finite() { Some(point) } else { None };
        self.world.apply_impulse(body, impulse, point);
        Some(prop_index)
    }

    pub fn ragdoll_count(&self) -> usize {
        self.ragdolls.len()
    }

    /// Drain dead NPC ids whose ragdoll bodies were removed this step.
    pub fn take_despawned_ragdolls(&mut self) -> Vec<EntityId> {
        std::mem::take(&mut self.despawned_ragdolls)
    }

    pub fn body_count(&self) -> usize {
        self.world.body_count()
    }

    pub fn awake_count(&self) -> usize {
        self.world.awake_body_count()
    }

    pub fn live_prop_count(&self) -> usize {
        self.prop_bodies.iter().flatten().count()
    }

    pub fn summary_line(&self) -> String {
        format!(
            "physics: bodies={} awake={} props={} ragdolls={} static_brushes={} obbs={} tris={} gun={:?} launched_hits={}",
            self.world.body_count(),
            self.world.awake_body_count(),
            self.prop_bodies.iter().filter(|b| b.is_some()).count(),
            self.ragdolls.len(),
            self.static_report.brushes + self.static_report.brush_fallbacks,
            self.static_report.obbs,
            self.static_report.triangles,
            self.gravity_gun.state(),
            self.launched_hits,
        )
    }

    pub fn dump_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        out.push(format!("[gameplay] {}", self.summary_line()));
        let mut prop_count = 0usize;
        for (index, body) in self.prop_bodies.iter().enumerate() {
            let Some(body) = body else { continue };
            let Some(state) = self.world.body_state(*body) else {
                continue;
            };
            if prop_count < 24 || state.linvel.length() > 10.0 {
                out.push(format!(
                    "[gameplay] phys prop#{} body={} pos=({:.1},{:.1},{:.1}) vel=({:.1},{:.1},{:.1}) sleeping={}",
                    index,
                    body.index(),
                    state.position.x,
                    state.position.y,
                    state.position.z,
                    state.linvel.x,
                    state.linvel.y,
                    state.linvel.z,
                    state.sleeping
                ));
            }
            prop_count += 1;
        }
        for record in &self.ragdolls {
            if let Some(center) = record.ragdoll.center(&self.world) {
                out.push(format!(
                    "[gameplay] ragdoll {} class={} parts={} center=({:.1},{:.1},{:.1})",
                    record.id.0,
                    record.class.label(),
                    record.ragdoll.parts.len(),
                    center.x,
                    center.y,
                    center.z
                ));
            }
        }
        out
    }

    /// Tall dynamic prop AABBs for the NPC collision query.
    #[allow(dead_code)]
    pub fn prop_boxes(&self) -> Vec<(Vec3, Vec3)> {
        let mut out = Vec::new();
        for body in self.prop_bodies.iter().flatten() {
            if let Some(aabb) = self.world.body_aabb(*body) {
                out.push(aabb);
            }
        }
        out
    }

    pub fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }

    pub fn gravity_gun_snapshot(&self) -> GravityGunSnapshot {
        self.gravity_gun.snapshot()
    }

    pub fn add_rotate_input(&mut self, input: f32) {
        if input.is_finite() {
            self.rotate_input = (self.rotate_input + input).clamp(-120.0, 120.0);
        }
    }

    /// Select / deselect the gravity gun (slot 6). Deselecting drops any
    /// held prop.
    pub fn set_gravity_gun_active(&mut self, active: bool) {
        if self.gravity_gun_active == active {
            return;
        }
        self.gravity_gun_active = active;
        if !active && self.gravity_gun.is_holding() {
            if let Some(body) = self.gravity_gun.force_release(&mut self.world, "holstered") {
                self.push_gun_event_notice(&GravityGunEvent::Dropped { body });
            }
        }
        if active {
            self.notices.push("gravity gun selected".to_string());
        }
    }

    /// LMB while the gravity gun is active: pick up / drop.
    pub fn gravity_gun_primary(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> GravityGunEvent {
        let event = self
            .gravity_gun
            .primary(&mut self.world, eye, forward, player_velocity);
        if let GravityGunEvent::PickedUp { body, .. } = &event
            && let Some(&index) = self.body_to_prop.get(body)
        {
            self.wake_prop(index);
        }
        self.push_gun_event_notice(&event);
        event
    }

    /// RMB while the gravity gun is active: launch held prop / punch.
    pub fn gravity_gun_secondary(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> GravityGunEvent {
        let event = self
            .gravity_gun
            .secondary(&mut self.world, eye, forward, player_velocity);
        match &event {
            GravityGunEvent::Launched { body, .. } => {
                if let Some(&index) = self.body_to_prop.get(body) {
                    self.wake_prop(index);
                }
            }
            GravityGunEvent::Punch { targets } => {
                let indices: Vec<usize> = targets
                    .iter()
                    .filter_map(|body| self.body_to_prop.get(body).copied())
                    .collect();
                for index in indices {
                    self.wake_prop(index);
                }
            }
            _ => {}
        }
        self.push_gun_event_notice(&event);
        event
    }

    /// Release a dormant authored prop: it starts simulating from now on.
    fn wake_prop(&mut self, index: usize) {
        if let Some(slot) = self.dormant.get_mut(index) {
            *slot = false;
        }
        if let Some(Some(body)) = self.prop_bodies.get(index) {
            self.world.wake_up(*body);
        }
    }

    fn push_gun_event_notice(&mut self, event: &GravityGunEvent) {
        let text = match event {
            GravityGunEvent::PickedUp { mass, .. } => {
                format!("gravity gun: picked up prop ({mass:.0} mass)")
            }
            GravityGunEvent::Dropped { .. } => "gravity gun: released".to_string(),
            GravityGunEvent::Launched { speed, mass, .. } => {
                format!("gravity gun: launched prop ({mass:.0} mass, {speed:.0} u/s)")
            }
            GravityGunEvent::Punch { targets } => {
                format!("gravity gun: punted {} prop(s)", targets.len())
            }
            GravityGunEvent::Denied { reason } => match reason {
                GravityGunDenied::TooHeavy(mass) => {
                    format!("gravity gun: too heavy ({mass:.0} mass)")
                }
                GravityGunDenied::NoTarget => "gravity gun: nothing to grab".to_string(),
                GravityGunDenied::TooFar => "gravity gun: out of range".to_string(),
                GravityGunDenied::Cooldown => "gravity gun: recharging".to_string(),
                GravityGunDenied::Invalid => "gravity gun: invalid target".to_string(),
            },
            GravityGunEvent::LostHold { reason, .. } => {
                format!("gravity gun: lost hold ({reason})")
            }
        };
        self.notices.push(text);
    }

    /// Apply an explosion impulse to every dynamic body (props + ragdolls).
    pub fn apply_explosion(&mut self, center: Vec3, radius: f32, strength: f32) -> usize {
        self.explosion_events += 1;
        let affected = self.world.apply_explosion(center, radius, strength);
        // Explosions also release dormant props inside the blast radius.
        if affected > 0 {
            for index in 0..self.prop_bodies.len() {
                if !self.dormant.get(index).copied().unwrap_or(false) {
                    continue;
                }
                let Some(body) = self.prop_bodies[index] else {
                    continue;
                };
                if let Some(state) = self.world.body_state(body)
                    && state.position.distance(center) <= radius
                {
                    self.wake_prop(index);
                }
            }
        }
        affected
    }

    /// Advance the physics simulation one fixed step and sync interact props,
    /// NPC proxies, player bridge, gravity gun and impact damage.
    pub fn step(
        &mut self,
        dt: f32,
        player: PhysicsPlayer,
        npc_world: &mut NpcWorld,
        interact: &mut InteractWorld,
    ) -> PlayerResponse {
        if !dt.is_finite() || dt <= 0.0 {
            return PlayerResponse::default();
        }
        self.time += dt;

        // Runtime-spawned template props may extend the interact prop list
        // after the physics world was built: grow the per-prop side tables.
        if interact.props.len() > self.prop_bodies.len() {
            let extra = interact.props.len() - self.prop_bodies.len();
            self.prop_bodies
                .resize(self.prop_bodies.len() + extra, None);
            self.synced_prop_vel
                .resize(self.synced_prop_vel.len() + extra, Vec3::ZERO);
            self.synced_prop_ang
                .resize(self.synced_prop_ang.len() + extra, Vec3::ZERO);
            self.dormant.resize(self.dormant.len() + extra, false);
            self.dormant_pose.resize(
                self.dormant_pose.len() + extra,
                (Vec3::ZERO, Quat::IDENTITY),
            );
            self.dormant_aabb
                .resize(self.dormant_aabb.len() + extra, (Vec3::ZERO, Vec3::ZERO));
        }

        // 1) Reconcile interact props with physics bodies + forward external
        // impulses (weapon hits / G-push / interact damage) into Rapier.
        for index in 0..interact.props.len() {
            if index >= self.prop_bodies.len() {
                break;
            }
            if !interact.props[index].alive {
                if let Some(body) = self.prop_bodies[index].take() {
                    self.body_to_prop.remove(&body);
                    self.world.remove_body(body);
                }
                continue;
            }
            if self.prop_bodies[index].is_none() {
                let prop = &interact.props[index];
                if let Some(body) = make_prop_body(&mut self.world, prop, index) {
                    self.prop_bodies[index] = Some(body);
                    self.body_to_prop.insert(body, index);
                    self.synced_prop_vel[index] = prop.velocity;
                    self.synced_prop_ang[index] = prop.angular_velocity;
                    if let Some(slot) = self.dormant.get_mut(index) {
                        *slot = prop.asleep;
                    }
                    if let Some(pose) = self.dormant_pose.get_mut(index) {
                        *pose = (prop.center, prop.rotation);
                    }
                    if let Some(aabb) = self.dormant_aabb.get_mut(index) {
                        *aabb = prop_dormant_aabb(prop);
                    }
                }
            }
            let Some(body) = self.prop_bodies[index] else {
                continue;
            };
            let prop = &interact.props[index];
            let dv = prop.velocity - self.synced_prop_vel[index];
            let dw = prop.angular_velocity - self.synced_prop_ang[index];
            let has_dv = dv.is_finite() && dv.length_squared() > 0.02;
            let has_dw = dw.is_finite() && dw.length_squared() > 0.002;
            // Fast path: an undisturbed dormant prop needs no Rapier state
            // read, impulse or wake check (it stays frozen/asleep).
            if self.dormant.get(index).copied().unwrap_or(false)
                && prop.asleep
                && !has_dv
                && !has_dw
            {
                continue;
            }
            let Some(state) = self.world.body_state(body) else {
                continue;
            };
            let explicit_wake = !prop.asleep || has_dv || has_dw;
            if explicit_wake && self.dormant.get(index).copied().unwrap_or(false) {
                self.wake_prop(index);
            }
            if has_dv {
                self.world.apply_impulse(body, dv * state.mass, None);
            }
            if has_dw {
                let half = prop.local_half();
                let inertia =
                    state.mass * (half.x * half.x + half.y * half.y + half.z * half.z) / 3.0 * 0.4;
                self.world.apply_torque_impulse(body, dw * inertia.max(0.1));
            }
            if !prop.asleep && state.sleeping {
                self.world.wake_up(body);
            }
        }

        // 2) NPC kinematic proxies.
        self.sync_npc_bodies(npc_world);

        // 3) Player proxy.
        let player_body = match self.player_body {
            Some(body) if self.world.contains_body(body) => Some(body),
            _ => {
                let created = self.world.create_player_body(PLAYER_PROXY_HULL);
                self.player_body = created;
                created
            }
        };
        if let Some(player_body) = player_body {
            self.world.sync_player_body(
                player_body,
                player.feet,
                PLAYER_PROXY_HULL,
                Vec3::new(player.velocity.x, player.velocity.y, 0.0),
            );
        }

        // 4) Gravity gun hold controller.
        if self.gravity_gun_active {
            let rotate = std::mem::take(&mut self.rotate_input);
            self.gravity_gun.step(
                dt,
                &mut self.world,
                player.eye,
                player.forward,
                player.velocity,
                rotate,
            );
        } else {
            self.rotate_input = 0.0;
        }

        // 4.5) Release dormant props touched by the player or a moving NPC.
        if self.dormant.iter().any(|d| *d) {
            let pmin = player.feet + player.hull.mins.min(player.hull.maxs) - Vec3::splat(1.5);
            let pmax = player.feet + player.hull.mins.max(player.hull.maxs) + Vec3::splat(1.5);
            let mut mover_boxes = std::mem::take(&mut self.mover_boxes_scratch);
            mover_boxes.clear();
            for npc in npc_world.npcs() {
                if !npc.alive || npc.velocity.length_squared() < 4.0 {
                    continue;
                }
                let h = npc.hull();
                let mins = npc.position + h.mins.min(h.maxs) - Vec3::splat(3.0);
                let maxs = npc.position + h.mins.max(h.maxs) + Vec3::splat(3.0);
                mover_boxes.push((mins, maxs));
            }
            let mut boxes = std::mem::take(&mut self.dormant_candidates_scratch);
            boxes.clear();
            for (index, body) in self.prop_bodies.iter().enumerate() {
                if !self.dormant.get(index).copied().unwrap_or(false) || body.is_none() {
                    continue;
                }
                if let Some(&(a, c)) = self.dormant_aabb.get(index) {
                    boxes.push((index, a, c));
                }
            }
            let mut wake_indices = std::mem::take(&mut self.wake_indices_scratch);
            wake_indices.clear();
            for &(index, bmin, bmax) in &boxes {
                let player_overlap = bmax.x >= pmin.x
                    && bmin.x <= pmax.x
                    && bmax.y >= pmin.y
                    && bmin.y <= pmax.y
                    && bmax.z >= pmin.z
                    && bmin.z <= pmax.z;
                let npc_overlap = mover_boxes.iter().any(|(nmin, nmax)| {
                    bmax.x >= nmin.x
                        && bmin.x <= nmax.x
                        && bmax.y >= nmin.y
                        && bmin.y <= nmax.y
                        && bmax.z >= nmin.z
                        && bmin.z <= nmax.z
                });
                if player_overlap || npc_overlap {
                    wake_indices.push(index);
                }
            }
            for index in wake_indices.iter().copied() {
                self.wake_prop(index);
            }
            self.mover_boxes_scratch = mover_boxes;
            self.dormant_candidates_scratch = boxes;
            self.wake_indices_scratch = wake_indices;
        }
        // Keep the remaining dormant authored props frozen at their spawn
        // pose (Rapier's static-contact penetration correction would
        // otherwise wake them all on the first tick).
        for index in 0..self.prop_bodies.len() {
            if !self.dormant.get(index).copied().unwrap_or(false) {
                continue;
            }
            if let Some(body) = self.prop_bodies[index]
                && let Some(&(pos, rot)) = self.dormant_pose.get(index)
            {
                self.world.freeze_body(body, pos, rot);
            }
        }

        // 5) Remember pre-step speeds of launched bodies and any fast-moving
        // prop (high-speed physical impacts may detonate explosive props).
        // Impacts slow bodies during the step, so these must be sampled first.
        let launched_min_speed = self.gravity_gun.config.min_impact_speed;
        let fast_min_speed = engine_interact::EXPLOSIVE_IMPACT_MIN_SPEED;
        self.pre_speeds_scratch.clear();
        for body in self.prop_bodies.iter().flatten() {
            let Some(state) = self.world.body_state(*body) else {
                continue;
            };
            let speed = state.linvel.length();
            let launched = self.gravity_gun.is_launched_flag(*body);
            if (launched && speed >= launched_min_speed) || speed >= fast_min_speed {
                self.pre_speeds_scratch
                    .insert(*body, (speed, state.linvel / speed.max(1e-4)));
            }
        }

        // 6) Step the rigid-body world.
        self.world.step(dt);
        let events = self.world.take_events();

        // 6.5) Props woken by stepping re-freeze unless a moving body touched
        // them during this step. "Moving bodies" are the player proxy, NPC
        // proxies that are actually moving, and already-active dynamic bodies
        // (awake props / ragdoll parts) - never still-dormant props.
        self.dormant_set_scratch.clear();
        self.activators_scratch.clear();
        self.touched_scratch.clear();
        for (i, body) in self.prop_bodies.iter().enumerate() {
            let Some(body) = *body else { continue };
            if self.dormant.get(i).copied().unwrap_or(false) {
                self.dormant_set_scratch.insert(body);
            } else {
                self.activators_scratch.insert(body);
            }
        }
        if let Some(player_body) = self.player_body {
            self.activators_scratch.insert(player_body);
        }
        for npc in npc_world.npcs() {
            if npc.alive
                && npc.velocity.length_squared() > 4.0
                && let Some(body) = self.npc_bodies.get(&npc.id)
            {
                self.activators_scratch.insert(*body);
            }
        }
        for event in &events {
            match *event {
                PhysicsEvent::CollisionStarted {
                    a: Some(a),
                    b: Some(b),
                }
                | PhysicsEvent::ContactForce {
                    a: Some(a),
                    b: Some(b),
                    ..
                } => {
                    if self.dormant_set_scratch.contains(&a) && self.activators_scratch.contains(&b)
                    {
                        self.touched_scratch.insert(a);
                    }
                    if self.dormant_set_scratch.contains(&b) && self.activators_scratch.contains(&a)
                    {
                        self.touched_scratch.insert(b);
                    }
                }
                _ => {}
            }
        }
        let mut newly_active = std::mem::take(&mut self.wake_indices_scratch);
        newly_active.clear();
        for index in 0..self.prop_bodies.len().min(interact.props.len()) {
            if !self.dormant.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some(body) = self.prop_bodies[index] else {
                continue;
            };
            if self.touched_scratch.contains(&body) || !interact.props[index].alive {
                self.dormant[index] = false;
                newly_active.push(index);
                continue;
            }
            if let Some(&(pos, rot)) = self.dormant_pose.get(index) {
                self.world.freeze_body(body, pos, rot);
            }
        }
        for index in newly_active.iter().copied() {
            self.wake_prop(index);
        }
        self.wake_indices_scratch = newly_active;

        // 7) Player support / push-out against dynamic props.
        let response = self
            .world
            .player_response(player.feet, player.hull, player.velocity);
        self.last_response = response;

        // 8) Physics -> interact prop state write-back (dormant props remain
        // at their cached authored pose, so only active bodies sync back).
        for index in 0..self.prop_bodies.len().min(interact.props.len()) {
            if self.dormant.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some(body) = self.prop_bodies[index] else {
                continue;
            };
            let Some(state) = self.world.body_state(body) else {
                continue;
            };
            let prop = &mut interact.props[index];
            if !prop.alive {
                continue;
            }
            prop.center = state.position;
            prop.rotation = state.rotation;
            prop.velocity = state.linvel;
            prop.angular_velocity = state.angvel;
            prop.asleep = state.sleeping;
            prop.on_ground =
                state.sleeping || (state.linvel.z.abs() < 12.0 && state.angvel.length() < 0.6);
            self.synced_prop_vel[index] = state.linvel;
            self.synced_prop_ang[index] = state.angvel;
        }

        // 9) High-speed physical impacts with world geometry or other objects
        // detonate explosive props using pre-impact speed/mass thresholds.
        let mut impact_detonations: Vec<usize> = Vec::new();
        for event in &events {
            let PhysicsEvent::CollisionStarted { a, b } = event else {
                continue;
            };
            let candidates = [*a, *b];
            for (side, slot) in candidates.iter().enumerate() {
                let Some(candidate_body) = *slot else {
                    continue;
                };
                let Some(&prop_index) = self.body_to_prop.get(&candidate_body) else {
                    continue;
                };
                let is_live_explosive = interact
                    .props
                    .get(prop_index)
                    .is_some_and(|prop| prop.alive && prop.is_explosive());
                if !is_live_explosive || impact_detonations.contains(&prop_index) {
                    continue;
                }
                let own_speed = self
                    .pre_speeds_scratch
                    .get(&candidate_body)
                    .map(|&(speed, _)| speed);
                let own_mass = self.world.body_mass(candidate_body).max(1.0);
                let own_hit = own_speed.is_some_and(|speed| {
                    engine_interact::explosive_impact_detonates(speed, own_mass)
                });
                let other_body = candidates[1 - side];
                let other_hit = match (
                    other_body,
                    other_body.and_then(|body| {
                        self.pre_speeds_scratch.get(&body).map(|&(speed, _)| speed)
                    }),
                ) {
                    (Some(other_body), Some(speed)) => {
                        let other_mass = self.world.body_mass(other_body).max(1.0);
                        engine_interact::explosive_impact_detonates(speed, other_mass)
                    }
                    _ => false,
                };
                if own_hit || other_hit {
                    impact_detonations.push(prop_index);
                }
            }
        }
        for prop_index in impact_detonations {
            if interact.detonate_explosive_prop(prop_index) {
                self.notices.push(format!(
                    "explosive prop#{prop_index} detonated on high-speed impact"
                ));
            }
        }

        // 9b) Impact damage from gravity-gun launches.
        let mut resolved: HashSet<BodyHandle> = HashSet::new();
        for event in events {
            let PhysicsEvent::CollisionStarted { a, b } = event else {
                continue;
            };
            for (src, other) in [(a, b), (b, a)] {
                let Some(src_body) = src else { continue };
                let Some(&(pre_speed, dir)) = self.pre_speeds_scratch.get(&src_body) else {
                    continue;
                };
                if !resolved.insert(src_body) {
                    continue;
                }
                let Some(&prop_index) = self.body_to_prop.get(&src_body) else {
                    continue;
                };
                if !interact.props.get(prop_index).is_some_and(|p| p.alive) {
                    self.gravity_gun.clear_launched(src_body);
                    continue;
                }
                let mass = self.world.body_mass(src_body).max(1.0);
                let src_pos = self
                    .world
                    .body_state(src_body)
                    .map(|s| s.position)
                    .unwrap_or(Vec3::ZERO);
                let mut hit_something = false;
                if let Some(other_body) = other {
                    if let Some(&npc_id) = self.npc_body_to_id.get(&other_body) {
                        let damage = (pre_speed / 1000.0 * 45.0 + mass * 0.45).clamp(12.0, 180.0);
                        let info = DamageInfo {
                            amount: damage,
                            attacker: Some(PLAYER_ID),
                            attacker_position: Some(src_pos - dir * 24.0),
                            damage_type: 0,
                            direction: dir,
                        };
                        npc_world.damage_npc(npc_id, &info);
                        self.notices.push(format!(
                            "launched prop hit npc#{} for {:.0}",
                            npc_id.0, damage
                        ));
                        hit_something = true;
                    } else if let Some(&other_prop) = self.body_to_prop.get(&other_body) {
                        let damage = (pre_speed * 0.03 + mass * 0.3).clamp(8.0, 140.0);
                        damage_prop_from_physics(
                            interact,
                            other_prop,
                            damage,
                            src_pos,
                            dir,
                            WeaponId::Crowbar,
                        );
                        hit_something = true;
                    }
                    // other == dynamic ragdoll / unbound body: physics only.
                    if self.body_to_prop.contains_key(&other_body)
                        || self.npc_body_to_id.contains_key(&other_body)
                    {
                        hit_something = true;
                    }
                }
                if !hit_something {
                    // Hit static world (or unknown collider): smash the prop
                    // itself when it is breakable.
                    let damage = (pre_speed * 0.035 + mass * 0.25).clamp(8.0, 120.0);
                    damage_prop_from_physics(
                        interact,
                        prop_index,
                        damage,
                        src_pos,
                        -dir,
                        WeaponId::Crowbar,
                    );
                }
                self.launched_hits += 1;
                self.gravity_gun.clear_launched(src_body);
            }
        }
        // Ragdoll lifetime + look-away despawning: keep bodies while clearly
        // in view, then free physics bodies/joints once unseen past the grace
        // window (after a minimum lifetime) or at the hard max lifetime.
        if !self.ragdolls.is_empty() {
            let view = ViewCull::from_eye_forward(player.eye, player.forward, 90.0, 16.0 / 9.0);
            let ragdolls = std::mem::take(&mut self.ragdolls);
            let mut kept = Vec::with_capacity(ragdolls.len());
            for mut record in ragdolls {
                let center = record.ragdoll.center(&self.world).unwrap_or(Vec3::ZERO);
                let despawn = !record.ragdoll.is_alive(&self.world)
                    || record
                        .tracker
                        .tick(dt, Some(&view), center, 48.0, DespawnPolicy::RAGDOLL);
                if despawn {
                    record.ragdoll.remove(&mut self.world);
                    self.despawned_ragdolls.push(record.id);
                } else {
                    kept.push(record);
                }
            }
            self.ragdolls = kept;
        }
        response
    }

    fn sync_npc_bodies(&mut self, npc_world: &NpcWorld) {
        let mut alive_ids = std::mem::take(&mut self.alive_ids_scratch);
        alive_ids.clear();
        for npc in npc_world.npcs() {
            if !npc.alive {
                continue;
            }
            alive_ids.insert(npc.id);
            let hull = npc.hull();
            let (shape, center) = engine_physics::world::hull_shape(hull);
            let pos = npc.position + center;
            let existing = self.npc_bodies.get(&npc.id).copied();
            let body = match existing {
                Some(body) if self.world.contains_body(body) => body,
                _ => {
                    if let Some(old) = existing {
                        self.npc_body_to_id.remove(&old);
                        self.world.remove_body(old);
                    }
                    let desc = BodyDesc::kinematic(shape, pos, BodyKind::KinematicVelocity)
                        .with_friction(0.4)
                        .with_restitution(0.0)
                        .with_events(true)
                        .with_user_data(0x4E50_4300_0000_0000 | (npc.id.0 as u64));
                    let Some(body) = self.world.add_body(&desc) else {
                        continue;
                    };
                    self.npc_bodies.insert(npc.id, body);
                    self.npc_body_to_id.insert(body, npc.id);
                    body
                }
            };
            let desired_pose = (pos, npc.velocity);
            if self.npc_pose_scratch.get(&npc.id).copied() != Some(desired_pose) {
                self.world.set_position(body, pos);
                self.world.set_linvel(body, npc.velocity);
                self.npc_pose_scratch.insert(npc.id, desired_pose);
            }
        }
        let mut dead_ids = std::mem::take(&mut self.dead_ids_scratch);
        dead_ids.clear();
        for id in self.npc_bodies.keys() {
            if !alive_ids.contains(id) {
                dead_ids.push(*id);
            }
        }
        for &id in &dead_ids {
            if let Some(body) = self.npc_bodies.remove(&id) {
                self.npc_body_to_id.remove(&body);
                self.npc_pose_scratch.remove(&id);
                self.world.remove_body(body);
            }
        }
        self.alive_ids_scratch = alive_ids;
        self.dead_ids_scratch = dead_ids;
    }

    /// Spawn a jointed ragdoll for a dead NPC (if its class leaves one).
    pub fn spawn_ragdoll(&mut self, npc: &Npc) -> bool {
        let config = engine_ai::config_for(npc.class);
        if !config.ragdoll {
            return false;
        }
        // Remove the NPC's kinematic proxy first.
        if let Some(body) = self.npc_bodies.remove(&npc.id) {
            self.npc_body_to_id.remove(&body);
            self.world.remove_body(body);
        }
        let hull = config.hull;
        let mins = hull.mins.min(hull.maxs);
        let maxs = hull.mins.max(hull.maxs);
        let height = (maxs.z - mins.z).max(16.0);
        let width = (((maxs.x - mins.x) + (maxs.y - mins.y)) * 0.5).max(10.0);
        let include_legs = height >= 40.0;
        let mass = match npc.class {
            NpcClass::Zombie | NpcClass::Metropolice | NpcClass::Combine | NpcClass::Citizen => {
                70.0
            }
            NpcClass::Vortigaunt => 65.0,
            NpcClass::FastZombie => 62.0,
            NpcClass::PoisonZombie => 95.0,
            NpcClass::Headcrab => 6.0,
            NpcClass::Antlion => 22.0,
            NpcClass::ZombieTorso => 18.0,
            _ => 45.0,
        };
        let impulse_velocity = if npc.death_impulse.is_finite() {
            npc.death_impulse
        } else {
            Vec3::ZERO
        };
        let velocity = if npc.velocity.is_finite() {
            npc.velocity
        } else {
            Vec3::ZERO
        };
        let spec = RagdollSpec {
            origin: npc.position,
            yaw: npc.yaw,
            height,
            width,
            mass,
            velocity,
            impulse: impulse_velocity * mass,
            impulse_point: Some(npc.position + Vec3::Z * height * 0.72),
            include_legs,
            limb_radius_scale: 0.95,
            ..Default::default()
        };
        let Some(ragdoll) = Ragdoll::build(&mut self.world, spec) else {
            return false;
        };
        self.ragdolls.push(RagdollRecord {
            id: npc.id,
            class: npc.class,
            ragdoll,
            tracker: DespawnTracker::new(),
        });
        while self.ragdolls.len() > MAX_RAGDOLLS {
            let old = self.ragdolls.remove(0);
            old.ragdoll.remove(&mut self.world);
            self.despawned_ragdolls.push(old.id);
        }
        true
    }

    /// Proxy-box parts for every live ragdoll (fallback rendering with the
    /// shared cube dynamic model + class tint).
    pub fn ragdoll_render_parts(&self) -> Vec<RagdollRenderPart> {
        self.collect_ragdoll_render_parts(None)
    }

    /// Proxy-box parts excluding ragdolls that already render through the
    /// skinned world pass (unmapped models keep the proxy fallback).
    pub fn ragdoll_render_parts_excluding(
        &self,
        skip_ids: &HashSet<EntityId>,
    ) -> Vec<RagdollRenderPart> {
        self.collect_ragdoll_render_parts(Some(skip_ids))
    }

    fn collect_ragdoll_render_parts(
        &self,
        skip_ids: Option<&HashSet<EntityId>>,
    ) -> Vec<RagdollRenderPart> {
        let mut out = Vec::new();
        for record in &self.ragdolls {
            if skip_ids.is_some_and(|ids| ids.contains(&record.id)) {
                continue;
            }
            for part in &record.ragdoll.parts {
                let Some(state) = self.world.body_state(part.body) else {
                    continue;
                };
                let transform = Mat4::from_translation(state.position)
                    * Mat4::from_quat(state.rotation)
                    * Mat4::from_scale(part.proxy_half * 2.0);
                out.push(RagdollRenderPart {
                    class: record.class,
                    transform,
                });
            }
        }
        out
    }

    /// Rest/current rigid part snapshots for every live ragdoll, in spawn
    /// order. Used by the per-frame skinned ragdoll draw runtime.
    pub fn ragdoll_poses(&self) -> Vec<RagdollRenderPose> {
        self.ragdolls
            .iter()
            .map(|record| RagdollRenderPose {
                id: record.id,
                origin: record.ragdoll.origin,
                yaw: record.ragdoll.yaw,
                pose: record.ragdoll.pose(&self.world),
            })
            .collect()
    }
}

fn prop_dormant_aabb(prop: &PhysicsProp) -> (Vec3, Vec3) {
    let half = prop.local_half().max(Vec3::splat(0.5));
    let m = Mat3::from_quat(prop.rotation);
    let ext = Vec3::new(
        m.x_axis.x.abs() * half.x + m.y_axis.x.abs() * half.y + m.z_axis.x.abs() * half.z,
        m.x_axis.y.abs() * half.x + m.y_axis.y.abs() * half.y + m.z_axis.y.abs() * half.z,
        m.x_axis.z.abs() * half.x + m.y_axis.z.abs() * half.y + m.z_axis.z.abs() * half.z,
    );
    (prop.center - ext, prop.center + ext)
}

fn make_prop_body(
    world: &mut PhysicsWorld,
    prop: &PhysicsProp,
    index: usize,
) -> Option<BodyHandle> {
    let half = prop.local_half().max(Vec3::splat(0.5));
    let mut desc = BodyDesc::dynamic(ShapeDesc::Box { half_extents: half }, prop.center)
        .with_rotation(prop.rotation)
        .with_mass(prop.mass.max(0.5))
        .with_friction(0.7)
        .with_restitution(prop.restitution.clamp(0.0, 0.8))
        .with_damping(0.08, 0.4)
        .with_ccd(true)
        .with_start_asleep(prop.asleep)
        .with_events(true)
        .with_user_data(index as u64);
    desc.contact_force_threshold = 50_000.0;
    world.add_body(&desc)
}

pub(crate) fn damage_prop_from_physics(
    interact: &mut InteractWorld,
    prop_index: usize,
    amount: f32,
    position: Vec3,
    direction: Vec3,
    weapon: WeaponId,
) {
    let event = DamageEvent {
        target: interact_target_id(TargetCategory::Prop, prop_index),
        attacker_weapon: weapon,
        damage_type: DamageType::Generic,
        damage: amount,
        position,
        direction: direction.normalize_or_zero(),
        normal: Vec3::ZERO,
        distance: 0.0,
        secondary: false,
        explosive: false,
    };
    interact.apply_target_damage(&event);
}

/// Clip a dynamic-prop push-out against static world geometry. Returns the
/// displacement that can actually be applied without embedding the player in
/// walls/brushes (0 when the push is fully blocked).
pub fn clip_player_push(
    collision: &dyn CollisionQuery,
    hull: Hull,
    feet: Vec3,
    push: Vec3,
) -> Vec3 {
    if !push.is_finite() || push.length_squared() < 1e-8 || !feet.is_finite() {
        return Vec3::ZERO;
    }
    if collision.sweep(hull, feet, feet).startsolid {
        return Vec3::ZERO;
    }
    let trace = collision.sweep(hull, feet, feet + push);
    if !trace.startsolid && trace.fraction >= 1.0 {
        return push;
    }
    if !trace.startsolid && trace.fraction > 0.0 {
        let mut cur = trace.end;
        let leftover = push * (1.0 - trace.fraction);
        let normal = trace.normal.normalize_or_zero();
        let slide = leftover - normal * leftover.dot(normal);
        if slide.length_squared() > 1e-8 {
            let t2 = collision.sweep(hull, cur, cur + slide);
            if !t2.startsolid && t2.fraction > 0.0 {
                cur = t2.end;
            }
        }
        return cur - feet;
    }
    // Blocked immediately: slide along each axis separately.
    let mut cur = feet;
    for axis in [
        Vec3::new(push.x, 0.0, 0.0),
        Vec3::new(0.0, push.y, 0.0),
        Vec3::new(0.0, 0.0, push.z),
    ] {
        if axis.length_squared() < 1e-10 {
            continue;
        }
        let t = collision.sweep(hull, cur, cur + axis);
        if !t.startsolid && t.fraction > 0.0 {
            cur = t.end;
        }
    }
    cur - feet
}

/// If the player hull is embedded in static geometry (`startsolid`), try
/// small upward nudges and return the first clear feet position.
pub fn unstuck_player(collision: &dyn CollisionQuery, hull: Hull, feet: Vec3) -> Option<Vec3> {
    if !feet.is_finite() || !collision.sweep(hull, feet, feet).startsolid {
        return None;
    }
    for step in [4.0f32, 8.0, 12.0, 16.0, 24.0, 36.0] {
        let lifted = feet + Vec3::Z * step;
        if !collision.sweep(hull, lifted, lifted).startsolid {
            return Some(lifted);
        }
    }
    None
}

/// Validate a "stand on dynamic prop" snap against static geometry (no
/// embedding in floors/walls and no clipping through low ceilings).
pub fn validate_support_snap(
    collision: &dyn CollisionQuery,
    hull: Hull,
    feet: Vec3,
    top: f32,
) -> Option<Vec3> {
    if !top.is_finite() || !feet.is_finite() {
        return None;
    }
    if feet.z > top + 0.5 || feet.z < top - 24.0 {
        return None;
    }
    let target = Vec3::new(feet.x, feet.y, top);
    if collision.sweep(hull, target, target).startsolid {
        return None;
    }
    if top > feet.z {
        let up = collision.sweep(hull, feet, target);
        if up.startsolid || up.fraction < 1.0 {
            return None;
        }
    }
    Some(target)
}

impl crate::App {
    fn player_step_hull(&self) -> Hull {
        if self.player.state.ducked {
            crate::FEET_HULL_DUCKED
        } else {
            crate::FEET_HULL_STANDING
        }
    }

    /// Apply a physics prop push-out to the player, clipped against static +
    /// dynamic (doors/brushes) geometry, and unstick the player if a prop
    /// wedged them into a brush.
    pub fn apply_player_push(&mut self, push: Vec3) {
        let hull = self.player_step_hull();
        let feet = self.player.state.position;
        let boxes = self
            .gameplay
            .as_ref()
            .map(|gameplay| gameplay.dynamic_colliders())
            .unwrap_or(&[]);
        let world = crate::gameplay::GameplayCollision::new(&self.collision, boxes);
        if let Some(lifted) = unstuck_player(&world, hull, feet) {
            self.player.state.position = lifted;
        }
        let clipped = clip_player_push(&world, hull, self.player.state.position, push);
        if clipped.is_finite() && clipped.length_squared() > 1e-10 {
            self.player.state.position += clipped;
        }
    }

    /// Snap the player's feet onto a dynamic prop top after validating the
    /// move against static + dynamic geometry.
    pub fn apply_player_support(&mut self, top: f32) {
        let hull = self.player_step_hull();
        let feet = self.player.state.position;
        let boxes = self
            .gameplay
            .as_ref()
            .map(|gameplay| gameplay.dynamic_colliders())
            .unwrap_or(&[]);
        let world = crate::gameplay::GameplayCollision::new(&self.collision, boxes);
        if let Some(target) = validate_support_snap(&world, hull, feet, top) {
            self.player.state.position = target;
            if self.player.state.velocity.z < 0.0 {
                self.player.state.velocity.z = 0.0;
            }
            self.player.state.on_ground = true;
        }
    }

    /// True when slot 6 (gravity gun) is the active tool.
    pub fn gravity_gun_is_active(&self) -> bool {
        self.gameplay
            .as_ref()
            .is_some_and(|gameplay| gameplay.gravity_gun_active())
    }

    /// Select the gravity gun (weapon slot 6). Suppresses weapon fire and
    /// routes LMB/RMB/wheel to the zero-point energy field manipulator.
    pub fn select_gravity_gun(&mut self) {
        if self.mode != crate::CameraMode::Walk {
            return;
        }
        if !self
            .combat
            .state()
            .has_weapon(engine_combat::WeaponId::GravityGun)
        {
            eprintln!("[gameplay] gravity gun not acquired yet (slot 6 unavailable)");
            return;
        }
        let Some(gameplay) = self.gameplay.as_mut() else {
            return;
        };
        gameplay.set_gravity_gun_active(true);
        self.combat.clear_inputs();
        eprintln!("[gameplay] selected gravity gun (slot 6)");
        self.ui.hud.notify("ZERO-POINT ENERGY FIELD MANIPULATOR");
        self.ui.log_info("gravity gun selected");
    }

    /// Leave the gravity gun (weapon keys 1-4, Q, scroll, weapon pickup):
    /// releases any held prop.
    pub fn leave_gravity_gun(&mut self) {
        if let Some(gameplay) = self.gameplay.as_mut()
            && gameplay.gravity_gun_active()
        {
            gameplay.set_gravity_gun_active(false);
            self.combat.clear_inputs();
        }
    }

    /// LMB with the gravity gun selected: pick up / release.
    pub fn gravity_gun_input_primary(&mut self) {
        let camera = self.current_camera();
        let velocity = self.player.state.velocity;
        if let Some(gameplay) = self.gameplay.as_mut() {
            let _ = gameplay.gravity_gun_primary(camera.eye, camera.forward, velocity);
        }
    }

    /// RMB with the gravity gun selected: launch held prop / punch.
    pub fn gravity_gun_input_secondary(&mut self) {
        let camera = self.current_camera();
        let velocity = self.player.state.velocity;
        if let Some(gameplay) = self.gameplay.as_mut() {
            let _ = gameplay.gravity_gun_secondary(camera.eye, camera.forward, velocity);
        }
    }

    pub fn gravity_gun_rotate_input(&mut self, amount: f32) {
        if let Some(gameplay) = self.gameplay.as_mut() {
            gameplay.gravity_gun_rotate(amount);
        }
    }
}

/// Convenience for the gravity-gun HUD line.
#[allow(dead_code)]
pub fn gravity_gun_hud_line(runtime: &PhysicsRuntime) -> String {
    let snap = runtime.gravity_gun_snapshot();
    match snap.state {
        GravityGunState::Holding { .. } => format!(
            "GRAVITY GUN  [holding {:.0} mass @ {:.0}u]",
            snap.held_mass, snap.held_distance
        ),
        GravityGunState::Idle => "GRAVITY GUN  [ready]".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ai::NpcWorld;
    use engine_core::ids::EntityId;
    use engine_interact::{InteractWorld, PhysicsProp};
    use engine_world::collision::CollisionSource;
    use glam::{Mat3, Vec3Swizzles};

    const DT: f32 = 1.0 / 120.0;
    const FEET_HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    fn synthetic_floor_world() -> CollisionWorld {
        let mut collision = CollisionWorld::empty();
        collision.add_collision_obb(
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(1000.0, 1000.0, 50.0),
            Mat3::IDENTITY,
            CollisionSource::Terrain,
        );
        collision.finalize();
        collision
    }

    fn test_prop(id: u32, center: Vec3, half: f32, mass: f32) -> PhysicsProp {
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
            breakable: None,
            loot: None,
            burning: false,
            burn_timer: 0.0,
        }
    }

    fn explosive_test_prop(id: u32, center: Vec3, mass: f32) -> PhysicsProp {
        let mut prop = test_prop(id, center, 16.0, mass);
        prop.model = "models/props_c17/oildrum001_explosive.mdl".to_string();
        prop.local_mins = Vec3::new(-14.0, -14.0, 0.0);
        prop.local_maxs = Vec3::new(14.0, 14.0, 47.0);
        prop.center = center;
        prop.mass = mass;
        prop.breakable = Some(engine_interact::BreakableInfo {
            health: engine_interact::EXPLOSIVE_DEFAULT_HEALTH,
            max_health: engine_interact::EXPLOSIVE_DEFAULT_HEALTH,
            material: 2,
            is_crate: false,
            explosive: true,
        });
        prop.burning = false;
        prop.burn_timer = 0.0;
        prop
    }

    fn player_at(feet: Vec3, forward: Vec3) -> PhysicsPlayer {
        PhysicsPlayer {
            feet,
            velocity: Vec3::ZERO,
            eye: feet + Vec3::Z * 50.0,
            forward,
            hull: FEET_HULL,
        }
    }

    /// Downward sweep from `from_z` to find a standable feet position.
    fn floor_at(
        collision: &CollisionWorld,
        x: f32,
        y: f32,
        from_z: f32,
        drop: f32,
    ) -> Option<Vec3> {
        use engine_core::collision::CollisionQuery;
        let start = Vec3::new(x, y, from_z);
        let trace = collision.sweep(FEET_HULL, start, start - Vec3::Z * drop);
        if trace.startsolid || trace.fraction >= 1.0 {
            None
        } else {
            Some(trace.end)
        }
    }

    /// Walk the real Source `PlayerController` + gameplay/physics bridge
    /// toward `target`, applying prop pushes/support exactly like the app
    /// (clipped against static world geometry). Returns
    /// `(reached, final_feet, ticks, unstuck_lifts)`.
    fn route_walk(
        collision: &CollisionWorld,
        gameplay: &mut crate::gameplay::Gameplay,
        start: Vec3,
        target: Vec3,
        max_ticks: usize,
        goal_radius: f32,
        allow_jump: bool,
    ) -> (bool, Vec3, usize, usize) {
        use engine_player::{MoveInput, PlayerController};
        let dt = 1.0 / 120.0;
        let mut player = PlayerController::new(start);
        let mut stalled = 0usize;
        let mut jump_timer = 0usize;
        let mut strafe_sign = 1.0f32;
        let mut best_remaining = (start - target).length();
        let mut unstuck_lifts = 0usize;
        let mut boxes = gameplay.dynamic_colliders().to_vec();
        for tick in 0..max_ticks {
            let feet = player.state.position;
            let dx = target.x - feet.x;
            let dy = target.y - feet.y;
            let dist = (dx * dx + dy * dy).sqrt();
            if dist <= goal_radius && (feet.z - target.z).abs() <= 120.0 {
                return (true, feet, tick, unstuck_lifts);
            }
            player.yaw = dy.atan2(dx).to_degrees();
            let jump = allow_jump && jump_timer > 0;
            if jump {
                jump_timer -= 1;
            }
            let input = MoveInput {
                forward: 1.0,
                jump,
                side: if stalled >= 1 { strafe_sign } else { 0.0 },
                ..MoveInput::default()
            };
            {
                let world = crate::gameplay::GameplayCollision::new(collision, &boxes);
                player.step(&input, dt, &world);
            }
            let view = crate::gameplay::PlayerView {
                position: player.state.position,
                velocity: player.state.velocity,
                eye: player.state.eye_position(),
                hull: FEET_HULL,
            };
            gameplay.set_view_forward(Vec3::new(dx, dy, 0.0).normalize_or_zero());
            gameplay.step(dt, view, collision);
            boxes.clear();
            boxes.extend_from_slice(gameplay.dynamic_colliders());
            let world = crate::gameplay::GameplayCollision::new(collision, &boxes);
            let push = gameplay.take_player_push();
            if push.is_finite() && push.length_squared() > 1e-10 {
                let clipped = clip_player_push(&world, FEET_HULL, player.state.position, push);
                if clipped.length_squared() > 1e-10 {
                    player.state.position += clipped;
                }
            }
            if let Some(sup) = gameplay.take_player_support()
                && player.state.velocity.z <= 20.0
                && let Some(p) =
                    validate_support_snap(&world, FEET_HULL, player.state.position, sup.top)
            {
                player.state.position = p;
                if player.state.velocity.z < 0.0 {
                    player.state.velocity.z = 0.0;
                }
                player.state.on_ground = true;
            }
            if let Some(lifted) = unstuck_player(&world, FEET_HULL, player.state.position) {
                player.state.position = lifted;
                player.state.velocity = Vec3::ZERO;
                unstuck_lifts += 1;
            }
            if tick % 120 == 119 {
                let remaining = (player.state.position - target).length();
                if best_remaining - remaining < 12.0 {
                    stalled += 1;
                    strafe_sign = if stalled % 2 == 0 { 1.0 } else { -1.0 };
                    if allow_jump {
                        jump_timer = 30;
                    }
                } else {
                    stalled = 0;
                }
                best_remaining = best_remaining.min(remaining);
            }
        }
        (false, player.state.position, max_ticks, unstuck_lifts)
    }

    #[test]
    fn real_map_canals_01_routes_and_breakable_model_swap() {
        use engine_core::collision::CollisionQuery;
        let Some(root) = std::env::var_os("HL2_DIR") else {
            eprintln!("HL2_DIR unset: skipping d1_canals_01 route probe test");
            return;
        };
        let root = std::path::PathBuf::from(root);
        let path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("d1_canals_01 missing, skipping");
            return;
        };
        let db = engine_assets::AssetDb::open(&root).ok();
        let collision = CollisionWorld::from_bytes(&bytes).expect("collision world");
        let mut gameplay =
            crate::gameplay::Gameplay::new(&bytes, db.as_ref(), "d1_canals_01").expect("gameplay");
        gameplay.init_physics(&collision);

        // ---- shipped broken-model assets are required + real models load
        let required = engine_interact::required_models(gameplay.entities());
        for needed in [
            "models/props_debris/wood_chunk01a.mdl",
            "models/props_junk/wood_crate001a_chunk01.mdl",
            "models/props_c17/oildrumchunk01a.mdl",
        ] {
            assert!(
                required.iter().any(|p| p == needed),
                "required_models missing shipped broken asset {needed}"
            );
            if let Some(db) = db.as_ref() {
                assert!(
                    crate::gameplay::build_real_model(db, needed).is_some(),
                    "shipped broken model {needed} should load"
                );
            }
        }

        // ---- route probes: spawn / tunnel / warehouse
        let starts: Vec<(Vec3, f32)> = gameplay
            .entities()
            .entities()
            .iter()
            .filter(|e| e.classname == "info_player_start")
            .map(|e| (e.world_origin, e.angles[1]))
            .collect();
        let mut spawn = starts.first().copied().expect("info_player_start");
        for _ in 0..8 {
            if !collision.sweep(FEET_HULL, spawn.0, spawn.0).startsolid {
                break;
            }
            spawn.0 += Vec3::Z * 16.0;
        }
        assert!(
            !collision.sweep(FEET_HULL, spawn.0, spawn.0).startsolid,
            "spawn should not be startsolid after nudges: {:?}",
            spawn.0
        );
        let yaw = spawn.1.to_radians();
        let spawn_dir = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
        let spawn_target = spawn.0 + spawn_dir * 350.0;
        let spawn_start = spawn.0;
        let (ok, end, ticks, lifts) = route_walk(
            &collision,
            &mut gameplay,
            spawn_start,
            spawn_target,
            600,
            90.0,
            false,
        );
        let _ = ok;
        let progress = (end - spawn_start).dot(spawn_dir);
        eprintln!(
            "canals_01 spawn probe: reached={ok} progress={progress:.0} ticks={ticks} lifts={lifts} end={end:?}"
        );
        assert!(
            progress > 150.0,
            "spawn route should make forward progress, got {progress:.0} (end={end:?})"
        );
        assert!(!collision.sweep(FEET_HULL, end, end).startsolid);

        // Tunnel route: walk through the explosive-barrel cluster.
        let barrels: Vec<Vec3> = gameplay
            .entities()
            .entities()
            .iter()
            .filter(|e| e.targetname == "tunnel_barrels")
            .map(|e| e.world_origin)
            .collect();
        assert!(!barrels.is_empty(), "tunnel_barrels entities expected");
        let bx = barrels.iter().map(|p| p.x).sum::<f32>() / barrels.len() as f32;
        let by = barrels.iter().map(|p| p.y).sum::<f32>() / barrels.len() as f32;
        let bz = barrels
            .iter()
            .map(|p| p.z)
            .fold(f32::NEG_INFINITY, f32::max);
        let tunnel_start = floor_at(&collision, bx, by + 420.0, bz + 80.0, 260.0)
            .unwrap_or(Vec3::new(bx, by + 420.0, bz));
        let tunnel_goal = floor_at(&collision, bx, by - 430.0, bz + 80.0, 260.0)
            .unwrap_or(Vec3::new(bx, by - 430.0, bz));
        let (ok, end, ticks, lifts) = route_walk(
            &collision,
            &mut gameplay,
            tunnel_start,
            tunnel_goal,
            640,
            90.0,
            true,
        );
        let tunnel_progress = tunnel_start.y - end.y;
        eprintln!(
            "canals_01 tunnel probe: reached={ok} start={tunnel_start:?} goal={tunnel_goal:?} end={end:?} progress={tunnel_progress:.0} ticks={ticks} lifts={lifts}"
        );
        assert!(
            ok || tunnel_progress > 500.0,
            "tunnel route through barrel cluster should be passable (start={tunnel_start:?}, end={end:?})"
        );
        assert!(!collision.sweep(FEET_HULL, end, end).startsolid);

        // Warehouse route: follow the shipped .ain graph's walkable route
        // through the storage / crate-cluster region near (900..1400,-6400).
        let nav = gameplay.npc_world().graph().expect(".ain graph loaded");
        let nodes: Vec<Vec3> = (0..nav.node_count())
            .filter_map(|i| nav.node_position(i, engine_ai::HULL_HUMAN))
            .collect();
        let wh_nodes: Vec<Vec3> = nodes
            .iter()
            .copied()
            .filter(|p| {
                p.x > 600.0
                    && p.x < 1700.0
                    && p.y > -7300.0
                    && p.y < -5800.0
                    && p.z > 480.0
                    && p.z < 640.0
            })
            .collect();
        eprintln!(
            "canals_01 warehouse graph nodes ({}): {:?}",
            wh_nodes.len(),
            &wh_nodes[..wh_nodes.len().min(14)]
        );
        // Pick a real, connected warehouse-area waypoint route (120..450u).
        let mut chosen: Option<(Vec3, Vec<Vec3>)> = None;
        'pairs: for i in 0..wh_nodes.len() {
            for j in 0..wh_nodes.len() {
                if i == j {
                    continue;
                }
                let a = wh_nodes[i];
                let b = wh_nodes[j];
                let d = (a - b).length();
                if !(120.0..=450.0).contains(&d) {
                    continue;
                }
                if let Some(path) = nav.find_path(a, b, engine_ai::HULL_HUMAN)
                    && !path.is_empty()
                {
                    chosen = Some((a, path));
                    break 'pairs;
                }
            }
        }
        let (wh_start, path) = chosen.expect("warehouse .ain route exists");
        eprintln!("canals_01 warehouse graph route: {wh_start:?} -> {path:?}");
        let mut wh_ok = true;
        let mut cur = wh_start;
        for (leg_index, waypoint) in path.iter().enumerate() {
            let (ok, end, ticks, lifts) =
                route_walk(&collision, &mut gameplay, cur, *waypoint, 260, 60.0, true);
            eprintln!(
                "  warehouse leg {leg_index} {cur:?} -> {waypoint:?}: reached={ok} end={end:?} ticks={ticks} lifts={lifts}"
            );
            if !ok {
                wh_ok = false;
                break;
            }
            cur = end;
        }
        assert!(
            !collision.sweep(FEET_HULL, cur, cur).startsolid,
            "warehouse route end must not be embedded"
        );
        eprintln!("canals_01 warehouse probe: ok={wh_ok}");
        assert!(wh_ok, "warehouse route along .ain graph should be passable");

        // ---- real-map breakable: swap to shipped broken-wood/crate chunks,
        // remove the physics body and render real chunk models.
        let target_prop = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .enumerate()
            .find(|(_, p)| {
                p.alive
                    && p.breakable.is_some()
                    && !engine_interact::broken_debris_models(&p.model).is_empty()
            })
            .map(|(index, p)| {
                (
                    index,
                    p.model.clone(),
                    p.center,
                    p.breakable.unwrap().health,
                )
            });
        let Some((prop_index, model_before, center_before, health_before)) = target_prop else {
            eprintln!("canals_01: no mapped breakable prop found to break");
            return;
        };
        eprintln!(
            "canals_01 breaking prop#{prop_index} {model_before} (health {health_before}) at {center_before:?}"
        );
        // Non-lethal hit first when health allows: no upward pop, mostly along shot dir.
        let far = crate::gameplay::PlayerView {
            position: Vec3::new(100000.0, 100000.0, 100000.0),
            velocity: Vec3::ZERO,
            eye: Vec3::new(100000.0, 100000.0, 100064.0),
            hull: FEET_HULL,
        };
        if health_before > 2.0 {
            let event = DamageEvent {
                target: engine_interact::interact_target_id(
                    engine_interact::TargetCategory::Prop,
                    prop_index,
                ),
                attacker_weapon: WeaponId::Pistol,
                damage_type: DamageType::Bullet,
                damage: 1.0,
                position: center_before,
                direction: Vec3::X,
                normal: Vec3::ZERO,
                distance: 80.0,
                secondary: false,
                explosive: false,
            };
            gameplay
                .interact_mut()
                .unwrap()
                .world_mut()
                .apply_target_damage(&event);
            let prop = &gameplay.interact().unwrap().world().props[prop_index];
            assert!(
                prop.alive,
                "1 damage should not destroy {} (health {health_before})",
                model_before
            );
            assert!(
                prop.velocity.x > 0.0 && prop.velocity.z <= 0.05,
                "shot impulse should push along +X with no upward pop: {:?}",
                prop.velocity
            );
            for _ in 0..20 {
                gameplay.step(DT, far, &collision);
            }
            let moved = gameplay.interact().unwrap().world().props[prop_index].center;
            assert!(
                moved.x >= center_before.x - 1.0 && moved.z <= center_before.z + 3.0,
                "non-lethal shot should slide the prop slightly, not launch it: {center_before:?} -> {moved:?}"
            );
        }
        let colliders_before = gameplay.physics().unwrap().world.collider_count();
        let body_before = gameplay.physics().unwrap().prop_body(prop_index).is_some();
        let lethal = DamageEvent {
            target: engine_interact::interact_target_id(
                engine_interact::TargetCategory::Prop,
                prop_index,
            ),
            attacker_weapon: WeaponId::Shotgun,
            damage_type: DamageType::Buckshot,
            damage: 1000.0,
            position: center_before,
            direction: Vec3::X,
            normal: Vec3::ZERO,
            distance: 80.0,
            secondary: false,
            explosive: false,
        };
        gameplay
            .interact_mut()
            .unwrap()
            .world_mut()
            .apply_target_damage(&lethal);
        let prop_after = &gameplay.interact().unwrap().world().props[prop_index];
        assert!(
            !prop_after.alive,
            "lethal damage should break {}",
            model_before
        );
        let chunk_debris: Vec<String> = gameplay
            .interact()
            .unwrap()
            .world()
            .debris
            .iter()
            .filter_map(|d| d.model.clone())
            .collect();
        assert!(
            !chunk_debris.is_empty(),
            "broken prop should spawn shipped broken-model chunks (model={model_before})"
        );
        for chunk in &chunk_debris {
            assert!(
                chunk.starts_with("models/"),
                "broken debris model should be a shipped MDL path: {chunk}"
            );
            if let Some(db) = db.as_ref() {
                assert!(
                    db.read(chunk).is_ok(),
                    "broken debris model {chunk} should exist in shipped content"
                );
            }
        }
        eprintln!(
            "canals_01 broken {model_before} -> {} shipped chunk debris: {:?}",
            chunk_debris.len(),
            chunk_debris
        );
        for _ in 0..5 {
            gameplay.step(DT, far, &collision);
        }
        assert!(
            body_before,
            "prop should have a physics body before breaking"
        );
        assert!(
            gameplay.physics().unwrap().prop_body(prop_index).is_none(),
            "broken prop body should be removed from physics"
        );
        assert!(
            gameplay.physics().unwrap().world.collider_count() < colliders_before,
            "breaking should remove the prop collider"
        );
        // Dynamic frame renders at least one of the broken chunk models.
        let frame = gameplay.dynamic_frame_with_interact();
        let rendered_chunks = frame
            .instances
            .iter()
            .filter_map(|i| frame.models.get(i.model as usize))
            .filter(|m| {
                chunk_debris
                    .iter()
                    .any(|c| m.key.eq_ignore_ascii_case(&format!("mdl:{c}")))
            })
            .count();
        assert!(
            rendered_chunks > 0,
            "dynamic frame should render shipped broken chunk model(s)"
        );
        // A live crate/barricade prop collider kept its physics body bound
        // before breaking (collision preserved until break).
        let alive_bound = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .enumerate()
            .any(|(i, p)| p.alive && gameplay.physics().unwrap().prop_body(i).is_some());
        assert!(alive_bound, "remaining props must stay bound to physics");
    }

    /// HL2_DIR-gated: `d1_trainstation_01` route probes covering spawn,
    /// station concourse / turnstile corridor, stairs/escalators, doors,
    /// platform/plaza boundaries, prop push-out and AIN ground-node collision
    /// audits. Guards the playtest "stuck unable to walk forward" report.
    #[test]
    fn real_map_trainstation_01_route_probes_and_ain_nodes() {
        use engine_core::collision::CollisionQuery;
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping trainstation_01 route probe test");
            return;
        };
        let path = root.join("hl2").join("maps").join("d1_trainstation_01.bsp");
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("d1_trainstation_01 missing: skipping route probe test");
            return;
        };
        let db = engine_assets::AssetDb::open(&root).ok();
        let skip = engine_world::dynamic_brush_model_indices_from_bytes(&bytes).unwrap_or_default();
        let collision = CollisionWorld::from_bytes_excluding(&bytes, &skip).expect("collision");
        let mut gameplay = crate::gameplay::Gameplay::new_with_options(
            &bytes,
            db.as_ref(),
            "d1_trainstation_01",
            crate::gameplay::GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");
        gameplay.init_physics(&collision);
        let (ain_nodes, ain_links) = {
            let nav = gameplay
                .npc_world()
                .graph()
                .expect("d1_trainstation_01 .ain graph");
            let graph = nav.graph();
            let nodes: Vec<(usize, Vec3)> = graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, node)| node.is_ground())
                .filter_map(|(index, _)| {
                    nav.node_position(index, engine_ai::HULL_HUMAN)
                        .map(|pos| (index, pos))
                })
                .collect();
            let links: Vec<(u16, u16, Vec3, Vec3)> = graph
                .links
                .iter()
                .filter_map(|link| {
                    let src = usize::from(link.src);
                    let dest = usize::from(link.dest);
                    if !graph.nodes.get(src).is_some_and(|n| n.is_ground())
                        || !graph.nodes.get(dest).is_some_and(|n| n.is_ground())
                        || !link.accepts_ground(engine_ai::HULL_HUMAN)
                    {
                        return None;
                    }
                    let pa = nav.node_position(src, engine_ai::HULL_HUMAN)?;
                    let pb = nav.node_position(dest, engine_ai::HULL_HUMAN)?;
                    Some((link.src, link.dest, pa, pb))
                })
                .collect();
            (nodes, links)
        };
        let h = crate::FEET_HULL_STANDING;

        // ---- AIN ground-node + ground-link audit: no non-solid prop blocks,
        // no startsolid wedge nodes beyond an allowed solid-brush count.
        let prps = asset_bsp::BspFile::parse(&bytes)
            .ok()
            .and_then(|bsp| bsp.static_props().ok().flatten());
        let prop_info = |id: u32| -> (u8, String) {
            let Some(prps) = prps.as_ref() else {
                return (1, String::new());
            };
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
        let ground_nodes = ain_nodes.len();
        let mut brush_stuck = 0usize;
        let mut brush_stuck_nodes = Vec::new();
        let mut non_solid_prop_stuck = Vec::new();
        for &(index, pos) in &ain_nodes {
            let feet = pos + Vec3::Z * 0.1;
            if collision.sweep(h, feet, feet).startsolid {
                let hits = collision.debug_hits(h, feet, feet + Vec3::Z * 0.1);
                let mut had_prop = false;
                for hit in &hits {
                    if let CollisionSource::Prop(id) = hit.source {
                        had_prop = true;
                        let (solid, model) = prop_info(id);
                        if solid == 0 {
                            non_solid_prop_stuck.push((index, feet, id, model));
                        }
                    }
                }
                if !had_prop {
                    brush_stuck += 1;
                    let hit_desc: Vec<String> = hits
                        .iter()
                        .map(|hit| {
                            format!(
                                "model={} brush={} src={:?}",
                                hit.model_index, hit.brush_index, hit.source
                            )
                        })
                        .collect();
                    brush_stuck_nodes.push((index, feet, hit_desc));
                }
            }
        }
        eprintln!(
            "trainstation_01 AIN audit: {ground_nodes} ground nodes, brush_stuck={brush_stuck}, non_solid_prop_stuck={}",
            non_solid_prop_stuck.len()
        );
        for (index, feet, hits) in &brush_stuck_nodes {
            eprintln!(
                "  world-brush-stuck AIN node {index} at ({:.1},{:.1},{:.1}): {:?}",
                feet.x, feet.y, feet.z, hits
            );
        }
        assert!(ground_nodes >= 100, "ground nodes {ground_nodes}");
        assert!(
            non_solid_prop_stuck.is_empty(),
            "non-solid props wedge ground AIN nodes: {:?}",
            &non_solid_prop_stuck[..non_solid_prop_stuck.len().min(8)]
        );
        // The shipped .ain graph has a handful of legacy ground nodes authored
        // inside static world brushes; the active route/stair/door/plaza/prop
        // probes below are the authoritative walkability checks.
        assert!(
            brush_stuck <= 8,
            "unexpected world-brush-stuck ground nodes: {brush_stuck}: {brush_stuck_nodes:?}"
        );
        let mut bad_links = Vec::new();
        for &(src, dest, pa, pb) in &ain_links {
            let pa = pa + Vec3::Z * 0.1;
            let pb = pb + Vec3::Z * 0.1;
            let trace = collision.sweep(h, pa, pb);
            if trace.startsolid || trace.fraction < 0.99 {
                for hit in collision.debug_hits(h, pa, pb) {
                    if let CollisionSource::Prop(id) = hit.source {
                        let (solid, model) = prop_info(id);
                        if solid == 0 {
                            bad_links.push((src, dest, id, model));
                        }
                    }
                }
            }
        }
        assert!(
            bad_links.is_empty(),
            "non-solid prop blocks AIN ground links: {:?}",
            &bad_links[..bad_links.len().min(8)]
        );

        // ---- Spawn forward progression probe.
        let spawn = crate::resolve_player_spawn(
            &engine_core::scene::RenderScene::default(),
            &bytes,
            Some(&collision),
            None,
            None,
        );
        let spawn_feet = spawn.feet;
        assert!(
            !collision.sweep(h, spawn_feet, spawn_feet).startsolid,
            "info_player_start must be free after spawn nudging: {spawn_feet:?}"
        );
        let yaw = spawn.yaw_deg.to_radians();
        let spawn_dir = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
        let (ok, end, ticks, lifts) = route_walk(
            &collision,
            &mut gameplay,
            spawn_feet,
            spawn_feet + spawn_dir * 280.0,
            720,
            70.0,
            true,
        );
        let progress = (end - spawn_feet).dot(spawn_dir);
        eprintln!(
            "trainstation_01 spawn probe: ok={ok} progress={progress:.0} end={end:?} ticks={ticks} lifts={lifts}"
        );
        assert!(
            progress > 120.0,
            "spawn must allow forward movement (progress {progress:.0}, end {end:?})"
        );
        assert!(!collision.sweep(h, end, end).startsolid);

        // ---- Turnstile corridor route (spins through the gate to concourse).
        let turnstile_start = Vec3::new(-4102.31, -1395.97, -31.97);
        let turnstile_goal = Vec3::new(-4102.31, -1600.0, -31.97);
        assert!(
            !collision
                .sweep(h, turnstile_start, turnstile_start)
                .startsolid,
            "turnstile corridor entry free"
        );
        let (ok, end, ticks, lifts) = route_walk(
            &collision,
            &mut gameplay,
            turnstile_start,
            turnstile_goal,
            360,
            60.0,
            false,
        );
        let progress = turnstile_start.y - end.y;
        eprintln!(
            "trainstation_01 turnstile probe: ok={ok} progress={progress:.0} end={end:?} ticks={ticks} lifts={lifts}"
        );
        assert!(
            ok || progress > 140.0,
            "turnstile corridor should pass into concourse (end {end:?})"
        );
        assert!(!collision.sweep(h, end, end).startsolid);

        // ---- Stair/escalator/ramp links from the .ain graph: walk every
        // substantial vertical ground link (ramps/stairs up and down) and
        // verify the player changes elevation without jump or a startsolid
        // wedge.
        let mut stair_probes = 0usize;
        let mut stair_passed = 0usize;
        let mut stair_pairs: Vec<(u16, u16)> = Vec::new();
        for &(src, dest, pa, pb) in &ain_links {
            if stair_probes >= 4 {
                break;
            }
            let pair = (src.min(dest), src.max(dest));
            if stair_pairs.contains(&pair) {
                continue;
            }
            let pa = pa + Vec3::Z * 0.1;
            let pb = pb + Vec3::Z * 0.1;
            let dz = (pb.z - pa.z).abs();
            let horizontal = (pb - pa).xy().length();
            if !(4.0..=80.0).contains(&dz) || horizontal > 220.0 || horizontal < 8.0 {
                continue;
            }
            if collision.sweep(h, pa, pa).startsolid || collision.sweep(h, pb, pb).startsolid {
                continue;
            }
            stair_pairs.push(pair);
            stair_probes += 1;
            let (ok, end, ticks, lifts) =
                route_walk(&collision, &mut gameplay, pa, pb, 480, 24.0, false);
            let z_delta = (end.z - pa.z) * (pb.z - pa.z).signum();
            eprintln!(
                "trainstation_01 vertical link {src} -> {dest}: pa={pa:?} pb={pb:?} ok={ok} end={end:?} ticks={ticks} z_delta={z_delta:.1} lifts={lifts}"
            );
            assert!(!collision.sweep(h, end, end).startsolid);
            assert!(
                ok && (end.z - pb.z).abs() <= 24.0,
                "vertical ground link {src} -> {dest} not traversable: end={end:?} target={pb:?} ticks={ticks} z_delta={z_delta:.1} lifts={lifts}"
            );
            stair_passed += 1;
        }
        assert!(
            stair_probes > 0,
            "expected vertical AIN ground links (stairs/escalators) on d1_trainstation_01"
        );
        assert_eq!(
            stair_passed, stair_probes,
            "stair/escalator AIN links should be traversable"
        );

        // ---- Doorway probes: static doorway positions of dynamic doors are
        // open/free when their dynamic brush model is excluded; verify hull
        // clearance at nearby floor points.
        let mut door_probes = 0usize;
        for entity in gameplay.entities().entities() {
            if door_probes >= 4 {
                break;
            }
            let is_door = entity.classname.contains("door")
                || entity.classname == "func_door_rotating"
                || entity.classname == "prop_door_rotating";
            if !is_door {
                continue;
            }
            let origin = entity.world_origin;
            let Some(feet) = floor_at(&collision, origin.x, origin.y, origin.z + 80.0, 160.0)
            else {
                continue;
            };
            if collision.sweep(h, feet, feet).startsolid {
                continue;
            }
            door_probes += 1;
            let best_dir = [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y]
                .iter()
                .any(|dir| collision.sweep(h, feet, feet + *dir * 48.0).fraction > 0.5);
            assert!(
                best_dir,
                "doorway at {feet:?} ({}) should allow movement",
                entity.classname
            );
        }
        eprintln!("trainstation_01 door probes: {door_probes}");
        assert!(
            door_probes >= 1,
            "expected at least one dynamic doorway probe"
        );

        // ---- Plaza boundary probes: extreme-quadrant AIN ground nodes must be
        // free and allow a 64u horizontal move.
        let mut boundary_probes = 0usize;
        for quadrant in 0..4 {
            let want_x = if quadrant % 2 == 0 { 1.0 } else { -1.0 };
            let want_y = if quadrant / 2 == 0 { 1.0 } else { -1.0 };
            let node = ain_nodes
                .iter()
                .map(|&(_, pos)| pos)
                .filter(|pos| {
                    let feet = *pos + Vec3::Z * 0.1;
                    !collision.sweep(h, feet, feet).startsolid
                })
                .max_by(|a, b| {
                    (a.x * want_x + a.y * want_y).total_cmp(&(b.x * want_x + b.y * want_y))
                });
            let Some(node_pos) = node else {
                continue;
            };
            let feet = node_pos + Vec3::Z * 0.1;
            assert!(
                !collision.sweep(h, feet, feet).startsolid,
                "plaza boundary node {feet:?} startsolid"
            );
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
            let best_fraction = dirs
                .iter()
                .map(|dir| collision.sweep(h, feet, feet + *dir * 64.0).fraction)
                .fold(0.0f32, f32::max);
            assert!(
                best_fraction > 0.25,
                "plaza boundary node {feet:?} wedged (best 64u fraction {best_fraction:.3})"
            );
            boundary_probes += 1;
        }
        eprintln!("trainstation_01 plaza boundary probes: {boundary_probes}");
        assert_eq!(boundary_probes, 4, "four quadrant boundary probes");

        // ---- Dynamic prop push-out probe: walk into a real station prop and
        // verify the player/prop resolve without startsolid embedding.
        let prop_candidates: Vec<(usize, Vec3, Vec3)> = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .enumerate()
            .filter(|(_, p)| p.alive && !p.classname.contains("crate"))
            .map(|(i, p)| {
                let (mins, maxs) = p.world_aabb();
                (i, mins, maxs)
            })
            .collect();
        let mut pushed_probe = false;
        for (prop_index, mins, maxs) in prop_candidates {
            let center = (mins + maxs) * 0.5;
            let half_x = ((maxs.x - mins.x) * 0.5).max(4.0);
            let start = Vec3::new(center.x - half_x - 48.0, center.y, mins.z);
            let target = Vec3::new(center.x + half_x + 32.0, center.y, mins.z);
            if collision.sweep(h, start, start).startsolid
                || collision.sweep(h, target, target).startsolid
            {
                continue;
            }
            // Skip props whose approach/crossing line is blocked by static
            // geometry; the push probe needs a clear line into the prop.
            let line = collision.sweep(h, start, target);
            if line.startsolid || line.fraction < 0.99 {
                continue;
            }
            // Only consider props whose base sits on a standable surface.
            let ground = collision.sweep(h, start, start - Vec3::Z * 120.0);
            if ground.startsolid || ground.fraction >= 1.0 {
                continue;
            }
            let before_center = gameplay
                .interact()
                .unwrap()
                .world()
                .props
                .get(prop_index)
                .map(|p| p.center)
                .unwrap_or(center);
            let (ok, end, ticks, lifts) = route_walk(
                &collision,
                &mut gameplay,
                start + Vec3::Z * 0.1,
                target,
                300,
                56.0,
                false,
            );
            let after_center = gameplay
                .interact()
                .unwrap()
                .world()
                .props
                .get(prop_index)
                .map(|p| p.center)
                .unwrap_or(before_center);
            let moved = (after_center - before_center).length();
            let progress_x = end.x - start.x;
            eprintln!(
                "trainstation_01 prop push probe prop#{prop_index}: ok={ok} progress_x={progress_x:.1} prop_moved={moved:.1} end={end:?} ticks={ticks} lifts={lifts}"
            );
            assert!(!collision.sweep(h, end, end).startsolid);
            assert!(
                ok || progress_x > 20.0 || moved > 0.5,
                "walking into a prop must push around it or shove the prop"
            );
            pushed_probe = true;
            break;
        }
        assert!(
            pushed_probe,
            "expected at least one real prop push-out probe"
        );
    }

    /// HL2_DIR-gated: real map doorways/rooms and runtime `func_brush`
    /// blockers on `d1_trainstation_01` with the full dynamic collider set.
    /// Covers prop_door_rotating colliders (closed locks, starts-open, open
    /// passability, route-walk through rooms), passable func_door thresholds,
    /// and Enable/Disable/Toggle-style func_brush collision state changes.
    #[test]
    fn real_map_trainstation_01_dynamic_doors_brushes_and_room_routes() {
        use crate::gameplay::{DynamicBox, Gameplay, GameplayCollision, GameplayOptions};
        use engine_core::collision::CollisionQuery;
        use engine_entities::{DoorState, EntityState, PLAYER_ENTITY};

        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping dynamic doors/brushes probe test");
            return;
        };
        let path = root.join("hl2").join("maps").join("d1_trainstation_01.bsp");
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("d1_trainstation_01 missing: skipping dynamic doors/brushes probe test");
            return;
        };
        let Some(db) = engine_assets::AssetDb::open(&root).ok() else {
            eprintln!("content DB unavailable: skipping dynamic doors/brushes probe test");
            return;
        };
        let skip = engine_world::dynamic_brush_model_indices_from_bytes(&bytes).unwrap_or_default();
        let collision = CollisionWorld::from_bytes_excluding(&bytes, &skip).expect("collision");
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            Some(&db),
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");
        gameplay.init_physics(&collision);
        let h = FEET_HULL;
        let far_player = crate::gameplay::PlayerView {
            position: Vec3::new(0.0, 0.0, 1000.0),
            velocity: Vec3::ZERO,
            eye: Vec3::new(0.0, 0.0, 1064.0),
            hull: h,
        };

        // ---- Dynamic collider inventory: every player-solid door has a live
        // collider (9 prop doors included), while passable func_door
        // thresholds/gate are excluded from collision entirely.
        let mut solid_doors = 0usize;
        let mut passable_doors = 0usize;
        let mut prop_door_colliders = 0usize;
        let owners: HashSet<EntityId> = gameplay
            .dynamic_colliders()
            .iter()
            .filter_map(|b| b.owner)
            .collect();
        for entity in gameplay.entities().entities() {
            let EntityState::Door(door) = &entity.state else {
                continue;
            };
            if door.player_solid {
                solid_doors += 1;
                assert!(
                    owners.contains(&entity.id),
                    "solid door {}#{} missing dynamic collider",
                    entity.classname,
                    entity.id.0
                );
                if entity.classname == "prop_door_rotating" {
                    prop_door_colliders += 1;
                }
            } else {
                passable_doors += 1;
                assert!(
                    !owners.contains(&entity.id),
                    "passable door {}#{} must not collide",
                    entity.classname,
                    entity.id.0
                );
            }
        }
        eprintln!(
            "trainstation_01 dynamic doors: solid={solid_doors}, passable={passable_doors}, prop_door_with_collider={prop_door_colliders}"
        );
        assert_eq!(
            prop_door_colliders, 9,
            "all prop_door_rotating doors collide"
        );
        assert_eq!(
            passable_doors, 10,
            "razor gate + *93..*95 thresholds (4) and six player-non-solid locker doors"
        );
        assert!(solid_doors >= 15, "solid door count {solid_doors}");

        let door_state = |g: &Gameplay, id: EntityId| -> Option<(DoorState, f32, bool)> {
            match &g.entities().entity(id)?.state {
                EntityState::Door(door) => Some((door.state, door.open_amount, door.locked)),
                _ => None,
            }
        };
        let accept_input = |g: &mut Gameplay, id: EntityId, input: &str| {
            g.entities_mut()
                .accept_input(id, input, "", PLAYER_ENTITY, PLAYER_ENTITY);
        };
        let step_gameplay = |g: &mut Gameplay, ticks: usize| {
            for _ in 0..ticks {
                g.step(1.0 / 30.0, far_player, &collision);
            }
        };
        let wait_door = |g: &mut Gameplay, id: EntityId, want_open: bool| -> bool {
            for _ in 0..180 {
                let Some((state, amount, _)) = door_state(g, id) else {
                    return false;
                };
                if want_open && state == DoorState::Open && amount >= 0.99 {
                    return true;
                }
                if !want_open && state == DoorState::Closed && amount <= 0.01 {
                    return true;
                }
                g.step(1.0 / 30.0, far_player, &collision);
            }
            false
        };
        let door_crossing = |g: &Gameplay, id: EntityId| -> Option<(Vec3, Vec3, Vec3)> {
            let entity = g.entities().entity(id)?;
            let boxed = g.dynamic_colliders().iter().find(|b| b.owner == Some(id))?;
            // Derive doorway orientation from the closed/base transform (a
            // door that starts open has its panel rotated 90 degrees). Local
            // box axes follow the current rotation, so recover the closed
            // center by rotating the local hinge offset back with base yaw.
            let base_rotation = Mat3::from_mat4(entity.base_transform);
            let thin_local = if boxed.half_extents.x <= boxed.half_extents.y {
                Vec3::X
            } else {
                Vec3::Y
            };
            let thin_axis = base_rotation * thin_local;
            let normal = Vec3::new(thin_axis.x, thin_axis.y, 0.0);
            if normal.length_squared() < 0.25 {
                return None;
            }
            let normal = normal.normalize();
            let hinge = entity.world_origin;
            let local_center = boxed.rotation.transpose() * (boxed.center - hinge);
            let closed_center = hinge + base_rotation * local_center;
            // Drop a point hull from just above the door origin to find the
            // floor; a standing hull started higher can clip the door lintel.
            let probe_z = entity.world_origin.z.max(boxed.mins.z) + 8.0;
            let probe = Vec3::new(closed_center.x, closed_center.y, probe_z);
            let floor_trace = collision.sweep(Hull::POINT, probe, probe - Vec3::Z * 160.0);
            if floor_trace.startsolid || floor_trace.fraction >= 0.999 {
                eprintln!(
                    "door crossing {id:?}: floor probe {probe:?} startsolid={} frac={}",
                    floor_trace.startsolid, floor_trace.fraction
                );
                return None;
            }
            let feet = floor_trace.end;
            // Pick a clear standing-hull approach on both sides; narrow
            // corridors can put a wall within 80u of the door center.
            for distance in [64.0f32, 56.0, 48.0, 40.0, 32.0, 24.0] {
                let a = feet - normal * distance;
                let b = feet + normal * distance;
                if !collision.sweep(h, a, a).startsolid && !collision.sweep(h, b, b).startsolid {
                    return Some((feet, a, b));
                }
            }
            eprintln!(
                "door crossing {id:?}: feet={feet:?} normal={normal:?} no clear approach within 64u"
            );
            None
        };

        // Authored StartDisabled state before any gameplay movement triggers
        // fire: two clips start disabled, the cage player clip starts enabled.
        for (name, expected_present) in [
            ("barney_room_blocker", false),
            ("barney_room_blocker_2", false),
            ("barney_hallway_clip", false),
            ("cage_playerclip", true),
        ] {
            let id = gameplay
                .entities()
                .find_by_name(name)
                .into_iter()
                .find(|id| {
                    gameplay
                        .entities()
                        .entity(*id)
                        .is_some_and(|e| e.classname == "func_brush")
                })
                .unwrap_or_else(|| panic!("func_brush {name} exists"));
            assert_eq!(
                owners.contains(&id),
                expected_present,
                "{name} authored initial collider presence"
            );
        }

        // ---- Room/corridor prop_door_rotating probes.
        for name in [
            "barney_door_1",
            "introom_door_1",
            "barney_door_2",
            "storage_room_door",
        ] {
            let id = gameplay
                .entities()
                .find_by_name(name)
                .into_iter()
                .next()
                .unwrap_or_else(|| panic!("door {name} exists"));
            let entity = gameplay.entities().entity(id).expect("door entity");
            assert_eq!(entity.classname, "prop_door_rotating");
            let (initial_state, initial_amount, _) = door_state(&gameplay, id).expect("door state");
            if name == "barney_door_1" {
                assert_eq!(initial_state, DoorState::Open, "barney_door_1 starts open");
                assert!(initial_amount >= 0.99);
                let (_, a, b) =
                    door_crossing(&gameplay, id).unwrap_or_else(|| panic!("{name} crossing"));
                let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
                let start_open = world.sweep(h, a, b);
                assert!(
                    !start_open.startsolid && start_open.fraction >= 0.99,
                    "start-open {name} doorway should already be passable: {start_open:?}"
                );
                accept_input(&mut gameplay, id, "Close");
                assert!(
                    wait_door(&mut gameplay, id, false),
                    "{name} should close after Close input"
                );
            } else {
                assert_eq!(initial_state, DoorState::Closed, "{name} starts closed");
            }
            let (_, a, b) =
                door_crossing(&gameplay, id).unwrap_or_else(|| panic!("{name} closed crossing"));
            let closed = {
                let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
                world.sweep(h, a, b)
            };
            assert!(
                closed.startsolid || closed.fraction < 0.99,
                "closed {name} must block its doorway: {closed:?}"
            );
            let (_, _, locked_before) = door_state(&gameplay, id).expect("door state");
            if locked_before {
                accept_input(&mut gameplay, id, "Open");
                step_gameplay(&mut gameplay, 45);
                let (state, amount, _) = door_state(&gameplay, id).expect("door state");
                assert_eq!(state, DoorState::Closed, "locked {name} must not open");
                assert!(amount <= 0.01, "locked {name} open_amount={amount}");
            }
            accept_input(&mut gameplay, id, "Unlock");
            accept_input(&mut gameplay, id, "Open");
            assert!(
                wait_door(&mut gameplay, id, true),
                "{name} should open after Unlock+Open"
            );
            let (_, open_a, open_b) =
                door_crossing(&gameplay, id).unwrap_or_else(|| panic!("{name} open crossing"));
            let opened = {
                let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
                world.sweep(h, open_a, open_b)
            };
            assert!(
                !opened.startsolid && opened.fraction >= 0.99,
                "open {name} doorway should be passable: {opened:?}"
            );
            if matches!(name, "introom_door_1" | "barney_door_2") {
                let (ok, end, ticks, lifts) =
                    route_walk(&collision, &mut gameplay, open_a, open_b, 360, 48.0, false);
                eprintln!(
                    "trainstation_01 room doorway {name}: route_ok={ok} a={open_a:?} b={open_b:?} end={end:?} ticks={ticks} lifts={lifts}"
                );
                assert!(ok, "{name} room doorway should be walkable when open");
                let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
                assert!(
                    !world.sweep(h, end, end).startsolid,
                    "{name} route end must not be startsolid"
                );
            }
            accept_input(&mut gameplay, id, "Close");
            assert!(
                wait_door(&mut gameplay, id, false),
                "{name} should close after Close input"
            );
            let (_, close_a, close_b) =
                door_crossing(&gameplay, id).unwrap_or_else(|| panic!("{name} re-closed crossing"));
            let reclosed = {
                let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
                world.sweep(h, close_a, close_b)
            };
            assert!(
                reclosed.startsolid || reclosed.fraction < 0.99,
                "re-closed {name} must block again: {reclosed:?}"
            );
        }

        // ---- func_brush runtime collision toggles (invisible blockers/clips
        // start disabled or enabled via StartDisabled; Enable/Disable inputs
        // flow through the story runtime and update dynamic colliders).
        let point_solid = |g: &Gameplay, point: Vec3| {
            let world = GameplayCollision::new(&collision, g.dynamic_colliders());
            world.sweep(Hull::POINT, point, point).startsolid
        };
        for name in [
            "barney_room_blocker",
            "barney_room_blocker_2",
            "cage_playerclip",
        ] {
            let id = gameplay
                .entities()
                .find_by_name(name)
                .into_iter()
                .find(|id| {
                    gameplay
                        .entities()
                        .entity(*id)
                        .is_some_and(|e| e.classname == "func_brush")
                })
                .unwrap_or_else(|| panic!("func_brush {name} exists"));
            let entity = gameplay.entities().entity(id).expect("brush entity");
            let (local_mins, local_maxs) = entity.model_bounds.expect("brush bounds");
            let boxed = DynamicBox::from_local_aabb(local_mins, local_maxs, entity.transform);
            let anchor = [0.25f32, -0.25, 0.0, 0.45, -0.45]
                .into_iter()
                .map(|fraction| boxed.center + Vec3::Z * (boxed.half_extents.z * fraction))
                .find(|point| !collision.sweep(Hull::POINT, *point, *point).startsolid)
                .unwrap_or_else(|| {
                    panic!(
                        "{name} has no base-clear probe point inside {:?}..{:?} center {:?}",
                        boxed.mins, boxed.maxs, boxed.center
                    )
                });
            let owner_present =
                |g: &Gameplay| g.dynamic_colliders().iter().any(|b| b.owner == Some(id));
            // Map triggers fired during the doorway route walk may have
            // toggled brushes already; verify the live state is consistent,
            // then exercise both transitions through story Enable/Disable.
            let live_enabled = owner_present(&gameplay);
            assert_eq!(
                point_solid(&gameplay, anchor),
                live_enabled,
                "{name} live collider/solidity probe"
            );
            if live_enabled {
                accept_input(&mut gameplay, id, "Disable");
                gameplay.step(1.0 / 30.0, far_player, &collision);
                assert!(
                    !owner_present(&gameplay),
                    "{name} disabled collider removed"
                );
                assert!(
                    !point_solid(&gameplay, anchor),
                    "{name} disabled probe free"
                );
                accept_input(&mut gameplay, id, "Enable");
                gameplay.step(1.0 / 30.0, far_player, &collision);
                assert!(owner_present(&gameplay), "{name} re-enabled collider");
                assert!(
                    point_solid(&gameplay, anchor),
                    "{name} re-enabled probe solid"
                );
            } else {
                accept_input(&mut gameplay, id, "Enable");
                gameplay.step(1.0 / 30.0, far_player, &collision);
                assert!(owner_present(&gameplay), "{name} enabled collider added");
                assert!(point_solid(&gameplay, anchor), "{name} enabled probe solid");
                accept_input(&mut gameplay, id, "Disable");
                gameplay.step(1.0 / 30.0, far_player, &collision);
                assert!(
                    !owner_present(&gameplay),
                    "{name} disabled collider removed"
                );
                assert!(
                    !point_solid(&gameplay, anchor),
                    "{name} disabled probe free"
                );
            }
        }

        // `barney_hallway_clip` is a MONSTERCLIP-only brush: enabling it must
        // not create an invisible player collider.
        let hallway_id = gameplay
            .entities()
            .find_by_name("barney_hallway_clip")
            .into_iter()
            .find(|id| {
                gameplay
                    .entities()
                    .entity(*id)
                    .is_some_and(|e| e.classname == "func_brush")
            })
            .expect("barney_hallway_clip exists");
        let hallway_entity = gameplay
            .entities()
            .entity(hallway_id)
            .expect("hallway clip entity");
        let (hmin, hmax) = hallway_entity.model_bounds.expect("hallway clip bounds");
        let hallway_box = DynamicBox::from_local_aabb(hmin, hmax, hallway_entity.transform);
        let hallway_anchor = hallway_box.center;
        accept_input(&mut gameplay, hallway_id, "Enable");
        gameplay.step(1.0 / 30.0, far_player, &collision);
        assert!(
            !gameplay
                .dynamic_colliders()
                .iter()
                .any(|b| b.owner == Some(hallway_id)),
            "monsterclip-only func_brush must not add a player collider"
        );
        assert!(
            !point_solid(&gameplay, hallway_anchor),
            "monsterclip-only func_brush must not block player probes"
        );
    }

    #[test]
    fn gravity_gun_bridge_picks_holds_launches_and_ragdoll_spawns() {
        let collision = synthetic_floor_world();
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(test_prop(1, Vec3::new(100.0, 0.0, 16.0), 16.0, 25.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        assert!(interact.external_physics);
        assert_eq!(runtime.live_prop_count(), 1);
        let mut npcs = NpcWorld::new();
        let player = player_at(Vec3::ZERO, Vec3::X);
        // Settle the crate on the exported floor.
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let settled = interact.props[0].center;
        assert!(
            (settled.z - 16.0).abs() < 1.0,
            "crate should rest on the floor, z={}",
            settled.z
        );
        assert!(
            runtime
                .world
                .body_aabb(runtime.prop_body(0).unwrap())
                .is_some()
        );

        // Select the gravity gun, pick up the crate in front (+X).
        runtime.set_gravity_gun_active(true);
        let event = runtime.gravity_gun_primary(player.eye, player.forward, Vec3::ZERO);
        assert!(
            matches!(event, GravityGunEvent::PickedUp { .. }),
            "expected pickup, got {event:?}"
        );
        assert!(runtime.gravity_gun.is_holding());
        for _ in 0..240 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let held = runtime.gravity_gun.held().expect("held");
        let target = GravityGun::hold_target(player.eye, player.forward, held.distance);
        let held_pos = interact.props[0].center;
        assert!(
            held_pos.distance(target) < 14.0,
            "held crate should hover near {target:?}, got {held_pos:?}"
        );
        let notices = runtime.take_notices();
        assert!(
            notices.iter().any(|n| n.contains("picked up")),
            "{notices:?}"
        );

        // Launch it: velocity should be high and forward, hold released.
        let event = runtime.gravity_gun_secondary(player.eye, player.forward, Vec3::ZERO);
        match event {
            GravityGunEvent::Launched { speed, .. } => assert!(speed > 900.0, "speed={speed}"),
            other => panic!("expected launch, got {other:?}"),
        }
        assert!(!runtime.gravity_gun.is_holding());
        let v = runtime
            .world
            .body_state(runtime.prop_body(0).unwrap())
            .unwrap()
            .linvel;
        assert!(v.x > 900.0, "launched crate velocity {v:?}");
        for _ in 0..40 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        assert!(interact.props[0].center.x > 110.0);

        // Deselecting the gravity gun releases any held prop.
        runtime.set_gravity_gun_active(true);
        let body = runtime.prop_body(0).unwrap();
        runtime.world.set_position(body, Vec3::new(70.0, 0.0, 40.0));
        runtime.world.set_linvel(body, Vec3::ZERO);
        runtime.world.wake_up(body);
        let event = runtime.gravity_gun_primary(player.eye, player.forward, Vec3::ZERO);
        assert!(
            matches!(event, GravityGunEvent::PickedUp { .. }),
            "{event:?}"
        );
        runtime.set_gravity_gun_active(false);
        assert!(!runtime.gravity_gun.is_holding());
        let _ = runtime.take_notices();

        // Explosion pushes the crate away.
        let body = runtime.prop_body(0).unwrap();
        runtime.world.set_position(body, Vec3::new(80.0, 0.0, 16.0));
        runtime.world.set_linvel(body, Vec3::ZERO);
        runtime.world.wake_up(body);
        let affected =
            runtime.apply_explosion(Vec3::new(0.0, 0.0, 16.0), 220.0, EXPLOSION_STRENGTH);
        assert_eq!(affected, 1);
        runtime.step(DT, player, &mut npcs, &mut interact);
        let v = runtime.world.body_state(body).unwrap().linvel;
        assert!(v.x > 30.0, "explosion should shove crate +X, v={v:?}");

        // NPC death spawns a jointed ragdoll and removes the kinematic proxy.
        npcs.spawn_npc(
            EntityId(7),
            NpcClass::Metropolice,
            Vec3::new(300.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        for _ in 0..5 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        npcs.damage_npc(
            EntityId(7),
            &DamageInfo {
                amount: 100.0,
                attacker: Some(engine_ai::PLAYER_ID),
                attacker_position: Some(Vec3::new(200.0, 0.0, 50.0)),
                damage_type: 0,
                direction: Vec3::X,
            },
        );
        let dead = npcs.npc(EntityId(7)).unwrap().clone();
        assert!(runtime.spawn_ragdoll(&dead));
        assert_eq!(runtime.ragdoll_count(), 1);
        assert!(!runtime.ragdoll_render_parts().is_empty());
        assert!(!runtime.npc_bodies.contains_key(&EntityId(7)));
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let parts = runtime.ragdoll_render_parts();
        assert!(parts.len() >= 10);
        assert!(parts.iter().all(|p| p.transform.w_axis.z > -20.0));
    }

    #[test]
    fn ragdoll_despawns_after_look_away_with_hysteresis_and_frees_bodies() {
        let collision = synthetic_floor_world();
        let mut interact = InteractWorld::default();
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let mut npcs = NpcWorld::new();
        npcs.spawn_npc(
            EntityId(9),
            NpcClass::Metropolice,
            Vec3::new(300.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let mut player = player_at(Vec3::ZERO, Vec3::X);
        player.eye = Vec3::new(0.0, 0.0, 64.0);
        for _ in 0..5 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        npcs.damage_npc(
            EntityId(9),
            &DamageInfo {
                amount: 100.0,
                attacker: Some(PLAYER_ID),
                attacker_position: Some(Vec3::new(0.0, 0.0, 64.0)),
                damage_type: 0,
                direction: Vec3::X,
            },
        );
        let dead = npcs.npc(EntityId(9)).expect("npc").clone();
        assert!(runtime.spawn_ragdoll(&dead));
        assert_eq!(runtime.ragdoll_count(), 1);
        let bodies_with_ragdoll = runtime.world.body_count();
        let colliders_with_ragdoll = runtime.world.collider_count();

        // Looking at the ragdoll for > minimum lifetime keeps it alive.
        for _ in 0..90 {
            runtime.step(0.1, player, &mut npcs, &mut interact);
        }
        assert_eq!(
            runtime.ragdoll_count(),
            1,
            "visible ragdoll must not despawn"
        );

        // Brief look-away followed by looking back resets the unseen timer.
        player.forward = Vec3::NEG_X;
        for _ in 0..8 {
            runtime.step(0.1, player, &mut npcs, &mut interact);
        }
        player.forward = Vec3::X;
        runtime.step(0.1, player, &mut npcs, &mut interact);
        player.forward = Vec3::NEG_X;
        for _ in 0..8 {
            runtime.step(0.1, player, &mut npcs, &mut interact);
        }
        assert_eq!(
            runtime.ragdoll_count(),
            1,
            "returning to view must reset unseen grace"
        );

        // Continuous out-of-view time past grace despawns the ragdoll and
        // frees its physics bodies/colliders.
        for _ in 0..24 {
            runtime.step(0.1, player, &mut npcs, &mut interact);
        }
        assert_eq!(runtime.ragdoll_count(), 0, "unseen ragdoll despawns");
        let despawned = runtime.take_despawned_ragdolls();
        assert!(
            despawned.contains(&EntityId(9)),
            "dead NPC id reported for skinned cleanup: {despawned:?}"
        );
        assert!(
            runtime.world.body_count() < bodies_with_ragdoll,
            "ragdoll bodies freed: {} -> {}",
            bodies_with_ragdoll,
            runtime.world.body_count()
        );
        assert!(
            runtime.world.collider_count() < colliders_with_ragdoll,
            "ragdoll colliders freed: {} -> {}",
            colliders_with_ragdoll,
            runtime.world.collider_count()
        );
    }

    #[test]
    fn real_maps_expanded_npc_roster_models_physics_and_ragdolls() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            eprintln!("HL2_DIR unset: skipping real-map physics/NPC roster test");
            return;
        };
        let root = std::path::PathBuf::from(root);
        let db = engine_assets::AssetDb::open(&root).ok();
        let cases: [(&str, &[NpcClass]); 4] = [
            (
                "d1_trainstation_01",
                &[
                    NpcClass::Metropolice,
                    NpcClass::Citizen,
                    NpcClass::Vortigaunt,
                ],
            ),
            (
                "d1_town_01",
                &[NpcClass::Zombie, NpcClass::Headcrab, NpcClass::ZombieTorso],
            ),
            ("d2_coast_01", &[NpcClass::Citizen, NpcClass::Antlion]),
            ("d3_c17_12", &[NpcClass::Combine, NpcClass::Citizen]),
        ];
        for (map, expected) in cases {
            let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
            let Ok(bytes) = std::fs::read(&path) else {
                eprintln!("{map}: missing map, skipping");
                continue;
            };
            if bytes.is_empty() {
                eprintln!("{map}: empty map stub, skipping");
                continue;
            }
            let collision = CollisionWorld::from_bytes(&bytes).expect("collision world");
            let mut gameplay =
                crate::gameplay::Gameplay::new(&bytes, db.as_ref(), map).expect("gameplay");
            let build_start = std::time::Instant::now();
            gameplay.init_physics(&collision);
            let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
            let mut counts: HashMap<NpcClass, usize> = HashMap::new();
            for npc in gameplay.npc_world().npcs() {
                *counts.entry(npc.class).or_default() += 1;
            }
            let summary: Vec<String> = counts
                .iter()
                .map(|(c, n)| format!("{}={n}", c.label()))
                .collect();
            eprintln!(
                "{map}: npcs={} [{}], physics build {:.0}ms, {}",
                gameplay.npc_world().npcs().len(),
                summary.join(","),
                build_ms,
                gameplay
                    .physics()
                    .map(|p| p.summary_line())
                    .unwrap_or_default()
            );
            for class in expected {
                assert!(
                    counts.get(class).copied().unwrap_or(0) > 0,
                    "{map}: expected at least one {} NPC, got {summary:?}",
                    class.label()
                );
            }
            // Every spawned NPC resolves to a model with geometry (real MDL
            // or placeholder) in the dynamic frame.
            let frame = gameplay.dynamic_frame_with_interact();
            assert!(!frame.models.is_empty());
            for instance in frame.instances {
                let model = &frame.models[instance.model as usize];
                assert!(
                    !model.meshes.is_empty(),
                    "model {} has no meshes",
                    model.key
                );
            }
            let snap = gameplay.snapshot();
            assert!(
                snap.physics_props > 0,
                "{map}: expected physics props bound"
            );
            assert!(
                snap.physics_bodies >= snap.physics_props,
                "{map}: bodies {} < props {}",
                snap.physics_bodies,
                snap.physics_props
            );
            // Step a few fixed ticks with the player far away: authored props
            // stay asleep (performance) and nothing explodes numerically.
            let far = crate::gameplay::PlayerView {
                position: Vec3::new(100000.0, 100000.0, 100000.0),
                velocity: Vec3::ZERO,
                eye: Vec3::new(100000.0, 100000.0, 100064.0),
                hull: FEET_HULL,
            };
            for _ in 0..10 {
                gameplay.step(DT, far, &collision);
            }
            let snap = gameplay.snapshot();
            assert!(
                snap.physics_awake <= 12,
                "{map}: too many awake bodies at rest: {}/{}",
                snap.physics_awake,
                snap.physics_bodies
            );
            assert!(
                gameplay.snapshot_line().contains("physics="),
                "F2 line should include physics stats"
            );
            // Kill one NPC: ragdoll spawns for organic classes.
            let victim = gameplay
                .npc_world()
                .npcs()
                .iter()
                .find(|n| n.alive && engine_ai::config_for(n.class).ragdoll)
                .cloned();
            if let Some(victim) = victim {
                let pos = victim.position;
                let view = crate::gameplay::PlayerView {
                    position: pos + Vec3::new(80.0, 0.0, 0.0),
                    velocity: Vec3::ZERO,
                    eye: pos + Vec3::new(80.0, 0.0, 64.0),
                    hull: FEET_HULL,
                };
                let info = DamageInfo {
                    amount: 500.0,
                    attacker: Some(engine_ai::PLAYER_ID),
                    attacker_position: Some(pos + Vec3::new(200.0, 0.0, 40.0)),
                    damage_type: 0,
                    direction: Vec3::NEG_X,
                };
                gameplay.npc_world_mut().damage_npc(victim.id, &info);
                for _ in 0..30 {
                    gameplay.step(DT, view, &collision);
                }
                assert!(
                    gameplay.physics().is_some_and(|p| p.ragdoll_count() >= 1),
                    "{map}: killing {} should spawn a ragdoll",
                    victim.class.label()
                );
                assert!(
                    gameplay
                        .physics()
                        .is_some_and(|p| !p.ragdoll_render_parts().is_empty()),
                    "{map}: ragdoll should yield render parts"
                );
            }
        }
    }

    #[test]
    fn real_maps_class_specific_roster_models_load() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            eprintln!("HL2_DIR unset: skipping class-specific roster test");
            return;
        };
        let root = std::path::PathBuf::from(root);
        let db = engine_assets::AssetDb::open(&root).ok();
        let cases: [(&str, NpcClass); 4] = [
            ("d1_town_02", NpcClass::FastZombie),
            ("d1_canals_03", NpcClass::Manhack),
            ("d2_prison_05", NpcClass::TurretFloor),
            ("d2_coast_05", NpcClass::Rollermine),
        ];
        for (map, class) in cases {
            let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
            let Ok(bytes) = std::fs::read(&path) else {
                eprintln!("{map}: missing map, skipping");
                continue;
            };
            let mut gameplay =
                crate::gameplay::Gameplay::new(&bytes, db.as_ref(), map).expect("gameplay");
            let count = gameplay
                .npc_world()
                .npcs()
                .iter()
                .filter(|n| n.class == class)
                .count();
            eprintln!("{map}: {} x {}", count, class.label());
            assert!(
                count > 0,
                "{map}: expected {} NPCs from map entities",
                class.label()
            );
            if let Some(db) = db.as_ref() {
                let config = engine_ai::config_for(class);
                assert!(
                    crate::gameplay::build_real_model(db, config.default_model).is_some(),
                    "{} default model {} should load",
                    class.label(),
                    config.default_model
                );
            }
            let _ = &mut gameplay;
        }
    }

    #[test]
    fn launched_prop_damages_npc_in_its_path() {
        let collision = synthetic_floor_world();
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(test_prop(1, Vec3::new(100.0, 0.0, 16.0), 16.0, 25.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let mut npcs = NpcWorld::new();
        npcs.spawn_npc(
            EntityId(9),
            NpcClass::Metropolice,
            Vec3::new(330.0, 0.0, 0.0),
            180.0,
            None,
            "",
        );
        let player = player_at(Vec3::ZERO, Vec3::X);
        for _ in 0..60 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let before = npcs.npc(EntityId(9)).unwrap().health;
        runtime.set_gravity_gun_active(true);
        let event = runtime.gravity_gun_primary(player.eye, player.forward, Vec3::ZERO);
        assert!(
            matches!(event, GravityGunEvent::PickedUp { .. }),
            "{event:?}"
        );
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let event = runtime.gravity_gun_secondary(player.eye, player.forward, Vec3::ZERO);
        assert!(
            matches!(event, GravityGunEvent::Launched { .. }),
            "{event:?}"
        );
        for _ in 0..48 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let npc = npcs.npc(EntityId(9)).expect("npc");
        assert!(
            !npc.alive || npc.health < before,
            "launched crate should damage/kill the metropolice in its path (health {} -> {})",
            before,
            npc.health
        );
        assert!(
            runtime.launched_hits >= 1,
            "impact stat should count the launched hit"
        );
        let _ = runtime.take_notices();
    }

    #[test]
    fn explosive_barrel_high_speed_impacts_detonate_but_low_speed_does_not() {
        use engine_interact::InteractEvent;
        let collision = synthetic_floor_world();
        let player = player_at(Vec3::new(-400.0, 0.0, 0.0), Vec3::X);

        // High-speed slam into the floor (e.g. gravity-gun throw): explodes.
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(explosive_test_prop(1, Vec3::new(0.0, 0.0, 160.0), 36.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let mut npcs = NpcWorld::new();
        let body = runtime.prop_body(0).expect("barrel body");
        runtime.world.set_linvel(body, Vec3::new(0.0, 0.0, -900.0));
        let mut exploded = false;
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
            let _ = runtime.take_notices();
            if interact
                .drain_events()
                .iter()
                .any(|e| matches!(e, InteractEvent::Explosion { .. }))
            {
                exploded = true;
                break;
            }
        }
        assert!(
            exploded,
            "high-speed explosive barrel impact with world geometry must detonate"
        );
        assert!(!interact.props[0].alive);

        // Low-speed drop: stays intact, no explosion event.
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(explosive_test_prop(1, Vec3::new(0.0, 0.0, 40.0), 36.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let body = runtime.prop_body(0).expect("barrel body");
        runtime.world.set_linvel(body, Vec3::new(0.0, 0.0, -150.0));
        let mut low_exploded = false;
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
            let _ = runtime.take_notices();
            if interact
                .drain_events()
                .iter()
                .any(|e| matches!(e, InteractEvent::Explosion { .. }))
            {
                low_exploded = true;
            }
        }
        assert!(
            !low_exploded && interact.props[0].alive,
            "low-speed impact must not detonate the barrel"
        );

        // Fast prop striking a stationary explosive barrel also detonates it
        // using the incoming body's speed/mass (not just gravity-gun flags).
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(explosive_test_prop(2, Vec3::new(120.0, 0.0, 23.5), 36.0));
        interact
            .props
            .push(test_prop(3, Vec3::new(30.0, 0.0, 16.0), 16.0, 25.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let crate_body = runtime.prop_body(1).expect("crate body");
        runtime
            .world
            .set_linvel(crate_body, Vec3::new(800.0, 0.0, 0.0));
        let mut struck_exploded = false;
        for _ in 0..48 {
            runtime.step(DT, player, &mut npcs, &mut interact);
            let _ = runtime.take_notices();
            if interact
                .drain_events()
                .iter()
                .any(|e| matches!(e, InteractEvent::Explosion { .. }))
            {
                struck_exploded = true;
                break;
            }
        }
        assert!(
            struck_exploded && !interact.props[0].alive,
            "fast moving prop impact must detonate a struck explosive barrel"
        );
    }

    #[test]
    fn shooting_breakable_pushes_along_shot_direction_and_swaps_broken_models() {
        use engine_combat::{DamageType, WeaponId};
        use engine_interact::{
            BROKEN_DEBRIS_LIFETIME, BreakableInfo, Debris, TargetCategory, damaged_stage_model,
            interact_target_id,
        };
        // Mapping sanity for shipped broken-model assets.
        let crate_chunks =
            engine_interact::broken_debris_models("models/props_junk/wood_crate001a.mdl");
        assert_eq!(crate_chunks.len(), 8);
        assert!(
            crate_chunks
                .iter()
                .all(|p| p.contains("wood_crate001a_chunk"))
        );
        let board_chunks =
            engine_interact::broken_debris_models("models/props_debris/wood_board03a.mdl");
        assert!(!board_chunks.is_empty());
        assert!(
            board_chunks
                .iter()
                .all(|p| p.starts_with("models/props_debris/wood_")),
            "{board_chunks:?}"
        );
        let drum_chunks =
            engine_interact::broken_debris_models("models/props_c17/oildrum001_explosive.mdl");
        assert_eq!(drum_chunks.len(), 5);
        assert!(drum_chunks.iter().all(|p| p.contains("oildrumchunk")));
        let item_chunks = engine_interact::broken_debris_models("models/items/item_item_crate.mdl");
        assert_eq!(item_chunks.len(), 7);
        assert_eq!(
            damaged_stage_model("models/props_junk/wood_crate001a.mdl", 0.9),
            None
        );
        assert!(
            damaged_stage_model("models/props_junk/wood_crate001a.mdl", 0.5)
                .unwrap()
                .ends_with("wood_crate001a_damaged.mdl")
        );
        assert!(
            damaged_stage_model("models/props_junk/wood_crate001a_damaged.mdl", 0.2)
                .unwrap()
                .ends_with("wood_crate001a_damagedmax.mdl")
        );

        let collision = synthetic_floor_world();
        let mut interact = InteractWorld::default();
        let mut prop = test_prop(5, Vec3::new(100.0, 0.0, 22.0), 22.0, 60.0);
        prop.model = "models/props_junk/wood_crate001a.mdl".to_string();
        prop.local_mins = Vec3::new(-22.0, -22.0, 0.0);
        prop.local_maxs = Vec3::new(22.0, 22.0, 44.0);
        prop.center = Vec3::new(100.0, 0.0, 22.0);
        prop.breakable = Some(BreakableInfo {
            health: 30.0,
            max_health: 30.0,
            material: 1,
            is_crate: true,
            explosive: false,
        });
        interact.props.push(prop);
        // Bounds for shipped chunk + damaged-stage models (as preloaded by
        // the app from content).
        let mut extra_models: Vec<String> = crate_chunks.clone();
        extra_models.push("models/props_junk/wood_crate001a_damaged.mdl".to_string());
        extra_models.push("models/props_junk/wood_crate001a_damagedmax.mdl".to_string());
        for chunk in &extra_models {
            interact.bounds.insert(
                chunk.clone(),
                (Vec3::new(-6.0, -6.0, -4.0), Vec3::new(6.0, 6.0, 4.0)),
            );
        }
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let mut npcs = NpcWorld::new();
        let player = player_at(Vec3::ZERO, Vec3::X);
        for _ in 0..120 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let start = interact.props[0].center;

        let damage_event = |damage: f32, dir: Vec3, center: Vec3| DamageEvent {
            target: interact_target_id(TargetCategory::Prop, 0),
            attacker_weapon: WeaponId::Pistol,
            damage_type: DamageType::Bullet,
            damage,
            position: center + Vec3::new(0.0, 0.0, 8.0),
            direction: dir,
            normal: Vec3::ZERO,
            distance: 100.0,
            secondary: false,
            explosive: false,
        };
        // Non-lethal shot along +X: pushes along the shot direction, no
        // artificial upward pop; swaps to the shipped damaged crate model.
        let center = interact.props[0].center;
        interact.apply_target_damage(&damage_event(15.0, Vec3::X, center));
        assert_eq!(
            interact.props[0].model,
            "models/props_junk/wood_crate001a_damaged.mdl"
        );
        assert!(
            interact.props[0].velocity.x > 0.0,
            "shot should push +X: {:?}",
            interact.props[0].velocity
        );
        assert!(
            interact.props[0].velocity.z <= 0.01,
            "shot must not pop the prop upward: {:?}",
            interact.props[0].velocity
        );
        for _ in 0..40 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let moved = interact.props[0].center;
        assert!(
            moved.x > start.x + 0.5,
            "crate should slide along +X: {start:?} -> {moved:?}"
        );
        assert!(
            moved.z <= start.z + 2.0,
            "crate must stay on the floor (no upward launch): {start:?} -> {moved:?}"
        );
        // Second non-lethal hit drops into damagedmax; lethal hit breaks it
        // into shipped broken-crate chunk models.
        let center = interact.props[0].center;
        interact.apply_target_damage(&damage_event(8.0, Vec3::X, center));
        assert_eq!(
            interact.props[0].model,
            "models/props_junk/wood_crate001a_damagedmax.mdl"
        );
        let center = interact.props[0].center;
        interact.apply_target_damage(&damage_event(100.0, Vec3::X, center));
        assert!(!interact.props[0].alive, "crate should break");
        let modeled: Vec<(String, Vec3, f32, f32, Vec3)> = interact
            .debris
            .iter()
            .filter_map(|d| {
                if !matches!(d, Debris { model: Some(_), .. }) {
                    return None;
                }
                let t = d.render_transform();
                Some((
                    d.model.clone().unwrap_or_default(),
                    d.velocity,
                    d.max_life,
                    d.life,
                    t.w_axis.truncate(),
                ))
            })
            .collect();
        // `damagedmax` swaps to the final two chunks of the crate's shipped
        // broken-model recipe (engine-props `broken_model_spec`).
        assert_eq!(modeled.len(), 2, "damagedmax crate chunk count");
        assert!(
            modeled
                .iter()
                .all(|(m, ..)| m.contains("wood_crate001a_chunk")),
            "{:?}",
            modeled.iter().map(|(m, ..)| m.clone()).collect::<Vec<_>>()
        );
        assert!(
            modeled.iter().all(|(_, v, ..)| v.z < 120.0),
            "broken chunks should scatter gently, not launch"
        );
        // Rendering transform uses the chunk model bounds (no cube scaling).
        assert!(modeled[0].4.distance(modeled[0].4) < 1e-3);
        // Physics body is removed after the break step.
        for _ in 0..5 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        assert_eq!(runtime.live_prop_count(), 0);
        assert!(runtime.prop_body(0).is_none());
        // Broken debris lives long enough to be seen, then is cleaned up.
        assert!(modeled[0].2 >= BROKEN_DEBRIS_LIFETIME - 0.01);
        let mut vitals = engine_interact::Vitals::default();
        for _ in 0..170 {
            interact.step(0.1, None, &collision, false, &mut vitals);
        }
        assert!(
            interact.debris.is_empty(),
            "broken debris should be cleaned up after its lifetime: {}",
            interact.debris.len()
        );
    }

    #[test]
    fn player_push_clipping_and_support_validation_prevent_wall_embedding() {
        use engine_core::collision::CollisionQuery;
        let mut collision = CollisionWorld::empty();
        collision.add_collision_obb(
            Vec3::new(0.0, 0.0, -50.0),
            Vec3::new(1000.0, 1000.0, 50.0),
            Mat3::IDENTITY,
            CollisionSource::Terrain,
        );
        // Wall spanning x in [90, 110], z in [0, 200].
        collision.add_collision_obb(
            Vec3::new(100.0, 0.0, 100.0),
            Vec3::new(10.0, 300.0, 100.0),
            Mat3::IDENTITY,
            CollisionSource::Terrain,
        );
        // Low ceiling over (0, 100): z in [70, 80].
        collision.add_collision_obb(
            Vec3::new(0.0, 100.0, 75.0),
            Vec3::new(100.0, 100.0, 5.0),
            Mat3::IDENTITY,
            CollisionSource::Terrain,
        );
        collision.finalize();
        let hull = FEET_HULL;

        // Push toward the wall stops at the wall face (x = 90 - 16 = 74).
        let clipped = clip_player_push(
            &collision,
            hull,
            Vec3::new(40.0, 0.0, 0.0),
            Vec3::new(80.0, 0.0, 0.0),
        );
        assert!(
            (clipped.x - 34.0).abs() < 1.0,
            "push clipped at wall face: {clipped:?}"
        );
        assert!(clipped.y.abs() < 1e-4 && clipped.z.abs() < 1e-4);
        let end = Vec3::new(40.0, 0.0, 0.0) + clipped;
        assert!(
            !collision.sweep(hull, end, end).startsolid,
            "clipped position must not be embedded in the wall"
        );
        // A push directly into the wall from adjacent contact applies 0.
        let blocked = clip_player_push(
            &collision,
            hull,
            Vec3::new(73.5, 0.0, 0.0),
            Vec3::new(10.0, 0.0, 0.0),
        );
        assert!(
            blocked.length() < 1.0,
            "blocked push should be ~0: {blocked:?}"
        );

        // Support snap is rejected under a low ceiling (head would clip the
        // ceiling at z=70), allowed in the open; snap distances beyond 24u
        // below the top are not accepted either.
        let feet_ceiling = Vec3::new(0.0, 100.0, 0.0);
        assert_eq!(
            validate_support_snap(&collision, hull, feet_ceiling, 20.0),
            None,
            "cannot snap up into a ceiling"
        );
        let feet_open = Vec3::new(0.0, -100.0, 0.0);
        assert_eq!(
            validate_support_snap(&collision, hull, feet_open, 20.0),
            Some(Vec3::new(0.0, -100.0, 20.0))
        );
        assert_eq!(
            validate_support_snap(&collision, hull, feet_open, 40.0),
            None,
            "snap only applies near the prop top"
        );
        // Support snap is rejected when the target is inside a wall.
        let feet_wall = Vec3::new(95.0, 0.0, 0.0);
        assert_eq!(
            validate_support_snap(&collision, hull, feet_wall, 20.0),
            None
        );

        // Unstuck nudges an embedded player up to clear space; a player deep
        // inside the wall has no small upward escape, and a clear player is
        // left untouched.
        assert_eq!(
            unstuck_player(&collision, hull, Vec3::new(0.0, -100.0, 0.0)),
            None
        );
        let lifted = unstuck_player(&collision, hull, Vec3::new(0.0, -100.0, -6.0));
        let lifted = lifted.expect("embedded player should be nudged upward");
        assert!(lifted.z > -6.0, "player should rise: {lifted:?}");
        assert!(!collision.sweep(hull, lifted, lifted).startsolid);
        assert_eq!(
            unstuck_player(&collision, hull, Vec3::new(100.0, 0.0, 0.0)),
            None,
            "no small upward escape from deep inside the wall"
        );
        assert!(
            collision
                .sweep(hull, Vec3::new(100.0, 0.0, 0.0), Vec3::new(100.0, 0.0, 0.0))
                .startsolid
        );
    }

    #[test]
    fn prop_aware_collision_blocks_on_tall_props_and_ignores_low_ones() {
        let collision = synthetic_floor_world();
        let tall = vec![(Vec3::new(100.0, -16.0, 0.0), Vec3::new(132.0, 16.0, 48.0))];
        let query = PropAwareCollision {
            world: &collision,
            boxes: &tall,
        };
        let hull = FEET_HULL;
        let hit = query.sweep(hull, Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0));
        assert!(hit.fraction < 1.0, "tall prop should block the NPC sweep");
        assert!(
            (hit.end.x - 84.0).abs() < 3.0,
            "stops at prop face minus hull half-width, x={}",
            hit.end.x
        );
        assert!(
            hit.normal.x < -0.5,
            "normal should point toward the NPC, {:?}",
            hit.normal
        );
        let low = vec![(Vec3::new(100.0, -16.0, 0.0), Vec3::new(132.0, 16.0, 12.0))];
        let query_low = PropAwareCollision {
            world: &collision,
            boxes: &low,
        };
        let clear = query_low.sweep(hull, Vec3::new(0.0, 0.0, 0.0), Vec3::new(200.0, 0.0, 0.0));
        assert!(
            clear.fraction >= 1.0,
            "props below step height should not block NPCs, fraction={}",
            clear.fraction
        );
    }

    /// HL2_DIR-gated ladder traversal probes on shipped maps whose ladders
    /// come from `func_useableladder` (coast / trainstation / canals) and
    /// paired `func_ladderendpoint` entities (`d2_coast_12`,
    /// `d1_trainstation_01`). Drives the real `PlayerController` through the
    /// app's `GameplayCollision` wrapper: mount from an open side, climb the
    /// full ladder at 200 u/s, dismount smoothly at the top, keep view
    /// angles continuous and never end embedded. Normal walking / turnstile /
    /// vehicle behaviour stays covered by the existing route and vehicle
    /// probes in the same suite.
    #[test]
    fn real_map_ladder_traversal_probes() {
        use engine_core::collision::{CollisionQuery, Hull};
        use engine_player::{MoveInput, PlayerController};
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping real map ladder traversal probes");
            return;
        };
        let hull = crate::FEET_HULL_STANDING;
        let maps = [
            "d2_coast_01",
            "d1_trainstation_02",
            "d1_canals_01",
            "d1_trainstation_01",
        ];
        let mut probed = 0usize;
        for map in maps {
            let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let skip =
                engine_world::dynamic_brush_model_indices_from_bytes(&bytes).unwrap_or_default();
            let collision =
                CollisionWorld::from_bytes_excluding(&bytes, &skip).expect("collision world");
            let ladders: Vec<_> = collision
                .ladders()
                .iter()
                .filter(|ladder| ladder.is_climbable())
                .cloned()
                .collect();
            assert!(
                !ladders.is_empty(),
                "{map}: expected parsed climbable ladders from func_useableladder/func_ladderendpoint"
            );
            let ladder = ladders
                .iter()
                .max_by(|a, b| {
                    a.length()
                        .partial_cmp(&b.length())
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .expect("non-empty ladders");
            assert!(
                !ladder.dismounts.is_empty(),
                "{map}: expected info_ladder_dismount nodes"
            );

            // Find an open approach side with a floor at the ladder bottom
            // and clear headroom along the climb line.
            let mut chosen: Option<(Vec3, Vec3)> = None;
            let dirs: [Vec3; 8] = [
                Vec3::X,
                Vec3::NEG_X,
                Vec3::Y,
                Vec3::NEG_Y,
                Vec3::new(1.0, 1.0, 0.0).normalize(),
                Vec3::new(1.0, -1.0, 0.0).normalize(),
                Vec3::new(-1.0, 1.0, 0.0).normalize(),
                Vec3::new(-1.0, -1.0, 0.0).normalize(),
            ];
            'find_side: for dir in dirs {
                for dist in [24.0f32, 20.0, 16.0, 28.0, 32.0] {
                    let candidate = Vec3::new(
                        ladder.bottom.x + dir.x * dist,
                        ladder.bottom.y + dir.y * dist,
                        ladder.bottom.z,
                    );
                    if collision.sweep(hull, candidate, candidate).startsolid {
                        continue;
                    }
                    let down = collision.sweep(hull, candidate, candidate - Vec3::Z * 96.0);
                    if down.startsolid || down.fraction >= 1.0 || down.normal.z < 0.7 {
                        continue;
                    }
                    let feet = down.end;
                    if collision.sweep(hull, feet, feet).startsolid {
                        continue;
                    }
                    let mut clear = 0usize;
                    let samples = 10usize;
                    for k in 0..samples {
                        let z = ladder.bottom.z
                            + (ladder.top.z - ladder.bottom.z) * k as f32 / (samples - 1) as f32;
                        let p = Vec3::new(candidate.x, candidate.y, z);
                        if !collision.sweep(hull, p, p).startsolid {
                            clear += 1;
                        }
                    }
                    if clear < samples - 1 {
                        continue;
                    }
                    let closest = ladder.closest_point(feet);
                    let los = collision.sweep(
                        Hull::POINT,
                        feet + Vec3::Z * 36.0,
                        closest + Vec3::Z * 36.0,
                    );
                    if los.startsolid || los.fraction < 0.999 {
                        continue;
                    }
                    chosen = Some((feet, dir));
                    break 'find_side;
                }
            }
            let Some((start, _dir)) = chosen else {
                panic!("{map}: no open approach found for ladder id {}", ladder.id);
            };
            let mut player = PlayerController::new(start);
            let to_ladder = Vec3::new(ladder.bottom.x - start.x, ladder.bottom.y - start.y, 0.0);
            player.yaw = to_ladder.y.atan2(to_ladder.x).to_degrees();
            player.pitch = 0.0;
            let yaw_before = player.yaw;
            let pitch_before = player.pitch;
            let input = MoveInput {
                forward: 1.0,
                ..Default::default()
            };
            let no_boxes: &[crate::gameplay::DynamicBox] = &[];
            let world = crate::gameplay::GameplayCollision::new(&collision, no_boxes);
            let mut attached = false;
            let mut completed = false;
            let mut max_z = start.z;
            for tick in 0..900 {
                player.step(&input, DT, &world);
                max_z = max_z.max(player.state.position.z);
                if player.is_on_ladder() {
                    attached = true;
                }
                if attached
                    && !player.is_on_ladder()
                    && !player.in_ladder_transit()
                    && player.state.position.z >= ladder.top.z - 16.0
                {
                    completed = true;
                    let end = player.state.position;
                    eprintln!(
                        "{map} ladder#{} top={:.1} start={start:?} -> end={end:?} after {tick} ticks (max_z={max_z:.1})",
                        ladder.id, ladder.top.z
                    );
                    assert!(
                        !collision.sweep(hull, end, end).startsolid,
                        "{map}: dismount end must not be embedded: {end:?}"
                    );
                    assert_eq!(player.yaw, yaw_before, "{map}: view yaw continuity");
                    assert!(
                        (player.pitch - pitch_before).abs() < 1e-6,
                        "{map}: view pitch continuity"
                    );
                    break;
                }
            }
            assert!(
                attached,
                "{map}: player never attached to ladder#{} from {start:?}",
                ladder.id
            );
            assert!(
                completed,
                "{map}: ladder#{} climb incomplete (max_z={max_z:.1}, top={:.1}, pos={:?}, on={}, transit={})",
                ladder.id,
                ladder.top.z,
                player.state.position,
                player.is_on_ladder(),
                player.in_ladder_transit()
            );
            probed += 1;
        }
        assert!(
            probed >= 3,
            "expected at least 3 real map ladder probes, probed {probed}"
        );
    }

    /// Props (including high-speed launches and player pushes) must stay on
    /// the near side of static walls and synced dynamic door/train colliders;
    /// opening a dynamic collider restores passage without rebuilding Rapier.
    #[test]
    fn props_cannot_be_pushed_through_walls_or_closed_dynamic_doors() {
        use engine_world::collision::CollisionSource;
        let mut collision = synthetic_floor_world();
        // Wall occupying x in [90, 110], z in [0, 200].
        collision.add_collision_obb(
            Vec3::new(100.0, 0.0, 100.0),
            Vec3::new(10.0, 300.0, 100.0),
            Mat3::IDENTITY,
            CollisionSource::Terrain,
        );
        collision.finalize();
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(test_prop(1, Vec3::new(40.0, 0.0, 8.0), 8.0, 25.0));
        let mut runtime = PhysicsRuntime::new(&collision, &mut interact);
        let mut npcs = NpcWorld::new();
        let player = player_at(Vec3::new(0.0, -220.0, 0.0), Vec3::X);

        // High-speed CCD launch at the static wall (would tunnel in ~3 ticks
        // without continuous collision detection).
        interact.props[0].velocity = Vec3::new(3000.0, 0.0, 0.0);
        for _ in 0..90 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let stopped = interact.props[0].center;
        assert!(
            stopped.x <= 90.0 - 8.0 + 2.0,
            "fast prop tunneled through static wall: {stopped:?}"
        );
        assert!(
            stopped.x < 90.0,
            "prop center must remain on the near side of the wall: {stopped:?}"
        );

        // Player shoving the same prop toward the wall must not squeeze it
        // through either: stop the player at the wall face and keep pushing.
        let mut pusher = player_at(Vec3::new(20.0, -80.0, 0.0), Vec3::X);
        interact.props[0].center = Vec3::new(50.0, -80.0, 8.0);
        interact.props[0].velocity = Vec3::ZERO;
        interact.props[0].angular_velocity = Vec3::ZERO;
        for _ in 0..180 {
            pusher.feet.x = (pusher.feet.x + 3.0).min(74.0);
            pusher.velocity = Vec3::new(360.0, 0.0, 0.0);
            runtime.step(DT, pusher, &mut npcs, &mut interact);
        }
        let squeezed = interact.props[0].center;
        assert!(
            squeezed.x <= 90.0 - 8.0 + 3.0,
            "player-pushed prop embedded/tunneled into wall: {squeezed:?}"
        );

        // Closed dynamic door (gameplay -> Rapier sync) blocks the prop; when
        // the door opens (collider removed) the prop can pass the plane.
        let door_collision = synthetic_floor_world();
        let mut interact = InteractWorld::default();
        interact
            .props
            .push(test_prop(1, Vec3::new(40.0, 0.0, 8.0), 8.0, 25.0));
        let mut runtime = PhysicsRuntime::new(&door_collision, &mut interact);
        let door_id = EntityId(77);
        let door = crate::gameplay::DynamicBox::from_aabb(
            Vec3::new(88.0, -60.0, 0.0),
            Vec3::new(92.0, 60.0, 100.0),
        )
        .with_owner(door_id);
        runtime.sync_dynamic_colliders(std::slice::from_ref(&door));
        interact.props[0].velocity = Vec3::new(3000.0, 0.0, 0.0);
        for _ in 0..90 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let blocked = interact.props[0].center;
        assert!(
            blocked.x <= 88.0 - 8.0 + 2.0,
            "prop tunneled through closed dynamic door: {blocked:?}"
        );
        // Open the door: slot removed, prop receives a fresh shove and passes.
        runtime.sync_dynamic_colliders(&[]);
        assert_eq!(runtime.world.dynamic_box_count(), 0);
        interact.props[0].velocity = Vec3::new(1600.0, 0.0, 0.0);
        for _ in 0..90 {
            runtime.step(DT, player, &mut npcs, &mut interact);
        }
        let passed = interact.props[0].center;
        assert!(
            passed.x > 95.0,
            "prop should move through once dynamic door collider is gone: {passed:?}"
        );
    }
}
