//! Rapier-backed physics world facade (Hammer units, Z-up).

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use engine_core::collision::Hull;
use engine_world::CollisionWorld;
use glam::{Mat3, Quat, Vec3};
use rapier3d::prelude::*;

use crate::conv::{quat_from, quat_to, vec_from, vec_to};

/// Opaque handle to a body owned by a [`PhysicsWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BodyHandle(pub(crate) RigidBodyHandle);

impl BodyHandle {
    /// Raw arena index (stable for the lifetime of the body).
    pub fn index(self) -> usize {
        self.0.into_raw_parts().0 as usize
    }
}

/// Opaque handle to a joint owned by a [`PhysicsWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JointHandle(pub(crate) ImpulseJointHandle);

/// Rigid-body simulation kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyKind {
    Dynamic,
    Fixed,
    /// Kinematic body moved by setting a target velocity each tick.
    KinematicVelocity,
    /// Kinematic body teleported to an explicit position each tick.
    KinematicPosition,
}

/// Collider shape description (all in the body's local frame, Z-up).
#[derive(Debug, Clone)]
pub enum ShapeDesc {
    /// Axis-aligned box in the body frame.
    Box {
        half_extents: Vec3,
    },
    Ball {
        radius: f32,
    },
    /// Capsule along the local Z axis (total height = `2*half_height + 2*radius`).
    Capsule {
        half_height: f32,
        radius: f32,
    },
    /// Cylinder along the local Z axis (total height = `2*half_height`).
    Cylinder {
        half_height: f32,
        radius: f32,
    },
    /// Convex hull of local-space points.
    ConvexHull {
        points: Vec<Vec3>,
    },
    /// Triangle mesh in local space (static/kinematic bodies only).
    Trimesh {
        vertices: Vec<Vec3>,
        indices: Vec<u32>,
    },
}

impl ShapeDesc {
    pub fn cuboid(half_extents: Vec3) -> Self {
        Self::Box { half_extents }
    }
}

/// Full description of a rigid body + its single collider.
#[derive(Debug, Clone)]
pub struct BodyDesc {
    pub kind: BodyKind,
    pub shape: ShapeDesc,
    /// Body origin (for box shapes: box center) in world space.
    pub position: Vec3,
    pub rotation: Quat,
    pub linvel: Vec3,
    pub angvel: Vec3,
    /// Explicit mass. When `None`, mass is derived from `density * volume`.
    pub mass: Option<f32>,
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub gravity_scale: f32,
    pub ccd: bool,
    pub can_sleep: bool,
    /// Spawn sleeping (useful for authored map props that should not wake
    /// until touched).
    pub start_asleep: bool,
    /// Enable collision/contact-force events for this body.
    pub events: bool,
    /// Minimum contact force magnitude reported for `events` bodies.
    pub contact_force_threshold: f32,
    pub user_data: u64,
}

impl BodyDesc {
    pub fn dynamic(shape: ShapeDesc, position: Vec3) -> Self {
        Self {
            kind: BodyKind::Dynamic,
            shape,
            position,
            rotation: Quat::IDENTITY,
            linvel: Vec3::ZERO,
            angvel: Vec3::ZERO,
            mass: None,
            density: 0.001,
            friction: 0.6,
            restitution: 0.2,
            linear_damping: 0.05,
            angular_damping: 0.3,
            gravity_scale: 1.0,
            ccd: true,
            can_sleep: true,
            start_asleep: false,
            events: true,
            contact_force_threshold: 40_000.0,
            user_data: 0,
        }
    }

    pub fn fixed(shape: ShapeDesc, position: Vec3) -> Self {
        let mut desc = Self::dynamic(shape, position);
        desc.kind = BodyKind::Fixed;
        desc.ccd = false;
        desc.events = false;
        desc
    }

    pub fn kinematic(shape: ShapeDesc, position: Vec3, kind: BodyKind) -> Self {
        let mut desc = Self::dynamic(shape, position);
        desc.kind = kind;
        desc.ccd = false;
        desc.events = false;
        desc
    }

    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    pub fn with_mass(mut self, mass: f32) -> Self {
        self.mass = Some(mass);
        self
    }

    pub fn with_friction(mut self, friction: f32) -> Self {
        self.friction = friction;
        self
    }

    pub fn with_restitution(mut self, restitution: f32) -> Self {
        self.restitution = restitution;
        self
    }

    pub fn with_velocity(mut self, linvel: Vec3, angvel: Vec3) -> Self {
        self.linvel = linvel;
        self.angvel = angvel;
        self
    }

    pub fn with_gravity_scale(mut self, scale: f32) -> Self {
        self.gravity_scale = scale;
        self
    }

    pub fn with_damping(mut self, linear: f32, angular: f32) -> Self {
        self.linear_damping = linear;
        self.angular_damping = angular;
        self
    }

    pub fn with_ccd(mut self, ccd: bool) -> Self {
        self.ccd = ccd;
        self
    }

    pub fn with_start_asleep(mut self, asleep: bool) -> Self {
        self.start_asleep = asleep;
        self
    }

    pub fn with_events(mut self, events: bool) -> Self {
        self.events = events;
        self
    }

    pub fn with_user_data(mut self, data: u64) -> Self {
        self.user_data = data;
        self
    }
}

/// Snapshot of one body's kinematic state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyState {
    pub position: Vec3,
    pub rotation: Quat,
    pub linvel: Vec3,
    pub angvel: Vec3,
    pub mass: f32,
    pub sleeping: bool,
    pub dynamic: bool,
    pub user_data: u64,
}

/// Description of a constraint between two bodies. Anchors are world-space
/// points at construction time and are converted to body-local anchors.
#[derive(Debug, Clone)]
pub enum JointDesc {
    /// Rigid weld.
    Fixed {
        a: BodyHandle,
        b: BodyHandle,
        anchor: Vec3,
    },
    /// Hinge around a world-space axis.
    Revolute {
        a: BodyHandle,
        b: BodyHandle,
        anchor: Vec3,
        axis: Vec3,
        /// Optional angular limits in radians `(min, max)`.
        limits: Option<(f32, f32)>,
    },
    /// Ball-and-socket (3 rotational DOF).
    Spherical {
        a: BodyHandle,
        b: BodyHandle,
        anchor: Vec3,
    },
    /// Rope / maximum length constraint between two anchors.
    Rope {
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        max_length: f32,
    },
    /// Spring between two anchors with a rest length.
    Spring {
        a: BodyHandle,
        b: BodyHandle,
        anchor_a: Vec3,
        anchor_b: Vec3,
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    },
}

/// Ray cast hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// Dynamic/kinematic body hit, or `None` for static world colliders.
    pub body: Option<BodyHandle>,
    pub point: Vec3,
    pub normal: Vec3,
    /// Distance along the (normalized) ray direction.
    pub toi: f32,
}

/// Physics events collected during the last [`PhysicsWorld::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PhysicsEvent {
    CollisionStarted {
        a: Option<BodyHandle>,
        b: Option<BodyHandle>,
    },
    CollisionStopped {
        a: Option<BodyHandle>,
        b: Option<BodyHandle>,
    },
    ContactForce {
        a: Option<BodyHandle>,
        b: Option<BodyHandle>,
        /// Total contact force magnitude (mass * units / s²).
        magnitude: f32,
    },
}

/// Counts from building static colliders off a [`CollisionWorld`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StaticBuildReport {
    pub brushes: usize,
    pub brush_fallbacks: usize,
    pub obbs: usize,
    pub triangle_colliders: usize,
    pub triangles: usize,
}

struct EventCollector {
    events: Mutex<Vec<PhysicsEvent>>,
}

impl EventCollector {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }

    fn take(&self) -> Vec<PhysicsEvent> {
        std::mem::take(&mut *self.events.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl EventHandler for EventCollector {
    fn handle_collision_event(
        &self,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        event: CollisionEvent,
        _contact_pair: Option<&ContactPair>,
    ) {
        let (handles, started) = match event {
            CollisionEvent::Started(a, b, _) => ((a, b), true),
            CollisionEvent::Stopped(a, b, _) => ((a, b), false),
        };
        let map = |c: ColliderHandle| -> Option<Option<BodyHandle>> {
            let collider = colliders.get(c)?;
            Some(collider.parent().and_then(|p| {
                bodies
                    .get(p)
                    .filter(|b| b.is_dynamic_or_kinematic())
                    .map(|_| BodyHandle(p))
            }))
        };
        let (Some(a), Some(b)) = (map(handles.0), map(handles.1)) else {
            return;
        };
        if a.is_none() && b.is_none() {
            return;
        }
        let ev = if started {
            PhysicsEvent::CollisionStarted { a, b }
        } else {
            PhysicsEvent::CollisionStopped { a, b }
        };
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(ev);
    }

    fn handle_contact_force_event(
        &self,
        _dt: f32,
        bodies: &RigidBodySet,
        colliders: &ColliderSet,
        contact_pair: &ContactPair,
        total_force_magnitude: f32,
    ) {
        let map = |c: ColliderHandle| -> Option<Option<BodyHandle>> {
            let collider = colliders.get(c)?;
            Some(collider.parent().and_then(|p| {
                bodies
                    .get(p)
                    .filter(|b| b.is_dynamic_or_kinematic())
                    .map(|_| BodyHandle(p))
            }))
        };
        let (Some(a), Some(b)) = (map(contact_pair.collider1), map(contact_pair.collider2)) else {
            return;
        };
        if a.is_none() && b.is_none() {
            return;
        }
        self.events
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(PhysicsEvent::ContactForce {
                a,
                b,
                magnitude: total_force_magnitude,
            });
    }

    fn handle_soft_body_tear_event(&self, _soft_bodies: &SoftBodySet, _event: &SoftBodyTearEvent) {}
}

/// Deterministic fixed-step rigid-body world.
pub struct PhysicsWorld {
    inner: PhysicsWorldRapier,
    events: Vec<PhysicsEvent>,
    collector: EventCollector,
    time: f32,
    steps: u64,
    /// Solver iterations per step.
    solver_iterations: usize,
    /// Flag stored in `BodyState::dynamic` etc. derived on demand.
    body_user_data: HashMap<BodyHandle, u64>,
    /// Static collider handles created from each BSP brush model
    /// (`PhysicsBrushExport::model_index`) so runtime-disabled brush models
    /// (destroyed breakable brushes) can be removed without rebuilding.
    static_brush_colliders: HashMap<u32, Vec<ColliderHandle>>,
    /// Runtime-synced solid boxes (closed doors, func_brush blockers, train
    /// interior slabs) keyed by a stable caller slot so moving doors push
    /// props/ragdolls as their collider pose updates.
    dynamic_boxes: HashMap<u32, (ColliderHandle, Vec3, Vec3, Mat3)>,
}

// Alias so the public struct name `PhysicsWorld` does not clash with the
// Rapier type of the same name in the `prelude` import.
use rapier3d::prelude::PhysicsWorld as PhysicsWorldRapier;

impl Default for PhysicsWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl PhysicsWorld {
    /// Create an empty physics world with Source gravity (Z-up, -600 u/s²).
    pub fn new() -> Self {
        Self::with_gravity(crate::GRAVITY)
    }

    pub fn with_gravity(gravity: Vec3) -> Self {
        let mut inner = PhysicsWorldRapier::new();
        inner.gravity = vec_to(gravity);
        inner.integration_parameters.dt = 1.0 / 120.0;
        inner.integration_parameters.num_solver_iterations = 8;
        // Hammer-unit tolerances: Rapier defaults are tuned for meters.
        inner.integration_parameters.normalized_allowed_linear_error = 0.005;
        inner
            .integration_parameters
            .normalized_max_corrective_velocity = 4.0;
        inner.integration_parameters.normalized_prediction_distance = 0.01;
        // Rapier 0.36 caps body velocities at `normalized_max_linear_velocity *
        // length_unit` (default 400 u/s, tuned for meters). Hammer units need
        // launches (1150 u/s), explosions and long falls well above that.
        inner.integration_parameters.normalized_max_linear_velocity = 20_000.0;
        inner.integration_parameters.max_ccd_substeps = 4;
        Self {
            inner,
            events: Vec::new(),
            collector: EventCollector::new(),
            time: 0.0,
            steps: 0,
            solver_iterations: 8,
            body_user_data: HashMap::new(),
            static_brush_colliders: HashMap::new(),
            dynamic_boxes: HashMap::new(),
        }
    }

    /// Build static colliders (brushes, prop OBBs, triangles) from a
    /// collision world.
    pub fn from_collision_world(collision: &CollisionWorld) -> (Self, StaticBuildReport) {
        let mut world = Self::new();
        let report = world.add_collision_world(collision);
        (world, report)
    }

    /// Add a wall/floor static box.
    pub fn add_static_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        friction: f32,
        restitution: f32,
    ) -> ColliderHandle {
        let builder = ColliderBuilder::cuboid(half_extents.x, half_extents.y, half_extents.z)
            .position(Pose::from_parts(vec_to(center), quat_to(rotation)))
            .friction(friction)
            .restitution(restitution);
        self.inner.colliders.insert(builder.build())
    }

    /// Add a static sphere collider.
    pub fn add_static_ball(&mut self, center: Vec3, radius: f32) -> ColliderHandle {
        let p = vec_to(center);
        let builder = ColliderBuilder::ball(radius)
            .position(Pose::from_parts(p, Rotation::IDENTITY))
            .friction(0.8)
            .restitution(0.0);
        self.inner.colliders.insert(builder.build())
    }

    /// Add a convex hull static collider from world-space points.
    pub fn add_static_convex_hull(&mut self, points: &[Vec3]) -> Option<ColliderHandle> {
        let pts: Vec<_> = points.iter().map(|p| vec_to(*p)).collect();
        let builder = ColliderBuilder::convex_hull(&pts)?
            .friction(0.8)
            .restitution(0.0);
        Some(self.inner.colliders.insert(builder.build()))
    }

    /// Add a terrain/mesh static trimesh from world-space triangles.
    pub fn add_static_trimesh(
        &mut self,
        vertices: &[Vec3],
        indices: &[u32],
    ) -> Option<ColliderHandle> {
        let verts: Vec<_> = vertices.iter().map(|v| vec_to(*v)).collect();
        let tris: Vec<[u32; 3]> = indices
            .chunks_exact(3)
            .filter(|c| {
                c[0] < vertices.len() as u32
                    && c[1] < vertices.len() as u32
                    && c[2] < vertices.len() as u32
            })
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        if tris.is_empty() {
            return None;
        }
        let builder = ColliderBuilder::trimesh(verts, tris)
            .ok()?
            .friction(0.8)
            .restitution(0.0);
        Some(self.inner.colliders.insert(builder.build()))
    }

    /// Convert a [`CollisionWorld`] export into static Rapier colliders.
    pub fn add_collision_world(&mut self, collision: &CollisionWorld) -> StaticBuildReport {
        let export = collision.physics_export();
        let mut report = StaticBuildReport::default();
        for obb in &export.obbs {
            if !obb.center.is_finite() || !obb.half.is_finite() || obb.half.min_element() <= 0.0 {
                continue;
            }
            let rot = Quat::from_mat3(&obb.rotation);
            self.add_static_box(obb.center, obb.half, rot, 0.8, 0.05);
            report.obbs += 1;
        }
        for brush in &export.brushes {
            if !brush.mins.is_finite() || !brush.maxs.is_finite() {
                continue;
            }
            let points = convex_vertices_from_planes(&brush.planes);
            let convex = if points.len() >= 4 {
                let pts: Vec<_> = points.iter().map(|p| vec_to(*p)).collect();
                ColliderBuilder::convex_hull(&pts)
                    .map(|builder| builder.friction(0.8).restitution(0.05).build())
            } else {
                None
            };
            let (handle, fallback) = match convex {
                Some(collider) => (self.inner.colliders.insert(collider), false),
                None => {
                    let center = (brush.mins + brush.maxs) * 0.5;
                    let half = ((brush.maxs - brush.mins) * 0.5).max(Vec3::splat(0.5));
                    let builder = ColliderBuilder::cuboid(half.x, half.y, half.z)
                        .position(Pose::from_parts(vec_to(center), Rotation::IDENTITY))
                        .friction(0.8)
                        .restitution(0.05);
                    (self.inner.colliders.insert(builder.build()), true)
                }
            };
            self.static_brush_colliders
                .entry(brush.model_index)
                .or_default()
                .push(handle);
            if fallback {
                report.brush_fallbacks += 1;
            }
            report.brushes += 1;
        }
        // Terrain + prop triangles as one welded trimesh.
        if !export.triangles.is_empty() {
            let mut lookup: HashMap<[i32; 3], u32> = HashMap::new();
            let mut verts: Vec<Vec3> = Vec::new();
            let mut indices: Vec<u32> = Vec::with_capacity(export.triangles.len() * 3);
            for tri in &export.triangles {
                if tri.iter().any(|v| !v.is_finite()) {
                    continue;
                }
                for v in tri {
                    let key = [
                        (v.x * 64.0).round() as i32,
                        (v.y * 64.0).round() as i32,
                        (v.z * 64.0).round() as i32,
                    ];
                    let index = *lookup.entry(key).or_insert_with(|| {
                        let i = verts.len() as u32;
                        verts.push(*v);
                        i
                    });
                    indices.push(index);
                }
            }
            let tri_count = indices.len() / 3;
            if tri_count > 0 {
                let rverts: Vec<_> = verts.iter().map(|v| vec_to(*v)).collect();
                let rtris: Vec<[u32; 3]> = indices
                    .chunks_exact(3)
                    .map(|c| [c[0], c[1], c[2]])
                    .collect();
                if let Ok(builder) = ColliderBuilder::trimesh(rverts, rtris) {
                    self.inner
                        .colliders
                        .insert(builder.friction(0.8).restitution(0.0).build());
                    report.triangle_colliders += 1;
                    report.triangles += tri_count;
                }
            }
        }
        report
    }

    /// Remove every static Rapier collider created from BSP brush model
    /// `model_index` (e.g. a destroyed `func_breakable`/`func_breakable_surf`
    /// entity model `*N`). Returns the number of colliders removed (`0` when
    /// the model has none / was already removed). Dynamic bodies stay alive;
    /// subsequent steps no longer collide with the removed brush geometry.
    pub fn remove_static_brush_model(&mut self, model_index: u32) -> usize {
        let Some(handles) = self.static_brush_colliders.remove(&model_index) else {
            return 0;
        };
        let mut removed = 0usize;
        for handle in handles {
            if self.inner.remove_collider(handle).is_some() {
                removed += 1;
            }
        }
        removed
    }

    /// Sync the current set of dynamic solid boxes `(slot, center,
    /// half_extents, rotation)`. Unchanged boxes keep their existing Rapier
    /// collider; moved boxes are recreated in place; removed slots drop their
    /// collider. Returns the number of live dynamic boxes.
    pub fn sync_dynamic_boxes(&mut self, boxes: &[(u32, Vec3, Vec3, Mat3)]) -> usize {
        let mut seen = HashSet::with_capacity(boxes.len());
        for &(slot, center, half, rotation) in boxes {
            if !center.is_finite()
                || !half.is_finite()
                || !rotation.is_finite()
                || half.min_element() <= 0.0
            {
                continue;
            }
            seen.insert(slot);
            let unchanged = self.dynamic_boxes.get(&slot).is_some_and(
                |(_, old_center, old_half, old_rotation)| {
                    *old_center == center && *old_half == half && *old_rotation == rotation
                },
            );
            if unchanged {
                continue;
            }
            if let Some((old, _, _, _)) = self.dynamic_boxes.remove(&slot) {
                self.inner.remove_collider(old);
            }
            let quat = Quat::from_mat3(&rotation);
            let handle = self.add_static_box(center, half, quat, 0.8, 0.05);
            self.dynamic_boxes
                .insert(slot, (handle, center, half, rotation));
        }
        let stale: Vec<u32> = self
            .dynamic_boxes
            .keys()
            .copied()
            .filter(|slot| !seen.contains(slot))
            .collect();
        for slot in stale {
            if let Some((old, _, _, _)) = self.dynamic_boxes.remove(&slot) {
                self.inner.remove_collider(old);
            }
        }
        self.dynamic_boxes.len()
    }

    /// Number of currently synced dynamic static-box colliders.
    pub fn dynamic_box_count(&self) -> usize {
        self.dynamic_boxes.len()
    }

    // -----------------------------------------------------------------
    // Bodies
    // -----------------------------------------------------------------

    /// Add a body from a [`BodyDesc`].
    pub fn add_body(&mut self, desc: &BodyDesc) -> Option<BodyHandle> {
        if !desc.position.is_finite()
            || !desc.rotation.is_finite()
            || !desc.linvel.is_finite()
            || !desc.angvel.is_finite()
        {
            return None;
        }
        let rotation = desc.rotation.normalize();
        if !rotation.is_finite() {
            return None;
        }
        let collider_builder = build_collider(&desc.shape)?;
        let rb_builder = match desc.kind {
            BodyKind::Dynamic => RigidBodyBuilder::dynamic(),
            BodyKind::Fixed => RigidBodyBuilder::fixed(),
            BodyKind::KinematicVelocity => RigidBodyBuilder::kinematic_velocity_based(),
            BodyKind::KinematicPosition => RigidBodyBuilder::kinematic_position_based(),
        }
        .pose(Pose::from_parts(vec_to(desc.position), quat_to(rotation)))
        .linear_damping(desc.linear_damping.max(0.0))
        .angular_damping(desc.angular_damping.max(0.0))
        .can_sleep(desc.can_sleep && desc.kind == BodyKind::Dynamic)
        .gravity_scale(desc.gravity_scale)
        .ccd_enabled(desc.ccd && desc.kind == BodyKind::Dynamic)
        .user_data(desc.user_data as u128);
        let rb_builder = if desc.kind == BodyKind::Dynamic {
            rb_builder
                .linvel(vec_to(desc.linvel))
                .angvel(vec_to(desc.angvel))
        } else {
            rb_builder
        };
        let rb = self.inner.insert_body(rb_builder);
        let handle = BodyHandle(rb);

        let mut cb = collider_builder
            .friction(desc.friction.max(0.0))
            .restitution(desc.restitution.clamp(0.0, 1.5));
        if let Some(mass) = desc.mass.filter(|m| m.is_finite() && *m > 0.0) {
            cb = cb.mass(mass);
        } else {
            cb = cb.density(desc.density.max(0.000_001));
        }
        if desc.events {
            // Contact-force events only make sense for dynamic bodies, but
            // collision start/stop events are also useful on kinematic bodies
            // (launched props hitting NPC proxies).
            let threshold = if desc.kind == BodyKind::Dynamic {
                desc.contact_force_threshold.max(1.0)
            } else {
                f32::MAX
            };
            cb = cb
                .active_events(ActiveEvents::COLLISION_EVENTS | ActiveEvents::CONTACT_FORCE_EVENTS)
                .contact_force_event_threshold(threshold);
        }
        let collider = cb.build();
        self.inner
            .colliders
            .insert_with_parent(collider, rb, &mut self.inner.bodies);
        self.body_user_data.insert(handle, desc.user_data);
        if desc.start_asleep && desc.kind == BodyKind::Dynamic {
            if let Some(body) = self.inner.bodies.get_mut(rb) {
                body.sleep();
            }
        }
        Some(handle)
    }

    /// Convenience: add a dynamic box with explicit mass.
    pub fn add_dynamic_box(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Quat,
        mass: f32,
    ) -> Option<BodyHandle> {
        let desc = BodyDesc::dynamic(ShapeDesc::Box { half_extents }, center)
            .with_rotation(rotation)
            .with_mass(mass);
        self.add_body(&desc)
    }

    /// Remove a body and its colliders + attached joints.
    pub fn remove_body(&mut self, handle: BodyHandle) -> bool {
        self.body_user_data.remove(&handle);
        self.inner.remove_body(handle.0).is_some()
    }

    pub fn contains_body(&self, handle: BodyHandle) -> bool {
        self.inner.bodies.get(handle.0).is_some()
    }

    /// Iterate all body handles (stable arena order).
    pub fn body_handles(&self) -> Vec<BodyHandle> {
        let mut handles: Vec<BodyHandle> = self
            .inner
            .bodies
            .iter()
            .map(|(h, _)| BodyHandle(h))
            .collect();
        handles.sort_by_key(|h| h.index());
        handles
    }

    /// Dynamic body handles only.
    pub fn dynamic_body_handles(&self) -> Vec<BodyHandle> {
        self.body_handles()
            .into_iter()
            .filter(|h| self.inner.bodies.get(h.0).is_some_and(|b| b.is_dynamic()))
            .collect()
    }

    pub fn body_state(&self, handle: BodyHandle) -> Option<BodyState> {
        let body = self.inner.bodies.get(handle.0)?;
        Some(BodyState {
            position: vec_from(body.translation()),
            rotation: quat_from(*body.rotation()),
            linvel: vec_from(body.linvel()),
            angvel: vec_from(body.angvel()),
            mass: body.mass(),
            sleeping: body.is_sleeping(),
            dynamic: body.is_dynamic(),
            user_data: body.user_data as u64,
        })
    }

    pub fn body_mass(&self, handle: BodyHandle) -> f32 {
        self.inner
            .bodies
            .get(handle.0)
            .map(|b| b.mass())
            .unwrap_or(0.0)
    }

    pub fn is_sleeping(&self, handle: BodyHandle) -> bool {
        self.inner
            .bodies
            .get(handle.0)
            .is_some_and(|b| b.is_sleeping())
    }

    pub fn is_dynamic(&self, handle: BodyHandle) -> bool {
        self.inner
            .bodies
            .get(handle.0)
            .is_some_and(|b| b.is_dynamic())
    }

    pub fn wake_up(&mut self, handle: BodyHandle) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.wake_up(true);
        }
    }

    /// Teleport a body to `position`/`rotation`, zero its velocities and put
    /// it back to sleep without waking it (used to keep authored map props
    /// frozen at their spawn pose until something disturbs them).
    pub fn freeze_body(&mut self, handle: BodyHandle, position: Vec3, rotation: Quat) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            let rotation = rotation.normalize();
            // Already frozen at this pose: avoid redundant pose/velocity
            // setters in the fixed-step hot path.
            if body.is_sleeping()
                && vec_from(body.translation()).distance_squared(position) < 1e-8
                && quat_from(*body.rotation()).dot(rotation).abs() >= 0.99995
                && vec_from(body.linvel()).length_squared() < 1e-8
                && vec_from(body.angvel()).length_squared() < 1e-8
            {
                return;
            }
            body.set_position(Pose::from_parts(vec_to(position), quat_to(rotation)), false);
            body.set_linvel(Vector::ZERO, false);
            body.set_angvel(Vector::ZERO, false);
            body.sleep();
        }
    }

    pub fn sleep(&mut self, handle: BodyHandle) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.sleep();
        }
    }

    pub fn set_position(&mut self, handle: BodyHandle, position: Vec3) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            let wake = body.is_dynamic();
            body.set_translation(vec_to(position), wake);
        }
    }

    pub fn set_rotation(&mut self, handle: BodyHandle, rotation: Quat) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            let wake = body.is_dynamic();
            body.set_rotation(quat_to(rotation.normalize()), wake);
        }
    }

    pub fn set_transform(&mut self, handle: BodyHandle, position: Vec3, rotation: Quat) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_position(
                Pose::from_parts(vec_to(position), quat_to(rotation.normalize())),
                body.is_dynamic() && !body.is_sleeping(),
            );
        }
    }

    pub fn set_linvel(&mut self, handle: BodyHandle, velocity: Vec3) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_linvel(vec_to(velocity), true);
        }
    }

    pub fn set_angvel(&mut self, handle: BodyHandle, velocity: Vec3) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_angvel(vec_to(velocity), true);
        }
    }

    pub fn set_gravity_scale(&mut self, handle: BodyHandle, scale: f32) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_gravity_scale(scale, true);
        }
    }

    pub fn set_ccd(&mut self, handle: BodyHandle, enabled: bool) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.enable_ccd(enabled);
        }
    }

    pub fn set_linear_damping(&mut self, handle: BodyHandle, damping: f32) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_linear_damping(damping.max(0.0));
        }
    }

    pub fn set_angular_damping(&mut self, handle: BodyHandle, damping: f32) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0) {
            body.set_angular_damping(damping.max(0.0));
        }
    }

    /// Apply an impulse at a world-space `point` (or center of mass when
    /// `None`). Wakes the body.
    pub fn apply_impulse(&mut self, handle: BodyHandle, impulse: Vec3, point: Option<Vec3>) {
        let Some(body) = self.inner.bodies.get_mut(handle.0) else {
            return;
        };
        if !body.is_dynamic() || !impulse.is_finite() {
            return;
        }
        match point {
            Some(point) if point.is_finite() => {
                body.apply_impulse_at_point(vec_to(impulse), vec_to(point), true);
            }
            _ => body.apply_impulse(vec_to(impulse), true),
        }
    }

    /// Apply an angular impulse (world-space axis * magnitude).
    pub fn apply_torque_impulse(&mut self, handle: BodyHandle, impulse: Vec3) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0)
            && body.is_dynamic()
            && impulse.is_finite()
        {
            body.apply_torque_impulse(vec_to(impulse), true);
        }
    }

    /// Apply a continuous force (cleared after the next step in Rapier).
    pub fn apply_force(&mut self, handle: BodyHandle, force: Vec3) {
        if let Some(body) = self.inner.bodies.get_mut(handle.0)
            && body.is_dynamic()
            && force.is_finite()
        {
            body.add_force(vec_to(force), true);
        }
    }

    /// World-space AABB of all colliders attached to a body.
    pub fn body_aabb(&self, handle: BodyHandle) -> Option<(Vec3, Vec3)> {
        let body = self.inner.bodies.get(handle.0)?;
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        let mut found = false;
        for collider_handle in body.colliders() {
            if let Some(collider) = self.inner.colliders.get(*collider_handle) {
                let aabb = collider.compute_aabb();
                mins = mins.min(vec_from(aabb.mins));
                maxs = maxs.max(vec_from(aabb.maxs));
                found = true;
            }
        }
        found.then_some((mins, maxs))
    }

    /// Radial explosion impulse: every dynamic body within `radius` of
    /// `center` receives an impulse away from the blast (linearly attenuated
    /// by distance, with a slight upward bias) applied near its center.
    /// Returns the number of bodies affected.
    pub fn apply_explosion(&mut self, center: Vec3, radius: f32, strength: f32) -> usize {
        if !center.is_finite() || !radius.is_finite() || radius <= 0.0 || !strength.is_finite() {
            return 0;
        }
        let handles = self.dynamic_body_handles();
        let mut affected = 0;
        for handle in handles {
            let Some(state) = self.body_state(handle) else {
                continue;
            };
            let delta = state.position - center;
            let dist = delta.length();
            if dist > radius {
                continue;
            }
            let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
            let dir = if dist > 1e-3 { delta / dist } else { Vec3::Z };
            let dir = (dir + Vec3::Z * 0.35).normalize_or_zero();
            // Scale by mass so light and heavy props both launch credibly,
            // heavier ones slightly slower.
            let impulse = dir * strength * falloff * state.mass.powf(0.75).max(1.0) * 0.5;
            self.apply_impulse(handle, impulse, Some(state.position));
            self.apply_torque_impulse(handle, impulse.cross(dir) * 0.1);
            affected += 1;
        }
        affected
    }

    // -----------------------------------------------------------------
    // Queries
    // -----------------------------------------------------------------

    /// Cast a ray. `exclude` skips a body (e.g. the holder of the gravity
    /// gun). `solid` controls whether a ray starting inside a shape hits
    /// at toi 0 or exits.
    pub fn raycast(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        solid: bool,
        exclude: Option<BodyHandle>,
    ) -> Option<RayHit> {
        if !origin.is_finite() || !dir.is_finite() || !max_dist.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let len = dir.length();
        if len < 1e-6 {
            return None;
        }
        let dir_n = dir / len;
        let ray = Ray::new(vec_to(origin), vec_to(dir_n));
        let filter = QueryFilter {
            exclude_rigid_body: exclude.map(|h| h.0),
            ..QueryFilter::default()
        };
        let (collider_handle, inter) =
            self.inner
                .cast_ray_and_get_normal(&ray, max_dist * len, solid, filter)?;
        let collider = self.inner.colliders.get(collider_handle)?;
        let body = collider.parent().and_then(|p| {
            self.inner
                .bodies
                .get(p)
                .filter(|b| b.is_dynamic_or_kinematic())
                .map(|_| BodyHandle(p))
        });
        Some(RayHit {
            body,
            point: origin + dir_n * inter.time_of_impact,
            normal: vec_from(inter.normal),
            toi: inter.time_of_impact,
        })
    }

    /// Ray cast that only reports dynamic bodies (used by the gravity gun
    /// and NPC targeting).
    pub fn raycast_dynamic(
        &self,
        origin: Vec3,
        dir: Vec3,
        max_dist: f32,
        exclude: Option<BodyHandle>,
    ) -> Option<RayHit> {
        let hit = self.raycast(origin, dir, max_dist, true, exclude)?;
        if hit.body.is_some() { Some(hit) } else { None }
    }

    /// Dynamic bodies intersecting a shape at `position`/`rotation`.
    pub fn intersect_shape(
        &self,
        shape: &ShapeDesc,
        position: Vec3,
        rotation: Quat,
    ) -> Vec<BodyHandle> {
        let Some(shared) = build_shared_shape(shape) else {
            return Vec::new();
        };
        let pose = Pose::from_parts(vec_to(position), quat_to(rotation));
        let filter = QueryFilter {
            flags: QueryFilterFlags::ONLY_DYNAMIC,
            ..QueryFilter::default()
        };
        let mut out: Vec<BodyHandle> = Vec::new();
        for (collider_handle, _collider) in self.inner.intersect_shape(pose, &*shared, filter) {
            if let Some(collider) = self.inner.colliders.get(collider_handle)
                && let Some(parent) = collider.parent()
            {
                let h = BodyHandle(parent);
                if !out.contains(&h) {
                    out.push(h);
                }
            }
        }
        out.sort_by_key(|h| h.index());
        out
    }

    /// Dynamic bodies whose AABB overlaps `[mins, maxs]`.
    pub fn dynamic_bodies_in_aabb(&self, mins: Vec3, maxs: Vec3) -> Vec<BodyHandle> {
        if !mins.is_finite() || !maxs.is_finite() {
            return Vec::new();
        }
        let center = (mins + maxs) * 0.5;
        let half = ((maxs - mins) * 0.5).max(Vec3::splat(0.05));
        self.intersect_shape(
            &ShapeDesc::Box { half_extents: half },
            center,
            Quat::IDENTITY,
        )
    }

    // -----------------------------------------------------------------
    // Joints
    // -----------------------------------------------------------------

    /// Create a joint between two bodies. Returns `None` when either body
    /// is missing or the description is invalid (e.g. non-finite anchors).
    pub fn add_joint(&mut self, desc: &JointDesc) -> Option<JointHandle> {
        let (ha, hb, world_a, world_b, kind) = match desc {
            JointDesc::Fixed { a, b, anchor } => (*a, *b, *anchor, *anchor, JointKind::Fixed),
            JointDesc::Revolute {
                a,
                b,
                anchor,
                axis,
                limits,
            } => (
                *a,
                *b,
                *anchor,
                *anchor,
                JointKind::Revolute {
                    axis: *axis,
                    limits: *limits,
                },
            ),
            JointDesc::Spherical { a, b, anchor } => {
                (*a, *b, *anchor, *anchor, JointKind::Spherical)
            }
            JointDesc::Rope {
                a,
                b,
                anchor_a,
                anchor_b,
                max_length,
            } => (*a, *b, *anchor_a, *anchor_b, JointKind::Rope(*max_length)),
            JointDesc::Spring {
                a,
                b,
                anchor_a,
                anchor_b,
                rest_length,
                stiffness,
                damping,
            } => (
                *a,
                *b,
                *anchor_a,
                *anchor_b,
                JointKind::Spring {
                    rest_length: *rest_length,
                    stiffness: *stiffness,
                    damping: *damping,
                },
            ),
        };
        if !world_a.is_finite() || !world_b.is_finite() {
            return None;
        }
        let body_a = self.inner.bodies.get(ha.0)?;
        let body_b = self.inner.bodies.get(hb.0)?;
        let local_a = body_a.position().inverse_transform_point(vec_to(world_a));
        let local_b = body_b.position().inverse_transform_point(vec_to(world_b));
        let generic: GenericJoint = match kind {
            JointKind::Fixed => FixedJointBuilder::new()
                .local_anchor1(local_a)
                .local_anchor2(local_b)
                .build()
                .into(),
            JointKind::Revolute { axis, limits } => {
                let axis = vec_to(axis.normalize_or_zero());
                if axis.length_squared() < 0.5 {
                    return None;
                }
                let mut builder = RevoluteJointBuilder::new(axis)
                    .local_anchor1(local_a)
                    .local_anchor2(local_b);
                if let Some((lo, hi)) = limits {
                    builder = builder.limits([lo, hi]);
                }
                builder.build().into()
            }
            JointKind::Spherical => SphericalJointBuilder::new()
                .local_anchor1(local_a)
                .local_anchor2(local_b)
                .build()
                .into(),
            JointKind::Rope(max_length) => RopeJointBuilder::new(max_length.max(0.0))
                .local_anchor1(local_a)
                .local_anchor2(local_b)
                .build()
                .into(),
            JointKind::Spring {
                rest_length,
                stiffness,
                damping,
            } => SpringJointBuilder::new(rest_length, stiffness.max(0.0), damping.max(0.0))
                .local_anchor1(local_a)
                .local_anchor2(local_b)
                .build()
                .into(),
        };
        let handle = self.inner.insert_impulse_joint(ha.0, hb.0, generic);
        Some(JointHandle(handle))
    }

    pub fn remove_joint(&mut self, handle: JointHandle) -> bool {
        self.inner.remove_impulse_joint(handle.0).is_some()
    }

    pub fn joint_count(&self) -> usize {
        self.inner.impulse_joints().count()
    }

    // -----------------------------------------------------------------
    // Stepping
    // -----------------------------------------------------------------

    pub fn time(&self) -> f32 {
        self.time
    }

    pub fn step_count(&self) -> u64 {
        self.steps
    }

    /// Advance the simulation one fixed step. Non-finite/non-positive `dt`
    /// is ignored. `dt` is clamped to 1/30 s; callers needing determinism
    /// should always pass the same fixed dt (1/120 s in the app).
    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(1.0 / 30.0);
        self.collector.take();
        self.inner.integration_parameters.dt = dt;
        self.inner.integration_parameters.num_solver_iterations = self.solver_iterations;
        self.inner.step_with_events(&(), &self.collector);
        // Forces applied through pply_force last for exactly one step.
        for (_, body) in self.inner.bodies.iter_mut() {
            body.reset_forces(false);
            body.reset_torques(false);
        }
        self.events = self.collector.take();
        self.time += dt;
        self.steps += 1;
    }

    /// Events produced by the most recent step.
    pub fn events(&self) -> &[PhysicsEvent] {
        &self.events
    }

    pub fn take_events(&mut self) -> Vec<PhysicsEvent> {
        std::mem::take(&mut self.events)
    }

    /// Number of bodies currently awake (dynamic and not sleeping).
    pub fn awake_body_count(&self) -> usize {
        self.inner
            .bodies
            .iter()
            .filter(|(_, b)| b.is_dynamic() && !b.is_sleeping())
            .count()
    }

    pub fn body_count(&self) -> usize {
        self.inner.bodies.len()
    }

    pub fn collider_count(&self) -> usize {
        self.inner.colliders.len()
    }
}

enum JointKind {
    Fixed,
    Revolute {
        axis: Vec3,
        limits: Option<(f32, f32)>,
    },
    Spherical,
    Rope(f32),
    Spring {
        rest_length: f32,
        stiffness: f32,
        damping: f32,
    },
}

/// Compute convex polyhedron vertices from half-spaces `n · x <= d`.
fn convex_vertices_from_planes(planes: &[(Vec3, f32)]) -> Vec<Vec3> {
    let n = planes.len();
    if !(4..=64).contains(&n) {
        return Vec::new();
    }
    let mut points: Vec<Vec3> = Vec::new();
    for i in 0..n {
        let (na, da) = planes[i];
        for j in (i + 1)..n {
            let (nb, db) = planes[j];
            let ab = na.cross(nb);
            if ab.length_squared() < 1e-10 {
                continue;
            }
            for k in (j + 1)..n {
                let (nc, dc) = planes[k];
                let denom = ab.dot(nc);
                if denom.abs() < 1e-8 {
                    continue;
                }
                let x = (nb.cross(nc) * da + nc.cross(na) * db + ab * dc) / denom;
                if !x.is_finite() {
                    continue;
                }
                if planes.iter().all(|(nrm, d)| nrm.dot(x) <= *d + 0.05)
                    && !points.iter().any(|p| p.distance_squared(x) < 0.01)
                {
                    points.push(x);
                }
            }
        }
    }
    points
}

/// Build a Rapier collider builder for a [`ShapeDesc`].
fn build_collider(shape: &ShapeDesc) -> Option<ColliderBuilder> {
    match shape {
        ShapeDesc::Box { half_extents } => {
            if !half_extents.is_finite() || half_extents.min_element() <= 0.0 {
                return None;
            }
            Some(ColliderBuilder::cuboid(
                half_extents.x,
                half_extents.y,
                half_extents.z,
            ))
        }
        ShapeDesc::Ball { radius } => {
            if !radius.is_finite() || *radius <= 0.0 {
                return None;
            }
            Some(ColliderBuilder::ball(*radius))
        }
        ShapeDesc::Capsule {
            half_height,
            radius,
        } => {
            if !half_height.is_finite()
                || !radius.is_finite()
                || *half_height < 0.0
                || *radius <= 0.0
            {
                return None;
            }
            Some(ColliderBuilder::capsule_z(*half_height, *radius))
        }
        ShapeDesc::Cylinder {
            half_height,
            radius,
        } => {
            if !half_height.is_finite()
                || !radius.is_finite()
                || *half_height <= 0.0
                || *radius <= 0.0
            {
                return None;
            }
            // Rapier cylinders are Y-axis aligned; rotate the collider so the
            // cylinder axis matches the local Z (Source) convention.
            Some(
                ColliderBuilder::cylinder(*half_height, *radius).position(Pose::from_parts(
                    Vector::ZERO,
                    Rotation::from_rotation_x(std::f32::consts::FRAC_PI_2),
                )),
            )
        }
        ShapeDesc::ConvexHull { points } => {
            if points.len() < 4 || points.iter().any(|p| !p.is_finite()) {
                return None;
            }
            let pts: Vec<_> = points.iter().map(|p| vec_to(*p)).collect();
            ColliderBuilder::convex_hull(&pts)
        }
        ShapeDesc::Trimesh { vertices, indices } => {
            if vertices.len() < 3 || indices.len() < 3 || vertices.iter().any(|p| !p.is_finite()) {
                return None;
            }
            let verts: Vec<_> = vertices.iter().map(|p| vec_to(*p)).collect();
            let tris: Vec<[u32; 3]> = indices
                .chunks_exact(3)
                .filter(|c| c.iter().all(|i| (*i as usize) < vertices.len()))
                .map(|c| [c[0], c[1], c[2]])
                .collect();
            if tris.is_empty() {
                return None;
            }
            ColliderBuilder::trimesh(verts, tris).ok()
        }
    }
}

fn build_shared_shape(shape: &ShapeDesc) -> Option<SharedShape> {
    let builder = build_collider(shape)?;
    Some(builder.shape)
}

/// Build a box shape descriptor matching a Source hull.
pub fn hull_shape(hull: Hull) -> (ShapeDesc, Vec3) {
    let mins = hull.mins.min(hull.maxs);
    let maxs = hull.mins.max(hull.maxs);
    let center = (mins + maxs) * 0.5;
    let half = ((maxs - mins) * 0.5).max(Vec3::splat(0.1));
    (ShapeDesc::Box { half_extents: half }, center)
}

/// Utility re-exported for callers that want a `Mat3` -> `Quat` conversion
/// without depending on glam directly.
pub fn rotation_from_mat3(rotation: Mat3) -> Quat {
    Quat::from_mat3(&rotation)
}

#[allow(dead_code)]
fn _assert_hashes(_: HashSet<BodyHandle>) {}
