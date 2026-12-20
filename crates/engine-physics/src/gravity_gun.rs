//! Zero-Point Energy Field Manipulator ("gravity gun") physics logic.
//!
//! Pure state machine over a [`PhysicsWorld`]: no rendering, input or audio.
//! * **primary** — pick up the dynamic prop under the crosshair (or within a
//!   small cone in front of the eye), or release the held prop when already
//!   holding one.
//! * **secondary** — launch the held prop at high velocity, or "punch"
//!   dynamic props in front of the player when empty.
//! * **[`GravityGun::step`]** — every tick while holding, drives the prop
//!   toward `eye + forward * hold_distance` with a force spring (so it still
//!   collides with the world and stops at walls) and aligns its rotation to
//!   the player's view; auto-releases when blocked by a wall, too far, or
//!   removed.
//! * Launched props are remembered for a few seconds so the app can apply
//!   impact damage to NPCs/breakables on `PhysicsEvent::CollisionStarted`.

use std::collections::HashMap;

use glam::{Quat, Vec3};

use crate::world::{BodyHandle, PhysicsWorld, ShapeDesc};

/// Tuning knobs for the gravity gun (Hammer units / seconds).
#[derive(Debug, Clone, Copy)]
pub struct GravityGunConfig {
    /// Largest prop mass that can be picked up.
    pub max_pickup_mass: f32,
    /// Maximum eye-to-prop distance for grabbing.
    pub max_pickup_distance: f32,
    /// Cone tolerance (distance from ray to prop AABB) for grab search.
    pub pickup_cone_radius: f32,
    /// Closest hover distance from the eye.
    pub min_hold_distance: f32,
    /// Farthest hover distance from the eye.
    pub max_hold_distance: f32,
    /// Auto-release when the held prop gets farther than this from the eye.
    pub break_distance: f32,
    /// Linear spring stiffness (1/s²).
    pub hold_stiffness: f32,
    /// Linear spring damping (1/s).
    pub hold_damping: f32,
    /// Maximum linear acceleration the hold spring may apply (u/s²).
    pub max_hold_accel: f32,
    /// Maximum speed the hold controller asks for (u/s).
    pub max_hold_speed: f32,
    /// Angular alignment stiffness (1/s²).
    pub angular_stiffness: f32,
    /// Angular alignment damping (1/s).
    pub angular_damping: f32,
    /// Launch speed added along the view direction (u/s).
    pub launch_speed: f32,
    /// Upward bias added to the launch velocity (u/s).
    pub launch_up_bias: f32,
    /// Punch reach in front of the eye.
    pub punch_reach: f32,
    /// Punch sphere radius around the punch point.
    pub punch_radius: f32,
    /// Punch impulse magnitude per `mass^0.8`.
    pub punch_impulse: f32,
    /// Seconds between launches / punches.
    pub cooldown: f32,
    /// Seconds a launched prop keeps its "launched" flag for impact damage.
    pub launched_lifetime: f32,
    /// Minimum speed for a launched prop to count as a damaging impact.
    pub min_impact_speed: f32,
}

impl Default for GravityGunConfig {
    fn default() -> Self {
        Self {
            max_pickup_mass: 110.0,
            max_pickup_distance: 170.0,
            pickup_cone_radius: 30.0,
            min_hold_distance: 46.0,
            max_hold_distance: 112.0,
            break_distance: 190.0,
            hold_stiffness: 70.0,
            hold_damping: 16.0,
            max_hold_accel: 4200.0,
            max_hold_speed: 520.0,
            angular_stiffness: 55.0,
            angular_damping: 12.0,
            launch_speed: 1150.0,
            launch_up_bias: 55.0,
            punch_reach: 120.0,
            punch_radius: 46.0,
            punch_impulse: 420.0,
            cooldown: 0.22,
            launched_lifetime: 3.5,
            min_impact_speed: 380.0,
        }
    }
}

/// Why a pickup/punch request was refused.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GravityGunDenied {
    NoTarget,
    TooFar,
    TooHeavy(f32),
    Cooldown,
    Invalid,
}

/// Events emitted by the gravity gun for HUD/logs/audio hooks.
#[derive(Debug, Clone, PartialEq)]
pub enum GravityGunEvent {
    PickedUp {
        body: BodyHandle,
        mass: f32,
    },
    Dropped {
        body: BodyHandle,
    },
    Launched {
        body: BodyHandle,
        speed: f32,
        mass: f32,
    },
    Punch {
        targets: Vec<BodyHandle>,
    },
    Denied {
        reason: GravityGunDenied,
    },
    /// Held prop auto-released (wall between eye and prop, too far, removed).
    LostHold {
        body: BodyHandle,
        reason: &'static str,
    },
}

/// Current gravity-gun state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GravityGunState {
    Idle,
    Holding { body: BodyHandle },
}

/// Details about the currently held prop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeldInfo {
    pub body: BodyHandle,
    pub distance: f32,
    pub acquired_at: f32,
    /// Body rotation relative to the player's yaw frame at pickup.
    pub rotation_offset: Quat,
    /// Extra roll around the view axis (radians).
    pub roll: f32,
    pub mass: f32,
}

/// HUD/console snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GravityGunSnapshot {
    pub state: GravityGunState,
    pub held_mass: f32,
    pub held_distance: f32,
    pub cooldown: f32,
    pub launched_count: usize,
    pub time: f32,
}

/// Gravity gun controller.
pub struct GravityGun {
    pub config: GravityGunConfig,
    held: Option<HeldInfo>,
    events: Vec<GravityGunEvent>,
    launched: HashMap<BodyHandle, f32>,
    time: f32,
    cooldown: f32,
    total_pickups: u32,
    total_launches: u32,
    total_punches: u32,
}

impl Default for GravityGun {
    fn default() -> Self {
        Self::new()
    }
}

impl GravityGun {
    pub fn new() -> Self {
        Self::with_config(GravityGunConfig::default())
    }

    pub fn with_config(config: GravityGunConfig) -> Self {
        Self {
            config,
            held: None,
            events: Vec::new(),
            launched: HashMap::new(),
            time: 0.0,
            cooldown: 0.0,
            total_pickups: 0,
            total_launches: 0,
            total_punches: 0,
        }
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    pub fn state(&self) -> GravityGunState {
        match self.held {
            Some(held) => GravityGunState::Holding { body: held.body },
            None => GravityGunState::Idle,
        }
    }

    pub fn held(&self) -> Option<HeldInfo> {
        self.held
    }

    pub fn held_body(&self) -> Option<BodyHandle> {
        self.held.map(|h| h.body)
    }

    pub fn is_holding(&self) -> bool {
        self.held.is_some()
    }

    pub fn cooldown(&self) -> f32 {
        self.cooldown
    }

    pub fn events(&self) -> &[GravityGunEvent] {
        &self.events
    }

    pub fn take_events(&mut self) -> Vec<GravityGunEvent> {
        std::mem::take(&mut self.events)
    }

    pub fn snapshot(&self) -> GravityGunSnapshot {
        GravityGunSnapshot {
            state: self.state(),
            held_mass: self.held.map(|h| h.mass).unwrap_or(0.0),
            held_distance: self.held.map(|h| h.distance).unwrap_or(0.0),
            cooldown: self.cooldown,
            launched_count: self.launched.len(),
            time: self.time,
        }
    }

    pub fn stats(&self) -> (u32, u32, u32) {
        (self.total_pickups, self.total_launches, self.total_punches)
    }

    /// Whether `body` was launched recently and is still flying fast enough to
    /// deal impact damage.
    pub fn is_launched(&self, world: &PhysicsWorld, body: BodyHandle) -> bool {
        if !self.launched.contains_key(&body) {
            return false;
        }
        world
            .body_state(body)
            .is_some_and(|s| s.linvel.length() >= self.config.min_impact_speed * 0.5)
    }

    /// True if `body` is flagged as recently launched (regardless of speed).
    pub fn is_launched_flag(&self, body: BodyHandle) -> bool {
        self.launched.contains_key(&body)
    }

    /// Clear the launched flag (e.g. after the impact was resolved).
    pub fn clear_launched(&mut self, body: BodyHandle) {
        self.launched.remove(&body);
    }

    /// Target hover point for a held prop at `distance`.
    pub fn hold_target(eye: Vec3, forward: Vec3, distance: f32) -> Vec3 {
        let fwd = forward.normalize_or_zero();
        eye + fwd * distance
    }

    /// Primary fire: pick up a prop or release the held one. Returns the
    /// emitted event (also queued in [`Self::events`]).
    pub fn primary(
        &mut self,
        world: &mut PhysicsWorld,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> GravityGunEvent {
        let fwd = forward.normalize_or_zero();
        if fwd.length_squared() < 0.5 || !eye.is_finite() {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Invalid,
            });
        }
        if self.held.is_some() {
            return match self.release_held(world, false) {
                Some(body) => self.emit(GravityGunEvent::Dropped { body }),
                None => self.emit(GravityGunEvent::Denied {
                    reason: GravityGunDenied::NoTarget,
                }),
            };
        }
        if self.cooldown > 0.0 {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Cooldown,
            });
        }
        let _ = player_velocity;
        // 1) Direct ray under the crosshair.
        let ray = world.raycast(eye, fwd, self.config.max_pickup_distance, true, None);
        let mut candidate: Option<(BodyHandle, f32, f32)> = None; // body, distance, mass
        let mut denied_heavy: Option<f32> = None;
        if let Some(hit) = ray
            && let Some(body) = hit.body
            && world.is_dynamic(body)
        {
            let mass = world.body_mass(body);
            if mass > self.config.max_pickup_mass {
                denied_heavy = Some(mass);
            } else if hit.toi <= self.config.max_pickup_distance {
                candidate = Some((body, hit.toi, mass));
            }
        }
        // 2) Cone search in front of the eye (forgiving aim).
        if candidate.is_none() && denied_heavy.is_none() {
            candidate = self.search_cone(world, eye, fwd, &mut denied_heavy);
        }
        let Some((body, hit_distance, mass)) = candidate else {
            let reason = match denied_heavy {
                Some(m) => GravityGunDenied::TooHeavy(m),
                None => GravityGunDenied::NoTarget,
            };
            return self.emit(GravityGunEvent::Denied { reason });
        };
        if mass <= 0.0 || !world.is_dynamic(body) {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Invalid,
            });
        }
        let Some(state) = world.body_state(body) else {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Invalid,
            });
        };
        let view_yaw = yaw_quat(fwd);
        let offset = view_yaw.inverse() * state.rotation;
        let distance =
            hit_distance.clamp(self.config.min_hold_distance, self.config.max_hold_distance);
        world.set_gravity_scale(body, 0.0);
        world.set_ccd(body, true);
        world.wake_up(body);
        self.held = Some(HeldInfo {
            body,
            distance,
            acquired_at: self.time,
            rotation_offset: offset,
            roll: 0.0,
            mass,
        });
        self.total_pickups += 1;
        self.cooldown = self.config.cooldown.min(0.1);
        self.emit(GravityGunEvent::PickedUp { body, mass })
    }

    /// Secondary fire: launch held prop, or punch nearby props when empty.
    pub fn secondary(
        &mut self,
        world: &mut PhysicsWorld,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> GravityGunEvent {
        let fwd = forward.normalize_or_zero();
        if fwd.length_squared() < 0.5 || !eye.is_finite() {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Invalid,
            });
        }
        if self.cooldown > 0.0 {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::Cooldown,
            });
        }
        if let Some(held) = self.held {
            let body = held.body;
            let exists = world.contains_body(body);
            self.held = None;
            if !exists {
                return self.emit(GravityGunEvent::Denied {
                    reason: GravityGunDenied::NoTarget,
                });
            }
            world.set_gravity_scale(body, 1.0);
            world.set_ccd(body, true);
            let pv = if player_velocity.is_finite() {
                player_velocity
            } else {
                Vec3::ZERO
            };
            let launch_vel =
                fwd * self.config.launch_speed + Vec3::Z * self.config.launch_up_bias + pv * 0.5;
            world.wake_up(body);
            world.set_linvel(body, launch_vel);
            let spin = Vec3::new(-fwd.y, fwd.x, 0.0) * 2.0;
            world.set_angvel(body, spin);
            self.launched
                .insert(body, self.time + self.config.launched_lifetime);
            self.cooldown = self.config.cooldown;
            self.total_launches += 1;
            return self.emit(GravityGunEvent::Launched {
                body,
                speed: launch_vel.length(),
                mass: held.mass,
            });
        }
        // Punch: props around a point in front of the player.
        let reach = self.config.punch_reach;
        let point = eye + fwd * (reach * 0.55);
        let mut targets: Vec<BodyHandle> = Vec::new();
        for body in world.dynamic_body_handles() {
            let Some(state) = world.body_state(body) else {
                continue;
            };
            let Some((bmin, bmax)) = world.body_aabb(body) else {
                continue;
            };
            let delta = state.position - eye;
            let along = delta.dot(fwd);
            if along <= 8.0 || along > reach {
                continue;
            }
            let closest = point.clamp(bmin, bmax);
            let dist = (closest - point).length();
            if dist > self.config.punch_radius + reach * 0.25 {
                continue;
            }
            let falloff = (1.0 - dist / (self.config.punch_radius + reach * 0.25)).clamp(0.25, 1.0);
            let impulse = (fwd + Vec3::Z * 0.18).normalize_or_zero()
                * self.config.punch_impulse
                * state.mass.max(1.0).powf(0.8)
                * falloff;
            world.apply_impulse(body, impulse, Some(state.position));
            targets.push(body);
        }
        self.cooldown = self.config.cooldown;
        if targets.is_empty() {
            return self.emit(GravityGunEvent::Denied {
                reason: GravityGunDenied::NoTarget,
            });
        }
        targets.sort_by_key(|h| h.index());
        self.total_punches += 1;
        self.emit(GravityGunEvent::Punch { targets })
    }

    /// Advance the gravity gun by `dt`: hold spring/rotation control,
    /// auto-release checks, cooldowns and launched flag expiry.
    ///
    /// `rotate_input` (radians/second) rolls the held prop around the view
    /// axis (HL2 rotates held objects with mouse/alt controls).
    pub fn step(
        &mut self,
        dt: f32,
        world: &mut PhysicsWorld,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
        rotate_input: f32,
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.05);
        self.time += dt;
        self.cooldown = (self.cooldown - dt).max(0.0);
        let now = self.time;
        self.launched.retain(|_, expiry| *expiry > now);
        let Some(mut held) = self.held else {
            return;
        };
        let body = held.body;
        let Some(state) = world.body_state(body) else {
            self.held = None;
            self.emit(GravityGunEvent::LostHold {
                body,
                reason: "removed",
            });
            return;
        };
        if !state.dynamic {
            self.held = None;
            self.emit(GravityGunEvent::LostHold {
                body,
                reason: "not dynamic",
            });
            return;
        }
        let fwd = forward.normalize_or_zero();
        if fwd.length_squared() < 0.5 || !eye.is_finite() {
            return;
        }
        let to_body = state.position - eye;
        let distance = to_body.length();
        if distance > self.config.break_distance {
            world.set_gravity_scale(body, 1.0);
            self.held = None;
            self.emit(GravityGunEvent::LostHold {
                body,
                reason: "too far",
            });
            self.events.push(GravityGunEvent::Dropped { body });
            return;
        }
        // Static geometry between the eye and the held prop drops it.
        if distance > 1.0 {
            let dir = to_body / distance;
            if let Some(hit) = world.raycast(eye, dir, distance, true, Some(body))
                && hit.body.is_none()
                && hit.toi < distance - 16.0
            {
                world.set_gravity_scale(body, 1.0);
                self.held = None;
                self.emit(GravityGunEvent::LostHold {
                    body,
                    reason: "blocked",
                });
                self.events.push(GravityGunEvent::Dropped { body });
                return;
            }
        }
        if rotate_input.is_finite() {
            held.roll = (held.roll + rotate_input * dt).clamp(-6.3, 6.3);
            if let Some(slot) = self.held.as_mut() {
                slot.roll = held.roll;
            }
        }
        // ---- linear spring ----
        let target = Self::hold_target(eye, fwd, held.distance);
        let err = target - state.position;
        let pv = if player_velocity.is_finite() {
            player_velocity
        } else {
            Vec3::ZERO
        };
        let vel_rel = state.linvel - pv;
        let mut accel = err * self.config.hold_stiffness - vel_rel * self.config.hold_damping;
        let max_accel = self.config.max_hold_accel;
        if accel.length() > max_accel {
            accel = accel.normalize() * max_accel;
        }
        // Cap requested speed for very large displacements.
        let desired_vel = vel_rel + accel * dt;
        if desired_vel.length() > self.config.max_hold_speed {
            let clamped = desired_vel.normalize() * self.config.max_hold_speed;
            world.wake_up(body);
            world.set_linvel(body, clamped + pv);
        } else {
            world.apply_impulse(body, accel * state.mass * dt, None);
        }
        // ---- angular alignment ----
        let yaw = yaw_quat(fwd);
        let roll_q = Quat::from_axis_angle(fwd, held.roll);
        let target_rot = (roll_q * yaw * held.rotation_offset).normalize();
        let mut q_err = target_rot * state.rotation.inverse();
        if q_err.w < 0.0 {
            q_err = -q_err;
        }
        let (axis, angle) = q_err.to_axis_angle();
        let axis = if axis.is_finite() { axis } else { Vec3::Z };
        let desired_w = axis * angle * self.config.angular_stiffness;
        let desired_w = desired_w.clamp_length_max(12.0);
        let desired_w = desired_w - state.angvel * self.config.angular_damping * 0.25;
        let Some((bmin, bmax)) = world.body_aabb(body) else {
            return;
        };
        let half = ((bmax - bmin) * 0.5).max(Vec3::splat(4.0));
        let radius_sq = (half.x * half.x + half.y * half.y + half.z * half.z) / 3.0;
        let inertia = state.mass * radius_sq * 0.4;
        let torque_impulse = inertia * (desired_w - state.angvel) * (dt * 20.0).min(0.5);
        world.apply_torque_impulse(body, torque_impulse);
    }

    /// Drop the held prop immediately (weapon switch, death, map change).
    /// Returns the released body, if any.
    pub fn release(&mut self, world: &mut PhysicsWorld) -> Option<BodyHandle> {
        let body = self.release_held(world, false)?;
        self.emit(GravityGunEvent::Dropped { body });
        Some(body)
    }

    /// Drop the held prop and emit a `LostHold`/`Dropped` pair when the
    /// scripted reason says why.
    pub fn force_release(
        &mut self,
        world: &mut PhysicsWorld,
        reason: &'static str,
    ) -> Option<BodyHandle> {
        let body = self.release_held(world, false)?;
        self.emit(GravityGunEvent::LostHold { body, reason });
        self.emit(GravityGunEvent::Dropped { body });
        Some(body)
    }

    fn release_held(&mut self, world: &mut PhysicsWorld, _launch: bool) -> Option<BodyHandle> {
        let held = self.held.take()?;
        let body = held.body;
        if world.contains_body(body) {
            world.set_gravity_scale(body, 1.0);
            if let Some(state) = world.body_state(body) {
                world.set_linvel(body, state.linvel * 0.5);
                world.set_angvel(body, state.angvel * 0.5);
            }
            world.wake_up(body);
        }
        Some(body)
    }

    fn emit(&mut self, event: GravityGunEvent) -> GravityGunEvent {
        self.events.push(event.clone());
        event
    }

    fn search_cone(
        &self,
        world: &PhysicsWorld,
        eye: Vec3,
        fwd: Vec3,
        denied_heavy: &mut Option<f32>,
    ) -> Option<(BodyHandle, f32, f32)> {
        let mut best: Option<(BodyHandle, f32, f32, f32)> = None; // body, perp, dist, mass
        for body in world.dynamic_body_handles() {
            let Some(state) = world.body_state(body) else {
                continue;
            };
            let Some((bmin, bmax)) = world.body_aabb(body) else {
                continue;
            };
            let delta = state.position - eye;
            let along = delta.dot(fwd);
            if along <= 8.0 || along > self.config.max_pickup_distance {
                continue;
            }
            let perp = (delta - fwd * along).length();
            let half = (bmax - bmin) * 0.5;
            let body_radius = half.length();
            if perp > body_radius + self.config.pickup_cone_radius {
                continue;
            }
            // Static occlusion check toward the prop centre.
            let center_dist = delta.length();
            if center_dist > 1.0 {
                let dir = delta / center_dist;
                let probe = (center_dist - body_radius * 0.5).max(1.0);
                if let Some(hit) = world.raycast(eye, dir, probe, true, Some(body))
                    && hit.body.is_none()
                {
                    continue;
                }
            }
            let mass = world.body_mass(body);
            if mass > self.config.max_pickup_mass {
                *denied_heavy = Some(mass);
                continue;
            }
            let score = perp;
            if best.is_none_or(|(_, best_perp, _, _)| score < best_perp) {
                best = Some((body, score, along, mass));
            }
        }
        best.map(|(body, _, dist, mass)| (body, dist, mass))
    }
}

/// Yaw-only view frame: rotation about world Z matching the forward vector's
/// heading (Source convention 0 = +X, CCW positive).
fn yaw_quat(forward: Vec3) -> Quat {
    let f = forward.normalize_or_zero();
    if f.length_squared() < 0.5 {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_z(f.y.atan2(f.x))
}

/// Ball radius used for punch/explosion queries (exported for tests).
pub fn punch_shape(radius: f32) -> ShapeDesc {
    ShapeDesc::Ball { radius }
}
