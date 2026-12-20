//! Player <-> dynamic-prop bridge for the Source clipnode player controller.
//!
//! The player movement itself stays in `engine-player` (BSP clipnodes +
//! terrain). To stand on crates and push / be blocked by props, the app adds
//! a kinematic box proxy to the physics world each tick ([`PhysicsWorld::sync_player_body`])
//! and applies the [`PlayerResponse`] returned by [`PhysicsWorld::player_response`]:
//! * `push` — horizontal separation to add to the player's feet position when
//!   a high prop refuses to move (e.g. crate wedged against a wall);
//! * `support` — top surface of a low/step-height prop under the player's
//!   centre so the caller can snap the player's feet, zero downward velocity
//!   and mark it grounded.

use engine_core::collision::Hull;
use glam::Vec3;

use crate::world::{BodyDesc, BodyHandle, BodyKind, PhysicsWorld, hull_shape};

/// Maximum height (Hammer units) the player can step/land onto in one tick.
pub const STEP_HEIGHT: f32 = 18.0;
/// How far below the player's feet a prop top may be and still count as support.
pub const SUPPORT_TOLERANCE: f32 = 2.5;
/// Extra XY grace around a prop top for support (fraction of player half width).
pub const SUPPORT_GRACE: f32 = 8.0;
/// Maximum horizontal push-out applied to the player per step.
pub const MAX_PUSH_PER_STEP: f32 = 10.0;
/// Vertical clearance above the feet that still blocks horizontally.
pub const BLOCK_BODY_START: f32 = 4.0;

/// Top surface of a dynamic prop the player is standing on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SupportInfo {
    pub body: BodyHandle,
    pub top: f32,
}

/// Per-step player interaction result.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlayerResponse {
    /// Horizontal push-out for the player's feet position.
    pub push: Vec3,
    /// Dynamic prop top under the player (if any).
    pub support: Option<SupportInfo>,
}

impl PhysicsWorld {
    /// Create the kinematic box proxy for the player hull.
    pub fn create_player_body(&mut self, hull: Hull) -> Option<BodyHandle> {
        let (shape, center) = hull_shape(hull);
        let desc = BodyDesc::kinematic(shape, center, BodyKind::KinematicVelocity)
            .with_friction(0.2)
            .with_restitution(0.0)
            .with_events(false);
        self.add_body(&desc)
    }

    /// Teleport the player proxy to `feet` and set the velocity Rapier uses
    /// to push dynamic props during the next step.
    pub fn sync_player_body(&mut self, body: BodyHandle, feet: Vec3, hull: Hull, velocity: Vec3) {
        let (_, center) = hull_shape(hull);
        let vel = if velocity.is_finite() {
            velocity
        } else {
            Vec3::ZERO
        };
        let feet = if feet.is_finite() { feet } else { Vec3::ZERO };
        self.set_position(body, feet + center);
        self.set_linvel(body, vel);
    }

    /// Compute push-out and support against nearby dynamic props. Call after
    /// stepping the world. Applies a small helping impulse to props the
    /// player walks into so they slide instead of pinning the player.
    pub fn player_response(&mut self, feet: Vec3, hull: Hull, velocity: Vec3) -> PlayerResponse {
        if !feet.is_finite() {
            return PlayerResponse::default();
        }
        let (shape, center) = hull_shape(hull);
        let half = match shape {
            crate::world::ShapeDesc::Box { half_extents } => half_extents,
            _ => Vec3::splat(16.0),
        };
        let footprint = Vec3::new(half.x, half.y, half.z);
        let player_center = feet + center;
        let pmin_x = player_center.x - footprint.x;
        let pmax_x = player_center.x + footprint.x;
        let pmin_y = player_center.y - footprint.y;
        let pmax_y = player_center.y + footprint.y;
        let feet_z = feet.z;
        let head_z = feet_z + footprint.z * 2.0;
        let vel_z = if velocity.z.is_finite() {
            velocity.z
        } else {
            0.0
        };

        let candidates = self.intersect_shape(&shape, player_center, glam::Quat::IDENTITY);
        let mut response = PlayerResponse::default();
        let mut push_accum = Vec2::ZERO;
        for body in candidates {
            if !self.is_dynamic(body) {
                continue;
            }
            let Some((bmin, bmax)) = self.body_aabb(body) else {
                continue;
            };
            // Support: low enough to step/land on and the player's centre is
            // over (or very near) the top.
            if vel_z <= 1.0
                && bmax.z <= feet_z + STEP_HEIGHT
                && bmax.z >= feet_z - SUPPORT_TOLERANCE
            {
                let cx = (bmin.x + bmax.x) * 0.5;
                let cy = (bmin.y + bmax.y) * 0.5;
                let hx = (bmax.x - bmin.x) * 0.5;
                let hy = (bmax.y - bmin.y) * 0.5;
                let dx = (player_center.x - cx).abs() - hx;
                let dy = (player_center.y - cy).abs() - hy;
                let dist = Vec2::new(dx.max(0.0), dy.max(0.0)).length();
                if dist <= SUPPORT_GRACE && response.support.is_none_or(|s| bmax.z > s.top) {
                    response.support = Some(SupportInfo { body, top: bmax.z });
                }
            }
            // Horizontal blocking: tall prop overlapping the player's body
            // vertically.
            if bmax.z > feet_z + STEP_HEIGHT
                && bmax.z > feet_z + BLOCK_BODY_START
                && bmin.z < head_z - 2.0
            {
                let ox = pmax_x.min(bmax.x) - pmin_x.max(bmin.x);
                let oy = pmax_y.min(bmax.y) - pmin_y.max(bmin.y);
                if ox > 0.0 && oy > 0.0 {
                    let body_center = (bmin + bmax) * 0.5;
                    let (dir, overlap) = if ox < oy {
                        let sign = if player_center.x >= body_center.x {
                            1.0
                        } else {
                            -1.0
                        };
                        (Vec2::new(sign, 0.0), ox)
                    } else {
                        let sign = if player_center.y >= body_center.y {
                            1.0
                        } else {
                            -1.0
                        };
                        (Vec2::new(0.0, sign), oy)
                    };
                    let step = overlap.min(MAX_PUSH_PER_STEP);
                    push_accum += dir * step;
                    // Help the prop slide along the push direction.
                    let speed_into = -velocity.dot(Vec3::new(dir.x, dir.y, 0.0));
                    if speed_into > 5.0 {
                        let mass = self.body_mass(body).max(1.0);
                        let impulse = Vec3::new(-dir.x, -dir.y, 0.0) * mass * speed_into * 0.35;
                        self.apply_impulse(body, impulse, None);
                    }
                }
            }
        }
        if push_accum.length() > MAX_PUSH_PER_STEP {
            push_accum = push_accum.normalize() * MAX_PUSH_PER_STEP;
        }
        if push_accum.length_squared() > 1e-6 {
            response.push = Vec3::new(push_accum.x, push_accum.y, 0.0);
        }
        response
    }
}

use glam::Vec2;
