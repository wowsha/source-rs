//! Senses: sight cone + collision line-of-sight, plus a minimal hearing
//! stimulus stub (sound list fed by [`crate::NpcWorld::emit_sound`]).

use engine_core::collision::{CollisionQuery, Hull, Trace};
use glam::Vec3;

use crate::config::{ClassConfig, PLAYER_CENTER_HEIGHT, PLAYER_EYE_HEIGHT};

/// One transient sound stimulus for the hearing stub.
#[derive(Debug, Clone, Copy)]
pub struct SoundStimulus {
    pub origin: Vec3,
    pub radius: f32,
    pub created_time: f32,
}

/// Result of one sight gather against the player target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SightResult {
    /// Player is inside the FOV cone, within range and unobstructed.
    pub visible: bool,
    /// Player is inside the cone/range (independent of occlusion).
    pub in_cone: bool,
    /// Clear line trace to either player eye or centre.
    pub line_of_sight: bool,
    pub distance: f32,
}

/// Source `AngleVectors` forward for a yaw in degrees (Z up, 0 = +X).
pub fn yaw_forward(yaw_deg: f32) -> Vec3 {
    let (s, c) = yaw_deg.to_radians().sin_cos();
    Vec3::new(c, s, 0.0)
}

/// Yaw in degrees for a horizontal direction (Source convention, 0 = +X,
/// positive CCW). Zero vector keeps `fallback`.
pub fn yaw_of_direction(dir: Vec3, fallback: f32) -> f32 {
    if dir.x.abs() < 1e-6 && dir.y.abs() < 1e-6 {
        return fallback;
    }
    dir.y.atan2(dir.x).to_degrees()
}

/// Rotate `current_yaw` toward `target_yaw` by at most `max_delta` degrees,
/// taking the shortest angular path. Result is normalized to (-180, 180].
pub fn turn_toward(current_yaw: f32, target_yaw: f32, max_delta: f32) -> f32 {
    let diff = (target_yaw - current_yaw + 180.0).rem_euclid(360.0) - 180.0;
    let step = if diff.abs() <= max_delta {
        diff
    } else if diff > 0.0 {
        max_delta
    } else {
        -max_delta
    };
    let mut yaw = current_yaw + step;
    while yaw <= -180.0 {
        yaw += 360.0;
    }
    while yaw > 180.0 {
        yaw -= 360.0;
    }
    yaw
}

/// Smallest absolute angle difference between two yaws in degrees.
pub fn angle_difference(a: f32, b: f32) -> f32 {
    ((a - b + 180.0).rem_euclid(360.0)) - 180.0
}

/// True when the point trace from `start` to `end` is unobstructed. A trace
/// that stops at `fraction >= 0.999` counts as clear; `startsolid` counts as
/// blocked. `Hull::POINT` is used (Source sight traces ignore NPC hulls here
/// because only world collision exists).
pub fn line_clear(collision: &dyn CollisionQuery, start: Vec3, end: Vec3) -> bool {
    if !start.is_finite() || !end.is_finite() {
        return false;
    }
    let trace: Trace = collision.sweep(Hull::POINT, start, end);
    if trace.startsolid {
        return false;
    }
    trace.fraction >= 0.999
}

/// Gather sight of the player from the NPC's eyes.
///
/// The player is visible when within `sight_range`, inside the yaw cone
/// (full horizontal FOV = 2 * `sight_half_fov_deg`), and either an eye-to-eye
/// or eye-to-centre point trace is clear. The player's own eye position
/// (from `PlayerTarget`) is used when supplied.
#[allow(clippy::too_many_arguments)]
pub fn gather_sight(
    npc_feet: Vec3,
    npc_yaw: f32,
    config: &ClassConfig,
    player_feet: Vec3,
    player_eye: Option<Vec3>,
    collision: &dyn CollisionQuery,
) -> SightResult {
    let eye = config.eye_position(npc_feet);
    let target_eye = player_eye.unwrap_or(player_feet + Vec3::Z * PLAYER_EYE_HEIGHT);
    let target_center = player_feet + Vec3::Z * PLAYER_CENTER_HEIGHT;
    let to_player = target_center - eye;
    let distance = to_player.length();
    let horizontal_dist2 = to_player.x * to_player.x + to_player.y * to_player.y;
    let forward = yaw_forward(npc_yaw);
    let facing_dot = if horizontal_dist2 > 1e-6 {
        (forward.x * to_player.x + forward.y * to_player.y) / horizontal_dist2.sqrt()
    } else {
        1.0
    };
    let smooth = (player_feet + Vec3::Z * config.eye_height * 0.8) - eye;
    let smooth_dot = if smooth.length_squared() > 1e-6 {
        forward.dot(smooth.normalize())
    } else {
        1.0
    };
    let in_cone = distance <= config.sight_range
        && (facing_dot >= config.sight_cos_half_fov() || smooth_dot >= config.sight_cos_half_fov());
    let line_of_sight =
        line_clear(collision, eye, target_eye) || line_clear(collision, eye, target_center);
    SightResult {
        visible: in_cone && line_of_sight,
        in_cone,
        line_of_sight,
        distance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::NoCollision;

    #[test]
    fn yaw_and_turn_helpers() {
        assert!((yaw_forward(0.0) - Vec3::X).length() < 1e-6);
        assert!((yaw_forward(90.0) - Vec3::Y).length() < 1e-6);
        assert!((yaw_of_direction(Vec3::Y, 0.0) - 90.0).abs() < 1e-4);
        // shortest path across the +/-180 seam: 20 degrees apart, snaps.
        let y = turn_toward(170.0, -170.0, 30.0);
        assert!(angle_difference(y, -170.0).abs() < 1e-3, "{y}");
        // limited turn moves 15 degrees the short way across the seam to -175.
        let y = turn_toward(170.0, -170.0, 15.0);
        assert!(angle_difference(y, -175.0).abs() < 1e-3, "{y}");
        assert!(angle_difference(179.0, -179.0).abs() <= 2.0 + 1e-3);
    }

    #[test]
    fn sight_cone_range_and_occlusion() {
        let config = &crate::config::ZOMBIE_CONFIG;
        let clear = NoCollision;
        let res = gather_sight(
            Vec3::ZERO,
            0.0,
            config,
            Vec3::new(300.0, 0.0, 0.0),
            None,
            &clear,
        );
        assert!(res.visible);
        // behind the NPC
        let res = gather_sight(
            Vec3::ZERO,
            0.0,
            config,
            Vec3::new(-300.0, 0.0, 0.0),
            None,
            &clear,
        );
        assert!(!res.visible);
        assert!(!res.in_cone);
        // out of range
        let res = gather_sight(
            Vec3::ZERO,
            0.0,
            config,
            Vec3::new(config.sight_range + 50.0, 0.0, 0.0),
            None,
            &clear,
        );
        assert!(!res.visible);

        // Wall at x=100 blocks line of sight.
        struct Wall;
        impl CollisionQuery for Wall {
            fn sweep(&self, _hull: Hull, start: Vec3, end: Vec3) -> engine_core::collision::Trace {
                if (start.x - 100.0).signum() != (end.x - 100.0).signum() {
                    let t = (100.0 - start.x) / (end.x - start.x);
                    let t = t.clamp(0.0, 1.0);
                    engine_core::collision::Trace {
                        fraction: t,
                        end: start + (end - start) * t,
                        normal: -Vec3::X,
                        startsolid: false,
                        allsolid: false,
                    }
                } else {
                    engine_core::collision::Trace {
                        end,
                        ..engine_core::collision::Trace::CLEAR
                    }
                }
            }
        }
        let res = gather_sight(
            Vec3::ZERO,
            0.0,
            config,
            Vec3::new(400.0, 0.0, 0.0),
            None,
            &Wall,
        );
        assert!(res.in_cone);
        assert!(!res.line_of_sight);
        assert!(!res.visible);
    }
}
