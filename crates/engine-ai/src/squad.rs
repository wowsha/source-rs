//! Hostile-humanoid squad coordination and tactical positioning.
//!
//! Squads are small deterministic groups of Combine soldiers / metropolice
//! formed from spawn order + proximity. Slot 0 is the leader; wingmen use
//! their slot to pick flank or strafe goals around the shared enemy. Candidate
//! positions are validated with collision/ground probes (hull not embedded,
//! ground beneath the feet, collision-free straight path from the current
//! position, and a clear firing line to the enemy).

use engine_core::collision::CollisionQuery;
use glam::Vec3;

use crate::config::{ClassConfig, PLAYER_CENTER_HEIGHT, PLAYER_EYE_HEIGHT};
use crate::senses::line_clear;

/// Maximum members in one squad.
pub const SQUAD_MAX_SIZE: usize = 4;
/// New humanoids spawn within this radius of an existing member to join its
/// squad; otherwise they start a new squad.
pub const SQUAD_JOIN_RADIUS: f32 = 700.0;
/// Radio range for sharing a target / alert within a squad.
pub const SQUAD_ALERT_RADIUS: f32 = 1600.0;
/// Seconds a shared sighting remains fresh enough to propagate.
pub const SQUAD_ALERT_FRESHNESS: f32 = 4.0;
/// Base seconds between wingman flank/strafe reposition goals.
pub const TACTICAL_REPOSITION_INTERVAL: f32 = 2.6;

/// Tactical maneuver selected for a squad wingman.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TacticalKind {
    None,
    /// Move to a flank angle around the shared enemy with a firing line.
    Flank,
    /// Sidestep perpendicular to the enemy when a flank point is blocked.
    Strafe,
}

impl TacticalKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Flank => "flank",
            Self::Strafe => "strafe",
        }
    }
}

/// Pick a deterministic flank/strafe goal for a squad wingman.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_tactical_goal(
    npc_position: Vec3,
    npc_yaw: f32,
    config: &ClassConfig,
    slot: u8,
    leader_position: Option<Vec3>,
    enemy_feet: Vec3,
    enemy_eye: Option<Vec3>,
    collision: &dyn CollisionQuery,
) -> Option<(Vec3, TacticalKind)> {
    if !npc_position.is_finite() || !enemy_feet.is_finite() || config.shoot_range <= 0.0 {
        return None;
    }
    let enemy_center = enemy_feet + Vec3::Z * PLAYER_CENTER_HEIGHT;
    let enemy_eye = enemy_eye
        .filter(|p| p.is_finite())
        .unwrap_or(enemy_feet + Vec3::Z * PLAYER_EYE_HEIGHT);
    let anchor = leader_position
        .filter(|p| p.is_finite())
        .unwrap_or(npc_position);
    let anchor_delta = anchor - enemy_feet;
    let base_angle = if anchor_delta.truncate().length_squared() > 1e-4 {
        anchor_delta.y.atan2(anchor_delta.x)
    } else {
        let delta = npc_position - enemy_feet;
        if delta.truncate().length_squared() > 1e-4 {
            delta.y.atan2(delta.x)
        } else {
            npc_yaw.to_radians()
        }
    };
    let standoff = (config.shoot_range * 0.45).clamp(220.0, 650.0);
    let sign = if slot % 2 == 1 { 1.0 } else { -1.0 };
    let base_offset = 32.0 + 14.0 * (slot as f32 - 1.0).max(0.0);

    // Flank around the enemy at slot-dependent angles, widening the search
    // a few times if a candidate is blocked or lacks a firing line.
    for attempt in 0..4 {
        let offset = (base_offset + attempt as f32 * 18.0).to_radians() * sign;
        let angle = base_angle + offset;
        let dir = Vec3::new(angle.cos(), angle.sin(), 0.0);
        let candidate = enemy_feet + dir * standoff;
        if let Some(goal) = validate_candidate(
            collision,
            config,
            npc_position,
            Vec3::new(candidate.x, candidate.y, enemy_feet.z),
            enemy_center,
            enemy_eye,
        ) {
            return Some((goal, TacticalKind::Flank));
        }
    }

    // Strafe sideways from the current position if flanks are blocked.
    let to_enemy = enemy_feet - npc_position;
    let horizontal = to_enemy.truncate().length_squared();
    let dir = if horizontal > 1e-4 {
        Vec3::new(to_enemy.x, to_enemy.y, 0.0).normalize()
    } else {
        Vec3::new(npc_yaw.to_radians().cos(), npc_yaw.to_radians().sin(), 0.0)
    };
    let perp = Vec3::new(-dir.y, dir.x, 0.0);
    for (attempt_sign, distance) in [
        (sign, 160.0f32),
        (-sign, 160.0),
        (sign, 240.0),
        (-sign, 240.0),
        (sign, 110.0),
        (-sign, 110.0),
    ] {
        let candidate = npc_position + perp * (distance * attempt_sign);
        if let Some(goal) = validate_candidate(
            collision,
            config,
            npc_position,
            Vec3::new(candidate.x, candidate.y, npc_position.z),
            enemy_center,
            enemy_eye,
        ) {
            return Some((goal, TacticalKind::Strafe));
        }
    }
    None
}

fn validate_candidate(
    collision: &dyn CollisionQuery,
    config: &ClassConfig,
    from: Vec3,
    at: Vec3,
    enemy_center: Vec3,
    enemy_eye: Vec3,
) -> Option<Vec3> {
    if !at.is_finite() {
        return None;
    }
    let hull = config.hull;
    // Snap to the floor beneath the candidate (start above its feet level).
    let probe_start = at + Vec3::Z * 32.0;
    let probe_end = at - Vec3::Z * 96.0;
    let ground = collision.sweep(hull, probe_start, probe_end);
    if ground.startsolid || !ground.hit() || ground.normal.z <= 0.7 {
        return None;
    }
    let feet = ground.end;
    if !feet.is_finite() || collision.sweep(hull, feet, feet).startsolid {
        return None;
    }
    // Straight path from the NPC's current position to the candidate must be
    // unobstructed (the goal is a local maneuver, not a cross-map teleport).
    let reach = collision.sweep(hull, from, feet);
    if reach.startsolid || reach.fraction < 0.999 {
        return None;
    }
    // The candidate must offer a clear firing line to the enemy.
    let eye = config.eye_position(feet);
    if !(line_clear(collision, eye, enemy_center) || line_clear(collision, eye, enemy_eye)) {
        return None;
    }
    Some(feet)
}
