//! Collision query types shared by world (implementation) and player (consumer).
//!
//! World space is Hammer units, Z-up. A "hull" is an axis-aligned box swept
//! through the BSP; `Trace` describes the first blocking hit.

use glam::Vec3;

/// Axis-aligned hull in Hammer units (e.g. the player's 32×32×72 box).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hull {
    pub mins: Vec3,
    pub maxs: Vec3,
}

impl Hull {
    pub const PLAYER_STANDING: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, -36.0),
        maxs: Vec3::new(16.0, 16.0, 36.0),
    };

    pub const PLAYER_DUCKED: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, -18.0),
        maxs: Vec3::new(16.0, 16.0, 18.0),
    };

    pub const POINT: Hull = Hull {
        mins: Vec3::ZERO,
        maxs: Vec3::ZERO,
    };
}

/// Result of a swept-hull trace against the world.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trace {
    /// 0.0 = blocked at start, 1.0 = no hit along the sweep.
    pub fraction: f32,
    /// Position at the stopping point (start + fraction * (end - start)).
    pub end: Vec3,
    /// Surface normal at the hit (zero when nothing was hit).
    pub normal: Vec3,
    pub startsolid: bool,
    pub allsolid: bool,
}

impl Trace {
    pub const CLEAR: Trace = Trace {
        fraction: 1.0,
        end: Vec3::ZERO,
        normal: Vec3::ZERO,
        startsolid: false,
        allsolid: false,
    };

    pub fn hit(&self) -> bool {
        self.fraction < 1.0
    }
}

/// One climbable ladder exposed by the world to player movement.
///
/// HL2 single-player maps describe ladders with `func_useableladder` point
/// entities (`point0`/`point1` mount positions), paired
/// `func_ladderendpoint` entities, and older `func_ladder` brush volumes.
/// `bottom`/`top` are feet-origin mount positions (Source `CFuncLadder`
/// endpoints, ordered with `top.z >= bottom.z` for vertical ladders).
#[derive(Debug, Clone, PartialEq)]
pub struct Ladder {
    /// Entity index (or synthetic pair id) for diagnostics.
    pub id: u32,
    /// Targetname of the source entity (may be empty).
    pub name: String,
    /// Bottom mount position (player feet origin), Hammer units.
    pub bottom: Vec3,
    /// Top mount position (player feet origin), Hammer units.
    pub top: Vec3,
    /// Half-width laterally across the ladder face; lateral slides clamp to
    /// `-half_width..=half_width` around the mounting line.
    pub half_width: f32,
    /// `StartDisabled` / disabled state at map load.
    pub disabled: bool,
    /// `SF_LADDER_DONTGETON` (fake ladder used only as an auto-mount point).
    pub fake: bool,
    /// Optional `ladderSurfaceProperties` key.
    pub surface: Option<String>,
    /// `info_ladder_dismount` nodes associated with this ladder (world
    /// origins, within Source's 100 u search radius of the ladder line).
    pub dismounts: Vec<Vec3>,
    /// World-space AABB for `func_ladder` brush volumes; `None` for point
    /// ladders (`func_useableladder` / `func_ladderendpoint`).
    pub volume_bounds: Option<(Vec3, Vec3)>,
}

impl Ladder {
    /// Normalised bottom-to-top climb axis (zero for a degenerate ladder).
    pub fn axis(&self) -> Vec3 {
        let delta = self.top - self.bottom;
        let len = delta.length();
        if len.is_finite() && len > 1e-6 {
            delta / len
        } else {
            Vec3::Z
        }
    }

    /// Length of the climb segment.
    pub fn length(&self) -> f32 {
        let delta = self.top - self.bottom;
        let len = delta.length();
        if len.is_finite() { len } else { 0.0 }
    }

    /// True when the ladder can be mounted/climbed.
    pub fn is_climbable(&self) -> bool {
        !self.disabled
            && !self.fake
            && self.length() > 1e-3
            && self.bottom.is_finite()
            && self.top.is_finite()
    }

    /// Closest point on the ladder line segment to `point`.
    pub fn closest_point(&self, point: Vec3) -> Vec3 {
        let delta = self.top - self.bottom;
        let len_sq = delta.length_squared();
        if !len_sq.is_finite() || len_sq <= 1e-12 {
            return self.bottom;
        }
        let t = ((point - self.bottom).dot(delta) / len_sq).clamp(0.0, 1.0);
        if t.is_finite() {
            self.bottom + delta * t
        } else {
            self.bottom
        }
    }

    /// Distance from `point` to the ladder line segment.
    pub fn distance_to(&self, point: Vec3) -> f32 {
        (point - self.closest_point(point)).length()
    }

    /// Parametric position along the ladder (0 at bottom, `length()` at top).
    pub fn along(&self, point: Vec3) -> f32 {
        let axis = self.axis();
        (point - self.bottom).dot(axis)
    }
}

/// Implemented by `engine-world`'s collision structure.
pub trait CollisionQuery {
    fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace;

    /// Highest walkable displacement-terrain surface height (world Z)
    /// at `(x, y)`, if any. Used by the player controller as a
    /// heightfield safety net against falling through displacement
    /// terrain at cliff edges. Default: no terrain.
    fn terrain_height(&self, _x: f32, _y: f32) -> Option<f32> {
        None
    }

    /// Climbable ladders in the world (Source `func_useableladder` /
    /// `func_ladderendpoint` / `func_ladder`). Default: none.
    fn ladders(&self) -> &[Ladder] {
        &[]
    }
}

/// A `CollisionQuery` that never blocks (used by tests and noclip).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoCollision;

impl CollisionQuery for NoCollision {
    fn sweep(&self, _hull: Hull, _start: Vec3, end: Vec3) -> Trace {
        Trace {
            end,
            ..Trace::CLEAR
        }
    }
}

#[cfg(test)]
mod ladder_tests {
    use super::*;

    #[test]
    fn ladder_segment_math_and_climbability() {
        let ladder = Ladder {
            id: 7,
            name: "ladder_a".to_string(),
            bottom: Vec3::new(10.0, 20.0, 0.0),
            top: Vec3::new(10.0, 20.0, 200.0),
            half_width: 24.0,
            disabled: false,
            fake: false,
            surface: Some("ladder".to_string()),
            dismounts: Vec::new(),
            volume_bounds: None,
        };
        assert!(ladder.is_climbable());
        assert!((ladder.length() - 200.0).abs() < 1e-5);
        assert!((ladder.axis() - Vec3::Z).length() < 1e-6);
        let closest = ladder.closest_point(Vec3::new(18.0, 20.0, 100.0));
        assert!((closest - Vec3::new(10.0, 20.0, 100.0)).length() < 1e-5);
        assert!((ladder.distance_to(Vec3::new(18.0, 20.0, 100.0)) - 8.0).abs() < 1e-5);
        assert!(
            (ladder.closest_point(Vec3::new(10.0, 20.0, -40.0)) - ladder.bottom).length() < 1e-5
        );
        assert!((ladder.along(Vec3::new(0.0, 0.0, 150.0)) - 150.0).abs() < 1e-4);
        let mut disabled = ladder.clone();
        disabled.disabled = true;
        assert!(!disabled.is_climbable());
        let mut fake = ladder;
        fake.fake = true;
        assert!(!fake.is_climbable());
    }
}
