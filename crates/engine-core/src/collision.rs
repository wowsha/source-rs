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
