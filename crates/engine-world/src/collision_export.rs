//! Read-only export of the static collision geometry for external physics
//! runtimes (kept as a child module of `collision` so `CollisionWorld`
//! internals stay private elsewhere).
//!
//! The export is a plain owned snapshot: world-space brush half-spaces,
//! oriented boxes for static props and triangle soup for terrain / prop
//! meshes. `engine-physics` turns these into static rigid colliders.

use glam::{Mat3, Vec3};

/// Static collision geometry snapshot for physics collider construction.
#[derive(Debug, Clone, Default)]
pub struct PhysicsCollisionExport {
    /// Convex solid brushes (worldspawn + brush entities), world space.
    pub brushes: Vec<PhysicsBrushExport>,
    /// Oriented boxes for static props.
    pub obbs: Vec<PhysicsObbExport>,
    /// World-space triangles (displacement terrain first, then static-prop
    /// mesh triangles).
    pub triangles: Vec<[Vec3; 3]>,
}

/// One convex brush: intersection of half-spaces `n · x <= d`.
#[derive(Debug, Clone)]
pub struct PhysicsBrushExport {
    pub planes: Vec<(Vec3, f32)>,
    pub mins: Vec3,
    pub maxs: Vec3,
    pub model_index: u32,
}

/// One static prop oriented box (`world = rotation * local + center`,
/// `local in [-half, half]`).
#[derive(Debug, Clone)]
pub struct PhysicsObbExport {
    pub center: Vec3,
    pub half: Vec3,
    pub rotation: Mat3,
}

impl super::CollisionWorld {
    /// Export every active static collider (solid brushes, static-prop OBBs
    /// and collision triangles) as owned world-space math. Brush models
    /// runtime-disabled via [`Self::disable_brush_model`] are omitted.
    pub fn physics_export(&self) -> PhysicsCollisionExport {
        let brushes = self
            .brushes
            .iter()
            .filter(|brush| !self.disabled_models.is_disabled(brush.model_index))
            .map(|brush| PhysicsBrushExport {
                planes: brush
                    .planes
                    .iter()
                    .filter(|plane| !plane.bevel)
                    .map(|plane| (plane.normal, plane.dist))
                    .collect(),
                mins: brush.mins,
                maxs: brush.maxs,
                model_index: brush.model_index,
            })
            .collect();
        let obbs = self
            .obbs
            .iter()
            .map(|obb| PhysicsObbExport {
                center: obb.center,
                half: obb.half,
                rotation: obb.rotation,
            })
            .collect();
        let triangles = self
            .triangles
            .iter()
            .filter(|tri| !self.disabled_models.is_disabled(tri.model_index))
            .map(|tri| tri.verts)
            .collect();
        PhysicsCollisionExport {
            brushes,
            obbs,
            triangles,
        }
    }
}
