#![forbid(unsafe_code)]
//! Full rigid-body physics for source-rs, built on Rapier 3D (roadmap D12)
//! behind a small, Source-flavoured, headless-testable API.
//!
//! - **World**: Hammer units, Z-up, gravity `(0, 0, -600)`, fixed-step
//!   deterministic simulation (`enhanced-determinism`), dynamic / fixed /
//!   kinematic bodies with boxes, balls, capsules (local Z), cylinders
//!   (local Z), convex hulls and trimeshes.
//! - **Statics**: [`PhysicsWorld::from_collision_world`] turns the map's
//!   [`engine_world::CollisionWorld`] (convex brushes, static-prop OBBs and
//!   displacement/prop triangles) into Rapier static colliders.
//! - **Queries & events**: ray casts, shape intersections, per-body AABBs,
//!   collision start/stop and contact-force events.
//! - **Constraints**: fixed, revolute (hinge + limits), spherical (ball),
//!   rope (max length) and spring joints.
//! - **Ragdolls**: [`ragdoll::RagdollBuilder`] builds jointed multi-body
//!   humanoid ragdolls that react to impulses and explosions.
//! - **Player bridge**: kinematic player proxy that pushes dynamic props,
//!   with per-tick push-out + "standing on prop" support detection so the
//!   existing clipnode/terrain `PlayerController` can stand on crates and
//!   be blocked by heavy props.
//! - **Gravity gun**: [`gravity_gun::GravityGun`] pick/hold/launch state
//!   machine driving bodies through velocity springs.
//!
//! The crate never touches gameplay state directly; callers map body
//! handles to their own props/NPCs.

pub mod character;
pub mod gravity_gun;
pub mod ragdoll;
pub mod ragdoll_skin;
pub mod world;

pub use character::{PlayerResponse, SupportInfo};
pub use gravity_gun::{
    GravityGun, GravityGunConfig, GravityGunDenied, GravityGunEvent, GravityGunSnapshot,
    GravityGunState, HeldInfo,
};
pub use ragdoll::{Ragdoll, RagdollBuilder, RagdollPart, RagdollSpec};
pub use ragdoll_skin::{
    RAGDOLL_PART_COUNT, RagdollPartKind, RagdollPartPose, RagdollPose, RagdollSkinRig,
    normalize_rigid_transform, rigid_transform,
};
pub use world::{
    BodyDesc, BodyHandle, BodyKind, BodyState, JointDesc, JointHandle, PhysicsEvent, PhysicsWorld,
    RayHit, ShapeDesc, StaticBuildReport,
};

/// Source default gravity (`sv_gravity` = 600 units/s², -Z).
pub const GRAVITY: glam::Vec3 = glam::Vec3::new(0.0, 0.0, -600.0);

/// Internal unit conversion between workspace `glam` 0.34 and Rapier's
/// bundled glam (`glamx`) math types. Kept in one place so the rest of the
/// crate (and all public APIs) use workspace `glam` types only.
pub(crate) mod conv {
    use glam::{Quat, Vec3};

    #[inline]
    pub fn vec_to(v: Vec3) -> rapier3d::math::Vector {
        rapier3d::math::Vector::new(v.x, v.y, v.z)
    }

    #[inline]
    pub fn vec_from(v: rapier3d::math::Vector) -> Vec3 {
        Vec3::new(v.x, v.y, v.z)
    }

    #[inline]
    pub fn quat_to(q: Quat) -> rapier3d::math::Rotation {
        rapier3d::math::Rotation::from_xyzw(q.x, q.y, q.z, q.w)
    }

    #[inline]
    pub fn quat_from(q: rapier3d::math::Rotation) -> Quat {
        Quat::from_xyzw(q.x, q.y, q.z, q.w)
    }
}
