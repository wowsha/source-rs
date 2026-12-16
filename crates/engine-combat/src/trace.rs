//! Hitscan / melee world tracing + the NPC/target damage interface.
//!
//! [`WorldTrace`] is the combat-side view of collision: a point ray that
//! reports hit point, distance, outward normal and surface provenance. It
//! is implemented for `engine_world::CollisionWorld` (brushes, displacement
//! terrain and static-prop OBBs) and can be implemented synthetically in
//! tests. [`CombatTargets`] is the mutating/query interface NPC runtime
//! code implements so weapon hits and explosions can damage entities; the
//! app passes a no-op implementation until NPCs exist.

use engine_core::collision::Hull;
use engine_world::collision::{CollisionSource, CollisionWorld};
use glam::Vec3;

use crate::weapon::WeaponId;

/// What a hitscan/melee ray hit in the world.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceKind {
    Brush,
    Terrain,
    /// Static prop instance index (map `prps` list).
    Prop(u32),
    /// Hit with no attributable source (e.g. empty/synthetic world).
    Unknown,
}

impl SurfaceKind {
    pub fn label(self) -> &'static str {
        match self {
            SurfaceKind::Brush => "brush",
            SurfaceKind::Terrain => "terrain",
            SurfaceKind::Prop(_) => "prop",
            SurfaceKind::Unknown => "world",
        }
    }
}

/// One world ray hit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldHit {
    pub point: Vec3,
    pub normal: Vec3,
    pub distance: f32,
    pub surface: SurfaceKind,
}

/// Point-ray query used by weapons and grenades.
pub trait WorldTrace {
    /// Trace `start -> end`; returns the first blocking hit, if any.
    fn trace_ray(&self, start: Vec3, end: Vec3) -> Option<WorldHit>;
}

impl<T: WorldTrace + ?Sized> WorldTrace for &T {
    fn trace_ray(&self, start: Vec3, end: Vec3) -> Option<WorldHit> {
        (**self).trace_ray(start, end)
    }
}

/// A `WorldTrace` that never hits (tests / noclip).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoWorld;

impl WorldTrace for NoWorld {
    fn trace_ray(&self, _start: Vec3, _end: Vec3) -> Option<WorldHit> {
        None
    }
}

impl WorldTrace for CollisionWorld {
    fn trace_ray(&self, start: Vec3, end: Vec3) -> Option<WorldHit> {
        if !start.is_finite() || !end.is_finite() {
            return None;
        }
        let delta = end - start;
        let length = delta.length();
        if length <= 1e-6 {
            return None;
        }
        let trace = self.trace_hull(Hull::POINT, start, end);
        if trace.fraction >= 1.0 && !trace.startsolid {
            return None;
        }
        let fraction = trace.fraction.clamp(0.0, 1.0);
        let distance = length * fraction;
        let point = if trace.startsolid && fraction == 0.0 {
            start
        } else {
            start + delta * fraction
        };
        // Attribute the hit surface from the diagnostic list: earliest
        // hit whose fraction matches the sweep result.
        let surface = self
            .debug_hits(Hull::POINT, start, end)
            .into_iter()
            .filter(|hit| (hit.fraction - fraction).abs() <= 1e-4)
            .min_by(|a, b| a.fraction.total_cmp(&b.fraction))
            .map(|hit| match hit.source {
                CollisionSource::Brush => SurfaceKind::Brush,
                CollisionSource::Terrain => SurfaceKind::Terrain,
                CollisionSource::Prop(index) => SurfaceKind::Prop(index),
            })
            .unwrap_or(SurfaceKind::Unknown);
        Some(WorldHit {
            point,
            normal: trace.normal,
            distance,
            surface,
        })
    }
}

/// Stable id of a damageable target (NPC / test target / breakable).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TargetId(pub u32);

/// Damage classification (mirrors Source DMG_* categories loosely).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DamageType {
    Bullet,
    Buckshot,
    Club,
    Explosive,
    /// Crossbow bolt (piercing hitscan).
    Bolt,
    /// AR2 energy orb / pulse splash.
    Energy,
    Generic,
}

impl DamageType {
    pub fn label(self) -> &'static str {
        match self {
            DamageType::Bullet => "bullet",
            DamageType::Buckshot => "buckshot",
            DamageType::Club => "club",
            DamageType::Explosive => "explosive",
            DamageType::Bolt => "bolt",
            DamageType::Energy => "energy",
            DamageType::Generic => "generic",
        }
    }
}

/// Ray hit against a damageable target.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TargetHit {
    pub target: TargetId,
    /// Distance along the ray from the shot origin (world units).
    pub distance: f32,
    pub point: Vec3,
    pub normal: Vec3,
    /// Per-target hit-zone scale (e.g. 2.0 for a head hit). Use 1.0 for
    /// body shots.
    pub damage_scale: f32,
}

impl TargetHit {
    pub fn new(target: TargetId, distance: f32, point: Vec3, normal: Vec3) -> Self {
        Self {
            target,
            distance,
            point,
            normal,
            damage_scale: 1.0,
        }
    }
}

/// Damage delivered to one target. The NPC runtime receives this from
/// weapon traces, melee swings and grenade blasts.
#[derive(Debug, Clone, PartialEq)]
pub struct DamageEvent {
    pub target: TargetId,
    pub attacker_weapon: WeaponId,
    pub damage_type: DamageType,
    /// Final damage after range falloff and hit-zone scale.
    pub damage: f32,
    /// Hit / explosion position in world space.
    pub position: Vec3,
    /// Unit direction of the hit / blast away from the origin.
    pub direction: Vec3,
    /// Surface normal at the hit (zero for radial blast events).
    pub normal: Vec3,
    /// Distance from the shot origin (0 for melee/explosion center).
    pub distance: f32,
    /// True when the shot came from the weapon's secondary fire.
    pub secondary: bool,
    /// True for radial explosion damage.
    pub explosive: bool,
}

/// Result reported by [`CombatTargets::apply_damage`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DamageResult {
    /// Damage actually applied (after target-side armor/resistance),
    /// used by the HUD hit marker.
    pub damage_dealt: f32,
    pub killed: bool,
    pub remaining_health: Option<f32>,
}

impl DamageResult {
    pub fn applied(damage_dealt: f32, remaining_health: f32) -> Self {
        Self {
            damage_dealt: damage_dealt.max(0.0),
            killed: remaining_health <= 0.0,
            remaining_health: Some(remaining_health),
        }
    }
}

/// Interface implemented by the NPC registry / test targets.
///
/// `raycast` returns the nearest target hit along `origin + dir * t`
/// (`0 <= t <= max_dist`). World geometry is traced separately by combat;
/// combat picks whichever hit (target or world) is nearer.
pub trait CombatTargets {
    fn raycast(&self, _origin: Vec3, _dir: Vec3, _max_dist: f32) -> Option<TargetHit> {
        None
    }

    fn apply_damage(&mut self, _event: &DamageEvent) -> DamageResult {
        DamageResult::default()
    }

    /// Center position for radial explosion distance tests.
    fn target_center(&self, _id: TargetId) -> Option<Vec3> {
        None
    }

    /// All live targets whose bounding volume intersects the sphere.
    fn targets_in_radius(&self, _center: Vec3, _radius: f32) -> Vec<TargetId> {
        Vec::new()
    }
}

impl<T: CombatTargets + ?Sized> CombatTargets for &mut T {
    fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TargetHit> {
        (**self).raycast(origin, dir, max_dist)
    }

    fn apply_damage(&mut self, event: &DamageEvent) -> DamageResult {
        (**self).apply_damage(event)
    }

    fn target_center(&self, id: TargetId) -> Option<Vec3> {
        (**self).target_center(id)
    }

    fn targets_in_radius(&self, center: Vec3, radius: f32) -> Vec<TargetId> {
        (**self).targets_in_radius(center, radius)
    }
}

/// A `CombatTargets` with no targets (used by the app until NPC runtime is
/// merged).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoTargets;

impl CombatTargets for NoTargets {}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_world::collision::CollisionSource;
    use glam::Mat3;

    fn wall_world() -> CollisionWorld {
        let mut world = CollisionWorld::empty();
        // A prop OBB wall centred at x=200 (west face x=192).
        assert!(world.add_collision_obb(
            Vec3::new(200.0, 0.0, 50.0),
            Vec3::new(8.0, 64.0, 64.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(7),
        ));
        world.finalize();
        world
    }

    #[test]
    fn collision_world_ray_reports_point_normal_distance_surface() {
        let world = wall_world();
        let start = Vec3::new(0.0, 0.0, 50.0);
        let end = Vec3::new(400.0, 0.0, 50.0);
        let hit = world.trace_ray(start, end).expect("ray hits wall");
        assert_eq!(hit.surface, SurfaceKind::Prop(7));
        assert!(
            (hit.normal - Vec3::NEG_X).length() < 1e-4,
            "{:?}",
            hit.normal
        );
        assert!((hit.point.x - 192.0).abs() < 0.05, "point {:?}", hit.point);
        assert!(
            (hit.distance - 192.0).abs() < 0.05,
            "distance {}",
            hit.distance
        );

        // A ray that misses everything returns None.
        let miss_end = Vec3::new(0.0, 300.0, 50.0);
        assert!(
            world
                .trace_ray(start, start + (miss_end - start) * 5.0)
                .is_none()
        );
        // NoWorld never hits.
        assert!(NoWorld.trace_ray(start, end).is_none());
    }

    #[test]
    fn ray_through_prop_triangle_mesh_reports_prop_source() {
        let mut world = CollisionWorld::empty();
        // CCW triangle facing -X at x=100 (outward normal -X).
        let added = world.add_collision_mesh(
            &[[100.0, -50.0, 0.0], [100.0, 50.0, 0.0], [100.0, 0.0, 100.0]],
            &[0, 2, 1],
            CollisionSource::Prop(3),
        );
        assert_eq!(added, 1);
        let hit = world
            .trace_ray(Vec3::new(0.0, 0.0, 25.0), Vec3::new(200.0, 0.0, 25.0))
            .expect("ray hits triangle");
        assert_eq!(hit.surface, SurfaceKind::Prop(3));
        assert!(
            (hit.distance - 100.0).abs() < 0.1,
            "distance {}",
            hit.distance
        );
        assert!(hit.normal.x < -0.8, "normal {:?}", hit.normal);
    }
}
