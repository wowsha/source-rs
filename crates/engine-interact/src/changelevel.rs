//! `trigger_changelevel` landing resolution.
//!
//! Source maps pair a `trigger_changelevel`'s `landmark` key with an
//! `info_landmark` entity (the reference point) and usually a
//! `trigger_transition` brush volume carrying the same targetname. On arrival
//! the player is placed at the landmark, constrained to the transition
//! volume, and nudged upward until the standing hull is free. This is a
//! simplified landing (no old-map relative offset transfer) that keeps the
//! player inside the destination map's transition area.

use engine_core::collision::Hull;
use engine_entities::{Entity, EntitySystem, Obb};
use engine_world::CollisionWorld;
use glam::Vec3;

/// Upward nudge applied when a landmark spawn starts inside solid geometry.
pub const LANDMARK_NUDGE_HEIGHT: f32 = 16.0;
/// Maximum nudges tried while resolving a landmark spawn.
pub const MAX_LANDMARK_NUDGES: u32 = 8;
/// Margin kept from the transition volume's side walls.
const VOLUME_MARGIN: f32 = 24.0;

/// Resolved destination spawn for a map transition.
#[derive(Debug, Clone, PartialEq)]
pub struct TransitionSpawn {
    /// Player feet origin in the destination map.
    pub feet: Vec3,
    /// `info_landmark` origin before clamping/nudging.
    pub landmark_origin: Vec3,
    /// Landmark name that was matched (empty when falling back).
    pub landmark: String,
    /// True when a matching `trigger_transition` brush volume was found.
    pub in_transition_volume: bool,
    /// Upward 16u nudges applied to escape `startsolid`.
    pub nudges: u32,
    /// True when the final feet position is still inside solid geometry.
    pub startsolid: bool,
}

/// Find an `info_landmark` by targetname (case-insensitive).
pub fn find_landmark<'a>(entities: &'a [Entity], landmark: &str) -> Option<&'a Entity> {
    let want = landmark.trim();
    if want.is_empty() {
        return None;
    }
    entities
        .iter()
        .find(|e| e.classname == "info_landmark" && e.targetname.eq_ignore_ascii_case(want))
}

/// World-space OBBs of `trigger_transition` brush volumes matching `landmark`.
pub fn transition_volumes(entities: &[Entity], landmark: &str) -> Vec<Obb> {
    let want = landmark.trim();
    if want.is_empty() {
        return Vec::new();
    }
    entities
        .iter()
        .filter(|e| e.classname == "trigger_transition" && e.targetname.eq_ignore_ascii_case(want))
        .filter_map(|e| {
            let (mins, maxs) = e.model_bounds?;
            Some(Obb::from_local_aabb(mins, maxs, e.base_transform))
        })
        .collect()
}

/// Resolve the destination feet position for `landmark` in `entities`.
///
/// Returns `None` when the map has no matching `info_landmark`, letting the
/// caller fall back to the map's normal `info_player_start` spawn.
pub fn resolve_landmark_spawn(
    entities: &EntitySystem,
    landmark: &str,
    hull: Hull,
    collision: Option<&CollisionWorld>,
) -> Option<TransitionSpawn> {
    let all = entities.entities();
    let marker = find_landmark(all, landmark)?;
    let landmark_origin = marker.origin;
    let volumes = transition_volumes(all, landmark);
    let mut feet = landmark_origin;
    let mut in_volume = false;
    if let Some(volume) = volumes.first() {
        let (mins, maxs) = volume.aabb();
        let lo_x = mins.x + VOLUME_MARGIN;
        let hi_x = (maxs.x - VOLUME_MARGIN).max(lo_x);
        let lo_y = mins.y + VOLUME_MARGIN;
        let hi_y = (maxs.y - VOLUME_MARGIN).max(lo_y);
        feet.x = feet.x.clamp(lo_x, hi_x);
        feet.y = feet.y.clamp(lo_y, hi_y);
        if feet.z < mins.z || feet.z > maxs.z {
            feet.z = (mins.z + maxs.z) * 0.5;
        }
        in_volume = true;
    }

    let mut nudges = 0u32;
    let mut startsolid = false;
    if let Some(world) = collision {
        while nudges < MAX_LANDMARK_NUDGES {
            let trace = world.trace_hull(hull, feet, feet);
            if !trace.startsolid {
                break;
            }
            nudges += 1;
            feet += Vec3::Z * LANDMARK_NUDGE_HEIGHT;
        }
        startsolid = world.trace_hull(hull, feet, feet).startsolid;
    }

    Some(TransitionSpawn {
        feet,
        landmark_origin,
        landmark: marker.targetname.clone(),
        in_transition_volume: in_volume,
        nudges,
        startsolid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::Hull;

    const HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    #[test]
    fn landmark_spawn_uses_info_landmark_without_volume() {
        let entities = EntitySystem::from_entity_lump_text(
            r#"
            {
                "classname" "info_landmark"
                "targetname" "trans_a"
                "origin" "100 200 300"
            }
            {
                "classname" "info_player_start"
                "origin" "0 0 0"
            }
            "#,
        )
        .expect("entities");
        let spawn = resolve_landmark_spawn(&entities, "trans_a", HULL, None).expect("landmark");
        assert_eq!(spawn.feet, Vec3::new(100.0, 200.0, 300.0));
        assert!(!spawn.in_transition_volume);
        assert!(!spawn.startsolid);
        assert!(resolve_landmark_spawn(&entities, "missing", HULL, None).is_none());
        assert!(resolve_landmark_spawn(&entities, "", HULL, None).is_none());
    }

    #[test]
    fn transition_volume_clamps_landmark_and_nudges_out_of_solid() {
        // Synthetic volume entity with manual brush bounds (the text parser
        // has no BSP model table).
        let mut entities = EntitySystem::from_entity_lump_text(
            r#"
            {
                "classname" "info_landmark"
                "targetname" "L"
                "origin" "900 0 0"
            }
            {
                "classname" "trigger_transition"
                "targetname" "L"
                "model" "*1"
            }
            "#,
        )
        .expect("entities");
        let tt = entities
            .entities()
            .iter()
            .find(|e| e.classname == "trigger_transition")
            .expect("trigger_transition")
            .id;
        let entity = entities.entity_mut(tt).expect("entity");
        entity.model_bounds = Some((
            Vec3::new(-200.0, -200.0, 0.0),
            Vec3::new(200.0, 200.0, 200.0),
        ));
        entity.base_transform = glam::Mat4::IDENTITY;
        entity.transform = glam::Mat4::IDENTITY;
        let spawn = resolve_landmark_spawn(&entities, "L", HULL, None).expect("spawn");
        assert!(spawn.in_transition_volume);
        assert!(spawn.feet.x <= 176.0 + 1e-4, "clamped x = {}", spawn.feet.x);
        assert!(spawn.feet.y.abs() <= 176.0 + 1e-4);

        // Solid floor at z>=0..: landing at z=0 startsolid? A floor below
        // feet does not intersect the feet hull until it overlaps.
        let mut world = CollisionWorld::empty();
        assert!(world.add_collision_obb(
            Vec3::new(0.0, 0.0, -10.0),
            Vec3::new(200.0, 200.0, 10.0),
            glam::Mat3::IDENTITY,
            engine_world::collision::CollisionSource::Prop(0),
        ));
        world.finalize();
        // Landmark feet at z=0 sits on the floor top (z=0), hull spans 0..72
        // so not startsolid. Put a ceiling block at z=-5..5 to force nudging.
        let mut world2 = CollisionWorld::empty();
        assert!(world2.add_collision_obb(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(200.0, 200.0, 10.0),
            glam::Mat3::IDENTITY,
            engine_world::collision::CollisionSource::Prop(0),
        ));
        world2.finalize();
        let spawn = resolve_landmark_spawn(&entities, "L", HULL, Some(&world2)).expect("spawn");
        assert!(
            spawn.nudges >= 1,
            "expected upward nudges, got {}",
            spawn.nudges
        );
        assert!(!spawn.startsolid);
    }
}
