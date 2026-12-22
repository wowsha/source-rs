use super::*;
use crate::{SUIT_AMOUNT, apply_pickup};
use engine_combat::{CombatState, DamageEvent, DamageType, WeaponCatalog, WeaponId};
use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_world::collision::CollisionSource;
use glam::Vec3;

const FEET_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 72.0),
};

fn floor_world() -> CollisionWorld {
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(500.0, 500.0, 50.0),
        glam::Mat3::IDENTITY,
        CollisionSource::Prop(0),
    ));
    world.finalize();
    world
}

fn player_at(position: Vec3, velocity: Vec3) -> PlayerContact {
    PlayerContact {
        position,
        velocity,
        eye: position + Vec3::Z * 64.0,
        hull: FEET_HULL,
    }
}

fn lookup_for(models: &[(&str, (Vec3, Vec3))]) -> impl Fn(&str) -> Option<(Vec3, Vec3)> + use<> {
    let map: std::collections::HashMap<String, (Vec3, Vec3)> = models
        .iter()
        .map(|(name, bounds)| (name.to_string(), *bounds))
        .collect();
    move |model: &str| map.get(model).copied()
}

fn crate_bounds() -> (Vec3, Vec3) {
    (Vec3::new(-16.0, -16.0, 0.0), Vec3::new(16.0, 16.0, 32.0))
}

#[test]
fn prop_falls_rests_and_sleeps_on_synthetic_floor() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "origin" "0 0 100"
            "angles" "0 0 0"
            "model" "models/props_junk/wood_crate001a.mdl"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[("models/props_junk/wood_crate001a.mdl", crate_bounds())]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.props.len(), 1);
    let prop = &interact.props[0];
    assert!(prop.asleep, "map props start asleep");
    // Spawn origin z=100, local center z=16 -> center z=116.
    assert!(
        (prop.center.z - 116.0).abs() < 1e-4,
        "center {:?}",
        prop.center
    );
    let start_z = prop.center.z;
    interact.wake_all_props();
    let mut vitals = Vitals::default();
    let mut fell = false;
    for _ in 0..300 {
        interact.step(1.0 / 60.0, None, &world, false, &mut vitals);
        let z = interact.props[0].center.z;
        if z < start_z - 1.0 {
            fell = true;
        }
        if interact.props[0].asleep {
            break;
        }
    }
    let prop = &interact.props[0];
    assert!(fell, "prop must fall under gravity");
    assert!(prop.asleep, "prop should settle asleep");
    // Center rests one local half height (16) above floor z=0.
    assert!(
        (prop.center.z - 16.0).abs() < 0.5,
        "rest z {}",
        prop.center.z
    );
    assert!(prop.velocity.length() < 0.01, "vel {:?}", prop.velocity);
    // Render transform maps the model origin back to the floor.
    let origin = prop.render_transform().transform_point3(Vec3::ZERO);
    assert!((origin.z - 0.0).abs() < 0.5, "model origin z {}", origin.z);
    assert!(prop.on_ground);
}

#[test]
fn player_push_and_impulse_move_prop_and_correct_player() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "origin" "0 0 0"
            "model" "models/props_junk/wood_crate001a.mdl"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[("models/props_junk/wood_crate001a.mdl", crate_bounds())]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    let mut vitals = Vitals::default();

    // Player hull at x=-28 spans [-44, -12]; crate spans [-16, 16]: 4u overlap.
    let player = player_at(Vec3::new(-28.0, 0.0, 0.0), Vec3::new(140.0, 0.0, 0.0));
    let correction = interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    assert!(
        correction.x < -0.5,
        "player should be pushed back from the crate, got {correction:?}"
    );
    assert!(
        interact.props[0].velocity.x > 0.0,
        "crate should be pushed +X, vel {:?}",
        interact.props[0].velocity
    );
    assert!(!interact.props[0].asleep);
    let start_x = interact.props[0].center.x;
    for _ in 0..60 {
        interact.step(1.0 / 60.0, None, &world, false, &mut vitals);
    }
    assert!(
        interact.props[0].center.x > start_x + 0.2,
        "crate should move after push: {} -> {}",
        start_x,
        interact.props[0].center.x
    );

    // Explicit impulse (G/attack style) wakes and moves a sleeping prop.
    interact.props[0].asleep = true;
    let before = interact.props[0].center;
    interact.apply_impulse(
        0,
        Vec3::new(600.0, 0.0, 50.0),
        Some(interact.props[0].center),
    );
    assert!(!interact.props[0].asleep);
    for _ in 0..90 {
        interact.step(1.0 / 60.0, None, &world, false, &mut vitals);
    }
    let after = interact.props[0].center;
    assert!(
        (after - before).length() > 1.0,
        "impulse should move prop: {before:?} -> {after:?}"
    );
    // push_prop_in_front finds a prop along the player's eye ray.
    let eye = interact.props[0].center - Vec3::X * 80.0;
    let hit = interact.push_prop_in_front(eye, Vec3::X, 200.0, 500.0);
    assert_eq!(hit, Some(0));
    assert!(interact.props[0].velocity.x > 0.0);
}

#[test]
fn player_standing_below_prop_is_not_pushed_horizontally() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "origin" "0 0 100"
            "model" "models/props_junk/wood_crate001a.mdl"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[("models/props_junk/wood_crate001a.mdl", crate_bounds())]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    let mut vitals = Vitals::default();
    // Prop center z=116, bottom 100, top 132. Player feet 0 -> top 72: no overlap.
    let correction = interact.step(
        1.0 / 60.0,
        Some(player_at(Vec3::new(0.0, 0.0, 0.0), Vec3::ZERO)),
        &world,
        false,
        &mut vitals,
    );
    assert_eq!(correction, Vec3::ZERO);
}

#[test]
fn pickup_proximity_requests_apply_and_reject_when_full() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "item_healthkit"
            "origin" "0 0 0"
        }
        {
            "classname" "item_battery"
            "origin" "400 0 0"
        }
        {
            "classname" "weapon_pistol"
            "origin" "0 400 0"
        }
        {
            "classname" "item_dynamic_resupply"
            "origin" "0 0 0"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.pickups.len(), 3, "spawner markers are not pickups");
    assert_eq!(interact.pickups[0].kind, PickupKind::HealthKit);
    assert_eq!(
        interact.pickups[2].kind,
        PickupKind::Weapon(WeaponId::Pistol)
    );

    let mut state = CombatState::new(WeaponCatalog::builtin());
    state.apply_player_damage(40.0, DamageType::Bullet);
    let mut vitals = Vitals::default();
    let player = player_at(Vec3::ZERO, Vec3::ZERO);

    // Step with the player standing on the medkit: request emitted, pickup
    // stays until resolved.
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    let events = interact.drain_events();
    let request = events
        .iter()
        .find_map(|e| match e {
            InteractEvent::PickupRequest {
                pickup_id, kind, ..
            } => Some((*pickup_id, *kind)),
            _ => None,
        })
        .expect("medkit pickup request");
    assert_eq!(request.1, PickupKind::HealthKit);
    assert!(interact.pickups[0].alive && interact.pickups[0].request_pending);

    let outcome = apply_pickup(request.1, &mut state).expect("heals");
    assert!(outcome.text.contains("HEALTH"), "{}", outcome.text);
    assert!((state.vitals().health - 85.0).abs() < 1e-4);
    interact.resolve_pickup(request.0, true);
    assert!(!interact.pickups[0].alive);
    assert_eq!(interact.summary().pickups_collected, 1);

    // No pending duplicate request on the following step.
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    assert!(interact.drain_events().is_empty());

    // Full health refuses the next medkit and retries after cooldown.
    interact.spawn_pickup(PickupKind::HealthKit, Vec3::ZERO, [0.0, 0.0, 0.0]);
    let full_state = CombatState::new(WeaponCatalog::builtin());
    let mut state = full_state;
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    let request = interact
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            InteractEvent::PickupRequest {
                pickup_id, kind, ..
            } => Some((pickup_id, kind)),
            _ => None,
        })
        .expect("request even at full health");
    assert!(apply_pickup(request.1, &mut state).is_none());
    interact.resolve_pickup(request.0, false);
    let rejected = interact
        .pickups
        .iter()
        .find(|p| p.id == request.0)
        .expect("pickup kept");
    assert!(rejected.alive && !rejected.request_pending && rejected.cooldown > 0.0);
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    assert!(interact.drain_events().is_empty(), "cooldown prevents spam");
    // Battery and weapon at their locations require the player to walk there.
    let far = player_at(Vec3::new(400.0, 0.0, 0.0), Vec3::ZERO);
    interact.step(1.0 / 60.0, Some(far), &world, false, &mut vitals);
    let events = interact.drain_events();
    assert!(events.iter().any(|e| matches!(
        e,
        InteractEvent::PickupRequest {
            kind: PickupKind::Battery,
            ..
        }
    )));
}

#[test]
fn stations_require_hold_use_and_drain_supply_to_cap() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "item_healthcharger"
            "origin" "0 0 36"
            "angles" "0 180 0"
            "Adjustment" "0.5"
            "MaxSupply" "20"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.stations.len(), 1);
    assert_eq!(interact.stations[0].kind, StationKind::HealthCharger);
    assert!((interact.stations[0].rate - 12.5).abs() < 1e-3);
    let mut vitals = Vitals {
        health: 40.0,
        ..Vitals::default()
    };
    let player = player_at(Vec3::ZERO, Vec3::ZERO);

    // Holding nothing does nothing.
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    assert!(interact.drain_events().is_empty());
    assert!((vitals.health - 40.0).abs() < 1e-4);

    // Hold Use for 1.0s: 12.5 health delivered, supply 20 -> 7.5.
    let mut pulse_total = 0.0;
    let mut notices = 0;
    for _ in 0..60 {
        interact.step(1.0 / 60.0, Some(player), &world, true, &mut vitals);
        for event in interact.drain_events() {
            match event {
                InteractEvent::StationPulse { health, .. } => pulse_total += health,
                InteractEvent::Notice { .. } => notices += 1,
                _ => {}
            }
        }
    }
    assert!(
        (pulse_total - 12.5).abs() < 0.2,
        "pulse total {pulse_total}"
    );
    assert!(
        (vitals.health - 52.5).abs() < 0.2,
        "health {}",
        vitals.health
    );
    assert!((interact.stations[0].supply - 7.5).abs() < 0.2);
    assert_eq!(notices, 1, "start notice emitted once per hold");
    assert!(interact.stations[0].using);

    // Release stops use; no further pulses.
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    interact.drain_events();
    assert!(!interact.stations[0].using);

    // Out of range does nothing even while held.
    let far = player_at(Vec3::new(600.0, 0.0, 0.0), Vec3::ZERO);
    interact.step(1.0 / 60.0, Some(far), &world, true, &mut vitals);
    assert!(interact.drain_events().is_empty());
    assert!((vitals.health - 52.5).abs() < 0.2);

    // Hold again until the remaining supply drains; empty notice fires once.
    let mut empty_noticed = false;
    for _ in 0..120 {
        interact.step(1.0 / 60.0, Some(player), &world, true, &mut vitals);
        for event in interact.drain_events() {
            if let InteractEvent::Notice { text, .. } = event
                && text.contains("empty")
            {
                empty_noticed = true;
            }
        }
    }
    assert!(
        (vitals.health - 60.0).abs() < 0.2,
        "health {}",
        vitals.health
    );
    assert!(interact.stations[0].supply <= 1e-4);
    assert!(empty_noticed, "empty notice");
    assert!(interact.stations[0].is_depleted());
}

#[test]
fn suit_charger_caps_at_max_armor_and_ammo_crate_dispenses_with_cooldown() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "item_suitcharger"
            "origin" "0 0 36"
            "Adjustment" "1.0"
        }
        {
            "classname" "item_ammo_crate"
            "origin" "1000 0 0"
            "AmmoType" "3"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.stations.len(), 2);
    assert_eq!(interact.stations[1].kind, StationKind::AmmoCrate);
    assert_eq!(interact.stations[1].ammo, Some((AmmoType::Smg1, 60)));
    let mut vitals = Vitals {
        health: 10.0,
        armor: 90.0,
        ..Vitals::default()
    };
    let player = player_at(Vec3::ZERO, Vec3::ZERO);
    let mut pulse_armor = 0.0;
    for _ in 0..60 {
        interact.step(1.0 / 60.0, Some(player), &world, true, &mut vitals);
        for event in interact.drain_events() {
            if let InteractEvent::StationPulse { armor, health, .. } = event {
                assert_eq!(health, 0.0);
                pulse_armor += armor;
            }
        }
    }
    // Armor was 10 short of the cap: only 10 dispensed, supply only -10.
    assert!((vitals.armor - 100.0).abs() < 1e-3);
    assert!((pulse_armor - 10.0).abs() < 0.2, "armor {pulse_armor}");
    assert!((interact.stations[0].supply - 90.0).abs() < 0.2);

    // Ammo crate: use held near it emits one batch immediately, then waits
    // for the cooldown before another pulse.
    let crate_player = player_at(Vec3::new(1000.0, 0.0, 0.0), Vec3::ZERO);
    interact.step(1.0 / 60.0, Some(crate_player), &world, true, &mut vitals);
    let events = interact.drain_events();
    let ammo_pulse = events.iter().find_map(|e| match e {
        InteractEvent::StationPulse { ammo, .. } => *ammo,
        _ => None,
    });
    assert_eq!(ammo_pulse, Some((AmmoType::Smg1, 60)));
    // Within cooldown no new pulse.
    interact.step(1.0 / 60.0, Some(crate_player), &world, true, &mut vitals);
    assert!(
        !interact
            .drain_events()
            .iter()
            .any(|e| matches!(e, InteractEvent::StationPulse { .. }))
    );
    // After cooldown, another batch.
    for _ in 0..60 {
        interact.step(1.0 / 60.0, Some(crate_player), &world, true, &mut vitals);
    }
    assert!(interact.drain_events().iter().any(|e| matches!(
        e,
        InteractEvent::StationPulse {
            ammo: Some((AmmoType::Smg1, 60)),
            ..
        }
    )));
    assert!(interact.stations[1].uses >= 2);
}

#[test]
fn item_crate_breaks_into_loot_and_debris_via_target_damage() {
    let world = floor_world();
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "item_item_crate"
            "origin" "0 0 0"
            "ItemClass" "item_healthkit"
            "ItemCount" "2"
        }
        {
            "classname" "prop_physics"
            "origin" "300 0 0"
            "model" "models/props_junk/wood_crate001a.mdl"
            "health" "5"
        }
        {
            "classname" "prop_physics"
            "origin" "600 0 0"
            "model" "models/props_junk/oildrum001.mdl"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[
        ("models/items/item_item_crate.mdl", crate_bounds()),
        ("models/props_junk/wood_crate001a.mdl", crate_bounds()),
        (
            "models/props_junk/oildrum001.mdl",
            (Vec3::new(-14.0, -14.0, 0.0), Vec3::new(14.0, 14.0, 47.0)),
        ),
    ]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.props.len(), 3);

    // Raycast hits the crate's OBB and maps to an interact target id.
    let hit = interact
        .raycast_target(Vec3::new(-100.0, 0.0, 16.0), Vec3::X, 300.0)
        .expect("ray hits crate");
    assert_eq!(
        decode_interact_target(hit.target),
        Some((TargetCategory::Prop, 0))
    );
    assert!((hit.point.x + 16.0).abs() < 0.1 || (hit.point.x - 16.0).abs() < 0.1);

    let make_event = |target: TargetId, damage: f32, weapon: WeaponId| DamageEvent {
        target,
        attacker_weapon: weapon,
        damage_type: DamageType::Club,
        damage,
        position: Vec3::new(hit.point.x, hit.point.y, hit.point.z),
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: hit.distance,
        secondary: false,
        explosive: false,
    };
    let result = interact.apply_target_damage(&make_event(hit.target, 4.0, WeaponId::Crowbar));
    assert!(!result.killed && result.damage_dealt == 4.0);
    let health = interact.props[0].breakable.expect("breakable").health;
    assert!((health - 6.0).abs() < 1e-4);
    assert!(
        !interact.props[0].asleep,
        "hit crate wakes and gets impulse"
    );
    let result = interact.apply_target_damage(&make_event(hit.target, 25.0, WeaponId::Crowbar));
    assert!(result.killed);
    assert!(!interact.props[0].alive);
    let events = interact.drain_events();
    assert!(events.iter().any(|e| matches!(
        e,
        InteractEvent::BreakableBroken {
            is_crate: true,
            brush: false,
            ..
        }
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, InteractEvent::BreakableDamaged { .. }))
    );
    // Loot: 2 healthkits spawned; debris chunks spawned.
    let loot: Vec<&Pickup> = interact
        .pickups
        .iter()
        .filter(|p| p.alive && p.kind == PickupKind::HealthKit)
        .collect();
    assert_eq!(loot.len(), 2, "ItemCount=2 healthkits");
    assert!(!interact.debris.is_empty());
    assert_eq!(interact.summary().props_broken, 1);

    // Walking over the dropped loot sends requests that heal the player.
    let mut state = CombatState::new(WeaponCatalog::builtin());
    state.apply_player_damage(80.0, DamageType::Bullet);
    let mut vitals = Vitals::default();
    let player = player_at(Vec3::ZERO, Vec3::ZERO);
    interact.step(1.0 / 60.0, Some(player), &world, false, &mut vitals);
    let mut healed = 0.0;
    for event in interact.drain_events() {
        if let InteractEvent::PickupRequest {
            pickup_id, kind, ..
        } = event
            && let Some(outcome) = apply_pickup(kind, &mut state)
        {
            healed += 1.0;
            assert!(outcome.text.contains("HEALTH"));
            interact.resolve_pickup(pickup_id, true);
        }
    }
    assert!(healed >= 1.0, "loot healthkits should be picked up");
    assert!(state.vitals().health > 20.0);

    // Second prop has breakable health; breaking a wooden crate drops loot.
    let crate2 = interact
        .raycast_target(Vec3::new(300.0 - 100.0, 0.0, 16.0), Vec3::X, 300.0)
        .expect("crate2");
    let mut ev = make_event(crate2.target, 6.0, WeaponId::Crowbar);
    ev.position = crate2.point;
    let res = interact.apply_target_damage(&ev);
    assert!(res.killed);
    let events = interact.drain_events();
    assert!(events.iter().any(|e| matches!(
        e,
        InteractEvent::BreakableBroken {
            is_crate: false,
            brush: false,
            ..
        }
    )));
    assert!(
        interact
            .pickups
            .iter()
            .any(|p| p.alive && p.kind == PickupKind::HealthKit)
    );
    // Non-breakable barrel takes impulse but no damage.
    let barrel = interact
        .raycast_target(Vec3::new(500.0, 0.0, 16.0), Vec3::X, 300.0)
        .expect("barrel");
    let mut ev = make_event(barrel.target, 30.0, WeaponId::Pistol);
    ev.position = barrel.point;
    let res = interact.apply_target_damage(&ev);
    assert_eq!(res.damage_dealt, 0.0);
    assert!(!res.killed);
    assert!(interact.props[2].alive);
    assert!(interact.props[2].velocity.length() > 0.0);

    // Debris expires after its lifetime (broken-model chunks live up to
    // BROKEN_DEBRIS_LIFETIME + stagger, generic cubes DEBRIS_LIFETIME).
    for _ in 0..180 {
        interact.step(0.1, None, &world, false, &mut vitals);
    }
    assert!(interact.debris.is_empty(), "debris expires");
}

#[test]
fn breakable_brush_damage_break_event_and_explosive_barrel() {
    let mut entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "func_breakable"
            "targetname" "window_1_breakable"
            "model" "*1"
            "health" "17"
            "material" "0"
        }
        {
            "classname" "prop_physics_multiplayer"
            "origin" "500 0 0"
            "model" "models/props_c17/oildrum001_explosive.mdl"
            "health" "1"
        }
        "#,
    )
    .expect("entities");
    let brush_id = entities
        .entities()
        .iter()
        .find(|e| e.classname == "func_breakable")
        .expect("func_breakable")
        .id;
    let ent = entities.entity_mut(brush_id).expect("entity");
    ent.model_bounds = Some((Vec3::new(-10.0, -50.0, 0.0), Vec3::new(10.0, 50.0, 100.0)));
    ent.base_transform = glam::Mat4::IDENTITY;
    ent.transform = glam::Mat4::IDENTITY;
    let bounds = lookup_for(&[(
        "models/props_c17/oildrum001_explosive.mdl",
        (Vec3::new(-14.0, -14.0, 0.0), Vec3::new(14.0, 14.0, 47.0)),
    )]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.breakables.len(), 1);
    let hit = interact
        .raycast_target(Vec3::new(-100.0, 0.0, 50.0), Vec3::X, 200.0)
        .expect("ray hits brush");
    assert_eq!(
        decode_interact_target(hit.target),
        Some((TargetCategory::BreakableBrush, 0))
    );
    let event = DamageEvent {
        target: hit.target,
        attacker_weapon: WeaponId::Pistol,
        damage_type: DamageType::Bullet,
        damage: 10.0,
        position: hit.point,
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: hit.distance,
        secondary: false,
        explosive: false,
    };
    let res = interact.apply_target_damage(&event);
    assert!(!res.killed);
    assert_eq!(interact.breakables[0].health, 7.0);
    let res = interact.apply_target_damage(&event);
    assert!(res.killed);
    assert!(interact.breakables[0].broken);
    let events = interact.drain_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, InteractEvent::BreakableBroken { brush: true, .. }))
    );
    assert!(
        interact
            .raycast_target(Vec3::new(-100.0, 0.0, 50.0), Vec3::X, 200.0)
            .is_none(),
        "broken brush is no longer targetable"
    );

    // Explosive barrel: one point of damage breaks it and emits Explosion.
    let barrel = interact
        .raycast_target(Vec3::new(400.0, 0.0, 16.0), Vec3::X, 300.0)
        .expect("barrel");
    let ev = DamageEvent {
        target: barrel.target,
        attacker_weapon: WeaponId::Pistol,
        damage_type: DamageType::Bullet,
        damage: 5.0,
        position: barrel.point,
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: barrel.distance,
        secondary: false,
        explosive: false,
    };
    let res = interact.apply_target_damage(&ev);
    assert!(res.killed);
    let events = interact.drain_events();
    assert!(events.iter().any(|e| matches!(
        e,
        InteractEvent::Explosion { source, .. } if *source == interact.props[0].entity
    )));
    // Explosion radius query finds nearby live targets.
    let _ = EntityId(0);
    assert!(
        interact
            .targets_in_radius(Vec3::new(-500.0, 0.0, 50.0), 10.0)
            .is_empty()
    );
}

#[test]
fn required_models_lists_props_pickups_stations_and_crate_loot() {
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "origin" "0 0 0"
            "model" "models/props_junk/wood_crate001a.mdl"
        }
        {
            "classname" "item_item_crate"
            "origin" "0 0 0"
            "ItemClass" "item_battery"
        }
        {
            "classname" "item_healthcharger"
            "origin" "0 0 0"
        }
        {
            "classname" "item_ammo_crate"
            "origin" "0 0 0"
            "AmmoType" "3"
        }
        {
            "classname" "item_healthkit"
            "origin" "0 0 0"
        }
        {
            "classname" "item_dynamic_resupply"
            "origin" "0 0 0"
        }
        "#,
    )
    .expect("entities");
    let models = required_models(&entities);
    assert!(models.iter().any(|m| m == DEBRIS_MODEL));
    assert!(models.contains(&"models/props_junk/wood_crate001a.mdl".to_string()));
    assert!(models.contains(&"models/items/item_item_crate.mdl".to_string()));
    assert!(models.contains(&"models/items/battery.mdl".to_string()));
    assert!(models.contains(&"models/items/healthkit.mdl".to_string()));
    assert!(models.contains(&"models/props_combine/health_charger001.mdl".to_string()));
    assert!(models.contains(&"models/items/ammocrate_smg1.mdl".to_string()));
    // Breakable wooden entity crates preload their shipped broken models.
    assert!(models.contains(&"models/items/item_item_crate_chunk01.mdl".to_string()));
}

#[test]
fn wooden_breakables_swap_to_shipped_broken_models_and_keep_remains() {
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "origin" "0 0 0"
            "model" "models/props_junk/wood_crate001a.mdl"
            "health" "5"
        }
        {
            "classname" "prop_physics"
            "origin" "200 0 0"
            "model" "models/props_debris/wood_board05a.mdl"
            "health" "10"
        }
        "#,
    )
    .expect("entities");
    let required = required_models(&entities);
    assert!(required.contains(&"models/props_junk/wood_crate001a_damagedmax.mdl".to_string()));
    assert!(required.contains(&"models/props_junk/wood_crate001a_chunk01.mdl".to_string()));
    assert!(required.contains(&"models/props_debris/wood_chunk01a.mdl".to_string()));
    let bounds = lookup_for(&[
        ("models/props_junk/wood_crate001a.mdl", crate_bounds()),
        (
            "models/props_debris/wood_board05a.mdl",
            (Vec3::new(-28.0, -28.0, 0.0), Vec3::new(28.0, 28.0, 10.0)),
        ),
    ]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    let mut vitals = Vitals::default();
    let world = floor_world();
    let hit_event = |cat: TargetCategory, index: usize, damage: f32| DamageEvent {
        target: interact_target_id(cat, index),
        attacker_weapon: WeaponId::Crowbar,
        damage_type: DamageType::Club,
        damage,
        position: Vec3::new(0.0, 0.0, 16.0),
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: 1.0,
        secondary: false,
        explosive: false,
    };
    // Break the wooden crate: persistent damaged crate shell + real chunk models.
    let res = interact.apply_target_damage(&hit_event(TargetCategory::Prop, 0, 25.0));
    assert!(res.killed);
    assert_eq!(interact.remains.len(), 1);
    assert_eq!(
        interact.remains[0].model,
        "models/props_junk/wood_crate001a_damagedmax.mdl"
    );
    let chunk_models: Vec<&str> = interact
        .debris
        .iter()
        .filter_map(|d| d.model_path())
        .collect();
    assert_eq!(chunk_models.len(), 4, "crate chunk count");
    assert!(
        chunk_models
            .iter()
            .all(|m| m.contains("wood_crate001a_chunk"))
    );
    assert!(interact.debris.iter().all(|d| d.model.is_some()));

    // Break the wooden board barricade: broken-wood chunk pool + remains.
    let res = interact.apply_target_damage(&hit_event(TargetCategory::Prop, 1, 30.0));
    assert!(res.killed);
    assert_eq!(interact.remains.len(), 2);
    assert_eq!(
        interact.remains[1].model,
        "models/props_debris/wood_chunk01a.mdl"
    );
    let board_chunks: Vec<&str> = interact
        .debris
        .iter()
        .filter_map(|d| d.model_path())
        .filter(|m| m.contains("props_debris"))
        .collect();
    assert_eq!(board_chunks.len(), 4);
    assert!(
        board_chunks
            .iter()
            .all(|m| m.contains("wood_chunk01") || m.contains("wood_splinters01"))
    );

    // Remains persist while flying debris expires.
    for _ in 0..180 {
        interact.step(0.1, None, &world, false, &mut vitals);
    }
    assert!(interact.debris.is_empty(), "chunk debris expires");
    assert_eq!(interact.remains.len(), 2, "broken remains persist");
    assert_eq!(interact.summary().broken_remains, 2);
}

#[test]
fn wooden_breakable_brush_shatters_into_wood_gib_models() {
    let mut entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "func_breakable"
            "targetname" "wood_barricade"
            "model" "*1"
            "health" "5"
            "material" "1"
        }
        "#,
    )
    .expect("entities");
    let brush_id = entities.entities()[0].id;
    let ent = entities.entity_mut(brush_id).expect("entity");
    ent.model_bounds = Some((Vec3::new(-10.0, -50.0, 0.0), Vec3::new(10.0, 50.0, 100.0)));
    ent.base_transform = glam::Mat4::IDENTITY;
    ent.transform = glam::Mat4::IDENTITY;
    let required = required_models(&entities);
    assert!(required.contains(&"models/gibs/wood_gib01a.mdl".to_string()));
    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    let event = DamageEvent {
        target: interact_target_id(TargetCategory::BreakableBrush, 0),
        attacker_weapon: WeaponId::Pistol,
        damage_type: DamageType::Bullet,
        damage: 10.0,
        position: Vec3::ZERO,
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: 1.0,
        secondary: false,
        explosive: false,
    };
    let res = interact.apply_target_damage(&event);
    assert!(res.killed);
    assert_eq!(interact.debris.len(), 4);
    assert!(
        interact
            .debris
            .iter()
            .all(|d| d.model_path().is_some_and(|m| m.contains("wood_gib01")))
    );
}

#[test]
fn breakable_brushes_track_models_material_debris_and_persist_after_steps() {
    let mut entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "func_breakable"
            "targetname" "metal_brush"
            "model" "*1"
            "health" "5"
            "material" "2"
        }
        {
            "classname" "func_breakable"
            "targetname" "concrete_brush"
            "model" "*2"
            "health" "5"
            "material" "4"
        }
        {
            "classname" "func_breakable_surf"
            "targetname" "glass_brush"
            "model" "*3"
            "health" "5"
            "material" "0"
        }
        "#,
    )
    .expect("entities");
    let ids: Vec<EntityId> = entities.entities().iter().map(|entity| entity.id).collect();
    for id in ids {
        let entity = entities.entity_mut(id).expect("entity");
        entity.model_bounds = Some((Vec3::new(-10.0, -50.0, 0.0), Vec3::new(10.0, 50.0, 100.0)));
        entity.base_transform = glam::Mat4::IDENTITY;
        entity.transform = glam::Mat4::IDENTITY;
    }
    let required = required_models(&entities);
    assert!(required.contains(&DEBRIS_MODEL.to_string()));
    for path in brush_debris_models(2) {
        assert!(required.contains(&path.to_string()), "missing {path}");
    }
    for path in brush_debris_models(4) {
        assert!(required.contains(&path.to_string()), "missing {path}");
    }
    assert!(brush_debris_models(2).contains(&"models/props_debris/metal_panelchunk01a.mdl"));
    assert!(brush_debris_models(4).contains(&"models/props_debris/concrete_chunk01a.mdl"));

    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.breakables.len(), 3);
    assert_eq!(
        interact
            .breakables
            .iter()
            .map(|brush| brush.model_index)
            .collect::<Vec<_>>(),
        vec![Some(1), Some(2), Some(3)]
    );
    let event_for = |target: TargetId| DamageEvent {
        target,
        attacker_weapon: WeaponId::Crowbar,
        damage_type: DamageType::Club,
        damage: 50.0,
        position: Vec3::ZERO,
        direction: Vec3::X,
        normal: Vec3::NEG_X,
        distance: 1.0,
        secondary: false,
        explosive: false,
    };
    for (index, material) in [2u8, 4, 0].into_iter().enumerate() {
        let res = interact.apply_target_damage(&event_for(interact_target_id(
            TargetCategory::BreakableBrush,
            index,
        )));
        assert!(res.killed, "brush {index} breaks");
        assert!(interact.breakables[index].broken);
        assert_eq!(interact.breakables[index].material, material);
    }
    assert_eq!(interact.broken_brush_model_indices(), vec![1, 2, 3]);
    assert_eq!(interact.broken_brush_models().len(), 3);
    assert_eq!(interact.take_pending_brush_breaks(), vec![1, 2, 3]);
    assert!(
        interact.take_pending_brush_breaks().is_empty(),
        "pending break queue drains once"
    );

    // Material-specific debris: metal and concrete use shipped chunk models,
    // glass falls back to placeholder cubes without a model path.
    let metal_debris: Vec<_> = interact
        .debris
        .iter()
        .filter(|d| {
            d.model_path()
                .is_some_and(|m| m.contains("metal_panelchunk"))
        })
        .collect();
    let concrete_debris: Vec<_> = interact
        .debris
        .iter()
        .filter(|d| d.model_path().is_some_and(|m| m.contains("concrete_chunk")))
        .collect();
    let placeholders: Vec<_> = interact
        .debris
        .iter()
        .filter(|d| d.model_path().is_none())
        .collect();
    assert_eq!(metal_debris.len(), 4);
    assert_eq!(concrete_debris.len(), 4);
    assert_eq!(placeholders.len(), 7);
    assert!(metal_debris.iter().all(|d| d.material == 2));
    assert!(concrete_debris.iter().all(|d| d.material == 4));
    assert!(placeholders.iter().all(|d| d.material == 0));
    assert!(
        metal_debris
            .iter()
            .all(|d| brush_debris_models(2).contains(&d.model_path().unwrap())),
        "metal debris uses the mapped shipped pool"
    );
    assert!(
        concrete_debris
            .iter()
            .all(|d| brush_debris_models(4).contains(&d.model_path().unwrap())),
        "concrete debris uses the mapped shipped pool"
    );
    assert_eq!(interact.debris.len(), 15);

    // Broken state, model set and debris persist across simulation steps;
    // re-damaging a broken brush is a no-op and never re-queues collision
    // removal or duplicates events.
    interact.drain_events();
    let world = CollisionWorld::empty();
    let mut vitals = Vitals::default();
    for _ in 0..5 {
        interact.step(0.1, None, &world, false, &mut vitals);
    }
    assert_eq!(interact.broken_brush_model_indices(), vec![1, 2, 3]);
    assert!(interact.take_pending_brush_breaks().is_empty());
    assert!(interact.breakables.iter().all(|brush| brush.broken));
    assert_eq!(interact.debris.len(), 15);
    let again = interact.apply_target_damage(&event_for(interact_target_id(
        TargetCategory::BreakableBrush,
        0,
    )));
    assert_eq!(again.damage_dealt, 0.0);
    assert!(!again.killed);
    assert!(interact.drain_events().is_empty());
    assert!(interact.take_pending_brush_breaks().is_empty());
    assert_eq!(interact.debris.len(), 15);
}

fn explosive_bounds() -> (Vec3, Vec3) {
    (Vec3::new(-14.0, -14.0, 0.0), Vec3::new(14.0, 14.0, 47.0))
}

fn synthetic_barrel_world() -> InteractWorld {
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "targetname" "explosive_barrel"
            "origin" "0 0 0"
            "model" "models/props_c17/oildrum001_explosive.mdl"
        }
        "#,
    )
    .expect("entities");
    let bounds = lookup_for(&[(
        "models/props_c17/oildrum001_explosive.mdl",
        explosive_bounds(),
    )]);
    InteractWorld::new(&entities, &bounds)
}

fn barrel_damage(index: usize, damage: f32, center: Vec3) -> DamageEvent {
    DamageEvent {
        target: interact_target_id(TargetCategory::Prop, index),
        attacker_weapon: WeaponId::Pistol,
        damage_type: DamageType::Bullet,
        damage,
        position: center + Vec3::new(0.0, -14.0, 0.0),
        direction: Vec3::X,
        normal: Vec3::NEG_Y,
        distance: 20.0,
        secondary: false,
        explosive: false,
    }
}

#[test]
fn explosive_barrel_damage_ignites_burns_then_auto_explodes() {
    let mut interact = synthetic_barrel_world();
    assert_eq!(interact.props.len(), 1);
    assert!(interact.props[0].is_explosive());
    let info = interact.props[0].breakable.expect("explosive breakable");
    assert_eq!(info.health, EXPLOSIVE_DEFAULT_HEALTH);
    assert_eq!(info.max_health, EXPLOSIVE_DEFAULT_HEALTH);
    assert!(!interact.props[0].burning);
    let center = interact.props[0].center;
    interact.external_physics = true;
    let empty = CollisionWorld::empty();
    let mut vitals = Vitals::default();

    // Two small hits accumulate damage but neither ignite nor explode.
    for _ in 0..2 {
        let result = interact.apply_target_damage(&barrel_damage(0, 5.0, center));
        assert!(!result.killed);
        assert!(interact.props[0].alive);
        assert!(!interact.props[0].burning);
        let events = interact.drain_events();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, InteractEvent::Explosion { .. })),
            "small hits must not prematurely explode"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, InteractEvent::ExplosiveIgnited { .. }))
        );
    }
    // Third 5-damage hit crosses the 50% ignite threshold -> burning, no boom.
    let result = interact.apply_target_damage(&barrel_damage(0, 5.0, center));
    assert!(!result.killed);
    assert!(interact.props[0].alive);
    assert!(interact.props[0].burning);
    assert!(interact.props[0].burn_timer > 0.0);
    let events = interact.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        InteractEvent::ExplosiveIgnited {
            burn_time,
            ..
        } if (*burn_time - EXPLOSIVE_BURN_TIME).abs() < 1e-4
    )));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, InteractEvent::Explosion { .. }))
    );
    assert_eq!(interact.burning_explosive_positions(), vec![center]);

    // Burning takes the full burn window; periodic crackle events fire.
    for _ in 0..39 {
        interact.step(0.1, None, &empty, false, &mut vitals);
    }
    assert!(interact.props[0].alive && interact.props[0].burning);
    let events = interact.drain_events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, InteractEvent::ExplosiveBurning { .. })),
        "burning emits periodic burn cues"
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, InteractEvent::Explosion { .. }))
    );

    interact.step(0.2, None, &empty, false, &mut vitals);
    assert!(!interact.props[0].alive);
    assert!(!interact.props[0].burning);
    assert_eq!(interact.props[0].burn_timer, 0.0);
    let events = interact.drain_events();
    assert!(events.iter().any(|event| matches!(
        event,
        InteractEvent::Explosion {
            source,
            radius,
            damage,
            ..
        } if *source == interact.props[0].entity
            && (*radius - EXPLOSIVE_RADIUS).abs() < 1e-4
            && (*damage - EXPLOSIVE_DAMAGE).abs() < 1e-4
    )));
    assert!(interact.burning_explosive_positions().is_empty());
}

#[test]
fn explosive_barrel_extra_hit_while_burning_or_lethal_hit_explodes_directly() {
    let empty = CollisionWorld::empty();
    let mut vitals = Vitals::default();

    // Extra hit while burning -> immediate detonation without waiting.
    let mut interact = synthetic_barrel_world();
    interact.external_physics = true;
    let center = interact.props[0].center;
    interact.apply_target_damage(&barrel_damage(0, 15.0, center));
    assert!(interact.props[0].burning && interact.props[0].alive);
    interact.drain_events();
    let result = interact.apply_target_damage(&barrel_damage(0, 4.0, center));
    assert!(result.killed);
    assert!(!interact.props[0].alive);
    let events = interact.drain_events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, InteractEvent::Explosion { .. })),
        "extra hit while burning detonates directly"
    );

    // Single lethal hit from full health -> direct explosion, never burning.
    let mut direct = synthetic_barrel_world();
    direct.external_physics = true;
    let center = direct.props[0].center;
    let result =
        direct.apply_target_damage(&barrel_damage(0, EXPLOSIVE_DEFAULT_HEALTH + 5.0, center));
    assert!(result.killed);
    assert!(!direct.props[0].alive && !direct.props[0].burning);
    let events = direct.drain_events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, InteractEvent::Explosion { .. }))
    );
    let _ = (empty, &mut vitals);
}

#[test]
fn explosive_blast_damages_breakables_and_chain_detonates_nearby_barrels() {
    let mut entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "prop_physics"
            "targetname" "barrel_b"
            "origin" "150 0 0"
            "model" "models/props_c17/oildrum001_explosive.mdl"
        }
        {
            "classname" "prop_physics"
            "targetname" "crate"
            "origin" "0 130 0"
            "model" "models/props_junk/wood_crate001a.mdl"
            "health" "10"
        }
        {
            "classname" "func_breakable"
            "targetname" "board_brush"
            "model" "*1"
            "health" "10"
        }
        "#,
    )
    .expect("entities");
    let entities_list: Vec<EntityId> = entities.entities().iter().map(|e| e.id).collect();
    for id in entities_list {
        if entities
            .entity(id)
            .is_some_and(|e| e.classname == "func_breakable")
        {
            let ent = entities.entity_mut(id).expect("brush entity");
            ent.model_bounds = Some((Vec3::new(-10.0, -40.0, 0.0), Vec3::new(10.0, 40.0, 30.0)));
            ent.base_transform = glam::Mat4::IDENTITY;
            ent.transform = glam::Mat4::IDENTITY;
        }
    }
    let bounds = lookup_for(&[
        (
            "models/props_c17/oildrum001_explosive.mdl",
            explosive_bounds(),
        ),
        ("models/props_junk/wood_crate001a.mdl", crate_bounds()),
    ]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    // Add a primary barrel at the origin by injecting it through the same
    // spawn path (synthetic entity text with no targetname is easier: push a
    // cloned prop).
    let mut primary = interact.props[0].clone();
    primary.entity = EntityId(9001);
    primary.targetname = "barrel_a".to_string();
    primary.model = "models/props_c17/oildrum001_explosive.mdl".to_string();
    primary.center = Vec3::new(0.0, 0.0, 23.5);
    primary.origin_spawn = Vec3::ZERO;
    primary.alive = true;
    primary.burning = false;
    primary.burn_timer = 0.0;
    primary.breakable = Some(BreakableInfo {
        health: EXPLOSIVE_DEFAULT_HEALTH,
        max_health: EXPLOSIVE_DEFAULT_HEALTH,
        material: 2,
        is_crate: false,
        explosive: true,
    });
    interact.props.push(primary);
    let a_index = interact.props.len() - 1;
    let a_entity = interact.props[a_index].entity;
    let a_center = interact.props[a_index].center;
    assert!(interact.detonate_explosive_prop(a_index));
    interact.drain_events();
    let hit =
        interact.apply_explosion_damage(a_center, EXPLOSIVE_RADIUS, EXPLOSIVE_DAMAGE, a_entity);
    assert!(hit >= 2, "blast hits barrel B, crate and brush: {hit}");
    let events = interact.drain_events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, InteractEvent::Explosion { source, .. } if *source == interact.props[0].entity)),
        "chain detonation emitted Explosion for barrel B"
    );
    assert!(!interact.props[0].alive, "barrel B chain-detonated");
    assert!(!interact.props[1].alive, "wood crate broke from blast");
    assert!(
        interact.breakables[0].broken,
        "breakable brush broke from blast"
    );
    assert!(
        events
            .iter()
            .any(|event| matches!(event, InteractEvent::BreakableBroken { brush: true, .. }))
    );
    let _ = a_index;
}

#[test]
fn explosive_impact_threshold_requires_speed_and_mass() {
    assert!(explosive_impact_detonates(
        EXPLOSIVE_IMPACT_MIN_SPEED,
        EXPLOSIVE_IMPACT_MIN_MOMENTUM / EXPLOSIVE_IMPACT_MIN_SPEED
    ));
    assert!(!explosive_impact_detonates(
        EXPLOSIVE_IMPACT_MIN_SPEED - 1.0,
        100.0
    ));
    assert!(!explosive_impact_detonates(EXPLOSIVE_IMPACT_MIN_SPEED, 1.0));
    let entities = EntitySystem::from_entity_lump_text(
        r#"{ "classname" "prop_physics" "model" "models/props_c17/oildrum001_explosive.mdl" }"#,
    )
    .expect("entities");
    let bounds = lookup_for(&[(
        "models/props_c17/oildrum001_explosive.mdl",
        explosive_bounds(),
    )]);
    assert!(prop_is_explosive(
        entities.entities().first().expect("entity"),
        "models/props_c17/oildrum001_explosive.mdl"
    ));
    let mut keyed = EntitySystem::from_entity_lump_text(
        r#"{ "classname" "prop_physics" "model" "models/props_junk/oildrum001.mdl" "ExplodeDamage" "55" }"#,
    )
    .expect("keyed entities");
    assert!(prop_is_explosive(
        keyed.entities().first().expect("entity"),
        "models/props_junk/oildrum001.mdl"
    ));
    let keyed_world = InteractWorld::new(&keyed, &bounds);
    assert!(keyed_world.props[0].is_explosive());
    assert!(keyed_world.props[0].breakable.is_some());
    let _ = &mut keyed;
    let _ = bounds;
}

#[test]
fn suit_weapon_and_ammo_map_pickups_are_obtainable_in_campaign_state() {
    let entities = EntitySystem::from_entity_lump_text(
        r#"
        {
            "classname" "item_suit"
            "targetname" "hev_suit_pickup"
            "origin" "0 0 0"
        }
        {
            "classname" "weapon_pistol"
            "origin" "200 0 0"
        }
        {
            "classname" "item_ammo_pistol"
            "origin" "400 0 0"
        }
        "#,
    )
    .expect("entities");
    let models = required_models(&entities);
    assert!(models.iter().any(|m| m.ends_with("hevsuit.mdl")));
    assert!(models.iter().any(|m| m.ends_with("w_pistol.mdl")));
    assert!(models.iter().any(|m| m.ends_with("boxmrounds.mdl")));
    let bounds = lookup_for(&[]);
    let mut interact = InteractWorld::new(&entities, &bounds);
    assert_eq!(interact.pickups.len(), 3, "all three item classes spawn");
    assert!(interact.pickups.iter().any(|p| p.kind == PickupKind::Suit));
    assert!(
        interact
            .pickups
            .iter()
            .any(|p| p.kind == PickupKind::Weapon(WeaponId::Pistol))
    );
    assert!(
        interact
            .pickups
            .iter()
            .any(|p| matches!(p.kind, PickupKind::Ammo(engine_combat::AmmoType::Pistol, _)))
    );

    let world = CollisionWorld::empty();
    let mut combat = CombatState::new(WeaponCatalog::builtin());
    assert!(!combat.has_suit());
    assert!(combat.snapshot().weapon.is_none());
    let mut vitals = Vitals::default();
    let dt = 1.0 / 60.0;

    // Suit pickup on touch: grants suit, armor + aux.
    let suit_pos = interact
        .pickups
        .iter()
        .find(|p| p.kind == PickupKind::Suit)
        .map(|p| p.origin)
        .unwrap();
    interact.step(
        dt,
        Some(player_at(suit_pos, Vec3::ZERO)),
        &world,
        false,
        &mut vitals,
    );
    let (suit_id, suit_kind) = interact
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            InteractEvent::PickupRequest {
                pickup_id, kind, ..
            } if kind == PickupKind::Suit => Some((pickup_id, kind)),
            _ => None,
        })
        .expect("suit pickup request");
    let outcome = apply_pickup(suit_kind, &mut combat).expect("suit pickup accepted");
    assert_eq!(outcome.text, "HEV SUIT");
    interact.resolve_pickup(suit_id, true);
    let snap = combat.snapshot();
    assert!(snap.has_suit);
    assert!((snap.armor - SUIT_AMOUNT).abs() < 1e-4);
    assert!((snap.aux_power - 100.0).abs() < 1e-4);

    // Weapon pickup grants/equips the pistol.
    let weapon_pos = interact
        .pickups
        .iter()
        .find(|p| p.kind == PickupKind::Weapon(WeaponId::Pistol))
        .map(|p| p.origin)
        .unwrap();
    interact.step(
        dt,
        Some(player_at(weapon_pos, Vec3::ZERO)),
        &world,
        false,
        &mut vitals,
    );
    let (weapon_id, weapon_kind) = interact
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            InteractEvent::PickupRequest {
                pickup_id, kind, ..
            } if kind == PickupKind::Weapon(WeaponId::Pistol) => Some((pickup_id, kind)),
            _ => None,
        })
        .expect("weapon pickup request");
    apply_pickup(weapon_kind, &mut combat).expect("weapon pickup accepted");
    interact.resolve_pickup(weapon_id, true);
    let snap = combat.snapshot();
    assert_eq!(snap.weapon, Some(WeaponId::Pistol));
    assert!(snap.clip > 0);

    // Ammo pickup adds reserve ammo and is consumed only when accepted.
    let ammo_pos = interact
        .pickups
        .iter()
        .find(|p| matches!(p.kind, PickupKind::Ammo(_, _)))
        .map(|p| p.origin)
        .unwrap();
    interact.step(
        dt,
        Some(player_at(ammo_pos, Vec3::ZERO)),
        &world,
        false,
        &mut vitals,
    );
    let (ammo_id, ammo_kind) = interact
        .drain_events()
        .into_iter()
        .find_map(|e| match e {
            InteractEvent::PickupRequest {
                pickup_id, kind, ..
            } if matches!(kind, PickupKind::Ammo(_, _)) => Some((pickup_id, kind)),
            _ => None,
        })
        .expect("ammo pickup request");
    let before = combat.snapshot().reserve;
    apply_pickup(ammo_kind, &mut combat).expect("ammo pickup accepted");
    interact.resolve_pickup(ammo_id, true);
    assert!(combat.snapshot().reserve > before);
    assert_eq!(interact.summary().pickups_collected, 3);
    assert_eq!(interact.summary().pickups_alive, 0);
}
