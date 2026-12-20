use engine_core::collision::Hull;
use engine_entities::EntitySystem;
use engine_vehicle::{
    NoWater, Vehicle, VehicleEvent, VehicleInput, VehicleKind, VehicleSystem, WaterField,
    WaterQuery,
};
use engine_world::CollisionWorld;
use engine_world::collision::CollisionSource;
use glam::{Mat3, Vec3};

const DT: f32 = 1.0 / 120.0;

fn flat_world() -> CollisionWorld {
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(8000.0, 8000.0, 50.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(0),
    ));
    world.finalize();
    world
}

fn one_vehicle_system(kind: VehicleKind, position: Vec3, yaw: f32) -> VehicleSystem {
    VehicleSystem {
        vehicles: vec![Vehicle::new(kind, position, yaw)],
        water: WaterField::new(),
    }
}

fn step_for(
    system: &mut VehicleSystem,
    world: &CollisionWorld,
    input: VehicleInput,
    steps: usize,
) -> Vec<VehicleEvent> {
    let mut events = Vec::new();
    for _ in 0..steps {
        events.extend(system.step_all(&[input], DT, world));
    }
    events
}

#[test]
fn jeep_flat_accelerate_cruise_brake_and_handbrake() {
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    // Settle on the floor first.
    step_for(&mut system, &world, VehicleInput::default(), 10);
    assert!(system.vehicles[0].on_ground);

    let start_x = system.vehicles[0].position.x;
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
        240,
    );
    let cruise = system.vehicles[0].forward_speed();
    assert!(
        (cruise - 900.0).abs() <= 8.0,
        "jeep cruises at ~900 u/s, got {cruise}"
    );
    assert!(system.vehicles[0].position.x - start_x > 900.0);
    assert!(system.vehicles[0].position.z.abs() < 0.2);
    assert!(system.vehicles[0].on_ground);

    // Foot brake: 900 -> 0 in ~0.9s, stays put, no reverse creep.
    let brake_start_x = system.vehicles[0].position.x;
    step_for(
        &mut system,
        &world,
        VehicleInput {
            brake: true,
            ..Default::default()
        },
        150,
    );
    let speed = system.vehicles[0].speed_2d();
    assert!(speed < 1.0, "brake stops the jeep, speed {speed}");
    let brake_dist = system.vehicles[0].position.x - brake_start_x;
    assert!(
        (150.0..=600.0).contains(&brake_dist),
        "brake distance {brake_dist}"
    );

    // Handbrake from cruise stops faster than foot brake.
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
        240,
    );
    let start = system.vehicles[0].position.x;
    step_for(
        &mut system,
        &world,
        VehicleInput {
            handbrake: true,
            ..Default::default()
        },
        120,
    );
    assert!(system.vehicles[0].speed_2d() < 1.0);
    let handbrake_dist = system.vehicles[0].position.x - start;
    assert!(
        handbrake_dist < brake_dist,
        "handbrake {handbrake_dist} should out-stop foot brake {brake_dist}"
    );
}

#[test]
fn jeep_throttle_reverse_stops_then_backs_up() {
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 10);
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: -1.0,
            ..Default::default()
        },
        240,
    );
    let v = &system.vehicles[0];
    assert!(
        (v.forward_speed() + 300.0).abs() <= 8.0,
        "reverse speed {}",
        v.forward_speed()
    );
    assert!(v.position.x < -100.0);
}

#[test]
fn jeep_steering_turns_left_and_right_with_speed() {
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 10);
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 0.6,
            ..Default::default()
        },
        120,
    );
    let yaw0 = system.vehicles[0].yaw_deg;
    let y0 = system.vehicles[0].position.y;
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 0.6,
            steer: 1.0,
            ..Default::default()
        },
        120,
    );
    let yaw1 = system.vehicles[0].yaw_deg;
    assert!(
        yaw1 > yaw0 + 20.0,
        "left steer increases yaw {yaw0} -> {yaw1}"
    );
    assert!(
        system.vehicles[0].position.y > y0 + 10.0,
        "left turn curves toward +Y"
    );
    let yaw_before = yaw1;
    step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 0.6,
            steer: -1.0,
            ..Default::default()
        },
        120,
    );
    assert!(
        system.vehicles[0].yaw_deg < yaw_before - 20.0,
        "right steer decreases yaw"
    );
}

#[test]
fn jeep_boost_exceeds_cruise_and_recharges() {
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 10);
    let events = step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 1.0,
            boost: true,
            ..Default::default()
        },
        180,
    );
    let boosted = system.vehicles[0].forward_speed();
    assert!(boosted > 1000.0, "boost speed {boosted} exceeds 900 cruise");
    assert!(system.vehicles[0].boosting);
    assert!(system.vehicles[0].boost < 0.6);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, VehicleEvent::BoostStarted { vehicle: 0 }))
    );
    // Release boost: meter recharges and boost stops.
    let events = step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
        120,
    );
    assert!(!system.vehicles[0].boosting);
    assert!(system.vehicles[0].boost > 0.4);
    assert!(
        events
            .iter()
            .any(|e| matches!(e, VehicleEvent::BoostStopped { vehicle: 0 }))
    );
    // Boost meter eventually empties under sustained boost.
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 10);
    let mut stopped = false;
    for _ in 0..600 {
        for event in system.step_all(
            &[VehicleInput {
                throttle: 1.0,
                boost: true,
                ..Default::default()
            }],
            DT,
            &world,
        ) {
            if matches!(event, VehicleEvent::BoostStopped { .. }) {
                stopped = true;
            }
        }
    }
    assert!(stopped, "sustained boost drains to empty");
    assert!(system.vehicles[0].boost < 0.2);
}

#[test]
fn slope_terrain_following_and_normal_alignment() {
    // Ramp rising along +X: top plane normal (-sin15, 0, cos15).
    let angle = -15.0_f32.to_radians();
    let rotation = Mat3::from_rotation_y(angle);
    let center = Vec3::new(0.0, 0.0, -50.0);
    let half = Vec3::new(4000.0, 4000.0, 50.0);
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(center, half, rotation, CollisionSource::Prop(0)));
    world.finalize();
    let normal = (rotation * Vec3::Z).normalize();
    assert!(normal.z > 0.9 && normal.x < -0.1, "ramp normal {normal:?}");
    let surface_z = |x: f32, y: f32| -> f32 {
        let dist = normal.dot(center) + half.z;
        (dist - normal.x * x - normal.y * y) / normal.z
    };
    // Spawn clear of the ramp (the AABB hull's front edge is the high side).
    let start = Vec3::new(-400.0, 0.0, surface_z(-400.0, 0.0) + 30.0);
    let mut system = one_vehicle_system(VehicleKind::Jeep, start, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 180);
    let settled = system.vehicles[0].position;
    assert!(system.vehicles[0].on_ground, "jeep rests on slope");
    assert!(
        (settled.z - surface_z(settled.x, settled.y)).abs() < 30.0,
        "slope contact height sane: {:?} vs {}",
        settled,
        surface_z(settled.x, settled.y)
    );
    let events = step_for(
        &mut system,
        &world,
        VehicleInput {
            throttle: 1.0,
            ..Default::default()
        },
        360,
    );
    let v = &system.vehicles[0];
    assert!(
        events
            .iter()
            .all(|e| !matches!(e, VehicleEvent::Destroyed { .. }))
    );
    assert!(
        v.position.x > 100.0,
        "drove up the ramp: x={}",
        v.position.x
    );
    assert!(
        v.position.z > settled.z + 30.0,
        "height follows the slope: {} -> {}",
        settled.z,
        v.position.z
    );
    assert!(v.on_ground, "stays glued to the slope");
    assert!(
        v.ground_normal.dot(normal) > 0.97,
        "ground normal aligned: {:?} vs {:?}",
        v.ground_normal,
        normal
    );
    assert!(v.velocity.z > 10.0, "climbing has upward velocity");
}

#[test]
fn obstacle_collision_stops_jeep_and_emits_impact() {
    let mut world = flat_world();
    // Wall with its -X face at x = 450.
    assert!(world.add_collision_obb(
        Vec3::new(500.0, 0.0, 100.0),
        Vec3::new(50.0, 2000.0, 100.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(1),
    ));
    world.finalize();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 10);
    let mut events = Vec::new();
    for _ in 0..360 {
        events.extend(system.step_all(
            &[VehicleInput {
                throttle: 1.0,
                ..Default::default()
            }],
            DT,
            &world,
        ));
    }
    let v = &system.vehicles[0];
    // Hull half-length is 52, so the origin stops at or before 398.
    assert!(
        v.position.x <= 450.0 - 52.0 + 0.5,
        "must not penetrate wall: x={}",
        v.position.x
    );
    assert!(
        v.position.x > 300.0,
        "should reach the wall face: x={}",
        v.position.x
    );
    assert!(v.speed_2d() < 20.0, "wall stops the jeep: {}", v.speed_2d());
    assert!(
        events.iter().any(|e| matches!(
            e,
            VehicleEvent::Impact { speed, .. } if *speed > 300.0
        )),
        "wall impact event expected: {events:?}"
    );
    assert!(v.health < v.max_health, "hard impact damages the jeep");
}

#[test]
fn airboat_floats_buoyancy_drag_and_thrust() {
    let world = flat_world();
    let mut water = WaterField::new();
    // Water surface at z=30 covering [-1000, 1000]^2.
    let positions = [
        [-1000.0, -1000.0, 30.0],
        [1000.0, -1000.0, 30.0],
        [1000.0, 1000.0, 30.0],
        [-1000.0, 1000.0, 30.0],
    ];
    let indices = [0, 1, 2, 0, 2, 3];
    assert_eq!(water.add_water_mesh(&positions, &indices), 2);

    // Empty airboat dropped on the canal floor rises to float at draft 14.
    let mut floating = VehicleSystem {
        vehicles: vec![Vehicle::new(VehicleKind::Airboat, Vec3::ZERO, 0.0)],
        water: water.clone(),
    };
    let events = step_for(&mut floating, &world, VehicleInput::default(), 600);
    let boat = &floating.vehicles[0];
    assert!(boat.in_water, "airboat floats on water");
    assert!(!boat.on_ground, "floating hull is off the floor");
    assert!(
        (boat.position.z - 16.0).abs() < 3.0,
        "equilibrium hull bottom near surface-draft (16), got {}",
        boat.position.z
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, VehicleEvent::EnteredWater { vehicle: 0 })),
        "water entry event"
    );
    assert!(boat.ground_normal.dot(Vec3::Z) > 0.99);

    // Water thrust is faster than land thrust for the same airboat.
    let mut system = VehicleSystem {
        vehicles: vec![
            Vehicle::new(VehicleKind::Airboat, Vec3::ZERO, 0.0),
            Vehicle::new(VehicleKind::Airboat, Vec3::new(0.0, 3000.0, 0.0), 0.0),
        ],
        water,
    };
    let input = |water_throttle: f32| VehicleInput {
        throttle: water_throttle,
        ..Default::default()
    };
    // Warm up: boat 0 floats, boat 1 sits on land.
    for _ in 0..600 {
        system.step_all(&[input(0.0), input(0.0)], DT, &world);
    }
    assert!(system.vehicles[0].in_water);
    assert!(!system.vehicles[1].in_water);
    for _ in 0..240 {
        system.step_all(&[input(1.0), input(1.0)], DT, &world);
    }
    let water_speed = system.vehicles[0].forward_speed();
    let land_speed = system.vehicles[1].forward_speed();
    assert!(
        water_speed > 700.0,
        "airboat water cruise near 760, got {water_speed}"
    );
    assert!(
        (land_speed - 520.0).abs() < 12.0,
        "airboat land cruise near 520, got {land_speed}"
    );
    assert!(water_speed > land_speed + 150.0);
    // Coasting on water: idle drag slows the boat down.
    step_for(&mut system, &world, VehicleInput::default(), 240);
    // Only vehicle 0 gets stepped here (one input => index 0 uses it, index 1 defaults too).
    assert!(system.vehicles[0].forward_speed() < water_speed - 100.0);
    // Leaving water onto land clears the water flag and emits LeftWater.
    let mut leaving = VehicleSystem {
        vehicles: vec![Vehicle::new(
            VehicleKind::Airboat,
            Vec3::new(900.0, 0.0, 16.0),
            0.0,
        )],
        water: {
            let mut w = WaterField::new();
            let positions = [
                [-1000.0, -1000.0, 30.0],
                [950.0, -1000.0, 30.0],
                [950.0, 1000.0, 30.0],
                [-1000.0, 1000.0, 30.0],
            ];
            w.add_water_mesh(&positions, &[0, 1, 2, 0, 2, 3]);
            w
        },
    };
    let mut left = false;
    let mut entered = false;
    for _ in 0..1200 {
        for event in leaving.step_all(&[input(1.0)], DT, &world) {
            match event {
                VehicleEvent::LeftWater { .. } => left = true,
                VehicleEvent::EnteredWater { .. } => entered = true,
                _ => {}
            }
        }
        if leaving.vehicles[0].position.x > 1100.0 {
            break;
        }
    }
    assert!(entered || leaving.vehicles[0].position.x > 950.0);
    assert!(
        left,
        "driving from water onto land emits LeftWater (x={}, in_water={})",
        leaving.vehicles[0].position.x, leaving.vehicles[0].in_water
    );
    assert!(!leaving.vehicles[0].in_water);
}

#[test]
fn ceiling_collision_does_not_tunnel_or_count_as_ground() {
    // Empty world with a ceiling slab whose underside is at z = 100.
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(0.0, 0.0, 125.0),
        Vec3::new(500.0, 500.0, 25.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(0),
    ));
    world.finalize();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::new(0.0, 0.0, 5.0), 0.0);
    system.vehicles[0].velocity = Vec3::new(0.0, 0.0, 400.0);
    for _ in 0..30 {
        system.step_all(&[VehicleInput::default()], DT, &world);
    }
    let v = &system.vehicles[0];
    assert!(
        v.position.z + v.config.hull.maxs.z <= 100.5,
        "hull must not pass through the ceiling: z={}",
        v.position.z
    );
    assert!(
        v.velocity.z <= 120.0,
        "ceiling hit must cancel upward velocity, got {}",
        v.velocity.z
    );
    assert!(!v.on_ground, "ceiling contact is not ground");
}

#[test]
fn water_query_none_is_all_land_and_no_water_impl() {
    let no_water = NoWater;
    assert!(no_water.water_height(Vec3::ZERO).is_none());
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Airboat, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 60);
    assert!(!system.vehicles[0].in_water);
    assert!(system.vehicles[0].on_ground);
    assert!(system.vehicles[0].position.z.abs() < 0.1);
}

#[test]
fn deterministic_replay_identical_bits() {
    let world = flat_world();
    let script = || {
        let mut system = VehicleSystem {
            vehicles: vec![
                Vehicle::new(VehicleKind::Jeep, Vec3::new(-100.0, 20.0, 0.5), 15.0),
                Vehicle::new(VehicleKind::Airboat, Vec3::new(100.0, -50.0, 0.5), -30.0),
            ],
            water: WaterField::new(),
        };
        let mut event_count = 0usize;
        for i in 0..400 {
            let jeep = VehicleInput {
                throttle: if i % 130 < 90 { 0.9 } else { -0.6 },
                steer: if i % 71 < 35 { 0.8 } else { -0.5 },
                brake: (140..150).contains(&i),
                boost: (40..100).contains(&i),
                ..Default::default()
            };
            let boat = VehicleInput {
                throttle: if i % 97 < 60 { 1.0 } else { 0.2 },
                steer: if i % 53 < 26 { -1.0 } else { 0.7 },
                ..Default::default()
            };
            event_count += system.step_all(&[jeep, boat], DT, &world).len();
        }
        (system, event_count)
    };
    let (a, a_events) = script();
    let (b, b_events) = script();
    assert_eq!(a_events, b_events);
    for (va, vb) in a.vehicles.iter().zip(b.vehicles.iter()) {
        for (x, y) in [
            (va.position.x, vb.position.x),
            (va.position.y, vb.position.y),
            (va.position.z, vb.position.z),
            (va.velocity.x, vb.velocity.x),
            (va.velocity.y, vb.velocity.y),
            (va.velocity.z, vb.velocity.z),
            (va.yaw_deg, vb.yaw_deg),
            (va.boost, vb.boost),
            (va.health, vb.health),
            (va.last_impact_speed, vb.last_impact_speed),
        ] {
            assert_eq!(x.to_bits(), y.to_bits(), "replay must be bit-identical");
        }
        assert_eq!(va.on_ground, vb.on_ground);
        assert_eq!(va.in_water, vb.in_water);
    }
}

#[test]
fn zero_dt_nan_inputs_and_negative_damage_are_safe() {
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    let before = system.vehicles[0].position;
    system.step_all(
        &[VehicleInput {
            throttle: f32::NAN,
            steer: f32::INFINITY,
            ..Default::default()
        }],
        0.0,
        &world,
    );
    assert_eq!(system.vehicles[0].position, before);
    let _ = system.step_all(
        &[VehicleInput {
            throttle: f32::NAN,
            steer: f32::INFINITY,
            brake: false,
            handbrake: false,
            boost: false,
        }],
        DT,
        &world,
    );
    assert!(system.vehicles[0].position.is_finite());
    assert!(system.vehicles[0].velocity.is_finite());
    assert_eq!(system.vehicles[0].apply_damage(f32::NAN), 0.0);
    assert_eq!(system.vehicles[0].apply_damage(-5.0), 0.0);
}

#[test]
fn hull_constants_and_health_parse_sanity() {
    // Public hull/pose helpers used by the app bridge.
    let v = Vehicle::new(VehicleKind::Jeep, Vec3::new(10.0, 20.0, 0.0), 90.0);
    let hull: Hull = v.hull();
    assert!(hull.mins.z == 0.0 && hull.maxs.z > 50.0);
    let eye = v.driver_eye();
    assert!(eye.z > 50.0);
    let candidates = v.exit_candidates();
    assert!((candidates[0] - candidates[1]).length() > 60.0);
    let world = flat_world();
    let mut system = one_vehicle_system(VehicleKind::Jeep, Vec3::ZERO, 0.0);
    step_for(&mut system, &world, VehicleInput::default(), 5);
    assert!(system.summary_line().contains("jeep=1"));
    assert_eq!(system.dump_lines().len(), 2);
    // Entity-default parse with a locked jeep.
    let entities = EntitySystem::from_entity_lump_text(
        r#"{ "classname" "prop_vehicle_jeep" "VehicleLocked" "1" }"#,
    )
    .unwrap();
    let locked = VehicleSystem::from_entities(&entities);
    assert!(locked.vehicles[0].locked);
}
