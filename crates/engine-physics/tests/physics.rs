//! Deterministic headless physics tests (fixed 1/120 s timestep).

use engine_core::collision::Hull;
use engine_physics::gravity_gun::{GravityGun, GravityGunDenied, GravityGunEvent, GravityGunState};
use engine_physics::ragdoll::{Ragdoll, RagdollSpec};
use engine_physics::{BodyDesc, PhysicsEvent, PhysicsWorld, ShapeDesc};
use engine_world::collision::CollisionSource;
use glam::{Quat, Vec3};

const DT: f32 = 1.0 / 120.0;

fn world_with_floor() -> PhysicsWorld {
    let mut world = PhysicsWorld::new();
    // Floor top at z = 0: center z = -50, half thickness 50.
    world.add_static_box(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(2000.0, 2000.0, 50.0),
        Quat::IDENTITY,
        0.8,
        0.05,
    );
    world
}

fn step_n(world: &mut PhysicsWorld, n: usize) {
    for _ in 0..n {
        world.step(DT);
    }
}

fn crate_body(
    world: &mut PhysicsWorld,
    center: Vec3,
    half: f32,
    mass: f32,
) -> engine_physics::BodyHandle {
    let desc = BodyDesc::dynamic(
        ShapeDesc::Box {
            half_extents: Vec3::splat(half),
        },
        center,
    )
    .with_mass(mass)
    .with_friction(0.7)
    .with_restitution(0.1);
    world.add_body(&desc).expect("crate body")
}

#[test]
fn drop_rest_and_sleep() {
    let mut world = world_with_floor();
    let body = crate_body(&mut world, Vec3::new(0.0, 0.0, 40.0), 16.0, 25.0);
    step_n(&mut world, 360); // 3 seconds
    let state = world.body_state(body).unwrap();
    assert!(
        (state.position.z - 16.0).abs() < 0.5,
        "crate should rest on floor at z=16, got {}",
        state.position.z
    );
    assert!(state.sleeping, "resting crate should fall asleep");
    assert!(state.linvel.length() < 1.0);
}

#[test]
fn stack_of_three_crates_stays_stacked() {
    let mut world = world_with_floor();
    let a = crate_body(&mut world, Vec3::new(0.0, 0.0, 16.0), 16.0, 20.0);
    let b = crate_body(&mut world, Vec3::new(0.0, 0.0, 48.0), 16.0, 20.0);
    let c = crate_body(&mut world, Vec3::new(0.0, 0.0, 80.0), 16.0, 20.0);
    step_n(&mut world, 480);
    let sa = world.body_state(a).unwrap();
    let sb = world.body_state(b).unwrap();
    let sc = world.body_state(c).unwrap();
    assert!(
        (sa.position.z - 16.0).abs() < 2.0,
        "bottom z={}",
        sa.position.z
    );
    assert!(
        (sb.position.z - 48.0).abs() < 3.0,
        "middle z={}",
        sb.position.z
    );
    assert!(
        (sc.position.z - 80.0).abs() < 4.0,
        "top z={}",
        sc.position.z
    );
    let horizontal_drift = (sb.position - Vec3::new(0.0, 0.0, sb.position.z)).length();
    assert!(
        horizontal_drift < 8.0,
        "stack drifted sideways {horizontal_drift}"
    );
}

#[test]
fn restitution_bounce_and_friction_stop() {
    let mut world = world_with_floor();
    // Bouncy ball.
    let ball = BodyDesc::dynamic(ShapeDesc::Ball { radius: 8.0 }, Vec3::new(0.0, 0.0, 80.0))
        .with_mass(2.0)
        .with_restitution(0.85)
        .with_friction(0.2);
    let ball = world.add_body(&ball).unwrap();
    let mut max_after_bounce = 0.0f32;
    let mut hit_floor = false;
    let mut prev_z = 80.0;
    for _ in 0..600 {
        world.step(DT);
        let z = world.body_state(ball).unwrap().position.z;
        if z <= 8.5 {
            hit_floor = true;
        }
        if hit_floor && z > prev_z {
            max_after_bounce = max_after_bounce.max(z);
        }
        prev_z = z;
    }
    assert!(hit_floor, "ball should reach the floor");
    assert!(
        max_after_bounce > 20.0 && max_after_bounce < 78.0,
        "ball should bounce to a lower height, got {max_after_bounce}"
    );

    // Friction stops a sliding box.
    let slider = crate_body(&mut world, Vec3::new(100.0, 0.0, 16.0), 16.0, 20.0);
    world.set_linvel(slider, Vec3::new(120.0, 0.0, 0.0));
    step_n(&mut world, 600);
    let state = world.body_state(slider).unwrap();
    let speed = Vec3::new(state.linvel.x, state.linvel.y, 0.0).length();
    assert!(
        speed < 40.0,
        "friction should slow the sliding box, speed={speed}"
    );
    assert!(
        state.position.x < 100.0 + 30.0,
        "slider travelled too far: {}",
        state.position.x
    );
}

#[test]
fn prop_prop_collision_transfers_momentum() {
    let mut world = world_with_floor();
    let a = crate_body(&mut world, Vec3::new(-40.0, 0.0, 16.0), 16.0, 10.0);
    let b = crate_body(&mut world, Vec3::new(40.0, 0.0, 16.0), 16.0, 10.0);
    world.set_linvel(a, Vec3::new(300.0, 0.0, 0.0));
    step_n(&mut world, 30);
    let sa = world.body_state(a).unwrap();
    let sb = world.body_state(b).unwrap();
    assert!(
        sb.linvel.x > 50.0,
        "struck crate should be pushed, vx={}",
        sb.linvel.x
    );
    assert!(
        sb.position.x > 42.0,
        "struck crate should move, x={}",
        sb.position.x
    );
    assert!(
        sa.linvel.x < 300.0,
        "striker should slow down, vx={}",
        sa.linvel.x
    );
}

#[test]
fn collision_events_and_contact_forces_fire() {
    let mut world = world_with_floor();
    let mut desc = BodyDesc::dynamic(
        ShapeDesc::Box {
            half_extents: Vec3::splat(16.0),
        },
        Vec3::new(0.0, 0.0, 60.0),
    );
    desc.mass = Some(10.0);
    desc.contact_force_threshold = 5_000.0;
    let body = world.add_body(&desc).unwrap();
    let mut saw_started = false;
    let mut saw_force = false;
    for _ in 0..240 {
        world.step(DT);
        for event in world.take_events() {
            match event {
                PhysicsEvent::CollisionStarted { a, b } if a == Some(body) || b == Some(body) => {
                    saw_started = true;
                }
                PhysicsEvent::ContactForce { a, b, magnitude }
                    if (a == Some(body) || b == Some(body)) && magnitude > 5_000.0 =>
                {
                    saw_force = true;
                }
                _ => {}
            }
        }
    }
    assert!(saw_started, "floor impact should emit CollisionStarted");
    assert!(saw_force, "floor impact should emit ContactForce");
}

#[test]
fn constraints_fixed_rope_spring_hinge_spherical() {
    let mut world = world_with_floor();
    // Fixed: two boxes welded together stay rigid.
    let a = world
        .add_dynamic_box(
            Vec3::new(0.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let b = world
        .add_dynamic_box(
            Vec3::new(24.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let fixed = world
        .add_joint(&engine_physics::JointDesc::Fixed {
            a,
            b,
            anchor: Vec3::new(12.0, 0.0, 100.0),
        })
        .unwrap();
    // Rope: max distance 40.
    let c = world
        .add_dynamic_box(
            Vec3::new(200.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let d = world
        .add_dynamic_box(
            Vec3::new(200.0, 0.0, 60.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let rope = world
        .add_joint(&engine_physics::JointDesc::Rope {
            a: c,
            b: d,
            anchor_a: Vec3::new(200.0, 0.0, 100.0),
            anchor_b: Vec3::new(200.0, 0.0, 60.0),
            max_length: 40.0,
        })
        .unwrap();
    // Spring: rest 30, hang a box below an anchor box; falls and stretches.
    let e = world
        .add_dynamic_box(
            Vec3::new(400.0, 0.0, 140.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let f = world
        .add_dynamic_box(
            Vec3::new(400.0, 0.0, 110.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let spring = world
        .add_joint(&engine_physics::JointDesc::Spring {
            a: e,
            b: f,
            anchor_a: Vec3::new(400.0, 0.0, 140.0),
            anchor_b: Vec3::new(400.0, 0.0, 110.0),
            rest_length: 30.0,
            stiffness: 200.0,
            damping: 8.0,
        })
        .unwrap();
    // Hinge with limits: bar swings only within +-0.4 rad.
    let g = world
        .add_dynamic_box(
            Vec3::new(600.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let h = world
        .add_dynamic_box(
            Vec3::new(616.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let hinge = world
        .add_joint(&engine_physics::JointDesc::Revolute {
            a: g,
            b: h,
            anchor: Vec3::new(600.0, 0.0, 100.0),
            axis: Vec3::Y,
            limits: Some((-0.4, 0.4)),
        })
        .unwrap();
    // Spherical: two bodies stay attached at a shared anchor.
    let i = world
        .add_dynamic_box(
            Vec3::new(800.0, 0.0, 100.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let j = world
        .add_dynamic_box(
            Vec3::new(800.0, 0.0, 76.0),
            Vec3::splat(8.0),
            Quat::IDENTITY,
            5.0,
        )
        .unwrap();
    let ball = world
        .add_joint(&engine_physics::JointDesc::Spherical {
            a: i,
            b: j,
            anchor: Vec3::new(800.0, 0.0, 88.0),
        })
        .unwrap();
    assert_eq!(world.joint_count(), 5);

    step_n(&mut world, 240);
    let pa = world.body_state(a).unwrap().position;
    let pb = world.body_state(b).unwrap().position;
    assert!(
        ((pb - pa).length() - 24.0).abs() < 1.5,
        "fixed joint separation drifted: {}",
        (pb - pa).length()
    );
    let pc = world.body_state(c).unwrap().position;
    let pd = world.body_state(d).unwrap().position;
    assert!(
        (pc - pd).length() <= 41.5,
        "rope max length exceeded: {}",
        (pc - pd).length()
    );
    let pf = world.body_state(f).unwrap().position;
    assert!(
        (Vec3::new(400.0, 0.0, 140.0) - pf).length() > 31.0,
        "spring should stretch under gravity, dist={}",
        (Vec3::new(400.0, 0.0, 140.0) - pf).length()
    );
    let _ = (fixed, rope, spring, hinge, ball);

    // Removing the fixed joint lets the bodies move independently; removing
    // a body cleans up its joints.
    assert!(world.remove_joint(fixed));
    world.remove_body(c);
    assert!(world.remove_body(d));
    world.apply_impulse(a, Vec3::new(0.0, 400.0, 600.0), None);
    world.apply_impulse(b, Vec3::new(0.0, -400.0, 600.0), None);
    step_n(&mut world, 80);
    let pa2 = world.body_state(a).unwrap().position;
    let pb2 = world.body_state(b).unwrap().position;
    assert!(
        (pb2.y - pa2.y).abs() > 20.0,
        "after weld removal boxes should separate (a={pa2}, b={pb2})"
    );
}

#[test]
fn ragdoll_builds_falls_and_reacts_to_impulse() {
    let mut world = world_with_floor();
    let spec = RagdollSpec {
        origin: Vec3::new(0.0, 0.0, 40.0),
        yaw: 30.0,
        height: 72.0,
        width: 26.0,
        mass: 70.0,
        impulse: Vec3::new(180.0, 0.0, 40.0),
        ..Default::default()
    };
    let ragdoll = Ragdoll::build(&mut world, spec).expect("ragdoll");
    assert!(
        ragdoll.parts.len() >= 10,
        "humanoid ragdoll parts={}",
        ragdoll.parts.len()
    );
    assert!(ragdoll.is_alive(&world));
    let start_center = ragdoll.center(&world).unwrap();
    step_n(&mut world, 240);
    let end_center = ragdoll.center(&world).unwrap();
    assert!(
        end_center.x > start_center.x + 10.0,
        "impulse should push ragdoll: {start_center} -> {end_center}"
    );
    let (mins, maxs) = ragdoll.bounds(&world).unwrap();
    assert!(
        mins.z > -6.0,
        "ragdoll fell through the floor: mins.z={}",
        mins.z
    );
    assert!(maxs.z < 200.0, "ragdoll exploded upward: maxs.z={}", maxs.z);
    // Parts stay linked: chest and head should remain within a torso-length.
    let head = world.body_state(ragdoll.head).unwrap().position;
    let chest = world.body_state(ragdoll.chest).unwrap().position;
    assert!(
        (head - chest).length() < 45.0,
        "ragdoll joints separated: {}",
        (head - chest).length()
    );
    // Torso variant without legs.
    let torso = Ragdoll::build(
        &mut world,
        RagdollSpec {
            origin: Vec3::new(300.0, 0.0, 30.0),
            height: 36.0,
            mass: 25.0,
            include_legs: false,
            ..Default::default()
        },
    )
    .expect("torso ragdoll");
    assert!(torso.part("pelvis").is_some());
    assert!(torso.part("upper_leg_l").is_none());
    ragdoll.remove(&mut world);
    torso.remove(&mut world);
    assert!(!ragdoll.is_alive(&world));
    assert_eq!(world.joint_count(), 0);
}

#[test]
fn explosion_launches_nearby_props() {
    let mut world = world_with_floor();
    let near = crate_body(&mut world, Vec3::new(60.0, 0.0, 16.0), 12.0, 15.0);
    let far = crate_body(&mut world, Vec3::new(900.0, 0.0, 16.0), 12.0, 15.0);
    step_n(&mut world, 30);
    let influenced = world.apply_explosion(Vec3::new(0.0, 0.0, 20.0), 220.0, 1600.0);
    assert_eq!(
        influenced, 1,
        "only the near crate should be inside the blast"
    );
    step_n(&mut world, 8);
    let sn = world.body_state(near).unwrap();
    let sf = world.body_state(far).unwrap();
    assert!(
        sn.linvel.x > 100.0,
        "near crate should be launched +X, vx={}",
        sn.linvel.x
    );
    assert!(
        sn.linvel.z > 15.0,
        "near crate should gain upward velocity, vz={}",
        sn.linvel.z
    );
    assert!(
        sf.linvel.length() < 5.0,
        "far crate should be untouched, v={:?}",
        sf.linvel
    );
}

#[test]
fn no_tunneling_at_high_speed_with_ccd() {
    let mut world = PhysicsWorld::new();
    // Thin wall at x = 0, thickness 4.
    world.add_static_box(
        Vec3::new(0.0, 0.0, 50.0),
        Vec3::new(2.0, 200.0, 200.0),
        Quat::IDENTITY,
        0.5,
        0.1,
    );
    let projectile = BodyDesc::dynamic(
        ShapeDesc::Box {
            half_extents: Vec3::splat(4.0),
        },
        Vec3::new(-100.0, 0.0, 50.0),
    )
    .with_mass(1.0)
    .with_ccd(true)
    .with_gravity_scale(0.0)
    .with_velocity(Vec3::new(3000.0, 0.0, 0.0), Vec3::ZERO);
    let body = world.add_body(&projectile).unwrap();
    step_n(&mut world, 30);
    let x = world.body_state(body).unwrap().position.x;
    assert!(x < 0.0, "projectile tunneled through the thin wall: x={x}");
}

#[test]
fn physics_is_deterministic() {
    fn run() -> Vec<(Vec3, Quat)> {
        let mut world = world_with_floor();
        let a = crate_body(&mut world, Vec3::new(-30.0, 0.0, 30.2), 14.0, 12.0);
        let b = crate_body(&mut world, Vec3::new(30.1, 4.0, 30.0), 14.0, 12.0);
        world.set_linvel(a, Vec3::new(90.0, 15.0, 0.0));
        world.apply_impulse(
            b,
            Vec3::new(-20.0, 30.0, 60.0),
            Some(Vec3::new(30.0, 4.0, 40.0)),
        );
        step_n(&mut world, 300);
        let sa = world.body_state(a).unwrap();
        let sb = world.body_state(b).unwrap();
        vec![(sa.position, sa.rotation), (sb.position, sb.rotation)]
    }
    let first = run();
    let second = run();
    assert_eq!(
        first, second,
        "same inputs must yield identical body states"
    );
}

fn player_hull() -> Hull {
    Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    }
}

#[test]
fn player_pushes_crate_and_stands_on_crate() {
    let mut world = world_with_floor();
    let hull = player_hull();
    let player = world.create_player_body(hull).unwrap();
    let crate_body_handle = crate_body(&mut world, Vec3::new(120.0, 0.0, 16.0), 16.0, 20.0);
    // Player walks toward the crate.
    let mut feet = Vec3::new(40.0, 0.0, 0.0);
    let velocity = Vec3::new(220.0, 0.0, 0.0);
    let mut total_push = Vec3::ZERO;
    for _ in 0..120 {
        feet.x += velocity.x * DT;
        world.sync_player_body(player, feet, hull, velocity);
        world.step(DT);
        let resp = world.player_response(feet, hull, velocity);
        feet += resp.push;
        total_push += resp.push;
        if resp.support.is_some() {
            break;
        }
    }
    let crate_state = world.body_state(crate_body_handle).unwrap();
    assert!(
        crate_state.position.x > 125.0,
        "crate should be pushed by the player, x={}",
        crate_state.position.x
    );
    assert!(
        crate_state.position.x > 120.0,
        "crate must not be intersected statically"
    );

    // Now stand on top: feet just below the crate top, falling.
    let top = crate_state.position.z + 16.0;
    let player_feet = Vec3::new(crate_state.position.x, crate_state.position.y, top - 0.8);
    world.sync_player_body(player, player_feet, hull, Vec3::new(0.0, 0.0, -40.0));
    let resp = world.player_response(player_feet, hull, Vec3::new(0.0, 0.0, -40.0));
    let support = resp
        .support
        .expect("player should be supported by the crate top");
    assert_eq!(support.body, crate_body_handle);
    assert!(
        (support.top - top).abs() < 1.5,
        "support top {} vs {}",
        support.top,
        top
    );
    assert!(
        resp.push.length() < 1.0,
        "standing on top should not push horizontally"
    );

    // Walking on the floor beside a tall crate produces push-out, not support.
    let player_feet = Vec3::new(crate_state.position.x - 30.0, crate_state.position.y, 0.0);
    let resp = world.player_response(player_feet, hull, Vec3::new(200.0, 0.0, 0.0));
    assert!(resp.support.is_none());
    assert!(
        resp.push.x < -1.0,
        "crate should block the player: push={:?}",
        resp.push
    );
}

#[test]
fn gravity_gun_pick_hold_launch_and_deny() {
    let mut world = world_with_floor();
    let probe = crate_body(&mut world, Vec3::new(100.0, 0.0, 16.0), 16.0, 18.0);
    let heavy = crate_body(&mut world, Vec3::new(100.0, 200.0, 16.0), 16.0, 500.0);
    let eye = Vec3::new(0.0, 0.0, 50.0);
    let forward = Vec3::X;
    let mut gun = GravityGun::new();

    // Pick the crate under the crosshair.
    let event = gun.primary(&mut world, eye, forward, Vec3::ZERO);
    match event {
        GravityGunEvent::PickedUp { body, mass } => {
            assert_eq!(body, probe);
            assert!((mass - 18.0).abs() < 1.0);
        }
        other => panic!("unexpected primary event: {other:?}"),
    }
    assert!(matches!(gun.state(), GravityGunState::Holding { body } if body == probe));
    assert_eq!(gun.snapshot().held_mass, world.body_mass(probe));

    // Hold: after stepping, the crate should hover near the hold target.
    gun.take_events();
    // Tick the gun/player and physics together (gun step before physics step).
    for _ in 0..180 {
        gun.step(DT, &mut world, eye, forward, Vec3::ZERO, 0.0);
        world.step(DT);
    }
    let state = world.body_state(probe).unwrap();
    let held = gun.held().unwrap();
    let target = GravityGun::hold_target(eye, forward, held.distance);
    assert!(
        state.position.distance(target) < 12.0,
        "held crate should hover at target {target:?}, got {:?}",
        state.position
    );
    assert!(gun.is_holding());

    // Turn the view: held prop follows to the new forward direction.
    let forward2 = Vec3::new(0.0, 1.0, 0.0);
    for _ in 0..240 {
        gun.step(DT, &mut world, eye, forward2, Vec3::ZERO, 0.0);
        world.step(DT);
    }
    let state = world.body_state(probe).unwrap();
    let target = GravityGun::hold_target(eye, forward2, held.distance);
    assert!(
        state.position.distance(target) < 16.0,
        "held crate should follow view rotation to {target:?}, got {:?}",
        state.position
    );

    // Launch the held crate.
    gun.take_events();
    let event = gun.secondary(&mut world, eye, forward2, Vec3::ZERO);
    match event {
        GravityGunEvent::Launched { body, speed, .. } => {
            assert_eq!(body, probe);
            assert!(speed > 900.0, "launch speed should be high, got {speed}");
        }
        other => panic!("unexpected secondary event: {other:?}"),
    }
    assert!(!gun.is_holding());
    assert!(gun.is_launched(&world, probe));
    let state = world.body_state(probe).unwrap();
    assert!(
        state.linvel.y > 900.0,
        "launched crate velocity {:?}",
        state.linvel
    );
    // Gravity was restored.
    let z0 = state.position.z;
    step_n(&mut world, 20);
    let state2 = world.body_state(probe).unwrap();
    assert!(state2.position.z > z0 || state2.linvel.z < 500.0);

    // Trying to grab the heavy crate is denied.
    for _ in 0..8 {
        gun.step(0.05, &mut world, eye, forward, Vec3::ZERO, 0.0);
    }
    let deny_eye = Vec3::new(100.0, 300.0, 30.0);
    let event = gun.primary(&mut world, deny_eye, Vec3::NEG_Y, Vec3::ZERO);
    match event {
        GravityGunEvent::Denied {
            reason: GravityGunDenied::TooHeavy(_),
        } => {}
        other => panic!("expected TooHeavy denial, got {other:?}"),
    }
    let _ = heavy;

    // Punch (secondary while empty) shoves a nearby prop.
    let mut world2 = world_with_floor();
    let p = crate_body(&mut world2, Vec3::new(70.0, 0.0, 16.0), 14.0, 15.0);
    let mut gun2 = GravityGun::new();
    let event = gun2.secondary(&mut world2, Vec3::new(0.0, 0.0, 40.0), Vec3::X, Vec3::ZERO);
    match event {
        GravityGunEvent::Punch { targets } => assert_eq!(targets, vec![p]),
        other => panic!("expected punch, got {other:?}"),
    }
    step_n(&mut world2, 20);
    let st = world2.body_state(p).unwrap();
    assert!(
        st.linvel.x > 100.0,
        "punched crate should fly +X, vx={}",
        st.linvel.x
    );
}

#[test]
fn collision_world_export_builds_static_colliders() {
    let mut collision = engine_world::CollisionWorld::empty();
    // Floor as a collision mesh (two triangles) at z = 0.
    let positions = [
        [-500.0f32, -500.0, 0.0],
        [500.0, -500.0, 0.0],
        [500.0, 500.0, 0.0],
        [-500.0, 500.0, 0.0],
    ];
    let indices = [0u32, 1, 2, 0, 2, 3];
    collision.add_collision_mesh(&positions, &indices, CollisionSource::Terrain);
    collision.add_collision_obb(
        Vec3::new(100.0, 0.0, 20.0),
        Vec3::new(20.0, 20.0, 20.0),
        glam::Mat3::IDENTITY,
        CollisionSource::Prop(0),
    );
    collision.finalize();
    let (mut world, report) = PhysicsWorld::from_collision_world(&collision);
    assert!(report.obbs >= 1);
    assert!(report.triangles >= 2);
    // Drop a crate on the exported floor mesh.
    let body = crate_body(&mut world, Vec3::new(0.0, 0.0, 40.0), 12.0, 10.0);
    step_n(&mut world, 300);
    let state = world.body_state(body).unwrap();
    assert!(
        (state.position.z - 12.0).abs() < 0.75,
        "crate should rest on exported floor mesh at z=12, got {}",
        state.position.z
    );
}

#[test]
fn static_brush_model_colliders_can_be_removed_and_export_filters_disabled_models() {
    let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
        eprintln!("HL2_DIR unset: skipping static brush model removal test");
        return;
    };
    let path = root.join("hl2").join("maps").join("d1_trainstation_01.bsp");
    let Ok(bytes) = std::fs::read(path) else {
        eprintln!("HL2_DIR missing d1_trainstation_01: skipping brush model removal test");
        return;
    };
    let collision = engine_world::CollisionWorld::from_bytes(&bytes).expect("collision");
    let export = collision.physics_export();
    // Pick a non-world brush model with at least one exported collider.
    let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for brush in &export.brushes {
        *counts.entry(brush.model_index).or_default() += 1;
    }
    let (&model_index, &expected) = counts
        .iter()
        .find(|(model, count)| **model != 0 && **count > 0)
        .expect("shipped map has solid non-world brush models");
    let (mut world, report) = PhysicsWorld::from_collision_world(&collision);
    assert!(report.brushes >= expected);
    let colliders_before = world.collider_count();
    assert_eq!(world.remove_static_brush_model(model_index), expected);
    assert_eq!(world.collider_count(), colliders_before - expected);
    assert_eq!(
        world.remove_static_brush_model(model_index),
        0,
        "second removal is a no-op"
    );
    // Disabling the model in the collision world removes it from subsequent
    // static exports / physics builds as well.
    assert!(collision.disable_brush_model(model_index));
    let filtered = collision.physics_export();
    assert!(
        filtered
            .brushes
            .iter()
            .all(|brush| brush.model_index != model_index)
    );
    let (_, filtered_report) = PhysicsWorld::from_collision_world(&collision);
    assert_eq!(filtered_report.brushes, report.brushes - expected);
}

#[test]
fn sleeping_authored_props_stay_asleep() {
    let mut world = world_with_floor();
    let mut handles = Vec::new();
    for i in 0..30 {
        let mut desc = BodyDesc::dynamic(
            ShapeDesc::Box {
                half_extents: Vec3::splat(16.0),
            },
            Vec3::new((i % 6) as f32 * 40.0, (i / 6) as f32 * 40.0, 16.5),
        );
        desc.mass = Some(20.0);
        desc.start_asleep = true;
        handles.push(world.add_body(&desc).unwrap());
    }
    assert_eq!(world.awake_body_count(), 0);
    step_n(&mut world, 5);
    eprintln!("awake after 5 steps (z=16.5): {}", world.awake_body_count());
    step_n(&mut world, 240);
    eprintln!("awake after 2s: {}", world.awake_body_count());
    let _ = handles;
    assert_eq!(
        world.awake_body_count(),
        0,
        "sleeping bodies woke on their own"
    );
}

#[test]
fn high_speed_launch_is_not_velocity_clamped() {
    let mut world = world_with_floor();
    let mut desc = BodyDesc::dynamic(
        ShapeDesc::Box {
            half_extents: Vec3::splat(16.0),
        },
        Vec3::new(100.0, 0.0, 50.0),
    );
    desc.mass = Some(25.0);
    desc.ccd = true;
    desc.linvel = Vec3::new(1150.0, 0.0, 55.0);
    let b = world.add_body(&desc).unwrap();
    world.step(DT);
    let s = world.body_state(b).unwrap();
    assert!(s.linvel.x > 1100.0, "vx dropped: {}", s.linvel.x);
}
