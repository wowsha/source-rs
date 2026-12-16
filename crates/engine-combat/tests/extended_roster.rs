use engine_combat::{
    AR2_ORB_DAMAGE, AmmoType, AttackKind, CombatState, CombatTargets, DamageEvent, DamageResult,
    DamageType, FrameInput, Grenade, NoTargets, NoWorld, ProjectileKind, SurfaceKind, TargetHit,
    TargetId, WeaponCatalog, WeaponId, WorldHit, WorldTrace,
};
use engine_world::CollisionWorld;
use engine_world::collision::CollisionSource;
use glam::{Mat3, Vec3};

const DT: f32 = 1.0 / 120.0;

fn state(seed: u64) -> CombatState {
    CombatState::with_loadout_seed(WeaponCatalog::builtin(), seed)
}

fn input(origin: Vec3, forward: Vec3, primary: bool, secondary: bool) -> FrameInput {
    FrameInput::new(origin, forward).with_fire(primary, secondary)
}

fn idle(
    state: &mut CombatState,
    seconds: f32,
    world: &impl WorldTrace,
    targets: &mut impl CombatTargets,
) {
    let steps = (seconds / DT).ceil() as usize;
    for _ in 0..steps {
        state.step(DT, &FrameInput::default(), world, targets);
    }
}

fn settle(state: &mut CombatState, world: &impl WorldTrace, targets: &mut impl CombatTargets) {
    for _ in 0..480 {
        if !state.snapshot().switching {
            return;
        }
        state.step(DT, &FrameInput::default(), world, targets);
    }
    panic!("switch never settled");
}

fn select(
    state: &mut CombatState,
    id: WeaponId,
    world: &impl WorldTrace,
    targets: &mut impl CombatTargets,
) {
    assert!(state.select_weapon(id), "select {id:?}");
    settle(state, world, targets);
}

#[derive(Debug)]
struct SphereTarget {
    id: TargetId,
    center: Vec3,
    radius: f32,
    health: f32,
    events: Vec<DamageEvent>,
}

#[derive(Default)]
struct SphereTargets {
    targets: Vec<SphereTarget>,
}

impl SphereTargets {
    fn add(&mut self, id: u32, center: Vec3, radius: f32, health: f32) -> TargetId {
        let tid = TargetId(id);
        self.targets.push(SphereTarget {
            id: tid,
            center,
            radius,
            health,
            events: Vec::new(),
        });
        tid
    }

    fn target(&self, id: TargetId) -> &SphereTarget {
        self.targets.iter().find(|t| t.id == id).expect("target")
    }
}

impl CombatTargets for SphereTargets {
    fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TargetHit> {
        let mut best: Option<TargetHit> = None;
        for target in &self.targets {
            if target.health <= 0.0 {
                continue;
            }
            let oc = origin - target.center;
            let b = oc.dot(dir);
            let c = oc.length_squared() - target.radius * target.radius;
            let disc = b * b - c;
            if disc < 0.0 {
                continue;
            }
            let sqrt = disc.sqrt();
            let t = -b - sqrt;
            let t = if t < 0.0 { -b + sqrt } else { t };
            if t < 0.0 || t > max_dist {
                continue;
            }
            let point = origin + dir * t;
            let normal = (point - target.center).normalize_or_zero();
            let hit = TargetHit::new(target.id, t, point, normal);
            if best.as_ref().is_none_or(|b| t < b.distance) {
                best = Some(hit);
            }
        }
        best
    }

    fn apply_damage(&mut self, event: &DamageEvent) -> DamageResult {
        let Some(target) = self.targets.iter_mut().find(|t| t.id == event.target) else {
            return DamageResult::default();
        };
        target.events.push(event.clone());
        let dealt = event.damage.min(target.health.max(0.0));
        target.health -= event.damage;
        DamageResult {
            damage_dealt: dealt,
            killed: target.health <= 0.0,
            remaining_health: Some(target.health.max(0.0)),
        }
    }

    fn target_center(&self, id: TargetId) -> Option<Vec3> {
        self.targets.iter().find(|t| t.id == id).map(|t| t.center)
    }

    fn targets_in_radius(&self, center: Vec3, radius: f32) -> Vec<TargetId> {
        self.targets
            .iter()
            .filter(|t| t.health > 0.0 && (t.center - center).length() <= radius + t.radius)
            .map(|t| t.id)
            .collect()
    }
}

fn floor_world() -> CollisionWorld {
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(3000.0, 3000.0, 50.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(1),
    ));
    world.finalize();
    world
}

fn wall_world(x: f32) -> CollisionWorld {
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(x, 0.0, 50.0),
        Vec3::new(8.0, 512.0, 512.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(2),
    ));
    world.finalize();
    world
}

#[test]
fn full_roster_slots_cycle_and_loadout() {
    let mut s = state(1);
    let mut targets = NoTargets;
    assert_eq!(s.owned(), [true; WeaponId::COUNT]);
    assert_eq!(s.active_weapon(), Some(WeaponId::Crowbar));
    assert_eq!(s.snapshot().slot, 1);

    // Slot 2 cycles pistol <-> .357.
    assert!(s.select_slot(2));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Pistol));
    assert!(s.select_slot(2));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Mag357));
    assert!(s.select_slot(2));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Pistol));

    // Slot 3 cycles SMG1 <-> AR2.
    assert!(s.select_slot(3));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Smg1));
    assert!(s.select_slot(3));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Ar2));

    // Slot 4 cycles shotgun -> crossbow -> RPG -> shotgun.
    assert!(s.select_slot(4));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Shotgun));
    assert!(s.select_slot(4));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Crossbow));
    assert!(s.select_slot(4));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Rpg));
    assert!(s.select_slot(4));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::Shotgun));

    // Slots 5 and 6.
    assert!(s.select_slot(5));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::FragGrenade));
    assert_eq!(s.snapshot().slot, 5);
    assert!(s.select_slot(6));
    settle(&mut s, &NoWorld, &mut targets);
    assert_eq!(s.active_weapon(), Some(WeaponId::GravityGun));
    assert_eq!(s.snapshot().slot, 6);

    // All ammo pools capped by give_all.
    for ammo in AmmoType::ALL {
        assert_eq!(s.reserve(ammo), ammo.max_reserve(), "{ammo:?}");
    }
    assert_eq!(s.reserve(AmmoType::Mag357), 12);
    assert_eq!(s.reserve(AmmoType::Ar2), 60);
    assert_eq!(s.reserve(AmmoType::Ar2AltFire), 3);
    assert_eq!(s.reserve(AmmoType::Crossbow), 10);
    assert_eq!(s.reserve(AmmoType::Rpg), 3);
    assert_eq!(s.reserve(AmmoType::Grenade), 5);
}

#[test]
fn mag357_semi_auto_high_damage_six_round_clip_and_reload() {
    let world = NoWorld;
    let mut targets = SphereTargets::default();
    let target = targets.add(1, Vec3::new(200.0, 0.0, 50.0), 30.0, 1000.0);
    let mut s = state(2);
    select(&mut s, WeaponId::Mag357, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 50.0);
    let snap = s.snapshot();
    assert_eq!(snap.weapon, Some(WeaponId::Mag357));
    assert_eq!(snap.clip, 6);
    assert_eq!(snap.reserve, 12);
    assert_eq!(snap.reserve_max, 12);
    assert_eq!(snap.weapon_name, ".357 Magnum");

    // Holding LMB does not auto-repeat semi-auto.
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(s.clip(WeaponId::Mag357), 5);

    // Click cadence: fire remaining 5 shots with release between clicks.
    for _ in 0..5 {
        idle(&mut s, 0.55, &world, &mut targets);
        if s.clip(WeaponId::Mag357) == 0 {
            // Auto reload would kick in on empty press; emit manual reload check below.
            break;
        }
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        // Release latch.
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
    }
    // Six rounds in the cylinder: 6 hits at 40 damage each.
    assert_eq!(targets.target(target).events.len(), 6, "six hits");
    let dmg = targets.target(target).events[0].damage;
    assert!((dmg - 40.0).abs() < 0.5, "mag357 damage {dmg}");

    // Reload (R or auto from dry-fire).
    let mut events = s.take_events();
    events.extend({
        idle(&mut s, 0.7, &world, &mut targets);
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        s.take_events()
    });
    // At least one shot fired per cooldown loop above; ensure reload completes.
    assert!(matches!(s.snapshot().weapon, Some(WeaponId::Mag357)));
    // Force a clean reload state check on a fresh state.
    let mut s = state(3);
    select(&mut s, WeaponId::Mag357, &world, &mut targets);
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    s.step(
        DT,
        &input(origin, Vec3::X, false, false),
        &world,
        &mut targets,
    );
    assert_eq!(s.clip(WeaponId::Mag357), 5);
    assert!(s.trigger_reload());
    assert!(s.snapshot().reloading);
    idle(&mut s, 1.9, &world, &mut targets);
    assert_eq!(s.clip(WeaponId::Mag357), 6);
    assert_eq!(s.reserve(AmmoType::Mag357), 11);
    let _ = events;
}

#[test]
fn ar2_auto_fire_combine_ball_alt_projectile_and_pools() {
    let world = wall_world(400.0);
    let mut targets = SphereTargets::default();
    let mut s = state(4);
    select(&mut s, WeaponId::Ar2, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 50.0);
    let snap = s.snapshot();
    assert_eq!(snap.clip, 30);
    assert_eq!(snap.reserve, 60);
    assert_eq!(snap.secondary_reserve, 3);
    assert_eq!(snap.weapon_classname, "weapon_ar2", "classname from roster");
    assert!(snap.viewmodel.as_deref().unwrap().ends_with("v_irifle.mdl"));

    // Automatic pulse fire.
    for _ in 0..36 {
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
    }
    s.step(
        DT,
        &input(origin, Vec3::X, false, false),
        &world,
        &mut targets,
    );
    let fired = s.clip(WeaponId::Ar2);
    assert!(fired < 30 && fired > 20, "clip after burst {fired}");
    let hits = s
        .take_events()
        .into_iter()
        .filter(|e| {
            matches!(
                e,
                engine_combat::CombatEvent::Impact {
                    surface: SurfaceKind::Prop(2),
                    ..
                }
            )
        })
        .count();
    assert!(hits >= 2, "AR2 pulse impacts wall: {hits}");

    // Alt-fire energy orb projectile.
    s.take_events();
    s.step(
        DT,
        &input(origin, Vec3::X, false, true),
        &world,
        &mut targets,
    );
    assert_eq!(s.reserve(AmmoType::Ar2AltFire), 2);
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::ProjectileFired {
            weapon: WeaponId::Ar2,
            kind: ProjectileKind::EnergyOrb,
            ..
        }
    )));
    assert_eq!(s.grenades().len(), 1);
    assert_eq!(s.grenades()[0].kind, ProjectileKind::EnergyOrb);

    // Orb flies straight and detonates on the wall.
    let mut exploded = None;
    for _ in 0..120 {
        s.step(
            DT,
            &input(origin, Vec3::X, false, false),
            &world,
            &mut targets,
        );
        for event in s.take_events() {
            if let engine_combat::CombatEvent::GrenadeExploded {
                kind,
                radius,
                position,
                ..
            } = event
            {
                exploded = Some((kind, radius, position));
            }
        }
        if exploded.is_some() {
            break;
        }
    }
    let (kind, radius, position) = exploded.expect("orb detonated on wall");
    assert_eq!(kind, ProjectileKind::EnergyOrb);
    assert_eq!(radius, 200.0);
    assert!(
        (position.x - 392.0).abs() < 2.0,
        "orb hit wall at {position:?}"
    );
    assert!(s.grenades().is_empty());

    // Orb splash damages a target near the wall.
    let mut targets = SphereTargets::default();
    let target = targets.add(1, Vec3::new(392.0, 30.0, 50.0), 10.0, 500.0);
    let mut s = state(5);
    select(&mut s, WeaponId::Ar2, &world, &mut targets);
    s.step(
        DT,
        &input(origin, Vec3::X, false, true),
        &world,
        &mut targets,
    );
    for _ in 0..120 {
        s.step(
            DT,
            &input(origin, Vec3::X, false, false),
            &world,
            &mut targets,
        );
        if !s.grenades().is_empty() {
            continue;
        }
        break;
    }
    let events = s.take_events();
    let hit = events
        .iter()
        .find_map(|e| match e {
            engine_combat::CombatEvent::TargetHit {
                weapon: WeaponId::Ar2,
                explosive: true,
                damage,
                ..
            } => Some(*damage),
            _ => None,
        })
        .expect("orb splash hit target");
    assert!(hit > 0.0 && hit <= AR2_ORB_DAMAGE);
    let dmg_events = &targets.target(target).events;
    assert!(
        dmg_events
            .iter()
            .any(|d| d.explosive && d.damage_type == DamageType::Energy),
        "{dmg_events:?}"
    );

    // Reload refills clip from AR2 reserve.
    let mut s = state(6);
    select(&mut s, WeaponId::Ar2, &world, &mut targets);
    for _ in 0..12 {
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        s.step(
            DT,
            &input(origin, Vec3::X, false, false),
            &world,
            &mut targets,
        );
    }
    let clip = s.clip(WeaponId::Ar2);
    assert_eq!(clip, 30 - s.snapshot().shots_fired as i32);
    assert!(s.trigger_reload());
    idle(&mut s, 1.9, &world, &mut targets);
    assert_eq!(s.clip(WeaponId::Ar2), 30);
    assert!(s.reserve(AmmoType::Ar2) < 60);
}

#[test]
fn rpg_rocket_auto_tube_reload_direct_and_splash_damage() {
    let world = NoWorld;
    let mut targets = SphereTargets::default();
    let target = targets.add(1, Vec3::new(600.0, 0.0, 50.0), 20.0, 500.0);
    let mut s = state(7);
    select(&mut s, WeaponId::Rpg, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 50.0);
    assert_eq!(s.clip(WeaponId::Rpg), 1);
    assert_eq!(s.reserve(AmmoType::Rpg), 3);
    s.take_events();
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::ProjectileFired {
            weapon: WeaponId::Rpg,
            kind: ProjectileKind::Rocket,
            ..
        }
    )));
    // Tube reload starts automatically after launch.
    assert!(s.snapshot().reloading);
    assert_eq!(s.clip(WeaponId::Rpg), 0);
    assert_eq!(s.grenades().len(), 1);
    assert_eq!(s.grenades()[0].kind, ProjectileKind::Rocket);
    assert!(!s.grenades()[0].guided, "not guided without RMB");

    // Rocket flies straight to the target: direct hit + explosion splash.
    let mut saw_explosion = false;
    for _ in 0..120 {
        s.step(
            DT,
            &input(origin, Vec3::X, false, false),
            &world,
            &mut targets,
        );
        for event in s.take_events() {
            if let engine_combat::CombatEvent::GrenadeExploded {
                kind,
                radius,
                targets_hit,
                ..
            } = event
            {
                assert_eq!(kind, ProjectileKind::Rocket);
                assert_eq!(radius, 300.0);
                assert!(targets_hit >= 1);
                saw_explosion = true;
            }
        }
        if saw_explosion {
            break;
        }
    }
    assert!(saw_explosion, "rocket must explode on target contact");
    let damage_events = &targets.target(target).events;
    assert!(
        damage_events.iter().any(|e| !e.explosive
            && e.damage_type == DamageType::Explosive
            && (e.damage - 100.0).abs() < 1.0),
        "direct rocket damage: {damage_events:?}"
    );
    assert!(
        damage_events
            .iter()
            .any(|e| e.explosive && e.damage > 100.0),
        "rocket splash: {damage_events:?}"
    );
    assert!(targets.target(target).health < 500.0);

    // Reload finishes after 1.5s and pulls one rocket from reserve.
    idle(&mut s, 1.6, &world, &mut targets);
    assert!(!s.snapshot().reloading);
    assert_eq!(s.clip(WeaponId::Rpg), 1);
    assert_eq!(s.reserve(AmmoType::Rpg), 2);

    // Fuse expiry in empty space still detonates.
    let mut s = state(8);
    select(&mut s, WeaponId::Rpg, &NoWorld, &mut NoTargets);
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &NoWorld,
        &mut NoTargets,
    );
    let mut expired = false;
    for _ in 0..900 {
        s.step(DT, &FrameInput::default(), &NoWorld, &mut NoTargets);
        if s.take_events().iter().any(|e| {
            matches!(
                e,
                engine_combat::CombatEvent::GrenadeExploded {
                    kind: ProjectileKind::Rocket,
                    ..
                }
            )
        }) {
            expired = true;
            break;
        }
    }
    assert!(expired, "rocket detonates when its lifetime expires");
}

#[test]
fn rpg_laser_guidance_steers_rocket_toward_crosshair() {
    let origin = Vec3::new(0.0, 0.0, 50.0);
    let mut s = state(9);
    select(&mut s, WeaponId::Rpg, &NoWorld, &mut NoTargets);
    // Launch with RMB held -> guided flag.
    s.step(
        DT,
        &input(origin, Vec3::X, true, true),
        &NoWorld,
        &mut NoTargets,
    );
    assert!(s.grenades()[0].guided);
    // After 0.2s moving straight +X, aim right/up toward (600, 300, 150) while
    // holding RMB; the rocket velocity must rotate toward the aim point.
    for _ in 0..24 {
        s.step(
            DT,
            &input(origin, Vec3::X, false, true),
            &NoWorld,
            &mut NoTargets,
        );
    }
    let before = s.grenades()[0].velocity;
    assert!(before.y.abs() < 1.0, "straight before steering: {before:?}");
    let aim = Vec3::new(600.0, 300.0, 150.0);
    let aim_dir = (aim - origin).normalize();
    for _ in 0..90 {
        s.step(
            DT,
            &input(origin, aim_dir, false, true),
            &NoWorld,
            &mut NoTargets,
        );
    }
    let rocket = &s.grenades()[0];
    let dir = rocket.velocity.normalize();
    assert!(
        dir.y > 0.25 && dir.z > 0.05,
        "guided rocket should steer toward aim point: dir={dir:?}"
    );
    // Without RMB the rocket no longer steers.
    let locked_velocity = rocket.velocity;
    for _ in 0..30 {
        s.step(
            DT,
            &input(origin, Vec3::new(0.0, 1.0, 0.0), false, false),
            &NoWorld,
            &mut NoTargets,
        );
    }
    if let Some(rocket) = s.grenades().first() {
        let delta = (rocket.velocity - locked_velocity).length();
        assert!(
            delta < 500.0,
            "unsteered rocket kept mostly straight: {delta}"
        );
    }
}

#[test]
fn crossbow_scope_toggle_bolt_damage_and_auto_reload() {
    let world = NoWorld;
    let mut targets = SphereTargets::default();
    let target = targets.add(1, Vec3::new(500.0, 0.0, 50.0), 30.0, 500.0);
    let mut s = state(10);
    select(&mut s, WeaponId::Crossbow, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 50.0);
    assert_eq!(s.clip(WeaponId::Crossbow), 1);
    assert_eq!(s.reserve(AmmoType::Crossbow), 10);
    assert!(!s.snapshot().scoped);
    let shots_before = s.snapshot().shots_fired;

    // RMB toggles scope without consuming ammo or counting a shot.
    let frame = input(origin, Vec3::X, false, true);
    s.step(DT, &frame, &world, &mut targets);
    assert!(s.snapshot().scoped);
    assert_eq!(s.snapshot().shots_fired, shots_before);
    assert_eq!(s.clip(WeaponId::Crossbow), 1);
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::ScopeToggled { scoped: true, .. }
    )));
    idle(&mut s, 0.25, &world, &mut targets);
    s.step(DT, &frame, &world, &mut targets);
    assert!(!s.snapshot().scoped, "second RMB press unscopes");

    // Primary fire: single high-damage bolt hit + auto reload.
    s.take_events();
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::TargetHit {
            weapon: WeaponId::Crossbow,
            damage,
            ..
        } if (*damage - 100.0).abs() < 1e-3
    )));
    let hit = &targets.target(target).events[0];
    assert_eq!(hit.damage_type, DamageType::Bolt);
    assert!((hit.damage - 100.0).abs() < 1e-3);
    assert_eq!(s.clip(WeaponId::Crossbow), 0);
    assert!(s.snapshot().reloading, "crossbow auto-reloads after firing");
    idle(&mut s, 1.6, &world, &mut targets);
    assert!(!s.snapshot().reloading);
    assert_eq!(s.clip(WeaponId::Crossbow), 1);
    assert_eq!(s.reserve(AmmoType::Crossbow), 9);

    // Wall impact still reports Impact (bolt pin hook) and no target hit.
    let wall = wall_world(800.0);
    let mut s = state(11);
    select(&mut s, WeaponId::Crossbow, &wall, &mut NoTargets);
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &wall,
        &mut NoTargets,
    );
    assert!(s.take_events().iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::Impact {
            weapon: WeaponId::Crossbow,
            distance,
            ..
        } if (*distance - 792.0).abs() < 1.0
    )));
}

#[test]
fn frag_grenade_pool_bounce_fuse_and_explosion() {
    let world = floor_world();
    let mut targets = SphereTargets::default();
    let target = targets.add(1, Vec3::new(150.0, 0.0, 20.0), 20.0, 500.0);
    let mut s = CombatState::with_seed(WeaponCatalog::builtin(), 12);
    assert!(s.give_weapon(WeaponId::FragGrenade));
    assert_eq!(
        s.reserve(AmmoType::Grenade),
        1,
        "weapon pickup starts with one grenade"
    );
    assert_eq!(s.give_ammo(AmmoType::Grenade, 10), 4, "capped at 5");
    // First granted weapon becomes active immediately.
    assert_eq!(s.active_weapon(), Some(WeaponId::FragGrenade));
    settle(&mut s, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    assert_eq!(s.snapshot().clip, -1);
    assert_eq!(s.snapshot().reserve, 5);
    assert_eq!(s.snapshot().reserve_max, 5);
    assert_eq!(s.snapshot().weapon, Some(WeaponId::FragGrenade));

    let down = Vec3::new(0.9, 0.0, -0.5).normalize();
    s.take_events();
    s.step(DT, &input(origin, down, true, false), &world, &mut targets);
    assert_eq!(s.reserve(AmmoType::Grenade), 4);
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::GrenadeThrown {
            weapon: WeaponId::FragGrenade,
            ..
        }
    )));
    assert_eq!(s.grenades().len(), 1);
    assert_eq!(s.grenades()[0].kind, ProjectileKind::FragGrenade);
    assert!((s.grenades()[0].fuse_remaining - 2.5).abs() < 1e-3);

    // Bounce then explode after the 2.5s fuse; splash hurts the target.
    let mut bounced = false;
    let mut exploded = None;
    for _ in 0..420 {
        s.step(DT, &FrameInput::default(), &world, &mut targets);
        for event in s.take_events() {
            match event {
                engine_combat::CombatEvent::GrenadeBounced { .. } => bounced = true,
                engine_combat::CombatEvent::GrenadeExploded {
                    kind,
                    radius,
                    targets_hit,
                    ..
                } => exploded = Some((kind, radius, targets_hit)),
                _ => {}
            }
        }
        if exploded.is_some() {
            break;
        }
    }
    assert!(bounced, "frag grenade bounces off the floor");
    let (kind, radius, targets_hit) = exploded.expect("frag grenade explodes");
    assert_eq!(kind, ProjectileKind::FragGrenade);
    assert_eq!(radius, 250.0);
    assert!(targets_hit >= 1, "splash hits nearby target");
    let events = &targets.target(target).events;
    assert!(!events.is_empty());
    assert!(events[0].explosive && events[0].damage_type == DamageType::Explosive);
    assert!(events[0].damage <= 150.0 + 1e-3);
    assert!(s.grenades().is_empty());

    // ... and empty pool dry-fires without spawning.
    let mut s2 = CombatState::with_seed(WeaponCatalog::builtin(), 13);
    s2.give_weapon(WeaponId::FragGrenade);
    settle(&mut s2, &world, &mut NoTargets);
    s2.step(
        DT,
        &input(origin, down, true, false),
        &world,
        &mut NoTargets,
    );
    idle(&mut s2, 0.7, &world, &mut NoTargets);
    s2.take_events();
    s2.step(
        DT,
        &input(origin, down, true, false),
        &world,
        &mut NoTargets,
    );
    assert!(s2.take_events().iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::DryFire {
            weapon: WeaponId::FragGrenade
        }
    )));
    assert_eq!(s2.grenades().len(), 1, "only the first throw spawned");
}

#[test]
fn gravity_gun_physics_pulse_hook_consumes_no_ammo() {
    let world = NoWorld;
    let mut s = state(14);
    select(&mut s, WeaponId::GravityGun, &world, &mut NoTargets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    let before = s.reserve(AmmoType::Pistol);
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &world,
        &mut NoTargets,
    );
    let events = s.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::PhysicsGunPulse {
            secondary: false,
            range,
            ..
        } if (*range - 400.0).abs() < 1e-3
    )));
    assert_eq!(s.reserve(AmmoType::Pistol), before);
    // Hold primary ~0.35s: automatic pulses throttled by 0.1s interval.
    let mut pulses = 0;
    for _ in 0..42 {
        s.step(
            DT,
            &input(origin, Vec3::X, true, false),
            &world,
            &mut NoTargets,
        );
        pulses += s
            .take_events()
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    engine_combat::CombatEvent::PhysicsGunPulse {
                        secondary: false,
                        ..
                    }
                )
            })
            .count();
    }
    assert!((2..=5).contains(&pulses), "pulses in 0.35s: {pulses}");
    // Secondary fires the alt pulse hook once its shared cooldown elapses.
    idle(&mut s, 0.15, &world, &mut NoTargets);
    s.step(
        DT,
        &input(origin, Vec3::X, false, true),
        &world,
        &mut NoTargets,
    );
    assert!(s.take_events().iter().any(|e| matches!(
        e,
        engine_combat::CombatEvent::PhysicsGunPulse {
            secondary: true,
            ..
        }
    )));
}

#[test]
fn synthetic_ar2_script_merges_sounds_and_emits_weapon_sound_hooks() {
    let script = r##"
    WeaponData
    {
        "printname" "#Test_AR2"
        "viewmodel" "models/weapons/v_irifle.mdl"
        "playermodel" "models/weapons/w_irifle.mdl"
        "bucket" "2"
        "bucket_position" "1"
        "clip_size" "30"
        "default_clip" "30"
        "primary_ammo" "AR2"
        "secondary_ammo" "AR2AltFire"
        "weight" "5"
        SoundData
        {
            "single_shot" "Weapon_AR2.Single"
            "special1" "Weapon_CombineGuard.Special1"
            "empty" "Weapon_IRifle.Empty"
            "reload" "Weapon_AR2.Reload"
        }
    }
    "##;
    let catalog = WeaponCatalog::load_from_reader(|path| match path {
        "scripts/weapon_ar2.txt" => Some(script.as_bytes().to_vec()),
        _ => None,
    });
    let ar2 = catalog.def(WeaponId::Ar2);
    assert_eq!(ar2.primary.kind, AttackKind::Hitscan { pellets: 1 });
    assert_eq!(ar2.secondary_ammo, Some(AmmoType::Ar2AltFire));
    assert_eq!(ar2.sound("single_shot"), Some("Weapon_AR2.Single"));
    assert_eq!(ar2.sound("reload"), Some("Weapon_AR2.Reload"));
    assert_eq!(catalog.report().roster_from_scripts, 1);
    assert_eq!(catalog.report().roster_fallback, WeaponId::COUNT - 1);

    let mut s = CombatState::with_loadout_seed(catalog, 15);
    select(&mut s, WeaponId::Ar2, &NoWorld, &mut NoTargets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    s.take_sound_events();
    s.step(
        DT,
        &input(origin, Vec3::X, true, false),
        &NoWorld,
        &mut NoTargets,
    );
    let sounds = s.take_sound_events();
    let fire = sounds
        .iter()
        .find(|s| s.key == "single_shot")
        .expect("single_shot sound hook");
    assert_eq!(fire.weapon, WeaponId::Ar2);
    assert_eq!(fire.name, "Weapon_AR2.Single");
    assert_eq!(
        s.snapshot().last_sound.as_deref(),
        Some("Weapon_AR2.Single")
    );
    // Reload hook.
    for _ in 0..4 {
        s.step(DT, &FrameInput::default(), &NoWorld, &mut NoTargets);
    }
    assert!(s.trigger_reload());
    assert!(
        s.take_sound_events()
            .iter()
            .any(|s| s.key == "reload" && s.name == "Weapon_AR2.Reload")
    );
}

// Unused import guard: WorldHit/SurfaceKind/Grenade re-exported for tests.
#[test]
fn projectile_struct_fields_are_public() {
    let g = Grenade {
        kind: ProjectileKind::SmgGrenade,
        position: Vec3::ZERO,
        velocity: Vec3::X,
        fuse_remaining: 1.0,
        blast_radius: 100.0,
        blast_damage: 50.0,
        direct_damage: 0.0,
        weapon: WeaponId::Smg1,
        bounces: 0,
        guided: false,
        age: 0.0,
    };
    let _: Option<WorldHit> = None;
    assert_eq!(g.kind.label(), "smg grenade");
}
