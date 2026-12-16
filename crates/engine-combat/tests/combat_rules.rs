//! Deterministic integration tests for the combat crate: weapon state
//! machine, traces, seeded spread/recoil, damage/falloff, melee range,
//! switching, reloading, grenades and player vitals. Includes a simple
//! sphere test target implementing `CombatTargets` and HL2_DIR-gated
//! real-content tests.

use engine_combat::*;
use engine_world::CollisionWorld;
use engine_world::collision::CollisionSource;
use glam::{Mat3, Vec3};

// ---------------------------------------------------------------------------
// Test world / test target
// ---------------------------------------------------------------------------

#[derive(Default)]
struct TestWorld {
    /// Optional vertical wall: hits when a ray crosses x = wall_x between
    /// y/z bounds. Simpler tests use a real CollisionWorld instead.
    wall_x: Option<f32>,
}

impl WorldTrace for TestWorld {
    fn trace_ray(&self, start: Vec3, end: Vec3) -> Option<WorldHit> {
        let wall_x = self.wall_x?;
        let dx = end.x - start.x;
        if dx.abs() > 1e-9 {
            let t = (wall_x - start.x) / dx;
            if (0.0..=1.0).contains(&t) {
                let point = start + (end - start) * t;
                let distance = (end - start).length() * t;
                return Some(WorldHit {
                    point,
                    normal: Vec3::NEG_X,
                    distance,
                    surface: SurfaceKind::Brush,
                });
            }
        }
        None
    }
}

struct TestTarget {
    id: TargetId,
    center: Vec3,
    radius: f32,
    health: f32,
}

#[derive(Default)]
struct TestTargets {
    targets: Vec<TestTarget>,
    damage_events: Vec<DamageEvent>,
}

impl TestTargets {
    fn add(&mut self, id: u32, center: Vec3, radius: f32, health: f32) -> TargetId {
        let id = TargetId(id);
        self.targets.push(TestTarget {
            id,
            center,
            radius,
            health,
        });
        id
    }

    fn health(&self, id: TargetId) -> f32 {
        self.targets
            .iter()
            .find(|t| t.id == id)
            .map_or(0.0, |t| t.health)
    }

    fn events_for(&self, id: TargetId) -> Vec<&DamageEvent> {
        self.damage_events
            .iter()
            .filter(|e| e.target == id)
            .collect()
    }
}

impl CombatTargets for TestTargets {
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
            let sqrt_disc = disc.sqrt();
            let mut t = -b - sqrt_disc;
            if t < 0.0 {
                t = -b + sqrt_disc;
            }
            if t < 0.0 || t > max_dist {
                continue;
            }
            if best.is_none_or(|hit| t < hit.distance) {
                let point = origin + dir * t;
                let normal = (point - target.center).normalize_or_zero();
                best = Some(TargetHit::new(target.id, t, point, normal));
            }
        }
        best
    }

    fn apply_damage(&mut self, event: &DamageEvent) -> DamageResult {
        self.damage_events.push(event.clone());
        let Some(target) = self.targets.iter_mut().find(|t| t.id == event.target) else {
            return DamageResult::default();
        };
        if target.health <= 0.0 {
            return DamageResult {
                damage_dealt: 0.0,
                killed: false,
                remaining_health: Some(0.0),
            };
        }
        let dealt = event.damage.min(target.health);
        target.health = (target.health - event.damage).max(0.0);
        DamageResult::applied(dealt, target.health)
    }

    fn target_center(&self, id: TargetId) -> Option<Vec3> {
        self.targets
            .iter()
            .find(|t| t.id == id && t.health > 0.0)
            .map(|t| t.center)
    }

    fn targets_in_radius(&self, center: Vec3, radius: f32) -> Vec<TargetId> {
        self.targets
            .iter()
            .filter(|t| t.health > 0.0 && (t.center - center).length() - t.radius <= radius)
            .map(|t| t.id)
            .collect()
    }
}

fn builtin_state(seed: u64) -> CombatState {
    CombatState::with_loadout_seed(WeaponCatalog::builtin(), seed)
}

fn forward_input(origin: Vec3, forward: Vec3, primary: bool, secondary: bool) -> FrameInput {
    FrameInput::new(origin, forward).with_fire(primary, secondary)
}

fn step_for<W, T>(
    state: &mut CombatState,
    dt_total: f32,
    input: FrameInput,
    world: &W,
    targets: &mut T,
) where
    W: WorldTrace + ?Sized,
    T: CombatTargets + ?Sized,
{
    let mut remaining = dt_total;
    while remaining > 1e-6 {
        let dt = remaining.min(1.0 / 120.0);
        state.step(dt, &input, world, targets);
        remaining -= dt;
    }
}

fn idle_until_ready<W, T>(state: &mut CombatState, world: &W, targets: &mut T)
where
    W: WorldTrace + ?Sized,
    T: CombatTargets + ?Sized,
{
    for _ in 0..240 {
        if !state.snapshot().switching {
            return;
        }
        state.step(
            1.0 / 120.0,
            &FrameInput::new(Vec3::new(0.0, 0.0, 64.0), Vec3::X),
            world,
            targets,
        );
    }
    panic!("switch never completed");
}

fn select_and_settle<W, T>(state: &mut CombatState, id: WeaponId, world: &W, targets: &mut T)
where
    W: WorldTrace + ?Sized,
    T: CombatTargets + ?Sized,
{
    if state.active_weapon() != Some(id) {
        assert!(state.select_weapon(id), "select {id:?}");
        idle_until_ready(state, world, targets);
    }
    assert_eq!(state.active_weapon(), Some(id));
    assert!(!state.snapshot().switching);
}

// ---------------------------------------------------------------------------
// Fire rate / ammo / reload
// ---------------------------------------------------------------------------

#[test]
fn pistol_is_semi_auto_with_click_cadence_and_ammo_consumption() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(1);
    // Crowbar is slot 1; switch to the pistol (slot 2).
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    let forward = Vec3::X;

    // Holding LMB fires once; a held second frame does not auto-fire.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, forward, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 17);
    assert_eq!(state.snapshot().shots_fired, 1);
    state.step(
        1.0 / 120.0,
        &forward_input(origin, forward, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 17);

    // Release, wait out the 0.15s fire interval, press again -> second shot.
    step_for(
        &mut state,
        0.16,
        FrameInput::new(origin, forward),
        &world,
        &mut targets,
    );
    state.step(
        1.0 / 120.0,
        &forward_input(origin, forward, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 16);
    assert_eq!(state.snapshot().shots_fired, 2);
    let events = state.take_events();
    let fired: Vec<&CombatEvent> = events
        .iter()
        .filter(|e| matches!(e, CombatEvent::Fired { .. }))
        .collect();
    assert_eq!(fired.len(), 2);
    assert!(matches!(
        fired[0],
        CombatEvent::Fired {
            weapon: WeaponId::Pistol,
            secondary: false,
            clip_after: 17,
            reserve_after: 150,
            ..
        }
    ));
    assert!(matches!(
        fired[1],
        CombatEvent::Fired {
            weapon: WeaponId::Pistol,
            secondary: false,
            clip_after: 16,
            ..
        }
    ));

    // Pressing again before the cooldown elapses does not fire.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, forward, false, false),
        &world,
        &mut targets,
    );
    state.step(
        0.05,
        &forward_input(origin, forward, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 16, "cooldown must gate fire");
    step_for(
        &mut state,
        0.15,
        forward_input(origin, forward, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(
        state.clip(WeaponId::Pistol),
        16,
        "held semi-auto never refires"
    );
}

#[test]
fn smg1_automatic_fire_rate_is_thirteen_hz_and_consumes_clip() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(2);
    select_and_settle(&mut state, WeaponId::Smg1, &world, &mut targets);
    let input = forward_input(Vec3::new(0.0, 0.0, 64.0), Vec3::X, true, false);

    let mut fire_times = Vec::new();
    let mut last_shot_time = 0.0;
    let mut last_shots = 0;
    state.take_events();
    // Hold fire for 0.6s in 1/120s frames.
    for _ in 0..72 {
        state.step(1.0 / 120.0, &input, &world, &mut targets);
        let shots = state.snapshot().shots_fired;
        while last_shots < shots {
            let now = state.time();
            fire_times.push(now - last_shot_time);
            last_shot_time = now;
            last_shots += 1;
        }
    }
    assert_eq!(state.clip(WeaponId::Smg1), 45 - last_shots as i32);
    // 0.6s / 0.075s = 8 shots (+/- one frame quantization).
    assert!((7..=9).contains(&last_shots), "shots {last_shots}");
    let gaps: Vec<f32> = fire_times.iter().skip(1).copied().collect();
    for gap in &gaps {
        assert!(
            (*gap - SMG1_FIRE_INTERVAL).abs() <= 1.0 / 60.0 + 1e-3,
            "gap {gap} vs {}",
            SMG1_FIRE_INTERVAL
        );
    }
    // Accuracy is a fixed 5-degree full cone (2.5 deg half-angle).
    assert!((state.snapshot().crosshair_spread - 2.5).abs() < 1e-5);
}

#[test]
fn pistol_reload_transfers_reserve_and_empty_clip_auto_reloads() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(3);
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);

    // Fire one shot, then reload: only 1 round moves from reserve.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 17);
    step_for(
        &mut state,
        0.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(state.trigger_reload());
    assert!(state.snapshot().reloading);
    state.take_events();
    // Firing is blocked during reload.
    step_for(
        &mut state,
        0.5,
        forward_input(origin, Vec3::X, true, true),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Pistol), 17);
    let snap = state.snapshot();
    assert!(snap.reloading && snap.reload_fraction > 0.3 && snap.reload_fraction < 0.6);
    // Finish reload (1.15s total).
    step_for(
        &mut state,
        0.7,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    let snap = state.snapshot();
    assert!(!snap.reloading);
    assert_eq!(snap.clip, 18);
    assert_eq!(snap.reserve, 149);
    assert!(state.take_events().iter().any(|e| matches!(
        e,
        CombatEvent::Reloaded {
            weapon: WeaponId::Pistol
        }
    )));

    // Empty the clip: 18 clicks at 0.2s cadence.
    let mut fired = 0;
    while state.clip(WeaponId::Pistol) > 0 {
        step_for(
            &mut state,
            0.2,
            FrameInput::new(origin, Vec3::X),
            &world,
            &mut targets,
        );
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        fired += 1;
        assert!(fired < 40);
    }
    assert_eq!(state.clip(WeaponId::Pistol), 0);
    assert_eq!(state.snapshot().reserve, 149);
    // Clicking empty with reserve -> automatic reload starts, no shot.
    state.take_events();
    step_for(
        &mut state,
        0.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let events = state.take_events();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, CombatEvent::Fired { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        CombatEvent::ReloadStarted {
            weapon: WeaponId::Pistol,
            shell_style: false
        }
    )));
    assert!(state.snapshot().reloading);
    step_for(
        &mut state,
        1.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    let snap = state.snapshot();
    assert!(!snap.reloading);
    assert_eq!(snap.clip, 18);
    assert_eq!(snap.reserve, 149 - 18);
}

#[test]
fn shotgun_reloads_shell_by_shell_and_can_be_interrupted_by_fire() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(4);
    select_and_settle(&mut state, WeaponId::Shotgun, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);

    // Fire three single shots (pump cadence), shell count drops 6 -> 3.
    for _ in 0..3 {
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        step_for(
            &mut state,
            0.8,
            FrameInput::new(origin, Vec3::X),
            &world,
            &mut targets,
        );
    }
    assert_eq!(state.clip(WeaponId::Shotgun), 3);
    assert!(state.trigger_reload());
    state.take_events();
    // Each 0.5s inserts exactly one shell.
    step_for(
        &mut state,
        0.5,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 4);
    assert!(state.snapshot().reloading);
    step_for(
        &mut state,
        0.4,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 4);
    step_for(
        &mut state,
        0.1,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 5);
    step_for(
        &mut state,
        0.5,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 6);
    assert!(!state.snapshot().reloading);
    assert_eq!(state.snapshot().reserve, 27);
    let inserted: usize = state
        .take_events()
        .iter()
        .filter(|e| matches!(e, CombatEvent::ShellInserted { .. }))
        .count();
    assert_eq!(inserted, 3);

    // Interrupt: fire one shell (clip 5), wait out the pump cooldown,
    // start shell reload, then fire inside the first shell timer.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 5);
    step_for(
        &mut state,
        0.8,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(state.trigger_reload());
    step_for(
        &mut state,
        0.1,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(state.snapshot().reloading);
    state.take_events();
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let snap = state.snapshot();
    assert!(!snap.reloading, "primary fire interrupts shell reload");
    assert_eq!(
        snap.clip, 4,
        "interrupting reload fires instead of adding a shell"
    );
    let events = state.take_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, CombatEvent::ReloadCancelled { .. }))
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, CombatEvent::Fired { .. }))
    );
}

#[test]
fn dry_fire_without_reserve_sets_short_cooldown() {
    let world = NoWorld;
    let mut targets = NoTargets;
    // Give only a pistol and empty its ammo via repeated fire.
    let mut state = CombatState::with_seed(WeaponCatalog::builtin(), 5);
    state.give_weapon(WeaponId::Pistol);
    assert_eq!(state.snapshot().reserve, 0);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    // Empty the clip.
    for _ in 0..PISTOL_CLIP_SIZE {
        state.step(0.2, &FrameInput::new(origin, Vec3::X), &world, &mut targets);
        state.step(
            0.2,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
    }
    assert_eq!(state.clip(WeaponId::Pistol), 0);
    state.take_events();
    state.step(0.2, &FrameInput::new(origin, Vec3::X), &world, &mut targets);
    state.step(
        0.2,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let events = state.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        CombatEvent::DryFire {
            weapon: WeaponId::Pistol
        }
    )));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, CombatEvent::ReloadStarted { .. }))
    );
    assert_eq!(state.snapshot().shots_fired, PISTOL_CLIP_SIZE);
}

// ---------------------------------------------------------------------------
// Spread / recoil / accuracy
// ---------------------------------------------------------------------------

#[test]
fn seeded_spread_and_recoil_are_deterministic_and_recover() {
    let world = TestWorld {
        wall_x: Some(1000.0),
    };
    let run = |seed: u64| -> (Vec<CombatEvent>, CombatSnapshot) {
        let mut targets = NoTargets;
        let mut state = builtin_state(seed);
        select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
        let origin = Vec3::new(0.0, 0.0, 64.0);
        let mut all_events = Vec::new();
        for _ in 0..4 {
            step_for(
                &mut state,
                0.2,
                FrameInput::new(origin, Vec3::X),
                &world,
                &mut targets,
            );
            state.step(
                1.0 / 120.0,
                &forward_input(origin, Vec3::X, true, false),
                &world,
                &mut targets,
            );
            all_events.extend(state.take_events());
        }
        state.step(
            1.0 / 120.0,
            &FrameInput::new(origin, Vec3::X),
            &world,
            &mut targets,
        );
        (all_events, state.snapshot())
    };
    let (events_a, snap_a) = run(12345);
    let (events_b, snap_b) = run(12345);
    assert_eq!(events_a, events_b, "same seed must replay bit-identically");
    assert_eq!(snap_a, snap_b);
    let (events_c, _) = run(999);
    let impacts = |events: &[CombatEvent]| -> Vec<[u32; 3]> {
        events
            .iter()
            .filter_map(|e| match e {
                CombatEvent::Impact { point, .. } => {
                    Some([point.x.to_bits(), point.y.to_bits(), point.z.to_bits()])
                }
                _ => None,
            })
            .collect()
    };
    let impacts_a = impacts(&events_a);
    let impacts_c = impacts(&events_c);
    assert_eq!(impacts_a.len(), 4);
    assert_ne!(
        impacts_a, impacts_c,
        "different seeds must produce different spread"
    );
    // All impacts lie on the wall plane x=1000 and within the pistol cone.
    for event in &events_a {
        if let CombatEvent::Impact { point, .. } = event {
            assert!((point.x - 1000.0).abs() < 0.1);
            let off_axis = ((point.y).powi(2) + (point.z - 64.0).powi(2)).sqrt();
            // Max cone half-angle is 3 degrees -> radius <= tan(3deg)*1000.
            assert!(off_axis <= 1000.0 * 3.0f32.to_radians().tan() + 1.0);
        }
    }
    // After the burst, accuracy penalty spread grew toward 3 deg; punch built up.
    assert!(
        snap_a.crosshair_spread > 0.5,
        "spread {}",
        snap_a.crosshair_spread
    );
    assert!(snap_a.view_punch[0] > 1.0, "punch {:?}", snap_a.view_punch);

    // A single shot: spread widens from 0.5 deg toward 6 deg full cone,
    // then decays back to 0.5 after resting (1.5s max penalty at 1/s decay).
    let mut targets = NoTargets;
    let mut state = builtin_state(7);
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    assert!((state.snapshot().crosshair_spread - 0.5).abs() < 1e-5);
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let after_one = state.snapshot();
    // penalty 0.2 / 1.5 -> spread 0.5 + 2.5 * 0.1333 = 0.8333
    assert!(
        (after_one.crosshair_spread - (0.5 + 2.5 * (0.2 / 1.5))).abs() < 1e-4,
        "spread {}",
        after_one.crosshair_spread
    );
    assert!(after_one.view_punch[0] > 1.0);
    // Hold trigger down for 2 seconds: punch decays even while holding?
    // (accuracy only decays when buttons are released in the spec).
    step_for(
        &mut state,
        2.0,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    let recovered = state.snapshot();
    assert!(
        (recovered.crosshair_spread - 0.5).abs() < 1e-4,
        "spread recovered {}",
        recovered.crosshair_spread
    );
    assert!(
        recovered.view_punch[0].abs() < 0.05,
        "recoil recovered {:?}",
        recovered.view_punch
    );
}

#[test]
fn damage_falloff_and_melee_range_rules() {
    let world = NoWorld;
    let origin = Vec3::new(0.0, 0.0, 64.0);

    // Pistol at 100u: full 5 damage.
    {
        let mut targets = TestTargets::default();
        let id = targets.add(1, origin + Vec3::X * 100.0, 40.0, 100.0);
        let mut state = builtin_state(8);
        select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        let events = targets.events_for(id);
        assert_eq!(events.len(), 1);
        assert!(
            (events[0].damage - PISTOL_DAMAGE).abs() < 1e-4,
            "{}",
            events[0].damage
        );
        assert!(
            (events[0].distance - 60.0).abs() < 1.0,
            "dist {}",
            events[0].distance
        );
        assert_eq!(events[0].damage_type, DamageType::Bullet);
        assert!(targets.health(id) < 100.0);
    }
    // Pistol at ~1000u: falloff interpolates 5 -> 2.5 over 500..1500.
    {
        let mut targets = TestTargets::default();
        let far_center = origin + Vec3::X * 1000.0;
        let id = targets.add(2, far_center, 60.0, 100.0);
        let mut state = builtin_state(8);
        select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        let events = targets.events_for(id);
        assert_eq!(events.len(), 1);
        let event = events[0];
        let expected_scale = if event.distance <= 500.0 {
            1.0
        } else {
            1.0 + (0.5 - 1.0) * (event.distance - 500.0) / 1000.0
        };
        let expected = PISTOL_DAMAGE * expected_scale;
        assert!(
            (event.damage - expected).abs() < 1e-4,
            "{} vs {expected}",
            event.damage
        );
        assert!(event.damage > 3.0 && event.damage < 4.0, "{}", event.damage);
    }
    // Beyond max range (1500u) the pistol cannot hit even a huge target.
    {
        let mut targets = TestTargets::default();
        let id = targets.add(3, origin + Vec3::X * 1800.0, 200.0, 100.0);
        let mut state = builtin_state(8);
        select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        assert!(targets.events_for(id).is_empty(), "out of range must miss");
    }
    // Crowbar: hits at 60u (target sphere surface at 60u), 10 damage club;
    // a target at 66u centre with radius 1 -> surface 65u > 64u misses.
    {
        let mut targets = TestTargets::default();
        let near = targets.add(4, origin + Vec3::X * 70.0, 10.0, 50.0); // surface at 60u
        let far = targets.add(5, origin + Vec3::X * 70.0 + Vec3::Y * 20.0, 3.0, 50.0);
        let mut state = builtin_state(9);
        assert_eq!(state.active_weapon(), Some(WeaponId::Crowbar));
        assert_eq!(state.snapshot().clip, -1, "crowbar has no clip");
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        let events = targets.events_for(near);
        assert_eq!(events.len(), 1);
        assert!((events[0].damage - CROWBAR_DAMAGE).abs() < 1e-4);
        assert_eq!(events[0].damage_type, DamageType::Club);
        assert!(targets.events_for(far).is_empty());
        assert_eq!(state.clip(WeaponId::Crowbar), -1);
        // Swing repeats automatically at the 0.5s rate while held.
        step_for(
            &mut state,
            0.3,
            forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        assert_eq!(targets.damage_events.len(), 1, "crowbar rate gate");
        step_for(
            &mut state,
            0.25,
            forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
        assert_eq!(targets.damage_events.len(), 2, "crowbar second swing");
    }
}

// ---------------------------------------------------------------------------
// Switching / inventory
// ---------------------------------------------------------------------------

#[test]
fn switching_waits_holster_and_draw_delays_and_q_wheel_work() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(10);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    assert_eq!(state.active_weapon(), Some(WeaponId::Crowbar));
    assert_eq!(state.snapshot().slot, 1);

    // Slot 2 -> holster 0.2s, draw 0.3s for the pistol.
    state.take_events();
    assert!(state.select_slot(2));
    let snap = state.snapshot();
    assert!(snap.switching);
    assert_eq!(state.active_weapon(), Some(WeaponId::Crowbar));
    // Firing during switch is ignored.
    state.step(
        0.1,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.snapshot().shots_fired, 0);
    // Holster completes at 0.2s; active changes but draw still blocks fire.
    step_for(
        &mut state,
        0.1,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.active_weapon(), Some(WeaponId::Pistol));
    assert!(state.snapshot().switching);
    step_for(
        &mut state,
        0.29,
        forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.snapshot().shots_fired, 0, "draw delay blocks fire");
    assert!(state.snapshot().switching);
    step_for(
        &mut state,
        0.02,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(!state.snapshot().switching);
    let events = state.take_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, CombatEvent::Holstering { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        CombatEvent::WeaponSwitched {
            from: Some(WeaponId::Crowbar),
            to: WeaponId::Pistol
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        CombatEvent::WeaponDrawn {
            weapon: WeaponId::Pistol
        }
    )));
    // Now firing works.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.snapshot().shots_fired, 1);

    // Q -> last weapon (crowbar).
    assert!(state.last_weapon());
    idle_until_ready(&mut state, &world, &mut targets);
    assert_eq!(state.active_weapon(), Some(WeaponId::Crowbar));
    assert_eq!(state.last_weapon_id(), Some(WeaponId::Pistol));

    // Wheel up cycles crowbar -> pistol, wheel down back to crowbar.
    assert!(state.cycle_weapon(1));
    idle_until_ready(&mut state, &world, &mut targets);
    assert_eq!(state.active_weapon(), Some(WeaponId::Pistol));
    assert!(state.cycle_weapon(-1));
    idle_until_ready(&mut state, &world, &mut targets);
    assert_eq!(state.active_weapon(), Some(WeaponId::Crowbar));
    // Wheel wraps from crowbar backwards to the last owned weapon (the
    // gravity gun in slot 6 with the full HL2 loadout).
    assert!(state.cycle_weapon(-1));
    idle_until_ready(&mut state, &world, &mut targets);
    assert_eq!(state.active_weapon(), Some(WeaponId::GravityGun));
    assert_eq!(state.snapshot().slot, 6);

    // Direct slot 3 -> smg1; selecting unowned fails.
    assert!(state.select_slot(3));
    idle_until_ready(&mut state, &world, &mut targets);
    assert_eq!(state.active_weapon(), Some(WeaponId::Smg1));

    let mut partial = CombatState::with_seed(WeaponCatalog::builtin(), 11);
    assert!(partial.give_weapon(WeaponId::Pistol));
    assert!(!partial.give_weapon(WeaponId::Pistol));
    assert_eq!(partial.active_weapon(), Some(WeaponId::Pistol));
    assert!(!partial.select_weapon(WeaponId::Shotgun));
    assert!(!partial.select_slot(9));
    assert!(!partial.cycle_weapon(1));
}

#[test]
fn switching_cancels_reload_and_keeps_clip_ammo() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(12);
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    step_for(
        &mut state,
        0.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(state.trigger_reload());
    step_for(
        &mut state,
        0.3,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    state.take_events();
    assert!(state.select_slot(3));
    let events = state.take_events();
    assert!(events.iter().any(|e| matches!(
        e,
        CombatEvent::ReloadCancelled {
            weapon: WeaponId::Pistol
        }
    )));
    assert!(!state.snapshot().reloading);
    // No ammo moved because the reload never completed.
    assert_eq!(state.clip(WeaponId::Pistol), 17);
    assert_eq!(state.reserve(AmmoType::Pistol), 150);
}

// ---------------------------------------------------------------------------
// Shotgun pellets / alt fire / SMG grenade
// ---------------------------------------------------------------------------

#[test]
fn shotgun_primary_and_double_barrel_alt_fire_pellets_and_ammo() {
    let world = NoWorld;
    let origin = Vec3::new(0.0, 0.0, 64.0);
    let mut targets = TestTargets::default();
    // Radius 80 at 120u comfortably contains the 5-degree cone.
    let id = targets.add(1, origin + Vec3::X * 120.0, 80.0, 1000.0);
    let mut state = builtin_state(13);
    select_and_settle(&mut state, WeaponId::Shotgun, &world, &mut targets);
    assert_eq!(state.clip(WeaponId::Shotgun), 6);
    // Primary: 7 pellets x 8 damage = 56.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 5);
    assert_eq!(
        targets.events_for(id).len(),
        SHOTGUN_PELLETS_PRIMARY as usize
    );
    assert!(
        (targets.health(id) - (1000.0 - 56.0)).abs() < 1e-3,
        "hp {}",
        targets.health(id)
    );
    assert!(
        targets
            .damage_events
            .iter()
            .all(|e| e.damage_type == DamageType::Buckshot)
    );
    // Pump gate: alt fire immediately (cooldown) does nothing.
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, false, true),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 5);
    // Wait out pump, then RMB double-barrel: 12 pellets, 2 shells.
    step_for(
        &mut state,
        0.8,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    targets.damage_events.clear();
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, false, true),
        &world,
        &mut targets,
    );
    assert_eq!(state.clip(WeaponId::Shotgun), 3);
    assert_eq!(
        targets.events_for(id).len(),
        SHOTGUN_PELLETS_SECONDARY as usize
    );
    assert!(
        (targets.health(id) - (944.0 - 96.0)).abs() < 1e-3,
        "hp {}",
        targets.health(id)
    );
    let alt_recoil = state.snapshot().view_punch[0];
    assert!(
        alt_recoil >= 4.0,
        "double-barrel kicks harder: {alt_recoil}"
    );

    // Alt fire with only one shell left -> dry fire, no shell consumed.
    let mut poor = CombatState::with_seed(WeaponCatalog::builtin(), 14);
    poor.give_weapon(WeaponId::Shotgun);
    select_and_settle(&mut poor, WeaponId::Shotgun, &NoWorld, &mut targets);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    // one shell: 6 -> fire 5 times to leave 1 (test alt dry; direct clip not mutable).
    for _ in 0..5 {
        poor.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &NoWorld,
            &mut targets,
        );
        step_for(
            &mut poor,
            0.8,
            FrameInput::new(origin, Vec3::X),
            &NoWorld,
            &mut targets,
        );
    }
    assert_eq!(poor.clip(WeaponId::Shotgun), 1);
    poor.take_events();
    poor.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, false, true),
        &NoWorld,
        &mut targets,
    );
    assert_eq!(poor.clip(WeaponId::Shotgun), 1);
    assert!(
        poor.take_events()
            .iter()
            .any(|e| matches!(e, CombatEvent::DryFire { .. }))
    );
}

#[test]
fn smg_grenade_alt_fire_bounces_and_deals_radius_explosive_damage() {
    // Synthetic CollisionWorld floor at z=0 (big OBB).
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(0.0, 0.0, -50.0),
        Vec3::new(2000.0, 2000.0, 50.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(1),
    ));
    world.finalize();

    let mut targets = TestTargets::default();
    let origin = Vec3::new(0.0, 0.0, 64.0);
    let mut state = builtin_state(15);
    select_and_settle(&mut state, WeaponId::Smg1, &world, &mut targets);
    assert_eq!(state.reserve(AmmoType::Smg1Grenade), 3);

    // Bounce-only throw: aim down into the floor, no targets.
    let down = Vec3::new(1.0, 0.0, -1.5).normalize();
    let mut bounce_targets = TestTargets::default();
    state.take_events();
    state.step(
        1.0 / 120.0,
        &forward_input(origin, down, false, true),
        &world,
        &mut bounce_targets,
    );
    assert_eq!(state.reserve(AmmoType::Smg1Grenade), 2);
    assert_eq!(
        state.clip(WeaponId::Smg1),
        45,
        "grenade uses secondary ammo, not clip"
    );
    let events = state.take_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, CombatEvent::GrenadeThrown { .. }))
    );
    // RMB held does not auto-repeat (semi-auto alt).
    let mut saw_bounce = false;
    let mut saw_explosion = false;
    for _ in 0..300 {
        state.step(
            1.0 / 120.0,
            &forward_input(origin, down, false, true),
            &world,
            &mut bounce_targets,
        );
        for event in state.take_events() {
            match event {
                CombatEvent::GrenadeBounced { .. } => saw_bounce = true,
                CombatEvent::GrenadeExploded {
                    targets_hit,
                    total_damage,
                    ..
                } => {
                    assert_eq!(targets_hit, 0);
                    assert_eq!(total_damage, 0.0);
                    saw_explosion = true;
                }
                _ => {}
            }
        }
        if saw_explosion {
            break;
        }
    }
    assert!(saw_bounce, "grenade must bounce off the floor");
    assert!(saw_explosion, "grenade must explode when the fuse runs out");
    assert!(state.grenades().is_empty());
    assert_eq!(
        state.reserve(AmmoType::Smg1Grenade),
        2,
        "one grenade only per press"
    );

    // Direct-hit explosion with nearby targets: contact with target A
    // triggers the blast; B takes falloff damage; C is outside the radius.
    // Use a fresh state so the earlier bounce grenade does not interfere.
    let mut state = builtin_state(16);
    select_and_settle(&mut state, WeaponId::Smg1, &world, &mut targets);
    let dir = Vec3::new(1.0, 0.0, -0.08).normalize();
    let a = targets.add(10, Vec3::new(200.0, 0.0, 37.0), 8.0, 500.0);
    let b = targets.add(11, Vec3::new(250.0, 0.0, 37.0), 8.0, 500.0);
    let c = targets.add(12, Vec3::new(600.0, 0.0, 37.0), 8.0, 500.0);
    let mut exploded = false;
    for _ in 0..120 {
        state.step(
            0.02,
            &forward_input(origin, dir, false, true),
            &world,
            &mut targets,
        );
        let events = state.take_events();
        for event in events {
            if let CombatEvent::GrenadeExploded {
                radius,
                targets_hit,
                total_damage,
                ..
            } = event
            {
                assert_eq!(radius, SMG1_GRENADE_RADIUS);
                assert!(targets_hit >= 2, "A and B should be hit, got {targets_hit}");
                assert!(total_damage > 100.0);
                exploded = true;
            }
        }
        if exploded {
            break;
        }
    }
    assert!(exploded, "grenade must explode on target contact");
    let a_events = targets.events_for(a);
    let b_events = targets.events_for(b);
    assert!(!a_events.is_empty());
    assert!(!b_events.is_empty());
    assert!(a_events[0].explosive && a_events[0].damage_type == DamageType::Explosive);
    assert!(
        b_events[0].damage > 0.0 && b_events[0].damage < a_events[0].damage,
        "blast falloff: B {} must be < A {}",
        b_events[0].damage,
        a_events[0].damage
    );
    assert!(
        targets.events_for(c).is_empty(),
        "C is outside blast radius"
    );
    assert!(state.snapshot().hit_marker > 0.0);
    assert!(state.snapshot().kills == 0);
}

// ---------------------------------------------------------------------------
// World traces: real CollisionWorld + HL2 map
// ---------------------------------------------------------------------------

#[test]
fn hitscan_hits_collision_world_obstacle_and_target_occlusion() {
    // Real CollisionWorld with a prop OBB wall centred at x=200
    // (west face at x=192), y +/-64, z -14..114.
    let mut world = CollisionWorld::empty();
    assert!(world.add_collision_obb(
        Vec3::new(200.0, 0.0, 50.0),
        Vec3::new(8.0, 64.0, 64.0),
        Mat3::IDENTITY,
        CollisionSource::Prop(9),
    ));
    world.finalize();
    let origin = Vec3::new(0.0, 0.0, 50.0);
    let mut targets = NoTargets;
    let mut state = builtin_state(17);
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    state.take_events();
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    let events = state.take_events();
    let impact = events
        .iter()
        .find_map(|e| match e {
            CombatEvent::Impact {
                surface,
                point,
                normal,
                distance,
                weapon,
                ..
            } => Some((*surface, *point, *normal, *distance, *weapon)),
            _ => None,
        })
        .expect("pistol shot hits wall");
    assert_eq!(impact.0, SurfaceKind::Prop(9));
    assert_eq!(impact.4, WeaponId::Pistol);
    assert!((impact.1.x - 192.0).abs() < 0.1, "point {:?}", impact.1);
    assert!(
        (impact.2 - Vec3::NEG_X).length() < 1e-4,
        "normal {:?}",
        impact.2
    );
    assert!((impact.3 - 192.0).abs() < 0.1, "distance {}", impact.3);
    assert_eq!(
        state.snapshot().hit_marker,
        0.0,
        "world impacts do not set hit marker"
    );
    assert!(
        state
            .last_event()
            .is_some_and(|e| matches!(e, CombatEvent::Impact { .. }))
    );

    // Target in front of the wall (at x=100) is hit instead of the wall;
    // target behind the wall (x=300) is occluded.
    let mut targets = TestTargets::default();
    let front = targets.add(20, Vec3::new(100.0, 0.0, 50.0), 10.0, 100.0);
    let behind = targets.add(21, Vec3::new(300.0, 0.0, 50.0), 10.0, 100.0);
    let mut state = builtin_state(18);
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    for _ in 0..2 {
        step_for(
            &mut state,
            0.2,
            FrameInput::new(origin, Vec3::X),
            &world,
            &mut targets,
        );
        state.step(
            1.0 / 120.0,
            &forward_input(origin, Vec3::X, true, false),
            &world,
            &mut targets,
        );
    }
    assert_eq!(targets.events_for(front).len(), 2);
    assert!(
        targets.events_for(behind).is_empty(),
        "wall must occlude target"
    );
}

/// HL2_DIR-gated: load real shipped weapon scripts through the content
/// loader (VPK/loose) and verify the roster merged, then fire against the
/// real `d1_trainstation_01` collision world.
#[test]
fn hl2_weapon_scripts_and_map_collision_hitscan() {
    let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
        println!("SKIP: HL2_DIR unset");
        return;
    };
    let content = std::path::PathBuf::from(hl2_dir);
    let catalog = WeaponCatalog::load_from_content(&content);
    let report = catalog.report();
    println!("{}", catalog.log_line());
    assert!(report.manifest_found, "weapon_manifest.txt must be found");
    assert!(
        report.scripts_parsed >= 18,
        "parsed {} scripts",
        report.scripts_parsed
    );
    assert_eq!(
        report.scripts_failed, 0,
        "failures: {:?}",
        report.failed_files
    );
    assert_eq!(report.roster_from_scripts, WeaponId::COUNT);
    assert_eq!(report.roster_fallback, 0);
    let crowbar = catalog.def(WeaponId::Crowbar);
    assert_eq!(crowbar.provenance, ScriptProvenance::ShippedScript);
    assert_eq!(crowbar.clip_size, -1);
    assert_eq!(crowbar.primary_ammo, None);
    let pistol = catalog.def(WeaponId::Pistol);
    assert_eq!(pistol.clip_size, 18);
    assert_eq!(pistol.primary_ammo, Some(AmmoType::Pistol));
    assert_eq!(pistol.printname.as_deref(), Some("#HL2_Pistol"));
    assert_eq!(
        pistol.viewmodel.as_deref(),
        Some("models/weapons/v_pistol.mdl")
    );
    let smg = catalog.def(WeaponId::Smg1);
    assert_eq!(smg.clip_size, 45);
    assert_eq!(smg.primary_ammo, Some(AmmoType::Smg1));
    assert_eq!(smg.secondary_ammo, Some(AmmoType::Smg1Grenade));
    let shotgun = catalog.def(WeaponId::Shotgun);
    assert_eq!(shotgun.clip_size, 6);
    assert_eq!(shotgun.primary_ammo, Some(AmmoType::Buckshot));
    assert!(
        catalog.script("weapon_ar2").is_some(),
        "ar2 script parsed into the extended roster"
    );
    let ar2 = catalog.def(WeaponId::Ar2);
    assert_eq!(ar2.clip_size, 30);
    assert_eq!(ar2.primary_ammo, Some(AmmoType::Ar2));
    assert_eq!(ar2.secondary_ammo, Some(AmmoType::Ar2AltFire));
    assert_eq!(
        ar2.viewmodel.as_deref(),
        Some("models/weapons/v_irifle.mdl")
    );
    let rpg = catalog.def(WeaponId::Rpg);
    assert_eq!(rpg.clip_size, 1, "RPG tube keeps its built-in 1-round clip");
    assert_eq!(rpg.primary_ammo, Some(AmmoType::Rpg));
    let frag = catalog.def(WeaponId::FragGrenade);
    assert_eq!(frag.clip_size, -1);
    assert_eq!(frag.primary_ammo, Some(AmmoType::Grenade));
    let gravity = catalog.def(WeaponId::GravityGun);
    assert_eq!(gravity.clip_size, -1);
    assert!(gravity.sound("single_shot").is_some());

    // Real map collision (same code path as the viewer).
    let map_path = content
        .join("hl2")
        .join("maps")
        .join("d1_trainstation_01.bsp");
    let Some(bytes) = std::fs::read(&map_path).ok() else {
        println!("SKIP: {} missing", map_path.display());
        return;
    };
    let world = CollisionWorld::from_bytes(&bytes).expect("trainstation collision builds");
    assert!(world.brush_count() > 100);
    // Eye at the map's info_player_start (+64u standing eye height), scan
    // yaw/pitch until a ray hits real geometry.
    let bsp = asset_bsp::BspFile::parse(&bytes).expect("trainstation BSP parses");
    let entities = bsp.entities().expect("entities parse");
    let start = entities
        .iter()
        .find(|e| e.classname() == Some("info_player_start"))
        .expect("trainstation has info_player_start");
    let eye = Vec3::from(start.origin().expect("start origin")) + Vec3::Z * 64.0;
    let mut shot: Option<(Vec3, Vec3)> = None;
    'scan: for pitch in [0.0f32, 20.0, -20.0, 45.0] {
        for yaw in (0..360).step_by(15) {
            let yaw_r = (yaw as f32).to_radians();
            let pitch_r = pitch.to_radians();
            let dir = Vec3::new(
                pitch_r.cos() * yaw_r.cos(),
                pitch_r.cos() * yaw_r.sin(),
                -pitch_r.sin(),
            );
            if world.trace_ray(eye, eye + dir * PISTOL_RANGE).is_some() {
                shot = Some((eye, dir));
                break 'scan;
            }
        }
    }
    let (eye, dir) = shot.expect("some trace from the scanned radius must hit the map");
    let mut state = CombatState::with_loadout_seed(catalog, 77);
    let mut targets = NoTargets;
    select_and_settle(&mut state, WeaponId::Pistol, &world, &mut targets);
    state.take_events();
    state.step(
        1.0 / 120.0,
        &forward_input(eye, dir, true, false),
        &world,
        &mut targets,
    );
    let events = state.take_events();
    let impact = events
        .iter()
        .find_map(|e| match e {
            CombatEvent::Impact {
                point,
                distance,
                surface,
                ..
            } => Some((*point, *distance, *surface)),
            _ => None,
        })
        .expect("pistol shot into the real map must report an impact");
    assert!(
        impact.1 > 0.0 && impact.1 <= PISTOL_RANGE,
        "distance {}",
        impact.1
    );
    assert!(impact.0.is_finite());
    assert!(
        matches!(
            impact.2,
            SurfaceKind::Brush | SurfaceKind::Terrain | SurfaceKind::Prop(_)
        ),
        "surface {:?}",
        impact.2
    );
    // The reported hit point lies along the (spread-perturbed) pellet ray
    // at the reported distance, and re-tracing from the eye toward the
    // point reproduces the same distance/point on real map geometry.
    let to_hit = impact.0 - eye;
    let hit_dist = to_hit.length();
    assert!(
        (hit_dist - impact.1).abs() < 0.05,
        "point/distance mismatch: {hit_dist} vs {}",
        impact.1
    );
    let hit_dir = to_hit / hit_dist;
    let recheck = world
        .trace_ray(eye, eye + hit_dir * (impact.1 + 16.0))
        .expect("re-trace toward impact must hit");
    assert!(
        (recheck.distance - impact.1).abs() < 0.15,
        "re-trace distance {} vs {}",
        recheck.distance,
        impact.1
    );
}

// ---------------------------------------------------------------------------
// Player vitals / death / respawn / god
// ---------------------------------------------------------------------------

#[test]
fn player_damage_god_death_and_respawn_hooks() {
    let world = NoWorld;
    let mut targets = NoTargets;
    let mut state = builtin_state(19);
    let origin = Vec3::new(0.0, 0.0, 64.0);
    assert!(!state.god());
    assert_eq!(state.snapshot().health, 100.0);
    assert_eq!(state.give_player_armor(100.0), 100.0);
    let dmg = state.apply_player_damage(30.0, DamageType::Bullet);
    assert!(!dmg.killed);
    assert!((state.snapshot().health - 94.0).abs() < 1e-4);
    assert!((state.snapshot().armor - 76.0).abs() < 1e-4);
    // God mode blocks damage entirely.
    state.set_god(true);
    let blocked = state.apply_player_damage(500.0, DamageType::Explosive);
    assert!(blocked.blocked);
    assert_eq!(state.snapshot().health, 94.0);
    assert!(state.snapshot().alive);
    state.set_god(false);

    // Lethal damage: dead, cannot fire, respawns after the hook delay.
    state.take_events();
    let lethal = state.apply_player_damage(500.0, DamageType::Bullet);
    assert!(lethal.killed);
    let snap = state.snapshot();
    assert!(!snap.alive);
    assert_eq!(snap.health, 0.0);
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    assert_eq!(state.snapshot().shots_fired, 0, "dead players cannot fire");
    let events = state.take_events();
    assert!(events.iter().any(|e| matches!(e, CombatEvent::PlayerDied)));
    // Advance 2.5s default respawn delay.
    step_for(
        &mut state,
        2.4,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(!state.snapshot().alive);
    step_for(
        &mut state,
        0.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    let snap = state.snapshot();
    assert!(snap.alive, "auto respawn hook should revive");
    assert_eq!(snap.health, 100.0);
    assert_eq!(snap.armor, 0.0);
    assert!(
        state
            .take_events()
            .iter()
            .any(|e| matches!(e, CombatEvent::PlayerRespawned))
    );

    // With respawn disabled, dead stays dead until manual respawn().
    state.set_respawn_delay(None);
    state.apply_player_damage(1000.0, DamageType::Generic);
    assert!(!state.snapshot().alive);
    step_for(
        &mut state,
        5.0,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(!state.snapshot().alive);
    state.take_events();
    state.respawn();
    assert!(state.snapshot().alive);
    assert_eq!(state.snapshot().health, 100.0);
    assert!(
        state
            .take_events()
            .iter()
            .any(|e| matches!(e, CombatEvent::PlayerRespawned))
    );
    // Respawn while alive is silent.
    state.respawn();
    assert!(state.take_events().is_empty());
}

#[test]
fn giving_ammo_and_refill_respect_caps() {
    let mut state = builtin_state(20);
    let world = NoWorld;
    let mut targets = NoTargets;
    assert_eq!(state.snapshot().clip, -1, "crowbar active initially");
    assert_eq!(state.snapshot().reserve_max, 0);
    assert!(state.select_slot(2));
    idle_until_ready(&mut state, &world, &mut targets);
    let snap = state.snapshot();
    assert_eq!(snap.clip, 18);
    assert_eq!(snap.clip_size, 18);
    assert_eq!(snap.reserve, 150);
    assert_eq!(snap.reserve_max, 150);
    assert_eq!(snap.weapon_name, "Pistol");
    assert_eq!(snap.weapon_classname, "weapon_pistol");
    assert_eq!(snap.slot, 2);
    // Reserve is already full -> give_ammo adds nothing.
    assert_eq!(state.give_ammo(AmmoType::Pistol, 50), 0);
    assert_eq!(state.give_ammo(AmmoType::Smg1Grenade, 10), 0);
    // Empty some reserve indirectly: after a reload the reserve drops.
    let origin = Vec3::new(0.0, 0.0, 64.0);
    state.step(
        1.0 / 120.0,
        &forward_input(origin, Vec3::X, true, false),
        &world,
        &mut targets,
    );
    step_for(
        &mut state,
        0.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert!(state.trigger_reload());
    step_for(
        &mut state,
        1.2,
        FrameInput::new(origin, Vec3::X),
        &world,
        &mut targets,
    );
    assert_eq!(state.reserve(AmmoType::Pistol), 149);
    assert_eq!(state.give_ammo(AmmoType::Pistol, 50), 1);
    assert_eq!(state.give_ammo(AmmoType::Pistol, 1), 0);
    state.refill_all_ammo();
    assert_eq!(state.reserve(AmmoType::Pistol), 150);
    assert_eq!(state.reserve(AmmoType::Smg1), 225);
    assert_eq!(state.reserve(AmmoType::Buckshot), 30);
    assert_eq!(state.reserve(AmmoType::Smg1Grenade), 3);
}
