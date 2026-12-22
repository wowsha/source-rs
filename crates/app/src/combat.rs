//! App-side combat wiring (kept in its own module so parallel app changes
//! stay small). Bridges `engine-combat` to the viewer: script loading,
//! held mouse buttons, number keys / Q / wheel / R, respawn reset and
//! event logging. The HUD and console can read [`AppCombat::snapshot`] and
//! call the public control hooks; NPC runtime can switch from
//! [`AppCombat::update_world`] to [`AppCombat::update`] with a
//! `CombatTargets` registry.

use std::path::Path;

use engine_combat::{
    AmmoType, CombatCarry, CombatEvent, CombatSnapshot, CombatState, CombatTargets,
    FlashlightToggle, FrameInput, SuitInput, SuitStep, WeaponCatalog, WeaponId, WorldTrace,
};
use engine_player::PlayerController;
use engine_world::CollisionWorld;
use glam::Vec3;

/// Load the weapon catalog from content (VPK/loose scripts) or fall back to
/// built-in defaults when no content root is available.
pub fn load_weapon_catalog(content: Option<&Path>) -> WeaponCatalog {
    match content {
        Some(root) => WeaponCatalog::load_from_content(root),
        None => WeaponCatalog::builtin(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct CombatSpawn {
    feet: Vec3,
    pitch_source_deg: f32,
    yaw_deg: f32,
}

/// Per-app combat controller: owns the `CombatState`, input latches and
/// spawn/respawn plumbing.
pub struct AppCombat {
    state: CombatState,
    primary_held: bool,
    secondary_held: bool,
    spawn: Option<CombatSpawn>,
    respawn_pending: bool,
    /// Events mirrored for the audio director (app `audio` module drains
    /// them each frame; bounded so standalone tests cannot grow unbounded).
    sound_events: Vec<CombatEvent>,
    /// Events mirrored for the visual lane (impact decals, explosions,
    /// crossbow bolt visuals). Drained separately from `sound_events` so
    /// audio and visuals both observe every event once.
    visual_events: Vec<CombatEvent>,
}

impl AppCombat {
    /// Build the combat controller. The sandbox default loadout grants all
    /// four basic weapons with full clips and reserve ammo (also when
    /// `give_all` is set, mirroring the `--give-all` testing flag).
    pub fn new(catalog: WeaponCatalog, give_all: bool, god: bool) -> Self {
        let mut state = CombatState::with_loadout(catalog);
        if give_all {
            state.give_all();
            state.refill_all_ammo();
        }
        Self::from_state(state, god)
    }

    /// HL2 Chapter 1 (Point Insertion) campaign-start controller: no
    /// weapons, no reserve ammo, no HEV suit/aux/health HUD, full internal
    /// health/alive bookkeeping. Pickups/scripts can grant weapons and the
    /// suit later.
    pub fn campaign_start(catalog: WeaponCatalog, god: bool) -> Self {
        Self::from_state(CombatState::campaign_start(catalog), god)
    }

    fn from_state(mut state: CombatState, god: bool) -> Self {
        state.set_god(god);
        // Initial WeaponGiven spam is not a gameplay event.
        let _ = state.take_events();
        Self {
            state,
            primary_held: false,
            secondary_held: false,
            spawn: None,
            respawn_pending: false,
            sound_events: Vec::new(),
            visual_events: Vec::new(),
        }
    }

    /// Reset to the HL2 Chapter 1 campaign-start state (no weapons/ammo/HEV
    /// suit/aux) used when a new campaign/Point Insertion session starts.
    pub fn reset_campaign_start(&mut self, god: bool) {
        let catalog = self.state.catalog().clone();
        *self = Self::campaign_start(catalog, god);
    }

    /// Drain combat events mirrored for the audio director (oldest first).
    #[allow(dead_code)] // consumed by the app audio module
    pub fn drain_sound_events(&mut self) -> Vec<CombatEvent> {
        std::mem::take(&mut self.sound_events)
    }

    /// Drain combat events mirrored for the visual lane (oldest first).
    pub fn drain_visual_events(&mut self) -> Vec<CombatEvent> {
        std::mem::take(&mut self.visual_events)
    }

    /// HUD/console snapshot (weapon, clip/reserve, health/armor, spread,
    /// hit marker, last event).
    #[allow(dead_code)] // public hook for HUD / console consumers
    pub fn snapshot(&self) -> CombatSnapshot {
        self.state.snapshot()
    }

    #[allow(dead_code)] // public hook for HUD / console consumers
    pub fn state(&self) -> &CombatState {
        &self.state
    }

    /// Live simulated projectiles (grenades, rockets, energy orbs) for the
    /// dynamic-model render pass.
    #[allow(dead_code)]
    pub fn projectiles(&self) -> &[engine_combat::Grenade] {
        self.state.grenades()
    }

    #[allow(dead_code)] // public hook for HUD / console / tests
    pub fn state_mut(&mut self) -> &mut CombatState {
        &mut self.state
    }

    pub fn set_primary_held(&mut self, held: bool) {
        self.primary_held = held;
    }

    pub fn set_secondary_held(&mut self, held: bool) {
        self.secondary_held = held;
    }

    /// Release both fire buttons (focus loss, Esc, camera mode toggle).
    pub fn clear_inputs(&mut self) {
        self.primary_held = false;
        self.secondary_held = false;
    }

    #[allow(dead_code)] // public hook for HUD / console consumers
    pub fn primary_held(&self) -> bool {
        self.primary_held
    }

    #[allow(dead_code)] // public hook for HUD / console consumers
    pub fn secondary_held(&self) -> bool {
        self.secondary_held
    }

    pub fn request_reload(&mut self) {
        self.state.trigger_reload();
        self.flush_events();
    }

    pub fn select_slot(&mut self, slot: u8) {
        self.state.select_slot(slot);
        self.flush_events();
    }

    #[allow(dead_code)] // public hook for HUD / console consumers
    pub fn select_weapon(&mut self, id: WeaponId) {
        self.state.select_weapon(id);
        self.flush_events();
    }

    pub fn select_last_weapon(&mut self) {
        self.state.last_weapon();
        self.flush_events();
    }

    /// Mouse wheel: `delta > 0` next higher slot, `delta < 0` previous.
    pub fn scroll_weapon(&mut self, delta: i32) {
        self.state.cycle_weapon(delta);
        self.flush_events();
    }

    /// `god` cvar/flag hook.
    #[allow(dead_code)] // public hook for console commands
    pub fn set_god(&mut self, on: bool) {
        self.state.set_god(on);
    }

    #[allow(dead_code)] // public hook for console commands
    pub fn god(&self) -> bool {
        self.state.god()
    }

    /// Console `give all` hook: all weapons, full clips and reserve ammo.
    #[allow(dead_code)] // public hook for console commands
    pub fn give_all_weapons(&mut self) {
        self.state.give_all();
        self.state.refill_all_ammo();
        self.flush_events();
    }

    /// Console `give ammo` hook + ammo-crate dispense.
    pub fn give_ammo(&mut self, ammo: AmmoType, amount: u32) -> u32 {
        let added = self.state.give_ammo(ammo, amount);
        self.flush_events();
        added
    }

    /// Capture persistent combat state (weapons, clips, ammo, health, armor)
    /// for a map transition.
    pub fn export_carry(&self) -> CombatCarry {
        self.state.export_carry()
    }

    /// Restore a carry snapshot after loading the destination map.
    pub fn apply_carry(&mut self, carry: &CombatCarry) {
        self.state.apply_carry(carry);
        self.flush_events();
    }

    /// Apply an item pickup from the interactable world to combat state and
    /// flush any resulting combat events.
    pub fn apply_pickup(
        &mut self,
        kind: engine_interact::PickupKind,
    ) -> Option<engine_interact::PickupOutcome> {
        let outcome = engine_interact::apply_pickup(kind, &mut self.state);
        self.flush_events();
        outcome
    }

    /// Heal the player via station/direct effects, flushing events.
    pub fn heal_player(&mut self, amount: f32) -> f32 {
        let healed = self.state.heal_player(amount);
        self.flush_events();
        healed
    }

    /// Add suit armor via station/direct effects, flushing events.
    pub fn give_player_armor(&mut self, amount: f32) -> f32 {
        let added = self.state.give_player_armor(amount);
        self.flush_events();
        added
    }

    /// Whether the player owns the HEV suit (gates sprint/flashlight/aux HUD).
    #[allow(dead_code)] // public hook for app gameplay / HUD tests
    pub fn has_suit(&self) -> bool {
        self.state.has_suit()
    }

    /// `F` key: toggle the player HEV flashlight (suit-only; drains aux while
    /// on). Events are flushed so the audio director plays the click hook.
    pub fn toggle_flashlight(&mut self) -> FlashlightToggle {
        let result = self.state.toggle_flashlight();
        self.flush_events();
        result
    }

    /// Advance HEV suit devices/aux power one fixed step (sprint drain,
    /// flashlight drain, underwater breather drain, idle recharge). Events
    /// are flushed for audio cues.
    pub fn step_suit(&mut self, dt: f32, input: SuitInput) -> SuitStep {
        let step = self.state.step_suit(dt, input);
        self.flush_events();
        step
    }

    /// Campaign session start: Chapter 1 (index 0) starts without the suit;
    /// later chapters start suit-equipped with full aux.
    pub fn reset_suit_for_campaign(&mut self, chapter_index: usize) {
        self.state.reset_suit_for_campaign(chapter_index);
        self.flush_events();
    }

    /// Debug/console hook to force aux power (clamped, suit-only).
    #[allow(dead_code)] // public hook for console commands/tests
    pub fn set_aux_power(&mut self, value: f32) {
        self.state.set_aux_power(value);
        self.flush_events();
    }

    /// One-line HEV suit status for F2/F4 debug dumps and changelevel logs.
    pub fn suit_log_line(&self) -> String {
        let s = self.state.snapshot();
        format!(
            "suit: equipped={} aux={:.1}/{:.0} flashlight={} sprinting={} underwater={} drain={:.2}/s",
            s.has_suit,
            s.aux_power,
            s.max_aux_power,
            if s.flashlight_on { "on" } else { "off" },
            if s.sprinting { "on" } else { "off" },
            if s.underwater { "on" } else { "off" },
            s.aux_drain_rate,
        )
    }

    /// Remember where the player spawned so a respawn hook can reset the
    /// controller. `pitch_source_deg` uses Source convention (+down).
    pub fn set_spawn(&mut self, feet: Vec3, pitch_source_deg: f32, yaw_deg: f32) {
        self.spawn = Some(CombatSpawn {
            feet,
            pitch_source_deg,
            yaw_deg,
        });
    }

    /// If a respawn event happened since the last call, reset the player
    /// controller to the stored spawn and return true (caller resets its
    /// fixed-step accumulator too).
    pub fn apply_respawn(&mut self, player: &mut PlayerController) -> bool {
        if !self.respawn_pending {
            return false;
        }
        self.respawn_pending = false;
        let Some(spawn) = self.spawn else {
            return false;
        };
        player.state.position = spawn.feet;
        player.state.velocity = Vec3::ZERO;
        player.yaw = spawn.yaw_deg;
        player.pitch = spawn.pitch_source_deg.clamp(-89.0, 89.0);
        player.detach_ladder();
        self.clear_inputs();
        true
    }

    /// Advance combat one frame against any world/target pair (NPC hook).
    pub fn update<W, T>(&mut self, dt: f32, origin: Vec3, forward: Vec3, world: &W, targets: &mut T)
    where
        W: WorldTrace + ?Sized,
        T: CombatTargets + ?Sized,
    {
        let input =
            FrameInput::new(origin, forward).with_fire(self.primary_held, self.secondary_held);
        self.state.step(dt, &input, world, targets);
        self.flush_events();
    }

    /// Convenience wrapper for the current viewer (no NPC targets yet).
    pub fn update_world(&mut self, dt: f32, origin: Vec3, forward: Vec3, world: &CollisionWorld) {
        let mut targets = engine_combat::NoTargets;
        self.update(dt, origin, forward, world, &mut targets);
    }

    fn flush_events(&mut self) {
        for event in self.state.take_events() {
            if matches!(event, CombatEvent::PlayerRespawned) {
                self.respawn_pending = true;
            }
            if self.sound_events.len() >= 128 {
                self.sound_events.remove(0);
            }
            self.sound_events.push(event.clone());
            if self.visual_events.len() >= 256 {
                self.visual_events.remove(0);
            }
            self.visual_events.push(event.clone());
            let description = event.description();
            match event {
                CombatEvent::Impact { .. } => tracing::debug!("combat: {description}"),
                _ => tracing::info!("combat: {description}"),
            }
        }
        // Weapon sound hooks resolved from the shipped weapon scripts (audio
        // runtime hook; no audio is implemented here).
        for sound in self.state.take_sound_events() {
            tracing::info!(
                "combat: sound {} {} = {}",
                sound.weapon.classname(),
                sound.key,
                sound.name
            );
        }
    }

    /// F2 / console-like one-line gameplay status.
    pub fn log_line(&self) -> String {
        let s = self.state.snapshot();
        let (weapon, name) = match (s.weapon, s.weapon_classname.as_str()) {
            (Some(id), class) => (format!("{class}#{}", id.slot()), s.weapon_name.clone()),
            (None, _) => ("none".to_string(), "None".to_string()),
        };
        format!(
            "combat: weapon={} \"{}\" clip={}/{} reserve={}/{} alt_ammo={}/{} health={}/{} armor={}/{} suit={} aux={:.1}/{:.0} flashlight={} sprinting={} underwater={} god={} alive={} reloading={} switching={} scoped={} spread={:.2}deg punch=({:.2},{:.2}) hit_marker={:.2}{} shots={} hits={} kills={} damage={:.1} grenades={} viewmodel={} last=\"{}\"",
            weapon,
            name,
            s.clip,
            s.clip_size,
            s.reserve,
            s.reserve_max,
            s.secondary_reserve,
            s.secondary_max,
            s.health,
            s.max_health,
            s.armor,
            s.max_armor,
            s.has_suit,
            s.aux_power,
            s.max_aux_power,
            if s.flashlight_on { "on" } else { "off" },
            if s.sprinting { "on" } else { "off" },
            if s.underwater { "on" } else { "off" },
            s.god,
            s.alive,
            s.reloading,
            s.switching,
            s.scoped,
            s.crosshair_spread,
            s.view_punch[0],
            s.view_punch[1],
            s.hit_marker,
            if s.hit_marker_kill { " (kill)" } else { "" },
            s.shots_fired,
            s.shots_hit,
            s.kills,
            s.total_damage_dealt,
            s.grenades,
            s.viewmodel.as_deref().unwrap_or("-"),
            s.last_event_text,
        )
    }
}

/// Crosshair is only visible while the player is alive and has a usable
/// selected weapon. Unarmed campaign-start/respawn/vehicle states keep it
/// hidden; picking up a weapon restores it.
pub(crate) fn combat_crosshair_visible(snapshot: &CombatSnapshot) -> bool {
    snapshot.alive && snapshot.weapon.is_some()
}

impl crate::App {
    /// Sync HUD combat fields from the live combat snapshot: health readout
    /// visibility follows HEV suit ownership, weapon/ammo/crosshair are
    /// hidden when no weapon is selected (Chapter 1 start), and suit
    /// armor/aux/flashlight/sprint/underwater rows come from the HEV state.
    pub(crate) fn sync_combat_hud_fields(&mut self) {
        let snapshot = self.combat.snapshot();
        self.ui.hud.health = snapshot.health.max(0.0).round() as i32;
        self.ui.hud.armor = snapshot.armor.max(0.0).round() as i32;
        self.ui.hud.has_suit = snapshot.has_suit;
        self.ui.hud.show_health = snapshot.has_suit;
        self.ui.hud.aux_power = snapshot.aux_power;
        self.ui.hud.flashlight_on = snapshot.flashlight_on;
        self.ui.hud.sprinting = snapshot.sprinting;
        self.ui.hud.underwater = snapshot.underwater;
        if snapshot.weapon.is_some() {
            self.ui.hud.weapon = snapshot.weapon_name.clone();
            self.ui.hud.ammo = snapshot.clip.max(0);
            self.ui.hud.ammo_reserve = if snapshot.clip >= 0 {
                Some(i32::try_from(snapshot.reserve).unwrap_or(i32::MAX))
            } else {
                None
            };
        } else {
            self.ui.hud.weapon.clear();
            self.ui.hud.ammo = 0;
            self.ui.hud.ammo_reserve = None;
        }
        self.ui.hud.crosshair = combat_crosshair_visible(&snapshot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_combat::{NoTargets, SurfaceKind};
    use engine_world::collision::CollisionSource;
    use glam::Mat3;

    fn synthetic_world() -> CollisionWorld {
        let mut world = CollisionWorld::empty();
        assert!(world.add_collision_obb(
            Vec3::new(200.0, 0.0, 50.0),
            Vec3::new(8.0, 64.0, 64.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(9),
        ));
        world.finalize();
        world
    }

    fn step_until_ready(
        combat: &mut AppCombat,
        world: &CollisionWorld,
        origin: Vec3,
        forward: Vec3,
    ) {
        for _ in 0..240 {
            if !combat.snapshot().switching {
                return;
            }
            combat.update_world(1.0 / 120.0, origin, forward, world);
        }
        panic!("switch never finished");
    }

    #[test]
    fn firing_consumes_ammo_and_hits_collision_geometry() {
        let world = synthetic_world();
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let forward = Vec3::X;
        // Default loadout starts on the crowbar; pick the pistol (slot 2).
        combat.select_slot(2);
        step_until_ready(&mut combat, &world, origin, forward);
        let snap = combat.snapshot();
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert_eq!(snap.weapon_name, "Pistol");
        assert_eq!(snap.clip, 18);
        assert_eq!(snap.reserve, 150);
        assert_eq!(snap.health, 100.0);
        assert_eq!(snap.armor, 0.0);

        combat.set_primary_held(true);
        combat.update_world(1.0 / 120.0, origin, forward, &world);
        combat.set_primary_held(false);
        let snap = combat.snapshot();
        assert_eq!(snap.clip, 17, "firing consumes one round");
        assert_eq!(snap.shots_fired, 1);
        assert_eq!(snap.reserve, 150);
        match snap.last_event.as_ref().expect("impact event") {
            CombatEvent::Impact {
                weapon,
                surface,
                point,
                normal,
                distance,
                ..
            } => {
                assert_eq!(*weapon, WeaponId::Pistol);
                assert_eq!(*surface, SurfaceKind::Prop(9));
                assert!((point.x - 192.0).abs() < 0.1, "point {point:?}");
                assert!((normal - Vec3::NEG_X).length() < 1e-4);
                assert!((distance - 192.0).abs() < 0.1);
            }
            other => panic!("expected Impact, got {other:?}"),
        }
        assert!(snap.last_event_text.contains("impact"));
        let line = combat.log_line();
        assert!(line.contains("weapon=weapon_pistol#2"), "{line}");
        assert!(line.contains("clip=17/18"), "{line}");
        assert!(line.contains("health=100/100"), "{line}");
        assert!(line.contains("last=\"impact"), "{line}");
    }

    #[test]
    fn visual_event_queue_mirrors_impact_events_independently_of_sound_events() {
        let world = synthetic_world();
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let forward = Vec3::X;
        combat.select_slot(2);
        step_until_ready(&mut combat, &world, origin, forward);
        let _ = combat.drain_sound_events();
        let _ = combat.drain_visual_events();
        combat.set_primary_held(true);
        combat.update_world(1.0 / 120.0, origin, forward, &world);
        combat.set_primary_held(false);
        let visual = combat.drain_visual_events();
        assert!(
            visual.iter().any(|event| matches!(
                event,
                CombatEvent::Impact {
                    weapon: WeaponId::Pistol,
                    ..
                }
            )),
            "pistol wall hit must be mirrored to the visual event queue: {visual:?}"
        );
        assert!(combat.drain_visual_events().is_empty(), "drained once");
        // Sound events are mirrored independently and are still available.
        assert!(
            combat
                .drain_sound_events()
                .iter()
                .any(|event| matches!(event, CombatEvent::Impact { .. })),
            "audio event queue remains independent of visual draining"
        );
    }

    #[test]
    fn reload_switch_god_and_respawn_hooks_work_through_app_wrapper() {
        let world = synthetic_world();
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let forward = Vec3::X;

        // Switch to SMG1 (slot 3), hold fire for 0.3s: automatic shots.
        combat.select_slot(3);
        step_until_ready(&mut combat, &world, origin, forward);
        assert_eq!(combat.snapshot().weapon, Some(WeaponId::Smg1));
        combat.set_primary_held(true);
        for _ in 0..18 {
            combat.update_world(1.0 / 60.0, origin, forward, &world);
        }
        combat.set_primary_held(false);
        let snap = combat.snapshot();
        assert!(
            snap.shots_fired >= 4,
            "smg burst shots {}",
            snap.shots_fired
        );
        assert_eq!(snap.clip, 45 - snap.shots_fired as i32);
        // World impacts do not count as target hits (no NPC targets here).
        assert_eq!(snap.shots_hit, 0, "world impacts are not target hits");
        assert!(snap.last_event_text.contains("impact"));

        // Reload via R, advance past the 1.6s reload time.
        combat.request_reload();
        assert!(combat.snapshot().reloading);
        for _ in 0..240 {
            combat.update_world(1.0 / 120.0, origin, forward, &world);
            if !combat.snapshot().reloading {
                break;
            }
        }
        let snap = combat.snapshot();
        assert!(!snap.reloading);
        assert_eq!(snap.clip, 45);
        assert!(snap.reserve < 225);

        // Wheel / Q / slot switching still responds (full HL2 roster order:
        // SMG1 -> AR2 -> Shotgun ...).
        combat.scroll_weapon(1);
        step_until_ready(&mut combat, &world, origin, forward);
        assert_eq!(combat.snapshot().weapon, Some(WeaponId::Ar2));
        combat.scroll_weapon(1);
        step_until_ready(&mut combat, &world, origin, forward);
        assert_eq!(combat.snapshot().weapon, Some(WeaponId::Shotgun));
        combat.select_last_weapon();
        step_until_ready(&mut combat, &world, origin, forward);
        assert_eq!(combat.snapshot().weapon, Some(WeaponId::Ar2));

        // God flag blocks damage; turning it off lets lethal damage kill
        // and triggers the respawn reset hook.
        combat.set_god(true);
        let blocked = combat
            .state_mut()
            .apply_player_damage(500.0, engine_combat::DamageType::Bullet);
        assert!(blocked.blocked);
        assert!(combat.snapshot().alive);
        combat.state_mut().take_events();
        combat.set_god(false);
        combat.set_spawn(origin, 5.0, 90.0);
        combat
            .state_mut()
            .apply_player_damage(500.0, engine_combat::DamageType::Bullet);
        // Flush events through a zero-effect update so respawn_pending is set.
        combat.update_world(1.0 / 120.0, origin, forward, &world);
        assert!(!combat.snapshot().alive);
        let mut player = PlayerController::new(Vec3::new(1.0, 2.0, 3.0));
        // Advance 2.5s automatic respawn delay.
        for _ in 0..320 {
            combat.update_world(1.0 / 120.0, origin, forward, &world);
        }
        assert!(combat.snapshot().alive);
        assert_eq!(combat.snapshot().health, 100.0);
        assert!(combat.apply_respawn(&mut player));
        assert_eq!(player.state.position, origin);
        assert_eq!(player.yaw, 90.0);
        assert!((player.pitch - 5.0).abs() < 1e-5);
        assert!(!combat.apply_respawn(&mut player), "respawn applies once");
    }

    #[test]
    fn suit_flashlight_sprint_underwater_gating_logging_and_carry() {
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let snap = combat.snapshot();
        assert!(snap.has_suit);
        assert_eq!(snap.aux_power, engine_combat::MAX_AUX_POWER);
        assert!(!snap.flashlight_on);
        let line = combat.log_line();
        assert!(line.contains("suit=true"), "{line}");
        assert!(line.contains("aux=100.0/100"), "{line}");
        assert!(line.contains("flashlight=off"), "{line}");
        assert!(combat.suit_log_line().contains("equipped=true"));

        // F toggle: on -> event drained for audio, drains aux only.
        assert_eq!(combat.toggle_flashlight(), FlashlightToggle::TurnedOn);
        assert!(combat.snapshot().flashlight_on);
        let events = combat.drain_sound_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CombatEvent::FlashlightToggled { on: true })),
            "flashlight on event queued for audio"
        );
        let armor_before = combat.snapshot().armor;
        for _ in 0..10 {
            combat.step_suit(0.1, SuitInput::default());
        }
        let snap = combat.snapshot();
        assert!(
            (snap.aux_power - (100.0 - 10.0 * 0.1 * engine_combat::FLASHLIGHT_DRAIN_PER_SEC)).abs()
                < 0.05,
            "aux after 1s flashlight {}",
            snap.aux_power
        );
        assert_eq!(snap.armor, armor_before, "aux drain never touches armor");
        assert_eq!(snap.health, 100.0, "aux drain never touches health");

        // Sprint device starts with suit+aux and drains while moving.
        let mut sprint = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let held = SuitInput {
            sprint_held: true,
            moving: true,
            underwater: false,
        };
        let step = sprint.step_suit(0.1, held);
        assert!(step.sprinting);
        assert!(sprint.snapshot().sprinting);
        let _ = sprint.drain_sound_events();
        let aux_before = sprint.snapshot().aux_power;
        for _ in 0..10 {
            sprint.step_suit(0.1, held);
        }
        assert!(
            (aux_before
                - sprint.snapshot().aux_power
                - 10.0 * 0.1 * engine_combat::SPRINT_DRAIN_PER_SEC)
                .abs()
                < 0.05,
            "sprint drain {} -> {}",
            aux_before,
            sprint.snapshot().aux_power
        );

        // Underwater breather drains aux while submerged (suit-only).
        let mut swimmer = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let under = SuitInput {
            sprint_held: false,
            moving: false,
            underwater: true,
        };
        swimmer.step_suit(0.1, under);
        assert!(swimmer.snapshot().underwater);
        let aux_before = swimmer.snapshot().aux_power;
        for _ in 0..10 {
            swimmer.step_suit(0.1, under);
        }
        assert!(
            (aux_before
                - swimmer.snapshot().aux_power
                - 10.0 * 0.1 * engine_combat::BREATHER_DRAIN_PER_SEC)
                .abs()
                < 0.05,
            "breather drain"
        );
        let events = swimmer.drain_sound_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CombatEvent::UnderwaterEntered))
        );

        // Campaign Chapter 1 starts without the suit: no flashlight/sprint/
        // aux; later chapters start suit-equipped with full aux.
        combat.reset_suit_for_campaign(0);
        let snap = combat.snapshot();
        assert!(!snap.has_suit);
        assert_eq!(snap.aux_power, 0.0);
        assert!(!snap.flashlight_on);
        assert_eq!(combat.toggle_flashlight(), FlashlightToggle::Denied);
        let step = combat.step_suit(0.1, held);
        assert!(!step.sprinting);
        assert_eq!(combat.snapshot().aux_power, 0.0);
        assert!(combat.log_line().contains("suit=false"));
        assert!(combat.suit_log_line().contains("equipped=false"));
        combat.reset_suit_for_campaign(1);
        assert!(combat.has_suit());
        assert_eq!(combat.snapshot().aux_power, engine_combat::MAX_AUX_POWER);

        // Suit + aux + flashlight state persist through combat carry.
        combat.set_aux_power(55.0);
        assert_eq!(combat.toggle_flashlight(), FlashlightToggle::TurnedOn);
        let carry = combat.export_carry();
        let mut dest = AppCombat::new(WeaponCatalog::builtin(), true, false);
        dest.apply_carry(&carry);
        let snap = dest.snapshot();
        assert!(snap.has_suit);
        assert!((snap.aux_power - 55.0).abs() < 1e-6);
        assert!(snap.flashlight_on);
        let log = dest.suit_log_line();
        assert!(
            log.contains("aux=55.0/100") && log.contains("flashlight=on"),
            "{log}"
        );
    }

    #[test]
    fn campaign_start_has_no_weapons_no_ammo_no_suit_and_pickups_restore_them() {
        let catalog = WeaponCatalog::builtin();
        let mut combat = AppCombat::campaign_start(catalog.clone(), false);
        let snap = combat.snapshot();
        assert!(snap.weapon.is_none());
        assert!(snap.owned.iter().all(|owned| !owned));
        assert_eq!(snap.clip, -1);
        assert_eq!(snap.reserve, 0);
        assert!(!snap.has_suit);
        assert_eq!(snap.aux_power, 0.0);
        assert_eq!(snap.health, 100.0);
        assert!(snap.alive);
        assert!(combat.log_line().contains("weapon=none"));

        // A weapon pickup grants the weapon, selects it and gives a clip;
        // an ammo pickup adds reserve ammo (no HUD until sync).
        let weapon = engine_interact::apply_pickup(
            engine_interact::PickupKind::Weapon(WeaponId::Pistol),
            combat.state_mut(),
        )
        .expect("pistol pickup");
        assert!(weapon.text.contains("PISTOL"), "{}", weapon.text);
        let snap = combat.snapshot();
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert!(!snap.owned[WeaponId::Crowbar.index()]);
        assert!(snap.clip > 0);
        assert_eq!(snap.reserve, 0, "no reserve ammo until an ammo pickup");
        combat.give_ammo(AmmoType::Pistol, 30);
        assert_eq!(combat.snapshot().reserve, 30);

        // Suit pickup grants the HEV suit + armor + aux (health HUD unlock).
        let suit = combat
            .apply_pickup(engine_interact::PickupKind::Suit)
            .expect("suit pickup");
        assert_eq!(suit.text, "HEV SUIT");
        let snap = combat.snapshot();
        assert!(snap.has_suit);
        assert_eq!(snap.armor, 100.0);
        assert_eq!(snap.aux_power, engine_combat::MAX_AUX_POWER);

        // Carry persists weapons/ammo/suit/aux across chapter transitions.
        combat.set_aux_power(64.0);
        let carry = combat.export_carry();
        assert!(carry.suit_equipped);
        let mut next = AppCombat::campaign_start(catalog, false);
        next.apply_carry(&carry);
        let snap = next.snapshot();
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert_eq!(snap.reserve, 30);
        assert!(snap.has_suit);
        assert!((snap.armor - 100.0).abs() < 1e-4);
        assert!((snap.aux_power - 64.0).abs() < 1e-4);

        // Resetting for a new campaign start clears weapons/ammo/suit/aux.
        next.reset_campaign_start(false);
        let snap = next.snapshot();
        assert!(snap.weapon.is_none());
        assert_eq!(snap.reserve, 0);
        assert!(!snap.has_suit);
        assert_eq!(snap.aux_power, 0.0);
    }

    #[test]
    fn crosshair_visibility_hides_unarmed_and_restores_with_usable_weapon() {
        let catalog = WeaponCatalog::builtin();
        let mut combat = AppCombat::campaign_start(catalog, false);
        assert!(
            !combat_crosshair_visible(&combat.snapshot()),
            "campaign start (no suit/weapon) hides crosshair"
        );

        // Suit alone still has no usable weapon -> crosshair stays hidden.
        combat
            .apply_pickup(engine_interact::PickupKind::Suit)
            .expect("suit pickup");
        assert!(combat.snapshot().has_suit);
        assert!(!combat_crosshair_visible(&combat.snapshot()));

        // Weapon pickup restores crosshair while alive.
        combat
            .apply_pickup(engine_interact::PickupKind::Weapon(WeaponId::Pistol))
            .expect("pistol pickup");
        assert!(combat_crosshair_visible(&combat.snapshot()));

        // Dead players never show a crosshair.
        combat
            .state_mut()
            .apply_player_damage(500.0, engine_combat::DamageType::Bullet);
        assert!(!combat_crosshair_visible(&combat.snapshot()));

        // Respawn with carried weapon restores it; a fresh unarmed respawn
        // keeps it hidden.
        combat.state_mut().respawn();
        assert!(combat_crosshair_visible(&combat.snapshot()));
        let mut unarmed = AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        unarmed.state_mut().respawn();
        assert!(!combat_crosshair_visible(&unarmed.snapshot()));

        // Resetting to campaign start clears the weapon and crosshair.
        combat.reset_campaign_start(false);
        assert!(!combat_crosshair_visible(&combat.snapshot()));

        // Carry round-trip into an empty-inventory destination state keeps
        // suit, weapons, clips and ammo (no pickups needed on the next map).
        let mut source = AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        source
            .apply_pickup(engine_interact::PickupKind::Suit)
            .expect("suit");
        source
            .apply_pickup(engine_interact::PickupKind::Weapon(WeaponId::Pistol))
            .expect("pistol");
        source
            .apply_pickup(engine_interact::PickupKind::Ammo(AmmoType::Pistol, 30))
            .expect("pistol ammo");
        source.set_aux_power(63.0);
        let carry = source.export_carry();
        let mut dest = AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        dest.apply_carry(&carry);
        let snap = dest.snapshot();
        assert!(snap.has_suit);
        assert!((snap.armor - 100.0).abs() < 1e-4);
        assert!((snap.aux_power - 63.0).abs() < 1e-4);
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert_eq!(snap.reserve, 30);
        assert!(snap.owned[WeaponId::Pistol.index()]);
        assert!(combat_crosshair_visible(&snap));
    }

    #[test]
    fn hull_damage_no_targets_typecheck() {
        // Verifies `update` accepts a custom CombatTargets implementation
        // (the NPC merge hook) without app changes.
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, true);
        let mut targets = NoTargets;
        combat.set_primary_held(true);
        combat.update(
            1.0 / 120.0,
            Vec3::ZERO,
            Vec3::X,
            &engine_combat::NoWorld,
            &mut targets,
        );
        assert!(combat.god());
        assert!(combat.snapshot().shots_fired >= 1);
    }
}
