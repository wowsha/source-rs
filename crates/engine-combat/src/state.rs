//! Combat state machine: inventory, fire modes, reload/switch timers,
//! deterministic spread/recoil, world/target traces, grenades and player
//! vitals. Headless and GPU-free; the app advances one instance per frame.

use std::collections::VecDeque;

use glam::{Vec2, Vec3};

use crate::rng::{CombatRng, spread_direction};
use crate::suit::{FlashlightToggle, MAX_AUX_POWER, SuitInput, SuitState, SuitStep};
use crate::trace::{
    CombatTargets, DamageEvent, DamageType, SurfaceKind, TargetHit, TargetId, WorldHit, WorldTrace,
};
use crate::vitals::{DEFAULT_RESPAWN_DELAY, PlayerDamage, PlayerVitals};
use crate::weapon::{
    AmmoType, AttackDef, AttackKind, ProjectileKind, WeaponCatalog, WeaponDef, WeaponId,
};

/// Largest dt consumed per step (a stall clamps instead of teleporting).
pub const MAX_CATCHUP_DT: f32 = 0.1;
/// Cooldown applied after a dry fire (pistol dry refire in the spec).
pub const DRY_FIRE_DELAY: f32 = 0.2;
/// Downward acceleration on thrown grenades (Hammer units / s^2).
pub const GRENADE_GRAVITY: f32 = 600.0;
pub const GRENADE_RESTITUTION: f32 = 0.45;
pub const GRENADE_FRICTION: f32 = 0.65;
/// Legacy cap re-exported for grenade-only consumers.
pub const MAX_GRENADES: usize = 8;
/// Cap on live simulated projectiles (grenades / rockets / energy orbs).
pub const MAX_PROJECTILES: usize = 16;
/// Rocket laser-guidance turn rate (radians per second).
pub const RPG_HOMING_TURN_RATE: f32 = 120.0 * std::f32::consts::PI / 180.0;
/// Hit marker visible duration after a target hit (seconds).
pub const HIT_MARKER_TIME: f32 = 0.25;
/// Hit marker duration for a kill.
pub const KILL_MARKER_TIME: f32 = 0.4;
const MAX_VIEW_PUNCH_PITCH: f32 = 12.0;
const MAX_VIEW_PUNCH_YAW: f32 = 6.0;
const MAX_QUEUED_EVENTS: usize = 128;
const DEFAULT_RECOVERY_DEG_PER_SEC: f32 = 8.0;
/// Timer comparison slack so decimal durations (0.2s holster, 0.5s shell)
/// complete on the expected fixed-step boundary despite f32 drift.
const TIME_EPS: f32 = 1e-5;

/// Per-frame player input fed to [`CombatState::step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameInput {
    /// Shoot origin (player eye position, Hammer units).
    pub origin: Vec3,
    /// Aim direction (unit vector from yaw/pitch; normalized internally).
    pub forward: Vec3,
    /// LMB / IN_ATTACK held state.
    pub fire_primary: bool,
    /// RMB / IN_ATTACK2 held state.
    pub fire_secondary: bool,
}

impl Default for FrameInput {
    fn default() -> Self {
        Self {
            origin: Vec3::ZERO,
            forward: Vec3::X,
            fire_primary: false,
            fire_secondary: false,
        }
    }
}

impl FrameInput {
    pub fn new(origin: Vec3, forward: Vec3) -> Self {
        Self {
            origin,
            forward,
            fire_primary: false,
            fire_secondary: false,
        }
    }

    pub fn with_fire(mut self, primary: bool, secondary: bool) -> Self {
        self.fire_primary = primary;
        self.fire_secondary = secondary;
        self
    }
}

/// One simulated projectile in flight (grenade, rocket or energy orb).
/// Named `Grenade` for backwards compatibility with earlier tests/consumers.
#[derive(Debug, Clone, PartialEq)]
pub struct Grenade {
    pub kind: ProjectileKind,
    pub position: Vec3,
    pub velocity: Vec3,
    /// Fuse (grenades) or remaining lifetime (rockets / orbs) in seconds.
    pub fuse_remaining: f32,
    pub blast_radius: f32,
    pub blast_damage: f32,
    /// Extra damage applied to the directly struck target (rockets).
    pub direct_damage: f32,
    pub weapon: WeaponId,
    pub bounces: u32,
    /// True when the rocket is following the player's laser designator.
    pub guided: bool,
    /// Seconds since launch.
    pub age: f32,
}

/// A sound hook queued by a weapon action (resolved from the shipped
/// `scripts/weapon_*.txt` SoundData or absent when scripts are unavailable).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeaponSound {
    pub weapon: WeaponId,
    pub key: String,
    pub name: String,
}

/// Events emitted by combat. The app drains them with
/// [`CombatState::take_events`]; `snapshot().last_event` retains the latest.
#[derive(Debug, Clone, PartialEq)]
pub enum CombatEvent {
    Fired {
        weapon: WeaponId,
        secondary: bool,
        pellets: u32,
        origin: Vec3,
        direction: Vec3,
        clip_after: i32,
        reserve_after: u32,
        secondary_reserve_after: u32,
    },
    DryFire {
        weapon: WeaponId,
    },
    Impact {
        weapon: WeaponId,
        secondary: bool,
        point: Vec3,
        normal: Vec3,
        surface: SurfaceKind,
        distance: f32,
    },
    TargetHit {
        weapon: WeaponId,
        secondary: bool,
        target: TargetId,
        damage: f32,
        damage_dealt: f32,
        killed: bool,
        point: Vec3,
        normal: Vec3,
        direction: Vec3,
        distance: f32,
        /// True for radial explosion damage.
        explosive: bool,
    },
    ReloadStarted {
        weapon: WeaponId,
        shell_style: bool,
    },
    ShellInserted {
        weapon: WeaponId,
        clip: i32,
    },
    Reloaded {
        weapon: WeaponId,
    },
    ReloadCancelled {
        weapon: WeaponId,
    },
    Holstering {
        weapon: WeaponId,
        next: WeaponId,
    },
    WeaponSwitched {
        from: Option<WeaponId>,
        to: WeaponId,
    },
    WeaponDrawn {
        weapon: WeaponId,
    },
    WeaponGiven {
        weapon: WeaponId,
    },
    AmmoGiven {
        ammo: AmmoType,
        amount: u32,
        total: u32,
    },
    GrenadeThrown {
        weapon: WeaponId,
        position: Vec3,
        velocity: Vec3,
    },
    /// Launched rocket / energy orb projectile.
    ProjectileFired {
        weapon: WeaponId,
        kind: ProjectileKind,
        secondary: bool,
        position: Vec3,
        velocity: Vec3,
    },
    GrenadeBounced {
        position: Vec3,
        normal: Vec3,
    },
    GrenadeExploded {
        position: Vec3,
        radius: f32,
        targets_hit: u32,
        total_damage: f32,
        kind: ProjectileKind,
    },
    /// Crossbow scope toggled on/off.
    ScopeToggled {
        weapon: WeaponId,
        scoped: bool,
    },
    /// Gravity gun pulse hook for the physics runtime.
    PhysicsGunPulse {
        secondary: bool,
        origin: Vec3,
        direction: Vec3,
        range: f32,
    },
    PlayerDamaged {
        amount: f32,
        health_after: f32,
        armor_after: f32,
        killed: bool,
        damage_type: DamageType,
    },
    PlayerDied,
    PlayerRespawned,
    /// HEV suit flashlight toggled on/off (including auto-off at empty aux).
    FlashlightToggled {
        on: bool,
    },
    /// Sprint device started (HL2 `HL2Player.SprintStart` hook).
    SprintStarted,
    /// Sprint request denied because aux was below the start threshold.
    SprintDenied,
    /// Player/camera entered an underwater volume.
    UnderwaterEntered,
    /// Player/camera left an underwater volume.
    UnderwaterLeft,
    /// Suit breather ran aux dry while submerged.
    BreatherDepleted,
}

impl CombatEvent {
    /// Human-readable one-liner for F2/console-like logs and HUD text.
    pub fn description(&self) -> String {
        match self {
            CombatEvent::Fired {
                weapon,
                secondary,
                pellets,
                clip_after,
                reserve_after,
                secondary_reserve_after,
                ..
            } => {
                let mode = if *secondary { "alt" } else { "primary" };
                format!(
                    "fired {} {mode} ({pellets} pellets) clip={} reserve={} alt_reserve={}",
                    weapon.classname(),
                    clip_after,
                    reserve_after,
                    secondary_reserve_after
                )
            }
            CombatEvent::DryFire { weapon } => format!("{} dry fire (empty)", weapon.classname()),
            CombatEvent::Impact {
                weapon,
                point,
                normal,
                surface,
                distance,
                ..
            } => format!(
                "impact {} {} at ({:.1},{:.1},{:.1}) n=({:.2},{:.2},{:.2}) d={:.1}",
                weapon.classname(),
                surface.label(),
                point.x,
                point.y,
                point.z,
                normal.x,
                normal.y,
                normal.z,
                distance
            ),
            CombatEvent::TargetHit {
                weapon,
                target,
                damage,
                damage_dealt,
                killed,
                point,
                distance,
                ..
            } => format!(
                "hit target {} with {} for {:.1} (dealt {:.1}, killed={}, d={:.1}) at ({:.1},{:.1},{:.1})",
                target.0,
                weapon.classname(),
                damage,
                damage_dealt,
                killed,
                distance,
                point.x,
                point.y,
                point.z
            ),
            CombatEvent::ReloadStarted {
                weapon,
                shell_style,
            } => format!(
                "reload started {} ({})",
                weapon.classname(),
                if *shell_style { "shell" } else { "clip" }
            ),
            CombatEvent::ShellInserted { weapon, clip } => {
                format!("{} shell inserted clip={}", weapon.classname(), clip)
            }
            CombatEvent::Reloaded { weapon } => format!("reload finished {}", weapon.classname()),
            CombatEvent::ReloadCancelled { weapon } => {
                format!("reload cancelled {}", weapon.classname())
            }
            CombatEvent::Holstering { weapon, next } => {
                format!("holstering {} -> {}", weapon.classname(), next.classname())
            }
            CombatEvent::WeaponSwitched { from, to } => format!(
                "switched {} -> {}",
                from.map(WeaponId::classname).unwrap_or("none"),
                to.classname()
            ),
            CombatEvent::WeaponDrawn { weapon } => format!("drawn {}", weapon.classname()),
            CombatEvent::WeaponGiven { weapon } => format!("given {}", weapon.classname()),
            CombatEvent::AmmoGiven {
                ammo,
                amount,
                total,
            } => {
                format!("ammo {} +{} total={}", ammo.script_name(), amount, total)
            }
            CombatEvent::GrenadeThrown {
                weapon,
                position,
                velocity,
            } => format!(
                "{} grenade thrown from ({:.1},{:.1},{:.1}) vel=({:.0},{:.0},{:.0})",
                weapon.classname(),
                position.x,
                position.y,
                position.z,
                velocity.x,
                velocity.y,
                velocity.z
            ),
            CombatEvent::ProjectileFired {
                weapon,
                kind,
                secondary,
                position,
                velocity,
            } => format!(
                "{} {} launched ({}) from ({:.1},{:.1},{:.1}) vel=({:.0},{:.0},{:.0})",
                weapon.classname(),
                kind.label(),
                if *secondary { "alt" } else { "primary" },
                position.x,
                position.y,
                position.z,
                velocity.x,
                velocity.y,
                velocity.z
            ),
            CombatEvent::GrenadeBounced { position, normal } => format!(
                "grenade bounced at ({:.1},{:.1},{:.1}) n=({:.2},{:.2},{:.2})",
                position.x, position.y, position.z, normal.x, normal.y, normal.z
            ),
            CombatEvent::GrenadeExploded {
                position,
                radius,
                targets_hit,
                total_damage,
                kind,
            } => format!(
                "{} exploded at ({:.1},{:.1},{:.1}) r={:.0} targets_hit={} total_damage={:.1}",
                kind.label(),
                position.x,
                position.y,
                position.z,
                radius,
                targets_hit,
                total_damage
            ),
            CombatEvent::ScopeToggled { weapon, scoped } => format!(
                "{} scope {}",
                weapon.classname(),
                if *scoped { "on" } else { "off" }
            ),
            CombatEvent::PhysicsGunPulse {
                secondary,
                origin,
                direction,
                range,
            } => format!(
                "gravity gun {} pulse from ({:.1},{:.1},{:.1}) dir=({:.2},{:.2},{:.2}) range={:.0}",
                if *secondary { "alt" } else { "primary" },
                origin.x,
                origin.y,
                origin.z,
                direction.x,
                direction.y,
                direction.z,
                range
            ),
            CombatEvent::PlayerDamaged {
                amount,
                health_after,
                armor_after,
                killed,
                damage_type,
            } => format!(
                "player took {:.1} {} damage -> health {:.1} armor {:.1} killed={}",
                amount,
                damage_type.label(),
                health_after,
                armor_after,
                killed
            ),
            CombatEvent::PlayerDied => "player died".to_string(),
            CombatEvent::PlayerRespawned => "player respawned".to_string(),
            CombatEvent::FlashlightToggled { on } => {
                format!("flashlight {}", if *on { "on" } else { "off" })
            }
            CombatEvent::SprintStarted => "suit sprint started".to_string(),
            CombatEvent::SprintDenied => "suit sprint denied (low aux)".to_string(),
            CombatEvent::UnderwaterEntered => "underwater entered".to_string(),
            CombatEvent::UnderwaterLeft => "underwater left".to_string(),
            CombatEvent::BreatherDepleted => "suit breather depleted".to_string(),
        }
    }
}

/// Persistent player loadout + vitals carried across map transitions
/// (`trigger_changelevel`). Produced by [`CombatState::export_carry`] and
/// restored with [`CombatState::apply_carry`]; transient action state
/// (reload, switching, grenades, view punch, hit marker) is reset.
#[derive(Debug, Clone, PartialEq)]
pub struct CombatCarry {
    pub owned: [bool; WeaponId::COUNT],
    pub clips: [i32; WeaponId::COUNT],
    /// Reserve ammo indexed by [`AmmoType::index`].
    pub ammo: [u32; AmmoType::COUNT],
    pub active: Option<WeaponId>,
    pub last: Option<WeaponId>,
    pub health: f32,
    pub armor: f32,
    pub alive: bool,
    pub god: bool,
    /// HEV suit ownership (granted by `item_suit`).
    pub suit_equipped: bool,
    /// Auxiliary power `0..=100` (separate from armor/battery).
    pub aux_power: f32,
    /// Flashlight toggle state.
    pub flashlight_on: bool,
}

/// HUD/gameplay snapshot (public API for the UI, console and tests).
#[derive(Debug, Clone, PartialEq)]
pub struct CombatSnapshot {
    pub time: f32,
    pub health: f32,
    pub max_health: f32,
    pub armor: f32,
    pub max_armor: f32,
    pub alive: bool,
    pub god: bool,
    /// HEV suit ownership (controls sprint/flashlight/aux HUD).
    pub has_suit: bool,
    /// Auxiliary power resource `0..=MAX_AUX_POWER` (independent of armor).
    pub aux_power: f32,
    pub max_aux_power: f32,
    /// Flashlight toggle state.
    pub flashlight_on: bool,
    /// Sprint device currently active (Shift held with suit + aux).
    pub sprinting: bool,
    /// Camera/player currently submerged (breather device active with suit).
    pub underwater: bool,
    /// Current aux drain rate in percent/second (diagnostics/HUD).
    pub aux_drain_rate: f32,
    pub weapon: Option<WeaponId>,
    pub weapon_name: String,
    pub weapon_classname: String,
    pub slot: u8,
    /// Rounds in the active clip; `-1` for clip-less weapons (crowbar).
    pub clip: i32,
    /// Maximum clip size from the definition; `-1` for melee.
    pub clip_size: i32,
    pub reserve: u32,
    pub reserve_max: u32,
    /// SMG1 grenade reserve.
    pub secondary_reserve: u32,
    pub secondary_max: u32,
    pub reloading: bool,
    pub reload_fraction: f32,
    pub reload_time_remaining: f32,
    pub switching: bool,
    pub switch_time_remaining: f32,
    /// Current accuracy cone half-angle in degrees (HUD crosshair spread).
    pub crosshair_spread: f32,
    /// Accumulated view punch: `[pitch_up_deg, yaw_right_deg]`.
    pub view_punch: [f32; 2],
    /// Seconds remaining on the hit marker (0 = hidden).
    pub hit_marker: f32,
    pub hit_marker_kill: bool,
    pub last_event: Option<CombatEvent>,
    pub last_event_text: String,
    /// Trigger pulls / swings / grenade throws.
    pub shots_fired: u32,
    /// Attacks that hit at least one target (world impacts excluded).
    pub shots_hit: u32,
    pub kills: u32,
    pub total_damage_dealt: f32,
    pub grenades: usize,
    pub owned: [bool; WeaponId::COUNT],
    pub last_weapon: Option<WeaponId>,
    /// Crossbow scope currently engaged.
    pub scoped: bool,
    /// Last weapon sound script entry emitted (hook for the audio runtime).
    pub last_sound: Option<String>,
    /// Active viewmodel path from the weapon definition (if any).
    pub viewmodel: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
struct WeaponRuntime {
    owned: bool,
    /// Rounds in the clip (`-1` for clip-less weapons).
    clip: i32,
    primary_cd: f32,
    secondary_cd: f32,
    accuracy_penalty: f32,
}

impl Default for WeaponRuntime {
    fn default() -> Self {
        Self {
            owned: false,
            clip: -1,
            primary_cd: 0.0,
            secondary_cd: 0.0,
            accuracy_penalty: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ReloadState {
    weapon: WeaponId,
    remaining: f32,
    total: f32,
    shell_style: bool,
    shell_time: f32,
}

impl ReloadState {
    fn fraction(&self) -> f32 {
        if self.total <= 0.0 {
            0.0
        } else {
            (1.0 - self.remaining / self.total).clamp(0.0, 1.0)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum SwitchPhase {
    Ready,
    Holstering {
        target: WeaponId,
        remaining: f32,
        total: f32,
    },
    Drawing {
        remaining: f32,
        total: f32,
    },
}

impl SwitchPhase {
    fn remaining(&self) -> f32 {
        match self {
            SwitchPhase::Ready => 0.0,
            SwitchPhase::Holstering { remaining, .. } | SwitchPhase::Drawing { remaining, .. } => {
                remaining.max(0.0)
            }
        }
    }

    fn is_busy(&self) -> bool {
        !matches!(self, SwitchPhase::Ready)
    }
}

/// Mutable combat state for the local player.
#[derive(Debug, Clone)]
pub struct CombatState {
    catalog: WeaponCatalog,
    slots: [WeaponRuntime; WeaponId::COUNT],
    ammo: [u32; AmmoType::COUNT],
    active: Option<WeaponId>,
    last: Option<WeaponId>,
    switch: SwitchPhase,
    reload: Option<ReloadState>,
    grenades: Vec<Grenade>,
    scoped: bool,
    rng: CombatRng,
    time: f32,
    vitals: PlayerVitals,
    /// HEV suit + auxiliary power state (separate from health/armor/battery).
    suit: SuitState,
    respawn_delay: Option<f32>,
    respawn_timer: Option<f32>,
    /// `[pitch_up_deg, yaw_right_deg]`.
    view_punch: Vec2,
    hit_marker: f32,
    hit_marker_kill: bool,
    prev_primary: bool,
    prev_secondary: bool,
    events: VecDeque<CombatEvent>,
    last_event: Option<CombatEvent>,
    last_event_text: String,
    sound_events: VecDeque<WeaponSound>,
    last_sound: Option<WeaponSound>,
    shots_fired: u32,
    shots_hit: u32,
    kills: u32,
    total_damage_dealt: f32,
}

impl CombatState {
    /// Fresh state with no weapons/ammo (use [`CombatState::give_all`] or
    /// [`CombatState::give_weapon`], or [`CombatState::with_loadout`]).
    pub fn new(catalog: WeaponCatalog) -> Self {
        Self::with_seed(catalog, CombatRng::DEFAULT_SEED)
    }

    pub fn with_seed(catalog: WeaponCatalog, seed: u64) -> Self {
        Self {
            catalog,
            slots: std::array::from_fn(|_| WeaponRuntime::default()),
            ammo: [0; AmmoType::COUNT],
            active: None,
            last: None,
            switch: SwitchPhase::Ready,
            reload: None,
            grenades: Vec::new(),
            scoped: false,
            rng: CombatRng::new(seed),
            time: 0.0,
            vitals: PlayerVitals::new(),
            suit: SuitState::new(),
            respawn_delay: Some(DEFAULT_RESPAWN_DELAY),
            respawn_timer: None,
            view_punch: Vec2::ZERO,
            hit_marker: 0.0,
            hit_marker_kill: false,
            prev_primary: false,
            prev_secondary: false,
            events: VecDeque::new(),
            last_event: None,
            last_event_text: String::new(),
            sound_events: VecDeque::new(),
            last_sound: None,
            shots_fired: 0,
            shots_hit: 0,
            kills: 0,
            total_damage_dealt: 0.0,
        }
    }

    /// State pre-loaded with the full HL2 roster, full clips and full
    /// reserve ammo (the sandbox/default loadout).
    pub fn with_loadout(catalog: WeaponCatalog) -> Self {
        let mut state = Self::new(catalog);
        state.give_all();
        // Sandbox/default loadout is suit-equipped (campaign Chapter 1
        // explicitly resets the suit off when a session starts).
        state.suit.grant_suit();
        state
    }

    /// HL2 Chapter 1 (Point Insertion) campaign-start state: no weapons, no
    /// reserve ammo, no HEV suit/auxiliary power and no armor, while keeping
    /// full internal health/alive bookkeeping so pickups and scripts work.
    /// Pickups (`weapon_*`, `item_suit`) grant gear later.
    pub fn campaign_start(catalog: WeaponCatalog) -> Self {
        let state = Self::new(catalog);
        debug_assert!(!state.has_suit());
        state
    }

    pub fn with_loadout_seed(catalog: WeaponCatalog, seed: u64) -> Self {
        let mut state = Self::with_seed(catalog, seed);
        state.give_all();
        state.suit.grant_suit();
        state
    }

    pub fn catalog(&self) -> &WeaponCatalog {
        &self.catalog
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.rng = CombatRng::new(seed);
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    // ---- Inventory / ammo ------------------------------------------------

    pub fn has_weapon(&self, id: WeaponId) -> bool {
        self.slots[id.index()].owned
    }

    pub fn owned(&self) -> [bool; WeaponId::COUNT] {
        std::array::from_fn(|i| self.slots[i].owned)
    }

    pub fn active_weapon(&self) -> Option<WeaponId> {
        self.active
    }

    pub fn last_weapon_id(&self) -> Option<WeaponId> {
        self.last
    }

    pub fn clip(&self, id: WeaponId) -> i32 {
        self.slots[id.index()].clip
    }

    pub fn reserve(&self, ammo: AmmoType) -> u32 {
        self.ammo[ammo.index()]
    }

    /// Grant a weapon (with a full default clip) if not already owned.
    /// Returns true when it was newly added.
    pub fn give_weapon(&mut self, id: WeaponId) -> bool {
        let idx = id.index();
        if self.slots[idx].owned {
            return false;
        }
        self.slots[idx].owned = true;
        let def = self.catalog.def(id).clone();
        self.slots[idx].clip = if def.clip_size >= 0 {
            def.default_clip.clamp(0, def.clip_size)
        } else {
            -1
        };
        // Clip-less pool weapons (frag grenade) start with their default
        // grant of reserve ammo (e.g. one grenade).
        if def.clip_size < 0
            && let Some(ammo) = def.primary_ammo
            && def.default_clip > 0
        {
            let idx = ammo.index();
            let grant = def.default_clip as u32;
            self.ammo[idx] = self.ammo[idx].max(grant.min(ammo.max_reserve()));
        }
        if self.active.is_none() {
            self.active = Some(id);
            self.last = None;
            self.switch = SwitchPhase::Ready;
        }
        self.emit(CombatEvent::WeaponGiven { weapon: id });
        true
    }

    /// Grant the entire HL2 roster with full clips and maximum reserve
    /// ammo (sandbox / `give all`).
    pub fn give_all(&mut self) {
        for id in WeaponId::ALL {
            if !self.slots[id.index()].owned {
                self.give_weapon(id);
            }
            let def = self.catalog.def(id).clone();
            if def.clip_size >= 0 {
                self.slots[id.index()].clip = def.max_clip() as i32;
            }
            self.slots[id.index()].accuracy_penalty = 0.0;
            if let Some(ammo) = def.primary_ammo {
                self.ammo[ammo.index()] = ammo.max_reserve();
            }
            if let Some(ammo) = def.secondary_ammo {
                self.ammo[ammo.index()] = ammo.max_reserve();
            }
        }
    }

    /// Add reserve ammo up to the type's cap; returns the amount added.
    pub fn give_ammo(&mut self, ammo: AmmoType, amount: u32) -> u32 {
        if amount == 0 {
            return 0;
        }
        let max = ammo.max_reserve();
        let idx = ammo.index();
        let before = self.ammo[idx];
        self.ammo[idx] = (before + amount).min(max);
        let added = self.ammo[idx] - before;
        if added > 0 {
            self.emit(CombatEvent::AmmoGiven {
                ammo,
                amount: added,
                total: self.ammo[idx],
            });
        }
        added
    }

    /// Refill every owned weapon's clip and all reserve ammo pools.
    pub fn refill_all_ammo(&mut self) {
        for id in WeaponId::ALL {
            let def = self.catalog.def(id).clone();
            if def.clip_size >= 0 && self.slots[id.index()].owned {
                self.slots[id.index()].clip = def.max_clip() as i32;
            } else if def.clip_size < 0 {
                self.slots[id.index()].clip = -1;
            }
        }
        for ammo in AmmoType::ALL {
            self.ammo[ammo.index()] = ammo.max_reserve();
        }
    }

    // ---- Switching -------------------------------------------------------

    /// Select the weapon in number-key slot 1..=6. Pressing the same slot
    /// key again cycles through the owned weapons sharing that slot (HL2:
    /// 2 = pistol / .357, 3 = SMG1 / AR2, 4 = shotgun / crossbow / RPG).
    pub fn select_slot(&mut self, slot: u8) -> bool {
        let owned: Vec<WeaponId> = WeaponId::weapons_in_slot(slot)
            .iter()
            .copied()
            .filter(|id| self.slots[id.index()].owned)
            .collect();
        if owned.is_empty() {
            return false;
        }
        let current = match &self.switch {
            SwitchPhase::Holstering { target, .. } => Some(*target),
            SwitchPhase::Drawing { .. } | SwitchPhase::Ready => self.active,
        };
        let target = match current.and_then(|c| owned.iter().position(|id| *id == c)) {
            Some(pos) if owned.len() > 1 => owned[(pos + 1) % owned.len()],
            Some(_) => return false,
            None => owned[0],
        };
        if current == Some(target) {
            return false;
        }
        self.select_weapon(target)
    }

    /// Request a switch to an owned weapon. Starts the holster delay; the
    /// swap happens when holstering completes, then the draw delay runs
    /// before the weapon can fire again.
    pub fn select_weapon(&mut self, target: WeaponId) -> bool {
        if !self.vitals.alive || !self.slots[target.index()].owned {
            return false;
        }
        let current_target = match &self.switch {
            SwitchPhase::Holstering { target, .. } => Some(*target),
            SwitchPhase::Drawing { .. } | SwitchPhase::Ready => self.active,
        };
        if current_target == Some(target) {
            return false;
        }
        let Some(from) = self.active else {
            self.active = Some(target);
            self.last = None;
            self.switch = SwitchPhase::Ready;
            self.emit(CombatEvent::WeaponSwitched {
                from: None,
                to: target,
            });
            self.emit(CombatEvent::WeaponDrawn { weapon: target });
            return true;
        };
        if let Some(reload) = self.reload.take() {
            self.emit(CombatEvent::ReloadCancelled {
                weapon: reload.weapon,
            });
        }
        self.scoped = false;
        let holster = self.catalog.def(from).holster_time.max(0.0);
        self.switch = SwitchPhase::Holstering {
            target,
            remaining: holster,
            total: holster,
        };
        self.emit(CombatEvent::Holstering {
            weapon: from,
            next: target,
        });
        if holster <= 0.0 {
            self.advance_switch(0.0);
        }
        true
    }

    /// Q: switch back to the previously active weapon.
    pub fn last_weapon(&mut self) -> bool {
        let Some(last) = self.last else {
            return false;
        };
        if !self.slots[last.index()].owned {
            return false;
        }
        self.select_weapon(last)
    }

    /// Mouse wheel: cycle owned weapons. `delta > 0` picks the next higher
    /// slot (wraps); `delta < 0` picks the previous lower slot.
    pub fn cycle_weapon(&mut self, delta: i32) -> bool {
        if delta == 0 {
            return false;
        }
        let Some(active) = self.active else {
            return false;
        };
        let owned: Vec<WeaponId> = WeaponId::ALL
            .into_iter()
            .filter(|id| self.slots[id.index()].owned)
            .collect();
        if owned.len() <= 1 {
            return false;
        }
        let current_target = match &self.switch {
            SwitchPhase::Holstering { target, .. } => *target,
            SwitchPhase::Drawing { .. } | SwitchPhase::Ready => active,
        };
        let pos = owned
            .iter()
            .position(|id| *id == current_target)
            .unwrap_or_else(|| owned.iter().position(|id| *id == active).unwrap_or(0));
        let n = owned.len() as i32;
        let step = if delta > 0 { 1 } else { -1 };
        let next_pos = (pos as i32 + step).rem_euclid(n) as usize;
        let next = owned[next_pos];
        if next == current_target {
            return false;
        }
        self.select_weapon(next)
    }

    fn advance_switch(&mut self, dt: f32) {
        let phase = std::mem::replace(&mut self.switch, SwitchPhase::Ready);
        match phase {
            SwitchPhase::Ready => {}
            SwitchPhase::Holstering {
                target,
                remaining,
                total,
            } => {
                let remaining = remaining - dt;
                if remaining > TIME_EPS {
                    self.switch = SwitchPhase::Holstering {
                        target,
                        remaining,
                        total,
                    };
                    return;
                }
                let from = self.active;
                self.active = Some(target);
                if from != Some(target) {
                    self.last = from;
                }
                let draw = self.catalog.def(target).draw_time.max(0.0);
                self.emit(CombatEvent::WeaponSwitched { from, to: target });
                if draw <= 0.0 {
                    self.switch = SwitchPhase::Ready;
                    self.emit(CombatEvent::WeaponDrawn { weapon: target });
                } else {
                    self.switch = SwitchPhase::Drawing {
                        remaining: draw,
                        total: draw,
                    };
                }
            }
            SwitchPhase::Drawing { remaining, total } => {
                let remaining = remaining - dt;
                if remaining > TIME_EPS {
                    self.switch = SwitchPhase::Drawing { remaining, total };
                    return;
                }
                if let Some(weapon) = self.active {
                    self.emit(CombatEvent::WeaponDrawn { weapon });
                }
            }
        }
    }

    // ---- Reload ----------------------------------------------------------

    /// R: start reloading the active weapon if it has a clip, is not
    /// already full and reserve ammo exists.
    pub fn trigger_reload(&mut self) -> bool {
        if !self.vitals.alive || self.switch.is_busy() || self.reload.is_some() {
            return false;
        }
        let Some(id) = self.active else {
            return false;
        };
        let def = self.catalog.def(id).clone();
        self.begin_reload(id.index(), &def)
    }

    fn begin_reload(&mut self, idx: usize, def: &WeaponDef) -> bool {
        if def.clip_size < 0 {
            return false;
        }
        let Some(ammo) = def.primary_ammo else {
            return false;
        };
        if self.slots[idx].clip >= def.clip_size || self.ammo[ammo.index()] == 0 {
            return false;
        }
        let weapon = WeaponId::ALL[idx];
        let (remaining, total, shell_time) = if def.shell_reload {
            (
                def.shell_reload_time,
                def.shell_reload_time,
                def.shell_reload_time,
            )
        } else {
            (def.reload_time, def.reload_time, 0.0)
        };
        self.reload = Some(ReloadState {
            weapon,
            remaining,
            total,
            shell_style: def.shell_reload,
            shell_time,
        });
        self.emit(CombatEvent::ReloadStarted {
            weapon,
            shell_style: def.shell_reload,
        });
        self.emit_sound(weapon, "reload");
        true
    }

    fn advance_reload(&mut self, dt: f32) {
        let Some(mut reload) = self.reload.take() else {
            return;
        };
        reload.remaining -= dt;
        let idx = reload.weapon.index();
        let mut done = false;
        let mut guard = 0u32;
        while reload.remaining <= TIME_EPS && guard < 16 && !done {
            guard += 1;
            let def = self.catalog.def(reload.weapon).clone();
            if reload.shell_style {
                let ammo_type = def.primary_ammo;
                let reserve = ammo_type.map_or(0, |a| self.ammo[a.index()]);
                if self.slots[idx].clip < def.clip_size && reserve > 0 {
                    self.slots[idx].clip += 1;
                    if let Some(a) = ammo_type {
                        self.ammo[a.index()] -= 1;
                    }
                    self.emit(CombatEvent::ShellInserted {
                        weapon: reload.weapon,
                        clip: self.slots[idx].clip,
                    });
                    let more_reserve = ammo_type.map_or(0, |a| self.ammo[a.index()]);
                    if self.slots[idx].clip < def.clip_size
                        && more_reserve > 0
                        && reload.shell_time > 0.0
                    {
                        reload.remaining += reload.shell_time;
                        reload.total = reload.shell_time;
                    } else {
                        self.emit(CombatEvent::Reloaded {
                            weapon: reload.weapon,
                        });
                        done = true;
                    }
                } else {
                    self.emit(CombatEvent::Reloaded {
                        weapon: reload.weapon,
                    });
                    done = true;
                }
            } else {
                if let Some(a) = def.primary_ammo {
                    let need = (def.clip_size - self.slots[idx].clip).max(0) as u32;
                    let take = need.min(self.ammo[a.index()]);
                    if take > 0 {
                        self.slots[idx].clip += take as i32;
                        self.ammo[a.index()] -= take;
                        self.slots[idx].accuracy_penalty = 0.0;
                        self.emit(CombatEvent::Reloaded {
                            weapon: reload.weapon,
                        });
                    } else {
                        self.emit(CombatEvent::ReloadCancelled {
                            weapon: reload.weapon,
                        });
                    }
                }
                done = true;
            }
        }
        if !done {
            self.reload = Some(reload);
        }
    }

    // ---- Player vitals ---------------------------------------------------

    pub fn vitals(&self) -> &PlayerVitals {
        &self.vitals
    }

    pub fn set_god(&mut self, on: bool) {
        self.vitals.set_god(on);
    }

    pub fn god(&self) -> bool {
        self.vitals.god
    }

    pub fn set_respawn_delay(&mut self, delay: Option<f32>) {
        self.respawn_delay = delay.filter(|d| d.is_finite() && *d >= 0.0);
    }

    /// Apply external (NPC/environment) damage to the player. Honors god
    /// mode, armor, death and the respawn timer hook.
    pub fn apply_player_damage(&mut self, amount: f32, damage_type: DamageType) -> PlayerDamage {
        let damage = self.vitals.take_damage(amount, damage_type);
        if damage.blocked {
            return damage;
        }
        self.emit(CombatEvent::PlayerDamaged {
            amount: damage.health_damage,
            health_after: damage.health_after,
            armor_after: damage.armor_after,
            killed: damage.killed,
            damage_type,
        });
        if damage.killed {
            self.emit(CombatEvent::PlayerDied);
            self.reload = None;
            self.view_punch = Vec2::ZERO;
            self.respawn_timer = self.respawn_delay;
        }
        damage
    }

    pub fn heal_player(&mut self, amount: f32) -> f32 {
        self.vitals.heal(amount)
    }

    pub fn give_player_armor(&mut self, amount: f32) -> f32 {
        self.vitals.add_armor(amount)
    }

    // ---- HEV suit / auxiliary power --------------------------------------

    /// Current HEV suit + auxiliary power state.
    pub fn suit(&self) -> &SuitState {
        &self.suit
    }

    /// Whether the player owns the HEV suit (`item_suit`).
    pub fn has_suit(&self) -> bool {
        self.suit.equipped
    }

    /// Grant the HEV suit (`item_suit`); returns true when newly equipped.
    /// Auxiliary power starts at 100 and is tracked separately from armor.
    pub fn grant_suit(&mut self) -> bool {
        self.suit.grant_suit()
    }

    /// Remove the HEV suit (campaign Chapter 1 starts without it).
    pub fn remove_suit(&mut self) {
        self.suit.remove_suit();
    }

    /// Campaign session start: Chapter 1 (index 0) begins without the suit;
    /// later chapters start suit-equipped with full aux.
    pub fn reset_suit_for_campaign(&mut self, chapter_index: usize) {
        if chapter_index == 0 {
            self.suit.remove_suit();
        } else {
            self.suit.equip_full();
        }
    }

    /// Force auxiliary power for debug hooks/tests (clamped, suit-only).
    pub fn set_aux_power(&mut self, value: f32) {
        self.suit.set_aux_power(value);
    }

    /// F key: toggle the flashlight. Emits `FlashlightToggled` on actual
    /// on/off transitions; denied without the suit or at empty aux.
    pub fn toggle_flashlight(&mut self) -> FlashlightToggle {
        let result = self.suit.toggle_flashlight();
        match result {
            FlashlightToggle::TurnedOn => {
                self.emit(CombatEvent::FlashlightToggled { on: true });
            }
            FlashlightToggle::TurnedOff => {
                self.emit(CombatEvent::FlashlightToggled { on: false });
            }
            FlashlightToggle::Denied => {}
        }
        result
    }

    /// Advance HEV suit devices / aux drain / recharge one step and emit the
    /// matching sound hooks. Called by the app per fixed movement step.
    pub fn step_suit(&mut self, dt: f32, input: SuitInput) -> SuitStep {
        let step = self.suit.step(dt, input);
        if step.sprint_started {
            self.emit(CombatEvent::SprintStarted);
        }
        if step.sprint_denied {
            self.emit(CombatEvent::SprintDenied);
        }
        if step.underwater_entered {
            self.emit(CombatEvent::UnderwaterEntered);
        }
        if step.underwater_left {
            self.emit(CombatEvent::UnderwaterLeft);
        }
        if step.breather_depleted {
            self.emit(CombatEvent::BreatherDepleted);
        }
        if step.flashlight_auto_off {
            self.emit(CombatEvent::FlashlightToggled { on: false });
        }
        step
    }

    /// Manual respawn hook: restores full health, clears armor, cancels
    /// reload/switch/punch and emits `PlayerRespawned` if the player was
    /// dead. Inventory and ammo are kept (sandbox-friendly); the suit is
    /// kept and refilled to full aux with devices off.
    pub fn respawn(&mut self) {
        let was_dead = !self.vitals.alive;
        self.vitals.respawn();
        self.suit.on_respawn();
        self.respawn_timer = None;
        self.reload = None;
        self.switch = SwitchPhase::Ready;
        self.scoped = false;
        self.view_punch = Vec2::ZERO;
        self.hit_marker = 0.0;
        self.hit_marker_kill = false;
        if was_dead {
            self.emit(CombatEvent::PlayerRespawned);
        }
    }

    /// Capture owned weapons, clips, reserve ammo and player vitals so they
    /// survive a map transition (`trigger_changelevel`).
    pub fn export_carry(&self) -> CombatCarry {
        CombatCarry {
            owned: self.owned(),
            clips: std::array::from_fn(|i| self.slots[i].clip),
            ammo: self.ammo,
            active: self.active,
            last: self.last,
            health: self.vitals.health,
            armor: self.vitals.armor,
            alive: self.vitals.alive,
            god: self.vitals.god,
            suit_equipped: self.suit.equipped,
            aux_power: self.suit.aux_power,
            flashlight_on: self.suit.flashlight_on,
        }
    }

    /// Restore a [`CombatCarry`] captured on the previous map. Clamps clips
    /// and reserve ammo to the current catalog caps and cancels transient
    /// reload/switch/grenade state.
    pub fn apply_carry(&mut self, carry: &CombatCarry) {
        for id in WeaponId::ALL {
            let idx = id.index();
            let def = self.catalog.def(id).clone();
            let owned = carry.owned[idx];
            self.slots[idx].owned = owned;
            self.slots[idx].clip = if !owned {
                -1
            } else if def.clip_size >= 0 {
                carry.clips[idx].clamp(0, def.clip_size)
            } else {
                -1
            };
            self.slots[idx].primary_cd = 0.0;
            self.slots[idx].secondary_cd = 0.0;
            self.slots[idx].accuracy_penalty = 0.0;
        }
        for ammo in AmmoType::ALL {
            let idx = ammo.index();
            self.ammo[idx] = carry.ammo[idx].min(ammo.max_reserve());
        }
        self.active = carry
            .active
            .filter(|id| self.slots[id.index()].owned)
            .or_else(|| {
                WeaponId::ALL
                    .into_iter()
                    .find(|id| self.slots[id.index()].owned)
            });
        self.last = carry
            .last
            .filter(|id| self.slots[id.index()].owned && Some(*id) != self.active);
        self.switch = SwitchPhase::Ready;
        self.reload = None;
        self.grenades.clear();
        self.scoped = false;
        self.view_punch = Vec2::ZERO;
        self.hit_marker = 0.0;
        self.hit_marker_kill = false;
        self.prev_primary = false;
        self.prev_secondary = false;
        let max_health = self.vitals.max_health;
        let max_armor = self.vitals.max_armor;
        self.vitals.health = if carry.health.is_finite() {
            carry.health.clamp(0.0, max_health)
        } else {
            max_health
        };
        self.vitals.armor = if carry.armor.is_finite() {
            carry.armor.clamp(0.0, max_armor)
        } else {
            0.0
        };
        self.vitals.alive = carry.alive && self.vitals.health > 0.0;
        self.vitals.god = carry.god;
        self.suit
            .restore(carry.suit_equipped, carry.aux_power, carry.flashlight_on);
        self.respawn_timer = if self.vitals.alive {
            None
        } else {
            self.respawn_delay
        };
    }

    // ---- Events / snapshot ----------------------------------------------

    pub fn events(&self) -> impl Iterator<Item = &CombatEvent> {
        self.events.iter()
    }

    /// Drain queued events (oldest first).
    pub fn take_events(&mut self) -> Vec<CombatEvent> {
        self.events.drain(..).collect()
    }

    /// Drain queued weapon sound hooks (resolved from shipped scripts).
    pub fn take_sound_events(&mut self) -> Vec<WeaponSound> {
        self.sound_events.drain(..).collect()
    }

    /// Last weapon sound hook emitted, if any.
    pub fn last_sound(&self) -> Option<&WeaponSound> {
        self.last_sound.as_ref()
    }

    fn emit_sound(&mut self, weapon: WeaponId, key: &str) {
        let Some(name) = self
            .catalog
            .def(weapon)
            .sound(key)
            .map(str::to_string)
            .filter(|s| !s.is_empty())
        else {
            return;
        };
        let event = WeaponSound {
            weapon,
            key: key.to_string(),
            name,
        };
        if self.sound_events.len() >= 64 {
            self.sound_events.pop_front();
        }
        self.last_sound = Some(event.clone());
        self.sound_events.push_back(event);
    }

    pub fn last_event(&self) -> Option<&CombatEvent> {
        self.last_event.as_ref()
    }

    pub fn grenades(&self) -> &[Grenade] {
        &self.grenades
    }

    fn emit(&mut self, event: CombatEvent) {
        self.last_event_text = event.description();
        self.last_event = Some(event.clone());
        if self.events.len() >= MAX_QUEUED_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    pub fn snapshot(&self) -> CombatSnapshot {
        let active_def = self.active.map(|id| self.catalog.def(id));
        let active_rt = self.active.map(|id| &self.slots[id.index()]);
        let (weapon, weapon_name, weapon_classname, slot) = match self.active {
            Some(id) => (
                Some(id),
                active_def.map_or_else(|| id.label().to_string(), |d| d.display_name.clone()),
                id.classname().to_string(),
                id.slot(),
            ),
            None => (None, "None".to_string(), String::new(), 0),
        };
        let clip = active_rt.map_or(-1, |rt| rt.clip);
        let clip_size = active_def.map_or(-1, |d| d.clip_size);
        let reserve = active_def
            .and_then(|d| d.primary_ammo)
            .map_or(0, |a| self.ammo[a.index()]);
        let reserve_max = active_def
            .and_then(|d| d.primary_ammo)
            .map_or(0, AmmoType::max_reserve);
        let secondary_reserve = active_def
            .and_then(|d| d.secondary_ammo)
            .map_or(0, |a| self.ammo[a.index()]);
        let secondary_max = active_def
            .and_then(|d| d.secondary_ammo)
            .map_or(0, AmmoType::max_reserve);
        let crosshair_spread = active_def.map_or(0.0, |d| {
            let penalty = active_rt.map_or(0.0, |rt| rt.accuracy_penalty);
            d.primary.spread_half_deg(penalty)
        });
        let (reloading, reload_fraction, reload_time_remaining) = match &self.reload {
            Some(r) => (true, r.fraction(), r.remaining.max(0.0)),
            None => (false, 0.0, 0.0),
        };
        CombatSnapshot {
            time: self.time,
            health: self.vitals.health,
            max_health: self.vitals.max_health,
            armor: self.vitals.armor,
            max_armor: self.vitals.max_armor,
            alive: self.vitals.alive,
            god: self.vitals.god,
            has_suit: self.suit.equipped,
            aux_power: self.suit.aux_power,
            max_aux_power: MAX_AUX_POWER,
            flashlight_on: self.suit.flashlight_on,
            sprinting: self.suit.sprinting,
            underwater: self.suit.underwater,
            aux_drain_rate: self.suit.drain_rate_per_sec,
            weapon,
            weapon_name,
            weapon_classname,
            slot,
            clip,
            clip_size,
            reserve,
            reserve_max,
            secondary_reserve,
            secondary_max,
            reloading,
            reload_fraction,
            reload_time_remaining,
            switching: self.switch.is_busy(),
            switch_time_remaining: self.switch.remaining(),
            crosshair_spread,
            view_punch: [self.view_punch.x, self.view_punch.y],
            hit_marker: self.hit_marker.max(0.0),
            hit_marker_kill: self.hit_marker_kill && self.hit_marker > 0.0,
            last_event: self.last_event.clone(),
            last_event_text: self.last_event_text.clone(),
            shots_fired: self.shots_fired,
            shots_hit: self.shots_hit,
            kills: self.kills,
            total_damage_dealt: self.total_damage_dealt,
            grenades: self.grenades.len(),
            owned: self.owned(),
            last_weapon: self.last,
            scoped: self.scoped,
            last_sound: self.last_sound.as_ref().map(|s| s.name.clone()),
            viewmodel: active_def.map(|d| d.viewmodel_or_default().to_string()),
        }
    }

    // ---- Simulation ------------------------------------------------------

    /// Advance combat one frame: timers, switching, reloading, grenades,
    /// respawn, then fire processing.
    pub fn step<W, T>(&mut self, dt: f32, input: &FrameInput, world: &W, targets: &mut T)
    where
        W: WorldTrace + ?Sized,
        T: CombatTargets + ?Sized,
    {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, MAX_CATCHUP_DT)
        } else {
            0.0
        };
        self.time += dt;

        // Cooldowns and accuracy decay.
        for rt in &mut self.slots {
            rt.primary_cd = (rt.primary_cd - dt).max(0.0);
            rt.secondary_cd = (rt.secondary_cd - dt).max(0.0);
        }
        let active_idx = self.active.map(WeaponId::index);
        if let Some(idx) = active_idx
            && !input.fire_primary
            && !input.fire_secondary
        {
            let decay = self
                .catalog
                .def(WeaponId::ALL[idx])
                .primary
                .accuracy
                .decay_per_sec;
            if decay > 0.0 {
                self.slots[idx].accuracy_penalty =
                    (self.slots[idx].accuracy_penalty - decay * dt).max(0.0);
            }
        }

        // View punch recovery toward zero.
        let recovery = active_idx
            .map(|idx| {
                self.catalog
                    .def(WeaponId::ALL[idx])
                    .primary
                    .recoil
                    .recovery_per_sec
            })
            .filter(|r| *r > 0.0)
            .unwrap_or(DEFAULT_RECOVERY_DEG_PER_SEC);
        let punch_len = self.view_punch.length();
        if punch_len > 0.0 {
            let new_len = (punch_len - recovery * dt).max(0.0);
            if new_len <= 0.0 {
                self.view_punch = Vec2::ZERO;
            } else {
                self.view_punch *= new_len / punch_len;
            }
        }

        // Hit marker timer.
        if self.hit_marker > 0.0 {
            self.hit_marker = (self.hit_marker - dt).max(0.0);
            if self.hit_marker <= 0.0 {
                self.hit_marker_kill = false;
            }
        }

        // Reload timer.
        self.advance_reload(dt);

        // Switch timers.
        self.advance_switch(dt);

        // Projectiles (grenades / rockets / energy orbs).
        self.step_grenades(dt, input, world, targets);

        // Respawn timer.
        let mut respawned_this_step = false;
        if !self.vitals.alive {
            if let Some(timer) = self.respawn_timer.as_mut() {
                *timer -= dt;
            }
            if self.respawn_timer.is_some_and(|timer| timer <= 0.0) {
                self.respawn();
                respawned_this_step = true;
            }
        }

        // Fire processing.
        let primary_pressed = input.fire_primary && !self.prev_primary;
        let secondary_pressed = input.fire_secondary && !self.prev_secondary;
        if self.vitals.alive
            && !respawned_this_step
            && !self.switch.is_busy()
            && let Some(idx) = active_idx
        {
            let id = WeaponId::ALL[idx];
            let def = self.catalog.def(id).clone();

            // Shotgun-style reload can be interrupted by firing when at
            // least one shell is already in the clip.
            if self.reload.is_some()
                && def.shell_reload
                && input.fire_primary
                && self.slots[idx].clip > 0
            {
                if let Some(reload) = self.reload.take() {
                    self.emit(CombatEvent::ReloadCancelled {
                        weapon: reload.weapon,
                    });
                }
            }

            if self.reload.is_none() {
                let prim_eligible = input.fire_primary
                    && (def.primary.automatic || primary_pressed)
                    && self.slots[idx].primary_cd <= TIME_EPS;
                let sec_eligible = input.fire_secondary
                    && def
                        .secondary
                        .as_ref()
                        .is_some_and(|s| s.automatic || secondary_pressed)
                    && self.slots[idx].secondary_cd <= TIME_EPS;
                if prim_eligible {
                    self.perform_attack(idx, false, input, world, targets);
                } else if sec_eligible {
                    self.perform_attack(idx, true, input, world, targets);
                }
            }
        }
        self.prev_primary = input.fire_primary;
        self.prev_secondary = input.fire_secondary;
    }

    fn step_grenades<W, T>(&mut self, dt: f32, input: &FrameInput, world: &W, targets: &mut T)
    where
        W: WorldTrace + ?Sized,
        T: CombatTargets + ?Sized,
    {
        if self.grenades.is_empty() {
            return;
        }
        let mut in_flight = std::mem::take(&mut self.grenades);
        let mut keep = Vec::with_capacity(in_flight.len());
        // (position, radius, blast damage, direct damage, direct target, kind, weapon)
        let mut explosions: Vec<Explosion> = Vec::new();
        let active_rpg = self.active == Some(WeaponId::Rpg);
        let forward = sanitize_direction(input.forward);
        let origin = if input.origin.is_finite() {
            input.origin
        } else {
            Vec3::ZERO
        };
        for mut grenade in in_flight.drain(..) {
            if !grenade.position.is_finite() || !grenade.velocity.is_finite() {
                continue;
            }
            grenade.age += dt;
            grenade.fuse_remaining -= dt;
            if grenade.fuse_remaining <= 0.0 {
                explosions.push(Explosion::from_projectile(&grenade, grenade.position, None));
                continue;
            }
            match grenade.kind {
                ProjectileKind::FragGrenade | ProjectileKind::SmgGrenade => {
                    grenade.velocity.z -= GRENADE_GRAVITY * dt;
                }
                ProjectileKind::Rocket => {
                    // Laser-guided homing: steer toward the point under the
                    // crosshair while RMB is held with the RPG active.
                    let steering = active_rpg && input.fire_secondary;
                    if steering {
                        let speed = grenade.velocity.length().max(1.0);
                        let aim_point = origin + forward * 6000.0;
                        let to_aim = aim_point - grenade.position;
                        if to_aim.length_squared() > 1.0 {
                            let desired = to_aim.normalize();
                            let current = grenade.velocity / speed;
                            let max_turn = RPG_HOMING_TURN_RATE * dt;
                            let dir = rotate_toward(current, desired, max_turn);
                            // Rockets accelerate slightly up to a terminal speed.
                            let target_speed = (speed + 400.0 * dt).min(1600.0);
                            grenade.velocity = dir * target_speed;
                        }
                    }
                }
                ProjectileKind::EnergyOrb => {}
            }
            let delta = grenade.velocity * dt;
            let step_len = delta.length();
            let mut exploded = false;
            if step_len > 1e-5 {
                let dir = delta / step_len;
                let end = grenade.position + delta;
                let world_hit = world.trace_ray(grenade.position, end);
                let world_dist = world_hit.map_or(step_len, |hit| hit.distance.min(step_len));
                if let Some(target_hit) = targets.raycast(grenade.position, dir, world_dist)
                    && target_hit.distance <= world_dist + 1e-3
                {
                    let direct = if grenade.direct_damage > 0.0 {
                        Some(target_hit.target)
                    } else {
                        None
                    };
                    explosions.push(Explosion::from_projectile(
                        &grenade,
                        target_hit.point,
                        direct,
                    ));
                    exploded = true;
                } else if let Some(hit) = world_hit
                    && hit.distance <= step_len + 1e-4
                {
                    if grenade.kind.is_grenade() {
                        grenade.position = hit.point;
                        let vn = grenade.velocity.dot(hit.normal);
                        if vn < 0.0 {
                            let reflected =
                                grenade.velocity - hit.normal * (vn * (1.0 + GRENADE_RESTITUTION));
                            let new_vn = reflected.dot(hit.normal);
                            let tangent = reflected - hit.normal * new_vn;
                            grenade.velocity = tangent * GRENADE_FRICTION + hit.normal * new_vn;
                            if grenade.velocity.length() < 20.0 {
                                grenade.velocity = Vec3::ZERO;
                            }
                        }
                        grenade.bounces += 1;
                        let normal = hit.normal;
                        let position = grenade.position;
                        self.emit(CombatEvent::GrenadeBounced { position, normal });
                    } else {
                        explosions.push(Explosion::from_projectile(&grenade, hit.point, None));
                        exploded = true;
                    }
                } else {
                    grenade.position += delta;
                }
            }
            if exploded {
                continue;
            }
            if grenade.fuse_remaining <= 0.0 {
                explosions.push(Explosion::from_projectile(&grenade, grenade.position, None));
            } else {
                keep.push(grenade);
            }
        }
        self.grenades = keep;
        for explosion in explosions {
            self.explode_projectile(explosion, targets);
        }
    }

    fn explode_projectile<T: CombatTargets + ?Sized>(
        &mut self,
        explosion: Explosion,
        targets: &mut T,
    ) {
        if let Some(target) = explosion.direct_target
            && explosion.direct_damage > 0.0
        {
            let Some(center) = targets.target_center(target) else {
                // Target disappeared mid-flight: still apply blast below.
                self.explode_kind(
                    explosion.position,
                    explosion.radius,
                    explosion.blast_damage,
                    explosion.weapon,
                    explosion.kind,
                    targets,
                );
                return;
            };
            let offset = center - explosion.position;
            let distance = offset.length();
            let dir = if distance > 1e-4 {
                offset / distance
            } else {
                Vec3::Z
            };
            let damage_type = match explosion.kind {
                ProjectileKind::EnergyOrb => DamageType::Energy,
                _ => DamageType::Explosive,
            };
            let event = DamageEvent {
                target,
                attacker_weapon: explosion.weapon,
                damage_type,
                damage: explosion.direct_damage,
                position: explosion.position,
                direction: dir,
                normal: Vec3::ZERO,
                distance,
                secondary: explosion.kind == ProjectileKind::EnergyOrb,
                explosive: false,
            };
            let result = targets.apply_damage(&event);
            let dealt = if result.damage_dealt.is_finite() {
                result.damage_dealt.max(0.0)
            } else {
                0.0
            };
            self.total_damage_dealt += dealt;
            if result.killed {
                self.kills += 1;
            }
            self.hit_marker = if result.killed {
                KILL_MARKER_TIME
            } else {
                HIT_MARKER_TIME
            };
            self.hit_marker_kill = result.killed;
            self.emit(CombatEvent::TargetHit {
                weapon: explosion.weapon,
                secondary: explosion.kind == ProjectileKind::EnergyOrb,
                target,
                damage: explosion.direct_damage,
                damage_dealt: dealt,
                killed: result.killed,
                point: center,
                normal: Vec3::ZERO,
                direction: dir,
                distance,
                explosive: false,
            });
        }
        self.explode_kind(
            explosion.position,
            explosion.radius,
            explosion.blast_damage,
            explosion.weapon,
            explosion.kind,
            targets,
        );
    }

    fn perform_attack<W, T>(
        &mut self,
        idx: usize,
        secondary: bool,
        input: &FrameInput,
        world: &W,
        targets: &mut T,
    ) where
        W: WorldTrace + ?Sized,
        T: CombatTargets + ?Sized,
    {
        let id = WeaponId::ALL[idx];
        let def = self.catalog.def(id).clone();
        let Some(attack) = (if secondary {
            def.secondary.clone()
        } else {
            Some(def.primary.clone())
        }) else {
            return;
        };
        // Crossbow scope toggle: flips the scope without consuming ammo or
        // counting as a shot.
        if matches!(attack.kind, AttackKind::Zoom) {
            self.scoped = !self.scoped;
            let interval = attack.fire_interval.max(0.0);
            self.slots[idx].secondary_cd = self.slots[idx].secondary_cd.max(interval);
            self.emit(CombatEvent::ScopeToggled {
                weapon: id,
                scoped: self.scoped,
            });
            self.emit_sound(id, "special1");
            return;
        }
        let cost = attack.ammo_per_shot;
        let physics_gun = matches!(attack.kind, AttackKind::PhysicsGun);
        let pool_primary =
            !attack.uses_secondary_ammo && def.clip_size < 0 && def.primary_ammo.is_some();
        let has_ammo = if physics_gun {
            true
        } else if attack.uses_secondary_ammo {
            def.secondary_ammo
                .is_some_and(|ammo| self.ammo[ammo.index()] >= cost)
        } else if def.clip_size >= 0 {
            self.slots[idx].clip >= cost as i32
        } else if let Some(ammo) = def.primary_ammo {
            self.ammo[ammo.index()] >= cost
        } else {
            true
        };

        if !has_ammo {
            let clip_attack = !attack.uses_secondary_ammo && def.clip_size >= 0;
            let reserve_available = def
                .primary_ammo
                .is_some_and(|ammo| self.ammo[ammo.index()] > 0);
            let mut reloaded = false;
            if clip_attack
                && self.slots[idx].clip <= 0
                && reserve_available
                && self.reload.is_none()
            {
                reloaded = self.begin_reload(idx, &def);
            }
            if !reloaded {
                self.emit(CombatEvent::DryFire { weapon: id });
                self.emit_sound(id, "empty");
            }
            if secondary {
                self.slots[idx].secondary_cd = self.slots[idx].secondary_cd.max(DRY_FIRE_DELAY);
            } else {
                self.slots[idx].primary_cd = self.slots[idx].primary_cd.max(DRY_FIRE_DELAY);
            }
            return;
        }

        // Deduct ammo.
        if physics_gun {
            // Gravity gun consumes no ammunition.
        } else if attack.uses_secondary_ammo {
            if let Some(ammo) = def.secondary_ammo {
                self.ammo[ammo.index()] = self.ammo[ammo.index()].saturating_sub(cost);
            }
        } else if def.clip_size >= 0 {
            self.slots[idx].clip = (self.slots[idx].clip - cost as i32).max(0);
        } else if pool_primary && let Some(ammo) = def.primary_ammo {
            self.ammo[ammo.index()] = self.ammo[ammo.index()].saturating_sub(cost);
        }

        let forward = sanitize_direction(input.forward);
        let origin = if input.origin.is_finite() {
            input.origin
        } else {
            Vec3::ZERO
        };
        let spread_deg = attack.spread_half_deg(self.slots[idx].accuracy_penalty);
        let clip_after = self.slots[idx].clip;
        let reserve_after = def.primary_ammo.map_or(0, |a| self.ammo[a.index()]);
        let secondary_reserve_after = def.secondary_ammo.map_or(0, |a| self.ammo[a.index()]);

        let pellets = match attack.kind {
            AttackKind::Hitscan { pellets } => pellets,
            _ => 0,
        };

        // Cooldowns.
        match attack.kind {
            AttackKind::Grenade { .. } => {
                self.slots[idx].primary_cd = self.slots[idx].primary_cd.max(0.5);
                self.slots[idx].secondary_cd = self.slots[idx]
                    .secondary_cd
                    .max(attack.fire_interval.max(1.0));
            }
            _ => {
                // Primary and secondary share the weapon animation cycle:
                // a pump/shot/swing locks both fire modes for the interval
                // (so the shotgun cannot double-barrel in the same beat
                // as a primary shot).
                let interval = attack.fire_interval.max(0.0);
                self.slots[idx].primary_cd = self.slots[idx].primary_cd.max(interval);
                self.slots[idx].secondary_cd = self.slots[idx].secondary_cd.max(interval);
            }
        }

        // Stats + recoil + accuracy penalty.
        self.shots_fired += 1;
        if attack.recoil.pitch_deg.is_finite() {
            self.view_punch.x =
                (self.view_punch.x + attack.recoil.pitch_deg).clamp(0.0, MAX_VIEW_PUNCH_PITCH);
        }
        if attack.recoil.yaw_deg > 0.0 {
            let kick = self.rng.sym_f32() * attack.recoil.yaw_deg;
            self.view_punch.y =
                (self.view_punch.y + kick).clamp(-MAX_VIEW_PUNCH_YAW, MAX_VIEW_PUNCH_YAW);
        }
        if attack.accuracy.max_penalty > 0.0 {
            self.slots[idx].accuracy_penalty = (self.slots[idx].accuracy_penalty
                + attack.accuracy.penalty_per_shot)
                .clamp(0.0, attack.accuracy.max_penalty);
        }

        self.emit(CombatEvent::Fired {
            weapon: id,
            secondary,
            pellets,
            origin,
            direction: forward,
            clip_after,
            reserve_after,
            secondary_reserve_after,
        });
        let sound_key = if secondary {
            if def.sound("double_shot").is_some() {
                "double_shot"
            } else {
                "special1"
            }
        } else if matches!(attack.kind, AttackKind::Grenade { .. }) {
            "special1"
        } else {
            "single_shot"
        };
        self.emit_sound(id, sound_key);

        match attack.kind {
            AttackKind::Melee => {
                let spec = ShotSpec {
                    weapon: id,
                    secondary,
                    damage_type: DamageType::Club,
                };
                let hit = self.resolve_ray(spec, origin, forward, &attack, world, targets);
                if hit {
                    self.shots_hit += 1;
                }
            }
            AttackKind::Hitscan { pellets } => {
                let damage_type = match id {
                    WeaponId::Crossbow => DamageType::Bolt,
                    WeaponId::Ar2 => DamageType::Energy,
                    _ if pellets > 1 => DamageType::Buckshot,
                    _ => DamageType::Bullet,
                };
                let spec = ShotSpec {
                    weapon: id,
                    secondary,
                    damage_type,
                };
                let mut any_hit = false;
                for _ in 0..pellets {
                    let dir = spread_direction(forward, spread_deg, &mut self.rng);
                    if self.resolve_ray(spec, origin, dir, &attack, world, targets) {
                        any_hit = true;
                    }
                }
                if any_hit {
                    self.shots_hit += 1;
                }
            }
            AttackKind::Grenade {
                launch_speed,
                fuse,
                blast_radius,
                blast_damage,
            } => {
                let velocity = forward * launch_speed;
                let position = origin + forward * 12.0;
                let kind = if id == WeaponId::FragGrenade {
                    ProjectileKind::FragGrenade
                } else {
                    ProjectileKind::SmgGrenade
                };
                self.push_projectile(Grenade {
                    kind,
                    position,
                    velocity,
                    fuse_remaining: fuse,
                    blast_radius,
                    blast_damage,
                    direct_damage: 0.0,
                    weapon: id,
                    bounces: 0,
                    guided: false,
                    age: 0.0,
                });
                self.emit(CombatEvent::GrenadeThrown {
                    weapon: id,
                    position,
                    velocity,
                });
            }
            AttackKind::Projectile {
                projectile,
                launch_speed,
                fuse,
                blast_radius,
                blast_damage,
                direct_damage,
            } => {
                let velocity = forward * launch_speed;
                let position = origin + forward * 16.0;
                let guided = projectile == ProjectileKind::Rocket && input.fire_secondary;
                self.push_projectile(Grenade {
                    kind: projectile,
                    position,
                    velocity,
                    fuse_remaining: fuse,
                    blast_radius,
                    blast_damage,
                    direct_damage,
                    weapon: id,
                    bounces: 0,
                    guided,
                    age: 0.0,
                });
                self.emit(CombatEvent::ProjectileFired {
                    weapon: id,
                    kind: projectile,
                    secondary,
                    position,
                    velocity,
                });
            }
            AttackKind::PhysicsGun => {
                self.emit(CombatEvent::PhysicsGunPulse {
                    secondary,
                    origin,
                    direction: forward,
                    range: attack.range,
                });
            }
            AttackKind::Zoom => {}
        }

        // Single-round tube weapons (crossbow, RPG) automatically start
        // their reload cycle after firing.
        if !physics_gun
            && !secondary
            && def.clip_size > 0
            && def.clip_size <= 1
            && def.reload_time > 0.0
            && self.slots[idx].clip <= 0
            && self.reload.is_none()
            && def.primary_ammo.is_some_and(|a| self.ammo[a.index()] > 0)
        {
            self.begin_reload(idx, &def);
        }
    }

    fn push_projectile(&mut self, projectile: Grenade) {
        if self.grenades.len() >= MAX_PROJECTILES {
            self.grenades.remove(0);
        }
        self.grenades.push(projectile);
    }

    /// Resolve one melee or hitscan ray against targets + world.
    /// Returns true when a target was hit.
    fn resolve_ray<W, T>(
        &mut self,
        spec: ShotSpec,
        origin: Vec3,
        dir: Vec3,
        attack: &AttackDef,
        world: &W,
        targets: &mut T,
    ) -> bool
    where
        W: WorldTrace + ?Sized,
        T: CombatTargets + ?Sized,
    {
        let range = attack.range.max(0.0);
        if range <= 0.0 {
            return false;
        }
        let end = origin + dir * range;
        let world_hit: Option<WorldHit> = world.trace_ray(origin, end);
        let target_hit: Option<TargetHit> = targets.raycast(origin, dir, range);
        let target_nearer = match (&target_hit, &world_hit) {
            (Some(t), Some(w)) => t.distance <= w.distance + 1e-3,
            (Some(_), None) => true,
            _ => false,
        };
        if target_nearer {
            let hit = target_hit.expect("checked Some above");
            let scale = if hit.damage_scale.is_finite() {
                hit.damage_scale.max(0.0)
            } else {
                1.0
            };
            let damage = attack.damage * attack.falloff.scale(hit.distance) * scale;
            let event = DamageEvent {
                target: hit.target,
                attacker_weapon: spec.weapon,
                damage_type: spec.damage_type,
                damage,
                position: hit.point,
                direction: dir,
                normal: hit.normal,
                distance: hit.distance,
                secondary: spec.secondary,
                explosive: false,
            };
            let result = targets.apply_damage(&event);
            let dealt = if result.damage_dealt.is_finite() {
                result.damage_dealt.max(0.0)
            } else {
                0.0
            };
            self.total_damage_dealt += dealt;
            if result.killed {
                self.kills += 1;
            }
            self.hit_marker = if result.killed {
                KILL_MARKER_TIME
            } else {
                HIT_MARKER_TIME
            };
            self.hit_marker_kill = result.killed;
            self.emit(CombatEvent::TargetHit {
                weapon: spec.weapon,
                secondary: spec.secondary,
                target: hit.target,
                damage,
                damage_dealt: dealt,
                killed: result.killed,
                point: hit.point,
                normal: hit.normal,
                direction: dir,
                distance: hit.distance,
                explosive: false,
            });
            true
        } else if let Some(hit) = world_hit {
            self.emit(CombatEvent::Impact {
                weapon: spec.weapon,
                secondary: spec.secondary,
                point: hit.point,
                normal: hit.normal,
                surface: hit.surface,
                distance: hit.distance,
            });
            false
        } else {
            false
        }
    }

    fn explode_kind<T>(
        &mut self,
        center: Vec3,
        radius: f32,
        base_damage: f32,
        weapon: WeaponId,
        kind: ProjectileKind,
        targets: &mut T,
    ) where
        T: CombatTargets + ?Sized,
    {
        let damage_type = match kind {
            ProjectileKind::EnergyOrb => DamageType::Energy,
            _ => DamageType::Explosive,
        };
        let mut ids = targets.targets_in_radius(center, radius);
        ids.sort();
        ids.dedup();
        let mut targets_hit = 0u32;
        let mut total_damage = 0.0f32;
        for target in ids {
            let Some(center_pos) = targets.target_center(target) else {
                continue;
            };
            let offset = center_pos - center;
            let distance = offset.length();
            let scale = (1.0 - distance / radius.max(1e-3)).clamp(0.0, 1.0);
            let damage = base_damage * scale;
            if damage <= 0.0 {
                continue;
            }
            let dir = if distance > 1e-4 {
                offset / distance
            } else {
                Vec3::Z
            };
            let event = DamageEvent {
                target,
                attacker_weapon: weapon,
                damage_type,
                damage,
                position: center_pos,
                direction: dir,
                normal: Vec3::ZERO,
                distance,
                secondary: kind != ProjectileKind::Rocket,
                explosive: true,
            };
            let result = targets.apply_damage(&event);
            let dealt = if result.damage_dealt.is_finite() {
                result.damage_dealt.max(0.0)
            } else {
                0.0
            };
            total_damage += dealt;
            targets_hit += 1;
            self.total_damage_dealt += dealt;
            if result.killed {
                self.kills += 1;
            }
            self.hit_marker = if result.killed {
                KILL_MARKER_TIME
            } else {
                HIT_MARKER_TIME
            };
            self.hit_marker_kill = result.killed;
            self.emit(CombatEvent::TargetHit {
                weapon,
                secondary: true,
                target,
                damage,
                damage_dealt: dealt,
                killed: result.killed,
                point: center_pos,
                normal: Vec3::ZERO,
                direction: dir,
                distance,
                explosive: true,
            });
        }
        self.emit(CombatEvent::GrenadeExploded {
            position: center,
            radius,
            targets_hit,
            total_damage,
            kind,
        });
    }
}

#[derive(Debug, Clone, Copy)]
struct Explosion {
    position: Vec3,
    radius: f32,
    blast_damage: f32,
    direct_damage: f32,
    direct_target: Option<TargetId>,
    kind: ProjectileKind,
    weapon: WeaponId,
}

impl Explosion {
    fn from_projectile(
        projectile: &Grenade,
        position: Vec3,
        direct_target: Option<TargetId>,
    ) -> Self {
        Self {
            position,
            radius: projectile.blast_radius,
            blast_damage: projectile.blast_damage,
            direct_damage: projectile.direct_damage,
            direct_target,
            kind: projectile.kind,
            weapon: projectile.weapon,
        }
    }
}

fn rotate_toward(from: Vec3, to: Vec3, max_angle: f32) -> Vec3 {
    let a = from.normalize_or_zero();
    let b = to.normalize_or_zero();
    if a.length_squared() < 0.5 {
        return if b.length_squared() < 0.5 { Vec3::X } else { b };
    }
    if b.length_squared() < 0.5 {
        return a;
    }
    let dot = a.dot(b).clamp(-1.0, 1.0);
    let angle = dot.acos();
    if angle <= max_angle || max_angle <= 0.0 {
        return b;
    }
    let cross = a.cross(b);
    let axis = if cross.length_squared() < 1e-8 {
        // Opposite directions: pick any axis perpendicular to `a`.
        let alt = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        a.cross(alt).normalize()
    } else {
        cross.normalize()
    };
    glam::Quat::from_axis_angle(axis, max_angle) * a
}

#[derive(Debug, Clone, Copy)]
struct ShotSpec {
    weapon: WeaponId,
    secondary: bool,
    damage_type: DamageType,
}

fn sanitize_direction(forward: Vec3) -> Vec3 {
    if !forward.is_finite() {
        return Vec3::X;
    }
    let normalized = forward.normalize_or_zero();
    if normalized.length_squared() < 0.5 {
        Vec3::X
    } else {
        normalized
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suit::SuitInput;

    #[test]
    fn aux_drain_and_regen_are_independent_of_armor_health_and_battery() {
        let mut state = CombatState::with_loadout(WeaponCatalog::builtin());
        assert!(state.has_suit());
        assert_eq!(state.snapshot().aux_power, MAX_AUX_POWER);
        state.give_player_armor(35.0);
        let health_before = state.vitals().health;
        let armor_before = state.vitals().armor;

        // Flashlight drains aux only; health/armor/battery are untouched.
        assert_eq!(state.toggle_flashlight(), FlashlightToggle::TurnedOn);
        for _ in 0..120 {
            state.step_suit(1.0 / 120.0, SuitInput::default());
        }
        let snap = state.snapshot();
        assert!(snap.flashlight_on);
        assert!(snap.aux_power < MAX_AUX_POWER);
        assert_eq!(snap.health, health_before);
        assert_eq!(snap.armor, armor_before);

        // Damage/heal/armor pickups do not touch aux power.
        let aux_before = snap.aux_power;
        let damage = state.apply_player_damage(20.0, DamageType::Bullet);
        assert!(!damage.blocked);
        assert!((state.snapshot().aux_power - aux_before).abs() < 1e-6);
        state.heal_player(100.0);
        state.give_player_armor(100.0);
        assert!((state.snapshot().aux_power - aux_before).abs() < 1e-6);
        assert_eq!(state.vitals().armor, 100.0);

        // Turning the flashlight off starts recharge; armor/health stay put.
        assert_eq!(state.toggle_flashlight(), FlashlightToggle::TurnedOff);
        let aux_off = state.snapshot().aux_power;
        for _ in 0..120 {
            state.step_suit(1.0 / 120.0, SuitInput::default());
        }
        let after = state.snapshot();
        assert!(after.aux_power > aux_off, "aux regenerates while idle");
        assert_eq!(after.health, 100.0);
        assert_eq!(after.armor, 100.0);
    }

    #[test]
    fn suit_gating_and_campaign_carry_preserve_suit_and_aux() {
        // Fresh state (campaign Chapter 1) has no suit and no aux use.
        let mut fresh = CombatState::new(WeaponCatalog::builtin());
        assert!(!fresh.has_suit());
        assert_eq!(fresh.toggle_flashlight(), FlashlightToggle::Denied);
        assert_eq!(fresh.snapshot().aux_power, 0.0);
        let step = fresh.step_suit(
            0.1,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(!step.sprinting);
        assert_eq!(fresh.snapshot().aux_power, 0.0);

        // Grant suit, burn some aux, turn flashlight on, export carry.
        fresh.grant_suit();
        fresh.set_aux_power(64.0);
        assert_eq!(fresh.toggle_flashlight(), FlashlightToggle::TurnedOn);
        let carry = fresh.export_carry();
        assert!(carry.suit_equipped);
        assert!((carry.aux_power - 64.0).abs() < 1e-6);
        assert!(carry.flashlight_on);

        // Restore on a destination state with different vitals: suit/aux
        // transfer independently of health/armor.
        let mut dest = CombatState::with_loadout(WeaponCatalog::builtin());
        dest.apply_player_damage(30.0, DamageType::Bullet);
        dest.give_player_armor(17.0);
        dest.apply_carry(&carry);
        let snap = dest.snapshot();
        assert!(snap.has_suit);
        assert!((snap.aux_power - 64.0).abs() < 1e-6);
        assert!(snap.flashlight_on);
        assert!(!snap.sprinting, "transient sprint state resets on carry");
        assert!(!snap.underwater, "transient submerge state resets on carry");

        // Carrying a suitless state removes the suit.
        let suitless = CombatState::new(WeaponCatalog::builtin()).export_carry();
        dest.apply_carry(&suitless);
        assert!(!dest.snapshot().has_suit);
        assert_eq!(dest.snapshot().aux_power, 0.0);
        assert!(!dest.snapshot().flashlight_on);

        // Campaign reset: Chapter 1 starts without suit; later chapters with.
        dest.reset_suit_for_campaign(1);
        assert!(dest.has_suit());
        assert_eq!(dest.snapshot().aux_power, MAX_AUX_POWER);
        dest.reset_suit_for_campaign(0);
        assert!(!dest.has_suit());
        assert_eq!(dest.snapshot().aux_power, 0.0);

        // Respawn keeps suit ownership and refills aux, devices off.
        fresh.set_aux_power(12.0);
        fresh.respawn();
        let snap = fresh.snapshot();
        assert!(snap.has_suit);
        assert_eq!(snap.aux_power, MAX_AUX_POWER);
        assert!(!snap.flashlight_on);
    }

    #[test]
    fn suit_events_emit_for_flashlight_sprint_and_underwater() {
        let mut state = CombatState::with_loadout(WeaponCatalog::builtin());
        let _ = state.take_events();
        assert_eq!(state.toggle_flashlight(), FlashlightToggle::TurnedOn);
        let events = state.take_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CombatEvent::FlashlightToggled { on: true }))
        );
        let step = state.step_suit(
            1.0 / 120.0,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: true,
            },
        );
        assert!(step.sprinting && step.sprint_started && step.underwater_entered);
        let events = state.take_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CombatEvent::SprintStarted))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CombatEvent::UnderwaterEntered))
        );
        let step = state.step_suit(1.0 / 120.0, SuitInput::default());
        assert!(step.underwater_left);
    }
}
