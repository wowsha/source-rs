//! Headless weapon + player combat logic for source-rs (Phase 2 / P3).
//!
//! No GPU, window or winit dependency: this crate owns weapon definitions
//! parsed from the shipped `scripts/weapon_*.txt` KeyValues (via `asset-kv`
//! / `asset-vpk`), built-in fallback tuning, the inventory/ammo/fire/reload/
//! switch state machine, deterministic spread + recoil, hitscan/melee
//! tracing against `engine_world::CollisionWorld` (or any [`WorldTrace`]),
//! the [`CombatTargets`] damage interface for NPCs, thrown grenades,
//! player health/armor/death/respawn state, and the HEV suit resource
//! (`SuitState`: separate `0..=100` auxiliary power, flashlight toggle,
//! sprint/breather drains and idle recharge — see `docs/HEV_SUIT.md`).
//!
//! # Controls modeled
//!
//! - LMB primary fire, RMB secondary fire (crowbar swing, shotgun
//!   double-barrel, SMG1 grenade; pistol has no alt-fire like HL2).
//! - `1`..`4` direct slot select, `Q` last weapon, wheel cycle.
//! - `R` reload (whole-clip for pistol/SMG1, shell-by-shell for shotgun).
//! - Holster + draw delays block firing while switching.
//!
//! # App / HUD / NPC integration
//!
//! - HUD: [`CombatState::snapshot`] returns [`CombatSnapshot`] (weapon name,
//!   clip/reserve, health/armor, crosshair spread, view punch, hit marker,
//!   last event text).
//! - Console: [`CombatState::give_all`], [`CombatState::give_weapon`],
//!   [`CombatState::give_ammo`], [`CombatState::refill_all_ammo`],
//!   [`CombatState::set_god`], [`CombatState::respawn`].
//! - NPC runtime: implement [`CombatTargets`] (`raycast`, `apply_damage`,
//!   `target_center`, `targets_in_radius`) and pass `&mut registry` to
//!   [`CombatState::step`]; incoming NPC damage uses
//!   [`CombatState::apply_player_damage`].
//!
//! # Determinism
//!
//! Spread, pellet directions and recoil yaw come from one seeded
//! [`CombatRng`] (`CombatState::with_seed` / `set_seed`), so tests replay
//! bit-identically.

#![forbid(unsafe_code)]

pub mod rng;
pub mod state;
pub mod suit;
pub mod trace;
pub mod vitals;
pub mod weapon;

pub use rng::{CombatRng, spread_direction, view_basis};
pub use state::{
    CombatCarry, CombatEvent, CombatSnapshot, CombatState, DRY_FIRE_DELAY, FrameInput,
    GRENADE_FRICTION, GRENADE_GRAVITY, GRENADE_RESTITUTION, Grenade, HIT_MARKER_TIME,
    KILL_MARKER_TIME, MAX_CATCHUP_DT, MAX_GRENADES, MAX_PROJECTILES, RPG_HOMING_TURN_RATE,
    WeaponSound,
};
pub use suit::{
    AUX_CHARGE_PER_SEC, BREATHER_DRAIN_PER_SEC, DEVICE_OFF_DRAIN_SECS, FLASHLIGHT_DRAIN_PER_SEC,
    FLASHLIGHT_MIN_AUX, FlashlightToggle, MAX_AUX_POWER, RECHARGE_DELAY_SECS, SPRINT_DRAIN_PER_SEC,
    SPRINT_MIN_AUX, SuitInput, SuitState, SuitStep,
};
pub use trace::{
    CombatTargets, DamageEvent, DamageResult, DamageType, NoTargets, NoWorld, SurfaceKind,
    TargetHit, TargetId, WorldHit, WorldTrace,
};
pub use vitals::{
    ARMOR_BONUS, ARMOR_RATIO, DEFAULT_RESPAWN_DELAY, PLAYER_MAX_ARMOR, PLAYER_MAX_HEALTH,
    PlayerDamage, PlayerVitals,
};
pub use weapon::{
    AR2_CLIP_SIZE, AR2_DAMAGE, AR2_FIRE_INTERVAL, AR2_ORB_DAMAGE, AR2_ORB_FUSE, AR2_ORB_INTERVAL,
    AR2_ORB_LAUNCH_SPEED, AR2_ORB_RADIUS, AR2_RANGE, AR2_RELOAD_TIME, AccuracyModel, AmmoType,
    AttackDef, AttackKind, CROSSBOW_CLIP_SIZE, CROSSBOW_DAMAGE, CROSSBOW_FIRE_INTERVAL,
    CROSSBOW_RANGE, CROSSBOW_RELOAD_TIME, CROSSBOW_SPREAD_HALF_DEG, CROWBAR_DAMAGE,
    CROWBAR_FIRE_INTERVAL, CROWBAR_RANGE, FRAG_DAMAGE, FRAG_FIRE_INTERVAL, FRAG_FUSE,
    FRAG_LAUNCH_SPEED, FRAG_RADIUS, Falloff, GRAVITY_GUN_FIRE_INTERVAL, GRAVITY_GUN_RANGE,
    MAG357_CLIP_SIZE, MAG357_DAMAGE, MAG357_FIRE_INTERVAL, MAG357_RANGE, MAG357_RELOAD_TIME,
    PISTOL_CLIP_SIZE, PISTOL_DAMAGE, PISTOL_FIRE_INTERVAL, PISTOL_RANGE, PISTOL_RELOAD_TIME,
    ParsedWeaponScript, ProjectileKind, RPG_BLAST_DAMAGE, RPG_BLAST_RADIUS, RPG_CLIP_SIZE,
    RPG_DIRECT_DAMAGE, RPG_FIRE_INTERVAL, RPG_FUSE, RPG_HOMING_TURN_RATE_DEG, RPG_LAUNCH_SPEED,
    RPG_RELOAD_TIME, Recoil, SHOTGUN_ALT_FIRE_INTERVAL, SHOTGUN_CLIP_SIZE, SHOTGUN_DAMAGE,
    SHOTGUN_FIRE_INTERVAL, SHOTGUN_PELLETS_PRIMARY, SHOTGUN_PELLETS_SECONDARY, SHOTGUN_RANGE,
    SHOTGUN_SHELL_TIME, SHOTGUN_SPREAD_HALF_DEG, SMG1_CLIP_SIZE, SMG1_DAMAGE, SMG1_FIRE_INTERVAL,
    SMG1_GRENADE_DAMAGE, SMG1_GRENADE_FUSE, SMG1_GRENADE_INTERVAL, SMG1_GRENADE_LAUNCH_SPEED,
    SMG1_GRENADE_RADIUS, SMG1_RANGE, SMG1_RELOAD_TIME, ScriptError, ScriptLoadReport,
    ScriptProvenance, WEAPON_MANIFEST_PATH, WeaponCatalog, WeaponDef, WeaponId,
    parse_weapon_manifest, parse_weapon_script,
};
