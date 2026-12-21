//! Interactable HL2 map entities: movable physics props, automatic item
//! pickups (medkit/health vial/battery/ammo/weapons), hold-Use wall stations
//! (health/suit chargers, ammo crates), breakable crates/props/brushes with
//! loot + debris, combat-target queries, and `trigger_changelevel` landmark
//! landing resolution.
//!
//! Headless and deterministic (no GPU, renderer or window dependencies). The
//! app layer (`crates/app/src/interact.rs`) loads real MDL models for the
//! renderables and bridges [`InteractEvent`]s to `AppCombat`, the entity
//! output system and the HUD.

#![forbid(unsafe_code)]

pub mod changelevel;
pub mod despawn;
pub mod pickups;
pub mod world;

pub use changelevel::{
    LANDMARK_NUDGE_HEIGHT, MAX_LANDMARK_NUDGES, TransitionSpawn, find_landmark,
    resolve_landmark_spawn, transition_volumes,
};
pub use despawn::{DespawnPolicy, DespawnTracker, VIEW_HYSTERESIS_MARGIN, ViewCull};
pub use pickups::{
    AMMO_CRATE_COOLDOWN, BATTERY_AMOUNT, CHARGER_DEFAULT_SUPPLY, CHARGER_RATE_PER_SEC,
    HEALTHKIT_AMOUNT, HEALTHVIAL_AMOUNT, LootSpec, PickupKind, PickupOutcome, SUIT_AMOUNT,
    StationKind, ammo_crate_profile, apply_pickup, weapon_ammo,
};
pub use world::{
    BROKEN_DEBRIS_LIFETIME, BRUSH_CONCRETE_DEBRIS_MODELS, BRUSH_METAL_DEBRIS_MODELS, BreakableInfo,
    BrokenRemain, DEBRIS_MODEL, Debris, EXPLOSIVE_BURN_TIME, EXPLOSIVE_DAMAGE,
    EXPLOSIVE_DEFAULT_HEALTH, EXPLOSIVE_IGNITE_DAMAGE_FRACTION, EXPLOSIVE_IMPACT_MIN_MOMENTUM,
    EXPLOSIVE_IMPACT_MIN_SPEED, EXPLOSIVE_RADIUS, GRAVITY, InteractEvent, InteractSummary,
    InteractWorld, PICKUP_INFLATE, PICKUP_REJECT_COOLDOWN, PROP_GROUND_FRICTION, PROP_MAX_SPEED,
    PROP_RESTITUTION, PROP_SLEEP_ANGVEL, PROP_SLEEP_SPEED, PROP_SLEEP_TIME, PhysicsProp, Pickup,
    PlayerContact, STATION_USE_RANGE, Station, TARGET_TAG, TargetCategory, Vitals,
    broken_debris_models, brush_debris_models, damaged_stage_model, decode_interact_target,
    explosive_impact_detonates, heuristic_prop_bounds, interact_target_id, prop_is_explosive,
    required_models,
};
