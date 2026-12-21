//! Item pickups, loot specs, wall stations and their combat-state effects.
//!
//! Pickups are automatic on touch/proximity (`apply_pickup` applies them to a
//! [`CombatState`]); wall stations (`item_healthcharger`, `item_suitcharger`)
//! require holding Use and dispense continuously; `item_ammo_crate` dispenses
//! an ammo batch on Use with a cooldown.

use engine_combat::{AmmoType, CombatState, WeaponId};
use glam::Vec3;

/// Health restored by the standard HL2 medkit pickup.
pub const HEALTHKIT_AMOUNT: f32 = 25.0;
/// Health restored by a health vial.
pub const HEALTHVIAL_AMOUNT: f32 = 10.0;
/// Suit armor added by a battery pickup.
pub const BATTERY_AMOUNT: f32 = 15.0;
/// Suit armor added by the HEV suit pickup.
pub const SUIT_AMOUNT: f32 = 100.0;
/// Base charge rate of a wall charger (health or armor per second, before
/// the entity's `Adjustment` multiplier).
pub const CHARGER_RATE_PER_SEC: f32 = 25.0;
/// Default charge supply of a wall charger when the map has no `MaxSupply`.
pub const CHARGER_DEFAULT_SUPPLY: f32 = 100.0;
/// Cooldown between ammo-crate dispenses.
pub const AMMO_CRATE_COOLDOWN: f32 = 0.8;

/// A collectible item kind. Loot tables reuse the same descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickupKind {
    HealthKit,
    HealthVial,
    Battery,
    Suit,
    Ammo(AmmoType, u32),
    Weapon(WeaponId),
    /// `item_dynamic_resupply` crate contents resolved deterministically.
    DynamicResupply,
}

impl PickupKind {
    /// Default world model for this pickup (HL2 shipped model paths).
    pub fn model(self) -> &'static str {
        match self {
            PickupKind::HealthKit => "models/items/healthkit.mdl",
            PickupKind::HealthVial => "models/healthvial.mdl",
            PickupKind::Battery => "models/items/battery.mdl",
            PickupKind::Suit => "models/items/hevsuit.mdl",
            PickupKind::Ammo(AmmoType::Pistol, _) => "models/items/boxmrounds.mdl",
            PickupKind::Ammo(AmmoType::Smg1, _) => "models/items/boxsrounds.mdl",
            PickupKind::Ammo(AmmoType::Buckshot, _) => "models/items/boxbuckshot.mdl",
            PickupKind::Ammo(AmmoType::Smg1Grenade, _) => "models/items/grenadeammo.mdl",
            PickupKind::Ammo(AmmoType::Mag357, _) => "models/items/357ammo.mdl",
            PickupKind::Ammo(AmmoType::Ar2, _) => "models/items/combine_rifle_cartridge01.mdl",
            PickupKind::Ammo(AmmoType::Ar2AltFire, _) => "models/items/combine_rifle_ammo01.mdl",
            PickupKind::Ammo(AmmoType::Crossbow, _) => "models/items/crossbowrounds.mdl",
            PickupKind::Ammo(AmmoType::Rpg, _) => "models/items/rocket_small.mdl",
            PickupKind::Ammo(AmmoType::Grenade, _) => "models/items/grenadeammo.mdl",
            PickupKind::Weapon(id) => id.default_worldmodel(),
            PickupKind::DynamicResupply => "models/items/healthkit.mdl",
        }
    }

    /// Short label for logs/dumps.
    pub fn label(self) -> String {
        match self {
            PickupKind::HealthKit => "healthkit".to_string(),
            PickupKind::HealthVial => "healthvial".to_string(),
            PickupKind::Battery => "battery".to_string(),
            PickupKind::Suit => "suit".to_string(),
            PickupKind::Ammo(ammo, n) => format!("ammo_{}({n})", ammo.tag()),
            PickupKind::Weapon(id) => id.classname().to_string(),
            PickupKind::DynamicResupply => "dynamic_resupply".to_string(),
        }
    }

    /// Parse an HL2 item entity classname / `ItemClass` key into a pickup.
    /// Unsupported classes return `None`.
    pub fn from_classname(classname: &str) -> Option<Self> {
        let lower = classname.trim().to_ascii_lowercase();
        let kind = match lower.as_str() {
            "item_healthkit" => PickupKind::HealthKit,
            "item_healthvial" => PickupKind::HealthVial,
            "item_battery" => PickupKind::Battery,
            "item_suit" => PickupKind::Suit,
            "item_ammo_pistol" => PickupKind::Ammo(AmmoType::Pistol, 30),
            "item_ammo_pistol_large" | "item_box_srounds" => PickupKind::Ammo(AmmoType::Pistol, 60),
            "item_ammo_smg1" => PickupKind::Ammo(AmmoType::Smg1, 45),
            "item_ammo_smg1_large" | "item_box_mrounds" => PickupKind::Ammo(AmmoType::Smg1, 90),
            "item_ammo_shotgun" | "item_box_buckshot" => PickupKind::Ammo(AmmoType::Buckshot, 12),
            "item_ammo_smg1_grenade" => PickupKind::Ammo(AmmoType::Smg1Grenade, 1),
            "item_ammo_ar2" => PickupKind::Ammo(AmmoType::Ar2, 30),
            "item_ammo_ar2_large" => PickupKind::Ammo(AmmoType::Ar2, 60),
            "item_ammo_ar2_altfire" | "item_ar2_grenade" => {
                PickupKind::Ammo(AmmoType::Ar2AltFire, 1)
            }
            "item_ammo_crossbow" => PickupKind::Ammo(AmmoType::Crossbow, 5),
            "item_ammo_357" | "item_box_lrounds" => PickupKind::Ammo(AmmoType::Mag357, 6),
            "item_ammo_357_large" => PickupKind::Ammo(AmmoType::Mag357, 12),
            "item_rpg_round" | "item_ammo_rocket" => PickupKind::Ammo(AmmoType::Rpg, 1),
            "item_ammo_grenade" => PickupKind::Ammo(AmmoType::Grenade, 1),
            "item_dynamic_resupply" => PickupKind::DynamicResupply,
            "weapon_crowbar" => PickupKind::Weapon(WeaponId::Crowbar),
            "weapon_pistol" => PickupKind::Weapon(WeaponId::Pistol),
            "weapon_357" => PickupKind::Weapon(WeaponId::Mag357),
            "weapon_smg1" => PickupKind::Weapon(WeaponId::Smg1),
            "weapon_ar2" => PickupKind::Weapon(WeaponId::Ar2),
            "weapon_shotgun" => PickupKind::Weapon(WeaponId::Shotgun),
            "weapon_crossbow" => PickupKind::Weapon(WeaponId::Crossbow),
            "weapon_rpg" => PickupKind::Weapon(WeaponId::Rpg),
            "weapon_frag" => PickupKind::Weapon(WeaponId::FragGrenade),
            "weapon_physcannon" => PickupKind::Weapon(WeaponId::GravityGun),
            _ => return None,
        };
        Some(kind)
    }

    /// Fallback local bounds around the entity origin for proximity pickup
    /// when the real MDL bounds are unavailable (synthetic tests / no db).
    pub fn fallback_bounds(self) -> (Vec3, Vec3) {
        let half = match self {
            PickupKind::HealthKit | PickupKind::HealthVial | PickupKind::Battery => {
                Vec3::new(18.0, 18.0, 18.0)
            }
            PickupKind::Suit => Vec3::new(24.0, 24.0, 30.0),
            PickupKind::Ammo(_, _) => Vec3::new(14.0, 14.0, 12.0),
            PickupKind::Weapon(WeaponId::Crowbar) => Vec3::new(32.0, 12.0, 8.0),
            PickupKind::Weapon(_) => Vec3::new(24.0, 12.0, 10.0),
            PickupKind::DynamicResupply => Vec3::new(18.0, 18.0, 18.0),
        };
        (-half, half)
    }
}

/// Crate loot descriptor parsed from `ItemClass` / `ItemCount`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LootSpec {
    /// Drop `count` copies of one pickup kind.
    Items(PickupKind, u32),
    /// `item_dynamic_resupply`: deterministic alternating health/ammo drops.
    DynamicResupply(u32),
}

impl LootSpec {
    pub fn from_keys(item_class: Option<&str>, item_count: u32) -> Self {
        let count = item_count.max(1);
        match item_class
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(PickupKind::from_classname)
        {
            Some(PickupKind::DynamicResupply) | None => LootSpec::DynamicResupply(count),
            Some(kind) => LootSpec::Items(kind, count),
        }
    }

    /// Expand into the concrete pickup list spawned when the container breaks.
    pub fn resolve(self) -> Vec<PickupKind> {
        match self {
            LootSpec::Items(kind, count) => vec![kind; count.max(1) as usize],
            LootSpec::DynamicResupply(count) => (0..count.max(1) as usize)
                .map(|i| {
                    if i % 2 == 0 {
                        PickupKind::HealthKit
                    } else {
                        PickupKind::Ammo(AmmoType::Smg1, 45)
                    }
                })
                .collect(),
        }
    }
}

/// Wall/use station kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StationKind {
    /// `item_healthcharger` / `func_healthcharger` / `func_recharge`: hold
    /// Use to restore health.
    HealthCharger,
    /// `item_suitcharger`: hold Use to restore suit armor.
    SuitCharger,
    /// `item_ammo_crate`: press/hold Use for an ammo batch with cooldown.
    AmmoCrate,
}

impl StationKind {
    pub fn label(self) -> &'static str {
        match self {
            StationKind::HealthCharger => "healthcharger",
            StationKind::SuitCharger => "suitcharger",
            StationKind::AmmoCrate => "ammo_crate",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            StationKind::HealthCharger => "models/props_combine/health_charger001.mdl",
            StationKind::SuitCharger => "models/props_combine/suit_charger001.mdl",
            StationKind::AmmoCrate => "models/items/ammocrate_smg1.mdl",
        }
    }

    pub fn from_classname(classname: &str) -> Option<Self> {
        match classname.trim().to_ascii_lowercase().as_str() {
            "item_healthcharger" | "func_healthcharger" | "func_recharge" | "item_recharge" => {
                Some(StationKind::HealthCharger)
            }
            "item_suitcharger" => Some(StationKind::SuitCharger),
            "item_ammo_crate" => Some(StationKind::AmmoCrate),
            _ => None,
        }
    }
}

/// Result of a successful pickup application.
#[derive(Debug, Clone, PartialEq)]
pub struct PickupOutcome {
    /// HUD toast text (`+10 HEALTH`, `+30 PISTOL AMMO`, ...).
    pub text: String,
    pub kind: PickupKind,
}

/// Apply one pickup to the player's combat state. Returns `None` when the
/// pickup cannot be consumed (health/armor/ammo already full, weapon already
/// owned with full ammo) so the caller leaves it in the world.
pub fn apply_pickup(kind: PickupKind, state: &mut CombatState) -> Option<PickupOutcome> {
    match kind {
        PickupKind::HealthKit => heal_outcome(kind, state, HEALTHKIT_AMOUNT),
        PickupKind::HealthVial => heal_outcome(kind, state, HEALTHVIAL_AMOUNT),
        PickupKind::Battery => armor_outcome(kind, state, BATTERY_AMOUNT),
        PickupKind::Suit => suit_outcome(kind, state),
        PickupKind::Ammo(ammo, amount) => {
            let added = state.give_ammo(ammo, amount);
            (added > 0).then(|| PickupOutcome {
                text: format!("{added} {} AMMO", ammo.label()),
                kind,
            })
        }
        PickupKind::Weapon(id) => {
            if state.has_weapon(id) {
                if let Some((ammo, amount)) = weapon_ammo(id) {
                    let added = state.give_ammo(ammo, amount);
                    (added > 0).then(|| PickupOutcome {
                        text: format!("{added} {} AMMO", ammo.label()),
                        kind,
                    })
                } else {
                    None
                }
            } else {
                state.give_weapon(id);
                Some(PickupOutcome {
                    text: id.label().to_ascii_uppercase(),
                    kind,
                })
            }
        }
        PickupKind::DynamicResupply => {
            if state.vitals().health < state.vitals().max_health * 0.6 {
                heal_outcome(PickupKind::HealthKit, state, HEALTHKIT_AMOUNT)
            } else {
                let added = state.give_ammo(AmmoType::Smg1, 45);
                if added > 0 {
                    Some(PickupOutcome {
                        text: format!("{added} SMG1 AMMO"),
                        kind: PickupKind::DynamicResupply,
                    })
                } else {
                    heal_outcome(PickupKind::HealthKit, state, HEALTHKIT_AMOUNT)
                }
            }
        }
    }
}

fn heal_outcome(kind: PickupKind, state: &mut CombatState, amount: f32) -> Option<PickupOutcome> {
    let healed = state.heal_player(amount);
    (healed > 0.0).then(|| PickupOutcome {
        text: format!("+{healed:.0} HEALTH"),
        kind,
    })
}

fn armor_outcome(kind: PickupKind, state: &mut CombatState, amount: f32) -> Option<PickupOutcome> {
    let before = state.vitals().armor;
    let added = state.give_player_armor(amount);
    if added <= 0.0 {
        return None;
    }
    let text = if kind == PickupKind::Suit && before <= 0.0 && added >= SUIT_AMOUNT - 0.01 {
        "HEV SUIT".to_string()
    } else {
        format!("+{added:.0} BATTERY")
    };
    Some(PickupOutcome { text, kind })
}

/// `item_suit`: equips the HEV suit (initialising the separate 0..100 aux
/// power resource) and keeps the existing +100 armor/battery grant. Even if
/// armor is already full, a first-time suit pickup is still accepted so the
/// player cannot be locked out of sprint/flashlight/aux.
fn suit_outcome(kind: PickupKind, state: &mut CombatState) -> Option<PickupOutcome> {
    let before = state.vitals().armor;
    let newly_equipped = state.grant_suit();
    let added = state.give_player_armor(SUIT_AMOUNT);
    if !newly_equipped && added <= 0.0 {
        return None;
    }
    let text = if newly_equipped || (before <= 0.0 && added >= SUIT_AMOUNT - 0.01) {
        "HEV SUIT".to_string()
    } else {
        format!("+{added:.0} BATTERY")
    };
    Some(PickupOutcome { text, kind })
}

/// Ammo pool and batch granted when a duplicate weapon is picked up.
pub fn weapon_ammo(id: WeaponId) -> Option<(AmmoType, u32)> {
    match id {
        WeaponId::Crowbar | WeaponId::GravityGun => None,
        WeaponId::Pistol => Some((AmmoType::Pistol, 18)),
        WeaponId::Mag357 => Some((AmmoType::Mag357, 6)),
        WeaponId::Smg1 => Some((AmmoType::Smg1, 45)),
        WeaponId::Ar2 => Some((AmmoType::Ar2, 30)),
        WeaponId::Shotgun => Some((AmmoType::Buckshot, 6)),
        WeaponId::Crossbow => Some((AmmoType::Crossbow, 5)),
        WeaponId::Rpg => Some((AmmoType::Rpg, 1)),
        WeaponId::FragGrenade => Some((AmmoType::Grenade, 1)),
    }
}

/// Map the HL2 `AmmoType` key on `item_ammo_crate` (and similar) into the
/// engine-combat ammo pool plus model path / dispense batch.
pub fn ammo_crate_profile(ammo_type_key: i64) -> (AmmoType, u32, &'static str) {
    match ammo_type_key {
        // HL2 item_ammo_crate AmmoType values: 1 = 9mm, 2 = .357,
        // 3 = SMG1, 4 = AR2, 5 = buckshot, 6 = SMG1 grenade, 7 = rockets,
        // 8 = AR2 alt-fire energy balls.
        1 => (AmmoType::Pistol, 40, "models/items/ammocrate_smg1.mdl"),
        2 => (AmmoType::Mag357, 12, "models/items/ammocrate_smg1.mdl"),
        3 => (AmmoType::Smg1, 60, "models/items/ammocrate_smg1.mdl"),
        4 => (AmmoType::Ar2, 30, "models/items/ammocrate_ar2.mdl"),
        5 => (AmmoType::Buckshot, 20, "models/items/ammocrate_smg1.mdl"),
        6 => (
            AmmoType::Smg1Grenade,
            2,
            "models/items/ammocrate_grenade.mdl",
        ),
        7 => (AmmoType::Rpg, 1, "models/items/ammocrate_rockets.mdl"),
        8 => (
            AmmoType::Ar2AltFire,
            1,
            "models/items/ammocrate_rockets.mdl",
        ),
        _ => (AmmoType::Pistol, 40, "models/items/ammocrate_smg1.mdl"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_combat::{CombatRng, WeaponCatalog};

    fn state() -> CombatState {
        CombatState::with_seed(WeaponCatalog::builtin(), CombatRng::DEFAULT_SEED)
    }

    #[test]
    fn suit_pickup_grants_hev_suit_aux_and_keeps_battery_behavior() {
        let mut s = state();
        assert!(!s.has_suit());
        let out = apply_pickup(PickupKind::Suit, &mut s).expect("suit pickup");
        assert_eq!(out.text, "HEV SUIT");
        assert!(s.has_suit());
        assert!((s.vitals().armor - SUIT_AMOUNT).abs() < 1e-4);
        assert!((s.snapshot().aux_power - engine_combat::MAX_AUX_POWER).abs() < 1e-4);
        // Duplicate suit with full armor is refused (existing behavior),
        // and does not reset aux power.
        s.set_aux_power(37.0);
        assert!(apply_pickup(PickupKind::Suit, &mut s).is_none());
        assert!((s.snapshot().aux_power - 37.0).abs() < 1e-4);
        // Duplicate suit with damaged armor adds battery without resetting aux.
        s.apply_player_damage(40.0, engine_combat::DamageType::Bullet);
        let armor_before = s.vitals().armor;
        let out = apply_pickup(PickupKind::Suit, &mut s).expect("battery top-up");
        assert!(out.text.contains("BATTERY"), "{}", out.text);
        assert!(s.vitals().armor > armor_before);
        assert!((s.snapshot().aux_power - 37.0).abs() < 1e-4);
        // A first-time suit pickup is accepted even with full armor.
        let mut armored = state();
        armored.give_player_armor(100.0);
        let out = apply_pickup(PickupKind::Suit, &mut armored).expect("suit with full armor");
        assert_eq!(out.text, "HEV SUIT");
        assert!(armored.has_suit());
        assert!((armored.snapshot().aux_power - engine_combat::MAX_AUX_POWER).abs() < 1e-4);
    }

    #[test]
    fn pickup_effects_respect_caps_and_weapons() {
        let mut s = state();
        // Full health: medkit refused.
        assert!(apply_pickup(PickupKind::HealthKit, &mut s).is_none());
        s.apply_player_damage(40.0, engine_combat::DamageType::Bullet);
        let out = apply_pickup(PickupKind::HealthKit, &mut s).expect("heals");
        assert!(out.text.contains("HEALTH"), "{}", out.text);
        assert!((s.vitals().health - 85.0).abs() < 1e-4);
        // Vial finishes the heal.
        let out = apply_pickup(PickupKind::HealthVial, &mut s).expect("heals");
        assert!(out.text.contains("HEALTH"));
        // Battery adds armor up to cap.
        let out = apply_pickup(PickupKind::Battery, &mut s).expect("armor");
        assert!(out.text.contains("BATTERY"), "{}", out.text);
        assert!((s.vitals().armor - 15.0).abs() < 1e-4);
        // Ammo adds reserve; full reserve refuses.
        let out = apply_pickup(PickupKind::Ammo(AmmoType::Pistol, 30), &mut s).expect("ammo");
        assert!(out.text.contains("PISTOL AMMO"), "{}", out.text);
        assert_eq!(s.reserve(AmmoType::Pistol), 30);
        let mut full = state();
        full.give_ammo(AmmoType::Pistol, 999);
        assert!(apply_pickup(PickupKind::Ammo(AmmoType::Pistol, 30), &mut full).is_none());
        // Weapons: first pickup grants, duplicate converts to ammo.
        let out = apply_pickup(PickupKind::Weapon(WeaponId::Pistol), &mut s).expect("weapon");
        assert_eq!(out.text, "PISTOL");
        assert!(s.has_weapon(WeaponId::Pistol));
        // Duplicate weapon pickups convert into reserve ammo.
        let before = s.reserve(AmmoType::Pistol);
        let out = apply_pickup(PickupKind::Weapon(WeaponId::Pistol), &mut s).expect("ammo");
        assert!(out.text.contains("PISTOL AMMO"), "{}", out.text);
        assert!(s.reserve(AmmoType::Pistol) > before);
        // Classname parsing.
        assert_eq!(
            PickupKind::from_classname("item_healthkit"),
            Some(PickupKind::HealthKit)
        );
        assert_eq!(
            PickupKind::from_classname("weapon_smg1"),
            Some(PickupKind::Weapon(WeaponId::Smg1))
        );
        assert_eq!(
            PickupKind::from_classname("item_ammo_ar2"),
            Some(PickupKind::Ammo(AmmoType::Ar2, 30))
        );
        assert_eq!(
            PickupKind::from_classname("item_ammo_357"),
            Some(PickupKind::Ammo(AmmoType::Mag357, 6))
        );
        assert_eq!(
            PickupKind::from_classname("item_ammo_crossbow"),
            Some(PickupKind::Ammo(AmmoType::Crossbow, 5))
        );
        assert_eq!(
            PickupKind::from_classname("item_rpg_round"),
            Some(PickupKind::Ammo(AmmoType::Rpg, 1))
        );
        assert_eq!(
            PickupKind::from_classname("item_ar2_grenade"),
            Some(PickupKind::Ammo(AmmoType::Ar2AltFire, 1))
        );
        assert_eq!(
            PickupKind::from_classname("weapon_ar2"),
            Some(PickupKind::Weapon(WeaponId::Ar2))
        );
        assert_eq!(
            PickupKind::from_classname("weapon_physcannon"),
            Some(PickupKind::Weapon(WeaponId::GravityGun))
        );
        assert_eq!(
            PickupKind::from_classname("item_dynamic_resupply"),
            Some(PickupKind::DynamicResupply)
        );
        assert_eq!(PickupKind::from_classname("nope"), None);
        // Loot expansion.
        assert_eq!(
            LootSpec::from_keys(Some("item_healthkit"), 2).resolve(),
            vec![PickupKind::HealthKit, PickupKind::HealthKit]
        );
        let dyn_loot = LootSpec::from_keys(Some("item_dynamic_resupply"), 2).resolve();
        assert_eq!(dyn_loot.len(), 2);
        assert_eq!(dyn_loot[0], PickupKind::HealthKit);

        // Extended HL2 roster pickups map onto dedicated ammo pools/weapons.
        let mut s = state();
        let out = apply_pickup(PickupKind::Ammo(AmmoType::Ar2, 30), &mut s).expect("ar2 ammo");
        assert!(out.text.contains("AR2 AMMO"), "{}", out.text);
        assert_eq!(s.reserve(AmmoType::Ar2), 30);
        let out = apply_pickup(PickupKind::Weapon(WeaponId::Ar2), &mut s).expect("ar2");
        assert_eq!(out.text, "AR2 PULSE RIFLE");
        assert!(s.has_weapon(WeaponId::Ar2));
        assert_eq!(s.clip(WeaponId::Ar2), 30);
        let before = s.reserve(AmmoType::Ar2);
        let out = apply_pickup(PickupKind::Weapon(WeaponId::Ar2), &mut s).expect("dup ar2");
        assert!(out.text.contains("AR2 AMMO"), "{}", out.text);
        assert_eq!(s.reserve(AmmoType::Ar2), before + 30);
        // Frag grenade weapon grants one grenade; duplicate adds another.
        let out = apply_pickup(PickupKind::Weapon(WeaponId::FragGrenade), &mut s).expect("frag");
        assert_eq!(out.text, "FRAG GRENADE");
        assert_eq!(s.reserve(AmmoType::Grenade), 1);
        let out =
            apply_pickup(PickupKind::Weapon(WeaponId::FragGrenade), &mut s).expect("dup frag");
        assert!(out.text.contains("FRAG GRENADE AMMO"), "{}", out.text);
        assert_eq!(s.reserve(AmmoType::Grenade), 2);
        // Gravity gun duplicate grants no ammo.
        apply_pickup(PickupKind::Weapon(WeaponId::GravityGun), &mut s).expect("gravity gun");
        assert!(apply_pickup(PickupKind::Weapon(WeaponId::GravityGun), &mut s).is_none());
        // Models/labels for every extended pickup are non-empty.
        for kind in [
            PickupKind::Ammo(AmmoType::Mag357, 6),
            PickupKind::Ammo(AmmoType::Ar2AltFire, 1),
            PickupKind::Ammo(AmmoType::Crossbow, 5),
            PickupKind::Ammo(AmmoType::Rpg, 1),
            PickupKind::Ammo(AmmoType::Grenade, 1),
            PickupKind::Weapon(WeaponId::Mag357),
            PickupKind::Weapon(WeaponId::Crossbow),
            PickupKind::Weapon(WeaponId::Rpg),
            PickupKind::Weapon(WeaponId::GravityGun),
        ] {
            assert!(!kind.model().is_empty());
            assert!(!kind.label().is_empty());
        }
        // Ammo crate profiles for the extended pools.
        assert_eq!(ammo_crate_profile(2).0, AmmoType::Mag357);
        assert_eq!(ammo_crate_profile(4).0, AmmoType::Ar2);
        assert_eq!(ammo_crate_profile(7).0, AmmoType::Rpg);
        assert_eq!(ammo_crate_profile(8).0, AmmoType::Ar2AltFire);
        assert_eq!(
            PickupKind::from_classname("item_ammo_357_large"),
            Some(PickupKind::Ammo(AmmoType::Mag357, 12))
        );
        assert_eq!(
            PickupKind::from_classname("item_ammo_ar2_large"),
            Some(PickupKind::Ammo(AmmoType::Ar2, 60))
        );
        assert_eq!(
            PickupKind::from_classname("weapon_frag"),
            Some(PickupKind::Weapon(WeaponId::FragGrenade))
        );
        assert_eq!(
            PickupKind::from_classname("weapon_crossbow"),
            Some(PickupKind::Weapon(WeaponId::Crossbow))
        );
    }
}
