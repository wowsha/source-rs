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
            PickupKind::Weapon(WeaponId::Crowbar) => "models/weapons/w_crowbar.mdl",
            PickupKind::Weapon(WeaponId::Pistol) => "models/weapons/w_pistol.mdl",
            PickupKind::Weapon(WeaponId::Smg1) => "models/weapons/w_smg1.mdl",
            PickupKind::Weapon(WeaponId::Shotgun) => "models/weapons/w_shotgun.mdl",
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
            PickupKind::Ammo(ammo, n) => format!("ammo_{}({n})", ammo_tag(ammo)),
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
            "item_ammo_smg1" => PickupKind::Ammo(AmmoType::Smg1, 45),
            "item_ammo_shotgun" | "item_box_buckshot" => PickupKind::Ammo(AmmoType::Buckshot, 12),
            "item_ammo_smg1_grenade" => PickupKind::Ammo(AmmoType::Smg1Grenade, 1),
            // HL2 ammo types without a dedicated pool in engine-combat map
            // onto the closest modeled pool.
            "item_ammo_ar2" | "item_ammo_ar2_altfire" | "item_ammo_crossbow" => {
                PickupKind::Ammo(AmmoType::Smg1, 30)
            }
            "item_ammo_357" => PickupKind::Ammo(AmmoType::Pistol, 12),
            "item_dynamic_resupply" => PickupKind::DynamicResupply,
            "weapon_crowbar" => PickupKind::Weapon(WeaponId::Crowbar),
            "weapon_pistol" => PickupKind::Weapon(WeaponId::Pistol),
            "weapon_smg1" => PickupKind::Weapon(WeaponId::Smg1),
            "weapon_shotgun" => PickupKind::Weapon(WeaponId::Shotgun),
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
        PickupKind::Suit => armor_outcome(kind, state, SUIT_AMOUNT),
        PickupKind::Ammo(ammo, amount) => {
            let added = state.give_ammo(ammo, amount);
            (added > 0).then(|| PickupOutcome {
                text: format!("{added} {} AMMO", ammo_label(ammo)),
                kind,
            })
        }
        PickupKind::Weapon(id) => {
            if state.has_weapon(id) {
                let (ammo, amount) = weapon_ammo(id)?;
                let added = state.give_ammo(ammo, amount);
                (added > 0).then(|| PickupOutcome {
                    text: format!("{added} {} AMMO", ammo_label(ammo)),
                    kind,
                })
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

/// Ammo pool and batch granted when a duplicate weapon is picked up.
pub fn weapon_ammo(id: WeaponId) -> Option<(AmmoType, u32)> {
    match id {
        WeaponId::Crowbar => None,
        WeaponId::Pistol => Some((AmmoType::Pistol, 18)),
        WeaponId::Smg1 => Some((AmmoType::Smg1, 45)),
        WeaponId::Shotgun => Some((AmmoType::Buckshot, 6)),
    }
}

fn ammo_tag(ammo: AmmoType) -> &'static str {
    match ammo {
        AmmoType::Pistol => "pistol",
        AmmoType::Smg1 => "smg1",
        AmmoType::Buckshot => "buckshot",
        AmmoType::Smg1Grenade => "smg1_grenade",
    }
}

fn ammo_label(ammo: AmmoType) -> &'static str {
    match ammo {
        AmmoType::Pistol => "PISTOL",
        AmmoType::Smg1 => "SMG1",
        AmmoType::Buckshot => "BUCKSHOT",
        AmmoType::Smg1Grenade => "SMG GRENADE",
    }
}

/// Map the HL2 `AmmoType` key on `item_ammo_crate` (and similar) into the
/// engine-combat ammo pool plus model path / dispense batch.
pub fn ammo_crate_profile(ammo_type_key: i64) -> (AmmoType, u32, &'static str) {
    match ammo_type_key {
        // HL2 item_ammo_crate AmmoType values: 1 = 9mm, 2 = .357,
        // 3 = SMG1, 4 = AR2, 5 = buckshot, 6 = SMG1 grenade, 7 = rockets.
        // Pools without an engine-combat reserve map to the nearest one.
        1 => (AmmoType::Pistol, 40, "models/items/ammocrate_smg1.mdl"),
        2 => (AmmoType::Pistol, 12, "models/items/ammocrate_smg1.mdl"),
        3 => (AmmoType::Smg1, 60, "models/items/ammocrate_smg1.mdl"),
        4 => (AmmoType::Smg1, 60, "models/items/ammocrate_ar2.mdl"),
        5 => (AmmoType::Buckshot, 20, "models/items/ammocrate_smg1.mdl"),
        6 => (
            AmmoType::Smg1Grenade,
            2,
            "models/items/ammocrate_grenade.mdl",
        ),
        7 => (AmmoType::Smg1, 60, "models/items/ammocrate_rockets.mdl"),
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
            Some(PickupKind::Ammo(AmmoType::Smg1, 30))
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
    }
}
