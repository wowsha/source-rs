//! Player health / armor / death / respawn state.
//!
//! Armor math follows Source's player damage rule (`ARMOR_RATIO = 0.2`,
//! `ARMOR_BONUS = 1.0`): while armor is available, 20% of incoming damage
//! reaches health and the other 80% is paid from armor 1:1, with Source's
//! minimum 1-point armor charge when any armor is present. If armor cannot
//! cover the absorbed portion, the remainder spills fully onto health.
//! `god` is the debug/Warning flag hook: damage is reported as blocked and
//! nothing changes.

use crate::trace::DamageType;

pub const PLAYER_MAX_HEALTH: f32 = 100.0;
pub const PLAYER_MAX_ARMOR: f32 = 100.0;
/// Fraction of incoming damage that still reaches health while armored.
pub const ARMOR_RATIO: f32 = 0.2;
/// Armor points consumed per point absorbed.
pub const ARMOR_BONUS: f32 = 1.0;
/// Default delay before an automatic respawn after death.
pub const DEFAULT_RESPAWN_DELAY: f32 = 2.5;

/// Result of applying damage to the player.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerDamage {
    pub raw: f32,
    pub damage_type: DamageType,
    pub health_damage: f32,
    pub armor_absorbed: f32,
    pub health_before: f32,
    pub health_after: f32,
    pub armor_before: f32,
    pub armor_after: f32,
    pub killed: bool,
    /// True when god mode or an already-dead player refused the damage.
    pub blocked: bool,
}

impl PlayerDamage {
    pub fn none(raw: f32, damage_type: DamageType, health: f32, armor: f32) -> Self {
        Self {
            raw,
            damage_type,
            health_damage: 0.0,
            armor_absorbed: 0.0,
            health_before: health,
            health_after: health,
            armor_before: armor,
            armor_after: armor,
            killed: false,
            blocked: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlayerVitals {
    pub health: f32,
    pub max_health: f32,
    /// Suit armor 0..=max_armor (HL2's battery percentage).
    pub armor: f32,
    pub max_armor: f32,
    /// Whether the HEV suit has been acquired (controls the health/suit HUD;
    /// sandbox sessions default to `true`, campaign Point Insertion starts
    /// without it until `item_suit` is picked up).
    pub has_suit: bool,
    pub alive: bool,
    /// Debug invulnerability hook (`god`).
    pub god: bool,
}

impl PlayerVitals {
    pub fn new() -> Self {
        Self {
            health: PLAYER_MAX_HEALTH,
            max_health: PLAYER_MAX_HEALTH,
            armor: 0.0,
            max_armor: PLAYER_MAX_ARMOR,
            has_suit: true,
            alive: true,
            god: false,
        }
    }

    pub fn with_armor(armor: f32) -> Self {
        let mut vitals = Self::new();
        vitals.armor = armor.clamp(0.0, vitals.max_armor);
        vitals
    }

    /// Apply damage. Returns the breakdown; never panics on non-finite or
    /// negative input (treated as zero).
    pub fn take_damage(&mut self, amount: f32, damage_type: DamageType) -> PlayerDamage {
        let raw = if amount.is_finite() {
            amount.max(0.0)
        } else {
            0.0
        };
        if !self.alive || self.god || raw <= 0.0 {
            return PlayerDamage::none(raw, damage_type, self.health, self.armor);
        }
        let health_before = self.health;
        let armor_before = self.armor;

        let mut health_damage = raw;
        let mut armor_absorbed = 0.0;
        if self.armor > 0.0 {
            let mut new_damage = raw * ARMOR_RATIO;
            let mut armor_cost = (raw - new_damage) * ARMOR_BONUS;
            // Source clamps tiny absorbs up to 1 armor point.
            if armor_cost < 1.0 {
                armor_cost = 1.0;
            }
            if armor_cost > self.armor {
                armor_cost = self.armor;
                new_damage = raw - armor_cost / ARMOR_BONUS;
                self.armor = 0.0;
            } else {
                self.armor -= armor_cost;
            }
            armor_absorbed = armor_cost;
            health_damage = new_damage.max(0.0);
        }

        self.health = (self.health - health_damage).max(0.0);
        let killed = self.health <= 0.0;
        if killed {
            self.alive = false;
        }
        PlayerDamage {
            raw,
            damage_type,
            health_damage,
            armor_absorbed,
            health_before,
            health_after: self.health,
            armor_before,
            armor_after: self.armor,
            killed,
            blocked: false,
        }
    }

    /// Heal up to `max_health`; returns the amount actually healed.
    pub fn heal(&mut self, amount: f32) -> f32 {
        if !self.alive || !amount.is_finite() || amount <= 0.0 {
            return 0.0;
        }
        let before = self.health;
        self.health = (self.health + amount).min(self.max_health);
        self.health - before
    }

    /// Add suit armor (battery pickup) up to `max_armor`; returns added.
    pub fn add_armor(&mut self, amount: f32) -> f32 {
        if !self.alive || !amount.is_finite() || amount <= 0.0 {
            return 0.0;
        }
        let before = self.armor;
        self.armor = (self.armor + amount).min(self.max_armor);
        self.armor - before
    }

    pub fn set_god(&mut self, on: bool) {
        self.god = on;
    }

    pub fn has_suit(&self) -> bool {
        self.has_suit
    }

    pub fn set_has_suit(&mut self, has_suit: bool) {
        self.has_suit = has_suit;
    }

    /// Reset for respawn: full health, empty armor, alive.
    pub fn respawn(&mut self) {
        self.health = self.max_health;
        self.armor = 0.0;
        self.alive = true;
    }
}

impl Default for PlayerVitals {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn armor_absorbs_eighty_percent_one_to_one() {
        let mut v = PlayerVitals::with_armor(100.0);
        let d = v.take_damage(50.0, DamageType::Bullet);
        assert!(!d.blocked && !d.killed);
        assert!((d.health_damage - 10.0).abs() < 1e-5, "{d:?}");
        assert!((d.armor_absorbed - 40.0).abs() < 1e-5, "{d:?}");
        assert!((v.health - 90.0).abs() < 1e-5);
        assert!((v.armor - 60.0).abs() < 1e-5);
        assert!((d.health_after - 90.0).abs() < 1e-5);
    }

    #[test]
    fn armor_depletion_spills_remainder_to_health() {
        let mut v = PlayerVitals::with_armor(10.0);
        let d = v.take_damage(50.0, DamageType::Bullet);
        assert_eq!(v.armor, 0.0);
        // 10 armor absorbs 10 damage (bonus 1.0) -> 40 to health.
        assert!((d.armor_absorbed - 10.0).abs() < 1e-5, "{d:?}");
        assert!((d.health_damage - 40.0).abs() < 1e-5, "{d:?}");
        assert!((v.health - 60.0).abs() < 1e-5);
    }

    #[test]
    fn god_mode_blocks_all_damage_and_death_stops_further_damage() {
        let mut v = PlayerVitals::new();
        v.set_god(true);
        let d = v.take_damage(500.0, DamageType::Explosive);
        assert!(d.blocked);
        assert_eq!(v.health, 100.0);
        assert!(v.alive);
        v.set_god(false);
        let lethal = v.take_damage(500.0, DamageType::Explosive);
        assert!(lethal.killed);
        assert!(!v.alive);
        assert_eq!(v.health, 0.0);
        let again = v.take_damage(10.0, DamageType::Bullet);
        assert!(again.blocked);
        v.respawn();
        assert!(v.alive);
        assert_eq!(v.health, 100.0);
        assert_eq!(v.armor, 0.0);
    }

    #[test]
    fn heal_and_armor_caps() {
        let mut v = PlayerVitals::new();
        v.health = 40.0;
        assert_eq!(v.heal(100.0), 60.0);
        assert_eq!(v.health, 100.0);
        assert_eq!(v.heal(10.0), 0.0);
        assert_eq!(v.add_armor(30.0), 30.0);
        assert_eq!(v.add_armor(100.0), 70.0);
        assert_eq!(v.armor, 100.0);
        assert_eq!(v.take_damage(-5.0, DamageType::Generic).health_damage, 0.0);
    }
}
