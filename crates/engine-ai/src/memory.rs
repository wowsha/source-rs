//! Enemy tracking / memory (Source `AI_EnemyInfo_t` simplified to the single
//! player enemy of the sandbox slice).

use engine_core::ids::EntityId;
use glam::Vec3;

/// Per-NPC enemy memory: LKP (last known position), last-seen timing,
/// reaction delay (`time_valid_enemy`) and damage retaliation timestamp.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnemyMemory {
    pub enemy: Option<EntityId>,
    /// Last known position (extrapolated chase goal); updated while seen.
    pub last_known_pos: Option<Vec3>,
    /// Last position the enemy was actually seen at.
    pub last_seen_pos: Option<Vec3>,
    pub first_seen_time: f32,
    pub last_seen_time: f32,
    /// Earliest time at which the enemy may be selected (reaction delay).
    pub time_valid_enemy: f32,
    pub last_damage_time: f32,
    pub last_damage_amount: f32,
    /// Whether the NPC had line of sight at the last sense gather.
    pub seen_now: bool,
    /// True after contact was lost (used to emit the LostEnemy edge once).
    pub lost_reported: bool,
}

impl EnemyMemory {
    /// Forget the current enemy (on death/timeout).
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn has_enemy(&self) -> bool {
        self.enemy.is_some()
    }
}
