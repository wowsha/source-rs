//! Condition bitset (Source `SCOND_*` collapsed to the slice).
//!
//! `CondBits` is a 256-bit set (`[u64; 4]`, mirroring Source's
//! `MAX_CONDITIONS 32*8` capacity) with named ids and helpers used by the
//! schedule interpreter's interrupt masks.

pub const COND_SEE_ENEMY: usize = 0;
pub const COND_NEW_ENEMY: usize = 1;
pub const COND_LOST_ENEMY: usize = 2;
pub const COND_HAVE_LOS: usize = 3;
pub const COND_ENEMY_DEAD: usize = 4;
pub const COND_ENEMY_UNREACHABLE: usize = 5;
pub const COND_CAN_MELEE_ATTACK1: usize = 6;
pub const COND_CAN_SHOOT: usize = 7;
pub const COND_TOO_CLOSE_TO_ATTACK: usize = 8;
pub const COND_LIGHT_DAMAGE: usize = 9;
pub const COND_HEAVY_DAMAGE: usize = 10;
pub const COND_IDLE_INTERRUPT: usize = 11;
pub const COND_TASK_FAILED: usize = 12;
pub const COND_HEARD_NOISE: usize = 13;
pub const COND_TACTICAL_MOVE: usize = 14;

pub const COND_COUNT: usize = 15;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CondBits([u64; 4]);

impl CondBits {
    pub const EMPTY: Self = Self([0; 4]);

    pub const fn bit(id: usize) -> Self {
        let mut words = [0u64; 4];
        if id < 256 {
            words[id / 64] |= 1u64 << (id % 64);
        }
        Self(words)
    }

    pub const fn union(self, other: Self) -> Self {
        Self([
            self.0[0] | other.0[0],
            self.0[1] | other.0[1],
            self.0[2] | other.0[2],
            self.0[3] | other.0[3],
        ])
    }

    pub fn set(&mut self, id: usize) {
        if id < 256 {
            self.0[id / 64] |= 1u64 << (id % 64);
        }
    }

    pub fn clear(&mut self, id: usize) {
        if id < 256 {
            self.0[id / 64] &= !(1u64 << (id % 64));
        }
    }

    pub fn contains(self, id: usize) -> bool {
        id < 256 && (self.0[id / 64] & (1u64 << (id % 64))) != 0
    }

    pub fn intersects(self, other: Self) -> bool {
        (self.0[0] & other.0[0]) != 0
            || (self.0[1] & other.0[1]) != 0
            || (self.0[2] & other.0[2]) != 0
            || (self.0[3] & other.0[3]) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == [0; 4]
    }

    /// Iterate set condition ids in ascending order (debug/tests).
    pub fn iter(self) -> impl Iterator<Item = usize> {
        (0..256).filter(move |id| self.contains(*id))
    }
}

pub fn condition_name(id: usize) -> &'static str {
    match id {
        COND_SEE_ENEMY => "COND_SEE_ENEMY",
        COND_NEW_ENEMY => "COND_NEW_ENEMY",
        COND_LOST_ENEMY => "COND_LOST_ENEMY",
        COND_HAVE_LOS => "COND_HAVE_LOS",
        COND_ENEMY_DEAD => "COND_ENEMY_DEAD",
        COND_ENEMY_UNREACHABLE => "COND_ENEMY_UNREACHABLE",
        COND_CAN_MELEE_ATTACK1 => "COND_CAN_MELEE_ATTACK1",
        COND_CAN_SHOOT => "COND_CAN_SHOOT",
        COND_TOO_CLOSE_TO_ATTACK => "COND_TOO_CLOSE_TO_ATTACK",
        COND_LIGHT_DAMAGE => "COND_LIGHT_DAMAGE",
        COND_HEAVY_DAMAGE => "COND_HEAVY_DAMAGE",
        COND_IDLE_INTERRUPT => "COND_IDLE_INTERRUPT",
        COND_TASK_FAILED => "COND_TASK_FAILED",
        COND_HEARD_NOISE => "COND_HEARD_NOISE",
        COND_TACTICAL_MOVE => "COND_TACTICAL_MOVE",
        _ => "COND_UNKNOWN",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitset_operations() {
        let mut bits = CondBits::EMPTY;
        assert!(bits.is_empty());
        bits.set(COND_SEE_ENEMY);
        bits.set(COND_HEAVY_DAMAGE);
        assert!(bits.contains(COND_SEE_ENEMY));
        assert!(!bits.contains(COND_LOST_ENEMY));
        let mask = CondBits::bit(COND_NEW_ENEMY).union(CondBits::bit(COND_HEAVY_DAMAGE));
        assert!(bits.intersects(mask));
        assert_eq!(
            bits.iter().collect::<Vec<_>>(),
            vec![COND_SEE_ENEMY, COND_HEAVY_DAMAGE]
        );
        bits.clear(COND_HEAVY_DAMAGE);
        assert!(!bits.intersects(mask));
        assert_eq!(
            condition_name(COND_CAN_MELEE_ATTACK1),
            "COND_CAN_MELEE_ATTACK1"
        );
    }
}
