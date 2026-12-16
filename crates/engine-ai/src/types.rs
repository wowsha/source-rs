//! Core AI enums shared by the config, schedule and runtime modules.

/// Supported HL2 NPC classes in this slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NpcClass {
    Zombie,
    Combine,
    Headcrab,
    Antlion,
}

impl NpcClass {
    /// Map a map entity classname (case-insensitive) to a supported class.
    /// Variants (`npc_headcrab_black`, ...) fold onto their base class.
    pub fn from_classname(classname: &str) -> Option<Self> {
        match classname.trim().to_ascii_lowercase().as_str() {
            "npc_zombie" => Some(Self::Zombie),
            "npc_combine_s" => Some(Self::Combine),
            "npc_headcrab" | "npc_headcrab_black" | "npc_headcrab_fast" | "npc_headcrab_poison" => {
                Some(Self::Headcrab)
            }
            "npc_antlion" | "npc_antlion_worker" => Some(Self::Antlion),
            _ => None,
        }
    }

    pub fn classname(self) -> &'static str {
        match self {
            Self::Zombie => "npc_zombie",
            Self::Combine => "npc_combine_s",
            Self::Headcrab => "npc_headcrab",
            Self::Antlion => "npc_antlion",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Zombie => "zombie",
            Self::Combine => "combine",
            Self::Headcrab => "headcrab",
            Self::Antlion => "antlion",
        }
    }
}

/// Debug/behaviour state (Source `NPC_STATE_*` collapsed to the slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpcState {
    Idle,
    Alert,
    Chase,
    Attack,
    Dead,
}

impl NpcState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Alert => "alert",
            Self::Chase => "chase",
            Self::Attack => "attack",
            Self::Dead => "dead",
        }
    }
}

/// Coarse activity requested by schedules (future animation selection hook).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpcActivity {
    Idle,
    Walk,
    Run,
    Attack,
    Dead,
}

impl NpcActivity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Run => "run",
            Self::Attack => "attack",
            Self::Dead => "dead",
        }
    }
}

/// Attack delivery kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttackKind {
    Melee,
    Hitscan,
}
