//! Core AI enums shared by the config, schedule and runtime modules.

/// Supported HL2 NPC classes in this slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NpcClass {
    Zombie,
    Combine,
    Headcrab,
    Antlion,
    /// `npc_metropolice`: pistol / stunstick civil protection officer.
    Metropolice,
    /// `npc_citizen`: allied follower (flees/follows the player, no attacks).
    Citizen,
    /// `npc_vortigaunt`: allied follower with ranged vortex lightning; turns
    /// hostile if the player damages it.
    Vortigaunt,
    /// `npc_turret_floor`: stationary deployable floor turret.
    TurretFloor,
    /// `npc_manhack`: flying saw-blade drone that explodes on death.
    Manhack,
    /// `npc_fastzombie`: fast melee zombie variant.
    FastZombie,
    /// `npc_poisonzombie`: tough zombie with a ranged toxic spit.
    PoisonZombie,
    /// `npc_zombie_torso`: slow crawling torso.
    ZombieTorso,
    /// `npc_rollermine`: fast rolling melee mine.
    Rollermine,
}

impl NpcClass {
    /// Total number of supported classes.
    pub const COUNT: usize = 13;
    /// Every supported class in stable slot order.
    pub const ALL: [NpcClass; Self::COUNT] = [
        Self::Zombie,
        Self::Combine,
        Self::Headcrab,
        Self::Antlion,
        Self::Metropolice,
        Self::Citizen,
        Self::Vortigaunt,
        Self::TurretFloor,
        Self::Manhack,
        Self::FastZombie,
        Self::PoisonZombie,
        Self::ZombieTorso,
        Self::Rollermine,
    ];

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
            "npc_metropolice" => Some(Self::Metropolice),
            "npc_citizen" => Some(Self::Citizen),
            "npc_vortigaunt" | "npc_vortigaunt_slave" => Some(Self::Vortigaunt),
            "npc_turret_floor" => Some(Self::TurretFloor),
            "npc_manhack" => Some(Self::Manhack),
            "npc_fastzombie" => Some(Self::FastZombie),
            "npc_poisonzombie" => Some(Self::PoisonZombie),
            "npc_zombie_torso" => Some(Self::ZombieTorso),
            "npc_rollermine" => Some(Self::Rollermine),
            _ => None,
        }
    }

    /// Stable slot index (`0..COUNT`) for placeholder tables.
    pub fn index(self) -> usize {
        match self {
            Self::Zombie => 0,
            Self::Combine => 1,
            Self::Headcrab => 2,
            Self::Antlion => 3,
            Self::Metropolice => 4,
            Self::Citizen => 5,
            Self::Vortigaunt => 6,
            Self::TurretFloor => 7,
            Self::Manhack => 8,
            Self::FastZombie => 9,
            Self::PoisonZombie => 10,
            Self::ZombieTorso => 11,
            Self::Rollermine => 12,
        }
    }

    pub fn classname(self) -> &'static str {
        match self {
            Self::Zombie => "npc_zombie",
            Self::Combine => "npc_combine_s",
            Self::Headcrab => "npc_headcrab",
            Self::Antlion => "npc_antlion",
            Self::Metropolice => "npc_metropolice",
            Self::Citizen => "npc_citizen",
            Self::Vortigaunt => "npc_vortigaunt",
            Self::TurretFloor => "npc_turret_floor",
            Self::Manhack => "npc_manhack",
            Self::FastZombie => "npc_fastzombie",
            Self::PoisonZombie => "npc_poisonzombie",
            Self::ZombieTorso => "npc_zombie_torso",
            Self::Rollermine => "npc_rollermine",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Zombie => "zombie",
            Self::Combine => "combine",
            Self::Headcrab => "headcrab",
            Self::Antlion => "antlion",
            Self::Metropolice => "metropolice",
            Self::Citizen => "citizen",
            Self::Vortigaunt => "vortigaunt",
            Self::TurretFloor => "turret_floor",
            Self::Manhack => "manhack",
            Self::FastZombie => "fastzombie",
            Self::PoisonZombie => "poisonzombie",
            Self::ZombieTorso => "zombie_torso",
            Self::Rollermine => "rollermine",
        }
    }
}

/// Relationship to the player: hostiles acquire the player on sight, allies
/// follow the player and only fight back when damaged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Faction {
    Hostile,
    Ally,
}

/// Debug/behaviour state (Source `NPC_STATE_*` collapsed to the slice).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpcState {
    Idle,
    Alert,
    Chase,
    Attack,
    Dead,
    /// Allied follower moving toward / staying near the player.
    Follow,
}

impl NpcState {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Alert => "alert",
            Self::Chase => "chase",
            Self::Attack => "attack",
            Self::Dead => "dead",
            Self::Follow => "follow",
        }
    }
}

/// Coarse activity requested by schedules (animation selection hook).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NpcActivity {
    Idle,
    Walk,
    Run,
    Attack,
    Dead,
    /// Turret deployed / scanning.
    Deploy,
    /// Turret retracted / hidden.
    Hide,
}

impl NpcActivity {
    pub fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Walk => "walk",
            Self::Run => "run",
            Self::Attack => "attack",
            Self::Dead => "dead",
            Self::Deploy => "deploy",
            Self::Hide => "hide",
        }
    }
}

/// Attack delivery kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttackKind {
    Melee,
    Hitscan,
    /// Vortigaunt lightning / toxic spit style energy attack.
    Energy,
}
