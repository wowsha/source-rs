//! Per-class NPC data tables (values derived from HL2 skill.cfg / SDK
//! hull tables, reimplemented as plain Rust constants).

use engine_core::collision::Hull;
use glam::Vec3;

use crate::graph::{HULL_HUMAN, HULL_LARGE, HULL_MEDIUM, HULL_TINY};
use crate::types::{AttackKind, Faction, NpcClass};

/// Source gravity (`sv_gravity` 600 units/s^2 on HL2 default skill config).
pub const GRAVITY: f32 = 600.0;
/// Vertical eye/target sampling offsets.
pub const PLAYER_EYE_HEIGHT: f32 = 64.0;
pub const PLAYER_CENTER_HEIGHT: f32 = 36.0;

#[derive(Debug, Clone, Copy)]
pub struct ClassConfig {
    pub class: NpcClass,
    pub health: f32,
    pub default_model: &'static str,
    /// Collision hull, feet-origin relative (SDK `NAI_Hull::Mins/Maxs`).
    pub hull: Hull,
    /// Pathfinding hull index (`HULL_*`).
    pub nav_hull: usize,
    pub eye_height: f32,
    pub speed_walk: f32,
    pub speed_run: f32,
    pub turn_rate_deg: f32,
    pub reaction_time: f32,
    pub sight_range: f32,
    /// Half-angle of the sight cone in degrees.
    pub sight_half_fov_deg: f32,
    pub hearing_range: f32,
    /// Seconds an enemy is remembered after last seen.
    pub enemy_retain_time: f32,
    pub melee_range: f32,
    pub melee_damage: f32,
    pub attack_cooldown: f32,
    pub windup_time: f32,
    pub shoot_range: f32,
    pub shoot_damage: f32,
    pub shoot_burst: u32,
    pub shoot_interval: f32,
    /// Faction: hostile NPCs attack the player on sight; allies follow and
    /// only retaliate when damaged.
    pub faction: Faction,
    /// Projectile / hitscan kind emitted by `ShootEnemy`.
    pub ranged_kind: AttackKind,
    /// Stationary emplacement: never moves/chases (turrets).
    pub stationary: bool,
    /// Flying agent (manhack): no gravity/ground clamp, 3D paths.
    pub flying: bool,
    /// Deployable turret: retracts when no enemy has been seen recently.
    pub deploys: bool,
    /// Explodes when killed (manhack).
    pub explodes_on_death: bool,
    /// Explosion blast radius / damage when `explodes_on_death`.
    pub death_radius: f32,
    pub death_damage: f32,
    /// Whether a dead NPC leaves a ragdoll (false for turrets/exploding
    /// drones which shatter).
    pub ragdoll: bool,
}

impl ClassConfig {
    pub fn eye_position(&self, feet: Vec3) -> Vec3 {
        feet + Vec3::Z * self.eye_height
    }

    pub fn sight_cos_half_fov(&self) -> f32 {
        self.sight_half_fov_deg.to_radians().cos()
    }

    pub fn is_ally(&self) -> bool {
        self.faction == Faction::Ally
    }
}

const HUMAN_HULL: Hull = Hull {
    mins: Vec3::new(-13.0, -13.0, 0.0),
    maxs: Vec3::new(13.0, 13.0, 72.0),
};
const TINY_HULL: Hull = Hull {
    mins: Vec3::new(-12.0, -12.0, 0.0),
    maxs: Vec3::new(12.0, 12.0, 24.0),
};
const MEDIUM_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 64.0),
};
const HEAVY_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 76.0),
};
const TORSO_HULL: Hull = Hull {
    mins: Vec3::new(-12.0, -12.0, 0.0),
    maxs: Vec3::new(12.0, 12.0, 28.0),
};
const TURRET_HULL: Hull = Hull {
    mins: Vec3::new(-14.0, -14.0, 0.0),
    maxs: Vec3::new(14.0, 14.0, 44.0),
};
const MANHACK_HULL: Hull = Hull {
    mins: Vec3::new(-10.0, -10.0, 0.0),
    maxs: Vec3::new(10.0, 10.0, 20.0),
};
const ROLLER_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 32.0),
};
const HELICOPTER_HULL: Hull = Hull {
    mins: Vec3::new(-120.0, -120.0, 0.0),
    maxs: Vec3::new(120.0, 120.0, 90.0),
};
const GUNSHIP_HULL: Hull = Hull {
    mins: Vec3::new(-140.0, -140.0, 0.0),
    maxs: Vec3::new(140.0, 140.0, 100.0),
};
const STRIDER_HULL: Hull = Hull {
    mins: Vec3::new(-110.0, -110.0, 0.0),
    maxs: Vec3::new(110.0, 110.0, 280.0),
};
const DROPSHIP_HULL: Hull = Hull {
    mins: Vec3::new(-150.0, -150.0, 0.0),
    maxs: Vec3::new(150.0, 150.0, 120.0),
};

macro_rules! base_config {
    ($class:expr, $health:expr, $model:expr, $hull:expr, $nav:expr, $eye:expr, $walk:expr, $run:expr, $turn:expr, $reaction:expr, $sight:expr, $fov:expr, $hear:expr, $retain:expr) => {
        ClassConfig {
            class: $class,
            health: $health,
            default_model: $model,
            hull: $hull,
            nav_hull: $nav,
            eye_height: $eye,
            speed_walk: $walk,
            speed_run: $run,
            turn_rate_deg: $turn,
            reaction_time: $reaction,
            sight_range: $sight,
            sight_half_fov_deg: $fov,
            hearing_range: $hear,
            enemy_retain_time: $retain,
            melee_range: 0.0,
            melee_damage: 0.0,
            attack_cooldown: 1.2,
            windup_time: 0.3,
            shoot_range: 0.0,
            shoot_damage: 0.0,
            shoot_burst: 0,
            shoot_interval: 0.0,
            faction: Faction::Hostile,
            ranged_kind: AttackKind::Hitscan,
            stationary: false,
            flying: false,
            deploys: false,
            explodes_on_death: false,
            death_radius: 0.0,
            death_damage: 0.0,
            ragdoll: true,
        }
    };
}

pub const ZOMBIE_CONFIG: ClassConfig = ClassConfig {
    melee_range: 70.0,
    melee_damage: 10.0,
    attack_cooldown: 1.2,
    windup_time: 0.35,
    ..base_config!(
        NpcClass::Zombie,
        50.0,
        "models/zombie/classic.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        60.0,
        80.0,
        150.0,
        240.0,
        0.4,
        1200.0,
        70.0,
        1400.0,
        12.0
    )
};

pub const COMBINE_CONFIG: ClassConfig = ClassConfig {
    attack_cooldown: 1.5,
    windup_time: 0.0,
    shoot_range: 1600.0,
    shoot_damage: 4.0,
    shoot_burst: 3,
    shoot_interval: 0.12,
    ..base_config!(
        NpcClass::Combine,
        50.0,
        "models/combine_soldier.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        64.0,
        80.0,
        160.0,
        360.0,
        0.3,
        2048.0,
        80.0,
        1200.0,
        15.0
    )
};

pub const HEADCRAB_CONFIG: ClassConfig = ClassConfig {
    melee_range: 42.0,
    melee_damage: 5.0,
    attack_cooldown: 1.0,
    windup_time: 0.25,
    ..base_config!(
        NpcClass::Headcrab,
        10.0,
        "models/headcrabclassic.mdl",
        TINY_HULL,
        HULL_TINY,
        16.0,
        100.0,
        190.0,
        720.0,
        0.15,
        600.0,
        75.0,
        900.0,
        8.0
    )
};

pub const ANTLION_CONFIG: ClassConfig = ClassConfig {
    melee_range: 65.0,
    melee_damage: 5.0,
    attack_cooldown: 1.1,
    windup_time: 0.3,
    ..base_config!(
        NpcClass::Antlion,
        30.0,
        "models/antlion.mdl",
        MEDIUM_HULL,
        HULL_MEDIUM,
        36.0,
        120.0,
        220.0,
        480.0,
        0.2,
        1200.0,
        75.0,
        1000.0,
        10.0
    )
};

pub const METROPOLICE_CONFIG: ClassConfig = ClassConfig {
    melee_range: 55.0,
    melee_damage: 6.0,
    attack_cooldown: 1.1,
    windup_time: 0.2,
    shoot_range: 1200.0,
    shoot_damage: 3.0,
    shoot_burst: 2,
    shoot_interval: 0.28,
    ..base_config!(
        NpcClass::Metropolice,
        40.0,
        "models/police.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        62.0,
        80.0,
        180.0,
        360.0,
        0.25,
        1800.0,
        80.0,
        1200.0,
        15.0
    )
};

pub const CITIZEN_CONFIG: ClassConfig = ClassConfig {
    melee_range: 45.0,
    melee_damage: 3.0,
    attack_cooldown: 1.4,
    windup_time: 0.25,
    faction: Faction::Ally,
    ..base_config!(
        NpcClass::Citizen,
        40.0,
        "models/humans/group01/male_01.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        64.0,
        70.0,
        150.0,
        300.0,
        0.4,
        1200.0,
        75.0,
        1000.0,
        10.0
    )
};

pub const VORTIGAUNT_CONFIG: ClassConfig = ClassConfig {
    melee_range: 60.0,
    melee_damage: 8.0,
    attack_cooldown: 1.6,
    windup_time: 0.3,
    shoot_range: 800.0,
    shoot_damage: 7.0,
    shoot_burst: 1,
    shoot_interval: 0.2,
    faction: Faction::Ally,
    ranged_kind: AttackKind::Energy,
    ..base_config!(
        NpcClass::Vortigaunt,
        60.0,
        "models/vortigaunt.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        64.0,
        80.0,
        150.0,
        300.0,
        0.3,
        1400.0,
        80.0,
        1200.0,
        15.0
    )
};

pub const TURRET_FLOOR_CONFIG: ClassConfig = ClassConfig {
    melee_range: 0.0,
    melee_damage: 0.0,
    attack_cooldown: 1.4,
    windup_time: 0.25,
    shoot_range: 1300.0,
    shoot_damage: 4.0,
    shoot_burst: 10,
    shoot_interval: 0.08,
    stationary: true,
    deploys: true,
    ragdoll: false,
    ..base_config!(
        NpcClass::TurretFloor,
        50.0,
        "models/combine_turrets/floor_turret.mdl",
        TURRET_HULL,
        HULL_TINY,
        34.0,
        0.0,
        0.0,
        540.0,
        0.2,
        1400.0,
        85.0,
        1400.0,
        15.0
    )
};

pub const MANHACK_CONFIG: ClassConfig = ClassConfig {
    melee_range: 38.0,
    melee_damage: 6.0,
    attack_cooldown: 1.2,
    windup_time: 0.15,
    flying: true,
    explodes_on_death: true,
    death_radius: 140.0,
    death_damage: 35.0,
    ragdoll: false,
    ..base_config!(
        NpcClass::Manhack,
        10.0,
        "models/manhack.mdl",
        MANHACK_HULL,
        HULL_TINY,
        10.0,
        180.0,
        300.0,
        540.0,
        0.15,
        900.0,
        90.0,
        1200.0,
        10.0
    )
};

pub const FASTZOMBIE_CONFIG: ClassConfig = ClassConfig {
    melee_range: 70.0,
    melee_damage: 8.0,
    attack_cooldown: 0.75,
    windup_time: 0.18,
    ..base_config!(
        NpcClass::FastZombie,
        50.0,
        "models/zombie/fast.mdl",
        HUMAN_HULL,
        HULL_HUMAN,
        60.0,
        120.0,
        270.0,
        540.0,
        0.2,
        1300.0,
        75.0,
        1400.0,
        12.0
    )
};

pub const POISONZOMBIE_CONFIG: ClassConfig = ClassConfig {
    melee_range: 70.0,
    melee_damage: 12.0,
    attack_cooldown: 1.4,
    windup_time: 0.35,
    shoot_range: 700.0,
    shoot_damage: 7.0,
    shoot_burst: 1,
    shoot_interval: 0.2,
    ranged_kind: AttackKind::Energy,
    ..base_config!(
        NpcClass::PoisonZombie,
        150.0,
        "models/zombie/poison.mdl",
        HEAVY_HULL,
        HULL_MEDIUM,
        64.0,
        70.0,
        120.0,
        240.0,
        0.4,
        1200.0,
        75.0,
        1200.0,
        12.0
    )
};

pub const ZOMBIE_TORSO_CONFIG: ClassConfig = ClassConfig {
    melee_range: 42.0,
    melee_damage: 4.0,
    attack_cooldown: 1.3,
    windup_time: 0.3,
    ..base_config!(
        NpcClass::ZombieTorso,
        15.0,
        "models/zombie/classic_torso.mdl",
        TORSO_HULL,
        HULL_TINY,
        20.0,
        40.0,
        65.0,
        360.0,
        0.3,
        800.0,
        80.0,
        1000.0,
        10.0
    )
};

pub const ROLLERMINE_CONFIG: ClassConfig = ClassConfig {
    melee_range: 46.0,
    melee_damage: 8.0,
    attack_cooldown: 0.9,
    windup_time: 0.15,
    ragdoll: false,
    ..base_config!(
        NpcClass::Rollermine,
        25.0,
        "models/roller.mdl",
        ROLLER_HULL,
        HULL_MEDIUM,
        24.0,
        120.0,
        320.0,
        720.0,
        0.15,
        1000.0,
        80.0,
        1200.0,
        12.0
    )
};

pub const HELICOPTER_CONFIG: ClassConfig = ClassConfig {
    attack_cooldown: 1.8,
    windup_time: 0.15,
    shoot_range: 2600.0,
    shoot_damage: 8.0,
    shoot_burst: 4,
    shoot_interval: 0.12,
    flying: true,
    explodes_on_death: true,
    death_radius: 220.0,
    death_damage: 45.0,
    ragdoll: false,
    ..base_config!(
        NpcClass::Helicopter,
        1000.0,
        "models/combine_helicopter.mdl",
        HELICOPTER_HULL,
        HULL_LARGE,
        70.0,
        300.0,
        420.0,
        90.0,
        0.1,
        3200.0,
        100.0,
        2000.0,
        20.0
    )
};

pub const GUNSHIP_CONFIG: ClassConfig = ClassConfig {
    attack_cooldown: 2.2,
    windup_time: 0.25,
    shoot_range: 2800.0,
    shoot_damage: 12.0,
    shoot_burst: 2,
    shoot_interval: 0.25,
    ranged_kind: AttackKind::Energy,
    flying: true,
    explodes_on_death: true,
    death_radius: 260.0,
    death_damage: 60.0,
    ragdoll: false,
    ..base_config!(
        NpcClass::Gunship,
        1100.0,
        "models/gunship.mdl",
        GUNSHIP_HULL,
        HULL_LARGE,
        80.0,
        260.0,
        360.0,
        120.0,
        0.15,
        3400.0,
        100.0,
        2200.0,
        20.0
    )
};

pub const STRIDER_CONFIG: ClassConfig = ClassConfig {
    attack_cooldown: 2.0,
    windup_time: 0.35,
    melee_range: 240.0,
    melee_damage: 35.0,
    shoot_range: 2400.0,
    shoot_damage: 22.0,
    shoot_burst: 1,
    shoot_interval: 0.5,
    ranged_kind: AttackKind::Energy,
    explodes_on_death: true,
    death_radius: 260.0,
    death_damage: 70.0,
    ragdoll: false,
    ..base_config!(
        NpcClass::Strider,
        1500.0,
        "models/combine_strider.mdl",
        STRIDER_HULL,
        HULL_LARGE,
        180.0,
        90.0,
        170.0,
        90.0,
        0.2,
        3200.0,
        100.0,
        2000.0,
        20.0
    )
};

pub const DROPSHIP_CONFIG: ClassConfig = ClassConfig {
    attack_cooldown: 1.5,
    flying: true,
    stationary: true,
    explodes_on_death: true,
    death_radius: 320.0,
    death_damage: 80.0,
    ragdoll: false,
    ..base_config!(
        NpcClass::Dropship,
        900.0,
        "models/combine_dropship.mdl",
        DROPSHIP_HULL,
        HULL_LARGE,
        90.0,
        0.0,
        0.0,
        90.0,
        0.2,
        2600.0,
        110.0,
        1800.0,
        15.0
    )
};

pub fn config_for(class: NpcClass) -> &'static ClassConfig {
    match class {
        NpcClass::Zombie => &ZOMBIE_CONFIG,
        NpcClass::Combine => &COMBINE_CONFIG,
        NpcClass::Headcrab => &HEADCRAB_CONFIG,
        NpcClass::Antlion => &ANTLION_CONFIG,
        NpcClass::Metropolice => &METROPOLICE_CONFIG,
        NpcClass::Citizen => &CITIZEN_CONFIG,
        NpcClass::Vortigaunt => &VORTIGAUNT_CONFIG,
        NpcClass::TurretFloor => &TURRET_FLOOR_CONFIG,
        NpcClass::Manhack => &MANHACK_CONFIG,
        NpcClass::FastZombie => &FASTZOMBIE_CONFIG,
        NpcClass::PoisonZombie => &POISONZOMBIE_CONFIG,
        NpcClass::ZombieTorso => &ZOMBIE_TORSO_CONFIG,
        NpcClass::Rollermine => &ROLLERMINE_CONFIG,
        NpcClass::Helicopter => &HELICOPTER_CONFIG,
        NpcClass::Gunship => &GUNSHIP_CONFIG,
        NpcClass::Strider => &STRIDER_CONFIG,
        NpcClass::Dropship => &DROPSHIP_CONFIG,
    }
}

/// Speech/voice event moments. The audio layer is deferred; these names are
/// emitted through `NpcEvent::Voice` as stable sound-event hooks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceMoment {
    Alert,
    Attack,
    Pain,
    Death,
    Deploy,
    Retract,
}

/// Class-specific voice concept name for a moment (e.g. `"metropolice.alert"`).
pub fn voice_concept(class: NpcClass, moment: VoiceMoment) -> &'static str {
    macro_rules! table {
        ($prefix:literal) => {
            match moment {
                VoiceMoment::Alert => concat!($prefix, ".alert"),
                VoiceMoment::Attack => concat!($prefix, ".attack"),
                VoiceMoment::Pain => concat!($prefix, ".pain"),
                VoiceMoment::Death => concat!($prefix, ".death"),
                VoiceMoment::Deploy => concat!($prefix, ".deploy"),
                VoiceMoment::Retract => concat!($prefix, ".retract"),
            }
        };
    }
    match class {
        NpcClass::Zombie => table!("zombie"),
        NpcClass::Combine => table!("combine"),
        NpcClass::Headcrab => table!("headcrab"),
        NpcClass::Antlion => table!("antlion"),
        NpcClass::Metropolice => table!("metropolice"),
        NpcClass::Citizen => table!("citizen"),
        NpcClass::Vortigaunt => table!("vortigaunt"),
        NpcClass::TurretFloor => table!("turret"),
        NpcClass::Manhack => table!("manhack"),
        NpcClass::FastZombie => table!("fastzombie"),
        NpcClass::PoisonZombie => table!("poisonzombie"),
        NpcClass::ZombieTorso => table!("zombietorso"),
        NpcClass::Rollermine => table!("rollermine"),
        NpcClass::Helicopter => table!("helicopter"),
        NpcClass::Gunship => table!("gunship"),
        NpcClass::Strider => table!("strider"),
        NpcClass::Dropship => table!("dropship"),
    }
}
