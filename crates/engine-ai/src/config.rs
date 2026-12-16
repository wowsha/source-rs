//! Per-class NPC data tables (values derived from HL2 skill.cfg / SDK
//! hull tables, reimplemented as plain Rust constants).

use engine_core::collision::Hull;
use glam::Vec3;

use crate::graph::{HULL_HUMAN, HULL_MEDIUM, HULL_TINY};
use crate::types::NpcClass;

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
}

impl ClassConfig {
    pub fn eye_position(&self, feet: Vec3) -> Vec3 {
        feet + Vec3::Z * self.eye_height
    }

    pub fn sight_cos_half_fov(&self) -> f32 {
        self.sight_half_fov_deg.to_radians().cos()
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

pub const ZOMBIE_CONFIG: ClassConfig = ClassConfig {
    class: NpcClass::Zombie,
    health: 50.0,
    default_model: "models/zombie/classic.mdl",
    hull: HUMAN_HULL,
    nav_hull: HULL_HUMAN,
    eye_height: 60.0,
    speed_walk: 80.0,
    speed_run: 150.0,
    turn_rate_deg: 240.0,
    reaction_time: 0.4,
    sight_range: 1200.0,
    sight_half_fov_deg: 70.0,
    hearing_range: 1400.0,
    enemy_retain_time: 12.0,
    melee_range: 70.0,
    melee_damage: 10.0,
    attack_cooldown: 1.2,
    windup_time: 0.35,
    shoot_range: 0.0,
    shoot_damage: 0.0,
    shoot_burst: 0,
    shoot_interval: 0.0,
};

pub const COMBINE_CONFIG: ClassConfig = ClassConfig {
    class: NpcClass::Combine,
    health: 50.0,
    default_model: "models/combine_soldier.mdl",
    hull: HUMAN_HULL,
    nav_hull: HULL_HUMAN,
    eye_height: 64.0,
    speed_walk: 80.0,
    speed_run: 160.0,
    turn_rate_deg: 360.0,
    reaction_time: 0.3,
    sight_range: 2048.0,
    sight_half_fov_deg: 80.0,
    hearing_range: 1200.0,
    enemy_retain_time: 15.0,
    melee_range: 0.0,
    melee_damage: 0.0,
    attack_cooldown: 1.5,
    windup_time: 0.0,
    shoot_range: 1600.0,
    shoot_damage: 4.0,
    shoot_burst: 3,
    shoot_interval: 0.12,
};

pub const HEADCRAB_CONFIG: ClassConfig = ClassConfig {
    class: NpcClass::Headcrab,
    health: 10.0,
    default_model: "models/headcrabclassic.mdl",
    hull: TINY_HULL,
    nav_hull: HULL_TINY,
    eye_height: 16.0,
    speed_walk: 100.0,
    speed_run: 190.0,
    turn_rate_deg: 720.0,
    reaction_time: 0.15,
    sight_range: 600.0,
    sight_half_fov_deg: 75.0,
    hearing_range: 900.0,
    enemy_retain_time: 8.0,
    melee_range: 42.0,
    melee_damage: 5.0,
    attack_cooldown: 1.0,
    windup_time: 0.25,
    shoot_range: 0.0,
    shoot_damage: 0.0,
    shoot_burst: 0,
    shoot_interval: 0.0,
};

pub const ANTLION_CONFIG: ClassConfig = ClassConfig {
    class: NpcClass::Antlion,
    health: 30.0,
    default_model: "models/antlion.mdl",
    hull: MEDIUM_HULL,
    nav_hull: HULL_MEDIUM,
    eye_height: 36.0,
    speed_walk: 120.0,
    speed_run: 220.0,
    turn_rate_deg: 480.0,
    reaction_time: 0.2,
    sight_range: 1200.0,
    sight_half_fov_deg: 75.0,
    hearing_range: 1000.0,
    enemy_retain_time: 10.0,
    melee_range: 65.0,
    melee_damage: 5.0,
    attack_cooldown: 1.1,
    windup_time: 0.3,
    shoot_range: 0.0,
    shoot_damage: 0.0,
    shoot_burst: 0,
    shoot_interval: 0.0,
};

pub fn config_for(class: NpcClass) -> &'static ClassConfig {
    match class {
        NpcClass::Zombie => &ZOMBIE_CONFIG,
        NpcClass::Combine => &COMBINE_CONFIG,
        NpcClass::Headcrab => &HEADCRAB_CONFIG,
        NpcClass::Antlion => &ANTLION_CONFIG,
    }
}
