//! Entity-class census and coverage classification over shipped maps.
//!
//! The census distinguishes classes with runtime implementations (entity
//! system, NPC AI, interactables, new prop-dynamic/decal renderers) from
//! render-only world/fx/inert-marker classes and reports the remainder as
//! unsupported so per-map coverage is measurable rather than assumed.

use std::collections::BTreeMap;

use engine_entities::{EntitySystem, is_registered_class};

/// How the engine currently handles an entity classname.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClassHandling {
    /// Runtime state machine in `engine-entities` (`REGISTERED_CLASSES`).
    RegisteredRuntime,
    /// Story/map-logic state machine in `engine-story` (`STORY_CLASSES`).
    StoryRuntime,
    /// NPC AI class spawned by `engine-ai`.
    NpcAi,
    /// Interactable physics prop / breakable / pickup / station.
    Interact,
    /// Rendered by the prop-detail dynamic prop pass (`prop_dynamic*`).
    PropDynamic,
    /// `infodecal` point decal projection.
    Decal,
    /// World geometry baked by `engine-world` / static environment entity.
    WorldBaked,
    /// Particle/sprite entity handled by `world_fx`.
    Fx,
    /// Sound/marker/light/path entity intentionally inert (data consumed
    /// by another layer or purely editor metadata).
    InertMarker,
    /// An `npc_*` class not yet implemented by the AI runtime.
    UnsupportedNpc,
    /// Everything else (scripted logic, movers, vehicles, other systems).
    Unsupported,
}

impl ClassHandling {
    pub fn label(self) -> &'static str {
        match self {
            ClassHandling::RegisteredRuntime => "registered",
            ClassHandling::StoryRuntime => "story",
            ClassHandling::NpcAi => "npc",
            ClassHandling::Interact => "interact",
            ClassHandling::PropDynamic => "prop_dynamic",
            ClassHandling::Decal => "decal",
            ClassHandling::WorldBaked => "world",
            ClassHandling::Fx => "fx",
            ClassHandling::InertMarker => "inert",
            ClassHandling::UnsupportedNpc => "unsupported_npc",
            ClassHandling::Unsupported => "unsupported",
        }
    }

    pub fn is_handled(self) -> bool {
        !matches!(
            self,
            ClassHandling::Unsupported | ClassHandling::UnsupportedNpc
        )
    }
}

/// Map an engine class alias onto the class the engine implements.
/// Returns the input unchanged for non-aliases.
pub fn canonical_class_alias(classname: &str) -> &str {
    let lower = classname.trim().to_ascii_lowercase();
    match lower.as_str() {
        "prop_dynamic_override" | "prop_dynamic_ornament" => "prop_dynamic",
        "prop_physics_override" => "prop_physics",
        "env_sprite_clientside" => "env_sprite",
        "func_breakable_surf" => "func_breakable",
        _ => classname,
    }
}

const NPC_AI_CLASSES: &[&str] = &[
    "npc_zombie",
    "npc_combine_s",
    "npc_headcrab",
    "npc_headcrab_black",
    "npc_headcrab_fast",
    "npc_headcrab_poison",
    "npc_antlion",
    "npc_antlion_worker",
    "npc_metropolice",
    "npc_citizen",
    "npc_vortigaunt",
    "npc_vortigaunt_slave",
    "npc_turret_floor",
    "npc_manhack",
    "npc_fastzombie",
    "npc_poisonzombie",
    "npc_zombie_torso",
    "npc_rollermine",
];

const PROP_DYNAMIC_CLASSES: &[&str] = &[
    "prop_dynamic",
    "prop_dynamic_override",
    "prop_dynamic_ornament",
];

const INTERACT_CLASSES: &[&str] = &[
    "prop_physics",
    "prop_physics_multiplayer",
    "prop_physics_override",
    "func_breakable",
    "func_breakable_surf",
    "item_item_crate",
    "item_healthkit",
    "item_healthvial",
    "item_battery",
    "item_suit",
    "item_ammo_pistol",
    "item_ammo_pistol_large",
    "item_box_srounds",
    "item_ammo_smg1",
    "item_ammo_smg1_large",
    "item_box_mrounds",
    "item_ammo_shotgun",
    "item_box_buckshot",
    "item_ammo_smg1_grenade",
    "item_ammo_ar2",
    "item_ammo_ar2_large",
    "item_ammo_ar2_altfire",
    "item_ar2_grenade",
    "item_ammo_crossbow",
    "item_ammo_357",
    "item_ammo_357_large",
    "item_box_lrounds",
    "item_rpg_round",
    "item_ammo_rocket",
    "item_ammo_grenade",
    "item_dynamic_resupply",
    "weapon_crowbar",
    "weapon_pistol",
    "weapon_357",
    "weapon_smg1",
    "weapon_ar2",
    "weapon_shotgun",
    "weapon_crossbow",
    "weapon_rpg",
    "weapon_frag",
    "weapon_physcannon",
    "item_healthcharger",
    "item_suitcharger",
    "item_ammo_crate",
    "func_healthcharger",
    "func_recharge",
    "item_recharge",
];

const WORLD_BAKED_CLASSES: &[&str] = &[
    "worldspawn",
    "func_detail",
    "func_brush",
    "func_illusionary",
    "func_wall",
    "func_lod",
    "func_occluder",
    "func_areaportal",
    "func_areaportalwindow",
    "func_viscluster",
    "func_clip_vphysics",
    "func_vehicleclip",
    "func_useableladder",
    "func_ladderendpoint",
    "sky_camera",
    "env_cubemap",
    "info_overlay",
    "info_overlay_accessor",
    "trigger_transition",
];

const FX_CLASSES: &[&str] = &[
    "env_sprite",
    "env_glow",
    "env_sprite_clientside",
    "env_fire",
    "env_steam",
    "env_steamjet",
    "env_smoke",
    "env_smokestack",
    "env_spark",
    "info_particle_system",
];

const INERT_MARKER_CLASSES: &[&str] = &[
    "info_player_start",
    "info_landmark",
    "info_target",
    "info_hint",
    "info_node",
    "info_node_hint",
    "info_node_air",
    "info_node_air_hint",
    "info_node_link",
    "info_node_link_controller",
    "info_node_climb",
    "info_ladder_dismount",
    "info_ladder",
    "info_teleport_destination",
    "info_npc_spawn_destination",
    "info_lighting_relative",
    "info_constraint_anchor",
    "info_snipertarget",
    "info_apc_missile_hint",
    "info_target_gunshipcrash",
    "info_teleporter_countdown",
    "light",
    "light_spot",
    "light_environment",
    "env_sun",
    "env_fog_controller",
    "env_tonemap_controller",
    "shadow_control",
    "water_lod_control",
    "color_correction",
    "point_viewcontrol",
    "ambient_generic",
    "env_soundscape",
    "env_soundscape_triggerable",
    "env_soundscape_proxy",
    "env_speaker",
    "env_microphone",
    "env_shake",
    "env_fade",
    "env_zoom",
    "env_hudhint",
    "game_text",
    "env_message",
    "env_global",
    "env_credits",
    "path_track",
    "path_corner",
    "keyframe_rope",
    "move_rope",
    "env_wind",
    "point_bugbait",
];

const SUPPORTED_WEAPON_CLASSES: &[&str] = &[
    "weapon_crowbar",
    "weapon_pistol",
    "weapon_357",
    "weapon_smg1",
    "weapon_ar2",
    "weapon_shotgun",
    "weapon_crossbow",
    "weapon_rpg",
    "weapon_frag",
    "weapon_physcannon",
];

const STATION_AND_PICKUP_CLASSES: &[&str] = &[
    "item_healthkit",
    "item_healthvial",
    "item_battery",
    "item_suit",
    "item_ammo_pistol",
    "item_ammo_pistol_large",
    "item_box_srounds",
    "item_ammo_smg1",
    "item_ammo_smg1_large",
    "item_box_mrounds",
    "item_ammo_shotgun",
    "item_box_buckshot",
    "item_ammo_smg1_grenade",
    "item_ammo_ar2",
    "item_ammo_ar2_large",
    "item_ammo_ar2_altfire",
    "item_ar2_grenade",
    "item_ammo_crossbow",
    "item_ammo_357",
    "item_ammo_357_large",
    "item_box_lrounds",
    "item_rpg_round",
    "item_ammo_rocket",
    "item_ammo_grenade",
    "item_dynamic_resupply",
    "weapon_crowbar",
    "weapon_pistol",
    "weapon_357",
    "weapon_smg1",
    "weapon_ar2",
    "weapon_shotgun",
    "weapon_crossbow",
    "weapon_rpg",
    "weapon_frag",
    "weapon_physcannon",
    "item_healthcharger",
    "item_suitcharger",
    "item_ammo_crate",
    "func_healthcharger",
    "func_recharge",
    "item_recharge",
];

/// Classify one entity classname. Comparison is case-insensitive.
pub fn classify_class(classname: &str) -> ClassHandling {
    let lower = classname.trim().to_ascii_lowercase();
    if is_registered_class(&lower) {
        return ClassHandling::RegisteredRuntime;
    }
    if engine_story::is_story_class(&lower) {
        return ClassHandling::StoryRuntime;
    }
    if NPC_AI_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::NpcAi;
    }
    if lower.starts_with("npc_") {
        return ClassHandling::UnsupportedNpc;
    }
    if INTERACT_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::Interact;
    }
    if PROP_DYNAMIC_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::PropDynamic;
    }
    if lower == "infodecal" {
        return ClassHandling::Decal;
    }
    if WORLD_BAKED_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::WorldBaked;
    }
    if FX_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::Fx;
    }
    if INERT_MARKER_CLASSES.contains(&lower.as_str()) {
        return ClassHandling::InertMarker;
    }
    ClassHandling::Unsupported
}

/// Sorted list of non-unsupported classes the engine claims to handle
/// (for docs/tests).
pub fn handled_classes() -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    out.extend(engine_entities::REGISTERED_CLASSES.iter().copied());
    out.extend(engine_story::STORY_CLASSES.iter().copied());
    out.extend(NPC_AI_CLASSES.iter().copied());
    out.extend(PROP_DYNAMIC_CLASSES.iter().copied());
    out.extend(INTERACT_CLASSES.iter().copied());
    out.push("infodecal");
    out.extend(WORLD_BAKED_CLASSES.iter().copied());
    out.extend(FX_CLASSES.iter().copied());
    out.extend(INERT_MARKER_CLASSES.iter().copied());
    out.sort_unstable();
    out.dedup();
    out
}

/// Per-map entity census.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EntityCensus {
    pub total_entities: usize,
    /// Every classname seen with its occurrence count (sorted).
    pub class_counts: BTreeMap<String, usize>,
    /// Classification per distinct classname.
    pub class_handling: BTreeMap<String, ClassHandling>,
    /// Classes implemented by `engine-entities` runtime.
    pub registered_runtime: BTreeMap<String, usize>,
    /// Classes implemented by `engine-story` runtime.
    pub story_runtime: BTreeMap<String, usize>,
    /// Entities whose class is handled by some system.
    pub handled_entities: usize,
    /// Unhandled non-NPC classes with counts.
    pub unsupported: BTreeMap<String, usize>,
    /// Unhandled `npc_*` classes with counts.
    pub unsupported_npcs: BTreeMap<String, usize>,
    /// Entities in unhandled classes (including unsupported NPCs).
    pub unsupported_entities: usize,
    /// All `npc_*` classes seen.
    pub npc_classes: BTreeMap<String, usize>,
    pub supported_npcs: usize,
    /// `weapon_*` classes seen vs supported by the pickup runtime.
    pub weapons: BTreeMap<String, usize>,
    pub unsupported_weapons: BTreeMap<String, usize>,
    /// Pickup/station classes (including supported weapons) seen.
    pub pickups: BTreeMap<String, usize>,
    pub changelevels: usize,
    pub game_end: usize,
    pub env_credits: usize,
    pub prop_dynamic: usize,
    pub infodecal: usize,
    /// Entity count per [`ClassHandling`] label.
    pub by_category: BTreeMap<String, usize>,
}

impl EntityCensus {
    pub fn add_entity(&mut self, classname: &str) {
        let class = classname.trim().to_ascii_lowercase();
        if class.is_empty() {
            return;
        }
        self.total_entities += 1;
        *self.class_counts.entry(class.clone()).or_insert(0) += 1;
        let handling = classify_class(&class);
        self.class_handling.entry(class.clone()).or_insert(handling);
        *self
            .by_category
            .entry(handling.label().to_string())
            .or_insert(0) += 1;
        if handling.is_handled() {
            self.handled_entities += 1;
        } else {
            self.unsupported_entities += 1;
            match handling {
                ClassHandling::UnsupportedNpc => {
                    *self.unsupported_npcs.entry(class.clone()).or_insert(0) += 1;
                }
                _ => {
                    *self.unsupported.entry(class.clone()).or_insert(0) += 1;
                }
            }
        }
        if handling == ClassHandling::RegisteredRuntime {
            *self.registered_runtime.entry(class.clone()).or_insert(0) += 1;
        }
        if handling == ClassHandling::StoryRuntime {
            *self.story_runtime.entry(class.clone()).or_insert(0) += 1;
        }
        if class.starts_with("npc_") {
            *self.npc_classes.entry(class.clone()).or_insert(0) += 1;
            if handling == ClassHandling::NpcAi {
                self.supported_npcs += 1;
            }
        }
        if class.starts_with("weapon_") {
            *self.weapons.entry(class.clone()).or_insert(0) += 1;
            if !SUPPORTED_WEAPON_CLASSES.contains(&class.as_str()) {
                *self.unsupported_weapons.entry(class.clone()).or_insert(0) += 1;
            }
        }
        if STATION_AND_PICKUP_CLASSES.contains(&class.as_str()) {
            *self.pickups.entry(class.clone()).or_insert(0) += 1;
        }
        match class.as_str() {
            "trigger_changelevel" => self.changelevels += 1,
            "game_end" => self.game_end += 1,
            "env_credits" => self.env_credits += 1,
            "prop_dynamic" | "prop_dynamic_override" | "prop_dynamic_ornament" => {
                self.prop_dynamic += 1;
            }
            "infodecal" => self.infodecal += 1,
            _ => {}
        }
    }

    pub fn from_system(system: &EntitySystem) -> Self {
        let mut census = EntityCensus::default();
        for entity in system.entities() {
            census.add_entity(&entity.classname);
        }
        census
    }
}

/// Census all entities in an [`EntitySystem`].
pub fn census_entities(system: &EntitySystem) -> EntityCensus {
    EntityCensus::from_system(system)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_covers_common_hl2_classes_and_aliases() {
        assert_eq!(
            classify_class("logic_relay"),
            ClassHandling::RegisteredRuntime
        );
        assert_eq!(
            classify_class("TRIGGER_CHANGELEVEL"),
            ClassHandling::RegisteredRuntime
        );
        assert_eq!(classify_class("logic_branch"), ClassHandling::StoryRuntime);
        assert_eq!(classify_class("env_fade"), ClassHandling::StoryRuntime);
        assert_eq!(classify_class("env_credits"), ClassHandling::StoryRuntime);
        assert_eq!(classify_class("game_end"), ClassHandling::StoryRuntime);
        assert_eq!(classify_class("npc_zombie"), ClassHandling::NpcAi);
        assert_eq!(classify_class("npc_headcrab_black"), ClassHandling::NpcAi);
        assert_eq!(classify_class("npc_metropolice"), ClassHandling::NpcAi);
        assert_eq!(classify_class("npc_rollermine"), ClassHandling::NpcAi);
        assert_eq!(classify_class("npc_strider"), ClassHandling::UnsupportedNpc);
        assert_eq!(classify_class("prop_physics"), ClassHandling::Interact);
        assert_eq!(classify_class("weapon_ar2"), ClassHandling::Interact);
        assert_eq!(classify_class("weapon_physcannon"), ClassHandling::Interact);
        assert_eq!(classify_class("item_box_lrounds"), ClassHandling::Interact);
        assert_eq!(classify_class("prop_dynamic"), ClassHandling::PropDynamic);
        assert_eq!(
            classify_class("prop_dynamic_override"),
            ClassHandling::PropDynamic
        );
        assert_eq!(classify_class("infodecal"), ClassHandling::Decal);
        assert_eq!(classify_class("light_spot"), ClassHandling::InertMarker);
        assert_eq!(classify_class("env_sprite"), ClassHandling::Fx);
        assert_eq!(classify_class("worldspawn"), ClassHandling::WorldBaked);
        assert_eq!(
            classify_class("func_tracktrain"),
            ClassHandling::Unsupported
        );
        assert_eq!(
            classify_class("weapon_citizensuitcase"),
            ClassHandling::Unsupported
        );
        assert_eq!(
            canonical_class_alias("prop_dynamic_override"),
            "prop_dynamic"
        );
        assert_eq!(canonical_class_alias("infodecal"), "infodecal");
        assert!(handled_classes().contains(&"prop_dynamic"));
        assert!(handled_classes().contains(&"env_credits"));
    }

    #[test]
    fn census_counts_registered_handled_and_unsupported() {
        let system = EntitySystem::from_entity_lump_text(
            r#"
            { "classname" "worldspawn" }
            { "classname" "logic_relay" "targetname" "r" }
            { "classname" "prop_dynamic" "model" "models/x.mdl" }
            { "classname" "prop_physics" "model" "models/y.mdl" }
            { "classname" "trigger_changelevel" "map" "next" }
            { "classname" "infodecal" "texture" "decals/x" }
            { "classname" "npc_zombie" }
            { "classname" "npc_strider" }
            { "classname" "weapon_ar2" }
            { "classname" "weapon_citizensuitcase" }
            { "classname" "weapon_pistol" }
            { "classname" "func_tracktrain" }
            { "classname" "env_credits" }
            { "classname" "logic_branch" }
            "#,
        )
        .expect("entities");
        let census = census_entities(&system);
        assert_eq!(census.total_entities, 14);
        assert_eq!(census.registered_runtime.get("logic_relay"), Some(&1));
        assert_eq!(census.story_runtime.get("env_credits"), Some(&1));
        assert_eq!(census.story_runtime.get("logic_branch"), Some(&1));
        assert_eq!(census.handled_entities, 11);
        assert_eq!(census.unsupported_entities, 3);
        assert_eq!(census.unsupported.get("func_tracktrain"), Some(&1));
        assert_eq!(census.unsupported.get("weapon_citizensuitcase"), Some(&1));
        assert_eq!(census.unsupported_npcs.get("npc_strider"), Some(&1));
        assert_eq!(census.supported_npcs, 1);
        assert_eq!(census.weapons.get("weapon_ar2"), Some(&1));
        assert_eq!(census.weapons.get("weapon_citizensuitcase"), Some(&1));
        assert_eq!(
            census.unsupported_weapons.get("weapon_citizensuitcase"),
            Some(&1)
        );
        assert!(!census.unsupported_weapons.contains_key("weapon_ar2"));
        assert_eq!(census.pickups.get("weapon_pistol"), Some(&1));
        assert_eq!(census.pickups.get("weapon_ar2"), Some(&1));
        assert_eq!(census.changelevels, 1);
        assert_eq!(census.env_credits, 1);
        assert_eq!(census.prop_dynamic, 1);
        assert_eq!(census.infodecal, 1);
    }
}
