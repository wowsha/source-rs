//! Per-NPC skinned studio-model runtime for the world skinned pass.
//!
//! Distinct NPC model paths are loaded once per map through `engine-anim`
//! (`StudioModel` + external `.ani`/include resolution) and converted once
//! into renderer-facing [`SkinnedModelData`]. Skin families and bodygroup
//! submodels are contained in that shared data and selected per draw, so a
//! single cache entry per normalized path is sufficient for every NPC using
//! the model. Each NPC gets its own [`AnimInstance`], driven deterministically
//! from `engine-ai` class/activity/state transitions inside the fixed-step
//! gameplay update.
//!
//! NPCs whose skinned model is unavailable stay on the existing dynamic-model
//! path (static MDL or placeholder box) with the procedural [`NpcAnimator`]
//! fallback; the app skips those static instances only when the skinned draw
//! is actually present.
//!
//! Dead ragdolled NPCs render through the same world skinned pass when their
//! model has a cached bone→ragdoll-part mapping: each model bone's rigid
//! transform is derived from the physics ragdoll's part bodies, mapped to the
//! model's skeleton bones by shipped MDL bone names (nearest-part fallback for
//! unknown/attachment bones) and bound to the model's `ACT_DIERAGDOLL`
//! reference pose. Models without content or a usable mapping keep the
//! physics proxy-box fallback; non-ragdolled dead NPCs hold a skinned death
//! pose (or frozen fallback pose) with darkened tint.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use engine_ai::{Npc, NpcActivity, NpcClass, NpcState, config_for};
use engine_anim::{AnimInstance, StudioModel, mat4_from_matrix3x4, normalize_asset_path};
use engine_assets::AssetDb;
use engine_core::ids::EntityId;
use engine_physics::ragdoll_skin::{RAGDOLL_PART_COUNT, RagdollPartKind, RagdollSkinRig};
use engine_render::skinned::{SkinnedDraw, SkinnedModelData, SkinnedPass};
use glam::{Mat4, Vec3};

use crate::physics::RagdollRenderPose;
use crate::viewmodel::{build_skinned_model_logged, load_studio_model};

/// Ambient world tint for opaque NPC skinned draws (matches the renderer's
/// vertex-lit world pass; sun contribution is added by the shader).
const NPC_WORLD_TINT: [f32; 3] = [0.55, 0.55, 0.55];
/// Fraction of the scene sun applied to world NPCs.
const NPC_WORLD_SUN_SCALE: f32 = 0.85;
/// Dead NPCs keep the same lighting but are darkened.
const NPC_DEAD_TINT_SCALE: f32 = 0.5;
/// Crossfade duration when an NPC changes activity/locomotion sequence.
const ACTIVITY_FADE_SECS: f32 = 0.12;
/// Short blend for a one-shot pain/flinch reaction.
const PAIN_FADE_SECS: f32 = 0.05;

/// Normalize an NPC model path for cache lookup.
pub(crate) fn npc_model_cache_key(model_path: &str) -> String {
    normalize_asset_path(model_path.trim())
}

/// Parse a map entity `body` key into per-bodypart submodel selections.
/// Accepts comma/semicolon/whitespace separated integers in `0..=255`;
/// malformed values fall back to the default submodel selection (empty).
pub(crate) fn parse_bodygroup_selection(value: &str) -> Vec<u8> {
    let mut out = Vec::new();
    for token in value.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        if token.is_empty() {
            continue;
        }
        let Ok(parsed) = token.parse::<i32>() else {
            return Vec::new();
        };
        if !(0..=255).contains(&parsed) {
            return Vec::new();
        }
        out.push(parsed as u8);
    }
    out
}

/// Shipped weapon world-model kind carried by an NPC. Stunstick carriers use
/// the shipped `w_stunbaton.mdl` asset (there is no `w_stunstick.mdl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HeldWeaponKind {
    Stunstick,
    Pistol,
    Smg1,
    Shotgun,
    Crowbar,
    Ar2,
    Crossbow,
    Rpg,
}

impl HeldWeaponKind {
    /// Shipped world-model path for this weapon on an NPC hand attachment.
    pub(crate) fn model_path(self) -> &'static str {
        match self {
            HeldWeaponKind::Stunstick => "models/weapons/w_stunbaton.mdl",
            HeldWeaponKind::Pistol => "models/weapons/w_pistol.mdl",
            HeldWeaponKind::Smg1 => "models/weapons/w_smg1.mdl",
            HeldWeaponKind::Shotgun => "models/weapons/w_shotgun.mdl",
            HeldWeaponKind::Crowbar => "models/weapons/w_crowbar.mdl",
            HeldWeaponKind::Ar2 => "models/weapons/w_irifle.mdl",
            HeldWeaponKind::Crossbow => "models/weapons/w_crossbow.mdl",
            HeldWeaponKind::Rpg => "models/weapons/w_rocket_launcher.mdl",
        }
    }

    /// Matching player-facing pickup dropped on death, when supported by the
    /// current weapon roster. The stunstick is NPC-only and drops nothing.
    pub(crate) fn pickup_weapon(self) -> Option<engine_combat::WeaponId> {
        use engine_combat::WeaponId;
        match self {
            HeldWeaponKind::Stunstick => None,
            HeldWeaponKind::Pistol => Some(WeaponId::Pistol),
            HeldWeaponKind::Smg1 => Some(WeaponId::Smg1),
            HeldWeaponKind::Shotgun => Some(WeaponId::Shotgun),
            HeldWeaponKind::Crowbar => Some(WeaponId::Crowbar),
            HeldWeaponKind::Ar2 => Some(WeaponId::Ar2),
            HeldWeaponKind::Crossbow => Some(WeaponId::Crossbow),
            HeldWeaponKind::Rpg => Some(WeaponId::Rpg),
        }
    }
}

/// Resolve the held weapon for an NPC from its `additionalequipment` key
/// (`None` when the key is absent) or class default. An explicit `"0"` means
/// the NPC carries nothing, matching the FGD choices.
pub(crate) fn npc_held_weapon(class: NpcClass, equipment: Option<&str>) -> Option<HeldWeaponKind> {
    if let Some(equipment) = equipment {
        let lower = equipment.trim().to_ascii_lowercase();
        if lower.is_empty()
            || matches!(
                lower.as_str(),
                "0" | "none" | "nothing" | "weapon_none" | "false"
            )
        {
            return None;
        }
        if lower.contains("stunstick") || lower.contains("stunbaton") || lower.contains("baton") {
            return Some(HeldWeaponKind::Stunstick);
        }
        if lower.contains("smg") {
            return Some(HeldWeaponKind::Smg1);
        }
        if lower.contains("ar2") || lower.contains("irifle") {
            return Some(HeldWeaponKind::Ar2);
        }
        if lower.contains("shotgun") {
            return Some(HeldWeaponKind::Shotgun);
        }
        if lower.contains("pistol") {
            return Some(HeldWeaponKind::Pistol);
        }
        if lower.contains("crowbar") {
            return Some(HeldWeaponKind::Crowbar);
        }
        if lower.contains("crossbow") {
            return Some(HeldWeaponKind::Crossbow);
        }
        if lower.contains("rpg") || lower.contains("rocket") {
            return Some(HeldWeaponKind::Rpg);
        }
        return None;
    }
    match class {
        NpcClass::Combine => Some(HeldWeaponKind::Smg1),
        NpcClass::Metropolice => Some(HeldWeaponKind::Pistol),
        _ => None,
    }
}

fn normalize_activity_key(name: &str) -> String {
    let trimmed = name.trim();
    let stripped = trimmed
        .strip_prefix("ACT_")
        .or_else(|| trimmed.strip_prefix("act_"))
        .unwrap_or(trimmed);
    stripped.to_ascii_lowercase()
}

fn activity_candidates(
    activity: NpcActivity,
    class: NpcClass,
    state: NpcState,
) -> Vec<&'static str> {
    let specific: &[&'static str] = match (class, activity) {
        (NpcClass::Combine, NpcActivity::Idle) => &[
            "ACT_IDLE_SMG1",
            "ACT_IDLE_RIFLE",
            "ACT_IDLE_ANGRY_SMG1",
            "ACT_IDLE_ANGRY",
        ],
        (NpcClass::Combine, NpcActivity::Walk) => &[
            "ACT_WALK_RIFLE",
            "ACT_WALK_SMG1",
            "ACT_WALK_AIM_RIFLE",
            "ACT_WALK_AIM_SMG1",
        ],
        (NpcClass::Combine, NpcActivity::Run) => &[
            "ACT_RUN_RIFLE",
            "ACT_RUN_SMG1",
            "ACT_RUN_AIM_RIFLE",
            "ACT_RUN_AIM_SMG1",
        ],
        (NpcClass::Combine, NpcActivity::Attack) => &[
            "ACT_RANGE_ATTACK_SMG1",
            "ACT_RANGE_ATTACK_RIFLE",
            "ACT_RANGE_ATTACK1",
            "ACT_MELEE_ATTACK1",
        ],
        (NpcClass::Combine, NpcActivity::Dead) => &[
            "ACT_DIERAGDOLL",
            "ACT_DIE_BACKWARD",
            "ACT_DIE_FORWARD",
            "ACT_DIE_HEADSHOT",
            "ACT_DIE_GUTSHOT",
        ],
        (NpcClass::Metropolice, NpcActivity::Idle) => &[
            "ACT_IDLE_PISTOL",
            "ACT_IDLE_ANGRY_PISTOL",
            "ACT_IDLE_RELAXED",
        ],
        (NpcClass::Metropolice, NpcActivity::Walk) => {
            &["ACT_WALK_PISTOL", "ACT_WALK_AIM_PISTOL", "ACT_WALK_RELAXED"]
        }
        (NpcClass::Metropolice, NpcActivity::Run) => {
            &["ACT_RUN_PISTOL", "ACT_RUN_AIM_PISTOL", "ACT_RUN_RELAXED"]
        }
        (NpcClass::Metropolice, NpcActivity::Attack) => &[
            "ACT_RANGE_ATTACK_PISTOL",
            "ACT_RANGE_ATTACK1",
            "ACT_MELEE_ATTACK1",
        ],
        (NpcClass::Metropolice, NpcActivity::Dead) => &[
            "ACT_DIERAGDOLL",
            "ACT_DIE_BACKWARD",
            "ACT_DIE_FORWARD",
            "ACT_DIE_HEADSHOT",
        ],
        (NpcClass::Citizen | NpcClass::Vortigaunt, NpcActivity::Idle) => {
            &["ACT_IDLE_RELAXED", "ACT_IDLE_UNARMED"]
        }
        (NpcClass::Citizen | NpcClass::Vortigaunt, NpcActivity::Walk) => {
            &["ACT_WALK_RELAXED", "ACT_WALK_ALL", "ACT_WALK_UNARMED"]
        }
        (NpcClass::Citizen | NpcClass::Vortigaunt, NpcActivity::Run) => {
            &["ACT_RUN_RELAXED", "ACT_RUN_ALL", "ACT_RUN_UNARMED"]
        }
        (NpcClass::Citizen | NpcClass::Vortigaunt, NpcActivity::Attack) => &[
            "ACT_MELEE_ATTACK1",
            "ACT_RANGE_ATTACK1",
            "ACT_MELEE_ATTACK2",
        ],
        (NpcClass::TurretFloor, NpcActivity::Idle) => &["ACT_SCAN", "ACT_SEARCH"],
        (NpcClass::TurretFloor, NpcActivity::Attack) => {
            &["ACT_FIRE", "ACT_RANGE_ATTACK1", "ACT_ATTACK"]
        }
        (NpcClass::TurretFloor, NpcActivity::Deploy) => {
            &["ACT_DEPLOY", "ACT_OPEN", "ACT_ACTIVATE", "ACT_RAISE"]
        }
        (NpcClass::TurretFloor, NpcActivity::Hide) => {
            &["ACT_RETRACT", "ACT_CLOSE", "ACT_DEACTIVATE", "ACT_HIDE"]
        }
        (NpcClass::TurretFloor, NpcActivity::Dead) => &["ACT_DIE", "ACT_BROKEN"],
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Idle) => &[
            "ACT_FLY",
            "ACT_HOVER",
            "ACT_SEARCH",
            "ACT_HELICOPTER_PATROL",
            "ACT_GUNSHIP_PATROL",
            "ACT_DROPSHIP_PATROL",
        ],
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Walk)
        | (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Run) => {
            &["ACT_FLY", "ACT_HOVER"]
        }
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Attack) => &[
            "ACT_RANGE_ATTACK1",
            "ACT_RANGE_ATTACK",
            "ACT_ATTACK",
            "ACT_FIRE",
        ],
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Deploy) => {
            &["ACT_DEPLOY", "ACT_TAKEOFF", "ACT_FLY"]
        }
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Hide) => {
            &["ACT_RETRACT", "ACT_LAND", "ACT_HIDE"]
        }
        (NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship, NpcActivity::Dead) => {
            &["ACT_DIE", "ACT_CRASH", "ACT_DYING"]
        }
        (NpcClass::Strider, NpcActivity::Idle) => &["ACT_IDLE_ANGRY"],
        (NpcClass::Strider, NpcActivity::Walk) => &["ACT_WALK_HURRIED"],
        (NpcClass::Strider, NpcActivity::Run) => &["ACT_RUN_HURRIED", "ACT_WALK_HURRIED"],
        (NpcClass::Strider, NpcActivity::Attack) => {
            &["ACT_RANGE_ATTACK1", "ACT_MELEE_ATTACK1", "ACT_ATTACK"]
        }
        (NpcClass::Strider, NpcActivity::Dead) => &["ACT_DIE", "ACT_DYING"],
        (
            NpcClass::Zombie
            | NpcClass::FastZombie
            | NpcClass::PoisonZombie
            | NpcClass::ZombieTorso
            | NpcClass::Headcrab
            | NpcClass::Antlion
            | NpcClass::Rollermine
            | NpcClass::Manhack,
            NpcActivity::Attack,
        ) => &[
            "ACT_MELEE_ATTACK1",
            "ACT_RANGE_ATTACK1",
            "ACT_MELEE_ATTACK2",
        ],
        (
            NpcClass::Zombie
            | NpcClass::FastZombie
            | NpcClass::PoisonZombie
            | NpcClass::ZombieTorso
            | NpcClass::Headcrab
            | NpcClass::Antlion
            | NpcClass::Rollermine
            | NpcClass::Manhack,
            NpcActivity::Walk,
        ) => &["ACT_WALK_HURRIED", "ACT_WALK_STIMULATED"],
        _ => &[],
    };
    let generic: &[&'static str] = match activity {
        NpcActivity::Idle => &[
            "ACT_IDLE",
            "ACT_IDLE_RELAXED",
            "ACT_IDLE_ANGRY",
            "ACT_IDLE_UNARMED",
            "ACT_IDLE_AIMING",
            "ACT_SCAN",
            "ACT_SEARCH",
            "ACT_FLY",
            "ACT_HOVER",
        ],
        NpcActivity::Walk => &[
            "ACT_WALK",
            "ACT_WALK_ALL",
            "ACT_WALK_RELAXED",
            "ACT_WALK_HURRIED",
            "ACT_WALK_STIMULATED",
        ],
        NpcActivity::Run => &[
            "ACT_RUN",
            "ACT_RUN_ALL",
            "ACT_RUN_RELAXED",
            "ACT_RUN_HURRIED",
            "ACT_RUN_STIMULATED",
        ],
        NpcActivity::Attack => &[
            "ACT_MELEE_ATTACK1",
            "ACT_RANGE_ATTACK1",
            "ACT_ATTACK",
            "ACT_FIRE",
            "ACT_MELEE_ATTACK2",
        ],
        NpcActivity::Deploy => &[
            "ACT_DEPLOY",
            "ACT_OPEN",
            "ACT_ACTIVATE",
            "ACT_RAISE",
            "ACT_TAKEOFF",
        ],
        NpcActivity::Hide => &[
            "ACT_RETRACT",
            "ACT_CLOSE",
            "ACT_DEACTIVATE",
            "ACT_HIDE",
            "ACT_LAND",
        ],
        NpcActivity::Dead => &[
            "ACT_DIERAGDOLL",
            "ACT_DIE_BACKWARD",
            "ACT_DIE_FORWARD",
            "ACT_DIE_LEFT",
            "ACT_DIE_RIGHT",
            "ACT_DIE_HEADSHOT",
            "ACT_DIE_GUTSHOT",
            "ACT_DIE",
            "ACT_DYING",
        ],
    };
    let mut out = Vec::with_capacity(specific.len() + generic.len() + 1);
    if state == NpcState::Follow {
        out.push("ACT_FOLLOW");
    }
    out.extend_from_slice(specific);
    out.extend_from_slice(generic);
    out
}

fn activity_keywords(activity: NpcActivity) -> &'static [&'static str] {
    match activity {
        NpcActivity::Idle => &["idle", "scan", "search", "hover", "fly"],
        NpcActivity::Walk => &["walk"],
        NpcActivity::Run => &["run"],
        NpcActivity::Attack => &[
            "range_attack",
            "melee_attack",
            "attack",
            "shoot",
            "fire",
            "throw",
            "kick",
        ],
        NpcActivity::Deploy => &["deploy", "open", "activate", "raise", "takeoff"],
        NpcActivity::Hide => &["retract", "close", "deactivate", "hide", "land"],
        NpcActivity::Dead => &["die", "death", "dying", "ragdoll", "crash", "broken"],
    }
}

trait SequenceCatalog {
    fn len(&self) -> usize;
    fn activity_name(&self, idx: usize) -> &str;
    fn label(&self, idx: usize) -> &str;
    fn sequence_by_name(&self, name: &str) -> Option<usize>;
    fn sequence_by_any_activity(&self, activities: &[&str]) -> Option<usize>;
}

struct StudioCatalog<'a>(&'a StudioModel);

impl SequenceCatalog for StudioCatalog<'_> {
    fn len(&self) -> usize {
        self.0.sequences().len()
    }

    fn activity_name(&self, idx: usize) -> &str {
        self.0
            .sequences()
            .get(idx)
            .map(|seq| seq.activity_name.as_str())
            .unwrap_or("")
    }

    fn label(&self, idx: usize) -> &str {
        self.0
            .sequences()
            .get(idx)
            .map(|seq| seq.label.as_str())
            .unwrap_or("")
    }

    fn sequence_by_name(&self, name: &str) -> Option<usize> {
        self.0.sequence_by_name(name)
    }

    fn sequence_by_any_activity(&self, activities: &[&str]) -> Option<usize> {
        self.0.sequence_by_any_activity(activities)
    }
}

fn select_sequence_from_catalog(
    catalog: &dyn SequenceCatalog,
    class: NpcClass,
    activity: NpcActivity,
    state: NpcState,
) -> Option<usize> {
    let candidates = activity_candidates(activity, class, state);
    if let Some(seq) = catalog.sequence_by_any_activity(&candidates) {
        return Some(seq);
    }
    let keywords = activity_keywords(activity);
    for idx in 0..catalog.len() {
        let key = normalize_activity_key(catalog.activity_name(idx));
        if !key.is_empty()
            && keywords
                .iter()
                .any(|keyword| key.starts_with(keyword) || key.contains(keyword))
        {
            return Some(idx);
        }
    }
    let hints = engine_ai::anim::sequence_hints(activity, class);
    let extra_hints: &[&str] = match activity {
        NpcActivity::Attack => &["cannon"],
        _ => &[],
    };
    for idx in 0..catalog.len() {
        let label = catalog.label(idx).to_ascii_lowercase();
        if !label.is_empty()
            && (hints.iter().any(|hint| label.contains(hint))
                || extra_hints.iter().any(|hint| label.contains(hint)))
        {
            return Some(idx);
        }
    }
    None
}

fn select_sequence(
    model: &StudioModel,
    class: NpcClass,
    activity: NpcActivity,
    state: NpcState,
) -> Option<usize> {
    let catalog = StudioCatalog(model);
    select_sequence_from_catalog(&catalog, class, activity, state)
}

fn select_pain_from_catalog(catalog: &dyn SequenceCatalog) -> Option<usize> {
    const PAIN_CANDIDATES: &[&str] = &[
        "ACT_PAIN_LIGHT",
        "ACT_PAIN_HEAVY",
        "ACT_PAIN",
        "ACT_SMALL_FLINCH",
        "ACT_BIG_FLINCH",
        "ACT_FLINCH",
    ];
    if let Some(seq) = catalog.sequence_by_any_activity(PAIN_CANDIDATES) {
        return Some(seq);
    }
    for idx in 0..catalog.len() {
        let key = normalize_activity_key(catalog.activity_name(idx));
        if key.contains("pain") || key.contains("flinch") {
            return Some(idx);
        }
    }
    for idx in 0..catalog.len() {
        let label = catalog.label(idx).to_ascii_lowercase();
        if label.contains("pain") || label.contains("flinch") {
            return Some(idx);
        }
    }
    None
}

fn select_pain_sequence(model: &StudioModel) -> Option<usize> {
    let catalog = StudioCatalog(model);
    select_pain_from_catalog(&catalog)
}

fn fallback_sequence(model: &StudioModel) -> Option<usize> {
    if model.sequences().is_empty() {
        return None;
    }
    model
        .sequences()
        .iter()
        .position(|seq| seq.is_looping())
        .or(Some(0))
}

/// Select the studio sequence for a `scripted_sequence` pose request:
/// exact sequence label, activity name, token/keyword match, sit-specific
/// fallback, then the class's nearest idle sequence.
fn select_scripted_sequence_from_catalog(
    catalog: &dyn SequenceCatalog,
    class: NpcClass,
    request: &str,
) -> Option<usize> {
    let trimmed = request.trim();
    if trimmed.is_empty() {
        return select_sequence_from_catalog(catalog, class, NpcActivity::Idle, NpcState::Idle);
    }
    if let Some(seq) = catalog.sequence_by_name(trimmed) {
        return Some(seq);
    }
    let lower = trimmed.to_ascii_lowercase();
    for idx in 0..catalog.len() {
        if catalog.label(idx).trim().eq_ignore_ascii_case(trimmed) {
            return Some(idx);
        }
    }
    if let Some(seq) = catalog.sequence_by_any_activity(&[trimmed]) {
        return Some(seq);
    }
    let activity_key = normalize_activity_key(trimmed);
    if !activity_key.is_empty() {
        for idx in 0..catalog.len() {
            if normalize_activity_key(catalog.activity_name(idx)) == activity_key {
                return Some(idx);
            }
        }
    }
    // Exact substring / token score against labels and activities.
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 3)
        .collect();
    let mut best: Option<(usize, usize)> = None;
    for idx in 0..catalog.len() {
        let label = catalog.label(idx).to_ascii_lowercase();
        let activity = normalize_activity_key(catalog.activity_name(idx));
        if label == lower {
            return Some(idx);
        }
        let score = tokens
            .iter()
            .filter(|token| label.contains(**token) || activity.contains(**token))
            .count();
        if score > 0 && best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((idx, score));
        }
    }
    if let Some((idx, _)) = best {
        return Some(idx);
    }
    // Sit requests without an exact shipped label still land on a sitting
    // pose when the model has one, rather than a standing idle.
    if lower.contains("sit")
        || lower.contains("chair")
        || lower.contains("couch")
        || lower.contains("bench")
    {
        if let Some(seq) = catalog.sequence_by_any_activity(&[
            "ACT_BUSY_SIT_CHAIR",
            "ACT_BUSY_SIT_GROUND",
            "ACT_BUSY_SIT_CHAIR_ENTRY",
        ]) {
            return Some(seq);
        }
        for idx in 0..catalog.len() {
            if catalog.label(idx).to_ascii_lowercase().contains("sit") {
                return Some(idx);
            }
        }
    }
    // Nearest idle fallback via normal activity selection keywords.
    let idle_candidates = activity_candidates(NpcActivity::Idle, class, NpcState::Idle);
    if let Some(seq) = catalog.sequence_by_any_activity(&idle_candidates) {
        return Some(seq);
    }
    for idx in 0..catalog.len() {
        let key = normalize_activity_key(catalog.activity_name(idx));
        if !key.is_empty()
            && activity_keywords(NpcActivity::Idle)
                .iter()
                .any(|k| key.contains(k))
        {
            return Some(idx);
        }
    }
    for idx in 0..catalog.len() {
        let label = catalog.label(idx).to_ascii_lowercase();
        if label.contains("idle") {
            return Some(idx);
        }
    }
    (catalog.len() > 0).then_some(0)
}

fn select_scripted_sequence(model: &StudioModel, class: NpcClass, request: &str) -> Option<usize> {
    let catalog = StudioCatalog(model);
    select_scripted_sequence_from_catalog(&catalog, class, request)
        .or_else(|| select_sequence(model, class, NpcActivity::Idle, NpcState::Idle))
        .or_else(|| fallback_sequence(model))
}

/// Compose the NPC model→world matrix with the hand attachment transform for
/// a held weapon world model. This preserves the NPC's rotation and scale.
fn weapon_model_matrix(npc_model_matrix: Mat4, attachment_model_matrix: Mat4) -> Mat4 {
    npc_model_matrix * attachment_model_matrix
}

const WEAPON_ATTACHMENT_NAMES: &[&str] = &[
    "anim_attachment_RH",
    "RHand",
    "rhand",
    "hand_R",
    "hand1_R",
    "right_hand",
    "anim_attachment_LH",
    "LHand",
    "lhand",
    "hand_L",
    "hand1_L",
    "left_hand",
];

const WEAPON_FALLBACK_BONES: &[&str] = &[
    "ValveBiped.Bip01_R_Hand",
    "ValveBiped.Bip01_L_Hand",
    "ValveBiped.hand1_R",
    "ValveBiped.hand1_L",
];

fn finite_matrix(m: Mat4) -> Option<Mat4> {
    m.to_cols_array().iter().all(|v| v.is_finite()).then_some(m)
}

/// Locate the NPC's right-hand weapon attachment in model space: named
/// attachment first (`anim_attachment_RH` / `RHand` on HL2 humanoids), then a
/// fallback hand bone world matrix.
fn weapon_attachment_matrix(anim: &AnimInstance) -> Option<Mat4> {
    for name in WEAPON_ATTACHMENT_NAMES {
        if let Some(matrix) = anim.attachment_matrix(name)
            && let Some(matrix) = finite_matrix(matrix)
        {
            return Some(matrix);
        }
    }
    let world = anim.world_bones();
    let model = anim.model();
    for bone_name in WEAPON_FALLBACK_BONES {
        if let Some(index) = model.bone_index(bone_name)
            && let Some(matrix) = world.get(index).copied()
            && let Some(matrix) = finite_matrix(matrix)
        {
            return Some(matrix);
        }
    }
    for (index, bone) in model.bones().iter().enumerate() {
        let name = bone.name.to_ascii_lowercase();
        if (name.contains("r_hand") || name.contains("hand1_r") || name.contains("rightclaw"))
            && let Some(matrix) = world.get(index).copied()
            && let Some(matrix) = finite_matrix(matrix)
        {
            return Some(matrix);
        }
    }
    None
}

fn effective_activity_policy(
    class: NpcClass,
    alive: bool,
    deployed: bool,
    activity: NpcActivity,
    state: NpcState,
    has_deploy_sequence: bool,
) -> NpcActivity {
    if !alive {
        return NpcActivity::Dead;
    }
    if config_for(class).deploys {
        if !deployed {
            return NpcActivity::Hide;
        }
        if activity == NpcActivity::Attack || state == NpcState::Attack {
            return NpcActivity::Attack;
        }
        if has_deploy_sequence {
            return NpcActivity::Deploy;
        }
        return NpcActivity::Idle;
    }
    if activity == NpcActivity::Dead {
        NpcActivity::Idle
    } else {
        activity
    }
}

fn npc_model_matrix_scaled(position: Vec3, yaw_deg: f32, scale: f32) -> Mat4 {
    let position = if position.is_finite() {
        position
    } else {
        Vec3::ZERO
    };
    let yaw = if yaw_deg.is_finite() { yaw_deg } else { 0.0 };
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    Mat4::from_translation(position)
        * Mat4::from_rotation_z(yaw.to_radians())
        * Mat4::from_scale(Vec3::splat(scale))
}

fn npc_model_matrix(position: Vec3, yaw_deg: f32) -> Mat4 {
    npc_model_matrix_scaled(position, yaw_deg, 1.0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpcOneShot {
    Pain,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PoseSelection {
    Activity(NpcActivity, NpcState),
    Scripted {
        owner: EntityId,
        request: String,
        looping: bool,
    },
}

struct NpcSkinState {
    model_index: usize,
    skin: u32,
    bodygroups: Vec<u8>,
    scale: f32,
    anim: AnimInstance,
    last_selection: Option<PoseSelection>,
    one_shot: Option<NpcOneShot>,
    pain_pending: bool,
    dead_sequence_applied: bool,
    has_deploy_sequence: bool,
    weapon_spec: Option<HeldWeaponKind>,
    weapon_model: Option<usize>,
}

/// Per-actor skinned idle state for map `cycler_actor` entities (e.g. the
/// d1_trainstation_01 G-Man). They are rendered through the world skinned
/// pass from their entity transform and are not culled by prop/PVS logic.
struct MapActorSkinState {
    model_index: usize,
    skin: u32,
    bodygroups: Vec<u8>,
    anim: AnimInstance,
}

/// World pose sampled for a `cycler_actor` each frame.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MapActorPose {
    pub id: EntityId,
    pub position: Vec3,
    pub yaw: f32,
}

fn apply_activity_sequence(
    state: &mut NpcSkinState,
    model: &StudioModel,
    class: NpcClass,
    activity: NpcActivity,
    npc_state: NpcState,
) {
    let selected =
        select_sequence(model, class, activity, npc_state).or_else(|| fallback_sequence(model));
    let Some(seq) = selected else {
        return;
    };
    let looping = if activity == NpcActivity::Dead {
        false
    } else {
        model
            .sequences()
            .get(seq)
            .is_some_and(|desc| desc.is_looping())
    };
    if state.anim.sequence() == Some(seq) {
        state.anim.set_looping(looping);
        if state.anim.is_finished() && looping {
            state.anim.play(seq, true);
        }
    } else {
        let fade = if state.anim.sequence().is_some() {
            ACTIVITY_FADE_SECS
        } else {
            0.0
        };
        state.anim.crossfade_to_looping(seq, looping, fade);
    }
}

fn apply_scripted_sequence(
    state: &mut NpcSkinState,
    model: &StudioModel,
    class: NpcClass,
    request: &str,
    force_loop: bool,
) {
    let selected =
        select_scripted_sequence(model, class, request).or_else(|| fallback_sequence(model));
    let Some(seq) = selected else {
        return;
    };
    let sequence_loops = model
        .sequences()
        .get(seq)
        .is_some_and(|desc| desc.is_looping());
    let looping = force_loop || sequence_loops;
    if state.anim.sequence() == Some(seq) {
        state.anim.set_looping(looping);
        if state.anim.is_finished() && looping {
            state.anim.play(seq, true);
        }
    } else {
        let fade = if state.anim.sequence().is_some() {
            ACTIVITY_FADE_SECS
        } else {
            0.0
        };
        state.anim.crossfade_to_looping(seq, looping, fade);
    }
}

fn apply_dead_pose(state: &mut NpcSkinState, model: &StudioModel, class: NpcClass) {
    state.one_shot = None;
    state.pain_pending = false;
    state.last_selection = None;
    let selected = select_sequence(model, class, NpcActivity::Dead, NpcState::Dead)
        .or_else(|| fallback_sequence(model));
    if let Some(seq) = selected {
        state.anim.play(seq, false);
        state.anim.set_looping(false);
    } else if state.anim.sequence().is_some() {
        state.anim.set_looping(false);
        state.anim.set_rate(0.0);
    }
}

fn advance_alive_state(state: &mut NpcSkinState, model: &StudioModel, npc: &Npc, dt: f32) {
    if state.dead_sequence_applied {
        state.dead_sequence_applied = false;
        state.last_selection = None;
        state.one_shot = None;
    }
    if let Some(scripted) = npc.scripted.as_ref() {
        let request = scripted.pose_request().to_string();
        let looping = scripted.pose_loops();
        let selection = PoseSelection::Scripted {
            owner: scripted.sequence_entity,
            request: request.clone(),
            looping,
        };
        if state.last_selection.as_ref() != Some(&selection) {
            apply_scripted_sequence(state, model, npc.class, &request, looping);
            state.last_selection = Some(selection);
        }
        state.one_shot = None;
        state.pain_pending = false;
        state.anim.advance(dt);
        let _ = state.anim.take_events();
        return;
    }
    if state.one_shot == Some(NpcOneShot::Pain) && state.anim.is_finished() {
        state.one_shot = None;
        state.last_selection = None;
    }
    let activity = effective_activity_policy(
        npc.class,
        npc.alive,
        npc.deployed,
        npc.activity,
        npc.state,
        state.has_deploy_sequence,
    );
    let selection = PoseSelection::Activity(activity, npc.state);
    let pain_active = state.one_shot.is_some();
    if state.last_selection.as_ref() != Some(&selection) {
        if pain_active {
            state.last_selection = None;
        } else {
            apply_activity_sequence(state, model, npc.class, activity, npc.state);
            state.last_selection = Some(selection);
        }
    } else if !pain_active && activity == NpcActivity::Attack && state.anim.is_finished() {
        apply_activity_sequence(state, model, npc.class, activity, npc.state);
    }
    if state.pain_pending {
        state.pain_pending = false;
        if let Some(seq) = select_pain_sequence(model) {
            state.anim.crossfade_to_looping(seq, false, PAIN_FADE_SECS);
            state.one_shot = Some(NpcOneShot::Pain);
            state.last_selection = None;
        }
    }
    state.anim.advance(dt);
    let _ = state.anim.take_events();
}

/// Cached per-model bone→ragdoll-part mapping plus the reference pose and
/// inverse bind matrices needed to bind a physics ragdoll to model bones.
#[derive(Debug, Clone)]
struct RagdollBoneMapping {
    /// Canonical [`RagdollPartKind`] index per model bone.
    bone_parts: Vec<u8>,
    /// Model-space reference-pose world-from-bone matrices.
    reference_world: Vec<Mat4>,
    /// Inverse bind matrices (`pose_to_bone`) per model bone.
    pose_to_bone: Vec<Mat4>,
    /// Hand bone + local attachment transform used to keep held weapons on
    /// skinned ragdolls.
    weapon_attachment: Option<(usize, Mat4)>,
}

impl RagdollBoneMapping {
    fn from_studio(model: &StudioModel) -> Option<Self> {
        let bones = model.bones();
        if bones.is_empty() {
            return None;
        }
        let reference_world = reference_pose_world_bones(model);
        let names: Vec<&str> = bones.iter().map(|bone| bone.name.as_str()).collect();
        let bone_parts = map_bone_names_to_parts(&names, &reference_world);
        let pose_to_bone = model.pose_to_bone_matrices().to_vec();
        let weapon_attachment = weapon_attachment_binding(model);
        Some(Self {
            bone_parts,
            reference_world,
            pose_to_bone,
            weapon_attachment,
        })
    }
}

/// Resolve the hand attachment descriptor (bone index + local transform)
/// once per model for ragdoll held-weapon draws.
fn weapon_attachment_binding(model: &StudioModel) -> Option<(usize, Mat4)> {
    for name in WEAPON_ATTACHMENT_NAMES {
        let Some(index) = model.attachment_index(name) else {
            continue;
        };
        let Some(attachment) = model.attachments().get(index) else {
            continue;
        };
        let Ok(bone) = usize::try_from(attachment.local_bone) else {
            continue;
        };
        if bone < model.bones().len() {
            return Some((bone, mat4_from_matrix3x4(&attachment.local)));
        }
    }
    for bone_name in WEAPON_FALLBACK_BONES {
        if let Some(index) = model.bone_index(bone_name) {
            return Some((index, Mat4::IDENTITY));
        }
    }
    for (index, bone) in model.bones().iter().enumerate() {
        let name = bone.name.to_ascii_lowercase();
        if name.contains("r_hand") || name.contains("hand1_r") || name.contains("rightclaw") {
            return Some((index, Mat4::IDENTITY));
        }
    }
    None
}

/// World transform for a held weapon attached to a ragdoll hand bone.
/// `skin_matrix` maps bind-space vertices to world (`current_part * ... *
/// reference * pose_to_bone`), so removing `pose_to_bone` gives the current
/// world-from-bone matrix; applying the attachment local transform then yields
/// the weapon model→world matrix.
fn ragdoll_weapon_attachment_matrix(
    skin_matrix: Mat4,
    pose_to_bone: Mat4,
    attachment_local: Mat4,
) -> Option<Mat4> {
    let inverse_bind = finite_matrix(pose_to_bone.inverse())?;
    let bone_world = finite_matrix(skin_matrix * inverse_bind)?;
    finite_matrix(bone_world * attachment_local)
}

/// Model-space world-from-bone matrices of a reference pose used to bind the
/// skeleton to ragdoll bodies. Prefers the shipped death-ragdoll start pose
/// (`ACT_DIERAGDOLL`), then other death/idle poses and finally the bind pose.
fn reference_pose_world_bones(model: &StudioModel) -> Vec<Mat4> {
    let seq = model
        .sequence_by_activity("ACT_DIERAGDOLL")
        .or_else(|| {
            model.sequence_by_any_activity(&[
                "ACT_DIE_BACKWARD",
                "ACT_DIE_FORWARD",
                "ACT_DIE_HEADSHOT",
                "ACT_IDLE_RELAXED",
                "ACT_IDLE",
            ])
        })
        .or_else(|| model.sequences().iter().position(|s| s.is_looping()))
        .or_else(|| (!model.sequences().is_empty()).then_some(0));
    let mut local = Vec::new();
    let sampled = seq.is_some_and(|seq| model.sample_sequence(seq, 0.0, &[], &mut local));
    if !sampled {
        local = model.bind_pose();
    }
    let mut world = Vec::new();
    model.compute_world_bones(&local, &mut world);
    world
}

fn bone_tokens(bare: &str) -> Vec<&str> {
    bare.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .collect()
}

fn limb_token_side(token: &str) -> Option<bool> {
    let trimmed = token.trim_end_matches(|c: char| c.is_ascii_digit());
    if trimmed.len() < 2 {
        return None;
    }
    let is_limb = trimmed.contains("arm")
        || trimmed.contains("leg")
        || trimmed.contains("thigh")
        || trimmed.contains("calf")
        || trimmed.contains("hand")
        || trimmed.contains("foot")
        || trimmed.contains("toe")
        || trimmed.contains("clavicle")
        || trimmed.contains("clavical")
        || trimmed.contains("shoulder")
        || trimmed.contains("finger");
    if !is_limb {
        return None;
    }
    match trimmed.as_bytes().last().copied() {
        Some(b'l') => Some(true),
        Some(b'r') => Some(false),
        _ => None,
    }
}

/// Left/right side hint from a shipped bone name (`L_UpperArm`, `arm1_L`,
/// `UpperArmL_Bone`, `LegMidR2_Bone`, ...). `true` = left.
fn detect_bone_side(bare: &str) -> Option<bool> {
    let tokens = bone_tokens(bare);
    for token in &tokens {
        if *token == "left" || *token == "l" {
            return Some(true);
        }
        if *token == "right" || *token == "r" {
            return Some(false);
        }
    }
    tokens.iter().find_map(|token| limb_token_side(token))
}

fn first_digit_after(bare: &str, marker: &str) -> Option<u32> {
    let start = bare.find(marker)? + marker.len();
    bare[start..].chars().find_map(|c| c.to_digit(10))
}

/// Classify a studio bone name to a canonical ragdoll part. Covers shipped
/// ValveBiped, Vortigaunt, zombie/headcrab and Antlion naming conventions;
/// returns `None` for attachments/unknown bones so the caller can fall back
/// to the nearest mapped part.
fn classify_bone_part(name: &str) -> Option<RagdollPartKind> {
    let lower = name.to_ascii_lowercase();
    let bare = lower.rsplit('.').next().unwrap_or(&lower).trim();
    // Headcrab body/cube names on zombies are noisy extra submodels: let the
    // nearest-part positional fallback place them against the reference pose.
    if bare.contains("headcrab") || bare.starts_with("hc5") || bare.starts_with("hcb") {
        return None;
    }
    // Headcrab limbs (`HC_*`) ride on the zombie's head.
    if bare.starts_with("hc_") {
        return Some(RagdollPartKind::Head);
    }
    if bare.contains("spinecontrol") {
        return Some(RagdollPartKind::Chest);
    }
    if bare.contains("bodycontrol") || bare.contains("hipcontrol") || bare.contains("holecontrol") {
        return Some(RagdollPartKind::Pelvis);
    }
    if bare.contains("neck") {
        return Some(RagdollPartKind::Chest);
    }
    if bare.contains("head") || bare.contains("fang") || bare.contains("jaw") {
        return Some(RagdollPartKind::Head);
    }
    if bare.contains("clavicle")
        || bare.contains("clavical")
        || bare.contains("shoulder")
        || bare.contains("wing")
    {
        return Some(RagdollPartKind::Chest);
    }
    if bare.contains("pelvis") {
        return Some(RagdollPartKind::Pelvis);
    }
    if bare.contains("hips") || bare == "hip" {
        return Some(RagdollPartKind::Pelvis);
    }
    if bare.contains("chest") {
        return Some(RagdollPartKind::Chest);
    }
    if bare.contains("spine") {
        let level = first_digit_after(bare, "spine").unwrap_or(0);
        return Some(if level >= 1 {
            RagdollPartKind::Chest
        } else {
            RagdollPartKind::Pelvis
        });
    }
    if bare == "bip01" || bare.ends_with("bip01") {
        return Some(RagdollPartKind::Pelvis);
    }
    if bare.contains("body") || bare.contains("root") {
        return Some(RagdollPartKind::Pelvis);
    }
    if bare.contains("back") {
        return Some(RagdollPartKind::Chest);
    }
    let side = detect_bone_side(bare)?;
    let (upper_arm, lower_arm, upper_leg, lower_leg) = if side {
        (
            RagdollPartKind::UpperArmL,
            RagdollPartKind::LowerArmL,
            RagdollPartKind::UpperLegL,
            RagdollPartKind::LowerLegL,
        )
    } else {
        (
            RagdollPartKind::UpperArmR,
            RagdollPartKind::LowerArmR,
            RagdollPartKind::UpperLegR,
            RagdollPartKind::LowerLegR,
        )
    };
    if bare.contains("upperarm") || bare.contains("upper_arm") {
        return Some(upper_arm);
    }
    if bare.contains("forearm")
        || bare.contains("fore_arm")
        || bare.contains("lower_arm")
        || bare.contains("lowerarm")
    {
        return Some(lower_arm);
    }
    if let Some(segment) = first_digit_after(bare, "arm") {
        return Some(if segment <= 1 { upper_arm } else { lower_arm });
    }
    if bare.contains("hand")
        || bare.contains("finger")
        || bare.contains("thumb")
        || bare.contains("index")
        || bare.contains("pinky")
        || bare.contains("palm")
    {
        return Some(lower_arm);
    }
    if bare.contains("thigh") || bare.contains("upperleg") || bare.contains("upper_leg") {
        return Some(upper_leg);
    }
    if bare.contains("calf")
        || bare.contains("shin")
        || bare.contains("lowerleg")
        || bare.contains("lower_leg")
    {
        return Some(lower_leg);
    }
    if bare.contains("foot") || bare.contains("ankle") || bare.contains("toe") {
        return Some(lower_leg);
    }
    if bare.contains("leg")
        && let Some(segment) = first_digit_after(bare, "leg")
    {
        return Some(if segment <= 1 { upper_leg } else { lower_leg });
    }
    None
}

fn fallback_part_centers(
    sums: &[Vec3; RAGDOLL_PART_COUNT],
    counts: &[usize; RAGDOLL_PART_COUNT],
    reference_positions: &[Vec3],
) -> [Vec3; RAGDOLL_PART_COUNT] {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    for pos in reference_positions {
        if pos.is_finite() {
            mins = mins.min(*pos);
            maxs = maxs.max(*pos);
        }
    }
    if !mins.is_finite() || !maxs.is_finite() {
        mins = Vec3::new(-10.0, -10.0, 0.0);
        maxs = Vec3::new(10.0, 10.0, 72.0);
    }
    let span = (maxs - mins).max(Vec3::splat(1.0));
    let cx = (mins.x + maxs.x) * 0.5;
    let cy = (mins.y + maxs.y) * 0.5;
    let height = span.z;
    let lateral = (span.x.max(span.y) * 0.22).max(1.0);
    let canonical = |kind: RagdollPartKind| -> Vec3 {
        match kind {
            RagdollPartKind::Pelvis => Vec3::new(cx, cy, mins.z + height * 0.50),
            RagdollPartKind::Chest => Vec3::new(cx, cy, mins.z + height * 0.72),
            RagdollPartKind::Head => Vec3::new(cx, cy, mins.z + height * 0.93),
            RagdollPartKind::UpperArmL => Vec3::new(cx, cy + lateral, mins.z + height * 0.80),
            RagdollPartKind::LowerArmL => Vec3::new(cx, cy + lateral * 1.2, mins.z + height * 0.55),
            RagdollPartKind::UpperArmR => Vec3::new(cx, cy - lateral, mins.z + height * 0.80),
            RagdollPartKind::LowerArmR => Vec3::new(cx, cy - lateral * 1.2, mins.z + height * 0.55),
            RagdollPartKind::UpperLegL => Vec3::new(cx, cy + lateral * 0.4, mins.z + height * 0.36),
            RagdollPartKind::LowerLegL => Vec3::new(cx, cy + lateral * 0.4, mins.z + height * 0.14),
            RagdollPartKind::UpperLegR => Vec3::new(cx, cy - lateral * 0.4, mins.z + height * 0.36),
            RagdollPartKind::LowerLegR => Vec3::new(cx, cy - lateral * 0.4, mins.z + height * 0.14),
        }
    };
    let mut centers = [Vec3::ZERO; RAGDOLL_PART_COUNT];
    for kind in RagdollPartKind::ALL {
        let index = kind.index();
        centers[index] = if counts[index] > 0 {
            sums[index] / counts[index] as f32
        } else {
            canonical(kind)
        };
    }
    centers
}

/// Map every skeleton bone to a canonical ragdoll part: shipped-name
/// classification first, nearest mapped-part centroid as positional fallback.
fn map_bone_names_to_parts(names: &[&str], reference_world: &[Mat4]) -> Vec<u8> {
    let positions: Vec<Vec3> = (0..names.len())
        .map(|index| {
            reference_world
                .get(index)
                .map(|matrix| matrix.w_axis.truncate())
                .filter(|pos| pos.is_finite())
                .unwrap_or(Vec3::ZERO)
        })
        .collect();
    let matched: Vec<Option<RagdollPartKind>> =
        names.iter().map(|name| classify_bone_part(name)).collect();
    let mut sums = [Vec3::ZERO; RAGDOLL_PART_COUNT];
    let mut counts = [0usize; RAGDOLL_PART_COUNT];
    for (index, kind) in matched.iter().enumerate() {
        let Some(kind) = kind else { continue };
        if reference_world.get(index).is_some() && positions[index].is_finite() {
            sums[kind.index()] += positions[index];
            counts[kind.index()] += 1;
        }
    }
    let centers = fallback_part_centers(&sums, &counts, &positions);
    let mut out = Vec::with_capacity(names.len());
    for (index, kind) in matched.into_iter().enumerate() {
        let kind = kind.unwrap_or_else(|| {
            let pos = positions[index];
            if !pos.is_finite() {
                return RagdollPartKind::Pelvis;
            }
            RagdollPartKind::ALL
                .iter()
                .copied()
                .min_by(|a, b| {
                    let da = centers[a.index()].distance_squared(pos);
                    let db = centers[b.index()].distance_squared(pos);
                    da.total_cmp(&db)
                })
                .unwrap_or(RagdollPartKind::Pelvis)
        });
        out.push(kind.index() as u8);
    }
    out
}

/// Held weapon draw state carried by a skinned ragdoll.
struct RagdollWeaponDraw {
    model_index: usize,
    model_matrix: Mat4,
}

/// Per-frame skinned draw state for one dead ragdolled NPC.
struct RagdollDrawState {
    id: EntityId,
    model_index: usize,
    skin: u32,
    bodygroups: Vec<u8>,
    matrices: Vec<Mat4>,
    weapon: Option<RagdollWeaponDraw>,
}

/// Fully parsed/built NPC studio model ready to insert into the runtime.
struct PreparedNpcModel {
    gpu: SkinnedModelData,
    model: Arc<StudioModel>,
    ragdoll_mapping: Option<RagdollBoneMapping>,
    log_line: String,
}

/// Fully parsed/built held-weapon skinned model ready to insert.
struct PreparedWeaponModel {
    gpu: SkinnedModelData,
    bind: Vec<Mat4>,
    log_line: String,
}

enum LoadedModel {
    Npc(Result<Option<PreparedNpcModel>, String>),
    Weapon(Result<Option<PreparedWeaponModel>, String>),
}

fn load_prepared_npc_model(db: &AssetDb, key: &str) -> Result<Option<PreparedNpcModel>, String> {
    let model = load_studio_model(db, key).map_err(|error| error.to_string())?;
    let mut missing_textures = 0usize;
    let mut gpu = build_skinned_model_logged(&model, Some(db), |_name| {
        missing_textures += 1;
    });
    if gpu.meshes.is_empty() {
        return Ok(None);
    }
    // Include the normalized path in the renderer cache signature so two
    // paths with identical internal MDL names still cache independently.
    gpu.name = format!("npc:{key}:{}", gpu.name);
    let stats = model.stats.clone();
    let materials = gpu.materials.len();
    let meshes = gpu.meshes.len();
    let ragdoll_mapping = RagdollBoneMapping::from_studio(&model);
    let mapped_bones = ragdoll_mapping
        .as_ref()
        .map(|mapping| mapping.bone_parts.len())
        .unwrap_or(0);
    let log_line = format!(
        "[npc-skinned] loaded {key}: bones={} seqs={} anims={} meshes={meshes} materials={materials} missing_tex={missing_textures} bad_tracks={} ragdoll_bones={mapped_bones}",
        stats.num_bones, stats.num_sequences, stats.num_animations, stats.bad_tracks
    );
    Ok(Some(PreparedNpcModel {
        gpu,
        model: Arc::new(model),
        ragdoll_mapping,
        log_line,
    }))
}

fn load_prepared_weapon_model(
    db: &AssetDb,
    key: &str,
) -> Result<Option<PreparedWeaponModel>, String> {
    let model = load_studio_model(db, key).map_err(|error| error.to_string())?;
    let mut missing_textures = 0usize;
    let mut gpu = build_skinned_model_logged(&model, Some(db), |_name| {
        missing_textures += 1;
    });
    if gpu.meshes.is_empty() {
        return Ok(None);
    }
    gpu.name = format!("weapon:{key}:{}", gpu.name);
    let bind = AnimInstance::new(Arc::new(model))
        .skinning_matrices()
        .to_vec();
    let meshes = gpu.meshes.len();
    let bones = bind.len();
    let log_line = format!(
        "[npc-skinned] loaded held weapon {key}: bones={bones} meshes={meshes} missing_tex={missing_textures}"
    );
    Ok(Some(PreparedWeaponModel {
        gpu,
        bind,
        log_line,
    }))
}

/// Cached skinned NPC models + per-NPC animation state for one gameplay map.
#[derive(Default)]
pub struct NpcSkinnedRuntime {
    /// Normalized path -> model slot (`None` caches a failed/absent load).
    model_indices: HashMap<String, Option<usize>>,
    /// Normalized held-weapon model path -> shared skinned model slot.
    weapon_model_indices: HashMap<String, Option<usize>>,
    models: Vec<SkinnedModelData>,
    studio_models: Vec<Option<Arc<StudioModel>>>,
    /// Parallel to `models`: bind-pose skinning matrices for weapon models
    /// (`None` for animated NPC models, which own an `AnimInstance`).
    model_bind_skinning: Vec<Option<Vec<Mat4>>>,
    /// Per-model ragdoll bone mapping (`None` when the model cannot map).
    ragdoll_mappings: Vec<Option<RagdollBoneMapping>>,
    states: HashMap<EntityId, NpcSkinState>,
    /// NPCs whose corpse/ragdoll was despawned; never recreate skin state or
    /// emit skinned draws for them again.
    hidden: HashSet<EntityId>,
    cycler_states: HashMap<EntityId, MapActorSkinState>,
    /// Per-entity rigid bindings for active ragdolls (cleaned up when the
    /// physics ragdoll record is removed).
    ragdoll_rigs: HashMap<EntityId, RagdollSkinRig>,
    /// Per-frame skinned draw state for active ragdolled NPCs.
    ragdoll_draws: Vec<RagdollDrawState>,
}

impl NpcSkinnedRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn models(&self) -> &[SkinnedModelData] {
        &self.models
    }

    pub fn loaded_model_count(&self) -> usize {
        self.models.len()
    }

    pub fn skinned_npc_count(&self) -> usize {
        self.states.len()
    }

    pub fn has_skinned_state(&self, id: EntityId) -> bool {
        self.states.contains_key(&id)
    }

    /// Drop the per-NPC skinned animation state/rig and suppress recreating it
    /// when its ragdoll/corpse despawns.
    pub fn despawn_npc(&mut self, id: EntityId) {
        self.hidden.insert(id);
        self.states.remove(&id);
        self.ragdoll_rigs.remove(&id);
        self.ragdoll_draws.retain(|draw| draw.id != id);
        self.cycler_states.remove(&id);
    }

    /// Number of map `cycler_actor` entities with a skinned idle state.
    pub fn cycler_actor_count(&self) -> usize {
        self.cycler_states.len()
    }

    #[allow(dead_code)] // test/introspection hook
    pub fn has_cycler_actor(&self, id: EntityId) -> bool {
        self.cycler_states.contains_key(&id)
    }

    /// Register a map `cycler_actor` (model must already be cached through
    /// [`Self::ensure_model_from_db`]) and start its looping idle pose.
    pub fn register_cycler_actor(
        &mut self,
        id: EntityId,
        model_path: &str,
        skin: u32,
        bodygroups: Vec<u8>,
    ) -> bool {
        if self.cycler_states.contains_key(&id) {
            return true;
        }
        let key = npc_model_cache_key(model_path);
        let Some(Some(model_index)) = self.model_indices.get(&key).copied() else {
            return false;
        };
        let Some(studio) = self
            .studio_models
            .get(model_index)
            .and_then(Option::as_ref)
            .cloned()
        else {
            return false;
        };
        let mut anim = AnimInstance::new(Arc::clone(&studio));
        let selected = select_sequence(
            studio.as_ref(),
            NpcClass::Citizen,
            NpcActivity::Idle,
            NpcState::Idle,
        )
        .or_else(|| fallback_sequence(studio.as_ref()));
        if let Some(seq) = selected {
            let looping = studio
                .sequences()
                .get(seq)
                .is_some_and(|desc| desc.is_looping());
            anim.crossfade_to_looping(seq, looping, 0.0);
        }
        self.cycler_states.insert(
            id,
            MapActorSkinState {
                model_index,
                skin,
                bodygroups,
                anim,
            },
        );
        true
    }

    /// Advance all map `cycler_actor` idle animations.
    pub fn step_cycler_actors(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.05);
        for state in self.cycler_states.values_mut() {
            state.anim.advance(dt);
            let _ = state.anim.take_events();
        }
    }

    /// Preload every distinct NPC and held-weapon studio model in parallel
    /// (MDL/VVD/VTX parsing + material texture decode are CPU/IO heavy and
    /// independent per model). Results are inserted in first-seen order so
    /// palette indices and logs stay deterministic.
    pub fn preload_models_from_db(
        &mut self,
        db: &AssetDb,
        model_paths: &[String],
        weapon_kinds: &[HeldWeaponKind],
    ) {
        enum Job {
            Npc(String),
            Weapon(String),
        }
        let mut jobs: Vec<Job> = Vec::new();
        let mut seen_npc = HashSet::new();
        for path in model_paths {
            let key = npc_model_cache_key(path);
            if self.model_indices.contains_key(&key) || !seen_npc.insert(key.clone()) {
                continue;
            }
            jobs.push(Job::Npc(key));
        }
        let mut seen_weapon = HashSet::new();
        for kind in weapon_kinds {
            let key = npc_model_cache_key(kind.model_path());
            if self.weapon_model_indices.contains_key(&key) || !seen_weapon.insert(key.clone()) {
                continue;
            }
            jobs.push(Job::Weapon(key));
        }
        if jobs.is_empty() {
            return;
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
            .min(jobs.len());
        let load_one = |job: &Job| match job {
            Job::Npc(key) => LoadedModel::Npc(load_prepared_npc_model(db, key)),
            Job::Weapon(key) => LoadedModel::Weapon(load_prepared_weapon_model(db, key)),
        };
        let mut loaded: Vec<(usize, LoadedModel)> = if workers <= 1 {
            jobs.iter()
                .enumerate()
                .map(|(index, job)| (index, load_one(job)))
                .collect()
        } else {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let jobs_ref = &jobs;
            let next_ref = &next;
            let mut all = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let index =
                                    next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let Some(job) = jobs_ref.get(index) else {
                                    break;
                                };
                                local.push((index, load_one(job)));
                            }
                            local
                        })
                    })
                    .collect();
                let mut all = Vec::with_capacity(jobs_ref.len());
                for handle in handles {
                    if let Ok(mut local) = handle.join() {
                        all.append(&mut local);
                    }
                }
                all
            });
            all.sort_by_key(|(index, _)| *index);
            all
        };
        loaded.sort_by_key(|(index, _)| *index);
        for (index, loaded) in loaded {
            match (&jobs[index], loaded) {
                (Job::Npc(key), LoadedModel::Npc(result)) => match result {
                    Ok(Some(prepared)) => self.insert_prepared_npc_model(key.clone(), prepared),
                    Ok(None) => {
                        eprintln!(
                            "[npc-skinned] model {key} produced no skinned meshes; keeping static/placeholder fallback"
                        );
                        self.model_indices.insert(key.clone(), None);
                    }
                    Err(error) => {
                        eprintln!(
                            "[npc-skinned] model {key} unavailable ({error}); keeping static/placeholder fallback"
                        );
                        self.model_indices.insert(key.clone(), None);
                    }
                },
                (Job::Weapon(key), LoadedModel::Weapon(result)) => match result {
                    Ok(Some(prepared)) => self.insert_prepared_weapon_model(key.clone(), prepared),
                    Ok(None) => {
                        eprintln!(
                            "[npc-skinned] held weapon model {key} produced no skinned meshes; skipping attachment"
                        );
                        self.weapon_model_indices.insert(key.clone(), None);
                    }
                    Err(error) => {
                        eprintln!(
                            "[npc-skinned] held weapon model {key} unavailable ({error}); skipping attachment"
                        );
                        self.weapon_model_indices.insert(key.clone(), None);
                    }
                },
                _ => {}
            }
        }
    }

    fn insert_prepared_npc_model(&mut self, key: String, prepared: PreparedNpcModel) {
        let index = self.models.len();
        self.models.push(prepared.gpu);
        self.studio_models.push(Some(prepared.model));
        self.model_bind_skinning.push(None);
        self.ragdoll_mappings.push(prepared.ragdoll_mapping);
        self.model_indices.insert(key, Some(index));
        eprintln!("{}", prepared.log_line);
    }

    fn insert_prepared_weapon_model(&mut self, key: String, prepared: PreparedWeaponModel) {
        let index = self.models.len();
        self.models.push(prepared.gpu);
        self.studio_models.push(None);
        self.model_bind_skinning.push(Some(prepared.bind));
        self.ragdoll_mappings.push(None);
        self.weapon_model_indices.insert(key, Some(index));
        eprintln!("{}", prepared.log_line);
    }

    /// Load/cache an NPC model path from the content database. Returns
    /// `true` when the path has a cached GPU skinned model after the call.
    /// Failures are cached so repeated NPCs of a missing model only log once.
    pub fn ensure_model_from_db(&mut self, db: &AssetDb, model_path: &str) -> bool {
        let key = npc_model_cache_key(model_path);
        if let Some(cached) = self.model_indices.get(&key) {
            return cached.is_some();
        }
        match load_prepared_npc_model(db, &key) {
            Ok(Some(prepared)) => {
                self.insert_prepared_npc_model(key, prepared);
                true
            }
            Ok(None) => {
                eprintln!(
                    "[npc-skinned] model {key} produced no skinned meshes; keeping static/placeholder fallback"
                );
                self.model_indices.insert(key, None);
                false
            }
            Err(error) => {
                eprintln!(
                    "[npc-skinned] model {key} unavailable ({error}); keeping static/placeholder fallback"
                );
                self.model_indices.insert(key, None);
                false
            }
        }
    }

    /// Load/cache a shipped weapon world model used by NPC hand attachments.
    /// Failures are cached so repeated carriers only log once and fall back to
    /// drawing the NPC without a held weapon.
    #[allow(dead_code)]
    pub(crate) fn ensure_weapon_model_from_db(
        &mut self,
        db: &AssetDb,
        kind: HeldWeaponKind,
    ) -> bool {
        let key = npc_model_cache_key(kind.model_path());
        if let Some(cached) = self.weapon_model_indices.get(&key) {
            return cached.is_some();
        }
        match load_prepared_weapon_model(db, &key) {
            Ok(Some(prepared)) => {
                self.insert_prepared_weapon_model(key, prepared);
                true
            }
            Ok(None) => {
                eprintln!(
                    "[npc-skinned] held weapon model {key} produced no skinned meshes; skipping attachment"
                );
                self.weapon_model_indices.insert(key, None);
                false
            }
            Err(error) => {
                eprintln!(
                    "[npc-skinned] held weapon model {key} unavailable ({error}); skipping attachment"
                );
                self.weapon_model_indices.insert(key, None);
                false
            }
        }
    }

    /// Held weapon kind assigned to `id`, if any (debug/tests).
    #[cfg(test)]
    pub(crate) fn held_weapon_for(&self, id: EntityId) -> Option<HeldWeaponKind> {
        self.states.get(&id).and_then(|state| state.weapon_spec)
    }

    /// Number of distinct loaded held-weapon skinned models (cache probe).
    pub(crate) fn loaded_weapon_model_count(&self) -> usize {
        self.weapon_model_indices
            .values()
            .filter(|slot| slot.is_some())
            .count()
    }

    /// Current selected studio sequence label for an NPC's skinned state.
    #[cfg(test)]
    pub(crate) fn pose_sequence_label(&self, id: EntityId) -> Option<String> {
        let state = self.states.get(&id)?;
        let studio = self.studio_models.get(state.model_index)?.as_ref()?;
        let seq = state.anim.sequence()?;
        studio.sequences().get(seq).map(|s| s.label.clone())
    }

    /// Create per-NPC animation states for any newly spawned NPCs whose
    /// model path is already cached (existing states keep their playback).
    pub fn sync_npcs(
        &mut self,
        npcs: &[Npc],
        skins: &HashMap<EntityId, u32>,
        bodygroups: &HashMap<EntityId, Vec<u8>>,
        scales: &HashMap<EntityId, f32>,
        equipment: &HashMap<EntityId, String>,
    ) {
        for npc in npcs {
            if self.hidden.contains(&npc.id) || self.states.contains_key(&npc.id) {
                continue;
            }
            let key = npc_model_cache_key(&npc.model);
            let Some(Some(model_index)) = self.model_indices.get(&key).copied() else {
                continue;
            };
            let Some(studio) = self
                .studio_models
                .get(model_index)
                .and_then(Option::as_ref)
                .cloned()
            else {
                continue;
            };
            let skin = skins.get(&npc.id).copied().unwrap_or(0);
            let bodygroups = bodygroups.get(&npc.id).cloned().unwrap_or_default();
            let scale = scales
                .get(&npc.id)
                .copied()
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0);
            let weapon_spec =
                npc_held_weapon(npc.class, equipment.get(&npc.id).map(String::as_str));
            let weapon_model = weapon_spec.and_then(|kind| {
                self.weapon_model_indices
                    .get(&npc_model_cache_key(kind.model_path()))
                    .copied()
                    .flatten()
            });
            let has_deploy_sequence = config_for(npc.class).deploys
                && select_sequence(studio.as_ref(), npc.class, NpcActivity::Deploy, npc.state)
                    .is_some();
            let mut state = NpcSkinState {
                model_index,
                skin,
                bodygroups,
                scale,
                anim: AnimInstance::new(Arc::clone(&studio)),
                last_selection: None,
                one_shot: None,
                pain_pending: false,
                dead_sequence_applied: false,
                has_deploy_sequence,
                weapon_spec,
                weapon_model,
            };
            if !npc.alive {
                apply_dead_pose(&mut state, studio.as_ref(), npc.class);
                state.dead_sequence_applied = true;
            } else if let Some(scripted) = npc.scripted.as_ref() {
                let request = scripted.pose_request().to_string();
                let looping = scripted.pose_loops();
                apply_scripted_sequence(&mut state, studio.as_ref(), npc.class, &request, looping);
                state.last_selection = Some(PoseSelection::Scripted {
                    owner: scripted.sequence_entity,
                    request,
                    looping,
                });
            } else {
                let activity = effective_activity_policy(
                    npc.class,
                    true,
                    npc.deployed,
                    npc.activity,
                    npc.state,
                    has_deploy_sequence,
                );
                apply_activity_sequence(
                    &mut state,
                    studio.as_ref(),
                    npc.class,
                    activity,
                    npc.state,
                );
                state.last_selection = Some(PoseSelection::Activity(activity, npc.state));
            }
            self.states.insert(npc.id, state);
        }
    }

    /// Trigger a pain/flinch one-shot for a damaged NPC (no-op when the NPC
    /// has no skinned state or already died).
    pub fn notify_damaged(&mut self, id: EntityId) {
        if let Some(state) = self.states.get_mut(&id)
            && !state.dead_sequence_applied
        {
            state.pain_pending = true;
        }
    }

    /// Advance all per-NPC animation instances by `dt` seconds. Called from
    /// the fixed-step gameplay update after the AI tick and event sync.
    pub fn step(&mut self, dt: f32, npcs: &[Npc]) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.05);
        let Self {
            states,
            studio_models,
            ..
        } = self;
        for npc in npcs {
            let Some(state) = states.get_mut(&npc.id) else {
                continue;
            };
            let Some(Some(studio)) = studio_models.get(state.model_index) else {
                continue;
            };
            if !npc.alive {
                if !state.dead_sequence_applied {
                    apply_dead_pose(state, studio.as_ref(), npc.class);
                    state.dead_sequence_applied = true;
                }
                if !state.anim.is_finished() {
                    state.anim.advance(dt);
                }
                let _ = state.anim.take_events();
            } else {
                advance_alive_state(state, studio.as_ref(), npc, dt);
            }
        }
    }

    /// Immediately apply/clear scripted pose selections for already-created
    /// NPC states (used after story events arrive before the next tick/frame).
    pub(crate) fn refresh_scripted_poses(&mut self, npcs: &[Npc]) {
        let Self {
            states,
            studio_models,
            ..
        } = self;
        for npc in npcs {
            if !npc.alive {
                continue;
            }
            let Some(state) = states.get_mut(&npc.id) else {
                continue;
            };
            let Some(Some(studio)) = studio_models.get(state.model_index) else {
                continue;
            };
            if let Some(scripted) = npc.scripted.as_ref() {
                let request = scripted.pose_request().to_string();
                let looping = scripted.pose_loops();
                let selection = PoseSelection::Scripted {
                    owner: scripted.sequence_entity,
                    request: request.clone(),
                    looping,
                };
                if state.last_selection.as_ref() != Some(&selection) {
                    apply_scripted_sequence(state, studio.as_ref(), npc.class, &request, looping);
                    state.last_selection = Some(selection);
                }
            } else if matches!(state.last_selection, Some(PoseSelection::Scripted { .. })) {
                let activity = effective_activity_policy(
                    npc.class,
                    true,
                    npc.deployed,
                    npc.activity,
                    npc.state,
                    state.has_deploy_sequence,
                );
                apply_activity_sequence(state, studio.as_ref(), npc.class, activity, npc.state);
                state.last_selection = Some(PoseSelection::Activity(activity, npc.state));
            }
        }
    }

    /// True when this NPC will be drawn through the skinned world pass (and
    /// its static dynamic-model instance may therefore be skipped). Dead
    /// ragdolled NPCs are drawn by [`Self::build_ragdoll_draws`] when a
    /// skinned ragdoll draw was prepared; otherwise proxies handle them.
    pub fn will_draw(&self, npc: &Npc, ragdolled: &HashSet<EntityId>) -> bool {
        if self.hidden.contains(&npc.id) || !self.states.contains_key(&npc.id) {
            return false;
        }
        if !npc.alive && ragdolled.contains(&npc.id) {
            return self.ragdoll_draws.iter().any(|draw| draw.id == npc.id);
        }
        true
    }

    /// Number of dead ragdolled NPCs currently prepared for skinned drawing.
    #[allow(dead_code)]
    pub fn ragdoll_skinned_count(&self) -> usize {
        self.ragdoll_draws.len()
    }

    /// Prepare per-frame skinned matrices for active physics ragdolls.
    ///
    /// `poses` is the physics runtime's rest/current part snapshot. Bones are
    /// bound to the ragdoll's rest parts once per entity using the cached
    /// model mapping (entity model/skin/bodygroups come from the NPC's skin
    /// state); rigs and draws for removed/evicted ragdolls are dropped.
    /// Returns the entity ids that have a skinned ragdoll draw this frame so
    /// callers can skip proxy-box parts for them while retaining the proxy
    /// fallback for unmapped models.
    pub fn prepare_ragdoll_draws(
        &mut self,
        npcs: &[Npc],
        poses: &[RagdollRenderPose],
    ) -> HashSet<EntityId> {
        let pose_index: HashMap<EntityId, &RagdollRenderPose> =
            poses.iter().map(|pose| (pose.id, pose)).collect();
        let active_pose_ids: HashSet<EntityId> = pose_index.keys().copied().collect();
        self.ragdoll_rigs
            .retain(|id, _| active_pose_ids.contains(id));
        self.ragdoll_draws.clear();
        let Self {
            states,
            models,
            model_bind_skinning,
            ragdoll_mappings,
            ragdoll_rigs,
            ragdoll_draws,
            hidden,
            ..
        } = self;
        let mut active = HashSet::new();
        for npc in npcs {
            if npc.alive || hidden.contains(&npc.id) {
                continue;
            }
            let Some(pose) = pose_index.get(&npc.id).copied() else {
                continue;
            };
            let Some(state) = states.get(&npc.id) else {
                continue;
            };
            let Some(gpu) = models.get(state.model_index) else {
                continue;
            };
            if gpu.meshes.is_empty() {
                continue;
            }
            let Some(Some(mapping)) = ragdoll_mappings.get(state.model_index) else {
                continue;
            };
            if let std::collections::hash_map::Entry::Vacant(entry) = ragdoll_rigs.entry(npc.id) {
                let model_rest = npc_model_matrix(pose.origin, pose.yaw);
                let Some(rig) = RagdollSkinRig::bind(
                    &mapping.bone_parts,
                    &mapping.reference_world,
                    &mapping.pose_to_bone,
                    model_rest,
                    &pose.pose,
                ) else {
                    continue;
                };
                entry.insert(rig);
            }
            let Some(rig) = ragdoll_rigs.get(&npc.id) else {
                continue;
            };
            let mut matrices = Vec::new();
            rig.skinning_matrices(&pose.pose, &mut matrices);
            if matrices.is_empty()
                || !matrices
                    .iter()
                    .all(|m| m.to_cols_array().iter().all(|v| v.is_finite()))
            {
                continue;
            }
            let weapon = if state.weapon_spec.is_some()
                && let Some(weapon_model) = state.weapon_model
                && let Some(weapon_gpu) = models.get(weapon_model)
                && !weapon_gpu.meshes.is_empty()
                && model_bind_skinning
                    .get(weapon_model)
                    .and_then(Option::as_deref)
                    .is_some_and(|bind| !bind.is_empty())
                && let Some((bone, attachment_local)) = mapping.weapon_attachment
                && let Some(skin_matrix) = matrices.get(bone).copied()
                && let Some(pose_to_bone) = mapping.pose_to_bone.get(bone).copied()
                && let Some(model_matrix) =
                    ragdoll_weapon_attachment_matrix(skin_matrix, pose_to_bone, attachment_local)
            {
                Some(RagdollWeaponDraw {
                    model_index: weapon_model,
                    model_matrix,
                })
            } else {
                None
            };
            ragdoll_draws.push(RagdollDrawState {
                id: npc.id,
                model_index: state.model_index,
                skin: state.skin,
                bodygroups: state.bodygroups.clone(),
                matrices,
                weapon,
            });
            active.insert(npc.id);
        }
        active
    }

    /// Build world-pass skinned draws for active dead ragdolled NPCs, in
    /// deterministic NPC order. Bone matrices are already in world space
    /// (`current_part * attachment`), so the draw model matrix is identity;
    /// lighting/fog follow the live world NPC path with the darkened dead
    /// tint.
    pub fn build_ragdoll_draws(&self) -> Vec<SkinnedDraw<'_>> {
        let tint = [
            NPC_WORLD_TINT[0] * NPC_DEAD_TINT_SCALE,
            NPC_WORLD_TINT[1] * NPC_DEAD_TINT_SCALE,
            NPC_WORLD_TINT[2] * NPC_DEAD_TINT_SCALE,
        ];
        let mut draws = Vec::with_capacity(self.ragdoll_draws.len() * 2);
        for state in &self.ragdoll_draws {
            let Some(gpu) = self.models.get(state.model_index) else {
                continue;
            };
            if gpu.meshes.is_empty() || state.matrices.is_empty() {
                continue;
            }
            draws.push(SkinnedDraw {
                model: state.model_index,
                skin: state.skin,
                bodygroups: state.bodygroups.as_slice(),
                bone_matrices: state.matrices.as_slice(),
                model_matrix: Mat4::IDENTITY,
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint,
                sun_scale: NPC_WORLD_SUN_SCALE,
                fog: true,
            });
            if let Some(weapon) = state.weapon.as_ref()
                && let Some(weapon_gpu) = self.models.get(weapon.model_index)
                && !weapon_gpu.meshes.is_empty()
                && let Some(bind_matrices) = self
                    .model_bind_skinning
                    .get(weapon.model_index)
                    .and_then(Option::as_deref)
                && !bind_matrices.is_empty()
            {
                draws.push(SkinnedDraw {
                    model: weapon.model_index,
                    skin: 0,
                    bodygroups: &[],
                    bone_matrices: bind_matrices,
                    model_matrix: weapon.model_matrix,
                    clip_from_model: None,
                    pass: SkinnedPass::World,
                    tint,
                    sun_scale: NPC_WORLD_SUN_SCALE,
                    fog: true,
                });
            }
        }
        draws
    }

    /// Build world-pass skinned draws for all NPCs with cached models, in
    /// deterministic NPC order. Bone matrices and bodygroup slices borrow
    /// from this runtime's stable state storage.
    #[allow(dead_code)] // preserved standalone helper (tests/introspection)
    pub fn build_draws<'a>(
        &'a self,
        npcs: &[Npc],
        ragdolled: &HashSet<EntityId>,
    ) -> Vec<SkinnedDraw<'a>> {
        self.build_draws_with_actors(npcs, ragdolled, &[])
    }

    /// Build world-pass skinned draws for NPCs plus map `cycler_actor`
    /// entities (G-Man etc.), in deterministic order.
    pub fn build_draws_with_actors<'a>(
        &'a self,
        npcs: &[Npc],
        ragdolled: &HashSet<EntityId>,
        actors: &[MapActorPose],
    ) -> Vec<SkinnedDraw<'a>> {
        let mut draws = Vec::with_capacity(npcs.len() * 2 + actors.len());
        for actor in actors {
            let Some(state) = self.cycler_states.get(&actor.id) else {
                continue;
            };
            let Some(gpu) = self.models.get(state.model_index) else {
                continue;
            };
            if gpu.meshes.is_empty() {
                continue;
            }
            draws.push(SkinnedDraw {
                model: state.model_index,
                skin: state.skin,
                bodygroups: state.bodygroups.as_slice(),
                bone_matrices: state.anim.skinning_matrices(),
                model_matrix: npc_model_matrix(actor.position, actor.yaw),
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint: NPC_WORLD_TINT,
                sun_scale: NPC_WORLD_SUN_SCALE,
                fog: true,
            });
        }
        for npc in npcs {
            if self.hidden.contains(&npc.id) {
                continue;
            }
            let Some(state) = self.states.get(&npc.id) else {
                continue;
            };
            if !npc.alive && ragdolled.contains(&npc.id) {
                continue;
            }
            let Some(gpu) = self.models.get(state.model_index) else {
                continue;
            };
            if gpu.meshes.is_empty() {
                continue;
            }
            let tint = if npc.alive {
                NPC_WORLD_TINT
            } else {
                [
                    NPC_WORLD_TINT[0] * NPC_DEAD_TINT_SCALE,
                    NPC_WORLD_TINT[1] * NPC_DEAD_TINT_SCALE,
                    NPC_WORLD_TINT[2] * NPC_DEAD_TINT_SCALE,
                ]
            };
            let npc_matrix = npc_model_matrix_scaled(npc.position, npc.yaw, state.scale);
            draws.push(SkinnedDraw {
                model: state.model_index,
                skin: state.skin,
                bodygroups: state.bodygroups.as_slice(),
                bone_matrices: state.anim.skinning_matrices(),
                model_matrix: npc_matrix,
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint,
                sun_scale: NPC_WORLD_SUN_SCALE,
                fog: true,
            });
            // Held weapon world model attached to the current animated hand
            // attachment. Uses the NPC model matrix (including scale) so the
            // weapon follows scripted/live/death poses and remains consistent
            // with dropped pickup spawns after ragdoll death.
            if state.weapon_spec.is_some()
                && let Some(weapon_model) = state.weapon_model
                && let Some(weapon_gpu) = self.models.get(weapon_model)
                && !weapon_gpu.meshes.is_empty()
                && let Some(bind_matrices) = self
                    .model_bind_skinning
                    .get(weapon_model)
                    .and_then(Option::as_deref)
                && let Some(attachment) = weapon_attachment_matrix(&state.anim)
            {
                let model_matrix = weapon_model_matrix(npc_matrix, attachment);
                if finite_matrix(model_matrix).is_some() {
                    draws.push(SkinnedDraw {
                        model: weapon_model,
                        skin: 0,
                        bodygroups: &[],
                        bone_matrices: bind_matrices,
                        model_matrix,
                        clip_from_model: None,
                        pass: SkinnedPass::World,
                        tint,
                        sun_scale: NPC_WORLD_SUN_SCALE,
                        fog: true,
                    });
                }
            }
        }
        draws
    }

    #[cfg(test)]
    pub(crate) fn insert_synthetic_model(
        &mut self,
        model_path: &str,
        mut gpu: SkinnedModelData,
    ) -> usize {
        let key = npc_model_cache_key(model_path);
        if let Some(Some(index)) = self.model_indices.get(&key).copied() {
            return index;
        }
        gpu.name = format!("npc:{key}:{}", gpu.name);
        let index = self.models.len();
        self.models.push(gpu);
        self.studio_models.push(None);
        self.model_bind_skinning.push(None);
        self.ragdoll_mappings.push(None);
        self.model_indices.insert(key, Some(index));
        index
    }

    #[cfg(test)]
    pub(crate) fn insert_synthetic_weapon_model(
        &mut self,
        model_path: &str,
        mut gpu: SkinnedModelData,
        bind_matrices: Vec<Mat4>,
    ) -> usize {
        let key = npc_model_cache_key(model_path);
        if let Some(Some(index)) = self.weapon_model_indices.get(&key).copied() {
            return index;
        }
        gpu.name = format!("weapon:{key}:{}", gpu.name);
        let index = self.models.len();
        self.models.push(gpu);
        self.studio_models.push(None);
        self.model_bind_skinning.push(Some(bind_matrices));
        self.ragdoll_mappings.push(None);
        self.weapon_model_indices.insert(key, Some(index));
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCatalog {
        sequences: Vec<(&'static str, &'static str)>,
    }

    impl SequenceCatalog for TestCatalog {
        fn len(&self) -> usize {
            self.sequences.len()
        }

        fn activity_name(&self, idx: usize) -> &str {
            self.sequences.get(idx).map(|seq| seq.0).unwrap_or("")
        }

        fn label(&self, idx: usize) -> &str {
            self.sequences.get(idx).map(|seq| seq.1).unwrap_or("")
        }

        fn sequence_by_name(&self, name: &str) -> Option<usize> {
            self.sequences
                .iter()
                .position(|(_, label)| label.eq_ignore_ascii_case(name))
        }

        fn sequence_by_any_activity(&self, activities: &[&str]) -> Option<usize> {
            for wanted in activities {
                let key = normalize_activity_key(wanted);
                if let Some(idx) = self
                    .sequences
                    .iter()
                    .position(|(activity, _)| normalize_activity_key(activity) == key)
                {
                    return Some(idx);
                }
            }
            None
        }
    }

    fn test_catalog() -> TestCatalog {
        TestCatalog {
            sequences: vec![
                ("ACT_IDLE_SMG1", "idle_smg1"),
                ("ACT_RUN_RIFLE", "run_rifle"),
                ("ACT_WALK", "walk_all"),
                ("ACT_RANGE_ATTACK_SMG1", "range_attack"),
                ("ACT_DIE_HEADSHOT", "die"),
                ("ACT_OPEN", "open"),
                ("ACT_CLOSE", "close"),
                ("ACT_PAIN_LIGHT", "pain_light"),
            ],
        }
    }

    #[test]
    fn cache_keys_normalize_and_distinct_paths_coexist() {
        assert_eq!(
            npc_model_cache_key(" Models\\Zombie\\Classic.MDL "),
            "models/zombie/classic.mdl"
        );
        assert_eq!(
            npc_model_cache_key("models/zombie/classic.mdl"),
            "models/zombie/classic.mdl"
        );
        assert_eq!(parse_bodygroup_selection("1, 2;0"), vec![1, 2, 0]);
        assert!(parse_bodygroup_selection("1 300").is_empty());
        assert!(parse_bodygroup_selection("nope").is_empty());

        let mut runtime = NpcSkinnedRuntime::new();
        let first = runtime.insert_synthetic_model(
            "models/zombie/classic.mdl",
            SkinnedModelData {
                name: "zombie".to_string(),
                num_skins: 1,
                ..Default::default()
            },
        );
        let duplicate = runtime.insert_synthetic_model(
            "MODELS\\ZOMBIE\\CLASSIC.MDL",
            SkinnedModelData {
                name: "zombie".to_string(),
                num_skins: 1,
                ..Default::default()
            },
        );
        let second = runtime.insert_synthetic_model(
            "models/combine_soldier.mdl",
            SkinnedModelData {
                name: "combine".to_string(),
                num_skins: 1,
                ..Default::default()
            },
        );
        assert_eq!(first, 0);
        assert_eq!(duplicate, 0, "case/separator variant reuses cache slot");
        assert_eq!(second, 1);
        assert_eq!(runtime.loaded_model_count(), 2);
        assert_eq!(
            runtime.models()[0].name,
            "npc:models/zombie/classic.mdl:zombie"
        );
        assert_eq!(
            runtime.models()[1].name,
            "npc:models/combine_soldier.mdl:combine"
        );
        assert_ne!(runtime.models()[0].name, runtime.models()[1].name);
    }

    #[test]
    fn activity_selection_prefers_class_variants_and_falls_back() {
        let catalog = test_catalog();
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::Combine,
                NpcActivity::Idle,
                NpcState::Idle
            ),
            Some(0)
        );
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::Combine,
                NpcActivity::Run,
                NpcState::Chase
            ),
            Some(1)
        );
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::Combine,
                NpcActivity::Walk,
                NpcState::Idle
            ),
            Some(2)
        );
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::Combine,
                NpcActivity::Attack,
                NpcState::Attack
            ),
            Some(3)
        );
        // Combine-specific death candidates are absent; keyword scan finds
        // the generic `die` sequence.
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::Combine,
                NpcActivity::Dead,
                NpcState::Dead
            ),
            Some(4)
        );
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::TurretFloor,
                NpcActivity::Deploy,
                NpcState::Idle
            ),
            Some(5)
        );
        assert_eq!(
            select_sequence_from_catalog(
                &catalog,
                NpcClass::TurretFloor,
                NpcActivity::Hide,
                NpcState::Idle
            ),
            Some(6)
        );
        assert_eq!(select_pain_from_catalog(&catalog), Some(7));

        // Follow state is a candidate hint; label fallback covers models
        // whose sequences only carry descriptive labels.
        let label_only = TestCatalog {
            sequences: vec![("", "idle_unarmed")],
        };
        assert_eq!(
            select_sequence_from_catalog(
                &label_only,
                NpcClass::Citizen,
                NpcActivity::Idle,
                NpcState::Follow
            ),
            Some(0)
        );
        let empty = TestCatalog { sequences: vec![] };
        assert_eq!(
            select_sequence_from_catalog(
                &empty,
                NpcClass::Zombie,
                NpcActivity::Idle,
                NpcState::Idle
            ),
            None
        );
    }

    #[test]
    fn turret_deploy_policy_and_model_matrices_are_finite() {
        let policy = effective_activity_policy;
        assert_eq!(
            policy(
                NpcClass::TurretFloor,
                true,
                false,
                NpcActivity::Idle,
                NpcState::Idle,
                true
            ),
            NpcActivity::Hide
        );
        assert_eq!(
            policy(
                NpcClass::TurretFloor,
                true,
                true,
                NpcActivity::Idle,
                NpcState::Idle,
                true
            ),
            NpcActivity::Deploy
        );
        assert_eq!(
            policy(
                NpcClass::TurretFloor,
                true,
                true,
                NpcActivity::Idle,
                NpcState::Idle,
                false
            ),
            NpcActivity::Idle
        );
        assert_eq!(
            policy(
                NpcClass::TurretFloor,
                true,
                true,
                NpcActivity::Attack,
                NpcState::Attack,
                true
            ),
            NpcActivity::Attack
        );
        assert_eq!(
            policy(
                NpcClass::Zombie,
                false,
                true,
                NpcActivity::Idle,
                NpcState::Dead,
                false
            ),
            NpcActivity::Dead
        );
        assert_eq!(
            policy(
                NpcClass::Citizen,
                true,
                true,
                NpcActivity::Walk,
                NpcState::Follow,
                false
            ),
            NpcActivity::Walk
        );

        let m = npc_model_matrix(Vec3::new(10.0, 20.0, 30.0), 90.0);
        let origin = m.transform_point3(Vec3::ZERO);
        assert!((origin - Vec3::new(10.0, 20.0, 30.0)).length() < 1e-5);
        // Yaw 90 maps model +X (forward) to +Y.
        let forward = m.transform_vector3(Vec3::X);
        assert!((forward - Vec3::Y).length() < 1e-5, "{forward:?}");
        assert!(m.to_cols_array().iter().all(|v| v.is_finite()));
        let bad = npc_model_matrix(Vec3::new(f32::NAN, f32::INFINITY, 0.0), f32::NAN);
        assert!(bad.to_cols_array().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn ragdoll_bone_mapping_and_skinning_matrices_are_finite_with_fallback() {
        use engine_physics::ragdoll_skin::{RagdollPartPose, RagdollPose};

        // Representative ValveBiped skeleton (facing +X, left = +Y, Z up)
        // plus two unknown attachment bones that must use nearest-part
        // fallback (one near the head, one near the left hand).
        let names = [
            "ValveBiped.Bip01_Pelvis",
            "ValveBiped.Bip01_Spine2",
            "ValveBiped.Bip01_Head1",
            "ValveBiped.Bip01_L_UpperArm",
            "ValveBiped.Bip01_L_Forearm",
            "ValveBiped.Bip01_L_Hand",
            "ValveBiped.Bip01_R_UpperArm",
            "ValveBiped.Bip01_R_Forearm",
            "ValveBiped.Bip01_L_Thigh",
            "ValveBiped.Bip01_L_Calf",
            "ValveBiped.Bip01_R_Thigh",
            "ValveBiped.Bip01_R_Calf",
            "ValveBiped.forward",
            "ValveBiped.Anim_Attachment_LH",
        ];
        let positions = [
            Vec3::new(0.0, 0.0, 38.0),
            Vec3::new(0.0, 0.0, 49.0),
            Vec3::new(0.0, 0.0, 65.0),
            Vec3::new(0.0, 8.0, 58.0),
            Vec3::new(0.0, 15.0, 49.0),
            Vec3::new(0.0, 23.0, 40.0),
            Vec3::new(0.0, -8.0, 58.0),
            Vec3::new(0.0, -15.0, 49.0),
            Vec3::new(0.0, 4.0, 38.0),
            Vec3::new(0.0, 4.0, 20.0),
            Vec3::new(0.0, -4.0, 38.0),
            Vec3::new(0.0, -4.0, 20.0),
            Vec3::new(1.0, 0.0, 66.0),
            Vec3::new(0.0, 23.0, 38.0),
        ];
        let reference_world: Vec<Mat4> = positions
            .iter()
            .map(|position| Mat4::from_translation(*position))
            .collect();
        let bone_parts = map_bone_names_to_parts(&names, &reference_world);
        assert_eq!(bone_parts.len(), names.len());
        assert!(
            bone_parts
                .iter()
                .all(|&part| usize::from(part) < RAGDOLL_PART_COUNT)
        );
        let expected = [
            RagdollPartKind::Pelvis,
            RagdollPartKind::Chest,
            RagdollPartKind::Head,
            RagdollPartKind::UpperArmL,
            RagdollPartKind::LowerArmL,
            RagdollPartKind::LowerArmL,
            RagdollPartKind::UpperArmR,
            RagdollPartKind::LowerArmR,
            RagdollPartKind::UpperLegL,
            RagdollPartKind::LowerLegL,
            RagdollPartKind::UpperLegR,
            RagdollPartKind::LowerLegR,
            RagdollPartKind::Head,      // nearest-part fallback
            RagdollPartKind::LowerArmL, // nearest-part fallback
        ];
        for (index, kind) in expected.iter().enumerate() {
            assert_eq!(
                bone_parts[index],
                kind.index() as u8,
                "bone {} mapped to wrong part",
                names[index]
            );
        }

        // Build a synthetic ragdoll part pose with matching rest transforms.
        let mut rest_parts = RagdollPose::default();
        let mut rest_part_kind = |kind: RagdollPartKind, center: Vec3| {
            rest_parts.parts[kind.index()] = Some(RagdollPartPose {
                rest_world: Mat4::from_translation(center),
                current_world: Mat4::from_translation(center),
            });
        };
        rest_part_kind(RagdollPartKind::Pelvis, Vec3::new(0.0, 0.0, 38.0));
        rest_part_kind(RagdollPartKind::Chest, Vec3::new(0.0, 0.0, 49.0));
        rest_part_kind(RagdollPartKind::Head, Vec3::new(0.0, 0.0, 65.0));
        rest_part_kind(RagdollPartKind::UpperArmL, Vec3::new(0.0, 8.0, 58.0));
        rest_part_kind(RagdollPartKind::LowerArmL, Vec3::new(0.0, 15.0, 49.0));
        rest_part_kind(RagdollPartKind::UpperArmR, Vec3::new(0.0, -8.0, 58.0));
        rest_part_kind(RagdollPartKind::LowerArmR, Vec3::new(0.0, -15.0, 49.0));
        rest_part_kind(RagdollPartKind::UpperLegL, Vec3::new(0.0, 4.0, 38.0));
        rest_part_kind(RagdollPartKind::LowerLegL, Vec3::new(0.0, 4.0, 20.0));
        rest_part_kind(RagdollPartKind::UpperLegR, Vec3::new(0.0, -4.0, 38.0));
        rest_part_kind(RagdollPartKind::LowerLegR, Vec3::new(0.0, -4.0, 20.0));

        // Inverse bind matrices make the reference pose the identity skin.
        let pose_to_bone: Vec<Mat4> = reference_world
            .iter()
            .map(|matrix| matrix.inverse())
            .collect();
        let rig = RagdollSkinRig::bind(
            &bone_parts,
            &reference_world,
            &pose_to_bone,
            Mat4::IDENTITY,
            &rest_parts,
        )
        .expect("synthetic ragdoll bind");
        assert_eq!(rig.bone_count(), names.len());

        let mut matrices = Vec::new();
        rig.skinning_matrices(&rest_parts, &mut matrices);
        assert_eq!(matrices.len(), names.len());
        for matrix in &matrices {
            assert!(matrix.to_cols_array().iter().all(|v| v.is_finite()));
            assert!((matrix.transform_point3(Vec3::ZERO) - Vec3::ZERO).length() < 1e-3);
        }

        // Move the pelvis +8 X: pelvis-bound bones inherit the motion, and
        // everything stays finite with unit-scale rotations.
        let mut moved = rest_parts;
        if let Some(part) = moved.parts[RagdollPartKind::Pelvis.index()].as_mut() {
            part.current_world = Mat4::from_translation(Vec3::new(8.0, 0.0, 38.0));
        }
        rig.skinning_matrices(&moved, &mut matrices);
        let pelvis_point = matrices[0].transform_point3(Vec3::ZERO);
        assert!(
            (pelvis_point - Vec3::new(8.0, 0.0, 0.0)).length() < 1e-3,
            "{pelvis_point:?}"
        );
        for matrix in &matrices {
            assert!(matrix.to_cols_array().iter().all(|v| v.is_finite()));
            for axis in [matrix.x_axis, matrix.y_axis, matrix.z_axis] {
                assert!((axis.truncate().length() - 1.0).abs() < 1e-3);
            }
        }

        // Torso-only ragdoll (legs absent): leg bones fall back to pelvis and
        // still follow its motion; a non-finite part pose stays finite.
        let mut torso = rest_parts;
        torso.parts[RagdollPartKind::UpperLegL.index()] = None;
        torso.parts[RagdollPartKind::LowerLegL.index()] = None;
        torso.parts[RagdollPartKind::UpperLegR.index()] = None;
        torso.parts[RagdollPartKind::LowerLegR.index()] = None;
        torso.parts[RagdollPartKind::Pelvis.index()] = Some(RagdollPartPose {
            rest_world: Mat4::from_translation(Vec3::new(0.0, 0.0, 38.0)),
            current_world: Mat4::from_translation(Vec3::new(-6.0, 0.0, 38.0)),
        });
        let torso_rig = RagdollSkinRig::bind(
            &bone_parts,
            &reference_world,
            &pose_to_bone,
            Mat4::IDENTITY,
            &torso,
        )
        .expect("torso bind falls back to pelvis");
        torso_rig.skinning_matrices(&torso, &mut matrices);
        assert_eq!(matrices.len(), names.len());
        assert!(
            (matrices[8].transform_point3(Vec3::ZERO) - Vec3::new(-6.0, 0.0, 0.0)).length() < 1e-3
        );
        let mut bad = torso;
        bad.parts[RagdollPartKind::Pelvis.index()] = Some(RagdollPartPose {
            rest_world: Mat4::from_translation(Vec3::new(0.0, 0.0, 38.0)),
            current_world: Mat4::from_cols_array(&[f32::NAN; 16]),
        });
        torso_rig.skinning_matrices(&bad, &mut matrices);
        assert!(
            matrices
                .iter()
                .all(|matrix| matrix.to_cols_array().iter().all(|v| v.is_finite()))
        );
    }

    fn hl2_dir() -> Option<std::path::PathBuf> {
        std::env::var_os("HL2_DIR")
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
    }

    fn map_bytes(root: &std::path::Path, map: &str) -> Option<Vec<u8>> {
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        if !path.is_file() {
            return None;
        }
        std::fs::read(&path).ok()
    }

    fn matrix_sum(matrices: &[Mat4]) -> f32 {
        matrices
            .iter()
            .map(|m| m.to_cols_array().iter().map(|v| v.abs()).sum::<f32>())
            .sum()
    }

    fn pixel_diff(a: &[u8], b: &[u8]) -> usize {
        a.chunks_exact(4)
            .zip(b.chunks_exact(4))
            .filter(|(pa, pb)| {
                pa[0]
                    .abs_diff(pb[0])
                    .max(pa[1].abs_diff(pb[1]))
                    .max(pa[2].abs_diff(pb[2]))
                    > 8
            })
            .count()
    }

    #[test]
    fn hl2_npc_activity_selection_and_pose_matrices() {
        let Some(root) = hl2_dir() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = match AssetDb::open(&root) {
            Ok(db) => db,
            Err(error) => panic!("open HL2 content: {error}"),
        };
        let cases: [(&str, NpcClass); 9] = [
            ("models/zombie/classic.mdl", NpcClass::Zombie),
            ("models/combine_soldier.mdl", NpcClass::Combine),
            ("models/police.mdl", NpcClass::Metropolice),
            ("models/humans/group01/male_01.mdl", NpcClass::Citizen),
            (
                "models/combine_turrets/floor_turret.mdl",
                NpcClass::TurretFloor,
            ),
            ("models/combine_helicopter.mdl", NpcClass::Helicopter),
            ("models/gunship.mdl", NpcClass::Gunship),
            ("models/combine_dropship.mdl", NpcClass::Dropship),
            ("models/combine_strider.mdl", NpcClass::Strider),
        ];
        for (path, class) in cases {
            let model = Arc::new(
                load_studio_model(&db, path).unwrap_or_else(|e| panic!("load {path}: {e}")),
            );
            assert!(!model.sequences().is_empty(), "{path}: no sequences");
            // Class-specific / generic activity selection with a graceful
            // keyword+label fallback: at least idle and attack must resolve
            // to real sequences for every representative class.
            let idle_seq =
                select_sequence(model.as_ref(), class, NpcActivity::Idle, NpcState::Idle)
                    .unwrap_or_else(|| panic!("{path}: no idle sequence"));
            let attack_seq =
                select_sequence(model.as_ref(), class, NpcActivity::Attack, NpcState::Attack);
            match class {
                NpcClass::Helicopter | NpcClass::Dropship => {}
                _ => assert!(
                    attack_seq.is_some(),
                    "{path}: expected an attack sequence for {class:?}"
                ),
            }
            let mut activities_to_play = vec![(NpcActivity::Idle, NpcState::Idle, idle_seq)];
            if let Some(attack_seq) = attack_seq {
                activities_to_play.push((NpcActivity::Attack, NpcState::Attack, attack_seq));
            }
            for (activity, _state, seq) in activities_to_play {
                let mut anim = AnimInstance::new(Arc::clone(&model));
                let desc = &model.sequences()[seq];
                eprintln!(
                    "{path} {activity:?}: {} ({}), looping={}",
                    desc.label,
                    desc.activity_name,
                    desc.is_looping()
                );
                assert!(anim.play(seq, desc.is_looping()));
                anim.advance(0.1);
                let mats = anim.skinning_matrices();
                assert!(!mats.is_empty(), "{path}: empty skinning matrices");
                assert!(
                    mats.iter()
                        .all(|m| m.to_cols_array().iter().all(|v| v.is_finite())),
                    "{path}: non-finite skinning matrices for {activity:?}"
                );
            }
            for activity in [
                NpcActivity::Walk,
                NpcActivity::Run,
                NpcActivity::Deploy,
                NpcActivity::Hide,
                NpcActivity::Dead,
            ] {
                let state = match activity {
                    NpcActivity::Dead => NpcState::Dead,
                    NpcActivity::Attack => NpcState::Attack,
                    _ => NpcState::Idle,
                };
                if let Some(seq) = select_sequence(model.as_ref(), class, activity, state) {
                    let desc = &model.sequences()[seq];
                    eprintln!(
                        "{path} {activity:?}: {} ({})",
                        desc.label, desc.activity_name
                    );
                }
            }
            // Pain/flinch is optional content; when present it must select a
            // valid sequence that advances finite matrices.
            if let Some(pain_seq) = select_pain_sequence(model.as_ref()) {
                let mut anim = AnimInstance::new(Arc::clone(&model));
                assert!(anim.play(pain_seq, false));
                anim.advance(0.05);
                assert!(
                    anim.skinning_matrices()
                        .iter()
                        .all(|m| m.to_cols_array().iter().all(|v| v.is_finite()))
                );
            }
        }
        // Turret deploy/retract and allied follower activity paths.
        let turret = Arc::new(
            load_studio_model(&db, "models/combine_turrets/floor_turret.mdl").expect("load turret"),
        );
        assert!(
            select_sequence(
                turret.as_ref(),
                NpcClass::TurretFloor,
                NpcActivity::Deploy,
                NpcState::Idle
            )
            .is_some(),
            "floor turret should resolve a deploy/open sequence"
        );
        assert!(
            select_sequence(
                turret.as_ref(),
                NpcClass::TurretFloor,
                NpcActivity::Hide,
                NpcState::Idle
            )
            .is_some(),
            "floor turret should resolve a retract/close sequence"
        );
        let human = Arc::new(
            load_studio_model(&db, "models/humans/group01/male_01.mdl").expect("load citizen"),
        );
        assert!(
            select_sequence(
                human.as_ref(),
                NpcClass::Citizen,
                NpcActivity::Walk,
                NpcState::Follow
            )
            .is_some(),
            "citizen should resolve a follow/walk sequence"
        );
    }

    #[test]
    fn hl2_maps_skinned_npc_world_draws_advance_and_render() {
        let Some(root) = hl2_dir() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = match AssetDb::open(&root) {
            Ok(db) => db,
            Err(error) => panic!("open HL2 content: {error}"),
        };
        let renderer = match engine_render::Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(engine_render::RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(error) => panic!("headless renderer creation failed: {error}"),
        };
        let mut renderer = renderer;
        let width = 256u32;
        let height = 144u32;
        let empty_scene = engine_core::scene::RenderScene::default();
        let particles = engine_render::particles::ParticleFrame::default();
        for map in ["d1_trainstation_01", "d1_town_01", "background02"] {
            let Some(bytes) = map_bytes(&root, map) else {
                println!("HL2_DIR map missing: skipping {map}");
                continue;
            };
            let mut gameplay = crate::gameplay::Gameplay::new_with_options(
                &bytes,
                Some(&db),
                map,
                crate::gameplay::GameplayOptions { skip_intro: true },
            )
            .unwrap_or_else(|e| panic!("{map}: gameplay: {e}"));
            let npcs = gameplay.npc_world().npcs();
            assert!(
                !npcs.is_empty(),
                "{map}: expected at least one spawned supported NPC"
            );
            let (anchor_pos, anchor_class) = npcs
                .iter()
                .min_by(|a, b| {
                    // Prefer a compact humanoid-like NPC for stable framing
                    // when the map mixes classes; otherwise first spawn.
                    let score = |npc: &Npc| {
                        let hull = config_for(npc.class).hull;
                        (hull.maxs - hull.mins).length()
                    };
                    score(a)
                        .partial_cmp(&score(b))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|npc| (npc.position, npc.class))
                .expect("anchor npc");
            let config = config_for(anchor_class);
            let extent = (config.hull.maxs - config.hull.mins).length().max(24.0);
            let center = anchor_pos + Vec3::Z * (config.hull.maxs.z * 0.5).max(16.0);
            let direction = Vec3::new(-0.75, -0.55, 0.35).normalize();
            let eye = center + direction * (extent * 2.2 + 30.0);
            let camera = engine_core::scene::Camera {
                eye,
                forward: (center - eye).normalize(),
                up: Vec3::Z,
                fov_y_deg: 60.0,
                aspect: width as f32 / height as f32,
                znear: 1.0,
                zfar: 30000.0,
            };

            // Static legacy frame keeps all static NPC instances.
            let static_instances = gameplay.dynamic_frame_with_interact().instances.len();

            let baseline = renderer
                .render_rgba_with_scene(
                    &empty_scene,
                    &camera,
                    width,
                    height,
                    &particles,
                    &engine_render::skinned::SkinnedFrame::default(),
                    None,
                )
                .expect("baseline render");
            // Empty scene + no draws is a single flat clear color.
            let clear = &baseline[0..4];
            assert!(
                baseline.chunks_exact(4).all(|px| px == clear),
                "{map}: baseline should be a flat clear colour"
            );

            let (before_sum, draw_count, instance_count, first_render) = gameplay
                .with_render_frames(true, |model_frame, skinned_frame| {
                    assert!(
                        !skinned_frame.draws.is_empty(),
                        "{map}: expected skinned world draws"
                    );
                    let mut draws = 0usize;
                    for draw in skinned_frame.draws {
                        draws += 1;
                        assert_eq!(draw.pass, SkinnedPass::World);
                        let model = &skinned_frame.models[draw.model];
                        assert!(!model.meshes.is_empty(), "{map}: empty skinned model");
                        assert!(!draw.bone_matrices.is_empty());
                        assert!(
                            draw.bone_matrices
                                .iter()
                                .all(|m| m.to_cols_array().iter().all(|v| v.is_finite())),
                            "{map}: non-finite bone matrices"
                        );
                        assert!(
                            draw.model_matrix
                                .to_cols_array()
                                .iter()
                                .all(|v| v.is_finite())
                        );
                    }
                    let first = &skinned_frame.draws[0];
                    let before_sum = matrix_sum(first.bone_matrices);
                    let img = renderer
                        .render_rgba_with_scene(
                            &empty_scene,
                            &camera,
                            width,
                            height,
                            &particles,
                            skinned_frame,
                            None,
                        )
                        .expect("skinned world render");
                    (before_sum, draws, model_frame.instances.len(), img)
                });
            let stats = renderer.skinned_stats();
            assert!(
                stats.draws_world > 0,
                "{map}: expected world skinned mesh draws, got {}",
                stats.draws_world
            );
            assert!(
                stats.draws_world >= draw_count,
                "{map}: world mesh draws ({}) < NPC draws ({draw_count})",
                stats.draws_world
            );
            assert_eq!(stats.draws_viewmodel, 0, "{map}: no viewmodel in probe");
            assert!(
                instance_count < static_instances,
                "{map}: static NPC instances should be skipped when skinned draws exist ({instance_count} vs {static_instances})"
            );
            let covered = pixel_diff(&baseline, &first_render);
            assert!(
                covered > 50,
                "{map}: skinned NPC render must differ from flat clear ({covered} pixels)"
            );
            assert!(
                first_render
                    .chunks_exact(4)
                    .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
                "{map}: render is black"
            );

            // Deterministic fixed-step gameplay ticks advance the skinned pose.
            let far = Vec3::new(100000.0, 100000.0, 100000.0);
            let hull = engine_core::collision::Hull {
                mins: Vec3::new(-16.0, -16.0, 0.0),
                maxs: Vec3::new(16.0, 16.0, 72.0),
            };
            let view = crate::gameplay::PlayerView {
                position: far,
                velocity: Vec3::ZERO,
                eye: far + Vec3::Z * 64.0,
                hull,
            };
            let collision = engine_world::CollisionWorld::empty();
            for _ in 0..12 {
                gameplay.step(1.0 / 60.0, view, &collision);
            }
            let after_sum = gameplay.with_render_frames(true, |_, skinned_frame| {
                let first = &skinned_frame.draws[0];
                assert!(
                    first
                        .bone_matrices
                        .iter()
                        .all(|m| m.to_cols_array().iter().all(|v| v.is_finite())),
                    "{map}: non-finite pose after advancing"
                );
                matrix_sum(first.bone_matrices)
            });
            assert!(
                (after_sum - before_sum).abs() > 1e-4,
                "{map}: skinned animation did not advance ({before_sum} -> {after_sum})"
            );

            // Kill an organic NPC on the real maps: the physics ragdoll must
            // render as a darkened skinned world draw driven by its rigid
            // part transforms (not proxy boxes), advance with simulation and
            // produce a non-flat headless render.
            if map != "background02" {
                gameplay.init_physics(&collision);
                let victim = gameplay
                    .npc_world()
                    .npcs()
                    .iter()
                    .filter(|npc| npc.alive && config_for(npc.class).ragdoll)
                    .max_by(|a, b| {
                        let ha = config_for(a.class).hull;
                        let hb = config_for(b.class).hull;
                        let a_height = (ha.maxs.z - ha.mins.z).abs();
                        let b_height = (hb.maxs.z - hb.mins.z).abs();
                        a_height.total_cmp(&b_height)
                    })
                    .cloned()
                    .unwrap_or_else(|| {
                        panic!("{map}: expected an alive organic NPC with a ragdoll")
                    });
                let info = engine_ai::DamageInfo {
                    amount: 500.0,
                    attacker: Some(engine_ai::PLAYER_ID),
                    attacker_position: Some(victim.position + Vec3::new(100.0, 0.0, 40.0)),
                    damage_type: 0,
                    direction: Vec3::NEG_X,
                };
                gameplay
                    .npc_world_mut()
                    .damage_npc(victim.id, &info)
                    .unwrap_or_else(|| panic!("{map}: lethal damage to victim"));
                for _ in 0..20 {
                    gameplay.step(1.0 / 60.0, view, &collision);
                }
                let physics = gameplay.physics().expect("physics runtime");
                assert!(
                    physics.ragdoll_count() >= 1,
                    "{map}: killing {} should spawn a physics ragdoll",
                    victim.class.label()
                );
                let poses = physics.ragdoll_poses();
                let victim_pose = poses
                    .iter()
                    .find(|pose| pose.id == victim.id)
                    .unwrap_or_else(|| panic!("{map}: victim ragdoll pose snapshot missing"));
                let victim_height = {
                    let config_hull = config_for(victim.class).hull;
                    (config_hull.maxs.z - config_hull.mins.z).abs().max(16.0)
                };
                let expected_parts = if victim_height >= 40.0 { 11 } else { 7 };
                let part_count = victim_pose
                    .pose
                    .parts
                    .iter()
                    .filter(|part| part.is_some())
                    .count();
                assert_eq!(
                    part_count,
                    expected_parts,
                    "{map}: ragdoll part count for {}",
                    victim.class.label()
                );
                assert!(
                    victim_pose.pose.parts.iter().flatten().all(|part| {
                        part.rest_world
                            .to_cols_array()
                            .iter()
                            .chain(part.current_world.to_cols_array().iter())
                            .all(|value| value.is_finite())
                    }),
                    "{map}: ragdoll part transforms must be finite"
                );
                let proxy_transforms: Vec<Mat4> = physics
                    .ragdoll_render_parts()
                    .into_iter()
                    .map(|part| part.transform)
                    .collect();
                assert!(
                    !proxy_transforms.is_empty(),
                    "{map}: proxy fallback transforms should remain available"
                );
                let matrices_close = |a: Mat4, b: Mat4| {
                    a.to_cols_array()
                        .iter()
                        .zip(b.to_cols_array().iter())
                        .all(|(x, y)| (x - y).abs() < 1e-4)
                };
                // Frame the ragdoll with the empty-scene camera.
                let mut center = Vec3::ZERO;
                let mut part_samples = 0usize;
                for part in victim_pose.pose.parts.iter().flatten() {
                    let pos = part.current_world.w_axis.truncate();
                    if pos.is_finite() {
                        center += pos;
                        part_samples += 1;
                    }
                }
                center = if part_samples > 0 {
                    center / part_samples as f32
                } else {
                    victim.position + Vec3::Z * 36.0
                };
                let mut ragdoll_extent = 0.0f32;
                for part in victim_pose.pose.parts.iter().flatten() {
                    ragdoll_extent =
                        ragdoll_extent.max(part.current_world.w_axis.truncate().distance(center));
                }
                let ragdoll_extent = ragdoll_extent.max(24.0);
                let ragdoll_direction = Vec3::new(-0.75, -0.55, 0.35).normalize();
                let ragdoll_eye = center + ragdoll_direction * (ragdoll_extent * 2.2 + 30.0);
                let ragdoll_camera = engine_core::scene::Camera {
                    eye: ragdoll_eye,
                    forward: (center - ragdoll_eye).normalize(),
                    up: Vec3::Z,
                    fov_y_deg: 60.0,
                    aspect: width as f32 / height as f32,
                    znear: 1.0,
                    zfar: 30000.0,
                };
                let ragdoll_baseline = renderer
                    .render_rgba_with_scene(
                        &empty_scene,
                        &ragdoll_camera,
                        width,
                        height,
                        &particles,
                        &engine_render::skinned::SkinnedFrame::default(),
                        None,
                    )
                    .expect("ragdoll baseline render");
                let dead_threshold = NPC_WORLD_TINT[0] * NPC_DEAD_TINT_SCALE + 0.05;
                let (dead_draws, dead_sum, live_draws, ragdoll_rgba, ragdoll_stats) = gameplay
                    .with_render_frames(true, |model_frame, skinned_frame| {
                        assert!(
                            !model_frame.instances.iter().any(|instance| {
                                proxy_transforms
                                    .iter()
                                    .any(|proxy| matrices_close(instance.transform, *proxy))
                            }),
                            "{map}: mapped ragdoll should not render proxy boxes"
                        );
                        let mut dead_draws = 0usize;
                        let mut dead_sum = 0.0f32;
                        let mut live_draws = 0usize;
                        for draw in skinned_frame.draws {
                            assert_eq!(
                                draw.pass,
                                SkinnedPass::World,
                                "{map}: skinned draw must be in the world pass"
                            );
                            let model = &skinned_frame.models[draw.model];
                            assert!(!model.meshes.is_empty(), "{map}: empty skinned model");
                            assert!(
                                !draw.bone_matrices.is_empty()
                                    && draw.bone_matrices.iter().all(|matrix| matrix
                                        .to_cols_array()
                                        .iter()
                                        .all(|value| value.is_finite())),
                                "{map}: non-finite ragdoll bone matrices"
                            );
                            assert!(
                                draw.model_matrix
                                    .to_cols_array()
                                    .iter()
                                    .all(|value| value.is_finite())
                            );
                            if draw.tint[0] < dead_threshold {
                                dead_draws += 1;
                                dead_sum += matrix_sum(draw.bone_matrices);
                            } else {
                                live_draws += 1;
                            }
                        }
                        assert!(
                            dead_draws >= 1,
                            "{map}: killed {} should produce a darkened skinned ragdoll draw",
                            victim.class.label()
                        );
                        assert!(
                            live_draws >= 1,
                            "{map}: live skinned NPC draws should remain"
                        );
                        let rgba = renderer
                            .render_rgba_with_scene(
                                &empty_scene,
                                &ragdoll_camera,
                                width,
                                height,
                                &particles,
                                skinned_frame,
                                None,
                            )
                            .expect("skinned ragdoll render");
                        let stats = renderer.skinned_stats();
                        (dead_draws, dead_sum, live_draws, rgba, stats)
                    });
                assert!(
                    ragdoll_stats.draws_world > 0,
                    "{map}: expected world skinned mesh draws, got {}",
                    ragdoll_stats.draws_world
                );
                assert_eq!(
                    ragdoll_stats.draws_viewmodel, 0,
                    "{map}: no viewmodel in ragdoll probe"
                );
                let ragdoll_covered = pixel_diff(&ragdoll_baseline, &ragdoll_rgba);
                assert!(
                    ragdoll_covered > 50,
                    "{map}: skinned ragdoll render must differ from flat clear ({ragdoll_covered} pixels)"
                );
                assert!(
                    ragdoll_rgba
                        .chunks_exact(4)
                        .any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0),
                    "{map}: skinned ragdoll render is black"
                );
                for _ in 0..30 {
                    gameplay.step(1.0 / 60.0, view, &collision);
                }
                let after_sum = gameplay.with_render_frames(true, |_, skinned_frame| {
                    let mut sum = 0.0f32;
                    let mut count = 0usize;
                    for draw in skinned_frame.draws {
                        if draw.tint[0] >= dead_threshold {
                            continue;
                        }
                        count += 1;
                        assert!(
                            draw.bone_matrices.iter().all(|matrix| matrix
                                .to_cols_array()
                                .iter()
                                .all(|value| value.is_finite())),
                            "{map}: non-finite ragdoll matrices after simulation"
                        );
                        sum += matrix_sum(draw.bone_matrices);
                    }
                    assert!(count >= 1, "{map}: ragdoll draw disappeared after stepping");
                    sum
                });
                assert!(
                    (after_sum - dead_sum).abs() > 1e-4,
                    "{map}: ragdoll skinning did not advance ({dead_sum} -> {after_sum})"
                );
                eprintln!(
                    "{map}: {} ragdoll -> {dead_draws} dead skinned draw(s), {live_draws} live draw(s), {part_count} part(s), covered={ragdoll_covered}px",
                    victim.class.label()
                );
            }

            // Boss classes without ragdolls stay on the skinned death pose
            // (darkened tint) instead of disappearing or showing a broken
            // static pose.
            if map == "background02" {
                let (alive_draws, alive_tint) = gameplay
                    .with_render_frames(true, |_, frame| (frame.draws.len(), frame.draws[0].tint));
                let first_npc = gameplay.npc_world().npcs()[0].clone();
                let killed = gameplay
                    .npc_world_mut()
                    .damage_npc(
                        first_npc.id,
                        &engine_ai::DamageInfo::from_player(
                            1_000_000.0,
                            first_npc.position + Vec3::X * 100.0,
                        ),
                    )
                    .expect("damage boss");
                assert!(killed.killed, "{map}: boss should die to lethal damage");
                for _ in 0..30 {
                    gameplay.step(1.0 / 60.0, view, &collision);
                }
                let (dead_draws, dead_tint, finite) =
                    gameplay.with_render_frames(true, |_, frame| {
                        assert!(!frame.draws.is_empty());
                        let finite = frame.draws.iter().all(|draw| {
                            draw.bone_matrices.iter().all(|matrix| {
                                matrix.to_cols_array().iter().all(|value| value.is_finite())
                            })
                        });
                        (frame.draws.len(), frame.draws[0].tint, finite)
                    });
                assert_eq!(
                    dead_draws, alive_draws,
                    "{map}: non-ragdolled dead boss should keep a skinned death pose"
                );
                assert!(
                    dead_tint[0] < alive_tint[0],
                    "{map}: dead skinned tint should darken ({:?} vs {:?})",
                    dead_tint,
                    alive_tint
                );
                assert!(finite, "{map}: dead skinned pose must stay finite");
            }
        }
    }

    #[test]
    fn hl2_default_npc_models_build_ragdoll_bone_mappings() {
        let Some(root) = hl2_dir() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = match AssetDb::open(&root) {
            Ok(db) => db,
            Err(error) => panic!("open HL2 content: {error}"),
        };
        let cases: [(&str, bool); 10] = [
            ("models/zombie/classic.mdl", true),
            ("models/combine_soldier.mdl", true),
            ("models/police.mdl", true),
            ("models/humans/group01/male_01.mdl", true),
            ("models/vortigaunt.mdl", true),
            ("models/zombie/fast.mdl", true),
            ("models/zombie/poison.mdl", true),
            ("models/headcrabclassic.mdl", true),
            ("models/antlion.mdl", true),
            ("models/zombie/classic_torso.mdl", false),
        ];
        for (path, expect_legs) in cases {
            let model = load_studio_model(&db, path)
                .unwrap_or_else(|error| panic!("{path}: load studio model: {error}"));
            let mapping = RagdollBoneMapping::from_studio(&model)
                .unwrap_or_else(|| panic!("{path}: no ragdoll bone mapping"));
            let bone_count = model.bones().len();
            assert_eq!(mapping.bone_parts.len(), bone_count, "{path}: bone count");
            assert_eq!(
                mapping.reference_world.len(),
                bone_count,
                "{path}: ref count"
            );
            assert_eq!(mapping.pose_to_bone.len(), bone_count, "{path}: bind count");
            assert!(
                mapping
                    .reference_world
                    .iter()
                    .all(|m| m.to_cols_array().iter().all(|v| v.is_finite())),
                "{path}: non-finite reference bone matrix"
            );
            assert!(
                mapping.bone_parts.iter().all(|&part| {
                    let kind = RagdollPartKind::from_index(usize::from(part));
                    kind.is_some()
                }),
                "{path}: bone mapped to invalid part index"
            );
            let mut seen = [false; RAGDOLL_PART_COUNT];
            for &part in &mapping.bone_parts {
                seen[usize::from(part)] = true;
            }
            for kind in [
                RagdollPartKind::Pelvis,
                RagdollPartKind::Chest,
                RagdollPartKind::Head,
                RagdollPartKind::UpperArmL,
                RagdollPartKind::LowerArmL,
                RagdollPartKind::UpperArmR,
                RagdollPartKind::LowerArmR,
            ] {
                assert!(
                    seen[kind.index()],
                    "{path}: no bone mapped to ragdoll part {:?}",
                    kind
                );
            }
            if expect_legs {
                for kind in [
                    RagdollPartKind::UpperLegL,
                    RagdollPartKind::LowerLegL,
                    RagdollPartKind::UpperLegR,
                    RagdollPartKind::LowerLegR,
                ] {
                    assert!(
                        seen[kind.index()],
                        "{path}: no bone mapped to ragdoll part {:?}",
                        kind
                    );
                }
            }
            // Bind the mapped skeleton against a synthetic ragdoll pose and
            // confirm finite unit-scale world skinning matrices.
            let mut pose = engine_physics::RagdollPose::default();
            for (slot, kind) in RagdollPartKind::ALL.iter().enumerate() {
                if !expect_legs
                    && matches!(
                        kind,
                        RagdollPartKind::UpperLegL
                            | RagdollPartKind::LowerLegL
                            | RagdollPartKind::UpperLegR
                            | RagdollPartKind::LowerLegR
                    )
                {
                    continue;
                }
                let rest = Mat4::from_translation(Vec3::new(0.0, 0.0, 10.0 + slot as f32 * 4.0));
                let current = Mat4::from_translation(Vec3::new(
                    5.0 + slot as f32,
                    1.0,
                    10.0 + slot as f32 * 4.0,
                )) * Mat4::from_rotation_z(0.2 * slot as f32);
                pose.parts[kind.index()] = Some(engine_physics::RagdollPartPose {
                    rest_world: rest,
                    current_world: current,
                });
            }
            let rig = RagdollSkinRig::bind(
                &mapping.bone_parts,
                &mapping.reference_world,
                &mapping.pose_to_bone,
                npc_model_matrix(Vec3::new(20.0, -30.0, 0.0), 25.0),
                &pose,
            )
            .unwrap_or_else(|| panic!("{path}: bind ragdoll rig"));
            assert_eq!(rig.bone_count(), bone_count);
            let mut matrices = Vec::new();
            rig.skinning_matrices(&pose, &mut matrices);
            assert_eq!(matrices.len(), bone_count);
            assert!(
                matrices.iter().all(|matrix| {
                    let finite = matrix.to_cols_array().iter().all(|value| value.is_finite());
                    let unit_scale = [matrix.x_axis, matrix.y_axis, matrix.z_axis]
                        .iter()
                        .all(|axis| (axis.truncate().length() - 1.0).abs() < 1e-3);
                    finite && unit_scale
                }),
                "{path}: non-finite or scaled ragdoll bone matrix"
            );
        }
    }

    #[test]
    fn hl2_npc_skinned_fallback_without_content_keeps_static_instances() {
        let Some(root) = hl2_dir() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let Some(bytes) = map_bytes(&root, "d1_town_01") else {
            println!("SKIP: d1_town_01 missing");
            return;
        };
        let mut gameplay = crate::gameplay::Gameplay::new_with_options(
            &bytes,
            None,
            "d1_town_01",
            crate::gameplay::GameplayOptions { skip_intro: true },
        )
        .expect("gameplay without content");
        let static_instances = gameplay.dynamic_frame_with_interact().instances.len();
        assert!(static_instances > 0, "placeholder NPC boxes should render");
        let (draw_count, model_count, instance_count, valid_models) =
            gameplay.with_render_frames(true, |model_frame, skinned_frame| {
                let valid = model_frame.instances.iter().all(|instance| {
                    model_frame
                        .models
                        .get(instance.model as usize)
                        .is_some_and(|model| !model.meshes.is_empty())
                });
                (
                    skinned_frame.draws.len(),
                    skinned_frame.models.len(),
                    model_frame.instances.len(),
                    valid,
                )
            });
        assert_eq!(draw_count, 0, "no content => no skinned draws");
        assert_eq!(model_count, 0, "no content => no cached skinned models");
        assert_eq!(
            instance_count, static_instances,
            "no skinned equivalent => keep all static/placeholder NPC instances"
        );
        assert!(valid_models, "fallback model instances must have geometry");
    }

    #[test]
    fn synthetic_weapon_attachment_matrix_and_scripted_pose_fallback() {
        let npc_matrix = npc_model_matrix_scaled(Vec3::new(10.0, 20.0, 30.0), 90.0, 2.0);
        let attachment = Mat4::from_translation(Vec3::new(0.0, 5.0, 1.0));
        let weapon_matrix = weapon_model_matrix(npc_matrix, attachment);
        let origin = weapon_matrix.transform_point3(Vec3::ZERO);
        // NPC origin + yaw 90 rotation * scale 2 applied to local (0,5,1).
        let expected = Vec3::new(10.0 - 10.0, 20.0, 30.0 + 2.0);
        assert!((origin - expected).length() < 1e-4, "{origin:?}");
        assert!(weapon_matrix.to_cols_array().iter().all(|v| v.is_finite()));
        assert!((weapon_matrix.determinant() - 8.0).abs() < 1e-3);
        // Degenerate scale is sanitized, NaN yaw/position stay finite.
        let fallback = npc_model_matrix_scaled(Vec3::splat(f32::NAN), f32::NAN, 0.0);
        assert!(fallback.to_cols_array().iter().all(|v| v.is_finite()));
        assert_eq!(fallback, Mat4::IDENTITY);

        // Ragdoll hand attachment: skin * inverse(pose_to_bone) recovers the
        // current bone world matrix before the local attachment transform.
        let ragdoll_weapon = ragdoll_weapon_attachment_matrix(
            Mat4::from_translation(Vec3::new(3.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(-10.0, 0.0, 0.0)),
            Mat4::from_translation(Vec3::new(0.0, 5.0, 0.0)),
        )
        .expect("ragdoll weapon matrix");
        let weapon_origin = ragdoll_weapon.transform_point3(Vec3::ZERO);
        assert!((weapon_origin - Vec3::new(13.0, 5.0, 0.0)).length() < 1e-4);
        let degenerate = ragdoll_weapon_attachment_matrix(
            Mat4::from_cols_array(&[f32::NAN; 16]),
            Mat4::IDENTITY,
            Mat4::IDENTITY,
        );
        assert!(degenerate.is_none());

        let catalog = TestCatalog {
            sequences: vec![
                ("ACT_IDLE", "Idle_Relaxed"),
                ("ACT_BUSY_SIT_CHAIR", "Sit_Chair"),
                ("", "sweep_idle"),
                ("", "d1_t01_TrainRide_Sit_Idle"),
                ("", "d1_t01_Luggage_Drop"),
            ],
        };
        assert_eq!(
            select_scripted_sequence_from_catalog(
                &catalog,
                NpcClass::Citizen,
                "d1_t01_TrainRide_Sit_Idle"
            ),
            Some(3)
        );
        assert_eq!(
            select_scripted_sequence_from_catalog(
                &catalog,
                NpcClass::Citizen,
                "ACT_BUSY_SIT_CHAIR"
            ),
            Some(1)
        );
        assert_eq!(
            select_scripted_sequence_from_catalog(&catalog, NpcClass::Citizen, "sweep_idle"),
            Some(2)
        );
        let sit_fallback = select_scripted_sequence_from_catalog(
            &catalog,
            NpcClass::Citizen,
            "missing_scripted_sit_pose",
        )
        .expect("sit fallback");
        assert!(
            catalog
                .label(sit_fallback)
                .to_ascii_lowercase()
                .contains("sit"),
            "unexpected label {}",
            catalog.label(sit_fallback)
        );
        assert_eq!(
            select_scripted_sequence_from_catalog(&catalog, NpcClass::Citizen, "no_such_pose"),
            Some(0)
        );
    }

    #[test]
    fn held_weapon_mapping_and_model_cache() {
        use engine_combat::WeaponId;
        assert_eq!(
            npc_held_weapon(NpcClass::Metropolice, Some("weapon_stunstick")),
            Some(HeldWeaponKind::Stunstick)
        );
        assert_eq!(
            HeldWeaponKind::Stunstick.model_path(),
            "models/weapons/w_stunbaton.mdl"
        );
        assert_eq!(HeldWeaponKind::Stunstick.pickup_weapon(), None);
        assert_eq!(
            npc_held_weapon(NpcClass::Metropolice, None),
            Some(HeldWeaponKind::Pistol)
        );
        assert_eq!(npc_held_weapon(NpcClass::Metropolice, Some("0")), None);
        assert_eq!(
            npc_held_weapon(NpcClass::Combine, None),
            Some(HeldWeaponKind::Smg1)
        );
        assert_eq!(
            npc_held_weapon(NpcClass::Combine, Some("weapon_stunstick")),
            Some(HeldWeaponKind::Stunstick)
        );
        assert_eq!(
            npc_held_weapon(NpcClass::Citizen, Some("weapon_pistol")),
            Some(HeldWeaponKind::Pistol)
        );
        assert_eq!(npc_held_weapon(NpcClass::Citizen, None), None);
        assert_eq!(
            HeldWeaponKind::Pistol.pickup_weapon(),
            Some(WeaponId::Pistol)
        );
        assert_eq!(
            HeldWeaponKind::Smg1.model_path(),
            "models/weapons/w_smg1.mdl"
        );

        let mut runtime = NpcSkinnedRuntime::new();
        let gpu = SkinnedModelData {
            name: "weapon_mesh".to_string(),
            num_skins: 1,
            ..Default::default()
        };
        let first = runtime.insert_synthetic_weapon_model(
            "models/weapons/w_pistol.mdl",
            gpu.clone(),
            vec![Mat4::IDENTITY],
        );
        let cached = runtime.insert_synthetic_weapon_model(
            "MODELS\\WEAPONS\\W_PISTOL.MDL",
            gpu,
            vec![Mat4::IDENTITY],
        );
        assert_eq!(first, cached);
        assert_eq!(runtime.loaded_weapon_model_count(), 1);
        assert_eq!(
            runtime.models()[first].name,
            "weapon:models/weapons/w_pistol.mdl:weapon_mesh"
        );
    }

    #[test]
    fn hl2_trainstation_scripted_sequence_lock_pose_and_held_weapons() {
        let Some(root) = hl2_dir() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let Some(bytes) = map_bytes(&root, "d1_trainstation_01") else {
            println!("SKIP: d1_trainstation_01 missing");
            return;
        };
        let db = match AssetDb::open(&root) {
            Ok(db) => db,
            Err(error) => panic!("open HL2 content: {error}"),
        };
        use crate::gameplay::{Gameplay, GameplayOptions, PlayerView};
        use engine_core::collision::Hull;
        use engine_entities::PLAYER_ENTITY;
        use engine_world::CollisionWorld;

        let find_npc = |gameplay: &Gameplay, name: &str| {
            gameplay
                .npc_world()
                .npcs()
                .iter()
                .find(|npc| npc.targetname == name)
                .cloned()
                .unwrap_or_else(|| panic!("missing NPC {name}"))
        };
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            Some(&db),
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay with content");

        // Start-on-spawn scripted_sequence actors are locked immediately and
        // select their shipped train-ride sit/stand sequences.
        let sit_actor = find_npc(&gameplay, "citizen_train_2_intro");
        let stand_actor = find_npc(&gameplay, "citizen_train_1_intro");
        assert!(
            sit_actor.is_scripted(),
            "train intro sitter must be scripted"
        );
        assert!(
            stand_actor.is_scripted(),
            "train intro stander must be scripted"
        );
        assert_eq!(
            sit_actor.scripted_pose_request(),
            Some("d1_t01_TrainRide_Sit_Idle")
        );
        assert_eq!(
            stand_actor.scripted_pose_request(),
            Some("d1_t01_TrainRide_Stand")
        );
        assert_eq!(
            gameplay
                .npc_skinned_runtime()
                .pose_sequence_label(sit_actor.id)
                .as_deref(),
            Some("d1_t01_TrainRide_Sit_Idle")
        );
        assert_eq!(
            gameplay
                .npc_skinned_runtime()
                .pose_sequence_label(stand_actor.id)
                .as_deref(),
            Some("d1_t01_TrainRide_Stand")
        );

        // Player proximity must not make scripted sitting/standing actors
        // walk or leave their authored positions.
        let near_player = PlayerView {
            position: sit_actor.position + Vec3::new(24.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            eye: sit_actor.position + Vec3::new(24.0, 0.0, 64.0),
            hull: Hull {
                mins: Vec3::new(-16.0, -16.0, 0.0),
                maxs: Vec3::new(16.0, 16.0, 72.0),
            },
        };
        let collision = CollisionWorld::empty();
        for _ in 0..120 {
            gameplay.step(1.0 / 60.0, near_player, &collision);
        }
        let sit_after = gameplay
            .npc_world()
            .npc(sit_actor.id)
            .expect("sitting actor");
        assert!(
            (sit_after.position - sit_actor.position).length() < 0.01,
            "scripted sitting actor moved: {:?} -> {:?}",
            sit_actor.position,
            sit_after.position
        );
        assert_eq!(
            sit_after.scripted_pose_request(),
            Some("d1_t01_TrainRide_Sit_Idle")
        );
        assert_eq!(sit_after.velocity, Vec3::ZERO);

        // Choreographed scene locks and releases a metro cop actor while the
        // player stands next to it.
        let cop = find_npc(&gameplay, "razortrain_gate_cop_2");
        let scene = gameplay
            .entities()
            .find_by_name("security_freeze")
            .into_iter()
            .next()
            .expect("security_freeze scene");
        gameplay
            .entities_mut()
            .accept_input(scene, "Start", "", PLAYER_ENTITY, PLAYER_ENTITY);
        for _ in 0..12 {
            gameplay.step(1.0 / 60.0, near_player, &collision);
        }
        let locked_cop = gameplay.npc_world().npc(cop.id).expect("cop");
        assert!(locked_cop.is_scripted());
        assert_eq!(locked_cop.scripted_pose_request(), Some("ACT_IDLE"));
        let cop_pos = locked_cop.position;
        for _ in 0..60 {
            gameplay.step(1.0 / 60.0, near_player, &collision);
        }
        assert!(
            (gameplay.npc_world().npc(cop.id).expect("cop").position - cop_pos).length() < 0.01
        );
        gameplay
            .entities_mut()
            .accept_input(scene, "Cancel", "", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(1.0 / 60.0, near_player, &collision);
        assert!(!gameplay.npc_world().npc(cop.id).expect("cop").is_scripted());

        // Map MoveToPosition + BeginSequence inputs flow through the story
        // runtime into the NPC world: both ss_luggageShove actors teleport to
        // their sequence spots and play the scripted luggage-shove pose.
        let shove_sequences = gameplay.entities().find_by_name("ss_luggageShove");
        assert_eq!(shove_sequences.len(), 2);
        for seq in &shove_sequences {
            gameplay.entities_mut().accept_input(
                *seq,
                "MoveToPosition",
                "",
                PLAYER_ENTITY,
                PLAYER_ENTITY,
            );
        }
        gameplay.step(1.0 / 60.0, near_player, &collision);
        let shove_cop_id = find_npc(&gameplay, "luggage_cop").id;
        let shove_citizen_id = find_npc(&gameplay, "luggage_citizen").id;
        let shove_cop = gameplay
            .npc_world()
            .npc(shove_cop_id)
            .cloned()
            .expect("luggage cop");
        assert!(shove_cop.is_scripted());
        assert_eq!(shove_cop.scripted_pose_request(), Some("batonidle1"));
        assert!((shove_cop.position - Vec3::new(-4023.0, -1673.0, -31.0)).length() < 0.2);
        let shove_citizen = gameplay
            .npc_world()
            .npc(shove_citizen_id)
            .expect("luggage citizen");
        assert!(shove_citizen.is_scripted());
        assert_eq!(shove_citizen.scripted_pose_request(), Some("luggageidle"));
        for seq in &shove_sequences {
            gameplay.entities_mut().accept_input(
                *seq,
                "BeginSequence",
                "",
                PLAYER_ENTITY,
                PLAYER_ENTITY,
            );
        }
        gameplay.step(1.0 / 60.0, near_player, &collision);
        assert_eq!(
            gameplay
                .npc_world()
                .npc(shove_cop_id)
                .expect("luggage cop")
                .scripted_pose_request(),
            Some("ts_luggageShove_All")
        );

        // Held weapon mapping on the shipped trainstation cast: stunstick
        // carriers use the real w_stunbaton asset, pistol carriers w_pistol,
        // explicit "0" carriers hold nothing.
        let runtime = gameplay.npc_skinned_runtime();
        assert_eq!(
            runtime.held_weapon_for(shove_cop_id),
            Some(HeldWeaponKind::Stunstick)
        );
        assert_eq!(
            runtime.held_weapon_for(find_npc(&gameplay, "customs_director").id),
            Some(HeldWeaponKind::Stunstick)
        );
        assert_eq!(
            runtime.held_weapon_for(find_npc(&gameplay, "razor_train_cop_1").id),
            Some(HeldWeaponKind::Pistol)
        );
        assert_eq!(
            runtime.held_weapon_for(find_npc(&gameplay, "razor_train_cop_2").id),
            None,
            "explicit additionalequipment 0 must not receive a default weapon"
        );
        assert_eq!(
            runtime.held_weapon_for(find_npc(&gameplay, "citizen_train_2").id),
            None
        );
        assert_eq!(runtime.loaded_weapon_model_count(), 2);

        // The stunstick carrier's current scripted pose exposes a real hand
        // attachment matrix; composing it with the NPC body transform moves
        // the weapon origin away from the feet to the animated hand.
        let cop_state = gameplay
            .npc_skinned_runtime()
            .states
            .get(&shove_cop_id)
            .expect("skinned state for stunstick cop");
        let attachment =
            weapon_attachment_matrix(&cop_state.anim).expect("police hand attachment matrix");
        assert!(
            attachment
                .to_cols_array()
                .iter()
                .all(|value| value.is_finite())
        );
        let body = npc_model_matrix_scaled(shove_cop.position, shove_cop.yaw, cop_state.scale);
        let held_origin = weapon_model_matrix(body, attachment).transform_point3(Vec3::ZERO);
        assert!(
            (held_origin - shove_cop.position).length() > 10.0,
            "held stunstick should sit at the hand, not at the feet: {held_origin:?}"
        );
        // The same model exposes its hand attachment binding to the skinned
        // ragdoll mapping, so ragdolls keep carrying the held weapon.
        assert!(
            gameplay
                .npc_skinned_runtime()
                .ragdoll_mappings
                .get(cop_state.model_index)
                .and_then(Option::as_ref)
                .is_some_and(|mapping| mapping.weapon_attachment.is_some()),
            "police ragdoll mapping should resolve the hand weapon attachment"
        );

        let (weapon_model_names, weapon_draws, total_draws, finite) =
            gameplay.with_render_frames(true, |_, frame| {
                let weapon_model_names: Vec<String> = frame
                    .models
                    .iter()
                    .filter(|model| model.name.starts_with("weapon:"))
                    .map(|model| model.name.clone())
                    .collect();
                let mut weapon_draws = 0usize;
                let mut finite = true;
                for draw in frame.draws {
                    let model = &frame.models[draw.model];
                    if model.name.starts_with("weapon:") {
                        weapon_draws += 1;
                        finite &= draw
                            .model_matrix
                            .to_cols_array()
                            .iter()
                            .all(|value| value.is_finite());
                        finite &= draw.bone_matrices.iter().all(|matrix| {
                            matrix.to_cols_array().iter().all(|value| value.is_finite())
                        });
                    } else {
                        assert!(model.name.starts_with("npc:"));
                    }
                }
                (weapon_model_names, weapon_draws, frame.draws.len(), finite)
            });
        assert!(
            weapon_model_names
                .iter()
                .any(|name| name.contains("models/weapons/w_stunbaton.mdl")),
            "missing stunstick held weapon model: {weapon_model_names:?}"
        );
        assert!(
            weapon_model_names
                .iter()
                .any(|name| name.contains("models/weapons/w_pistol.mdl")),
            "missing pistol held weapon model: {weapon_model_names:?}"
        );
        assert!(
            weapon_model_names
                .iter()
                .filter(|name| name.contains("w_stunbaton"))
                .count()
                == 1,
            "shared weapon models must be cached once: {weapon_model_names:?}"
        );
        let armed_live = gameplay
            .npc_world()
            .npcs()
            .iter()
            .filter(|npc| {
                npc.alive
                    && gameplay
                        .npc_skinned_runtime()
                        .held_weapon_for(npc.id)
                        .is_some()
            })
            .count();
        assert!(
            weapon_draws >= armed_live,
            "expected one held weapon draw per armed NPC: draws={weapon_draws} armed={armed_live}"
        );
        assert!(total_draws > weapon_draws);
        assert!(finite, "held weapon draw transforms must be finite");
    }
}

#[cfg(test)]
mod eye_probe_tests {
    use super::*;
    use crate::viewmodel::build_skinned_model;
    use engine_core::scene::{Camera, RenderScene};
    use engine_render::skinned::{SkinnedFrame, SkinnedMeshData, SkinnedVertex};
    use std::collections::HashSet;

    const PROBE_W: u32 = 256;
    const PROBE_H: u32 = 256;

    fn hl2_root() -> Option<std::path::PathBuf> {
        std::env::var_os("HL2_DIR")
            .filter(|value| !value.is_empty())
            .map(std::path::PathBuf::from)
    }

    fn load_model_and_gpu(db: &AssetDb, path: &str) -> (StudioModel, SkinnedModelData) {
        let model = load_studio_model(db, path).unwrap_or_else(|e| panic!("load {path}: {e}"));
        let mut missing = Vec::new();
        let gpu = build_skinned_model_logged(&model, Some(db), |name| {
            missing.push(name.to_string());
        });
        assert!(
            missing.is_empty(),
            "{path}: unresolved model materials/textures: {missing:?}"
        );
        (model, gpu)
    }

    fn eye_mesh_indices(gpu: &SkinnedModelData) -> Vec<usize> {
        gpu.meshes
            .iter()
            .enumerate()
            .filter(|(_, mesh)| mesh.eyeball.is_some())
            .map(|(index, _)| index)
            .collect()
    }

    fn submodel_selected(mesh: &SkinnedMeshData, bodygroups: &[u8]) -> bool {
        let selected = bodygroups
            .get(usize::from(mesh.body_part))
            .copied()
            .unwrap_or(0);
        mesh.submodel == u16::from(selected)
    }

    fn skinned_position(
        _mesh: &SkinnedMeshData,
        vertex: &SkinnedVertex,
        bones: &[Mat4],
        model_matrix: Mat4,
    ) -> Vec3 {
        let mut pos = Vec3::ZERO;
        let mut total = 0.0f32;
        for k in 0..4 {
            let w = vertex.bone_weights[k];
            if w <= 0.0 {
                continue;
            }
            let Some(bone) = bones.get(usize::from(vertex.bone_indices[k])) else {
                continue;
            };
            pos += bone.transform_point3(Vec3::from_array(vertex.position)) * w;
            total += w;
        }
        let model_pos = if total > 1e-6 {
            pos / total
        } else {
            Vec3::from_array(vertex.position)
        };
        model_matrix.transform_point3(model_pos)
    }

    fn skinned_eye_origin(
        eye: &engine_render::skinned::SkinnedEyeball,
        bones: &[Mat4],
        model_matrix: Mat4,
    ) -> Vec3 {
        let local = Vec3::from_array(eye.origin);
        let model_pos = bones
            .get(usize::from(eye.bone))
            .map(|bone| bone.transform_point3(local))
            .unwrap_or(local);
        model_matrix.transform_point3(model_pos)
    }

    fn skinned_eye_dir(
        dir: [f32; 3],
        eye: &engine_render::skinned::SkinnedEyeball,
        bones: &[Mat4],
        model_matrix: Mat4,
    ) -> Vec3 {
        let local = Vec3::from_array(dir);
        let model_dir = bones
            .get(usize::from(eye.bone))
            .map(|bone| bone.transform_vector3(local))
            .unwrap_or(local);
        model_matrix.transform_vector3(model_dir)
    }

    /// Camera framing an eye-model close-up from the outward normal derived
    /// from the eyeball origin to its eye-surface mesh centroid.
    fn eye_closeup_camera(
        gpu: &SkinnedModelData,
        bones: &[Mat4],
        model_matrix: Mat4,
        bodygroups: &[u8],
    ) -> Option<Camera> {
        let mut centroids = Vec::new();
        let mut origins = Vec::new();
        let mut outward = Vec3::ZERO;
        let mut up_sum = Vec3::ZERO;
        for mesh in &gpu.meshes {
            let Some(eye) = mesh.eyeball else {
                continue;
            };
            if !submodel_selected(mesh, bodygroups) {
                continue;
            }
            let mut sum = Vec3::ZERO;
            let mut count = 0.0f32;
            for vertex in &mesh.vertices {
                sum += skinned_position(mesh, vertex, bones, model_matrix);
                count += 1.0;
            }
            if count <= 0.0 {
                continue;
            }
            let centroid = sum / count;
            let origin = skinned_eye_origin(&eye, bones, model_matrix);
            centroids.push(centroid);
            origins.push(origin);
            outward += centroid - origin;
            up_sum += skinned_eye_dir(eye.up, &eye, bones, model_matrix);
        }
        if centroids.is_empty() {
            return None;
        }
        let center = centroids.iter().copied().sum::<Vec3>() / centroids.len() as f32;
        let mut outward = outward.normalize_or_zero();
        if outward.length_squared() < 1e-6 {
            outward = Vec3::NEG_Y;
        }
        let sep = if origins.len() >= 2 {
            origins
                .iter()
                .enumerate()
                .flat_map(|(i, a)| origins[i + 1..].iter().map(move |b| a.distance(*b)))
                .fold(0.0f32, f32::max)
        } else {
            3.0
        };
        let dist = (sep * 2.0 + 16.0).max(16.0);
        let cam_eye = center + outward * dist;
        let mut up = up_sum.normalize_or_zero();
        if up.length_squared() < 1e-6 || up.cross(outward).length_squared() < 1e-6 {
            up = Vec3::Z;
        }
        Some(Camera {
            eye: cam_eye,
            forward: (center - cam_eye).normalize(),
            up,
            fov_y_deg: 28.0,
            aspect: PROBE_W as f32 / PROBE_H as f32,
            znear: 0.5,
            zfar: 2000.0,
        })
    }

    fn model_head_closeup_camera(
        gpu: &SkinnedModelData,
        model_matrix: Mat4,
        bodygroups: &[u8],
    ) -> Camera {
        let mut max_z = f32::NEG_INFINITY;
        let mut min_z = f32::INFINITY;
        for mesh in &gpu.meshes {
            if !submodel_selected(mesh, bodygroups) {
                continue;
            }
            for vertex in &mesh.vertices {
                let z = model_matrix
                    .transform_point3(Vec3::from_array(vertex.position))
                    .z;
                max_z = max_z.max(z);
                min_z = min_z.min(z);
            }
        }
        if !max_z.is_finite() {
            max_z = 64.0;
            min_z = 0.0;
        }
        let head_z = (max_z - 5.5).max(min_z + 2.0);
        let target = Vec3::new(0.0, 0.0, head_z);
        let face_dir = model_matrix.transform_vector3(Vec3::NEG_Y);
        let face_dir = if face_dir.length_squared() > 1e-6 {
            face_dir.normalize()
        } else {
            Vec3::NEG_Y
        };
        let dist = 22.0f32.max((max_z - min_z) * 0.35 + 12.0);
        let cam_eye = target + face_dir * dist;
        Camera {
            eye: cam_eye,
            forward: (target - cam_eye).normalize(),
            up: Vec3::Z,
            fov_y_deg: 28.0,
            aspect: PROBE_W as f32 / PROBE_H as f32,
            znear: 0.5,
            zfar: 2000.0,
        }
    }

    fn render_skinned_closeup(
        renderer: &mut engine_render::Renderer,
        gpu: SkinnedModelData,
        bones: &[Mat4],
        model_matrix: Mat4,
        bodygroups: &[u8],
        skin: u32,
        camera: &Camera,
    ) -> Vec<u8> {
        let models = [gpu];
        let draws = [SkinnedDraw {
            model: 0,
            skin,
            bodygroups,
            bone_matrices: bones,
            model_matrix,
            clip_from_model: None,
            pass: SkinnedPass::World,
            tint: [0.82, 0.82, 0.82],
            sun_scale: 0.4,
            fog: false,
        }];
        let frame = SkinnedFrame {
            models: &models,
            draws: &draws,
        };
        renderer
            .render_rgba_with_scene(
                &RenderScene::default(),
                camera,
                PROBE_W,
                PROBE_H,
                &engine_render::particles::ParticleFrame::default(),
                &frame,
                None,
            )
            .expect("eye close-up render")
    }

    fn pixel_at(image: &[u8], x: u32, y: u32) -> [u8; 3] {
        let offset = ((y * PROBE_W + x) * 4) as usize;
        [image[offset], image[offset + 1], image[offset + 2]]
    }

    fn project(vp: Mat4, point: Vec3) -> Option<(f32, f32)> {
        let clip = vp * point.extend(1.0);
        if clip.w.abs() < 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some((
            (ndc.x * 0.5 + 0.5) * PROBE_W as f32,
            (1.0 - (ndc.y * 0.5 + 0.5)) * PROBE_H as f32,
        ))
    }

    fn eye_screen_boxes(
        gpu: &SkinnedModelData,
        bones: &[Mat4],
        model_matrix: Mat4,
        bodygroups: &[u8],
        camera: &Camera,
    ) -> Vec<(u32, u32, u32, u32)> {
        let vp = camera.view_proj();
        let mut boxes = Vec::new();
        for mesh in &gpu.meshes {
            if mesh.eyeball.is_none() || !submodel_selected(mesh, bodygroups) {
                continue;
            }
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            for vertex in &mesh.vertices {
                let world = skinned_position(mesh, vertex, bones, model_matrix);
                let Some((sx, sy)) = project(vp, world) else {
                    continue;
                };
                min_x = min_x.min(sx);
                min_y = min_y.min(sy);
                max_x = max_x.max(sx);
                max_y = max_y.max(sy);
            }
            if !min_x.is_finite() {
                continue;
            }
            let x0 = (min_x.floor() - 2.0).clamp(0.0, (PROBE_W - 1) as f32) as u32;
            let y0 = (min_y.floor() - 2.0).clamp(0.0, (PROBE_H - 1) as f32) as u32;
            let x1 = (max_x.ceil() + 2.0).clamp(0.0, (PROBE_W - 1) as f32) as u32;
            let y1 = (max_y.ceil() + 2.0).clamp(0.0, (PROBE_H - 1) as f32) as u32;
            if x1 > x0 && y1 > y0 {
                boxes.push((x0, y0, x1, y1));
            }
        }
        boxes
    }

    #[derive(Debug, Default, Clone, Copy)]
    struct RegionMetrics {
        pixels: usize,
        diff_pixels: usize,
        non_skin_pixels: usize,
        total_abs_diff: u64,
    }

    /// Warm mid-tone skin classifier: red-dominant, green >= blue, moderate
    /// chroma, and neither near-black nor near-white. Iris/pupil/glint and
    /// neutral sclera pixels fall outside it.
    fn is_warm_skin_tone(px: [u8; 3]) -> bool {
        let [r, g, b] = [px[0] as i32, px[1] as i32, px[2] as i32];
        let max = r.max(g).max(b);
        let min = r.min(g).min(b);
        let chroma = max - min;
        r >= g && g >= b && chroma >= 12 && (45..=248).contains(&max)
    }

    fn region_metrics(
        image: &[u8],
        baseline: &[u8],
        boxes: &[(u32, u32, u32, u32)],
    ) -> RegionMetrics {
        let mut metrics = RegionMetrics::default();
        let mut seen = HashSet::new();
        for &(x0, y0, x1, y1) in boxes {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if !seen.insert((x, y)) {
                        continue;
                    }
                    let new_px = pixel_at(image, x, y);
                    let old_px = pixel_at(baseline, x, y);
                    let diff = new_px
                        .iter()
                        .zip(old_px.iter())
                        .map(|(a, b)| a.abs_diff(*b))
                        .max()
                        .unwrap_or(0);
                    metrics.pixels += 1;
                    if diff > 10 {
                        metrics.diff_pixels += 1;
                    }
                    metrics.total_abs_diff += diff as u64;
                    if !is_warm_skin_tone(new_px) {
                        metrics.non_skin_pixels += 1;
                    }
                }
            }
        }
        metrics
    }

    fn dump_probe_image(name: &str, image: &[u8]) {
        let Some(dir) = std::env::var_os("SOURCE_RS_EYE_PROBE_DUMP") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let _ = std::fs::create_dir_all(&dir);
        let mut ppm = format!("P6\n{PROBE_W} {PROBE_H}\n255\n").into_bytes();
        for px in image.chunks_exact(4) {
            ppm.extend_from_slice(&px[..3]);
        }
        let _ = std::fs::write(dir.join(format!("{name}.ppm")), ppm);
    }

    #[test]
    fn hl2_npc_eye_data_materials_and_fallback() {
        let Some(root) = hl2_root() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = AssetDb::open(&root).expect("open HL2 content");
        let eye_models: &[(&str, usize)] = &[
            ("models/humans/group01/male_01.mdl", 2),
            ("models/humans/group01/female_01.mdl", 2),
            ("models/humans/group02/male_01.mdl", 2),
            ("models/humans/group03/male_01.mdl", 2),
            ("models/humans/group03m/male_01.mdl", 2),
            ("models/gman.mdl", 2),
            ("models/gman_high.mdl", 2),
            ("models/breen.mdl", 2),
            ("models/alyx.mdl", 2),
            ("models/barney.mdl", 2),
            ("models/kleiner.mdl", 2),
            ("models/eli.mdl", 2),
            ("models/mossman.mdl", 2),
            ("models/odessa.mdl", 2),
            ("models/vortigaunt.mdl", 4),
            ("models/vortigaunt_slave.mdl", 4),
            ("models/ichthyosaur.mdl", 2),
        ];
        for &(path, expected_eyes) in eye_models {
            let (model, gpu) = load_model_and_gpu(&db, path);
            assert_eq!(
                model.eyeballs().len(),
                expected_eyes,
                "{path}: eyeball count"
            );
            let poses = model.eyeball_bind_poses();
            assert_eq!(poses.len(), expected_eyes, "{path}: bind pose count");
            assert!(
                poses.iter().all(Option::is_some),
                "{path}: invalid eyeball bind pose"
            );
            let eye_meshes = eye_mesh_indices(&gpu);
            assert_eq!(
                eye_meshes.len(),
                expected_eyes,
                "{path}: eye mesh count ({eye_meshes:?})"
            );
            for &mesh_idx in &eye_meshes {
                let mesh = &gpu.meshes[mesh_idx];
                let eye = mesh.eyeball.expect("eye metadata");
                assert!(
                    usize::from(eye.bone) < model.bones().len(),
                    "{path}: eye mesh {mesh_idx} bone {} out of range",
                    eye.bone
                );
                let mut centroid = Vec3::ZERO;
                for vertex in &mesh.vertices {
                    centroid += Vec3::from_array(vertex.position);
                }
                centroid /= mesh.vertices.len().max(1) as f32;
                let origin = Vec3::from_array(eye.origin);
                let dist = centroid.distance(origin);
                assert!(
                    dist.is_finite() && dist <= eye.radius.max(0.25) * 2.5 + 0.75,
                    "{path}: eye mesh {mesh_idx} centroid distance {dist} vs radius {}",
                    eye.radius
                );
                let mat_idx = *mesh
                    .material_by_skin
                    .first()
                    .expect("eye mesh material slot") as usize;
                let material = &gpu.materials[mat_idx];
                let iris = material.iris.as_ref().unwrap_or_else(|| {
                    panic!("{path}: eye material {} has no iris", material.name)
                });
                assert!(
                    material.texture.width > 1
                        && material.texture.height > 1
                        && !material.texture.rgba8.is_empty(),
                    "{path}: eye base texture {} not resolved ({}x{})",
                    material.texture.name,
                    material.texture.width,
                    material.texture.height
                );
                assert!(
                    iris.width > 1 && iris.height > 1 && !iris.rgba8.is_empty(),
                    "{path}: eye iris texture {} not resolved ({}x{})",
                    iris.name,
                    iris.width,
                    iris.height
                );
                assert!(
                    !material.texture.name.contains("#sclera") && !iris.name.contains("#iris"),
                    "{path}: eye textures fell back unexpectedly: {} / {}",
                    material.texture.name,
                    iris.name
                );
                let base_lower = material.texture.name.to_ascii_lowercase();
                let iris_lower = iris.name.to_ascii_lowercase();
                assert!(
                    base_lower.contains("eyeball") || base_lower.contains("vort"),
                    "{path}: unexpected eye base texture {}",
                    material.texture.name
                );
                assert!(
                    iris_lower.contains("pupil")
                        || iris_lower.contains("iris")
                        || iris_lower.contains("eye"),
                    "{path}: unexpected eye iris texture {}",
                    iris.name
                );
            }
        }

        // Shipped NPCs whose eyes are painted into their body/face sheet
        // (no mstudioeyeball_t or eye-mesh linkage) still resolve real sheet
        // textures, including platform-conditional VMTs.
        let sheet_models: &[(&str, &str)] = &[
            ("models/police.mdl", "metrocop_sheet"),
            ("models/combine_soldier.mdl", "combinesoldier"),
            ("models/combine_soldier_prisonguard.mdl", "combinesoldier"),
            ("models/zombie/classic.mdl", "zombie_classic_sheet"),
            ("models/zombie/fast.mdl", "fast_zombie_sheet"),
            ("models/zombie/poison.mdl", "poisonzombie_sheet"),
        ];
        for &(path, expected_sheet) in sheet_models {
            let (model, gpu) = load_model_and_gpu(&db, path);
            assert!(
                model.eyeballs().is_empty(),
                "{path}: unexpected eyeball records for painted-eye model"
            );
            assert!(
                eye_mesh_indices(&gpu).is_empty(),
                "{path}: unexpected eye-linked meshes"
            );
            assert!(
                gpu.meshes.iter().all(|mesh| mesh.eyeball.is_none()),
                "{path}: non-eye mesh has eyeball metadata"
            );
            assert!(
                gpu.materials.iter().all(|m| m.iris.is_none()),
                "{path}: non-eye material has iris overlay"
            );
            let sheet = gpu.materials.iter().find(|material| {
                let base = material.texture.name.to_ascii_lowercase();
                base.contains(expected_sheet)
            });
            let sheet = sheet.unwrap_or_else(|| {
                panic!(
                    "{path}: no material matching {expected_sheet} in {:?}",
                    gpu.materials
                        .iter()
                        .map(|m| m.name.as_str())
                        .collect::<Vec<_>>()
                )
            });
            assert!(
                sheet.texture.width > 1 && sheet.texture.height > 1,
                "{path}: sheet texture {} fell back to {}x{}",
                sheet.texture.name,
                sheet.texture.width,
                sheet.texture.height
            );
        }

        // Missing content (no AssetDb): eyeball-linked materials get the
        // procedural sclera + iris fallback instead of opaque gray/black.
        let (citizen, _) = load_model_and_gpu(&db, "models/humans/group01/male_01.mdl");
        let fallback = build_skinned_model(&citizen, None);
        let eye_meshes = eye_mesh_indices(&fallback);
        assert_eq!(eye_meshes.len(), 2);
        for mesh_idx in eye_meshes {
            let mesh = &fallback.meshes[mesh_idx];
            assert!(mesh.eyeball.is_some());
            let mat_idx = *mesh.material_by_skin.first().expect("material slot") as usize;
            let material = &fallback.materials[mat_idx];
            assert!(
                material.texture.name.contains("#sclera"),
                "fallback eye base should be procedural sclera, got {}",
                material.texture.name
            );
            assert!(
                material
                    .texture
                    .rgba8
                    .chunks_exact(4)
                    .any(|p| { p[3] == 255 && p[0] > 150 && p[1] > 140 && p[2] > 130 }),
                "procedural sclera fallback should be light/opaque"
            );
            let iris = material.iris.as_ref().expect("procedural iris fallback");
            assert!(iris.name.contains("#iris"));
            assert!(
                iris.rgba8.chunks_exact(4).any(|p| p[3] == 0),
                "procedural iris should be transparent outside the disc"
            );
            assert!(
                iris.rgba8
                    .chunks_exact(4)
                    .any(|p| p[3] == 255 && p[2] > p[0]),
                "procedural iris should have a blue-ish colored disc"
            );
        }
    }

    #[test]
    fn hl2_npc_eye_closeup_render_probe() {
        let Some(root) = hl2_root() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = AssetDb::open(&root).expect("open HL2 content");
        let mut renderer = match engine_render::Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(engine_render::RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(error) => panic!("headless renderer creation failed: {error}"),
        };
        let eye_models: &[(&str, &str)] = &[
            ("models/humans/group01/male_01.mdl", "citizen_male01"),
            ("models/gman.mdl", "gman"),
            ("models/vortigaunt.mdl", "vortigaunt"),
            ("models/breen.mdl", "breen"),
        ];
        for &(path, label) in eye_models {
            let (model, gpu) = load_model_and_gpu(&db, path);
            let anim = AnimInstance::new(Arc::new(model));
            let bones = anim.skinning_matrices().to_vec();
            let bodygroups: &[u8] = &[];
            let camera = eye_closeup_camera(&gpu, &bones, Mat4::IDENTITY, bodygroups)
                .unwrap_or_else(|| panic!("{path}: no eye meshes for close-up"));
            let boxes = eye_screen_boxes(&gpu, &bones, Mat4::IDENTITY, bodygroups, &camera);
            assert!(!boxes.is_empty(), "{path}: no projected eye boxes");
            let image = render_skinned_closeup(
                &mut renderer,
                gpu.clone(),
                &bones,
                Mat4::IDENTITY,
                bodygroups,
                0,
                &camera,
            );
            dump_probe_image(label, &image);
            let mut baseline_gpu = gpu.clone();
            for material in &mut baseline_gpu.materials {
                material.iris = None;
            }
            for mesh in &mut baseline_gpu.meshes {
                mesh.eyeball = None;
            }
            let baseline = render_skinned_closeup(
                &mut renderer,
                baseline_gpu,
                &bones,
                Mat4::IDENTITY,
                bodygroups,
                0,
                &camera,
            );
            dump_probe_image(&format!("{label}_baseline"), &baseline);
            let metrics = region_metrics(&image, &baseline, &boxes);
            println!("{path}: eye region metrics {metrics:?}");
            assert!(
                metrics.diff_pixels >= 8,
                "{path}: iris overlay did not change the eye region ({metrics:?})"
            );
            assert!(
                metrics.non_skin_pixels >= 4,
                "{path}: expected non-skin-tone eye pixels in close-up ({metrics:?})"
            );
        }

        // Painted-eye NPC models (no eyeball lump): close-up still shows
        // resolved sheets rather than flat placeholder/fallback colors.
        let painted_models: &[(&str, &str)] = &[
            ("models/police.mdl", "police"),
            ("models/combine_soldier.mdl", "combine_soldier"),
            ("models/zombie/classic.mdl", "zombie_classic"),
        ];
        for &(path, label) in painted_models {
            let (model, gpu) = load_model_and_gpu(&db, path);
            let anim = AnimInstance::new(Arc::new(model));
            let bones = anim.skinning_matrices().to_vec();
            let bodygroups: &[u8] = &[];
            let camera = model_head_closeup_camera(&gpu, Mat4::IDENTITY, bodygroups);
            let image = render_skinned_closeup(
                &mut renderer,
                gpu.clone(),
                &bones,
                Mat4::IDENTITY,
                bodygroups,
                0,
                &camera,
            );
            dump_probe_image(label, &image);
            let center_box = vec![(
                PROBE_W / 2 - PROBE_W / 5,
                PROBE_H / 2 - PROBE_H / 5,
                PROBE_W / 2 + PROBE_W / 5,
                PROBE_H / 2 + PROBE_H / 5,
            )];
            let flat = render_skinned_closeup(
                &mut renderer,
                SkinnedModelData {
                    name: format!("{label}_flat_compare"),
                    materials: vec![],
                    meshes: vec![],
                    num_skins: 1,
                },
                &bones,
                Mat4::IDENTITY,
                bodygroups,
                0,
                &camera,
            );
            let metrics = region_metrics(&image, &flat, &center_box);
            println!("{path}: face region metrics {metrics:?}");
            assert!(
                metrics.diff_pixels > 20,
                "{path}: close-up face is flat/untextured ({metrics:?})"
            );
        }
    }

    #[test]
    fn hl2_live_npc_eye_draws_and_pose_closeup() {
        let Some(root) = hl2_root() else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let db = AssetDb::open(&root).expect("open HL2 content");
        let mut renderer = match engine_render::Renderer::new_headless() {
            Ok(renderer) => renderer,
            Err(engine_render::RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                return;
            }
            Err(error) => panic!("headless renderer creation failed: {error}"),
        };
        let map = "d1_trainstation_01";
        let bytes = db
            .map_bytes(map)
            .unwrap_or_else(|e| panic!("{map} map bytes: {e}"));
        let mut gameplay = crate::gameplay::Gameplay::new_with_options(
            &bytes,
            Some(&db),
            map,
            crate::gameplay::GameplayOptions { skip_intro: true },
        )
        .unwrap_or_else(|e| panic!("{map}: gameplay: {e}"));
        let far = Vec3::new(100000.0, 100000.0, 100000.0);
        let hull = engine_core::collision::Hull {
            mins: Vec3::new(-16.0, -16.0, 0.0),
            maxs: Vec3::new(16.0, 16.0, 72.0),
        };
        let view = crate::gameplay::PlayerView {
            position: far,
            velocity: Vec3::ZERO,
            eye: far + Vec3::Z * 64.0,
            hull,
        };
        let collision = engine_world::CollisionWorld::empty();
        for _ in 0..6 {
            gameplay.step(1.0 / 60.0, view, &collision);
        }
        let mut saw_citizen_or_vort = false;
        let mut metrocop_real_sheet = false;
        let mut metrics_out = None;
        gameplay.with_render_frames(true, |_model_frame, skinned_frame| {
            let mut eye_model_idx = None;
            for (model_idx, model) in skinned_frame.models.iter().enumerate() {
                let has_eye = model.meshes.iter().any(|m| m.eyeball.is_some());
                if has_eye {
                    saw_citizen_or_vort = true;
                    assert!(
                        model
                            .materials
                            .iter()
                            .any(|m| m.iris.is_some() && m.texture.width > 1),
                        "{map}: live eye model {} missing resolved iris/base",
                        model.name
                    );
                    eye_model_idx.get_or_insert(model_idx);
                }
                if model.name.contains("police")
                    && model.materials.iter().any(|m| {
                        m.texture
                            .name
                            .to_ascii_lowercase()
                            .contains("metrocop_sheet")
                            && m.texture.width > 1
                    })
                {
                    metrocop_real_sheet = true;
                }
            }
            let Some(model_idx) = eye_model_idx else {
                return;
            };
            let Some(draw) = skinned_frame
                .draws
                .iter()
                .find(|draw| draw.model == model_idx)
            else {
                return;
            };
            let model = &skinned_frame.models[model_idx];
            let camera = eye_closeup_camera(
                model,
                draw.bone_matrices,
                draw.model_matrix,
                draw.bodygroups,
            )
            .expect("live eye model close-up camera");
            let boxes = eye_screen_boxes(
                model,
                draw.bone_matrices,
                draw.model_matrix,
                draw.bodygroups,
                &camera,
            );
            let live_models = [model.clone()];
            let live_draw = SkinnedDraw {
                model: 0,
                skin: draw.skin,
                bodygroups: draw.bodygroups,
                bone_matrices: draw.bone_matrices,
                model_matrix: draw.model_matrix,
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint: draw.tint,
                sun_scale: draw.sun_scale,
                fog: false,
            };
            let live_draws = [live_draw];
            let live_frame = SkinnedFrame {
                models: &live_models,
                draws: &live_draws,
            };
            let image = renderer
                .render_rgba_with_scene(
                    &RenderScene::default(),
                    &camera,
                    PROBE_W,
                    PROBE_H,
                    &engine_render::particles::ParticleFrame::default(),
                    &live_frame,
                    None,
                )
                .expect("live NPC eye render");
            dump_probe_image("live_trainstation_eye", &image);
            let mut baseline_model = model.clone();
            for material in &mut baseline_model.materials {
                material.iris = None;
            }
            for mesh in &mut baseline_model.meshes {
                mesh.eyeball = None;
            }
            let baseline_models = [baseline_model];
            let baseline_frame = SkinnedFrame {
                models: &baseline_models,
                draws: &live_draws,
            };
            let baseline = renderer
                .render_rgba_with_scene(
                    &RenderScene::default(),
                    &camera,
                    PROBE_W,
                    PROBE_H,
                    &engine_render::particles::ParticleFrame::default(),
                    &baseline_frame,
                    None,
                )
                .expect("live NPC eye baseline render");
            let metrics = region_metrics(&image, &baseline, &boxes);
            metrics_out = Some((model.name.clone(), metrics));
        });
        assert!(
            saw_citizen_or_vort,
            "{map}: expected a live citizen/vortigaunt eye model"
        );
        assert!(
            metrocop_real_sheet,
            "{map}: metropolice sheet material should resolve on live NPC draws"
        );
        let (name, metrics) = metrics_out.expect("live eye close-up metrics");
        println!("live trainstation_01 eye model {name}: {metrics:?}");
        assert!(
            metrics.pixels > 0,
            "live eye close-up projection produced no eye pixels"
        );
        assert!(
            metrics.diff_pixels >= 3,
            "live NPC iris overlay did not change eye region ({metrics:?})"
        );
        assert!(
            metrics.non_skin_pixels >= 1,
            "live NPC close-up lacks non-skin-tone eye pixels ({metrics:?})"
        );

        // d1_town_01 zombies have painted eyes on their body sheet (no
        // eyeball lump/eye mesh): live draws must use a real resolved sheet.
        let town = "d1_town_01";
        let town_bytes = db
            .map_bytes(town)
            .unwrap_or_else(|e| panic!("{town} map bytes: {e}"));
        let mut town_gameplay = crate::gameplay::Gameplay::new_with_options(
            &town_bytes,
            Some(&db),
            town,
            crate::gameplay::GameplayOptions { skip_intro: true },
        )
        .unwrap_or_else(|e| panic!("{town}: gameplay: {e}"));
        let (zombie_models, real_zombie_sheet) =
            town_gameplay.with_render_frames(true, |_, frame| {
                let mut zombie_models = 0usize;
                let mut real_sheet = false;
                for model in frame.models {
                    let has_zombie_sheet = model.materials.iter().any(|material| {
                        let base = material.texture.name.to_ascii_lowercase();
                        base.contains("zombie") && base.contains("sheet")
                    });
                    if has_zombie_sheet {
                        zombie_models += 1;
                        if model.materials.iter().any(|material| {
                            let base = material.texture.name.to_ascii_lowercase();
                            base.contains("zombie")
                                && base.contains("sheet")
                                && material.texture.width > 1
                                && material.texture.height > 1
                        }) && model.meshes.iter().all(|mesh| mesh.eyeball.is_none())
                        {
                            real_sheet = true;
                        }
                    }
                }
                (zombie_models, real_sheet)
            });
        assert!(
            zombie_models > 0 && real_zombie_sheet,
            "{town}: live zombie draws should use resolved painted sheet textures"
        );
    }
}
