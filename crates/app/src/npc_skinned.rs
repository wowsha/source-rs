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
//! is actually present. Dead ragdolled NPCs keep rendering their physics
//! ragdoll proxies; other dead NPCs hold a skinned death pose (or frozen
//! fallback pose) with darkened tint.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use engine_ai::{Npc, NpcActivity, NpcClass, NpcState, config_for};
use engine_anim::{AnimInstance, StudioModel, normalize_asset_path};
use engine_assets::AssetDb;
use engine_core::ids::EntityId;
use engine_render::skinned::{SkinnedDraw, SkinnedModelData, SkinnedPass};
use glam::{Mat4, Vec3};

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

#[cfg(test)]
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
    states: HashMap<EntityId, NpcSkinState>,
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

    /// Load/cache an NPC model path from the content database. Returns
    /// `true` when the path has a cached GPU skinned model after the call.
    /// Failures are cached so repeated NPCs of a missing model only log once.
    pub fn ensure_model_from_db(&mut self, db: &AssetDb, model_path: &str) -> bool {
        let key = npc_model_cache_key(model_path);
        if let Some(cached) = self.model_indices.get(&key) {
            return cached.is_some();
        }
        let model = match load_studio_model(db, &key) {
            Ok(model) => model,
            Err(error) => {
                eprintln!(
                    "[npc-skinned] model {key} unavailable ({error}); keeping static/placeholder fallback"
                );
                self.model_indices.insert(key, None);
                return false;
            }
        };
        let mut missing_textures = 0usize;
        let mut gpu = build_skinned_model_logged(&model, Some(db), |_name| {
            missing_textures += 1;
        });
        if gpu.meshes.is_empty() {
            eprintln!(
                "[npc-skinned] model {key} produced no skinned meshes; keeping static/placeholder fallback"
            );
            self.model_indices.insert(key, None);
            return false;
        }
        // Include the normalized path in the renderer cache signature so two
        // paths with identical internal MDL names still cache independently.
        gpu.name = format!("npc:{key}:{}", gpu.name);
        let stats = model.stats.clone();
        let materials = gpu.materials.len();
        let meshes = gpu.meshes.len();
        let model = Arc::new(model);
        let index = self.models.len();
        self.models.push(gpu);
        self.studio_models.push(Some(model));
        self.model_bind_skinning.push(None);
        self.model_indices.insert(key.clone(), Some(index));
        eprintln!(
            "[npc-skinned] loaded {key}: bones={} seqs={} anims={} meshes={meshes} materials={materials} missing_tex={missing_textures} bad_tracks={}",
            stats.num_bones, stats.num_sequences, stats.num_animations, stats.bad_tracks
        );
        true
    }

    /// Load/cache a shipped weapon world model used by NPC hand attachments.
    /// Failures are cached so repeated carriers only log once and fall back to
    /// drawing the NPC without a held weapon.
    pub(crate) fn ensure_weapon_model_from_db(
        &mut self,
        db: &AssetDb,
        kind: HeldWeaponKind,
    ) -> bool {
        let key = npc_model_cache_key(kind.model_path());
        if let Some(cached) = self.weapon_model_indices.get(&key) {
            return cached.is_some();
        }
        let model = match load_studio_model(db, &key) {
            Ok(model) => model,
            Err(error) => {
                eprintln!(
                    "[npc-skinned] held weapon model {key} unavailable ({error}); skipping attachment"
                );
                self.weapon_model_indices.insert(key, None);
                return false;
            }
        };
        let mut missing_textures = 0usize;
        let mut gpu = build_skinned_model_logged(&model, Some(db), |_name| {
            missing_textures += 1;
        });
        if gpu.meshes.is_empty() {
            eprintln!(
                "[npc-skinned] held weapon model {key} produced no skinned meshes; skipping attachment"
            );
            self.weapon_model_indices.insert(key, None);
            return false;
        }
        gpu.name = format!("weapon:{key}:{}", gpu.name);
        let bind = AnimInstance::new(Arc::new(model))
            .skinning_matrices()
            .to_vec();
        let index = self.models.len();
        let meshes = gpu.meshes.len();
        self.models.push(gpu);
        self.studio_models.push(None);
        self.model_bind_skinning.push(Some(bind));
        self.weapon_model_indices.insert(key.clone(), Some(index));
        eprintln!(
            "[npc-skinned] loaded held weapon {key}: bones={} meshes={meshes} missing_tex={missing_textures}",
            self.model_bind_skinning[index].as_ref().map_or(0, Vec::len)
        );
        true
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
            if self.states.contains_key(&npc.id) {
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
    /// ragdolled NPCs continue to render through the physics ragdoll proxies.
    pub fn will_draw(&self, npc: &Npc, ragdolled: &HashSet<EntityId>) -> bool {
        self.states.contains_key(&npc.id) && !(!npc.alive && ragdolled.contains(&npc.id))
    }

    /// Build world-pass skinned draws for all NPCs with cached models, in
    /// deterministic NPC order. Bone matrices and bodygroup slices borrow
    /// from this runtime's stable state storage.
    pub fn build_draws<'a>(
        &'a self,
        npcs: &[Npc],
        ragdolled: &HashSet<EntityId>,
    ) -> Vec<SkinnedDraw<'a>> {
        let mut draws = Vec::with_capacity(npcs.len() * 2);
        for npc in npcs {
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
