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

fn npc_model_matrix(position: Vec3, yaw_deg: f32) -> Mat4 {
    let position = if position.is_finite() {
        position
    } else {
        Vec3::ZERO
    };
    let yaw = if yaw_deg.is_finite() { yaw_deg } else { 0.0 };
    Mat4::from_translation(position) * Mat4::from_rotation_z(yaw.to_radians())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NpcOneShot {
    Pain,
}

struct NpcSkinState {
    model_index: usize,
    skin: u32,
    bodygroups: Vec<u8>,
    anim: AnimInstance,
    last_selection: Option<(NpcActivity, NpcState)>,
    one_shot: Option<NpcOneShot>,
    pain_pending: bool,
    dead_sequence_applied: bool,
    has_deploy_sequence: bool,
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
    let selection = (activity, npc.state);
    let pain_active = state.one_shot.is_some();
    if state.last_selection != Some(selection) {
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
    models: Vec<SkinnedModelData>,
    studio_models: Vec<Option<Arc<StudioModel>>>,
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
        self.model_indices.insert(key.clone(), Some(index));
        eprintln!(
            "[npc-skinned] loaded {key}: bones={} seqs={} anims={} meshes={meshes} materials={materials} missing_tex={missing_textures} bad_tracks={}",
            stats.num_bones, stats.num_sequences, stats.num_animations, stats.bad_tracks
        );
        true
    }

    /// Create per-NPC animation states for any newly spawned NPCs whose
    /// model path is already cached (existing states keep their playback).
    pub fn sync_npcs(
        &mut self,
        npcs: &[Npc],
        skins: &HashMap<EntityId, u32>,
        bodygroups: &HashMap<EntityId, Vec<u8>>,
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
            let has_deploy_sequence = config_for(npc.class).deploys
                && select_sequence(studio.as_ref(), npc.class, NpcActivity::Deploy, npc.state)
                    .is_some();
            let mut state = NpcSkinState {
                model_index,
                skin,
                bodygroups,
                anim: AnimInstance::new(Arc::clone(&studio)),
                last_selection: None,
                one_shot: None,
                pain_pending: false,
                dead_sequence_applied: false,
                has_deploy_sequence,
            };
            if !npc.alive {
                apply_dead_pose(&mut state, studio.as_ref(), npc.class);
                state.dead_sequence_applied = true;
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
                state.last_selection = Some((activity, npc.state));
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
        let mut draws = Vec::with_capacity(npcs.len());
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
            draws.push(SkinnedDraw {
                model: state.model_index,
                skin: state.skin,
                bodygroups: state.bodygroups.as_slice(),
                bone_matrices: state.anim.skinning_matrices(),
                model_matrix: npc_model_matrix(npc.position, npc.yaw),
                clip_from_model: None,
                pass: SkinnedPass::World,
                tint,
                sun_scale: NPC_WORLD_SUN_SCALE,
                fog: true,
            });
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
        self.model_indices.insert(key, Some(index));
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
