//! Story / map-logic runtime for Source 1 / HL2 maps.
//!
//! Owns the runtime state machines that sit on top of [`engine_entities`]'s
//! core logic and mover classes:
//!
//! * scripted sequences / scenes: `scripted_sequence`,
//!   `logic_choreographed_scene`, `scripted_sentence`, `scripted_target`,
//!   `ai_script_goal`, `point_viewcontrol`
//! * screen / environment hooks: `env_fade`, `env_shake`, `env_flash`,
//!   `env_tonemap_controller`, `color_correction`
//! * dialogue / audio hooks: `env_speaker`, `ambient_generic`, `env_message`,
//!   `game_text`
//! * logic extras: `logic_branch`, `logic_compare`,
//!   `logic_measure_movement`, `logic_proximity`, `math_remap`,
//!   `logic_playmovie`, `point_template`, `env_entity_maker`,
//!   `point_clientcommand`, `point_servercommand`, `game_end`
//! * campaign: `env_credits` (`RollCredits`/`RollOutroCredits` roll timer
//!   -> `OnCreditsDone`)
//! * triggers: `trigger_look`, `trigger_gravity`, `trigger_physics_trap`,
//!   `trigger_remove`, `trigger_teleport`, `trigger_auto`
//! * brush state: `func_brush` (enable/disable/toggle events)
//!
//! The runtime is headless and deterministic. The host (app) forwards
//! [`StoryOutput`]s back into [`engine_entities::EntitySystem`] and drains
//! [`StoryEvent`]s for HUD/log/audio/player/camera side effects.

#![allow(dead_code)]

use std::collections::{BTreeMap, HashSet};

use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_entities::{Entity, EntitySystem, Obb, PLAYER_ENTITY, template_entity_names};
use glam::Vec3;

use crate::campaign::{
    CREDITS_OBJECTIVE, Chapter, chapter_for_map, chapter_title_from_message, is_credits_map,
};
use crate::dialogue::{
    DEFAULT_SENTENCE_DELAY, DialogueLine, DialogueQueue, default_caption, estimate_duration,
    speaker_label,
};

/// Story classes implemented by this runtime (in addition to
/// `engine-entities`'s core logic/mover/trigger classes).
pub const STORY_CLASSES: &[&str] = &[
    "scripted_sequence",
    "scripted_sentence",
    "scripted_target",
    "ai_script_goal",
    "point_viewcontrol",
    "logic_choreographed_scene",
    "env_fade",
    "env_shake",
    "env_flash",
    "env_tonemap_controller",
    "color_correction",
    "env_speaker",
    "ambient_generic",
    "env_message",
    "game_text",
    "logic_branch",
    "logic_compare",
    "logic_measure_movement",
    "logic_proximity",
    "math_remap",
    "logic_playmovie",
    "point_template",
    "env_entity_maker",
    "point_clientcommand",
    "point_servercommand",
    "game_end",
    "env_credits",
    "trigger_look",
    "trigger_gravity",
    "trigger_physics_trap",
    "trigger_remove",
    "trigger_teleport",
    "trigger_auto",
    "func_brush",
];

/// Deterministic duration of an `env_credits` roll before `OnCreditsDone`
/// fires (seconds). The shipped maps start the roll from a relay; the app
/// transitions to the credits map on the output.
pub const ENV_CREDITS_ROLL_SECS: f32 = 5.0;

/// Whether `classname` is handled by [`StoryRuntime`].
pub fn is_story_class(classname: &str) -> bool {
    let lower = classname.trim().to_ascii_lowercase();
    STORY_CLASSES.contains(&lower.as_str())
}

/// Player sample passed into story ticks.
#[derive(Debug, Clone, Copy)]
pub struct StoryPlayer {
    pub position: Vec3,
    pub eye: Vec3,
    /// Look direction (unit) used by `trigger_look`.
    pub forward: Vec3,
    pub hull: Hull,
}

/// Live NPC sample passed into story ticks.
#[derive(Debug, Clone, Copy)]
pub struct StoryNpc {
    pub id: EntityId,
    pub position: Vec3,
    pub hull: Hull,
    pub alive: bool,
}

/// Per-tick world context for the story runtime.
#[derive(Debug, Clone, Copy, Default)]
pub struct StoryTickContext<'a> {
    pub player: Option<StoryPlayer>,
    pub npcs: &'a [StoryNpc],
}

/// Concrete template-spawn request emitted by `point_template` /
/// `env_entity_maker` inputs. The host forwards it to
/// `EntitySystem::spawn_template_from` so template source entities are cloned
/// into the live entity world. `origin` / `angles` are the relocation anchor:
/// the referenced `point_template` origin/angles map onto them.
#[derive(Debug, Clone, PartialEq)]
pub struct TemplateSpawnRequest {
    /// The entity that received the spawn input (point_template or maker).
    pub caller: EntityId,
    /// The `point_template` whose template slots should be cloned.
    pub template_entity: Option<EntityId>,
    /// Template slot names (may include trailing `*` wildcard patterns).
    pub templates: Vec<String>,
    /// Relocation target origin for the point_template origin.
    pub origin: Vec3,
    /// Relocation target angles for the point_template angles.
    pub angles: [f32; 3],
    pub activator: EntityId,
    /// True when spawned through an `env_entity_maker` input.
    pub by_maker: bool,
}

/// Output request queued by the story runtime; the host forwards it to
/// `EntitySystem::fire_output` (or `fire_output_with_param`).
#[derive(Debug, Clone, PartialEq)]
pub struct StoryOutput {
    pub caller: EntityId,
    pub output: String,
    pub param: Option<String>,
    pub activator: EntityId,
}

/// Active sequence / scene camera override (`point_viewcontrol`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraOverride {
    pub entity: EntityId,
    pub eye: Vec3,
    pub forward: Vec3,
    pub fov_deg: f32,
}

/// Tonemap controller values (`env_tonemap_controller`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TonemapState {
    pub auto_exposure_min: Option<f32>,
    pub auto_exposure_max: Option<f32>,
    pub bloom_scale: Option<f32>,
    pub tonemap_rate: Option<f32>,
    pub percent_target: Option<f32>,
    pub exposure: Option<f32>,
}

/// Sequence phase reported through [`StoryEvent::NpcSequence`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequencePhase {
    Start,
    Move,
    End,
    Cancelled,
}

/// Scene phase reported through [`StoryEvent::Scene`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScenePhase {
    Start,
    Completed,
    Cancelled,
    Paused,
    Resumed,
}

/// Events emitted by the story runtime. The host drains them with
/// [`StoryRuntime::drain_events`].
#[derive(Debug, Clone, PartialEq)]
pub enum StoryEvent {
    /// A dialogue line started (voice/sound hook + subtitle).
    Dialogue {
        speaker: String,
        text: String,
        subtitle: String,
        sound: Option<String>,
        duration: f32,
        entity: Option<EntityId>,
        concept: Option<String>,
        origin: Vec3,
    },
    /// Subtitle line shown on the HUD.
    Subtitle {
        speaker: String,
        text: String,
        duration: f32,
    },
    /// Current subtitle expired.
    SubtitleCleared,
    /// Audio hook: play a sound (weapon/ambient/speaker/dialogue).
    Sound {
        name: String,
        entity: Option<EntityId>,
        origin: Vec3,
        volume: f32,
        looping: bool,
    },
    /// Audio hook: stop a looping sound.
    SoundStop {
        name: String,
        entity: Option<EntityId>,
    },
    /// Player movement / look / combat lock changed.
    PlayerControlLock { locked: bool },
    /// `point_viewcontrol` camera override activated/deactivated.
    CameraOverride {
        active: bool,
        entity: EntityId,
        eye: Vec3,
        forward: Vec3,
        fov_deg: f32,
    },
    /// `trigger_teleport` requests moving the player.
    TeleportPlayer {
        entity: EntityId,
        target: String,
        destination: Vec3,
        yaw_deg: f32,
        pitch_deg: f32,
        preserve_velocity: bool,
    },
    /// `scripted_sequence` actor animation/pose hook for engine-anim/AI.
    ///
    /// `waiting` is true while the actor is playing the pre-action idle
    /// (`idle`, or `ACT_IDLE`) before `BeginSequence` (or after
    /// `MoveToPosition`). `post_idle`/`loop_post_idle` describe the pose the
    /// actor should hold once the action finishes.
    NpcSequence {
        entity: EntityId,
        sequence_entity: EntityId,
        actor_name: String,
        action: String,
        idle: Option<String>,
        post_idle: Option<String>,
        waiting: bool,
        loop_action: bool,
        loop_post_idle: bool,
        move_to: i32,
        phase: SequencePhase,
        origin: Option<Vec3>,
        angles: Option<[f32; 3]>,
        duration: f32,
    },
    /// `logic_choreographed_scene` start/stop hook for engine-anim/AI.
    Scene {
        entity: EntityId,
        scene_file: String,
        phase: ScenePhase,
        actors: Vec<String>,
        duration: f32,
    },
    /// `logic_choreographed_scene` trigger fired (OnTriggerN).
    SceneTrigger { entity: EntityId, index: u32 },
    /// `logic_measure_movement` / scripted moves target entity.
    MoveEntity {
        entity: EntityId,
        origin: Vec3,
        angles: [f32; 3],
    },
    /// `ai_script_goal` completion.
    AiGoal {
        entity: EntityId,
        goal: String,
        achieved: bool,
    },
    /// `env_fade` started.
    Fade {
        duration: f32,
        hold: f32,
        from_alpha: f32,
        to_alpha: f32,
        color: [f32; 3],
        fade_from: bool,
    },
    /// `env_fade` alpha set directly.
    FadeAlpha { alpha: f32 },
    /// `env_shake` started.
    Shake {
        entity: EntityId,
        amplitude: f32,
        duration: f32,
        frequency: f32,
        radius: f32,
    },
    /// `env_flash` started.
    Flash {
        entity: EntityId,
        color: [f32; 3],
        alpha: f32,
        duration: f32,
    },
    /// `env_tonemap_controller` value changed.
    Tonemap { state: TonemapState },
    /// `color_correction` LUT state changed (LUT rendering later).
    ColorCorrection {
        entity: EntityId,
        filename: String,
        enabled: bool,
        weight: f32,
        fade_duration: f32,
    },
    /// Chapter title card (`env_message CHAPTER<n>_TITLE` / map load).
    ChapterTitle {
        index: u32,
        title: String,
        objective: String,
    },
    /// `game_text` HUD text.
    GameText {
        entity: EntityId,
        text: String,
        channel: i32,
        duration: f32,
    },
    /// `env_message` announcement.
    EnvMessage {
        entity: EntityId,
        message: String,
        caption: String,
    },
    /// `point_clientcommand` command.
    ClientCommand { entity: EntityId, command: String },
    /// `point_servercommand` command.
    ServerCommand { entity: EntityId, command: String },
    /// `logic_playmovie` stub hook.
    PlayMovie { entity: EntityId, movie: String },
    /// `point_template` / `env_entity_maker` spawn request.
    TemplateSpawn {
        entity: EntityId,
        templates: Vec<String>,
        origin: Vec3,
        angles: [f32; 3],
    },
    /// `trigger_gravity` changed the player's gravity scale.
    Gravity {
        entity: EntityId,
        scale: f32,
        inside: bool,
    },
    /// `trigger_physics_trap` volume touched (physics runtime hook).
    PhysicsTrap {
        entity: EntityId,
        center: Vec3,
        half_extents: Vec3,
        dissolve_type: i32,
    },
    /// `trigger_remove` wants entities inside the volume removed.
    RemoveEntities {
        entity: EntityId,
        center: Vec3,
        half_extents: Vec3,
    },
    /// `func_brush` enabled/disabled.
    BrushState {
        entity: EntityId,
        enabled: bool,
        solid: bool,
    },
    /// `logic_proximity` found/lost target.
    Proximity { entity: EntityId, inside: bool },
    /// `game_end` / ending.
    GameEnd { entity: EntityId },
    /// Credits map entered.
    Credits { entity: EntityId },
    /// Objective string changed (chapter / ending).
    ObjectiveChanged { objective: String },
}

#[derive(Debug, Clone)]
struct ScheduledOutput {
    due: f32,
    output: StoryOutput,
}

// ---- Per-class state -------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
enum SeqPhase {
    Idle,
    Playing,
}

#[derive(Debug, Clone)]
struct SequenceState {
    actor_name: String,
    action: String,
    idle: Option<String>,
    post_idle: Option<String>,
    entity_origin: Vec3,
    entity_angles: [f32; 3],
    move_to: i32,
    radius: f32,
    duration: f32,
    lock_player: bool,
    phase: SeqPhase,
    elapsed: f32,
    actor: Option<EntityId>,
    killed: bool,
    started_count: u32,
    completed_count: u32,
    cancelled_count: u32,
    // Source scripted_sequence spawnflags / keyvalues.
    start_on_spawn: bool,
    wait_for_begin: bool,
    post_idle_active: bool,
    loop_action: bool,
    loop_post_idle: bool,
    no_interrupt: bool,
    override_state: bool,
    priority: bool,
    dont_teleport: bool,
    repeatable: bool,
}

#[derive(Debug, Clone)]
struct SentenceState {
    speaker_name: String,
    target_name: String,
    sentence: Option<String>,
    sound: Option<String>,
    caption: Option<String>,
    delay: f32,
    duration: f32,
    exception: Option<String>,
    fired_count: u32,
    killed: bool,
}

#[derive(Debug, Clone)]
struct ScriptedTargetState {
    enabled: bool,
    target: String,
    found: bool,
}

#[derive(Debug, Clone)]
struct AiGoalState {
    goal: String,
    active: bool,
    elapsed: f32,
    duration: f32,
    achieved: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct ViewControlState {
    target_name: String,
    attachment: String,
    wait: f32,
    speed: f32,
    fov_deg: f32,
    elapsed: f32,
    active: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct EnvFadeState {
    duration: f32,
    hold: f32,
    amount: f32,
    color: [f32; 3],
    spawn_flags: u32,
}

#[derive(Debug, Clone)]
struct EnvShakeState {
    amplitude: f32,
    duration: f32,
    frequency: f32,
    radius: f32,
    active: bool,
}

#[derive(Debug, Clone)]
struct EnvFlashState {
    duration: f32,
    amount: f32,
    color: [f32; 3],
}

#[derive(Debug, Clone)]
struct TonemapControllerState {
    entity_has_values: bool,
}

#[derive(Debug, Clone)]
struct ColorCorrectionEntry {
    filename: String,
    enabled: bool,
    weight: f32,
    target_weight: f32,
    max_weight: f32,
    min_weight: f32,
    fade_in: f32,
    fade_out: f32,
    fade_duration: f32,
}

#[derive(Debug, Clone)]
struct SpeakerState {
    enabled: bool,
    concept: String,
    rule_script: String,
    delay_min: f32,
    delay_max: f32,
    next_in: f32,
    speaker_name: String,
    killed: bool,
    spoke_count: u32,
    rng: u64,
}

#[derive(Debug, Clone)]
struct AmbientGenericState {
    message: String,
    radius: f32,
    pitch: f32,
    volume: f32,
    playing: bool,
    looping: bool,
    start_silent: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct EnvMessageState {
    message: String,
    volume: f32,
}

#[derive(Debug, Clone)]
struct GameTextState {
    message: String,
    hold_time: f32,
    channel: i32,
    x: f32,
    y: f32,
    color: [f32; 3],
}

#[derive(Debug, Clone)]
struct SceneState {
    scene_file: String,
    actors: Vec<String>,
    busy_actor: bool,
    active: bool,
    paused: bool,
    elapsed: f32,
    duration: f32,
    killed: bool,
    started_count: u32,
    completed_count: u32,
}

#[derive(Debug, Clone)]
struct LogicBranchState {
    value: f32,
    enabled: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct LogicCompareState {
    value: f32,
    compare_value: f32,
    enabled: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct MeasureState {
    measure_target: String,
    measure_reference: String,
    target_reference: String,
    target: String,
    scale: f32,
    enabled: bool,
    last_origin: Option<Vec3>,
    last_angles: [f32; 3],
}

#[derive(Debug, Clone)]
struct ProximityState {
    enabled: bool,
    radius: f32,
    target_name: Option<String>,
    center: Vec3,
    inside: bool,
    killed: bool,
}

#[derive(Debug, Clone)]
struct MathRemapState {
    in1: f32,
    in2: f32,
    out1: f32,
    out2: f32,
    clamp: bool,
    last_output: Option<f32>,
}

#[derive(Debug, Clone)]
struct PlayMovieState {
    movie: String,
}

#[derive(Debug, Clone)]
struct PointTemplateState {
    names: Vec<String>,
    spawn_flags: u32,
    spawn_count: u32,
    killed: bool,
}

#[derive(Debug, Clone)]
struct EntityMakerState {
    template: String,
    spawn_count: u32,
    killed: bool,
}

#[derive(Debug, Clone)]
struct EnvCreditsState {
    rolling: bool,
    elapsed: f32,
    duration: f32,
    fired: bool,
    killed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoryTriggerKind {
    Look,
    Gravity,
    PhysicsTrap,
    Remove,
    Teleport,
    Auto,
}

#[derive(Debug, Clone)]
struct StoryTriggerState {
    kind: StoryTriggerKind,
    enabled: bool,
    fired_once: bool,
    fired_count: u32,
    killed: bool,
    volume: Option<Obb>,
    wait: f32,
    next_refire: f32,
    // look
    look_target: String,
    look_time: f32,
    field_of_view: f32,
    timeout: Option<f32>,
    look_elapsed: f32,
    touch_elapsed: f32,
    timeout_fired: bool,
    // teleport
    destination: String,
    landmark: String,
    preserve_velocity: bool,
    // gravity
    gravity: f32,
    // physics trap / remove
    dissolve_type: i32,
    touching: HashSet<EntityId>,
    // proximity cache for look target
    target_origin: Option<Vec3>,
}

#[derive(Debug, Clone)]
struct FuncBrushState {
    enabled: bool,
    solid: bool,
    solidity: i32,
    render_alpha: f32,
    color: [f32; 3],
    spawn_flags: u32,
    killed: bool,
}

#[derive(Debug, Clone)]
enum StoryState {
    Sequence(SequenceState),
    Sentence(SentenceState),
    ScriptedTarget(ScriptedTargetState),
    AiGoal(AiGoalState),
    ViewControl(ViewControlState),
    EnvFade(EnvFadeState),
    EnvShake(EnvShakeState),
    EnvFlash(EnvFlashState),
    Tonemap(TonemapControllerState),
    ColorCorrection(ColorCorrectionEntry),
    Speaker(SpeakerState),
    Ambient(AmbientGenericState),
    EnvMessage(EnvMessageState),
    GameText(GameTextState),
    Scene(SceneState),
    LogicBranch(LogicBranchState),
    LogicCompare(LogicCompareState),
    MeasureMovement(MeasureState),
    Proximity(ProximityState),
    MathRemap(MathRemapState),
    PlayMovie(PlayMovieState),
    PointTemplate(PointTemplateState),
    EntityMaker(EntityMakerState),
    ClientCommand,
    ServerCommand,
    GameEnd,
    EnvCredits(EnvCreditsState),
    Trigger(StoryTriggerState),
    FuncBrush(FuncBrushState),
}

// ---- Runtime ---------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
struct FadeRuntime {
    alpha: f32,
    color: [f32; 3],
    from: f32,
    to: f32,
    duration: f32,
    hold: f32,
    elapsed: f32,
    phase: u8, // 0 idle, 1 in, 2 hold, 3 out
    fade_back: bool,
}

impl Default for FadeRuntime {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            color: [0.0, 0.0, 0.0],
            from: 0.0,
            to: 0.0,
            duration: 0.0,
            hold: 0.0,
            elapsed: 0.0,
            phase: 0,
            fade_back: false,
        }
    }
}

#[derive(Debug, Clone)]
struct FlashRuntime {
    active: bool,
    elapsed: f32,
    duration: f32,
    color: [f32; 3],
    alpha: f32,
}

#[derive(Debug, Clone)]
struct ActiveShake {
    amplitude: f32,
    duration: f32,
    frequency: f32,
    radius: f32,
    elapsed: f32,
}

/// Complete story runtime state for one loaded map.
#[derive(Debug, Clone)]
pub struct StoryRuntime {
    time: f32,
    map_name: String,
    states: BTreeMap<EntityId, StoryState>,
    events: Vec<StoryEvent>,
    events_emitted: u64,
    outputs: Vec<StoryOutput>,
    outputs_fired: u64,
    template_requests: Vec<TemplateSpawnRequest>,
    scheduled: Vec<ScheduledOutput>,
    dialogue: DialogueQueue,
    /// Non-blocking scripted narration queue (e.g. the G-Man opening lines
    /// queued during the train intro). Entity speaker/scripted-sentence
    /// dialogue keeps its own interruptible queue so a long narration line
    /// never delays or blocks station dialogue.
    narration: DialogueQueue,
    fade: FadeRuntime,
    flash: FlashRuntime,
    shakes: Vec<ActiveShake>,
    tonemap: TonemapState,
    sequence_locks: Vec<EntityId>,
    viewcontrol: Option<EntityId>,
    camera_override: Option<CameraOverride>,
    last_lock_emitted: bool,
    player_gravity_scale: f32,
    chapter: Option<&'static Chapter>,
    objective: Option<String>,
    game_ended: bool,
    credits_started: bool,
    // Counters surfaced in snapshots/tests.
    sequences_started: u64,
    sequences_completed: u64,
    scenes_started: u64,
    scenes_completed: u64,
    triggers_fired: u64,
    dialogue_lines_started: u64,
    sounds_emitted: u64,
    commands_emitted: u64,
    game_texts: u64,
    chapter_titles: u64,
    map_spawns: bool,
    rng_seed: u64,
}

impl StoryRuntime {
    /// Build the story runtime for all supported entities in `entities`.
    pub fn new(entities: &EntitySystem) -> Self {
        let mut runtime = Self {
            time: 0.0,
            map_name: String::new(),
            states: BTreeMap::new(),
            events: Vec::new(),
            events_emitted: 0,
            outputs: Vec::new(),
            outputs_fired: 0,
            template_requests: Vec::new(),
            scheduled: Vec::new(),
            dialogue: DialogueQueue::new(),
            narration: DialogueQueue::new(),
            fade: FadeRuntime::default(),
            flash: FlashRuntime {
                active: false,
                elapsed: 0.0,
                duration: 0.0,
                color: [1.0, 1.0, 1.0],
                alpha: 0.0,
            },
            shakes: Vec::new(),
            tonemap: TonemapState::default(),
            sequence_locks: Vec::new(),
            viewcontrol: None,
            camera_override: None,
            last_lock_emitted: false,
            player_gravity_scale: 1.0,
            chapter: None,
            objective: None,
            game_ended: false,
            credits_started: false,
            sequences_started: 0,
            sequences_completed: 0,
            scenes_started: 0,
            scenes_completed: 0,
            triggers_fired: 0,
            dialogue_lines_started: 0,
            sounds_emitted: 0,
            commands_emitted: 0,
            game_texts: 0,
            chapter_titles: 0,
            map_spawns: false,
            rng_seed: 0x9E37_79B9_7F4A_7C15,
        };
        for entity in entities.entities() {
            if let Some(state) = build_state(entity) {
                runtime.states.insert(entity.id, state);
            }
        }
        runtime.start_spawn_sequences(entities);
        runtime
    }

    /// `scripted_sequence` entities flagged `Start on Spawn` (spawnflags 16)
    /// immediately claim their actor and play their pre-action idle until
    /// `BeginSequence` arrives. This is what puts train-ride citizens into
    /// their sitting/standing poses at map load.
    fn start_spawn_sequences(&mut self, entities: &EntitySystem) {
        let ids: Vec<EntityId> = self
            .states
            .iter()
            .filter_map(|(id, state)| match state {
                StoryState::Sequence(seq) if seq.start_on_spawn && !seq.killed => Some(*id),
                _ => None,
            })
            .collect();
        for entity in ids {
            let Some(mut state) = self.states.remove(&entity) else {
                continue;
            };
            if let StoryState::Sequence(seq) = &mut state {
                let actor = resolve_sequence_actor(
                    entities,
                    &seq.actor_name,
                    seq.entity_origin,
                    seq.radius,
                );
                seq.actor = actor;
                seq.wait_for_begin = true;
                seq.phase = SeqPhase::Idle;
                let actor_id = actor.unwrap_or(entity);
                let (origin, angles) = if actor.is_some() && seq.move_to != 0 {
                    (Some(seq.entity_origin), Some(seq.entity_angles))
                } else {
                    (None, None)
                };
                let event = StoryEvent::NpcSequence {
                    entity: actor_id,
                    sequence_entity: entity,
                    actor_name: seq.actor_name.clone(),
                    action: seq.action.clone(),
                    idle: seq.idle.clone(),
                    post_idle: seq.post_idle.clone(),
                    waiting: true,
                    loop_action: seq.loop_action,
                    loop_post_idle: seq.loop_post_idle,
                    move_to: seq.move_to,
                    phase: SequencePhase::Start,
                    origin,
                    angles,
                    duration: seq.duration,
                };
                self.emit(event);
                if seq.lock_player {
                    self.add_sequence_lock(entity);
                }
            }
            self.states.insert(entity, state);
        }
    }

    /// Build the runtime and initialize the campaign chapter / title card
    /// for `map_name`.
    pub fn with_map(entities: &EntitySystem, map_name: &str) -> Self {
        let mut runtime = Self::new(entities);
        runtime.set_map(map_name);
        runtime
    }

    /// Initialize chapter / credits state for a map name (emits a
    /// `ChapterTitle` or `Credits` event when recognized).
    pub fn set_map(&mut self, map_name: &str) {
        self.map_name = map_name.trim().to_string();
        if is_credits_map(&self.map_name) {
            self.credits_started = true;
            self.objective = Some(CREDITS_OBJECTIVE.to_string());
            self.emit(StoryEvent::Credits {
                entity: PLAYER_ENTITY,
            });
            self.emit(StoryEvent::ObjectiveChanged {
                objective: CREDITS_OBJECTIVE.to_string(),
            });
            return;
        }
        if let Some(chapter) = chapter_for_map(&self.map_name) {
            self.chapter = Some(chapter);
            self.objective = Some(chapter.objective.to_string());
            self.chapter_titles += 1;
            self.emit(StoryEvent::ChapterTitle {
                index: chapter.index,
                title: chapter.title.to_string(),
                objective: chapter.objective.to_string(),
            });
            self.emit(StoryEvent::ObjectiveChanged {
                objective: chapter.objective.to_string(),
            });
        }
    }

    pub fn map_name(&self) -> &str {
        &self.map_name
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    pub fn chapter(&self) -> Option<&'static Chapter> {
        self.chapter
    }

    pub fn objective(&self) -> Option<&str> {
        self.objective.as_deref()
    }

    pub fn game_ended(&self) -> bool {
        self.game_ended
    }

    pub fn credits_started(&self) -> bool {
        self.credits_started
    }

    /// Number of story entities recognized in the loaded map.
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Override the world-space volume of a story trigger. Useful for
    /// synthetic tests / runtime-spawned triggers where BSP brush-model
    /// bounds are unavailable; real maps derive the volume from `*N`
    /// brush models automatically.
    pub fn set_trigger_bounds(
        &mut self,
        entity: EntityId,
        mins: Vec3,
        maxs: Vec3,
        transform: glam::Mat4,
    ) -> bool {
        let Some(StoryState::Trigger(trigger)) = self.states.get_mut(&entity) else {
            return false;
        };
        trigger.volume = Some(Obb::from_local_aabb(mins, maxs, transform));
        true
    }

    /// Current world-space trigger volume bounds (test/debug helper).
    pub fn trigger_bounds(&self, entity: EntityId) -> Option<(Vec3, Vec3)> {
        match self.states.get(&entity) {
            Some(StoryState::Trigger(trigger)) => trigger.volume.map(|v| v.aabb()),
            _ => None,
        }
    }

    /// Count of story entities with `classname` (lowercase).
    pub fn class_count(&self, classname: &str) -> usize {
        let lower = classname.trim().to_ascii_lowercase();
        self.class_counts()
            .into_iter()
            .find(|(name, _)| *name == lower)
            .map(|(_, n)| n)
            .unwrap_or(0)
    }

    /// `(classname, count)` pairs for all recognized story entities.
    pub fn class_counts(&self) -> Vec<(String, usize)> {
        let mut counts: Vec<(String, usize)> = Vec::new();
        for state in self.states.values() {
            let name = state_class_name(state);
            if let Some((_, n)) = counts.iter_mut().find(|(c, _)| c == name) {
                *n += 1;
            } else {
                counts.push((name.to_string(), 1));
            }
        }
        counts.sort_by(|a, b| a.0.cmp(&b.0));
        counts
    }

    // ---- Queries -----------------------------------------------------------

    pub fn player_locked(&self) -> bool {
        !self.sequence_locks.is_empty() || self.viewcontrol.is_some()
    }

    pub fn camera_override(&self) -> Option<CameraOverride> {
        self.camera_override
    }

    /// Silently clear every active/inactive `point_viewcontrol` state and
    /// the camera override. Used by the app's custom map-intro setup after
    /// the map's own `OnNewGame` cinematic chain has been cancelled, so a
    /// stale startup viewcontrol cannot keep steering the camera or fire a
    /// misleading camera-off event when the custom intro takes over.
    pub fn reset_view_controls(&mut self, _entities: &EntitySystem) {
        for state in self.states.values_mut() {
            if let StoryState::ViewControl(vc) = state {
                vc.active = false;
                vc.elapsed = 0.0;
            }
        }
        self.viewcontrol = None;
        self.camera_override = None;
        self.last_lock_emitted = self.player_locked();
    }

    /// Drop delayed story outputs queued by the map's startup cinematic chain
    /// (paired with `EntitySystem::cancel_all_pending` when an intro takes
    /// over map timing).
    pub fn cancel_scheduled_outputs(&mut self) {
        self.scheduled.clear();
    }

    pub fn current_subtitle(&self) -> Option<String> {
        self.dialogue
            .current_subtitle()
            .or_else(|| self.narration.current_subtitle())
    }

    pub fn dialogue(&self) -> &DialogueQueue {
        &self.dialogue
    }

    /// Fade overlay `(color, alpha)` when visible.
    pub fn fade_overlay(&self) -> Option<([f32; 3], f32)> {
        (self.fade.alpha > 0.001).then_some((self.fade.color, self.fade.alpha.clamp(0.0, 1.0)))
    }

    /// Fullscreen flash overlay `(color, alpha)` when visible.
    pub fn flash_overlay(&self) -> Option<([f32; 3], f32)> {
        if !self.flash.active || self.flash.duration <= 0.0 {
            return None;
        }
        let remaining = (1.0 - self.flash.elapsed / self.flash.duration).clamp(0.0, 1.0);
        let alpha = self.flash.alpha * remaining;
        (alpha > 0.001).then_some((self.flash.color, alpha))
    }

    /// Deterministic camera shake offset (Hammer units) for the current
    /// active `env_shake` set; the host adds this to the camera eye.
    pub fn shake_offset(&self) -> Vec3 {
        if self.shakes.is_empty() {
            return Vec3::ZERO;
        }
        let mut amp = 0.0f32;
        let mut freq = 0.0f32;
        for shake in &self.shakes {
            let fade = if shake.duration > 0.0 {
                (1.0 - shake.elapsed / shake.duration).clamp(0.0, 1.0)
            } else {
                1.0
            };
            amp += shake.amplitude * fade;
            freq += shake.frequency.max(0.1);
        }
        // Source amplitudes range 0.4..255; scale to a subtle world-space
        // offset (clamped so a 255 shake stays sane).
        let scale = (amp.clamp(0.0, 20.0) * 0.12).min(2.5);
        let t = self.time * (freq.max(1.0) * 0.05 + 1.0);
        Vec3::new(
            (t * 37.0).sin() * scale,
            (t * 53.0 + 1.3).cos() * scale,
            (t * 71.0 + 2.1).sin() * scale * 0.5,
        )
    }

    pub fn shake_amplitude(&self) -> f32 {
        self.shakes.iter().map(|s| s.amplitude).sum()
    }

    pub fn tonemap(&self) -> &TonemapState {
        &self.tonemap
    }

    /// Active color correction entries as `(filename, weight, enabled)`.
    pub fn color_correction_weights(&self) -> Vec<(String, f32, bool)> {
        self.states
            .values()
            .filter_map(|state| match state {
                StoryState::ColorCorrection(entry) => {
                    Some((entry.filename.clone(), entry.weight, entry.enabled))
                }
                _ => None,
            })
            .collect()
    }

    pub fn player_gravity_scale(&self) -> f32 {
        self.player_gravity_scale
    }

    pub fn fade_alpha(&self) -> f32 {
        self.fade.alpha
    }

    pub fn flash_alpha(&self) -> f32 {
        self.flash_overlay().map_or(0.0, |(_, a)| a)
    }

    // ---- Event / output plumbing ------------------------------------------

    fn emit(&mut self, event: StoryEvent) {
        self.events_emitted += 1;
        if self.events.len() < 1024 {
            self.events.push(event);
        }
        match self.events.last() {
            Some(StoryEvent::Sound { .. }) => self.sounds_emitted += 1,
            Some(StoryEvent::Dialogue { .. }) => self.dialogue_lines_started += 1,
            _ => {}
        }
    }

    /// Drain events emitted since the last call.
    pub fn drain_events(&mut self) -> Vec<StoryEvent> {
        std::mem::take(&mut self.events)
    }

    /// Events currently queued (without draining).
    pub fn events(&self) -> &[StoryEvent] {
        &self.events
    }

    fn fire_output(
        &mut self,
        caller: EntityId,
        output: &str,
        param: Option<&str>,
        activator: EntityId,
    ) {
        self.outputs_fired += 1;
        self.outputs.push(StoryOutput {
            caller,
            output: output.to_string(),
            param: param.map(str::to_string),
            activator,
        });
    }

    fn schedule_output(
        &mut self,
        delay: f32,
        caller: EntityId,
        output: &str,
        param: Option<&str>,
        activator: EntityId,
    ) {
        if delay <= 0.0 {
            self.fire_output(caller, output, param, activator);
            return;
        }
        self.scheduled.push(ScheduledOutput {
            due: self.time + delay,
            output: StoryOutput {
                caller,
                output: output.to_string(),
                param: param.map(str::to_string),
                activator,
            },
        });
    }

    /// Drain output requests to forward back into `EntitySystem`.
    pub fn take_outputs(&mut self) -> Vec<StoryOutput> {
        std::mem::take(&mut self.outputs)
    }

    /// Drain concrete template spawn requests for the host to apply to the
    /// entity world (after which `OnEntitySpawned` outputs can resolve clones).
    pub fn take_template_spawn_requests(&mut self) -> Vec<TemplateSpawnRequest> {
        std::mem::take(&mut self.template_requests)
    }

    /// Number of template spawn requests waiting to be consumed.
    pub fn pending_template_spawn_requests(&self) -> usize {
        self.template_requests.len()
    }

    /// Register a runtime-spawned entity in the story state map if its class
    /// is owned by this runtime (used for template clones). Existing states
    /// are left untouched; returns true when a new state was inserted.
    pub fn register_entity(&mut self, entity: &Entity) -> bool {
        if self.states.contains_key(&entity.id) {
            return false;
        }
        match build_state(entity) {
            Some(state) => {
                self.states.insert(entity.id, state);
                true
            }
            None => false,
        }
    }

    /// Whether output requests are waiting to be forwarded.
    pub fn has_pending_outputs(&self) -> bool {
        !self.outputs.is_empty()
    }

    fn process_scheduled_outputs(&mut self) {
        if self.scheduled.is_empty() {
            return;
        }
        let now = self.time;
        let mut due: Vec<ScheduledOutput> = Vec::new();
        let mut rest: Vec<ScheduledOutput> = Vec::new();
        for item in self.scheduled.drain(..) {
            if item.due <= now + 1e-6 {
                due.push(item);
            } else {
                rest.push(item);
            }
        }
        due.sort_by(|a, b| a.due.total_cmp(&b.due));
        self.scheduled = rest;
        for item in due {
            self.outputs_fired += 1;
            self.outputs.push(item.output);
        }
    }

    fn emit_lock_change(&mut self) {
        let locked = self.player_locked();
        if locked != self.last_lock_emitted {
            self.last_lock_emitted = locked;
            self.emit(StoryEvent::PlayerControlLock { locked });
        }
    }

    fn add_sequence_lock(&mut self, id: EntityId) {
        if !self.sequence_locks.contains(&id) {
            self.sequence_locks.push(id);
            self.emit_lock_change();
        }
    }

    fn remove_sequence_lock(&mut self, id: EntityId) {
        let before = self.sequence_locks.len();
        self.sequence_locks.retain(|e| *e != id);
        if self.sequence_locks.len() != before {
            self.emit_lock_change();
        }
    }

    // ---- Dialogue ----------------------------------------------------------

    /// Queue a non-blocking scripted narration line (speaker, caption,
    /// optional voice sound/alias, duration, source entity/origin). Used by
    /// the app's intro sequences for shipped voice lines that are not
    /// triggered by an entity output chain (e.g. the d1_trainstation_01
    /// G-Man intro). Narration has its own queue so it never delays entity
    /// speaker dialogue; the main dialogue queue's subtitle takes priority.
    #[allow(clippy::too_many_arguments)]
    pub fn speak_dialogue(
        &mut self,
        speaker: &str,
        text: &str,
        sound: Option<&str>,
        duration: f32,
        entity: Option<EntityId>,
        origin: Vec3,
    ) {
        let line = DialogueLine::new(speaker, text, sound.map(str::to_string), duration, entity)
            .with_origin(origin);
        if let Some(started) = self.narration.enqueue(line) {
            self.emit_dialogue_started(&started);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn speak(
        &mut self,
        speaker: String,
        text: String,
        sound: Option<String>,
        concept: Option<String>,
        duration: f32,
        entity: Option<EntityId>,
        origin: Vec3,
    ) {
        let mut line =
            DialogueLine::new(speaker, text, sound, duration, entity).with_origin(origin);
        if let Some(c) = concept {
            line = line.with_concept(c);
        }
        if let Some(started) = self.dialogue.enqueue(line) {
            self.emit_dialogue_started(&started);
        }
    }

    fn emit_dialogue_started(&mut self, line: &DialogueLine) {
        let subtitle = line.subtitle();
        self.emit(StoryEvent::Dialogue {
            speaker: line.speaker.clone(),
            text: line.text.clone(),
            subtitle: subtitle.clone(),
            sound: line.sound.clone(),
            duration: line.duration,
            entity: line.entity,
            concept: line.concept.clone(),
            origin: line.origin,
        });
        if !subtitle.is_empty() {
            self.emit(StoryEvent::Subtitle {
                speaker: line.speaker.clone(),
                text: subtitle,
                duration: line.duration,
            });
        }
        if let Some(sound) = &line.sound {
            self.sounds_emitted += 1;
            self.emit(StoryEvent::Sound {
                name: sound.clone(),
                entity: line.entity,
                origin: line.origin,
                volume: 1.0,
                looping: false,
            });
        }
    }

    // ---- Inputs ------------------------------------------------------------

    /// Deliver an entity input to the story runtime. Returns true when the
    /// target entity is a story class handled here.
    pub fn handle_input(
        &mut self,
        entity: EntityId,
        input: &str,
        param: &str,
        activator: EntityId,
        entities: &EntitySystem,
    ) -> bool {
        let Some(ent) = entities.entity(entity) else {
            return false;
        };
        if let std::collections::btree_map::Entry::Vacant(entry) = self.states.entry(entity) {
            match build_state(ent) {
                Some(state) => {
                    entry.insert(state);
                }
                None => return false,
            }
        }
        let Some(mut state) = self.states.remove(&entity) else {
            return false;
        };
        self.handle_state_input(entity, ent, &mut state, input, param, activator, entities);
        self.states.insert(entity, state);
        self.process_scheduled_outputs();
        self.emit_lock_change();
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_state_input(
        &mut self,
        entity: EntityId,
        ent: &Entity,
        state: &mut StoryState,
        input: &str,
        param: &str,
        activator: EntityId,
        entities: &EntitySystem,
    ) {
        let lower = input.trim().to_ascii_lowercase();
        let param_trim = param.trim();
        match state {
            StoryState::Sequence(seq) => match lower.as_str() {
                "beginsequence" | "start" | "trigger" => {
                    if seq.killed || matches!(seq.phase, SeqPhase::Playing) {
                        return;
                    }
                    let actor = resolve_sequence_actor(
                        entities,
                        &seq.actor_name,
                        seq.entity_origin,
                        seq.radius,
                    );
                    seq.actor = actor;
                    seq.wait_for_begin = false;
                    seq.post_idle_active = false;
                    seq.phase = SeqPhase::Playing;
                    seq.elapsed = 0.0;
                    seq.started_count += 1;
                    self.sequences_started += 1;
                    let (origin, angles) = if actor.is_some() && seq.move_to != 0 {
                        (Some(seq.entity_origin), Some(seq.entity_angles))
                    } else {
                        (None, None)
                    };
                    let actor_id = actor.unwrap_or(entity);
                    self.emit_sequence_event(
                        entity,
                        seq,
                        actor_id,
                        SequencePhase::Start,
                        false,
                        origin,
                        angles,
                        seq.duration,
                    );
                    self.fire_output(entity, "OnBeginSequence", None, activator);
                    if seq.lock_player {
                        self.add_sequence_lock(entity);
                    }
                    if seq.duration <= 0.0 && !seq.loop_action {
                        self.complete_sequence(entity, seq, activator);
                    }
                }
                "movetoposition" | "moveto" => {
                    let actor = resolve_sequence_actor(
                        entities,
                        &seq.actor_name,
                        seq.entity_origin,
                        seq.radius,
                    );
                    seq.actor = actor;
                    if !matches!(seq.phase, SeqPhase::Playing) {
                        seq.wait_for_begin = true;
                    }
                    let actor_id = actor.unwrap_or(entity);
                    self.emit_sequence_event(
                        entity,
                        seq,
                        actor_id,
                        SequencePhase::Move,
                        true,
                        Some(seq.entity_origin),
                        Some(seq.entity_angles),
                        seq.duration,
                    );
                }
                "loop" | "setloop" | "looppostidle" => {
                    let enable = if param_trim.is_empty() {
                        true
                    } else {
                        !matches!(
                            param_trim.to_ascii_lowercase().as_str(),
                            "0" | "false" | "no" | "off"
                        )
                    };
                    seq.loop_action = enable;
                    seq.loop_post_idle = enable;
                    if matches!(seq.phase, SeqPhase::Playing) || seq.wait_for_begin {
                        let actor_id = seq.actor.unwrap_or(entity);
                        let waiting = seq.wait_for_begin;
                        let origin = (seq.move_to != 0).then_some(seq.entity_origin);
                        let angles = (seq.move_to != 0).then_some(seq.entity_angles);
                        self.emit_sequence_event(
                            entity,
                            seq,
                            actor_id,
                            if waiting {
                                SequencePhase::Move
                            } else {
                                SequencePhase::Start
                            },
                            waiting,
                            origin,
                            angles,
                            seq.duration,
                        );
                    }
                }
                "loopaction" | "setloopaction" => {
                    let enable = if param_trim.is_empty() {
                        true
                    } else {
                        !matches!(
                            param_trim.to_ascii_lowercase().as_str(),
                            "0" | "false" | "no" | "off"
                        )
                    };
                    seq.loop_action = enable;
                }
                "cancelsequence" | "cancel" => {
                    let had_work = matches!(seq.phase, SeqPhase::Playing)
                        || seq.wait_for_begin
                        || seq.post_idle_active;
                    if had_work {
                        let was_playing = matches!(seq.phase, SeqPhase::Playing);
                        seq.phase = SeqPhase::Idle;
                        seq.wait_for_begin = false;
                        seq.post_idle_active = false;
                        seq.cancelled_count += 1;
                        let actor_id = seq.actor.unwrap_or(entity);
                        self.emit_sequence_event(
                            entity,
                            seq,
                            actor_id,
                            SequencePhase::Cancelled,
                            false,
                            None,
                            None,
                            seq.elapsed,
                        );
                        self.remove_sequence_lock(entity);
                        if was_playing {
                            self.fire_output(entity, "OnEndSequence", None, activator);
                            self.fire_output(entity, "OnIdle", None, activator);
                        }
                    }
                }
                "kill" => {
                    let had_work = matches!(seq.phase, SeqPhase::Playing)
                        || seq.wait_for_begin
                        || seq.post_idle_active;
                    if had_work {
                        seq.phase = SeqPhase::Idle;
                        seq.wait_for_begin = false;
                        seq.post_idle_active = false;
                        seq.cancelled_count += 1;
                        self.remove_sequence_lock(entity);
                        let actor_id = seq.actor.unwrap_or(entity);
                        self.emit_sequence_event(
                            entity,
                            seq,
                            actor_id,
                            SequencePhase::Cancelled,
                            false,
                            None,
                            None,
                            seq.elapsed,
                        );
                    }
                    seq.killed = true;
                }
                "scriptevent" | "triggerevent" | "event" => {
                    let n = param_trim.parse::<u32>().unwrap_or(1).clamp(1, 16);
                    self.fire_output(entity, &format!("OnScriptEvent{n:02}"), None, activator);
                }
                _ => {}
            },
            StoryState::Sentence(sentence) => match lower.as_str() {
                "beginsequence" | "start" | "trigger" | "speak" => {
                    if sentence.killed {
                        return;
                    }
                    let sound = sentence.sound.clone().or_else(|| sentence.sentence.clone());
                    let concept = sentence.sentence.clone();
                    let caption = sentence.caption.clone().unwrap_or_else(|| {
                        default_caption(
                            sentence.sentence.as_deref(),
                            concept.as_deref(),
                            sentence.sound.as_deref(),
                        )
                    });
                    let speaker = sentence.speaker_name.clone();
                    let duration = sentence.duration;
                    let origin = ent.world_origin;
                    sentence.fired_count += 1;
                    let start_delay = self.dialogue.delay_before_next_slot();
                    self.speak(
                        speaker,
                        caption,
                        sound,
                        concept,
                        duration,
                        Some(entity),
                        origin,
                    );
                    self.fire_output(entity, "OnBeginSentence", None, activator);
                    self.fire_output(entity, "OnBeginSequence", None, activator);
                    self.schedule_output(
                        start_delay + duration,
                        entity,
                        "OnEndSentence",
                        None,
                        activator,
                    );
                    if sentence.delay > 0.0 {
                        sentence.delay = 0.0;
                    }
                }
                "cancelsequence" | "stopsound" | "cancel" => {
                    self.fire_output(entity, "OnEndSentence", None, activator);
                }
                "kill" => sentence.killed = true,
                _ => {}
            },
            StoryState::ScriptedTarget(target) => match lower.as_str() {
                "enable" => {
                    target.enabled = true;
                    if !target.target.is_empty()
                        && !entities.find_by_name(&target.target).is_empty()
                    {
                        target.found = true;
                        self.fire_output(entity, "OnFoundTarget", None, activator);
                    }
                }
                "disable" => target.enabled = false,
                "settarget" => {
                    target.target = param_trim.to_string();
                }
                "trigger" | "find" | "search"
                    if !entities.find_by_name(&target.target).is_empty() =>
                {
                    target.found = true;
                    self.fire_output(entity, "OnFoundTarget", None, activator);
                }
                _ => {}
            },
            StoryState::AiGoal(goal) => match lower.as_str() {
                "begin" | "start" | "enable" | "trigger" => {
                    if goal.killed {
                        return;
                    }
                    goal.active = true;
                    goal.elapsed = 0.0;
                    goal.achieved = false;
                    self.fire_output(entity, "OnBeginGoal", None, activator);
                    if goal.duration <= 0.0 {
                        goal.active = false;
                        goal.achieved = true;
                        self.fire_output(entity, "OnGoalAchieved", None, activator);
                        self.emit(StoryEvent::AiGoal {
                            entity,
                            goal: goal.goal.clone(),
                            achieved: true,
                        });
                    }
                }
                "cancel" | "disable" => {
                    if goal.active {
                        goal.active = false;
                        self.emit(StoryEvent::AiGoal {
                            entity,
                            goal: goal.goal.clone(),
                            achieved: false,
                        });
                        self.fire_output(entity, "OnGoalFailed", None, activator);
                    }
                }
                "kill" => goal.killed = true,
                _ => {}
            },
            StoryState::ViewControl(vc) => match lower.as_str() {
                "enable" | "enablefollow" | "start" => {
                    if vc.killed {
                        return;
                    }
                    if vc.active && self.viewcontrol == Some(entity) {
                        return;
                    }
                    if let Some(old) = self.viewcontrol
                        && old != entity
                        && let Some(StoryState::ViewControl(old_vc)) = self.states.get_mut(&old)
                    {
                        old_vc.active = false;
                    }
                    vc.active = true;
                    vc.elapsed = 0.0;
                    self.viewcontrol = Some(entity);
                    let cam = compute_viewcontrol_camera(
                        ent,
                        &vc.target_name,
                        &vc.attachment,
                        vc.fov_deg,
                        entities,
                    );
                    self.camera_override = Some(cam);
                    self.emit(StoryEvent::CameraOverride {
                        active: true,
                        entity,
                        eye: cam.eye,
                        forward: cam.forward,
                        fov_deg: cam.fov_deg,
                    });
                    self.emit_lock_change();
                }
                "disable" | "stop" | "disablefollow" => {
                    self.stop_viewcontrol(entity, vc, activator, true);
                }
                "settarget" => {
                    vc.target_name = param_trim.to_string();
                    if vc.active {
                        let cam = compute_viewcontrol_camera(
                            ent,
                            &vc.target_name,
                            &vc.attachment,
                            vc.fov_deg,
                            entities,
                        );
                        self.camera_override = Some(cam);
                    }
                }
                "setfov" => {
                    if let Ok(v) = param_trim.parse::<f32>()
                        && v.is_finite()
                        && v > 1.0
                    {
                        vc.fov_deg = v.clamp(10.0, 150.0);
                    }
                }
                "kill" => {
                    self.stop_viewcontrol(entity, vc, activator, false);
                    vc.killed = true;
                }
                _ => {}
            },
            StoryState::EnvFade(fade) => match lower.as_str() {
                "fade" | "fadetoblack" => {
                    let target = fade.amount.clamp(0.0, 1.0);
                    let fade_from = fade.spawn_flags & 1 != 0;
                    let (from, to) = if fade_from {
                        (target, 0.0)
                    } else {
                        (self.fade.alpha, target)
                    };
                    self.fade = FadeRuntime {
                        alpha: from,
                        color: fade.color,
                        from,
                        to,
                        duration: fade.duration.max(0.0),
                        hold: if fade_from { 0.0 } else { fade.hold.max(0.0) },
                        elapsed: 0.0,
                        phase: if fade.duration <= 0.0 { 2 } else { 1 },
                        fade_back: !fade_from && fade.hold > 0.0,
                    };
                    if fade.duration <= 0.0 {
                        self.fade.alpha = to;
                        if !self.fade.fade_back {
                            self.fade.phase = 0;
                        }
                    }
                    self.emit(StoryEvent::Fade {
                        duration: fade.duration,
                        hold: fade.hold,
                        from_alpha: from,
                        to_alpha: to,
                        color: fade.color,
                        fade_from,
                    });
                    self.fire_output(entity, "OnBeginFade", None, activator);
                }
                "fadereverse" | "fadeout" => {
                    let from = self.fade.alpha;
                    self.fade.from = from;
                    self.fade.to = 0.0;
                    self.fade.elapsed = 0.0;
                    self.fade.phase = if fade.duration <= 0.0 {
                        self.fade.alpha = 0.0;
                        0
                    } else {
                        1
                    };
                    self.fade.fade_back = false;
                }
                "alpha" => {
                    if let Ok(v) = param_trim.parse::<f32>()
                        && v.is_finite()
                    {
                        self.fade.alpha = (v / 255.0).clamp(0.0, 1.0);
                        self.fade.phase = 0;
                        self.fade.color = fade.color;
                        self.emit(StoryEvent::FadeAlpha {
                            alpha: self.fade.alpha,
                        });
                    }
                }
                "stopfade" => {
                    self.fade.phase = 0;
                    self.fade.alpha = 0.0;
                }
                "kill" => {
                    self.fade = FadeRuntime::default();
                }
                _ => {}
            },
            StoryState::EnvShake(shake) => match lower.as_str() {
                "shake" | "startshake" => {
                    let duration = if param_trim.is_empty() {
                        shake.duration
                    } else {
                        param_trim.parse::<f32>().unwrap_or(shake.duration)
                    }
                    .max(0.0);
                    self.shakes.push(ActiveShake {
                        amplitude: shake.amplitude,
                        duration,
                        frequency: shake.frequency,
                        radius: shake.radius,
                        elapsed: 0.0,
                    });
                    self.emit(StoryEvent::Shake {
                        entity,
                        amplitude: shake.amplitude,
                        duration,
                        frequency: shake.frequency,
                        radius: shake.radius,
                    });
                    self.fire_output(entity, "OnBeginShake", None, activator);
                    if duration > 0.0 {
                        self.schedule_output(duration, entity, "OnEndShake", None, activator);
                    }
                }
                "stopshake" => {
                    self.shakes.clear();
                }
                "amplitude" => {
                    if let Ok(v) = param_trim.parse::<f32>()
                        && v.is_finite()
                        && v >= 0.0
                    {
                        shake.amplitude = v;
                    }
                }
                "kill" => {
                    self.shakes.clear();
                }
                _ => {}
            },
            StoryState::EnvFlash(flash) => match lower.as_str() {
                "flash" | "startflash" | "trigger" => {
                    let alpha = flash.amount.clamp(0.0, 1.0);
                    let duration = flash.duration.max(0.0);
                    self.flash = FlashRuntime {
                        active: true,
                        elapsed: 0.0,
                        duration,
                        color: flash.color,
                        alpha,
                    };
                    self.emit(StoryEvent::Flash {
                        entity,
                        color: flash.color,
                        alpha,
                        duration,
                    });
                    self.fire_output(entity, "OnBeginFlash", None, activator);
                }
                "kill" | "stopflash" => {
                    self.flash.active = false;
                }
                _ => {}
            },
            StoryState::Tonemap(_) => {
                let mut changed = false;
                match lower.as_str() {
                    "setautoexposuremin" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.auto_exposure_min = Some(v);
                            changed = true;
                        }
                    }
                    "setautoexposuremax" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.auto_exposure_max = Some(v);
                            changed = true;
                        }
                    }
                    "setbloomscale" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.bloom_scale = Some(v);
                            changed = true;
                        }
                    }
                    "settonemaprate" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.tonemap_rate = Some(v);
                            changed = true;
                        }
                    }
                    "settonemappercenttarget" | "setpercenttarget" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.percent_target = Some(v);
                            changed = true;
                        }
                    }
                    "setexposure" => {
                        if let Some(v) = parse_f32(param_trim) {
                            self.tonemap.exposure = Some(v);
                            changed = true;
                        }
                    }
                    "reset" => {
                        self.tonemap = TonemapState::default();
                        changed = true;
                    }
                    _ => {}
                }
                if changed {
                    let state = self.tonemap;
                    self.emit(StoryEvent::Tonemap { state });
                }
            }
            StoryState::ColorCorrection(entry) => match lower.as_str() {
                "enable" | "turnon" => {
                    entry.enabled = true;
                    entry.target_weight = entry.max_weight;
                    entry.fade_duration = entry.fade_in;
                    self.emit(StoryEvent::ColorCorrection {
                        entity,
                        filename: entry.filename.clone(),
                        enabled: true,
                        weight: entry.max_weight,
                        fade_duration: entry.fade_in,
                    });
                    self.fire_output(entity, "OnEnabled", None, activator);
                }
                "disable" | "turnoff" => {
                    entry.enabled = false;
                    entry.target_weight = entry.min_weight;
                    entry.fade_duration = entry.fade_out;
                    self.emit(StoryEvent::ColorCorrection {
                        entity,
                        filename: entry.filename.clone(),
                        enabled: false,
                        weight: entry.min_weight,
                        fade_duration: entry.fade_out,
                    });
                    self.fire_output(entity, "OnDisabled", None, activator);
                }
                "toggle" => {
                    let enable = !entry.enabled;
                    entry.enabled = enable;
                    entry.target_weight = if enable {
                        entry.max_weight
                    } else {
                        entry.min_weight
                    };
                    entry.fade_duration = if enable {
                        entry.fade_in
                    } else {
                        entry.fade_out
                    };
                    self.emit(StoryEvent::ColorCorrection {
                        entity,
                        filename: entry.filename.clone(),
                        enabled: enable,
                        weight: entry.target_weight,
                        fade_duration: entry.fade_duration,
                    });
                }
                "setweight" => {
                    if let Some(v) = parse_f32(param_trim) {
                        entry.target_weight = v;
                        entry.fade_duration = 0.0;
                    }
                }
                "kill" => {
                    entry.enabled = false;
                    entry.target_weight = 0.0;
                }
                _ => {}
            },
            StoryState::Speaker(speaker) => match lower.as_str() {
                "turnon" | "enable" | "start" => {
                    if speaker.killed {
                        return;
                    }
                    speaker.enabled = true;
                    let delay = if speaker.delay_max > 0.0 {
                        next_range(&mut speaker.rng, speaker.delay_min, speaker.delay_max)
                    } else {
                        0.0
                    };
                    speaker.next_in = delay;
                    // Speak once immediately on TurnOn.
                    self.speaker_speak(entity, ent, speaker);
                }
                "turnoff" | "disable" | "stop" => {
                    speaker.enabled = false;
                    self.fire_output(entity, "OnEndSpeak", None, activator);
                }
                "toggle" => {
                    speaker.enabled = !speaker.enabled;
                    if speaker.enabled && !speaker.killed {
                        self.speaker_speak(entity, ent, speaker);
                    }
                }
                "kill" => {
                    speaker.enabled = false;
                    speaker.killed = true;
                }
                _ => {}
            },
            StoryState::Ambient(ambient) => match lower.as_str() {
                "playsound" | "start" | "trigger" => {
                    if ambient.killed {
                        return;
                    }
                    ambient.playing = true;
                    let volume = ambient.volume;
                    let looping = ambient.looping;
                    let name = ambient.message.clone();
                    self.emit(StoryEvent::Sound {
                        name,
                        entity: Some(entity),
                        origin: ent.world_origin,
                        volume,
                        looping,
                    });
                }
                "stopsound" | "stop" => {
                    ambient.playing = false;
                    let name = ambient.message.clone();
                    self.emit(StoryEvent::SoundStop {
                        name,
                        entity: Some(entity),
                    });
                }
                "togglesound" | "toggle" => {
                    ambient.playing = !ambient.playing;
                    if ambient.playing {
                        let volume = ambient.volume;
                        let looping = ambient.looping;
                        let name = ambient.message.clone();
                        self.emit(StoryEvent::Sound {
                            name,
                            entity: Some(entity),
                            origin: ent.world_origin,
                            volume,
                            looping,
                        });
                    } else {
                        let name = ambient.message.clone();
                        self.emit(StoryEvent::SoundStop {
                            name,
                            entity: Some(entity),
                        });
                    }
                }
                "pitch" => {
                    if let Some(v) = parse_f32(param_trim) {
                        ambient.pitch = v.clamp(1.0, 255.0);
                    }
                }
                "volume" => {
                    if let Some(v) = parse_f32(param_trim) {
                        ambient.volume = v.clamp(0.0, 1.0);
                    }
                }
                "fadeout" | "kill" => {
                    ambient.playing = false;
                    if lower == "kill" {
                        ambient.killed = true;
                    }
                    let name = ambient.message.clone();
                    self.emit(StoryEvent::SoundStop {
                        name,
                        entity: Some(entity),
                    });
                }
                _ => {}
            },
            StoryState::EnvMessage(msg) => match lower.as_str() {
                "showmessage" | "display" | "trigger" | "start" => {
                    let message = msg.message.clone();
                    if let Some(chapter) = chapter_title_from_message(&message) {
                        self.chapter = Some(chapter);
                        self.objective = Some(chapter.objective.to_string());
                        self.chapter_titles += 1;
                        self.emit(StoryEvent::ChapterTitle {
                            index: chapter.index,
                            title: chapter.title.to_string(),
                            objective: chapter.objective.to_string(),
                        });
                        self.emit(StoryEvent::ObjectiveChanged {
                            objective: chapter.objective.to_string(),
                        });
                        self.fire_output(entity, "OnMessageShown", None, activator);
                    } else {
                        let caption = default_caption(Some(&message), None, None);
                        let speaker = speaker_label(
                            &ent.classname,
                            &ent.targetname,
                            Some(&message),
                            None,
                            ent.key_str("speaker"),
                        );
                        let volume = msg.volume;
                        self.emit(StoryEvent::EnvMessage {
                            entity,
                            message: message.clone(),
                            caption: caption.clone(),
                        });
                        self.emit(StoryEvent::Sound {
                            name: message.clone(),
                            entity: Some(entity),
                            origin: ent.world_origin,
                            volume,
                            looping: false,
                        });
                        let duration = estimate_duration(&caption);
                        self.speak(
                            speaker,
                            caption,
                            Some(message),
                            None,
                            duration,
                            Some(entity),
                            ent.world_origin,
                        );
                    }
                }
                _ => {}
            },
            StoryState::GameText(text) => match lower.as_str() {
                "display" | "show" | "trigger" | "start" => {
                    let message = if param_trim.is_empty() {
                        text.message.clone()
                    } else {
                        param_trim.to_string()
                    };
                    self.game_texts += 1;
                    self.emit(StoryEvent::GameText {
                        entity,
                        text: message,
                        channel: text.channel,
                        duration: text.hold_time,
                    });
                }
                _ => {}
            },
            StoryState::Scene(scene) => match lower.as_str() {
                "start" | "begin" => {
                    if scene.killed || scene.active {
                        return;
                    }
                    scene.active = true;
                    scene.paused = false;
                    scene.elapsed = 0.0;
                    scene.started_count += 1;
                    self.scenes_started += 1;
                    self.emit(StoryEvent::Scene {
                        entity,
                        scene_file: scene.scene_file.clone(),
                        phase: ScenePhase::Start,
                        actors: scene.actors.clone(),
                        duration: scene.duration,
                    });
                    self.fire_output(entity, "OnStart", None, activator);
                    if scene.duration <= 0.0 {
                        self.complete_scene(entity, scene, activator);
                    }
                }
                "cancel" | "stop" => {
                    if scene.active {
                        scene.active = false;
                        scene.paused = false;
                        self.emit(StoryEvent::Scene {
                            entity,
                            scene_file: scene.scene_file.clone(),
                            phase: ScenePhase::Cancelled,
                            actors: scene.actors.clone(),
                            duration: scene.elapsed,
                        });
                        self.fire_output(entity, "OnCanceled", None, activator);
                    }
                }
                "pause" => {
                    if scene.active && !scene.paused {
                        scene.paused = true;
                        self.emit(StoryEvent::Scene {
                            entity,
                            scene_file: scene.scene_file.clone(),
                            phase: ScenePhase::Paused,
                            actors: scene.actors.clone(),
                            duration: scene.duration,
                        });
                    }
                }
                "resume" => {
                    if scene.active && scene.paused {
                        scene.paused = false;
                        self.emit(StoryEvent::Scene {
                            entity,
                            scene_file: scene.scene_file.clone(),
                            phase: ScenePhase::Resumed,
                            actors: scene.actors.clone(),
                            duration: scene.duration,
                        });
                    }
                }
                "kill" => {
                    if scene.active {
                        scene.active = false;
                        scene.paused = false;
                        self.emit(StoryEvent::Scene {
                            entity,
                            scene_file: scene.scene_file.clone(),
                            phase: ScenePhase::Cancelled,
                            actors: scene.actors.clone(),
                            duration: scene.elapsed,
                        });
                    }
                    scene.killed = true;
                }
                "trigger" | "triggerevent" | "scriptevent" | "interjectresponse" => {
                    let n = param_trim.parse::<u32>().unwrap_or(1).clamp(1, 8);
                    self.fire_output(entity, &format!("OnTrigger{n}"), None, activator);
                    self.fire_output(entity, &format!("OnTrigger{n:02}"), None, activator);
                    self.emit(StoryEvent::SceneTrigger { entity, index: n });
                }
                _ => {}
            },
            StoryState::LogicBranch(branch) => match lower.as_str() {
                "setvalue" => {
                    if let Some(v) = parse_f32(param_trim) {
                        branch.value = v;
                    }
                }
                "setvaluetest" => {
                    if let Some(v) = parse_f32(param_trim) {
                        branch.value = v;
                    }
                    self.fire_branch_test(entity, branch, activator);
                }
                "test" => self.fire_branch_test(entity, branch, activator),
                "toggle" => branch.value = if branch.value != 0.0 { 0.0 } else { 1.0 },
                "toggletest" => {
                    branch.value = if branch.value != 0.0 { 0.0 } else { 1.0 };
                    self.fire_branch_test(entity, branch, activator);
                }
                "enable" => branch.enabled = true,
                "disable" => branch.enabled = false,
                "kill" => branch.killed = true,
                _ => {}
            },
            StoryState::LogicCompare(compare) => match lower.as_str() {
                "setvalue" => {
                    if let Some(v) = parse_f32(param_trim) {
                        compare.value = v;
                    }
                }
                "setcomparevalue" => {
                    if let Some(v) = parse_f32(param_trim) {
                        compare.compare_value = v;
                    }
                }
                "setvaluecompare" => {
                    if let Some(v) = parse_f32(param_trim) {
                        compare.value = v;
                    }
                    self.fire_compare(entity, compare, activator);
                }
                "compare" | "test" => self.fire_compare(entity, compare, activator),
                "enable" => compare.enabled = true,
                "disable" => compare.enabled = false,
                "kill" => compare.killed = true,
                _ => {}
            },
            StoryState::MeasureMovement(measure) => match lower.as_str() {
                "setmeasuretarget" => measure.measure_target = param_trim.to_string(),
                "setmeasurereference" => measure.measure_reference = param_trim.to_string(),
                "settargetreference" => measure.target_reference = param_trim.to_string(),
                "settarget" => measure.target = param_trim.to_string(),
                "settargetscale" => {
                    if let Some(v) = parse_f32(param_trim) {
                        measure.scale = v;
                    }
                }
                "enable" => measure.enabled = true,
                "disable" => measure.enabled = false,
                "kill" => measure.enabled = false,
                _ => {}
            },
            StoryState::Proximity(prox) => match lower.as_str() {
                "enable" => prox.enabled = true,
                "disable" => prox.enabled = false,
                "toggle" => prox.enabled = !prox.enabled,
                "setradius" => {
                    if let Some(v) = parse_f32(param_trim) {
                        prox.radius = v.max(0.0);
                    }
                }
                "kill" => prox.killed = true,
                _ => {}
            },
            StoryState::MathRemap(remap) => match lower.as_str() {
                "invalue" | "setvalue" | "value" => {
                    if let Some(v) = parse_f32(param_trim) {
                        let mapped = remap_value(v, remap);
                        remap.last_output = Some(mapped);
                        self.fire_output(
                            entity,
                            "OutValue",
                            Some(&format_number(mapped)),
                            activator,
                        );
                    }
                }
                "setin1" => remap.in1 = parse_f32(param_trim).unwrap_or(remap.in1),
                "setin2" => remap.in2 = parse_f32(param_trim).unwrap_or(remap.in2),
                "setout1" => remap.out1 = parse_f32(param_trim).unwrap_or(remap.out1),
                "setout2" => remap.out2 = parse_f32(param_trim).unwrap_or(remap.out2),
                _ => {}
            },
            StoryState::PlayMovie(movie) => match lower.as_str() {
                "playmovie" | "start" | "trigger" => {
                    let name = if param_trim.is_empty() {
                        movie.movie.clone()
                    } else {
                        param_trim.to_string()
                    };
                    self.emit(StoryEvent::PlayMovie {
                        entity,
                        movie: name,
                    });
                    self.fire_output(entity, "OnPlayMovie", None, activator);
                }
                _ => {}
            },
            StoryState::PointTemplate(template) => match lower.as_str() {
                "forcespawn" | "spawn" => {
                    if template.killed {
                        return;
                    }
                    template.spawn_count += 1;
                    let names =
                        resolved_template_names(entities, Some(entity), template.names.clone());
                    let origin = ent.world_origin;
                    let angles = ent.angles;
                    self.emit(StoryEvent::TemplateSpawn {
                        entity,
                        templates: names.clone(),
                        origin,
                        angles,
                    });
                    self.template_requests.push(TemplateSpawnRequest {
                        caller: entity,
                        template_entity: Some(entity),
                        templates: names.clone(),
                        origin,
                        angles,
                        activator,
                        by_maker: false,
                    });
                    self.fire_output(entity, "OnEntitySpawned", Some(&names.join(",")), activator);
                }
                "kill" => template.killed = true,
                _ => {}
            },
            StoryState::EntityMaker(maker) => match lower.as_str() {
                "forcespawn" | "spawn" | "forcespawnatentity" | "forcespawnatposition" => {
                    if maker.killed {
                        return;
                    }
                    maker.spawn_count += 1;
                    let template_id =
                        entities
                            .find_by_name(&maker.template)
                            .into_iter()
                            .find(|id| {
                                entities.entity(*id).is_some_and(|e| {
                                    e.classname.eq_ignore_ascii_case("point_template")
                                })
                            });
                    let names = resolved_template_names(
                        entities,
                        template_id,
                        template_names_for(entities, &maker.template),
                    );
                    let mut origin = ent.world_origin;
                    let mut angles = ent.angles;
                    if lower == "forcespawnatentity" && !param_trim.is_empty() {
                        let target = entities
                            .find_by_name(param_trim)
                            .into_iter()
                            .find(|id| !entities.is_template_source(*id))
                            .or_else(|| entities.find_by_name(param_trim).first().copied());
                        if let Some(target) = target.and_then(|id| entities.entity(id)) {
                            origin = target.world_origin;
                            angles = target.angles;
                        }
                    } else if lower == "forcespawnatposition"
                        && let Some((pos, parsed_angles)) = parse_spawn_position_param(param_trim)
                    {
                        origin = pos;
                        if let Some(parsed) = parsed_angles {
                            angles = parsed;
                        }
                    }
                    self.emit(StoryEvent::TemplateSpawn {
                        entity,
                        templates: names.clone(),
                        origin,
                        angles,
                    });
                    self.template_requests.push(TemplateSpawnRequest {
                        caller: entity,
                        template_entity: template_id,
                        templates: names.clone(),
                        origin,
                        angles,
                        activator,
                        by_maker: true,
                    });
                    self.fire_output(entity, "OnEntitySpawned", None, activator);
                    if let Some(template_id) = template_id {
                        self.fire_output(
                            template_id,
                            "OnEntitySpawned",
                            Some(&names.join(",")),
                            activator,
                        );
                    }
                }
                "kill" => maker.killed = true,
                _ => {}
            },
            StoryState::ClientCommand => {
                if matches!(lower.as_str(), "command" | "commands" | "trigger" | "start") {
                    let command = param_trim.to_string();
                    self.commands_emitted += 1;
                    self.emit(StoryEvent::ClientCommand { entity, command });
                }
            }
            StoryState::ServerCommand => {
                if matches!(lower.as_str(), "command" | "commands" | "trigger" | "start") {
                    let command = param_trim.to_string();
                    self.commands_emitted += 1;
                    self.emit(StoryEvent::ServerCommand { entity, command });
                }
            }
            StoryState::GameEnd => {
                if matches!(lower.as_str(), "endgame" | "trigger" | "start") {
                    self.game_ended = true;
                    self.objective = Some(crate::campaign::CREDITS_OBJECTIVE.to_string());
                    self.emit(StoryEvent::GameEnd { entity });
                    self.emit(StoryEvent::ObjectiveChanged {
                        objective: crate::campaign::CREDITS_OBJECTIVE.to_string(),
                    });
                    self.fire_output(entity, "OnEndGame", None, activator);
                }
            }
            StoryState::EnvCredits(credits) => match lower.as_str() {
                "rollcredits" | "rolloutrocredits" => {
                    if !credits.killed && !credits.rolling && !credits.fired {
                        credits.rolling = true;
                        credits.elapsed = 0.0;
                        credits.duration = ENV_CREDITS_ROLL_SECS;
                    }
                }
                "showlogo" | "hidelogo" => {}
                "cancelcredits" | "cancel" => {
                    credits.rolling = false;
                    credits.elapsed = 0.0;
                }
                "kill" => {
                    credits.killed = true;
                    credits.rolling = false;
                }
                _ => {}
            },
            StoryState::Trigger(trigger) => {
                self.handle_trigger_input(entity, trigger, &lower, param_trim, activator, entities);
            }
            StoryState::FuncBrush(brush) => match lower.as_str() {
                "enable" | "turnon" => {
                    if !brush.killed && !brush.enabled {
                        brush.enabled = true;
                        let solid = brush.solidity != 0;
                        self.emit(StoryEvent::BrushState {
                            entity,
                            enabled: true,
                            solid,
                        });
                        self.fire_output(entity, "OnEnabled", None, activator);
                    }
                }
                "disable" | "turnoff" => {
                    if brush.enabled {
                        brush.enabled = false;
                        let solid = brush.solidity != 0;
                        self.emit(StoryEvent::BrushState {
                            entity,
                            enabled: false,
                            solid,
                        });
                        self.fire_output(entity, "OnDisabled", None, activator);
                    }
                }
                "toggle" => {
                    if !brush.killed {
                        brush.enabled = !brush.enabled;
                        let solid = brush.solidity != 0;
                        self.emit(StoryEvent::BrushState {
                            entity,
                            enabled: brush.enabled,
                            solid,
                        });
                    }
                }
                "kill" | "clearparent" => {
                    if lower == "kill" {
                        brush.killed = true;
                        brush.enabled = false;
                    }
                }
                "setsolid" | "setsolidity" => {
                    brush.solidity = if lower == "setsolid"
                        && matches!(
                            param_trim.to_ascii_lowercase().as_str(),
                            "0" | "false" | "nosolid" | "notsolid"
                        ) {
                        0
                    } else {
                        2
                    };
                }
                _ => {}
            },
        }
    }

    fn speaker_speak(&mut self, entity: EntityId, ent: &Entity, speaker: &mut SpeakerState) {
        speaker.spoke_count += 1;
        let concept = if speaker.concept.is_empty() {
            None
        } else {
            Some(speaker.concept.clone())
        };
        let caption = default_caption(None, concept.as_deref(), None);
        let speaker_name = speaker.speaker_name.clone();
        self.speak(
            speaker_name,
            caption,
            concept.clone(),
            concept,
            estimate_duration(&speaker.concept),
            Some(entity),
            ent.world_origin,
        );
        self.fire_output(entity, "OnBeginSpeak", None, entity);
    }

    fn fire_branch_test(
        &mut self,
        entity: EntityId,
        branch: &LogicBranchState,
        activator: EntityId,
    ) {
        if !branch.enabled || branch.killed {
            return;
        }
        let truthy = branch.value != 0.0;
        let out = if truthy { "OnTrue" } else { "OnFalse" };
        self.fire_output(entity, out, None, activator);
        let value_text = format_number(branch.value);
        self.fire_output(entity, "OutValue", Some(&value_text), activator);
    }

    fn fire_compare(&mut self, entity: EntityId, compare: &LogicCompareState, activator: EntityId) {
        if !compare.enabled || compare.killed {
            return;
        }
        let eps = 1e-5;
        if (compare.value - compare.compare_value).abs() <= eps {
            self.fire_output(entity, "OnEqualTo", None, activator);
        } else {
            self.fire_output(entity, "OnNotEqualTo", None, activator);
        }
        if compare.value > compare.compare_value + eps {
            self.fire_output(entity, "OnGreaterThan", None, activator);
        } else if compare.value < compare.compare_value - eps {
            self.fire_output(entity, "OnLessThan", None, activator);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_sequence_event(
        &mut self,
        sequence_entity: EntityId,
        seq: &SequenceState,
        actor: EntityId,
        phase: SequencePhase,
        waiting: bool,
        origin: Option<Vec3>,
        angles: Option<[f32; 3]>,
        duration: f32,
    ) {
        self.emit(StoryEvent::NpcSequence {
            entity: actor,
            sequence_entity,
            actor_name: seq.actor_name.clone(),
            action: seq.action.clone(),
            idle: seq.idle.clone(),
            post_idle: seq.post_idle.clone(),
            waiting,
            loop_action: seq.loop_action,
            loop_post_idle: seq.loop_post_idle,
            move_to: seq.move_to,
            phase,
            origin,
            angles,
            duration,
        });
    }

    fn complete_sequence(
        &mut self,
        entity: EntityId,
        seq: &mut SequenceState,
        activator: EntityId,
    ) {
        if !matches!(seq.phase, SeqPhase::Playing) {
            return;
        }
        seq.phase = SeqPhase::Idle;
        seq.completed_count += 1;
        self.sequences_completed += 1;
        seq.post_idle_active = seq
            .post_idle
            .as_deref()
            .is_some_and(|name| !name.trim().is_empty())
            || seq.loop_post_idle;
        let actor = seq.actor.unwrap_or(entity);
        self.emit_sequence_event(
            entity,
            seq,
            actor,
            SequencePhase::End,
            false,
            None,
            None,
            seq.duration,
        );
        self.remove_sequence_lock(entity);
        self.fire_output(entity, "OnEndSequence", None, activator);
    }

    fn complete_scene(&mut self, entity: EntityId, scene: &mut SceneState, activator: EntityId) {
        scene.active = false;
        scene.paused = false;
        scene.completed_count += 1;
        self.scenes_completed += 1;
        self.emit(StoryEvent::Scene {
            entity,
            scene_file: scene.scene_file.clone(),
            phase: ScenePhase::Completed,
            actors: scene.actors.clone(),
            duration: scene.duration,
        });
        self.fire_output(entity, "OnCompletion", None, activator);
    }

    fn stop_viewcontrol(
        &mut self,
        entity: EntityId,
        vc: &mut ViewControlState,
        activator: EntityId,
        fire_output: bool,
    ) {
        if !vc.active && self.viewcontrol != Some(entity) {
            return;
        }
        vc.active = false;
        if self.viewcontrol == Some(entity) {
            self.viewcontrol = None;
            self.camera_override = None;
            self.emit(StoryEvent::CameraOverride {
                active: false,
                entity,
                eye: Vec3::ZERO,
                forward: Vec3::X,
                fov_deg: 0.0,
            });
        }
        self.emit_lock_change();
        if fire_output {
            self.fire_output(entity, "OnEndFollow", None, activator);
        }
    }

    fn handle_trigger_input(
        &mut self,
        entity: EntityId,
        trigger: &mut StoryTriggerState,
        lower: &str,
        param: &str,
        activator: EntityId,
        _entities: &EntitySystem,
    ) {
        match lower {
            "enable" => {
                if !trigger.killed {
                    trigger.enabled = true;
                }
            }
            "disable" | "disableandendtouch" => {
                trigger.enabled = false;
                trigger.touching.clear();
            }
            "toggle" => {
                trigger.enabled = !trigger.enabled;
                if !trigger.enabled {
                    trigger.touching.clear();
                }
            }
            "trigger" | "touch" => {
                if trigger.enabled && !trigger.killed {
                    self.fire_trigger_once(entity, trigger, activator, true);
                }
            }
            "endtouch" => {
                trigger.touching.clear();
            }
            "settarget" => {
                if trigger.kind == StoryTriggerKind::Look {
                    trigger.look_target = param.to_string();
                } else if trigger.kind == StoryTriggerKind::Teleport {
                    trigger.destination = param.to_string();
                }
            }
            "setlooktime" => {
                if let Some(v) = parse_f32(param) {
                    trigger.look_time = v.max(0.0);
                }
            }
            "setgravity" => {
                if let Some(v) = parse_f32(param) {
                    trigger.gravity = v;
                }
            }
            "kill" => {
                trigger.killed = true;
                trigger.enabled = false;
            }
            _ => {}
        }
    }

    fn fire_trigger_once(
        &mut self,
        entity: EntityId,
        trigger: &mut StoryTriggerState,
        activator: EntityId,
        once: bool,
    ) {
        trigger.fired_count += 1;
        self.triggers_fired += 1;
        if once {
            trigger.fired_once = true;
            trigger.enabled = false;
        }
        self.fire_output(entity, "OnTrigger", None, activator);
    }

    // ---- Tick --------------------------------------------------------------

    /// Advance the story runtime by `dt` seconds.
    pub fn tick(&mut self, dt: f32, entities: &EntitySystem, ctx: &StoryTickContext<'_>) {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(1.0)
        } else {
            0.0
        };
        self.time += dt;
        self.process_scheduled_outputs();

        // Dialogue queue advance (interruptible entity dialogue first, then
        // the non-blocking intro narration queue).
        let d = self.dialogue.tick(dt);
        if let Some(started) = &d.started {
            self.emit_dialogue_started(started);
        }
        let n = self.narration.tick(dt);
        if let Some(started) = &n.started {
            self.emit_dialogue_started(started);
        }
        if (d.ended.is_some() || n.ended.is_some())
            && !self.dialogue.is_active()
            && !self.narration.is_active()
        {
            self.emit(StoryEvent::SubtitleCleared);
        }

        self.tick_env(dt);

        let ids: Vec<EntityId> = self.states.keys().copied().collect();
        let mut event_actions: Vec<StoryEvent> = Vec::new();
        for id in ids {
            let Some(mut state) = self.states.remove(&id) else {
                continue;
            };
            self.tick_state(id, &mut state, dt, entities, ctx, &mut event_actions);
            self.states.insert(id, state);
        }
        for event in event_actions {
            self.emit(event);
        }
        self.process_scheduled_outputs();
        self.emit_lock_change();
    }

    fn tick_env(&mut self, dt: f32) {
        // Fade: phase 1 fade in, 2 hold, 3 fade out.
        if self.fade.phase != 0 {
            self.fade.elapsed += dt;
            let duration = self.fade.duration.max(1e-4);
            match self.fade.phase {
                1 => {
                    let t = (self.fade.elapsed / duration).clamp(0.0, 1.0);
                    self.fade.alpha = self.fade.from + (self.fade.to - self.fade.from) * t;
                    if self.fade.elapsed + 1e-6 >= duration {
                        self.fade.alpha = self.fade.to;
                        if self.fade.fade_back && self.fade.hold > 0.0 {
                            self.fade.phase = 2;
                            self.fade.elapsed = 0.0;
                        } else {
                            self.fade.phase = 0;
                        }
                    }
                }
                2 => {
                    if self.fade.elapsed + 1e-6 >= self.fade.hold {
                        self.fade.phase = 3;
                        self.fade.elapsed = 0.0;
                        self.fade.from = self.fade.alpha;
                        self.fade.to = 0.0;
                    }
                }
                3 => {
                    let t = (self.fade.elapsed / duration).clamp(0.0, 1.0);
                    self.fade.alpha = self.fade.from * (1.0 - t);
                    if self.fade.elapsed + 1e-6 >= duration {
                        self.fade.alpha = 0.0;
                        self.fade.phase = 0;
                    }
                }
                _ => {}
            }
        }
        // Flash decay.
        if self.flash.active {
            self.flash.elapsed += dt;
            if self.flash.elapsed >= self.flash.duration {
                self.flash.active = false;
            }
        }
        // Shakes decay.
        if !self.shakes.is_empty() {
            for shake in &mut self.shakes {
                shake.elapsed += dt;
            }
            self.shakes
                .retain(|s| s.duration <= 0.0 || s.elapsed < s.duration);
        }
        // Color correction weight blend.
        for state in self.states.values_mut() {
            let StoryState::ColorCorrection(entry) = state else {
                continue;
            };
            if entry.fade_duration <= 0.0 {
                entry.weight = entry.target_weight;
            } else {
                let step = (entry.max_weight.max(1.0) / entry.fade_duration) * dt;
                if entry.weight < entry.target_weight {
                    entry.weight = (entry.weight + step).min(entry.target_weight);
                } else if entry.weight > entry.target_weight {
                    entry.weight = (entry.weight - step).max(entry.target_weight);
                }
            }
        }
    }

    fn tick_state(
        &mut self,
        entity: EntityId,
        state: &mut StoryState,
        dt: f32,
        entities: &EntitySystem,
        ctx: &StoryTickContext<'_>,
        actions: &mut Vec<StoryEvent>,
    ) {
        match state {
            StoryState::Sequence(seq) => {
                if matches!(seq.phase, SeqPhase::Playing) {
                    seq.elapsed += dt;
                    if !seq.loop_action && seq.elapsed + 1e-6 >= seq.duration {
                        self.complete_sequence(entity, seq, entity);
                    }
                }
            }
            StoryState::AiGoal(goal) => {
                if goal.active && !goal.killed {
                    goal.elapsed += dt;
                    if goal.elapsed + 1e-6 >= goal.duration {
                        goal.active = false;
                        goal.achieved = true;
                        actions.push(StoryEvent::AiGoal {
                            entity,
                            goal: goal.goal.clone(),
                            achieved: true,
                        });
                        self.fire_output(entity, "OnGoalAchieved", None, entity);
                    }
                }
            }
            StoryState::ViewControl(vc) => {
                if vc.active && !vc.killed {
                    vc.elapsed += dt;
                    if let Some(ent) = entities.entity(entity) {
                        let cam = compute_viewcontrol_camera(
                            ent,
                            &vc.target_name,
                            &vc.attachment,
                            vc.fov_deg,
                            entities,
                        );
                        if self.camera_override != Some(cam) {
                            self.camera_override = Some(cam);
                        }
                    }
                    if vc.wait > 0.0 && vc.elapsed + 1e-6 >= vc.wait {
                        self.stop_viewcontrol(entity, vc, entity, true);
                    }
                }
            }
            StoryState::Speaker(speaker) => {
                if speaker.enabled && !speaker.killed && speaker.delay_max > 0.0 {
                    speaker.next_in -= dt;
                    if speaker.next_in <= 0.0 {
                        if let Some(ent) = entities.entity(entity) {
                            self.speaker_speak(entity, ent, speaker);
                        }
                        speaker.next_in =
                            next_range(&mut speaker.rng, speaker.delay_min, speaker.delay_max);
                    }
                }
            }
            StoryState::Scene(scene) => {
                if scene.active && !scene.paused && !scene.killed {
                    scene.elapsed += dt;
                    if scene.elapsed + 1e-6 >= scene.duration {
                        self.complete_scene(entity, scene, entity);
                    }
                }
            }
            StoryState::MeasureMovement(measure) => {
                if measure.enabled && !measure.target.is_empty() {
                    let measure_target = first_origin(entities, &measure.measure_target);
                    let measure_ref = first_origin(entities, &measure.measure_reference);
                    let target_ref = first_origin(entities, &measure.target_reference);
                    if let (Some(mt), Some(mr), Some(tr)) =
                        (measure_target, measure_ref, target_ref)
                    {
                        let origin = tr + (mt - mr) * measure.scale;
                        let changed = measure
                            .last_origin
                            .is_none_or(|last| (last - origin).length_squared() > 1e-4);
                        if changed
                            && let Some(target_id) =
                                entities.find_by_name(&measure.target).first().copied()
                        {
                            measure.last_origin = Some(origin);
                            actions.push(StoryEvent::MoveEntity {
                                entity: target_id,
                                origin,
                                angles: measure.last_angles,
                            });
                        }
                    }
                }
            }
            StoryState::Proximity(prox) => {
                if prox.enabled && !prox.killed {
                    let probe = if let Some(name) = &prox.target_name {
                        first_origin(entities, name)
                    } else {
                        ctx.player.map(|p| p.position)
                    };
                    if let Some(pos) = probe {
                        let inside =
                            (pos - prox.center).length_squared() <= prox.radius * prox.radius;
                        if inside != prox.inside {
                            prox.inside = inside;
                            actions.push(StoryEvent::Proximity { entity, inside });
                            if inside {
                                self.fire_output(entity, "OnFoundTarget", None, entity);
                            } else {
                                self.fire_output(entity, "OnLostTarget", None, entity);
                            }
                        }
                    }
                }
            }
            StoryState::EnvShake(shake) => {
                if shake.active {
                    shake.active = false;
                }
            }
            StoryState::EnvCredits(credits) => {
                if credits.rolling && !credits.killed && !credits.fired {
                    credits.elapsed += dt;
                    if credits.elapsed + 1e-6 >= credits.duration {
                        credits.rolling = false;
                        credits.fired = true;
                        self.fire_output(entity, "OnCreditsDone", None, entity);
                    }
                }
            }
            StoryState::Trigger(trigger) => {
                self.tick_trigger(entity, trigger, dt, entities, ctx, actions);
            }
            _ => {}
        }
    }

    fn tick_trigger(
        &mut self,
        entity: EntityId,
        trigger: &mut StoryTriggerState,
        dt: f32,
        entities: &EntitySystem,
        ctx: &StoryTickContext<'_>,
        actions: &mut Vec<StoryEvent>,
    ) {
        if trigger.killed {
            return;
        }
        if trigger.kind == StoryTriggerKind::Auto {
            if trigger.enabled && !trigger.fired_once {
                trigger.fired_once = true;
                trigger.fired_count += 1;
                self.triggers_fired += 1;
                self.fire_output(entity, "OnTrigger", None, entity);
            }
            return;
        }
        if !trigger.enabled {
            trigger.touching.clear();
            return;
        }
        let Some(volume) = trigger.volume else {
            return;
        };
        let spawn_flags = entities.entity(entity).map(|e| e.spawn_flags).unwrap_or(0);
        let allow_player = spawn_flags == 0 || spawn_flags & (0x01 | 0x40) != 0;
        let allow_npcs = spawn_flags == 0 || spawn_flags & (0x02 | 0x40) != 0;

        let player_inside = ctx.player.is_some_and(|p| {
            if !allow_player {
                return false;
            }
            let a = p.position + p.hull.mins.min(p.hull.maxs);
            let b = p.position + p.hull.mins.max(p.hull.maxs);
            volume.intersects_aabb(a, b)
        });
        let mut npc_inside = false;
        if allow_npcs {
            for npc in ctx.npcs {
                if !npc.alive {
                    continue;
                }
                let a = npc.position + npc.hull.mins.min(npc.hull.maxs);
                let b = npc.position + npc.hull.mins.max(npc.hull.maxs);
                if volume.intersects_aabb(a, b) {
                    npc_inside = true;
                    break;
                }
            }
        }
        let any_inside = player_inside || npc_inside;
        let (aabb_min, aabb_max) = volume.aabb();
        let center = (aabb_min + aabb_max) * 0.5;
        let half_extents = (aabb_max - aabb_min) * 0.5;

        match trigger.kind {
            StoryTriggerKind::Look => {
                let Some(player) = ctx.player else {
                    return;
                };
                let target_pos = if trigger.look_target.is_empty() {
                    None
                } else {
                    entities
                        .find_by_name(&trigger.look_target)
                        .first()
                        .copied()
                        .and_then(|id| entities.entity(id))
                        .map(entity_center)
                };
                let looking = match (player_inside, target_pos) {
                    (true, Some(target)) => {
                        let to_target = target - player.eye;
                        let dist = to_target.length();
                        if dist <= 1e-4 {
                            false
                        } else {
                            let forward = if player.forward.length_squared() > 1e-6 {
                                player.forward.normalize()
                            } else {
                                Vec3::X
                            };
                            let angle = (forward.dot(to_target / dist))
                                .clamp(-1.0, 1.0)
                                .acos()
                                .to_degrees();
                            angle <= trigger.field_of_view.max(1.0) * 0.5
                        }
                    }
                    _ => false,
                };
                if player_inside {
                    trigger.touch_elapsed += dt;
                    if let Some(timeout) = trigger.timeout
                        && !trigger.timeout_fired
                        && trigger.touch_elapsed + 1e-6 >= timeout
                    {
                        trigger.timeout_fired = true;
                        self.triggers_fired += 1;
                        self.fire_output(entity, "OnTimeout", None, PLAYER_ENTITY);
                    }
                } else {
                    trigger.touch_elapsed = 0.0;
                    trigger.look_elapsed = 0.0;
                }
                if looking {
                    trigger.look_elapsed += dt;
                    if trigger.look_elapsed + 1e-6 >= trigger.look_time {
                        trigger.look_elapsed = 0.0;
                        trigger.fired_count += 1;
                        self.triggers_fired += 1;
                        self.fire_output(entity, "OnTrigger", None, PLAYER_ENTITY);
                        if spawn_flags & 0x01 != 0 {
                            trigger.enabled = false;
                            trigger.fired_once = true;
                        }
                    }
                } else {
                    trigger.look_elapsed = 0.0;
                }
            }
            StoryTriggerKind::Gravity => {
                if player_inside != trigger.touching.contains(&PLAYER_ENTITY) {
                    if player_inside {
                        trigger.touching.insert(PLAYER_ENTITY);
                        self.player_gravity_scale = trigger.gravity;
                        actions.push(StoryEvent::Gravity {
                            entity,
                            scale: trigger.gravity,
                            inside: true,
                        });
                        self.fire_output(entity, "OnStartTouch", None, PLAYER_ENTITY);
                        self.fire_output(entity, "OnTrigger", None, PLAYER_ENTITY);
                    } else {
                        trigger.touching.remove(&PLAYER_ENTITY);
                        self.player_gravity_scale = 1.0;
                        actions.push(StoryEvent::Gravity {
                            entity,
                            scale: 1.0,
                            inside: false,
                        });
                        self.fire_output(entity, "OnEndTouch", None, PLAYER_ENTITY);
                    }
                }
            }
            StoryTriggerKind::PhysicsTrap => {
                if any_inside && !trigger.touching.contains(&PLAYER_ENTITY) {
                    trigger.touching.insert(PLAYER_ENTITY);
                    trigger.fired_count += 1;
                    self.triggers_fired += 1;
                    actions.push(StoryEvent::PhysicsTrap {
                        entity,
                        center,
                        half_extents,
                        dissolve_type: trigger.dissolve_type,
                    });
                    self.fire_output(entity, "OnStartTouch", None, PLAYER_ENTITY);
                    self.fire_output(entity, "OnTrigger", None, PLAYER_ENTITY);
                } else if !any_inside && trigger.touching.contains(&PLAYER_ENTITY) {
                    trigger.touching.remove(&PLAYER_ENTITY);
                    self.fire_output(entity, "OnEndTouch", None, PLAYER_ENTITY);
                }
            }
            StoryTriggerKind::Remove => {
                let mut entered = false;
                if player_inside && trigger.touching.insert(PLAYER_ENTITY) {
                    entered = true;
                }
                for npc in ctx.npcs {
                    if npc.alive && trigger.touching.insert(npc.id) {
                        entered = true;
                    }
                }
                if player_inside || npc_inside {
                    trigger.touching.retain(|id| {
                        if *id == PLAYER_ENTITY {
                            player_inside
                        } else {
                            ctx.npcs.iter().any(|n| {
                                n.id == *id && n.alive && {
                                    let a = n.position + n.hull.mins.min(n.hull.maxs);
                                    let b = n.position + n.hull.mins.max(n.hull.maxs);
                                    volume.intersects_aabb(a, b)
                                }
                            })
                        }
                    });
                }
                if entered {
                    trigger.fired_count += 1;
                    self.triggers_fired += 1;
                    actions.push(StoryEvent::RemoveEntities {
                        entity,
                        center,
                        half_extents,
                    });
                    self.fire_output(entity, "OnStartTouch", None, PLAYER_ENTITY);
                    self.fire_output(entity, "OnTrigger", None, PLAYER_ENTITY);
                }
                // End-touch for actors that left.
                if !player_inside && trigger.touching.remove(&PLAYER_ENTITY) {
                    self.fire_output(entity, "OnEndTouch", None, PLAYER_ENTITY);
                }
                let leaving: Vec<EntityId> = trigger
                    .touching
                    .iter()
                    .copied()
                    .filter(|id| *id != PLAYER_ENTITY)
                    .filter(|id| {
                        !ctx.npcs.iter().any(|n| {
                            n.id == *id && n.alive && {
                                let a = n.position + n.hull.mins.min(n.hull.maxs);
                                let b = n.position + n.hull.mins.max(n.hull.maxs);
                                volume.intersects_aabb(a, b)
                            }
                        })
                    })
                    .collect();
                for id in leaving {
                    trigger.touching.remove(&id);
                    self.fire_output(entity, "OnEndTouch", None, id);
                }
            }
            StoryTriggerKind::Teleport => {
                if player_inside != trigger.touching.contains(&PLAYER_ENTITY) {
                    if player_inside {
                        trigger.touching.insert(PLAYER_ENTITY);
                        trigger.fired_count += 1;
                        self.triggers_fired += 1;
                        let (destination, yaw_deg, pitch_deg) = entities
                            .find_by_name(&trigger.destination)
                            .first()
                            .copied()
                            .and_then(|id| entities.entity(id))
                            .map(|dest| (dest.world_origin, dest.angles[1], dest.angles[0]))
                            .unwrap_or((center, 0.0, 0.0));
                        actions.push(StoryEvent::TeleportPlayer {
                            entity,
                            target: trigger.destination.clone(),
                            destination,
                            yaw_deg,
                            pitch_deg,
                            preserve_velocity: trigger.preserve_velocity,
                        });
                        self.fire_output(entity, "OnStartTouch", None, PLAYER_ENTITY);
                        self.fire_output(entity, "OnTrigger", None, PLAYER_ENTITY);
                    } else {
                        trigger.touching.remove(&PLAYER_ENTITY);
                        self.fire_output(entity, "OnEndTouch", None, PLAYER_ENTITY);
                    }
                }
            }
            StoryTriggerKind::Auto => {}
        }
    }

    /// One-line story status for F2 / console logs.
    pub fn log_line(&self) -> String {
        let active_sequences = self
            .states
            .values()
            .filter(|s| matches!(s, StoryState::Sequence(seq) if matches!(seq.phase, SeqPhase::Playing)))
            .count();
        let active_scenes = self
            .states
            .values()
            .filter(|s| matches!(s, StoryState::Scene(sc) if sc.active))
            .count();
        format!(
            "[story] t={:.2} map={} chapter={} states={} seq_active={} seq={}/{} scenes={}/{} lock={} viewcam={} dialogue={} subtitle={:?} events={} outputs={} triggers={} fade={:.2} shake={:.2} flash={:.2} ended={}",
            self.time,
            if self.map_name.is_empty() {
                "-"
            } else {
                &self.map_name
            },
            self.chapter.map_or("-", |c| c.title),
            self.states.len(),
            active_sequences,
            self.sequences_completed,
            self.sequences_started,
            active_scenes,
            self.scenes_started,
            self.player_locked(),
            self.viewcontrol.is_some(),
            self.dialogue.active_len(),
            self.dialogue
                .current_subtitle()
                .unwrap_or_else(|| "-".to_string()),
            self.events_emitted,
            self.outputs_fired,
            self.triggers_fired,
            self.fade.alpha,
            self.shake_amplitude(),
            self.flash_alpha(),
            self.game_ended,
        )
    }

    /// Multi-line story dump for F4.
    pub fn dump_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        lines.push(self.log_line());
        let counts = self.class_counts();
        let summary = counts
            .iter()
            .map(|(name, n)| format!("{name}={n}"))
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("[story] classes: {summary}"));
        if let Some(ch) = self.chapter {
            lines.push(format!(
                "[story] chapter {} \"{}\" objective={:?}",
                ch.index, ch.title, self.objective
            ));
        }
        if let Some(cam) = self.camera_override {
            lines.push(format!(
                "[story] viewcontrol entity#{} eye=({:.1},{:.1},{:.1}) fwd=({:.2},{:.2},{:.2}) fov={:.1}",
                cam.entity.0, cam.eye.x, cam.eye.y, cam.eye.z, cam.forward.x, cam.forward.y, cam.forward.z, cam.fov_deg
            ));
        }
        if let Some(sub) = self.dialogue.current_subtitle() {
            lines.push(format!("[story] subtitle \"{sub}\""));
        }
        for state in self.states.values() {
            match state {
                StoryState::Sequence(seq) if matches!(seq.phase, SeqPhase::Playing) => {
                    lines.push(format!(
                        "[story] sequence active actor={} action={} elapsed={:.2}/{:.2} lock={}",
                        seq.actor_name, seq.action, seq.elapsed, seq.duration, seq.lock_player
                    ));
                }
                StoryState::Scene(scene) if scene.active => {
                    lines.push(format!(
                        "[story] scene active file={} actors={} elapsed={:.2}/{:.2} paused={}",
                        scene.scene_file,
                        scene.actors.join("|"),
                        scene.elapsed,
                        scene.duration,
                        scene.paused
                    ));
                }
                StoryState::LogicBranch(branch) => {
                    lines.push(format!(
                        "[story] logic_branch value={} enabled={}",
                        branch.value, branch.enabled
                    ));
                }
                StoryState::LogicCompare(compare) => {
                    lines.push(format!(
                        "[story] logic_compare value={} compare={}",
                        compare.value, compare.compare_value
                    ));
                }
                _ => {}
            }
        }
        lines
    }
}

/// Build the story state for a supported entity class.
fn build_state(entity: &Entity) -> Option<StoryState> {
    let class = entity.classname.as_str();
    let origin = entity.world_origin;
    let angles = entity.angles;
    let spawn_flags = entity.spawn_flags;
    let start_disabled = key_bool(entity, "StartDisabled").unwrap_or(false)
        || entity.key_i64("StartDisabled").unwrap_or(0) != 0;
    let state = match class {
        "scripted_sequence" => {
            let actor_name = key_str(entity, &["m_iszEntity", "target", "actor"])
                .unwrap_or_default()
                .trim()
                .to_string();
            let action = key_str(entity, &["m_iszPlay", "action", "sequence"])
                .unwrap_or_default()
                .trim()
                .to_string();
            let idle = key_str(entity, &["m_iszIdle", "m_iszEntry"])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let post_idle = key_str(entity, &["m_iszPostIdle"])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let duration = key_f32(
                entity,
                &["duration", "m_flDuration", "SequenceDuration"],
                1.5,
            )
            .max(0.0);
            let lock_player = spawn_flags & 0x0001 != 0
                || key_bool(entity, "lockplayer").unwrap_or(false)
                || key_bool(entity, "m_bLockPlayer").unwrap_or(false);
            StoryState::Sequence(SequenceState {
                actor_name,
                action,
                idle,
                post_idle,
                entity_origin: origin,
                entity_angles: angles,
                move_to: entity.key_i64("m_fMoveTo").unwrap_or(0) as i32,
                radius: entity.key_f32("m_flRadius").unwrap_or(0.0),
                duration,
                lock_player,
                phase: SeqPhase::Idle,
                elapsed: 0.0,
                actor: None,
                killed: false,
                started_count: 0,
                completed_count: 0,
                cancelled_count: 0,
                start_on_spawn: spawn_flags & 16 != 0,
                wait_for_begin: false,
                post_idle_active: false,
                loop_action: key_bool(entity, "m_bLoopActionSequence").unwrap_or(false)
                    || entity.key_i64("m_bLoopActionSequence").unwrap_or(0) != 0,
                loop_post_idle: spawn_flags & 256 != 0
                    || key_bool(entity, "LoopPostIdle").unwrap_or(false),
                no_interrupt: spawn_flags & 32 != 0,
                override_state: spawn_flags & 64 != 0,
                priority: spawn_flags & 512 != 0,
                dont_teleport: spawn_flags & 128 != 0,
                repeatable: spawn_flags & 4 != 0,
            })
        }
        "scripted_sentence" => {
            let target_name = key_str(entity, &["target", "speaker", "m_iszEntity"])
                .unwrap_or_default()
                .to_string();
            let sentence = key_str(entity, &["sentence", "concept"]).map(str::to_string);
            let sound = key_str(entity, &["sound", "message"]).map(str::to_string);
            let caption = key_str(entity, &["caption", "subtitle", "text"]).map(str::to_string);
            let explicit_speaker = key_str(entity, &["speaker", "speakername"]).map(str::to_string);
            let speaker_name = speaker_label(
                class,
                if target_name.is_empty() {
                    &entity.targetname
                } else {
                    &target_name
                },
                sound.as_deref(),
                sentence.as_deref(),
                explicit_speaker.as_deref(),
            );
            let duration = key_f32(entity, &["duration", "length", "m_flDuration"], 0.0);
            let duration = if duration > 0.0 {
                duration
            } else {
                estimate_duration(&default_caption(
                    sentence.as_deref(),
                    sentence.as_deref(),
                    sound.as_deref(),
                ))
            };
            StoryState::Sentence(SentenceState {
                speaker_name,
                target_name,
                sentence,
                sound,
                caption,
                delay: key_f32(entity, &["delay"], DEFAULT_SENTENCE_DELAY).max(0.0),
                duration,
                exception: key_str(entity, &["exception"]).map(str::to_string),
                fired_count: 0,
                killed: false,
            })
        }
        "scripted_target" => StoryState::ScriptedTarget(ScriptedTargetState {
            enabled: !start_disabled,
            target: key_str(entity, &["target", "m_iszTarget"])
                .unwrap_or_default()
                .to_string(),
            found: false,
        }),
        "ai_script_goal" => StoryState::AiGoal(AiGoalState {
            goal: key_str(entity, &["goal", "m_iszGoal", "target"])
                .unwrap_or("goal")
                .to_string(),
            active: false,
            elapsed: 0.0,
            duration: key_f32(entity, &["duration", "m_flDuration"], 1.0).max(0.0),
            achieved: false,
            killed: false,
        }),
        "point_viewcontrol" => StoryState::ViewControl(ViewControlState {
            target_name: key_str(entity, &["target"]).unwrap_or_default().to_string(),
            attachment: key_str(entity, &["targetattachment"])
                .unwrap_or_default()
                .to_string(),
            wait: key_f32(entity, &["wait"], 10.0),
            speed: key_f32(entity, &["speed"], 0.0),
            fov_deg: key_f32(entity, &["fov", "FOV"], 90.0).clamp(10.0, 150.0),
            elapsed: 0.0,
            active: false,
            killed: false,
        }),
        "env_fade" => StoryState::EnvFade(EnvFadeState {
            duration: key_f32(entity, &["duration"], 1.0).max(0.0),
            hold: key_f32(entity, &["holdtime", "holdTime"], 0.0),
            amount: (key_f32(entity, &["renderamt", "alpha"], 255.0) / 255.0).clamp(0.0, 1.0),
            color: parse_color(entity, &["rendercolor", "color"], [0.0, 0.0, 0.0]),
            spawn_flags,
        }),
        "env_shake" => StoryState::EnvShake(EnvShakeState {
            amplitude: key_f32(entity, &["amplitude"], 4.0),
            duration: key_f32(entity, &["duration"], 1.0).max(0.0),
            frequency: key_f32(entity, &["frequency"], 100.0),
            radius: key_f32(entity, &["radius"], 500.0),
            active: false,
        }),
        "env_flash" => StoryState::EnvFlash(EnvFlashState {
            duration: key_f32(entity, &["duration"], 0.5).max(0.0),
            amount: (key_f32(entity, &["renderamt", "alpha"], 200.0) / 255.0).clamp(0.0, 1.0),
            color: parse_color(entity, &["rendercolor", "color"], [1.0, 1.0, 1.0]),
        }),
        "env_tonemap_controller" => StoryState::Tonemap(TonemapControllerState {
            entity_has_values: false,
        }),
        "color_correction" => StoryState::ColorCorrection(ColorCorrectionEntry {
            filename: key_str(entity, &["filename"])
                .unwrap_or_default()
                .to_string(),
            enabled: spawn_flags & 1 != 0,
            weight: 0.0,
            target_weight: 0.0,
            max_weight: key_f32(entity, &["maxweight", "maxWeight"], 1.0),
            min_weight: key_f32(entity, &["minweight", "minWeight"], 0.0),
            fade_in: key_f32(entity, &["fadeinduration", "fadeInDuration"], 0.0).max(0.0),
            fade_out: key_f32(entity, &["fadeoutduration", "fadeOutDuration"], 0.0).max(0.0),
            fade_duration: 0.0,
        }),
        "env_speaker" => {
            let concept = key_str(entity, &["concept", "message", "sound"])
                .unwrap_or_default()
                .to_string();
            let rule_script = key_str(entity, &["rulescript"])
                .unwrap_or_default()
                .to_string();
            let speaker_name = speaker_label(
                class,
                &entity.targetname,
                Some(&concept),
                Some(&concept),
                key_str(entity, &["speaker", "speakername"]),
            );
            let seed = (u64::from(entity.id.0) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ 0xA5A5_5A5A_1234_5678;
            StoryState::Speaker(SpeakerState {
                enabled: false,
                concept,
                rule_script,
                delay_min: key_f32(entity, &["delaymin"], 0.0).max(0.0),
                delay_max: key_f32(entity, &["delaymax"], 0.0).max(0.0),
                next_in: 0.0,
                speaker_name,
                killed: false,
                spoke_count: 0,
                rng: seed,
            })
        }
        "ambient_generic" => StoryState::Ambient(AmbientGenericState {
            message: key_str(entity, &["message", "sound"])
                .unwrap_or_default()
                .to_string(),
            radius: key_f32(entity, &["radius"], 1250.0),
            pitch: key_f32(entity, &["pitch"], 100.0),
            volume: (key_f32(entity, &["volume", "volstart"], 100.0) / 100.0).clamp(0.0, 1.0),
            playing: spawn_flags & 1 == 0,
            looping: spawn_flags & 2 == 0,
            start_silent: spawn_flags & 1 != 0,
            killed: false,
        }),
        "env_message" => StoryState::EnvMessage(EnvMessageState {
            message: key_str(entity, &["message"])
                .unwrap_or_default()
                .to_string(),
            volume: (key_f32(entity, &["messagevolume"], 10.0) / 10.0).clamp(0.0, 1.0),
        }),
        "game_text" => StoryState::GameText(GameTextState {
            message: key_str(entity, &["message"])
                .unwrap_or_default()
                .to_string(),
            hold_time: key_f32(entity, &["holdtime"], 2.0).max(0.0),
            channel: entity.key_i64("channel").unwrap_or(0) as i32,
            x: key_f32(entity, &["x"], -1.0),
            y: key_f32(entity, &["y"], -1.0),
            color: parse_color(entity, &["color", "rendercolor"], [1.0, 1.0, 1.0]),
        }),
        "logic_choreographed_scene" => {
            let mut actors = Vec::new();
            for i in 1..=8 {
                if let Some(name) = entity
                    .key_str(&format!("target{i}"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    actors.push(name.to_string());
                }
            }
            StoryState::Scene(SceneState {
                scene_file: key_str(entity, &["scenefile", "SceneFile"])
                    .unwrap_or_default()
                    .to_string(),
                actors,
                busy_actor: key_bool(entity, "busyactor").unwrap_or(false)
                    || entity.key_i64("busyactor").unwrap_or(0) != 0,
                active: false,
                paused: false,
                elapsed: 0.0,
                duration: key_f32(entity, &["duration", "SceneDuration"], 4.0).max(0.0),
                killed: false,
                started_count: 0,
                completed_count: 0,
            })
        }
        "logic_branch" => StoryState::LogicBranch(LogicBranchState {
            value: key_f32(entity, &["InitialValue", "initialvalue"], 0.0),
            enabled: !start_disabled,
            killed: false,
        }),
        "logic_compare" => StoryState::LogicCompare(LogicCompareState {
            value: key_f32(entity, &["InitialValue", "initialvalue"], 0.0),
            compare_value: key_f32(entity, &["CompareValue", "comparevalue"], 0.0),
            enabled: !start_disabled,
            killed: false,
        }),
        "logic_measure_movement" => StoryState::MeasureMovement(MeasureState {
            measure_target: key_str(entity, &["MeasureTarget", "measuretarget"])
                .unwrap_or_default()
                .to_string(),
            measure_reference: key_str(entity, &["MeasureReference", "measurereference"])
                .unwrap_or_default()
                .to_string(),
            target_reference: key_str(entity, &["TargetReference", "targetreference"])
                .unwrap_or_default()
                .to_string(),
            target: key_str(entity, &["Target", "target"])
                .unwrap_or_default()
                .to_string(),
            scale: key_f32(entity, &["TargetScale", "targetscale"], 1.0),
            enabled: !start_disabled,
            last_origin: None,
            last_angles: angles,
        }),
        "logic_proximity" => StoryState::Proximity(ProximityState {
            enabled: !start_disabled,
            radius: key_f32(entity, &["radius", "Radius"], 100.0).max(0.0),
            target_name: key_str(entity, &["target", "Target"])
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            center: origin,
            inside: false,
            killed: false,
        }),
        "math_remap" => StoryState::MathRemap(MathRemapState {
            in1: key_f32(entity, &["in1", "In1", "inputMin"], 0.0),
            in2: key_f32(entity, &["in2", "In2", "inputMax"], 1.0),
            out1: key_f32(entity, &["out1", "Out1", "outputMin"], 0.0),
            out2: key_f32(entity, &["out2", "Out2", "outputMax"], 1.0),
            clamp: spawn_flags & 1 == 0,
            last_output: None,
        }),
        "logic_playmovie" => StoryState::PlayMovie(PlayMovieState {
            movie: key_str(entity, &["movie", "Movie", "filename"])
                .unwrap_or_default()
                .to_string(),
        }),
        "point_template" => StoryState::PointTemplate(PointTemplateState {
            names: template_entity_names(entity),
            spawn_flags,
            spawn_count: 0,
            killed: false,
        }),
        "env_entity_maker" => StoryState::EntityMaker(EntityMakerState {
            template: key_str(entity, &["EntityTemplate", "entitytemplate"])
                .unwrap_or_default()
                .to_string(),
            spawn_count: 0,
            killed: false,
        }),
        "point_clientcommand" => StoryState::ClientCommand,
        "point_servercommand" => StoryState::ServerCommand,
        "game_end" => StoryState::GameEnd,
        "env_credits" => StoryState::EnvCredits(EnvCreditsState {
            rolling: false,
            elapsed: 0.0,
            duration: ENV_CREDITS_ROLL_SECS,
            fired: false,
            killed: false,
        }),
        "func_brush" => {
            let solidity = entity.key_i64("Solidity").unwrap_or(0) as i32;
            StoryState::FuncBrush(FuncBrushState {
                enabled: !start_disabled,
                solid: solidity != 0,
                solidity,
                render_alpha: (key_f32(entity, &["renderamt"], 255.0) / 255.0).clamp(0.0, 1.0),
                color: parse_color(entity, &["rendercolor"], [1.0, 1.0, 1.0]),
                spawn_flags,
                killed: false,
            })
        }
        "trigger_look"
        | "trigger_gravity"
        | "trigger_physics_trap"
        | "trigger_remove"
        | "trigger_teleport"
        | "trigger_auto" => {
            let kind = match class {
                "trigger_look" => StoryTriggerKind::Look,
                "trigger_gravity" => StoryTriggerKind::Gravity,
                "trigger_physics_trap" => StoryTriggerKind::PhysicsTrap,
                "trigger_remove" => StoryTriggerKind::Remove,
                "trigger_teleport" => StoryTriggerKind::Teleport,
                _ => StoryTriggerKind::Auto,
            };
            let volume = entity
                .model_bounds
                .map(|(mins, maxs)| Obb::from_local_aabb(mins, maxs, entity.base_transform));
            let timeout = entity
                .key_f32("timeout")
                .filter(|v| v.is_finite() && *v > 0.0);
            StoryState::Trigger(StoryTriggerState {
                kind,
                enabled: !start_disabled,
                fired_once: false,
                fired_count: 0,
                killed: false,
                volume,
                wait: key_f32(entity, &["wait"], 0.0).max(0.0),
                next_refire: 0.0,
                look_target: key_str(entity, &["target"]).unwrap_or_default().to_string(),
                look_time: key_f32(entity, &["looktime", "LookTime"], 0.5).max(0.0),
                field_of_view: key_f32(entity, &["fieldofview", "FieldOfView", "fov"], 45.0)
                    .max(1.0),
                timeout,
                look_elapsed: 0.0,
                touch_elapsed: 0.0,
                timeout_fired: false,
                destination: key_str(entity, &["target"]).unwrap_or_default().to_string(),
                landmark: key_str(entity, &["landmark"])
                    .unwrap_or_default()
                    .to_string(),
                preserve_velocity: spawn_flags & 0x02 != 0,
                gravity: key_f32(entity, &["gravity"], 0.5),
                dissolve_type: entity.key_i64("dissolvetype").unwrap_or(0) as i32,
                touching: HashSet::new(),
                target_origin: None,
            })
        }
        _ => return None,
    };
    Some(state)
}

fn state_class_name(state: &StoryState) -> &'static str {
    match state {
        StoryState::Sequence(_) => "scripted_sequence",
        StoryState::Sentence(_) => "scripted_sentence",
        StoryState::ScriptedTarget(_) => "scripted_target",
        StoryState::AiGoal(_) => "ai_script_goal",
        StoryState::ViewControl(_) => "point_viewcontrol",
        StoryState::EnvFade(_) => "env_fade",
        StoryState::EnvShake(_) => "env_shake",
        StoryState::EnvFlash(_) => "env_flash",
        StoryState::Tonemap(_) => "env_tonemap_controller",
        StoryState::ColorCorrection(_) => "color_correction",
        StoryState::Speaker(_) => "env_speaker",
        StoryState::Ambient(_) => "ambient_generic",
        StoryState::EnvMessage(_) => "env_message",
        StoryState::GameText(_) => "game_text",
        StoryState::Scene(_) => "logic_choreographed_scene",
        StoryState::LogicBranch(_) => "logic_branch",
        StoryState::LogicCompare(_) => "logic_compare",
        StoryState::MeasureMovement(_) => "logic_measure_movement",
        StoryState::Proximity(_) => "logic_proximity",
        StoryState::MathRemap(_) => "math_remap",
        StoryState::PlayMovie(_) => "logic_playmovie",
        StoryState::PointTemplate(_) => "point_template",
        StoryState::EntityMaker(_) => "env_entity_maker",
        StoryState::ClientCommand => "point_clientcommand",
        StoryState::ServerCommand => "point_servercommand",
        StoryState::GameEnd => "game_end",
        StoryState::EnvCredits(_) => "env_credits",
        StoryState::Trigger(trigger) => match trigger.kind {
            StoryTriggerKind::Look => "trigger_look",
            StoryTriggerKind::Gravity => "trigger_gravity",
            StoryTriggerKind::PhysicsTrap => "trigger_physics_trap",
            StoryTriggerKind::Remove => "trigger_remove",
            StoryTriggerKind::Teleport => "trigger_teleport",
            StoryTriggerKind::Auto => "trigger_auto",
        },
        StoryState::FuncBrush(_) => "func_brush",
    }
}

fn script_wildcard_match(pattern: &str, name: &str) -> bool {
    let pattern = pattern.to_ascii_lowercase();
    let name = name.to_ascii_lowercase();
    if let Some(prefix) = pattern.strip_suffix('*') {
        name.starts_with(prefix)
    } else if let Some(suffix) = pattern.strip_prefix('*') {
        name.ends_with(suffix)
    } else {
        pattern == name
    }
}

/// Resolve a `scripted_sequence` target (`m_iszEntity`): exact targetname,
/// classname, `prefix*`/`*suffix` wildcard, or nearest match within radius.
fn resolve_sequence_actor(
    entities: &EntitySystem,
    actor_name: &str,
    origin: Vec3,
    radius: f32,
) -> Option<EntityId> {
    let name = actor_name.trim();
    if name.is_empty() {
        return None;
    }
    let mut candidates: Vec<EntityId> = entities.find_by_name(name);
    if candidates.is_empty() {
        let wildcard = name.contains('*') || name.contains('?');
        for entity in entities.entities() {
            let matched = if wildcard {
                script_wildcard_match(name, &entity.targetname)
            } else {
                entity.classname.eq_ignore_ascii_case(name)
            };
            if matched {
                candidates.push(entity.id);
            }
        }
    }
    if candidates.is_empty() {
        return None;
    }
    let max_dist_sq = if radius.is_finite() && radius > 0.0 {
        radius * radius
    } else {
        f32::INFINITY
    };
    candidates
        .into_iter()
        .filter_map(|id| {
            let entity = entities.entity(id)?;
            let pos = if entity.world_origin.is_finite() {
                entity.world_origin
            } else {
                Vec3::ZERO
            };
            let dist_sq = (pos - origin).length_squared();
            (dist_sq <= max_dist_sq).then_some((id, dist_sq))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.0.cmp(&b.0.0)))
        .map(|(id, _)| id)
}

fn key_str<'a>(entity: &'a Entity, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(value) = entity.key_str(key) {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    None
}

fn key_f32(entity: &Entity, keys: &[&str], default: f32) -> f32 {
    for key in keys {
        if let Some(value) = entity.key_f32(key)
            && value.is_finite()
        {
            return value;
        }
        if let Some(raw) = entity.key_str(key)
            && let Ok(value) = raw.trim().parse::<f32>()
            && value.is_finite()
        {
            return value;
        }
    }
    default
}

fn key_bool(entity: &Entity, key: &str) -> Option<bool> {
    let raw = entity.key_str(key)?.trim().to_ascii_lowercase();
    match raw.as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" | "" => Some(false),
        _ => None,
    }
}

fn parse_color(entity: &Entity, keys: &[&str], default: [f32; 3]) -> [f32; 3] {
    for key in keys {
        if let Some(raw) = entity.key_str(key) {
            let parts: Vec<f32> = raw
                .split_whitespace()
                .filter_map(|s| s.parse::<f32>().ok())
                .collect();
            if parts.len() >= 3 && parts.iter().all(|v| v.is_finite()) {
                return [
                    (parts[0] / 255.0).clamp(0.0, 1.0),
                    (parts[1] / 255.0).clamp(0.0, 1.0),
                    (parts[2] / 255.0).clamp(0.0, 1.0),
                ];
            }
        }
    }
    default
}

fn parse_f32(raw: &str) -> Option<f32> {
    raw.trim().parse::<f32>().ok().filter(|v| v.is_finite())
}

fn format_number(value: f32) -> String {
    if !value.is_finite() {
        return "0".to_string();
    }
    if (value - value.round()).abs() < 1e-4 {
        format!("{}", value.round() as i64)
    } else {
        let s = format!("{value:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn remap_value(value: f32, remap: &MathRemapState) -> f32 {
    let denom = remap.in2 - remap.in1;
    if denom.abs() < 1e-9 {
        return remap.out1;
    }
    let mut t = (value - remap.in1) / denom;
    if remap.clamp {
        t = t.clamp(0.0, 1.0);
    }
    remap.out1 + (remap.out2 - remap.out1) * t
}

fn entity_center(entity: &Entity) -> Vec3 {
    if let Some((mins, maxs)) = entity.model_bounds {
        let local = (mins + maxs) * 0.5;
        entity.base_transform.transform_point3(local)
    } else {
        entity.world_origin
    }
}

fn first_origin(entities: &EntitySystem, name: &str) -> Option<Vec3> {
    let id = entities.find_by_name(name).first().copied()?;
    entities.entity(id).map(|e| e.world_origin)
}

fn template_names_for(entities: &EntitySystem, template_name: &str) -> Vec<String> {
    let Some(entity) = entities
        .find_by_name(template_name)
        .into_iter()
        .find(|id| {
            entities
                .entity(*id)
                .is_some_and(|e| e.classname.eq_ignore_ascii_case("point_template"))
        })
        .or_else(|| entities.find_by_name(template_name).first().copied())
        .and_then(|id| entities.entity(id))
    else {
        return Vec::new();
    };
    template_entity_names(entity)
}

/// Expand template slot names (including wildcard slots) to the concrete
/// targetnames of the referenced source entities when the template exists in
/// the map; otherwise keep the raw slot names for synthetic / missing data.
fn resolved_template_names(
    entities: &EntitySystem,
    template_id: Option<EntityId>,
    raw: Vec<String>,
) -> Vec<String> {
    let Some(template_id) = template_id else {
        return raw;
    };
    let mut resolved: Vec<String> = Vec::new();
    for entity in entities
        .template_entity_ids(template_id)
        .into_iter()
        .filter_map(|id| entities.entity(id))
    {
        let name = entity.targetname.trim();
        if name.is_empty()
            || resolved
                .iter()
                .any(|existing| existing.eq_ignore_ascii_case(name))
        {
            continue;
        }
        resolved.push(name.to_string());
    }
    if resolved.is_empty() { raw } else { resolved }
}

/// Parse an `env_entity_maker` `ForceSpawnAtPosition` parameter: whitespace
/// or comma separated `x y z` with optional `pitch yaw roll` angles.
fn parse_spawn_position_param(param: &str) -> Option<(Vec3, Option<[f32; 3]>)> {
    let values: Vec<f32> = param
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|part| !part.is_empty())
        .filter_map(|part| part.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .collect();
    if values.len() < 3 {
        return None;
    }
    let origin = Vec3::new(values[0], values[1], values[2]);
    let angles = (values.len() >= 6).then(|| [values[3], values[4], values[5]]);
    Some((origin, angles))
}

/// Minimum camera distance used for the Point Insertion G-Man close-up
/// viewcontrols. Valve's `viewcontrol_left_eye`/`mouth`/`cheek` origins sit
/// about 20 units from G-Man's face, which frames only a few polygons at the
/// runtime's default 90-degree FOV; backing the camera along the same map
/// sight line keeps the shipped viewcontrol identity and aim while showing
/// G-Man's full upper body/head in frame (the actor origin also remains
/// inside the vertical FOV).
const GMAN_VIEWCONTROL_FRAME_DISTANCE: f32 = 110.0;

fn is_gman_actor_entity(entity: &Entity) -> bool {
    let class = entity.classname.to_ascii_lowercase();
    if class == "npc_gman" {
        return true;
    }
    if class == "cycler_actor" {
        let name = entity.targetname.to_ascii_lowercase();
        let model = entity
            .key_str("model")
            .map(|m| m.to_ascii_lowercase())
            .unwrap_or_default();
        return name.contains("gman") || model.contains("gman");
    }
    false
}

fn gman_attachment_focus(entity: &Entity, attachment: &str) -> Vec3 {
    let lower = attachment.to_ascii_lowercase();
    let z = if lower.contains("mouth") {
        57.0
    } else if lower.contains("cheek") {
        62.0
    } else if lower.contains("eye") || lower.contains("head") || lower.contains("camera") {
        65.0
    } else if lower.is_empty() {
        36.0
    } else {
        65.0
    };
    entity.world_origin + Vec3::Z * z
}

fn target_attachment_focus(target: &Entity, attachment: &str) -> Vec3 {
    if is_gman_actor_entity(target) {
        gman_attachment_focus(target, attachment)
    } else {
        entity_center(target)
    }
}

fn nearby_gman_focus(entities: &EntitySystem, eye: Vec3, forward: Vec3) -> Option<(Vec3, Vec3)> {
    let mut best: Option<(f32, Vec3, Vec3)> = None;
    for entity in entities.entities() {
        if !is_gman_actor_entity(entity) {
            continue;
        }
        let focus = gman_attachment_focus(entity, "cameraeye");
        let delta = focus - eye;
        let distance = delta.length();
        if distance <= 1e-4 || distance > 400.0 {
            continue;
        }
        let dir = delta / distance;
        if dir.dot(forward) < 0.5 {
            continue;
        }
        if best.is_none_or(|(best_distance, _, _)| distance < best_distance) {
            best = Some((distance, focus, dir));
        }
    }
    best.map(|(_, focus, dir)| (focus, dir))
}

fn compute_viewcontrol_camera(
    entity: &Entity,
    target_name: &str,
    attachment: &str,
    fov_deg: f32,
    entities: &EntitySystem,
) -> CameraOverride {
    let raw_eye = entity.world_origin;
    let mut eye = raw_eye;
    let mut forward = source_forward(entity.angles);
    if !target_name.trim().is_empty()
        && let Some(target) = entities
            .find_by_name(target_name)
            .first()
            .copied()
            .and_then(|id| entities.entity(id))
    {
        let focus = target_attachment_focus(target, attachment);
        let delta = focus - raw_eye;
        if delta.length_squared() > 1e-6 {
            forward = delta.normalize();
            if is_gman_actor_entity(target) {
                let distance = delta.length().max(GMAN_VIEWCONTROL_FRAME_DISTANCE);
                eye = focus - forward * distance;
            }
        }
    } else if let Some((focus, dir)) = nearby_gman_focus(entities, raw_eye, forward) {
        // `viewcontrol_final` has no explicit `target` in the shipped map;
        // its fixed 90-degree yaw looks north toward the same G-Man actor.
        // Keep that shot framed on G-Man when he is immediately ahead.
        forward = dir;
        eye = focus - forward * GMAN_VIEWCONTROL_FRAME_DISTANCE;
    }
    CameraOverride {
        entity: entity.id,
        eye,
        forward,
        fov_deg,
    }
}

fn source_forward(angles: [f32; 3]) -> Vec3 {
    let pitch = angles[0].to_radians();
    let yaw = angles[1].to_radians();
    Vec3::new(
        pitch.cos() * yaw.cos(),
        pitch.cos() * yaw.sin(),
        -pitch.sin(),
    )
}

fn next_range(state: &mut u64, min: f32, max: f32) -> f32 {
    // xorshift64* deterministic sequence.
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let unit = (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
    let lo = min.min(max).max(0.0);
    let hi = max.max(min).max(0.0);
    lo + (hi - lo) * unit as f32
}

impl StoryRuntime {
    // ---- Summary -----------------------------------------------------------

    pub fn summary_line(&self) -> String {
        self.log_line()
    }
}
