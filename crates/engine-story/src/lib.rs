//! HL2 map story / sequence / environment runtime for source-rs.
//!
//! Headless and deterministic: no GPU, window or audio dependencies. This
//! crate owns the *story* layer on top of `engine-entities`' core entity
//! I/O, logic relays/counters/cases, triggers and door/button movers:
//!
//! * scripted sequences / scenes: `scripted_sequence`,
//!   `logic_choreographed_scene`, `scripted_sentence`, `scripted_target`,
//!   `ai_script_goal`, `point_viewcontrol` (player control lock + camera
//!   override + NPC animation/pose hooks)
//! * environment hooks: `env_fade`, `env_shake`, `env_flash`,
//!   `env_tonemap_controller`, `color_correction`
//! * dialogue / audio hooks: `env_speaker`, `ambient_generic`, `env_message`,
//!   `game_text` with a subtitle queue (G-Man / Breen / Overwatch / citizen
//!   speaker inference)
//! * logic extras: `logic_branch`, `logic_compare`,
//!   `logic_measure_movement`, `logic_proximity`, `math_remap`,
//!   `logic_playmovie`, `point_template`, `env_entity_maker`,
//!   `point_clientcommand`, `point_servercommand`, `game_end`
//! * triggers: `trigger_look`, `trigger_gravity`, `trigger_physics_trap`,
//!   `trigger_remove`, `trigger_teleport`, `trigger_auto`
//! * brush state: `func_brush` enable/disable/toggle events
//! * campaign flow: chapter list / chapter title cards (`env_message`
//!   `CHAPTER<n>_TITLE`), credits/ending map handling, objectives
//!
//! # Host integration
//!
//! 1. Forward `EntityEvent::EntityInput` inputs to
//!    [`StoryRuntime::handle_input`].
//! 2. Tick [`StoryRuntime::tick`] on the fixed simulation step with the
//!    player/NPC pose context.
//! 3. Forward [`StoryRuntime::take_outputs`] back into
//!    `EntitySystem::fire_output` / `fire_output_with_param`.
//! 4. Drain [`StoryRuntime::drain_events`] for HUD subtitles/toasts, console
//!    logs, camera overrides, fades/flashes/shakes, player teleports and
//!    audio hooks (no audio implementation lives here).

#![forbid(unsafe_code)]

pub mod campaign;
pub mod dialogue;
pub mod runtime;

pub use campaign::{
    CHAPTERS, CREDITS_CHAPTER, CREDITS_OBJECTIVE, CREDITS_TITLE, Chapter, chapter_by_id,
    chapter_by_index, chapter_for_map, chapter_title_from_message, humanize_message_token,
    is_credits_map,
};
pub use dialogue::{
    ActiveDialogue, DEFAULT_DIALOGUE_DURATION, DEFAULT_SENTENCE_DELAY, DialogueLine, DialogueQueue,
    DialogueTick, MAX_DIALOGUE_QUEUE, default_caption, estimate_duration, speaker_label,
};
pub use runtime::{
    CameraOverride, ENV_CREDITS_ROLL_SECS, STORY_CLASSES, ScenePhase, SequencePhase, StoryEvent,
    StoryNpc, StoryOutput, StoryPlayer, StoryRuntime, StoryTickContext, TemplateSpawnRequest,
    TonemapState, is_story_class,
};
