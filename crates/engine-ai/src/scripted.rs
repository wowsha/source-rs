//! Scripted-sequence / choreographed-scene actor lock state.
//!
//! A scripted actor keeps its map position and orientation, stops running its
//! AI schedule, and exposes the sequence/pose name for the animation runtime.
//! The pre-script AI state (schedule, path, state and activity) is snapshotted
//! on lock and restored when the script releases the NPC.

use engine_core::ids::EntityId;
use glam::Vec3;

use crate::schedule::ScheduleRuntime;
use crate::types::{NpcActivity, NpcState};

/// AI state saved while an NPC is possessed by a scripted sequence or scene.
#[derive(Debug, Clone)]
pub(crate) struct SavedAiState {
    pub state: NpcState,
    pub activity: NpcActivity,
    pub activity_time: f32,
    pub schedule: ScheduleRuntime,
    pub path: Vec<Vec3>,
    pub path_index: usize,
    pub path_goal: Option<Vec3>,
}

/// Update applied to an NPC by a `scripted_sequence` / scene story event.
#[derive(Debug, Clone)]
pub struct NpcScriptSpec {
    pub sequence_entity: EntityId,
    pub action: String,
    pub idle: Option<String>,
    pub post_idle: Option<String>,
    /// Playing the pre-action idle and waiting for `BeginSequence`.
    pub waiting: bool,
    /// Playing the post-action idle after the action animation completed.
    pub post_idle_active: bool,
    pub loop_action: bool,
    pub loop_post_idle: bool,
    pub move_to: i32,
    pub origin: Option<Vec3>,
    pub angles: Option<[f32; 3]>,
    /// True when the lock came from a `logic_choreographed_scene` actor.
    pub scene_actor: bool,
}

impl NpcScriptSpec {
    pub fn new(sequence_entity: EntityId) -> Self {
        Self {
            sequence_entity,
            action: String::new(),
            idle: None,
            post_idle: None,
            waiting: false,
            post_idle_active: false,
            loop_action: false,
            loop_post_idle: false,
            move_to: 0,
            origin: None,
            angles: None,
            scene_actor: false,
        }
    }
}

/// Active scripted pose/lock state for one NPC.
#[derive(Debug, Clone)]
pub struct NpcScriptedState {
    pub sequence_entity: EntityId,
    pub action: String,
    pub idle: Option<String>,
    pub post_idle: Option<String>,
    pub waiting_for_begin: bool,
    pub post_idle_active: bool,
    pub loop_action: bool,
    pub loop_post_idle: bool,
    pub move_to: i32,
    pub scene_actor: bool,
    pub origin: Option<Vec3>,
    pub angles: Option<[f32; 3]>,
    saved: SavedAiState,
}

impl NpcScriptedState {
    pub(crate) fn new(spec: &NpcScriptSpec, saved: SavedAiState) -> Self {
        let mut state = Self {
            sequence_entity: spec.sequence_entity,
            action: String::new(),
            idle: None,
            post_idle: None,
            waiting_for_begin: false,
            post_idle_active: false,
            loop_action: false,
            loop_post_idle: false,
            move_to: 0,
            scene_actor: false,
            origin: None,
            angles: None,
            saved,
        };
        state.apply_spec(spec);
        state
    }

    pub(crate) fn apply_spec(&mut self, spec: &NpcScriptSpec) {
        self.sequence_entity = spec.sequence_entity;
        self.action = spec.action.trim().to_string();
        self.idle = spec
            .idle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.post_idle = spec
            .post_idle
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        self.waiting_for_begin = spec.waiting;
        self.post_idle_active = spec.post_idle_active;
        self.loop_action = spec.loop_action;
        self.loop_post_idle = spec.loop_post_idle;
        self.move_to = spec.move_to;
        self.scene_actor = spec.scene_actor;
        if let Some(origin) = spec.origin.filter(|p| p.is_finite()) {
            self.origin = Some(origin);
        }
        if let Some(angles) = spec.angles.filter(|a| a.iter().all(|v| v.is_finite())) {
            self.angles = Some(angles);
        }
    }

    /// Sequence/activity name the animation runtime should play for the
    /// current scripted phase.
    pub fn pose_request(&self) -> &str {
        if self.post_idle_active {
            self.post_idle
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("ACT_IDLE")
        } else if self.waiting_for_begin {
            self.idle
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("ACT_IDLE")
        } else if !self.action.trim().is_empty() {
            self.action.as_str()
        } else {
            self.idle
                .as_deref()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("ACT_IDLE")
        }
    }

    /// True when the current scripted pose should loop indefinitely.
    pub fn pose_loops(&self) -> bool {
        if self.post_idle_active {
            self.loop_post_idle
        } else if self.waiting_for_begin {
            true
        } else {
            self.loop_action
        }
    }

    pub(crate) fn saved(&self) -> &SavedAiState {
        &self.saved
    }
}
