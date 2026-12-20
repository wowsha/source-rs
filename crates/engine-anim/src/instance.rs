//! Stateful animation playback: sequence transitions, crossfades, cycle
//! advancing, event drain, attachments and model-space skinning matrices.

use std::sync::Arc;

use glam::Mat4;

use crate::model::StudioModel;
use crate::pose::BoneTransform;

/// Animation event crossing the playhead (`mstudioevent_t`).
#[derive(Debug, Clone, PartialEq)]
pub struct AnimEvent {
    pub sequence: usize,
    /// Cycle position stored on the event.
    pub cycle: f32,
    /// Raw `AE_*` event id.
    pub event: i32,
    pub event_type: i32,
    pub options: String,
    pub event_name: String,
}

struct FadeLayer {
    /// Frozen local pose of the outgoing sequence at the transition.
    pose: Vec<BoneTransform>,
    elapsed: f32,
    duration: f32,
}

/// One animated instance of a [`StudioModel`] (NPC, viewmodel, prop).
///
/// Cloning is intentionally not implemented: create one instance per
/// entity from a shared `Arc<StudioModel>`.
pub struct AnimInstance {
    model: Arc<StudioModel>,
    seq: Option<usize>,
    cycle: f32,
    looping: bool,
    rate: f32,
    finished: bool,
    fade: Option<FadeLayer>,
    pose_params: Vec<f32>,
    local: Vec<BoneTransform>,
    scratch: Vec<BoneTransform>,
    world: Vec<Mat4>,
    skinning: Vec<Mat4>,
    pending_events: Vec<AnimEvent>,
}

impl AnimInstance {
    /// Create an instance in the bind pose of `model` with no sequence
    /// selected. Call [`Self::play`] / [`Self::play_activity`] to start.
    pub fn new(model: Arc<StudioModel>) -> Self {
        let mut instance = Self {
            pose_params: vec![0.0; model.pose_params().len()],
            model,
            seq: None,
            cycle: 0.0,
            looping: false,
            rate: 1.0,
            finished: false,
            fade: None,
            local: Vec::new(),
            scratch: Vec::new(),
            world: Vec::new(),
            skinning: Vec::new(),
            pending_events: Vec::new(),
        };
        instance.model.bind_pose_into(&mut instance.local);
        instance.recompute_matrices();
        instance
    }

    pub fn model(&self) -> &Arc<StudioModel> {
        &self.model
    }

    /// Currently playing sequence index, if any.
    pub fn sequence(&self) -> Option<usize> {
        self.seq
    }

    pub fn cycle(&self) -> f32 {
        self.cycle
    }

    pub fn is_looping(&self) -> bool {
        self.looping
    }

    pub fn set_looping(&mut self, looping: bool) {
        self.looping = looping;
        if !looping && self.cycle >= 1.0 {
            self.finished = true;
        }
    }

    /// Playback rate multiplier (1.0 = authored speed; scale to match
    /// locomotion ground speed).
    pub fn rate(&self) -> f32 {
        self.rate
    }

    pub fn set_rate(&mut self, rate: f32) {
        if rate.is_finite() {
            self.rate = rate.max(0.0);
        }
    }

    /// True when a non-looping sequence reached cycle 1.
    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn fade_active(&self) -> bool {
        self.fade.is_some()
    }

    /// Duration of the current sequence's cycle in seconds.
    pub fn duration(&self) -> f32 {
        self.seq
            .map(|seq| self.model.sequence_duration(seq))
            .unwrap_or(1.0)
    }

    pub fn pose_params(&self) -> &[f32] {
        &self.pose_params
    }

    pub fn pose_params_mut(&mut self) -> &mut [f32] {
        &mut self.pose_params
    }

    pub fn set_pose_param(&mut self, index: usize, value: f32) {
        if let Some(slot) = self.pose_params.get_mut(index) {
            *slot = value;
        }
        self.evaluate();
    }

    /// Local bone transforms for the current frame.
    pub fn local_pose(&self) -> &[BoneTransform] {
        &self.local
    }

    /// Model-space world-from-bone matrices for the current frame.
    pub fn world_bones(&self) -> &[Mat4] {
        &self.world
    }

    /// Model-space skinning matrices (`world_from_bone * pose_to_bone`).
    /// Multiply by the entity's model→world transform before uploading to
    /// the GPU skinned pass.
    pub fn skinning_matrices(&self) -> &[Mat4] {
        &self.skinning
    }

    pub fn attachment_matrix(&self, name: &str) -> Option<Mat4> {
        self.model.attachment_matrix_named(name, &self.world)
    }

    pub fn attachment_matrix_index(&self, attachment_idx: usize) -> Option<Mat4> {
        self.model.attachment_matrix(attachment_idx, &self.world)
    }

    /// Start `seq` immediately at cycle 0 (no crossfade). Resets the fade
    /// layer and marks the instance unfinished. Returns `false` for an
    /// invalid sequence index.
    pub fn play(&mut self, seq: usize, looping: bool) -> bool {
        if seq >= self.model.sequences().len() {
            return false;
        }
        self.seq = Some(seq);
        self.cycle = 0.0;
        self.looping = looping;
        self.finished = false;
        self.fade = None;
        self.evaluate();
        true
    }

    /// Play `seq`, taking looping from the sequence flags.
    pub fn play_sequence(&mut self, seq: usize) -> bool {
        let Some(desc) = self.model.sequences().get(seq) else {
            return false;
        };
        let looping = desc.is_looping();
        self.play(seq, looping)
    }

    /// Play the deterministic best sequence for an activity (case-insensitive,
    /// optional `ACT_` prefix). Keeps the current pose if none exists.
    pub fn play_activity(&mut self, activity: &str) -> bool {
        let Some(seq) = self.model.sequence_by_activity(activity) else {
            return false;
        };
        self.play_sequence(seq)
    }

    /// Play the first available activity from `activities` (ordered
    /// fallback list, e.g. `["ACT_RUN_RIFLE", "ACT_RUN", "ACT_WALK"]`).
    pub fn play_any_activity(&mut self, activities: &[&str]) -> bool {
        let Some(seq) = self.model.sequence_by_any_activity(activities) else {
            return false;
        };
        self.play_sequence(seq)
    }

    /// Weighted activity selection (`roll` in `[0, 1)`), avoiding the
    /// current sequence when alternatives exist.
    pub fn play_activity_weighted(&mut self, activity: &str, roll: f32) -> bool {
        let Some(seq) = self
            .model
            .select_weighted_sequence(activity, self.seq, roll)
        else {
            return false;
        };
        self.play_sequence(seq)
    }

    /// Crossfade to `seq` over `fade_secs` (0 = immediate). Looping follows
    /// the sequence flags. A no-op when already on `seq` unless a fade is
    /// in progress (then the fade is cancelled and the sequence restarts).
    pub fn crossfade_to(&mut self, seq: usize, fade_secs: f32) -> bool {
        let Some(desc) = self.model.sequences().get(seq) else {
            return false;
        };
        let looping = desc.is_looping();
        self.crossfade_to_looping(seq, looping, fade_secs)
    }

    /// Crossfade to `seq` with an explicit looping flag.
    pub fn crossfade_to_looping(&mut self, seq: usize, looping: bool, fade_secs: f32) -> bool {
        if seq >= self.model.sequences().len() {
            return false;
        }
        let fade_secs = if fade_secs.is_finite() {
            fade_secs.max(0.0)
        } else {
            0.0
        };
        if self.seq == Some(seq) && self.fade.is_none() {
            self.looping = looping;
            return true;
        }
        if self.seq.is_none() || fade_secs <= 0.0 {
            return self.play(seq, looping);
        }
        self.fade = Some(FadeLayer {
            pose: self.local.clone(),
            elapsed: 0.0,
            duration: fade_secs,
        });
        self.seq = Some(seq);
        self.cycle = 0.0;
        self.looping = looping;
        self.finished = false;
        self.evaluate();
        true
    }

    /// Crossfade to the deterministic best sequence for `activity`.
    pub fn crossfade_to_activity(&mut self, activity: &str, fade_secs: f32) -> bool {
        let Some(seq) = self.model.sequence_by_activity(activity) else {
            return false;
        };
        self.crossfade_to(seq, fade_secs)
    }

    /// Jump to an exact cycle on the current sequence (deterministic
    /// screenshots/tests). Events are not synthesized by a seek.
    pub fn set_cycle(&mut self, cycle: f32) {
        let Some(seq) = self.seq else {
            return;
        };
        let desc = &self.model.sequences()[seq];
        let cycle = if !cycle.is_finite() {
            0.0
        } else if desc.is_looping() {
            cycle - cycle.floor()
        } else {
            cycle.clamp(0.0, 1.0)
        };
        self.cycle = cycle;
        self.finished = !self.looping && cycle >= 1.0;
        self.evaluate();
    }

    /// Advance playback by `dt` seconds: updates the cycle, collects
    /// crossed events and re-evaluates the pose.
    pub fn advance(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if let Some(seq) = self.seq {
            let duration = self.model.sequence_duration(seq).max(1e-4);
            let delta = dt * self.rate / duration;
            if delta > 0.0 {
                let old = self.cycle;
                let new = if self.looping {
                    let total = old + delta;
                    let wrapped_count = total.floor();
                    let wrapped = wrapped_count >= 1.0;
                    let new_cycle = total - wrapped_count;
                    if wrapped {
                        if delta >= 1.0 {
                            // Very large step: fire every event once.
                            self.collect_events(seq, |_| true);
                        } else {
                            self.collect_events(seq, |c| c > old);
                            self.collect_events(seq, |c| c <= new_cycle);
                        }
                    } else {
                        self.collect_events(seq, |c| c > old && c <= new_cycle);
                    }
                    new_cycle
                } else {
                    let total = old + delta;
                    if total >= 1.0 {
                        if old < 1.0 {
                            self.collect_events(seq, |c| c > old && c <= 1.0);
                        }
                        self.finished = true;
                        1.0
                    } else {
                        self.collect_events(seq, |c| c > old && c <= total);
                        total
                    }
                };
                self.cycle = new;
            }
        }
        if let Some(fade) = &mut self.fade {
            fade.elapsed += dt;
            if fade.elapsed >= fade.duration {
                self.fade = None;
            }
        }
        self.evaluate();
    }

    fn collect_events(&mut self, seq: usize, predicate: impl Fn(f32) -> bool) {
        let events = &self.model.sequences()[seq].events;
        for ev in events {
            if predicate(ev.cycle) {
                self.pending_events.push(AnimEvent {
                    sequence: seq,
                    cycle: ev.cycle,
                    event: ev.event,
                    event_type: ev.event_type,
                    options: ev.options.clone(),
                    event_name: ev.event_name.clone(),
                });
            }
        }
    }

    /// Drain events crossed since the last call (loop-wrap safe).
    pub fn take_events(&mut self) -> Vec<AnimEvent> {
        std::mem::take(&mut self.pending_events)
    }

    /// Re-evaluate the pose for the current sequence/cycle/pose params.
    /// Reuses the instance's local/scratch buffers (no per-advance Vec
    /// allocations in steady state).
    pub fn evaluate(&mut self) {
        let num_bones = self.model.bones().len();
        {
            let Self {
                model,
                seq,
                cycle,
                pose_params,
                local,
                scratch,
                fade,
                ..
            } = self;
            match *seq {
                Some(seq_idx) => {
                    model.sample_sequence_with_scratch(
                        seq_idx,
                        *cycle,
                        pose_params,
                        local,
                        scratch,
                    );
                }
                None => {
                    model.bind_pose_into(local);
                }
            }
            if local.len() < num_bones {
                local.resize(num_bones, BoneTransform::IDENTITY);
            }
            if let Some(fade) = fade.as_ref() {
                let t = if fade.duration > 0.0 {
                    (fade.elapsed / fade.duration).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                for (i, dst) in local.iter_mut().enumerate() {
                    if let Some(old) = fade.pose.get(i) {
                        *dst = old.blend(*dst, t);
                    }
                }
            }
        }
        self.recompute_matrices();
    }

    fn recompute_matrices(&mut self) {
        self.model.compute_world_bones(&self.local, &mut self.world);
        self.model
            .compute_skinning_matrices(&self.world, &mut self.skinning);
    }
}
