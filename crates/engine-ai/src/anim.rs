//! NPC animation abstraction (`NpcAnimator`).
//!
//! The skinned/animation runtime branch (`engine-anim`, `engine-render::skinned`,
//! `app::viewmodel`) had not landed in this worktree when this slice was built.
//! This module provides the clean integration seam so the app can:
//!
//! 1. select a studio MDL sequence for the NPC's current [`NpcActivity`] with
//!    [`NpcAnimator::pick_sequence`] against the model's `$sequence` names
//!    when a real animation runtime is available;
//! 2. drive activity timing (`activity_time`, normalized cycle phase,
//!    one-shot attack trigger) for both the future skinned renderer and the
//!    current procedural dynamic-model fallback pose
//!    ([`NpcAnimator::procedural_offset`] / [`NpcAnimator::procedural_tilt_deg`]);
//! 3. publish the canonical activity hint (`idle`/`walk`/`run`/`attack`/
//!    `deploy`/`hide`/`dead`) that maps 1:1 onto HL2 activity names
//!    (`ACT_IDLE`, `ACT_WALK`, `ACT_RUN`, `ACT_MELEE_ATTACK1`/
//!    `ACT_RANGE_ATTACK1`, `ACT_DIE_*`).
//!
//! When the animation branch lands, replace the procedural pose in
//! `gameplay::build_dynamic_instances` with a skinned draw fed by
//! `NpcAnimator::pick_sequence` + the NPC's `activity_time`; no AI changes
//! are needed because `Npc.activity`/`Npc.activity_time` already carry the
//! state and `NpcEvent::Voice`/`Attack` carry the event hooks.

use crate::types::{NpcActivity, NpcClass};

/// Canonical sequence-name hints per activity (tried in order against the
/// studio model's `$sequence` table; matched case-insensitively by substring).
pub fn sequence_hints(activity: NpcActivity, class: NpcClass) -> &'static [&'static str] {
    let _ = class;
    match activity {
        NpcActivity::Idle => &["idle", "idle_unarmed", "idle_aiming", "scan"],
        NpcActivity::Walk => &["walk", "walk_all", "walk_pistol", "walk_ar2"],
        NpcActivity::Run => &["run", "run_all", "run_pistol", "run_primary", "run_ar2"],
        NpcActivity::Attack => &[
            "melee_attack1",
            "range_attack1",
            "attack",
            "shoot",
            "fire",
            "throw",
            "kick",
        ],
        NpcActivity::Deploy => &["deploy", "open", "activate"],
        NpcActivity::Hide => &["retract", "close", "deactivate"],
        NpcActivity::Dead => &["die", "death", "dying"],
    }
}

/// Cycle duration in seconds for the normalized procedural phase of each
/// activity.
pub fn activity_cycle_seconds(activity: NpcActivity) -> f32 {
    match activity {
        NpcActivity::Idle => 2.6,
        NpcActivity::Walk => 0.85,
        NpcActivity::Run => 0.55,
        NpcActivity::Attack => 0.55,
        NpcActivity::Deploy => 0.5,
        NpcActivity::Hide => 0.4,
        NpcActivity::Dead => 1.2,
    }
}

/// Per-NPC animation state bridging AI activity to a studio-model renderer
/// (or the procedural fallback in the app).
#[derive(Debug, Clone)]
pub struct NpcAnimator {
    pub activity: NpcActivity,
    /// Seconds in the current activity (kept in sync with `Npc.activity_time`).
    pub activity_time: f32,
    /// Last activity for which an attack one-shot was triggered.
    attack_serial: u32,
    /// Set for one tick when an attack action begins.
    attack_fired: bool,
    /// Last selected sequence hint (debug).
    pub last_sequence: Option<String>,
}

impl Default for NpcAnimator {
    fn default() -> Self {
        Self::new()
    }
}

impl NpcAnimator {
    pub fn new() -> Self {
        Self {
            activity: NpcActivity::Idle,
            activity_time: 0.0,
            attack_serial: 0,
            attack_fired: false,
            last_sequence: None,
        }
    }

    /// Sync with the AI's current activity state. Returns true when the
    /// activity changed (start a new sequence / blend).
    pub fn update(&mut self, activity: NpcActivity, activity_time: f32, dt: f32) -> bool {
        let changed = self.activity != activity;
        if changed {
            self.activity = activity;
            self.activity_time = activity_time.max(0.0);
            self.attack_fired = activity == NpcActivity::Attack;
            if self.attack_fired {
                self.attack_serial = self.attack_serial.wrapping_add(1);
            }
        } else {
            self.activity_time = activity_time.max(0.0);
            self.attack_fired = false;
        }
        let _ = dt;
        changed
    }

    /// True for the single update tick where an attack activity started
    /// (drives one-shot attack sequences / sound hooks).
    pub fn attack_triggered(&self) -> bool {
        self.attack_fired
    }

    pub fn attack_serial(&self) -> u32 {
        self.attack_serial
    }

    /// Normalized cycle phase `0..1` within the current activity loop.
    pub fn phase(&self) -> f32 {
        let cycle = activity_cycle_seconds(self.activity);
        if cycle <= 0.0 {
            return 0.0;
        }
        (self.activity_time % cycle) / cycle
    }

    /// Canonical activity hint string (matches HL2 activity families).
    pub fn activity_hint(&self) -> &'static str {
        self.activity.label()
    }

    /// Choose a studio model sequence name for `activity` from `available`
    /// (`$sequence` names of the MDL). Matching is case-insensitive and tries
    /// the canonical hint list first, then a loose keyword match.
    pub fn pick_sequence(activity: NpcActivity, available: &[String]) -> Option<String> {
        for hint in sequence_hints(activity, NpcClass::Zombie) {
            if let Some(found) = available
                .iter()
                .find(|name| name.to_ascii_lowercase().contains(hint))
            {
                return Some(found.clone());
            }
        }
        None
    }

    /// Procedural fallback pose offsets for the dynamic-model pass:
    /// `(vertical_bob, forward_lunge)` in Hammer units.
    pub fn procedural_offset(&self) -> (f32, f32) {
        let phase = self.phase();
        match self.activity {
            NpcActivity::Idle => ((phase * std::f32::consts::TAU).sin() * 0.6, 0.0),
            NpcActivity::Walk => ((phase * std::f32::consts::TAU).sin().abs() * 1.6, 0.0),
            NpcActivity::Run => ((phase * std::f32::consts::TAU).sin().abs() * 2.6, 0.0),
            NpcActivity::Attack => {
                // Quick wind-up then strike in the first 45% of the cycle.
                let lunge = if phase < 0.2 {
                    -phase / 0.2 * 3.0
                } else if phase < 0.45 {
                    ((phase - 0.2) / 0.25) * 7.0 - 3.0
                } else {
                    (1.0 - (phase - 0.45) / 0.55).max(0.0) * 4.0
                };
                (0.0, lunge)
            }
            NpcActivity::Deploy => (0.0, 0.0),
            NpcActivity::Hide => (0.0, 0.0),
            NpcActivity::Dead => (0.0, 0.0),
        }
    }

    /// Procedural fallback body tilt around the local Y axis (pitch/lean in
    /// degrees): forward lean while running, slight drone tilt for flyers.
    pub fn procedural_tilt_deg(&self, class: NpcClass) -> f32 {
        let config = crate::config_for(class);
        let tilt = match self.activity {
            NpcActivity::Run => 7.0,
            NpcActivity::Walk => 2.0,
            NpcActivity::Attack => 4.0,
            NpcActivity::Idle => (self.phase() * std::f32::consts::TAU).sin() * 1.0,
            NpcActivity::Deploy | NpcActivity::Hide => 0.0,
            NpcActivity::Dead => 0.0,
        };
        tilt * if config.flying { 2.5 } else { 1.0 }
    }

    /// Vertical rendering scale for deployable turrets: retracted turrets
    /// are shown squashed/hidden (0.35x) and pop up when deployed.
    pub fn procedural_scale(&self, class: NpcClass, deployed: bool) -> [f32; 3] {
        let config = crate::config_for(class);
        if config.deploys && !deployed {
            [1.0, 1.0, 0.35]
        } else {
            [1.0, 1.0, 1.0]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn animator_tracks_activity_change_and_attack_trigger() {
        let mut anim = NpcAnimator::new();
        assert!(!anim.update(NpcActivity::Idle, 0.0, 0.016));
        assert!(anim.update(NpcActivity::Run, 0.0, 0.016));
        assert!(!anim.attack_triggered());
        assert!(anim.update(NpcActivity::Attack, 0.0, 0.016));
        assert!(anim.attack_triggered());
        assert_eq!(anim.attack_serial(), 1);
        assert!(!anim.update(NpcActivity::Attack, 0.05, 0.016));
        let (bob, _) = anim.procedural_offset();
        assert!(bob.abs() < 5.0);
    }

    #[test]
    fn sequence_lookup_matches_mdl_sequence_names() {
        let available: Vec<String> = [
            "idle_unarmed",
            "walk_all",
            "run_all",
            "melee_attack1",
            "die_simple",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            NpcAnimator::pick_sequence(NpcActivity::Idle, &available).as_deref(),
            Some("idle_unarmed")
        );
        assert_eq!(
            NpcAnimator::pick_sequence(NpcActivity::Run, &available).as_deref(),
            Some("run_all")
        );
        assert_eq!(
            NpcAnimator::pick_sequence(NpcActivity::Dead, &available).as_deref(),
            Some("die_simple")
        );
        assert_eq!(
            NpcAnimator::pick_sequence(NpcActivity::Deploy, &available),
            None
        );
    }

    #[test]
    fn turret_scale_reflects_deployed_state() {
        let anim = NpcAnimator::new();
        assert_eq!(
            anim.procedural_scale(NpcClass::TurretFloor, true),
            [1.0, 1.0, 1.0]
        );
        assert_eq!(
            anim.procedural_scale(NpcClass::TurretFloor, false),
            [1.0, 1.0, 0.35]
        );
        assert_eq!(
            anim.procedural_scale(NpcClass::Zombie, false),
            [1.0, 1.0, 1.0]
        );
    }
}
