//! HEV suit state, auxiliary power (`aux_power`) and its three consumers.
//!
//! Auxiliary power is its own `0..=100` resource, independent of health,
//! armor/battery and weapons. It exists only while the HEV suit is equipped:
//! `item_suit` grants the suit and initialises aux to 100. Without the suit
//! no device can be toggled and aux stays at 0.
//!
//! Constants and behaviour follow HL2 single-player (`hl2_player.cpp`,
//! `SuitPower_*` / `HandleSpeedChanges`):
//!
//! - **Sprint** (`bits_SUIT_DEVICE_SPRINT`): drains 12.5/s (100 units in 8 s)
//!   only while the player is actually moving horizontally. Starting a sprint
//!   requires at least [`SPRINT_MIN_AUX`] (10) aux power. Releasing Shift
//!   stops the device and applies HL2's 0.1 s off-penalty (1.25 aux), which
//!   together with the recharge delay prevents rapid-tapping exploits.
//! - **Flashlight** (`bits_SUIT_DEVICE_FLASHLIGHT`): drains 2.222/s (100 units
//!   in 45 s, base HL2 — Episode Two moved the flashlight to its own battery).
//!   Turns itself off once aux drops below [`FLASHLIGHT_MIN_AUX`] (4.8, just
//!   below one 5% HUD notch) and is denied at empty aux.
//! - **Breather** (`bits_SUIT_DEVICE_BREATHER`): automatically active while
//!   the player is submerged; drains 6.7/s (100 units in ~15 s). At zero aux
//!   the device stays active while still underwater (so aux cannot recharge
//!   until surfacing) and sprint/flashlight are shut off. Surfacing removes
//!   the breather (0.1 s off-penalty), then aux recharges after the idle delay.
//! - **Recharge**: once every device is off, wait [`RECHARGE_DELAY_SECS`]
//!   (0.5 s), then charge at 12.5/s (100 units in 8 s).
//!
//! These are deliberately HL2 values (not Episode Two's separate flashlight
//! battery) because the requested shared-resource behaviour is the HL2
//! flashlight/sprint/breather aux model.

/// Maximum auxiliary power (HL2 `m_flSuitPower` range).
pub const MAX_AUX_POWER: f32 = 100.0;
/// Sprint drain (percent per second): 100 units in 8 s.
pub const SPRINT_DRAIN_PER_SEC: f32 = 12.5;
/// Base-HL2 flashlight drain (percent per second): 100 units in 45 s.
pub const FLASHLIGHT_DRAIN_PER_SEC: f32 = 2.222;
/// Breather drain while submerged (percent per second): 100 units in ~15 s.
pub const BREATHER_DRAIN_PER_SEC: f32 = 6.7;
/// Aux recharge rate once the idle delay has elapsed: 100 units in 8 s.
pub const AUX_CHARGE_PER_SEC: f32 = 12.5;
/// Delay after the last device switches off before recharge begins (seconds).
pub const RECHARGE_DELAY_SECS: f32 = 0.5;
/// Minimum aux required to *start* a sprint (HL2 `StartSprinting` check).
pub const SPRINT_MIN_AUX: f32 = 10.0;
/// Flashlight auto-off threshold (just below one 5% aux notch, HL2).
pub const FLASHLIGHT_MIN_AUX: f32 = 4.8;
/// HL2 exploit guard: stopping a device drains 0.1 s worth of its rate.
pub const DEVICE_OFF_DRAIN_SECS: f32 = 0.1;

/// Internal dt clamp so a stalled frame cannot empty or refill aux in one step.
const MAX_SUIT_DT: f32 = 0.1;

/// Per-step suit inputs sampled from movement/water state.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SuitInput {
    /// Shift / IN_SPEED held while player control is live.
    pub sprint_held: bool,
    /// True while the player is trying to move horizontally (sprint drains
    /// only when moving, matching HL2's zero-velocity exception).
    pub moving: bool,
    /// True when the camera/player is inside an underwater volume.
    pub underwater: bool,
}

/// Edge/result summary returned by [`SuitState::step`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SuitStep {
    /// True while the sprint device/speed tier is active after this step.
    pub sprinting: bool,
    pub sprint_started: bool,
    pub sprint_denied: bool,
    pub underwater_entered: bool,
    pub underwater_left: bool,
    pub breather_depleted: bool,
    pub flashlight_auto_off: bool,
    pub aux_power: f32,
}

/// Outcome of [`SuitState::toggle_flashlight`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlashlightToggle {
    TurnedOn,
    TurnedOff,
    /// No suit equipped, or aux is empty.
    Denied,
}

/// Persistent HEV suit + auxiliary power state.
#[derive(Debug, Clone, PartialEq)]
pub struct SuitState {
    /// Player owns the HEV suit (`item_suit` collected).
    pub equipped: bool,
    /// Auxiliary power `0..=MAX_AUX_POWER` (separate from armor/battery).
    pub aux_power: f32,
    /// Flashlight toggle state (only meaningful while equipped).
    pub flashlight_on: bool,
    /// Sprint device active (Shift held with a valid start, until release or
    /// aux depletion).
    pub sprinting: bool,
    /// Last sampled submerged state (also drives the HUD/audio cue even
    /// without a suit; aux is only drained when equipped).
    pub underwater: bool,
    /// Active aux drain rate from the last step (HUD/F2 diagnostics).
    pub drain_rate_per_sec: f32,
    /// Previous Shift state for rising/falling-edge sprint handling.
    prev_sprint_held: bool,
    /// Seconds since all devices were last off (recharge delay timer).
    idle_time: f32,
    /// Emit the breather-depleted cue once per submerged empty-aux episode.
    breather_warned: bool,
}

impl Default for SuitState {
    fn default() -> Self {
        Self::new()
    }
}

impl SuitState {
    /// Fresh player without the HEV suit (campaign Chapter 1 start).
    pub fn new() -> Self {
        Self {
            equipped: false,
            aux_power: 0.0,
            flashlight_on: false,
            sprinting: false,
            underwater: false,
            drain_rate_per_sec: 0.0,
            prev_sprint_held: false,
            idle_time: 0.0,
            breather_warned: false,
        }
    }

    /// Suit-equipped state with full auxiliary power (sandbox default).
    pub fn with_suit() -> Self {
        let mut suit = Self::new();
        suit.grant_suit();
        suit
    }

    fn clear_devices(&mut self) {
        self.flashlight_on = false;
        self.sprinting = false;
        self.underwater = false;
        self.drain_rate_per_sec = 0.0;
        self.prev_sprint_held = false;
        self.idle_time = 0.0;
        self.breather_warned = false;
    }

    /// Grant the HEV suit (`item_suit`). Returns true when newly equipped;
    /// initialises aux to full. A duplicate pickup leaves aux untouched
    /// (existing battery/armor pickup behaviour handles the duplicate).
    pub fn grant_suit(&mut self) -> bool {
        if self.equipped {
            return false;
        }
        self.equipped = true;
        self.aux_power = MAX_AUX_POWER;
        self.clear_devices();
        true
    }

    /// Equip the suit with full aux, clearing all devices (campaign chapter
    /// start/reset path).
    pub fn equip_full(&mut self) {
        self.equipped = true;
        self.aux_power = MAX_AUX_POWER;
        self.clear_devices();
    }

    /// Remove the suit (used when a campaign session starts at Chapter 1).
    pub fn remove_suit(&mut self) {
        self.equipped = false;
        self.aux_power = 0.0;
        self.clear_devices();
    }

    /// Clamp/set aux power for debug hooks and tests. Without the suit aux is
    /// forced back to zero; zero power also switches devices off.
    pub fn set_aux_power(&mut self, value: f32) {
        if !self.equipped {
            self.aux_power = 0.0;
            return;
        }
        self.aux_power = if value.is_finite() {
            value.clamp(0.0, MAX_AUX_POWER)
        } else {
            0.0
        };
        if self.aux_power <= 0.0 {
            self.flashlight_on = false;
            self.sprinting = false;
        }
    }

    /// Restore carried state after a map transition (`CombatCarry`).
    /// Transient device/submerge state restarts fresh on the new map.
    pub fn restore(&mut self, equipped: bool, aux_power: f32, flashlight_on: bool) {
        self.clear_devices();
        self.equipped = equipped;
        if equipped {
            self.aux_power = if aux_power.is_finite() {
                aux_power.clamp(0.0, MAX_AUX_POWER)
            } else {
                MAX_AUX_POWER
            };
            self.flashlight_on = flashlight_on && self.aux_power > 0.0;
        } else {
            self.aux_power = 0.0;
        }
    }

    /// Toggle the flashlight (F key). Requires the suit; turning on is denied
    /// when aux is empty. Turning off applies HL2's 0.1 s off-penalty.
    pub fn toggle_flashlight(&mut self) -> FlashlightToggle {
        if !self.equipped {
            return FlashlightToggle::Denied;
        }
        if self.flashlight_on {
            self.flashlight_on = false;
            self.apply_off_penalty(FLASHLIGHT_DRAIN_PER_SEC);
            return FlashlightToggle::TurnedOff;
        }
        if self.aux_power <= 0.0 {
            return FlashlightToggle::Denied;
        }
        self.flashlight_on = true;
        self.idle_time = 0.0;
        FlashlightToggle::TurnedOn
    }

    /// Respawn: keep suit ownership, refill aux and switch all devices off.
    pub fn on_respawn(&mut self) {
        if self.equipped {
            self.aux_power = MAX_AUX_POWER;
            self.clear_devices();
        } else {
            self.aux_power = 0.0;
            self.clear_devices();
        }
    }

    fn apply_off_penalty(&mut self, rate: f32) {
        let penalty = rate * DEVICE_OFF_DRAIN_SECS;
        self.aux_power = (self.aux_power - penalty).max(0.0);
        self.idle_time = 0.0;
    }

    /// Advance suit devices, drain/recharge aux and track edges. `dt` is
    /// clamped to `0..=0.1` s; non-finite/non-positive dt is a no-op that
    /// returns the current sprinting/aux values (edges are not consumed).
    pub fn step(&mut self, dt: f32, input: SuitInput) -> SuitStep {
        let mut out = SuitStep::default();
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(MAX_SUIT_DT)
        } else {
            0.0
        };
        if dt <= 0.0 {
            out.sprinting = self.sprinting;
            out.aux_power = self.aux_power;
            return out;
        }

        // Track submerge transitions even without a suit (HUD/audio cue).
        // Aux drain from the breather only happens while equipped.
        if input.underwater != self.underwater {
            if input.underwater {
                self.underwater = true;
                self.idle_time = 0.0;
                out.underwater_entered = true;
            } else {
                self.underwater = false;
                if self.equipped {
                    // HL2 SetPlayerUnderwater(false) -> RemoveDevice.
                    self.apply_off_penalty(BREATHER_DRAIN_PER_SEC);
                }
                self.idle_time = 0.0;
                self.breather_warned = false;
                out.underwater_left = true;
            }
        }

        if !self.equipped {
            // No suit: aux is nonexistent, devices unavailable, no drain/use.
            self.aux_power = 0.0;
            self.flashlight_on = false;
            self.sprinting = false;
            self.idle_time = 0.0;
            self.drain_rate_per_sec = 0.0;
            self.prev_sprint_held = input.sprint_held;
            out.sprinting = false;
            out.aux_power = 0.0;
            return out;
        }

        // Sprint is edge-triggered like HL2 HandleSpeedChanges: pressing Shift
        // starts it when aux >= 10; holding Shift through a depletion does not
        // auto-restart until Shift is released and pressed again.
        let pressed = input.sprint_held && !self.prev_sprint_held;
        let released = !input.sprint_held && self.prev_sprint_held;
        self.prev_sprint_held = input.sprint_held;
        if released && self.sprinting {
            self.sprinting = false;
            self.apply_off_penalty(SPRINT_DRAIN_PER_SEC);
        }
        if pressed {
            if self.aux_power < SPRINT_MIN_AUX {
                out.sprint_denied = true;
            } else if !self.sprinting {
                self.sprinting = true;
                self.idle_time = 0.0;
                out.sprint_started = true;
            }
        }

        let breather_active = self.underwater;
        let flashlight_active = self.flashlight_on;
        let sprint_active = self.sprinting;
        let any_device = breather_active || flashlight_active || sprint_active;
        if any_device {
            let mut load = 0.0;
            if sprint_active && input.moving {
                load += SPRINT_DRAIN_PER_SEC;
            }
            if flashlight_active {
                load += FLASHLIGHT_DRAIN_PER_SEC;
            }
            if breather_active {
                load += BREATHER_DRAIN_PER_SEC;
            }
            self.idle_time = 0.0;
            if load > 0.0 {
                let drain = load * dt;
                if self.aux_power - drain < 0.0 {
                    // HL2 SuitPower_Drain: clamp at zero and fail; sprint and
                    // the legacy (shared-aux) flashlight switch off, while the
                    // breather device remains active until surfacing.
                    self.aux_power = 0.0;
                    if self.sprinting {
                        self.sprinting = false;
                        self.idle_time = 0.0;
                    }
                    if self.flashlight_on {
                        self.flashlight_on = false;
                        out.flashlight_auto_off = true;
                        self.idle_time = 0.0;
                    }
                } else {
                    self.aux_power -= drain;
                }
            }
            if self.flashlight_on && self.aux_power < FLASHLIGHT_MIN_AUX {
                self.flashlight_on = false;
                out.flashlight_auto_off = true;
                self.idle_time = 0.0;
            }
            if breather_active && self.aux_power <= 0.0 && !self.breather_warned {
                self.breather_warned = true;
                out.breather_depleted = true;
            }
            if !breather_active {
                self.breather_warned = false;
            }
        }

        // Recharge only when every device is off (including sprint held
        // stationary) and the 0.5 s idle delay has elapsed.
        let any_device_after = self.sprinting || self.flashlight_on || self.underwater;
        if any_device_after {
            self.idle_time = 0.0;
        } else if self.aux_power < MAX_AUX_POWER {
            self.idle_time += dt;
            if self.idle_time >= RECHARGE_DELAY_SECS {
                self.aux_power = (self.aux_power + AUX_CHARGE_PER_SEC * dt).min(MAX_AUX_POWER);
            }
        } else {
            self.idle_time = 0.0;
        }

        let mut active_load = 0.0;
        if self.sprinting && input.moving {
            active_load += SPRINT_DRAIN_PER_SEC;
        }
        if self.flashlight_on {
            active_load += FLASHLIGHT_DRAIN_PER_SEC;
        }
        if self.underwater {
            active_load += BREATHER_DRAIN_PER_SEC;
        }
        self.drain_rate_per_sec = active_load;

        out.sprinting = self.sprinting;
        out.aux_power = self.aux_power;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f32 = 1.0 / 120.0;

    fn run_steps(suit: &mut SuitState, seconds: f32, input: SuitInput) -> SuitStep {
        let steps = (seconds / DT).round() as u32;
        let mut last = SuitStep::default();
        for _ in 0..steps {
            last = suit.step(DT, input);
        }
        last
    }

    #[test]
    fn aux_is_separate_from_suit_and_starts_full_on_grant() {
        let mut suit = SuitState::new();
        assert!(!suit.equipped);
        assert_eq!(suit.aux_power, 0.0);
        assert_eq!(suit.toggle_flashlight(), FlashlightToggle::Denied);
        // Granting the suit initialises aux to 100; duplicates are no-ops.
        assert!(suit.grant_suit());
        assert!(suit.equipped);
        assert_eq!(suit.aux_power, MAX_AUX_POWER);
        suit.set_aux_power(42.0);
        assert!(!suit.grant_suit());
        assert_eq!(suit.aux_power, 42.0);
        // Losing the suit clears aux and denies the flashlight.
        suit.remove_suit();
        assert!(!suit.equipped);
        assert_eq!(suit.aux_power, 0.0);
        assert_eq!(suit.toggle_flashlight(), FlashlightToggle::Denied);
    }

    #[test]
    fn flashlight_toggle_drains_auto_off_and_denies_empty() {
        let mut suit = SuitState::with_suit();
        assert_eq!(suit.toggle_flashlight(), FlashlightToggle::TurnedOn);
        assert!(suit.flashlight_on);
        // 10 s of flashlight drain = 22.22 aux (2.222/s), no other consumers.
        let step = run_steps(&mut suit, 10.0, SuitInput::default());
        assert!(!step.flashlight_auto_off);
        assert!(
            (suit.aux_power - (100.0 - 10.0 * FLASHLIGHT_DRAIN_PER_SEC)).abs() < 0.05,
            "aux {}",
            suit.aux_power
        );
        // Toggling off is immediate and applies HL2's 0.1 s off-penalty.
        let before_off = suit.aux_power;
        assert_eq!(suit.toggle_flashlight(), FlashlightToggle::TurnedOff);
        assert!(!suit.flashlight_on);
        assert!(
            (before_off - suit.aux_power - FLASHLIGHT_DRAIN_PER_SEC * 0.1).abs() < 1e-4,
            "off penalty {} -> {}",
            before_off,
            suit.aux_power
        );
        // Idle delay 0.5 s, then recharge at 12.5/s.
        let mut idle = SuitState::with_suit();
        idle.set_aux_power(50.0);
        run_steps(&mut idle, 0.45, SuitInput::default());
        assert!(
            (idle.aux_power - 50.0).abs() < 1e-4,
            "no charge before delay"
        );
        run_steps(&mut idle, 1.55, SuitInput::default());
        assert!(
            (idle.aux_power - (50.0 + 1.5 * AUX_CHARGE_PER_SEC)).abs() < 0.2,
            "aux after 1.55s idle {}",
            idle.aux_power
        );
        // Recharge caps at 100.
        run_steps(&mut idle, 10.0, SuitInput::default());
        assert_eq!(idle.aux_power, MAX_AUX_POWER);

        // Auto-off below 4.8 aux (not only at zero).
        let mut low = SuitState::with_suit();
        low.set_aux_power(6.0);
        assert_eq!(low.toggle_flashlight(), FlashlightToggle::TurnedOn);
        let mut auto_off = false;
        let mut auto_off_step = 0u32;
        for step in 1..=120u32 {
            let result = low.step(DT, SuitInput::default());
            if result.flashlight_auto_off {
                auto_off = true;
                auto_off_step = step;
                break;
            }
        }
        assert!(auto_off, "flashlight auto-off below notch");
        assert!(!low.flashlight_on);
        assert!(low.aux_power < FLASHLIGHT_MIN_AUX);
        // 6.0 -> 4.8 at 2.222/s is ~0.54 s (not instant, not delayed to 0).
        assert!((50..=80).contains(&auto_off_step), "step {auto_off_step}");

        // Empty aux denies turning the flashlight on.
        let mut empty = SuitState::with_suit();
        empty.set_aux_power(0.0);
        assert_eq!(empty.toggle_flashlight(), FlashlightToggle::Denied);
        assert!(!empty.flashlight_on);
    }

    #[test]
    fn sprint_gating_drain_debounce_and_walking_release_recharge() {
        // No suit: Shift never starts sprint or drains anything.
        let mut bare = SuitState::new();
        let step = bare.step(
            DT,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(!step.sprinting);
        assert!(!step.sprint_started);
        assert_eq!(bare.aux_power, 0.0);

        // With suit: Shift press starts the sprint device; drain only while
        // actually moving horizontally.
        let mut suit = SuitState::with_suit();
        let step = suit.step(
            DT,
            SuitInput {
                sprint_held: true,
                moving: false,
                underwater: false,
            },
        );
        assert!(step.sprint_started && step.sprinting);
        run_steps(
            &mut suit,
            1.0,
            SuitInput {
                sprint_held: true,
                moving: false,
                underwater: false,
            },
        );
        assert!(
            (suit.aux_power - MAX_AUX_POWER).abs() < 1e-4,
            "stationary sprint must not drain: {}",
            suit.aux_power
        );
        run_steps(
            &mut suit,
            1.0,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(
            (suit.aux_power - (MAX_AUX_POWER - SPRINT_DRAIN_PER_SEC)).abs() < 0.05,
            "moving sprint drain {}",
            suit.aux_power
        );
        // Release stops the device and applies 0.1 s off-penalty.
        let before_release = suit.aux_power;
        let step = suit.step(
            DT,
            SuitInput {
                sprint_held: false,
                moving: false,
                underwater: false,
            },
        );
        assert!(!step.sprinting);
        assert!(
            (before_release - suit.aux_power - SPRINT_DRAIN_PER_SEC * 0.1).abs() < 1e-3,
            "sprint stop penalty"
        );

        // Start threshold: aux < 10 denies sprint start (HL2 StartSprinting).
        let mut weak = SuitState::with_suit();
        weak.set_aux_power(9.0);
        let step = weak.step(
            DT,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(step.sprint_denied);
        assert!(!step.sprinting);
        assert!((weak.aux_power - 9.0).abs() < 1e-4);
        // Release + recharge above 10 + fresh press starts again.
        weak.step(
            DT,
            SuitInput {
                sprint_held: false,
                moving: false,
                underwater: false,
            },
        );
        run_steps(&mut weak, 2.0, SuitInput::default());
        assert!(weak.aux_power >= SPRINT_MIN_AUX);
        let step = weak.step(
            DT,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(step.sprint_started && step.sprinting);

        // Depletion while sprinting: devices turn off, aux clamps at 0, and
        // holding Shift cannot restart until released and pressed again.
        let mut drain = SuitState::with_suit();
        drain.set_aux_power(20.0);
        let held = SuitInput {
            sprint_held: true,
            moving: true,
            underwater: false,
        };
        drain.step(DT, held);
        let mut stopped = false;
        for _ in 0..480 {
            let step = drain.step(DT, held);
            if !step.sprinting {
                assert_eq!(step.aux_power, 0.0, "sprint stops exactly at empty aux");
                stopped = true;
                break;
            }
        }
        assert!(stopped, "sprint stops when aux empties");
        // Holding Shift through depletion: device off, so aux recharges after
        // 0.5 s, but sprint does not auto-restart without a new press edge.
        run_steps(
            &mut drain,
            2.0,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(drain.aux_power > 0.0, "aux recharges while Shift held idle");
        assert!(
            !drain.sprinting,
            "depleted sprint stays debounced while held"
        );
        // Releasing then pressing again (with aux >= 10) resumes sprinting.
        drain.step(
            DT,
            SuitInput {
                sprint_held: false,
                moving: false,
                underwater: false,
            },
        );
        drain.set_aux_power(50.0);
        let step = drain.step(
            DT,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: false,
            },
        );
        assert!(step.sprint_started && step.sprinting);
    }

    #[test]
    fn underwater_breather_drains_and_surfacing_recharges() {
        // Suitless: submerge cue fires but no aux use exists.
        let mut bare = SuitState::new();
        let step = bare.step(
            DT,
            SuitInput {
                sprint_held: false,
                moving: false,
                underwater: true,
            },
        );
        assert!(step.underwater_entered);
        assert!(!step.breather_depleted, "no suit: no aux breather use");
        assert_eq!(bare.aux_power, 0.0);
        run_steps(
            &mut bare,
            5.0,
            SuitInput {
                sprint_held: false,
                moving: false,
                underwater: true,
            },
        );
        assert_eq!(bare.aux_power, 0.0);

        // Suit: 10 s submerged = 67 aux drained at 6.7/s.
        let mut suit = SuitState::with_suit();
        let step = suit.step(
            DT,
            SuitInput {
                underwater: true,
                ..Default::default()
            },
        );
        assert!(step.underwater_entered);
        let step = run_steps(
            &mut suit,
            10.0,
            SuitInput {
                underwater: true,
                ..Default::default()
            },
        );
        assert!(!step.breather_depleted);
        assert!(
            (suit.aux_power - (100.0 - 10.0 * BREATHER_DRAIN_PER_SEC)).abs() < 0.1,
            "breather drain {}",
            suit.aux_power
        );
        // Empty while submerged: breather stays active, aux pins at 0 and
        // cannot recharge underwater; one depletion event fires.
        suit.set_aux_power(3.0);
        let mut depleted_events = 0;
        for _ in 0..120 {
            let step = suit.step(
                DT,
                SuitInput {
                    underwater: true,
                    ..Default::default()
                },
            );
            if step.breather_depleted {
                depleted_events += 1;
            }
        }
        assert_eq!(depleted_events, 1, "breather depletion cue once");
        assert_eq!(suit.aux_power, 0.0);
        run_steps(
            &mut suit,
            5.0,
            SuitInput {
                underwater: true,
                ..Default::default()
            },
        );
        assert_eq!(suit.aux_power, 0.0, "no recharge while submerged");

        // Surface: breather removed; idle delay then recharge resumes.
        suit.set_aux_power(40.0);
        suit.step(
            DT,
            SuitInput {
                underwater: true,
                ..Default::default()
            },
        );
        let step = suit.step(DT, SuitInput::default());
        assert!(step.underwater_left);
        // Surface removal applies 0.1 s breather off-penalty (0.67).
        assert!(
            (suit.aux_power - (40.0 - 0.1 * BREATHER_DRAIN_PER_SEC - DT * BREATHER_DRAIN_PER_SEC))
                .abs()
                < 0.05,
            "surface penalty {}",
            suit.aux_power
        );
        let after_surface = suit.aux_power;
        run_steps(&mut suit, 0.45, SuitInput::default());
        assert!(
            (suit.aux_power - after_surface).abs() < 1e-3,
            "recharge waits for idle delay after surfacing"
        );
        let step = run_steps(&mut suit, 2.05, SuitInput::default());
        assert!(
            (step.aux_power - (after_surface + (2.0) * AUX_CHARGE_PER_SEC)).abs() < 0.25,
            "recharge after surfacing {}",
            step.aux_power
        );

        // Breather depletion also shuts off sprint/flashlight sharing aux.
        let mut both = SuitState::with_suit();
        both.set_aux_power(5.0);
        assert_eq!(both.toggle_flashlight(), FlashlightToggle::TurnedOn);
        for _ in 0..120 {
            both.step(
                DT,
                SuitInput {
                    underwater: true,
                    ..Default::default()
                },
            );
        }
        assert_eq!(both.aux_power, 0.0);
        assert!(!both.flashlight_on);
    }

    #[test]
    fn zero_or_nan_dt_is_a_safe_noop() {
        let mut suit = SuitState::with_suit();
        let before = suit.clone();
        let step = suit.step(
            0.0,
            SuitInput {
                sprint_held: true,
                moving: true,
                underwater: true,
            },
        );
        assert_eq!(suit, before);
        assert!(!step.sprinting);
        let step = suit.step(f32::NAN, SuitInput::default());
        assert_eq!(suit, before);
        assert_eq!(step.aux_power, before.aux_power);
    }
}
