//! Deterministic stereo reverb / DSP send.
//!
//! The processor is a compact Freeverb/Schroeder-style network: a mono-summed
//! input feeds a pre-delay line, eight parallel damped feedback comb filters
//! and four series all-pass diffusers per channel. The left/right banks use
//! offset delay lengths (the classic 23-sample stereo spread at 44.1 kHz) so
//! the wet signal is stereo while the send stays cheap. All delay buffers are
//! ordinary fixed-size `Vec<f32>` allocations owned by [`Reverb`]; the render
//! path (`process_sample`, `process_stereo`, `process_interleaved`) never
//! allocates, locks, or touches the filesystem.
//!
//! Source's `dsp` soundscape ids 0..=28 are the legacy `room_type` slots
//! documented in the shipped `soundscapes.txt` header (`0 = Normal/off`,
//! `1 = Generic`, `2..4 = Metal Small/Medium/Large`, `5..7 = Tunnel ...`,
//! `8..10 = Chamber ...`, `11..13 = Bright ...`, `14..16 = Water 1..3`,
//! `17..19 = Concrete ...`, `20..22 = Big 1..3`, `23..25 = Cavern ...`,
//! `26..28 = Weirdo 1..3`). This crate is not bit-exact Valve DSP: each id
//! maps to a deterministic approximation with a room feedback, high-frequency
//! damping, pre-delay, wet and dry value. Unknown ids fall back to
//! [`DspPreset::Generic`] in the app layer; [`DspPreset::from_source_id`]
//! itself only accepts 0..=28.

/// Freeverb comb delay lengths in samples at 44.1 kHz.
const COMB_TUNINGS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
/// Freeverb all-pass delay lengths in samples at 44.1 kHz.
const ALLPASS_TUNINGS: [usize; 4] = [556, 441, 341, 225];
/// Right-channel delay offset (samples at 44.1 kHz).
const STEREO_SPREAD: usize = 23;
const BASE_TUNING_RATE: u32 = 44_100;
/// Longest wet pre-delay supported by any preset (seconds).
const MAX_PRE_DELAY_SECS: f32 = 0.12;
/// Upper bound for soundscape `dsp_volume` wet scaling.
pub const MAX_DSP_VOLUME: f32 = 2.0;

/// Internal reverb presets / Source soundscape DSP room ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DspPreset {
    Off,
    Generic,
    MetalSmall,
    MetalMedium,
    MetalLarge,
    TunnelSmall,
    TunnelMedium,
    TunnelLarge,
    ChamberSmall,
    ChamberMedium,
    ChamberLarge,
    BrightSmall,
    BrightMedium,
    BrightLarge,
    Water1,
    Water2,
    Water3,
    ConcreteSmall,
    ConcreteMedium,
    ConcreteLarge,
    Big1,
    Big2,
    Big3,
    CavernSmall,
    CavernMedium,
    CavernLarge,
    Weirdo1,
    Weirdo2,
    Weirdo3,
}

impl DspPreset {
    /// Every preset in Source id order (0..=28).
    pub const ALL: [DspPreset; 29] = [
        Self::Off,
        Self::Generic,
        Self::MetalSmall,
        Self::MetalMedium,
        Self::MetalLarge,
        Self::TunnelSmall,
        Self::TunnelMedium,
        Self::TunnelLarge,
        Self::ChamberSmall,
        Self::ChamberMedium,
        Self::ChamberLarge,
        Self::BrightSmall,
        Self::BrightMedium,
        Self::BrightLarge,
        Self::Water1,
        Self::Water2,
        Self::Water3,
        Self::ConcreteSmall,
        Self::ConcreteMedium,
        Self::ConcreteLarge,
        Self::Big1,
        Self::Big2,
        Self::Big3,
        Self::CavernSmall,
        Self::CavernMedium,
        Self::CavernLarge,
        Self::Weirdo1,
        Self::Weirdo2,
        Self::Weirdo3,
    ];

    /// Map a Source soundscape `dsp` room id (legacy `room_type` 0..=28).
    pub fn from_source_id(id: i32) -> Option<Self> {
        Self::ALL.get(usize::try_from(id).ok()?).copied()
    }

    /// Source soundscape room id for this preset.
    pub fn source_id(self) -> i32 {
        Self::ALL
            .iter()
            .position(|preset| *preset == self)
            .map(|index| index as i32)
            .unwrap_or(0)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Generic => "Generic",
            Self::MetalSmall => "Metal Small",
            Self::MetalMedium => "Metal Medium",
            Self::MetalLarge => "Metal Large",
            Self::TunnelSmall => "Tunnel Small",
            Self::TunnelMedium => "Tunnel Medium",
            Self::TunnelLarge => "Tunnel Large",
            Self::ChamberSmall => "Chamber Small",
            Self::ChamberMedium => "Chamber Medium",
            Self::ChamberLarge => "Chamber Large",
            Self::BrightSmall => "Bright Small",
            Self::BrightMedium => "Bright Medium",
            Self::BrightLarge => "Bright Large",
            Self::Water1 => "Water 1",
            Self::Water2 => "Water 2",
            Self::Water3 => "Water 3",
            Self::ConcreteSmall => "Concrete Small",
            Self::ConcreteMedium => "Concrete Medium",
            Self::ConcreteLarge => "Concrete Large",
            Self::Big1 => "Big 1",
            Self::Big2 => "Big 2",
            Self::Big3 => "Big 3",
            Self::CavernSmall => "Cavern Small",
            Self::CavernMedium => "Cavern Medium",
            Self::CavernLarge => "Cavern Large",
            Self::Weirdo1 => "Weirdo 1",
            Self::Weirdo2 => "Weirdo 2",
            Self::Weirdo3 => "Weirdo 3",
        }
    }

    /// Approximate reverb parameters for this room type.
    pub fn params(self) -> ReverbParams {
        let (feedback, damping, wet, pre_delay_secs) = match self {
            Self::Off => (0.0, 0.0, 0.0, 0.0),
            Self::Generic => (0.82, 0.35, 0.50, 0.012),
            Self::MetalSmall => (0.74, 0.15, 0.38, 0.005),
            Self::MetalMedium => (0.82, 0.15, 0.48, 0.010),
            Self::MetalLarge => (0.89, 0.18, 0.58, 0.018),
            Self::TunnelSmall => (0.84, 0.25, 0.46, 0.020),
            Self::TunnelMedium => (0.89, 0.25, 0.56, 0.032),
            Self::TunnelLarge => (0.93, 0.28, 0.65, 0.045),
            Self::ChamberSmall => (0.76, 0.45, 0.36, 0.008),
            Self::ChamberMedium => (0.83, 0.45, 0.46, 0.016),
            Self::ChamberLarge => (0.89, 0.48, 0.55, 0.026),
            Self::BrightSmall => (0.70, 0.10, 0.34, 0.004),
            Self::BrightMedium => (0.78, 0.10, 0.42, 0.009),
            Self::BrightLarge => (0.85, 0.12, 0.50, 0.015),
            Self::Water1 => (0.75, 0.65, 0.44, 0.018),
            Self::Water2 => (0.82, 0.70, 0.52, 0.030),
            Self::Water3 => (0.88, 0.75, 0.60, 0.045),
            Self::ConcreteSmall => (0.76, 0.55, 0.38, 0.007),
            Self::ConcreteMedium => (0.83, 0.58, 0.46, 0.014),
            Self::ConcreteLarge => (0.90, 0.60, 0.54, 0.024),
            Self::Big1 => (0.88, 0.40, 0.53, 0.030),
            Self::Big2 => (0.91, 0.42, 0.60, 0.040),
            Self::Big3 => (0.93, 0.45, 0.66, 0.050),
            Self::CavernSmall => (0.86, 0.50, 0.54, 0.025),
            Self::CavernMedium => (0.91, 0.52, 0.62, 0.040),
            Self::CavernLarge => (0.945, 0.55, 0.72, 0.060),
            Self::Weirdo1 => (0.90, 0.35, 0.58, 0.035),
            Self::Weirdo2 => (0.84, 0.50, 0.50, 0.020),
            Self::Weirdo3 => (0.925, 0.60, 0.66, 0.055),
        };
        ReverbParams {
            feedback,
            damping,
            wet,
            dry: 1.0,
            pre_delay_secs,
        }
    }
}

/// Reverb parameters (linear gains, normalized feedback/damping controls).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReverbParams {
    /// Comb feedback `0..=0.97`.
    pub feedback: f32,
    /// High-frequency damping in the comb loop `0..=0.95`.
    pub damping: f32,
    /// Wet output gain.
    pub wet: f32,
    /// Dry output gain.
    pub dry: f32,
    /// Wet pre-delay in seconds (`0..=0.12`).
    pub pre_delay_secs: f32,
}

impl Default for ReverbParams {
    fn default() -> Self {
        DspPreset::Off.params()
    }
}

fn sanitize_params(params: ReverbParams) -> ReverbParams {
    ReverbParams {
        feedback: if params.feedback.is_finite() {
            params.feedback.clamp(0.0, 0.97)
        } else {
            0.0
        },
        damping: if params.damping.is_finite() {
            params.damping.clamp(0.0, 0.95)
        } else {
            0.0
        },
        wet: if params.wet.is_finite() {
            params.wet.clamp(0.0, 8.0)
        } else {
            0.0
        },
        dry: if params.dry.is_finite() {
            params.dry.clamp(0.0, 2.0)
        } else {
            1.0
        },
        pre_delay_secs: if params.pre_delay_secs.is_finite() {
            params.pre_delay_secs.clamp(0.0, MAX_PRE_DELAY_SECS)
        } else {
            0.0
        },
    }
}

fn lerp_params(a: ReverbParams, b: ReverbParams, t: f32) -> ReverbParams {
    let t = t.clamp(0.0, 1.0);
    let lerp = |x: f32, y: f32| x + (y - x) * t;
    ReverbParams {
        feedback: lerp(a.feedback, b.feedback),
        damping: lerp(a.damping, b.damping),
        wet: lerp(a.wet, b.wet),
        dry: lerp(a.dry, b.dry),
        pre_delay_secs: lerp(a.pre_delay_secs, b.pre_delay_secs),
    }
}

#[derive(Debug, Clone)]
struct Comb {
    buffer: Vec<f32>,
    index: usize,
    filter_store: f32,
}

impl Comb {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            index: 0,
            filter_store: 0.0,
        }
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
        self.filter_store = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp1: f32, damp2: f32) -> f32 {
        let out = self.buffer[self.index];
        self.filter_store = out * damp2 + self.filter_store * damp1;
        if self.filter_store.abs() < 1e-18 {
            self.filter_store = 0.0;
        }
        let mut value = input + self.filter_store * feedback;
        if !value.is_finite() {
            value = 0.0;
        }
        self.buffer[self.index] = value;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct Allpass {
    buffer: Vec<f32>,
    index: usize,
}

impl Allpass {
    fn new(len: usize) -> Self {
        Self {
            buffer: vec![0.0; len.max(1)],
            index: 0,
        }
    }

    fn reset(&mut self) {
        self.buffer.fill(0.0);
        self.index = 0;
    }

    #[inline]
    fn process(&mut self, input: f32) -> f32 {
        let bufout = self.buffer[self.index];
        let output = bufout - input;
        let mut value = input + bufout * 0.5;
        if !value.is_finite() {
            value = 0.0;
        }
        if value.abs() < 1e-20 {
            value = 0.0;
        }
        self.buffer[self.index] = value;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

fn tuning_samples(base: usize, rate: u32) -> usize {
    let scaled = (base as u64 * u64::from(rate) + u64::from(BASE_TUNING_RATE / 2))
        / u64::from(BASE_TUNING_RATE);
    (scaled as usize).max(1)
}

fn clamp_output(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Fixed-state stereo reverb processor. Not internally synchronized; the
/// mixer owns one and calls it from the render path.
#[derive(Debug, Clone)]
pub struct Reverb {
    sample_rate: u32,
    preset: DspPreset,
    wet_scale: f32,
    current: ReverbParams,
    fade_from: ReverbParams,
    fade_to: ReverbParams,
    fade_total_frames: u32,
    fade_frames_left: u32,
    fade_to_off: bool,
    combs_l: Vec<Comb>,
    combs_r: Vec<Comb>,
    allpass_l: Vec<Allpass>,
    allpass_r: Vec<Allpass>,
    pre_delay: Vec<f32>,
    pre_delay_index: usize,
}

impl Reverb {
    /// Allocate a bypassed (`Off`) reverb for `sample_rate`.
    pub fn new(sample_rate: u32) -> Self {
        Self::with_preset(sample_rate, DspPreset::Off)
    }

    /// Allocate a reverb configured for `preset` at `sample_rate`.
    pub fn with_preset(sample_rate: u32, preset: DspPreset) -> Self {
        let rate = sample_rate.max(1);
        let mut reverb = Self {
            sample_rate: rate,
            preset: DspPreset::Off,
            wet_scale: 1.0,
            current: DspPreset::Off.params(),
            fade_from: DspPreset::Off.params(),
            fade_to: DspPreset::Off.params(),
            fade_total_frames: 0,
            fade_frames_left: 0,
            fade_to_off: true,
            combs_l: Vec::new(),
            combs_r: Vec::new(),
            allpass_l: Vec::new(),
            allpass_r: Vec::new(),
            pre_delay: Vec::new(),
            pre_delay_index: 0,
        };
        reverb.rebuild_filters();
        reverb.set_preset_volume(preset, 1.0, 0.0);
        reverb
    }

    fn rebuild_filters(&mut self) {
        let rate = self.sample_rate;
        self.combs_l = COMB_TUNINGS
            .iter()
            .map(|&len| Comb::new(tuning_samples(len, rate)))
            .collect();
        self.combs_r = COMB_TUNINGS
            .iter()
            .map(|&len| Comb::new(tuning_samples(len + STEREO_SPREAD, rate)))
            .collect();
        self.allpass_l = ALLPASS_TUNINGS
            .iter()
            .map(|&len| Allpass::new(tuning_samples(len, rate)))
            .collect();
        self.allpass_r = ALLPASS_TUNINGS
            .iter()
            .map(|&len| Allpass::new(tuning_samples(len + STEREO_SPREAD, rate)))
            .collect();
        let pre_delay_len = (rate as f32 * MAX_PRE_DELAY_SECS).ceil() as usize + 2;
        self.pre_delay = vec![0.0; pre_delay_len.max(2)];
        self.pre_delay_index = 0;
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Change the output rate. Reallocates the fixed delay banks and clears
    /// the tail; call outside the audio render callback.
    pub fn set_sample_rate(&mut self, sample_rate: u32) {
        let rate = sample_rate.max(1);
        if rate == self.sample_rate {
            return;
        }
        self.sample_rate = rate;
        self.rebuild_filters();
        self.set_preset_volume(self.preset, self.wet_scale, 0.0);
    }

    /// Target preset (updates immediately even while a smooth fade is running).
    pub fn preset(&self) -> DspPreset {
        self.preset
    }

    pub fn wet_scale(&self) -> f32 {
        self.wet_scale
    }

    /// Current effective parameters (mid-fade when smoothing).
    pub fn current_params(&self) -> ReverbParams {
        self.current
    }

    fn target_params(&self, preset: DspPreset, wet_scale: f32) -> ReverbParams {
        let scale = if wet_scale.is_finite() {
            wet_scale.clamp(0.0, MAX_DSP_VOLUME)
        } else {
            1.0
        };
        let mut params = preset.params();
        params.wet = (params.wet * scale).clamp(0.0, 8.0);
        sanitize_params(params)
    }

    /// Switch preset/wet multiplier immediately, clearing all delay state.
    pub fn set_preset(&mut self, preset: DspPreset) {
        self.set_preset_volume(preset, 1.0, 0.0);
    }

    /// Switch preset and Source `dsp_volume` wet multiplier. `fade_secs > 0`
    /// ramps parameters smoothly from the current state to avoid clicks; zero
    /// is immediate and clears the tail.
    pub fn set_preset_volume(&mut self, preset: DspPreset, wet_scale: f32, fade_secs: f32) {
        let scale = if wet_scale.is_finite() {
            wet_scale.clamp(0.0, MAX_DSP_VOLUME)
        } else {
            1.0
        };
        let target = self.target_params(preset, scale);
        self.preset = preset;
        self.wet_scale = scale;
        let frames = if fade_secs.is_finite() && fade_secs > 0.0 {
            let max_frames = self.sample_rate.saturating_mul(10);
            ((fade_secs * self.sample_rate as f32).ceil() as u32).min(max_frames)
        } else {
            0
        };
        if frames == 0 {
            self.current = target;
            self.fade_from = target;
            self.fade_to = target;
            self.fade_total_frames = 0;
            self.fade_frames_left = 0;
            self.fade_to_off = preset == DspPreset::Off;
            self.reset_state();
        } else {
            self.fade_from = self.current;
            self.fade_to = target;
            self.fade_total_frames = frames;
            self.fade_frames_left = frames;
            self.fade_to_off = preset == DspPreset::Off;
        }
    }

    fn reset_state(&mut self) {
        for comb in &mut self.combs_l {
            comb.reset();
        }
        for comb in &mut self.combs_r {
            comb.reset();
        }
        for allpass in &mut self.allpass_l {
            allpass.reset();
        }
        for allpass in &mut self.allpass_r {
            allpass.reset();
        }
        self.pre_delay.fill(0.0);
        self.pre_delay_index = 0;
    }

    /// Clear the reverb tail without changing the configured preset.
    pub fn reset(&mut self) {
        self.reset_state();
    }

    /// True when the next render must run the DSP network. `Off` with no
    /// pending fade is a pure bypass.
    pub fn is_active(&self) -> bool {
        self.preset != DspPreset::Off || self.fade_frames_left > 0
    }

    fn advance_params(&mut self) -> ReverbParams {
        if self.fade_frames_left > 0 {
            self.fade_frames_left -= 1;
            let total = self.fade_total_frames.max(1) as f32;
            if self.fade_frames_left == 0 {
                self.current = self.fade_to;
                if self.fade_to_off {
                    self.reset_state();
                }
            } else {
                let progress = 1.0 - self.fade_frames_left as f32 / total;
                self.current = lerp_params(self.fade_from, self.fade_to, progress);
            }
        }
        self.current
    }

    fn pre_delay_read(&mut self, input: f32, delay_secs: f32) -> f32 {
        let len = self.pre_delay.len();
        let write_idx = self.pre_delay_index;
        self.pre_delay[write_idx] = input;
        let delay = (delay_secs.max(0.0) * self.sample_rate as f32)
            .clamp(0.0, (len.saturating_sub(2)) as f32);
        let read_pos = write_idx as f32 - delay;
        let wrapped = read_pos.rem_euclid(len as f32);
        let base = wrapped.floor();
        let frac = wrapped - base;
        let i0 = (base as usize) % len;
        let i1 = (i0 + 1) % len;
        let delayed = self.pre_delay[i0] + (self.pre_delay[i1] - self.pre_delay[i0]) * frac;
        self.pre_delay_index = (write_idx + 1) % len;
        delayed
    }

    /// Process one stereo sample pair, returning `(left, right)`. Allocation
    /// free and deterministic.
    #[inline]
    pub fn process_sample(&mut self, left: f32, right: f32) -> (f32, f32) {
        if !self.is_active() {
            return (left, right);
        }
        let l = if left.is_finite() {
            left.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let r = if right.is_finite() {
            right.clamp(-4.0, 4.0)
        } else {
            0.0
        };
        let params = self.advance_params();
        if !self.is_active() {
            return (clamp_output(l), clamp_output(r));
        }
        let mono = (l + r) * 0.5;
        let delayed = self.pre_delay_read(mono, params.pre_delay_secs);
        let feedback = params.feedback.clamp(0.0, 0.97);
        let damp1 = params.damping.clamp(0.0, 0.95);
        let damp2 = 1.0 - damp1;
        let mut wet_l = 0.0;
        for comb in &mut self.combs_l {
            wet_l += comb.process(delayed, feedback, damp1, damp2);
        }
        wet_l *= 0.125;
        for allpass in &mut self.allpass_l {
            wet_l = allpass.process(wet_l);
        }
        let mut wet_r = 0.0;
        for comb in &mut self.combs_r {
            wet_r += comb.process(delayed, feedback, damp1, damp2);
        }
        wet_r *= 0.125;
        for allpass in &mut self.allpass_r {
            wet_r = allpass.process(wet_r);
        }
        let out_l = l * params.dry + wet_l * params.wet;
        let out_r = r * params.dry + wet_r * params.wet;
        (clamp_output(out_l), clamp_output(out_r))
    }

    /// In-place interleaved processing for `channels` (mono averages the
    /// stereo wet result; stereo writes L/R; extra channels stay zero-filled
    /// by the caller). Allocation free.
    pub fn process_interleaved(&mut self, buffer: &mut [f32], channels: usize, frames: usize) {
        if channels == 0 || frames == 0 {
            return;
        }
        if !self.is_active() {
            return;
        }
        let max_frames = buffer.len() / channels;
        let frames = frames.min(max_frames);
        for frame in 0..frames {
            let base = frame * channels;
            if channels == 1 {
                let sample = buffer[base];
                let (l, r) = self.process_sample(sample, sample);
                buffer[base] = clamp_output((l + r) * 0.5);
            } else {
                let l = buffer[base];
                let r = buffer[base + 1];
                let (out_l, out_r) = self.process_sample(l, r);
                buffer[base] = out_l;
                buffer[base + 1] = out_r;
            }
        }
    }

    /// Process a stereo interleaved buffer in place. Allocation free.
    pub fn process_stereo(&mut self, buffer: &mut [f32], frames: usize) {
        self.process_interleaved(buffer, 2, frames);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_impulse(preset: DspPreset, frames: usize) -> Vec<(f32, f32)> {
        let mut reverb = Reverb::with_preset(48_000, preset);
        let mut out = Vec::with_capacity(frames);
        out.push(reverb.process_sample(0.5, 0.5));
        for _ in 1..frames {
            out.push(reverb.process_sample(0.0, 0.0));
        }
        out
    }

    fn rms_mono(samples: &[(f32, f32)], start: usize, end: usize) -> f32 {
        let end = end.min(samples.len());
        if start >= end {
            return 0.0;
        }
        let sum: f32 = samples[start..end]
            .iter()
            .map(|(l, r)| {
                let m = (*l + *r) * 0.5;
                m * m
            })
            .sum();
        (sum / (end - start) as f32).sqrt()
    }

    #[test]
    fn source_preset_ids_map_to_documented_profiles() {
        assert_eq!(DspPreset::ALL.len(), 29);
        for (index, preset) in DspPreset::ALL.iter().enumerate() {
            assert_eq!(DspPreset::from_source_id(index as i32), Some(*preset));
            assert_eq!(preset.source_id(), index as i32);
            assert!(!preset.label().is_empty());
            let params = preset.params();
            assert!((0.0..0.97).contains(&params.feedback));
            assert!((0.0..=0.95).contains(&params.damping));
            assert!(params.wet >= 0.0);
            assert!((0.0..=MAX_PRE_DELAY_SECS).contains(&params.pre_delay_secs));
        }
        assert_eq!(DspPreset::from_source_id(-1), None);
        assert_eq!(DspPreset::from_source_id(29), None);
        assert_eq!(DspPreset::Off.params().wet, 0.0);
        assert_eq!(DspPreset::Off.source_id(), 0);
        assert_eq!(DspPreset::CavernLarge.source_id(), 25);
        assert!(
            DspPreset::CavernLarge.params().feedback > DspPreset::BrightSmall.params().feedback
        );
        assert!(DspPreset::CavernLarge.params().wet > DspPreset::BrightSmall.params().wet);
        assert!(DspPreset::Water3.params().damping > DspPreset::MetalLarge.params().damping);
    }

    #[test]
    fn impulse_response_has_predelay_tail_decay_and_no_clipping() {
        let frames = 96_000; // 2 seconds at 48 kHz
        let first = render_impulse(DspPreset::CavernLarge, frames);
        let second = render_impulse(DspPreset::CavernLarge, frames);
        assert_eq!(first, second, "reverb render is deterministic");

        // Dry impulse at frame 0, wet tail silent until the 60 ms pre-delay.
        assert!((first[0].0 - 0.5).abs() < 1e-6);
        assert!((first[0].1 - 0.5).abs() < 1e-6);
        let pre_delay_frames = (0.060 * 48_000.0) as usize;
        let early_silence: f32 = first[1..pre_delay_frames - 8]
            .iter()
            .map(|(l, r)| l.abs().max(r.abs()))
            .fold(0.0, f32::max);
        assert!(
            early_silence < 1e-7,
            "wet tail must respect pre-delay, max {early_silence}"
        );
        let tail_peak = first[pre_delay_frames..]
            .iter()
            .map(|(l, r)| l.abs().max(r.abs()))
            .fold(0.0, f32::max);
        assert!(
            tail_peak > 1e-3,
            "wet tail should be audible, peak {tail_peak}"
        );
        assert!(
            first
                .iter()
                .all(|(l, r)| l.is_finite() && r.is_finite() && l.abs() <= 1.0 && r.abs() <= 1.0),
            "reverb impulse must stay finite and unclipped"
        );
        // RMS decays over time: early tail louder than mid tail, mid louder than late.
        let early = rms_mono(&first, pre_delay_frames, pre_delay_frames + 8_000);
        let mid = rms_mono(&first, 32_000, 40_000);
        let late = rms_mono(&first, 80_000, 88_000);
        assert!(early > 1e-4, "early tail rms {early}");
        assert!(mid < early, "tail should decay: early={early} mid={mid}");
        assert!(
            late < mid,
            "tail should keep decaying: mid={mid} late={late}"
        );
    }

    #[test]
    fn larger_presets_ring_longer_than_small_bright_rooms() {
        let frames = 48_000;
        let small = render_impulse(DspPreset::BrightSmall, frames);
        let large = render_impulse(DspPreset::CavernLarge, frames);
        let small_late = rms_mono(&small, 24_000, 40_000);
        let large_late = rms_mono(&large, 24_000, 40_000);
        assert!(
            large_late > small_late * 2.0,
            "cavern should decay slower: small={small_late} large={large_late}"
        );
    }

    #[test]
    fn wet_volume_scales_reverb_and_smooth_switch_ramps_parameters() {
        let mut reverb = Reverb::with_preset(48_000, DspPreset::Generic);
        let base_wet = reverb.current_params().wet;
        reverb.set_preset_volume(DspPreset::Generic, 0.5, 0.0);
        assert!((reverb.current_params().wet - base_wet * 0.5).abs() < 1e-6);
        assert!((reverb.wet_scale() - 0.5).abs() < 1e-6);

        // Smooth preset switch interpolates wet from the old value to the new
        // and does not allocate or jump in one sample.
        reverb.set_preset_volume(DspPreset::CavernLarge, 1.0, 0.1);
        assert_eq!(reverb.preset(), DspPreset::CavernLarge);
        let start_wet = reverb.current_params().wet;
        let _ = reverb.process_sample(0.1, 0.1);
        let mid_wet = reverb.current_params().wet;
        assert!(
            mid_wet > start_wet && mid_wet < DspPreset::CavernLarge.params().wet,
            "wet should ramp from {start_wet} via {mid_wet}"
        );
        let frames = (0.1 * 48_000.0) as usize + 4;
        for _ in 0..frames {
            let _ = reverb.process_sample(0.0, 0.0);
        }
        assert!((reverb.current_params().wet - DspPreset::CavernLarge.params().wet).abs() < 1e-6);

        // Fading to Off finishes bypassed and clears the tail.
        reverb.set_preset_volume(DspPreset::Off, 1.0, 0.05);
        assert!(reverb.is_active());
        for _ in 0..((0.05 * 48_000.0) as usize + 8) {
            let _ = reverb.process_sample(0.0, 0.0);
        }
        assert!(!reverb.is_active());
        assert_eq!(reverb.process_sample(0.25, -0.125), (0.25, -0.125));
    }

    #[test]
    fn stereo_interleaved_render_preserves_mono_average_and_is_finite() {
        let mut reverb = Reverb::with_preset(48_000, DspPreset::TunnelMedium);
        let mut stereo = vec![0.0; 512 * 2];
        let mut mono = vec![0.0; 512];
        for frame in 0..512 {
            let value = (frame as f32 * 0.01).sin() * 0.8;
            stereo[frame * 2] = value;
            stereo[frame * 2 + 1] = value;
            mono[frame] = value;
        }
        reverb.process_stereo(&mut stereo, 512);
        let mut reverb_mono = Reverb::with_preset(48_000, DspPreset::TunnelMedium);
        reverb_mono.process_interleaved(&mut mono, 1, 512);
        for frame in 0..512 {
            let avg = (stereo[frame * 2] + stereo[frame * 2 + 1]) * 0.5;
            assert!(
                (avg - mono[frame]).abs() < 1e-5,
                "mono average mismatch at frame {frame}: {avg} vs {}",
                mono[frame]
            );
        }
        assert!(stereo.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(mono.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }
}
