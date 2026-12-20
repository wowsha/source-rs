//! Deterministic software mixer: interleaved stereo `f32` output at a fixed
//! sample rate, voice pool with deterministic stealing, per-voice gain/pitch,
//! looping, and 3D distance attenuation + constant-power stereo panning.
//!
//! The mixer never touches an audio device: the backend callback calls
//! [`Mixer::mix`] and tests call it directly, so every expected sample can be
//! asserted exactly.

use std::sync::Arc;

use glam::Vec3;

use crate::dsp::{DspPreset, Reverb};

/// Default maximum concurrent voices.
pub const MAX_VOICES: usize = 48;
/// Reference distance (Hammer units): sounds at or closer than this play at
/// full spatial gain.
pub const DEFAULT_REF_DISTANCE: f32 = 80.0;
/// Default audible distance for a `SNDLVL_75dB` sound (Hammer units).
pub const DEFAULT_MAX_DISTANCE: f32 = 1200.0;

/// Source sound channels (only labels/priorities matter to the mixer).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SoundChannel {
    Auto,
    Weapon,
    Voice,
    Item,
    Body,
    Static,
    Stream,
}

impl SoundChannel {
    /// Parse a `channel` value from a soundscript (`CHAN_WEAPON`, `1`, ...).
    pub fn from_script_value(value: &str) -> Option<Self> {
        let lower = value.trim().to_ascii_lowercase();
        match lower.as_str() {
            "chan_auto" | "0" => Some(Self::Auto),
            "chan_weapon" | "1" => Some(Self::Weapon),
            "chan_voice" | "2" => Some(Self::Voice),
            "chan_item" | "3" => Some(Self::Item),
            "chan_body" | "4" => Some(Self::Body),
            "chan_static" | "6" => Some(Self::Static),
            "chan_stream" | "5" => Some(Self::Stream),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Weapon => "weapon",
            Self::Voice => "voice",
            Self::Item => "item",
            Self::Body => "body",
            Self::Static => "static",
            Self::Stream => "stream",
        }
    }

    /// Stealing priority: higher-priority voices are evicted last. Dialogue
    /// and weapon sounds win over ambience/body noise when the pool is full.
    pub fn priority(self) -> u8 {
        match self {
            Self::Auto => 1,
            Self::Body => 3,
            Self::Static | Self::Stream => 4,
            Self::Item => 6,
            Self::Weapon => 8,
            Self::Voice => 10,
        }
    }
}

/// Distance falloff curve.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FalloffMode {
    Linear,
    Squared,
}

/// Decoded stereo sound, resampled to its playback sample rate.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundData {
    /// Output/mixer sample rate this data is prepared for.
    pub sample_rate: u32,
    /// Interleaved stereo frames (L, R, L, R, ...).
    pub samples: Vec<f32>,
    /// Original decoded asset sample rate (diagnostics/tests).
    pub source_rate: u32,
    /// Original decoded channel count (diagnostics/tests).
    pub source_channels: u16,
}

impl SoundData {
    pub fn from_stereo(samples: Vec<f32>, sample_rate: u32) -> Self {
        let even = samples.len() & !1;
        let mut samples = samples;
        samples.truncate(even);
        Self {
            sample_rate: sample_rate.max(1),
            samples,
            source_rate: sample_rate.max(1),
            source_channels: 2,
        }
    }

    pub fn from_mono(samples: &[f32], sample_rate: u32) -> Self {
        let mut stereo = Vec::with_capacity(samples.len() * 2);
        for s in samples {
            stereo.push(*s);
            stereo.push(*s);
        }
        Self::from_stereo(stereo, sample_rate)
    }

    /// Deterministic mono sine baked to stereo (tests, UI blips).
    pub fn sine(freq_hz: f32, frames: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1);
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f32 / rate as f32;
                (std::f32::consts::TAU * freq_hz * t).sin() * 0.5
            })
            .collect();
        Self::from_mono(&samples, rate)
    }

    pub fn frames(&self) -> usize {
        self.samples.len() / 2
    }

    pub fn duration_secs(&self) -> f32 {
        self.frames() as f32 / self.sample_rate.max(1) as f32
    }

    /// Approximate memory footprint in bytes (heap samples + struct).
    pub fn memory_bytes(&self) -> usize {
        self.samples.len() * std::mem::size_of::<f32>() + std::mem::size_of::<Self>()
    }
}

/// Listener pose for positional mixing. World is Z-up right-handed like the
/// renderer/player controller (`right = forward x up`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Listener {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub right: Vec3,
}

impl Default for Listener {
    fn default() -> Self {
        Self::from_eye(Vec3::ZERO, Vec3::X)
    }
}

impl Listener {
    fn normalized_or(v: Vec3, fallback: Vec3) -> Vec3 {
        let len = v.length();
        if len.is_finite() && len > 1e-6 {
            v / len
        } else {
            fallback
        }
    }

    /// Build a listener from camera eye and forward direction (`up` = +Z,
    /// `right = forward x up`, matching `engine-player`'s strafe basis).
    pub fn from_eye(eye: Vec3, forward: Vec3) -> Self {
        let forward = Self::normalized_or(forward, Vec3::X);
        let up = Vec3::Z;
        let right = Self::normalized_or(forward.cross(up), Vec3::X);
        Self {
            position: eye,
            forward,
            up,
            right,
        }
    }

    /// Listener looking from `eye` toward `target`.
    pub fn looking_at(eye: Vec3, target: Vec3) -> Self {
        Self::from_eye(eye, target - eye)
    }
}

/// Distance attenuation: 1 at/below `ref_distance`, 0 at/above
/// `max_distance`; `Linear` or `Squared` interpolation in between. A
/// non-positive or non-finite `max_distance` means "no attenuation".
pub fn distance_gain(
    distance: f32,
    ref_distance: f32,
    max_distance: f32,
    falloff: FalloffMode,
) -> f32 {
    if !distance.is_finite() || distance.is_nan() {
        return 0.0;
    }
    if !max_distance.is_finite() && max_distance > 0.0 {
        return 1.0;
    }
    if max_distance <= 0.0 {
        return 1.0;
    }
    let ref_d = ref_distance.max(0.0);
    if max_distance <= ref_d {
        return if distance <= ref_d { 1.0 } else { 0.0 };
    }
    if distance <= ref_d {
        return 1.0;
    }
    if distance >= max_distance {
        return 0.0;
    }
    let t = 1.0 - (distance - ref_d) / (max_distance - ref_d);
    let t = t.clamp(0.0, 1.0);
    match falloff {
        FalloffMode::Linear => t,
        FalloffMode::Squared => t * t,
    }
}

/// Constant-power pan law: `pan = -1` left, `0` centre, `+1` right.
/// Returns `(left_gain, right_gain)`; at centre both are `sqrt(1/2)`.
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() {
        pan.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let angle = (p + 1.0) * std::f32::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// Combined attenuation and pan gains for a positional source.
pub fn spatial_gains(
    listener: &Listener,
    position: Vec3,
    ref_distance: f32,
    max_distance: f32,
    falloff: FalloffMode,
) -> (f32, f32) {
    if !position.is_finite() || !listener.position.is_finite() {
        return (0.0, 0.0);
    }
    let offset = position - listener.position;
    let distance = offset.length();
    let att = distance_gain(distance, ref_distance, max_distance, falloff);
    if att <= 0.0 {
        return (0.0, 0.0);
    }
    let pan = if distance > 1e-4 {
        let right_len = listener.right.length();
        let dot = if right_len > 1e-6 {
            offset.dot(listener.right / right_len)
        } else {
            0.0
        };
        (dot / distance).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let (l, r) = pan_gains(pan);
    (l * att, r * att)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoiceId(pub u64);

/// Parameters for one playback request.
#[derive(Clone)]
pub struct PlayRequest {
    pub data: Arc<SoundData>,
    pub channel: SoundChannel,
    /// Linear volume before spatial attenuation and master gain.
    pub gain: f32,
    /// Pitch ratio (1.0 = original speed; Source PITCH_NORM = 100 -> 1.0).
    pub pitch: f32,
    pub looping: bool,
    /// `None` = 2D (non-positional, centred). `Some(pos)` = 3D at world pos.
    pub position: Option<Vec3>,
    pub ref_distance: f32,
    /// Non-positive = no attenuation (e.g. `SNDLVL_NONE`).
    pub max_distance: f32,
    pub falloff: FalloffMode,
    pub priority: u8,
    /// Optional occlusion/obstruction factor in `0..=1` (`0` = clear line of
    /// sight, `1` = fully occluded). Applies a per-voice low-pass filter and
    /// volume attenuation; `0` is an exact bypass.
    pub occlusion: f32,
}

impl PlayRequest {
    pub fn new(data: Arc<SoundData>, channel: SoundChannel) -> Self {
        Self {
            data,
            channel,
            gain: 1.0,
            pitch: 1.0,
            looping: false,
            position: None,
            ref_distance: DEFAULT_REF_DISTANCE,
            max_distance: DEFAULT_MAX_DISTANCE,
            falloff: FalloffMode::Linear,
            priority: channel.priority(),
            occlusion: 0.0,
        }
    }

    pub fn gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    pub fn pitch(mut self, pitch: f32) -> Self {
        self.pitch = pitch;
        self
    }

    pub fn looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    pub fn position(mut self, position: Option<Vec3>) -> Self {
        self.position = position;
        self
    }

    pub fn distances(mut self, ref_distance: f32, max_distance: f32) -> Self {
        self.ref_distance = ref_distance;
        self.max_distance = max_distance;
        self
    }

    pub fn falloff(mut self, falloff: FalloffMode) -> Self {
        self.falloff = falloff;
        self
    }

    pub fn priority(mut self, priority: u8) -> Self {
        self.priority = priority;
        self
    }

    pub fn occlusion(mut self, occlusion: f32) -> Self {
        self.occlusion = normalized_occlusion(occlusion);
        self
    }
}

fn normalized_occlusion(amount: f32) -> f32 {
    if amount.is_finite() {
        amount.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Volume attenuation applied to occluded voices (full occlusion = 0.35x).
fn occlusion_gain(amount: f32) -> f32 {
    1.0 - 0.65 * normalized_occlusion(amount)
}

/// One-pole low-pass coefficient for an occlusion factor. `0` is bypass
/// (`1.0`), full occlusion crosses over near ~550 Hz at 44.1/48 kHz.
fn occlusion_alpha(amount: f32, sample_rate: u32) -> f32 {
    let amount = normalized_occlusion(amount);
    if amount <= 0.0 {
        return 1.0;
    }
    let rate = sample_rate.max(1) as f32;
    let cutoff = 22_000.0 * 0.025_f32.powf(amount);
    let x = (-std::f32::consts::TAU * cutoff / rate).exp();
    (1.0 - x).clamp(0.0, 1.0)
}

struct Voice {
    id: VoiceId,
    data: Arc<SoundData>,
    channel: SoundChannel,
    /// Playback cursor in source frames (fractional for pitch/interpolation).
    cursor: f64,
    gain: f32,
    pitch: f32,
    looping: bool,
    position: Option<Vec3>,
    ref_distance: f32,
    max_distance: f32,
    falloff: FalloffMode,
    priority: u8,
    occlusion: f32,
    occlusion_lp_l: f32,
    occlusion_lp_r: f32,
    finished: bool,
    fade_frames_left: u32,
    fade_step: f32,
    fade_target: f32,
    stop_after_fade: bool,
}

fn normalized_gain(gain: f32) -> f32 {
    if gain.is_finite() { gain.max(0.0) } else { 0.0 }
}

impl Voice {
    /// Spatial/pan factors without the voice gain, so per-sample gain fades
    /// only multiply a scalar inside the render loop.
    fn pan_factors(&self, listener: &Listener) -> (f32, f32) {
        match self.position {
            None => (1.0, 1.0),
            Some(pos) => spatial_gains(
                listener,
                pos,
                self.ref_distance,
                self.max_distance,
                self.falloff,
            ),
        }
    }

    fn step(&self, mixer_rate: u32) -> f64 {
        let pitch = if self.pitch.is_finite() && self.pitch > 0.0 {
            f64::from(self.pitch)
        } else {
            1.0
        };
        let rate_ratio = f64::from(self.data.sample_rate.max(1)) / f64::from(mixer_rate.max(1));
        pitch * rate_ratio
    }
}

/// Deterministic stereo mixer. Not internally synchronized; the device
/// backend wraps it in a `Mutex`.
pub struct Mixer {
    sample_rate: u32,
    max_voices: usize,
    listener: Listener,
    master_gain: f32,
    muted: bool,
    voices: Vec<Voice>,
    dsp: Reverb,
    next_id: u64,
    played_total: u64,
    dropped_total: u64,
    finished_total: u64,
    peak_voices: usize,
}

impl Mixer {
    pub fn new(sample_rate: u32) -> Self {
        Self::with_limits(sample_rate, MAX_VOICES)
    }

    pub fn with_limits(sample_rate: u32, max_voices: usize) -> Self {
        let sample_rate = sample_rate.max(1);
        Self {
            sample_rate,
            max_voices: max_voices.max(1),
            listener: Listener::default(),
            master_gain: 1.0,
            muted: false,
            voices: Vec::new(),
            dsp: Reverb::new(sample_rate),
            next_id: 1,
            played_total: 0,
            dropped_total: 0,
            finished_total: 0,
            peak_voices: 0,
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Change the output sample rate. Existing voices keep playing at the
    /// new rate; callers normally restart/clear voices when changing rate.
    /// The fixed DSP delay banks are rebuilt for the new rate (do not call
    /// from the audio render callback).
    pub fn set_sample_rate(&mut self, rate: u32) {
        self.sample_rate = rate.max(1);
        self.dsp.set_sample_rate(self.sample_rate);
    }

    pub fn max_voices(&self) -> usize {
        self.max_voices
    }

    pub fn set_max_voices(&mut self, max_voices: usize) {
        self.max_voices = max_voices.max(1);
        self.enforce_limit();
    }

    pub fn listener(&self) -> Listener {
        self.listener
    }

    pub fn set_listener(&mut self, listener: Listener) {
        self.listener = listener;
    }

    pub fn master_gain(&self) -> f32 {
        self.master_gain
    }

    /// Master output gain in `0..=1` (console `volume`).
    pub fn set_master_gain(&mut self, gain: f32) {
        self.master_gain = if gain.is_finite() {
            gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
    }

    pub fn muted(&self) -> bool {
        self.muted
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
    }

    /// Current master reverb/DSP preset.
    pub fn dsp_preset(&self) -> DspPreset {
        self.dsp.preset()
    }

    /// Current soundscape `dsp_volume` wet multiplier.
    pub fn dsp_wet_scale(&self) -> f32 {
        self.dsp.wet_scale()
    }

    /// Switch the master DSP preset immediately (clears the reverb tail).
    pub fn set_dsp_preset(&mut self, preset: DspPreset) {
        self.dsp.set_preset(preset);
    }

    /// Switch the master DSP preset with a smooth parameter ramp.
    pub fn set_dsp_preset_smooth(&mut self, preset: DspPreset, fade_secs: f32) {
        self.dsp.set_preset_volume(preset, 1.0, fade_secs);
    }

    /// Switch the master DSP preset and scale wet gain by `dsp_volume`,
    /// ramping parameters over `fade_secs` (zero = immediate).
    pub fn set_dsp_preset_with_volume(
        &mut self,
        preset: DspPreset,
        dsp_volume: f32,
        fade_secs: f32,
    ) {
        self.dsp.set_preset_volume(preset, dsp_volume, fade_secs);
    }

    /// Return the master DSP to bypass and clear its tail.
    pub fn reset_dsp(&mut self) {
        self.dsp.set_preset(DspPreset::Off);
    }

    pub fn voice_count(&self) -> usize {
        self.voices.len()
    }

    pub fn peak_voices(&self) -> usize {
        self.peak_voices
    }

    pub fn played_total(&self) -> u64 {
        self.played_total
    }

    pub fn dropped_total(&self) -> u64 {
        self.dropped_total
    }

    pub fn finished_total(&self) -> u64 {
        self.finished_total
    }

    pub fn active_voices(&self) -> impl Iterator<Item = VoiceId> + '_ {
        self.voices.iter().map(|v| v.id)
    }

    pub fn voice_position(&self, id: VoiceId) -> Option<Option<Vec3>> {
        self.voices.iter().find(|v| v.id == id).map(|v| v.position)
    }

    /// True while `id` is still scheduled/rendered.
    pub fn voice_active(&self, id: VoiceId) -> bool {
        self.voices.iter().any(|v| v.id == id && !v.finished)
    }

    /// Current gain for a scheduled voice (`None` if it finished/was stopped).
    pub fn voice_gain(&self, id: VoiceId) -> Option<f32> {
        self.voices.iter().find(|v| v.id == id).map(|v| v.gain)
    }

    /// Current occlusion factor for a scheduled voice (`None` if finished).
    pub fn voice_occlusion(&self, id: VoiceId) -> Option<f32> {
        self.voices.iter().find(|v| v.id == id).map(|v| v.occlusion)
    }

    /// Update a live voice's occlusion/obstruction factor in `0..=1`,
    /// resetting its low-pass state to avoid a click when the factor changes.
    pub fn set_voice_occlusion(&mut self, id: VoiceId, amount: f32) -> bool {
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else {
            return false;
        };
        voice.occlusion = normalized_occlusion(amount);
        voice.occlusion_lp_l = 0.0;
        voice.occlusion_lp_r = 0.0;
        true
    }

    /// Change a voice gain immediately, cancelling any active fade.
    pub fn set_voice_gain(&mut self, id: VoiceId, gain: f32) -> bool {
        let target = normalized_gain(gain);
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else {
            return false;
        };
        voice.gain = target;
        voice.fade_frames_left = 0;
        voice.fade_step = 0.0;
        voice.fade_target = target;
        voice.stop_after_fade = false;
        true
    }

    /// Linearly ramp a voice gain over `duration_secs`.
    pub fn fade_voice(&mut self, id: VoiceId, target_gain: f32, duration_secs: f32) -> bool {
        self.fade_voice_impl(id, target_gain, duration_secs, false)
    }

    /// Linearly ramp a voice gain and remove the voice at the end of the fade.
    pub fn fade_voice_and_stop(
        &mut self,
        id: VoiceId,
        target_gain: f32,
        duration_secs: f32,
    ) -> bool {
        self.fade_voice_impl(id, target_gain, duration_secs, true)
    }

    fn fade_voice_impl(
        &mut self,
        id: VoiceId,
        target_gain: f32,
        duration_secs: f32,
        stop_after_fade: bool,
    ) -> bool {
        let target = normalized_gain(target_gain);
        let Some(index) = self.voices.iter().position(|v| v.id == id) else {
            return false;
        };
        let frames = if duration_secs.is_finite() && duration_secs > 0.0 {
            let max_frames = self.sample_rate.saturating_mul(60);
            ((duration_secs * self.sample_rate as f32).ceil() as u32).min(max_frames)
        } else {
            0
        };
        if frames == 0 {
            if stop_after_fade {
                self.voices.remove(index);
                self.finished_total += 1;
            } else {
                let voice = &mut self.voices[index];
                voice.gain = target;
                voice.fade_frames_left = 0;
                voice.fade_step = 0.0;
                voice.fade_target = target;
                voice.stop_after_fade = false;
            }
            return true;
        }
        let voice = &mut self.voices[index];
        voice.fade_frames_left = frames;
        voice.fade_step = (target - voice.gain) / frames as f32;
        voice.fade_target = target;
        voice.stop_after_fade = stop_after_fade;
        true
    }

    /// Change a voice pitch ratio immediately (1.0 = original speed).
    pub fn set_voice_pitch(&mut self, id: VoiceId, pitch: f32) -> bool {
        let pitch = if pitch.is_finite() && pitch > 0.0 {
            pitch
        } else {
            1.0
        };
        let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) else {
            return false;
        };
        voice.pitch = pitch;
        true
    }

    fn pick_victim(&self) -> usize {
        // Lowest priority first; ties evict the oldest voice (smallest id).
        let mut victim = 0usize;
        for (i, voice) in self.voices.iter().enumerate() {
            let best = &self.voices[victim];
            if voice.priority < best.priority
                || (voice.priority == best.priority && voice.id.0 < best.id.0)
            {
                victim = i;
            }
        }
        victim
    }

    fn enforce_limit(&mut self) {
        while self.voices.len() > self.max_voices {
            let victim = self.pick_victim();
            self.voices.remove(victim);
        }
    }

    /// Schedule a voice. Returns `None` for silent/NaN/empty requests or when
    /// the pool is full of higher-priority voices (the request is dropped).
    pub fn play(&mut self, request: PlayRequest) -> Option<VoiceId> {
        if request.data.frames() == 0 {
            return None;
        }
        if !request.gain.is_finite() || request.gain <= 0.0 {
            return None;
        }
        if self.voices.len() >= self.max_voices {
            let victim = self.pick_victim();
            let victim_priority = self.voices[victim].priority;
            if request.priority < victim_priority {
                self.dropped_total += 1;
                return None;
            }
            self.voices.remove(victim);
        }
        let id = VoiceId(self.next_id);
        self.next_id += 1;
        let priority = if request.priority == 0 {
            request.channel.priority()
        } else {
            request.priority
        };
        self.voices.push(Voice {
            id,
            data: request.data,
            channel: request.channel,
            cursor: 0.0,
            gain: request.gain,
            pitch: request.pitch,
            looping: request.looping,
            position: request.position,
            ref_distance: request.ref_distance,
            max_distance: request.max_distance,
            falloff: request.falloff,
            priority,
            occlusion: normalized_occlusion(request.occlusion),
            occlusion_lp_l: 0.0,
            occlusion_lp_r: 0.0,
            finished: false,
            fade_frames_left: 0,
            fade_step: 0.0,
            fade_target: request.gain,
            stop_after_fade: false,
        });
        self.played_total += 1;
        self.peak_voices = self.peak_voices.max(self.voices.len());
        Some(id)
    }

    pub fn stop(&mut self, id: VoiceId) -> bool {
        if let Some(index) = self.voices.iter().position(|v| v.id == id) {
            self.voices.remove(index);
            self.finished_total += 1;
            true
        } else {
            false
        }
    }

    pub fn stop_channel(&mut self, channel: SoundChannel) -> usize {
        let before = self.voices.len();
        self.voices.retain(|v| v.channel != channel);
        let removed = before - self.voices.len();
        self.finished_total += removed as u64;
        removed
    }

    pub fn stop_all(&mut self) {
        let removed = self.voices.len() as u64;
        self.voices.clear();
        self.finished_total += removed;
    }

    /// Render `out.len() / channels` frames into `out` (interleaved). Extra
    /// channels beyond stereo are zero-filled; mono gets the L/R average.
    /// No allocations occur in this render path (including with master DSP
    /// reverb/fades active).
    pub fn mix(&mut self, out: &mut [f32], channels: usize) {
        out.fill(0.0);
        if channels == 0 {
            return;
        }
        let frames = out.len() / channels;
        if frames == 0 {
            return;
        }
        let mixed_scale = if self.muted { 0.0 } else { self.master_gain };
        let mixer_rate = self.sample_rate;
        let listener = self.listener;

        for voice in &mut self.voices {
            if voice.finished {
                continue;
            }
            let (pan_l, pan_r) = voice.pan_factors(&listener);
            let step = voice.step(mixer_rate);
            let total_frames = voice.data.frames();
            if total_frames == 0 {
                voice.finished = true;
                continue;
            }
            let total = total_frames as f64;
            let samples = &voice.data.samples;
            let mut cursor = voice.cursor;
            let mut gain = normalized_gain(voice.gain);
            let occlusion = normalized_occlusion(voice.occlusion);
            let occ_gain = occlusion_gain(occlusion);
            let occ_alpha = occlusion_alpha(occlusion, mixer_rate);
            let occ_active =
                occlusion > 0.0 || voice.occlusion_lp_l != 0.0 || voice.occlusion_lp_r != 0.0;
            let mut lp_l = voice.occlusion_lp_l;
            let mut lp_r = voice.occlusion_lp_r;
            for frame in 0..frames {
                if cursor >= total {
                    if voice.looping {
                        cursor %= total;
                    } else {
                        voice.finished = true;
                        break;
                    }
                }
                let idx = cursor.floor() as usize;
                let frac = (cursor - idx as f64) as f32;
                let i0 = idx.min(total_frames - 1);
                let i1 = if voice.looping {
                    (i0 + 1) % total_frames
                } else {
                    (i0 + 1).min(total_frames - 1)
                };
                let l0 = samples[i0 * 2];
                let r0 = samples[i0 * 2 + 1];
                let l1 = samples[i1 * 2];
                let r1 = samples[i1 * 2 + 1];
                let mut sample_l = l0 + (l1 - l0) * frac;
                let mut sample_r = r0 + (r1 - r0) * frac;
                if occ_active {
                    if occlusion > 0.0 {
                        lp_l += occ_alpha * (sample_l - lp_l);
                        lp_r += occ_alpha * (sample_r - lp_r);
                    } else {
                        lp_l = 0.0;
                        lp_r = 0.0;
                    }
                    sample_l = lp_l;
                    sample_r = lp_r;
                }
                let l = sample_l * pan_l * gain * mixed_scale * occ_gain;
                let r = sample_r * pan_r * gain * mixed_scale * occ_gain;
                let base = frame * channels;
                if channels == 1 {
                    out[base] += (l + r) * 0.5;
                } else {
                    out[base] += l;
                    out[base + 1] += r;
                }
                cursor += step;
                if cursor >= total {
                    if voice.looping {
                        cursor %= total;
                    } else {
                        voice.finished = true;
                        break;
                    }
                }
                if voice.fade_frames_left > 0 {
                    voice.gain += voice.fade_step;
                    voice.fade_frames_left -= 1;
                    if voice.fade_frames_left == 0 {
                        voice.gain = voice.fade_target;
                        if voice.stop_after_fade {
                            voice.finished = true;
                        }
                    }
                    gain = normalized_gain(voice.gain);
                    if voice.finished {
                        break;
                    }
                }
            }
            voice.cursor = cursor;
            voice.occlusion_lp_l = lp_l;
            voice.occlusion_lp_r = lp_r;
        }

        let finished = self.voices.iter().filter(|v| v.finished).count() as u64;
        if finished > 0 {
            self.voices.retain(|v| !v.finished);
            self.finished_total += finished;
        }

        if self.dsp.is_active() {
            self.dsp.process_interleaved(out, channels, frames);
        }
        if mixed_scale == 0.0 {
            // Muted / zero master gain must silence both dry voices and any
            // lingering reverb tail/state output.
            out.fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn const_stereo(l: f32, r: f32, frames: usize, rate: u32) -> Arc<SoundData> {
        let mut samples = Vec::with_capacity(frames * 2);
        for _ in 0..frames {
            samples.push(l);
            samples.push(r);
        }
        Arc::new(SoundData::from_stereo(samples, rate))
    }

    #[test]
    fn single_voice_renders_exact_samples_and_gain_scaling() {
        let mut mixer = Mixer::new(48_000);
        let data = const_stereo(0.25, -0.5, 4, 48_000);
        let id = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Auto).gain(0.5))
            .expect("voice");
        assert_eq!(mixer.voice_count(), 1);
        let mut out = vec![0.0f32; 4 * 2];
        mixer.mix(&mut out, 2);
        assert_eq!(
            out,
            vec![0.125, -0.25, 0.125, -0.25, 0.125, -0.25, 0.125, -0.25]
        );
        assert_eq!(mixer.voice_count(), 0, "non-looping voice finished");
        assert!(!mixer.stop(id), "finished voice already gone");
    }

    #[test]
    fn mixer_sums_multiple_voices_and_applies_master_gain_and_mute() {
        let mut mixer = Mixer::new(48_000);
        let a = const_stereo(0.2, 0.2, 2, 48_000);
        let b = const_stereo(0.1, 0.3, 2, 48_000);
        mixer.play(PlayRequest::new(a, SoundChannel::Auto).gain(1.0));
        mixer.play(PlayRequest::new(b, SoundChannel::Auto).gain(1.0));
        mixer.set_master_gain(0.5);
        let mut out = vec![0.0f32; 2 * 2];
        mixer.mix(&mut out, 2);
        assert!((out[0] - 0.15).abs() < 1e-6, "L sum*gain: {out:?}");
        assert!((out[1] - 0.25).abs() < 1e-6, "R sum*gain: {out:?}");

        // Mute zeroes output but still advances/plays voices.
        let c = const_stereo(1.0, 1.0, 1, 48_000);
        mixer.play(PlayRequest::new(c, SoundChannel::Auto));
        mixer.set_muted(true);
        let mut muted = vec![9.0f32; 2];
        mixer.mix(&mut muted, 2);
        assert_eq!(muted, vec![0.0, 0.0]);
        assert_eq!(mixer.voice_count(), 0, "muted sound still finished");
        mixer.set_muted(false);
        mixer.set_master_gain(0.0);
        mixer.play(PlayRequest::new(
            const_stereo(1.0, 1.0, 1, 48_000),
            SoundChannel::Auto,
        ));
        let mut zero = vec![0.0f32; 2];
        mixer.mix(&mut zero, 2);
        assert_eq!(zero, vec![0.0, 0.0]);
    }

    #[test]
    fn voice_limit_is_enforced_deterministically_with_priority_stealing() {
        let mut mixer = Mixer::with_limits(48_000, 2);
        let data = const_stereo(0.1, 0.1, 100, 48_000);
        let first = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Body))
            .unwrap();
        let second = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Static))
            .unwrap();
        assert_eq!(mixer.voice_count(), 2);
        // Same-priority new voice replaces the oldest low-priority voice.
        let third = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Static))
            .unwrap();
        assert_eq!(mixer.voice_count(), 2);
        let active: Vec<VoiceId> = mixer.active_voices().collect();
        assert!(!active.contains(&first), "oldest voice stolen");
        assert!(active.contains(&second));
        assert!(active.contains(&third));
        // A low-priority request cannot evict a higher-priority voice.
        let dropped = mixer.play(PlayRequest::new(data.clone(), SoundChannel::Auto));
        assert!(dropped.is_none());
        assert_eq!(mixer.dropped_total(), 1);
        // A high-priority voice evicts the lowest-priority one (Body frees).
        let voice = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Voice))
            .unwrap();
        let active: Vec<VoiceId> = mixer.active_voices().collect();
        assert!(active.contains(&voice));
        assert_eq!(mixer.peak_voices(), 2);
    }

    #[test]
    fn distance_attenuation_linear_and_squared() {
        assert_eq!(distance_gain(50.0, 80.0, 1200.0, FalloffMode::Linear), 1.0);
        assert_eq!(
            distance_gain(1200.0, 80.0, 1200.0, FalloffMode::Linear),
            0.0
        );
        assert_eq!(
            distance_gain(5000.0, 80.0, 1200.0, FalloffMode::Linear),
            0.0
        );
        // Midpoint: distance 640 between ref 80 and max 1200.
        let g = distance_gain(640.0, 80.0, 1200.0, FalloffMode::Linear);
        assert!((g - 0.5).abs() < 1e-6, "linear midpoint {g}");
        let sq = distance_gain(640.0, 80.0, 1200.0, FalloffMode::Squared);
        assert!((sq - 0.25).abs() < 1e-6, "squared midpoint {sq}");
        // max_distance <= 0 means no attenuation.
        assert_eq!(distance_gain(9999.0, 80.0, 0.0, FalloffMode::Linear), 1.0);
    }

    #[test]
    fn pan_law_is_constant_power_and_maps_listener_sides() {
        let (cl, cr) = pan_gains(0.0);
        assert!((cl - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((cr - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((cl * cl + cr * cr - 1.0).abs() < 1e-6);
        let (ll, lr) = pan_gains(-1.0);
        assert!((ll - 1.0).abs() < 1e-5 && lr.abs() < 1e-5);
        let (rl, rr) = pan_gains(1.0);
        assert!(rl.abs() < 1e-5 && (rr - 1.0).abs() < 1e-5);

        // Listener at origin facing +X: right is -Y (Source strafe basis).
        let listener = Listener::from_eye(Vec3::ZERO, Vec3::X);
        assert!((listener.right - Vec3::new(0.0, -1.0, 0.0)).length() < 1e-6);
        let (gl, gr) = spatial_gains(
            &listener,
            Vec3::new(0.0, -200.0, 0.0),
            80.0,
            1000.0,
            FalloffMode::Linear,
        );
        assert!(gr > gl, "source to listener right pans right: {gl} {gr}");
        let (gl2, gr2) = spatial_gains(
            &listener,
            Vec3::new(0.0, 200.0, 0.0),
            80.0,
            1000.0,
            FalloffMode::Linear,
        );
        assert!(gl2 > gr2, "source to listener left pans left: {gl2} {gr2}");
        // Directly ahead is centred.
        let (gl3, gr3) = spatial_gains(
            &listener,
            Vec3::new(400.0, 0.0, 0.0),
            80.0,
            1000.0,
            FalloffMode::Linear,
        );
        assert!((gl3 - gr3).abs() < 1e-5);
    }

    #[test]
    fn spatial_voice_pans_and_attenuates_in_mixer_output() {
        let mut mixer = Mixer::new(48_000);
        mixer.set_listener(Listener::from_eye(Vec3::ZERO, Vec3::X));
        let data = const_stereo(1.0, 1.0, 1, 48_000);
        // 440u from listener on the right, between ref 80 and max 1000:
        // linear attenuation = 1 - 360/920 = 0.6086956; full right pan.
        mixer.play(
            PlayRequest::new(data, SoundChannel::Body)
                .position(Some(Vec3::new(0.0, -440.0, 0.0)))
                .distances(80.0, 1000.0)
                .falloff(FalloffMode::Linear),
        );
        let mut out = vec![0.0f32; 2];
        mixer.mix(&mut out, 2);
        let expected = 1.0 - 360.0 / 920.0;
        assert!(out[0].abs() < 1e-4, "left silent for hard-right: {out:?}");
        assert!(
            (out[1] - expected).abs() < 1e-4,
            "right {out:?} vs {expected}"
        );
    }

    #[test]
    fn loop_plays_until_stopped_and_wraps() {
        let mut mixer = Mixer::new(48_000);
        let data = Arc::new(SoundData::from_mono(&[0.25, -0.25], 48_000));
        let id = mixer
            .play(PlayRequest::new(data, SoundChannel::Static).looping(true))
            .unwrap();
        let mut out = vec![0.0f32; 6 * 2];
        mixer.mix(&mut out, 2);
        let lefts: Vec<f32> = out.chunks(2).map(|f| f[0]).collect();
        assert_eq!(lefts, vec![0.25, -0.25, 0.25, -0.25, 0.25, -0.25]);
        assert_eq!(mixer.voice_count(), 1, "loop stays alive");
        assert!(mixer.stop(id));
        assert_eq!(mixer.voice_count(), 0);
        let mut silent = vec![0.0f32; 2];
        mixer.mix(&mut silent, 2);
        assert_eq!(silent, vec![0.0, 0.0]);
    }

    #[test]
    fn decisive_pitch_and_determinism() {
        let data = Arc::new(SoundData::from_mono(&[1.0, 0.0, 0.0, 0.0], 48_000));
        let render = || {
            let mut mixer = Mixer::new(48_000);
            mixer.play(PlayRequest::new(data.clone(), SoundChannel::Auto).pitch(2.0));
            let mut out = vec![0.0f32; 2 * 2];
            mixer.mix(&mut out, 2);
            out
        };
        let first = render();
        let second = render();
        assert_eq!(first, second, "mixer output is deterministic");
        // Pitch 2 steps 2 source frames per output frame: frame 0 = 1.0,
        // frame 1 = source frame 2 = 0.0.
        assert!((first[0] - 1.0).abs() < 1e-6);
        assert!(first[2].abs() < 1e-6);

        // Mono output receives the L/R average; >2 channels zero-fill extras.
        let mut mixer = Mixer::new(48_000);
        mixer.play(PlayRequest::new(
            Arc::new(SoundData::from_stereo(vec![1.0, 0.0], 48_000)),
            SoundChannel::Auto,
        ));
        let mut mono = vec![0.0f32; 1];
        mixer.mix(&mut mono, 1);
        assert!((mono[0] - 0.5).abs() < 1e-6);
        let mut mixer = Mixer::new(48_000);
        mixer.play(PlayRequest::new(
            Arc::new(SoundData::from_stereo(vec![1.0, 0.5], 48_000)),
            SoundChannel::Auto,
        ));
        let mut quad = vec![9.0f32; 4];
        mixer.mix(&mut quad, 4);
        assert_eq!(quad, vec![1.0, 0.5, 0.0, 0.0]);
    }

    fn stereo_rms(out: &[f32], start_frame: usize, end_frame: usize) -> f32 {
        let end_frame = end_frame.min(out.len() / 2);
        if start_frame >= end_frame {
            return 0.0;
        }
        let mut sum = 0.0f32;
        let mut count = 0usize;
        for frame in start_frame..end_frame {
            let l = out[frame * 2];
            let r = out[frame * 2 + 1];
            sum += (l * l + r * r) * 0.5;
            count += 1;
        }
        (sum / count.max(1) as f32).sqrt()
    }

    #[test]
    fn master_dsp_reverb_impulse_has_tail_decay_no_clipping_and_is_deterministic() {
        let render = || {
            let mut mixer = Mixer::new(48_000);
            assert_eq!(mixer.dsp_preset(), DspPreset::Off);
            mixer.set_dsp_preset(DspPreset::CavernLarge);
            assert_eq!(mixer.dsp_preset(), DspPreset::CavernLarge);
            let impulse = Arc::new(SoundData::from_stereo(vec![0.5, 0.5], 48_000));
            mixer
                .play(PlayRequest::new(impulse, SoundChannel::Auto))
                .expect("impulse voice");
            let frames = 48_000;
            let mut out = vec![0.0f32; frames * 2];
            mixer.mix(&mut out, 2);
            out
        };
        let first = render();
        let second = render();
        assert_eq!(
            first, second,
            "reverb render through mixer is deterministic"
        );
        assert!((first[0] - 0.5).abs() < 1e-6);
        assert!((first[1] - 0.5).abs() < 1e-6);
        let tail_peak = first
            .chunks(2)
            .skip(1)
            .map(|frame| frame[0].abs().max(frame[1].abs()))
            .fold(0.0f32, f32::max);
        assert!(tail_peak > 1e-4, "wet tail audible, peak {tail_peak}");
        assert!(
            first
                .iter()
                .all(|sample| sample.is_finite() && sample.abs() <= 1.0),
            "DSP output must stay finite and unclipped"
        );
        let early = stereo_rms(&first, 4_000, 10_000);
        let mid = stereo_rms(&first, 24_000, 30_000);
        let late = stereo_rms(&first, 40_000, 46_000);
        assert!(early > 1e-4, "early tail {early}");
        assert!(mid < early, "decay early={early} mid={mid}");
        assert!(late < mid, "decay mid={mid} late={late}");

        // Off is a pure bypass that restores exact dry output.
        let mut mixer = Mixer::new(48_000);
        mixer.set_dsp_preset(DspPreset::Generic);
        mixer.set_dsp_preset(DspPreset::Off);
        mixer
            .play(PlayRequest::new(
                Arc::new(SoundData::from_stereo(vec![0.25, -0.5], 48_000)),
                SoundChannel::Auto,
            ))
            .unwrap();
        let mut out = vec![0.0f32; 2];
        mixer.mix(&mut out, 2);
        assert_eq!(out, vec![0.25, -0.5]);
    }

    #[test]
    fn master_dsp_clamps_loud_layers_and_dsp_volume_config_is_exposed() {
        let mut mixer = Mixer::with_limits(48_000, 8);
        mixer.set_dsp_preset_with_volume(DspPreset::TunnelLarge, 0.5, 0.0);
        assert_eq!(mixer.dsp_preset(), DspPreset::TunnelLarge);
        assert!((mixer.dsp_wet_scale() - 0.5).abs() < 1e-6);
        let sine = Arc::new(SoundData::sine(440.0, 4_096, 48_000));
        for _ in 0..4 {
            mixer
                .play(PlayRequest::new(sine.clone(), SoundChannel::Auto).gain(0.8))
                .expect("loud voice");
        }
        let mut out = vec![0.0f32; 4_096 * 3];
        mixer.mix(&mut out, 3);
        assert!(out.iter().all(|sample| sample.is_finite()));
        assert!(out.iter().all(|sample| sample.abs() <= 1.0));
        assert!(out.chunks(3).all(|frame| frame[2] == 0.0));
        mixer.set_dsp_preset_with_volume(DspPreset::Generic, 1.5, 0.05);
        assert_eq!(mixer.dsp_preset(), DspPreset::Generic);
        assert!((mixer.dsp_wet_scale() - 1.5).abs() < 1e-6);
        mixer.reset_dsp();
        assert_eq!(mixer.dsp_preset(), DspPreset::Off);
    }

    #[test]
    fn fade_voice_ramps_linearly_and_fade_and_stop_removes_voice() {
        let mut mixer = Mixer::new(1_000);
        let data = const_stereo(0.5, 0.5, 16, 1_000);
        let id = mixer
            .play(PlayRequest::new(data.clone(), SoundChannel::Auto).gain(1.0))
            .expect("voice");
        assert_eq!(mixer.voice_gain(id), Some(1.0));
        // 4 frames at 1 kHz: gain 1.0 -> 0.0 (step -0.25 per rendered frame).
        assert!(mixer.fade_voice(id, 0.0, 0.004));
        let mut out = vec![0.0f32; 6 * 2];
        mixer.mix(&mut out, 2);
        let lefts: Vec<f32> = out.chunks(2).map(|frame| frame[0]).collect();
        assert!((lefts[0] - 0.5).abs() < 1e-6, "{lefts:?}");
        assert!((lefts[1] - 0.375).abs() < 1e-6, "{lefts:?}");
        assert!((lefts[2] - 0.25).abs() < 1e-6, "{lefts:?}");
        assert!((lefts[3] - 0.125).abs() < 1e-6, "{lefts:?}");
        assert!(lefts[4].abs() < 1e-6 && lefts[5].abs() < 1e-6);
        assert!(mixer.voice_active(id));
        assert_eq!(mixer.voice_gain(id), Some(0.0));
        assert!(mixer.set_voice_gain(id, 0.25));
        assert_eq!(mixer.voice_gain(id), Some(0.25));
        assert!(mixer.set_voice_pitch(id, 2.0));
        assert!(mixer.voice_active(id));

        let looping = Arc::new(SoundData::from_mono(&[0.25, -0.25], 1_000));
        let loop_id = mixer
            .play(PlayRequest::new(looping, SoundChannel::Static).looping(true))
            .expect("looping voice");
        assert!(mixer.fade_voice_and_stop(loop_id, 0.0, 0.002));
        assert!(mixer.voice_active(loop_id));
        let mut fade_out = vec![0.0f32; 4 * 2];
        mixer.mix(&mut fade_out, 2);
        assert!(!mixer.voice_active(loop_id));
        assert!(mixer.voice_gain(loop_id).is_none());
        assert!(
            !mixer.fade_voice(loop_id, 0.5, 0.5),
            "finished voice cannot fade"
        );
        assert!(mixer.voice_active(id), "unrelated voice stays active");
    }

    #[test]
    fn occlusion_applies_lowpass_and_volume_attenuation_and_can_update_live() {
        // Occlusion 0 is an exact bypass.
        let mut mixer = Mixer::new(48_000);
        mixer
            .play(
                PlayRequest::new(const_stereo(1.0, 0.5, 2, 48_000), SoundChannel::Auto)
                    .occlusion(0.0),
            )
            .unwrap();
        let mut dry = vec![0.0f32; 4];
        mixer.mix(&mut dry, 2);
        assert_eq!(dry, vec![1.0, 0.5, 1.0, 0.5]);

        // Full occlusion attenuates to 0.35x and low-passes the step.
        let mut mixer = Mixer::new(48_000);
        let data = const_stereo(1.0, 1.0, 4_000, 48_000);
        mixer
            .play(
                PlayRequest::new(data, SoundChannel::Auto)
                    .gain(1.0)
                    .occlusion(1.0),
            )
            .unwrap();
        let mut out = vec![0.0f32; 4_000 * 2];
        mixer.mix(&mut out, 2);
        assert!(
            out[0].abs() < 0.1,
            "low-pass starts soft on a step: {}",
            out[0]
        );
        let last = out[out.len() - 2];
        assert!(
            (last - 0.35).abs() < 1e-2,
            "fully occluded steady gain {last}"
        );
        assert!((out[out.len() - 1] - last).abs() < 1e-6);

        // A live update resets the filter state and switches attenuation; the
        // same API returns to exact dry output when obstruction clears.
        let loop_data = Arc::new(SoundData::from_stereo(vec![1.0; 8 * 2], 48_000));
        let mut mixer = Mixer::new(48_000);
        let id = mixer
            .play(PlayRequest::new(loop_data, SoundChannel::Auto).looping(true))
            .unwrap();
        assert_eq!(mixer.voice_occlusion(id), Some(0.0));
        let mut dry_frame = vec![0.0f32; 2];
        mixer.mix(&mut dry_frame, 2);
        assert!((dry_frame[0] - 1.0).abs() < 1e-6);
        assert!(mixer.set_voice_occlusion(id, 0.75));
        assert_eq!(mixer.voice_occlusion(id), Some(0.75));
        let mut occluded = vec![0.0f32; 2_000 * 2];
        mixer.mix(&mut occluded, 2);
        assert!(occluded[0].abs() < 0.2, "state reset softens attack");
        let steady = occluded[occluded.len() - 2];
        let expected = 1.0 - 0.65 * 0.75;
        assert!(
            (steady - expected).abs() < 1e-2,
            "partial occlusion gain {steady} vs {expected}"
        );
        assert!(mixer.set_voice_occlusion(id, 0.0));
        let mut dry_again = vec![0.0f32; 2];
        mixer.mix(&mut dry_again, 2);
        assert!((dry_again[0] - 1.0).abs() < 1e-6);

        // High-frequency energy is reduced more than a clear voice.
        let render_sine = |occlusion: f32| {
            let mut mixer = Mixer::new(48_000);
            let _ = mixer.play(
                PlayRequest::new(
                    Arc::new(SoundData::sine(8_000.0, 4_000, 48_000)),
                    SoundChannel::Auto,
                )
                .occlusion(occlusion),
            );
            let mut out = vec![0.0f32; 4_000 * 2];
            mixer.mix(&mut out, 2);
            let sum: f32 = out
                .chunks(2)
                .skip(500)
                .map(|frame| frame[0] * frame[0])
                .sum();
            (sum / 3_500.0).sqrt()
        };
        let dry_rms = render_sine(0.0);
        let wet_rms = render_sine(1.0);
        assert!(
            wet_rms < dry_rms * 0.4,
            "occlusion should muffle high frequencies: dry={dry_rms} wet={wet_rms}"
        );
        // Invalid occlusion values are clamped/sanitized.
        let mut request = PlayRequest::new(
            Arc::new(SoundData::from_stereo(vec![1.0, 1.0], 48_000)),
            SoundChannel::Auto,
        );
        request = request.occlusion(f32::NAN);
        assert_eq!(request.occlusion, 0.0);
        request = request.occlusion(3.0);
        assert_eq!(request.occlusion, 1.0);
    }
}
