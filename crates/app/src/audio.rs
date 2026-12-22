//! App-side audio director: owns the `engine-audio` mixer/backend/library,
//! maps combat + gameplay events to real HL2 soundscripts/waves, drives
//! ambient_generic loops, env_soundscape beds, door/button/item/breakable
//! sounds, NPC sounds and G-Man voice lines.
//!
//! Kept in its own module so main.rs edits stay small; parallel branches can
//! call the public [`AudioSystem::play_sound_event`],
//! [`AudioSystem::play_voice`] and [`AudioSystem::play_sound`] API directly.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex};

use engine_ai::{AttackKind, NpcClass};
use engine_audio::soundscript::sound_level_to_max_distance;
use engine_audio::{
    AudioLibrary, AudioOutput, BackendStatus, CitizenGender, CriteriaSet, DEFAULT_REF_DISTANCE,
    DspPreset, FalloffMode, Listener, Mixer, PlayRequest, ResolvedSound, SoundChannel,
    SoundscapeLoop, SoundscapeOneShotScheduler, SoundscapePosition, TalkerLineKind, TalkerRuntime,
    VoiceId, expand_voice_placeholders, gman_alias_wave, gman_cycle_alias, is_gman_voice,
    start_output,
};
use engine_combat::{CombatEvent, SurfaceKind, WeaponCatalog, WeaponId};
use engine_core::ids::EntityId;
use engine_entities::{DoorState, EntitySnapshot};
use glam::Vec3;

use crate::combat::AppCombat;
use crate::gameplay::{Gameplay, GameplayEvent};

const MAX_SCHEDULE_LOG: usize = 256;
/// Nearby duplicate NPC voice moments in the same window are folded so the
/// dedicated event handlers and `GameplayEvent::Voice` never double-play.
const NPC_VOICE_DEDUP_SECS: f32 = 0.35;
/// Master bed attenuation for soundscape `playlooping` layers.
const SOUNDSCAPE_BED_GAIN: f32 = 0.35;
/// Crossfade duration when the active env_soundscape changes.
const SOUNDSCAPE_FADE_SECS: f32 = 0.75;
/// Smooth DSP preset/dsp_volume transition duration (seconds).
const SOUNDSCAPE_DSP_FADE_SECS: f32 = 0.75;
/// Ramp time for ambient_generic `Volume` input changes.
const AMBIENT_VOLUME_RAMP_SECS: f32 = 0.2;
/// Fallback duration for ambient_generic `FadeOut`/`FadeIn` inputs.
const AMBIENT_DEFAULT_FADE_SECS: f32 = 1.0;
/// Shipped citizen pain response scripts (`npc_citizen.pain01..09`), each
/// carrying `$gender01` voice placeholders.
const CITIZEN_PAIN_SCRIPTS: [&str; 9] = [
    "npc_citizen.pain01",
    "npc_citizen.pain02",
    "npc_citizen.pain03",
    "npc_citizen.pain04",
    "npc_citizen.pain05",
    "npc_citizen.pain06",
    "npc_citizen.pain07",
    "npc_citizen.pain08",
    "npc_citizen.pain09",
];
/// Shipped citizen startle/alert response scripts.
const CITIZEN_ALERT_SCRIPTS: [&str; 2] = ["npc_citizen.startle01", "npc_citizen.startle02"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioOptions {
    /// `--no-audio`: no device and no event playback (fully silent).
    pub no_audio: bool,
    /// Open the cpal output device. Offline tests leave this `false` and get
    /// the null backend while still scheduling/mixing (and logging) sounds.
    pub use_device: bool,
}

impl AudioOptions {
    pub fn live(no_audio: bool) -> Self {
        Self {
            no_audio,
            use_device: !no_audio,
        }
    }

    #[allow(dead_code)] // headless test/offline hook
    pub fn offline() -> Self {
        Self {
            no_audio: false,
            use_device: false,
        }
    }

    #[allow(dead_code)] // headless test/disabled hook
    pub fn disabled() -> Self {
        Self {
            no_audio: true,
            use_device: false,
        }
    }
}

/// Public audio event API for app modules (intro/outro sequences, future
/// interactables, scripted sentences, ...).
#[derive(Debug, Clone)]
pub struct SoundEvent {
    /// Soundscript name (`Weapon_Pistol.Single`, `citadel.gman_exit01`),
    /// G-Man alias (`GMan_Exit01`), or wave path (`doors/default_move.wav`).
    pub name: String,
    /// `None` = 2D/non-positional; `Some(world_pos)` = 3D spatialized.
    pub position: Option<Vec3>,
    /// Linear volume multiplier on top of the soundscript volume.
    pub volume: f32,
    pub looping: bool,
    pub channel: Option<SoundChannel>,
    pub pitch: Option<f32>,
    pub max_distance: Option<f32>,
    /// Citizen gender used to expand `$gender01` voice placeholders.
    pub gender: CitizenGender,
    /// Optional caller-supplied occlusion/obstruction factor `0..=1`
    /// (low-pass + volume attenuation per voice; `0` = clear).
    pub occlusion: f32,
    /// Short diagnostic tag recorded in the schedule log.
    pub reason: &'static str,
}

impl SoundEvent {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            position: None,
            volume: 1.0,
            looping: false,
            channel: None,
            pitch: None,
            max_distance: None,
            gender: CitizenGender::Male,
            occlusion: 0.0,
            reason: "event",
        }
    }

    pub fn at(mut self, position: Vec3) -> Self {
        self.position = Some(position);
        self
    }

    pub fn at_opt(mut self, position: Option<Vec3>) -> Self {
        self.position = position;
        self
    }

    pub fn volume(mut self, volume: f32) -> Self {
        self.volume = volume;
        self
    }

    pub fn looping(mut self, looping: bool) -> Self {
        self.looping = looping;
        self
    }

    pub fn channel(mut self, channel: SoundChannel) -> Self {
        self.channel = Some(channel);
        self
    }

    pub fn pitch(mut self, pitch: f32) -> Self {
        self.pitch = Some(pitch);
        self
    }

    pub fn max_distance(mut self, max_distance: f32) -> Self {
        self.max_distance = Some(max_distance);
        self
    }

    pub fn reason(mut self, reason: &'static str) -> Self {
        self.reason = reason;
        self
    }

    pub fn gender(mut self, gender: CitizenGender) -> Self {
        self.gender = gender;
        self
    }

    #[allow(dead_code)] // public audio API hook for callers/tests
    pub fn occlusion(mut self, occlusion: f32) -> Self {
        self.occlusion = normalized_occlusion(occlusion);
        self
    }
}

/// One entry in the audio schedule log (tests + diagnostics).
#[allow(dead_code)] // public inspection record for tests/other modules
#[derive(Debug, Clone)]
pub struct ScheduledSound {
    pub reason: &'static str,
    pub requested: String,
    pub wave: Option<String>,
    pub position: Option<Vec3>,
    pub looping: bool,
    pub volume: f32,
    /// Pitch ratio actually selected from the soundscript range (or override).
    pub pitch: f32,
    pub played: bool,
    /// Occlusion/obstruction factor passed to the mixer voice.
    pub occlusion: f32,
}

#[allow(dead_code)] // id/concept kept for future scripted-sentence/talker hooks
#[derive(Debug, Clone)]
struct SoundEntity {
    id: EntityId,
    name: String,
    classname: String,
    message: String,
    sentence: String,
    concept: String,
    /// `rulescript` keyvalue on shipped `env_speaker` entities.
    rulescript: String,
    /// Raw scalar keyvalues exposed to talker criteria evaluation.
    context: Vec<(String, String)>,
    /// Optional `gender`/`voicegender` keyvalue override.
    gender: Option<CitizenGender>,
    origin: Vec3,
    radius: f32,
    play_everywhere: bool,
    not_looped: bool,
    starts_active: bool,
    volume: f32,
    pitch: Option<f32>,
}

#[allow(dead_code)] // name is useful for diagnostics in future hooks
#[derive(Debug, Clone)]
struct GmanWatcher {
    name: String,
    origin: Vec3,
    last_time: f32,
}

#[derive(Debug, Clone)]
struct SoundscapeEntity {
    id: EntityId,
    name: String,
    origin: Vec3,
    radius: f32,
    /// Resolved world origins of the entity's `position0..position3`
    /// targetnames (`info_target` entities in shipped maps).
    positions: [Option<Vec3>; 4],
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MoverTrack {
    door_state: Option<DoorState>,
    pressing: bool,
    moving: bool,
}

/// NPC voice-concept moments emitted by `engine-ai` (`NpcEvent::Voice`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NpcVoiceMoment {
    Alert,
    Attack,
    Pain,
    Death,
    Deploy,
    Retract,
}

pub struct AudioSystem {
    no_audio: bool,
    /// Whether `restart_device` may open a real output device (false in
    /// offline tests even when `--no-audio` is not set).
    use_device: bool,
    library: Option<Arc<AudioLibrary>>,
    mixer: Arc<Mutex<Mixer>>,
    output: Option<AudioOutput>,
    backend: BackendStatus,
    volume: f32,
    muted: bool,
    schedule_log: Vec<ScheduledSound>,
    rng: u32,
    // Per-map state.
    sound_entities: HashMap<String, SoundEntity>,
    ambient_voices: HashMap<String, VoiceId>,
    speaker_voices: HashMap<String, VoiceId>,
    npc_voice_times: HashMap<(EntityId, NpcVoiceMoment), f32>,
    gman_watchers: Vec<GmanWatcher>,
    choreo_gman: HashMap<String, Vec3>,
    soundscape_entities: Vec<SoundscapeEntity>,
    active_soundscape: Option<EntityId>,
    soundscape_loops: Vec<VoiceId>,
    soundscape_positions: [Option<Vec3>; 4],
    soundscape_one_shots: SoundscapeOneShotScheduler,
    talker_runtime: TalkerRuntime,
    mover_states: HashMap<EntityId, MoverTrack>,
    gameplay_event_cursor: usize,
    map_time: f32,
    gman_line_index: usize,
}

impl AudioSystem {
    /// Build the audio system. Never fails: content/device errors log a
    /// `[audio] warning:` and leave a silent null backend.
    pub fn new(content: Option<&Path>, options: AudioOptions) -> Self {
        let mixer = Arc::new(Mutex::new(Mixer::new(engine_audio::DEFAULT_SAMPLE_RATE)));
        if options.no_audio {
            let backend = BackendStatus::null(None);
            eprintln!("[audio] disabled (--no-audio): device and sound playback off");
            return Self {
                no_audio: true,
                use_device: false,
                library: None,
                mixer,
                output: None,
                backend,
                volume: 0.8,
                muted: false,
                schedule_log: Vec::new(),
                rng: 0x1234_5678,
                sound_entities: HashMap::new(),
                ambient_voices: HashMap::new(),
                speaker_voices: HashMap::new(),
                npc_voice_times: HashMap::new(),
                gman_watchers: Vec::new(),
                choreo_gman: HashMap::new(),
                soundscape_entities: Vec::new(),
                active_soundscape: None,
                soundscape_loops: Vec::new(),
                soundscape_positions: [None; 4],
                soundscape_one_shots: SoundscapeOneShotScheduler::default(),
                talker_runtime: TalkerRuntime::default(),
                mover_states: HashMap::new(),
                gameplay_event_cursor: 0,
                map_time: 0.0,
                gman_line_index: 0,
            };
        }
        let library = match content {
            Some(root) => match AudioLibrary::open(root) {
                Ok(lib) => Some(Arc::new(lib)),
                Err(err) => {
                    eprintln!("[audio] warning: failed to open content libraries: {err}");
                    None
                }
            },
            None => {
                eprintln!(
                    "[audio] warning: no content root; soundscripts/decoding disabled (events log requested names only)"
                );
                None
            }
        };
        let mut output = None;
        let mut backend = BackendStatus::null(None);
        if options.use_device {
            match start_output(Arc::clone(&mixer)) {
                Ok(out) => {
                    backend = out.status.clone();
                    output = Some(out);
                }
                Err(err) => {
                    eprintln!("[audio] warning: {err}; continuing with null backend (silent)");
                    backend = BackendStatus::null(Some(err));
                }
            }
        }
        let audio = Self {
            no_audio: false,
            use_device: options.use_device,
            library,
            mixer,
            output,
            backend,
            volume: 0.8,
            muted: false,
            schedule_log: Vec::new(),
            rng: 0x1234_5678,
            sound_entities: HashMap::new(),
            ambient_voices: HashMap::new(),
            speaker_voices: HashMap::new(),
            npc_voice_times: HashMap::new(),
            gman_watchers: Vec::new(),
            choreo_gman: HashMap::new(),
            soundscape_entities: Vec::new(),
            active_soundscape: None,
            soundscape_loops: Vec::new(),
            soundscape_positions: [None; 4],
            soundscape_one_shots: SoundscapeOneShotScheduler::default(),
            talker_runtime: TalkerRuntime::default(),
            mover_states: HashMap::new(),
            gameplay_event_cursor: 0,
            map_time: 0.0,
            gman_line_index: 0,
        };
        audio.apply_gain();
        audio.log_summary();
        audio.spawn_voice_preload();
        audio
    }

    /// Warm the decoded-sound cache for the G-Man opening lines in the
    /// background while the map/UI starts. The first audible line then plays
    /// immediately on the frame its story dialogue event arrives instead of
    /// stalling that frame on WAV decode.
    fn spawn_voice_preload(&self) {
        let Some(library) = self.library.clone() else {
            return;
        };
        if self.output.is_none() {
            return;
        }
        let rate = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sample_rate();
        let _ = std::thread::Builder::new()
            .name("source-rs-audio-preload".to_string())
            .spawn(move || {
                for alias in ["GMan_RiseShine", "GMan_02", "GMan_03", "GMan_04"] {
                    if let Some(wave) = gman_alias_wave(alias) {
                        let _ = library.load_wave(wave, rate);
                    }
                }
            });
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn backend_status(&self) -> &BackendStatus {
        &self.backend
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn no_audio(&self) -> bool {
        self.no_audio
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn master_gain(&self) -> f32 {
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .master_gain()
    }

    pub fn set_volume(&mut self, volume: f32) {
        self.volume = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.apply_gain();
    }

    #[allow(dead_code)] // public audio API hook
    pub fn volume(&self) -> f32 {
        self.volume
    }

    pub fn set_muted(&mut self, muted: bool) {
        self.muted = muted;
        self.apply_gain();
    }

    #[allow(dead_code)] // public audio API hook
    pub fn muted(&self) -> bool {
        self.muted
    }

    fn apply_gain(&self) {
        let mut mixer = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        mixer.set_master_gain(self.volume);
        mixer.set_muted(self.muted);
    }

    fn log_summary(&self) {
        let library_text = match &self.library {
            Some(lib) => {
                let scripts = lib.scripts();
                let scapes = lib.soundscapes();
                let stats = lib.cache_stats();
                format!(
                    "soundscripts={} entries ({}/{} files, {} failed); soundscapes={} entries ({}/{} files); cache={}/{} KB",
                    scripts.len(),
                    scripts.files_loaded,
                    scripts.declared_files,
                    scripts.files_failed.len(),
                    scapes.len(),
                    scapes.files_loaded,
                    scapes.declared_files,
                    stats.total_bytes / 1024,
                    stats.max_bytes / 1024,
                )
            }
            None => "soundscripts=disabled".to_string(),
        };
        eprintln!(
            "[audio] init: backend={} ; {} ; volume={:.2} muted={}",
            self.backend.summary(),
            library_text,
            self.volume,
            self.muted
        );
    }

    pub fn log_line(&self) -> String {
        let voices = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .voice_count();
        let cache = self
            .library
            .as_ref()
            .map(|lib| lib.cache_stats())
            .unwrap_or_default();
        format!(
            "[audio] backend={} volume={:.2} muted={} voices={} decoded_cache={}/{} entries ({} KB / {} KB, hits={}, loads={}, evictions={}) scheduled={}",
            self.backend.summary(),
            self.volume,
            self.muted,
            voices,
            cache.entries,
            cache.loads,
            cache.total_bytes / 1024,
            cache.max_bytes / 1024,
            cache.hits,
            cache.loads,
            cache.evictions,
            self.schedule_log.len(),
        )
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn schedule_log(&self) -> &[ScheduledSound] {
        &self.schedule_log
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn clear_schedule_log(&mut self) {
        self.schedule_log.clear();
    }

    #[allow(dead_code)] // public audio API hook for tests/tools
    pub fn take_schedule_log(&mut self) -> Vec<ScheduledSound> {
        std::mem::take(&mut self.schedule_log)
    }

    fn record_schedule(&mut self, entry: ScheduledSound) {
        if self.schedule_log.len() >= MAX_SCHEDULE_LOG {
            self.schedule_log.remove(0);
        }
        self.schedule_log.push(entry);
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.rng >> 8
    }

    fn rand_f32(&mut self) -> f32 {
        (self.next_u32() & 0xffff) as f32 / 65_535.0
    }

    /// Seed the audio director's deterministic selection RNG (one-shot
    /// spatial picks, wave/pitch variation) for reproducible tests/probes.
    #[allow(dead_code)]
    pub fn set_random_seed(&mut self, seed: u32) {
        self.rng = seed;
    }

    /// Optional spatial occlusion hook: update a live voice's obstruction
    /// factor in `0..=1` (`0` = clear line of sight, `1` = fully occluded).
    #[allow(dead_code)]
    pub fn set_voice_occlusion(&mut self, voice: VoiceId, occlusion: f32) -> bool {
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .set_voice_occlusion(voice, normalized_occlusion(occlusion))
    }

    /// Restart the output device (`snd_restart`): stops active voices,
    /// reopens the device (or falls back to null) and restarts map ambient
    /// loops on the next update.
    pub fn restart_device(&mut self) {
        if self.no_audio {
            eprintln!("[audio] snd_restart: audio disabled (--no-audio)");
            return;
        }
        {
            let mut mixer = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            mixer.stop_all();
            mixer.reset_dsp();
        }
        self.ambient_voices.clear();
        self.speaker_voices.clear();
        self.npc_voice_times.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
        self.soundscape_positions = [None; 4];
        self.soundscape_one_shots.reset(&[], 0);
        self.talker_runtime.reset();
        self.output = None;
        if self.use_device {
            match start_output(Arc::clone(&self.mixer)) {
                Ok(out) => {
                    self.backend = out.status.clone();
                    self.output = Some(out);
                }
                Err(err) => {
                    eprintln!(
                        "[audio] warning: snd_restart: {err}; continuing with null backend (silent)"
                    );
                    self.backend = BackendStatus::null(Some(err));
                }
            }
        } else {
            self.backend = BackendStatus::null(None);
        }
        self.apply_gain();
        eprintln!("[audio] snd_restart: {}", self.backend.summary());
        // Restart active ambient_generic loops that were playing.
        let names: Vec<String> = self
            .sound_entities
            .iter()
            .filter(|(_, entity)| {
                entity.classname == "ambient_generic"
                    && entity.starts_active
                    && !entity.not_looped
                    && !entity.message.is_empty()
            })
            .map(|(key, _)| key.clone())
            .collect();
        for key in names {
            let _ = self.trigger_sound_entity(&key);
        }
    }

    /// Install/clear per-map audio state when a map is loaded.
    pub fn start_map(&mut self, gameplay: Option<&Gameplay>, listener_eye: Vec3) {
        self.sound_entities.clear();
        self.ambient_voices.clear();
        self.speaker_voices.clear();
        self.npc_voice_times.clear();
        self.gman_watchers.clear();
        self.choreo_gman.clear();
        self.soundscape_entities.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
        self.soundscape_positions = [None; 4];
        self.soundscape_one_shots.reset(&[], 0);
        self.talker_runtime.reset();
        self.mover_states.clear();
        self.gameplay_event_cursor = 0;
        self.map_time = 0.0;
        if self.no_audio {
            return;
        }
        {
            let mut mixer = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            mixer.stop_all();
            mixer.reset_dsp();
            mixer.set_listener(Listener::from_eye(listener_eye, Vec3::X));
        }
        let Some(gameplay) = gameplay else {
            return;
        };
        let entities = gameplay.entities().entities().to_vec();
        let mut gman_origins: HashMap<String, Vec3> = HashMap::new();
        let mut entity_origins: HashMap<String, Vec3> = HashMap::new();
        let mut ambient_to_start: Vec<String> = Vec::new();
        for entity in &entities {
            let classname = entity.classname.as_str();
            let origin_key = entity.targetname.trim().to_ascii_lowercase();
            if !origin_key.is_empty() {
                entity_origins.entry(origin_key).or_insert(entity.origin);
            }
            let lower_name = entity.targetname.trim().to_ascii_lowercase();
            let is_gman_actor = classname == "npc_gman"
                || (classname == "cycler_actor"
                    && (lower_name == "gman" || lower_name.contains("gman")));
            if is_gman_actor {
                if !lower_name.is_empty() {
                    gman_origins.insert(lower_name.clone(), entity.origin);
                }
                self.gman_watchers.push(GmanWatcher {
                    name: lower_name,
                    origin: entity.origin,
                    last_time: f32::NEG_INFINITY,
                });
            }
        }
        for entity in &entities {
            let classname = entity.classname.as_str();
            let target_key = entity.targetname.trim().to_ascii_lowercase();
            match classname {
                "ambient_generic" => {
                    let message = entity
                        .key_str("message")
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    let radius = entity
                        .key_f32("radius")
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(1250.0);
                    // SDK ambient_generic spawnflags: 1 = play everywhere,
                    // 16 = start silent, 32 = not looping. Looping sounds
                    // auto-start unless start-silent; non-looping sounds wait
                    // for a PlaySound input.
                    let flags = entity.spawn_flags;
                    let play_everywhere = flags & 1 != 0;
                    let start_silent = flags & 16 != 0;
                    let not_looped = flags & 32 != 0;
                    let volume = entity
                        .key_f32("health")
                        .filter(|v| v.is_finite())
                        .map(|h| (h / 10.0).clamp(0.0, 1.0))
                        .unwrap_or(1.0);
                    let pitch = entity
                        .key_f32("pitch")
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .map(|v| v / 100.0);
                    let name = if target_key.is_empty() {
                        format!("#{}", entity.id.0)
                    } else {
                        entity.targetname.trim().to_string()
                    };
                    let key = if target_key.is_empty() {
                        format!("#{}", entity.id.0)
                    } else {
                        target_key.clone()
                    };
                    let starts_active = !start_silent && !not_looped;
                    self.sound_entities.insert(
                        key.clone(),
                        SoundEntity {
                            id: entity.id,
                            name,
                            classname: "ambient_generic".to_string(),
                            message,
                            sentence: String::new(),
                            concept: String::new(),
                            rulescript: String::new(),
                            context: Vec::new(),
                            gender: None,
                            origin: entity.origin,
                            radius,
                            play_everywhere,
                            not_looped,
                            starts_active,
                            volume,
                            pitch,
                        },
                    );
                    if starts_active && !target_key.is_empty() {
                        ambient_to_start.push(key);
                    }
                }
                "speaker" | "env_speaker" | "scripted_sentence" => {
                    if target_key.is_empty() {
                        continue;
                    }
                    let message = entity
                        .key_str("message")
                        .or_else(|| entity.key_str("sound"))
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    let sentence = entity
                        .key_str("sentence")
                        .or_else(|| entity.key_str("Sentence"))
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    let concept = entity
                        .key_str("concept")
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    let rulescript = entity
                        .key_str("rulescript")
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    let gender = entity
                        .key_str("gender")
                        .or_else(|| entity.key_str("voicegender"))
                        .and_then(CitizenGender::parse);
                    let context = entity
                        .keyvalues
                        .entries
                        .iter()
                        .filter_map(|(key, value)| {
                            let value = value.as_str()?.trim();
                            if value.is_empty() {
                                return None;
                            }
                            let key_lower = key.to_ascii_lowercase();
                            if matches!(
                                key_lower.as_str(),
                                "origin" | "angles" | "hammerid" | "classname" | "targetname"
                            ) {
                                return None;
                            }
                            Some((key_lower, value.to_string()))
                        })
                        .collect();
                    self.sound_entities.insert(
                        target_key.clone(),
                        SoundEntity {
                            id: entity.id,
                            name: entity.targetname.trim().to_string(),
                            classname: classname.to_string(),
                            message,
                            sentence,
                            concept,
                            rulescript,
                            context,
                            gender,
                            origin: entity.origin,
                            radius: 1250.0,
                            play_everywhere: false,
                            not_looped: true,
                            starts_active: false,
                            volume: 1.0,
                            pitch: None,
                        },
                    );
                }
                "env_soundscape" => {
                    let name = entity
                        .key_str("soundscape")
                        .map(str::trim)
                        .unwrap_or("")
                        .to_string();
                    if !name.is_empty() {
                        let radius = entity
                            .key_f32("radius")
                            .filter(|v| v.is_finite() && *v > 0.0)
                            .unwrap_or(0.0);
                        let mut positions = [None; 4];
                        for (slot, key) in ["position0", "position1", "position2", "position3"]
                            .iter()
                            .enumerate()
                        {
                            if let Some(target) =
                                entity.key_str(key).map(str::trim).filter(|s| !s.is_empty())
                            {
                                if let Some(origin) =
                                    entity_origins.get(&target.to_ascii_lowercase())
                                {
                                    positions[slot] = Some(*origin);
                                }
                            }
                        }
                        self.soundscape_entities.push(SoundscapeEntity {
                            id: entity.id,
                            name,
                            origin: entity.origin,
                            radius,
                            positions,
                        });
                    }
                }
                "logic_choreographed_scene" => {
                    let scene_file = entity
                        .key_str("SceneFile")
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let mut cue_pos = None;
                    for key in ["target1", "target2", "target3"] {
                        if let Some(target) = entity.key_str(key) {
                            if let Some(origin) =
                                gman_origins.get(&target.trim().to_ascii_lowercase())
                            {
                                cue_pos = Some(*origin);
                                break;
                            }
                        }
                    }
                    if cue_pos.is_none() && scene_file.contains("gman") {
                        cue_pos = Some(entity.origin);
                    }
                    if let Some(pos) = cue_pos {
                        if !target_key.is_empty() {
                            self.choreo_gman.insert(target_key, pos);
                        }
                    }
                }
                _ => {}
            }
        }
        // Baseline mover states so loading a map does not play sounds.
        for snapshot in gameplay.entities().snapshots() {
            if let Some(track) = track_from_snapshot(&snapshot) {
                self.mover_states.insert(snapshot.id, track);
            }
        }
        for key in ambient_to_start {
            let _ = self.trigger_sound_entity(&key);
        }
        eprintln!(
            "[audio] map: sound_entities={} ambient_loops={} gman_watchers={} gman_choreos={} soundscapes={}",
            self.sound_entities.len(),
            self.ambient_voices.len(),
            self.gman_watchers.len(),
            self.choreo_gman.len(),
            self.soundscape_entities.len(),
        );
    }

    /// Per-frame update: process combat/gameplay events, mover state changes,
    /// soundscape selection and G-Man sighting voice lines.
    pub fn update(
        &mut self,
        dt: f32,
        listener: Listener,
        gameplay: Option<&mut Gameplay>,
        combat: &mut AppCombat,
    ) {
        let combat_events = combat.drain_sound_events();
        if self.no_audio {
            return;
        }
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .set_listener(listener);
        self.map_time += dt.clamp(0.0, 0.25);
        if !combat_events.is_empty() {
            let catalog = combat.state().catalog().clone();
            for event in combat_events {
                self.handle_combat_event(event, &catalog);
            }
        }
        if let Some(gameplay) = gameplay {
            let log_len = gameplay.event_log().len();
            if self.gameplay_event_cursor > log_len {
                self.gameplay_event_cursor = 0;
            }
            let events: Vec<GameplayEvent> =
                gameplay.event_log()[self.gameplay_event_cursor..].to_vec();
            self.gameplay_event_cursor = log_len;
            // Dedicated NPC event handlers own alert/attack/pain/death
            // sounds; if one fires in the same batch, skip the matching
            // `GameplayEvent::Voice` concept so a moment is never doubled.
            let mut dedicated_moments: HashSet<(EntityId, NpcVoiceMoment)> = HashSet::new();
            for event in &events {
                match event {
                    GameplayEvent::NpcAttack { npc, .. } => {
                        dedicated_moments.insert((*npc, NpcVoiceMoment::Attack));
                    }
                    GameplayEvent::NpcDamaged { npc, .. } => {
                        dedicated_moments.insert((*npc, NpcVoiceMoment::Pain));
                    }
                    GameplayEvent::NpcDied { npc, .. } => {
                        dedicated_moments.insert((*npc, NpcVoiceMoment::Death));
                    }
                    GameplayEvent::NpcState { npc, state, .. }
                        if state.eq_ignore_ascii_case("alert") =>
                    {
                        dedicated_moments.insert((*npc, NpcVoiceMoment::Alert));
                    }
                    _ => {}
                }
            }
            for event in &events {
                self.handle_gameplay_event_inner(event, gameplay, Some(&dedicated_moments));
            }
            self.poll_movers(gameplay);
            self.update_soundscape(listener, gameplay);
            self.tick_soundscape_one_shots(dt.clamp(0.0, 0.25), listener);
            // During the Point Insertion G-Man viewcontrol cinematic the
            // camera sits next to the map cycler_actor; the shipped intro
            // dialogue queue already drives his voice, so the proximity
            // sighting watcher must not overlap a second G-Man line.
            if !gameplay.intro_gman_cinematic_active() {
                self.update_gman(listener);
            }
        }
    }

    // ---- playback core ---------------------------------------------------

    #[allow(clippy::too_many_arguments)] // internal; callers use SoundEvent
    fn play_resolved(
        &mut self,
        mut resolved: ResolvedSound,
        position: Option<Vec3>,
        volume_scale: f32,
        looping: bool,
        channel_override: Option<SoundChannel>,
        pitch_override: Option<f32>,
        max_distance_override: Option<f32>,
        reason: &'static str,
        gender: CitizenGender,
        occlusion: f32,
    ) -> Option<VoiceId> {
        if self.no_audio || resolved.waves.is_empty() {
            return None;
        }
        let occlusion = normalized_occlusion(occlusion);
        let looping = looping || resolved.looping;
        if let Some(channel) = channel_override {
            resolved.channel = channel;
        }
        if let Some(pitch) = pitch_override {
            let pitch = if pitch.is_finite() && pitch > 0.0 {
                pitch
            } else {
                1.0
            };
            resolved.pitch_ratio = (pitch, pitch);
        }
        if let Some(max_distance) = max_distance_override {
            resolved.max_distance = max_distance;
        }
        let vol = if (resolved.volume.1 - resolved.volume.0).abs() < 1e-6 {
            resolved.volume.0
        } else {
            let r = self.rand_f32();
            resolved.volume.0 + (resolved.volume.1 - resolved.volume.0) * r
        };
        let volume = (vol * volume_scale).max(0.0);
        if !volume.is_finite() || volume <= 0.0 {
            return None;
        }
        let pitch = if (resolved.pitch_ratio.1 - resolved.pitch_ratio.0).abs() < 1e-6 {
            resolved.pitch_ratio.0
        } else {
            let r = self.rand_f32();
            resolved.pitch_ratio.0 + (resolved.pitch_ratio.1 - resolved.pitch_ratio.0) * r
        };
        let pitch = if pitch.is_finite() && pitch > 0.0 {
            pitch
        } else {
            1.0
        };

        // Resolve citizen `$gender01` placeholders before probing content.
        for wave in &mut resolved.waves {
            *wave = expand_voice_placeholders(wave, gender);
        }

        // Pick a random starting wave (rndwave), then fall back through the
        // remaining waves if one is missing/corrupt.
        let wave_count = resolved.waves.len();
        let start = (self.next_u32() as usize) % wave_count;
        let mut candidates: Vec<String> = Vec::with_capacity(wave_count);
        for offset in 0..wave_count {
            candidates.push(resolved.waves[(start + offset) % wave_count].clone());
        }
        let rate = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sample_rate();
        let mut loaded = None;
        if let Some(library) = self.library.as_ref() {
            for wave in &candidates {
                if let Some(data) = library.load_wave(wave, rate) {
                    loaded = Some((wave.clone(), data));
                    break;
                }
            }
        }
        let (wave, data) = match loaded {
            Some(pair) => pair,
            None => {
                self.record_schedule(ScheduledSound {
                    reason,
                    requested: resolved.source_name.clone(),
                    wave: None,
                    position,
                    looping,
                    volume,
                    pitch,
                    played: false,
                    occlusion,
                });
                return None;
            }
        };
        let request = PlayRequest::new(data, resolved.channel)
            .gain(volume)
            .pitch(pitch)
            .looping(looping)
            .position(position)
            .distances(DEFAULT_REF_DISTANCE, resolved.max_distance)
            .falloff(FalloffMode::Linear)
            .occlusion(occlusion);
        let voice = self
            .mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .play(request);
        self.record_schedule(ScheduledSound {
            reason,
            requested: resolved.source_name.clone(),
            wave: Some(wave.clone()),
            position,
            looping,
            volume,
            pitch,
            played: voice.is_some(),
            occlusion,
        });
        if reason.starts_with("gman") || reason.starts_with("voice") {
            eprintln!(
                "[audio] {reason}: {} -> {wave} ({})",
                resolved.source_name,
                if voice.is_some() {
                    "playing"
                } else {
                    "dropped: voice limit"
                }
            );
        }
        voice
    }

    /// Public sound-event entry point. Returns the mixer voice id when the
    /// sound was decoded and enqueued (even if later stolen/dropped, the
    /// schedule log records the attempt).
    pub fn play_sound_event(&mut self, event: &SoundEvent) -> Option<VoiceId> {
        if self.no_audio {
            return None;
        }
        let resolved = if let Some(wave) = gman_alias_wave(&event.name) {
            let mut r = ResolvedSound::from_wave(&event.name, wave.to_string());
            r.channel = SoundChannel::Voice;
            r.max_distance = 3200.0;
            Some(r)
        } else {
            self.library
                .as_ref()
                .and_then(|library| library.resolve(&event.name))
        };
        match resolved {
            Some(resolved) => self.play_resolved(
                resolved,
                event.position,
                event.volume,
                event.looping,
                event.channel,
                event.pitch,
                event.max_distance,
                event.reason,
                event.gender,
                event.occlusion,
            ),
            None => {
                let pitch = event
                    .pitch
                    .filter(|pitch| pitch.is_finite() && *pitch > 0.0)
                    .unwrap_or(1.0);
                self.record_schedule(ScheduledSound {
                    reason: event.reason,
                    requested: event.name.clone(),
                    wave: None,
                    position: event.position,
                    looping: event.looping,
                    volume: event.volume,
                    pitch,
                    played: false,
                    occlusion: normalized_occlusion(event.occlusion),
                });
                None
            }
        }
    }

    /// Play a soundscript name or raw wave path once (console `play`).
    pub fn play_sound(&mut self, name: &str) -> bool {
        self.play_sound_event(&SoundEvent::new(name).reason("console.play"))
            .is_some()
    }

    /// Play at a world position with a volume multiplier.
    #[allow(dead_code)] // public audio API hook for other app modules
    pub fn play_sound_at(&mut self, name: &str, position: Vec3, volume: f32) -> bool {
        self.play_sound_event(
            &SoundEvent::new(name)
                .at(position)
                .volume(volume)
                .reason("world.sound"),
        )
        .is_some()
    }

    /// Play a voice line / scripted sentence alias (`GMan_Exit01`,
    /// `GMan_02`, `GMan_Welcome`, scripted soundscript names, or raw wave
    /// paths). `position = None` plays 2D at the listener.
    pub fn play_voice(&mut self, voice: &str, position: Option<Vec3>) -> bool {
        if self.no_audio {
            return false;
        }
        let name = voice.trim();
        if name.is_empty() {
            return false;
        }
        let event = SoundEvent::new(name)
            .at_opt(position)
            .channel(SoundChannel::Voice)
            .reason(if is_gman_voice(name) {
                "voice.gman"
            } else {
                "voice"
            });
        self.play_sound_event(&event).is_some()
    }

    /// Play the next shipped G-Man line (console `gman`).
    pub fn play_gman_next(&mut self) -> bool {
        let alias = gman_cycle_alias(self.gman_line_index);
        self.gman_line_index = self.gman_line_index.wrapping_add(1);
        self.play_voice(alias, None)
    }

    #[allow(dead_code)] // public audio API hook for map transitions/intro
    pub fn stop_all(&mut self) {
        {
            let mut mixer = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            mixer.stop_all();
            mixer.reset_dsp();
        }
        self.ambient_voices.clear();
        self.speaker_voices.clear();
        self.npc_voice_times.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
        self.soundscape_positions = [None; 4];
        self.soundscape_one_shots.reset(&[], 0);
        self.talker_runtime.reset();
    }

    // ---- gameplay helpers ------------------------------------------------

    fn record_npc_voice(&mut self, npc: EntityId, moment: NpcVoiceMoment) {
        let now = self.map_time;
        if self.npc_voice_times.len() > 512 {
            self.npc_voice_times.retain(|_, time| now - *time < 5.0);
        }
        self.npc_voice_times.insert((npc, moment), now);
    }

    /// Claim an NPC voice moment: returns false when the same moment was
    /// already played for this NPC within [`NPC_VOICE_DEDUP_SECS`].
    fn npc_voice_for(
        &mut self,
        class: NpcClass,
        moment: NpcVoiceMoment,
        fallback: &'static str,
    ) -> &'static str {
        let seed = self.next_u32();
        npc_voice_sound_with_seed(class, moment, seed, fallback)
    }

    fn npc_voice_claim(&mut self, npc: EntityId, moment: NpcVoiceMoment) -> bool {
        let now = self.map_time;
        if let Some(time) = self.npc_voice_times.get(&(npc, moment)) {
            let age = now - *time;
            if (0.0..NPC_VOICE_DEDUP_SECS).contains(&age) {
                return false;
            }
        }
        self.record_npc_voice(npc, moment);
        true
    }

    fn trigger_sound_entity(&mut self, key: &str) -> Option<VoiceId> {
        let entity = self.sound_entities.get(key).cloned()?;
        if entity.classname != "ambient_generic" {
            return self.trigger_speaker_entity(key);
        }
        if entity.message.is_empty() {
            return None;
        }
        let looping = !entity.not_looped;
        let position = if entity.play_everywhere {
            None
        } else {
            Some(entity.origin)
        };
        let mut event = SoundEvent::new(entity.message.clone())
            .at_opt(position)
            .looping(looping)
            .volume(entity.volume * ambient_volume_scale(&entity.message))
            .reason("world.ambient");
        if entity.radius > 0.0 {
            event = event.max_distance(entity.radius);
        }
        if let Some(pitch) = entity.pitch {
            event = event.pitch(pitch);
        }
        if sound_is_music(&entity.message) {
            event = event.channel(SoundChannel::Static);
        }
        // Restarting/re-triggering an ambient_generic must not leave the
        // previous voice untracked and overlapping.
        if let Some(old) = self.ambient_voices.remove(key) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(old);
        }
        let voice = self.play_sound_event(&event);
        if let Some(id) = voice {
            self.ambient_voices.insert(key.to_string(), id);
        }
        voice
    }

    fn trigger_speaker_entity(&mut self, key: &str) -> Option<VoiceId> {
        let entity = self.sound_entities.get(key).cloned()?;
        if entity.classname == "ambient_generic" {
            return None;
        }
        let gender = entity
            .gender
            .unwrap_or_else(|| CitizenGender::from_seed(entity.id.0.into()));
        let reason = if entity.classname == "scripted_sentence" {
            "world.scripted_sentence"
        } else {
            "world.speaker"
        };
        let mut chosen: Option<String> = None;
        let mut direct_waves: Option<Vec<String>> = None;
        // Response rules own speaker concepts (`train_speaker`, nags, ...):
        // resolve `speak`/`sentence` entries to soundscripts or simple
        // `sentences.txt` waves. Scene-only rules fall through to the legacy
        // candidate path below (VCD scene playback is not in this slice).
        if !entity.concept.is_empty() {
            let mut criteria = CriteriaSet::new();
            for (context_key, context_value) in &entity.context {
                criteria.set(context_key, context_value.clone());
            }
            criteria.set("classname", entity.classname.clone());
            criteria.set("name", entity.name.clone());
            criteria.set("concept", entity.concept.clone());
            if !entity.rulescript.is_empty() {
                criteria.set("rulescript", entity.rulescript.clone());
            }
            let plan = if let Some(library) = self.library.as_ref() {
                let script = library.talker();
                match self.talker_runtime.resolve(script, &criteria) {
                    Some(selection) => match selection.kind {
                        TalkerLineKind::Speak(target) => Some((target, None)),
                        TalkerLineKind::Sentence(target) => {
                            let waves = library.sentences().resolve(&target);
                            Some((target, waves))
                        }
                        TalkerLineKind::Scene(_)
                        | TalkerLineKind::Print(_)
                        | TalkerLineKind::Response(_) => None,
                    },
                    None => None,
                }
            } else {
                None
            };
            if let Some((target, waves)) = plan {
                chosen = Some(target);
                direct_waves = waves;
            }
        }
        if chosen.is_none() {
            let candidates = speaker_sound_candidates(&entity);
            if candidates.is_empty() {
                return None;
            }
            let chosen_candidate = candidates
                .iter()
                .copied()
                .find(|name| {
                    gman_alias_wave(name).is_some()
                        || self.library.as_ref().is_some_and(|library| {
                            library.resolve(name).is_some()
                                || library.sentences().resolve(name).is_some()
                        })
                })
                .unwrap_or(candidates[0]);
            if let Some(library) = self.library.as_ref() {
                if gman_alias_wave(chosen_candidate).is_none()
                    && library.resolve(chosen_candidate).is_none()
                {
                    direct_waves = library.sentences().resolve(chosen_candidate);
                }
            }
            chosen = Some(chosen_candidate.to_string());
        }
        let chosen = chosen?;
        if let Some(old) = self.speaker_voices.remove(key) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(old);
        }
        let voice = if let Some(waves) = direct_waves {
            let mut resolved =
                ResolvedSound::from_wave(&chosen, waves.first().cloned().unwrap_or_default());
            resolved.waves = waves;
            self.play_resolved(
                resolved,
                Some(entity.origin),
                entity.volume,
                false,
                Some(SoundChannel::Voice),
                entity.pitch,
                None,
                reason,
                gender,
                0.0,
            )
        } else {
            let mut event = SoundEvent::new(chosen)
                .at(entity.origin)
                .channel(SoundChannel::Voice)
                .volume(entity.volume)
                .gender(gender)
                .reason(reason);
            if let Some(pitch) = entity.pitch {
                event = event.pitch(pitch);
            }
            self.play_sound_event(&event)
        };
        if let Some(id) = voice {
            self.speaker_voices.insert(key.to_string(), id);
        }
        voice
    }

    fn stop_entity_sound(&mut self, key: &str) {
        if let Some(id) = self.ambient_voices.remove(key) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(id);
        }
    }

    fn stop_speaker_entity(&mut self, key: &str) {
        if let Some(id) = self.speaker_voices.remove(key) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(id);
        }
    }

    fn handle_sound_entity_input(&mut self, key: &str, input: &str, param: &str) {
        let Some(classname) = self
            .sound_entities
            .get(key)
            .map(|entity| entity.classname.clone())
        else {
            return;
        };
        let input = input.trim().to_ascii_lowercase();
        if classname == "ambient_generic" {
            self.handle_ambient_generic_input(key, &input, param);
        } else {
            self.handle_speaker_entity_input(key, &input, param);
        }
    }

    fn handle_ambient_generic_input(&mut self, key: &str, input: &str, param: &str) {
        match input {
            "volume" => {
                let Some(value) = parse_input_f32(param) else {
                    return;
                };
                let volume = value.clamp(0.0, 1.0);
                let Some(message) = self.sound_entities.get_mut(key).map(|entity| {
                    entity.volume = volume;
                    entity.message.clone()
                }) else {
                    return;
                };
                let Some(id) = self.ambient_voices.get(key).copied() else {
                    return;
                };
                let target = volume * ambient_volume_scale(&message);
                let active = {
                    let mut mixer = self
                        .mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    mixer.fade_voice(id, target, AMBIENT_VOLUME_RAMP_SECS)
                };
                if !active {
                    self.ambient_voices.remove(key);
                }
            }
            "pitch" => {
                let Some(value) = parse_input_f32(param) else {
                    return;
                };
                let ratio = (value / 100.0).clamp(0.01, 4.0);
                if let Some(entity) = self.sound_entities.get_mut(key) {
                    entity.pitch = Some(ratio);
                }
                if let Some(id) = self.ambient_voices.get(key).copied() {
                    let active = {
                        let mut mixer = self
                            .mixer
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        mixer.set_voice_pitch(id, ratio)
                    };
                    if !active {
                        self.ambient_voices.remove(key);
                    }
                }
            }
            "fadeout" => {
                let duration = parse_input_f32(param)
                    .filter(|value| *value > 0.0)
                    .unwrap_or(AMBIENT_DEFAULT_FADE_SECS)
                    .clamp(0.01, 30.0);
                if let Some(id) = self.ambient_voices.remove(key) {
                    self.mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .fade_voice_and_stop(id, 0.0, duration);
                }
            }
            "fadein" => {
                let duration = parse_input_f32(param)
                    .filter(|value| *value > 0.0)
                    .unwrap_or(AMBIENT_DEFAULT_FADE_SECS)
                    .clamp(0.01, 30.0);
                let target_gain = self
                    .sound_entities
                    .get(key)
                    .map(|entity| entity.volume * ambient_volume_scale(&entity.message))
                    .unwrap_or(1.0)
                    .max(0.0);
                if let Some(id) = self.ambient_voices.get(key).copied() {
                    let active = {
                        let mut mixer = self
                            .mixer
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        if mixer.voice_active(id) {
                            // FadeIn always ramps from silence to the stored
                            // ambient volume (smooth music/ambient restarts).
                            mixer.set_voice_gain(id, 0.0001);
                            mixer.fade_voice(id, target_gain, duration)
                        } else {
                            false
                        }
                    };
                    if active {
                        return;
                    }
                    self.ambient_voices.remove(key);
                }
                if let Some(id) = self.trigger_sound_entity(key) {
                    let mut mixer = self
                        .mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let target = mixer.voice_gain(id).unwrap_or(target_gain);
                    mixer.set_voice_gain(id, 0.0001);
                    mixer.fade_voice(id, target, duration);
                }
            }
            "togglesound" | "toggle" => {
                let active = self.ambient_voices.get(key).copied().is_some_and(|id| {
                    self.mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .voice_active(id)
                });
                if active {
                    self.stop_entity_sound(key);
                } else {
                    let _ = self.trigger_sound_entity(key);
                }
            }
            "playsound" | "startsound" | "play" | "trigger" | "enable" => {
                let _ = self.trigger_sound_entity(key);
            }
            "stopsound" | "stop" | "kill" => {
                self.stop_entity_sound(key);
            }
            _ => {}
        }
    }

    fn handle_speaker_entity_input(&mut self, key: &str, input: &str, param: &str) {
        // Source response-rule context inputs shared by speaker entities.
        match input {
            "addcontext" => {
                if let Some((context_key, context_value)) = param.split_once(':') {
                    let context_key = context_key.trim().to_ascii_lowercase();
                    let context_value = context_value.trim();
                    if !context_key.is_empty() && !context_value.is_empty() {
                        if let Some(entity) = self.sound_entities.get_mut(key) {
                            if let Some(entry) = entity
                                .context
                                .iter_mut()
                                .find(|(existing, _)| existing == &context_key)
                            {
                                entry.1 = context_value.to_string();
                            } else {
                                entity
                                    .context
                                    .push((context_key, context_value.to_string()));
                            }
                        }
                    }
                }
                return;
            }
            "removecontext" => {
                let context_key = param
                    .split(':')
                    .next()
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if !context_key.is_empty() {
                    if let Some(entity) = self.sound_entities.get_mut(key) {
                        entity
                            .context
                            .retain(|(existing, _)| existing != &context_key);
                    }
                }
                return;
            }
            "clearcontext" => {
                if let Some(entity) = self.sound_entities.get_mut(key) {
                    entity.context.clear();
                }
                return;
            }
            "dispatchresponse" => {
                let concept = param.trim();
                if !concept.is_empty() {
                    if let Some(entity) = self.sound_entities.get_mut(key) {
                        entity.concept = concept.to_string();
                    }
                    let _ = self.trigger_speaker_entity(key);
                }
                return;
            }
            _ => {}
        }
        match input {
            "togglesound" | "toggle" => {
                let active = self.speaker_voices.get(key).copied().is_some_and(|id| {
                    self.mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .voice_active(id)
                });
                if active {
                    self.stop_speaker_entity(key);
                } else {
                    let _ = self.trigger_speaker_entity(key);
                }
            }
            "volume" => {
                let Some(value) = parse_input_f32(param) else {
                    return;
                };
                let volume = value.clamp(0.0, 1.0);
                if let Some(entity) = self.sound_entities.get_mut(key) {
                    entity.volume = volume;
                }
                if let Some(id) = self.speaker_voices.get(key).copied() {
                    let active = {
                        let mut mixer = self
                            .mixer
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        mixer.fade_voice(id, volume, AMBIENT_VOLUME_RAMP_SECS)
                    };
                    if !active {
                        self.speaker_voices.remove(key);
                    }
                }
            }
            "pitch" => {
                let Some(value) = parse_input_f32(param) else {
                    return;
                };
                let ratio = (value / 100.0).clamp(0.01, 4.0);
                if let Some(entity) = self.sound_entities.get_mut(key) {
                    entity.pitch = Some(ratio);
                }
                if let Some(id) = self.speaker_voices.get(key).copied() {
                    let active = {
                        let mut mixer = self
                            .mixer
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        mixer.set_voice_pitch(id, ratio)
                    };
                    if !active {
                        self.speaker_voices.remove(key);
                    }
                }
            }
            "turnoff" | "disable" | "stop" | "stopsound" | "cancelsequence" | "cancel" | "kill"
            | "stopspeakersound" | "stopspakersound" => {
                self.stop_speaker_entity(key);
            }
            "turnon" | "enable" | "start" | "playsound" | "startsound" | "play" | "speak"
            | "beginsequence" | "trigger" | "startspakersound" | "startspeakersound" => {
                let _ = self.trigger_speaker_entity(key);
            }
            _ => {}
        }
    }

    fn play_world_sound(
        &mut self,
        name: &str,
        position: Option<Vec3>,
        reason: &'static str,
        volume: f32,
    ) -> Option<VoiceId> {
        self.play_world_sound_for(name, position, reason, volume, CitizenGender::Male)
    }

    fn play_world_sound_for(
        &mut self,
        name: &str,
        position: Option<Vec3>,
        reason: &'static str,
        volume: f32,
        gender: CitizenGender,
    ) -> Option<VoiceId> {
        self.play_sound_event(
            &SoundEvent::new(name)
                .at_opt(position)
                .volume(volume)
                .gender(gender)
                .reason(reason),
        )
    }

    fn play_item_sound(&mut self, classname: &str, origin: Vec3, reason: &'static str) {
        let sound = if classname.contains("healthcharger") {
            "WallHealth.Start"
        } else if classname.contains("suitcharger") {
            "SuitRecharge.Start"
        } else if classname.contains("battery") {
            "ItemBattery.Touch"
        } else if classname.contains("healthkit") || classname.contains("healthvial") {
            "HealthKit.Touch"
        } else {
            "HL2Player.PickupWeapon"
        };
        self.play_world_sound(sound, Some(origin), reason, 1.0);
    }

    fn handle_combat_event(&mut self, event: CombatEvent, catalog: &WeaponCatalog) {
        match event {
            CombatEvent::Fired {
                weapon,
                secondary,
                origin,
                ..
            } => {
                let key = match weapon {
                    WeaponId::Crowbar => "single_shot",
                    WeaponId::Smg1 | WeaponId::Shotgun if secondary => "double_shot",
                    _ => "single_shot",
                };
                let name = weapon_sound_name(catalog, weapon, key);
                self.play_sound_event(&SoundEvent::new(name).at(origin).reason("combat.fire"));
            }
            CombatEvent::DryFire { weapon } => {
                let name = weapon_sound_name(catalog, weapon, "empty");
                self.play_sound_event(&SoundEvent::new(name).reason("combat.dry_fire"));
            }
            CombatEvent::Impact {
                weapon,
                point,
                surface,
                ..
            } => {
                if weapon == WeaponId::Crowbar {
                    let name = weapon_sound_name(catalog, weapon, "melee_hit_world");
                    self.play_sound_event(
                        &SoundEvent::new(name)
                            .at(point)
                            .reason("combat.impact.crowbar"),
                    );
                } else {
                    let name = match surface {
                        SurfaceKind::Brush => "Concrete.BulletImpact",
                        SurfaceKind::Terrain => "Dirt.BulletImpact",
                        SurfaceKind::Prop(_) | SurfaceKind::Unknown => "Default.BulletImpact",
                    };
                    self.play_sound_event(&SoundEvent::new(name).at(point).reason("combat.impact"));
                }
            }
            CombatEvent::TargetHit {
                weapon,
                point,
                explosive,
                ..
            } => {
                if explosive {
                    return;
                }
                let name = if weapon == WeaponId::Crowbar {
                    weapon_sound_name(catalog, weapon, "melee_hit")
                } else {
                    "Flesh.BulletImpact".to_string()
                };
                self.play_sound_event(&SoundEvent::new(name).at(point).reason("combat.target_hit"));
            }
            CombatEvent::ReloadStarted {
                weapon,
                shell_style,
            } => {
                if !shell_style {
                    let name = weapon_sound_name(catalog, weapon, "reload");
                    self.play_sound_event(&SoundEvent::new(name).reason("combat.reload"));
                }
            }
            CombatEvent::ShellInserted { weapon, .. } => {
                if weapon == WeaponId::Shotgun {
                    let name = weapon_sound_name(catalog, weapon, "reload");
                    self.play_sound_event(
                        &SoundEvent::new(name)
                            .volume(0.8)
                            .reason("combat.shell_insert"),
                    );
                }
            }
            CombatEvent::Reloaded { .. } | CombatEvent::ReloadCancelled { .. } => {}
            CombatEvent::Holstering { .. } => {
                self.play_world_sound("common/wpn_moveselect.wav", None, "combat.holster", 0.8);
            }
            CombatEvent::WeaponSwitched { .. } => {}
            CombatEvent::WeaponDrawn { weapon } => {
                let name = weapon_sound_name_opt(catalog, weapon, "special1")
                    .unwrap_or_else(|| "common/wpn_select.wav".to_string());
                self.play_sound_event(&SoundEvent::new(name).reason("combat.draw"));
            }
            CombatEvent::WeaponGiven { .. } => {
                self.play_sound_event(
                    &SoundEvent::new("HL2Player.PickupWeapon").reason("combat.weapon_given"),
                );
            }
            CombatEvent::AmmoGiven { .. } => {
                self.play_sound_event(
                    &SoundEvent::new("HL2Player.PickupWeapon")
                        .volume(0.6)
                        .reason("combat.ammo_given"),
                );
            }
            CombatEvent::GrenadeThrown { position, .. } => {
                self.play_sound_event(
                    &SoundEvent::new("weapons/slam/throw.wav")
                        .at(position)
                        .volume(0.7)
                        .reason("combat.grenade_throw"),
                );
            }
            CombatEvent::GrenadeBounced { position, .. } => {
                // `BaseGrenade.BounceSound` references an unshipped cut wave
                // (`weapons/slam/bounce1.wav`); use the shipped hard-metal
                // grenade impact script instead.
                self.play_sound_event(
                    &SoundEvent::new("Grenade.ImpactHard")
                        .at(position)
                        .volume(0.8)
                        .reason("combat.grenade_bounce"),
                );
            }
            CombatEvent::GrenadeExploded { position, .. } => {
                self.play_explosion_sounds(position);
            }
            CombatEvent::PlayerDamaged { killed, .. } => {
                if !killed {
                    self.play_sound_event(
                        &SoundEvent::new("player/pl_pain5.wav")
                            .volume(0.7)
                            .reason("combat.player_hurt"),
                    );
                }
            }
            CombatEvent::PlayerDied => {
                self.play_sound_event(
                    &SoundEvent::new("Player.Death").reason("combat.player_death"),
                );
            }
            CombatEvent::PlayerRespawned => {
                self.play_sound_event(
                    &SoundEvent::new("items/suitchargeok1.wav")
                        .volume(0.6)
                        .reason("combat.respawn"),
                );
            }
            CombatEvent::FlashlightToggled { on } => {
                let name = if on {
                    "HL2Player.FlashLightOn"
                } else {
                    "HL2Player.FlashLightOff"
                };
                self.play_sound_event(&SoundEvent::new(name).reason(if on {
                    "suit.flashlight_on"
                } else {
                    "suit.flashlight_off"
                }));
            }
            CombatEvent::SprintStarted => {
                self.play_sound_event(
                    &SoundEvent::new("HL2Player.SprintStart").reason("suit.sprint_start"),
                );
            }
            CombatEvent::SprintDenied => {
                self.play_sound_event(
                    &SoundEvent::new("HL2Player.SprintNoPower").reason("suit.sprint_denied"),
                );
            }
            CombatEvent::UnderwaterEntered => {
                self.play_sound_event(
                    &SoundEvent::new("Player.AmbientUnderWater").reason("suit.underwater_enter"),
                );
            }
            CombatEvent::BreatherDepleted => {
                self.play_sound_event(
                    &SoundEvent::new("Player.DrownStart").reason("suit.breather_depleted"),
                );
            }
            CombatEvent::ProjectileFired { .. }
            | CombatEvent::ScopeToggled { .. }
            | CombatEvent::PhysicsGunPulse { .. }
            | CombatEvent::UnderwaterLeft => {}
        }
    }

    fn play_explosion_sounds(&mut self, position: Vec3) {
        self.play_sound_event(
            &SoundEvent::new("explode_1")
                .at(position)
                .reason("combat.explosion"),
        );
        self.play_sound_event(
            &SoundEvent::new("BaseGrenade.Explode")
                .at(position)
                .volume(0.8)
                .reason("combat.explosion_debris"),
        );
    }

    #[allow(dead_code)] // direct/test hook; update() feeds event-batch dedup hints
    fn handle_gameplay_event(&mut self, event: &GameplayEvent, gameplay: &Gameplay) {
        self.handle_gameplay_event_inner(event, gameplay, None);
    }

    fn handle_gameplay_event_inner(
        &mut self,
        event: &GameplayEvent,
        gameplay: &Gameplay,
        dedicated_moments: Option<&HashSet<(EntityId, NpcVoiceMoment)>>,
    ) {
        match event {
            GameplayEvent::EntityOutput {
                caller,
                output,
                target,
                input,
                param,
                ..
            } => {
                self.handle_entity_output(*caller, output, target, input, param, gameplay);
            }
            GameplayEvent::PlayerHurt { health_after, .. } => {
                if *health_after <= 0.0 {
                    self.play_sound_event(
                        &SoundEvent::new("Player.Death").reason("gameplay.player_death"),
                    );
                } else {
                    self.play_sound_event(
                        &SoundEvent::new("player/pl_pain5.wav")
                            .volume(0.6)
                            .reason("gameplay.player_hurt"),
                    );
                }
            }
            GameplayEvent::NpcAttack { npc, kind, .. } => {
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                let fallback = npc_attack_sound(info.class, *kind);
                let name = if info.class == NpcClass::Citizen {
                    let seed = self.next_u32();
                    npc_voice_sound_with_seed(info.class, NpcVoiceMoment::Attack, seed, fallback)
                } else {
                    fallback
                };
                self.play_world_sound_for(
                    name,
                    Some(info.position),
                    "gameplay.npc_attack",
                    1.0,
                    info.gender,
                );
                self.record_npc_voice(*npc, NpcVoiceMoment::Attack);
            }
            GameplayEvent::NpcDamaged { npc, health, .. } => {
                self.record_npc_voice(*npc, NpcVoiceMoment::Pain);
                if *health <= 0.0 {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                let name = self.npc_voice_for(info.class, NpcVoiceMoment::Pain, "Zombie.Pain");
                self.play_world_sound_for(
                    name,
                    Some(info.position),
                    "gameplay.npc_pain",
                    1.0,
                    info.gender,
                );
            }
            GameplayEvent::NpcDied {
                npc,
                class,
                position,
                ..
            } => {
                self.record_npc_voice(*npc, NpcVoiceMoment::Death);
                let Some(class) = npc_class_from_label(class) else {
                    return;
                };
                let gender = npc_info(gameplay, *npc)
                    .map(|info| info.gender)
                    .unwrap_or_else(|| CitizenGender::from_seed(npc.0.into()));
                let seed = self.next_u32();
                let name =
                    npc_voice_sound_with_seed(class, NpcVoiceMoment::Death, seed, "Zombie.Die");
                let pos = Vec3::from_array(*position) + Vec3::Z * 30.0;
                self.play_world_sound_for(name, Some(pos), "gameplay.npc_death", 1.0, gender);
            }
            GameplayEvent::NpcState { npc, state, .. } => {
                if !state.eq_ignore_ascii_case("alert") {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                if !self.npc_voice_claim(*npc, NpcVoiceMoment::Alert) {
                    return;
                }
                let name = self.npc_voice_for(info.class, NpcVoiceMoment::Alert, "Zombie.Alert");
                self.play_world_sound_for(
                    name,
                    Some(info.position),
                    "gameplay.npc_alert",
                    1.0,
                    info.gender,
                );
            }
            GameplayEvent::Voice { npc, concept, .. } => {
                let Some(moment) = npc_voice_moment_from_concept(concept) else {
                    return;
                };
                if dedicated_moments.is_some_and(|hints| hints.contains(&(*npc, moment))) {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                let seed = self.next_u32();
                let Some(name) = (if info.class == NpcClass::Citizen {
                    citizen_voice_variant(moment, seed)
                } else {
                    npc_voice_concept_sound(info.class, moment)
                }) else {
                    return;
                };
                if !self.npc_voice_claim(*npc, moment) {
                    return;
                }
                self.play_world_sound_for(
                    name,
                    Some(info.position),
                    "gameplay.npc_voice",
                    1.0,
                    info.gender,
                );
            }
            GameplayEvent::ExplosiveIgnited { position, .. } => {
                let pos = Vec3::from_array(*position);
                self.play_world_sound(
                    "ambient/fire/ignite.wav",
                    Some(pos),
                    "explosive.ignite",
                    0.9,
                );
                self.play_world_sound(
                    "ambient/fire/fire_small_loop2.wav",
                    Some(pos),
                    "explosive.burning",
                    0.55,
                );
            }
            GameplayEvent::ExplosiveBurning { position } => {
                self.play_world_sound(
                    "ambient/fire/fire_small_loop2.wav",
                    Some(Vec3::from_array(*position)),
                    "explosive.burning",
                    0.5,
                );
            }
            GameplayEvent::Explosion { position, .. } => {
                self.play_explosion_sounds(Vec3::from_array(*position));
            }
            GameplayEvent::ChangeLevel { .. }
            | GameplayEvent::PlayerInput { .. }
            | GameplayEvent::NpcInput { .. }
            | GameplayEvent::Interact { .. }
            | GameplayEvent::BreakableBroken { .. }
            | GameplayEvent::Story { .. } => {}
        }
    }

    fn handle_entity_output(
        &mut self,
        caller: EntityId,
        output: &str,
        target: &str,
        input: &str,
        param: &str,
        gameplay: &Gameplay,
    ) {
        let target_lower = target.trim().to_ascii_lowercase();
        let input_lower = input.trim().to_ascii_lowercase();
        let output_lower = output.trim().to_ascii_lowercase();

        // Choreographed G-Man scenes start (e.g. d1_canals_06/12):
        // `relay.Trigger -> choreo_gman_overwatch_1.Start`.
        if input_lower == "start" {
            if let Some(pos) = self.choreo_gman.get(&target_lower).copied() {
                let alias = gman_cycle_alias(self.gman_line_index);
                self.gman_line_index = self.gman_line_index.wrapping_add(1);
                let played = self.play_voice(alias, Some(pos));
                eprintln!(
                    "[audio] gameplay.gman_choreo: {} -> {alias} (played={played})",
                    target.trim()
                );
                return;
            }
        }

        // Sound entity targeted by an input: ambient_generic playback/fade/
        // volume ramps or speaker / scripted_sentence voice routing.
        if self.sound_entities.contains_key(&target_lower) {
            self.handle_sound_entity_input(&target_lower, &input_lower, param);
            return;
        }

        // Outputs targeting a breakable/prop destroy input.
        if input_lower.contains("break") || input_lower.contains("explode") {
            let ids = gameplay.entities().find_by_name(target.trim());
            for id in ids {
                if let Some(entity) = gameplay.entities().entity(id) {
                    let class = entity.classname.as_str();
                    if class.contains("breakable")
                        || class.starts_with("prop_physics")
                        || class == "func_physbox"
                    {
                        let material = entity
                            .key_str("material")
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        let sound = break_sound_for_material(&material);
                        let origin = entity.origin;
                        self.play_world_sound(sound, Some(origin), "world.break", 1.0);
                    }
                }
            }
        }

        let Some(entity) = gameplay.entities().entity(caller) else {
            return;
        };
        let class = entity.classname.as_str();
        let origin = entity.origin;
        match class {
            "func_door" | "func_door_rotating" | "prop_door_rotating" => {
                if output_lower == "onlockeduse" {
                    let sound = entity
                        .key_str("locked_sound")
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .unwrap_or("Door.Locked2");
                    self.play_world_sound(sound, Some(origin), "world.door_locked", 1.0);
                }
            }
            "func_button" | "func_rot_button" | "momentary_rot_button" => {
                if output_lower == "onlockeduse" {
                    self.play_world_sound(
                        "buttons/combine_button_locked.wav",
                        Some(origin),
                        "world.button_locked",
                        0.8,
                    );
                }
            }
            _ if class.starts_with("item_")
                && (output_lower.contains("pickup")
                    || output_lower.contains("trigger")
                    || output_lower.contains("break")) =>
            {
                self.play_item_sound(class, origin, "world.item_pickup");
            }
            _ if (class.contains("breakable")
                || class.starts_with("prop_physics")
                || class == "func_physbox")
                && (output_lower.contains("break") || output_lower.contains("destroy")) =>
            {
                let material = entity
                    .key_str("material")
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let sound = break_sound_for_material(&material);
                self.play_world_sound(sound, Some(origin), "world.break", 1.0);
            }
            _ => {}
        }
    }

    fn poll_movers(&mut self, gameplay: &Gameplay) {
        let snapshots = gameplay.entities().snapshots();
        for snapshot in snapshots {
            let Some(track) = track_from_snapshot(&snapshot) else {
                continue;
            };
            let old = self.mover_states.insert(snapshot.id, track);
            let Some(old) = old else {
                continue;
            };
            if old == track {
                continue;
            }
            if let Some(new_door) = track.door_state {
                let old_door = old.door_state;
                let started_moving = matches!(new_door, DoorState::Opening | DoorState::Closing)
                    && old_door != Some(new_door);
                let arrived = matches!(new_door, DoorState::Open | DoorState::Closed)
                    && matches!(
                        old_door,
                        Some(DoorState::Opening) | Some(DoorState::Closing)
                    );
                if started_moving {
                    let entity = gameplay.entities().entity(snapshot.id);
                    let sound = entity
                        .and_then(|e| e.key_str("noise1"))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| "DoorSound.DefaultMove".to_string());
                    self.play_world_sound(&sound, Some(snapshot.origin), "world.door_move", 1.0);
                } else if arrived {
                    let entity = gameplay.entities().entity(snapshot.id);
                    let noise = entity
                        .and_then(|e| e.key_str("noise2"))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    match noise {
                        Some(sound) => {
                            self.play_world_sound(
                                &sound,
                                Some(snapshot.origin),
                                "world.door_arrive",
                                1.0,
                            );
                        }
                        None => {
                            self.play_world_sound(
                                "doors/default_stop.wav",
                                Some(snapshot.origin),
                                "world.door_arrive",
                                0.6,
                            );
                        }
                    }
                }
            } else if track.pressing && !old.pressing {
                let entity = gameplay.entities().entity(snapshot.id);
                let message = entity
                    .and_then(|e| e.key_str("message"))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let sound = message.unwrap_or_else(|| {
                    let index = entity.and_then(|e| e.key_i64("sounds")).unwrap_or(1).max(1);
                    format!("Buttons.snd{index}")
                });
                self.play_world_sound(&sound, Some(snapshot.origin), "world.button", 1.0);
            }
        }
    }

    fn update_soundscape(&mut self, listener: Listener, _gameplay: &Gameplay) {
        if self.library.is_none() || self.soundscape_entities.is_empty() {
            return;
        }
        let mut best: Option<(EntityId, String, f32, [Option<Vec3>; 4])> = None;
        for entity in &self.soundscape_entities {
            let radius = if entity.radius > 1.0 {
                entity.radius
            } else {
                512.0
            };
            let distance = (entity.origin - listener.position).length();
            if distance <= radius && best.as_ref().is_none_or(|(_, _, d, _)| distance < *d) {
                best = Some((entity.id, entity.name.clone(), distance, entity.positions));
            }
        }
        let new_id = best.as_ref().map(|(id, _, _, _)| *id);
        if new_id == self.active_soundscape {
            return;
        }
        let had_active = self.active_soundscape.is_some();
        if !self.soundscape_loops.is_empty() {
            let mut mixer = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for id in self.soundscape_loops.drain(..) {
                mixer.fade_voice_and_stop(id, 0.0, SOUNDSCAPE_FADE_SECS);
            }
        }
        self.active_soundscape = new_id;
        let (preset, wet_volume, loops, oneshots, positions, name) = match best {
            Some((_, name, _, positions)) => {
                let resolved = self
                    .library
                    .as_ref()
                    .map(|lib| lib.soundscapes().resolve(&name))
                    .unwrap_or_default();
                let preset = soundscape_dsp_preset(resolved.dsp);
                let wet_volume = if resolved.dsp_volume.is_finite() {
                    resolved.dsp_volume.clamp(0.0, 2.0)
                } else {
                    1.0
                };
                (
                    preset,
                    wet_volume,
                    resolved.loops,
                    resolved.oneshots,
                    positions,
                    Some(name),
                )
            }
            None => (DspPreset::Off, 1.0, Vec::new(), Vec::new(), [None; 4], None),
        };
        self.soundscape_positions = positions;
        let seed = self.next_u32();
        self.soundscape_one_shots.reset(&oneshots, seed);
        {
            let mut mixer = self
                .mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            mixer.set_dsp_preset_with_volume(preset, wet_volume, SOUNDSCAPE_DSP_FADE_SECS);
        }
        let Some(name) = name else {
            if had_active {
                eprintln!("[audio] soundscape: none (dsp off)");
            }
            return;
        };
        let total_layers = loops.len();
        let oneshot_layers = oneshots.len();
        if loops.is_empty() {
            eprintln!(
                "[audio] soundscape: {name} dsp={} dsp_volume={wet_volume:.2} (0/0 loops playing, {oneshot_layers} random layers)",
                preset.label()
            );
            return;
        }
        let crossfade_in = had_active;
        let mut started = 0usize;
        for looping in loops {
            let target_gain = soundscape_layer_gain(&looping);
            if !target_gain.is_finite() || target_gain <= 0.0 {
                continue;
            }
            let selector = if looping.position_mode == SoundscapePosition::Random {
                Some(self.next_u32())
            } else {
                None
            };
            let position = soundscape_resolve_position(
                looping.position_mode,
                &self.soundscape_positions,
                selector,
            );
            let max_distance = position.is_some().then(|| {
                soundscape_spatial_max_distance(looping.sound_level_db, looping.attenuation)
            });
            let resolved = ResolvedSound::from_wave("soundscape", looping.wave.clone());
            let voice = self.play_resolved(
                resolved,
                position,
                target_gain,
                true,
                Some(SoundChannel::Static),
                Some(looping.pitch / 100.0),
                max_distance,
                "ambient.soundscape",
                CitizenGender::Male,
                0.0,
            );
            if let Some(id) = voice {
                if crossfade_in {
                    let mut mixer = self
                        .mixer
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    mixer.set_voice_gain(id, 0.0001);
                    mixer.fade_voice(id, target_gain, SOUNDSCAPE_FADE_SECS);
                }
                self.soundscape_loops.push(id);
                started += 1;
            }
        }
        eprintln!(
            "[audio] soundscape: {name} dsp={} dsp_volume={wet_volume:.2} ({started}/{total_layers} loops playing, {oneshot_layers} random layers)",
            preset.label()
        );
    }

    fn tick_soundscape_one_shots(&mut self, dt: f32, _listener: Listener) {
        if self.library.is_none() || self.active_soundscape.is_none() {
            return;
        }
        let events = self.soundscape_one_shots.update(dt);
        for event in events {
            let selector = if event.position == SoundscapePosition::Random {
                Some(self.next_u32())
            } else {
                None
            };
            let position =
                soundscape_resolve_position(event.position, &self.soundscape_positions, selector);
            let volume = (event.volume
                * soundscape_attenuation_gain(event.attenuation)
                * SOUNDSCAPE_BED_GAIN)
                .max(0.0);
            if !volume.is_finite() || volume <= 0.0 {
                continue;
            }
            let max_distance = position
                .is_some()
                .then(|| soundscape_spatial_max_distance(event.sound_level_db, event.attenuation));
            let resolved = ResolvedSound::from_wave(&event.wave, event.wave.clone());
            let _ = self.play_resolved(
                resolved,
                position,
                volume,
                false,
                Some(SoundChannel::Static),
                Some(event.pitch),
                max_distance,
                "ambient.soundscape_random",
                CitizenGender::Male,
                0.0,
            );
        }
    }

    fn update_gman(&mut self, listener: Listener) {
        let mut trigger: Option<(usize, Vec3)> = None;
        for (index, watcher) in self.gman_watchers.iter().enumerate() {
            let distance = (watcher.origin - listener.position).length();
            if distance < 650.0 && self.map_time - watcher.last_time > 30.0 {
                trigger = Some((index, watcher.origin));
                break;
            }
        }
        let Some((index, origin)) = trigger else {
            return;
        };
        self.gman_watchers[index].last_time = self.map_time;
        let alias = gman_cycle_alias(self.gman_line_index);
        self.gman_line_index = self.gman_line_index.wrapping_add(1);
        let played = self.play_voice(alias, Some(origin));
        eprintln!(
            "[audio] gman sighting at ({:.0},{:.0},{:.0}): {alias} (played={played})",
            origin.x, origin.y, origin.z
        );
    }
}

fn track_from_snapshot(snapshot: &EntitySnapshot) -> Option<MoverTrack> {
    let mover = snapshot.mover.as_ref()?;
    Some(MoverTrack {
        door_state: mover.door_state,
        pressing: mover.pressing,
        moving: mover.moving,
    })
}

struct NpcInfo {
    class: NpcClass,
    position: Vec3,
    gender: CitizenGender,
}

fn npc_info(gameplay: &Gameplay, id: EntityId) -> Option<NpcInfo> {
    gameplay.npc_world().npc(id).map(|npc| NpcInfo {
        class: npc.class,
        position: npc.position + Vec3::Z * 40.0,
        gender: gender_from_model(&npc.model, npc.id.0.into()),
    })
}

fn gender_from_model(model: &str, fallback_seed: u64) -> CitizenGender {
    let lower = model.to_ascii_lowercase();
    if lower.contains("female") {
        CitizenGender::Female
    } else if lower.contains("male") {
        CitizenGender::Male
    } else {
        CitizenGender::from_seed(fallback_seed)
    }
}

/// Seeded citizen response variation for Alert/Pain/Attack/Death.
fn citizen_voice_variant(moment: NpcVoiceMoment, seed: u32) -> Option<&'static str> {
    match moment {
        NpcVoiceMoment::Alert => {
            Some(CITIZEN_ALERT_SCRIPTS[(seed as usize) % CITIZEN_ALERT_SCRIPTS.len()])
        }
        NpcVoiceMoment::Attack => Some("npc_citizen.help01"),
        NpcVoiceMoment::Pain => {
            Some(CITIZEN_PAIN_SCRIPTS[(seed as usize) % CITIZEN_PAIN_SCRIPTS.len()])
        }
        NpcVoiceMoment::Death => Some("npc_citizen.die"),
        NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
    }
}

fn npc_voice_sound_with_seed(
    class: NpcClass,
    moment: NpcVoiceMoment,
    seed: u32,
    fallback: &'static str,
) -> &'static str {
    if class == NpcClass::Citizen {
        citizen_voice_variant(moment, seed).unwrap_or(fallback)
    } else {
        npc_voice_concept_sound(class, moment).unwrap_or(fallback)
    }
}

fn npc_class_from_label(label: &str) -> Option<NpcClass> {
    let label = label.trim().to_ascii_lowercase();
    match label.as_str() {
        "zombie" => Some(NpcClass::Zombie),
        "combine" => Some(NpcClass::Combine),
        "headcrab" => Some(NpcClass::Headcrab),
        "antlion" => Some(NpcClass::Antlion),
        other => NpcClass::from_classname(other)
            .or_else(|| NpcClass::from_classname(&format!("npc_{other}"))),
    }
}

fn npc_voice_moment_from_concept(concept: &str) -> Option<NpcVoiceMoment> {
    let trimmed = concept.trim();
    let suffix = trimmed
        .rsplit_once('.')
        .map_or(trimmed, |(_, suffix)| suffix)
        .to_ascii_lowercase();
    match suffix.as_str() {
        "alert" => Some(NpcVoiceMoment::Alert),
        "attack" => Some(NpcVoiceMoment::Attack),
        "pain" => Some(NpcVoiceMoment::Pain),
        "death" | "die" => Some(NpcVoiceMoment::Death),
        "deploy" => Some(NpcVoiceMoment::Deploy),
        "retract" | "retire" => Some(NpcVoiceMoment::Retract),
        _ => None,
    }
}

/// Map `engine-ai` voice concepts (`zombie.alert`, `turret.deploy`, ...) to
/// shipped HL2 soundscripts. Deploy/retract only exist for mechanical NPCs;
/// other classes return `None` for those moments instead of reusing alert.
fn npc_voice_concept_sound(class: NpcClass, moment: NpcVoiceMoment) -> Option<&'static str> {
    match class {
        NpcClass::Zombie | NpcClass::ZombieTorso => match moment {
            NpcVoiceMoment::Alert => Some("Zombie.Alert"),
            NpcVoiceMoment::Attack => Some("Zombie.Attack"),
            NpcVoiceMoment::Pain => Some("Zombie.Pain"),
            NpcVoiceMoment::Death => Some("Zombie.Die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::FastZombie => match moment {
            NpcVoiceMoment::Alert => Some("NPC_FastZombie.AlertNear"),
            NpcVoiceMoment::Attack => Some("NPC_FastZombie.Attack"),
            NpcVoiceMoment::Pain => Some("NPC_FastZombie.Pain"),
            NpcVoiceMoment::Death => Some("NPC_FastZombie.Die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::PoisonZombie => match moment {
            NpcVoiceMoment::Alert => Some("NPC_PoisonZombie.Alert"),
            NpcVoiceMoment::Attack => Some("NPC_PoisonZombie.Attack"),
            NpcVoiceMoment::Pain => Some("NPC_PoisonZombie.Pain"),
            NpcVoiceMoment::Death => Some("NPC_PoisonZombie.Die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::Combine | NpcClass::Metropolice => match moment {
            NpcVoiceMoment::Alert => Some("NPC_MetroPolice.Alert"),
            NpcVoiceMoment::Attack => Some("NPC_MetroPolice.Warn"),
            NpcVoiceMoment::Pain => Some("NPC_MetroPolice.Pain"),
            NpcVoiceMoment::Death => Some("NPC_MetroPolice.Die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::Headcrab => match moment {
            NpcVoiceMoment::Alert => Some("NPC_HeadCrab.Alert"),
            NpcVoiceMoment::Attack => Some("NPC_Headcrab.Attack"),
            NpcVoiceMoment::Pain => Some("NPC_HeadCrab.Pain"),
            NpcVoiceMoment::Death => Some("NPC_HeadCrab.Die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::Antlion => match moment {
            NpcVoiceMoment::Alert => Some("NPC_Antlion.Idle"),
            NpcVoiceMoment::Attack => Some("NPC_Antlion.MeleeAttack"),
            NpcVoiceMoment::Pain | NpcVoiceMoment::Death => Some("NPC_Antlion.Pain"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::Citizen => match moment {
            NpcVoiceMoment::Alert => Some("npc_citizen.startle01"),
            NpcVoiceMoment::Attack => Some("npc_citizen.help01"),
            NpcVoiceMoment::Pain => Some("npc_citizen.pain01"),
            NpcVoiceMoment::Death => Some("npc_citizen.die"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::Vortigaunt => match moment {
            NpcVoiceMoment::Alert => Some("npc_vortigaunt.vortigese02"),
            NpcVoiceMoment::Attack => Some("npc_vortigaunt.vortigese05"),
            NpcVoiceMoment::Pain => Some("npc_vortigaunt.vortigese03"),
            NpcVoiceMoment::Death => Some("npc_vortigaunt.vortigese07"),
            NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
        },
        NpcClass::TurretFloor => match moment {
            NpcVoiceMoment::Alert => Some("NPC_FloorTurret.Alert"),
            NpcVoiceMoment::Attack | NpcVoiceMoment::Pain => Some("NPC_FloorTurret.Ping"),
            NpcVoiceMoment::Death => Some("NPC_FloorTurret.Die"),
            NpcVoiceMoment::Deploy => Some("NPC_FloorTurret.Deploy"),
            NpcVoiceMoment::Retract => Some("NPC_FloorTurret.Retract"),
        },
        NpcClass::Manhack => match moment {
            NpcVoiceMoment::Alert => Some("NPC_Manhack.ChargeAnnounce"),
            NpcVoiceMoment::Attack => Some("NPC_Manhack.Slice"),
            NpcVoiceMoment::Pain => Some("NPC_Manhack.Stunned"),
            NpcVoiceMoment::Death => Some("NPC_Manhack.Die"),
            NpcVoiceMoment::Deploy => Some("NPC_Manhack.Unpack"),
            NpcVoiceMoment::Retract => Some("NPC_Manhack.ChargeEnd"),
        },
        NpcClass::Rollermine => match moment {
            NpcVoiceMoment::Alert | NpcVoiceMoment::Attack => Some("NPC_RollerMine.Taunt"),
            NpcVoiceMoment::Pain => Some("NPC_RollerMine.Hurt"),
            NpcVoiceMoment::Death => Some("NPC_RollerMine.ExplodeChirp"),
            NpcVoiceMoment::Deploy => Some("NPC_RollerMine.OpenSpikes"),
            NpcVoiceMoment::Retract => Some("NPC_RollerMine.CloseSpikes"),
        },
        NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Strider | NpcClass::Dropship => {
            match moment {
                NpcVoiceMoment::Alert => Some("NPC_MetroPolice.Alert"),
                NpcVoiceMoment::Attack => Some("NPC_MetroPolice.Warn"),
                NpcVoiceMoment::Pain => Some("NPC_MetroPolice.Pain"),
                NpcVoiceMoment::Death => Some("NPC_MetroPolice.Die"),
                NpcVoiceMoment::Deploy | NpcVoiceMoment::Retract => None,
            }
        }
    }
}

fn npc_attack_sound(class: NpcClass, kind: AttackKind) -> &'static str {
    match class {
        NpcClass::Zombie | NpcClass::ZombieTorso => "Zombie.AttackHit",
        NpcClass::FastZombie => "NPC_FastZombie.AttackHit",
        NpcClass::PoisonZombie => "NPC_PoisonZombie.Throw",
        NpcClass::Combine | NpcClass::Metropolice => match kind {
            AttackKind::Hitscan => "Weapon_SMG1.NPC_Single",
            AttackKind::Melee | AttackKind::Energy => "NPC_Combine.WeaponBash",
        },
        NpcClass::Headcrab => "NPC_HeadCrab.Bite",
        NpcClass::Antlion => "NPC_Antlion.MeleeAttackSingle",
        NpcClass::Vortigaunt => match kind {
            AttackKind::Energy => "NPC_Vortigaunt.ClawBeam",
            AttackKind::Melee | AttackKind::Hitscan => "NPC_Vortigaunt.Claw",
        },
        NpcClass::TurretFloor => "NPC_FloorTurret.Shoot",
        NpcClass::Manhack => "NPC_Manhack.Slice",
        NpcClass::Rollermine => "NPC_RollerMine.Shock",
        NpcClass::Citizen => "npc_citizen.startle01",
        NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Strider | NpcClass::Dropship => {
            "NPC_Combine.WeaponBash"
        }
    }
}

#[allow(dead_code)] // fixed baseline mapping covered by tests/diagnostics
fn npc_pain_sound(class: NpcClass) -> &'static str {
    npc_voice_concept_sound(class, NpcVoiceMoment::Pain).unwrap_or("Zombie.Pain")
}

#[allow(dead_code)] // fixed baseline mapping covered by tests/diagnostics
fn npc_die_sound(class: NpcClass) -> &'static str {
    npc_voice_concept_sound(class, NpcVoiceMoment::Death).unwrap_or("Zombie.Die")
}

#[allow(dead_code)] // fixed baseline mapping covered by tests/diagnostics
fn npc_alert_sound(class: NpcClass) -> &'static str {
    npc_voice_concept_sound(class, NpcVoiceMoment::Alert).unwrap_or("Zombie.Alert")
}

fn parse_input_f32(param: &str) -> Option<f32> {
    param
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
}

fn normalized_occlusion(occlusion: f32) -> f32 {
    if occlusion.is_finite() {
        occlusion.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn sound_is_music(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    lower.contains("music") || lower.contains("song")
}

fn soundscape_attenuation_gain(attenuation: f32) -> f32 {
    if attenuation.is_finite() && attenuation > 0.0 {
        (0.8 / attenuation).clamp(0.35, 1.0)
    } else {
        1.0
    }
}

fn soundscape_spatial_max_distance(sound_level_db: Option<f32>, attenuation: f32) -> f32 {
    if let Some(db) = sound_level_db.filter(|db| db.is_finite() && *db > 0.0) {
        sound_level_to_max_distance(db)
    } else if attenuation.is_finite() && attenuation > 0.0 {
        (1200.0 * 0.8 / attenuation).clamp(200.0, 24_000.0)
    } else {
        0.0
    }
}

fn soundscape_resolve_position(
    mode: SoundscapePosition,
    positions: &[Option<Vec3>; 4],
    selector: Option<u32>,
) -> Option<Vec3> {
    match mode {
        SoundscapePosition::Ambient => None,
        SoundscapePosition::Slot(slot) => positions.get(slot as usize).copied().flatten(),
        SoundscapePosition::Random => {
            let available: Vec<usize> = positions
                .iter()
                .enumerate()
                .filter_map(|(slot, origin)| origin.map(|_| slot))
                .collect();
            if available.is_empty() {
                return None;
            }
            let pick = selector.unwrap_or(0) as usize % available.len();
            positions[available[pick]]
        }
    }
}

fn speaker_sound_candidates(entity: &SoundEntity) -> Vec<&str> {
    let mut out = Vec::new();
    for value in [
        entity.sentence.as_str(),
        entity.message.as_str(),
        entity.concept.as_str(),
    ] {
        let value = value.trim();
        if !value.is_empty() && !out.contains(&value) {
            out.push(value);
        }
    }
    out
}

/// Map a soundscape `dsp` room id to an internal reverb preset approximation.
/// `None`/non-positive = off; out-of-range positive ids fall back to Generic.
fn soundscape_dsp_preset(dsp: Option<i32>) -> DspPreset {
    match dsp {
        Some(id) if id <= 0 => DspPreset::Off,
        Some(id) => DspPreset::from_source_id(id).unwrap_or(DspPreset::Generic),
        None => DspPreset::Off,
    }
}

/// Effective linear gain of a 2D soundscape bed layer. Source `attenuation`
/// is normalized around `ATTN_NORM = 0.8` and capped so near/normal loops do
/// not get louder than authored; `ATTN_IDLE = 2.0` plays at 0.4x.
fn soundscape_layer_gain(looping: &SoundscapeLoop) -> f32 {
    looping.volume.max(0.0) * soundscape_attenuation_gain(looping.attenuation) * SOUNDSCAPE_BED_GAIN
}

/// Per-wave loudness correction for ambient beams (helicopter/chopper rotor
/// flyovers are authored very loud as 2D everywhere loops).
fn ambient_volume_scale(name: &str) -> f32 {
    let lower = name.to_ascii_lowercase();
    if lower.contains("chopper")
        || lower.contains("helicopter")
        || lower.contains("rotor")
        || lower.contains("heli")
    {
        0.35
    } else {
        1.0
    }
}

fn break_sound_for_material(material: &str) -> &'static str {
    if material.contains("glass") || material.contains("bottle") {
        "Glass.Break"
    } else if material.contains("metal") {
        "Metal_Box.Break"
    } else if material.contains("cardboard") {
        "Cardboard.Break"
    } else {
        "Wood.Break"
    }
}

fn weapon_sound_name(catalog: &WeaponCatalog, weapon: WeaponId, key: &str) -> String {
    weapon_sound_name_opt(catalog, weapon, key).unwrap_or_else(|| "Default.ImpactHard".to_string())
}

fn weapon_sound_name_opt(catalog: &WeaponCatalog, weapon: WeaponId, key: &str) -> Option<String> {
    if let Some(script) = catalog.script(weapon.classname()) {
        if let Some((_, value)) = script
            .sounds
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
        {
            if !value.trim().is_empty() {
                return Some(value.trim().to_string());
            }
        }
    }
    fallback_weapon_sound(weapon, key).map(str::to_string)
}

fn fallback_weapon_sound(weapon: WeaponId, key: &str) -> Option<&'static str> {
    let key = key.to_ascii_lowercase();
    match (weapon, key.as_str()) {
        (WeaponId::Crowbar, "single_shot") => Some("Weapon_Crowbar.Single"),
        (WeaponId::Crowbar, "melee_hit") => Some("Weapon_Crowbar.Melee_Hit"),
        (WeaponId::Crowbar, "melee_hit_world") => Some("Weapon_Crowbar.Melee_HitWorld"),
        (WeaponId::Pistol, "single_shot") => Some("Weapon_Pistol.Single"),
        (WeaponId::Pistol, "empty") => Some("Weapon_Pistol.Empty"),
        (WeaponId::Pistol, "reload") => Some("Weapon_Pistol.Reload"),
        (WeaponId::Pistol, "special1") => Some("Weapon_Pistol.Special1"),
        (WeaponId::Pistol, "special2") => Some("Weapon_Pistol.Special2"),
        (WeaponId::Smg1, "single_shot") => Some("Weapon_SMG1.Single"),
        (WeaponId::Smg1, "double_shot") => Some("Weapon_SMG1.Double"),
        (WeaponId::Smg1, "empty") => Some("Weapon_SMG1.Empty"),
        (WeaponId::Smg1, "reload") => Some("Weapon_SMG1.Reload"),
        (WeaponId::Smg1, "special1") => Some("Weapon_SMG1.Special1"),
        (WeaponId::Smg1, "special2") => Some("Weapon_SMG1.Special2"),
        (WeaponId::Shotgun, "single_shot") => Some("Weapon_Shotgun.Single"),
        (WeaponId::Shotgun, "double_shot") => Some("Weapon_Shotgun.Double"),
        (WeaponId::Shotgun, "empty") => Some("Weapon_Shotgun.Empty"),
        (WeaponId::Shotgun, "reload") => Some("Weapon_Shotgun.Reload"),
        (WeaponId::Shotgun, "special1") => Some("Weapon_Shotgun.Special1"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use engine_combat::{NoTargets, NoWorld};
    use engine_world::CollisionWorld;

    use super::*;
    use crate::ui_host::{UiAction, UiHost};
    use engine_ui::console::ConsoleKey;

    fn content_root() -> Option<PathBuf> {
        let Some(raw) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR not set (content-gated audio test)");
            return None;
        };
        let root = PathBuf::from(raw);
        if root.join("hl2").is_dir() {
            Some(root)
        } else {
            println!("SKIP: HL2_DIR does not look like a Half-Life 2 install");
            None
        }
    }

    fn synthetic_world() -> CollisionWorld {
        let mut world = CollisionWorld::empty();
        assert!(world.add_collision_obb(
            Vec3::new(200.0, 0.0, 50.0),
            Vec3::new(8.0, 64.0, 64.0),
            glam::Mat3::IDENTITY,
            engine_world::collision::CollisionSource::Prop(9),
        ));
        world.finalize();
        world
    }

    fn step_until_ready(combat: &mut AppCombat, world: &CollisionWorld) {
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let forward = Vec3::X;
        for _ in 0..240 {
            if !combat.snapshot().switching {
                return;
            }
            combat.update_world(1.0 / 120.0, origin, forward, world);
        }
        panic!("switch never finished");
    }

    fn fire_pistol_into_wall(combat: &mut AppCombat, world: &CollisionWorld) {
        let origin = Vec3::new(0.0, 0.0, 50.0);
        let forward = Vec3::X;
        combat.select_slot(2);
        step_until_ready(combat, world);
        let _ = combat.drain_sound_events();
        combat.set_primary_held(true);
        combat.update_world(1.0 / 120.0, origin, forward, world);
        combat.set_primary_held(false);
    }

    #[test]
    fn combat_fire_and_impact_events_schedule_expected_sound_names_offline() {
        let world = synthetic_world();
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        assert_eq!(audio.backend_status().kind, engine_audio::BackendKind::Null);
        fire_pistol_into_wall(&mut combat, &world);

        let listener = Listener::from_eye(Vec3::new(0.0, 0.0, 50.0), Vec3::X);
        audio.update(1.0 / 120.0, listener, None, &mut combat);
        let log = audio.schedule_log();
        let fire = log
            .iter()
            .find(|s| s.reason == "combat.fire")
            .expect("pistol fire scheduled");
        assert_eq!(fire.requested, "Weapon_Pistol.Single");
        // No content library -> name resolved only, no decoding/device.
        assert_eq!(fire.wave, None);
        assert!(!fire.played);
        let impact = log
            .iter()
            .find(|s| s.reason == "combat.impact")
            .expect("bullet impact scheduled");
        // Synthetic world hit is a Prop surface -> generic material fallback.
        assert_eq!(impact.requested, "Default.BulletImpact");
        assert!(impact.position.is_some());
        // Listener updated on the mixer.
        let mixer = audio.mixer.lock().unwrap();
        assert!((mixer.listener().position - Vec3::new(0.0, 0.0, 50.0)).length() < 1e-5);
        assert_eq!(
            mixer.voice_count(),
            0,
            "no library means nothing decoded/enqueued"
        );
    }

    #[test]
    fn combat_event_mapping_covers_surfaces_weapons_npc_and_player() {
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        let catalog = WeaponCatalog::builtin();
        // Surface-aware bullet impacts: brush -> Concrete, terrain -> Dirt,
        // prop -> generic.
        for (surface, expected) in [
            (SurfaceKind::Brush, "Concrete.BulletImpact"),
            (SurfaceKind::Terrain, "Dirt.BulletImpact"),
            (SurfaceKind::Prop(3), "Default.BulletImpact"),
            (SurfaceKind::Unknown, "Default.BulletImpact"),
        ] {
            audio.clear_schedule_log();
            audio.handle_combat_event(
                CombatEvent::Impact {
                    weapon: WeaponId::Pistol,
                    secondary: false,
                    point: Vec3::new(10.0, 20.0, 30.0),
                    normal: Vec3::Z,
                    surface,
                    distance: 100.0,
                },
                &catalog,
            );
            assert_eq!(audio.schedule_log()[0].requested, expected);
        }
        // Crowbar swing + world impact use crowbar soundscripts.
        audio.clear_schedule_log();
        audio.handle_combat_event(
            CombatEvent::Fired {
                weapon: WeaponId::Crowbar,
                secondary: false,
                pellets: 1,
                origin: Vec3::ZERO,
                direction: Vec3::X,
                clip_after: -1,
                reserve_after: 0,
                secondary_reserve_after: 0,
            },
            &catalog,
        );
        audio.handle_combat_event(
            CombatEvent::Impact {
                weapon: WeaponId::Crowbar,
                secondary: false,
                point: Vec3::new(50.0, 0.0, 50.0),
                normal: Vec3::NEG_X,
                surface: SurfaceKind::Brush,
                distance: 50.0,
            },
            &catalog,
        );
        let reqs: Vec<&str> = audio
            .schedule_log()
            .iter()
            .map(|s| s.requested.as_str())
            .collect();
        assert_eq!(
            reqs,
            vec!["Weapon_Crowbar.Single", "Weapon_Crowbar.Melee_HitWorld"]
        );

        // Dry fire, reload, shotgun shell insert, switch/draw, grenade
        // bounce/explosion, player hurt/death/respawn.
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::DryFire {
                weapon: WeaponId::Pistol,
            },
            "Weapon_Pistol.Empty",
            "combat.dry_fire",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::ReloadStarted {
                weapon: WeaponId::Smg1,
                shell_style: false,
            },
            "Weapon_SMG1.Reload",
            "combat.reload",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::ShellInserted {
                weapon: WeaponId::Shotgun,
                clip: 1,
            },
            "Weapon_Shotgun.Reload",
            "combat.shell_insert",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::WeaponDrawn {
                weapon: WeaponId::Smg1,
            },
            "Weapon_SMG1.Special1",
            "combat.draw",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::Holstering {
                weapon: WeaponId::Smg1,
                next: WeaponId::Pistol,
            },
            "common/wpn_moveselect.wav",
            "combat.holster",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::GrenadeBounced {
                position: Vec3::new(1.0, 2.0, 3.0),
                normal: Vec3::Z,
            },
            "Grenade.ImpactHard",
            "combat.grenade_bounce",
        );
        audio.clear_schedule_log();
        audio.handle_combat_event(
            CombatEvent::GrenadeExploded {
                position: Vec3::new(1.0, 2.0, 3.0),
                radius: 250.0,
                targets_hit: 0,
                total_damage: 0.0,
                kind: engine_combat::ProjectileKind::SmgGrenade,
            },
            &catalog,
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|s| s.requested == "explode_1" && s.reason == "combat.explosion")
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::PlayerDamaged {
                amount: 10.0,
                health_after: 90.0,
                armor_after: 0.0,
                killed: false,
                damage_type: engine_combat::DamageType::Bullet,
            },
            "player/pl_pain5.wav",
            "combat.player_hurt",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::PlayerDied,
            "Player.Death",
            "combat.player_death",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::GrenadeThrown {
                weapon: WeaponId::Smg1,
                position: Vec3::ZERO,
                velocity: Vec3::X,
            },
            "weapons/slam/throw.wav",
            "combat.grenade_throw",
        );
    }

    #[test]
    fn suit_and_flashlight_events_map_to_shipped_soundscripts() {
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        let catalog = WeaponCatalog::builtin();
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::FlashlightToggled { on: true },
            "HL2Player.FlashLightOn",
            "suit.flashlight_on",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::FlashlightToggled { on: false },
            "HL2Player.FlashLightOff",
            "suit.flashlight_off",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::SprintStarted,
            "HL2Player.SprintStart",
            "suit.sprint_start",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::SprintDenied,
            "HL2Player.SprintNoPower",
            "suit.sprint_denied",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::UnderwaterEntered,
            "Player.AmbientUnderWater",
            "suit.underwater_enter",
        );
        check_combat_event(
            &mut audio,
            &catalog,
            CombatEvent::BreatherDepleted,
            "Player.DrownStart",
            "suit.breather_depleted",
        );
    }

    fn check_combat_event(
        audio: &mut AudioSystem,
        catalog: &WeaponCatalog,
        event: CombatEvent,
        expected: &str,
        reason: &str,
    ) {
        audio.clear_schedule_log();
        audio.handle_combat_event(event, catalog);
        let hit = audio
            .schedule_log()
            .iter()
            .find(|s| s.reason == reason)
            .unwrap_or_else(|| panic!("missing {reason} in {:?}", audio.schedule_log()));
        assert_eq!(hit.requested, expected, "reason {reason}");
    }

    #[test]
    fn explosive_gameplay_events_schedule_ignition_burning_and_explosion_sounds() {
        let entities = b"{ \"classname\" \"worldspawn\" }\0";
        let mut bsp = vec![0u8; 1036];
        bsp[0..4].copy_from_slice(b"VBSP");
        bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
        bsp[8..12].copy_from_slice(&1036i32.to_le_bytes());
        bsp[12..16].copy_from_slice(&(entities.len() as i32).to_le_bytes());
        bsp.extend_from_slice(entities);
        let gameplay = Gameplay::new(&bsp, None, "synthetic_audio").expect("synthetic gameplay");
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        audio.handle_gameplay_event(
            &GameplayEvent::ExplosiveIgnited {
                entity: EntityId(7),
                position: [1.0, 2.0, 3.0],
                burn_time: 4.0,
            },
            &gameplay,
        );
        let log = audio.schedule_log();
        let ignite = log
            .iter()
            .find(|entry| entry.reason == "explosive.ignite")
            .expect("ignition cue scheduled");
        assert_eq!(ignite.requested, "ambient/fire/ignite.wav");
        assert!(ignite.position.is_some());
        assert!(log.iter().any(|entry| entry.reason == "explosive.burning"
            && entry.requested == "ambient/fire/fire_small_loop2.wav"));

        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::ExplosiveBurning {
                position: [4.0, 5.0, 6.0],
            },
            &gameplay,
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|entry| entry.reason == "explosive.burning"
                    && entry.requested == "ambient/fire/fire_small_loop2.wav")
        );

        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::Explosion {
                position: [7.0, 8.0, 9.0],
                radius: 220.0,
                source: EntityId(7),
            },
            &gameplay,
        );
        let log = audio.schedule_log();
        assert!(
            log.iter()
                .any(|entry| entry.reason == "combat.explosion" && entry.requested == "explode_1")
        );
        assert!(
            log.iter()
                .any(|entry| entry.reason == "combat.explosion_debris"
                    && entry.requested == "BaseGrenade.Explode")
        );
    }

    #[test]
    fn gman_and_entity_sound_events_without_content_log_requested_names() {
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        assert!(!audio.play_voice("GMan_Exit01", None));
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|s| s.reason == "voice.gman" && s.requested == "GMan_Exit01")
        );
        assert!(!audio.play_gman_next());
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|s| s.reason == "voice.gman" && s.requested == "GMan_02")
        );
    }

    #[test]
    fn no_audio_disables_playback_and_cli_flag_parses() {
        let mut audio = AudioSystem::new(None, AudioOptions::disabled());
        assert!(audio.no_audio());
        assert!(!audio.play_voice("GMan_02", None));
        assert!(!audio.play_sound("Weapon_Pistol.Single"));
        assert!(
            audio
                .play_sound_event(&SoundEvent::new("Weapon_Pistol.Single"))
                .is_none()
        );
        assert!(audio.schedule_log().is_empty());
        audio.restart_device();
        audio.stop_all();
        assert_eq!(audio.backend_status().kind, engine_audio::BackendKind::Null);

        use clap::Parser;
        let args = crate::Args::try_parse_from([
            "source-rs",
            "--no-audio",
            "--map",
            "d2_coast_01",
            "--screenshot",
            "out.ppm",
        ])
        .expect("--no-audio parses");
        assert!(args.no_audio);
    }

    fn submit(host: &mut UiHost, line: &str) {
        for ch in line.chars() {
            host.console_key(ConsoleKey::Char(ch));
        }
        host.console_key(ConsoleKey::Enter);
    }

    #[test]
    fn console_volume_and_audio_commands_apply_to_mixer() {
        let mut host = UiHost::default();
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        submit(&mut host, "volume 0.35");
        assert_eq!(host.settings.volume, 0.35);
        audio.set_volume(host.settings.volume);
        assert!((audio.master_gain() - 0.35).abs() < 1e-6);
        submit(&mut host, "volume 2.0");
        assert_eq!(host.settings.volume, 1.0, "volume clamps to 0..1");
        audio.set_volume(host.settings.volume);
        assert!((audio.master_gain() - 1.0).abs() < 1e-6);
        submit(&mut host, "volume 0.6");
        audio.set_volume(host.settings.volume);
        assert!((audio.master_gain() - 0.6).abs() < 1e-6);

        submit(&mut host, "snd_mute 1");
        assert!(host.settings.audio_muted);
        audio.set_muted(host.settings.audio_muted);
        assert!(audio.mixer.lock().unwrap().muted());
        submit(&mut host, "snd_mute 0");
        assert!(!host.settings.audio_muted);
        audio.set_muted(host.settings.audio_muted);
        assert!(!audio.mixer.lock().unwrap().muted());

        host.actions.clear();
        submit(&mut host, "snd_restart");
        assert_eq!(host.actions, vec![UiAction::SndRestart]);
        submit(&mut host, "play Weapon_Pistol.Single");
        assert_eq!(
            host.actions.last(),
            Some(&UiAction::PlaySound("Weapon_Pistol.Single".to_string()))
        );
        submit(&mut host, "voice GMan_Exit02");
        assert_eq!(
            host.actions.last(),
            Some(&UiAction::PlayVoice("GMan_Exit02".to_string()))
        );
        submit(&mut host, "gman");
        assert_eq!(host.actions.last(), Some(&UiAction::PlayGman));

        // snd_restart offline preserves gain/mute and stays on null backend.
        audio.restart_device();
        assert_eq!(audio.backend_status().kind, engine_audio::BackendKind::Null);
        assert!((audio.master_gain() - 0.6).abs() < 1e-6);
    }

    #[test]
    fn content_gated_combat_gman_and_event_sounds_decode_real_assets() {
        let Some(root) = content_root() else {
            return;
        };
        let world = synthetic_world();
        let mut combat = AppCombat::new(WeaponCatalog::load_from_content(&root), true, false);
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        assert_eq!(audio.backend_status().kind, engine_audio::BackendKind::Null);
        let status = audio.log_line();
        assert!(status.contains("[audio] backend="), "{status}");
        assert!(status.contains("decoded_cache="), "{status}");
        assert!(
            audio
                .library
                .as_ref()
                .is_some_and(|lib| lib.scripts().len() > 1500)
        );

        fire_pistol_into_wall(&mut combat, &world);
        let listener = Listener::from_eye(Vec3::new(0.0, 0.0, 50.0), Vec3::X);
        audio.update(1.0 / 120.0, listener, None, &mut combat);
        let fire = audio
            .schedule_log()
            .iter()
            .find(|s| s.reason == "combat.fire")
            .expect("fire scheduled");
        assert_eq!(fire.requested, "Weapon_Pistol.Single");
        assert_eq!(
            fire.wave.as_deref(),
            Some("sound/weapons/pistol/pistol_fire2.wav")
        );
        assert!(fire.played, "pistol fire decoded and enqueued");
        let impact = audio
            .schedule_log()
            .iter()
            .find(|s| s.reason == "combat.impact")
            .expect("impact scheduled");
        assert_eq!(impact.requested, "Default.BulletImpact");
        assert!(
            impact
                .wave
                .as_deref()
                .is_some_and(|w| w.starts_with("sound/physics/plastic/plastic_box_impact_hard")),
            "impact wave {:?}",
            impact.wave
        );
        assert!(impact.played);

        // G-Man voice alias and soundscript line resolve to shipped WAVs.
        audio.clear_schedule_log();
        assert!(audio.play_voice("GMan_Exit01", Some(Vec3::new(10.0, 0.0, 0.0))));
        let gman = &audio.schedule_log()[0];
        assert_eq!(gman.reason, "voice.gman");
        assert_eq!(
            gman.wave.as_deref(),
            Some("sound/vo/citadel/gman_exit01.wav")
        );
        assert!(gman.played);
        audio.clear_schedule_log();
        assert!(
            audio
                .play_sound_event(&SoundEvent::new("citadel.gman_exit03").reason("test.gman"))
                .is_some()
        );
        let gman3 = &audio.schedule_log()[0];
        assert_eq!(
            gman3.wave.as_deref(),
            Some("sound/vo/citadel/gman_exit03.wav")
        );
        assert!(gman3.played);
        audio.clear_schedule_log();
        assert!(audio.play_gman_next());
        assert!(
            audio.schedule_log()[0]
                .wave
                .as_deref()
                .is_some_and(|w| w.starts_with("sound/vo/gman_misc/"))
        );

        // Items and doors resolve too.
        audio.clear_schedule_log();
        assert!(audio.play_sound("HealthKit.Touch"));
        assert_eq!(
            audio.schedule_log()[0].wave.as_deref(),
            Some("sound/items/smallmedkit1.wav")
        );
        assert!(audio.schedule_log()[0].played);
        let stats = audio.library.as_ref().unwrap().cache_stats();
        assert!(stats.loads > 0 && stats.entries > 0);
    }

    #[test]
    fn content_gated_real_map_entities_wire_ambient_and_gman() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_canals_01.bsp");
        let mut gameplay = Gameplay::new(&bytes, None, "d1_canals_01").expect("gameplay");
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        let eye = Vec3::ZERO;
        audio.start_map(Some(&gameplay), eye);
        assert!(
            audio
                .sound_entities
                .values()
                .any(|e| e.classname == "ambient_generic"),
            "map ambient_generic entities registered"
        );
        assert!(
            !audio.gman_watchers.is_empty(),
            "d1_canals_01 has an npc_gman"
        );
        assert!(
            !audio.soundscape_entities.is_empty(),
            "map env_soundscape entities registered"
        );
        // d1_canals_01 `chopper_overhead` is a non-looping Play Everywhere
        // ambient (spawnflags 33) that must not loop forever at map start.
        if let Some(chopper) = audio
            .sound_entities
            .values()
            .find(|e| e.name == "chopper_overhead")
        {
            assert!(chopper.play_everywhere);
            assert!(chopper.not_looped, "spawnflags 32 = Is NOT Looped");
            assert!(
                !chopper.starts_active,
                "non-looping ambient_generic waits for PlaySound"
            );
            assert!((ambient_volume_scale(&chopper.message) - 0.35).abs() < 1e-6);
        }

        // Triggering an ambient_generic via entity I/O (PlaySound) schedules
        // its real message wave.
        audio.clear_schedule_log();
        let target = audio
            .sound_entities
            .iter()
            .find(|(_, e)| {
                e.classname == "ambient_generic"
                    && !e.message.is_empty()
                    && e.not_looped
                    && !e.starts_active
                    && audio
                        .library
                        .as_ref()
                        .and_then(|lib| lib.resolve(&e.message))
                        .is_some()
            })
            .map(|(k, e)| (k.clone(), e.name.clone(), e.message.clone()));
        if let Some((_key, name, message)) = target {
            let event = GameplayEvent::EntityOutput {
                caller: EntityId(9999),
                caller_name: "test_relay".to_string(),
                output: "OnTrigger".to_string(),
                target: name,
                input: "PlaySound".to_string(),
                param: String::new(),
                delay: 0.0,
            };
            audio.handle_gameplay_event(&event, &gameplay);
            let entry = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "world.ambient")
                .unwrap_or_else(|| {
                    panic!(
                        "ambient output scheduled for {message}: {:?}",
                        audio.schedule_log()
                    )
                });
            assert_eq!(entry.requested, message);
            assert!(entry.played, "ambient wave decoded: {:?}", entry);
            assert!(
                entry
                    .wave
                    .as_deref()
                    .is_some_and(|w| w.starts_with("sound/"))
            );
        }

        // Walking next to the npc_gman triggers a shipped G-Man voice line.
        let gman_origin = audio.gman_watchers[0].origin;
        audio.clear_schedule_log();
        let listener = Listener::from_eye(gman_origin, Vec3::X);
        audio.update(0.016, listener, Some(&mut gameplay), &mut combat);
        let gman_entry = audio
            .schedule_log()
            .iter()
            .find(|s| s.reason == "voice.gman")
            .unwrap_or_else(|| panic!("gman line scheduled: {:?}", audio.schedule_log()));
        assert!(gman_entry.played);
        assert!(
            gman_entry
                .wave
                .as_deref()
                .is_some_and(|w| w.starts_with("sound/vo/"))
        );
        assert!(gman_entry.requested.starts_with("GMan_"));

        // Ambient loops started from start_map are tracked/stopped cleanly.
        audio.stop_all();
        assert!(audio.ambient_voices.is_empty());
        assert!(audio.soundscape_loops.is_empty());
    }

    #[test]
    fn content_gated_real_map_door_and_item_events_schedule_sounds() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_trainstation_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_trainstation_01.bsp");
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, false);
        audio.start_map(Some(&gameplay), Vec3::ZERO);
        let empty_collision = CollisionWorld::empty();
        let view = crate::gameplay::PlayerView {
            position: Vec3::ZERO,
            velocity: Vec3::ZERO,
            eye: Vec3::new(0.0, 0.0, 64.0),
            hull: engine_core::collision::Hull {
                mins: Vec3::new(-16.0, -16.0, 0.0),
                maxs: Vec3::new(16.0, 16.0, 72.0),
            },
        };
        // Find a door with mover state and open it via entity input.
        let door_id = gameplay
            .entities()
            .snapshots()
            .into_iter()
            .find(|s| {
                s.mover.as_ref().is_some_and(|m| m.door_state.is_some())
                    && (s.classname == "func_door" || s.classname == "func_door_rotating")
            })
            .map(|s| s.id)
            .expect("map has a func_door");
        if let Some(entity) = gameplay.entities().entity(door_id) {
            let noise1 = entity.key_str("noise1").map(str::to_string);
            let noise2 = entity.key_str("noise2").map(str::to_string);
            let origin = entity.origin;
            audio.clear_schedule_log();
            gameplay.entities_mut().accept_input(
                door_id,
                "open",
                "",
                engine_entities::PLAYER_ENTITY,
                engine_entities::PLAYER_ENTITY,
            );
            audio.clear_schedule_log();
            let listener = Listener::from_eye(origin + Vec3::new(0.0, 0.0, 64.0), Vec3::X);
            let mut move_entry = None;
            for _ in 0..1200 {
                gameplay.step(1.0 / 120.0, view, &empty_collision);
                audio.update(1.0 / 120.0, listener, Some(&mut gameplay), &mut combat);
                if move_entry.is_none() {
                    move_entry = audio
                        .schedule_log()
                        .iter()
                        .find(|s| s.reason == "world.door_move")
                        .cloned();
                }
                if audio
                    .schedule_log()
                    .iter()
                    .any(|s| s.reason == "world.door_arrive")
                {
                    break;
                }
            }
            let move_entry = move_entry.expect("door move sound scheduled");
            assert!(move_entry.played, "door move sound decoded: {move_entry:?}");
            if let Some(noise1) = &noise1 {
                assert_eq!(&move_entry.requested, noise1);
            }
            let arrive = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "world.door_arrive")
                .expect("door arrive sound scheduled");
            assert!(arrive.played, "door arrive decoded: {arrive:?}");
            if let Some(noise2) = &noise2 {
                assert_eq!(&arrive.requested, noise2);
            }
        }

        // Button press -> polling detects the pressing transition.
        if let Some(button_id) = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| e.classname == "func_button")
            .map(|e| e.id)
        {
            audio.clear_schedule_log();
            gameplay.entities_mut().accept_input(
                button_id,
                "press",
                "",
                engine_entities::PLAYER_ENTITY,
                engine_entities::PLAYER_ENTITY,
            );
            gameplay.step(1.0 / 120.0, view, &empty_collision);
            audio.update(
                1.0 / 120.0,
                Listener::from_eye(Vec3::new(0.0, 0.0, 64.0), Vec3::X),
                Some(&mut gameplay),
                &mut combat,
            );
            let entry = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "world.button")
                .unwrap_or_else(|| panic!("button scheduled: {:?}", audio.schedule_log()));
            assert!(entry.played, "button sound decoded: {entry:?}");
        }

        // Breakable entity break output -> material break sound.
        if let Some((id, classname)) = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| e.classname.contains("breakable"))
            .map(|e| (e.id, e.classname.clone()))
        {
            audio.clear_schedule_log();
            let event = GameplayEvent::EntityOutput {
                caller: id,
                caller_name: classname,
                output: "OnBreak".to_string(),
                target: String::new(),
                input: String::new(),
                param: String::new(),
                delay: 0.0,
            };
            audio.handle_gameplay_event(&event, &gameplay);
            let entry = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "world.break")
                .unwrap_or_else(|| panic!("break scheduled: {:?}", audio.schedule_log()));
            assert!(entry.played, "break sound decoded: {entry:?}");
        }

        // Choreographed scene referencing a G-Man target: Start plays a
        // shipped G-Man line.
        if let Some(choreo) = audio.choreo_gman.keys().next().cloned() {
            audio.clear_schedule_log();
            let event = GameplayEvent::EntityOutput {
                caller: EntityId(9999),
                caller_name: "test_relay".to_string(),
                output: "OnTrigger".to_string(),
                target: choreo,
                input: "Start".to_string(),
                param: String::new(),
                delay: 0.0,
            };
            audio.handle_gameplay_event(&event, &gameplay);
            let entry = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "voice.gman")
                .unwrap_or_else(|| panic!("gman choreo scheduled: {:?}", audio.schedule_log()));
            assert!(entry.played);
            assert!(
                entry
                    .wave
                    .as_deref()
                    .is_some_and(|w| w.starts_with("sound/vo/"))
            );
        }

        // Item entity output -> pickup/medkit sound.
        let item = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| e.classname.starts_with("item_"))
            .map(|e| (e.id, e.classname.clone()));
        if let Some((item_id, classname)) = item {
            audio.clear_schedule_log();
            let event = GameplayEvent::EntityOutput {
                caller: item_id,
                caller_name: classname.clone(),
                output: "OnPlayerPickup".to_string(),
                target: String::new(),
                input: String::new(),
                param: String::new(),
                delay: 0.0,
            };
            audio.handle_gameplay_event(&event, &gameplay);
            let entry = audio
                .schedule_log()
                .iter()
                .find(|s| s.reason == "world.item_pickup")
                .unwrap_or_else(|| {
                    panic!(
                        "item pickup scheduled for {classname}: {:?}",
                        audio.schedule_log()
                    )
                });
            assert!(entry.played, "item sound decoded: {entry:?}");
            assert!(
                entry
                    .wave
                    .as_deref()
                    .is_some_and(|w| w.starts_with("sound/items/"))
            );
        }
    }

    #[test]
    fn npc_sound_mapping_names_are_class_specific() {
        assert_eq!(npc_pain_sound(NpcClass::Zombie), "Zombie.Pain");
        assert_eq!(npc_pain_sound(NpcClass::Headcrab), "NPC_HeadCrab.Pain");
        assert_eq!(npc_die_sound(NpcClass::Combine), "NPC_MetroPolice.Die");
        assert_eq!(npc_alert_sound(NpcClass::Zombie), "Zombie.Alert");
        assert_eq!(npc_class_from_label("combine"), Some(NpcClass::Combine));
        assert_eq!(npc_class_from_label("npc_antlion"), Some(NpcClass::Antlion));
        assert_eq!(npc_class_from_label("bogus"), None);
        assert_eq!(break_sound_for_material("glass"), "Glass.Break");
        assert_eq!(break_sound_for_material("metal"), "Metal_Box.Break");
        assert_eq!(break_sound_for_material("wood"), "Wood.Break");
    }

    #[test]
    fn content_gated_all_mapped_sounds_resolve_to_existing_waves() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("audio library");
        let names = [
            // Combat weapons.
            "Weapon_Crowbar.Single",
            "Weapon_Crowbar.Melee_Hit",
            "Weapon_Crowbar.Melee_HitWorld",
            "Weapon_Pistol.Single",
            "Weapon_Pistol.Empty",
            "Weapon_Pistol.Reload",
            "Weapon_Pistol.Special1",
            "Weapon_Pistol.Special2",
            "Weapon_SMG1.Single",
            "Weapon_SMG1.Double",
            "Weapon_SMG1.Empty",
            "Weapon_SMG1.Reload",
            "Weapon_SMG1.Special1",
            "Weapon_SMG1.Special2",
            "Weapon_SMG1.NPC_Single",
            "Weapon_Shotgun.Single",
            "Weapon_Shotgun.Double",
            "Weapon_Shotgun.Empty",
            "Weapon_Shotgun.Reload",
            "Weapon_Shotgun.Special1",
            // Grenades / explosions.
            "Grenade.ImpactHard",
            "BaseGrenade.Explode",
            "explode_1",
            // Surface impacts / breaks.
            "Concrete.BulletImpact",
            "Dirt.BulletImpact",
            "Default.BulletImpact",
            "Flesh.BulletImpact",
            "Glass.Break",
            "Metal_Box.Break",
            "Cardboard.Break",
            "Wood.Break",
            // Player / items.
            "Player.Death",
            "HL2Player.PickupWeapon",
            "HealthKit.Touch",
            "ItemBattery.Touch",
            "WallHealth.Start",
            "SuitRecharge.Start",
            // World / doors / buttons.
            "DoorSound.DefaultMove",
            "Door.Locked2",
            "Buttons.snd1",
            "Buttons.snd9",
            // NPCs.
            "Zombie.AttackHit",
            "Zombie.Attack",
            "Zombie.Pain",
            "Zombie.Die",
            "Zombie.Alert",
            "NPC_Combine.WeaponBash",
            "NPC_MetroPolice.Pain",
            "NPC_MetroPolice.Die",
            "NPC_MetroPolice.Alert",
            "NPC_HeadCrab.Bite",
            "NPC_Headcrab.Attack",
            "NPC_HeadCrab.Pain",
            "NPC_HeadCrab.Die",
            "NPC_HeadCrab.Alert",
            "NPC_Antlion.MeleeAttackSingle",
            "NPC_Antlion.MeleeAttack",
            "NPC_Antlion.Pain",
            "NPC_Antlion.Idle",
        ];
        let raw_waves = [
            "player/pl_pain5.wav",
            "items/suitchargeok1.wav",
            "common/wpn_moveselect.wav",
            "common/wpn_select.wav",
            "weapons/slam/throw.wav",
            "doors/default_stop.wav",
            "sound/weapons/pistol/pistol_fire2.wav",
            "ambient/fire/ignite.wav",
            "ambient/fire/fire_small_loop2.wav",
        ];
        for name in names {
            let resolved = library
                .resolve(name)
                .unwrap_or_else(|| panic!("soundscript {name} resolves"));
            assert!(resolved.from_script, "{name} should be a soundscript");
            assert!(
                resolved
                    .waves
                    .iter()
                    .any(|w| library.read_wave_bytes(w).is_some()),
                "{name}: no existing wave in {:?}",
                resolved.waves
            );
        }
        for wave in raw_waves {
            assert!(
                library.read_wave_bytes(wave).is_some(),
                "raw wave {wave} must exist in shipped content"
            );
        }
        for (alias, wave) in engine_audio::GMAN_VOICE_ALIASES {
            assert!(
                library.read_wave_bytes(wave).is_some(),
                "gman alias {alias} -> {wave} missing"
            );
        }
    }

    #[test]
    fn listener_and_sound_event_overrides_are_respected() {
        // Compile-time/API check for public SoundEvent builder + spatial math.
        let event = SoundEvent::new("Weapon_Pistol.Single")
            .at(Vec3::new(100.0, 0.0, 0.0))
            .volume(0.5)
            .looping(false)
            .channel(SoundChannel::Weapon)
            .pitch(1.1)
            .max_distance(900.0)
            .reason("test");
        assert_eq!(event.position, Some(Vec3::new(100.0, 0.0, 0.0)));
        assert_eq!(event.volume, 0.5);
        assert_eq!(event.channel, Some(SoundChannel::Weapon));
        // NoTargets/NoWorld imports keep the combat test helpers typechecked.
        let mut combat = AppCombat::new(WeaponCatalog::builtin(), true, true);
        let mut targets = NoTargets;
        combat.update(1.0 / 120.0, Vec3::ZERO, Vec3::X, &NoWorld, &mut targets);
    }

    fn test_sound_entity(classname: &str, message: &str) -> SoundEntity {
        SoundEntity {
            id: EntityId(4242),
            name: "test_entity".to_string(),
            classname: classname.to_string(),
            message: message.to_string(),
            sentence: String::new(),
            concept: String::new(),
            rulescript: String::new(),
            context: Vec::new(),
            gender: None,
            origin: Vec3::new(10.0, 20.0, 30.0),
            radius: 1250.0,
            play_everywhere: true,
            not_looped: false,
            starts_active: false,
            volume: 1.0,
            pitch: None,
        }
    }

    #[test]
    fn voice_concepts_map_all_classes_moments_and_attack_sounds() {
        for class in NpcClass::ALL {
            for moment in [
                NpcVoiceMoment::Alert,
                NpcVoiceMoment::Attack,
                NpcVoiceMoment::Pain,
                NpcVoiceMoment::Death,
            ] {
                let name = npc_voice_concept_sound(class, moment)
                    .unwrap_or_else(|| panic!("{class:?} {moment:?} has a voice sound"));
                assert!(!name.is_empty(), "{class:?} {moment:?}");
            }
            for kind in [AttackKind::Melee, AttackKind::Hitscan, AttackKind::Energy] {
                assert!(!npc_attack_sound(class, kind).is_empty());
            }
        }
        assert_eq!(
            npc_voice_concept_sound(NpcClass::TurretFloor, NpcVoiceMoment::Deploy),
            Some("NPC_FloorTurret.Deploy")
        );
        assert_eq!(
            npc_voice_concept_sound(NpcClass::TurretFloor, NpcVoiceMoment::Retract),
            Some("NPC_FloorTurret.Retract")
        );
        assert_eq!(
            npc_voice_concept_sound(NpcClass::Zombie, NpcVoiceMoment::Deploy),
            None,
            "non-mechanical classes should not reuse alert for deploy"
        );
        assert_eq!(
            npc_voice_concept_sound(NpcClass::Citizen, NpcVoiceMoment::Pain),
            Some("npc_citizen.pain01")
        );
        assert_eq!(
            npc_voice_concept_sound(NpcClass::Vortigaunt, NpcVoiceMoment::Death),
            Some("npc_vortigaunt.vortigese07")
        );
        assert_eq!(
            npc_voice_concept_sound(NpcClass::FastZombie, NpcVoiceMoment::Pain),
            Some("NPC_FastZombie.Pain")
        );
        assert_eq!(
            npc_attack_sound(NpcClass::Vortigaunt, AttackKind::Energy),
            "NPC_Vortigaunt.ClawBeam"
        );
        assert_eq!(
            npc_attack_sound(NpcClass::TurretFloor, AttackKind::Hitscan),
            "NPC_FloorTurret.Shoot"
        );
        assert_eq!(
            npc_attack_sound(NpcClass::PoisonZombie, AttackKind::Energy),
            "NPC_PoisonZombie.Throw"
        );
        assert_eq!(
            npc_attack_sound(NpcClass::Manhack, AttackKind::Melee),
            "NPC_Manhack.Slice"
        );
        assert_eq!(npc_pain_sound(NpcClass::Zombie), "Zombie.Pain");
        assert_eq!(npc_die_sound(NpcClass::Combine), "NPC_MetroPolice.Die");
        assert_eq!(npc_alert_sound(NpcClass::Zombie), "Zombie.Alert");

        assert_eq!(
            npc_voice_moment_from_concept("metropolice.alert"),
            Some(NpcVoiceMoment::Alert)
        );
        assert_eq!(
            npc_voice_moment_from_concept("combine.attack"),
            Some(NpcVoiceMoment::Attack)
        );
        assert_eq!(
            npc_voice_moment_from_concept("zombie.pain"),
            Some(NpcVoiceMoment::Pain)
        );
        assert_eq!(
            npc_voice_moment_from_concept("zombie.death"),
            Some(NpcVoiceMoment::Death)
        );
        assert_eq!(
            npc_voice_moment_from_concept("turret.deploy"),
            Some(NpcVoiceMoment::Deploy)
        );
        assert_eq!(
            npc_voice_moment_from_concept("turret.retract"),
            Some(NpcVoiceMoment::Retract)
        );
        assert_eq!(npc_voice_moment_from_concept("turret.wave"), None);
    }

    #[test]
    fn npc_voice_moment_claims_dedup_within_window_and_reset_after() {
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        let npc = EntityId(77);
        assert!(audio.npc_voice_claim(npc, NpcVoiceMoment::Pain));
        assert!(!audio.npc_voice_claim(npc, NpcVoiceMoment::Pain));
        assert!(audio.npc_voice_claim(npc, NpcVoiceMoment::Attack));
        assert!(audio.npc_voice_claim(EntityId(78), NpcVoiceMoment::Pain));
        audio.map_time = NPC_VOICE_DEDUP_SECS + 0.01;
        assert!(audio.npc_voice_claim(npc, NpcVoiceMoment::Pain));
    }

    #[test]
    fn soundscape_dsp_ids_and_layer_gains_are_documented_approximations() {
        assert_eq!(soundscape_dsp_preset(None), DspPreset::Off);
        assert_eq!(soundscape_dsp_preset(Some(0)), DspPreset::Off);
        assert_eq!(soundscape_dsp_preset(Some(-3)), DspPreset::Off);
        assert_eq!(soundscape_dsp_preset(Some(1)), DspPreset::Generic);
        assert_eq!(soundscape_dsp_preset(Some(19)), DspPreset::ConcreteLarge);
        assert_eq!(soundscape_dsp_preset(Some(25)), DspPreset::CavernLarge);
        assert_eq!(soundscape_dsp_preset(Some(999)), DspPreset::Generic);

        let base = SoundscapeLoop {
            wave: "sound/test.wav".to_string(),
            volume: 0.8,
            pitch: 100.0,
            attenuation: 0.0,
            position: 0,
            position_mode: SoundscapePosition::Ambient,
            sound_level_db: None,
            suppress_on_restore: false,
        };
        let expected = 0.8 * SOUNDSCAPE_BED_GAIN;
        assert!((soundscape_layer_gain(&base) - expected).abs() < 1e-6);
        let normal = SoundscapeLoop {
            attenuation: 0.8,
            ..base.clone()
        };
        assert!((soundscape_layer_gain(&normal) - expected).abs() < 1e-6);
        let idle = SoundscapeLoop {
            attenuation: 2.0,
            ..base.clone()
        };
        assert!((soundscape_layer_gain(&idle) - expected * 0.4).abs() < 1e-6);
        let silent = SoundscapeLoop {
            volume: 0.0,
            ..base.clone()
        };
        assert_eq!(soundscape_layer_gain(&silent), 0.0);
    }

    #[test]
    fn speaker_candidates_and_missing_content_schedule_expected_reasons() {
        let mut entity = test_sound_entity("scripted_sentence", "");
        entity.sentence = "GMan_Exit01".to_string();
        entity.message = "HealthKit.Touch".to_string();
        entity.concept = "BGetOutNag".to_string();
        assert_eq!(
            speaker_sound_candidates(&entity),
            vec!["GMan_Exit01", "HealthKit.Touch", "BGetOutNag"]
        );
        entity.sentence.clear();
        entity.message.clear();
        assert_eq!(speaker_sound_candidates(&entity), vec!["BGetOutNag"]);
        assert!(speaker_sound_candidates(&test_sound_entity("env_speaker", "")).is_empty());

        // Missing content still logs the chosen speaker/scripted_sentence
        // candidate with the dedicated reason (offline null backend).
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        let mut speaker = test_sound_entity("env_speaker", "");
        speaker.concept = "BGetOutNag".to_string();
        audio.sound_entities.insert("spk".to_string(), speaker);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("spk", "TurnOn", "");
        let entry = audio.schedule_log().last().expect("speaker schedule");
        assert_eq!(entry.reason, "world.speaker");
        assert_eq!(entry.requested, "BGetOutNag");
        assert!(!entry.played);

        let mut sentence = test_sound_entity("scripted_sentence", "");
        sentence.sentence = "GMan_Exit01".to_string();
        audio.sound_entities.insert("sen".to_string(), sentence);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("sen", "BeginSequence", "");
        let entry = audio.schedule_log().last().expect("sentence schedule");
        assert_eq!(entry.reason, "world.scripted_sentence");
        assert_eq!(entry.requested, "GMan_Exit01");
        assert_eq!(entry.wave, None);

        // Ambient volume/pitch inputs update stored state even offline.
        let ambient = test_sound_entity("ambient_generic", "ambient/atmosphere/indoor2.wav");
        audio.sound_entities.insert("amb".to_string(), ambient);
        audio.handle_sound_entity_input("amb", "Volume", "0.25");
        assert!((audio.sound_entities["amb"].volume - 0.25).abs() < 1e-6);
        audio.handle_sound_entity_input("amb", "Pitch", "125");
        assert!((audio.sound_entities["amb"].pitch.unwrap() - 1.25).abs() < 1e-6);
    }

    #[test]
    fn content_gated_soundscape_dsp_volume_loops_and_crossfade() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_canals_01.bsp");
        let gameplay = Gameplay::new(&bytes, None, "d1_canals_01").expect("gameplay");
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let listener = Listener::from_eye(Vec3::ZERO, Vec3::X);

        // Shipped soundscapes exercise parsed dsp ids and dsp_volume.
        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(1),
            name: "automatic_dialog".to_string(),
            origin: Vec3::ZERO,
            radius: 512.0,
            positions: [None; 4],
        }];
        audio.update_soundscape(listener, &gameplay);
        assert_eq!(audio.active_soundscape, Some(EntityId(1)));
        {
            let mixer = audio.mixer.lock().unwrap();
            assert_eq!(mixer.dsp_preset(), DspPreset::Generic);
            assert!((mixer.dsp_wet_scale() - 0.5).abs() < 1e-6);
        }

        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(2),
            name: "automatic".to_string(),
            origin: Vec3::ZERO,
            radius: 512.0,
            positions: [None; 4],
        }];
        audio.update_soundscape(listener, &gameplay);
        assert_eq!(audio.active_soundscape, Some(EntityId(2)));
        {
            let mixer = audio.mixer.lock().unwrap();
            assert_eq!(mixer.dsp_preset(), DspPreset::Generic);
            assert!((mixer.dsp_wet_scale() - 1.0).abs() < 1e-6);
        }

        // GenericIndoor has a real looping bed; switch to GenericOutdoor
        // (dsp 19 ConcreteLarge) and verify old layers fade while new ones
        // ramp in from silence with the target DSP applied smoothly.
        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(3),
            name: "GenericIndoor".to_string(),
            origin: Vec3::ZERO,
            radius: 512.0,
            positions: [None; 4],
        }];
        audio.clear_schedule_log();
        audio.update_soundscape(listener, &gameplay);
        assert_eq!(audio.active_soundscape, Some(EntityId(3)));
        assert_eq!(audio.mixer.lock().unwrap().dsp_preset(), DspPreset::Generic);
        assert!(
            !audio.soundscape_loops.is_empty(),
            "GenericIndoor must start its looping bed"
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|entry| entry.reason == "ambient.soundscape" && entry.played),
            "soundscape loop decoded: {:?}",
            audio.schedule_log()
        );
        let old_layers = audio.soundscape_loops.clone();
        assert!(
            old_layers
                .iter()
                .all(|id| audio.mixer.lock().unwrap().voice_active(*id))
        );

        let outdoor_eye = Vec3::new(2000.0, 0.0, 0.0);
        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(4),
            name: "GenericOutdoor".to_string(),
            origin: outdoor_eye,
            radius: 512.0,
            positions: [None; 4],
        }];
        audio.clear_schedule_log();
        let outdoor_listener = Listener::from_eye(outdoor_eye, Vec3::X);
        audio.update_soundscape(outdoor_listener, &gameplay);
        assert_eq!(audio.active_soundscape, Some(EntityId(4)));
        assert_eq!(
            audio.mixer.lock().unwrap().dsp_preset(),
            DspPreset::ConcreteLarge
        );
        assert!(
            !audio.soundscape_loops.is_empty(),
            "GenericOutdoor must start its looping layers"
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|entry| entry.reason == "ambient.soundscape" && entry.played)
        );
        {
            let mixer = audio.mixer.lock().unwrap();
            assert!(
                old_layers.iter().any(|id| mixer.voice_active(*id)),
                "crossfade must fade old layers out instead of hard-stopping"
            );
            for id in &audio.soundscape_loops {
                let gain = mixer.voice_gain(*id).expect("new loop active");
                assert!(
                    (0.0..0.01).contains(&gain),
                    "new soundscape layer should start near silence and fade in, gain {gain}"
                );
            }
        }

        // Leaving all soundscape radii fades layers out and targets DSP Off.
        let far = Listener::from_eye(Vec3::new(50_000.0, 0.0, 0.0), Vec3::X);
        audio.clear_schedule_log();
        audio.update_soundscape(far, &gameplay);
        assert_eq!(audio.active_soundscape, None);
        assert_eq!(audio.mixer.lock().unwrap().dsp_preset(), DspPreset::Off);
        assert!(
            old_layers
                .iter()
                .all(|id| audio.mixer.lock().unwrap().voice_active(*id))
        );
    }

    #[test]
    fn content_gated_npc_voice_speaker_and_scripted_sentence_route_once() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_canals_01.bsp");
        let mut gameplay = Gameplay::new(&bytes, None, "d1_canals_01").expect("gameplay");
        let turret_id = EntityId(9001);
        let zombie_id = EntityId(9002);
        gameplay.npc_world_mut().spawn_npc(
            turret_id,
            NpcClass::TurretFloor,
            Vec3::new(100.0, 0.0, 0.0),
            0.0,
            None,
            "voice_test_turret",
        );
        gameplay.npc_world_mut().spawn_npc(
            zombie_id,
            NpcClass::Zombie,
            Vec3::new(200.0, 0.0, 0.0),
            0.0,
            None,
            "voice_test_zombie",
        );
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());

        // env_speaker TurnOn concept -> shipped G-Man alias, one voice hook.
        let mut speaker = test_sound_entity("env_speaker", "");
        speaker.concept = "GMan_02".to_string();
        audio
            .sound_entities
            .insert("speaker_test".to_string(), speaker);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("speaker_test", "TurnOn", "");
        let entry = audio.schedule_log().last().expect("speaker scheduled");
        assert_eq!(entry.reason, "world.speaker");
        assert_eq!(entry.requested, "GMan_02");
        assert!(entry.played, "speaker decoded: {entry:?}");
        assert_eq!(
            entry.wave.as_deref(),
            Some("sound/vo/gman_misc/gman_02.wav")
        );

        // scripted_sentence BeginSequence -> sentence hook.
        let mut sentence = test_sound_entity("scripted_sentence", "");
        sentence.sentence = "GMan_Exit01".to_string();
        audio
            .sound_entities
            .insert("sentence_test".to_string(), sentence);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("sentence_test", "BeginSequence", "");
        let entry = audio.schedule_log().last().expect("sentence scheduled");
        assert_eq!(entry.reason, "world.scripted_sentence");
        assert_eq!(entry.requested, "GMan_Exit01");
        assert!(entry.played, "sentence decoded: {entry:?}");

        // Turret deploy/retract voice concepts are newly routed.
        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: turret_id,
                name: "voice_test_turret".to_string(),
                concept: "turret.deploy".to_string(),
            },
            &gameplay,
        );
        let entry = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "gameplay.npc_voice")
            .expect("deploy voice scheduled");
        assert_eq!(entry.requested, "NPC_FloorTurret.Deploy");
        assert!(entry.played, "deploy decoded: {entry:?}");

        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: turret_id,
                name: "voice_test_turret".to_string(),
                concept: "turret.retract".to_string(),
            },
            &gameplay,
        );
        let entry = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "gameplay.npc_voice")
            .expect("retract voice scheduled");
        assert_eq!(entry.requested, "NPC_FloorTurret.Retract");
        assert!(entry.played, "retract decoded: {entry:?}");

        // Dedicated pain event followed by its Voice concept plays once.
        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::NpcDamaged {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                amount: 5.0,
                health: 50.0,
            },
            &gameplay,
        );
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                concept: "zombie.pain".to_string(),
            },
            &gameplay,
        );
        assert_eq!(
            audio
                .schedule_log()
                .iter()
                .filter(|entry| entry.reason == "gameplay.npc_pain")
                .count(),
            1,
            "pain should play once: {:?}",
            audio.schedule_log()
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .all(|entry| entry.reason != "gameplay.npc_voice"),
            "voice pain must not duplicate the pain event: {:?}",
            audio.schedule_log()
        );

        // Dedicated attack event followed by Voice attack plays once too.
        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::NpcAttack {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                kind: AttackKind::Melee,
                damage: 5.0,
                health_after: 80.0,
            },
            &gameplay,
        );
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                concept: "zombie.attack".to_string(),
            },
            &gameplay,
        );
        assert_eq!(
            audio
                .schedule_log()
                .iter()
                .filter(|entry| entry.reason == "gameplay.npc_attack")
                .count(),
            1,
            "attack should play once: {:?}",
            audio.schedule_log()
        );
        assert!(
            audio
                .schedule_log()
                .iter()
                .all(|entry| entry.reason != "gameplay.npc_voice"),
            "voice attack must not duplicate attack: {:?}",
            audio.schedule_log()
        );

        // After the dedup window, standalone voice concepts route normally.
        audio.map_time += NPC_VOICE_DEDUP_SECS + 0.1;
        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                concept: "zombie.pain".to_string(),
            },
            &gameplay,
        );
        let entry = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "gameplay.npc_voice")
            .expect("standalone pain voice scheduled");
        assert_eq!(entry.requested, "Zombie.Pain");
        assert!(entry.played, "pain voice decoded: {entry:?}");

        audio.map_time += NPC_VOICE_DEDUP_SECS + 0.1;
        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::Voice {
                npc: zombie_id,
                name: "voice_test_zombie".to_string(),
                concept: "zombie.alert".to_string(),
            },
            &gameplay,
        );
        let entry = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "gameplay.npc_voice")
            .expect("standalone alert voice scheduled");
        assert_eq!(entry.requested, "Zombie.Alert");
        assert!(entry.played, "alert voice decoded: {entry:?}");
    }

    #[test]
    fn content_gated_ambient_volume_ramp_and_fadeout_use_mixer_fades() {
        let Some(root) = content_root() else {
            return;
        };
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let mut ambient = test_sound_entity("ambient_generic", "ambient/atmosphere/indoor2.wav");
        ambient.volume = 0.8;
        audio.sound_entities.insert("amb_test".to_string(), ambient);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("amb_test", "PlaySound", "");
        let entry = audio.schedule_log().last().expect("ambient loop scheduled");
        assert!(entry.played, "ambient loop decoded: {entry:?}");
        let voice = *audio
            .ambient_voices
            .get("amb_test")
            .expect("looping ambient tracked");
        {
            let mixer = audio.mixer.lock().unwrap();
            assert!((mixer.voice_gain(voice).unwrap() - 0.8).abs() < 1e-6);
        }

        // Volume input stores the new volume and ramps the live voice.
        audio.handle_sound_entity_input("amb_test", "Volume", "0.25");
        assert!((audio.sound_entities["amb_test"].volume - 0.25).abs() < 1e-6);
        {
            let mut mixer = audio.mixer.lock().unwrap();
            let frames = (AMBIENT_VOLUME_RAMP_SECS * 48_000.0).ceil() as usize + 16;
            let mut out = vec![0.0f32; frames * 2];
            mixer.mix(&mut out, 2);
            assert!(
                (mixer.voice_gain(voice).unwrap() - 0.25).abs() < 1e-5,
                "volume ramp target reached, gain {:?}",
                mixer.voice_gain(voice)
            );
        }

        // FadeOut fades to silence then removes the voice from the mixer.
        audio.handle_sound_entity_input("amb_test", "FadeOut", "0.1");
        assert!(!audio.ambient_voices.contains_key("amb_test"));
        {
            let mut mixer = audio.mixer.lock().unwrap();
            assert!(
                mixer.voice_active(voice),
                "fadeout should still be audible immediately after input"
            );
            let frames = (0.1_f32 * 48_000.0).ceil() as usize + 32;
            let mut out = vec![0.0f32; frames * 2];
            mixer.mix(&mut out, 2);
            assert!(
                !mixer.voice_active(voice),
                "fadeout voice should be removed after its fade"
            );
            assert!(mixer.voice_gain(voice).is_none());
        }
    }

    #[test]
    fn content_gated_soundscript_rndwave_and_pitch_range_are_selected() {
        let Some(root) = content_root() else {
            return;
        };
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let resolved = audio
            .library
            .as_ref()
            .unwrap()
            .resolve("Zombie.Pain")
            .expect("Zombie.Pain soundscript");
        assert!(
            resolved.waves.len() >= 2,
            "Zombie.Pain should be a rndwave script: {:?}",
            resolved.waves
        );
        let (pitch_lo, pitch_hi) = resolved.pitch_ratio;
        assert!(pitch_lo < pitch_hi, "Zombie.Pain has a pitch range");
        let mut pitches = Vec::new();
        let mut waves = HashSet::new();
        for _ in 0..4 {
            audio.clear_schedule_log();
            assert!(audio.play_voice("Zombie.Pain", Some(Vec3::new(10.0, 0.0, 0.0))));
            let entry = &audio.schedule_log()[0];
            assert_eq!(entry.reason, "voice");
            assert_eq!(entry.requested, "Zombie.Pain");
            assert!(entry.played, "selected rndwave decoded: {entry:?}");
            let wave = entry.wave.clone().expect("selected wave");
            assert!(
                resolved.waves.contains(&wave),
                "selected {wave} from {:?}",
                resolved.waves
            );
            assert!(
                entry.pitch >= pitch_lo - 1e-5 && entry.pitch <= pitch_hi + 1e-5,
                "pitch {} outside {pitch_lo}..{pitch_hi}",
                entry.pitch
            );
            assert!((entry.volume - resolved.volume.0).abs() < 1e-4);
            waves.insert(wave);
            pitches.push(entry.pitch);
        }
        assert!(
            pitches.iter().any(|pitch| *pitch != pitches[0]),
            "pitch selection should vary across calls: {pitches:?}"
        );
        assert!(waves.len() >= 2, "rndwave selection should vary: {waves:?}");
    }

    #[test]
    fn content_gated_voice_concept_soundscripts_resolve_in_hl2_content() {
        let Some(root) = content_root() else {
            return;
        };
        let library = AudioLibrary::open(&root).expect("audio library");
        for class in NpcClass::ALL {
            for moment in [
                NpcVoiceMoment::Alert,
                NpcVoiceMoment::Attack,
                NpcVoiceMoment::Pain,
                NpcVoiceMoment::Death,
                NpcVoiceMoment::Deploy,
                NpcVoiceMoment::Retract,
            ] {
                let Some(name) = npc_voice_concept_sound(class, moment) else {
                    continue;
                };
                let resolved = library
                    .resolve(name)
                    .unwrap_or_else(|| panic!("{class:?} {moment:?}: {name} resolves"));
                assert!(
                    resolved.from_script && !resolved.waves.is_empty(),
                    "{name} should be a soundscript with waves"
                );
                if !name.starts_with("npc_citizen.") {
                    assert!(
                        resolved
                            .waves
                            .iter()
                            .any(|wave| library.read_wave_bytes(wave).is_some()),
                        "{name}: no existing wave in {:?}",
                        resolved.waves
                    );
                }
            }
            for kind in [AttackKind::Melee, AttackKind::Hitscan, AttackKind::Energy] {
                let name = npc_attack_sound(class, kind);
                let resolved = library
                    .resolve(name)
                    .unwrap_or_else(|| panic!("{class:?} {kind:?}: {name} resolves"));
                assert!(
                    resolved.from_script && !resolved.waves.is_empty(),
                    "{name} should be a soundscript with waves"
                );
                if !name.starts_with("npc_citizen.") {
                    assert!(
                        resolved
                            .waves
                            .iter()
                            .any(|wave| library.read_wave_bytes(wave).is_some()),
                        "{name}: no existing wave in {:?}",
                        resolved.waves
                    );
                }
            }
        }
    }

    #[test]
    fn soundscape_position_music_and_citizen_variant_helpers_are_deterministic() {
        assert!(sound_is_music("song0"));
        assert!(sound_is_music("d1_trainstation.RooftopMusic"));
        assert!(sound_is_music("music/hl2_song2.mp3"));
        assert!(sound_is_music("*#music/HL2_song1.mp3"));
        assert!(!sound_is_music("ambient/atmosphere/indoor2.wav"));

        assert_eq!(
            citizen_voice_variant(NpcVoiceMoment::Alert, 0),
            Some("npc_citizen.startle01")
        );
        assert_eq!(
            citizen_voice_variant(NpcVoiceMoment::Alert, 1),
            Some("npc_citizen.startle02")
        );
        assert_eq!(
            citizen_voice_variant(NpcVoiceMoment::Attack, 99),
            Some("npc_citizen.help01")
        );
        assert_eq!(
            citizen_voice_variant(NpcVoiceMoment::Death, 99),
            Some("npc_citizen.die")
        );
        assert_eq!(citizen_voice_variant(NpcVoiceMoment::Deploy, 0), None);
        let pain_scripts: HashSet<&str> = (0..9)
            .filter_map(|seed| citizen_voice_variant(NpcVoiceMoment::Pain, seed))
            .collect();
        assert_eq!(pain_scripts.len(), 9, "nine shipped pain response scripts");

        assert_eq!(
            gender_from_model("models/humans/group01/female_01.mdl", 0),
            CitizenGender::Female
        );
        assert_eq!(
            gender_from_model("models/humans/group01/male_04.mdl", 0),
            CitizenGender::Male
        );
        let fallback = gender_from_model("models/unknown.mdl", 9);
        assert_eq!(fallback, gender_from_model("models/unknown.mdl", 9));

        assert_eq!(normalized_occlusion(f32::NAN), 0.0);
        assert_eq!(normalized_occlusion(-1.0), 0.0);
        assert_eq!(normalized_occlusion(2.0), 1.0);
        let event = SoundEvent::new("test")
            .occlusion(0.5)
            .gender(CitizenGender::Female);
        assert_eq!(event.occlusion, 0.5);
        assert_eq!(event.gender, CitizenGender::Female);

        let positions = [
            Some(Vec3::new(10.0, 0.0, 0.0)),
            None,
            Some(Vec3::new(30.0, 0.0, 0.0)),
            None,
        ];
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Ambient, &positions, None),
            None
        );
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Slot(2), &positions, None),
            positions[2]
        );
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Slot(1), &positions, None),
            None
        );
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Random, &positions, Some(0)),
            positions[0]
        );
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Random, &positions, Some(1)),
            positions[2]
        );
        assert_eq!(
            soundscape_resolve_position(SoundscapePosition::Random, &[None; 4], Some(5)),
            None
        );
        assert_eq!(soundscape_spatial_max_distance(Some(75.0), 0.0), 1200.0);
        assert!(soundscape_spatial_max_distance(Some(0.0), 0.8) > 0.0);
        assert_eq!(soundscape_spatial_max_distance(None, 0.0), 0.0);
        assert!((soundscape_attenuation_gain(2.0) - 0.4).abs() < 1e-6);
        assert_eq!(soundscape_attenuation_gain(0.0), 1.0);
    }

    #[test]
    fn speaker_context_inputs_chain_and_dispatch_response_concept() {
        let mut audio = AudioSystem::new(None, AudioOptions::offline());
        let mut entity = test_sound_entity("env_speaker", "");
        entity.concept = "StartConcept".to_string();
        audio.sound_entities.insert("spk".to_string(), entity);
        audio.handle_sound_entity_input("spk", "AddContext", "playerhealth:100");
        audio.handle_sound_entity_input("spk", "AddContext", "Seed:42");
        assert_eq!(
            audio.sound_entities["spk"].context,
            vec![
                ("playerhealth".to_string(), "100".to_string()),
                ("seed".to_string(), "42".to_string())
            ]
        );
        audio.handle_sound_entity_input("spk", "AddContext", "seed:7");
        audio.handle_sound_entity_input("spk", "RemoveContext", "playerhealth");
        assert_eq!(
            audio.sound_entities["spk"].context,
            vec![("seed".to_string(), "7".to_string())]
        );
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("spk", "DispatchResponse", "BGetOutNag");
        assert_eq!(audio.sound_entities["spk"].concept, "BGetOutNag");
        let entry = audio.schedule_log().last().expect("speaker response log");
        assert_eq!(entry.reason, "world.speaker");
        assert_eq!(entry.requested, "BGetOutNag");
        audio.handle_sound_entity_input("spk", "ClearContext", "");
        assert!(audio.sound_entities["spk"].context.is_empty());
    }

    #[test]
    fn content_gated_soundscape_random_oneshots_and_spatial_layers() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_canals_01.bsp");
        let gameplay = Gameplay::new(&bytes, None, "d1_canals_01").expect("gameplay");
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        audio.set_random_seed(7);
        audio.start_map(Some(&gameplay), Vec3::ZERO);
        // Shipped env_soundscape position0..3 targetnames resolve to info_target
        // origins (e.g. d1_canals_citadel); bed behavior remains intact.
        let resolved_positions = audio
            .soundscape_entities
            .iter()
            .filter(|entity| entity.positions.iter().any(Option::is_some))
            .count();
        assert!(
            resolved_positions > 0,
            "map env_soundscape positional targets resolved"
        );
        assert!(
            audio.soundscape_entities.iter().any(|entity| entity
                .name
                .eq_ignore_ascii_case("d1_canals_citadel")
                && entity.positions.iter().any(Option::is_some)),
            "d1_canals_citadel positions resolve to info_target origins"
        );

        let listener = Listener::from_eye(Vec3::ZERO, Vec3::X);
        let slot_origins = [
            Some(Vec3::new(-400.0, 0.0, 0.0)),
            Some(Vec3::new(0.0, 400.0, 0.0)),
            Some(Vec3::new(400.0, 0.0, 0.0)),
            None,
        ];
        audio.active_soundscape = None;
        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(77),
            name: "coast.util_metalstress".to_string(),
            origin: Vec3::ZERO,
            radius: 512.0,
            positions: slot_origins,
        }];
        audio.clear_schedule_log();
        audio.update_soundscape(listener, &gameplay);
        assert_eq!(audio.active_soundscape, Some(EntityId(77)));
        assert_eq!(audio.soundscape_positions, slot_origins);
        assert!(!audio.soundscape_one_shots.is_empty());
        audio.clear_schedule_log();
        audio.tick_soundscape_one_shots(60.0, listener);
        let one_shots: Vec<ScheduledSound> = audio
            .schedule_log()
            .iter()
            .filter(|entry| entry.reason == "ambient.soundscape_random")
            .cloned()
            .collect();
        assert!(!one_shots.is_empty(), "playrandom one-shots scheduled");
        assert!(
            one_shots.iter().any(|entry| entry.played),
            "selected one-shot wave decoded: {one_shots:?}"
        );
        for entry in &one_shots {
            assert!(!entry.looping, "one-shots are non-looping");
            assert!(
                slot_origins
                    .iter()
                    .flatten()
                    .any(|origin| Some(*origin) == entry.position),
                "random position resolved to a configured slot: {:?}",
                entry.position
            );
            assert!(entry.volume > 0.0 && entry.volume.is_finite());
        }
        // Seeded selection repeats identically from the same map/seed state.
        audio.active_soundscape = None;
        audio.set_random_seed(7);
        audio.clear_schedule_log();
        audio.update_soundscape(listener, &gameplay);
        audio.tick_soundscape_one_shots(60.0, listener);
        let second_pass: Vec<(Option<String>, Option<Vec3>, f32)> = audio
            .schedule_log()
            .iter()
            .filter(|entry| entry.reason == "ambient.soundscape_random")
            .map(|entry| (entry.wave.clone(), entry.position, entry.volume))
            .collect();
        let first_pass: Vec<(Option<String>, Option<Vec3>, f32)> = one_shots
            .iter()
            .map(|entry| (entry.wave.clone(), entry.position, entry.volume))
            .collect();
        assert_eq!(
            first_pass, second_pass,
            "deterministic one-shot selection/positions from a fixed seed"
        );

        // Positional looping bed layer: GenericOutdoor's position "0" layer
        // spatializes at the configured slot origin while the ambient layer
        // stays 2D.
        audio.active_soundscape = None;
        audio.soundscape_entities = vec![SoundscapeEntity {
            id: EntityId(78),
            name: "GenericOutdoor".to_string(),
            origin: Vec3::ZERO,
            radius: 512.0,
            positions: [Some(Vec3::new(1000.0, 0.0, 0.0)), None, None, None],
        }];
        audio.clear_schedule_log();
        audio.update_soundscape(listener, &gameplay);
        let loops: Vec<ScheduledSound> = audio
            .schedule_log()
            .iter()
            .filter(|entry| entry.reason == "ambient.soundscape")
            .cloned()
            .collect();
        assert!(
            loops
                .iter()
                .any(|entry| entry.played && entry.position.is_none()),
            "2D bed layer preserved: {loops:?}"
        );
        assert!(
            loops
                .iter()
                .any(|entry| entry.played && entry.position == Some(Vec3::new(1000.0, 0.0, 0.0))),
            "position 0 layer spatialized at slot origin: {loops:?}"
        );
        let mixer = audio.mixer.lock().unwrap();
        assert!(
            audio
                .soundscape_loops
                .iter()
                .any(|id| mixer.voice_position(*id) == Some(Some(Vec3::new(1000.0, 0.0, 0.0)))),
            "mixer voice carries the positional slot origin"
        );
    }

    #[test]
    fn content_gated_citizen_voice_gender_variation_and_talker_speaker() {
        let Some(root) = content_root() else {
            return;
        };
        let map_path = root.join("hl2").join("maps").join("d1_canals_01.bsp");
        let bytes = std::fs::read(&map_path).expect("read d1_canals_01.bsp");
        let mut gameplay = Gameplay::new(&bytes, None, "d1_canals_01").expect("gameplay");
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        audio.set_random_seed(11);
        let female_id = EntityId(9101);
        let male_id = EntityId(9102);
        gameplay.npc_world_mut().spawn_npc(
            female_id,
            NpcClass::Citizen,
            Vec3::new(100.0, 0.0, 0.0),
            0.0,
            Some("models/humans/group01/female_01.mdl"),
            "citizen_female",
        );
        gameplay.npc_world_mut().spawn_npc(
            male_id,
            NpcClass::Citizen,
            Vec3::new(200.0, 0.0, 0.0),
            0.0,
            Some("models/humans/group01/male_01.mdl"),
            "citizen_male",
        );

        // Citizen female pain voices vary among shipped npc_citizen.painXX
        // scripts and expand $gender01 to the female01 directory.
        let mut pain_requests = HashSet::new();
        for i in 0..8 {
            audio.clear_schedule_log();
            audio.handle_gameplay_event(
                &GameplayEvent::NpcDamaged {
                    npc: female_id,
                    name: "citizen_female".to_string(),
                    amount: 2.0,
                    health: 50.0 - i as f32,
                },
                &gameplay,
            );
            let entry = audio
                .schedule_log()
                .iter()
                .find(|entry| entry.reason == "gameplay.npc_pain")
                .expect("citizen pain scheduled");
            assert!(
                entry.requested.starts_with("npc_citizen.pain"),
                "requested {}",
                entry.requested
            );
            assert!(entry.played, "female variant decoded: {entry:?}");
            let wave = entry.wave.as_deref().expect("female wave");
            assert!(
                wave.starts_with("sound/vo/npc/female01/"),
                "female placeholder expansion: {wave}"
            );
            pain_requests.insert(entry.requested.clone());
        }
        assert!(
            pain_requests.len() >= 2,
            "citizen pain response variation: {pain_requests:?}"
        );

        audio.clear_schedule_log();
        audio.handle_gameplay_event(
            &GameplayEvent::NpcDamaged {
                npc: male_id,
                name: "citizen_male".to_string(),
                amount: 2.0,
                health: 50.0,
            },
            &gameplay,
        );
        let male = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "gameplay.npc_pain")
            .expect("male pain scheduled");
        assert!(male.played, "male variant decoded: {male:?}");
        assert!(
            male.wave
                .as_deref()
                .is_some_and(|wave| wave.starts_with("sound/vo/npc/male01/")),
            "male placeholder expansion: {male:?}"
        );

        // Citizen alert voice also varies between startle01/startle02 while
        // keeping the existing per-NPC/moment dedup window.
        audio.map_time = 0.0;
        audio.clear_schedule_log();
        let mut alert_requests = HashSet::new();
        for _ in 0..4 {
            audio.map_time += NPC_VOICE_DEDUP_SECS + 0.1;
            audio.handle_gameplay_event(
                &GameplayEvent::NpcState {
                    npc: female_id,
                    name: "citizen_female".to_string(),
                    state: "alert".to_string(),
                },
                &gameplay,
            );
            if let Some(entry) = audio
                .schedule_log()
                .iter()
                .rfind(|entry| entry.reason == "gameplay.npc_alert")
            {
                assert!(entry.played, "alert decoded: {entry:?}");
                assert!(
                    entry
                        .wave
                        .as_deref()
                        .is_some_and(|wave| wave.starts_with("sound/vo/npc/female01/")),
                    "alert wave {:?}",
                    entry.wave
                );
                alert_requests.insert(entry.requested.clone());
            }
        }
        assert!(
            alert_requests.len() >= 2,
            "alert response variation: {alert_requests:?}"
        );

        // Talker rules wired to env_speaker concepts: terminal_pa sequential
        // `announce` picks pasystem_01 then pasystem_02 (the base game cut
        // those soundscripts, so selection is logged with no wave).
        let mut speaker = test_sound_entity("env_speaker", "");
        speaker.concept = "train_speaker".to_string();
        speaker.rulescript = "scripts/talker/terminal_pa.txt".to_string();
        audio
            .sound_entities
            .insert("pa_speaker".to_string(), speaker);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("pa_speaker", "TurnOn", "");
        let first = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "world.speaker")
            .cloned()
            .expect("talker speaker line 1");
        assert_eq!(first.requested, "Trainyard.pasystem_01");
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("pa_speaker", "TurnOn", "");
        let second = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "world.speaker")
            .cloned()
            .expect("talker speaker line 2");
        assert_eq!(second.requested, "Trainyard.pasystem_02");

        // scripted_sentence resolves simple sentences.txt entries to shipped
        // voice waves (`COMBINE_PAIN0` -> npc/combine_soldier/pain1.wav).
        let mut sentence = test_sound_entity("scripted_sentence", "");
        sentence.sentence = "COMBINE_PAIN0".to_string();
        audio
            .sound_entities
            .insert("sentence_line".to_string(), sentence);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("sentence_line", "BeginSequence", "");
        let entry = audio
            .schedule_log()
            .iter()
            .find(|entry| entry.reason == "world.scripted_sentence")
            .expect("scripted sentence scheduled");
        assert_eq!(entry.requested, "COMBINE_PAIN0");
        assert!(entry.played, "simple sentence decoded: {entry:?}");
        assert_eq!(
            entry.wave.as_deref(),
            Some("sound/npc/combine_soldier/pain1.wav")
        );
    }

    #[test]
    fn content_gated_music_ambient_fades_and_occlusion_hook() {
        let Some(root) = content_root() else {
            return;
        };
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let library = audio.library.as_ref().expect("audio library").scripts();
        assert!(library.len() > 1500);
        let audio_library = audio.library.as_ref().expect("audio library");
        for (name, expected_wave) in [
            ("song0", "sound/music/hl2_song0.mp3"),
            (
                "d1_trainstation.RooftopMusic",
                "sound/music/hl2_song27_trainstation2.mp3",
            ),
            ("song.d1_canals_05_shanty", "sound/music/hl2_song33.mp3"),
        ] {
            let resolved = audio_library
                .resolve(name)
                .unwrap_or_else(|| panic!("music script {name} resolves"));
            assert!(resolved.from_script, "{name} is a soundscript");
            assert_eq!(resolved.channel, SoundChannel::Static, "{name} channel");
            assert_eq!(resolved.waves[0], expected_wave);
            assert!(
                audio_library.read_wave_bytes(expected_wave).is_some(),
                "music wave {expected_wave} exists in shipped content"
            );
        }
        let raw = audio_library
            .resolve("music/hl2_song2.mp3")
            .expect("raw music path resolves");
        assert!(!raw.from_script);
        assert_eq!(raw.waves[0], "sound/music/hl2_song2.mp3");
        assert!(
            audio_library
                .read_wave_bytes("sound/music/hl2_song2.mp3")
                .is_some()
        );
        assert!(sound_is_music("song0"));

        let mut ambient = test_sound_entity("ambient_generic", "ambient/atmosphere/indoor2.wav");
        ambient.volume = 0.8;
        audio.sound_entities.insert("fade_amb".to_string(), ambient);
        audio.clear_schedule_log();
        audio.handle_sound_entity_input("fade_amb", "FadeIn", "0.05");
        let entry = audio
            .schedule_log()
            .last()
            .expect("ambient fade-in scheduled");
        assert_eq!(entry.reason, "world.ambient");
        assert!(entry.played, "ambient loop decoded: {entry:?}");
        let voice = *audio.ambient_voices.get("fade_amb").expect("fade voice");
        {
            let mixer = audio.mixer.lock().unwrap();
            let initial = mixer.voice_gain(voice).unwrap();
            assert!(
                (0.0..0.01).contains(&initial),
                "FadeIn starts near silence, gain {initial}"
            );
        }
        {
            let mut mixer = audio.mixer.lock().unwrap();
            let frames = (0.05_f32 * 48_000.0).ceil() as usize + 64;
            let mut out = vec![0.0f32; frames * 2];
            mixer.mix(&mut out, 2);
            let gain = mixer.voice_gain(voice).unwrap();
            assert!(
                (gain - 0.8).abs() < 1e-4,
                "FadeIn reaches stored volume, gain {gain}"
            );
        }
        // Re-running FadeIn on an active loop restarts from near silence and
        // ramps smoothly back to the target (no hard jump).
        audio.handle_sound_entity_input("fade_amb", "FadeIn", "0.05");
        {
            let mixer = audio.mixer.lock().unwrap();
            let gain = mixer.voice_gain(voice).unwrap();
            assert!((0.0..0.01).contains(&gain), "FadeIn restarts soft {gain}");
        }
        audio.handle_sound_entity_input("fade_amb", "FadeOut", "0.05");
        assert!(!audio.ambient_voices.contains_key("fade_amb"));
        {
            let mut mixer = audio.mixer.lock().unwrap();
            let frames = (0.05_f32 * 48_000.0).ceil() as usize + 64;
            let mut out = vec![0.0f32; frames * 2];
            mixer.mix(&mut out, 2);
            assert!(!mixer.voice_active(voice), "FadeOut removes voice");
        }

        // Map music entity probe: d1_canals_05's `music_shanty` is a
        // start-silent, non-looping ambient_generic with a dot-named
        // music soundscript that resolves to a shipped MP3.
        let map_path = root.join("hl2").join("maps").join("d1_canals_05.bsp");
        let map_bytes = std::fs::read(&map_path).expect("read d1_canals_05.bsp");
        let gameplay = Gameplay::new(&map_bytes, None, "d1_canals_05").expect("gameplay");
        audio.start_map(Some(&gameplay), Vec3::ZERO);
        let music = audio
            .sound_entities
            .values()
            .find(|entity| entity.name == "music_shanty")
            .expect("d1_canals_05 music entity registered");
        assert_eq!(music.message, "song.d1_canals_05_shanty");
        assert!(music.not_looped, "music spawnflags 32 = not looped");
        assert!(
            !music.starts_active,
            "music start-silent waits for PlaySound"
        );
        let resolved = audio
            .library
            .as_ref()
            .unwrap()
            .resolve(&music.message)
            .expect("map music script resolves");
        assert_eq!(resolved.waves[0], "sound/music/hl2_song33.mp3");

        // Optional occlusion/obstruction API hook: SoundEvent carries a
        // caller-supplied factor and set_voice_occlusion updates live voices.
        audio.clear_schedule_log();
        let voice = audio
            .play_sound_event(&SoundEvent::new("HealthKit.Touch").occlusion(0.75))
            .expect("occluded voice");
        let entry = audio.schedule_log().last().expect("occluded schedule");
        assert!((entry.occlusion - 0.75).abs() < 1e-6);
        assert_eq!(
            audio.mixer.lock().unwrap().voice_occlusion(voice),
            Some(0.75)
        );
        assert!(audio.set_voice_occlusion(voice, 0.25));
        assert_eq!(
            audio.mixer.lock().unwrap().voice_occlusion(voice),
            Some(0.25)
        );
        assert!(audio.set_voice_occlusion(voice, 0.0));
        assert_eq!(
            audio.mixer.lock().unwrap().voice_occlusion(voice),
            Some(0.0)
        );
    }
}
