//! App-side audio director: owns the `engine-audio` mixer/backend/library,
//! maps combat + gameplay events to real HL2 soundscripts/waves, drives
//! ambient_generic loops, env_soundscape beds, door/button/item/breakable
//! sounds, NPC sounds and G-Man voice lines.
//!
//! Kept in its own module so main.rs edits stay small; parallel branches can
//! call the public [`AudioSystem::play_sound_event`],
//! [`AudioSystem::play_voice`] and [`AudioSystem::play_sound`] API directly.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use engine_ai::{AttackKind, NpcClass};
use engine_audio::{
    AudioLibrary, AudioOutput, BackendStatus, DEFAULT_REF_DISTANCE, FalloffMode, Listener, Mixer,
    PlayRequest, ResolvedSound, SoundChannel, VoiceId, gman_alias_wave, gman_cycle_alias,
    is_gman_voice, start_output,
};
use engine_combat::{CombatEvent, SurfaceKind, WeaponCatalog, WeaponId};
use engine_core::ids::EntityId;
use engine_entities::{DoorState, EntitySnapshot};
use glam::Vec3;

use crate::combat::AppCombat;
use crate::gameplay::{Gameplay, GameplayEvent};

const MAX_SCHEDULE_LOG: usize = 256;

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
    pub played: bool,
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
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct MoverTrack {
    door_state: Option<DoorState>,
    pressing: bool,
    moving: bool,
}

pub struct AudioSystem {
    no_audio: bool,
    /// Whether `restart_device` may open a real output device (false in
    /// offline tests even when `--no-audio` is not set).
    use_device: bool,
    library: Option<AudioLibrary>,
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
    gman_watchers: Vec<GmanWatcher>,
    choreo_gman: HashMap<String, Vec3>,
    soundscape_entities: Vec<SoundscapeEntity>,
    active_soundscape: Option<EntityId>,
    soundscape_loops: Vec<VoiceId>,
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
                gman_watchers: Vec::new(),
                choreo_gman: HashMap::new(),
                soundscape_entities: Vec::new(),
                active_soundscape: None,
                soundscape_loops: Vec::new(),
                mover_states: HashMap::new(),
                gameplay_event_cursor: 0,
                map_time: 0.0,
                gman_line_index: 0,
            };
        }
        let library = match content {
            Some(root) => match AudioLibrary::open(root) {
                Ok(lib) => Some(lib),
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
            gman_watchers: Vec::new(),
            choreo_gman: HashMap::new(),
            soundscape_entities: Vec::new(),
            active_soundscape: None,
            soundscape_loops: Vec::new(),
            mover_states: HashMap::new(),
            gameplay_event_cursor: 0,
            map_time: 0.0,
            gman_line_index: 0,
        };
        audio.apply_gain();
        audio.log_summary();
        audio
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

    /// Restart the output device (`snd_restart`): stops active voices,
    /// reopens the device (or falls back to null) and restarts map ambient
    /// loops on the next update.
    pub fn restart_device(&mut self) {
        if self.no_audio {
            eprintln!("[audio] snd_restart: audio disabled (--no-audio)");
            return;
        }
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .stop_all();
        self.ambient_voices.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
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
            self.trigger_sound_entity(&key);
        }
    }

    /// Install/clear per-map audio state when a map is loaded.
    pub fn start_map(&mut self, gameplay: Option<&Gameplay>, listener_eye: Vec3) {
        self.sound_entities.clear();
        self.ambient_voices.clear();
        self.gman_watchers.clear();
        self.choreo_gman.clear();
        self.soundscape_entities.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
        self.mover_states.clear();
        self.gameplay_event_cursor = 0;
        self.map_time = 0.0;
        if self.no_audio {
            return;
        }
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .stop_all();
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .set_listener(Listener::from_eye(listener_eye, Vec3::X));
        let Some(gameplay) = gameplay else {
            return;
        };
        let entities = gameplay.entities().entities().to_vec();
        let mut gman_origins: HashMap<String, Vec3> = HashMap::new();
        let mut ambient_to_start: Vec<String> = Vec::new();
        for entity in &entities {
            let classname = entity.classname.as_str();
            if classname == "npc_gman" {
                let name = entity.targetname.trim().to_ascii_lowercase();
                if !name.is_empty() {
                    gman_origins.insert(name.clone(), entity.origin);
                }
                self.gman_watchers.push(GmanWatcher {
                    name,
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
                    self.sound_entities.insert(
                        target_key.clone(),
                        SoundEntity {
                            id: entity.id,
                            name: entity.targetname.trim().to_string(),
                            classname: classname.to_string(),
                            message,
                            sentence,
                            concept,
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
                        self.soundscape_entities.push(SoundscapeEntity {
                            id: entity.id,
                            name,
                            origin: entity.origin,
                            radius,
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
            self.trigger_sound_entity(&key);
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
            for event in &events {
                self.handle_gameplay_event(event, gameplay);
            }
            self.poll_movers(gameplay);
            self.update_soundscape(listener, gameplay);
            self.update_gman(listener);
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
    ) -> Option<VoiceId> {
        if self.no_audio || resolved.waves.is_empty() {
            return None;
        }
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
                    played: false,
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
            .falloff(FalloffMode::Linear);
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
            played: voice.is_some(),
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
            ),
            None => {
                self.record_schedule(ScheduledSound {
                    reason: event.reason,
                    requested: event.name.clone(),
                    wave: None,
                    position: event.position,
                    looping: event.looping,
                    volume: event.volume,
                    played: false,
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
        self.mixer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .stop_all();
        self.ambient_voices.clear();
        self.soundscape_loops.clear();
        self.active_soundscape = None;
    }

    // ---- gameplay helpers ------------------------------------------------

    fn trigger_sound_entity(&mut self, key: &str) {
        let Some(entity) = self.sound_entities.get(key).cloned() else {
            return;
        };
        if entity.classname == "ambient_generic" {
            if !entity.message.is_empty() {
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
                if looping {
                    // Restarting/re-triggering an ambient_generic loop must
                    // not leave the previous voice untracked and overlapping.
                    if let Some(old) = self.ambient_voices.remove(key) {
                        self.mixer
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .stop(old);
                    }
                }
                let voice = self.play_sound_event(&event);
                if looping {
                    if let Some(id) = voice {
                        self.ambient_voices.insert(key.to_string(), id);
                    }
                }
            }
        } else if !entity.sentence.is_empty() {
            self.play_voice(&entity.sentence, Some(entity.origin));
        } else if !entity.message.is_empty() {
            let position = Some(entity.origin);
            self.play_sound_event(
                &SoundEvent::new(entity.message.clone())
                    .at_opt(position)
                    .channel(SoundChannel::Voice)
                    .reason("world.speaker"),
            );
        }
    }

    fn stop_entity_sound(&mut self, key: &str) {
        if let Some(id) = self.ambient_voices.remove(key) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(id);
        }
    }

    fn play_world_sound(
        &mut self,
        name: &str,
        position: Option<Vec3>,
        reason: &'static str,
        volume: f32,
    ) -> Option<VoiceId> {
        self.play_sound_event(
            &SoundEvent::new(name)
                .at_opt(position)
                .volume(volume)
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
            CombatEvent::ProjectileFired { .. }
            | CombatEvent::ScopeToggled { .. }
            | CombatEvent::PhysicsGunPulse { .. } => {}
        }
    }

    fn handle_gameplay_event(&mut self, event: &GameplayEvent, gameplay: &Gameplay) {
        match event {
            GameplayEvent::EntityOutput {
                caller,
                output,
                target,
                input,
                ..
            } => {
                self.handle_entity_output(*caller, output, target, input, gameplay);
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
                let name = match (info.class, kind) {
                    (NpcClass::Zombie | NpcClass::FastZombie | NpcClass::ZombieTorso, _) => {
                        "Zombie.AttackHit"
                    }
                    (NpcClass::Combine | NpcClass::Metropolice, AttackKind::Hitscan) => {
                        "Weapon_SMG1.NPC_Single"
                    }
                    (NpcClass::Combine | NpcClass::Metropolice, _) => "NPC_Combine.WeaponBash",
                    (NpcClass::Headcrab, _) => "NPC_HeadCrab.Bite",
                    (NpcClass::Antlion, _) => "NPC_Antlion.MeleeAttackSingle",
                    (NpcClass::PoisonZombie | NpcClass::Vortigaunt, _) => "NPC_Vortigaunt.Zap",
                    (NpcClass::TurretFloor, _) => "Weapon_SMG1.NPC_Single",
                    (NpcClass::Manhack | NpcClass::Rollermine, _) => "NPC_Manhack.Charge",
                    (NpcClass::Citizen, _) => "NPC_Citizen.Alert",
                    (
                        NpcClass::Helicopter
                        | NpcClass::Gunship
                        | NpcClass::Strider
                        | NpcClass::Dropship,
                        _,
                    ) => "NPC_Combine.WeaponBash",
                };
                self.play_world_sound(name, Some(info.position), "gameplay.npc_attack", 1.0);
            }
            GameplayEvent::NpcDamaged { npc, health, .. } => {
                if *health <= 0.0 {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                self.play_world_sound(
                    npc_pain_sound(info.class),
                    Some(info.position),
                    "gameplay.npc_pain",
                    1.0,
                );
            }
            GameplayEvent::NpcDied {
                class, position, ..
            } => {
                let Some(class) = npc_class_from_label(class) else {
                    return;
                };
                let pos = Vec3::from_array(*position) + Vec3::Z * 30.0;
                self.play_world_sound(npc_die_sound(class), Some(pos), "gameplay.npc_death", 1.0);
            }
            GameplayEvent::NpcState { npc, state, .. } => {
                if !state.eq_ignore_ascii_case("alert") {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                self.play_world_sound(
                    npc_alert_sound(info.class),
                    Some(info.position),
                    "gameplay.npc_alert",
                    1.0,
                );
            }
            GameplayEvent::Voice { npc, concept, .. } => {
                if !concept.eq_ignore_ascii_case("attack") {
                    return;
                }
                let Some(info) = npc_info(gameplay, *npc) else {
                    return;
                };
                let name = match info.class {
                    NpcClass::Zombie
                    | NpcClass::FastZombie
                    | NpcClass::PoisonZombie
                    | NpcClass::ZombieTorso => "Zombie.Attack",
                    NpcClass::Combine | NpcClass::Metropolice | NpcClass::TurretFloor => {
                        "NPC_MetroPolice.Alert"
                    }
                    NpcClass::Headcrab => "NPC_Headcrab.Attack",
                    NpcClass::Antlion => "NPC_Antlion.MeleeAttack",
                    NpcClass::Citizen => "NPC_Citizen.Alert",
                    NpcClass::Vortigaunt => "NPC_Vortigaunt.Alert",
                    NpcClass::Manhack => "NPC_Manhack.Charge",
                    NpcClass::Rollermine => "NPC_RollerMine.Hurt",
                    NpcClass::Helicopter
                    | NpcClass::Gunship
                    | NpcClass::Strider
                    | NpcClass::Dropship => "NPC_MetroPolice.Alert",
                };
                self.play_world_sound(name, Some(info.position), "gameplay.npc_voice", 1.0);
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

        // Sound entity targeted by an input (ambient_generic PlaySound/StopSound/...).
        if self.sound_entities.contains_key(&target_lower) {
            if input_lower.contains("stop") {
                self.stop_entity_sound(&target_lower);
            } else if matches!(
                input_lower.as_str(),
                "playsound" | "startsound" | "play" | "togglesound" | "enable" | "trigger"
            ) && input_lower != "kill"
            {
                if input_lower == "togglesound" && self.ambient_voices.contains_key(&target_lower) {
                    self.stop_entity_sound(&target_lower);
                } else {
                    self.trigger_sound_entity(&target_lower);
                }
            }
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
        let mut best: Option<(EntityId, String, f32)> = None;
        for entity in &self.soundscape_entities {
            let radius = if entity.radius > 1.0 {
                entity.radius
            } else {
                512.0
            };
            let distance = (entity.origin - listener.position).length();
            if distance <= radius && best.as_ref().is_none_or(|(_, _, d)| distance < *d) {
                best = Some((entity.id, entity.name.clone(), distance));
            }
        }
        let new_id = best.as_ref().map(|(id, _, _)| *id);
        if new_id == self.active_soundscape {
            return;
        }
        for id in self.soundscape_loops.drain(..) {
            self.mixer
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .stop(id);
        }
        self.active_soundscape = new_id;
        let Some((_, name, _)) = best else {
            return;
        };
        let loops = self
            .library
            .as_ref()
            .map(|lib| lib.soundscapes().loops_for(&name))
            .unwrap_or_default();
        if loops.is_empty() {
            return;
        }
        let mut started = 0usize;
        for looping in loops {
            let resolved = ResolvedSound::from_wave("soundscape", looping.wave.clone());
            let voice = self.play_resolved(
                resolved,
                None,
                looping.volume * 0.35,
                true,
                Some(SoundChannel::Static),
                Some(looping.pitch / 100.0),
                None,
                "ambient.soundscape",
            );
            if let Some(id) = voice {
                self.soundscape_loops.push(id);
                started += 1;
            }
        }
        eprintln!(
            "[audio] soundscape: {name} ({started}/{} loops playing)",
            self.soundscape_loops.len()
        );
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
}

fn npc_info(gameplay: &Gameplay, id: EntityId) -> Option<NpcInfo> {
    gameplay.npc_world().npc(id).map(|npc| NpcInfo {
        class: npc.class,
        position: npc.position + Vec3::Z * 40.0,
    })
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

fn npc_pain_sound(class: NpcClass) -> &'static str {
    match class {
        NpcClass::Zombie
        | NpcClass::FastZombie
        | NpcClass::PoisonZombie
        | NpcClass::ZombieTorso => "Zombie.Pain",
        NpcClass::Combine | NpcClass::Metropolice | NpcClass::TurretFloor => "NPC_MetroPolice.Pain",
        NpcClass::Headcrab => "NPC_HeadCrab.Pain",
        NpcClass::Antlion => "NPC_Antlion.Pain",
        NpcClass::Citizen => "NPC_Citizen.Pain",
        NpcClass::Vortigaunt => "NPC_Vortigaunt.Pain",
        NpcClass::Manhack => "NPC_Manhack.Pain",
        NpcClass::Rollermine => "NPC_RollerMine.Pain",
        NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Strider | NpcClass::Dropship => {
            "NPC_MetroPolice.Pain"
        }
    }
}

fn npc_die_sound(class: NpcClass) -> &'static str {
    match class {
        NpcClass::Zombie
        | NpcClass::FastZombie
        | NpcClass::PoisonZombie
        | NpcClass::ZombieTorso => "Zombie.Die",
        NpcClass::Combine | NpcClass::Metropolice | NpcClass::TurretFloor => "NPC_MetroPolice.Die",
        NpcClass::Headcrab => "NPC_HeadCrab.Die",
        NpcClass::Antlion => "NPC_Antlion.Pain",
        NpcClass::Citizen => "NPC_Citizen.Die",
        NpcClass::Vortigaunt => "NPC_Vortigaunt.Die",
        NpcClass::Manhack => "NPC_Manhack.Die",
        NpcClass::Rollermine => "NPC_RollerMine.Die",
        NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Strider | NpcClass::Dropship => {
            "NPC_MetroPolice.Die"
        }
    }
}

fn npc_alert_sound(class: NpcClass) -> &'static str {
    match class {
        NpcClass::Zombie
        | NpcClass::FastZombie
        | NpcClass::PoisonZombie
        | NpcClass::ZombieTorso => "Zombie.Alert",
        NpcClass::Combine | NpcClass::Metropolice | NpcClass::TurretFloor => {
            "NPC_MetroPolice.Alert"
        }
        NpcClass::Headcrab => "NPC_HeadCrab.Alert",
        NpcClass::Antlion => "NPC_Antlion.Idle",
        NpcClass::Citizen => "NPC_Citizen.Alert",
        NpcClass::Vortigaunt => "NPC_Vortigaunt.Alert",
        NpcClass::Manhack => "NPC_Manhack.Charge",
        NpcClass::Rollermine => "NPC_RollerMine.Hurt",
        NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Strider | NpcClass::Dropship => {
            "NPC_MetroPolice.Alert"
        }
    }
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
}
