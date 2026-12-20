//! Source soundscape parser (`scripts/soundscapes_manifest.txt` and
//! `soundscapes*.txt`): extracts each soundscape's looping ambient layers,
//! `playrandom` one-shot layers, DSP tags and nested `playsoundscape`
//! references.
//!
//! Shipped HL2 scripts also use positional layers (`position` 0..=3 indexes
//! an `env_soundscape` entity's `position0..3` targetnames; `position
//! random` picks one of those targets). This module preserves that position
//! metadata, parses `soundlevel`/`soundmixer`/`suppress_on_restore`, and
//! provides a deterministic [`SoundscapeOneShotScheduler`] for `playrandom`.
//! The app layer maps the positions to world origins and keeps the existing
//! 2D bed behaviour when no positional target is authored.

use std::collections::HashMap;

use asset_kv::KvObject;
use engine_assets::AssetDb;

use crate::soundscript::{normalize_wave_path, parse_range, parse_sound_level};

pub const SOUNDSCAPE_MANIFEST_PATH: &str = "scripts/soundscapes_manifest.txt";

const FALLBACK_SOUNDSCAPE_FILES: &[&str] = &[
    "scripts/soundscapes.txt",
    "scripts/soundscapes_canals.txt",
    "scripts/soundscapes_klab.txt",
    "scripts/soundscapes_elab.txt",
    "scripts/soundscapes_streetwar.txt",
    "scripts/soundscapes_citadel.txt",
    "scripts/soundscapes_town.txt",
    "scripts/soundscapes_coast.txt",
    "scripts/soundscapes_prison.txt",
    "scripts/soundscapes_trainyard.txt",
];

/// Where a soundscape layer should be positioned relative to the active
/// `env_soundscape` entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum SoundscapePosition {
    /// No `position` key (or an invalid value): play as a 2D ambient bed.
    #[default]
    Ambient,
    /// Source `position "N"` key with `N` in `0..=3`: index into the
    /// entity's `position0..=3` targetnames.
    Slot(u8),
    /// Source `position "random"`: choose a deterministic random slot among
    /// the resolved positional targets (falls back to 2D when none exist).
    Random,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoundscapeLoop {
    pub wave: String,
    pub volume: f32,
    /// Source pitch units (100 = normal).
    pub pitch: f32,
    pub attenuation: f32,
    /// Legacy numeric `position` value (missing = `0`, `random` = `-1`).
    /// Prefer [`Self::position_mode`] for spatialization decisions.
    pub position: i32,
    /// Parsed position semantics; `Ambient` when the key was omitted.
    pub position_mode: SoundscapePosition,
    /// Optional `soundlevel` in dB (`SNDLVL_*` parsed); `None` when omitted.
    pub sound_level_db: Option<f32>,
    /// Source `suppress_on_restore` flag (parsed for completeness; the
    /// app's map transitions currently reset all voices).
    pub suppress_on_restore: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoundscapeRandom {
    /// Candidate waves from `rndwave`/`wave` (normalised `sound/...`).
    pub waves: Vec<String>,
    /// Linear volume range `(min, max)`.
    pub volume: (f32, f32),
    /// Source pitch range in Source units (`(100, 100)` = normal).
    pub pitch: (f32, f32),
    /// Delay interval between one-shots in seconds `(min, max)`.
    pub time: (f32, f32),
    pub attenuation: f32,
    pub sound_level_db: Option<f32>,
    pub position: SoundscapePosition,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SoundscapeSub {
    pub name: String,
    pub volume: f32,
    pub position: i32,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Soundscape {
    pub name: String,
    pub dsp: Option<i32>,
    pub dsp_volume: f32,
    /// Source `soundmixer` override (shipped `d3_citadel.silence_and_dialog`).
    pub sound_mixer: Option<String>,
    pub loops: Vec<SoundscapeLoop>,
    pub oneshots: Vec<SoundscapeRandom>,
    pub subs: Vec<SoundscapeSub>,
}

/// Flattened soundscape ready for the audio director: selected DSP id and
/// `dsp_volume` plus every own/nested `playlooping`/`playrandom` layer with
/// volumes scaled by enclosing `playsoundscape` entries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedSoundscape {
    pub name: String,
    pub dsp: Option<i32>,
    pub dsp_volume: f32,
    pub loops: Vec<SoundscapeLoop>,
    pub oneshots: Vec<SoundscapeRandom>,
}

fn mid_value(raw: Option<&str>, fallback: f32) -> f32 {
    raw.and_then(parse_range)
        .map(|(lo, hi)| (lo + hi) * 0.5)
        .unwrap_or(fallback)
}

/// Parse numeric attenuation or Source `ATTN_*` symbolic values into the
/// same normalized attenuation factor (0 = no attenuation, 0.8 = normal).
fn parse_attenuation(raw: Option<&str>) -> f32 {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return 0.0;
    };
    match text.to_ascii_lowercase().as_str() {
        "attn_none" => 0.0,
        "attn_norm" => 0.8,
        "attn_idle" => 2.0,
        "attn_static" => 1.25,
        "attn_ricochet" => 1.5,
        "attn_gunfire" => 0.27,
        _ => text
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .unwrap_or(0.0),
    }
}

fn parse_flag(raw: Option<&str>) -> bool {
    let Some(value) = raw.map(str::trim) else {
        return false;
    };
    if value.is_empty() {
        return false;
    }
    !matches!(value.to_ascii_lowercase().as_str(), "0" | "false" | "no")
}

fn parse_range_clamped(raw: Option<&str>, fallback: (f32, f32), lo: f32, hi: f32) -> (f32, f32) {
    let (a, b) = raw.and_then(parse_range).unwrap_or(fallback);
    (a.clamp(lo, hi), b.clamp(lo, hi))
}

fn parse_position(raw: Option<&str>) -> (i32, SoundscapePosition) {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return (0, SoundscapePosition::Ambient);
    };
    if text.eq_ignore_ascii_case("random") {
        return (-1, SoundscapePosition::Random);
    }
    match text.parse::<i32>() {
        Ok(value) if (0..=3).contains(&value) => (value, SoundscapePosition::Slot(value as u8)),
        Ok(value) => (value, SoundscapePosition::Ambient),
        Err(_) => (0, SoundscapePosition::Ambient),
    }
}

fn collect_wave_paths(obj: &KvObject, out: &mut Vec<String>) {
    for (key, value) in &obj.entries {
        if key.eq_ignore_ascii_case("wave") {
            if let Some(raw) = value.as_str() {
                if let Some(path) = normalize_wave_path(raw) {
                    out.push(path);
                }
            }
        } else if key.eq_ignore_ascii_case("rndwave") {
            if let Some(inner) = value.as_object() {
                collect_wave_paths(inner, out);
            }
        }
    }
}

fn parse_loop(obj: &KvObject) -> Option<SoundscapeLoop> {
    let mut waves = Vec::new();
    collect_wave_paths(obj, &mut waves);
    let wave = waves.into_iter().next()?;
    let volume = mid_value(obj.get_str("volume"), 1.0).clamp(0.0, 4.0);
    let pitch = mid_value(obj.get_str("pitch"), 100.0).clamp(1.0, 400.0);
    let attenuation = parse_attenuation(obj.get_str("attenuation"));
    let (position, position_mode) = parse_position(obj.get_str("position"));
    Some(SoundscapeLoop {
        wave,
        volume,
        pitch,
        attenuation,
        position,
        position_mode,
        sound_level_db: obj.get_str("soundlevel").and_then(parse_sound_level),
        suppress_on_restore: parse_flag(obj.get_str("suppress_on_restore")),
    })
}

fn parse_random(obj: &KvObject) -> Option<SoundscapeRandom> {
    let mut waves = Vec::new();
    collect_wave_paths(obj, &mut waves);
    if waves.is_empty() {
        return None;
    }
    let volume = parse_range_clamped(obj.get_str("volume"), (1.0, 1.0), 0.0, 4.0);
    let pitch = parse_range_clamped(obj.get_str("pitch"), (100.0, 100.0), 1.0, 400.0);
    let time = parse_range_clamped(obj.get_str("time"), (10.0, 20.0), 0.01, 3600.0);
    let attenuation = parse_attenuation(obj.get_str("attenuation"));
    let (_, position) = parse_position(obj.get_str("position"));
    Some(SoundscapeRandom {
        waves,
        volume,
        pitch,
        time,
        attenuation,
        sound_level_db: obj.get_str("soundlevel").and_then(parse_sound_level),
        position,
    })
}

fn parse_soundscape_object(name: &str, obj: &KvObject) -> Soundscape {
    let mut scape = Soundscape {
        name: name.to_string(),
        dsp: obj
            .get_str("dsp")
            .and_then(|s| s.trim().parse::<i32>().ok()),
        dsp_volume: obj
            .get_str("dsp_volume")
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(1.0),
        sound_mixer: obj
            .get_str("soundmixer")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        loops: Vec::new(),
        oneshots: Vec::new(),
        subs: Vec::new(),
    };
    for (key, value) in &obj.entries {
        let Some(inner) = value.as_object() else {
            continue;
        };
        if key.eq_ignore_ascii_case("playlooping") {
            if let Some(looping) = parse_loop(inner) {
                scape.loops.push(looping);
            }
        } else if key.eq_ignore_ascii_case("playrandom") {
            if let Some(random) = parse_random(inner) {
                scape.oneshots.push(random);
            }
        } else if key.eq_ignore_ascii_case("playsoundscape") {
            if let Some(sub_name) = inner.get_str("name") {
                if !sub_name.trim().is_empty() {
                    scape.subs.push(SoundscapeSub {
                        name: sub_name.trim().to_string(),
                        volume: mid_value(inner.get_str("volume"), 1.0).clamp(0.0, 2.0),
                        position: inner
                            .get_str("position")
                            .or_else(|| inner.get_str("positionoverride"))
                            .and_then(|s| s.trim().parse::<i32>().ok())
                            .unwrap_or(0),
                    });
                }
            }
        }
    }
    scape
}

#[derive(Debug, Clone, Default)]
pub struct Soundscapes {
    scapes: HashMap<String, Soundscape>,
    pub manifest_found: bool,
    pub files_loaded: usize,
    pub declared_files: usize,
    pub files_failed: Vec<(String, String)>,
}

impl Soundscapes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse_into(&mut self, text: &str) -> Result<usize, String> {
        let doc = asset_kv::parse(text).map_err(|e| e.to_string())?;
        let mut added = 0;
        // Iterate the raw root entries (not `root_object()`) so a file with a
        // single soundscape block still sees its name instead of unwrapping
        // it as a VMT-style root object.
        for (name, value) in &doc.root.entries {
            let Some(obj) = value.as_object() else {
                continue;
            };
            let name = name.trim();
            if name.is_empty() {
                continue;
            }
            let scape = parse_soundscape_object(name, obj);
            self.scapes.insert(name.to_ascii_lowercase(), scape);
            added += 1;
        }
        Ok(added)
    }

    pub fn load_from_db(db: &AssetDb) -> Self {
        let mut out = Self::new();
        let mut paths = Vec::new();
        if let Ok(bytes) = db.read(SOUNDSCAPE_MANIFEST_PATH) {
            let text = String::from_utf8_lossy(&bytes);
            match asset_kv::parse(&text) {
                Ok(doc) => {
                    out.manifest_found = true;
                    for value in doc.root_object().get_all("file") {
                        if let Some(path) = value.as_str() {
                            let path = path.trim().replace('\\', "/");
                            if !path.is_empty() {
                                paths.push(path);
                            }
                        }
                    }
                }
                Err(err) => out
                    .files_failed
                    .push((SOUNDSCAPE_MANIFEST_PATH.to_string(), err.to_string())),
            }
        }
        if paths.is_empty() {
            paths = FALLBACK_SOUNDSCAPE_FILES
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        out.declared_files = paths.len();
        for path in paths {
            match db.read(&path) {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    match out.parse_into(&text) {
                        Ok(_) => out.files_loaded += 1,
                        Err(err) => out.files_failed.push((path, err)),
                    }
                }
                Err(err) => out.files_failed.push((path, format!("read: {err}"))),
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.scapes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scapes.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&Soundscape> {
        self.scapes.get(&name.trim().to_ascii_lowercase())
    }

    pub fn iter(&self) -> impl Iterator<Item = &Soundscape> {
        self.scapes.values()
    }

    /// Flatten a soundscape's own loops plus nested `playsoundscape` loops
    /// (max depth 3, cycle guarded), scaling nested volumes.
    pub fn loops_for(&self, name: &str) -> Vec<SoundscapeLoop> {
        self.resolve(name).loops
    }

    /// Flatten a soundscape's own one-shot layers plus nested
    /// `playsoundscape` one-shot layers (same depth/cycle rules as loops).
    pub fn oneshots_for(&self, name: &str) -> Vec<SoundscapeRandom> {
        self.resolve(name).oneshots
    }

    /// Resolve a soundscape's DSP (`dsp`, `dsp_volume`) and flattened layers.
    ///
    /// The root's `dsp` wins; when the root has no `dsp`, the first nested
    /// `playsoundscape` that declares one supplies it (its `dsp_volume` is
    /// scaled by the path volume). Sibling references to the same nested
    /// soundscape are each expanded with their own volume; cycles are guarded
    /// along the current path and depth is capped at 3.
    pub fn resolve(&self, name: &str) -> ResolvedSoundscape {
        let mut out = ResolvedSoundscape {
            name: name.trim().to_string(),
            dsp: None,
            dsp_volume: 1.0,
            loops: Vec::new(),
            oneshots: Vec::new(),
        };
        let mut path: Vec<String> = Vec::new();
        self.collect_resolved(name, 1.0, 0, &mut path, &mut out);
        out
    }

    fn collect_resolved(
        &self,
        name: &str,
        volume_scale: f32,
        depth: usize,
        path: &mut Vec<String>,
        out: &mut ResolvedSoundscape,
    ) {
        if depth > 3 {
            return;
        }
        let key = name.trim().to_ascii_lowercase();
        if path.iter().any(|entry| entry == &key) {
            return;
        }
        let Some(scape) = self.scapes.get(&key) else {
            return;
        };
        if out.dsp.is_none() {
            if let Some(id) = scape.dsp {
                out.dsp = Some(id);
                out.dsp_volume = (scape.dsp_volume * volume_scale).clamp(0.0, 2.0);
            }
        }
        for looping in &scape.loops {
            let mut scaled = looping.clone();
            scaled.volume = (scaled.volume * volume_scale).clamp(0.0, 4.0);
            out.loops.push(scaled);
        }
        for random in &scape.oneshots {
            let mut scaled = random.clone();
            scaled.volume = (
                (scaled.volume.0 * volume_scale).clamp(0.0, 4.0),
                (scaled.volume.1 * volume_scale).clamp(0.0, 4.0),
            );
            out.oneshots.push(scaled);
        }
        path.push(key);
        for sub in &scape.subs {
            self.collect_resolved(&sub.name, volume_scale * sub.volume, depth + 1, path, out);
        }
        path.pop();
    }
}

/// One `playrandom` event emitted by [`SoundscapeOneShotScheduler`].
#[derive(Debug, Clone, PartialEq)]
pub struct SoundscapeOneShot {
    /// Index of the source `playrandom` layer in the resolved soundscape.
    pub layer_index: usize,
    pub wave: String,
    /// Selected linear volume (range sampled from the layer's `volume`).
    pub volume: f32,
    /// Selected pitch ratio (1.0 = normal; Source range / 100).
    pub pitch: f32,
    pub attenuation: f32,
    pub sound_level_db: Option<f32>,
    pub position: SoundscapePosition,
}

/// Small deterministic LCG shared by soundscape/test RNG paths.
#[derive(Debug, Clone, Copy)]
struct SmallRng(u32);

impl SmallRng {
    fn new(seed: u32) -> Self {
        // Avoid an all-zero state while keeping arbitrary seeds distinct.
        Self(seed ^ 0x9e37_79b9)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 8
    }
}

/// Deterministic scheduler for soundscape `playrandom` one-shot layers.
///
/// Each layer waits a random delay in its `time` interval, then emits a
/// [`SoundscapeOneShot`] selecting a wave, volume and pitch from the layer's
/// ranges, and schedules the next delay. The same seed + `update` sequence
/// always produces the same events.
#[derive(Debug, Clone)]
pub struct SoundscapeOneShotScheduler {
    layers: Vec<ScheduledOneShotLayer>,
    time: f32,
    rng: SmallRng,
}

#[derive(Debug, Clone)]
struct ScheduledOneShotLayer {
    spec: SoundscapeRandom,
    next_time: f32,
}

impl Default for SoundscapeOneShotScheduler {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            time: 0.0,
            rng: SmallRng::new(0),
        }
    }
}

impl SoundscapeOneShotScheduler {
    pub fn new(oneshots: &[SoundscapeRandom], seed: u32) -> Self {
        let mut rng = SmallRng::new(seed);
        let mut layers = Vec::with_capacity(oneshots.len());
        for spec in oneshots {
            let next_time = sample_range(&mut rng, spec.time.0, spec.time.1).max(0.0);
            layers.push(ScheduledOneShotLayer {
                spec: spec.clone(),
                next_time,
            });
        }
        Self {
            layers,
            time: 0.0,
            rng,
        }
    }

    pub fn reset(&mut self, oneshots: &[SoundscapeRandom], seed: u32) {
        *self = Self::new(oneshots, seed);
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    /// Advance the scheduler by `dt` seconds and return every one-shot due
    /// during the step, in layer order. Non-positive/non-finite `dt` is
    /// treated as zero (still emits layers whose initial delay is zero).
    pub fn update(&mut self, dt: f32) -> Vec<SoundscapeOneShot> {
        let step = if dt.is_finite() && dt > 0.0 {
            dt.min(3600.0)
        } else {
            0.0
        };
        self.time += step;
        let mut out = Vec::new();
        let layers = &mut self.layers;
        let rng = &mut self.rng;
        for (layer_index, layer) in layers.iter_mut().enumerate() {
            let mut guard = 0;
            while self.time + 1e-6 >= layer.next_time && guard < 8 {
                guard += 1;
                if layer.spec.waves.is_empty() {
                    layer.next_time = self.time + 0.01;
                    continue;
                }
                let wave_index = (rng.next_u32() as usize) % layer.spec.waves.len();
                let volume = sample_range(rng, layer.spec.volume.0, layer.spec.volume.1);
                let pitch_source =
                    sample_range(rng, layer.spec.pitch.0, layer.spec.pitch.1).max(1.0);
                let wait = sample_range(rng, layer.spec.time.0, layer.spec.time.1).max(0.01);
                out.push(SoundscapeOneShot {
                    layer_index,
                    wave: layer.spec.waves[wave_index].clone(),
                    volume,
                    pitch: pitch_source / 100.0,
                    attenuation: layer.spec.attenuation,
                    sound_level_db: layer.spec.sound_level_db,
                    position: layer.spec.position,
                });
                layer.next_time = self.time + wait;
            }
        }
        out
    }
}

fn sample_range(rng: &mut SmallRng, lo: f32, hi: f32) -> f32 {
    let lo = if lo.is_finite() { lo } else { 0.0 };
    let hi = if hi.is_finite() { hi } else { lo };
    let (lo, hi) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if (hi - lo).abs() < 1e-6 {
        return lo;
    }
    let unit = (rng.next_u32() >> 8) as f32 / 16_777_215.0;
    lo + (hi - lo) * unit
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
"GenericIndoor"
{
    "dsp" "1"
    "playlooping"
    {
        "volume" "0.5"
        "pitch" "100"
        "wave" "ambient/atmosphere/indoor2.wav"
    }
    "playsoundscape"
    {
        "name" "Nested"
        "volume" "0.5"
        "position" "1"
    }
}
"Nested"
{
    "dsp" "3"
    "playlooping"
    {
        "volume" "0.4"
        "pitch" "90, 110"
        "attenuation" "0.5"
        "wave" "ambient/wind/windgust.wav"
    }
}
"#;

    #[test]
    fn parses_soundscape_loops_and_flattens_nested() {
        let mut scapes = Soundscapes::new();
        assert_eq!(scapes.parse_into(SAMPLE).unwrap(), 2);
        let indoor = scapes.get("genericindoor").unwrap();
        assert_eq!(indoor.dsp, Some(1));
        assert_eq!(indoor.loops.len(), 1);
        assert_eq!(indoor.loops[0].wave, "sound/ambient/atmosphere/indoor2.wav");
        assert_eq!(indoor.loops[0].volume, 0.5);
        assert_eq!(indoor.subs[0].name, "Nested");

        let loops = scapes.loops_for("GenericIndoor");
        assert_eq!(loops.len(), 2);
        assert_eq!(loops[0].wave, "sound/ambient/atmosphere/indoor2.wav");
        assert_eq!(loops[1].wave, "sound/ambient/wind/windgust.wav");
        assert!((loops[1].volume - 0.2).abs() < 1e-6);
        assert!((loops[1].pitch - 100.0).abs() < 1e-6);
        assert_eq!(loops[1].attenuation, 0.5);
    }

    #[test]
    fn unknown_soundscape_returns_no_loops() {
        let scapes = Soundscapes::new();
        assert!(scapes.loops_for("nope").is_empty());
        assert!(scapes.oneshots_for("nope").is_empty());
        assert!(scapes.get("nope").is_none());
        let resolved = scapes.resolve("nope");
        assert_eq!(resolved.dsp, None);
        assert_eq!(resolved.dsp_volume, 1.0);
        assert!(resolved.loops.is_empty());
        assert!(resolved.oneshots.is_empty());
    }

    #[test]
    fn resolve_maps_dsp_volume_duplicate_nested_subs_and_symbolic_attenuation() {
        let text = r#"
"Root"
{
    "dsp" "25"
    "dsp_volume" "0.5"
    "soundmixer" "citadel"
    "playlooping"
    {
        "volume" "0.8"
        "pitch" "90, 110"
        "attenuation" "ATTN_IDLE"
        "position" "2"
        "wave" "ambient/root.wav"
    }
    "playlooping"
    {
        "volume" "0.25"
        "position" "0"
        "soundlevel" "SNDLVL_80dB"
        "suppress_on_restore" "1"
        "wave" "ambient/positional.wav"
    }
    "playsoundscape"
    {
        "name" "Sub"
        "volume" "0.5"
        "positionoverride" "1"
    }
    "playsoundscape"
    {
        "name" "Sub"
        "volume" "0.25"
    }
    "playsoundscape"
    {
        "name" "DspSub"
        "volume" "0.5"
    }
}
"Sub"
{
    "playlooping"
    {
        "volume" "0.4"
        "attenuation" "ATTN_NORM"
        "wave" "ambient/sub.wav"
    }
    "playrandom"
    {
        "time" "5, 15"
        "volume" "0.4, 0.8"
        "pitch" "90, 110"
        "attenuation" "ATTN_IDLE"
        "soundlevel" "SNDLVL_140dB"
        "position" "random"
        "rndwave"
        {
            "wave" "ambient/sub_rnd1.wav"
            "wave" "ambient/sub_rnd2.wav"
        }
    }
    "playsoundscape"
    {
        "name" "Root"
        "volume" "1.0"
    }
}
"DspSub"
{
    "dsp" "3"
    "dsp_volume" "0.6"
    "playlooping"
    {
        "volume" "0.5"
        "attenuation" "2"
        "wave" "ambient/dspsub.wav"
    }
}
"PlainRoot"
{
    "playsoundscape"
    {
        "name" "DspSub"
        "volume" "0.5"
    }
}
"#;
        let mut scapes = Soundscapes::new();
        assert_eq!(scapes.parse_into(text).unwrap(), 4);
        let resolved = scapes.resolve("root");
        assert_eq!(resolved.name, "root");
        // Root DSP wins over nested DspSub.
        assert_eq!(resolved.dsp, Some(25));
        assert!((resolved.dsp_volume - 0.5).abs() < 1e-6);
        let root = &resolved.loops[0];
        assert_eq!(root.wave, "sound/ambient/root.wav");
        assert!((root.pitch - 100.0).abs() < 1e-6);
        assert!((root.attenuation - 2.0).abs() < 1e-6);
        assert_eq!(root.position, 2);
        assert_eq!(root.position_mode, SoundscapePosition::Slot(2));
        assert_eq!(root.sound_level_db, None);
        // Explicit position "0" is a positional slot, not the 2D default.
        let positional = &resolved.loops[1];
        assert_eq!(positional.position, 0);
        assert_eq!(positional.position_mode, SoundscapePosition::Slot(0));
        assert!((positional.sound_level_db.unwrap() - 80.0).abs() < 1e-6);
        assert!(positional.suppress_on_restore);
        // Both sibling playsoundscape references expand with their own
        // volumes; the cycle back to Root is ignored.
        let sub: Vec<&SoundscapeLoop> = resolved
            .loops
            .iter()
            .filter(|loop_| loop_.wave == "sound/ambient/sub.wav")
            .collect();
        assert_eq!(sub.len(), 2);
        assert!((sub[0].volume - 0.2).abs() < 1e-6);
        assert!((sub[1].volume - 0.1).abs() < 1e-6);
        assert!((sub[0].attenuation - 0.8).abs() < 1e-6);
        assert_eq!(sub[0].position_mode, SoundscapePosition::Ambient);
        assert_eq!(sub[0].position, 0);
        // Nested playrandom layers inherit the path volume and keep ranges.
        assert_eq!(resolved.oneshots.len(), 2);
        let one = &resolved.oneshots[0];
        assert_eq!(one.waves.len(), 2);
        assert_eq!(one.time, (5.0, 15.0));
        assert!((one.volume.0 - 0.2).abs() < 1e-6);
        assert!((one.volume.1 - 0.4).abs() < 1e-6);
        assert_eq!(one.pitch, (90.0, 110.0));
        assert_eq!(one.position, SoundscapePosition::Random);
        assert!((one.attenuation - 2.0).abs() < 1e-6);
        assert!((one.sound_level_db.unwrap() - 140.0).abs() < 1e-6);
        assert!((resolved.oneshots[1].volume.1 - 0.2).abs() < 1e-6);
        assert_eq!(
            scapes.get("root").unwrap().sound_mixer.as_deref(),
            Some("citadel")
        );
        let dsp_sub = resolved
            .loops
            .iter()
            .find(|loop_| loop_.wave == "sound/ambient/dspsub.wav")
            .expect("nested dsp soundscape loop");
        assert!((dsp_sub.volume - 0.25).abs() < 1e-6);
        assert!((dsp_sub.attenuation - 2.0).abs() < 1e-6);
        assert_eq!(dsp_sub.position_mode, SoundscapePosition::Ambient);

        // Without a root dsp, the first nested soundscape declaring one
        // supplies it and scales dsp_volume by the path volume.
        let fallback = scapes.resolve("plainroot");
        assert_eq!(fallback.dsp, Some(3));
        assert!((fallback.dsp_volume - 0.3).abs() < 1e-6);
        assert_eq!(fallback.loops.len(), 1);
        assert_eq!(fallback.loops[0].wave, "sound/ambient/dspsub.wav");
        assert!((fallback.loops[0].volume - 0.25).abs() < 1e-6);

        // Positionoverride is parsed on subs and loop positions are preserved.
        let sub_entry = scapes.get("root").unwrap().subs[0].clone();
        assert_eq!(sub_entry.position, 1);
    }

    #[test]
    fn playrandom_scheduler_is_seeded_deterministic_and_samples_ranges() {
        let mut scapes = Soundscapes::new();
        let added = scapes
            .parse_into(
                r#"
"RandomRoom"
{
    "playrandom"
    {
        "time" "1, 2"
        "volume" "0.25, 0.75"
        "pitch" "90, 110"
        "position" "random"
        "rndwave"
        {
            "wave" "ambient/a.wav"
            "wave" "ambient/b.wav"
        }
    }
}
"#,
            )
            .unwrap();
        assert_eq!(added, 1);
        let oneshots = scapes.oneshots_for("RandomRoom");
        assert_eq!(oneshots.len(), 1);
        assert_eq!(oneshots[0].position, SoundscapePosition::Random);

        let run = |seed: u32| {
            let mut scheduler = SoundscapeOneShotScheduler::new(&oneshots, seed);
            let mut events = Vec::new();
            for _ in 0..200 {
                events.extend(scheduler.update(0.1));
            }
            events
        };
        let a = run(42);
        let b = run(42);
        assert_eq!(a, b, "same seed reproduces identical one-shots");
        assert!(!a.is_empty(), "scheduler emits one-shots over 20 seconds");
        for event in &a {
            assert!(
                event.wave == "sound/ambient/a.wav" || event.wave == "sound/ambient/b.wav",
                "wave {}",
                event.wave
            );
            assert!(
                (0.25..=0.75).contains(&event.volume),
                "volume {}",
                event.volume
            );
            assert!(
                (0.90..=1.10).contains(&event.pitch),
                "pitch {}",
                event.pitch
            );
            assert_eq!(event.position, SoundscapePosition::Random);
        }
        // Deterministic sequence advances through time; events have distinct
        // selected values across runs.
        let waves: std::collections::HashSet<&str> =
            a.iter().map(|event| event.wave.as_str()).collect();
        assert_eq!(
            waves.len(),
            2,
            "random wave selection covers both candidates"
        );
        let c = run(7);
        assert_ne!(a, c, "different seed selects a different sequence");
    }
}
