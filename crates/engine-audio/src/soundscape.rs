//! Minimal Source soundscape parser (`scripts/soundscapes_manifest.txt` and
//! `soundscapes*.txt`): extracts each soundscape's looping ambient waves,
//! DSP tags and nested `playsoundscape` references.
//!
//! Full positional soundscape mixing (position buckets, random one-shots,
//! DSP processing) is out of scope; the app uses `playlooping` layers as
//! 2D/looped ambient beds selected from nearby `env_soundscape` entities.

use std::collections::HashMap;

use asset_kv::KvObject;
use engine_assets::AssetDb;

use crate::soundscript::{normalize_wave_path, parse_range};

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

#[derive(Debug, Clone, PartialEq)]
pub struct SoundscapeLoop {
    pub wave: String,
    pub volume: f32,
    /// Source pitch units (100 = normal).
    pub pitch: f32,
    pub attenuation: f32,
    pub position: i32,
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
    pub loops: Vec<SoundscapeLoop>,
    pub subs: Vec<SoundscapeSub>,
}

/// Flattened soundscape ready for the audio director: selected DSP id and
/// `dsp_volume` plus every own/nested `playlooping` layer with volumes scaled
/// by enclosing `playsoundscape` entries.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ResolvedSoundscape {
    pub name: String,
    pub dsp: Option<i32>,
    pub dsp_volume: f32,
    pub loops: Vec<SoundscapeLoop>,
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

fn parse_loop(obj: &KvObject) -> Option<SoundscapeLoop> {
    let mut wave = None;
    for (key, value) in &obj.entries {
        if key.eq_ignore_ascii_case("wave") {
            if let Some(raw) = value.as_str() {
                wave = normalize_wave_path(raw);
                if wave.is_some() {
                    break;
                }
            }
        } else if key.eq_ignore_ascii_case("rndwave") {
            if let Some(inner) = value.as_object() {
                for (k2, v2) in &inner.entries {
                    if k2.eq_ignore_ascii_case("wave") {
                        if let Some(raw) = v2.as_str() {
                            wave = normalize_wave_path(raw);
                            if wave.is_some() {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let wave = wave?;
    let volume = mid_value(obj.get_str("volume"), 1.0).clamp(0.0, 4.0);
    let pitch = mid_value(obj.get_str("pitch"), 100.0).clamp(1.0, 400.0);
    let attenuation = parse_attenuation(obj.get_str("attenuation"));
    let position = obj
        .get_str("position")
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(0);
    Some(SoundscapeLoop {
        wave,
        volume,
        pitch,
        attenuation,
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
        loops: Vec::new(),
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
        for (name, value) in &doc.root_object().entries {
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

    /// Resolve a soundscape's DSP (`dsp`, `dsp_volume`) and flattened loops.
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
        path.push(key);
        for sub in &scape.subs {
            self.collect_resolved(&sub.name, volume_scale * sub.volume, depth + 1, path, out);
        }
        path.pop();
    }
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
        assert!(scapes.get("nope").is_none());
        let resolved = scapes.resolve("nope");
        assert_eq!(resolved.dsp, None);
        assert_eq!(resolved.dsp_volume, 1.0);
        assert!(resolved.loops.is_empty());
    }

    #[test]
    fn resolve_maps_dsp_volume_duplicate_nested_subs_and_symbolic_attenuation() {
        let text = r#"
"Root"
{
    "dsp" "25"
    "dsp_volume" "0.5"
    "playlooping"
    {
        "volume" "0.8"
        "pitch" "90, 110"
        "attenuation" "ATTN_IDLE"
        "position" "2"
        "wave" "ambient/root.wav"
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
        let dsp_sub = resolved
            .loops
            .iter()
            .find(|loop_| loop_.wave == "sound/ambient/dspsub.wav")
            .expect("nested dsp soundscape loop");
        assert!((dsp_sub.volume - 0.25).abs() < 1e-6);
        assert!((dsp_sub.attenuation - 2.0).abs() < 1e-6);
        assert_eq!(dsp_sub.position, 0);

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
}
