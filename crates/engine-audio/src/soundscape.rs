//! Minimal Source soundscape parser (`scripts/soundscapes_manifest.txt` and
//! `soundscapes*.txt`): extracts each soundscape's looping ambient waves,
//! DSP tags and nested `playsoundscape` references.
//!
//! Full positional soundscape mixing (position buckets, random one-shots,
//! DSP processing) is out of scope; the app uses `playlooping` layers as
//! 2D/looped ambient beds selected from nearby `env_soundscape` entities.

use std::collections::{HashMap, HashSet};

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

fn mid_value(raw: Option<&str>, fallback: f32) -> f32 {
    raw.and_then(parse_range)
        .map(|(lo, hi)| (lo + hi) * 0.5)
        .unwrap_or(fallback)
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
    let attenuation = obj
        .get_str("attenuation")
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0);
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
        let mut out = Vec::new();
        let mut visited = HashSet::new();
        self.collect_loops(name, 1.0, 0, &mut visited, &mut out);
        out
    }

    fn collect_loops(
        &self,
        name: &str,
        scale: f32,
        depth: usize,
        visited: &mut HashSet<String>,
        out: &mut Vec<SoundscapeLoop>,
    ) {
        if depth > 3 {
            return;
        }
        let key = name.trim().to_ascii_lowercase();
        if !visited.insert(key.clone()) {
            return;
        }
        let Some(scape) = self.scapes.get(&key) else {
            return;
        };
        for looping in &scape.loops {
            let mut scaled = looping.clone();
            scaled.volume *= scale;
            out.push(scaled);
        }
        let subs = scape.subs.clone();
        for sub in subs {
            self.collect_loops(&sub.name, scale * sub.volume, depth + 1, visited, out);
        }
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
    }
}
