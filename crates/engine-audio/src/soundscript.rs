//! Source soundscript parsing (`scripts/game_sounds_manifest.txt` and the
//! `game_sounds*.txt` / `npc_sounds_*.txt` / `level_sounds_*.txt` files it
//! lists) via `asset-kv`.
//!
//! Each top-level block becomes a [`SoundScript`] with its channel, volume
//! and pitch ranges, soundlevel and resolved wave paths. Wave markers used by
//! Source (`*` voice, `>` etc.) are stripped and the path is normalised to
//! the VPK form `sound/<relative>.wav` (lowercase, `/` separators).

use std::collections::HashMap;

use asset_kv::{KvObject, KvValue};
use engine_assets::AssetDb;

use crate::mixer::SoundChannel;

/// Manifest inside the `hl2` mount listing every precached soundscript.
pub const SOUNDSCRIPT_MANIFEST_PATH: &str = "scripts/game_sounds_manifest.txt";

/// Scripts tried when the manifest is missing (loose/custom installs).
const FALLBACK_SCRIPT_FILES: &[&str] = &[
    "scripts/game_sounds.txt",
    "scripts/game_sounds_ui.txt",
    "scripts/game_sounds_player.txt",
    "scripts/game_sounds_weapons.txt",
    "scripts/game_sounds_world.txt",
    "scripts/game_sounds_ambient_generic.txt",
    "scripts/game_sounds_items.txt",
    "scripts/game_sounds_physics.txt",
    "scripts/game_sounds_vehicles.txt",
    "scripts/level_sounds_citadel.txt",
    "scripts/level_sounds_breencast.txt",
    "scripts/level_sounds_music.txt",
    "scripts/npc_sounds_gman.txt",
    "scripts/npc_sounds_zombie.txt",
    "scripts/npc_sounds_headcrab.txt",
    "scripts/npc_sounds_metropolice.txt",
    "scripts/npc_sounds_soldier.txt",
    "scripts/npc_sounds_antlion.txt",
];

/// One parsed soundscript entry.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundScript {
    pub name: String,
    pub channel: SoundChannel,
    /// Linear volume range `(min, max)`.
    pub volume: (f32, f32),
    /// Pitch range in Source units `(min, max)` (100 = normal).
    pub pitch: (f32, f32),
    /// Sound level in dB (0 = `SNDLVL_NONE`, no attenuation).
    pub sound_level_db: f32,
    /// Optional `"looping"` key (not present in base HL2 scripts; supported
    /// for custom/mod scripts and ambient_generic defaults).
    pub looping: bool,
    /// Normalised wave paths (`sound/...`), original order preserved.
    pub waves: Vec<String>,
}

impl SoundScript {
    pub fn volume_mid(&self) -> f32 {
        (self.volume.0 + self.volume.1) * 0.5
    }

    /// Pitch ratio range `(min, max)` where 1.0 = normal speed.
    pub fn pitch_ratio_range(&self) -> (f32, f32) {
        (self.pitch.0 / 100.0, self.pitch.1 / 100.0)
    }

    pub fn pitch_ratio_mid(&self) -> f32 {
        (self.pitch.0 + self.pitch.1) * 0.5 / 100.0
    }

    /// Maximum audible distance derived from the sound level. `0.0` means
    /// no attenuation (`SNDLVL_NONE`).
    pub fn max_distance(&self) -> f32 {
        sound_level_to_max_distance(self.sound_level_db)
    }
}

/// Convert a Source soundlevel (dB) into a maximum audible distance in Hammer
/// units (documented simplification: 75 dB = 1200u, +50 dB = 10x distance,
/// clamped to 200..24000; 0 dB / `SNDLVL_NONE` disables attenuation).
pub fn sound_level_to_max_distance(db: f32) -> f32 {
    if !db.is_finite() || db <= 0.0 {
        return 0.0;
    }
    (1200.0 * 10f32.powf((db - 75.0) / 50.0)).clamp(200.0, 24_000.0)
}

/// Parse `SNDLVL_*` names or numeric dB values.
pub fn parse_sound_level(raw: &str) -> Option<f32> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    match lower.as_str() {
        "sndlvl_none" => return Some(0.0),
        "sndlvl_idle" | "sndlvl_talking" => return Some(60.0),
        "sndlvl_norm" => return Some(75.0),
        "sndlvl_static" => return Some(66.0),
        "sndlvl_gunfire" => return Some(140.0),
        _ => {}
    }
    if let Some(rest) = lower.strip_prefix("sndlvl_") {
        let num = rest.strip_suffix("db").unwrap_or(rest).trim();
        return num.parse::<f32>().ok().filter(|v| v.is_finite());
    }
    lower.parse::<f32>().ok().filter(|v| v.is_finite())
}

fn parse_number(token: &str) -> Option<f32> {
    let lower = token.trim().to_ascii_lowercase();
    match lower.as_str() {
        "vol_norm" => Some(1.0),
        "pitch_norm" => Some(100.0),
        "pitch_random" => Some(100.0),
        _ => lower.parse::<f32>().ok().filter(|v| v.is_finite()),
    }
}

/// Parse a scalar or `"min, max"` range. Missing/blank returns `None`.
pub fn parse_range(raw: &str) -> Option<(f32, f32)> {
    let trimmed = raw.trim().trim_matches('"');
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split(',');
    let first = parse_number(parts.next()?)?;
    let second = match parts.next() {
        Some(tok) => parse_number(tok)?,
        None => first,
    };
    let (lo, hi) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    Some((lo, hi))
}

/// Strip Source wave markers and normalise a wave path to `sound/...`.
///
/// `*vo/gman_misc/gman_02.wav` -> `sound/vo/gman_misc/gman_02.wav`,
/// `>weapons/fx/...` -> `sound/weapons/fx/...`, `sound/doors/x.wav`
/// stays `sound/doors/x.wav`.
pub fn normalize_wave_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('"');
    if trimmed.is_empty() {
        return None;
    }
    let stripped = trimmed.trim_start_matches(|c: char| {
        matches!(c, '*' | '>' | '^' | '#' | '@' | '?' | '!' | '$') || c.is_whitespace()
    });
    let replaced = stripped.replace('\\', "/");
    let trimmed_slashes = replaced.trim_start_matches('/');
    let lower = trimmed_slashes.to_ascii_lowercase();
    let relative = if let Some(rest) = lower.strip_prefix("sound/") {
        &lower[lower.len() - rest.len()..]
    } else {
        lower.as_str()
    };
    let parts: Vec<&str> = relative
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .collect();
    if parts.is_empty() || parts.contains(&"..") {
        return None;
    }
    Some(format!("sound/{}", parts.join("/")))
}

fn collect_waves_from_object(obj: &KvObject, out: &mut Vec<String>) {
    for (key, value) in &obj.entries {
        if key.eq_ignore_ascii_case("wave") {
            if let Some(raw) = value.as_str() {
                if let Some(path) = normalize_wave_path(raw) {
                    out.push(path);
                }
            }
        } else if key.eq_ignore_ascii_case("rndwave") {
            if let Some(inner) = value.as_object() {
                collect_waves_from_object(inner, out);
            }
        }
    }
}

/// Parse one soundscript file's text into scripts, returning how many entries
/// were added/replaced.
pub fn parse_soundscript_into(
    scripts: &mut HashMap<String, SoundScript>,
    text: &str,
) -> Result<usize, String> {
    let doc = asset_kv::parse(text).map_err(|e| e.to_string())?;
    let mut added = 0usize;
    // Use raw root entries so a single-script file keeps its script name
    // rather than being unwrapped as a named VMT-style root object.
    for (name, value) in &doc.root.entries {
        let KvValue::Object(obj) = value else {
            continue;
        };
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let channel = obj
            .get_str("channel")
            .and_then(SoundChannel::from_script_value)
            .unwrap_or(SoundChannel::Auto);
        let volume = obj
            .get_str("volume")
            .and_then(parse_range)
            .map(|(lo, hi)| (lo.clamp(0.0, 4.0), hi.clamp(0.0, 4.0)))
            .unwrap_or((1.0, 1.0));
        let pitch = obj
            .get_str("pitch")
            .and_then(parse_range)
            .map(|(lo, hi)| (lo.clamp(1.0, 400.0), hi.clamp(1.0, 400.0)))
            .unwrap_or((100.0, 100.0));
        let sound_level_db = obj
            .get_str("soundlevel")
            .and_then(parse_sound_level)
            .unwrap_or(75.0);
        let mut waves = Vec::new();
        collect_waves_from_object(obj, &mut waves);
        let looping = obj
            .get_str("looping")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_some_and(|s| !matches!(s.to_ascii_lowercase().as_str(), "0" | "false" | "no"));
        scripts.insert(
            name.to_ascii_lowercase(),
            SoundScript {
                name: name.to_string(),
                channel,
                volume,
                pitch,
                sound_level_db,
                looping,
                waves,
            },
        );
        added += 1;
    }
    Ok(added)
}

/// All loaded soundscripts keyed by lowercase name.
#[derive(Debug, Clone, Default)]
pub struct SoundScripts {
    scripts: HashMap<String, SoundScript>,
    pub manifest_found: bool,
    pub files_loaded: usize,
    pub files_failed: Vec<(String, String)>,
    pub declared_files: usize,
}

impl SoundScripts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn parse_into(&mut self, text: &str) -> Result<usize, String> {
        parse_soundscript_into(&mut self.scripts, text)
    }

    pub fn load_from_db(db: &AssetDb) -> Self {
        let mut scripts = Self::new();
        let mut paths: Vec<String> = Vec::new();
        if let Ok(bytes) = db.read(SOUNDSCRIPT_MANIFEST_PATH) {
            let text = String::from_utf8_lossy(&bytes);
            match asset_kv::parse(&text) {
                Ok(doc) => {
                    scripts.manifest_found = true;
                    for value in doc.root_object().get_all("precache_file") {
                        if let Some(path) = value.as_str() {
                            let path = path.trim().replace('\\', "/");
                            if !path.is_empty() {
                                paths.push(path);
                            }
                        }
                    }
                }
                Err(err) => scripts
                    .files_failed
                    .push((SOUNDSCRIPT_MANIFEST_PATH.to_string(), err.to_string())),
            }
        }
        if paths.is_empty() {
            paths = FALLBACK_SCRIPT_FILES
                .iter()
                .map(|s| s.to_string())
                .collect();
        }
        scripts.declared_files = paths.len();
        for path in paths {
            match db.read(&path) {
                Ok(bytes) => {
                    let text = String::from_utf8_lossy(&bytes);
                    match scripts.parse_into(&text) {
                        Ok(_) => scripts.files_loaded += 1,
                        Err(err) => scripts.files_failed.push((path, err)),
                    }
                }
                Err(err) => scripts.files_failed.push((path, format!("read: {err}"))),
            }
        }
        scripts
    }

    pub fn len(&self) -> usize {
        self.scripts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scripts.is_empty()
    }

    /// Case-insensitive script lookup.
    pub fn get(&self, name: &str) -> Option<&SoundScript> {
        self.scripts.get(&name.trim().to_ascii_lowercase())
    }

    pub fn iter(&self) -> impl Iterator<Item = &SoundScript> {
        self.scripts.values()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
// comment
"Weapon_Custom.Fire"
{
    "channel" "CHAN_WEAPON"
    "volume" "0.5, 0.7"
    "pitch" "95, 105"
    "soundlevel" "SNDLVL_GUNFIRE"
    "rndwave"
    {
        "wave" "weapons/custom/fire1.wav"
        "wave" ">weapons/custom/fire2.wav"
    }
}

"Gman.Line"
{
    "channel" "2"
    "volume" "VOL_NORM"
    "pitch" "PITCH_NORM"
    "soundlevel" "SNDLVL_TALKING"
    "looping" "1"
    "wave" "*vo/gman_misc/gman_02.wav"
}

"Broken.NoWaves"
{
    "channel" "CHAN_STATIC"
    "volume" "0.25"
    "soundlevel" "60"
}
"#;

    #[test]
    fn parses_soundscripts_fields_ranges_and_waves() {
        let mut scripts = SoundScripts::new();
        assert_eq!(scripts.parse_into(SAMPLE).unwrap(), 3);
        let fire = scripts.get("weapon_custom.fire").expect("case-insensitive");
        assert_eq!(fire.name, "Weapon_Custom.Fire");
        assert_eq!(fire.channel, SoundChannel::Weapon);
        assert_eq!(fire.volume, (0.5, 0.7));
        assert!((fire.volume_mid() - 0.6).abs() < 1e-6);
        assert_eq!(fire.pitch, (95.0, 105.0));
        assert!((fire.pitch_ratio_mid() - 1.0).abs() < 1e-6);
        assert_eq!(fire.sound_level_db, 140.0);
        assert!(fire.max_distance() > 10_000.0);
        assert_eq!(
            fire.waves,
            vec![
                "sound/weapons/custom/fire1.wav".to_string(),
                "sound/weapons/custom/fire2.wav".to_string()
            ]
        );

        let line = scripts.get("Gman.Line").unwrap();
        assert_eq!(line.channel, SoundChannel::Voice);
        assert_eq!(line.volume, (1.0, 1.0));
        assert_eq!(line.pitch, (100.0, 100.0));
        assert_eq!(line.sound_level_db, 60.0);
        assert!((line.max_distance() - 600.6).abs() < 1.0);
        assert!(line.looping);
        assert_eq!(line.waves, vec!["sound/vo/gman_misc/gman_02.wav"]);

        assert!(
            !fire.looping,
            "soundscripts default to non-looping without a looping key"
        );

        let broken = scripts.get("Broken.NoWaves").unwrap();
        assert_eq!(broken.channel, SoundChannel::Static);
        assert_eq!(broken.sound_level_db, 60.0);
        assert!(broken.waves.is_empty());
    }

    #[test]
    fn parses_levels_ranges_and_wave_markers() {
        assert_eq!(parse_sound_level("SNDLVL_NONE"), Some(0.0));
        assert_eq!(parse_sound_level("SNDLVL_75dB"), Some(75.0));
        assert_eq!(parse_sound_level("SNDLVL_85db"), Some(85.0));
        assert_eq!(parse_sound_level("SNDLVL_NORM"), Some(75.0));
        assert_eq!(parse_sound_level("PITCH_NORM"), None);
        assert_eq!(parse_sound_level("90"), Some(90.0));
        assert_eq!(sound_level_to_max_distance(0.0), 0.0);
        assert_eq!(sound_level_to_max_distance(75.0), 1200.0);

        assert_eq!(parse_range("VOL_NORM"), Some((1.0, 1.0)));
        assert_eq!(parse_range("PITCH_NORM"), Some((100.0, 100.0)));
        assert_eq!(parse_range("0.5, 0.6"), Some((0.5, 0.6)));
        assert_eq!(parse_range(".5"), Some((0.5, 0.5)));
        assert_eq!(parse_range("110, 90"), Some((90.0, 110.0)));
        assert_eq!(parse_range(""), None);

        assert_eq!(
            normalize_wave_path("*^vo/breencast/br_01.wav").as_deref(),
            Some("sound/vo/breencast/br_01.wav")
        );
        assert_eq!(
            normalize_wave_path(">weapons/fx/rics/ric1.wav").as_deref(),
            Some("sound/weapons/fx/rics/ric1.wav")
        );
        assert_eq!(
            normalize_wave_path("sound\\Doors\\Default_Move.wav").as_deref(),
            Some("sound/doors/default_move.wav")
        );
        assert_eq!(normalize_wave_path("../escape.wav"), None);
        assert_eq!(normalize_wave_path("   "), None);
    }
}
