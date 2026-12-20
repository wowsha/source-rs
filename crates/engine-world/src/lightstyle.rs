//! Runtime light-style animation (P1): Source's 64 lightstyle slots,
//! default Quake/HL2 flicker/pulse patterns, and per-`light`-entity style
//! pattern overrides.
//!
//! Style intensities are sampled at Source's 10 Hz style framerate:
//! `'a'` = 0.0 (off), `'m'` = 1.0 (normal), `'z'` ≈ 2.083 (double bright),
//! linearly spaced over the 26 lowercase letters (`(c - 'a') * 22 / 264`).
//! Default patterns cover styles 0–12 (the standard flicker/candle/pulse
//! table); styles 13–63 default to constant `"m"`. Maps can override a
//! style through `light`/`light_spot`/`light_glspot`/`light_environment`
//! entities with `style >= 32`: explicit `pattern` wins, else
//! `defaultstyle` inherits that slot's pattern, `spawnflags` bit 0
//! starts the style off (`"a"`), and missing patterns default to `"m"`.
//!
//! The app samples [`LightStyleState::update`] each frame and feeds the
//! resulting [`StyleIntensities`](crate::lightmap::StyleIntensities) to
//! [`LightmapStyleAnimator`](crate::lightmap::LightmapStyleAnimator) to
//! repack only lightmap faces whose styles changed.

use asset_bsp::EntityEntry;

use crate::lightmap::{MAX_LIGHTSTYLES, StyleIntensities};

/// Source light-style sample rate (Hz).
pub const LIGHTSTYLE_FRAMERATE: f32 = 10.0;

/// Default patterns for styles 0–12 (Quake/Source convention):
/// `'a'` off, `'m'` normal, `'z'` double bright; intermediate letters
/// interpolate linearly.
const DEFAULT_PATTERNS: [&str; 13] = [
    "m",
    "mmnmmommommnonmmonqnmmo",
    "abcdefghijklmnopqrstuvwxyzyxwvutsrqponmlkjihgfedcba",
    "mmmmmaaaaammmmmaaaaaabcdefgabcdefg",
    "mamamamamama",
    "jklmnopqrstuvwxyzyxwvutsrqponmlkj",
    "nmonqnmomnmomomno",
    "mmmaaaabcdefgmmmmaaaammmaamm",
    "mmmaaammmaaammmabcdefaaaammmmabcdefmmmaaaa",
    "aaaaaaaazzzzzzzz",
    "mmamammmmammamamaaamammma",
    "abcdefghijklmnopqrrqponmlkjihgfedcba",
    "mmnnmmnnnmmnn",
];

/// Intensity of one pattern letter (`'a'..='z'`); non-letters clamp to
/// the nearest endpoint (`'a'`/`'z'`).
pub fn pattern_letter_intensity(letter: char) -> f32 {
    let alpha = (letter as i32 - 'a' as i32).clamp(0, 25) as f32;
    (alpha * 22.0) / 264.0
}

/// Sample a light-style pattern at `time_secs` (10 Hz discrete step,
/// matching Source/noclip's default non-smoothed animation). Empty
/// patterns return 1.0.
pub fn pattern_intensity(pattern: &str, time_secs: f32) -> f32 {
    let bytes = pattern.as_bytes();
    if bytes.is_empty() {
        return 1.0;
    }
    let time = if time_secs.is_finite() {
        time_secs.max(0.0) * LIGHTSTYLE_FRAMERATE
    } else {
        0.0
    };
    let index = ((time.floor() as i64).rem_euclid(bytes.len() as i64)) as usize;
    pattern_letter_intensity(bytes[index] as char)
}

/// Runtime light-style patterns + current sampled intensities.
#[derive(Debug, Clone, PartialEq)]
pub struct LightStyleState {
    patterns: Vec<String>,
    intensities: StyleIntensities,
}

impl Default for LightStyleState {
    fn default() -> Self {
        let mut patterns: Vec<String> = (0..MAX_LIGHTSTYLES).map(|_| "m".to_string()).collect();
        for (index, pattern) in DEFAULT_PATTERNS.iter().enumerate() {
            patterns[index] = (*pattern).to_string();
        }
        Self {
            patterns,
            intensities: [1.0; MAX_LIGHTSTYLES],
        }
    }
}

impl LightStyleState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Build state and apply `light*` entity pattern overrides (styles
    /// `>= 32`: `pattern` / `defaultstyle` / `spawnflags` bit 0).
    pub fn from_entities(entities: &[EntityEntry]) -> Self {
        let mut state = Self::new();
        for entity in entities {
            let Some(classname) = entity.classname() else {
                continue;
            };
            let lower = classname.trim().to_ascii_lowercase();
            if !matches!(
                lower.as_str(),
                "light" | "light_spot" | "light_glspot" | "light_environment"
            ) {
                continue;
            }
            let style = entity
                .get_str("style")
                .and_then(|v| v.trim().parse::<i32>().ok())
                .unwrap_or(-1);
            if !(32..MAX_LIGHTSTYLES as i32).contains(&style) {
                continue;
            }
            let style_index = style as usize;
            let explicit = entity
                .get_str("pattern")
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .map(str::to_string);
            let pattern = explicit.or_else(|| {
                entity
                    .get_str("defaultstyle")
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .filter(|&index| index < state.patterns.len())
                    .map(|index| state.patterns[index].clone())
            });
            let spawnflags = entity
                .get_str("spawnflags")
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(0);
            let is_on = spawnflags & 0x01 == 0;
            let effective = if is_on {
                pattern.unwrap_or_else(|| "m".to_string())
            } else {
                "a".to_string()
            };
            state.patterns[style_index] = effective;
        }
        state
    }

    /// Override one style pattern (empty pattern resets to `"m"`, matching
    /// noclip's `setPattern` behavior).
    pub fn set_pattern(&mut self, style: usize, pattern: &str) {
        if let Some(slot) = self.patterns.get_mut(style) {
            *slot = if pattern.is_empty() {
                "m".to_string()
            } else {
                pattern.to_string()
            };
        }
    }

    pub fn pattern(&self, style: usize) -> Option<&str> {
        self.patterns.get(style).map(String::as_str)
    }

    pub fn intensities(&self) -> &StyleIntensities {
        &self.intensities
    }

    /// Sample all patterns at `time_secs`; returns true when any intensity
    /// value changed (beyond a tiny float epsilon).
    pub fn update(&mut self, time_secs: f32) -> bool {
        let mut changed = false;
        for (index, pattern) in self.patterns.iter().enumerate() {
            let value = pattern_intensity(pattern, time_secs);
            if (self.intensities[index] - value).abs() > 1.0e-5 {
                self.intensities[index] = value;
                changed = true;
            }
        }
        changed
    }

    /// Freeze all intensities at the supplied time without reporting a
    /// change (deterministic capture seeding).
    pub fn set_time(&mut self, time_secs: f32) {
        for (index, pattern) in self.patterns.iter().enumerate() {
            self.intensities[index] = pattern_intensity(pattern, time_secs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(pairs: &[(&str, &str)]) -> EntityEntry {
        EntityEntry {
            fields: asset_kv::KvObject {
                entries: pairs
                    .iter()
                    .map(|(k, value)| {
                        (
                            (*k).to_string(),
                            asset_kv::KvValue::Str((*value).to_string()),
                        )
                    })
                    .collect(),
            },
        }
    }

    #[test]
    fn default_patterns_sample_expected_values() {
        assert_eq!(pattern_letter_intensity('a'), 0.0, "off");
        assert!((pattern_letter_intensity('m') - 1.0).abs() < 1e-6);
        assert!((pattern_letter_intensity('z') - 25.0 / 12.0).abs() < 1e-6);
        assert_eq!(pattern_intensity("", 1.0), 1.0);
        // Style 0 constant 1.0; style 1 flickers between letters.
        let mut state = LightStyleState::new();
        assert!(!state.update(0.0) || state.intensities()[0] == 1.0);
        assert!((state.intensities()[0] - 1.0).abs() < 1e-6);
        let samples: Vec<f32> = (0..12)
            .map(|i| pattern_intensity(DEFAULT_PATTERNS[1], i as f32 * 0.1))
            .collect();
        assert!(samples.iter().any(|v| (*v - 1.0).abs() > 1e-6));
        // 10 Hz step: two times inside one interval give the same sample.
        assert_eq!(
            pattern_intensity("abcdefghijklmnopqrstuvwxyz", 0.11),
            pattern_intensity("abcdefghijklmnopqrstuvwxyz", 0.19)
        );
    }

    #[test]
    fn update_reports_changes_for_animated_styles_only() {
        let mut state = LightStyleState::new();
        state.set_pattern(0, "m");
        for style in 13..MAX_LIGHTSTYLES {
            state.set_pattern(style, "m");
        }
        state.update(0.0);
        // Only default animated patterns 1..12 remain; time 0->1 changes at least one.
        assert!(state.update(1.0));
        // Constant styles stay at 1.0.
        assert_eq!(state.intensities()[0], 1.0);
        for style in 13..MAX_LIGHTSTYLES {
            assert_eq!(state.intensities()[style], 1.0);
        }
        // A fully constant table reports no change.
        let mut flat = LightStyleState::new();
        for style in 0..MAX_LIGHTSTYLES {
            flat.set_pattern(style, "m");
        }
        flat.update(0.0);
        assert!(!flat.update(5.0));
    }

    #[test]
    fn entity_overrides_style_patterns_and_start_off() {
        let entities = vec![
            entity(&[("classname", "light"), ("style", "32"), ("pattern", "ab")]),
            entity(&[
                ("classname", "light_spot"),
                ("style", "33"),
                ("defaultstyle", "4"),
            ]),
            entity(&[
                ("classname", "light"),
                ("style", "34"),
                ("pattern", "mz"),
                ("spawnflags", "1"),
            ]),
            entity(&[("classname", "light"), ("style", "12"), ("pattern", "z")]),
        ];
        let mut state = LightStyleState::from_entities(&entities);
        assert_eq!(state.pattern(32), Some("ab"));
        assert_eq!(state.pattern(33), Some(DEFAULT_PATTERNS[4]));
        assert_eq!(state.pattern(34), Some("a"), "start-off forces 'a'");
        // style < 32 is ignored (defaults untouched).
        assert_eq!(state.pattern(12), Some(DEFAULT_PATTERNS[12]));
        state.update(0.0);
        assert_eq!(state.intensities()[32], 0.0);
        state.update(0.1);
        assert!(state.intensities()[32] > 0.0);
    }

    /// HL2_DIR-gated content evidence: shipped `d1_eli_01.bsp` has baked
    /// faces using default animated light style 1 (`'m'`/`'n'`/`'o'`...),
    /// so the runtime style table changes its intensity over time even
    /// with no `light` entity pattern override.
    #[test]
    fn hl2_eli_01_default_style_1_animates_on_baked_faces() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = root.join("hl2").join("maps").join("d1_eli_01.bsp");
        if !path.is_file() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read d1_eli_01");
        let bsp = asset_bsp::BspFile::parse(&bytes).expect("eli_01 parses");
        let faces = bsp.faces().expect("faces");
        let style1_faces = faces
            .iter()
            .filter(|face| face.styles().contains(&1))
            .count();
        assert!(
            style1_faces > 0,
            "eli_01 must have baked faces using default style 1"
        );
        let entities = bsp.entities().expect("entities");
        let mut state = LightStyleState::from_entities(&entities);
        let pattern = state.pattern(1).expect("style 1 pattern").to_string();
        let mut samples = std::collections::BTreeSet::new();
        for step in 0..120 {
            state.update(step as f32 * 0.1);
            samples.insert((state.intensities()[1] * 1_000_000.0).round() as i64);
        }
        eprintln!(
            "eli_01 lightstyles: style1 faces={style1_faces} pattern={pattern:?} distinct_samples={}",
            samples.len()
        );
        assert!(samples.len() > 1, "style 1 must animate across time");
        assert!(
            state.pattern(32).is_some(),
            "64-slot style table covers shipped styles up to 44"
        );
    }
}
