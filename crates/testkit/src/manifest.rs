//! Reference manifest (`goldens/manifest.toml`): per-pose provenance and
//! tolerance overrides for `xtask golden run`.
//!
//! Format (a strict TOML subset, parsed by hand so every error carries a
//! 1-based line number; TOML was chosen over JSON because a manifest is
//! hand-edited often and comments/section headers make that pleasant):
//!
//! ```toml
//! # Goldens stay local (R-12); this file describes them, it is not one.
//! [defaults]
//! threshold = 16
//! max_pct = 2.0
//! max_mean = 4.0
//!
//! [poses.coast_bridge]
//! source = "hl2"        # "hl2" | "noclip" | "ours"
//! notes = "eye-level, looking east along the bridge"
//! threshold = 24        # optional per-pose overrides
//! max_pct = 5.0
//! max_mean = 8.0
//! ```
//!
//! Rules: sections are exactly `[defaults]` or `[poses.<stem>]` (stem =
//! `[A-Za-z0-9_.-]+`); keys are `source`, `notes`, `threshold`, `max_pct`,
//! `max_mean`; string values are double-quoted (escapes `\"`, `\\`, `\n`,
//! `\t`, `\r`); `#` comments run outside strings. Unknown keys/sections,
//! duplicate keys/sections, malformed lines, and out-of-range numbers are
//! errors with line numbers. An absent manifest is an empty manifest;
//! `xtask golden run` treats a *present but invalid* manifest as fatal.
//!
//! Tolerance resolution for a pose (highest precedence first):
//! per-pose entry > `[defaults]` > CLI argument > built-in defaults
//! (`threshold 16`, `max_pct 2.0`, `max_mean 4.0` — the `golden compare`
//! defaults).

use std::collections::BTreeMap;
use std::fmt;
use std::str::FromStr;

/// Built-in fallbacks matching `golden compare` defaults.
pub const DEFAULT_THRESHOLD: u8 = 16;
/// Built-in fallback for `--max-pct`.
pub const DEFAULT_MAX_PCT: f32 = 2.0;
/// Built-in fallback for `--max-mean`.
pub const DEFAULT_MAX_MEAN: f32 = 4.0;

/// Where a golden reference image came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceSource {
    /// Rendered by the original HL2 executable.
    Hl2,
    /// Rendered by the noclip viewer (reference for “does it look right?”).
    Noclip,
    /// Rendered by this project (`source-rs`).
    Ours,
}

impl ReferenceSource {
    /// The manifest token (`hl2` / `noclip` / `ours`).
    pub fn as_str(self) -> &'static str {
        match self {
            ReferenceSource::Hl2 => "hl2",
            ReferenceSource::Noclip => "noclip",
            ReferenceSource::Ours => "ours",
        }
    }
}

impl fmt::Display for ReferenceSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ReferenceSource {
    type Err = ManifestError;

    fn from_str(s: &str) -> Result<Self, ManifestError> {
        match s.to_ascii_lowercase().as_str() {
            "hl2" => Ok(ReferenceSource::Hl2),
            "noclip" => Ok(ReferenceSource::Noclip),
            "ours" => Ok(ReferenceSource::Ours),
            _ => Err(ManifestError {
                line: 0,
                message: format!("invalid source `{s}` (expected `hl2`, `noclip`, or `ours`)"),
            }),
        }
    }
}

/// One manifest section's fields (all optional).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ManifestEntry {
    /// Provenance of the golden (`source = "..."`).
    pub source: Option<ReferenceSource>,
    /// Free-form camera/provenance notes.
    pub notes: Option<String>,
    /// Per-channel delta threshold override.
    pub threshold: Option<u8>,
    /// Percent-over-threshold limit override.
    pub max_pct: Option<f32>,
    /// Mean-absolute-error limit override.
    pub max_mean: Option<f32>,
}

/// A parsed `goldens/manifest.toml`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GoldenManifest {
    /// The `[defaults]` section (empty when absent).
    pub defaults: ManifestEntry,
    /// Per-pose entries keyed by pose stem, in filename order.
    pub entries: BTreeMap<String, ManifestEntry>,
}

/// A manifest parse failure. `line` is 1-based; `0` means not line-specific
/// (only reachable via [`ReferenceSource`] `FromStr`, which callers re-tag).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestError {
    /// 1-based line number, or 0 when not line-specific.
    pub line: usize,
    /// Human-readable description (without the line prefix).
    pub message: String,
}

impl ManifestError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "line {}: {}", self.line, self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for ManifestError {}

/// Strip a `#` comment that starts outside a double-quoted string.
fn strip_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    for (index, &byte) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match byte {
            b'\\' if in_string => escaped = true,
            b'"' => in_string = !in_string,
            b'#' if !in_string => return &line[..index],
            _ => {}
        }
    }
    line
}

/// Current section being filled plus its identity for duplicate detection.
enum Section {
    Defaults,
    Pose(String),
}

fn is_stem_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

fn parse_string_value(text: &str, line: usize, key: &str) -> Result<String, ManifestError> {
    let text = text.trim();
    let Some(rest) = text.strip_prefix('"') else {
        return Err(ManifestError::at(
            line,
            format!("`{key}` expects a double-quoted string, got `{text}`"),
        ));
    };
    let mut out = String::new();
    let mut chars = rest.char_indices();
    while let Some((index, c)) = chars.next() {
        match c {
            '"' => {
                let trailing = rest[index + 1..].trim();
                if !trailing.is_empty() {
                    return Err(ManifestError::at(
                        line,
                        format!(
                            "unexpected trailing characters after `{key}` string: `{trailing}`"
                        ),
                    ));
                }
                return Ok(out);
            }
            '\\' => {
                let (_, escaped) = chars.next().ok_or_else(|| {
                    ManifestError::at(line, format!("unterminated `{key}` string"))
                })?;
                match escaped {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    'r' => out.push('\r'),
                    other => {
                        return Err(ManifestError::at(
                            line,
                            format!("invalid escape `\\{other}` in `{key}` string"),
                        ));
                    }
                }
            }
            _ => out.push(c),
        }
    }
    Err(ManifestError::at(
        line,
        format!("unterminated `{key}` string"),
    ))
}

fn parse_f32_value(text: &str, line: usize, key: &str) -> Result<f32, ManifestError> {
    let text = text.trim();
    let value: f32 = text.parse().map_err(|_| {
        ManifestError::at(line, format!("invalid {key} value `{text}` (not a number)"))
    })?;
    if !value.is_finite() || value < 0.0 {
        return Err(ManifestError::at(
            line,
            format!("{key} {value} out of range (need finite and >= 0)"),
        ));
    }
    Ok(value)
}

fn set_entry_field(
    entry: &mut ManifestEntry,
    key: &str,
    value: &str,
    line: usize,
) -> Result<(), ManifestError> {
    match key {
        "source" => {
            let text = parse_string_value(value, line, key)?;
            entry.source = Some(text.parse::<ReferenceSource>().map_err(|mut err| {
                err.line = line;
                err
            })?);
        }
        "notes" => entry.notes = Some(parse_string_value(value, line, key)?),
        "threshold" => {
            let text = value.trim();
            let parsed = text.parse::<u32>().map_err(|_| {
                ManifestError::at(
                    line,
                    format!("invalid threshold value `{text}` (not a non-negative integer)"),
                )
            })?;
            let threshold = u8::try_from(parsed).map_err(|_| {
                ManifestError::at(
                    line,
                    format!("threshold {parsed} out of range (need 0..=255)"),
                )
            })?;
            entry.threshold = Some(threshold);
        }
        "max_pct" => entry.max_pct = Some(parse_f32_value(value, line, key)?),
        "max_mean" => entry.max_mean = Some(parse_f32_value(value, line, key)?),
        other => {
            return Err(ManifestError::at(
                line,
                format!(
                    "unknown key `{other}` (expected source, notes, threshold, max_pct, max_mean)"
                ),
            ));
        }
    }
    Ok(())
}

fn entry_field_is_set(entry: &ManifestEntry, key: &str) -> bool {
    match key {
        "source" => entry.source.is_some(),
        "notes" => entry.notes.is_some(),
        "threshold" => entry.threshold.is_some(),
        "max_pct" => entry.max_pct.is_some(),
        "max_mean" => entry.max_mean.is_some(),
        _ => false,
    }
}

impl GoldenManifest {
    /// Parse manifest text (see the module docs for the format).
    ///
    /// # Errors
    ///
    /// [`ManifestError`] with the offending 1-based line number for
    /// unknown/duplicate keys or sections, malformed lines or strings,
    /// invalid sources, and out-of-range numbers.
    pub fn parse(text: &str) -> Result<Self, ManifestError> {
        let mut manifest = GoldenManifest::default();
        let mut current: Option<Section> = None;
        let mut seen_defaults = false;
        let mut seen_poses: Vec<String> = Vec::new();

        for (index, raw_line) in text.lines().enumerate() {
            let line = index + 1;
            let trimmed = strip_comment(raw_line).trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(section_text) = trimmed.strip_prefix('[') {
                let Some(inner) = section_text.strip_suffix(']') else {
                    return Err(ManifestError::at(
                        line,
                        format!("malformed section header `{trimmed}` (missing `]`)"),
                    ));
                };
                let inner = inner.trim();
                if inner == "defaults" {
                    if seen_defaults {
                        return Err(ManifestError::at(line, "duplicate `[defaults]` section"));
                    }
                    seen_defaults = true;
                    current = Some(Section::Defaults);
                } else if let Some(stem) = inner.strip_prefix("poses.") {
                    if stem.is_empty() || !stem.chars().all(is_stem_char) {
                        return Err(ManifestError::at(
                            line,
                            format!(
                                "invalid pose stem `{stem}` in section `[{inner}]` (expected [A-Za-z0-9_.-]+)"
                            ),
                        ));
                    }
                    if seen_poses.iter().any(|seen| seen == stem) {
                        return Err(ManifestError::at(
                            line,
                            format!("duplicate `[poses.{stem}]` section"),
                        ));
                    }
                    seen_poses.push(stem.to_string());
                    manifest
                        .entries
                        .insert(stem.to_string(), ManifestEntry::default());
                    current = Some(Section::Pose(stem.to_string()));
                } else {
                    return Err(ManifestError::at(
                        line,
                        format!(
                            "unknown section `[{inner}]` (expected `[defaults]` or `[poses.<stem>]`)"
                        ),
                    ));
                }
                continue;
            }

            let Some((key, value)) = trimmed.split_once('=') else {
                return Err(ManifestError::at(
                    line,
                    format!("expected `key = value` or `[section]`, got `{trimmed}`"),
                ));
            };
            let key = key.trim();
            let Some(section) = &current else {
                return Err(ManifestError::at(
                    line,
                    format!("`{key} = ...` appears before any `[section]` header"),
                ));
            };
            let entry = match section {
                Section::Defaults => &mut manifest.defaults,
                Section::Pose(stem) => manifest
                    .entries
                    .get_mut(stem)
                    .expect("pose section inserted above"),
            };
            if entry_field_is_set(entry, key) {
                return Err(ManifestError::at(line, format!("duplicate key `{key}`")));
            }
            set_entry_field(entry, key, value, line)?;
        }
        Ok(manifest)
    }

    /// The per-pose entry for `stem`, if the manifest has one.
    pub fn entry_for(&self, stem: &str) -> Option<&ManifestEntry> {
        self.entries.get(stem)
    }

    /// Provenance for `stem` from its per-pose entry (defaults carry no
    /// provenance in practice; entry-only lookup keeps that honest).
    pub fn source_for(&self, stem: &str) -> Option<ReferenceSource> {
        self.entry_for(stem).and_then(|entry| entry.source)
    }

    /// Effective threshold: entry > `[defaults]` > CLI > [`DEFAULT_THRESHOLD`].
    pub fn threshold_for(&self, stem: &str, cli: Option<u8>) -> u8 {
        self.entry_for(stem)
            .and_then(|entry| entry.threshold)
            .or(self.defaults.threshold)
            .or(cli)
            .unwrap_or(DEFAULT_THRESHOLD)
    }

    /// Effective max-pct: entry > `[defaults]` > CLI > [`DEFAULT_MAX_PCT`].
    pub fn max_pct_for(&self, stem: &str, cli: Option<f32>) -> f32 {
        self.entry_for(stem)
            .and_then(|entry| entry.max_pct)
            .or(self.defaults.max_pct)
            .or(cli)
            .unwrap_or(DEFAULT_MAX_PCT)
    }

    /// Effective max-mean: entry > `[defaults]` > CLI > [`DEFAULT_MAX_MEAN`].
    pub fn max_mean_for(&self, stem: &str, cli: Option<f32>) -> f32 {
        self.entry_for(stem)
            .and_then(|entry| entry.max_mean)
            .or(self.defaults.max_mean)
            .or(cli)
            .unwrap_or(DEFAULT_MAX_MEAN)
    }
}

impl FromStr for GoldenManifest {
    type Err = ManifestError;

    fn from_str(s: &str) -> Result<Self, ManifestError> {
        Self::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
# goldens stay local
[defaults]
threshold = 16
max_pct = 2.0
max_mean = 4.0

[poses.coast_bridge]
source = \"hl2\"
notes = \"eye-level, looking east # not a comment\"
threshold = 24
max_pct = 5.0

[poses.station_spawn]
source = \"noclip\"
notes = \"spawn vista\"
";

    #[test]
    fn parses_full_manifest_with_defaults_and_entries() {
        let manifest = GoldenManifest::parse(SAMPLE).expect("sample parses");
        assert_eq!(manifest.defaults.threshold, Some(16));
        assert_eq!(manifest.defaults.max_pct, Some(2.0));
        assert_eq!(manifest.defaults.max_mean, Some(4.0));

        let bridge = manifest.entry_for("coast_bridge").expect("bridge entry");
        assert_eq!(bridge.source, Some(ReferenceSource::Hl2));
        assert_eq!(
            bridge.notes.as_deref(),
            Some("eye-level, looking east # not a comment")
        );
        assert_eq!(bridge.threshold, Some(24));
        assert_eq!(bridge.max_pct, Some(5.0));
        assert_eq!(bridge.max_mean, None);

        let spawn = manifest.entry_for("station_spawn").expect("spawn entry");
        assert_eq!(spawn.source, Some(ReferenceSource::Noclip));
        assert_eq!(
            manifest.source_for("coast_bridge"),
            Some(ReferenceSource::Hl2)
        );
        assert_eq!(manifest.source_for("unknown"), None);
        assert_eq!(manifest.entries.len(), 2);
    }

    #[test]
    fn tolerance_resolution_precedence_entry_defaults_cli_builtin() {
        let manifest = GoldenManifest::parse(SAMPLE).expect("parses");
        // Entry beats defaults and CLI.
        assert_eq!(manifest.threshold_for("coast_bridge", Some(8)), 24);
        assert_eq!(manifest.max_pct_for("coast_bridge", Some(1.0)), 5.0);
        // Entry without the key falls back to [defaults], then CLI, then builtin.
        assert_eq!(manifest.max_mean_for("coast_bridge", Some(9.0)), 4.0);
        assert_eq!(manifest.threshold_for("station_spawn", Some(8)), 16);
        // Unknown pose: defaults, then CLI, then builtins.
        assert_eq!(manifest.threshold_for("nope", Some(8)), 16);
        assert_eq!(manifest.max_pct_for("nope", Some(1.0)), 2.0);
        assert_eq!(manifest.max_mean_for("nope", None), 4.0);

        let empty = GoldenManifest::parse("").expect("empty parses");
        assert_eq!(empty.threshold_for("x", None), DEFAULT_THRESHOLD);
        assert_eq!(empty.threshold_for("x", Some(3)), 3);
        assert_eq!(empty.max_pct_for("x", Some(7.5)), 7.5);
        assert_eq!(empty.max_mean_for("x", None), DEFAULT_MAX_MEAN);
    }

    #[test]
    fn source_tokens_parsing() {
        assert_eq!(
            "hl2".parse::<ReferenceSource>().expect("hl2"),
            ReferenceSource::Hl2
        );
        assert_eq!(
            "HL2".parse::<ReferenceSource>().expect("case-insensitive"),
            ReferenceSource::Hl2
        );
        assert_eq!(
            "Noclip".parse::<ReferenceSource>().expect("noclip"),
            ReferenceSource::Noclip
        );
        assert_eq!(
            "ours".parse::<ReferenceSource>().expect("ours"),
            ReferenceSource::Ours
        );
        assert!("valve".parse::<ReferenceSource>().is_err());
        assert_eq!(ReferenceSource::Hl2.to_string(), "hl2");
        assert_eq!(ReferenceSource::Noclip.as_str(), "noclip");
    }

    #[test]
    fn string_escapes_and_empty_notes() {
        let text = "[poses.a]\nnotes = \"say \\\"hi\\\"\\nnext\"\nsource = \"ours\"\n";
        let manifest = GoldenManifest::parse(text).expect("escapes parse");
        assert_eq!(
            manifest.entry_for("a").expect("entry").notes.as_deref(),
            Some("say \"hi\"\nnext")
        );
        let empty_notes = "[poses.a]\nnotes = \"\"\n";
        let manifest = GoldenManifest::parse(empty_notes).expect("empty notes");
        assert_eq!(
            manifest.entry_for("a").expect("entry").notes.as_deref(),
            Some("")
        );
    }

    #[test]
    fn errors_carry_line_numbers() {
        let cases: &[(&str, usize, &str)] = &[
            // Unknown key on line 3.
            (
                "[poses.a]\nsource = \"hl2\"\nbogus = 1\n",
                3,
                "unknown key `bogus`",
            ),
            // Unknown section.
            ("[poses]\n", 1, "unknown section"),
            ("[other.a]\n", 1, "unknown section"),
            // Duplicate section / key.
            ("[poses.a]\n[poses.a]\n", 2, "duplicate `[poses.a]` section"),
            (
                "[defaults]\n[defaults]\n",
                2,
                "duplicate `[defaults]` section",
            ),
            (
                "[poses.a]\nnotes = \"x\"\nnotes = \"y\"\n",
                3,
                "duplicate key `notes`",
            ),
            // Bad source / numbers.
            (
                "[poses.a]\nsource = \"valve\"\n",
                2,
                "invalid source `valve`",
            ),
            ("[poses.a]\nthreshold = 256\n", 2, "out of range"),
            (
                "[poses.a]\nthreshold = -1\n",
                2,
                "not a non-negative integer",
            ),
            (
                "[poses.a]\nthreshold = 1.5\n",
                2,
                "not a non-negative integer",
            ),
            ("[poses.a]\nmax_pct = -1.0\n", 2, "out of range"),
            ("[poses.a]\nmax_mean = inf\n", 2, "out of range"),
            ("[poses.a]\nmax_mean = soon\n", 2, "not a number"),
            // Malformed lines / strings / keys.
            (
                "[poses.a]\nnotes = \"unterminated\n",
                2,
                "unterminated `notes` string",
            ),
            (
                "[poses.a]\nnotes = 'single'\n",
                2,
                "expects a double-quoted string",
            ),
            ("[poses.a]\nnotes = \"x\" junk\n", 2, "trailing characters"),
            (
                "[poses.a]\nnotes = \"bad \\q escape\"\n",
                2,
                "invalid escape",
            ),
            ("notes = \"x\"\n", 1, "before any `[section]`"),
            ("just some words\n", 1, "expected `key = value`"),
            ("[poses.a\n", 1, "missing `]`"),
            ("[poses.]\n", 1, "invalid pose stem"),
            ("[poses.a b]\n", 1, "invalid pose stem"),
        ];
        for (text, line, needle) in cases {
            let err = GoldenManifest::parse(text).expect_err("must error");
            assert_eq!(err.line, *line, "{text:?} -> {err}");
            assert!(
                err.to_string().starts_with(&format!("line {line}: ")),
                "{err}"
            );
            assert!(err.message.contains(needle), "{text:?} -> {err}");
        }
    }

    #[test]
    fn comments_blanks_and_integer_floats_parse() {
        let text = "\
# leading comment

[defaults] # trailing comment
max_pct = 3 # integer is a valid float
max_mean = 4.5

# another section
[poses.a] # c
source = \"ours\"
";
        let manifest = GoldenManifest::parse(text).expect("parses");
        assert_eq!(manifest.defaults.max_pct, Some(3.0));
        assert_eq!(manifest.defaults.max_mean, Some(4.5));
        assert_eq!(manifest.source_for("a"), Some(ReferenceSource::Ours));
    }

    #[test]
    fn via_from_str_round_trip_shape() {
        let manifest: GoldenManifest = SAMPLE.parse().expect("FromStr parses");
        assert_eq!(manifest.entries.len(), 2);
        assert!(
            GoldenManifest::parse("# only comments\n\n")
                .expect("comment-only")
                .entries
                .is_empty()
        );
    }
}
