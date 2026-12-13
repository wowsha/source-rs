//! Golden-pose file format: plain text, one `key value...` per line.
//!
//! Stable format (the full contract):
//!
//! ```text
//! # comment lines start with '#'; blank lines are ignored
//! map <name>            e.g. map d1_trainstation_01   (one token, no spaces)
//! pos <x> <y> <z>       camera eye position, Hammer units (app --position)
//! angles <pitch> <yaw>  degrees, Source convention: pitch positive looks
//!                       down, yaw 0 = +X, 90 = +Y (app --angles)
//! fov <deg>             vertical FOV, finite, 0 < fov < 180
//! size <w> <h>          screenshot size in pixels, both > 0
//! mode walk|fly         walk = app default; fly adds app --fly
//! ```
//!
//! Rules: all six fields are required exactly once; `#` starts a comment
//! anywhere on a line (trailing comments allowed); numbers must parse as
//! finite values. Every error carries the 1-based line number that
//! caused it (missing-field errors have no line). [`PoseFile`]'s
//! `Display` output is the normalized form: fixed field order
//! (`map`, `pos`, `angles`, `fov`, `size`, `mode`), one field per line,
//! numbers via [`format_number`]. `parse(pose.to_string())` round-trips.

use std::fmt;
use std::str::FromStr;

/// Camera mode of a golden pose (app's walk/fly camera choice).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoseMode {
    /// App default walk controller (`--position` seeds the spawn eye).
    Walk,
    /// App free-fly camera (`--fly`).
    Fly,
}

impl PoseMode {
    /// The format token (`walk` / `fly`).
    pub fn as_str(self) -> &'static str {
        match self {
            PoseMode::Walk => "walk",
            PoseMode::Fly => "fly",
        }
    }
}

impl fmt::Display for PoseMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PoseMode {
    type Err = PoseError;

    fn from_str(s: &str) -> Result<Self, PoseError> {
        match s.to_ascii_lowercase().as_str() {
            "walk" => Ok(PoseMode::Walk),
            "fly" => Ok(PoseMode::Fly),
            _ => Err(PoseError {
                line: 0,
                message: format!("invalid mode `{s}` (expected `walk` or `fly`)"),
            }),
        }
    }
}

/// A golden pose: one reproducible `app --screenshot` invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct PoseFile {
    /// Map name as written after `map` (e.g. `d1_trainstation_01` or
    /// `maps/d1_trainstation_01.bsp`); passed verbatim to app `--map`.
    pub map: String,
    /// Camera eye position in Hammer units, `[x, y, z]` (app `--position`).
    pub pos: [f32; 3],
    /// Source angles `[pitch, yaw]` in degrees (app `--angles`); pitch
    /// positive looks down.
    pub angles: [f32; 2],
    /// Vertical field of view in degrees (app `--fov`).
    pub fov: f32,
    /// Screenshot width in pixels (app `--width`).
    pub width: u32,
    /// Screenshot height in pixels (app `--height`).
    pub height: u32,
    /// Walk/fly camera mode.
    pub mode: PoseMode,
}

/// A pose-file parse failure. `line` is 1-based; `0` means the error is
/// not tied to a specific line (missing field, mode token parse).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoseError {
    /// 1-based line number, or 0 when not line-specific.
    pub line: usize,
    /// Human-readable description (without the line prefix).
    pub message: String,
}

impl PoseError {
    fn at(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for PoseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "line {}: {}", self.line, self.message)
        } else {
            f.write_str(&self.message)
        }
    }
}

impl std::error::Error for PoseError {}

/// Stable number formatting shared by [`PoseFile`]'s `Display` output
/// and CLI argument builders: `-0` normalizes to `0`, integral values
/// print without a `.0` suffix (`90.0` -> `90`), everything else uses
/// Rust's shortest-round-trip `Debug` form (`64.5`, `1e-5`).
/// `format_number(v).parse::<f32>() == v` for every finite `v`.
pub fn format_number(value: f32) -> String {
    if value == 0.0 {
        return "0".to_string();
    }
    let text = format!("{value:?}");
    match text.strip_suffix(".0") {
        Some(stripped) => stripped.to_string(),
        None => text,
    }
}

fn parse_f32(token: &str, line: usize, what: &str) -> Result<f32, PoseError> {
    let value: f32 = token.parse().map_err(|_| {
        PoseError::at(
            line,
            format!("invalid {what} value `{token}` (not a number)"),
        )
    })?;
    if !value.is_finite() {
        return Err(PoseError::at(
            line,
            format!("invalid {what} value `{token}` (not finite)"),
        ));
    }
    Ok(value)
}

fn parse_u32(token: &str, line: usize, what: &str) -> Result<u32, PoseError> {
    token.parse::<u32>().map_err(|_| {
        PoseError::at(
            line,
            format!("invalid {what} value `{token}` (not a number)"),
        )
    })
}

fn expect_len(tokens: &[&str], expected: usize, line: usize, key: &str) -> Result<(), PoseError> {
    let got = tokens.len() - 1;
    if got == expected {
        Ok(())
    } else {
        Err(PoseError::at(
            line,
            format!("`{key}` expects {expected} value(s), got {got}"),
        ))
    }
}

impl PoseFile {
    /// Parse a pose file (see the module docs for the format).
    ///
    /// # Errors
    ///
    /// [`PoseError`] with the offending 1-based line number for unknown
    /// keys, wrong arity, unparsable/non-finite numbers, duplicate
    /// fields, out-of-range `fov`/`size`, or an unknown `mode`; a
    /// line-0 [`PoseError`] naming the missing field(s) otherwise.
    pub fn parse(text: &str) -> Result<Self, PoseError> {
        let mut map: Option<String> = None;
        let mut pos: Option<[f32; 3]> = None;
        let mut angles: Option<[f32; 2]> = None;
        let mut fov: Option<f32> = None;
        let mut size: Option<(u32, u32)> = None;
        let mut mode: Option<PoseMode> = None;

        for (index, raw_line) in text.lines().enumerate() {
            let line = index + 1;
            let without_comment = match raw_line.find('#') {
                Some(at) => &raw_line[..at],
                None => raw_line,
            };
            let tokens: Vec<&str> = without_comment.split_whitespace().collect();
            if tokens.is_empty() {
                continue;
            }
            let key = tokens[0];
            match key {
                "map" => {
                    expect_len(&tokens, 1, line, key)?;
                    if map.is_some() {
                        return Err(PoseError::at(line, "duplicate `map` field"));
                    }
                    map = Some(tokens[1].to_string());
                }
                "pos" => {
                    expect_len(&tokens, 3, line, key)?;
                    if pos.is_some() {
                        return Err(PoseError::at(line, "duplicate `pos` field"));
                    }
                    pos = Some([
                        parse_f32(tokens[1], line, "pos x")?,
                        parse_f32(tokens[2], line, "pos y")?,
                        parse_f32(tokens[3], line, "pos z")?,
                    ]);
                }
                "angles" => {
                    expect_len(&tokens, 2, line, key)?;
                    if angles.is_some() {
                        return Err(PoseError::at(line, "duplicate `angles` field"));
                    }
                    angles = Some([
                        parse_f32(tokens[1], line, "pitch")?,
                        parse_f32(tokens[2], line, "yaw")?,
                    ]);
                }
                "fov" => {
                    expect_len(&tokens, 1, line, key)?;
                    if fov.is_some() {
                        return Err(PoseError::at(line, "duplicate `fov` field"));
                    }
                    let value = parse_f32(tokens[1], line, "fov")?;
                    if !(value > 0.0 && value < 180.0) {
                        return Err(PoseError::at(
                            line,
                            format!("fov {value} out of range (need 0 < fov < 180)"),
                        ));
                    }
                    fov = Some(value);
                }
                "size" => {
                    expect_len(&tokens, 2, line, key)?;
                    if size.is_some() {
                        return Err(PoseError::at(line, "duplicate `size` field"));
                    }
                    let width = parse_u32(tokens[1], line, "size width")?;
                    let height = parse_u32(tokens[2], line, "size height")?;
                    if width == 0 || height == 0 {
                        return Err(PoseError::at(
                            line,
                            format!("size {width} {height} invalid (both must be > 0)"),
                        ));
                    }
                    size = Some((width, height));
                }
                "mode" => {
                    expect_len(&tokens, 1, line, key)?;
                    if mode.is_some() {
                        return Err(PoseError::at(line, "duplicate `mode` field"));
                    }
                    mode = Some(tokens[1].parse::<PoseMode>().map_err(|mut err| {
                        err.line = line;
                        err
                    })?);
                }
                other => {
                    return Err(PoseError::at(
                        line,
                        format!(
                            "unknown key `{other}` (expected map, pos, angles, fov, size, mode)"
                        ),
                    ));
                }
            }
        }

        let mut missing: Vec<&str> = Vec::new();
        if map.is_none() {
            missing.push("map");
        }
        if pos.is_none() {
            missing.push("pos");
        }
        if angles.is_none() {
            missing.push("angles");
        }
        if fov.is_none() {
            missing.push("fov");
        }
        if size.is_none() {
            missing.push("size");
        }
        if mode.is_none() {
            missing.push("mode");
        }
        if !missing.is_empty() {
            return Err(PoseError {
                line: 0,
                message: format!("missing required field(s): {}", missing.join(", ")),
            });
        }

        let (width, height) = size.expect("size checked above");
        Ok(Self {
            map: map.expect("map checked above"),
            pos: pos.expect("pos checked above"),
            angles: angles.expect("angles checked above"),
            fov: fov.expect("fov checked above"),
            width,
            height,
            mode: mode.expect("mode checked above"),
        })
    }

    /// `x,y,z` app `--position` argument, [`format_number`] per component.
    pub fn position_arg(&self) -> String {
        format!(
            "{},{},{}",
            format_number(self.pos[0]),
            format_number(self.pos[1]),
            format_number(self.pos[2])
        )
    }

    /// `pitch,yaw` app `--angles` argument, [`format_number`] per component.
    pub fn angles_arg(&self) -> String {
        format!(
            "{},{}",
            format_number(self.angles[0]),
            format_number(self.angles[1])
        )
    }
}

impl fmt::Display for PoseFile {
    /// Normalized serialization (see module docs); `to_string()` on a
    /// `PoseFile` is this output and `parse` of it round-trips.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "map {}", self.map)?;
        writeln!(
            f,
            "pos {} {} {}",
            format_number(self.pos[0]),
            format_number(self.pos[1]),
            format_number(self.pos[2])
        )?;
        writeln!(
            f,
            "angles {} {}",
            format_number(self.angles[0]),
            format_number(self.angles[1])
        )?;
        writeln!(f, "fov {}", format_number(self.fov))?;
        writeln!(f, "size {} {}", self.width, self.height)?;
        writeln!(f, "mode {}", self.mode)?;
        Ok(())
    }
}

impl FromStr for PoseFile {
    type Err = PoseError;

    fn from_str(s: &str) -> Result<Self, PoseError> {
        Self::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "\
# spawn vista (comment line)
map d1_trainstation_01

pos 128 -64 64.5 # trailing comment
angles -5 90
fov 90
size 1920 1080
mode fly
";

    const NORMALIZED: &str = "\
map d1_trainstation_01
pos 128 -64 64.5
angles -5 90
fov 90
size 1920 1080
mode fly
";

    #[test]
    fn parses_full_sample_with_comments_and_blanks() {
        let pose = PoseFile::parse(SAMPLE).expect("sample parses");
        assert_eq!(pose.map, "d1_trainstation_01");
        assert_eq!(pose.pos, [128.0, -64.0, 64.5]);
        assert_eq!(pose.angles, [-5.0, 90.0]);
        assert_eq!(pose.fov, 90.0);
        assert_eq!((pose.width, pose.height), (1920, 1080));
        assert_eq!(pose.mode, PoseMode::Fly);
        assert_eq!(pose.position_arg(), "128,-64,64.5");
        assert_eq!(pose.angles_arg(), "-5,90");
    }

    #[test]
    fn serialize_is_normalized_and_round_trips() {
        let pose = PoseFile::parse(SAMPLE).expect("sample parses");
        assert_eq!(pose.to_string(), NORMALIZED);
        let again = PoseFile::parse(&pose.to_string()).expect("serialized parses");
        assert_eq!(again, pose);
        // Via FromStr too.
        let via_from_str: PoseFile = NORMALIZED.parse().expect("FromStr parses");
        assert_eq!(via_from_str, pose);
    }

    #[test]
    fn walk_mode_and_negative_zero_normalize() {
        let text = "map m\npos -0 0.0 3\nangles 0 -0.0\nfov 74.5\nsize 640 480\nmode walk\n";
        let pose = PoseFile::parse(text).expect("parses");
        assert_eq!(pose.mode, PoseMode::Walk);
        let out = pose.to_string();
        assert!(out.contains("pos 0 0 3\n"), "{out}");
        assert!(out.contains("angles 0 0\n"), "{out}");
        assert!(out.contains("fov 74.5\n"), "{out}");
        assert_eq!(PoseFile::parse(&out).expect("round-trips"), pose);
    }

    #[test]
    fn format_number_is_stable_and_round_trips() {
        assert_eq!(format_number(0.0), "0");
        assert_eq!(format_number(-0.0), "0");
        assert_eq!(format_number(90.0), "90");
        assert_eq!(format_number(-5.0), "-5");
        assert_eq!(format_number(64.5), "64.5");
        for value in [0.1f32, -1234.5678, 1e-5, 3.0e7] {
            let text = format_number(value);
            assert_eq!(text.parse::<f32>().expect("parses back"), value, "{value}");
        }
    }

    #[test]
    fn bad_lines_report_line_numbers() {
        let cases: &[(&str, usize, &str)] = &[
            // Unknown key on line 3.
            ("map m\npos 1 2 3\nbogus 1\n", 3, "unknown key `bogus`"),
            // Wrong arity for pos (line 2).
            ("map m\npos 1 2\n", 2, "`pos` expects 3 value(s), got 2"),
            // Extra values also error (line 1).
            ("fov 90 91\n", 1, "`fov` expects 1 value(s), got 2"),
            // Non-numeric coordinate (line 2).
            ("map m\npos 1 two 3\n", 2, "invalid pos y value `two`"),
            // Non-finite numbers are rejected, not silently accepted.
            ("map m\npos 1 inf 3\n", 2, "not finite"),
            ("map m\nangles nan 0\n", 2, "not finite"),
            // Bad mode token (line 6 of full file below uses line 1 here).
            ("mode run\n", 1, "invalid mode `run`"),
            // FOV out of range.
            ("fov 180\n", 1, "out of range"),
            ("fov 0\n", 1, "out of range"),
            // Zero size.
            ("size 0 10\n", 1, "both must be > 0"),
            // Non-numeric size.
            ("size wide 10\n", 1, "invalid size width"),
        ];
        for (text, line, needle) in cases {
            let err = PoseFile::parse(text).expect_err("must error");
            assert_eq!(err.line, *line, "{text:?} -> {err}");
            assert!(
                err.to_string().starts_with(&format!("line {line}: ")),
                "{err}"
            );
            assert!(err.message.contains(needle), "{text:?} -> {err}");
        }
    }

    #[test]
    fn duplicate_fields_error_at_second_occurrence() {
        let text = "map a\nmap b\n";
        let err = PoseFile::parse(text).expect_err("duplicate map");
        assert_eq!(err.line, 2);
        assert!(err.message.contains("duplicate `map`"), "{err}");

        let text = "mode walk\nmode fly\n";
        let err = PoseFile::parse(text).expect_err("duplicate mode");
        assert_eq!(err.line, 2);
        assert!(err.message.contains("duplicate `mode`"), "{err}");
    }

    #[test]
    fn missing_fields_are_named() {
        let err = PoseFile::parse("# only a comment\n\n").expect_err("empty pose");
        assert_eq!(err.line, 0);
        assert!(
            err.message.contains("map, pos, angles, fov, size, mode"),
            "{err}"
        );

        let err = PoseFile::parse("map m\npos 1 2 3\nangles 0 0\nfov 90\nsize 1 1\n")
            .expect_err("mode missing");
        assert!(err.message.contains("mode"), "{err}");
        assert!(
            !PoseFile::parse("map")
                .expect_err("map arity")
                .message
                .is_empty()
        );
        let err = PoseFile::parse("map\n").expect_err("map arity");
        assert_eq!(err.line, 1);
    }

    #[test]
    fn mode_token_parsing() {
        assert_eq!("walk".parse::<PoseMode>().expect("walk"), PoseMode::Walk);
        assert_eq!("fly".parse::<PoseMode>().expect("fly"), PoseMode::Fly);
        assert_eq!(
            "FLY".parse::<PoseMode>().expect("case-insensitive"),
            PoseMode::Fly
        );
        assert!("swim".parse::<PoseMode>().is_err());
        assert_eq!(PoseMode::Walk.to_string(), "walk");
        assert_eq!(PoseMode::Fly.as_str(), "fly");
    }

    #[test]
    fn field_order_in_file_does_not_matter() {
        let shuffled = "mode walk\nsize 800 600\nfov 74\nangles 1 2\npos 3 4 5\nmap m\n";
        let pose = PoseFile::parse(shuffled).expect("shuffled parses");
        assert_eq!(
            pose.to_string(),
            "map m\npos 3 4 5\nangles 1 2\nfov 74\nsize 800 600\nmode walk\n"
        );
    }
}
