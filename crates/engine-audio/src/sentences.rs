//! Parser for HL2's `scripts/sentences.txt` speech-sentence table.
//!
//! Each non-comment line has the form:
//! `NAME word1 word2 ... {Len 0.30 closecaption Caption.Name}`.
//! HL2 uses two kinds of entries:
//!
//! * simple voice entries whose body is a single sound path such as
//!   `COMBINE_PAIN0 npc/combine_soldier/pain1 {Len 0.30 ...}`; these resolve
//!   directly to the shipped `sound/npc/combine_soldier/pain1.wav` wave;
//! * synthesized multi-word entries (tokens like `(v100)`, `V_MYNAMES`,
//!   `on1`, `off1`) whose audio is concatenated from word fragments by the
//!   Source sentence synthesizer. Those entries are parsed and kept for
//!   diagnostics/selection metadata, but not rendered as one wave here.

use std::collections::HashMap;

use engine_assets::AssetDb;

use crate::soundscript::normalize_wave_path;

pub const SENTENCES_PATH: &str = "scripts/sentences.txt";

/// One parsed sentence entry.
#[derive(Debug, Clone, PartialEq)]
pub struct Sentence {
    pub name: String,
    /// Tokens after the sentence name, before the `{...}` metadata block.
    pub tokens: Vec<String>,
    /// Authored `Len` duration in seconds when present.
    pub length_secs: Option<f32>,
    /// Authored `closecaption` token when present.
    pub caption: Option<String>,
}

impl Sentence {
    /// True when this entry references virtual word variables (`V_*`) or
    /// voice/tone modifiers (`(v100)`, `(p...)`) and therefore needs the
    /// Source sentence synthesizer rather than a single wave.
    pub fn is_synthesized(&self) -> bool {
        self.tokens.len() != 1
            || self
                .tokens
                .iter()
                .any(|token| token.starts_with("V_") || token.contains('(') || token.contains(')'))
    }

    /// Resolve a simple single-path sentence to a normalised `sound/...` wave
    /// (`COMBINE_PAIN0` -> `sound/npc/combine_soldier/pain1.wav`). Returns
    /// `None` for synthesized variable entries.
    pub fn direct_wave(&self) -> Option<String> {
        if self.tokens.len() != 1 {
            return None;
        }
        let token = self.tokens[0].trim();
        if token.is_empty()
            || token.starts_with("V_")
            || token.contains('(')
            || token.contains(')')
            || token.contains(',')
            || token.contains('$')
            || token.contains('{')
            || token.contains('}')
        {
            return None;
        }
        let lower = token.replace('\\', "/").to_ascii_lowercase();
        let has_ext = lower.ends_with(".wav") || lower.ends_with(".mp3") || lower.ends_with(".ogg");
        // Word fragments without a directory separator (e.g. `on1`) are
        // synthesized sentence pieces, not standalone wave paths.
        if !lower.contains('/') {
            return None;
        }
        let with_ext = if has_ext {
            lower
        } else {
            format!("{lower}.wav")
        };
        normalize_wave_path(&with_ext)
    }
}

/// Parsed `sentences.txt` table keyed by lowercase sentence name.
#[derive(Debug, Clone, Default)]
pub struct Sentences {
    entries: HashMap<String, Sentence>,
    pub file_loaded: bool,
    pub parse_error: Option<String>,
}

impl Sentences {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&Sentence> {
        self.entries.get(&name.trim().to_ascii_lowercase())
    }

    pub fn iter(&self) -> impl Iterator<Item = &Sentence> {
        self.entries.values()
    }

    /// Parse sentences text into this table, returning entries added.
    pub fn parse_into(&mut self, text: &str) -> Result<usize, String> {
        let mut added = 0usize;
        for raw_line in text.lines() {
            let line = strip_line_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            let (head, meta) = match line.split_once('{') {
                Some((head, rest)) => (head.trim(), Some(rest.trim_end_matches('}').trim())),
                None => (line, None),
            };
            let mut words = head.split_whitespace();
            let Some(name) = words.next() else {
                continue;
            };
            let tokens: Vec<String> = words.map(str::to_string).collect();
            if tokens.is_empty() {
                continue;
            }
            let mut length_secs = None;
            let mut caption = None;
            if let Some(meta) = meta {
                let meta_tokens: Vec<&str> = meta.split_whitespace().collect();
                let mut i = 0;
                while i < meta_tokens.len() {
                    match meta_tokens[i].to_ascii_lowercase().as_str() {
                        "len" if i + 1 < meta_tokens.len() => {
                            length_secs = meta_tokens[i + 1]
                                .parse::<f32>()
                                .ok()
                                .filter(|v| v.is_finite());
                            i += 2;
                        }
                        "closecaption" if i + 1 < meta_tokens.len() => {
                            caption = Some(meta_tokens[i + 1].to_string());
                            i += 2;
                        }
                        _ => i += 1,
                    }
                }
            }
            self.entries.insert(
                name.to_ascii_lowercase(),
                Sentence {
                    name: name.to_string(),
                    tokens,
                    length_secs,
                    caption,
                },
            );
            added += 1;
        }
        Ok(added)
    }

    pub fn load_from_db(db: &AssetDb) -> Self {
        let mut out = Self::new();
        match db.read(SENTENCES_PATH) {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes);
                match out.parse_into(&text) {
                    Ok(_) => out.file_loaded = true,
                    Err(err) => out.parse_error = Some(err),
                }
            }
            Err(err) => out.parse_error = Some(format!("read: {err}")),
        }
        out
    }

    /// Resolve a sentence name to direct wave path(s). Only simple
    /// single-path entries are currently resolved (see [`Sentence::is_synthesized`]).
    pub fn resolve(&self, name: &str) -> Option<Vec<String>> {
        self.get(name)
            .and_then(Sentence::direct_wave)
            .map(|wave| vec![wave])
    }
}

fn strip_line_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'/' if !in_quotes && i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                return &line[..i];
            }
            _ => {}
        }
        i += 1;
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
// comment
COMBINE_PAIN0 npc/combine_soldier/pain1 {Len 0.30 closecaption NPC_Combine.Pain}
COMBINE_ANNOUNCE0 npc/combine_soldier/vo/(v100) on1 V_MYNAMES V_MYNUMS suppressing off1 {Len 0.96 closecaption NPC_Combine.Alert}
V_MYNAMES0 leader {Len 0.4}
HEV_AAx hl1/fvox/bell {Len 0.5}
"#;

    #[test]
    fn parses_direct_synthesized_and_metadata_entries() {
        let mut sentences = Sentences::new();
        assert_eq!(sentences.parse_into(SAMPLE).unwrap(), 4);
        let pain = sentences.get("combine_pain0").expect("case-insensitive");
        assert_eq!(pain.name, "COMBINE_PAIN0");
        assert_eq!(pain.tokens, vec!["npc/combine_soldier/pain1"]);
        assert_eq!(pain.length_secs, Some(0.30));
        assert_eq!(pain.caption.as_deref(), Some("NPC_Combine.Pain"));
        assert!(!pain.is_synthesized());
        assert_eq!(
            pain.direct_wave().as_deref(),
            Some("sound/npc/combine_soldier/pain1.wav")
        );
        assert_eq!(
            sentences.resolve("COMBINE_PAIN0"),
            Some(vec!["sound/npc/combine_soldier/pain1.wav".to_string()])
        );
        assert_eq!(
            sentences.resolve("HEV_AAx"),
            Some(vec!["sound/hl1/fvox/bell.wav".to_string()])
        );

        let synth = sentences.get("COMBINE_ANNOUNCE0").unwrap();
        assert!(synth.is_synthesized());
        assert_eq!(synth.direct_wave(), None);
        assert_eq!(sentences.resolve("combine_announce0"), None);
        assert_eq!(synth.caption.as_deref(), Some("NPC_Combine.Alert"));

        let virt = sentences.get("V_MYNAMES0").unwrap();
        assert_eq!(virt.direct_wave(), None);
        assert_eq!(virt.length_secs, Some(0.4));
        assert!(sentences.resolve("missing").is_none());
    }
}
