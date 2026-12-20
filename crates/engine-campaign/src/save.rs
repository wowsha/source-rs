//! Tiny campaign-progress persistence format (hand-written JSON; no serde
//! dependency in the workspace). The file records the chapter id/index, the
//! current map, visited maps in order and whether the campaign completed.

use std::path::Path;

use crate::chapter::Campaign;

/// Serializable campaign progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignProgress {
    pub chapter_id: String,
    pub chapter_index: usize,
    pub map: String,
    pub completed: bool,
    pub visited: Vec<String>,
}

impl Default for CampaignProgress {
    fn default() -> Self {
        Self {
            chapter_id: "1".to_string(),
            chapter_index: 0,
            map: "d1_trainstation_01".to_string(),
            completed: false,
            visited: Vec::new(),
        }
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn unescape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('/') => out.push('/'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('u') => {
                let hex: String = chars.by_ref().take(4).collect();
                if let Ok(code) = u32::from_str_radix(&hex, 16)
                    && let Some(ch) = char::from_u32(code)
                {
                    out.push(ch);
                }
            }
            Some(other) => out.push(other),
            None => break,
        }
    }
    out
}

impl CampaignProgress {
    /// Compact JSON representation.
    pub fn to_json(&self) -> String {
        let visited: Vec<String> = self
            .visited
            .iter()
            .map(|v| format!("\"{}\"", escape_json(v)))
            .collect();
        format!(
            "{{\"version\":1,\"chapter_id\":\"{}\",\"chapter_index\":{},\"map\":\"{}\",\"completed\":{},\"visited\":[{}]}}\n",
            escape_json(&self.chapter_id),
            self.chapter_index,
            escape_json(&self.map),
            self.completed,
            visited.join(","),
        )
    }

    /// Parse the JSON emitted by [`Self::to_json`]. Tolerant of whitespace
    /// and unknown keys; requires `map`.
    pub fn from_json(text: &str) -> Result<Self, String> {
        let value = parse_flat_object(text)?;
        let map = value
            .get("map")
            .and_then(|v| v.as_str())
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "campaign save missing `map`".to_string())?
            .to_string();
        let chapter_id = value
            .get("chapter_id")
            .and_then(|v| v.as_str())
            .unwrap_or("1")
            .to_string();
        let chapter_index = value
            .get("chapter_index")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let completed = value
            .get("completed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let visited = value
            .get("visited")
            .and_then(|v| v.as_string_array())
            .unwrap_or_default();
        Ok(Self {
            chapter_id,
            chapter_index,
            map,
            completed,
            visited,
        })
    }

    pub fn save_to_path(&self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_json())
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read campaign save {}: {e}", path.display()))?;
        Self::from_json(&text)
    }

    /// Reconcile a loaded save with `campaign`'s canonical table: normalize
    /// the map name (case / `.bsp`), derive chapter id/index from the map,
    /// drop non-campaign entries from `visited`, ensure the current map is
    /// the last visited entry, and mark the credits map complete.
    ///
    /// Returns `None` when `self.map` is not part of `campaign`.
    pub fn normalized(&self, campaign: &Campaign) -> Option<Self> {
        let map = campaign.canonical_map_name(&self.map)?.to_string();
        let chapter = campaign.chapter_for_map(&map)?;
        let chapter_index = campaign.chapter_index_for_map(&map).unwrap_or(0);
        let mut visited = Vec::with_capacity(self.visited.len() + 1);
        for entry in &self.visited {
            if let Some(canonical) = campaign.canonical_map_name(entry) {
                visited.push(canonical.to_string());
            }
        }
        if visited
            .last()
            .is_none_or(|last| !last.eq_ignore_ascii_case(&map))
        {
            visited.push(map.clone());
        }
        Some(Self {
            chapter_id: chapter.id.clone(),
            chapter_index,
            map: map.clone(),
            completed: self.completed || campaign.is_credits(&map),
            visited,
        })
    }

    /// Normalize in place; returns false when the save map is not in the
    /// campaign (leave the original value untouched in that case).
    pub fn normalize(&mut self, campaign: &Campaign) -> bool {
        let Some(normalized) = self.normalized(campaign) else {
            return false;
        };
        *self = normalized;
        true
    }
}

#[derive(Debug, Clone, PartialEq)]
enum JsonScalar {
    Str(String),
    Num(i64),
    Bool(bool),
    Arr(Vec<String>),
    Null,
}

impl JsonScalar {
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonScalar::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_usize(&self) -> Option<usize> {
        match self {
            JsonScalar::Num(n) if *n >= 0 => usize::try_from(*n).ok(),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonScalar::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn as_string_array(&self) -> Option<Vec<String>> {
        match self {
            JsonScalar::Arr(v) => Some(v.clone()),
            _ => None,
        }
    }
}

fn parse_flat_object(text: &str) -> Result<std::collections::BTreeMap<String, JsonScalar>, String> {
    let mut chars = text.chars().peekable();
    let skip_ws = |chars: &mut std::iter::Peekable<std::str::Chars<'_>>| {
        while chars.peek().is_some_and(|c| c.is_whitespace()) {
            chars.next();
        }
    };
    skip_ws(&mut chars);
    if chars.next() != Some('{') {
        return Err("campaign save must be a JSON object".to_string());
    }
    let mut out = std::collections::BTreeMap::new();
    loop {
        skip_ws(&mut chars);
        match chars.peek() {
            Some('}') => {
                chars.next();
                break;
            }
            Some(',') => {
                chars.next();
                continue;
            }
            Some('"') => {}
            _ => return Err("expected string key in campaign save".to_string()),
        }
        chars.next(); // opening quote
        let mut key = String::new();
        loop {
            match chars.next() {
                Some('"') => break,
                Some('\\') => {
                    let rest: String = chars.clone().take(6).collect();
                    // Reuse unescape on the escaped sequence.
                    let mut seq = String::from("\\");
                    if let Some(next) = chars.next() {
                        seq.push(next);
                        if next == 'u' {
                            for _ in 0..4 {
                                if let Some(h) = chars.next() {
                                    seq.push(h);
                                }
                            }
                        }
                    }
                    let _ = rest;
                    key.push_str(&unescape_json(&seq));
                }
                Some(c) => key.push(c),
                None => return Err("unterminated key in campaign save".to_string()),
            }
        }
        skip_ws(&mut chars);
        if chars.next() != Some(':') {
            return Err(format!("expected ':' after key `{key}`"));
        }
        skip_ws(&mut chars);
        let value = match chars.peek() {
            Some('"') => {
                chars.next();
                let mut raw = String::new();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => {
                            let mut seq = String::from("\\");
                            if let Some(next) = chars.next() {
                                seq.push(next);
                                if next == 'u' {
                                    for _ in 0..4 {
                                        if let Some(h) = chars.next() {
                                            seq.push(h);
                                        }
                                    }
                                }
                            }
                            raw.push_str(&unescape_json(&seq));
                        }
                        Some(c) => raw.push(c),
                        None => return Err("unterminated string in campaign save".to_string()),
                    }
                }
                JsonScalar::Str(raw)
            }
            Some('[') => {
                chars.next();
                let mut items = Vec::new();
                loop {
                    skip_ws(&mut chars);
                    match chars.peek() {
                        Some(']') => {
                            chars.next();
                            break;
                        }
                        Some(',') => {
                            chars.next();
                            continue;
                        }
                        Some('"') => {
                            chars.next();
                            let mut raw = String::new();
                            loop {
                                match chars.next() {
                                    Some('"') => break,
                                    Some('\\') => {
                                        let mut seq = String::from("\\");
                                        if let Some(next) = chars.next() {
                                            seq.push(next);
                                            if next == 'u' {
                                                for _ in 0..4 {
                                                    if let Some(h) = chars.next() {
                                                        seq.push(h);
                                                    }
                                                }
                                            }
                                        }
                                        raw.push_str(&unescape_json(&seq));
                                    }
                                    Some(c) => raw.push(c),
                                    None => return Err("unterminated array string".to_string()),
                                }
                            }
                            items.push(raw);
                        }
                        Some(_) => {
                            // Skip unsupported array element until , or ].
                            while let Some(&c) = chars.peek() {
                                if c == ',' || c == ']' {
                                    break;
                                }
                                chars.next();
                            }
                        }
                        None => return Err("unterminated array in campaign save".to_string()),
                    }
                }
                JsonScalar::Arr(items)
            }
            Some('t') | Some('f') => {
                let mut word = String::new();
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    word.push(chars.next().unwrap());
                }
                JsonScalar::Bool(word == "true")
            }
            Some('n') => {
                let mut word = String::new();
                while chars.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
                    word.push(chars.next().unwrap());
                }
                JsonScalar::Null
            }
            Some(_) => {
                let mut num = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_digit() || c == '-' || c == '+' {
                        num.push(chars.next().unwrap());
                    } else {
                        break;
                    }
                }
                // Fractional numbers are not used in this format; keep
                // their integer part and skip any fraction/exponent.
                while chars.peek().is_some_and(|&c| {
                    c.is_ascii_digit() || c == '.' || c == 'e' || c == 'E' || c == '-' || c == '+'
                }) {
                    chars.next();
                }
                JsonScalar::Num(num.parse::<i64>().unwrap_or(0))
            }
            None => return Err("unexpected end of campaign save".to_string()),
        };
        out.insert(key, value);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_json_roundtrip_and_tolerance() {
        let progress = CampaignProgress {
            chapter_id: "9a".into(),
            chapter_index: 9,
            map: "d2_prison_07".into(),
            completed: false,
            visited: vec![
                "d1_trainstation_01".into(),
                "d2_prison_06".into(),
                "d2_prison_07".into(),
            ],
        };
        let json = progress.to_json();
        assert_eq!(CampaignProgress::from_json(&json).unwrap(), progress);
        let padded = format!("  \n{json}\n");
        assert_eq!(CampaignProgress::from_json(&padded).unwrap(), progress);
        let with_unknown = r#"{"version":1,"map":"credits","completed":true,"visited":["credits"],"extra":{"x":1}}"#;
        // Nested object is not supported by the tiny parser; reject clearly.
        assert!(CampaignProgress::from_json(with_unknown).is_err());
        let minimal = r#"{"map":"d1_trainstation_02"}"#;
        let parsed = CampaignProgress::from_json(minimal).unwrap();
        assert_eq!(parsed.map, "d1_trainstation_02");
        assert_eq!(parsed.chapter_id, "1");
        assert!(!parsed.completed);
        assert!(CampaignProgress::from_json("[]").is_err());
        assert!(CampaignProgress::from_json("{}").is_err());
        // Escaped strings round-trip.
        let odd = CampaignProgress {
            map: "weird\"map\\name".into(),
            visited: vec!["a\"b".into()],
            ..Default::default()
        };
        assert_eq!(CampaignProgress::from_json(&odd.to_json()).unwrap(), odd);
    }

    #[test]
    fn progress_normalizes_against_campaign_table() {
        let campaign = crate::chapter::fallback_campaign();
        let stale = CampaignProgress {
            chapter_id: "1".into(),
            chapter_index: 0,
            map: "D1_TRAINSTATION_05.BSP".into(),
            completed: false,
            visited: vec![
                "d1_trainstation_01".into(),
                "not_a_map".into(),
                "D1_TRAINSTATION_05.bsp".into(),
            ],
        };
        let normalized = stale.normalized(&campaign).expect("normalized save");
        assert_eq!(normalized.map, "d1_trainstation_05");
        assert_eq!(normalized.chapter_id, "2");
        assert_eq!(normalized.chapter_index, 1);
        assert_eq!(
            normalized.visited,
            vec!["d1_trainstation_01", "d1_trainstation_05"]
        );
        assert!(!normalized.completed);

        // Missing current map in visited is appended as the latest map.
        let mut missing_visited = CampaignProgress {
            map: "d1_town_02".into(),
            visited: vec!["d1_trainstation_01".into()],
            ..Default::default()
        };
        assert!(missing_visited.normalize(&campaign));
        assert_eq!(
            missing_visited.visited,
            vec!["d1_trainstation_01", "d1_town_02"]
        );
        assert_eq!(missing_visited.chapter_id, "6");

        // Credits saves are always complete.
        let credits = CampaignProgress {
            map: "CREDITS.bsp".into(),
            completed: false,
            ..Default::default()
        };
        let credits = credits.normalized(&campaign).expect("credits");
        assert!(credits.completed);
        assert_eq!(credits.chapter_id, "14");

        // Off-campaign maps reject normalization and leave the value alone.
        let mut off = CampaignProgress {
            map: "background01".into(),
            chapter_id: "4".into(),
            ..Default::default()
        };
        let before = off.clone();
        assert!(!off.normalize(&campaign));
        assert_eq!(off, before);
    }

    #[test]
    fn save_and_load_file() {
        let dir = std::env::temp_dir().join(format!(
            "engine-campaign-save-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let path = dir.join("nested").join("campaign.json");
        let progress = CampaignProgress {
            chapter_id: "6".into(),
            chapter_index: 5,
            map: "d1_town_02".into(),
            completed: false,
            visited: vec!["d1_town_01".into(), "d1_town_02".into()],
        };
        progress.save_to_path(&path).expect("save");
        let loaded = CampaignProgress::load_from_path(&path).expect("load");
        assert_eq!(loaded, progress);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
