//! Chapter titles, chapter start maps, background map pairing and the
//! canonical linear campaign map order.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Strip surrounding whitespace and a trailing `.bsp` suffix
/// (case-insensitive) from a map name.
pub fn strip_bsp_suffix(name: &str) -> &str {
    let trimmed = name.trim();
    if trimmed.len() >= 4 && trimmed.as_bytes()[trimmed.len() - 4..].eq_ignore_ascii_case(b".bsp") {
        &trimmed[..trimmed.len() - 4]
    } else {
        trimmed
    }
}

/// Chapter ids in story order (HL2's `chapter9a` sits between 9 and 10).
pub const CHAPTER_IDS: [&str; 15] = [
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "9a", "10", "11", "12", "13", "14",
];

/// Fallback chapter titles matching the shipped `hl2_english.txt` table.
pub const FALLBACK_TITLES: [(&str, &str); 15] = [
    ("1", "POINT INSERTION"),
    ("2", "\"A RED LETTER DAY\""),
    ("3", "ROUTE KANAL"),
    ("4", "WATER HAZARD"),
    ("5", "BLACK MESA EAST"),
    ("6", "\"WE DON'T GO TO RAVENHOLM...\""),
    ("7", "HIGHWAY 17"),
    ("8", "SANDTRAPS"),
    ("9", "NOVA PROSPEKT"),
    ("9a", "ENTANGLEMENT"),
    ("10", "ANTICITIZEN ONE"),
    ("11", "\"FOLLOW FREEMAN!\""),
    ("12", "OUR BENEFACTORS"),
    ("13", "DARK ENERGY"),
    ("14", "CREDITS"),
];

/// Fallback chapter start maps matching the shipped `cfg/chapter*.cfg`
/// files.
pub const FALLBACK_START_MAPS: [(&str, &str); 15] = [
    ("1", "d1_trainstation_01"),
    ("2", "d1_trainstation_05"),
    ("3", "d1_canals_01"),
    ("4", "d1_canals_06"),
    ("5", "d1_eli_01"),
    ("6", "d1_town_01"),
    ("7", "d2_coast_01"),
    ("8", "d2_coast_09"),
    ("9", "d2_prison_02"),
    ("9a", "d2_prison_06"),
    ("10", "d3_c17_02"),
    ("11", "d3_c17_09"),
    ("12", "d3_citadel_01"),
    ("13", "d3_breen_01"),
    ("14", "credits"),
];

/// Canonical linear order of the shipped HL2 campaign maps.
///
/// This is the order used for chapter boundary slicing and for choosing a
/// forward destination when resolving `trigger_changelevel` graphs. It
/// includes the optional/branch maps (`d1_town_03`, `d2_coast_08`,
/// `d3_c17_02_camera` is excluded as a camera-only variant) and ends with
/// the `credits` map. 69 maps total (chapter 14 is `credits`).
pub const CANONICAL_MAPS: [&str; 69] = [
    // Chapter 1-2: Point Insertion / A Red Letter Day
    "d1_trainstation_01",
    "d1_trainstation_02",
    "d1_trainstation_03",
    "d1_trainstation_04",
    "d1_trainstation_05",
    "d1_trainstation_06",
    // Chapter 3-4: Route Kanal / Water Hazard
    "d1_canals_01",
    "d1_canals_01a",
    "d1_canals_02",
    "d1_canals_03",
    "d1_canals_05",
    "d1_canals_06",
    "d1_canals_07",
    "d1_canals_08",
    "d1_canals_09",
    "d1_canals_10",
    "d1_canals_11",
    "d1_canals_12",
    "d1_canals_13",
    // Chapter 5: Black Mesa East
    "d1_eli_01",
    "d1_eli_02",
    // Chapter 6: Ravenholm
    "d1_town_01",
    "d1_town_01a",
    "d1_town_02",
    "d1_town_02a",
    "d1_town_03",
    "d1_town_04",
    "d1_town_05",
    // Chapter 7-8: Highway 17 / Sandtraps
    "d2_coast_01",
    "d2_coast_03",
    "d2_coast_04",
    "d2_coast_05",
    "d2_coast_07",
    "d2_coast_08",
    "d2_coast_09",
    "d2_coast_10",
    "d2_coast_11",
    "d2_coast_12",
    "d2_prison_01",
    // Chapter 9: Nova Prospekt
    "d2_prison_02",
    "d2_prison_03",
    "d2_prison_04",
    "d2_prison_05",
    // Chapter 9a: Entanglement
    "d2_prison_06",
    "d2_prison_07",
    "d2_prison_08",
    "d3_c17_01",
    // Chapter 10-11: Anticitizen One / Follow Freeman!
    "d3_c17_02",
    "d3_c17_03",
    "d3_c17_04",
    "d3_c17_05",
    "d3_c17_06a",
    "d3_c17_06b",
    "d3_c17_07",
    "d3_c17_08",
    "d3_c17_09",
    "d3_c17_10a",
    "d3_c17_10b",
    "d3_c17_11",
    "d3_c17_12",
    "d3_c17_12b",
    "d3_c17_13",
    // Chapter 12: Our Benefactors
    "d3_citadel_01",
    "d3_citadel_02",
    "d3_citadel_03",
    "d3_citadel_04",
    "d3_citadel_05",
    // Chapter 13-14: Dark Energy / Credits
    "d3_breen_01",
    "credits",
];

/// Chapter ids in story order.
pub fn chapter_ids() -> &'static [&'static str; 15] {
    &CHAPTER_IDS
}

/// Canonical linear campaign map order.
pub fn canonical_map_order() -> &'static [&'static str; 69] {
    &CANONICAL_MAPS
}

/// Fallback chapter titles.
pub fn fallback_titles() -> BTreeMap<String, String> {
    FALLBACK_TITLES
        .iter()
        .map(|(id, title)| ((*id).to_string(), (*title).to_string()))
        .collect()
}

/// Fallback chapter start maps.
pub fn fallback_start_maps() -> BTreeMap<String, String> {
    FALLBACK_START_MAPS
        .iter()
        .map(|(id, map)| ((*id).to_string(), (*map).to_string()))
        .collect()
}

/// One chapter of the campaign.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chapter {
    /// Chapter id as stored in content (`1`..`14`, `9a`).
    pub id: String,
    /// 1-based ordinal in chapter order (1..=15).
    pub ordinal: usize,
    /// Display title (`POINT INSERTION`, `"A RED LETTER DAY"`, ...).
    pub title: String,
    /// Chapter-select start map from `cfg/chapter<id>.cfg`.
    pub start_map: String,
    /// Campaign maps in this chapter (canonical order slice).
    pub maps: Vec<String>,
    /// Menu background map from `scripts/chapterbackgrounds.txt`.
    pub background: Option<String>,
}

impl Chapter {
    /// `"CHAPTER 1"` / `"CHAPTER 9A"` style label.
    pub fn label(&self) -> String {
        format!("CHAPTER {}", self.id.to_ascii_uppercase())
    }
}

/// The campaign chapter/map structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Campaign {
    pub chapters: Vec<Chapter>,
    /// Linear campaign map order (canonical list, possibly filtered).
    pub map_order: Vec<String>,
}

impl Campaign {
    /// Start map of the full campaign (`d1_trainstation_01`).
    pub fn start_map(&self) -> Option<&str> {
        self.map_order.first().map(String::as_str)
    }

    /// Credits map name (`credits`).
    pub fn credits_map(&self) -> Option<&str> {
        self.map_order
            .iter()
            .find(|m| m.eq_ignore_ascii_case("credits"))
            .map(String::as_str)
    }

    /// Resolve `map` (case-insensitive, optional `.bsp`) to the canonical
    /// campaign map name stored in [`Self::map_order`].
    pub fn canonical_map_name(&self, map: &str) -> Option<&str> {
        let want = strip_bsp_suffix(map);
        if want.is_empty() {
            return None;
        }
        self.map_order
            .iter()
            .find(|m| m.eq_ignore_ascii_case(want))
            .map(String::as_str)
    }

    pub fn map_index(&self, map: &str) -> Option<usize> {
        let canonical = self.canonical_map_name(map)?;
        self.map_order
            .iter()
            .position(|m| m.eq_ignore_ascii_case(canonical))
    }

    /// The chapter containing `map`, if any.
    pub fn chapter_index_for_map(&self, map: &str) -> Option<usize> {
        let want = self.canonical_map_name(map)?;
        self.chapters
            .iter()
            .position(|c| c.maps.iter().any(|m| m.eq_ignore_ascii_case(want)))
    }

    pub fn chapter_for_map(&self, map: &str) -> Option<&Chapter> {
        self.chapter_index_for_map(map)
            .and_then(|i| self.chapters.get(i))
    }

    pub fn chapter_by_id(&self, id: &str) -> Option<&Chapter> {
        let want = id.trim();
        self.chapters
            .iter()
            .find(|c| c.id.eq_ignore_ascii_case(want))
    }

    pub fn chapter_by_ordinal(&self, ordinal: usize) -> Option<&Chapter> {
        self.chapters.get(ordinal.checked_sub(1)?)
    }

    /// Next map in the canonical linear order.
    pub fn next_map(&self, map: &str) -> Option<&str> {
        let index = self.map_index(map)?;
        self.map_order.get(index + 1).map(String::as_str)
    }

    /// Previous map in the canonical linear order.
    pub fn previous_map(&self, map: &str) -> Option<&str> {
        let index = self.map_index(map)?;
        index
            .checked_sub(1)
            .and_then(|i| self.map_order.get(i))
            .map(String::as_str)
    }

    /// Whether `map` is the campaign's final story map before credits.
    /// (`d3_breen_01`, the entry before `credits`.)
    pub fn is_final_story_map(&self, map: &str) -> bool {
        match (self.map_index(map), self.credits_map()) {
            (Some(i), Some(credits)) => {
                let credits_index = self
                    .map_order
                    .iter()
                    .position(|m| m.eq_ignore_ascii_case(credits));
                credits_index == Some(i + 1)
            }
            _ => false,
        }
    }

    pub fn is_credits(&self, map: &str) -> bool {
        self.credits_map()
            .is_some_and(|c| c.eq_ignore_ascii_case(strip_bsp_suffix(map)))
    }

    pub fn is_campaign_map(&self, map: &str) -> bool {
        self.map_index(map).is_some()
    }
}

/// Tokenize one text line into quoted/unquoted tokens (handles `\"`, `\\`).
pub fn line_tokens(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut chars = line.chars().peekable();
    while let Some(&ch) = chars.peek() {
        if ch.is_whitespace() {
            chars.next();
            continue;
        }
        if ch == '/' && chars.clone().nth(1) == Some('/') {
            break;
        }
        if ch == '"' {
            chars.next();
            let mut out = String::new();
            while let Some(c) = chars.next() {
                match c {
                    '"' => break,
                    '\\' => match chars.next() {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('"') => out.push('"'),
                        Some('\\') => out.push('\\'),
                        Some(other) => {
                            out.push('\\');
                            out.push(other);
                        }
                        None => break,
                    },
                    other => out.push(other),
                }
            }
            tokens.push(out);
        } else {
            let mut out = String::new();
            while let Some(&c) = chars.peek() {
                if c.is_whitespace() {
                    break;
                }
                out.push(c);
                chars.next();
            }
            tokens.push(out);
        }
    }
    tokens
}

/// Parse `HL2_Chapter<id>_Title` entries from an HL2 localization text file
/// (`hl2_english.txt` / `gameui_english.txt`). Returns the ids present.
pub fn parse_chapter_titles(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("//") || trimmed.is_empty() {
            continue;
        }
        let tokens = line_tokens(line);
        if tokens.len() < 2 {
            continue;
        }
        let key = tokens[0].trim();
        if !key.to_ascii_lowercase().starts_with("hl2_chapter") {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        let Some(rest) = lower.strip_prefix("hl2_chapter") else {
            continue;
        };
        let Some(id) = rest.strip_suffix("_title") else {
            continue;
        };
        if CHAPTER_IDS.contains(&id) {
            out.insert(id.to_string(), tokens[1].clone());
        }
    }
    out
}

/// Parse a `cfg/chapter<id>.cfg` file: the first `map <name>` line.
pub fn parse_chapter_cfg(text: &str) -> Option<String> {
    for line in text.lines() {
        let tokens = line_tokens(line);
        let Some(cmd) = tokens.first() else {
            continue;
        };
        if cmd.eq_ignore_ascii_case("map") {
            let map = tokens.get(1).map(|m| strip_bsp_suffix(m)).unwrap_or("");
            if !map.is_empty() {
                return Some(map.to_string());
            }
        }
    }
    None
}

/// Parse `scripts/chapterbackgrounds.txt`: maps chapter ids to background
/// map names (`1 "background01"` ... `9a "background05"`).
pub fn parse_chapter_backgrounds(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("//")
            || trimmed.starts_with('{')
            || trimmed.starts_with('}')
        {
            continue;
        }
        let tokens = line_tokens(line);
        if tokens.len() < 2 {
            continue;
        }
        let id = tokens[0].to_ascii_lowercase();
        let background = tokens[1].trim();
        if CHAPTER_IDS.contains(&id.as_str()) && !background.is_empty() {
            out.insert(id, background.to_string());
        }
    }
    out
}

/// Menu row labels for the campaign chapter-select list:
/// `"CHAPTER 1  POINT INSERTION"`, `"CHAPTER 9A  ENTANGLEMENT"`, ...
pub fn menu_chapter_labels(campaign: &Campaign) -> Vec<String> {
    campaign
        .chapters
        .iter()
        .map(|c| format!("CHAPTER {}  {}", c.id.to_ascii_uppercase(), c.title))
        .collect()
}

/// Build the fallback campaign (no content needed): canonical map list,
/// fallback titles and fallback chapter starts.
pub fn fallback_campaign() -> Campaign {
    build_campaign(
        fallback_titles(),
        fallback_start_maps(),
        BTreeMap::new(),
        chapter_ids().iter().map(|id| (*id).to_string()).collect(),
    )
}

fn build_campaign(
    titles: BTreeMap<String, String>,
    starts: BTreeMap<String, String>,
    backgrounds: BTreeMap<String, String>,
    ids: Vec<String>,
) -> Campaign {
    let map_order: Vec<String> = canonical_map_order()
        .iter()
        .map(|m| (*m).to_string())
        .collect();
    let fallback_titles = fallback_titles();
    let fallback_starts = fallback_start_maps();

    // Resolve a valid start map per chapter (unknown/missing starts fall
    // back to the shipped default).
    let mut resolved_starts: Vec<(String, String)> = Vec::new();
    for id in &ids {
        let start = starts
            .get(id)
            .map(|m| strip_bsp_suffix(m))
            .and_then(|m| {
                map_order
                    .iter()
                    .find(|c| c.eq_ignore_ascii_case(m))
                    .cloned()
            })
            .or_else(|| {
                fallback_starts.get(id).and_then(|m| {
                    map_order
                        .iter()
                        .find(|c| c.eq_ignore_ascii_case(m))
                        .cloned()
                })
            })
            .unwrap_or_default();
        if !start.is_empty() {
            resolved_starts.push((id.clone(), start));
        }
    }

    let mut chapters = Vec::new();
    for (ordinal, (id, start_map)) in resolved_starts.iter().enumerate() {
        let start_index = map_order
            .iter()
            .position(|m| m.eq_ignore_ascii_case(start_map))
            .unwrap_or(0);
        let end_index = resolved_starts
            .iter()
            .skip(ordinal + 1)
            .find_map(|(_, next_start)| {
                let i = map_order
                    .iter()
                    .position(|m| m.eq_ignore_ascii_case(next_start))?;
                (i > start_index).then_some(i)
            })
            .unwrap_or(map_order.len());
        let mut maps: Vec<String> = map_order[start_index..end_index].to_vec();
        if maps.is_empty() {
            maps.push(start_map.clone());
        }
        let title = titles
            .get(id)
            .or_else(|| fallback_titles.get(id))
            .cloned()
            .unwrap_or_else(|| id.clone());
        chapters.push(Chapter {
            id: id.clone(),
            ordinal: ordinal + 1,
            title,
            start_map: start_map.clone(),
            maps,
            background: backgrounds.get(id).cloned(),
        });
    }
    Campaign {
        chapters,
        map_order,
    }
}

/// Load the campaign definition from shipped HL2 content under `root`
/// (`<root>/hl2/{cfg,resource,scripts}`). Missing individual files fall back
/// to the shipped defaults; this function never fails.
pub fn load_campaign(root: &Path) -> Campaign {
    let hl2 = root.join("hl2");
    let mut titles = std::fs::read_to_string(hl2.join("resource").join("hl2_english.txt"))
        .ok()
        .map(|t| parse_chapter_titles(&t))
        .unwrap_or_default();
    let ui_titles = std::fs::read_to_string(hl2.join("resource").join("gameui_english.txt"))
        .ok()
        .map(|t| parse_chapter_titles(&t))
        .unwrap_or_default();
    for (id, title) in ui_titles {
        titles.entry(id).or_insert(title);
    }
    let mut starts = BTreeMap::new();
    for id in CHAPTER_IDS {
        let cfg = hl2.join("cfg").join(format!("chapter{id}.cfg"));
        if let Some(map) = std::fs::read_to_string(cfg)
            .ok()
            .and_then(|t| parse_chapter_cfg(&t))
        {
            starts.insert(id.to_string(), map);
        }
    }
    let backgrounds = std::fs::read_to_string(hl2.join("scripts").join("chapterbackgrounds.txt"))
        .ok()
        .map(|t| parse_chapter_backgrounds(&t))
        .unwrap_or_default();
    let ids: Vec<String> = CHAPTER_IDS.iter().map(|id| (*id).to_string()).collect();
    build_campaign(titles, starts, backgrounds, ids)
}

/// Whether a map filename is one of the menu background maps
/// (`background01`..`background07`).
pub fn is_background_map(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("background")
}

/// How a shipped `.bsp` file participates in the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapKind {
    /// A campaign map (chapter maps including credits).
    Campaign,
    /// Menu background map (`background01..07`).
    Background,
    /// `intro` or camera-only variant maps.
    Extra,
    /// A zero-byte placeholder shipped in `hl2/maps` (`d2_coast_02.bsp`).
    EmptyPlaceholder,
}

/// One shipped map file discovered under `hl2/maps`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapEntry {
    pub name: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub bsp_version: Option<i32>,
    pub kind: MapKind,
}

/// Discover all `.bsp` files under `<root>/hl2/maps` (sorted by name).
/// Reads the 8-byte VBSP header for the version and records zero-byte
/// placeholders rather than hiding them.
pub fn discover_shipped_maps(root: &Path) -> Vec<MapEntry> {
    let dir = root.join("hl2").join("maps");
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.len() <= 4
            || !file_name.as_bytes()[file_name.len() - 4..].eq_ignore_ascii_case(b".bsp")
        {
            continue;
        }
        let name = file_name[..file_name.len() - 4].to_string();
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let mut header = [0u8; 8];
        let bsp_version = std::fs::File::open(&path)
            .ok()
            .and_then(|mut f| {
                use std::io::Read;
                f.read_exact(&mut header).ok().map(|_| ())
            })
            .and_then(|_| {
                (header[0..4] == *b"VBSP")
                    .then(|| i32::from_le_bytes([header[4], header[5], header[6], header[7]]))
            });
        let kind = if bytes == 0 {
            MapKind::EmptyPlaceholder
        } else if is_background_map(&name) {
            MapKind::Background
        } else if CANONICAL_MAPS.iter().any(|m| m.eq_ignore_ascii_case(&name)) {
            MapKind::Campaign
        } else {
            MapKind::Extra
        };
        out.push(MapEntry {
            name,
            path,
            bytes,
            bsp_version,
            kind,
        });
    }
    out.sort_by_key(|m| m.name.to_ascii_lowercase());
    out
}

/// Resolve a campaign/game map name to a `.bsp` path, searching the same
/// roots as the app (`hl2/maps`, `episodic/maps`, `ep2/maps`). An existing
/// file path passed in `name` wins.
pub fn resolve_campaign_map(root: &Path, name: &str) -> Result<PathBuf, String> {
    let as_given = Path::new(name);
    if as_given.is_file() {
        return Ok(as_given.to_path_buf());
    }
    let stem = strip_bsp_suffix(name);
    if stem.is_empty() {
        return Err(format!("map `{name}` is empty"));
    }
    let mut tried = vec![name.to_string()];
    for sub in ["hl2/maps", "episodic/maps", "ep2/maps"] {
        let candidate = root.join(sub).join(format!("{stem}.bsp"));
        tried.push(candidate.display().to_string());
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "map `{name}` not found; tried: {}",
        tried.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_titles_handles_escaped_quotes_and_ignores_comments() {
        let text = r#"
"lang"
{
    // comment
    "HL2_Chapter1_Title" "POINT INSERTION"
    "HL2_Chapter2_Title" "\"A RED LETTER DAY\""
    "HL2_Chapter9a_Title" "ENTANGLEMENT"
    "HL2_Chapter14_Title" "CREDITS"
    "HL2_Chapter99_Title" "NOT A CHAPTER"
    "Other_Key" "X"
}
"#;
        let titles = parse_chapter_titles(text);
        assert_eq!(titles.get("1").map(String::as_str), Some("POINT INSERTION"));
        assert_eq!(
            titles.get("2").map(String::as_str),
            Some("\"A RED LETTER DAY\"")
        );
        assert_eq!(titles.get("9a").map(String::as_str), Some("ENTANGLEMENT"));
        assert_eq!(titles.get("14").map(String::as_str), Some("CREDITS"));
        assert!(!titles.contains_key("99"));
        assert_eq!(titles.len(), 4);
    }

    #[test]
    fn parse_cfg_and_backgrounds() {
        assert_eq!(
            parse_chapter_cfg("// comment\nmap d1_trainstation_01\n").as_deref(),
            Some("d1_trainstation_01")
        );
        assert_eq!(parse_chapter_cfg("cl_foo 1\n").as_deref(), None);
        let bg = parse_chapter_backgrounds(
            "\"chapters\"\n{\n\t1\t\"background01\"\n\t9a\t\"background05\"\n\t15 \"background07\"\n}\n",
        );
        assert_eq!(bg.get("1").map(String::as_str), Some("background01"));
        assert_eq!(bg.get("9a").map(String::as_str), Some("background05"));
        assert_eq!(bg.get("15").map(String::as_str), None);
        assert_eq!(bg.len(), 2);
    }

    #[test]
    fn fallback_campaign_covers_canonical_maps_and_chapters() {
        let campaign = fallback_campaign();
        assert_eq!(campaign.chapters.len(), 15);
        assert_eq!(campaign.start_map(), Some("d1_trainstation_01"));
        assert_eq!(campaign.credits_map(), Some("credits"));
        assert_eq!(campaign.map_order.len(), 69);
        assert_eq!(
            campaign.next_map("d1_trainstation_01"),
            Some("d1_trainstation_02")
        );
        assert_eq!(campaign.previous_map("d1_trainstation_01"), None);
        assert_eq!(campaign.next_map("credits"), None);
        assert_eq!(campaign.chapters[0].maps[0], "d1_trainstation_01");
        assert_eq!(
            campaign.chapters[0].maps.last().map(String::as_str),
            Some("d1_trainstation_04")
        );
        assert_eq!(campaign.chapters[1].start_map, "d1_trainstation_05");
        assert_eq!(campaign.chapters[8].id, "9");
        assert_eq!(campaign.chapters[8].start_map, "d2_prison_02");
        assert_eq!(campaign.chapters[9].id, "9a");
        assert_eq!(campaign.chapters[9].start_map, "d2_prison_06");
        assert_eq!(campaign.chapters[14].id, "14");
        assert_eq!(campaign.chapters[14].maps, vec!["credits".to_string()]);
        // Every canonical map belongs to exactly one chapter.
        let mut seen = BTreeMap::new();
        for chapter in &campaign.chapters {
            for map in &chapter.maps {
                *seen.entry(map.clone()).or_insert(0usize) += 1;
            }
        }
        for map in canonical_map_order() {
            assert_eq!(seen.get(*map), Some(&1), "map {map} coverage");
        }
        assert_eq!(seen.len(), canonical_map_order().len());
        assert!(campaign.is_final_story_map("d3_breen_01"));
        assert!(campaign.is_credits("credits"));
        assert!(!campaign.is_campaign_map("background01"));
        assert_eq!(
            campaign
                .chapter_for_map("d1_town_02a")
                .map(|c| c.id.as_str()),
            Some("6")
        );
    }

    #[test]
    fn story_chapter_table_matches_campaign_table() {
        let campaign = fallback_campaign();
        let normalize_title = |title: &str| title.trim_matches('"').to_ascii_lowercase();
        for map in canonical_map_order() {
            let expected = campaign.chapter_for_map(map).expect("campaign chapter");
            let actual = engine_story::chapter_for_map(map);
            if campaign.is_credits(map) {
                assert!(actual.is_none(), "credits is handled separately");
                continue;
            }
            let actual = actual.unwrap_or_else(|| panic!("story chapter missing for {map}"));
            assert_eq!(actual.id, expected.id, "chapter id for {map}");
            assert_eq!(
                normalize_title(actual.title),
                normalize_title(&expected.title),
                "chapter title for {map}"
            );
        }
        for chapter in &campaign.chapters {
            let story = engine_story::chapter_by_id(&chapter.id)
                .unwrap_or_else(|| panic!("story chapter {} missing", chapter.id));
            let story_maps: Vec<&str> = story.maps.to_vec();
            let campaign_maps: Vec<&str> = chapter.maps.iter().map(String::as_str).collect();
            assert_eq!(story_maps, campaign_maps, "maps for chapter {}", chapter.id);
        }
    }

    #[test]
    fn non_canonical_start_map_falls_back() {
        let mut titles = fallback_titles();
        titles.insert("3".to_string(), "CUSTOM".to_string());
        let mut starts = fallback_start_maps();
        starts.insert("3".to_string(), "no_such_map".to_string());
        let campaign = build_campaign(
            titles,
            starts,
            BTreeMap::new(),
            chapter_ids().iter().map(|s| (*s).to_string()).collect(),
        );
        assert_eq!(campaign.chapters[2].title, "CUSTOM");
        assert_eq!(campaign.chapters[2].start_map, "d1_canals_01");
    }

    #[test]
    fn real_content_campaign_parses_when_available() {
        let Some(root) = testkit::require_hl2_dir() else {
            return;
        };
        assert_eq!(strip_bsp_suffix(" D1_Test.BSP "), "D1_Test");
        assert_eq!(strip_bsp_suffix("map"), "map");
        assert_eq!(
            parse_chapter_cfg("map \"d1_trainstation_01.BSP\"\n").as_deref(),
            Some("d1_trainstation_01")
        );
        let campaign = load_campaign(&root);
        assert_eq!(
            campaign.canonical_map_name("D1_TRAINSTATION_01.bsp"),
            Some("d1_trainstation_01")
        );
        assert_eq!(campaign.chapters.len(), 15);
        assert_eq!(campaign.chapters[0].title, "POINT INSERTION");
        assert_eq!(campaign.chapters[1].title, "\"A RED LETTER DAY\"");
        assert_eq!(campaign.chapters[9].id, "9a");
        assert_eq!(campaign.chapters[9].title, "ENTANGLEMENT");
        assert_eq!(campaign.chapters[14].title, "CREDITS");
        assert_eq!(campaign.chapters[0].start_map, "d1_trainstation_01");
        assert_eq!(campaign.chapters[14].start_map, "credits");
        assert_eq!(
            campaign.chapters[0].background.as_deref(),
            Some("background01")
        );
        assert_eq!(
            campaign.chapters[9].background.as_deref(),
            Some("background05")
        );
        let maps = discover_shipped_maps(&root);
        assert!(
            maps.len() >= 79,
            "expected all shipped maps, found {}",
            maps.len()
        );
        let placeholders: Vec<&str> = maps
            .iter()
            .filter(|m| m.kind == MapKind::EmptyPlaceholder)
            .map(|m| m.name.as_str())
            .collect();
        assert!(placeholders.iter().any(|n| n == &"d2_coast_02"));
        let backgrounds: Vec<&str> = maps
            .iter()
            .filter(|m| m.kind == MapKind::Background)
            .map(|m| m.name.as_str())
            .collect();
        assert_eq!(backgrounds.len(), 7);
        // Every canonical campaign map except credits must exist in content.
        for name in canonical_map_order() {
            let found = maps
                .iter()
                .any(|m| m.name.eq_ignore_ascii_case(name) && m.bytes > 0);
            assert!(found, "canonical campaign map {name} missing from content");
        }
        assert!(resolve_campaign_map(&root, "d1_trainstation_01").is_ok());
        assert!(resolve_campaign_map(&root, "d1_trainstation_01.bsp").is_ok());
        assert!(resolve_campaign_map(&root, "nope_missing").is_err());
    }
}
