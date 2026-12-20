//! HL2 campaign chapter metadata, map -> chapter progression, chapter title
//! cards, credits and ending handling.
//!
//! Chapter ids, start maps and map slices mirror the shipped
//! `cfg/chapter<id>.cfg` files and canonical linear map order, including the
//! `9a` Entanglement chapter between Nova Prospekt and Anticitizen One.
//! The chapter names are short factual references to the shipped campaign
//! structure; all objective / subtitle strings here are original wording.

/// One campaign chapter: title, objective line and the maps it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chapter {
    /// 1-based numeric chapter number (`9` for `9a`, `14` for credits).
    pub index: u32,
    /// Canonical chapter id from `cfg/chapter<id>.cfg` (`1`..`14`, `9a`).
    pub id: &'static str,
    /// Stable lowercase key (`point_insertion`, ...).
    pub key: &'static str,
    /// Chapter title (short name).
    pub title: &'static str,
    /// One-line objective / HUD blurb shown when the chapter starts.
    pub objective: &'static str,
    /// Map names (without `.bsp`) belonging to this chapter.
    pub maps: &'static [&'static str],
}

impl Chapter {
    /// `"CHAPTER 1"` / `"CHAPTER 9A"` style label.
    pub fn label(&self) -> String {
        format!("CHAPTER {}", self.id.to_ascii_uppercase())
    }
}

/// The 14 non-credits campaign chapters in shipped id order (`1`..`9`,
/// `9a`, `10`..`13`). Chapter `14` is the credits reel
/// ([`CREDITS_CHAPTER`]).
pub const CHAPTERS: &[Chapter] = &[
    Chapter {
        index: 1,
        id: "1",
        key: "point_insertion",
        title: "Point Insertion",
        objective: "Arrive in City 17 and find your way to the station",
        maps: &[
            "d1_trainstation_01",
            "d1_trainstation_02",
            "d1_trainstation_03",
            "d1_trainstation_04",
        ],
    },
    Chapter {
        index: 2,
        id: "2",
        key: "red_letter_day",
        title: "A Red Letter Day",
        objective: "Reach the lab and test the teleporter",
        maps: &["d1_trainstation_05", "d1_trainstation_06"],
    },
    Chapter {
        index: 3,
        id: "3",
        key: "route_kanal",
        title: "Route Kanal",
        objective: "Escape through the canals",
        maps: &[
            "d1_canals_01",
            "d1_canals_01a",
            "d1_canals_02",
            "d1_canals_03",
            "d1_canals_05",
        ],
    },
    Chapter {
        index: 4,
        id: "4",
        key: "water_hazard",
        title: "Water Hazard",
        objective: "Reach Black Mesa East by airboat",
        maps: &[
            "d1_canals_06",
            "d1_canals_07",
            "d1_canals_08",
            "d1_canals_09",
            "d1_canals_10",
            "d1_canals_11",
            "d1_canals_12",
            "d1_canals_13",
        ],
    },
    Chapter {
        index: 5,
        id: "5",
        key: "black_mesa_east",
        title: "Black Mesa East",
        objective: "Meet the resistance at the lab",
        maps: &["d1_eli_01", "d1_eli_02"],
    },
    Chapter {
        index: 6,
        id: "6",
        key: "ravenholm",
        title: "We Don't Go To Ravenholm...",
        objective: "Survive the town and reach the mine",
        maps: &[
            "d1_town_01",
            "d1_town_01a",
            "d1_town_02",
            "d1_town_02a",
            "d1_town_03",
            "d1_town_04",
            "d1_town_05",
        ],
    },
    Chapter {
        index: 7,
        id: "7",
        key: "highway_17",
        title: "Highway 17",
        objective: "Push along the coast toward the prison",
        maps: &[
            "d2_coast_01",
            "d2_coast_03",
            "d2_coast_04",
            "d2_coast_05",
            "d2_coast_07",
            "d2_coast_08",
        ],
    },
    Chapter {
        index: 8,
        id: "8",
        key: "sandtraps",
        title: "Sandtraps",
        objective: "Cross the beach and rejoin the resistance",
        maps: &[
            "d2_coast_09",
            "d2_coast_10",
            "d2_coast_11",
            "d2_coast_12",
            "d2_prison_01",
        ],
    },
    Chapter {
        index: 9,
        id: "9",
        key: "nova_prospekt",
        title: "Nova Prospekt",
        objective: "Breach the prison and find Eli",
        maps: &[
            "d2_prison_02",
            "d2_prison_03",
            "d2_prison_04",
            "d2_prison_05",
        ],
    },
    Chapter {
        index: 9,
        id: "9a",
        key: "entanglement",
        title: "Entanglement",
        objective: "Defend the lab and teleport out",
        maps: &["d2_prison_06", "d2_prison_07", "d2_prison_08", "d3_c17_01"],
    },
    Chapter {
        index: 10,
        id: "10",
        key: "anticitizen_one",
        title: "Anticitizen One",
        objective: "Fight through the city streets",
        maps: &[
            "d3_c17_02",
            "d3_c17_03",
            "d3_c17_04",
            "d3_c17_05",
            "d3_c17_06a",
            "d3_c17_06b",
            "d3_c17_07",
            "d3_c17_08",
        ],
    },
    Chapter {
        index: 11,
        id: "11",
        key: "follow_freeman",
        title: "Follow Freeman!",
        objective: "Rally the resistance and push to the citadel",
        maps: &[
            "d3_c17_09",
            "d3_c17_10a",
            "d3_c17_10b",
            "d3_c17_11",
            "d3_c17_12",
            "d3_c17_12b",
            "d3_c17_13",
        ],
    },
    Chapter {
        index: 12,
        id: "12",
        key: "our_benefactors",
        title: "Our Benefactors",
        objective: "Enter the citadel",
        maps: &[
            "d3_citadel_01",
            "d3_citadel_02",
            "d3_citadel_03",
            "d3_citadel_04",
            "d3_citadel_05",
        ],
    },
    Chapter {
        index: 13,
        id: "13",
        key: "dark_energy",
        title: "Dark Energy",
        objective: "Confront the administrator and stop the reactor",
        maps: &["d3_breen_01"],
    },
];

/// Credits / ending pseudo-chapter.
pub const CREDITS_TITLE: &str = "Credits";
pub const CREDITS_OBJECTIVE: &str = "Half-Life 2 — end of the campaign";

/// Shipped `cfg/chapter14.cfg` credits chapter (title `CREDITS`).
pub static CREDITS_CHAPTER: Chapter = Chapter {
    index: 14,
    id: "14",
    key: "credits",
    title: CREDITS_TITLE,
    objective: CREDITS_OBJECTIVE,
    maps: &["credits"],
};

fn normalize_map_stem(map_name: &str) -> String {
    let normalized = map_name
        .trim()
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or(map_name)
        .to_ascii_lowercase();
    normalized
        .strip_suffix(".bsp")
        .unwrap_or(&normalized)
        .to_string()
}

/// Look up the chapter covering `map_name` (case-insensitive, `.bsp`
/// suffix tolerated). Falls back to prefix rules for maps not listed
/// verbatim (e.g. mod episodes / `background*`). The credits map is
/// handled separately via [`is_credits_map`] and returns `None`.
pub fn chapter_for_map(map_name: &str) -> Option<&'static Chapter> {
    let stem = normalize_map_stem(map_name);
    if stem == "credits" {
        return None;
    }
    if let Some(ch) = CHAPTERS.iter().find(|ch| ch.maps.contains(&stem.as_str())) {
        return Some(ch);
    }
    let by_id = |id: &str| CHAPTERS.iter().find(|ch| ch.id == id);
    if stem.starts_with("d1_trainstation_") {
        by_id("1")
    } else if stem.starts_with("d1_canals_") {
        by_id("3")
    } else if stem.starts_with("d1_under_") {
        by_id("4")
    } else if stem.starts_with("d1_eli_") {
        by_id("5")
    } else if stem.starts_with("d1_town_") {
        by_id("6")
    } else if stem.starts_with("d2_coast_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 8 { by_id("7") } else { by_id("8") }
    } else if stem.starts_with("d2_prison_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 5 { by_id("9") } else { by_id("9a") }
    } else if stem.starts_with("d3_c17_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 1 {
            by_id("9a")
        } else if n <= 8 {
            by_id("10")
        } else {
            by_id("11")
        }
    } else if stem.starts_with("d3_citadel_") {
        by_id("12")
    } else if stem.starts_with("d3_breen_") {
        by_id("13")
    } else {
        None
    }
}

/// Look up a chapter by 1-based numeric number. `9` returns Nova Prospekt;
/// `14` returns the credits chapter; use [`chapter_by_id`] for `"9a"`.
pub fn chapter_by_index(index: u32) -> Option<&'static Chapter> {
    CHAPTERS
        .iter()
        .find(|ch| ch.id != "9a" && ch.index == index)
        .or_else(|| (index == CREDITS_CHAPTER.index).then_some(&CREDITS_CHAPTER))
}

/// Look up a chapter by canonical id (`"1"`..`"14"`, `"9a"` or `"9A"`).
pub fn chapter_by_id(id: &str) -> Option<&'static Chapter> {
    let want = id.trim();
    CHAPTERS
        .iter()
        .find(|ch| ch.id.eq_ignore_ascii_case(want))
        .or_else(|| {
            CREDITS_CHAPTER
                .id
                .eq_ignore_ascii_case(want)
                .then_some(&CREDITS_CHAPTER)
        })
}

/// Resolve an `env_message` title token such as `CHAPTER1_TITLE` or
/// `CHAPTER9A_TITLE` to a chapter title card.
pub fn chapter_title_from_message(message: &str) -> Option<&'static Chapter> {
    let trimmed = message.trim().to_ascii_uppercase();
    let rest = trimmed.strip_prefix("CHAPTER")?;
    let id_len = rest.chars().take_while(|c| c.is_ascii_digit()).count();
    if id_len == 0 {
        return None;
    }
    let has_alpha_suffix = rest[id_len..].starts_with('A');
    let end = id_len + usize::from(has_alpha_suffix);
    if !rest[end..].starts_with("_TITLE") {
        return None;
    }
    chapter_by_id(&rest[..end])
}

fn trailing_number(stem: &str) -> Option<u32> {
    let tail: String = stem
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    if tail.is_empty() {
        return None;
    }
    tail.chars().rev().collect::<String>().parse().ok()
}

/// Whether `map_name` is the credits / ending map.
pub fn is_credits_map(map_name: &str) -> bool {
    normalize_map_stem(map_name) == "credits"
}

/// Turn an env_message / sound-script token (`CHAPTER1_TITLE`,
/// `GAMEOVER_OBJECT`, `#HL2_Pulse_Rifle`) into a readable display caption
/// without embedding any shipped text.
pub fn humanize_message_token(message: &str) -> String {
    let raw = message.trim();
    let raw = raw.strip_prefix('#').unwrap_or(raw);
    let raw = raw
        .strip_prefix("HL2_")
        .or_else(|| raw.strip_prefix("hl2_"))
        .unwrap_or(raw);
    let mut out = String::with_capacity(raw.len());
    let mut prev_lower = false;
    for ch in raw.chars() {
        if ch == '_' || ch == '-' {
            out.push(' ');
            prev_lower = false;
            continue;
        }
        if ch.is_uppercase() && prev_lower {
            out.push(' ');
        }
        prev_lower = ch.is_lowercase() || ch.is_ascii_digit();
        out.push(ch);
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        raw.to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chapter_lookup_covers_campaign_maps_and_credits() {
        assert_eq!(chapter_for_map("d1_trainstation_01").unwrap().index, 1);
        assert_eq!(
            chapter_for_map("d1_trainstation_01.bsp").unwrap().key,
            "point_insertion"
        );
        assert_eq!(chapter_for_map("d1_trainstation_05").unwrap().id, "2");
        assert_eq!(chapter_for_map("d1_canals_04a").unwrap().index, 3);
        assert_eq!(chapter_for_map("d1_canals_06").unwrap().id, "4");
        assert_eq!(chapter_for_map("d2_coast_07").unwrap().index, 7);
        assert_eq!(chapter_for_map("d2_coast_09").unwrap().id, "8");
        assert_eq!(chapter_for_map("d2_prison_02").unwrap().index, 9);
        assert_eq!(chapter_for_map("d2_prison_06").unwrap().id, "9a");
        assert_eq!(
            chapter_for_map("d3_c17_02").unwrap().title,
            "Anticitizen One"
        );
        assert_eq!(chapter_for_map("d3_c17_12").unwrap().id, "11");
        assert_eq!(
            chapter_for_map("d3_c17_13").unwrap().title,
            "Follow Freeman!"
        );
        assert_eq!(chapter_for_map("d3_citadel_01").unwrap().id, "12");
        assert_eq!(
            chapter_for_map("d3_citadel_05").unwrap().title,
            "Our Benefactors"
        );
        assert_eq!(chapter_for_map("d3_breen_01").unwrap().id, "13");
        assert_eq!(
            chapter_for_map("d3_breen_01").unwrap().objective,
            "Confront the administrator and stop the reactor"
        );
        assert!(chapter_for_map("credits").is_none());
        assert!(is_credits_map("credits"));
        assert!(is_credits_map("path/CREDITS.BSP"));
        assert!(chapter_for_map("background01").is_none());
        assert_eq!(CHAPTERS.len(), 14);
        // Every chapter's start map resolves back to that chapter.
        for chapter in CHAPTERS {
            assert_eq!(
                chapter_for_map(chapter.maps[0]).map(|c| c.id),
                Some(chapter.id),
                "start map for chapter {}",
                chapter.id
            );
            assert!(chapter.label().starts_with("CHAPTER "));
        }
    }

    #[test]
    fn chapter_title_message_and_humanize() {
        let ch = chapter_title_from_message("CHAPTER1_TITLE").expect("chapter 1");
        assert_eq!(ch.index, 1);
        assert_eq!(ch.title, "Point Insertion");
        let ch = chapter_title_from_message("chapter9a_title").expect("chapter 9a");
        assert_eq!(ch.id, "9a");
        assert_eq!(ch.title, "Entanglement");
        assert_eq!(
            chapter_title_from_message("CHAPTER10_TITLE").unwrap().title,
            "Anticitizen One"
        );
        let credits = chapter_title_from_message("CHAPTER14_TITLE").expect("credits");
        assert!(is_credits_map(credits.maps[0]));
        assert_eq!(credits.title, "Credits");
        assert_eq!(chapter_by_id("9a").unwrap().title, "Entanglement");
        assert_eq!(chapter_by_id("9A").unwrap().index, 9);
        // Numeric chapter 9 is Nova Prospekt; 9a is reachable by id only.
        assert_eq!(chapter_by_index(9).unwrap().title, "Nova Prospekt");
        assert_eq!(chapter_by_index(10).unwrap().title, "Anticitizen One");
        assert!(chapter_title_from_message("CHAPTER99_TITLE").is_none());
        assert!(chapter_title_from_message("CHAPTER9B_TITLE").is_none());
        assert!(chapter_title_from_message("GAMEOVER_OBJECT").is_none());
        assert_eq!(humanize_message_token("GAMEOVER_OBJECT"), "GAMEOVER OBJECT");
        assert_eq!(humanize_message_token("#HL2_Pulse_Rifle"), "Pulse Rifle");
    }
}
