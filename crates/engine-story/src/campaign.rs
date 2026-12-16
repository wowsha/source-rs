//! HL2 campaign chapter metadata, map -> chapter progression, chapter title
//! cards, credits and ending handling.
//!
//! The chapter names are short factual references to the shipped campaign
//! structure; all objective / subtitle strings here are original wording.

/// One campaign chapter: title, objective line and the maps it covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chapter {
    /// 1-based chapter number.
    pub index: u32,
    /// Stable lowercase key (`point_insertion`, ...).
    pub key: &'static str,
    /// Chapter title (short name).
    pub title: &'static str,
    /// One-line objective / HUD blurb shown when the chapter starts.
    pub objective: &'static str,
    /// Map names (without `.bsp`) belonging to this chapter.
    pub maps: &'static [&'static str],
}

/// The 14 main campaign chapters plus the credits reel.
pub const CHAPTERS: &[Chapter] = &[
    Chapter {
        index: 1,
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
        key: "red_letter_day",
        title: "A Red Letter Day",
        objective: "Reach the lab and test the teleporter",
        maps: &["d1_trainstation_05", "d1_trainstation_06"],
    },
    Chapter {
        index: 3,
        key: "route_kanal",
        title: "Route Kanal",
        objective: "Escape through the canals",
        maps: &[
            "d1_canals_01",
            "d1_canals_01a",
            "d1_canals_02",
            "d1_canals_03",
            "d1_canals_05",
            "d1_canals_06",
            "d1_canals_07",
            "d1_canals_08",
        ],
    },
    Chapter {
        index: 4,
        key: "water_hazard",
        title: "Water Hazard",
        objective: "Reach Black Mesa East by airboat",
        maps: &[
            "d1_canals_09",
            "d1_canals_10",
            "d1_canals_11",
            "d1_canals_12",
            "d1_canals_13",
            "d1_under_01",
            "d1_under_02",
            "d1_under_03",
            "d1_under_04",
        ],
    },
    Chapter {
        index: 5,
        key: "black_mesa_east",
        title: "Black Mesa East",
        objective: "Meet the resistance at the lab",
        maps: &["d1_eli_01", "d1_eli_02"],
    },
    Chapter {
        index: 6,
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
        key: "highway_17",
        title: "Highway 17",
        objective: "Push along the coast toward the prison",
        maps: &[
            "d2_coast_01",
            "d2_coast_02",
            "d2_coast_03",
            "d2_coast_04",
            "d2_coast_05",
        ],
    },
    Chapter {
        index: 8,
        key: "sandtraps",
        title: "Sandtraps",
        objective: "Cross the beach and rejoin the resistance",
        maps: &[
            "d2_coast_06",
            "d2_coast_07",
            "d2_coast_08",
            "d2_coast_09",
            "d2_coast_10",
            "d2_coast_11",
            "d2_coast_12",
            "d2_coast_13",
        ],
    },
    Chapter {
        index: 9,
        key: "nova_prospekt",
        title: "Nova Prospekt",
        objective: "Breach the prison and find Eli",
        maps: &[
            "d2_prison_01",
            "d2_prison_02",
            "d2_prison_03",
            "d2_prison_04",
            "d2_prison_05",
            "d2_prison_06",
            "d2_prison_07",
            "d2_prison_08",
        ],
    },
    Chapter {
        index: 10,
        key: "entanglement",
        title: "Entanglement",
        objective: "Defend the lab and teleport out",
        maps: &["d3_c17_01", "d3_c17_02"],
    },
    Chapter {
        index: 11,
        key: "anticitizen_one",
        title: "Anticitizen One",
        objective: "Fight through the city streets",
        maps: &[
            "d3_c17_03",
            "d3_c17_04",
            "d3_c17_05",
            "d3_c17_06",
            "d3_c17_07",
            "d3_c17_08",
        ],
    },
    Chapter {
        index: 12,
        key: "follow_freeman",
        title: "Follow Freeman",
        objective: "Rally the resistance and push to the citadel",
        maps: &[
            "d3_c17_09",
            "d3_c17_10",
            "d3_c17_10a",
            "d3_c17_10b",
            "d3_c17_11",
            "d3_c17_12",
            "d3_c17_12a",
            "d3_c17_12b",
            "d3_c17_13",
        ],
    },
    Chapter {
        index: 13,
        key: "our_benefactors",
        title: "Our Benefactors",
        objective: "Enter the citadel",
        maps: &["d3_citadel_01", "d3_citadel_02", "d3_citadel_03"],
    },
    Chapter {
        index: 14,
        key: "dark_energy",
        title: "Dark Energy",
        objective: "Confront the administrator and stop the reactor",
        maps: &["d3_citadel_04", "d3_citadel_05"],
    },
];

/// Credits / ending pseudo-chapter.
pub const CREDITS_TITLE: &str = "Credits";
pub const CREDITS_OBJECTIVE: &str = "Half-Life 2 — end of the campaign";

/// Look up the chapter covering `map_name` (case-insensitive, `.bsp`
/// suffix tolerated). Falls back to prefix rules for maps not listed
/// verbatim (e.g. mod episodes / `background*`).
pub fn chapter_for_map(map_name: &str) -> Option<&'static Chapter> {
    let normalized = map_name
        .trim()
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or(map_name)
        .to_ascii_lowercase();
    let stem = normalized
        .strip_suffix(".bsp")
        .unwrap_or(&normalized)
        .to_string();
    if stem == "credits" {
        return None;
    }
    if let Some(ch) = CHAPTERS.iter().find(|ch| ch.maps.contains(&stem.as_str())) {
        return Some(ch);
    }
    if stem.starts_with("d1_trainstation_") {
        Some(&CHAPTERS[0])
    } else if stem.starts_with("d1_canals_") {
        Some(&CHAPTERS[2])
    } else if stem.starts_with("d1_eli_") || stem.starts_with("d1_under_") {
        Some(&CHAPTERS[4])
    } else if stem.starts_with("d1_town_") {
        Some(&CHAPTERS[5])
    } else if stem.starts_with("d2_coast_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 5 {
            Some(&CHAPTERS[6])
        } else {
            Some(&CHAPTERS[7])
        }
    } else if stem.starts_with("d2_prison_") {
        Some(&CHAPTERS[8])
    } else if stem.starts_with("d3_c17_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 2 {
            Some(&CHAPTERS[9])
        } else if n <= 8 {
            Some(&CHAPTERS[10])
        } else {
            Some(&CHAPTERS[11])
        }
    } else if stem.starts_with("d3_citadel_") {
        let n = trailing_number(&stem).unwrap_or(1);
        if n <= 3 {
            Some(&CHAPTERS[12])
        } else {
            Some(&CHAPTERS[13])
        }
    } else {
        None
    }
}

/// Look up a chapter by 1-based number.
pub fn chapter_by_index(index: u32) -> Option<&'static Chapter> {
    CHAPTERS.iter().find(|ch| ch.index == index)
}

/// Resolve an `env_message` title token such as `CHAPTER1_TITLE` to a
/// chapter title card (1-based chapter number).
pub fn chapter_title_from_message(message: &str) -> Option<&'static Chapter> {
    let trimmed = message.trim().to_ascii_uppercase();
    let rest = trimmed.strip_prefix("CHAPTER")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() || !rest[digits.len()..].starts_with("_TITLE") {
        return None;
    }
    let index: u32 = digits.parse().ok()?;
    chapter_by_index(index)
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
    let normalized = map_name
        .trim()
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or(map_name)
        .to_ascii_lowercase();
    normalized == "credits" || normalized == "credits.bsp"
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
        assert_eq!(chapter_for_map("d1_canals_04a").unwrap().index, 3);
        assert_eq!(chapter_for_map("d2_coast_07").unwrap().index, 8);
        assert_eq!(chapter_for_map("d2_prison_02").unwrap().index, 9);
        assert_eq!(chapter_for_map("d3_c17_12").unwrap().index, 12);
        assert_eq!(chapter_for_map("d3_citadel_05").unwrap().index, 14);
        assert!(chapter_for_map("credits").is_none());
        assert!(is_credits_map("credits"));
        assert!(chapter_for_map("background01").is_none());
        assert_eq!(CHAPTERS.len(), 14);
    }

    #[test]
    fn chapter_title_message_and_humanize() {
        let ch = chapter_title_from_message("CHAPTER1_TITLE").expect("chapter 1");
        assert_eq!(ch.index, 1);
        assert_eq!(ch.title, "Point Insertion");
        assert!(chapter_title_from_message("CHAPTER99_TITLE").is_none());
        assert!(chapter_title_from_message("GAMEOVER_OBJECT").is_none());
        assert_eq!(humanize_message_token("GAMEOVER_OBJECT"), "GAMEOVER OBJECT");
        assert_eq!(humanize_message_token("#HL2_Pulse_Rifle"), "Pulse Rifle");
    }
}
