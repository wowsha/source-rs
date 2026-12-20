//! Per-map campaign flow extraction: `trigger_changelevel` destinations,
//! `env_credits` / `game_end` / `endgame` markers, and forward-link
//! resolution against the canonical campaign order.

use asset_bsp::BspFile;

use crate::chapter::{Campaign, strip_bsp_suffix};

/// One `trigger_changelevel` entity in a map.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeLevel {
    pub target_map: String,
    pub landmark: String,
    pub targetname: String,
    pub origin: Option<[f32; 3]>,
}

/// Campaign-relevant flow extracted from one map's entity lump.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MapFlow {
    pub transitions: Vec<ChangeLevel>,
    /// Map contains an `env_credits` entity (HL2 ending trigger:
    /// `OnCreditsDone` fires after the outro credits roll).
    pub has_env_credits: bool,
    /// Map contains a `game_end` entity.
    pub has_game_end: bool,
    /// Map contains an `endgame` entity.
    pub has_endgame: bool,
    /// Map contains an `info_player_start`.
    pub has_player_start: bool,
    /// `info_landmark` targetnames present in this map (case preserved).
    /// A destination `trigger_changelevel`'s `landmark` key resolves against
    /// this list.
    pub landmarks: Vec<String>,
    /// `trigger_transition` brush targetnames present in this map. Optional
    /// landing volumes that constrain the landmark spawn.
    pub transition_triggers: Vec<String>,
    /// `env_message` `message` values that look like chapter title tokens
    /// (`CHAPTER1_TITLE`, `CHAPTER9A_TITLE`, ...).
    pub chapter_messages: Vec<String>,
    pub entity_count: usize,
}

impl MapFlow {
    /// Whether this map has an `info_landmark` named `name`.
    pub fn has_landmark(&self, name: &str) -> bool {
        let want = name.trim();
        !want.is_empty()
            && self
                .landmarks
                .iter()
                .any(|landmark| landmark.trim().eq_ignore_ascii_case(want))
    }

    /// Whether this map has a `trigger_transition` named `name`.
    pub fn has_transition_trigger(&self, name: &str) -> bool {
        let want = name.trim();
        !want.is_empty()
            && self
                .transition_triggers
                .iter()
                .any(|trigger| trigger.trim().eq_ignore_ascii_case(want))
    }
}

/// Parse a map's campaign flow from raw BSP bytes. Never panics; malformed
/// bytes yield `Err`.
pub fn parse_map_flow(bytes: &[u8]) -> Result<MapFlow, String> {
    if bytes.is_empty() {
        return Err("empty BSP (0 bytes placeholder)".to_string());
    }
    let bsp = BspFile::parse(bytes).map_err(|e| format!("BSP parse failed: {e}"))?;
    let entries = bsp
        .entities()
        .map_err(|e| format!("entity lump parse failed: {e}"))?;
    let mut flow = MapFlow {
        entity_count: entries.len(),
        ..MapFlow::default()
    };
    for entry in &entries {
        let class = entry
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default();
        match class.as_str() {
            "trigger_changelevel" => {
                let target_map = entry
                    .get_str("map")
                    .map(|s| strip_bsp_suffix(s).to_string())
                    .unwrap_or_default();
                let landmark = entry
                    .get_str("landmark")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let targetname = entry
                    .get_str("targetname")
                    .map(|s| s.trim().to_string())
                    .unwrap_or_default();
                let origin = entry.origin();
                flow.transitions.push(ChangeLevel {
                    target_map,
                    landmark,
                    targetname,
                    origin,
                });
            }
            "info_landmark" => {
                if let Some(name) = entry
                    .get_str("targetname")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    flow.landmarks.push(name.to_string());
                }
            }
            "trigger_transition" => {
                if let Some(name) = entry
                    .get_str("targetname")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    flow.transition_triggers.push(name.to_string());
                }
            }
            "env_message" => {
                if let Some(message) = entry
                    .get_str("message")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    && message.to_ascii_uppercase().starts_with("CHAPTER")
                {
                    flow.chapter_messages.push(message.to_string());
                }
            }
            "env_credits" => flow.has_env_credits = true,
            "game_end" => flow.has_game_end = true,
            "endgame" => flow.has_endgame = true,
            "info_player_start" => flow.has_player_start = true,
            _ => {}
        }
    }
    Ok(flow)
}

/// Pick the forward `trigger_changelevel` for `current`: among triggers whose
/// destination is a campaign map later than `current` in canonical order,
/// the nearest one wins. Triggers back to earlier maps (backtracking doors)
/// and off-campaign maps are ignored.
pub fn forward_changelevel<'a>(
    current: &str,
    flow: &'a MapFlow,
    campaign: &Campaign,
) -> Option<&'a ChangeLevel> {
    let current_index = campaign.map_index(current)?;
    let mut best: Option<(usize, &ChangeLevel)> = None;
    for transition in &flow.transitions {
        let Some(target_index) = campaign.map_index(&transition.target_map) else {
            continue;
        };
        if target_index <= current_index {
            continue;
        }
        if best.is_none_or(|(best_index, _)| target_index < best_index) {
            best = Some((target_index, transition));
        }
    }
    best.map(|(_, transition)| transition)
}

/// Campaign link for tooling/tests: what comes next from `current` in
/// campaign order.
#[derive(Debug, Clone, PartialEq)]
pub enum CampaignLink {
    /// Explicit forward `trigger_changelevel` to a later campaign map.
    Trigger(ChangeLevel),
    /// HL2 ending credits roll marker (`env_credits`).
    EnvCredits,
    /// Explicit `game_end` entity.
    GameEnd,
    /// `endgame` entity.
    EndGame,
    /// Credits map itself (end of campaign).
    Credits,
    /// No forward trigger; canonical next map in linear order.
    Canonical(String),
    /// Last map with no further campaign map.
    End,
}

/// Resolve the next campaign step from `current`.
pub fn forward_link(current: &str, flow: &MapFlow, campaign: &Campaign) -> CampaignLink {
    if let Some(transition) = forward_changelevel(current, flow, campaign) {
        return CampaignLink::Trigger(transition.clone());
    }
    if campaign.is_credits(current) {
        return CampaignLink::Credits;
    }
    if flow.has_env_credits {
        return CampaignLink::EnvCredits;
    }
    if flow.has_game_end {
        return CampaignLink::GameEnd;
    }
    if flow.has_endgame {
        return CampaignLink::EndGame;
    }
    match campaign.next_map(current) {
        Some(next) => CampaignLink::Canonical(next.to_string()),
        None => CampaignLink::End,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chapter::fallback_campaign;

    #[test]
    fn parse_synthetic_bsp_flow() {
        // Minimal VBSP with only the entity lump.
        let entities = br#"{
"classname" "worldspawn"
}
{
"classname" "info_player_start"
"origin" "0 0 0"
}
{
"classname" "trigger_changelevel"
"map" "next_map"
"landmark" "land_a"
"origin" "10 20 30"
}
{
"classname" "trigger_changelevel"
"map" "prev_map"
"landmark" "land_b"
}
{
"classname" "env_credits"
"targetname" "credits"
}
{
"classname" "info_landmark"
"targetname" "land_a"
}
{
"classname" "trigger_transition"
"targetname" "land_a"
}
{
"classname" "env_message"
"message" "CHAPTER1_TITLE"
}
{
"classname" "env_message"
"message" "GAMEOVER_OBJECT"
}
"#;
        let mut file = vec![0u8; 8 + 64 * 16];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let off = file.len();
        file.extend_from_slice(entities);
        // Lump 0 table entry @ offset 8.
        file[8..12].copy_from_slice(&(off as i32).to_le_bytes());
        file[12..16].copy_from_slice(&(entities.len() as i32).to_le_bytes());
        let flow = parse_map_flow(&file).expect("flow");
        assert!(flow.has_player_start);
        assert!(flow.has_env_credits);
        assert!(!flow.has_game_end);
        assert_eq!(flow.transitions.len(), 2);
        assert_eq!(flow.transitions[0].target_map, "next_map");
        assert_eq!(flow.transitions[0].landmark, "land_a");
        assert_eq!(flow.transitions[0].origin, Some([10.0, 20.0, 30.0]));
        assert_eq!(flow.transitions[1].target_map, "prev_map");
        assert_eq!(flow.landmarks, vec!["land_a".to_string()]);
        assert!(flow.has_landmark("LAND_A"));
        assert!(!flow.has_landmark("missing"));
        assert_eq!(flow.transition_triggers, vec!["land_a".to_string()]);
        assert!(flow.has_transition_trigger("land_a"));
        assert_eq!(flow.chapter_messages, vec!["CHAPTER1_TITLE".to_string()]);
        assert_eq!(
            parse_map_flow(&[]).unwrap_err(),
            "empty BSP (0 bytes placeholder)"
        );
    }

    #[test]
    fn forward_changelevel_prefers_nearest_later_campaign_map() {
        let campaign = fallback_campaign();
        let flow = MapFlow {
            transitions: vec![
                ChangeLevel {
                    target_map: "d1_trainstation_01".into(),
                    landmark: "back".into(),
                    targetname: String::new(),
                    origin: None,
                },
                ChangeLevel {
                    target_map: "d1_trainstation_03".into(),
                    landmark: "skip".into(),
                    targetname: String::new(),
                    origin: None,
                },
                ChangeLevel {
                    target_map: "d1_trainstation_02".into(),
                    landmark: "fwd".into(),
                    targetname: String::new(),
                    origin: None,
                },
            ],
            ..MapFlow::default()
        };
        let forward = forward_changelevel("d1_trainstation_01", &flow, &campaign).expect("fwd");
        assert_eq!(forward.target_map, "d1_trainstation_02");
        assert_eq!(forward.landmark, "fwd");
        assert!(matches!(
            forward_link("d1_trainstation_01", &flow, &campaign),
            CampaignLink::Trigger(ChangeLevel { ref target_map, .. }) if target_map == "d1_trainstation_02"
        ));
        // No forward trigger: falls back to canonical next or ending marker.
        let empty = MapFlow::default();
        assert_eq!(
            forward_link("d1_trainstation_01", &empty, &campaign),
            CampaignLink::Canonical("d1_trainstation_02".into())
        );
        assert_eq!(
            forward_link(
                "d3_breen_01",
                &MapFlow {
                    has_env_credits: true,
                    ..Default::default()
                },
                &campaign
            ),
            CampaignLink::EnvCredits
        );
        assert_eq!(
            forward_link("credits", &empty, &campaign),
            CampaignLink::Credits
        );
    }

    #[test]
    fn real_maps_parse_and_forward_chain_is_consistent() {
        let Some(root) = testkit::require_hl2_dir() else {
            return;
        };
        let campaign = crate::chapter::load_campaign(&root);
        let mut flows = std::collections::BTreeMap::new();
        for name in &campaign.map_order {
            let Ok(path) = crate::chapter::resolve_campaign_map(&root, name) else {
                panic!("campaign map {name} missing");
            };
            let bytes = std::fs::read(&path).expect("read map");
            let flow =
                parse_map_flow(&bytes).unwrap_or_else(|e| panic!("{name} flow parse failed: {e}"));
            assert!(
                flow.has_player_start || name == "credits",
                "{name} should have info_player_start"
            );
            flows.insert(name.clone(), flow);
        }
        let start = campaign.start_map().expect("start map").to_string();
        let first = forward_changelevel(&start, &flows[&start], &campaign).expect("start forward");
        assert_eq!(first.target_map, "d1_trainstation_02");
        let cit05 = flows.get("d3_citadel_05").expect("citadel_05");
        let last = forward_changelevel("d3_citadel_05", cit05, &campaign).expect("cit05 forward");
        assert_eq!(last.target_map, "d3_breen_01");
        assert!(
            flows["d3_breen_01"].has_env_credits,
            "d3_breen_01 should carry env_credits"
        );
        // Follow all forward triggers from the campaign start (breadth-first;
        // HL2 maps like d2_coast_07 branch to d2_coast_08/09) and record
        // reachable campaign maps.
        let mut visited = std::collections::BTreeSet::new();
        let mut queue = std::collections::VecDeque::from([start.clone()]);
        while let Some(map) = queue.pop_front() {
            if !visited.insert(map.clone()) {
                continue;
            }
            if campaign.is_credits(&map) {
                continue;
            }
            let Some(cur_idx) = campaign.map_index(&map) else {
                continue;
            };
            for transition in &flows[&map].transitions {
                let Some(target_idx) = campaign.map_index(&transition.target_map) else {
                    continue;
                };
                if target_idx > cur_idx && !visited.contains(&transition.target_map) {
                    queue.push_back(transition.target_map.clone());
                }
            }
        }
        assert!(
            visited.len() >= 55,
            "forward trigger chain from {start} reached only {} maps: {:?}",
            visited.len(),
            visited
        );
        assert!(visited.contains("d1_trainstation_06"));
        assert!(visited.contains("d3_breen_01"));
        // Every campaign map's transition destinations (if any) point at
        // real shipped maps except explicit ending markers.
        for (name, flow) in &flows {
            for transition in &flow.transitions {
                if transition.target_map.is_empty() {
                    continue;
                }
                assert!(
                    campaign.is_campaign_map(&transition.target_map),
                    "{name} has changelevel to off-campaign map `{}`",
                    transition.target_map
                );
            }
        }
    }
}
