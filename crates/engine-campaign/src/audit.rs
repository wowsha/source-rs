//! Campaign-chain completeness audit over shipped map flows.
//!
//! [`CampaignAudit::analyze`] is content-independent: callers pass parsed
//! [`MapFlow`] records keyed by map name plus the discovered [`MapEntry`]
//! list. [`audit_campaign_content`] is the convenience wrapper that reads
//! every shipped `.bsp` under `<root>/hl2/maps` and parses its entity lump
//! (no geometry/render work). The audit measures chapter-start coverage,
//! `trigger_changelevel` destinations + `info_landmark` / `trigger_transition`
//! continuity, forward-chain reachability, placeholders/extras and ending
//! markers so census reports can surface actionable campaign gaps.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;

use crate::chapter::{
    Campaign, MapEntry, MapKind, discover_shipped_maps, load_campaign, strip_bsp_suffix,
};
use crate::transition::{MapFlow, forward_changelevel, parse_map_flow};

/// Kind of campaign-chain issue reported by [`CampaignAudit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CampaignIssueKind {
    /// A canonical campaign map has no non-empty shipped `.bsp`.
    MissingCampaignMap,
    /// A present campaign map has no `info_player_start`.
    MissingPlayerStart,
    /// A `trigger_changelevel` has an empty `map` key.
    MissingChangeLevelMap,
    /// A `trigger_changelevel` targets a shipped map that is missing/empty.
    MissingChangeLevelDestination,
    /// A `trigger_changelevel` targets a map outside the campaign table.
    OffCampaignChangeLevel,
    /// A destination map lacks the `info_landmark` named by a transition.
    MissingLandmark,
    /// A present campaign map is not reachable from the start map through
    /// forward `trigger_changelevel` links (credits may be reached through
    /// the final map's ending marker).
    UnreachableMap,
    /// The final story map before `credits` has no `env_credits`,
    /// `game_end` or `endgame` marker.
    MissingEndingMarker,
}

impl CampaignIssueKind {
    pub fn label(self) -> &'static str {
        match self {
            CampaignIssueKind::MissingCampaignMap => "missing_campaign_map",
            CampaignIssueKind::MissingPlayerStart => "missing_player_start",
            CampaignIssueKind::MissingChangeLevelMap => "missing_changelevel_map",
            CampaignIssueKind::MissingChangeLevelDestination => "missing_changelevel_destination",
            CampaignIssueKind::OffCampaignChangeLevel => "off_campaign_changelevel",
            CampaignIssueKind::MissingLandmark => "missing_landmark",
            CampaignIssueKind::UnreachableMap => "unreachable_map",
            CampaignIssueKind::MissingEndingMarker => "missing_ending_marker",
        }
    }
}

/// One actionable campaign-chain issue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CampaignIssue {
    pub kind: CampaignIssueKind,
    pub map: String,
    pub target_map: Option<String>,
    pub landmark: Option<String>,
    pub detail: String,
}

impl CampaignIssue {
    /// Stable one-line description (greppable).
    pub fn line(&self) -> String {
        let mut out = format!("{}: {}", self.kind.label(), self.map);
        if let Some(target) = &self.target_map {
            out.push_str(&format!(" -> {target}"));
        }
        if let Some(landmark) = &self.landmark {
            out.push_str(&format!(" landmark={landmark:?}"));
        }
        if !self.detail.is_empty() {
            out.push_str(&format!(" ({})", self.detail));
        }
        out
    }
}

/// Per-map campaign-chain coverage metrics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MapChainAudit {
    pub campaign: bool,
    pub chapter_id: String,
    pub chapter_ordinal: Option<usize>,
    pub is_chapter_start: bool,
    /// Forward destination chosen by [`forward_changelevel`], if any.
    pub forward_target: Option<String>,
    pub transitions: usize,
    pub missing_destinations: usize,
    pub off_campaign_targets: usize,
    pub missing_landmarks: usize,
    /// Incoming/outgoing transitions whose destination has a matching
    /// `trigger_transition` volume for the landmark.
    pub transitions_with_volume: usize,
    pub has_player_start: bool,
    pub ending_marker: bool,
}

/// Campaign completeness audit report.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CampaignAudit {
    pub chapter_count: usize,
    pub canonical_maps: usize,
    pub maps_present: usize,
    pub maps_scanned: usize,
    pub reachable_maps: Vec<String>,
    pub unreachable_maps: Vec<String>,
    pub missing_chapter_starts: Vec<String>,
    pub transitions: usize,
    pub forward_transitions: usize,
    pub missing_destinations: usize,
    pub off_campaign_targets: usize,
    pub missing_landmarks: usize,
    /// Transitions whose destination landmark exists but which rely on the
    /// landmark-origin fallback (no matching `trigger_transition` brush).
    pub transitions_missing_volume: usize,
    pub placeholders: Vec<String>,
    pub extra_maps: Vec<String>,
    pub issues: Vec<CampaignIssue>,
    pub per_map: BTreeMap<String, MapChainAudit>,
}

impl CampaignAudit {
    /// Audit the campaign against parsed map flows and shipped map entries.
    ///
    /// `flows` keys are matched case-insensitively; entries without a flow
    /// are treated as unparsed/empty for chain purposes.
    pub fn analyze(
        campaign: &Campaign,
        flows: &BTreeMap<String, MapFlow>,
        shipped: &[MapEntry],
    ) -> Self {
        let flow_index: BTreeMap<String, &MapFlow> = flows
            .iter()
            .map(|(name, flow)| (strip_map_key(name), flow))
            .collect();
        let shipped_index: BTreeMap<String, &MapEntry> = shipped
            .iter()
            .map(|entry| (strip_map_key(&entry.name), entry))
            .collect();
        let present = |name: &str| {
            shipped_index
                .get(&strip_map_key(name))
                .is_some_and(|entry| entry.bytes > 0)
        };
        let flow_for = |name: &str| flow_index.get(&strip_map_key(name)).copied();

        let mut audit = CampaignAudit {
            chapter_count: campaign.chapters.len(),
            canonical_maps: campaign.map_order.len(),
            maps_scanned: flows.len(),
            ..CampaignAudit::default()
        };

        for entry in shipped {
            if entry.kind == MapKind::EmptyPlaceholder || entry.bytes == 0 {
                audit.placeholders.push(entry.name.clone());
            } else if entry.kind == MapKind::Extra {
                audit.extra_maps.push(entry.name.clone());
            }
        }
        audit.placeholders.sort();
        audit.extra_maps.sort();

        for chapter in &campaign.chapters {
            if !present(&chapter.start_map) {
                audit.missing_chapter_starts.push(chapter.start_map.clone());
            }
        }
        audit.missing_chapter_starts.sort();

        for (index, map) in campaign.map_order.iter().enumerate() {
            let present_here = present(map);
            if present_here {
                audit.maps_present += 1;
            } else {
                audit.issues.push(CampaignIssue {
                    kind: CampaignIssueKind::MissingCampaignMap,
                    map: map.clone(),
                    target_map: None,
                    landmark: None,
                    detail: "canonical campaign map missing or zero-byte placeholder".to_string(),
                });
            }

            let chapter = campaign.chapter_for_map(map);
            let (chapter_id, chapter_ordinal, is_chapter_start) = match chapter {
                Some(chapter) => (
                    chapter.id.clone(),
                    campaign.chapter_index_for_map(map).map(|i| i + 1),
                    chapter.start_map.eq_ignore_ascii_case(map),
                ),
                None => (String::new(), None, false),
            };
            let flow = flow_for(map);
            let has_player_start = flow.is_some_and(|f| f.has_player_start);
            if present_here && flow.is_some() && !has_player_start {
                audit.issues.push(CampaignIssue {
                    kind: CampaignIssueKind::MissingPlayerStart,
                    map: map.clone(),
                    target_map: None,
                    landmark: None,
                    detail: "no info_player_start in entity lump".to_string(),
                });
            }
            let ending_marker =
                flow.is_some_and(|f| f.has_env_credits || f.has_game_end || f.has_endgame);
            let forward_target = flow
                .and_then(|f| forward_changelevel(map, f, campaign))
                .map(|transition| transition.target_map.clone());

            let mut map_audit = MapChainAudit {
                campaign: true,
                chapter_id,
                chapter_ordinal,
                is_chapter_start,
                forward_target,
                has_player_start,
                ending_marker,
                ..MapChainAudit::default()
            };

            if let Some(flow) = flow {
                for transition in &flow.transitions {
                    map_audit.transitions += 1;
                    audit.transitions += 1;
                    let raw_target = strip_bsp_suffix(&transition.target_map).to_string();
                    if raw_target.is_empty() {
                        map_audit.missing_destinations += 1;
                        audit.missing_destinations += 1;
                        audit.issues.push(CampaignIssue {
                            kind: CampaignIssueKind::MissingChangeLevelMap,
                            map: map.clone(),
                            target_map: None,
                            landmark: Some(transition.landmark.clone()),
                            detail: "trigger_changelevel has empty map key".to_string(),
                        });
                        continue;
                    }
                    let Some(target) = campaign.canonical_map_name(&raw_target) else {
                        map_audit.off_campaign_targets += 1;
                        audit.off_campaign_targets += 1;
                        audit.issues.push(CampaignIssue {
                            kind: CampaignIssueKind::OffCampaignChangeLevel,
                            map: map.clone(),
                            target_map: Some(raw_target.clone()),
                            landmark: Some(transition.landmark.clone()),
                            detail: "destination is not in the campaign map table".to_string(),
                        });
                        continue;
                    };
                    let Some(target_index) = campaign.map_index(target) else {
                        continue;
                    };
                    if target_index > index {
                        audit.forward_transitions += 1;
                    }
                    if !present(target) {
                        map_audit.missing_destinations += 1;
                        audit.missing_destinations += 1;
                        audit.issues.push(CampaignIssue {
                            kind: CampaignIssueKind::MissingChangeLevelDestination,
                            map: map.clone(),
                            target_map: Some(target.to_string()),
                            landmark: Some(transition.landmark.clone()),
                            detail: "destination map file is missing or empty".to_string(),
                        });
                        continue;
                    }
                    let landmark = transition.landmark.trim();
                    if landmark.is_empty() {
                        map_audit.missing_landmarks += 1;
                        audit.missing_landmarks += 1;
                        audit.issues.push(CampaignIssue {
                            kind: CampaignIssueKind::MissingLandmark,
                            map: map.clone(),
                            target_map: Some(target.to_string()),
                            landmark: None,
                            detail: "trigger_changelevel has no landmark key".to_string(),
                        });
                        continue;
                    }
                    match flow_for(target) {
                        Some(dest) if dest.has_landmark(landmark) => {
                            if dest.has_transition_trigger(landmark) {
                                map_audit.transitions_with_volume += 1;
                            } else {
                                audit.transitions_missing_volume += 1;
                            }
                        }
                        Some(dest) => {
                            map_audit.missing_landmarks += 1;
                            audit.missing_landmarks += 1;
                            let available = if dest.landmarks.is_empty() {
                                "none".to_string()
                            } else {
                                dest.landmarks.join(", ")
                            };
                            audit.issues.push(CampaignIssue {
                                kind: CampaignIssueKind::MissingLandmark,
                                map: map.clone(),
                                target_map: Some(target.to_string()),
                                landmark: Some(transition.landmark.clone()),
                                detail: format!(
                                    "destination info_landmark not found (available: {available}); spawn falls back to info_player_start"
                                ),
                            });
                        }
                        None => {
                            map_audit.missing_landmarks += 1;
                            audit.missing_landmarks += 1;
                            audit.issues.push(CampaignIssue {
                                kind: CampaignIssueKind::MissingLandmark,
                                map: map.clone(),
                                target_map: Some(target.to_string()),
                                landmark: Some(transition.landmark.clone()),
                                detail: "destination entity flow unavailable".to_string(),
                            });
                        }
                    }
                }
            }
            audit.per_map.insert(map.clone(), map_audit);
        }

        // Forward-chain reachability from the campaign start. Credits is
        // reachable through the final story map's ending marker as well as
        // through an explicit trigger.
        let mut visited: BTreeSet<String> = BTreeSet::new();
        if let Some(start) = campaign.start_map() {
            let mut queue = VecDeque::from([strip_map_key(start)]);
            while let Some(current) = queue.pop_front() {
                if !visited.insert(current.clone()) {
                    continue;
                }
                let Some(canonical) = campaign.canonical_map_name(&current) else {
                    continue;
                };
                if campaign.is_credits(canonical) {
                    continue;
                }
                let Some(current_idx) = campaign.map_index(canonical) else {
                    continue;
                };
                let Some(flow) = flow_for(canonical) else {
                    continue;
                };
                for transition in &flow.transitions {
                    let Some(target) = campaign.canonical_map_name(&transition.target_map) else {
                        continue;
                    };
                    let Some(target_idx) = campaign.map_index(target) else {
                        continue;
                    };
                    if target_idx > current_idx {
                        let key = strip_map_key(target);
                        if present(target) && !visited.contains(&key) {
                            queue.push_back(key);
                        }
                    }
                }
            }
        }
        // Credits is the terminal map when the final story map has an ending
        // marker (env_credits / game_end / endgame) or an explicit trigger
        // targets credits.
        if let Some(credits) = campaign.credits_map()
            && present(credits)
        {
            let credits_key = strip_map_key(credits);
            let credits_reachable_by_trigger = visited.contains(&credits_key);
            let final_has_marker = campaign
                .credits_map()
                .and_then(|credits| campaign.map_index(credits))
                .and_then(|credits_idx| credits_idx.checked_sub(1))
                .and_then(|final_idx| campaign.map_order.get(final_idx))
                .is_some_and(|final_map| {
                    flow_for(final_map).is_some_and(|flow| {
                        flow.has_env_credits || flow.has_game_end || flow.has_endgame
                    })
                });
            if !credits_reachable_by_trigger && final_has_marker {
                visited.insert(credits_key);
            }
        }
        for map in &campaign.map_order {
            let key = strip_map_key(map);
            if visited.contains(&key) {
                audit.reachable_maps.push(map.clone());
            } else if present(map) {
                audit.unreachable_maps.push(map.clone());
                audit.issues.push(CampaignIssue {
                    kind: CampaignIssueKind::UnreachableMap,
                    map: map.clone(),
                    target_map: None,
                    landmark: None,
                    detail:
                        "not reachable from the campaign start through forward changelevel triggers"
                            .to_string(),
                });
            }
        }

        // Ending marker check for the final story map before credits.
        if let Some(credits) = campaign.credits_map()
            && let Some(credits_idx) = campaign.map_index(credits)
            && credits_idx > 0
            && let Some(final_map) = campaign.map_order.get(credits_idx - 1)
            && present(final_map)
            && !flow_for(final_map)
                .is_some_and(|flow| flow.has_env_credits || flow.has_game_end || flow.has_endgame)
        {
            audit.issues.push(CampaignIssue {
                kind: CampaignIssueKind::MissingEndingMarker,
                map: final_map.clone(),
                target_map: Some(credits.to_string()),
                landmark: None,
                detail: "final story map has no env_credits, game_end or endgame marker"
                    .to_string(),
            });
        }

        audit
    }

    /// Greppable multi-line summary for census reports.
    pub fn summary_lines(&self) -> Vec<String> {
        let list = |items: &[String]| {
            if items.is_empty() {
                "-".to_string()
            } else {
                items.join(",")
            }
        };
        let mut lines = vec![format!(
            "campaign: chapters={} canonical_maps={} maps_present={} reachable={}/{} transitions={} forward={} \
             missing_destinations={} off_campaign={} missing_landmarks={} missing_transition_volumes={} \
             missing_chapter_starts=[{}] unreachable=[{}] placeholders=[{}] extra_maps=[{}] issues={}",
            self.chapter_count,
            self.canonical_maps,
            self.maps_present,
            self.reachable_maps.len(),
            self.canonical_maps,
            self.transitions,
            self.forward_transitions,
            self.missing_destinations,
            self.off_campaign_targets,
            self.missing_landmarks,
            self.transitions_missing_volume,
            list(&self.missing_chapter_starts),
            list(&self.unreachable_maps),
            list(&self.placeholders),
            list(&self.extra_maps),
            self.issues.len(),
        )];
        if self.issues.is_empty() {
            lines.push("campaign issues: none".to_string());
        } else {
            lines.push(format!(
                "campaign issues: {}",
                self.issues
                    .iter()
                    .map(CampaignIssue::line)
                    .collect::<Vec<_>>()
                    .join("; ")
            ));
        }
        lines
    }
}

fn strip_map_key(name: &str) -> String {
    strip_bsp_suffix(name).to_ascii_lowercase()
}

/// Parse every shipped map's entity flow under `root/hl2/maps` and audit the
/// campaign definition loaded from `root`. Never fails; unreadable maps are
/// simply absent from the parsed flow set.
pub fn audit_campaign_content(root: &Path) -> CampaignAudit {
    let campaign = load_campaign(root);
    let shipped = discover_shipped_maps(root);
    let mut flows = BTreeMap::new();
    for entry in &shipped {
        if entry.bytes == 0 {
            continue;
        }
        let Ok(bytes) = std::fs::read(&entry.path) else {
            continue;
        };
        if let Ok(flow) = parse_map_flow(&bytes) {
            flows.insert(entry.name.to_ascii_lowercase(), flow);
        }
    }
    CampaignAudit::analyze(&campaign, &flows, &shipped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chapter::Campaign;
    use crate::transition::ChangeLevel;
    use std::path::PathBuf;

    fn entry(name: &str, bytes: u64, kind: MapKind) -> MapEntry {
        MapEntry {
            name: name.to_string(),
            path: PathBuf::from(format!("{name}.bsp")),
            bytes,
            bsp_version: (bytes > 0).then_some(20),
            kind,
        }
    }

    fn changelevel(target: &str, landmark: &str) -> ChangeLevel {
        ChangeLevel {
            target_map: target.to_string(),
            landmark: landmark.to_string(),
            targetname: String::new(),
            origin: None,
        }
    }

    fn base_flows() -> BTreeMap<String, MapFlow> {
        BTreeMap::from([
            (
                "a".to_string(),
                MapFlow {
                    transitions: vec![changelevel("b", "ab")],
                    has_player_start: true,
                    landmarks: vec!["start".into()],
                    ..MapFlow::default()
                },
            ),
            (
                "b".to_string(),
                MapFlow {
                    has_player_start: true,
                    has_env_credits: true,
                    landmarks: vec!["ab".into()],
                    transition_triggers: vec!["ab".into()],
                    ..MapFlow::default()
                },
            ),
            (
                "credits".to_string(),
                MapFlow {
                    has_player_start: true,
                    has_env_credits: true,
                    ..MapFlow::default()
                },
            ),
        ])
    }

    fn base_campaign() -> Campaign {
        Campaign {
            chapters: Vec::new(),
            map_order: vec!["a".into(), "b".into(), "credits".into()],
        }
    }

    #[test]
    fn audit_reports_clean_synthetic_chain_and_ending_marker() {
        let campaign = base_campaign();
        let shipped = vec![
            entry("a", 10, MapKind::Campaign),
            entry("b", 10, MapKind::Campaign),
            entry("credits", 10, MapKind::Campaign),
        ];
        let flows = base_flows();
        let audit = CampaignAudit::analyze(&campaign, &flows, &shipped);
        assert_eq!(audit.chapter_count, 0);
        assert_eq!(audit.canonical_maps, 3);
        assert_eq!(audit.maps_present, 3);
        assert_eq!(audit.transitions, 1);
        assert_eq!(audit.forward_transitions, 1);
        assert_eq!(audit.missing_destinations, 0);
        assert_eq!(audit.off_campaign_targets, 0);
        assert_eq!(audit.missing_landmarks, 0);
        assert_eq!(audit.transitions_missing_volume, 0);
        assert_eq!(
            audit.reachable_maps,
            vec!["a".to_string(), "b".to_string(), "credits".to_string()]
        );
        assert!(audit.unreachable_maps.is_empty());
        assert!(audit.issues.is_empty(), "{:?}", audit.issues);
        assert_eq!(audit.per_map["a"].forward_target.as_deref(), Some("b"));
        assert_eq!(audit.per_map["a"].transitions_with_volume, 1);
        assert!(audit.per_map["b"].ending_marker);
        let summary = audit.summary_lines().join("\n");
        assert!(summary.contains("campaign: chapters=0 canonical_maps=3"));
        assert!(summary.contains("campaign issues: none"));
    }

    #[test]
    fn audit_flags_missing_landmark_destination_and_off_campaign_links() {
        let campaign = base_campaign();
        let shipped = vec![
            entry("a", 10, MapKind::Campaign),
            entry("b", 10, MapKind::Campaign),
            entry("credits", 10, MapKind::Campaign),
            entry("placeholder", 0, MapKind::EmptyPlaceholder),
            entry("extra_map", 10, MapKind::Extra),
        ];
        let mut flows = base_flows();
        flows.get_mut("a").unwrap().transitions = vec![
            changelevel("b", "missing_landmark"),
            changelevel("not_in_campaign", "x"),
        ];
        let audit = CampaignAudit::analyze(&campaign, &flows, &shipped);
        assert_eq!(audit.forward_transitions, 1);
        assert_eq!(audit.missing_landmarks, 1);
        assert_eq!(audit.off_campaign_targets, 1);
        assert!(audit.placeholders.contains(&"placeholder".to_string()));
        assert!(audit.extra_maps.contains(&"extra_map".to_string()));
        assert!(
            audit
                .issues
                .iter()
                .any(|issue| issue.kind == CampaignIssueKind::MissingLandmark
                    && issue.map == "a"
                    && issue.target_map.as_deref() == Some("b")
                    && issue.landmark.as_deref() == Some("missing_landmark"))
        );
        assert!(audit.issues.iter().any(|issue| issue.kind
            == CampaignIssueKind::OffCampaignChangeLevel
            && issue.target_map.as_deref() == Some("not_in_campaign")));
        // Missing chapter start / canonical map and ending marker.
        let mut missing_flows = base_flows();
        missing_flows.remove("credits");
        let shipped_missing = vec![entry("a", 10, MapKind::Campaign)];
        let audit = CampaignAudit::analyze(&campaign, &missing_flows, &shipped_missing);
        assert!(
            audit
                .issues
                .iter()
                .any(|issue| issue.kind == CampaignIssueKind::MissingCampaignMap
                    && issue.map == "credits")
        );
        assert!(audit.issues.iter().any(|issue| issue.kind
            == CampaignIssueKind::MissingChangeLevelDestination
            && issue.target_map.as_deref() == Some("b")));
        let summary = audit.summary_lines().join("\n");
        assert!(summary.contains("missing_destinations=1"));
        assert!(summary.contains("campaign issues:"));
    }

    #[test]
    fn real_hl2_campaign_audit_is_complete() {
        let Some(root) = testkit::require_hl2_dir() else {
            return;
        };
        let audit = audit_campaign_content(&root);
        assert_eq!(audit.chapter_count, 15);
        assert_eq!(audit.canonical_maps, 69);
        assert_eq!(audit.maps_present, 69);
        assert_eq!(audit.reachable_maps.len(), 69);
        assert!(audit.unreachable_maps.is_empty());
        assert!(audit.missing_chapter_starts.is_empty());
        assert_eq!(audit.missing_destinations, 0);
        assert_eq!(audit.off_campaign_targets, 0);
        assert_eq!(audit.forward_transitions, 69);
        assert!(audit.transitions >= 170);
        assert!(audit.placeholders.iter().any(|m| m == "d2_coast_02"));
        assert!(audit.extra_maps.iter().any(|m| m == "d3_c17_02_camera"));
        assert!(audit.extra_maps.iter().any(|m| m == "intro"));
        // Shipped content has exactly one broken back-transition landmark:
        // d1_trainstation_04 -> d1_trainstation_03 names a landmark that only
        // exists in the forward map; runtime falls back to info_player_start.
        assert_eq!(audit.missing_landmarks, 1);
        assert!(
            audit
                .issues
                .iter()
                .all(|issue| issue.kind == CampaignIssueKind::MissingLandmark),
            "unexpected issues: {:#?}",
            audit.issues
        );
        assert!(audit.issues.iter().any(|issue| {
            issue.map == "d1_trainstation_04"
                && issue.target_map.as_deref() == Some("d1_trainstation_03")
                && issue.landmark.as_deref() == Some("landmark_trainstation_04-05")
        }));
        assert!(audit.transitions_missing_volume > 0);
        let summary = audit.summary_lines().join("\n");
        assert!(summary.contains("canonical_maps=69 maps_present=69 reachable=69/69"));
        assert!(summary.contains("missing_landmarks=1"));
    }
}
