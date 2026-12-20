//! HL2 campaign level: chapter/map ordering parsed from shipped content
//! (`cfg/chapter*.cfg`, `resource/hl2_english.txt`,
//! `scripts/chapterbackgrounds.txt`), map discovery/resolution, campaign
//! transitions (`trigger_changelevel`, `env_credits`, `game_end`), entity
//! coverage classification and a tiny campaign-progress save format.
//!
//! Headless and content-independent at the type level: every parser also has
//! an explicit fallback so synthetic tests and content-free builds work.

#![forbid(unsafe_code)]

pub mod audit;
pub mod census;
pub mod chapter;
pub mod save;
pub mod transition;

pub use audit::{
    CampaignAudit, CampaignIssue, CampaignIssueKind, MapChainAudit, audit_campaign_content,
};
pub use census::{ClassHandling, EntityCensus, census_entities, classify_class, handled_classes};
pub use chapter::{
    Campaign, Chapter, MapEntry, MapKind, canonical_map_order, chapter_ids, discover_shipped_maps,
    fallback_campaign, fallback_titles, load_campaign, menu_chapter_labels,
    parse_chapter_backgrounds, parse_chapter_cfg, parse_chapter_titles, resolve_campaign_map,
    strip_bsp_suffix,
};
pub use save::CampaignProgress;
pub use transition::{
    CampaignLink, ChangeLevel, MapFlow, forward_changelevel, forward_link, parse_map_flow,
};
