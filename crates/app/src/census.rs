//! Headless all-map census: loads every shipped map through the normal
//! scene/collision/prop/detail/entity/AI/interact/FX pipeline and reports
//! per-map entity coverage, NPC/weapon/pickup counts, missing assets and
//! load errors. Used by the `--census` CLI mode and HL2_DIR-gated tests.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use engine_assets::AssetDb;
use engine_campaign::{
    CampaignAudit, ClassHandling, EntityCensus, MapFlow, MapKind, census_entities, classify_class,
    discover_shipped_maps, load_campaign, parse_map_flow,
};
use engine_entities::EntitySystem;

/// Options for a census pass.
#[derive(Debug, Clone, Copy, Default)]
pub struct CensusOptions {
    /// Skip texture/material decoding (fast smoke mode; missing-material
    /// counts are 0 in this mode and decals are not spawned).
    pub no_textures: bool,
    pub no_particles: bool,
    pub no_sprites: bool,
}

/// One map's census row.
#[derive(Debug, Clone, Default)]
pub struct MapCensusRow {
    pub name: String,
    pub kind: &'static str,
    /// `"ok"`, `"empty_placeholder"` or `"error: ..."`.
    pub status: String,
    pub bytes: u64,
    pub bsp_version: Option<i32>,
    pub error: Option<String>,
    pub entities: usize,
    pub distinct_classes: usize,
    pub handled_entities: usize,
    pub unsupported_entities: usize,
    pub registered_entities: usize,
    pub story_entities: usize,
    pub npc_classes: BTreeMap<String, usize>,
    pub supported_npcs: usize,
    pub npc_total: usize,
    pub weapons: BTreeMap<String, usize>,
    pub pickups: BTreeMap<String, usize>,
    pub changelevels: usize,
    /// Campaign-chain fields derived from [`CampaignAudit`].
    pub campaign_chapter: String,
    pub campaign_chapter_ordinal: Option<usize>,
    pub campaign_start: bool,
    pub campaign_forward: String,
    pub campaign_missing_destinations: usize,
    pub campaign_missing_landmarks: usize,
    pub campaign_off_campaign: usize,
    pub campaign_player_start: bool,
    pub campaign_ending_marker: bool,
    /// Entity-referenced `.mdl` assets resolved vs missing.
    pub entity_model_refs: usize,
    pub entity_models_missing: usize,
    pub missing_models: Vec<String>,
    /// Entity-referenced scene/script files resolved vs missing.
    pub entity_script_refs: usize,
    pub entity_scripts_missing: usize,
    pub missing_scripts: Vec<String>,
    pub unsupported: BTreeMap<String, usize>,
    pub unsupported_npcs: BTreeMap<String, usize>,
    pub triangles: usize,
    pub chunks: usize,
    pub prop_spawned: usize,
    pub prop_missing: usize,
    pub prop_triangles: usize,
    pub prop_dynamic_entities: usize,
    pub prop_dynamic_spawned: usize,
    pub prop_dynamic_missing: usize,
    pub detail_model_spawned: usize,
    pub detail_model_records: usize,
    pub detail_model_missing: usize,
    pub infodecals_spawned: usize,
    pub infodecals_missing: usize,
    pub infodecals_records: usize,
    pub materials_resolved: usize,
    pub materials_missing: usize,
    pub textures: usize,
    pub textured_chunks: usize,
    pub missing_materials: Vec<String>,
}

impl MapCensusRow {
    /// One key=value line (greppable, stable order).
    pub fn line(&self) -> String {
        format!(
            "map={} kind={} status=\"{}\" bsp={} bytes={} entities={} classes={} handled={} unsupported={} registered={} story={} \
             npc_classes={} npc_supported={} npc_runtime={} weapons={} pickups={} changelevels={} \
             campaign_chapter={} campaign_chapter_ord={} campaign_start={} campaign_forward={} \
             campaign_missing_dest={} campaign_missing_landmark={} campaign_off_campaign={} \
             campaign_player_start={} campaign_ending={} \
             triangles={} chunks={} props={}/{} prop_tris={} prop_dynamic={}/{}/{} \
             detail_models={}/{}/{} infodecals={}/{}/{} materials={}/{} textures={} textured_chunks={} \
             models={}/{} scripts={}/{} \
             unsupported_classes=[{}] missing_materials=[{}] missing_models=[{}] missing_scripts=[{}]",
            self.name,
            self.kind,
            self.status,
            self.bsp_version
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.bytes,
            self.entities,
            self.distinct_classes,
            self.handled_entities,
            self.unsupported_entities,
            self.registered_entities,
            self.story_entities,
            format_counts(&self.npc_classes),
            self.supported_npcs,
            self.npc_total,
            format_counts(&self.weapons),
            format_counts(&self.pickups),
            self.changelevels,
            if self.campaign_chapter.is_empty() {
                "-"
            } else {
                self.campaign_chapter.as_str()
            },
            self.campaign_chapter_ordinal
                .map(|v| v.to_string())
                .unwrap_or_else(|| "-".to_string()),
            self.campaign_start,
            if self.campaign_forward.is_empty() {
                "-"
            } else {
                self.campaign_forward.as_str()
            },
            self.campaign_missing_destinations,
            self.campaign_missing_landmarks,
            self.campaign_off_campaign,
            self.campaign_player_start,
            self.campaign_ending_marker,
            self.triangles,
            self.chunks,
            self.prop_spawned,
            self.prop_missing,
            self.prop_triangles,
            self.prop_dynamic_spawned,
            self.prop_dynamic_entities,
            self.prop_dynamic_missing,
            self.detail_model_spawned,
            self.detail_model_records,
            self.detail_model_missing,
            self.infodecals_spawned,
            self.infodecals_records,
            self.infodecals_missing,
            self.materials_resolved,
            self.materials_missing,
            self.textures,
            self.textured_chunks,
            self.entity_model_refs,
            self.entity_models_missing,
            self.entity_script_refs,
            self.entity_scripts_missing,
            format_counts(&self.unsupported),
            self.missing_materials.join(", "),
            self.missing_models.join(", "),
            self.missing_scripts.join(", "),
        )
    }
}

fn format_counts(map: &BTreeMap<String, usize>) -> String {
    map.iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Full census report across all discovered maps.
#[derive(Debug, Clone, Default)]
pub struct CensusReport {
    pub rows: Vec<MapCensusRow>,
    /// Aggregate text lines (printed / written first).
    pub summary: Vec<String>,
    /// Aggregate class coverage across all loaded maps.
    pub class_totals: BTreeMap<String, usize>,
    pub unsupported_totals: BTreeMap<String, usize>,
    pub npc_totals: BTreeMap<String, usize>,
    pub weapon_totals: BTreeMap<String, usize>,
    pub pickup_totals: BTreeMap<String, usize>,
    pub missing_material_totals: BTreeMap<String, usize>,
    pub missing_model_totals: BTreeMap<String, usize>,
    pub missing_script_totals: BTreeMap<String, usize>,
    pub campaign_audit: CampaignAudit,
    pub loaded_ok: usize,
    pub empty_placeholders: usize,
    pub errors: usize,
}

impl CensusReport {
    /// Render the summary + one `MAP ...` line per map plus per-map
    /// unsupported/NPC/weapon details.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for line in &self.summary {
            out.push_str(line);
            out.push('\n');
        }
        out.push('\n');
        for row in &self.rows {
            out.push_str(&row.line());
            out.push('\n');
            if let Some(err) = &row.error {
                out.push_str(&format!("  error: {}\n", err.replace('\n', " ")));
            }
            if !row.npc_classes.is_empty() {
                out.push_str(&format!(
                    "  npc_classes: {}\n",
                    format_counts(&row.npc_classes)
                ));
            }
            if !row.unsupported_npcs.is_empty() {
                out.push_str(&format!(
                    "  unsupported_npcs: {}\n",
                    format_counts(&row.unsupported_npcs)
                ));
            }
            if !row.weapons.is_empty() {
                out.push_str(&format!("  weapons: {}\n", format_counts(&row.weapons)));
            }
            if !row.pickups.is_empty() {
                out.push_str(&format!("  pickups: {}\n", format_counts(&row.pickups)));
            }
            if !row.unsupported.is_empty() {
                out.push_str(&format!(
                    "  unsupported: {}\n",
                    format_counts(&row.unsupported)
                ));
            }
        }
        out
    }
}

fn map_kind_label(kind: MapKind) -> &'static str {
    match kind {
        MapKind::Campaign => "campaign",
        MapKind::Background => "background",
        MapKind::Extra => "extra",
        MapKind::EmptyPlaceholder => "empty",
    }
}

fn top_counts(map: &BTreeMap<String, usize>, limit: usize) -> String {
    let mut items: Vec<(&String, &usize)> = map.iter().collect();
    items.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
    items
        .into_iter()
        .take(limit)
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn normalize_asset_path(value: &str) -> String {
    value
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

/// Collect `.mdl` model paths and scene/script file paths referenced by
/// entity keyvalues (e.g. `model`, `SceneFile`, `rulescript`,
/// `vehiclescript`).
fn collect_entity_asset_refs(
    system: &EntitySystem,
    models: &mut BTreeSet<String>,
    scripts: &mut BTreeSet<String>,
) {
    for entity in system.entities() {
        for (_, value) in &entity.keyvalues.entries {
            let Some(text) = value.as_str() else {
                continue;
            };
            let lower = normalize_asset_path(text);
            if lower.is_empty() {
                continue;
            }
            if lower.ends_with(".mdl") {
                models.insert(lower);
            } else if lower.ends_with(".vcd")
                || (lower.starts_with("scripts/")
                    && (lower.ends_with(".txt") || lower.ends_with(".nut")))
            {
                scripts.insert(lower);
            }
        }
    }
}

fn asset_available(db: &AssetDb, cache: &mut BTreeMap<String, bool>, path: &str) -> bool {
    if let Some(available) = cache.get(path) {
        return *available;
    }
    let available = db.read(path).is_ok();
    cache.insert(path.to_string(), available);
    available
}

/// Run the census over every shipped `.bsp` under `content_root/hl2/maps`.
pub fn run_census(content_root: &Path, options: &CensusOptions) -> CensusReport {
    let mut report = CensusReport::default();
    let maps = discover_shipped_maps(content_root);
    let campaign = load_campaign(content_root);
    let asset_db = AssetDb::open(content_root).ok();
    let mut model_cache: BTreeMap<String, bool> = BTreeMap::new();
    let mut script_cache: BTreeMap<String, bool> = BTreeMap::new();
    let mut flows: BTreeMap<String, MapFlow> = BTreeMap::new();
    let mut total_model_refs = 0usize;
    let mut total_models_missing = 0usize;
    let mut total_script_refs = 0usize;
    let mut total_scripts_missing = 0usize;
    let mut total_entities = 0usize;
    let mut total_handled = 0usize;
    let mut total_unsupported = 0usize;
    let mut total_triangles = 0usize;
    let mut total_prop_spawned = 0usize;
    let mut total_prop_missing = 0usize;
    let mut total_prop_dynamic = 0usize;
    let mut total_detail_spawned = 0usize;
    let mut total_detail_missing = 0usize;
    let mut total_infodecals_spawned = 0usize;
    let mut total_infodecals_missing = 0usize;
    let mut total_materials_resolved = 0usize;
    let mut total_materials_missing = 0usize;
    let mut total_textures = 0usize;
    let mut total_changelevels = 0usize;
    let mut total_supported_npcs = 0usize;
    let mut total_npc_runtime = 0usize;
    let mut kind_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for entry in &maps {
        let kind = map_kind_label(entry.kind);
        *kind_counts.entry(kind).or_insert(0) += 1;
        let mut row = MapCensusRow {
            name: entry.name.clone(),
            kind,
            bytes: entry.bytes,
            bsp_version: entry.bsp_version,
            ..MapCensusRow::default()
        };
        if entry.bytes == 0 {
            row.status = "empty_placeholder".to_string();
            report.empty_placeholders += 1;
            report.rows.push(row);
            continue;
        }
        match crate::load_map_with_entities(
            &entry.path,
            Some(content_root),
            options.no_textures,
            false,
            false,
            options.no_particles,
            options.no_sprites,
            false,
            true,
            false,
            false,
        ) {
            Ok(loaded) => {
                row.status = "ok".to_string();
                report.loaded_ok += 1;
                row.triangles = loaded.scene.triangle_count();
                row.chunks = loaded.scene.chunks.len();
                row.prop_spawned = loaded.prop_stats.spawned;
                row.prop_missing = loaded.prop_stats.missing;
                row.prop_triangles = loaded.prop_stats.triangles;
                row.prop_dynamic_entities = loaded.detail_report.prop_dynamic_entities;
                row.prop_dynamic_spawned = loaded.detail_report.prop_dynamic_spawned;
                row.prop_dynamic_missing = loaded.detail_report.prop_dynamic_missing;
                row.detail_model_spawned = loaded.detail_report.detail_models_spawned;
                row.detail_model_records = loaded.detail_report.detail_models_records;
                row.detail_model_missing = loaded.detail_report.detail_models_missing;
                row.infodecals_spawned = loaded.detail_report.infodecals_spawned;
                row.infodecals_records = loaded.detail_report.infodecals_records;
                row.infodecals_missing = loaded.detail_report.infodecals_missing;
                row.materials_resolved = loaded.material_stats.resolved;
                row.materials_missing = loaded.material_stats.missing;
                row.textures = loaded.material_stats.textures;
                row.textured_chunks = loaded.material_stats.textured_chunks;
                row.missing_materials = loaded.material_stats.missing_names.clone();
                for name in &loaded.material_stats.missing_names {
                    *report
                        .missing_material_totals
                        .entry(name.clone())
                        .or_insert(0) += 1;
                }
                if let Ok(flow) = parse_map_flow(&loaded.bytes) {
                    flows.insert(entry.name.to_ascii_lowercase(), flow);
                }
                if let Some(gameplay) = &loaded.gameplay {
                    row.npc_total = gameplay.snapshot().npc_total;
                }
                let fallback_system = if loaded.gameplay.is_none() {
                    EntitySystem::from_map_bytes(&loaded.bytes).ok()
                } else {
                    None
                };
                let system_ref = loaded
                    .gameplay
                    .as_ref()
                    .map(|gameplay| gameplay.entities())
                    .or(fallback_system.as_ref());
                let census: EntityCensus = system_ref.map(census_entities).unwrap_or_default();
                let mut model_refs = BTreeSet::new();
                let mut script_refs = BTreeSet::new();
                if let Some(system) = system_ref {
                    collect_entity_asset_refs(system, &mut model_refs, &mut script_refs);
                }
                row.entity_model_refs = model_refs.len();
                row.entity_script_refs = script_refs.len();
                if let Some(db) = &asset_db {
                    row.missing_models = model_refs
                        .iter()
                        .filter(|path| !asset_available(db, &mut model_cache, path))
                        .cloned()
                        .collect();
                    row.missing_scripts = script_refs
                        .iter()
                        .filter(|path| !asset_available(db, &mut script_cache, path))
                        .cloned()
                        .collect();
                    row.entity_models_missing = row.missing_models.len();
                    row.entity_scripts_missing = row.missing_scripts.len();
                    for name in &row.missing_models {
                        *report.missing_model_totals.entry(name.clone()).or_insert(0) += 1;
                    }
                    for name in &row.missing_scripts {
                        *report
                            .missing_script_totals
                            .entry(name.clone())
                            .or_insert(0) += 1;
                    }
                }
                total_model_refs += row.entity_model_refs;
                total_models_missing += row.entity_models_missing;
                total_script_refs += row.entity_script_refs;
                total_scripts_missing += row.entity_scripts_missing;
                row.entities = census.total_entities;
                row.distinct_classes = census.class_counts.len();
                row.handled_entities = census.handled_entities;
                row.unsupported_entities = census.unsupported_entities;
                row.registered_entities = census.registered_runtime.values().sum();
                row.story_entities = census.story_runtime.values().sum();
                row.npc_classes = census.npc_classes.clone();
                row.supported_npcs = census.supported_npcs;
                row.weapons = census.weapons.clone();
                row.pickups = census.pickups.clone();
                row.changelevels = census.changelevels;
                row.unsupported = census.unsupported.clone();
                row.unsupported_npcs = census.unsupported_npcs.clone();
                // Aggregate coverage/class totals.
                for (class, count) in &census.class_counts {
                    *report.class_totals.entry(class.clone()).or_insert(0) += count;
                }
                for (class, count) in &census.unsupported {
                    *report.unsupported_totals.entry(class.clone()).or_insert(0) += count;
                }
                for (class, count) in &census.unsupported_npcs {
                    *report.unsupported_totals.entry(class.clone()).or_insert(0) += count;
                }
                for (class, count) in &census.npc_classes {
                    *report.npc_totals.entry(class.clone()).or_insert(0) += count;
                }
                for (class, count) in &census.weapons {
                    *report.weapon_totals.entry(class.clone()).or_insert(0) += count;
                }
                for (class, count) in &census.pickups {
                    *report.pickup_totals.entry(class.clone()).or_insert(0) += count;
                }
                total_entities += row.entities;
                total_handled += row.handled_entities;
                total_unsupported += row.unsupported_entities;
                total_triangles += row.triangles;
                total_prop_spawned += row.prop_spawned;
                total_prop_missing += row.prop_missing;
                total_prop_dynamic += row.prop_dynamic_spawned;
                total_detail_spawned += row.detail_model_spawned;
                total_detail_missing += row.detail_model_missing;
                total_infodecals_spawned += row.infodecals_spawned;
                total_infodecals_missing += row.infodecals_missing;
                total_materials_resolved += row.materials_resolved;
                total_materials_missing += row.materials_missing;
                total_textures += row.textures;
                total_changelevels += row.changelevels;
                total_supported_npcs += row.supported_npcs;
                total_npc_runtime += row.npc_total;
                eprintln!(
                    "census: {} ok ({} tris, {} entities, {} unsupported, {} materials missing)",
                    row.name,
                    row.triangles,
                    row.entities,
                    row.unsupported_entities,
                    row.materials_missing
                );
            }
            Err(e) => {
                let message = format!("{e:#}");
                row.status = "error".to_string();
                row.error = Some(message.clone());
                report.errors += 1;
                eprintln!("census: {} ERROR: {message}", row.name);
            }
        }
        report.rows.push(row);
    }

    report.campaign_audit = CampaignAudit::analyze(&campaign, &flows, &maps);
    for row in &mut report.rows {
        let Some(info) = report
            .campaign_audit
            .per_map
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(&row.name))
            .map(|(_, info)| info)
        else {
            continue;
        };
        row.campaign_chapter = info.chapter_id.clone();
        row.campaign_chapter_ordinal = info.chapter_ordinal;
        row.campaign_start = info.is_chapter_start;
        row.campaign_forward = info.forward_target.clone().unwrap_or_default();
        row.campaign_missing_destinations = info.missing_destinations;
        row.campaign_missing_landmarks = info.missing_landmarks;
        row.campaign_off_campaign = info.off_campaign_targets;
        row.campaign_player_start = info.has_player_start;
        row.campaign_ending_marker = info.ending_marker;
    }

    let distinct_classes = report.class_totals.len();
    let mut category_totals: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut handled_class_count = 0usize;
    for (class, count) in &report.class_totals {
        let handling = classify_class(class);
        *category_totals.entry(handling.label()).or_insert(0) += count;
        if handling.is_handled() {
            handled_class_count += 1;
        }
    }
    let kinds = kind_counts
        .iter()
        .map(|(k, v)| format!("{k}:{v}"))
        .collect::<Vec<_>>()
        .join(", ");
    let registered_entities: usize = report
        .class_totals
        .iter()
        .filter(|(c, _)| classify_class(c) == ClassHandling::RegisteredRuntime)
        .map(|(_, n)| *n)
        .sum();
    let story_entities: usize = report
        .class_totals
        .iter()
        .filter(|(c, _)| classify_class(c) == ClassHandling::StoryRuntime)
        .map(|(_, n)| *n)
        .sum();
    let mut summary = vec![format!(
        "maps: total={} ok={} errors={} empty_placeholders={} ({kinds})",
        report.rows.len(),
        report.loaded_ok,
        report.errors,
        report.empty_placeholders
    )];
    summary.extend(report.campaign_audit.summary_lines());
    summary.extend([
        format!(
            "entities: total={total_entities} handled={total_handled} unsupported={total_unsupported} distinct_classes={distinct_classes} handled_classes={handled_class_count} registered_entities={registered_entities} story_entities={story_entities}"
        ),
        format!(
            "classes_by_category: {}",
            category_totals
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        format!(
            "npcs: total={total_npc_runtime} supported={total_supported_npcs} classes=[{}]",
            top_counts(&report.npc_totals, 30)
        ),
        format!(
            "weapons: classes=[{}]",
            top_counts(&report.weapon_totals, 30)
        ),
        format!(
            "pickups: classes=[{}]",
            top_counts(&report.pickup_totals, 30)
        ),
        format!(
            "unsupported classes (top 40): {}",
            top_counts(&report.unsupported_totals, 40)
        ),
        format!(
            "entity_assets: models_referenced={total_model_refs} models_missing={total_models_missing} \
             scripts_referenced={total_script_refs} scripts_missing={total_scripts_missing}"
        ),
        format!(
            "totals: triangles={total_triangles} props={total_prop_spawned} prop_missing={total_prop_missing} \
             prop_dynamic={total_prop_dynamic} detail_models={total_detail_spawned} detail_missing={total_detail_missing} \
             infodecals={total_infodecals_spawned} infodecals_missing={total_infodecals_missing} changelevels={total_changelevels} \
             materials_resolved={total_materials_resolved} materials_missing={total_materials_missing} textures={total_textures}"
        ),
        format!(
            "missing materials (top 40): {}",
            top_counts(&report.missing_material_totals, 40)
        ),
        format!(
            "missing models (top 40): {}",
            top_counts(&report.missing_model_totals, 40)
        ),
        format!(
            "missing scripts (top 40): {}",
            top_counts(&report.missing_script_totals, 40)
        ),
    ]);
    report.summary = summary;
    report
}

/// Write a census report's text to `path`.
pub fn write_report(report: &CensusReport, path: &Path) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, report.to_text())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_line_contains_coverage_and_asset_fields() {
        let mut row = MapCensusRow {
            name: "d1_trainstation_01".into(),
            kind: "campaign",
            status: "ok".into(),
            bsp_version: Some(20),
            bytes: 1234,
            entities: 10,
            distinct_classes: 5,
            handled_entities: 9,
            unsupported_entities: 1,
            registered_entities: 2,
            story_entities: 3,
            npc_classes: [("npc_zombie".to_string(), 1)].into_iter().collect(),
            supported_npcs: 1,
            npc_total: 1,
            weapons: [("weapon_ar2".to_string(), 1)].into_iter().collect(),
            pickups: [("weapon_pistol".to_string(), 1)].into_iter().collect(),
            changelevels: 1,
            campaign_chapter: "1".into(),
            campaign_chapter_ordinal: Some(1),
            campaign_start: true,
            campaign_forward: "d1_trainstation_02".into(),
            campaign_missing_destinations: 0,
            campaign_missing_landmarks: 1,
            campaign_off_campaign: 0,
            campaign_player_start: true,
            campaign_ending_marker: false,
            entity_model_refs: 4,
            entity_models_missing: 1,
            missing_models: vec!["models/missing.mdl".into()],
            entity_script_refs: 2,
            entity_scripts_missing: 1,
            missing_scripts: vec!["scenes/missing.vcd".into()],
            unsupported: [("func_tracktrain".to_string(), 1)].into_iter().collect(),
            triangles: 100,
            chunks: 5,
            prop_spawned: 3,
            prop_missing: 0,
            prop_triangles: 12,
            materials_resolved: 8,
            materials_missing: 1,
            textures: 8,
            textured_chunks: 4,
            missing_materials: vec!["props/missing".into()],
            ..Default::default()
        };
        let line = row.line();
        for needle in [
            "map=d1_trainstation_01",
            "kind=campaign",
            "status=\"ok\"",
            "entities=10",
            "handled=9",
            "unsupported=1",
            "npc_classes=npc_zombie:1",
            "weapons=weapon_ar2:1",
            "pickups=weapon_pistol:1",
            "changelevels=1",
            "story=3",
            "campaign_chapter=1",
            "campaign_start=true",
            "campaign_forward=d1_trainstation_02",
            "campaign_missing_landmark=1",
            "campaign_player_start=true",
            "models=4/1",
            "scripts=2/1",
            "materials=8/1",
            "unsupported_classes=[func_tracktrain:1]",
            "missing_materials=[props/missing]",
            "missing_models=[models/missing.mdl]",
            "missing_scripts=[scenes/missing.vcd]",
        ] {
            assert!(line.contains(needle), "missing `{needle}` in {line}");
        }
        row.status = "error".into();
        row.error = Some("boom".into());
        assert!(row.line().contains("status=\"error\""));
    }

    #[test]
    fn entity_asset_refs_collect_models_and_scripts() {
        let system = EntitySystem::from_entity_lump_text(
            r#"
            { "classname" "prop_dynamic" "model" "models\\props\\crate.mdl" }
            { "classname" "prop_physics" "model" "*1" }
            { "classname" "logic_choreographed_scene" "SceneFile" "scenes/test/line.vcd" }
            { "classname" "env_speaker" "rulescript" "scripts/talker/nags.txt" }
            { "classname" "logic_choreographed_scene" "SceneFile" "scenes/test/line2.vcd" }
            "#,
        )
        .expect("entities");
        let mut models = BTreeSet::new();
        let mut scripts = BTreeSet::new();
        collect_entity_asset_refs(&system, &mut models, &mut scripts);
        assert_eq!(
            models.into_iter().collect::<Vec<_>>(),
            vec!["models/props/crate.mdl".to_string()]
        );
        assert_eq!(
            scripts.into_iter().collect::<Vec<_>>(),
            vec![
                "scenes/test/line.vcd".to_string(),
                "scenes/test/line2.vcd".to_string(),
                "scripts/talker/nags.txt".to_string()
            ]
        );
    }
}
