//! Map ladder entity parsing (`func_useableladder`, `func_ladderendpoint`,
//! `func_ladder` brush volumes and `info_ladder_dismount` nodes).
//!
//! Source HL2 single-player maps describe climbable ladders as invisible
//! point entities:
//!
//! - `func_useableladder` with `point0` / `point1` mount positions (world
//!   Hammer units; the endpoint with the higher Z is the top). `StartDisabled`
//!   disables it; spawnflag `1` (`SF_LADDER_DONTGETON`) marks an automount-only
//!   fake ladder.
//! - Paired `func_ladderendpoint` entities (`target` names the other endpoint's
//!   `targetname`); `CFuncLadderEndPoint::Validate` turns each pair into a
//!   `func_useableladder` at level start. Some maps (e.g. trainstation_01)
//!   contain only endpoint pairs.
//! - `func_ladder` brush entities (`model "*N"`): the legacy climbable brush
//!   volume; parsed from the model's AABB into a vertical segment plus
//!   [`Ladder::volume_bounds`].
//! - `info_ladder_dismount` nodes within Source's 100 u search radius of the
//!   ladder line (`CFuncLadder::SearchForDismountPoints`), optionally
//!   restricted by a `target` key naming the ladder.
//!
//! Ladders are level data, not player-solid collision: the brush parser
//! excludes ladder contents, and [`crate::CollisionWorld`] stores the parsed
//! [`Ladder`] list for [`engine_core::collision::CollisionQuery::ladders`].

use std::collections::HashMap;

use asset_bsp::{BspFile, DModel, EntityEntry};
use engine_core::collision::Ladder;
use glam::Vec3;

/// Default lateral half-width for point ladders (Source usable ladders are a
/// line segment with a 32 u mount tolerance; 24 u gives comfortable A/D
/// sliding without letting the player drift far from the climb axis).
pub const LADDER_DEFAULT_HALF_WIDTH: f32 = 24.0;
/// Source `CFuncLadder::SearchForDismountPoints` radius (Hammer units).
pub const LADDER_DISMOUNT_RADIUS: f32 = 100.0;

fn parse_vec3(text: &str) -> Option<Vec3> {
    let mut it = text.split_whitespace();
    let x: f32 = it.next()?.trim().parse().ok()?;
    let y: f32 = it.next()?.trim().parse().ok()?;
    let z: f32 = it.next()?.trim().parse().ok()?;
    let v = Vec3::new(x, y, z);
    v.is_finite().then_some(v)
}

fn key_bool(entry: &EntityEntry, key: &str) -> bool {
    match entry.fields.get_bool(key) {
        Some(value) => value,
        None => entry.fields.get_i64(key).unwrap_or(0) != 0,
    }
}

/// Source `CFuncLadder::SetEndPoints`: orders the endpoints so `bottom.z <=
/// top.z` (non-vertical ladders keep their authored order when Z matches).
fn order_endpoints(p0: Vec3, p1: Vec3) -> (Vec3, Vec3) {
    if p0.z <= p1.z { (p0, p1) } else { (p1, p0) }
}

fn make_point_ladder(
    id: u32,
    name: String,
    p0: Vec3,
    p1: Vec3,
    spawn_flags: u32,
    start_disabled: bool,
    surface: Option<String>,
) -> Option<Ladder> {
    let (bottom, top) = order_endpoints(p0, p1);
    if (top - bottom).length() <= 1e-3 {
        return None;
    }
    Some(Ladder {
        id,
        name,
        bottom,
        top,
        half_width: LADDER_DEFAULT_HALF_WIDTH,
        disabled: start_disabled,
        fake: spawn_flags & 1 != 0,
        surface,
        dismounts: Vec::new(),
        volume_bounds: None,
    })
}

fn parse_point_fields(entry: &EntityEntry) -> Option<(Vec3, Vec3)> {
    let p0 = entry
        .get_str("point0")
        .and_then(parse_vec3)
        .or_else(|| entry.get_str("point1").and_then(parse_vec3))?;
    let p1 = entry
        .get_str("point1")
        .and_then(parse_vec3)
        .or_else(|| entry.get_str("point0").and_then(parse_vec3))?;
    // Require both explicit endpoints for usable ladders; point0-only data
    // would collapse to a zero-length ladder and be skipped.
    if entry.get_str("point0").is_none() || entry.get_str("point1").is_none() {
        return None;
    }
    Some((p0, p1))
}

fn parse_surface(entry: &EntityEntry) -> Option<String> {
    entry
        .get_str("ladderSurfaceProperties")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_brush_ladder(
    id: u32,
    name: String,
    entry: &EntityEntry,
    models: &[DModel],
) -> Option<Ladder> {
    let model = entry.get_str("model")?.trim();
    let index = model.strip_prefix('*')?.trim().parse::<usize>().ok()?;
    if index == 0 {
        return None;
    }
    let dmodel = models.get(index)?;
    let local_mins = Vec3::from_array(dmodel.mins);
    let local_maxs = Vec3::from_array(dmodel.maxs);
    if !local_mins.is_finite() || !local_maxs.is_finite() {
        return None;
    }
    let local_mins = local_mins.min(local_maxs);
    let local_maxs = local_maxs.max(local_mins);
    let origin = entry.origin().map(Vec3::from_array).unwrap_or(Vec3::ZERO);
    if !origin.is_finite() {
        return None;
    }
    let angles = entry.angles().unwrap_or([0.0, 0.0, 0.0]);
    let angles = if angles.iter().all(|a| a.is_finite()) {
        angles
    } else {
        [0.0, 0.0, 0.0]
    };
    let rot = crate::transform::entity_rotation(angles);
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    for bits in 0..8u32 {
        let corner = Vec3::new(
            if bits & 1 != 0 {
                local_maxs.x
            } else {
                local_mins.x
            },
            if bits & 2 != 0 {
                local_maxs.y
            } else {
                local_mins.y
            },
            if bits & 4 != 0 {
                local_maxs.z
            } else {
                local_mins.z
            },
        );
        let world = rot * corner + origin;
        mins = mins.min(world);
        maxs = maxs.max(world);
    }
    if !mins.is_finite() || !maxs.is_finite() {
        return None;
    }
    let size = maxs - mins;
    if size.z <= 1e-3 {
        return None;
    }
    let centre = (mins + maxs) * 0.5;
    let half_width = (size.x.max(size.y) * 0.5).max(4.0);
    Some(Ladder {
        id,
        name,
        bottom: Vec3::new(centre.x, centre.y, mins.z),
        top: Vec3::new(centre.x, centre.y, maxs.z),
        half_width,
        disabled: key_bool(entry, "StartDisabled"),
        fake: {
            let flags = entry.fields.get_i64("spawnflags").unwrap_or(0);
            flags > 0 && (flags as u64) & 1 != 0
        },
        surface: parse_surface(entry),
        dismounts: Vec::new(),
        volume_bounds: Some((mins, maxs)),
    })
}

/// Parse ladders and their dismount nodes from raw BSP entity entries.
///
/// Deterministic: output is sorted by entity index (`id`) and dismount lists
/// follow entity-lump order. Malformed entities are skipped silently.
pub fn parse_ladders(entities: &[EntityEntry], models: &[DModel]) -> Vec<Ladder> {
    let mut ladders: Vec<Ladder> = Vec::new();
    // Endpoint pairing uses targetname -> entity index.
    let mut endpoint_by_name: HashMap<String, usize> = HashMap::new();
    for (index, entry) in entities.iter().enumerate() {
        let class = entry
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default();
        if class == "func_ladderendpoint" {
            if let Some(name) = entry.targetname().map(str::trim).filter(|s| !s.is_empty()) {
                endpoint_by_name
                    .entry(name.to_ascii_lowercase())
                    .or_insert(index);
            }
        }
    }
    let mut used_endpoints: Vec<bool> = vec![false; entities.len()];
    for (index, entry) in entities.iter().enumerate() {
        let class = entry
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default();
        match class.as_str() {
            "func_useableladder" => {
                let Some((p0, p1)) = parse_point_fields(entry) else {
                    continue;
                };
                let name = entry.targetname().unwrap_or("").trim().to_string();
                let disabled = key_bool(entry, "StartDisabled");
                let surface = parse_surface(entry);
                let spawn_flags = entry.fields.get_i64("spawnflags").unwrap_or(0).max(0) as u32;
                if let Some(ladder) =
                    make_point_ladder(index as u32, name, p0, p1, spawn_flags, disabled, surface)
                {
                    ladders.push(ladder);
                }
            }
            "func_ladder" => {
                let name = entry.targetname().unwrap_or("").trim().to_string();
                if entry.get_str("point0").is_some() && entry.get_str("point1").is_some() {
                    if let Some((p0, p1)) = parse_point_fields(entry) {
                        let disabled = key_bool(entry, "StartDisabled");
                        let surface = parse_surface(entry);
                        let spawn_flags =
                            entry.fields.get_i64("spawnflags").unwrap_or(0).max(0) as u32;
                        if let Some(ladder) = make_point_ladder(
                            index as u32,
                            name.clone(),
                            p0,
                            p1,
                            spawn_flags,
                            disabled,
                            surface,
                        ) {
                            ladders.push(ladder);
                        }
                    }
                } else if let Some(ladder) = parse_brush_ladder(index as u32, name, entry, models) {
                    ladders.push(ladder);
                }
            }
            "func_ladderendpoint" => {
                if used_endpoints[index] {
                    continue;
                }
                let Some(target) = entry
                    .get_str("target")
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let Some(&other_index) = endpoint_by_name.get(&target.to_ascii_lowercase()) else {
                    continue;
                };
                if other_index == index || used_endpoints[other_index] {
                    continue;
                }
                let Some(p0) = entry.origin().map(Vec3::from_array) else {
                    continue;
                };
                let other = &entities[other_index];
                let Some(p1) = other.origin().map(Vec3::from_array) else {
                    continue;
                };
                if !p0.is_finite() || !p1.is_finite() {
                    continue;
                }
                used_endpoints[index] = true;
                used_endpoints[other_index] = true;
                let name = entry
                    .targetname()
                    .or_else(|| other.targetname())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                if let Some(ladder) = make_point_ladder(index as u32, name, p0, p1, 0, false, None)
                {
                    ladders.push(ladder);
                }
            }
            _ => {}
        }
    }
    ladders.sort_by_key(|ladder| ladder.id);

    // Collect dismount nodes with their optional ladder target filter.
    let mut dismounts: Vec<(Vec3, Option<String>)> = Vec::new();
    for entry in entities {
        let class = entry
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default();
        if class != "info_ladder_dismount" {
            continue;
        }
        let Some(origin) = entry.origin().and_then(|o| {
            let v = Vec3::from_array(o);
            v.is_finite().then_some(v)
        }) else {
            continue;
        };
        let target = entry
            .get_str("target")
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase());
        dismounts.push((origin, target));
    }
    for ladder in &mut ladders {
        for (origin, target) in &dismounts {
            if let Some(target) = target
                && !ladder.name.eq_ignore_ascii_case(target)
            {
                continue;
            }
            if ladder.distance_to(*origin) <= LADDER_DISMOUNT_RADIUS + 1e-3 {
                ladder.dismounts.push(*origin);
            }
        }
    }
    ladders
}

/// Parse ladders straight from BSP bytes (map-load diagnostic/test helper).
pub fn ladders_from_bytes(data: &[u8]) -> Result<Vec<Ladder>, asset_bsp::BspError> {
    let bsp = BspFile::parse(data)?;
    let entities = bsp.entities()?;
    let models = bsp.models()?;
    Ok(parse_ladders(&entities, models))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(block: &str) -> EntityEntry {
        // Parse one entity text block via asset-bsp's public entity helper.
        let wrapped = format!("{block}\n");
        let mut bytes = wrapped.into_bytes();
        while bytes.len() % 4 != 0 {
            bytes.push(b'\n');
        }
        let mut file = vec![0u8; asset_bsp::HEADER_SIZE + bytes.len()];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let base = 8 + asset_bsp::LUMP_ENTITIES * 16;
        file[base..base + 4].copy_from_slice(&(asset_bsp::HEADER_SIZE as i32).to_le_bytes());
        file[base + 4..base + 8].copy_from_slice(&(bytes.len() as i32).to_le_bytes());
        file[asset_bsp::HEADER_SIZE..].copy_from_slice(&bytes);
        let bsp = BspFile::parse(&file).expect("synthetic bsp");
        bsp.entities().expect("entities").remove(0)
    }

    #[test]
    fn parses_useable_ladder_dismounts_disabled_and_fake() {
        let entities = vec![
            entry(
                r#"{
"classname" "func_useableladder"
"targetname" "ladder_a"
"point0" "100 200 400"
"point1" "100 200 100"
"ladderSurfaceProperties" "metal_ladder"
}"#,
            ),
            entry(
                r#"{
"classname" "func_useableladder"
"point0" "0 0 200"
"point1" "0 0 0"
"StartDisabled" "1"
}"#,
            ),
            entry(
                r#"{
"classname" "func_useableladder"
"point0" "50 0 200"
"point1" "50 0 0"
"spawnflags" "1"
}"#,
            ),
            entry(
                r#"{
"classname" "info_ladder_dismount"
"origin" "104 200 404"
}"#,
            ),
            entry(
                r#"{
"classname" "info_ladder_dismount"
"origin" "130 200 104"
"target" "ladder_a"
}"#,
            ),
            entry(
                r#"{
"classname" "info_ladder_dismount"
"origin" "5000 5000 0"
}"#,
            ),
        ];
        let ladders = parse_ladders(&entities, &[]);
        assert_eq!(ladders.len(), 3);
        let a = &ladders[0];
        assert_eq!(a.id, 0);
        assert_eq!(a.name, "ladder_a");
        assert!((a.bottom - Vec3::new(100.0, 200.0, 100.0)).length() < 1e-5);
        assert!((a.top - Vec3::new(100.0, 200.0, 400.0)).length() < 1e-5);
        assert!(a.is_climbable());
        assert_eq!(a.surface.as_deref(), Some("metal_ladder"));
        assert_eq!(a.dismounts.len(), 2, "two dismount nodes within 100u");
        assert!(!ladders[1].is_climbable(), "StartDisabled=1");
        assert_eq!(ladders[1].id, 1);
        assert!(ladders[1].disabled);
        assert!(!ladders[2].is_climbable(), "spawnflags 1 = fake ladder");
        assert_eq!(ladders[2].id, 2);
        assert!(ladders[2].fake);
    }

    #[test]
    fn parses_ladder_endpoint_pairs_once_and_orders_endpoints() {
        let entities = vec![
            entry(
                r#"{
"classname" "func_ladderendpoint"
"targetname" "base"
"target" "top"
"origin" "10 20 0"
}"#,
            ),
            entry(
                r#"{
"classname" "func_ladderendpoint"
"targetname" "top"
"target" "base"
"origin" "10 20 250"
}"#,
            ),
            entry(
                r#"{
"classname" "func_ladderendpoint"
"targetname" "lonely"
"origin" "0 0 0"
}"#,
            ),
            entry(
                r#"{
"classname" "info_ladder_dismount"
"origin" "10 20 252"
}"#,
            ),
        ];
        let ladders = parse_ladders(&entities, &[]);
        assert_eq!(ladders.len(), 1);
        let ladder = &ladders[0];
        assert_eq!(ladder.id, 0);
        assert_eq!(ladder.name, "base");
        assert!((ladder.bottom - Vec3::new(10.0, 20.0, 0.0)).length() < 1e-5);
        assert!((ladder.top - Vec3::new(10.0, 20.0, 250.0)).length() < 1e-5);
        assert_eq!(ladder.dismounts.len(), 1);
        // Reversed endpoint orientation still orders bottom < top.
        let reversed = vec![entry(
            r#"{
"classname" "func_useableladder"
"point0" "0 0 300"
"point1" "0 0 40"
}"#,
        )];
        let ladders = parse_ladders(&reversed, &[]);
        assert!((ladders[0].bottom.z - 40.0).abs() < 1e-5);
        assert!((ladders[0].top.z - 300.0).abs() < 1e-5);
    }

    #[test]
    fn real_hl2_maps_parse_useable_endpoint_and_dismount_ladders() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping real map ladder parse test");
            return;
        };
        // (map, minimum climbable ladders, expect a paired func_ladderendpoint
        // ladder with no func_useableladder entity nearby on trainstation_01).
        let cases: [(&str, usize); 6] = [
            ("d2_coast_01", 1),
            ("d1_trainstation_02", 1),
            ("d1_canals_01", 2),
            ("d1_trainstation_01", 1),
            ("d2_coast_12", 1),
            ("d1_canals_03", 5),
        ];
        for (map, min_ladders) in cases {
            let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let ladders = ladders_from_bytes(&bytes).expect("parse ladders");
            let climbable: Vec<_> = ladders.iter().filter(|l| l.is_climbable()).collect();
            assert!(
                climbable.len() >= min_ladders,
                "{map}: expected >= {min_ladders} climbable ladders, got {climbable:?}"
            );
            let dismounts: usize = climbable.iter().map(|l| l.dismounts.len()).sum();
            assert!(dismounts > 0, "{map}: expected associated dismount nodes");
            for ladder in &climbable {
                assert!(
                    ladder.top.z > ladder.bottom.z,
                    "{map}: vertical ladder ordered"
                );
                assert!(ladder.length() > 10.0, "{map}: ladder length");
                assert!(
                    ladder.dismounts.len() <= 64,
                    "{map}: dismount association unexpectedly large"
                );
            }
        }
        // d2_coast_01 mixes one func_useableladder and one endpoint-pair
        // ladder (`ladder_1_base`/`ladder_1_top`).
        let path = root.join("hl2").join("maps").join("d2_coast_01.bsp");
        if let Ok(bytes) = std::fs::read(&path) {
            let ladders = ladders_from_bytes(&bytes).expect("parse ladders");
            assert!(
                ladders.len() >= 2,
                "coast_01 has endpoint-pair + func_useableladder ladders"
            );
            assert!(
                ladders.iter().any(|l| l.name == "ladder_1_base"),
                "endpoint pair named from func_ladderendpoint: {:?}",
                ladders.iter().map(|l| &l.name).collect::<Vec<_>>()
            );
            let long = ladders
                .iter()
                .find(|l| l.length() > 300.0)
                .expect("func_useableladder coast rock ladder");
            assert!(long.volume_bounds.is_none());
            assert!(long.dismounts.len() >= 4);
        }
    }

    #[test]
    fn parses_func_ladder_brush_volume_from_model_bounds() {
        let model = DModel {
            mins: [-12.0, -8.0, 0.0],
            maxs: [12.0, 8.0, 180.0],
            origin: [0.0; 3],
            headnode: -1,
            firstface: 0,
            numfaces: 0,
        };
        let empty_model = DModel {
            mins: [0.0; 3],
            maxs: [0.0; 3],
            origin: [0.0; 3],
            headnode: -1,
            firstface: 0,
            numfaces: 0,
        };
        let entities = vec![entry(
            r#"{
"classname" "func_ladder"
"model" "*1"
"origin" "200 300 50"
"angles" "0 90 0"
}"#,
        )];
        let ladders = parse_ladders(&entities, &[empty_model, model]);
        assert_eq!(ladders.len(), 1);
        let ladder = &ladders[0];
        assert!(ladder.is_climbable());
        assert!(ladder.volume_bounds.is_some());
        // Yaw 90 swaps local x/y: world centre (200,300), z 50..230.
        assert!((ladder.bottom.x - 200.0).abs() < 1e-4);
        assert!((ladder.bottom.y - 300.0).abs() < 1e-4);
        assert!((ladder.bottom.z - 50.0).abs() < 1e-4);
        assert!((ladder.top.z - 230.0).abs() < 1e-4);
        assert!((ladder.length() - 180.0).abs() < 1e-4);
    }
}
