//! Dynamic brush-entity model selection.
//!
//! The gameplay runtime simulates a small set of brush entities as movable
//! world objects: `func_tracktrain` cars and any brush descendants (train
//! doors), `func_door`/`func_door_rotating` doors (including their
//! parentname descendants), `func_physbox` props hinged by a `phys_hinge`,
//! and `func_brush` entities (whose visibility/solidity can toggle at
//! runtime). Their brush geometry must not be baked into the static
//! scene/collision at the spawn pose (it is rendered/collided dynamically
//! instead). This module reports the brush model indices belonging to those
//! entities so callers can pass them to the `*_excluding` scene/collision
//! builders and to [`crate::geometry::build_brush_model_meshes`].

use std::collections::HashSet;

use asset_bsp::BspFile;

use crate::WorldError;

fn parse_brush_model(model: &str) -> Option<usize> {
    let digits = model.trim().strip_prefix('*')?;
    let index = digits.trim().parse::<usize>().ok()?;
    (index > 0).then_some(index)
}

/// Compute the brush model indices (`model "*N"`) that belong to entities the
/// gameplay runtime animates dynamically:
///
/// * every `func_tracktrain` and all of its descendants through
///   `parentname` (e.g. train door brush models);
/// * every `func_door` / `func_door_rotating` brush model (doors are moved
///   and collided dynamically from their live entity transforms);
/// * every `func_physbox` referenced by a `phys_hinge` `attach1` (the
///   hinged turnstile), plus descendants;
/// * every `func_brush`, whose render/solid state follows its runtime
///   enable/disable/solidity state (StartDisabled brushes start hidden and
///   non-solid).
pub fn dynamic_brush_model_indices(bsp: &BspFile) -> HashSet<usize> {
    let Ok(entities) = bsp.entities() else {
        return HashSet::new();
    };
    if entities.is_empty() {
        return HashSet::new();
    }
    let classname = |index: usize| -> String {
        entities[index]
            .classname()
            .map(|c| c.trim().to_ascii_lowercase())
            .unwrap_or_default()
    };
    let targetname = |index: usize| -> String {
        entities[index]
            .targetname()
            .map(|n| n.trim().to_ascii_lowercase())
            .unwrap_or_default()
    };
    let key_lower = |index: usize, key: &str| -> String {
        entities[index]
            .get_str(key)
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default()
    };

    // Names of func_physbox entities attached to a phys_hinge.
    let mut hinged_physboxes: HashSet<String> = HashSet::new();
    for index in 0..entities.len() {
        if classname(index) != "phys_hinge" {
            continue;
        }
        let attach1 = key_lower(index, "attach1");
        if !attach1.is_empty() {
            hinged_physboxes.insert(attach1);
        }
    }

    let mut dynamic_entities: Vec<bool> = (0..entities.len())
        .map(|index| {
            let class = classname(index);
            if matches!(
                class.as_str(),
                "func_tracktrain" | "func_door" | "func_door_rotating"
            ) {
                return true;
            }
            if class == "func_physbox" {
                let name = targetname(index);
                if !name.is_empty() && hinged_physboxes.contains(&name) {
                    return true;
                }
            }
            if class == "func_brush" {
                return true;
            }
            false
        })
        .collect();

    // Propagate through parentname chains (fixed point; entity counts are
    // small and parent chains are shallow).
    for _ in 0..8 {
        let mut changed = false;
        for index in 0..entities.len() {
            if dynamic_entities[index] {
                continue;
            }
            let parent = key_lower(index, "parentname");
            if parent.is_empty() {
                continue;
            }
            let has_dynamic_parent = (0..entities.len())
                .any(|candidate| dynamic_entities[candidate] && targetname(candidate) == parent);
            if has_dynamic_parent {
                dynamic_entities[index] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut models = HashSet::new();
    for index in 0..entities.len() {
        if !dynamic_entities[index] {
            continue;
        }
        if let Some(model) = entities[index].get_str("model") {
            if let Some(model_index) = parse_brush_model(model) {
                models.insert(model_index);
            }
        }
    }
    models
}

/// Parse `data` and compute [`dynamic_brush_model_indices`].
pub fn dynamic_brush_model_indices_from_bytes(data: &[u8]) -> Result<HashSet<usize>, WorldError> {
    let bsp = BspFile::parse(data)?;
    Ok(dynamic_brush_model_indices(&bsp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::CollisionWorld;
    use engine_core::collision::{CollisionQuery, Hull};
    use glam::Vec3;

    fn load_map(map: &str) -> Option<Vec<u8>> {
        let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        if !path.is_file() {
            return None;
        }
        std::fs::read(&path).ok()
    }

    #[test]
    fn real_map_trainstation_01_dynamic_brush_models_are_excluded_and_extractable() {
        let Some(bytes) = load_map("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping dynamic brush exclusion test");
            return;
        };
        let skip = dynamic_brush_model_indices_from_bytes(&bytes).expect("classify");
        // Turnstile physbox (*61), train cars (*28/*69/*70), train door
        // panels/marker (*71/*72/*73), other tracktrains, functional doors
        // (*15 lockers, *51 gate, *93..*95 passable threshold doors) and all
        // func_brush models (*33 slate, *47 stairs, *77/*92/*162 blockers).
        for model in [
            61usize, 28, 69, 70, 71, 72, 73, 15, 16, 17, 18, 19, 20, 21, 22, 23, 51, 33, 47, 77,
            92, 93, 94, 95, 162,
        ] {
            assert!(
                skip.contains(&model),
                "dynamic model *{model} missing from {skip:?}"
            );
        }
        assert!(!skip.contains(&0) && !skip.contains(&1));

        // Static scene omits the dynamic brush models (no double render)...
        let (full_scene, full_stats) = crate::build_scene_with_stats(&bytes).expect("full scene");
        let (scene_without, stats_without) =
            crate::build_scene_with_stats_excluding(&bytes, &skip).expect("excluding scene");
        assert!(full_stats.triangles > stats_without.triangles);
        assert!(full_stats.brush_triangles > stats_without.brush_triangles);
        assert!(scene_without.chunks.len() <= full_scene.chunks.len());

        // ...and the local-space meshes are extractable for the dynamic pass.
        // (*73 is the tiny tool-textured door marker brush, so it legitimately
        // extracts to zero visible chunks.)
        for model in [61usize, 28] {
            let chunks = crate::build_brush_model_meshes(&bytes, model)
                .unwrap_or_else(|e| panic!("extract *{model}: {e}"));
            let triangles: usize = chunks.iter().map(|c| c.indices.len() / 3).sum();
            assert!(triangles > 0, "model *{model} should have triangles");
            for chunk in &chunks {
                assert!(!chunk.positions.is_empty());
                assert_eq!(chunk.positions.len(), chunk.normals.len());
                assert_eq!(chunk.positions.len(), chunk.uv.len());
                assert!(
                    chunk
                        .indices
                        .iter()
                        .all(|&i| (i as usize) < chunk.positions.len())
                );
                assert!(
                    chunk
                        .positions
                        .iter()
                        .all(|p| p.iter().all(|v| v.is_finite()))
                );
                if let Some(material) = chunk.material.as_deref() {
                    let lower = material.to_ascii_lowercase();
                    assert!(
                        !lower.starts_with("tools/") && !lower.starts_with("skybox/"),
                        "tool/sky faces must not be emitted: {material}"
                    );
                }
            }
        }

        // Collision world excludes the turnstile/hinge and train brushes.
        let full = CollisionWorld::from_bytes(&bytes).expect("full collision");
        let without =
            CollisionWorld::from_bytes_excluding(&bytes, &skip).expect("excluding collision");
        assert!(full.brush_count() > without.brush_count());
        // Concrete turnstile removal: sample the turnstile model's box
        // (*61 world origin -4086 -1452 12, bounds +-40/+-40/-43..72) for
        // solid interior points in the full world; none should remain solid
        // after exclusion (the spawned turnstile is collision-free/dynamic).
        let mut full_solid_points = 0usize;
        let mut excluded_solid_points = 0usize;
        for ix in -4..=4 {
            for iy in -4..=4 {
                for iz in 0..=9 {
                    let p = Vec3::new(
                        -4086.0 + ix as f32 * 8.0,
                        -1452.0 + iy as f32 * 8.0,
                        12.0 - 40.0 + iz as f32 * 10.0,
                    );
                    if full.sweep(Hull::POINT, p, p).startsolid {
                        full_solid_points += 1;
                    }
                    if without.sweep(Hull::POINT, p, p).startsolid {
                        excluded_solid_points += 1;
                    }
                }
            }
        }
        assert!(
            full_solid_points > 0,
            "setup: full collision should include solid turnstile brush geometry"
        );
        assert_eq!(
            excluded_solid_points, 0,
            "dynamic turnstile/static collision must be removed after exclusion"
        );
    }
}
