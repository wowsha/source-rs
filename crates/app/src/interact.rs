//! App-side bridge for interactable map entities (kept in its own module so
//! parallel branches merge cleanly):
//! - loads real MDL assets for props/pickups/stations/debris into the
//!   gameplay dynamic-model palette and appends live instances each frame;
//! - implements [`GameplayTargets`], forwarding weapon/explosion damage to
//!   NPCs, breakable props/crates/brushes and physics props;
//! - turns interact events into combat/vitals changes, HUD toasts/log lines;
//! - drives faded `trigger_changelevel` runtime map transitions with
//!   landmark/`trigger_transition` landing and [`CombatCarry`] transfer.
//!
//! `CombatCarry` is re-exported from `engine-combat` (`export_carry` /
//! `apply_carry`).

use std::collections::HashMap;

use engine_assets::AssetDb;
use engine_combat::{
    CombatTargets, DamageEvent, DamageResult, ProjectileKind, TargetHit, TargetId,
};
use engine_core::ids::EntityId;
use engine_entities::{Entity, EntitySystem, PLAYER_ENTITY};
use engine_interact::{DEBRIS_MODEL, InteractEvent, InteractWorld, StationKind};
use engine_render::{DynamicModel, DynamicModelInstance, DynamicModelMesh};
use glam::Vec3;

use crate::App;
use crate::gameplay::{self, Gameplay};
#[cfg(test)]
use engine_combat::CombatCarry;
#[cfg(test)]
use engine_interact::PickupKind;
#[cfg(test)]
use engine_world::CollisionWorld;

/// Fade-out time before the destination map loads.
pub const FADE_OUT_SECS: f32 = 0.25;
/// Fade-in time after the destination map loads.
pub const FADE_IN_SECS: f32 = 0.35;
/// `G` key prop push reach / impulse strength.
pub const PUSH_REACH: f32 = 220.0;
pub const PUSH_STRENGTH: f32 = 420.0;

/// Runtime interactable world plus dynamic-model asset indices.
pub struct InteractRuntime {
    world: InteractWorld,
    model_indices: HashMap<String, u32>,
}

impl InteractRuntime {
    /// Build the interactable world for `entities`, loading every required
    /// `.mdl` into `model_assets` (shared with NPC dynamic models) and
    /// logging a `[gameplay] interactables: ...` summary.
    pub fn new(
        entities: &EntitySystem,
        db: Option<&AssetDb>,
        model_assets: &mut Vec<DynamicModel>,
    ) -> Self {
        let mut required = engine_interact::required_models(entities);
        // Weapon drop pickups spawned by dying armed NPCs must have their
        // world models in the palette even when the map itself has none.
        for drop_model in [
            "models/weapons/w_pistol.mdl",
            "models/weapons/w_smg1.mdl",
            "models/weapons/w_shotgun.mdl",
            "models/weapons/w_crowbar.mdl",
        ] {
            if !required.iter().any(|p| p == drop_model) {
                required.push(drop_model.to_string());
            }
        }
        let mut model_indices: HashMap<String, u32> = HashMap::new();
        let mut bounds: HashMap<String, (Vec3, Vec3)> = HashMap::new();
        let mut real_models_loaded = 0usize;
        let mut placeholder_models_used = 0usize;
        // Parse/load all real interactable models in parallel first; insertion
        // into the shared palette below stays in `required` order so indices
        // remain deterministic.
        let mut loaded_models: Vec<Option<DynamicModel>> = match db {
            Some(db) => {
                let jobs: Vec<(usize, String)> = required
                    .iter()
                    .enumerate()
                    .filter(|(_, path)| path.as_str() != DEBRIS_MODEL)
                    .map(|(index, path)| (index, path.clone()))
                    .collect();
                let paths: Vec<String> = jobs.iter().map(|(_, path)| path.clone()).collect();
                let loaded = gameplay::build_real_models_parallel(db, &paths);
                let mut out: Vec<Option<DynamicModel>> =
                    (0..required.len()).map(|_| None).collect();
                for ((index, _), model) in jobs.into_iter().zip(loaded) {
                    if let Some(slot) = out.get_mut(index) {
                        *slot = model;
                    }
                }
                out
            }
            None => (0..required.len()).map(|_| None).collect(),
        };
        for (path_index, path) in required.iter().enumerate() {
            let index = model_assets.len() as u32;
            if path == DEBRIS_MODEL {
                let mins = Vec3::splat(-0.5);
                let maxs = Vec3::splat(0.5);
                model_assets.push(placeholder_model_for(path, mins, maxs, [0.55, 0.38, 0.22]));
                model_indices.insert(path.clone(), index);
                bounds.insert(path.clone(), (mins, maxs));
                continue;
            }
            let real = loaded_models.get_mut(path_index).and_then(Option::take);
            let (model, model_bounds) = match real {
                Some(model) => {
                    let b = model_bounds_from_meshes(&model)
                        .unwrap_or_else(|| fallback_model_bounds(path));
                    real_models_loaded += 1;
                    (model, b)
                }
                None => {
                    let b = fallback_model_bounds(path);
                    let color = placeholder_color(path);
                    let model = placeholder_model_for(path, b.0, b.1, color);
                    placeholder_models_used += 1;
                    (model, b)
                }
            };
            model_assets.push(model);
            model_indices.insert(path.clone(), index);
            bounds.insert(path.clone(), model_bounds);
        }
        let lookup = |model: &str| bounds.get(model).copied();
        let mut world = InteractWorld::new(entities, &lookup);
        // Expose every preloaded model's bounds (including shipped broken
        // chunk models) to debris spawning/physics.
        for (model, model_bounds) in &bounds {
            world.bounds.entry(model.clone()).or_insert(*model_bounds);
        }
        let summary = world.summary();
        eprintln!(
            "[gameplay] interactables: props={} (breakable={}), pickups={}, stations={}, breakable_brushes={}, models={} (real={}, placeholder={})",
            summary.props_total,
            summary.props_breakable,
            summary.pickups_alive,
            summary.stations,
            summary.breakable_brushes,
            required.len(),
            real_models_loaded,
            placeholder_models_used,
        );
        Self {
            world,
            model_indices,
        }
    }

    pub fn world(&self) -> &InteractWorld {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut InteractWorld {
        &mut self.world
    }

    pub fn resolve_pickup(&mut self, pickup_id: u32, accepted: bool) {
        self.world.resolve_pickup(pickup_id, accepted);
    }

    /// Resolve a pickup and, when accepted, return the map entity that
    /// spawned it so the host can fire the shipped `OnPlayerTouch` outputs
    /// (e.g. `item_suit`'s suit music/nag/counter logic).
    pub fn resolve_pickup_event(&mut self, pickup_id: u32, accepted: bool) -> Option<EntityId> {
        let entity = self
            .world
            .pickups
            .iter()
            .find(|pickup| pickup.id == pickup_id && pickup.alive)
            .and_then(|pickup| pickup.entity);
        self.resolve_pickup(pickup_id, accepted);
        if accepted { entity } else { None }
    }

    /// Register a runtime-spawned entity (template clone) into the
    /// interactable world using the model bounds preloaded at map load.
    /// Returns true when its class is an interactable this runtime handles.
    pub fn register_entity(&mut self, entity: &Entity) -> bool {
        let bounds = self.world.bounds.clone();
        self.world
            .spawn_entity(entity, &|model| bounds.get(model).copied())
    }

    /// Push/toss the nearest prop in front of `eye` along `forward`.
    pub fn push_prop_in_front(&mut self, eye: Vec3, forward: Vec3) -> Option<usize> {
        self.world
            .push_prop_in_front(eye, forward, PUSH_REACH, PUSH_STRENGTH)
    }

    fn model_index(&self, model: &str) -> Option<u32> {
        self.model_indices.get(model).copied()
    }

    /// Append live prop/pickup/station/debris instances to a dynamic frame.
    pub fn append_instances(&self, out: &mut Vec<DynamicModelInstance>) {
        for prop in &self.world.props {
            if !prop.alive {
                continue;
            }
            let Some(model) = self.model_index(&prop.model) else {
                continue;
            };
            out.push(DynamicModelInstance {
                model,
                transform: prop.render_transform(),
                tint: [1.0, 1.0, 1.0],
            });
        }
        for pickup in &self.world.pickups {
            if !pickup.alive {
                continue;
            }
            let Some(model) = self.model_index(&pickup.model) else {
                continue;
            };
            out.push(DynamicModelInstance {
                model,
                transform: pickup.render_transform(),
                tint: [1.0, 1.0, 1.0],
            });
        }
        for station in &self.world.stations {
            let Some(model) = self.model_index(&station.model) else {
                continue;
            };
            let tint = if station.is_depleted() {
                [0.45, 0.45, 0.45]
            } else if station.using {
                [1.25, 1.15, 0.85]
            } else {
                [1.0, 1.0, 1.0]
            };
            out.push(DynamicModelInstance {
                model,
                transform: station.render_transform(),
                tint,
            });
        }
        // Swapped broken models (e.g. wood_crate001a_damagedmax left where a
        // destroyed crate stood) until their lifetime/look-away despawn.
        for remain in &self.world.remains {
            let Some(model) = self.model_index(&remain.model) else {
                continue;
            };
            out.push(DynamicModelInstance {
                model,
                transform: remain.render_transform(),
                tint: [1.0, 1.0, 1.0],
            });
        }
        let fallback_debris = self.model_index(DEBRIS_MODEL);
        for debris in &self.world.debris {
            if let Some(model) = debris.model_path().and_then(|path| self.model_index(path)) {
                out.push(DynamicModelInstance {
                    model,
                    transform: debris.render_transform_model(),
                    tint: [1.0, 1.0, 1.0],
                });
                continue;
            }
            let Some(model) = fallback_debris else {
                continue;
            };
            let tint = if debris.material == 1 {
                [0.55, 0.42, 0.28]
            } else if debris.material == 2 {
                [0.48, 0.5, 0.54]
            } else {
                [0.68, 0.72, 0.78]
            };
            out.push(DynamicModelInstance {
                model,
                transform: debris.render_transform(),
                tint,
            });
        }
    }
}

fn model_bounds_from_meshes(model: &DynamicModel) -> Option<(Vec3, Vec3)> {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    let mut seen = false;
    for mesh in &model.meshes {
        for pos in &mesh.positions {
            let p = Vec3::from_array(*pos);
            if !p.is_finite() {
                continue;
            }
            mins = mins.min(p);
            maxs = maxs.max(p);
            seen = true;
        }
    }
    seen.then_some((mins, maxs))
}

fn fallback_model_bounds(model: &str) -> (Vec3, Vec3) {
    let lower = model.to_ascii_lowercase();
    if lower.ends_with("healthkit.mdl") || lower.ends_with("/healthvial.mdl") {
        (Vec3::new(-12.0, -12.0, 0.0), Vec3::new(12.0, 12.0, 22.0))
    } else if lower.ends_with("/battery.mdl") {
        (Vec3::new(-9.0, -9.0, 0.0), Vec3::new(9.0, 9.0, 20.0))
    } else if lower.ends_with("/hevsuit.mdl") {
        (Vec3::new(-16.0, -16.0, 0.0), Vec3::new(16.0, 16.0, 36.0))
    } else if lower.contains("chunk")
        || lower.contains("gib")
        || lower.contains("splinter")
        || lower.contains("shard")
    {
        (Vec3::new(-8.0, -8.0, -6.0), Vec3::new(8.0, 8.0, 6.0))
    } else if lower.contains("ammocrate") || lower.contains("charger") {
        (Vec3::new(-18.0, -10.0, 0.0), Vec3::new(18.0, 10.0, 44.0))
    } else if lower.contains("/w_crowbar") {
        (Vec3::new(-30.0, -6.0, -4.0), Vec3::new(30.0, 6.0, 8.0))
    } else if lower.contains("/w_") {
        (Vec3::new(-22.0, -8.0, -6.0), Vec3::new(22.0, 8.0, 12.0))
    } else if lower.contains("boxmrounds")
        || lower.contains("boxsrounds")
        || lower.contains("boxbuckshot")
        || lower.contains("grenadeammo")
    {
        (Vec3::new(-12.0, -10.0, 0.0), Vec3::new(12.0, 10.0, 16.0))
    } else {
        engine_interact::heuristic_prop_bounds(model)
    }
}

fn placeholder_color(model: &str) -> [f32; 3] {
    let lower = model.to_ascii_lowercase();
    if lower.contains("wood") || lower.contains("crate") || lower.contains("pallet") {
        [0.55, 0.38, 0.22]
    } else if lower.contains("oildrum") || lower.contains("metal") || lower.contains("barrel") {
        [0.45, 0.47, 0.52]
    } else if lower.contains("health") {
        [0.86, 0.22, 0.22]
    } else if lower.contains("battery") || lower.contains("suit") || lower.contains("charger") {
        [0.95, 0.72, 0.16]
    } else if lower.contains("ammo") || lower.contains("box") || lower.contains("rounds") {
        [0.32, 0.55, 0.32]
    } else if lower.contains("/w_") {
        [0.35, 0.36, 0.42]
    } else {
        let hash = model
            .bytes()
            .fold(17u32, |acc, b| acc.wrapping_mul(31) + u32::from(b));
        [
            0.35 + (hash & 0xff) as f32 / 255.0 * 0.5,
            0.35 + ((hash >> 8) & 0xff) as f32 / 255.0 * 0.5,
            0.35 + ((hash >> 16) & 0xff) as f32 / 255.0 * 0.5,
        ]
    }
}

fn placeholder_model_for(path: &str, mins: Vec3, maxs: Vec3, color: [f32; 3]) -> DynamicModel {
    let (positions, normals, uv, indices) = gameplay::box_mesh(mins, maxs);
    DynamicModel {
        key: if path == DEBRIS_MODEL {
            "placeholder:debris".to_string()
        } else {
            format!("placeholder:{path}")
        },
        revision: 1,
        meshes: vec![DynamicModelMesh {
            material: format!("placeholder/{path}"),
            positions,
            normals,
            uv,
            indices,
            texture: None,
            color,
        }],
    }
}

/// Combat target adapter combining NPCs and interactable props/brushes.
pub struct GameplayTargets<'a> {
    gameplay: &'a mut Gameplay,
}

impl<'a> GameplayTargets<'a> {
    pub fn new(gameplay: &'a mut Gameplay) -> Self {
        Self { gameplay }
    }
}

impl CombatTargets for GameplayTargets<'_> {
    fn raycast(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TargetHit> {
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 || !origin.is_finite() || !max_dist.is_finite() {
            return None;
        }
        let mut best = self
            .gameplay
            .interact()
            .and_then(|rt| rt.world().raycast_target(origin, dir, max_dist));
        for npc in self.gameplay.npc_world().npcs() {
            if !npc.alive {
                continue;
            }
            let hull = npc.hull();
            let mins = npc.position + hull.mins.min(hull.maxs);
            let maxs = npc.position + hull.mins.max(hull.maxs);
            if let Some((distance, normal)) = ray_aabb(origin, dir, mins, maxs, max_dist)
                && best.as_ref().is_none_or(|b| distance < b.distance)
            {
                best = Some(TargetHit::new(
                    TargetId(npc.id.0),
                    distance,
                    origin + dir * distance,
                    normal,
                ));
            }
        }
        best
    }

    fn apply_damage(&mut self, event: &DamageEvent) -> DamageResult {
        if engine_interact::decode_interact_target(event.target).is_some() {
            if let Some(rt) = self.gameplay.interact_mut() {
                return rt.world_mut().apply_target_damage(event);
            }
            return DamageResult::default();
        }
        let npc_id = EntityId(event.target.0);
        let info = engine_ai::DamageInfo {
            amount: event.damage,
            attacker: Some(PLAYER_ENTITY),
            attacker_position: Some(event.position - event.direction * event.distance.max(1.0)),
            damage_type: 0,
            direction: event.direction,
        };
        match self.gameplay.npc_world_mut().damage_npc(npc_id, &info) {
            Some(result) => DamageResult {
                damage_dealt: result.applied,
                killed: result.killed,
                remaining_health: Some(result.remaining),
            },
            None => DamageResult::default(),
        }
    }

    fn target_center(&self, id: TargetId) -> Option<Vec3> {
        if engine_interact::decode_interact_target(id).is_some() {
            return self
                .gameplay
                .interact()
                .and_then(|rt| rt.world().target_center(id));
        }
        let npc = self.gameplay.npc_world().npc(EntityId(id.0))?;
        let hull = npc.hull();
        Some(npc.position + (hull.mins.min(hull.maxs) + hull.mins.max(hull.maxs)) * 0.5)
    }

    fn targets_in_radius(&self, center: Vec3, radius: f32) -> Vec<TargetId> {
        let mut ids = Vec::new();
        for npc in self.gameplay.npc_world().npcs() {
            if !npc.alive {
                continue;
            }
            let hull = npc.hull();
            let mins = npc.position + hull.mins.min(hull.maxs);
            let maxs = npc.position + hull.mins.max(hull.maxs);
            if distance_sq_point_aabb(center, mins, maxs) <= radius * radius {
                ids.push(TargetId(npc.id.0));
            }
        }
        if let Some(rt) = self.gameplay.interact() {
            ids.extend(rt.world().targets_in_radius(center, radius));
        }
        ids
    }
}

fn ray_aabb(origin: Vec3, dir: Vec3, mins: Vec3, maxs: Vec3, max_dist: f32) -> Option<(f32, Vec3)> {
    let mut t_min = 0.0f32;
    let mut t_max = max_dist;
    let mut hit_axis = 0usize;
    let mut hit_sign = 0.0f32;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = mins[axis];
        let hi = maxs[axis];
        if d.abs() < 1e-8 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let mut t1 = (lo - o) / d;
        let mut t2 = (hi - o) / d;
        let mut sign = -1.0f32;
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
            sign = 1.0;
        }
        if t1 > t_min {
            t_min = t1;
            hit_axis = axis;
            hit_sign = sign;
        }
        t_max = t_max.min(t2);
        if t_min > t_max {
            return None;
        }
    }
    if t_min < 0.0 || t_min > max_dist {
        return None;
    }
    let mut normal = Vec3::ZERO;
    normal[hit_axis] = hit_sign;
    Some((t_min, normal))
}

fn distance_sq_point_aabb(point: Vec3, mins: Vec3, maxs: Vec3) -> f32 {
    let clamped = point.clamp(mins, maxs);
    (point - clamped).length_squared()
}

/// Fade state for a `trigger_changelevel` transition.
#[derive(Debug, Clone)]
pub struct TransitionFade {
    pub map: String,
    pub landmark: String,
    phase: FadePhase,
    elapsed: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FadePhase {
    Out,
    In,
}

impl TransitionFade {
    pub fn new(map: impl Into<String>, landmark: impl Into<String>) -> Self {
        Self {
            map: map.into(),
            landmark: landmark.into(),
            phase: FadePhase::Out,
            elapsed: 0.0,
        }
    }

    /// Overlay opacity 0..=1.
    pub fn alpha(&self) -> f32 {
        match self.phase {
            FadePhase::Out => (self.elapsed / FADE_OUT_SECS).clamp(0.0, 1.0),
            FadePhase::In => 1.0 - (self.elapsed / FADE_IN_SECS).clamp(0.0, 1.0),
        }
    }

    /// Advance by `dt`; returns true once when fade-out completes and the
    /// destination map should be loaded.
    pub fn advance(&mut self, dt: f32) -> bool {
        let dt = if dt.is_finite() {
            dt.clamp(0.0, 0.1)
        } else {
            0.0
        };
        self.elapsed += dt;
        match self.phase {
            FadePhase::Out => self.elapsed >= FADE_OUT_SECS,
            FadePhase::In => false,
        }
    }

    pub fn finish_load(&mut self) {
        self.phase = FadePhase::In;
        self.elapsed = 0.0;
    }

    pub fn done(&self) -> bool {
        self.phase == FadePhase::In && self.elapsed >= FADE_IN_SECS
    }
}

/// Draw a full-screen black fade overlay over the UI draw list.
pub fn draw_transition_fade(draw: &mut engine_ui::DrawList, width: u32, height: u32, alpha: f32) {
    let a = (alpha.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8;
    if a == 0 {
        return;
    }
    draw.rect(
        engine_ui::Rect::new(0.0, 0.0, width as f32, height as f32),
        engine_ui::Color::rgba8(0, 0, 0, a),
    );
}

/// Outcome returned by [`perform_headless_changelevel`] for tests.
#[cfg(test)]
#[derive(Debug, Clone)]
pub struct HeadlessTransition {
    pub spawn: Option<engine_interact::TransitionSpawn>,
    pub carry: CombatCarry,
}

/// Headless changelevel helper used by tests: loads the destination map's
/// gameplay + collision, resolves the landmark spawn and carries combat
/// state across. Mirrors the windowed [`App`] transition path without a
/// renderer.
#[cfg(test)]
pub fn perform_headless_changelevel(
    dest_bytes: &[u8],
    dest_map: &str,
    db: Option<&AssetDb>,
    landmark: &str,
    carry: CombatCarry,
) -> Result<HeadlessTransition, String> {
    let collision = CollisionWorld::from_bytes(dest_bytes)
        .map_err(|e| format!("failed to build collision for {dest_map}: {e}"))?;
    let gameplay = Gameplay::new(dest_bytes, db, dest_map)
        .map_err(|e| format!("failed to init gameplay for {dest_map}: {e}"))?;
    let spawn = engine_interact::resolve_landmark_spawn(
        gameplay.entities(),
        landmark,
        crate::FEET_HULL_STANDING,
        Some(&collision),
    );
    Ok(HeadlessTransition { spawn, carry })
}

impl App {
    /// Sync combat vitals into the interactable runtime before stepping.
    pub fn sync_interact_vitals(&mut self) {
        let snapshot = self.combat.snapshot();
        if let Some(gameplay) = self.gameplay.as_mut() {
            gameplay.set_combat_vitals(snapshot.health, snapshot.armor);
        }
    }

    /// Step combat against NPC + interactable targets (props, breakables).
    pub fn update_combat_with_targets(&mut self, dt: f32) {
        let camera = self.current_camera();
        let dt = dt.clamp(0.0, crate::MAX_ACCUMULATED_DT);
        if let Some(gameplay) = self.gameplay.as_mut() {
            let mut targets = GameplayTargets::new(gameplay);
            self.combat.update(
                dt,
                camera.eye,
                camera.forward,
                &self.collision,
                &mut targets,
            );
            // A weapon hit this tick may have destroyed a breakable brush:
            // disable its collision immediately so the next movement query is
            // already passable.
            gameplay.sync_breakable_brush_collision(&self.collision);
        } else {
            self.combat
                .update_world(dt, camera.eye, camera.forward, &self.collision);
        }
    }

    /// Drain interact events (pickups/stations/notices), apply them to
    /// combat/vitals, surface HUD toasts and pick up changelevel requests.
    pub fn process_interact_events(&mut self, dt: f32) {
        self.sync_explosive_prop_fx();
        self.apply_interact_app_events();
        let request = self
            .gameplay
            .as_mut()
            .and_then(|gameplay| gameplay.take_changelevel_request());
        if let Some((map, landmark)) = request {
            self.begin_changelevel(&map, &landmark);
        }
        let objective = self
            .gameplay
            .as_ref()
            .map(|gameplay| {
                if gameplay.story().game_ended() {
                    "Half-Life 2 — complete".to_string()
                } else if !gameplay.objective().is_empty() {
                    gameplay.objective().to_string()
                } else if let Some(chapter) = gameplay.story().chapter() {
                    format!(
                        "Chapter {}: {} — {}",
                        chapter.index, chapter.title, chapter.objective
                    )
                } else {
                    gameplay.story().objective().unwrap_or("").to_string()
                }
            })
            .unwrap_or_default();
        self.ui
            .hud
            .set_objective((!objective.is_empty()).then_some(objective.as_str()));
        let _ = dt;
    }

    /// Route explosive-barrel ignitions, continuous burning flames and
    /// detonation bursts into the app's WorldFx particle/sprite pass.
    fn sync_explosive_prop_fx(&mut self) {
        let (explosions, ignitions, burning) = match self.gameplay.as_mut() {
            Some(gameplay) => (
                gameplay.drain_pending_fx_explosions(),
                gameplay.drain_pending_fx_ignitions(),
                gameplay.burning_explosive_positions(),
            ),
            None => return,
        };
        for (position, radius) in explosions {
            self.fx
                .spawn_explosion(position, radius, ProjectileKind::FragGrenade);
        }
        for position in ignitions {
            self.fx.spawn_ignite_burst(position);
        }
        if !burning.is_empty() {
            self.fx.emit_burning_props(&burning);
        }
    }

    fn apply_interact_app_events(&mut self) {
        let events = self
            .gameplay
            .as_mut()
            .map(|gameplay| gameplay.drain_app_interact_events())
            .unwrap_or_default();
        let mut changed_loadout = false;
        for event in events {
            match event {
                InteractEvent::PickupRequest {
                    pickup_id, kind, ..
                } => {
                    let outcome = self.combat.apply_pickup(kind);
                    let accepted = outcome.is_some();
                    if let Some(outcome) = outcome {
                        changed_loadout = true;
                        eprintln!("[gameplay] pickup: {}", outcome.text);
                        self.ui.hud.notify(outcome.text.clone());
                        self.ui.log_info(format!("pickup: {}", outcome.text));
                    }
                    let picked_entity = self
                        .gameplay
                        .as_mut()
                        .and_then(|gameplay| gameplay.interact_mut())
                        .and_then(|runtime| runtime.resolve_pickup_event(pickup_id, accepted));
                    if let Some(entity) = picked_entity
                        && let Some(gameplay) = self.gameplay.as_mut()
                    {
                        gameplay
                            .entities_mut()
                            .fire_output(entity, "OnPlayerTouch", PLAYER_ENTITY);
                    }
                }
                InteractEvent::StationPulse {
                    kind,
                    health,
                    armor,
                    ammo,
                    ..
                } => {
                    if health > 0.0 {
                        let healed = self.combat.heal_player(health);
                        let _ = healed;
                    }
                    if armor > 0.0 {
                        let added = self.combat.give_player_armor(armor);
                        let _ = added;
                    }
                    if let Some((ammo, batch)) = ammo
                        && kind == StationKind::AmmoCrate
                    {
                        let added = self.combat.give_ammo(ammo, batch);
                        if added > 0 {
                            let label = ammo.label();
                            let text = format!("{added} {label} AMMO");
                            eprintln!("[gameplay] ammo crate: {text}");
                            self.ui.hud.notify(text.clone());
                            self.ui.log_info(format!("ammo crate: {text}"));
                        }
                    }
                }
                InteractEvent::Notice { text, .. } => {
                    eprintln!("[gameplay] {text}");
                    self.ui.hud.notify(text.clone());
                    self.ui.log_info(text);
                }
                InteractEvent::BreakableDamaged { .. }
                | InteractEvent::BreakableBroken { .. }
                | InteractEvent::ExplosiveIgnited { .. }
                | InteractEvent::ExplosiveBurning { .. }
                | InteractEvent::Explosion { .. } => {}
            }
        }
        if changed_loadout {
            let snapshot = self.combat.snapshot();
            self.viewmodel.update(0.0, &snapshot);
            self.sync_interact_vitals();
            self.sync_combat_hud_fields();
        }
    }

    /// `G` key: push/toss the prop the player is looking at.
    pub fn interact_push_prop(&mut self) {
        let camera = self.current_camera();
        let pushed = self
            .gameplay
            .as_mut()
            .and_then(|gameplay| gameplay.interact_mut())
            .and_then(|runtime| {
                runtime
                    .push_prop_in_front(camera.eye, camera.forward)
                    .map(|index| {
                        let model = runtime
                            .world()
                            .props
                            .get(index)
                            .map(|p| p.model.clone())
                            .unwrap_or_default();
                        (index, model)
                    })
            });
        if let Some((index, model)) = pushed {
            eprintln!("[gameplay] pushed prop#{index} ({model})");
            self.ui.hud.notify("pushed prop");
        }
    }

    /// Begin a faded changelevel transition to `map` landing at `landmark`.
    pub fn begin_changelevel(&mut self, map: &str, landmark: &str) {
        if self.transition.is_some() || map.trim().is_empty() {
            return;
        }
        eprintln!(
            "[gameplay] changelevel fade-out -> {} (landmark {})",
            map.trim(),
            if landmark.trim().is_empty() {
                "-"
            } else {
                landmark.trim()
            }
        );
        self.transition = Some(TransitionFade::new(map.trim(), landmark.trim()));
        self.combat.clear_inputs();
        self.held.clear();
        self.stepper.reset();
        self.ui.hud.notify(format!("leaving for {}", map.trim()));
    }

    pub fn transition_active(&self) -> bool {
        self.transition.is_some()
    }

    pub fn transition_alpha(&self) -> Option<f32> {
        self.transition.as_ref().map(TransitionFade::alpha)
    }

    /// Advance the fade; starts the asynchronous destination load when
    /// fade-out completes and clears the transition once fade-in finishes.
    /// Polling the in-flight load here as well keeps headless test loops that
    /// only drive `advance_transition` working without a window/renderer.
    pub fn advance_transition(&mut self, dt: f32) {
        self.poll_map_load(dt);
        let Some(transition) = self.transition.as_mut() else {
            return;
        };
        let ready = transition.advance(dt);
        if ready {
            if self.loading.is_some() {
                return;
            }
            let map = transition.map.clone();
            let landmark = transition.landmark.clone();
            if self.renderer.is_none() {
                // Headless callers (tests/screenshots without a renderer)
                // keep the deterministic synchronous destination load.
                match self.perform_changelevel(&map, &landmark) {
                    Ok(()) => {
                        if let Some(transition) = self.transition.as_mut() {
                            transition.finish_load();
                        }
                    }
                    Err(e) => {
                        eprintln!("[gameplay] changelevel failed: {e}");
                        self.ui.log_error(format!("changelevel failed: {e}"));
                        self.transition = None;
                    }
                }
            } else if let Err(e) = self.start_changelevel_load(&map, &landmark) {
                eprintln!("[gameplay] changelevel failed: {e}");
                self.ui.log_error(format!("changelevel failed: {e}"));
                self.transition = None;
            }
            return;
        }
        if self.transition.as_ref().is_some_and(TransitionFade::done) {
            self.transition = None;
        }
    }

    /// Apply an asynchronously loaded destination map for a changelevel:
    /// preserves combat carry, places the player at the landmark and logs the
    /// transition summary. The caller finishes the fade-in afterwards.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_changelevel_loaded(
        &mut self,
        loaded: crate::LoadedMap,
        map_label: &str,
        map: &str,
        landmark: &str,
        carry: &engine_combat::CombatCarry,
        old_yaw: f32,
        old_pitch: f32,
        from_label: &str,
    ) {
        self.apply_loaded_map(loaded, map_label);
        self.combat.apply_carry(carry);
        // Keep HUD/viewmodel/tool state in lockstep with the restored carry
        // immediately (before the next render frame), so a destination map
        // with no pickups cannot appear to drop the suit/loadout.
        let carried_snapshot = self.combat.snapshot();
        self.viewmodel.update(0.0, &carried_snapshot);
        self.sync_interact_vitals();
        self.sync_combat_hud_fields();
        self.ui.hud.set_objective(None);
        // Re-resolve landmark spawn against the freshly installed map.
        let spawn = self.gameplay.as_ref().and_then(|gameplay| {
            engine_interact::resolve_landmark_spawn(
                gameplay.entities(),
                landmark,
                crate::FEET_HULL_STANDING,
                Some(&self.collision),
            )
        });
        let spawn_note = if let Some(spawn) = &spawn {
            self.player.state.position = spawn.feet;
            self.player.state.velocity = Vec3::ZERO;
            self.player.yaw = old_yaw;
            self.player.pitch = old_pitch;
            self.combat.set_spawn(spawn.feet, old_pitch, old_yaw);
            crate::sync_fly_from_player(&mut self.fly, &self.player);
            self.stepper.reset();
            format!(
                "spawn=({:.1},{:.1},{:.1}) landmark_origin=({:.1},{:.1},{:.1}) volume={} nudges={} startsolid={}",
                spawn.feet.x,
                spawn.feet.y,
                spawn.feet.z,
                spawn.landmark_origin.x,
                spawn.landmark_origin.y,
                spawn.landmark_origin.z,
                spawn.in_transition_volume,
                spawn.nudges,
                spawn.startsolid,
            )
        } else {
            format!("landmark '{landmark}' not found; kept map spawn")
        };
        let snap = self.combat.snapshot();
        let weapons = snap.owned.iter().filter(|o| **o).count();
        eprintln!(
            "[gameplay] changelevel {} -> {} (landmark {}) {spawn_note}; preserved health={:.0} armor={:.0} suit={} aux={:.1} flashlight={} weapons={} clip={} reserve={}",
            if from_label.is_empty() {
                "?"
            } else {
                from_label
            },
            map_label,
            if landmark.is_empty() { "-" } else { landmark },
            snap.health,
            snap.armor,
            snap.has_suit,
            snap.aux_power,
            if snap.flashlight_on { "on" } else { "off" },
            weapons,
            snap.clip,
            snap.reserve,
        );
        self.ui.log_info(format!(
            "changelevel {from_label} -> {map_label} (landmark {landmark})"
        ));
        let _ = map;
    }

    /// Runtime map load for a changelevel: replaces scene/collision/FX/
    /// culling/gameplay, preserves combat carry and places the player at the
    /// destination landmark/trigger_transition volume.
    #[allow(dead_code)]
    pub fn perform_changelevel(&mut self, map: &str, landmark: &str) -> Result<(), String> {
        let from_label = self.ui.menu.map_name.clone().unwrap_or_default();
        let old_yaw = self.player.yaw;
        let old_pitch = self.player.pitch;
        let carry = self.combat.export_carry();
        let content = self.load_cfg.content.clone();
        let path = crate::resolve_map(content.as_deref(), map)?;
        let loaded = crate::load_map_with_entities(
            &path,
            content.as_deref(),
            self.load_cfg.no_textures,
            self.load_cfg.no_sky,
            self.load_cfg.no_fog,
            !self.ui.settings.particles,
            !self.ui.settings.sprites,
            self.load_cfg.detailed_stats,
            !self.load_cfg.no_cull,
            self.load_cfg.no_entities,
            false,
        )
        .map_err(|e| format!("failed to load map `{map}`: {e:#}"))?;
        let map_label = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| map.to_string());
        self.apply_changelevel_loaded(
            loaded,
            &map_label,
            map,
            landmark,
            &carry,
            old_yaw,
            old_pitch,
            &from_label,
        );
        Ok(())
    }
}

/// Convenience accessors for tests/console hooks.
#[cfg(test)]
pub fn interact_summary(gameplay: &Gameplay) -> Option<engine_interact::InteractSummary> {
    gameplay.interact().map(|rt| rt.world().summary())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LoadConfig, ui_host};
    use engine_combat::{AmmoType, CombatState, DamageType, WeaponCatalog, WeaponId};
    use engine_core::collision::{CollisionQuery, Hull};
    use engine_entities::EntityState;
    use std::collections::HashSet;
    use std::path::Path;
    use std::time::Instant;

    const FEET_HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    fn load_map_bytes(map: &str) -> Option<Vec<u8>> {
        let root = std::env::var_os("HL2_DIR")?;
        let root = std::path::PathBuf::from(root);
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        std::fs::read(path).ok()
    }

    fn open_db() -> Option<AssetDb> {
        let root = std::env::var_os("HL2_DIR")?;
        let root = std::path::PathBuf::from(root);
        if !root.join("hl2").is_dir() {
            return None;
        }
        AssetDb::open(&root).ok()
    }

    fn player_view_at(position: Vec3) -> gameplay::PlayerView {
        gameplay::PlayerView {
            position,
            velocity: Vec3::ZERO,
            eye: position + Vec3::Z * 64.0,
            hull: FEET_HULL,
        }
    }

    #[test]
    fn trainstation_01_props_breakable_changelevel_and_destination_landmark() {
        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping interact trainstation_01 test");
            return;
        };
        let db = open_db();
        let mut gameplay =
            Gameplay::new(&bytes, db.as_ref(), "d1_trainstation_01").expect("gameplay");
        let summary = interact_summary(&gameplay).expect("interact runtime");
        assert!(summary.props_total >= 150, "props {}", summary.props_total);
        assert!(
            summary.props_breakable >= 5,
            "breakable {}",
            summary.props_breakable
        );
        assert!(summary.stations >= 1, "stations {}", summary.stations);
        assert!(summary.breakable_brushes >= 1);
        let frame_instances = {
            let frame = gameplay.dynamic_frame_with_interact();
            let count = frame.instances.len();
            assert!(
                frame
                    .instances
                    .iter()
                    .any(|i| (i.model as usize) < frame.models.len()
                        && frame.models[i.model as usize].key.contains("mdl:")),
                "dynamic frame should include model-backed interact instances"
            );
            count
        };
        assert!(
            frame_instances >= summary.props_alive + summary.stations,
            "instances {frame_instances}"
        );
        // F4 dump includes interactables.
        let dump = gameplay.dump_entities();
        assert!(dump.contains("[gameplay] interactables:"), "{dump}");
        assert!(dump.contains("[gameplay] prop#0"), "dump missing props");

        // Holding Use next to the suit charger drains its supply and emits
        // armor StationPulses through the Gameplay -> App event queue.
        let collisions = CollisionWorld::empty();
        let station_pos = gameplay.interact().unwrap().world().stations[0].origin;
        gameplay.set_combat_vitals(100.0, 20.0);
        gameplay.set_use_held(true);
        let station_view = player_view_at(station_pos);
        for _ in 0..60 {
            gameplay.step(1.0 / 60.0, station_view, &collisions);
        }
        gameplay.set_use_held(false);
        let app_events = gameplay.drain_app_interact_events();
        let armor_pulse: f32 = app_events
            .iter()
            .filter_map(|e| match e {
                engine_interact::InteractEvent::StationPulse { armor, .. } => Some(*armor),
                _ => None,
            })
            .sum();
        assert!(armor_pulse > 5.0, "suit charger armor pulses {armor_pulse}");
        assert!(
            app_events
                .iter()
                .any(|e| matches!(e, engine_interact::InteractEvent::Notice { .. }))
        );
        let station = &gameplay.interact().unwrap().world().stations[0];
        assert!(
            station.supply < station.max_supply - 5.0,
            "charger supply should drain: {}/{}",
            station.supply,
            station.max_supply
        );
        // Re-sync back to full for following steps.
        gameplay.set_combat_vitals(100.0, 0.0);

        // Break the brush func_breakable window via an interact target event:
        // OnBreak output fires into the entity system.
        let window_id = gameplay
            .entities()
            .find_by_name("window_1_breakable")
            .into_iter()
            .next()
            .expect("window_1_breakable");
        let brush_index = gameplay
            .interact()
            .unwrap()
            .world()
            .breakables
            .iter()
            .position(|b| b.entity == window_id)
            .expect("breakable brush for window");
        let target = engine_interact::interact_target_id(
            engine_interact::TargetCategory::BreakableBrush,
            brush_index,
        );
        let event = DamageEvent {
            target,
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 25.0,
            position: gameplay.interact().unwrap().world().breakables[brush_index].center,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 1.0,
            secondary: false,
            explosive: false,
        };
        let result = gameplay
            .interact_mut()
            .unwrap()
            .world_mut()
            .apply_target_damage(&event);
        assert!(result.killed);
        let far = Vec3::new(100000.0, 100000.0, 100000.0);
        gameplay.step(1.0 / 60.0, player_view_at(far), &collisions);
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            crate::gameplay::GameplayEvent::EntityOutput { caller, output, .. }
                if *caller == window_id && output == "OnBreak"
        )));
        assert!(gameplay.dump_entities().contains("broken=true"));

        // Walking into the trigger_changelevel surfaces a pending request.
        let changelevel = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_changelevel"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some() && t.changelevel_map == "d1_trainstation_02")
            })
            .map(|e| e.id)
            .expect("trigger_changelevel to d1_trainstation_02");
        let snap = gameplay.entities().snapshot(changelevel).expect("snapshot");
        let (mins, maxs) = snap.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let inside = Vec3::new(center.x, center.y, center.z - 36.0);
        gameplay.step(1.0 / 60.0, player_view_at(inside), &collisions);
        let request = gameplay.take_changelevel_request();
        assert_eq!(
            request,
            Some((
                "d1_trainstation_02".to_string(),
                "trainstation_01_to_02".to_string()
            ))
        );
        assert!(gameplay.objective().contains("d1_trainstation_02"));

        // Headless destination load: resolve landmark inside transition volume
        // and carry combat state across.
        let Some(dest_bytes) = load_map_bytes("d1_trainstation_02") else {
            return;
        };
        let mut source_combat = CombatState::with_seed(WeaponCatalog::builtin(), 11);
        source_combat.give_weapon(WeaponId::Pistol);
        source_combat.give_ammo(engine_combat::AmmoType::Pistol, 33);
        source_combat.apply_player_damage(30.0, DamageType::Bullet);
        source_combat.give_player_armor(45.0);
        let expected = source_combat.export_carry();
        let transition = perform_headless_changelevel(
            &dest_bytes,
            "d1_trainstation_02",
            db.as_ref(),
            "trainstation_01_to_02",
            expected.clone(),
        )
        .expect("headless changelevel");
        let spawn = transition.spawn.expect("landmark trainstation_01_to_02");
        // trainstation_02 has info_landmark trainstation_01_to_02 but no
        // matching trigger_transition brush; landing falls back to the
        // landmark origin (volume constraint is covered by engine-interact
        // synthetic tests and maps that ship one).
        assert!(!spawn.in_transition_volume);
        assert!(!spawn.startsolid, "landmark spawn must be free");
        assert!(
            (spawn.landmark_origin - Vec3::new(-4256.0, 0.0, -8.0)).length() < 1.0,
            "landmark origin {:?}",
            spawn.landmark_origin
        );
        let mut dest = CombatState::new(WeaponCatalog::builtin());
        dest.apply_carry(&transition.carry);
        let after = dest.snapshot();
        assert!((after.health - expected.health).abs() < 1e-4);
        assert!((after.armor - expected.armor).abs() < 1e-4);
        assert_eq!(after.owned, expected.owned);
        assert_eq!(dest.reserve(engine_combat::AmmoType::Pistol), 33);
        // Fresh destination gameplay also spawns interactables.
        let dest_interact = InteractWorld::new(
            &EntitySystem::from_map_bytes(&dest_bytes).expect("entities"),
            &|_| None,
        );
        assert!(dest_interact.summary().props_total > 30);
    }

    #[test]
    fn canals_01_pickups_loot_crates_and_combat_targets() {
        let Some(bytes) = load_map_bytes("d1_canals_01") else {
            eprintln!("HL2_DIR unset: skipping interact canals_01 test");
            return;
        };
        let db = open_db();
        let mut gameplay = Gameplay::new(&bytes, db.as_ref(), "d1_canals_01").expect("gameplay");
        let summary = interact_summary(&gameplay).expect("interact");
        assert!(
            summary.pickups_alive >= 10,
            "pickups {}",
            summary.pickups_alive
        );
        assert!(
            summary.props_breakable >= 3,
            "breakable props {}",
            summary.props_breakable
        );
        assert!(summary.stations >= 1, "stations {}", summary.stations);
        let world = gameplay.interact().unwrap().world();
        let kinds: Vec<PickupKind> = world
            .pickups
            .iter()
            .filter(|p| p.alive)
            .map(|p| p.kind)
            .collect();
        assert!(kinds.contains(&PickupKind::HealthKit));
        assert!(kinds.contains(&PickupKind::Battery));
        assert!(kinds.contains(&PickupKind::Ammo(engine_combat::AmmoType::Pistol, 30)));
        assert!(kinds.contains(&PickupKind::Weapon(WeaponId::Crowbar)));
        assert!(
            kinds.contains(&PickupKind::Suit),
            "d1_canals_01 has item_suit"
        );

        // Break an item_item_crate through the combat target adapter and
        // verify loot drops + OnCacheInteraction output + pickup option.
        let crate_entity = world
            .props
            .iter()
            .find(|p| p.classname == "item_item_crate" && p.alive)
            .map(|p| (p.entity, p.center, p.model.clone()))
            .expect("item_item_crate");
        let crate_index = world
            .props
            .iter()
            .position(|p| p.entity == crate_entity.0)
            .expect("crate index");
        let before_pickups = summary.pickups_alive;
        let event = DamageEvent {
            target: engine_interact::interact_target_id(
                engine_interact::TargetCategory::Prop,
                crate_index,
            ),
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 50.0,
            position: crate_entity.1,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 1.0,
            secondary: false,
            explosive: false,
        };
        let result = {
            let mut targets = GameplayTargets::new(&mut gameplay);
            targets.apply_damage(&event)
        };
        assert!(result.killed);
        let collisions = CollisionWorld::empty();
        gameplay.step(
            1.0 / 60.0,
            player_view_at(Vec3::new(100000.0, 100000.0, 100000.0)),
            &collisions,
        );
        let after = interact_summary(&gameplay).expect("interact");
        assert!(
            after.pickups_alive > before_pickups,
            "loot should spawn pickups"
        );
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            crate::gameplay::GameplayEvent::EntityOutput { caller, output, .. }
                if *caller == crate_entity.0 && output == "OnCacheInteraction"
        )));
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            crate::gameplay::GameplayEvent::BreakableBroken { is_crate: true, .. }
        )));

        // Combat raycast hits remaining live props through GameplayTargets.
        let live_prop = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .find(|p| p.alive)
            .map(|p| p.center)
            .expect("live prop");
        let origin = live_prop - Vec3::X * 80.0;
        let hit = {
            let targets = GameplayTargets::new(&mut gameplay);
            targets.raycast(origin, Vec3::X, 200.0)
        };
        assert!(hit.is_some());
    }

    #[test]
    fn town_01_gameplay_targets_damage_npcs_and_break_wooden_boards() {
        let Some(bytes) = load_map_bytes("d1_town_01") else {
            eprintln!("HL2_DIR unset: skipping interact town_01 test");
            return;
        };
        let db = open_db();
        let mut gameplay = Gameplay::new(&bytes, db.as_ref(), "d1_town_01").expect("gameplay");
        // Find a zombie and hit it through GameplayTargets.
        let (zombie_id, zombie_pos) = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|n| n.alive && n.class == engine_ai::NpcClass::Zombie)
            .map(|n| (n.id, n.position))
            .expect("zombie in town_01");
        let origin = zombie_pos + Vec3::Z * 64.0;
        let hit = {
            let targets = GameplayTargets::new(&mut gameplay);
            targets
                .raycast(origin - Vec3::X * 128.0, Vec3::X, 256.0)
                .expect("zombie ray hit")
        };
        assert_eq!(hit.target, TargetId(zombie_id.0));
        let event = DamageEvent {
            target: hit.target,
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 25.0,
            position: hit.point,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: hit.distance,
            secondary: false,
            explosive: false,
        };
        let result = {
            let mut targets = GameplayTargets::new(&mut gameplay);
            targets.apply_damage(&event)
        };
        assert!(result.damage_dealt > 0.0);
        let collisions = CollisionWorld::empty();
        gameplay.step(
            1.0 / 60.0,
            player_view_at(Vec3::new(100000.0, 100000.0, 100000.0)),
            &collisions,
        );
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            crate::gameplay::GameplayEvent::NpcDamaged { npc, .. } if *npc == zombie_id
        )));

        // Wooden board prop_physics (health=10) and brush barricade boards exist.
        let summary = interact_summary(&gameplay).expect("interact");
        assert!(
            summary.props_breakable >= 10,
            "breakable props {}",
            summary.props_breakable
        );
        assert!(
            summary.breakable_brushes >= 1,
            "breakable brushes {}",
            summary.breakable_brushes
        );
        let board_brush = gameplay
            .interact()
            .unwrap()
            .world()
            .breakables
            .iter()
            .position(|b| b.targetname == "bldg1_board1")
            .expect("bldg1_board1 barricade brush");
        let target = engine_interact::interact_target_id(
            engine_interact::TargetCategory::BreakableBrush,
            board_brush,
        );
        let event = DamageEvent {
            target,
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 5.0,
            position: gameplay.interact().unwrap().world().breakables[board_brush].center,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 1.0,
            secondary: false,
            explosive: false,
        };
        let result = {
            let mut targets = GameplayTargets::new(&mut gameplay);
            targets.apply_damage(&event)
        };
        assert!(result.killed);
    }

    fn make_test_app(map: &str, content: Option<&Path>) -> crate::App {
        let path = crate::resolve_map(content, map).expect("resolve map");
        let mut loaded = crate::load_map_with_entities(
            &path, content, true, true, true, true, true, false, true, false, false,
        )
        .expect("load map");
        loaded.fx.advance_to(0.0);
        let aspect = 16.0 / 9.0;
        let spawn = crate::resolve_player_spawn(
            &loaded.scene,
            &loaded.bytes,
            Some(&loaded.collision),
            None,
            None,
        );
        let player = crate::player_from_spawn(&spawn);
        let mut fly =
            crate::initial_fly_camera(&loaded.scene, &loaded.bytes, None, None, 90.0, aspect);
        crate::sync_fly_from_player(&mut fly, &player);
        let mut combat = crate::combat::AppCombat::new(WeaponCatalog::builtin(), true, false);
        combat.set_spawn(player.state.position, player.pitch, player.yaw);
        let base_tonemap = loaded.scene.tonemap;
        let mut ui = ui_host::UiHost::new(ui_host::Settings::default());
        ui.set_map_name(Some(map.to_string()));
        let now = Instant::now();
        crate::App {
            title: format!("source-rs viewer - {map}.bsp"),
            width: 640,
            height: 360,
            scene: loaded.scene,
            collision: loaded.collision,
            mode: crate::CameraMode::Walk,
            fly,
            player,
            fov_y_deg: 90.0,
            aspect,
            stepper: crate::FixedStepper::new(),
            window: None,
            renderer: None,
            held: HashSet::new(),
            cursor_grabbed: false,
            last_frame: now,
            last_frame_dt: 0.0,
            fx: loaded.fx,
            lighting: loaded.lighting,
            lighting_time: 0.0,
            combat,
            gameplay: loaded.gameplay,
            vehicles: loaded.vehicles,
            viewmodel: crate::viewmodel::ViewmodelController::disabled(),
            viewmodel_look_yaw_delta: 0.0,
            viewmodel_look_pitch_delta: 0.0,
            audio: crate::audio::AudioSystem::new(None, crate::audio::AudioOptions::offline()),
            fatal: None,
            ui,
            in_main_menu: false,
            load_cfg: LoadConfig {
                content: content.map(Path::to_path_buf),
                no_textures: true,
                no_sky: true,
                no_fog: true,
                no_cull: false,
                no_entities: false,
                detailed_stats: false,
                particle_time: 0.0,
            },
            base_tonemap,
            color_correction_runtime: false,
            menu_bg: None,
            cursor_pos: (0.0, 0.0),
            ui_blocked_prev: false,
            fps_smoothed: 0.0,
            fps_cap: 0,
            pacer: crate::FramePacer::new(0, now),
            focused: false,
            occluded: false,
            minimized: false,
            redraw_pending: false,
            scene_epoch: 1,
            cull: loaded.cull,
            chunk_owners: loaded.chunk_owners,
            chunk_rules: Vec::new(),
            visible_mask: Vec::new(),
            last_cull: engine_world::CullFrameStats::default(),
            transition: None,
            loading: None,
            campaign: crate::campaign::CampaignState::offline(),
            applied_settings: None,
            perf_window_start: now,
            perf_frames: 0,
            perf_frame_ms_sum: 0.0,
            perf_frame_ms_max: 0.0,
            perf_app_ms_sum: 0.0,
            perf_cpu_start: None,
        }
    }

    #[test]
    fn app_changelevel_runtime_transition_updates_scene_and_preserves_combat() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping app changelevel transition test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_trainstation_01.bsp")
            .is_file()
        {
            eprintln!("HL2_DIR missing maps: skipping app changelevel transition test");
            return;
        }
        let content = Some(root.as_path());
        let mut app = make_test_app("d1_trainstation_01", content);
        let epoch_before = app.scene_epoch;

        // Seed a non-default carry state (partial loadout/vitals/ammo).
        let mut source = CombatState::with_seed(WeaponCatalog::builtin(), 3);
        source.give_weapon(WeaponId::Pistol);
        source.give_ammo(AmmoType::Pistol, 37);
        source.give_weapon(WeaponId::Shotgun);
        source.give_ammo(AmmoType::Buckshot, 9);
        source.apply_player_damage(28.0, DamageType::Bullet);
        source.give_player_armor(40.0);
        source.apply_player_damage(15.0, DamageType::Bullet);
        let expected = source.export_carry();
        app.combat.apply_carry(&expected);

        app.begin_changelevel("d1_trainstation_02", "trainstation_01_to_02");
        assert!(app.transition_active());
        assert_eq!(app.transition_alpha(), Some(0.0));
        let mut loaded_frame = None;
        for frame in 0..180 {
            app.advance_transition(1.0 / 60.0);
            if loaded_frame.is_none()
                && app.ui.menu.map_name.as_deref() == Some("d1_trainstation_02")
            {
                loaded_frame = Some(frame);
            }
            if !app.transition_active() {
                break;
            }
        }
        assert!(
            loaded_frame.is_some_and(|frame| frame >= 10),
            "fade-out should delay the map load, loaded at {loaded_frame:?}"
        );
        assert!(!app.transition_active(), "fade-in completes");
        assert_eq!(app.ui.menu.map_name.as_deref(), Some("d1_trainstation_02"));
        assert!(
            app.title.contains("d1_trainstation_02.bsp"),
            "{}",
            app.title
        );
        assert!(app.scene_epoch > epoch_before, "scene epoch bumped");
        assert!(app.collision.brush_count() > 0);
        let gameplay = app.gameplay.as_ref().expect("destination gameplay");
        assert!(gameplay.entities().entities().len() > 1000);
        // Player landed at the destination landmark trainstation_01_to_02.
        let landmark = Vec3::new(-4256.0, 0.0, -8.0);
        assert!(
            (app.player.state.position - landmark).length() < 80.0,
            "player pos {:?} not near landmark {landmark:?}",
            app.player.state.position
        );
        let snap = app.combat.snapshot();
        assert!((snap.health - expected.health).abs() < 1e-4, "{snap:?}");
        assert!((snap.armor - expected.armor).abs() < 1e-4, "{snap:?}");
        assert_eq!(snap.owned, expected.owned);
        assert_eq!(snap.clip, expected.clips[WeaponId::Pistol.index()]);
        assert_eq!(
            snap.reserve,
            expected.ammo[AmmoType::Pistol.index()],
            "pistol reserve preserved"
        );
        // Destination interactables are live (66 props in d1_trainstation_02).
        let summary = interact_summary(gameplay).expect("destination interact");
        assert!(summary.props_total > 30, "props {}", summary.props_total);
        // Pickup events flow through Gameplay -> AppCombat + HUD toast.
        let view = player_view_at(app.player.state.position);
        {
            let gameplay = app.gameplay.as_mut().unwrap();
            gameplay.interact_mut().unwrap().world_mut().spawn_pickup(
                PickupKind::HealthKit,
                view.position,
                [0.0; 3],
            );
            gameplay.step(1.0 / 60.0, view, &app.collision);
        }
        app.process_interact_events(1.0 / 60.0);
        let healed = app.combat.snapshot();
        assert!(
            healed.health > snap.health,
            "medkit pickup should heal after transition: {} -> {}",
            snap.health,
            healed.health
        );
        assert!(app.ui.hud.toast.is_some(), "pickup toast shown on HUD");
    }

    #[test]
    fn async_map_load_reports_progress_and_app_swaps_map_safely() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping async map load orchestration test");
            return;
        };
        let Some(path) = crate::resolve_map(Some(&root), "d1_trainstation_02").ok() else {
            eprintln!("d1_trainstation_02 missing: skipping async map load test");
            return;
        };
        let flags = crate::loading::MapLoadFlags {
            content: Some(root.clone()),
            no_textures: true,
            no_sky: true,
            no_fog: true,
            no_particles: true,
            no_sprites: true,
            detailed_stats: false,
            enable_cull: false,
        };
        let request =
            crate::loading::MapLoadRequest::new(path, "d1_trainstation_02".to_string(), flags)
                .with_no_entities(true);
        let mut active = crate::loading::spawn_map_load(
            request,
            crate::loading::LoadKind::StartupGame {
                campaign_start_chapter: None,
                fly: false,
                position: None,
                angles: None,
            },
            true,
        )
        .expect("spawn loader");
        let mut max_progress = 0.0f32;
        let mut saw_partial = false;
        let mut completion = None;
        let deadline = Instant::now() + std::time::Duration::from_secs(120);
        while Instant::now() < deadline {
            if let Some(done) = active.poll(1.0 / 60.0) {
                // Progress messages (including the final Done=1.0) are
                // drained before Finished; the overlay state must be complete.
                assert!(
                    active.state.is_complete(),
                    "overlay target did not reach completion before finish: {}",
                    active.state.target_progress()
                );
                max_progress = max_progress.max(active.state.target_progress());
                completion = Some(done);
                break;
            }
            let progress = active.state.target_progress();
            assert!(
                progress >= max_progress - 1e-4,
                "loading progress must be monotonic: {max_progress} -> {progress}"
            );
            max_progress = progress;
            saw_partial |= progress > 0.0 && progress < 1.0;
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let completion = completion.expect("async load timed out");
        assert!(
            saw_partial,
            "loader should report intermediate progress stages, max={max_progress}"
        );
        assert_eq!(max_progress, 1.0, "progress reaches completion");
        match completion {
            crate::loading::LoadCompletion::Map(Ok(result)) => {
                assert_eq!(result.label, "d1_trainstation_02");
                assert!(
                    !result.loaded.scene.chunks.is_empty(),
                    "loaded map has scene chunks"
                );
            }
            crate::loading::LoadCompletion::Map(Err(e)) => panic!("async load failed: {e}"),
            _ => panic!("unexpected load completion kind"),
        }

        // App-level swap through the async runtime-map path (headless app:
        // no renderer/window) completes with the destination map installed.
        let mut app = make_test_app("d1_trainstation_01", Some(root.as_path()));
        let epoch_before = app.scene_epoch;
        app.start_runtime_map_load("d1_trainstation_02", false)
            .expect("start async runtime map load");
        let deadline = Instant::now() + std::time::Duration::from_secs(120);
        while app.loading.is_some() && Instant::now() < deadline {
            app.poll_map_load(1.0 / 60.0);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(app.loading.is_none(), "runtime map load timed out");
        assert_eq!(app.ui.menu.map_name.as_deref(), Some("d1_trainstation_02"));
        assert!(
            app.title.contains("d1_trainstation_02.bsp"),
            "{}",
            app.title
        );
        assert!(app.scene_epoch > epoch_before, "scene cache epoch bumped");
        assert!(app.collision.brush_count() > 0);
        assert!(app.ui.error_banner.is_none());
    }

    #[test]
    fn trainstation_01_ragdoll_and_breakable_despawn_with_view_and_physics_cleanup() {
        use crate::gameplay::GameplayOptions;
        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping trainstation despawn probe");
            return;
        };
        let db = open_db();
        let collision = CollisionWorld::from_bytes(&bytes).expect("collision");
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            db.as_ref(),
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");
        gameplay.init_physics(&collision);

        // ---- Ragdoll: kill an NPC, keep it in view, then look away/back.
        let victim = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|n| n.alive && engine_ai::config_for(n.class).ragdoll)
            .cloned()
            .expect("trainstation_01 usable NPC");
        let victim_pos = victim.position;
        let view_at_victim = gameplay::PlayerView {
            position: victim_pos + Vec3::new(-80.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            eye: victim_pos + Vec3::new(-80.0, 0.0, 64.0),
            hull: crate::FEET_HULL_STANDING,
        };
        gameplay.set_view_forward(Vec3::X);
        let _ = gameplay.npc_world_mut().damage_npc(
            victim.id,
            &engine_ai::DamageInfo {
                amount: 500.0,
                attacker: Some(engine_ai::PLAYER_ID),
                attacker_position: Some(victim_pos + Vec3::new(120.0, 0.0, 40.0)),
                damage_type: 0,
                direction: Vec3::NEG_X,
            },
        );
        for _ in 0..4 {
            gameplay.step(0.1, view_at_victim, &collision);
        }
        assert!(
            gameplay
                .physics()
                .is_some_and(|physics| physics.ragdoll_count() >= 1),
            "killing an NPC spawns a physics ragdoll"
        );
        let bodies_with = gameplay.physics().unwrap().world.body_count();
        let colliders_with = gameplay.physics().unwrap().world.collider_count();
        // Visible for > min lifetime: ragdoll remains.
        for _ in 0..55 {
            gameplay.set_view_forward(Vec3::X);
            gameplay.step(0.1, view_at_victim, &collision);
        }
        assert!(
            !gameplay.is_npc_despawned(victim.id),
            "visible ragdoll must not despawn"
        );
        // Look away briefly, then back: unseen timer resets.
        for _ in 0..3 {
            gameplay.set_view_forward(Vec3::NEG_X);
            gameplay.step(0.1, view_at_victim, &collision);
        }
        gameplay.set_view_forward(Vec3::X);
        gameplay.step(0.1, view_at_victim, &collision);
        for _ in 0..8 {
            gameplay.set_view_forward(Vec3::NEG_X);
            gameplay.step(0.1, view_at_victim, &collision);
        }
        assert!(
            !gameplay.is_npc_despawned(victim.id),
            "brief look-away resets unseen grace"
        );
        // Continuous unseen time despawns ragdoll + frees physics/skinned state.
        for _ in 0..20 {
            gameplay.set_view_forward(Vec3::NEG_X);
            gameplay.step(0.1, view_at_victim, &collision);
        }
        assert!(
            gameplay.is_npc_despawned(victim.id),
            "ragdoll should despawn after unseen grace"
        );
        assert!(
            !gameplay.has_skinned_npc_state(victim.id),
            "skinned rig state removed on ragdoll despawn"
        );
        assert!(
            gameplay.physics().unwrap().world.body_count() < bodies_with,
            "ragdoll bodies freed"
        );
        assert!(
            gameplay.physics().unwrap().world.collider_count() < colliders_with,
            "ragdoll colliders freed"
        );

        // ---- Breakable crate: remains + debris persist in view then despawn
        // after look-away; persistent map props/stations stay intact.
        let (crate_index, crate_center, crate_model) = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .enumerate()
            .find(|(_, p)| p.alive && p.breakable.is_some() && p.model.contains("wood_crate001a"))
            .map(|(i, p)| (i, p.center, p.model.clone()))
            .expect("breakable wood crate on trainstation_01");
        let alive_before = gameplay
            .interact()
            .unwrap()
            .world()
            .props
            .iter()
            .filter(|p| p.alive)
            .count();
        let stations_before = gameplay.interact().unwrap().world().stations.len();
        let lethal = DamageEvent {
            target: engine_interact::interact_target_id(
                engine_interact::TargetCategory::Prop,
                crate_index,
            ),
            attacker_weapon: WeaponId::Shotgun,
            damage_type: DamageType::Buckshot,
            damage: 1000.0,
            position: crate_center,
            direction: Vec3::X,
            normal: Vec3::ZERO,
            distance: 80.0,
            secondary: false,
            explosive: false,
        };
        gameplay
            .interact_mut()
            .unwrap()
            .world_mut()
            .apply_target_damage(&lethal);
        assert!(
            !gameplay.interact().unwrap().world().remains.is_empty(),
            "broken {crate_model} leaves a broken remain"
        );
        assert!(
            !gameplay.interact().unwrap().world().debris.is_empty(),
            "broken {crate_model} spawns debris chunks"
        );
        let break_view = gameplay::PlayerView {
            position: crate_center + Vec3::new(-100.0, 0.0, -20.0),
            velocity: Vec3::ZERO,
            eye: crate_center + Vec3::new(-100.0, 0.0, 40.0),
            hull: crate::FEET_HULL_STANDING,
        };
        for _ in 0..2 {
            gameplay.set_view_forward(Vec3::X);
            gameplay.step(0.1, break_view, &collision);
        }
        assert!(
            gameplay.physics().unwrap().prop_body(crate_index).is_none(),
            "broken prop physics body removed"
        );
        assert!(
            !gameplay.interact().unwrap().world().remains.is_empty()
                && !gameplay.interact().unwrap().world().debris.is_empty(),
            "remains/debris remain while in view"
        );
        for _ in 0..55 {
            gameplay.set_view_forward(Vec3::NEG_X);
            gameplay.step(0.1, break_view, &collision);
        }
        let world = gameplay.interact().unwrap().world();
        assert!(
            world.remains.is_empty(),
            "remains despawn after look-away lifetime"
        );
        assert!(
            world.debris.is_empty(),
            "debris despawn after look-away lifetime"
        );
        let alive_after = world.props.iter().filter(|p| p.alive).count();
        assert_eq!(
            world.stations.len(),
            stations_before,
            "persistent map stations intact"
        );
        assert!(
            alive_after >= alive_before.saturating_sub(2) && alive_after > 100,
            "persistent map props intact ({alive_before} -> {alive_after})"
        );
    }

    #[test]
    fn campaign_start_resets_loadout_hud_and_viewmodel_then_pickups_restore_them() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping campaign start HUD/viewmodel test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_trainstation_01.bsp")
            .is_file()
        {
            eprintln!("HL2_DIR missing maps: skipping campaign start HUD/viewmodel test");
            return;
        }
        let content = Some(root.as_path());
        let mut app = make_test_app("d1_trainstation_01", content);
        let catalog = WeaponCatalog::load_from_content(&root);
        app.viewmodel =
            crate::viewmodel::ViewmodelController::from_catalog(&catalog, Some(&root), true);
        app.combat = crate::combat::AppCombat::new(catalog, true, false);
        app.sync_combat_hud_fields();
        let sandbox = app.combat.snapshot();
        assert!(sandbox.weapon.is_some(), "sandbox loadout has weapons");
        assert!(sandbox.has_suit, "sandbox HUD has health/suit");
        assert!(app.ui.hud.show_health);
        assert!(!app.ui.hud.weapon.is_empty());

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let save = std::env::temp_dir().join(format!(
            "source-rs-campaign-loadout-{}-{nanos}.json",
            std::process::id()
        ));
        app.campaign = crate::campaign::CampaignState::new(Some(&root), Some(&save));
        app.start_campaign(crate::campaign::CampaignStart::New)
            .expect("start campaign from menu/CLI path");
        assert!(app.campaign.active);
        assert_eq!(app.campaign.current_map, "d1_trainstation_01");
        let snap = app.combat.snapshot();
        assert!(snap.weapon.is_none(), "campaign start selects no weapon");
        assert!(snap.owned.iter().all(|owned| !owned));
        assert_eq!(snap.reserve, 0);
        assert!(!snap.has_suit, "campaign start has no HEV suit yet");
        assert_eq!(snap.health, 100.0);
        assert!(snap.alive, "internal health bookkeeping stays safe");
        assert!(!app.ui.hud.show_health, "health HUD hidden until suit");
        assert!(app.ui.hud.weapon.is_empty(), "weapon HUD hidden");
        assert_eq!(app.ui.hud.ammo_reserve, None, "no reserve ammo HUD");
        assert!(!app.ui.hud.crosshair);
        assert!(app.viewmodel.active_weapon().is_none());
        app.viewmodel.set_visible(true);
        assert!(!app.viewmodel.is_visible());

        // Pickups still work and update the HUD/viewmodel.
        let weapon = app
            .combat
            .apply_pickup(engine_interact::PickupKind::Weapon(WeaponId::Crowbar))
            .expect("crowbar pickup");
        assert!(weapon.text.contains("CROWBAR"), "{}", weapon.text);
        app.sync_combat_hud_fields();
        assert!(!app.ui.hud.weapon.is_empty());
        assert!(app.ui.hud.crosshair);
        let snap = app.combat.snapshot();
        app.viewmodel.update(0.016, &snap);
        assert_eq!(app.viewmodel.active_weapon(), Some(WeaponId::Crowbar));
        assert!(app.viewmodel.has_active_model());
        let suit = app
            .combat
            .apply_pickup(engine_interact::PickupKind::Suit)
            .expect("suit pickup");
        assert_eq!(suit.text, "HEV SUIT");
        app.sync_combat_hud_fields();
        assert!(app.ui.hud.show_health, "HEV suit unlocks health HUD");
        assert!(app.combat.snapshot().has_suit);
        let carry = app.combat.export_carry();
        assert!(carry.suit_equipped);

        // Starting a new campaign (e.g. menu PLAY again) resets to the
        // Chapter 1 start state regardless of the previous session.
        app.start_campaign(crate::campaign::CampaignStart::New)
            .expect("restart campaign");
        let snap = app.combat.snapshot();
        assert!(snap.weapon.is_none());
        assert!(!snap.has_suit);
        assert!(app.ui.hud.weapon.is_empty());
        assert!(!app.ui.hud.show_health);
        let _ = std::fs::remove_file(&save);
    }

    #[test]
    fn real_map_item_suit_weapon_and_ammo_pickups_update_campaign_hud_immediately() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping real item_suit pickup test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_trainstation_05.bsp")
            .is_file()
        {
            eprintln!("HL2_DIR missing d1_trainstation_05: skipping real item_suit pickup test");
            return;
        }
        let mut app = make_test_app("d1_trainstation_05", Some(root.as_path()));
        app.combat = crate::combat::AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        app.sync_combat_hud_fields();
        assert!(!app.ui.hud.crosshair);
        assert!(!app.ui.hud.show_health);
        assert!(app.ui.hud.weapon.is_empty());

        let suit = app
            .gameplay
            .as_ref()
            .unwrap()
            .interact()
            .unwrap()
            .world()
            .pickups
            .iter()
            .find(|pickup| pickup.kind == PickupKind::Suit)
            .cloned()
            .expect("shipped d1_trainstation_05 item_suit pickup");
        let view = player_view_at(suit.origin);
        app.player.state.position = suit.origin;
        app.gameplay
            .as_mut()
            .unwrap()
            .step(1.0 / 60.0, view, &app.collision);
        app.process_interact_events(1.0 / 60.0);
        let snap = app.combat.snapshot();
        assert!(snap.has_suit, "item_suit must equip the HEV suit");
        assert!(
            (snap.armor - 100.0).abs() < 1e-4,
            "suit grants armor: {snap:?}"
        );
        assert!(
            (snap.aux_power - 100.0).abs() < 1e-4,
            "suit initializes aux"
        );
        assert!(
            app.ui.hud.has_suit && app.ui.hud.show_health,
            "HUD updates immediately after suit pickup"
        );
        assert_eq!(app.ui.hud.armor, 100);
        assert!(
            !app.ui.hud.crosshair,
            "suit alone does not show a crosshair without a usable weapon"
        );
        let suit_alive = app
            .gameplay
            .as_ref()
            .unwrap()
            .interact()
            .unwrap()
            .world()
            .pickups
            .iter()
            .any(|pickup| pickup.id == suit.id && pickup.alive);
        assert!(!suit_alive, "collected item_suit is removed from the world");

        // Weapon + ammo pickups spawned in-world flow through the same
        // proximity pickup/combat/HUD path and restore crosshair/HUD.
        {
            let world = app
                .gameplay
                .as_mut()
                .unwrap()
                .interact_mut()
                .unwrap()
                .world_mut();
            world.spawn_pickup(
                PickupKind::Weapon(WeaponId::Pistol),
                view.position,
                [0.0; 3],
            );
        }
        app.gameplay
            .as_mut()
            .unwrap()
            .step(1.0 / 60.0, view, &app.collision);
        app.process_interact_events(1.0 / 60.0);
        let snap = app.combat.snapshot();
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert!(snap.clip > 0);
        assert!(app.ui.hud.crosshair, "weapon pickup restores crosshair");
        assert_eq!(app.ui.hud.weapon, snap.weapon_name);
        assert_eq!(app.ui.hud.ammo, snap.clip);

        {
            let world = app
                .gameplay
                .as_mut()
                .unwrap()
                .interact_mut()
                .unwrap()
                .world_mut();
            world.spawn_pickup(
                PickupKind::Ammo(AmmoType::Pistol, 30),
                view.position,
                [0.0; 3],
            );
        }
        app.gameplay
            .as_mut()
            .unwrap()
            .step(1.0 / 60.0, view, &app.collision);
        app.process_interact_events(1.0 / 60.0);
        let snap = app.combat.snapshot();
        assert_eq!(snap.reserve, 30, "ammo pickup adds reserve ammo");
        assert_eq!(app.ui.hud.ammo_reserve, Some(30));
    }

    #[test]
    fn campaign_changelevel_preserves_suit_weapons_ammo_into_empty_pickup_map() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping campaign changelevel carry test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_trainstation_01.bsp")
            .is_file()
            || !root
                .join("hl2")
                .join("maps")
                .join("d1_trainstation_02.bsp")
                .is_file()
        {
            eprintln!(
                "HL2_DIR missing trainstation maps: skipping campaign changelevel carry test"
            );
            return;
        }
        let content = Some(root.as_path());
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let save = std::env::temp_dir().join(format!(
            "source-rs-changelevel-carry-{}-{nanos}.json",
            std::process::id()
        ));
        let mut app = make_test_app("d1_trainstation_01", content);
        let mut campaign = crate::campaign::CampaignState::new(Some(&root), Some(&save));
        campaign.pending = Some(crate::campaign::PendingCampaignStart {
            chapter_hint: Some(0),
            show_card: false,
            visited_seed: None,
        });
        campaign.on_map_installed("d1_trainstation_01", &engine_campaign::MapFlow::default());
        app.campaign = campaign;
        assert!(app.campaign.active);
        assert_eq!(app.campaign.current_map, "d1_trainstation_01");
        app.combat = crate::combat::AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        app.combat
            .apply_pickup(PickupKind::Suit)
            .expect("suit pickup");
        app.combat
            .apply_pickup(PickupKind::Weapon(WeaponId::Pistol))
            .expect("pistol pickup");
        app.combat
            .apply_pickup(PickupKind::Ammo(AmmoType::Pistol, 30))
            .expect("pistol ammo pickup");
        app.combat.set_aux_power(57.0);
        app.sync_combat_hud_fields();
        let before = app.combat.snapshot();
        assert!(before.has_suit);
        assert_eq!(before.reserve, 30);
        assert!(app.ui.hud.crosshair);

        app.begin_changelevel("d1_trainstation_02", "trainstation_01_to_02");
        for _ in 0..240 {
            app.advance_transition(1.0 / 60.0);
            if !app.transition_active() {
                break;
            }
        }
        assert!(!app.transition_active(), "changelevel transition completes");
        assert_eq!(app.ui.menu.map_name.as_deref(), Some("d1_trainstation_02"));
        // Destination map d1_trainstation_02 ships no pickups at all, so the
        // carried loadout can only come from CombatCarry.
        let dest_summary = interact_summary(app.gameplay.as_ref().unwrap()).expect("interact");
        assert_eq!(
            dest_summary.pickups_alive, 0,
            "destination map must have an empty pickup inventory"
        );
        let snap = app.combat.snapshot();
        assert!(
            snap.has_suit,
            "HEV suit persisted across changelevel: {snap:?}"
        );
        assert!((snap.armor - before.armor).abs() < 1e-4);
        assert!((snap.aux_power - 57.0).abs() < 1e-4);
        assert!(snap.owned[WeaponId::Pistol.index()]);
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert_eq!(snap.reserve, 30);
        assert!(app.ui.hud.has_suit && app.ui.hud.show_health);
        assert_eq!(app.ui.hud.armor, before.armor.round() as i32);
        assert!(app.ui.hud.crosshair);
        assert!(!app.ui.hud.weapon.is_empty());
        let _ = std::fs::remove_file(&save);
    }

    #[test]
    fn async_changelevel_load_preserves_suit_weapons_ammo_carry() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping async changelevel carry test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_trainstation_01.bsp")
            .is_file()
            || !root
                .join("hl2")
                .join("maps")
                .join("d1_trainstation_02.bsp")
                .is_file()
        {
            eprintln!("HL2_DIR missing trainstation maps: skipping async changelevel carry test");
            return;
        }
        let mut app = make_test_app("d1_trainstation_01", Some(root.as_path()));
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let save = std::env::temp_dir().join(format!(
            "source-rs-async-changelevel-carry-{}-{nanos}.json",
            std::process::id()
        ));
        let mut campaign = crate::campaign::CampaignState::new(Some(&root), Some(&save));
        campaign.pending = Some(crate::campaign::PendingCampaignStart {
            chapter_hint: Some(0),
            show_card: false,
            visited_seed: None,
        });
        campaign.on_map_installed("d1_trainstation_01", &engine_campaign::MapFlow::default());
        app.campaign = campaign;
        app.combat = crate::combat::AppCombat::campaign_start(WeaponCatalog::builtin(), false);
        app.combat
            .apply_pickup(PickupKind::Suit)
            .expect("suit pickup");
        app.combat
            .apply_pickup(PickupKind::Weapon(WeaponId::Pistol))
            .expect("pistol pickup");
        app.combat
            .apply_pickup(PickupKind::Ammo(AmmoType::Pistol, 30))
            .expect("pistol ammo pickup");
        app.combat.set_aux_power(44.0);
        app.sync_combat_hud_fields();
        let expected = app.combat.export_carry();

        app.start_changelevel_load("d1_trainstation_02", "trainstation_01_to_02")
            .expect("start async changelevel load");
        let deadline = Instant::now() + std::time::Duration::from_secs(120);
        while app.loading.is_some() && Instant::now() < deadline {
            app.poll_map_load(1.0 / 60.0);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(app.loading.is_none(), "async changelevel load timed out");
        assert_eq!(app.ui.menu.map_name.as_deref(), Some("d1_trainstation_02"));
        let snap = app.combat.snapshot();
        assert!(snap.has_suit);
        assert!((snap.armor - expected.armor).abs() < 1e-4);
        assert!((snap.aux_power - expected.aux_power).abs() < 1e-4);
        assert_eq!(snap.weapon, Some(WeaponId::Pistol));
        assert_eq!(snap.owned, expected.owned);
        assert_eq!(snap.clip, expected.clips[WeaponId::Pistol.index()]);
        assert_eq!(snap.reserve, expected.ammo[AmmoType::Pistol.index()]);
        assert!(app.ui.hud.has_suit && app.ui.hud.show_health);
        assert_eq!(app.ui.hud.armor, expected.armor.round() as i32);
        assert!(app.ui.hud.crosshair);
        let _ = std::fs::remove_file(&save);
    }

    #[test]
    fn coast_01_spawns_pickups_weapons_stations_and_crates_without_db() {
        let Some(bytes) = load_map_bytes("d2_coast_01") else {
            eprintln!("HL2_DIR unset: skipping interact coast_01 test");
            return;
        };
        let gameplay = Gameplay::new(&bytes, None, "d2_coast_01").expect("gameplay");
        let summary = interact_summary(&gameplay).expect("interact");
        assert!(summary.props_total >= 50, "props {}", summary.props_total);
        assert!(
            summary.pickups_alive >= 10,
            "pickups {}",
            summary.pickups_alive
        );
        assert!(summary.pickups_spawned >= 10);
        assert!(summary.breakable_brushes >= 2);
        assert!(summary.props_breakable >= 1, "crates breakable");
        let world = gameplay.interact().unwrap().world();
        let kinds: Vec<PickupKind> = world.pickups.iter().map(|p| p.kind).collect();
        assert!(
            kinds
                .iter()
                .filter(|k| **k == PickupKind::HealthKit)
                .count()
                >= 4
        );
        assert!(kinds.contains(&PickupKind::Weapon(WeaponId::Shotgun)));
        assert!(kinds.contains(&PickupKind::Weapon(WeaponId::Smg1)));
        assert!(kinds.contains(&PickupKind::Weapon(WeaponId::Pistol)));
        assert!(kinds.contains(&PickupKind::Weapon(WeaponId::Crowbar)));
        assert!(kinds.contains(&PickupKind::Ammo(AmmoType::Smg1Grenade, 1)));
        assert_eq!(
            world
                .props
                .iter()
                .filter(|p| p.classname == "item_item_crate")
                .count(),
            2
        );
        // Placeholder models (no content db) still render instances.
        let mut gameplay = gameplay;
        let frame = gameplay.dynamic_frame_with_interact();
        assert!(
            frame.instances.len() >= summary.props_alive + summary.pickups_alive,
            "instances {}",
            frame.instances.len()
        );
        for instance in frame.instances {
            assert!((instance.model as usize) < frame.models.len());
            assert!(
                frame.models[instance.model as usize]
                    .key
                    .starts_with("placeholder:")
            );
        }
    }

    #[test]
    fn no_entities_map_load_disables_gameplay_and_interactables() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping no-entities test");
            return;
        };
        let path = root.join("hl2").join("maps").join("d1_trainstation_01.bsp");
        if !path.is_file() {
            return;
        }
        let loaded = crate::load_map_with_entities(
            &path, None, true, true, true, true, true, false, false, true, false,
        )
        .expect("load with no_entities");
        assert!(
            loaded.gameplay.is_none(),
            "--no-entities disables gameplay+interact"
        );
    }

    #[test]
    fn fade_state_machine_tracks_alpha_and_load_trigger() {
        let mut fade = TransitionFade::new("d1_trainstation_02", "trainstation_01_to_02");
        assert_eq!(fade.alpha(), 0.0);
        let mut loaded = false;
        for _ in 0..60 {
            if fade.advance(1.0 / 60.0) {
                loaded = true;
                break;
            }
        }
        assert!(loaded, "fade-out completes within ~0.25s");
        assert!(fade.alpha() > 0.99);
        fade.finish_load();
        assert!(fade.alpha() > 0.99);
        for _ in 0..60 {
            if fade.done() {
                break;
            }
            fade.advance(1.0 / 60.0);
        }
        assert!(fade.done());
        assert!(fade.alpha() < 0.01);
    }

    #[test]
    fn hl2_wooden_crates_swap_to_shipped_broken_models_in_dynamic_frame() {
        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping broken-model crate test");
            return;
        };
        let db = open_db();
        let mut gameplay =
            Gameplay::new(&bytes, db.as_ref(), "d1_trainstation_01").expect("gameplay");
        // Every shipped broken-model asset referenced by the recipes must
        // resolve from the real HL2 content database (no placeholder fallback).
        if let Some(db) = db.as_ref() {
            for source_model in [
                "models/props_junk/wood_crate001a.mdl",
                "models/props_junk/wood_crate002a.mdl",
                "models/props_junk/wood_pallet001a.mdl",
                "models/items/item_item_crate.mdl",
                "models/props_debris/wood_board05a.mdl",
            ] {
                let spec = engine_props::broken_model_spec(source_model).expect("wooden spec");
                for path in spec.required_models() {
                    let data = db
                        .read(path)
                        .unwrap_or_else(|e| panic!("missing {path}: {e}"));
                    assert!(!data.is_empty(), "empty broken model asset {path}");
                }
            }
        }
        let (crate_index, crate_model) = gameplay
            .interact()
            .expect("interact")
            .world()
            .props
            .iter()
            .enumerate()
            .find(|(_, p)| p.alive && p.breakable.is_some() && p.model.contains("wood_crate001a"))
            .map(|(i, p)| (i, p.model.clone()))
            .expect("breakable wood crate on trainstation_01");
        assert!(crate_model.contains("wood_crate001a"));
        let event = DamageEvent {
            target: engine_interact::interact_target_id(
                engine_interact::TargetCategory::Prop,
                crate_index,
            ),
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 50.0,
            position: Vec3::ZERO,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 1.0,
            secondary: false,
            explosive: false,
        };
        let result = gameplay
            .interact_mut()
            .expect("interact")
            .world_mut()
            .apply_target_damage(&event);
        assert!(result.killed, "crate must break");
        {
            let world = gameplay.interact().expect("interact").world();
            assert_eq!(world.remains.len(), 1, "crate leaves broken shell");
            assert_eq!(world.remains[0].model, engine_props::BROKEN_CRATE_SHELL);
            let chunk_models: Vec<&str> =
                world.debris.iter().filter_map(|d| d.model_path()).collect();
            assert_eq!(chunk_models.len(), 4);
            assert!(
                chunk_models
                    .iter()
                    .all(|m| m.contains("wood_crate001a_chunk"))
            );
            assert!(world.debris.iter().all(|d| d.model.is_some()));
        }
        let frame = gameplay.dynamic_frame_with_interact();
        let shell_key = format!("mdl:{}", engine_props::BROKEN_CRATE_SHELL);
        assert!(
            frame.models.iter().any(|m| m.key == shell_key),
            "broken crate shell must be a real loaded model"
        );
        assert!(
            frame.models.iter().any(|m| m
                .key
                .starts_with("mdl:models/props_junk/wood_crate001a_chunk")),
            "crate chunks must be real loaded models"
        );
        assert!(
            !frame
                .models
                .iter()
                .any(|m| m.key.contains("wood_crate001a_damagedmax")
                    && m.key.starts_with("placeholder")),
            "broken crate shell must not fall back to a placeholder"
        );
        // Repeat a short physics step and confirm the swapped shell stays.
        let collisions = CollisionWorld::empty();
        gameplay.step(
            1.0 / 60.0,
            player_view_at(Vec3::new(100000.0, 100000.0, 100000.0)),
            &collisions,
        );
        let frame = gameplay.dynamic_frame_with_interact();
        assert!(
            frame
                .instances
                .iter()
                .any(|i| { frame.models[i.model as usize].key == shell_key }),
            "broken crate shell is rendered after break"
        );
    }

    #[test]
    fn breakable_chunk_hiding_masks_only_broken_models_and_materialises_mask() {
        let owners = vec![None, Some(2), Some(3), None];
        let mut hidden = HashSet::new();
        let mut existing_mask = vec![true, true, true, true];
        assert!(!crate::apply_breakable_chunk_hiding(
            &owners,
            Some(&hidden),
            4,
            &mut existing_mask
        ));
        assert_eq!(existing_mask, vec![true, true, true, true]);
        hidden.insert(2);
        assert!(crate::apply_breakable_chunk_hiding(
            &owners,
            Some(&hidden),
            4,
            &mut existing_mask
        ));
        assert_eq!(existing_mask, vec![true, false, true, true]);
        // No existing mask (no-cull path): materialise all-visible except the
        // broken model's chunks and report that a mask must be passed.
        let mut fresh_mask = Vec::new();
        assert!(crate::apply_breakable_chunk_hiding(
            &owners,
            Some(&hidden),
            4,
            &mut fresh_mask
        ));
        assert_eq!(fresh_mask, vec![true, false, true, true]);
        // Mismatched/absent ownership never hides anything.
        let mut untouched = Vec::new();
        assert!(!crate::apply_breakable_chunk_hiding(
            &[],
            Some(&hidden),
            4,
            &mut untouched
        ));
        assert!(untouched.is_empty());
    }

    #[test]
    fn hl2_breakable_brush_breaks_collision_visuals_physics_and_outputs() {
        if load_map_bytes("d1_trainstation_01").is_none() {
            eprintln!("HL2_DIR unset: skipping breakable brush probe");
            return;
        }
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        if let Some(db) = open_db() {
            for material in [1u8, 2, 4] {
                for path in engine_interact::brush_debris_models(material) {
                    let data = db
                        .read(path)
                        .unwrap_or_else(|e| panic!("missing shipped brush debris {path}: {e}"));
                    assert!(!data.is_empty(), "empty shipped brush debris asset {path}");
                }
            }
        }
        let mut app = make_test_app("d1_trainstation_01", Some(root.as_path()));
        assert!(
            app.cull.is_some(),
            "tagged scene built with culling metadata"
        );
        assert_eq!(app.chunk_owners.len(), app.scene.chunks.len());
        assert!(
            app.chunk_owners.iter().any(|owner| owner.is_some()),
            "shipped map has tagged breakable brush chunks"
        );

        // Find a breakable brush with a solid non-world brush model and a
        // tagged scene chunk, plus a point solidly inside that brush model.
        let chosen = {
            let world = app
                .gameplay
                .as_ref()
                .expect("gameplay")
                .interact()
                .expect("interact")
                .world();
            let mut found = None;
            'search: for (index, brush) in world.breakables.iter().enumerate() {
                let Some(model) = brush.model_index else {
                    continue;
                };
                if !app.chunk_owners.contains(&Some(model)) {
                    continue;
                }
                let (mins, maxs) = brush.world_aabb();
                for ix in 0..=8u8 {
                    for iy in 0..=8u8 {
                        for iz in 0..=8u8 {
                            let p = Vec3::new(
                                mins.x + (maxs.x - mins.x) * f32::from(ix) / 8.0,
                                mins.y + (maxs.y - mins.y) * f32::from(iy) / 8.0,
                                mins.z + (maxs.z - mins.z) * f32::from(iz) / 8.0,
                            );
                            let hits = app.collision.debug_hits(Hull::POINT, p, p);
                            if !hits.is_empty()
                                && hits.iter().all(|hit| {
                                    hit.model_index == model
                                        && hit.source
                                            == engine_world::collision::CollisionSource::Brush
                                })
                            {
                                found = Some((
                                    index,
                                    model,
                                    p,
                                    brush.entity,
                                    brush.material,
                                    brush.classname.clone(),
                                ));
                                break 'search;
                            }
                        }
                    }
                }
            }
            found
        };
        let Some((brush_index, model, point, entity, _material, _classname)) = chosen else {
            panic!(
                "no breakable brush in d1_trainstation_01 has both tagged visual chunks and isolated solid collision"
            );
        };
        let owner_chunks: Vec<usize> = app
            .chunk_owners
            .iter()
            .enumerate()
            .filter_map(|(index, owner)| (*owner == Some(model)).then_some(index))
            .collect();
        assert!(
            !owner_chunks.is_empty(),
            "breakable brush *{model} must own visual chunks"
        );

        // Pre-break: the collision point is solid/blocked.
        let pre_hits = app.collision.debug_hits(Hull::POINT, point, point);
        assert!(
            pre_hits.iter().any(|hit| hit.model_index == model),
            "pre-break point must be inside breakable brush *{model}: {pre_hits:?}"
        );
        let pre_trace = app.collision.sweep(Hull::POINT, point, point);
        assert!(pre_trace.startsolid, "pre-break brush blocks collision");
        let physics_brushes_before = app
            .gameplay
            .as_ref()
            .expect("gameplay")
            .physics()
            .expect("physics runtime")
            .static_report()
            .brushes;
        assert!(physics_brushes_before > 0);
        let instances_before = {
            let frame = app
                .gameplay
                .as_mut()
                .expect("gameplay")
                .dynamic_frame_with_interact();
            frame.instances.len()
        };

        // Break the brush through the interact damage path.
        let event = DamageEvent {
            target: engine_interact::interact_target_id(
                engine_interact::TargetCategory::BreakableBrush,
                brush_index,
            ),
            attacker_weapon: WeaponId::Crowbar,
            damage_type: DamageType::Club,
            damage: 1000.0,
            position: point,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 1.0,
            secondary: false,
            explosive: false,
        };
        let result = app
            .gameplay
            .as_mut()
            .expect("gameplay")
            .interact_mut()
            .expect("interact")
            .world_mut()
            .apply_target_damage(&event);
        assert!(result.killed, "breakable brush *{model} breaks");
        let far = player_view_at(Vec3::new(100000.0, 100000.0, 100000.0));
        app.gameplay
            .as_mut()
            .expect("gameplay")
            .step(1.0 / 60.0, far, &app.collision);

        // Collision: disabled model skipped by direct queries and by Rapier.
        assert!(app.collision.is_brush_model_disabled(model));
        let post_hits = app.collision.debug_hits(Hull::POINT, point, point);
        assert!(
            post_hits.iter().all(|hit| hit.model_index != model),
            "disabled brush *{model} must not appear in collision hits: {post_hits:?}"
        );
        let post_trace = app.collision.sweep(Hull::POINT, point, point);
        assert!(
            !post_trace.startsolid,
            "post-break point must be passable: {post_trace:?}"
        );
        let physics_brushes_after = app
            .gameplay
            .as_ref()
            .expect("gameplay")
            .physics()
            .expect("physics runtime")
            .static_report()
            .brushes;
        assert!(
            physics_brushes_after < physics_brushes_before,
            "Rapier static brush colliders for *{model} must be removed ({physics_brushes_before} -> {physics_brushes_after})"
        );

        // Visual: tagged chunks hidden via both no-cull mask materialisation
        // and combined with the real PVS/frustum mask; other chunks stay.
        let hidden_models = app
            .gameplay
            .as_ref()
            .expect("gameplay")
            .broken_brush_models();
        assert!(
            hidden_models.is_some_and(|models| models.contains(&model)),
            "InteractWorld records broken brush model *{model}"
        );
        let mut fresh_mask = Vec::new();
        let hidden = crate::apply_breakable_chunk_hiding(
            &app.chunk_owners,
            hidden_models,
            app.scene.chunks.len(),
            &mut fresh_mask,
        );
        assert!(hidden, "broken brush chunks must be hidden");
        assert_eq!(fresh_mask.len(), app.scene.chunks.len());
        for index in &owner_chunks {
            assert!(
                !fresh_mask[*index],
                "broken brush chunk {index} must be hidden"
            );
        }
        assert!(
            fresh_mask.iter().any(|visible| *visible),
            "non-broken scene chunks remain visible"
        );
        let camera = engine_core::scene::Camera {
            eye: point,
            forward: Vec3::X,
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 16.0 / 9.0,
            znear: 0.5,
            zfar: 20000.0,
        };
        let mut cull_mask = Vec::new();
        let mut cull_stats = engine_world::CullFrameStats::default();
        let cull_enabled = crate::compute_visible_mask(
            app.cull.as_ref(),
            &app.chunk_rules,
            app.scene.chunks.len(),
            &camera,
            &mut cull_mask,
            &mut cull_stats,
        );
        assert!(cull_enabled, "tagged scene culling enabled");
        assert_eq!(cull_mask.len(), app.scene.chunks.len());
        let hidden = crate::apply_breakable_chunk_hiding(
            &app.chunk_owners,
            hidden_models,
            app.scene.chunks.len(),
            &mut cull_mask,
        );
        assert!(hidden);
        for index in &owner_chunks {
            assert!(
                !cull_mask[*index],
                "broken brush chunk {index} must be hidden in culled mask"
            );
        }

        // Break debris renders through the dynamic frame.
        let debris_count = app
            .gameplay
            .as_ref()
            .expect("gameplay")
            .interact()
            .expect("interact")
            .world()
            .debris
            .len();
        assert!(debris_count > 0, "breakable brush spawns break debris");
        let instances_after = {
            let frame = app
                .gameplay
                .as_mut()
                .expect("gameplay")
                .dynamic_frame_with_interact();
            frame.instances.len()
        };
        assert!(
            instances_after >= instances_before + debris_count,
            "dynamic frame renders break debris ({instances_before} -> {instances_after}, debris {debris_count})"
        );

        // OnBreak output fired exactly once and the pending collision queue
        // drained; stepping again keeps broken state/collision/visibility.
        let onbreak_count = |app: &crate::App| {
            app.gameplay
                .as_ref()
                .expect("gameplay")
                .event_log()
                .iter()
                .filter(|event| {
                    matches!(
                        event,
                        crate::gameplay::GameplayEvent::EntityOutput {
                            caller,
                            output,
                            ..
                        } if *caller == entity && output == "OnBreak"
                    )
                })
                .count()
        };
        assert_eq!(onbreak_count(&app), 1, "OnBreak fires once");
        assert!(
            app.gameplay
                .as_mut()
                .expect("gameplay")
                .interact_mut()
                .expect("interact")
                .world_mut()
                .take_pending_brush_breaks()
                .is_empty(),
            "collision sync consumed the pending break"
        );
        assert!(
            app.gameplay
                .as_ref()
                .expect("gameplay")
                .dump_entities()
                .contains("broken=true")
        );
        for _ in 0..10 {
            let far = player_view_at(Vec3::new(100000.0, 100000.0, 100000.0));
            app.gameplay
                .as_mut()
                .expect("gameplay")
                .step(1.0 / 120.0, far, &app.collision);
        }
        assert!(app.collision.is_brush_model_disabled(model));
        assert!(
            app.collision
                .debug_hits(Hull::POINT, point, point)
                .iter()
                .all(|hit| hit.model_index != model)
        );
        assert!(!app.collision.sweep(Hull::POINT, point, point).startsolid);
        let still_hidden = {
            let world = app
                .gameplay
                .as_ref()
                .expect("gameplay")
                .interact()
                .expect("interact")
                .world();
            world.broken_brush_models().contains(&model)
        };
        assert!(still_hidden, "broken brush state persists after stepping");
        let mut persisted_mask = Vec::new();
        assert!(crate::apply_breakable_chunk_hiding(
            &app.chunk_owners,
            app.gameplay
                .as_ref()
                .expect("gameplay")
                .broken_brush_models(),
            app.scene.chunks.len(),
            &mut persisted_mask
        ));
        for index in &owner_chunks {
            assert!(!persisted_mask[*index]);
        }
        assert_eq!(onbreak_count(&app), 1, "no duplicate OnBreak outputs");
        let again = app
            .gameplay
            .as_mut()
            .expect("gameplay")
            .interact_mut()
            .expect("interact")
            .world_mut()
            .apply_target_damage(&event);
        assert_eq!(again.damage_dealt, 0.0);
        assert!(!again.killed);
        assert!(
            app.gameplay
                .as_mut()
                .expect("gameplay")
                .interact_mut()
                .expect("interact")
                .world_mut()
                .take_pending_brush_breaks()
                .is_empty(),
            "re-damaging a broken brush does not re-queue collision sync"
        );
        assert_eq!(onbreak_count(&app), 1);
    }

    #[test]
    fn app_story_events_sync_template_spawned_airboat_into_vehicle_runtime() {
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            eprintln!("HL2_DIR unset: skipping app template vehicle sync test");
            return;
        };
        if !root
            .join("hl2")
            .join("maps")
            .join("d1_canals_05.bsp")
            .is_file()
        {
            eprintln!("d1_canals_05 unavailable: skipping app template vehicle sync test");
            return;
        }
        let mut app = make_test_app("d1_canals_05", Some(root.as_path()));
        let tmpl = app
            .gameplay
            .as_ref()
            .expect("gameplay")
            .entities()
            .find_by_name("template_airboat")[0];
        let gameplay = app.gameplay.as_mut().expect("gameplay");
        // Before ForceSpawn, the latent source fallback is visible as one boat.
        assert_eq!(app.vehicles.len(), 1);
        gameplay.entities_mut().accept_input(
            tmpl,
            "ForceSpawn",
            "",
            engine_entities::PLAYER_ENTITY,
            engine_entities::PLAYER_ENTITY,
        );
        let view = gameplay::PlayerView {
            position: app.player.state.position,
            velocity: Vec3::ZERO,
            eye: app.player.state.eye_position(),
            hull: FEET_HULL,
        };
        gameplay.step(1.0 / 120.0, view, &app.collision);
        let clone_id = gameplay
            .spawned_template_entities()
            .iter()
            .copied()
            .find(|id| {
                gameplay
                    .entities()
                    .entity(*id)
                    .is_some_and(|e| e.classname == "prop_vehicle_airboat")
            })
            .expect("template_airboat ForceSpawn spawned airboat clone");
        app.process_story_events(0.0);
        assert_eq!(app.vehicles.len(), 1, "fallback replaced by spawned clone");
        assert_eq!(app.vehicles.vehicles()[0].entity, Some(clone_id));
    }
}
