//! Gameplay slice: entity runtime + NPC AI + story events for the app.
//!
//! Owns an [`engine_entities::EntitySystem`] and an
//! [`engine_ai::NpcWorld`], spawns NPCs from map entities, feeds the player
//! pose/collision into fixed-step ticks, applies damage/heal side effects to a
//! small player health model, logs `[gameplay] ...` console lines and keeps
//! a bounded event log + snapshot for future HUD/console use.
//!
//! It also prepares the dynamic model frame (`engine-render`) for the NPCs:
//! real MDL LOD0 static meshes when the content DB is available, otherwise
//! coloured placeholder boxes derived from each class's collision hull.

use std::collections::HashMap;

use engine_ai::{
    AiTickInput, AttackKind, DamageInfo, NavGraph, NpcClass, NpcEvent, NpcWorld, PlayerTarget,
    config_for,
};
use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_core::scene::TextureData;
use engine_entities::{
    EntityEvent, EntityState, EntitySystem, NpcActor, PLAYER_ENTITY, PlayerActor, TickContext,
};
use engine_interact::{InteractEvent, Vitals};
use engine_render::{DynamicModel, DynamicModelFrame, DynamicModelInstance, DynamicModelMesh};
use engine_story::{StoryEvent, StoryNpc, StoryPlayer, StoryRuntime, StoryTickContext};
use engine_world::CollisionWorld;
use glam::{Mat4, Vec3};

use crate::interact;

/// Maximum console `[gameplay] io: ...` lines emitted before suppressing them.
const MAX_IO_LOG_LINES: usize = 250;
/// Maximum entries retained in the public gameplay event log.
const MAX_EVENT_LOG: usize = 512;
/// Initial player health for the sandbox slice.
pub const PLAYER_MAX_HEALTH: f32 = 100.0;

/// Player pose sampled by gameplay each fixed step (feet origin + feet hull).
#[derive(Debug, Clone, Copy)]
pub struct PlayerView {
    pub position: Vec3,
    pub velocity: Vec3,
    pub eye: Vec3,
    pub hull: Hull,
}

/// Console/UI-facing event log entries.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum GameplayEvent {
    EntityOutput {
        caller: EntityId,
        caller_name: String,
        output: String,
        target: String,
        input: String,
        param: String,
        delay: f32,
    },
    ChangeLevel {
        map: String,
        landmark: String,
    },
    PlayerHurt {
        amount: f32,
        damage_type: i32,
        source: String,
        health_after: f32,
    },
    PlayerInput {
        input: String,
        param: String,
    },
    NpcAttack {
        npc: EntityId,
        name: String,
        kind: AttackKind,
        damage: f32,
        health_after: f32,
    },
    NpcDamaged {
        npc: EntityId,
        name: String,
        amount: f32,
        health: f32,
    },
    NpcDied {
        npc: EntityId,
        class: String,
        name: String,
        position: [f32; 3],
        killer: Option<EntityId>,
    },
    NpcState {
        npc: EntityId,
        name: String,
        state: String,
    },
    NpcInput {
        npc: EntityId,
        name: String,
        input: String,
        param: String,
    },
    Voice {
        npc: EntityId,
        name: String,
        concept: String,
    },
    Interact {
        text: String,
    },
    BreakableBroken {
        entity: EntityId,
        classname: String,
        position: [f32; 3],
        brush: bool,
        is_crate: bool,
    },
    /// Story runtime event summary line (dialogue, sequence, fade, ...).
    Story {
        text: String,
    },
}

/// Public summary snapshot for HUD/console integration.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct GameplaySnapshot {
    pub time: f32,
    pub player_health: f32,
    pub player_alive: bool,
    pub objective: String,
    pub last_change_level: Option<(String, String)>,
    pub entity_count: usize,
    pub logic_auto_count: usize,
    pub relay_count: usize,
    pub trigger_count: usize,
    pub door_count: usize,
    pub counter_count: usize,
    pub case_count: usize,
    pub npc_total: usize,
    pub npc_alive: usize,
    pub npc_states: Vec<(EntityId, String, String, [f32; 3], f32)>, // id, class, state, pos, hp
    pub ai_graph_nodes: usize,
    pub map_spawn_outputs: usize,
    pub io_log_lines: usize,
    pub event_log_len: usize,
    pub interact_props_total: usize,
    pub interact_props_alive: usize,
    pub interact_props_breakable: usize,
    pub interact_pickups_alive: usize,
    pub interact_pickups_collected: usize,
    pub interact_stations: usize,
    pub interact_breakable_brushes: usize,
    pub interact_props_broken: usize,
    pub interact_brushes_broken: usize,
}

#[allow(dead_code)]
pub struct Gameplay {
    entities: EntitySystem,
    npc_world: NpcWorld,
    player_health: f32,
    objective: String,
    last_change_level: Option<(String, String)>,
    event_log: Vec<GameplayEvent>,
    io_log_lines: usize,
    map_spawn_outputs: usize,
    ai_graph_nodes: usize,
    // Dynamic-model rendering assets for NPCs.
    model_assets: Vec<DynamicModel>,
    placeholder_indices: [u32; 4],
    npc_model_indices: Vec<u32>,
    model_instances: Vec<DynamicModelInstance>,
    loaded_real_models: usize,
    placeholder_models_used: usize,
    startup_outputs_fired: usize,
    // Interactable map entities (new module/crate) + their app bridge state.
    interact: Option<interact::InteractRuntime>,
    pending_changelevel: Option<(String, String)>,
    app_interact_events: Vec<InteractEvent>,
    use_held: bool,
    combat_health: f32,
    combat_armor: f32,
    pending_player_push: Vec3,
    // Story / sequence / environment runtime + app event queue.
    story: StoryRuntime,
    app_story_events: Vec<StoryEvent>,
    story_log_lines: usize,
    story_player_forward: Vec3,
    // Simulated weapon projectile visuals (placeholder dynamic models).
    projectile_model_indices: [u32; 4],
    projectile_instances: Vec<DynamicModelInstance>,
}

#[allow(dead_code)]
impl Gameplay {
    /// Build the gameplay slice for a map. `db` supplies the `.ain` node
    /// graph and NPC MDL/VMT/VTF assets; without it NPCs render as coloured
    /// placeholder boxes and navigation falls back to direct chase segments.
    pub fn new(
        map_bytes: &[u8],
        db: Option<&engine_assets::AssetDb>,
        map_name: &str,
    ) -> anyhow::Result<Self> {
        let entities = EntitySystem::from_map_bytes(map_bytes)?;
        let mut npc_world = NpcWorld::new();

        let mut ai_graph_nodes = 0usize;
        if let Some(db) = db {
            let graph_path = format!("maps/graphs/{}.ain", map_name.to_ascii_lowercase());
            match db.read(&graph_path) {
                Ok(bytes) => match asset_ain::parse(&bytes) {
                    Ok(graph) => {
                        ai_graph_nodes = graph.nodes.len();
                        let links = graph.links.len();
                        eprintln!(
                            "[gameplay] ai graph: {} nodes, {} links ({})",
                            ai_graph_nodes, links, graph_path
                        );
                        npc_world.set_graph(NavGraph::new(graph));
                    }
                    Err(e) => {
                        eprintln!("[gameplay] warning: failed to parse {graph_path}: {e}");
                    }
                },
                Err(_) => {
                    eprintln!(
                        "[gameplay] warning: no .ain node graph for map '{map_name}'; NPCs use direct chase fallback"
                    );
                }
            }
        } else {
            eprintln!(
                "[gameplay] no content db: NPC navigation falls back to direct chase segments"
            );
        }

        // Spawn supported NPC entities from the map entity list.
        let mut class_counts: HashMap<NpcClass, usize> = HashMap::new();
        for entity in entities.entities() {
            let Some(class) = NpcClass::from_classname(&entity.classname) else {
                continue;
            };
            let model = entity
                .key_str("model")
                .map(|m| m.trim())
                .filter(|m| !m.is_empty());
            if npc_world
                .spawn_from_classname(
                    entity.id,
                    &entity.classname,
                    entity.world_origin,
                    entity.angles[1],
                    model,
                    &entity.targetname,
                )
                .is_some()
            {
                *class_counts.entry(class).or_default() += 1;
            }
        }
        let npc_count = npc_world.npcs().len();
        if npc_count > 0 {
            let summary: Vec<String> = [
                NpcClass::Zombie,
                NpcClass::Combine,
                NpcClass::Headcrab,
                NpcClass::Antlion,
            ]
            .iter()
            .filter_map(|c| class_counts.get(c).map(|n| format!("{}={}", c.label(), n)))
            .collect();
            eprintln!(
                "[gameplay] spawned {npc_count} NPC(s): {}",
                summary.join(", ")
            );
        } else {
            eprintln!("[gameplay] spawned 0 supported NPCs (zombie/combine_s/headcrab/antlion)");
        }

        // Class summary + logic entity counts.
        let snapshot_counts = count_entities(&entities);
        eprintln!(
            "[gameplay] entities: {} parsed (logic_auto={}, logic_relay={}, logic_timer={}, math_counter={}, logic_case={}, triggers={}, doors={}, buttons={})",
            entities.entities().len(),
            snapshot_counts.auto,
            snapshot_counts.relay,
            snapshot_counts.timer,
            snapshot_counts.counter,
            snapshot_counts.case,
            snapshot_counts.triggers,
            snapshot_counts.doors,
            snapshot_counts.buttons,
        );

        // Build placeholder models (always available, no content required).
        let mut model_assets: Vec<DynamicModel> = Vec::new();
        let mut placeholder_indices = [0u32; 4];
        for class in all_classes() {
            let index = model_assets.len() as u32;
            model_assets.push(placeholder_model(class));
            placeholder_indices[class_slot(class)] = index;
        }
        let mut npc_model_indices: Vec<u32> = Vec::with_capacity(npc_count);
        let mut loaded_real_models = 0usize;
        let mut placeholder_models_used = 0usize;

        // Resolve the model for each spawned NPC (real MDL when content is
        // available, else its class placeholder).
        let mut path_to_index: HashMap<String, u32> = HashMap::new();
        for npc in npc_world.npcs() {
            let key = normalize_model_key(&npc.model);
            if let Some(&index) = path_to_index.get(&key) {
                npc_model_indices.push(index);
                continue;
            }
            let real = db.and_then(|db| build_real_model(db, &npc.model));
            match real {
                Some(model) => {
                    let index = model_assets.len() as u32;
                    model_assets.push(model);
                    path_to_index.insert(key, index);
                    loaded_real_models += 1;
                    npc_model_indices.push(index);
                }
                None => {
                    let placeholder = placeholder_indices[class_slot(npc.class)];
                    path_to_index.insert(key, placeholder);
                    placeholder_models_used += 1;
                    npc_model_indices.push(placeholder);
                }
            }
        }
        if npc_count > 0 {
            eprintln!(
                "[gameplay] npc models: {} real MDL model(s) loaded, {} placeholder fallback(s) for {} NPC(s)",
                loaded_real_models, placeholder_models_used, npc_count
            );
        }

        // Spawn interactable map entities and load their dynamic models into
        // the shared palette (after NPC models so existing indices are stable).
        let interact = interact::InteractRuntime::new(&entities, db, &mut model_assets);

        // Story / sequence / environment runtime built from the parsed map
        // entities (scripted sequences, env hooks, logic extras, triggers).
        let story = StoryRuntime::with_map(&entities, map_name);
        let story_counts = story
            .class_counts()
            .into_iter()
            .map(|(name, count)| format!("{name}={count}"))
            .collect::<Vec<_>>()
            .join(", ");
        eprintln!(
            "[story] map {}: {} story entities ({}); chapter={:?} objective={:?}",
            if map_name.is_empty() { "-" } else { map_name },
            story.state_count(),
            story_counts,
            story.chapter().map(|c| c.title),
            story.objective(),
        );

        // Placeholder dynamic models for simulated weapon projectiles.
        let projectile_specs: [(&str, [f32; 3], f32); 4] = [
            ("placeholder:proj_grenade", [0.36, 0.42, 0.30], 5.0),
            ("placeholder:proj_rocket", [0.78, 0.46, 0.20], 6.0),
            ("placeholder:proj_energy_orb", [0.25, 0.72, 1.0], 8.0),
            ("placeholder:proj_smg_grenade", [0.42, 0.44, 0.30], 4.0),
        ];
        let mut projectile_model_indices = [0u32; 4];
        for (slot, (key, color, half)) in projectile_specs.iter().enumerate() {
            let (positions, normals, uv, indices) =
                box_mesh(Vec3::splat(-*half), Vec3::splat(*half));
            projectile_model_indices[slot] = model_assets.len() as u32;
            model_assets.push(DynamicModel {
                key: (*key).to_string(),
                revision: 1,
                meshes: vec![DynamicModelMesh {
                    material: (*key).to_string(),
                    positions,
                    normals,
                    uv,
                    indices,
                    texture: None,
                    color: *color,
                }],
            });
        }

        let mut game = Self {
            entities,
            npc_world,
            player_health: PLAYER_MAX_HEALTH,
            objective: String::new(),
            last_change_level: None,
            event_log: Vec::new(),
            io_log_lines: 0,
            map_spawn_outputs: 0,
            ai_graph_nodes,
            model_assets,
            placeholder_indices,
            npc_model_indices,
            model_instances: Vec::new(),
            loaded_real_models,
            placeholder_models_used,
            startup_outputs_fired: 0,
            interact: Some(interact),
            pending_changelevel: None,
            app_interact_events: Vec::new(),
            use_held: false,
            combat_health: PLAYER_MAX_HEALTH,
            combat_armor: 0.0,
            pending_player_push: Vec3::ZERO,
            story,
            app_story_events: Vec::new(),
            story_log_lines: 0,
            story_player_forward: Vec3::X,
            projectile_model_indices,
            projectile_instances: Vec::new(),
        };
        game.collect_story_events();
        // Spawn-time map logic: logic_auto fires OnNewGame/OnMapSpawn on its
        // first think (time 0).
        let empty_ctx = TickContext::default();
        game.entities.tick(0.0, &empty_ctx);
        let empty_world = CollisionWorld::empty();
        game.pump_events(&empty_world);
        eprintln!(
            "[gameplay] story slice ready: {} map-spawn outputs, graph nodes={}, npcs={}, health={:.0}",
            game.startup_outputs_fired, game.ai_graph_nodes, npc_count, game.player_health
        );
        Ok(game)
    }

    pub fn time(&self) -> f32 {
        self.entities.time()
    }

    pub fn entities(&self) -> &EntitySystem {
        &self.entities
    }

    pub fn entities_mut(&mut self) -> &mut EntitySystem {
        &mut self.entities
    }

    pub fn npc_world(&self) -> &NpcWorld {
        &self.npc_world
    }

    pub fn npc_world_mut(&mut self) -> &mut NpcWorld {
        &mut self.npc_world
    }

    pub fn interact(&self) -> Option<&interact::InteractRuntime> {
        self.interact.as_ref()
    }

    pub fn interact_mut(&mut self) -> Option<&mut interact::InteractRuntime> {
        self.interact.as_mut()
    }

    /// Story / sequence / environment runtime.
    pub fn story(&self) -> &StoryRuntime {
        &self.story
    }

    pub fn story_mut(&mut self) -> &mut StoryRuntime {
        &mut self.story
    }

    /// Drain story events for the app side effects (HUD, camera, audio hooks).
    pub fn drain_story_events(&mut self) -> Vec<StoryEvent> {
        std::mem::take(&mut self.app_story_events)
    }

    /// Look direction used by `trigger_look` cone checks.
    pub fn set_player_look_forward(&mut self, forward: Vec3) {
        if forward.is_finite() {
            let normalized = forward.normalize_or_zero();
            if normalized.length_squared() > 0.5 {
                self.story_player_forward = normalized;
            }
        }
    }

    /// Sync simulated combat projectiles for the dynamic-model render pass.
    pub fn sync_combat_projectiles(&mut self, projectiles: &[engine_combat::Grenade]) {
        self.projectile_instances.clear();
        for projectile in projectiles {
            if !projectile.position.is_finite() {
                continue;
            }
            let slot = match projectile.kind {
                engine_combat::ProjectileKind::FragGrenade => 0,
                engine_combat::ProjectileKind::Rocket => 1,
                engine_combat::ProjectileKind::EnergyOrb => 2,
                engine_combat::ProjectileKind::SmgGrenade => 3,
            };
            let tint = match projectile.kind {
                engine_combat::ProjectileKind::EnergyOrb => [0.75, 0.92, 1.0],
                engine_combat::ProjectileKind::Rocket => [1.0, 0.9, 0.8],
                _ => [1.0, 1.0, 1.0],
            };
            let mut transform = Mat4::from_translation(projectile.position);
            if projectile.velocity.length_squared() > 1.0 {
                let dir = projectile.velocity.normalize();
                transform =
                    Mat4::from_quat(glam::Quat::from_rotation_arc(Vec3::X, dir)) * transform;
            }
            self.projectile_instances.push(DynamicModelInstance {
                model: self.projectile_model_indices[slot],
                transform,
                tint,
            });
        }
    }

    /// `E` hold state for wall chargers / ammo crates.
    pub fn set_use_held(&mut self, held: bool) {
        self.use_held = held;
    }

    /// Sync live combat vitals for station cap checks (called by the app).
    pub fn set_combat_vitals(&mut self, health: f32, armor: f32) {
        if health.is_finite() {
            self.combat_health = health.clamp(0.0, PLAYER_MAX_HEALTH);
        }
        if armor.is_finite() {
            self.combat_armor = armor.clamp(0.0, engine_combat::PLAYER_MAX_ARMOR);
        }
    }

    /// Player push-out accumulated by the last [`Self::step`].
    pub fn take_player_push(&mut self) -> Vec3 {
        std::mem::take(&mut self.pending_player_push)
    }

    /// Pending `trigger_changelevel` destination `(map, landmark)`.
    pub fn take_changelevel_request(&mut self) -> Option<(String, String)> {
        self.pending_changelevel.take()
    }

    /// Pickup/station/notice events for the app's combat + HUD bridge.
    pub fn drain_app_interact_events(&mut self) -> Vec<InteractEvent> {
        std::mem::take(&mut self.app_interact_events)
    }

    pub fn player_health(&self) -> f32 {
        self.player_health
    }

    pub fn player_alive(&self) -> bool {
        self.player_health > 0.0
    }

    pub fn objective(&self) -> &str {
        &self.objective
    }

    pub fn last_change_level(&self) -> Option<&(String, String)> {
        self.last_change_level.as_ref()
    }

    pub fn event_log(&self) -> &[GameplayEvent] {
        &self.event_log
    }

    pub fn loaded_real_models(&self) -> usize {
        self.loaded_real_models
    }

    pub fn placeholder_models_used(&self) -> usize {
        self.placeholder_models_used
    }

    /// Advance the gameplay simulation by one fixed step. Callers should
    /// use a fixed dt (the app uses 1/120s matching the player controller).
    pub fn step(&mut self, dt: f32, player: PlayerView, collision: &CollisionWorld) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let player_actor = PlayerActor {
            position: player.position,
            hull: player.hull,
        };
        let npc_actors: Vec<NpcActor> = self
            .npc_world
            .npcs()
            .iter()
            .filter(|npc| npc.alive)
            .map(|npc| NpcActor {
                id: npc.id,
                position: npc.position,
                hull: npc.hull(),
                alive: npc.alive,
            })
            .collect();
        let ctx = TickContext {
            player: Some(player_actor),
            npcs: &npc_actors,
        };
        self.entities.tick(dt, &ctx);
        self.pump_events(collision);

        // Story runtime tick: scripted sequences/scenes, dialogue queue,
        // env fades/shakes/flashes, story triggers and logic extras.
        let story_player = ctx.player.map(|actor| StoryPlayer {
            position: actor.position,
            eye: player.eye,
            forward: self.story_player_forward,
            hull: actor.hull,
        });
        let story_npcs: Vec<StoryNpc> = npc_actors
            .iter()
            .map(|npc| StoryNpc {
                id: npc.id,
                position: npc.position,
                hull: npc.hull,
                alive: npc.alive,
            })
            .collect();
        let story_ctx = StoryTickContext {
            player: story_player,
            npcs: &story_npcs,
        };
        self.story.tick(dt, &self.entities, &story_ctx);
        self.flush_story();
        self.pump_events(collision);

        let input = AiTickInput {
            player: Some(PlayerTarget {
                position: player.position,
                eye: player.eye,
                velocity: player.velocity,
                alive: self.player_health > 0.0,
            }),
            collision,
        };
        self.npc_world.tick(dt, &input);
        self.pump_events(collision);
        self.step_interact(dt, player, collision);
    }

    /// Advance the interactable world (props/pickups/stations/debris) and
    /// dispatch its events into entity outputs / app queues.
    fn step_interact(&mut self, dt: f32, player: PlayerView, collision: &CollisionWorld) {
        let contact = engine_interact::PlayerContact {
            position: player.position,
            velocity: player.velocity,
            eye: player.eye,
            hull: player.hull,
        };
        let mut vitals = Vitals {
            health: self.combat_health,
            max_health: PLAYER_MAX_HEALTH,
            armor: self.combat_armor,
            max_armor: engine_combat::PLAYER_MAX_ARMOR,
        };
        let mut push = Vec3::ZERO;
        if let Some(runtime) = self.interact.as_mut() {
            push =
                runtime
                    .world_mut()
                    .step(dt, Some(contact), collision, self.use_held, &mut vitals);
        }
        if push.is_finite() {
            self.pending_player_push += push;
        }
        self.combat_health = vitals.health;
        self.combat_armor = vitals.armor;
        self.pump_interact_events(player);
        // Deliver outputs queued by breakable/interact events on the same tick
        // (e.g. func_breakable OnBreak -> window bars SetBodyGroup).
        self.pump_events(collision);
    }

    /// Route interact events: breakable outputs into the entity system,
    /// explosions into player damage, pickups/stations/notices to the app.
    fn pump_interact_events(&mut self, player: PlayerView) {
        let events = match self.interact.as_mut() {
            Some(runtime) => runtime.world_mut().drain_events(),
            None => return,
        };
        for event in events {
            match event {
                InteractEvent::BreakableDamaged {
                    entity,
                    classname,
                    damage,
                    health,
                    brush,
                } => {
                    self.entities
                        .fire_output(entity, "OnDamaged", PLAYER_ENTITY);
                    if self.io_log_lines < MAX_IO_LOG_LINES {
                        let name = self.entity_display_name(entity);
                        eprintln!(
                            "[gameplay] breakable {}[{}] damaged {:.0} -> hp {:.1} (brush={})",
                            name, classname, damage, health, brush
                        );
                        self.io_log_lines += 1;
                    }
                }
                InteractEvent::BreakableBroken {
                    entity,
                    classname,
                    targetname,
                    position,
                    brush,
                    is_crate,
                    explosive,
                } => {
                    self.entities.fire_output(entity, "OnBreak", PLAYER_ENTITY);
                    if is_crate {
                        self.entities
                            .fire_output(entity, "OnCacheInteraction", PLAYER_ENTITY);
                    }
                    let name = if targetname.is_empty() {
                        self.entity_display_name(entity)
                    } else {
                        format!("{}[{}]", targetname, classname)
                    };
                    eprintln!(
                        "[gameplay] breakable {} broken at ({:.1},{:.1},{:.1}) brush={} crate={} explosive={}",
                        name, position.x, position.y, position.z, brush, is_crate, explosive
                    );
                    let text = format!("broke {name}");
                    self.push_event(GameplayEvent::Interact { text });
                    self.push_event(GameplayEvent::BreakableBroken {
                        entity,
                        classname,
                        position: position.to_array(),
                        brush,
                        is_crate,
                    });
                }
                InteractEvent::Explosion {
                    position,
                    radius,
                    damage,
                    source,
                } => {
                    let center = player.position + Vec3::Z * 36.0;
                    let distance = (center - position).length();
                    if distance < radius {
                        let falloff = (1.0 - distance / radius).clamp(0.0, 1.0);
                        let amount = damage * falloff.max(0.25);
                        self.apply_player_damage(amount);
                        eprintln!(
                            "[gameplay] explosion at ({:.1},{:.1},{:.1}) hits player for {:.1} (source #{}) -> health {:.1}",
                            position.x,
                            position.y,
                            position.z,
                            amount,
                            source.0,
                            self.player_health
                        );
                        self.push_event(GameplayEvent::Interact {
                            text: format!("explosion hit for {amount:.0}"),
                        });
                    }
                }
                other @ (InteractEvent::PickupRequest { .. }
                | InteractEvent::StationPulse { .. }
                | InteractEvent::Notice { .. }) => {
                    if let InteractEvent::Notice { text, .. } = &other {
                        eprintln!("[gameplay] interact: {text}");
                    }
                    if self.app_interact_events.len() >= 1024 {
                        self.app_interact_events.drain(0..256);
                    }
                    self.app_interact_events.push(other);
                }
            }
        }
    }

    /// Process queued entity + NPC events, applying damage and forwarding
    /// NPC outputs (`OnDeath`) into the entity system, until both queues are
    /// drained (bounded to avoid cascading output loops).
    fn pump_events(&mut self, collision: &CollisionWorld) {
        let _ = collision;
        for _ in 0..16 {
            let entity_events = self.entities.drain_events();
            let has_npc_events = !self.npc_world.events().is_empty();
            let has_story_outputs = !self.story.has_pending_outputs();
            if entity_events.is_empty() && !has_npc_events && !has_story_outputs {
                break;
            }
            for event in entity_events {
                match event {
                    EntityEvent::EntityInput {
                        entity,
                        input,
                        param,
                        activator,
                    } => {
                        // Route inert-entity inputs to the story runtime.
                        self.story
                            .handle_input(entity, &input, &param, activator, &self.entities);
                    }
                    other => self.handle_entity_event(other),
                }
            }
            self.flush_story();
            let npc_events = self.npc_world.drain_events();
            for event in npc_events {
                self.handle_npc_event(event);
            }
        }
    }

    /// Forward story outputs back into the entity system and collect story
    /// events for the app/HUD/log.
    fn flush_story(&mut self) {
        loop {
            let outputs = self.story.take_outputs();
            if outputs.is_empty() {
                break;
            }
            for output in outputs {
                if let Some(param) = output.param {
                    self.entities.fire_output_with_param(
                        output.caller,
                        &output.output,
                        &param,
                        output.activator,
                    );
                } else {
                    self.entities
                        .fire_output(output.caller, &output.output, output.activator);
                }
            }
        }
        self.collect_story_events();
    }

    fn collect_story_events(&mut self) {
        let events = self.story.drain_events();
        for event in events {
            let line = story_event_summary(&event);
            if self.story_log_lines < MAX_STORY_LOG_LINES {
                eprintln!("[story] {line}");
                self.story_log_lines += 1;
            }
            self.push_event(GameplayEvent::Story { text: line });
            if self.app_story_events.len() >= 1024 {
                self.app_story_events.drain(0..256);
            }
            self.app_story_events.push(event);
        }
    }

    fn push_event(&mut self, event: GameplayEvent) {
        if self.event_log.len() >= MAX_EVENT_LOG {
            self.event_log.remove(0);
        }
        self.event_log.push(event);
    }

    fn entity_display_name(&self, id: EntityId) -> String {
        self.entities
            .entity(id)
            .map(|e| {
                if e.targetname.is_empty() {
                    e.classname.clone()
                } else {
                    format!("{}[{}]", e.targetname, e.classname)
                }
            })
            .unwrap_or_else(|| "?".to_string())
    }

    fn npc_display_name(&self, id: EntityId) -> String {
        self.npc_world
            .npc(id)
            .map(|n| {
                if n.targetname.is_empty() {
                    format!("{}#{}", n.class.label(), id.0)
                } else {
                    n.targetname.clone()
                }
            })
            .unwrap_or_else(|| format!("npc#{}", id.0))
    }

    fn apply_player_damage(&mut self, amount: f32) -> bool {
        if amount <= 0.0 || !amount.is_finite() {
            return false;
        }
        let was_alive = self.player_health > 0.0;
        self.player_health = (self.player_health - amount).max(0.0);
        if was_alive && self.player_health <= 0.0 {
            eprintln!("[gameplay] player died");
        }
        self.player_health > 0.0
    }

    fn handle_entity_event(&mut self, event: EntityEvent) {
        match event {
            EntityEvent::OutputFired {
                caller,
                output,
                target,
                input,
                param,
                delay,
                ..
            } => {
                let caller_name = self.entity_display_name(caller);
                if output == "OnMapSpawn" || output == "OnNewGame" {
                    self.startup_outputs_fired += 1;
                }
                let is_map_spawn = output == "OnMapSpawn" || output == "OnNewGame";
                if self.io_log_lines < MAX_IO_LOG_LINES || is_map_spawn && self.io_log_lines < 60 {
                    // Avoid flooding the console with the map-spawn burst:
                    // log the first 60 spawn outputs and the first 190 runtime
                    // outputs, then only count.
                    if !(is_map_spawn && self.io_log_lines >= 60) {
                        eprintln!(
                            "[gameplay] io: {}.{} -> {}.{}({}) delay={:.2}",
                            caller_name, output, target, input, param, delay
                        );
                        self.io_log_lines += 1;
                    }
                }
                if output == "OnMapSpawn" {
                    self.map_spawn_outputs += 1;
                }
                self.push_event(GameplayEvent::EntityOutput {
                    caller,
                    caller_name,
                    output,
                    target,
                    input,
                    param,
                    delay,
                });
            }
            EntityEvent::ChangeLevel { map, landmark } => {
                eprintln!(
                    "[gameplay] changelevel -> {} (landmark {})",
                    if map.is_empty() { "?" } else { &map },
                    if landmark.is_empty() { "-" } else { &landmark }
                );
                self.objective = if map.is_empty() {
                    "Change level".to_string()
                } else {
                    format!("Change level: {map}")
                };
                self.last_change_level = Some((map.clone(), landmark.clone()));
                self.pending_changelevel = if map.trim().is_empty() {
                    None
                } else {
                    Some((map.clone(), landmark.clone()))
                };
                self.push_event(GameplayEvent::ChangeLevel { map, landmark });
            }
            EntityEvent::PlayerHurt {
                amount,
                damage_type,
                source,
            } => {
                self.apply_player_damage(amount);
                let source_name = self.entity_display_name(source);
                eprintln!(
                    "[gameplay] player hurt {} ({}) by {} -> health {:.1}",
                    amount, damage_type, source_name, self.player_health
                );
                self.push_event(GameplayEvent::PlayerHurt {
                    amount,
                    damage_type,
                    source: source_name,
                    health_after: self.player_health,
                });
            }
            EntityEvent::NpcHurt {
                entity,
                amount,
                damage_type,
                source,
            } => {
                let info = DamageInfo {
                    amount,
                    attacker: None,
                    attacker_position: None,
                    damage_type,
                    direction: Vec3::ZERO,
                };
                let _ = self.npc_world.damage_npc(entity, &info);
                let name = self.npc_display_name(entity);
                eprintln!(
                    "[gameplay] npc hurt {} by {} for {} ({})",
                    name,
                    self.entity_display_name(source),
                    amount,
                    damage_type
                );
            }
            EntityEvent::NpcInput {
                entity,
                input,
                param,
            } => {
                let name = self.npc_display_name(entity);
                eprintln!("[gameplay] npc input {}: {}({})", name, input, param);
                self.push_event(GameplayEvent::NpcInput {
                    npc: entity,
                    name: name.clone(),
                    input: input.clone(),
                    param: param.clone(),
                });
                match input.to_ascii_lowercase().as_str() {
                    "kill" => {
                        let info = DamageInfo {
                            amount: 1.0e9,
                            attacker: Some(PLAYER_ENTITY),
                            attacker_position: None,
                            damage_type: 0,
                            direction: Vec3::ZERO,
                        };
                        let _ = self.npc_world.damage_npc(entity, &info);
                    }
                    "sethealth" => {
                        if let Ok(value) = param.trim().parse::<f32>() {
                            if value.is_finite() && value > 0.0 {
                                let _ = self.npc_world.set_health(entity, value);
                            }
                        }
                    }
                    _ => {}
                }
            }
            EntityEvent::PlayerInput { input, param } => {
                eprintln!("[gameplay] player input: {}({})", input, param);
                self.push_event(GameplayEvent::PlayerInput { input, param });
            }
            EntityEvent::EntityInput { .. } => {}
            EntityEvent::OutputLimitExceeded { limit } => {
                eprintln!("[gameplay] warning: output action limit {limit} reached");
            }
        }
    }

    fn handle_npc_event(&mut self, event: NpcEvent) {
        match event {
            NpcEvent::Spawned { .. } => {}
            NpcEvent::StateChanged { id, state } => {
                let name = self.npc_display_name(id);
                eprintln!("[gameplay] npc {} state -> {}", name, state.label());
                self.push_event(GameplayEvent::NpcState {
                    npc: id,
                    name,
                    state: state.label().to_string(),
                });
            }
            NpcEvent::Attack {
                id,
                kind,
                damage,
                target,
                hit,
                ..
            } => {
                if !hit || target != engine_ai::PLAYER_ID {
                    return;
                }
                if self.player_health > 0.0 {
                    self.apply_player_damage(damage);
                }
                let name = self.npc_display_name(id);
                let kind_label = match kind {
                    AttackKind::Melee => "melee",
                    AttackKind::Hitscan => "hitscan",
                };
                eprintln!(
                    "[gameplay] npc {} {} hits player for {} -> health {:.1}",
                    name, kind_label, damage, self.player_health
                );
                self.push_event(GameplayEvent::NpcAttack {
                    npc: id,
                    name,
                    kind,
                    damage,
                    health_after: self.player_health,
                });
            }
            NpcEvent::Damaged {
                id,
                amount,
                health,
                attacker,
            } => {
                let name = self.npc_display_name(id);
                let _ = attacker;
                eprintln!(
                    "[gameplay] npc {} damaged {} -> health {:.1}",
                    name, amount, health
                );
                self.push_event(GameplayEvent::NpcDamaged {
                    npc: id,
                    name,
                    amount,
                    health,
                });
            }
            NpcEvent::Died {
                id,
                class,
                origin,
                killer,
            } => {
                let name = self.npc_display_name(id);
                eprintln!(
                    "[gameplay] npc {} ({}) died at ({:.0}, {:.0}, {:.0}) killer={:?}",
                    name,
                    class.label(),
                    origin.x,
                    origin.y,
                    origin.z,
                    killer
                );
                self.push_event(GameplayEvent::NpcDied {
                    npc: id,
                    class: class.label().to_string(),
                    name,
                    position: origin.to_array(),
                    killer,
                });
            }
            NpcEvent::Output {
                entity,
                output,
                param,
            } => {
                // Forward NPC outputs (e.g. OnDeath) into the entity system.
                self.entities.fire_output(entity, &output, PLAYER_ENTITY);
                let _ = param;
            }
            NpcEvent::Voice { id, concept } => {
                let name = self.npc_display_name(id);
                self.push_event(GameplayEvent::Voice {
                    npc: id,
                    name,
                    concept: concept.to_string(),
                });
            }
        }
    }

    /// Build the dynamic model frame for the current NPCs (real MDL meshes
    /// when loaded, placeholder hull boxes otherwise). Dead NPCs stay as
    /// darkened bodies; animation is a documented MVP limitation.
    pub fn dynamic_frame(&mut self) -> DynamicModelFrame<'_> {
        self.build_dynamic_instances(false);
        DynamicModelFrame {
            models: &self.model_assets,
            instances: &self.model_instances,
        }
    }

    /// Like [`Self::dynamic_frame`] but also includes live interactable
    /// instances (physics props, pickups, stations, break debris) from the
    /// shared dynamic-model palette. Used by the viewer and screenshots.
    pub fn dynamic_frame_with_interact(&mut self) -> DynamicModelFrame<'_> {
        self.build_dynamic_instances(true);
        DynamicModelFrame {
            models: &self.model_assets,
            instances: &self.model_instances,
        }
    }

    fn build_dynamic_instances(&mut self, include_interact: bool) {
        self.model_instances.clear();
        for (index, npc) in self.npc_world.npcs().iter().enumerate() {
            let model = self
                .npc_model_indices
                .get(index)
                .copied()
                .unwrap_or_else(|| self.placeholder_indices[class_slot(npc.class)]);
            let transform =
                Mat4::from_translation(npc.position) * Mat4::from_rotation_z(npc.yaw.to_radians());
            let tint = if npc.alive {
                [1.0, 1.0, 1.0]
            } else {
                [0.5, 0.5, 0.5]
            };
            self.model_instances.push(DynamicModelInstance {
                model,
                transform,
                tint,
            });
        }
        if include_interact && let Some(runtime) = &self.interact {
            runtime.append_instances(&mut self.model_instances);
        }
        if include_interact {
            self.model_instances
                .extend(self.projectile_instances.iter().copied());
        }
    }

    /// Snapshot for HUD / console / tests.
    pub fn snapshot(&self) -> GameplaySnapshot {
        let counts = count_entities(&self.entities);
        let npc_total = self.npc_world.npcs().len();
        let npc_alive = self.npc_world.npcs().iter().filter(|n| n.alive).count();
        let npc_states = self
            .npc_world
            .npcs()
            .iter()
            .map(|n| {
                (
                    n.id,
                    n.class.label().to_string(),
                    n.state.label().to_string(),
                    n.position.to_array(),
                    n.health,
                )
            })
            .collect();
        let interact_summary = self
            .interact
            .as_ref()
            .map(|runtime| runtime.world().summary())
            .unwrap_or_default();
        GameplaySnapshot {
            time: self.entities.time(),
            player_health: self.player_health,
            player_alive: self.player_health > 0.0,
            objective: self.objective.clone(),
            last_change_level: self.last_change_level.clone(),
            entity_count: self.entities.entities().len(),
            logic_auto_count: counts.auto,
            relay_count: counts.relay,
            trigger_count: counts.triggers,
            door_count: counts.doors,
            counter_count: counts.counter,
            case_count: counts.case,
            npc_total,
            npc_alive,
            npc_states,
            ai_graph_nodes: self.ai_graph_nodes,
            map_spawn_outputs: self.map_spawn_outputs,
            io_log_lines: self.io_log_lines,
            event_log_len: self.event_log.len(),
            interact_props_total: interact_summary.props_total,
            interact_props_alive: interact_summary.props_alive,
            interact_props_breakable: interact_summary.props_breakable,
            interact_pickups_alive: interact_summary.pickups_alive,
            interact_pickups_collected: interact_summary.pickups_collected,
            interact_stations: interact_summary.stations,
            interact_breakable_brushes: interact_summary.breakable_brushes,
            interact_props_broken: interact_summary.props_broken,
            interact_brushes_broken: interact_summary.breakable_brushes_broken,
        }
    }

    /// Compact one-line snapshot for the F2 debug key / console.
    pub fn snapshot_line(&self) -> String {
        let snap = self.snapshot();
        format!(
            "[gameplay] t={:.2} hp={:.0} alive={} ents={} triggers={} doors={} npcs={}/{} graph_nodes={} map_spawn_outputs={} events={} props={}/{} pickups={} stations={} broken={} objective={:?}",
            snap.time,
            snap.player_health,
            snap.player_alive,
            snap.entity_count,
            snap.trigger_count,
            snap.door_count,
            snap.npc_alive,
            snap.npc_total,
            snap.ai_graph_nodes,
            snap.map_spawn_outputs,
            snap.event_log_len,
            snap.interact_props_alive,
            snap.interact_props_total,
            snap.interact_pickups_alive,
            snap.interact_stations,
            snap.interact_props_broken + snap.interact_brushes_broken,
            snap.objective
        )
    }

    /// Multi-line entity/mover/NPC dump for the F4 debug key (P0 entity dump).
    pub fn dump_entities(&self) -> String {
        let mut out = String::new();
        out.push_str(&self.snapshot_line());
        out.push('\n');
        for snapshot in self.entities.snapshots() {
            if let Some(mover) = snapshot.mover {
                out.push_str(&format!(
                    "[gameplay] mover {}[{}] pos=({:.1},{:.1},{:.1}) open={:.2} locked={} state={:?}\n",
                    if snapshot.targetname.is_empty() {
                        snapshot.classname.as_str()
                    } else {
                        snapshot.targetname.as_str()
                    },
                    snapshot.classname,
                    snapshot.origin.x,
                    snapshot.origin.y,
                    snapshot.origin.z,
                    mover.open_amount,
                    mover.locked,
                    mover.door_state
                ));
            }
        }
        for npc in self.npc_world.npcs() {
            out.push_str(&format!(
                "[gameplay] npc {}[{}] pos=({:.1},{:.1},{:.1}) yaw={:.1} state={} hp={:.1} alive={} enemy={:?} conds={}\n",
                if npc.targetname.is_empty() {
                    format!("{}#{}", npc.class.label(), npc.id.0)
                } else {
                    npc.targetname.clone()
                },
                npc.class.classname(),
                npc.position.x,
                npc.position.y,
                npc.position.z,
                npc.yaw,
                npc.state.label(),
                npc.health,
                npc.alive,
                npc.memory.enemy,
                npc.conditions.iter().map(engine_ai::conditions::condition_name).collect::<Vec<_>>().join("|"),
            ));
        }
        if let Some(runtime) = &self.interact {
            for line in runtime.world().dump_lines() {
                out.push_str(&line);
                out.push('\n');
            }
        }
        for line in self.story.dump_lines() {
            out.push_str(&line);
            out.push('\n');
        }
        out
    }
}

/// Console/F4-style one-line summary of a story event (also used for
/// `[story] ...` logs).
pub fn story_event_summary(event: &StoryEvent) -> String {
    match event {
        StoryEvent::Dialogue {
            speaker,
            subtitle,
            sound,
            duration,
            ..
        } => format!(
            "dialogue {speaker:?}: {subtitle:?} (sound={}, {duration:.1}s)",
            sound.as_deref().unwrap_or("-")
        ),
        StoryEvent::Subtitle { text, duration, .. } => {
            format!("subtitle {text:?} ({duration:.1}s)")
        }
        StoryEvent::SubtitleCleared => "subtitle cleared".to_string(),
        StoryEvent::Sound {
            name,
            entity,
            looping,
            ..
        } => format!(
            "sound {} (entity={}, looping={})",
            name,
            entity.map_or("-".to_string(), |e| format!("#{}", e.0)),
            looping
        ),
        StoryEvent::SoundStop { name, .. } => format!("sound stop {name}"),
        StoryEvent::PlayerControlLock { locked } => {
            format!(
                "player control {}",
                if *locked { "locked" } else { "unlocked" }
            )
        }
        StoryEvent::CameraOverride {
            active,
            entity,
            fov_deg,
            ..
        } => format!(
            "camera override {} (entity #{}, fov {:.0})",
            if *active { "on" } else { "off" },
            entity.0,
            fov_deg
        ),
        StoryEvent::TeleportPlayer {
            target,
            destination,
            yaw_deg,
            ..
        } => format!(
            "teleport player -> {target} ({:.0},{:.0},{:.0}) yaw={yaw_deg:.0}",
            destination.x, destination.y, destination.z
        ),
        StoryEvent::NpcSequence {
            entity,
            sequence_entity,
            action,
            phase,
            duration,
            ..
        } => format!(
            "sequence {phase:?} actor#{}({action:?}) by seq#{} duration={duration:.1}",
            entity.0, sequence_entity.0
        ),
        StoryEvent::Scene {
            entity,
            scene_file,
            phase,
            actors,
            duration,
        } => format!(
            "scene {phase:?} #{}({scene_file}) actors=[{}] duration={duration:.1}",
            entity.0,
            actors.join("|")
        ),
        StoryEvent::SceneTrigger { entity, index } => {
            format!("scene trigger {index} on entity #{}", entity.0)
        }
        StoryEvent::MoveEntity { entity, origin, .. } => format!(
            "move entity #{} -> ({:.1},{:.1},{:.1})",
            entity.0, origin.x, origin.y, origin.z
        ),
        StoryEvent::AiGoal { goal, achieved, .. } => {
            format!("ai goal {goal:?} achieved={achieved}")
        }
        StoryEvent::Fade {
            duration,
            hold,
            from_alpha,
            to_alpha,
            ..
        } => format!("fade {from_alpha:.2}->{to_alpha:.2} over {duration:.2}s hold {hold:.2}s"),
        StoryEvent::FadeAlpha { alpha } => format!("fade alpha {alpha:.2}"),
        StoryEvent::Shake {
            amplitude,
            duration,
            frequency,
            ..
        } => format!("shake amp={amplitude:.2} dur={duration:.2} freq={frequency:.1}"),
        StoryEvent::Flash {
            color,
            alpha,
            duration,
            ..
        } => format!(
            "flash rgb=({:.2},{:.2},{:.2}) alpha={alpha:.2} dur={duration:.2}",
            color[0], color[1], color[2]
        ),
        StoryEvent::Tonemap { state } => format!(
            "tonemap min={:?} max={:?} bloom={:?} rate={:?}",
            state.auto_exposure_min, state.auto_exposure_max, state.bloom_scale, state.tonemap_rate
        ),
        StoryEvent::ColorCorrection {
            filename,
            enabled,
            weight,
            ..
        } => format!("color_correction {filename:?} enabled={enabled} weight={weight:.2}"),
        StoryEvent::ChapterTitle {
            index,
            title,
            objective,
        } => format!("chapter {index} \"{title}\": {objective}"),
        StoryEvent::GameText {
            text,
            channel,
            duration,
            ..
        } => format!("text[ch{channel}]: {text:?} ({duration:.1}s)"),
        StoryEvent::EnvMessage { caption, .. } => format!("message {caption:?}"),
        StoryEvent::ClientCommand { command, .. } => format!("clientcommand {command:?}"),
        StoryEvent::ServerCommand { command, .. } => format!("servercommand {command:?}"),
        StoryEvent::PlayMovie { movie, .. } => format!("playmovie {movie:?}"),
        StoryEvent::TemplateSpawn { templates, .. } => {
            format!("template spawn [{}]", templates.join(", "))
        }
        StoryEvent::Gravity { scale, inside, .. } => {
            format!("gravity scale={scale:.2} inside={inside}")
        }
        StoryEvent::PhysicsTrap {
            entity,
            dissolve_type,
            ..
        } => format!("physics trap #{} dissolve={dissolve_type}", entity.0),
        StoryEvent::RemoveEntities { entity, .. } => {
            format!("trigger_remove #{}", entity.0)
        }
        StoryEvent::BrushState {
            entity,
            enabled,
            solid,
        } => format!("func_brush #{} enabled={enabled} solid={solid}", entity.0),
        StoryEvent::Proximity { entity, inside } => {
            format!("proximity #{} inside={inside}", entity.0)
        }
        StoryEvent::GameEnd { .. } => "game end".to_string(),
        StoryEvent::Credits { .. } => "credits".to_string(),
        StoryEvent::ObjectiveChanged { objective } => format!("objective {objective:?}"),
    }
}

const MAX_STORY_LOG_LINES: usize = 200;

fn all_classes() -> [NpcClass; 4] {
    [
        NpcClass::Zombie,
        NpcClass::Combine,
        NpcClass::Headcrab,
        NpcClass::Antlion,
    ]
}

fn class_slot(class: NpcClass) -> usize {
    match class {
        NpcClass::Zombie => 0,
        NpcClass::Combine => 1,
        NpcClass::Headcrab => 2,
        NpcClass::Antlion => 3,
    }
}

struct EntityCounts {
    auto: usize,
    relay: usize,
    timer: usize,
    counter: usize,
    case: usize,
    triggers: usize,
    doors: usize,
    buttons: usize,
}

fn count_entities(system: &EntitySystem) -> EntityCounts {
    let mut counts = EntityCounts {
        auto: 0,
        relay: 0,
        timer: 0,
        counter: 0,
        case: 0,
        triggers: 0,
        doors: 0,
        buttons: 0,
    };
    for entity in system.entities() {
        match &entity.state {
            EntityState::Auto { .. } => counts.auto += 1,
            EntityState::Relay(_) => counts.relay += 1,
            EntityState::Timer(_) => counts.timer += 1,
            EntityState::Counter(_) => counts.counter += 1,
            EntityState::Case(_) => counts.case += 1,
            EntityState::Trigger(_) => counts.triggers += 1,
            EntityState::Door(_) => counts.doors += 1,
            EntityState::Button(_) => counts.buttons += 1,
            _ => {}
        }
    }
    counts
}

// ---------------------------------------------------------------------------
// Dynamic NPC model assets
// ---------------------------------------------------------------------------

fn normalize_model_key(model: &str) -> String {
    model.trim().replace('\\', "/").to_ascii_lowercase()
}

fn model_companion_paths(model: &str) -> Option<(String, String, Vec<String>)> {
    let key = normalize_model_key(model);
    let stem = key.strip_suffix(".mdl").unwrap_or(&key);
    if stem.is_empty() {
        return None;
    }
    let vtx = [".dx90.vtx", ".sw.vtx", ".dx80.vtx"]
        .iter()
        .map(|suffix| format!("{stem}{suffix}"))
        .collect();
    Some((format!("{stem}.mdl"), format!("{stem}.vvd"), vtx))
}

pub(crate) fn build_real_model(db: &engine_assets::AssetDb, model: &str) -> Option<DynamicModel> {
    let (mdl_path, vvd_path, vtx_candidates) = model_companion_paths(model)?;
    let mdl = db.read(&mdl_path).ok()?;
    let vvd = db.read(&vvd_path).ok()?;
    let vtx = vtx_candidates
        .iter()
        .find_map(|candidate| db.read(candidate).ok())?;
    let meshes = asset_mdl::load_meshes(&mdl, &vvd, &vtx).ok()?;
    if meshes.is_empty() {
        return None;
    }
    let dynamic_meshes: Vec<DynamicModelMesh> = meshes
        .into_iter()
        .map(|mesh| {
            let texture: Option<TextureData> = db.texture_data(&mesh.material).ok().flatten();
            DynamicModelMesh {
                material: mesh.material,
                positions: mesh.positions,
                normals: mesh.normals,
                uv: mesh.uv,
                indices: mesh.indices,
                texture,
                color: [1.0, 1.0, 1.0],
            }
        })
        .collect();
    Some(DynamicModel {
        key: format!("mdl:{mdl_path}"),
        revision: 1,
        meshes: dynamic_meshes,
    })
}

fn placeholder_model(class: NpcClass) -> DynamicModel {
    let config = config_for(class);
    let mins = config.hull.mins;
    let maxs = config.hull.maxs;
    let color = match class {
        NpcClass::Zombie => [0.45, 0.34, 0.24],
        NpcClass::Combine => [0.25, 0.31, 0.43],
        NpcClass::Headcrab => [0.52, 0.20, 0.18],
        NpcClass::Antlion => [0.56, 0.42, 0.18],
    };
    let (positions, normals, uv, indices) = box_mesh(mins, maxs);
    DynamicModel {
        key: format!("placeholder:{}", class.classname()),
        revision: 1,
        meshes: vec![DynamicModelMesh {
            material: format!("placeholder/{}", class.label()),
            positions,
            normals,
            uv,
            indices,
            texture: None,
            color,
        }],
    }
}

type BoxMeshData = (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>);

pub(crate) fn box_mesh(mins: Vec3, maxs: Vec3) -> BoxMeshData {
    let (x0, y0, z0) = (mins.x, mins.y, mins.z);
    let (x1, y1, z1) = (maxs.x, maxs.y, maxs.z);
    let faces: [([Vec3; 4], Vec3); 6] = [
        (
            [
                Vec3::new(x0, y0, z0),
                Vec3::new(x0, y1, z0),
                Vec3::new(x0, y1, z1),
                Vec3::new(x0, y0, z1),
            ],
            -Vec3::X,
        ),
        (
            [
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x1, y1, z0),
            ],
            Vec3::X,
        ),
        (
            [
                Vec3::new(x0, y0, z0),
                Vec3::new(x0, y0, z1),
                Vec3::new(x1, y0, z1),
                Vec3::new(x1, y0, z0),
            ],
            -Vec3::Y,
        ),
        (
            [
                Vec3::new(x0, y1, z0),
                Vec3::new(x1, y1, z0),
                Vec3::new(x1, y1, z1),
                Vec3::new(x0, y1, z1),
            ],
            Vec3::Y,
        ),
        (
            [
                Vec3::new(x0, y0, z1),
                Vec3::new(x0, y1, z1),
                Vec3::new(x1, y1, z1),
                Vec3::new(x1, y0, z1),
            ],
            Vec3::Z,
        ),
        (
            [
                Vec3::new(x0, y0, z0),
                Vec3::new(x1, y0, z0),
                Vec3::new(x1, y1, z0),
                Vec3::new(x0, y1, z0),
            ],
            -Vec3::Z,
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut uv = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (face_index, (corners, normal)) in faces.iter().enumerate() {
        let base = (face_index * 4) as u32;
        for corner in corners {
            positions.push(corner.to_array());
            normals.push(normal.to_array());
        }
        uv.extend_from_slice(&[[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]);
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (positions, normals, uv, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::Hull;

    const FEET_HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    fn player_view_at(position: Vec3) -> PlayerView {
        PlayerView {
            position,
            velocity: Vec3::ZERO,
            eye: position + Vec3::Z * 64.0,
            hull: FEET_HULL,
        }
    }

    fn load_map_bytes(map: &str) -> Option<(std::path::PathBuf, Vec<u8>)> {
        let root = std::env::var_os("HL2_DIR")?;
        let root = std::path::PathBuf::from(root);
        let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
        if !path.is_file() {
            return None;
        }
        let bytes = std::fs::read(&path).ok()?;
        Some((path, bytes))
    }

    fn open_db() -> Option<engine_assets::AssetDb> {
        let root = std::env::var_os("HL2_DIR")?;
        let root = std::path::PathBuf::from(root);
        if !root.join("hl2").is_dir() {
            return None;
        }
        engine_assets::AssetDb::open(&root).ok()
    }

    #[test]
    fn real_map_trainstation_01_gameplay_story_slice() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping gameplay story slice test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let collisions = CollisionWorld::empty();
        let far = Vec3::new(100000.0, 100000.0, 100000.0);

        // Spawn-time logic_auto outputs fired and are visible in the event log.
        let map_spawn = gameplay
            .event_log()
            .iter()
            .filter(|e| matches!(e, GameplayEvent::EntityOutput { output, .. } if output == "OnMapSpawn" || output == "OnNewGame"))
            .count();
        assert!(
            map_spawn >= 5,
            "expected map-spawn outputs, got {map_spawn}"
        );
        assert!(gameplay.entities().entities().len() > 1000);
        let snap = gameplay.snapshot();
        assert_eq!(snap.player_health, PLAYER_MAX_HEALTH);
        assert!(snap.player_alive);
        assert!(snap.logic_auto_count >= 5);
        assert!(snap.relay_count > 20);
        assert!(snap.trigger_count > 30);
        assert!(snap.door_count >= 1);
        assert!(snap.counter_count >= 1);
        assert!(snap.case_count >= 1);
        assert!(
            snap.npc_total == 0,
            "trainstation_01 spawns no supported NPC classes"
        );

        // ---- trigger_once fires once when the player enters its volume ----
        let trigger_once = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_once"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some() && t.enabled && (e.spawn_flags == 0 || e.spawn_flags & (0x01 | 0x40) != 0))
                    && e.outputs.iter().any(|o| o.def.name == "OnTrigger")
            })
            .map(|e| e.id)
            .expect("trigger_once with volume/output");
        let snap_t = gameplay
            .entities()
            .snapshot(trigger_once)
            .expect("trigger snapshot");
        let (mins, maxs) = snap_t.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let inside = Vec3::new(center.x, center.y, center.z - 36.0);
        gameplay.step(0.05, player_view_at(inside), &collisions);
        let triggers_fired = |g: &Gameplay| {
            g.event_log()
                .iter()
                .filter(|e| matches!(e, GameplayEvent::EntityOutput { caller, output, .. } if *caller == trigger_once && output == "OnTrigger"))
                .count()
        };
        assert_eq!(triggers_fired(&gameplay), 1);
        gameplay.step(0.05, player_view_at(inside), &collisions);
        gameplay.step(0.05, player_view_at(far), &collisions);
        gameplay.step(0.05, player_view_at(inside), &collisions);
        assert_eq!(triggers_fired(&gameplay), 1, "trigger_once must not refire");

        // ---- trigger_changelevel surfaces a story event/objective ----
        let changelevel = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_changelevel"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some())
            })
            .map(|e| e.id)
            .expect("trigger_changelevel");
        let (expected_map, expected_landmark) =
            match &gameplay.entities().entity(changelevel).expect("cl").state {
                EntityState::Trigger(t) => (t.changelevel_map.clone(), t.landmark.clone()),
                _ => unreachable!(),
            };
        let snap_c = gameplay
            .entities()
            .snapshot(changelevel)
            .expect("changelevel snapshot");
        let (mins, maxs) = snap_c.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let inside = Vec3::new(center.x, center.y, center.z - 36.0);
        gameplay.step(0.05, player_view_at(inside), &collisions);
        let change_events: Vec<&GameplayEvent> = gameplay
            .event_log()
            .iter()
            .filter(|e| matches!(e, GameplayEvent::ChangeLevel { .. }))
            .collect();
        assert_eq!(change_events.len(), 1);
        assert!(matches!(
            change_events[0],
            GameplayEvent::ChangeLevel { map, landmark } if *map == expected_map && *landmark == expected_landmark
        ));
        assert!(gameplay.objective().contains(&expected_map));
        assert_eq!(
            gameplay.last_change_level(),
            Some(&(expected_map.clone(), expected_landmark.clone()))
        );

        // ---- door opens via an entity output and moves its transform ----
        let door = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| matches!(&e.state, EntityState::Door(d) if !d.locked))
            .map(|e| e.id)
            .expect("unlocked func_door");
        let before = gameplay
            .entities()
            .snapshot(door)
            .expect("door snapshot")
            .transform;
        gameplay.entities_mut().accept_input(
            door,
            "Open",
            "",
            engine_entities::PLAYER_ENTITY,
            door,
        );
        for _ in 0..300 {
            gameplay.step(1.0 / 60.0, player_view_at(far), &collisions);
            let snap_d = gameplay.entities().snapshot(door).expect("door snapshot");
            if snap_d.mover.as_ref().is_some_and(|m| m.open_amount > 0.99) {
                break;
            }
        }
        let after = gameplay.entities().snapshot(door).expect("door snapshot");
        assert!(
            after.mover.as_ref().is_some_and(|m| m.open_amount > 0.99),
            "door should fully open"
        );
        assert!(
            (after.transform.w_axis.truncate() - before.w_axis.truncate()).length() > 1e-3
                || (after.transform.x_axis - before.x_axis).length() > 1e-3,
            "door transform must move"
        );

        // ---- trigger_hurt damages the player ----
        let hurt = gameplay
            .entities()
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_hurt"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some())
            })
            .map(|e| e.id)
            .expect("trigger_hurt");
        if !gameplay
            .entities()
            .entity(hurt)
            .expect("hurt")
            .state
            .is_enabled()
        {
            gameplay.entities_mut().accept_input(
                hurt,
                "Enable",
                "",
                engine_entities::PLAYER_ENTITY,
                hurt,
            );
        }
        let health_before = gameplay.player_health();
        let snap_h = gameplay.entities().snapshot(hurt).expect("hurt snapshot");
        let (mins, maxs) = snap_h.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let inside = Vec3::new(center.x, center.y, center.z - 36.0);
        gameplay.step(0.05, player_view_at(inside), &collisions);
        assert!(gameplay.player_health() < health_before);
        assert!(
            gameplay
                .event_log()
                .iter()
                .any(|e| matches!(e, GameplayEvent::PlayerHurt { .. }))
        );

        // Dump/snapshot helpers are safe to call.
        assert!(gameplay.snapshot_line().contains("[gameplay]"));
        assert!(gameplay.dump_entities().contains("[gameplay]"));
    }

    #[test]
    fn real_map_town_01_spawns_npcs_with_real_models_and_ain() {
        let Some((_path, bytes)) = load_map_bytes("d1_town_01") else {
            eprintln!("HL2_DIR unset: skipping gameplay town_01 NPC test");
            return;
        };
        let db = open_db();
        let mut gameplay = Gameplay::new(&bytes, db.as_ref(), "d1_town_01").expect("gameplay");
        let npc_total = gameplay.npc_world().npcs().len();
        assert!(
            npc_total > 10,
            "d1_town_01 should spawn zombies/headcrabs, got {npc_total}"
        );
        let has_zombie = gameplay
            .npc_world()
            .npcs()
            .iter()
            .any(|n| n.class == NpcClass::Zombie);
        assert!(has_zombie);
        if db.is_some() {
            assert!(
                gameplay
                    .npc_world()
                    .graph()
                    .is_some_and(|g| g.node_count() > 100),
                "d1_town_01.ain graph should be loaded from the content db"
            );
            eprintln!(
                "town_01: {} NPCs, {} real models, {} placeholders",
                npc_total,
                gameplay.loaded_real_models(),
                gameplay.placeholder_models_used()
            );
            assert!(
                gameplay.loaded_real_models() > 0,
                "expected at least one real NPC MDL (zombie/headcrab) to load"
            );
        }
        let frame = gameplay.dynamic_frame();
        assert!(!frame.models.is_empty());
        assert_eq!(frame.instances.len(), npc_total);
        assert!(
            frame
                .instances
                .iter()
                .any(|i| i.model == 0 || i.model < frame.models.len() as u32)
        );
        // Ensure a zombie's instance points at a model with geometry.
        for instance in frame.instances {
            let model = &frame.models[instance.model as usize];
            assert!(
                !model.meshes.is_empty(),
                "model {} has no meshes",
                model.key
            );
        }
        let snap = gameplay.snapshot();
        assert_eq!(snap.npc_total, npc_total);
        assert_eq!(snap.npc_alive, npc_total);
        assert!(
            snap.npc_states
                .iter()
                .any(|(_, class, state, _, _)| class == "zombie" && state == "idle")
        );

        // NPC death forwards OnDeath into the map entity system: kill a
        // zombie that wires OnDeath outputs to the boarded-up building.
        let victim = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|n| n.class == NpcClass::Zombie && n.targetname == "bldg1_zombie3")
            .map(|n| n.id)
            .expect("bldg1_zombie3 in d1_town_01");
        gameplay
            .entities_mut()
            .accept_input(victim, "Kill", "", PLAYER_ENTITY, PLAYER_ENTITY);
        let collisions = CollisionWorld::empty();
        gameplay.pump_events(&collisions);
        assert!(
            gameplay
                .event_log()
                .iter()
                .any(|e| matches!(e, GameplayEvent::NpcDied { npc, .. } if *npc == victim))
        );
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::EntityOutput { caller, output, .. }
                if *caller == victim && output == "OnDeath"
        )));
        assert!(!gameplay.npc_world().npc(victim).expect("victim").alive);
        // Dead NPCs still produce a (darkened) render instance.
        let frame = gameplay.dynamic_frame();
        assert_eq!(frame.instances.len(), npc_total);
    }

    #[test]
    fn all_class_default_npc_models_load_from_shipped_content() {
        let Some(db) = open_db() else {
            eprintln!("HL2_DIR unset: skipping NPC default model load test");
            return;
        };
        for class in all_classes() {
            let config = config_for(class);
            let model = build_real_model(&db, config.default_model)
                .unwrap_or_else(|| panic!("default model {} should load", config.default_model));
            assert!(
                !model.meshes.is_empty(),
                "{} should have meshes",
                config.default_model
            );
            let textured = model.meshes.iter().filter(|m| m.texture.is_some()).count();
            eprintln!(
                "{}: {} meshes, {} textured, {} triangles",
                config.default_model,
                model.meshes.len(),
                textured,
                model
                    .meshes
                    .iter()
                    .map(|m| m.indices.len() / 3)
                    .sum::<usize>()
            );
        }
    }

    #[test]
    fn placeholder_box_mesh_is_valid() {
        for class in all_classes() {
            let model = placeholder_model(class);
            assert_eq!(model.meshes.len(), 1);
            let mesh = &model.meshes[0];
            assert_eq!(mesh.positions.len(), 24);
            assert_eq!(mesh.normals.len(), 24);
            assert_eq!(mesh.uv.len(), 24);
            assert_eq!(mesh.indices.len(), 36);
            assert!(mesh.texture.is_none());
            assert!(
                mesh.positions
                    .iter()
                    .all(|p| p.iter().all(|v| v.is_finite()))
            );
        }
    }
}
