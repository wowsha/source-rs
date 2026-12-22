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

use std::collections::{BTreeMap, HashMap, HashSet};

use engine_ai::{
    AiTickInput, AttackKind, DamageInfo, NavGraph, NpcAnimator, NpcClass, NpcEvent, NpcScriptSpec,
    NpcWorld, PlayerTarget, config_for,
};
use engine_core::collision::{CollisionQuery, Hull, Trace};
use engine_core::ids::EntityId;
use engine_core::scene::TextureData;
use engine_entities::{
    DoorState, Entity, EntityEvent, EntityState, EntitySystem, NpcActor, PLAYER_ENTITY,
    PlayerActor, TickContext,
};
use engine_interact::{InteractEvent, Vitals};
use engine_render::skinned::SkinnedFrame;
use engine_render::{
    DynamicModel, DynamicModelFrame, DynamicModelInstance, DynamicModelLighting, DynamicModelMesh,
};
use engine_story::{
    ScenePhase, SequencePhase, StoryEvent, StoryNpc, StoryPlayer, StoryRuntime, StoryTickContext,
};
use engine_world::CollisionWorld;
use glam::{Mat3, Mat4, Vec3};

use crate::interact;
use crate::npc_skinned::{
    MapActorPose, NpcSkinnedRuntime, npc_held_weapon, parse_bodygroup_selection,
};
use crate::physics::{self, PhysicsRuntime, PropAwareCollision};

/// Maximum console `[gameplay] io: ...` lines emitted before suppressing them.
const MAX_IO_LOG_LINES: usize = 250;
/// Maximum entries retained in the public gameplay event log.
const MAX_EVENT_LOG: usize = 512;
/// Initial player health for the sandbox slice.
pub const PLAYER_MAX_HEALTH: f32 = 100.0;

/// Shipped G-Man opening lines (Point Insertion intro): `(voice alias,
/// subtitle caption, duration seconds)`. All aliases resolve to real
/// `sound/vo/gman_misc/*.wav` waves in the shipped VO VPK; durations match
/// the decoded wave lengths so queued subtitles/voices line up.
pub const GMAN_INTRO_LINES: [(&str, &str, f32); 4] = [
    (
        "GMan_RiseShine",
        "Rise and shine, Mr. Freeman. Rise and shine.",
        6.65,
    ),
    (
        "GMan_02",
        "Not that I wish to imply you have been sleeping on the job. No one is more deserving of a rest. And all the effort in the world would have gone to waste until... well, let's just say your hour has come again.",
        20.98,
    ),
    (
        "GMan_03",
        "The right man in the wrong place can make all the difference in the world.",
        6.47,
    ),
    (
        "GMan_04",
        "So, wake up, Mr. Freeman. Wake up and smell the ashes.",
        7.3,
    ),
];

/// Total shipped G-Man opening speech duration (sum of [`GMAN_INTRO_LINES`]).
pub const GMAN_SPEECH_DURATION: f32 = 41.4;
/// Opening black-to-G-Man camera fade duration.
const GMAN_OPENING_FADE_DURATION: f32 = 1.5;
/// Final G-Man viewcontrol (`viewcontrol_final`) starts this long before the
/// last speech line finishes.
const GMAN_FINAL_CAMERA_LEAD: f32 = 2.0;
/// Fade to black over the closing part of the last G-Man line.
const GMAN_FADE_OUT_LEAD: f32 = 0.4;
/// Hold the black viewcontrol after speech finishes before cutting to the
/// train/player and starting the train ride.
const GMAN_POST_SPEECH_BLACK: f32 = 0.8;
/// Fade from black after cutting to the player inside the train.
const INTRO_TRAIN_FADE_IN_DURATION: f32 = 1.5;
/// G-Man close-up camera cuts (before the final camera lead-in). Every shot
/// stays below `point_viewcontrol.wait` (10s) so the camera never drops out.
const GMAN_CAMERA_CUTS: [(f32, &str); 4] = [
    (8.0, "viewcontrol_left_cheek"),
    (16.0, "viewcontrol_mouth"),
    (24.0, "viewcontrol_left_eye"),
    (32.0, "viewcontrol_left_cheek"),
];

/// Static/map `cycler_actor` entity (e.g. the Point Insertion G-Man) that
/// should render with its shipped studio model and idle pose.
#[derive(Debug, Clone, PartialEq)]
pub struct MapActor {
    pub id: EntityId,
    pub name: String,
    pub classname: String,
    pub model: String,
    pub position: Vec3,
    pub yaw: f32,
    /// True when the actor has a GPU-skinned idle model in the world pass;
    /// false uses the dynamic-model fallback path.
    pub skinned: bool,
}

/// Player pose sampled by gameplay each fixed step (feet origin + feet hull).
#[derive(Debug, Clone, Copy)]
pub struct PlayerView {
    pub position: Vec3,
    pub velocity: Vec3,
    pub eye: Vec3,
    pub hull: Hull,
}

/// Gameplay construction options.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GameplayOptions {
    /// Skip detected map intro sequences (e.g. d1_trainstation_01's train
    /// arrival) and leave the player at the map's `info_player_start` with
    /// controls unlocked from frame zero.
    pub skip_intro: bool,
}

/// Exact player start pose (feet origin + Source angles) used by the intro.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntroPose {
    pub feet: Vec3,
    pub yaw: f32,
    pub pitch: f32,
}

/// Phases of the Point Insertion / train-arrival intro.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntroPhase {
    Inactive,
    /// Opening fade from black onto the G-Man viewcontrol camera.
    FadeIn,
    /// G-Man speech plays on the shipped viewcontrol close-up cameras.
    GMan,
    /// Cut to the player in the train; the train ride begins only now.
    Riding,
    DoorsOpening,
    Done,
}

impl IntroPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Inactive => "inactive",
            Self::FadeIn => "fade_in",
            Self::GMan => "gman",
            Self::Riding => "riding",
            Self::DoorsOpening => "doors_opening",
            Self::Done => "done",
        }
    }
}

/// One dynamic collision box (world space), used for runtime doors,
/// func_brush blockers and the stationary train car interior once the intro
/// unlocks player control. `mins`/`maxs` stay the world-space AABB; the
/// oriented fields make rotating doors/OBBs exact.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicBox {
    pub mins: Vec3,
    pub maxs: Vec3,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Mat3,
    /// Owning map entity (`func_door*`, `prop_door_rotating`, `func_brush`)
    /// or `None` for synthetic/interior-slab boxes. Used by probes/debug.
    pub owner: Option<EntityId>,
}

impl DynamicBox {
    pub fn with_owner(mut self, owner: EntityId) -> Self {
        self.owner = Some(owner);
        self
    }

    #[allow(dead_code)]
    pub fn from_aabb(mins: Vec3, maxs: Vec3) -> Self {
        let lo = mins.min(maxs);
        let hi = mins.max(maxs);
        Self {
            mins: lo,
            maxs: hi,
            center: (lo + hi) * 0.5,
            half_extents: ((hi - lo) * 0.5).max(Vec3::splat(0.05)),
            rotation: Mat3::IDENTITY,
            owner: None,
        }
    }

    pub fn from_local_aabb(local_mins: Vec3, local_maxs: Vec3, transform: Mat4) -> Self {
        let lo = local_mins.min(local_maxs);
        let hi = local_mins.max(local_maxs);
        let local_center = (lo + hi) * 0.5;
        let half_extents = ((hi - lo) * 0.5).max(Vec3::splat(0.05));
        let raw = Mat3::from_mat4(transform);
        // Orthonormalize the basis (entity transforms are rigid rotations,
        // but guard against malformed/scale-contaminated matrices).
        let x = raw.x_axis;
        let y = raw.y_axis;
        let x_len = x.length();
        let y_len = y.length();
        let rotation = if x_len > 1e-4 && y_len > 1e-4 {
            let x = x / x_len;
            let y = (y - x * x.dot(y)).normalize_or_zero();
            let z = x.cross(y);
            if y.length_squared() > 0.5 && z.length_squared() > 0.5 {
                Mat3::from_cols(x, y, z)
            } else {
                Mat3::IDENTITY
            }
        } else {
            Mat3::IDENTITY
        };
        let center = transform.transform_point3(local_center);
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    let corner = center
                        + rotation
                            * Vec3::new(
                                sx * half_extents.x,
                                sy * half_extents.y,
                                sz * half_extents.z,
                            );
                    mins = mins.min(corner);
                    maxs = maxs.max(corner);
                }
            }
        }
        Self {
            mins,
            maxs,
            center,
            half_extents,
            rotation,
            owner: None,
        }
    }

    fn is_valid(&self) -> bool {
        self.center.is_finite()
            && self.half_extents.is_finite()
            && self.half_extents.min_element() > 0.0
            && self.rotation.is_finite()
    }
}

/// Collision query combining the static `CollisionWorld` with dynamic
/// oriented boxes (train car floor/walls, doors, func_brush blockers).
pub struct GameplayCollision<'a> {
    base: &'a CollisionWorld,
    boxes: &'a [DynamicBox],
}

impl<'a> GameplayCollision<'a> {
    pub fn new(base: &'a CollisionWorld, boxes: &'a [DynamicBox]) -> Self {
        Self { base, boxes }
    }
}

impl CollisionQuery for GameplayCollision<'_> {
    fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
        let mut best = self.base.sweep(hull, start, end);
        if best.startsolid {
            return best;
        }
        for dynamic_box in self.boxes {
            if !dynamic_box.is_valid() {
                continue;
            }
            if let Some((fraction, normal, startsolid)) = engine_world::sweep_oriented_box(
                hull,
                start,
                end,
                dynamic_box.center,
                dynamic_box.half_extents,
                dynamic_box.rotation,
            ) {
                if startsolid {
                    return Trace {
                        fraction: 0.0,
                        end: start,
                        normal: Vec3::ZERO,
                        startsolid: true,
                        allsolid: false,
                    };
                }
                if fraction < best.fraction {
                    best = Trace {
                        fraction,
                        end: start + (end - start) * fraction,
                        normal,
                        startsolid: false,
                        allsolid: false,
                    };
                }
            }
        }
        best
    }

    fn terrain_height(&self, x: f32, y: f32) -> Option<f32> {
        self.base.terrain_height_at(x, y)
    }

    fn ladders(&self) -> &[engine_core::collision::Ladder] {
        self.base.ladders()
    }
}

struct DynamicRenderEntity {
    entity: EntityId,
    model: u32,
}

#[derive(Debug, Clone, Copy)]
struct VisualBolt {
    origin: Vec3,
    dir: Vec3,
    distance: f32,
    speed: f32,
    age: f32,
}

#[derive(Debug, Clone, Copy)]
enum IntroCueKind {
    Camera(EntityId),
    CutToTrain,
}

#[derive(Debug, Clone, Copy)]
struct IntroCue {
    at: f32,
    kind: IntroCueKind,
}

#[derive(Debug, Clone, Copy)]
enum IntroAction {
    DisableCamera(EntityId),
    EnableCamera(EntityId),
    TriggerStartTrain(EntityId),
}

struct TrainIntro {
    phase: IntroPhase,
    time: f32,
    opening_fade_duration: f32,
    spawn_pose: IntroPose,
    train_id: EntityId,
    start_train_id: EntityId,
    local_offset: Vec3,
    initial_train_yaw: f32,
    station_relay: EntityId,
    door_ids: Vec<EntityId>,
    station_reached: bool,
    station_reached_time: Option<f32>,
    unlocked_time: Option<f32>,
    speech_end_time: f32,
    ride_start_time: Option<f32>,
    cues: Vec<IntroCue>,
    next_cue: usize,
    active_camera: Option<EntityId>,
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
    /// Explosive prop caught fire (audio ignition / burning cue).
    ExplosiveIgnited {
        entity: EntityId,
        position: [f32; 3],
        burn_time: f32,
    },
    /// Periodic burning crackle cue while an explosive prop burns.
    ExplosiveBurning {
        position: [f32; 3],
    },
    /// Explosive prop detonation (audio explosion cue + app FX burst).
    Explosion {
        position: [f32; 3],
        radius: f32,
        source: EntityId,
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
    pub intro_phase: Option<String>,
    pub intro_time: f32,
    pub intro_fade: f32,
    pub intro_locks_controls: bool,
    pub intro_spawn: Option<[f32; 3]>,
    pub dynamic_world_entities: usize,
    pub dynamic_colliders: usize,
    pub physics_bodies: usize,
    pub physics_awake: usize,
    pub physics_props: usize,
    pub ragdolls: usize,
    pub gravity_gun_active: bool,
    pub gravity_gun_holding: bool,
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
    // Dynamic-model rendering assets for NPCs + dynamic world brush/prop entities.
    model_assets: Vec<DynamicModel>,
    placeholder_indices: [u32; engine_ai::NpcClass::COUNT],
    npc_model_indices: Vec<u32>,
    dynamic_render_entities: Vec<DynamicRenderEntity>,
    model_instances: Vec<DynamicModelInstance>,
    /// Per-instance map lighting parallel to `model_instances` (leaf
    /// ambient cube + top-4 P6 world lights + occlusion-folded sun scale).
    model_lightings: Vec<DynamicModelLighting>,
    /// Previous-frame `(origin, lighting)` per instance slot; map lighting is
    /// static so stationary props/doors/NPCs reuse it instead of re-walking
    /// the BSP leaf tree/world-light list every frame.
    model_lighting_cache: Vec<(Vec3, DynamicModelLighting)>,
    /// Owned BSP lighting sampler (ambient cubes + world-lights lump).
    map_lighting: Option<engine_world::lighting::MapLighting>,
    loaded_real_models: usize,
    placeholder_models_used: usize,
    startup_outputs_fired: usize,
    // Interactable map entities (new module/crate) + their app bridge state.
    interact: Option<interact::InteractRuntime>,
    pending_changelevel: Option<(String, String)>,
    app_interact_events: Vec<InteractEvent>,
    /// One-shot barrel FX bursts queued for the app's WorldFx pass.
    pending_fx_explosions: Vec<(Vec3, f32)>,
    pending_fx_ignitions: Vec<Vec3>,
    use_held: bool,
    combat_health: f32,
    combat_armor: f32,
    pending_player_push: Vec3,
    dynamic_brush_meshes: usize,
    dynamic_prop_models: usize,
    intro: Option<TrainIntro>,
    dynamic_colliders: Vec<DynamicBox>,
    /// Local-space bounds for dynamic model doors (`prop_door_rotating`),
    /// resolved from the loaded `.mdl` meshes.
    dynamic_model_bounds: HashMap<EntityId, (Vec3, Vec3)>,
    /// Live `func_brush` enabled state (map-authored StartDisabled + story
    /// Enable/Disable/Toggle events).
    func_brush_enabled: HashMap<EntityId, bool>,
    /// Per-entity player-solid classification for brush-model entities
    /// (`*N` leaf brush contents; e.g. MONSTERCLIP-only clips are excluded).
    brush_model_player_solid: HashMap<EntityId, bool>,
    pending_player_teleport: Option<IntroPose>,
    // Story / sequence / environment runtime + app event queue.
    story: StoryRuntime,
    app_story_events: Vec<StoryEvent>,
    story_log_lines: usize,
    story_player_forward: Vec3,
    /// Dynamic-model palette indices preloaded for template-source entities
    /// so runtime-spawned clones can render.
    template_render_models: HashMap<EntityId, u32>,
    /// NPC model path -> palette index cache (also covers template sources).
    npc_model_by_path: HashMap<String, u32>,
    /// Entity ids created by successful runtime template spawns.
    spawned_template_entities: Vec<EntityId>,
    // Simulated weapon projectile visuals (placeholder dynamic models) plus
    // transient hitscan crossbow-bolt visual flies.
    projectile_model_indices: [u32; 5],
    projectile_instances: Vec<DynamicModelInstance>,
    visual_bolts: Vec<VisualBolt>,
    // Full physics + gravity gun + ragdolls (engine-physics bridge).
    physics: Option<PhysicsRuntime>,
    pending_player_support: Option<engine_physics::SupportInfo>,
    view_forward: Vec3,
    last_player_feet: Vec3,
    last_player_eye: Vec3,
    animators: Vec<NpcAnimator>,
    ragdolled: HashSet<EntityId>,
    /// Dead NPCs whose ragdoll/corpse was despawned (skip all rendering).
    despawned_npcs: HashSet<EntityId>,
    npc_equipment: HashMap<EntityId, String>,
    /// Per-NPC skinned studio-model cache + animation instances (GPU world pass).
    npc_skinned: NpcSkinnedRuntime,
    /// Map entity `skin` key per NPC id (default 0).
    npc_skins: HashMap<EntityId, u32>,
    /// Map entity `body` bodygroup selection per NPC id (default empty).
    npc_bodygroups: HashMap<EntityId, Vec<u8>>,
    /// Map entity `modelscale` per NPC id (default 1.0).
    npc_scales: HashMap<EntityId, f32>,
    /// Map `cycler_actor` entities (e.g. G-Man) rendered with real models.
    map_actors: Vec<MapActor>,
    cube_model_index: u32,
    physgun_viewmodel_index: Option<u32>,
    /// Externally owned dynamic instances (e.g. vehicles app bridge) drawn
    /// with the shared model palette after the built-in gameplay instances.
    external_instances: Vec<DynamicModelInstance>,
    /// Reusable per-step NPC actor / story NPC / prop-AABB scratch buffers.
    npc_actors_scratch: Vec<NpcActor>,
    story_npcs_scratch: Vec<StoryNpc>,
    npc_prop_boxes: Vec<(Vec3, Vec3)>,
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
        Self::new_with_options(map_bytes, db, map_name, GameplayOptions::default())
    }

    /// Like [`Self::new`] with explicit options (e.g. `skip_intro`).
    pub fn new_with_options(
        map_bytes: &[u8],
        db: Option<&engine_assets::AssetDb>,
        map_name: &str,
        options: GameplayOptions,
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
        let mut npc_equipment: HashMap<EntityId, String> = HashMap::new();
        let mut npc_skins: HashMap<EntityId, u32> = HashMap::new();
        let mut npc_bodygroups: HashMap<EntityId, Vec<u8>> = HashMap::new();
        let mut npc_scales: HashMap<EntityId, f32> = HashMap::new();
        for entity in entities.entities() {
            let Some(class) = NpcClass::from_classname(&entity.classname) else {
                continue;
            };
            let model = entity
                .key_str("model")
                .map(|m| m.trim())
                .filter(|m| !m.is_empty());
            // Preserve an explicit "0" (carries nothing); only a missing key
            // falls back to the class default weapon.
            if let Some(equipment) = entity
                .key_str("additionalequipment")
                .map(str::trim)
                .filter(|e| !e.is_empty())
            {
                npc_equipment.insert(entity.id, equipment.to_ascii_lowercase());
            }
            if let Some(skin) = entity.key_i64("skin") {
                npc_skins.insert(entity.id, skin.clamp(0, u32::MAX as i64) as u32);
            }
            if let Some(body) = entity.key_str("body") {
                let parsed = parse_bodygroup_selection(body);
                if !parsed.is_empty() {
                    npc_bodygroups.insert(entity.id, parsed);
                }
            }
            if let Some(scale) = entity
                .key_str("modelscale")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|s| s.is_finite() && *s > 0.0)
            {
                npc_scales.insert(entity.id, scale);
            }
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
            let summary: Vec<String> = NpcClass::ALL
                .iter()
                .filter_map(|c| class_counts.get(c).map(|n| format!("{}={}", c.label(), n)))
                .collect();
            eprintln!(
                "[gameplay] spawned {npc_count} NPC(s): {}",
                summary.join(", ")
            );
        } else {
            eprintln!(
                "[gameplay] spawned 0 supported NPCs ({})",
                NpcClass::ALL
                    .iter()
                    .map(|c| c.label())
                    .collect::<Vec<_>>()
                    .join("/")
            );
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
        let mut placeholder_indices = [0u32; NpcClass::COUNT];
        for class in all_classes() {
            let index = model_assets.len() as u32;
            model_assets.push(placeholder_model(class));
            placeholder_indices[class.index()] = index;
        }
        // Resolve the model for each spawned NPC (real MDL when content is
        // available, else its class placeholder), plus latent template-source
        // NPC models so runtime clones can spawn immediately. Distinct model
        // paths are parsed/decoded in parallel; insertion stays in first-seen
        // order so palette indices remain deterministic.
        struct NpcModelRequest {
            key: String,
            model: String,
            fallback_class: NpcClass,
        }
        let mut requests: Vec<NpcModelRequest> = Vec::new();
        let mut request_index: HashMap<String, usize> = HashMap::new();
        let mut push_request = |key: String, model: String, fallback_class: NpcClass| {
            if request_index.contains_key(&key) {
                return;
            }
            request_index.insert(key.clone(), requests.len());
            requests.push(NpcModelRequest {
                key,
                model,
                fallback_class,
            });
        };
        for npc in npc_world.npcs() {
            push_request(
                normalize_model_key(&npc.model),
                npc.model.clone(),
                npc.class,
            );
        }
        for entity in entities.entities() {
            let Some(class) = NpcClass::from_classname(&entity.classname) else {
                continue;
            };
            if !entities.is_template_source(entity.id) {
                continue;
            }
            let model = entity
                .key_str("model")
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| config_for(class).default_model.to_string());
            push_request(normalize_model_key(&model), model, class);
        }
        let loaded_models: Vec<Option<DynamicModel>> = match db {
            Some(db) if !requests.is_empty() => {
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .clamp(1, 8)
                    .min(requests.len());
                if workers <= 1 {
                    requests
                        .iter()
                        .map(|request| build_real_model(db, &request.model))
                        .collect()
                } else {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let requests_ref = &requests;
                    let next_ref = &next;
                    let mut all: Vec<(usize, Option<DynamicModel>)> = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..workers)
                            .map(|_| {
                                scope.spawn(move || {
                                    let mut local = Vec::new();
                                    loop {
                                        let index = next_ref
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        let Some(request) = requests_ref.get(index) else {
                                            break;
                                        };
                                        local.push((index, build_real_model(db, &request.model)));
                                    }
                                    local
                                })
                            })
                            .collect();
                        let mut all = Vec::new();
                        for handle in handles {
                            if let Ok(mut local) = handle.join() {
                                all.append(&mut local);
                            }
                        }
                        all
                    });
                    all.sort_by_key(|(index, _)| *index);
                    let mut ordered: Vec<Option<DynamicModel>> =
                        (0..requests.len()).map(|_| None).collect();
                    for (index, loaded) in all {
                        ordered[index] = loaded;
                    }
                    ordered
                }
            }
            _ => (0..requests.len()).map(|_| None).collect(),
        };
        let mut npc_model_by_path: HashMap<String, u32> = HashMap::new();
        let mut loaded_real_models = 0usize;
        let mut placeholder_models_used = 0usize;
        for (request, loaded) in requests.into_iter().zip(loaded_models) {
            let index = match loaded {
                Some(model) => {
                    let index = model_assets.len() as u32;
                    model_assets.push(model);
                    loaded_real_models += 1;
                    index
                }
                None => {
                    placeholder_models_used += 1;
                    placeholder_indices[class_slot(request.fallback_class)]
                }
            };
            npc_model_by_path.insert(request.key, index);
        }
        let npc_model_indices: Vec<u32> = npc_world
            .npcs()
            .iter()
            .map(|npc| {
                npc_model_by_path
                    .get(&normalize_model_key(&npc.model))
                    .copied()
                    .unwrap_or(placeholder_indices[class_slot(npc.class)])
            })
            .collect();
        if npc_count > 0 {
            eprintln!(
                "[gameplay] npc models: {} real MDL model(s) loaded, {} placeholder fallback(s) for {} NPC(s)",
                loaded_real_models, placeholder_models_used, npc_count
            );
        }

        // Per-NPC skinned studio models: load each distinct NPC model path
        // once and create an animation instance per NPC. Without content (or
        // for models whose skinned load fails) NPCs stay on the existing
        // static dynamic-model + procedural NpcAnimator fallback path.
        let mut npc_skinned = NpcSkinnedRuntime::new();
        if let Some(db) = db {
            let mut model_paths: Vec<String> = npc_world
                .npcs()
                .iter()
                .map(|npc| npc.model.clone())
                .collect();
            // Map `cycler_actor` models (e.g. G-Man) load in the same batch
            // so `setup_map_actors` gets a warm skinned cache.
            for entity in entities.entities() {
                if entity.classname.eq_ignore_ascii_case("cycler_actor")
                    && let Some(model) = entity
                        .key_str("model")
                        .map(str::trim)
                        .filter(|model| !model.is_empty())
                {
                    model_paths.push(model.to_string());
                }
            }
            let weapon_kinds: Vec<_> = npc_world
                .npcs()
                .iter()
                .filter_map(|npc| {
                    npc_held_weapon(npc.class, npc_equipment.get(&npc.id).map(String::as_str))
                })
                .collect();
            npc_skinned.preload_models_from_db(db, &model_paths, &weapon_kinds);
        }
        npc_skinned.sync_npcs(
            npc_world.npcs(),
            &npc_skins,
            &npc_bodygroups,
            &npc_scales,
            &npc_equipment,
        );
        if npc_count > 0 {
            eprintln!(
                "[gameplay] npc skinned runtime: {} distinct model(s), {} held weapon model(s), {}/{} NPC(s) on GPU skinning path",
                npc_skinned.loaded_model_count(),
                npc_skinned.loaded_weapon_model_count(),
                npc_skinned.skinned_npc_count(),
                npc_count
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

        // Placeholder dynamic models for simulated weapon projectiles:
        // distinct size/colour silhouettes along +X (rocket body, grenades,
        // AR2 energy orb, crossbow bolt). Transform/emissive lighting keeps
        // them readable while flying.
        let projectile_specs: [(&str, [f32; 3], Vec3, Vec3); 5] = [
            (
                "placeholder:proj_grenade",
                [0.34, 0.42, 0.26],
                Vec3::new(-4.5, -4.5, -4.5),
                Vec3::new(4.5, 4.5, 4.5),
            ),
            (
                "placeholder:proj_rocket",
                [0.78, 0.42, 0.20],
                Vec3::new(-11.0, -2.6, -2.6),
                Vec3::new(11.0, 2.6, 2.6),
            ),
            (
                "placeholder:proj_energy_orb",
                [0.25, 0.72, 1.0],
                Vec3::new(-6.0, -6.0, -6.0),
                Vec3::new(6.0, 6.0, 6.0),
            ),
            (
                "placeholder:proj_smg_grenade",
                [0.42, 0.44, 0.30],
                Vec3::new(-4.0, -4.0, -4.0),
                Vec3::new(4.0, 4.0, 4.0),
            ),
            (
                "placeholder:proj_crossbow_bolt",
                [0.78, 0.88, 1.0],
                Vec3::new(-15.0, -1.1, -1.1),
                Vec3::new(15.0, 1.1, 1.1),
            ),
        ];
        let mut projectile_model_indices = [0u32; 5];
        for (slot, (key, color, mins, maxs)) in projectile_specs.iter().enumerate() {
            let (positions, normals, uv, indices) = box_mesh(*mins, *maxs);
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

        // Shared unit cube for ragdoll proxy parts and the gravity-gun beam.
        let cube_model_index = model_assets.len() as u32;
        model_assets.push(physics_cube_model());
        // Gravity-gun viewmodel (`v_physcannon.mdl`) when content provides
        // it; graceful fallback: no viewmodel instance, HUD/log still work.
        let physgun_viewmodel_index = db.and_then(|db| {
            let model = build_real_model(db, "models/weapons/v_physcannon.mdl")?;
            let index = model_assets.len() as u32;
            model_assets.push(model);
            Some(index)
        });
        let animators = vec![NpcAnimator::new(); npc_count];
        let map_lighting = engine_world::lighting::MapLighting::from_bytes(map_bytes);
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
            dynamic_render_entities: Vec::new(),
            model_instances: Vec::new(),
            model_lightings: Vec::new(),
            model_lighting_cache: Vec::new(),
            map_lighting,
            loaded_real_models,
            placeholder_models_used,
            startup_outputs_fired: 0,
            interact: Some(interact),
            pending_changelevel: None,
            app_interact_events: Vec::new(),
            pending_fx_explosions: Vec::new(),
            pending_fx_ignitions: Vec::new(),
            use_held: false,
            combat_health: PLAYER_MAX_HEALTH,
            combat_armor: 0.0,
            pending_player_push: Vec3::ZERO,
            dynamic_brush_meshes: 0,
            dynamic_prop_models: 0,
            intro: None,
            dynamic_colliders: Vec::new(),
            dynamic_model_bounds: HashMap::new(),
            func_brush_enabled: HashMap::new(),
            brush_model_player_solid: HashMap::new(),
            pending_player_teleport: None,
            story,
            app_story_events: Vec::new(),
            story_log_lines: 0,
            story_player_forward: Vec3::X,
            template_render_models: HashMap::new(),
            npc_model_by_path,
            spawned_template_entities: Vec::new(),
            projectile_model_indices,
            projectile_instances: Vec::new(),
            visual_bolts: Vec::new(),
            physics: None,
            pending_player_support: None,
            view_forward: Vec3::X,
            last_player_feet: Vec3::ZERO,
            last_player_eye: Vec3::new(0.0, 0.0, 64.0),
            animators,
            ragdolled: HashSet::new(),
            despawned_npcs: HashSet::new(),
            npc_equipment,
            npc_skinned,
            npc_skins,
            npc_bodygroups,
            npc_scales,
            map_actors: Vec::new(),
            cube_model_index,
            physgun_viewmodel_index,
            external_instances: Vec::new(),
            npc_actors_scratch: Vec::new(),
            story_npcs_scratch: Vec::new(),
            npc_prop_boxes: Vec::new(),
        };
        game.init_func_brush_state();
        game.init_brush_model_player_solid(map_bytes);
        // Register map `cycler_actor` entities first so the dynamic world
        // asset pass knows which ones will be drawn through the skinned pass
        // (no dynamic-model duplicate for skinned G-Man).
        game.setup_map_actors(db);
        // Preload dynamic brush/prop models (including latent template
        // sources) before the initial OnNewGame/OnMapSpawn tick can spawn
        // template clones that need to render.
        game.build_dynamic_world_assets(map_bytes, db);
        game.collect_story_events();
        game.npc_skinned
            .refresh_scripted_poses(game.npc_world.npcs());
        // Spawn-time map logic: logic_auto fires OnNewGame/OnMapSpawn on its
        // first think (time 0). Train path initialization and parent
        // transforms also run on this first think.
        let empty_ctx = TickContext::default();
        game.entities.tick(0.0, &empty_ctx);
        let empty_world = CollisionWorld::empty();
        game.pump_events(&empty_world);

        // Train-arrival intro vertical slice (d1_trainstation_01): take over
        // the map's opening script, spawn at Valve's point_teleport
        // destination inside intro_train_2 and drive the ride through the
        // map's actual logic_relay/path_track/func_door outputs.
        game.setup_train_intro(options.skip_intro);
        game.rebuild_dynamic_colliders();

        eprintln!(
            "[gameplay] story slice ready: {} map-spawn outputs, graph nodes={}, npcs={}, health={:.0}, dynamic_world={} ({} brush meshes, {} prop models), intro={}",
            game.startup_outputs_fired,
            game.ai_graph_nodes,
            npc_count,
            game.player_health,
            game.dynamic_render_entities.len(),
            game.dynamic_brush_meshes,
            game.dynamic_prop_models,
            game.intro
                .as_ref()
                .map_or(IntroPhase::Inactive, |intro| intro.phase)
                .label(),
        );
        Ok(game)
    }

    /// Register map `cycler_actor` entities (the d1_trainstation_01 G-Man)
    /// so they render through the world skinned pass at their map transform
    /// with the real shipped studio model and a looping idle pose. Falls back
    /// to the dynamic-model path if the skinned model cannot be loaded.
    fn setup_map_actors(&mut self, db: Option<&engine_assets::AssetDb>) {
        struct RawActor {
            id: EntityId,
            name: String,
            classname: String,
            model: String,
            position: Vec3,
            yaw: f32,
            skin: u32,
            bodygroups: Vec<u8>,
        }
        let raw: Vec<RawActor> = self
            .entities
            .entities()
            .iter()
            .filter(|entity| entity.classname.eq_ignore_ascii_case("cycler_actor"))
            .filter_map(|entity| {
                let model = entity
                    .key_str("model")
                    .map(|m| m.trim().replace('\\', "/"))
                    .filter(|m| !m.is_empty())?;
                let skin = entity
                    .key_i64("skin")
                    .filter(|v| *v >= 0)
                    .unwrap_or(0)
                    .min(u32::MAX as i64) as u32;
                let bodygroups = entity
                    .key_str("body")
                    .map(parse_bodygroup_selection)
                    .unwrap_or_default();
                Some(RawActor {
                    id: entity.id,
                    name: entity.targetname.trim().to_string(),
                    classname: entity.classname.clone(),
                    model,
                    position: entity.world_origin,
                    yaw: entity.angles[1],
                    skin,
                    bodygroups,
                })
            })
            .collect();
        for actor in raw {
            let mut skinned = false;
            if let Some(db) = db
                && self.npc_skinned.ensure_model_from_db(db, &actor.model)
            {
                skinned = self.npc_skinned.register_cycler_actor(
                    actor.id,
                    &actor.model,
                    actor.skin,
                    actor.bodygroups,
                );
            }
            if !skinned {
                eprintln!(
                    "[gameplay] map actor {}[{}] model {} using dynamic fallback",
                    actor.name, actor.classname, actor.model
                );
            }
            self.map_actors.push(MapActor {
                id: actor.id,
                name: actor.name,
                classname: actor.classname,
                model: actor.model,
                position: actor.position,
                yaw: actor.yaw,
                skinned,
            });
        }
        if !self.map_actors.is_empty() {
            let names: Vec<&str> = self
                .map_actors
                .iter()
                .map(|actor| actor.name.as_str())
                .collect();
            eprintln!(
                "[gameplay] map actors: {} ({} skinned draw state(s), {})",
                self.map_actors.len(),
                self.npc_skinned.cycler_actor_count(),
                names.join(", ")
            );
        }
    }

    fn setup_train_intro(&mut self, skip_intro: bool) {
        let teleport_id = self
            .entities
            .find_by_name("point_teleport_destination")
            .into_iter()
            .find(|id| {
                self.entities
                    .entity(*id)
                    .is_some_and(|e| e.classname == "point_teleport")
            });
        let start_train_id = self
            .entities
            .find_by_name("logic_start_train")
            .into_iter()
            .find(|id| {
                self.entities
                    .entity(*id)
                    .is_some_and(|e| e.classname == "logic_relay")
            });
        let train_id = self
            .entities
            .find_by_name("intro_train_2")
            .into_iter()
            .find(|id| self.entities.track_train_state(*id).is_some());
        let station_relay = self
            .entities
            .find_by_name("relay_train_reached_station")
            .into_iter()
            .find(|id| {
                self.entities
                    .entity(*id)
                    .is_some_and(|e| e.classname == "logic_relay")
            });
        let door_ids: Vec<EntityId> = self
            .entities
            .find_by_name("train_door_2")
            .into_iter()
            .filter(|id| {
                self.entities
                    .entity(*id)
                    .is_some_and(|e| matches!(e.state, EntityState::Door(_)))
            })
            .collect();
        let has_trains = self.entities.track_train_entities().len() >= 2;
        let (Some(teleport_id), Some(start_train_id), Some(train_id), Some(station_relay)) =
            (teleport_id, start_train_id, train_id, station_relay)
        else {
            return;
        };
        if !has_trains || door_ids.is_empty() {
            return;
        }
        let viewcontrol = |name: &str| {
            self.entities.find_by_name(name).into_iter().find(|id| {
                self.entities
                    .entity(*id)
                    .is_some_and(|e| e.classname.eq_ignore_ascii_case("point_viewcontrol"))
            })
        };
        let left_eye = viewcontrol("viewcontrol_left_eye");
        let left_cheek = viewcontrol("viewcontrol_left_cheek");
        let mouth = viewcontrol("viewcontrol_mouth");
        let final_cam = viewcontrol("viewcontrol_final");
        let black = viewcontrol("viewcontrol_black");
        let gman = self.entities.find_by_name("gman").into_iter().find(|id| {
            self.entities
                .entity(*id)
                .is_some_and(|entity| entity.classname.eq_ignore_ascii_case("cycler_actor"))
        });
        let gman_origin = gman
            .and_then(|id| self.entities.entity(id))
            .map(|entity| entity.world_origin)
            .unwrap_or(Vec3::ZERO);

        // Suppress the map's own OnNewGame/HL1 opening cinematic relay chain
        // (and any stale startup viewcontrol/fade output): this intro takes
        // over the timeline and drives the shipped Point Insertion
        // point_viewcontrol entities directly. With --skip-intro the same
        // cleanup ensures the train stays parked and no black camera override
        // survives from the cancelled startup chain.
        self.entities.cancel_all_pending();
        self.story.cancel_scheduled_outputs();
        self.story.reset_view_controls(&self.entities);
        self.app_story_events.retain(|event| {
            !matches!(
                event,
                StoryEvent::CameraOverride { .. } | StoryEvent::PlayerControlLock { .. }
            )
        });
        self.event_log.retain(|event| {
            !matches!(
                event,
                GameplayEvent::Story { text }
                    if text.starts_with("camera override ")
                        || text.starts_with("player control ")
            )
        });
        if skip_intro {
            eprintln!("[gameplay] intro: skipped (--skip-intro); spawning at info_player_start");
            return;
        }
        let Some(teleport) = self.entities.entity(teleport_id) else {
            return;
        };
        let spawn_pose = IntroPose {
            feet: teleport.world_origin,
            yaw: teleport.angles[1],
            pitch: teleport.angles[0],
        };
        let Some(train) = self.entities.entity(train_id) else {
            return;
        };
        let initial_train_transform = train.transform;
        let initial_train_yaw = self
            .entities
            .track_train_snapshot(train_id)
            .map(|snap| snap.current_yaw)
            .unwrap_or(0.0);
        if initial_train_transform.determinant().abs() < 1e-8 {
            return;
        }
        let local_offset = initial_train_transform
            .inverse()
            .transform_point3(spawn_pose.feet);
        let speech_sum: f32 = GMAN_INTRO_LINES.iter().map(|(_, _, d)| *d).sum();
        let speech_end_time = if (speech_sum - GMAN_SPEECH_DURATION).abs() < 1e-3 {
            GMAN_SPEECH_DURATION
        } else {
            speech_sum
        };
        let camera_named = |name: &str| match name {
            "viewcontrol_left_eye" => left_eye,
            "viewcontrol_left_cheek" => left_cheek,
            "viewcontrol_mouth" => mouth,
            "viewcontrol_final" => final_cam,
            "viewcontrol_black" => black,
            _ => None,
        };
        let initial_camera = left_eye.or(left_cheek).or(mouth).or(final_cam);
        let final_at = (speech_end_time - GMAN_FINAL_CAMERA_LEAD).max(0.0);
        let mut cues: Vec<IntroCue> = Vec::new();
        for (at, name) in GMAN_CAMERA_CUTS {
            if at + 1e-4 >= final_at {
                continue;
            }
            if let Some(id) = camera_named(name) {
                cues.push(IntroCue {
                    at,
                    kind: IntroCueKind::Camera(id),
                });
            }
        }
        if let Some(id) = final_cam {
            cues.push(IntroCue {
                at: final_at,
                kind: IntroCueKind::Camera(id),
            });
        }
        if let Some(id) = black {
            cues.push(IntroCue {
                at: speech_end_time,
                kind: IntroCueKind::Camera(id),
            });
        }
        cues.push(IntroCue {
            at: speech_end_time + GMAN_POST_SPEECH_BLACK,
            kind: IntroCueKind::CutToTrain,
        });
        cues.sort_by(|a, b| a.at.total_cmp(&b.at));
        let intro = TrainIntro {
            phase: IntroPhase::FadeIn,
            time: 0.0,
            opening_fade_duration: GMAN_OPENING_FADE_DURATION,
            spawn_pose,
            train_id,
            start_train_id,
            local_offset,
            initial_train_yaw,
            station_relay,
            door_ids,
            station_reached: false,
            station_reached_time: None,
            unlocked_time: None,
            speech_end_time,
            ride_start_time: None,
            cues,
            next_cue: 0,
            active_camera: initial_camera,
        };
        eprintln!(
            "[gameplay] intro: spawn at Valve point_teleport_destination ({:.2}, {:.2}, {:.2}) yaw {:.1} pitch {:.1} (inside intro_train_2, local offset {:.1},{:.1},{:.1})",
            spawn_pose.feet.x,
            spawn_pose.feet.y,
            spawn_pose.feet.z,
            spawn_pose.yaw,
            spawn_pose.pitch,
            local_offset.x,
            local_offset.y,
            local_offset.z,
        );
        eprintln!(
            "[gameplay] intro: phase fade_in -> G-Man viewcontrol cinematic ({:.2}s shipped speech, train starts at t={:.2})",
            speech_end_time,
            speech_end_time + GMAN_POST_SPEECH_BLACK,
        );
        self.intro = Some(intro);
        // Queue the shipped G-Man opening lines immediately. The first line
        // starts on this very tick while the camera is already on G-Man;
        // subsequent lines follow at their shipped wave durations.
        for (alias, caption, duration) in GMAN_INTRO_LINES {
            self.story
                .speak_dialogue("G-Man", caption, Some(alias), duration, gman, gman_origin);
        }
        if let Some(camera) = initial_camera {
            self.entities
                .accept_input(camera, "Enable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        }
        // Deliver the initial viewcontrol Enable + dialogue events now so
        // the camera override and first line are live before the first frame
        // (headless screenshots/probes and the windowed first frame agree).
        self.pump_events(&CollisionWorld::empty());
        eprintln!(
            "[gameplay] intro: queued {} G-Man voice line(s) with viewcontrol camera {}",
            GMAN_INTRO_LINES.len(),
            initial_camera.map_or("none".to_string(), |id| self.entity_display_name(id)),
        );
    }

    /// Classify every brush-model entity's `*N` leaf brushes against the
    /// player-solid contents mask. `func_brush` clips authored as
    /// MONSTERCLIP-only (e.g. NPC/turnstile clips) must not become invisible
    /// player blockers just because they are tracked dynamically.
    fn init_brush_model_player_solid(&mut self, map_bytes: &[u8]) {
        let Ok(bsp) = asset_bsp::BspFile::parse(map_bytes) else {
            return;
        };
        let mut cache: HashMap<usize, bool> = HashMap::new();
        let mut values: Vec<(EntityId, bool)> = Vec::new();
        for entity in self.entities.entities() {
            let Some(model) = entity.model.as_deref() else {
                continue;
            };
            let Some(index) = model
                .trim()
                .strip_prefix('*')
                .and_then(|digits| digits.trim().parse::<usize>().ok())
            else {
                continue;
            };
            let solid = *cache
                .entry(index)
                .or_insert_with(|| engine_world::brush_model_is_player_solid(&bsp, index));
            values.push((entity.id, solid));
        }
        for (id, solid) in values {
            self.brush_model_player_solid.insert(id, solid);
        }
    }

    fn init_func_brush_state(&mut self) {
        let states: Vec<(EntityId, bool)> = self
            .entities
            .entities()
            .iter()
            .filter(|entity| entity.classname == "func_brush")
            .map(|entity| {
                let start_disabled = entity
                    .key_i64("StartDisabled")
                    .map(|v| v != 0)
                    .unwrap_or_else(|| {
                        entity.key_str("StartDisabled").is_some_and(|s| {
                            matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
                        })
                    });
                (entity.id, !start_disabled)
            })
            .collect();
        for (id, enabled) in states {
            self.func_brush_enabled.insert(id, enabled);
        }
    }

    fn has_dynamic_ancestor(&self, id: EntityId) -> bool {
        let mut cursor = self.entities.entity(id).and_then(|entity| entity.parent);
        for _ in 0..16 {
            let Some(parent_id) = cursor else {
                return false;
            };
            let Some(parent) = self.entities.entity(parent_id) else {
                return false;
            };
            if matches!(
                parent.classname.as_str(),
                "func_tracktrain"
                    | "func_door"
                    | "func_door_rotating"
                    | "prop_door_rotating"
                    | "func_physbox"
            ) {
                return true;
            }
            cursor = parent.parent;
        }
        false
    }

    fn build_dynamic_world_assets(
        &mut self,
        map_bytes: &[u8],
        db: Option<&engine_assets::AssetDb>,
    ) {
        let skinned_actor_ids: HashSet<EntityId> = self
            .map_actors
            .iter()
            .filter(|actor| actor.skinned)
            .map(|actor| actor.id)
            .collect();
        let candidates: Vec<(EntityId, String, Option<String>, bool, bool)> = self
            .entities
            .entities()
            .iter()
            .filter_map(|entity| {
                let is_template = self.entities.is_template_source(entity.id);
                let is_train = matches!(entity.state, EntityState::TrackTrain(_));
                let is_hinged = matches!(entity.state, EntityState::HingedBox(_));
                let is_door = matches!(entity.state, EntityState::Door(_));
                let has_dynamic_ancestor = self.has_dynamic_ancestor(entity.id);
                let is_model = entity
                    .model
                    .as_deref()
                    .is_some_and(|m| m.trim().starts_with('*'));
                let is_prop_dynamic = matches!(
                    entity.classname.as_str(),
                    "prop_dynamic" | "prop_dynamic_override" | "prop_dynamic_ornament"
                );
                let is_func_brush = entity.classname == "func_brush";
                let is_unskinned_cycler =
                    entity.classname == "cycler_actor" && !skinned_actor_ids.contains(&entity.id);
                let active_render = if is_model {
                    is_train
                        || is_hinged
                        || is_door
                        || is_func_brush
                        || ((is_prop_dynamic || entity.classname == "cycler_actor" || is_door)
                            && has_dynamic_ancestor)
                } else {
                    is_door || (is_prop_dynamic && has_dynamic_ancestor) || is_unskinned_cycler
                };
                let preload_template = is_template
                    && template_dynamic_renderable(&entity.classname, entity.model.as_deref());
                if !active_render && !preload_template {
                    return None;
                }
                Some((
                    entity.id,
                    entity.classname.clone(),
                    entity.model.clone(),
                    active_render,
                    preload_template,
                ))
            })
            .collect();
        let mut brush_cache: HashMap<usize, Option<u32>> = HashMap::new();
        let mut prop_cache: HashMap<String, Option<u32>> = HashMap::new();
        // Preload distinct dynamic `.mdl` assets in parallel; brush meshes
        // stay sequential because they are cheap BSP geometry extraction.
        let mut preloaded_props: HashMap<String, Option<DynamicModel>> = HashMap::new();
        if let Some(db) = db {
            let mut unique: Vec<(String, String)> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for (_, _, model, active_render, preload_template) in &candidates {
                if !(*active_render || *preload_template) {
                    continue;
                }
                let Some(model) = model.as_deref() else {
                    continue;
                };
                let model = model.trim();
                if model.is_empty() || model.starts_with('*') {
                    continue;
                }
                let key = normalize_model_key(model);
                if seen.insert(key.clone()) {
                    unique.push((key, model.to_string()));
                }
            }
            if !unique.is_empty() {
                let workers = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
                    .clamp(1, 8)
                    .min(unique.len());
                let loaded: Vec<(String, Option<DynamicModel>)> = if workers <= 1 {
                    unique
                        .iter()
                        .map(|(key, model)| (key.clone(), build_real_model(db, model)))
                        .collect()
                } else {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let unique_ref = &unique;
                    let next_ref = &next;
                    let mut all = std::thread::scope(|scope| {
                        let handles: Vec<_> = (0..workers)
                            .map(|_| {
                                scope.spawn(move || {
                                    let mut local = Vec::new();
                                    loop {
                                        let index = next_ref
                                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        let Some((key, model)) = unique_ref.get(index) else {
                                            break;
                                        };
                                        local.push((key.clone(), build_real_model(db, model)));
                                    }
                                    local
                                })
                            })
                            .collect();
                        let mut all = Vec::with_capacity(unique_ref.len());
                        for handle in handles {
                            if let Ok(mut local) = handle.join() {
                                all.append(&mut local);
                            }
                        }
                        all
                    });
                    all.sort_by(|a, b| a.0.cmp(&b.0));
                    all
                };
                for (key, model) in loaded {
                    preloaded_props.insert(key, model);
                }
            }
        }
        for (entity_id, _classname, model, active_render, preload_template) in candidates {
            let Some(model) = model else {
                continue;
            };
            let model = model.trim();
            if let Some(index_str) = model.strip_prefix('*') {
                let Ok(model_index) = index_str.trim().parse::<usize>() else {
                    continue;
                };
                let asset = *brush_cache.entry(model_index).or_insert_with(|| {
                    let chunks = engine_world::build_brush_model_meshes(map_bytes, model_index)
                        .unwrap_or_else(|e| {
                            eprintln!(
                                "[gameplay] warning: failed to build dynamic brush mesh *{model_index}: {e}"
                            );
                            Vec::new()
                        });
                    if chunks.is_empty() {
                        return None;
                    }
                    // Brush-entity faces carry VRAD-baked synthetic material
                    // names (`maps/<map>/<base>_x_y_z`); retarget them to the
                    // base material (same rule as `wire_textures`) and merge
                    // per material before resolving textures, otherwise each
                    // face would be a separate untextured pastel chunk.
                    let mut by_material: BTreeMap<String, DynamicModelMesh> = BTreeMap::new();
                    for chunk in chunks {
                        let raw_material =
                            chunk.material.clone().unwrap_or_else(|| "tool".into());
                        let material = match crate::synthetic_base_material(&raw_material) {
                            Some(base) => base.to_string(),
                            None => raw_material,
                        };
                        if let Some(existing) = by_material.get_mut(&material) {
                            let base = existing.positions.len() as u32;
                            existing.positions.extend_from_slice(&chunk.positions);
                            existing.normals.extend_from_slice(&chunk.normals);
                            existing.uv.extend_from_slice(&chunk.uv);
                            existing
                                .indices
                                .extend(chunk.indices.into_iter().map(|i| base + i));
                        } else {
                            by_material.insert(
                                material.clone(),
                                DynamicModelMesh {
                                    material,
                                    positions: chunk.positions,
                                    normals: chunk.normals,
                                    uv: chunk.uv,
                                    indices: chunk.indices,
                                    texture: None,
                                    color: chunk.color,
                                },
                            );
                        }
                    }
                    let meshes: Vec<DynamicModelMesh> = by_material
                        .into_values()
                        .map(|mut mesh| {
                            let texture = db.and_then(|db| {
                                db.texture_data(&mesh.material).ok().flatten()
                            });
                            if texture.is_some() {
                                mesh.color = [1.0, 1.0, 1.0];
                            }
                            mesh.texture = texture;
                            mesh
                        })
                        .collect();
                    if meshes.is_empty() {
                        return None;
                    }
                    let index = self.model_assets.len() as u32;
                    self.model_assets.push(DynamicModel {
                        key: format!("brush:{model_index}"),
                        revision: 1,
                        meshes,
                    });
                    self.dynamic_brush_meshes += 1;
                    Some(index)
                });
                if let Some(model_asset) = asset {
                    if preload_template {
                        self.template_render_models.insert(entity_id, model_asset);
                    }
                    if active_render {
                        self.dynamic_render_entities.push(DynamicRenderEntity {
                            entity: entity_id,
                            model: model_asset,
                        });
                    }
                }
            } else if active_render || preload_template {
                let key = normalize_model_key(model);
                let asset = match prop_cache.get(&key) {
                    Some(asset) => *asset,
                    None => {
                        let built = if let Some(built) = preloaded_props.remove(&key) {
                            built
                        } else {
                            db.and_then(|db| build_real_model(db, model))
                        };
                        let asset = match built {
                            Some(model) => {
                                let index = self.model_assets.len() as u32;
                                self.model_assets.push(model);
                                self.dynamic_prop_models += 1;
                                Some(index)
                            }
                            None => {
                                eprintln!(
                                    "[gameplay] warning: dynamic prop model '{model}' unavailable; skipping child render"
                                );
                                None
                            }
                        };
                        prop_cache.insert(key, asset);
                        asset
                    }
                };
                if let Some(model_asset) = asset {
                    if let Some(bounds) =
                        dynamic_model_local_bounds(&self.model_assets[model_asset as usize])
                    {
                        self.dynamic_model_bounds.insert(entity_id, bounds);
                    }
                    if preload_template {
                        self.template_render_models.insert(entity_id, model_asset);
                    }
                    if active_render {
                        self.dynamic_render_entities.push(DynamicRenderEntity {
                            entity: entity_id,
                            model: model_asset,
                        });
                    }
                }
            }
        }
    }

    /// Clone entities requested by `point_template` / `env_entity_maker`
    /// story inputs into the entity world and register them with NPC,
    /// interactable, dynamic-render and story subsystems.
    fn apply_template_spawn_requests(&mut self) {
        let requests = self.story.take_template_spawn_requests();
        if requests.is_empty() {
            return;
        }
        for request in requests {
            let Some(template_id) = request.template_entity else {
                eprintln!(
                    "[gameplay] template spawn skipped: no point_template for caller #{}",
                    request.caller.0
                );
                continue;
            };
            let spawned =
                self.entities
                    .spawn_template_from(template_id, request.origin, request.angles);
            for clone_id in &spawned {
                self.register_spawned_template_entity(*clone_id);
            }
            if !spawned.is_empty() {
                eprintln!(
                    "[gameplay] template spawn [{}] -> {} entities at ({:.1},{:.1},{:.1}) from caller #{}",
                    request.templates.join(","),
                    spawned.len(),
                    request.origin.x,
                    request.origin.y,
                    request.origin.z,
                    request.caller.0
                );
                self.spawned_template_entities.extend(spawned);
            }
        }
    }

    fn register_spawned_template_entity(&mut self, clone_id: EntityId) {
        let Some(entity) = self.entities.entity(clone_id).cloned() else {
            return;
        };
        let source_id = self.entities.template_source_of(clone_id);
        if let Some(source_id) = source_id
            && let Some(model) = self.template_render_models.get(&source_id).copied()
            && !self
                .dynamic_render_entities
                .iter()
                .any(|render| render.entity == clone_id)
        {
            self.dynamic_render_entities.push(DynamicRenderEntity {
                entity: clone_id,
                model,
            });
        }
        if let Some(interact) = self.interact.as_mut() {
            interact.register_entity(&entity);
        }
        if NpcClass::from_classname(&entity.classname).is_some() {
            self.spawn_npc_from_template_entity(&entity);
        }
        self.story.register_entity(&entity);
    }

    fn spawn_npc_from_template_entity(&mut self, entity: &Entity) -> bool {
        let Some(class) = NpcClass::from_classname(&entity.classname) else {
            return false;
        };
        if self.npc_world.npc(entity.id).is_some() {
            return false;
        }
        let model = entity
            .key_str("model")
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| config_for(class).default_model.to_string());
        if let Some(equipment) = entity
            .key_str("additionalequipment")
            .map(str::trim)
            .filter(|e| !e.is_empty())
        {
            self.npc_equipment
                .insert(entity.id, equipment.to_ascii_lowercase());
        }
        if let Some(scale) = entity
            .key_str("modelscale")
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|s| s.is_finite() && *s > 0.0)
        {
            self.npc_scales.insert(entity.id, scale);
        }
        if let Some(skin) = entity.key_i64("skin") {
            self.npc_skins
                .insert(entity.id, skin.clamp(0, u32::MAX as i64) as u32);
        }
        if let Some(body) = entity.key_str("body") {
            let parsed = parse_bodygroup_selection(body);
            if !parsed.is_empty() {
                self.npc_bodygroups.insert(entity.id, parsed);
            }
        }
        let model_index = self
            .npc_model_by_path
            .get(&normalize_model_key(&model))
            .copied()
            .unwrap_or(self.placeholder_indices[class_slot(class)]);
        if self
            .npc_world
            .spawn_from_classname(
                entity.id,
                &entity.classname,
                entity.world_origin,
                entity.angles[1],
                Some(&model),
                &entity.targetname,
            )
            .is_none()
        {
            return false;
        }
        self.npc_model_indices.push(model_index);
        self.animators.push(NpcAnimator::new());
        true
    }
    pub fn time(&self) -> f32 {
        self.entities.time()
    }

    /// Entity ids created by runtime template spawns since map load.
    pub fn spawned_template_entities(&self) -> &[EntityId] {
        &self.spawned_template_entities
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

    /// Map `cycler_actor` entities (e.g. G-Man) with their render state.
    pub fn map_actors(&self) -> &[MapActor] {
        &self.map_actors
    }

    pub fn map_actor(&self, id: EntityId) -> Option<&MapActor> {
        self.map_actors.iter().find(|actor| actor.id == id)
    }

    /// True for the map's G-Man `cycler_actor` entity (used to route its
    /// story dialogue line to the audio director without double-playing
    /// speaker/scripted-sentence voices).
    pub fn is_gman_actor(&self, id: EntityId) -> bool {
        self.map_actors.iter().any(|actor| {
            actor.id == id
                && (actor.name.eq_ignore_ascii_case("gman")
                    || actor.model.to_ascii_lowercase().contains("gman"))
        })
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

    /// Whether a dead NPC's ragdoll/corpse was despawned and its skinned
    /// state/rendering cleaned up.
    #[allow(dead_code)]
    pub fn is_npc_despawned(&self, id: EntityId) -> bool {
        self.despawned_npcs.contains(&id)
    }

    #[allow(dead_code)]
    pub fn has_skinned_npc_state(&self, id: EntityId) -> bool {
        self.npc_skinned.has_skinned_state(id)
    }

    /// Brush model indices (`model "*N"`) with at least one broken breakable
    /// brush, used by the renderer paths to hide their static scene chunks.
    pub fn broken_brush_models(&self) -> Option<&HashSet<u32>> {
        self.interact
            .as_ref()
            .map(|runtime| runtime.world().broken_brush_models())
    }

    /// Apply pending broken-brush collision removals to the shared
    /// [`CollisionWorld`] (all Rust queries skip disabled models immediately)
    /// and to the Rapier static colliders in the physics runtime. Idempotent:
    /// each break is synced once via the InteractWorld pending queue.
    pub fn sync_breakable_brush_collision(&mut self, collision: &CollisionWorld) {
        let pending = self
            .interact
            .as_mut()
            .map(|runtime| runtime.world_mut().take_pending_brush_breaks())
            .unwrap_or_default();
        for model_index in pending {
            let disabled = collision.disable_brush_model(model_index);
            let rapier_removed = self
                .physics
                .as_mut()
                .map(|physics| physics.remove_static_brush_model(model_index))
                .unwrap_or(0);
            eprintln!(
                "[gameplay] breakable brush model *{model_index}: collision disabled={disabled} (rapier static colliders removed={rapier_removed})"
            );
        }
    }

    /// Append externally owned dynamic models (e.g. vehicle models) to the
    /// shared palette and return the index of the first added model.
    pub fn add_dynamic_models(&mut self, models: Vec<DynamicModel>) -> u32 {
        let base = self.model_assets.len() as u32;
        self.model_assets.extend(models);
        base
    }

    /// Replace the external dynamic instances appended to each dynamic frame.
    pub fn set_external_instances(&mut self, instances: Vec<DynamicModelInstance>) {
        self.external_instances = instances;
    }

    /// Story / sequence / environment runtime.
    pub fn story(&self) -> &StoryRuntime {
        &self.story
    }

    #[cfg(test)]
    pub(crate) fn npc_skinned_runtime(&self) -> &NpcSkinnedRuntime {
        &self.npc_skinned
    }

    #[cfg(test)]
    pub(crate) fn npc_skinned_runtime_mut(&mut self) -> &mut NpcSkinnedRuntime {
        &mut self.npc_skinned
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
            if !projectile.position.is_finite() || !projectile.velocity.is_finite() {
                continue;
            }
            let slot = match projectile.kind {
                engine_combat::ProjectileKind::FragGrenade => 0,
                engine_combat::ProjectileKind::Rocket => 1,
                engine_combat::ProjectileKind::EnergyOrb => 2,
                engine_combat::ProjectileKind::SmgGrenade => 3,
            };
            let tint = match projectile.kind {
                engine_combat::ProjectileKind::EnergyOrb => [0.85, 0.95, 1.15],
                engine_combat::ProjectileKind::Rocket => [1.0, 0.95, 0.9],
                _ => [1.0, 1.0, 1.0],
            };
            // Translate first, then orient the local +X axis along velocity;
            // the previous `rotation * translation` order rotated the world
            // position itself and put projectiles far off their true path.
            let mut transform = Mat4::from_translation(projectile.position);
            if projectile.velocity.length_squared() > 1.0 {
                let dir = projectile.velocity.normalize();
                transform *= Mat4::from_quat(glam::Quat::from_rotation_arc(Vec3::X, dir));
            }
            self.projectile_instances.push(DynamicModelInstance {
                model: self.projectile_model_indices[slot],
                transform,
                tint,
            });
        }
    }

    /// Spawn a transient visual crossbow bolt along a hitscan shot. The
    /// engine-combat crossbow is hitscan; this moves a visible bolt model
    /// from `origin` along `direction` over `distance` so shots read as
    /// physical bolts in flight.
    pub fn spawn_crossbow_bolt(&mut self, origin: Vec3, direction: Vec3, distance: f32) {
        if !origin.is_finite() || !direction.is_finite() {
            return;
        }
        let dir = direction.normalize_or_zero();
        if dir.length_squared() < 0.5 {
            return;
        }
        let distance = if distance.is_finite() {
            distance.clamp(8.0, 6000.0)
        } else {
            4000.0
        };
        if self.visual_bolts.len() >= 16 {
            self.visual_bolts.remove(0);
        }
        self.visual_bolts.push(VisualBolt {
            origin,
            dir,
            distance,
            speed: 2600.0,
            age: 0.0,
        });
    }

    pub fn visual_bolt_count(&self) -> usize {
        self.visual_bolts.len()
    }

    fn advance_visual_bolts(&mut self, dt: f32) {
        for bolt in &mut self.visual_bolts {
            bolt.age += dt;
        }
        self.visual_bolts
            .retain(|bolt| bolt.age * bolt.speed < bolt.distance);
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

    /// Dynamic-prop support under the player from the last step (snap feet to
    /// `top`, zero downward velocity, mark grounded in the caller).
    pub fn take_player_support(&mut self) -> Option<engine_physics::SupportInfo> {
        self.pending_player_support.take()
    }

    /// Build the full physics world (Rapier static colliders from the map +
    /// dynamic bodies for every `prop_physics`). Safe to call multiple times.
    pub fn init_physics(&mut self, collision: &CollisionWorld) {
        self.ensure_physics(collision);
    }

    fn ensure_physics(&mut self, collision: &CollisionWorld) {
        if self.physics.is_some() {
            return;
        }
        let runtime = {
            let Some(interact) = self.interact.as_mut() else {
                return;
            };
            PhysicsRuntime::new(collision, interact.world_mut())
        };
        let report = runtime.static_report();
        eprintln!(
            "[gameplay] physics: {} (bodies={}, props={}, static brushes={} (+{} fallback), obbs={}, triangles={} in {} collider(s))",
            runtime.summary_line(),
            runtime.world.body_count(),
            runtime.world.collider_count(),
            report.brushes,
            report.brush_fallbacks,
            report.obbs,
            report.triangles,
            report.triangle_colliders,
        );
        self.physics = Some(runtime);
        self.sync_physics_dynamic_colliders();
    }

    pub fn physics(&self) -> Option<&PhysicsRuntime> {
        self.physics.as_ref()
    }

    pub fn physics_mut(&mut self) -> Option<&mut PhysicsRuntime> {
        self.physics.as_mut()
    }

    /// Step the vehicle runtime with dynamic props/NPCs as obstacles and
    /// route vehicle impacts through this gameplay's existing physics,
    /// interact and NPC state. Kept in `gameplay` so the physics / NPC /
    /// interact borrows stay disjoint.
    pub fn step_vehicles_fixed(
        &mut self,
        vehicles: &mut crate::vehicle::VehicleRuntime,
        dt: f32,
        active_input: engine_vehicle::VehicleInput,
        collision: &CollisionWorld,
        player: &mut engine_player::PlayerController,
    ) -> Vec<engine_vehicle::VehicleEvent> {
        let Gameplay {
            physics,
            npc_world,
            interact,
            ..
        } = self;
        let mut fallback_interact = engine_interact::InteractWorld::default();
        let interact_world = match interact.as_mut() {
            Some(runtime) => runtime.world_mut(),
            None => &mut fallback_interact,
        };
        vehicles.step_fixed_with_physics(
            dt,
            active_input,
            collision,
            player,
            physics.as_mut(),
            npc_world,
            interact_world,
        )
    }

    /// View forward used by the gravity-gun hold controller (set by the app
    /// every frame; headless callers should set it before stepping).
    pub fn set_view_forward(&mut self, forward: Vec3) {
        if forward.is_finite() && forward.length_squared() > 1e-6 {
            self.view_forward = forward.normalize();
        }
    }

    pub fn gravity_gun_active(&self) -> bool {
        self.physics.as_ref().is_some_and(|p| p.gravity_gun_active)
    }

    /// Toggle the zero-point energy field manipulator (weapon slot 6).
    pub fn set_gravity_gun_active(&mut self, active: bool) {
        if let Some(physics) = self.physics.as_mut() {
            physics.set_gravity_gun_active(active);
        }
        self.push_physics_notices();
    }

    /// LMB while the gravity gun is active: pick up / release a prop.
    pub fn gravity_gun_primary(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> Option<engine_physics::GravityGunEvent> {
        let event = {
            let physics = self.physics.as_mut()?;
            if !physics.gravity_gun_active {
                return None;
            }
            physics.gravity_gun_primary(eye, forward, player_velocity)
        };
        self.push_physics_notices();
        Some(event)
    }

    /// RMB while the gravity gun is active: launch held prop / punch.
    pub fn gravity_gun_secondary(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        player_velocity: Vec3,
    ) -> Option<engine_physics::GravityGunEvent> {
        let event = {
            let physics = self.physics.as_mut()?;
            if !physics.gravity_gun_active {
                return None;
            }
            physics.gravity_gun_secondary(eye, forward, player_velocity)
        };
        self.push_physics_notices();
        Some(event)
    }

    /// Roll the held prop around the view axis (mouse wheel / Q/E).
    pub fn gravity_gun_rotate(&mut self, input: f32) {
        if let Some(physics) = self.physics.as_mut() {
            physics.add_rotate_input(input);
        }
    }

    pub fn gravity_gun_snapshot(&self) -> Option<engine_physics::GravityGunSnapshot> {
        self.physics.as_ref().map(|p| p.gravity_gun_snapshot())
    }

    fn push_physics_notices(&mut self) {
        let notices = self
            .physics
            .as_mut()
            .map(|p| p.take_notices())
            .unwrap_or_default();
        for text in notices {
            eprintln!("[gameplay] {text}");
            self.push_event(GameplayEvent::Interact { text: text.clone() });
            if self.app_interact_events.len() >= 1024 {
                self.app_interact_events.drain(0..256);
            }
            self.app_interact_events.push(InteractEvent::Notice {
                text,
                position: None,
            });
        }
    }

    /// Pending `trigger_changelevel` destination `(map, landmark)`.
    pub fn take_changelevel_request(&mut self) -> Option<(String, String)> {
        self.pending_changelevel.take()
    }

    /// Pickup/station/notice events for the app's combat + HUD bridge.
    pub fn drain_app_interact_events(&mut self) -> Vec<InteractEvent> {
        std::mem::take(&mut self.app_interact_events)
    }

    /// One-shot explosive barrel detonations queued for the app FX pass:
    /// `(position, radius)` pairs.
    pub fn drain_pending_fx_explosions(&mut self) -> Vec<(Vec3, f32)> {
        std::mem::take(&mut self.pending_fx_explosions)
    }

    /// One-shot explosive barrel ignition bursts queued for the app FX pass.
    pub fn drain_pending_fx_ignitions(&mut self) -> Vec<Vec3> {
        std::mem::take(&mut self.pending_fx_ignitions)
    }

    /// World-space centers of live burning explosive barrels for continuous
    /// fire/smoke/spark emission in the app FX pass.
    pub fn burning_explosive_positions(&self) -> Vec<Vec3> {
        self.interact
            .as_ref()
            .map(|runtime| runtime.world().burning_explosive_positions())
            .unwrap_or_default()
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

    /// Whether a map intro sequence (d1_trainstation_01 train arrival) is
    /// active for this gameplay session.
    pub fn intro_active(&self) -> bool {
        self.intro.is_some()
    }

    pub fn intro_phase(&self) -> IntroPhase {
        self.intro
            .as_ref()
            .map_or(IntroPhase::Inactive, |intro| intro.phase)
    }

    /// Controls are locked during the G-Man cinematic, train ride and door
    /// opening; they unlock when the train has stopped and its doors open.
    pub fn intro_locks_controls(&self) -> bool {
        self.intro
            .as_ref()
            .is_some_and(|intro| intro.phase != IntroPhase::Done)
    }

    /// True while the opening G-Man viewcontrol cinematic owns the camera
    /// (opening fade-in through the black cut transition). The audio watcher
    /// must not queue a duplicate G-Man sighting line while this is active.
    pub fn intro_gman_cinematic_active(&self) -> bool {
        self.intro
            .as_ref()
            .is_some_and(|intro| matches!(intro.phase, IntroPhase::FadeIn | IntroPhase::GMan))
    }

    /// Total shipped G-Man speech duration before the train cut.
    pub fn intro_gman_speech_duration(&self) -> f32 {
        self.intro
            .as_ref()
            .map_or(0.0, |intro| intro.speech_end_time)
    }

    /// Current fade overlay alpha (1 = black, 0 = clear).
    pub fn intro_fade(&self) -> f32 {
        let Some(intro) = &self.intro else {
            return 0.0;
        };
        let time = intro.time;
        match intro.phase {
            IntroPhase::FadeIn => {
                if intro.opening_fade_duration > 0.0 {
                    (1.0 - time / intro.opening_fade_duration).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            IntroPhase::GMan => {
                let start = (intro.speech_end_time - GMAN_FADE_OUT_LEAD).max(0.0);
                if time > start {
                    let span = (intro.speech_end_time - start).max(1e-4);
                    ((time - start) / span).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            IntroPhase::Riding => {
                let start = intro.ride_start_time.unwrap_or(time);
                if INTRO_TRAIN_FADE_IN_DURATION > 0.0 {
                    (1.0 - (time - start) / INTRO_TRAIN_FADE_IN_DURATION).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            IntroPhase::DoorsOpening | IntroPhase::Done | IntroPhase::Inactive => 0.0,
        }
    }

    pub fn intro_time(&self) -> f32 {
        self.intro.as_ref().map_or(0.0, |intro| intro.time)
    }

    /// Valve's exact spawn pose (feet origin + Source yaw/pitch) inside the
    /// train (`point_teleport_destination`), available while the intro is
    /// active.
    pub fn intro_spawn_pose(&self) -> Option<IntroPose> {
        self.intro.as_ref().map(|intro| intro.spawn_pose)
    }

    /// Live intro player pose: the Valve spawn point attached to
    /// `intro_train_2`'s current transform (rotates/translates with the car).
    pub fn intro_player_pose(&self) -> Option<IntroPose> {
        let intro = self.intro.as_ref()?;
        if self.entities.time() <= 0.0 {
            return Some(intro.spawn_pose);
        }
        let Some(train) = self.entities.entity(intro.train_id) else {
            return Some(intro.spawn_pose);
        };
        let feet = train.transform.transform_point3(intro.local_offset);
        let current_yaw = self
            .entities
            .track_train_snapshot(intro.train_id)
            .map(|snap| snap.current_yaw)
            .unwrap_or(intro.initial_train_yaw);
        let yaw = normalize_yaw(intro.spawn_pose.yaw + (current_yaw - intro.initial_train_yaw));
        Some(IntroPose {
            feet,
            yaw,
            pitch: intro.spawn_pose.pitch,
        })
    }

    /// World-space dynamic collision boxes (live doors and func_brush
    /// blockers, plus the stationary train car interior once the intro doors
    /// open).
    pub fn dynamic_colliders(&self) -> &[DynamicBox] {
        &self.dynamic_colliders
    }

    /// True once the intro has completed and the six train-interior slabs are
    /// part of [`Self::dynamic_colliders`].
    pub fn intro_colliders_active(&self) -> bool {
        self.intro
            .as_ref()
            .is_some_and(|intro| intro.phase == IntroPhase::Done)
    }

    /// A pending `point_teleport` request that should move the player
    /// controller (outside the intro sequence).
    pub fn take_pending_player_teleport(&mut self) -> Option<IntroPose> {
        self.pending_player_teleport.take()
    }

    /// Advance the gameplay simulation by one fixed step. Callers should
    /// use a fixed dt (the app uses 1/120s matching the player controller).
    pub fn step(&mut self, dt: f32, player: PlayerView, collision: &CollisionWorld) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        self.advance_visual_bolts(dt);
        // Apply collision removal for any brush broken since the last step
        // before movement/physics/collision queries run this tick.
        self.sync_breakable_brush_collision(collision);
        // Player pushing through a hinged prop (the turnstile) applies an
        // angular impulse before movers integrate this step.
        self.apply_turnstile_forces(&player, dt);
        let player_actor = PlayerActor {
            position: player.position,
            hull: player.hull,
        };
        let mut npc_actors = std::mem::take(&mut self.npc_actors_scratch);
        npc_actors.clear();
        for npc in self.npc_world.npcs() {
            if npc.alive {
                npc_actors.push(NpcActor {
                    id: npc.id,
                    position: npc.position,
                    hull: npc.hull(),
                    alive: npc.alive,
                });
            }
        }
        let ctx = TickContext {
            player: Some(player_actor),
            npcs: &npc_actors,
        };
        self.last_player_feet = player.position;
        self.last_player_eye = player.eye;
        self.ensure_physics(collision);
        // Advance the intro timeline before the entity/story tick so camera
        // cues and the delayed train trigger are delivered in the same fixed
        // step (the shipped speech/ride timing matches across headless and
        // windowed hosts).
        self.advance_intro(dt);
        self.entities.tick(dt, &ctx);
        self.pump_events(collision);
        self.rebuild_dynamic_colliders();

        // Story runtime tick: scripted sequences/scenes, dialogue queue,
        // env fades/shakes/flashes, story triggers and logic extras.
        let story_player = ctx.player.map(|actor| StoryPlayer {
            position: actor.position,
            eye: player.eye,
            forward: self.story_player_forward,
            hull: actor.hull,
        });
        let mut story_npcs = std::mem::take(&mut self.story_npcs_scratch);
        story_npcs.clear();
        for npc in &npc_actors {
            story_npcs.push(StoryNpc {
                id: npc.id,
                position: npc.position,
                hull: npc.hull,
                alive: npc.alive,
            });
        }
        let story_ctx = StoryTickContext {
            player: story_player,
            npcs: &story_npcs,
        };
        self.story.tick(dt, &self.entities, &story_ctx);
        self.flush_story();
        self.pump_events(collision);
        self.npc_actors_scratch = npc_actors;
        self.story_npcs_scratch = story_npcs;

        // NPC movement is blocked by tall dynamic props via the prop-aware
        // collision query layered over the static world. Rebuild the prop
        // AABB slice from the interact props (no Rapier queries/allocations
        // beyond the reused scratch Vec).
        self.npc_prop_boxes.clear();
        let has_alive_npcs = self.npc_world.npcs().iter().any(|npc| npc.alive);
        if has_alive_npcs && let Some(runtime) = &self.interact {
            for prop in &runtime.world().props {
                if prop.alive {
                    let (mins, maxs) = prop.world_aabb();
                    self.npc_prop_boxes.push((mins, maxs));
                }
            }
        }
        {
            let Gameplay {
                npc_world,
                npc_prop_boxes,
                player_health,
                ..
            } = self;
            let npc_collision = PropAwareCollision {
                world: collision,
                boxes: npc_prop_boxes,
            };
            let input = AiTickInput {
                player: Some(PlayerTarget {
                    position: player.position,
                    eye: player.eye,
                    velocity: player.velocity,
                    alive: *player_health > 0.0,
                }),
                collision: &npc_collision,
            };
            npc_world.tick(dt, &input);
        }
        // Advance skinned NPC animations deterministically in the fixed step;
        // the procedural NpcAnimator bridge is only used for fallback NPCs
        // without a cached skinned model.
        {
            let Gameplay {
                npc_world,
                animators,
                npc_skinned,
                npc_skins,
                npc_bodygroups,
                npc_scales,
                npc_equipment,
                ..
            } = self;
            npc_skinned.sync_npcs(
                npc_world.npcs(),
                npc_skins,
                npc_bodygroups,
                npc_scales,
                npc_equipment,
            );
            for (npc, animator) in npc_world.npcs().iter().zip(animators.iter_mut()) {
                if npc.alive && !npc_skinned.has_skinned_state(npc.id) {
                    animator.update(npc.activity, npc.activity_time, dt);
                }
            }
            npc_skinned.step(dt, npc_world.npcs());
            npc_skinned.step_cycler_actors(dt);
        }
        self.pump_events(collision);
        // Story brush events (Enable/Disable/Toggle/Solidity) may have changed
        // blockers after the first rebuild; sync before physics/movement.
        self.rebuild_dynamic_colliders();
        self.sync_physics_dynamic_colliders();
        self.step_interact(dt, player, collision);
        self.step_physics(dt, player);
        self.cleanup_despawned_ragdolls();
        self.push_physics_notices();
        // Physics impacts may have damaged NPCs / props: fan those events out.
        self.pump_events(collision);
        self.pump_interact_events(player);
        self.pump_events(collision);
        self.sync_breakable_brush_collision(collision);
    }

    /// Step the full rigid-body physics world, sync props/NPC proxies, and
    /// collect player support/push-out from the result.
    fn step_physics(&mut self, dt: f32, player: PlayerView) {
        let pp = physics::PhysicsPlayer {
            feet: player.position,
            velocity: player.velocity,
            eye: player.eye,
            forward: self.view_forward,
            hull: player.hull,
        };
        let response = {
            let Gameplay {
                physics,
                npc_world,
                interact,
                ..
            } = self;
            let (Some(physics), Some(interact_rt)) = (physics.as_mut(), interact.as_mut()) else {
                return;
            };
            physics.step(dt, pp, npc_world, interact_rt.world_mut())
        };
        if response.push.is_finite() {
            self.pending_player_push += response.push;
        }
        self.pending_player_support = response.support;
    }

    /// Drop skinned state / rendering for NPCs whose ragdoll physics bodies
    /// were despawned (lifetime or look-away cleanup).
    fn cleanup_despawned_ragdolls(&mut self) {
        let ids = self
            .physics
            .as_mut()
            .map(|physics| physics.take_despawned_ragdolls())
            .unwrap_or_default();
        for id in ids {
            self.ragdolled.remove(&id);
            self.despawned_npcs.insert(id);
            self.npc_skinned.despawn_npc(id);
        }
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
        let view = engine_interact::despawn::ViewCull::from_eye_forward(
            player.eye,
            self.view_forward,
            90.0,
            16.0 / 9.0,
        );
        if let Some(runtime) = self.interact.as_mut() {
            push = runtime.world_mut().step_with_view(
                dt,
                Some(contact),
                collision,
                self.use_held,
                &mut vitals,
                Some(&view),
            );
        }
        if push.is_finite() {
            self.pending_player_push += push;
        }
        self.combat_health = vitals.health;
        self.combat_armor = vitals.armor;
        self.pump_interact_events(player);
        self.sync_breakable_brush_collision(collision);
        // Deliver outputs queued by breakable/interact events on the same tick
        // (e.g. func_breakable OnBreak -> window bars SetBodyGroup).
        self.pump_events(collision);
    }

    /// Route interact events: breakable outputs into the entity system,
    /// explosions into player damage, pickups/stations/notices to the app.
    fn pump_interact_events(&mut self, player: PlayerView) {
        // Explosions can chain-detonate nearby barrels or break breakables,
        // which enqueues more interact events; drain in bounded passes so the
        // whole chain resolves deterministically without unbounded recursion.
        let mut processed = 0usize;
        loop {
            let events = match self.interact.as_mut() {
                Some(runtime) => runtime.world_mut().drain_events(),
                None => return,
            };
            if events.is_empty() {
                break;
            }
            for event in events {
                processed += 1;
                if processed > 2048 {
                    break;
                }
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
                    InteractEvent::ExplosiveIgnited {
                        entity,
                        position,
                        burn_time,
                    } => {
                        eprintln!(
                            "[gameplay] explosive {} ignited at ({:.1},{:.1},{:.1}) burning for {:.1}s",
                            self.entity_display_name(entity),
                            position.x,
                            position.y,
                            position.z,
                            burn_time
                        );
                        self.pending_fx_ignitions.push(position);
                        self.push_event(GameplayEvent::ExplosiveIgnited {
                            entity,
                            position: position.to_array(),
                            burn_time,
                        });
                    }
                    InteractEvent::ExplosiveBurning { position } => {
                        self.push_event(GameplayEvent::ExplosiveBurning {
                            position: position.to_array(),
                        });
                    }
                    InteractEvent::Explosion {
                        position,
                        radius,
                        damage,
                        source,
                    } => {
                        self.pending_fx_explosions.push((position, radius));
                        self.push_event(GameplayEvent::Explosion {
                            position: position.to_array(),
                            radius,
                            source,
                        });
                        self.apply_radial_explosion(
                            position,
                            radius,
                            damage,
                            player.position,
                            source.0,
                        );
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
            if processed > 2048 {
                break;
            }
        }
    }

    /// Apply a vehicle destruction blast through the same radial physics /
    /// NPC / player damage path as interactable explosions.
    pub fn apply_vehicle_explosion(
        &mut self,
        position: Vec3,
        radius: f32,
        damage: f32,
        player_position: Vec3,
    ) {
        self.apply_radial_explosion(position, radius, damage, player_position, 0);
        self.push_event(GameplayEvent::Interact {
            text: "vehicle exploded".to_string(),
        });
    }

    fn apply_radial_explosion(
        &mut self,
        position: Vec3,
        radius: f32,
        damage: f32,
        player_position: Vec3,
        source: u32,
    ) {
        if !position.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !damage.is_finite()
            || damage <= 0.0
        {
            return;
        }
        // Ragdolls + props get radial physics impulses from the full physics
        // world.
        if let Some(physics) = self.physics.as_mut() {
            physics.apply_explosion(position, radius, physics::EXPLOSION_STRENGTH);
        }
        // Breakable props/brushes in the blast take falloff explosive damage;
        // nearby explosive barrels chain-detonate immediately (queues their
        // Explosion events for the interact-event pump).
        let source_entity = if source == 0 {
            EntityId(u32::MAX)
        } else {
            EntityId(source)
        };
        if let Some(runtime) = self.interact.as_mut() {
            runtime
                .world_mut()
                .apply_explosion_damage(position, radius, damage, source_entity);
        }
        // NPCs in the blast radius take radial damage too.
        let victims: Vec<(EntityId, Vec3)> = self
            .npc_world
            .npcs()
            .iter()
            .filter(|npc| npc.alive)
            .filter_map(|npc| {
                let center = npc.position + Vec3::Z * 36.0;
                let dist = (center - position).length();
                (dist < radius).then_some((npc.id, center - position))
            })
            .collect();
        for (victim, delta) in victims {
            let dist = delta.length();
            let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
            let amount = damage * falloff.max(0.25);
            let dir = delta.normalize_or_zero();
            let info = DamageInfo {
                amount,
                attacker: Some(engine_ai::PLAYER_ID),
                attacker_position: Some(position),
                damage_type: 0,
                direction: dir,
            };
            let _ = self.npc_world.damage_npc(victim, &info);
        }
        let center = player_position + Vec3::Z * 36.0;
        let distance = (center - position).length();
        if distance < radius {
            let falloff = (1.0 - distance / radius).clamp(0.0, 1.0);
            let amount = damage * falloff.max(0.25);
            self.apply_player_damage(amount);
            eprintln!(
                "[gameplay] explosion at ({:.1},{:.1},{:.1}) hits player for {:.1} (source #{}) -> health {:.1}",
                position.x, position.y, position.z, amount, source, self.player_health
            );
            self.push_event(GameplayEvent::Interact {
                text: format!("explosion hit for {amount:.0}"),
            });
        }
    }

    fn apply_turnstile_forces(&mut self, player: &PlayerView, dt: f32) {
        let ids = self.entities.hinged_box_entities();
        for id in ids {
            let Some(snapshot) = self.entities.hinged_box_snapshot(id) else {
                continue;
            };
            // Horizontal radius = bar sweep (~57 for model *61) + player half
            // width + a small approach margin.
            let pivot = snapshot.pivot;
            let dx = player.position.x - pivot.x;
            let dy = player.position.y - pivot.y;
            let r2 = dx * dx + dy * dy;
            if r2 > 85.0 * 85.0 {
                continue;
            }
            let (box_mins, box_maxs) =
                transform_aabb(snapshot.transform, snapshot.local_mins, snapshot.local_maxs);
            let player_top = player.position.z + player.hull.maxs.max(player.hull.mins).z;
            if player_top < box_mins.z || player.position.z > box_maxs.z {
                continue;
            }
            let vx = player.velocity.x;
            let vy = player.velocity.y;
            let speed = (vx * vx + vy * vy).sqrt();
            if speed < 4.0 {
                continue;
            }
            // Player angular velocity around the vertical axle (CCW +Z).
            let cross = dx * vy - dy * vx;
            let player_omega = cross / r2.max(625.0);
            let target = (player_omega * 2.2).clamp(-10.0, 10.0);
            let gain = (dt * 16.0).clamp(0.0, 1.0);
            let impulse = (target - snapshot.angular_velocity) * gain;
            self.entities.apply_hinge_angular_impulse(id, impulse);
        }
    }

    fn advance_intro(&mut self, dt: f32) {
        let mut logs: Vec<String> = Vec::new();
        let mut actions: Vec<IntroAction> = Vec::new();
        {
            let Some(intro) = self.intro.as_mut() else {
                return;
            };
            intro.time += dt;
            let time = intro.time;
            if intro.phase == IntroPhase::FadeIn && time + 1e-6 >= intro.opening_fade_duration {
                intro.phase = IntroPhase::GMan;
                logs.push(format!(
                    "opening fade complete: G-Man viewcontrol cinematic at t={time:.2}"
                ));
            }
            if matches!(intro.phase, IntroPhase::FadeIn | IntroPhase::GMan) {
                while intro.next_cue < intro.cues.len()
                    && time + 1e-6 >= intro.cues[intro.next_cue].at
                {
                    let cue = intro.cues[intro.next_cue];
                    intro.next_cue += 1;
                    match cue.kind {
                        IntroCueKind::Camera(camera) => {
                            if intro.active_camera != Some(camera) {
                                intro.active_camera = Some(camera);
                                actions.push(IntroAction::EnableCamera(camera));
                                logs.push(format!("camera -> entity#{} at t={time:.2}", camera.0));
                            }
                        }
                        IntroCueKind::CutToTrain => {
                            if let Some(previous) = intro.active_camera.take() {
                                actions.push(IntroAction::DisableCamera(previous));
                            }
                            actions.push(IntroAction::TriggerStartTrain(intro.start_train_id));
                            intro.phase = IntroPhase::Riding;
                            intro.ride_start_time = Some(time);
                            logs.push(format!(
                                "phase riding: cut to train/player at t={time:.2} (G-Man speech {:.2}s complete); starting train ride",
                                intro.speech_end_time
                            ));
                        }
                    }
                }
            }
            if intro.phase == IntroPhase::Riding && intro.station_reached {
                intro.phase = IntroPhase::DoorsOpening;
                intro.station_reached_time = Some(time);
                logs.push(format!(
                    "phase doors_opening: station reached at t={time:.2}, doors opening (controls locked)"
                ));
            }
            if intro.phase == IntroPhase::DoorsOpening {
                let doors_open = intro.door_ids.iter().all(|id| {
                    matches!(
                        self.entities.entity(*id).map(|e| &e.state),
                        Some(EntityState::Door(door))
                            if door.state == DoorState::Open && door.open_amount >= 0.99
                    )
                });
                let trains_stopped = ["intro_train_1", "intro_train_2", "intro_train_3"]
                    .iter()
                    .all(|name| self.entities.all_named_trains_stopped(name));
                if doors_open && trains_stopped {
                    intro.phase = IntroPhase::Done;
                    intro.unlocked_time = Some(time);
                    logs.push(format!(
                        "phase done: train doors open, control unlocked at t={time:.2}"
                    ));
                }
            }
        }
        for action in actions {
            match action {
                IntroAction::DisableCamera(camera) => {
                    self.entities
                        .accept_input(camera, "Disable", "", PLAYER_ENTITY, PLAYER_ENTITY);
                }
                IntroAction::EnableCamera(camera) => {
                    self.entities
                        .accept_input(camera, "Enable", "", PLAYER_ENTITY, PLAYER_ENTITY);
                }
                IntroAction::TriggerStartTrain(relay) => {
                    self.entities
                        .accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
                }
            }
        }
        for line in logs {
            eprintln!("[gameplay] intro: {line}");
        }
    }

    fn rebuild_dynamic_colliders(&mut self) {
        let mut boxes: Vec<DynamicBox> = Vec::new();
        // Live doors (brush doors use model_bounds; prop_door_rotating uses
        // the `.mdl` bounds resolved at map load). Passable / non-solid
        // func_door brushes are skipped via `player_solid`.
        for entity in self.entities.entities() {
            if let EntityState::Door(door) = &entity.state {
                if !door.player_solid {
                    continue;
                }
                let is_brush = entity
                    .model
                    .as_deref()
                    .is_some_and(|m| m.trim().starts_with('*'));
                if is_brush
                    && !self
                        .brush_model_player_solid
                        .get(&entity.id)
                        .copied()
                        .unwrap_or(true)
                {
                    continue;
                }
                let bounds = if is_brush {
                    entity.model_bounds
                } else {
                    self.dynamic_model_bounds.get(&entity.id).copied()
                };
                if let Some((local_mins, local_maxs)) = bounds {
                    let boxed =
                        DynamicBox::from_local_aabb(local_mins, local_maxs, entity.transform)
                            .with_owner(entity.id);
                    if boxed.is_valid() {
                        boxes.push(boxed);
                    }
                }
            }
            if entity.classname == "func_brush" {
                let solidity = entity.key_i64("Solidity").unwrap_or(0);
                let enabled = self
                    .func_brush_enabled
                    .get(&entity.id)
                    .copied()
                    .unwrap_or(true);
                // Solidity 0 = Toggle (solid while enabled), 1 = Never,
                // 2 = Always (solid even while hidden/disabled). Brush
                // contents must also intersect the player-solid mask.
                let player_solid_contents = self
                    .brush_model_player_solid
                    .get(&entity.id)
                    .copied()
                    .unwrap_or(true);
                let solid = player_solid_contents && solidity != 1 && (enabled || solidity == 2);
                if solid && let Some((local_mins, local_maxs)) = entity.model_bounds {
                    let boxed =
                        DynamicBox::from_local_aabb(local_mins, local_maxs, entity.transform)
                            .with_owner(entity.id);
                    if boxed.is_valid() {
                        boxes.push(boxed);
                    }
                }
            }
        }
        // Stationary train-car interior slabs after the intro unlocks player
        // control (floor + walls with the south doorway opening).
        if let Some(intro) = self.intro.as_ref()
            && intro.phase == IntroPhase::Done
            && let Some(train) = self.entities.entity(intro.train_id)
            && let Some((local_mins, local_maxs)) = train.model_bounds
        {
            let transform = train.transform;
            let floor_top = intro.local_offset.z;
            let wall_top = floor_top + 100.0;
            let door_half = 56.0f32;
            let wall = 4.0f32;
            let slabs: [(Vec3, Vec3); 6] = [
                // Floor slab (top at the Valve spawn feet height).
                (
                    Vec3::new(local_mins.x, local_mins.y, floor_top - 8.0),
                    Vec3::new(local_maxs.x, local_maxs.y, floor_top),
                ),
                // North wall (solid side).
                (
                    Vec3::new(local_mins.x, local_maxs.y - wall, floor_top),
                    Vec3::new(local_maxs.x, local_maxs.y, wall_top),
                ),
                // South wall left/right of the door opening.
                (
                    Vec3::new(local_mins.x, local_mins.y, floor_top),
                    Vec3::new(-door_half, local_mins.y + wall, wall_top),
                ),
                (
                    Vec3::new(door_half, local_mins.y, floor_top),
                    Vec3::new(local_maxs.x, local_mins.y + wall, wall_top),
                ),
                // End walls.
                (
                    Vec3::new(local_mins.x, local_mins.y, floor_top),
                    Vec3::new(local_mins.x + wall, local_maxs.y, wall_top),
                ),
                (
                    Vec3::new(local_maxs.x - wall, local_mins.y, floor_top),
                    Vec3::new(local_maxs.x, local_maxs.y, wall_top),
                ),
            ];
            for (mins, maxs) in slabs {
                let boxed = DynamicBox::from_local_aabb(mins, maxs, transform).with_owner(train.id);
                if boxed.is_valid() {
                    boxes.push(boxed);
                }
            }
        }
        self.dynamic_colliders = boxes;
    }

    fn sync_physics_dynamic_colliders(&mut self) {
        let Self {
            physics,
            dynamic_colliders,
            ..
        } = self;
        if let Some(physics) = physics.as_mut() {
            physics.sync_dynamic_colliders(dynamic_colliders);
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
            let has_story_outputs = self.story.has_pending_outputs();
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
        // Spawn template clones before forwarding OnEntitySpawned outputs so
        // outputs targeting spawned entities resolve to the new live clones.
        self.apply_template_spawn_requests();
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
            self.apply_scripted_story_event(&event);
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

    fn wildcard_name_match(pattern: &str, name: &str) -> bool {
        let pattern = pattern.to_ascii_lowercase();
        let name = name.to_ascii_lowercase();
        if let Some(prefix) = pattern.strip_suffix('*') {
            name.starts_with(prefix)
        } else if let Some(suffix) = pattern.strip_prefix('*') {
            name.ends_with(suffix)
        } else {
            pattern == name
        }
    }

    /// Deterministic list of live/dead NPC ids matching a story actor name:
    /// exact targetname, `prefix*` wildcard, or NPC classname.
    fn resolve_npc_actors(&self, name: &str) -> Vec<EntityId> {
        let name = name.trim();
        if name.is_empty() {
            return Vec::new();
        }
        self.npc_world
            .npcs()
            .iter()
            .filter(|npc| {
                (!npc.targetname.is_empty() && Self::wildcard_name_match(name, &npc.targetname))
                    || npc.class.classname().eq_ignore_ascii_case(name)
            })
            .map(|npc| npc.id)
            .collect()
    }

    fn resolve_scripted_actor(&self, entity: EntityId, actor_name: &str) -> Option<EntityId> {
        if self.npc_world.npc(entity).is_some() {
            return Some(entity);
        }
        let mut matches = self.resolve_npc_actors(actor_name);
        if matches.is_empty() {
            return None;
        }
        // Prefer the NPC nearest the story actor entity when available.
        if let Some(origin) = self
            .entities
            .entity(entity)
            .map(|ent| ent.world_origin)
            .filter(|p| p.is_finite())
        {
            matches.sort_by(|a, b| {
                let da = self
                    .npc_world
                    .npc(*a)
                    .map(|n| (n.position - origin).length_squared())
                    .unwrap_or(f32::INFINITY);
                let db = self
                    .npc_world
                    .npc(*b)
                    .map(|n| (n.position - origin).length_squared())
                    .unwrap_or(f32::INFINITY);
                da.total_cmp(&db).then_with(|| a.0.cmp(&b.0))
            });
        }
        matches.first().copied()
    }

    /// Apply a story `NpcSequence` / `Scene` event to the NPC world: lock
    /// actors, place them at `MoveToPosition` targets/angles, play the
    /// requested scripted pose, hold looping post-idle poses and release the
    /// saved AI state on completion/cancel.
    fn apply_scripted_story_event(&mut self, event: &StoryEvent) {
        match event {
            StoryEvent::NpcSequence {
                entity,
                sequence_entity,
                actor_name,
                action,
                idle,
                post_idle,
                waiting,
                loop_action,
                loop_post_idle,
                move_to,
                phase,
                origin,
                angles,
                ..
            } => {
                let Some(actor_id) = self.resolve_scripted_actor(*entity, actor_name) else {
                    return;
                };
                match phase {
                    SequencePhase::Start | SequencePhase::Move => {
                        let mut spec = NpcScriptSpec::new(*sequence_entity);
                        spec.action = action.clone();
                        spec.idle = idle.clone();
                        spec.post_idle = post_idle.clone();
                        spec.waiting = *waiting || matches!(phase, SequencePhase::Move);
                        spec.loop_action = *loop_action;
                        spec.loop_post_idle = *loop_post_idle;
                        spec.move_to = *move_to;
                        spec.origin = *origin;
                        spec.angles = *angles;
                        self.npc_world.begin_scripted_sequence(actor_id, &spec);
                    }
                    SequencePhase::End => {
                        if *loop_post_idle {
                            let mut spec = NpcScriptSpec::new(*sequence_entity);
                            spec.action = action.clone();
                            spec.idle = idle.clone();
                            spec.post_idle = post_idle.clone();
                            spec.waiting = false;
                            spec.post_idle_active = true;
                            spec.loop_action = *loop_action;
                            spec.loop_post_idle = true;
                            spec.move_to = *move_to;
                            self.npc_world.begin_scripted_sequence(actor_id, &spec);
                        } else {
                            self.npc_world
                                .end_scripted_sequence(actor_id, *sequence_entity);
                        }
                    }
                    SequencePhase::Cancelled => {
                        self.npc_world
                            .end_scripted_sequence(actor_id, *sequence_entity);
                    }
                }
            }
            StoryEvent::Scene {
                entity,
                phase,
                actors,
                ..
            } => match phase {
                ScenePhase::Start | ScenePhase::Resumed => {
                    for name in actors {
                        for id in self.resolve_npc_actors(name) {
                            self.npc_world.begin_scene_script(id, *entity);
                        }
                    }
                }
                ScenePhase::Completed | ScenePhase::Cancelled => {
                    let locked: Vec<EntityId> = self
                        .npc_world
                        .npcs()
                        .iter()
                        .filter(|npc| npc.scripted_sequence_id() == Some(*entity))
                        .map(|npc| npc.id)
                        .collect();
                    for id in locked {
                        self.npc_world.end_scene_script(id, *entity);
                    }
                }
                ScenePhase::Paused => {}
            },
            StoryEvent::BrushState {
                entity, enabled, ..
            } => {
                self.func_brush_enabled.insert(*entity, *enabled);
            }
            _ => {}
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
                if let Some(intro) = self.intro.as_mut() {
                    if caller == intro.station_relay
                        && output == "OnTrigger"
                        && !intro.station_reached
                    {
                        intro.station_reached = true;
                        eprintln!(
                            "[gameplay] intro: station relay fired at t={:.2} (train arrived)",
                            intro.time
                        );
                    }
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
            EntityEvent::TeleportPlayer {
                position,
                yaw_deg,
                pitch_deg,
                source,
            } => {
                let pose = IntroPose {
                    feet: position,
                    yaw: yaw_deg,
                    pitch: pitch_deg,
                };
                if self.intro.is_some() {
                    // logic_start_train teleports the player to the same
                    // Valve spawn point we attached to the train at t=0.
                    eprintln!(
                        "[gameplay] intro: map teleport -> ({:.1}, {:.1}, {:.1}) yaw {:.1} (already attached to train)",
                        position.x, position.y, position.z, yaw_deg
                    );
                } else {
                    let _ = source;
                    self.pending_player_teleport = Some(pose);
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
        if let NpcEvent::Damaged { id, .. } = &event {
            self.npc_skinned.notify_damaged(*id);
        }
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
                origin,
                target_pos,
                hit,
            } => {
                if !hit {
                    return;
                }
                let kind_label = match kind {
                    AttackKind::Melee => "melee",
                    AttackKind::Hitscan => "hitscan",
                    AttackKind::Energy => "energy",
                };
                if target == engine_ai::PLAYER_ID {
                    if self.player_health > 0.0 {
                        self.apply_player_damage(damage);
                    }
                    let name = self.npc_display_name(id);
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
                } else {
                    // NPC-vs-NPC attack: route through the normal damage API
                    // so Damaged/Died/OnDeath/Explosion events drive the
                    // existing app drops, ragdolls and explosion handling.
                    let direction = (target_pos - origin).normalize_or_zero();
                    let info = DamageInfo {
                        amount: damage,
                        attacker: Some(id),
                        attacker_position: Some(origin),
                        damage_type: 0,
                        direction,
                    };
                    let Some(result) = self.npc_world.damage_npc(target, &info) else {
                        return;
                    };
                    if result.applied <= 0.0 {
                        return;
                    }
                    let name = self.npc_display_name(id);
                    let target_name = self.npc_display_name(target);
                    eprintln!(
                        "[gameplay] npc {} {} hits npc {} for {:.1} -> health {:.1}",
                        name, kind_label, target_name, result.applied, result.remaining
                    );
                    self.push_event(GameplayEvent::NpcAttack {
                        npc: id,
                        name,
                        kind,
                        damage: result.applied,
                        health_after: result.remaining,
                    });
                }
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
                    name: name.clone(),
                    position: origin.to_array(),
                    killer,
                });
                // Jointed ragdoll for organic/humanoid classes when the
                // physics world is active.
                let ragdoll_spawned = match (self.physics.as_mut(), self.npc_world.npc(id).cloned())
                {
                    (Some(physics), Some(npc)) => physics.spawn_ragdoll(&npc),
                    _ => false,
                };
                if ragdoll_spawned {
                    self.ragdolled.insert(id);
                }
                // Drop a weapon pickup for armed classes / map equipment.
                if let Some(kind) = self.weapon_drop_for(id, class)
                    && let Some(runtime) = self.interact.as_mut()
                {
                    let yaw = ((id.0.wrapping_mul(37)) % 360) as f32;
                    runtime
                        .world_mut()
                        .spawn_pickup(kind, origin + Vec3::Z * 8.0, [0.0, yaw, 0.0]);
                    eprintln!("[gameplay] npc {} dropped {}", name, kind.label());
                }
            }
            NpcEvent::Explosion {
                id,
                position,
                radius,
                damage,
            } => {
                if let Some(physics) = self.physics.as_mut() {
                    physics.apply_explosion(position, radius, physics::EXPLOSION_STRENGTH);
                }
                let center = self.last_player_feet + Vec3::Z * 36.0;
                let dist = (center - position).length();
                if dist < radius {
                    let falloff = (1.0 - dist / radius).clamp(0.0, 1.0);
                    self.apply_player_damage(damage * falloff.max(0.25));
                }
                let name = self.npc_display_name(id);
                eprintln!(
                    "[gameplay] npc {} exploded at ({:.1},{:.1},{:.1}) radius={:.0} damage={:.0}",
                    name, position.x, position.y, position.z, radius, damage
                );
                self.push_event(GameplayEvent::Interact {
                    text: format!("{name} exploded"),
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

    /// Weapon pickup dropped by a dying NPC based on its map
    /// `additionalequipment` key or class default. Uses the same held-weapon
    /// resolution as the rendered hand attachment so drops stay consistent
    /// (an explicit `"0"` drops nothing; stunstick carriers do not drop a
    /// phantom pistol).
    fn weapon_drop_for(
        &self,
        id: EntityId,
        class: NpcClass,
    ) -> Option<engine_interact::PickupKind> {
        use engine_interact::PickupKind;
        let equipment = self.npc_equipment.get(&id).map(String::as_str);
        let kind = npc_held_weapon(class, equipment)?;
        kind.pickup_weapon().map(PickupKind::Weapon)
    }

    /// Build the dynamic model frame for the current NPCs (real MDL meshes
    /// when loaded, placeholder hull boxes otherwise). NPCs get a procedural
    /// activity pose from [`NpcAnimator`] (bob/lean/lunge/turret squash) as a
    /// fallback when no skinned model is available; dead NPCs with a physics
    /// ragdoll are rendered as posed proxy boxes (plus the gravity-gun hold
    /// beam when holding a prop). This legacy frame keeps every static NPC
    /// instance; [`Self::with_render_frames`] skips static NPCs whose skinned
    /// draw is actually supplied.
    pub fn dynamic_frame(&mut self) -> DynamicModelFrame<'_> {
        let no_skinned_ragdolls = HashSet::new();
        self.build_dynamic_instances(false, false, &no_skinned_ragdolls);
        DynamicModelFrame {
            models: &self.model_assets,
            instances: &self.model_instances,
            lighting: &self.model_lightings,
            fade: self.intro_fade(),
        }
    }

    /// Like [`Self::dynamic_frame`] but also includes live interactable
    /// instances (physics props, pickups, stations, break debris) from the
    /// shared dynamic-model palette. Used by the viewer and screenshots.
    pub fn dynamic_frame_with_interact(&mut self) -> DynamicModelFrame<'_> {
        let no_skinned_ragdolls = HashSet::new();
        self.build_dynamic_instances(true, false, &no_skinned_ragdolls);
        DynamicModelFrame {
            models: &self.model_assets,
            instances: &self.model_instances,
            lighting: &self.model_lightings,
            fade: self.intro_fade(),
        }
    }

    /// Build both render frames for the live map: the dynamic-model frame
    /// (skipping static NPC instances whose skinned equivalent is present in
    /// the skinned frame) and the world NPC skinned frame (live animated NPCs
    /// plus dead ragdolled NPCs whose model maps onto the physics ragdoll;
    /// proxy boxes remain for unmapped/no-content ragdolls). The callback runs
    /// while both borrows are live so hosts can combine the skinned world
    /// draws with the viewmodel pass and render a single frame.
    pub fn with_render_frames<R>(
        &mut self,
        include_interact: bool,
        f: impl FnOnce(&DynamicModelFrame<'_>, &SkinnedFrame<'_>) -> R,
    ) -> R {
        self.sync_npc_skinned();
        let ragdoll_poses = self
            .physics
            .as_ref()
            .map(|physics| physics.ragdoll_poses())
            .unwrap_or_default();
        let skinned_ragdolls = {
            let Gameplay {
                npc_skinned,
                npc_world,
                ..
            } = self;
            npc_skinned.prepare_ragdoll_draws(npc_world.npcs(), &ragdoll_poses)
        };
        self.build_dynamic_instances(include_interact, true, &skinned_ragdolls);
        let fade = self.intro_fade();
        let actor_poses: Vec<MapActorPose> = self
            .map_actors
            .iter()
            .filter(|actor| actor.skinned)
            .filter_map(|actor| {
                let entity = self.entities.entity(actor.id)?;
                Some(MapActorPose {
                    id: actor.id,
                    position: entity.world_origin,
                    yaw: entity.angles[1],
                })
            })
            .collect();
        let mut draws = self.npc_skinned.build_draws_with_actors(
            self.npc_world.npcs(),
            &self.ragdolled,
            &actor_poses,
        );
        draws.extend(self.npc_skinned.build_ragdoll_draws());
        let model_frame = DynamicModelFrame {
            models: &self.model_assets,
            instances: &self.model_instances,
            lighting: &self.model_lightings,
            fade,
        };
        let skinned_frame = SkinnedFrame {
            models: self.npc_skinned.models(),
            draws: &draws,
        };
        f(&model_frame, &skinned_frame)
    }

    fn sync_npc_skinned(&mut self) {
        let Gameplay {
            npc_skinned,
            npc_world,
            npc_skins,
            npc_bodygroups,
            npc_scales,
            npc_equipment,
            ..
        } = self;
        npc_skinned.sync_npcs(
            npc_world.npcs(),
            npc_skins,
            npc_bodygroups,
            npc_scales,
            npc_equipment,
        );
        npc_skinned.refresh_scripted_poses(npc_world.npcs());
    }

    fn build_dynamic_instances(
        &mut self,
        include_interact: bool,
        skip_skinned_npcs: bool,
        skinned_ragdolls: &HashSet<EntityId>,
    ) {
        self.model_instances.clear();
        for (index, npc) in self.npc_world.npcs().iter().enumerate() {
            if self.despawned_npcs.contains(&npc.id) {
                // Ragdoll/corpse was despawned; no visual instance remains.
                continue;
            }
            if !npc.alive && self.ragdolled.contains(&npc.id) {
                // Rendered as a physics ragdoll below instead.
                continue;
            }
            if skip_skinned_npcs && self.npc_skinned.will_draw(npc, &self.ragdolled) {
                // Drawn through the GPU skinned world pass in this frame.
                continue;
            }
            let model = self
                .npc_model_indices
                .get(index)
                .copied()
                .unwrap_or_else(|| self.placeholder_indices[npc.class.index()]);
            let yaw = npc.yaw.to_radians();
            let animator = self.animators.get(index);
            let (bob, lunge) = animator
                .map(|a| a.procedural_offset())
                .unwrap_or((0.0, 0.0));
            let tilt = animator
                .map(|a| a.procedural_tilt_deg(npc.class))
                .unwrap_or(0.0);
            let scale = animator
                .map(|a| a.procedural_scale(npc.class, npc.deployed))
                .unwrap_or([1.0, 1.0, 1.0]);
            let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
            let transform = if npc.alive {
                let pos = npc.position + forward * lunge + Vec3::Z * bob;
                Mat4::from_translation(pos)
                    * Mat4::from_rotation_z(yaw)
                    * Mat4::from_rotation_y(-tilt.to_radians())
                    * Mat4::from_scale(Vec3::from_array(scale))
            } else {
                Mat4::from_translation(npc.position) * Mat4::from_rotation_z(yaw)
            };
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
        // Dynamic world entities (train cars/doors, interior props, turnstile)
        // rendered from their live entity transforms.
        let dynamic_entities = &self.dynamic_render_entities;
        let entities = &self.entities;
        for dynamic_entity in dynamic_entities {
            if let Some(entity) = entities.entity(dynamic_entity.entity) {
                if entity.classname == "func_brush"
                    && !self
                        .func_brush_enabled
                        .get(&entity.id)
                        .copied()
                        .unwrap_or(true)
                {
                    continue;
                }
                self.model_instances.push(DynamicModelInstance {
                    model: dynamic_entity.model,
                    transform: entity.transform,
                    tint: [1.0, 1.0, 1.0],
                });
            }
        }
        // Gravity-gun viewmodel: place `v_physcannon.mdl` in front of the eye
        // (Source model axes: +X forward, +Y left, +Z up). Hidden when the
        // model is missing or the tool is not selected.
        if let Some(viewmodel) = self.physgun_viewmodel_index
            && self.gravity_gun_active()
        {
            let fwd = self.view_forward.normalize_or_zero();
            let fwd = if fwd.length_squared() > 0.5 {
                fwd
            } else {
                Vec3::X
            };
            let up = Vec3::Z;
            let left = up.cross(fwd).normalize_or_zero();
            let pos = self.last_player_eye + fwd * 15.0 - left * 7.0 - up * 7.0;
            let transform = Mat4::from_cols(
                fwd.extend(0.0),
                left.extend(0.0),
                up.extend(0.0),
                pos.extend(1.0),
            );
            self.model_instances.push(DynamicModelInstance {
                model: viewmodel,
                transform,
                tint: [1.0, 1.0, 1.0],
            });
        }
        if let Some(physics) = &self.physics {
            let cube = self.cube_model_index;
            let proxy_parts = if skinned_ragdolls.is_empty() {
                physics.ragdoll_render_parts()
            } else {
                physics.ragdoll_render_parts_excluding(skinned_ragdolls)
            };
            for part in proxy_parts {
                self.model_instances.push(DynamicModelInstance {
                    model: cube,
                    transform: part.transform,
                    tint: class_color(part.class),
                });
            }
            // Gravity-gun hold beam from the eye to the held prop.
            if let Some(body) = physics.gravity_gun.held_body()
                && let Some(state) = physics.world.body_state(body)
            {
                let eye = self.last_player_eye;
                let delta = state.position - eye;
                let len = delta.length();
                if len > 1.0 {
                    let dir = delta / len;
                    let rot = glam::Quat::from_rotation_arc(Vec3::Z, dir);
                    let transform = Mat4::from_translation(eye + dir * (len * 0.5))
                        * Mat4::from_quat(rot)
                        * Mat4::from_scale(Vec3::new(2.2, 2.2, len));
                    self.model_instances.push(DynamicModelInstance {
                        model: cube,
                        transform,
                        tint: [0.55, 0.8, 1.25],
                    });
                }
            }
        }
        if include_interact {
            self.model_instances
                .extend(self.projectile_instances.iter().copied());
            let bolt_model = self.projectile_model_indices[4];
            for index in 0..self.visual_bolts.len() {
                let bolt = self.visual_bolts[index];
                let travelled = (bolt.age * bolt.speed).min(bolt.distance);
                let pos = bolt.origin + bolt.dir * travelled;
                let transform = Mat4::from_translation(pos)
                    * Mat4::from_quat(glam::Quat::from_rotation_arc(Vec3::X, bolt.dir));
                self.model_instances.push(DynamicModelInstance {
                    model: bolt_model,
                    transform,
                    tint: [0.9, 0.95, 1.1],
                });
            }
        }
        self.model_instances
            .extend_from_slice(&self.external_instances);
        self.rebuild_model_lightings();
    }

    /// Sample map lighting for every dynamic instance from the owned BSP
    /// ambient-cube/world-light data. Projectile placeholders/effect props
    /// stay emissive so they remain visible in dark interiors.
    fn rebuild_model_lightings(&mut self) {
        let Gameplay {
            model_instances,
            model_lightings,
            model_lighting_cache,
            map_lighting,
            projectile_model_indices,
            ..
        } = self;
        model_lightings.clear();
        let Some(map) = map_lighting else {
            model_lighting_cache.clear();
            return;
        };
        model_lightings.reserve(model_instances.len());
        model_lighting_cache.resize(
            model_instances.len(),
            (Vec3::splat(f32::NAN), DynamicModelLighting::default()),
        );
        for (index, instance) in model_instances.iter().enumerate() {
            if projectile_model_indices.contains(&instance.model) {
                model_lightings.push(DynamicModelLighting::emissive(1.0));
                continue;
            }
            let origin = instance.transform.w_axis.truncate();
            let cached = model_lighting_cache
                .get(index)
                .copied()
                .filter(|(cached_origin, _)| *cached_origin == origin);
            let lighting = match cached {
                Some((_, lighting)) => lighting,
                None => {
                    let sample = map.sample(origin.to_array());
                    let fallback = if sample.ambient.is_some() {
                        // The fallback tint is unused when a leaf ambient
                        // cube exists; skip the second BSP leaf lookup.
                        [0.0; 3]
                    } else {
                        map.prop_tint_at(origin.to_array())
                    };
                    let lighting = dynamic_lighting_from_prop_lighting(sample, fallback);
                    if let Some(slot) = model_lighting_cache.get_mut(index) {
                        *slot = (origin, lighting);
                    }
                    lighting
                }
            };
            model_lightings.push(lighting);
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
        let (
            physics_bodies,
            physics_awake,
            physics_props,
            ragdolls,
            gravity_gun_active,
            gravity_gun_holding,
        ) = match &self.physics {
            Some(physics) => (
                physics.body_count(),
                physics.awake_count(),
                physics.live_prop_count(),
                physics.ragdoll_count(),
                physics.gravity_gun_active,
                physics.gravity_gun.is_holding(),
            ),
            None => (0, 0, 0, 0, false, false),
        };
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
            intro_phase: self
                .intro
                .as_ref()
                .map(|intro| intro.phase.label().to_string()),
            intro_time: self.intro_time(),
            intro_fade: self.intro_fade(),
            intro_locks_controls: self.intro_locks_controls(),
            intro_spawn: self
                .intro
                .as_ref()
                .map(|intro| intro.spawn_pose.feet.to_array()),
            dynamic_world_entities: self.dynamic_render_entities.len(),
            dynamic_colliders: self.dynamic_colliders.len(),
            physics_bodies,
            physics_awake,
            physics_props,
            ragdolls,
            gravity_gun_active,
            gravity_gun_holding,
        }
    }

    /// Compact one-line snapshot for the F2 debug key / console.
    pub fn snapshot_line(&self) -> String {
        let snap = self.snapshot();
        format!(
            "[gameplay] t={:.2} hp={:.0} alive={} ents={} triggers={} doors={} npcs={}/{} graph_nodes={} map_spawn_outputs={} events={} props={}/{} pickups={} stations={} broken={} intro={} intro_t={:.2} fade={:.2} controls_locked={} dyn_world={} dyn_colliders={} physics={}/{} ragdolls={} gun={}{} objective={:?}",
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
            snap.intro_phase.as_deref().unwrap_or("inactive"),
            snap.intro_time,
            snap.intro_fade,
            snap.intro_locks_controls,
            snap.dynamic_world_entities,
            snap.dynamic_colliders,
            snap.physics_awake,
            snap.physics_bodies,
            snap.ragdolls,
            if snap.gravity_gun_active {
                "active"
            } else {
                "off"
            },
            if snap.gravity_gun_holding {
                "/holding"
            } else {
                ""
            },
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
                "[gameplay] npc {}[{}] pos=({:.1},{:.1},{:.1}) yaw={:.1} state={} hp={:.1} alive={} enemy={:?} conds={} squad={:?}/slot={}/leader={} tactical={} goal={:?}\n",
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
                npc.squad_id,
                npc.squad_slot,
                npc.squad_leader,
                npc.tactical_kind.label(),
                npc.tactical_goal,
            ));
        }
        if let Some(physics) = &self.physics {
            for line in physics.dump_lines() {
                out.push_str(&line);
                out.push('\n');
            }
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

fn normalize_yaw(yaw: f32) -> f32 {
    if !yaw.is_finite() {
        return 0.0;
    }
    let mut yaw = (yaw + 180.0).rem_euclid(360.0) - 180.0;
    if yaw <= -180.0 {
        yaw += 360.0;
    }
    yaw
}

/// World-space AABB of a local-space box transformed by `transform`.
fn transform_aabb(transform: Mat4, mins: Vec3, maxs: Vec3) -> (Vec3, Vec3) {
    let mut world_min = Vec3::splat(f32::INFINITY);
    let mut world_max = Vec3::splat(f32::NEG_INFINITY);
    for &x in &[mins.x, maxs.x] {
        for &y in &[mins.y, maxs.y] {
            for &z in &[mins.z, maxs.z] {
                let p = transform.transform_point3(Vec3::new(x, y, z));
                world_min = world_min.min(p);
                world_max = world_max.max(p);
            }
        }
    }
    (world_min, world_max)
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

fn all_classes() -> [NpcClass; NpcClass::COUNT] {
    NpcClass::ALL
}

fn class_slot(class: NpcClass) -> usize {
    class.index()
}

fn class_color(class: NpcClass) -> [f32; 3] {
    match class {
        NpcClass::Zombie => [0.45, 0.34, 0.24],
        NpcClass::Combine => [0.25, 0.31, 0.43],
        NpcClass::Headcrab => [0.52, 0.20, 0.18],
        NpcClass::Antlion => [0.56, 0.42, 0.18],
        NpcClass::Metropolice => [0.22, 0.26, 0.36],
        NpcClass::Citizen => [0.42, 0.44, 0.50],
        NpcClass::Vortigaunt => [0.32, 0.44, 0.36],
        NpcClass::TurretFloor => [0.38, 0.40, 0.46],
        NpcClass::Manhack => [0.50, 0.50, 0.54],
        NpcClass::FastZombie => [0.50, 0.28, 0.20],
        NpcClass::PoisonZombie => [0.36, 0.42, 0.22],
        NpcClass::ZombieTorso => [0.44, 0.30, 0.22],
        NpcClass::Rollermine => [0.46, 0.48, 0.52],
        NpcClass::Helicopter => [0.22, 0.26, 0.32],
        NpcClass::Gunship => [0.26, 0.30, 0.38],
        NpcClass::Strider => [0.30, 0.28, 0.24],
        NpcClass::Dropship => [0.24, 0.27, 0.34],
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

fn dynamic_model_local_bounds(model: &DynamicModel) -> Option<(Vec3, Vec3)> {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    let mut seen = false;
    for mesh in &model.meshes {
        for pos in &mesh.positions {
            let p = Vec3::from_array(*pos);
            if p.is_finite() {
                mins = mins.min(p);
                maxs = maxs.max(p);
                seen = true;
            }
        }
    }
    seen.then_some((mins, maxs))
}

fn template_dynamic_renderable(classname: &str, model: Option<&str>) -> bool {
    let Some(model) = model.map(str::trim).filter(|m| !m.is_empty()) else {
        return false;
    };
    if matches!(
        classname,
        "prop_dynamic" | "prop_dynamic_override" | "prop_dynamic_ornament" | "prop_door_rotating"
    ) {
        return true;
    }
    if model.starts_with('*') {
        return matches!(
            classname,
            "func_door"
                | "func_door_rotating"
                | "func_button"
                | "func_tracktrain"
                | "func_physbox"
                | "func_brush"
                | "func_wall"
                | "func_movelinear"
                | "func_rotating"
        );
    }
    false
}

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

/// Convert a map lighting sample into the renderer's per-instance dynamic
/// model lighting: the leaf ambient cube (falling back to the clamped flat
/// prop tint as six identical faces when the leaf has no ambient samples),
/// the top-4 world-light cache, and a rough sun-occlusion factor folded from
/// the cube's average luminance so interior/shadowed props do not receive
/// full direct sunlight.
pub(crate) fn dynamic_lighting_from_prop_lighting(
    sample: engine_world::lighting::PropLighting,
    fallback_tint: [f32; 3],
) -> DynamicModelLighting {
    let finite_or = |v: f32, fallback: f32| if v.is_finite() { v.max(0.0) } else { fallback };
    let fallback_tint = fallback_tint.map(|v| finite_or(v, 0.03));
    let has_ambient = sample.ambient.is_some();
    let faces = match sample.ambient {
        Some(cube) => cube.faces.map(|face| {
            [
                finite_or(face[0], 0.0),
                finite_or(face[1], 0.0),
                finite_or(face[2], 0.0),
            ]
        }),
        None => [fallback_tint; 6],
    };
    let mut sum = [0.0f32; 3];
    for face in &faces {
        for (acc, v) in sum.iter_mut().zip(face.iter()) {
            *acc += *v;
        }
    }
    let avg = sum.map(|v| v / 6.0);
    let luma = 0.299 * avg[0] + 0.587 * avg[1] + 0.114 * avg[2];
    let sun_scale = if has_ambient {
        ((luma - 0.03) / 0.09).clamp(0.0, 1.0)
    } else {
        0.0
    };
    DynamicModelLighting {
        ambient: faces,
        dynamic_lights: sample.dynamic_lights.unwrap_or_default(),
        sun_scale,
        half_lambert: false,
        emissive: 0.0,
    }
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

/// Build independent dynamic `.mdl` assets across worker threads, returning
/// results in input order (failed/missing models are `None`).
pub(crate) fn build_real_models_parallel(
    db: &engine_assets::AssetDb,
    models: &[String],
) -> Vec<Option<DynamicModel>> {
    if models.is_empty() {
        return Vec::new();
    }
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
        .min(models.len());
    if workers <= 1 {
        return models
            .iter()
            .map(|model| build_real_model(db, model))
            .collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let models_ref = models;
    let next_ref = &next;
    let mut all: Vec<(usize, Option<DynamicModel>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(move || {
                    let mut local = Vec::new();
                    loop {
                        let index = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(model) = models_ref.get(index) else {
                            break;
                        };
                        local.push((index, build_real_model(db, model)));
                    }
                    local
                })
            })
            .collect();
        let mut all = Vec::with_capacity(models_ref.len());
        for handle in handles {
            if let Ok(mut local) = handle.join() {
                all.append(&mut local);
            }
        }
        all
    });
    all.sort_by_key(|(index, _)| *index);
    let mut ordered: Vec<Option<DynamicModel>> = (0..models.len()).map(|_| None).collect();
    for (index, model) in all {
        if let Some(slot) = ordered.get_mut(index) {
            *slot = model;
        }
    }
    ordered
}

fn physics_cube_model() -> DynamicModel {
    let (positions, normals, uv, indices) = box_mesh(Vec3::splat(-0.5), Vec3::splat(0.5));
    DynamicModel {
        key: "placeholder:physics_cube".to_string(),
        revision: 1,
        meshes: vec![DynamicModelMesh {
            material: "placeholder/physics_cube".to_string(),
            positions,
            normals,
            uv,
            indices,
            texture: None,
            color: [1.0, 1.0, 1.0],
        }],
    }
}

fn placeholder_model(class: NpcClass) -> DynamicModel {
    let config = config_for(class);
    let mins = config.hull.mins;
    let maxs = config.hull.maxs;
    let color = class_color(class);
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

    fn id_by_name(system: &EntitySystem, name: &str) -> EntityId {
        system
            .find_by_name(name)
            .into_iter()
            .next()
            .unwrap_or_else(|| panic!("missing entity {name}"))
    }

    fn intro_view(pose: IntroPose) -> PlayerView {
        PlayerView {
            position: pose.feet,
            velocity: Vec3::ZERO,
            eye: pose.feet + Vec3::Z * 64.0,
            hull: FEET_HULL,
        }
    }

    fn train_door_2_states(gameplay: &Gameplay) -> Vec<(DoorState, f32)> {
        gameplay
            .entities()
            .entities()
            .iter()
            .filter(|e| e.targetname.eq_ignore_ascii_case("train_door_2"))
            .filter_map(|e| match &e.state {
                EntityState::Door(d) => Some((d.state, d.open_amount)),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn real_map_trainstation_01_dynamic_brush_meshes_resolve_textures() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping dynamic brush texture test");
            return;
        };
        let Some(db) = open_db() else {
            eprintln!("HL2_DIR unavailable: skipping dynamic brush texture test");
            return;
        };
        let gameplay = Gameplay::new_with_options(
            &bytes,
            Some(&db),
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");
        for key in ["brush:61", "brush:28", "brush:71"] {
            let model = gameplay
                .model_assets
                .iter()
                .find(|model| model.key == key)
                .unwrap_or_else(|| panic!("missing dynamic brush model {key}"));
            assert!(!model.meshes.is_empty(), "{key} should have meshes");
            let untextured: Vec<&str> = model
                .meshes
                .iter()
                .filter(|mesh| mesh.texture.is_none())
                .map(|mesh| mesh.material.as_str())
                .collect();
            assert!(
                untextured.is_empty(),
                "{key} has untextured dynamic brush materials: {untextured:?}"
            );
            assert!(
                model
                    .meshes
                    .iter()
                    .all(|mesh| !mesh.material.starts_with("maps/")),
                "{key} materials should be retargeted off synthetic VRAD names"
            );
        }
    }

    #[test]
    fn real_map_trainstation_01_intro_spawn_and_timeline() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping intro timeline test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        assert!(gameplay.intro_active());
        assert_eq!(gameplay.intro_phase(), IntroPhase::FadeIn);
        assert!(gameplay.intro_locks_controls());
        assert!(gameplay.intro_fade() > 0.999);

        // Valve's intended spawn: point_teleport_destination inside
        // intro_train_2, exact origin/angles (no nudge).
        let spawn = gameplay.intro_spawn_pose().expect("intro spawn pose");
        assert!(
            (spawn.feet - Vec3::new(-9419.0, -2483.0, 22.0)).length() < 1e-4,
            "spawn feet {:?}",
            spawn.feet
        );
        assert!((spawn.yaw - 15.0).abs() < 1e-4, "spawn yaw {}", spawn.yaw);
        assert!(spawn.pitch.abs() < 1e-4, "spawn pitch {}", spawn.pitch);
        let pose0 = gameplay.intro_player_pose().expect("pose");
        assert!((pose0.feet - spawn.feet).length() < 1e-4);
        assert!((pose0.yaw - spawn.yaw).abs() < 1e-4);

        // Dynamic brush world entities are prepared for the dynamic render
        // pass and the fade overlay starts fully black.
        let snap0 = gameplay.snapshot();
        assert!(
            snap0.dynamic_world_entities >= 5,
            "dynamic_world_entities={}",
            snap0.dynamic_world_entities
        );
        let frame = gameplay.dynamic_frame();
        assert!(
            (frame.fade - 1.0).abs() < 1e-3,
            "initial frame fade={}",
            frame.fade
        );
        assert!(frame.instances.len() >= snap0.dynamic_world_entities);

        let collision = CollisionWorld::empty();
        let dt = 1.0 / 120.0;
        let mut last_fade = 1.0f32;
        let mut fade_monotonic = true;
        let mut locked_before_done = true;
        let mut gman_time = None;
        let mut riding_time = None;
        let mut ride_start = None;
        let mut moved_on_ride = false;
        let mut saw_doors_opening = false;
        let mut saw_door_partial = false;
        let mut done_time = None;
        for step in 1..=(120 * 90) {
            let t = step as f32 * dt;
            let phase_before = gameplay.intro_phase();
            if phase_before != IntroPhase::Done && !gameplay.intro_locks_controls() {
                locked_before_done = false;
            }
            if phase_before == IntroPhase::FadeIn {
                let fade = gameplay.intro_fade();
                if fade > last_fade + 1e-5 {
                    fade_monotonic = false;
                }
                last_fade = fade;
            }
            let pose = gameplay.intro_player_pose().expect("pose");
            gameplay.step(dt, intro_view(pose), &collision);
            let phase = gameplay.intro_phase();
            if phase == IntroPhase::GMan && gman_time.is_none() {
                gman_time = Some(t);
            }
            if phase == IntroPhase::Riding && riding_time.is_none() {
                riding_time = Some(t);
                assert!(
                    gameplay.intro_fade() > 0.99,
                    "train cut must begin from black (fade={})",
                    gameplay.intro_fade()
                );
                ride_start = gameplay.intro_player_pose().map(|p| p.feet);
            }
            if phase == IntroPhase::Riding {
                if let (Some(start), Some(now)) =
                    (ride_start, gameplay.intro_player_pose().map(|p| p.feet))
                {
                    let moved = (now.truncate() - start.truncate()).length();
                    if moved > 150.0 {
                        moved_on_ride = true;
                    }
                }
            }
            if phase == IntroPhase::DoorsOpening {
                saw_doors_opening = true;
                assert!(
                    gameplay.intro_locks_controls(),
                    "controls stay locked while doors open"
                );
                if train_door_2_states(&gameplay)
                    .iter()
                    .any(|(_, amount)| *amount > 0.05 && *amount < 0.95)
                {
                    saw_door_partial = true;
                }
            }
            if phase == IntroPhase::Done {
                done_time = Some(t);
                break;
            }
        }
        assert!(
            fade_monotonic,
            "fade-in alpha should decrease monotonically"
        );
        let gman_time = gman_time.expect("intro should enter GMan phase");
        assert!(
            gman_time > 1.4 && gman_time < 1.6,
            "opening G-Man camera fade expected ~1.5s, got {gman_time}"
        );
        let riding_time = riding_time.expect("intro should reach Riding");
        assert!(
            riding_time > 41.8 && riding_time < 43.0,
            "train cut should start after the {:.2}s G-Man speech, got {riding_time}",
            gameplay.intro_gman_speech_duration()
        );
        assert!(moved_on_ride, "train must carry the player during Riding");
        assert!(saw_doors_opening, "intro should open the train doors");
        assert!(saw_door_partial, "doors should animate while opening");
        let done_time = done_time.expect("intro should finish within 90s");
        assert!(
            done_time > 74.0 && done_time < 78.0,
            "unlock time expected ~75.5s (G-Man speech + train ride), got {done_time}"
        );
        assert!(locked_before_done);

        assert_eq!(gameplay.intro_phase(), IntroPhase::Done);
        assert!(!gameplay.intro_locks_controls());
        assert_eq!(gameplay.intro_fade(), 0.0);
        assert!(gameplay.intro_colliders_active());
        assert!(gameplay.dynamic_colliders().len() >= 6);
        let done_pose = gameplay.intro_player_pose().expect("final pose");
        assert!(
            (done_pose.feet - Vec3::new(-5518.63, -1852.97, 22.0)).length() < 1.5,
            "final intro pose {:?}",
            done_pose.feet
        );
        assert!(
            (done_pose.yaw - (-3.934)).abs() < 0.2,
            "attached player yaw should follow the car's final straight heading: {}",
            done_pose.yaw
        );
        assert_eq!(done_pose.pitch, 0.0);

        // Doors are fully open and all three intro cars are stopped at the
        // station platform.
        let doors = train_door_2_states(&gameplay);
        assert_eq!(doors.len(), 2);
        for (state, amount) in doors {
            assert_eq!(state, DoorState::Open);
            assert!(amount >= 0.99, "door open_amount={amount}");
        }
        for name in ["intro_train_1", "intro_train_2", "intro_train_3"] {
            let id = id_by_name(gameplay.entities(), name);
            let snap = gameplay
                .entities()
                .track_train_snapshot(id)
                .unwrap_or_else(|| panic!("{name} snapshot"));
            assert!(snap.initialized);
            assert!(snap.speed.abs() < 1e-4, "{name} speed={}", snap.speed);
        }
        let train2 = gameplay
            .entities()
            .track_train_snapshot(id_by_name(gameplay.entities(), "intro_train_2"))
            .unwrap();
        assert!(
            (train2.current_origin - Vec3::new(-5353.0, -1856.0, -31.0)).length() < 3.0,
            "intro_train_2 final stop {:?}",
            train2.current_origin
        );
        // All three cars stop at the platform in a clean, non-intersecting
        // line (no moving car runs into a parked/static car duplicate).
        let expected_stops = [
            ("intro_train_1", Vec3::new(-4680.0, -1856.0, -31.0), 2.0),
            ("intro_train_2", Vec3::new(-5352.63, -1856.0, -31.0), 2.0),
            ("intro_train_3", Vec3::new(-5957.51, -1856.0, -31.0), 3.0),
        ];
        let mut train_boxes: Vec<(&str, Vec3, Vec3)> = Vec::with_capacity(3);
        for (name, expected, tolerance) in expected_stops {
            let id = id_by_name(gameplay.entities(), name);
            let snap = gameplay.entities().track_train_snapshot(id).unwrap();
            assert!(
                (snap.current_origin - expected).length() < tolerance,
                "{name} final stop {:?}, expected near {expected:?}",
                snap.current_origin
            );
            let entity = gameplay.entities().entity(id).unwrap();
            let (local_mins, local_maxs) = entity.model_bounds.expect("train model bounds");
            let (world_mins, world_maxs) = transform_aabb(entity.transform, local_mins, local_maxs);
            train_boxes.push((name, world_mins, world_maxs));
        }
        for i in 0..train_boxes.len() {
            for j in (i + 1)..train_boxes.len() {
                let (a_name, a_min, a_max) = train_boxes[i];
                let (b_name, b_min, b_max) = train_boxes[j];
                let overlap_x = a_max.x.min(b_max.x) - a_min.x.max(b_min.x);
                let overlap_y = a_max.y.min(b_max.y) - a_min.y.max(b_min.y);
                let overlap_z = a_max.z.min(b_max.z) - a_min.z.max(b_min.z);
                assert!(
                    overlap_x <= 0.0 || overlap_y <= 0.0 || overlap_z <= 0.0,
                    "{a_name} and {b_name} car bounds overlap at final stop: \
                     x={overlap_x:.2} y={overlap_y:.2} z={overlap_z:.2}"
                );
            }
        }
        let relay = id_by_name(gameplay.entities(), "relay_train_reached_station");
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::EntityOutput { caller, output, .. }
                if *caller == relay && output == "OnTrigger"
        )));

        let snap = gameplay.snapshot();
        assert_eq!(snap.intro_phase.as_deref(), Some("done"));
        assert!(!snap.intro_locks_controls);
        assert_eq!(snap.intro_spawn, Some([-9419.0, -2483.0, 22.0]));
        assert!(gameplay.snapshot_line().contains("intro=done"));
        assert!(gameplay.snapshot_line().contains("controls_locked=false"));

        // --skip-intro: no intro, controls free, train stays parked and no
        // delayed cinematic trigger teleports/starts it later.
        let mut skipped = Gameplay::new_with_options(
            &bytes,
            None,
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("skip-intro gameplay");
        assert!(!skipped.intro_active());
        assert_eq!(skipped.intro_phase(), IntroPhase::Inactive);
        assert!(!skipped.intro_locks_controls());
        assert_eq!(skipped.intro_fade(), 0.0);
        assert!(skipped.intro_spawn_pose().is_none());
        assert!(skipped.intro_player_pose().is_none());
        assert!(!skipped.intro_colliders_active());
        assert!(
            !skipped.dynamic_colliders().is_empty(),
            "map dynamic doors/brushes stay registered even when the intro is skipped"
        );
        assert!(
            skipped.story().camera_override().is_none(),
            "--skip-intro must clear the startup viewcontrol_black camera override"
        );
        let skipped_events = skipped.drain_story_events();
        assert!(
            !skipped_events
                .iter()
                .any(|event| matches!(event, StoryEvent::CameraOverride { active: true, .. })),
            "--skip-intro must not emit an active cinematic camera event"
        );
        assert!(
            !skipped_events.iter().any(|event| matches!(
                event,
                StoryEvent::Dialogue {
                    sound: Some(sound),
                    ..
                } if engine_audio::is_gman_voice(sound)
            )),
            "--skip-intro must not queue the G-Man opening speech"
        );
        let train_id = id_by_name(skipped.entities(), "intro_train_2");
        let far = player_view_at(Vec3::new(100000.0, 100000.0, 100000.0));
        for _ in 0..(120 * 26) {
            skipped.step(1.0 / 60.0, far, &collision);
        }
        let train = skipped
            .entities()
            .track_train_snapshot(train_id)
            .expect("train snapshot");
        assert!(train.speed.abs() < 1e-6);
        assert!(
            (train.current_origin - Vec3::new(-9261.0, -2432.0, -31.0)).length() < 1e-3,
            "skip-intro train must stay parked at path_0: {:?}",
            train.current_origin
        );
        assert!(skipped.story().camera_override().is_none());
    }

    #[test]
    fn gman_intro_lines_resolve_to_shipped_wave_aliases() {
        assert_eq!(GMAN_INTRO_LINES.len(), 4);
        let mut aliases = HashSet::new();
        let mut waves = HashSet::new();
        for (alias, caption, duration) in GMAN_INTRO_LINES {
            assert!(
                !caption.trim().is_empty(),
                "{alias} needs a subtitle caption"
            );
            assert!(duration > 1.0 && duration.is_finite(), "{alias} duration");
            assert!(aliases.insert(alias), "duplicate alias {alias}");
            let wave = engine_audio::gman_alias_wave(alias)
                .unwrap_or_else(|| panic!("{alias} missing shipped wave alias"));
            assert!(wave.starts_with("sound/vo/gman_misc/"), "{alias} -> {wave}");
            assert!(waves.insert(wave), "aliases share wave {wave}");
        }
    }

    #[test]
    fn real_map_trainstation_01_train_child_props_follow_live_trains_once() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping train child prop test");
            return;
        };
        let Some(db) = open_db() else {
            eprintln!("HL2_DIR unavailable: skipping train child prop test");
            return;
        };
        let gameplay = Gameplay::new(&bytes, Some(&db), "d1_trainstation_01").expect("gameplay");
        let train_children: Vec<EntityId> = gameplay
            .entities()
            .entities()
            .iter()
            .filter(|entity| {
                entity.classname.eq_ignore_ascii_case("prop_dynamic")
                    && gameplay
                        .entities()
                        .has_ancestor_with_class(entity.id, "func_tracktrain")
            })
            .map(|entity| entity.id)
            .collect();
        assert!(
            train_children.len() >= 20,
            "expected train shell/interior children, got {}",
            train_children.len()
        );
        let rendered_ids: HashSet<EntityId> = gameplay
            .dynamic_render_entities
            .iter()
            .map(|entry| entry.entity)
            .collect();
        for id in &train_children {
            assert!(
                rendered_ids.contains(id),
                "train child prop {id:?} missing from dynamic render pass"
            );
            assert_eq!(
                gameplay
                    .dynamic_render_entities
                    .iter()
                    .filter(|entry| entry.entity == *id)
                    .count(),
                1,
                "train child prop {id:?} rendered more than once"
            );
        }
        // A train_2 interior prop follows the live train transform at path_0,
        // not its map-authored station origin (which would be a static-scene
        // duplicate left sitting in the arriving car).
        let child = gameplay
            .entities()
            .entities()
            .iter()
            .find(|entity| {
                entity.classname.eq_ignore_ascii_case("prop_dynamic")
                    && entity
                        .parentname
                        .as_deref()
                        .is_some_and(|parent| parent.eq_ignore_ascii_case("intro_train_2"))
            })
            .expect("train_2 interior prop");
        assert!(
            (child.world_origin - child.origin).length() > 1000.0,
            "train child did not follow live train transform: world={:?} authored={:?}",
            child.world_origin,
            child.origin
        );
    }

    #[test]
    fn real_map_trainstation_01_gman_actor_renders_and_speaks_during_intro() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping G-Man intro actor/speech test");
            return;
        };
        let db = open_db();
        let mut gameplay =
            Gameplay::new(&bytes, db.as_ref(), "d1_trainstation_01").expect("gameplay");
        let actor = gameplay
            .map_actors()
            .iter()
            .find(|actor| actor.name.eq_ignore_ascii_case("gman"))
            .unwrap_or_else(|| {
                panic!(
                    "map G-Man cycler_actor missing: {:?}",
                    gameplay.map_actors()
                )
            })
            .clone();
        assert_eq!(actor.classname, "cycler_actor");
        assert!(
            actor
                .model
                .to_ascii_lowercase()
                .ends_with("models/gman_high.mdl"),
            "G-Man model path {}",
            actor.model
        );
        assert!(
            (actor.position - Vec3::new(-14576.0, -13860.0, -1277.0)).length() < 2.0,
            "G-Man actor position {:?}",
            actor.position
        );
        assert!(
            (actor.yaw - 272.0).abs() < 1.0,
            "G-Man actor yaw {}",
            actor.yaw
        );
        if db.is_some() {
            assert!(actor.skinned, "G-Man should load the real skinned model");
            assert!(gameplay.npc_skinned.has_cycler_actor(actor.id));
            assert!(gameplay.npc_skinned.cycler_actor_count() >= 1);
            let mut found = false;
            gameplay.with_render_frames(true, |model_frame, skinned| {
                for instance in model_frame.instances {
                    let key = model_frame.models[instance.model as usize]
                        .key
                        .to_ascii_lowercase();
                    assert!(
                        !key.contains("gman_high"),
                        "G-Man must not be duplicated in the dynamic model frame: {key}"
                    );
                }
                for draw in skinned.draws {
                    let model = &skinned.models[draw.model];
                    if model.name.to_ascii_lowercase().contains("gman_high") {
                        assert!(!model.meshes.is_empty(), "G-Man skinned meshes missing");
                        assert!(!draw.bone_matrices.is_empty(), "G-Man pose bones missing");
                        assert!(draw.bone_matrices.iter().all(|matrix| {
                            matrix.to_cols_array().iter().all(|value| value.is_finite())
                        }));
                        let center = draw.model_matrix.w_axis.truncate();
                        assert!(
                            (center - actor.position).length() < 1.0,
                            "G-Man skinned draw at {center:?}, expected {:?}",
                            actor.position
                        );
                        found = true;
                    }
                }
            });
            assert!(found, "G-Man skinned draw missing from world render frame");
        }

        // Step the intro and verify the shipped G-Man lines are emitted once
        // through the story dialogue/subtitle/log path in the intro window.
        let collision = CollisionWorld::empty();
        let dt = 0.05;
        let mut gman_lines: Vec<(f32, String, f32)> = Vec::new();
        let mut first_line_phase = None;
        let mut subtitle_seen = false;
        let mut current_subtitle_seen = false;
        let mut log_seen = false;
        for step in 1..=((40.0 / dt) as usize) {
            let pose = gameplay.intro_player_pose().expect("pose");
            gameplay.step(dt, intro_view(pose), &collision);
            let phase = gameplay.intro_phase();
            let events = gameplay.drain_story_events();
            for event in events {
                match event {
                    StoryEvent::Dialogue {
                        speaker,
                        sound: Some(sound),
                        entity,
                        duration,
                        ..
                    } if speaker == "G-Man" => {
                        if gman_lines.is_empty() {
                            first_line_phase = Some(phase);
                        }
                        assert_eq!(entity, Some(actor.id), "G-Man dialogue entity id");
                        gman_lines.push((step as f32 * dt, sound, duration));
                    }
                    StoryEvent::Subtitle { speaker, .. } if speaker == "G-Man" => {
                        subtitle_seen = true;
                    }
                    _ => {}
                }
            }
            if gameplay
                .story()
                .current_subtitle()
                .is_some_and(|subtitle| subtitle.starts_with("G-Man:"))
            {
                current_subtitle_seen = true;
            }
            if !log_seen
                && gameplay.event_log().iter().any(|event| {
                    matches!(
                        event,
                        GameplayEvent::Story { text }
                            if text.contains("G-Man") && text.contains("GMan_RiseShine")
                    )
                })
            {
                log_seen = true;
            }
            if gman_lines.len() == GMAN_INTRO_LINES.len() {
                break;
            }
        }
        assert!(
            matches!(
                first_line_phase,
                Some(IntroPhase::FadeIn) | Some(IntroPhase::Riding)
            ),
            "first G-Man line should start in the intro window: {first_line_phase:?}"
        );
        assert_eq!(
            gman_lines.len(),
            GMAN_INTRO_LINES.len(),
            "G-Man intro lines emitted once each: {gman_lines:?}"
        );
        let mut unique = HashSet::new();
        for (index, ((alias, _caption, duration), (at, sound, got_duration))) in
            GMAN_INTRO_LINES.iter().zip(gman_lines.iter()).enumerate()
        {
            assert_eq!(sound.as_str(), *alias, "line {index} alias");
            assert!(
                (got_duration - duration).abs() < 1e-3,
                "line {alias} duration {got_duration} vs {duration}"
            );
            assert!(unique.insert(sound.as_str()), "duplicate line {sound}");
            if index > 0 {
                assert!(
                    *at >= gman_lines[index - 1].0,
                    "G-Man lines should start monotonically"
                );
            }
            if index == 0 {
                assert!(*at < 1.5, "first G-Man line at {at:.2}s");
            }
        }
        assert!(subtitle_seen, "G-Man subtitle event emitted");
        assert!(
            current_subtitle_seen,
            "HUD current subtitle carries the G-Man line"
        );
        assert!(log_seen, "G-Man voice line appears in the story event log");
    }

    #[test]
    fn real_map_trainstation_01_gman_cinematic_frames_gman_and_orders_speech_before_train() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping G-Man cinematic framing/timing test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let actor = gameplay
            .map_actors()
            .iter()
            .find(|actor| actor.name.eq_ignore_ascii_case("gman"))
            .expect("map G-Man actor")
            .clone();
        let speech_end = gameplay.intro_gman_speech_duration();
        assert!(
            (speech_end - GMAN_SPEECH_DURATION).abs() < 1e-4,
            "speech duration {speech_end}"
        );
        let left_eye = id_by_name(gameplay.entities(), "viewcontrol_left_eye");
        let camera = gameplay
            .story()
            .camera_override()
            .expect("opening G-Man camera override active immediately");
        assert_eq!(camera.entity, left_eye);
        let in_fov = |cam: &engine_story::CameraOverride, point: Vec3| {
            let delta = point - cam.eye;
            let distance = delta.length();
            if distance <= 1e-4 {
                return false;
            }
            let half = (cam.fov_deg.to_radians() * 0.5).cos();
            delta.normalize().dot(cam.forward) > half - 1e-3
        };
        for point in [
            actor.position,
            actor.position + Vec3::Z * 36.0,
            actor.position + Vec3::Z * 65.0,
        ] {
            assert!(
                in_fov(&camera, point),
                "opening camera must frame G-Man point {point:?}; eye={:?} forward={:?}",
                camera.eye,
                camera.forward
            );
        }

        let mut gman_lines: Vec<(f32, String, f32)> = Vec::new();
        let collect_dialogue =
            |events: Vec<StoryEvent>, at: f32, lines: &mut Vec<(f32, String, f32)>| {
                for event in events {
                    if let StoryEvent::Dialogue {
                        speaker,
                        sound: Some(sound),
                        duration,
                        ..
                    } = event
                        && speaker == "G-Man"
                    {
                        lines.push((at, sound, duration));
                    }
                }
            };
        // The first shipped line is emitted immediately with the opening
        // camera setup (before the first simulated frame).
        let initial_events = gameplay.drain_story_events();
        assert!(
            initial_events.iter().any(|event| matches!(
                event,
                StoryEvent::Dialogue {
                    speaker,
                    sound: Some(sound),
                    ..
                } if speaker == "G-Man" && sound == GMAN_INTRO_LINES[0].0
            )),
            "first G-Man line must start with the opening camera: {initial_events:?}"
        );
        collect_dialogue(initial_events, 0.0, &mut gman_lines);

        let collision = CollisionWorld::empty();
        let train_id = id_by_name(gameplay.entities(), "intro_train_2");
        let initial_train = gameplay
            .entities()
            .track_train_snapshot(train_id)
            .expect("train snapshot");
        let initial_origin = initial_train.current_origin;
        let mut seen_cameras: HashSet<String> = HashSet::new();
        let mut ride_start = None;
        let mut max_ride_speed = 0.0f32;
        let dt = 0.05;
        for _ in 0..((65.0 / dt) as usize) {
            let pose = gameplay.intro_player_pose().expect("pose");
            gameplay.step(dt, intro_view(pose), &collision);
            let t = gameplay.intro_time();
            let phase = gameplay.intro_phase();
            let events = gameplay.drain_story_events();
            collect_dialogue(events, t, &mut gman_lines);
            if let Some(cam) = gameplay.story().camera_override() {
                let name = gameplay
                    .entities()
                    .entity(cam.entity)
                    .map(|entity| entity.targetname.clone())
                    .unwrap_or_default();
                seen_cameras.insert(name.clone());
                if name == "viewcontrol_black" {
                    assert!(
                        t >= speech_end - 1e-3,
                        "black viewcontrol must only come after the speech (t={t:.2}, speech={speech_end:.2})"
                    );
                } else {
                    assert!(
                        matches!(phase, IntroPhase::FadeIn | IntroPhase::GMan),
                        "camera override {name} must clear when cutting to the train"
                    );
                    assert!(
                        in_fov(&cam, actor.position),
                        "G-Man must remain framed by {name} at t={t:.2}"
                    );
                }
            } else {
                assert_eq!(
                    phase,
                    IntroPhase::Riding,
                    "camera override must stay active through the G-Man cinematic"
                );
            }
            if matches!(phase, IntroPhase::FadeIn | IntroPhase::GMan) {
                let train = gameplay
                    .entities()
                    .track_train_snapshot(train_id)
                    .expect("train snapshot");
                assert!(
                    train.speed.abs() < 1e-6,
                    "train must stay parked during the G-Man cinematic (t={t:.2}, speed={})",
                    train.speed
                );
                assert!(
                    (train.current_origin - initial_origin).length() < 1e-3,
                    "train moved before the G-Man speech/cut at t={t:.2}"
                );
            }
            if phase == IntroPhase::Riding {
                if ride_start.is_none() {
                    ride_start = Some(t);
                    assert!(
                        t >= speech_end + GMAN_POST_SPEECH_BLACK - 0.1,
                        "cut to train at {t:.2} must follow {speech_end:.2}s speech"
                    );
                    assert_eq!(
                        gman_lines.len(),
                        GMAN_INTRO_LINES.len(),
                        "all G-Man lines must have started before the train cut"
                    );
                    assert!(
                        !gameplay
                            .story()
                            .current_subtitle()
                            .is_some_and(|subtitle| subtitle.starts_with("G-Man:")),
                        "G-Man speech must finish before the train cut"
                    );
                }
                let train = gameplay
                    .entities()
                    .track_train_snapshot(train_id)
                    .expect("train snapshot");
                max_ride_speed = max_ride_speed.max(train.speed.abs());
                if t >= ride_start.unwrap_or(t) + 12.0 {
                    break;
                }
            }
        }
        assert_eq!(
            gman_lines.len(),
            GMAN_INTRO_LINES.len(),
            "all shipped G-Man lines emitted once: {gman_lines:?}"
        );
        assert!(
            gman_lines[0].0 <= 1e-4,
            "first G-Man line must begin immediately: {gman_lines:?}"
        );
        let mut last_end = 0.0f32;
        for (index, ((alias, _caption, duration), (at, sound, got_duration))) in
            GMAN_INTRO_LINES.iter().zip(gman_lines.iter()).enumerate()
        {
            assert_eq!(sound.as_str(), *alias, "line {index} alias");
            assert!(
                (got_duration - duration).abs() < 1e-3,
                "line {alias} duration {got_duration} vs {duration}"
            );
            if index > 0 {
                assert!(
                    *at >= gman_lines[index - 1].0,
                    "G-Man line start times must be monotonic"
                );
            }
            last_end = last_end.max(*at + *got_duration);
        }
        let ride_start = ride_start.expect("train cut/riding phase must occur");
        assert!(
            last_end <= ride_start + 1e-3,
            "G-Man speech ends at {last_end:.2}s after train cut at {ride_start:.2}s"
        );
        for required in [
            "viewcontrol_left_eye",
            "viewcontrol_left_cheek",
            "viewcontrol_mouth",
            "viewcontrol_final",
            "viewcontrol_black",
        ] {
            assert!(
                seen_cameras.contains(required),
                "viewcontrol sequence missing `{required}` (saw {seen_cameras:?})"
            );
        }
        assert!(
            max_ride_speed > 0.05,
            "train ride should begin after the cut (max speed {max_ride_speed})"
        );
        assert!(
            gameplay.intro_phase() == IntroPhase::Riding
                || gameplay.intro_phase() == IntroPhase::DoorsOpening
                || gameplay.intro_phase() == IntroPhase::Done,
            "expected Riding after cut, got {:?}",
            gameplay.intro_phase()
        );
        assert!(
            gameplay
                .entities()
                .track_train_snapshot(train_id)
                .is_some_and(|train| (train.current_origin - initial_origin).length() > 0.5),
            "train must move after the G-Man speech finishes"
        );
    }

    #[test]
    fn real_map_trainstation_01_intro_unlocks_and_player_exits_train_car() {
        use engine_player::{MoveInput, PlayerController};

        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping intro exit test");
            return;
        };
        let skip = engine_world::dynamic_brush_model_indices_from_bytes(&bytes).unwrap();
        assert!(skip.contains(&61) && skip.contains(&28));
        let collision = CollisionWorld::from_bytes_excluding(&bytes, &skip).unwrap();
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let dt = 1.0 / 120.0;
        let mut player = PlayerController::new(Vec3::ZERO);
        // Locked intro: the player is carried at Valve's pose attached to the
        // train; dynamic colliders are not active until the doors open.
        let mut locked_frames = 0usize;
        for _ in 0..(120 * 90) {
            let pose = gameplay.intro_player_pose().expect("pose");
            if gameplay.intro_locks_controls() {
                locked_frames += 1;
                assert!(!gameplay.intro_colliders_active());
                player.state.position = pose.feet;
                player.state.velocity = Vec3::ZERO;
            }
            gameplay.step(dt, intro_view(pose), &collision);
            if gameplay.intro_phase() == IntroPhase::Done {
                break;
            }
        }
        assert!(locked_frames > 120 * 30);
        assert_eq!(gameplay.intro_phase(), IntroPhase::Done);
        assert!(gameplay.intro_colliders_active());
        assert!(gameplay.dynamic_colliders().len() >= 6);
        let spawn_pose = gameplay.intro_player_pose().expect("final pose");
        assert!(
            spawn_pose.feet.y > -1920.0 && spawn_pose.feet.y < -1792.0,
            "final pose should still be inside intro_train_2: {:?}",
            spawn_pose.feet
        );

        // World-space dynamic boxes should block the car's solid north wall
        // once the player has control.
        player.state.position = spawn_pose.feet;
        player.state.velocity = Vec3::ZERO;
        player.state.on_ground = true;
        player.yaw = 90.0; // +Y (north wall / window side)
        player.pitch = 0.0;
        for _ in 0..60 {
            let input = MoveInput {
                forward: 1.0,
                ..Default::default()
            };
            let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
            player.step(&input, dt, &world);
        }
        assert!(
            player.state.position.y < -1805.0,
            "north car wall should block: {:?}",
            player.state.position
        );
        assert!(
            (player.state.position.z - 22.0).abs() < 0.2,
            "player should stand on the car floor: {:?}",
            player.state.position
        );

        // Exit script: east to the doorway centre, south through the open
        // door onto the boarding platform, east down the ramp to the station
        // floor, then south into the station interior.
        player.state.position = spawn_pose.feet;
        player.state.velocity = Vec3::ZERO;
        player.state.on_ground = true;
        player.yaw = 0.0;
        player.pitch = 0.0;
        let mut stage = 0;
        let mut doorway_pos = None;
        let mut platform_pos = None;
        let mut ramp_bottom_pos = None;
        let mut reached_station = false;
        for _ in 0..(120 * 10) {
            if stage == 0 && player.state.position.x >= -5360.0 {
                stage = 1;
                player.yaw = -90.0; // south
                player.state.velocity = Vec3::ZERO;
                doorway_pos = Some(player.state.position);
            } else if stage == 1 && player.state.position.y <= -1955.0 {
                stage = 2;
                player.yaw = 0.0; // east
                player.state.velocity = Vec3::ZERO;
                platform_pos = Some(player.state.position);
            } else if stage == 2 && player.state.position.x >= -5210.0 {
                stage = 3;
                player.yaw = -90.0; // south into station
                player.state.velocity = Vec3::ZERO;
                ramp_bottom_pos = Some(player.state.position);
            } else if stage == 3 && player.state.position.y <= -2050.0 {
                reached_station = true;
                break;
            }
            let input = MoveInput {
                forward: 1.0,
                ..Default::default()
            };
            let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
            player.step(&input, dt, &world);
            let view = PlayerView {
                position: player.state.position,
                velocity: player.state.velocity,
                eye: player.state.position + Vec3::Z * 64.0,
                hull: FEET_HULL,
            };
            gameplay.step(dt, view, &collision);
        }
        let doorway = doorway_pos.expect("reached doorway");
        assert!(
            (doorway.z - 22.0).abs() < 0.2 && doorway.y < -1840.0,
            "doorway {doorway:?}"
        );
        let platform = platform_pos.expect("stepped onto platform");
        assert!(
            platform.y < -1925.0 && (platform.z - 16.0).abs() < 0.5,
            "platform {platform:?}"
        );
        let ramp = ramp_bottom_pos.expect("ramp bottom");
        assert!(
            (ramp.z - (-31.97)).abs() < 0.5,
            "ramp bottom should reach station floor: {ramp:?}"
        );
        assert!(reached_station, "player should walk out into the station");
        let end = player.state.position;
        assert!(
            end.y < -2000.0 && (end.z - (-31.97)).abs() < 0.5 && player.state.on_ground,
            "station exit end state {:?} on_ground={}",
            end,
            player.state.on_ground
        );
    }

    #[test]
    fn real_map_trainstation_01_turnstile_spins_and_player_passes() {
        use engine_player::{MoveInput, PlayerController};

        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping turnstile test");
            return;
        };
        let skip = engine_world::dynamic_brush_model_indices_from_bytes(&bytes).unwrap();
        assert!(skip.contains(&61), "turnstile *61 must be dynamic");
        let collision = CollisionWorld::from_bytes_excluding(&bytes, &skip).unwrap();
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            None,
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");

        let turnstile = id_by_name(gameplay.entities(), "turnstyle_1");
        let initial = gameplay
            .entities()
            .snapshot(turnstile)
            .expect("turnstile snapshot");
        let hinged0 = initial.hinged_box.expect("hinged box state");
        assert!((hinged0.pivot.x - (-4086.0)).abs() < 1e-4);
        assert!((hinged0.pivot.y - (-1452.0)).abs() < 1e-4);
        assert!((hinged0.axis - Vec3::Z).length() < 1e-6);
        assert!(
            (initial.transform.w_axis.truncate() - Vec3::new(-4086.0, -1452.0, 12.0)).length()
                < 1e-4
        );
        // The turnstile brush model is rendered dynamically (once) and its
        // static model index was excluded from the baked world.
        assert_eq!(
            gameplay
                .dynamic_render_entities
                .iter()
                .filter(|entry| entry.entity == turnstile)
                .count(),
            1
        );
        let turnstile_asset = gameplay
            .dynamic_render_entities
            .iter()
            .find(|entry| entry.entity == turnstile)
            .map(|entry| &gameplay.model_assets[entry.model as usize])
            .expect("turnstile model asset");
        assert_eq!(turnstile_asset.key, "brush:61");
        assert!(!turnstile_asset.meshes.is_empty());

        let mut player = PlayerController::new(Vec3::new(-4102.31, -1395.97, -31.97));
        player.yaw = -82.2;
        player.pitch = 10.0;
        let dt = 1.0 / 120.0;
        let mut prev_transform = initial.transform;
        let mut prev_angle = 0.0f32;
        let mut rotation_ticks = 0usize;
        let mut max_omega = 0.0f32;
        let mut max_angle = 0.0f32;
        let mut crossed_turnstile = false;
        let mut settled_on_ground = false;
        for _ in 0..240 {
            let input = MoveInput {
                forward: 1.0,
                ..Default::default()
            };
            let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
            player.step(&input, dt, &world);
            let view = PlayerView {
                position: player.state.position,
                velocity: player.state.velocity,
                eye: player.state.position + Vec3::Z * 64.0,
                hull: FEET_HULL,
            };
            gameplay.step(dt, view, &collision);
            let snap = gameplay
                .entities()
                .snapshot(turnstile)
                .expect("turnstile snapshot");
            let hinged = snap.hinged_box.expect("hinged box");
            let transform = snap.transform;
            assert!(
                (transform.w_axis - initial.transform.w_axis)
                    .abs()
                    .max_element()
                    < 2e-3,
                "hinge pivot must stay fixed: {:?}",
                transform.w_axis
            );
            assert!(
                (transform.z_axis.truncate() - Vec3::Z).length() < 2e-3,
                "turnstile must rotate around vertical Z axis: {:?}",
                transform.z_axis
            );
            assert!(transform.x_axis.z.abs() < 2e-3 && transform.y_axis.z.abs() < 2e-3);
            if hinged.angle > prev_angle + 1e-6 {
                rotation_ticks += 1;
                assert!(
                    (transform.x_axis - prev_transform.x_axis).length() > 1e-6,
                    "turnstile transform must change each spinning tick"
                );
                assert!(
                    (transform.y_axis - prev_transform.y_axis).length() > 1e-6,
                    "turnstile Y basis must rotate each spinning tick"
                );
            }
            max_omega = max_omega.max(hinged.angular_velocity);
            max_angle = max_angle.max(hinged.angle);
            if player.state.position.y < -1475.0 {
                crossed_turnstile = true;
            }
            if player.state.on_ground && (player.state.position.z - (-31.97)).abs() < 0.2 {
                settled_on_ground = true;
            }
            prev_transform = transform;
            prev_angle = hinged.angle;
        }
        assert!(
            settled_on_ground,
            "player should stand on the station floor"
        );
        assert!(
            rotation_ticks >= 20,
            "turnstile should spin over many ticks, got {rotation_ticks}"
        );
        assert!(
            max_omega > 2.0,
            "turnstile angular velocity should be visible, max={max_omega}"
        );
        assert!(
            max_angle > 1.2,
            "turnstile should rotate well past 90 degrees, max={max_angle}"
        );
        assert!(
            crossed_turnstile && player.state.position.y < -1600.0,
            "player should pass through the spinning turnstile: {:?}",
            player.state.position
        );
        assert!(
            player.state.position.z > -32.5 && player.state.position.z < -31.5,
            "player stays on station floor: {:?}",
            player.state.position
        );

        // Release input: damping/friction brings the spin to rest.
        let spin_snapshot = gameplay.entities().snapshot(turnstile).unwrap();
        let spin_hinged = spin_snapshot.hinged_box.unwrap();
        for _ in 0..180 {
            let input = MoveInput::default();
            let world = GameplayCollision::new(&collision, gameplay.dynamic_colliders());
            player.step(&input, dt, &world);
            let view = PlayerView {
                position: player.state.position,
                velocity: player.state.velocity,
                eye: player.state.position + Vec3::Z * 64.0,
                hull: FEET_HULL,
            };
            gameplay.step(dt, view, &collision);
        }
        let rest_snapshot = gameplay.entities().snapshot(turnstile).unwrap();
        let rest_hinged = rest_snapshot.hinged_box.unwrap();
        assert!(
            spin_hinged.angular_velocity > 0.0
                && spin_hinged.angular_velocity > rest_hinged.angular_velocity.abs(),
            "spin should decay from {} to {}",
            spin_hinged.angular_velocity,
            rest_hinged.angular_velocity
        );
        assert!(
            rest_hinged.angular_velocity.abs() < 0.05,
            "turnstile should settle: omega={}",
            rest_hinged.angular_velocity
        );
        assert!(rest_hinged.angle >= spin_hinged.angle - 1e-4);

        // Dynamic render frame uses the live rotated transform. Disabled
        // func_brush entities stay in the render table for runtime toggles
        // but are skipped when instances are built.
        let expected_transform = rest_snapshot.transform;
        let visible_dynamic: Vec<EntityId> = gameplay
            .dynamic_render_entities
            .iter()
            .filter(|entry| {
                gameplay
                    .entities()
                    .entity(entry.entity)
                    .is_some_and(|entity| {
                        entity.classname != "func_brush"
                            || gameplay
                                .func_brush_enabled
                                .get(&entity.id)
                                .copied()
                                .unwrap_or(true)
                    })
            })
            .map(|entry| entry.entity)
            .collect();
        let dynamic_entity_count = visible_dynamic.len();
        let index = visible_dynamic
            .iter()
            .position(|id| *id == turnstile)
            .unwrap();
        let npc_count = gameplay.npc_world().npcs().len();
        let frame = gameplay.dynamic_frame();
        assert_eq!(
            frame.instances.len(),
            npc_count + dynamic_entity_count,
            "dynamic frame renders NPCs then live dynamic world entities"
        );
        assert_eq!(frame.fade, 0.0);
        let instance = frame.instances[npc_count + index];
        assert!(
            (instance.transform.x_axis - expected_transform.x_axis).length() < 1e-5,
            "render instance must use live turnstile transform"
        );
        assert!(
            (instance.transform.x_axis - initial.transform.x_axis).length() > 0.1,
            "render instance must have rotated away from spawn pose"
        );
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
        // trainstation_01 spawns the civil-protection / citizen / vortigaunt
        // roster now supported by the AI slice.
        assert!(
            snap.npc_total > 0,
            "trainstation_01 should spawn supported NPC classes"
        );
        assert!(
            snap.npc_states
                .iter()
                .any(|(_, class, _, _, _)| class == "metropolice"),
            "trainstation_01 should spawn metropolice"
        );
        assert!(
            snap.npc_states
                .iter()
                .any(|(_, class, _, _, _)| class == "citizen"),
            "trainstation_01 should spawn citizens"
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
        let dynamic_world_count = gameplay
            .dynamic_render_entities
            .iter()
            .filter(|entry| {
                gameplay
                    .entities()
                    .entity(entry.entity)
                    .is_some_and(|entity| {
                        entity.classname != "func_brush"
                            || gameplay
                                .func_brush_enabled
                                .get(&entity.id)
                                .copied()
                                .unwrap_or(true)
                    })
            })
            .count();
        let frame = gameplay.dynamic_frame();
        assert!(!frame.models.is_empty());
        assert_eq!(frame.instances.len(), npc_total + dynamic_world_count);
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
        assert_eq!(frame.instances.len(), npc_total + dynamic_world_count);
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
    fn real_map_props_stay_asleep_without_disturbance() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping sleeping-prop physics test");
            return;
        };
        let collision = CollisionWorld::from_bytes(&bytes).expect("collision");
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        gameplay.init_physics(&collision);
        let far = Vec3::new(100000.0, 100000.0, 100000.0);
        let pp = physics::PhysicsPlayer {
            feet: far,
            velocity: Vec3::ZERO,
            eye: far + Vec3::Z * 64.0,
            forward: Vec3::X,
            hull: FEET_HULL,
        };
        let mut empty_npcs = NpcWorld::new();
        for i in 0..120 {
            let Gameplay {
                physics, interact, ..
            } = &mut gameplay;
            physics.as_mut().unwrap().step(
                1.0 / 120.0,
                pp,
                &mut empty_npcs,
                interact.as_mut().unwrap().world_mut(),
            );
            if i < 5 || i == 119 {
                let awake = physics.as_ref().unwrap().world.awake_body_count();
                let moving = interact
                    .as_ref()
                    .unwrap()
                    .world()
                    .props
                    .iter()
                    .filter(|p| !p.asleep)
                    .count();
                eprintln!("step {i}: awake={awake} props_not_asleep={moving}");
            }
        }
        let awake = gameplay.physics.as_ref().unwrap().world.awake_body_count();
        assert_eq!(
            awake, 0,
            "authored props should stay asleep without disturbance"
        );
    }

    #[test]
    fn synthetic_npc_vs_npc_attack_routes_damage_death_drop_ragdoll_and_explosion() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping synthetic NPC-vs-NPC app bridge test");
            return;
        };
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            None,
            "d1_trainstation_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("gameplay");
        gameplay.init_physics(&CollisionWorld::empty());
        let far = Vec3::new(9000.0, 9000.0, 9000.0);
        let combine_id = EntityId(900_001);
        let citizen_id = EntityId(900_002);
        let manhack_id = EntityId(900_003);
        let zombie_id = EntityId(900_004);
        let metro_id = EntityId(900_005);
        let combine2_id = EntityId(900_006);
        gameplay
            .npc_world_mut()
            .spawn_npc(combine_id, NpcClass::Combine, far, 0.0, None, "");
        gameplay
            .npc_world_mut()
            .spawn_npc(citizen_id, NpcClass::Citizen, far, 0.0, None, "");
        gameplay
            .npc_world_mut()
            .spawn_npc(manhack_id, NpcClass::Manhack, far, 0.0, None, "");
        gameplay
            .npc_world_mut()
            .spawn_npc(zombie_id, NpcClass::Zombie, far, 0.0, None, "");
        gameplay
            .npc_world_mut()
            .spawn_npc(metro_id, NpcClass::Metropolice, far, 0.0, None, "");
        gameplay
            .npc_world_mut()
            .spawn_npc(combine2_id, NpcClass::Combine, far, 0.0, None, "");
        let pickups_before = gameplay.snapshot().interact_pickups_alive;
        let ragdolls_before = gameplay.snapshot().ragdolls;

        // Lethal Combine hitscan routed into the app: death + ragdoll.
        gameplay.handle_npc_event(NpcEvent::Attack {
            id: combine_id,
            kind: AttackKind::Hitscan,
            damage: 500.0,
            target: citizen_id,
            origin: far + Vec3::Z * 64.0,
            target_pos: far,
            hit: true,
        });
        gameplay.pump_events(&CollisionWorld::empty());
        assert!(!gameplay.npc_world().npc(citizen_id).expect("citizen").alive);
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::NpcDied { npc, killer: Some(k), .. }
                if *npc == citizen_id && *k == combine_id
        )));
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::NpcDamaged { npc, .. } if *npc == citizen_id
        )));
        assert!(
            gameplay.snapshot().ragdolls > ragdolls_before,
            "NPC kill should spawn a physics ragdoll"
        );

        // Lethal Zombie melee on a metropolice: weapon drop + death event.
        gameplay.handle_npc_event(NpcEvent::Attack {
            id: zombie_id,
            kind: AttackKind::Melee,
            damage: 500.0,
            target: metro_id,
            origin: far + Vec3::Z * 60.0,
            target_pos: far,
            hit: true,
        });
        gameplay.pump_events(&CollisionWorld::empty());
        assert!(!gameplay.npc_world().npc(metro_id).expect("metro").alive);
        assert!(
            gameplay.snapshot().interact_pickups_alive > pickups_before,
            "killed metropolice should drop its pistol pickup"
        );

        // Lethal Zombie melee on a manhack: Explosion event routed to app.
        gameplay.handle_npc_event(NpcEvent::Attack {
            id: zombie_id,
            kind: AttackKind::Melee,
            damage: 100.0,
            target: manhack_id,
            origin: far + Vec3::Z * 60.0,
            target_pos: far,
            hit: true,
        });
        gameplay.pump_events(&CollisionWorld::empty());
        assert!(!gameplay.npc_world().npc(manhack_id).expect("manhack").alive);
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::NpcDied { npc, killer: Some(k), .. }
                if *npc == manhack_id && *k == zombie_id
        )));
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::Interact { text } if text.contains("exploded")
        )));

        // Friendly-fire attack between same-team NPCs is ignored.
        let friendly_health = gameplay
            .npc_world()
            .npc(combine2_id)
            .expect("combine2")
            .health;
        gameplay.handle_npc_event(NpcEvent::Attack {
            id: combine_id,
            kind: AttackKind::Hitscan,
            damage: 25.0,
            target: combine2_id,
            origin: far + Vec3::Z * 64.0,
            target_pos: far,
            hit: true,
        });
        gameplay.pump_events(&CollisionWorld::empty());
        assert_eq!(
            gameplay
                .npc_world()
                .npc(combine2_id)
                .expect("combine2")
                .health,
            friendly_health
        );
    }

    #[test]
    fn real_map_boss_entities_spawn_with_real_models_and_damage() {
        let Some(db) = open_db() else {
            eprintln!("HL2_DIR unset: skipping real map boss entity test");
            return;
        };
        let cases: [(&str, NpcClass, &str); 4] = [
            (
                "background02",
                NpcClass::Helicopter,
                "models/combine_helicopter.mdl",
            ),
            ("d2_prison_01", NpcClass::Gunship, "models/gunship.mdl"),
            (
                "d3_c17_12b",
                NpcClass::Strider,
                "models/combine_strider.mdl",
            ),
            (
                "d3_c17_02_camera",
                NpcClass::Dropship,
                "models/combine_dropship.mdl",
            ),
        ];
        for (map, class, expected_model) in cases {
            let Some((_path, bytes)) = load_map_bytes(map) else {
                eprintln!("HL2_DIR map missing: skipping {map} boss test");
                continue;
            };
            let mut gameplay = Gameplay::new_with_options(
                &bytes,
                Some(&db),
                map,
                GameplayOptions { skip_intro: true },
            )
            .unwrap_or_else(|e| panic!("{map}: gameplay: {e}"));
            let boss = gameplay
                .npc_world()
                .npcs()
                .iter()
                .find(|npc| npc.class == class)
                .cloned()
                .unwrap_or_else(|| panic!("{map}: expected a spawned {class:?} entity"));
            let expected_key = format!("mdl:{}", normalize_model_key(expected_model));
            let model = gameplay
                .model_assets
                .iter()
                .find(|model| model.key == expected_key)
                .unwrap_or_else(|| panic!("{map}: missing real MDL asset {expected_key}"));
            assert!(
                !model.meshes.is_empty(),
                "{map}: boss model {expected_key} should have meshes"
            );
            let npc_index = gameplay
                .npc_world()
                .npcs()
                .iter()
                .position(|npc| npc.id == boss.id)
                .expect("boss index");
            let boss_model = gameplay
                .npc_model_indices
                .get(npc_index)
                .copied()
                .map(|index| &gameplay.model_assets[index as usize])
                .expect("boss model index");
            assert_eq!(
                boss_model.key, expected_key,
                "{map}: boss should render its real shipped MDL"
            );
            let frame = gameplay.dynamic_frame();
            assert!(
                frame.instances.len() > npc_index,
                "{map}: dynamic frame should include boss instance"
            );
            assert!(
                !frame.models[frame.instances[npc_index].model as usize]
                    .meshes
                    .is_empty(),
                "{map}: boss render instance should reference a nonempty model"
            );

            // Targetable/damageable and emits the normal death events.
            let health_before = boss.health;
            let result = gameplay
                .npc_world_mut()
                .damage_npc(
                    boss.id,
                    &DamageInfo::from_player(10.0, boss.position + Vec3::X * 100.0),
                )
                .expect("boss damage");
            assert!(result.applied > 0.0, "{map}: boss should take damage");
            assert!(
                gameplay
                    .npc_world()
                    .npc(boss.id)
                    .is_some_and(|npc| npc.health < health_before)
            );
            let kill = gameplay
                .npc_world_mut()
                .damage_npc(
                    boss.id,
                    &DamageInfo::from_player(100_000.0, boss.position + Vec3::X * 100.0),
                )
                .expect("boss kill");
            assert!(kill.killed, "{map}: boss should be killable");
            gameplay.pump_events(&CollisionWorld::empty());
            assert!(
                gameplay
                    .npc_world()
                    .npc(boss.id)
                    .is_some_and(|npc| !npc.alive),
                "{map}: boss should be dead"
            );
            assert!(gameplay.event_log().iter().any(|e| matches!(
                e,
                GameplayEvent::NpcDied { npc, .. } if *npc == boss.id
            )));
        }
    }

    #[test]
    fn dynamic_lighting_from_prop_sample_falls_back_and_folds_sun_occlusion() {
        use engine_core::scene::DynamicLights;
        use engine_world::lighting::{AmbientCube, PropLighting};

        let dark = dynamic_lighting_from_prop_lighting(
            PropLighting {
                ambient: Some(AmbientCube {
                    faces: [[0.02, 0.02, 0.02]; 6],
                }),
                dynamic_lights: Some(DynamicLights::default()),
            },
            [0.4, 0.4, 0.4],
        );
        assert_eq!(dark.ambient[0], [0.02, 0.02, 0.02]);
        assert_eq!(dark.sun_scale, 0.0, "dark interior leaf occludes sun");
        assert_eq!(dark.emissive, 0.0);

        let bright = dynamic_lighting_from_prop_lighting(
            PropLighting {
                ambient: Some(AmbientCube {
                    faces: [[0.30, 0.28, 0.25]; 6],
                }),
                dynamic_lights: None,
            },
            [0.4, 0.4, 0.4],
        );
        assert!(bright.sun_scale > 0.95, "exterior cube allows direct sun");
        assert_eq!(bright.ambient[3], [0.30, 0.28, 0.25]);

        let no_ambient = dynamic_lighting_from_prop_lighting(
            PropLighting {
                ambient: None,
                dynamic_lights: None,
            },
            [0.25, 0.5, 0.75],
        );
        assert_eq!(no_ambient.ambient, [[0.25, 0.5, 0.75]; 6]);
        assert_eq!(no_ambient.sun_scale, 0.0);
        assert_eq!(no_ambient.emissive, 0.0);
    }

    #[test]
    fn hl2_trainstation_dynamic_props_use_shadowed_map_lighting_and_projectiles_render() {
        let Some((_path, bytes)) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping dynamic prop lighting content test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let (instance_count, lighting_len, shadowed_props, finite, dark_luma) = {
            let frame = gameplay.dynamic_frame_with_interact();
            let count = frame.instances.len();
            assert!(count >= 100, "dynamic frame instances {count}");
            assert_eq!(
                frame.lighting.len(),
                count,
                "lighting must be parallel to dynamic instances"
            );
            let mut shadowed = 0usize;
            let mut finite = true;
            let mut darkest = f32::INFINITY;
            for (instance, light) in frame.instances.iter().zip(frame.lighting.iter()) {
                let model = &frame.models[instance.model as usize];
                if !light.ambient.iter().flatten().all(|v| v.is_finite())
                    || !light.sun_scale.is_finite()
                    || !light.emissive.is_finite()
                {
                    finite = false;
                }
                let is_prop = model.key.contains("props_junk")
                    || model.key.contains("props_c17")
                    || model.key.contains("props_trainstation")
                    || model.key.contains("props_wasteland");
                if is_prop {
                    let luma: f32 = light
                        .ambient
                        .iter()
                        .map(|f| 0.299 * f[0] + 0.587 * f[1] + 0.114 * f[2])
                        .sum::<f32>()
                        / 6.0;
                    darkest = darkest.min(luma);
                    if luma < 0.1 {
                        shadowed += 1;
                    }
                }
            }
            (count, frame.lighting.len(), shadowed, finite, darkest)
        };
        assert_eq!(instance_count, lighting_len);
        assert!(finite, "map lighting must be finite");
        assert!(
            shadowed_props > 0 && dark_luma < 0.08,
            "concourse dynamic props must sample dark ambient cubes (shadowed={shadowed_props}, darkest={dark_luma:.4})"
        );

        // All four simulated projectile kinds append visible model instances
        // at their true world positions with +X aligned to velocity, and the
        // emissive lighting entry keeps them readable in dark interiors.
        let projectiles = [
            grenade_for_test(
                engine_combat::ProjectileKind::FragGrenade,
                Vec3::new(11.0, 2.0, 3.0),
                Vec3::new(300.0, 0.0, 0.0),
            ),
            grenade_for_test(
                engine_combat::ProjectileKind::Rocket,
                Vec3::new(40.0, 10.0, 20.0),
                Vec3::new(0.0, 1200.0, 0.0),
            ),
            grenade_for_test(
                engine_combat::ProjectileKind::EnergyOrb,
                Vec3::new(-30.0, 5.0, 60.0),
                Vec3::new(0.0, 0.0, 900.0),
            ),
            grenade_for_test(
                engine_combat::ProjectileKind::SmgGrenade,
                Vec3::new(-7.0, -8.0, 9.0),
                Vec3::new(-500.0, 0.0, 0.0),
            ),
        ];
        gameplay.sync_combat_projectiles(&projectiles);
        {
            let frame = gameplay.dynamic_frame_with_interact();
            let start = frame.instances.len() - 4;
            let expected_keys = [
                "proj_grenade",
                "proj_rocket",
                "proj_energy_orb",
                "proj_smg_grenade",
            ];
            for (i, projectile) in projectiles.iter().enumerate() {
                let instance = &frame.instances[start + i];
                let model = &frame.models[instance.model as usize];
                assert!(
                    model.key.contains(expected_keys[i]),
                    "projectile {i} model {} expected {}",
                    model.key,
                    expected_keys[i]
                );
                let translation = instance.transform.w_axis.truncate();
                assert!(
                    (translation - projectile.position).length() < 1e-3,
                    "projectile {i} at {translation:?}, expected {:?} (transform order bug)",
                    projectile.position
                );
                let dir = projectile.velocity.normalize();
                let axis = instance.transform.x_axis.truncate().normalize();
                assert!(
                    (axis - dir).length() < 1e-3,
                    "projectile {i} +X axis {axis:?} must align with velocity {dir:?}"
                );
                let light = &frame.lighting[start + i];
                assert!(
                    light.emissive >= 0.5,
                    "projectile {i} should be emissive, got {}",
                    light.emissive
                );
            }
        }

        // Crossbow hitscan visuals: a bolt flies from origin along the shot
        // direction and expires at the recorded hit distance.
        gameplay.spawn_crossbow_bolt(Vec3::new(1.0, 2.0, 3.0), Vec3::X, 260.0);
        assert_eq!(gameplay.visual_bolt_count(), 1);
        {
            let frame = gameplay.dynamic_frame_with_interact();
            let instance = frame.instances.last().expect("bolt instance");
            let model = &frame.models[instance.model as usize];
            assert!(model.key.contains("proj_crossbow_bolt"), "{}", model.key);
            let translation = instance.transform.w_axis.truncate();
            assert!((translation - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-3);
        }
        let view = player_view_at(Vec3::ZERO);
        gameplay.step(0.05, view, &CollisionWorld::empty());
        {
            let frame = gameplay.dynamic_frame_with_interact();
            let instance = frame.instances.last().expect("flying bolt instance");
            let translation = instance.transform.w_axis.truncate();
            assert!(
                translation.x > 100.0 && translation.x < 160.0,
                "crossbow bolt should advance ~130u in 0.05s: {translation:?}"
            );
        }
        gameplay.step(0.2, view, &CollisionWorld::empty());
        assert_eq!(
            gameplay.visual_bolt_count(),
            0,
            "bolt expires at hit distance"
        );
    }

    fn grenade_for_test(
        kind: engine_combat::ProjectileKind,
        position: Vec3,
        velocity: Vec3,
    ) -> engine_combat::Grenade {
        engine_combat::Grenade {
            kind,
            position,
            velocity,
            fuse_remaining: 2.0,
            blast_radius: 250.0,
            blast_damage: 100.0,
            direct_damage: 0.0,
            weapon: engine_combat::WeaponId::Rpg,
            bounces: 0,
            guided: false,
            age: 0.0,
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

    fn synthetic_bsp(entity_text: &str) -> Vec<u8> {
        let mut entities = entity_text.as_bytes().to_vec();
        entities.push(0);
        let mut bytes = vec![0u8; 1036];
        bytes[0..4].copy_from_slice(b"VBSP");
        bytes[4..8].copy_from_slice(&20i32.to_le_bytes());
        // Lump 0 = entity lump (offset/length/version at 8/12/16).
        bytes[8..12].copy_from_slice(&1036i32.to_le_bytes());
        bytes[12..16].copy_from_slice(&(entities.len() as i32).to_le_bytes());
        bytes.extend_from_slice(&entities);
        bytes
    }

    #[test]
    fn synthetic_story_gameplay_scripted_sequence_lock_pose_output_and_drop_equipment() {
        use engine_combat::WeaponId;
        use engine_interact::PickupKind;
        let text = r#"
        { "classname" "npc_metropolice" "targetname" "actor_cop" "origin" "0 0 0"
          "additionalequipment" "weapon_stunstick" }
        { "classname" "npc_metropolice" "targetname" "actor_default" "origin" "300 0 0"
          "additionalequipment" "weapon_stunstick" }
        { "classname" "npc_metropolice" "targetname" "actor_unarmed" "origin" "400 0 0"
          "additionalequipment" "0" }
        { "classname" "npc_citizen" "targetname" "actor_citizen" "origin" "500 0 0"
          "additionalequipment" "0" }
        { "classname" "scripted_sequence" "targetname" "ss_sit"
          "m_iszEntity" "actor_cop" "m_iszIdle" "batonidle1"
          "m_iszPlay" "activatebaton" "m_iszPostIdle" "batonidle1"
          "spawnflags" "272" "duration" "0.25" "m_fMoveTo" "4"
          "origin" "20 0 0" "angles" "0 90 0"
          "OnBeginSequence" "counter,Add,1,0,-1"
          "OnEndSequence" "counter,Add,10,0,-1"
          "OnScriptEvent01" "counter,Add,100,0,-1" }
        { "classname" "logic_relay" "targetname" "relay" }
        { "classname" "math_counter" "targetname" "counter" "max" "1000" }
        "#;
        let map = synthetic_bsp(text);
        let mut gameplay = Gameplay::new_with_options(
            &map,
            None,
            "synthetic_story",
            GameplayOptions { skip_intro: true },
        )
        .expect("synthetic gameplay");
        let actor_id = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|npc| npc.targetname == "actor_cop")
            .map(|npc| npc.id)
            .expect("actor_cop");
        let actor = gameplay.npc_world().npc(actor_id).expect("actor");
        // Start on Spawn: actor moved/turned to the sequence spot and locked in
        // its pre-action idle before BeginSequence arrives.
        assert!(actor.is_scripted());
        assert_eq!(actor.scripted_pose_request(), Some("batonidle1"));
        assert!((actor.position - Vec3::new(20.0, 0.0, 0.0)).length() < 1e-4);
        assert!((actor.yaw - 90.0).abs() < 1e-4);
        assert_eq!(
            gameplay.weapon_drop_for(actor_id, NpcClass::Metropolice),
            None,
            "stunstick carrier must not drop a phantom pistol"
        );
        let default_id = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|npc| npc.targetname == "actor_default")
            .map(|npc| npc.id)
            .expect("actor_default");
        // Remove the explicit weapon key from this entity's stored equipment
        // to exercise the class default path (Combine/Metropolice default).
        gameplay.npc_equipment.remove(&default_id);
        assert_eq!(
            gameplay.weapon_drop_for(default_id, NpcClass::Metropolice),
            Some(PickupKind::Weapon(WeaponId::Pistol))
        );
        let unarmed_id = gameplay
            .npc_world()
            .npcs()
            .iter()
            .find(|npc| npc.targetname == "actor_unarmed")
            .map(|npc| npc.id)
            .expect("actor_unarmed");
        assert_eq!(
            gameplay.weapon_drop_for(unarmed_id, NpcClass::Metropolice),
            None
        );

        let near = PlayerView {
            position: Vec3::new(35.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            eye: Vec3::new(35.0, 0.0, 64.0),
            hull: FEET_HULL,
        };
        let collision = CollisionWorld::empty();
        for _ in 0..90 {
            gameplay.step(1.0 / 60.0, near, &collision);
        }
        let actor = gameplay.npc_world().npc(actor_id).expect("actor");
        assert!(
            (actor.position - Vec3::new(20.0, 0.0, 0.0)).length() < 0.01,
            "scripted actor must hold position despite player proximity"
        );
        assert_eq!(actor.scripted_pose_request(), Some("batonidle1"));
        let counter_value = |gameplay: &Gameplay| {
            let counter = gameplay.entities().find_by_name("counter")[0];
            match &gameplay.entities().entity(counter).unwrap().state {
                EntityState::Counter(c) => c.value,
                _ => panic!("counter"),
            }
        };
        assert_eq!(counter_value(&gameplay), 0.0, "OnBegin not fired yet");

        let seq = gameplay.entities().find_by_name("ss_sit")[0];
        gameplay.entities_mut().accept_input(
            seq,
            "BeginSequence",
            "",
            PLAYER_ENTITY,
            PLAYER_ENTITY,
        );
        gameplay.step(1.0 / 60.0, near, &collision);
        let actor = gameplay.npc_world().npc(actor_id).expect("actor");
        assert_eq!(actor.scripted_pose_request(), Some("activatebaton"));
        assert_eq!(counter_value(&gameplay), 1.0, "OnBeginSequence output");
        gameplay
            .entities_mut()
            .accept_input(seq, "ScriptEvent", "1", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(1.0 / 60.0, near, &collision);
        assert_eq!(counter_value(&gameplay), 101.0, "OnScriptEvent01 output");
        for _ in 0..20 {
            gameplay.step(1.0 / 60.0, near, &collision);
        }
        assert_eq!(counter_value(&gameplay), 111.0, "OnEndSequence output");
        // Loop in Post Idle keeps the actor locked in its post idle pose until
        // CancelSequence releases the saved AI state.
        let actor = gameplay.npc_world().npc(actor_id).expect("actor");
        assert!(actor.is_scripted());
        assert_eq!(actor.scripted_pose_request(), Some("batonidle1"));
        gameplay.entities_mut().accept_input(
            seq,
            "CancelSequence",
            "",
            PLAYER_ENTITY,
            PLAYER_ENTITY,
        );
        gameplay.step(1.0 / 60.0, near, &collision);
        assert!(
            !gameplay
                .npc_world()
                .npc(actor_id)
                .expect("actor")
                .is_scripted(),
            "CancelSequence must release the scripted lock"
        );
        assert!(
            (gameplay.entities().find_by_name("actor_cop").len() == 1),
            "actor map entity remains"
        );
    }

    #[test]
    fn synthetic_explosive_chain_reaction_damages_breakables_props_npc_and_player() {
        use engine_combat::{DamageEvent, DamageType, WeaponId};
        use engine_interact::{TargetCategory, interact_target_id};
        let text = r#"
        { "classname" "prop_physics" "targetname" "barrel_a" "origin" "0 0 0"
          "model" "models/props_c17/oildrum001_explosive.mdl" }
        { "classname" "prop_physics" "targetname" "barrel_b" "origin" "120 0 0"
          "model" "models/props_c17/oildrum001_explosive.mdl" }
        { "classname" "prop_physics" "targetname" "barrel_c" "origin" "240 0 0"
          "model" "models/props_c17/oildrum001_explosive.mdl" }
        { "classname" "prop_physics" "targetname" "crate" "origin" "60 80 0"
          "model" "models/props_junk/wood_crate001a.mdl" "health" "10" }
        "#;
        let map = synthetic_bsp(text);
        let mut gameplay = Gameplay::new_with_options(
            &map,
            None,
            "synthetic_explosive",
            GameplayOptions { skip_intro: true },
        )
        .expect("synthetic explosive gameplay");
        let collision = CollisionWorld::empty();
        let npc_id = EntityId(990_001);
        gameplay.npc_world_mut().spawn_npc(
            npc_id,
            NpcClass::Metropolice,
            Vec3::new(140.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let npc_health_before = gameplay
            .npc_world()
            .npc(npc_id)
            .expect("spawned npc")
            .health;
        let health_before = gameplay.player_health();
        let near = PlayerView {
            position: Vec3::new(30.0, 0.0, 0.0),
            velocity: Vec3::ZERO,
            eye: Vec3::new(30.0, 0.0, 64.0),
            hull: FEET_HULL,
        };
        let (a_index, a_center) = {
            let world = gameplay.interact().unwrap().world();
            let (index, prop) = world
                .props
                .iter()
                .enumerate()
                .find(|(_, prop)| prop.targetname == "barrel_a")
                .expect("barrel_a");
            (index, prop.center)
        };
        let event = DamageEvent {
            target: interact_target_id(TargetCategory::Prop, a_index),
            attacker_weapon: WeaponId::Pistol,
            damage_type: DamageType::Bullet,
            damage: 100.0,
            position: a_center,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 20.0,
            secondary: false,
            explosive: false,
        };
        gameplay
            .interact_mut()
            .unwrap()
            .world_mut()
            .apply_target_damage(&event);
        gameplay.step(1.0 / 60.0, near, &collision);
        {
            let world = gameplay.interact().unwrap().world();
            for name in ["barrel_a", "barrel_b", "barrel_c"] {
                let prop = world
                    .props
                    .iter()
                    .find(|prop| prop.targetname == name)
                    .unwrap_or_else(|| panic!("{name} present"));
                assert!(
                    !prop.alive,
                    "{name} should chain-detonate through the blast radius"
                );
            }
            let crate_prop = world
                .props
                .iter()
                .find(|prop| prop.targetname == "crate")
                .expect("crate");
            assert!(
                !crate_prop.alive,
                "nearby breakable crate should be destroyed by blast damage"
            );
        }
        let npc = gameplay.npc_world().npc(npc_id).expect("npc");
        assert!(
            !npc.alive || npc.health < npc_health_before,
            "nearby NPC should take explosion damage ({} -> {})",
            npc_health_before,
            npc.health
        );
        assert!(
            gameplay.player_health() < health_before,
            "nearby player should take explosion damage ({} -> {})",
            health_before,
            gameplay.player_health()
        );
        let explosion_events = gameplay
            .event_log()
            .iter()
            .filter(|event| matches!(event, GameplayEvent::Explosion { .. }))
            .count();
        assert!(
            explosion_events >= 3,
            "all three barrels should emit explosion events, got {explosion_events}"
        );
        let fx_explosions = gameplay.drain_pending_fx_explosions();
        assert_eq!(
            fx_explosions.len(),
            explosion_events,
            "each explosion queues one WorldFx burst"
        );
        assert!(
            fx_explosions
                .iter()
                .all(|(pos, radius)| pos.is_finite() && *radius > 0.0)
        );
    }

    /// HL2_DIR-gated: a real `oildrum001_explosive.mdl` `prop_physics` on
    /// `d1_canals_01` (no explicit `health` key) gets explosive metadata,
    /// accumulates small hits without popping, catches fire at the ignite
    /// threshold, burns, and auto-explodes with queued FX events.
    #[test]
    fn hl2_canals_01_real_explosive_barrel_ignites_burns_and_explodes() {
        use engine_combat::{DamageEvent, DamageType, WeaponId};
        use engine_interact::{EXPLOSIVE_DEFAULT_HEALTH, TargetCategory, interact_target_id};
        let Some((_path, bytes)) = load_map_bytes("d1_canals_01") else {
            eprintln!("HL2_DIR unset: skipping real explosive barrel probe");
            return;
        };
        let db = open_db();
        let collision = CollisionWorld::from_bytes(&bytes).expect("canals_01 collision");
        let mut gameplay = Gameplay::new_with_options(
            &bytes,
            db.as_ref(),
            "d1_canals_01",
            GameplayOptions { skip_intro: true },
        )
        .expect("canals_01 gameplay");
        let (index, model, center, health, explosive) = {
            let world = gameplay.interact().unwrap().world();
            let (index, prop) = world
                .props
                .iter()
                .enumerate()
                .find(|(_, prop)| {
                    prop.alive && prop.is_explosive() && prop.model.contains("oildrum001_explosive")
                })
                .expect("real explosive barrel prop on d1_canals_01");
            let info = prop.breakable.expect("explosive barrel breakable info");
            (
                index,
                prop.model.clone(),
                prop.center,
                info.health,
                info.explosive,
            )
        };
        assert!(model.contains("oildrum001_explosive.mdl"));
        assert!(explosive);
        assert!(
            (health - EXPLOSIVE_DEFAULT_HEALTH).abs() < 1e-4,
            "shipped explosive barrel has no health key -> default {health}"
        );
        let damage = |amount: f32| DamageEvent {
            target: interact_target_id(TargetCategory::Prop, index),
            attacker_weapon: WeaponId::Pistol,
            damage_type: DamageType::Bullet,
            damage: amount,
            position: center,
            direction: Vec3::X,
            normal: Vec3::NEG_X,
            distance: 40.0,
            secondary: false,
            explosive: false,
        };
        let far = player_view_at(Vec3::new(100000.0, 100000.0, 100000.0));

        // Small hits before the ignite threshold accumulate without burning.
        for _ in 0..2 {
            let result = gameplay
                .interact_mut()
                .unwrap()
                .world_mut()
                .apply_target_damage(&damage(5.0));
            assert!(!result.killed);
            let prop = &gameplay.interact().unwrap().world().props[index];
            assert!(prop.alive && !prop.burning);
        }
        // Crossing half health ignites instead of exploding instantly.
        let result = gameplay
            .interact_mut()
            .unwrap()
            .world_mut()
            .apply_target_damage(&damage(5.0));
        assert!(!result.killed);
        assert!(gameplay.interact().unwrap().world().props[index].burning);
        gameplay.step(1.0 / 60.0, far, &collision);
        assert!(
            gameplay
                .event_log()
                .iter()
                .any(|event| matches!(event, GameplayEvent::ExplosiveIgnited { .. }))
        );
        assert_eq!(
            gameplay.drain_pending_fx_ignitions().len(),
            1,
            "ignition queues one FX burst"
        );
        assert!(
            !gameplay.burning_explosive_positions().is_empty(),
            "burning barrel reported for continuous flame FX"
        );
        // Burn timer auto-explodes after a few seconds.
        for _ in 0..44 {
            gameplay.step(0.1, far, &collision);
        }
        assert!(
            !gameplay.interact().unwrap().world().props[index].alive,
            "real barrel must auto-explode when its burn timer expires"
        );
        assert!(
            gameplay
                .event_log()
                .iter()
                .any(|event| matches!(event, GameplayEvent::Explosion { .. }))
        );
        let explosions = gameplay.drain_pending_fx_explosions();
        assert!(
            !explosions.is_empty(),
            "barrel detonation queues an explosion FX burst"
        );
        assert!(
            explosions
                .iter()
                .all(|(position, radius)| position.is_finite() && *radius > 0.0)
        );
        assert!(gameplay.drain_pending_fx_explosions().is_empty());
    }
}
