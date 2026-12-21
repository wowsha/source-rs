//! Interactable entity simulation: physics props, pickups, wall stations,
//! breakable crates/brushes/debris and combat-target queries.
//!
//! Physics props use a deliberately small deterministic rigid-body model:
//! gravity (600 u/s²), a swept world-space AABB against `engine-world`
//! collision (the world-space bounds of the prop's rotated local box),
//! ground friction, restitution on non-floor hits, angular damping and
//! sleeping. There is no prop-prop contact manifold; props collide with the
//! static collision world and are pushed by the player (which receives a
//! position correction so crates block the player).

use std::collections::{HashMap, HashSet};

use engine_combat::{AmmoType, DamageEvent, DamageResult, TargetHit, TargetId};
use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_entities::math::entity_rotation;
use engine_entities::{Entity, EntitySystem, Obb};
use engine_props::{BrokenModelSpec, WOOD_GIB_MODELS, broken_model_spec};
use engine_world::CollisionWorld;
use glam::{Mat3, Mat4, Quat, Vec3};

use crate::despawn::{DespawnPolicy, DespawnTracker, ViewCull};
use crate::pickups::{
    AMMO_CRATE_COOLDOWN, CHARGER_DEFAULT_SUPPLY, CHARGER_RATE_PER_SEC, LootSpec, PickupKind,
    StationKind, ammo_crate_profile,
};

/// Downward acceleration on props/debris (Hammer units / s², Source `sv_gravity`).
pub const GRAVITY: f32 = 600.0;
/// Default bounce factor for non-floor hits.
pub const PROP_RESTITUTION: f32 = 0.2;
/// Ground friction coefficient (per second, exponential-ish damping).
pub const PROP_GROUND_FRICTION: f32 = 7.0;
/// Linear speed below which a grounded prop may fall asleep.
pub const PROP_SLEEP_SPEED: f32 = 4.0;
/// Angular speed below which a grounded prop may fall asleep.
pub const PROP_SLEEP_ANGVEL: f32 = 0.3;
/// Seconds a grounded prop must stay slow before sleeping.
pub const PROP_SLEEP_TIME: f32 = 0.35;
/// Maximum prop speed (units/s) to keep integration stable.
pub const PROP_MAX_SPEED: f32 = 2500.0;
/// Extra inflation around pickup bounds for touch/proximity collection.
pub const PICKUP_INFLATE: f32 = 10.0;
/// Seconds before a rejected pickup (e.g. full health) asks again.
pub const PICKUP_REJECT_COOLDOWN: f32 = 0.5;
/// Max distance from the player's eye to a wall station to use it.
pub const STATION_USE_RANGE: f32 = 150.0;
/// Lifetime of break debris chunks in seconds.
pub const DEBRIS_LIFETIME: f32 = 3.2;
/// Lifetime of real broken-model debris chunks (crate chunks, broken wood,
/// barrel chunks) before cleanup.
pub const BROKEN_DEBRIS_LIFETIME: f32 = 14.0;
/// Explosive barrel blast radius / damage.
pub const EXPLOSIVE_RADIUS: f32 = 220.0;
pub const EXPLOSIVE_DAMAGE: f32 = 55.0;
/// Default health for explosive props whose map entity has no `health` key
/// (shipped `oildrum001_explosive.mdl` entities omit it).
pub const EXPLOSIVE_DEFAULT_HEALTH: f32 = 30.0;
/// Fraction of max health lost before a barrel catches fire. Non-lethal
/// damage below this threshold accumulates without igniting; crossing it
/// starts the burn countdown instead of immediately detonating.
pub const EXPLOSIVE_IGNITE_DAMAGE_FRACTION: f32 = 0.5;
/// Seconds a burning explosive barrel burns before auto-detonating.
pub const EXPLOSIVE_BURN_TIME: f32 = 4.0;
/// High-speed physical impact thresholds for direct detonation:
/// minimum pre-impact speed (u/s) and momentum (`speed * mass`).
pub const EXPLOSIVE_IMPACT_MIN_SPEED: f32 = 360.0;
pub const EXPLOSIVE_IMPACT_MIN_MOMENTUM: f32 = 6000.0;
/// Model path sentinel for placeholder break debris (app maps it to a cube).
pub const DEBRIS_MODEL: &str = "@debris";

/// High bit tag distinguishing interactable target ids from entity/NPC ids.
pub const TARGET_TAG: u32 = 0x4000_0000;
const TARGET_CAT_SHIFT: u32 = 24;
const TARGET_INDEX_MASK: u32 = (1 << TARGET_CAT_SHIFT) - 1;

/// Interactable target category within [`TARGET_TAG`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetCategory {
    Prop = 0,
    BreakableBrush = 1,
}

/// Build a [`TargetId`] for an interactable prop/brush.
pub fn interact_target_id(category: TargetCategory, index: usize) -> TargetId {
    TargetId(
        TARGET_TAG | ((category as u32) << TARGET_CAT_SHIFT) | (index as u32 & TARGET_INDEX_MASK),
    )
}

/// Decode a [`TargetId`] produced by [`interact_target_id`].
pub fn decode_interact_target(id: TargetId) -> Option<(TargetCategory, usize)> {
    if id.0 & TARGET_TAG == 0 {
        return None;
    }
    let category = match (id.0 >> TARGET_CAT_SHIFT) & 0x3f {
        0 => TargetCategory::Prop,
        1 => TargetCategory::BreakableBrush,
        _ => return None,
    };
    Some((category, (id.0 & TARGET_INDEX_MASK) as usize))
}

/// Player contact sampled per simulation step (feet origin + feet hull).
#[derive(Debug, Clone, Copy)]
pub struct PlayerContact {
    pub position: Vec3,
    pub velocity: Vec3,
    pub eye: Vec3,
    pub hull: Hull,
}

impl PlayerContact {
    /// World-space AABB of the player's collision hull.
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let mins = self.position + self.hull.mins.min(self.hull.maxs);
        let maxs = self.position + self.hull.mins.max(self.hull.maxs);
        (mins, maxs)
    }
}

/// Cached combat vitals fed into station logic (capped heal/armor).
#[derive(Debug, Clone, Copy)]
pub struct Vitals {
    pub health: f32,
    pub max_health: f32,
    pub armor: f32,
    pub max_armor: f32,
}

impl Default for Vitals {
    fn default() -> Self {
        Self {
            health: 100.0,
            max_health: 100.0,
            armor: 0.0,
            max_armor: 100.0,
        }
    }
}

/// Breakable health state embedded in physics props / crates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BreakableInfo {
    pub health: f32,
    pub max_health: f32,
    pub material: u8,
    pub is_crate: bool,
    pub explosive: bool,
}

/// A movable map prop (`prop_physics`, `prop_physics_multiplayer`,
/// `item_item_crate`).
#[derive(Debug, Clone)]
pub struct PhysicsProp {
    pub entity: EntityId,
    pub classname: String,
    pub targetname: String,
    /// Normalized `.mdl` path used for rendering.
    pub model: String,
    /// Spawn origin (entity origin) kept for bounds recentering.
    pub origin_spawn: Vec3,
    /// World-space center of the local bounding box.
    pub center: Vec3,
    pub velocity: Vec3,
    pub rotation: Quat,
    pub angular_velocity: Vec3,
    pub local_mins: Vec3,
    pub local_maxs: Vec3,
    pub mass: f32,
    pub restitution: f32,
    pub friction: f32,
    pub on_ground: bool,
    pub asleep: bool,
    pub sleep_timer: f32,
    pub alive: bool,
    pub breakable: Option<BreakableInfo>,
    pub loot: Option<LootSpec>,
    /// Explosive props catch fire after enough non-lethal damage and burn
    /// for [`EXPLOSIVE_BURN_TIME`] seconds before detonating.
    pub burning: bool,
    pub burn_timer: f32,
}

impl PhysicsProp {
    /// True for an explosive prop still alive or already dead (checks the
    /// breakable metadata).
    pub fn is_explosive(&self) -> bool {
        self.breakable.is_some_and(|info| info.explosive)
    }

    pub fn local_center(&self) -> Vec3 {
        (self.local_mins + self.local_maxs) * 0.5
    }

    pub fn local_half(&self) -> Vec3 {
        ((self.local_maxs - self.local_mins) * 0.5).abs()
    }

    /// World-space AABB half extents of the rotated local box.
    pub fn world_half_extents(&self) -> Vec3 {
        rotated_aabb_half(Mat3::from_quat(self.rotation), self.local_half())
    }

    /// World-space AABB `(mins, maxs)`.
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let half = self.world_half_extents();
        (self.center - half, self.center + half)
    }

    /// World-space center of the local box.
    pub fn box_center(&self) -> Vec3 {
        self.center
    }

    /// Transform mapping model-space vertices to world space.
    pub fn render_transform(&self) -> Mat4 {
        Mat4::from_translation(self.center)
            * Mat4::from_quat(self.rotation)
            * Mat4::from_translation(-self.local_center())
    }
}

/// A collectible item lying in the world (auto-picked on touch/proximity).
#[derive(Debug, Clone)]
pub struct Pickup {
    pub id: u32,
    pub entity: Option<EntityId>,
    pub kind: PickupKind,
    pub model: String,
    pub origin: Vec3,
    pub rotation: Mat3,
    pub local_mins: Vec3,
    pub local_maxs: Vec3,
    pub alive: bool,
    pub request_pending: bool,
    pub cooldown: f32,
}

impl Pickup {
    pub fn render_transform(&self) -> Mat4 {
        Mat4::from_translation(self.origin) * Mat4::from_mat3(self.rotation)
    }

    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let local_center = (self.local_mins + self.local_maxs) * 0.5;
        let local_half = ((self.local_maxs - self.local_mins) * 0.5).abs();
        let center = self.origin + self.rotation * local_center;
        let half = rotated_aabb_half(self.rotation, local_half);
        (center - half, center + half)
    }
}

/// A wall charger (`item_healthcharger`/`item_suitcharger`) or ammo crate.
#[derive(Debug, Clone)]
pub struct Station {
    pub id: u32,
    pub entity: EntityId,
    pub classname: String,
    pub targetname: String,
    pub kind: StationKind,
    pub model: String,
    pub origin: Vec3,
    pub rotation: Mat3,
    pub supply: f32,
    pub max_supply: f32,
    /// Health or armor points per second (chargers).
    pub rate: f32,
    /// Ammo pool and batch size (ammo crates).
    pub ammo: Option<(AmmoType, u32)>,
    pub cooldown: f32,
    pub using: bool,
    pub use_logged: bool,
    pub empty_logged: bool,
    pub full_logged: bool,
    pub total_dispensed: f32,
    pub uses: u32,
}

impl Station {
    pub fn render_transform(&self) -> Mat4 {
        Mat4::from_translation(self.origin) * Mat4::from_mat3(self.rotation)
    }

    pub fn is_depleted(&self) -> bool {
        self.max_supply >= 0.0 && self.supply <= 0.0
    }
}

/// A brush `func_breakable` (or `func_breakable_surf`) volume. When broken,
/// the entity leaves the target list, `OnBreak` outputs fire, the owning BSP
/// brush model `*N` is recorded for runtime collision disabling
/// ([`InteractWorld::broken_brush_models`]) and the app masks its dedicated
/// static scene chunks out of the render frame.
#[derive(Debug, Clone)]
pub struct BreakableBrush {
    pub entity: EntityId,
    pub classname: String,
    pub targetname: String,
    /// Owning BSP brush model index parsed from entity `model "*N"`
    /// (`None` for synthetic entities without a valid `*N` model key).
    /// Runtime collision disabling and visual chunk hiding key off this.
    pub model_index: Option<u32>,
    pub center: Vec3,
    pub half_extents: Vec3,
    pub rotation: Mat3,
    pub health: f32,
    pub max_health: f32,
    pub material: u8,
    pub broken: bool,
}

impl BreakableBrush {
    pub fn world_aabb(&self) -> (Vec3, Vec3) {
        let half = rotated_aabb_half(self.rotation, self.half_extents);
        (self.center - half, self.center + half)
    }
}

/// A temporary break debris chunk. When `model` is `Some`, it renders a
/// shipped broken/chunk `.mdl` (wood chunks, broken crate/pallet pieces,
/// barrel chunks, cardboard gibs); otherwise the shared unit-cube
/// placeholder is scaled by `half_extents`.
#[derive(Debug, Clone)]
pub struct Debris {
    pub position: Vec3,
    pub velocity: Vec3,
    pub rotation: Quat,
    pub angular_velocity: Vec3,
    pub half_extents: Vec3,
    pub life: f32,
    pub max_life: f32,
    /// 0 = wood, 1 = metal/other (drives placeholder tint).
    pub material: u8,
    /// Shipped broken/chunk model path when using real broken assets.
    pub model: Option<String>,
    /// Local-space bounds centre of `model` (subtracted before rendering).
    pub local_center: Vec3,
    /// Age + look-away despawn timer (deterministic).
    pub tracker: DespawnTracker,
}

impl Debris {
    /// Transform for the placeholder cube fallback.
    pub fn render_transform(&self) -> Mat4 {
        if self.model.is_some() {
            Mat4::from_translation(self.position)
                * Mat4::from_quat(self.rotation)
                * Mat4::from_translation(-self.local_center)
        } else {
            Mat4::from_translation(self.position)
                * Mat4::from_quat(self.rotation)
                * Mat4::from_scale(self.half_extents * 2.0)
        }
    }

    /// Transform for a model-backed chunk (models are already authored in
    /// Hammer units, so no extents scaling is applied).
    pub fn render_transform_model(&self) -> Mat4 {
        Mat4::from_translation(self.position) * Mat4::from_quat(self.rotation)
    }

    pub fn model_path(&self) -> Option<&str> {
        self.model.as_deref()
    }
}

/// A swapped broken-model remain (e.g. `wood_crate001a_damagedmax` for a
/// destroyed wooden crate). Rendered in place of the vanished prop; not
/// simulated, and despawned after its lifetime / once the player looks away.
#[derive(Debug, Clone)]
pub struct BrokenRemain {
    pub model: String,
    pub position: Vec3,
    pub rotation: Quat,
    /// Age + look-away despawn timer (deterministic).
    pub tracker: DespawnTracker,
}

impl BrokenRemain {
    pub fn render_transform(&self) -> Mat4 {
        Mat4::from_translation(self.position) * Mat4::from_quat(self.rotation)
    }
}

/// Events emitted by the interactable world.
#[derive(Debug, Clone, PartialEq)]
pub enum InteractEvent {
    /// Damage was dealt to a breakable prop/brush.
    BreakableDamaged {
        entity: EntityId,
        classname: String,
        damage: f32,
        health: f32,
        brush: bool,
    },
    /// A breakable prop/crate/brush was destroyed.
    BreakableBroken {
        entity: EntityId,
        classname: String,
        targetname: String,
        position: Vec3,
        brush: bool,
        is_crate: bool,
        explosive: bool,
    },
    /// An explosive prop caught fire and started its burn countdown.
    ExplosiveIgnited {
        entity: EntityId,
        position: Vec3,
        burn_time: f32,
    },
    /// Periodic burning cue (crackle/smoke sound hook) while a barrel burns.
    ExplosiveBurning { position: Vec3 },
    /// Explosive barrel detonation (caller applies radial damage).
    Explosion {
        position: Vec3,
        radius: f32,
        damage: f32,
        source: EntityId,
    },
    /// A pickup is in range and wants to be applied to combat state.
    PickupRequest {
        pickup_id: u32,
        kind: PickupKind,
        position: Vec3,
    },
    /// Station dispense tick to apply to combat state.
    StationPulse {
        station_id: u32,
        kind: StationKind,
        health: f32,
        armor: f32,
        ammo: Option<(AmmoType, u32)>,
    },
    /// Informational text for logs/toasts.
    Notice {
        text: String,
        position: Option<Vec3>,
    },
}

/// Aggregate counts for logs / F4 dumps.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct InteractSummary {
    pub props_total: usize,
    pub props_alive: usize,
    pub props_breakable: usize,
    pub pickups_spawned: usize,
    pub pickups_alive: usize,
    pub pickups_collected: usize,
    pub stations: usize,
    pub stations_depleted: usize,
    pub breakable_brushes: usize,
    pub breakable_brushes_broken: usize,
    pub props_broken: usize,
    pub debris_alive: usize,
    /// Swapped broken-model remains currently present from destroyed
    /// breakable props (lifetime/look-away despawned).
    pub broken_remains: usize,
}

/// Complete interactable world for one map load.
#[derive(Debug, Default)]
pub struct InteractWorld {
    pub time: f32,
    pub props: Vec<PhysicsProp>,
    pub pickups: Vec<Pickup>,
    pub stations: Vec<Station>,
    pub breakables: Vec<BreakableBrush>,
    pub debris: Vec<Debris>,
    pub remains: Vec<BrokenRemain>,
    pub events: Vec<InteractEvent>,
    pub bounds: HashMap<String, (Vec3, Vec3)>,
    /// Brush model indices (`model "*N"`) of broken breakable brushes; the
    /// app reads this set to hide their static scene chunks and sync
    /// collision/physics removal. Members are added exactly once on break
    /// and persist for the life of the map.
    broken_brush_models: HashSet<u32>,
    /// Newly broken brush model indices not yet consumed by the app/gameplay
    /// collision sync (deterministic break order).
    pending_brush_breaks: Vec<u32>,
    /// When true, the built-in simple prop integrator is skipped because an
    /// external rigid-body physics world drives `props` (the app syncs
    /// transforms/velocities each tick through `engine-physics`). All other
    /// interactable systems (pickups, stations, debris, breakables) still
    /// step normally, and `apply_impulse`/`push_prop_in_front` keep working
    /// by writing `velocity`/`angular_velocity` deltas the bridge forwards.
    pub external_physics: bool,
    next_pickup_id: u32,
    pickups_spawned: usize,
    pickups_collected: usize,
    props_broken: usize,
    brushes_broken: usize,
}

impl InteractWorld {
    /// Spawn interactable entities from the parsed map entity list.
    ///
    /// `bounds_lookup` returns model-space `(mins, maxs)` for an `.mdl` path
    /// (real MDL bounds in the app, synthetic bounds in tests); missing
    /// models fall back to per-model heuristic boxes.
    pub fn new(
        entities: &EntitySystem,
        bounds_lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    ) -> Self {
        let mut world = Self::default();
        for entity in entities.entities() {
            world.spawn_entity(entity, bounds_lookup);
        }
        // Ensure loot pickup models have bounds entries for later spawning.
        let loot_kinds: Vec<PickupKind> = world
            .props
            .iter()
            .filter_map(|p| p.loot)
            .flat_map(LootSpec::resolve)
            .collect();
        for kind in loot_kinds {
            world
                .bounds
                .entry(kind.model().to_string())
                .or_insert_with(|| {
                    lookup_bounds(bounds_lookup, kind.model())
                        .unwrap_or_else(|| kind.fallback_bounds())
                });
        }
        world
    }

    /// Spawn one map or runtime-spawned entity into the interactable world.
    /// Returns true when its class is handled here (physics prop, item crate,
    /// breakable brush, pickup or wall station).
    pub fn spawn_entity(
        &mut self,
        entity: &Entity,
        bounds_lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    ) -> bool {
        let class = entity.classname.as_str();
        match class {
            "prop_physics" | "prop_physics_multiplayer" => {
                self.spawn_physics_entity(entity, bounds_lookup);
                true
            }
            "item_item_crate" => {
                self.spawn_item_crate(entity, bounds_lookup);
                true
            }
            "func_breakable" | "func_breakable_surf" => {
                if entity.model_bounds.is_some() {
                    self.spawn_breakable_brush(entity);
                    true
                } else {
                    false
                }
            }
            _ => {
                if let Some(kind) = StationKind::from_classname(class) {
                    self.spawn_station(entity, kind, bounds_lookup);
                    true
                } else if class != "item_dynamic_resupply"
                    && let Some(kind) = PickupKind::from_classname(class)
                {
                    let model = kind.model().to_string();
                    let bounds = lookup_bounds(bounds_lookup, &model)
                        .unwrap_or_else(|| kind.fallback_bounds());
                    let rotation = entity_rotation(entity.angles);
                    let origin = entity.world_origin;
                    self.bounds.insert(model.clone(), bounds);
                    let id = self.next_pickup_id;
                    self.next_pickup_id += 1;
                    self.pickups.push(Pickup {
                        id,
                        entity: Some(entity.id),
                        kind,
                        model,
                        origin,
                        rotation,
                        local_mins: bounds.0,
                        local_maxs: bounds.1,
                        alive: true,
                        request_pending: false,
                        cooldown: 0.0,
                    });
                    self.pickups_spawned += 1;
                    true
                } else {
                    false
                }
            }
        }
    }

    fn spawn_physics_entity(
        &mut self,
        entity: &Entity,
        bounds_lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    ) {
        let Some(model) = normalized_model(entity) else {
            return;
        };
        let bounds =
            lookup_bounds(bounds_lookup, &model).unwrap_or_else(|| heuristic_prop_bounds(&model));
        self.bounds.insert(model.clone(), bounds);
        let rotation = Quat::from_mat3(&entity_rotation(entity.angles));
        let local_center = (bounds.0 + bounds.1) * 0.5;
        let origin = entity.world_origin;
        let center = origin + rotation * local_center;
        let explosive = prop_is_explosive(entity, &model);
        let health = entity
            .key_f32("health")
            .filter(|h| *h > 0.0)
            .or_else(|| explosive.then_some(EXPLOSIVE_DEFAULT_HEALTH));
        let material = material_for_model(&model, entity.key_i64("material").map(|m| m as u8));
        let breakable = health.map(|hp| BreakableInfo {
            health: hp,
            max_health: hp,
            material,
            is_crate: false,
            explosive,
        });
        let loot = if breakable.is_some() {
            let item_class = entity.key_str("ItemClass");
            if item_class.is_some() || is_wooden_crate_model(&model) {
                let count = entity
                    .key_i64("ItemCount")
                    .filter(|n| *n > 0)
                    .unwrap_or(1)
                    .min(16) as u32;
                Some(LootSpec::from_keys(item_class, count))
            } else {
                None
            }
        } else {
            None
        };
        self.push_prop(PhysicsProp {
            entity: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            model,
            origin_spawn: origin,
            center,
            velocity: Vec3::ZERO,
            rotation,
            angular_velocity: Vec3::ZERO,
            local_mins: bounds.0,
            local_maxs: bounds.1,
            mass: prop_mass(bounds),
            restitution: PROP_RESTITUTION,
            friction: PROP_GROUND_FRICTION,
            on_ground: true,
            asleep: true,
            sleep_timer: 1.0,
            alive: true,
            breakable,
            loot,
            burning: false,
            burn_timer: 0.0,
        });
    }

    fn spawn_item_crate(
        &mut self,
        entity: &Entity,
        bounds_lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    ) {
        let model = entity
            .key_str("model")
            .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
            .filter(|m| m.ends_with(".mdl"))
            .unwrap_or_else(|| "models/items/item_item_crate.mdl".to_string());
        let bounds = lookup_bounds(bounds_lookup, &model)
            .unwrap_or_else(|| (Vec3::new(-16.0, -16.0, 0.0), Vec3::new(16.0, 16.0, 32.0)));
        self.bounds.insert(model.clone(), bounds);
        let rotation = Quat::from_mat3(&entity_rotation(entity.angles));
        let local_center = (bounds.0 + bounds.1) * 0.5;
        let origin = entity.world_origin;
        let center = origin + rotation * local_center;
        let health = entity
            .key_f32("health")
            .filter(|h| *h > 0.0)
            .unwrap_or(10.0);
        let item_class = entity.key_str("ItemClass");
        let count = entity
            .key_i64("ItemCount")
            .filter(|n| *n > 0)
            .unwrap_or(1)
            .min(16) as u32;
        self.push_prop(PhysicsProp {
            entity: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            model,
            origin_spawn: origin,
            center,
            velocity: Vec3::ZERO,
            rotation,
            angular_velocity: Vec3::ZERO,
            local_mins: bounds.0,
            local_maxs: bounds.1,
            mass: prop_mass(bounds).max(12.0),
            restitution: 0.1,
            friction: PROP_GROUND_FRICTION,
            on_ground: true,
            asleep: true,
            sleep_timer: 1.0,
            alive: true,
            breakable: Some(BreakableInfo {
                health,
                max_health: health,
                material: 1,
                is_crate: true,
                explosive: false,
            }),
            loot: Some(LootSpec::from_keys(item_class, count)),
            burning: false,
            burn_timer: 0.0,
        });
    }

    fn spawn_station(
        &mut self,
        entity: &Entity,
        kind: StationKind,
        bounds_lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    ) {
        let mut ammo: Option<(AmmoType, u32)> = None;
        let model = if kind == StationKind::AmmoCrate {
            let ammo_key = entity.key_i64("AmmoType").unwrap_or(1);
            let (ammo_type, batch, profile_model) = ammo_crate_profile(ammo_key);
            ammo = Some((ammo_type, batch));
            entity
                .key_str("model")
                .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                .filter(|m| m.ends_with(".mdl"))
                .unwrap_or_else(|| profile_model.to_string())
        } else {
            entity
                .key_str("model")
                .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                .filter(|m| m.ends_with(".mdl"))
                .unwrap_or_else(|| kind.default_model().to_string())
        };
        let bounds = lookup_bounds(bounds_lookup, &model)
            .unwrap_or((Vec3::new(-18.0, -18.0, 0.0), Vec3::new(18.0, 18.0, 48.0)));
        self.bounds.insert(model.clone(), bounds);
        let adjustment = entity
            .key_f32("Adjustment")
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
            .clamp(0.05, 5.0);
        let max_supply = entity
            .key_f32("MaxSupply")
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(CHARGER_DEFAULT_SUPPLY);
        let supply = match kind {
            StationKind::AmmoCrate => f32::INFINITY,
            _ => max_supply,
        };
        let id = self.stations.len() as u32;
        self.stations.push(Station {
            id,
            entity: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            kind,
            model,
            origin: entity.world_origin,
            rotation: entity_rotation(entity.angles),
            supply,
            max_supply: match kind {
                StationKind::AmmoCrate => -1.0,
                _ => max_supply,
            },
            rate: CHARGER_RATE_PER_SEC * adjustment,
            ammo,
            cooldown: 0.0,
            using: false,
            use_logged: false,
            empty_logged: false,
            full_logged: false,
            total_dispensed: 0.0,
            uses: 0,
        });
    }

    fn spawn_breakable_brush(&mut self, entity: &Entity) {
        let Some((mins, maxs)) = entity.model_bounds else {
            return;
        };
        let obb = Obb::from_local_aabb(mins, maxs, entity.base_transform);
        let health = entity.key_f32("health").filter(|h| *h > 0.0).unwrap_or(1.0);
        let material = entity.key_i64("material").unwrap_or(0) as u8;
        self.breakables.push(BreakableBrush {
            entity: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            model_index: brush_model_index(entity),
            center: obb.center,
            half_extents: obb.half_extents,
            rotation: obb.rotation,
            health,
            max_health: health,
            material,
            broken: false,
        });
    }

    fn push_prop(&mut self, prop: PhysicsProp) {
        let model = prop.model.clone();
        let bounds = (prop.local_mins, prop.local_maxs);
        self.bounds.entry(model).or_insert(bounds);
        self.props.push(prop);
    }

    /// Drain queued events.
    pub fn drain_events(&mut self) -> Vec<InteractEvent> {
        std::mem::take(&mut self.events)
    }

    /// Brush model indices (`model "*N"`) with at least one broken breakable
    /// brush entity. Stable membership set; added once when the brush breaks
    /// and kept for the rest of the map so visual hiding/disabled collision
    /// persist across steps.
    pub fn broken_brush_models(&self) -> &HashSet<u32> {
        &self.broken_brush_models
    }

    /// Sorted list of broken breakable brush model indices (deterministic
    /// for logs/tests/debug dumps).
    pub fn broken_brush_model_indices(&self) -> Vec<u32> {
        let mut models: Vec<u32> = self.broken_brush_models.iter().copied().collect();
        models.sort_unstable();
        models
    }

    /// Drain newly broken brush model indices in break order for runtime
    /// collision/physics removal. The persistent
    /// [`Self::broken_brush_models`] set is unaffected.
    pub fn take_pending_brush_breaks(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.pending_brush_breaks)
    }

    /// Snapshot counts for logs/dumps.
    pub fn summary(&self) -> InteractSummary {
        InteractSummary {
            props_total: self.props.len(),
            props_alive: self.props.iter().filter(|p| p.alive).count(),
            props_breakable: self
                .props
                .iter()
                .filter(|p| p.alive && p.breakable.is_some())
                .count(),
            pickups_spawned: self.pickups_spawned,
            pickups_alive: self.pickups.iter().filter(|p| p.alive).count(),
            pickups_collected: self.pickups_collected,
            stations: self.stations.len(),
            stations_depleted: self.stations.iter().filter(|s| s.is_depleted()).count(),
            breakable_brushes: self.breakables.len(),
            breakable_brushes_broken: self.brushes_broken,
            props_broken: self.props_broken,
            debris_alive: self.debris.len(),
            broken_remains: self.remains.len(),
        }
    }

    /// Wake one physics prop so it starts integrating.
    pub fn wake_prop(&mut self, index: usize) {
        if let Some(prop) = self.props.get_mut(index)
            && prop.alive
        {
            prop.asleep = false;
            prop.sleep_timer = 0.0;
        }
    }

    /// Wake every physics prop (used by tests and debug hooks).
    pub fn wake_all_props(&mut self) {
        for prop in &mut self.props {
            if prop.alive {
                prop.asleep = false;
                prop.sleep_timer = 0.0;
            }
        }
    }

    /// Apply an impulse to a physics prop (wakes it). `point` is a world-space
    /// application point used for torque; `None` applies at the center.
    pub fn apply_impulse(&mut self, index: usize, impulse: Vec3, point: Option<Vec3>) {
        let Some(prop) = self.props.get_mut(index) else {
            return;
        };
        if !prop.alive {
            return;
        }
        prop.asleep = false;
        prop.sleep_timer = 0.0;
        let mass = prop.mass.max(0.5);
        prop.velocity += impulse / mass;
        if prop.velocity.length() > PROP_MAX_SPEED {
            prop.velocity = prop.velocity.normalize_or_zero() * PROP_MAX_SPEED;
        }
        if let Some(point) = point {
            let lever = point - prop.center;
            let half = prop.local_half();
            let inertia = (mass * half.length_squared() / 3.0).max(mass * 16.0);
            prop.angular_velocity += (lever.cross(impulse) / inertia).clamp_length_max(8.0);
        }
    }

    /// Push/toss the nearest physics prop in front of the player's eye within
    /// a cone (the `G` key hook). Returns the prop index that was pushed.
    pub fn push_prop_in_front(
        &mut self,
        eye: Vec3,
        forward: Vec3,
        range: f32,
        strength: f32,
    ) -> Option<usize> {
        let forward = forward.normalize_or_zero();
        if forward.length_squared() < 0.5 {
            return None;
        }
        let mut best: Option<(usize, f32)> = None;
        for (index, prop) in self.props.iter().enumerate() {
            if !prop.alive {
                continue;
            }
            let delta = prop.center - eye;
            let along = delta.dot(forward);
            if along <= 0.0 || along > range {
                continue;
            }
            let perpendicular = (delta - forward * along).length();
            let radius = prop.local_half().length().max(16.0);
            if perpendicular <= radius + 28.0
                && best.is_none_or(|(_, best_along)| along < best_along)
            {
                best = Some((index, along));
            }
        }
        let (index, _) = best?;
        let prop = &self.props[index];
        let hit_point = prop.center - forward * prop.local_half().length().min(24.0);
        self.apply_impulse(
            index,
            forward * strength + Vec3::Z * (strength * 0.06),
            Some(hit_point),
        );
        Some(index)
    }

    /// Ignite an explosive prop (starts its burn countdown). Returns true
    /// when the prop was alive, explosive and not already burning.
    pub fn ignite_explosive_prop(&mut self, index: usize) -> bool {
        let Some(prop) = self.props.get_mut(index) else {
            return false;
        };
        if !prop.alive || prop.burning || !prop.is_explosive() {
            return false;
        }
        prop.burning = true;
        prop.burn_timer = EXPLOSIVE_BURN_TIME;
        let event = InteractEvent::ExplosiveIgnited {
            entity: prop.entity,
            position: prop.center,
            burn_time: EXPLOSIVE_BURN_TIME,
        };
        self.events.push(event);
        true
    }

    /// Detonate an explosive prop immediately (damage, impact or chain
    /// reaction). Returns true when a live explosive prop was destroyed.
    pub fn detonate_explosive_prop(&mut self, index: usize) -> bool {
        if self
            .props
            .get(index)
            .is_some_and(|prop| prop.alive && prop.is_explosive())
        {
            self.break_prop(index);
            true
        } else {
            false
        }
    }

    /// Positions of live explosive props currently burning on fire, for the
    /// app-side WorldFx burning emitter.
    pub fn burning_explosive_positions(&self) -> Vec<Vec3> {
        self.props
            .iter()
            .filter(|prop| prop.alive && prop.burning)
            .map(|prop| prop.center)
            .collect()
    }

    /// Advance burning barrel timers, emit periodic burn cues and detonate
    /// any barrel whose fuse expires.
    fn step_burning(&mut self, dt: f32) {
        let mut detonate = Vec::new();
        let mut burn_cues = Vec::new();
        for (index, prop) in self.props.iter_mut().enumerate() {
            if !prop.alive || !prop.burning {
                continue;
            }
            let before = prop.burn_timer;
            prop.burn_timer = (prop.burn_timer - dt).max(0.0);
            if prop.burn_timer <= 1e-4 {
                prop.burn_timer = 0.0;
                detonate.push(index);
            } else if prop.burn_timer.floor() < before.floor() {
                burn_cues.push(prop.center);
            }
        }
        for position in burn_cues {
            self.events
                .push(InteractEvent::ExplosiveBurning { position });
        }
        for index in detonate {
            self.break_prop(index);
        }
    }

    /// Apply radial blast damage to live breakable props and breakable
    /// brushes within `radius`. Explosive barrels in range chain-detonate
    /// directly (their own [`InteractEvent::Explosion`] events are emitted
    /// for the caller to process recursively); other breakables take
    /// distance-falloff explosive damage. Returns the number of targets hit.
    pub fn apply_explosion_damage(
        &mut self,
        center: Vec3,
        radius: f32,
        damage: f32,
        source: EntityId,
    ) -> usize {
        if !center.is_finite()
            || !radius.is_finite()
            || radius <= 0.0
            || !damage.is_finite()
            || damage <= 0.0
        {
            return 0;
        }
        let targets = self.targets_in_radius(center, radius);
        let mut hit = 0usize;
        for target in targets {
            let Some((category, index)) = decode_interact_target(target) else {
                continue;
            };
            match category {
                TargetCategory::Prop => {
                    let Some(prop) = self.props.get(index) else {
                        continue;
                    };
                    if !prop.alive || prop.entity == source {
                        continue;
                    }
                    let dist = (prop.center - center).length();
                    if dist > radius {
                        continue;
                    }
                    let falloff = (1.0 - dist / radius).clamp(0.0, 1.0).max(0.25);
                    if prop.is_explosive() {
                        if self.detonate_explosive_prop(index) {
                            hit += 1;
                        }
                        continue;
                    }
                    if prop.breakable.is_none() {
                        continue;
                    }
                    let direction = (prop.center - center).normalize_or_zero();
                    let event = DamageEvent {
                        target,
                        attacker_weapon: engine_combat::WeaponId::FragGrenade,
                        damage_type: engine_combat::DamageType::Explosive,
                        damage: damage * falloff,
                        position: center,
                        direction,
                        normal: Vec3::ZERO,
                        distance: dist,
                        secondary: false,
                        explosive: true,
                    };
                    let result = self.apply_target_damage(&event);
                    if result.damage_dealt > 0.0 || result.killed {
                        hit += 1;
                    }
                }
                TargetCategory::BreakableBrush => {
                    let Some(brush) = self.breakables.get(index) else {
                        continue;
                    };
                    if brush.broken || brush.entity == source {
                        continue;
                    }
                    let dist = (brush.center - center).length();
                    if dist > radius {
                        continue;
                    }
                    let falloff = (1.0 - dist / radius).clamp(0.0, 1.0).max(0.25);
                    let event = DamageEvent {
                        target,
                        attacker_weapon: engine_combat::WeaponId::FragGrenade,
                        damage_type: engine_combat::DamageType::Explosive,
                        damage: damage * falloff,
                        position: center,
                        direction: (brush.center - center).normalize_or_zero(),
                        normal: Vec3::ZERO,
                        distance: dist,
                        secondary: false,
                        explosive: true,
                    };
                    let result = self.apply_target_damage(&event);
                    if result.damage_dealt > 0.0 || result.killed {
                        hit += 1;
                    }
                }
            }
        }
        hit
    }

    /// Advance the interactable world by `dt`.
    ///
    /// Returns the accumulated player position correction (push-out from
    /// props) for the caller to apply to the player controller.
    pub fn step(
        &mut self,
        dt: f32,
        player: Option<PlayerContact>,
        collision: &CollisionWorld,
        use_held: bool,
        vitals: &mut Vitals,
    ) -> Vec3 {
        self.step_with_view(dt, player, collision, use_held, vitals, None)
    }

    /// Like [`Self::step`] with an explicit player view frustum so broken
    /// debris and remains can despawn once out of view (in addition to their
    /// deterministic lifetime timers). `view = None` keeps timer-only
    /// cleanup for headless callers/tests.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_view(
        &mut self,
        dt: f32,
        player: Option<PlayerContact>,
        collision: &CollisionWorld,
        use_held: bool,
        vitals: &mut Vitals,
        view: Option<&ViewCull>,
    ) -> Vec3 {
        if !dt.is_finite() || dt <= 0.0 {
            return Vec3::ZERO;
        }
        let dt = dt.min(0.1);
        self.time += dt;
        self.step_burning(dt);
        let player_correction = if self.external_physics {
            Vec3::ZERO
        } else {
            self.step_props(dt, player, collision)
        };
        self.step_debris(dt, collision, view);
        self.step_remains(dt, view);
        if player.is_some() {
            self.step_pickups(dt, player);
            self.step_stations(dt, player, use_held, vitals);
        } else {
            for station in &mut self.stations {
                station.using = false;
                station.use_logged = false;
            }
        }
        player_correction
    }

    fn step_props(
        &mut self,
        dt: f32,
        player: Option<PlayerContact>,
        collision: &CollisionWorld,
    ) -> Vec3 {
        let mut player_push = Vec3::ZERO;
        let player_box = player.map(|p| p.aabb());
        for index in 0..self.props.len() {
            if !self.props[index].alive {
                continue;
            }
            // Player-vs-prop push and blocking correction.
            if let (Some(player), Some((pmin, pmax))) = (player, player_box) {
                let prop = &mut self.props[index];
                let (bmin, bmax) = prop.world_aabb();
                let overlap_x = bmax.x.min(pmax.x) - bmin.x.max(pmin.x);
                let overlap_y = bmax.y.min(pmax.y) - bmin.y.max(pmin.y);
                let overlap_z = bmax.z.min(pmax.z) - bmin.z.max(pmin.z);
                if overlap_x > 0.0 && overlap_y > 0.0 && overlap_z > 0.0 {
                    let player_top = pmax.z;
                    let prop_top = bmax.z;
                    // Standing on top of the prop: no horizontal push.
                    if player.position.z < prop_top - 8.0 || player_top < bmin.z + 4.0 {
                        let (sep, penetration) = if overlap_x < overlap_y {
                            let sign = if prop.center.x >= player.position.x {
                                1.0
                            } else {
                                -1.0
                            };
                            (Vec3::new(sign, 0.0, 0.0), overlap_x)
                        } else {
                            let sign = if prop.center.y >= player.position.y {
                                1.0
                            } else {
                                -1.0
                            };
                            (Vec3::new(0.0, sign, 0.0), overlap_y)
                        };
                        let along = player.velocity.dot(sep).max(0.0);
                        let push_speed = (penetration * 8.0 + along * 0.8 + 14.0).clamp(0.0, 320.0);
                        prop.velocity += sep * push_speed;
                        prop.velocity = prop.velocity.clamp_length_max(PROP_MAX_SPEED);
                        prop.asleep = false;
                        prop.sleep_timer = 0.0;
                        player_push -= sep * penetration;
                    }
                }
            }
            if self.props[index].asleep {
                continue;
            }
            let prop = &mut self.props[index];
            prop.velocity.z -= GRAVITY * dt;
            if prop.velocity.length() > PROP_MAX_SPEED {
                prop.velocity = prop.velocity.normalize_or_zero() * PROP_MAX_SPEED;
            }
            let half = prop.world_half_extents();
            let hull = Hull {
                mins: -half,
                maxs: half,
            };
            let mut on_ground = false;
            // Horizontal sweep first so ground contact does not eat XY motion.
            let horizontal = Vec3::new(prop.velocity.x, prop.velocity.y, 0.0) * dt;
            if horizontal.length_squared() > 1e-10 {
                let trace = collision.trace_hull(hull, prop.center, prop.center + horizontal);
                if trace.startsolid {
                    prop.velocity.x = 0.0;
                    prop.velocity.y = 0.0;
                } else if trace.fraction < 1.0 {
                    prop.center = trace.end;
                    let normal = trace.normal.normalize_or_zero();
                    if normal.length_squared() > 0.5 {
                        let vn = prop.velocity.dot(normal);
                        if vn < 0.0 {
                            prop.velocity -= normal * vn;
                        }
                        if normal.z > 0.55 {
                            on_ground = true;
                        }
                    }
                } else {
                    prop.center += horizontal;
                }
            }
            // Vertical sweep (gravity/jump velocity).
            let vertical = Vec3::new(0.0, 0.0, prop.velocity.z * dt);
            if vertical.z.abs() > 1e-9 {
                let trace = collision.trace_hull(hull, prop.center, prop.center + vertical);
                if trace.startsolid {
                    // Escape by nudging upward; avoids tunneling/sticking.
                    prop.center += Vec3::Z * 0.5;
                    if prop.velocity.z < 0.0 {
                        prop.velocity.z = 0.0;
                    }
                    on_ground = true;
                } else if trace.fraction < 1.0 {
                    let normal = trace.normal.normalize_or_zero();
                    prop.center = trace.end;
                    if normal.length_squared() > 0.5 {
                        let vn = prop.velocity.dot(normal);
                        if vn < 0.0 {
                            if normal.z > 0.55 {
                                prop.velocity -= normal * vn;
                                on_ground = true;
                                prop.center.z += 0.001;
                            } else {
                                prop.velocity -= normal * (vn * (1.0 + prop.restitution));
                            }
                        }
                        prop.angular_velocity *= 0.85;
                    }
                } else {
                    prop.center += vertical;
                }
            }
            // Ground probe: keeps resting contact and lets the sleep timer run.
            if !on_ground {
                let probe = collision.trace_hull(hull, prop.center, prop.center - Vec3::Z * 0.06);
                if !probe.startsolid && probe.fraction < 1.0 && probe.normal.z > 0.55 {
                    prop.center = probe.end;
                    if prop.velocity.z < 0.0 {
                        prop.velocity.z = 0.0;
                    }
                    on_ground = true;
                }
            }
            if on_ground {
                let damping = (1.0 - prop.friction * dt).clamp(0.0, 1.0);
                prop.velocity.x *= damping;
                prop.velocity.y *= damping;
                prop.angular_velocity *= (1.0 - 5.0 * dt).clamp(0.0, 1.0);
            } else {
                prop.angular_velocity *= (1.0 - 0.8 * dt).clamp(0.0, 1.0);
            }
            if prop.angular_velocity.length_squared() > 1e-6 {
                let delta_rot = Quat::from_scaled_axis(prop.angular_velocity * dt);
                prop.rotation = (delta_rot * prop.rotation).normalize();
            }
            prop.on_ground = on_ground;
            if on_ground
                && prop.velocity.length() < PROP_SLEEP_SPEED
                && prop.angular_velocity.length() < PROP_SLEEP_ANGVEL
            {
                prop.sleep_timer += dt;
                if prop.sleep_timer >= PROP_SLEEP_TIME {
                    prop.asleep = true;
                    prop.velocity = Vec3::ZERO;
                    prop.angular_velocity = Vec3::ZERO;
                }
            } else {
                prop.sleep_timer = 0.0;
            }
        }
        player_push
    }

    fn step_remains(&mut self, dt: f32, view: Option<&ViewCull>) {
        if self.remains.is_empty() {
            return;
        }
        self.remains.retain_mut(|remain| {
            !remain
                .tracker
                .tick(dt, view, remain.position, 36.0, DespawnPolicy::REMAIN)
        });
    }

    fn step_debris(&mut self, dt: f32, collision: &CollisionWorld, view: Option<&ViewCull>) {
        let mut kept: Vec<Debris> = Vec::with_capacity(self.debris.len());
        for mut debris in self.debris.drain(..) {
            debris.life -= dt;
            if debris.life <= 0.0 {
                continue;
            }
            let radius = debris.half_extents.length().max(4.0);
            if debris
                .tracker
                .tick(dt, view, debris.position, radius, DespawnPolicy::DEBRIS)
            {
                continue;
            }
            debris.velocity.z -= GRAVITY * dt;
            let delta = debris.velocity * dt;
            let hull = Hull {
                mins: -debris.half_extents,
                maxs: debris.half_extents,
            };
            let trace = collision.trace_hull(hull, debris.position, debris.position + delta);
            if trace.fraction < 1.0 {
                debris.position = trace.end;
                let normal = trace.normal.normalize_or_zero();
                let vn = debris.velocity.dot(normal);
                if vn < 0.0 {
                    debris.velocity -= normal * (vn * 1.3);
                    debris.velocity *= 0.7;
                }
                debris.angular_velocity *= 0.8;
            } else {
                debris.position += delta;
            }
            if debris.angular_velocity.length_squared() > 1e-6 {
                let delta_rot = Quat::from_scaled_axis(debris.angular_velocity * dt);
                debris.rotation = (delta_rot * debris.rotation).normalize();
            }
            kept.push(debris);
        }
        self.debris = kept;
    }

    fn step_pickups(&mut self, dt: f32, player: Option<PlayerContact>) {
        let Some(player) = player else {
            return;
        };
        let (pmin, pmax) = player.aabb();
        let plmin = pmin - Vec3::splat(PICKUP_INFLATE);
        let plmax = pmax + Vec3::splat(PICKUP_INFLATE);
        let mut requests: Vec<InteractEvent> = Vec::new();
        for pickup in &mut self.pickups {
            if pickup.cooldown > 0.0 {
                pickup.cooldown = (pickup.cooldown - dt).max(0.0);
                continue;
            }
            if !pickup.alive || pickup.request_pending {
                continue;
            }
            let (bmin, bmax) = pickup.world_aabb();
            let overlaps = bmax.x >= plmin.x
                && bmin.x <= plmax.x
                && bmax.y >= plmin.y
                && bmin.y <= plmax.y
                && bmax.z >= plmin.z
                && bmin.z <= plmax.z;
            if overlaps {
                pickup.request_pending = true;
                requests.push(InteractEvent::PickupRequest {
                    pickup_id: pickup.id,
                    kind: pickup.kind,
                    position: pickup.origin,
                });
            }
        }
        self.events.extend(requests);
    }

    fn step_stations(
        &mut self,
        dt: f32,
        player: Option<PlayerContact>,
        use_held: bool,
        vitals: &mut Vitals,
    ) {
        let Some(player) = player else {
            return;
        };
        for station in &mut self.stations {
            if station.cooldown > 0.0 {
                station.cooldown = (station.cooldown - dt).max(0.0);
            }
            if !use_held {
                station.using = false;
                station.use_logged = false;
                continue;
            }
        }
        if !use_held {
            return;
        }
        let mut best: Option<(usize, f32)> = None;
        for (index, station) in self.stations.iter().enumerate() {
            let distance = (station.origin - player.eye).length();
            if distance <= STATION_USE_RANGE
                && best.is_none_or(|(_, best_distance)| distance < best_distance)
            {
                best = Some((index, distance));
            }
        }
        let Some((active_index, _)) = best else {
            for station in &mut self.stations {
                station.using = false;
                station.use_logged = false;
            }
            return;
        };
        for (index, station) in self.stations.iter_mut().enumerate() {
            if index != active_index {
                station.using = false;
                station.use_logged = false;
            }
        }
        let active = &mut self.stations[active_index];
        active.using = true;
        let station_id = active.id;
        let kind = active.kind;
        let position = active.origin;
        match kind {
            StationKind::HealthCharger | StationKind::SuitCharger => {
                let label = if kind == StationKind::HealthCharger {
                    "health charger"
                } else {
                    "suit charger"
                };
                if !active.use_logged {
                    active.use_logged = true;
                    self.events.push(InteractEvent::Notice {
                        text: label.to_string(),
                        position: Some(position),
                    });
                }
                if active.supply <= 0.0 {
                    if !active.empty_logged {
                        active.empty_logged = true;
                        self.events.push(InteractEvent::Notice {
                            text: format!("{label} empty"),
                            position: Some(position),
                        });
                    }
                    active.using = false;
                    active.use_logged = false;
                    return;
                }
                let (current, max) = if kind == StationKind::HealthCharger {
                    (vitals.health, vitals.max_health)
                } else {
                    (vitals.armor, vitals.max_armor)
                };
                if current >= max - 1e-4 {
                    if !active.full_logged {
                        active.full_logged = true;
                        self.events.push(InteractEvent::Notice {
                            text: if kind == StationKind::HealthCharger {
                                "health full".to_string()
                            } else {
                                "suit full".to_string()
                            },
                            position: Some(position),
                        });
                    }
                    return;
                }
                active.full_logged = false;
                let amount = (active.rate * dt).min(max - current).min(active.supply);
                if amount > 0.0 {
                    active.supply -= amount;
                    active.total_dispensed += amount;
                    if kind == StationKind::HealthCharger {
                        vitals.health += amount;
                        self.events.push(InteractEvent::StationPulse {
                            station_id,
                            kind,
                            health: amount,
                            armor: 0.0,
                            ammo: None,
                        });
                    } else {
                        vitals.armor += amount;
                        self.events.push(InteractEvent::StationPulse {
                            station_id,
                            kind,
                            health: 0.0,
                            armor: amount,
                            ammo: None,
                        });
                    }
                }
                if active.supply <= 0.0 && !active.empty_logged {
                    active.empty_logged = true;
                    self.events.push(InteractEvent::Notice {
                        text: format!("{label} empty"),
                        position: Some(position),
                    });
                }
            }
            StationKind::AmmoCrate => {
                if active.cooldown > 0.0 {
                    return;
                }
                if !active.use_logged {
                    active.use_logged = true;
                    self.events.push(InteractEvent::Notice {
                        text: "ammo crate".to_string(),
                        position: Some(position),
                    });
                }
                active.cooldown = AMMO_CRATE_COOLDOWN;
                active.uses += 1;
                active.total_dispensed += active
                    .ammo
                    .map_or(0.0, |(_, batch)| f64::from(batch) as f32);
                if let Some((ammo, batch)) = active.ammo {
                    self.events.push(InteractEvent::StationPulse {
                        station_id,
                        kind,
                        health: 0.0,
                        armor: 0.0,
                        ammo: Some((ammo, batch)),
                    });
                }
            }
        }
    }

    /// Resolve a pending [`InteractEvent::PickupRequest`].
    pub fn resolve_pickup(&mut self, pickup_id: u32, accepted: bool) {
        let Some(pickup) = self.pickups.iter_mut().find(|p| p.id == pickup_id) else {
            return;
        };
        if !pickup.alive {
            return;
        }
        pickup.request_pending = false;
        if accepted {
            pickup.alive = false;
            self.pickups_collected += 1;
        } else {
            pickup.cooldown = PICKUP_REJECT_COOLDOWN;
        }
    }

    /// Spawn a pickup into the world (used by loot drops and tests).
    pub fn spawn_pickup(&mut self, kind: PickupKind, origin: Vec3, angles: [f32; 3]) -> u32 {
        let model = kind.model().to_string();
        let bounds = self
            .bounds
            .get(&model)
            .copied()
            .unwrap_or_else(|| kind.fallback_bounds());
        let rotation = entity_rotation(angles);
        let id = self.next_pickup_id;
        self.next_pickup_id += 1;
        self.pickups.push(Pickup {
            id,
            entity: None,
            kind,
            model,
            origin,
            rotation,
            local_mins: bounds.0,
            local_maxs: bounds.1,
            alive: true,
            request_pending: false,
            cooldown: 0.0,
        });
        self.pickups_spawned += 1;
        id
    }

    /// Raycast against all live props and unbroken breakable brushes.
    pub fn raycast_target(&self, origin: Vec3, dir: Vec3, max_dist: f32) -> Option<TargetHit> {
        let dir = dir.normalize_or_zero();
        if dir.length_squared() < 0.5 || !origin.is_finite() || !max_dist.is_finite() {
            return None;
        }
        let mut best: Option<TargetHit> = None;
        for (index, prop) in self.props.iter().enumerate() {
            if !prop.alive {
                continue;
            }
            let rotation = Mat3::from_quat(prop.rotation);
            let local_half = prop.local_half();
            if let Some((t, normal)) =
                ray_obb(origin, dir, prop.center, local_half, rotation, max_dist)
                && best.as_ref().is_none_or(|b| t < b.distance)
            {
                let mut hit = TargetHit::new(
                    interact_target_id(TargetCategory::Prop, index),
                    t,
                    origin + dir * t,
                    normal,
                );
                hit.damage_scale = 1.0;
                best = Some(hit);
            }
        }
        for (index, brush) in self.breakables.iter().enumerate() {
            if brush.broken {
                continue;
            }
            if let Some((t, normal)) = ray_obb(
                origin,
                dir,
                brush.center,
                brush.half_extents,
                brush.rotation,
                max_dist,
            ) && best.as_ref().is_none_or(|b| t < b.distance)
            {
                best = Some(TargetHit::new(
                    interact_target_id(TargetCategory::BreakableBrush, index),
                    t,
                    origin + dir * t,
                    normal,
                ));
            }
        }
        best
    }

    /// Center position for radial explosion distance tests.
    pub fn target_center(&self, id: TargetId) -> Option<Vec3> {
        let (category, index) = decode_interact_target(id)?;
        match category {
            TargetCategory::Prop => self.props.get(index).filter(|p| p.alive).map(|p| p.center),
            TargetCategory::BreakableBrush => self
                .breakables
                .get(index)
                .filter(|b| !b.broken)
                .map(|b| b.center),
        }
    }

    /// Live targets whose world AABB intersects the blast sphere.
    pub fn targets_in_radius(&self, center: Vec3, radius: f32) -> Vec<TargetId> {
        let radius = radius.max(0.0);
        let mut ids = Vec::new();
        for (index, prop) in self.props.iter().enumerate() {
            if !prop.alive {
                continue;
            }
            let (mins, maxs) = prop.world_aabb();
            if distance_sq_point_aabb(center, mins, maxs) <= radius * radius {
                ids.push(interact_target_id(TargetCategory::Prop, index));
            }
        }
        for (index, brush) in self.breakables.iter().enumerate() {
            if brush.broken {
                continue;
            }
            let (mins, maxs) = brush.world_aabb();
            if distance_sq_point_aabb(center, mins, maxs) <= radius * radius {
                ids.push(interact_target_id(TargetCategory::BreakableBrush, index));
            }
        }
        ids
    }

    /// Apply a weapon/explosion damage event to an interactable target.
    pub fn apply_target_damage(&mut self, event: &DamageEvent) -> DamageResult {
        let Some((category, index)) = decode_interact_target(event.target) else {
            return DamageResult::default();
        };
        match category {
            TargetCategory::Prop => self.damage_prop(index, event),
            TargetCategory::BreakableBrush => self.damage_brush(index, event),
        }
    }

    fn damage_prop(&mut self, index: usize, event: &DamageEvent) -> DamageResult {
        let Some(prop) = self.props.get(index) else {
            return DamageResult::default();
        };
        if !prop.alive {
            return DamageResult::default();
        }
        let damage = event.damage.max(0.0);
        // Impulse follows the shot direction only: no artificial upward pop.
        // Target a modest velocity change scaled by prop mass so heavy
        // barricades/barrels slide or tip naturally instead of launching into
        // the air, while light crates still visibly react.
        let mass = self.props[index].mass.max(1.0);
        let delta_v = ((damage * 1.6 + 2.0) * (mass / 20.0).powf(0.25)).clamp(0.0, 90.0);
        let impulse = event.direction.normalize_or_zero() * delta_v * mass;
        let center = self.props[index].center;
        let half = self.props[index].local_half();
        // Clamp the torque lever to the prop's own half extents (hit points
        // from raycasts can sit slightly outside the authored box).
        let lever = if event.position.is_finite() {
            ((event.position - center).clamp(-half, half)) * 0.6
        } else {
            Vec3::ZERO
        };
        self.apply_impulse(index, impulse, Some(center + lever));
        let Some(breakable) = self.props[index].breakable else {
            // Non-breakable props just get knocked around.
            return DamageResult {
                damage_dealt: 0.0,
                killed: false,
                remaining_health: None,
            };
        };
        let before = breakable.health;
        let was_burning = self.props[index].burning;
        // Any further positive damage while a barrel is already burning
        // detonates it directly instead of waiting for the fuse.
        let burning_direct = breakable.explosive && was_burning && damage > 0.0;
        let after = if burning_direct {
            0.0
        } else {
            (before - damage).max(0.0)
        };
        let entity = self.props[index].entity;
        let classname = self.props[index].classname.clone();
        if let Some(info) = self.props[index].breakable.as_mut() {
            info.health = after;
        }
        // Swap to shipped damaged stage models (e.g. wood_crate001a_damaged /
        // _damagedmax) on non-lethal damage, mirroring HL2's breakables.
        if after > 0.0 {
            let fraction = after / breakable.max_health.max(1.0);
            if let Some(stage) = damaged_stage_model(&self.props[index].model, fraction) {
                self.props[index].model = stage;
            }
        }
        self.events.push(InteractEvent::BreakableDamaged {
            entity,
            classname,
            damage: damage.min(before),
            health: after,
            brush: false,
        });
        if after <= 0.0 {
            self.break_prop(index);
            DamageResult {
                damage_dealt: damage.min(before),
                killed: true,
                remaining_health: Some(0.0),
            }
        } else {
            if breakable.explosive
                && !was_burning
                && after <= breakable.max_health.max(1.0) * (1.0 - EXPLOSIVE_IGNITE_DAMAGE_FRACTION)
            {
                self.ignite_explosive_prop(index);
            }
            DamageResult {
                damage_dealt: damage.min(before),
                killed: false,
                remaining_health: Some(after),
            }
        }
    }

    fn break_prop(&mut self, index: usize) {
        let (
            entity,
            classname,
            targetname,
            center,
            material,
            is_crate,
            explosive,
            loot,
            seed,
            model,
            rotation,
            origin_now,
        ) = {
            let prop = &mut self.props[index];
            if !prop.alive {
                return;
            }
            prop.alive = false;
            prop.burning = false;
            prop.burn_timer = 0.0;
            let info = prop.breakable.unwrap_or(BreakableInfo {
                health: 0.0,
                max_health: 0.0,
                material: 0,
                is_crate: false,
                explosive: false,
            });
            (
                prop.entity,
                prop.classname.clone(),
                prop.targetname.clone(),
                prop.center,
                info.material,
                info.is_crate,
                info.explosive,
                prop.loot,
                index as u32,
                prop.model.clone(),
                prop.rotation,
                prop.center - prop.rotation * prop.local_center(),
            )
        };
        self.props_broken += 1;
        if let Some(spec) = broken_model_spec(&model) {
            // Swap to shipped broken-model assets: real chunk debris plus a
            // temporary broken shell/remain where one ships.
            if let Some(replacement) = spec.replacement {
                self.remains.push(BrokenRemain {
                    model: replacement.to_string(),
                    position: origin_now,
                    rotation,
                    tracker: DespawnTracker::new(),
                });
            }
            self.spawn_chunk_debris(center, rotation, &spec, material, seed);
        } else {
            // Non-wooden shipped chunk sets (barrels, cardboard, furniture,
            // metal panels) or legacy placeholder cubes.
            self.spawn_broken_debris(&model, center, rotation, material, seed);
        }
        if let Some(loot) = loot {
            for (i, kind) in loot.resolve().into_iter().enumerate() {
                let offset =
                    Vec3::new(((i % 2) as f32 - 0.5) * 26.0, ((i / 2) as f32) * 22.0, 20.0);
                let yaw = ((seed * 53 + i as u32 * 71) % 360) as f32;
                self.spawn_pickup(kind, center + offset, [0.0, yaw, 0.0]);
            }
        }
        self.events.push(InteractEvent::BreakableBroken {
            entity,
            classname,
            targetname,
            position: center,
            brush: false,
            is_crate,
            explosive,
        });
        if explosive {
            self.events.push(InteractEvent::Explosion {
                position: center,
                radius: EXPLOSIVE_RADIUS,
                damage: EXPLOSIVE_DAMAGE,
                source: entity,
            });
        }
    }

    fn spawn_debris(&mut self, center: Vec3, material: u8, seed: u32) {
        let count = 7usize;
        for i in 0..count {
            let angle = (seed as f32 * 1.7 + i as f32 * 0.9).sin();
            let angle2 = (seed as f32 * 0.6 + i as f32 * 1.3).cos();
            let speed = 70.0 + (i as f32 * 19.0) % 150.0;
            let half = Vec3::new(
                3.5 + (i as f32 * 0.7).sin().abs() * 3.0,
                2.5 + (i as f32 * 1.1).cos().abs() * 2.0,
                2.0 + (i as f32 * 0.3).sin().abs() * 2.0,
            );
            let up = 90.0 + (i as f32 * 27.0) % 160.0;
            let max_life = DEBRIS_LIFETIME + (i as f32 * 0.17) % 1.0;
            self.debris.push(Debris {
                position: center + Vec3::new(angle * 8.0, angle2 * 8.0, 4.0),
                velocity: Vec3::new(angle * speed, angle2 * speed, up),
                rotation: Quat::from_euler(
                    glam::EulerRot::XYZ,
                    angle * 0.8,
                    angle2 * 0.8,
                    angle * 0.5,
                ),
                angular_velocity: Vec3::new(angle2 * 5.0, angle * 4.0, angle2 * 3.0),
                half_extents: half,
                life: max_life,
                max_life,
                material,
                model: None,
                local_center: Vec3::ZERO,
                tracker: DespawnTracker::new(),
            });
        }
    }

    /// Spawn real shipped broken-wood/crate chunk models for a destroyed
    /// breakable prop. Chunks keep the same deterministic physics as the
    /// legacy placeholder debris, but render with the real `.mdl` asset.
    fn spawn_chunk_debris(
        &mut self,
        center: Vec3,
        rotation: Quat,
        spec: &BrokenModelSpec,
        material: u8,
        seed: u32,
    ) {
        for i in 0..spec.chunk_count {
            let Some(chunk_model) = spec.chunk_model(seed, i) else {
                continue;
            };
            let (mins, maxs) = self
                .bounds
                .get(chunk_model)
                .copied()
                .unwrap_or((Vec3::splat(-6.0), Vec3::splat(6.0)));
            let local_center = (mins + maxs) * 0.5;
            let half = ((maxs - mins) * 0.5).abs().max(Vec3::splat(1.5));
            let angle = (seed as f32 * 1.7 + i as f32 * 1.9).sin();
            let angle2 = (seed as f32 * 0.6 + i as f32 * 1.3).cos();
            // Gentle scatter: chunks drop/tumble around the original prop
            // footprint rather than launching upwards.
            let speed = 26.0 + (i as f32 * 13.0) % 46.0;
            let up = 26.0 + (i as f32 * 17.0) % 48.0;
            let max_life = BROKEN_DEBRIS_LIFETIME + (i as f32 * 0.21) % 1.5;
            let layer = ((i % 3) as f32 - 1.0) * 5.0;
            let spread = 10.0 + (i as f32 % 4.0) * 4.0;
            let offset_local = Vec3::new(angle * spread, angle2 * spread, layer);
            let half = half.min(Vec3::splat(32.0));
            self.debris.push(Debris {
                position: center + rotation * offset_local,
                velocity: Vec3::new(angle * speed, angle2 * speed, up),
                rotation: rotation
                    * Quat::from_euler(glam::EulerRot::XYZ, angle * 0.7, angle2 * 0.7, angle * 0.4),
                angular_velocity: Vec3::new(angle2 * 3.0, angle * 2.5, angle2 * 2.0),
                half_extents: half,
                life: max_life,
                max_life,
                material,
                model: Some(chunk_model.to_string()),
                local_center,
                tracker: DespawnTracker::new(),
            });
        }
    }

    /// Spawn break debris for a destroyed breakable brush. Uses shipped gib
    /// models when the material has a mapped chunk pool (wood/metal) and
    /// falls back to placeholder cube debris (tinted by material) otherwise.
    fn spawn_brush_debris(&mut self, center: Vec3, seed: u32, material: u8) {
        let models = brush_debris_models(material);
        if models.is_empty() {
            self.spawn_debris(center, material, seed);
            return;
        }
        for i in 0..4usize {
            let Some(model) = models.get((seed as usize + i) % models.len()) else {
                continue;
            };
            let angle = (seed as f32 * 1.3 + i as f32 * 0.9).sin();
            let angle2 = (seed as f32 * 0.7 + i as f32 * 1.1).cos();
            let speed = 60.0 + (i as f32 * 17.0) % 100.0;
            let max_life = BROKEN_DEBRIS_LIFETIME + (i as f32 * 0.17) % 1.0;
            self.debris.push(Debris {
                position: center + Vec3::new(angle * 12.0, angle2 * 12.0, 0.0),
                velocity: Vec3::new(angle * speed, angle2 * speed, 80.0 + i as f32 * 20.0),
                rotation: Quat::from_euler(
                    glam::EulerRot::XYZ,
                    angle * 0.8,
                    angle2 * 0.8,
                    angle * 0.5,
                ),
                angular_velocity: Vec3::new(angle2 * 4.0, angle * 4.0, angle2 * 3.0),
                half_extents: Vec3::new(5.0, 2.5, 1.5),
                life: max_life,
                max_life,
                material,
                model: Some((*model).to_string()),
                local_center: Vec3::ZERO,
                tracker: DespawnTracker::new(),
            });
        }
    }
    /// Spawn real broken-model debris chunks for `model` (shipped chunk/gib
    /// MDLs), falling back to [`Self::spawn_debris`] unit cubes when no
    /// broken variants are mapped.
    fn spawn_broken_debris(
        &mut self,
        model: &str,
        center: Vec3,
        rotation: Quat,
        material: u8,
        seed: u32,
    ) {
        let models = broken_debris_models(model);
        if models.is_empty() {
            self.spawn_debris(center, material, seed);
            return;
        }
        let count = models.len();
        for (i, chunk_model) in models.into_iter().enumerate() {
            let (mins, maxs) = self
                .bounds
                .get(&chunk_model)
                .copied()
                .unwrap_or((Vec3::splat(-6.0), Vec3::splat(6.0)));
            let local_center = (mins + maxs) * 0.5;
            let half = ((maxs - mins) * 0.5).abs().max(Vec3::splat(1.5));
            let angle = (seed as f32 * 1.7 + i as f32 * 1.9).sin();
            let angle2 = (seed as f32 * 0.6 + i as f32 * 1.3).cos();
            // Gentle scatter: chunks drop/tumble around the original prop
            // footprint rather than launching upwards.
            let speed = 26.0 + (i as f32 * 13.0) % 46.0;
            let up = 26.0 + (i as f32 * 17.0) % 48.0;
            let max_life = BROKEN_DEBRIS_LIFETIME + (i as f32 * 0.21) % 1.5;
            let layer = ((i % 3) as f32 - 1.0) * 5.0;
            let spread = 10.0 + (i as f32 % 4.0) * 4.0;
            let offset_local = Vec3::new(angle * spread, angle2 * spread, layer);
            // Guard against over-large authored chunk bounds.
            let half = half.min(Vec3::splat(32.0));
            self.debris.push(Debris {
                position: center + rotation * offset_local,
                velocity: Vec3::new(angle * speed, angle2 * speed, up),
                rotation: rotation
                    * Quat::from_euler(glam::EulerRot::XYZ, angle * 0.7, angle2 * 0.7, angle * 0.4),
                angular_velocity: Vec3::new(angle2 * 3.0, angle * 2.5, angle2 * 2.0),
                half_extents: half,
                life: max_life,
                max_life,
                material,
                model: Some(chunk_model),
                local_center,
                tracker: DespawnTracker::new(),
            });
        }
        let _ = count;
    }

    fn damage_brush(&mut self, index: usize, event: &DamageEvent) -> DamageResult {
        let damage = event.damage.max(0.0);
        let (
            before,
            after,
            entity,
            classname,
            targetname,
            center,
            material,
            model_index,
            now_broken,
        ) = {
            let Some(brush) = self.breakables.get_mut(index) else {
                return DamageResult::default();
            };
            if brush.broken {
                return DamageResult::default();
            }
            let before = brush.health;
            let after = (before - damage).max(0.0);
            brush.health = after;
            let now_broken = after <= 0.0;
            if now_broken {
                brush.broken = true;
            }
            (
                before,
                after,
                brush.entity,
                brush.classname.clone(),
                brush.targetname.clone(),
                brush.center,
                brush.material,
                brush.model_index,
                now_broken,
            )
        };
        self.events.push(InteractEvent::BreakableDamaged {
            entity,
            classname: classname.clone(),
            damage: damage.min(before),
            health: after,
            brush: true,
        });
        if now_broken {
            self.brushes_broken += 1;
            if let Some(model_index) = model_index
                && self.broken_brush_models.insert(model_index)
            {
                self.pending_brush_breaks.push(model_index);
            }
            // Shatter into material-appropriate debris: real shipped wood
            // gibs for wooden planks/barricades, shipped metal chunks where
            // available, generic placeholder chunks otherwise.
            self.spawn_brush_debris(center, entity.0, material);
            self.events.push(InteractEvent::BreakableBroken {
                entity,
                classname,
                targetname,
                position: center,
                brush: true,
                is_crate: false,
                explosive: false,
            });
            DamageResult {
                damage_dealt: damage.min(before),
                killed: true,
                remaining_health: Some(0.0),
            }
        } else {
            DamageResult {
                damage_dealt: damage.min(before),
                killed: false,
                remaining_health: Some(after),
            }
        }
    }

    /// F4 debug dump lines for props, pickups, stations and breakables.
    pub fn dump_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        let summary = self.summary();
        lines.push(format!(
            "[gameplay] interactables: props={}/{} (breakable={}, broken={}, remains={}), pickups={} (collected={}), stations={} (depleted={}), breakable_brushes={} (broken={}), debris={}",
            summary.props_alive,
            summary.props_total,
            summary.props_breakable,
            summary.props_broken,
            summary.broken_remains,
            summary.pickups_alive,
            summary.pickups_collected,
            summary.stations,
            summary.stations_depleted,
            summary.breakable_brushes,
            summary.breakable_brushes_broken,
            summary.debris_alive,
        ));
        for remain in &self.remains {
            lines.push(format!(
                "[gameplay] broken-remain model={} pos=({:.1},{:.1},{:.1})",
                remain.model, remain.position.x, remain.position.y, remain.position.z,
            ));
        }
        for (index, prop) in self.props.iter().enumerate() {
            let origin = prop.render_transform().w_axis.truncate();
            let status = if !prop.alive {
                "broken".to_string()
            } else if prop.asleep {
                "asleep".to_string()
            } else if prop.on_ground {
                "ground".to_string()
            } else {
                "air".to_string()
            };
            let break_txt = prop
                .breakable
                .map(|b| format!(" hp={:.1}/{:.1}", b.health, b.max_health))
                .unwrap_or_default();
            lines.push(format!(
                "[gameplay] prop#{} {}[{}] model={} pos=({:.1},{:.1},{:.1}) vel=({:.1},{:.1},{:.1}) state={} mass={:.1}{}{}",
                index,
                if prop.targetname.is_empty() {
                    prop.classname.as_str()
                } else {
                    prop.targetname.as_str()
                },
                prop.classname,
                prop.model,
                origin.x,
                origin.y,
                origin.z,
                prop.velocity.x,
                prop.velocity.y,
                prop.velocity.z,
                status,
                prop.mass,
                break_txt,
                if prop.loot.is_some() { " loot" } else { "" },
            ));
        }
        for pickup in &self.pickups {
            if !pickup.alive {
                continue;
            }
            lines.push(format!(
                "[gameplay] pickup #{} {} at ({:.1},{:.1},{:.1}) model={}",
                pickup.id,
                pickup.kind.label(),
                pickup.origin.x,
                pickup.origin.y,
                pickup.origin.z,
                pickup.model,
            ));
        }
        for station in &self.stations {
            let supply = if station.max_supply >= 0.0 {
                format!("{:.0}/{:.0}", station.supply, station.max_supply)
            } else {
                "infinite".to_string()
            };
            lines.push(format!(
                "[gameplay] station {}[{}] at ({:.1},{:.1},{:.1}) supply={} uses={} model={}",
                if station.targetname.is_empty() {
                    station.classname.as_str()
                } else {
                    station.targetname.as_str()
                },
                station.classname,
                station.origin.x,
                station.origin.y,
                station.origin.z,
                supply,
                station.uses,
                station.model,
            ));
        }
        for (index, brush) in self.breakables.iter().enumerate() {
            lines.push(format!(
                "[gameplay] breakable#{} {}[{}] at ({:.1},{:.1},{:.1}) hp={:.1}/{:.1} material={} model={} broken={}",
                index,
                if brush.targetname.is_empty() {
                    brush.classname.as_str()
                } else {
                    brush.targetname.as_str()
                },
                brush.classname,
                brush.center.x,
                brush.center.y,
                brush.center.z,
                brush.health,
                brush.max_health,
                brush.material,
                brush
                    .model_index
                    .map(|m| format!("*{m}"))
                    .unwrap_or_else(|| "-".to_string()),
                brush.broken,
            ));
        }
        lines
    }
}

fn rotated_aabb_half(rotation: Mat3, half: Vec3) -> Vec3 {
    Vec3::new(
        rotation.x_axis.x.abs() * half.x
            + rotation.y_axis.x.abs() * half.y
            + rotation.z_axis.x.abs() * half.z,
        rotation.x_axis.y.abs() * half.x
            + rotation.y_axis.y.abs() * half.y
            + rotation.z_axis.y.abs() * half.z,
        rotation.x_axis.z.abs() * half.x
            + rotation.y_axis.z.abs() * half.y
            + rotation.z_axis.z.abs() * half.z,
    )
}

fn lookup_bounds(
    lookup: &dyn Fn(&str) -> Option<(Vec3, Vec3)>,
    model: &str,
) -> Option<(Vec3, Vec3)> {
    let (mins, maxs) = lookup(model)?;
    if !mins.is_finite() || !maxs.is_finite() {
        return None;
    }
    Some((mins.min(maxs), mins.max(maxs)))
}

/// Parse a brush entity's `model "*N"` key into the BSP model index.
fn brush_model_index(entity: &Entity) -> Option<u32> {
    let raw = entity
        .model
        .as_deref()
        .or_else(|| entity.key_str("model"))?;
    let digits = raw.trim().strip_prefix('*')?.trim();
    let index = digits.parse::<u32>().ok()?;
    (index > 0).then_some(index)
}

fn normalized_model(entity: &Entity) -> Option<String> {
    let model = entity
        .key_str("model")?
        .trim()
        .replace('\\', "/")
        .to_ascii_lowercase();
    if !model.ends_with(".mdl") || model.starts_with('*') {
        return None;
    }
    Some(model)
}

fn prop_mass(bounds: (Vec3, Vec3)) -> f32 {
    let size = (bounds.1 - bounds.0).abs();
    ((size.x * size.y * size.z) / 1200.0).clamp(1.0, 150.0)
}

fn is_wooden_crate_model(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    lower.contains("wood_crate") || lower.contains("wooden_crate")
}

/// Heuristic local bounds when the real MDL is unavailable.
pub fn heuristic_prop_bounds(model: &str) -> (Vec3, Vec3) {
    let lower = model.to_ascii_lowercase();
    let half_xy_z = if lower.contains("wood_crate001") || lower.contains("wood_crate002") {
        (22.0, 44.0)
    } else if lower.contains("item_item_crate") || lower.contains("plasticcrate") {
        (16.0, 32.0)
    } else if lower.contains("oildrum") || lower.contains("barrel") || lower.contains("trashbin") {
        (15.0, 48.0)
    } else if lower.contains("wood_board") || lower.contains("dockplank") {
        (28.0, 10.0)
    } else if lower.contains("wood_pallet") {
        (30.0, 12.0)
    } else if lower.contains("cardboard_box") {
        (13.0, 24.0)
    } else if lower.contains("tire") {
        (17.0, 18.0)
    } else if lower.contains("fence") || lower.contains("gate") || lower.contains("door") {
        (40.0, 64.0)
    } else if lower.contains("table") || lower.contains("desk") {
        (40.0, 32.0)
    } else {
        (16.0, 32.0)
    };
    let (radius, height) = half_xy_z;
    (
        Vec3::new(-radius, -radius, 0.0),
        Vec3::new(radius, radius, height),
    )
}

fn material_for_model(model: &str, key: Option<u8>) -> u8 {
    if let Some(m) = key {
        return m;
    }
    let lower = model.to_ascii_lowercase();
    if lower.contains("wood")
        || lower.contains("crate")
        || lower.contains("pallet")
        || lower.contains("plank")
        || lower.contains("board")
    {
        1
    } else if lower.contains("metal") || lower.contains("oildrum") || lower.contains("barrel") {
        2
    } else {
        0
    }
}

/// Slab ray-vs-OBB test. Returns nearest hit distance and outward world normal.
fn ray_obb(
    origin: Vec3,
    dir: Vec3,
    center: Vec3,
    half: Vec3,
    rotation: Mat3,
    max_dist: f32,
) -> Option<(f32, Vec3)> {
    let inv = rotation.transpose();
    let local_origin = inv * (origin - center);
    let local_dir = inv * dir;
    let mut t_min = 0.0f32;
    let mut t_max = max_dist;
    let mut hit_axis = 0usize;
    let mut hit_sign = 0.0f32;
    for axis in 0..3 {
        let o = local_origin[axis];
        let d = local_dir[axis];
        let h = half[axis].max(1e-4);
        if d.abs() < 1e-8 {
            if o < -h || o > h {
                return None;
            }
            continue;
        }
        let mut t1 = (-h - o) / d;
        let mut t2 = (h - o) / d;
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
    let mut local_normal = Vec3::ZERO;
    local_normal[hit_axis] = hit_sign;
    let normal = (rotation * local_normal).normalize_or_zero();
    Some((t_min, normal))
}

fn distance_sq_point_aabb(point: Vec3, mins: Vec3, maxs: Vec3) -> f32 {
    let clamped = point.clamp(mins, maxs);
    (point - clamped).length_squared()
}

/// Shipped metal chunk `.mdl` paths for destroyed metal breakable brushes.
pub const BRUSH_METAL_DEBRIS_MODELS: &[&str] = &[
    "models/props_debris/metal_panelchunk01a.mdl",
    "models/props_debris/metal_panelchunk01b.mdl",
    "models/props_debris/metal_panelchunk01d.mdl",
    "models/props_debris/metal_panelchunk01e.mdl",
];

/// Shipped concrete chunk `.mdl` paths for destroyed concrete breakable
/// brushes (`func_breakable` material `4`).
pub const BRUSH_CONCRETE_DEBRIS_MODELS: &[&str] = &[
    "models/props_debris/concrete_chunk01a.mdl",
    "models/props_debris/concrete_chunk02a.mdl",
];

/// Shipped debris models for a destroyed breakable brush of `material`
/// (`1` = wood, `2` = metal, `4` = concrete; glass/flesh/other materials
/// return empty so callers use the placeholder debris cube). Kept public so
/// preload lists and spawn logic share one mapping.
pub fn brush_debris_models(material: u8) -> &'static [&'static str] {
    match material {
        1 => WOOD_GIB_MODELS,
        2 => BRUSH_METAL_DEBRIS_MODELS,
        4 => BRUSH_CONCRETE_DEBRIS_MODELS,
        _ => &[],
    }
}

/// Unique sorted `.mdl` paths (plus [`DEBRIS_MODEL`]) needed to render and
/// simulate the interactables in `entities`. Used by the app to preload
/// dynamic models before constructing [`InteractWorld`].
/// Shipped broken/chunk `.mdl` paths that replace `model` when a breakable
/// prop is destroyed (crate chunks, pallet chunks, oildrum chunks, cardboard
/// gibs, furniture chunks and generic broken wood chunks/splinters for
/// barricades). Empty when no shipped broken variants are known: callers fall
/// back to the placeholder cube debris.
pub fn broken_debris_models(model: &str) -> Vec<String> {
    let lower = model.trim().replace('\\', "/").to_ascii_lowercase();
    let from = |prefix: &str, names: &[&str]| -> Vec<String> {
        names
            .iter()
            .map(|name| format!("{prefix}{name}.mdl"))
            .collect()
    };
    if lower.contains("wood_crate001a") {
        return from(
            "models/props_junk/wood_crate001a_",
            &[
                "chunk01", "chunk02", "chunk03", "chunk04", "chunk05", "chunk06", "chunk07",
                "chunk09",
            ],
        );
    }
    if lower.contains("wood_pallet001a") {
        return from(
            "models/props_junk/wood_pallet001a_",
            &[
                "chunka", "chunka1", "chunka3", "chunka4", "chunkb2", "chunkb3", "shard01",
            ],
        );
    }
    if lower.contains("item_item_crate") {
        return from(
            "models/items/item_item_crate_",
            &[
                "chunk01", "chunk02", "chunk05", "chunk06", "chunk07", "chunk08", "chunk09",
            ],
        );
    }
    if lower.contains("oildrum") || lower.contains("barrel") {
        return from(
            "models/props_c17/oildrumchunk",
            &["01a", "01b", "01c", "01d", "01e"],
        );
    }
    if lower.contains("cardboard_box") {
        let gib = if lower.contains("001") {
            "models/props_junk/cardboard_box001a_gib01.mdl"
        } else if lower.contains("002") {
            "models/props_junk/cardboard_box002a_gib01.mdl"
        } else if lower.contains("003b") {
            "models/props_junk/cardboard_box003b_gib01.mdl"
        } else if lower.contains("003") {
            "models/props_junk/cardboard_box003a_gib01.mdl"
        } else {
            "models/props_junk/cardboard_box004a_gib01.mdl"
        };
        return vec![gib.to_string(); 3];
    }
    if lower.contains("furniturechair001a") {
        return from(
            "models/props_c17/furniturechair001a_",
            &["chunk01", "chunk02", "chunk03"],
        );
    }
    if lower.contains("furnituredrawer001a") {
        return from(
            "models/props_c17/furnituredrawer001a_",
            &[
                "chunk01", "chunk02", "chunk03", "chunk04", "chunk05", "chunk06", "shard01",
            ],
        );
    }
    if lower.contains("metal_panel01") || lower.contains("metal_panel02") {
        let prefix = if lower.contains("metal_panel01") {
            "models/props_debris/metal_panelchunk01"
        } else {
            "models/props_debris/metal_panelchunk02"
        };
        if lower.contains("metal_panel01") {
            return from(prefix, &["a", "b", "d", "e", "f", "g"]);
        }
        return from(prefix, &["d", "e"]);
    }
    if lower.contains("wood_board")
        || lower.contains("wood_crate002")
        || lower.contains("wood_")
        || lower.contains("wooden_crate")
        || lower.contains("pallet")
        || lower.contains("dockplank")
    {
        // Shipped generic broken wood chunks and splinters (barricades,
        // crates without dedicated chunk sets, planks, pallets).
        return [
            "models/props_debris/wood_chunk01a.mdl",
            "models/props_debris/wood_chunk01b.mdl",
            "models/props_debris/wood_chunk02a.mdl",
            "models/props_debris/wood_chunk02c.mdl",
            "models/props_debris/wood_chunk03a.mdl",
            "models/props_debris/wood_chunk03d.mdl",
            "models/props_debris/wood_splinters01a.mdl",
            "models/props_debris/wood_splinters01c.mdl",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
    }
    Vec::new()
}

/// Shipped damaged-stage model for a still-alive breakable prop when its
/// health fraction drops (HL2's `wood_crate001a_damaged` / `_damagedmax`).
pub fn damaged_stage_model(model: &str, health_fraction: f32) -> Option<String> {
    let lower = model.trim().replace('\\', "/").to_ascii_lowercase();
    if lower.ends_with("wood_crate001a.mdl") {
        if health_fraction <= 0.34 {
            Some("models/props_junk/wood_crate001a_damagedmax.mdl".to_string())
        } else if health_fraction <= 0.67 {
            Some("models/props_junk/wood_crate001a_damaged.mdl".to_string())
        } else {
            None
        }
    } else if lower.ends_with("wood_crate001a_damaged.mdl") && health_fraction <= 0.5 {
        Some("models/props_junk/wood_crate001a_damagedmax.mdl".to_string())
    } else {
        None
    }
}

/// Whether a `prop_physics` entity is explosive via model name or map keys
/// (`ExplodeRadius` / `ExplodeDamage`).
pub fn prop_is_explosive(entity: &Entity, model: &str) -> bool {
    model.to_ascii_lowercase().contains("explosive")
        || entity
            .key_f32("ExplodeRadius")
            .is_some_and(|v| v.is_finite() && v > 0.0)
        || entity
            .key_f32("ExplodeDamage")
            .is_some_and(|v| v.is_finite() && v > 0.0)
}

/// High-speed physical impact predicate for explosive barrel detonation:
/// both minimum speed and momentum (`speed * mass`) must be met.
pub fn explosive_impact_detonates(speed: f32, mass: f32) -> bool {
    speed.is_finite()
        && mass.is_finite()
        && speed >= EXPLOSIVE_IMPACT_MIN_SPEED
        && speed * mass >= EXPLOSIVE_IMPACT_MIN_MOMENTUM
}

/// Whether a prop-entity can break in this slice (has health, or uses a
/// crate/barricade/explosive model that breaks with map defaults).
fn prop_is_breakable(entity: &Entity, model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    entity.key_f32("health").is_some_and(|h| h > 0.0)
        || is_wooden_crate_model(model)
        || lower.contains("wood_board")
        || lower.contains("wood_pallet")
        || prop_is_explosive(entity, model)
}

/// Insert the shipped broken/damaged model variants for a breakable prop.
fn insert_broken_variants(set: &mut HashSet<String>, model: &str) {
    for broken in broken_debris_models(model) {
        set.insert(broken);
    }
    let lower = model.to_ascii_lowercase();
    if lower.contains("wood_crate001a") {
        set.insert("models/props_junk/wood_crate001a_damaged.mdl".to_string());
        set.insert("models/props_junk/wood_crate001a_damagedmax.mdl".to_string());
    }
}

pub fn required_models(entities: &EntitySystem) -> Vec<String> {
    let mut set: HashSet<String> = HashSet::new();
    set.insert(DEBRIS_MODEL.to_string());
    fn insert_broken_models(set: &mut HashSet<String>, model: &str) {
        if let Some(spec) = broken_model_spec(model) {
            for path in spec.required_models() {
                set.insert(path.to_string());
            }
        }
    }
    for entity in entities.entities() {
        let class = entity.classname.as_str();
        if class == "prop_physics" || class == "prop_physics_multiplayer" {
            if let Some(model) = normalized_model(entity) {
                if prop_is_breakable(entity, &model) {
                    insert_broken_variants(&mut set, &model);
                }
                insert_broken_models(&mut set, &model);
                set.insert(model);
            }
        } else if class == "item_item_crate" {
            let model = entity
                .key_str("model")
                .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                .filter(|m| m.ends_with(".mdl"))
                .unwrap_or_else(|| "models/items/item_item_crate.mdl".to_string());
            insert_broken_variants(&mut set, &model);
            insert_broken_models(&mut set, &model);
            set.insert(model);
            let loot = LootSpec::from_keys(entity.key_str("ItemClass"), 1);
            for kind in loot.resolve() {
                set.insert(kind.model().to_string());
            }
        } else if let Some(kind) = StationKind::from_classname(class) {
            let model = if kind == StationKind::AmmoCrate {
                let key = entity.key_i64("AmmoType").unwrap_or(1);
                entity
                    .key_str("model")
                    .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                    .filter(|m| m.ends_with(".mdl"))
                    .unwrap_or_else(|| ammo_crate_profile(key).2.to_string())
            } else {
                entity
                    .key_str("model")
                    .map(|m| m.trim().replace('\\', "/").to_ascii_lowercase())
                    .filter(|m| m.ends_with(".mdl"))
                    .unwrap_or_else(|| kind.default_model().to_string())
            };
            set.insert(model);
        } else if class != "item_dynamic_resupply"
            && let Some(kind) = PickupKind::from_classname(class)
        {
            set.insert(kind.model().to_string());
        } else if class == "func_breakable" || class == "func_breakable_surf" {
            let material = entity.key_i64("material").unwrap_or(0) as u8;
            for path in brush_debris_models(material) {
                set.insert((*path).to_string());
            }
        }
    }
    let mut models: Vec<String> = set.into_iter().collect();
    models.sort();
    models
}

#[cfg(test)]
mod tests;
