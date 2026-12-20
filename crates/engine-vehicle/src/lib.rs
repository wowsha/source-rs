#![forbid(unsafe_code)]
//! Deterministic surface-vehicle simulation for Source 1 / HL2 maps.
//!
//! Scope of this slice (P5):
//! - spawns `prop_vehicle_jeep` and `prop_vehicle_airboat` map entities from
//!   their `origin` / `angles` / `model` / `vehiclescript` / health keys;
//! - fixed-step chassis state (position, velocity, yaw, ground normal,
//!   water depth, health, boost meter, driver seat);
//! - throttle / reverse / steering / braking / handbrake / jeep boost;
//! - gravity, slope tangent handling, terrain following and collision
//!   response through `engine_world::CollisionWorld` hull sweeps;
//! - airboat buoyancy, water drag, water thrust and land/water transitions
//!   using a triangulated [`WaterField`];
//! - enter/exit seat state and damage/destruction.
//!
//! The simulation is headless and deterministic: callers drive it with a
//! fixed timestep (the app uses 1/120 s) and no RNG or wall-clock input is
//! consulted. Tuning is feel-based rather than Havok-exact (documented in
//! `docs/VEHICLES.md`).
//!
//! Conventions: Hammer units, Z-up, +X forward at yaw 0, Source yaw degrees
//! (positive turns left/CCW from above). `Vehicle::position` is the feet /
//! model origin at the bottom-centre of the collision hull; the hull occupies
//! `position + config.hull.mins .. position + config.hull.maxs`.

use std::collections::HashMap;
use std::f32::consts::PI;

use engine_core::collision::{Hull, Trace};
use engine_core::ids::EntityId;
use engine_entities::{Entity, EntitySystem};
use engine_world::CollisionWorld;
use glam::{Mat4, Vec2, Vec3, Vec3Swizzles};

/// Source `sv_gravity` value used by the vehicle integrator.
pub const GRAVITY: f32 = 600.0;
/// Maximum accepted simulation step (seconds); larger dt is clamped.
pub const MAX_VEHICLE_DT: f32 = 0.05;
/// Walkable slope threshold (minimum ground normal Z = cos(~60 deg)).
pub const MIN_GROUND_NORMAL_Z: f32 = 0.5;
/// Maximum downward snap distance (u) when staying glued to a slope.
const GROUND_SNAP_DISTANCE: f32 = 18.0;
/// Probe distance used when checking whether the hull rests on ground.
const GROUND_PROBE_DISTANCE: f32 = 8.0;
/// Distance from the vehicle hull at which a player may enter (u).
pub const ENTER_RANGE: f32 = 170.0;
/// Maximum solver slide iterations for vehicle collision response.
const MAX_SLIDE_BUMPS: usize = 4;
/// Collision impact speed (u/s) above which an event is emitted.
const IMPACT_EVENT_MIN_SPEED: f32 = 90.0;
/// Collision impact speed (u/s) above which the vehicle takes damage.
const IMPACT_DAMAGE_MIN_SPEED: f32 = 300.0;
/// Damage per excess u/s of impact speed.
const IMPACT_DAMAGE_PER_SPEED: f32 = 0.12;
/// Default jeep health.
pub const JEEP_HEALTH: f32 = 750.0;
/// Default airboat health.
pub const AIRBOAT_HEALTH: f32 = 500.0;
/// Jeep boost meter drain / recharge defaults.
pub const BOOST_DRAIN_PER_SEC: f32 = 0.5;
pub const BOOST_RECHARGE_PER_SEC: f32 = 0.22;
pub const BOOST_MIN_METER: f32 = 0.15;
/// Minimum relative closing speed (u/s) along the contact normal before a
/// dynamic obstacle collision emits an event and transfers momentum.
const DYNAMIC_MIN_CLOSING_SPEED: f32 = 2.0;
/// Restitution used for dynamic obstacle impacts (fully inelastic push).
const DYNAMIC_RESTITUTION: f32 = 0.0;
/// Relative closing speed (u/s) above which dynamic impacts can hurt the
/// vehicle. Much higher than prop damage thresholds because props/NPCs are
/// soft compared with static world geometry.
const DYNAMIC_DAMAGE_MIN_SPEED: f32 = 350.0;
/// Vehicle damage per excess u/s of dynamic impact speed, scaled by the
/// obstacle/vehicle mass ratio.
const DYNAMIC_DAMAGE_PER_SPEED: f32 = 0.08;
/// Minimum seconds between repeated dynamic impact processing for one NPC.
const NPC_HIT_COOLDOWN: f32 = 0.5;
/// Bound on remembered dynamic obstacle hit cooldowns per vehicle.
const MAX_DYNAMIC_COOLDOWNS: usize = 64;
/// Maximum total solver iterations (static slide bumps + dynamic passes).
const MAX_TOTAL_SLIDE_ITERATIONS: usize = 12;

/// Vehicle entity classes handled by this slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VehicleKind {
    Jeep,
    Airboat,
}

impl VehicleKind {
    pub fn from_classname(classname: &str) -> Option<Self> {
        match classname.trim().to_ascii_lowercase().as_str() {
            "prop_vehicle_jeep" => Some(Self::Jeep),
            "prop_vehicle_airboat" => Some(Self::Airboat),
            _ => None,
        }
    }

    pub fn classname(self) -> &'static str {
        match self {
            Self::Jeep => "prop_vehicle_jeep",
            Self::Airboat => "prop_vehicle_airboat",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Jeep => "jeep",
            Self::Airboat => "airboat",
        }
    }

    pub fn default_model(self) -> &'static str {
        match self {
            Self::Jeep => "models/buggy.mdl",
            Self::Airboat => "models/airboat.mdl",
        }
    }
}

/// Per-kind tuning and collision hull.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleConfig {
    /// Feet-origin collision hull relative to `Vehicle::position`.
    pub hull: Hull,
    /// Driver eye position in vehicle-local model axes (+X forward, +Y left).
    pub eye_offset: Vec3,
    pub max_forward_speed: f32,
    pub max_reverse_speed: f32,
    pub acceleration: f32,
    pub reverse_acceleration: f32,
    pub brake_decel: f32,
    pub handbrake_decel: f32,
    /// Coasting deceleration along the ground (u/s^2).
    pub rolling_drag: f32,
    /// Lateral grip damping (1/s) on land; lower = more slide.
    pub lateral_grip: f32,
    pub max_turn_rate_deg: f32,
    pub boost_accel_mult: f32,
    pub boost_speed_mult: f32,
    pub boost_drain_per_sec: f32,
    pub boost_recharge_per_sec: f32,
    pub boost_min_meter: f32,
    // Airboat water tuning (ignored by the jeep).
    pub water_max_forward_speed: f32,
    pub water_acceleration: f32,
    pub water_reverse_acceleration: f32,
    /// Linear horizontal drag (1/s) while under water thrust.
    pub water_drag: f32,
    /// Linear horizontal drag (1/s) while coasting on water.
    pub water_idle_drag: f32,
    pub water_lateral_grip: f32,
    /// Submerged hull depth at buoyancy equilibrium (u).
    pub water_draft: f32,
    pub water_vertical_drag: f32,
    pub water_buoyancy_scale: f32,
    pub max_health: f32,
    /// Effective vehicle mass used for dynamic obstacle momentum exchange
    /// (physics props / NPCs).
    pub mass: f32,
}

impl VehicleConfig {
    pub fn for_kind(kind: VehicleKind) -> Self {
        match kind {
            VehicleKind::Jeep => Self {
                hull: Hull {
                    mins: Vec3::new(-52.0, -34.0, 0.0),
                    maxs: Vec3::new(52.0, 34.0, 58.0),
                },
                eye_offset: Vec3::new(-4.0, 10.0, 54.0),
                max_forward_speed: 900.0,
                max_reverse_speed: 300.0,
                acceleration: 520.0,
                reverse_acceleration: 380.0,
                brake_decel: 1000.0,
                handbrake_decel: 1500.0,
                rolling_drag: 160.0,
                lateral_grip: 8.0,
                max_turn_rate_deg: 95.0,
                boost_accel_mult: 1.9,
                boost_speed_mult: 1.3,
                boost_drain_per_sec: BOOST_DRAIN_PER_SEC,
                boost_recharge_per_sec: BOOST_RECHARGE_PER_SEC,
                boost_min_meter: BOOST_MIN_METER,
                water_max_forward_speed: 0.0,
                water_acceleration: 0.0,
                water_reverse_acceleration: 0.0,
                water_drag: 0.0,
                water_idle_drag: 0.0,
                water_lateral_grip: 0.0,
                water_draft: 0.0,
                water_vertical_drag: 0.0,
                water_buoyancy_scale: 0.0,
                max_health: JEEP_HEALTH,
                mass: 900.0,
            },
            VehicleKind::Airboat => Self {
                hull: Hull {
                    mins: Vec3::new(-60.0, -36.0, 0.0),
                    maxs: Vec3::new(60.0, 36.0, 52.0),
                },
                eye_offset: Vec3::new(-10.0, 0.0, 60.0),
                max_forward_speed: 520.0,
                max_reverse_speed: 260.0,
                acceleration: 360.0,
                reverse_acceleration: 300.0,
                brake_decel: 900.0,
                handbrake_decel: 1300.0,
                rolling_drag: 170.0,
                lateral_grip: 5.0,
                max_turn_rate_deg: 85.0,
                boost_accel_mult: 1.0,
                boost_speed_mult: 1.0,
                boost_drain_per_sec: 1.0,
                boost_recharge_per_sec: 1.0,
                boost_min_meter: 1.0,
                water_max_forward_speed: 760.0,
                water_acceleration: 700.0,
                water_reverse_acceleration: 450.0,
                water_drag: 0.35,
                water_idle_drag: 1.1,
                water_lateral_grip: 1.8,
                water_draft: 14.0,
                water_vertical_drag: 4.5,
                water_buoyancy_scale: 1.0,
                max_health: AIRBOAT_HEALTH,
                mass: 650.0,
            },
        }
    }
}

/// Per-step driving intent. `throttle` is +forward / -reverse (S brakes then
/// reverses when already rolling forward), `steer` is +left / -right.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VehicleInput {
    pub throttle: f32,
    pub steer: f32,
    pub brake: bool,
    pub handbrake: bool,
    pub boost: bool,
}

impl VehicleInput {
    fn sanitized(self) -> Self {
        let clean = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        Self {
            throttle: clean(self.throttle),
            steer: clean(self.steer),
            brake: self.brake,
            handbrake: self.handbrake,
            boost: self.boost,
        }
    }
}

/// Dynamic obstacle kind for vehicle collision response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DynamicObstacleKind {
    /// A dynamic physics prop (`prop_physics` / breakable crate).
    Prop,
    /// A living NPC hull/proxy (kinematic).
    Npc,
}

/// One caller-owned dynamic obstacle returned by [`DynamicObstacleQuery`].
/// All coordinates are world-space Hammer units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicObstacle {
    /// Caller-defined opaque id (unique per `kind`, e.g. prop index / NPC id).
    pub id: u64,
    pub kind: DynamicObstacleKind,
    /// World-space AABB minimum corner.
    pub mins: Vec3,
    /// World-space AABB maximum corner.
    pub maxs: Vec3,
    /// Current obstacle velocity (used for relative closing speed).
    pub velocity: Vec3,
    /// Obstacle mass for momentum exchange; non-finite/non-positive values
    /// fall back to a safe default (80).
    pub mass: f32,
}

/// Query implemented by the host (app bridge) to expose dynamic prop/NPC
/// obstacles around a vehicle during a step.
pub trait DynamicObstacleQuery {
    /// Append every dynamic obstacle whose AABB overlaps `[mins, maxs]`.
    /// Order does not matter: the vehicle solver sorts by `(kind, id)`.
    fn obstacles_in_aabb(&self, mins: Vec3, maxs: Vec3, out: &mut Vec<DynamicObstacle>);
}

/// Query implementation used when no dynamic obstacle source is attached.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoDynamicObstacles;

impl DynamicObstacleQuery for NoDynamicObstacles {
    fn obstacles_in_aabb(&self, _mins: Vec3, _maxs: Vec3, _out: &mut Vec<DynamicObstacle>) {}
}

/// Events emitted by vehicle simulation / seat changes.
#[derive(Debug, Clone, PartialEq)]
pub enum VehicleEvent {
    Entered {
        vehicle: usize,
        driver: u32,
    },
    Exited {
        vehicle: usize,
        driver: u32,
        position: Vec3,
    },
    Impact {
        vehicle: usize,
        speed: f32,
        position: Vec3,
        normal: Vec3,
    },
    /// The vehicle hit a dynamic prop/NPC obstacle. The host should apply
    /// `impulse` to the obstacle body at `position` (or damage/knock an NPC)
    /// through its existing physics/interact/NPC paths.
    DynamicImpact {
        vehicle: usize,
        obstacle: u64,
        kind: DynamicObstacleKind,
        /// Closing speed along `normal` (u/s, positive).
        speed: f32,
        /// Contact point on the obstacle surface.
        position: Vec3,
        /// Contact normal pointing from the obstacle toward the vehicle.
        normal: Vec3,
        /// World-space impulse to apply to the obstacle body.
        impulse: Vec3,
    },
    Damaged {
        vehicle: usize,
        amount: f32,
        health: f32,
    },
    Destroyed {
        vehicle: usize,
    },
    BoostStarted {
        vehicle: usize,
    },
    BoostStopped {
        vehicle: usize,
    },
    EnteredWater {
        vehicle: usize,
    },
    LeftWater {
        vehicle: usize,
    },
}

/// Enter/exit failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum VehicleError {
    #[error("vehicle index out of range")]
    NotFound,
    #[error("vehicle already has a driver")]
    Occupied,
    #[error("vehicle is locked")]
    Locked,
    #[error("vehicle is destroyed")]
    Destroyed,
}

/// Result of leaving a seat.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleExit {
    pub vehicle: usize,
    pub driver: u32,
    /// Candidate feet positions beside the vehicle (left, right); the host
    /// picks the first collision-free one.
    pub candidates: [Vec3; 2],
}

/// A water surface source queried by airboat buoyancy.
pub trait WaterQuery {
    /// Water surface height (world Z) at `point`'s XY, choosing the surface
    /// nearest to `point.z`; `None` when no water covers that XY.
    fn water_height(&self, point: Vec3) -> Option<f32>;
}

/// Empty water query (all land).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoWater;

impl WaterQuery for NoWater {
    fn water_height(&self, _point: Vec3) -> Option<f32> {
        None
    }
}

/// XY cell size (Hammer units) of the water triangle lookup grid.
const WATER_GRID_CELL: f32 = 256.0;

#[derive(Debug, Clone, Copy)]
struct WaterTri {
    a: Vec3,
    b: Vec3,
    c: Vec3,
    normal: Vec3,
    d: f32,
    mins: Vec2,
    maxs: Vec2,
}

/// Triangulated horizontal-ish water surfaces with an XY spatial grid.
#[derive(Debug, Clone, Default)]
pub struct WaterField {
    tris: Vec<WaterTri>,
    grid: HashMap<(i32, i32), Vec<u32>>,
}

fn water_cell(v: f32) -> i32 {
    (v / WATER_GRID_CELL).floor() as i32
}

fn water_cell_range(mins: Vec2, maxs: Vec2) -> ((i32, i32), (i32, i32)) {
    (
        (water_cell(mins.x), water_cell(mins.y)),
        (water_cell(maxs.x), water_cell(maxs.y)),
    )
}

impl WaterField {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Add one water triangle; vertical/degenerate/non-finite triangles are
    /// skipped. Returns true when the triangle was stored.
    pub fn add_triangle(&mut self, a: Vec3, b: Vec3, c: Vec3) -> bool {
        if !a.is_finite() || !b.is_finite() || !c.is_finite() {
            return false;
        }
        let winding = (b - a).cross(c - a);
        let len = winding.length();
        if !len.is_finite() || len < 1e-9 {
            return false;
        }
        let mut normal = winding / len;
        if normal.z.abs() < 1e-4 {
            return false; // vertical water wall: not a buoyancy surface
        }
        if normal.z < 0.0 {
            normal = -normal;
        }
        let mins = Vec2::new(a.x.min(b.x).min(c.x), a.y.min(b.y).min(c.y));
        let maxs = Vec2::new(a.x.max(b.x).max(c.x), a.y.max(b.y).max(c.y));
        let d = normal.dot(a);
        let index = self.tris.len() as u32;
        self.tris.push(WaterTri {
            a,
            b,
            c,
            normal,
            d,
            mins,
            maxs,
        });
        let ((x0, y0), (x1, y1)) = water_cell_range(mins, maxs);
        let nx = i64::from(x1) - i64::from(x0) + 1;
        let ny = i64::from(y1) - i64::from(y0) + 1;
        if nx > 0 && ny > 0 && nx.saturating_mul(ny) <= 16_384 {
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    self.grid.entry((cx, cy)).or_default().push(index);
                }
            }
        }
        true
    }

    /// Add every triangle from a mesh (e.g. a water `MeshChunk`); returns the
    /// number of triangles accepted.
    pub fn add_water_mesh(&mut self, positions: &[[f32; 3]], indices: &[u32]) -> usize {
        let mut added = 0usize;
        for tri in indices.chunks_exact(3) {
            let mut verts = [Vec3::ZERO; 3];
            let mut valid = true;
            for (slot, &index) in verts.iter_mut().zip(tri) {
                let Some(pos) = positions.get(index as usize) else {
                    valid = false;
                    break;
                };
                let v = Vec3::from_array(*pos);
                if !v.is_finite() {
                    valid = false;
                    break;
                }
                *slot = v;
            }
            if valid && self.add_triangle(verts[0], verts[1], verts[2]) {
                added += 1;
            }
        }
        added
    }

    fn candidates(&self, x: f32, y: f32) -> &[u32] {
        self.grid
            .get(&(water_cell(x), water_cell(y)))
            .map_or(&[], Vec::as_slice)
    }
}

impl WaterQuery for WaterField {
    fn water_height(&self, point: Vec3) -> Option<f32> {
        if !point.is_finite() || self.tris.is_empty() {
            return None;
        }
        let p = Vec2::new(point.x, point.y);
        let mut best: Option<(f32, u32, f32)> = None; // (abs dz, index, height)
        for &index in self.candidates(point.x, point.y) {
            let Some(tri) = self.tris.get(index as usize) else {
                continue;
            };
            if point.x < tri.mins.x - 1e-3
                || point.x > tri.maxs.x + 1e-3
                || point.y < tri.mins.y - 1e-3
                || point.y > tri.maxs.y + 1e-3
            {
                continue;
            }
            let a = Vec2::new(tri.a.x, tri.a.y);
            let b = Vec2::new(tri.b.x, tri.b.y);
            let c = Vec2::new(tri.c.x, tri.c.y);
            if !point_in_triangle_xy(p, a, b, c) {
                continue;
            }
            let z = (tri.d - tri.normal.x * point.x - tri.normal.y * point.y) / tri.normal.z;
            if !z.is_finite() {
                continue;
            }
            let candidate = ((z - point.z).abs(), index, z);
            let better = match best {
                None => true,
                Some((best_dz, best_index, _)) => {
                    candidate.0 < best_dz || (candidate.0 == best_dz && index < best_index)
                }
            };
            if better {
                best = Some(candidate);
            }
        }
        best.map(|(_, _, z)| z)
    }
}

fn point_in_triangle_xy(p: Vec2, a: Vec2, b: Vec2, c: Vec2) -> bool {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let den = v0.x * v1.y - v1.x * v0.y;
    if den.abs() < 1e-9 {
        return false;
    }
    let v = (v2.x * v1.y - v1.x * v2.y) / den;
    let w = (v0.x * v2.y - v2.x * v0.y) / den;
    let u = 1.0 - v - w;
    u >= -1e-4 && v >= -1e-4 && w >= -1e-4
}

/// One simulated vehicle chassis.
#[derive(Debug, Clone)]
pub struct Vehicle {
    pub entity: Option<EntityId>,
    pub kind: VehicleKind,
    pub targetname: String,
    pub model: String,
    pub vehicle_script: String,
    pub config: VehicleConfig,
    /// Feet/model origin at the hull bottom-centre.
    pub position: Vec3,
    pub velocity: Vec3,
    /// Source yaw in degrees (0 = +X, positive turns left/CCW).
    pub yaw_deg: f32,
    /// Steering yaw rate from the last step (deg/s, diagnostics).
    pub yaw_rate_deg: f32,
    /// Ground/contact normal (`+Z` when airborne or floating).
    pub ground_normal: Vec3,
    pub on_ground: bool,
    pub in_water: bool,
    /// Water surface height minus hull bottom (0 when out of water).
    pub water_depth: f32,
    pub health: f32,
    pub max_health: f32,
    pub destroyed: bool,
    pub locked: bool,
    /// Occupied driver seat id.
    pub driver: Option<u32>,
    /// Jeep boost meter in `0..=1`.
    pub boost: f32,
    pub boosting: bool,
    pub last_impact_speed: f32,
    pub distance_travelled: f32,
    /// Last step's horizontal longitudinal acceleration (u/s², +forward).
    pub longitudinal_accel: f32,
    /// Last step's horizontal lateral acceleration (u/s², +left).
    pub lateral_accel: f32,
    /// Visual suspension pitch in degrees (positive = nose down).
    pub suspension_pitch_deg: f32,
    /// Visual suspension roll in degrees (positive = right side down).
    pub suspension_roll_deg: f32,
    /// Visual suspension/hover heave offset along the hull up axis (u).
    pub suspension_heave: f32,
    /// Accumulated visual wheel spin (degrees, diagnostics).
    pub wheel_spin_deg: f32,
    /// Number of dynamic prop/NPC impacts registered this map.
    pub dynamic_hits: u32,
    /// Deterministic visual time accumulator (airboat bob / road rumble).
    visual_time: f32,
    pitch_vel: f32,
    roll_vel: f32,
    heave_vel: f32,
    hit_cooldowns: Vec<DynamicHitCooldown>,
}

#[derive(Debug, Clone, Copy)]
struct DynamicHitCooldown {
    kind: DynamicObstacleKind,
    id: u64,
    remaining: f32,
}

impl Vehicle {
    pub fn new(kind: VehicleKind, position: Vec3, yaw_deg: f32) -> Self {
        let config = VehicleConfig::for_kind(kind);
        let max_health = config.max_health;
        Self {
            entity: None,
            kind,
            targetname: String::new(),
            model: kind.default_model().to_string(),
            vehicle_script: String::new(),
            config,
            position: if position.is_finite() {
                position
            } else {
                Vec3::ZERO
            },
            velocity: Vec3::ZERO,
            yaw_deg: if yaw_deg.is_finite() {
                wrap_degrees(yaw_deg)
            } else {
                0.0
            },
            yaw_rate_deg: 0.0,
            ground_normal: Vec3::Z,
            on_ground: false,
            in_water: false,
            water_depth: 0.0,
            health: max_health,
            max_health,
            destroyed: false,
            locked: false,
            driver: None,
            boost: 1.0,
            boosting: false,
            last_impact_speed: 0.0,
            distance_travelled: 0.0,
            longitudinal_accel: 0.0,
            lateral_accel: 0.0,
            suspension_pitch_deg: 0.0,
            suspension_roll_deg: 0.0,
            suspension_heave: 0.0,
            wheel_spin_deg: 0.0,
            dynamic_hits: 0,
            visual_time: 0.0,
            pitch_vel: 0.0,
            roll_vel: 0.0,
            heave_vel: 0.0,
            hit_cooldowns: Vec::new(),
        }
    }

    /// Build a vehicle from a `prop_vehicle_jeep` / `prop_vehicle_airboat`
    /// map entity; returns `None` for other classes.
    pub fn from_entity(entity: &Entity) -> Option<Self> {
        let kind = VehicleKind::from_classname(&entity.classname)?;
        let mut vehicle = Self::new(kind, entity.world_origin, entity.angles[1]);
        vehicle.entity = Some(entity.id);
        vehicle.targetname = entity.targetname.trim().to_string();
        if let Some(model) = entity.key_str("model") {
            let model = model.trim().replace('\\', "/");
            if !model.is_empty() {
                vehicle.model = model;
            }
        }
        if let Some(script) = entity.key_str("vehiclescript") {
            vehicle.vehicle_script = script.trim().replace('\\', "/");
        }
        // `prop_vehicle_jeep` is also used for non-drivable Combine APCs in
        // shipped maps (`models/combine_apc.mdl` / `apc_*.txt`); this slice
        // only simulates the player jeep and airboat.
        let model_lower = vehicle.model.to_ascii_lowercase();
        let script_lower = vehicle.vehicle_script.to_ascii_lowercase();
        if model_lower.contains("apc")
            || script_lower.contains("apc")
            || model_lower.contains("crane")
        {
            return None;
        }
        if let Some(health) = entity.key_f32("health")
            && health.is_finite()
            && health > 0.0
        {
            vehicle.max_health = health;
            vehicle.health = health;
        }
        if let Some(locked) = entity.key_i64("VehicleLocked") {
            vehicle.locked = locked != 0;
        }
        Some(vehicle)
    }

    pub fn forward_2d(&self) -> Vec3 {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        Vec3::new(cy, sy, 0.0)
    }

    pub fn left_2d(&self) -> Vec3 {
        let (sy, cy) = self.yaw_deg.to_radians().sin_cos();
        Vec3::new(-sy, cy, 0.0)
    }

    pub fn forward_speed(&self) -> f32 {
        self.velocity.dot(self.forward_2d())
    }

    pub fn speed_2d(&self) -> f32 {
        self.velocity.xy().length()
    }

    pub fn hull(&self) -> Hull {
        self.config.hull
    }

    pub fn is_occupied(&self) -> bool {
        self.driver.is_some()
    }

    pub fn can_enter(&self) -> bool {
        !self.destroyed && !self.locked && self.driver.is_none()
    }

    /// Local-to-world orientation matrix (model +X forward, +Y left, +Z up)
    /// aligned to the current ground normal (or +Z when airborne/water).
    pub fn orientation(&self) -> glam::Mat3 {
        let normal = if self.ground_normal.is_finite() && self.ground_normal.length_squared() > 0.25
        {
            self.ground_normal.normalize()
        } else {
            Vec3::Z
        };
        let fwd0 = self.forward_2d();
        let fwd = (fwd0 - normal * fwd0.dot(normal)).normalize_or_zero();
        let fwd = if fwd.length_squared() > 0.5 {
            fwd
        } else {
            fwd0
        };
        let left = normal.cross(fwd).normalize_or_zero();
        let left = if left.length_squared() > 0.5 {
            left
        } else {
            self.left_2d()
        };
        glam::Mat3::from_cols(fwd, left, normal)
    }

    /// Render/model transform: logical ground-aligned orientation plus the
    /// deterministic suspension pitch/roll/heave visual offsets (or airboat
    /// hover bob/tilt). The collision hull and player/camera sync use the
    /// logical `position` / `orientation` and are unaffected.
    pub fn render_transform(&self) -> Mat4 {
        let orientation = self.orientation();
        let roll = self.suspension_roll_deg.to_radians();
        let pitch = self.suspension_pitch_deg.to_radians();
        // Pitch around local +Y (left): positive pitches +X nose-down.
        // Roll around local +X (forward): positive raises +Y (left), i.e.
        // leans right / outward in a left turn.
        let local = glam::Mat3::from_rotation_x(roll) * glam::Mat3::from_rotation_y(pitch);
        let mut mat = Mat4::from_mat3(orientation * local);
        let heave = if self.suspension_heave.is_finite() {
            self.suspension_heave.clamp(-12.0, 12.0)
        } else {
            0.0
        };
        mat.w_axis = (self.position + orientation * Vec3::Z * heave).extend(1.0);
        mat
    }

    pub fn driver_eye(&self) -> Vec3 {
        self.position + self.orientation() * self.config.eye_offset
    }

    /// Candidate exit positions beside the vehicle: left first, then right.
    pub fn exit_candidates(&self) -> [Vec3; 2] {
        let half_y = self
            .config
            .hull
            .mins
            .y
            .min(self.config.hull.maxs.y)
            .abs()
            .max(self.config.hull.mins.y.max(self.config.hull.maxs.y).abs());
        let lateral = self.left_2d() * (half_y + 34.0);
        [self.position + lateral, self.position - lateral]
    }

    /// Apply direct damage (clamped to remaining health). Returns applied.
    pub fn apply_damage(&mut self, amount: f32) -> f32 {
        if !amount.is_finite() || amount <= 0.0 || self.destroyed {
            return 0.0;
        }
        let applied = amount.min(self.health);
        self.health = (self.health - applied).max(0.0);
        if self.health <= 0.0 {
            self.health = 0.0;
            self.destroyed = true;
            self.boosting = false;
            self.boost = 0.0;
        }
        applied
    }

    /// Advance one fixed simulation step (no dynamic obstacles). Returns
    /// events for the host.
    pub fn step(
        &mut self,
        vehicle_index: usize,
        input: VehicleInput,
        dt: f32,
        world: &CollisionWorld,
        water: &dyn WaterQuery,
    ) -> Vec<VehicleEvent> {
        self.step_with_obstacles(vehicle_index, input, dt, world, water, &NoDynamicObstacles)
    }

    /// Advance one fixed simulation step with dynamic prop/NPC obstacles
    /// supplied by `obstacle_query`. Returns events for the host.
    pub fn step_with_obstacles(
        &mut self,
        vehicle_index: usize,
        input: VehicleInput,
        dt: f32,
        world: &CollisionWorld,
        water: &dyn WaterQuery,
        obstacle_query: &dyn DynamicObstacleQuery,
    ) -> Vec<VehicleEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        let dt = dt.min(MAX_VEHICLE_DT);
        if !self.position.is_finite() || !self.velocity.is_finite() || !self.yaw_deg.is_finite() {
            self.position = sanitize_vec(self.position);
            self.velocity = Vec3::ZERO;
            self.yaw_deg = if self.yaw_deg.is_finite() {
                wrap_degrees(self.yaw_deg)
            } else {
                0.0
            };
        }
        // Sanitize deterministic visual state once, then tick per-obstacle
        // NPC hit cooldowns.
        if !self.visual_time.is_finite() {
            self.visual_time = 0.0;
        }
        for field in [
            &mut self.longitudinal_accel,
            &mut self.lateral_accel,
            &mut self.suspension_pitch_deg,
            &mut self.suspension_roll_deg,
            &mut self.suspension_heave,
            &mut self.wheel_spin_deg,
            &mut self.pitch_vel,
            &mut self.roll_vel,
            &mut self.heave_vel,
        ] {
            if !field.is_finite() {
                *field = 0.0;
            }
        }
        for cooldown in &mut self.hit_cooldowns {
            cooldown.remaining -= dt;
        }
        self.hit_cooldowns.retain(|c| c.remaining > 0.0);
        let was_on_ground = self.on_ground;
        let input = input.sanitized();
        let destructive = self.destroyed;
        let throttle = if destructive { 0.0 } else { input.throttle };
        let steer = if destructive { 0.0 } else { input.steer };
        let brake = destructive || input.brake;
        let handbrake = destructive || input.handbrake;
        let was_in_water = self.in_water;
        let was_boosting = self.boosting;
        let start_position = self.position;
        let start_velocity = self.velocity;

        // --- water sample (airboat only) -------------------------------
        let surface = if self.kind == VehicleKind::Airboat {
            water.water_height(self.position)
        } else {
            None
        };
        let water_sub = surface.map(|s| s - self.position.z);
        let in_water =
            self.kind == VehicleKind::Airboat && water_sub.is_some_and(|depth| depth > 1.0);
        let on_water = self.kind == VehicleKind::Airboat && in_water;

        // --- ground probe at start ------------------------------------
        let start_probe_distance = if on_water {
            2.0
        } else if self.on_ground {
            GROUND_SNAP_DISTANCE
        } else {
            GROUND_PROBE_DISTANCE
        };
        let start_probe = ground_probe(world, self.hull(), self.position, start_probe_distance);
        let on_ground = start_probe.is_some();
        let mut ground_normal = start_probe
            .map(|t| normalized_normal(t.normal))
            .unwrap_or(Vec3::Z);
        if on_water && !on_ground {
            ground_normal = Vec3::Z;
        }

        // --- steering --------------------------------------------------
        let fwd0 = self.forward_2d();
        let forward_speed0 = self.velocity.dot(fwd0);
        let speed0 = self.velocity.xy().length();
        let can_steer = on_ground || on_water;
        let turn_rate = if can_steer && speed0 > 5.0 && steer.abs() > 1e-4 {
            let max_medium_speed = if on_water {
                self.config.water_max_forward_speed
            } else {
                self.config.max_forward_speed
            }
            .max(1.0);
            let low_speed = (speed0 / 180.0).clamp(0.0, 1.0);
            let high_speed = 1.0 - 0.35 * (speed0 / max_medium_speed).clamp(0.0, 1.0);
            let direction = if forward_speed0 < -5.0 { -1.0 } else { 1.0 };
            steer * self.config.max_turn_rate_deg * low_speed * high_speed * direction
        } else {
            0.0
        };
        self.yaw_rate_deg = turn_rate;
        self.yaw_deg = wrap_degrees(self.yaw_deg + turn_rate * dt);
        let fwd = self.forward_2d();
        let left = self.left_2d();

        // --- boost -----------------------------------------------------
        let can_boost = self.kind == VehicleKind::Jeep
            && !destructive
            && input.boost
            && throttle > 0.05
            && !brake
            && !handbrake
            && forward_speed0 >= -5.0;
        let mut boosting = was_boosting && !destructive;
        if can_boost {
            if !boosting && self.boost > self.config.boost_min_meter {
                boosting = true;
            }
            if boosting {
                self.boost = (self.boost - self.config.boost_drain_per_sec * dt).max(0.0);
                if self.boost <= 0.0 {
                    boosting = false;
                }
            }
        } else {
            boosting = false;
        }
        if !boosting && !destructive {
            self.boost = (self.boost + self.config.boost_recharge_per_sec * dt).min(1.0);
        }
        self.boosting = boosting;
        if boosting != was_boosting {
            events.push(if boosting {
                VehicleEvent::BoostStarted {
                    vehicle: vehicle_index,
                }
            } else {
                VehicleEvent::BoostStopped {
                    vehicle: vehicle_index,
                }
            });
        }

        // --- forces ----------------------------------------------------
        let mut vel = self.velocity;
        let mut vertical_accel = 0.0;
        if on_water {
            // Airboat: horizontal thrust/drag + buoyancy.
            let surface_z = surface.unwrap_or(self.position.z);
            let sub = surface_z - self.position.z;
            let draft = self.config.water_draft.max(1.0);
            let ratio = (sub / draft).clamp(0.0, 4.0);
            let buoyancy = GRAVITY * (ratio - 1.0) * self.config.water_buoyancy_scale;
            vertical_accel += buoyancy - vel.z * self.config.water_vertical_drag;

            let v_t = Vec3::new(vel.x, vel.y, 0.0);
            let mut v_fwd = v_t.dot(fwd);
            let mut v_left = v_t.dot(left);
            let max_fwd = self.config.water_max_forward_speed;
            let max_rev = self.config.max_reverse_speed;
            if throttle.abs() > 1e-3 {
                if throttle > 0.0 {
                    if v_fwd < max_fwd {
                        v_fwd =
                            (v_fwd + self.config.water_acceleration * throttle * dt).min(max_fwd);
                    }
                } else if v_fwd > 15.0 {
                    v_fwd = (v_fwd - self.config.brake_decel * -throttle * dt).max(0.0);
                } else if v_fwd > -max_rev {
                    v_fwd = (v_fwd + self.config.water_reverse_acceleration * throttle * dt)
                        .max(-max_rev);
                }
            }
            if brake {
                let decel = if handbrake {
                    self.config.handbrake_decel
                } else {
                    self.config.brake_decel
                };
                v_fwd = apply_decel(v_fwd, decel * dt);
            }
            if handbrake {
                v_fwd = apply_decel(v_fwd, self.config.handbrake_decel * dt);
            }
            let drag = if throttle.abs() < 0.05 {
                self.config.water_idle_drag
            } else {
                self.config.water_drag
            };
            let drag_factor = (-drag * dt).exp();
            v_fwd *= drag_factor;
            let grip = self.config.water_lateral_grip * if handbrake { 0.4 } else { 1.0 };
            v_left *= (-grip * dt).exp();
            let horizontal = fwd * v_fwd + left * v_left;
            vel.x = horizontal.x;
            vel.y = horizontal.y;
        } else if on_ground {
            // Land: work in the ground tangent plane.
            let n = normalized_normal(ground_normal);
            let fwd_t = (fwd - n * fwd.dot(n)).normalize_or_zero();
            let fwd_t = if fwd_t.length_squared() > 0.5 {
                fwd_t
            } else {
                fwd
            };
            let left_t = n.cross(fwd_t).normalize_or_zero();
            let left_t = if left_t.length_squared() > 0.5 {
                left_t
            } else {
                left
            };
            let v_t = vel - n * vel.dot(n);
            let mut v_fwd = v_t.dot(fwd_t);
            let mut v_left = v_t.dot(left_t);
            let max_rev = self.config.max_reverse_speed;
            let (max_fwd, accel) = if boosting {
                (
                    self.config.max_forward_speed * self.config.boost_speed_mult,
                    self.config.acceleration * self.config.boost_accel_mult,
                )
            } else {
                (self.config.max_forward_speed, self.config.acceleration)
            };
            if throttle.abs() > 1e-3 {
                if throttle > 0.0 {
                    if v_fwd < max_fwd {
                        v_fwd = (v_fwd + accel * throttle * dt).min(max_fwd);
                    }
                } else if v_fwd > 15.0 {
                    v_fwd = (v_fwd - self.config.brake_decel * -throttle * dt).max(0.0);
                } else if v_fwd > -max_rev {
                    v_fwd =
                        (v_fwd + self.config.reverse_acceleration * throttle * dt).max(-max_rev);
                }
            } else if !brake && !handbrake {
                v_fwd = apply_decel(v_fwd, self.config.rolling_drag * dt);
            }
            if brake {
                let decel = if handbrake {
                    self.config.handbrake_decel
                } else {
                    self.config.brake_decel
                };
                v_fwd = apply_decel(v_fwd, decel * dt);
            }
            if handbrake {
                v_fwd = apply_decel(v_fwd, self.config.handbrake_decel * dt);
            }
            let grip = self.config.lateral_grip * if handbrake { 0.35 } else { 1.0 };
            v_left *= (-grip * dt).exp();
            // Gravity component along the slope.
            let g = Vec3::new(0.0, 0.0, -GRAVITY);
            let g_t = g - n * g.dot(n);
            v_fwd += g_t.dot(fwd_t) * dt;
            v_left += g_t.dot(left_t) * dt;
            v_fwd = v_fwd.clamp(-max_rev, max_fwd);
            let horizontal = fwd_t * v_fwd + left_t * v_left;
            vel = horizontal;
            ground_normal = n;
        } else {
            // Airborne: plain gravity, no ground forces.
            vertical_accel -= GRAVITY;
            ground_normal = Vec3::Z;
        }
        if on_water {
            ground_normal = Vec3::Z;
        }
        vel.z += vertical_accel * dt;
        vel = sanitize_vec(vel);
        // Clamp overall velocity to a safe ceiling.
        const MAX_VEHICLE_SPEED: f32 = 2400.0;
        let speed = vel.length();
        if speed > MAX_VEHICLE_SPEED {
            vel *= MAX_VEHICLE_SPEED / speed;
        }

        // --- move + collide -------------------------------------------
        let hull = self.hull();
        let hull_mins = hull.mins.min(hull.maxs);
        let hull_maxs = hull.mins.max(hull.maxs);
        let end_guess = self.position + vel * dt;
        let bounds_pad = Vec3::splat(8.0);
        let query_mins = (self.position + hull_mins).min(end_guess + hull_mins) - bounds_pad;
        let query_maxs = (self.position + hull_maxs).max(end_guess + hull_maxs) + bounds_pad;
        let mut obstacles = Vec::new();
        obstacle_query.obstacles_in_aabb(query_mins, query_maxs, &mut obstacles);
        sanitize_obstacles(&mut obstacles, query_mins, query_maxs);
        let skip: Vec<bool> = obstacles
            .iter()
            .map(|obstacle| {
                obstacle.kind == DynamicObstacleKind::Npc
                    && self.hit_cooldowns.iter().any(|cooldown| {
                        cooldown.kind == obstacle.kind && cooldown.id == obstacle.id
                    })
            })
            .collect();
        let slide = move_slide_with_obstacles(
            world,
            hull,
            self.config.mass.max(1.0),
            self.position,
            vel,
            dt,
            &obstacles,
            &skip,
        );
        let mut position = slide.position;
        let mut velocity = slide.velocity;

        // Impact damage / events for non-floor static contacts.
        if let Some((impact_speed, impact_normal)) = slide.wall_impact
            && impact_speed >= IMPACT_EVENT_MIN_SPEED
        {
            self.last_impact_speed = impact_speed;
            events.push(VehicleEvent::Impact {
                vehicle: vehicle_index,
                speed: impact_speed,
                position,
                normal: impact_normal,
            });
            if impact_speed > IMPACT_DAMAGE_MIN_SPEED {
                let damage = (impact_speed - IMPACT_DAMAGE_MIN_SPEED) * IMPACT_DAMAGE_PER_SPEED;
                self.apply_damage_events(vehicle_index, damage, &mut events);
            }
        }

        // Dynamic prop/NPC impacts: momentum exchange already damped the
        // vehicle velocity; emit host events, remember NPC cooldowns and
        // apply soft-obstacle damage for severe heavy impacts.
        for contact in &slide.dynamic_contacts {
            let Some(obstacle) = obstacles.get(contact.index) else {
                continue;
            };
            self.last_impact_speed = self.last_impact_speed.max(contact.speed);
            self.dynamic_hits = self.dynamic_hits.saturating_add(1);
            events.push(VehicleEvent::DynamicImpact {
                vehicle: vehicle_index,
                obstacle: obstacle.id,
                kind: obstacle.kind,
                speed: contact.speed,
                position: contact.position,
                normal: contact.normal,
                impulse: contact.impulse,
            });
            if obstacle.kind == DynamicObstacleKind::Npc {
                add_dynamic_cooldown(
                    &mut self.hit_cooldowns,
                    obstacle.kind,
                    obstacle.id,
                    NPC_HIT_COOLDOWN,
                );
            }
            if contact.speed > DYNAMIC_DAMAGE_MIN_SPEED {
                let obstacle_mass = if obstacle.mass.is_finite() && obstacle.mass > 0.0 {
                    obstacle.mass
                } else {
                    80.0
                };
                let mass_ratio = obstacle_mass / (obstacle_mass + self.config.mass.max(1.0));
                let damage = (contact.speed - DYNAMIC_DAMAGE_MIN_SPEED)
                    * DYNAMIC_DAMAGE_PER_SPEED
                    * mass_ratio;
                self.apply_damage_events(vehicle_index, damage, &mut events);
            }
        }

        // --- post-move ground / water resolution ----------------------
        // A buoyant airboat that is rising off the floor must not be snapped
        // back down by the terrain probe.
        let buoyancy_lifting = on_water
            && surface.is_some_and(|s| s - self.position.z > self.config.water_draft)
            && velocity.z > 0.0;
        let probe_distance = if on_water {
            2.0
        } else if on_ground {
            GROUND_SNAP_DISTANCE
        } else {
            GROUND_PROBE_DISTANCE
        };
        let end_probe = if buoyancy_lifting {
            None
        } else {
            ground_probe(world, hull, position, probe_distance)
        };
        let mut still_on_ground = false;
        if let Some(trace) = end_probe {
            position = trace.end;
            ground_normal = normalized_normal(trace.normal);
            still_on_ground = true;
        } else if let Some(normal) = slide.floor_normal {
            let n = normalized_normal(normal);
            if n.z >= MIN_GROUND_NORMAL_Z {
                ground_normal = n;
                still_on_ground = true;
            }
        }

        // Terrain heightfield safety net (displacement cliff edges): only
        // lift a descending/nearly-level hull that slipped a small distance
        // below a surface. Large upward deltas are overhead geometry (bridge
        // decks, ceilings), not the ground under the vehicle.
        if velocity.z <= 0.0
            && let Some(h) = world.terrain_height_at(position.x, position.y)
            && h.is_finite()
            && position.z < h - 0.05
            && h - position.z < 24.0
        {
            position.z = h;
            velocity.z = 0.0;
            still_on_ground = true;
            ground_normal = Vec3::Z;
        }

        // Never accept an embedded end position (e.g. a solver slip into a
        // thin wall): restore the start and kill velocity.
        let embedded_end = world.trace_hull(hull, position, position).startsolid;
        if embedded_end {
            position = start_position;
            velocity = Vec3::ZERO;
            still_on_ground = false;
            ground_normal = Vec3::Z;
        }

        // Recompute water state after the move.
        let end_surface = if self.kind == VehicleKind::Airboat {
            water.water_height(position)
        } else {
            None
        };
        let end_depth = end_surface.map(|s| (s - position.z).max(0.0));
        let now_in_water =
            self.kind == VehicleKind::Airboat && end_surface.is_some_and(|s| s > position.z + 1.0);

        self.on_ground = still_on_ground;
        if !self.on_ground || now_in_water {
            ground_normal = Vec3::Z;
        }
        self.ground_normal = if ground_normal.is_finite() {
            ground_normal
        } else {
            Vec3::Z
        };
        // On land the velocity stays tangent to the ground; remove residual
        // normal component from vertical integration/snap.
        if self.on_ground && !now_in_water {
            let n = normalized_normal(self.ground_normal);
            let vn = velocity.dot(n);
            if vn < 0.0 {
                velocity -= n * vn;
            }
        }
        self.in_water = now_in_water;
        self.water_depth = if now_in_water {
            end_depth.unwrap_or(0.0)
        } else {
            0.0
        };
        self.position = sanitize_vec(position);
        self.velocity = sanitize_vec(velocity);
        let moved = (self.position - start_position).xy().length();
        if moved.is_finite() {
            self.distance_travelled += moved;
        }
        self.update_visual_state(dt, start_velocity, was_on_ground);
        if self.in_water != was_in_water {
            events.push(if self.in_water {
                VehicleEvent::EnteredWater {
                    vehicle: vehicle_index,
                }
            } else {
                VehicleEvent::LeftWater {
                    vehicle: vehicle_index,
                }
            });
        }
        events
    }

    fn apply_damage_events(
        &mut self,
        vehicle_index: usize,
        damage: f32,
        events: &mut Vec<VehicleEvent>,
    ) {
        if !damage.is_finite() || damage <= 0.0 || self.destroyed {
            return;
        }
        let was_destroyed = self.destroyed;
        let applied = self.apply_damage(damage);
        if applied > 0.0 {
            events.push(VehicleEvent::Damaged {
                vehicle: vehicle_index,
                amount: applied,
                health: self.health,
            });
            if self.destroyed && !was_destroyed {
                events.push(VehicleEvent::Destroyed {
                    vehicle: vehicle_index,
                });
            }
        }
    }

    /// Update deterministic visual suspension/hover state from the step's
    /// velocity change (acceleration), landing transitions and water state.
    fn update_visual_state(&mut self, dt: f32, start_velocity: Vec3, was_on_ground: bool) {
        let fwd = self.forward_2d();
        let left = self.left_2d();
        let mut accel = (self.velocity - start_velocity) / dt;
        if !accel.is_finite() {
            accel = Vec3::ZERO;
        }
        accel.x = accel.x.clamp(-2000.0, 2000.0);
        accel.y = accel.y.clamp(-2000.0, 2000.0);
        let longitudinal = accel.dot(fwd).clamp(-1600.0, 1600.0);
        let lateral = accel.dot(left).clamp(-1600.0, 1600.0);
        self.longitudinal_accel = if longitudinal.is_finite() {
            longitudinal
        } else {
            0.0
        };
        self.lateral_accel = if lateral.is_finite() { lateral } else { 0.0 };

        self.visual_time = (self.visual_time + dt).rem_euclid(3600.0);
        if !self.visual_time.is_finite() {
            self.visual_time = 0.0;
        }
        let forward_speed = self.forward_speed();
        let speed_norm =
            (forward_speed.abs() / self.config.max_forward_speed.max(1.0)).clamp(0.0, 1.5);

        let (pitch_gain, roll_gain, max_pitch, max_roll, stiffness, damping) = match self.kind {
            VehicleKind::Jeep => (0.0065, 0.0055, 7.0, 9.0, 150.0, 20.0),
            VehicleKind::Airboat => (0.0045, 0.0040, 5.0, 7.0, 70.0, 11.0),
        };
        let mut target_pitch = (-longitudinal * pitch_gain).clamp(-max_pitch, max_pitch);
        let mut target_roll = (lateral * roll_gain).clamp(-max_roll, max_roll);
        let mut target_heave = 0.0;
        match self.kind {
            VehicleKind::Jeep => {
                if self.on_ground && !self.in_water {
                    target_heave += (self.visual_time * 11.0).sin() * 0.18 * speed_norm;
                }
            }
            VehicleKind::Airboat => {
                if self.in_water {
                    // Hover bob/tilt on water: gentle deterministic wave motion.
                    target_heave += (self.visual_time * 2.2).sin() * 1.9
                        + (self.visual_time * 3.7 + 0.7).sin() * 0.55;
                    target_pitch += (self.visual_time * 1.7 + 0.4).sin() * 1.1;
                    target_roll += (self.visual_time * 1.3).sin() * 1.7;
                } else if self.on_ground {
                    target_heave += (self.visual_time * 9.0).sin() * 0.22 * speed_norm;
                }
            }
        }
        if !was_on_ground && (self.on_ground || self.in_water) {
            let vertical_hit = start_velocity.z.min(0.0);
            if vertical_hit.is_finite() {
                self.heave_vel += vertical_hit.clamp(-600.0, 0.0) * 0.018;
            }
        }
        let mut pitch = sanitize_clamped(self.suspension_pitch_deg, 12.6);
        let mut roll = sanitize_clamped(self.suspension_roll_deg, 14.0);
        let mut heave = sanitize_clamped(self.suspension_heave, 10.0);
        let mut pitch_vel = sanitize_clamped(self.pitch_vel, 240.0);
        let mut roll_vel = sanitize_clamped(self.roll_vel, 240.0);
        let mut heave_vel = sanitize_clamped(self.heave_vel, 240.0);
        spring_step(
            &mut pitch,
            &mut pitch_vel,
            target_pitch,
            stiffness,
            damping,
            dt,
        );
        spring_step(
            &mut roll,
            &mut roll_vel,
            target_roll,
            stiffness,
            damping,
            dt,
        );
        spring_step(
            &mut heave,
            &mut heave_vel,
            target_heave,
            stiffness * 0.7,
            damping * 0.8,
            dt,
        );
        self.suspension_pitch_deg = pitch.clamp(-12.0, 12.0);
        self.suspension_roll_deg = roll.clamp(-14.0, 14.0);
        self.suspension_heave = heave.clamp(-10.0, 10.0);
        self.pitch_vel = pitch_vel.clamp(-240.0, 240.0);
        self.roll_vel = roll_vel.clamp(-240.0, 240.0);
        self.heave_vel = heave_vel.clamp(-240.0, 240.0);
        let spin = forward_speed / 16.0 * dt.to_degrees();
        if spin.is_finite() {
            self.wheel_spin_deg = (self.wheel_spin_deg + spin).rem_euclid(360.0);
        }
    }
}

fn sanitize_clamped(value: f32, limit: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-limit, limit)
    } else {
        0.0
    }
}

fn spring_step(
    current: &mut f32,
    velocity: &mut f32,
    target: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
) {
    if !target.is_finite() {
        return;
    }
    let accel = (target - *current) * stiffness - *velocity * damping;
    *velocity = (*velocity + accel * dt).clamp(-240.0, 240.0);
    if !(*velocity).is_finite() {
        *velocity = 0.0;
    }
    *current += *velocity * dt;
    if !(*current).is_finite() {
        *current = 0.0;
    }
}

fn sanitize_vec(v: Vec3) -> Vec3 {
    Vec3::new(
        if v.x.is_finite() { v.x } else { 0.0 },
        if v.y.is_finite() { v.y } else { 0.0 },
        if v.z.is_finite() { v.z } else { 0.0 },
    )
}

fn wrap_degrees(mut deg: f32) -> f32 {
    deg = deg.rem_euclid(360.0);
    if deg > 180.0 {
        deg -= 360.0;
    }
    deg
}

fn normalized_normal(n: Vec3) -> Vec3 {
    if n.is_finite() && n.length_squared() > 1e-8 {
        let unit = n.normalize();
        if unit.z >= 0.0 { unit } else { -unit }
    } else {
        Vec3::Z
    }
}

fn apply_decel(value: f32, amount: f32) -> f32 {
    if value > 0.0 {
        (value - amount).max(0.0)
    } else if value < 0.0 {
        (value + amount).min(0.0)
    } else {
        0.0
    }
}

fn ground_probe(
    world: &CollisionWorld,
    hull: Hull,
    position: Vec3,
    distance: f32,
) -> Option<Trace> {
    if distance <= 0.0 {
        return None;
    }
    let trace = world.trace_hull(hull, position, position - Vec3::Z * distance);
    if trace.startsolid || trace.allsolid || trace.fraction >= 1.0 {
        return None;
    }
    let n = trace.normal;
    if !n.is_finite() || n.z < MIN_GROUND_NORMAL_Z {
        return None;
    }
    Some(trace)
}

fn clip_velocity(v: Vec3, normal: Vec3) -> Vec3 {
    let len2 = normal.length_squared();
    if len2 < 1e-12 || !len2.is_finite() {
        return v;
    }
    let n = normal / len2.sqrt();
    let backoff = v.dot(n);
    let mut out = v - n * backoff;
    let adjust = out.dot(n);
    if adjust < 0.0 {
        out -= n * adjust;
    }
    out
}

struct DynamicContact {
    index: usize,
    speed: f32,
    normal: Vec3,
    position: Vec3,
    impulse: Vec3,
}

struct SlideResult {
    position: Vec3,
    velocity: Vec3,
    floor_normal: Option<Vec3>,
    wall_impact: Option<(f32, Vec3)>,
    dynamic_contacts: Vec<DynamicContact>,
}

fn aabb_overlap(mins_a: Vec3, maxs_a: Vec3, mins_b: Vec3, maxs_b: Vec3) -> bool {
    mins_a.x <= maxs_b.x
        && maxs_a.x >= mins_b.x
        && mins_a.y <= maxs_b.y
        && maxs_a.y >= mins_b.y
        && mins_a.z <= maxs_b.z
        && maxs_a.z >= mins_b.z
}

fn sanitize_obstacles(obstacles: &mut Vec<DynamicObstacle>, query_mins: Vec3, query_maxs: Vec3) {
    for obstacle in obstacles.iter_mut() {
        let mins = obstacle.mins.min(obstacle.maxs);
        let maxs = obstacle.mins.max(obstacle.maxs);
        obstacle.mins = mins;
        obstacle.maxs = maxs;
        if !obstacle.velocity.is_finite() {
            obstacle.velocity = Vec3::ZERO;
        }
        if !obstacle.mass.is_finite() || obstacle.mass <= 0.0 {
            obstacle.mass = 80.0;
        }
    }
    obstacles.retain(|obstacle| {
        obstacle.mins.is_finite()
            && obstacle.maxs.is_finite()
            && aabb_overlap(obstacle.mins, obstacle.maxs, query_mins, query_maxs)
    });
    obstacles.sort_by(|a, b| a.kind.cmp(&b.kind).then(a.id.cmp(&b.id)));
    obstacles.dedup_by(|a, b| a.kind == b.kind && a.id == b.id);
}

fn add_dynamic_cooldown(
    cooldowns: &mut Vec<DynamicHitCooldown>,
    kind: DynamicObstacleKind,
    id: u64,
    seconds: f32,
) {
    if let Some(existing) = cooldowns
        .iter_mut()
        .find(|cooldown| cooldown.kind == kind && cooldown.id == id)
    {
        existing.remaining = seconds;
        return;
    }
    if cooldowns.len() >= MAX_DYNAMIC_COOLDOWNS {
        cooldowns.remove(0);
    }
    cooldowns.push(DynamicHitCooldown {
        kind,
        id,
        remaining: seconds,
    });
}

/// Swept AABB test of the vehicle hull (relative to `pos`) moving by `delta`
/// against a dynamic obstacle AABB. Returns `(t in 0..=1, normal)` with the
/// normal pointing from the obstacle toward the vehicle.
fn swept_hull_vs_obstacle(
    hull_mins: Vec3,
    hull_maxs: Vec3,
    pos: Vec3,
    delta: Vec3,
    obstacle: &DynamicObstacle,
) -> Option<(f32, Vec3)> {
    let emin = obstacle.mins - hull_maxs;
    let emax = obstacle.maxs - hull_mins;
    if !emin.is_finite() || !emax.is_finite() {
        return None;
    }
    let mut t_enter = f32::NEG_INFINITY;
    let mut t_exit = f32::INFINITY;
    let mut enter_axis = 0usize;
    let mut enter_sign = 0.0f32;
    for axis in 0..3 {
        let p = pos[axis];
        let d = delta[axis];
        let lo = emin[axis];
        let hi = emax[axis];
        if d.abs() < 1e-9 {
            if p < lo || p > hi {
                return None;
            }
            continue;
        }
        let (t1, t2, sign) = if d > 0.0 {
            ((lo - p) / d, (hi - p) / d, -1.0)
        } else {
            ((hi - p) / d, (lo - p) / d, 1.0)
        };
        if t1 > t_enter {
            t_enter = t1;
            enter_axis = axis;
            enter_sign = sign;
        }
        if t2 < t_exit {
            t_exit = t2;
        }
        if t_enter > t_exit {
            return None;
        }
    }
    if t_exit < 0.0 || t_enter > 1.0 {
        return None;
    }
    if t_enter < 0.0 {
        // Started inside/overlapping the expanded box: push the vehicle out
        // along the shallowest axis (deterministic x/y/z ties).
        let mut best_dist = f32::INFINITY;
        let mut best_normal = Vec3::Z;
        for axis in 0..3 {
            let lo = emin[axis];
            let hi = emax[axis];
            let p = pos[axis];
            let dist_lo = (p - lo).max(0.0);
            let dist_hi = (hi - p).max(0.0);
            if dist_lo < best_dist {
                best_dist = dist_lo;
                let mut normal = Vec3::ZERO;
                normal[axis] = -1.0;
                best_normal = normal;
            }
            if dist_hi < best_dist {
                best_dist = dist_hi;
                let mut normal = Vec3::ZERO;
                normal[axis] = 1.0;
                best_normal = normal;
            }
        }
        return Some((0.0, best_normal));
    }
    let mut normal = Vec3::ZERO;
    normal[enter_axis] = enter_sign;
    Some((t_enter.clamp(0.0, 1.0), normal))
}

fn contact_point_on_obstacle(
    vehicle_origin: Vec3,
    hull_mins: Vec3,
    hull_maxs: Vec3,
    obstacle: &DynamicObstacle,
    normal: Vec3,
) -> Vec3 {
    let center = vehicle_origin + (hull_mins + hull_maxs) * 0.5;
    let mut point = center.clamp(obstacle.mins, obstacle.maxs);
    if normal.x.abs() > 0.5 {
        point.x = if normal.x > 0.0 {
            obstacle.maxs.x
        } else {
            obstacle.mins.x
        };
    } else if normal.y.abs() > 0.5 {
        point.y = if normal.y > 0.0 {
            obstacle.maxs.y
        } else {
            obstacle.mins.y
        };
    } else if normal.z.abs() > 0.5 {
        point.z = if normal.z > 0.0 {
            obstacle.maxs.z
        } else {
            obstacle.mins.z
        };
    }
    point
}

#[allow(clippy::too_many_arguments)]
fn move_slide_with_obstacles(
    world: &CollisionWorld,
    hull: Hull,
    vehicle_mass: f32,
    start: Vec3,
    velocity: Vec3,
    dt: f32,
    obstacles: &[DynamicObstacle],
    skip: &[bool],
) -> SlideResult {
    let hull_mins = hull.mins.min(hull.maxs);
    let hull_maxs = hull.mins.max(hull.maxs);
    let primal = velocity;
    let vehicle_mass = if vehicle_mass.is_finite() && vehicle_mass > 1.0 {
        vehicle_mass
    } else {
        900.0
    };
    let mut pos = start;
    let mut vel = velocity;
    let mut time_left = dt;
    let mut planes = [Vec3::ZERO; MAX_SLIDE_BUMPS];
    let mut plane_count = 0usize;
    let mut floor_normal: Option<Vec3> = None;
    let mut wall_impact: Option<(f32, Vec3)> = None;
    let mut dynamic_contacts: Vec<DynamicContact> = Vec::new();
    let mut ignored: Vec<bool> = obstacles
        .iter()
        .enumerate()
        .map(|(index, _)| skip.get(index).copied().unwrap_or(false))
        .collect();
    let mut iterations = 0usize;

    while iterations < MAX_TOTAL_SLIDE_ITERATIONS {
        iterations += 1;
        if vel.length_squared() < 1e-8 || time_left <= 1e-6 {
            break;
        }
        let end = pos + vel * time_left;
        let trace = world.trace_hull(hull, pos, end);
        if trace.startsolid || trace.allsolid {
            vel = Vec3::ZERO;
            break;
        }
        let static_fraction = if trace.fraction < 1.0 {
            trace.fraction.clamp(0.0, 1.0)
        } else {
            f32::INFINITY
        };
        let mut best_dynamic: Option<(usize, f32, Vec3)> = None;
        for (index, obstacle) in obstacles.iter().enumerate() {
            if ignored.get(index).copied().unwrap_or(false) {
                continue;
            }
            let Some((t, normal)) =
                swept_hull_vs_obstacle(hull_mins, hull_maxs, pos, vel * time_left, obstacle)
            else {
                continue;
            };
            if t > static_fraction + 1e-5 || t > 1.0 + 1e-5 {
                continue;
            }
            let better = match best_dynamic {
                None => true,
                Some((best_index, best_t, _)) => {
                    t < best_t - 1e-6 || ((t - best_t).abs() <= 1e-6 && index < best_index)
                }
            };
            if better {
                best_dynamic = Some((index, t.clamp(0.0, 1.0), normal));
            }
        }
        if let Some((index, t, normal)) = best_dynamic {
            let obstacle = &obstacles[index];
            let step_delta = vel * time_left;
            pos += step_delta * t;
            time_left *= (1.0 - t).clamp(0.0, 1.0);
            ignored[index] = true;
            let relative_velocity = vel - obstacle.velocity;
            let closing = -relative_velocity.dot(normal);
            if closing.is_finite() && closing > DYNAMIC_MIN_CLOSING_SPEED {
                let obstacle_mass = if obstacle.mass.is_finite() && obstacle.mass > 0.1 {
                    obstacle.mass
                } else {
                    80.0
                };
                let reduced_mass = vehicle_mass * obstacle_mass / (vehicle_mass + obstacle_mass);
                let impulse_magnitude = (1.0 + DYNAMIC_RESTITUTION) * reduced_mass * closing;
                let impulse_on_obstacle = -normal * impulse_magnitude;
                let contact_point =
                    contact_point_on_obstacle(pos, hull_mins, hull_maxs, obstacle, normal);
                vel += normal * (impulse_magnitude / vehicle_mass);
                if !vel.is_finite() {
                    vel = Vec3::ZERO;
                }
                dynamic_contacts.push(DynamicContact {
                    index,
                    speed: closing,
                    normal,
                    position: contact_point,
                    impulse: impulse_on_obstacle,
                });
                if obstacle.kind == DynamicObstacleKind::Prop {
                    // Stop at the contact plane for this step; the host
                    // physics step moves the prop body before the next tick.
                    break;
                }
                // NPC / plow-through obstacle: keep moving with the reduced
                // velocity, ignoring this obstacle for the rest of the step.
                continue;
            }
            continue;
        }
        if trace.fraction >= 1.0 {
            pos = trace.end;
            break;
        }
        pos = trace.end;
        // Keep the real contact normal direction (ceilings are -Z; only
        // floor contacts are accepted as walkable ground).
        let normal = if trace.normal.is_finite() && trace.normal.length_squared() > 1e-8 {
            trace.normal.normalize()
        } else {
            Vec3::Z
        };
        if normal.z >= MIN_GROUND_NORMAL_Z {
            floor_normal = Some(normal);
        } else {
            let into = -vel.dot(normal);
            if into > 0.0 && wall_impact.is_none_or(|(best, _)| into > best) {
                wall_impact = Some((into, normal));
            }
        }
        time_left -= time_left * trace.fraction;
        planes[plane_count] = normal;
        plane_count += 1;
        let mut clipped = vel;
        for plane in &planes[..plane_count] {
            clipped = clip_velocity(clipped, *plane);
        }
        if clipped.dot(primal) <= 0.0 {
            vel = Vec3::ZERO;
            break;
        }
        vel = clipped;
        if time_left <= 1e-6 || plane_count >= MAX_SLIDE_BUMPS {
            break;
        }
    }
    SlideResult {
        position: pos,
        velocity: vel,
        floor_normal,
        wall_impact,
        dynamic_contacts,
    }
}

/// All vehicles in a map plus their water field.
#[derive(Debug, Clone, Default)]
pub struct VehicleSystem {
    pub vehicles: Vec<Vehicle>,
    pub water: WaterField,
}

impl VehicleSystem {
    pub fn new() -> Self {
        Self::default()
    }

    /// Spawn every `prop_vehicle_jeep` / `prop_vehicle_airboat` entity in map
    /// order; other vehicle classes are ignored.
    pub fn from_entities(entities: &EntitySystem) -> Self {
        Self::from_entities_with_water(entities, WaterField::new())
    }

    pub fn from_entities_with_water(entities: &EntitySystem, water: WaterField) -> Self {
        let mut vehicles = Vec::new();
        for entity in entities.entities() {
            if let Some(vehicle) = Vehicle::from_entity(entity) {
                vehicles.push(vehicle);
            }
        }
        Self { vehicles, water }
    }

    pub fn is_empty(&self) -> bool {
        self.vehicles.is_empty()
    }

    pub fn vehicle(&self, index: usize) -> Option<&Vehicle> {
        self.vehicles.get(index)
    }

    pub fn vehicle_mut(&mut self, index: usize) -> Option<&mut Vehicle> {
        self.vehicles.get_mut(index)
    }

    /// Add vehicles for map entities not already represented in the system
    /// (e.g. entity templates that materialize `prop_vehicle_*` later),
    /// preserving existing vehicle state. Returns the new vehicle indices.
    pub fn adopt_new_entities(&mut self, entities: &EntitySystem) -> Vec<usize> {
        let mut added = Vec::new();
        for entity in entities.entities() {
            if self
                .vehicles
                .iter()
                .any(|vehicle| vehicle.entity == Some(entity.id))
            {
                continue;
            }
            if let Some(vehicle) = Vehicle::from_entity(entity) {
                added.push(self.vehicles.len());
                self.vehicles.push(vehicle);
            }
        }
        added
    }

    /// Step every vehicle with its per-index input (missing inputs default to
    /// no throttle/steer). Returns events for all vehicles in index order.
    pub fn step_all(
        &mut self,
        inputs: &[VehicleInput],
        dt: f32,
        world: &CollisionWorld,
    ) -> Vec<VehicleEvent> {
        self.step_all_with_obstacles(inputs, dt, world, &NoDynamicObstacles)
    }

    /// Step every vehicle with dynamic obstacle querying.
    pub fn step_all_with_obstacles(
        &mut self,
        inputs: &[VehicleInput],
        dt: f32,
        world: &CollisionWorld,
        obstacles: &dyn DynamicObstacleQuery,
    ) -> Vec<VehicleEvent> {
        let mut events = Vec::new();
        if !dt.is_finite() || dt <= 0.0 {
            return events;
        }
        for (index, vehicle) in self.vehicles.iter_mut().enumerate() {
            let input = inputs.get(index).copied().unwrap_or_default();
            let vehicle_events =
                vehicle.step_with_obstacles(index, input, dt, world, &self.water, obstacles);
            events.extend(vehicle_events);
        }
        events
    }

    pub fn step_one(
        &mut self,
        index: usize,
        input: VehicleInput,
        dt: f32,
        world: &CollisionWorld,
    ) -> Vec<VehicleEvent> {
        self.step_one_with_obstacles(index, input, dt, world, &NoDynamicObstacles)
    }

    pub fn step_one_with_obstacles(
        &mut self,
        index: usize,
        input: VehicleInput,
        dt: f32,
        world: &CollisionWorld,
        obstacles: &dyn DynamicObstacleQuery,
    ) -> Vec<VehicleEvent> {
        let Some(vehicle) = self.vehicles.get_mut(index) else {
            return Vec::new();
        };
        vehicle.step_with_obstacles(index, input, dt, world, &self.water, obstacles)
    }

    /// Pick the nearest enterable vehicle to `point` within `max_distance`
    /// of its oriented hull box (0 when the point is inside the box).
    pub fn nearest_enterable(&self, point: Vec3, max_distance: f32) -> Option<usize> {
        if !point.is_finite() || !max_distance.is_finite() || max_distance < 0.0 {
            return None;
        }
        let mut best: Option<(f32, usize)> = None;
        for (index, vehicle) in self.vehicles.iter().enumerate() {
            if !vehicle.can_enter() {
                continue;
            }
            let distance = distance_to_vehicle_hull(vehicle, point);
            let better = match best {
                None => true,
                Some((best_d, best_i)) => {
                    distance < best_d || (distance == best_d && index < best_i)
                }
            };
            if better {
                best = Some((distance, index));
            }
        }
        best.filter(|(distance, _)| *distance <= max_distance)
            .map(|(_, index)| index)
    }

    /// Nearest enterable vehicle using the default `ENTER_RANGE`.
    pub fn nearest_in_range(&self, point: Vec3) -> Option<usize> {
        self.nearest_enterable(point, ENTER_RANGE)
    }

    pub fn enter(&mut self, index: usize, driver: u32) -> Result<Vec<VehicleEvent>, VehicleError> {
        let vehicle = self.vehicles.get_mut(index).ok_or(VehicleError::NotFound)?;
        if vehicle.destroyed {
            return Err(VehicleError::Destroyed);
        }
        if vehicle.locked {
            return Err(VehicleError::Locked);
        }
        if vehicle.driver.is_some() {
            return Err(VehicleError::Occupied);
        }
        vehicle.driver = Some(driver);
        Ok(vec![VehicleEvent::Entered {
            vehicle: index,
            driver,
        }])
    }

    /// Leave the seat; returns the driver id and safe candidate exit feet
    /// positions. The vehicle keeps its momentum.
    pub fn exit(&mut self, index: usize) -> Option<VehicleExit> {
        let vehicle = self.vehicles.get_mut(index)?;
        let driver = vehicle.driver.take()?;
        let candidates = vehicle.exit_candidates();
        Some(VehicleExit {
            vehicle: index,
            driver,
            candidates,
        })
    }

    /// Human-readable status line for F2 / logs.
    pub fn summary_line(&self) -> String {
        let jeeps = self
            .vehicles
            .iter()
            .filter(|v| v.kind == VehicleKind::Jeep)
            .count();
        let airboats = self
            .vehicles
            .iter()
            .filter(|v| v.kind == VehicleKind::Airboat)
            .count();
        let occupied = self.vehicles.iter().filter(|v| v.is_occupied()).count();
        format!(
            "vehicles={} (jeep={}, airboat={}, occupied={}, water_tris={})",
            self.vehicles.len(),
            jeeps,
            airboats,
            occupied,
            self.water.triangle_count()
        )
    }

    /// Multi-line diagnostic dump for F4.
    pub fn dump_lines(&self) -> Vec<String> {
        let mut lines = Vec::with_capacity(self.vehicles.len() + 1);
        lines.push(format!("[vehicle] {}", self.summary_line()));
        for (index, v) in self.vehicles.iter().enumerate() {
            lines.push(format!(
                "[vehicle] #{} {} name={:?} model={} pos=({:.1},{:.1},{:.1}) vel=({:.1},{:.1},{:.1}) speed={:.1} yaw={:.1} ground={} water={} depth={:.1} health={:.0}/{:.0} boost={:.2}{} driver={:?} locked={} destroyed={} dyn_hits={} tilt=(pitch={:.1},roll={:.1},heave={:.2})",
                index,
                v.kind.label(),
                if v.targetname.is_empty() {
                    "-"
                } else {
                    v.targetname.as_str()
                },
                v.model,
                v.position.x,
                v.position.y,
                v.position.z,
                v.velocity.x,
                v.velocity.y,
                v.velocity.z,
                v.forward_speed(),
                v.yaw_deg,
                v.on_ground,
                v.in_water,
                v.water_depth,
                v.health,
                v.max_health,
                v.boost,
                if v.boosting { " (boost)" } else { "" },
                v.driver,
                v.locked,
                v.destroyed,
                v.dynamic_hits,
                v.suspension_pitch_deg,
                v.suspension_roll_deg,
                v.suspension_heave,
            ));
        }
        lines
    }
}

fn distance_to_vehicle_hull(vehicle: &Vehicle, point: Vec3) -> f32 {
    let rel = point - vehicle.position;
    let fwd = vehicle.forward_2d();
    let left = vehicle.left_2d();
    let local = Vec3::new(rel.dot(fwd), rel.dot(left), rel.z);
    let mins = vehicle.config.hull.mins.min(vehicle.config.hull.maxs);
    let maxs = vehicle.config.hull.mins.max(vehicle.config.hull.maxs);
    let clamped = local.clamp(mins, maxs);
    (local - clamped).length()
}

/// Convenience for UI code: degrees to radians helper used by tests/tools.
pub fn yaw_forward_2d(yaw_deg: f32) -> Vec3 {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    Vec3::new(cy, sy, 0.0)
}

/// Public helper for the host camera: driver look direction from yaw/pitch
/// (Source pitch-positive-down convention).
pub fn look_forward(yaw_deg: f32, pitch_down_deg: f32) -> Vec3 {
    let yaw = yaw_deg.to_radians();
    let pitch = pitch_down_deg.to_radians();
    let (sy, cy) = yaw.sin_cos();
    let (sp, cp) = pitch.sin_cos();
    Vec3::new(cp * cy, cp * sy, -sp)
}

/// Normalize an angle in degrees to `(-PI, PI]` radians for camera helpers.
pub fn pitch_radians(pitch_down_deg: f32) -> f32 {
    pitch_down_deg.clamp(-89.0, 89.0).to_radians()
}

/// Two-pi constant exposed for host camera orbit wrapping.
pub const TWO_PI: f32 = 2.0 * PI;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_field_returns_height_nearest_surface() {
        let mut water = WaterField::new();
        assert!(water.is_empty());
        assert!(water.water_height(Vec3::new(0.0, 0.0, 0.0)).is_none());
        // Horizontal quad at z=30 covering [-100,100]^2.
        let positions = [
            [-100.0, -100.0, 30.0],
            [100.0, -100.0, 30.0],
            [100.0, 100.0, 30.0],
            [-100.0, 100.0, 30.0],
        ];
        let indices = [0, 1, 2, 0, 2, 3];
        assert_eq!(water.add_water_mesh(&positions, &indices), 2);
        assert!(!water.is_empty());
        assert_eq!(water.triangle_count(), 2);
        let h = water.water_height(Vec3::new(10.0, -20.0, 5.0));
        assert!((h.unwrap() - 30.0).abs() < 1e-4);
        assert!(water.water_height(Vec3::new(500.0, 0.0, 0.0)).is_none());
        // Vertical triangle rejected.
        assert!(!water.add_triangle(
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 100.0, 0.0),
            Vec3::new(0.0, 0.0, 100.0)
        ));
    }

    #[test]
    fn water_field_picks_overlapping_surface_closest_to_query() {
        let mut water = WaterField::new();
        water.add_triangle(
            Vec3::new(-50.0, -50.0, 10.0),
            Vec3::new(50.0, -50.0, 10.0),
            Vec3::new(50.0, 50.0, 10.0),
        );
        water.add_triangle(
            Vec3::new(-50.0, -50.0, 200.0),
            Vec3::new(50.0, -50.0, 200.0),
            Vec3::new(50.0, 50.0, 200.0),
        );
        let low = water.water_height(Vec3::new(0.0, 0.0, 15.0)).unwrap();
        assert!((low - 10.0).abs() < 1e-4);
        let high = water.water_height(Vec3::new(0.0, 0.0, 190.0)).unwrap();
        assert!((high - 200.0).abs() < 1e-4);
    }

    #[test]
    fn entity_parse_jeep_and_airboat_defaults_and_keys() {
        let text = r#"
        { "classname" "worldspawn" }
        { "classname" "prop_vehicle_jeep" "targetname" "jeep" "model" "models/buggy.mdl"
          "origin" "-100 20 30" "angles" "0 90 0" "vehiclescript" "scripts/vehicles/jeep_test.txt"
          "health" "600" "VehicleLocked" "0" }
        { "classname" "prop_vehicle_airboat" "targetname" "boat"
          "origin" "10 20 30" "angles" "0 -45 0" }
        { "classname" "prop_vehicle_jeep" "targetname" "apc" "model" "models/combine_apc.mdl"
          "origin" "0 0 0" "vehiclescript" "scripts/vehicles/apc_npc.txt" }
        { "classname" "prop_vehicle_apc" "origin" "0 0 0" }
        "#;
        let entities = EntitySystem::from_entity_lump_text(text).expect("parse");
        let system = VehicleSystem::from_entities(&entities);
        assert_eq!(system.vehicles.len(), 2);
        let jeep = &system.vehicles[0];
        assert_eq!(jeep.kind, VehicleKind::Jeep);
        assert_eq!(jeep.targetname, "jeep");
        assert_eq!(jeep.model, "models/buggy.mdl");
        assert_eq!(jeep.vehicle_script, "scripts/vehicles/jeep_test.txt");
        assert_eq!(jeep.position, Vec3::new(-100.0, 20.0, 30.0));
        assert!((jeep.yaw_deg - 90.0).abs() < 1e-4);
        assert_eq!(jeep.max_health, 600.0);
        assert_eq!(jeep.health, 600.0);
        let boat = &system.vehicles[1];
        assert_eq!(boat.kind, VehicleKind::Airboat);
        assert_eq!(boat.model, "models/airboat.mdl");
        assert!((boat.yaw_deg - (-45.0)).abs() < 1e-4);
        assert_eq!(boat.max_health, AIRBOAT_HEALTH);
    }

    #[test]
    fn enter_exit_state_errors_and_destroyed() {
        let entities = EntitySystem::from_entity_lump_text(
            r#"{ "classname" "prop_vehicle_jeep" "model" "models/buggy.mdl" }"#,
        )
        .expect("parse");
        let mut system = VehicleSystem::from_entities(&entities);
        assert_eq!(system.vehicles.len(), 1);
        assert!(
            system
                .nearest_enterable(Vec3::new(0.0, 0.0, 0.0), 10.0)
                .is_some()
        );
        let near = system
            .nearest_enterable(Vec3::new(0.0, 0.0, 0.0), 10.0)
            .unwrap();
        assert!(system.enter(near, 7).is_ok());
        assert_eq!(system.vehicles[0].driver, Some(7));
        assert_eq!(system.enter(0, 8), Err(VehicleError::Occupied));
        assert!(system.nearest_enterable(Vec3::ZERO, 1e9).is_none());
        let exit = system.exit(0).expect("exit");
        assert_eq!(exit.driver, 7);
        assert!(system.vehicles[0].driver.is_none());
        assert!((exit.candidates[0] - exit.candidates[1]).length() > 50.0);
        assert_eq!(system.enter(99, 1), Err(VehicleError::NotFound));
        let applied = system.vehicles[0].apply_damage(1e6);
        assert!(applied > 0.0);
        assert!(system.vehicles[0].destroyed);
        assert_eq!(system.vehicles[0].health, 0.0);
        assert_eq!(system.enter(0, 1), Err(VehicleError::Destroyed));
    }

    #[test]
    fn locked_vehicle_refuses_entry() {
        let mut v = Vehicle::new(VehicleKind::Jeep, Vec3::ZERO, 0.0);
        v.locked = true;
        let mut system = VehicleSystem {
            vehicles: vec![v],
            water: WaterField::new(),
        };
        assert_eq!(system.enter(0, 1), Err(VehicleError::Locked));
        assert!(system.nearest_enterable(Vec3::ZERO, 100.0).is_none());
    }

    #[test]
    fn look_and_yaw_helpers() {
        let f = yaw_forward_2d(90.0);
        assert!((f - Vec3::Y).length() < 1e-5);
        let look = look_forward(0.0, 0.0);
        assert!((look - Vec3::X).length() < 1e-5);
        let down = look_forward(0.0, 30.0);
        assert!(down.z < -0.49);
        assert!(pitch_radians(100.0) < 1.56 && pitch_radians(100.0) > 1.55);
        assert!((TWO_PI - std::f32::consts::TAU).abs() < 1e-6);
    }
}
