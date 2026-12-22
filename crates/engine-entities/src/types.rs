//! Plain data types for the entity runtime: parsed records, outputs/inputs,
//! entity state machines, events and tick context.

use std::collections::HashSet;

use asset_kv::KvObject;
use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use glam::{Mat3, Mat4, Vec3};

/// Reserved [`EntityId`] for the player in output/trigger resolution
/// (`!activator` / `!player`). Runtime map entities use sequential ids
/// allocated by the entity system; `u32::MAX` can never collide with them.
pub const PLAYER_ENTITY: EntityId = EntityId(u32::MAX);

/// Whether `id` is the pseudo-entity representing the player.
pub fn is_player(id: EntityId) -> bool {
    id == PLAYER_ENTITY
}

/// One parsed output connection (`OnFoo "target,input,param,delay,times"`),
/// with mutable remaining-fire count for runtime.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputDef {
    /// Output name as stored in the entity lump (e.g. `OnTrigger`).
    pub name: String,
    pub target: String,
    pub input: String,
    pub param: String,
    pub delay: f32,
    /// `-1` = fire unlimited times; `1` = once; `N` = N times total.
    pub times_to_fire: i32,
}

impl OutputDef {
    /// Parse the value of an `On*` key: `target,input,param,delay,times`.
    ///
    /// Missing trailing fields default to `delay = 0`, `times = -1`.
    /// The param may itself contain commas in malformed/hand-written
    /// entities; we split the first four commas and keep the remainder as
    /// param when there are extra fields (the last two are still parsed as
    /// delay/times when numeric).
    pub fn parse(name: &str, raw: &str) -> Option<Self> {
        let parts: Vec<&str> = raw.split(',').collect();
        if parts.len() < 2 {
            return None;
        }
        let target = parts[0].trim().to_string();
        let input = parts[1].trim().to_string();
        if target.is_empty() || input.is_empty() {
            return None;
        }
        let (param, delay, times) = if parts.len() >= 5 {
            let delay = parts[parts.len() - 2].trim().parse::<f32>().unwrap_or(0.0);
            let times = parts[parts.len() - 1].trim().parse::<i32>().unwrap_or(-1);
            (parts[2..parts.len() - 2].join(","), delay, times)
        } else if parts.len() == 4 {
            // target,input,param,delay (times omitted -> unlimited)
            let delay = parts[3].trim().parse::<f32>().unwrap_or(0.0);
            (parts[2].trim().to_string(), delay, -1)
        } else {
            // 2 or 3 fields: target,input[,param]; no delay/times.
            let param = parts
                .get(2)
                .map(|s| s.trim().to_string())
                .unwrap_or_default();
            (param, 0.0, -1)
        };
        let delay = if delay.is_finite() && delay > 0.0 {
            delay
        } else {
            0.0
        };
        Some(Self {
            name: name.to_string(),
            target,
            input,
            param,
            delay,
            times_to_fire: times,
        })
    }
}

/// Runtime copy of one output connection: the parsed definition plus how
/// many times it may still fire.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityOutput {
    pub def: OutputDef,
    /// Remaining fire count (`-1` = unlimited, `0` = exhausted).
    pub remaining: i32,
}

impl EntityOutput {
    pub fn new(def: OutputDef) -> Self {
        Self {
            remaining: def.times_to_fire,
            def,
        }
    }

    pub fn name(&self) -> &str {
        &self.def.name
    }

    pub fn is_exhausted(&self) -> bool {
        self.remaining == 0
    }
}

/// A parsed map entity (or runtime-spawned entity) with keyvalues and
/// runtime state.
#[derive(Debug, Clone)]
pub struct Entity {
    pub id: EntityId,
    /// Lowercase classname (e.g. `logic_relay`, `func_door`).
    pub classname: String,
    /// Original-case targetname (trimmed); empty when unnamed.
    pub targetname: String,
    /// Full raw keyvalue set (includes outputs, spawn flags, model, etc.).
    pub keyvalues: KvObject,
    pub origin: Vec3,
    /// Source `angles` QAngle `[pitch, yaw, roll]` in degrees.
    pub angles: [f32; 3],
    pub spawn_flags: u32,
    /// Raw `model` value (e.g. `*51` for brush models, or an `.mdl` path).
    pub model: Option<String>,
    /// Raw `parentname` keyvalue.
    pub parentname: Option<String>,
    /// Resolved parent entity id once names are indexed.
    pub parent: Option<EntityId>,
    /// Offset from the parent's origin at spawn, applied as the parent moves.
    pub parent_offset: Vec3,
    /// Spawn transform `T(origin) * R(angles)` (brush-model local -> world).
    pub base_transform: Mat4,
    /// Current world transform (equals `base_transform` plus mover offset).
    pub transform: Mat4,
    /// Current world origin (follows parent motion for parented entities).
    pub world_origin: Vec3,
    /// Local-space AABB of the referenced brush model (`model "*N"`), if any.
    pub model_bounds: Option<(Vec3, Vec3)>,
    /// All output connections declared on this entity, in file order.
    pub outputs: Vec<EntityOutput>,
    pub state: EntityState,
}

impl Entity {
    pub fn targetname_lower(&self) -> String {
        self.targetname.to_ascii_lowercase()
    }

    pub fn output(&self, name: &str) -> Option<&EntityOutput> {
        self.outputs
            .iter()
            .find(|o| o.def.name.eq_ignore_ascii_case(name))
    }

    pub fn key_str(&self, key: &str) -> Option<&str> {
        self.keyvalues.get_str(key)
    }

    pub fn key_f32(&self, key: &str) -> Option<f32> {
        self.keyvalues.get_f32(key)
    }

    pub fn key_i64(&self, key: &str) -> Option<i64> {
        self.keyvalues.get_i64(key)
    }
}

/// Door movement states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoorState {
    Closed,
    Opening,
    Open,
    Closing,
}

/// Linear or rotating door state machine.
#[derive(Debug, Clone)]
pub struct DoorStateData {
    pub rotating: bool,
    /// Linear movement direction (unit vector in world space).
    pub move_dir: Vec3,
    /// Linear travel in Hammer units (already reduced by `lip`).
    pub travel: f32,
    /// Rotation axis (unit) for rotating doors.
    pub axis: Vec3,
    /// Rotation travel in degrees (positive magnitude; sign applied to axis).
    pub distance_deg: f32,
    pub speed: f32,
    pub wait: f32,
    /// Seconds spent fully open waiting before auto-close.
    pub wait_elapsed: f32,
    pub locked: bool,
    pub no_auto_return: bool,
    /// Whether the door blocks player movement (`func_door` spawnflags
    /// `Non-solid to Player` / `Passable` clear this; `prop_door_rotating`
    /// always collides).
    pub player_solid: bool,
    /// 0..=1 open fraction.
    pub open_amount: f32,
    pub state: DoorState,
}

/// Button state machine (press in, wait, return out).
#[derive(Debug, Clone)]
pub struct ButtonStateData {
    pub move_dir: Vec3,
    pub travel: f32,
    pub speed: f32,
    pub wait: f32,
    pub wait_elapsed: f32,
    pub locked: bool,
    pub toggle: bool,
    pub stay_pushed: bool,
    /// 0 = fully out, 1 = fully in.
    pub press_amount: f32,
    /// Logical pressed state (in toggle mode stays true until toggled off).
    pub pressed: bool,
    pub moving_in: bool,
    pub returning: bool,
}

/// Trigger subtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TriggerKind {
    Multiple,
    Once,
    ChangeLevel,
    Hurt,
}

/// Trigger runtime state.
#[derive(Debug, Clone)]
pub struct TriggerState {
    pub kind: TriggerKind,
    pub enabled: bool,
    pub fired_once: bool,
    /// Seconds between refires while an actor remains inside (`trigger_multiple`).
    pub wait: f32,
    pub next_refire: f32,
    /// Damage per pulse for `trigger_hurt`.
    pub damage: f32,
    pub damage_type: i32,
    pub hurt_next: f32,
    /// Target map for `trigger_changelevel`.
    pub changelevel_map: String,
    pub landmark: String,
    /// Actors currently overlapping the volume.
    pub touching: HashSet<EntityId>,
    /// Optional trigger volume (OBB from brush model bounds + transform).
    pub volume: Option<Obb>,
}

/// Relay runtime state.
#[derive(Debug, Clone)]
pub struct RelayState {
    pub enabled: bool,
    pub remove_on_fire: bool,
    pub fast_retrigger: bool,
    pub removed: bool,
}

/// Timer runtime state.
#[derive(Debug, Clone)]
pub struct TimerState {
    pub enabled: bool,
    pub refire: f32,
    /// Seconds until the next OnTimer firing.
    pub remaining: f32,
}

/// Counter runtime state.
#[derive(Debug, Clone)]
pub struct CounterState {
    pub value: f32,
    pub min: f32,
    pub max: f32,
    pub enabled: bool,
}

/// `path_track` runtime state: the next path node's targetname.
#[derive(Debug, Clone)]
pub struct PathTrackState {
    pub target_name: String,
}

/// `point_teleport` runtime state (used by map intro sequences).
#[derive(Debug, Clone)]
pub struct PointTeleportState {
    pub target_name: String,
}

/// `func_tracktrain` runtime state: path following with map-driven speed.
#[derive(Debug, Clone)]
pub struct TrackTrainState {
    /// Initial `target` path_track name.
    pub target_name: String,
    /// `startspeed` key (maximum speed in units/s; default 100).
    pub max_speed: f32,
    /// Current signed speed magnitude in units/s (`SetSpeed` scales max speed).
    pub speed: f32,
    pub old_speed: f32,
    /// `wheels` key (look-ahead distance for orientation and path "length").
    pub wheels: f32,
    /// `height` key (vertical offset above path tracks).
    pub height: f32,
    pub orientation_type: i32,
    pub velocity_type: i32,
    pub current_node: Option<EntityId>,
    pub next_node: Option<EntityId>,
    /// World origin of the train along the path.
    pub current_origin: Vec3,
    /// Facing yaw in degrees (Source yaw, 0 = +X).
    pub current_yaw: f32,
    pub initialized: bool,
    pub distance_travelled: f32,
}

/// `func_physbox` attached to a `phys_hinge`: a rotating hinged box.
#[derive(Debug, Clone)]
pub struct HingedBoxState {
    pub local_mins: Vec3,
    pub local_maxs: Vec3,
    /// World-space pivot point of the hinge (rotation axis passes through it).
    pub pivot: Vec3,
    /// Unit rotation axis (vertical Z for the trainstation turnstile).
    pub axis: Vec3,
    /// Current rotation angle in radians.
    pub angle: f32,
    /// Angular velocity in radians/second.
    pub angular_velocity: f32,
    /// Exponential angular damping per second (e.g. 1.5).
    pub angular_damping: f32,
    /// Maximum angular speed magnitude in radians/second.
    pub max_angular_speed: f32,
    /// Collision/hull footprint scale (currently informational).
    pub inertia: f32,
}

/// Snapshot of a hinged box state for gameplay/collision/rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HingedBoxSnapshot {
    pub angle: f32,
    pub angular_velocity: f32,
    pub pivot: Vec3,
    pub axis: Vec3,
    pub local_mins: Vec3,
    pub local_maxs: Vec3,
    pub transform: Mat4,
}

/// Snapshot of a tracktrain state for gameplay/tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackTrainSnapshot {
    pub current_origin: Vec3,
    pub current_yaw: f32,
    pub speed: f32,
    pub max_speed: f32,
    pub current_node: Option<EntityId>,
    pub next_node: Option<EntityId>,
    pub initialized: bool,
    pub transform: Mat4,
}

/// Case runtime state.
#[derive(Debug, Clone)]
pub struct CaseState {
    /// `(case number 1..=16, raw value string)` for non-empty cases.
    pub cases: Vec<(u8, String)>,
    pub rng: u64,
}

/// Per-entity runtime state; classes without special behavior use `Inert`.
#[derive(Debug, Clone)]
pub enum EntityState {
    Inert,
    Relay(RelayState),
    Auto { fired: bool, remove_on_fire: bool },
    Timer(TimerState),
    Counter(CounterState),
    Case(CaseState),
    Trigger(TriggerState),
    Door(DoorStateData),
    Button(ButtonStateData),
    TrackTrain(TrackTrainState),
    PathTrack(PathTrackState),
    PointTeleport(PointTeleportState),
    HingedBox(HingedBoxState),
}

impl EntityState {
    pub fn is_enabled(&self) -> bool {
        match self {
            EntityState::Relay(r) => r.enabled && !r.removed,
            EntityState::Trigger(t) => t.enabled && !(t.kind == TriggerKind::Once && t.fired_once),
            EntityState::Timer(t) => t.enabled,
            EntityState::Counter(c) => c.enabled,
            _ => true,
        }
    }
}

/// Oriented bounding box used for trigger volumes (the brush model's local
/// AABB transformed by the entity's spawn pose).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Obb {
    pub center: Vec3,
    pub half_extents: Vec3,
    /// Orthonormal basis: columns are the box's local axes in world space.
    pub rotation: Mat3,
}

impl Obb {
    /// Build an OBB from a local AABB and a spawn transform
    /// (`T(origin) * R(angles)`).
    pub fn from_local_aabb(mins: Vec3, maxs: Vec3, transform: Mat4) -> Self {
        let local_center = (mins + maxs) * 0.5;
        let half_extents = ((maxs - mins) * 0.5).abs();
        let rotation = Mat3::from_mat4(transform);
        let center = transform.transform_point3(local_center);
        // Re-orthonormalize defensively in case a malformed angle matrix
        // slipped in; scale is 1 for rigid transforms.
        let rotation = if rotation.determinant().abs() > 1e-6 {
            rotation
        } else {
            Mat3::IDENTITY
        };
        Self {
            center,
            half_extents,
            rotation,
        }
    }

    /// World-space AABB of this OBB (for debug bounds / snapshot logs).
    pub fn aabb(&self) -> (Vec3, Vec3) {
        let ex = self.rotation.x_axis.abs() * self.half_extents.x;
        let ey = self.rotation.y_axis.abs() * self.half_extents.y;
        let ez = self.rotation.z_axis.abs() * self.half_extents.z;
        let extent = ex + ey + ez;
        (self.center - extent, self.center + extent)
    }

    /// Exact separating-axis test against an axis-aligned world box.
    pub fn intersects_aabb(&self, mins: Vec3, maxs: Vec3) -> bool {
        let aabb_center = (mins + maxs) * 0.5;
        let aabb_half = ((maxs - mins) * 0.5).abs();
        let obb_axes = [
            self.rotation.x_axis,
            self.rotation.y_axis,
            self.rotation.z_axis,
        ];
        let obb_half = [
            self.half_extents.x,
            self.half_extents.y,
            self.half_extents.z,
        ];
        let world_axes = [Vec3::X, Vec3::Y, Vec3::Z];
        let aabb_half_arr = [aabb_half.x, aabb_half.y, aabb_half.z];
        let delta = aabb_center - self.center;

        let test_axis = |axis: Vec3| -> bool {
            let len2 = axis.length_squared();
            if len2 < 1e-8 {
                return true; // parallel/degenerate axis: skip
            }
            let dist = delta.dot(axis).abs();
            let mut radius_obb = 0.0f32;
            for i in 0..3 {
                radius_obb += obb_half[i] * obb_axes[i].dot(axis).abs();
            }
            let mut radius_aabb = 0.0f32;
            for j in 0..3 {
                radius_aabb += aabb_half_arr[j] * world_axes[j].dot(axis).abs();
            }
            // 1e-3 tolerance: touching volumes count as overlapping.
            dist <= radius_obb + radius_aabb + 1e-3
        };

        for axis in obb_axes {
            if !test_axis(axis) {
                return false;
            }
        }
        for axis in world_axes {
            if !test_axis(axis) {
                return false;
            }
        }
        for obb_axis in obb_axes {
            for world_axis in world_axes {
                let axis = obb_axis.cross(world_axis);
                if !test_axis(axis) {
                    return false;
                }
            }
        }
        true
    }
}

/// Player collision state passed into a tick (feet origin + feet-relative
/// hull, matching `engine-player` / the app's `FEET_HULL_STANDING`).
#[derive(Debug, Clone, Copy)]
pub struct PlayerActor {
    pub position: Vec3,
    pub hull: Hull,
}

/// Live NPC contact passed into a tick for trigger overlap and NPC inputs.
#[derive(Debug, Clone, Copy)]
pub struct NpcActor {
    pub id: EntityId,
    /// Feet origin in world space.
    pub position: Vec3,
    /// Feet-relative collision hull.
    pub hull: Hull,
    pub alive: bool,
}

/// World state sampled once per fixed simulation step.
#[derive(Debug, Clone, Copy, Default)]
pub struct TickContext<'a> {
    pub player: Option<PlayerActor>,
    pub npcs: &'a [NpcActor],
}

/// Game-relevant events emitted by the entity system.
#[derive(Debug, Clone, PartialEq)]
pub enum EntityEvent {
    /// An output connection fired (including its resolved input call).
    OutputFired {
        caller: EntityId,
        output: String,
        target: String,
        input: String,
        param: String,
        activator: EntityId,
        delay: f32,
    },
    /// `trigger_changelevel` touched by the player.
    ChangeLevel { map: String, landmark: String },
    /// `trigger_hurt` (or another entity) wants the player damaged.
    PlayerHurt {
        amount: f32,
        damage_type: i32,
        source: EntityId,
    },
    /// `trigger_hurt` wants an NPC damaged.
    NpcHurt {
        entity: EntityId,
        amount: f32,
        damage_type: i32,
        source: EntityId,
    },
    /// `point_teleport` `Teleport` input: move the player to the entity's
    /// origin/angles (used by map intro sequences; `-4102...` style).
    TeleportPlayer {
        position: Vec3,
        yaw_deg: f32,
        pitch_deg: f32,
        source: EntityId,
    },
    /// An input targeting an NPC entity (e.g. `Kill`); the app forwards it
    /// to the AI world.
    NpcInput {
        entity: EntityId,
        input: String,
        param: String,
    },
    /// An input targeting the player pseudo-entity (e.g. `SetHealth`).
    PlayerInput { input: String, param: String },
    /// An input delivered to an otherwise inert entity (a class owned by an
    /// external runtime such as `engine-story`: `scripted_sequence`,
    /// `logic_branch`, `env_fade`, `trigger_teleport`, `func_brush`, ...).
    EntityInput {
        entity: EntityId,
        input: String,
        param: String,
        activator: EntityId,
    },
    /// Output action limit hit in a single tick (runaway output graph guard).
    OutputLimitExceeded { limit: usize },
}

/// Snapshot of a door/button for logging, UI or future brush-model rendering.
#[derive(Debug, Clone, PartialEq)]
pub struct MoverSnapshot {
    pub moving: bool,
    pub open_amount: f32,
    pub locked: bool,
    pub door_state: Option<DoorState>,
    pub pressing: bool,
    pub press_amount: f32,
}

/// Lightweight snapshot of one entity (for console dumps / UI / renderer).
#[derive(Debug, Clone, PartialEq)]
pub struct EntitySnapshot {
    pub id: EntityId,
    pub classname: String,
    pub targetname: String,
    pub origin: Vec3,
    pub transform: Mat4,
    pub mover: Option<MoverSnapshot>,
    pub trigger_volume: Option<(Vec3, Vec3)>,
    pub enabled: bool,
    pub hinged_box: Option<HingedBoxSnapshot>,
    pub track_train: Option<TrackTrainSnapshot>,
}
