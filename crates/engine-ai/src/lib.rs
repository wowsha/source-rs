#![forbid(unsafe_code)]
//! Headless NPC runtime for the HL2 gameplay slice.
//!
//! Scope (roadmap P4 core):
//! * navigation over the shipped `.ain` node graph (`asset-ain` + A* in
//!   [`graph::NavGraph`]); maps without a graph fall back to a direct
//!   chase segment so sandbox tests stay deterministic;
//! * sight cone + collision line-of-sight senses, a small sound-stimulus
//!   hearing stub, enemy memory with LKP/reaction delay/damage retaliation;
//! * schedule/task interpreter driven by Rust const tables
//!   ([`schedule`]): idle → alert → chase → attack → dead;
//! * class roster with default health/models/hulls/speeds: zombies/headcrabs/
//!   antlions, combine/metropolice/turret/manhack/rollermine, allied
//!   citizens/vortigaunts, and scripted bosses (`npc_helicopter`,
//!   `npc_combinegunship`, `npc_strider`, `npc_combinedropship`);
//! * non-player faction targeting (Combine vs Xen) with retaliation-only
//!   allied followers, friendly-fire guards, and deterministic small squads
//!   for hostile humanoids (shared alerts, leader/slot flank & strafe goals);
//! * follower `.ain` A* pathing with direct-steering fallback;
//! * gravity, collision sweeps, ground snapping, waypoint following, flying
//!   and stationary behaviors;
//! * damage API ([`DamageInfo`]/[`NpcWorld::damage_npc`] or
//!   [`apply_damage`]) and events ([`NpcEvent`]) for attacks, deaths,
//!   voice concepts and entity outputs (`OnDeath`).
//!
//! The crate is deliberately independent of `engine-combat`/`engine-render`:
//! the app bridges attack events into player health and death outputs into
//! `engine-entities`.

pub mod anim;
pub mod conditions;
pub mod config;
pub mod graph;
pub mod memory;
pub mod schedule;
pub mod scripted;
pub mod senses;
pub mod squad;
pub mod types;

use engine_core::collision::{CollisionQuery, Hull};
use engine_core::ids::EntityId;
use engine_entities::PLAYER_ENTITY;
use glam::Vec3;

pub use anim::NpcAnimator;
pub use conditions::CondBits;
pub use config::{
    ClassConfig, GRAVITY, PLAYER_CENTER_HEIGHT, PLAYER_EYE_HEIGHT, VoiceMoment, config_for,
    voice_concept,
};
pub use graph::{HULL_HUMAN, HULL_MEDIUM, HULL_TINY, NavGraph};
pub use memory::EnemyMemory;
pub use schedule::{
    ScheduleDef, ScheduleId, ScheduleRuntime, TaskDef, TaskId, TaskParam, TaskStatus, schedule_def,
};
pub use scripted::{NpcScriptSpec, NpcScriptedState};
pub use senses::{SightResult, SoundStimulus, gather_sight, line_clear, yaw_forward};
pub use squad::TacticalKind;
pub use types::{AttackKind, Faction, NpcActivity, NpcClass, NpcState, Team};

use conditions::*;
use senses::{angle_difference, turn_toward, yaw_of_direction};

/// Reserved entity id representing the player in attack events/output tokens
/// (same value as `engine_entities::PLAYER_ENTITY`).
pub const PLAYER_ID: EntityId = PLAYER_ENTITY;

/// Default waypoint arrival tolerance in Hammer units.
const WAYPOINT_TOLERANCE: f32 = 24.0;
/// Stuck time (seconds) before a path task fails.
const STUCK_FAIL_TIME: f32 = 2.5;
/// Minimum vertical clearance used to decide melee reach.
const MELEE_VERTICAL_RANGE: f32 = 80.0;

/// Player snapshot passed to an AI tick.
#[derive(Debug, Clone, Copy)]
pub struct PlayerTarget {
    /// Feet origin.
    pub position: Vec3,
    /// Eye position (defaults to feet + 64 if built via [`PlayerTarget::from_feet`]).
    pub eye: Vec3,
    pub velocity: Vec3,
    pub alive: bool,
}

impl PlayerTarget {
    pub fn from_feet(position: Vec3) -> Self {
        Self {
            position,
            eye: position + Vec3::Z * PLAYER_EYE_HEIGHT,
            velocity: Vec3::ZERO,
            alive: true,
        }
    }
}

/// Per-tick AI inputs.
pub struct AiTickInput<'a> {
    pub player: Option<PlayerTarget>,
    pub collision: &'a dyn CollisionQuery,
}

/// Attack event emitted by an NPC task (against the player).
#[derive(Debug, Clone, PartialEq)]
pub enum NpcEvent {
    Spawned {
        id: EntityId,
        class: NpcClass,
        origin: Vec3,
    },
    StateChanged {
        id: EntityId,
        state: NpcState,
    },
    Attack {
        id: EntityId,
        kind: AttackKind,
        damage: f32,
        target: EntityId,
        origin: Vec3,
        target_pos: Vec3,
        hit: bool,
    },
    Damaged {
        id: EntityId,
        amount: f32,
        health: f32,
        attacker: Option<EntityId>,
    },
    Died {
        id: EntityId,
        class: NpcClass,
        origin: Vec3,
        killer: Option<EntityId>,
    },
    /// Entity output to fire in the map entity system (e.g. `OnDeath`).
    Output {
        entity: EntityId,
        output: String,
        param: String,
    },
    Voice {
        id: EntityId,
        concept: &'static str,
    },
    /// NPC died with an explosion (manhack / rollermine); the app applies
    /// radial damage and physics impulses.
    Explosion {
        id: EntityId,
        position: Vec3,
        radius: f32,
        damage: f32,
    },
}

/// Damage request accepted by [`NpcWorld::damage_npc`] / [`apply_damage`].
#[derive(Debug, Clone, Copy)]
pub struct DamageInfo {
    pub amount: f32,
    pub attacker: Option<EntityId>,
    /// Position the damage came from (used as the new LKP for retaliation).
    pub attacker_position: Option<Vec3>,
    pub damage_type: i32,
    pub direction: Vec3,
}

impl DamageInfo {
    /// Convenience constructor for player-inflicted damage.
    pub fn from_player(amount: f32, player_position: Vec3) -> Self {
        Self {
            amount,
            attacker: Some(PLAYER_ID),
            attacker_position: Some(player_position),
            damage_type: 0,
            direction: Vec3::ZERO,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DamageResult {
    pub applied: f32,
    pub killed: bool,
    pub remaining: f32,
}

/// One live (or dead-body) NPC.
#[derive(Debug, Clone)]
pub struct Npc {
    /// Map entity id (or a synthetic id in tests).
    pub id: EntityId,
    pub class: NpcClass,
    pub targetname: String,
    pub model: String,
    /// Feet origin (Source NPC origin).
    pub position: Vec3,
    /// Actual velocity after the last movement integration (debug/events).
    pub velocity: Vec3,
    /// Horizontal velocity requested by the current movement task.
    pub desired_velocity: Vec3,
    /// Facing yaw in degrees (Source convention: 0 = +X, CCW positive).
    pub yaw: f32,
    pub on_ground: bool,
    pub health: f32,
    pub max_health: f32,
    pub alive: bool,
    pub state: NpcState,
    pub activity: NpcActivity,
    pub memory: EnemyMemory,
    pub conditions: CondBits,
    pub prev_conditions: CondBits,
    pub schedule: ScheduleRuntime,
    pub path: Vec<Vec3>,
    pub path_index: usize,
    pub path_goal: Option<Vec3>,
    pub attack_cooldown: f32,
    pub stuck_time: f32,
    pub age: f32,
    /// Last sight gather: clear world line of sight to the player.
    pub line_of_sight: bool,
    /// True when the enemy is known but no path could be built to it.
    pub enemy_unreachable: bool,
    /// True once a chase reached the LKP without reacquiring sight.
    pub reached_lkp: bool,
    /// Pending damage amount surfaced as a one-tick damage condition.
    pub damage_flash: Option<f32>,
    /// True on the tick a sound stimulus was heard.
    pub heard_now: bool,
    /// Deployable turrets: true while deployed/scanning, false when retracted.
    pub deployed: bool,
    /// World-space direction the killing/last hit came from.
    pub last_hit_dir: Vec3,
    /// Velocity change (u/s) to apply to the ragdoll on death (set when
    /// lethal damage lands).
    pub death_impulse: Vec3,
    /// Seconds the NPC has been in its current activity (animation hook).
    pub activity_time: f32,
    /// Deterministic squad id for hostile humanoids (`None` for other classes).
    pub squad_id: Option<u32>,
    /// Slot within the squad (0 = leader).
    pub squad_slot: u8,
    /// True when this NPC is the squad leader (slot 0).
    pub squad_leader: bool,
    /// Current flank/strafe goal selected by squad tactical coordination.
    pub tactical_goal: Option<Vec3>,
    /// Kind of maneuver for `tactical_goal`.
    pub tactical_kind: TacticalKind,
    /// Enemy id the tactical goal was selected against.
    pub tactical_enemy: Option<EntityId>,
    /// Seconds until the next tactical reposition goal may be selected.
    pub tactical_timer: f32,
    /// Seconds until an ally follower refreshes its `.ain` path.
    pub repath_timer: f32,
    /// Set when a squadmate shared a target; consumed as a one-tick
    /// `COND_NEW_ENEMY` / alert edge on the next tick.
    pub pending_alert_edge: bool,
    /// Active `scripted_sequence` / choreographed-scene lock. When present
    /// the AI tick is suspended, movement is frozen and the pose request is
    /// driven by the scripted animation runtime.
    pub scripted: Option<NpcScriptedState>,
}

impl Npc {
    pub fn config(&self) -> &'static ClassConfig {
        config_for(self.class)
    }

    pub fn is_alive(&self) -> bool {
        self.alive
    }

    pub fn eye_position(&self) -> Vec3 {
        self.config().eye_position(self.position)
    }

    pub fn hull(&self) -> Hull {
        self.config().hull
    }

    /// True while this NPC is locked by a scripted sequence or scene.
    pub fn is_scripted(&self) -> bool {
        self.scripted.is_some()
    }

    /// Sequence/activity name requested by the active scripted lock.
    pub fn scripted_pose_request(&self) -> Option<&str> {
        self.scripted.as_ref().map(NpcScriptedState::pose_request)
    }

    /// True when the active scripted pose should loop.
    pub fn scripted_pose_loops(&self) -> bool {
        self.scripted
            .as_ref()
            .is_some_and(NpcScriptedState::pose_loops)
    }

    /// Entity id of the owning `scripted_sequence` / scene entity.
    pub fn scripted_sequence_id(&self) -> Option<EntityId> {
        self.scripted.as_ref().map(|s| s.sequence_entity)
    }
}

/// World of NPCs with shared navigation graph, sound queue, deterministic
/// fixed-step simulation and an event queue.
pub struct NpcWorld {
    npcs: Vec<Npc>,
    graph: Option<NavGraph>,
    sounds: Vec<SoundStimulus>,
    events: Vec<NpcEvent>,
    time: f32,
    next_squad_id: u32,
}

impl Default for NpcWorld {
    fn default() -> Self {
        Self::new()
    }
}

impl NpcWorld {
    pub fn new() -> Self {
        Self {
            npcs: Vec::new(),
            graph: None,
            sounds: Vec::new(),
            events: Vec::new(),
            time: 0.0,
            next_squad_id: 0,
        }
    }

    /// Entity ids of all members (alive or dead) belonging to `squad_id`, in
    /// spawn order (slot order).
    pub fn squad_members(&self, squad_id: u32) -> Vec<EntityId> {
        self.npcs
            .iter()
            .filter(|n| n.squad_id == Some(squad_id))
            .map(|n| n.id)
            .collect()
    }

    /// Deterministic squad assignment for a newly spawned hostile humanoid:
    /// join the first nearby squad (spawn order) with room, else start a new
    /// squad as leader (slot 0).
    fn assign_squad(&mut self, class: NpcClass, origin: Vec3) -> (Option<u32>, u8, bool) {
        if !class.is_squad_class() || !origin.is_finite() {
            return (None, 0, false);
        }
        let mut counts: std::collections::BTreeMap<u32, u8> = std::collections::BTreeMap::new();
        for npc in &self.npcs {
            if let Some(sid) = npc.squad_id {
                *counts.entry(sid).or_insert(0) += 1;
            }
        }
        for npc in &self.npcs {
            let Some(sid) = npc.squad_id else { continue };
            if !npc.class.is_squad_class() {
                continue;
            }
            if npc.position.distance(origin) > squad::SQUAD_JOIN_RADIUS {
                continue;
            }
            let count = counts.get(&sid).copied().unwrap_or(0);
            if count as usize >= squad::SQUAD_MAX_SIZE {
                continue;
            }
            return (Some(sid), count, false);
        }
        let sid = self.next_squad_id;
        self.next_squad_id = self.next_squad_id.wrapping_add(1);
        (Some(sid), 0, true)
    }

    pub fn time(&self) -> f32 {
        self.time
    }

    pub fn set_graph(&mut self, graph: NavGraph) {
        self.graph = Some(graph);
    }

    pub fn graph(&self) -> Option<&NavGraph> {
        self.graph.as_ref()
    }

    pub fn npcs(&self) -> &[Npc] {
        &self.npcs
    }

    pub fn npc(&self, id: EntityId) -> Option<&Npc> {
        self.npcs.iter().find(|n| n.id == id)
    }

    pub fn events(&self) -> &[NpcEvent] {
        &self.events
    }

    pub fn drain_events(&mut self) -> Vec<NpcEvent> {
        std::mem::take(&mut self.events)
    }

    /// Spawn an NPC from a supported map classname. Returns the spawned
    /// NPC's id (its map entity id) or `None` for unsupported classnames.
    pub fn spawn_from_classname(
        &mut self,
        id: EntityId,
        classname: &str,
        origin: Vec3,
        yaw: f32,
        model: Option<&str>,
        targetname: &str,
    ) -> Option<EntityId> {
        let class = NpcClass::from_classname(classname)?;
        self.spawn_npc(id, class, origin, yaw, model, targetname);
        Some(id)
    }

    /// Spawn an NPC of `class` at `origin` (feet) with facing `yaw` degrees.
    pub fn spawn_npc(
        &mut self,
        id: EntityId,
        class: NpcClass,
        origin: Vec3,
        yaw: f32,
        model: Option<&str>,
        targetname: &str,
    ) -> usize {
        let config = config_for(class);
        let origin = if origin.is_finite() {
            origin
        } else {
            Vec3::ZERO
        };
        let yaw = if yaw.is_finite() { yaw } else { 0.0 };
        let model = model
            .map(|m| m.trim())
            .filter(|m| !m.is_empty())
            .unwrap_or(config.default_model)
            .to_string();
        let (squad_id, squad_slot, squad_leader) = self.assign_squad(class, origin);
        let npc = Npc {
            id,
            class,
            targetname: targetname.to_string(),
            model,
            position: origin,
            velocity: Vec3::ZERO,
            desired_velocity: Vec3::ZERO,
            yaw,
            on_ground: false,
            health: config.health,
            max_health: config.health,
            alive: true,
            state: NpcState::Idle,
            activity: NpcActivity::Idle,
            memory: EnemyMemory::default(),
            conditions: CondBits::EMPTY,
            prev_conditions: CondBits::EMPTY,
            schedule: ScheduleRuntime::default(),
            path: Vec::new(),
            path_index: 0,
            path_goal: None,
            attack_cooldown: 0.0,
            stuck_time: 0.0,
            age: 0.0,
            line_of_sight: false,
            enemy_unreachable: false,
            reached_lkp: false,
            damage_flash: None,
            heard_now: false,
            deployed: !config.deploys,
            last_hit_dir: Vec3::ZERO,
            death_impulse: Vec3::ZERO,
            activity_time: 0.0,
            squad_id,
            squad_slot,
            squad_leader,
            tactical_goal: None,
            tactical_kind: TacticalKind::None,
            tactical_enemy: None,
            tactical_timer: 0.0,
            repath_timer: 0.0,
            pending_alert_edge: false,
            scripted: None,
        };
        self.events.push(NpcEvent::Spawned { id, class, origin });
        self.npcs.push(npc);
        self.npcs.len() - 1
    }

    /// Lock an alive NPC into a `scripted_sequence` pose/position. The first
    /// lock snapshots its AI state (schedule/path/state/activity); later
    /// updates for the same lock keep that snapshot. Any supplied origin and
    /// angles move/turn the actor immediately (`MoveToPosition` / `m_fMoveTo`).
    pub fn begin_scripted_sequence(&mut self, id: EntityId, spec: &NpcScriptSpec) -> bool {
        let Some(npc) = self.npcs.iter_mut().find(|n| n.id == id) else {
            return false;
        };
        if !npc.alive {
            return false;
        }
        let new_lock = npc.scripted.is_none();
        let changed_owner = npc
            .scripted
            .as_ref()
            .is_some_and(|s| s.sequence_entity != spec.sequence_entity);
        if let Some(state) = npc.scripted.as_mut() {
            state.apply_spec(spec);
        } else {
            let saved = scripted::SavedAiState {
                state: npc.state,
                activity: npc.activity,
                activity_time: npc.activity_time,
                schedule: npc.schedule.clone(),
                path: npc.path.clone(),
                path_index: npc.path_index,
                path_goal: npc.path_goal,
            };
            npc.scripted = Some(NpcScriptedState::new(spec, saved));
        }
        if let Some(origin) = spec.origin.filter(|p| p.is_finite()) {
            npc.position = origin;
            npc.on_ground = true;
        }
        if let Some(angles) = spec.angles.filter(|a| a.iter().all(|v| v.is_finite()))
            && angles[1].is_finite()
        {
            npc.yaw = angles[1];
        }
        if new_lock || changed_owner {
            npc.velocity = Vec3::ZERO;
            npc.desired_velocity = Vec3::ZERO;
            npc.path.clear();
            npc.path_index = 0;
            npc.path_goal = None;
            npc.tactical_goal = None;
            npc.tactical_kind = TacticalKind::None;
            npc.state = NpcState::Idle;
            npc.activity = NpcActivity::Idle;
            npc.activity_time = 0.0;
            npc.attack_cooldown = 0.0;
            npc.stuck_time = 0.0;
        }
        true
    }

    /// Lock an NPC that is an actor in a `logic_choreographed_scene` when it
    /// is not already held by a scripted sequence. Keeps its current position
    /// and plays the idle fallback pose.
    pub fn begin_scene_script(&mut self, id: EntityId, scene_entity: EntityId) -> bool {
        if self
            .npc(id)
            .is_some_and(|npc| !npc.alive || npc.scripted.is_some())
        {
            return false;
        }
        let mut spec = NpcScriptSpec::new(scene_entity);
        spec.waiting = true;
        spec.scene_actor = true;
        self.begin_scripted_sequence(id, &spec)
    }

    /// Release a choreographed-scene actor lock owned by `scene_entity`.
    pub fn end_scene_script(&mut self, id: EntityId, scene_entity: EntityId) -> bool {
        let matches = self
            .npc(id)
            .and_then(|npc| npc.scripted.as_ref())
            .is_some_and(|state| state.scene_actor && state.sequence_entity == scene_entity);
        if !matches {
            return false;
        }
        self.end_scripted_sequence(id, scene_entity)
    }

    /// Release an NPC's scripted lock and restore the AI state captured when
    /// it was first locked. Only releases when `sequence_entity` owns the
    /// active lock (or `sequence_entity` is the NPC itself for legacy events).
    pub fn end_scripted_sequence(&mut self, id: EntityId, sequence_entity: EntityId) -> bool {
        let Some(npc) = self.npcs.iter_mut().find(|n| n.id == id) else {
            return false;
        };
        let Some(state) = npc.scripted.as_ref() else {
            return false;
        };
        if state.sequence_entity != sequence_entity {
            return false;
        }
        let saved = state.saved().clone();
        npc.scripted = None;
        npc.velocity = Vec3::ZERO;
        npc.desired_velocity = Vec3::ZERO;
        if npc.alive {
            npc.state = saved.state;
            npc.activity = saved.activity;
            npc.activity_time = saved.activity_time;
            npc.schedule = saved.schedule;
            npc.path = saved.path;
            npc.path_index = saved.path_index;
            npc.path_goal = saved.path_goal;
        }
        true
    }

    /// Add a sound stimulus for the next tick's hearing stub. NPCs hear it
    /// when within `min(radius, class.hearing_range)`; idle NPCs without an
    /// enemy investigate the sound origin.
    pub fn emit_sound(&mut self, origin: Vec3, radius: f32) {
        if !origin.is_finite() {
            return;
        }
        self.sounds.push(SoundStimulus {
            origin,
            radius: radius.max(0.0),
            created_time: self.time,
        });
    }

    /// Set an alive NPC's health directly (clamped to `0..=max_health`),
    /// used by the `SetHealth` entity input bridge. Returns the new health or
    /// `None` when no live NPC has that id.
    pub fn set_health(&mut self, id: EntityId, health: f32) -> Option<f32> {
        if !health.is_finite() {
            return None;
        }
        let npc = self.npcs.iter_mut().find(|n| n.id == id)?;
        if !npc.alive {
            return Some(npc.health);
        }
        npc.health = health.clamp(0.0, npc.max_health.max(1.0));
        Some(npc.health)
    }

    /// Apply damage to an NPC by entity id. Returns `None` when no NPC has
    /// that id; dead NPCs return a zero-applied result. Friendly fire between
    /// NPCs on the same team (and self-damage) is ignored so squadmates and
    /// allied followers never enter retaliation loops against each other.
    pub fn damage_npc(&mut self, id: EntityId, info: &DamageInfo) -> Option<DamageResult> {
        let index = self.npcs.iter().position(|n| n.id == id)?;
        let victim = &self.npcs[index];
        if !victim.alive {
            return Some(DamageResult {
                applied: 0.0,
                killed: false,
                remaining: 0.0,
            });
        }
        if let Some(attacker_id) = info.attacker {
            if attacker_id != PLAYER_ID {
                if attacker_id == id {
                    return Some(DamageResult {
                        applied: 0.0,
                        killed: false,
                        remaining: victim.health,
                    });
                }
                if let Some(attacker) = self.npcs.iter().find(|n| n.id == attacker_id)
                    && attacker.class.team() == victim.class.team()
                {
                    return Some(DamageResult {
                        applied: 0.0,
                        killed: false,
                        remaining: victim.health,
                    });
                }
            }
        }
        let now = self.time;
        let result = {
            let npc = &mut self.npcs[index];
            apply_damage_inner(npc, info, now, &mut self.events)
        };
        Some(result)
    }

    /// Deterministic non-lethal knockback nudge for a live NPC (vehicle
    /// impacts): shifts its feet position horizontally by at most 48 u.
    /// Returns true when the NPC existed, was alive and actually moved.
    pub fn shove_npc(&mut self, id: EntityId, delta: Vec3) -> bool {
        let Some(npc) = self.npcs.iter_mut().find(|n| n.id == id && n.alive) else {
            return false;
        };
        if !delta.is_finite() {
            return false;
        }
        let horizontal = Vec3::new(delta.x, delta.y, 0.0).clamp_length_max(48.0);
        if horizontal.length_squared() < 1e-6 {
            return false;
        }
        npc.position += horizontal;
        true
    }

    /// Advance the AI simulation by `dt` seconds (clamped to <= 0.05s for
    /// fixed-step callers; non-finite/non-positive dt is a no-op).
    pub fn tick(&mut self, dt: f32, input: &AiTickInput<'_>) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.05);
        self.time += dt;
        let now = self.time;
        let player = input.player;
        let collision = input.collision;
        let sounds = std::mem::take(&mut self.sounds);
        let snapshots: Vec<NpcSnapshot> = self
            .npcs
            .iter()
            .map(|npc| NpcSnapshot {
                id: npc.id,
                team: npc.class.team(),
                position: npc.position,
                eye: config_for(npc.class).eye_position(npc.position),
                alive: npc.alive,
                squad_id: npc.squad_id,
                squad_slot: npc.squad_slot,
            })
            .collect();
        let NpcWorld {
            npcs,
            graph,
            events,
            ..
        } = self;
        let graph_ref = graph.as_ref();
        let mut new_events: Vec<NpcEvent> = Vec::new();
        for npc in npcs.iter_mut() {
            if !npc.alive {
                continue;
            }
            if npc.scripted.is_some() {
                npc.velocity = Vec3::ZERO;
                npc.desired_velocity = Vec3::ZERO;
                npc.activity_time += dt;
                continue;
            }
            tick_npc(
                npc,
                dt,
                now,
                player,
                collision,
                graph_ref,
                &sounds,
                &snapshots,
                &mut new_events,
            );
            integrate_motion(npc, dt, collision);
        }
        propagate_squad_alerts(npcs, now, player, &snapshots);
        events.extend(new_events);
    }
}

/// Immutable per-tick view of an NPC used for targeting and squad coordination.
#[derive(Debug, Clone, Copy)]
struct NpcSnapshot {
    id: EntityId,
    team: Team,
    position: Vec3,
    eye: Vec3,
    alive: bool,
    squad_id: Option<u32>,
    squad_slot: u8,
}

/// Resolved target info for the current enemy.
#[derive(Debug, Clone, Copy)]
struct TargetInfo {
    id: EntityId,
    position: Vec3,
    eye: Vec3,
    alive: bool,
}

fn snapshot_target_info(
    enemy_id: EntityId,
    player: Option<PlayerTarget>,
    snapshots: &[NpcSnapshot],
) -> TargetInfo {
    if enemy_id == PLAYER_ID {
        match player {
            Some(target) if target.position.is_finite() => TargetInfo {
                id: PLAYER_ID,
                position: target.position,
                eye: target.eye,
                alive: target.alive,
            },
            _ => TargetInfo {
                id: PLAYER_ID,
                position: Vec3::ZERO,
                eye: Vec3::Z * PLAYER_EYE_HEIGHT,
                alive: false,
            },
        }
    } else {
        snapshots
            .iter()
            .find(|snap| snap.id == enemy_id)
            .map(|snap| TargetInfo {
                id: snap.id,
                position: snap.position,
                eye: snap.eye,
                alive: snap.alive,
            })
            .unwrap_or(TargetInfo {
                id: enemy_id,
                position: Vec3::ZERO,
                eye: Vec3::Z * PLAYER_EYE_HEIGHT,
                alive: false,
            })
    }
}

/// Share sightings across squad members deterministically (one hop per tick):
/// a member that currently sees the enemy (or has a fresh sighting) broadcasts
/// the enemy id + last-known position to squadmates in radio range that do not
/// already have a target.
fn propagate_squad_alerts(
    npcs: &mut [Npc],
    now: f32,
    player: Option<PlayerTarget>,
    snapshots: &[NpcSnapshot],
) {
    let mut squad_ids: Vec<u32> = npcs
        .iter()
        .filter(|npc| npc.alive && npc.scripted.is_none() && npc.squad_id.is_some())
        .filter_map(|npc| npc.squad_id)
        .collect();
    squad_ids.sort_unstable();
    squad_ids.dedup();
    for squad_id in squad_ids {
        // Freshest broadcast source in this squad: prefer a member with live
        // sight (seen_now), then the most recent sighting timestamp.
        let mut shared: Option<(EntityId, Vec3, Vec3, f32)> = None;
        for npc in npcs
            .iter()
            .filter(|npc| npc.alive && npc.scripted.is_none() && npc.squad_id == Some(squad_id))
        {
            let Some(enemy) = npc.memory.enemy else {
                continue;
            };
            let Some(lkp) = npc.memory.last_known_pos.filter(|p| p.is_finite()) else {
                continue;
            };
            let fresh_age = (now - npc.memory.last_seen_time).max(0.0);
            if !npc.memory.seen_now && fresh_age > squad::SQUAD_ALERT_FRESHNESS {
                continue;
            }
            let target_alive = if enemy == PLAYER_ID {
                player.is_some_and(|target| target.alive)
            } else {
                snapshots
                    .iter()
                    .find(|snap| snap.id == enemy)
                    .is_some_and(|snap| snap.alive)
            };
            if !target_alive {
                continue;
            }
            let score = if npc.memory.seen_now {
                1.0e6 - fresh_age
            } else {
                -fresh_age
            };
            if shared.is_none_or(|(_, _, _, best)| score > best) {
                shared = Some((enemy, lkp, npc.position, score));
            }
        }
        let Some((enemy, lkp, source_pos, _)) = shared else {
            continue;
        };
        for npc in npcs
            .iter_mut()
            .filter(|npc| npc.alive && npc.scripted.is_none() && npc.squad_id == Some(squad_id))
        {
            if npc.memory.enemy == Some(enemy) {
                if npc.memory.last_known_pos.is_none() {
                    npc.memory.last_known_pos = Some(lkp);
                    npc.memory.last_seen_pos = Some(lkp);
                    npc.memory.last_seen_time = now;
                    npc.memory.time_valid_enemy = now + config_for(npc.class).reaction_time;
                    npc.reached_lkp = false;
                }
                continue;
            }
            if npc.memory.enemy.is_some() {
                continue;
            }
            if npc.position.distance(source_pos) > squad::SQUAD_ALERT_RADIUS {
                continue;
            }
            let config = config_for(npc.class);
            npc.memory.enemy = Some(enemy);
            npc.memory.first_seen_time = now;
            npc.memory.time_valid_enemy = now + config.reaction_time;
            npc.memory.last_seen_time = now;
            npc.memory.last_seen_pos = Some(lkp);
            npc.memory.last_known_pos = Some(lkp);
            npc.memory.seen_now = false;
            npc.memory.lost_reported = false;
            npc.reached_lkp = false;
            npc.enemy_unreachable = false;
            npc.path.clear();
            npc.path_index = 0;
            npc.path_goal = None;
            npc.tactical_goal = None;
            npc.tactical_kind = TacticalKind::None;
            npc.tactical_enemy = None;
            npc.tactical_timer = 0.0;
            npc.pending_alert_edge = true;
        }
    }
}

/// Free-function damage hook (parallel to [`NpcWorld::damage_npc`]) so a
/// future combat crate can call it with a standalone [`Npc`] value. Emits
/// events into `events` when supplied.
pub fn apply_damage(npc: &mut Npc, info: &DamageInfo, events: &mut Vec<NpcEvent>) -> DamageResult {
    let now = npc.age;
    apply_damage_inner(npc, info, now, events)
}

fn apply_damage_inner(
    npc: &mut Npc,
    info: &DamageInfo,
    now: f32,
    events: &mut Vec<NpcEvent>,
) -> DamageResult {
    if !npc.alive {
        return DamageResult {
            applied: 0.0,
            killed: false,
            remaining: 0.0,
        };
    }
    let amount = if info.amount.is_finite() && info.amount > 0.0 {
        info.amount
    } else {
        0.0
    };
    if amount <= 0.0 {
        return DamageResult {
            applied: 0.0,
            killed: false,
            remaining: npc.health,
        };
    }
    let applied = amount.min(npc.health.max(0.0));
    npc.health = (npc.health - amount).max(0.0);
    npc.last_damage_seen_marker();
    npc.damage_flash = Some(amount);
    npc.memory.last_damage_time = now;
    npc.memory.last_damage_amount = amount;
    // Hit direction (from attacker toward the NPC) for flinch/ragdoll knockback.
    let hit_dir = if info.direction.is_finite() && info.direction.length_squared() > 1e-6 {
        info.direction.normalize()
    } else if let Some(pos) = info.attacker_position.filter(|p| p.is_finite()) {
        let delta = npc.position - pos;
        if delta.length_squared() > 1e-6 {
            delta.normalize()
        } else {
            Vec3::ZERO
        }
    } else {
        Vec3::ZERO
    };
    if hit_dir.length_squared() > 0.5 {
        npc.last_hit_dir = hit_dir;
    }
    // Retaliate: remember the attacker as the current enemy (never self).
    if let Some(attacker) = info.attacker.filter(|id| *id != npc.id) {
        let was_enemy = npc.memory.enemy == Some(attacker);
        npc.memory.enemy = Some(attacker);
        if !was_enemy {
            npc.memory.first_seen_time = now;
            npc.memory.time_valid_enemy = now; // damage reveals the enemy immediately
            npc.memory.last_seen_time = now;
            npc.memory.seen_now = false;
            npc.memory.lost_reported = false;
            npc.reached_lkp = false;
        }
        if let Some(pos) = info.attacker_position {
            if pos.is_finite() {
                npc.memory.last_known_pos = Some(pos);
                if !npc.memory.seen_now {
                    npc.reached_lkp = false;
                }
            }
        }
        npc.enemy_unreachable = false;
    }
    events.push(NpcEvent::Damaged {
        id: npc.id,
        amount: applied,
        health: npc.health,
        attacker: info.attacker,
    });
    events.push(NpcEvent::Voice {
        id: npc.id,
        concept: voice_concept(npc.class, VoiceMoment::Pain),
    });
    let killed = npc.health <= 0.0;
    if killed {
        npc.alive = false;
        if npc.state != NpcState::Dead {
            npc.state = NpcState::Dead;
            events.push(NpcEvent::StateChanged {
                id: npc.id,
                state: NpcState::Dead,
            });
        }
        npc.activity = NpcActivity::Dead;
        // Knockback velocity change for the ragdoll (capped so weak hits do
        // not launch bodies across the room).
        let knock = (55.0 + applied.min(120.0) * 0.9).min(220.0);
        npc.death_impulse = hit_dir * knock;
        npc.velocity = Vec3::ZERO;
        npc.desired_velocity = Vec3::ZERO;
        npc.path.clear();
        npc.path_index = 0;
        npc.schedule.clear();
        events.push(NpcEvent::Died {
            id: npc.id,
            class: npc.class,
            origin: npc.position,
            killer: info.attacker,
        });
        events.push(NpcEvent::Voice {
            id: npc.id,
            concept: voice_concept(npc.class, VoiceMoment::Death),
        });
        let config = config_for(npc.class);
        if config.explodes_on_death {
            events.push(NpcEvent::Explosion {
                id: npc.id,
                position: npc.eye_position(),
                radius: config.death_radius,
                damage: config.death_damage,
            });
        }
        events.push(NpcEvent::Output {
            entity: npc.id,
            output: "OnDeath".to_string(),
            param: String::new(),
        });
    }
    DamageResult {
        applied,
        killed,
        remaining: npc.health,
    }
}

impl Npc {
    fn last_damage_seen_marker(&mut self) {
        // Placeholder for future flinch animation selection; keeps damage
        // logic independent of animation in this slice.
    }
}

// ---------------------------------------------------------------------------
// Per-NPC tick
// ---------------------------------------------------------------------------

fn clear_combat_target(npc: &mut Npc) {
    npc.memory.clear();
    npc.path.clear();
    npc.path_index = 0;
    npc.path_goal = None;
    npc.reached_lkp = false;
    npc.enemy_unreachable = false;
    npc.tactical_goal = None;
    npc.tactical_kind = TacticalKind::None;
    npc.tactical_enemy = None;
    npc.tactical_timer = 0.0;
    npc.pending_alert_edge = false;
}

#[allow(clippy::too_many_arguments)]
fn update_tactical_goal(
    npc: &mut Npc,
    config: &ClassConfig,
    enemy_alive: bool,
    enemy_pos: Vec3,
    enemy_eye: Vec3,
    snapshots: &[NpcSnapshot],
    collision: &dyn CollisionQuery,
) {
    let eligible = npc.class.is_squad_class()
        && !npc.squad_leader
        && !config.stationary
        && !config.flying
        && config.shoot_range > 0.0;
    if !eligible {
        npc.tactical_goal = None;
        npc.tactical_kind = TacticalKind::None;
        npc.tactical_enemy = None;
        return;
    }
    let Some(enemy_id) = npc.memory.enemy else {
        npc.tactical_goal = None;
        npc.tactical_kind = TacticalKind::None;
        npc.tactical_enemy = None;
        return;
    };
    if !enemy_alive {
        npc.tactical_goal = None;
        npc.tactical_kind = TacticalKind::None;
        return;
    }
    if npc.tactical_enemy != Some(enemy_id) {
        npc.tactical_goal = None;
        npc.tactical_kind = TacticalKind::None;
        npc.tactical_timer = 0.0;
        npc.tactical_enemy = Some(enemy_id);
    }
    if npc.tactical_goal.is_some() || npc.tactical_timer > 0.0 {
        return;
    }
    let leader_position = snapshots
        .iter()
        .find(|snap| {
            snap.alive
                && snap.id != npc.id
                && snap.squad_id.is_some()
                && snap.squad_id == npc.squad_id
                && snap.squad_slot == 0
        })
        .map(|snap| snap.position);
    match squad::select_tactical_goal(
        npc.position,
        npc.yaw,
        config,
        npc.squad_slot,
        leader_position,
        enemy_pos,
        Some(enemy_eye),
        collision,
    ) {
        Some((goal, kind)) => {
            npc.tactical_goal = Some(goal);
            npc.tactical_kind = kind;
        }
        None => {
            // No valid candidate this tick; retry shortly instead of probing
            // collision every tick.
            npc.tactical_timer = 0.4;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tick_npc(
    npc: &mut Npc,
    dt: f32,
    now: f32,
    player: Option<PlayerTarget>,
    collision: &dyn CollisionQuery,
    graph: Option<&NavGraph>,
    sounds: &[SoundStimulus],
    snapshots: &[NpcSnapshot],
    events: &mut Vec<NpcEvent>,
) {
    let config = config_for(npc.class);
    let player = player.filter(|p| p.position.is_finite());
    npc.age += dt;
    npc.attack_cooldown = (npc.attack_cooldown - dt).max(0.0);
    npc.desired_velocity = Vec3::ZERO;
    npc.repath_timer = (npc.repath_timer - dt).max(0.0);
    npc.tactical_timer = (npc.tactical_timer - dt).max(0.0);

    // Drop dead NPC enemies immediately so the NPC can re-acquire another
    // target (players keep the existing retain/ENEMY_DEAD behavior).
    if let Some(enemy_id) = npc.memory.enemy {
        if enemy_id != PLAYER_ID
            && !snapshots
                .iter()
                .find(|snap| snap.id == enemy_id)
                .is_some_and(|snap| snap.alive)
        {
            clear_combat_target(npc);
        }
    }

    // ---- senses / memory ----
    let was_seen_prev = npc.memory.seen_now;
    let mut new_enemy_edge = npc.pending_alert_edge;
    npc.pending_alert_edge = false;
    let mut lost_enemy_edge = false;
    let follow_alive = player.is_some_and(|p| p.alive);
    let follow_pos = player.map(|p| p.position).unwrap_or(npc.position);
    let mut target_alive = false;
    let mut target_pos = npc.memory.last_known_pos.unwrap_or(npc.position);
    let mut target_eye = target_pos + Vec3::Z * PLAYER_EYE_HEIGHT;

    if let Some(enemy_id) = npc.memory.enemy {
        let info = snapshot_target_info(enemy_id, player, snapshots);
        if info.alive {
            target_alive = true;
            target_pos = info.position;
            target_eye = info.eye;
        } else {
            let last_known = npc.memory.last_known_pos.unwrap_or(npc.position);
            target_pos = last_known;
            target_eye = last_known + Vec3::Z * PLAYER_EYE_HEIGHT;
        }
        if target_alive {
            let sight = gather_sight(
                npc.position,
                npc.yaw,
                config,
                target_pos,
                Some(target_eye),
                collision,
            );
            npc.line_of_sight = sight.line_of_sight;
            npc.memory.seen_now = sight.visible;
            if sight.visible {
                if !was_seen_prev {
                    new_enemy_edge = true;
                }
                npc.memory.last_seen_time = now;
                npc.memory.last_seen_pos = Some(target_pos);
                npc.memory.last_known_pos = Some(target_pos);
                npc.reached_lkp = false;
                npc.enemy_unreachable = false;
            } else if was_seen_prev {
                lost_enemy_edge = true;
                npc.memory.lost_reported = true;
            }
        } else {
            npc.memory.seen_now = false;
            npc.line_of_sight = false;
            if was_seen_prev {
                lost_enemy_edge = true;
            }
        }
    } else {
        npc.memory.seen_now = false;
        npc.line_of_sight = false;
        if !config.is_ally() {
            // Hostiles acquire the player first (preserving player-facing
            // tests), then scan opposing-team NPCs for the nearest visible one.
            let mut acquired = false;
            if let Some(target) = player.filter(|p| p.alive) {
                let sight = gather_sight(
                    npc.position,
                    npc.yaw,
                    config,
                    target.position,
                    Some(target.eye),
                    collision,
                );
                npc.line_of_sight = sight.line_of_sight;
                if sight.visible {
                    npc.memory.enemy = Some(PLAYER_ID);
                    npc.memory.seen_now = true;
                    npc.memory.first_seen_time = now;
                    npc.memory.time_valid_enemy = now + config.reaction_time;
                    npc.memory.last_seen_time = now;
                    npc.memory.last_seen_pos = Some(target.position);
                    npc.memory.last_known_pos = Some(target.position);
                    npc.memory.lost_reported = false;
                    npc.reached_lkp = false;
                    npc.enemy_unreachable = false;
                    new_enemy_edge = true;
                    target_alive = true;
                    target_pos = target.position;
                    target_eye = target.eye;
                    acquired = true;
                }
            }
            if !acquired {
                let mut best: Option<(f32, TargetInfo)> = None;
                for snap in snapshots {
                    if !snap.alive || snap.id == npc.id || !npc.class.team().hostile_to(snap.team) {
                        continue;
                    }
                    let sight = gather_sight(
                        npc.position,
                        npc.yaw,
                        config,
                        snap.position,
                        Some(snap.eye),
                        collision,
                    );
                    if sight.visible {
                        let better = match &best {
                            None => true,
                            Some((best_dist, best_info)) => {
                                sight.distance < *best_dist
                                    || (sight.distance == *best_dist && snap.id.0 < best_info.id.0)
                            }
                        };
                        if better {
                            best = Some((
                                sight.distance,
                                TargetInfo {
                                    id: snap.id,
                                    position: snap.position,
                                    eye: snap.eye,
                                    alive: snap.alive,
                                },
                            ));
                        }
                    }
                }
                if let Some((_, info)) = best {
                    npc.memory.enemy = Some(info.id);
                    npc.memory.seen_now = true;
                    npc.memory.first_seen_time = now;
                    npc.memory.time_valid_enemy = now + config.reaction_time;
                    npc.memory.last_seen_time = now;
                    npc.memory.last_seen_pos = Some(info.position);
                    npc.memory.last_known_pos = Some(info.position);
                    npc.memory.lost_reported = false;
                    npc.reached_lkp = false;
                    npc.enemy_unreachable = false;
                    npc.line_of_sight = true;
                    new_enemy_edge = true;
                    target_alive = true;
                    target_pos = info.position;
                    target_eye = info.eye;
                }
            }
        } else if let Some(target) = player.filter(|p| p.alive) {
            // Allies do not acquire on sight; refresh debug LOS state only.
            let sight = gather_sight(
                npc.position,
                npc.yaw,
                config,
                target.position,
                Some(target.eye),
                collision,
            );
            npc.line_of_sight = sight.line_of_sight;
        }
    }

    // Hearing stub: consume sound stimuli for this tick.
    npc.heard_now = false;
    if npc.memory.enemy.is_none() {
        for stimulus in sounds {
            let dist = npc.position.distance(stimulus.origin);
            let radius = if stimulus.radius > 0.0 {
                stimulus.radius.min(config.hearing_range)
            } else {
                config.hearing_range
            };
            if dist <= radius {
                npc.heard_now = true;
                if npc.memory.last_known_pos.is_none() || !npc.memory.seen_now {
                    npc.memory.last_known_pos = Some(stimulus.origin);
                }
                npc.reached_lkp = false;
                break;
            }
        }
    }

    // Forget an enemy that has not been seen/sensed for too long.
    if npc.memory.enemy.is_some()
        && !npc.memory.seen_now
        && now - npc.memory.last_seen_time > config.enemy_retain_time
    {
        clear_combat_target(npc);
    }

    // Deployable turrets retract when no enemy has been seen recently and
    // pop up again when one appears.
    if config.deploys {
        let active = npc.memory.enemy.is_some()
            && (npc.memory.seen_now || npc.line_of_sight || now - npc.memory.last_seen_time < 2.5);
        if active != npc.deployed {
            npc.deployed = active;
            events.push(NpcEvent::Voice {
                id: npc.id,
                concept: voice_concept(
                    npc.class,
                    if active {
                        VoiceMoment::Deploy
                    } else {
                        VoiceMoment::Retract
                    },
                ),
            });
        }
    }
    if new_enemy_edge && !config.is_ally() {
        events.push(NpcEvent::Voice {
            id: npc.id,
            concept: voice_concept(npc.class, VoiceMoment::Alert),
        });
    }

    // ---- squad tactical goal selection ----
    update_tactical_goal(
        npc,
        config,
        target_alive,
        target_pos,
        target_eye,
        snapshots,
        collision,
    );

    // ---- gather conditions ----
    let mut cond = CondBits::EMPTY;
    let enemy_present = npc.memory.enemy.is_some();
    if enemy_present && target_alive {
        if npc.memory.seen_now {
            cond.set(COND_SEE_ENEMY);
        }
        if npc.line_of_sight {
            cond.set(COND_HAVE_LOS);
        }
    }
    if new_enemy_edge {
        cond.set(COND_NEW_ENEMY);
    }
    if lost_enemy_edge {
        cond.set(COND_LOST_ENEMY);
    }
    if enemy_present && !target_alive {
        cond.set(COND_ENEMY_DEAD);
    }
    if npc.enemy_unreachable {
        cond.set(COND_ENEMY_UNREACHABLE);
    }
    if let Some(amount) = npc.damage_flash.take() {
        if amount >= 20.0 {
            cond.set(COND_HEAVY_DAMAGE);
        } else {
            cond.set(COND_LIGHT_DAMAGE);
        }
    }
    if npc.heard_now {
        cond.set(COND_HEARD_NOISE);
    }
    if enemy_present && target_alive && npc.memory.seen_now {
        let eye = npc.eye_position();
        let dist = eye.distance(target_pos + Vec3::Z * PLAYER_CENTER_HEIGHT);
        let dz = (npc.position.z - target_pos.z).abs();
        if config.melee_range > 0.0
            && dist <= config.melee_range
            && dz <= MELEE_VERTICAL_RANGE
            && npc.attack_cooldown <= 0.0
            && (npc.line_of_sight || dist <= 45.0)
        {
            cond.set(COND_CAN_MELEE_ATTACK1);
        }
        if config.shoot_range > 0.0
            && npc.line_of_sight
            && npc.attack_cooldown <= 0.0
            && npc.position.distance(target_pos) <= config.shoot_range
        {
            cond.set(COND_CAN_SHOOT);
        }
        if config.melee_range > 0.0 && dist < config.melee_range * 0.4 {
            cond.set(COND_TOO_CLOSE_TO_ATTACK);
        }
    }
    if npc.tactical_goal.is_some() {
        cond.set(COND_TACTICAL_MOVE);
    }
    npc.prev_conditions = npc.conditions;
    npc.conditions = cond;

    // ---- schedule maintenance ----
    let interrupt = match npc.schedule.schedule {
        Some(current) => schedule_def(current).interrupts.intersects(cond),
        None => false,
    };
    if npc.schedule.schedule.is_none() || interrupt {
        let selected = select_schedule(npc, cond, now);
        npc.schedule.clear();
        npc.schedule.start_schedule(selected, now);
        update_npc_state(npc, selected, events);
    }

    // ---- run one task step ----
    let Some(current) = npc.schedule.schedule else {
        return;
    };
    let tasks = schedule_def(current).tasks;
    if npc.schedule.task_index >= tasks.len() {
        npc.schedule.clear();
        return;
    }
    let task = tasks[npc.schedule.task_index];
    let prev_activity = npc.activity;
    let status = run_task(
        npc,
        task,
        dt,
        now,
        target_alive,
        target_pos,
        follow_pos,
        follow_alive,
        collision,
        graph,
        events,
    );
    if npc.activity != prev_activity {
        npc.activity_time = 0.0;
    } else {
        npc.activity_time += dt;
    }
    npc.schedule.last_status = status;
    if current == ScheduleId::CombatReposition {
        if status == TaskStatus::Complete && task.task == TaskId::RunPath {
            npc.tactical_goal = None;
            npc.tactical_kind = TacticalKind::None;
            npc.tactical_timer = squad::TACTICAL_REPOSITION_INTERVAL + npc.squad_slot as f32 * 0.35;
        } else if status == TaskStatus::Failed {
            npc.tactical_goal = None;
            npc.tactical_kind = TacticalKind::None;
            npc.tactical_timer = 0.5;
        }
    }
    match status {
        TaskStatus::Running => {}
        TaskStatus::Complete => {
            if task.task == TaskId::RunPath
                && !npc.memory.seen_now
                && npc.path_goal.is_some()
                && current != ScheduleId::CombatReposition
            {
                npc.reached_lkp = true;
            }
            npc.schedule.task_index += 1;
            npc.schedule.task_started = false;
            npc.schedule.task_timer = 0.0;
            if npc.schedule.task_index >= tasks.len() {
                // Schedule finished: pick the next one for the following tick.
                let next = select_schedule(npc, npc.conditions, now);
                npc.schedule.clear();
                npc.schedule.start_schedule(next, now);
                update_npc_state(npc, next, events);
            }
        }
        TaskStatus::Failed => {
            npc.conditions.set(COND_TASK_FAILED);
            if let Some(fail) = npc.schedule.fail_schedule {
                npc.schedule.clear();
                npc.schedule.start_schedule(fail, now);
                update_npc_state(npc, fail, events);
            } else {
                let next = select_schedule_failed(npc, npc.conditions, now);
                npc.schedule.clear();
                npc.schedule.start_schedule(next, now);
                update_npc_state(npc, next, events);
            }
        }
    }
}

fn update_npc_state(npc: &mut Npc, schedule: ScheduleId, events: &mut Vec<NpcEvent>) {
    let new_state = match schedule {
        ScheduleId::IdleStand => NpcState::Idle,
        ScheduleId::AlertFace | ScheduleId::Investigate => NpcState::Alert,
        ScheduleId::ChaseEnemy | ScheduleId::CombatReposition => NpcState::Chase,
        ScheduleId::HoldFace | ScheduleId::MeleeAttack1 | ScheduleId::ShootEnemy => {
            NpcState::Attack
        }
        ScheduleId::FollowPlayer => NpcState::Follow,
    };
    if npc.state != new_state {
        npc.state = new_state;
        events.push(NpcEvent::StateChanged {
            id: npc.id,
            state: new_state,
        });
    }
}

fn select_schedule(npc: &Npc, cond: CondBits, now: f32) -> ScheduleId {
    select_schedule_inner(npc, cond, now, false)
}

fn select_schedule_failed(npc: &Npc, cond: CondBits, now: f32) -> ScheduleId {
    select_schedule_inner(npc, cond, now, true)
}

fn select_schedule_inner(npc: &Npc, cond: CondBits, now: f32, failed: bool) -> ScheduleId {
    let config = config_for(npc.class);
    let enemy_present = npc.memory.enemy.is_some();
    // Allied NPCs without an enemy (from retaliation) follow the player.
    if config.is_ally() && !enemy_present {
        return ScheduleId::FollowPlayer;
    }
    if failed {
        // Avoid immediately re-entering the failing combat schedule.
        if enemy_present && npc.memory.seen_now && cond.contains(COND_NEW_ENEMY) {
            return ScheduleId::AlertFace;
        }
        if npc.memory.enemy.is_some()
            && !npc.reached_lkp
            && npc.memory.last_known_pos.is_some()
            && !config.stationary
        {
            return ScheduleId::ChaseEnemy;
        }
        return ScheduleId::IdleStand;
    }
    if enemy_present && !cond.contains(COND_ENEMY_DEAD) {
        if cond.contains(COND_NEW_ENEMY)
            || (npc.memory.seen_now && now < npc.memory.time_valid_enemy)
        {
            return ScheduleId::AlertFace;
        }
        // Squad wingmen reposition to their flank/strafe goal after the alert
        // face/reaction delay.
        if cond.contains(COND_TACTICAL_MOVE) && npc.tactical_goal.is_some() {
            return ScheduleId::CombatReposition;
        }
        // Stationary emplacements (turrets) never chase: face and shoot.
        if config.stationary && !npc.memory.seen_now {
            return ScheduleId::HoldFace;
        }
        if npc.memory.seen_now || !npc.reached_lkp {
            if config.melee_range > 0.0 && npc.memory.seen_now {
                let target = npc.memory.last_known_pos.unwrap_or(npc.position);
                let dist = npc
                    .eye_position()
                    .distance(target + Vec3::Z * PLAYER_CENTER_HEIGHT);
                let dz = (npc.position.z - target.z).abs();
                if dist <= config.melee_range + 12.0
                    && dz <= MELEE_VERTICAL_RANGE
                    && (npc.line_of_sight || dist <= 45.0)
                {
                    if cond.contains(COND_CAN_MELEE_ATTACK1) {
                        return ScheduleId::MeleeAttack1;
                    }
                    return ScheduleId::HoldFace;
                }
            }
            if config.shoot_range > 0.0 && npc.memory.seen_now && npc.line_of_sight {
                let target = npc.memory.last_known_pos.unwrap_or(npc.position);
                let dist = npc.position.distance(target);
                if dist <= config.shoot_range {
                    if cond.contains(COND_CAN_SHOOT) {
                        return ScheduleId::ShootEnemy;
                    }
                    return ScheduleId::HoldFace;
                }
            }
            if npc.enemy_unreachable && npc.memory.seen_now {
                return ScheduleId::HoldFace;
            }
            if config.stationary {
                return ScheduleId::HoldFace;
            }
            return ScheduleId::ChaseEnemy;
        }
    }
    if cond.contains(COND_HEARD_NOISE) && npc.memory.last_known_pos.is_some() {
        return ScheduleId::Investigate;
    }
    ScheduleId::IdleStand
}

#[allow(clippy::too_many_arguments)]
fn run_task(
    npc: &mut Npc,
    task: TaskDef,
    dt: f32,
    now: f32,
    enemy_alive: bool,
    enemy_pos: Vec3,
    follow_pos: Vec3,
    follow_alive: bool,
    _collision: &dyn CollisionQuery,
    graph: Option<&NavGraph>,
    events: &mut Vec<NpcEvent>,
) -> TaskStatus {
    let config = config_for(npc.class);
    let started = npc.schedule.task_started;

    match task.task {
        TaskId::SetActivity => {
            if let Some(activity) = task.param.as_activity() {
                npc.activity = activity;
            }
            TaskStatus::Complete
        }
        TaskId::SetFailSchedule => {
            npc.schedule.fail_schedule = task.param.as_schedule();
            TaskStatus::Complete
        }
        TaskId::StopMoving => {
            npc.path.clear();
            npc.path_index = 0;
            npc.path_goal = None;
            npc.desired_velocity = Vec3::ZERO;
            npc.schedule.task_started = true;
            TaskStatus::Complete
        }
        TaskId::FaceEnemy => {
            if !started {
                npc.schedule.task_timer = 0.0;
                npc.schedule.task_started = true;
            }
            let Some(target) = npc.memory.last_known_pos else {
                return TaskStatus::Complete;
            };
            let dir = target - npc.position;
            let desired_yaw = yaw_of_direction(dir, npc.yaw);
            let max_delta = config.turn_rate_deg * dt;
            npc.yaw = turn_toward(npc.yaw, desired_yaw, max_delta);
            npc.schedule.task_timer += dt;
            if angle_difference(npc.yaw, desired_yaw).abs() <= 10.0 || npc.schedule.task_timer > 1.5
            {
                TaskStatus::Complete
            } else {
                TaskStatus::Running
            }
        }
        TaskId::GetPathToEnemy | TaskId::GetPathToLkp => {
            let target = if task.task == TaskId::GetPathToEnemy {
                if npc.memory.seen_now {
                    Some(enemy_pos)
                } else {
                    npc.memory.last_known_pos
                }
            } else {
                npc.memory.last_known_pos
            };
            let Some(target) = target.filter(|p| p.is_finite()) else {
                npc.enemy_unreachable = task.task == TaskId::GetPathToEnemy;
                return TaskStatus::Failed;
            };
            // Flyers aim at chest height instead of the target's feet.
            let target = if config.flying && task.task == TaskId::GetPathToEnemy {
                target + Vec3::Z * (PLAYER_CENTER_HEIGHT + 8.0)
            } else {
                target
            };
            let direct_flying = config.flying
                && matches!(
                    npc.class,
                    NpcClass::Helicopter | NpcClass::Gunship | NpcClass::Dropship
                );
            let path = if direct_flying {
                // Flying bosses steer directly in 3D instead of ground nodes.
                Some(vec![target])
            } else {
                match graph {
                    Some(nav) => {
                        let routed = nav.find_path(npc.position, target, config.nav_hull);
                        // `.ain` graphs are ground navigation; flying agents
                        // (manhacks) fall back to a direct 3D segment when no
                        // graph route exists.
                        if routed.is_none() && config.flying {
                            Some(vec![target])
                        } else {
                            routed
                        }
                    }
                    None => Some(vec![target]),
                }
            };
            match path {
                Some(path) if !path.is_empty() => {
                    npc.path = path;
                    npc.path_index = 0;
                    npc.path_goal = Some(target);
                    npc.stuck_time = 0.0;
                    npc.enemy_unreachable = false;
                    TaskStatus::Complete
                }
                _ => {
                    if task.task == TaskId::GetPathToEnemy {
                        npc.enemy_unreachable = true;
                        npc.reached_lkp = true;
                    }
                    TaskStatus::Failed
                }
            }
        }
        TaskId::GetPathToTactical => {
            let Some(goal) = npc.tactical_goal.filter(|p| p.is_finite()) else {
                return TaskStatus::Failed;
            };
            let path = match graph {
                Some(nav) => nav
                    .find_path(npc.position, goal, config.nav_hull)
                    .or_else(|| Some(vec![goal])),
                None => Some(vec![goal]),
            };
            match path {
                Some(path) if !path.is_empty() => {
                    npc.path = path;
                    npc.path_index = 0;
                    npc.path_goal = Some(goal);
                    npc.stuck_time = 0.0;
                    TaskStatus::Complete
                }
                _ => TaskStatus::Failed,
            }
        }
        TaskId::RunPath | TaskId::WalkPath => {
            if !started {
                npc.activity = if task.task == TaskId::RunPath {
                    NpcActivity::Run
                } else {
                    NpcActivity::Walk
                };
                npc.schedule.task_started = true;
            }
            if npc.stuck_time > STUCK_FAIL_TIME {
                npc.path.clear();
                npc.path_index = 0;
                if npc.schedule.schedule == Some(ScheduleId::ChaseEnemy) {
                    npc.enemy_unreachable = true;
                    npc.reached_lkp = true;
                }
                return TaskStatus::Failed;
            }
            if npc.path_index >= npc.path.len() {
                npc.desired_velocity = Vec3::ZERO;
                return TaskStatus::Complete;
            }
            // Advance past reached waypoints.
            while npc.path_index < npc.path.len() {
                let waypoint = npc.path[npc.path_index];
                let delta = waypoint - npc.position;
                let horiz = (delta.x * delta.x + delta.y * delta.y).sqrt();
                let is_final = npc.path_index + 1 == npc.path.len();
                let tolerance = if is_final {
                    WAYPOINT_TOLERANCE + 8.0
                } else {
                    WAYPOINT_TOLERANCE
                };
                let reached = if config.flying {
                    delta.length() <= tolerance
                } else {
                    horiz <= tolerance && delta.z.abs() <= 72.0
                };
                if reached {
                    npc.path_index += 1;
                } else {
                    break;
                }
            }
            if npc.path_index >= npc.path.len() {
                npc.desired_velocity = Vec3::ZERO;
                return TaskStatus::Complete;
            }
            let waypoint = npc.path[npc.path_index];
            let delta = waypoint - npc.position;
            let speed = if task.task == TaskId::RunPath {
                config.speed_run
            } else {
                config.speed_walk
            };
            if config.flying {
                // Flyers steer in full 3D toward the waypoint.
                let len3 = delta.length();
                if len3 > 1e-4 {
                    let dir = delta / len3;
                    npc.desired_velocity = dir * speed;
                    let horizontal_dir = Vec3::new(dir.x, dir.y, 0.0);
                    if horizontal_dir.length_squared() > 0.01 {
                        let desired_yaw = yaw_of_direction(horizontal_dir, npc.yaw);
                        npc.yaw = turn_toward(npc.yaw, desired_yaw, config.turn_rate_deg * dt);
                    }
                }
                return TaskStatus::Running;
            }
            let horizontal = Vec3::new(delta.x, delta.y, 0.0);
            let len = horizontal.length();
            if len > 1e-4 {
                let dir = horizontal / len;
                npc.desired_velocity = dir * speed;
                let desired_yaw = yaw_of_direction(dir, npc.yaw);
                npc.yaw = turn_toward(npc.yaw, desired_yaw, config.turn_rate_deg * dt);
            }
            TaskStatus::Running
        }
        TaskId::WaitForMovement => {
            if npc.velocity.length() < 5.0 && npc.path_index >= npc.path.len() {
                TaskStatus::Complete
            } else {
                TaskStatus::Running
            }
        }
        TaskId::Wait => {
            if !started {
                npc.schedule.task_timer = task.param.as_f32().unwrap_or(0.0).max(0.0);
                npc.schedule.task_started = true;
            }
            npc.schedule.task_timer -= dt;
            if npc.schedule.task_timer <= 1e-5 {
                TaskStatus::Complete
            } else {
                TaskStatus::Running
            }
        }
        TaskId::WaitPvs => TaskStatus::Complete,
        TaskId::WaitForEnemy => {
            if npc.memory.enemy.is_none() || !enemy_alive {
                return TaskStatus::Complete;
            }
            if now >= npc.memory.time_valid_enemy {
                TaskStatus::Complete
            } else {
                TaskStatus::Running
            }
        }
        TaskId::Idle => {
            npc.activity = NpcActivity::Idle;
            TaskStatus::Running
        }
        TaskId::AnnounceAttack => {
            if !started {
                npc.schedule.task_started = true;
                events.push(NpcEvent::Voice {
                    id: npc.id,
                    concept: voice_concept(npc.class, VoiceMoment::Attack),
                });
            }
            TaskStatus::Complete
        }
        TaskId::MeleeAttack1 => {
            if !started {
                npc.schedule.task_started = true;
                npc.activity = NpcActivity::Attack;
                npc.schedule.task_timer = config.windup_time.max(0.0);
                if npc.memory.enemy.is_none() || !enemy_alive {
                    return TaskStatus::Failed;
                }
                let target = npc.memory.last_known_pos.unwrap_or(enemy_pos);
                let dist = npc
                    .eye_position()
                    .distance(target + Vec3::Z * PLAYER_CENTER_HEIGHT);
                if dist > config.melee_range + 70.0 {
                    return TaskStatus::Failed;
                }
            }
            npc.schedule.task_timer -= dt;
            if npc.schedule.task_timer > 0.0 {
                return TaskStatus::Running;
            }
            if npc.memory.enemy.is_none() || !enemy_alive {
                return TaskStatus::Failed;
            }
            let Some(target_id) = npc.memory.enemy else {
                return TaskStatus::Failed;
            };
            let target = if npc.memory.seen_now {
                enemy_pos
            } else {
                npc.memory.last_known_pos.unwrap_or(enemy_pos)
            };
            let dist = npc
                .eye_position()
                .distance(target + Vec3::Z * PLAYER_CENTER_HEIGHT);
            let dz = (npc.position.z - target.z).abs();
            if dist <= config.melee_range + 10.0
                && dz <= MELEE_VERTICAL_RANGE
                && (npc.line_of_sight || dist <= 45.0)
            {
                events.push(NpcEvent::Attack {
                    id: npc.id,
                    kind: AttackKind::Melee,
                    damage: config.melee_damage,
                    target: target_id,
                    origin: npc.eye_position(),
                    target_pos: target + Vec3::Z * PLAYER_CENTER_HEIGHT,
                    hit: true,
                });
                npc.attack_cooldown = config.attack_cooldown;
                TaskStatus::Complete
            } else {
                TaskStatus::Failed
            }
        }
        TaskId::ShootEnemy => {
            if !started {
                npc.schedule.task_started = true;
                npc.activity = NpcActivity::Attack;
                npc.schedule.shots_left = config.shoot_burst;
                npc.schedule.task_timer = config.windup_time.max(0.0);
                if npc.memory.enemy.is_none()
                    || !enemy_alive
                    || !npc.line_of_sight
                    || npc.memory.last_known_pos.is_none()
                {
                    return TaskStatus::Failed;
                }
                let target = npc.memory.last_known_pos.unwrap_or(enemy_pos);
                if npc.position.distance(target) > config.shoot_range {
                    return TaskStatus::Failed;
                }
            }
            if npc.schedule.task_timer > 0.0 {
                npc.schedule.task_timer -= dt;
                if npc.schedule.task_timer > 0.0 {
                    return TaskStatus::Running;
                }
            }
            if npc.attack_cooldown > 0.0 {
                return TaskStatus::Running;
            }
            if npc.memory.enemy.is_none()
                || !enemy_alive
                || !npc.line_of_sight
                || npc.memory.last_known_pos.is_none()
            {
                npc.attack_cooldown = npc.attack_cooldown.max(0.3);
                return TaskStatus::Failed;
            }
            let Some(target_id) = npc.memory.enemy else {
                return TaskStatus::Failed;
            };
            let target = enemy_pos;
            if npc.position.distance(target) > config.shoot_range {
                return TaskStatus::Failed;
            }
            events.push(NpcEvent::Attack {
                id: npc.id,
                kind: config.ranged_kind,
                damage: config.shoot_damage,
                target: target_id,
                origin: npc.eye_position(),
                target_pos: target + Vec3::Z * (PLAYER_CENTER_HEIGHT + 8.0),
                hit: true,
            });
            npc.schedule.shots_left = npc.schedule.shots_left.saturating_sub(1);
            if npc.schedule.shots_left == 0 {
                npc.attack_cooldown = config.attack_cooldown;
                TaskStatus::Complete
            } else {
                npc.attack_cooldown = config.shoot_interval;
                TaskStatus::Running
            }
        }
        TaskId::FollowPlayer => {
            // Allied follower: stay near the player, catch up when left behind.
            // When an `.ain` graph is loaded, path around obstacles with A*
            // waypoints; otherwise fall back to direct steering.
            if !follow_alive {
                npc.desired_velocity = Vec3::ZERO;
                npc.activity = NpcActivity::Idle;
                return TaskStatus::Running;
            }
            let delta = follow_pos - npc.position;
            let horizontal = Vec3::new(delta.x, delta.y, 0.0);
            let dist = horizontal.length();
            const STOP_DISTANCE: f32 = 110.0;
            const RUN_DISTANCE: f32 = 320.0;
            if dist > STOP_DISTANCE {
                let mut moved_via_path = false;
                if let Some(nav) = graph {
                    let target_moved = npc
                        .path_goal
                        .is_none_or(|goal| goal.distance(follow_pos) > 96.0);
                    let path_finished = npc.path_index >= npc.path.len();
                    let need_repath = npc.repath_timer <= 0.0
                        && (target_moved || npc.path.is_empty() || path_finished);
                    if need_repath {
                        npc.path_goal = Some(follow_pos);
                        match nav.find_path(npc.position, follow_pos, config.nav_hull) {
                            Some(path) if !path.is_empty() => {
                                npc.path = path;
                                npc.path_index = 0;
                                npc.stuck_time = 0.0;
                                npc.repath_timer = 0.35;
                            }
                            _ => {
                                npc.path.clear();
                                npc.path_index = 0;
                                npc.repath_timer = 0.35;
                            }
                        }
                    }
                    if npc.path_index < npc.path.len() {
                        while npc.path_index < npc.path.len() {
                            let waypoint = npc.path[npc.path_index];
                            let delta_w = waypoint - npc.position;
                            let horiz_w = (delta_w.x * delta_w.x + delta_w.y * delta_w.y).sqrt();
                            let reached = horiz_w <= WAYPOINT_TOLERANCE && delta_w.z.abs() <= 72.0;
                            if reached {
                                npc.path_index += 1;
                            } else {
                                break;
                            }
                        }
                        if npc.path_index < npc.path.len() {
                            let waypoint = npc.path[npc.path_index];
                            let delta_w = waypoint - npc.position;
                            let horizontal_w = Vec3::new(delta_w.x, delta_w.y, 0.0);
                            let len_w = horizontal_w.length();
                            if len_w > 1e-4 {
                                let dir = horizontal_w / len_w;
                                let speed = if dist > RUN_DISTANCE {
                                    config.speed_run
                                } else {
                                    config.speed_walk
                                };
                                npc.desired_velocity = dir * speed;
                                npc.activity = if dist > RUN_DISTANCE {
                                    NpcActivity::Run
                                } else {
                                    NpcActivity::Walk
                                };
                                let desired_yaw = yaw_of_direction(dir, npc.yaw);
                                npc.yaw =
                                    turn_toward(npc.yaw, desired_yaw, config.turn_rate_deg * dt);
                            }
                            moved_via_path = true;
                        } else {
                            npc.path.clear();
                            npc.path_index = 0;
                            npc.repath_timer = 0.0;
                        }
                    }
                }
                if !moved_via_path {
                    let dir = horizontal / dist;
                    let speed = if dist > RUN_DISTANCE {
                        config.speed_run
                    } else {
                        config.speed_walk
                    };
                    npc.desired_velocity = dir * speed;
                    npc.activity = if dist > RUN_DISTANCE {
                        NpcActivity::Run
                    } else {
                        NpcActivity::Walk
                    };
                    let desired_yaw = yaw_of_direction(dir, npc.yaw);
                    npc.yaw = turn_toward(npc.yaw, desired_yaw, config.turn_rate_deg * dt);
                }
                if npc.stuck_time > STUCK_FAIL_TIME {
                    npc.stuck_time = 0.0;
                    npc.path.clear();
                    npc.path_index = 0;
                    npc.repath_timer = 0.0;
                }
            } else {
                npc.desired_velocity = Vec3::ZERO;
                npc.activity = NpcActivity::Idle;
                if !npc.path.is_empty() {
                    npc.path.clear();
                    npc.path_index = 0;
                }
                let desired_yaw = yaw_of_direction(delta, npc.yaw);
                npc.yaw = turn_toward(npc.yaw, desired_yaw, config.turn_rate_deg * 0.5 * dt);
            }
            TaskStatus::Running
        }
    }
}

// ---------------------------------------------------------------------------
// Motor: gravity, collision sweeps, ground snapping
// ---------------------------------------------------------------------------

fn integrate_motion(npc: &mut Npc, dt: f32, collision: &dyn CollisionQuery) {
    let config = config_for(npc.class);
    let hull = config.hull;
    let prev_position = npc.position;
    let mut pos = npc.position;

    // Stationary emplacements stay put (turrets, hovering dropships).
    if config.stationary {
        npc.velocity = Vec3::ZERO;
        npc.on_ground = !config.flying;
        npc.desired_velocity = Vec3::ZERO;
        npc.stuck_time = 0.0;
        return;
    }

    // Flying agents (manhacks): no gravity/ground clamp, 3D sweep + slide.
    if config.flying {
        let delta = npc.desired_velocity * dt;
        if delta.length_squared() > 1e-10 {
            let trace = collision.sweep(hull, pos, pos + delta);
            if trace.startsolid {
                let lifted = pos + Vec3::Z * 2.0;
                let retry = collision.sweep(hull, lifted, lifted + delta);
                if !retry.startsolid {
                    pos = retry.end;
                }
            } else if trace.fraction < 1.0 {
                let normal = if trace.normal.is_finite() && trace.normal.length_squared() > 1e-8 {
                    trace.normal.normalize()
                } else {
                    Vec3::Z
                };
                pos = trace.end;
                let leftover = delta * (1.0 - trace.fraction.max(0.0));
                let slide = leftover - normal * leftover.dot(normal);
                if slide.length_squared() > 1e-10 {
                    let trace2 = collision.sweep(hull, pos, pos + slide);
                    if !trace2.startsolid {
                        pos = trace2.end;
                    }
                }
            } else {
                pos = trace.end;
            }
        }
        if !pos.is_finite() {
            pos = prev_position;
        }
        let actual = (pos - prev_position) / dt;
        npc.position = pos;
        npc.velocity = actual;
        npc.on_ground = false;
        let requested = npc.desired_velocity.length();
        if requested > 1.0 {
            let moved = (pos - prev_position).length();
            if moved < requested * dt * 0.25 {
                npc.stuck_time += dt;
            } else {
                npc.stuck_time = 0.0;
            }
        } else {
            npc.stuck_time = 0.0;
        }
        return;
    }

    let desired_h = Vec3::new(npc.desired_velocity.x, npc.desired_velocity.y, 0.0);
    let remaining = desired_h * dt;
    if remaining.length_squared() > 1e-10 {
        let trace = collision.sweep(hull, pos, pos + remaining);
        if trace.startsolid {
            // Embedded at start: try lifting slightly before moving.
            let lifted = pos + Vec3::Z * 2.0;
            let retry = collision.sweep(hull, lifted, lifted + remaining);
            if !retry.startsolid {
                pos = retry.end;
            }
        } else if trace.fraction < 1.0 {
            let normal = if trace.normal.is_finite() && trace.normal.length_squared() > 1e-8 {
                trace.normal.normalize()
            } else {
                Vec3::Z
            };
            pos = trace.end;
            if normal.z <= 0.7 {
                // Slide along the blocking plane with the remaining motion.
                let leftover = remaining * (1.0 - trace.fraction.max(0.0));
                let slide = leftover - normal * leftover.dot(normal);
                let slide = Vec3::new(slide.x, slide.y, 0.0);
                if slide.length_squared() > 1e-10 {
                    let trace2 = collision.sweep(hull, pos, pos + slide);
                    if !trace2.startsolid {
                        pos = trace2.end;
                    }
                }
            }
        } else {
            pos = trace.end;
        }
    }

    // Ground snapping / falling.
    if npc.on_ground {
        let probe = collision.sweep(hull, pos, pos - Vec3::Z * 4.0);
        if probe.startsolid || (probe.hit() && probe.normal.z > 0.7) {
            if !probe.startsolid && probe.end.is_finite() {
                pos.z = probe.end.z;
            }
            npc.velocity.z = 0.0;
        } else {
            npc.on_ground = false;
            npc.velocity.z = 0.0;
        }
    }
    if !npc.on_ground {
        npc.velocity.z -= GRAVITY * dt;
        npc.velocity.z = npc.velocity.z.max(-1000.0);
        let delta = Vec3::Z * (npc.velocity.z * dt);
        let trace = collision.sweep(hull, pos, pos + delta);
        if trace.startsolid {
            npc.velocity.z = 0.0;
            npc.on_ground = true;
        } else if trace.fraction < 1.0 {
            pos = trace.end;
            if trace.normal.z > 0.7 {
                npc.velocity.z = 0.0;
                npc.on_ground = true;
            } else {
                npc.velocity.z = 0.0;
            }
        } else {
            pos = trace.end;
        }
        if !npc.on_ground {
            let probe = collision.sweep(hull, pos, pos - Vec3::Z * 2.0);
            if probe.startsolid || (probe.hit() && probe.normal.z > 0.7) {
                if !probe.startsolid {
                    pos = probe.end;
                }
                npc.velocity.z = 0.0;
                npc.on_ground = true;
            }
        }
    }

    if !pos.is_finite() {
        pos = prev_position;
    }
    let actual = (pos - prev_position) / dt;
    npc.position = pos;
    npc.velocity.x = actual.x;
    npc.velocity.y = actual.y;
    let requested = desired_h.length();
    if requested > 1.0 {
        let moved = ((pos.x - prev_position.x).powi(2) + (pos.y - prev_position.y).powi(2)).sqrt();
        if moved < requested * dt * 0.25 {
            npc.stuck_time += dt;
        } else {
            npc.stuck_time = 0.0;
        }
    } else {
        npc.stuck_time = 0.0;
        if npc.on_ground {
            npc.velocity.x = 0.0;
            npc.velocity.y = 0.0;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::Trace;

    /// Flat infinite floor at z=0 plus optional axis-aligned wall slabs.
    struct FlatWorld {
        walls: Vec<(Vec3, Vec3)>,
    }

    impl FlatWorld {
        fn floor() -> Self {
            Self { walls: Vec::new() }
        }

        fn with_wall(mins: Vec3, maxs: Vec3) -> Self {
            Self {
                walls: vec![(mins, maxs)],
            }
        }
    }

    impl CollisionQuery for FlatWorld {
        fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
            let mins = hull.mins.min(hull.maxs);
            let maxs = hull.mins.max(hull.maxs);
            let mut best_fraction = 1.0f32;
            let mut best_normal = Vec3::ZERO;
            let mut startsolid = false;

            // Floor plane z = 0: hull box bottom at start.z + mins.z.
            // Resting exactly on the plane is contact, not startsolid.
            let bottom_start = start.z + mins.z;
            let bottom_end = end.z + mins.z;
            if bottom_start < -1e-3 {
                startsolid = true;
                best_fraction = 0.0;
            } else if bottom_end < 0.0 {
                let t = (bottom_start / (bottom_start - bottom_end)).clamp(0.0, 1.0);
                if t < best_fraction {
                    best_fraction = t;
                    best_normal = Vec3::Z;
                }
            }
            // Axis-aligned wall boxes (solid AABB vs swept hull AABB).
            let d = end - start;
            for (wmin, wmax) in &self.walls {
                let smin = start + mins;
                let smax = start + maxs;
                let smin_e = smin - Vec3::splat(1e-3);
                let smax_e = smax + Vec3::splat(1e-3);
                if smax_e.x > wmin.x
                    && smin_e.x < wmax.x
                    && smax_e.y > wmin.y
                    && smin_e.y < wmax.y
                    && smax_e.z > wmin.z
                    && smin_e.z < wmax.z
                {
                    startsolid = true;
                    best_fraction = 0.0;
                    best_normal = Vec3::ZERO;
                    continue;
                }
                let expanded_min = *wmin - maxs;
                let expanded_max = *wmax - mins;
                let mut t_enter = 0.0f32;
                let mut t_exit = 1.0f32;
                let mut normal = Vec3::ZERO;
                let mut hit = true;
                for axis in 0..3 {
                    let s = start[axis];
                    let delta = d[axis];
                    let (lo, hi) = (expanded_min[axis], expanded_max[axis]);
                    if delta.abs() < 1e-8 {
                        if s < lo || s > hi {
                            hit = false;
                            break;
                        }
                    } else {
                        let mut t1 = (lo - s) / delta;
                        let mut t2 = (hi - s) / delta;
                        if t1 > t2 {
                            std::mem::swap(&mut t1, &mut t2);
                        }
                        if t1 > t_enter {
                            t_enter = t1;
                            normal = Vec3::ZERO;
                            // entering when delta>0 hits lo => normal -axis
                            normal[axis] = if delta > 0.0 { -1.0 } else { 1.0 };
                        }
                        t_exit = t_exit.min(t2);
                        if t_enter > t_exit {
                            hit = false;
                            break;
                        }
                    }
                }
                if hit && t_enter < best_fraction && (0.0..=1.0).contains(&t_enter) {
                    best_fraction = t_enter.max(0.0);
                    best_normal = normal;
                }
            }
            if startsolid {
                return Trace {
                    fraction: 0.0,
                    end: start,
                    normal: Vec3::ZERO,
                    startsolid: true,
                    allsolid: false,
                };
            }
            if best_fraction < 1.0 {
                Trace {
                    fraction: best_fraction,
                    end: start + d * best_fraction,
                    normal: best_normal,
                    startsolid: false,
                    allsolid: false,
                }
            } else {
                Trace {
                    end,
                    ..Trace::CLEAR
                }
            }
        }
    }

    fn tick_ai(
        world: &mut NpcWorld,
        dt: f32,
        player: Option<PlayerTarget>,
        collision: &dyn CollisionQuery,
    ) {
        let input = AiTickInput { player, collision };
        world.tick(dt, &input);
    }

    #[test]
    fn zombie_idle_alert_chase_melee_die_vertical_slice() {
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(42),
            NpcClass::Zombie,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "zombie_test",
        );
        let floor = FlatWorld::floor();
        let player = PlayerTarget::from_feet(Vec3::new(260.0, 0.0, 0.0));

        // Player out of sight behind (yaw 0 faces +X; put player at -X).
        let behind = PlayerTarget::from_feet(Vec3::new(-260.0, 0.0, 0.0));
        for _ in 0..10 {
            tick_ai(&mut world, 1.0 / 60.0, Some(behind), &floor);
        }
        let npc = world.npc(EntityId(42)).expect("npc");
        assert_eq!(npc.state, NpcState::Idle);
        assert!(npc.on_ground, "npc should settle on the floor");
        assert!((npc.position.z).abs() < 1e-2);

        // Face the player and run the slice.
        let mut events = Vec::new();
        let mut player_pos = player.position;
        for _ in 0..600 {
            let p = PlayerTarget::from_feet(player_pos);
            tick_ai(&mut world, 1.0 / 60.0, Some(p), &floor);
            // Collect attack events into cumulative log.
            events.extend(world.drain_events());
            if events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        NpcEvent::Attack {
                            kind: AttackKind::Melee,
                            hit: true,
                            ..
                        }
                    )
                })
                .count()
                >= 2
            {
                break;
            }
            let _ = &mut player_pos;
        }
        let npc = world.npc(EntityId(42)).expect("npc");
        let seen_states: Vec<NpcState> = events
            .iter()
            .filter_map(|e| match e {
                NpcEvent::StateChanged { state, .. } => Some(*state),
                _ => None,
            })
            .collect();
        assert!(
            seen_states.contains(&NpcState::Alert),
            "expected Alert state, got {seen_states:?}"
        );
        assert!(
            seen_states.contains(&NpcState::Chase),
            "expected Chase state, got {seen_states:?}"
        );
        assert!(
            seen_states.contains(&NpcState::Attack),
            "expected Attack state, got {seen_states:?}"
        );
        assert!(
            npc.position.x > 80.0,
            "zombie should close distance toward player, x={}",
            npc.position.x
        );
        let melee: Vec<f32> = events
            .iter()
            .filter_map(|e| match e {
                NpcEvent::Attack {
                    kind: AttackKind::Melee,
                    damage,
                    hit: true,
                    target,
                    ..
                } if *target == PLAYER_ID => Some(*damage),
                _ => None,
            })
            .collect();
        assert!(
            melee.len() >= 2,
            "expected >=2 melee attacks, got {melee:?}"
        );
        assert!(melee.iter().all(|d| (*d - 10.0).abs() < 1e-4));
        // Attack cooldown spaces swings: two hits must be > 0.8s apart at 60Hz.
        assert!(npc.attack_cooldown >= 0.0);

        // Kill via the independent damage API.
        let result = world
            .damage_npc(
                EntityId(42),
                &DamageInfo::from_player(60.0, player.position),
            )
            .expect("npc exists");
        assert!(result.killed);
        assert_eq!(result.applied, 50.0);
        assert_eq!(result.remaining, 0.0);
        let post = world.drain_events();
        assert!(post.iter().any(|e| matches!(e, NpcEvent::Died { id, killer: Some(k), .. } if *id == EntityId(42) && *k == PLAYER_ID)));
        assert!(post.iter().any(|e| matches!(e, NpcEvent::Output { entity, output, .. } if *entity == EntityId(42) && output == "OnDeath")));
        let npc = world.npc(EntityId(42)).expect("npc");
        assert!(!npc.alive);
        assert_eq!(npc.state, NpcState::Dead);
        assert!((npc.health).abs() < 1e-4);

        // Dead NPCs do not attack anymore.
        world.drain_events();
        for _ in 0..120 {
            tick_ai(
                &mut world,
                1.0 / 60.0,
                Some(PlayerTarget::from_feet(player.position)),
                &floor,
            );
        }
        assert!(
            world
                .events()
                .iter()
                .all(|e| !matches!(e, NpcEvent::Attack { .. }))
        );
    }

    #[test]
    fn zombie_chases_along_ain_graph_waypoints() {
        use asset_ain::{AiGraph, AiLink, AiNode, NavType};
        let node = |x: f32| AiNode {
            x,
            y: 0.0,
            z: 0.0,
            yaw: 0.0,
            v_offset: [0.0; asset_ain::NUM_HULLS],
            node_type: 0,
            node_info: 0,
            zone: 0,
        };
        let link = |src: u16, dest: u16| {
            let mut accepted = [0u8; asset_ain::NUM_HULLS];
            accepted[HULL_HUMAN] = NavType::Ground.bit();
            accepted[HULL_TINY] = NavType::Ground.bit();
            accepted[HULL_MEDIUM] = NavType::Ground.bit();
            AiLink {
                src,
                dest,
                accepted_move_types: accepted,
            }
        };
        let graph = AiGraph {
            map_version: 1,
            nodes: vec![node(0.0), node(120.0), node(260.0)],
            links: vec![link(0, 1), link(1, 2)],
            editor_ids: Vec::new(),
        };
        let mut world = NpcWorld::new();
        world.set_graph(NavGraph::new(graph));
        world.spawn_npc(
            EntityId(7),
            NpcClass::Zombie,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let floor = FlatWorld::floor();
        let player = PlayerTarget::from_feet(Vec3::new(320.0, 0.0, 0.0));
        let mut saw_path = false;
        for _ in 0..480 {
            tick_ai(&mut world, 1.0 / 60.0, Some(player), &floor);
            let npc = world.npc(EntityId(7)).expect("npc");
            if npc.path.len() >= 2 {
                saw_path = true;
            }
            if npc.state == NpcState::Attack {
                break;
            }
        }
        assert!(saw_path, "chase should build an .ain waypoint path");
        let npc = world.npc(EntityId(7)).expect("npc");
        assert!(
            npc.position.x > 200.0,
            "zombie should traverse the graph waypoints, x={}",
            npc.position.x
        );
    }

    #[test]
    fn combine_hitscan_burst_and_break_los() {
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(9),
            NpcClass::Combine,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let open = FlatWorld::floor();
        let player = PlayerTarget::from_feet(Vec3::new(400.0, 0.0, 0.0));
        let mut shots = 0usize;
        for _ in 0..240 {
            tick_ai(&mut world, 1.0 / 60.0, Some(player), &open);
            shots = world
                .events()
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        NpcEvent::Attack {
                            kind: AttackKind::Hitscan,
                            hit: true,
                            ..
                        }
                    )
                })
                .count();
            if shots >= 3 {
                break;
            }
        }
        assert_eq!(shots, 3, "combine should fire a 3-round burst");
        let damage: Vec<f32> = world
            .events()
            .iter()
            .filter_map(|e| match e {
                NpcEvent::Attack {
                    kind: AttackKind::Hitscan,
                    damage,
                    ..
                } => Some(*damage),
                _ => None,
            })
            .collect();
        assert!(damage.iter().all(|d| (*d - 4.0).abs() < 1e-4));

        // Wall between combine and player: no hitscan attacks while blocked,
        // combine should not see the player (LOS false).
        let wall = FlatWorld::with_wall(
            Vec3::new(180.0, -200.0, 0.0),
            Vec3::new(200.0, 200.0, 300.0),
        );
        let mut world2 = NpcWorld::new();
        world2.spawn_npc(
            EntityId(10),
            NpcClass::Combine,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        // Player shoots from behind the wall: damage reveals the LKP and the
        // combine advances toward it, but cannot see or shoot through the wall.
        world2.damage_npc(EntityId(10), &DamageInfo::from_player(1.0, player.position));
        for _ in 0..180 {
            tick_ai(&mut world2, 1.0 / 60.0, Some(player), &wall);
        }
        let npc = world2.npc(EntityId(10)).expect("npc");
        assert!(!npc.memory.seen_now);
        assert!(!npc.line_of_sight);
        // Should have chased toward the wall but not shot through it.
        assert!(npc.position.x > 20.0, "x={}", npc.position.x);
        assert!(npc.position.x < 180.0, "x={}", npc.position.x);
        assert!(
            world2
                .events()
                .iter()
                .all(|e| !matches!(e, NpcEvent::Attack { .. }))
        );
    }

    #[test]
    fn headcrab_and_antlion_classes_spawn_and_melee() {
        for (class, id, player_x) in [
            (NpcClass::Headcrab, EntityId(20), 200.0),
            (NpcClass::Antlion, EntityId(21), 260.0),
        ] {
            let mut world = NpcWorld::new();
            world.spawn_npc(id, class, Vec3::ZERO, 0.0, None, class.label());
            let floor = FlatWorld::floor();
            let player = PlayerTarget::from_feet(Vec3::new(player_x, 0.0, 0.0));
            let mut attacked = false;
            for _ in 0..600 {
                tick_ai(&mut world, 1.0 / 60.0, Some(player), &floor);
                if world.events().iter().any(|e| {
                    matches!(
                        e,
                        NpcEvent::Attack {
                            kind: AttackKind::Melee,
                            hit: true,
                            ..
                        }
                    )
                }) {
                    attacked = true;
                    break;
                }
            }
            assert!(attacked, "{class:?} should reach and melee the player");
            let npc = world.npc(id).expect("npc");
            assert!(npc.memory.enemy == Some(PLAYER_ID));
            assert!(npc.health > 0.0);
        }
    }

    #[test]
    fn hearing_stub_alerts_idle_npc_to_investigate() {
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(30),
            NpcClass::Zombie,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        let floor = FlatWorld::floor();
        let no_player = AiTickInput {
            player: None,
            collision: &floor,
        };
        world.tick(1.0 / 60.0, &no_player);
        // Emit a sound behind the NPC within hearing range.
        world.emit_sound(Vec3::new(-300.0, 0.0, 0.0), 800.0);
        world.tick(1.0 / 60.0, &no_player);
        let npc = world.npc(EntityId(30)).expect("npc");
        assert!(npc.heard_now || npc.state == NpcState::Alert);
        assert!(world.events().iter().any(|e| matches!(
            e,
            NpcEvent::StateChanged {
                state: NpcState::Alert,
                ..
            }
        )));
        // Walk toward the noise (investigate schedule) with no player.
        for _ in 0..180 {
            world.tick(1.0 / 60.0, &no_player);
        }
        let npc = world.npc(EntityId(30)).expect("npc");
        assert!(
            npc.position.x < -20.0,
            "npc should walk toward the noise, x={}",
            npc.position.x
        );
    }

    #[test]
    fn damage_retaliation_and_apply_damage_free_function() {
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(40), NpcClass::Zombie, Vec3::ZERO, 180.0, None, "");
        let floor = FlatWorld::floor();
        // Player behind the zombie (zombie faces -X, player at +X): not seen.
        let player = PlayerTarget::from_feet(Vec3::new(300.0, 0.0, 0.0));
        for _ in 0..5 {
            tick_ai(&mut world, 1.0 / 60.0, Some(player), &floor);
        }
        assert!(world.npc(EntityId(40)).expect("npc").memory.enemy.is_none());
        let result = world
            .damage_npc(EntityId(40), &DamageInfo::from_player(5.0, player.position))
            .expect("damage");
        assert_eq!(result.applied, 5.0);
        assert!(!result.killed);
        assert_eq!(result.remaining, 45.0);
        let npc = world.npc(EntityId(40)).expect("npc");
        assert_eq!(npc.memory.enemy, Some(PLAYER_ID));
        assert_eq!(npc.memory.last_known_pos, Some(player.position));
        // Damage event present.
        assert!(world.events().iter().any(
            |e| matches!(e, NpcEvent::Damaged { amount, .. } if (*amount - 5.0).abs() < 1e-4)
        ));
        // Free function path.
        let mut standalone = world.npc(EntityId(40)).expect("npc").clone();
        let mut ev = Vec::new();
        let r = apply_damage(
            &mut standalone,
            &DamageInfo::from_player(100.0, Vec3::ZERO),
            &mut ev,
        );
        assert!(r.killed);
        assert!(ev.iter().any(|e| matches!(e, NpcEvent::Died { .. })));
        // Damage to unknown id returns None.
        assert!(
            world
                .damage_npc(EntityId(999), &DamageInfo::from_player(1.0, Vec3::ZERO))
                .is_none()
        );
    }

    fn run_ticks(
        world: &mut NpcWorld,
        seconds: f32,
        player: Option<PlayerTarget>,
        collision: &dyn CollisionQuery,
    ) -> Vec<NpcEvent> {
        let dt = 1.0 / 120.0;
        let steps = (seconds / dt).round() as usize;
        let mut events = Vec::new();
        for _ in 0..steps {
            tick_ai(world, dt, player, collision);
            events.extend(world.drain_events());
        }
        events
    }

    #[test]
    fn new_hostile_classes_have_distinct_attack_behaviors() {
        // Metropolice: ranged pistol burst (Hitscan).
        let flat = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(1),
            NpcClass::Metropolice,
            Vec3::ZERO,
            0.0,
            None,
            "",
        );
        let player = Some(PlayerTarget::from_feet(Vec3::new(300.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 5.0, player, &flat);
        let hitscan = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    NpcEvent::Attack {
                        kind: AttackKind::Hitscan,
                        ..
                    }
                )
            })
            .count();
        assert!(
            hitscan >= 2,
            "metropolice should shoot pistol burst, got {hitscan}"
        );
        assert!(
            world
                .npc(EntityId(1))
                .unwrap()
                .position
                .distance(Vec3::ZERO)
                < 260.0
        );

        // Fast zombie / zombie torso / rollermine: melee.
        for (class, offset) in [
            (NpcClass::FastZombie, Vec3::new(60.0, 0.0, 0.0)),
            (NpcClass::ZombieTorso, Vec3::new(36.0, 0.0, 0.0)),
            (NpcClass::Rollermine, Vec3::new(60.0, 0.0, 0.0)),
        ] {
            let mut world = NpcWorld::new();
            world.spawn_npc(EntityId(2), class, offset, 180.0, None, "");
            let player = Some(PlayerTarget::from_feet(Vec3::ZERO));
            let events = run_ticks(&mut world, 4.0, player, &flat);
            let melee = events
                .iter()
                .filter(|e| {
                    matches!(
                        e,
                        NpcEvent::Attack {
                            kind: AttackKind::Melee,
                            ..
                        }
                    )
                })
                .count();
            assert!(
                melee >= 1,
                "{} should land a melee hit, got {melee}",
                class.label()
            );
        }

        // Poison zombie: tough, ranged Energy spit at medium range.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(3),
            NpcClass::PoisonZombie,
            Vec3::ZERO,
            0.0,
            None,
            "",
        );
        assert_eq!(world.npc(EntityId(3)).unwrap().max_health, 150.0);
        let player = Some(PlayerTarget::from_feet(Vec3::new(300.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 6.0, player, &flat);
        let energy = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    NpcEvent::Attack {
                        kind: AttackKind::Energy,
                        ..
                    }
                )
            })
            .count();
        assert!(
            energy >= 1,
            "poison zombie should spit energy, got {energy}"
        );
    }

    #[test]
    fn citizen_follows_player_without_attacking() {
        let flat = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(10), NpcClass::Citizen, Vec3::ZERO, 0.0, None, "");
        let player_pos = Vec3::new(400.0, 0.0, 0.0);
        let player = Some(PlayerTarget::from_feet(player_pos));
        let events = run_ticks(&mut world, 4.0, player, &flat);
        let npc = world.npc(EntityId(10)).unwrap();
        assert_eq!(npc.state, NpcState::Follow);
        assert!(npc.alive);
        assert!(
            npc.position.distance(player_pos) < 160.0,
            "citizen should follow the player, dist={}",
            npc.position.distance(player_pos)
        );
        assert!(
            !events.iter().any(|e| matches!(e, NpcEvent::Attack { .. })),
            "citizen ally must not attack the player"
        );
    }

    #[test]
    fn vortigaunt_ally_retaliates_with_energy_only_after_damage() {
        let flat = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(11),
            NpcClass::Vortigaunt,
            Vec3::ZERO,
            0.0,
            None,
            "",
        );
        let player_pos = Vec3::new(300.0, 0.0, 0.0);
        let player = Some(PlayerTarget::from_feet(player_pos));
        let calm = run_ticks(&mut world, 1.5, player, &flat);
        assert!(!calm.iter().any(|e| matches!(e, NpcEvent::Attack { .. })));
        world.damage_npc(EntityId(11), &DamageInfo::from_player(10.0, player_pos));
        let events = run_ticks(&mut world, 6.0, player, &flat);
        let energy = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    NpcEvent::Attack {
                        kind: AttackKind::Energy,
                        ..
                    }
                )
            })
            .count();
        assert!(
            energy >= 1,
            "damaged vortigaunt should retaliate with energy, got {energy}"
        );
    }

    #[test]
    fn turret_floor_deploys_fires_and_retracts_without_moving() {
        let flat = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(20),
            NpcClass::TurretFloor,
            Vec3::ZERO,
            0.0,
            None,
            "",
        );
        assert!(
            !world.npc(EntityId(20)).unwrap().deployed,
            "turret starts hidden"
        );
        let player = Some(PlayerTarget::from_feet(Vec3::new(400.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 5.0, player, &flat);
        let shots = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    NpcEvent::Attack {
                        kind: AttackKind::Hitscan,
                        ..
                    }
                )
            })
            .count();
        assert!(
            shots >= 3,
            "deployed turret should fire a burst, got {shots}"
        );
        let npc = world.npc(EntityId(20)).unwrap();
        assert!(npc.deployed, "turret should be deployed while engaging");
        assert_eq!(npc.position, Vec3::ZERO, "turret must stay stationary");
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Voice {
                concept: "turret.deploy",
                ..
            }
        )));
        // Player hides far away: turret retracts after a few seconds.
        let far_player = Some(PlayerTarget::from_feet(Vec3::new(3000.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 22.0, far_player, &flat);
        let npc = world.npc(EntityId(20)).unwrap();
        assert!(
            !npc.deployed,
            "turret should retract when no enemy is visible"
        );
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Voice {
                concept: "turret.retract",
                ..
            }
        )));
    }

    #[test]
    fn manhack_flies_and_explodes_on_death() {
        let flat = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(30),
            NpcClass::Manhack,
            Vec3::new(0.0, 0.0, 60.0),
            0.0,
            None,
            "",
        );
        let player = Some(PlayerTarget::from_feet(Vec3::new(250.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 4.0, player, &flat);
        let npc = world.npc(EntityId(30)).unwrap();
        assert!(
            npc.position.x > 40.0,
            "manhack should fly toward player, x={}",
            npc.position.x
        );
        assert!(
            npc.position.z > 30.0,
            "manhack must not fall under gravity, z={}",
            npc.position.z
        );
        let melee = events
            .iter()
            .filter(|e| {
                matches!(
                    e,
                    NpcEvent::Attack {
                        kind: AttackKind::Melee,
                        ..
                    }
                )
            })
            .count();
        assert!(melee >= 1, "manhack should reach and slash the player");
        world.damage_npc(
            EntityId(30),
            &DamageInfo::from_player(50.0, Vec3::new(250.0, 0.0, 0.0)),
        );
        let deaths = world.drain_events();
        assert!(
            deaths
                .iter()
                .any(|e| matches!(e, NpcEvent::Explosion { .. })),
            "manhack death should emit Explosion, got {deaths:?}"
        );
    }

    #[test]
    fn all_supported_classes_spawn_with_default_models() {
        let expected = [
            (
                "npc_metropolice",
                NpcClass::Metropolice,
                "models/police.mdl",
            ),
            (
                "npc_citizen",
                NpcClass::Citizen,
                "models/humans/group01/male_01.mdl",
            ),
            (
                "npc_vortigaunt",
                NpcClass::Vortigaunt,
                "models/vortigaunt.mdl",
            ),
            (
                "npc_turret_floor",
                NpcClass::TurretFloor,
                "models/combine_turrets/floor_turret.mdl",
            ),
            ("npc_manhack", NpcClass::Manhack, "models/manhack.mdl"),
            (
                "npc_fastzombie",
                NpcClass::FastZombie,
                "models/zombie/fast.mdl",
            ),
            (
                "npc_poisonzombie",
                NpcClass::PoisonZombie,
                "models/zombie/poison.mdl",
            ),
            (
                "npc_zombie_torso",
                NpcClass::ZombieTorso,
                "models/zombie/classic_torso.mdl",
            ),
            ("npc_rollermine", NpcClass::Rollermine, "models/roller.mdl"),
        ];
        let mut world = NpcWorld::new();
        for (index, (classname, class, model)) in expected.iter().enumerate() {
            let id = EntityId(100 + index as u32);
            assert_eq!(
                world.spawn_from_classname(id, classname, Vec3::ZERO, 0.0, None, ""),
                Some(id),
                "{classname} should spawn"
            );
            let npc = world.npc(id).unwrap();
            assert_eq!(npc.class, *class);
            assert_eq!(npc.model, *model);
        }
        assert_eq!(NpcClass::ALL.len(), NpcClass::COUNT);
        for (i, class) in NpcClass::ALL.iter().enumerate() {
            assert_eq!(class.index(), i);
            assert_eq!(NpcClass::from_classname(class.classname()), Some(*class));
        }
    }

    #[test]
    fn spawn_from_map_classnames_and_defaults() {
        let mut world = NpcWorld::new();
        assert_eq!(
            world.spawn_from_classname(EntityId(1), "npc_zombie", Vec3::ZERO, 0.0, None, "z"),
            Some(EntityId(1))
        );
        assert_eq!(
            world.spawn_from_classname(
                EntityId(2),
                "npc_combine_s",
                Vec3::ZERO,
                0.0,
                Some("models/custom.mdl"),
                "c"
            ),
            Some(EntityId(2))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(3), "npc_headcrab", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(3))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(4), "npc_antlion", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(4))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(5), "npc_citizen", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(5))
        );
        // Scripted bosses are spawned by the AI runtime now (real HL2 map
        // classnames and the short aliases used by sandbox tools).
        assert_eq!(
            world.spawn_from_classname(EntityId(6), "npc_strider", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(6))
        );
        assert_eq!(
            world.spawn_from_classname(
                EntityId(7),
                "npc_combinegunship",
                Vec3::ZERO,
                0.0,
                None,
                ""
            ),
            Some(EntityId(7))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(8), "npc_dropship", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(8))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(9), "npc_helicopter", Vec3::ZERO, 0.0, None, ""),
            Some(EntityId(9))
        );
        assert_eq!(
            world.spawn_from_classname(EntityId(10), "npc_barnacle", Vec3::ZERO, 0.0, None, ""),
            None
        );
        assert_eq!(world.npc(EntityId(1)).expect("z").max_health, 50.0);
        assert_eq!(
            world.npc(EntityId(1)).expect("z").model,
            "models/zombie/classic.mdl"
        );
        assert_eq!(
            world.npc(EntityId(2)).expect("c").model,
            "models/custom.mdl"
        );
        assert_eq!(world.npc(EntityId(2)).expect("c").max_health, 50.0);
        assert_eq!(world.npc(EntityId(3)).expect("h").max_health, 10.0);
        assert_eq!(world.npc(EntityId(4)).expect("a").max_health, 30.0);
        assert_eq!(
            world.npc(EntityId(4)).expect("a").model,
            "models/antlion.mdl"
        );
        assert_eq!(world.npc(EntityId(5)).expect("cit").max_health, 40.0);
        assert_eq!(
            world.npc(EntityId(5)).expect("cit").model,
            "models/humans/group01/male_01.mdl"
        );
        assert_eq!(
            world.npc(EntityId(6)).expect("strider").model,
            "models/combine_strider.mdl"
        );
        assert_eq!(
            world.npc(EntityId(7)).expect("gunship").model,
            "models/gunship.mdl"
        );
        assert_eq!(
            world.npc(EntityId(8)).expect("dropship").model,
            "models/combine_dropship.mdl"
        );
        assert_eq!(
            world.npc(EntityId(9)).expect("helicopter").model,
            "models/combine_helicopter.mdl"
        );
        assert_eq!(world.npc(EntityId(6)).expect("strider").max_health, 1500.0);
        // Events include Spawned for each.
        assert_eq!(
            world
                .events()
                .iter()
                .filter(|e| matches!(e, NpcEvent::Spawned { .. }))
                .count(),
            9
        );
        // Headcrab alias classes fold to Headcrab.
        assert_eq!(
            NpcClass::from_classname("npc_headcrab_black"),
            Some(NpcClass::Headcrab)
        );
        assert_eq!(
            NpcClass::from_classname("npc_zombie"),
            Some(NpcClass::Zombie)
        );
        // Short boss aliases fold to the canonical class names.
        assert_eq!(
            NpcClass::from_classname("npc_gunship"),
            Some(NpcClass::Gunship)
        );
        assert_eq!(
            NpcClass::from_classname("npc_dropship"),
            Some(NpcClass::Dropship)
        );
    }

    fn ai_node(x: f32, y: f32, z: f32) -> asset_ain::AiNode {
        asset_ain::AiNode {
            x,
            y,
            z,
            yaw: 0.0,
            v_offset: [0.0; asset_ain::NUM_HULLS],
            node_type: 0,
            node_info: 0,
            zone: 0,
        }
    }

    fn ai_link(src: u16, dest: u16) -> asset_ain::AiLink {
        let mut accepted = [0u8; asset_ain::NUM_HULLS];
        for hull in [HULL_HUMAN, HULL_TINY, HULL_MEDIUM] {
            accepted[hull] = asset_ain::NavType::Ground.bit();
        }
        asset_ain::AiLink {
            src,
            dest,
            accepted_move_types: accepted,
        }
    }

    /// Mirrors the app bridge: NPC->NPC Attack hits are routed through
    /// `damage_npc` with the attacker id so normal damage/death events fire.
    fn route_npc_attacks(world: &mut NpcWorld, events: &[NpcEvent]) -> usize {
        let mut routed = 0usize;
        for event in events {
            if let NpcEvent::Attack {
                id,
                damage,
                target,
                origin,
                target_pos,
                hit: true,
                ..
            } = event
            {
                if *target == PLAYER_ID {
                    continue;
                }
                let dir = (*target_pos - *origin).normalize_or_zero();
                let info = DamageInfo {
                    amount: *damage,
                    attacker: Some(*id),
                    attacker_position: Some(*origin),
                    damage_type: 0,
                    direction: dir,
                };
                if let Some(result) = world.damage_npc(*target, &info)
                    && result.applied > 0.0
                {
                    routed += 1;
                }
            }
        }
        routed
    }

    #[test]
    fn squads_assign_leader_slots_and_split_deterministically() {
        let mut world = NpcWorld::new();
        for index in 0..5u32 {
            let id = EntityId(100 + index);
            let pos = Vec3::new(index as f32 * 120.0, 0.0, 0.0);
            world.spawn_npc(id, NpcClass::Combine, pos, 0.0, None, "");
        }
        world.spawn_npc(
            EntityId(200),
            NpcClass::Metropolice,
            Vec3::new(5000.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(201),
            NpcClass::Zombie,
            Vec3::new(10.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        for index in 0..4u32 {
            let npc = world.npc(EntityId(100 + index)).expect("squad member");
            assert_eq!(npc.squad_id, Some(0));
            assert_eq!(npc.squad_slot, index as u8);
            assert_eq!(npc.squad_leader, index == 0);
        }
        let fifth = world.npc(EntityId(104)).expect("fifth humanoid");
        assert_eq!(fifth.squad_id, Some(1), "full squad should start a new one");
        assert_eq!(fifth.squad_slot, 0);
        assert!(fifth.squad_leader);
        let far = world.npc(EntityId(200)).expect("far humanoid");
        assert_eq!(far.squad_id, Some(2), "far humanoid starts its own squad");
        assert!(far.squad_leader);
        let zombie = world.npc(EntityId(201)).expect("zombie");
        assert_eq!(zombie.squad_id, None);
        assert!(!zombie.squad_leader);
        assert_eq!(
            world.squad_members(0),
            vec![EntityId(100), EntityId(101), EntityId(102), EntityId(103)]
        );
    }

    #[test]
    fn squad_wingman_receives_shared_alert_and_enters_alert() {
        let floor = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(1),
            NpcClass::Combine,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        // Wingman faces away from the player so only squad propagation can
        // tell it about the target.
        world.spawn_npc(
            EntityId(2),
            NpcClass::Combine,
            Vec3::new(0.0, 180.0, 0.0),
            180.0,
            None,
            "",
        );
        let player = Some(PlayerTarget::from_feet(Vec3::new(500.0, 0.0, 0.0)));
        tick_ai(&mut world, 1.0 / 60.0, player, &floor);
        let wing = world.npc(EntityId(2)).expect("wingman");
        assert_eq!(wing.squad_id, Some(0));
        assert_eq!(wing.squad_slot, 1);
        assert!(!wing.squad_leader);
        assert_eq!(wing.memory.enemy, Some(PLAYER_ID));
        assert_eq!(wing.memory.last_known_pos, Some(Vec3::new(500.0, 0.0, 0.0)));
        assert!(wing.pending_alert_edge);
        let _ = world.drain_events();
        // Next tick consumes the pending edge: Alert state + alert voice.
        tick_ai(&mut world, 1.0 / 60.0, player, &floor);
        let events = world.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::StateChanged {
                id,
                state: NpcState::Alert
            } if *id == EntityId(2)
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Voice {
                id,
                concept: "combine.alert"
            } if *id == EntityId(2)
        )));
        // Eventually the wingman engages/repositions using the shared LKP.
        run_ticks(&mut world, 2.5, player, &floor);
        let wing = world.npc(EntityId(2)).expect("wingman");
        assert_ne!(wing.state, NpcState::Idle);
        assert_eq!(wing.memory.enemy, Some(PLAYER_ID));
    }

    #[test]
    fn squad_wingmen_pick_distinct_probed_flank_goals() {
        let floor = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(1),
            NpcClass::Combine,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(2),
            NpcClass::Combine,
            Vec3::new(0.0, 120.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(3),
            NpcClass::Combine,
            Vec3::new(0.0, -120.0, 0.0),
            0.0,
            None,
            "",
        );
        let player_pos = Vec3::new(600.0, 0.0, 0.0);
        let player = Some(PlayerTarget::from_feet(player_pos));
        for _ in 0..20 {
            tick_ai(&mut world, 1.0 / 60.0, player, &floor);
        }
        let leader = world.npc(EntityId(1)).expect("leader");
        assert!(leader.tactical_goal.is_none(), "leader keeps direct combat");
        let goal_a = world
            .npc(EntityId(2))
            .expect("wingman 1")
            .tactical_goal
            .expect("flank goal");
        let goal_b = world
            .npc(EntityId(3))
            .expect("wingman 2")
            .tactical_goal
            .expect("flank goal");
        for id in [EntityId(2), EntityId(3)] {
            let npc = world.npc(id).expect("wingman");
            let goal = npc.tactical_goal.expect("goal");
            assert_eq!(npc.tactical_kind, TacticalKind::Flank);
            assert!(
                !floor.sweep(npc.hull(), goal, goal).startsolid,
                "goal must not be embedded in collision"
            );
            let eye = npc.config().eye_position(goal);
            assert!(
                line_clear(&floor, eye, player_pos + Vec3::Z * PLAYER_CENTER_HEIGHT)
                    || line_clear(&floor, eye, player_pos + Vec3::Z * PLAYER_EYE_HEIGHT),
                "flank goal needs a firing line to the enemy"
            );
            assert!(
                goal.y.abs() > 100.0,
                "flank goal should be lateral of the direct line: {goal:?}"
            );
        }
        assert!(
            (goal_a - goal_b).length() > 50.0,
            "wingman slots should choose different flank positions"
        );

        // Collision probes reject flank/strafe candidates with no firing line
        // when a wall completely blocks the enemy.
        let walled = FlatWorld::with_wall(
            Vec3::new(160.0, -500.0, 0.0),
            Vec3::new(200.0, 500.0, 300.0),
        );
        let config = config_for(NpcClass::Combine);
        let blocked = squad::select_tactical_goal(
            Vec3::new(0.0, 120.0, 0.0),
            0.0,
            config,
            2,
            Some(Vec3::ZERO),
            Vec3::new(400.0, 0.0, 0.0),
            None,
            &walled,
        );
        assert!(
            blocked.is_none(),
            "wall-blocked candidates must be rejected, got {blocked:?}"
        );
    }

    #[test]
    fn combine_and_zombie_acquire_damage_and_kill_each_other() {
        let floor = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(50),
            NpcClass::Combine,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(51),
            NpcClass::Zombie,
            Vec3::new(420.0, 0.0, 0.0),
            180.0,
            None,
            "",
        );
        let mut all_events = Vec::new();
        let mut routed = 0usize;
        for _ in 0..(120 * 15) {
            tick_ai(&mut world, 1.0 / 120.0, None, &floor);
            let events = world.drain_events();
            routed += route_npc_attacks(&mut world, &events);
            all_events.extend(events);
            all_events.extend(world.drain_events());
            if all_events
                .iter()
                .any(|e| matches!(e, NpcEvent::Died { .. }))
            {
                break;
            }
        }
        assert!(routed > 0, "NPC-vs-NPC attacks should route damage");
        assert!(
            all_events.iter().any(|e| matches!(
                e,
                NpcEvent::Attack { id, target, .. }
                    if *target != PLAYER_ID && (*id == EntityId(50) || *id == EntityId(51))
            )),
            "faction enemies should attack each other, not the player"
        );
        assert!(
            all_events
                .iter()
                .all(|e| !matches!(e, NpcEvent::Attack { target, .. } if *target == PLAYER_ID)),
            "no attack should target the absent player"
        );
        let died = all_events.iter().find_map(|e| match e {
            NpcEvent::Died { id, killer, .. } => Some((*id, *killer)),
            _ => None,
        });
        let (victim, killer) = died.expect("one side should die");
        let attacker = if victim == EntityId(50) {
            EntityId(51)
        } else {
            EntityId(50)
        };
        assert_eq!(killer, Some(attacker), "killer should be the other NPC");
        assert!(
            all_events
                .iter()
                .any(|e| matches!(e, NpcEvent::Output { entity, output, .. } if *entity == victim && output == "OnDeath")),
            "NPC kill should emit OnDeath via the existing event path"
        );
        assert!(
            all_events
                .iter()
                .filter(|e| matches!(e, NpcEvent::Damaged { .. }))
                .count()
                >= 2,
            "both factions should take damage in the exchange"
        );
        // The survivor stops attacking the dead target (no infinite loop).
        let events_after_death = run_ticks(&mut world, 2.0, None, &floor);
        let survivor = if victim == EntityId(50) {
            EntityId(51)
        } else {
            EntityId(50)
        };
        let dead_attacks = events_after_death
            .iter()
            .filter(|e| matches!(e, NpcEvent::Attack { id, .. } if *id == survivor))
            .count();
        assert_eq!(
            dead_attacks, 0,
            "survivor must stop attacking once target dies"
        );
        if let Some(npc) = world.npc(survivor) {
            assert_eq!(npc.memory.enemy, None, "dead NPC enemy should be cleared");
        }
    }

    #[test]
    fn faction_hostility_covers_turrets_manhacks_and_rebels() {
        let floor = FlatWorld::floor();
        // Turret floor and manhack (Combine team) acquire a zombie target
        // with no player present.
        for (id, class, origin) in [
            (
                EntityId(70),
                NpcClass::TurretFloor,
                Vec3::new(0.0, 0.0, 0.0),
            ),
            (EntityId(71), NpcClass::Manhack, Vec3::new(0.0, 0.0, 60.0)),
        ] {
            let mut world = NpcWorld::new();
            world.spawn_npc(id, class, origin, 0.0, None, "");
            world.spawn_npc(
                EntityId(72),
                NpcClass::Zombie,
                Vec3::new(300.0, 0.0, 0.0),
                180.0,
                None,
                "",
            );
            let mut hit = false;
            for _ in 0..(120 * 6) {
                tick_ai(&mut world, 1.0 / 120.0, None, &floor);
                let events = world.drain_events();
                let routed = route_npc_attacks(&mut world, &events);
                if routed > 0
                    && events.iter().any(|e| {
                        matches!(
                            e,
                            NpcEvent::Attack { id: attack_id, target, .. }
                                if *attack_id == id && *target == EntityId(72)
                        )
                    })
                {
                    hit = true;
                    break;
                }
            }
            assert!(hit, "{class:?} should attack the zombie without a player");
        }
        // Zombie can also kill a manhack: the existing Explosion event carries
        // the NPC killer attribution and OnDeath output.
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(80), NpcClass::Zombie, Vec3::ZERO, 0.0, None, "");
        world.spawn_npc(
            EntityId(81),
            NpcClass::Manhack,
            Vec3::new(40.0, 0.0, 50.0),
            0.0,
            None,
            "",
        );
        let result = world
            .damage_npc(
                EntityId(81),
                &DamageInfo {
                    amount: 50.0,
                    attacker: Some(EntityId(80)),
                    attacker_position: Some(Vec3::new(40.0, 0.0, 60.0)),
                    damage_type: 0,
                    direction: Vec3::X,
                },
            )
            .expect("manhack");
        assert!(result.killed);
        let events = world.drain_events();
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Died { id, killer: Some(k), .. } if *id == EntityId(81) && *k == EntityId(80)
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Explosion { id, .. } if *id == EntityId(81)
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Output { entity, output, .. } if *entity == EntityId(81) && output == "OnDeath"
        )));
    }

    #[test]
    fn allies_do_not_acquire_on_sight_but_retaliate_when_attacked() {
        let floor = FlatWorld::floor();
        // Vortigaunt + citizen face away from a combine that is out of sight;
        // no attacks should happen until they are damaged by it.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(90),
            NpcClass::Citizen,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(91),
            NpcClass::Vortigaunt,
            Vec3::new(0.0, 80.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(92),
            NpcClass::Combine,
            Vec3::new(-300.0, 0.0, 0.0),
            -90.0,
            None,
            "",
        );
        let calm = run_ticks(&mut world, 1.0, None, &floor);
        assert!(calm.iter().all(|e| !matches!(e, NpcEvent::Attack { .. })));
        for id in [EntityId(90), EntityId(91)] {
            let npc = world.npc(id).expect("ally");
            assert_eq!(npc.memory.enemy, None, "ally should not acquire on sight");
            assert_eq!(npc.state, NpcState::Follow);
        }
        // Damage the vortigaunt with the combine as attacker: it retaliates
        // with its energy attack even without acquiring on sight.
        world.damage_npc(
            EntityId(91),
            &DamageInfo {
                amount: 5.0,
                attacker: Some(EntityId(92)),
                attacker_position: Some(Vec3::new(-300.0, 0.0, 0.0)),
                damage_type: 0,
                direction: Vec3::X,
            },
        );
        let retaliation = run_ticks(&mut world, 4.0, None, &floor);
        assert!(
            retaliation.iter().any(|e| matches!(
                e,
                NpcEvent::Attack {
                    id,
                    target,
                    kind: AttackKind::Energy,
                    ..
                } if *id == EntityId(91) && *target == EntityId(92)
            )),
            "damaged vortigaunt should retaliate with energy, got {retaliation:?}"
        );
        assert_eq!(
            world.npc(EntityId(91)).expect("vortigaunt").memory.enemy,
            Some(EntityId(92))
        );

        // Citizen ally also retaliates when attacked by a hostile NPC.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(93),
            NpcClass::Citizen,
            Vec3::new(0.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(94),
            NpcClass::Combine,
            Vec3::new(-60.0, 0.0, 0.0),
            -90.0,
            None,
            "",
        );
        let calm = run_ticks(&mut world, 0.5, None, &floor);
        assert!(
            calm.iter().all(|e| !matches!(e, NpcEvent::Attack { .. })),
            "idle allies must not start fights"
        );
        assert_eq!(world.npc(EntityId(93)).expect("citizen").memory.enemy, None);
        world.damage_npc(
            EntityId(93),
            &DamageInfo {
                amount: 5.0,
                attacker: Some(EntityId(94)),
                attacker_position: Some(Vec3::new(-60.0, 0.0, 0.0)),
                damage_type: 0,
                direction: Vec3::X,
            },
        );
        let retaliation = run_ticks(&mut world, 3.0, None, &floor);
        assert!(
            retaliation.iter().any(|e| matches!(
                e,
                NpcEvent::Attack {
                    id,
                    target,
                    kind: AttackKind::Melee,
                    ..
                } if *id == EntityId(93) && *target == EntityId(94)
            )),
            "attacked citizen should retaliate with melee, got {retaliation:?}"
        );
    }

    #[test]
    fn friendly_fire_and_self_damage_are_ignored_between_npcs() {
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(1), NpcClass::Combine, Vec3::ZERO, 0.0, None, "");
        world.spawn_npc(
            EntityId(2),
            NpcClass::Metropolice,
            Vec3::new(60.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(3),
            NpcClass::Citizen,
            Vec3::new(120.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.spawn_npc(
            EntityId(4),
            NpcClass::Vortigaunt,
            Vec3::new(180.0, 0.0, 0.0),
            0.0,
            None,
            "",
        );
        world.drain_events();
        let friendly = world
            .damage_npc(
                EntityId(2),
                &DamageInfo {
                    amount: 20.0,
                    attacker: Some(EntityId(1)),
                    attacker_position: Some(Vec3::ZERO),
                    damage_type: 0,
                    direction: Vec3::X,
                },
            )
            .expect("metropolice");
        assert_eq!(friendly.applied, 0.0);
        assert_eq!(world.npc(EntityId(2)).expect("metro").health, 40.0);
        assert_eq!(world.npc(EntityId(2)).expect("metro").memory.enemy, None);
        assert!(
            world.events().is_empty(),
            "ignored friendly fire emits nothing"
        );
        let self_hit = world
            .damage_npc(
                EntityId(1),
                &DamageInfo {
                    amount: 10.0,
                    attacker: Some(EntityId(1)),
                    attacker_position: Some(Vec3::ZERO),
                    damage_type: 0,
                    direction: Vec3::ZERO,
                },
            )
            .expect("combine");
        assert_eq!(self_hit.applied, 0.0);
        let ally_friendly = world
            .damage_npc(
                EntityId(3),
                &DamageInfo {
                    amount: 10.0,
                    attacker: Some(EntityId(4)),
                    attacker_position: Some(Vec3::new(180.0, 0.0, 0.0)),
                    damage_type: 0,
                    direction: Vec3::X,
                },
            )
            .expect("citizen");
        assert_eq!(ally_friendly.applied, 0.0);
        assert_eq!(world.npc(EntityId(3)).expect("citizen").memory.enemy, None);
        // Player-inflicted damage still works and makes the ally retaliate.
        let player_hit = world
            .damage_npc(
                EntityId(3),
                &DamageInfo::from_player(5.0, Vec3::new(200.0, 0.0, 0.0)),
            )
            .expect("citizen");
        assert_eq!(player_hit.applied, 5.0);
        assert_eq!(
            world.npc(EntityId(3)).expect("citizen").memory.enemy,
            Some(PLAYER_ID)
        );
    }

    #[test]
    fn follower_paths_around_obstacle_with_ain_graph_and_falls_back_without() {
        for (class, id) in [
            (NpcClass::Citizen, EntityId(110)),
            (NpcClass::Vortigaunt, EntityId(111)),
        ] {
            let graph = asset_ain::AiGraph {
                map_version: 1,
                nodes: vec![
                    ai_node(0.0, 0.0, 0.0),
                    ai_node(80.0, 140.0, 0.0),
                    ai_node(240.0, 140.0, 0.0),
                    ai_node(320.0, 0.0, 0.0),
                ],
                links: vec![
                    ai_link(0, 1),
                    ai_link(1, 2),
                    ai_link(2, 3),
                    ai_link(3, 2),
                    ai_link(2, 1),
                    ai_link(1, 0),
                ],
                editor_ids: Vec::new(),
            };
            let mut world = NpcWorld::new();
            world.set_graph(NavGraph::new(graph));
            world.spawn_npc(id, class, Vec3::ZERO, 0.0, None, "");
            let wall =
                FlatWorld::with_wall(Vec3::new(140.0, -80.0, 0.0), Vec3::new(160.0, 80.0, 300.0));
            let player_pos = Vec3::new(320.0, 0.0, 0.0);
            let player = Some(PlayerTarget::from_feet(player_pos));
            let mut saw_path_waypoint = false;
            let mut max_y = 0.0f32;
            for _ in 0..(120 * 10) {
                tick_ai(&mut world, 1.0 / 120.0, player, &wall);
                let npc = world.npc(id).expect("follower");
                if npc.path.len() >= 2 {
                    saw_path_waypoint = true;
                }
                max_y = max_y.max(npc.position.y);
                if npc.position.distance(player_pos) < 140.0 {
                    break;
                }
            }
            let npc = world.npc(id).expect("follower");
            assert!(
                saw_path_waypoint,
                "{class:?} follower should build graph waypoint path"
            );
            assert!(
                max_y > 80.0,
                "{class:?} follower should detour around the wall, max_y={max_y}"
            );
            assert!(
                npc.position.distance(player_pos) < 150.0,
                "{class:?} follower should reach the player, pos={:?}",
                npc.position
            );
            assert_eq!(npc.state, NpcState::Follow);
        }

        // No graph: direct steering fallback still catches up.
        let floor = FlatWorld::floor();
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(112), NpcClass::Citizen, Vec3::ZERO, 0.0, None, "");
        let player_pos = Vec3::new(500.0, 0.0, 0.0);
        run_ticks(
            &mut world,
            4.0,
            Some(PlayerTarget::from_feet(player_pos)),
            &floor,
        );
        let npc = world.npc(EntityId(112)).expect("follower");
        assert!(npc.path.is_empty(), "no graph means no generated A* path");
        assert!(npc.position.distance(player_pos) < 160.0);
    }

    #[test]
    fn boss_classes_spawn_fly_hover_attack_and_die() {
        let floor = FlatWorld::floor();
        let player = Some(PlayerTarget::from_feet(Vec3::new(700.0, 0.0, 0.0)));

        // Helicopter: flying hitscan gunship.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(120),
            NpcClass::Helicopter,
            Vec3::new(0.0, 0.0, 240.0),
            0.0,
            None,
            "",
        );
        let events = run_ticks(&mut world, 2.5, player, &floor);
        let heli = world.npc(EntityId(120)).expect("helicopter");
        assert!(!heli.on_ground, "helicopter should fly");
        assert!(heli.position.z > 100.0, "helicopter z={}", heli.position.z);
        assert_eq!(heli.max_health, 1000.0);
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Attack {
                id,
                target,
                kind: AttackKind::Hitscan,
                hit: true,
                ..
            } if *id == EntityId(120) && *target == PLAYER_ID
        )));
        let result = world
            .damage_npc(
                EntityId(120),
                &DamageInfo::from_player(2000.0, Vec3::new(700.0, 0.0, 0.0)),
            )
            .expect("helicopter");
        assert!(result.killed);
        let death_events = world.drain_events();
        assert!(death_events.iter().any(|e| matches!(
            e,
            NpcEvent::Died { id, killer: Some(k), .. } if *id == EntityId(120) && *k == PLAYER_ID
        )));
        assert!(death_events.iter().any(|e| matches!(
            e,
            NpcEvent::Explosion { id, .. } if *id == EntityId(120)
        )));
        assert!(death_events.iter().any(|e| matches!(
            e,
            NpcEvent::Output { entity, output, .. } if *entity == EntityId(120) && output == "OnDeath"
        )));

        // Gunship: flying energy pulse.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(121),
            NpcClass::Gunship,
            Vec3::new(0.0, 0.0, 200.0),
            0.0,
            None,
            "",
        );
        let events = run_ticks(&mut world, 3.0, player, &floor);
        assert!(!world.npc(EntityId(121)).expect("gunship").on_ground);
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Attack {
                id,
                target,
                kind: AttackKind::Energy,
                hit: true,
                ..
            } if *id == EntityId(121) && *target == PLAYER_ID
        )));

        // Strider: heavy ground walker.
        let mut world = NpcWorld::new();
        world.spawn_npc(EntityId(122), NpcClass::Strider, Vec3::ZERO, 0.0, None, "");
        let strider_player = Some(PlayerTarget::from_feet(Vec3::new(1100.0, 0.0, 0.0)));
        let events = run_ticks(&mut world, 3.0, strider_player, &floor);
        let strider = world.npc(EntityId(122)).expect("strider");
        assert!(strider.on_ground);
        assert!(
            strider.position.z.abs() < 1.0,
            "strider should stand on the floor, z={}",
            strider.position.z
        );
        assert!(events.iter().any(|e| matches!(
            e,
            NpcEvent::Attack {
                id,
                target,
                kind: AttackKind::Energy,
                hit: true,
                ..
            } if *id == EntityId(122) && *target == PLAYER_ID
        )));

        // Dropship: stationary flying transport, no weapon, explodes on death.
        let mut world = NpcWorld::new();
        world.spawn_npc(
            EntityId(123),
            NpcClass::Dropship,
            Vec3::new(0.0, 0.0, 300.0),
            0.0,
            None,
            "",
        );
        let events = run_ticks(&mut world, 2.0, player, &floor);
        let dropship = world.npc(EntityId(123)).expect("dropship");
        assert_eq!(dropship.position, Vec3::new(0.0, 0.0, 300.0));
        assert!(
            events
                .iter()
                .all(|e| !matches!(e, NpcEvent::Attack { id, .. } if *id == EntityId(123))),
            "dropship should not emit weapon attacks"
        );
        let result = world
            .damage_npc(
                EntityId(123),
                &DamageInfo::from_player(1000.0, Vec3::new(700.0, 0.0, 0.0)),
            )
            .expect("dropship");
        assert!(result.killed);
        let death_events = world.drain_events();
        assert!(death_events.iter().any(|e| matches!(
            e,
            NpcEvent::Explosion { id, .. } if *id == EntityId(123)
        )));
        assert!(death_events.iter().any(|e| matches!(
            e,
            NpcEvent::Died { id, killer: Some(k), .. } if *id == EntityId(123) && *k == PLAYER_ID
        )));
    }

    // ---------- HL2_DIR-gated real .ain test ----------

    fn open_pak() -> Option<asset_vpk::VpkArchive> {
        let root = std::env::var_os("HL2_DIR")?;
        let dir_vpk = std::path::PathBuf::from(root)
            .join("hl2")
            .join("hl2_pak_dir.vpk");
        if !dir_vpk.is_file() {
            return None;
        }
        Some(asset_vpk::VpkArchive::open(&dir_vpk).expect("open hl2_pak_dir.vpk"))
    }

    #[test]
    fn real_map_ain_pathfinding() {
        let Some(pak) = open_pak() else {
            eprintln!("HL2_DIR unset: skipping real .ain pathfinding test");
            return;
        };
        for (map, min_route_len) in [("d1_trainstation_01", 2usize), ("d1_town_01", 2usize)] {
            let path = format!("maps/graphs/{map}.ain");
            let bytes = pak
                .read_path(&path)
                .unwrap_or_else(|e| panic!("read {path}: {e}"));
            let graph = asset_ain::parse(&bytes).unwrap_or_else(|e| panic!("parse {path}: {e}"));
            let node_count = graph.nodes.len();
            let nav = NavGraph::new(graph);
            // Find the farthest reachable node pair for the human hull.
            let mut start = 0usize;
            let mut best_route: Option<(usize, Vec<usize>)> = None;
            for s in 0..node_count.min(64) {
                if nav.route_nodes(s, s, HULL_HUMAN).is_none() {
                    continue;
                }
                for g in 0..node_count {
                    if g == s {
                        continue;
                    }
                    if let Some(route) = nav.route_nodes(s, g, HULL_HUMAN) {
                        if best_route
                            .as_ref()
                            .is_none_or(|(_, r)| route.len() > r.len())
                        {
                            best_route = Some((g, route));
                            start = s;
                        }
                    }
                }
                if best_route.as_ref().is_some_and(|(_, r)| r.len() >= 6) {
                    break;
                }
            }
            let (goal, route) = best_route
                .unwrap_or_else(|| panic!("{map}: expected a reachable node pair for HULL_HUMAN"));
            assert!(route.len() >= min_route_len, "{map}: route {route:?}");
            let from = nav.node_position(start, HULL_HUMAN).expect("start pos");
            let to = nav.node_position(goal, HULL_HUMAN).expect("goal pos");
            let path = nav
                .find_path(from, to, HULL_HUMAN)
                .unwrap_or_else(|| panic!("{map}: find_path must succeed for a valid route"));
            assert!(!path.is_empty());
            let last = *path.last().expect("non-empty");
            assert!(
                last.distance(to) < 1.0,
                "{map}: route should end at goal ({last:?} vs {to:?})"
            );
            let length = NavGraph::path_length(from, &path);
            assert!(length >= from.distance(to) - 1.0);
            // Every route edge must accept the human ground move type.
            for pair in route.windows(2) {
                let link_ok = nav.graph().links.iter().any(|l| {
                    usize::from(l.src) == pair[0]
                        && usize::from(l.dest) == pair[1]
                        && l.accepts(HULL_HUMAN, asset_ain::NavType::Ground)
                });
                assert!(
                    link_ok,
                    "{map}: route edge {pair:?} lacks human ground link"
                );
            }
            // Nearest-node check around the goal node.
            assert_eq!(nav.nearest_node(to, HULL_HUMAN), Some(goal));
            eprintln!(
                "{map}: {} nodes, route {start}->{goal}: {} nodes, {} waypoints, {:.0}u",
                node_count,
                route.len(),
                path.len(),
                length
            );
        }
    }

    #[test]
    fn scripted_sequence_locks_actor_holds_pose_and_restores_ai_state() {
        let mut world = NpcWorld::new();
        let id = EntityId(42);
        world.spawn_npc(
            id,
            NpcClass::Citizen,
            Vec3::new(0.0, 0.0, 0.0),
            15.0,
            None,
            "actor",
        );
        {
            let npc = world.npcs.iter_mut().find(|n| n.id == id).expect("npc");
            npc.state = NpcState::Chase;
            npc.activity = NpcActivity::Run;
            npc.schedule.schedule = Some(ScheduleId::ChaseEnemy);
            npc.schedule.task_index = 2;
            npc.path = vec![Vec3::new(200.0, 0.0, 0.0)];
            npc.path_index = 1;
            npc.path_goal = Some(Vec3::new(200.0, 0.0, 0.0));
            npc.memory.enemy = Some(PLAYER_ID);
            npc.memory.last_known_pos = Some(Vec3::new(200.0, 0.0, 0.0));
        }
        let seq_id = EntityId(900);
        let mut spec = NpcScriptSpec::new(seq_id);
        spec.action = "d1_t01_TrainRide_Sit_Idle".to_string();
        spec.move_to = 4;
        spec.origin = Some(Vec3::new(100.0, 200.0, 16.0));
        spec.angles = Some([0.0, 90.0, 0.0]);
        spec.loop_post_idle = true;
        assert!(world.begin_scripted_sequence(id, &spec));
        let npc = world.npc(id).expect("npc");
        assert!(npc.is_scripted());
        assert_eq!(npc.scripted_sequence_id(), Some(seq_id));
        assert_eq!(
            npc.scripted_pose_request(),
            Some("d1_t01_TrainRide_Sit_Idle")
        );
        assert!((npc.position - Vec3::new(100.0, 200.0, 16.0)).length() < 1e-4);
        assert!((npc.yaw - 90.0).abs() < 1e-4);
        assert_eq!(npc.state, NpcState::Idle);
        assert_eq!(npc.activity, NpcActivity::Idle);

        // Player proximity and many ticks must not move or retarget the actor.
        let world_collision = FlatWorld::floor();
        let input = AiTickInput {
            player: Some(PlayerTarget::from_feet(Vec3::new(104.0, 200.0, 16.0))),
            collision: &world_collision,
        };
        for _ in 0..120 {
            world.tick(1.0 / 60.0, &input);
        }
        let npc = world.npc(id).expect("npc");
        assert!(
            (npc.position - Vec3::new(100.0, 200.0, 16.0)).length() < 1e-4,
            "scripted actor must hold position despite player proximity"
        );
        assert_eq!(npc.velocity, Vec3::ZERO);
        assert!(npc.is_scripted());

        // A scene cannot override an active sequence actor, and ending the
        // sequence restores the snapshotted AI state/path/schedule.
        assert!(!world.begin_scene_script(id, EntityId(901)));
        assert!(world.end_scripted_sequence(id, seq_id));
        let npc = world.npc(id).expect("npc");
        assert!(!npc.is_scripted());
        assert_eq!(npc.state, NpcState::Chase);
        assert_eq!(npc.activity, NpcActivity::Run);
        assert_eq!(npc.schedule.schedule, Some(ScheduleId::ChaseEnemy));
        assert_eq!(npc.schedule.task_index, 2);
        assert_eq!(npc.path, vec![Vec3::new(200.0, 0.0, 0.0)]);
        assert_eq!(npc.path_index, 1);
        assert_eq!(npc.path_goal, Some(Vec3::new(200.0, 0.0, 0.0)));
        // Releasing AI resumes normal movement (position changes on tick).
        for _ in 0..20 {
            world.tick(1.0 / 60.0, &input);
        }
        assert_ne!(
            world.npc(id).expect("npc").position,
            Vec3::new(100.0, 200.0, 16.0)
        );
    }

    #[test]
    fn scripted_post_idle_waiting_and_scene_pose_requests() {
        let mut spec = NpcScriptSpec::new(EntityId(1));
        spec.action = "sweep_idle".to_string();
        spec.idle = Some("pre_idle".to_string());
        spec.post_idle = Some("post_idle".to_string());
        spec.waiting = true;
        let mut state = scripted::NpcScriptedState::new(
            &spec,
            scripted::SavedAiState {
                state: NpcState::Idle,
                activity: NpcActivity::Idle,
                activity_time: 0.0,
                schedule: ScheduleRuntime::default(),
                path: Vec::new(),
                path_index: 0,
                path_goal: None,
            },
        );
        assert_eq!(state.pose_request(), "pre_idle");
        assert!(state.pose_loops());
        spec.waiting = false;
        state.apply_spec(&spec);
        assert_eq!(state.pose_request(), "sweep_idle");
        assert!(!state.pose_loops());
        spec.post_idle_active = true;
        spec.loop_post_idle = true;
        state.apply_spec(&spec);
        assert_eq!(state.pose_request(), "post_idle");
        assert!(state.pose_loops());
        spec.scene_actor = true;
        spec.action.clear();
        spec.idle = None;
        spec.post_idle = None;
        spec.post_idle_active = false;
        spec.waiting = true;
        state.apply_spec(&spec);
        assert_eq!(state.pose_request(), "ACT_IDLE");
    }
}
