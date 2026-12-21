//! Entity runtime: map spawn, fixed-step think, I/O routing and state machines.

use std::collections::{HashMap, HashSet};

use asset_bsp::BspFile;
use engine_core::ids::EntityId;
use glam::{Mat4, Vec3};

use crate::EntityError;
use crate::parse;
use crate::types::{
    ButtonStateData, CaseState, CounterState, DoorState, DoorStateData, Entity, EntityEvent,
    EntityOutput, EntitySnapshot, HingedBoxSnapshot, HingedBoxState, MoverSnapshot, OutputDef,
    PLAYER_ENTITY, PlayerActor, TickContext, TrackTrainSnapshot, TrackTrainState, TriggerKind,
    is_player,
};

/// Hard cap on output actions executed in one tick (guards output loops).
pub const MAX_ACTIONS_PER_TICK: usize = 4096;
/// Interval in seconds between `trigger_hurt` damage pulses while inside.
pub const TRIGGER_HURT_INTERVAL: f32 = 0.5;
/// `logic_relay` refire re-enable margin (SDK adds MaxDelay + 0.001).
const RELAY_REFIRE_MARGIN: f32 = 0.001;

enum PendingAction {
    FireOutput {
        fire_at: f32,
        seq: u64,
        caller: EntityId,
        activator: EntityId,
        target: String,
        input: String,
        param: String,
        output: String,
        delay: f32,
    },
    EnableRelay {
        fire_at: f32,
        seq: u64,
        entity: EntityId,
    },
}

impl PendingAction {
    fn fire_at(&self) -> f32 {
        match self {
            PendingAction::FireOutput { fire_at, .. } => *fire_at,
            PendingAction::EnableRelay { fire_at, .. } => *fire_at,
        }
    }

    fn seq(&self) -> u64 {
        match self {
            PendingAction::FireOutput { seq, .. } => *seq,
            PendingAction::EnableRelay { seq, .. } => *seq,
        }
    }
}

/// Runtime entity system: owns parsed map entities, pending I/O events and
/// fixed-step simulation time.
pub struct EntitySystem {
    entities: Vec<Entity>,
    by_name: HashMap<String, Vec<EntityId>>,
    pending: Vec<PendingAction>,
    events: Vec<EntityEvent>,
    time: f32,
    next_seq: u64,
    initialized: bool,
    in_pump: bool,
    outputs_fired: u64,
    /// Reusable transform/trigger scratch buffers (avoid per-tick Vec
    /// allocations in the fixed 120 Hz entity simulation).
    scratch_own: Vec<Mat4>,
    scratch_parents: Vec<Option<EntityId>>,
    scratch_bases: Vec<Mat4>,
    scratch_final: Vec<Option<Mat4>>,
    scratch_visiting: Vec<bool>,
    /// Entities referenced by any `point_template` slot; latent until spawned.
    template_sources: HashSet<EntityId>,
    /// Template source entities that have produced at least one clone.
    spawned_template_sources: HashSet<EntityId>,
    /// Clone entity id -> originating template source entity id.
    template_spawn_sources: HashMap<EntityId, EntityId>,
}

impl EntitySystem {
    /// Parse a BSP map's entity lump and spawn the runtime entity world.
    pub fn from_map_bytes(bytes: &[u8]) -> Result<Self, EntityError> {
        let bsp = BspFile::parse(bytes)?;
        Self::from_bsp(&bsp)
    }

    /// Spawn from an already parsed BSP file.
    pub fn from_bsp(bsp: &BspFile) -> Result<Self, EntityError> {
        let mut entities = parse::parse_map(bsp)?;
        let by_name = parse::index_entities(&mut entities);
        parse::resolve_hinged_boxes(&mut entities);
        let template_sources = parse::collect_template_source_ids(&entities);
        Ok(Self {
            entities,
            by_name,
            pending: Vec::new(),
            events: Vec::new(),
            time: 0.0,
            next_seq: 0,
            initialized: false,
            in_pump: false,
            outputs_fired: 0,
            scratch_own: Vec::new(),
            scratch_parents: Vec::new(),
            scratch_bases: Vec::new(),
            scratch_final: Vec::new(),
            scratch_visiting: Vec::new(),
            template_sources,
            spawned_template_sources: HashSet::new(),
            template_spawn_sources: HashMap::new(),
        })
    }

    /// Build a synthetic entity world from a KeyValues entity-lump string
    /// (a sequence of `{ "classname" ... }` blocks). Used by tests and tools;
    /// brush-model bounds are absent (`model "*N"` entities still parse but
    /// have no trigger/mover volume).
    pub fn from_entity_lump_text(text: &str) -> Result<Self, EntityError> {
        let doc = asset_kv::parse(text).map_err(|e| EntityError::Kv(e.to_string()))?;
        let entries: Vec<asset_bsp::EntityEntry> = doc
            .entities()
            .map(|fields| asset_bsp::EntityEntry {
                fields: fields.clone(),
            })
            .collect();
        if entries.is_empty() && !doc.root.entries.is_empty() {
            return Err(EntityError::Kv("no entity blocks in text".to_string()));
        }
        let mut entities = parse::parse_entries(&entries, &[]);
        let by_name = parse::index_entities(&mut entities);
        parse::resolve_hinged_boxes(&mut entities);
        let template_sources = parse::collect_template_source_ids(&entities);
        Ok(Self {
            entities,
            by_name,
            pending: Vec::new(),
            events: Vec::new(),
            time: 0.0,
            next_seq: 0,
            initialized: false,
            in_pump: false,
            outputs_fired: 0,
            scratch_own: Vec::new(),
            scratch_parents: Vec::new(),
            scratch_bases: Vec::new(),
            scratch_final: Vec::new(),
            scratch_visiting: Vec::new(),
            template_sources,
            spawned_template_sources: HashSet::new(),
            template_spawn_sources: HashMap::new(),
        })
    }

    /// Current simulation time in seconds (starts at 0).
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Total output connections fired since spawn.
    pub fn outputs_fired(&self) -> u64 {
        self.outputs_fired
    }

    pub fn entities(&self) -> &[Entity] {
        &self.entities
    }

    pub fn entity(&self, id: EntityId) -> Option<&Entity> {
        self.entities.get(id.0 as usize)
    }

    pub fn entity_mut(&mut self, id: EntityId) -> Option<&mut Entity> {
        self.entities.get_mut(id.0 as usize)
    }

    /// Whether `id` is a latent template source entity referenced by a
    /// `point_template` and not part of the live map world until spawned.
    pub fn is_template_source(&self, id: EntityId) -> bool {
        self.template_sources.contains(&id)
    }

    /// All latent template source entity ids.
    pub fn template_source_ids(&self) -> &HashSet<EntityId> {
        &self.template_sources
    }

    /// Whether `id` has produced at least one spawned clone.
    pub fn template_source_has_spawned(&self, id: EntityId) -> bool {
        self.spawned_template_sources.contains(&id)
    }

    /// For a runtime-spawned clone, the template source entity it was cloned
    /// from (if any).
    pub fn template_source_of(&self, clone_id: EntityId) -> Option<EntityId> {
        self.template_spawn_sources.get(&clone_id).copied()
    }

    /// Resolve the latent source entities referenced by `template_id`
    /// (a `point_template`), including wildcard names, preserving template
    /// slot order and source entity order.
    pub fn template_entity_ids(&self, template_id: EntityId) -> Vec<EntityId> {
        let Some(template) = self.entity(template_id) else {
            return Vec::new();
        };
        if !template.classname.eq_ignore_ascii_case("point_template") {
            return Vec::new();
        }
        let names = parse::template_entity_names(template);
        let mut out = Vec::new();
        for name in names {
            let lower = name.trim().to_ascii_lowercase();
            if lower.is_empty() {
                continue;
            }
            for entity in &self.entities {
                if !self.template_sources.contains(&entity.id)
                    || entity.targetname.is_empty()
                    || out.contains(&entity.id)
                {
                    continue;
                }
                let target = entity.targetname_lower();
                let matched = if lower == "*" {
                    !target.is_empty()
                } else if let Some(prefix) = lower.strip_suffix('*') {
                    target.starts_with(prefix)
                } else {
                    target == lower
                };
                if matched {
                    out.push(entity.id);
                }
            }
        }
        out
    }

    /// Clone the entities referenced by `template_id` into the runtime world.
    ///
    /// Source semantics: template entities keep their offsets relative to the
    /// `point_template` origin/angles, relocated so the template origin lands
    /// on `target_origin` / `target_angles`. Passing the template's own pose
    /// spawns at the authored map positions; passing an `env_entity_maker`
    /// pose relocates the group to the maker, and target-entity/position
    /// inputs relocate to that anchor. New `EntityId`s are allocated
    /// sequentially, outputs are reset, and `parentname` links among spawned
    /// clones resolve to the matching clones. Returns the new entity ids.
    pub fn spawn_template_from(
        &mut self,
        template_id: EntityId,
        target_origin: Vec3,
        target_angles: [f32; 3],
    ) -> Vec<EntityId> {
        let Some(template) = self.entity(template_id).cloned() else {
            return Vec::new();
        };
        if !template.classname.eq_ignore_ascii_case("point_template") {
            return Vec::new();
        }
        let source_ids = self.template_entity_ids(template_id);
        if source_ids.is_empty() {
            return Vec::new();
        }
        let template_origin = template.world_origin;
        let template_angles = template.angles;
        let target_origin = if target_origin.is_finite() {
            target_origin
        } else {
            template_origin
        };
        let target_angles = if target_angles.iter().all(|a| a.is_finite()) {
            target_angles
        } else {
            template_angles
        };
        let delta_origin = target_origin - template_origin;
        let mut pending: Vec<Entity> = Vec::with_capacity(source_ids.len());
        let mut source_to_clone: HashMap<EntityId, EntityId> = HashMap::new();
        let mut clone_sources: HashMap<EntityId, EntityId> = HashMap::new();
        let mut name_to_clone: HashMap<String, EntityId> = HashMap::new();
        for source_id in source_ids {
            let Some(source) = self.entity(source_id).cloned() else {
                continue;
            };
            let origin = source.world_origin + delta_origin;
            let mut angles = source.angles;
            for (axis, angle) in angles.iter_mut().enumerate() {
                let delta = target_angles[axis] - template_angles[axis];
                if angle.is_finite() && delta.is_finite() {
                    *angle += delta;
                }
            }
            if !origin.is_finite() {
                continue;
            }
            let new_id = EntityId(self.entities.len() as u32 + pending.len() as u32);
            let clone = parse::clone_template_entity(&source, new_id, origin, angles);
            source_to_clone.insert(source_id, new_id);
            clone_sources.insert(new_id, source_id);
            if !clone.targetname.is_empty() {
                name_to_clone
                    .entry(clone.targetname_lower())
                    .or_insert(new_id);
            }
            pending.push(clone);
        }
        if pending.is_empty() {
            return Vec::new();
        }
        let new_ids: Vec<EntityId> = pending.iter().map(|entity| entity.id).collect();
        for source_id in source_to_clone.keys() {
            self.spawned_template_sources.insert(*source_id);
        }
        for (clone_id, source_id) in &clone_sources {
            self.template_spawn_sources.insert(*clone_id, *source_id);
        }
        for entity in pending {
            if !entity.targetname.is_empty() {
                self.by_name
                    .entry(entity.targetname_lower())
                    .or_default()
                    .push(entity.id);
            }
            self.entities.push(entity);
        }
        // Resolve parentname links: prefer clones in this batch, then live
        // (non-template-source) entities in the world.
        let mut links: Vec<(EntityId, EntityId)> = Vec::new();
        for (clone_id, source_id) in &clone_sources {
            let Some(source) = self.entity(*source_id) else {
                continue;
            };
            let parent_from_source = source
                .parent
                .and_then(|parent_source| source_to_clone.get(&parent_source).copied());
            let parent_from_name = source.parentname.as_ref().and_then(|name| {
                let lower = name.trim().to_ascii_lowercase();
                if lower.is_empty() {
                    return None;
                }
                if let Some(clone) = name_to_clone.get(&lower)
                    && clone != clone_id
                {
                    return Some(*clone);
                }
                let ids = self.by_name.get(&lower)?;
                ids.iter()
                    .copied()
                    .find(|id| *id != *clone_id && !self.template_sources.contains(id))
                    .or_else(|| ids.iter().copied().find(|id| *id != *clone_id))
            });
            if let Some(parent_id) = parent_from_source.or(parent_from_name)
                && parent_id != *clone_id
            {
                links.push((*clone_id, parent_id));
            }
        }
        for (child_id, parent_id) in links {
            let Some(parent_origin) = self.entity(parent_id).map(|parent| parent.world_origin)
            else {
                continue;
            };
            if let Some(child) = self.entity_mut(child_id) {
                child.parent = Some(parent_id);
                child.parent_offset = child.origin - parent_origin;
            }
        }
        new_ids
    }

    /// All entities whose `targetname` matches `name` case-insensitively.
    pub fn find_by_name(&self, name: &str) -> Vec<EntityId> {
        self.by_name
            .get(&name.trim().to_ascii_lowercase())
            .cloned()
            .unwrap_or_default()
    }

    pub fn events(&self) -> &[EntityEvent] {
        &self.events
    }

    /// Drain queued events (call once per tick/frame from the host).
    pub fn drain_events(&mut self) -> Vec<EntityEvent> {
        std::mem::take(&mut self.events)
    }

    /// Cancel every queued delayed output/relay action (used by intro
    /// sequences that take over a map's default opening script, and by
    /// tests to reset pending I/O).
    pub fn cancel_all_pending(&mut self) {
        self.pending.clear();
    }

    /// Number of queued delayed actions (tests/diagnostics).
    pub fn pending_action_count(&self) -> usize {
        self.pending.len()
    }

    /// All entities of `classname` (case-insensitive), in entity order.
    pub fn entities_of_class(&self, classname: &str) -> Vec<EntityId> {
        self.entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case(classname))
            .map(|e| e.id)
            .collect()
    }

    /// Whether `entity`'s `parentname` chain reaches an entity of
    /// `classname` (cycle-safe). Used to find train-parented props/doors.
    pub fn has_ancestor_with_class(&self, entity: EntityId, classname: &str) -> bool {
        let mut cursor = self.entity(entity).and_then(|e| e.parent);
        for _ in 0..16 {
            let Some(parent_id) = cursor else {
                return false;
            };
            let Some(parent) = self.entity(parent_id) else {
                return false;
            };
            if parent.classname.eq_ignore_ascii_case(classname) {
                return true;
            }
            cursor = parent.parent;
        }
        false
    }

    /// All hinged physbox entity ids.
    pub fn hinged_box_entities(&self) -> Vec<EntityId> {
        self.entities
            .iter()
            .filter(|e| matches!(e.state, crate::types::EntityState::HingedBox(_)))
            .map(|e| e.id)
            .collect()
    }

    /// Current hinged box state snapshot.
    pub fn hinged_box_snapshot(&self, id: EntityId) -> Option<HingedBoxSnapshot> {
        let entity = self.entity(id)?;
        let crate::types::EntityState::HingedBox(box_state) = &entity.state else {
            return None;
        };
        Some(hinged_box_snapshot_of(entity.transform, box_state))
    }

    /// Read-only access to a hinged box state.
    pub fn hinged_box_state(&self, id: EntityId) -> Option<&HingedBoxState> {
        match &self.entity(id)?.state {
            crate::types::EntityState::HingedBox(state) => Some(state),
            _ => None,
        }
    }

    /// Apply an angular velocity impulse (rad/s, positive = CCW around the
    /// hinge axis / +Z) to a hinged physbox. Typical torque comes from a
    /// player pushing through the turnstile bars.
    pub fn apply_hinge_angular_impulse(
        &mut self,
        id: EntityId,
        delta_radians_per_sec: f32,
    ) -> bool {
        if !delta_radians_per_sec.is_finite() {
            return false;
        }
        let Some(entity) = self.entities.get_mut(id.0 as usize) else {
            return false;
        };
        let crate::types::EntityState::HingedBox(state) = &mut entity.state else {
            return false;
        };
        state.angular_velocity = (state.angular_velocity + delta_radians_per_sec)
            .clamp(-state.max_angular_speed, state.max_angular_speed);
        true
    }

    /// All tracktrain entity ids.
    pub fn track_train_entities(&self) -> Vec<EntityId> {
        self.entities
            .iter()
            .filter(|e| matches!(e.state, crate::types::EntityState::TrackTrain(_)))
            .map(|e| e.id)
            .collect()
    }

    /// Snapshot of a tracktrain's current path state.
    pub fn track_train_snapshot(&self, id: EntityId) -> Option<TrackTrainSnapshot> {
        let entity = self.entity(id)?;
        let crate::types::EntityState::TrackTrain(train) = &entity.state else {
            return None;
        };
        Some(TrackTrainSnapshot {
            current_origin: train.current_origin,
            current_yaw: train.current_yaw,
            speed: train.speed,
            max_speed: train.max_speed,
            current_node: train.current_node,
            next_node: train.next_node,
            initialized: train.initialized,
            transform: entity.transform,
        })
    }

    /// Read-only access to a tracktrain state.
    pub fn track_train_state(&self, id: EntityId) -> Option<&TrackTrainState> {
        match &self.entity(id)?.state {
            crate::types::EntityState::TrackTrain(state) => Some(state),
            _ => None,
        }
    }

    /// Whether all `entity_name` tracktrains are stopped (including
    /// zero-speed/never-started) — intro-sequence helpers.
    pub fn all_named_trains_stopped(&self, name: &str) -> bool {
        let ids = self.find_by_name(name);
        !ids.is_empty()
            && ids.iter().all(|id| {
                self.track_train_state(*id)
                    .is_some_and(|train| train.initialized && train.speed.abs() < 1e-3)
            })
    }

    /// Resolve an output `target` string to concrete entity ids, handling
    /// `!activator`, `!caller`/`!self`, `!player`, exact names, trailing `*`
    /// wildcards, and bare `*`.
    pub fn resolve_target(
        &self,
        target: &str,
        activator: EntityId,
        caller: EntityId,
    ) -> Vec<EntityId> {
        let target = target.trim();
        if target.is_empty() {
            return Vec::new();
        }
        if target.eq_ignore_ascii_case("!activator") {
            return vec![activator];
        }
        if target.eq_ignore_ascii_case("!caller") || target.eq_ignore_ascii_case("!self") {
            return vec![caller];
        }
        if target.eq_ignore_ascii_case("!player") {
            return vec![PLAYER_ENTITY];
        }
        if target == "*" {
            let mut ids: Vec<EntityId> = self
                .entities
                .iter()
                .filter(|e| !e.targetname.is_empty() && !self.template_sources.contains(&e.id))
                .map(|e| e.id)
                .collect();
            ids.sort_by_key(|id| id.0);
            return ids;
        }
        if let Some(prefix) = target.strip_suffix('*') {
            let prefix = prefix.to_ascii_lowercase();
            let mut ids = Vec::new();
            for (name, list) in &self.by_name {
                if name.starts_with(&prefix) {
                    ids.extend(
                        list.iter()
                            .copied()
                            .filter(|id| !self.template_sources.contains(id)),
                    );
                }
            }
            ids.sort_by_key(|id| id.0);
            return ids;
        }
        self.find_by_name(target)
            .into_iter()
            .filter(|id| !self.template_sources.contains(id))
            .collect()
    }

    /// Fire all output connections named `output_name` on `caller`. Used by
    /// map logic and by external systems (e.g. NPC `OnDeath`).
    pub fn fire_output(&mut self, caller: EntityId, output_name: &str, activator: EntityId) {
        self.emit_outputs(caller, output_name, None, activator);
    }

    /// Like [`Self::fire_output`] but overrides the queued output param (used
    /// by `math_counter`'s `OutValue`).
    pub fn fire_output_with_param(
        &mut self,
        caller: EntityId,
        output_name: &str,
        param_override: &str,
        activator: EntityId,
    ) {
        self.emit_outputs(caller, output_name, Some(param_override), activator);
    }

    fn emit_outputs(
        &mut self,
        caller: EntityId,
        output_name: &str,
        param_override: Option<&str>,
        activator: EntityId,
    ) {
        if is_player(caller) {
            return;
        }
        let Some(entity) = self.entities.get_mut(caller.0 as usize) else {
            return;
        };
        let now = self.time;
        let mut seq = self.next_seq;
        let mut actions = Vec::new();
        for output in &mut entity.outputs {
            if !output.def.name.eq_ignore_ascii_case(output_name) || output.remaining == 0 {
                continue;
            }
            if output.remaining > 0 {
                output.remaining -= 1;
            }
            let param = param_override
                .map(str::to_string)
                .unwrap_or_else(|| output.def.param.clone());
            actions.push(PendingAction::FireOutput {
                fire_at: now + output.def.delay,
                seq,
                caller,
                activator,
                target: output.def.target.clone(),
                input: output.def.input.clone(),
                param,
                output: output.def.name.clone(),
                delay: output.def.delay,
            });
            seq += 1;
        }
        self.next_seq = seq;
        self.outputs_fired += actions.len() as u64;
        self.pending.extend(actions);
        if !self.in_pump {
            self.pump_pending();
        }
    }

    fn schedule_relay_enable(&mut self, entity: EntityId, delay: f32) {
        let seq = self.next_seq;
        self.next_seq += 1;
        self.pending.push(PendingAction::EnableRelay {
            fire_at: self.time + delay.max(0.0),
            seq,
            entity,
        });
    }

    fn cancel_pending_for(&mut self, caller: EntityId) {
        // Cancel queued output events fired by this entity; the relay's own
        // EnableRefire timer is internal and stays scheduled.
        self.pending.retain(|action| match action {
            PendingAction::FireOutput { caller: c, .. } => *c != caller,
            PendingAction::EnableRelay { .. } => true,
        });
    }

    fn pump_pending(&mut self) {
        if self.in_pump {
            return;
        }
        self.in_pump = true;
        let mut acted = 0usize;
        loop {
            let mut best: Option<usize> = None;
            for (index, action) in self.pending.iter().enumerate() {
                if action.fire_at() <= self.time + 1e-6 {
                    let better = match best {
                        None => true,
                        Some(b) => {
                            (action.fire_at(), action.seq())
                                < (self.pending[b].fire_at(), self.pending[b].seq())
                        }
                    };
                    if better {
                        best = Some(index);
                    }
                }
            }
            let Some(index) = best else {
                break;
            };
            if acted >= MAX_ACTIONS_PER_TICK {
                self.events.push(EntityEvent::OutputLimitExceeded {
                    limit: MAX_ACTIONS_PER_TICK,
                });
                break;
            }
            let action = self.pending.swap_remove(index);
            acted += 1;
            match action {
                PendingAction::FireOutput {
                    caller,
                    activator,
                    target,
                    input,
                    param,
                    output,
                    delay,
                    ..
                } => {
                    self.events.push(EntityEvent::OutputFired {
                        caller,
                        output,
                        target: target.clone(),
                        input: input.clone(),
                        param: param.clone(),
                        activator,
                        delay,
                    });
                    self.deliver_input(&target, &input, &param, activator, caller);
                }
                PendingAction::EnableRelay { entity, .. } => {
                    if let Some(ent) = self.entities.get_mut(entity.0 as usize) {
                        if let crate::types::EntityState::Relay(relay) = &mut ent.state {
                            if !relay.removed {
                                relay.enabled = true;
                            }
                        }
                    }
                }
            }
        }
        self.in_pump = false;
    }

    fn deliver_input(
        &mut self,
        target: &str,
        input: &str,
        param: &str,
        activator: EntityId,
        caller: EntityId,
    ) {
        let targets = self.resolve_target(target, activator, caller);
        for id in targets {
            self.accept_input(id, input, param, activator, caller);
        }
    }

    /// Deliver an input to one entity (or the player pseudo-entity).
    pub fn accept_input(
        &mut self,
        target: EntityId,
        input: &str,
        param: &str,
        activator: EntityId,
        _caller: EntityId,
    ) {
        if is_player(target) {
            self.events.push(EntityEvent::PlayerInput {
                input: input.to_string(),
                param: param.to_string(),
            });
            if !self.in_pump {
                self.pump_pending();
            }
            return;
        }
        let Some(index) = usize::try_from(target.0)
            .ok()
            .filter(|&i| i < self.entities.len())
        else {
            return;
        };
        if input.trim().eq_ignore_ascii_case("addoutput") {
            if let Some(def) = parse_add_output_param(param) {
                self.entities[index].outputs.push(EntityOutput::new(def));
            }
            if !self.in_pump {
                self.pump_pending();
            }
            return;
        }
        let classname = self.entities[index].classname.clone();
        if classname.starts_with("npc_") {
            self.events.push(EntityEvent::NpcInput {
                entity: target,
                input: input.to_string(),
                param: param.to_string(),
            });
            if !self.in_pump {
                self.pump_pending();
            }
            return;
        }
        let lower = input.trim().to_ascii_lowercase();
        let mut fires: Vec<(String, Option<String>)> = Vec::new();
        let mut relay_reenable: Option<(EntityId, f32)> = None;
        let mut cancel_pending = false;
        let mut teleport_event: Option<(Vec3, f32, f32)> = None;
        let activator_for_fire = activator;

        {
            let entity = &mut self.entities[index];
            let entity_id = entity.id;
            match &mut entity.state {
                crate::types::EntityState::Relay(relay) => match lower.as_str() {
                    "trigger" => {
                        if relay.enabled && !relay.removed {
                            if relay.remove_on_fire {
                                relay.removed = true;
                                relay.enabled = false;
                            } else if !relay.fast_retrigger {
                                relay.enabled = false;
                                let max_delay = entity
                                    .outputs
                                    .iter()
                                    .filter(|o| o.def.name.eq_ignore_ascii_case("OnTrigger"))
                                    .map(|o| o.def.delay)
                                    .fold(0.0f32, f32::max);
                                relay_reenable = Some((entity_id, max_delay + RELAY_REFIRE_MARGIN));
                            }
                            fires.push(("OnTrigger".to_string(), None));
                        }
                    }
                    "enable" | "enablerefire" => {
                        if !relay.removed {
                            relay.enabled = true;
                        }
                    }
                    "disable" => relay.enabled = false,
                    "toggle" => {
                        if !relay.removed {
                            relay.enabled = !relay.enabled;
                        }
                    }
                    "cancelpending" => cancel_pending = true,
                    _ => {}
                },
                crate::types::EntityState::Auto { .. } => {}
                crate::types::EntityState::Timer(timer) => match lower.as_str() {
                    "enable" => {
                        if !timer.enabled {
                            timer.enabled = true;
                            timer.remaining = timer.refire;
                        }
                    }
                    "disable" => timer.enabled = false,
                    "toggle" => {
                        timer.enabled = !timer.enabled;
                        if timer.enabled {
                            timer.remaining = timer.refire;
                        }
                    }
                    "reset" => {
                        timer.remaining = timer.refire;
                    }
                    "setrefiretime" => {
                        if let Ok(v) = param.trim().parse::<f32>() {
                            if v.is_finite() && v >= 0.0 {
                                timer.refire = v;
                                timer.remaining = v;
                            }
                        }
                    }
                    _ => {}
                },
                crate::types::EntityState::Counter(counter) => {
                    handle_counter_input(counter, &lower, param, &mut fires);
                }
                crate::types::EntityState::Case(case) => {
                    handle_case_input(case, &lower, param, &mut fires);
                }
                crate::types::EntityState::Trigger(trigger) => match lower.as_str() {
                    "enable" => {
                        if !(trigger.kind == TriggerKind::Once && trigger.fired_once)
                            && !(trigger.kind == TriggerKind::ChangeLevel && trigger.fired_once)
                        {
                            trigger.enabled = true;
                        }
                    }
                    "disable" | "disableandendtouch" => {
                        trigger.enabled = false;
                        trigger.touching.clear();
                    }
                    "toggle" => {
                        if trigger.enabled {
                            trigger.enabled = false;
                            trigger.touching.clear();
                        } else if !(trigger.kind == TriggerKind::Once && trigger.fired_once) {
                            trigger.enabled = true;
                        }
                    }
                    "setdamage" => {
                        if let Ok(v) = param.trim().parse::<f32>() {
                            if v.is_finite() && v >= 0.0 {
                                trigger.damage = v;
                            }
                        }
                    }
                    _ => {}
                },
                crate::types::EntityState::Door(door) => {
                    handle_door_input(door, &lower, param, &mut fires);
                }
                crate::types::EntityState::Button(button) => {
                    handle_button_input(button, &lower, param, &mut fires);
                }
                crate::types::EntityState::TrackTrain(train) => {
                    handle_train_input(train, &lower, param, entity_id, &mut fires);
                }
                crate::types::EntityState::PointTeleport(_) => {
                    if lower == "teleport" {
                        teleport_event =
                            Some((entity.world_origin, entity.angles[1], entity.angles[0]));
                    }
                }
                crate::types::EntityState::PathTrack(_)
                | crate::types::EntityState::HingedBox(_)
                | crate::types::EntityState::Inert => {}
            }
        }

        if let Some((position, yaw_deg, pitch_deg)) = teleport_event {
            self.events.push(EntityEvent::TeleportPlayer {
                position,
                yaw_deg,
                pitch_deg,
                source: target,
            });
        }
        if cancel_pending {
            self.cancel_pending_for(target);
        }
        for (output_name, param_override) in fires {
            self.emit_outputs(
                target,
                &output_name,
                param_override.as_deref(),
                activator_for_fire,
            );
        }
        if let Some((entity, delay)) = relay_reenable {
            self.schedule_relay_enable(entity, delay);
        }
        // Inert entities are owned by higher-level runtimes (engine-story):
        // surface every delivered input so they can drive their state
        // machines and fire outputs back through this system.
        if matches!(self.entities[index].state, crate::types::EntityState::Inert) {
            self.events.push(EntityEvent::EntityInput {
                entity: target,
                input: input.to_string(),
                param: param.to_string(),
                activator,
            });
        }
        if !self.in_pump {
            self.pump_pending();
        }
    }

    /// Advance the entity simulation by `dt` seconds and process triggers,
    /// timers, movers and queued outputs.
    pub fn tick(&mut self, dt: f32, ctx: &TickContext<'_>) {
        let dt = if dt.is_finite() && dt > 0.0 {
            dt.min(1.0)
        } else {
            0.0
        };
        self.time += dt;
        self.in_pump = true;

        if !self.initialized {
            self.initialized = true;
            self.fire_logic_auto();
        }

        self.update_timers(dt);
        self.update_tracktrains(dt);
        self.update_movers(dt);
        self.update_hinged_boxes(dt);
        self.recompute_transforms();
        self.update_triggers(ctx);

        self.in_pump = false;
        self.pump_pending();
    }

    fn fire_logic_auto(&mut self) {
        let mut fired = Vec::new();
        for entity in &mut self.entities {
            if let crate::types::EntityState::Auto {
                fired: has_fired, ..
            } = &mut entity.state
            {
                if !*has_fired {
                    *has_fired = true;
                    fired.push(entity.id);
                }
            }
        }
        for id in fired {
            // Fresh single-player map load: SDK fires the load-type output
            // (`OnNewGame` for a new game) and then `OnMapSpawn`.
            self.emit_outputs(id, "OnNewGame", None, id);
            self.emit_outputs(id, "OnMapSpawn", None, id);
        }
    }

    fn update_timers(&mut self, dt: f32) {
        let mut to_fire: Vec<(EntityId, usize)> = Vec::new();
        for entity in &mut self.entities {
            if let crate::types::EntityState::Timer(timer) = &mut entity.state {
                if !timer.enabled {
                    continue;
                }
                if timer.refire <= 0.0 {
                    to_fire.push((entity.id, 1));
                } else {
                    timer.remaining -= dt;
                    let mut count = 0usize;
                    while timer.remaining <= 1e-6 && count < 64 {
                        timer.remaining += timer.refire;
                        count += 1;
                    }
                    if count > 0 {
                        to_fire.push((entity.id, count));
                    }
                }
            }
        }
        for (id, count) in to_fire {
            for _ in 0..count {
                self.emit_outputs(id, "OnTimer", None, id);
            }
        }
    }

    fn update_movers(&mut self, dt: f32) {
        let mut fires: Vec<(EntityId, &'static str)> = Vec::new();
        for entity in &mut self.entities {
            match &mut entity.state {
                crate::types::EntityState::Door(door) => {
                    let rate =
                        mover_rate(door.rotating, door.travel, door.distance_deg, door.speed);
                    match door.state {
                        DoorState::Opening => {
                            door.open_amount = (door.open_amount + rate * dt).min(1.0);
                            if door.open_amount >= 1.0 {
                                door.open_amount = 1.0;
                                door.state = DoorState::Open;
                                door.wait_elapsed = 0.0;
                                fires.push((entity.id, "OnFullyOpen"));
                            }
                        }
                        DoorState::Closing => {
                            door.open_amount = (door.open_amount - rate * dt).max(0.0);
                            if door.open_amount <= 0.0 {
                                door.open_amount = 0.0;
                                door.state = DoorState::Closed;
                                door.wait_elapsed = 0.0;
                                fires.push((entity.id, "OnFullyClosed"));
                            }
                        }
                        DoorState::Open => {
                            if !door.no_auto_return && door.wait >= 0.0 {
                                door.wait_elapsed += dt;
                                if door.wait_elapsed >= door.wait {
                                    door.state = DoorState::Closing;
                                    door.wait_elapsed = 0.0;
                                    fires.push((entity.id, "OnClose"));
                                }
                            }
                        }
                        DoorState::Closed => {}
                    }
                }
                crate::types::EntityState::Button(button) => {
                    let rate = mover_rate(false, button.travel, 0.0, button.speed);
                    if button.moving_in {
                        button.press_amount = (button.press_amount + rate * dt).min(1.0);
                        if button.press_amount >= 1.0 {
                            button.moving_in = false;
                            button.wait_elapsed = 0.0;
                            fires.push((entity.id, "OnIn"));
                        }
                    } else if button.returning {
                        button.press_amount = (button.press_amount - rate * dt).max(0.0);
                        if button.press_amount <= 0.0 {
                            button.returning = false;
                            button.pressed = false;
                            fires.push((entity.id, "OnOut"));
                        }
                    } else if button.pressed
                        && !button.toggle
                        && !button.stay_pushed
                        && button.wait >= 0.0
                    {
                        button.wait_elapsed += dt;
                        if button.wait_elapsed >= button.wait {
                            button.returning = true;
                            button.wait_elapsed = 0.0;
                        }
                    } else if !button.pressed && !button.returning && button.press_amount > 0.0 {
                        // Defensive: settle residual travel back to 0.
                        button.returning = true;
                    }
                }
                _ => {}
            }
        }
        for (id, output) in fires {
            self.emit_outputs(id, output, None, id);
        }
    }

    fn update_hinged_boxes(&mut self, dt: f32) {
        for entity in &mut self.entities {
            if let crate::types::EntityState::HingedBox(state) = &mut entity.state {
                state.angle += state.angular_velocity * dt;
                // Exponential angular damping (hinge friction + air drag).
                if state.angular_damping > 0.0 {
                    state.angular_velocity *= (-state.angular_damping * dt).exp();
                }
                if state.angular_velocity.abs() < 0.02 {
                    state.angular_velocity = 0.0;
                }
                if !state.angle.is_finite() {
                    state.angle = 0.0;
                    state.angular_velocity = 0.0;
                }
            }
        }
    }

    fn update_tracktrains(&mut self, dt: f32) {
        // Fast path: once every track train is initialized and stopped there
        // is no need to rebuild the path_track string lookup maps each tick.
        let needs_update = self.entities.iter().any(|entity| {
            matches!(
                &entity.state,
                crate::types::EntityState::TrackTrain(train)
                    if !train.initialized || train.speed.abs() > 1e-6
            )
        });
        if !needs_update {
            return;
        }
        // Snapshot path_track origins/targets and targetname lookup once.
        let mut path_info: HashMap<EntityId, (Vec3, Option<EntityId>, String)> = HashMap::new();
        let mut path_by_name: HashMap<String, EntityId> = HashMap::new();
        for entity in &self.entities {
            if let crate::types::EntityState::PathTrack(track) = &entity.state {
                if !entity.targetname.is_empty() {
                    path_by_name
                        .entry(entity.targetname.trim().to_ascii_lowercase())
                        .or_insert(entity.id);
                }
                // Next node is resolved in the second pass below.
                path_info.insert(entity.id, (entity.origin, None, track.target_name.clone()));
            }
        }
        // Second pass: resolve next path ids (path_track target keys).
        let names: Vec<(EntityId, String)> = path_info
            .iter()
            .filter_map(|(&id, (_, _, target))| {
                (!target.is_empty()).then_some((id, target.to_ascii_lowercase()))
            })
            .collect();
        for (id, target) in names {
            if let Some(next_id) = path_by_name.get(&target).copied() {
                if let Some(entry) = path_info.get_mut(&id) {
                    entry.1 = Some(next_id);
                }
            }
        }

        let train_ids: Vec<EntityId> = self
            .entities
            .iter()
            .filter(|e| matches!(e.state, crate::types::EntityState::TrackTrain(_)))
            .map(|e| e.id)
            .collect();
        let mut pass_nodes: Vec<(EntityId, EntityId)> = Vec::new();

        for train_id in train_ids {
            let Some(index) = usize::try_from(train_id.0).ok() else {
                continue;
            };
            let Some(entity) = self.entities.get_mut(index) else {
                continue;
            };
            let crate::types::EntityState::TrackTrain(train) = &mut entity.state else {
                continue;
            };
            if !train.initialized {
                train.initialized = true;
                train.current_origin = entity.origin;
                train.current_yaw = entity.angles[1];
                let target_key = train.target_name.trim().to_ascii_lowercase();
                if let Some(&node_id) = path_by_name.get(&target_key) {
                    let (node_pos, next_node, _) = path_info.get(&node_id).cloned().unwrap_or((
                        entity.origin,
                        None,
                        String::new(),
                    ));
                    train.current_node = Some(node_id);
                    train.next_node = next_node;
                    train.current_origin = node_pos + Vec3::Z * train.height;
                    if let Some(next_id) = next_node {
                        if let Some((next_pos, _, _)) = path_info.get(&next_id) {
                            let dir = *next_pos - node_pos;
                            if dir.x * dir.x + dir.y * dir.y > 1e-6 {
                                train.current_yaw = dir.y.atan2(dir.x).to_degrees();
                            }
                        }
                    }
                    pass_nodes.push((node_id, train_id));
                } else {
                    train.current_node = None;
                    train.next_node = None;
                }
            }
            if train.speed.abs() <= 1e-6 {
                continue;
            }
            let mut remaining_distance = train.speed.abs() * dt;
            let direction_sign = if train.speed < 0.0 { -1.0 } else { 1.0 };
            let mut guard = 0;
            while remaining_distance > 1e-5 && guard < 16 {
                guard += 1;
                let Some(next_id) = train.next_node else {
                    train.speed = 0.0;
                    break;
                };
                let Some((target_pos, _, _)) = path_info.get(&next_id) else {
                    train.speed = 0.0;
                    break;
                };
                let target = *target_pos + Vec3::Z * train.height;
                let delta = target - train.current_origin;
                let dist = delta.length();
                if dist <= 1e-4 {
                    // Already at the node: arrive immediately.
                    train.current_node = Some(next_id);
                    pass_nodes.push((next_id, train_id));
                    train.next_node = path_info.get(&next_id).and_then(|(_, n, _)| *n);
                    continue;
                }
                if remaining_distance < dist {
                    train.current_origin += delta / dist * (remaining_distance * direction_sign);
                    train.distance_travelled += remaining_distance;
                    remaining_distance = 0.0;
                } else {
                    train.current_origin = target;
                    train.distance_travelled += dist;
                    remaining_distance -= dist;
                    train.current_node = Some(next_id);
                    pass_nodes.push((next_id, train_id));
                    let next_next = path_info.get(&next_id).and_then(|(_, n, _)| *n);
                    train.next_node = next_next;
                    // Update facing yaw along the outgoing path direction
                    // (look ahead `wheels` units where available).
                    let look_dist = train.wheels.max(100.0);
                    let look_point = look_ahead_path(target, next_id, look_dist, &path_info);
                    let dir = look_point - target;
                    if dir.x * dir.x + dir.y * dir.y > 1e-4 {
                        train.current_yaw = dir.y.atan2(dir.x).to_degrees();
                    }
                    if next_next.is_none() {
                        // Dead end: stop when reaching end of track.
                        train.old_speed = train.speed;
                        train.speed = 0.0;
                        break;
                    }
                }
            }
        }
        for (node_id, train_id) in pass_nodes {
            self.fire_output(node_id, "OnPass", train_id);
        }
    }

    /// Recompute every entity's world transform from its own state and
    /// parentname hierarchy:
    /// `final = parent_delta * own_transform`,
    /// `parent_delta = parent_final * parent_base^-1`.
    fn recompute_transforms(&mut self) {
        let count = self.entities.len();
        let mut own = std::mem::take(&mut self.scratch_own);
        own.clear();
        own.reserve(count);
        for entity in &self.entities {
            let transform = match &entity.state {
                crate::types::EntityState::Door(door) => {
                    door_own_transform(door, entity.origin, entity.base_transform)
                }
                crate::types::EntityState::Button(button) => {
                    let delta = button.move_dir * button.travel * button.press_amount;
                    Mat4::from_translation(delta) * entity.base_transform
                }
                crate::types::EntityState::TrackTrain(train) => {
                    if train.initialized {
                        Mat4::from_translation(train.current_origin)
                            * Mat4::from_rotation_z(train.current_yaw.to_radians())
                    } else {
                        entity.base_transform
                    }
                }
                crate::types::EntityState::HingedBox(hinged) => {
                    let axis = if hinged.axis.length_squared() > 1e-8 {
                        hinged.axis.normalize()
                    } else {
                        Vec3::Z
                    };
                    let rotation = Mat4::from_axis_angle(axis, hinged.angle);
                    let pivot = hinged.pivot;
                    Mat4::from_translation(pivot)
                        * rotation
                        * Mat4::from_translation(-pivot)
                        * entity.base_transform
                }
                _ => {
                    // Unparented entities may be moved at runtime by direct
                    // `world_origin` updates (e.g. logic_measure_movement /
                    // scripted MoveEntity): fold the offset from spawn origin
                    // into their own transform before parent motion is applied.
                    if entity.parent.is_none() {
                        let offset = entity.world_origin - entity.origin;
                        Mat4::from_translation(offset) * entity.base_transform
                    } else {
                        entity.base_transform
                    }
                }
            };
            own.push(transform);
        }
        let mut parents = std::mem::take(&mut self.scratch_parents);
        parents.clear();
        parents.extend(self.entities.iter().map(|e| e.parent));
        let mut bases = std::mem::take(&mut self.scratch_bases);
        bases.clear();
        bases.extend(self.entities.iter().map(|e| e.base_transform));
        let mut final_transforms = std::mem::take(&mut self.scratch_final);
        final_transforms.clear();
        final_transforms.resize(count, None);
        let mut visiting = std::mem::take(&mut self.scratch_visiting);
        visiting.clear();
        visiting.resize(count, false);
        for index in 0..count {
            let transform = resolve_entity_transform(
                index,
                &own,
                &parents,
                &bases,
                &mut final_transforms,
                &mut visiting,
            );
            if let Some(entity) = self.entities.get_mut(index) {
                entity.transform = transform;
                entity.world_origin = transform.transform_point3(Vec3::ZERO);
                // Parented triggers follow their parent's live transform.
                if let crate::types::EntityState::Trigger(trigger) = &mut entity.state {
                    if let Some((mins, maxs)) = entity.model_bounds {
                        trigger.volume =
                            Some(crate::types::Obb::from_local_aabb(mins, maxs, transform));
                    }
                }
            }
        }
        self.scratch_own = own;
        self.scratch_parents = parents;
        self.scratch_bases = bases;
        self.scratch_final = final_transforms;
        self.scratch_visiting = visiting;
    }

    fn update_triggers(&mut self, ctx: &TickContext<'_>) {
        struct ActorBox {
            id: EntityId,
            mins: Vec3,
            maxs: Vec3,
        }
        let mut actors: Vec<ActorBox> = Vec::new();
        if let Some(PlayerActor { position, hull }) = ctx.player {
            let mins = position + hull.mins.min(hull.maxs);
            let maxs = position + hull.mins.max(hull.maxs);
            actors.push(ActorBox {
                id: PLAYER_ENTITY,
                mins,
                maxs,
            });
        }
        for npc in ctx.npcs {
            if !npc.alive {
                continue;
            }
            let mins = npc.position + npc.hull.mins.min(npc.hull.maxs);
            let maxs = npc.position + npc.hull.mins.max(npc.hull.maxs);
            actors.push(ActorBox {
                id: npc.id,
                mins,
                maxs,
            });
        }

        let mut fires: Vec<(EntityId, &'static str, EntityId)> = Vec::new();
        let mut events: Vec<EntityEvent> = Vec::new();
        let mut entered: Vec<EntityId> = Vec::new();
        let mut inside_ids: Vec<EntityId> = Vec::new();
        let mut left: Vec<EntityId> = Vec::new();

        for entity in &mut self.entities {
            let trigger_entity_id = entity.id;
            let now = self.time;
            let spawn_flags = entity.spawn_flags;
            let crate::types::EntityState::Trigger(trigger) = &mut entity.state else {
                continue;
            };

            if !trigger.enabled {
                trigger.touching.clear();
                continue;
            }
            let Some(volume) = trigger.volume else {
                trigger.touching.clear();
                continue;
            };
            // Spawnflag filters (SDK triggers.h): 0x01 clients, 0x02 NPCs,
            // 0x40 allow all. An explicit zero spawnflags mask accepts both.
            let allow_player = spawn_flags == 0 || spawn_flags & (0x01 | 0x40) != 0;
            let allow_npcs = spawn_flags == 0 || spawn_flags & (0x02 | 0x40) != 0;

            entered.clear();
            inside_ids.clear();
            for actor in &actors {
                let allowed = if is_player(actor.id) {
                    allow_player
                } else {
                    allow_npcs
                };
                let inside = allowed && volume.intersects_aabb(actor.mins, actor.maxs);
                if inside {
                    inside_ids.push(actor.id);
                    if !trigger.touching.contains(&actor.id) {
                        entered.push(actor.id);
                    }
                }
            }
            // Leaving actors: preserve deterministic order by actor order.
            left.clear();
            for actor in &actors {
                if !inside_ids.contains(&actor.id) && trigger.touching.contains(&actor.id) {
                    left.push(actor.id);
                }
            }

            for actor_id in &left {
                trigger.touching.remove(actor_id);
                fires.push((trigger_entity_id, "OnEndTouch", *actor_id));
            }

            for actor_id in &entered {
                trigger.touching.insert(*actor_id);
                fires.push((trigger_entity_id, "OnStartTouch", *actor_id));

                match trigger.kind {
                    TriggerKind::Multiple => {
                        if trigger.wait <= 0.0 || now + 1e-6 >= trigger.next_refire {
                            fires.push((trigger_entity_id, "OnTrigger", *actor_id));
                            trigger.next_refire = if trigger.wait > 0.0 {
                                now + trigger.wait
                            } else {
                                0.0
                            };
                        }
                    }
                    TriggerKind::Once => {
                        if !trigger.fired_once {
                            trigger.fired_once = true;
                            trigger.enabled = false;
                            fires.push((trigger_entity_id, "OnTrigger", *actor_id));
                        }
                    }
                    TriggerKind::ChangeLevel => {
                        if is_player(*actor_id) && !trigger.fired_once {
                            trigger.fired_once = true;
                            trigger.enabled = false;
                            events.push(EntityEvent::ChangeLevel {
                                map: trigger.changelevel_map.clone(),
                                landmark: trigger.landmark.clone(),
                            });
                        }
                    }
                    TriggerKind::Hurt => {
                        if now + 1e-6 >= trigger.hurt_next {
                            trigger.hurt_next = now + TRIGGER_HURT_INTERVAL;
                            emit_damage(
                                *actor_id,
                                trigger.damage,
                                trigger.damage_type,
                                trigger_entity_id,
                                &mut fires,
                                &mut events,
                            );
                        }
                    }
                }
            }

            // Repeating logic while actors remain inside.
            if !entered.is_empty() || !inside_ids.is_empty() {
                match trigger.kind {
                    TriggerKind::Multiple => {
                        if trigger.wait > 0.0 && now + 1e-6 >= trigger.next_refire {
                            if let Some(&first_inside) = inside_ids.first() {
                                if !entered.contains(&first_inside) {
                                    fires.push((trigger_entity_id, "OnTrigger", first_inside));
                                }
                                trigger.next_refire = now + trigger.wait;
                            }
                        }
                    }
                    TriggerKind::Hurt if now + 1e-6 >= trigger.hurt_next => {
                        trigger.hurt_next = now + TRIGGER_HURT_INTERVAL;
                        for actor_id in &inside_ids {
                            if !entered.contains(actor_id) {
                                emit_damage(
                                    *actor_id,
                                    trigger.damage,
                                    trigger.damage_type,
                                    trigger_entity_id,
                                    &mut fires,
                                    &mut events,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }

            if trigger.kind == TriggerKind::Once && trigger.fired_once {
                trigger.touching.clear();
            }
        }

        self.events.extend(events);
        for (caller, output, activator) in fires {
            self.emit_outputs(caller, output, None, activator);
        }
    }

    pub fn snapshot(&self, id: EntityId) -> Option<EntitySnapshot> {
        let entity = self.entity(id)?;
        let mover = match &entity.state {
            crate::types::EntityState::Door(door) => Some(MoverSnapshot {
                moving: matches!(door.state, DoorState::Opening | DoorState::Closing),
                open_amount: door.open_amount,
                locked: door.locked,
                door_state: Some(door.state),
                pressing: false,
                press_amount: door.open_amount,
            }),
            crate::types::EntityState::Button(button) => Some(MoverSnapshot {
                moving: button.moving_in || button.returning,
                open_amount: button.press_amount,
                locked: button.locked,
                door_state: None,
                pressing: button.pressed,
                press_amount: button.press_amount,
            }),
            _ => None,
        };
        let trigger_volume = match &entity.state {
            crate::types::EntityState::Trigger(trigger) => {
                trigger.volume.map(|volume| volume.aabb())
            }
            _ => None,
        };
        let hinged_box = match &entity.state {
            crate::types::EntityState::HingedBox(state) => {
                Some(hinged_box_snapshot_of(entity.transform, state))
            }
            _ => None,
        };
        let track_train = match &entity.state {
            crate::types::EntityState::TrackTrain(train) => Some(TrackTrainSnapshot {
                current_origin: train.current_origin,
                current_yaw: train.current_yaw,
                speed: train.speed,
                max_speed: train.max_speed,
                current_node: train.current_node,
                next_node: train.next_node,
                initialized: train.initialized,
                transform: entity.transform,
            }),
            _ => None,
        };
        Some(EntitySnapshot {
            id: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            origin: entity.world_origin,
            transform: entity.transform,
            mover,
            trigger_volume,
            enabled: entity.state.is_enabled(),
            hinged_box,
            track_train,
        })
    }

    pub fn snapshots(&self) -> Vec<EntitySnapshot> {
        self.entities
            .iter()
            .filter_map(|e| self.snapshot(e.id))
            .collect()
    }
}

fn emit_damage(
    actor: EntityId,
    amount: f32,
    damage_type: i32,
    source: EntityId,
    fires: &mut Vec<(EntityId, &'static str, EntityId)>,
    events: &mut Vec<EntityEvent>,
) {
    if amount <= 0.0 {
        return;
    }
    if is_player(actor) {
        events.push(EntityEvent::PlayerHurt {
            amount,
            damage_type,
            source,
        });
        fires.push((source, "OnHurtPlayer", actor));
        fires.push((source, "OnHurt", actor));
    } else {
        events.push(EntityEvent::NpcHurt {
            entity: actor,
            amount,
            damage_type,
            source,
        });
        fires.push((source, "OnHurt", actor));
    }
}

fn mover_rate(rotating: bool, travel: f32, distance_deg: f32, speed: f32) -> f32 {
    let span = if rotating {
        distance_deg.abs()
    } else {
        travel.abs()
    };
    if span <= 1e-4 {
        return 1.0e6; // effectively instant
    }
    (speed / span).max(0.0)
}

fn door_own_transform(door: &DoorStateData, origin: Vec3, base_transform: Mat4) -> Mat4 {
    if door.rotating {
        let angle = door.distance_deg.to_radians() * door.open_amount;
        let rotation = if door.axis == Vec3::X {
            Mat4::from_rotation_x(angle)
        } else if door.axis == Vec3::Y {
            Mat4::from_rotation_y(angle)
        } else {
            Mat4::from_rotation_z(angle)
        };
        let pivot = origin;
        Mat4::from_translation(pivot) * rotation * Mat4::from_translation(-pivot) * base_transform
    } else {
        let delta = door.move_dir * door.travel * door.open_amount;
        Mat4::from_translation(delta) * base_transform
    }
}

fn hinged_box_snapshot_of(transform: Mat4, state: &HingedBoxState) -> HingedBoxSnapshot {
    HingedBoxSnapshot {
        angle: state.angle,
        angular_velocity: state.angular_velocity,
        pivot: state.pivot,
        axis: state.axis,
        local_mins: state.local_mins,
        local_maxs: state.local_maxs,
        transform,
    }
}

fn resolve_entity_transform(
    index: usize,
    own: &[Mat4],
    parents: &[Option<EntityId>],
    bases: &[Mat4],
    memo: &mut [Option<Mat4>],
    visiting: &mut [bool],
) -> Mat4 {
    if let Some(transform) = memo[index] {
        return transform;
    }
    let own_transform = own[index];
    if visiting[index] {
        // Parentname cycle: break it by treating this node as unparented.
        return own_transform;
    }
    visiting[index] = true;
    let result = match parents.get(index).copied().flatten() {
        Some(parent_id) => {
            let parent_index = parent_id.0 as usize;
            if parent_index != index && parent_index < own.len() {
                let parent_final =
                    resolve_entity_transform(parent_index, own, parents, bases, memo, visiting);
                let parent_base_inv = bases[parent_index].inverse();
                parent_final * parent_base_inv * own_transform
            } else {
                own_transform
            }
        }
        None => own_transform,
    };
    visiting[index] = false;
    memo[index] = Some(result);
    result
}

/// Walk upcoming path_track segments from `start_pos`/`node_id` up to
/// `distance` units and return the point reached (used for train yaw).
fn look_ahead_path(
    start_pos: Vec3,
    node_id: EntityId,
    distance: f32,
    path_info: &HashMap<EntityId, (Vec3, Option<EntityId>, String)>,
) -> Vec3 {
    let mut current = start_pos;
    let mut remaining = distance.max(0.0);
    let mut next = path_info.get(&node_id).and_then(|(_, n, _)| *n);
    let mut guard = 0;
    while remaining > 1e-4 && guard < 16 {
        guard += 1;
        let Some(next_id) = next else {
            break;
        };
        let Some((next_pos, next_next, _)) = path_info.get(&next_id) else {
            break;
        };
        let delta = *next_pos - current;
        let dist = delta.length();
        if dist <= 1e-4 {
            next = *next_next;
            continue;
        }
        if remaining <= dist {
            current += delta / dist * remaining;
            break;
        }
        current = *next_pos;
        remaining -= dist;
        next = *next_next;
    }
    if (current - start_pos).length_squared() < 1e-6 {
        // Fall back to the immediate next node position (or start itself).
        path_info
            .get(&node_id)
            .and_then(|(_, n, _)| *n)
            .and_then(|id| path_info.get(&id))
            .map(|(pos, _, _)| *pos)
            .unwrap_or(start_pos)
    } else {
        current
    }
}

fn handle_train_input(
    train: &mut TrackTrainState,
    input: &str,
    param: &str,
    train_id: EntityId,
    fires: &mut Vec<(String, Option<String>)>,
) {
    let _ = train_id;
    let clamp_speed = |speed: f32| speed.clamp(0.0, train.max_speed);
    match input {
        "setspeed" => {
            let scale = parse_f32_param(param, 0.0).clamp(0.0, 1.0);
            let new_speed = train.max_speed * scale;
            if new_speed != train.speed {
                if train.speed == 0.0 && new_speed != 0.0 {
                    fires.push(("OnStart".to_string(), None));
                }
                train.speed = new_speed;
            }
        }
        "setspeedreal" => {
            let new_speed = clamp_speed(parse_f32_param(param, 0.0).abs());
            if train.speed == 0.0 && new_speed != 0.0 {
                fires.push(("OnStart".to_string(), None));
            }
            train.speed = new_speed;
        }
        "setspeeddir" | "setspeeddiraccel" => {
            let value = parse_f32_param(param, 0.0);
            let new_speed = train.max_speed * value.abs().clamp(0.0, 1.0);
            if train.speed == 0.0 && new_speed != 0.0 {
                fires.push(("OnStart".to_string(), None));
            }
            train.speed = new_speed;
        }
        "startforward" => {
            if train.speed == 0.0 {
                fires.push(("OnStart".to_string(), None));
            }
            train.speed = train.max_speed;
        }
        "startbackward" => {
            if train.speed == 0.0 {
                fires.push(("OnStart".to_string(), None));
            }
            train.speed = train.max_speed;
        }
        "stop" => {
            train.old_speed = train.speed;
            train.speed = 0.0;
        }
        "resume" => {
            if train.old_speed.abs() > 0.0 {
                train.speed = train.old_speed.abs();
            }
        }
        "toggle" => {
            if train.speed == 0.0 {
                train.speed = train.max_speed;
            } else {
                train.old_speed = train.speed;
                train.speed = 0.0;
            }
        }
        "reverse" => {
            // Backward traversal requires previous-link tracking; this
            // slice keeps forward-only path movement (documented).
        }
        _ => {}
    }
}

fn handle_door_input(
    door: &mut DoorStateData,
    input: &str,
    param: &str,
    fires: &mut Vec<(String, Option<String>)>,
) {
    match input {
        "open" => {
            if door.locked {
                fires.push(("OnLockedUse".to_string(), None));
                return;
            }
            if matches!(door.state, DoorState::Closed | DoorState::Closing) {
                door.state = DoorState::Opening;
                door.wait_elapsed = 0.0;
                fires.push(("OnOpen".to_string(), None));
            }
        }
        "close" => {
            if matches!(door.state, DoorState::Open | DoorState::Opening) {
                door.state = DoorState::Closing;
                door.wait_elapsed = 0.0;
                fires.push(("OnClose".to_string(), None));
            }
        }
        "toggle" => {
            if matches!(door.state, DoorState::Open | DoorState::Opening) {
                door.state = DoorState::Closing;
                door.wait_elapsed = 0.0;
                fires.push(("OnClose".to_string(), None));
            } else if door.locked {
                fires.push(("OnLockedUse".to_string(), None));
            } else {
                door.state = DoorState::Opening;
                door.wait_elapsed = 0.0;
                fires.push(("OnOpen".to_string(), None));
            }
        }
        "use" => {
            if matches!(door.state, DoorState::Closed | DoorState::Closing) {
                if door.locked {
                    fires.push(("OnLockedUse".to_string(), None));
                } else {
                    door.state = DoorState::Opening;
                    door.wait_elapsed = 0.0;
                    fires.push(("OnOpen".to_string(), None));
                }
            } else {
                door.state = DoorState::Closing;
                door.wait_elapsed = 0.0;
                fires.push(("OnClose".to_string(), None));
            }
        }
        "lock" => door.locked = true,
        "unlock" => door.locked = false,
        "togglelock" => door.locked = !door.locked,
        "setspeed" => {
            if let Ok(value) = param.trim().parse::<f32>() {
                if value.is_finite() && value > 0.0 {
                    door.speed = value;
                }
            }
        }
        "setopenamount" => {
            if let Ok(value) = param.trim().parse::<f32>() {
                if value.is_finite() {
                    door.open_amount = value.clamp(0.0, 1.0);
                    door.state = if door.open_amount >= 1.0 {
                        DoorState::Open
                    } else if door.open_amount <= 0.0 {
                        DoorState::Closed
                    } else {
                        door.state
                    };
                }
            }
        }
        _ => {}
    }
}

fn handle_button_input(
    button: &mut ButtonStateData,
    input: &str,
    param: &str,
    fires: &mut Vec<(String, Option<String>)>,
) {
    match input {
        "press" | "use" | "pressin" => {
            if button.locked {
                fires.push(("OnUseLocked".to_string(), None));
                return;
            }
            if button.toggle {
                if !button.pressed {
                    button.pressed = true;
                    button.moving_in = true;
                    button.returning = false;
                    button.wait_elapsed = 0.0;
                    fires.push(("OnPressed".to_string(), None));
                } else {
                    button.pressed = false;
                    button.moving_in = false;
                    button.returning = true;
                    button.wait_elapsed = 0.0;
                }
            } else if !button.pressed && !button.moving_in {
                button.pressed = true;
                button.moving_in = true;
                button.returning = false;
                button.wait_elapsed = 0.0;
                fires.push(("OnPressed".to_string(), None));
            }
        }
        "pressout" => {
            button.pressed = false;
            button.moving_in = false;
            button.returning = true;
            button.wait_elapsed = 0.0;
        }
        "lock" => button.locked = true,
        "unlock" => button.locked = false,
        "setspeed" => {
            if let Ok(value) = param.trim().parse::<f32>() {
                if value.is_finite() && value > 0.0 {
                    button.speed = value;
                }
            }
        }
        _ => {}
    }
}

fn parse_f32_param(param: &str, default: f32) -> f32 {
    let trimmed = param.trim();
    if trimmed.is_empty() {
        return default;
    }
    trimmed
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn format_counter_value(value: f32) -> String {
    if (value - value.round()).abs() < 1e-4 {
        format!("{}", value.round() as i64)
    } else {
        format!("{value}")
    }
}

fn handle_counter_input(
    counter: &mut CounterState,
    input: &str,
    param: &str,
    fires: &mut Vec<(String, Option<String>)>,
) {
    if !counter.enabled
        && matches!(
            input,
            "add" | "subtract" | "multiply" | "divide" | "setvalue"
        )
    {
        return;
    }
    let value = parse_f32_param(param, 1.0);
    match input {
        "add" => counter.value += value,
        "subtract" => counter.value -= value,
        "multiply" => counter.value *= value,
        "divide" => {
            if value.abs() > 1e-9 {
                counter.value /= value;
            } else {
                return;
            }
        }
        "setvalue" => counter.value = value,
        "sethitmin" => {
            counter.min = value;
            if counter.max > counter.min {
                counter.value = counter.value.clamp(counter.min, counter.max);
            }
            return;
        }
        "sethitmax" => {
            counter.max = value;
            if counter.max > counter.min {
                counter.value = counter.value.clamp(counter.min, counter.max);
            }
            return;
        }
        "enable" => {
            counter.enabled = true;
            return;
        }
        "disable" => {
            counter.enabled = false;
            return;
        }
        "toggle" => {
            counter.enabled = !counter.enabled;
            return;
        }
        _ => return,
    }
    update_counter_outputs(counter, fires);
}

fn update_counter_outputs(counter: &mut CounterState, fires: &mut Vec<(String, Option<String>)>) {
    if counter.max > counter.min {
        counter.value = counter.value.clamp(counter.min, counter.max);
    }
    if counter.max > counter.min {
        if counter.value >= counter.max {
            fires.push(("OnHitMax".to_string(), None));
        }
        if counter.value <= counter.min {
            fires.push(("OnHitMin".to_string(), None));
        }
    }
    let formatted = format_counter_value(counter.value);
    fires.push(("OutValue".to_string(), Some(formatted)));
}

/// Parse an `AddOutput` input parameter in Source's native
/// `"<output> <target>:<input>:<param>:<delay>:<times>"` form (or the
/// comma-separated `target,input,param,delay,times` variant).
fn parse_add_output_param(param: &str) -> Option<OutputDef> {
    let trimmed = param.trim();
    if trimmed.is_empty() {
        return None;
    }
    let split_at = trimmed.find(char::is_whitespace)?;
    let output_name = trimmed[..split_at].trim();
    let rest = trimmed[split_at..].trim();
    if output_name.is_empty() || rest.is_empty() {
        return None;
    }
    let def = if rest.contains(':') {
        let mut fields = rest.splitn(5, ':');
        let target = fields.next().unwrap_or("").trim().to_string();
        let input = fields.next().unwrap_or("").trim().to_string();
        let value = fields.next().unwrap_or("").trim().to_string();
        let delay = fields
            .next()
            .map(str::trim)
            .and_then(|raw| raw.parse::<f32>().ok())
            .filter(|value| value.is_finite() && *value > 0.0)
            .unwrap_or(0.0);
        let times = fields
            .next()
            .map(str::trim)
            .and_then(|raw| raw.parse::<i32>().ok())
            .unwrap_or(-1);
        OutputDef {
            name: output_name.to_string(),
            target,
            input,
            param: value,
            delay,
            times_to_fire: times,
        }
    } else {
        OutputDef::parse(output_name, rest)?
    };
    if def.target.trim().is_empty() || def.input.trim().is_empty() {
        return None;
    }
    Some(def)
}

fn next_random(state: &mut u64) -> u64 {
    // xorshift64*: deterministic, seeded per entity.
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

fn handle_case_input(
    case: &mut CaseState,
    input: &str,
    param: &str,
    fires: &mut Vec<(String, Option<String>)>,
) {
    match input {
        "invalue" => {
            let want = param.trim();
            if let Some((n, _)) = case.cases.iter().find(|(_, v)| v == want) {
                fires.push((format!("OnCase{n:02}"), None));
            } else {
                fires.push(("OnDefault".to_string(), None));
            }
        }
        "pickrandom" | "pickrandomshuffle" if !case.cases.is_empty() => {
            let pick = (next_random(&mut case.rng) % case.cases.len() as u64) as usize;
            let n = case.cases[pick].0;
            fires.push((format!("OnCase{n:02}"), None));
        }
        _ => {}
    }
}
