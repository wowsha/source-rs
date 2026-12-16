//! Entity runtime: map spawn, fixed-step think, I/O routing and state machines.

use std::collections::HashMap;

use asset_bsp::BspFile;
use engine_core::ids::EntityId;
use glam::{Mat4, Vec3};

use crate::EntityError;
use crate::parse;
use crate::types::{
    ButtonStateData, CaseState, CounterState, DoorState, DoorStateData, Entity, EntityEvent,
    EntitySnapshot, MoverSnapshot, PLAYER_ENTITY, PlayerActor, TickContext, TriggerKind, is_player,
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
                .filter(|e| !e.targetname.is_empty())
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
                    ids.extend(list.iter().copied());
                }
            }
            ids.sort_by_key(|id| id.0);
            return ids;
        }
        self.find_by_name(target)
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
                crate::types::EntityState::Inert => {}
            }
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
        self.update_movers(dt);
        self.update_triggers(ctx);
        self.update_parented_entities();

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
            let origin = entity.origin;
            let world_origin = entity.world_origin;
            let base_transform = entity.base_transform;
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
                    entity.transform = door_transform(door, origin, world_origin, base_transform);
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

                    let delta = button.move_dir * button.travel * button.press_amount;
                    entity.transform =
                        Mat4::from_translation(delta + (world_origin - origin)) * base_transform;
                }
                _ => {}
            }
        }
        for (id, output) in fires {
            self.emit_outputs(id, output, None, id);
        }
    }

    fn update_parented_entities(&mut self) {
        // Basic parentname support: children follow the parent's current
        // origin, including linear mover translation (door/button motion
        // shows up as a translation delta between base and current
        // transform). Parent rotation is not propagated (documented limit).
        let parent_origins: Vec<Vec3> = self
            .entities
            .iter()
            .map(|entity| {
                let mover_delta =
                    entity.transform.w_axis.truncate() - entity.base_transform.w_axis.truncate();
                entity.world_origin + mover_delta
            })
            .collect();
        let spawn_origins: Vec<Vec3> = self.entities.iter().map(|e| e.origin).collect();
        for entity in &mut self.entities {
            let Some(parent_id) = entity.parent else {
                continue;
            };
            let Some(parent_origin) = parent_origins.get(parent_id.0 as usize).copied() else {
                continue;
            };
            let new_origin = parent_origin + entity.parent_offset;
            entity.world_origin = new_origin;
            // Door/button transforms are recomputed from their state above;
            // other parented entities just follow the translation delta.
            if !matches!(
                entity.state,
                crate::types::EntityState::Door(_) | crate::types::EntityState::Button(_)
            ) {
                let delta = new_origin - spawn_origins[entity.id.0 as usize];
                entity.transform = Mat4::from_translation(delta) * entity.base_transform;
            }
        }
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

            let mut entered: Vec<EntityId> = Vec::new();
            let mut inside_ids: Vec<EntityId> = Vec::new();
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
            let mut left: Vec<EntityId> = Vec::new();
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
        Some(EntitySnapshot {
            id: entity.id,
            classname: entity.classname.clone(),
            targetname: entity.targetname.clone(),
            origin: entity.world_origin,
            transform: entity.transform,
            mover,
            trigger_volume,
            enabled: entity.state.is_enabled(),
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

fn door_transform(
    door: &DoorStateData,
    origin: Vec3,
    world_origin: Vec3,
    base_transform: Mat4,
) -> Mat4 {
    let parent_delta = world_origin - origin;
    if door.rotating {
        let angle = door.distance_deg.to_radians() * door.open_amount;
        let rotation = if door.axis == Vec3::X {
            Mat4::from_rotation_x(angle)
        } else if door.axis == Vec3::Y {
            Mat4::from_rotation_y(angle)
        } else {
            Mat4::from_rotation_z(angle)
        };
        let base_world = Mat4::from_translation(parent_delta) * base_transform;
        let pivot = world_origin;
        Mat4::from_translation(pivot) * rotation * Mat4::from_translation(-pivot) * base_world
    } else {
        let delta = door.move_dir * door.travel * door.open_amount + parent_delta;
        Mat4::from_translation(delta) * base_transform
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
