#![forbid(unsafe_code)]
//! Entity runtime and entity I/O for Source 1 / HL2 maps.
//!
//! This crate owns the *map logic* layer: parsing the BSP entity lump into
//! runtime entities, matching `targetname`s, firing `On*` outputs with
//! delays / fire counts / target tokens (`!activator`, `!caller`, `!self`,
//! `!player`, `*` wildcards), and fixed-step simulation of the core logic
//! classes:
//!
//! * `logic_relay`, `logic_auto`, `logic_timer`, `math_counter`, `logic_case`
//! * `trigger_multiple`, `trigger_once`, `trigger_changelevel`, `trigger_hurt`
//!   (volume from the entity's `*N` brush model bounds, overlap tested
//!   against the player and live NPC hulls)
//! * `func_door`, `func_door_rotating`, `func_button` state machines with
//!   `OnOpen`/`OnClose`/`OnFullyOpen`/`OnFullyClosed`/`OnPressed`/`OnIn`/
//!   `OnOut` outputs and an exposed current transform for each mover
//!
//! The crate is headless and deterministic: callers drive it with a fixed
//! timestep via [`EntitySystem::tick`] and sample the player/NPC hulls in
//! [`TickContext`]. It does not depend on `engine-world`: brush-model bounds
//! come from `asset-bsp`'s model table and transforms use the same Source
//! `pitch yaw roll` angle convention as the collision/render layers.
//!
//! Scope notes (documented limitations of this slice):
//! * `parentname` supports translation-following of parents; parent rotation
//!   is not propagated and children of rotating doors do not inherit the
//!   swing (basic support per roadmap P0).
//! * Moving brush geometry is not re-tessellated by the renderer yet; the
//!   entity system exposes each mover's live `transform` (and snapshots), so
//!   a dynamic brush model path can consume it later.
//! * Unknown classes are spawned as inert entities (their keyvalues and
//!   outputs are still available for logs/tools); only the classes above
//!   accept inputs.

pub mod math;
mod parse;
mod system;
pub mod types;

use thiserror::Error;

pub use parse::template_entity_names;
pub use system::{EntitySystem, MAX_ACTIONS_PER_TICK, TRIGGER_HURT_INTERVAL};
pub use types::{
    ButtonStateData, CaseState, CounterState, DoorState, DoorStateData, Entity, EntityEvent,
    EntityOutput, EntitySnapshot, EntityState, MoverSnapshot, NpcActor, Obb, OutputDef,
    PLAYER_ENTITY, PlayerActor, RelayState, TickContext, TimerState, TriggerKind, TriggerState,
    is_player,
};

/// Entity classes with runtime behavior in this slice (class registry).
pub const REGISTERED_CLASSES: &[&str] = &[
    "logic_relay",
    "logic_auto",
    "logic_timer",
    "math_counter",
    "logic_case",
    "trigger_multiple",
    "trigger_once",
    "trigger_changelevel",
    "trigger_hurt",
    "func_door",
    "func_door_rotating",
    "func_button",
];

/// Whether `classname` has a runtime implementation (inert entities still
/// parse and keep keyvalues/outputs, but do not accept inputs).
pub fn is_registered_class(classname: &str) -> bool {
    let lower = classname.trim().to_ascii_lowercase();
    REGISTERED_CLASSES.contains(&lower.as_str())
}

#[derive(Debug, Error)]
pub enum EntityError {
    #[error("bsp error: {0}")]
    Bsp(#[from] asset_bsp::BspError),
    #[error("keyvalues error: {0}")]
    Kv(String),
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::Hull;
    use engine_core::ids::EntityId;
    use glam::Vec3;

    const FEET_HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    fn player_at(pos: Vec3) -> PlayerActor {
        PlayerActor {
            position: pos,
            hull: FEET_HULL,
        }
    }

    fn ctx_with_player(pos: Vec3) -> TickContext<'static> {
        // SAFETY-free: an empty NPC slice is 'static.
        const NO_NPCS: &[NpcActor] = &[];
        TickContext {
            player: Some(player_at(pos)),
            npcs: NO_NPCS,
        }
    }

    fn id_by_name(system: &EntitySystem, name: &str) -> EntityId {
        *system
            .find_by_name(name)
            .first()
            .unwrap_or_else(|| panic!("missing entity {name}"))
    }

    fn outputs_fired(system: &EntitySystem, caller: EntityId, output: &str) -> usize {
        system
            .events()
            .iter()
            .filter(|e| match e {
                EntityEvent::OutputFired {
                    caller: c,
                    output: o,
                    ..
                } => *c == caller && o.eq_ignore_ascii_case(output),
                _ => false,
            })
            .count()
    }

    /// Number of queued input deliveries to a targetname (OutputFired events
    /// whose resolved target string matches and whose input matches).
    fn deliveries(system: &EntitySystem, target: &str, input: &str) -> usize {
        system
            .events()
            .iter()
            .filter(|e| match e {
                EntityEvent::OutputFired {
                    target: t,
                    input: i,
                    ..
                } => t.eq_ignore_ascii_case(target) && i.eq_ignore_ascii_case(input),
                _ => false,
            })
            .count()
    }

    fn counter_value(system: &EntitySystem, id: EntityId) -> f32 {
        match &system.entity(id).expect("entity").state {
            EntityState::Counter(c) => c.value,
            other => panic!("not a counter: {other:?}"),
        }
    }

    #[test]
    fn synthetic_delayed_enable_and_once_output() {
        let text = r#"
        { "classname" "worldspawn" }
        { "classname" "logic_auto"
          "OnMapSpawn" "relay_gate,Enable,,0.25,-1" }
        { "classname" "logic_relay" "targetname" "relay_gate" "StartDisabled" "1"
          "OnTrigger" "counter_a,Add,1,0,1" }
        { "classname" "math_counter" "targetname" "counter_a" "min" "0" "max" "10" "startvalue" "0"
          "OutValue" "relay_out,Trigger,,0.1,-1" }
        { "classname" "logic_relay" "targetname" "relay_out"
          "OnTrigger" "counter_b,Add,5,0,-1" }
        { "classname" "math_counter" "targetname" "counter_b" "min" "0" "max" "100" "startvalue" "0" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let relay = id_by_name(&system, "relay_gate");
        let counter_a = id_by_name(&system, "counter_a");
        let counter_b = id_by_name(&system, "counter_b");

        // StartDisabled relay ignores Trigger before the delayed Enable fires.
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(counter_value(&system, counter_a), 0.0);

        let ctx = TickContext::default();
        system.tick(0.0, &ctx); // map spawn outputs queued; Enable delayed 0.25s
        assert!(!system.entity(relay).is_some_and(|e| e.state.is_enabled()));
        system.tick(0.1, &ctx);
        assert!(!system.entity(relay).expect("relay").state.is_enabled());
        system.tick(0.2, &ctx);
        assert!(system.entity(relay).expect("relay").state.is_enabled());

        // Trigger relay: times_to_fire=1 on the output decrements once.
        system.drain_events();
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(counter_value(&system, counter_a), 1.0);
        // OutValue is still delayed 0.1s, so counter_b has not changed yet.
        assert_eq!(counter_value(&system, counter_b), 0.0);
        system.tick(0.05, &ctx);
        assert_eq!(counter_value(&system, counter_b), 0.0);
        system.tick(0.06, &ctx);
        assert_eq!(counter_value(&system, counter_b), 5.0);
        // OutValue fired with the counter's value as its param.
        assert!(system.events().iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { caller, output, param, .. }
                if *caller == counter_a && output == "OutValue" && param == "1"
        )));

        // Relay re-enabled itself after max delay + 0.001; the exhausted
        // output does not fire again.
        system.tick(0.01, &ctx);
        assert!(system.entity(relay).expect("relay").state.is_enabled());
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(counter_value(&system, counter_a), 1.0);
    }

    #[test]
    fn wildcard_targets_and_activator_tokens() {
        let text = r#"
        { "classname" "logic_auto"
          "OnMapSpawn" "relay_w*,Trigger,,0,-1"
          "OnMapSpawn" "relay_w1,Trigger,,0,-1" }
        { "classname" "logic_relay" "targetname" "relay_w1" "spawnflags" "2"
          "OnTrigger" "counter,Add,1,0,-1" }
        { "classname" "logic_relay" "targetname" "relay_w2" "spawnflags" "2"
          "OnTrigger" "counter,Add,1,0,-1" }
        { "classname" "logic_relay" "targetname" "relay_w3" "spawnflags" "2"
          "OnTrigger" "counter,Add,1,0,-1" }
        { "classname" "math_counter" "targetname" "counter" "max" "100" }
        { "classname" "logic_relay" "targetname" "caller_token"
          "OnTrigger" "counter,Add,1,0,-1" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let counter = id_by_name(&system, "counter");
        system.tick(0.0, &TickContext::default());
        // relay_w* matched three relays, then relay_w1 explicit fired again: 4.
        assert_eq!(counter_value(&system, counter), 4.0);

        // `!activator` on the player pseudo-entity records a PlayerInput.
        let text = r#"
        { "classname" "logic_relay" "targetname" "r"
          "OnTrigger" "!activator,SetHealth,42,0,-1" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let relay = id_by_name(&system, "r");
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, relay);
        assert!(system.events().iter().any(|e| matches!(
            e,
            EntityEvent::PlayerInput { input, param } if input == "SetHealth" && param == "42"
        )));

        // Resolve helper handles caller/self tokens.
        let resolved = system.resolve_target("!caller", PLAYER_ENTITY, relay);
        assert_eq!(resolved, vec![relay]);
        assert_eq!(
            system.resolve_target("!player", relay, relay),
            vec![PLAYER_ENTITY]
        );
    }

    #[test]
    fn relay_cancel_pending_and_disable() {
        let text = r#"
        { "classname" "logic_relay" "targetname" "r"
          "OnTrigger" "counter,Add,1,1.0,-1" }
        { "classname" "math_counter" "targetname" "counter" "max" "100" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let relay = id_by_name(&system, "r");
        let counter = id_by_name(&system, "counter");
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        // Relay auto-disabled until its delayed output completes.
        assert!(!system.entity(relay).expect("r").state.is_enabled());
        system.accept_input(relay, "CancelPending", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.tick(1.5, &TickContext::default());
        assert_eq!(counter_value(&system, counter), 0.0);
        system.tick(0.002, &TickContext::default());
        assert!(system.entity(relay).expect("r").state.is_enabled());
        // Disable stops Trigger; Enable resumes.
        system.accept_input(relay, "Disable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.tick(1.5, &TickContext::default());
        assert_eq!(counter_value(&system, counter), 0.0);
        system.accept_input(relay, "Enable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.tick(1.5, &TickContext::default());
        assert_eq!(counter_value(&system, counter), 1.0);
    }

    #[test]
    fn timer_counter_and_case_classes() {
        let text = r#"
        { "classname" "logic_timer" "targetname" "timer" "StartDisabled" "1" "RefireTime" "0.5"
          "OnTimer" "counter,Add,2,0,-1" }
        { "classname" "math_counter" "targetname" "counter" "min" "0" "max" "4" "startvalue" "0"
          "OnHitMax" "case,InValue,2,0,-1" }
        { "classname" "logic_case" "targetname" "case"
          "Case01" "1" "Case02" "2" "Case03" "3"
          "OnCase02" "winner,Trigger,,0,-1" }
        { "classname" "logic_relay" "targetname" "winner" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let timer = id_by_name(&system, "timer");
        let counter = id_by_name(&system, "counter");
        let _winner = id_by_name(&system, "winner");
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        assert_eq!(counter_value(&system, counter), 0.0);
        system.accept_input(timer, "Enable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.tick(0.5, &ctx);
        assert_eq!(counter_value(&system, counter), 2.0);
        system.tick(0.5, &ctx);
        // clamped to max 4, OnHitMax fired case InValue "2" -> OnCase02 -> winner.Trigger
        assert_eq!(counter_value(&system, counter), 4.0);
        let case_id = id_by_name(&system, "case");
        assert_eq!(outputs_fired(&system, case_id, "OnCase02"), 1);
        assert!(system.events().iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { caller, output, input, .. }
                if *caller == case_id && output == "OnCase02" && input == "Trigger"
        )));

        // Case InValue miss -> OnDefault absent; PickRandom picks one of the cases.
        let mut rel = EntitySystem::from_entity_lump_text(
            r#"
            { "classname" "logic_case" "targetname" "c"
              "Case01" "a" "Case02" "b"
              "OnCase01" "win,Trigger,,0,-1" "OnCase02" "win,Trigger,,0,-1" }
            { "classname" "logic_relay" "targetname" "win" }
            "#,
        )
        .expect("parse");
        let c = id_by_name(&rel, "c");
        let win = id_by_name(&rel, "win");
        rel.accept_input(c, "InValue", "a", PLAYER_ENTITY, PLAYER_ENTITY);
        rel.accept_input(c, "InValue", "b", PLAYER_ENTITY, PLAYER_ENTITY);
        rel.accept_input(c, "InValue", "zzz", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(deliveries(&rel, "win", "Trigger"), 2);
        rel.drain_events();
        rel.accept_input(c, "PickRandom", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(deliveries(&rel, "win", "Trigger"), 1);
        assert!(rel.events().iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { caller, output, .. }
                if *caller == c && (output == "OnCase01" || output == "OnCase02")
        )));
        let _ = win;
        let _ = id_by_name(&rel, "win");
    }

    #[test]
    fn synthetic_door_and_button_state_machines() {
        let text = r#"
        { "classname" "logic_relay" "targetname" "open_relay"
          "OnTrigger" "door,Open,,0,-1" }
        { "classname" "func_door" "targetname" "door" "speed" "100" "wait" "1" "lip" "0"
          "OnOpen" "opened,Trigger,,0,-1"
          "OnFullyOpen" "fully_opened,Trigger,,0,-1"
          "OnClose" "closed,Trigger,,0,-1"
          "OnFullyClosed" "fully_closed,Trigger,,0,-1" }
        { "classname" "logic_relay" "targetname" "opened" }
        { "classname" "logic_relay" "targetname" "fully_opened" }
        { "classname" "logic_relay" "targetname" "closed" }
        { "classname" "logic_relay" "targetname" "fully_closed" }
        { "classname" "func_door_rotating" "targetname" "rdoor" "origin" "10 0 0"
          "angles" "0 0 0" "speed" "90" "distance" "90" "wait" "-1" "spawnflags" "0" }
        { "classname" "func_button" "targetname" "button" "speed" "40" "wait" "1"
          "OnPressed" "pressed,Trigger,,0,-1" "OnIn" "pressed_in,Trigger,,0,-1"
          "OnOut" "pressed_out,Trigger,,0,-1" }
        { "classname" "logic_relay" "targetname" "pressed" }
        { "classname" "logic_relay" "targetname" "pressed_in" }
        { "classname" "logic_relay" "targetname" "pressed_out" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let relay = id_by_name(&system, "open_relay");
        let door = id_by_name(&system, "door");
        let opened = id_by_name(&system, "opened");
        let fully_opened = id_by_name(&system, "fully_opened");
        let closed = id_by_name(&system, "closed");
        let fully_closed = id_by_name(&system, "fully_closed");
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        let base_x = system.entity(door).expect("door").transform.w_axis.x;

        // Drive the door via an entity output (relay OnTrigger -> door Open).
        system.accept_input(relay, "Trigger", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(outputs_fired(&system, door, "OnOpen"), 1);
        assert_eq!(deliveries(&system, "opened", "Trigger"), 1);
        assert!(matches!(
            system.entity(door).expect("door").state,
            EntityState::Door(DoorStateData {
                state: DoorState::Opening,
                ..
            })
        ));
        system.tick(0.5, &ctx);
        let mid_x = system.entity(door).expect("door").transform.w_axis.x;
        assert!(
            (mid_x - base_x - 50.0).abs() < 1.0,
            "mid_x={mid_x} base={base_x}"
        );
        system.tick(0.6, &ctx);
        assert_eq!(outputs_fired(&system, door, "OnFullyOpen"), 1);
        assert!(matches!(
            system.entity(door).expect("door").state,
            EntityState::Door(DoorStateData {
                state: DoorState::Open,
                open_amount,
                ..
            }) if (open_amount - 1.0).abs() < 1e-4
        ));
        // Wait 1s then auto-close 1s.
        system.tick(1.05, &ctx);
        assert_eq!(outputs_fired(&system, door, "OnClose"), 1);
        system.tick(1.1, &ctx);
        assert_eq!(outputs_fired(&system, door, "OnFullyClosed"), 1);
        assert_eq!(deliveries(&system, "fully_closed", "Trigger"), 1);
        let _ = (opened, fully_opened, closed, fully_closed);
        let end_x = system.entity(door).expect("door").transform.w_axis.x;
        assert!((end_x - base_x).abs() < 1e-3);

        // Locked door: Open emits OnLockedUse (not wired) and stays closed.
        system.accept_input(door, "Lock", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.accept_input(door, "Open", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert!(matches!(
            system.entity(door).expect("door").state,
            EntityState::Door(DoorStateData {
                state: DoorState::Closed,
                ..
            })
        ));
        system.accept_input(door, "Unlock", "", PLAYER_ENTITY, PLAYER_ENTITY);

        // Rotating door: 90 deg over 1s around origin (10,0,0).
        let rdoor = id_by_name(&system, "rdoor");
        let local = system
            .entity(rdoor)
            .expect("rdoor")
            .transform
            .transform_point3(Vec3::new(1.0, 0.0, 0.0));
        assert!((local - Vec3::new(11.0, 0.0, 0.0)).length() < 1e-4);
        system.accept_input(rdoor, "Open", "", PLAYER_ENTITY, PLAYER_ENTITY);
        system.tick(0.5, &ctx);
        let local = system
            .entity(rdoor)
            .expect("rdoor")
            .transform
            .transform_point3(Vec3::new(1.0, 0.0, 0.0));
        // 45 deg yaw around (10,0,0): (1,0,0) -> (10+0.7071, 0.7071, 0)
        assert!((local - Vec3::new(10.0 + 0.5f32.sqrt(), 0.5f32.sqrt(), 0.0)).length() < 1e-2);

        // Button press -> OnPressed, fully in -> OnIn, wait 1s -> return -> OnOut.
        let button = id_by_name(&system, "button");
        let pressed = id_by_name(&system, "pressed");
        let pressed_in = id_by_name(&system, "pressed_in");
        let pressed_out = id_by_name(&system, "pressed_out");
        system.drain_events();
        system.accept_input(button, "Press", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert_eq!(outputs_fired(&system, button, "OnPressed"), 1);
        assert_eq!(deliveries(&system, "pressed", "Trigger"), 1);
        let _ = (pressed, pressed_in, pressed_out);
        system.tick(0.3, &ctx); // travel fallback 100 @ 40u/s -> 2.5s total
        assert_eq!(outputs_fired(&system, button, "OnIn"), 0);
        for _ in 0..5 {
            system.tick(0.5, &ctx);
        }
        assert_eq!(outputs_fired(&system, button, "OnIn"), 1);
        system.tick(1.1, &ctx); // wait elapses -> begins returning
        assert_eq!(outputs_fired(&system, button, "OnOut"), 0);
        for _ in 0..6 {
            system.tick(0.5, &ctx); // travel back to 0 (2.5s)
        }
        assert_eq!(outputs_fired(&system, button, "OnOut"), 1);
        assert_eq!(deliveries(&system, "pressed_out", "Trigger"), 1);
    }

    #[test]
    fn parentname_child_follows_linear_door_translation() {
        let text = r#"
        { "classname" "func_door" "targetname" "door" "speed" "100" "wait" "-1" "lip" "0" }
        { "classname" "info_target" "targetname" "child" "parentname" "door" "origin" "10 0 0" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let door = id_by_name(&system, "door");
        let child = id_by_name(&system, "child");
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        let start = system.entity(child).expect("child").world_origin;
        system.accept_input(door, "Open", "", PLAYER_ENTITY, door);
        system.tick(0.5, &ctx);
        let mid = system.entity(child).expect("child").world_origin;
        assert!(
            (mid.x - start.x - 50.0).abs() < 1.0,
            "child should follow door travel: start={start:?} mid={mid:?}"
        );
        system.tick(0.6, &ctx);
        let end = system.entity(child).expect("child").world_origin;
        assert!((end.x - start.x - 100.0).abs() < 1.0, "end={end:?}");
        assert!(
            (system
                .entity(child)
                .expect("child")
                .transform
                .transform_point3(Vec3::ZERO)
                .x
                - 110.0)
                .abs()
                < 1.0
        );
    }

    #[test]
    fn output_parse_and_times_to_fire_rules() {
        let def = OutputDef::parse("OnTrigger", "door,Open,1,0.5,2").expect("parse");
        assert_eq!(def.target, "door");
        assert_eq!(def.input, "Open");
        assert_eq!(def.param, "1");
        assert_eq!(def.delay, 0.5);
        assert_eq!(def.times_to_fire, 2);
        let def = OutputDef::parse("OnTrigger", "door,Open").expect("parse");
        assert_eq!(def.param, "");
        assert_eq!(def.delay, 0.0);
        assert_eq!(def.times_to_fire, -1);
        assert!(OutputDef::parse("OnTrigger", "garbage").is_none());
        // Param may contain spaces but not commas in shipped maps; commas in
        // the middle are preserved when there are extra fields.
        let def = OutputDef::parse("OnTrigger", "t,I,a b,0,-1").expect("parse");
        assert_eq!(def.param, "a b");
    }

    // ---------- HL2_DIR-gated real map tests ----------

    fn load_map_system(map: &str) -> Option<EntitySystem> {
        let root = std::env::var_os("HL2_DIR")?;
        let path = std::path::PathBuf::from(root)
            .join("hl2")
            .join("maps")
            .join(format!("{map}.bsp"));
        if !path.is_file() {
            return None;
        }
        let bytes = std::fs::read(&path).expect("read bsp");
        Some(EntitySystem::from_map_bytes(&bytes).expect("parse map entities"))
    }

    fn count_class(system: &EntitySystem, classname: &str) -> usize {
        system
            .entities()
            .iter()
            .filter(|e| e.classname == classname)
            .count()
    }

    #[test]
    fn real_map_trainstation_01_parses_and_fires_map_spawn() {
        let Some(mut system) = load_map_system("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping real-map entity test");
            return;
        };
        assert!(
            system.entities().len() > 1000,
            "{} entities",
            system.entities().len()
        );
        assert!(count_class(&system, "logic_relay") > 20);
        assert!(count_class(&system, "logic_auto") >= 5);
        assert!(count_class(&system, "trigger_once") > 10);
        assert!(count_class(&system, "func_door") >= 1);
        assert!(count_class(&system, "func_door_rotating") >= 1);
        assert!(count_class(&system, "math_counter") >= 1);
        assert!(count_class(&system, "logic_case") >= 1);

        system.tick(0.0, &TickContext::default());
        let events = system.drain_events();
        let map_spawn = events
            .iter()
            .filter(
                |e| matches!(e, EntityEvent::OutputFired { output, .. } if output == "OnMapSpawn"),
            )
            .count();
        let new_game = events
            .iter()
            .filter(
                |e| matches!(e, EntityEvent::OutputFired { output, .. } if output == "OnNewGame"),
            )
            .count();
        assert!(
            map_spawn >= 5,
            "expected OnMapSpawn outputs, got {map_spawn}"
        );
        assert!(new_game >= 1, "expected OnNewGame outputs, got {new_game}");
        // `relay_setup_customs_queue` starts enabled (StartDisabled 0) and
        // has not fired; the actbusy target is not a relay we implement.
        let setup_relay = id_by_name(&system, "relay_setup_customs_queue");
        assert!(
            system
                .entity(setup_relay)
                .expect("relay")
                .state
                .is_enabled()
        );
        // Simulate a few seconds to exercise delayed outputs / timers.
        for _ in 0..60 {
            system.tick(0.05, &TickContext::default());
        }
        assert!(system.outputs_fired() > 0);
    }

    #[test]
    fn real_map_trigger_once_changlevel_and_hurt() {
        let Some(mut system) = load_map_system("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping real-map trigger test");
            return;
        };
        let far_away = Vec3::new(100000.0, 100000.0, 100000.0);
        system.tick(0.0, &ctx_with_player(far_away));
        system.drain_events();

        // ---- trigger_once fires once ----
        let trigger_once = system
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_once"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some())
                    && e.outputs.iter().any(|o| o.def.name == "OnTrigger")
            })
            .map(|e| e.id)
            .expect("a trigger_once with volume and OnTrigger output");
        let snap = system.snapshot(trigger_once).expect("snapshot");
        let (mins, maxs) = snap.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let feet = Vec3::new(center.x, center.y, center.z - 36.0);

        system.tick(0.05, &ctx_with_player(feet));
        let fired = outputs_fired(&system, trigger_once, "OnTrigger");
        assert_eq!(fired, 1, "trigger_once OnTrigger should fire on entry");
        assert!(matches!(
            system.entity(trigger_once).expect("trigger").state,
            EntityState::Trigger(ref t) if t.fired_once && !t.enabled
        ));
        system.tick(0.05, &ctx_with_player(feet));
        assert_eq!(outputs_fired(&system, trigger_once, "OnTrigger"), 1);
        system.tick(0.05, &ctx_with_player(far_away));
        system.tick(0.05, &ctx_with_player(feet));
        assert_eq!(
            outputs_fired(&system, trigger_once, "OnTrigger"),
            1,
            "trigger_once must never refire"
        );

        // ---- trigger_multiple respects wait and refires while occupied ----
        // Some map triggers disable themselves from their own OnTrigger
        // outputs (e.g. train_door_2_trig1); try candidates until one stays
        // enabled so the refire path can be exercised.
        let candidates: Vec<EntityId> = system
            .entities()
            .iter()
            .filter(|e| {
                e.classname == "trigger_multiple"
                    && (e.spawn_flags == 0 || e.spawn_flags & (0x01 | 0x40) != 0)
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some() && t.wait > 0.0 && t.enabled)
                    && e.outputs.iter().any(|o| o.def.name == "OnTrigger")
            })
            .map(|e| e.id)
            .collect();
        assert!(!candidates.is_empty());
        let mut tested_refire = false;
        for trigger_multiple in candidates {
            let wait = match &system.entity(trigger_multiple).expect("t").state {
                EntityState::Trigger(t) => t.wait,
                _ => unreachable!(),
            };
            let snap = system.snapshot(trigger_multiple).expect("snapshot");
            let (mins, maxs) = snap.trigger_volume.expect("volume");
            let center = (mins + maxs) * 0.5;
            let feet = Vec3::new(center.x, center.y, center.z - 36.0);
            system.tick(0.05, &ctx_with_player(far_away));
            system.drain_events();
            system.tick(0.05, &ctx_with_player(feet));
            let fires_on_enter = outputs_fired(&system, trigger_multiple, "OnTrigger");
            if fires_on_enter == 0 {
                continue;
            }
            let still_enabled = matches!(
                &system.entity(trigger_multiple).expect("t").state,
                EntityState::Trigger(t) if t.enabled
            );
            if !still_enabled {
                // Self-disabling trigger: leaving/re-entering must not refire.
                system.tick(0.05, &ctx_with_player(far_away));
                system.tick(0.05, &ctx_with_player(feet));
                assert_eq!(
                    outputs_fired(&system, trigger_multiple, "OnTrigger"),
                    fires_on_enter
                );
                continue;
            }
            system.tick(0.05, &ctx_with_player(feet));
            assert_eq!(
                outputs_fired(&system, trigger_multiple, "OnTrigger"),
                fires_on_enter,
                "must not refire within wait"
            );
            let steps = (((wait + 0.1) / 0.5).ceil() as usize).max(1);
            for _ in 0..steps {
                system.tick(0.5, &ctx_with_player(feet));
            }
            assert!(
                outputs_fired(&system, trigger_multiple, "OnTrigger") > fires_on_enter,
                "trigger_multiple should refire while actor stays inside (wait={wait})"
            );
            system.tick(0.05, &ctx_with_player(far_away));
            tested_refire = true;
            break;
        }
        assert!(
            tested_refire,
            "expected at least one refiring trigger_multiple"
        );

        // Start/EndTouch edges on a trigger_multiple that wires those outputs.
        let touch_trigger = system
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_multiple"
                    && (e.spawn_flags == 0 || e.spawn_flags & (0x01 | 0x40) != 0)
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some() && t.enabled)
                    && e.outputs.iter().any(|o| o.def.name == "OnStartTouch")
                    && e.outputs.iter().any(|o| o.def.name == "OnEndTouch")
            })
            .map(|e| e.id)
            .expect("a trigger_multiple with volume + OnStartTouch/OnEndTouch outputs");
        let snap = system.snapshot(touch_trigger).expect("snapshot");
        let (mins, maxs) = snap.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let feet = Vec3::new(center.x, center.y, center.z - 36.0);
        system.drain_events();
        system.tick(0.05, &ctx_with_player(feet));
        assert_eq!(outputs_fired(&system, touch_trigger, "OnStartTouch"), 1);
        system.tick(0.05, &ctx_with_player(far_away));
        assert_eq!(outputs_fired(&system, touch_trigger, "OnEndTouch"), 1);

        // ---- trigger_changelevel ----
        let changelevel = system
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_changelevel"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some())
            })
            .map(|e| e.id)
            .expect("trigger_changelevel with volume");
        let expected_map = match &system.entity(changelevel).expect("cl").state {
            EntityState::Trigger(t) => t.changelevel_map.clone(),
            _ => unreachable!(),
        };
        let snap = system.snapshot(changelevel).expect("snapshot");
        let (mins, maxs) = snap.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let feet = Vec3::new(center.x, center.y, center.z - 36.0);
        system.drain_events();
        system.tick(0.05, &ctx_with_player(feet));
        let changes: Vec<&EntityEvent> = system
            .events()
            .iter()
            .filter(|e| matches!(e, EntityEvent::ChangeLevel { .. }))
            .collect();
        assert_eq!(changes.len(), 1, "one ChangeLevel event expected");
        match changes[0] {
            EntityEvent::ChangeLevel { map, .. } => {
                assert_eq!(*map, expected_map);
                assert!(!map.is_empty());
            }
            _ => unreachable!(),
        }
        system.drain_events();
        system.tick(0.05, &ctx_with_player(feet));
        assert!(
            !system
                .events()
                .iter()
                .any(|e| matches!(e, EntityEvent::ChangeLevel { .. }))
        );

        // ---- trigger_hurt ----
        let hurt = system
            .entities()
            .iter()
            .find(|e| {
                e.classname == "trigger_hurt"
                    && matches!(&e.state, EntityState::Trigger(t) if t.volume.is_some())
            })
            .map(|e| e.id)
            .expect("trigger_hurt with volume");
        // d1_trainstation_01's turret_hurt_1 starts disabled; enable it.
        if !system.entity(hurt).expect("hurt").state.is_enabled() {
            system.accept_input(hurt, "Enable", "", PLAYER_ENTITY, hurt);
        }
        let damage = match &system.entity(hurt).expect("hurt").state {
            EntityState::Trigger(t) => t.damage,
            _ => unreachable!(),
        };
        let snap = system.snapshot(hurt).expect("snapshot");
        let (mins, maxs) = snap.trigger_volume.expect("volume");
        let center = (mins + maxs) * 0.5;
        let feet = Vec3::new(center.x, center.y, center.z - 36.0);
        system.drain_events();
        system.tick(0.05, &ctx_with_player(feet));
        let hurt_events: Vec<f32> = system
            .events()
            .iter()
            .filter_map(|e| match e {
                EntityEvent::PlayerHurt { amount, .. } => Some(*amount),
                _ => None,
            })
            .collect();
        assert_eq!(hurt_events, vec![damage]);
        // Still inside within the pulse interval: no second pulse yet.
        system.tick(0.1, &ctx_with_player(feat_noop(feet)));
        assert!(
            !system
                .events()
                .iter()
                .skip(1)
                .any(|e| matches!(e, EntityEvent::PlayerHurt { .. }))
        );
        system.tick(TRIGGER_HURT_INTERVAL + 0.05, &ctx_with_player(feet));
        assert!(
            system
                .events()
                .iter()
                .filter(|e| matches!(e, EntityEvent::PlayerHurt { .. }))
                .count()
                >= 2
        );
    }

    fn feat_noop(v: Vec3) -> Vec3 {
        v
    }

    #[test]
    fn real_map_door_opens_via_map_output_wiring() {
        let Some(mut system) = load_map_system("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping real-map door test");
            return;
        };
        // Find a real map output connection whose target is a func_door and
        // whose input is Open, and drive the caller entity.
        let mut wiring: Option<(EntityId, EntityId)> = None;
        'outer: for caller in system.entities() {
            let caller_enabled = match &caller.state {
                EntityState::Relay(r) => r.enabled && !r.removed,
                _ => false,
            };
            if caller.classname != "logic_relay" || !caller_enabled {
                continue;
            }
            for output in &caller.outputs {
                if !output.def.input.eq_ignore_ascii_case("open") || output.def.delay > 0.0 {
                    continue;
                }
                let targets = system.resolve_target(&output.def.target, PLAYER_ENTITY, caller.id);
                for target in targets {
                    if let Some(ent) = system.entity(target) {
                        if let EntityState::Door(d) = &ent.state {
                            if !d.locked
                                && matches!(
                                    ent.classname.as_str(),
                                    "func_door" | "func_door_rotating"
                                )
                            {
                                wiring = Some((caller.id, target));
                                break 'outer;
                            }
                        }
                    }
                }
            }
        }
        let Some((caller, door)) = wiring else {
            eprintln!(
                "no enabled relay -> unlocked door Open wiring in d1_trainstation_01; using direct door input"
            );
            // Still exercise an unlocked door directly so the test always checks movement.
            let door = system
                .entities()
                .iter()
                .find(|e| {
                    e.classname == "func_door"
                        && matches!(&e.state, EntityState::Door(d) if !d.locked)
                })
                .map(|e| e.id)
                .expect("unlocked func_door in map");
            assert!(drive_and_check_door(&mut system, None, door));
            return;
        };
        assert!(drive_and_check_door(&mut system, Some(caller), door));
    }

    fn drive_and_check_door(
        system: &mut EntitySystem,
        caller: Option<EntityId>,
        door: EntityId,
    ) -> bool {
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        let before = system.entity(door).expect("door").transform;
        match caller {
            Some(caller_id) => {
                system.accept_input(caller_id, "Trigger", "", PLAYER_ENTITY, caller_id);
            }
            None => system.accept_input(door, "Open", "", PLAYER_ENTITY, door),
        }
        let state = match &system.entity(door).expect("door").state {
            EntityState::Door(d) => d.state,
            _ => return false,
        };
        if state == DoorState::Open {
            // Door was already open (Starts Open spawnflag) or instantly moved.
            return true;
        }
        assert!(
            matches!(state, DoorState::Opening),
            "door should be Opening after Open input, got {state:?}"
        );
        for _ in 0..240 {
            system.tick(0.05, &ctx);
            if let EntityState::Door(d) = &system.entity(door).expect("door").state {
                if d.state == DoorState::Open {
                    break;
                }
            }
        }
        let after = system.entity(door).expect("door").transform;
        let moved = (after.w_axis.truncate() - before.w_axis.truncate()).length() > 1e-3
            || (after.x_axis - before.x_axis).length() > 1e-3;
        let open = matches!(
            &system.entity(door).expect("door").state,
            EntityState::Door(d) if d.open_amount > 0.99
        );
        assert!(moved, "door transform should move when opened");
        assert!(open, "door should reach open_amount 1");
        moved && open
    }

    #[test]
    fn synthetic_tracktrain_follows_path_and_fires_onpass() {
        let text = r#"
        { "classname" "path_track" "targetname" "p0" "origin" "0 0 0" "target" "p1" }
        { "classname" "path_track" "targetname" "p1" "origin" "100 0 0" "target" "p2"
          "OnPass" "train,SetSpeed,0.5,0,1" }
        { "classname" "path_track" "targetname" "p2" "origin" "200 0 0" }
        { "classname" "func_tracktrain" "targetname" "train" "target" "p0"
          "startspeed" "100" "wheels" "50" "height" "0" "origin" "0 0 0" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let train = id_by_name(&system, "train");
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        let snap = system.track_train_snapshot(train).expect("train snapshot");
        assert!(snap.initialized);
        assert_eq!(snap.current_origin, Vec3::ZERO);
        assert_eq!(snap.next_node, Some(id_by_name(&system, "p1")));
        // SetSpeed 1 -> 100 u/s; after 1.5 s it reaches p1 (fires OnPass
        // which sets speed 50 u/s) and continues to x=125.
        system.accept_input(train, "SetSpeed", "1.0", PLAYER_ENTITY, PLAYER_ENTITY);
        system.drain_events();
        for _ in 0..30 {
            system.tick(0.05, &ctx);
        }
        let snap = system.track_train_snapshot(train).expect("train snapshot");
        assert!(
            (snap.current_origin.x - 125.0).abs() < 2.0,
            "x={}",
            snap.current_origin.x
        );
        assert!(
            (snap.speed - 50.0).abs() < 1e-3,
            "OnPass SetSpeed should reduce speed to 50, got {}",
            snap.speed
        );
        assert_eq!(snap.current_node, Some(id_by_name(&system, "p1")));
        assert!(system.events().iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { output, input, .. }
                if output == "OnPass" && input == "SetSpeed"
        )));
        // Dead end at p2 stops the train.
        for _ in 0..80 {
            system.tick(0.05, &ctx);
        }
        let snap = system.track_train_snapshot(train).expect("train snapshot");
        assert!(snap.speed.abs() < 1e-6);
        assert!((snap.current_origin.x - 200.0).abs() < 1e-3);
    }

    #[test]
    fn synthetic_point_teleport_emits_event() {
        let text = r#"
        { "classname" "point_teleport" "targetname" "dest" "target" "!player"
          "origin" "-9419 -2483 22" "angles" "0 15 0" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let dest = id_by_name(&system, "dest");
        system.accept_input(dest, "Teleport", "", PLAYER_ENTITY, PLAYER_ENTITY);
        assert!(system.events().iter().any(|e| matches!(
            e,
            EntityEvent::TeleportPlayer { position, yaw_deg, pitch_deg, .. }
                if (*position - Vec3::new(-9419.0, -2483.0, 22.0)).length() < 1e-4
                    && (*yaw_deg - 15.0).abs() < 1e-4
                    && pitch_deg.abs() < 1e-4
        )));
    }

    #[test]
    fn synthetic_template_clone_remaps_ids_outputs_parents_and_relocates() {
        let text = r#"
        { "classname" "point_template" "targetname" "tmpl" "origin" "100 200 300" "angles" "0 90 0"
          "template01" "prop_a" "template02" "npc_b" "template03" "relay_c" }
        { "classname" "prop_physics" "targetname" "prop_a" "origin" "110 200 300" "angles" "0 90 0"
          "model" "models/test.mdl" "health" "43" "OnBroken" "relay_c,Trigger,,0,-1" }
        { "classname" "npc_zombie" "targetname" "npc_b" "origin" "100 250 300" "angles" "0 180 0"
          "parentname" "prop_a" }
        { "classname" "logic_relay" "targetname" "relay_c" "origin" "120 210 305" "StartDisabled" "1"
          "OnTrigger" "prop_a,Disable,,0,-1" }
        { "classname" "point_template" "targetname" "wild_tmpl" "origin" "0 0 0"
          "Template1" "wild_*" "template02" "prop_a" }
        { "classname" "info_target" "targetname" "wild_one" "origin" "10 0 0" }
        { "classname" "info_target" "targetname" "wild_two" "origin" "20 0 0" }
        { "classname" "info_target" "targetname" "unrelated" "origin" "30 0 0" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let tmpl = id_by_name(&system, "tmpl");
        let prop_source = id_by_name(&system, "prop_a");
        let npc_source = id_by_name(&system, "npc_b");
        let relay_source = id_by_name(&system, "relay_c");
        assert!(system.is_template_source(prop_source));
        assert!(system.is_template_source(npc_source));
        assert!(system.is_template_source(relay_source));
        assert!(!system.is_template_source(tmpl));
        // Template sources are latent until spawned: direct output targeting
        // their names resolves to nothing yet.
        assert!(
            system
                .resolve_target("prop_a", PLAYER_ENTITY, tmpl)
                .is_empty()
        );

        // Source-native AddOutput syntax (colon-separated) on the template
        // source must survive into later clones.
        system.accept_input(
            prop_source,
            "AddOutput",
            "OnSpawned relay_c:Trigger::0:1",
            PLAYER_ENTITY,
            tmpl,
        );

        let origin = Vec3::new(200.0, 300.0, 400.0);
        let angles = [0.0, 180.0, 0.0];
        let first = system.spawn_template_from(tmpl, origin, angles);
        assert_eq!(first.len(), 3, "prop_a, npc_b and relay_c cloned");
        let prop_clone = first[0];
        let npc_clone = first[1];
        let relay_clone = first[2];
        for id in &first {
            assert_ne!(*id, prop_source);
            assert!(!system.is_template_source(*id));
            assert!(system.entity(*id).is_some());
        }
        assert_eq!(system.template_source_of(prop_clone), Some(prop_source));
        assert!(system.template_source_has_spawned(prop_source));
        assert!(!system.template_source_has_spawned(id_by_name(&system, "wild_one")));

        let prop = system.entity(prop_clone).expect("prop clone");
        assert_eq!(prop.classname, "prop_physics");
        assert_eq!(prop.targetname, "prop_a");
        assert_eq!(prop.model.as_deref(), Some("models/test.mdl"));
        assert_eq!(prop.key_str("health"), Some("43"));
        assert!((prop.world_origin - Vec3::new(210.0, 300.0, 400.0)).length() < 1e-4);
        assert!((prop.angles[1] - 180.0).abs() < 1e-4);
        assert!(
            prop.outputs
                .iter()
                .any(|output| output.def.name == "OnBroken" && output.remaining == -1)
        );
        assert!(
            prop.outputs
                .iter()
                .any(|output| output.def.name == "OnSpawned"
                    && output.def.target == "relay_c"
                    && output.def.times_to_fire == 1),
            "AddOutput survived template clone"
        );

        let npc = system.entity(npc_clone).expect("npc clone");
        assert_eq!(npc.classname, "npc_zombie");
        assert!((npc.world_origin - Vec3::new(200.0, 350.0, 400.0)).length() < 1e-4);
        assert!((npc.angles[1] - 270.0).abs() < 1e-4);
        assert_eq!(npc.parent, Some(prop_clone), "parentname remapped to clone");
        assert!((npc.parent_offset - Vec3::new(-10.0, 50.0, 0.0)).length() < 1e-4);

        let relay = system.entity(relay_clone).expect("relay clone");
        assert_eq!(relay.classname, "logic_relay");
        assert!((relay.world_origin - Vec3::new(220.0, 310.0, 405.0)).length() < 1e-4);
        assert!(
            matches!(relay.state, EntityState::Relay(ref state) if !state.enabled),
            "StartDisabled preserved on cloned relay"
        );

        // Outputs now resolve to the live clone only, not the latent source.
        let targets = system.resolve_target("prop_a", PLAYER_ENTITY, tmpl);
        assert_eq!(targets, vec![prop_clone]);

        // Repeated spawns create distinct entities (no duplicates on ticks).
        let before = system.entities().len();
        let second = system.spawn_template_from(tmpl, origin, angles);
        assert_eq!(second.len(), 3);
        assert_eq!(system.entities().len(), before + 3);
        assert!(second.iter().all(|id| !first.contains(id)));
        let snapshot_count = system.entities().len();
        let ctx = TickContext::default();
        system.tick(0.1, &ctx);
        system.tick(0.1, &ctx);
        assert_eq!(system.entities().len(), snapshot_count);

        // Wildcard slot expansion spawns all matching sources in order and
        // does not clone unrelated entities.
        let wild_tmpl = id_by_name(&system, "wild_tmpl");
        let spawned = system.spawn_template_from(wild_tmpl, Vec3::ZERO, [0.0, 0.0, 0.0]);
        assert_eq!(spawned.len(), 3, "wild_one, wild_two + prop_a");
        let names: Vec<String> = spawned
            .iter()
            .map(|id| system.entity(*id).expect("spawned").targetname.clone())
            .collect();
        assert_eq!(names, vec!["wild_one", "wild_two", "prop_a"]);
        assert!(!spawned.iter().any(|id| {
            system
                .entity(*id)
                .is_some_and(|e| e.targetname == "unrelated")
        }));
        // Non-template caller ids are rejected safely.
        assert!(
            system
                .spawn_template_from(prop_source, Vec3::ZERO, [0.0; 3])
                .is_empty()
        );
    }

    #[test]
    fn synthetic_template_addoutput_npc_and_chain_output_fires() {
        let text = r#"
        { "classname" "point_template" "targetname" "tmpl" "origin" "0 0 0"
          "template01" "relay_a" }
        { "classname" "logic_relay" "targetname" "relay_a" "OnTrigger" "relay_b,Trigger,,0,-1" }
        { "classname" "logic_relay" "targetname" "relay_b" }
        { "classname" "env_entity_maker" "targetname" "maker" "origin" "50 60 70"
          "EntityTemplate" "tmpl" }
        "#;
        let mut system = EntitySystem::from_entity_lump_text(text).expect("parse");
        let tmpl = id_by_name(&system, "tmpl");
        let spawned = system.spawn_template_from(tmpl, Vec3::new(50.0, 60.0, 70.0), [0.0; 3]);
        assert_eq!(spawned.len(), 1);
        let relay = spawned[0];
        assert!(
            (system.entity(relay).unwrap().world_origin - Vec3::new(50.0, 60.0, 70.0)).length()
                < 1e-4
        );
        // Dynamic AddOutput on the spawned relay adds a second connection.
        system.accept_input(
            relay,
            "AddOutput",
            "OnTrigger relay_b:Enable::0:2",
            PLAYER_ENTITY,
            relay,
        );
        system.fire_output(relay, "OnTrigger", PLAYER_ENTITY);
        let events = system.drain_events();
        let to_b = events
            .iter()
            .filter(|event| matches!(event, EntityEvent::OutputFired { target, input, .. } if target == "relay_b" && input == "Trigger"))
            .count();
        assert_eq!(to_b, 1, "original OnTrigger fires once: {events:?}");
        let relay_b = id_by_name(&system, "relay_b");
        assert!(
            matches!(system.entity(relay_b).unwrap().state, EntityState::Relay(ref r) if r.enabled)
        );
    }

    #[test]
    fn real_map_trainstation_01_turnstile_and_trains_parse() {
        let Some(mut system) = load_map_system("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping real-map turnstile/train state test");
            return;
        };
        let turnstile = id_by_name(&system, "turnstyle_1");
        let state = system
            .hinged_box_state(turnstile)
            .expect("turnstyle_1 should be a hinged func_physbox");
        assert_eq!(
            state.pivot.truncate(),
            Vec3::new(-4086.0, -1452.0, 0.0).truncate()
        );
        let before = system.snapshot(turnstile).expect("snap").transform;
        system.apply_hinge_angular_impulse(turnstile, 3.0);
        let ctx = TickContext::default();
        system.tick(0.0, &ctx);
        system.tick(0.1, &ctx);
        let snap = system.snapshot(turnstile).expect("snap");
        let hinged = snap.hinged_box.expect("hinged snapshot");
        assert!(hinged.angle > 0.2, "angle={}", hinged.angle);
        let after = snap.transform;
        assert!(
            (after.x_axis - before.x_axis).length() > 1e-3,
            "turnstile transform should rotate around Z"
        );
        assert!(
            (after.w_axis.z - before.w_axis.z).abs() < 1e-3,
            "rotation axis should be vertical"
        );
        let trains = system.entities_of_class("func_tracktrain");
        assert!(trains.len() >= 3);
        let t2 = id_by_name(&system, "intro_train_2");
        let train_snap = system.track_train_snapshot(t2).expect("train snapshot");
        assert!(train_snap.initialized);
        assert!(
            (train_snap.current_origin - Vec3::new(-9261.0, -2432.0, -31.0)).length() < 1.0,
            "intro_train_2 should initialize at path_0: {:?}",
            train_snap.current_origin
        );
    }

    #[test]
    fn real_map_coast_01_spawns_without_panic() {
        let Some(mut system) = load_map_system("d2_coast_01") else {
            eprintln!("HL2_DIR unset: skipping d2_coast_01 entity test");
            return;
        };
        assert!(system.entities().len() > 500);
        assert!(count_class(&system, "npc_antlion") >= 1);
        assert!(count_class(&system, "logic_auto") >= 1);
        system.tick(0.0, &TickContext::default());
        let ev = system.drain_events();
        assert!(ev.iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { output, .. } if output == "OnMapSpawn"
        )));
        // Sanity: NPC entities are visible to the entity system by targetname
        // and accept NPC inputs through the event queue.
        if let Some(npc) = system
            .entities()
            .iter()
            .find(|e| e.classname == "npc_antlion")
            .map(|e| e.id)
        {
            system.accept_input(npc, "Kill", "", PLAYER_ENTITY, npc);
            assert!(system
                .events()
                .iter()
                .any(|e| matches!(e, EntityEvent::NpcInput { entity, input, .. } if *entity == npc && input == "Kill")));
        }
    }
}
