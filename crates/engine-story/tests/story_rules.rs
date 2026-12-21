use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_entities::{
    EntityEvent, EntitySystem, NpcActor, PLAYER_ENTITY, PlayerActor, TickContext,
};
use engine_story::{
    ScenePhase, SequencePhase, StoryEvent, StoryNpc, StoryPlayer, StoryRuntime, StoryTickContext,
};
use glam::{Mat4, Vec3};

const FEET_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 72.0),
};

struct Harness {
    entities: EntitySystem,
    story: StoryRuntime,
    player: Option<StoryPlayer>,
}

impl Harness {
    fn new(text: &str, map: &str) -> Self {
        let entities = EntitySystem::from_entity_lump_text(text).expect("entity lump parses");
        let story = StoryRuntime::with_map(&entities, map);
        Self {
            entities,
            story,
            player: None,
        }
    }

    fn id(&self, name: &str) -> EntityId {
        *self
            .entities
            .find_by_name(name)
            .first()
            .unwrap_or_else(|| panic!("missing entity {name}"))
    }

    fn pump(&mut self) -> Vec<EntityEvent> {
        let mut out = Vec::new();
        let Self {
            entities, story, ..
        } = self;
        for _ in 0..16 {
            let events = entities.drain_events();
            let mut progressed = false;
            for event in events {
                match event {
                    EntityEvent::EntityInput {
                        entity,
                        input,
                        param,
                        activator,
                    } => {
                        progressed = true;
                        story.handle_input(entity, &input, &param, activator, entities);
                    }
                    other => out.push(other),
                }
            }
            let outputs = story.take_outputs();
            if !outputs.is_empty() {
                progressed = true;
                for output in outputs {
                    if let Some(param) = output.param {
                        entities.fire_output_with_param(
                            output.caller,
                            &output.output,
                            &param,
                            output.activator,
                        );
                    } else {
                        entities.fire_output(output.caller, &output.output, output.activator);
                    }
                }
            }
            if !progressed {
                break;
            }
        }
        out
    }

    fn step(&mut self, dt: f32) -> Vec<EntityEvent> {
        self.step_with_npcs(dt, &[])
    }

    fn step_with_npcs(&mut self, dt: f32, npcs: &[StoryNpc]) -> Vec<EntityEvent> {
        let tick_ctx = match self.player {
            Some(p) => TickContext {
                player: Some(PlayerActor {
                    position: p.position,
                    hull: p.hull,
                }),
                npcs: &[],
            },
            None => TickContext::default(),
        };
        let npc_actors: Vec<NpcActor> = npcs
            .iter()
            .map(|n| NpcActor {
                id: n.id,
                position: n.position,
                hull: n.hull,
                alive: n.alive,
            })
            .collect();
        let tick_ctx = TickContext {
            player: tick_ctx.player,
            npcs: &npc_actors,
        };
        self.entities.tick(dt, &tick_ctx);
        let mut events = self.pump();
        let story_ctx = StoryTickContext {
            player: self.player,
            npcs,
        };
        self.story.tick(dt, &self.entities, &story_ctx);
        events.extend(self.pump());
        events
    }

    fn input(&mut self, name: &str, input: &str, param: &str) -> Vec<EntityEvent> {
        let id = self.id(name);
        self.entities
            .accept_input(id, input, param, PLAYER_ENTITY, PLAYER_ENTITY);
        self.pump()
    }

    fn story_events(&mut self) -> Vec<StoryEvent> {
        self.pump();
        self.story.drain_events()
    }
}

fn player_at(pos: Vec3) -> StoryPlayer {
    StoryPlayer {
        position: pos,
        eye: pos + Vec3::Z * 64.0,
        forward: Vec3::X,
        hull: FEET_HULL,
    }
}

fn output_fired(events: &[EntityEvent], target: &str, input: &str) -> bool {
    events.iter().any(|e| {
        matches!(
            e,
            EntityEvent::OutputFired { target: t, input: i, .. }
                if t.eq_ignore_ascii_case(target) && i.eq_ignore_ascii_case(input)
        )
    })
}

fn output_param(events: &[EntityEvent], target: &str, input: &str) -> Option<String> {
    events.iter().find_map(|e| match e {
        EntityEvent::OutputFired {
            target: t,
            input: i,
            param,
            ..
        } if t.eq_ignore_ascii_case(target) && i.eq_ignore_ascii_case(input) => Some(param.clone()),
        _ => None,
    })
}

#[test]
fn scripted_sequence_timing_outputs_lock_and_cancel() {
    let text = r#"
    { "classname" "info_target" "targetname" "actor1" "origin" "100 0 0" }
    { "classname" "scripted_sequence" "targetname" "seq1"
      "m_iszEntity" "actor1" "m_iszPlay" "idle_test" "spawnflags" "1"
      "duration" "1.0" "m_fMoveTo" "3" "origin" "50 0 0" "angles" "0 90 0"
      "OnBeginSequence" "relay_begin,Trigger,,0,-1"
      "OnEndSequence" "counter,Add,1,0,-1"
      "OnScriptEvent01" "counter,Add,10,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_begin" }
    { "classname" "math_counter" "targetname" "counter" "max" "100" }
    "#;
    let mut h = Harness::new(text, "d1_trainstation_01");
    let _ = h.story_events();
    let events = h.input("seq1", "BeginSequence", "");
    assert!(
        output_fired(&events, "relay_begin", "Trigger"),
        "{events:?}"
    );
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            action,
            phase: SequencePhase::Start,
            origin: Some(_),
            ..
        } if action == "idle_test"
    )));
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: true })),
        "{story_events:?}"
    );
    assert!(h.story.player_locked());
    // Starting again while playing is ignored.
    let _ = h.input("seq1", "BeginSequence", "");
    // Not finished before duration.
    h.step(0.5);
    assert!(h.story.player_locked());
    let counter = h.id("counter");
    assert!(matches!(
        &h.entities.entity(counter).unwrap().state,
        engine_entities::EntityState::Counter(c) if c.value == 0.0
    ));
    // Finish after the remaining duration.
    let events = h.step(0.6);
    assert!(
        output_fired(&events, "counter", "Add"),
        "OnEndSequence should drive counter Add: {events:?}"
    );
    let story_events = h.story.drain_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::End,
            ..
        }
    )));
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: false }))
    );
    assert!(!h.story.player_locked());
    assert!(matches!(
        &h.entities.entity(counter).unwrap().state,
        engine_entities::EntityState::Counter(c) if c.value == 1.0
    ));

    // Cancel mid-sequence releases the lock and fires OnEndSequence.
    let _ = h.input("seq1", "BeginSequence", "");
    assert!(h.story.player_locked());
    h.step(0.2);
    let events = h.input("seq1", "CancelSequence", "");
    assert!(output_fired(&events, "counter", "Add"));
    assert!(!h.story.player_locked());
    assert!(h.story.drain_events().iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::Cancelled,
            ..
        }
    )));
    assert!(matches!(
        &h.entities.entity(counter).unwrap().state,
        engine_entities::EntityState::Counter(c) if c.value == 2.0
    ));

    // ScriptEvent input fires OnScriptEvent01 -> counter +10.
    let events = h.input("seq1", "ScriptEvent", "1");
    assert!(output_fired(&events, "counter", "Add"));
    assert!(matches!(
        &h.entities.entity(counter).unwrap().state,
        engine_entities::EntityState::Counter(c) if (c.value - 12.0).abs() < 1e-3
    ));
}

#[test]
fn scripted_sequence_start_on_spawn_class_actor_and_loop_post_idle() {
    let text = r#"
    { "classname" "npc_citizen" "targetname" "citizen_a" "origin" "100 0 0" }
    { "classname" "npc_metropolice" "targetname" "cop_a" "origin" "50 0 0" }
    { "classname" "scripted_sequence" "targetname" "sitseq"
      "m_iszEntity" "citizen_a" "m_iszIdle" "d1_t01_TrainRide_Sit_Idle"
      "m_iszPlay" "sit_action" "m_iszPostIdle" "sit_idle"
      "spawnflags" "272" "duration" "1.0" "m_fMoveTo" "4"
      "origin" "120 10 0" "angles" "0 90 0"
      "OnBeginSequence" "counter,Add,1,0,-1"
      "OnEndSequence" "counter,Add,10,0,-1"
      "OnScriptEvent01" "counter,Add,100,0,-1" }
    { "classname" "scripted_sequence" "targetname" "classseq"
      "m_iszEntity" "npc_metropolice" "m_iszIdle" "guard_idle"
      "spawnflags" "16" "m_fMoveTo" "0" "origin" "50 0 0" "angles" "0 180 0" }
    { "classname" "scripted_sequence" "targetname" "wildseq"
      "m_iszEntity" "citizen_*" "m_iszIdle" "wild_idle"
      "spawnflags" "16" "m_fMoveTo" "0" "origin" "100 0 0" "angles" "0 0 0" }
    { "classname" "math_counter" "targetname" "counter" "max" "1000" }
    "#;
    let mut h = Harness::new(text, "background01");
    let events = h.story_events();
    let actor = h.id("citizen_a");
    let cop = h.id("cop_a");
    // Start-on-spawn claims its actor, emits pre-idle pose/origin/yaw and
    // does not fire OnBeginSequence before BeginSequence is sent.
    assert!(
        events.iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence {
                entity,
                action,
                idle,
                waiting: true,
                post_idle,
                loop_post_idle: true,
                origin: Some(_),
                angles: Some(_),
                phase: SequencePhase::Start,
                ..
            } if *entity == actor && action == "sit_action"
                && idle.as_deref() == Some("d1_t01_TrainRide_Sit_Idle")
                && post_idle.as_deref() == Some("sit_idle")
        )),
        "{events:?}"
    );
    // Classname and wildcard actor matching resolve to nearest matching NPCs.
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence { entity, idle, waiting: true, .. }
            if *entity == cop && idle.as_deref() == Some("guard_idle")
    )));
    assert!(
        events
            .iter()
            .filter(|e| matches!(
                e,
                StoryEvent::NpcSequence { entity, idle, waiting: true, .. }
                    if *entity == actor && idle.as_deref() == Some("wild_idle")
            ))
            .count()
            == 1
    );
    let counter = h.id("counter");
    assert!(matches!(
        &h.entities.entity(counter).unwrap().state,
        engine_entities::EntityState::Counter(c) if c.value == 0.0
    ));
    // BeginSequence starts the action, fires OnBeginSequence once.
    let _ = h.input("sitseq", "BeginSequence", "");
    let counter_value = |h: &Harness| match &h.entities.entity(h.id("counter")).unwrap().state {
        engine_entities::EntityState::Counter(c) => c.value,
        _ => panic!("counter"),
    };
    assert_eq!(counter_value(&h), 1.0);
    let _ = h.story_events();
    h.step(1.1);
    // End event carries the loop-in-post-idle metadata; OnEndSequence fires.
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::End,
            post_idle: Some(post),
            loop_post_idle: true,
            ..
        } if post == "sit_idle"
    )));
    assert_eq!(counter_value(&h), 11.0);
    // Cancelling the looped post-idle releases it with a Cancelled event.
    let _ = h.input("sitseq", "CancelSequence", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::Cancelled,
            ..
        }
    )));
    // MoveToPosition emits Move with origin/angles and waiting pre-idle pose.
    let events = h.input("sitseq", "MoveToPosition", "");
    assert!(events.is_empty());
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::Move,
            waiting: true,
            origin: Some(_),
            angles: Some(_),
            ..
        }
    )));
    // Loop input updates loop metadata and ScriptEvent fires OnScriptEvent01.
    let _ = h.input("sitseq", "Loop", "");
    let _ = h.input("sitseq", "ScriptEvent", "1");
    assert_eq!(counter_value(&h), 111.0);
}

#[test]
fn point_viewcontrol_camera_override_lock_and_wait_timeout() {
    let text = r#"
    { "classname" "info_target" "targetname" "gman" "origin" "100 0 64" }
    { "classname" "point_viewcontrol" "targetname" "vc1" "target" "gman"
      "origin" "0 0 64" "wait" "2" "speed" "5000" "fov" "75"
      "OnEndFollow" "relay_follow,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_follow" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();
    let events = h.input("vc1", "Enable", "");
    assert!(events.is_empty());
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::CameraOverride {
            active: true,
            fov_deg,
            ..
        } if (*fov_deg - 75.0).abs() < 1e-3
    )));
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: true }))
    );
    assert!(h.story.player_locked());
    let cam = h.story.camera_override().expect("camera override");
    assert!((cam.eye - Vec3::new(0.0, 0.0, 64.0)).length() < 1e-4);
    assert!(
        (cam.forward - Vec3::X).length() < 1e-4,
        "forward {:?}",
        cam.forward
    );

    // Disable releases the camera and fires OnEndFollow.
    h.step(0.5);
    assert!(h.story.player_locked());
    let events = h.input("vc1", "Disable", "");
    assert!(
        output_fired(&events, "relay_follow", "Trigger"),
        "{events:?}"
    );
    let story_events = h.story_events();
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::CameraOverride { active: false, .. }))
    );
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: false }))
    );
    assert!(h.story.camera_override().is_none());
    assert!(!h.story.player_locked());

    // Enable again: wait timeout of 2s auto-disables and unlocks.
    let _ = h.input("vc1", "Enable", "");
    assert!(h.story.player_locked());
    h.step(1.0);
    assert!(h.story.player_locked());
    let events = h.step(1.1);
    assert!(
        output_fired(&events, "relay_follow", "Trigger"),
        "{events:?}"
    );
    assert!(!h.story.player_locked());
    assert!(h.story.camera_override().is_none());
}

#[test]
fn env_fade_flash_shake_tonemap_and_color_correction_hooks() {
    let text = r#"
    { "classname" "env_fade" "targetname" "fade_from" "spawnflags" "1"
      "duration" "1" "holdtime" "0" "renderamt" "255" "rendercolor" "255 0 0" }
    { "classname" "env_fade" "targetname" "fade_to" "spawnflags" "0"
      "duration" "1" "holdtime" "0.5" "renderamt" "200" "rendercolor" "0 0 0" }
    { "classname" "env_flash" "targetname" "flash1" "duration" "0.5"
      "renderamt" "255" "rendercolor" "255 255 255" }
    { "classname" "env_shake" "targetname" "shake1" "amplitude" "8" "duration" "1"
      "frequency" "100" "radius" "500"
      "OnBeginShake" "relay_shake,Trigger,,0,-1"
      "OnEndShake" "relay_shake_end,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_shake" }
    { "classname" "logic_relay" "targetname" "relay_shake_end" }
    { "classname" "env_tonemap_controller" "targetname" "tm" }
    { "classname" "color_correction" "targetname" "cc" "filename" "materials/correction/test.raw"
      "fadeInDuration" "1" "fadeOutDuration" "0.5" "minweight" "0" "maxweight" "0.8" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();

    // Fade From: starts at target alpha and fades to transparent.
    let events = h.input("fade_from", "Fade", "");
    assert!(events.is_empty());
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::Fade {
            fade_from: true,
            to_alpha,
            color,
            ..
        } if to_alpha.abs() < 1e-6 && color[0] > 0.9 && color[1] < 0.1
    )));
    assert!((h.story.fade_overlay().unwrap().1 - 1.0).abs() < 1e-3);
    h.step(0.5);
    assert!((h.story.fade_overlay().unwrap().1 - 0.5).abs() < 0.05);
    h.step(0.6);
    assert!(h.story.fade_overlay().is_none());

    // Fade To with hold: 0 -> 200/255, hold 0.5, fade back to 0 over 1s.
    let _ = h.input("fade_to", "Fade", "");
    h.step(1.0);
    assert!((h.story.fade_overlay().unwrap().1 - 200.0 / 255.0).abs() < 0.02);
    h.step(0.4);
    assert!((h.story.fade_overlay().unwrap().1 - 200.0 / 255.0).abs() < 0.02);
    h.step(0.6);
    assert!(h.story.fade_overlay().unwrap().1 < 0.8);
    h.step(1.0);
    assert!(h.story.fade_overlay().is_none());

    // Alpha input sets directly.
    let _ = h.input("fade_to", "Alpha", "51");
    assert!((h.story.fade_alpha() - 0.2).abs() < 1e-3);
    let _ = h.input("fade_to", "StopFade", "");
    assert!(h.story.fade_overlay().is_none());

    // Flash overlay decays to invisible.
    let _ = h.input("flash1", "Flash", "");
    let story_events = h.story_events();
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::Flash { .. }))
    );
    assert!(h.story.flash_overlay().is_some());
    h.step(0.3);
    let a = h.story.flash_overlay().unwrap().1;
    assert!(a > 0.0 && a < 1.0);
    h.step(0.3);
    assert!(h.story.flash_overlay().is_none());

    // Shake starts, contributes amplitude/offset, decays and fires outputs.
    let events = h.input("shake1", "StartShake", "");
    assert!(
        output_fired(&events, "relay_shake", "Trigger"),
        "{events:?}"
    );
    assert!(h.story.shake_amplitude() > 7.0);
    assert!(h.story.shake_offset().length() > 0.0);
    h.step(0.5);
    let events = h.step(0.6);
    assert!(
        output_fired(&events, "relay_shake_end", "Trigger"),
        "{events:?}"
    );
    assert_eq!(h.story.shake_amplitude(), 0.0);
    let _ = h.input("shake1", "StartShake", "");
    assert!(h.story.shake_amplitude() > 0.0);
    let _ = h.input("shake1", "StopShake", "");
    assert_eq!(h.story.shake_amplitude(), 0.0);

    // Tonemap controller stores values and emits Tonemap events.
    let _ = h.input("tm", "SetBloomScale", "2.5");
    let _ = h.input("tm", "SetAutoExposureMin", "0.25");
    let _ = h.input("tm", "SetAutoExposureMax", "1.5");
    let _ = h.input("tm", "SetTonemapRate", "0.5");
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::Tonemap { state }
            if state.bloom_scale == Some(2.5)
                && state.auto_exposure_min == Some(0.25)
                && state.auto_exposure_max == Some(1.5)
                && state.tonemap_rate == Some(0.5)
    )));
    assert_eq!(h.story.tonemap().bloom_scale, Some(2.5));

    // Color correction enable/disable weights blend with fade durations.
    let _ = h.input("cc", "Enable", "");
    let weights = h.story.color_correction_weights();
    assert_eq!(weights.len(), 1);
    assert!(weights[0].2);
    h.step(0.5);
    let mid = h.story.color_correction_weights()[0].1;
    assert!(mid > 0.2 && mid < 0.8, "mid weight {mid}");
    h.step(0.6);
    assert!((h.story.color_correction_weights()[0].1 - 0.8).abs() < 1e-3);
    let _ = h.input("cc", "Disable", "");
    h.step(1.0);
    assert!(h.story.color_correction_weights()[0].1 < 1e-3);
}

#[test]
fn dialogue_subtitles_voice_events_env_speaker_and_messages() {
    let text = r#"
    { "classname" "env_speaker" "targetname" "speaker_gman_1" "concept" "GManGreeting"
      "delaymin" "0" "delaymax" "0" "spawnflags" "1" }
    { "classname" "scripted_sentence" "targetname" "sentence_breen" "target" "breen"
      "sound" "Breen.Broadcast" "caption" "Welcome to City 17" "duration" "1"
      "OnBeginSentence" "relay_speak,Trigger,,0,-1"
      "OnEndSentence" "relay_spoken,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_speak" }
    { "classname" "logic_relay" "targetname" "relay_spoken" }
    { "classname" "env_message" "targetname" "text_chapter" "message" "CHAPTER1_TITLE"
      "spawnflags" "1" }
    { "classname" "env_message" "targetname" "msg_over" "message" "GAMEOVER_OBJECT"
      "messagevolume" "10" }
    { "classname" "game_text" "targetname" "hint" "message" "Press E to use"
      "holdtime" "2.5" "channel" "1" }
    { "classname" "ambient_generic" "targetname" "amb1" "message" "Ambient.Hum"
      "radius" "500" "spawnflags" "1" }
    "#;
    let mut h = Harness::new(text, "d1_trainstation_01");
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::ChapterTitle { index: 1, title, .. } if title == "Point Insertion"
    )));
    assert!(h.story.objective().unwrap().contains("City 17"));

    // env_speaker TurnOn -> dialogue + subtitle + voice/sound hook.
    let _ = h.input("speaker_gman_1", "TurnOn", "");
    let events = h.story_events();
    let dialogue = events
        .iter()
        .find_map(|e| match e {
            StoryEvent::Dialogue {
                speaker,
                subtitle,
                sound,
                ..
            } => Some((speaker.clone(), subtitle.clone(), sound.clone())),
            _ => None,
        })
        .expect("dialogue event");
    assert_eq!(dialogue.0, "G-Man");
    assert!(dialogue.1.contains("G-Man:"));
    assert_eq!(dialogue.2.as_deref(), Some("GManGreeting"));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::Subtitle { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, .. } if name == "GManGreeting"
    )));
    assert!(h.story.current_subtitle().unwrap().contains("Greeting"));

    // Second line queues behind the first.
    let events = h.input("sentence_breen", "BeginSequence", "");
    assert!(
        output_fired(&events, "relay_speak", "Trigger"),
        "{events:?}"
    );
    assert!(h.story.dialogue().queued_len() == 1);
    let events = h.story_events();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StoryEvent::Dialogue { .. }))
    );
    // Advance past first line (1.5s estimate) -> second starts as Breen.
    h.step(0.8);
    h.step(0.8);
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Dialogue { speaker, text, .. }
            if speaker == "Dr. Breen" && text == "Welcome to City 17"
    )));
    // Finish the second line (1s) -> subtitle cleared + scheduled OnEndSentence.
    let events = h.step(1.2);
    assert!(
        output_fired(&events, "relay_spoken", "Trigger"),
        "{events:?}"
    );
    assert!(
        h.story_events()
            .iter()
            .any(|e| matches!(e, StoryEvent::SubtitleCleared))
    );
    assert!(h.story.current_subtitle().is_none());

    // env_message chapter title token updates chapter card.
    let events = h.input("text_chapter", "ShowMessage", "");
    assert!(events.is_empty());
    assert!(
        h.story_events()
            .iter()
            .any(|e| matches!(e, StoryEvent::ChapterTitle { index: 1, .. }))
    );

    // env_message GAMEOVER token -> EnvMessage + Sound + dialogue caption.
    let _ = h.input("msg_over", "ShowMessage", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::EnvMessage { message, caption, .. }
            if message == "GAMEOVER_OBJECT" && caption == "GAMEOVER OBJECT"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, .. } if name == "GAMEOVER_OBJECT"
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::Dialogue { .. }))
    );

    // game_text Display -> GameText event.
    let _ = h.input("hint", "Display", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::GameText { text, channel, duration, .. }
            if text == "Press E to use" && *channel == 1 && (*duration - 2.5).abs() < 1e-3
    )));

    // ambient_generic PlaySound / StopSound hooks.
    let _ = h.input("amb1", "PlaySound", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, looping: true, .. } if name == "Ambient.Hum"
    )));
    let _ = h.input("amb1", "StopSound", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::SoundStop { name, .. } if name == "Ambient.Hum"
    )));
}

#[test]
fn logic_classes_branch_compare_remap_measure_proximity_scene_template_commands() {
    let text = r#"
    { "classname" "logic_branch" "targetname" "branch" "InitialValue" "0"
      "OnTrue" "relay_true,Trigger,,0,-1"
      "OnFalse" "relay_false,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_true" }
    { "classname" "logic_relay" "targetname" "relay_false" }
    { "classname" "logic_compare" "targetname" "cmp" "InitialValue" "0" "CompareValue" "5"
      "OnEqualTo" "relay_eq,Trigger,,0,-1"
      "OnNotEqualTo" "relay_neq,Trigger,,0,-1"
      "OnGreaterThan" "relay_gt,Trigger,,0,-1"
      "OnLessThan" "relay_lt,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_eq" }
    { "classname" "logic_relay" "targetname" "relay_neq" }
    { "classname" "logic_relay" "targetname" "relay_gt" }
    { "classname" "logic_relay" "targetname" "relay_lt" }
    { "classname" "math_remap" "targetname" "remap" "in1" "0" "in2" "10" "out1" "0" "out2" "100"
      "OutValue" "counter_set,SetValue,,0,-1" }
    { "classname" "math_counter" "targetname" "counter_set" "max" "1000" }
    { "classname" "info_target" "targetname" "mt" "origin" "10 0 0" }
    { "classname" "info_target" "targetname" "mr" "origin" "0 0 0" }
    { "classname" "info_target" "targetname" "tr" "origin" "100 0 0" }
    { "classname" "info_target" "targetname" "moved" "origin" "100 0 0" }
    { "classname" "logic_measure_movement" "targetname" "measure"
      "MeasureTarget" "mt" "MeasureReference" "mr" "TargetReference" "tr"
      "Target" "moved" "TargetScale" "2" }
    { "classname" "logic_proximity" "targetname" "prox" "radius" "100" "origin" "0 0 0"
      "OnFoundTarget" "relay_found,Trigger,,0,-1"
      "OnLostTarget" "relay_lost,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_found" }
    { "classname" "logic_relay" "targetname" "relay_lost" }
    { "classname" "logic_choreographed_scene" "targetname" "scene1"
      "SceneFile" "scenes/test/scene.vcd" "target1" "alyx" "duration" "1"
      "OnStart" "relay_scene_start,Trigger,,0,-1"
      "OnCompletion" "relay_scene_done,Trigger,,0,-1"
      "OnCanceled" "relay_scene_cancel,Trigger,,0,-1"
      "OnTrigger2" "relay_scene_trig,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_scene_start" }
    { "classname" "logic_relay" "targetname" "relay_scene_done" }
    { "classname" "logic_relay" "targetname" "relay_scene_cancel" }
    { "classname" "logic_relay" "targetname" "relay_scene_trig" }
    { "classname" "point_template" "targetname" "tmpl" "template01" "prop_a" "template02" "prop_b"
      "OnEntitySpawned" "relay_spawn,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_spawn" }
    { "classname" "env_entity_maker" "targetname" "maker" "EntityTemplate" "tmpl" }
    { "classname" "point_clientcommand" "targetname" "client_cmd" }
    { "classname" "point_servercommand" "targetname" "server_cmd" }
    { "classname" "logic_playmovie" "targetname" "movie" "movie" "media/intro" }
    { "classname" "game_end" "targetname" "ender" "OnEndGame" "relay_end,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_end" }
    { "classname" "scripted_target" "targetname" "starget" "target" "moved"
      "OnFoundTarget" "relay_target,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_target" }
    { "classname" "ai_script_goal" "targetname" "goal" "goal" "reach_point" "duration" "0.5"
      "OnBeginGoal" "relay_goal_begin,Trigger,,0,-1"
      "OnGoalAchieved" "relay_goal_done,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_goal_begin" }
    { "classname" "logic_relay" "targetname" "relay_goal_done" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();

    // logic_branch.
    let events = h.input("branch", "Test", "");
    assert!(output_fired(&events, "relay_false", "Trigger"));
    let events = h.input("branch", "SetValueTest", "1");
    assert!(output_fired(&events, "relay_true", "Trigger"));
    let events = h.input("branch", "ToggleTest", "");
    assert!(output_fired(&events, "relay_false", "Trigger"));
    let events = h.input("branch", "SetValue", "0");
    assert!(!output_fired(&events, "relay_false", "Trigger"));

    // logic_compare.
    let events = h.input("cmp", "Compare", "");
    assert!(output_fired(&events, "relay_neq", "Trigger"));
    assert!(output_fired(&events, "relay_lt", "Trigger"));
    let events = h.input("cmp", "SetValueCompare", "5");
    assert!(output_fired(&events, "relay_eq", "Trigger"));
    assert!(!output_fired(&events, "relay_neq", "Trigger"));
    let events = h.input("cmp", "SetValue", "9");
    let events2 = h.input("cmp", "Compare", "");
    assert!(output_fired(&events2, "relay_gt", "Trigger"));
    let _ = events;

    // math_remap: 5 -> 50, out-of-range clamps to 100.
    let events = h.input("remap", "InValue", "5");
    assert_eq!(
        output_param(&events, "counter_set", "SetValue").as_deref(),
        Some("50")
    );
    assert!(matches!(
        &h.entities.entity(h.id("counter_set")).unwrap().state,
        engine_entities::EntityState::Counter(c) if (c.value - 50.0).abs() < 1e-3
    ));
    let events = h.input("remap", "InValue", "20");
    assert_eq!(
        output_param(&events, "counter_set", "SetValue").as_deref(),
        Some("100")
    );

    // logic_measure_movement emits MoveEntity with scaled delta.
    let moved = h.id("moved");
    h.step(0.05);
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::MoveEntity { entity, origin, .. }
            if *entity == moved && (*origin - Vec3::new(120.0, 0.0, 0.0)).length() < 1e-3
    )));
    let mt = h.id("mt");
    h.entities.entity_mut(mt).unwrap().world_origin = Vec3::new(20.0, 0.0, 0.0);
    let _ = h.story_events();
    h.step(0.05);
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::MoveEntity { entity, origin, .. }
            if *entity == moved && (*origin - Vec3::new(140.0, 0.0, 0.0)).length() < 1e-3
    )));

    // logic_proximity: player enters radius -> OnFoundTarget, leaves -> OnLostTarget.
    h.player = Some(player_at(Vec3::new(50.0, 0.0, 0.0)));
    let events = h.step(0.05);
    assert!(
        output_fired(&events, "relay_found", "Trigger"),
        "{events:?}"
    );
    h.player = Some(player_at(Vec3::new(500.0, 0.0, 0.0)));
    let events = h.step(0.05);
    assert!(output_fired(&events, "relay_lost", "Trigger"), "{events:?}");

    // logic_choreographed_scene start / trigger / completion / cancel.
    let events = h.input("scene1", "Start", "");
    assert!(output_fired(&events, "relay_scene_start", "Trigger"));
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::Scene { phase: ScenePhase::Start, actors, .. } if actors == &vec!["alyx".to_string()]
    )));
    let events = h.input("scene1", "Trigger", "2");
    assert!(
        output_fired(&events, "relay_scene_trig", "Trigger"),
        "{events:?}"
    );
    let events = h.step(1.1);
    assert!(
        output_fired(&events, "relay_scene_done", "Trigger"),
        "{events:?}"
    );
    let events = h.input("scene1", "Start", "");
    assert!(output_fired(&events, "relay_scene_start", "Trigger"));
    let events = h.input("scene1", "Cancel", "");
    assert!(
        output_fired(&events, "relay_scene_cancel", "Trigger"),
        "{events:?}"
    );

    // point_template / env_entity_maker.
    let events = h.input("tmpl", "ForceSpawn", "");
    assert!(output_fired(&events, "relay_spawn", "Trigger"));
    assert_eq!(
        output_param(&events, "relay_spawn", "Trigger").as_deref(),
        Some("prop_a,prop_b")
    );
    let _ = h.input("maker", "ForceSpawn", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::TemplateSpawn { templates, .. } if templates == &vec!["prop_a".to_string(), "prop_b".to_string()]
    )));

    // scripted_target / ai_script_goal.
    let events = h.input("starget", "Enable", "");
    assert!(output_fired(&events, "relay_target", "Trigger"));
    let events = h.input("goal", "Begin", "");
    assert!(output_fired(&events, "relay_goal_begin", "Trigger"));
    let events = h.step(0.6);
    assert!(
        output_fired(&events, "relay_goal_done", "Trigger"),
        "{events:?}"
    );
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::AiGoal { goal, achieved: true, .. } if goal == "reach_point"
    )));

    // Commands / movie / game_end.
    let _ = h.input("client_cmd", "Command", "echo hello");
    let _ = h.input("server_cmd", "Command", "sv_cheats 0");
    let _ = h.input("movie", "PlayMovie", "");
    let events = h.input("ender", "EndGame", "");
    assert!(output_fired(&events, "relay_end", "Trigger"));
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::ClientCommand { command, .. } if command == "echo hello"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::ServerCommand { command, .. } if command == "sv_cheats 0"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::PlayMovie { movie, .. } if movie == "media/intro"
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::GameEnd { .. }))
    );
    assert!(h.story.game_ended());
}

#[test]
fn triggers_look_teleport_remove_gravity_physics_trap_and_auto() {
    let text = r#"
    { "classname" "info_target" "targetname" "look_target" "origin" "100 0 64" }
    { "classname" "info_target" "targetname" "dest" "origin" "500 20 0" "angles" "0 90 0" }
    { "classname" "trigger_look" "targetname" "look" "target" "look_target"
      "looktime" "0.5" "fieldofview" "90" "spawnflags" "1"
      "OnTrigger" "relay_look,Trigger,,0,-1" }
    { "classname" "trigger_teleport" "targetname" "tp" "target" "dest" "spawnflags" "1"
      "OnStartTouch" "relay_tp,Trigger,,0,-1" }
    { "classname" "trigger_remove" "targetname" "rem" "spawnflags" "1"
      "OnTrigger" "relay_rem,Trigger,,0,-1" }
    { "classname" "trigger_gravity" "targetname" "grav" "gravity" "0.25" "spawnflags" "1" }
    { "classname" "trigger_physics_trap" "targetname" "trap" "dissolvetype" "2"
      "spawnflags" "1" }
    { "classname" "trigger_auto" "targetname" "auto1" "OnTrigger" "relay_auto,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_look" }
    { "classname" "logic_relay" "targetname" "relay_tp" }
    { "classname" "logic_relay" "targetname" "relay_rem" }
    { "classname" "logic_relay" "targetname" "relay_auto" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();
    for name in ["look", "tp", "rem", "grav", "trap"] {
        let id = h.id(name);
        assert!(
            h.story
                .set_trigger_bounds(id, Vec3::splat(-50.0), Vec3::splat(50.0), Mat4::IDENTITY),
            "trigger {name} volume set"
        );
    }
    // trigger_auto fires once on first tick.
    let events = h.step(0.01);
    assert!(output_fired(&events, "relay_auto", "Trigger"), "{events:?}");
    let events = h.step(0.01);
    assert!(!output_fired(&events, "relay_auto", "Trigger"));
    let _ = h.story_events();

    // Enter the shared 100x100x100 trigger volume: trigger_remove,
    // trigger_gravity and trigger_physics_trap fire on entry; trigger_look
    // needs the player to keep looking for looktime.
    h.player = Some(player_at(Vec3::ZERO));
    let events = h.step(0.3);
    assert!(output_fired(&events, "relay_rem", "Trigger"), "{events:?}");
    assert!(!output_fired(&events, "relay_look", "Trigger"));
    let story_events = h.story_events();
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::RemoveEntities { .. }))
    );
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::Gravity { inside: true, .. } if (*e_scale(e) - 0.25).abs() < 1e-3
    )));
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::PhysicsTrap {
            dissolve_type: 2,
            ..
        }
    )));
    assert!((h.story.player_gravity_scale() - 0.25).abs() < 1e-3);
    let events = h.step(0.3);
    assert!(output_fired(&events, "relay_look", "Trigger"), "{events:?}");
    // Once-only (spawnflags 1): no refire while still looking.
    let events = h.step(0.6);
    assert!(!output_fired(&events, "relay_look", "Trigger"));

    // trigger_teleport moves the player to the destination (once on entry).
    h.player = Some(player_at(Vec3::new(5000.0, 0.0, 0.0)));
    h.step(0.05);
    let story_events = h.story_events();
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::Gravity { inside: false, .. }))
    );
    assert!((h.story.player_gravity_scale() - 1.0).abs() < 1e-3);
    h.player = Some(player_at(Vec3::ZERO));
    let events = h.step(0.05);
    assert!(output_fired(&events, "relay_tp", "Trigger"), "{events:?}");
    let story_events = h.story_events();
    let tp_event = story_events
        .iter()
        .find_map(|e| match e {
            StoryEvent::TeleportPlayer {
                destination,
                yaw_deg,
                pitch_deg,
                target,
                ..
            } => Some((*destination, *yaw_deg, *pitch_deg, target.clone())),
            _ => None,
        })
        .expect("teleport event");
    assert_eq!(tp_event.3, "dest");
    assert!((tp_event.0 - Vec3::new(500.0, 20.0, 0.0)).length() < 1e-4);
    assert!((tp_event.1 - 90.0).abs() < 1e-4 && tp_event.2.abs() < 1e-4);

    // Leaving the gravity volume restores gravity 1.0.
    h.player = Some(player_at(Vec3::new(5000.0, 0.0, 0.0)));
    h.step(0.05);
    let story_events = h.story_events();
    assert!(
        story_events
            .iter()
            .any(|e| matches!(e, StoryEvent::Gravity { inside: false, .. }))
    );
    assert!((h.story.player_gravity_scale() - 1.0).abs() < 1e-3);
}

fn e_scale(event: &StoryEvent) -> &f32 {
    match event {
        StoryEvent::Gravity { scale, .. } => scale,
        _ => panic!("not a gravity event"),
    }
}

#[test]
fn func_brush_events_and_disabled_trigger_inputs() {
    let text = r#"
    { "classname" "func_brush" "targetname" "brush1" "model" "*1" "StartDisabled" "0"
      "Solidity" "2" "spawnflags" "2" }
    { "classname" "func_brush" "targetname" "brush2" "model" "*2" "StartDisabled" "1"
      "Solidity" "0" }
    { "classname" "trigger_auto" "targetname" "auto_disabled" "StartDisabled" "1"
      "OnTrigger" "relay,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();
    let events = h.step(0.05);
    assert!(!output_fired(&events, "relay", "Trigger"));
    let _ = h.input("auto_disabled", "Enable", "");
    let events = h.step(0.05);
    assert!(output_fired(&events, "relay", "Trigger"), "{events:?}");

    let _ = h.input("brush1", "Disable", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::BrushState {
            enabled: false,
            solid: true,
            ..
        }
    )));
    let _ = h.input("brush1", "Toggle", "");
    let events = h.story_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::BrushState { enabled: true, .. }))
    );
    h.input("brush2", "Enable", "");
    let _ = h.story_events();
    let _ = h.input("brush2", "Disable", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::BrushState {
            enabled: false,
            solid: false,
            ..
        }
    )));
}

#[test]
fn env_credits_rolls_once_and_fires_on_credits_done() {
    let text = r#"
    { "classname" "env_credits" "targetname" "credits" "origin" "0 0 0"
      "OnCreditsDone" "relay_done,Trigger,,0,-1" }
    { "classname" "logic_relay" "targetname" "relay_done" }
    "#;
    let mut h = Harness::new(text, "d3_breen_01");
    let _ = h.story_events();
    assert_eq!(h.story.class_count("env_credits"), 1);
    assert!(engine_story::is_story_class("env_credits"));

    // ShowLogo does not roll or fire OnCreditsDone.
    let _ = h.input("credits", "ShowLogo", "");
    let _ = h.step(engine_story::ENV_CREDITS_ROLL_SECS + 1.0);
    let mut all = Vec::new();
    for _ in 0..8 {
        all.extend(h.step(1.0));
    }
    assert!(!output_fired(&all, "relay_done", "Trigger"));

    // RollOutroCredits waits for the roll duration then fires once.
    let _ = h.input("credits", "RollOutroCredits", "");
    let mut early = Vec::new();
    for _ in 0..(engine_story::ENV_CREDITS_ROLL_SECS.ceil() as usize - 1) {
        early.extend(h.step(1.0));
    }
    assert!(!output_fired(&early, "relay_done", "Trigger"));
    let mut done = Vec::new();
    for _ in 0..3 {
        done.extend(h.step(1.0));
    }
    assert!(output_fired(&done, "relay_done", "Trigger"), "{done:?}");
    let mut repeat = Vec::new();
    for _ in 0..8 {
        repeat.extend(h.step(1.0));
    }
    assert_eq!(
        repeat
            .iter()
            .filter(|e| matches!(
                e,
                EntityEvent::OutputFired { target, input, .. }
                    if target.eq_ignore_ascii_case("relay_done") && input.eq_ignore_ascii_case("Trigger")
            ))
            .count(),
        0,
        "OnCreditsDone must only fire once"
    );

    // CancelCredits stops an in-flight roll without firing the output.
    let _ = h.input("credits", "RollCredits", "");
    let _ = h.step(1.0);
    let _ = h.input("credits", "CancelCredits", "");
    let mut cancelled = Vec::new();
    for _ in 0..8 {
        cancelled.extend(h.step(1.0));
    }
    assert!(!output_fired(&cancelled, "relay_done", "Trigger"));
}

#[test]
fn credits_map_sets_credits_state() {
    let text = r#"
    { "classname" "point_clientcommand" "targetname" "menu" }
    { "classname" "point_viewcontrol" "targetname" "viewcontrol_credits" "spawnflags" "3" "wait" "10" }
    { "classname" "ambient_generic" "targetname" "song3" "message" "song_credits_1" "spawnflags" "48" }
    "#;
    let mut h = Harness::new(text, "credits");
    let events = h.story_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::Credits { .. }))
    );
    assert!(h.story.credits_started());
    let _ = h.input("menu", "Command", "game_menu");
    let _ = h.input("song3", "PlaySound", "");
    let _ = h.input("viewcontrol_credits", "Enable", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::ClientCommand { command, .. } if command == "game_menu"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, .. } if name == "song_credits_1"
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
    );
}

#[test]
fn template_spawn_requests_capture_maker_relocation_targets_and_register_clones() {
    let text = r#"
    { "classname" "point_template" "targetname" "tmpl" "origin" "10 20 30" "angles" "0 0 0"
      "template01" "prop_a" "template02" "seq_a"
      "OnEntitySpawned" "relay_spawn,Trigger,,0,-1" }
    { "classname" "prop_physics" "targetname" "prop_a" "origin" "15 20 30"
      "model" "models/test.mdl" }
    { "classname" "scripted_sequence" "targetname" "seq_a" "origin" "20 20 30"
      "target" "prop_a" }
    { "classname" "logic_relay" "targetname" "relay_spawn" }
    { "classname" "env_entity_maker" "targetname" "maker" "origin" "50 60 70"
      "EntityTemplate" "tmpl" "angles" "0 10 0"
      "OnEntitySpawned" "relay_spawn,Trigger,,0,-1" }
    { "classname" "info_target" "targetname" "spawn_at" "origin" "100 200 300"
      "angles" "0 45 0" }
    "#;
    let mut h = Harness::new(text, "background01");
    let _ = h.story_events();
    let initial_seq = h.story.class_count("scripted_sequence");

    // Direct point_template ForceSpawn keeps the template's own pose as the
    // relocation anchor.
    let _ = h.input("tmpl", "ForceSpawn", "");
    let requests = h.story.take_template_spawn_requests();
    assert_eq!(requests.len(), 1);
    let req = &requests[0];
    assert_eq!(req.caller, h.id("tmpl"));
    assert_eq!(req.template_entity, Some(h.id("tmpl")));
    assert!(!req.by_maker);
    assert_eq!(req.origin, Vec3::new(10.0, 20.0, 30.0));
    assert_eq!(h.story.pending_template_spawn_requests(), 0);

    // env_entity_maker ForceSpawn relocates to the maker pose; the template
    // OnEntitySpawned output now fires through the story output pipeline too.
    let events = h.input("maker", "ForceSpawn", "");
    assert!(
        output_fired(&events, "relay_spawn", "Trigger"),
        "{events:?}"
    );
    let requests = h.story.take_template_spawn_requests();
    assert_eq!(requests.len(), 1);
    assert!(requests[0].by_maker);
    assert_eq!(requests[0].origin, Vec3::new(50.0, 60.0, 70.0));
    assert!((requests[0].angles[1] - 10.0).abs() < 1e-4);

    // ForceSpawnAtEntity uses the target entity's origin/angles.
    let _ = h.input("maker", "ForceSpawnAtEntity", "spawn_at");
    let requests = h.story.take_template_spawn_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].origin, Vec3::new(100.0, 200.0, 300.0));
    assert!((requests[0].angles[1] - 45.0).abs() < 1e-4);

    // ForceSpawnAtPosition parses x y z with optional pitch yaw roll.
    let _ = h.input("maker", "ForceSpawnAtPosition", "400 500 600 0 90 0");
    let requests = h.story.take_template_spawn_requests();
    assert_eq!(requests.len(), 1);
    assert_eq!(requests[0].origin, Vec3::new(400.0, 500.0, 600.0));
    assert_eq!(requests[0].angles, [0.0, 90.0, 0.0]);

    // Applying a request clones entities into the entity world; the story
    // runtime registers story-class clones (e.g. scripted_sequence).
    let tmpl = h.id("tmpl");
    let cloned =
        h.entities
            .spawn_template_from(tmpl, Vec3::new(400.0, 500.0, 600.0), [0.0, 90.0, 0.0]);
    assert_eq!(cloned.len(), 2);
    for id in &cloned {
        assert!(!h.entities.is_template_source(*id));
        if let Some(entity) = h.entities.entity(*id).cloned() {
            h.story.register_entity(&entity);
        }
    }
    assert_eq!(h.story.class_count("scripted_sequence"), initial_seq + 1);
    let prop_clone = cloned
        .iter()
        .copied()
        .find(|id| {
            h.entities
                .entity(*id)
                .is_some_and(|e| e.targetname == "prop_a")
        })
        .expect("prop clone");
    let ent = h.entities.entity(prop_clone).expect("clone");
    // Template origin (10,20,30) maps to (400,500,600); prop authored at
    // (15,20,30) lands 5 units along +X.
    assert!((ent.world_origin - Vec3::new(405.0, 500.0, 600.0)).length() < 1e-3);
    assert!(
        h.entities.template_source_has_spawned(h.id("prop_a")),
        "spawn recorded"
    );
}
