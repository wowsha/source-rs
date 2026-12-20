//! HL2_DIR-gated real-map tests for the story runtime: entity census,
//! chapter progression and story beats firing on shipped maps.

use std::path::PathBuf;

use engine_core::collision::Hull;
use engine_core::ids::EntityId;
use engine_entities::{EntityEvent, EntityState, EntitySystem, PLAYER_ENTITY};
use engine_story::{SequencePhase, StoryEvent, StoryPlayer, StoryRuntime, StoryTickContext};
use glam::Vec3;

const FEET_HULL: Hull = Hull {
    mins: Vec3::new(-16.0, -16.0, 0.0),
    maxs: Vec3::new(16.0, 16.0, 72.0),
};

fn map_path(map: &str) -> Option<PathBuf> {
    let root = PathBuf::from(std::env::var_os("HL2_DIR")?);
    let path = root.join("hl2").join("maps").join(format!("{map}.bsp"));
    path.is_file().then_some(path)
}

fn load_map(map: &str) -> Option<EntitySystem> {
    let path = map_path(map)?;
    let bytes = std::fs::read(&path).ok()?;
    Some(EntitySystem::from_map_bytes(&bytes).expect("map entities parse"))
}

struct MapHarness {
    entities: EntitySystem,
    story: StoryRuntime,
    player: Option<StoryPlayer>,
}

impl MapHarness {
    fn new(entities: EntitySystem, map: &str) -> Self {
        let story = StoryRuntime::with_map(&entities, map);
        Self {
            entities,
            story,
            player: None,
        }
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
        let tick_ctx = match self.player {
            Some(p) => engine_entities::TickContext {
                player: Some(engine_entities::PlayerActor {
                    position: p.position,
                    hull: p.hull,
                }),
                npcs: &[],
            },
            None => engine_entities::TickContext::default(),
        };
        self.entities.tick(dt, &tick_ctx);
        let mut events = self.pump();
        let story_ctx = StoryTickContext {
            player: self.player,
            npcs: &[],
        };
        self.story.tick(dt, &self.entities, &story_ctx);
        events.extend(self.pump());
        events
    }

    fn input(&mut self, id: EntityId, input: &str, param: &str) -> Vec<EntityEvent> {
        self.entities
            .accept_input(id, input, param, PLAYER_ENTITY, PLAYER_ENTITY);
        self.pump()
    }

    fn story_events(&mut self) -> Vec<StoryEvent> {
        self.pump();
        self.story.drain_events()
    }

    fn named(&self, name: &str) -> EntityId {
        *self
            .entities
            .find_by_name(name)
            .first()
            .unwrap_or_else(|| panic!("missing entity {name}"))
    }

    fn first_class(&self, classname: &str) -> Option<EntityId> {
        self.entities
            .entities()
            .iter()
            .find(|e| e.classname == classname)
            .map(|e| e.id)
    }
}

fn output_matches(events: &[EntityEvent], target: &str, input: &str) -> Option<String> {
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
fn real_map_story_class_census_across_campaign() {
    let Some(_) = map_path("d1_trainstation_01") else {
        eprintln!("HL2_DIR unset: skipping real-map story census");
        return;
    };
    type MapExpectation = (&'static str, &'static [(&'static str, usize)], Option<u32>);
    let expectations: &[MapExpectation] = &[
        (
            "d1_trainstation_01",
            &[
                ("scripted_sequence", 10),
                ("logic_choreographed_scene", 30),
                ("point_viewcontrol", 6),
                ("env_shake", 4),
                ("ambient_generic", 20),
                ("logic_branch", 1),
                ("math_remap", 1),
                ("point_template", 10),
                ("func_brush", 20),
                ("env_speaker", 1),
                ("env_message", 1),
                ("game_text", 1),
                ("trigger_teleport", 1),
                ("env_tonemap_controller", 1),
            ],
            Some(1),
        ),
        (
            "d1_trainstation_04",
            &[
                ("scripted_sequence", 4),
                ("point_viewcontrol", 1),
                ("env_fade", 1),
                ("env_shake", 2),
                ("env_speaker", 2),
                ("ambient_generic", 9),
                ("point_template", 10),
                ("func_brush", 5),
            ],
            Some(1),
        ),
        (
            "d1_trainstation_05",
            &[
                ("scripted_sequence", 20),
                ("env_fade", 2),
                ("env_speaker", 5),
                ("ambient_generic", 50),
                ("logic_compare", 2),
                ("point_template", 3),
                ("trigger_physics_trap", 1),
                ("trigger_teleport", 10),
                ("func_brush", 8),
                ("logic_choreographed_scene", 25),
            ],
            Some(2),
        ),
        (
            "d1_town_01",
            &[
                ("scripted_sequence", 20),
                ("env_shake", 1),
                ("ambient_generic", 50),
                ("point_template", 5),
                ("func_brush", 20),
                ("logic_choreographed_scene", 5),
            ],
            Some(6),
        ),
        (
            "d2_coast_01",
            &[
                ("scripted_sequence", 5),
                ("ambient_generic", 15),
                ("point_template", 3),
                ("game_text", 1),
                ("env_message", 1),
                ("logic_compare", 1),
                ("logic_choreographed_scene", 1),
            ],
            Some(7),
        ),
        (
            "d3_c17_02",
            &[
                ("scripted_sequence", 10),
                ("env_shake", 2),
                ("ambient_generic", 30),
                ("trigger_look", 1),
                ("func_brush", 5),
                ("point_servercommand", 1),
                ("logic_choreographed_scene", 5),
            ],
            Some(10),
        ),
        (
            "d3_citadel_05",
            &[
                ("env_fade", 5),
                ("trigger_physics_trap", 3),
                ("func_brush", 20),
                ("math_remap", 1),
            ],
            Some(12),
        ),
    ];
    for (map, classes, chapter) in expectations {
        let Some(entities) = load_map(map) else {
            eprintln!("HL2_DIR map {map} missing: skipping entry");
            continue;
        };
        let mut h = MapHarness::new(entities, map);
        let events = h.story_events();
        if let Some(index) = chapter {
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    StoryEvent::ChapterTitle { index: i, .. } if i == index
                )),
                "{map}: expected chapter {index} title event, got {events:?}"
            );
        }
        for (class, min) in *classes {
            let count = h.story.class_count(class);
            assert!(
                count >= *min,
                "{map}: story class {class} count {count} < expected {min}; counts={:?}",
                h.story.class_counts()
            );
        }
        // Tick a second of simulation: must not panic on real map logic.
        for _ in 0..10 {
            h.step(0.1);
        }
        assert!(h.story.state_count() > 0);
        assert!(h.story.log_line().contains("[story]"));
        assert!(h.story.dump_lines().len() >= 2);
    }

    // Credits map.
    if let Some(entities) = load_map("credits") {
        let h = MapHarness::new(entities, "credits");
        assert!(h.story.credits_started());
        assert_eq!(h.story.class_count("point_viewcontrol"), 1);
        assert_eq!(h.story.class_count("point_clientcommand"), 1);
        assert_eq!(h.story.class_count("ambient_generic"), 2);
    } else {
        eprintln!("HL2_DIR credits map missing: skipping");
    }
}

#[test]
fn real_map_trainstation_and_red_letter_day_story_beats() {
    let Some(entities) = load_map("d1_trainstation_01") else {
        eprintln!("HL2_DIR unset: skipping trainstation story beats");
        return;
    };
    let mut h = MapHarness::new(entities, "d1_trainstation_01");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::ChapterTitle { index: 1, title, .. } if title == "Point Insertion"
    )));

    // env_message CHAPTER1_TITLE -> chapter title card.
    let chapter_msg = h.named("text_chapter");
    let _ = h.input(chapter_msg, "ShowMessage", "");
    assert!(
        h.story_events()
            .iter()
            .any(|e| matches!(e, StoryEvent::ChapterTitle { index: 1, .. }))
    );

    // Ambient sound hook.
    let soda = h.named("soda_machine_1_dispense_sound");
    let _ = h.input(soda, "PlaySound", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, .. } if name == "Trainyard.sodamachine_dispense"
    )));

    // Speaker dialogue hook (Barney nag) -> Dialogue/Subtitle/Sound.
    let speaker = h.named("speaker_BarneyExitNag");
    let _ = h.input(speaker, "TurnOn", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Dialogue { speaker, sound, .. }
            if speaker == "Barney" && sound.as_deref() == Some("BGetOutNag")
    )));
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::Subtitle { .. }))
    );
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::Sound { name, .. } if name == "BGetOutNag"
    )));

    // Scripted sequence on a real actor + OnBeginSequence output.
    let seq = h.named("ss_VortSweep1");
    let _ = h.input(seq, "BeginSequence", "");
    let events = h.story_events();
    assert!(events.iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            action,
            phase: SequencePhase::Start,
            ..
        } if action == "sweep_idle"
    )));
    for _ in 0..4 {
        h.step(0.5);
    }
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::NpcSequence {
            phase: SequencePhase::End,
            ..
        }
    )));

    // Choreographed scene: Start, script trigger -> OnTrigger1, completion -> OnCompletion.
    // (Map startup logic may have auto-started it; cancel first so Start is accepted.)
    let scene = h.named("lcs_vort_sweep2");
    let _ = h.input(scene, "Cancel", "");
    let _ = h.story_events();
    let _ = h.input(scene, "Start", "");
    let story_events = h.story_events();
    assert!(story_events.iter().any(|e| matches!(
        e,
        StoryEvent::Scene { actors, .. } if actors.contains(&"vort_sweepy".to_string())
    )));
    let events = h.input(scene, "ScriptEvent", "1");
    assert!(
        events.iter().any(|e| matches!(
            e,
            EntityEvent::OutputFired { target, input, .. }
                if target == "dusty" && input == "TurnOn"
        )),
        "scene OnTrigger1 should drive dusty TurnOn: {events:?}"
    );
    let mut completed = false;
    for _ in 0..6 {
        let events = h.step(1.0);
        if output_matches(&events, "case_sweepSpots", "PickRandom").is_some() {
            completed = true;
            break;
        }
    }
    assert!(
        completed,
        "scene OnCompletion should drive case_sweepSpots PickRandom"
    );

    // env_shake, tonemap, func_brush, point_viewcontrol, math_remap.
    let shake = h.named("train_rumble");
    let _ = h.input(shake, "StartShake", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::Shake { amplitude, .. } if (*amplitude - 0.4).abs() < 1e-3
    )));
    let _ = h.input(shake, "StopShake", "");
    assert_eq!(h.story.shake_amplitude(), 0.0);
    let tm = h.named("tonemap_controller");
    let _ = h.input(tm, "SetBloomScale", "2");
    assert_eq!(h.story.tonemap().bloom_scale, Some(2.0));

    let brush = h.named("brush_breen_combineslate");
    let _ = h.input(brush, "Disable", "");
    assert!(
        h.story_events()
            .iter()
            .any(|e| matches!(e, StoryEvent::BrushState { enabled: false, .. }))
    );
    let _ = h.input(brush, "Enable", "");
    assert!(
        h.story_events()
            .iter()
            .any(|e| matches!(e, StoryEvent::BrushState { enabled: true, .. }))
    );

    let vc = h.named("viewcontrol_left_eye");
    let _ = h.input(vc, "Enable", "");
    let events = h.story_events();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
    );
    assert!(h.story.player_locked());
    let cam = h.story.camera_override().expect("viewcontrol camera");
    assert!(cam.forward.is_finite() && (cam.forward.length() - 1.0).abs() < 1e-3);
    let _ = h.input(vc, "Disable", "");
    assert!(!h.story.player_locked());

    let remap = h.named("starfield_ramp_remap");
    let events = h.input(remap, "InValue", "5.5");
    let param = output_matches(&events, "starfield", "SetDensity")
        .unwrap_or_else(|| panic!("math_remap OutValue not wired: {events:?}"));
    let value: f32 = param.parse().expect("numeric OutValue");
    assert!((value - 0.55).abs() < 1e-3, "remapped value {value}");

    let tmpl = h.named("soda_can_1_template");
    let _ = h.input(tmpl, "ForceSpawn", "");
    assert!(h.story_events().iter().any(|e| matches!(
        e,
        StoryEvent::TemplateSpawn { templates, .. } if templates.iter().any(|t| t == "soda_can_1")
    )));

    // d1_trainstation_04: env_fade, viewcontrol, Alyx speaker dialogue.
    if let Some(entities) = load_map("d1_trainstation_04") {
        let mut h = MapHarness::new(entities, "d1_trainstation_04");
        let _ = h.story_events();
        let fade = h.named("fade");
        let _ = h.input(fade, "Fade", "");
        let events = h.story_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StoryEvent::Fade {
                fade_from: true,
                ..
            }
        )));
        assert!(h.story.fade_alpha() > 0.5);
        for _ in 0..7 {
            h.step(0.5);
        }
        assert!(h.story.fade_overlay().is_none());
        let speaker = h.named("speaker_alyxfollow1");
        let _ = h.input(speaker, "TurnOn", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::Dialogue { speaker, .. } if speaker == "Alyx"
        )));
        let vc = h.named("blackout_viewcontroller");
        let _ = h.input(vc, "Enable", "");
        assert!(
            h.story_events()
                .iter()
                .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
        );
        let _ = h.input(vc, "Disable", "");
        assert!(!h.story.player_locked());
    }
}

#[test]
fn real_map_coast_town_citadel_and_credits_story_beats() {
    let Some(_) = map_path("d2_coast_01") else {
        eprintln!("HL2_DIR unset: skipping coast/town/citadel story beats");
        return;
    };

    // ---- Highway 17 (d2_coast_01) ----
    if let Some(entities) = load_map("d2_coast_01") {
        let mut h = MapHarness::new(entities, "d2_coast_01");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::ChapterTitle { index: 7, title, .. } if title == "Highway 17"
        )));
        let hint = h.named("jeep_flip_nag");
        let _ = h.input(hint, "Display", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::GameText { text, .. } if text.contains("jeep upright")
        )));
        let msg = h.named("jeep_lost_in_water");
        let _ = h.input(msg, "ShowMessage", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::EnvMessage { message, .. } if message == "GAMEOVER_OBJECT"
        )));
        let hum = h.named("sound_magnethum");
        let _ = h.input(hum, "PlaySound", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::Sound { name, .. } if name == "coast.crane_magnet_hum"
        )));
        let seq = h.named("warehouse_nurse_kneel");
        let _ = h.input(seq, "BeginSequence", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence { action, phase: SequencePhase::Start, .. }
                if action == "d1_town05_Jacobs_Heal_Entry"
        )));
    }

    // ---- Ravenholm (d1_town_01) ----
    if let Some(entities) = load_map("d1_town_01") {
        let mut h = MapHarness::new(entities, "d1_town_01");
        let events = h.story_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::ChapterTitle { index: 6, .. }))
        );
        let seq = h
            .entities
            .entities()
            .iter()
            .find(|e| {
                e.classname == "scripted_sequence"
                    && e.key_str("m_iszPlay").is_some_and(|s| !s.trim().is_empty())
            })
            .map(|e| e.id)
            .expect("Ravenholm scripted_sequence with m_iszPlay");
        let _ = h.input(seq, "BeginSequence", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence { phase: SequencePhase::Start, action, .. }
                if !action.is_empty()
        )));
        for _ in 0..4 {
            h.step(0.5);
        }
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence {
                phase: SequencePhase::End,
                ..
            }
        )));
        h.step(0.1);
        assert!(!h.story.player_locked() || h.story.camera_override().is_some());
    }

    // ---- City 17 (d3_c17_02): trigger_look + server command ----
    if let Some(entities) = load_map("d3_c17_02") {
        let mut h = MapHarness::new(entities, "d3_c17_02");
        let _ = h.story_events();
        let look = h
            .entities
            .entities()
            .iter()
            .find(|e| e.classname == "trigger_look")
            .map(|e| e.id)
            .expect("trigger_look in d3_c17_02");
        let (mins, maxs) = h
            .story
            .trigger_bounds(look)
            .expect("trigger_look brush volume");
        let center = (mins + maxs) * 0.5;
        let target_id = *h
            .entities
            .find_by_name("breakable_flr1tv5_screen")
            .first()
            .expect("look target");
        let target = h.entities.entity(target_id).expect("target");
        let target_center = match target.model_bounds {
            Some((bmin, bmax)) => target.base_transform.transform_point3((bmin + bmax) * 0.5),
            None => target.world_origin,
        };
        let feet = Vec3::new(center.x, center.y, center.z - 36.0);
        let eye = feet + Vec3::Z * 64.0;
        let forward = (target_center - eye).normalize_or_zero();
        assert!(forward.length() > 0.5, "look direction");
        h.player = Some(StoryPlayer {
            position: feet,
            eye,
            forward,
            hull: FEET_HULL,
        });
        for _ in 0..12 {
            h.step(0.1);
        }
        // The trigger looktime is 0.85s; its OnTrigger output fires a
        // delayed (1.5s) FireEvent on achievement_gman_sighting_1.
        let mut fired = false;
        for _ in 0..20 {
            let events = h.step(0.1);
            if output_matches(&events, "achievement_gman_sighting_1", "FireEvent").is_some() {
                fired = true;
                break;
            }
        }
        assert!(
            fired,
            "trigger_look OnTrigger never reached achievement target"
        );

        let server = h.first_class("point_servercommand").expect("servercommand");
        let _ = h.input(server, "Command", "echo story-test");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::ServerCommand { command, .. } if command == "echo story-test"
        )));
    }

    // ---- The Citadel (d3_citadel_05) ----
    if let Some(entities) = load_map("d3_citadel_05") {
        let mut h = MapHarness::new(entities, "d3_citadel_05");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::ChapterTitle { index: 12, title, .. } if title == "Our Benefactors"
        )));
        let fade = h.first_class("env_fade").expect("env_fade");
        let _ = h.input(fade, "Fade", "");
        assert!(
            h.story_events()
                .iter()
                .any(|e| matches!(e, StoryEvent::Fade { .. } | StoryEvent::FadeAlpha { .. }))
        );
        // Physics trap triggers exist as story states with brush volumes.
        let trap_count = h
            .entities
            .entities()
            .iter()
            .filter(|e| e.classname == "trigger_physics_trap")
            .filter(|e| h.story.trigger_bounds(e.id).is_some())
            .count();
        assert!(trap_count >= 1, "physics trap volumes parsed");
    }

    // ---- env_credits rollout: final map -> logic_lamarr, credits -> menu ----
    if let Some(entities) = load_map("d3_breen_01") {
        let mut h = MapHarness::new(entities, "d3_breen_01");
        let _ = h.story_events();
        assert_eq!(h.story.class_count("env_credits"), 1);
        let credits = h.named("credits");
        h.input(credits, "RollOutroCredits", "");
        let mut events = Vec::new();
        for _ in 0..(engine_story::ENV_CREDITS_ROLL_SECS.ceil() as usize + 3) {
            events.extend(h.step(1.0));
        }
        assert!(
            output_matches(&events, "logic_lamarr", "Trigger").is_some(),
            "env_credits OnCreditsDone should drive logic_lamarr Trigger: {events:?}"
        );
    }

    // ---- Credits map ----
    if let Some(entities) = load_map("credits") {
        let mut h = MapHarness::new(entities, "credits");
        assert!(
            h.story_events()
                .iter()
                .any(|e| matches!(e, StoryEvent::Credits { .. }))
        );
        let menu = h.named("menu");
        let _ = h.input(menu, "Command", "game_menu");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::ClientCommand { command, .. } if command == "game_menu"
        )));
        let song = h.named("song3");
        let _ = h.input(song, "PlaySound", "");
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::Sound { name, .. } if name == "song_credits_1"
        )));
        let vc = h.named("viewcontrol_credits");
        let _ = h.input(vc, "Enable", "");
        assert!(
            h.story_events()
                .iter()
                .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
        );
        // Ensure EntityState import stays used for other entity checks.
        assert!(matches!(
            h.entities.entity(menu).map(|e| &e.state),
            Some(EntityState::Inert)
        ));

        // Credits auto-roll -> env_credits OnCreditsDone -> startupmenu.
        let credits = h.named("credits");
        h.input(credits, "RollOutroCredits", "");
        let mut done = Vec::new();
        for _ in 0..(engine_story::ENV_CREDITS_ROLL_SECS.ceil() as usize + 3) {
            done.extend(h.step(1.0));
        }
        assert_eq!(
            output_params(&done, "menu", "Command")
                .last()
                .map(String::as_str),
            Some("startupmenu force"),
            "credits env_credits should return to the menu: {done:?}"
        );
        assert!(h.story_events().iter().any(|e| matches!(
            e,
            StoryEvent::ClientCommand { command, .. } if command == "startupmenu force"
        )));
    }
}

fn output_params(events: &[EntityEvent], target: &str, input: &str) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            EntityEvent::OutputFired {
                target: t,
                input: i,
                param,
                ..
            } if t.eq_ignore_ascii_case(target) && i.eq_ignore_ascii_case(input) => {
                Some(param.clone())
            }
            _ => None,
        })
        .collect()
}
