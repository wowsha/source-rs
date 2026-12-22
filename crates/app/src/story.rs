//! App-side story bridge (kept in its own module so parallel app changes
//! stay small). Applies `engine-story` events to the player, HUD, console,
//! camera, overlays and campaign flow; queries the runtime for camera
//! overrides, screen fades/flashes, shake and subtitles.

use engine_combat::{CombatEvent, WeaponId};
use engine_story::StoryEvent;
use engine_ui::draw::{Color, DrawList, Rect};
use glam::Vec3;

use crate::{App, postfx};

/// Return the map-actor G-Man voice sound for a story dialogue event, if it
/// should be routed to the audio director (Point Insertion G-Man intro lines
/// attributed to the map's `cycler_actor` entity). Speaker and
/// scripted-sentence entities are handled by the audio entity-output path,
/// so requiring the map actor id prevents duplicate playback.
pub(crate) fn map_gman_voice_for_dialogue<'a>(
    gameplay: Option<&crate::gameplay::Gameplay>,
    sound: Option<&'a str>,
    entity: Option<engine_core::ids::EntityId>,
) -> Option<&'a str> {
    let sound = sound?;
    let entity = entity?;
    let is_actor_line = engine_audio::is_gman_voice(sound)
        && gameplay.is_some_and(|gameplay| gameplay.is_gman_actor(entity));
    is_actor_line.then_some(sound)
}

/// HUD heading for a story chapter; the shipped `9a` chapter reads
/// `Chapter 9A` instead of colliding with chapter 9.
fn chapter_heading(index: u32, title: &str) -> String {
    if let Some(chapter) = engine_story::CHAPTERS
        .iter()
        .find(|chapter| chapter.title.eq_ignore_ascii_case(title))
    {
        return if chapter.id == "9a" {
            "Chapter 9A".to_string()
        } else {
            format!("Chapter {}", chapter.index)
        };
    }
    format!("Chapter {index}")
}

impl App {
    /// Apply an `env_tonemap_controller` runtime state snapshot onto the
    /// scene tonemap descriptor (see [`postfx::apply_tonemap_state`]).
    pub fn apply_story_tonemap(&mut self, tm: &engine_story::TonemapState) {
        postfx::apply_tonemap_state(&mut self.scene, tm, self.ui.settings.exposure_override);
    }

    /// Apply a set of `(filename, weight, enabled)` colour-correction
    /// layers (from the story runtime or an event) to the scene (see
    /// [`postfx::apply_color_correction_layers`]).
    pub fn apply_color_correction_layers(&mut self, weights: &[(String, f32, bool)]) {
        postfx::apply_color_correction_layers(
            &mut self.scene,
            weights,
            self.load_cfg.content.as_deref(),
        );
    }

    /// Sync the scene colour-correction LUT from the story runtime's
    /// enabled weighted layers once a runtime `ColorCorrection` event has
    /// occurred. Static map entities are wired at map load instead.
    pub fn sync_color_correction(&mut self) {
        if !self.color_correction_runtime {
            return;
        }
        let weights = self
            .gameplay
            .as_ref()
            .map(|gameplay| gameplay.story().color_correction_weights())
            .unwrap_or_default();
        self.apply_color_correction_layers(&weights);
    }
    /// True while a scripted sequence / point_viewcontrol locks player
    /// movement, look and combat input.
    #[allow(dead_code)]
    pub fn story_locked(&self) -> bool {
        self.gameplay
            .as_ref()
            .is_some_and(|gameplay| gameplay.story().player_locked())
    }

    /// `point_viewcontrol` camera override, if active.
    pub fn story_camera_override(&self) -> Option<engine_core::scene::Camera> {
        let gameplay = self.gameplay.as_ref()?;
        let cam = gameplay.story().camera_override()?;
        Some(engine_core::scene::Camera {
            eye: cam.eye,
            forward: cam.forward,
            up: Vec3::Z,
            fov_y_deg: cam.fov_deg.clamp(10.0, 150.0),
            aspect: self.aspect.max(0.0001),
            znear: 1.0,
            zfar: 30000.0,
        })
    }

    /// Deterministic `env_shake` camera offset in Hammer units.
    pub fn story_shake_offset(&self) -> Vec3 {
        self.gameplay
            .as_ref()
            .map(|gameplay| gameplay.story().shake_offset())
            .unwrap_or(Vec3::ZERO)
    }

    /// One-line story snapshot for F2/console.
    #[allow(dead_code)]
    pub fn story_log_line(&self) -> Option<String> {
        self.gameplay
            .as_ref()
            .map(|gameplay| gameplay.story().log_line())
    }

    /// Sync simulated weapon projectiles into the gameplay dynamic-model
    /// frame so rockets/grenades/energy orbs are visible in the world, and
    /// route combat events into runtime impact decals, explosion bursts,
    /// projectile trails and hitscan crossbow-bolt visuals.
    pub fn sync_projectile_visuals(&mut self) {
        let projectiles = self.combat.projectiles().to_vec();
        let events = self.combat.drain_visual_events();
        let mut pending_bolt: Option<(Vec3, Vec3)> = None;
        for event in &events {
            match event {
                CombatEvent::Fired {
                    weapon: WeaponId::Crossbow,
                    origin,
                    direction,
                    ..
                } => {
                    pending_bolt = Some((*origin, *direction));
                }
                CombatEvent::Impact {
                    weapon: WeaponId::Crossbow,
                    point,
                    ..
                }
                | CombatEvent::TargetHit {
                    weapon: WeaponId::Crossbow,
                    point,
                    ..
                } => {
                    if let Some((origin, direction)) = pending_bolt.take()
                        && let Some(gameplay) = self.gameplay.as_mut()
                    {
                        let distance = (*point - origin).dot(direction).max(8.0);
                        gameplay.spawn_crossbow_bolt(origin, direction, distance);
                    }
                }
                _ => {}
            }
        }
        if let Some((origin, direction)) = pending_bolt
            && let Some(gameplay) = self.gameplay.as_mut()
        {
            gameplay.spawn_crossbow_bolt(origin, direction, 4000.0);
        }
        self.fx.handle_combat_events(&events);
        self.fx.emit_projectile_trails(&projectiles);
        if let Some(gameplay) = self.gameplay.as_mut() {
            gameplay.sync_combat_projectiles(&projectiles);
        }
    }

    /// Refresh HUD subtitle/objective from the story runtime.
    pub fn sync_story_hud(&mut self) {
        let subtitle = self
            .gameplay
            .as_ref()
            .and_then(|gameplay| gameplay.story().current_subtitle());
        self.ui.hud.subtitle = subtitle;
    }

    /// Draw fullscreen story overlays (env_fade / env_flash) over the UI.
    pub fn draw_story_overlays(&self, draw: &mut DrawList, width: u32, height: u32) {
        let Some(gameplay) = self.gameplay.as_ref() else {
            return;
        };
        if width == 0 || height == 0 {
            return;
        }
        let rect = Rect::new(0.0, 0.0, width as f32, height as f32);
        if let Some((color, alpha)) = gameplay.story().fade_overlay() {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if a > 0 {
                draw.rect(
                    rect,
                    Color::rgba8(
                        (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        a,
                    ),
                );
            }
        }
        if let Some((color, alpha)) = gameplay.story().flash_overlay() {
            let a = (alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if a > 0 {
                draw.rect(
                    rect,
                    Color::rgba8(
                        (color[0].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (color[1].clamp(0.0, 1.0) * 255.0).round() as u8,
                        (color[2].clamp(0.0, 1.0) * 255.0).round() as u8,
                        a,
                    ),
                );
            }
        }
        // Point Insertion intro fades (black -> G-Man camera, G-Man speech
        // fade-out, and train cut fade-in). Drawn over the world/UI so the
        // opening black frames and black transition match Source's sequence.
        let intro_alpha = gameplay.intro_fade();
        if intro_alpha > 0.001 {
            let a = (intro_alpha.clamp(0.0, 1.0) * 255.0).round() as u8;
            if a > 0 {
                draw.rect(rect, Color::rgba8(0, 0, 0, a));
            }
        }
    }

    /// Apply story events drained from gameplay: player teleports, control
    /// locks, camera switches, chapter cards, HUD messages, client/server
    /// commands, game end / credits, audio hooks.
    pub fn process_story_events(&mut self, _dt: f32) {
        let events = self
            .gameplay
            .as_mut()
            .map(|gameplay| gameplay.drain_story_events())
            .unwrap_or_default();
        if events.is_empty() {
            return;
        }
        let mut template_spawned = false;
        for event in events {
            match event {
                StoryEvent::Dialogue {
                    speaker,
                    text,
                    sound,
                    entity,
                    ..
                } => {
                    self.ui.log_info(format!("voice {speaker}: {text}"));
                    // The map's G-Man actor dialogue (Point Insertion intro
                    // lines queued by gameplay) is routed to the audio
                    // director here. Speaker/scripted-sentence entities use
                    // their own outputs, so gating on the map actor id avoids
                    // double-playing voices.
                    if let Some(sound) = map_gman_voice_for_dialogue(
                        self.gameplay.as_ref(),
                        sound.as_deref(),
                        entity,
                    ) {
                        let played = self.audio.play_voice(sound, None);
                        self.ui
                            .log_info(format!("voice line: {sound} (played={played})"));
                    }
                }
                StoryEvent::Subtitle { .. } => {}
                StoryEvent::SubtitleCleared => {}
                StoryEvent::Sound { name, .. } => {
                    tracing::debug!("[story] audio hook: sound {name}");
                }
                StoryEvent::SoundStop { name, .. } => {
                    tracing::debug!("[story] audio hook: stop {name}");
                }
                StoryEvent::PlayerControlLock { locked } => {
                    eprintln!(
                        "[story] player control {}",
                        if locked { "locked" } else { "unlocked" }
                    );
                    if locked {
                        self.held.clear();
                        self.combat.clear_inputs();
                        self.stepper.reset();
                    }
                }
                StoryEvent::CameraOverride { active, .. } => {
                    if active {
                        self.combat.clear_inputs();
                    }
                }
                StoryEvent::TeleportPlayer {
                    destination,
                    yaw_deg,
                    pitch_deg,
                    preserve_velocity,
                    target,
                    ..
                } => {
                    self.player.state.position = destination;
                    if !preserve_velocity {
                        self.player.state.velocity = Vec3::ZERO;
                    }
                    self.player.yaw = yaw_deg;
                    self.player.pitch = pitch_deg.clamp(-89.0, 89.0);
                    crate::sync_fly_from_player(&mut self.fly, &self.player);
                    self.stepper.reset();
                    eprintln!(
                        "[story] teleported player -> {target} ({:.1},{:.1},{:.1}) yaw={:.1}",
                        destination.x, destination.y, destination.z, yaw_deg
                    );
                    self.ui.log_info(format!("teleport: {target}"));
                }
                StoryEvent::ChapterTitle {
                    index,
                    title,
                    objective,
                } => {
                    let heading = chapter_heading(index, &title);
                    self.ui
                        .hud
                        .set_objective(Some(&format!("{heading}: {title} — {objective}")));
                    self.ui.hud.notify(format!("{heading}: {title}"));
                    self.ui
                        .log_info(format!("{heading}: {title} — {objective}"));
                }
                StoryEvent::ObjectiveChanged { .. } => {
                    self.sync_story_objective();
                }
                StoryEvent::GameText { text, .. } => {
                    self.ui.log_info(format!("text: {text}"));
                    self.ui.hud.notify(text);
                }
                StoryEvent::EnvMessage { caption, .. } => {
                    self.ui.log_info(format!("announcement: {caption}"));
                }
                StoryEvent::ClientCommand { command, .. } => {
                    self.handle_story_client_command(&command);
                }
                StoryEvent::ServerCommand { command, .. } => {
                    self.handle_story_server_command(&command);
                }
                StoryEvent::GameEnd { .. } => {
                    self.ui.hud.set_objective(Some("Half-Life 2 — complete"));
                    self.ui.hud.notify("Half-Life 2 complete");
                    self.ui.log_info("game end");
                    eprintln!("[story] game end");
                    if self.campaign.active && !self.campaign.completed {
                        self.campaign.completed = true;
                        let _ = self.campaign.save_progress();
                    }
                }
                StoryEvent::Credits { .. } => {
                    self.ui.log_info("credits");
                    self.ui.hud.notify("Credits");
                }
                StoryEvent::Tonemap { state } => {
                    self.apply_story_tonemap(&state);
                }
                StoryEvent::ColorCorrection { .. } => {
                    self.color_correction_runtime = true;
                    self.sync_color_correction();
                }
                StoryEvent::TemplateSpawn { .. } => {
                    template_spawned = true;
                }
                StoryEvent::Fade { .. }
                | StoryEvent::FadeAlpha { .. }
                | StoryEvent::Shake { .. }
                | StoryEvent::Flash { .. }
                | StoryEvent::NpcSequence { .. }
                | StoryEvent::Scene { .. }
                | StoryEvent::SceneTrigger { .. }
                | StoryEvent::MoveEntity { .. }
                | StoryEvent::AiGoal { .. }
                | StoryEvent::PlayMovie { .. }
                | StoryEvent::Gravity { .. }
                | StoryEvent::PhysicsTrap { .. }
                | StoryEvent::RemoveEntities { .. }
                | StoryEvent::BrushState { .. }
                | StoryEvent::Proximity { .. } => {}
            }
        }
        if template_spawned {
            // Runtime template spawns may have introduced vehicle entities.
            if let Some(gameplay) = self.gameplay.as_ref() {
                self.vehicles
                    .sync_spawned_from_entities(gameplay.entities(), Some(&self.collision));
            }
        }
        self.sync_story_hud();
    }

    /// Update the HUD objective from the story runtime (chapter / ending).
    pub fn sync_story_objective(&mut self) {
        let objective = self.gameplay.as_ref().and_then(|gameplay| {
            let story = gameplay.story();
            if story.game_ended() {
                Some("Half-Life 2 — complete".to_string())
            } else if let Some(chapter) = story.chapter() {
                Some(format!(
                    "{}: {} — {}",
                    chapter_heading(chapter.index, chapter.title),
                    chapter.title,
                    chapter.objective
                ))
            } else {
                story.objective().map(str::to_string)
            }
        });
        if let Some(objective) = objective {
            self.ui.hud.set_objective(Some(&objective));
        }
    }

    fn handle_story_client_command(&mut self, command: &str) {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let verb = parts.next().unwrap_or("").to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim().to_string();
        match verb.as_str() {
            "echo" | "say" => {
                self.ui.log_info(format!("clientcommand: {rest}"));
                if !rest.is_empty() {
                    self.ui.hud.notify(rest);
                }
            }
            "map" | "changelevel" => {
                let map = rest.split_whitespace().next().unwrap_or("");
                if !map.is_empty() {
                    self.begin_changelevel(map, "");
                }
            }
            "play" | "playgamesound" => {
                eprintln!("[story] audio hook (clientcommand): {rest}");
                self.ui.log_info(format!("clientcommand sound: {rest}"));
            }
            "startupmenu" => {
                // Credits map `env_credits.OnCreditsDone` returns to menu.
                eprintln!("[story] clientcommand: {trimmed} -> main menu");
                self.ui.log_info(format!("clientcommand: {trimmed}"));
                if !self.in_main_menu {
                    self.enter_main_menu();
                }
            }
            "game_menu" | "disconnect" | "quit" | "exit" => {
                eprintln!("[story] clientcommand {verb}: menu/exit hook (ignored in-session)");
                self.ui.log_info(format!("clientcommand: {trimmed}"));
            }
            _ => {
                eprintln!("[story] clientcommand: {trimmed}");
                self.ui.log_info(format!("clientcommand: {trimmed}"));
            }
        }
    }

    fn handle_story_server_command(&mut self, command: &str) {
        let trimmed = command.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut parts = trimmed.splitn(2, char::is_whitespace);
        let verb = parts.next().unwrap_or("").to_ascii_lowercase();
        let rest = parts.next().unwrap_or("").trim().to_string();
        match verb.as_str() {
            "map" | "changelevel" => {
                let map = rest.split_whitespace().next().unwrap_or("");
                if !map.is_empty() {
                    self.begin_changelevel(map, "");
                }
            }
            "echo" => {
                self.ui.log_info(format!("servercommand: {rest}"));
            }
            _ => {
                eprintln!("[story] servercommand: {trimmed}");
                self.ui.log_info(format!("servercommand: {trimmed}"));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gameplay::{Gameplay, GameplayEvent, PlayerView};
    use engine_combat::{Grenade, ProjectileKind, WeaponId};
    use engine_core::collision::Hull;
    use engine_entities::PLAYER_ENTITY;
    use engine_world::CollisionWorld;
    use glam::Vec3;

    const FEET_HULL: Hull = Hull {
        mins: Vec3::new(-16.0, -16.0, 0.0),
        maxs: Vec3::new(16.0, 16.0, 72.0),
    };

    fn load_map_bytes(map: &str) -> Option<Vec<u8>> {
        let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
        std::fs::read(root.join("hl2").join("maps").join(format!("{map}.bsp"))).ok()
    }

    fn far_player() -> PlayerView {
        PlayerView {
            position: Vec3::new(100000.0, 100000.0, 100000.0),
            velocity: Vec3::ZERO,
            eye: Vec3::new(100000.0, 100000.0, 100064.0),
            hull: FEET_HULL,
        }
    }

    #[test]
    fn trainstation_story_events_flow_through_gameplay_bridge() {
        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping app story bridge map test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let collisions = CollisionWorld::empty();

        // Map-load chapter title event reaches the app queue + event log.
        let events = gameplay.drain_story_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StoryEvent::ChapterTitle { index: 1, title, .. } if title == "Point Insertion"
        )));
        // The map's logic_auto enables point_viewcontrol_black on OnNewGame:
        // the intro cutscene locks player control and takes the camera.
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: true }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
        );
        assert!(gameplay.story().player_locked());
        assert!(gameplay.event_log().iter().any(|e| matches!(
            e,
            GameplayEvent::Story { text } if text.contains("chapter 1")
        )));
        assert!(gameplay.story().state_count() > 40);
        assert!(gameplay.dump_entities().contains("[story] classes:"));
        assert!(gameplay.dump_entities().contains("scripted_sequence="));
        assert!(
            gameplay
                .story()
                .log_line()
                .contains("chapter=Point Insertion")
        );

        // env_message CHAPTER1_TITLE via the real entity output path.
        let msg = gameplay.entities().find_by_name("text_chapter")[0];
        gameplay
            .entities_mut()
            .accept_input(msg, "ShowMessage", "", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(0.02, far_player(), &collisions);
        let events = gameplay.drain_story_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::ChapterTitle { index: 1, .. }))
        );

        // scripted_sequence BeginSequence -> NpcSequence hook event.
        let seq = gameplay.entities().find_by_name("ss_VortSweep1")[0];
        gameplay.entities_mut().accept_input(
            seq,
            "BeginSequence",
            "",
            PLAYER_ENTITY,
            PLAYER_ENTITY,
        );
        gameplay.step(0.02, far_player(), &collisions);
        let events = gameplay.drain_story_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence {
                action,
                phase: engine_story::SequencePhase::Start,
                ..
            } if action == "sweep_idle"
        )));
        // Advance past the 1.5s default duration -> End + OnEndSequence output.
        for _ in 0..20 {
            gameplay.step(0.1, far_player(), &collisions);
        }
        let events = gameplay.drain_story_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StoryEvent::NpcSequence {
                phase: engine_story::SequencePhase::End,
                ..
            }
        )));

        // env_speaker TurnOn -> Dialogue/Subtitle/Sound + current subtitle.
        let speaker = gameplay.entities().find_by_name("speaker_BarneyExitNag")[0];
        gameplay
            .entities_mut()
            .accept_input(speaker, "TurnOn", "", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(0.02, far_player(), &collisions);
        let events = gameplay.drain_story_events();
        assert!(events.iter().any(|e| matches!(
            e,
            StoryEvent::Dialogue { speaker, .. } if speaker == "Barney"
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
        let subtitle = gameplay
            .story()
            .current_subtitle()
            .expect("subtitle active");
        assert!(subtitle.starts_with("Barney:"), "{subtitle}");

        // point_viewcontrol Enable locks the player control hook and gives a
        // camera override; Disable releases both. Use a viewcontrol other than
        // the intro's currently-active G-Man camera so Enable switches shots.
        let vc = gameplay.entities().find_by_name("viewcontrol_mouth")[0];
        gameplay
            .entities_mut()
            .accept_input(vc, "Enable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(0.02, far_player(), &collisions);
        let events = gameplay.drain_story_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::CameraOverride { active: true, .. }))
        );
        assert!(gameplay.story().player_locked());
        let cam = gameplay.story().camera_override().expect("camera override");
        assert!(cam.fov_deg > 1.0 && cam.forward.is_finite());
        gameplay
            .entities_mut()
            .accept_input(vc, "Disable", "", PLAYER_ENTITY, PLAYER_ENTITY);
        gameplay.step(0.02, far_player(), &collisions);
        let events = gameplay.drain_story_events();
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StoryEvent::PlayerControlLock { locked: false }))
        );
        assert!(!gameplay.story().player_locked());
        assert!(gameplay.story().camera_override().is_none());
    }

    #[test]
    fn projectile_visuals_append_to_dynamic_frame() {
        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping projectile visual test");
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let before = {
            let frame = gameplay.dynamic_frame_with_interact();
            frame.instances.len()
        };
        let projectile = Grenade {
            kind: ProjectileKind::Rocket,
            position: Vec3::new(10.0, 20.0, 30.0),
            velocity: Vec3::new(1200.0, 0.0, 0.0),
            fuse_remaining: 5.0,
            blast_radius: 300.0,
            blast_damage: 150.0,
            direct_damage: 100.0,
            weapon: WeaponId::Rpg,
            bounces: 0,
            guided: false,
            age: 0.0,
        };
        gameplay.sync_combat_projectiles(&[projectile]);
        let frame = gameplay.dynamic_frame_with_interact();
        assert_eq!(frame.instances.len(), before + 1);
        let instance = frame.instances.last().expect("projectile instance");
        let model = &frame.models[instance.model as usize];
        assert!(model.key.contains("proj_rocket"), "{}", model.key);
        assert!(!model.meshes.is_empty());
    }

    #[test]
    fn content_gated_gman_intro_dialogue_routes_and_decodes_shipped_waves() {
        use crate::audio::{AudioOptions, AudioSystem};
        use crate::combat::AppCombat;
        use engine_audio::Listener;

        let Some(bytes) = load_map_bytes("d1_trainstation_01") else {
            eprintln!("HL2_DIR unset: skipping G-Man intro voice routing test");
            return;
        };
        let Some(root) = std::env::var_os("HL2_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let mut gameplay = Gameplay::new(&bytes, None, "d1_trainstation_01").expect("gameplay");
        let collisions = CollisionWorld::empty();
        let dt = 0.05;
        let mut first_sound: Option<(String, engine_core::ids::EntityId)> = None;
        let mut all_sounds: Vec<String> = Vec::new();
        for _ in 0..((40.0 / dt) as usize) {
            let pose = gameplay.intro_player_pose().expect("intro pose");
            let view = PlayerView {
                position: pose.feet,
                velocity: Vec3::ZERO,
                eye: pose.feet + Vec3::Z * 64.0,
                hull: FEET_HULL,
            };
            gameplay.step(dt, view, &collisions);
            for event in gameplay.drain_story_events() {
                if let StoryEvent::Dialogue {
                    speaker,
                    sound: Some(sound),
                    entity,
                    ..
                } = event
                    && speaker == "G-Man"
                {
                    if first_sound.is_none() {
                        first_sound = entity.map(|id| (sound.clone(), id));
                    }
                    all_sounds.push(sound);
                }
            }
            if all_sounds.len() == crate::gameplay::GMAN_INTRO_LINES.len() {
                break;
            }
        }
        let (sound, entity) = first_sound.expect("first G-Man intro dialogue event");
        let actor = gameplay
            .map_actors()
            .iter()
            .find(|actor| actor.name.eq_ignore_ascii_case("gman"))
            .expect("map G-Man actor");
        assert_eq!(entity, actor.id);
        assert_eq!(
            map_gman_voice_for_dialogue(Some(&gameplay), Some(&sound), Some(entity)),
            Some(sound.as_str())
        );
        // Generic speaker/scripted-sentence events and wrong entities do not
        // route through the map-actor intro path (no duplicate triggers).
        assert_eq!(
            map_gman_voice_for_dialogue(Some(&gameplay), Some(&sound), None),
            None
        );
        assert_eq!(
            map_gman_voice_for_dialogue(Some(&gameplay), Some("BGetOutNag"), Some(entity)),
            None
        );

        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        audio.clear_schedule_log();
        assert!(audio.play_voice(&sound, None), "first G-Man line plays");
        let entry = audio.schedule_log().last().expect("schedule entry");
        assert_eq!(entry.reason, "voice.gman");
        assert_eq!(entry.requested, sound);
        assert_eq!(entry.wave.as_deref(), engine_audio::gman_alias_wave(&sound));
        assert!(
            entry
                .wave
                .as_deref()
                .is_some_and(|wave| wave.starts_with("sound/vo/gman_misc/")),
            "G-Man intro wave {:?}",
            entry.wave
        );
        assert!(
            entry.played,
            "G-Man intro wave decoded from shipped content"
        );

        // Every shipped intro line alias resolves/decodes from the real VPK
        // and was emitted exactly once during the intro/station window.
        for (alias, _, _) in crate::gameplay::GMAN_INTRO_LINES {
            audio.clear_schedule_log();
            assert!(audio.play_voice(alias, None), "{alias} decoded");
            let entry = audio.schedule_log().last().expect("alias schedule");
            assert_eq!(entry.wave.as_deref(), engine_audio::gman_alias_wave(alias));
            assert!(entry.played);
            assert_eq!(
                all_sounds
                    .iter()
                    .filter(|sound| sound.as_str() == alias)
                    .count(),
                1,
                "{alias} must be emitted exactly once"
            );
        }

        // The cycler_actor G-Man is also registered as a positional sighting
        // watcher in the audio map state (checked outside the active G-Man
        // cinematic so the intro narration queue is not doubled).
        let mut watcher_gameplay = Gameplay::new_with_options(
            &bytes,
            None,
            "d1_trainstation_01",
            crate::gameplay::GameplayOptions { skip_intro: true },
        )
        .expect("skip-intro gameplay for G-Man watcher");
        let watcher_actor = watcher_gameplay
            .map_actors()
            .iter()
            .find(|actor| actor.name.eq_ignore_ascii_case("gman"))
            .expect("map G-Man actor")
            .clone();
        let mut audio = AudioSystem::new(Some(&root), AudioOptions::offline());
        let mut combat = AppCombat::new(engine_combat::WeaponCatalog::builtin(), true, false);
        audio.start_map(Some(&watcher_gameplay), watcher_actor.position);
        audio.clear_schedule_log();
        let listener = Listener::from_eye(watcher_actor.position, Vec3::X);
        audio.update(dt, listener, Some(&mut watcher_gameplay), &mut combat);
        assert!(
            audio
                .schedule_log()
                .iter()
                .any(|entry| entry.reason == "voice.gman" && entry.played),
            "cycler_actor G-Man sighting schedules a shipped voice line: {:?}",
            audio.schedule_log()
        );
        let _ = actor;
    }

    #[test]
    fn story_event_summary_lines_are_informative() {
        let line =
            crate::gameplay::story_event_summary(&StoryEvent::PlayerControlLock { locked: true });
        assert!(line.contains("locked"), "{line}");
        let line = crate::gameplay::story_event_summary(&StoryEvent::Dialogue {
            speaker: "G-Man".to_string(),
            text: "Rise and shine".to_string(),
            subtitle: "G-Man: Rise and shine".to_string(),
            sound: Some("GManGreeting".to_string()),
            duration: 2.0,
            entity: None,
            concept: None,
            origin: Vec3::ZERO,
        });
        assert!(
            line.contains("G-Man") && line.contains("GManGreeting"),
            "{line}"
        );
        let line = crate::gameplay::story_event_summary(&StoryEvent::GameEnd {
            entity: PLAYER_ENTITY,
        });
        assert!(line.contains("game end"), "{line}");
    }
}
