//! App-side campaign flow: chapter/map progression, chapter title cards,
//! campaign progress persistence, menu entries and `env_credits` /
//! `credits` / `game_end` completion handling.

use std::path::{Path, PathBuf};

use engine_campaign::{
    Campaign, CampaignProgress, MapFlow, fallback_campaign, menu_chapter_labels,
};
use engine_ui::draw::{Color, DrawList, Rect};

/// Seconds a chapter title card stays on screen (fade in + hold + fade out).
pub const CAMPAIGN_CARD_SECS: f32 = 3.6;
/// Fade-in duration of a chapter title card (seconds).
pub const CARD_FADE_IN_SECS: f32 = 0.45;
/// Fade-out duration of a chapter title card (seconds).
pub const CARD_FADE_OUT_SECS: f32 = 0.8;

/// Chapter/credits title card overlay shown on campaign map starts.
#[derive(Debug, Clone, PartialEq)]
pub struct ChapterCard {
    pub heading: String,
    pub title: String,
    pub subtitle: String,
    pub elapsed: f32,
    pub duration: f32,
}

impl ChapterCard {
    pub fn new(
        heading: impl Into<String>,
        title: impl Into<String>,
        subtitle: impl Into<String>,
    ) -> Self {
        Self {
            heading: heading.into(),
            title: title.into(),
            subtitle: subtitle.into(),
            elapsed: 0.0,
            duration: CAMPAIGN_CARD_SECS,
        }
    }

    /// Overlay opacity `0..=1`: linear fade in, hold, linear fade out.
    pub fn alpha(&self) -> f32 {
        if !self.elapsed.is_finite() || !self.duration.is_finite() || self.duration <= 0.0 {
            return 0.0;
        }
        if self.elapsed <= 0.0 || self.elapsed >= self.duration {
            return 0.0;
        }
        let fade_in = (self.elapsed / CARD_FADE_IN_SECS.min(self.duration * 0.4)).clamp(0.0, 1.0);
        let remaining = self.duration - self.elapsed;
        let fade_out = (remaining / CARD_FADE_OUT_SECS.min(self.duration * 0.4)).clamp(0.0, 1.0);
        fade_in.min(fade_out).clamp(0.0, 1.0)
    }

    pub fn tick(&mut self, dt: f32) {
        if dt.is_finite() && dt > 0.0 {
            self.elapsed += dt.min(0.25);
        }
    }

    pub fn done(&self) -> bool {
        self.elapsed >= self.duration
    }

    /// Draw the card with the fallback VGUI skin.
    #[allow(dead_code)]
    pub fn draw(&self, draw: &mut DrawList, width: u32, height: u32) {
        static SKIN: std::sync::OnceLock<engine_ui::vgui::VguiSkin> = std::sync::OnceLock::new();
        let skin = SKIN.get_or_init(engine_ui::vgui::VguiSkin::fallback);
        self.draw_with_skin(skin, draw, width, height);
    }

    /// Draw the card centred in the viewport as an HL2-style VGUI chapter
    /// card: dark horizontal band, amber rules, chapter heading, big title
    /// and subtitle.
    pub fn draw_with_skin(
        &self,
        skin: &engine_ui::vgui::VguiSkin,
        draw: &mut DrawList,
        width: u32,
        height: u32,
    ) {
        let alpha = self.alpha();
        if alpha <= 0.004 || width == 0 || height == 0 {
            return;
        }
        let s = (height as f32 / 480.0).max(0.5);
        let w = width as f32;
        let h = height as f32;
        let band_h = 128.0 * s;
        let band_y = h * 0.30;
        let band_a = (alpha * 168.0).round().clamp(0.0, 255.0) as u8;
        draw.rect_gradient(
            Rect::new(0.0, band_y, w, band_h),
            Color::rgba8(6, 8, 12, band_a),
            Color::rgba8(2, 3, 5, (band_a as f32 * 0.72) as u8),
        );
        let line_h = (2.0 * s).max(1.0);
        let accent = skin.accent();
        draw.rect(
            Rect::new(w * 0.14, band_y, w * 0.72, line_h),
            accent.with_alpha(alpha * 0.9),
        );
        draw.rect(
            Rect::new(w * 0.14, band_y + band_h - line_h, w * 0.72, line_h),
            accent.with_alpha(alpha * 0.5),
        );
        let glow = Rect::new(w * 0.14, band_y, w * 0.72, band_h);
        if let Some(tex) = skin.texture("ui/glow") {
            draw.draw_texture(tex, glow, Color::rgba8(255, 255, 255, (alpha * 26.0) as u8));
        }
        let text_alpha = |c: Color, a: f32| c.with_alpha((a * alpha).clamp(0.0, 1.0));
        let heading_y = band_y + 18.0 * s;
        skin.draw_text_shadowed(
            draw,
            "UiBold",
            height,
            Rect::new(w * 0.18, heading_y, w * 0.64, 22.0 * s),
            &self.heading,
            text_alpha(accent, 0.96),
            engine_ui::vgui::HAlign::Center,
            engine_ui::vgui::VAlign::Middle,
            false,
        );
        let title_y = heading_y + 26.0 * s;
        skin.draw_text_shadowed(
            draw,
            "Title",
            height,
            Rect::new(w * 0.14, title_y, w * 0.72, 46.0 * s),
            &self.title,
            text_alpha(skin.text_bright(), 1.0),
            engine_ui::vgui::HAlign::Center,
            engine_ui::vgui::VAlign::Middle,
            false,
        );
        if !self.subtitle.is_empty() {
            let sub_y = title_y + 50.0 * s;
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(w * 0.18, sub_y, w * 0.64, 18.0 * s),
                &self.subtitle,
                text_alpha(skin.text_dull(), 0.95),
                engine_ui::vgui::HAlign::Center,
                engine_ui::vgui::VAlign::Middle,
                false,
            );
        }
    }
}

/// Label for row 0/1 plus chapter rows, consumed by the engine-ui Campaign
/// screen (index 0 = NEW GAME, index 1 = CONTINUE, 2.. = chapters).
pub fn menu_entries_for(campaign: &Campaign, continue_label: Option<&str>) -> Vec<String> {
    let mut entries = Vec::with_capacity(campaign.chapters.len() + 2);
    entries.push("NEW GAME".to_string());
    entries.push(match continue_label {
        Some(label) if !label.trim().is_empty() => format!("CONTINUE  {}", label.trim()),
        _ => "CONTINUE  (no save)".to_string(),
    });
    entries.extend(menu_chapter_labels(campaign));
    entries
}

/// Default campaign save path: `SOURCE_RS_CAMPAIGN_SAVE` override, else a
/// per-user data directory, else a file in the current directory.
pub fn default_save_path() -> PathBuf {
    if let Some(value) = std::env::var_os("SOURCE_RS_CAMPAIGN_SAVE")
        && !value.is_empty()
    {
        return PathBuf::from(value);
    }
    #[cfg(windows)]
    {
        if let Some(appdata) = std::env::var_os("APPDATA")
            && !appdata.is_empty()
        {
            return PathBuf::from(appdata)
                .join("source-rs")
                .join("campaign.json");
        }
    }
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("source-rs")
            .join("campaign.json");
    }
    PathBuf::from("source-rs-campaign.json")
}

/// How a campaign session is started from the menu/CLI.
///
/// Starting on the campaign's opening map (Chapter 1 / Point Insertion,
/// `d1_trainstation_01` — menu PLAY, NEW GAME, CONTINUE at the start map,
/// chapter 1, `--campaign`/`--chapter 1`) also applies the HL2 Chapter 1
/// start loadout: no weapons selected, no reserve ammo, no HEV suit/health
/// HUD. Direct sandbox `--map` / map-select loads keep the sandbox loadout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CampaignStart {
    /// Start from chapter 1's start map.
    New,
    /// Continue from the saved progress (falls back to new game if none).
    Continue,
    /// Start at chapter `index` (0-based chapter ordinal).
    Chapter(usize),
}

/// Pending campaign session started just before a map load completes.
#[derive(Debug, Clone)]
pub struct PendingCampaignStart {
    pub chapter_hint: Option<usize>,
    pub show_card: bool,
    pub visited_seed: Option<Vec<String>>,
}

/// Runtime campaign state owned by the app.
#[derive(Debug, Clone)]
pub struct CampaignState {
    pub campaign: Campaign,
    pub active: bool,
    pub chapter_index: usize,
    pub current_map: String,
    pub completed: bool,
    pub visited: Vec<String>,
    pub card: Option<ChapterCard>,
    pub save_path: PathBuf,
    pub pending: Option<PendingCampaignStart>,
    pub credits_triggered: bool,
}

impl CampaignState {
    pub fn new(content_root: Option<&Path>, save_override: Option<&Path>) -> Self {
        let campaign = content_root
            .map(engine_campaign::load_campaign)
            .unwrap_or_else(fallback_campaign);
        let save_path = save_override
            .map(Path::to_path_buf)
            .unwrap_or_else(default_save_path);
        Self {
            campaign,
            active: false,
            chapter_index: 0,
            current_map: String::new(),
            completed: false,
            visited: Vec::new(),
            card: None,
            save_path,
            pending: None,
            credits_triggered: false,
        }
    }

    /// Offline state with no fixed save file interaction (used by tests that
    /// construct an [`crate::App`] but never enter the campaign).
    #[cfg(test)]
    pub fn offline() -> Self {
        Self::new(None, None)
    }

    pub fn load_progress(&self) -> Option<CampaignProgress> {
        let progress = CampaignProgress::load_from_path(&self.save_path).ok()?;
        progress.normalized(&self.campaign)
    }

    pub fn has_save(&self) -> bool {
        self.load_progress().is_some()
    }

    /// Short describe label for the CONTINUE menu row (`map (chapter)`).
    pub fn save_summary(&self) -> Option<String> {
        let progress = self.load_progress()?;
        let chapter = self
            .campaign
            .chapter_for_map(&progress.map)
            .map(|c| format!("CH {} {}", c.id.to_ascii_uppercase(), c.title))
            .unwrap_or_else(|| "campaign".to_string());
        if progress.completed {
            Some(format!("{}  [COMPLETE]", chapter))
        } else {
            Some(format!("{}  ({})", chapter, progress.map))
        }
    }

    pub fn progress(&self) -> CampaignProgress {
        CampaignProgress {
            chapter_id: self
                .campaign
                .chapter_by_ordinal(self.chapter_index + 1)
                .map(|c| c.id.clone())
                .unwrap_or_else(|| "1".to_string()),
            chapter_index: self.chapter_index,
            map: self.current_map.clone(),
            completed: self.completed,
            visited: self.visited.clone(),
        }
    }

    pub fn save_progress(&self) -> Result<(), String> {
        if !self.active || self.current_map.is_empty() {
            return Ok(());
        }
        self.progress().save_to_path(&self.save_path).map_err(|e| {
            format!(
                "failed to write campaign save {}: {e}",
                self.save_path.display()
            )
        })
    }

    /// True when `map_label` is the campaign's opening map (Chapter 1 /
    /// Point Insertion, `d1_trainstation_01`). The HL2 Chapter 1 start
    /// loadout (no weapons, no HEV suit/health HUD) applies only there.
    pub fn is_campaign_start_map(&self, map_label: &str) -> bool {
        let canonical = self
            .campaign
            .canonical_map_name(map_label)
            .unwrap_or(map_label);
        self.campaign
            .chapters
            .first()
            .is_some_and(|chapter| chapter.start_map.eq_ignore_ascii_case(canonical))
            || canonical.eq_ignore_ascii_case("d1_trainstation_01")
    }

    /// Build the title card for a map/chapter.
    pub fn make_card(campaign: &Campaign, map_label: &str, chapter_index: usize) -> ChapterCard {
        let map_name = campaign.canonical_map_name(map_label).unwrap_or(map_label);
        if campaign.is_credits(map_name) {
            return ChapterCard::new("THE END", "CREDITS", "HALF-LIFE 2");
        }
        match campaign.chapter_by_ordinal(chapter_index + 1) {
            Some(chapter) => ChapterCard::new(
                format!("CHAPTER {}", chapter.id.to_ascii_uppercase()),
                chapter.title.clone(),
                map_name.to_string(),
            ),
            None => ChapterCard::new("HALF-LIFE 2", map_name.to_string(), String::new()),
        }
    }

    /// Update campaign state when a map has finished loading. `pending`
    /// starts a new session (new game/continue/chapter select); otherwise an
    /// already-active campaign tracks change-level transitions.
    pub fn on_map_installed(&mut self, map_label: &str, flow: &MapFlow) {
        let canonical_map = self
            .campaign
            .canonical_map_name(map_label)
            .map(str::to_string);
        let map_label = canonical_map.as_deref().unwrap_or(map_label);
        let pending = self.pending.take();
        let mut starting_session = false;
        let mut show_card = false;
        if let Some(pending) = pending {
            if !self.campaign.is_campaign_map(map_label) {
                self.active = false;
                self.card = None;
                return;
            }
            starting_session = true;
            show_card = pending.show_card;
            self.active = true;
            self.completed = false;
            self.credits_triggered = false;
            self.visited = pending.visited_seed.unwrap_or_default();
            self.chapter_index = pending.chapter_hint.unwrap_or(0);
            self.current_map.clear();
        } else if !self.active {
            return;
        } else if !self.campaign.is_campaign_map(map_label) {
            self.active = false;
            self.card = None;
            return;
        }

        let previous_chapter = self.chapter_index;
        let new_chapter = self
            .campaign
            .chapter_index_for_map(map_label)
            .unwrap_or(previous_chapter);
        let chapter_changed = self.current_map.is_empty() || new_chapter != previous_chapter;
        self.chapter_index = new_chapter;
        self.current_map = map_label.to_string();
        if self
            .visited
            .last()
            .is_none_or(|last| !last.eq_ignore_ascii_case(map_label))
        {
            self.visited.push(map_label.to_string());
        }
        let credits = self.campaign.is_credits(map_label);
        if credits || flow.has_game_end || flow.has_endgame {
            self.completed = true;
        }
        if starting_session && show_card || chapter_changed || credits {
            self.card = Some(Self::make_card(
                &self.campaign,
                map_label,
                self.chapter_index,
            ));
        }
        let _ = self.save_progress();
    }

    /// Advance the chapter card timer; drops the card when finished.
    pub fn tick(&mut self, dt: f32) {
        if let Some(card) = &mut self.card {
            card.tick(dt);
            if card.done() {
                self.card = None;
            }
        }
    }

    /// Leave campaign playback for the main menu (keeps the save file).
    pub fn on_enter_menu(&mut self) {
        self.active = false;
        self.card = None;
        self.pending = None;
        self.credits_triggered = false;
    }
}

/// True when an entity output event represents HL2's ending credits trigger
/// (`env_credits.OnCreditsDone`).
pub fn credits_done_event(caller_name: &str, output: &str) -> bool {
    output.trim().eq_ignore_ascii_case("OnCreditsDone")
        && caller_name.to_ascii_lowercase().contains("env_credits")
}

/// Target map to load when `env_credits.OnCreditsDone` fires in
/// `current_map`. The credits map itself returns `None` so its own rollout
/// completion returns to the menu instead of reloading credits.
pub fn credits_rollout_target<'a>(campaign: &'a Campaign, current_map: &str) -> Option<&'a str> {
    if current_map.trim().is_empty() || campaign.is_credits(current_map) {
        return None;
    }
    campaign.credits_map()
}

/// Scan a gameplay event log for the ending credits trigger.
pub fn credits_done_in_gameplay(gameplay: &crate::gameplay::Gameplay) -> bool {
    gameplay.event_log().iter().rev().any(|event| {
        matches!(
            event,
            crate::gameplay::GameplayEvent::EntityOutput {
                caller_name,
                output,
                ..
            } if credits_done_event(caller_name, output)
        )
    })
}

impl crate::App {
    /// Start a campaign session (new game/continue/chapter select) and load
    /// its first map. Returns the load error (if any) with campaign state
    /// rolled back to inactive-on-failure.
    pub(crate) fn start_campaign(&mut self, start: CampaignStart) -> Result<(), String> {
        if self.campaign.campaign.chapters.is_empty() {
            return Err("no campaign chapters available".to_string());
        }
        let (map, chapter_hint, show_card, visited_seed) = match start {
            CampaignStart::New => {
                let map = self
                    .campaign
                    .campaign
                    .chapters
                    .first()
                    .map(|c| c.start_map.clone())
                    .unwrap_or_else(|| "d1_trainstation_01".to_string());
                (map, Some(0), true, None)
            }
            CampaignStart::Continue => {
                if let Some(saved) = self.campaign.load_progress()
                    && !saved.completed
                {
                    let hint = self
                        .campaign
                        .campaign
                        .chapter_index_for_map(&saved.map)
                        .or(Some(saved.chapter_index));
                    (saved.map, hint, true, Some(saved.visited))
                } else {
                    let map = self
                        .campaign
                        .campaign
                        .chapters
                        .first()
                        .map(|c| c.start_map.clone())
                        .unwrap_or_else(|| "d1_trainstation_01".to_string());
                    (map, Some(0), true, None)
                }
            }
            CampaignStart::Chapter(index) => {
                let count = self.campaign.campaign.chapters.len();
                let index = index.min(count.saturating_sub(1));
                let map = self
                    .campaign
                    .campaign
                    .chapter_by_ordinal(index + 1)
                    .map(|c| c.start_map.clone())
                    .ok_or_else(|| "invalid chapter index".to_string())?;
                (map, Some(index), true, None)
            }
        };
        // HL2 Chapter 1 campaign flow starts with no weapons, no reserve
        // ammo and no HEV suit/health HUD. Sandbox `--map`/map-select loads
        // keep the usable sandbox loadout; later-chapter starts keep the
        // existing loadout behaviour.
        if self.campaign.is_campaign_start_map(&map) {
            self.reset_campaign_combat_start();
        }
        self.campaign.pending = Some(PendingCampaignStart {
            chapter_hint,
            show_card,
            visited_seed,
        });
        let result = if self.renderer.is_none() {
            // Headless callers (tests/headless campaign flows) keep the
            // deterministic synchronous destination load.
            self.load_runtime_map_sync(&map).map(|()| {
                self.in_main_menu = false;
                self.ui.in_main_menu = false;
                self.ui.menu.close();
                self.ui.hud.visible = true;
                self.ui.clear_error_banner();
            })
        } else {
            self.start_runtime_map_load(&map, true)
        };
        match result {
            Ok(()) => Ok(()),
            Err(e) => {
                self.campaign.pending = None;
                Err(e)
            }
        }
    }

    /// Called from `apply_loaded_map` after a map is installed so campaign
    /// transitions / initial starts update chapter cards and the save file.
    pub(crate) fn campaign_on_map_loaded(&mut self, map_label: &str, flow: &MapFlow) {
        let starting_session = self.campaign.pending.is_some();
        self.campaign.on_map_installed(map_label, flow);
        if starting_session {
            // Campaign Chapter 1 starts without the HEV suit; later chapter
            // starts are suit-equipped with full aux. In-session map
            // transitions keep the carried suit state via CombatCarry.
            self.combat
                .reset_suit_for_campaign(self.campaign.chapter_index);
            self.sync_combat_hud_fields();
        }
        self.refresh_campaign_menu_entries();
    }

    /// Called once after the initial windowed map is installed when launched
    /// with `--campaign` / `--chapter N`.
    pub(crate) fn begin_initial_campaign(
        &mut self,
        map_label: &str,
        chapter_hint: Option<usize>,
        flow: &MapFlow,
    ) {
        if chapter_hint == Some(0) && self.campaign.is_campaign_start_map(map_label) {
            self.reset_campaign_combat_start();
        }
        self.campaign.pending = Some(PendingCampaignStart {
            chapter_hint,
            show_card: true,
            visited_seed: None,
        });
        self.campaign_on_map_loaded(map_label, flow);
    }

    /// Reset the live combat/loadout/viewmodel/HUD to HL2's Chapter 1
    /// campaign start state (no weapons selectable, no reserve ammo, no
    /// HEV suit/health HUD). Internal health/alive bookkeeping stays full.
    pub(crate) fn reset_campaign_combat_start(&mut self) {
        self.leave_gravity_gun();
        let god = self.combat.god() || self.ui.god;
        self.combat.reset_campaign_start(god);
        let snapshot = self.combat.snapshot();
        self.viewmodel.update(0.0, &snapshot);
        self.sync_combat_hud_fields();
        self.combat.clear_inputs();
        self.combat.set_spawn(
            self.player.state.position,
            self.player.pitch,
            self.player.yaw,
        );
    }

    /// Refresh the Campaign menu labels (chapter titles + CONTINUE summary).
    pub(crate) fn refresh_campaign_menu_entries(&mut self) {
        let entries = menu_entries_for(
            &self.campaign.campaign,
            self.campaign.save_summary().as_deref(),
        );
        let has_save = self.campaign.has_save();
        self.ui.set_campaign_list(entries, has_save);
    }

    /// Tick the chapter card timer (called once per frame).
    pub(crate) fn campaign_tick(&mut self, dt: f32) {
        self.campaign.tick(dt);
    }

    /// Trigger the credits map transition after `env_credits.OnCreditsDone`
    /// fires in the last story map.
    pub(crate) fn poll_campaign_credits(&mut self) {
        if !self.campaign.active
            || self.campaign.credits_triggered
            || self.transition.is_some()
            || self.in_main_menu
        {
            return;
        }
        let fired = self.gameplay.as_ref().is_some_and(credits_done_in_gameplay);
        if fired {
            self.campaign.credits_triggered = true;
            if let Some(credits) =
                credits_rollout_target(&self.campaign.campaign, &self.campaign.current_map)
            {
                let target = credits.to_string();
                eprintln!("[campaign] env_credits OnCreditsDone -> {}", target);
                self.ui
                    .log_info(format!("campaign complete: loading {target}"));
                self.begin_changelevel(&target, "");
            } else if !self
                .campaign
                .campaign
                .is_credits(&self.campaign.current_map)
            {
                // Mods/campaigns without a credits map still complete.
                self.campaign.completed = true;
                let _ = self.campaign.save_progress();
            }
        }
    }

    /// Draw the active chapter card into `draw` when in gameplay (not over
    /// the main menu, pause menu or console).
    pub(crate) fn draw_campaign_card(&self, draw: &mut DrawList, width: u32, height: u32) {
        if self.in_main_menu || self.ui.menu.active || self.ui.console.open {
            return;
        }
        if let Some(card) = &self.campaign.card {
            card.draw_with_skin(&self.ui.skin, draw, width, height);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gameplay::GameplayEvent;
    use engine_campaign::{MapFlow, fallback_campaign};

    fn temp_save_path(tag: &str) -> PathBuf {
        std::env::temp_dir()
            .join(format!(
                "source-rs-campaign-test-{tag}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ))
            .join("campaign.json")
    }

    #[test]
    fn chapter_card_alpha_fades_and_tick_dismisses() {
        let mut card = ChapterCard::new("CHAPTER 1", "POINT INSERTION", "d1_trainstation_01");
        assert_eq!(card.alpha(), 0.0);
        card.tick(0.1);
        assert!(card.alpha() > 0.0 && card.alpha() < 1.0);
        card.tick(0.25);
        card.tick(0.25);
        assert!((card.alpha() - 1.0).abs() < 1e-4);
        for _ in 0..20 {
            card.tick(0.25);
        }
        assert_eq!(card.alpha(), 0.0);
        assert!(card.done());
        // Drawing produces UI vertices while visible, none when finished.
        let mut visible = ChapterCard::new("THE END", "CREDITS", "HALF-LIFE 2");
        visible.tick(1.0);
        let mut draw = DrawList::new();
        visible.draw(&mut draw, 1280, 720);
        assert!(draw.vertex_count() > 50);
        let mut done = ChapterCard::new("X", "Y", "Z");
        done.elapsed = done.duration + 1.0;
        let mut draw_done = DrawList::new();
        done.draw(&mut draw_done, 1280, 720);
        assert_eq!(draw_done.vertex_count(), 0);
    }

    #[test]
    fn menu_entries_include_new_continue_and_chapter_titles() {
        let campaign = fallback_campaign();
        let entries = menu_entries_for(&campaign, None);
        assert_eq!(entries.len(), campaign.chapters.len() + 2);
        assert_eq!(entries[0], "NEW GAME");
        assert_eq!(entries[1], "CONTINUE  (no save)");
        assert!(entries[2].contains("CHAPTER 1"));
        assert!(entries[2].contains("POINT INSERTION"));
        assert!(entries[3].contains("CHAPTER 2"));
        assert!(entries[11].contains("9A"));
        assert!(entries[11].contains("ENTANGLEMENT"));
        assert!(entries.last().unwrap().contains("CREDITS"));
        let saved = menu_entries_for(&campaign, Some("CH 4 WATER HAZARD (d1_canals_06)"));
        assert_eq!(saved[1], "CONTINUE  CH 4 WATER HAZARD (d1_canals_06)");
    }

    #[test]
    fn chapter_9a_card_and_progress_persist_chapter_id() {
        let save = temp_save_path("9a");
        let mut state = CampaignState::new(None, Some(&save));
        state.pending = Some(PendingCampaignStart {
            chapter_hint: Some(9),
            show_card: true,
            visited_seed: None,
        });
        state.on_map_installed("d2_prison_06", &MapFlow::default());
        assert!(state.active);
        assert_eq!(state.chapter_index, 9);
        assert_eq!(state.current_map, "d2_prison_06");
        let card = state.card.as_ref().expect("chapter 9a card");
        assert_eq!(card.heading, "CHAPTER 9A");
        assert_eq!(card.title, "ENTANGLEMENT");
        assert_eq!(card.subtitle, "d2_prison_06");
        let progress = state.load_progress().expect("saved progress");
        assert_eq!(progress.chapter_id, "9a");
        assert_eq!(progress.chapter_index, 9);
        assert_eq!(progress.map, "d2_prison_06");
        // Moving to the next map in chapter 9a keeps the chapter identity.
        state.card = None;
        state.on_map_installed("d2_prison_07", &MapFlow::default());
        assert_eq!(state.chapter_index, 9);
        assert_eq!(state.progress().chapter_id, "9a");
        assert!(state.card.is_none());
        let _ = std::fs::remove_dir_all(save.parent().unwrap());
    }

    #[test]
    fn campaign_progression_cards_save_and_credits_completion() {
        let save = temp_save_path("progress");
        let mut state = CampaignState::new(None, Some(&save));
        assert!(!state.active);
        // Non-campaign map load does not activate.
        state.on_map_installed("background01", &MapFlow::default());
        assert!(!state.active);

        // New campaign session at chapter 1 start.
        state.pending = Some(PendingCampaignStart {
            chapter_hint: Some(0),
            show_card: true,
            visited_seed: None,
        });
        state.on_map_installed("d1_trainstation_01", &MapFlow::default());
        assert!(state.active);
        assert_eq!(state.chapter_index, 0);
        assert_eq!(state.current_map, "d1_trainstation_01");
        assert_eq!(
            state.card.as_ref().map(|c| c.heading.as_str()),
            Some("CHAPTER 1")
        );
        assert_eq!(
            state.card.as_ref().map(|c| c.title.as_str()),
            Some("POINT INSERTION")
        );
        let saved = CampaignProgress::load_from_path(&save).expect("save written");
        assert_eq!(saved.map, "d1_trainstation_01");
        assert_eq!(saved.chapter_id, "1");
        assert_eq!(saved.visited, vec!["d1_trainstation_01"]);

        // Same-chapter transition: no new card, visited grows.
        state.card = None;
        state.on_map_installed("d1_trainstation_02", &MapFlow::default());
        assert!(state.card.is_none());
        assert_eq!(state.visited.len(), 2);

        // Cross chapter boundary (chapter 2 starts at d1_trainstation_05).
        state.on_map_installed("d1_trainstation_05", &MapFlow::default());
        assert_eq!(state.chapter_index, 1);
        assert_eq!(
            state.card.as_ref().map(|c| c.heading.as_str()),
            Some("CHAPTER 2")
        );
        assert_eq!(
            state.card.as_ref().map(|c| c.title.as_str()),
            Some("\"A RED LETTER DAY\"")
        );
        // Continue start uses saved map/chapter/visited seed.
        let progress = state.load_progress().expect("load save");
        assert_eq!(progress.map, "d1_trainstation_05");
        assert_eq!(progress.chapter_index, 1);
        assert_eq!(progress.visited.len(), 3);

        // Credits map completes campaign and shows end card.
        state.on_map_installed("credits", &MapFlow::default());
        assert!(state.completed);
        assert!(state.load_progress().unwrap().completed);
        assert_eq!(
            state.card.as_ref().map(|c| c.heading.as_str()),
            Some("THE END")
        );
        assert_eq!(
            state.card.as_ref().map(|c| c.title.as_str()),
            Some("CREDITS")
        );
        assert!(state.save_summary().unwrap().contains("COMPLETE"));

        // Leaving to menu deactivates session (save remains).
        state.on_enter_menu();
        assert!(!state.active);
        assert!(state.card.is_none());
        assert!(state.has_save());

        let _ = std::fs::remove_dir_all(save.parent().unwrap());
    }

    #[test]
    fn game_end_entity_marks_campaign_complete() {
        let save = temp_save_path("end");
        let mut state = CampaignState::new(None, Some(&save));
        state.pending = Some(PendingCampaignStart {
            chapter_hint: Some(0),
            show_card: false,
            visited_seed: None,
        });
        state.on_map_installed("d3_breen_01", &MapFlow::default());
        assert!(!state.completed);
        state.on_map_installed(
            "d3_breen_01",
            &MapFlow {
                has_game_end: true,
                ..Default::default()
            },
        );
        assert!(state.completed);
        let _ = std::fs::remove_dir_all(save.parent().unwrap());
    }

    #[test]
    fn real_hl2_content_campaign_flow_menu_and_chapter_cards() {
        let Some(root) = std::env::var_os("HL2_DIR").map(PathBuf::from) else {
            return;
        };
        let campaign = engine_campaign::load_campaign(&root);
        assert_eq!(campaign.chapters.len(), 15);
        assert_eq!(campaign.map_order.len(), 69);
        assert_eq!(campaign.chapters[0].title, "POINT INSERTION");
        assert_eq!(campaign.chapters[3].title, "WATER HAZARD");
        assert_eq!(campaign.chapters[3].start_map, "d1_canals_06");
        let entries = menu_entries_for(&campaign, None);
        assert_eq!(entries.len(), 17);
        assert_eq!(entries[0], "NEW GAME");
        assert!(entries[1].contains("CONTINUE"));
        // Start at chapter 4 via chapter hint; card title comes from shipped
        // hl2_english.txt parsed through the real content root.
        let save = temp_save_path("hl2flow");
        let mut state = CampaignState::new(Some(&root), Some(&save));
        state.pending = Some(PendingCampaignStart {
            chapter_hint: Some(3),
            show_card: true,
            visited_seed: None,
        });
        state.on_map_installed("d1_canals_06", &MapFlow::default());
        assert!(state.active);
        assert_eq!(state.chapter_index, 3);
        let card = state.card.as_ref().expect("chapter card");
        assert_eq!(card.heading, "CHAPTER 4");
        assert_eq!(card.title, "WATER HAZARD");
        assert_eq!(card.subtitle, "d1_canals_06");
        let summary = state.save_summary().expect("save summary");
        let entries = menu_entries_for(&state.campaign, Some(&summary));
        assert!(entries[1].starts_with("CONTINUE  CH 4 WATER HAZARD"));
        let credits_card = CampaignState::make_card(&campaign, "credits", 14);
        assert_eq!(credits_card.heading, "THE END");
        assert_eq!(credits_card.title, "CREDITS");
        let _ = std::fs::remove_dir_all(save.parent().unwrap());
    }

    #[test]
    fn saved_progress_is_normalized_on_load_and_map_labels() {
        let save = temp_save_path("normalize");
        std::fs::create_dir_all(save.parent().unwrap()).expect("save dir");
        std::fs::write(
            &save,
            r#"{"version":1,"chapter_id":"1","chapter_index":0,"map":"D1_TRAINSTATION_05.BSP","completed":false,"visited":["d1_trainstation_01","bogus_map"]}"#,
        )
        .expect("write save");
        let state = CampaignState::new(None, Some(&save));
        let progress = state.load_progress().expect("normalized save");
        assert_eq!(progress.map, "d1_trainstation_05");
        assert_eq!(progress.chapter_id, "2");
        assert_eq!(progress.chapter_index, 1);
        assert_eq!(
            progress.visited,
            vec!["d1_trainstation_01", "d1_trainstation_05"]
        );
        assert!(state.save_summary().unwrap().contains("CH 2"));

        // Map labels with case/suffix are canonicalized into card/state/save.
        let mut state = CampaignState::new(None, Some(&save));
        state.pending = Some(PendingCampaignStart {
            chapter_hint: None,
            show_card: true,
            visited_seed: None,
        });
        state.on_map_installed("D1_TRAINSTATION_05.BSP", &MapFlow::default());
        assert_eq!(state.current_map, "d1_trainstation_05");
        assert_eq!(state.chapter_index, 1);
        let card = state.card.as_ref().expect("card");
        assert_eq!(card.subtitle, "d1_trainstation_05");
        assert_eq!(card.heading, "CHAPTER 2");
        let _ = std::fs::remove_dir_all(save.parent().unwrap());
    }

    #[test]
    fn campaign_start_map_detection_and_loadout_gate() {
        let campaign = fallback_campaign();
        let start_map = campaign
            .chapters
            .first()
            .map(|chapter| chapter.start_map.clone())
            .unwrap_or_default();
        let state = CampaignState::new(None, None);
        assert!(
            state.is_campaign_start_map(&start_map.to_ascii_uppercase()),
            "chapter 1 start map canonicalizes case-insensitively"
        );
        assert!(state.is_campaign_start_map("d1_trainstation_01"));
        assert!(state.is_campaign_start_map("D1_TRAINSTATION_01.BSP"));
        assert!(!state.is_campaign_start_map("d1_trainstation_02"));
        assert!(!state.is_campaign_start_map("d1_trainstation_05"));
    }

    #[test]
    fn credits_done_event_matching() {
        assert!(credits_done_event("credits[env_credits]", "OnCreditsDone"));
        assert!(credits_done_event("env_credits", "oncreditsdone"));
        assert!(credits_done_event(
            "credits[env_credits]",
            " OnCreditsDone "
        ));
        assert!(!credits_done_event("credits[env_credits]", "OnTrigger"));
        assert!(!credits_done_event("relay[logic_relay]", "OnCreditsDone"));
        let campaign = fallback_campaign();
        assert_eq!(
            credits_rollout_target(&campaign, "d3_breen_01"),
            Some("credits")
        );
        assert_eq!(credits_rollout_target(&campaign, "credits"), None);
        assert_eq!(credits_rollout_target(&campaign, "CREDITS.BSP"), None);
        assert_eq!(credits_rollout_target(&campaign, ""), None);
        // Keep GameplayEvent import used in this module for the scan helper.
        let _ = GameplayEvent::ChangeLevel {
            map: "credits".into(),
            landmark: String::new(),
        };
    }
}
