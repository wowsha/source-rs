//! Main menu / pause menu / map & chapter select / options: state, layout,
//! input and VGUI-styled drawing. Pure CPU state so navigation is fully
//! testable without a window.

use std::sync::OnceLock;

use crate::draw::{Color, DrawList, Rect};
use crate::ui_scale;
use crate::vgui::layout::LayoutContext;
use crate::vgui::{ButtonState, HAlign, ResDocument, VAlign, VguiSkin, localize_label};

/// Main-menu entries in order.
pub const MAIN_ITEMS: [&str; 5] = ["PLAY", "CHAPTER SELECT", "MAP SELECT", "OPTIONS", "QUIT"];
/// Pause-menu entries in order.
pub const PAUSE_ITEMS: [&str; 4] = ["RESUME", "OPTIONS", "QUIT TO MENU", "QUIT GAME"];
/// Number of map rows visible in the map-select list before scrolling.
pub const MAP_VISIBLE_ROWS: usize = 12;
/// Options pages/tabs in display order.
pub const OPTION_PAGES: [&str; 4] = ["VIDEO", "EFFECTS", "HUD", "AUDIO"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuScreen {
    Main,
    Campaign,
    Maps,
    Options,
    Pause,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuKey {
    Up,
    Down,
    Left,
    Right,
    Enter,
    Escape,
    PageUp,
    PageDown,
    Home,
    End,
    Tab,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MenuOption {
    pub id: &'static str,
    pub label: &'static str,
    pub value: String,
    /// Options tab/page this row belongs to (`VIDEO`, `EFFECTS`, `HUD`,
    /// `AUDIO`).
    pub page: &'static str,
    /// Normalized slider position `0..=1` for slider controls.
    pub fraction: Option<f32>,
}

impl MenuOption {
    /// True for options rendered as continuous sliders.
    pub fn is_slider(&self) -> bool {
        matches!(self.id, "exposure" | "lightmap_scale" | "volume")
    }

    /// True for options rendered as checkboxes/toggles.
    pub fn is_toggle(&self) -> bool {
        matches!(
            self.id,
            "particles"
                | "sprites"
                | "fps_counter"
                | "hud"
                | "crosshair"
                | "viewmodel"
                | "snd_mute"
        )
    }

    /// True for options rendered as dropdown/choice controls.
    pub fn is_choice(&self) -> bool {
        self.id == "lighting_mode"
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MenuAction {
    StartGame,
    NewCampaign,
    ContinueCampaign,
    StartChapter(usize),
    LoadMap(String),
    Resume,
    QuitToMenu,
    Quit,
    AdjustOption { id: &'static str, delta: i32 },
    SetOptionFraction { id: &'static str, fraction: f32 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct MenuHit {
    pub index: usize,
    pub rect: Rect,
}

/// Screen-space layout of the active menu (computed from the viewport and
/// menu state, shared by drawing and mouse hit-testing).
#[derive(Debug, Clone, PartialEq)]
pub struct MenuLayout {
    pub screen: MenuScreen,
    pub scale: u32,
    pub panel: Rect,
    pub title_pos: (f32, f32),
    pub title_scale: u32,
    pub items: Vec<MenuHit>,
    pub back: Option<Rect>,
    pub list_area: Option<Rect>,
    pub item_x: f32,
    pub item_w: f32,
    pub item_start_y: f32,
    pub item_step: f32,
    pub item_height: f32,
    /// Options-page tab hit rectangles (empty on other screens).
    pub tabs: Vec<MenuHit>,
    /// Control sub-rectangles aligned with `items` on the Options screen.
    pub option_controls: Vec<Rect>,
}

#[derive(Debug, Clone)]
pub struct MenuState {
    pub active: bool,
    pub screen: MenuScreen,
    pub main_selected: usize,
    pub pause_selected: usize,
    pub map_list: Vec<String>,
    pub map_selected: usize,
    pub map_scroll: usize,
    /// Campaign screen rows: index 0 = NEW GAME, index 1 = CONTINUE, then
    /// chapter labels (title + start map) in chapter order.
    pub campaign_list: Vec<String>,
    pub campaign_has_save: bool,
    pub campaign_selected: usize,
    pub campaign_scroll: usize,
    pub options: Vec<MenuOption>,
    pub option_selected: usize,
    pub map_name: Option<String>,
    back_screen: MenuScreen,
    back_hovered: bool,
}

impl Default for MenuState {
    fn default() -> Self {
        Self::new()
    }
}

impl MenuState {
    pub fn new() -> Self {
        Self {
            active: false,
            screen: MenuScreen::Main,
            main_selected: 0,
            pause_selected: 0,
            map_list: Vec::new(),
            map_selected: 0,
            map_scroll: 0,
            campaign_list: Vec::new(),
            campaign_has_save: false,
            campaign_selected: 0,
            campaign_scroll: 0,
            options: Vec::new(),
            option_selected: 0,
            map_name: None,
            back_screen: MenuScreen::Main,
            back_hovered: false,
        }
    }

    pub fn set_maps(&mut self, maps: Vec<String>) {
        self.map_list = maps;
        self.map_selected = self.map_selected.min(self.map_list.len().saturating_sub(1));
        self.map_scroll = self.map_scroll.min(self.map_scroll_max());
        self.ensure_map_visible();
    }

    pub fn set_campaign_list(&mut self, entries: Vec<String>, has_save: bool) {
        self.campaign_list = entries;
        self.campaign_has_save = has_save;
        self.campaign_selected = self
            .campaign_selected
            .min(self.campaign_list.len().saturating_sub(1));
        self.campaign_scroll = self
            .campaign_scroll
            .min(self.campaign_list.len().saturating_sub(MAP_VISIBLE_ROWS));
        self.ensure_campaign_visible();
    }

    pub fn set_options(&mut self, options: Vec<MenuOption>) {
        self.options = options;
        self.option_selected = self
            .option_selected
            .min(self.options.len().saturating_sub(1));
    }

    pub fn set_map_name(&mut self, name: Option<String>) {
        self.map_name = name;
    }

    pub fn open_main(&mut self) {
        self.active = true;
        self.screen = MenuScreen::Main;
        self.main_selected = self.main_selected.min(MAIN_ITEMS.len() - 1);
        self.back_hovered = false;
    }

    pub fn open_pause(&mut self) {
        self.active = true;
        self.screen = MenuScreen::Pause;
        self.pause_selected = self.pause_selected.min(PAUSE_ITEMS.len() - 1);
        self.back_hovered = false;
    }

    pub fn close(&mut self) {
        self.active = false;
        self.back_hovered = false;
    }

    fn open_maps(&mut self) {
        self.back_screen = self.screen;
        self.screen = MenuScreen::Maps;
        self.back_hovered = false;
        self.map_selected = self.map_selected.min(self.map_list.len().saturating_sub(1));
        self.ensure_map_visible();
    }

    fn open_campaign(&mut self) {
        self.back_screen = self.screen;
        self.screen = MenuScreen::Campaign;
        self.back_hovered = false;
        self.campaign_selected = self
            .campaign_selected
            .min(self.campaign_list.len().saturating_sub(1));
        self.ensure_campaign_visible();
    }

    fn campaign_scroll_max(&self) -> usize {
        self.campaign_list.len().saturating_sub(MAP_VISIBLE_ROWS)
    }

    fn ensure_campaign_visible(&mut self) {
        self.campaign_scroll = self.campaign_scroll.min(self.campaign_scroll_max());
        if self.campaign_list.is_empty() {
            self.campaign_selected = 0;
            self.campaign_scroll = 0;
            return;
        }
        if self.campaign_selected < self.campaign_scroll {
            self.campaign_scroll = self.campaign_selected;
        } else if self.campaign_selected >= self.campaign_scroll + MAP_VISIBLE_ROWS {
            self.campaign_scroll = self.campaign_selected + 1 - MAP_VISIBLE_ROWS;
        }
        self.campaign_scroll = self.campaign_scroll.min(self.campaign_scroll_max());
    }

    fn open_options(&mut self) {
        self.back_screen = self.screen;
        self.screen = MenuScreen::Options;
        self.back_hovered = false;
        self.option_selected = self
            .option_selected
            .min(self.options.len().saturating_sub(1));
    }

    fn go_back(&mut self) {
        match self.screen {
            MenuScreen::Campaign | MenuScreen::Maps | MenuScreen::Options => {
                self.screen = self.back_screen;
                self.back_hovered = false;
            }
            MenuScreen::Main | MenuScreen::Pause => {}
        }
    }

    fn map_scroll_max(&self) -> usize {
        self.map_list.len().saturating_sub(MAP_VISIBLE_ROWS)
    }

    fn ensure_map_visible(&mut self) {
        self.map_scroll = self.map_scroll.min(self.map_scroll_max());
        if self.map_list.is_empty() {
            self.map_selected = 0;
            self.map_scroll = 0;
            return;
        }
        if self.map_selected < self.map_scroll {
            self.map_scroll = self.map_selected;
        } else if self.map_selected >= self.map_scroll + MAP_VISIBLE_ROWS {
            self.map_scroll = self.map_selected + 1 - MAP_VISIBLE_ROWS;
        }
        self.map_scroll = self.map_scroll.min(self.map_scroll_max());
    }

    /// Page of the currently selected option (defaults to the first page).
    pub fn current_option_page(&self) -> &'static str {
        self.options
            .get(self.option_selected)
            .map(|o| o.page)
            .unwrap_or(OPTION_PAGES[0])
    }

    fn select_option_page(&mut self, page: &str) {
        if let Some(idx) = self.options.iter().position(|o| o.page == page) {
            self.option_selected = idx;
        }
    }

    fn cycle_option_page(&mut self, delta: i32) {
        let Some(page) = self.options.get(self.option_selected).map(|o| o.page) else {
            return;
        };
        let cur = OPTION_PAGES.iter().position(|&p| p == page).unwrap_or(0) as i32;
        let len = OPTION_PAGES.len() as i32;
        for step in 1..=len {
            let idx = (cur + delta * step).rem_euclid(len) as usize;
            let candidate = OPTION_PAGES[idx];
            if self.options.iter().any(|o| o.page == candidate) {
                self.select_option_page(candidate);
                return;
            }
        }
    }

    /// Activate the currently selected item on the current screen (Enter or
    /// a mouse click).
    fn activate_selected(&mut self) -> Option<MenuAction> {
        match self.screen {
            MenuScreen::Main => match self.main_selected {
                0 => Some(MenuAction::StartGame),
                1 => {
                    self.open_campaign();
                    None
                }
                2 => {
                    self.open_maps();
                    None
                }
                3 => {
                    self.open_options();
                    None
                }
                4 => Some(MenuAction::Quit),
                _ => None,
            },
            MenuScreen::Pause => match self.pause_selected {
                0 => Some(MenuAction::Resume),
                1 => {
                    self.open_options();
                    None
                }
                2 => Some(MenuAction::QuitToMenu),
                3 => Some(MenuAction::Quit),
                _ => None,
            },
            MenuScreen::Campaign => match self.campaign_selected {
                0 => Some(MenuAction::NewCampaign),
                1 => {
                    if self.campaign_has_save {
                        Some(MenuAction::ContinueCampaign)
                    } else {
                        None
                    }
                }
                row => {
                    let chapter = row.checked_sub(2)?;
                    self.campaign_list
                        .get(row)
                        .map(|_| MenuAction::StartChapter(chapter))
                }
            },
            MenuScreen::Maps => self
                .map_list
                .get(self.map_selected)
                .cloned()
                .map(MenuAction::LoadMap),
            MenuScreen::Options => {
                self.options
                    .get(self.option_selected)
                    .map(|opt| MenuAction::AdjustOption {
                        id: opt.id,
                        delta: 1,
                    })
            }
        }
    }

    pub fn on_key(&mut self, key: MenuKey) -> Option<MenuAction> {
        if !self.active {
            return None;
        }
        self.back_hovered = false;
        match self.screen {
            MenuScreen::Main => match key {
                MenuKey::Up => {
                    self.main_selected =
                        (self.main_selected + MAIN_ITEMS.len() - 1) % MAIN_ITEMS.len();
                    None
                }
                MenuKey::Down => {
                    self.main_selected = (self.main_selected + 1) % MAIN_ITEMS.len();
                    None
                }
                MenuKey::Enter => self.activate_selected(),
                _ => None,
            },
            MenuScreen::Pause => match key {
                MenuKey::Up => {
                    self.pause_selected =
                        (self.pause_selected + PAUSE_ITEMS.len() - 1) % PAUSE_ITEMS.len();
                    None
                }
                MenuKey::Down => {
                    self.pause_selected = (self.pause_selected + 1) % PAUSE_ITEMS.len();
                    None
                }
                MenuKey::Enter => self.activate_selected(),
                MenuKey::Escape => Some(MenuAction::Resume),
                _ => None,
            },
            MenuScreen::Maps | MenuScreen::Campaign => {
                let campaign = self.screen == MenuScreen::Campaign;
                let len = if campaign {
                    self.campaign_list.len()
                } else {
                    self.map_list.len()
                };
                let selected = if campaign {
                    self.campaign_selected
                } else {
                    self.map_selected
                };
                let next = match key {
                    MenuKey::Up => selected.saturating_sub(1),
                    MenuKey::Down => (selected + 1).min(len.saturating_sub(1)),
                    MenuKey::PageUp => selected.saturating_sub(MAP_VISIBLE_ROWS),
                    MenuKey::PageDown => (selected + MAP_VISIBLE_ROWS).min(len.saturating_sub(1)),
                    MenuKey::Home => 0,
                    MenuKey::End => len.saturating_sub(1),
                    MenuKey::Enter => return self.activate_selected(),
                    MenuKey::Escape | MenuKey::Left => {
                        self.go_back();
                        return None;
                    }
                    _ => return None,
                };
                if campaign {
                    self.campaign_selected = next;
                    self.ensure_campaign_visible();
                } else {
                    self.map_selected = next;
                    self.ensure_map_visible();
                }
                None
            }
            MenuScreen::Options => match key {
                MenuKey::Up => {
                    if !self.options.is_empty() {
                        self.option_selected =
                            (self.option_selected + self.options.len() - 1) % self.options.len();
                    }
                    None
                }
                MenuKey::Down => {
                    if !self.options.is_empty() {
                        self.option_selected = (self.option_selected + 1) % self.options.len();
                    }
                    None
                }
                MenuKey::Tab => {
                    self.cycle_option_page(1);
                    None
                }
                MenuKey::PageUp => {
                    self.cycle_option_page(-1);
                    None
                }
                MenuKey::PageDown => {
                    self.cycle_option_page(1);
                    None
                }
                MenuKey::Left => {
                    self.options
                        .get(self.option_selected)
                        .map(|opt| MenuAction::AdjustOption {
                            id: opt.id,
                            delta: -1,
                        })
                }
                MenuKey::Right | MenuKey::Enter => {
                    self.options
                        .get(self.option_selected)
                        .map(|opt| MenuAction::AdjustOption {
                            id: opt.id,
                            delta: 1,
                        })
                }
                MenuKey::Escape => {
                    self.go_back();
                    None
                }
                _ => None,
            },
        }
    }

    pub fn layout(&self, width: u32, height: u32) -> MenuLayout {
        let scale_int = ui_scale(height);
        let s = (height as f32 / 480.0).max(0.5);
        let w = width as f32;
        let h = height as f32;
        match self.screen {
            MenuScreen::Main => {
                let step = 30.0 * s;
                let item_height = 22.0 * s;
                let item_x = (76.0 * s).max(w * 0.04);
                let item_w = (w * 0.32).max(260.0 * s).min(w - item_x - 16.0 * s);
                let start_y = (240.0 * s).min(h * 0.52);
                let items = (0..MAIN_ITEMS.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(item_x, start_y + i as f32 * step, item_w, item_height),
                    })
                    .collect();
                MenuLayout {
                    screen: self.screen,
                    scale: scale_int,
                    panel: Rect::new(0.0, 0.0, (w * 0.40).max(360.0 * s).min(w), h),
                    title_pos: (item_x, 145.0 * s),
                    title_scale: scale_int * 2,
                    items,
                    back: None,
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                    tabs: Vec::new(),
                    option_controls: Vec::new(),
                }
            }
            MenuScreen::Pause => {
                let panel_w = (w * 0.44).max(360.0 * s).min(w - 24.0);
                let panel_h = (h * 0.56).max(280.0 * s).min(h - 24.0);
                let panel = Rect::new((w - panel_w) * 0.5, (h - panel_h) * 0.5, panel_w, panel_h);
                let pad = 22.0 * s;
                let item_x = panel.x + pad;
                let item_w = panel.w - pad * 2.0;
                let step = 32.0 * s;
                let item_height = 24.0 * s;
                let start_y = panel.y + 72.0 * s;
                let items = (0..PAUSE_ITEMS.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(item_x, start_y + i as f32 * step, item_w, item_height),
                    })
                    .collect();
                MenuLayout {
                    screen: self.screen,
                    scale: scale_int,
                    panel,
                    title_pos: (panel.x + pad, panel.y + 20.0 * s),
                    title_scale: scale_int * 2,
                    items,
                    back: None,
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                    tabs: Vec::new(),
                    option_controls: Vec::new(),
                }
            }
            MenuScreen::Maps | MenuScreen::Campaign => {
                let campaign = self.screen == MenuScreen::Campaign;
                let panel = Rect::new(0.0, 0.0, w * if campaign { 0.82 } else { 0.60 }, h);
                let item_x = w * 0.06;
                let item_w = if campaign {
                    (panel.w * 0.66 - item_x).max(200.0)
                } else {
                    (panel.w * 0.84 - item_x).max(200.0)
                };
                let start_y = h * 0.22;
                let step = 21.0 * s;
                let item_height = 18.0 * s;
                let (list, scroll) = if campaign {
                    (&self.campaign_list, self.campaign_scroll)
                } else {
                    (&self.map_list, self.map_scroll)
                };
                let end = (scroll + MAP_VISIBLE_ROWS).min(list.len());
                let items = (scroll..end)
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(
                            item_x,
                            start_y + (i - scroll) as f32 * step,
                            item_w,
                            item_height,
                        ),
                    })
                    .collect();
                let list_area = Some(Rect::new(
                    item_x - 2.0 * s,
                    start_y - 4.0 * s,
                    item_w + 4.0 * s,
                    MAP_VISIBLE_ROWS as f32 * step + 4.0 * s,
                ));
                MenuLayout {
                    screen: self.screen,
                    scale: scale_int,
                    panel,
                    title_pos: (w * 0.06, h * 0.075),
                    title_scale: scale_int * 2,
                    items,
                    back: Some(Rect::new(
                        w * 0.06,
                        (h - 56.0 * s).max(h * 0.87),
                        130.0 * s,
                        20.0 * s,
                    )),
                    list_area,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                    tabs: Vec::new(),
                    option_controls: Vec::new(),
                }
            }
            MenuScreen::Options => {
                let panel_w = (w * 0.74).max(420.0 * s).min(w - 20.0);
                let panel_h = (h * 0.82).max(360.0 * s).min(h - 16.0);
                let panel = Rect::new((w - panel_w) * 0.5, (h - panel_h) * 0.5, panel_w, panel_h);
                let pad = 24.0 * s;
                let item_x = panel.x + pad;
                let item_w = panel.w - pad * 2.0;
                let tabs_y = panel.y + 62.0 * s;
                let tabs_h = 24.0 * s;
                let tab_w = ((item_w - 6.0 * s * 3.0) / 4.0).max(40.0);
                let tabs = (0..OPTION_PAGES.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(
                            item_x + i as f32 * (tab_w + 6.0 * s),
                            tabs_y,
                            tab_w,
                            tabs_h,
                        ),
                    })
                    .collect();
                let start_y = tabs_y + tabs_h + 22.0 * s;
                let step = 21.0 * s;
                let item_height = 18.0 * s;
                let page = self.current_option_page();
                let mut items = Vec::new();
                let mut option_controls = Vec::new();
                let control_w = (item_w * 0.40).max(150.0 * s);
                let mut row = 0usize;
                for (i, opt) in self.options.iter().enumerate() {
                    if opt.page != page {
                        continue;
                    }
                    let rect = Rect::new(item_x, start_y + row as f32 * step, item_w, item_height);
                    let control = Rect::new(rect.right() - control_w, rect.y, control_w, rect.h);
                    items.push(MenuHit { index: i, rect });
                    option_controls.push(control);
                    row += 1;
                }
                MenuLayout {
                    screen: self.screen,
                    scale: scale_int,
                    panel,
                    title_pos: (item_x, panel.y + 18.0 * s),
                    title_scale: scale_int * 2,
                    items,
                    back: Some(Rect::new(
                        item_x,
                        panel.bottom() - 34.0 * s,
                        120.0 * s,
                        20.0 * s,
                    )),
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                    tabs,
                    option_controls,
                }
            }
        }
    }

    /// Update hover/selection from a mouse position; returns true if a menu
    /// button was hit.
    pub fn on_mouse_move(&mut self, x: f32, y: f32, width: u32, height: u32) -> bool {
        if !self.active {
            return false;
        }
        let layout = self.layout(width, height);
        if layout.back.is_some_and(|r| r.contains(x, y)) {
            self.back_hovered = true;
            return true;
        }
        self.back_hovered = false;
        for hit in &layout.items {
            if hit.rect.contains(x, y) {
                match self.screen {
                    MenuScreen::Main => self.main_selected = hit.index,
                    MenuScreen::Pause => self.pause_selected = hit.index,
                    MenuScreen::Maps => self.map_selected = hit.index,
                    MenuScreen::Campaign => self.campaign_selected = hit.index,
                    MenuScreen::Options => self.option_selected = hit.index,
                }
                return true;
            }
        }
        false
    }

    /// Mouse-wheel scroll over the map list (moves selection + view by three
    /// rows per notch; positive `lines` scrolls up).
    pub fn on_scroll(&mut self, lines: f32) -> bool {
        if !self.active || !lines.is_finite() || lines == 0.0 {
            return false;
        }
        let step = if lines > 0.0 { -3 } else { 3 };
        match self.screen {
            MenuScreen::Maps if !self.map_list.is_empty() => {
                let last = self.map_list.len() as i32 - 1;
                self.map_selected = (self.map_selected as i32 + step).clamp(0, last) as usize;
                self.ensure_map_visible();
                true
            }
            MenuScreen::Campaign if !self.campaign_list.is_empty() => {
                let last = self.campaign_list.len() as i32 - 1;
                self.campaign_selected =
                    (self.campaign_selected as i32 + step).clamp(0, last) as usize;
                self.ensure_campaign_visible();
                true
            }
            _ => false,
        }
    }

    /// Click at a viewport position: hover-select then activate.
    pub fn on_click(&mut self, x: f32, y: f32, width: u32, height: u32) -> Option<MenuAction> {
        if !self.active {
            return None;
        }
        let layout = self.layout(width, height);
        if let Some(back) = layout.back {
            if back.contains(x, y) {
                self.go_back();
                return None;
            }
        }
        if self.screen == MenuScreen::Options {
            for tab in &layout.tabs {
                if tab.rect.contains(x, y) {
                    let page = OPTION_PAGES.get(tab.index).copied().unwrap_or("");
                    self.select_option_page(page);
                    return None;
                }
            }
        }
        for (pos, hit) in layout.items.iter().enumerate() {
            if !hit.rect.contains(x, y) {
                continue;
            }
            self.on_mouse_move(x, y, width, height);
            if self.screen == MenuScreen::Options {
                if let Some(opt) = self.options.get(hit.index) {
                    if opt.is_slider()
                        && let Some(control) = layout.option_controls.get(pos)
                        && control.contains(x, y)
                    {
                        let fraction = ((x - control.x) / control.w.max(1.0)).clamp(0.0, 1.0);
                        return Some(MenuAction::SetOptionFraction {
                            id: opt.id,
                            fraction,
                        });
                    }
                }
            }
            return self.activate_selected();
        }
        None
    }
}

fn fallback_skin() -> &'static VguiSkin {
    static SKIN: OnceLock<VguiSkin> = OnceLock::new();
    SKIN.get_or_init(VguiSkin::fallback)
}

fn draw_back_button_skin(
    skin: &VguiSkin,
    draw: &mut DrawList,
    rect: Rect,
    hovered: bool,
    height: u32,
) {
    skin.draw_button(
        draw,
        rect,
        height,
        "BACK",
        if hovered {
            ButtonState::Hovered
        } else {
            ButtonState::Normal
        },
        HAlign::Center,
    );
}

fn split_chapter_label(label: &str) -> (String, String) {
    let trimmed = label.trim();
    if let Some(rest) = trimmed.strip_prefix("CHAPTER ") {
        let mut parts = rest.splitn(2, char::is_whitespace);
        let num = parts.next().unwrap_or("").trim().to_string();
        let title = parts.next().unwrap_or("").trim().to_string();
        (format!("CHAPTER {num}"), title)
    } else {
        (String::new(), trimmed.to_string())
    }
}

fn chapter_texture_name(heading: &str) -> String {
    let num = heading
        .trim()
        .trim_start_matches("CHAPTER ")
        .trim()
        .to_ascii_lowercase();
    if num.is_empty() {
        "vgui/chapters/chapter1".to_string()
    } else {
        format!("vgui/chapters/chapter{num}")
    }
}

/// Draw the Chapter Select preview block, using the shipped
/// `NewGameChapterPanel.res` layout when available (fallback layout
/// otherwise).
fn draw_chapter_preview(
    skin: &VguiSkin,
    draw: &mut DrawList,
    preview: Rect,
    height: u32,
    chapter_label: &str,
    heading: &str,
    title: &str,
) {
    let s = LayoutContext::new(0, height).scale;
    skin.draw_panel(draw, preview, 1.0);
    draw.rect_outline(preview, s.max(1.0), skin.yellow().with_alpha(0.32));
    let res = skin
        .res("newgamechapterpanel")
        .cloned()
        .unwrap_or_else(|| ResDocument::parse(""));
    let ctx = LayoutContext {
        width: 480.0,
        height: 480.0,
        scale: 1.0,
    };
    let resolved = res.resolve(Rect::new(0.0, 0.0, 480.0, 480.0), &ctx);
    let chapter_tex_name = chapter_texture_name(heading);
    let chapter_tex = skin.texture(&chapter_tex_name).cloned();
    if resolved.is_empty() {
        // Fallback preview: chapter thumbnail + heading/title text.
        let pad = 12.0 * s;
        let pic = Rect::new(
            preview.x + pad,
            preview.y + pad,
            preview.w - pad * 2.0,
            (preview.h * 0.52).max(40.0),
        );
        if let Some(tex) = &chapter_tex {
            draw.draw_texture(tex, pic, Color::rgb8(255, 255, 255));
        } else {
            draw.rect_gradient(
                pic,
                Color::rgba8(70, 48, 16, 230),
                Color::rgba8(18, 16, 14, 230),
            );
            draw.rect_outline(pic, 1.0, skin.accent().with_alpha(0.5));
            skin.draw_text(
                draw,
                "Title",
                height,
                pic,
                heading,
                skin.accent(),
                HAlign::Center,
                VAlign::Middle,
                false,
            );
        }
        let label_rect = Rect::new(
            preview.x + pad,
            pic.bottom() + 8.0 * s,
            preview.w - pad * 2.0,
            preview.h - pic.h - pad * 2.0 - 8.0 * s,
        );
        if !chapter_label.is_empty() {
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                label_rect,
                chapter_label,
                skin.text_dull(),
                HAlign::Left,
                VAlign::Top,
                false,
            );
        }
        skin.draw_text(
            draw,
            "UiBold",
            height,
            label_rect.translate(0.0, 16.0 * s),
            title,
            skin.text_bright(),
            HAlign::Left,
            VAlign::Top,
            true,
        );
        return;
    }
    // Resource-driven layout: compute bounds of all resolved panels and map
    // them into the preview rect preserving aspect ratio.
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in &resolved {
        min_x = min_x.min(p.rect.x);
        min_y = min_y.min(p.rect.y);
        max_x = max_x.max(p.rect.right());
        max_y = max_y.max(p.rect.bottom());
    }
    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    let pad = 10.0 * s;
    let fit = ((preview.w - pad * 2.0) / bw)
        .min((preview.h - pad * 2.0) / bh)
        .max(0.05);
    let off_x = preview.x + (preview.w - bw * fit) * 0.5;
    let off_y = preview.y + (preview.h - bh * fit) * 0.5;
    let map_rect = |r: Rect| {
        Rect::new(
            off_x + (r.x - min_x) * fit,
            off_y + (r.y - min_y) * fit,
            r.w * fit,
            r.h * fit,
        )
    };
    for p in &resolved {
        let r = map_rect(p.rect);
        match p.field_name.as_str() {
            "LevelPicBorder" => {
                draw.rect(r, Color::rgba8(12, 14, 18, 200));
                draw.rect_outline(r, 1.5 * s.max(1.0), skin.accent().with_alpha(0.55));
            }
            "LevelPic" => {
                if let Some(tex) = &chapter_tex {
                    draw.draw_texture(tex, r, Color::rgb8(255, 255, 255));
                } else {
                    draw.rect_gradient(
                        r,
                        Color::rgba8(64, 44, 16, 235),
                        Color::rgba8(16, 14, 14, 235),
                    );
                    skin.draw_text(
                        draw,
                        "Title",
                        height,
                        r,
                        heading,
                        skin.accent(),
                        HAlign::Center,
                        VAlign::Middle,
                        false,
                    );
                }
            }
            "ChapterLabel" => {
                skin.draw_text(
                    draw,
                    "UiBold",
                    height,
                    r,
                    &localize_label(chapter_label),
                    skin.accent(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            "ChapterNameLabel" => {
                skin.draw_text(
                    draw,
                    "UiBold",
                    height,
                    r,
                    title,
                    skin.text_bright(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            _ => {}
        }
    }
}

/// Draw the active menu (main, pause, map/chapter select or options) over
/// the scene using the fallback skin.
pub fn draw_menu(menu: &MenuState, draw: &mut DrawList, width: u32, height: u32) {
    draw_menu_skin(menu, fallback_skin(), draw, width, height);
}

/// Draw the active menu with a content-backed VGUI skin.
pub fn draw_menu_skin(
    menu: &MenuState,
    skin: &VguiSkin,
    draw: &mut DrawList,
    width: u32,
    height: u32,
) {
    if !menu.active || width == 0 || height == 0 {
        return;
    }
    let layout = menu.layout(width, height);
    let s = (height as f32 / 480.0).max(0.5);
    let w = width as f32;
    let h = height as f32;

    match layout.screen {
        MenuScreen::Main => {
            // Darken the live background and build the layered left column.
            draw.rect(Rect::new(0.0, 0.0, w, h), Color::rgba8(0, 0, 0, 72));
            draw.rect_gradient(
                Rect::new(0.0, 0.0, layout.panel.w, h),
                Color::rgba8(4, 6, 10, 232),
                Color::rgba8(4, 6, 10, 190),
            );
            if let Some(fade) = skin.texture("ui/fade_left") {
                let fade_w = (layout.panel.w * 1.45).min(w);
                draw.draw_texture(
                    fade,
                    Rect::new(layout.panel.w, 0.0, fade_w, h),
                    Color::rgba8(0, 0, 0, 200),
                );
            }
            draw.rect(
                Rect::new(layout.panel.w - 2.0 * s, 0.0, 2.0 * s, h),
                skin.accent().with_alpha(0.35),
            );
            let (tx, ty) = layout.title_pos;
            let title_rect = Rect::new(tx, ty, layout.panel.w - tx - 16.0 * s, 72.0 * s);
            if !skin.draw_title_art(draw, title_rect) {
                skin.draw_text_shadowed(
                    draw,
                    "Title",
                    height,
                    title_rect,
                    "HALF-LIFE 2",
                    skin.text_bright(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            let underline_y = ty + 76.0 * s;
            draw.rect(
                Rect::new(tx, underline_y, 150.0 * s, 2.5 * s),
                skin.accent(),
            );
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(tx, underline_y + 5.0 * s, layout.item_w, 14.0 * s),
                "SOURCE-RS VIEWER",
                skin.text_dull(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            let items_start = layout.item_start_y;
            for (i, label) in MAIN_ITEMS.iter().enumerate() {
                let rect = layout.items[i].rect;
                let selected = i == menu.main_selected;
                let state = if selected {
                    ButtonState::Hovered
                } else {
                    ButtonState::Normal
                };
                skin.draw_button(draw, rect, height, label, state, HAlign::Left);
                if selected {
                    // Small VGUI selection chevron to the left of the label.
                    let cy = rect.center_y();
                    let cx = rect.x - 8.0 * s;
                    let ts = 4.0 * s;
                    let ac = skin.accent();
                    draw.quad_corners(
                        [
                            [cx - ts, cy - ts],
                            [cx + ts, cy],
                            [cx - ts, cy + ts],
                            [cx + ts, cy],
                        ],
                        [[0.0; 2]; 4],
                        [ac; 4],
                        None,
                    );
                }
            }
            let hint_y = h - 32.0 * s;
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(layout.item_x, hint_y, w * 0.6, 16.0 * s),
                "UP/DOWN  NAVIGATE    ENTER  SELECT    ESC  BACK",
                skin.text_dull(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(w * 0.55, hint_y, w * 0.45 - layout.item_x, 16.0 * s),
                "`  CONSOLE",
                skin.text_dull(),
                HAlign::Right,
                VAlign::Middle,
                false,
            );
            let _ = items_start;
        }
        MenuScreen::Pause => {
            draw.rect(Rect::new(0.0, 0.0, w, h), Color::rgba8(0, 0, 0, 168));
            skin.draw_panel(draw, layout.panel, 1.0);
            draw.rect_outline(
                layout.panel,
                1.5 * s.max(1.0),
                skin.accent().with_alpha(0.55),
            );
            // Title bar strip.
            let bar_h = 44.0 * s;
            draw.rect_gradient(
                Rect::new(layout.panel.x, layout.panel.y, layout.panel.w, bar_h),
                Color::rgba8(42, 44, 50, 235),
                Color::rgba8(22, 24, 28, 235),
            );
            draw.rect(
                Rect::new(
                    layout.panel.x,
                    layout.panel.y + bar_h - 2.0 * s,
                    layout.panel.w,
                    2.0 * s,
                ),
                skin.accent().with_alpha(0.8),
            );
            let (tx, _ty) = layout.title_pos;
            skin.draw_text(
                draw,
                "Title",
                height,
                Rect::new(
                    tx,
                    layout.panel.y + 6.0 * s,
                    layout.panel.w - 2.0 * (tx - layout.panel.x),
                    (bar_h - 12.0 * s).max(10.0),
                ),
                "PAUSED",
                skin.accent(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            for (i, label) in PAUSE_ITEMS.iter().enumerate() {
                let rect = layout.items[i].rect;
                let selected = i == menu.pause_selected;
                skin.draw_button(
                    draw,
                    rect,
                    height,
                    label,
                    if selected {
                        ButtonState::Hovered
                    } else {
                        ButtonState::Normal
                    },
                    HAlign::Left,
                );
            }
            if let Some(name) = &menu.map_name {
                let label = format!("MAP  {name}");
                skin.draw_text(
                    draw,
                    "DefaultSmall",
                    height,
                    Rect::new(
                        layout.item_x,
                        layout.panel.bottom() - 28.0 * s,
                        layout.item_w,
                        16.0 * s,
                    ),
                    &label,
                    skin.text_dull(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(
                    layout.item_x,
                    h - 26.0 * s,
                    w - layout.item_x * 2.0,
                    16.0 * s,
                ),
                "UP/DOWN  NAVIGATE    ENTER  SELECT    ESC  RESUME",
                skin.text_dull(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
        }
        MenuScreen::Maps | MenuScreen::Campaign => {
            let campaign = layout.screen == MenuScreen::Campaign;
            draw.rect(Rect::new(0.0, 0.0, w, h), Color::rgba8(0, 0, 0, 165));
            skin.draw_panel(draw, layout.panel, 1.0);
            draw.rect_outline(layout.panel, 1.0, skin.yellow().with_alpha(0.25));
            draw.rect(
                Rect::new(layout.panel.right() - 2.0 * s, 0.0, 2.0 * s, h),
                skin.accent().with_alpha(0.45),
            );
            let (tx, ty) = layout.title_pos;
            skin.draw_text_shadowed(
                draw,
                "Title",
                height,
                Rect::new(tx, ty, layout.panel.w - tx * 2.0, 42.0 * s),
                if campaign {
                    "CHAPTER SELECT"
                } else {
                    "MAP SELECT"
                },
                skin.text_bright(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            let sub = if campaign {
                format!(
                    "{} CHAPTERS    ENTER  START / CONTINUE    ESC  BACK",
                    menu.campaign_list.len().saturating_sub(2)
                )
            } else {
                format!(
                    "{} MAPS FOUND IN HL2/MAPS    ENTER  LOAD    ESC  BACK",
                    menu.map_list.len()
                )
            };
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(tx, ty + 42.0 * s, layout.panel.w - tx * 2.0, 18.0 * s),
                &sub,
                skin.text_dull(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            let (list, selected, scroll) = if campaign {
                (
                    &menu.campaign_list,
                    menu.campaign_selected,
                    menu.campaign_scroll,
                )
            } else {
                (&menu.map_list, menu.map_selected, menu.map_scroll)
            };
            if list.is_empty() {
                skin.draw_text(
                    draw,
                    "Default",
                    height,
                    Rect::new(layout.item_x, layout.item_start_y, layout.item_w, 24.0 * s),
                    if campaign {
                        "(no campaign data - set HL2_DIR or --content)"
                    } else {
                        "(no maps found - set HL2_DIR or --content)"
                    },
                    skin.caution(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            if let Some(area) = layout.list_area {
                skin.draw_panel(draw, area, 0.75);
            }
            for hit in &layout.items {
                let Some(name) = list.get(hit.index) else {
                    continue;
                };
                let selected = hit.index == selected;
                let disabled = campaign && hit.index == 1 && !menu.campaign_has_save;
                let state = if disabled {
                    ButtonState::Disabled
                } else if selected {
                    ButtonState::Hovered
                } else {
                    ButtonState::Normal
                };
                skin.draw_button(draw, hit.rect, height, name, state, HAlign::Left);
            }
            if let Some(area) = layout.list_area {
                let total = list.len();
                if total > MAP_VISIBLE_ROWS {
                    let track_x = area.right() - 6.0 * s;
                    let track_w = 3.0 * s;
                    draw.rect(
                        Rect::new(track_x, area.y, track_w, area.h),
                        skin.text_dull().with_alpha(0.25),
                    );
                    let thumb_h = (area.h * MAP_VISIBLE_ROWS as f32 / total as f32).max(10.0 * s);
                    let max_scroll = total - MAP_VISIBLE_ROWS;
                    let frac = if max_scroll > 0 {
                        scroll as f32 / max_scroll as f32
                    } else {
                        0.0
                    };
                    let thumb_y = area.y + (area.h - thumb_h) * frac;
                    draw.rect(Rect::new(track_x, thumb_y, track_w, thumb_h), skin.accent());
                }
                let first = if total == 0 { 0 } else { scroll + 1 };
                let last = (scroll + MAP_VISIBLE_ROWS).min(total);
                let pos = format!("{first}-{last} / {total}");
                skin.draw_text(
                    draw,
                    "DefaultSmall",
                    height,
                    Rect::new(area.x, area.bottom() + 8.0 * s, area.w, 16.0 * s),
                    &pos,
                    skin.text_dull(),
                    HAlign::Right,
                    VAlign::Middle,
                    false,
                );
                if campaign && layout.panel.w > w * 0.70 {
                    let preview = Rect::new(
                        layout.panel.x + layout.panel.w * 0.70,
                        area.y,
                        layout.panel.w * 0.27,
                        (h * 0.34).max(120.0 * s),
                    );
                    let (heading, title) = if selected >= 2 {
                        let label = list.get(selected).map(String::as_str).unwrap_or("CHAPTER");
                        let (h, t) = split_chapter_label(label);
                        if h.is_empty() {
                            ("CHAPTER".to_string(), t)
                        } else {
                            (h, t)
                        }
                    } else if selected == 1 {
                        (
                            "CONTINUE".to_string(),
                            split_chapter_label(
                                list.get(1).map(String::as_str).unwrap_or("CONTINUE"),
                            )
                            .1,
                        )
                    } else {
                        ("NEW GAME".to_string(), "POINT INSERTION".to_string())
                    };
                    draw_chapter_preview(
                        skin,
                        draw,
                        preview,
                        height,
                        if heading.is_empty() {
                            "CHAPTER"
                        } else {
                            &heading
                        },
                        &heading,
                        &title,
                    );
                }
            }
            if let Some(back) = layout.back {
                draw_back_button_skin(skin, draw, back, menu.back_hovered, height);
            }
        }
        MenuScreen::Options => {
            draw.rect(Rect::new(0.0, 0.0, w, h), Color::rgba8(0, 0, 0, 175));
            skin.draw_panel(draw, layout.panel, 1.0);
            draw.rect_outline(
                layout.panel,
                1.5 * s.max(1.0),
                skin.accent().with_alpha(0.45),
            );
            let bar_h = 48.0 * s;
            draw.rect_gradient(
                Rect::new(layout.panel.x, layout.panel.y, layout.panel.w, bar_h),
                Color::rgba8(42, 44, 50, 235),
                Color::rgba8(22, 24, 28, 235),
            );
            draw.rect(
                Rect::new(
                    layout.panel.x,
                    layout.panel.y + bar_h - 2.0 * s,
                    layout.panel.w,
                    2.0 * s,
                ),
                skin.accent().with_alpha(0.8),
            );
            let (tx, ty) = layout.title_pos;
            skin.draw_text(
                draw,
                "Title",
                height,
                Rect::new(tx, ty, layout.item_w * 0.5, 34.0 * s),
                "OPTIONS",
                skin.text_bright(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            let page = menu.current_option_page();
            for tab in &layout.tabs {
                let Some(&tab_page) = OPTION_PAGES.get(tab.index) else {
                    continue;
                };
                let selected = tab_page == page;
                skin.draw_button(
                    draw,
                    tab.rect,
                    height,
                    tab_page,
                    if selected {
                        ButtonState::Pressed
                    } else {
                        ButtonState::Normal
                    },
                    HAlign::Center,
                );
            }
            let hint = "UP/DOWN  SELECT    LEFT/RIGHT  CHANGE    CLICK SLIDER TO SET    ESC  BACK";
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(
                    layout.item_x,
                    layout.panel.y + 96.0 * s,
                    layout.item_w,
                    14.0 * s,
                ),
                hint,
                skin.text_dull(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            for (pos, hit) in layout.items.iter().enumerate() {
                let Some(opt) = menu.options.get(hit.index) else {
                    continue;
                };
                let selected = hit.index == menu.option_selected;
                let row = hit.rect;
                if selected {
                    if let Some(tex) = skin.texture("ui/button_hover") {
                        draw.draw_texture(tex, row, Color::rgba8(255, 255, 255, 170));
                    }
                    draw.rect(Rect::new(row.x, row.y, 3.0 * s, row.h), skin.accent());
                }
                skin.draw_text(
                    draw,
                    "UiBold",
                    height,
                    Rect::new(row.x + 10.0 * s, row.y, (row.w * 0.56).max(60.0), row.h),
                    opt.label,
                    if selected {
                        skin.color("Button.ArmedTextColor", skin.accent())
                    } else {
                        skin.text()
                    },
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
                let control =
                    layout.option_controls.get(pos).copied().unwrap_or_else(|| {
                        Rect::new(row.x + row.w * 0.58, row.y, row.w * 0.40, row.h)
                    });
                if opt.is_slider() {
                    let slider_w = control.w * 0.60;
                    let track = Rect::new(
                        control.x,
                        control.y + control.h * 0.15,
                        slider_w,
                        control.h * 0.70,
                    );
                    skin.draw_slider(draw, track, opt.fraction.unwrap_or(0.0), selected, height);
                    skin.draw_text(
                        draw,
                        "Default",
                        height,
                        Rect::new(
                            control.x + slider_w + 4.0 * s,
                            control.y,
                            (control.w - slider_w - 4.0 * s).max(10.0),
                            control.h,
                        ),
                        &opt.value,
                        if selected {
                            skin.text_bright()
                        } else {
                            skin.text_dull()
                        },
                        HAlign::Right,
                        VAlign::Middle,
                        false,
                    );
                } else if opt.is_toggle() {
                    let box_rect = Rect::new(
                        control.x + control.w * 0.5 - 11.0 * s,
                        control.y + (control.h - 18.0 * s) * 0.5,
                        18.0 * s,
                        18.0 * s,
                    );
                    let checked = opt.value.eq_ignore_ascii_case("ON")
                        || opt.value.eq_ignore_ascii_case("1")
                        || opt.value.eq_ignore_ascii_case("TRUE");
                    skin.draw_checkbox(draw, box_rect, checked, selected);
                    skin.draw_text(
                        draw,
                        "Default",
                        height,
                        Rect::new(box_rect.right() + 6.0 * s, control.y, 46.0 * s, control.h),
                        if checked { "ON" } else { "OFF" },
                        if selected {
                            skin.text_bright()
                        } else {
                            skin.text_dull()
                        },
                        HAlign::Left,
                        VAlign::Middle,
                        false,
                    );
                } else if opt.is_choice() {
                    let dd = Rect::new(control.x, control.y + 1.0, control.w, control.h - 2.0);
                    skin.draw_dropdown(draw, dd, height, &opt.value, selected);
                } else {
                    skin.draw_text(
                        draw,
                        "Default",
                        height,
                        control,
                        &opt.value,
                        if selected {
                            skin.text_bright()
                        } else {
                            skin.text_dull()
                        },
                        HAlign::Right,
                        VAlign::Middle,
                        false,
                    );
                }
            }
            if layout.items.is_empty() {
                skin.draw_text(
                    draw,
                    "Default",
                    height,
                    Rect::new(layout.item_x, layout.item_start_y, layout.item_w, 22.0 * s),
                    "NO OPTIONS ON THIS PAGE",
                    skin.text_dull(),
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            if let Some(back) = layout.back {
                draw_back_button_skin(skin, draw, back, menu.back_hovered, height);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_menu() -> MenuState {
        let mut menu = MenuState::new();
        menu.set_maps((0..25).map(|i| format!("map_{i:02}")).collect());
        let mut campaign = vec!["NEW GAME".to_string(), "CONTINUE".to_string()];
        campaign.extend((0..15).map(|i| format!("CHAPTER {i}")));
        menu.set_campaign_list(campaign, true);
        menu.set_options(vec![
            MenuOption {
                id: "exposure",
                label: "EXPOSURE",
                value: "map".to_string(),
                page: "VIDEO",
                fraction: Some(0.0),
            },
            MenuOption {
                id: "particles",
                label: "PARTICLES",
                value: "ON".to_string(),
                page: "VIDEO",
                fraction: None,
            },
        ]);
        menu.open_main();
        menu
    }

    #[test]
    fn main_menu_keyboard_navigation_and_activation() {
        let mut menu = demo_menu();
        assert_eq!(menu.main_selected, 0);
        menu.on_key(MenuKey::Up);
        assert_eq!(menu.main_selected, 4, "wraps upward");
        menu.on_key(MenuKey::Down);
        assert_eq!(menu.main_selected, 0);
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::StartGame));
        menu.on_key(MenuKey::Down); // CHAPTER SELECT
        assert_eq!(menu.on_key(MenuKey::Enter), None);
        assert_eq!(menu.screen, MenuScreen::Campaign);
        menu.on_key(MenuKey::Escape);
        assert_eq!(menu.screen, MenuScreen::Main);
        assert_eq!(menu.main_selected, 1);
        menu.on_key(MenuKey::Down); // MAP SELECT
        assert_eq!(menu.on_key(MenuKey::Enter), None);
        assert_eq!(menu.screen, MenuScreen::Maps);
        menu.on_key(MenuKey::Escape);
        assert_eq!(menu.screen, MenuScreen::Main);
        assert_eq!(menu.main_selected, 2);
        menu.on_key(MenuKey::Down); // OPTIONS
        assert_eq!(menu.on_key(MenuKey::Enter), None);
        assert_eq!(menu.screen, MenuScreen::Options);
        assert_eq!(
            menu.on_key(MenuKey::Right),
            Some(MenuAction::AdjustOption {
                id: "exposure",
                delta: 1
            })
        );
        assert_eq!(
            menu.on_key(MenuKey::Left),
            Some(MenuAction::AdjustOption {
                id: "exposure",
                delta: -1
            })
        );
        menu.on_key(MenuKey::Down);
        assert_eq!(
            menu.on_key(MenuKey::Enter),
            Some(MenuAction::AdjustOption {
                id: "particles",
                delta: 1
            })
        );
        menu.on_key(MenuKey::Escape);
        assert_eq!(menu.screen, MenuScreen::Main);
        // Quit item.
        menu.main_selected = 4;
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::Quit));
    }

    #[test]
    fn campaign_screen_new_continue_chapter_and_disabled_continue() {
        let mut menu = demo_menu();
        menu.open_main();
        menu.screen = MenuScreen::Campaign;
        // Row 0: NEW GAME.
        menu.campaign_selected = 0;
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::NewCampaign));
        // Row 1: CONTINUE (enabled with save).
        menu.campaign_selected = 1;
        assert_eq!(
            menu.on_key(MenuKey::Enter),
            Some(MenuAction::ContinueCampaign)
        );
        // Rows 2+: chapters 0..14.
        menu.campaign_selected = 2;
        assert_eq!(
            menu.on_key(MenuKey::Enter),
            Some(MenuAction::StartChapter(0))
        );
        menu.on_key(MenuKey::End);
        assert_eq!(
            menu.on_key(MenuKey::Enter),
            Some(MenuAction::StartChapter(14))
        );
        assert_eq!(
            menu.campaign_scroll,
            menu.campaign_list.len() - MAP_VISIBLE_ROWS
        );
        // Without a save, CONTINUE is disabled (no action) but still selectable.
        menu.set_campaign_list(menu.campaign_list.clone(), false);
        menu.campaign_selected = 1;
        assert_eq!(menu.on_key(MenuKey::Enter), None);
        // Wheel scrolls the campaign list.
        assert!(menu.on_scroll(-1.0));
        assert!(menu.campaign_selected > 1);
        menu.campaign_selected = 0;
        assert!(menu.on_scroll(-1.0));
        assert_eq!(menu.campaign_selected, 3);
    }

    #[test]
    fn map_list_scrolls_and_loads_selected_map() {
        let mut menu = demo_menu();
        menu.screen = MenuScreen::Maps;
        // Move down past the visible window: selection + scroll follow.
        for _ in 0..MAP_VISIBLE_ROWS {
            menu.on_key(MenuKey::Down);
        }
        assert_eq!(menu.map_selected, MAP_VISIBLE_ROWS);
        assert_eq!(menu.map_scroll, 1);
        menu.on_key(MenuKey::End);
        assert_eq!(menu.map_selected, 24);
        assert_eq!(menu.map_scroll, 25 - MAP_VISIBLE_ROWS);
        assert_eq!(
            menu.on_key(MenuKey::Enter),
            Some(MenuAction::LoadMap("map_24".to_string()))
        );
        menu.on_key(MenuKey::Home);
        assert_eq!(menu.map_selected, 0);
        assert_eq!(menu.map_scroll, 0);
        menu.on_key(MenuKey::PageDown);
        assert_eq!(menu.map_selected, MAP_VISIBLE_ROWS);
        menu.on_key(MenuKey::PageUp);
        assert_eq!(menu.map_selected, 0);
        // Layout only exposes visible rows.
        let layout = menu.layout(1280, 720);
        assert_eq!(layout.items.len(), MAP_VISIBLE_ROWS);
        assert_eq!(layout.items[0].index, 0);
        // Empty list still handles Enter safely.
        let mut empty = MenuState::new();
        empty.set_maps(vec![]);
        empty.open_main();
        empty.open_maps();
        assert_eq!(empty.on_key(MenuKey::Enter), None);
    }

    #[test]
    fn mouse_wheel_scrolls_map_list() {
        let mut menu = demo_menu();
        menu.screen = MenuScreen::Maps;
        assert!(menu.on_scroll(-1.0));
        assert_eq!(menu.map_selected, 3);
        assert!(menu.on_scroll(-1.0));
        assert_eq!(menu.map_selected, 6);
        assert!(menu.on_scroll(1.0));
        assert_eq!(menu.map_selected, 3);
        // Not on the maps screen: ignored.
        menu.screen = MenuScreen::Main;
        assert!(!menu.on_scroll(-1.0));
        assert_eq!(menu.map_selected, 3);
    }

    #[test]
    fn pause_menu_actions_and_escape_resumes() {
        let mut menu = MenuState::new();
        menu.open_pause();
        assert_eq!(menu.screen, MenuScreen::Pause);
        assert_eq!(menu.on_key(MenuKey::Escape), Some(MenuAction::Resume));
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::Resume));
        menu.on_key(MenuKey::Down);
        assert_eq!(menu.on_key(MenuKey::Enter), None);
        assert_eq!(menu.screen, MenuScreen::Options);
        menu.on_key(MenuKey::Escape);
        assert_eq!(menu.screen, MenuScreen::Pause);
        // Back on the Pause screen with OPTIONS still selected; Down -> QUIT TO MENU.
        menu.on_key(MenuKey::Down);
        assert_eq!(menu.pause_selected, 2);
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::QuitToMenu));
        menu.pause_selected = 3;
        assert_eq!(menu.on_key(MenuKey::Enter), Some(MenuAction::Quit));
    }

    #[test]
    fn mouse_hover_and_click_use_layout_hit_rects() {
        let mut menu = demo_menu();
        let layout = menu.layout(1280, 720);
        let target = layout.items[3].rect;
        assert!(menu.on_mouse_move(target.x + 4.0, target.y + 4.0, 1280, 720));
        assert_eq!(menu.main_selected, 3);
        // Click OPTIONS: switches screen (no host action).
        let action = menu.on_click(target.x + 4.0, target.y + 4.0, 1280, 720);
        assert_eq!(action, None);
        assert_eq!(menu.screen, MenuScreen::Options);
        // Click the second option row.
        let layout = menu.layout(1280, 720);
        let row = layout.items[1].rect;
        let action = menu.on_click(row.x + 10.0, row.y + 10.0, 1280, 720);
        assert_eq!(
            action,
            Some(MenuAction::AdjustOption {
                id: "particles",
                delta: 1
            })
        );
        // Click BACK returns to main.
        let back = layout.back.unwrap();
        menu.on_mouse_move(back.x + 5.0, back.y + 5.0, 1280, 720);
        assert!(menu.back_hovered);
        menu.on_click(back.x + 5.0, back.y + 5.0, 1280, 720);
        assert_eq!(menu.screen, MenuScreen::Main);
        // Clicking empty space does nothing.
        assert!(!menu.on_mouse_move(1200.0, 30.0, 1280, 720));
        // Maps screen click loads the clicked map.
        menu.screen = MenuScreen::Maps;
        let layout = menu.layout(1280, 720);
        let row = layout.items[3].rect;
        assert_eq!(
            menu.on_click(row.x + 2.0, row.y + 2.0, 1280, 720),
            Some(MenuAction::LoadMap("map_03".to_string()))
        );
    }

    #[test]
    fn options_pages_tabs_and_slider_fraction_click() {
        let mut menu = MenuState::new();
        menu.set_options(vec![
            MenuOption {
                id: "exposure",
                label: "EXPOSURE",
                value: "map".into(),
                page: "VIDEO",
                fraction: Some(0.0),
            },
            MenuOption {
                id: "volume",
                label: "VOLUME",
                value: "0.80".into(),
                page: "AUDIO",
                fraction: Some(0.8),
            },
            MenuOption {
                id: "particles",
                label: "PARTICLES",
                value: "ON".into(),
                page: "EFFECTS",
                fraction: None,
            },
        ]);
        menu.open_main();
        menu.screen = MenuScreen::Options;
        let layout = menu.layout(1280, 720);
        // Only the active page's rows are laid out, while hit indices stay global.
        assert_eq!(layout.items.len(), 1);
        assert_eq!(layout.items[0].index, 0);
        assert_eq!(layout.tabs.len(), 4);
        // Click the AUDIO tab.
        let audio_tab = layout.tabs[3].rect;
        assert_eq!(
            menu.on_click(
                audio_tab.x + audio_tab.w * 0.5,
                audio_tab.y + audio_tab.h * 0.5,
                1280,
                720
            ),
            None
        );
        assert_eq!(menu.option_selected, 1);
        let layout = menu.layout(1280, 720);
        assert_eq!(layout.items.len(), 1);
        assert_eq!(layout.items[0].index, 1);
        let control = layout.option_controls[0];
        let action = menu.on_click(
            control.x + control.w * 0.25,
            control.y + control.h * 0.5,
            1280,
            720,
        );
        match action {
            Some(MenuAction::SetOptionFraction { id, fraction }) => {
                assert_eq!(id, "volume");
                assert!((fraction - 0.25).abs() < 1e-4, "fraction {fraction}");
            }
            other => panic!("unexpected action {other:?}"),
        }
        // Tab key cycles to the next populated page (AUDIO -> EFFECTS wrap).
        menu.on_key(MenuKey::Tab);
        assert_eq!(menu.current_option_page(), "VIDEO");
        menu.on_key(MenuKey::Tab);
        assert_eq!(menu.current_option_page(), "EFFECTS");
        assert_eq!(menu.option_selected, 2);
        // Keyboard navigation wraps across pages.
        menu.on_key(MenuKey::Down);
        assert_eq!(menu.option_selected, 0);
        assert_eq!(menu.current_option_page(), "VIDEO");
    }

    #[test]
    fn draw_menu_produces_vertices_at_both_resolutions() {
        for (w, h) in [(1280u32, 720u32), (1600, 900)] {
            for screen in [
                MenuScreen::Main,
                MenuScreen::Campaign,
                MenuScreen::Maps,
                MenuScreen::Options,
                MenuScreen::Pause,
            ] {
                let mut menu = demo_menu();
                menu.screen = screen;
                let mut draw = DrawList::new();
                draw_menu(&menu, &mut draw, w, h);
                assert!(draw.vertex_count() > 100, "{screen:?} at {w}x{h}");
            }
        }
    }

    #[test]
    fn menu_skin_draw_uses_textures_and_scheme_palette() {
        let mut menu = demo_menu();
        let skin = VguiSkin::fallback();
        for screen in [MenuScreen::Main, MenuScreen::Pause, MenuScreen::Options] {
            menu.screen = screen;
            let mut draw = DrawList::new();
            draw_menu_skin(&menu, &skin, &mut draw, 1280, 720);
            assert!(draw.vertex_count() > 100);
            assert!(
                draw.textures.iter().any(|t| t.id != 0),
                "{screen:?} should sample VGUI textures"
            );
        }
    }
}
