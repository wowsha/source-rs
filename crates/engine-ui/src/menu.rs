//! Main menu / pause menu / map select / options: state, layout, input and
//! drawing. Pure CPU state so navigation is fully testable without a window.

use crate::draw::{DrawList, Rect};
use crate::{theme, ui_scale};

/// Main-menu entries in order.
pub const MAIN_ITEMS: [&str; 5] = ["PLAY", "CAMPAIGN", "MAP SELECT", "OPTIONS", "QUIT"];
/// Pause-menu entries in order.
pub const PAUSE_ITEMS: [&str; 4] = ["RESUME", "OPTIONS", "QUIT TO MENU", "QUIT GAME"];
/// Number of map rows visible in the map-select list before scrolling.
pub const MAP_VISIBLE_ROWS: usize = 12;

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
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MenuOption {
    pub id: &'static str,
    pub label: &'static str,
    pub value: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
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
        let scale = ui_scale(height);
        let s = scale as f32;
        let w = width as f32;
        let h = height as f32;
        match self.screen {
            MenuScreen::Main => {
                let step = 15.0 * s;
                let item_height = 13.0 * s;
                let item_x = w * 0.055;
                let item_w = w * 0.29;
                let start_y = h * 0.34;
                let items = (0..MAIN_ITEMS.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(item_x, start_y + i as f32 * step, item_w, item_height),
                    })
                    .collect();
                MenuLayout {
                    screen: self.screen,
                    scale,
                    panel: Rect::new(0.0, 0.0, w * 0.40, h),
                    title_pos: (item_x, h * 0.16),
                    title_scale: scale * 2,
                    items,
                    back: None,
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                }
            }
            MenuScreen::Pause => {
                let panel = Rect::new(w * 0.29, h * 0.25, w * 0.42, h * 0.42);
                let item_x = panel.x + 12.0 * s;
                let item_w = panel.w - 24.0 * s;
                let step = 15.0 * s;
                let item_height = 13.0 * s;
                let start_y = panel.y + 35.0 * s;
                let items = (0..PAUSE_ITEMS.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(item_x, start_y + i as f32 * step, item_w, item_height),
                    })
                    .collect();
                MenuLayout {
                    screen: self.screen,
                    scale,
                    panel,
                    title_pos: (panel.x + 12.0 * s, panel.y + 12.0 * s),
                    title_scale: scale * 2,
                    items,
                    back: None,
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                }
            }
            MenuScreen::Maps | MenuScreen::Campaign => {
                let campaign = self.screen == MenuScreen::Campaign;
                let panel = Rect::new(0.0, 0.0, w * if campaign { 0.76 } else { 0.62 }, h);
                let item_x = w * 0.075;
                let item_w = w * if campaign { 0.66 } else { 0.48 };
                let start_y = h * if campaign { 0.24 } else { 0.22 };
                let step = 11.0 * s;
                let item_height = 10.0 * s;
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
                    item_x,
                    start_y - 2.0 * s,
                    item_w,
                    MAP_VISIBLE_ROWS as f32 * step + 4.0 * s,
                ));
                MenuLayout {
                    screen: self.screen,
                    scale,
                    panel,
                    title_pos: (w * 0.055, h * 0.075),
                    title_scale: scale * 2,
                    items,
                    back: Some(Rect::new(w * 0.075, h * 0.87, w * 0.13, 12.0 * s)),
                    list_area,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
                }
            }
            MenuScreen::Options => {
                let panel = Rect::new(0.0, 0.0, w * 0.64, h);
                let item_x = w * 0.075;
                let item_w = w * 0.50;
                let start_y = h * 0.24;
                let step = 15.0 * s;
                let item_height = 13.0 * s;
                let items = (0..self.options.len())
                    .map(|i| MenuHit {
                        index: i,
                        rect: Rect::new(item_x, start_y + i as f32 * step, item_w, item_height),
                    })
                    .collect();
                MenuLayout {
                    screen: self.screen,
                    scale,
                    panel,
                    title_pos: (w * 0.055, h * 0.075),
                    title_scale: scale * 2,
                    items,
                    back: Some(Rect::new(w * 0.075, h * 0.87, w * 0.13, 12.0 * s)),
                    list_area: None,
                    item_x,
                    item_w,
                    item_start_y: start_y,
                    item_step: step,
                    item_height,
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
        if self.on_mouse_move(x, y, width, height) {
            return self.activate_selected();
        }
        None
    }
}

fn draw_back_button(menu: &MenuState, draw: &mut DrawList, rect: Rect, scale: u32) {
    let s = scale as f32;
    let hovered = menu.back_hovered;
    let fill = if hovered {
        theme::ACCENT_GLOW
    } else {
        theme::PANEL_SOFT
    };
    draw.rect(rect, fill);
    draw.rect_outline(
        rect,
        (s * 0.5).max(1.0),
        if hovered {
            theme::ACCENT
        } else {
            theme::TEXT_FAINT
        },
    );
    let text = "BACK";
    let tw = DrawList::text_width(text, scale);
    let th = DrawList::text_height(scale);
    let x = rect.x + (rect.w - tw) * 0.5;
    let y = rect.y + (rect.h - th) * 0.5;
    draw.text_shadowed(
        x,
        y,
        scale,
        text,
        if hovered { theme::ACCENT } else { theme::TEXT },
        s,
        theme::SHADOW,
    );
}

/// Draw the active menu (main, pause, map select or options) over the scene.
pub fn draw_menu(menu: &MenuState, draw: &mut DrawList, width: u32, height: u32) {
    if !menu.active {
        return;
    }
    let layout = menu.layout(width, height);
    let s = layout.scale as f32;
    let scale = layout.scale;
    let w = width as f32;
    let h = height as f32;
    let shadow = s;
    let title_scale = layout.title_scale;

    match layout.screen {
        MenuScreen::Main => {
            // Darkened screen + layered left column for a soft gradient feel.
            draw.rect(Rect::new(0.0, 0.0, w, h), theme::BACKDROP);
            draw.rect(layout.panel, theme::PANEL_SOFT);
            draw.rect(
                Rect::new(0.0, 0.0, layout.panel.w * 0.72, h),
                theme::PANEL_SOFT.with_alpha(0.62),
            );
            draw.rect(
                Rect::new(0.0, 0.0, 4.0 * s, h),
                theme::ACCENT.with_alpha(0.85),
            );
            let (tx, ty) = layout.title_pos;
            draw.text_shadowed(
                tx,
                ty,
                title_scale,
                "SOURCE-RS",
                theme::TEXT,
                shadow,
                theme::SHADOW,
            );
            let underline_y = ty + DrawList::text_height(title_scale) + 3.0 * s;
            draw.rect(Rect::new(tx, underline_y, 46.0 * s, 2.0 * s), theme::ACCENT);
            draw.text_shadowed(
                tx,
                underline_y + 5.0 * s,
                scale,
                "HALF-LIFE 2 VIEWER",
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
            );
            for (i, label) in MAIN_ITEMS.iter().enumerate() {
                let rect = layout.items[i].rect;
                let selected = i == menu.main_selected;
                if selected {
                    draw.rect(rect, theme::ACCENT_GLOW);
                    draw.rect(Rect::new(rect.x, rect.y, 3.0 * s, rect.h), theme::ACCENT);
                }
                let text_x = rect.x + 8.0 * s;
                let text_y = rect.y + (rect.h - DrawList::text_height(scale)) * 0.5;
                draw.text_shadowed(
                    text_x,
                    text_y,
                    scale,
                    label,
                    if selected { theme::ACCENT } else { theme::TEXT },
                    shadow,
                    theme::SHADOW,
                );
            }
            let hint_y = h - 34.0 * s;
            draw.text_shadowed(
                layout.item_x,
                hint_y,
                scale,
                "UP/DOWN  NAVIGATE    ENTER  SELECT",
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
            );
            draw.text_right_shadowed(
                w - layout.item_x,
                hint_y,
                scale,
                "`  CONSOLE",
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
            );
        }
        MenuScreen::Pause => {
            draw.rect(Rect::new(0.0, 0.0, w, h), theme::BACKDROP.with_alpha(0.72));
            draw.rect(layout.panel, theme::PANEL);
            draw.rect_outline(layout.panel, (s * 0.5).max(1.0), theme::ACCENT_DIM);
            let (tx, ty) = layout.title_pos;
            draw.text_shadowed(
                tx,
                ty,
                title_scale,
                "PAUSED",
                theme::ACCENT,
                shadow,
                theme::SHADOW,
            );
            draw.rect(
                Rect::new(
                    tx,
                    ty + DrawList::text_height(title_scale) + 2.0 * s,
                    30.0 * s,
                    2.0 * s,
                ),
                theme::ACCENT_DIM,
            );
            for (i, label) in PAUSE_ITEMS.iter().enumerate() {
                let rect = layout.items[i].rect;
                let selected = i == menu.pause_selected;
                if selected {
                    draw.rect(rect, theme::ACCENT_GLOW);
                    draw.rect(Rect::new(rect.x, rect.y, 3.0 * s, rect.h), theme::ACCENT);
                }
                let text_x = rect.x + 8.0 * s;
                let text_y = rect.y + (rect.h - DrawList::text_height(scale)) * 0.5;
                draw.text_shadowed(
                    text_x,
                    text_y,
                    scale,
                    label,
                    if selected { theme::ACCENT } else { theme::TEXT },
                    shadow,
                    theme::SHADOW,
                );
            }
            if let Some(name) = &menu.map_name {
                let label = format!("MAP  {name}");
                draw.text_shadowed(
                    layout.panel.x + 12.0 * s,
                    layout.panel.bottom() - 15.0 * s,
                    scale,
                    &label,
                    theme::TEXT_DIM,
                    shadow,
                    theme::SHADOW,
                );
            }
            draw.text_shadowed(
                layout.panel.x + 12.0 * s,
                h - 28.0 * s,
                scale,
                "UP/DOWN  NAVIGATE    ENTER  SELECT    ESC  RESUME",
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
            );
        }
        MenuScreen::Maps | MenuScreen::Campaign => {
            let campaign = layout.screen == MenuScreen::Campaign;
            draw.rect(Rect::new(0.0, 0.0, w, h), theme::BACKDROP.with_alpha(0.75));
            draw.rect(layout.panel, theme::PANEL);
            draw.rect(
                Rect::new(0.0, 0.0, 4.0 * s, h),
                theme::ACCENT.with_alpha(0.85),
            );
            let (tx, ty) = layout.title_pos;
            draw.text_shadowed(
                tx,
                ty,
                title_scale,
                if campaign { "CAMPAIGN" } else { "MAP SELECT" },
                theme::TEXT,
                shadow,
                theme::SHADOW,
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
            draw.text_shadowed(
                tx,
                ty + DrawList::text_height(title_scale) + 4.0 * s,
                scale,
                &sub,
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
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
                draw.text_shadowed(
                    layout.item_x,
                    layout.item_start_y,
                    scale,
                    if campaign {
                        "(no campaign data - set HL2_DIR or --content)"
                    } else {
                        "(no maps found - set HL2_DIR or --content)"
                    },
                    theme::ERROR,
                    shadow,
                    theme::SHADOW,
                );
            }
            for hit in &layout.items {
                let Some(name) = list.get(hit.index) else {
                    continue;
                };
                let selected = hit.index == selected;
                let disabled = campaign && hit.index == 1 && !menu.campaign_has_save;
                if selected && !disabled {
                    draw.rect(hit.rect, theme::ACCENT_GLOW);
                    draw.rect(
                        Rect::new(hit.rect.x, hit.rect.y, 3.0 * s, hit.rect.h),
                        theme::ACCENT,
                    );
                }
                let text_y = hit.rect.y + (hit.rect.h - DrawList::text_height(scale)) * 0.5;
                let color = if disabled {
                    theme::TEXT_FAINT
                } else if selected {
                    theme::ACCENT
                } else {
                    theme::TEXT
                };
                draw.text_shadowed_clipped(
                    hit.rect.x + 8.0 * s,
                    text_y,
                    scale,
                    name,
                    color,
                    shadow,
                    theme::SHADOW,
                    hit.rect.w - 16.0 * s,
                );
            }
            if let Some(area) = layout.list_area {
                let total = list.len();
                if total > MAP_VISIBLE_ROWS {
                    let track_x = area.right() + 4.0 * s;
                    let track_w = 2.0 * s;
                    draw.rect(
                        Rect::new(track_x, area.y, track_w, area.h),
                        theme::TEXT_FAINT.with_alpha(0.25),
                    );
                    let thumb_h = (area.h * MAP_VISIBLE_ROWS as f32 / total as f32).max(8.0 * s);
                    let max_scroll = total - MAP_VISIBLE_ROWS;
                    let frac = if max_scroll > 0 {
                        scroll as f32 / max_scroll as f32
                    } else {
                        0.0
                    };
                    let thumb_y = area.y + (area.h - thumb_h) * frac;
                    draw.rect(Rect::new(track_x, thumb_y, track_w, thumb_h), theme::ACCENT);
                }
                let first = if total == 0 { 0 } else { scroll + 1 };
                let last = (scroll + MAP_VISIBLE_ROWS).min(total);
                let pos = format!("{first}-{last} / {total}");
                draw.text_right_shadowed(
                    area.right(),
                    area.y + area.h + 6.0 * s,
                    scale,
                    &pos,
                    theme::TEXT_DIM,
                    shadow,
                    theme::SHADOW,
                );
            }
            if let Some(back) = layout.back {
                draw_back_button(menu, draw, back, scale);
            }
        }
        MenuScreen::Options => {
            draw.rect(Rect::new(0.0, 0.0, w, h), theme::BACKDROP.with_alpha(0.75));
            draw.rect(layout.panel, theme::PANEL);
            draw.rect(
                Rect::new(0.0, 0.0, 4.0 * s, h),
                theme::ACCENT.with_alpha(0.85),
            );
            let (tx, ty) = layout.title_pos;
            draw.text_shadowed(
                tx,
                ty,
                title_scale,
                "OPTIONS",
                theme::TEXT,
                shadow,
                theme::SHADOW,
            );
            let sub = "UP/DOWN  SELECT    LEFT/RIGHT  CHANGE    ESC  BACK";
            draw.text_shadowed(
                tx,
                ty + DrawList::text_height(title_scale) + 4.0 * s,
                scale,
                sub,
                theme::TEXT_DIM,
                shadow,
                theme::SHADOW,
            );
            for hit in &layout.items {
                let Some(opt) = menu.options.get(hit.index) else {
                    continue;
                };
                let selected = hit.index == menu.option_selected;
                if selected {
                    draw.rect(hit.rect, theme::ACCENT_GLOW);
                    draw.rect(
                        Rect::new(hit.rect.x, hit.rect.y, 3.0 * s, hit.rect.h),
                        theme::ACCENT,
                    );
                }
                let text_y = hit.rect.y + (hit.rect.h - DrawList::text_height(scale)) * 0.5;
                draw.text_shadowed(
                    hit.rect.x + 8.0 * s,
                    text_y,
                    scale,
                    opt.label,
                    if selected { theme::ACCENT } else { theme::TEXT },
                    shadow,
                    theme::SHADOW,
                );
                let arrow = if selected { "<" } else { "" };
                let value_text = if arrow.is_empty() {
                    opt.value.clone()
                } else {
                    format!("< {} >", opt.value)
                };
                draw.text_right_shadowed(
                    hit.rect.right() - 8.0 * s,
                    text_y,
                    scale,
                    &value_text,
                    if selected {
                        theme::ACCENT
                    } else {
                        theme::TEXT_DIM
                    },
                    shadow,
                    theme::SHADOW,
                );
            }
            if layout.items.is_empty() {
                draw.text_shadowed(
                    layout.item_x,
                    layout.item_start_y,
                    scale,
                    "(no options)",
                    theme::TEXT_DIM,
                    shadow,
                    theme::SHADOW,
                );
            }
            if let Some(back) = layout.back {
                draw_back_button(menu, draw, back, scale);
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
            },
            MenuOption {
                id: "particles",
                label: "PARTICLES",
                value: "ON".to_string(),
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
        menu.on_key(MenuKey::Down); // CAMPAIGN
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
}
