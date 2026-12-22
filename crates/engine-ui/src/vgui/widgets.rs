//! Retained VGUI panel tree: panel base/container, button, label, image,
//! text entry, slider, checkbox, dropdown, list, frame, tabs, progress bar
//! and scroll bar, with hover/press/drag/wheel/focus/keyboard handling,
//! clipping, z-order and drawing through a [`VguiSkin`].

use crate::draw::{Color, DrawList, Rect};
use crate::vgui::layout::LayoutContext;
use crate::vgui::skin::{ButtonState, HAlign, VAlign, VguiSkin};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PanelId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelKind {
    Panel,
    Button,
    Label,
    Image,
    Checkbox,
    Slider,
    TextEntry,
    Dropdown,
    List,
    Frame,
    Tabs,
    ProgressBar,
    ScrollBar,
}

#[derive(Debug, Clone)]
pub struct WidgetStyle {
    pub bg: Option<Color>,
    pub fg: Option<Color>,
    pub border: Option<Color>,
    pub font: String,
    pub align: HAlign,
    pub valign: VAlign,
    pub wrap: bool,
    pub border_width: f32,
    pub padding: f32,
}

impl Default for WidgetStyle {
    fn default() -> Self {
        Self {
            bg: None,
            fg: None,
            border: None,
            font: "Default".to_string(),
            align: HAlign::Left,
            valign: VAlign::Middle,
            wrap: false,
            border_width: 1.0,
            padding: 6.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Panel {
    pub id: PanelId,
    pub parent: Option<PanelId>,
    pub children: Vec<PanelId>,
    pub kind: PanelKind,
    /// Absolute rectangle in screen pixels.
    pub rect: Rect,
    pub clip_children: bool,
    pub visible: bool,
    pub enabled: bool,
    pub focusable: bool,
    pub z: i32,
    pub opacity: f32,
    pub target_opacity: f32,
    pub text: String,
    /// Numeric value: slider 0..=1, progress 0..=1, scrollbar 0..=1.
    pub value: f32,
    pub checked: bool,
    pub items: Vec<String>,
    pub selected: usize,
    pub scroll: f32,
    pub content_height: f32,
    pub command: String,
    pub image: Option<String>,
    pub style: WidgetStyle,
    pub hovered: bool,
    pub pressed: bool,
    pub focused: bool,
    pub dragging: bool,
}

impl Panel {
    pub fn new(kind: PanelKind, rect: Rect) -> Self {
        let focusable = matches!(
            kind,
            PanelKind::Button
                | PanelKind::Checkbox
                | PanelKind::Slider
                | PanelKind::TextEntry
                | PanelKind::Dropdown
                | PanelKind::List
                | PanelKind::Tabs
        );
        Self {
            id: PanelId(0),
            parent: None,
            children: Vec::new(),
            kind,
            rect,
            clip_children: matches!(kind, PanelKind::List | PanelKind::Frame),
            visible: true,
            enabled: true,
            focusable,
            z: 0,
            opacity: 1.0,
            target_opacity: 1.0,
            text: String::new(),
            value: 0.0,
            checked: false,
            items: Vec::new(),
            selected: 0,
            scroll: 0.0,
            content_height: 0.0,
            command: String::new(),
            image: None,
            style: WidgetStyle::default(),
            hovered: false,
            pressed: false,
            focused: false,
            dragging: false,
        }
    }

    pub fn with_text(mut self, text: impl Into<String>) -> Self {
        self.text = text.into();
        self
    }

    pub fn with_font(mut self, font: &str) -> Self {
        self.style.font = font.to_string();
        self
    }

    pub fn with_command(mut self, command: impl Into<String>) -> Self {
        self.command = command.into();
        self
    }

    pub fn with_items(mut self, items: Vec<String>) -> Self {
        self.items = items;
        self
    }

    pub fn with_image(mut self, image: impl Into<String>) -> Self {
        self.image = Some(image.into());
        self
    }

    pub fn with_align(mut self, align: HAlign) -> Self {
        self.style.align = align;
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VguiKey {
    Tab,
    Up,
    Down,
    Left,
    Right,
    Enter,
    Space,
    Escape,
    Backspace,
    Home,
    End,
    PageUp,
    PageDown,
    Char(char),
}

#[derive(Debug, Clone, PartialEq)]
pub enum UiEvent {
    Hover(Option<PanelId>),
    Focus(Option<PanelId>),
    Pressed(PanelId),
    Released(PanelId),
    Activated(PanelId),
    Toggled(PanelId, bool),
    SliderChanged(PanelId, f32),
    Selected(PanelId, usize),
    Scrolled(PanelId, f32),
    TextChanged(PanelId, String),
    Cancelled,
}

/// Retained panel tree with deterministic input/focus handling.
#[derive(Debug, Clone, Default)]
pub struct PanelTree {
    panels: Vec<Panel>,
    pub focus: Option<PanelId>,
    pub hovered: Option<PanelId>,
    pub pressed: Option<PanelId>,
    pub dragging: Option<PanelId>,
    pub pointer: (f32, f32),
    pub screen: Rect,
    pub time: f32,
}

impl PanelTree {
    pub fn new(screen: Rect) -> Self {
        Self {
            panels: Vec::new(),
            focus: None,
            hovered: None,
            pressed: None,
            dragging: None,
            pointer: (0.0, 0.0),
            screen,
            time: 0.0,
        }
    }

    pub fn add_root(&mut self, mut panel: Panel) -> PanelId {
        let id = PanelId(self.panels.len() as u32);
        panel.id = id;
        panel.parent = None;
        self.panels.push(panel);
        id
    }

    pub fn add_child(&mut self, parent: PanelId, mut panel: Panel) -> PanelId {
        let id = PanelId(self.panels.len() as u32);
        panel.id = id;
        panel.parent = Some(parent);
        self.panels.push(panel);
        if let Some(p) = self.panel_mut(parent) {
            p.children.push(id);
        }
        id
    }

    /// Add a panel from a resolved `.res` panel rectangle.
    pub fn add_from_res(
        &mut self,
        parent: Option<PanelId>,
        kind: PanelKind,
        rect: Rect,
        label: Option<String>,
    ) -> PanelId {
        let mut panel = Panel::new(kind, rect);
        if let Some(label) = label {
            panel.text = label;
        }
        match parent {
            Some(parent) => self.add_child(parent, panel),
            None => self.add_root(panel),
        }
    }

    pub fn panel(&self, id: PanelId) -> Option<&Panel> {
        self.panels.get(id.0 as usize)
    }

    pub fn panel_mut(&mut self, id: PanelId) -> Option<&mut Panel> {
        self.panels.get_mut(id.0 as usize)
    }

    pub fn panels(&self) -> &[Panel] {
        &self.panels
    }

    pub fn len(&self) -> usize {
        self.panels.len()
    }

    pub fn is_empty(&self) -> bool {
        self.panels.is_empty()
    }

    /// Advance time-based opacity transitions / pulses.
    pub fn tick(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.25);
        self.time += dt;
        let rate = (1.0 - (-8.0 * dt).exp()).clamp(0.0, 1.0);
        for panel in &mut self.panels {
            panel.opacity += (panel.target_opacity - panel.opacity) * rate;
            if (panel.target_opacity - panel.opacity).abs() < 0.002 {
                panel.opacity = panel.target_opacity;
            }
        }
    }

    pub fn set_visible(&mut self, id: PanelId, visible: bool) {
        if let Some(p) = self.panel_mut(id) {
            p.visible = visible;
            p.target_opacity = if visible { 1.0 } else { 0.0 };
        }
    }

    pub fn set_focus(&mut self, id: Option<PanelId>) -> Vec<UiEvent> {
        let id = id.filter(|&id| {
            self.panel(id)
                .is_some_and(|p| p.visible && p.enabled && p.focusable)
        });
        if self.focus == id {
            return Vec::new();
        }
        if let Some(old) = self.focus
            && let Some(p) = self.panel_mut(old)
        {
            p.focused = false;
        }
        self.focus = id;
        if let Some(new) = id
            && let Some(p) = self.panel_mut(new)
        {
            p.focused = true;
        }
        vec![UiEvent::Focus(id)]
    }

    /// Ordered list of visible, enabled, focusable panels (tab order).
    pub fn focus_order(&self) -> Vec<PanelId> {
        let order = self.draw_order();
        order
            .into_iter()
            .filter(|&id| {
                self.panel(id)
                    .is_some_and(|p| p.visible && p.enabled && p.focusable)
            })
            .collect()
    }

    /// Painter's-order list of visible panels (parents before children,
    /// siblings sorted by z then insertion order).
    pub fn draw_order(&self) -> Vec<PanelId> {
        let mut out = Vec::new();
        let roots: Vec<PanelId> = self
            .panels
            .iter()
            .filter(|p| p.parent.is_none())
            .map(|p| p.id)
            .collect();
        self.walk_order(&roots, &mut out);
        out
    }

    fn walk_order(&self, ids: &[PanelId], out: &mut Vec<PanelId>) {
        let mut sorted: Vec<&Panel> = ids
            .iter()
            .filter_map(|&id| self.panel(id))
            .filter(|p| p.visible)
            .collect();
        sorted.sort_by_key(|p| (p.z, p.id));
        for panel in sorted {
            out.push(panel.id);
            if !panel.children.is_empty() {
                self.walk_order(&panel.children, out);
            }
        }
    }

    fn effective_clip_for(&self, id: PanelId) -> Option<Rect> {
        let mut clip: Option<Rect> = None;
        let mut cur = self.panel(id).and_then(|p| p.parent);
        while let Some(parent_id) = cur {
            let Some(parent) = self.panel(parent_id) else {
                break;
            };
            if parent.clip_children {
                clip = Some(match clip {
                    Some(c) => c.intersect(parent.rect),
                    None => parent.rect,
                });
            }
            cur = parent.parent;
        }
        clip
    }

    /// Hit-test the topmost visible panel at `(x, y)` (deepest/topmost in
    /// painter's order), respecting ancestor clip rectangles.
    pub fn hit_test(&self, x: f32, y: f32) -> Option<PanelId> {
        let order = self.draw_order();
        for &id in order.iter().rev() {
            let Some(p) = self.panel(id) else {
                continue;
            };
            if !p.rect.contains(x, y) {
                continue;
            }
            if let Some(clip) = self.effective_clip_for(id)
                && !clip.contains(x, y)
            {
                continue;
            }
            return Some(id);
        }
        None
    }

    /// Topmost visible enabled focusable panel at `(x, y)`.
    pub fn hit_test_interactive(&self, x: f32, y: f32) -> Option<PanelId> {
        let order = self.draw_order();
        for &id in order.iter().rev() {
            let Some(p) = self.panel(id) else {
                continue;
            };
            if !p.focusable || !p.enabled || !p.rect.contains(x, y) {
                continue;
            }
            if let Some(clip) = self.effective_clip_for(id)
                && !clip.contains(x, y)
            {
                continue;
            }
            return Some(id);
        }
        None
    }

    fn slider_value_at(&self, id: PanelId, x: f32) -> f32 {
        match self.panel(id) {
            Some(p) if p.rect.w > 0.0 => ((x - p.rect.x) / p.rect.w).clamp(0.0, 1.0),
            _ => 0.0,
        }
    }

    fn list_index_at(&self, panel: &Panel, y: f32) -> Option<usize> {
        if panel.items.is_empty() || panel.rect.h <= 0.0 {
            return None;
        }
        let content_h = if panel.content_height > panel.rect.h {
            panel.content_height
        } else {
            panel.rect.h
        };
        let row_h = (content_h / panel.items.len().max(1) as f32).max(1.0);
        let local_y = y - panel.rect.y + panel.scroll;
        if local_y < 0.0 || local_y > panel.rect.h {
            return None;
        }
        let idx = (local_y / row_h).floor() as isize;
        if idx >= 0 && (idx as usize) < panel.items.len() {
            Some(idx as usize)
        } else {
            None
        }
    }

    /// Update hover and handle active slider drags.
    pub fn on_mouse_move(&mut self, x: f32, y: f32) -> Vec<UiEvent> {
        self.pointer = (x, y);
        let mut events = Vec::new();
        if let Some(drag_id) = self.dragging {
            let value = self.slider_value_at(drag_id, x);
            if let Some(p) = self.panel_mut(drag_id) {
                p.value = value;
            }
            events.push(UiEvent::SliderChanged(drag_id, value));
            return events;
        }
        let hit = self.hit_test_interactive(x, y);
        if hit != self.hovered {
            if let Some(old) = self.hovered
                && let Some(p) = self.panel_mut(old)
            {
                p.hovered = false;
            }
            self.hovered = hit;
            if let Some(new) = hit
                && let Some(p) = self.panel_mut(new)
            {
                p.hovered = true;
            }
            events.push(UiEvent::Hover(hit));
        }
        events
    }

    pub fn on_mouse_down(&mut self, x: f32, y: f32) -> Vec<UiEvent> {
        let mut events = self.on_mouse_move(x, y);
        let Some(hit) = self.hit_test_interactive(x, y) else {
            return events;
        };
        if self.focus != Some(hit) {
            events.extend(self.set_focus(Some(hit)));
        }
        if let Some(p) = self.panel_mut(hit) {
            p.pressed = true;
        }
        self.pressed = Some(hit);
        events.push(UiEvent::Pressed(hit));
        let kind = self.panel(hit).map(|p| p.kind);
        match kind {
            Some(PanelKind::Slider) => {
                self.dragging = Some(hit);
                let value = self.slider_value_at(hit, x);
                if let Some(p) = self.panel_mut(hit) {
                    p.value = value;
                    p.dragging = true;
                }
                events.push(UiEvent::SliderChanged(hit, value));
            }
            Some(PanelKind::TextEntry) => {
                if let Some(p) = self.panel_mut(hit) {
                    // Place caret at end for simple single-line editing.
                    let _ = p;
                }
            }
            Some(PanelKind::List) => {
                if let Some(p) = self.panel(hit).cloned() {
                    if let Some(idx) = self.list_index_at(&p, y) {
                        if let Some(panel) = self.panel_mut(hit) {
                            panel.selected = idx;
                        }
                        events.push(UiEvent::Selected(hit, idx));
                    }
                }
            }
            Some(PanelKind::Tabs) => {
                if let Some(p) = self.panel(hit).cloned() {
                    if !p.items.is_empty() && p.rect.w > 0.0 {
                        let idx = (((x - p.rect.x) / p.rect.w) * p.items.len() as f32)
                            .floor()
                            .clamp(0.0, (p.items.len() - 1) as f32)
                            as usize;
                        if let Some(panel) = self.panel_mut(hit) {
                            panel.selected = idx;
                        }
                        events.push(UiEvent::Selected(hit, idx));
                    }
                }
            }
            _ => {}
        }
        events
    }

    pub fn on_mouse_up(&mut self, x: f32, y: f32) -> Vec<UiEvent> {
        self.pointer = (x, y);
        let mut events = Vec::new();
        if let Some(drag_id) = self.dragging.take() {
            if let Some(p) = self.panel_mut(drag_id) {
                p.dragging = false;
                p.pressed = false;
            }
            events.push(UiEvent::Released(drag_id));
        }
        let Some(pressed) = self.pressed.take() else {
            return events;
        };
        if let Some(p) = self.panel_mut(pressed) {
            p.pressed = false;
        }
        let still_over = self.hit_test_interactive(x, y) == Some(pressed);
        events.push(UiEvent::Released(pressed));
        if still_over && self.panel(pressed).is_some_and(|p| p.enabled) {
            let kind = self.panel(pressed).map(|p| p.kind);
            match kind {
                Some(PanelKind::Checkbox) => {
                    let checked = if let Some(p) = self.panel_mut(pressed) {
                        p.checked = !p.checked;
                        p.checked
                    } else {
                        false
                    };
                    events.push(UiEvent::Toggled(pressed, checked));
                    events.push(UiEvent::Activated(pressed));
                }
                Some(PanelKind::Dropdown) => {
                    let next = if let Some(p) = self.panel_mut(pressed) {
                        if !p.items.is_empty() {
                            p.selected = (p.selected + 1) % p.items.len();
                        }
                        p.selected
                    } else {
                        0
                    };
                    events.push(UiEvent::Selected(pressed, next));
                    events.push(UiEvent::Activated(pressed));
                }
                Some(PanelKind::Slider) => {}
                Some(PanelKind::Tabs) => {
                    let selected = self.panel(pressed).map(|p| p.selected).unwrap_or(0);
                    events.push(UiEvent::Selected(pressed, selected));
                    events.push(UiEvent::Activated(pressed));
                }
                _ => {
                    events.push(UiEvent::Activated(pressed));
                }
            }
        }
        events
    }

    /// Mouse wheel: scrolls the topmost scrollable panel (List/Frame) under
    /// the pointer. Positive `delta` scrolls content up (scroll decreases).
    pub fn on_wheel(&mut self, delta: f32) -> Vec<UiEvent> {
        if !delta.is_finite() || delta == 0.0 {
            return Vec::new();
        }
        let order = self.draw_order();
        let mut target = None;
        for &id in order.iter().rev() {
            let Some(p) = self.panel(id) else {
                continue;
            };
            let scrollable =
                matches!(p.kind, PanelKind::List | PanelKind::Frame) && p.content_height > p.rect.h;
            if !scrollable || !p.enabled {
                continue;
            }
            if p.rect.contains(self.pointer.0, self.pointer.1)
                || p.children.iter().any(|&c| {
                    self.panel(c)
                        .is_some_and(|ch| ch.rect.contains(self.pointer.0, self.pointer.1))
                })
            {
                target = Some(id);
                break;
            }
        }
        let Some(id) = target else {
            return Vec::new();
        };
        let mut events = Vec::new();
        if let Some(p) = self.panel_mut(id) {
            let max_scroll = (p.content_height - p.rect.h).max(0.0);
            let step = 48.0 * (p.rect.h / 300.0).clamp(0.5, 2.0);
            let new_scroll = (p.scroll - delta.signum() * step).clamp(0.0, max_scroll);
            p.scroll = new_scroll;
            // Keep the selected row roughly in view.
            if !p.items.is_empty() && p.kind == PanelKind::List {
                let row_h = (p.content_height / p.items.len() as f32).max(1.0);
                let sel_top = p.selected as f32 * row_h;
                let sel_bottom = sel_top + row_h;
                if sel_top < p.scroll {
                    p.selected = ((p.scroll / row_h).floor() as usize).min(p.items.len() - 1);
                } else if sel_bottom > p.scroll + p.rect.h {
                    let visible = (p.rect.h / row_h).floor().max(1.0) as usize;
                    let first = (p.scroll / row_h).floor() as usize;
                    p.selected = (first + visible - 1).min(p.items.len() - 1);
                }
            }
            events.push(UiEvent::Scrolled(id, new_scroll));
        }
        events
    }

    /// Keyboard input routed to the currently focused panel (Tab cycles
    /// focus when no text entry captures it, or with Tab from any panel).
    pub fn on_key(&mut self, key: VguiKey) -> Vec<UiEvent> {
        let mut events = Vec::new();
        if key == VguiKey::Tab {
            let order = self.focus_order();
            if order.is_empty() {
                return events;
            }
            let next = match self.focus {
                Some(cur) => {
                    let pos = order.iter().position(|&id| id == cur).unwrap_or(0);
                    order[(pos + 1) % order.len()]
                }
                None => order[0],
            };
            events.extend(self.set_focus(Some(next)));
            return events;
        }
        let Some(focused) = self.focus else {
            if matches!(key, VguiKey::Down | VguiKey::Up) {
                let order = self.focus_order();
                if !order.is_empty() {
                    let target = if key == VguiKey::Down {
                        order[0]
                    } else {
                        order[order.len() - 1]
                    };
                    events.extend(self.set_focus(Some(target)));
                }
            }
            return events;
        };
        if self.panel(focused).is_none_or(|p| !p.enabled || !p.visible) {
            return events;
        }
        let kind = self.panel(focused).map(|p| p.kind);
        match key {
            VguiKey::Escape => events.push(UiEvent::Cancelled),
            VguiKey::Up | VguiKey::Down
                if kind != Some(PanelKind::List) && kind != Some(PanelKind::TextEntry) =>
            {
                let order = self.focus_order();
                if !order.is_empty() {
                    let pos = order.iter().position(|&id| id == focused).unwrap_or(0);
                    let next = if key == VguiKey::Down {
                        order[(pos + 1) % order.len()]
                    } else {
                        order[(pos + order.len() - 1) % order.len()]
                    };
                    events.extend(self.set_focus(Some(next)));
                }
            }
            VguiKey::Left | VguiKey::Right => match kind {
                Some(PanelKind::Slider) => {
                    let delta = if key == VguiKey::Right { 0.05 } else { -0.05 };
                    if let Some(p) = self.panel_mut(focused) {
                        p.value = (p.value + delta).clamp(0.0, 1.0);
                        events.push(UiEvent::SliderChanged(focused, p.value));
                    }
                }
                Some(PanelKind::Dropdown) => {
                    let next = if let Some(p) = self.panel_mut(focused) {
                        if !p.items.is_empty() {
                            let delta: isize = if key == VguiKey::Right { 1 } else { -1 };
                            p.selected = ((p.selected as isize + delta)
                                .rem_euclid(p.items.len() as isize))
                                as usize;
                        }
                        p.selected
                    } else {
                        0
                    };
                    events.push(UiEvent::Selected(focused, next));
                }
                Some(PanelKind::Tabs) => {
                    let next = if let Some(p) = self.panel_mut(focused) {
                        if !p.items.is_empty() {
                            let delta: isize = if key == VguiKey::Right { 1 } else { -1 };
                            p.selected = ((p.selected as isize + delta)
                                .rem_euclid(p.items.len() as isize))
                                as usize;
                        }
                        p.selected
                    } else {
                        0
                    };
                    events.push(UiEvent::Selected(focused, next));
                }
                _ => {}
            },
            VguiKey::Up | VguiKey::Down if kind == Some(PanelKind::List) => {
                if let Some(p) = self.panel_mut(focused) {
                    if !p.items.is_empty() {
                        let delta: isize = if key == VguiKey::Down { 1 } else { -1 };
                        let max = p.items.len() as isize - 1;
                        let next = (p.selected as isize + delta).clamp(0, max) as usize;
                        p.selected = next;
                        // Follow selection with scroll.
                        let row_h = (p.content_height / p.items.len() as f32).max(1.0);
                        let top = next as f32 * row_h;
                        let bottom = top + row_h;
                        if top < p.scroll {
                            p.scroll = top;
                        } else if bottom > p.scroll + p.rect.h {
                            p.scroll =
                                (bottom - p.rect.h).min((p.content_height - p.rect.h).max(0.0));
                        }
                        events.push(UiEvent::Selected(focused, next));
                    }
                }
            }
            VguiKey::PageUp | VguiKey::PageDown if kind == Some(PanelKind::List) => {
                if let Some(p) = self.panel_mut(focused) {
                    if !p.items.is_empty() {
                        let step = 5isize;
                        let delta = if key == VguiKey::PageDown {
                            step
                        } else {
                            -step
                        };
                        let max = p.items.len() as isize - 1;
                        let next = (p.selected as isize + delta).clamp(0, max) as usize;
                        p.selected = next;
                        let row_h = (p.content_height / p.items.len() as f32).max(1.0);
                        p.scroll =
                            (next as f32 * row_h).min((p.content_height - p.rect.h).max(0.0));
                        events.push(UiEvent::Selected(focused, next));
                    }
                }
            }
            VguiKey::Home | VguiKey::End if kind == Some(PanelKind::List) => {
                if let Some(p) = self.panel_mut(focused) {
                    if !p.items.is_empty() {
                        let next = if key == VguiKey::Home {
                            0
                        } else {
                            p.items.len() - 1
                        };
                        p.selected = next;
                        let row_h = (p.content_height / p.items.len() as f32).max(1.0);
                        p.scroll = if key == VguiKey::Home {
                            0.0
                        } else {
                            (p.content_height - p.rect.h).max(0.0)
                        };
                        let _ = row_h;
                        events.push(UiEvent::Selected(focused, next));
                    }
                }
            }
            VguiKey::Enter | VguiKey::Space => match kind {
                Some(PanelKind::Button) => events.push(UiEvent::Activated(focused)),
                Some(PanelKind::Checkbox) => {
                    let checked = if let Some(p) = self.panel_mut(focused) {
                        p.checked = !p.checked;
                        p.checked
                    } else {
                        false
                    };
                    events.push(UiEvent::Toggled(focused, checked));
                    events.push(UiEvent::Activated(focused));
                }
                Some(PanelKind::Dropdown) => {
                    let next = if let Some(p) = self.panel_mut(focused) {
                        if !p.items.is_empty() {
                            p.selected = (p.selected + 1) % p.items.len();
                        }
                        p.selected
                    } else {
                        0
                    };
                    events.push(UiEvent::Selected(focused, next));
                    events.push(UiEvent::Activated(focused));
                }
                Some(PanelKind::List) | Some(PanelKind::Tabs) => {
                    let selected = self.panel(focused).map(|p| p.selected).unwrap_or(0);
                    events.push(UiEvent::Selected(focused, selected));
                    events.push(UiEvent::Activated(focused));
                }
                Some(PanelKind::TextEntry) if key == VguiKey::Enter => {
                    events.push(UiEvent::Activated(focused));
                }
                _ => {}
            },
            VguiKey::Backspace if kind == Some(PanelKind::TextEntry) => {
                if let Some(p) = self.panel_mut(focused) {
                    p.text.pop();
                    events.push(UiEvent::TextChanged(focused, p.text.clone()));
                }
            }
            VguiKey::Char(ch) if kind == Some(PanelKind::TextEntry) && !ch.is_control() => {
                if let Some(p) = self.panel_mut(focused) {
                    p.text.push(ch);
                    events.push(UiEvent::TextChanged(focused, p.text.clone()));
                }
            }
            _ => {}
        }
        events
    }

    /// Draw the whole panel tree through `skin`.
    pub fn draw(&self, skin: &VguiSkin, draw: &mut DrawList, width: u32, height: u32) {
        let mut roots: Vec<&Panel> = self
            .panels
            .iter()
            .filter(|p| p.parent.is_none() && p.visible)
            .collect();
        roots.sort_by_key(|p| (p.z, p.id));
        for root in roots {
            self.draw_panel(root.id, skin, draw, width, height, 1.0);
        }
    }

    fn draw_panel(
        &self,
        id: PanelId,
        skin: &VguiSkin,
        draw: &mut DrawList,
        width: u32,
        height: u32,
        inherited_alpha: f32,
    ) {
        let Some(p) = self.panel(id) else {
            return;
        };
        if !p.visible || p.opacity <= 0.01 {
            return;
        }
        let alpha = inherited_alpha * p.opacity.clamp(0.0, 1.0);
        let s = LayoutContext::new(width, height).scale;
        let fg = p.style.fg.unwrap_or_else(|| skin.text());
        match p.kind {
            PanelKind::Panel | PanelKind::Frame => {
                skin.draw_panel(draw, p.rect, alpha);
                if let Some(bg) = p.style.bg {
                    draw.rect(p.rect, bg.fade(alpha));
                }
                if p.kind == PanelKind::Frame {
                    let title_h = (p.rect.h * 0.16).clamp(20.0 * s, 34.0 * s);
                    let title = Rect::new(p.rect.x, p.rect.y, p.rect.w, title_h);
                    draw.rect_gradient(
                        title,
                        Color::rgba8(46, 48, 54, (230.0 * alpha) as u8),
                        Color::rgba8(26, 28, 32, (230.0 * alpha) as u8),
                    );
                    draw.rect(
                        Rect::new(title.x, title.bottom() - 2.0 * s, title.w, 2.0 * s),
                        skin.accent().fade(alpha * 0.7),
                    );
                    if !p.text.is_empty() {
                        skin.draw_text(
                            draw,
                            &p.style.font,
                            height,
                            Rect::new(title.x + 10.0 * s, title.y, title.w - 20.0 * s, title.h),
                            &p.text,
                            skin.text_bright().fade(alpha),
                            HAlign::Left,
                            VAlign::Middle,
                            false,
                        );
                    }
                }
                if let Some(border) = p.style.border {
                    draw.rect_outline(
                        p.rect,
                        p.style.border_width.max(1.0) * s.max(1.0),
                        border.fade(alpha),
                    );
                }
                if p.focused {
                    draw.rect_outline(p.rect, 1.5 * s.max(1.0), skin.accent().fade(alpha * 0.8));
                }
            }
            PanelKind::Button => {
                let state = if !p.enabled {
                    ButtonState::Disabled
                } else if p.pressed {
                    ButtonState::Pressed
                } else if p.hovered || p.focused {
                    ButtonState::Hovered
                } else {
                    ButtonState::Normal
                };
                skin.draw_button(draw, p.rect, height, &p.text, state, p.style.align);
            }
            PanelKind::Label => {
                if let Some(bg) = p.style.bg {
                    draw.rect(p.rect, bg.fade(alpha));
                }
                skin.draw_text(
                    draw,
                    &p.style.font,
                    height,
                    p.rect.inset(p.style.padding * s),
                    &p.text,
                    fg.fade(alpha),
                    p.style.align,
                    p.style.valign,
                    p.style.wrap,
                );
            }
            PanelKind::Image => {
                let mut drawn = false;
                if let Some(name) = &p.image
                    && let Some(tex) = skin.texture(name)
                {
                    draw.draw_texture(tex, p.rect, Color::rgb8(255, 255, 255).fade(alpha));
                    drawn = true;
                }
                if !drawn {
                    draw.rect_gradient(
                        p.rect,
                        Color::rgba8(32, 34, 40, (220.0 * alpha) as u8),
                        Color::rgba8(14, 16, 20, (220.0 * alpha) as u8),
                    );
                    draw.rect_outline(p.rect, 1.0, skin.text_dull().fade(alpha * 0.5));
                }
                if let Some(border) = p.style.border {
                    draw.rect_outline(p.rect, p.style.border_width.max(1.0), border.fade(alpha));
                }
            }
            PanelKind::Checkbox => {
                let box_size = p.rect.h.min(22.0 * s.max(1.0));
                let box_rect = Rect::new(
                    p.rect.x,
                    p.rect.y + (p.rect.h - box_size) * 0.5,
                    box_size,
                    box_size,
                );
                skin.draw_checkbox(draw, box_rect, p.checked, p.hovered || p.focused);
                let label_rect = Rect::new(
                    box_rect.right() + 8.0 * s,
                    p.rect.y,
                    (p.rect.w - box_size - 8.0 * s).max(0.0),
                    p.rect.h,
                );
                skin.draw_text(
                    draw,
                    &p.style.font,
                    height,
                    label_rect,
                    &p.text,
                    if p.hovered || p.focused {
                        skin.text_bright().fade(alpha)
                    } else {
                        fg.fade(alpha)
                    },
                    HAlign::Left,
                    VAlign::Middle,
                    false,
                );
            }
            PanelKind::Slider => {
                let label_w = if p.text.is_empty() {
                    0.0
                } else {
                    (p.rect.w * 0.42)
                        .min(skin.text_width(&p.style.font, height, &p.text) + 12.0 * s)
                };
                if !p.text.is_empty() {
                    skin.draw_text(
                        draw,
                        &p.style.font,
                        height,
                        Rect::new(p.rect.x, p.rect.y, label_w, p.rect.h),
                        &p.text,
                        if p.focused { skin.text_bright() } else { fg }.fade(alpha),
                        HAlign::Left,
                        VAlign::Middle,
                        false,
                    );
                }
                let track = Rect::new(
                    p.rect.x + label_w,
                    p.rect.y + p.rect.h * 0.25,
                    (p.rect.w - label_w).max(10.0),
                    p.rect.h * 0.5,
                );
                skin.draw_slider(
                    draw,
                    track,
                    p.value,
                    p.hovered || p.focused || p.dragging,
                    height,
                );
            }
            PanelKind::TextEntry => {
                draw.rect(p.rect, Color::rgba8(8, 10, 14, (220.0 * alpha) as u8));
                draw.rect_outline(
                    p.rect,
                    s.max(1.0),
                    if p.focused {
                        skin.accent()
                    } else {
                        skin.text_dull().with_alpha(0.45)
                    }
                    .fade(alpha),
                );
                let inner = p.rect.inset_xy(p.style.padding * s, 2.0 * s);
                let end_x = skin.font(&p.style.font, height).draw_clipped(
                    draw,
                    inner.x,
                    inner.y + (inner.h - skin.line_height(&p.style.font, height)) * 0.5,
                    &p.text,
                    fg.fade(alpha),
                    inner.w,
                );
                if p.focused && ((self.time * 1.8) as i32) % 2 == 0 {
                    draw.rect(
                        Rect::new(
                            end_x + 1.0,
                            inner.y + 2.0 * s,
                            1.5 * s.max(1.0),
                            inner.h - 4.0 * s,
                        ),
                        skin.accent().fade(alpha),
                    );
                }
            }
            PanelKind::Dropdown => {
                let value = p.items.get(p.selected).map(String::as_str).unwrap_or("");
                skin.draw_dropdown(draw, p.rect, height, value, p.hovered || p.focused);
            }
            PanelKind::List => {
                draw.rect(p.rect, Color::rgba8(12, 14, 18, (215.0 * alpha) as u8));
                draw.rect_outline(
                    p.rect,
                    s.max(1.0),
                    skin.text_dull().with_alpha(0.4).fade(alpha),
                );
                draw.push_clip(p.rect.inset(1.0));
                let n = p.items.len().max(1) as f32;
                let row_h = (p.content_height.max(p.rect.h) / n).max(1.0);
                for (i, item) in p.items.iter().enumerate() {
                    let y = p.rect.y + 2.0 + i as f32 * row_h - p.scroll;
                    if y + row_h < p.rect.y || y > p.rect.bottom() {
                        continue;
                    }
                    let row = Rect::new(p.rect.x + 2.0, y, p.rect.w - 4.0, row_h);
                    let selected = i == p.selected;
                    if selected {
                        if let Some(tex) = skin.texture("ui/button_hover") {
                            draw.draw_texture(
                                tex,
                                row,
                                Color::rgba8(255, 255, 255, (190.0 * alpha) as u8),
                            );
                        }
                        draw.rect(
                            Rect::new(row.x, row.y, 3.0 * s, row.h),
                            skin.accent().fade(alpha),
                        );
                    }
                    skin.draw_text(
                        draw,
                        "Default",
                        height,
                        Rect::new(row.x + 8.0 * s, row.y, (row.w - 16.0 * s).max(0.0), row.h),
                        item,
                        if selected {
                            skin.color("ListPanel.SelectedTextColor", skin.accent())
                        } else {
                            fg
                        }
                        .fade(alpha),
                        HAlign::Left,
                        VAlign::Middle,
                        false,
                    );
                }
                draw.pop_clip();
                // Scrollbar thumb when content overflows.
                if p.content_height > p.rect.h {
                    let track = Rect::new(
                        p.rect.right() - 7.0 * s,
                        p.rect.y + 2.0,
                        4.0 * s,
                        p.rect.h - 4.0,
                    );
                    draw.rect(track, Color::rgba8(0, 0, 0, 140));
                    let frac = (p.rect.h / p.content_height).clamp(0.05, 1.0);
                    let thumb_h = (track.h * frac).max(8.0 * s);
                    let max_scroll = (p.content_height - p.rect.h).max(1.0);
                    let thumb_y =
                        track.y + (track.h - thumb_h) * (p.scroll / max_scroll).clamp(0.0, 1.0);
                    draw.rect(
                        Rect::new(track.x, thumb_y, track.w, thumb_h),
                        skin.accent().fade(alpha),
                    );
                }
            }
            PanelKind::Tabs => {
                let n = p.items.len().max(1) as f32;
                let tab_w = p.rect.w / n;
                for (i, item) in p.items.iter().enumerate() {
                    let rect = Rect::new(p.rect.x + i as f32 * tab_w, p.rect.y, tab_w, p.rect.h);
                    let selected = i == p.selected;
                    let state = if selected {
                        ButtonState::Pressed
                    } else if p.hovered && self.pointer.0 >= rect.x && self.pointer.0 < rect.right()
                    {
                        ButtonState::Hovered
                    } else {
                        ButtonState::Normal
                    };
                    skin.draw_button(draw, rect, height, item, state, HAlign::Center);
                    if selected {
                        draw.rect(
                            Rect::new(rect.x, rect.bottom() - 3.0 * s, rect.w, 3.0 * s),
                            skin.accent(),
                        );
                    }
                }
            }
            PanelKind::ProgressBar => {
                skin.draw_progress(draw, p.rect, p.value, skin.hud_normal(), height);
            }
            PanelKind::ScrollBar => {
                draw.rect(p.rect, Color::rgba8(8, 10, 14, 160));
                let thumb_h = (p.rect.h * 0.25).max(10.0 * s);
                let y = p.rect.y + (p.rect.h - thumb_h) * p.value.clamp(0.0, 1.0);
                draw.rect(
                    Rect::new(p.rect.x + 1.0, y, p.rect.w - 2.0, thumb_h),
                    skin.accent(),
                );
            }
        }

        // Children (clipped to this panel when requested).
        if !p.children.is_empty() {
            if p.clip_children {
                draw.push_clip(p.rect);
            }
            let mut kids: Vec<&Panel> = p
                .children
                .iter()
                .filter_map(|&cid| self.panel(cid))
                .filter(|c| c.visible)
                .collect();
            kids.sort_by_key(|c| (c.z, c.id));
            let child_ids: Vec<PanelId> = kids.iter().map(|c| c.id).collect();
            for cid in child_ids {
                self.draw_panel(cid, skin, draw, width, height, alpha);
            }
            if p.clip_children {
                draw.pop_clip();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vgui::skin::VguiSkin;

    fn demo_tree() -> (PanelTree, PanelId, PanelId, PanelId, PanelId) {
        let screen = Rect::new(0.0, 0.0, 1280.0, 720.0);
        let mut tree = PanelTree::new(screen);
        let root = tree.add_root(Panel::new(PanelKind::Panel, screen).with_text("Root"));
        let ok = tree.add_child(
            root,
            Panel::new(PanelKind::Button, Rect::new(100.0, 100.0, 200.0, 32.0))
                .with_text("OK")
                .with_command("ok"),
        );
        let check = tree.add_child(
            root,
            Panel::new(PanelKind::Checkbox, Rect::new(100.0, 160.0, 220.0, 28.0))
                .with_text("ENABLE")
                .with_command("enable"),
        );
        let slider = tree.add_child(
            root,
            Panel::new(PanelKind::Slider, Rect::new(100.0, 210.0, 200.0, 24.0)).with_text("VOLUME"),
        );
        (tree, root, ok, check, slider)
    }

    #[test]
    fn hover_focus_click_and_keyboard_activation() {
        let (mut tree, _root, ok, check, _slider) = demo_tree();
        assert_eq!(tree.hit_test(150.0, 110.0), Some(ok));
        assert_eq!(tree.hit_test(150.0, 170.0), Some(check));
        assert_eq!(tree.hit_test(5.0, 5.0), Some(PanelId(0)));
        assert_eq!(tree.hit_test_interactive(5.0, 5.0), None);
        let ev = tree.on_mouse_move(150.0, 110.0);
        assert_eq!(ev, vec![UiEvent::Hover(Some(ok))]);
        assert!(tree.panel(ok).unwrap().hovered);
        // Mouse down -> focus + pressed; release over same button -> activate.
        let ev = tree.on_mouse_down(150.0, 110.0);
        assert!(ev.contains(&UiEvent::Focus(Some(ok))));
        assert!(ev.contains(&UiEvent::Pressed(ok)));
        assert_eq!(tree.focus, Some(ok));
        let ev = tree.on_mouse_up(150.0, 110.0);
        assert!(ev.contains(&UiEvent::Activated(ok)));
        assert_eq!(tree.pressed, None);
        // Release outside does NOT activate.
        tree.on_mouse_down(150.0, 110.0);
        let ev = tree.on_mouse_up(1000.0, 500.0);
        assert!(!ev.contains(&UiEvent::Activated(ok)));
        // Keyboard tab cycles focus across focusable panels in order.
        let ordered = tree.focus_order();
        assert_eq!(ordered.len(), 3);
        tree.set_focus(Some(ok));
        let ev = tree.on_key(VguiKey::Tab);
        assert_eq!(ev, vec![UiEvent::Focus(Some(ordered[1]))]);
        let ev = tree.on_key(VguiKey::Tab);
        assert_eq!(ev, vec![UiEvent::Focus(Some(ordered[2]))]);
        let ev = tree.on_key(VguiKey::Tab);
        assert_eq!(ev, vec![UiEvent::Focus(Some(ordered[0]))]);
        // Enter activates a focused button.
        tree.set_focus(Some(ok));
        assert_eq!(tree.on_key(VguiKey::Enter), vec![UiEvent::Activated(ok)]);
        // Checkbox toggles via Space and click; clicking both toggles -> off.
        tree.set_focus(Some(check));
        let ev = tree.on_key(VguiKey::Space);
        assert!(tree.panel(check).unwrap().checked);
        assert!(ev.contains(&UiEvent::Toggled(check, true)));
        tree.on_mouse_down(150.0, 170.0);
        let ev = tree.on_mouse_up(150.0, 170.0);
        assert!(ev.contains(&UiEvent::Toggled(check, false)));
        assert!(!tree.panel(check).unwrap().checked);
        // Horizontal keys move focus between panels, Escape cancels.
        tree.set_focus(Some(ok));
        let ev = tree.on_key(VguiKey::Down);
        assert!(matches!(ev.first(), Some(UiEvent::Focus(Some(_)))));
        assert_eq!(tree.on_key(VguiKey::Escape), vec![UiEvent::Cancelled]);
    }

    #[test]
    fn slider_drag_emits_continuous_value_changes_and_clamps() {
        let (mut tree, _root, _ok, _check, slider) = demo_tree();
        let ev = tree.on_mouse_down(100.0, 220.0);
        assert!(ev.contains(&UiEvent::SliderChanged(slider, 0.0)));
        assert_eq!(tree.dragging, Some(slider));
        let ev = tree.on_mouse_move(200.0, 220.0);
        assert_eq!(ev, vec![UiEvent::SliderChanged(slider, 0.5)]);
        assert!((tree.panel(slider).unwrap().value - 0.5).abs() < 1e-5);
        let ev = tree.on_mouse_move(9999.0, 220.0);
        assert_eq!(ev, vec![UiEvent::SliderChanged(slider, 1.0)]);
        let ev = tree.on_mouse_up(9999.0, 220.0);
        assert!(ev.contains(&UiEvent::Released(slider)));
        assert_eq!(tree.dragging, None);
        // Keyboard arrows adjust a focused slider.
        tree.set_focus(Some(slider));
        let ev = tree.on_key(VguiKey::Left);
        assert_eq!(ev, vec![UiEvent::SliderChanged(slider, 0.95)]);
        assert!((tree.panel(slider).unwrap().value - 0.95).abs() < 1e-5);
    }

    #[test]
    fn list_scroll_wheel_clipping_and_selection() {
        let screen = Rect::new(0.0, 0.0, 800.0, 600.0);
        let mut tree = PanelTree::new(screen);
        let items: Vec<String> = (0..20).map(|i| format!("ITEM {i}")).collect();
        let list = tree.add_root(
            Panel::new(PanelKind::List, Rect::new(50.0, 50.0, 300.0, 120.0))
                .with_items(items.clone())
                .with_command("list"),
        );
        {
            let p = tree.panel_mut(list).unwrap();
            p.content_height = 20.0 * 24.0;
        }
        assert_eq!(tree.hit_test(60.0, 60.0), Some(list));
        // Wheel over the list scrolls and emits Scrolled.
        tree.on_mouse_move(80.0, 80.0);
        let ev = tree.on_wheel(-1.0);
        assert!(matches!(ev.first(), Some(UiEvent::Scrolled(id, s)) if *id == list && *s > 0.0));
        assert!(tree.panel(list).unwrap().scroll > 0.0);
        tree.on_wheel(1.0);
        assert_eq!(tree.panel(list).unwrap().scroll, 0.0);
        // Click selects the second visible item.
        let ev = tree.on_mouse_down(80.0, 50.0 + 24.0 + 4.0);
        assert_eq!(ev.last(), Some(&UiEvent::Selected(list, 1)));
        assert_eq!(tree.panel(list).unwrap().selected, 1);
        tree.on_mouse_up(80.0, 50.0 + 28.0);
        // Keyboard navigation follows selection and scrolls into view.
        tree.set_focus(Some(list));
        tree.on_key(VguiKey::End);
        assert_eq!(tree.panel(list).unwrap().selected, 19);
        assert!(tree.panel(list).unwrap().scroll > 0.0);
        tree.on_key(VguiKey::Home);
        assert_eq!(tree.panel(list).unwrap().selected, 0);
        assert_eq!(tree.panel(list).unwrap().scroll, 0.0);
        // Clipping: a child outside the list rect is not hit.
        let child = tree.add_child(
            list,
            Panel::new(PanelKind::Button, Rect::new(50.0, 300.0, 100.0, 30.0)).with_text("HIDDEN"),
        );
        assert_eq!(tree.hit_test(60.0, 310.0), None);
        assert_eq!(tree.hit_test_interactive(60.0, 310.0), None);
        assert!(tree.panel(child).is_some());
    }

    #[test]
    fn dropdown_tabs_text_entry_and_z_order_drawing() {
        let screen = Rect::new(0.0, 0.0, 1280.0, 720.0);
        let mut tree = PanelTree::new(screen);
        let root = tree.add_root(Panel::new(PanelKind::Panel, screen));
        let dd = tree.add_child(
            root,
            Panel::new(PanelKind::Dropdown, Rect::new(100.0, 100.0, 160.0, 24.0))
                .with_items(vec!["ON".into(), "OFF".into()]),
        );
        let tabs = tree.add_child(
            root,
            Panel::new(PanelKind::Tabs, Rect::new(100.0, 150.0, 300.0, 28.0)).with_items(vec![
                "VIDEO".into(),
                "AUDIO".into(),
                "HUD".into(),
            ]),
        );
        let entry = tree.add_child(
            root,
            Panel::new(PanelKind::TextEntry, Rect::new(100.0, 200.0, 200.0, 26.0)),
        );
        // Dropdown click cycles items.
        tree.on_mouse_down(120.0, 110.0);
        let ev = tree.on_mouse_up(120.0, 110.0);
        assert!(ev.contains(&UiEvent::Selected(dd, 1)));
        assert_eq!(tree.panel(dd).unwrap().selected, 1);
        // Tabs click selects clicked tab (third region spans 300..400).
        tree.on_mouse_down(350.0, 160.0);
        let ev = tree.on_mouse_up(350.0, 160.0);
        assert!(ev.contains(&UiEvent::Selected(tabs, 2)));
        assert_eq!(tree.panel(tabs).unwrap().selected, 2);
        // Keyboard arrows on tabs wrap.
        tree.set_focus(Some(tabs));
        assert_eq!(
            tree.on_key(VguiKey::Right),
            vec![UiEvent::Selected(tabs, 0)]
        );
        // Text entry accepts characters, backspace and emits changes.
        tree.set_focus(Some(entry));
        assert_eq!(
            tree.on_key(VguiKey::Char('m')),
            vec![UiEvent::TextChanged(entry, "m".into())]
        );
        tree.on_key(VguiKey::Char('a'));
        tree.on_key(VguiKey::Char('p'));
        assert_eq!(tree.panel(entry).unwrap().text, "map");
        tree.on_key(VguiKey::Backspace);
        assert_eq!(tree.panel(entry).unwrap().text, "ma");
        // Z-order: higher z draws later and wins hit tests on overlap.
        let low = tree.add_child(
            root,
            Panel::new(PanelKind::Button, Rect::new(500.0, 300.0, 100.0, 40.0)).with_text("LOW"),
        );
        let mut high_panel =
            Panel::new(PanelKind::Button, Rect::new(520.0, 300.0, 100.0, 40.0)).with_text("HIGH");
        high_panel.z = 5;
        let high = tree.add_child(root, high_panel);
        assert_eq!(tree.hit_test(530.0, 310.0), Some(high));
        let order = tree.draw_order();
        assert!(order.iter().position(|&id| id == low) < order.iter().position(|&id| id == high));
        // Invisible panels hide subtrees and are not hit.
        tree.set_visible(high, false);
        assert_eq!(tree.hit_test(530.0, 310.0), Some(low));
        // Draw everything through the fallback skin.
        let skin = VguiSkin::fallback();
        let mut draw = DrawList::new();
        tree.draw(&skin, &mut draw, 1280, 720);
        assert!(draw.vertex_count() > 100);
        // Opacity tick animates toward the target.
        tree.tick(0.05);
        assert!(tree.panel(high).unwrap().opacity < 1.0);
        for _ in 0..20 {
            tree.tick(0.25);
        }
        assert_eq!(tree.panel(high).unwrap().opacity, 0.0);
    }
}
