//! VGUI visual skin: scheme palette, content textures, font book and a set
//! of VGUI-style drawing primitives shared by menus, HUD, console and
//! loading overlays.

use std::collections::HashMap;
use std::sync::Arc;

use crate::draw::{Color, DrawList, Rect, TextureFilter, UiTexture};
use crate::vgui::font::{FontAtlas, FontBook};
use crate::vgui::layout::{LayoutContext, ResDocument};
use crate::vgui::scheme::Scheme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HAlign {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VAlign {
    Top,
    Middle,
    Bottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ButtonState {
    Normal,
    Hovered,
    Pressed,
    Disabled,
}

/// Shared VGUI skin. Texture/font caches use interior mutability so screens
/// can be drawn through `&VguiSkin`.
pub struct VguiSkin {
    pub scheme: Scheme,
    pub fonts: FontBook,
    resources: HashMap<String, ResDocument>,
    textures: HashMap<String, Arc<UiTexture>>,
    next_texture_id: u32,
    pub content_tag: Option<String>,
}

impl Default for VguiSkin {
    fn default() -> Self {
        Self::fallback()
    }
}

impl VguiSkin {
    /// Fallback skin: original palette from [`Scheme::fallback`], procedural
    /// panel/button textures and the embedded bitmap font.
    pub fn fallback() -> Self {
        let mut skin = Self {
            scheme: Scheme::fallback(),
            fonts: FontBook::new(),
            resources: HashMap::new(),
            textures: HashMap::new(),
            next_texture_id: 1,
            content_tag: None,
        };
        skin.install_fallback_textures();
        skin
    }

    /// Skin from a parsed scheme (merges over the fallback so missing keys
    /// and fonts still resolve).
    pub fn from_scheme(scheme: Scheme) -> Self {
        let mut skin = Self::fallback();
        let mut merged = Scheme::fallback();
        merged.merge(&scheme);
        skin.scheme = merged;
        skin.fonts.clear_atlases();
        skin
    }

    fn allocate_texture_id(&mut self) -> u32 {
        let id = self.next_texture_id.max(1);
        self.next_texture_id = id.wrapping_add(1).max(2);
        if self.next_texture_id >= 0x8000_0000 {
            self.next_texture_id = 1;
        }
        id
    }

    fn install_fallback_textures(&mut self) {
        // Vertical panel sheen: white RGB with a gentle alpha gradient so the
        // tint colour controls the final palette.
        let panel = UiTexture::new(
            self.allocate_texture_id(),
            8,
            32,
            (0..32u32)
                .flat_map(|y| {
                    let t = y as f32 / 31.0;
                    let a = (190.0 + 55.0 * (1.0 - (t - 0.18).abs() * 1.8).clamp(0.0, 1.0)).round()
                        as u8;
                    (0..8).flat_map(move |_| [255u8, 255, 255, a])
                })
                .collect(),
        );
        self.textures
            .insert("ui/panel".to_string(), Arc::new(panel));

        let mut button_pixels = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            let t = y as f32 / 31.0;
            for _ in 0..32 {
                let gloss = (1.0 - (t * 2.2).min(1.0)).powf(2.0);
                let r = (18.0 + gloss * 24.0) as u8;
                let g = (20.0 + gloss * 24.0) as u8;
                let b = (24.0 + gloss * 26.0) as u8;
                let a = (150.0 + gloss * 55.0) as u8;
                button_pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        let button = UiTexture::new(self.allocate_texture_id(), 32, 32, button_pixels);
        self.textures
            .insert("ui/button_normal".to_string(), Arc::new(button));

        let mut hover_pixels = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            let t = y as f32 / 31.0;
            for _ in 0..32 {
                let edge = (1.0 - (t * 2.0 - 1.0).abs()).powf(3.0);
                let r = 230;
                let g = (128.0 + edge * 70.0) as u8;
                let b = (16.0 + edge * 30.0) as u8;
                let a = (48.0 + edge * 110.0) as u8;
                hover_pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        let hover = UiTexture::new(self.allocate_texture_id(), 32, 32, hover_pixels);
        self.textures
            .insert("ui/button_hover".to_string(), Arc::new(hover));

        let mut pressed_pixels = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            let t = y as f32 / 31.0;
            for _ in 0..32 {
                let r = 255;
                let g = (150.0 + t * 40.0) as u8;
                let b = 20;
                let a = (105.0 + (1.0 - t) * 55.0) as u8;
                pressed_pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        let pressed = UiTexture::new(self.allocate_texture_id(), 32, 32, pressed_pixels);
        self.textures
            .insert("ui/button_pressed".to_string(), Arc::new(pressed));

        // Soft radial glow used behind focused/selected items.
        let mut glow_pixels = Vec::with_capacity(32 * 32 * 4);
        for y in 0..32u32 {
            for x in 0..32u32 {
                let dx = (x as f32 + 0.5) / 32.0 * 2.0 - 1.0;
                let dy = (y as f32 + 0.5) / 32.0 * 2.0 - 1.0;
                let d = (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0);
                let a = ((1.0 - d).powf(2.2) * 190.0).round() as u8;
                glow_pixels.extend_from_slice(&[255, 190, 70, a]);
            }
        }
        let glow = UiTexture::new(self.allocate_texture_id(), 32, 32, glow_pixels);
        self.textures.insert("ui/glow".to_string(), Arc::new(glow));

        // Horizontal fade strip for gradient panels / vignette edges.
        let fade = UiTexture::new(
            self.allocate_texture_id(),
            32,
            4,
            (0..4u32)
                .flat_map(|_| {
                    (0..32u32).flat_map(|x| {
                        let t = x as f32 / 31.0;
                        let a = ((1.0 - t).powf(1.4) * 255.0).round() as u8;
                        [0u8, 0, 0, a]
                    })
                })
                .collect(),
        );
        self.textures
            .insert("ui/fade_left".to_string(), Arc::new(fade));
    }

    /// Merge a parsed scheme resource (e.g. `ClientScheme.res`).
    pub fn load_scheme_text(&mut self, text: &str) {
        let parsed = Scheme::parse(text);
        let mut merged = Scheme::fallback();
        merged.merge(&parsed);
        self.scheme = merged;
        self.fonts.clear_atlases();
    }

    /// Parse and store a `.res` document under its normalized name.
    pub fn load_res_text(&mut self, key: &str, text: &str) {
        let doc = ResDocument::parse(text);
        self.resources.insert(normalize_res_key(key), doc);
    }

    pub fn res(&self, key: &str) -> Option<&ResDocument> {
        self.resources.get(&normalize_res_key(key))
    }

    pub fn res_count(&self) -> usize {
        self.resources.len()
    }

    /// Register decoded RGBA8 pixels for a material/texture name.
    pub fn register_texture(&mut self, name: &str, width: u32, height: u32, pixels: Vec<u8>) {
        let id = self.allocate_texture_id();
        let texture = UiTexture::new(id, width, height, pixels);
        self.textures
            .insert(normalize_texture_key(name), Arc::new(texture));
    }

    /// Register a texture that should be sampled with nearest filtering.
    pub fn register_texture_nearest(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) {
        let id = self.allocate_texture_id();
        let texture = UiTexture::new(id, width, height, pixels).with_filter(TextureFilter::Nearest);
        self.textures
            .insert(normalize_texture_key(name), Arc::new(texture));
    }

    pub fn texture(&self, name: &str) -> Option<&Arc<UiTexture>> {
        let key = normalize_texture_key(name);
        self.textures
            .get(&key)
            .or_else(|| self.textures.get("materials/"))
    }

    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    pub fn has_texture(&self, name: &str) -> bool {
        self.textures.contains_key(&normalize_texture_key(name))
    }

    pub fn register_font(&mut self, aliases: &[&str], bytes: Vec<u8>) {
        self.fonts.register_font(aliases, bytes);
    }

    pub fn has_font_bytes(&self, alias: &str) -> bool {
        self.fonts.has_raw_font(alias)
    }

    // ---- Palette ---------------------------------------------------------

    pub fn color(&self, name: &str, fallback: Color) -> Color {
        self.scheme.color_or(name, fallback)
    }

    pub fn fg(&self) -> Color {
        self.color("FgColor", Color::rgba8(255, 220, 0, 100))
    }

    pub fn bright_fg(&self) -> Color {
        self.color("BrightFg", Color::rgb8(255, 220, 0))
    }

    pub fn bg(&self) -> Color {
        self.color("BgColor", Color::rgba8(0, 0, 0, 76))
    }

    pub fn yellow(&self) -> Color {
        self.color("Yellowish", Color::rgb8(255, 160, 0))
    }

    pub fn hud_normal(&self) -> Color {
        self.color("Normal", Color::rgb8(255, 208, 64))
    }

    pub fn caution(&self) -> Color {
        self.color("Caution", Color::rgb8(255, 48, 0))
    }

    pub fn text(&self) -> Color {
        self.color("Label.TextColor", Color::rgb8(225, 225, 225))
    }

    pub fn text_bright(&self) -> Color {
        self.color("Label.TextBrightColor", Color::rgb8(255, 255, 255))
    }

    pub fn text_dull(&self) -> Color {
        self.color("Label.TextDullColor", Color::rgb8(150, 150, 150))
    }

    pub fn text_faint(&self) -> Color {
        self.text_dull().with_alpha(0.72)
    }

    pub fn accent(&self) -> Color {
        self.color("Orange", Color::rgb8(255, 155, 0))
    }

    pub fn shade(&self, alpha: f32) -> Color {
        Color::rgba8(0, 0, 0, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    pub fn dark_panel(&self) -> Color {
        self.color("Frame.BgColor", Color::rgba8(18, 20, 24, 235))
    }

    // ---- Text ------------------------------------------------------------

    pub fn font(&self, name: &str, screen_height: u32) -> Arc<FontAtlas> {
        self.fonts.resolve(&self.scheme, name, screen_height)
    }

    /// Draw text inside `rect` with horizontal/vertical alignment and
    /// clipping (or word wrap). Returns the height used.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_text(
        &self,
        draw: &mut DrawList,
        font_name: &str,
        screen_height: u32,
        rect: Rect,
        text: &str,
        color: Color,
        align: HAlign,
        valign: VAlign,
        wrap: bool,
    ) {
        if text.is_empty() || rect.w <= 0.0 || color.a <= 0.0 {
            return;
        }
        let font = self.font(font_name, screen_height);
        draw.push_clip(rect);
        if wrap {
            let lines = font.wrap(text, rect.w);
            let total_h = lines.len() as f32 * font.line_height;
            let mut y = match valign {
                VAlign::Top => rect.y,
                VAlign::Middle => rect.y + (rect.h - total_h) * 0.5,
                VAlign::Bottom => rect.bottom() - total_h,
            };
            for line in &lines {
                let w = font.measure(line);
                let x = match align {
                    HAlign::Left => rect.x,
                    HAlign::Center => rect.x + (rect.w - w) * 0.5,
                    HAlign::Right => rect.right() - w,
                };
                font.draw(draw, x, y, line, color);
                y += font.line_height;
            }
        } else {
            let collapsed: String = text
                .chars()
                .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
                .collect();
            let w = font.measure(&collapsed);
            let x = match align {
                HAlign::Left => rect.x,
                HAlign::Center => rect.x + (rect.w - w) * 0.5,
                HAlign::Right => rect.right() - w,
            };
            let y = match valign {
                VAlign::Top => rect.y,
                VAlign::Middle => rect.y + (rect.h - font.line_height) * 0.5,
                VAlign::Bottom => rect.bottom() - font.line_height,
            };
            if w <= rect.w + 0.5 {
                font.draw(draw, x, y, &collapsed, color);
            } else {
                font.draw_clipped(draw, x, y, &collapsed, color, rect.w);
            }
        }
        draw.pop_clip();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_text_shadowed(
        &self,
        draw: &mut DrawList,
        font_name: &str,
        screen_height: u32,
        rect: Rect,
        text: &str,
        color: Color,
        align: HAlign,
        valign: VAlign,
        wrap: bool,
    ) {
        let offset = (screen_height as f32 / 720.0).max(1.0);
        let shadow = Rect::new(rect.x + offset, rect.y + offset, rect.w, rect.h);
        self.draw_text(
            draw,
            font_name,
            screen_height,
            shadow,
            text,
            self.shade(0.72),
            align,
            valign,
            wrap,
        );
        self.draw_text(
            draw,
            font_name,
            screen_height,
            rect,
            text,
            color,
            align,
            valign,
            wrap,
        );
    }

    pub fn text_width(&self, font_name: &str, screen_height: u32, text: &str) -> f32 {
        self.font(font_name, screen_height).measure(text)
    }

    pub fn line_height(&self, font_name: &str, screen_height: u32) -> f32 {
        self.font(font_name, screen_height).line_height
    }

    // ---- Panels / controls ----------------------------------------------

    /// Dark translucent VGUI panel with a subtle vertical gradient and edge.
    pub fn draw_panel(&self, draw: &mut DrawList, rect: Rect, alpha: f32) {
        if rect.is_empty() {
            return;
        }
        let base = self.dark_panel();
        let top = Color::rgba8(
            (base.r * 255.0) as u8,
            (base.g * 255.0) as u8,
            (base.b * 255.0) as u8,
            ((base.a * 255.0 * alpha).round().clamp(0.0, 255.0)) as u8,
        );
        let bottom = self.bg().fade(alpha);
        draw.rect_gradient(rect, top, top.mix(bottom, 0.55));
        // Subtle sheen: keep the overlay alpha low because the sRGB target
        // blends in linear space (small linear alphas brighten noticeably).
        if let Some(tex) = self.textures.get("ui/panel") {
            draw.draw_texture(tex, rect, Color::rgba8(255, 255, 255, (14.0 * alpha) as u8));
        }
        draw.rect(
            Rect::new(rect.x, rect.y, rect.w, 1.0),
            self.text_dull().with_alpha(0.12 * alpha),
        );
    }

    /// VGUI button: textured background, orange focus/selection accent bar
    /// and label. Returns nothing; text is aligned per `align`.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_button(
        &self,
        draw: &mut DrawList,
        rect: Rect,
        screen_height: u32,
        label: &str,
        state: ButtonState,
        align: HAlign,
    ) {
        let s = LayoutContext::new(0, screen_height).scale;
        let tex_name = match state {
            ButtonState::Normal | ButtonState::Disabled => "ui/button_normal",
            ButtonState::Hovered => "ui/button_hover",
            ButtonState::Pressed => "ui/button_pressed",
        };
        if let Some(tex) = self.textures.get(tex_name) {
            draw.draw_texture(tex, rect, Color::rgba8(255, 255, 255, 235));
        } else {
            draw.rect(rect, self.bg());
        }
        let active = matches!(state, ButtonState::Hovered | ButtonState::Pressed);
        if active {
            draw.rect(Rect::new(rect.x, rect.y, 3.5 * s, rect.h), self.accent());
            let glow = Rect::new(
                rect.x - 4.0 * s,
                rect.y - 2.0 * s,
                rect.w + 8.0 * s,
                rect.h + 4.0 * s,
            );
            if let Some(tex) = self.textures.get("ui/glow") {
                draw.draw_texture(tex, glow, Color::rgba8(255, 255, 255, 60));
            }
        }
        let text_color = match state {
            ButtonState::Disabled => self.text_dull().with_alpha(0.65),
            ButtonState::Hovered | ButtonState::Pressed => self.text_bright(),
            ButtonState::Normal => self.text(),
        };
        let is_shipped_style = self.scheme.has_color("Button.ArmedTextColor");
        let label_color = if active && is_shipped_style {
            self.color("Button.ArmedTextColor", self.accent())
        } else if state == ButtonState::Normal && is_shipped_style {
            self.color("Button.TextColor", self.text())
        } else {
            text_color
        };
        let text_rect = Rect::new(
            rect.x + 12.0 * s,
            rect.y,
            (rect.w - 24.0 * s).max(0.0),
            rect.h,
        );
        self.draw_text_shadowed(
            draw,
            "UiBold",
            screen_height,
            text_rect,
            label,
            label_color,
            align,
            VAlign::Middle,
            false,
        );
    }

    /// Horizontal progress bar with dark track and filled portion.
    pub fn draw_progress(
        &self,
        draw: &mut DrawList,
        rect: Rect,
        fraction: f32,
        fill: Color,
        screen_height: u32,
    ) {
        let s = LayoutContext::new(0, screen_height).scale;
        draw.rect(rect, Color::rgba8(6, 8, 10, 205));
        let inner = rect.inset_xy(1.0 * s, 1.0 * s);
        if inner.w > 0.0 {
            let frac = if fraction.is_finite() {
                fraction.clamp(0.0, 1.0)
            } else {
                0.0
            };
            if frac > 0.0 {
                let fill_rect = Rect::new(inner.x, inner.y, inner.w * frac, inner.h);
                draw.rect_gradient(
                    fill_rect,
                    Color::rgba8(255, 255, 255, 225).mix(fill, 0.65),
                    fill,
                );
                // Bright leading edge.
                draw.rect(
                    Rect::new(
                        fill_rect.right() - 1.5 * s,
                        fill_rect.y,
                        1.5 * s,
                        fill_rect.h,
                    ),
                    self.text_bright().fade(0.8),
                );
            }
        }
        draw.rect_outline(rect, s.max(1.0), self.yellow().with_alpha(0.32));
    }

    /// Checkbox square + check mark; returns nothing.
    pub fn draw_checkbox(&self, draw: &mut DrawList, rect: Rect, checked: bool, focused: bool) {
        let box_rect = if rect.w > rect.h {
            Rect::new(
                rect.x,
                rect.y + (rect.h - rect.h.min(22.0)) * 0.5,
                rect.h.min(22.0),
                rect.h.min(22.0),
            )
        } else {
            rect
        };
        draw.rect(box_rect, Color::rgba8(10, 12, 16, 220));
        draw.rect_outline(
            box_rect,
            (box_rect.h * 0.06).max(1.0),
            if focused {
                self.accent()
            } else {
                self.text_dull()
            },
        );
        if checked {
            let inner = box_rect.inset(box_rect.w * 0.2);
            draw.rect(inner, self.accent());
            draw.rect(
                Rect::new(
                    inner.x + inner.w * 0.12,
                    inner.y + inner.h * 0.12,
                    inner.w * 0.76,
                    inner.h * 0.34,
                ),
                self.text_bright().with_alpha(0.75),
            );
        }
    }

    /// Slider track/knob with optional left/right captions.
    pub fn draw_slider(
        &self,
        draw: &mut DrawList,
        rect: Rect,
        fraction: f32,
        focused: bool,
        screen_height: u32,
    ) {
        let s = LayoutContext::new(0, screen_height).scale;
        let frac = if fraction.is_finite() {
            fraction.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let track_h = (4.0 * s).max(2.0);
        let track = Rect::new(rect.x, rect.center_y() - track_h * 0.5, rect.w, track_h);
        draw.rect(track, Color::rgba8(8, 10, 14, 220));
        draw.rect(
            Rect::new(track.x, track.y, track.w * frac, track.h),
            if focused {
                self.accent()
            } else {
                self.yellow().fade(0.8)
            },
        );
        draw.rect_outline(track, 1.0, self.text_dull().with_alpha(0.45));
        let knob_w = (8.0 * s).max(4.0);
        let knob = Rect::new(
            track.x + (track.w - knob_w) * frac,
            rect.center_y() - (knob_w * 0.85),
            knob_w,
            knob_w * 1.7,
        );
        draw.rect(
            knob,
            if focused {
                self.text_bright()
            } else {
                self.text()
            },
        );
        draw.rect_outline(knob, 1.0, self.shade(0.8));
    }

    /// Dropdown-style control (box + selected value + arrow).
    #[allow(clippy::too_many_arguments)]
    pub fn draw_dropdown(
        &self,
        draw: &mut DrawList,
        rect: Rect,
        screen_height: u32,
        value: &str,
        focused: bool,
    ) {
        let s = LayoutContext::new(0, screen_height).scale;
        draw.rect(rect, Color::rgba8(12, 14, 18, 205));
        draw.rect_outline(
            rect,
            1.0 * s.max(1.0),
            if focused {
                self.accent()
            } else {
                self.text_dull().with_alpha(0.5)
            },
        );
        let arrow_w = 14.0 * s;
        let arrow = Rect::new(rect.right() - arrow_w, rect.y, arrow_w, rect.h);
        draw.rect(arrow, self.bg());
        let cx = arrow.center_x();
        let cy = arrow.center_y();
        let tri = 4.0 * s;
        draw.quad_corners(
            [
                [cx - tri, cy - tri * 0.5],
                [cx + tri, cy - tri * 0.5],
                [cx - tri, cy + tri * 0.5],
                [cx + tri, cy + tri * 0.5],
            ],
            [[0.0; 2]; 4],
            [self.yellow(); 4],
            None,
        );
        self.draw_text(
            draw,
            "Default",
            screen_height,
            Rect::new(rect.x + 6.0 * s, rect.y, rect.w - arrow_w - 6.0 * s, rect.h),
            value,
            if focused {
                self.text_bright()
            } else {
                self.text()
            },
            HAlign::Left,
            VAlign::Middle,
            false,
        );
    }

    /// Draw the chapter/title art texture left-aligned if loaded.
    pub fn draw_title_art(&self, draw: &mut DrawList, rect: Rect) -> bool {
        self.draw_title_art_aligned(draw, rect, false)
    }

    /// Draw the chapter/title art texture horizontally centred if loaded.
    pub fn draw_title_art_centered(&self, draw: &mut DrawList, rect: Rect) -> bool {
        self.draw_title_art_aligned(draw, rect, true)
    }

    fn draw_title_art_aligned(&self, draw: &mut DrawList, rect: Rect, center: bool) -> bool {
        for name in [
            "vgui/appchooser/hl2",
            "vgui/appchooser/hl2_widescreen",
            "logos/hl2",
        ] {
            if let Some(tex) = self.texture(name) {
                let aspect = tex.width as f32 / tex.height.max(1) as f32;
                let w = rect.w.min(rect.h * aspect);
                let h = w / aspect.max(0.01);
                let x = if center {
                    rect.x + (rect.w - w) * 0.5
                } else {
                    rect.x
                };
                draw.draw_texture(
                    tex,
                    Rect::new(x, rect.y + (rect.h - h) * 0.5, w, h),
                    Color::rgb8(255, 255, 255),
                );
                return true;
            }
        }
        false
    }
}

pub fn normalize_res_key(key: &str) -> String {
    let mut s = key.trim().replace('\\', "/").to_ascii_lowercase();
    if let Some(pos) = s.rfind('/') {
        s = s[pos + 1..].to_string();
    }
    if let Some(stripped) = s.strip_suffix(".res") {
        s = stripped.to_string();
    }
    s
}

pub fn normalize_texture_key(name: &str) -> String {
    let mut s = name.trim().replace('\\', "/").to_ascii_lowercase();
    while let Some(stripped) = s.strip_prefix('/') {
        s = stripped.to_string();
    }
    for suffix in [".vmt", ".vtf"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            s = stripped.to_string();
        }
    }
    if let Some(stripped) = s.strip_prefix("materials/") {
        s = stripped.to_string();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_skin_has_textures_scheme_and_draws_button() {
        let skin = VguiSkin::fallback();
        assert!(skin.has_texture("ui/panel"));
        assert!(skin.has_texture("ui/button_hover"));
        assert!(skin.texture("materials\\ui\\panel.vmt").is_some());
        assert_eq!(
            normalize_texture_key("materials\\VGUI\\Screens\\X.VTF"),
            "vgui/screens/x"
        );
        assert_eq!(
            normalize_res_key("Resource\\OptionsSubVideo.res"),
            "optionssubvideo"
        );
        let mut draw = DrawList::new();
        skin.draw_panel(&mut draw, Rect::new(0.0, 0.0, 100.0, 50.0), 1.0);
        assert!(draw.vertex_count() >= 12);
        let before = draw.vertex_count();
        skin.draw_button(
            &mut draw,
            Rect::new(10.0, 10.0, 180.0, 32.0),
            720,
            "NEW GAME",
            ButtonState::Hovered,
            HAlign::Left,
        );
        assert!(draw.vertex_count() > before + 20);
        assert!(
            draw.vertices.iter().any(|v| v.tex != 0),
            "button uses texture quads"
        );
        // Panel/clamping helpers.
        let mut progress = DrawList::new();
        skin.draw_progress(
            &mut progress,
            Rect::new(0.0, 0.0, 100.0, 8.0),
            0.5,
            skin.yellow(),
            720,
        );
        assert!(progress.vertex_count() > 10);
    }

    #[test]
    fn scheme_text_merges_and_resources_load() {
        let mut skin = VguiSkin::fallback();
        skin.load_scheme_text(
            r#"Scheme { Colors { "Orange" "255 120 0 255" } BaseSettings { "Main.Menu.X" "90" } Fonts { "Default" { "1" { "name" "Verdana" "tall" "17" } } } }"#,
        );
        assert_eq!(skin.accent(), Color::rgb8(255, 120, 0));
        assert_eq!(skin.scheme.setting_f32("Main.Menu.X", 0.0), 90.0);
        assert_eq!(skin.scheme.resolve_font("Default", 720).tall, 17.0);
        skin.load_res_text("Resource\\Test.res", r#""R" { "B" { "ControlName" "Button" "fieldName" "B" "xpos" "1" "ypos" "2" "wide" "3" "tall" "4" } }"#);
        assert!(skin.res("test").is_some());
        assert_eq!(skin.res_count(), 1);
        skin.register_texture("vgui/test", 2, 2, vec![255; 16]);
        assert!(skin.has_texture("materials/vgui/test.vmt"));
        assert!(skin.texture("vgui/test").is_some());
    }
}
