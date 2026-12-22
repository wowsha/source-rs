//! In-game VGUI-style HUD state and drawing: crosshair, health, armor/battery,
//! AUX power, ammo/clip/reserve, weapon name, objective/subtitle/prompt/toast,
//! vehicle meters and optional FPS.

use std::sync::OnceLock;

use crate::draw::{Color, DrawList, Rect};
use crate::vgui::skin::{HAlign, VAlign, VguiSkin};

/// Armor/battery colour (distinct from the AUX accent).
const ARMOR_COLOR: Color = Color::rgba8(150, 205, 255, 240);
/// Flashlight indicator colour.
const LIGHT_COLOR: Color = Color::rgba8(255, 232, 140, 245);
/// Underwater breather indicator colour.
const BREATHER_COLOR: Color = Color::rgba8(140, 220, 255, 240);

/// A transient HUD notification (fades out over the last half second).
#[derive(Debug, Clone, PartialEq)]
pub struct HudToast {
    pub text: String,
    pub remaining: f32,
    pub total: f32,
}

impl HudToast {
    pub fn new(text: impl Into<String>, duration: f32) -> Self {
        let total = duration.max(0.1);
        Self {
            text: text.into(),
            remaining: total,
            total,
        }
    }

    /// Opacity factor in `0..=1` (fades over the final 0.5 seconds).
    pub fn alpha(&self) -> f32 {
        if self.remaining <= 0.0 {
            0.0
        } else if self.remaining >= 0.5 {
            1.0
        } else {
            (self.remaining / 0.5).clamp(0.0, 1.0)
        }
    }
}

/// All gameplay HUD values. Gameplay code populates the public fields (or
/// uses the setters); defaults are sane placeholder values.
#[derive(Debug, Clone, PartialEq)]
pub struct HudState {
    pub visible: bool,
    pub crosshair: bool,
    pub health: i32,
    /// Whether the health readout is shown (hidden in HL2 Chapter 1 until
    /// the HEV suit is acquired; sandbox/default HUD state is `true`).
    pub show_health: bool,
    /// Suit battery/armor percentage (shown with health, distinct from AUX).
    pub armor: i32,
    /// HEV suit ownership: gates the AUX/flashlight/breather HUD rows.
    pub has_suit: bool,
    /// Auxiliary power `0..=100` (separate from armor/health).
    pub aux_power: f32,
    /// Flashlight currently on (indicator shown only with the suit).
    pub flashlight_on: bool,
    /// Sprint device active.
    pub sprinting: bool,
    /// Camera/player underwater (blue bands + breather cue).
    pub underwater: bool,
    pub ammo: i32,
    pub ammo_reserve: Option<i32>,
    pub weapon: String,
    /// Story / objective message shown at the top-left when present.
    pub objective: Option<String>,
    /// Active dialogue subtitle (speaker + caption) shown near the bottom.
    pub subtitle: Option<String>,
    /// Persistent contextual prompt (e.g. vehicle enter/exit) shown above
    /// the toast line.
    pub prompt: Option<String>,
    /// Vehicle health fraction (`0..=1`) drawn as a bottom-centre meter while
    /// driving; `None` on foot / when no vehicle HUD is active.
    pub vehicle_health: Option<f32>,
    /// Vehicle boost fraction (`0..=1`) drawn above the health meter when the
    /// vehicle has a boost meter; `None` otherwise.
    pub vehicle_boost: Option<f32>,
    /// Vehicle caption shown with the meters (e.g. `JEEP`).
    pub vehicle_label: String,
    pub toast: Option<HudToast>,
    pub show_fps: bool,
    pub fps: f32,
}

impl Default for HudState {
    fn default() -> Self {
        Self::new()
    }
}

impl HudState {
    pub fn new() -> Self {
        Self {
            visible: true,
            crosshair: true,
            health: 100,
            show_health: true,
            armor: 0,
            has_suit: false,
            aux_power: 0.0,
            flashlight_on: false,
            sprinting: false,
            underwater: false,
            ammo: 30,
            ammo_reserve: Some(90),
            weapon: "9MM PISTOL".to_string(),
            objective: None,
            subtitle: None,
            prompt: None,
            vehicle_health: None,
            vehicle_boost: None,
            vehicle_label: String::new(),
            toast: None,
            show_fps: false,
            fps: 0.0,
        }
    }

    /// Set (or clear, when `label` is `None`/empty) the vehicle meter state.
    /// Fractions are clamped to `0..=1`; non-finite values become `0`.
    pub fn set_vehicle_meters(
        &mut self,
        label: Option<&str>,
        health: Option<f32>,
        boost: Option<f32>,
    ) {
        let clean = |value: f32| {
            if value.is_finite() {
                value.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        match label {
            Some(label) if !label.is_empty() => {
                self.vehicle_label = label.to_string();
                self.vehicle_health = health.map(clean);
                self.vehicle_boost = boost.map(clean);
            }
            _ => {
                self.vehicle_label.clear();
                self.vehicle_health = None;
                self.vehicle_boost = None;
            }
        }
    }

    /// Show a `+ ...` notification (pickup / console feedback) for 3.5s.
    pub fn notify(&mut self, text: impl Into<String>) {
        let text = text.into();
        let text = if text.starts_with('+') {
            text
        } else {
            format!("+ {text}")
        };
        self.toast = Some(HudToast::new(text, 3.5));
    }

    pub fn set_objective(&mut self, text: Option<&str>) {
        self.objective = text.map(str::to_string);
    }

    pub fn set_weapon(&mut self, name: impl Into<String>) {
        self.weapon = name.into();
    }

    pub fn set_health(&mut self, health: i32) {
        self.health = health;
    }

    pub fn set_ammo(&mut self, ammo: i32, reserve: Option<i32>) {
        self.ammo = ammo;
        self.ammo_reserve = reserve;
    }

    /// Age the transient toast by `dt` seconds (call once per frame).
    pub fn tick(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        if let Some(toast) = &mut self.toast {
            toast.remaining -= dt.min(0.1);
            if toast.remaining <= 0.0 {
                self.toast = None;
            }
        }
    }
}

fn fallback_skin() -> &'static VguiSkin {
    static SKIN: OnceLock<VguiSkin> = OnceLock::new();
    SKIN.get_or_init(VguiSkin::fallback)
}

/// Draw the gameplay HUD with the fallback skin.
pub fn draw_hud(hud: &HudState, draw: &mut DrawList, width: u32, height: u32) {
    draw_hud_with_skin(hud, fallback_skin(), draw, width, height);
}

/// Draw an HL2-style VGUI crosshair.
fn draw_crosshair(draw: &mut DrawList, cx: f32, cy: f32, s: f32, color: Color) {
    let gap = 4.0 * s;
    let len = 7.0 * s;
    let thick = 2.0 * s;
    let arms = [
        Rect::new(cx - thick * 0.5, cy - gap - len, thick, len),
        Rect::new(cx - thick * 0.5, cy + gap, thick, len),
        Rect::new(cx - gap - len, cy - thick * 0.5, len, thick),
        Rect::new(cx + gap, cy - thick * 0.5, len, thick),
    ];
    let off = s.max(1.0) * 0.75;
    let shadow = Color::rgba8(0, 0, 0, 170);
    for arm in arms {
        draw.rect(Rect::new(arm.x + off, arm.y + off, arm.w, arm.h), shadow);
    }
    for arm in arms {
        draw.rect(arm, color);
    }
    // Centre dot.
    let dot = (1.5 * s).max(1.0);
    draw.rect(Rect::new(cx - dot * 0.5, cy - dot * 0.5, dot, dot), color);
    draw.rect(
        Rect::new(cx - dot * 0.5 + off, cy - dot * 0.5 + off, dot, dot),
        shadow,
    );
}

/// Small health cross icon.
fn draw_health_icon(draw: &mut DrawList, rect: Rect, color: Color) {
    let arm = rect.w * 0.32;
    let len = rect.w * 0.82;
    draw.rect(
        Rect::new(
            rect.center_x() - len * 0.5,
            rect.center_y() - arm * 0.5,
            len,
            arm,
        ),
        color,
    );
    draw.rect(
        Rect::new(
            rect.center_x() - arm * 0.5,
            rect.center_y() - len * 0.5,
            arm,
            len,
        ),
        color,
    );
}

/// Battery/armor icon.
fn draw_armor_icon(draw: &mut DrawList, rect: Rect, color: Color) {
    let body = rect.inset(rect.w * 0.14);
    draw.rect_outline(body, (rect.w * 0.10).max(1.0), color);
    let cap_w = body.w * 0.34;
    draw.rect(
        Rect::new(
            body.center_x() - cap_w * 0.5,
            rect.y + rect.h * 0.04,
            cap_w,
            rect.h * 0.12,
        ),
        color,
    );
    let fill = Rect::new(
        body.x + body.w * 0.18,
        body.y + body.h * 0.22,
        body.w * 0.64,
        body.h * 0.56,
    );
    draw.rect(fill, color.with_alpha(0.85));
}

/// Numeric value formatting helper (clamped non-negative).
fn clamp_pct(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Draw the gameplay HUD into `draw` using a content-backed VGUI skin.
pub fn draw_hud_with_skin(
    hud: &HudState,
    skin: &VguiSkin,
    draw: &mut DrawList,
    width: u32,
    height: u32,
) {
    if !hud.visible || width == 0 || height == 0 {
        return;
    }
    let s = (height as f32 / 480.0).max(0.5);
    let w = width as f32;
    let h = height as f32;
    let margin = 18.0 * s;
    let hud_yellow = skin.hud_normal();
    let hud_dim = skin.text_dull();

    // Underwater cue: translucent blue bands framing the view (behind HUD
    // text so readouts stay legible).
    if hud.underwater {
        let top_h = (h * 0.10).max(18.0 * s);
        let bottom_h = (h * 0.12).max(22.0 * s);
        draw.rect_gradient(
            Rect::new(0.0, 0.0, w, top_h),
            Color::rgba8(18, 92, 150, 120),
            Color::rgba8(18, 92, 150, 20),
        );
        draw.rect_gradient(
            Rect::new(0.0, h - bottom_h, w, bottom_h),
            Color::rgba8(8, 52, 104, 20),
            Color::rgba8(8, 52, 104, 150),
        );
    }

    // Crosshair: VGUI cross with centre dot.
    if hud.crosshair {
        let cx = (w * 0.5).round();
        let cy = (h * 0.5).round();
        draw_crosshair(draw, cx, cy, s, Color::rgba8(245, 245, 245, 238));
    }

    let has_weapon_readout = !hud.weapon.is_empty() || hud.ammo_reserve.is_some();

    // Bottom-left health / suit block.
    let panel_w = 176.0 * s;
    let panel_h = 42.0 * s;
    let base_y = h - margin - panel_h;
    if hud.show_health {
        let panel = Rect::new(margin, base_y, panel_w, panel_h);
        skin.draw_panel(draw, panel, 0.96);
        draw.rect_gradient(
            panel,
            Color::rgba8(255, 196, 70, 26),
            Color::rgba8(0, 0, 0, 0),
        );
        draw.rect(
            Rect::new(panel.x, panel.y, 3.0 * s, panel.h),
            hud_yellow.with_alpha(0.9),
        );
        let icon = Rect::new(panel.x + 10.0 * s, panel.y + 12.0 * s, 18.0 * s, 18.0 * s);
        draw_health_icon(draw, icon, hud_yellow);
        skin.draw_text(
            draw,
            "DefaultSmall",
            height,
            Rect::new(
                icon.right() + 7.0 * s,
                panel.y + 4.0 * s,
                60.0 * s,
                14.0 * s,
            ),
            "HEALTH",
            hud_dim,
            HAlign::Left,
            VAlign::Middle,
            false,
        );
        skin.draw_text_shadowed(
            draw,
            "HudNumbers",
            height,
            Rect::new(
                icon.right() + 7.0 * s,
                panel.y + 13.0 * s,
                panel.w - (icon.right() - panel.x) - 20.0 * s,
                24.0 * s,
            ),
            &format!("{}", hud.health.max(0)),
            skin.text_bright(),
            HAlign::Left,
            VAlign::Middle,
            false,
        );
        // Health bar along the panel bottom.
        let bar = Rect::new(
            panel.x + 10.0 * s,
            panel.bottom() - 7.0 * s,
            panel.w - 20.0 * s,
            3.0 * s,
        );
        let frac = clamp_pct(hud.health as f32 / 100.0);
        let health_fill = if hud.health <= 25 {
            skin.caution()
        } else {
            hud_yellow
        };
        draw.rect(bar, Color::rgba8(20, 22, 26, 200));
        draw.rect(
            Rect::new(bar.x, bar.y, bar.w * frac, bar.h),
            health_fill.with_alpha(0.95),
        );
    }

    // Suit readouts stacked above health: battery/armor row (blue) and a
    // clearly separate AUX power row (amber bar + flashlight/sprint/breather
    // tags). Without the suit only health (and any unsuited armor) is shown;
    // AUX/flashlight state is never displayed.
    let mut row_y = base_y;
    if hud.has_suit || hud.armor > 0 {
        let armor_value = hud.armor.clamp(0, 100);
        row_y -= 24.0 * s;
        let panel = Rect::new(margin, row_y, panel_w, 20.0 * s);
        skin.draw_panel(draw, panel, 0.88);
        draw.rect(
            Rect::new(panel.x, panel.y, 3.0 * s, panel.h),
            ARMOR_COLOR.with_alpha(0.85),
        );
        let icon = Rect::new(panel.x + 9.0 * s, panel.y + 4.0 * s, 12.0 * s, 12.0 * s);
        draw_armor_icon(draw, icon, ARMOR_COLOR);
        skin.draw_text(
            draw,
            "DefaultSmall",
            height,
            Rect::new(icon.right() + 6.0 * s, panel.y, 46.0 * s, panel.h),
            "ARMOR",
            ARMOR_COLOR,
            HAlign::Left,
            VAlign::Middle,
            false,
        );
        skin.draw_text_shadowed(
            draw,
            "Default",
            height,
            Rect::new(panel.x + 66.0 * s, panel.y, 36.0 * s, panel.h),
            &format!("{armor_value}"),
            skin.text_bright(),
            HAlign::Left,
            VAlign::Middle,
            false,
        );
        let bar = Rect::new(
            panel.x + 104.0 * s,
            panel.y + panel.h * 0.5 - 2.0 * s,
            panel.w - 112.0 * s,
            4.0 * s,
        );
        draw.rect(bar, Color::rgba8(18, 28, 40, 210));
        draw.rect(
            Rect::new(
                bar.x,
                bar.y,
                bar.w * clamp_pct(armor_value as f32 / 100.0),
                bar.h,
            ),
            ARMOR_COLOR,
        );
        draw.rect_outline(bar, 1.0, ARMOR_COLOR.with_alpha(0.35));
    }
    if hud.has_suit {
        let aux = if hud.aux_power.is_finite() {
            hud.aux_power.clamp(0.0, 100.0)
        } else {
            0.0
        };
        row_y -= 24.0 * s;
        let panel = Rect::new(margin, row_y, panel_w, 20.0 * s);
        skin.draw_panel(draw, panel, 0.88);
        draw.rect(
            Rect::new(panel.x, panel.y, 3.0 * s, panel.h),
            skin.accent().with_alpha(0.9),
        );
        skin.draw_text(
            draw,
            "DefaultSmall",
            height,
            Rect::new(panel.x + 9.0 * s, panel.y, 52.0 * s, panel.h),
            &format!("AUX {aux:.0}%"),
            skin.accent(),
            HAlign::Left,
            VAlign::Middle,
            false,
        );
        let bar = Rect::new(
            panel.x + 64.0 * s,
            panel.y + panel.h * 0.5 - 2.0 * s,
            panel.w - 72.0 * s,
            4.0 * s,
        );
        draw.rect(bar, Color::rgba8(40, 30, 14, 210));
        let aux_frac = clamp_pct(aux / 100.0);
        let fill = if aux <= 0.01 {
            skin.caution()
        } else {
            skin.accent()
        };
        if aux_frac > 0.0 {
            draw.rect(Rect::new(bar.x, bar.y, bar.w * aux_frac, bar.h), fill);
        }
        draw.rect_outline(bar, 1.0, skin.accent().with_alpha(0.35));
        // Status tags under the AUX row (only with suit).
        let mut tag_x = panel.x;
        let tag_y = panel.y - 15.0 * s;
        let mut tags: Vec<(&str, Color)> = Vec::new();
        if hud.flashlight_on {
            tags.push(("FLASHLIGHT", LIGHT_COLOR));
        }
        if hud.sprinting {
            tags.push(("SPRINT", BREATHER_COLOR));
        }
        if hud.underwater {
            if aux <= 0.01 {
                tags.push(("NO AUX", skin.caution()));
            } else {
                tags.push(("BREATHER", BREATHER_COLOR));
            }
        }
        for (label, color) in tags {
            let tw = skin.text_width("DefaultSmall", height, label);
            draw.rect(
                Rect::new(tag_x, tag_y, tw + 8.0 * s, 13.0 * s),
                Color::rgba8(8, 10, 14, 165),
            );
            draw.rect(
                Rect::new(tag_x, tag_y, 2.0 * s, 13.0 * s),
                color.with_alpha(0.9),
            );
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(tag_x + 5.0 * s, tag_y, tw + 2.0 * s, 13.0 * s),
                label,
                color,
                HAlign::Left,
                VAlign::Middle,
                false,
            );
            tag_x += tw + 12.0 * s;
        }
    }

    // Weapon + ammo bottom-right (hidden when no weapon is selected, e.g.
    // HL2 Chapter 1 campaign start).
    if has_weapon_readout {
        let wp = Rect::new(w - margin - panel_w, h - margin - panel_h, panel_w, panel_h);
        skin.draw_panel(draw, wp, 0.96);
        draw.rect_gradient(wp, Color::rgba8(255, 196, 70, 22), Color::rgba8(0, 0, 0, 0));
        draw.rect(
            Rect::new(wp.right() - 3.0 * s, wp.y, 3.0 * s, wp.h),
            hud_yellow.with_alpha(0.9),
        );
        if !hud.weapon.is_empty() {
            skin.draw_text(
                draw,
                "DefaultSmall",
                height,
                Rect::new(wp.x + 10.0 * s, wp.y + 4.0 * s, wp.w - 20.0 * s, 14.0 * s),
                &hud.weapon,
                hud_yellow,
                HAlign::Right,
                VAlign::Middle,
                false,
            );
        }
        let ammo_text = match hud.ammo_reserve {
            Some(reserve) => format!("{} / {}", hud.ammo.max(0), reserve.max(0)),
            None => format!("{}", hud.ammo.max(0)),
        };
        skin.draw_text_shadowed(
            draw,
            "HudNumbers",
            height,
            Rect::new(wp.x + 10.0 * s, wp.y + 13.0 * s, wp.w - 20.0 * s, 24.0 * s),
            &ammo_text,
            skin.text_bright(),
            HAlign::Right,
            VAlign::Middle,
            false,
        );
        let bar = Rect::new(
            wp.x + 10.0 * s,
            wp.bottom() - 7.0 * s,
            wp.w - 20.0 * s,
            3.0 * s,
        );
        draw.rect(bar, Color::rgba8(20, 22, 26, 200));
        let frac = if let Some(reserve) = hud.ammo_reserve {
            let total = hud.ammo.max(0) + reserve.max(0);
            if total > 0 {
                hud.ammo.max(0) as f32 / total as f32
            } else {
                0.0
            }
        } else {
            clamp_pct(hud.ammo as f32 / 100.0)
        };
        draw.rect(
            Rect::new(bar.x, bar.y, bar.w * frac, bar.h),
            hud_yellow.with_alpha(0.95),
        );
    }

    // Vehicle health/boost meters above the bottom-centre while driving.
    if hud.vehicle_health.is_some() || hud.vehicle_boost.is_some() {
        let bar_w = 230.0 * s;
        let bar_h = 9.0 * s;
        let row_h = 34.0 * s;
        let gap = 6.0 * s;
        let x = (w - bar_w) * 0.5;
        let label = if hud.vehicle_label.is_empty() {
            "VEHICLE"
        } else {
            hud.vehicle_label.as_str()
        };
        let mut y = h - margin - row_h;
        if let Some(health) = hud.vehicle_health {
            let fraction = clamp_pct(health);
            let panel = Rect::new(x - 10.0 * s, y - 4.0 * s, bar_w + 20.0 * s, row_h);
            skin.draw_panel(draw, panel, 0.9);
            skin.draw_text(
                draw,
                "UiBold",
                height,
                Rect::new(x, y, bar_w, 14.0 * s),
                &format!("{label} HEALTH {:.0}%", fraction * 100.0),
                hud_dim,
                HAlign::Center,
                VAlign::Middle,
                false,
            );
            let bar = Rect::new(x, y + 16.0 * s, bar_w, bar_h);
            skin.draw_progress(
                draw,
                bar,
                fraction,
                if fraction <= 0.25 {
                    skin.caution()
                } else {
                    hud_yellow
                },
                height,
            );
            y -= row_h + gap;
        }
        if let Some(boost) = hud.vehicle_boost {
            let fraction = clamp_pct(boost);
            let panel = Rect::new(x - 10.0 * s, y - 4.0 * s, bar_w + 20.0 * s, row_h);
            skin.draw_panel(draw, panel, 0.9);
            skin.draw_text(
                draw,
                "UiBold",
                height,
                Rect::new(x, y, bar_w, 14.0 * s),
                &format!("{label} BOOST {:.0}%", fraction * 100.0),
                hud_dim,
                HAlign::Center,
                VAlign::Middle,
                false,
            );
            let bar = Rect::new(x, y + 16.0 * s, bar_w, bar_h);
            skin.draw_progress(draw, bar, fraction, skin.accent(), height);
        }
    }

    // Objective / story message at the top-left over a soft VGUI panel.
    if let Some(objective) = &hud.objective {
        if !objective.is_empty() {
            let pad = 9.0 * s;
            let icon_space = 18.0 * s;
            let max_w = (w * 0.48).max(140.0 * s);
            let font = skin.font("UiBold", height);
            let text_w = font.measure(objective).min(max_w);
            let panel = Rect::new(
                margin,
                margin,
                text_w + pad * 2.0 + icon_space,
                font.line_height + pad * 1.6,
            );
            skin.draw_panel(draw, panel, 0.92);
            draw.rect(Rect::new(panel.x, panel.y, 3.0 * s, panel.h), hud_yellow);
            let icon_rect = Rect::new(
                panel.x + pad + 2.0 * s,
                panel.y + (panel.h - 14.0 * s) * 0.5,
                14.0 * s,
                14.0 * s,
            );
            if let Some(tex) = skin.texture("vgui/hud/icon_commentary_small") {
                draw.draw_texture(tex, icon_rect, Color::rgb8(255, 255, 255));
            } else {
                draw.rect_outline(icon_rect, 1.0 * s.max(1.0), hud_yellow.with_alpha(0.85));
            }
            skin.draw_text(
                draw,
                "UiBold",
                height,
                Rect::new(
                    panel.x + pad + icon_space,
                    panel.y,
                    panel.w - pad * 2.0 - icon_space,
                    panel.h,
                ),
                objective,
                skin.text_bright(),
                HAlign::Left,
                VAlign::Middle,
                false,
            );
        }
    }

    // Dialogue subtitle centered near the bottom over a soft panel.
    if let Some(subtitle) = &hud.subtitle {
        if !subtitle.is_empty() {
            let pad = 9.0 * s;
            let max_w = (w - margin * 4.0).max(120.0);
            let font = skin.font("Default", height);
            let lines = font.wrap(subtitle, max_w);
            let line_w = lines.iter().map(|l| font.measure(l)).fold(0.0f32, f32::max);
            let panel_w = (line_w + pad * 2.0).min(max_w + pad * 2.0);
            let panel_h = lines.len() as f32 * font.line_height + pad * 1.4;
            let panel = Rect::new((w - panel_w) * 0.5, h * 0.80 - panel_h, panel_w, panel_h);
            skin.draw_panel(draw, panel, 0.86);
            draw.rect_gradient(
                Rect::new(panel.x, panel.y, panel.w, 2.0 * s),
                skin.accent().with_alpha(0.7),
                skin.accent().with_alpha(0.0),
            );
            skin.draw_text(
                draw,
                "Default",
                height,
                panel.inset_xy(pad, pad * 0.6),
                subtitle,
                skin.text_bright(),
                HAlign::Center,
                VAlign::Middle,
                true,
            );
        }
    }

    // Optional FPS readout top-right.
    if hud.show_fps {
        let label = format!("FPS {:.0}", hud.fps.max(0.0));
        let box_rect = Rect::new(w - margin - 82.0 * s, margin, 82.0 * s, 20.0 * s);
        skin.draw_panel(draw, box_rect, 0.8);
        skin.draw_text(
            draw,
            "DefaultSmall",
            height,
            box_rect.inset_xy(6.0 * s, 2.0 * s),
            &label,
            hud_dim,
            HAlign::Right,
            VAlign::Middle,
            false,
        );
    }

    // Persistent contextual prompt (e.g. vehicle enter/exit) centred above
    // the transient toast line.
    if let Some(prompt) = &hud.prompt {
        if !prompt.is_empty() {
            let pad = 9.0 * s;
            let font = skin.font("UiBold", height);
            let max_w = (w - margin * 4.0).max(120.0);
            let tw = font.measure(prompt).min(max_w);
            let panel_w = tw + pad * 2.0 + 4.0 * s;
            let panel_h = font.line_height + pad * 1.4;
            let panel = Rect::new((w - panel_w) * 0.5, h * 0.58 - panel_h, panel_w, panel_h);
            skin.draw_panel(draw, panel, 0.88);
            draw.rect(
                Rect::new(panel.x, panel.y, panel.w, 2.0 * s),
                skin.accent().with_alpha(0.8),
            );
            skin.draw_text(
                draw,
                "UiBold",
                height,
                panel.inset_xy(pad, pad * 0.55),
                prompt,
                skin.accent(),
                HAlign::Center,
                VAlign::Middle,
                false,
            );
        }
    }

    // Toast (`+ ...` notification) centred below the crosshair.
    if let Some(toast) = &hud.toast {
        let alpha = toast.alpha();
        if alpha > 0.0 {
            let font = skin.font("UiBold", height);
            let pad = 8.0 * s;
            let tw = font.measure(&toast.text);
            let panel = Rect::new(
                w * 0.5 - tw * 0.5 - pad,
                h * 0.64 - pad * 0.5,
                tw + pad * 2.0,
                font.line_height + pad,
            );
            skin.draw_panel(draw, panel, 0.85 * alpha);
            skin.draw_text(
                draw,
                "UiBold",
                height,
                panel,
                &toast.text,
                skin.accent().fade(alpha),
                HAlign::Center,
                VAlign::Middle,
                false,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_defaults_and_toast_lifecycle() {
        let mut hud = HudState::new();
        assert!(hud.visible && hud.crosshair);
        assert_eq!(hud.health, 100);
        assert_eq!(hud.ammo, 30);
        assert_eq!(hud.ammo_reserve, Some(90));
        assert!(hud.toast.is_none());
        hud.notify("picked up medkit");
        let toast = hud.toast.as_ref().unwrap();
        assert_eq!(toast.text, "+ picked up medkit");
        assert_eq!(toast.alpha(), 1.0);
        // `tick` clamps each step to 0.1s; 32 steps = 3.2s elapsed.
        for _ in 0..32 {
            hud.tick(0.1);
        }
        let toast = hud.toast.as_ref().unwrap();
        assert!(
            (toast.remaining - 0.3).abs() < 1e-3,
            "remaining {}",
            toast.remaining
        );
        assert!((toast.alpha() - 0.6).abs() < 0.01);
        for _ in 0..4 {
            hud.tick(0.1);
        }
        assert!(hud.toast.is_none(), "toast expires");
        // Already-prefixed messages are not double-prefixed.
        hud.notify("+ health");
        assert_eq!(hud.toast.as_ref().unwrap().text, "+ health");
        // Vehicle meter state clamps fractions and clears cleanly.
        hud.set_vehicle_meters(Some("JEEP"), Some(1.4), Some(-0.2));
        assert_eq!(hud.vehicle_label, "JEEP");
        assert_eq!(hud.vehicle_health, Some(1.0));
        assert_eq!(hud.vehicle_boost, Some(0.0));
        hud.set_vehicle_meters(Some("JEEP"), Some(f32::NAN), None);
        assert_eq!(hud.vehicle_health, Some(0.0));
        assert_eq!(hud.vehicle_boost, None);
        hud.set_vehicle_meters(None, None, None);
        assert!(hud.vehicle_health.is_none() && hud.vehicle_boost.is_none());
        assert!(hud.vehicle_label.is_empty());
    }

    #[test]
    fn hud_draws_at_720p_and_900p() {
        let mut hud = HudState::new();
        hud.set_objective(Some("Meet Barney at the station"));
        hud.notify("picked up 9mm pistol");
        hud.show_fps = true;
        hud.fps = 59.6;
        for (w, h) in [(1280u32, 720u32), (1600, 900)] {
            let mut draw = DrawList::new();
            draw_hud(&hud, &mut draw, w, h);
            assert!(draw.vertex_count() > 100);
            // Hidden HUD draws nothing.
            let mut hidden = hud.clone();
            hidden.visible = false;
            let mut draw_hidden = DrawList::new();
            draw_hud(&hidden, &mut draw_hidden, w, h);
            assert!(draw_hidden.is_empty());
            // A full-screen quad is at least 6 vertices (the objective panel).
            let mut only_panel = DrawList::new();
            let mut hud2 = HudState::new();
            hud2.crosshair = false;
            hud2.objective = Some("Objective text".to_string());
            draw_hud(&hud2, &mut only_panel, w, h);
            assert!(only_panel.vertex_count() >= 6);
            // Vehicle health/boost meters add drawing without panicking.
            let mut base = DrawList::new();
            let mut plain = HudState::new();
            plain.crosshair = false;
            draw_hud(&plain, &mut base, w, h);
            let mut with_vehicle = DrawList::new();
            let mut meters = plain.clone();
            meters.set_vehicle_meters(Some("JEEP"), Some(0.75), Some(0.5));
            draw_hud(&meters, &mut with_vehicle, w, h);
            assert!(
                with_vehicle.vertex_count() > base.vertex_count(),
                "vehicle meters should add HUD geometry"
            );
        }
    }

    #[test]
    fn hud_aux_and_flashlight_require_suit_and_underwater_adds_cue() {
        let draw_count = |hud: &HudState| {
            let mut draw = DrawList::new();
            draw_hud(hud, &mut draw, 1280, 720);
            draw.vertex_count()
        };
        let mut base = HudState::new();
        base.crosshair = false;
        let bare = draw_count(&base);
        // Without the suit, aux/flashlight/sprint values never draw.
        let mut hidden = base.clone();
        hidden.aux_power = 73.0;
        hidden.flashlight_on = true;
        hidden.sprinting = true;
        assert_eq!(
            draw_count(&hidden),
            bare,
            "no suit -> no AUX/flashlight HUD"
        );
        // With the suit, armor + AUX rows + flashlight tag appear.
        let mut suited = base.clone();
        suited.has_suit = true;
        suited.armor = 42;
        suited.aux_power = 73.0;
        suited.flashlight_on = true;
        suited.sprinting = true;
        let suited_count = draw_count(&suited);
        assert!(
            suited_count > bare + 20,
            "suit HUD should add armor/AUX bars and tags: {bare} -> {suited_count}"
        );
        // Underwater adds the blue bands + breather cue.
        let mut submerged = suited.clone();
        submerged.underwater = true;
        assert!(draw_count(&submerged) > suited_count);
        // Hidden HUD still draws nothing with suit/underwater set.
        submerged.visible = false;
        assert_eq!(draw_count(&submerged), 0);
    }

    #[test]
    fn campaign_start_hides_health_and_weapon_readouts_until_acquired() {
        let mut hud = HudState::new();
        hud.crosshair = false;
        hud.show_health = false;
        hud.weapon.clear();
        hud.ammo = 0;
        hud.ammo_reserve = None;
        let mut draw = DrawList::new();
        draw_hud(&hud, &mut draw, 1280, 720);
        assert_eq!(
            draw.vertex_count(),
            0,
            "health/ammo/weapon/crosshair must all be hidden at campaign start"
        );
        // Acquiring the suit restores the health readout, and a weapon
        // restores the weapon + ammo readout/crosshair.
        hud.show_health = true;
        hud.has_suit = true;
        hud.crosshair = true;
        hud.weapon = "CROWBAR".to_string();
        hud.ammo = 0;
        hud.ammo_reserve = None;
        let mut acquired = DrawList::new();
        draw_hud(&hud, &mut acquired, 1280, 720);
        assert!(acquired.vertex_count() > 0);
    }

    #[test]
    fn hud_with_skin_uses_textures_for_panels_and_readouts() {
        let skin = VguiSkin::fallback();
        let mut hud = HudState::new();
        hud.has_suit = true;
        hud.armor = 60;
        hud.aux_power = 55.0;
        hud.flashlight_on = true;
        hud.objective = Some("Reach the station".into());
        hud.subtitle = Some("Barney: About time you got here.".into());
        hud.prompt = Some("[E] enter vehicle".into());
        hud.notify("+ 9mm pistol");
        hud.set_vehicle_meters(Some("JEEP"), Some(0.65), Some(0.4));
        let mut draw = DrawList::new();
        draw_hud_with_skin(&hud, &skin, &mut draw, 1280, 720);
        assert!(draw.vertex_count() > 300);
        assert!(
            draw.textures.iter().any(|t| t.id != 0),
            "VGUI panels/textures should be referenced"
        );
    }
}
