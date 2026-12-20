//! In-game HUD state and drawing: crosshair, health, ammo, weapon name,
//! objective/story message, pickup/console toast (`+ ...`) and optional FPS.

use crate::draw::{Color, DrawList, Rect};
use crate::{theme, ui_scale};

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

/// Draw the gameplay HUD into `draw` for a `width`x`height` viewport.
pub fn draw_hud(hud: &HudState, draw: &mut DrawList, width: u32, height: u32) {
    if !hud.visible {
        return;
    }
    let scale = ui_scale(height);
    let s = scale as f32;
    let w = width as f32;
    let h = height as f32;
    let text_h = DrawList::text_height(scale);
    let shadow_off = s;
    let shadow = theme::SHADOW;

    // Crosshair: four arms around the exact centre with a gap.
    if hud.crosshair {
        let cx = (w * 0.5).round();
        let cy = (h * 0.5).round();
        let gap = 3.0 * s;
        let len = 7.0 * s;
        let thick = 2.0 * s;
        let arms = [
            Rect::new(cx - thick * 0.5, cy - gap - len, thick, len),
            Rect::new(cx - thick * 0.5, cy + gap, thick, len),
            Rect::new(cx - gap - len, cy - thick * 0.5, len, thick),
            Rect::new(cx + gap, cy - thick * 0.5, len, thick),
        ];
        let off = s.max(1.0);
        for arm in arms {
            draw.rect(
                Rect::new(arm.x + off, arm.y + off, arm.w, arm.h),
                Color::rgba8(0, 0, 0, 150),
            );
        }
        for arm in arms {
            draw.rect(arm, Color::rgba8(245, 245, 245, 235));
        }
    }

    let margin = 16.0 * s;

    // Health bottom-left.
    let health_label = format!("HEALTH {}", hud.health.max(0));
    draw.text_shadowed(
        margin,
        h - margin - text_h,
        scale,
        &health_label,
        theme::HEALTH,
        shadow_off,
        shadow,
    );

    // Weapon + ammo bottom-right.
    let ammo_text = match hud.ammo_reserve {
        Some(reserve) => format!("{} / {}", hud.ammo.max(0), reserve.max(0)),
        None => format!("{}", hud.ammo.max(0)),
    };
    let right_x = w - margin;
    draw.text_right_shadowed(
        right_x,
        h - margin - text_h,
        scale,
        &ammo_text,
        theme::HEALTH,
        shadow_off,
        shadow,
    );
    if !hud.weapon.is_empty() {
        draw.text_right_shadowed(
            right_x,
            h - margin - text_h * 2.0 - 4.0 * s,
            scale,
            &hud.weapon,
            theme::ACCENT,
            shadow_off,
            shadow,
        );
    }

    // Vehicle health/boost meters above the bottom-centre while driving.
    if hud.vehicle_health.is_some() || hud.vehicle_boost.is_some() {
        let bar_w = 210.0 * s;
        let bar_h = 10.0 * s;
        let row_h = text_h + 2.0 * s + bar_h;
        let row_gap = 6.0 * s;
        let x = (w - bar_w) * 0.5;
        let label = if hud.vehicle_label.is_empty() {
            "VEHICLE"
        } else {
            hud.vehicle_label.as_str()
        };
        let mut y = h - margin - row_h;
        if let Some(health) = hud.vehicle_health {
            let fraction = if health.is_finite() {
                health.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let caption = format!("{label} HEALTH {:.0}%", fraction * 100.0);
            draw.text_centered_shadowed(
                w * 0.5,
                y,
                scale,
                &caption,
                theme::TEXT_DIM,
                shadow_off,
                shadow,
            );
            let bar = Rect::new(x, y + text_h + 2.0 * s, bar_w, bar_h);
            draw.rect(bar, theme::PANEL_SOFT);
            draw.rect(
                Rect::new(bar.x, bar.y, bar.w * fraction, bar.h),
                theme::HEALTH,
            );
            draw.rect_outline(bar, s.max(1.0), theme::TEXT_FAINT);
            y -= row_h + row_gap;
        }
        if let Some(boost) = hud.vehicle_boost {
            let fraction = if boost.is_finite() {
                boost.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let caption = format!("{label} BOOST {:.0}%", fraction * 100.0);
            draw.text_centered_shadowed(
                w * 0.5,
                y,
                scale,
                &caption,
                theme::TEXT_DIM,
                shadow_off,
                shadow,
            );
            let bar = Rect::new(x, y + text_h + 2.0 * s, bar_w, bar_h);
            draw.rect(bar, theme::PANEL_SOFT);
            draw.rect(
                Rect::new(bar.x, bar.y, bar.w * fraction, bar.h),
                theme::ACCENT,
            );
            draw.rect_outline(bar, s.max(1.0), theme::ACCENT_DIM);
        }
    }

    // Objective / story message at the top-left over a soft panel.
    if let Some(objective) = &hud.objective {
        if !objective.is_empty() {
            let pad = 6.0 * s;
            let text_w = DrawList::text_width(objective, scale);
            let panel = Rect::new(
                margin,
                margin,
                (text_w + pad * 2.0 + 3.0 * s).min(w - margin * 2.0),
                text_h + pad * 2.0,
            );
            draw.rect(panel, theme::PANEL_SOFT);
            draw.rect(Rect::new(panel.x, panel.y, 3.0 * s, panel.h), theme::ACCENT);
            draw.text_shadowed_clipped(
                panel.x + pad + 2.0 * s,
                panel.y + pad,
                scale,
                objective,
                theme::TEXT,
                shadow_off,
                shadow,
                panel.w - pad * 2.0,
            );
        }
    }

    // Dialogue subtitle centered near the bottom over a soft panel.
    if let Some(subtitle) = &hud.subtitle {
        if !subtitle.is_empty() {
            let pad = 6.0 * s;
            let text_w = DrawList::text_width(subtitle, scale);
            let max_w = (w - margin * 4.0).max(80.0);
            let panel_w = (text_w + pad * 2.0 + 3.0 * s).min(max_w);
            let panel = Rect::new(
                (w - panel_w) * 0.5,
                h * 0.78 - text_h - pad,
                panel_w,
                text_h + pad * 2.0,
            );
            draw.rect(panel, theme::PANEL_SOFT);
            draw.text_shadowed_clipped(
                panel.x + pad + 2.0 * s,
                panel.y + pad,
                scale,
                subtitle,
                theme::TEXT,
                shadow_off,
                shadow,
                panel.w - pad * 2.0,
            );
        }
    }

    // Optional FPS readout top-right.
    if hud.show_fps {
        let label = format!("FPS {:.0}", hud.fps.max(0.0));
        draw.text_right_shadowed(
            w - margin,
            margin,
            scale,
            &label,
            theme::TEXT_DIM,
            shadow_off,
            shadow,
        );
    }

    // Persistent contextual prompt (e.g. vehicle enter/exit) centred above
    // the transient toast line.
    if let Some(prompt) = &hud.prompt {
        if !prompt.is_empty() {
            let text_w = DrawList::text_width(prompt, scale);
            let pad = 6.0 * s;
            let max_w = (w - margin * 4.0).max(80.0);
            let panel_w = (text_w + pad * 2.0 + 3.0 * s).min(max_w);
            let panel = Rect::new(
                (w - panel_w) * 0.5,
                h * 0.58 - text_h - pad,
                panel_w,
                text_h + pad * 2.0,
            );
            draw.rect(panel, theme::PANEL_SOFT);
            draw.text_shadowed_clipped(
                panel.x + pad + 1.5 * s,
                panel.y + pad,
                scale,
                prompt,
                theme::ACCENT,
                shadow_off,
                shadow,
                panel.w - pad * 2.0,
            );
        }
    }

    // Toast (`+ ...` notification) centred below the crosshair.
    if let Some(toast) = &hud.toast {
        let alpha = toast.alpha();
        if alpha > 0.0 {
            let color = theme::ACCENT.fade(alpha);
            let shadow_alpha = shadow.fade(alpha);
            draw.text_centered_shadowed(
                w * 0.5,
                h * 0.64,
                scale,
                &toast.text,
                color,
                shadow_off,
                shadow_alpha,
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
}
