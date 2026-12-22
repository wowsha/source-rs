//! Map-loading overlay state and draw list.
//!
//! [`LoadingState`] is renderer-agnostic so the headless app tests can drive
//! it without a GPU: progress updates from a map loader are monotonic and
//! visually eased by [`LoadingState::tick`], while [`LoadingState::draw`]
//! paints a full-screen dark backdrop with the target map name, the current
//! load phase and an animated progress bar. The saved/target progress is kept
//! separate from the eased/displayed value so a stalled load still animates
//! smoothly and the bar never moves backwards.

use std::sync::OnceLock;

use crate::draw::{Color, DrawList, Rect};
use crate::ui_scale;
use crate::vgui::{HAlign, VAlign, VguiSkin};

fn fallback_skin() -> &'static VguiSkin {
    static SKIN: OnceLock<VguiSkin> = OnceLock::new();
    SKIN.get_or_init(VguiSkin::fallback)
}

/// Saved progress fraction below which the overlay is still considered
/// "loading" for UI purposes.
const COMPLETE_EPSILON: f32 = 1e-6;
/// Exponential easing rate (1/s) applied to the displayed progress.
const DISPLAY_RATE: f32 = 8.0;
/// Seconds for one sheen sweep across the progress bar.
const SHEEN_PERIOD_SECS: f32 = 1.2;

/// Renderer-independent loading overlay state.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadingState {
    /// Map being loaded (or the current fallback candidate).
    map_name: String,
    /// Human-readable loader phase (e.g. `"geometry"`, `"materials"`).
    phase: String,
    target_progress: f32,
    displayed_progress: f32,
    elapsed: f32,
}

impl LoadingState {
    /// Create a fresh overlay for `map_name`.
    pub fn new(map_name: impl Into<String>) -> Self {
        Self {
            map_name: map_name.into(),
            phase: "starting".to_string(),
            target_progress: 0.0,
            displayed_progress: 0.0,
            elapsed: 0.0,
        }
    }

    pub fn map_name(&self) -> &str {
        &self.map_name
    }

    pub fn phase(&self) -> &str {
        &self.phase
    }

    /// Update the map name shown by the overlay (e.g. when a menu background
    /// loader falls through to a fallback candidate). Empty names are ignored.
    pub fn set_map_name(&mut self, map_name: impl Into<String>) {
        let map_name = map_name.into();
        if !map_name.trim().is_empty() {
            self.map_name = map_name;
        }
    }

    /// Restart the overlay for a new target map (used when a fallback loader
    /// moves on to the next background candidate).
    pub fn reset(&mut self, map_name: impl Into<String>) {
        *self = Self::new(map_name);
    }

    /// Report loader progress in `0..=1` with an optional phase label.
    /// Progress is clamped and never allowed to move backwards; a non-finite
    /// fraction is ignored.
    pub fn set_progress(&mut self, fraction: f32, phase: impl Into<String>) {
        if !fraction.is_finite() {
            return;
        }
        let fraction = fraction.clamp(0.0, 1.0);
        if fraction < self.target_progress {
            // Stale sample: ignore both its fraction and its phase label.
            return;
        }
        if fraction > self.target_progress {
            self.target_progress = fraction;
        }
        let phase = phase.into();
        if !phase.trim().is_empty() && phase != self.phase {
            self.phase = phase;
        }
    }

    /// Target (saved) loader progress in `0..=1`.
    pub fn target_progress(&self) -> f32 {
        self.target_progress
    }

    /// Eased progress currently drawn by the progress bar in `0..=1`.
    pub fn progress(&self) -> f32 {
        self.displayed_progress
    }

    /// Seconds elapsed since the overlay was created (drives the bar sheen).
    pub fn elapsed(&self) -> f32 {
        self.elapsed
    }

    /// True once the loader reported completion (target reached 1.0).
    pub fn is_complete(&self) -> bool {
        self.target_progress >= 1.0 - COMPLETE_EPSILON
    }

    /// True once the eased bar reached 100%.
    pub fn is_visually_complete(&self) -> bool {
        self.displayed_progress >= 1.0 - 1e-3
    }

    /// Advance the visual clock and ease the displayed progress toward the
    /// saved target. Non-finite or non-positive `dt` is ignored. The displayed
    /// value is monotonic and never exceeds the target.
    pub fn tick(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.25);
        self.elapsed += dt;
        let diff = self.target_progress - self.displayed_progress;
        if diff > 1e-5 {
            let alpha = (1.0 - (-DISPLAY_RATE * dt).exp()).clamp(0.0, 1.0);
            self.displayed_progress += diff * alpha;
            if (self.target_progress - self.displayed_progress).abs() <= 5e-4 {
                self.displayed_progress = self.target_progress;
            }
        }
        self.displayed_progress = self
            .displayed_progress
            .clamp(0.0, self.target_progress.clamp(0.0, 1.0));
        if self.displayed_progress < 0.0 {
            self.displayed_progress = 0.0;
        }
    }

    /// Viewport-space progress bar frame for this overlay.
    pub fn bar_rect(width: u32, height: u32) -> Rect {
        if width == 0 || height == 0 {
            return Rect::default();
        }
        let scale = ui_scale(height);
        let s = scale as f32;
        let w = width as f32;
        let h = height as f32;
        let bar_w = (w * 0.56).max((160.0 * s).min(w - 32.0 * s)).min(w);
        let bar_h = (12.0 * s).max(4.0);
        let x = ((w - bar_w) * 0.5).round();
        let y = (h * 0.58).round();
        Rect::new(x, y, bar_w, bar_h)
    }

    /// Filled portion of the progress bar for the current eased progress.
    pub fn fill_rect(&self, width: u32, height: u32) -> Rect {
        let bar = Self::bar_rect(width, height);
        if bar.w <= 0.0 || bar.h <= 0.0 {
            return Rect::default();
        }
        let scale = ui_scale(height);
        let inset = (2.0 * scale as f32).max(1.0);
        let inner = bar.inset(inset);
        let progress = self.displayed_progress.clamp(0.0, 1.0);
        Rect::new(inner.x, inner.y, (inner.w * progress).max(0.0), inner.h)
    }

    /// Draw the loading overlay onto `draw` with the fallback VGUI skin.
    pub fn draw(&self, draw: &mut DrawList, width: u32, height: u32) {
        self.draw_with_skin(fallback_skin(), draw, width, height);
    }

    /// Draw the loading overlay with a content-backed VGUI skin.
    pub fn draw_with_skin(&self, skin: &VguiSkin, draw: &mut DrawList, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        let scale = ui_scale(height);
        let s = (height as f32 / 480.0).max(0.5);
        let w = width as f32;
        let h = height as f32;
        let full = Rect::new(0.0, 0.0, w, h);
        // Opaque dark backdrop hides the stale/frozen frame underneath, with
        // the shipped VGUI background art subtly visible through a dark wash.
        draw.rect(full, Color::rgba8(4, 5, 8, 255));
        if let Some(bg) = skin.texture("vgui/screens/vgui_bg") {
            draw.draw_texture(bg, full, Color::rgba8(255, 255, 255, 42));
        }
        draw.rect_gradient(
            full,
            Color::rgba8(8, 10, 14, 212),
            Color::rgba8(2, 3, 5, 236),
        );
        // Subtle top/bottom accent rules keep the screen from looking dead.
        let rule_h = (2.0 * s).max(1.0);
        draw.rect(
            Rect::new(0.0, 0.0, w, rule_h),
            skin.accent().with_alpha(0.55),
        );
        draw.rect(
            Rect::new(0.0, h - rule_h, w, rule_h),
            skin.accent().with_alpha(0.25),
        );
        // Vignette edges.
        if let Some(fade) = skin.texture("ui/fade_left") {
            draw.draw_texture(
                fade,
                Rect::new(0.0, 0.0, w * 0.24, h),
                Color::rgba8(0, 0, 0, 190),
            );
            draw.draw_texture(
                fade,
                Rect::new(w, 0.0, -w * 0.24, h),
                Color::rgba8(0, 0, 0, 190),
            );
        }

        let heading_y = (h * 0.30).round();
        let title_h = 74.0 * s;
        let title_rect = Rect::new(w * 0.5 - w * 0.24, heading_y - 34.0 * s, w * 0.48, title_h);
        if !skin.draw_title_art_centered(draw, title_rect) {
            skin.draw_text_shadowed(
                draw,
                "Title",
                height,
                title_rect,
                "HALF-LIFE 2",
                skin.text_bright(),
                HAlign::Center,
                VAlign::Middle,
                false,
            );
        }
        let loading_y = heading_y + title_h - 16.0 * s;
        skin.draw_text_shadowed(
            draw,
            "UiBold",
            height,
            Rect::new(w * 0.5 - 160.0 * s, loading_y, 320.0 * s, 26.0 * s),
            "LOADING",
            skin.accent(),
            HAlign::Center,
            VAlign::Middle,
            false,
        );
        let map_text = if self.map_name.trim().is_empty() {
            "unknown map"
        } else {
            self.map_name.trim()
        };
        let map_y = loading_y + 30.0 * s;
        skin.draw_text(
            draw,
            "Default",
            height,
            Rect::new(w * 0.5 - w * 0.42, map_y, w * 0.84, 24.0 * s),
            map_text,
            skin.text_bright(),
            HAlign::Center,
            VAlign::Middle,
            false,
        );
        let _ = scale;

        let bar = Self::bar_rect(width, height);
        // VGUI-styled frame around the progress bar.
        let frame = bar.inset_xy(-6.0 * s, -6.0 * s);
        skin.draw_panel(draw, frame, 0.9);
        draw.rect_outline(frame, s.max(1.0), skin.yellow().with_alpha(0.35));
        draw.rect(bar, Color::rgba8(8, 10, 14, 255));
        let outline = (1.0 * s).max(1.0);
        draw.rect_outline(bar, outline, skin.accent().with_alpha(0.65));

        let inset = (2.0 * scale as f32).max(1.0);
        let inner = bar.inset(inset);
        if inner.w > 0.0 && inner.h > 0.0 {
            let fill = self.fill_rect(width, height);
            if fill.w > 0.0 {
                draw.rect_gradient(fill, Color::rgba8(255, 220, 140, 255), skin.yellow());
            }
            // Animated sheen moving across the bar track (ping-pong triangle
            // wave) so the overlay visibly animates even between progress
            // reports.
            let t = if SHEEN_PERIOD_SECS > 0.0 {
                (self.elapsed / SHEEN_PERIOD_SECS).fract().clamp(0.0, 1.0)
            } else {
                0.0
            };
            let sweep = 1.0 - (2.0 * t - 1.0).abs();
            let sheen_w = (inner.w * 0.18).max(2.0);
            let sheen_x = inner.x + (inner.w - sheen_w) * sweep;
            let sheen = Rect::new(sheen_x, inner.y, sheen_w, inner.h);
            // Clip the sheen to the filled portion so an empty bar stays empty.
            if fill.w > 0.0 {
                let left = sheen.x.max(fill.x);
                let right = sheen.right().min(fill.right());
                if right > left {
                    draw.rect(
                        Rect::new(left, sheen.y, right - left, sheen.h),
                        Color::rgba8(255, 240, 200, 120),
                    );
                }
            }
        }

        let percent = (self.displayed_progress.clamp(0.0, 1.0) * 100.0).round() as u32;
        let status_y = bar.bottom() + 18.0 * s;
        let phase = self.phase.trim();
        let status = if phase.is_empty() {
            format!("{percent}%")
        } else {
            format!("{phase}  -  {percent}%")
        };
        skin.draw_text(
            draw,
            "DefaultSmall",
            height,
            Rect::new(w * 0.5 - w * 0.42, status_y, w * 0.84, 18.0 * s),
            &status,
            skin.text_dull(),
            HAlign::Center,
            VAlign::Middle,
            false,
        );
        // Decorative corner brackets.
        let bl = 26.0 * s;
        let bt = 2.0 * s;
        let inset = 18.0 * s;
        let corners = [
            (0.0, 0.0, bl, bt, bt, bl),
            (1.0, 0.0, -bl, bt, -bt, bl),
            (0.0, 1.0, bl, -bt, bt, -bl),
            (1.0, 1.0, -bl, -bt, -bt, -bl),
        ];
        for (ax, ay, dxw, dyh, dxh, dyw) in corners {
            let x = if ax == 0.0 { inset } else { w - inset };
            let y = if ay == 0.0 { inset } else { h - inset };
            let hx = if dxw < 0.0 { x + dxw } else { x };
            let vy = if dyh < 0.0 { y + dyh } else { y };
            draw.rect(
                Rect::new(hx, vy, dxw.abs(), dyh.abs()),
                skin.accent().with_alpha(0.5),
            );
            let vx = if dxh < 0.0 { x + dxh } else { x };
            let hy = if dyw < 0.0 { y + dyw } else { y };
            draw.rect(
                Rect::new(vx, hy, dxh.abs(), dyw.abs()),
                skin.accent().with_alpha(0.5),
            );
        }
    }
}

/// Draw a loading overlay for `state` (convenience wrapper).
pub fn draw_loading_overlay(state: &LoadingState, draw: &mut DrawList, width: u32, height: u32) {
    state.draw(draw, width, height);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loading_state_progress_is_clamped_monotonic_and_eases() {
        let mut state = LoadingState::new("d1_trainstation_01");
        assert_eq!(state.map_name(), "d1_trainstation_01");
        assert_eq!(state.target_progress(), 0.0);
        assert_eq!(state.progress(), 0.0);
        assert!(!state.is_complete());

        state.set_progress(0.4, "geometry");
        assert_eq!(state.target_progress(), 0.4);
        assert_eq!(state.phase(), "geometry");
        // Displayed progress eases toward the target over ticks.
        state.tick(1.0 / 60.0);
        assert!(state.progress() > 0.0 && state.progress() < 0.4);
        let after_one = state.progress();
        state.tick(1.0 / 60.0);
        assert!(state.progress() > after_one);
        // Never moves backwards or past the target.
        state.set_progress(0.1, "stale");
        assert_eq!(state.target_progress(), 0.4);
        assert_eq!(state.phase(), "geometry");
        state.set_progress(f32::NAN, "");
        assert_eq!(state.target_progress(), 0.4);
        for _ in 0..240 {
            state.tick(1.0 / 60.0);
        }
        assert!((state.progress() - 0.4).abs() < 1e-4);
        assert!(!state.is_complete());

        // Reaching 1.0 completes and clamps out-of-range reports.
        state.set_progress(1.5, "done");
        assert_eq!(state.target_progress(), 1.0);
        assert!(state.is_complete());
        assert_eq!(state.phase(), "done");
        for _ in 0..240 {
            state.set_progress(1.5, "done");
            state.tick(1.0 / 60.0);
        }
        assert!(state.is_visually_complete());
        assert_eq!(state.progress(), 1.0);
        // Invalid dt is a no-op on the visual clock.
        let before = state.elapsed();
        state.tick(f32::NAN);
        state.tick(-1.0);
        state.tick(0.0);
        assert_eq!(state.elapsed(), before);
    }

    #[test]
    fn loading_state_map_name_ignores_empty_names() {
        let mut state = LoadingState::new("background01");
        state.set_map_name("d2_coast_01");
        assert_eq!(state.map_name(), "d2_coast_01");
        state.set_map_name("   ");
        assert_eq!(state.map_name(), "d2_coast_01");
    }

    #[test]
    fn loading_overlay_draws_backdrop_text_and_fill_bar() {
        let mut state = LoadingState::new("d1_trainstation_01");
        state.set_progress(0.5, "materials");
        for _ in 0..120 {
            state.tick(1.0 / 60.0);
        }
        let mut empty = DrawList::new();
        state.draw(&mut empty, 0, 0);
        assert_eq!(empty.vertex_count(), 0);
        state.draw(&mut empty, 0, 720);
        assert_eq!(empty.vertex_count(), 0);

        let mut draw = DrawList::new();
        state.draw(&mut draw, 1280, 720);
        assert!(
            draw.vertex_count() > 200,
            "loading overlay should draw backdrop, title, map name, bar and status: {}",
            draw.vertex_count()
        );

        let bar = LoadingState::bar_rect(1280, 720);
        assert!(bar.w > 200.0 && bar.h >= 8.0);
        assert!((bar.x + bar.w * 0.5 - 640.0).abs() <= 1.0);
        let fill = state.fill_rect(1280, 720);
        assert!(fill.w > 0.0 && fill.w < bar.w);
        let mut full = LoadingState::new("d1_trainstation_01");
        full.set_progress(1.0, "done");
        for _ in 0..240 {
            full.tick(1.0 / 60.0);
        }
        let full_fill = full.fill_rect(1280, 720);
        assert!(full_fill.w > fill.w, "fill tracks progress");
        assert!(full_fill.w <= bar.w);
    }

    #[test]
    fn loading_overlay_sheen_animates_with_elapsed_time() {
        let state_at = |ticks: usize| {
            let mut state = LoadingState::new("d1_trainstation_01");
            state.set_progress(0.9, "materials");
            for _ in 0..ticks {
                state.tick(1.0 / 60.0);
            }
            let mut draw = DrawList::new();
            state.draw(&mut draw, 640, 360);
            draw
        };
        let a = state_at(240);
        let b = state_at(250);
        assert!(a.vertex_count() > 0 && b.vertex_count() > 0);
        // The changing sheen position (and phase/percentage text) changes
        // vertex positions even when progress is unchanged.
        let diff = a
            .vertices
            .iter()
            .zip(&b.vertices)
            .filter(|(x, y)| x.pos != y.pos)
            .count();
        assert!(diff > 0, "sheen should animate over time");
    }
}
