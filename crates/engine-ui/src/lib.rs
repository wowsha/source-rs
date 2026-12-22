//! source-rs UI layer: headless-testable UI state/layout plus a wgpu 2D pass.
//!
//! Everything here is original: the bitmap font in [`font`], the procedural
//! draw list + UI pipeline in [`draw`], the developer [`console`], the main /
//! pause [`menu`] and the in-game [`hud`]. None of it reads game assets.

pub mod console;
pub mod draw;
pub mod font;
pub mod hud;
pub mod loading;
pub mod menu;
pub mod vgui;

pub use draw::{Color, DrawList, Rect, TextureFilter, UiRenderer, UiTexture, UiVertex};
pub use loading::{LoadingState, draw_loading_overlay};
pub use vgui::VguiSkin;

/// Integer bitmap-font pixel scale for a target height: 1x at 360p, 2x from
/// 720p, 3x from 1080p. Integer scaling keeps the nearest-sampled glyph
/// atlas crisp at every render size while layouts scale continuously.
pub fn ui_scale(height: u32) -> u32 {
    (height / 360).max(1)
}

/// Shared UI palette (sRGB; the renderer converts per target format).
pub mod theme {
    use crate::draw::Color;

    pub const TEXT: Color = Color::rgba8(236, 238, 240, 255);
    pub const TEXT_DIM: Color = Color::rgba8(170, 176, 184, 240);
    pub const TEXT_FAINT: Color = Color::rgba8(130, 136, 144, 210);
    pub const ACCENT: Color = Color::rgba8(245, 166, 35, 255);
    pub const ACCENT_DIM: Color = Color::rgba8(245, 166, 35, 150);
    pub const ACCENT_GLOW: Color = Color::rgba8(245, 166, 35, 58);
    pub const PANEL: Color = Color::rgba8(9, 11, 15, 218);
    pub const PANEL_SOFT: Color = Color::rgba8(9, 11, 15, 150);
    pub const BACKDROP: Color = Color::rgba8(0, 0, 0, 130);
    pub const SHADOW: Color = Color::rgba8(0, 0, 0, 205);
    pub const ERROR: Color = Color::rgba8(255, 118, 108, 255);
    pub const OUTPUT: Color = Color::rgba8(226, 230, 236, 255);
    pub const CONSOLE_BG: Color = Color::rgba8(6, 8, 11, 236);
    pub const HEALTH: Color = Color::rgba8(245, 245, 245, 245);
}
