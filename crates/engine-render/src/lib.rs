//! wgpu renderer for M1: one flat-shaded pipeline, one depth buffer.
//!
//! No frame graph yet — that arrives in M2/M3 (`docs/RENDERER.md`).
//! Implemented by the `render` agent.
//!
//! Two entry points are mandatory:
//! - `Renderer::new_headless()` + `render_rgba()` for tests (no window, no surface)
//! - a surface path used by `app` for the window

use engine_core::scene::RenderScene;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable GPU adapter")]
    NoAdapter,
    #[error("device request failed: {0}")]
    Device(String),
    #[error("surface error: {0}")]
    Surface(String),
}

/// Offscreen renderer: renders a scene to an RGBA8 buffer. Used by tests and
/// by the windowed path.
pub struct Renderer {
    _private: (),
}

impl Renderer {
    pub fn new_headless() -> Result<Self, RenderError> {
        todo!("implemented by the render agent")
    }

    /// Render `scene` at `width`x`height` and return tightly packed RGBA8.
    pub fn render_rgba(
        &mut self,
        _scene: &RenderScene,
        _camera: &engine_core::scene::Camera,
        _width: u32,
        _height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        todo!("implemented by the render agent")
    }
}
