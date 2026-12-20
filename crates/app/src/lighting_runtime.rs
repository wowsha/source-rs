//! Runtime light-style animation (P1): combines [`LightStyleState`] (64
//! Source style slots, default flicker/candle/pulse patterns and
//! `light*` entity overrides) with [`LightmapStyleAnimator`] (per-face
//! raw light blocks/atlas rects) to repack only changed faces into the
//! scene's lightmap pages. [`Self::apply_time`] bumps
//! `RenderScene::lightmap_revision` when pages changed so the renderer
//! re-uploads the page textures in place without rebuilding geometry.

use asset_bsp::BspFile;
use engine_core::scene::RenderScene;
use engine_world::{LightStyleState, LightmapStyleAnimator};

/// Per-map runtime light-style state + lightmap repacker.
pub struct LightingRuntime {
    styles: LightStyleState,
    animator: LightmapStyleAnimator,
}

impl LightingRuntime {
    /// Placeholder runtime for the boot/loading scene before a map is loaded.
    pub fn empty() -> Self {
        Self {
            styles: LightStyleState::default(),
            animator: LightmapStyleAnimator::empty(),
        }
    }

    /// Build from map entity overrides (`light*` style >= 32 patterns)
    /// and the animator produced by the world geometry build.
    pub fn new(bytes: &[u8], animator: LightmapStyleAnimator) -> Self {
        let entities = BspFile::parse(bytes)
            .ok()
            .and_then(|bsp| bsp.entities().ok())
            .unwrap_or_default();
        Self {
            styles: LightStyleState::from_entities(&entities),
            animator,
        }
    }

    /// Number of packed lightmap faces whose light styles are tracked for
    /// runtime repacking (0 = map has no animated light styles).
    pub fn animated_face_count(&self) -> usize {
        self.animator.face_count()
    }

    /// Sample style patterns at `time` seconds and repack any lightmap
    /// faces whose styles changed. Returns true when page contents were
    /// rewritten (and `scene.lightmap_revision` bumped).
    pub fn apply_time(&mut self, scene: &mut RenderScene, time: f32) -> bool {
        let _ = self.styles.update(time);
        if self.animator.face_count() == 0 {
            return false;
        }
        let changed = self
            .animator
            .repack(self.styles.intensities(), &mut scene.lightmap_pages);
        if changed {
            scene.lightmap_revision = scene.lightmap_revision.wrapping_add(1);
        }
        changed
    }
}
