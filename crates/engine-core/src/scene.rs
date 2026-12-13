//! Plain-data scene handoff between `engine-world` (producer) and
//! `engine-render` (consumer). No `wgpu` types may appear here.
//!
//! M1 keeps it deliberately minimal: flat-shaded chunks + a camera. Fields are
//! added per milestone; changes are additive.

use glam::{Mat4, Vec3};

/// A view camera in Hammer units, Z-up right-handed world.
#[derive(Debug, Clone, Copy)]
pub struct Camera {
    pub eye: Vec3,
    /// Unit forward vector (view direction).
    pub forward: Vec3,
    /// Unit up vector.
    pub up: Vec3,
    pub fov_y_deg: f32,
    pub aspect: f32,
    pub znear: f32,
    pub zfar: f32,
}

impl Camera {
    /// Right-handed view-projection with a `[0, 1]` depth range (wgpu/DX NDC).
    ///
    /// glam 0.34 moved camera constructors into `glam::camera::rh`: view math
    /// targets a Y-up right-handed view space, projection picks the NDC
    /// convention per backend. WebGPU matches DirectX here (Z 0..1, Y up).
    pub fn view_proj(&self) -> Mat4 {
        let view = glam::camera::rh::view::look_to_mat4(self.eye, self.forward, self.up);
        let proj = glam::camera::rh::proj::directx::perspective(
            self.fov_y_deg.to_radians(),
            self.aspect.max(0.0001),
            self.znear,
            self.zfar,
        );
        proj * view
    }
}

/// A CPU-side texture ready for upload (RGBA8, tightly packed).
#[derive(Debug, Clone, Default)]
pub struct TextureData {
    /// Asset path/key, e.g. `materials/brick/brickfloor001a.vtf`.
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// One lightmap atlas page, linear (not sRGB), tightly packed RGBA8.
#[derive(Debug, Clone, Default)]
pub struct LightmapPage {
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
}

/// One draw unit: positions + indices + a flat colour. Normals and
/// materials arrive in later milestones (M2/M3).
#[derive(Debug, Clone, Default)]
pub struct MeshChunk {
    pub positions: Vec<[f32; 3]>,
    /// Texture-coordinate set 0 (base texture), one per position. Empty until
    /// M2 fills it; renderers must tolerate the empty case.
    pub uv: Vec<[f32; 2]>,
    /// Lightmap UVs in atlas-page space, one per position (M3). Empty means
    /// "use the unlit/white fallback".
    pub lm_uv: Vec<[f32; 2]>,
    /// Index into `RenderScene::lightmap_pages`.
    pub lightmap_page: Option<u32>,
    pub indices: Vec<u32>,
    pub color: [f32; 3],
    /// Resolved material name (VMT path without extension), `None` until M2.
    pub material: Option<String>,
    /// Index into `RenderScene::textures`; `None`/out-of-range falls back to
    /// the flat colour.
    pub texture: Option<u32>,
    /// Alpha-test (cutout) reference in `[0, 1]`: `None` = opaque, draw
    /// every texel; `Some(reference)` = discard texels with
    /// `a < reference` before shading (Source `$alphatest` /
    /// `$alphatestreference`). Ignored by flat chunks.
    pub alpha_test: Option<f32>,
}

/// Everything the renderer needs for one frame.
#[derive(Debug, Clone, Default)]
pub struct RenderScene {
    pub chunks: Vec<MeshChunk>,
    pub textures: Vec<TextureData>,
    pub lightmap_pages: Vec<LightmapPage>,
}

impl RenderScene {
    pub fn triangle_count(&self) -> usize {
        self.chunks.iter().map(|c| c.indices.len() / 3).sum()
    }
}
