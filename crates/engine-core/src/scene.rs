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

/// One lightmap atlas page, linear (not sRGB), tightly packed RGBA8
/// holding RGBM-packed luxels (`rgb * a * 6.0` = linear light; see
/// `docs/SHADER_FIDELITY.md` and `engine-world::lightmap`).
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
    /// Draw in the blended pass (overlays, glass) instead of opaque.
    pub translucent: bool,
    /// Water surfaces are drawn in a later pass (M7).
    pub surface: SurfaceKind,
    /// Per-vertex terrain blend weight (0 = `texture`, 1 = `texture2`), used
    /// by `WorldVertexTransition`/displacement multiblend. Empty = no blend.
    pub blend: Vec<f32>,
    /// Second base texture index (blend target); resolved by the asset layer.
    pub texture2: Option<u32>,
    /// Flat lighting tint (white when `None`). Applied to textured chunks
    /// instead of the debug colour; props/sprites carry their ambient tint.
    pub tint: Option<[f32; 3]>,
    /// Per-vertex lighting (e.g. directional leaf ambient on props),
    /// parallel to `positions`. Empty = fall back to `tint`/lightmap.
    pub vertex_light: Vec<[f32; 3]>,
    /// Scene-fog handling for this chunk (P7): normal fog, material
    /// `$nofog`, or additive-blend black fog.
    pub fog_mode: FogMode,
}

/// How a chunk interacts with the scene distance fog (`env_fog_controller`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FogMode {
    /// Normal: mix toward the fog colour in linear space.
    #[default]
    Normal,
    /// Material `$nofog`: leave the shaded colour untouched.
    Disabled,
    /// Additive materials (`$additive` / additive `$rendermode`): fade
    /// toward black instead of the fog colour so glows dim with distance.
    Additive,
}

/// What kind of pass a chunk belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceKind {
    #[default]
    Opaque,
    /// Water surface (refraction/reflection pass in M7).
    Water,
    /// Camera-facing billboard (detail sprites).
    Sprite,
}

/// Sun billboard from `env_sun` (direction points *toward* the sun).
#[derive(Debug, Clone, Copy)]
pub struct SunDesc {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub size: f32,
}

/// Exposure/tonemap from `env_tonemap_controller`.
#[derive(Debug, Clone, Copy)]
pub struct TonemapDesc {
    pub exposure: f32,
    pub percent_target: f32,
    pub min_log_lum: f32,
    pub max_log_lum: f32,
    pub rate: f32,
}

/// Per-frame fog parameters (from `env_fog_controller`).
#[derive(Debug, Clone, Copy)]
pub struct FogParams {
    pub enabled: bool,
    pub color: [f32; 3],
    pub start: f32,
    pub end: f32,
    pub max_density: f32,
}

/// 2D skybox plus optional 3D sky geometry.
#[derive(Debug, Clone, Default)]
pub struct SkyDesc {
    /// Base name from `worldspawn.skyname`, e.g. `sky_day01_01`.
    pub material_base: String,
    /// Texture indices in `RenderScene::textures` for rt/lf/bk/ft/up/dn,
    /// filled by the asset layer (world sets `None`).
    pub faces: [Option<u32>; 6],
    /// 3D skybox geometry is drawn scaled by this factor around `camera`.
    pub scale: f32,
    pub camera: [f32; 3],
    pub chunks: Vec<MeshChunk>,
}

/// Everything the renderer needs for one frame.
#[derive(Debug, Clone, Default)]
pub struct RenderScene {
    pub chunks: Vec<MeshChunk>,
    pub textures: Vec<TextureData>,
    pub lightmap_pages: Vec<LightmapPage>,
    pub fog: Option<FogParams>,
    pub sky: Option<SkyDesc>,
    pub sun: Option<SunDesc>,
    pub tonemap: Option<TonemapDesc>,
}

impl RenderScene {
    pub fn triangle_count(&self) -> usize {
        self.chunks.iter().map(|c| c.indices.len() / 3).sum()
    }
}
