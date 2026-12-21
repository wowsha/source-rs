//! wgpu renderer: a flat-shaded pipeline plus (M2) a textured pipeline,
//! extended in M3 with baked-lightmap modulation, sharing one vertex
//! layout and one depth buffer. P1 packs RGBM lightmaps (range 0..6)
//! from the HDR lighting lump. M7/P7 adds fog in the shared camera
//! uniform (linear light, squared factor; shared `apply_fog_scene` in
//! `scene_common.wgsl`), a 2D sky
//! cube after opaque geometry, then back-to-front translucent chunks.
//! M7b adds an `env_sun` disc (additive, after the sky), exposure from
//! `env_tonemap_controller` applied in every fragment shader after
//! fog and before the target's sRGB encode, and a water refraction
//! pass: opaque+sky+sun are drawn first, the colour and depth targets
//! are copied, and water then samples the copies (noclip indirect-pass
//! order; see `water.wgsl`). No frame graph yet — that arrives in
//! later milestones (`docs/RENDERER.md`).
//!
//! Pipeline design: two render pipelines, chosen over one pipeline with
//! a dummy-texture bind for flat chunks — the flat path keeps its exact
//! M1 layout (group 0 only), the textured path adds group 1 (bind group
//! 0 = camera uniform, 1 = base texture + lightmap page, each with its
//! own sampler). Both share the vertex layout and vertex shader shape.
//!
//! Upload caching (M3, extended): scene textures, lightmap pages,
//! their bind groups, and per-chunk vertex/index buffers (see
//! [`SceneCache`]) are uploaded once per scene signature instead of on
//! every frame; both entry points share that cache. The camera uniform
//! buffer/bind group and the render pipelines are likewise created
//! once (pipelines keyed by target format) and only their contents /
//! bindings are refreshed per frame.
//!
//! Two entry points are mandatory:
//! - [`Renderer::new_headless`] + [`Renderer::render_rgba`] for tests (no
//!   window, no surface).
//! - [`WindowRenderer::new`] + [`WindowRenderer::render`] for the viewer:
//!   `app` owns winit, this crate owns the `wgpu` surface, and frames are
//!   presented without any readback. Both paths share the WGSL, pipeline
//!   construction and chunk-draw loop below.

use std::collections::HashMap;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use engine_core::scene::{
    Camera, CubemapData, FogMode, FogParams, LightmapPage, MeshChunk, RenderScene, SkyDesc,
    SunDesc, SurfaceKind, TextureData, TonemapDesc,
};
use glam::Mat4;
use thiserror::Error;
use wgpu::util::DeviceExt;

mod billboards;
mod dynamic;
mod impact_decals;
mod material_fx;
pub mod particles;
mod post;
pub mod skinned;
mod sky3d;
mod water_fx;

pub use dynamic::{
    DynamicModel, DynamicModelFrame, DynamicModelInstance, DynamicModelLighting, DynamicModelMesh,
};
pub use impact_decals::ImpactDecalRenderer;
pub use post::HISTOGRAM_BUCKETS;

use material_fx::{
    DynamicLightsUniform, MaterialExtUniform, MaterialFxUniform, UploadedCubemap,
    chunk_vertex_normal, fx_digest, make_cubemap_sampler, upload_cubemap,
};
use water_fx::{WaterFxUniform, water_params_digest};

#[derive(Debug, Error)]
pub enum RenderError {
    #[error("no suitable GPU adapter")]
    NoAdapter,
    #[error("device request failed: {0}")]
    Device(String),
    #[error("surface error: {0}")]
    Surface(String),
    #[error("invalid render dimensions: {0}")]
    InvalidDimensions(String),
    #[error("readback failed: {0}")]
    Readback(String),
}

/// Default multiplier applied to sampled lightmap texels before they
/// modulate the base texture (P1/P2 calibration).
///
/// The P1 HDR lightmap pipeline decodes ColorRGBExp32 luxels unclamped,
/// RGBM-packs them into linear range 0..6 (`RGBM_SCALE = 6.0`, matching
/// noclip `Lightmap.ts`), and prefers the HDR lighting lump. The default
/// diffuse curve is `LightingMode::Linear` with scale 1.0 — noclip's
/// `A_lin * L_lin * toneScale` with no light-term clamp — so overbright
/// and bounce luxels keep their gradients instead of plateauing at the
/// albedo. Chunks with no usable lightmap ignore the scale entirely
/// (their light term is exactly white). Overrides remain available via
/// `--lightmap-scale` / `set_lightmap_scale` for A/B tuning.
pub const DEFAULT_LIGHTMAP_SCALE: f32 = 1.0;

/// Colour-curve mode for lightmapped diffuse shading (`lighting_mode`
/// uniform; see `scene_common.wgsl` for the shader-side formulae shared
/// by the textured and water pipelines).
///
/// Reference points:
/// - **Linear (default, P1)**: noclip's HDR path —
///   `A_lin * (L_lin * scale)`, exposure after fog, no upper clamp on
///   light. Lightmap pages carry RGBM-unpacked linear light up to 6.0.
/// - **GammaSpace**: emulation of the believed Source DX9 LDR path
///   (`pow(pow(A_lin,1/2.2) * pow(L_lin,1/2.2) * scale, 2.2)`); kept as
///   an A/B mode. The light term is unclamped (P2 plateau fix).
/// - **GammaLightmap**: gamma-encode only the lightmap, linear albedo
///   multiply; least faithful, kept for comparison.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightingMode {
    /// Option A (default, P1): noclip HDR-linear multiply,
    /// `A_lin * (L_lin * scale)` with no light-term clamp.
    #[default]
    Linear,
    /// Option B: Source DX9 gamma-space emulation,
    /// `pow(pow(A_lin, 1/2.2) * pow(L_lin, 1/2.2) * scale, 2.2)`
    /// written to the sRGB target, whose hardware encode reproduces the
    /// gamma product on display. P2: the *light* term is unclamped;
    /// the sRGB target encode clamps the final colour.
    GammaSpace,
    /// Option C: gamma-encode only the lightmap
    /// (`pow(L, 1/2.2)`), keep the linear base multiply. Brighter than
    /// `GammaSpace` in dark luxels, less faithful to the DX9 product.
    GammaLightmap,
}

impl LightingMode {
    /// Uniform code written to the GPU (`lighting_mode` in WGSL).
    fn code(self) -> u32 {
        match self {
            LightingMode::Linear => 0,
            LightingMode::GammaSpace => 1,
            LightingMode::GammaLightmap => 2,
        }
    }

    /// Parse a uniform/cvar code (`0`/`1`/`2`); `None` for anything else.
    pub fn from_code(code: u32) -> Option<Self> {
        match code {
            0 => Some(LightingMode::Linear),
            1 => Some(LightingMode::GammaSpace),
            2 => Some(LightingMode::GammaLightmap),
            _ => None,
        }
    }
}

/// Default [`LightingMode`] for both renderers: noclip's HDR-linear
/// curve (P1). Other modes remain switchable at runtime via
/// `set_lighting_mode` without recompiling.
pub const DEFAULT_LIGHTING_MODE: LightingMode = LightingMode::Linear;

/// RGBM scale of lightmap atlas pages (`packRGBM`, noclip
/// `Lightmap.ts`): shader unpacks `rgb * a * RGBM_SCALE`.
pub const LIGHTMAP_RGBM_SCALE: f32 = 6.0;
/// RGBM-packed 1x1 white texel (`linear 1.0` = `rgb * a * 6`):
/// `[252, 252, 252, 43]` unpacks to 0.9995. Used for the dummy lookup
/// page bound when a chunk has no usable lightmap (`lm_enabled = 0`).
const RGBM_WHITE: [u8; 4] = [252, 252, 252, 43];

/// Upload-cache counters, exposed for tests and diagnostics.
///
/// `uploads` counts scene textures/pages actually written to the GPU
/// (one per successful `queue.write_texture` of scene data; the shared
/// 1x1 dummy lightmap created at renderer construction is not counted).
/// `cache_rebuilds` counts how often the scene signature changed and
/// the cache was rebuilt. `geometry_rebuilds` counts how often the
/// per-chunk GPU geometry was (re)built; it moves together with
/// `cache_rebuilds` because both are rebuilt by the one signature-
/// driven [`SceneCache`] rebuild. `geometry_uploads` counts GPU
/// geometry buffers created (one vertex buffer plus one index buffer
/// per drawable chunk per rebuild; skipped empty/out-of-bounds chunks
/// upload nothing). Identical consecutive renders leave all four
/// unchanged after the first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub uploads: u64,
    pub cache_rebuilds: u64,
    pub geometry_rebuilds: u64,
    pub geometry_uploads: u64,
}

/// Per-frame draw counters from the last submitted frame (M8 P38).
///
/// `chunks_total` / `triangles_total` count every drawable cached
/// geometry chunk (main scene, opaque + water + translucent; the 2D/3D
/// sky are not chunks); `chunks_drawn` / `triangles_drawn` count only
/// the chunks that passed the app's visibility mask (or all of them when
/// no mask was supplied).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameStats {
    pub chunks_total: usize,
    pub chunks_drawn: usize,
    pub triangles_total: usize,
    pub triangles_drawn: usize,
}

fn chunk_visible(visible: Option<&[bool]>, index: usize) -> bool {
    visible
        .map(|mask| mask.get(index).copied().unwrap_or(true))
        .unwrap_or(true)
}

/// Headless frame-time benchmark result from [`Renderer::benchmark_frames`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BenchStats {
    pub frames: u32,
    pub avg_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub frame_stats: FrameStats,
}

/// Neutral dark blue-grey clear colour (linear values written to the
/// `Rgba8UnormSrgb` target).
const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.10,
    g: 0.12,
    b: 0.16,
    a: 1.0,
};

const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Interleaved vertex shared by both pipelines: position (location 0),
/// uv (location 1), colour (location 2), lightmap uv (location 3), a
/// per-chunk 0/1 lightmap-enable flag (location 4, replicated per
/// vertex), a per-chunk alpha-test threshold (location 5, replicated
/// per vertex; 0 = disabled), a per-vertex terrain blend weight
/// (location 6; 0 = base texture, 1 = second texture; missing/short
/// `blend` data defaults to 0), and a per-vertex lighting multiplier
/// (location 7; see [`baked_light`]). The chunk lighting tint has no
/// location of its own — the simplest correct design reuses the two
/// existing attributes, baked on the CPU in `build_chunk_buffers`:
/// textured chunks carry white in location 2 and their effective
/// lighting (per-vertex light, else tint, else white) in location 7,
/// while flat chunks carry `tint.unwrap_or(color)` in location 2 and
/// per-vertex light (else white) in location 7. Flat chunks carry the
/// uv/lm/alpha-test/blend attributes for layout compatibility only;
/// the flat fragment shader ignores them. A per-vertex attribute (not
/// a uniform + per-draw bind group) is cheapest here under wgpu 31:
/// the value is baked into the cached per-chunk vertex buffer at
/// geometry-build time, the threshold is constant per chunk, so
/// interpolation is exact and no extra bind group/buffer is needed.
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Vertex {
    position: [f32; 3],
    uv: [f32; 2],
    color: [f32; 3],
    lm_uv: [f32; 2],
    lm_enabled: f32,
    alpha_test: f32,
    blend: f32,
    light: [f32; 3],
    /// P7 fog policy code: 0 normal, 1 `$nofog`, 2 additive-black.
    fog_mode: f32,
    /// World-space vertex normal (location 9); zero = derive from
    /// geometry derivatives in the fragment shader.
    normal: [f32; 3],
    /// Index into the scene's material-fx storage buffer (location 10),
    /// chunk-constant, replicated per vertex.
    fx_index: f32,
    /// Detail-sprite billboard descriptor (location 11):
    /// `(corner_x, corner_y, half_width, height)` for `SurfaceKind::Sprite`
    /// vertices (their `position` is the planted base anchor); all-zero on
    /// every other vertex (see `billboards.rs`).
    sprite: [f32; 4],
}

/// Per-chunk fog-policy code baked into `Vertex::fog_mode` (matches
/// `scene_common.wgsl`: 0 normal, 1 disabled, 2 additive-black).
fn fog_mode_code(mode: FogMode) -> f32 {
    match mode {
        FogMode::Normal => 0.0,
        FogMode::Disabled => 1.0,
        FogMode::Additive => 2.0,
    }
}

/// `std140`-style uniform block (272 bytes, 16-byte aligned): a
/// `mat4x4<f32>`, the lightmap overbright scale and lighting-mode code,
/// linear-fog parameters (M7), the camera eye / far plane, and the M7b
/// additions (exposure, `znear`, water time, the sun disc, and the
/// camera basis used to reconstruct view rays in the sun shader and
/// water view depths), plus the P18 water-sky flag (1.0 when the scene
/// has a usable 2D sky cube for water reflection, else 0.0; the water
/// shaders fall back to the fog/default sky colour then). Column-major
/// matrix, matching both `glam::Mat4` and WGSL. Every shader declares
/// this same block (`shader.wgsl`, `textured.wgsl`, `water.wgsl`,
/// `sky.wgsl`, `sun.wgsl`); fields a shader does not read are simply
/// unused there.
///
/// WGSL layout is the authority: `fog_start`/`fog_end` sit at offsets
/// 72/76, then the `vec3` fog colour needs 16-byte alignment at 80
/// (carried in Rust as a 4-wide array whose `w` is the fog max density,
/// offset 92), `vec3` camera eye at 96 with `zfar` at 108, then four
/// scalars at 112..128 (`exposure`, `znear`, `water_time`,
/// `sun_enabled`), `vec3` sun direction at 128 with its outer-disc
/// cosine at 140, `vec3` sun colour at 144 with the inner-disc cosine
/// at 156, `vec3` camera forward at 160 with `tan(fov_y/2)` at 172,
/// `vec3` camera right at 176 with aspect at 188, and the P18
/// `sky_enabled` block at 192..208, and the trailing player-flashlight spot
/// light extension at 208..272 (`flashlight_*`, all-zero = disabled).
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Uniforms {
    // Flat column-major (`Mat4::to_cols_array`); identical memory layout to
    // the WGSL `mat4x4<f32>` declaration.
    view_proj: [f32; 16],
    lightmap_scale: f32,
    lighting_mode: u32,
    fog_start: f32,
    fog_end: f32,
    /// `fog_color` (rgb, linear light `pow(display, 2.2)`, in `[0, 1]`)
    /// packed with `fog_max_density` in `w`; density 0 when fog is
    /// absent/disabled.
    fog_color_max_density: [f32; 4],
    /// `camera_eye` (xyz, world/Hammer units) packed with `zfar` in `w`.
    camera_eye_zfar: [f32; 4],
    /// `exposure` (M7b, 1.0 when no tonemap controller), `znear` (water
    /// depth linearisation), `water_time` (seconds, procedural ripple),
    /// `sun_enabled` (1.0/0.0).
    exposure_znear_water_time_sun_enabled: [f32; 4],
    /// `sun_direction` (xyz, unit, pointing toward the sun) packed with
    /// `sun_cos_outer` in `w` (cosine of the disc's outer angular radius).
    sun_direction_cos_outer: [f32; 4],
    /// `sun_color` (rgb) packed with `sun_cos_inner` in `w` (cosine of
    /// the soft disc's inner radius, 0.8x the outer angular radius).
    sun_color_cos_inner: [f32; 4],
    /// `camera_forward` (xyz, unit) packed with `tan(fov_y/2)` in `w`.
    camera_forward_tan_half_fovy: [f32; 4],
    /// `camera_right` (xyz, unit, `forward x up`) packed with aspect in `w`.
    camera_right_aspect: [f32; 4],
    /// P18 `sky_enabled` in `x` (1.0 when a usable 2D sky cube backs
    /// the water reflection sample, else 0.0); `yzw` reserved zero.
    sky_enabled_pad: [f32; 4],
    /// Player HEV flashlight spot (uniform-only dynamic light): xyz world
    /// position, w intensity (`0` disables the light exactly).
    flashlight_pos_intensity: [f32; 4],
    /// xyz unit beam direction, w range in Hammer units.
    flashlight_dir_range: [f32; 4],
    /// rgb linear light colour, w outer cone cosine.
    flashlight_color_spot: [f32; 4],
    /// x inner cone cosine (smooth penumbra), yzw reserved zero.
    flashlight_params: [f32; 4],
}

/// Default player flashlight range in Hammer units (~30 m).
pub const FLASHLIGHT_RANGE_UNITS: f32 = 1200.0;
/// Default linear flashlight intensity (bright enough to read dark surfaces
/// without blowing out already-lit areas).
pub const FLASHLIGHT_INTENSITY: f32 = 3.0;
/// Warm-white linear flashlight colour.
pub const FLASHLIGHT_COLOR: [f32; 3] = [1.0, 0.96, 0.86];
/// Outer cone cosine (~44 degrees half-angle).
pub const FLASHLIGHT_OUTER_COS: f32 = 0.72;
/// Inner cone cosine (~23 degrees half-angle, soft penumbra to outer).
pub const FLASHLIGHT_INNER_COS: f32 = 0.92;

/// Player HEV flashlight parameters consumed by the forward shader's dynamic
/// spot-light term (uniform-only: toggling it never rebuilds scene caches).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlashlightDesc {
    pub position: [f32; 3],
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub inner_cos: f32,
    pub outer_cos: f32,
}

impl Default for FlashlightDesc {
    fn default() -> Self {
        Self::spot([0.0; 3], [1.0, 0.0, 0.0])
    }
}

impl FlashlightDesc {
    /// Warm-white flashlight spot aimed from `position` along `direction`
    /// with the default range/cone/intensity tuning.
    pub fn spot(position: [f32; 3], direction: [f32; 3]) -> Self {
        Self {
            position,
            direction,
            color: FLASHLIGHT_COLOR,
            intensity: FLASHLIGHT_INTENSITY,
            range: FLASHLIGHT_RANGE_UNITS,
            inner_cos: FLASHLIGHT_INNER_COS,
            outer_cos: FLASHLIGHT_OUTER_COS,
        }
    }
}

/// Sanitized flashlight values packed for the camera uniform.
struct FlashlightUniforms {
    pos_intensity: [f32; 4],
    dir_range: [f32; 4],
    color_spot: [f32; 4],
    params: [f32; 4],
}

impl FlashlightUniforms {
    fn disabled() -> Self {
        Self {
            pos_intensity: [0.0; 4],
            dir_range: [0.0; 4],
            color_spot: [0.0; 4],
            params: [0.0; 4],
        }
    }
}

fn flashlight_uniforms(flashlight: Option<&FlashlightDesc>) -> FlashlightUniforms {
    let Some(desc) = flashlight else {
        return FlashlightUniforms::disabled();
    };
    let sanitize = |value: f32, fallback: f32| if value.is_finite() { value } else { fallback };
    if !desc.intensity.is_finite() || desc.intensity <= 0.0 {
        return FlashlightUniforms::disabled();
    }
    if !desc.range.is_finite() || desc.range <= 0.0 {
        return FlashlightUniforms::disabled();
    }
    let direction = glam::Vec3::new(desc.direction[0], desc.direction[1], desc.direction[2]);
    let length = direction.length();
    if !length.is_finite() || length <= 1e-6 {
        return FlashlightUniforms::disabled();
    }
    let direction = direction / length;
    let outer = sanitize(desc.outer_cos, FLASHLIGHT_OUTER_COS).clamp(-1.0, 0.999);
    let inner = sanitize(desc.inner_cos, FLASHLIGHT_INNER_COS).clamp(outer + 1e-4, 1.0);
    FlashlightUniforms {
        pos_intensity: [
            sanitize(desc.position[0], 0.0),
            sanitize(desc.position[1], 0.0),
            sanitize(desc.position[2], 0.0),
            desc.intensity,
        ],
        dir_range: [direction.x, direction.y, direction.z, desc.range],
        color_spot: [
            sanitize(desc.color[0], 0.0).max(0.0),
            sanitize(desc.color[1], 0.0).max(0.0),
            sanitize(desc.color[2], 0.0).max(0.0),
            outer,
        ],
        params: [inner, 0.0, 0.0, 0.0],
    }
}

/// Sky/fog colour used for the water fresnel mix when no fog is
/// enabled (display/gamma values; linearised before upload exactly
/// like a real fog colour; the opaque fog factor is 0 then, so this
/// tint never fogs opaque geometry).
const DEFAULT_WATER_SKY_COLOR: [f32; 3] = [0.45, 0.65, 0.85];

/// Clamp a fog-related scalar into `[0, 1]`; non-finite input becomes 0.
fn sanitize_unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Display/gamma -> linear for fog colours (noclip `fillGammaColor`,
/// `pow(c, 2.2)`, uploaded once so shaders mix in linear light).
fn gamma_to_linear(value: f32) -> f32 {
    sanitize_unit(value).powf(2.2)
}

/// Sanitized fog parameters as written to the camera uniform. Fog is
/// uniform-only data (see [`uniforms_for`]): changing values never
/// rebuilds cached geometry/textures. `color` is linear light
/// (`pow(display, 2.2)`, noclip `MaterialBase.ts:352-358`).
struct FogUniforms {
    color: [f32; 3],
    start: f32,
    end: f32,
    max_density: f32,
}

/// Fallback underwater fog colour (display/gamma units, blue-green).
const DEFAULT_UNDERWATER_FOG_COLOR: [f32; 3] = [0.08, 0.28, 0.34];
/// Fallback underwater fog distance range (Hammer units).
const DEFAULT_UNDERWATER_FOG_END: f32 = 512.0;

fn point_in_volume_bounds(eye: [f32; 3], mins: [f32; 3], maxs: [f32; 3]) -> bool {
    if eye
        .iter()
        .chain(mins.iter())
        .chain(maxs.iter())
        .any(|v| !v.is_finite())
    {
        return false;
    }
    (0..3).all(|axis| eye[axis] >= mins[axis] - 1.0 && eye[axis] <= maxs[axis] + 1.0)
}

/// Per-frame fog selection (P39): `fog_volume` regions switch to their
/// target `env_fog_controller` (`None` falls back to the map's base fog);
/// camera positions inside an underwater leaf-water volume override with
/// the water-material fog (or a blue-green fallback). Fog is uniform-only
/// data so this never enters the scene cache signature.
pub(crate) fn effective_fog(scene: &RenderScene, eye: glam::Vec3) -> Option<FogParams> {
    let eye_arr = [eye.x, eye.y, eye.z];
    let mut fog = scene.fog;
    if let Some(volume) = scene
        .fog_volumes
        .iter()
        .find(|volume| point_in_volume_bounds(eye_arr, volume.mins, volume.maxs))
    {
        fog = volume.fog.or(fog);
    }
    if let Some(volume) = scene.underwater_volumes.iter().find(|volume| {
        point_in_volume_bounds(eye_arr, volume.mins, volume.maxs)
            && eye_arr[2] < volume.surface_z
            && eye_arr[2] >= volume.min_z - 1.0
    }) {
        fog = Some(volume.fog.unwrap_or(FogParams {
            enabled: true,
            color: DEFAULT_UNDERWATER_FOG_COLOR,
            start: 0.0,
            end: DEFAULT_UNDERWATER_FOG_END,
            max_density: 1.0,
        }));
    }
    fog
}

/// Planar-reflection water plane supplied by leaf-water volumes when the
/// camera is above a water surface inside its leaf bounds; `None` falls
/// back to the nearest visible above-water `Water` chunk.
fn leaf_water_reflection_plane(scene: &RenderScene, eye: glam::Vec3) -> Option<f32> {
    let eye_arr = [eye.x, eye.y, eye.z];
    scene
        .underwater_volumes
        .iter()
        .find(|volume| {
            point_in_volume_bounds(eye_arr, volume.mins, volume.maxs)
                && eye.z > volume.surface_z + 1.0e-3
        })
        .map(|volume| volume.surface_z)
}

fn fog_uniforms(fog: Option<&FogParams>) -> FogUniforms {
    match fog {
        Some(params) if params.enabled => FogUniforms {
            color: [
                gamma_to_linear(params.color[0]),
                gamma_to_linear(params.color[1]),
                gamma_to_linear(params.color[2]),
            ],
            start: if params.start.is_finite() {
                params.start
            } else {
                0.0
            },
            end: if params.end.is_finite() {
                params.end
            } else if params.start.is_finite() {
                params.start
            } else {
                0.0
            },
            max_density: sanitize_unit(params.max_density),
        },
        _ => FogUniforms {
            color: [
                gamma_to_linear(DEFAULT_WATER_SKY_COLOR[0]),
                gamma_to_linear(DEFAULT_WATER_SKY_COLOR[1]),
                gamma_to_linear(DEFAULT_WATER_SKY_COLOR[2]),
            ],
            start: 0.0,
            end: 0.0,
            max_density: 0.0,
        },
    }
}

/// M7b exposure from `env_tonemap_controller`: 1.0 when there is no
/// tonemap descriptor (exact no-op in every shader) or the value is
/// non-finite; otherwise clamped to `0.1..=10.0`. The other
/// `TonemapDesc` fields (percent target, log-luminance band, rate)
/// describe Source's auto-exposure *adaptation*; this renderer applies
/// the descriptor's fixed `exposure` only (the parallel world-side
/// selection owns any smoothing), matching the task contract. The
/// value rides in the camera uniform, so changing it never rebuilds
/// cached geometry — and it is deliberately absent from the scene
/// signature.
fn exposure_for(tonemap: Option<&TonemapDesc>) -> f32 {
    match tonemap {
        Some(desc) if desc.exposure.is_finite() => desc.exposure.clamp(0.1, 10.0),
        _ => 1.0,
    }
}

/// Sanitized sun-disc parameters as written to the camera uniform.
/// `size` is read as the disc's angular *diameter* in degrees,
/// clamped to `0.1..=10.0`; the shader receives cosines of the outer
/// radius (half the diameter) and of a softer inner radius (0.8x), so
/// its `smoothstep` produces a soft-edged disc with no per-frame trig.
/// A zero-length or non-finite direction disables the disc; colour
/// components are clamped to `[0, 1]` like every other display colour
/// in the uniform block. Uniform-only data: like fog, a sun change
/// must not rebuild cached geometry.
struct SunUniforms {
    enabled: f32,
    direction_cos_outer: [f32; 4],
    color_cos_inner: [f32; 4],
}

fn sun_uniforms(sun: Option<&SunDesc>) -> SunUniforms {
    let Some(desc) = sun else {
        return SunUniforms {
            enabled: 0.0,
            direction_cos_outer: [0.0, 0.0, 1.0, 1.0],
            color_cos_inner: [0.0, 0.0, 0.0, 1.0],
        };
    };
    let direction = glam::Vec3::new(desc.direction[0], desc.direction[1], desc.direction[2]);
    let length = direction.length();
    if !length.is_finite() || length <= 1e-6 {
        return SunUniforms {
            enabled: 0.0,
            direction_cos_outer: [0.0, 0.0, 1.0, 1.0],
            color_cos_inner: [0.0, 0.0, 0.0, 1.0],
        };
    }
    let direction = direction / length;
    // Source's `env_sun` `size` is a sprite scale, not an angular diameter.
    // Treat it as hundredths of a degree and clamp to a plausible solar disc
    // (0.2..=3.0 degrees); the shader receives cosines of the outer radius
    // (half the diameter) and a softer inner radius (0.8x).
    let size_deg = if desc.size.is_finite() {
        (desc.size * 0.05).clamp(0.2, 10.0)
    } else {
        1.0
    };
    let outer_radius = (size_deg * 0.5).to_radians();
    let inner_radius = outer_radius * 0.8;
    SunUniforms {
        enabled: 1.0,
        direction_cos_outer: [direction.x, direction.y, direction.z, outer_radius.cos()],
        color_cos_inner: [
            sanitize_unit(desc.color[0]),
            sanitize_unit(desc.color[1]),
            sanitize_unit(desc.color[2]),
            inner_radius.cos(),
        ],
    }
}

/// Linearize a `[0, 1]` depth-buffer value to a view-plane depth
/// (distance along the camera forward axis) for the directx-style
/// projection [`Camera::view_proj`] builds: `d = 0` maps to `znear`,
/// `d = 1` to `zfar`. CPU mirror of `linearize_view_depth` in
/// `water.wgsl`/`shader.wgsl`, for tests.
#[cfg(test)]
fn linearize_view_depth(depth01: f32, znear: f32, zfar: f32) -> f32 {
    let znear = if znear.is_finite() && znear > 0.0 {
        znear.max(1e-4)
    } else {
        0.1
    };
    let zfar = if zfar.is_finite() && zfar > znear {
        zfar
    } else {
        znear + 1.0
    };
    let depth01 = if depth01.is_finite() {
        depth01.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let denominator = zfar - depth01 * (zfar - znear);
    ((znear * zfar) / denominator.max(1e-6)).clamp(znear, zfar)
}

/// Sanitized camera basis for the sun shader's view-ray reconstruction
/// and the water shader's view depths: unit forward, unit right
/// (`forward x up`, the physical screen-right for the right-handed
/// Z-up world — e.g. looking down +X with up +Z gives right -Y, as the
/// textured-quad tests observe), `tan(fov_y/2)` and aspect. Degenerate
/// inputs (zero/non-finite forward, forward parallel to up) fall back
/// to a finite orthonormal basis instead of propagating NaNs.
fn camera_basis(camera: &Camera) -> (glam::Vec3, glam::Vec3, f32, f32) {
    let sanitize_component = |value: f32| if value.is_finite() { value } else { 0.0 };
    let raw_forward = glam::Vec3::new(
        sanitize_component(camera.forward.x),
        sanitize_component(camera.forward.y),
        sanitize_component(camera.forward.z),
    );
    let forward = if raw_forward.length_squared() > 1e-12 {
        raw_forward.normalize()
    } else {
        glam::Vec3::X
    };
    let raw_up = glam::Vec3::new(
        sanitize_component(camera.up.x),
        sanitize_component(camera.up.y),
        sanitize_component(camera.up.z),
    );
    let mut right = forward.cross(raw_up);
    if right.length_squared() <= 1e-12 {
        // Forward parallel to up (or a zero up): any perpendicular.
        right = forward.cross(glam::Vec3::Z);
        if right.length_squared() <= 1e-12 {
            right = forward.cross(glam::Vec3::X);
        }
    }
    let right = if right.length_squared() > 1e-12 {
        right.normalize()
    } else {
        glam::Vec3::NEG_Y
    };
    let tan_half_fovy = {
        let value = (camera.fov_y_deg * 0.5).to_radians().tan();
        if value.is_finite() && value > 0.0 {
            value
        } else {
            1.0
        }
    };
    let aspect = if camera.aspect.is_finite() && camera.aspect > 0.0 {
        camera.aspect
    } else {
        1.0
    };
    (forward, right, tan_half_fovy, aspect)
}

/// CPU mirror of the shader fog factor (`fog_factor_from_distance` in
/// `scene_common.wgsl`), matching noclip `MaterialBase.ts:202-213`:
/// `min(saturate(invlerp(start, end, dist)), max_density)` then squared.
/// 0 when disabled/density 0; step at `end` for degenerate ranges.
#[cfg(test)]
fn fog_factor(dist: f32, start: f32, end: f32, max_density: f32) -> f32 {
    if !max_density.is_finite() || max_density <= 0.0 {
        return 0.0;
    }
    let range = end - start;
    let factor = if range > 0.0001 {
        ((dist - start) / range).clamp(0.0, 1.0)
    } else if dist >= end {
        1.0
    } else {
        0.0
    };
    let capped = factor.min(max_density.clamp(0.0, 1.0));
    capped * capped
}

/// CPU mirror of the shader linear fog mix (`apply_fog_scene`), for
/// formula probes: `mix(color, fog_linear, fog_factor)` in linear light.
#[cfg(test)]
fn apply_fog_linear(
    color: [f32; 3],
    fog_linear: [f32; 3],
    dist: f32,
    start: f32,
    end: f32,
    max_density: f32,
    fog_mode: FogMode,
) -> [f32; 3] {
    if fog_mode == FogMode::Disabled {
        return color;
    }
    let factor = fog_factor(dist, start, end, max_density);
    let target = if fog_mode == FogMode::Additive {
        [0.0, 0.0, 0.0]
    } else {
        fog_linear
    };
    let mut out = [0.0; 3];
    for c in 0..3 {
        out[c] = color[c] * (1.0 - factor) + target[c] * factor;
    }
    out
}

/// P18 water constants (CPU mirrors of the literals in `water.wgsl` /
/// `shader.wgsl::fs_water`; keep the two in sync).
#[cfg(test)]
const WATER_F0: f32 = 0.02;
#[cfg(test)]
const WATER_FRESNEL_FLOOR: f32 = 0.1;
#[cfg(test)]
const WATER_LOD_NEAR: f32 = 800.0;
#[cfg(test)]
const WATER_LOD_FAR: f32 = 1600.0;

/// CPU mirror of the P18 Schlick fresnel with its 0.1 floor:
/// `max(F0 + (1-F0)(1-NdotV)^5, 0.1)` clamped to `[0, 1]`.
#[cfg(test)]
fn water_fresnel(ndv: f32) -> f32 {
    let c = if ndv.is_finite() {
        ndv.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let f = WATER_F0 + (1.0 - WATER_F0) * (1.0 - c).powi(5);
    f.max(WATER_FRESNEL_FLOOR).clamp(0.0, 1.0)
}

/// CPU mirror of the P18 height-fog amount: `height_depth` is
/// `water_world_z - scene_world_z` (reconstructed); the range is
/// `fog.start..fog.end` scaled by `max_density` when a fog is present,
/// else `0..200` unscaled.
#[cfg(test)]
fn water_height_fog_amount(
    height_depth: f32,
    fog_present: bool,
    start: f32,
    end: f32,
    max_density: f32,
) -> f32 {
    let (s, e, scale) = if fog_present && end > start {
        (start, end, max_density.clamp(0.0, 1.0))
    } else if fog_present {
        // Degenerate present range: step at `end`, still density-scaled.
        let step = if height_depth >= end { 1.0 } else { 0.0 };
        return step * max_density.clamp(0.0, 1.0);
    } else {
        (0.0, 200.0, 1.0)
    };
    ((height_depth - s) / (e - s)).clamp(0.0, 1.0) * scale
}

/// CPU mirror of the P18 water LOD factor: 1 near (full detail),
/// 0 far (single octave), smoothstepped over 800..1600 units.
#[cfg(test)]
fn water_lod_factor(dist: f32) -> f32 {
    let t = ((dist - WATER_LOD_NEAR) / (WATER_LOD_FAR - WATER_LOD_NEAR)).clamp(0.0, 1.0);
    let smooth = t * t * (3.0 - 2.0 * t);
    1.0 - smooth
}

/// CPU mirror of the P18 procedural ripple slope
/// `(dh/dx, dh/dy)` in world XY at `world_xy` / `water_time` /
/// eye-distance `dist` (two 64-unit waves plus one faded 23-unit
/// wave; summed slope amplitudes normalised by their total, then
/// scaled to a 0.38 maximum slope, gentler far away).
#[cfg(test)]
fn water_ripple_slope(world_xy: [f32; 2], water_time: f32, dist: f32) -> [f32; 2] {
    let lod = water_lod_factor(dist);
    let waves: [([f32; 2], f32, f32, f32); 3] = [
        // (direction (unnormalised), wavelength, height amplitude, speed)
        ([1.0, 0.35], 64.0, 1.4, 0.9),
        ([-0.45, 1.0], 64.0, 1.0, 1.3),
        ([0.8, -0.6], 23.0, 0.55, 2.1),
    ];
    let mut grad = [0.0f32; 2];
    let mut total = 0.0f32;
    for (i, (dir, wavelength, amp, speed)) in waves.iter().enumerate() {
        let len = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt();
        let d = [dir[0] / len, dir[1] / len];
        let k = std::f32::consts::TAU / wavelength;
        let slope_amp = amp * k;
        total += slope_amp;
        let octave_scale = if i == 2 { lod } else { 1.0 };
        let phase = k * (d[0] * world_xy[0] + d[1] * world_xy[1]) - speed * water_time;
        let c = slope_amp * octave_scale * phase.cos();
        grad[0] += d[0] * c;
        grad[1] += d[1] * c;
    }
    let amp_scale = 0.55 + 0.45 * lod;
    let scale = (0.38 / total) * amp_scale;
    [grad[0] * scale, grad[1] * scale]
}

/// Offscreen renderer: renders a scene to an RGBA8 buffer. Used by tests and
/// by the windowed path.
pub struct Renderer {
    // Held so the instance (and its backends) outlives the device.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Pipelines built once for the HDR scene target format; never rebuilt per frame.
    pipelines: PipelineCache,
    /// Camera uniform buffer + bind group, created once; contents are
    /// refreshed per frame via `queue.write_buffer`.
    uniforms: UniformCache,
    /// Mirrored-camera uniform for the planar water reflection prepass.
    reflection_uniforms: UniformCache,
    sampler: wgpu::Sampler,
    lightmap_sampler: wgpu::Sampler,
    /// Cached scene texture/page/geometry uploads, keyed by signature.
    cache: SceneCache,
    /// Dynamic particle / sprite-card pass state.
    particles: particles::ParticleRenderer,
    /// Dynamic skinned-model pass state (NPCs + viewmodels).
    skinned: skinned::SkinnedRenderer,
    /// 2D UI overlay pass (optional per frame, see `render_rgba_with_ui`).
    ui: engine_ui::UiRenderer,
    /// Dynamic model pass (NPCs / movable meshes); separate from the static
    /// scene cache.
    dynamic: dynamic::DynamicModelRenderer,
    /// Runtime impact decal pass (bullet holes / scorch marks).
    impact_decals: impact_decals::ImpactDecalRenderer,
    /// HDR post-processing state (bloom, auto-exposure histogram, 3D LUT).
    post: post::PostProcessor,
    /// Opt-in auto-exposure adaptation (default off: fixed deterministic
    /// exposure for headless screenshots/tests).
    auto_exposure: bool,
    /// Frame delta fed to the auto-exposure controller (seconds).
    frame_dt: f32,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    /// `min(adapter, device)` limit for texture dimensions, so a request is
    /// rejected here with an error instead of a validation panic in wgpu.
    max_texture_dimension_2d: u32,
    /// Construction instant; `water_time` is its elapsed seconds (the
    /// procedural ripple phase — wall-clock based, like noclip's
    /// global time, and amplitude-small enough that tests are stable).
    started: Instant,
    /// Draw counters from the last submitted frame.
    last_frame_stats: FrameStats,
    /// Optional static-scene epoch (see [`Renderer::set_scene_epoch`]).
    scene_epoch: Option<u64>,
    validated_epoch: Option<u64>,
    /// Player HEV flashlight spot for the next frame (uniform-only).
    flashlight: Option<FlashlightDesc>,
}

/// Validate a requested readback size without touching the GPU.
///
/// Returns `(bytes_per_row, total_bytes)` for the padded staging buffer.
/// `bytes_per_row` is `width * 4` rounded up to
/// [`wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`] (256), as required for
/// `copy_texture_to_buffer`.
fn validate_dimensions(
    width: u32,
    height: u32,
    max_texture_dimension_2d: u32,
    max_buffer_size: u64,
) -> Result<(u32, u64), RenderError> {
    if width == 0 || height == 0 {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: dimensions must be non-zero"
        )));
    }
    if width > max_texture_dimension_2d || height > max_texture_dimension_2d {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: exceeds max texture dimension {max_texture_dimension_2d}"
        )));
    }
    let unpadded_row = u64::from(width) * 4;
    let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let total = padded_row.checked_mul(u64::from(height)).ok_or_else(|| {
        RenderError::InvalidDimensions(format!("{width}x{height}: size overflow"))
    })?;
    if total > max_buffer_size {
        return Err(RenderError::InvalidDimensions(format!(
            "{width}x{height}: readback of {total} bytes exceeds max buffer size {max_buffer_size}"
        )));
    }
    // `width <= max_texture_dimension_2d` (a `u32` device limit, 8192 by
    // default) keeps `padded_row` far inside `u32` range.
    let padded_row_u32 = u32::try_from(padded_row).map_err(|_| {
        RenderError::InvalidDimensions(format!("{width}x{height}: row size overflow"))
    })?;
    Ok((padded_row_u32, total))
}

/// The M2 pipelines, their M7 translucent/water/sky variants, and their
/// bind group layouts.
struct BuiltPipelines {
    bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    /// Water-only subset of the texture layout (bindings 0,1,2,3,4,5,8,
    /// 10,11,13) so the water pipeline layout stays under the 16
    /// sampled-textures-per-stage limit together with the copy and sky
    /// groups.
    water_texture_bind_group_layout: wgpu::BindGroupLayout,
    sky_bind_group_layout: wgpu::BindGroupLayout,
    /// Scene-colour/depth copy layout (M7b water): binding 0 = copied
    /// colour texture, 1 = copied depth texture, 2 = clamp sampler.
    /// Group 1 for the flat-water pipeline, group 2 for the textured
    /// water pipeline.
    water_copy_bind_group_layout: wgpu::BindGroupLayout,
    flat_pipeline: wgpu::RenderPipeline,
    textured_pipeline: wgpu::RenderPipeline,
    /// Flat translucent pass: `shader.wgsl::fs_translucent`, alpha blend.
    flat_translucent_pipeline: wgpu::RenderPipeline,
    /// Textured translucent pass: same fragment as opaque textured
    /// (alpha from texel, alpha test honoured), alpha blend + `LessEqual`.
    textured_translucent_pipeline: wgpu::RenderPipeline,
    /// Additive translucent variants for `$additive` materials (unlit
    /// light shafts / glows): same entry points with `One/One` blending.
    flat_additive_pipeline: wgpu::RenderPipeline,
    textured_additive_pipeline: wgpu::RenderPipeline,
    /// `DecalModulate` decal pass: multiplicative blend (`Dst * Src`),
    /// no depth write, `LessEqual`.
    decal_pipeline: wgpu::RenderPipeline,
    /// `Refract` glass pass: blurred scene-copy refraction with tint and
    /// optional envmap, alpha blend, no depth write (`refract.wgsl`).
    refract_pipeline: wgpu::RenderPipeline,
    /// Flat water surfaces: `shader.wgsl::fs_water`, alpha blend.
    flat_water_pipeline: wgpu::RenderPipeline,
    /// Textured water surfaces: `water.wgsl::fs_main`, alpha blend.
    water_pipeline: wgpu::RenderPipeline,
    /// 2D sky cube: `sky.wgsl`, no depth write + `LessEqual`.
    sky_pipeline: wgpu::RenderPipeline,
    /// Sun disc: `sun.wgsl` fullscreen triangle, additive, no depth
    /// write + `LessEqual` (far plane only).
    sun_pipeline: wgpu::RenderPipeline,
    /// Unit sky-cube corners (36 non-indexed vertices, `[-1, 1]^3`).
    sky_vertex_buffer: wgpu::Buffer,
    /// 3D skybox pass (P21): pipelines + sky param layout.
    sky3d: sky3d::Sky3dPipelines,
}

/// Pipelines keyed by target format, built at most once per format.
/// Headless rendering always targets [`COLOR_FORMAT`] and the windowed
/// path always targets its surface format, so in practice each
/// renderer holds exactly one entry — but keying by format (rather
/// than storing two bare pipelines) keeps the "built once, reused
/// every frame" invariant explicit and makes a future format change
/// (e.g. surface reconfiguration) a cache lookup, not a rebuild.
#[derive(Default)]
struct PipelineCache {
    by_format: HashMap<wgpu::TextureFormat, BuiltPipelines>,
}

impl PipelineCache {
    /// Return the pipelines for `format`, building them on first use.
    fn get_or_build(
        &mut self,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
    ) -> &BuiltPipelines {
        self.by_format
            .entry(format)
            .or_insert_with(|| build_pipelines(device, format))
    }

    /// Return the pipelines for `format` if already built.
    fn get(&self, format: wgpu::TextureFormat) -> Option<&BuiltPipelines> {
        self.by_format.get(&format)
    }
}

/// Build the flat and textured pipelines. Two pipelines (not one with a
/// uniform flag / dummy texture): the flat path keeps its M1 group-0-only
/// layout, the textured path adds group 1 (texture + sampler). Both share
/// the vertex layout and depth/primitive state below.
fn build_pipelines(device: &wgpu::Device, color_format: wgpu::TextureFormat) -> BuiltPipelines {
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:uniforms-layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            // Vertex reads view_proj; the textured fragment shader reads
            // lightmap_scale, so the shared block is visible to both.
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(size_of::<Uniforms>() as u64),
            },
            count: None,
        }],
    });

    // Group 1 (per textured draw, cached per texture/page pair): base
    // texture + repeat sampler, lightmap page + clamp sampler, and
    // the blend-target second texture (binding 4, sampled with the
    // base repeat sampler; bound to the base view itself when the
    // chunk has no usable texture2, so blending is a no-op).
    let texture_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:texture-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Environment cubemap (binding 5), envmap/phong mask
                // textures (6, 7), the cube sampler (8), and the per-scene
                // material-fx storage buffer (9). Dummy views are bound
                // when a chunk has no envmap/phong, gated by the fx flags.
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<MaterialFxUniform>() as u64
                        ),
                    },
                    count: None,
                },
                // Water shader extras: second normal map (10), flow/DUDV
                // map (11) and per-chunk WaterFx storage buffer (13); the
                // primary water normal map reuses slot 4 (texture2 is
                // unused for water chunks) to stay within the 16 sampled
                // textures/stage WebGPU limit. Dummy views are bound for
                // non-water chunks; shader flags gate sampling.
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<WaterFxUniform>() as u64
                        ),
                    },
                    count: None,
                },
                // Material-fidelity extra textures: detail (12), bump
                // normal map (14), self-illum mask (15), refract tint
                // texture (16), plus the per-chunk extended material
                // uniform storage buffer (17, visible to vertex for tree
                // sway).
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 17,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<MaterialExtUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                // P6 per-chunk top-4 dynamic world lights storage buffer.
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<DynamicLightsUniform>() as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });

    // Water-only texture layout: same binding numbers/semantics as the
    // textured layout for the slots water.wgsl samples.
    let water_entries: Vec<wgpu::BindGroupLayoutEntry> = {
        let tex = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let cube = wgpu::BindGroupLayoutEntry {
            binding: 5,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        vec![
            tex(0),
            sampler(1),
            tex(2),
            sampler(3),
            tex(4),
            cube,
            sampler(8),
            tex(10),
            tex(11),
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(size_of::<WaterFxUniform>() as u64),
                },
                count: None,
            },
        ]
    };
    let water_texture_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:water-texture-layout"),
            entries: &water_entries,
        });

    // Sky layout (group 1 for the sky pipeline): six face textures
    // (rt/lf/bk/ft/up/dn at bindings 0..=5) plus one clamp sampler.
    let sky_entries: Vec<wgpu::BindGroupLayoutEntry> = (0..6)
        .map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        })
        .chain(std::iter::once(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        }))
        .collect();
    let sky_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("engine-render:sky-layout"),
        entries: &sky_entries,
    });

    // Scene-copy layout (M7b water refraction): the copied main colour
    // target (binding 0, float-filterable), the copied main depth
    // target (binding 1, depth sample type — read with `textureLoad`),
    // and a clamp sampler (binding 2, shared with the colour sample;
    // depth loads ignore it). One layout object serves both the flat
    // water pipeline (group 1) and the textured water pipeline
    // (group 2), so a single per-frame bind group works for both.
    let water_copy_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("engine-render:water-copy-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // P18 planar water reflection colour target (HDR) and its
                // per-frame reflected view-projection/plane uniform.
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(
                            size_of::<ReflectionParams>() as u64
                        ),
                    },
                    count: None,
                },
            ],
        });

    let flat_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:flat-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    let textured_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:textured-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout), Some(&texture_bind_group_layout)],
        immediate_size: 0,
    });
    let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:sky-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout), Some(&sky_bind_group_layout)],
        immediate_size: 0,
    });
    // Flat water (M7b/P18): uniforms + scene copy + sky cube for the
    // reflection sample (group 2, same layout/bind group as the sky
    // pass; the flat shader has no base/lightmap textures). Textured
    // water adds the copy as group 2 and the sky as group 3 after the
    // usual texture group 1.
    let flat_water_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:flat-water-pipeline-layout"),
        bind_group_layouts: &[
            Some(&bind_group_layout),
            Some(&water_copy_bind_group_layout),
            Some(&sky_bind_group_layout),
        ],
        immediate_size: 0,
    });
    let water_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:water-pipeline-layout"),
        bind_group_layouts: &[
            Some(&bind_group_layout),
            Some(&water_texture_bind_group_layout),
            Some(&water_copy_bind_group_layout),
            Some(&sky_bind_group_layout),
        ],
        immediate_size: 0,
    });
    let sun_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:sun-pipeline-layout"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });
    // Refract glass: uniforms + texture group + scene-copy group (colour,
    // depth, clamp sampler) reusing the water copy layout.
    let refract_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("engine-render:refract-pipeline-layout"),
        bind_group_layouts: &[
            Some(&bind_group_layout),
            Some(&texture_bind_group_layout),
            Some(&water_copy_bind_group_layout),
        ],
        immediate_size: 0,
    });

    // Shared scene shader helpers (RGBM lightmap unpack/curve + fog) are
    // prepended so the three pipelines cannot drift on the formulas.
    let flat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:flat"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("scene_common.wgsl"),
                "\n",
                include_str!("shader.wgsl")
            )
            .into(),
        ),
    });
    let textured_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:textured"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("scene_common.wgsl"),
                "\n",
                include_str!("textured.wgsl")
            )
            .into(),
        ),
    });
    let water_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:water"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("scene_common.wgsl"),
                "\n",
                include_str!("water.wgsl")
            )
            .into(),
        ),
    });
    let sky_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:sky"),
        source: wgpu::ShaderSource::Wgsl(include_str!("sky.wgsl").into()),
    });
    let sun_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:sun"),
        source: wgpu::ShaderSource::Wgsl(include_str!("sun.wgsl").into()),
    });
    let decal_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:decal"),
        source: wgpu::ShaderSource::Wgsl(include_str!("decal.wgsl").into()),
    });
    let refract_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("engine-render:refract"),
        source: wgpu::ShaderSource::Wgsl(
            concat!(
                include_str!("scene_common.wgsl"),
                "\n",
                include_str!("refract.wgsl")
            )
            .into(),
        ),
    });

    let flat_pipeline = make_pipeline(
        device,
        "engine-render:flat-pipeline",
        &flat_layout,
        &flat_shader,
        color_format,
        "fs_main",
        None,
        true,
        wgpu::CompareFunction::Less,
    );
    let textured_pipeline = make_pipeline(
        device,
        "engine-render:textured-pipeline",
        &textured_layout,
        &textured_shader,
        color_format,
        "fs_main",
        None,
        true,
        wgpu::CompareFunction::Less,
    );
    let flat_translucent_pipeline = make_pipeline(
        device,
        "engine-render:flat-translucent-pipeline",
        &flat_layout,
        &flat_shader,
        color_format,
        "fs_translucent",
        Some(ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let textured_translucent_pipeline = make_pipeline(
        device,
        "engine-render:textured-translucent-pipeline",
        &textured_layout,
        &textured_shader,
        color_format,
        "fs_main",
        Some(ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let flat_additive_pipeline = make_pipeline(
        device,
        "engine-render:flat-additive-pipeline",
        &flat_layout,
        &flat_shader,
        color_format,
        "fs_translucent",
        Some(ADDITIVE_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let textured_additive_pipeline = make_pipeline(
        device,
        "engine-render:textured-additive-pipeline",
        &textured_layout,
        &textured_shader,
        color_format,
        "fs_main",
        Some(ADDITIVE_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let decal_pipeline = make_pipeline(
        device,
        "engine-render:decal-pipeline",
        &textured_layout,
        &decal_shader,
        color_format,
        "fs_main",
        Some(MODULATE_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let refract_pipeline = make_pipeline(
        device,
        "engine-render:refract-pipeline",
        &refract_layout,
        &refract_shader,
        color_format,
        "fs_main",
        Some(ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let flat_water_pipeline = make_pipeline(
        device,
        "engine-render:flat-water-pipeline",
        &flat_water_layout,
        &flat_shader,
        color_format,
        "fs_water",
        Some(ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let water_pipeline = make_pipeline(
        device,
        "engine-render:water-pipeline",
        &water_layout,
        &water_shader,
        color_format,
        "fs_main",
        Some(ALPHA_BLEND),
        false,
        wgpu::CompareFunction::LessEqual,
    );
    let sky_pipeline = make_sky_pipeline(device, &sky_layout, &sky_shader, color_format);
    let sun_pipeline = make_sun_pipeline(device, &sun_layout, &sun_shader, color_format);
    let sky_vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:sky-cube"),
        contents: bytemuck::cast_slice(&sky_cube_vertices()),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let sky3d = sky3d::build_pipelines(
        device,
        color_format,
        &bind_group_layout,
        &texture_bind_group_layout,
    );

    BuiltPipelines {
        bind_group_layout,
        texture_bind_group_layout,
        water_texture_bind_group_layout,
        sky_bind_group_layout,
        water_copy_bind_group_layout,
        flat_pipeline,
        textured_pipeline,
        flat_translucent_pipeline,
        textured_translucent_pipeline,
        flat_additive_pipeline,
        textured_additive_pipeline,
        decal_pipeline,
        refract_pipeline,
        flat_water_pipeline,
        water_pipeline,
        sky_pipeline,
        sun_pipeline,
        sky_vertex_buffer,
        sky3d,
    }
}

/// Standard alpha blend for translucent/water passes: colour blends
/// `SrcAlpha / OneMinusSrcAlpha`; the alpha channel composes coverage
/// as `One / OneMinusSrcAlpha` (so a translucent surface over an
/// opaque one leaves an opaque framebuffer alpha).
const ALPHA_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::SrcAlpha,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Multiplicative blend for `DecalModulate` decals: result = dst * src
/// (Source `DstColor / Zero`), alpha channel preserved (`Zero / One`).
const MODULATE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Dst,
        dst_factor: wgpu::BlendFactor::Zero,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Additive blend for the sun disc: the fragment already carries the
/// soft-disc falloff in its colour, so constant factors (`One/One`)
/// add it to whatever the sky pass left. Alpha is not composited.
const ADDITIVE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::Zero,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Unit sky-cube corners as triangle soup (6 faces x 2 triangles x 3
/// vertices, positions in `[-1, 1]^3`). Culling is off for the sky
/// pipeline, so winding does not matter; the vertex shader normalizes
/// each corner into a view direction and places it at the far distance.
fn sky_cube_vertices() -> Vec<[f32; 3]> {
    // Four corners per face, in order around the face.
    let faces: [[[f32; 3]; 4]; 6] = [
        // +X
        [
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
        ],
        // -X
        [
            [-1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, 1.0, 1.0],
            [-1.0, -1.0, 1.0],
        ],
        // +Y
        [
            [-1.0, 1.0, -1.0],
            [1.0, 1.0, -1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        // -Y
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, -1.0, 1.0],
            [-1.0, -1.0, 1.0],
        ],
        // +Z
        [
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        // -Z
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
        ],
    ];
    let mut vertices = Vec::with_capacity(36);
    for face in &faces {
        vertices.extend_from_slice(&[face[0], face[1], face[2], face[0], face[2], face[3]]);
    }
    vertices
}

#[allow(clippy::too_many_arguments)]
fn make_pipeline(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
    fragment_entry: &'static str,
    blend: Option<wgpu::BlendState>,
    depth_write_enabled: bool,
    depth_compare: wgpu::CompareFunction,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<Vertex>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: 0,
                shader_location: 0,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: size_of::<[f32; 3]>() as wgpu::BufferAddress,
                shader_location: 1,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: (size_of::<[f32; 3]>() + size_of::<[f32; 2]>()) as wgpu::BufferAddress,
                shader_location: 2,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x2,
                offset: (size_of::<[f32; 3]>() + size_of::<[f32; 2]>() + size_of::<[f32; 3]>())
                    as wgpu::BufferAddress,
                shader_location: 3,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()) as wgpu::BufferAddress,
                shader_location: 4,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<f32>()) as wgpu::BufferAddress,
                shader_location: 5,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<f32>()
                    + size_of::<f32>()) as wgpu::BufferAddress,
                shader_location: 6,
            },
            // Per-vertex lighting multiplier (location 7); see
            // `Vertex::light` / `baked_light`.
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<f32>()
                    + size_of::<f32>()
                    + size_of::<f32>()) as wgpu::BufferAddress,
                shader_location: 7,
            },
            // P7 fog policy (location 8); see `fog_mode_code`.
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: (size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<[f32; 3]>()
                    + size_of::<[f32; 2]>()
                    + size_of::<f32>()
                    + size_of::<f32>()
                    + size_of::<f32>()
                    + size_of::<[f32; 3]>()) as wgpu::BufferAddress,
                shader_location: 8,
            },
            // World-space vertex normal (location 9) and material-fx
            // index (location 10).
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x3,
                offset: std::mem::offset_of!(Vertex, normal) as wgpu::BufferAddress,
                shader_location: 9,
            },
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32,
                offset: std::mem::offset_of!(Vertex, fx_index) as wgpu::BufferAddress,
                shader_location: 10,
            },
            // Detail-sprite billboard descriptor (location 11); see
            // `Vertex::sprite` / `billboards.rs`.
            wgpu::VertexAttribute {
                format: wgpu::VertexFormat::Float32x4,
                offset: std::mem::offset_of!(Vertex, sprite) as wgpu::BufferAddress,
                shader_location: 11,
            },
        ],
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            // Source faces are wound CW from the visible side
            // (`docs/FORMATS.md` §3.2, `engine-world` emits the stored
            // surfedge order unflipped).
            front_face: wgpu::FrontFace::Cw,
            // No culling yet, so winding in hand-built test chunks cannot
            // accidentally cull the geometry under test.
            // TODO(M3): enable `CullMode::Back` once winding is verified
            // on retail maps; double-sided for now.
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            // wgpu 31: both depth fields are `Option`s.
            depth_write_enabled: Some(depth_write_enabled),
            depth_compare: Some(depth_compare),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Build the 2D sky pipeline: single `Float32x3` position attribute,
/// no blending, no depth write, `LessEqual` depth test (so a sky
/// fragment at the far plane only wins where nothing opaque wrote
/// depth), double-sided.
fn make_sky_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let vertex_layout = wgpu::VertexBufferLayout {
        array_stride: size_of::<[f32; 3]>() as wgpu::BufferAddress,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &[wgpu::VertexAttribute {
            format: wgpu::VertexFormat::Float32x3,
            offset: 0,
            shader_location: 0,
        }],
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("engine-render:sky-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[Some(vertex_layout)],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Cw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Build the sun pipeline: a bufferless fullscreen triangle (the
/// vertex shader synthesizes positions from `vertex_index` and sets
/// clip z = w, so depth is exactly 1.0), additive blending, no depth
/// write, `LessEqual` depth test — the disc only appears where the
/// far plane / sky left depth untouched, never fogged (the shader has
/// no fog term), and never occluding anything drawn later.
fn make_sun_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    color_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("engine-render:sun-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Cw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: color_format,
                blend: Some(ADDITIVE_BLEND),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// Shared texture sampler: linear min/mag/mipmap, repeat addressing,
/// anisotropy 4 (wgpu clamps internally; all filters are linear, as
/// anisotropy > 1 requires).
fn make_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine-render:texture-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 4,
        border_color: None,
    })
}

/// Lightmap sampler: linear filtering, clamp-to-edge addressing (atlas
/// UVs are page-local and must never wrap into a neighbouring region).
/// Pages are mip-0 only, as with base textures in M2.
fn make_lightmap_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine-render:lightmap-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        lod_min_clamp: 0.0,
        lod_max_clamp: 32.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    })
}

/// Clamp a user-supplied lightmap scale into a sane range; non-finite
/// input (NaN/inf) falls back to [`DEFAULT_LIGHTMAP_SCALE`].
fn sanitize_lightmap_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        scale.clamp(0.0, 16.0)
    } else {
        DEFAULT_LIGHTMAP_SCALE
    }
}

fn make_depth_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:depth-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        // COPY_SRC: M7b water refraction copies this target before
        // sampling the copy (see `encode_scene`).
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// Create the M7b scene-copy targets at the main targets' size:
/// a colour texture in the main target's format (so
/// `copy_texture_to_texture` is format-compatible headless and
/// windowed alike) and a depth texture, both `COPY_DST` +
/// `TEXTURE_BINDING` only — they are never render attachments.
fn make_scene_copy_textures(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    color_format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::Texture) {
    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let color = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:scene-color-copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: color_format,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:scene-depth-copy"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH_FORMAT,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    (color, depth)
}

/// Per-frame planar water-reflection parameters (group 2 binding 4 of
/// the water pipelines): reflected camera view-projection with its clip-z
/// row replaced by the water-plane equation (`clip.z = world.z - plane_z`,
/// culling everything below the surface) plus an enable flag. 80 bytes,
/// std140-compatible.
#[repr(C)]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ReflectionParams {
    reflected_view_proj: [f32; 16],
    plane_z: f32,
    enabled: f32,
    _pad: [f32; 2],
}

impl ReflectionParams {
    fn from_plane(camera: &Camera, plane_z: Option<f32>) -> Self {
        match plane_z {
            Some(z) if z.is_finite() => Self {
                reflected_view_proj: reflection_view_proj(camera, z).to_cols_array(),
                plane_z: z,
                enabled: 1.0,
                _pad: [0.0; 2],
            },
            _ => Self {
                reflected_view_proj: Mat4::IDENTITY.to_cols_array(),
                plane_z: 0.0,
                enabled: 0.0,
                _pad: [0.0; 2],
            },
        }
    }
}

/// Camera mirrored across the horizontal plane `z = plane_z`: eye z is
/// reflected, forward/up z components negated. Rendering the actual world
/// through this camera's view-projection gives the planar reflection
/// image; the projection's clip-space z row is replaced by the plane
/// equation so geometry below the water surface is clipped.
fn mirrored_reflection_camera(camera: &Camera, plane_z: f32) -> Camera {
    Camera {
        eye: glam::Vec3::new(camera.eye.x, camera.eye.y, 2.0 * plane_z - camera.eye.z),
        forward: glam::Vec3::new(camera.forward.x, camera.forward.y, -camera.forward.z),
        up: glam::Vec3::new(camera.up.x, camera.up.y, -camera.up.z),
        ..*camera
    }
}

/// Reflected camera view-projection with clip z = world.z - plane_z so
/// fragments below the water plane are clipped at the near plane while
/// above-water geometry keeps valid `0 <= z <= w` depth.
fn reflection_view_proj(camera: &Camera, plane_z: f32) -> Mat4 {
    let mut vp = mirrored_reflection_camera(camera, plane_z).view_proj();
    vp.x_axis.z = 0.0;
    vp.y_axis.z = 0.0;
    vp.z_axis.z = 1.0;
    vp.w_axis.z = -plane_z;
    vp
}

/// Bind group for the scene-copy layout (group 1 of flat water /
/// group 2 of textured water): copied colour view, copied depth view,
/// the clamp sampler (the lightmap sampler object serves here -
/// clamp-to-edge linear is exactly what screen-space samples need), the
/// planar-reflection colour view and its per-frame parameters.
#[allow(clippy::too_many_arguments)]
fn make_scene_copy_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
    reflection_view: &wgpu::TextureView,
    reflection_params: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:scene-copy"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(reflection_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: reflection_params.as_entire_binding(),
            },
        ],
    })
}

/// CPU-side uniform contents for one frame. Fog (M7) rides here and
/// only here: fog values are rewritten per frame via
/// `queue.write_buffer`, so changing them never enters the scene
/// signature and never rebuilds textures/geometry.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn uniforms_for(
    camera: &Camera,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    fog: Option<&FogParams>,
    sun: Option<&SunDesc>,
    tonemap: Option<&TonemapDesc>,
    water_time: f32,
    sky_enabled: f32,
) -> Uniforms {
    uniforms_for_with_exposure(
        camera,
        lightmap_scale,
        lighting_mode,
        fog,
        sun,
        exposure_for(tonemap),
        water_time,
        sky_enabled,
        None,
    )
}

/// Sanitized camera/scene uniform block with an explicit exposure scalar
/// (fixed exposure from [`exposure_for`], or the auto-exposure controller's
/// current adapted value).
#[allow(clippy::too_many_arguments)]
fn uniforms_for_with_exposure(
    camera: &Camera,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    fog: Option<&FogParams>,
    sun: Option<&SunDesc>,
    exposure: f32,
    water_time: f32,
    sky_enabled: f32,
    flashlight: Option<&FlashlightDesc>,
) -> Uniforms {
    let fog = fog_uniforms(fog);
    let sun = sun_uniforms(sun);
    let flashlight = flashlight_uniforms(flashlight);
    let (forward, right, tan_half_fovy, aspect) = camera_basis(camera);
    let sanitize_component = |value: f32| if value.is_finite() { value } else { 0.0 };
    let exposure = if exposure.is_finite() {
        exposure.clamp(0.1, 10.0)
    } else {
        1.0
    };
    Uniforms {
        view_proj: camera.view_proj().to_cols_array(),
        lightmap_scale,
        lighting_mode: lighting_mode.code(),
        fog_start: fog.start,
        fog_end: fog.end,
        fog_color_max_density: [fog.color[0], fog.color[1], fog.color[2], fog.max_density],
        camera_eye_zfar: [
            sanitize_component(camera.eye.x),
            sanitize_component(camera.eye.y),
            sanitize_component(camera.eye.z),
            if camera.zfar.is_finite() && camera.zfar > 0.0 {
                camera.zfar
            } else {
                1000.0
            },
        ],
        exposure_znear_water_time_sun_enabled: [
            exposure,
            if camera.znear.is_finite() && camera.znear > 0.0 {
                camera.znear
            } else {
                0.1
            },
            if water_time.is_finite() {
                water_time.max(0.0)
            } else {
                0.0
            },
            sun.enabled,
        ],
        sun_direction_cos_outer: sun.direction_cos_outer,
        sun_color_cos_inner: sun.color_cos_inner,
        camera_forward_tan_half_fovy: [forward.x, forward.y, forward.z, tan_half_fovy],
        camera_right_aspect: [right.x, right.y, right.z, aspect],
        sky_enabled_pad: [sanitize_unit(sky_enabled), 0.0, 0.0, 0.0],
        flashlight_pos_intensity: flashlight.pos_intensity,
        flashlight_dir_range: flashlight.dir_range,
        flashlight_color_spot: flashlight.color_spot,
        flashlight_params: flashlight.params,
    }
}

/// Camera uniform buffer + bind group, created once per renderer.
/// Per frame only the contents change: [`UniformCache::update`]
/// rewrites the small uniform block with `queue.write_buffer`
/// instead of recreating the buffer and bind group every frame.
struct UniformCache {
    #[allow(dead_code)]
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

impl UniformCache {
    /// Refresh the planar-reflection camera uniform: uses the mirrored
    /// camera's eye/forward/right/up and the water-plane-clipped
    /// view-projection while keeping fog/sun/exposure/water uniforms.
    #[allow(clippy::too_many_arguments)]
    fn update_reflection(
        &self,
        queue: &wgpu::Queue,
        camera: &Camera,
        plane_z: f32,
        lightmap_scale: f32,
        lighting_mode: LightingMode,
        fog: Option<&FogParams>,
        sun: Option<&SunDesc>,
        exposure: f32,
        water_time: f32,
        sky_enabled: f32,
        flashlight: Option<&FlashlightDesc>,
    ) {
        let mirrored = mirrored_reflection_camera(camera, plane_z);
        let mut uniforms = uniforms_for_with_exposure(
            &mirrored,
            lightmap_scale,
            lighting_mode,
            fog,
            sun,
            exposure,
            water_time,
            sky_enabled,
            flashlight,
        );
        uniforms.view_proj = reflection_view_proj(camera, plane_z).to_cols_array();
        queue.write_buffer(
            &self.buffer,
            0,
            bytemuck::cast_slice(std::slice::from_ref(&uniforms)),
        );
    }

    fn new(device: &wgpu::Device, bind_group_layout: &wgpu::BindGroupLayout) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:uniforms"),
            size: size_of::<Uniforms>() as u64,
            // `COPY_DST` enables `queue.write_buffer` per-frame updates.
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("engine-render:uniforms"),
            layout: bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind_group }
    }

    /// Refresh the uniform contents for this frame (no recreation).
    #[allow(clippy::too_many_arguments)]
    fn update(
        &self,
        queue: &wgpu::Queue,
        camera: &Camera,
        lightmap_scale: f32,
        lighting_mode: LightingMode,
        fog: Option<&FogParams>,
        sun: Option<&SunDesc>,
        exposure: f32,
        water_time: f32,
        sky_enabled: f32,
        flashlight: Option<&FlashlightDesc>,
    ) {
        let uniforms = uniforms_for_with_exposure(
            camera,
            lightmap_scale,
            lighting_mode,
            fog,
            sun,
            exposure,
            water_time,
            sky_enabled,
            flashlight,
        );
        queue.write_buffer(
            &self.buffer,
            0,
            bytemuck::cast_slice(std::slice::from_ref(&uniforms)),
        );
    }
}

/// One uploaded scene texture. The `Texture` is kept alongside its view
/// so both outlive the submission that samples it.
struct UploadedTexture {
    #[allow(dead_code)]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Convert an f32 to IEEE 754 binary16 bits (round-to-nearest-even), used
/// to upload linear HDR texels as filterable `Rgba16Float` while preserving
/// values above 1.0 (clamped to the finite half range).
fn f32_to_f16(value: f32) -> u16 {
    if value.is_nan() {
        return 0;
    }
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00;
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7bff;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mantissa = frac | 0x0080_0000;
        let shift = (14 - half_exp) as u32;
        let mut half = (mantissa >> shift) as u16;
        let round_bit = 1u32 << (shift - 1);
        if (mantissa & round_bit) != 0 && ((mantissa & (round_bit - 1)) != 0 || (half & 1) != 0) {
            half = half.wrapping_add(1);
        }
        return sign | half;
    }
    let mut half = ((half_exp as u32) << 10) | (frac >> 13);
    let round_bit = 1u32 << 12;
    if (frac & round_bit) != 0 && ((frac & (round_bit - 1)) != 0 || (half & 1) != 0) {
        half += 1;
    }
    sign | (half as u16)
}

/// Upload-level payload: tightly packed LDR RGBA8 or HDR linear RGBA16F.
enum UploadLevelData {
    Rgba8(Vec<u8>),
    Rgba16F(Vec<u8>),
}

struct UploadLevel {
    width: u32,
    height: u32,
    data: UploadLevelData,
}

fn generate_ldr_mips(width: u32, height: u32, base: &[u8]) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, base.to_vec())];
    let (mut w, mut h) = (width, height);
    while w > 1 || h > 1 {
        let next_w = (w / 2).max(1);
        let next_h = (h / 2).max(1);
        let prev = &levels.last().expect("base level present").2;
        let mut next = vec![0u8; next_w as usize * next_h as usize * 4];
        for y in 0..next_h as usize {
            for x in 0..next_w as usize {
                let mut sum = [0u32; 4];
                let mut count = 0u32;
                for dy in 0..2 {
                    for dx in 0..2 {
                        let sx = (x * 2 + dx).min(w as usize - 1);
                        let sy = (y * 2 + dy).min(h as usize - 1);
                        let src = (sy * w as usize + sx) * 4;
                        for (c, slot) in sum.iter_mut().enumerate() {
                            *slot += u32::from(prev[src + c]);
                        }
                        count += 1;
                    }
                }
                let dst = (y * next_w as usize + x) * 4;
                for (c, slot) in sum.iter().enumerate() {
                    next[dst + c] = ((slot + count / 2) / count) as u8;
                }
            }
        }
        levels.push((next_w, next_h, next));
        w = next_w;
        h = next_h;
    }
    levels
}

/// Upload one base texture with a full mip chain for trilinear/anisotropic
/// sampling. Uses `TextureData::mips` when present (preserving HDR f32
/// texels through `Rgba16Float`, non-sRGB), otherwise uploads the legacy
/// RGBA8 mip 0 as sRGB plus CPU-generated box-filtered mips. Malformed
/// entries upload as `None` and chunks fall back to the flat pipeline.
fn upload_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &TextureData,
) -> Option<UploadedTexture> {
    let max_dimension = device.limits().max_texture_dimension_2d;
    let build_levels = || -> Option<(Vec<UploadLevel>, wgpu::TextureFormat)> {
        if tex.mips.is_empty() {
            let width = tex.width;
            let height = tex.height;
            if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
                return None;
            }
            let expected = (width as usize)
                .checked_mul(height as usize)?
                .checked_mul(4)?;
            if tex.rgba8.len() != expected {
                return None;
            }
            let levels = generate_ldr_mips(width, height, &tex.rgba8)
                .into_iter()
                .map(|(width, height, data)| UploadLevel {
                    width,
                    height,
                    data: UploadLevelData::Rgba8(data),
                })
                .collect();
            return Some((levels, wgpu::TextureFormat::Rgba8UnormSrgb));
        }
        let hdr = matches!(
            tex.mips.first()?.data,
            engine_core::scene::TextureLevelData::Rgba32F(_)
        );
        let mut levels = Vec::with_capacity(tex.mips.len());
        for (level_index, mip) in tex.mips.iter().enumerate() {
            let width = mip.width;
            let height = mip.height;
            if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
                return None;
            }
            let expected = (width as usize)
                .checked_mul(height as usize)?
                .checked_mul(4)?;
            match &mip.data {
                engine_core::scene::TextureLevelData::Rgba8(bytes) => {
                    if hdr {
                        return None;
                    }
                    let data = if level_index == 0 && bytes.is_empty() {
                        if tex.rgba8.len() != expected {
                            return None;
                        }
                        tex.rgba8.clone()
                    } else {
                        if bytes.len() != expected {
                            return None;
                        }
                        bytes.clone()
                    };
                    levels.push(UploadLevel {
                        width,
                        height,
                        data: UploadLevelData::Rgba8(data),
                    });
                }
                engine_core::scene::TextureLevelData::Rgba32F(values) => {
                    if !hdr || values.len() != expected {
                        return None;
                    }
                    let mut bytes = Vec::with_capacity(expected * 2);
                    for &v in values {
                        bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                    }
                    levels.push(UploadLevel {
                        width,
                        height,
                        data: UploadLevelData::Rgba16F(bytes),
                    });
                }
            }
        }
        let format = if hdr {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba8UnormSrgb
        };
        Some((levels, format))
    };
    let (mut levels, format) = build_levels()?;
    let base_width = levels.first().map(|level| level.width).unwrap_or(1).max(1);
    let base_height = levels.first().map(|level| level.height).unwrap_or(1).max(1);
    let max_levels = 32 - base_width.max(base_height).leading_zeros();
    if levels.len() > max_levels as usize {
        levels.truncate(max_levels as usize);
    }
    if levels.is_empty() {
        return None;
    }
    let (width, height) = (levels[0].width, levels[0].height);
    let mip_level_count = levels.len() as u32;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    for (mip_level, level) in levels.iter().enumerate() {
        let (bytes, bpp) = match &level.data {
            UploadLevelData::Rgba8(bytes) => (bytes.as_slice(), 4usize),
            UploadLevelData::Rgba16F(bytes) => (bytes.as_slice(), 8usize),
        };
        let unpadded_row = level.width as usize * bpp;
        let padded_row = unpadded_row.div_ceil(alignment) * alignment;
        let mut padded: Vec<u8> = Vec::new();
        let data: &[u8] = if padded_row == unpadded_row {
            bytes
        } else {
            padded.resize(padded_row * level.height as usize, 0);
            for row in 0..level.height as usize {
                let src = row * unpadded_row;
                let dst = row * padded_row;
                padded[dst..dst + unpadded_row].copy_from_slice(&bytes[src..src + unpadded_row]);
            }
            &padded
        };
        let bytes_per_row = u32::try_from(padded_row).ok()?;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: mip_level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(level.height),
            },
            wgpu::Extent3d {
                width: level.width,
                height: level.height,
                depth_or_array_layers: 1,
            },
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some(UploadedTexture { texture, view })
}

/// Upload one lightmap page as `Rgba8Unorm` — deliberately *not* sRGB:
/// pages hold RGBM-packed linear luxels (`rgb * a * 6.0`), which the
/// shader unpacks in `scene_common.wgsl` (P1). Malformed pages upload as
/// `None` and chunks referencing them take the white lightmap fallback.
fn upload_lightmap_page(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    page: &LightmapPage,
) -> Option<UploadedTexture> {
    upload_rgba8(
        device,
        queue,
        page.width,
        page.height,
        &page.rgba8,
        wgpu::TextureFormat::Rgba8Unorm,
        "engine-render:lightmap-page",
    )
}

/// Write an RGBA8 mip-0 payload into an existing (1-mip) texture, padding
/// rows to wgpu's 256-byte copy alignment.
fn write_rgba8_mip0(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Option<()> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if width == 0 || height == 0 || rgba8.len() != expected {
        return None;
    }
    let unpadded_row = width as usize * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let mut padded: Vec<u8> = Vec::new();
    let data: &[u8] = if padded_row == unpadded_row {
        rgba8
    } else {
        padded.resize(padded_row * height as usize, 0);
        for row in 0..height as usize {
            let src = row * unpadded_row;
            let dst = row * padded_row;
            padded[dst..dst + unpadded_row].copy_from_slice(&rgba8[src..src + unpadded_row]);
        }
        &padded
    };
    let bytes_per_row = u32::try_from(padded_row).ok()?;
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    Some(())
}

/// Re-upload existing lightmap page textures after a runtime light-style
/// repack (`RenderScene::lightmap_revision` change). Page sizes/formats
/// are unchanged; bind groups keep sampling the same texture handles.
fn write_lightmap_pages(
    queue: &wgpu::Queue,
    uploaded: &[Option<UploadedTexture>],
    pages: &[LightmapPage],
) {
    for (slot, page) in uploaded.iter().zip(pages.iter()) {
        if let Some(texture) = slot {
            let _ = write_rgba8_mip0(
                queue,
                &texture.texture,
                page.width,
                page.height,
                &page.rgba8,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_rgba8(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    width: u32,
    height: u32,
    rgba8: &[u8],
    format: wgpu::TextureFormat,
    label: &'static str,
) -> Option<UploadedTexture> {
    let max_dimension = device.limits().max_texture_dimension_2d;
    if width == 0 || height == 0 || width > max_dimension || height > max_dimension {
        return None;
    }
    let expected_len = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)?;
    if rgba8.len() != expected_len {
        return None;
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });

    // `queue.write_texture` accepts tight rows, but pad to the 256-byte
    // copy alignment anyway so the layout is valid on every backend/call.
    write_rgba8_mip0(queue, &texture, width, height, rgba8)?;
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    Some(UploadedTexture { texture, view })
}

/// Per-draw texture bind group (group 1: base texture + repeat sampler,
/// lightmap page + clamp sampler, blend-target texture2). Created once
/// per (texture, page, texture2) triple by [`SceneCache`] and reused
/// every frame thereafter. When the chunk has no usable texture2 the
/// caller passes the base view as `texture2_view`, making the shader's
/// `mix(base, texture2, blend)` a no-op at any blend weight.
#[allow(clippy::too_many_arguments)]
fn make_texture_bind_group(
    device: &wgpu::Device,
    texture_bind_group_layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    lightmap_sampler: &wgpu::Sampler,
    cube_sampler: &wgpu::Sampler,
    base_view: &wgpu::TextureView,
    lightmap_view: &wgpu::TextureView,
    texture2_view: &wgpu::TextureView,
    cubemap_view: &wgpu::TextureView,
    envmap_mask_view: &wgpu::TextureView,
    phong_view: &wgpu::TextureView,
    material_fx_buffer: &wgpu::Buffer,
    water_normal2_view: &wgpu::TextureView,
    water_flow_view: &wgpu::TextureView,
    water_fx_buffer: &wgpu::Buffer,
    detail_view: &wgpu::TextureView,
    bump_view: &wgpu::TextureView,
    self_illum_view: &wgpu::TextureView,
    refract_tint_view: &wgpu::TextureView,
    material_ext_buffer: &wgpu::Buffer,
    dynamic_lights_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:texture"),
        layout: texture_bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(base_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(lightmap_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(lightmap_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(texture2_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(cubemap_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(envmap_mask_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(phong_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(cube_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: material_fx_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(water_normal2_view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(water_flow_view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: water_fx_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(detail_view),
            },
            wgpu::BindGroupEntry {
                binding: 14,
                resource: wgpu::BindingResource::TextureView(bump_view),
            },
            wgpu::BindGroupEntry {
                binding: 15,
                resource: wgpu::BindingResource::TextureView(self_illum_view),
            },
            wgpu::BindGroupEntry {
                binding: 16,
                resource: wgpu::BindingResource::TextureView(refract_tint_view),
            },
            wgpu::BindGroupEntry {
                binding: 17,
                resource: material_ext_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 18,
                resource: dynamic_lights_buffer.as_entire_binding(),
            },
        ],
    })
}

/// Water bind group (group 1 of the textured water pipeline), using the
/// water-only texture layout subset.
#[allow(clippy::too_many_arguments)]
fn make_water_texture_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    lightmap_sampler: &wgpu::Sampler,
    cube_sampler: &wgpu::Sampler,
    base_view: &wgpu::TextureView,
    lightmap_view: &wgpu::TextureView,
    normal_view: &wgpu::TextureView,
    cubemap_view: &wgpu::TextureView,
    normal2_view: &wgpu::TextureView,
    flow_view: &wgpu::TextureView,
    water_fx_buffer: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:water-texture"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(base_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(lightmap_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::Sampler(lightmap_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(normal_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(cubemap_view),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(cube_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(normal2_view),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(flow_view),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: water_fx_buffer.as_entire_binding(),
            },
        ],
    })
}

/// Sky bind group (group 1 of the sky pipeline): face textures
/// rt/lf/bk/ft/up/dn at bindings 0..=5 plus the clamp sampler.
/// Per-face fallback: each resolved+uploaded face binds its own view;
/// a missing/out-of-range/failed face binds a 1x1 black fallback so the
/// other faces still render (clear colour / black on the missing face).
/// Returns `None` only when no face resolves at all.
fn make_sky_bind_group(
    device: &wgpu::Device,
    sky_bind_group_layout: &wgpu::BindGroupLayout,
    clamp_sampler: &wgpu::Sampler,
    textures: &[Option<UploadedTexture>],
    sky: Option<&SkyDesc>,
    fallback_view: &wgpu::TextureView,
) -> Option<wgpu::BindGroup> {
    let sky = sky?;
    if sky.faces.iter().all(|face| {
        face.and_then(|i| usize::try_from(i).ok())
            .and_then(|i| textures.get(i))
            .and_then(Option::as_ref)
            .is_none()
    }) {
        return None;
    }
    let mut entries: Vec<wgpu::BindGroupEntry<'_>> = Vec::with_capacity(7);
    for (binding, face) in sky.faces.iter().enumerate() {
        let view = face
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| textures.get(i))
            .and_then(Option::as_ref)
            .map(|uploaded| &uploaded.view)
            .unwrap_or(fallback_view);
        entries.push(wgpu::BindGroupEntry {
            binding: u32::try_from(binding).ok()?,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }
    entries.push(wgpu::BindGroupEntry {
        binding: 6,
        resource: wgpu::BindingResource::Sampler(clamp_sampler),
    });
    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("engine-render:sky"),
        layout: sky_bind_group_layout,
        entries: &entries,
    }))
}

/// Cheap identity of everything the upload cache depends on: texture
/// names/dimensions/pixel lengths, lightmap page dimensions/pixel
/// lengths, and per-chunk routing/geometry shape (texture index,
/// lightmap page index, per-chunk `uv`/`lm_uv`/`positions`/`indices`
/// lengths, alpha-test threshold bits, flat colour bits). The chunk
/// count is the routing list's length (`SceneSignature::chunks`), so
/// adding/removing a chunk invalidates just as surely as changing a
/// per-chunk vertex/index count. Pixel/vertex *contents* are
/// deliberately not hashed: replacing a texture or a chunk's vertices
/// in place must change a length, dims, name, count or routing field
/// to invalidate, which is the producer contract the cache relies on
/// (hashing megabytes of pixels/vertices per frame would defeat the
/// cache's purpose). Colour/threshold *scalars* are included because
/// they are O(1) per chunk and are baked into cached vertex buffers.
/// M7 additions: per-chunk translucent/water pass flags (they select
/// the pipeline variant per draw) and the 2D sky face texture indices
/// (they select the sky bind group, just like chunk texture indices).
/// M7b additions: the per-chunk blend-target texture2 index (it selects
/// the texture2 bind-group slot) and the blend weights' length plus a
/// 64-bit FNV-1a digest of their bits (blend values are baked into
/// cached vertex buffers, so an in-place value change must invalidate
/// geometry exactly like the O(1) colour/threshold scalars do; the
/// digest keeps that O(verts) time, O(1) memory, with no per-frame
/// allocation).
/// Lighting-tint additions: the flat tint bits (`None` vs `Some`
/// matters: `None` = white for textured chunks / chunk colour for flat
/// ones) and a per-chunk vertex-light length plus FNV-1a digest of its
/// bits, since both are baked into cached vertex buffers
/// (`Vertex::color`/`Vertex::light`) exactly like the blend weights.
/// Fog is deliberately absent: it is uniform-only data rewritten per
/// frame, so fog-value changes update pixels without rebuilding any
/// cached texture/geometry (M7 requirement). The M7b sun and tonemap
/// descriptors are absent for the same reason: both ride in the
/// camera uniform block (`sun_uniforms`/`exposure_for`), so toggling
/// or retuning them must not rebuild geometry either. The 3D-sky fields of
/// `SkyDesc` (`scale`/`camera`/`chunks`) are not consumed by the M7
/// renderer and stay out of the signature.
#[derive(Debug, Clone, PartialEq, Eq)]
struct SceneSignature {
    textures: Vec<TextureIdentity>,
    cubemaps: Vec<CubeIdentity>,
    lightmap_pages: Vec<PageIdentity>,
    /// One entry per chunk: its length is the chunk count.
    chunks: Vec<ChunkRouting>,
    /// rt/lf/bk/ft/up/dn texture indices when a sky is present with at
    /// least one face set; `None` when there is no sky (or no face).
    sky_faces: Option<[Option<u32>; 6]>,
    /// Routing/shape identity of the 3D-sky chunks (P21).
    sky_chunks: Vec<ChunkRouting>,
}

/// `(name, width, height, legacy pixel length, mip count, mip0 pixel
/// count, hdr)` for one base texture.
type TextureIdentity = (String, u32, u32, usize, u32, usize, bool);
/// `(name, face size, per-face pixel lengths)` for one cubemap.
type CubeIdentity = (String, u32, [usize; 6]);
/// `(width, height, pixel length)` for one lightmap page.
type PageIdentity = (u32, u32, usize);

/// Per-chunk cache identity: routing plus geometry *shape* (lengths
/// only) plus the baked per-vertex scalars. The alpha-test threshold
/// rides in per-vertex data, but including its sanitized bits keeps
/// the signature honest/conservative: an alpha-test-only change
/// rebuilds the cached geometry rather than relying on anything else.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkRouting {
    texture: Option<u32>,
    /// M7b: blend-target second texture index (`texture2` slot of the
    /// bind group; `None` binds the base view, so mixing is a no-op).
    texture2: Option<u32>,
    lightmap_page: Option<u32>,
    uv_len: usize,
    lm_uv_len: usize,
    /// Vertex count (`positions.len()`; one interleaved vertex each).
    vertex_count: usize,
    /// Index count (`indices.len()`).
    index_count: usize,
    alpha_test_bits: Option<u32>,
    /// Flat colour bits, baked into vertex data for flat chunks.
    color_bits: [u32; 3],
    /// M7: drawn in the translucent pass instead of opaque.
    translucent: bool,
    /// M7: drawn as a water surface in the translucent pass.
    water: bool,
    /// `SurfaceKind::DecalModulate` selects the multiplicative decal pipeline.
    decal_modulate: bool,
    /// M7b: blend-weight count (`blend.len()`; 0 = no blend).
    blend_len: usize,
    /// M7b: FNV-1a digest of the blend weight bits (see
    /// [`blend_digest`]); changes whenever any weight changes.
    blend_digest: u64,
    /// Lighting tint bits (`chunk.tint`, raw `f32` bits; `None` = no
    /// tint). Baked into vertex data, so any change rebuilds geometry.
    tint_bits: Option<[u32; 3]>,
    /// Per-vertex lighting count (`vertex_light.len()`; 0 = none).
    vertex_light_len: usize,
    /// FNV-1a digest of the vertex-light bits (see
    /// [`vertex_light_digest`]); changes whenever any entry changes.
    vertex_light_digest: u64,
    /// P7 per-chunk fog policy code baked into `Vertex::fog_mode`.
    fog_mode_bits: u32,
    /// Per-vertex normal count (`normals.len()`; 0 = derive face normal).
    normals_len: usize,
    /// FNV-1a digest of the normal bits (baked into cached vertices).
    normals_digest: u64,
    /// Envmap cubemap / mask texture and phong exponent texture routing
    /// (they select slots in the group-1 bind group).
    envmap_cubemap: Option<u32>,
    envmap_mask_texture: Option<u32>,
    phong_texture: Option<u32>,
    /// Water normal/flow map texture routing (select slots 10..12 of the
    /// group-1 bind group for water chunks).
    water_normal_texture: Option<u32>,
    water_normal2_texture: Option<u32>,
    water_flow_texture: Option<u32>,
    /// Digest of the chunk's water parameters (amounts, tints, fog,
    /// scrolls, cheap-water ranges, flags).
    water_digest: u64,
    /// Digest of the chunk's material-fx uniform (envmap/phong params,
    /// half-Lambert and vertex-lit flags).
    fx_digest: u64,
    /// Material-fidelity texture routing (detail/bump/self-illum mask/
    /// refract tint/normal), selecting bind-group slots.
    detail_texture: Option<u32>,
    bump_texture: Option<u32>,
    self_illum_mask: Option<u32>,
    refract_normal_texture: Option<u32>,
    refract_tint_texture: Option<u32>,
    /// Digest of the chunk's extended material parameters (detail/bump/
    /// self-illum/refract/unlit/sway).
    ext_digest: u64,
    /// Digest of the chunk's top-4 dynamic world lights (P6).
    dynamic_lights_digest: u64,
}

/// Per-chunk cache identity (routing + geometry shape + baked scalars).
fn chunk_routing(chunk: &MeshChunk) -> ChunkRouting {
    let [red, green, blue] = chunk.color;
    ChunkRouting {
        texture: chunk.texture,
        texture2: chunk.texture2,
        lightmap_page: chunk.lightmap_page,
        uv_len: chunk.uv.len(),
        lm_uv_len: chunk.lm_uv.len(),
        vertex_count: chunk.positions.len(),
        index_count: chunk.indices.len(),
        alpha_test_bits: chunk.alpha_test.map(|_| alpha_test_value(chunk).to_bits()),
        color_bits: [red.to_bits(), green.to_bits(), blue.to_bits()],
        translucent: chunk.translucent,
        water: chunk.surface == SurfaceKind::Water,
        decal_modulate: chunk.surface == SurfaceKind::DecalModulate,
        blend_len: chunk.blend.len(),
        blend_digest: blend_digest(&chunk.blend),
        tint_bits: chunk.tint.map(|tint| tint.map(f32::to_bits)),
        vertex_light_len: chunk.vertex_light.len(),
        vertex_light_digest: vertex_light_digest(&chunk.vertex_light),
        fog_mode_bits: fog_mode_code(chunk.fog_mode).to_bits(),
        normals_len: chunk.normals.len(),
        normals_digest: vertex_light_digest(&chunk.normals),
        envmap_cubemap: chunk.envmap.map(|env| env.cubemap),
        envmap_mask_texture: chunk.envmap.and_then(|env| env.mask_texture),
        phong_texture: chunk.phong.and_then(|phong| phong.exponent_texture),
        water_normal_texture: chunk.water.and_then(|water| water.normal_map),
        water_normal2_texture: chunk.water.and_then(|water| water.normal_map2),
        water_flow_texture: chunk.water.and_then(|water| water.flow_map),
        water_digest: water_params_digest(chunk.water.as_ref()),
        fx_digest: fx_digest(&MaterialFxUniform::from_chunk(
            chunk,
            chunk.envmap.is_some(),
        )),
        detail_texture: chunk.detail.map(|detail| detail.texture),
        bump_texture: chunk.bump.map(|bump| bump.texture),
        self_illum_mask: chunk.self_illum.and_then(|s| s.mask_texture),
        refract_normal_texture: chunk.refract.and_then(|r| r.normal_map),
        refract_tint_texture: chunk.refract.and_then(|r| r.tint_texture),
        ext_digest: fx_digest(&MaterialExtUniform::from_chunk(
            chunk, true, true, true, true, true,
        )),
        dynamic_lights_digest: fx_digest(&DynamicLightsUniform::from_lights(
            chunk.dynamic_lights.as_ref(),
        )),
    }
}

fn texture_identity(tex: &TextureData) -> TextureIdentity {
    let hdr = tex
        .mips
        .first()
        .is_some_and(|mip| matches!(mip.data, engine_core::scene::TextureLevelData::Rgba32F(_)));
    let (mip0_pixels, mip_count) = match tex.mips.first() {
        Some(mip) => (
            mip.width as usize * mip.height as usize,
            tex.mips.len() as u32,
        ),
        None => (tex.width as usize * tex.height as usize, 0),
    };
    (
        tex.name.clone(),
        tex.width,
        tex.height,
        tex.rgba8.len(),
        mip_count,
        mip0_pixels,
        hdr,
    )
}

fn scene_signature(scene: &RenderScene) -> SceneSignature {
    SceneSignature {
        textures: scene.textures.iter().map(texture_identity).collect(),
        cubemaps: scene
            .cubemaps
            .iter()
            .map(|cubemap| {
                (
                    cubemap.name.clone(),
                    cubemap.size,
                    std::array::from_fn(|face| cubemap.faces[face].len()),
                )
            })
            .collect(),
        lightmap_pages: scene
            .lightmap_pages
            .iter()
            .map(|page| (page.width, page.height, page.rgba8.len()))
            .collect(),
        chunks: scene.chunks.iter().map(chunk_routing).collect(),
        sky_faces: sky_faces_signature(scene.sky.as_ref()),
        sky_chunks: scene
            .sky
            .as_ref()
            .map(|sky| sky.chunks.iter().map(chunk_routing).collect())
            .unwrap_or_default(),
    }
}

/// The sky face indices that drive the sky bind group, or `None` when
/// there is no sky / no face set (an all-`None` sky draws nothing, so
/// it must not force a cache rebuild by itself).
fn sky_faces_signature(sky: Option<&SkyDesc>) -> Option<[Option<u32>; 6]> {
    let sky = sky?;
    if sky.faces.iter().any(Option::is_some) {
        Some(sky.faces)
    } else {
        None
    }
}

/// Per-vertex alpha-test threshold for `chunk`: 0 (disabled) when the
/// chunk is opaque (`alpha_test = None`) or the value is non-finite;
/// otherwise the reference clamped to `[0, 1]` (sampled alpha is in
/// that range). A chunk-level scalar, so no per-vertex data array is
/// needed and missing/short producer data can never panic here.
fn alpha_test_value(chunk: &MeshChunk) -> f32 {
    match chunk.alpha_test {
        Some(reference) if reference.is_finite() => reference.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// Per-vertex terrain blend weight for vertex `index`: 0 (base
/// texture) when the chunk's `blend` is empty, shorter than
/// `positions`, or the entry is non-finite; otherwise clamped to
/// `[0, 1]`. Missing/short producer data can never panic here.
fn blend_value(chunk: &MeshChunk, index: usize) -> f32 {
    match chunk.blend.get(index) {
        Some(value) if value.is_finite() => value.clamp(0.0, 1.0),
        _ => 0.0,
    }
}

/// FNV-1a digest of blend-weight bits, for the scene signature:
/// empty input yields the offset basis, and any changed weight (even
/// at equal length) changes the digest, forcing a geometry rebuild
/// of the baked per-vertex attribute (see [`ChunkRouting`]).
fn blend_digest(blend: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &value in blend {
        hash ^= u64::from(value.to_bits());
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// FNV-1a digest of per-vertex light bits, for the scene signature:
/// empty input yields the offset basis, and any changed entry (even
/// at equal length) changes the digest, forcing a geometry rebuild
/// of the baked `Vertex::light` attribute (see [`ChunkRouting`]).
fn vertex_light_digest(vertex_light: &[[f32; 3]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for entry in vertex_light {
        for &value in entry {
            hash ^= u64::from(value.to_bits());
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// One sanitized lighting channel (tint / vertex light): finite values
/// floor at 0 (negative light is meaningless) with no upper clamp
/// (overbright producers and the sRGB target's final clamp own that);
/// non-finite values fall back to the neutral white 1.0 rather than
/// punching a black/NaN hole in the surface.
fn sanitize_light_channel(value: f32) -> f32 {
    if value.is_finite() {
        value.max(0.0)
    } else {
        1.0
    }
}

fn sanitize_light(value: [f32; 3]) -> [f32; 3] {
    value.map(sanitize_light_channel)
}

/// The chunk's sanitized flat lighting tint, if it carries one.
fn chunk_tint(chunk: &MeshChunk) -> Option<[f32; 3]> {
    chunk.tint.map(sanitize_light)
}

/// Whether `chunk.vertex_light` is usable per-vertex lighting: present
/// and parallel to `positions`. Anything else (empty, short, long)
/// falls back to the flat tint / white rules in [`baked_light`].
fn vertex_light_matches(chunk: &MeshChunk) -> bool {
    !chunk.vertex_light.is_empty() && chunk.vertex_light.len() == chunk.positions.len()
}

/// Per-vertex colour baked into `Vertex::color` (location 2):
/// textured chunks are white (their texel is multiplied by `light`
/// instead), flat chunks use `tint.unwrap_or(color)` as the surface
/// colour — except flat water, which is unaffected by tint and keeps
/// the chunk colour its shader already uses as a weak refraction tint.
fn baked_color(chunk: &MeshChunk, textured: bool) -> [f32; 3] {
    if textured {
        [1.0, 1.0, 1.0]
    } else if chunk.surface == SurfaceKind::Water {
        chunk.color
    } else {
        chunk_tint(chunk).unwrap_or(chunk.color)
    }
}

/// Per-vertex lighting baked into `Vertex::light` (location 7):
/// matching `vertex_light` wins per-vertex in both paths; otherwise
/// textured chunks fall back to `tint.unwrap_or(white)` (tint *is*
/// their lighting), while flat chunks fall back to white (their tint
/// already replaced the surface colour in [`baked_color`], so it must
/// not multiply twice). Missing/short producer data can never panic
/// here: `index` is only dereferenced when the lengths match.
fn baked_light(chunk: &MeshChunk, index: usize, textured: bool) -> [f32; 3] {
    if vertex_light_matches(chunk) {
        return chunk
            .vertex_light
            .get(index)
            .map(|&value| sanitize_light(value))
            .unwrap_or([1.0, 1.0, 1.0]);
    }
    if textured {
        chunk_tint(chunk).unwrap_or([1.0, 1.0, 1.0])
    } else {
        [1.0, 1.0, 1.0]
    }
}

/// CPU mirror of the fragment discard (`textured.wgsl`), for tests:
/// discard when testing is enabled (threshold > 0) and the texel alpha
/// is below it.
#[cfg(test)]
fn alpha_discarded(alpha: f32, threshold: f32) -> bool {
    threshold > 0.0 && alpha < threshold
}

/// The lightmap page a chunk actually samples: `Some(index)` only when
/// the chunk carries lightmap UVs *and* names a page that uploaded
/// successfully. Everything else (no page, out-of-range page, malformed
/// page, empty `lm_uv`) takes the white fallback.
fn valid_lightmap_page(chunk: &MeshChunk, pages: &[Option<UploadedTexture>]) -> Option<usize> {
    if chunk.lm_uv.is_empty() {
        return None;
    }
    let index = chunk
        .lightmap_page
        .and_then(|page| usize::try_from(page).ok())?;
    if pages.get(index).is_some_and(Option::is_some) {
        Some(index)
    } else {
        None
    }
}

/// Per-chunk GPU geometry, built once per scene-signature rebuild and
/// reused every frame thereafter. `index_count` is the draw range
/// length, stored so the draw loop never re-derives it from CPU data.
struct ChunkBuffers {
    #[allow(dead_code)]
    vertex: wgpu::Buffer,
    #[allow(dead_code)]
    index: wgpu::Buffer,
    index_count: u32,
}

/// The blend-target texture2 index a chunk actually samples: `Some`
/// only when `chunk.texture2` names an uploaded texture. Missing,
/// out-of-range or failed uploads yield `None`, and the bind group
/// then binds the base view in the texture2 slot (mixing a texel with
/// itself is a no-op, so the base texture renders unchanged).
fn valid_texture2_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    chunk
        .texture2
        .and_then(|index| usize::try_from(index).ok())
        .filter(|&index| textures.get(index).is_some_and(Option::is_some))
}

/// Resolve `index` into an uploaded texture slot.
fn valid_texture_index(index: Option<u32>, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    index
        .and_then(|index| usize::try_from(index).ok())
        .filter(|&index| textures.get(index).is_some_and(Option::is_some))
}

/// The envmap cubemap slot a chunk actually samples: `Some(index)` only
/// when the chunk has an envmap, its cubemap index is in range and the
/// cubemap uploaded successfully. Anything else binds the dummy cube and
/// disables the reflection stage in the material-fx uniform.
fn valid_cubemap_index(chunk: &MeshChunk, cubemaps: &[Option<UploadedCubemap>]) -> Option<usize> {
    let envmap = chunk.envmap?;
    usize::try_from(envmap.cubemap)
        .ok()
        .filter(|&index| cubemaps.get(index).is_some_and(Option::is_some))
}

fn envmap_mask_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.envmap.and_then(|env| env.mask_texture), textures)
}

fn phong_texture_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(
        chunk.phong.and_then(|phong| phong.exponent_texture),
        textures,
    )
}

fn water_normal_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.water.and_then(|water| water.normal_map), textures)
}

fn water_normal2_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.water.and_then(|water| water.normal_map2), textures)
}

fn water_flow_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.water.and_then(|water| water.flow_map), textures)
}

fn detail_texture_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.detail.map(|detail| detail.texture), textures)
}

fn bump_texture_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.bump.map(|bump| bump.texture), textures)
}

fn self_illum_mask_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.self_illum.and_then(|s| s.mask_texture), textures)
}

fn refract_tint_index(chunk: &MeshChunk, textures: &[Option<UploadedTexture>]) -> Option<usize> {
    valid_texture_index(chunk.refract.and_then(|r| r.tint_texture), textures)
}

/// Bind-group cache key: base texture, lightmap page, texture2, envmap
/// cubemap/mask, phong exponent texture, water normal/normal2/flow
/// textures, and material-fidelity detail/bump/selfillum/refract
/// textures. Each `Option<usize>` selects a slot in the group-1 layout
/// (None = dummy view and feature disabled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct TextureBindGroupKey {
    texture: usize,
    page: Option<usize>,
    texture2: Option<usize>,
    cubemap: Option<usize>,
    mask: Option<usize>,
    phong: Option<usize>,
    water_normal: Option<usize>,
    water_normal2: Option<usize>,
    water_flow: Option<usize>,
    detail: Option<usize>,
    bump: Option<usize>,
    self_illum: Option<usize>,
    refract_tint: Option<usize>,
}

/// The bind-group key for a chunk, or `None` when the chunk takes the
/// flat pipeline (texture index missing/out of range/failed to upload, or
/// no bind group was built for the key). `page` is `None` exactly
/// when the chunk must sample the dummy white page (see
/// [`valid_lightmap_page`]); `texture2` is `None` exactly when the
/// texture2 slot binds the base view (see [`valid_texture2_index`]);
/// `cubemap`/`mask`/`phong` are `None` when the dummy view is bound.
fn texture_key_for_chunk(
    chunk: &MeshChunk,
    textures: &[Option<UploadedTexture>],
    lightmap_pages: &[Option<UploadedTexture>],
    cubemaps: &[Option<UploadedCubemap>],
    texture_bind_groups: &HashMap<TextureBindGroupKey, wgpu::BindGroup>,
) -> Option<TextureBindGroupKey> {
    let texture_index = chunk
        .texture
        .and_then(|index| usize::try_from(index).ok())
        .filter(|&index| textures.get(index).is_some_and(Option::is_some))?;
    let page_index = valid_lightmap_page(chunk, lightmap_pages);
    let texture2_index = valid_texture2_index(chunk, textures);
    let cubemap_index = valid_cubemap_index(chunk, cubemaps);
    let mask_index = envmap_mask_index(chunk, textures);
    let phong_index = phong_texture_index(chunk, textures);
    let key = TextureBindGroupKey {
        texture: texture_index,
        page: page_index,
        texture2: texture2_index,
        cubemap: cubemap_index,
        mask: mask_index,
        phong: phong_index,
        water_normal: water_normal_index(chunk, textures),
        water_normal2: water_normal2_index(chunk, textures),
        water_flow: water_flow_index(chunk, textures),
        detail: detail_texture_index(chunk, textures),
        bump: bump_texture_index(chunk, textures),
        self_illum: self_illum_mask_index(chunk, textures),
        refract_tint: refract_tint_index(chunk, textures),
    };
    // The cache prebuilds one bind group per used key; a missing
    // entry cannot happen when called from the draw loop against the
    // matching cache, and is a flat fallback, never a panic.
    texture_bind_groups.get(&key).map(|_| key)
}

/// Build the cached GPU geometry for one chunk, or `None` when the
/// chunk is not drawable (empty positions/indices, index count does
/// not fit `u32`, or any index out of bounds — a producer bug must
/// not become a GPU out-of-bounds read). Vertex contents: white
/// location-2 colour for textured chunks and `tint.unwrap_or(color)`
/// for flat ones (see [`baked_color`]), per-vertex lighting in
/// `Vertex::light` (see [`baked_light`]), world normals in
/// `Vertex::normal` (zero = derive), `fx_index` into the material-fx
/// buffer, `lm_enabled` from page validity, sanitized alpha-test
/// threshold, missing uv/lm_uv entries as 0.
#[allow(clippy::too_many_arguments)]
fn build_chunk_buffers(
    device: &wgpu::Device,
    chunk: &MeshChunk,
    textures: &[Option<UploadedTexture>],
    lightmap_pages: &[Option<UploadedTexture>],
    cubemaps: &[Option<UploadedCubemap>],
    texture_bind_groups: &HashMap<TextureBindGroupKey, wgpu::BindGroup>,
    fx_index: f32,
) -> Option<ChunkBuffers> {
    if chunk.positions.is_empty() || chunk.indices.is_empty() {
        return None;
    }
    let index_count = u32::try_from(chunk.indices.len()).ok()?;
    if chunk
        .indices
        .iter()
        .any(|&i| i as usize >= chunk.positions.len())
    {
        return None;
    }

    let textured = texture_key_for_chunk(
        chunk,
        textures,
        lightmap_pages,
        cubemaps,
        texture_bind_groups,
    )
    .is_some();
    let color = baked_color(chunk, textured);
    let lm_enabled = if valid_lightmap_page(chunk, lightmap_pages).is_some() {
        1.0
    } else {
        0.0
    };
    let alpha_test = alpha_test_value(chunk);
    let fog_mode = fog_mode_code(chunk.fog_mode);
    // Detail sprites: reinterpret the four static descriptor quad corners
    // (BL, BR, TR, TL) as a planted base anchor + per-vertex billboard
    // corner/dims; the vertex shader expands them camera-facing per frame
    // (see `billboards.rs`). Non-sprite/malformed chunks keep static
    // vertices with a zero sprite attribute.
    let billboards = billboards::sprite_billboards(chunk);

    let vertices: Vec<Vertex> = chunk
        .positions
        .iter()
        .enumerate()
        .map(|(index, &position)| {
            let (position, sprite) =
                match billboards.as_ref().and_then(|vertices| vertices.get(index)) {
                    Some(billboard) => (billboard.anchor, billboard.corner_dims),
                    None => (position, [0.0; 4]),
                };
            Vertex {
                position,
                uv: chunk.uv.get(index).copied().unwrap_or([0.0, 0.0]),
                color,
                lm_uv: chunk.lm_uv.get(index).copied().unwrap_or([0.0, 0.0]),
                lm_enabled,
                alpha_test,
                blend: blend_value(chunk, index),
                light: baked_light(chunk, index, textured),
                fog_mode,
                normal: chunk_vertex_normal(chunk, index),
                fx_index,
                sprite,
            }
        })
        .collect();
    let vertex = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:vertices"),
        contents: bytemuck::cast_slice(&vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("engine-render:indices"),
        contents: bytemuck::cast_slice(&chunk.indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    Some(ChunkBuffers {
        vertex,
        index,
        index_count,
    })
}

/// Cached GPU uploads for one scene: base textures, lightmap pages,
/// one group-1 bind group per (texture, page) pair actually used by a
/// chunk, and one [`ChunkBuffers`] slot per chunk (parallel to
/// `scene.chunks`; `None` = not drawable). Rebuilt only when
/// [`scene_signature`] changes; see [`SceneCache::ensure`]. Shared by
/// both renderers (one instance each).
struct SceneCache {
    signature: Option<SceneSignature>,
    textures: Vec<Option<UploadedTexture>>,
    lightmap_pages: Vec<Option<UploadedTexture>>,
    /// Keyed by `(texture index, lightmap page index, texture2 index)`;
    /// `None` page = the dummy white page (sampled but ignored via
    /// `lm_enabled = 0`), `None` texture2 = the base view bound again
    /// in the texture2 slot (blend mixing is then a no-op).
    texture_bind_groups: HashMap<TextureBindGroupKey, wgpu::BindGroup>,
    /// Water-only bind groups keyed by the same routing key, matching
    /// the reduced `water_texture_bind_group_layout`.
    water_texture_bind_groups: HashMap<TextureBindGroupKey, wgpu::BindGroup>,
    /// Sky bind group (6 faces + clamp sampler), `Some` only when the
    /// cached scene has a sky whose six faces are all in range and
    /// uploaded successfully.
    sky_bind_group: Option<wgpu::BindGroup>,
    /// P18 dummy sky bind group (the 1x1 dummy texture in all six
    /// face slots), bound to water draws when the scene has no usable
    /// sky so the reflection sample always has a valid binding; the
    /// water shader mixes it away via `sky_enabled = 0` in favour of
    /// the fog/default colour. Created lazily on the first rebuild.
    dummy_sky_bind_group: Option<wgpu::BindGroup>,
    /// 1x1 white sRGB texture backing the dummy sky bind group.
    dummy_sky: UploadedTexture,
    /// 1x1 black face bound in place of an unresolved/missing 2D sky face
    /// (per-face fallback: the other five faces still render).
    dummy_sky_black: UploadedTexture,
    /// Per-chunk GPU geometry, parallel to the cached scene's chunks.
    geometry: Vec<Option<ChunkBuffers>>,
    /// Per-chunk GPU geometry for the 3D skybox chunks, parallel to
    /// `scene.sky.chunks` (P21).
    sky_geometry: Vec<Option<ChunkBuffers>>,
    /// Dummy group-1 texture bind group used by flat 3D-sky chunks
    /// (their shader still declares the shared texture layout).
    dummy_texture_bind_group: Option<wgpu::BindGroup>,
    /// 3D-sky per-frame camera/fog uniform (buffer + group-2 group).
    sky3d_uniforms: sky3d::Sky3dUniformCache,
    dummy_lightmap: UploadedTexture,
    /// Uploaded environment cubemaps, parallel to `scene.cubemaps`.
    cubemaps: Vec<Option<UploadedCubemap>>,
    /// 1x1 white cube bound where a chunk has no usable envmap cubemap.
    dummy_cubemap: UploadedCubemap,
    cube_sampler: wgpu::Sampler,
    /// Per-scene material-fx storage buffer (group 1 binding 9); index 0
    /// is the disabled entry, chunk `i` uses entry `i + 1`.
    material_fx_buffer: Option<wgpu::Buffer>,
    /// Per-scene water-fx storage buffer (group 1 binding 13); same
    /// indexing as `material_fx_buffer`.
    water_fx_buffer: Option<wgpu::Buffer>,
    /// Per-scene extended material storage buffer (group 1 binding 17);
    /// same indexing as `material_fx_buffer`.
    material_ext_buffer: Option<wgpu::Buffer>,
    /// Per-scene dynamic world-lights storage buffer (group 1 binding 18);
    /// same indexing as `material_fx_buffer`.
    dynamic_lights_buffer: Option<wgpu::Buffer>,
    /// `RenderScene::lightmap_revision` currently uploaded to the GPU
    /// lightmap page textures (P1 runtime style repacks).
    lightmap_revision: Option<u64>,
    stats: CacheStats,
}

impl SceneCache {
    /// Bind group to use for water reflection: the scene sky when
    /// present, otherwise the dummy (the shader's `sky_enabled`
    /// uniform distinguishes the two).
    fn water_sky_bind_group(&self) -> Option<&wgpu::BindGroup> {
        self.sky_bind_group
            .as_ref()
            .or(self.dummy_sky_bind_group.as_ref())
    }
}

impl SceneCache {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sky3d_params_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        // 1x1 opaque white page, bound wherever a chunk has no usable
        // lightmap. Not counted in `stats.uploads` (not scene data).
        let dummy_lightmap = upload_rgba8(
            device,
            queue,
            1,
            1,
            &RGBM_WHITE,
            wgpu::TextureFormat::Rgba8Unorm,
            "engine-render:lightmap-dummy",
        )
        .expect("1x1 dummy lightmap must upload");
        // 1x1 white sRGB texture for the dummy sky faces (P18 water
        // reflection fallback binding). Not counted in `stats.uploads`.
        let dummy_sky = upload_rgba8(
            device,
            queue,
            1,
            1,
            &[255, 255, 255, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "engine-render:sky-dummy",
        )
        .expect("1x1 dummy sky must upload");
        let dummy_sky_black = upload_rgba8(
            device,
            queue,
            1,
            1,
            &[0, 0, 0, 255],
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "engine-render:sky-face-missing",
        )
        .expect("1x1 black sky face must upload");
        let sky3d_uniforms = sky3d::Sky3dUniformCache::new(device, sky3d_params_layout);
        let dummy_cubemap = upload_cubemap(
            device,
            queue,
            &CubemapData {
                name: "engine-render:cubemap-dummy".to_string(),
                size: 1,
                faces: std::array::from_fn(|_| vec![255, 255, 255, 255]),
            },
        )
        .expect("1x1 dummy cubemap must upload");
        let cube_sampler = make_cubemap_sampler(device);
        Self {
            signature: None,
            textures: Vec::new(),
            lightmap_pages: Vec::new(),
            texture_bind_groups: HashMap::new(),
            water_texture_bind_groups: HashMap::new(),
            sky_bind_group: None,
            dummy_sky_bind_group: None,
            dummy_sky,
            dummy_sky_black,
            geometry: Vec::new(),
            sky_geometry: Vec::new(),
            dummy_texture_bind_group: None,
            sky3d_uniforms,
            dummy_lightmap,
            cubemaps: Vec::new(),
            dummy_cubemap,
            cube_sampler,
            material_fx_buffer: None,
            water_fx_buffer: None,
            material_ext_buffer: None,
            dynamic_lights_buffer: None,
            lightmap_revision: None,
            stats: CacheStats::default(),
        }
    }

    /// Refresh the 3D-sky camera/fog uniform for this frame. Uniform-
    /// only: never rebuilds cached geometry/textures. Skipped when the
    /// scene has no drawable 3D-sky geometry.
    fn update_sky3d_params(&self, queue: &wgpu::Queue, camera: &Camera, scene: &RenderScene) {
        if !self.has_sky3d() {
            return;
        }
        self.sky3d_uniforms
            .update(queue, sky3d::Sky3dParams::for_frame(camera, scene));
    }

    /// Whether any 3D-sky chunk produced drawable GPU geometry.
    fn has_sky3d(&self) -> bool {
        self.sky_geometry.iter().any(Option::is_some)
    }

    /// Upload `scene`'s textures/pages, build their bind groups and
    /// per-chunk GPU geometry if the scene signature differs from the
    /// cached one; otherwise keep the existing GPU resources untouched
    /// (no uploads, no buffer/bind-group recreation).
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        scene: &RenderScene,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture_bind_group_layout: &wgpu::BindGroupLayout,
        water_texture_bind_group_layout: &wgpu::BindGroupLayout,
        sky_bind_group_layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        lightmap_sampler: &wgpu::Sampler,
    ) {
        let signature = scene_signature(scene);
        if self.signature.as_ref() == Some(&signature) {
            // Runtime light-style repacks (P1) update lightmap page
            // contents in place: re-upload the page textures without
            // rebuilding geometry or texture bind groups.
            if self.lightmap_revision != Some(scene.lightmap_revision) {
                write_lightmap_pages(queue, &self.lightmap_pages, &scene.lightmap_pages);
                self.lightmap_revision = Some(scene.lightmap_revision);
            }
            return;
        }
        self.signature = Some(signature);
        self.lightmap_revision = Some(scene.lightmap_revision);
        self.stats.cache_rebuilds += 1;
        self.stats.geometry_rebuilds += 1;

        let mut textures = Vec::with_capacity(scene.textures.len());
        for tex in &scene.textures {
            let uploaded = upload_texture(device, queue, tex);
            if uploaded.is_some() {
                self.stats.uploads += 1;
            }
            textures.push(uploaded);
        }
        self.textures = textures;

        let mut pages = Vec::with_capacity(scene.lightmap_pages.len());
        for page in &scene.lightmap_pages {
            let uploaded = upload_lightmap_page(device, queue, page);
            if uploaded.is_some() {
                self.stats.uploads += 1;
            }
            pages.push(uploaded);
        }
        self.lightmap_pages = pages;

        let mut cubemaps = Vec::with_capacity(scene.cubemaps.len());
        for cubemap in &scene.cubemaps {
            let uploaded = upload_cubemap(device, queue, cubemap);
            if uploaded.is_some() {
                self.stats.uploads += 1;
            }
            cubemaps.push(uploaded);
        }
        self.cubemaps = cubemaps;

        // Per-scene material-fx storage buffer: entry 0 disabled, one
        // entry per chunk (whether or not it uses envmap/phong), so the
        // shader indexes it by the baked `fx_index` vertex attribute.
        let mut fx_entries = Vec::with_capacity(scene.chunks.len() + 1);
        fx_entries.push(MaterialFxUniform::disabled());
        for chunk in &scene.chunks {
            let envmap_valid = valid_cubemap_index(chunk, &self.cubemaps).is_some();
            fx_entries.push(MaterialFxUniform::from_chunk(chunk, envmap_valid));
        }
        let material_fx_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:material-fx"),
            contents: bytemuck::cast_slice(&fx_entries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.material_fx_buffer = Some(material_fx_buffer);
        let fx_buffer = self
            .material_fx_buffer
            .as_ref()
            .expect("material-fx buffer was just created");

        // Per-scene water-fx storage buffer (entry 0 defaults/P18
        // fallback, one entry per chunk indexed by the same baked
        // `fx_index` vertex attribute).
        let mut water_entries = Vec::with_capacity(scene.chunks.len() + 1);
        water_entries.push(WaterFxUniform::disabled());
        for chunk in &scene.chunks {
            let normal_valid = water_normal_index(chunk, &self.textures).is_some();
            let normal2_valid = water_normal2_index(chunk, &self.textures).is_some();
            let flow_valid = water_flow_index(chunk, &self.textures).is_some();
            let envmap_valid = valid_cubemap_index(chunk, &self.cubemaps).is_some();
            water_entries.push(WaterFxUniform::from_chunk(
                chunk,
                normal_valid,
                normal2_valid,
                flow_valid,
                envmap_valid,
            ));
        }
        let water_fx_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:water-fx"),
            contents: bytemuck::cast_slice(&water_entries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.water_fx_buffer = Some(water_fx_buffer);
        let water_fx_buffer = self
            .water_fx_buffer
            .as_ref()
            .expect("water-fx buffer was just created");

        // Per-scene extended material buffer (detail/bump/self-illum/
        // refract/unlit) indexed by the same baked `fx_index` attribute.
        let mut ext_entries = Vec::with_capacity(scene.chunks.len() + 1);
        ext_entries.push(MaterialExtUniform::disabled());
        for chunk in &scene.chunks {
            let detail_valid = detail_texture_index(chunk, &self.textures).is_some();
            let bump_valid = bump_texture_index(chunk, &self.textures).is_some();
            let self_mask_valid = chunk
                .self_illum
                .and_then(|s| s.mask_texture)
                .is_none_or(|_| self_illum_mask_index(chunk, &self.textures).is_some());
            let refract_normal_valid = chunk.refract.and_then(|r| r.normal_map).is_none_or(|_| {
                valid_texture_index(chunk.refract.and_then(|r| r.normal_map), &self.textures)
                    .is_some()
            });
            let tint_valid = chunk
                .refract
                .and_then(|r| r.tint_texture)
                .is_none_or(|_| refract_tint_index(chunk, &self.textures).is_some());
            ext_entries.push(MaterialExtUniform::from_chunk(
                chunk,
                detail_valid,
                bump_valid,
                self_mask_valid,
                refract_normal_valid,
                tint_valid,
            ));
        }
        let material_ext_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:material-ext"),
            contents: bytemuck::cast_slice(&ext_entries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.material_ext_buffer = Some(material_ext_buffer);
        let ext_buffer = self
            .material_ext_buffer
            .as_ref()
            .expect("material-ext buffer was just created");

        // Per-scene dynamic world-lights buffer (entry 0 disabled, one
        // entry per chunk indexed by the same baked fx_index attribute).
        let mut dynamic_entries = Vec::with_capacity(scene.chunks.len() + 1);
        dynamic_entries.push(DynamicLightsUniform::disabled());
        for chunk in &scene.chunks {
            dynamic_entries.push(DynamicLightsUniform::from_lights(
                chunk.dynamic_lights.as_ref(),
            ));
        }
        let dynamic_lights_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("engine-render:dynamic-lights"),
            contents: bytemuck::cast_slice(&dynamic_entries),
            usage: wgpu::BufferUsages::STORAGE,
        });
        self.dynamic_lights_buffer = Some(dynamic_lights_buffer);
        let dynamic_lights_buffer = self
            .dynamic_lights_buffer
            .as_ref()
            .expect("dynamic-lights buffer was just created");

        // One bind group per routing key the chunks use (main world and
        // 3D sky chunks share the pool).
        self.texture_bind_groups.clear();
        self.water_texture_bind_groups.clear();
        let all_chunks = scene
            .chunks
            .iter()
            .chain(scene.sky.iter().flat_map(|sky| sky.chunks.iter()));
        for chunk in all_chunks {
            let texture_index = chunk
                .texture
                .and_then(|index| usize::try_from(index).ok())
                .filter(|&index| self.textures.get(index).is_some_and(Option::is_some));
            let Some(texture_index) = texture_index else {
                continue;
            };
            let page_index = valid_lightmap_page(chunk, &self.lightmap_pages);
            let texture2_index = valid_texture2_index(chunk, &self.textures);
            let cubemap_index = valid_cubemap_index(chunk, &self.cubemaps);
            let mask_index = envmap_mask_index(chunk, &self.textures);
            let phong_index = phong_texture_index(chunk, &self.textures);
            let water_normal_idx = water_normal_index(chunk, &self.textures);
            let water_normal2_idx = water_normal2_index(chunk, &self.textures);
            let water_flow_idx = water_flow_index(chunk, &self.textures);
            let detail_idx = detail_texture_index(chunk, &self.textures);
            let bump_idx = bump_texture_index(chunk, &self.textures);
            let self_illum_idx = self_illum_mask_index(chunk, &self.textures);
            let refract_tint_idx = refract_tint_index(chunk, &self.textures);
            let key = TextureBindGroupKey {
                texture: texture_index,
                page: page_index,
                texture2: texture2_index,
                cubemap: cubemap_index,
                mask: mask_index,
                phong: phong_index,
                water_normal: water_normal_idx,
                water_normal2: water_normal2_idx,
                water_flow: water_flow_idx,
                detail: detail_idx,
                bump: bump_idx,
                self_illum: self_illum_idx,
                refract_tint: refract_tint_idx,
            };
            if self.texture_bind_groups.contains_key(&key) {
                continue;
            }
            let base_view = self.textures[texture_index]
                .as_ref()
                .expect("filtered above: textured index has an upload")
                .view
                .clone();
            let lightmap_view = match page_index {
                Some(page) => self.lightmap_pages[page]
                    .as_ref()
                    .expect("valid_lightmap_page: page has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            // Slot 4 is texture2 for ordinary chunks; for water chunks it
            // carries the primary $normalmap (water never blends base
            // texture2). Without either, bind the base view so the
            // textured shader's blend is an exact no-op.
            let texture2_view = if let Some(index) = water_normal_idx {
                self.textures[index]
                    .as_ref()
                    .expect("water_normal_index: texture has an upload")
                    .view
                    .clone()
            } else {
                match texture2_index {
                    Some(index) => self.textures[index]
                        .as_ref()
                        .expect("valid_texture2_index: texture2 has an upload")
                        .view
                        .clone(),
                    None => base_view.clone(),
                }
            };
            let cubemap_view = match cubemap_index {
                Some(index) => self.cubemaps[index]
                    .as_ref()
                    .expect("valid_cubemap_index: cubemap has an upload")
                    .view
                    .clone(),
                None => self.dummy_cubemap.view.clone(),
            };
            let mask_view = match mask_index {
                Some(index) => self.textures[index]
                    .as_ref()
                    .expect("envmap_mask_index: texture has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            let phong_view = match phong_index {
                Some(index) => self.textures[index]
                    .as_ref()
                    .expect("phong_texture_index: texture has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            let water_normal2_view = match water_normal2_idx {
                Some(index) => self.textures[index]
                    .as_ref()
                    .expect("water_normal2_index: texture has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            let water_flow_view = match water_flow_idx {
                Some(index) => self.textures[index]
                    .as_ref()
                    .expect("water_flow_index: texture has an upload")
                    .view
                    .clone(),
                None => self.dummy_lightmap.view.clone(),
            };
            let texture_view_for = |index: Option<usize>| match index {
                Some(index) => self.textures[index]
                    .as_ref()
                    .map(|tex| tex.view.clone())
                    .unwrap_or_else(|| self.dummy_lightmap.view.clone()),
                None => self.dummy_lightmap.view.clone(),
            };
            let detail_view = texture_view_for(detail_idx);
            let bump_view = texture_view_for(bump_idx);
            let self_illum_view = texture_view_for(self_illum_idx);
            let refract_tint_view = texture_view_for(refract_tint_idx);
            #[allow(clippy::too_many_arguments)]
            let bind_group = make_texture_bind_group(
                device,
                texture_bind_group_layout,
                sampler,
                lightmap_sampler,
                &self.cube_sampler,
                &base_view,
                &lightmap_view,
                &texture2_view,
                &cubemap_view,
                &mask_view,
                &phong_view,
                fx_buffer,
                &water_normal2_view,
                &water_flow_view,
                water_fx_buffer,
                &detail_view,
                &bump_view,
                &self_illum_view,
                &refract_tint_view,
                ext_buffer,
                dynamic_lights_buffer,
            );
            self.texture_bind_groups.insert(key, bind_group);
            if chunk.surface == SurfaceKind::Water {
                let water_bind_group = make_water_texture_bind_group(
                    device,
                    water_texture_bind_group_layout,
                    sampler,
                    lightmap_sampler,
                    &self.cube_sampler,
                    &base_view,
                    &lightmap_view,
                    &texture2_view,
                    &cubemap_view,
                    &water_normal2_view,
                    &water_flow_view,
                    water_fx_buffer,
                );
                self.water_texture_bind_groups.insert(key, water_bind_group);
            }
        }

        // Sky bind group: only when all six faces are in range and
        // uploaded (any missing/malformed face skips the sky entirely,
        // leaving the clear colour — never a panic).
        self.sky_bind_group = make_sky_bind_group(
            device,
            sky_bind_group_layout,
            lightmap_sampler,
            &self.textures,
            scene.sky.as_ref(),
            &self.dummy_sky_black.view,
        );
        // Dummy sky bind group (P18): built once (the layout object is
        // pipeline-fixed), bound to water draws whenever the scene
        // sky is absent so the reflection binding is always valid.
        if self.dummy_sky_bind_group.is_none() {
            let mut entries: Vec<wgpu::BindGroupEntry<'_>> = (0..6)
                .map(|binding| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(&self.dummy_sky.view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::Sampler(lightmap_sampler),
            });
            self.dummy_sky_bind_group =
                Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("engine-render:sky-dummy"),
                    layout: sky_bind_group_layout,
                    entries: &entries,
                }));
        }
        if self.dummy_texture_bind_group.is_none() {
            self.dummy_texture_bind_group = Some(make_texture_bind_group(
                device,
                texture_bind_group_layout,
                sampler,
                lightmap_sampler,
                &self.cube_sampler,
                &self.dummy_sky.view,
                &self.dummy_lightmap.view,
                &self.dummy_sky.view,
                &self.dummy_cubemap.view,
                &self.dummy_sky.view,
                &self.dummy_lightmap.view,
                fx_buffer,
                &self.dummy_lightmap.view,
                &self.dummy_lightmap.view,
                water_fx_buffer,
                &self.dummy_lightmap.view,
                &self.dummy_lightmap.view,
                &self.dummy_lightmap.view,
                &self.dummy_lightmap.view,
                ext_buffer,
                dynamic_lights_buffer,
            ));
        }

        // Per-chunk GPU geometry, built once per rebuild (after the
        // texture/page uploads it depends on for textured/colour and
        // lightmap-enabled baking) and reused every frame. One slot
        // per chunk, parallel to `scene.chunks`; `None` = skipped.
        let mut geometry = Vec::with_capacity(scene.chunks.len());
        for (index, chunk) in scene.chunks.iter().enumerate() {
            // Entry 0 is the disabled fx uniform; chunk i uses i + 1.
            let fx_index = (index + 1) as f32;
            let buffers = build_chunk_buffers(
                device,
                chunk,
                &self.textures,
                &self.lightmap_pages,
                &self.cubemaps,
                &self.texture_bind_groups,
                fx_index,
            );
            if buffers.is_some() {
                // One vertex buffer + one index buffer per drawable chunk.
                self.stats.geometry_uploads += 2;
            }
            geometry.push(buffers);
        }
        self.geometry = geometry;
        // 3D-sky chunk geometry (parallel to `scene.sky.chunks`).
        let sky_chunks: &[MeshChunk] = scene
            .sky
            .as_ref()
            .map(|sky| sky.chunks.as_slice())
            .unwrap_or(&[]);
        let mut sky_geometry = Vec::with_capacity(sky_chunks.len());
        for chunk in sky_chunks {
            let buffers = build_chunk_buffers(
                device,
                chunk,
                &self.textures,
                &self.lightmap_pages,
                &self.cubemaps,
                &self.texture_bind_groups,
                0.0,
            );
            if buffers.is_some() {
                self.stats.geometry_uploads += 2;
            }
            sky_geometry.push(buffers);
        }
        self.sky_geometry = sky_geometry;
    }
}

/// Draw every chunk of `scene` into an already-begun render pass. Shared
/// by the headless and windowed paths so both present identical geometry.
///
/// All GPU resources come from caches built once per scene signature:
/// the camera bind group from `uniforms`, pipelines from `pipelines`,
/// and per-chunk vertex/index buffers (plus texture/page bind groups)
/// from `cache`. This function only binds and draws — it creates no
/// buffers or bind groups.
///
/// A chunk takes the textured pipeline only when its `texture` index is
/// in range, that texture uploaded successfully, and the cache built a
/// bind group for its (texture, page) pair; otherwise (index out of
/// range, empty `scene.textures`, malformed texture data) it takes the
/// flat pipeline with its debug colour. Textured chunks store a white
/// vertex colour, so the texture shows its true colours; the textured
/// fragment shader still multiplies by vertex colour.
///
/// Lightmaps: a chunk whose `lightmap_page` is in range, whose page
/// uploaded, and whose `lm_uv` is non-empty samples that page
/// (`lm_enabled = 1`, baked at geometry-build time); every other chunk
/// samples the dummy white page with `lm_enabled = 0`, i.e. a white
/// (1, 1, 1) light term. Flat chunks never sample a lightmap. Alpha
/// test: a textured chunk with `alpha_test = Some(r)` (r > 0 after
/// sanitizing) discards texels with `a < r` in the fragment shader;
/// opaque chunks carry 0 = disabled and flat chunks ignore the
/// attribute. Chunks whose cached geometry slot is `None` (empty or
/// out-of-bounds indices at build time) are skipped.
/// The M7b scene-copy targets for one frame's water pass (see
/// [`encode_scene`]): the destination colour/depth textures and the
/// bind group sampling them.
struct SceneCopyTargets<'a> {
    color: &'a wgpu::Texture,
    depth: &'a wgpu::Texture,
    bind_group: &'a wgpu::BindGroup,
}

/// Planar-reflection render target + mirrored-camera uniform for one
/// frame's water pass. `encode_scene` renders opaque chunks + sky/sun
/// into `color_view` from this camera before the main scene; the water
/// shader samples it through `reflection_view_proj`.
struct ReflectionTargets<'a> {
    color_view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
    uniforms: &'a UniformCache,
}

/// Whether `chunk` should use the planar reflection target in the water
/// shader: parsed Water material, above-water side, positive
/// `$reflectamount`, and neither `$forceenvmap` nor `$forcecheap`. Flat
/// procedurally-parameterised chunks keep the sky/envmap path.
fn chunk_wants_planar_reflection(chunk: &MeshChunk) -> bool {
    if chunk.surface != SurfaceKind::Water || chunk.texture.is_none() {
        return false;
    }
    let Some(params) = chunk.water else {
        return false;
    };
    params.above_water
        && params.reflect_amount.is_finite()
        && params.reflect_amount > 0.0
        && !params.force_envmap
        && !params.force_cheap
}

fn chunk_plane_z(chunk: &MeshChunk) -> Option<f32> {
    let mut sum = 0.0f64;
    let mut count = 0u32;
    for p in &chunk.positions {
        if p[2].is_finite() {
            sum += f64::from(p[2]);
            count += 1;
        }
    }
    (count > 0).then_some((sum / f64::from(count)) as f32)
}

/// Choose the planar reflection water plane for this frame, or `None`
/// to fall back to the sky/envmap reflection. Requires at least one
/// visible drawable above-water Water chunk with planar-eligible params
/// and `reflect_amount > 0`, the camera above that plane, and some
/// reflection content other than water (sky cube or opaque chunks) so
/// empty scenes fall back to `$envmap`.
fn water_reflection_plane(
    scene: &RenderScene,
    cache: &SceneCache,
    camera: &Camera,
    visible: Option<&[bool]>,
) -> Option<f32> {
    let sky_present = cache.sky_bind_group.is_some()
        || scene
            .sky
            .as_ref()
            .is_some_and(|sky| sky.faces.iter().any(Option::is_some));
    let has_opaque_content = scene
        .chunks
        .iter()
        .zip(cache.geometry.iter())
        .enumerate()
        .any(|(index, (chunk, buffers))| {
            buffers.is_some()
                && chunk_visible(visible, index)
                && chunk.surface != SurfaceKind::Water
                && !chunk.translucent
        });
    if !sky_present && !has_opaque_content {
        return None;
    }
    let explicit_plane = scene
        .water_reflection_plane
        .or_else(|| leaf_water_reflection_plane(scene, camera.eye));
    let mut best: Option<(f32, f32)> = None;
    for (chunk, buffers) in scene.chunks.iter().zip(cache.geometry.iter()) {
        if buffers.is_none() || !chunk_wants_planar_reflection(chunk) {
            continue;
        }
        let Some(plane_z) = explicit_plane.or_else(|| chunk_plane_z(chunk)) else {
            continue;
        };
        if !plane_z.is_finite() || camera.eye.z <= plane_z + 1.0e-3 {
            continue;
        }
        let dist = chunk_centroid_distance2(chunk, camera.eye);
        if best.is_none_or(|(best_dist, _)| dist < best_dist) {
            best = Some((dist, plane_z));
        }
    }
    best.map(|(_, plane_z)| plane_z)
}

/// Encode the whole frame for both entry points: pass 1 draws opaque
/// chunks, the sky cube and the sun disc; the colour and depth
/// targets are then copied (only when a water chunk exists, so plain
/// scenes pay no copy); pass 2 (`Load`) draws water back-to-front
/// sampling the copies, then the remaining translucent chunks
/// back-to-front. This is the pass ordering noclip's indirect pass
/// uses (opaque resolved, then indirect/refract, then translucent),
/// which is what keeps water from sampling itself: the copies hold
/// only opaque+sky+sun, and translucent glass never refracts either
/// (documented simplification — glass-over-water ordering within the
/// translucent class is by class, then by centroid distance, not a
/// single interleaved sort as in M7).
///
/// `zip` in the draw helpers pairs each chunk with its cached
/// buffers; the lengths match whenever `ensure` ran against this
/// scene (both render entry points guarantee that before drawing).
/// A chunk takes the textured pipeline only when its `texture` index
/// is in range, that texture uploaded successfully, and the cache
/// built a bind group for its (texture, page) pair; otherwise it
/// takes the flat pipeline with its debug colour. Lightmap/alpha-test
/// and skip rules are as documented on [`draw_one_chunk`].
#[allow(clippy::too_many_arguments)]
fn encode_scene(
    encoder: &mut wgpu::CommandEncoder,
    scene: &RenderScene,
    camera: &Camera,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
    particles: &particles::ParticleRenderer,
    dynamic: &dynamic::DynamicModelRenderer,
    impact_decals: &impact_decals::ImpactDecalRenderer,
    skinned: &skinned::SkinnedRenderer,
    color_texture: &wgpu::Texture,
    color_view: &wgpu::TextureView,
    depth_texture: &wgpu::Texture,
    depth_view: &wgpu::TextureView,
    scene_copy: Option<SceneCopyTargets<'_>>,
    reflection: Option<ReflectionTargets<'_>>,
    visible: Option<&[bool]>,
) -> FrameStats {
    let mut stats = FrameStats::default();
    let mut has_water = false;
    let mut has_translucent = false;
    let mut has_refract = false;
    for (index, (chunk, buffers)) in scene.chunks.iter().zip(cache.geometry.iter()).enumerate() {
        let Some(buffers) = buffers.as_ref() else {
            continue;
        };
        let tris = buffers.index_count as usize / 3;
        stats.chunks_total += 1;
        stats.triangles_total += tris;
        if !chunk_visible(visible, index) {
            continue;
        }
        stats.chunks_drawn += 1;
        stats.triangles_drawn += tris;
        if chunk.surface == SurfaceKind::Water {
            has_water = true;
        } else if chunk.translucent {
            has_translucent = true;
            if chunk.refract.is_some() {
                has_refract = true;
            }
        }
    }
    // Planar water reflection prepass (P18): render opaque chunks + 2D
    // sky + sun from the water-plane-mirrored camera into a separate HDR
    // target. Water is excluded (a surface cannot reflect itself), as are
    // translucent/refract chunks. Skipped entirely when no planar plane
    // was selected (the water shader then falls back to sky/envmap/SSR).
    if let Some(refl) = reflection {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-render:water-reflection"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: refl.color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: refl.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        for (index, (chunk, buffers)) in scene.chunks.iter().zip(cache.geometry.iter()).enumerate()
        {
            let Some(buffers) = buffers.as_ref() else {
                continue;
            };
            if !chunk_visible(visible, index)
                || chunk.translucent
                || chunk.surface == SurfaceKind::Water
            {
                continue;
            }
            draw_one_chunk(
                &mut pass,
                chunk,
                Some(buffers),
                refl.uniforms,
                pipelines,
                cache,
                false,
                None,
                None,
            );
        }
        draw_sky_cube(&mut pass, refl.uniforms, pipelines, cache);
        draw_sun(&mut pass, scene, refl.uniforms, pipelines);
    }

    // P21 sky prepass: when a 2D sky cube or 3D skybox geometry is
    // present, draw the sky backdrop first (2D cube, opaque 3D sky,
    // sun disc, translucent 3D sky), then clear depth and draw the
    // main world over it — matching Source's skybox-view-then-world
    // ordering, with the main world always winning occlusion.
    let has_sky_prepass = cache.sky_bind_group.is_some() || cache.has_sky3d();
    if has_sky_prepass {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-render:sky"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draw_sky_cube(&mut pass, uniforms, pipelines, cache);
        sky3d::draw_opaque(&mut pass, scene, uniforms, pipelines, cache);
        draw_sun(&mut pass, scene, uniforms, pipelines);
        sky3d::draw_translucent(&mut pass, scene, camera, uniforms, pipelines, cache);
    }

    {
        let color_load = if has_sky_prepass {
            wgpu::LoadOp::Load
        } else {
            wgpu::LoadOp::Clear(CLEAR_COLOR)
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-render:main"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        draw_opaque_sky_sun(
            &mut pass,
            scene,
            uniforms,
            pipelines,
            cache,
            !has_sky_prepass,
            visible,
        );
    }

    // Dynamic models (NPCs / movable meshes): opaque, depth-tested and
    // depth-writing against the static world, before water/translucent.
    dynamic::encode_dynamic_pass(
        encoder,
        color_view,
        depth_view,
        &uniforms.bind_group,
        dynamic,
    );

    // Scene-colour/depth copy for water refraction. Skipped when the
    // scene has no water (the common case) so translucent-only and
    // opaque frames never pay the copy bandwidth.
    let copy_bind_group = match (has_water || has_refract, scene_copy) {
        (true, Some(targets)) => {
            let extent = targets.color.size();
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: color_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: targets.color,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                extent,
            );
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: depth_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: targets.depth,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                extent,
            );
            Some(targets.bind_group)
        }
        _ => None,
    };

    if has_water || has_translucent {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("engine-render:translucent"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if has_water {
            if let Some(bind_group) = copy_bind_group {
                draw_sorted_chunks(
                    &mut pass,
                    scene,
                    camera,
                    uniforms,
                    pipelines,
                    cache,
                    true,
                    Some(bind_group),
                    cache.water_sky_bind_group(),
                    visible,
                );
            }
        }
        if has_translucent {
            draw_sorted_chunks(
                &mut pass,
                scene,
                camera,
                uniforms,
                pipelines,
                cache,
                false,
                copy_bind_group,
                None,
                visible,
            );
        }
    }

    skinned.encode_world_pass(encoder, color_view, depth_view, &uniforms.bind_group);
    impact_decals::encode_decal_pass(
        encoder,
        color_view,
        depth_view,
        &uniforms.bind_group,
        impact_decals,
    );
    particles::encode_particle_pass(
        encoder,
        color_view,
        depth_view,
        &uniforms.bind_group,
        particles,
    );
    skinned.encode_viewmodel_pass(encoder, color_view, depth_view, &uniforms.bind_group);
    dynamic::encode_fade_pass(encoder, color_view, dynamic);
    stats
}

/// Pass 1: opaque chunks (depth-writing), then the 2D sky cube
/// (`LessEqual` at the far plane, never fogged), then the sun disc
/// (additive, far-plane depth only, never fogged) when the scene's
/// sanitized sun is enabled.
#[allow(clippy::too_many_arguments)]
fn draw_opaque_sky_sun(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
    draw_sky_and_sun: bool,
    visible: Option<&[bool]>,
) {
    for (index, (chunk, buffers)) in scene.chunks.iter().zip(cache.geometry.iter()).enumerate() {
        if buffers.is_none() || !chunk_visible(visible, index) {
            continue;
        }
        if chunk.translucent || chunk.surface == SurfaceKind::Water {
            continue;
        }
        draw_one_chunk(
            pass,
            chunk,
            buffers.as_ref(),
            uniforms,
            pipelines,
            cache,
            false,
            None,
            None,
        );
    }

    if draw_sky_and_sun {
        draw_sky_cube(pass, uniforms, pipelines, cache);
        draw_sun(pass, scene, uniforms, pipelines);
    }
}

/// Draw the camera-centred 2D sky cube (`LessEqual` far-plane depth,
/// no depth write) using the shared camera uniform.
fn draw_sky_cube(
    pass: &mut wgpu::RenderPass<'_>,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
) {
    if let Some(sky_bind_group) = &cache.sky_bind_group {
        pass.set_bind_group(0, &uniforms.bind_group, &[]);
        pass.set_pipeline(&pipelines.sky_pipeline);
        pass.set_bind_group(1, sky_bind_group, &[]);
        pass.set_vertex_buffer(0, pipelines.sky_vertex_buffer.slice(..));
        pass.draw(0..36, 0..1);
    }
}

/// Draw the additive `env_sun` disc (bufferless fullscreen triangle,
/// clip z = w so the `LessEqual` test passes only over sky/clear or
/// where no opaque depth was written).
fn draw_sun(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
) {
    if sun_uniforms(scene.sun.as_ref()).enabled > 0.5 {
        pass.set_bind_group(0, &uniforms.bind_group, &[]);
        pass.set_pipeline(&pipelines.sun_pipeline);
        pass.draw(0..3, 0..1);
    }
}

/// Whether a water chunk belongs on the camera's side of its water
/// plane. Source maps pair `$abovewater 1` (surface seen from above) and
/// `$abovewater 0` (`*_beneath`, seen from below) materials on the same
/// plane; drawing both double-blends the surface (and doubles the
/// expensive water shader). Procedural chunks (`chunk.water == None`,
/// used by the P18 fallback tests) have no paired split and always draw.
/// Water surfaces are horizontal in Source; the chunk's up-oriented
/// triangle normal + vertex height decide which side the eye is on
/// (degenerate/empty chunks fall back to always visible).
fn water_chunk_visible(chunk: &MeshChunk, camera: &Camera) -> bool {
    let Some(params) = chunk.water else {
        return true;
    };
    let eye = [camera.eye.x, camera.eye.y, camera.eye.z];
    let mut plane_point: Option<[f32; 3]> = None;
    let mut normal = [0.0f32, 0.0, 0.0];
    for tri in chunk.indices.chunks_exact(3) {
        let Some(a) = chunk.positions.get(tri[0] as usize) else {
            continue;
        };
        let Some(b) = chunk.positions.get(tri[1] as usize) else {
            continue;
        };
        let Some(c) = chunk.positions.get(tri[2] as usize) else {
            continue;
        };
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cross = [
            ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0],
        ];
        let len2 = cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
        if len2.is_finite() && len2 > 1e-10 {
            normal = cross;
            plane_point = Some(*a);
            break;
        }
    }
    let camera_above = if let Some(point) = plane_point {
        // Orient the plane normal upward (+Z) and test the camera side;
        // for vertical/near-vertical geometry fall back to height.
        if normal[2] < 0.0 {
            normal = [-normal[0], -normal[1], -normal[2]];
        }
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        if len.is_finite() && len > 1e-6 && normal[2] / len > 0.2 {
            let d = [eye[0] - point[0], eye[1] - point[1], eye[2] - point[2]];
            d[0] * normal[0] + d[1] * normal[1] + d[2] * normal[2] >= 0.0
        } else {
            eye[2] >= point[2]
        }
    } else if let Some(point) = chunk.positions.first() {
        eye[2] >= point[2]
    } else {
        return true;
    };
    camera_above == params.above_water
}

/// Pass-2 helper: draw one translucent class back-to-front by
/// chunk-centroid distance (the cheapest correct-enough painter's
/// sort for overlays and glass). `water = true` selects water chunks
/// (with the scene-copy bind group); `false` selects the remaining
/// translucent chunks. Water chunks take the water pipelines
/// regardless of their `translucent` flag; parsed Water VMT chunks on
/// the far side of their plane are skipped (see [`water_chunk_visible`]).
#[allow(clippy::too_many_arguments)]
fn draw_sorted_chunks(
    pass: &mut wgpu::RenderPass<'_>,
    scene: &RenderScene,
    camera: &Camera,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
    water: bool,
    scene_copy_bind_group: Option<&wgpu::BindGroup>,
    sky_bind_group: Option<&wgpu::BindGroup>,
    visible: Option<&[bool]>,
) {
    let mut order: Vec<(usize, f32)> = Vec::new();
    for (index, (chunk, buffers)) in scene.chunks.iter().zip(cache.geometry.iter()).enumerate() {
        if buffers.is_none() || !chunk_visible(visible, index) {
            continue;
        }
        let selected = if water {
            chunk.surface == SurfaceKind::Water && water_chunk_visible(chunk, camera)
        } else {
            chunk.translucent && chunk.surface != SurfaceKind::Water
        };
        if selected {
            order.push((index, chunk_centroid_distance2(chunk, camera.eye)));
        }
    }
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (index, _) in order {
        let chunk = &scene.chunks[index];
        let Some(buffers) = cache.geometry[index].as_ref() else {
            continue;
        };
        draw_one_chunk(
            pass,
            chunk,
            Some(buffers),
            uniforms,
            pipelines,
            cache,
            true,
            scene_copy_bind_group,
            sky_bind_group,
        );
    }
}

/// Whether a visible chunk needs the opaque scene colour/depth copy
/// (water refraction/reflection or Refract glass).
fn chunk_needs_scene_copy(chunk: &MeshChunk) -> bool {
    chunk.surface == SurfaceKind::Water || (chunk.translucent && chunk.refract.is_some())
}

/// Squared distance from `eye` to the chunk's vertex centroid (the
/// cheap translucent sort key). Empty chunks never reach the sort
/// (no cached geometry), but return a finite 0 rather than NaN.
fn chunk_centroid_distance2(chunk: &MeshChunk, eye: glam::Vec3) -> f32 {
    if chunk.positions.is_empty() {
        return 0.0;
    }
    let mut sum = glam::Vec3::ZERO;
    for position in &chunk.positions {
        sum += glam::Vec3::new(position[0], position[1], position[2]);
    }
    let centroid = sum / chunk.positions.len() as f32;
    let delta = centroid - eye;
    delta.length_squared()
}

/// Draw one chunk with the pipeline variant for its pass class. In the
/// translucent pass (`translucent_pass = true`), water surface wins
/// over the plain translucent flag; outside it the chunk is opaque.
#[allow(clippy::too_many_arguments)]
fn draw_one_chunk(
    pass: &mut wgpu::RenderPass<'_>,
    chunk: &MeshChunk,
    buffers: Option<&ChunkBuffers>,
    uniforms: &UniformCache,
    pipelines: &BuiltPipelines,
    cache: &SceneCache,
    translucent_pass: bool,
    scene_copy_bind_group: Option<&wgpu::BindGroup>,
    sky_bind_group: Option<&wgpu::BindGroup>,
) {
    let Some(buffers) = buffers else {
        return;
    };
    // The cache prebuilt one bind group per (texture, page) pair; a
    // missing entry (cannot happen while the signature matches) is
    // a flat fallback, never a panic.
    let texture_key = texture_key_for_chunk(
        chunk,
        &cache.textures,
        &cache.lightmap_pages,
        &cache.cubemaps,
        &cache.texture_bind_groups,
    );
    let water = chunk.surface == SurfaceKind::Water;
    let texture_bind_group = texture_key.and_then(|key| cache.texture_bind_groups.get(&key));
    let water_bind_group = texture_key.and_then(|key| cache.water_texture_bind_groups.get(&key));
    let texture_bind_group = if water {
        water_bind_group
    } else {
        texture_bind_group
    };
    pass.set_bind_group(0, &uniforms.bind_group, &[]);
    if translucent_pass
        && chunk.surface == SurfaceKind::DecalModulate
        && let Some(bind_group) = texture_bind_group
    {
        pass.set_pipeline(&pipelines.decal_pipeline);
        pass.set_bind_group(1, bind_group, &[]);
        pass.set_vertex_buffer(0, buffers.vertex.slice(..));
        pass.set_index_buffer(buffers.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..buffers.index_count, 0, 0..1);
        return;
    }
    if translucent_pass
        && !water
        && chunk.refract.is_some()
        && let (Some(bind_group), Some(copy)) = (texture_bind_group, scene_copy_bind_group)
    {
        pass.set_pipeline(&pipelines.refract_pipeline);
        pass.set_bind_group(1, bind_group, &[]);
        pass.set_bind_group(2, copy, &[]);
        pass.set_vertex_buffer(0, buffers.vertex.slice(..));
        pass.set_index_buffer(buffers.index.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..buffers.index_count, 0, 0..1);
        return;
    }
    match (water, translucent_pass, texture_bind_group) {
        (true, _, Some(bind_group)) => {
            pass.set_pipeline(&pipelines.water_pipeline);
            pass.set_bind_group(1, bind_group, &[]);
            if let Some(copy) = scene_copy_bind_group {
                pass.set_bind_group(2, copy, &[]);
            }
            if let Some(sky) = sky_bind_group {
                pass.set_bind_group(3, sky, &[]);
            }
        }
        (true, _, None) => {
            pass.set_pipeline(&pipelines.flat_water_pipeline);
            if let Some(copy) = scene_copy_bind_group {
                pass.set_bind_group(1, copy, &[]);
            }
            if let Some(sky) = sky_bind_group {
                pass.set_bind_group(2, sky, &[]);
            }
        }
        (false, true, Some(bind_group)) => {
            let additive = chunk.fog_mode == FogMode::Additive;
            pass.set_pipeline(if additive {
                &pipelines.textured_additive_pipeline
            } else {
                &pipelines.textured_translucent_pipeline
            });
            pass.set_bind_group(1, bind_group, &[]);
        }
        (false, true, None) => {
            let additive = chunk.fog_mode == FogMode::Additive;
            pass.set_pipeline(if additive {
                &pipelines.flat_additive_pipeline
            } else {
                &pipelines.flat_translucent_pipeline
            });
        }
        (false, false, Some(bind_group)) => {
            pass.set_pipeline(&pipelines.textured_pipeline);
            pass.set_bind_group(1, bind_group, &[]);
        }
        (false, false, None) => {
            pass.set_pipeline(&pipelines.flat_pipeline);
        }
    }
    pass.set_vertex_buffer(0, buffers.vertex.slice(..));
    pass.set_index_buffer(buffers.index.slice(..), wgpu::IndexFormat::Uint32);
    pass.draw_indexed(0..buffers.index_count, 0, 0..1);
}

impl Renderer {
    pub fn new_headless() -> Result<Self, RenderError> {
        // `WGPU_BACKEND` (comma list: vulkan/dx12/metal/gl/…) overrides the
        // default of all backends when set.
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::all().with_env();
        let instance = wgpu::Instance::new(instance_desc);

        let adapter_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        };
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options))
            .map_err(|_| RenderError::NoAdapter)?;
        let adapter_max_texture_dimension_2d = adapter.limits().max_texture_dimension_2d;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("engine-render headless"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| RenderError::Device(format!("{e:?}")))?;

        let max_texture_dimension_2d =
            adapter_max_texture_dimension_2d.min(device.limits().max_texture_dimension_2d);

        // Scene pipelines render linear HDR into `Rgba16Float`; the final
        // post pass writes LDR (`COLOR_FORMAT`) and UI composites over it.
        let mut pipelines = PipelineCache::default();
        let built = pipelines.get_or_build(&device, post::HDR_COLOR_FORMAT);
        let uniform_layout = built.bind_group_layout.clone();
        let sky3d_params_layout = built.sky3d.params_layout.clone();
        let uniforms = UniformCache::new(&device, &uniform_layout);
        let reflection_uniforms = UniformCache::new(&device, &uniform_layout);
        let sampler = make_sampler(&device);
        let lightmap_sampler = make_lightmap_sampler(&device);
        let cache = SceneCache::new(&device, &queue, &sky3d_params_layout);
        let particles =
            particles::ParticleRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let skinned =
            skinned::SkinnedRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let ui = engine_ui::UiRenderer::new(&device, &queue, COLOR_FORMAT);
        let dynamic =
            dynamic::DynamicModelRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let impact_decals = impact_decals::ImpactDecalRenderer::new(
            &device,
            &queue,
            post::HDR_COLOR_FORMAT,
            &uniform_layout,
        );
        let post = post::PostProcessor::new(&device, &queue, COLOR_FORMAT);

        Ok(Self {
            instance,
            device,
            queue,
            pipelines,
            uniforms,
            reflection_uniforms,
            sampler,
            lightmap_sampler,
            cache,
            particles,
            skinned,
            ui,
            dynamic,
            impact_decals,
            post,
            auto_exposure: false,
            frame_dt: 1.0 / 60.0,
            lightmap_scale: DEFAULT_LIGHTMAP_SCALE,
            lighting_mode: DEFAULT_LIGHTING_MODE,
            max_texture_dimension_2d,
            started: Instant::now(),
            last_frame_stats: FrameStats::default(),
            scene_epoch: None,
            validated_epoch: None,
            flashlight: None,
        })
    }

    /// Set the player HEV flashlight spot for subsequent frames (`None`
    /// disables it). Uniform-only: toggling never rebuilds scene caches.
    pub fn set_flashlight(&mut self, flashlight: Option<FlashlightDesc>) {
        self.flashlight = flashlight;
    }

    /// Current player HEV flashlight parameters for the next frame.
    pub fn flashlight(&self) -> Option<FlashlightDesc> {
        self.flashlight
    }

    /// Declare a static scene epoch; repeated renders with the same
    /// epoch skip the per-frame scene-signature scan. Pass `None` (the
    /// default) to keep verifying the signature on every render.
    pub fn set_scene_epoch(&mut self, epoch: Option<u64>) {
        if self.scene_epoch != epoch {
            self.scene_epoch = epoch;
            self.validated_epoch = None;
        }
    }

    /// Current lightmap overbright scale (see [`DEFAULT_LIGHTMAP_SCALE`]).
    pub fn lightmap_scale(&self) -> f32 {
        self.lightmap_scale
    }

    /// Set the lightmap overbright scale applied to sampled lightmap
    /// texels of lightmapped chunks. Non-finite values reset to the
    /// default; finite values clamp to `0.0..=16.0`. Chunks without a
    /// usable lightmap are unaffected (white light term, no scaling).
    pub fn set_lightmap_scale(&mut self, scale: f32) {
        self.lightmap_scale = sanitize_lightmap_scale(scale);
    }

    /// Current lightmap colour-curve mode (see [`LightingMode`]).
    pub fn lighting_mode(&self) -> LightingMode {
        self.lighting_mode
    }

    /// Set the lightmap colour-curve mode for subsequent renders.
    /// Uniform-only change: no texture/page re-upload is triggered.
    pub fn set_lighting_mode(&mut self, mode: LightingMode) {
        self.lighting_mode = mode;
    }

    /// Enable/disable HDR auto-exposure adaptation (P22). Disabled by
    /// default for deterministic fixed-exposure headless screenshots and
    /// tests; when enabled, frames with a `RenderScene::tonemap` descriptor
    /// meter the HDR target with a GPU histogram and adapt exposure over
    /// time using `percent_target`, `min_log_lum`, `max_log_lum` and `rate`.
    pub fn set_auto_exposure(&mut self, enabled: bool) {
        self.auto_exposure = enabled;
        if !enabled {
            self.post.reset_exposure_state();
        }
    }

    /// Whether HDR auto-exposure adaptation is enabled.
    pub fn auto_exposure_enabled(&self) -> bool {
        self.auto_exposure
    }

    /// Feed a frame delta (seconds) to the auto-exposure controller. The
    /// fixed-exposure path ignores it. Non-finite/non-positive values hold
    /// the exposure unchanged.
    pub fn set_frame_dt(&mut self, dt: f32) {
        self.frame_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    }

    /// Current exposure: the fixed exposure, or the adapted controller
    /// exposure to be used for the next frame while auto-exposure is live.
    pub fn current_exposure(&self) -> f32 {
        self.post.effective_exposure()
    }

    /// Last metered 32-bucket log2-luminance histogram (GPU probe; `None`
    /// until a metered frame completes).
    pub fn last_luminance_histogram(&self) -> Option<[u32; HISTOGRAM_BUCKETS]> {
        self.post.last_histogram()
    }

    /// Last auto-exposure goal computed from the GPU histogram.
    pub fn last_auto_exposure_goal(&self) -> Option<f32> {
        self.post.last_goal_exposure()
    }

    /// Number of colour-correction LUT texture uploads performed.
    pub fn lut_upload_count(&self) -> u64 {
        self.post.lut_upload_count()
    }

    /// Upload-cache counters (see [`CacheStats`]).
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats
    }

    /// Skinned-pass counters from the last prepared frame.
    pub fn skinned_stats(&self) -> skinned::SkinnedStats {
        self.skinned.stats()
    }

    /// Number of scene textures/pages uploaded to the GPU so far.
    pub fn uploads(&self) -> u64 {
        self.cache.stats.uploads
    }

    /// Number of scene-signature changes that rebuilt the upload cache.
    pub fn cache_rebuilds(&self) -> u64 {
        self.cache.stats.cache_rebuilds
    }

    /// Number of times per-chunk GPU geometry was (re)built.
    pub fn geometry_rebuilds(&self) -> u64 {
        self.cache.stats.geometry_rebuilds
    }

    /// Number of GPU geometry buffers created (vertex + index per
    /// drawable chunk per rebuild; see [`CacheStats`]).
    pub fn geometry_uploads(&self) -> u64 {
        self.cache.stats.geometry_uploads
    }

    /// Draw counters from the last submitted frame (see [`FrameStats`]).
    pub fn frame_stats(&self) -> FrameStats {
        self.last_frame_stats
    }

    /// Number of dynamic model instances submitted in the last frame.
    pub fn dynamic_instance_count(&self) -> usize {
        self.dynamic.instance_count()
    }

    /// Number of dynamic model draw batches submitted in the last frame.
    pub fn dynamic_batch_count(&self) -> usize {
        self.dynamic.batch_count()
    }
    /// Rebuild the upload cache (textures, pages, bind groups and
    /// per-chunk geometry) iff `scene`'s signature changed.
    fn ensure_scene_cache(&mut self, scene: &RenderScene) {
        if let Some(epoch) = self.scene_epoch
            && self.validated_epoch == Some(epoch)
            && self.cache.signature.is_some()
            && self.cache.lightmap_revision == Some(scene.lightmap_revision)
        {
            return;
        }
        let device = self.device.clone();
        let queue = self.queue.clone();
        // Pipelines (and thus this layout) are built once per target
        // format in the constructor; this is a cache lookup + handle
        // clone, never a per-frame rebuild.
        let layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .texture_bind_group_layout
            .clone();
        let water_layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .water_texture_bind_group_layout
            .clone();
        let sky_layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .sky_bind_group_layout
            .clone();
        let sampler = self.sampler.clone();
        let lightmap_sampler = self.lightmap_sampler.clone();
        self.cache.ensure(
            scene,
            &device,
            &queue,
            &layout,
            &water_layout,
            &sky_layout,
            &sampler,
            &lightmap_sampler,
        );
        if self.scene_epoch.is_some() {
            self.validated_epoch = self.scene_epoch;
        }
    }

    /// Render `scene` at `width`x`height` and return tightly packed RGBA8.
    pub fn render_rgba(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_particles(
            scene,
            camera,
            width,
            height,
            &particles::ParticleFrame::default(),
        )
    }

    /// Render `scene` plus dynamic sprite-card/particle instances at
    /// `width`x`height` and return tightly packed RGBA8.
    pub fn render_rgba_with_particles(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_particles_and_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            &DynamicModelFrame::default(),
            None,
            None,
        )
    }

    /// [`Self::render_rgba_with_particles`] with an optional per-chunk
    /// visibility mask (parallel to `scene.chunks`; missing entries are
    /// visible). Hidden chunks are skipped by every pass and the water
    /// scene-copy pass is skipped when no visible water chunk remains.
    pub fn render_rgba_with_particles_culled(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        visible: Option<&[bool]>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_particles_and_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            &DynamicModelFrame::default(),
            visible,
            None,
        )
    }

    /// Render `scene` plus dynamic sprite-card/particle instances and an
    /// optional 2D UI overlay (`engine_ui::DrawList`, composited last) at
    /// `width`x`height` and return tightly packed RGBA8.
    pub fn render_rgba_with_ui(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_scene_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            None,
            ui,
        )
    }

    /// Render `scene` plus dynamic particles and dynamic models (NPCs).
    #[allow(clippy::too_many_arguments)]
    pub fn render_rgba_with_particles_and_models(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_scene_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            model_frame,
            &skinned::SkinnedFrame::default(),
            None,
            None,
        )
    }

    /// Render `scene` plus particles, dynamic skinned models (NPCs and
    /// viewmodels) and an optional 2D UI overlay at `width`x`height` and
    /// return tightly packed RGBA8.
    #[allow(clippy::too_many_arguments)]
    pub fn render_rgba_with_scene(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        skinned_frame: &skinned::SkinnedFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_scene_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            &DynamicModelFrame::default(),
            skinned_frame,
            None,
            ui,
        )
    }

    /// Headless render with a per-chunk visibility mask and optional 2D UI
    /// overlay composited last.
    #[allow(clippy::too_many_arguments)]
    pub fn render_rgba_with_particles_culled_ui(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        visible: Option<&[bool]>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_scene_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            visible,
            ui,
        )
    }

    /// Headless render with dynamic models, optional visibility mask and
    /// optional 2D UI overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn render_rgba_with_particles_and_models_culled_ui(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
        visible: Option<&[bool]>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<Vec<u8>, RenderError> {
        self.render_rgba_with_scene_models_culled_ui(
            scene,
            camera,
            width,
            height,
            particle_frame,
            model_frame,
            &skinned::SkinnedFrame::default(),
            visible,
            ui,
        )
    }

    /// Headless render combining dynamic models, skinned models, optional
    /// visibility mask and optional 2D UI overlay.
    #[allow(clippy::too_many_arguments)]
    pub fn render_rgba_with_scene_models_culled_ui(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
        skinned_frame: &skinned::SkinnedFrame<'_>,
        visible: Option<&[bool]>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<Vec<u8>, RenderError> {
        let (padded_row_bytes, padded_total) = validate_dimensions(
            width,
            height,
            self.max_texture_dimension_2d,
            self.device.limits().max_buffer_size,
        )?;

        let color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-render:ldr-output"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_texture =
            post::make_hdr_texture(&self.device, width, height, "engine-render:hdr-target");
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = make_depth_texture(&self.device, width, height);
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Upload textures/pages/geometry only when the scene signature
        // changed; the cache (and its GPU resources) outlives this call.
        self.ensure_scene_cache(scene);
        // Refresh only the uniform contents; buffer/bind group cached.
        // `sky_enabled` (P18) mirrors whether the cache built a real
        // sky bind group for this scene's resolved faces.
        let sky_enabled = if self.cache.sky_bind_group.is_some() {
            1.0
        } else {
            0.0
        };
        let frame_dt = self.frame_dt;
        let auto_exposure = self.auto_exposure;
        let exposure = self.post.begin_frame(
            &self.device,
            scene.tonemap.as_ref(),
            auto_exposure,
            frame_dt,
        );
        let frame_fog = effective_fog(scene, camera.eye);
        self.uniforms.update(
            &self.queue,
            camera,
            self.lightmap_scale,
            self.lighting_mode,
            frame_fog.as_ref(),
            scene.sun.as_ref(),
            exposure,
            self.started.elapsed().as_secs_f32(),
            sky_enabled,
            self.flashlight.as_ref(),
        );
        self.cache.update_sky3d_params(&self.queue, camera, scene);
        {
            let device = self.device.clone();
            let queue = self.queue.clone();
            self.particles
                .prepare_frame(&device, &queue, particle_frame, camera);
            self.dynamic.prepare_frame(&device, &queue, model_frame);
            self.impact_decals.prepare_frame(&device, &queue, scene);
            self.skinned
                .prepare_frame(&device, &queue, skinned_frame, camera);
        }

        // M7b scene copies exist only for visible water/refract chunks (the
        // headless colour/depth targets are already recreated per call,
        // so the copies simply join them; the bind group is per-call).
        let has_water = scene
            .chunks
            .iter()
            .zip(self.cache.geometry.iter())
            .enumerate()
            .any(|(index, (chunk, buffers))| {
                buffers.is_some() && chunk_visible(visible, index) && chunk_needs_scene_copy(chunk)
            });
        let planar_plane = if has_water {
            water_reflection_plane(scene, &self.cache, camera, visible)
        } else {
            None
        };
        let mut copy_color = None;
        let mut copy_depth = None;
        let mut copy_bind_group = None;
        let mut reflection_color = None;
        let mut reflection_depth = None;
        let mut reflection_color_view = None;
        let mut reflection_depth_view = None;
        let mut reflection_params_buffer = None;
        if has_water {
            let (color, depth) =
                make_scene_copy_textures(&self.device, width, height, post::HDR_COLOR_FORMAT);
            let refl_color = post::make_hdr_texture(
                &self.device,
                width,
                height,
                "engine-render:water-reflection",
            );
            let refl_depth = make_depth_texture(&self.device, width, height);
            let refl_color_view = refl_color.create_view(&wgpu::TextureViewDescriptor::default());
            let refl_depth_view = refl_depth.create_view(&wgpu::TextureViewDescriptor::default());
            let params = ReflectionParams::from_plane(camera, planar_plane);
            let params_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("engine-render:water-reflection-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let layout = self
                .pipelines
                .get(post::HDR_COLOR_FORMAT)
                .expect("HDR scene pipelines are built at construction")
                .water_copy_bind_group_layout
                .clone();
            let bind_group = make_scene_copy_bind_group(
                &self.device,
                &layout,
                &color.create_view(&wgpu::TextureViewDescriptor::default()),
                &depth.create_view(&wgpu::TextureViewDescriptor::default()),
                &self.lightmap_sampler,
                &refl_color_view,
                &params_buffer,
            );
            copy_color = Some(color);
            copy_depth = Some(depth);
            copy_bind_group = Some(bind_group);
            reflection_color = Some(refl_color);
            reflection_depth = Some(refl_depth);
            reflection_color_view = Some(refl_color_view);
            reflection_depth_view = Some(refl_depth_view);
            reflection_params_buffer = Some(params_buffer);
        }
        let _ = &reflection_params_buffer;
        if let Some(plane_z) = planar_plane {
            self.reflection_uniforms.update_reflection(
                &self.queue,
                camera,
                plane_z,
                self.lightmap_scale,
                self.lighting_mode,
                frame_fog.as_ref(),
                scene.sun.as_ref(),
                exposure,
                self.started.elapsed().as_secs_f32(),
                sky_enabled,
                self.flashlight.as_ref(),
            );
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine-render:encoder"),
            });

        {
            let scene_copy = match (&copy_color, &copy_depth, &copy_bind_group) {
                (Some(color), Some(depth), Some(bind_group)) => Some(SceneCopyTargets {
                    color,
                    depth,
                    bind_group,
                }),
                _ => None,
            };
            let reflection = match (planar_plane, &reflection_color_view, &reflection_depth_view) {
                (Some(_), Some(color_view), Some(depth_view)) => Some(ReflectionTargets {
                    color_view,
                    depth_view,
                    uniforms: &self.reflection_uniforms,
                }),
                _ => None,
            };
            let built_pipelines = self
                .pipelines
                .get(post::HDR_COLOR_FORMAT)
                .expect("HDR scene pipelines are built at construction");
            self.last_frame_stats = encode_scene(
                &mut encoder,
                scene,
                camera,
                &self.uniforms,
                built_pipelines,
                &self.cache,
                &self.particles,
                &self.dynamic,
                &self.impact_decals,
                &self.skinned,
                &hdr_texture,
                &hdr_view,
                &depth_texture,
                &depth_view,
                scene_copy,
                reflection,
                visible,
            );
        }
        let meter = self.post.meter_this_frame();
        let histogram_readback = self.post.encode_frame(
            &self.device,
            &self.queue,
            &mut encoder,
            post::PostFrame {
                scene,
                hdr_view: &hdr_view,
                output_view: &color_view,
                width,
                height,
                exposure,
                meter,
            },
        );
        if let Some(draw_list) = ui {
            self.ui.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &color_view,
                width,
                height,
                draw_list,
            );
        }
        let _keep_reflection_textures = (
            &reflection_color,
            &reflection_depth,
            &reflection_params_buffer,
        );

        let readback_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:readback"),
            size: padded_total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row_bytes),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        let _submission_index = self.queue.submit(std::iter::once(encoder.finish()));

        // wgpu 31 readback is callback-based: `map_async` takes a
        // `FnOnce(Result<…, BufferAsyncError>)`, and `Device::poll` drives
        // the callback. Wait for the submission first, then keep polling
        // briefly in case the map callback lands on a later poll.
        let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::Readback(format!("poll failed: {e:?}")))?;

        let deadline = Instant::now() + Duration::from_secs(10);
        let map_result = loop {
            match receiver.recv_timeout(Duration::from_millis(10)) {
                Ok(result) => break result,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if Instant::now() >= deadline {
                        return Err(RenderError::Readback(
                            "timed out waiting for buffer map".to_string(),
                        ));
                    }
                    let _ = self.device.poll(wgpu::PollType::Poll);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(RenderError::Readback(
                        "map callback was dropped".to_string(),
                    ));
                }
            }
        };
        map_result.map_err(|e| RenderError::Readback(format!("map failed: {e:?}")))?;

        let unpadded_row_bytes = width as usize * 4;
        let mut output = Vec::with_capacity(unpadded_row_bytes * height as usize);
        {
            let data = readback_buffer
                .slice(..)
                .get_mapped_range()
                .map_err(|e| RenderError::Readback(format!("mapped range failed: {e:?}")))?;
            for row in 0..height as usize {
                let row_start = row * padded_row_bytes as usize;
                output.extend_from_slice(&data[row_start..row_start + unpadded_row_bytes]);
            }
        }
        readback_buffer.unmap();
        if let Some(buffer) = histogram_readback {
            self.post.finish_histogram_blocking(
                &self.device,
                buffer,
                frame_dt,
                scene.tonemap.as_ref(),
            );
        }

        Ok(output)
    }

    /// Headless offscreen frame-time benchmark (M8): renders `frames`
    /// frames at `width`x`height` without readback, waiting for the GPU
    /// after each submission so the measured wall time approximates the
    /// frame time on this machine. Returns percentiles plus the last
    /// frame's [`FrameStats`]. `visible` is the optional per-chunk mask.
    #[allow(clippy::too_many_arguments)]
    pub fn benchmark_frames(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        width: u32,
        height: u32,
        particle_frame: &particles::ParticleFrame<'_>,
        visible: Option<&[bool]>,
        frames: u32,
    ) -> Result<BenchStats, RenderError> {
        let frames = frames.max(1);
        let _ = validate_dimensions(
            width,
            height,
            self.max_texture_dimension_2d,
            self.device.limits().max_buffer_size,
        )?;
        let color_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("engine-render:bench-target"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_texture =
            post::make_hdr_texture(&self.device, width, height, "engine-render:hdr-target");
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let depth_texture = make_depth_texture(&self.device, width, height);
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        self.ensure_scene_cache(scene);
        let has_water = scene
            .chunks
            .iter()
            .zip(self.cache.geometry.iter())
            .enumerate()
            .any(|(index, (chunk, buffers))| {
                buffers.is_some() && chunk_visible(visible, index) && chunk_needs_scene_copy(chunk)
            });
        let planar_plane = if has_water {
            water_reflection_plane(scene, &self.cache, camera, visible)
        } else {
            None
        };
        let mut copy_color = None;
        let mut copy_depth = None;
        let mut copy_bind_group = None;
        let mut reflection_color = None;
        let mut reflection_depth = None;
        let mut reflection_color_view = None;
        let mut reflection_depth_view = None;
        if has_water {
            let (color, depth) =
                make_scene_copy_textures(&self.device, width, height, post::HDR_COLOR_FORMAT);
            let refl_color = post::make_hdr_texture(
                &self.device,
                width,
                height,
                "engine-render:water-reflection",
            );
            let refl_depth = make_depth_texture(&self.device, width, height);
            let refl_color_view = refl_color.create_view(&wgpu::TextureViewDescriptor::default());
            let refl_depth_view = refl_depth.create_view(&wgpu::TextureViewDescriptor::default());
            let params = ReflectionParams::from_plane(camera, planar_plane);
            let params_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("engine-render:water-reflection-params"),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            let layout = self
                .pipelines
                .get(post::HDR_COLOR_FORMAT)
                .expect("HDR scene pipelines are built at construction")
                .water_copy_bind_group_layout
                .clone();
            let bind_group = make_scene_copy_bind_group(
                &self.device,
                &layout,
                &color.create_view(&wgpu::TextureViewDescriptor::default()),
                &depth.create_view(&wgpu::TextureViewDescriptor::default()),
                &self.lightmap_sampler,
                &refl_color_view,
                &params_buffer,
            );
            copy_color = Some(color);
            copy_depth = Some(depth);
            copy_bind_group = Some(bind_group);
            reflection_color = Some(refl_color);
            reflection_depth = Some(refl_depth);
            reflection_color_view = Some(refl_color_view);
            reflection_depth_view = Some(refl_depth_view);
        }
        let _keep_reflection = (&reflection_color, &reflection_depth);
        let frame_fog = effective_fog(scene, camera.eye);

        // 1x1 fence readback: forces GPU completion each frame so the
        // measured wall time is a real frame time, not just submit cost.
        let fence_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("engine-render:bench-fence"),
            size: 256,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut times = Vec::with_capacity(frames as usize);
        let mut last_stats = FrameStats::default();
        for _ in 0..frames {
            let start = Instant::now();
            let sky_enabled = if self.cache.sky_bind_group.is_some() {
                1.0
            } else {
                0.0
            };
            let frame_dt = self.frame_dt;
            let auto_exposure = self.auto_exposure;
            let exposure = self.post.begin_frame(
                &self.device,
                scene.tonemap.as_ref(),
                auto_exposure,
                frame_dt,
            );
            self.uniforms.update(
                &self.queue,
                camera,
                self.lightmap_scale,
                self.lighting_mode,
                frame_fog.as_ref(),
                scene.sun.as_ref(),
                exposure,
                self.started.elapsed().as_secs_f32(),
                sky_enabled,
                self.flashlight.as_ref(),
            );
            self.cache.update_sky3d_params(&self.queue, camera, scene);
            if let Some(plane_z) = planar_plane {
                self.reflection_uniforms.update_reflection(
                    &self.queue,
                    camera,
                    plane_z,
                    self.lightmap_scale,
                    self.lighting_mode,
                    frame_fog.as_ref(),
                    scene.sun.as_ref(),
                    exposure,
                    self.started.elapsed().as_secs_f32(),
                    sky_enabled,
                    self.flashlight.as_ref(),
                );
            }
            {
                let device = self.device.clone();
                let queue = self.queue.clone();
                self.particles
                    .prepare_frame(&device, &queue, particle_frame, camera);
                self.dynamic
                    .prepare_frame(&device, &queue, &DynamicModelFrame::default());
                self.impact_decals.prepare_frame(&device, &queue, scene);
                self.skinned.prepare_frame(
                    &device,
                    &queue,
                    &skinned::SkinnedFrame::default(),
                    camera,
                );
            }
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("engine-render:bench-encoder"),
                });
            let scene_copy = match (&copy_color, &copy_depth, &copy_bind_group) {
                (Some(color), Some(depth), Some(bind_group)) if has_water => {
                    Some(SceneCopyTargets {
                        color,
                        depth,
                        bind_group,
                    })
                }
                _ => None,
            };
            let reflection = match (planar_plane, &reflection_color_view, &reflection_depth_view) {
                (Some(_), Some(color_view), Some(depth_view)) => Some(ReflectionTargets {
                    color_view,
                    depth_view,
                    uniforms: &self.reflection_uniforms,
                }),
                _ => None,
            };
            {
                let built_pipelines = self
                    .pipelines
                    .get(post::HDR_COLOR_FORMAT)
                    .expect("HDR scene pipelines are built at construction");
                last_stats = encode_scene(
                    &mut encoder,
                    scene,
                    camera,
                    &self.uniforms,
                    built_pipelines,
                    &self.cache,
                    &self.particles,
                    &self.dynamic,
                    &self.impact_decals,
                    &self.skinned,
                    &hdr_texture,
                    &hdr_view,
                    &depth_texture,
                    &depth_view,
                    scene_copy,
                    reflection,
                    visible,
                );
            }
            let meter = self.post.meter_this_frame();
            let histogram_readback = self.post.encode_frame(
                &self.device,
                &self.queue,
                &mut encoder,
                post::PostFrame {
                    scene,
                    hdr_view: &hdr_view,
                    output_view: &color_view,
                    width,
                    height,
                    exposure,
                    meter,
                },
            );
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &color_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &fence_buffer,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            let _submission_index = self.queue.submit(std::iter::once(encoder.finish()));
            if let Some(buffer) = histogram_readback {
                self.post.finish_histogram_blocking(
                    &self.device,
                    buffer,
                    frame_dt,
                    scene.tonemap.as_ref(),
                );
            }
            let (sender, receiver) = mpsc::channel::<Result<(), wgpu::BufferAsyncError>>();
            fence_buffer
                .slice(0..4)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| RenderError::Readback(format!("benchmark poll failed: {e:?}")))?;
            let deadline = Instant::now() + Duration::from_secs(10);
            let map_result = loop {
                match receiver.recv_timeout(Duration::from_millis(10)) {
                    Ok(result) => break result,
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if Instant::now() >= deadline {
                            return Err(RenderError::Readback(
                                "benchmark timed out waiting for GPU fence".to_string(),
                            ));
                        }
                        let _ = self.device.poll(wgpu::PollType::Poll);
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(RenderError::Readback(
                            "benchmark fence callback dropped".to_string(),
                        ));
                    }
                }
            };
            map_result
                .map_err(|e| RenderError::Readback(format!("benchmark fence map failed: {e:?}")))?;
            fence_buffer.unmap();
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        self.last_frame_stats = last_stats;
        times.sort_by(f64::total_cmp);
        let sum: f64 = times.iter().sum();
        let percentile = |p: f64| -> f64 {
            if times.is_empty() {
                0.0
            } else {
                let index = ((times.len() - 1) as f64 * p).round() as usize;
                times[index.min(times.len() - 1)]
            }
        };
        Ok(BenchStats {
            frames,
            avg_ms: sum / times.len() as f64,
            min_ms: times.first().copied().unwrap_or(0.0),
            max_ms: times.last().copied().unwrap_or(0.0),
            p50_ms: percentile(0.50),
            p95_ms: percentile(0.95),
            frame_stats: last_stats,
        })
    }
}

/// Windowed renderer: presents the same flat/textured pipelines to a
/// winit window surface, with no readback. `app` owns the event loop;
/// this type owns the instance, surface, device and queue.
pub struct WindowRenderer {
    // Held so the instance (and its backends) outlives the device/surface.
    #[allow(dead_code)]
    instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Pipelines built once for the HDR scene target format; never rebuilt per frame.
    pipelines: PipelineCache,
    /// Camera uniform buffer + bind group, created once; contents are
    /// refreshed per frame via `queue.write_buffer`.
    uniforms: UniformCache,
    /// Mirrored-camera uniform for the planar water reflection prepass.
    reflection_uniforms: UniformCache,
    sampler: wgpu::Sampler,
    lightmap_sampler: wgpu::Sampler,
    cache: SceneCache,
    /// Dynamic particle / sprite-card pass state.
    particles: particles::ParticleRenderer,
    /// Dynamic skinned-model pass state (NPCs + viewmodels).
    skinned: skinned::SkinnedRenderer,
    /// 2D UI overlay pass (optional per frame, see `render_with_ui`).
    ui: engine_ui::UiRenderer,
    /// Dynamic model pass (NPCs / movable meshes).
    dynamic: dynamic::DynamicModelRenderer,
    /// Runtime impact decal pass (bullet holes / scorch marks).
    impact_decals: impact_decals::ImpactDecalRenderer,
    /// HDR post-processing state (bloom, auto-exposure histogram, 3D LUT).
    post: post::PostProcessor,
    /// Opt-in auto-exposure adaptation (the app enables it for live maps
    /// without an explicit exposure override).
    auto_exposure: bool,
    /// Frame delta fed to the auto-exposure controller (seconds).
    frame_dt: f32,
    lightmap_scale: f32,
    lighting_mode: LightingMode,
    config: wgpu::SurfaceConfiguration,
    depth_texture: Option<wgpu::Texture>,
    /// Linear HDR scene target at the current surface size.
    hdr_texture: Option<wgpu::Texture>,
    hdr_view: Option<wgpu::TextureView>,
    /// M7b water scene copies at the current surface size (created on
    /// first water frame and on resize; `None` otherwise).
    scene_color_texture: Option<wgpu::Texture>,
    scene_depth_texture: Option<wgpu::Texture>,
    scene_copy_bind_group: Option<wgpu::BindGroup>,
    /// Planar water-reflection colour/depth targets and their per-frame
    /// parameter buffer at the current surface size.
    reflection_color_texture: Option<wgpu::Texture>,
    reflection_depth_texture: Option<wgpu::Texture>,
    reflection_params_buffer: Option<wgpu::Buffer>,
    /// Construction instant for the water ripple `water_time` uniform.
    started: Instant,
    /// Optional caller-supplied static-scene epoch. When `scene_epoch` is
    /// `Some(e)` and `validated_epoch == Some(e)` with a built cache, the
    /// renderer skips the per-frame scene-signature scan entirely (the
    /// app's scene is immutable after load; bump the epoch if it changes).
    scene_epoch: Option<u64>,
    validated_epoch: Option<u64>,
    /// Draw counters from the last submitted frame.
    last_frame_stats: FrameStats,
    /// Player HEV flashlight spot for the next frame (uniform-only).
    flashlight: Option<FlashlightDesc>,
}

impl WindowRenderer {
    /// Create a surface renderer for `window`.
    ///
    /// The initial swap-chain size comes from `window.inner_size()`
    /// (clamped to at least 1x1); call [`Self::resize`] on every winit
    /// `Resized` event afterwards.
    pub fn new(window: std::sync::Arc<winit::window::Window>) -> Result<Self, RenderError> {
        let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
        instance_desc.backends = wgpu::Backends::all().with_env();
        let instance = wgpu::Instance::new(instance_desc);

        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| RenderError::Surface(format!("create_surface failed: {e}")))?;

        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let adapter_options = wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::default(),
            force_fallback_adapter: false,
            compatible_surface: Some(&surface),
            apply_limit_buckets: false,
        };
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options))
            .map_err(|_| RenderError::NoAdapter)?;

        let caps = surface.get_capabilities(&adapter);
        // Prefer an sRGB format (wgpu 31: `has_srgb_suffix()`); fall back
        // to the surface's first choice.
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.has_srgb_suffix())
            .or_else(|| caps.formats.first().copied())
            .ok_or_else(|| {
                RenderError::Surface(
                    "surface reports no supported formats for this adapter".to_string(),
                )
            })?;
        // Fifo (vsync) is the only guaranteed present mode; use it when
        // the surface offers it.
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            *caps.present_modes.first().ok_or_else(|| {
                RenderError::Surface(
                    "surface reports no supported present modes for this adapter".to_string(),
                )
            })?
        };
        let alpha_mode = caps
            .alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto);

        let config = wgpu::SurfaceConfiguration {
            // COPY_SRC so the M7b water pass can copy the presented
            // target into the scene-colour copy (`encode_scene` only
            // issues that copy when the scene has water).
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("engine-render windowed"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        }))
        .map_err(|e| RenderError::Device(format!("{e:?}")))?;

        surface.configure(&device, &config);

        // Scene pipelines render linear HDR into `Rgba16Float`; the final
        // post pass writes the surface format and UI composites over it.
        let mut pipelines = PipelineCache::default();
        let built = pipelines.get_or_build(&device, post::HDR_COLOR_FORMAT);
        let uniform_layout = built.bind_group_layout.clone();
        let sky3d_params_layout = built.sky3d.params_layout.clone();
        let uniforms = UniformCache::new(&device, &uniform_layout);
        let reflection_uniforms = UniformCache::new(&device, &uniform_layout);
        let sampler = make_sampler(&device);
        let lightmap_sampler = make_lightmap_sampler(&device);
        let cache = SceneCache::new(&device, &queue, &sky3d_params_layout);
        let particles =
            particles::ParticleRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let skinned =
            skinned::SkinnedRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let ui = engine_ui::UiRenderer::new(&device, &queue, format);
        let dynamic =
            dynamic::DynamicModelRenderer::new(&device, post::HDR_COLOR_FORMAT, &uniform_layout);
        let impact_decals = impact_decals::ImpactDecalRenderer::new(
            &device,
            &queue,
            post::HDR_COLOR_FORMAT,
            &uniform_layout,
        );
        let post = post::PostProcessor::new(&device, &queue, format);
        let depth_texture = make_depth_texture(&device, width, height);
        let hdr_texture =
            post::make_hdr_texture(&device, width, height, "engine-render:hdr-target");
        let hdr_view = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(Self {
            instance,
            surface,
            device,
            queue,
            pipelines,
            uniforms,
            reflection_uniforms,
            sampler,
            lightmap_sampler,
            cache,
            particles,
            skinned,
            ui,
            dynamic,
            impact_decals,
            post,
            auto_exposure: false,
            frame_dt: 1.0 / 60.0,
            lightmap_scale: DEFAULT_LIGHTMAP_SCALE,
            lighting_mode: DEFAULT_LIGHTING_MODE,
            config,
            depth_texture: Some(depth_texture),
            hdr_texture: Some(hdr_texture),
            hdr_view: Some(hdr_view),
            scene_color_texture: None,
            scene_depth_texture: None,
            scene_copy_bind_group: None,
            reflection_color_texture: None,
            reflection_depth_texture: None,
            reflection_params_buffer: None,
            started: Instant::now(),
            scene_epoch: None,
            validated_epoch: None,
            last_frame_stats: FrameStats::default(),
            flashlight: None,
        })
    }

    /// Set the player HEV flashlight spot for subsequent frames (`None`
    /// disables it). Uniform-only: toggling never rebuilds scene caches.
    pub fn set_flashlight(&mut self, flashlight: Option<FlashlightDesc>) {
        self.flashlight = flashlight;
    }

    /// Current player HEV flashlight parameters for the next frame.
    pub fn flashlight(&self) -> Option<FlashlightDesc> {
        self.flashlight
    }

    /// Declare the caller's static scene epoch. When set, repeated
    /// renders with the same epoch skip the scene-signature rebuild
    /// check (the scene must not change without bumping the epoch; pass
    /// `None` to restore the always-verify behavior).
    pub fn set_scene_epoch(&mut self, epoch: Option<u64>) {
        if self.scene_epoch != epoch {
            self.scene_epoch = epoch;
            self.validated_epoch = None;
        }
    }

    /// Human-readable swap-chain present mode (vsync verification).
    pub fn present_mode_label(&self) -> &'static str {
        match self.config.present_mode {
            wgpu::PresentMode::Fifo => "fifo (vsync)",
            wgpu::PresentMode::FifoRelaxed => "fifo-relaxed (vsync)",
            wgpu::PresentMode::Immediate => "immediate (no vsync)",
            wgpu::PresentMode::Mailbox => "mailbox",
            wgpu::PresentMode::AutoVsync => "auto-vsync",
            wgpu::PresentMode::AutoNoVsync => "auto-novsync",
        }
    }

    /// Draw counters from the last submitted frame (see [`FrameStats`]).
    pub fn frame_stats(&self) -> FrameStats {
        self.last_frame_stats
    }

    /// Current lightmap overbright scale (see [`DEFAULT_LIGHTMAP_SCALE`]).
    pub fn lightmap_scale(&self) -> f32 {
        self.lightmap_scale
    }

    /// Set the lightmap overbright scale; see [`Renderer::set_lightmap_scale`].
    pub fn set_lightmap_scale(&mut self, scale: f32) {
        self.lightmap_scale = sanitize_lightmap_scale(scale);
    }

    /// Current lightmap colour-curve mode (see [`LightingMode`]).
    pub fn lighting_mode(&self) -> LightingMode {
        self.lighting_mode
    }

    /// Set the lightmap colour-curve mode; see [`Renderer::set_lighting_mode`].
    pub fn set_lighting_mode(&mut self, mode: LightingMode) {
        self.lighting_mode = mode;
    }

    /// Enable/disable HDR auto-exposure adaptation (see
    /// [`Renderer::set_auto_exposure`]).
    pub fn set_auto_exposure(&mut self, enabled: bool) {
        self.auto_exposure = enabled;
        if !enabled {
            self.post.reset_exposure_state();
        }
    }

    /// Whether HDR auto-exposure adaptation is enabled.
    pub fn auto_exposure_enabled(&self) -> bool {
        self.auto_exposure
    }

    /// Feed a frame delta (seconds) to the auto-exposure controller.
    pub fn set_frame_dt(&mut self, dt: f32) {
        self.frame_dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    }

    /// Current exposure: the fixed exposure, or the adapted controller
    /// exposure to be used for the next frame while auto-exposure is live.
    pub fn current_exposure(&self) -> f32 {
        self.post.effective_exposure()
    }

    /// Last metered 32-bucket log2-luminance histogram (`None` until a
    /// metered frame completes).
    pub fn last_luminance_histogram(&self) -> Option<[u32; HISTOGRAM_BUCKETS]> {
        self.post.last_histogram()
    }

    /// Last auto-exposure goal computed from the GPU histogram.
    pub fn last_auto_exposure_goal(&self) -> Option<f32> {
        self.post.last_goal_exposure()
    }

    /// Number of colour-correction LUT texture uploads performed.
    pub fn lut_upload_count(&self) -> u64 {
        self.post.lut_upload_count()
    }

    /// Upload-cache counters (see [`CacheStats`]).
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats
    }

    /// Skinned-pass counters from the last prepared frame.
    pub fn skinned_stats(&self) -> skinned::SkinnedStats {
        self.skinned.stats()
    }

    /// Number of scene textures/pages uploaded to the GPU so far.
    pub fn uploads(&self) -> u64 {
        self.cache.stats.uploads
    }

    /// Number of scene-signature changes that rebuilt the upload cache.
    pub fn cache_rebuilds(&self) -> u64 {
        self.cache.stats.cache_rebuilds
    }

    /// Number of times per-chunk GPU geometry was (re)built.
    pub fn geometry_rebuilds(&self) -> u64 {
        self.cache.stats.geometry_rebuilds
    }

    /// Number of GPU geometry buffers created (vertex + index per
    /// drawable chunk per rebuild; see [`CacheStats`]).
    pub fn geometry_uploads(&self) -> u64 {
        self.cache.stats.geometry_uploads
    }

    /// Rebuild the upload cache (textures, pages, bind groups and
    /// per-chunk geometry) iff `scene`'s signature changed.
    fn ensure_scene_cache(&mut self, scene: &RenderScene) {
        // Fast path for the app's immutable scene: once a scene epoch
        // has been validated, skip the O(chunks + verts) signature scan
        // on every frame. `set_scene_epoch` resets validation on change.
        if let Some(epoch) = self.scene_epoch
            && self.validated_epoch == Some(epoch)
            && self.cache.signature.is_some()
            && self.cache.lightmap_revision == Some(scene.lightmap_revision)
        {
            return;
        }
        let device = self.device.clone();
        let queue = self.queue.clone();
        // Pipelines (and thus this layout) are built once per target
        // format in the constructor; this is a cache lookup + handle
        // clone, never a per-frame rebuild.
        let layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .texture_bind_group_layout
            .clone();
        let water_layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .water_texture_bind_group_layout
            .clone();
        let sky_layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .sky_bind_group_layout
            .clone();
        let sampler = self.sampler.clone();
        let lightmap_sampler = self.lightmap_sampler.clone();
        self.cache.ensure(
            scene,
            &device,
            &queue,
            &layout,
            &water_layout,
            &sky_layout,
            &sampler,
            &lightmap_sampler,
        );
        if self.scene_epoch.is_some() {
            self.validated_epoch = self.scene_epoch;
        }
    }

    /// Current swap-chain size `(width, height)`.
    pub fn size(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Reconfigure the surface (and recreate the depth texture) for a new
    /// window size. Zero-sized requests (e.g. a minimised window) are
    /// ignored.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        if width == self.config.width
            && height == self.config.height
            && self.depth_texture.is_some()
        {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.depth_texture = Some(make_depth_texture(&self.device, width, height));
        self.ensure_hdr_target();
        // Scene copies are size-keyed too; recreate them lazily on the
        // next water frame (`ensure_scene_copy_targets`).
        self.scene_color_texture = None;
        self.scene_depth_texture = None;
        self.scene_copy_bind_group = None;
        self.reflection_color_texture = None;
        self.reflection_depth_texture = None;
        self.reflection_params_buffer = None;
    }

    /// Create the M7b scene-colour/depth copies and planar-reflection
    /// targets (plus their bind group) at the current surface size if
    /// they are stale. Called only for water/refract scenes, so non-water
    /// frames never allocate them.
    fn ensure_scene_copy_targets(&mut self) {
        let width = self.config.width.max(1);
        let height = self.config.height.max(1);
        let stale = match (
            &self.scene_color_texture,
            &self.scene_depth_texture,
            &self.reflection_color_texture,
            &self.reflection_depth_texture,
        ) {
            (Some(color), Some(depth), Some(refl_color), Some(refl_depth)) => {
                let (cs, ds) = (color.size(), depth.size());
                let (rs, rds) = (refl_color.size(), refl_depth.size());
                cs.width != width
                    || cs.height != height
                    || ds.width != width
                    || ds.height != height
                    || rs.width != width
                    || rs.height != height
                    || rds.width != width
                    || rds.height != height
                    || self.scene_copy_bind_group.is_none()
                    || self.reflection_params_buffer.is_none()
            }
            _ => true,
        };
        if !stale {
            return;
        }
        let (color, depth) =
            make_scene_copy_textures(&self.device, width, height, post::HDR_COLOR_FORMAT);
        let refl_color = post::make_hdr_texture(
            &self.device,
            width,
            height,
            "engine-render:water-reflection",
        );
        let refl_depth = make_depth_texture(&self.device, width, height);
        let refl_color_view = refl_color.create_view(&wgpu::TextureViewDescriptor::default());
        let params = ReflectionParams::from_plane(
            &Camera {
                eye: glam::Vec3::ZERO,
                forward: glam::Vec3::X,
                up: glam::Vec3::Z,
                fov_y_deg: 60.0,
                aspect: 1.0,
                znear: 0.1,
                zfar: 1000.0,
            },
            None,
        );
        let params_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("engine-render:water-reflection-params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });
        let layout = self
            .pipelines
            .get(post::HDR_COLOR_FORMAT)
            .expect("HDR scene pipelines are built at construction")
            .water_copy_bind_group_layout
            .clone();
        let bind_group = make_scene_copy_bind_group(
            &self.device,
            &layout,
            &color.create_view(&wgpu::TextureViewDescriptor::default()),
            &depth.create_view(&wgpu::TextureViewDescriptor::default()),
            &self.lightmap_sampler,
            &refl_color_view,
            &params_buffer,
        );
        self.scene_color_texture = Some(color);
        self.scene_depth_texture = Some(depth);
        self.scene_copy_bind_group = Some(bind_group);
        self.reflection_color_texture = Some(refl_color);
        self.reflection_depth_texture = Some(refl_depth);
        self.reflection_params_buffer = Some(params_buffer);
    }

    fn ensure_depth_texture(&mut self) {
        let stale = match &self.depth_texture {
            Some(tex) => {
                let s = tex.size();
                s.width != self.config.width || s.height != self.config.height
            }
            None => true,
        };
        if stale {
            self.depth_texture = Some(make_depth_texture(
                &self.device,
                self.config.width.max(1),
                self.config.height.max(1),
            ));
        }
    }

    fn ensure_hdr_target(&mut self) {
        let stale = match &self.hdr_texture {
            Some(tex) => {
                let s = tex.size();
                s.width != self.config.width
                    || s.height != self.config.height
                    || self.hdr_view.is_none()
            }
            None => true,
        };
        if stale {
            let tex = post::make_hdr_texture(
                &self.device,
                self.config.width.max(1),
                self.config.height.max(1),
                "engine-render:hdr-target",
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.hdr_texture = Some(tex);
            self.hdr_view = Some(view);
        }
    }

    /// Render `scene` from `camera` into the next surface texture and
    /// present it. Does not read back.
    ///
    /// `Lost`/`Outdated` surfaces are reconfigured once and the acquire
    /// retried once. `Timeout`/`Occluded` (minimised window) skip the
    /// frame and return `Ok(())`.
    pub fn render(&mut self, scene: &RenderScene, camera: &Camera) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            &particles::ParticleFrame::default(),
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            None,
            None,
        )
    }

    /// Render `scene` plus dynamic sprite-card/particle instances into the
    /// next surface texture and present it.
    pub fn render_with_particles(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            None,
            None,
        )
    }

    /// Render `scene` plus particles and an optional 2D UI overlay
    /// (`engine_ui::DrawList`, composited last) into the next surface
    /// texture and present it.
    pub fn render_with_ui(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            ui,
            None,
        )
    }

    /// Render `scene` plus particles, dynamic skinned models (NPCs and
    /// viewmodels) and an optional 2D UI overlay into the next surface
    /// texture and present it.
    pub fn render_with_scene(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        skinned_frame: &skinned::SkinnedFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            &DynamicModelFrame::default(),
            skinned_frame,
            ui,
            None,
        )
    }

    /// Render `scene` plus dynamic particles and dynamic models (NPCs).
    pub fn render_with_particles_and_models(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            model_frame,
            &skinned::SkinnedFrame::default(),
            None,
            None,
        )
    }

    /// [`Self::render_with_particles`] with an optional per-chunk
    /// visibility mask (parallel to `scene.chunks`; missing entries are
    /// visible). Hidden chunks are skipped in every pass and no water
    /// scene-copy is issued when no visible water remains.
    pub fn render_with_particles_culled(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        visible: Option<&[bool]>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            None,
            visible,
        )
    }

    /// Render with both a 2D UI overlay and a per-chunk visibility mask.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_ui_culled(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
        visible: Option<&[bool]>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            &DynamicModelFrame::default(),
            &skinned::SkinnedFrame::default(),
            ui,
            visible,
        )
    }

    /// Render with UI overlay, per-chunk visibility mask and dynamic models.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_ui_culled_models(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
        visible: Option<&[bool]>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            model_frame,
            &skinned::SkinnedFrame::default(),
            ui,
            visible,
        )
    }

    /// Render with UI overlay, per-chunk visibility mask, dynamic models and
    /// animated skinned models (viewmodel/NPCs).
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_scene_ui_culled_models(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
        skinned_frame: &skinned::SkinnedFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
        visible: Option<&[bool]>,
    ) -> Result<(), RenderError> {
        self.render_inner(
            scene,
            camera,
            particle_frame,
            model_frame,
            skinned_frame,
            ui,
            visible,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_inner(
        &mut self,
        scene: &RenderScene,
        camera: &Camera,
        particle_frame: &particles::ParticleFrame<'_>,
        model_frame: &DynamicModelFrame<'_>,
        skinned_frame: &skinned::SkinnedFrame<'_>,
        ui: Option<&engine_ui::DrawList>,
        visible: Option<&[bool]>,
    ) -> Result<(), RenderError> {
        if self.config.width == 0 || self.config.height == 0 {
            return Err(RenderError::InvalidDimensions(format!(
                "{}x{}: surface is not configured with a non-zero size",
                self.config.width, self.config.height
            )));
        }
        self.ensure_depth_texture();
        self.ensure_hdr_target();

        // wgpu 31: `get_current_texture` returns `CurrentSurfaceTexture`,
        // not `Result<SurfaceTexture, SurfaceError>`.
        let (frame, suboptimal) = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return Ok(());
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                // Reconfigure once and retry the acquire once.
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) => (frame, false),
                    wgpu::CurrentSurfaceTexture::Suboptimal(frame) => (frame, true),
                    wgpu::CurrentSurfaceTexture::Timeout
                    | wgpu::CurrentSurfaceTexture::Occluded => return Ok(()),
                    other => {
                        return Err(RenderError::Surface(format!(
                            "surface acquire failed after reconfigure: {other:?}"
                        )));
                    }
                }
            }
            other => {
                return Err(RenderError::Surface(format!(
                    "surface acquire failed: {other:?}"
                )));
            }
        };

        let color_view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_view = self
            .hdr_texture
            .as_ref()
            .ok_or_else(|| {
                RenderError::Surface("HDR target missing after resize handling".to_string())
            })?
            .create_view(&wgpu::TextureViewDescriptor::default());
        // `ensure_depth_texture` above guarantees this exists; a missing
        // texture here is a surface-size mismatch, reported not panicked.
        let depth_texture = self.depth_texture.as_ref().ok_or_else(|| {
            RenderError::Surface("depth texture missing after resize handling".to_string())
        })?;
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Upload textures/pages/geometry only when the scene signature
        // changed; the cache (and its GPU resources) outlives this call.
        self.ensure_scene_cache(scene);
        // Refresh only the uniform contents; buffer/bind group cached.
        let sky_enabled = if self.cache.sky_bind_group.is_some() {
            1.0
        } else {
            0.0
        };
        let frame_dt = self.frame_dt;
        let auto_exposure = self.auto_exposure;
        let exposure = self.post.begin_frame(
            &self.device,
            scene.tonemap.as_ref(),
            auto_exposure,
            frame_dt,
        );
        let frame_fog = effective_fog(scene, camera.eye);
        self.uniforms.update(
            &self.queue,
            camera,
            self.lightmap_scale,
            self.lighting_mode,
            frame_fog.as_ref(),
            scene.sun.as_ref(),
            exposure,
            self.started.elapsed().as_secs_f32(),
            sky_enabled,
            self.flashlight.as_ref(),
        );
        self.cache.update_sky3d_params(&self.queue, camera, scene);

        {
            let device = self.device.clone();
            let queue = self.queue.clone();
            self.particles
                .prepare_frame(&device, &queue, particle_frame, camera);
            self.dynamic.prepare_frame(&device, &queue, model_frame);
            self.impact_decals.prepare_frame(&device, &queue, scene);
            self.skinned
                .prepare_frame(&device, &queue, skinned_frame, camera);
        }

        let has_water = scene
            .chunks
            .iter()
            .zip(self.cache.geometry.iter())
            .enumerate()
            .any(|(index, (chunk, buffers))| {
                buffers.is_some() && chunk_visible(visible, index) && chunk_needs_scene_copy(chunk)
            });
        let planar_plane = if has_water {
            water_reflection_plane(scene, &self.cache, camera, visible)
        } else {
            None
        };
        if has_water {
            self.ensure_scene_copy_targets();
        }
        if has_water && let Some(plane_z) = planar_plane {
            let params = ReflectionParams::from_plane(camera, Some(plane_z));
            if let Some(buffer) = &self.reflection_params_buffer {
                self.queue
                    .write_buffer(buffer, 0, bytemuck::bytes_of(&params));
            }
            self.reflection_uniforms.update_reflection(
                &self.queue,
                camera,
                plane_z,
                self.lightmap_scale,
                self.lighting_mode,
                frame_fog.as_ref(),
                scene.sun.as_ref(),
                exposure,
                self.started.elapsed().as_secs_f32(),
                sky_enabled,
                self.flashlight.as_ref(),
            );
        }
        let reflection_color_view = self
            .reflection_color_texture
            .as_ref()
            .map(|tex| tex.create_view(&wgpu::TextureViewDescriptor::default()));
        let reflection_depth_view = self
            .reflection_depth_texture
            .as_ref()
            .map(|tex| tex.create_view(&wgpu::TextureViewDescriptor::default()));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("engine-render:encoder"),
            });

        {
            let scene_copy = match (
                &self.scene_color_texture,
                &self.scene_depth_texture,
                &self.scene_copy_bind_group,
            ) {
                (Some(color), Some(depth), Some(bind_group)) if has_water => {
                    Some(SceneCopyTargets {
                        color,
                        depth,
                        bind_group,
                    })
                }
                _ => None,
            };
            let reflection = match (planar_plane, &reflection_color_view, &reflection_depth_view) {
                (Some(_), Some(color_view), Some(depth_view)) => Some(ReflectionTargets {
                    color_view,
                    depth_view,
                    uniforms: &self.reflection_uniforms,
                }),
                _ => None,
            };
            let built_pipelines = self
                .pipelines
                .get(post::HDR_COLOR_FORMAT)
                .expect("HDR scene pipelines are built at construction");
            self.last_frame_stats = encode_scene(
                &mut encoder,
                scene,
                camera,
                &self.uniforms,
                built_pipelines,
                &self.cache,
                &self.particles,
                &self.dynamic,
                &self.impact_decals,
                &self.skinned,
                self.hdr_texture.as_ref().expect("HDR target ensured above"),
                &hdr_view,
                self.depth_texture
                    .as_ref()
                    .expect("depth texture ensured above"),
                &depth_view,
                scene_copy,
                reflection,
                visible,
            );
        }
        let width = self.config.width;
        let height = self.config.height;
        let meter = self.post.meter_this_frame();
        let histogram_readback = self.post.encode_frame(
            &self.device,
            &self.queue,
            &mut encoder,
            post::PostFrame {
                scene,
                hdr_view: &hdr_view,
                output_view: &color_view,
                width,
                height,
                exposure,
                meter,
            },
        );
        if let Some(draw_list) = ui {
            self.ui.encode(
                &self.device,
                &self.queue,
                &mut encoder,
                &color_view,
                width,
                height,
                draw_list,
            );
        }

        let _submission_index = self.queue.submit(std::iter::once(encoder.finish()));
        if let Some(buffer) = histogram_readback {
            self.post.submit_histogram_async(&self.device, buffer);
        }
        // wgpu 31: presenting is `Queue::present(SurfaceTexture)`.
        self.queue.present(frame);

        if suboptimal {
            // The texture rendered was slightly off-spec; reconfigure so
            // the next acquire matches the window exactly.
            self.surface.configure(&self.device, &self.config);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::{
        BumpParams, Camera, DetailParams, DynamicLight, DynamicLights, EnvmapParams, FogParams,
        FogVolume, ImpactDecal, LightmapPage, MeshChunk, PhongParams, RefractParams, RenderScene,
        SelfIllumParams, SkyDesc, SunDesc, SurfaceKind, TextureData, TextureLevel, TonemapDesc,
        UnderwaterVolume, WaterParams, detail_mode,
    };
    use glam::Vec3;

    const SIZE: u32 = 64;

    /// GPU-less CI has no adapter: skip (pass) instead of failing.
    ///
    /// GPU tests are **serialized**: creating many wgpu devices in parallel
    /// livelocks on at least one Windows driver (the process spins instead of
    /// progressing). The guard is held for the lifetime of the returned
    /// renderer, so each GPU test runs alone while CPU-only tests stay parallel.
    struct GpuRenderer {
        inner: Renderer,
        _guard: std::sync::MutexGuard<'static, ()>,
    }

    impl std::ops::Deref for GpuRenderer {
        type Target = Renderer;
        fn deref(&self) -> &Renderer {
            &self.inner
        }
    }

    impl std::ops::DerefMut for GpuRenderer {
        fn deref_mut(&mut self) -> &mut Renderer {
            &mut self.inner
        }
    }

    fn try_renderer() -> Option<GpuRenderer> {
        static GPU_LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
        let guard = GPU_LOCK
            .get_or_init(|| std::sync::Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match Renderer::new_headless() {
            Ok(inner) => Some(GpuRenderer {
                inner,
                _guard: guard,
            }),
            Err(RenderError::NoAdapter) => {
                println!("SKIP: no GPU adapter available");
                None
            }
            Err(e) => panic!("renderer creation failed unexpectedly: {e:?}"),
        }
    }

    fn test_camera(forward: Vec3) -> Camera {
        Camera {
            eye: Vec3::ZERO,
            forward,
            up: Vec3::Z,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 1000.0,
        }
    }

    fn camera_looking_plus_x() -> Camera {
        test_camera(Vec3::X)
    }

    /// Triangle in the plane `x = distance`, centred on the +X axis.
    /// `half` scales it so it covers the screen centre (and only the
    /// centre) from a camera at the origin looking down +X.
    fn triangle_at(distance: f32, half: f32, color: [f32; 3]) -> MeshChunk {
        MeshChunk {
            positions: vec![
                [distance, -half, -half * 0.66],
                [distance, half, -half * 0.66],
                [distance, 0.0, half],
            ],
            indices: vec![0, 1, 2],
            color,
            ..Default::default()
        }
    }

    /// Axis-aligned quad in the plane `x = distance`, centred on +X.
    /// Vertex order: 0 = screen bottom-right, 1 = bottom-left,
    /// 2 = top-left, 3 = top-right for [`camera_looking_plus_x`]
    /// (world +Y maps to screen-left, +Z to screen-up). UVs assign
    /// texture row 0 (v = 0/1 texel row) to the top edge and column 0
    /// (u = 0) to world -Y (screen-right): bottom-right (0,1),
    /// bottom-left (1,1), top-left (1,0), top-right (0,0).
    fn quad_at(
        distance: f32,
        half: f32,
        color: [f32; 3],
        uv: Vec<[f32; 2]>,
        texture: Option<u32>,
    ) -> MeshChunk {
        MeshChunk {
            positions: vec![
                [distance, -half, -half],
                [distance, half, -half],
                [distance, half, half],
                [distance, -half, half],
            ],
            uv,
            indices: vec![0, 1, 2, 0, 2, 3],
            color,
            texture,
            ..Default::default()
        }
    }

    fn quad_uvs() -> Vec<[f32; 2]> {
        vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]]
    }

    /// 2x2 texture, rows top-to-bottom as uploaded:
    /// row 0 = red, green; row 1 = blue, white.
    fn texture_2x2() -> TextureData {
        TextureData {
            name: "test-2x2".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                0, 0, 255, 255, 255, 255, 255, 255,
            ],
            mips: Vec::new(),
        }
    }

    /// 1x1 solid-grey base texture.
    fn solid_texture(name: &str, value: u8) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: vec![value, value, value, 255],
            mips: Vec::new(),
        }
    }

    /// RGBM pack of a linear RGB colour (mirror of noclip packRGBM /
    /// `engine-world::lightmap::pack_rgbm`, scale 6.0).
    fn pack_rgbm(linear: [f32; 3]) -> [u8; 4] {
        let sat = |v: f32| {
            if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
        };
        let c = [
            sat(linear[0] / LIGHTMAP_RGBM_SCALE),
            sat(linear[1] / LIGHTMAP_RGBM_SCALE),
            sat(linear[2] / LIGHTMAP_RGBM_SCALE),
        ];
        let max_c = c[0].max(c[1]).max(c[2]).max(1.0e-6);
        let alpha = (max_c * 255.0).ceil().clamp(1.0, 255.0) as u8;
        let mul = f32::from(alpha) / 255.0;
        let byte = |v: f32| (sat(v / mul) * 255.0) as u8;
        [byte(c[0]), byte(c[1]), byte(c[2]), alpha]
    }

    /// 1x1 solid linear-grey lightmap page, RGBM-packed (range 0..6).
    fn solid_lightmap_page(linear: f32) -> LightmapPage {
        let [r, g, b, a] = pack_rgbm([linear, linear, linear]);
        LightmapPage {
            width: 1,
            height: 1,
            rgba8: vec![r, g, b, a],
        }
    }

    /// Unpack an RGBM page texel to linear RGB.
    fn unpack_rgbm(px: [u8; 4]) -> [f32; 3] {
        let a = f32::from(px[3]) / 255.0;
        let s = a * LIGHTMAP_RGBM_SCALE / 255.0;
        [
            f32::from(px[0]) * s,
            f32::from(px[1]) * s,
            f32::from(px[2]) * s,
        ]
    }

    /// 1x1 solid-colour base texture (any alpha).
    fn solid_color_texture(name: &str, rgba: [u8; 4]) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 1,
            height: 1,
            rgba8: rgba.to_vec(),
            mips: Vec::new(),
        }
    }

    /// 2x2 texture with every texel the same colour (any alpha).
    fn solid_color_texture_2x2(name: &str, rgba: [u8; 4]) -> TextureData {
        TextureData {
            name: name.to_string(),
            width: 2,
            height: 2,
            rgba8: rgba.repeat(4).to_vec(),
            mips: Vec::new(),
        }
    }

    /// Textured quad (base texture 0) with a uniform terrain blend:
    /// `blend = Some(w)` fills the per-vertex weights, `None` leaves
    /// them empty (the no-blend producer case).
    fn blended_quad(blend: Option<f32>, texture2: Option<u32>) -> MeshChunk {
        let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.texture2 = texture2;
        chunk.blend = blend.map(|w| vec![w; 4]).unwrap_or_default();
        chunk
    }

    /// Red base (texture 0) + blue texture2 (texture 1) blend scene.
    fn blend_scene(chunk: MeshChunk) -> RenderScene {
        RenderScene {
            chunks: vec![chunk],
            textures: vec![
                solid_color_texture_2x2("test-blend-base", [255, 0, 0, 255]),
                solid_color_texture_2x2("test-blend-second", [0, 0, 255, 255]),
            ],
            ..Default::default()
        }
    }

    fn camera_with(forward: Vec3, up: Vec3) -> Camera {
        Camera {
            eye: Vec3::ZERO,
            forward,
            up,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 1000.0,
        }
    }

    fn fog_params(enabled: bool, color: [f32; 3], start: f32, end: f32) -> FogParams {
        FogParams {
            enabled,
            color,
            start,
            end,
            max_density: 1.0,
        }
    }

    fn sky_with_faces(faces: [Option<u32>; 6]) -> SkyDesc {
        SkyDesc {
            material_base: "test-sky".to_string(),
            faces,
            scale: 0.0,
            camera: [0.0; 3],
            chunks: Vec::new(),
        }
    }

    /// 4x4 labelled texture: TL red, TR green, BL blue, BR white
    /// (2x2 texel blocks per quadrant, rows top-to-bottom).
    fn labelled_texture(name: &str) -> TextureData {
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let blue = [0, 0, 255, 255];
        let white = [255, 255, 255, 255];
        let mut rgba8 = Vec::with_capacity(64);
        for row in 0..4 {
            for col in 0..4 {
                let texel = match (row < 2, col < 2) {
                    (true, true) => red,
                    (true, false) => green,
                    (false, true) => blue,
                    (false, false) => white,
                };
                rgba8.extend_from_slice(&texel);
            }
        }
        TextureData {
            name: name.to_string(),
            width: 4,
            height: 4,
            rgba8,
            mips: Vec::new(),
        }
    }

    /// Textured quad (texture 0, white base tint) with configurable
    /// lightmap routing. LM UVs sit at the page centre so any page size
    /// samples the intended texel(s).
    fn lightmapped_quad(lightmap_page: Option<u32>, with_lm_uv: bool) -> MeshChunk {
        let mut chunk = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.lightmap_page = lightmap_page;
        if with_lm_uv {
            chunk.lm_uv = vec![[0.5, 0.5]; 4];
        }
        chunk
    }

    /// sRGB byte back to linear intensity (for brightness-ratio checks
    /// that must hold in linear space, not in encoded bytes).
    fn srgb_to_linear(byte: u8) -> f32 {
        let c = f32::from(byte) / 255.0;
        if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        }
    }

    /// Linear intensity -> expected sRGB-display byte (float), matching
    /// the hardware `Rgba8UnormSrgb` target encode.
    fn linear_to_srgb_byte(linear: f32) -> f32 {
        let c = linear.clamp(0.0, 1.0);
        let s = if c <= 0.0031308 {
            12.92 * c
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        s * 255.0
    }

    /// Mean linear intensity of the centre pixel's RGB channels.
    fn centre_linear(image: &[u8]) -> f32 {
        let px = center(image);
        (srgb_to_linear(px[0]) + srgb_to_linear(px[1]) + srgb_to_linear(px[2])) / 3.0
    }

    fn assert_dominant(pixel: [u8; 4], channel: usize, label: &str) {
        for other in 0..3 {
            if other == channel {
                assert!(
                    pixel[other] > 180,
                    "{label}: dominant channel {channel} should be >180, got {pixel:?}"
                );
            } else {
                assert!(
                    pixel[other] < 80,
                    "{label}: channel {other} should be <80, got {pixel:?}"
                );
            }
        }
    }

    fn pixel(image: &[u8], x: u32, y: u32) -> [u8; 4] {
        let offset = ((y * SIZE + x) * 4) as usize;
        [
            image[offset],
            image[offset + 1],
            image[offset + 2],
            image[offset + 3],
        ]
    }

    fn center(image: &[u8]) -> [u8; 4] {
        pixel(image, SIZE / 2, SIZE / 2)
    }

    #[test]
    fn dimension_validation_rejects_zero_and_absurd_sizes() {
        // Pure-CPU validation: runnable even without a GPU.
        assert!(validate_dimensions(0, 10, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 0, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(8193, 10, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 8193, 8192, u64::MAX).is_err());
        assert!(validate_dimensions(10, 10, 8192, 1).is_err());

        let (row, total) = validate_dimensions(10, 3, 8192, u64::MAX).expect("valid size");
        assert_eq!(row, 256, "40 unpadded bytes must pad to one 256-byte row");
        assert_eq!(total, 256 * 3);

        let (row, total) = validate_dimensions(64, 2, 8192, u64::MAX).expect("valid size");
        assert_eq!(row, 256, "64*4 = 256 is already aligned");
        assert_eq!(total, 512);
    }

    #[test]
    fn invalid_dimensions_return_error_instead_of_panicking() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene::default();
        let camera = camera_looking_plus_x();
        assert!(renderer.render_rgba(&scene, &camera, 0, SIZE).is_err());
        assert!(renderer.render_rgba(&scene, &camera, SIZE, 0).is_err());
    }

    #[test]
    fn triangle_covers_centre_but_not_corners() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        assert_eq!(image.len(), (SIZE * SIZE * 4) as usize);

        let background = pixel(&image, 0, 0);
        let centre = center(&image);
        assert_ne!(centre, background, "centre pixel must be drawn");
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "centre should be (near-)pure red, got {centre:?}"
        );
        for &(x, y) in &[(0, 0), (SIZE - 1, 0), (0, SIZE - 1), (SIZE - 1, SIZE - 1)] {
            assert_eq!(
                pixel(&image, x, y),
                background,
                "corner ({x},{y}) should stay at the clear colour"
            );
        }
    }

    #[test]
    fn nearer_triangle_wins_depth_test() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Draw the near (red) triangle *first*: a painter's algorithm would
        // let the far (blue) one overwrite it, so red at the centre can
        // only come from a working Less depth test.
        let scene = RenderScene {
            chunks: vec![
                triangle_at(5.0, 3.0, [1.0, 0.0, 0.0]),
                triangle_at(10.0, 6.0, [0.0, 0.0, 1.0]),
            ],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[2] < 80,
            "near red triangle should win over far blue one, centre = {centre:?}"
        );
    }

    #[test]
    fn empty_scene_is_uniform_clear_colour() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let image = renderer
            .render_rgba(
                &RenderScene::default(),
                &camera_looking_plus_x(),
                SIZE,
                SIZE,
            )
            .expect("render should succeed");
        assert_eq!(image.len(), (SIZE * SIZE * 4) as usize);
        let expected = pixel(&image, 0, 0);
        assert_eq!(expected[3], 255, "clear colour alpha must be opaque");
        for y in 0..SIZE {
            for x in 0..SIZE {
                assert_eq!(pixel(&image, x, y), expected, "pixel ({x},{y}) differs");
            }
        }
    }

    #[test]
    fn camera_looking_down_plus_x_sees_plus_x_triangle() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Same centred triangle on both axes: green toward +X, blue toward
        // -X. The view-projection must pick the one in front of the camera.
        let plus_x = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        let mut minus_x = triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]);
        for position in &mut minus_x.positions {
            position[0] = -position[0];
        }
        let scene = RenderScene {
            chunks: vec![plus_x, minus_x],
            ..Default::default()
        };

        let image = renderer
            .render_rgba(&scene, &test_camera(Vec3::X), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[2] < 80,
            "looking down +X should show the green +X triangle, centre = {centre:?}"
        );

        // Flipping the camera must flip the result on the same renderer.
        let image = renderer
            .render_rgba(&scene, &test_camera(Vec3::NEG_X), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[2] > 180 && centre[1] < 80,
            "looking down -X should show the blue -X triangle, centre = {centre:?}"
        );
    }

    #[test]
    fn textured_2x2_quad_shows_four_quadrant_colours() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Texture rows: [red, green] / [blue, white]. With `quad_at`'s
        // UVs and the +X camera (world +Y = screen-left, +Z = up):
        // top-left = green, top-right = red, bottom-left = white,
        // bottom-right = blue. The chunk colour is deliberately not
        // white: textured chunks must tint white, not the debug colour.
        let scene = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![texture_2x2()],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");

        // Sample at the texel centres, not the image quarters: with a
        // 2x2 texture and linear filtering only the texel centres
        // (u/v = 0.25 / 0.75) are pure colours. Half = 5 at distance 10
        // with a 60-degree fov spans NDC +/-0.866, so the texel centres
        // land at NDC +/-0.433, i.e. pixels ~18 and ~46 of 64.
        let quarter_lo = 18;
        let quarter_hi = 46;
        assert_dominant(
            pixel(&image, quarter_lo, quarter_lo),
            1,
            "top-left should be green",
        );
        let px = pixel(&image, quarter_hi, quarter_lo);
        assert!(
            px[0] > 180 && px[1] < 80 && px[2] < 80,
            "top-right should be (near-)pure red, got {px:?}"
        );
        let px = pixel(&image, quarter_lo, quarter_hi);
        assert!(
            px[0] > 180 && px[1] > 180 && px[2] > 180,
            "bottom-left should be white, got {px:?}"
        );
        let px = pixel(&image, quarter_hi, quarter_hi);
        assert!(
            px[2] > 180 && px[0] < 80 && px[1] < 80,
            "bottom-right should be blue, got {px:?}"
        );
    }

    #[test]
    fn grey_texture_roundtrips_through_srgb() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // 50% grey in an `Rgba8UnormSrgb` texture sampled into an sRGB
        // target must come back ~128, not crushed dark (double gamma)
        // or washed out.
        let grey = TextureData {
            name: "test-grey".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![128, 128, 128, 255],
            mips: Vec::new(),
        };
        let scene = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![grey],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        for &(x, y) in &[
            (SIZE / 2, SIZE / 2),
            (SIZE / 4, SIZE / 4),
            (3 * SIZE / 4, SIZE / 4),
            (SIZE / 4, 3 * SIZE / 4),
            (3 * SIZE / 4, 3 * SIZE / 4),
        ] {
            let px = pixel(&image, x, y);
            for (channel, value) in px.iter().enumerate().take(3) {
                assert!(
                    (100..=160).contains(value),
                    "50% grey texel at ({x},{y}) channel {channel} = {value}, want ~128"
                );
            }
        }
    }

    #[test]
    fn missing_texture_index_falls_back_to_flat_colour() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Out-of-range index with no scene textures at all.
        let mut chunk = triangle_at(10.0, 3.0, [1.0, 0.0, 0.0]);
        chunk.texture = Some(99);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: Vec::new(),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "out-of-range texture index should fall back to flat red, got {centre:?}"
        );

        // Out-of-range index with a present (valid) texture list.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        chunk.texture = Some(7);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![texture_2x2()],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[0] < 80 && centre[2] < 80,
            "out-of-range texture index (textures present) should be flat green, got {centre:?}"
        );

        // Malformed texture data (short pixel buffer) also falls back.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]);
        chunk.texture = Some(0);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![TextureData {
                name: "test-malformed".to_string(),
                width: 2,
                height: 2,
                rgba8: vec![255, 0, 0],
                mips: Vec::new(),
            }],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("render should succeed");
        let centre = center(&image);
        assert!(
            centre[2] > 180 && centre[0] < 80,
            "malformed texture should fall back to flat blue, got {centre:?}"
        );
    }

    #[test]
    fn uv_length_mismatch_does_not_panic_and_renders() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Short uv (2 entries for 4 positions) on a textured quad: a
        // 1x1 solid-red texture makes the result independent of which
        // missing entries were zero-filled.
        let red = TextureData {
            name: "test-red".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 0, 0, 255],
            mips: Vec::new(),
        };
        let scene = RenderScene {
            chunks: vec![quad_at(
                10.0,
                5.0,
                [0.0, 1.0, 0.0],
                vec![[0.0, 0.0], [1.0, 0.0]],
                Some(0),
            )],
            textures: vec![red],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("short uv render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80,
            "short-uv textured quad should still render (red), got {centre:?}"
        );

        // Oversized uv (5 entries for 3 positions) on a flat triangle.
        let mut chunk = triangle_at(10.0, 3.0, [0.0, 1.0, 0.0]);
        chunk.uv = vec![[0.0, 0.0]; 5];
        let scene = RenderScene {
            chunks: vec![chunk],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("oversized uv render should succeed");
        let centre = center(&image);
        assert!(
            centre[1] > 180 && centre[0] < 80,
            "oversized-uv flat triangle should still render (green), got {centre:?}"
        );
    }

    #[test]
    fn scene_signature_tracks_lengths_counts_and_routing() {
        // Pure-CPU: runnable even without a GPU.
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-sig", 128)],
            lightmap_pages: vec![solid_lightmap_page(1.0)],
            ..Default::default()
        };
        let signature = scene_signature(&scene);
        assert_eq!(signature, scene_signature(&scene.clone()));

        // Texture pixel-length change (the cache test's mutation).
        let mut mutated = scene.clone();
        mutated.textures[0].rgba8.pop();
        assert_ne!(signature, scene_signature(&mutated));

        // Lightmap page-count change. Pixel *contents* at equal length
        // are intentionally not part of the identity (see signature doc).
        let mut mutated = scene.clone();
        mutated.lightmap_pages.push(solid_lightmap_page(0.0));
        assert_ne!(signature, scene_signature(&mutated));

        // Chunk lightmap routing change.
        let mut mutated = scene.clone();
        mutated.chunks[0].lightmap_page = Some(7);
        assert_ne!(signature, scene_signature(&mutated));

        // Chunk alpha-test change (per-vertex data, kept in the signature).
        let mut mutated = scene.clone();
        mutated.chunks[0].alpha_test = Some(0.5);
        assert_ne!(signature, scene_signature(&mutated));

        // Geometry shape: chunk count, per-chunk vertex/index counts
        // and uv length all invalidate the cached geometry.
        let mut mutated = scene.clone();
        mutated.chunks.push(lightmapped_quad(Some(0), true));
        assert_ne!(signature, scene_signature(&mutated), "chunk count");

        let mut mutated = scene.clone();
        mutated.chunks[0].indices.push(0);
        assert_ne!(signature, scene_signature(&mutated), "index count");

        let mut mutated = scene.clone();
        mutated.chunks[0].positions.push([10.0, 0.0, 0.0]);
        assert_ne!(signature, scene_signature(&mutated), "vertex count");

        let mut mutated = scene.clone();
        mutated.chunks[0].uv.pop();
        assert_ne!(signature, scene_signature(&mutated), "uv length");

        // Flat colour bits (baked into cached vertex data).
        let mut mutated = scene.clone();
        mutated.chunks[0].color = [0.0, 1.0, 0.0];
        assert_ne!(signature, scene_signature(&mutated), "chunk colour");

        // Water VMT params: presence, textures and scalar values all
        // invalidate the cached WaterFx storage buffer/bind groups.
        let mut mutated = scene.clone();
        mutated.chunks[0].water = Some(WaterParams::default());
        let with_water = scene_signature(&mutated);
        assert_ne!(signature, with_water, "water params presence");
        mutated.chunks[0].water.as_mut().expect("water").normal_map = Some(3);
        let with_normal = scene_signature(&mutated);
        assert_ne!(with_water, with_normal, "water normal-map slot");
        mutated.chunks[0].water.as_mut().expect("water").fog_color = [0.5, 0.25, 0.1];
        assert_ne!(
            with_normal,
            scene_signature(&mutated),
            "water param value change"
        );
    }

    /// CPU mirror of the discard: sanitizing defaults to disabled (0)
    /// and the comparison matches the fragment shader's `a < reference`.
    #[test]
    fn alpha_test_threshold_sanitizes_and_discards_like_the_shader() {
        // Pure-CPU: runnable even without a GPU.
        let chunk_with = |alpha_test| MeshChunk {
            alpha_test,
            ..Default::default()
        };
        assert_eq!(alpha_test_value(&chunk_with(None)), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(0.5))), 0.5);
        assert_eq!(alpha_test_value(&chunk_with(Some(0.0))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(-1.0))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(2.0))), 1.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(f32::NAN))), 0.0);
        assert_eq!(alpha_test_value(&chunk_with(Some(f32::INFINITY))), 0.0);

        assert!(alpha_discarded(0.0, 0.5));
        assert!(alpha_discarded(127.0 / 255.0, 0.5));
        assert!(!alpha_discarded(0.5, 0.5), "a == reference is kept");
        assert!(!alpha_discarded(1.0, 0.5));
        assert!(!alpha_discarded(0.0, 0.0), "threshold 0 disables the test");
    }

    /// 2x2 alpha-test texture, rows top-to-bottom as uploaded:
    /// row 0 = opaque red, opaque green; row 1 = transparent magenta,
    /// transparent yellow. With `quad_at`'s UVs and the +X camera (as in
    /// the 2x2 quadrant test: screen-left samples texture column 1) the
    /// quadrants are: top-left green, top-right red (both opaque),
    /// bottom-left yellow, bottom-right magenta (both alpha 0).
    fn alpha_texture_2x2() -> TextureData {
        TextureData {
            name: "test-alpha-2x2".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![
                255, 0, 0, 255, 0, 255, 0, 255, //
                255, 0, 255, 0, 255, 255, 0, 0,
            ],
            mips: Vec::new(),
        }
    }

    #[test]
    fn alpha_test_discards_transparent_texels_and_none_renders_all() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Solid (flat, blue) quad behind, same angular size as the front
        // quad: discarded front texels must reveal it.
        let make_scene = |alpha_test: Option<f32>| {
            let mut front = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            front.alpha_test = alpha_test;
            RenderScene {
                chunks: vec![
                    quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                    front,
                ],
                textures: vec![alpha_texture_2x2()],
                ..Default::default()
            }
        };
        let camera = camera_looking_plus_x();
        // Texel centres (see textured_2x2 test): lo = left/top, hi = right/bottom.
        let (lo, hi) = (18, 46);

        let image = renderer
            .render_rgba(&make_scene(Some(0.5)), &camera, SIZE, SIZE)
            .expect("alpha-tested render should succeed");
        assert_dominant(
            pixel(&image, lo, lo),
            1,
            "top-left opaque texel stays green",
        );
        let px = pixel(&image, hi, lo);
        assert!(
            px[0] > 180 && px[1] < 80 && px[2] < 80,
            "top-right opaque texel should stay red, got {px:?}"
        );
        for &(x, y) in &[(lo, hi), (hi, hi)] {
            let px = pixel(&image, x, y);
            assert!(
                px[2] > 180 && px[0] < 80 && px[1] < 80,
                "transparent texel at ({x},{y}) should discard and show the blue quad behind, got {px:?}"
            );
        }

        // Same scene/chunk without alpha testing: transparent texels
        // render opaque (yellow bottom-left, magenta bottom-right).
        let image = renderer
            .render_rgba(&make_scene(None), &camera, SIZE, SIZE)
            .expect("unflagged render should succeed");
        let px = pixel(&image, lo, hi);
        assert!(
            px[0] > 180 && px[1] > 180 && px[2] < 80,
            "bottom-left without alpha test should be yellow, got {px:?}"
        );
        let px = pixel(&image, hi, hi);
        assert!(
            px[0] > 180 && px[2] > 180 && px[1] < 80,
            "bottom-right without alpha test should be magenta, got {px:?}"
        );
        let px = pixel(&image, lo, lo);
        assert!(
            px[1] > 180 && px[0] < 80,
            "top-left stays green, got {px:?}"
        );
    }

    #[test]
    fn white_lightmap_page_leaves_textured_surface_unchanged() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Mid-grey base (not white). Pinned to unit scale (P2): with
        // the GammaSpace light term now unclamped, a white page at
        // the default scale 2.0 *does* brighten the grey base (light
        // gamma 2.0, final colour clamped near white — see
        // `gamma_space_plateau_removed_bright_gradients_survive`).
        // At scale 1.0 the white page's gamma factor is exactly 1, so
        // the surface must be unchanged in every mode.
        renderer.set_lightmap_scale(1.0);
        let grey_base = || solid_texture("test-lm-white-base", 128);
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![grey_base()],
            ..Default::default()
        };
        let lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![grey_base()],
            lightmap_pages: vec![solid_lightmap_page(1.0)],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();
        let unlit_image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let lit_image = renderer
            .render_rgba(&lit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let unlit_centre = center(&unlit_image);
        let lit_centre = center(&lit_image);
        for (channel, (&unlit_value, &lit_value)) in unlit_centre
            .iter()
            .zip(lit_centre.iter())
            .enumerate()
            .take(3)
        {
            assert!(
                (100..=160).contains(&unlit_value),
                "unlit grey base channel {channel} = {unlit_value}, want ~128"
            );
            let diff = (i32::from(lit_value) - i32::from(unlit_value)).abs();
            assert!(
                diff <= 3,
                "white lightmap must not change channel {channel}: unlit {unlit_centre:?} vs lit {lit_centre:?}"
            );
        }
    }

    #[test]
    fn fifty_percent_grey_lightmap_halves_brightness_at_unit_scale() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Pin the overbright scale to 1.0 to isolate the multiply: at
        // the default 2.0 a 0.5 luxel saturates `clamp(0.5 * 2) = 1`
        // and is (correctly, by design) no longer half. Mode is pinned
        // to Linear because this test measures the linear multiply; the
        // default GammaSpace curve is pinned by its own test below.
        renderer.set_lightmap_scale(1.0);
        renderer.set_lighting_mode(LightingMode::Linear);

        let camera = camera_looking_plus_x();
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![solid_texture("test-lm-grey-base", 255)],
            ..Default::default()
        };
        let grey_lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-lm-grey-base", 255)],
            lightmap_pages: vec![solid_lightmap_page(0.5)],
            ..Default::default()
        };
        let unlit_image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("render should succeed");
        let grey_image = renderer
            .render_rgba(&grey_lit, &camera, SIZE, SIZE)
            .expect("render should succeed");

        let unlit_linear = centre_linear(&unlit_image);
        let grey_linear = centre_linear(&grey_image);
        assert!(
            unlit_linear > 0.9,
            "white base without lightmap should be ~1.0 linear, got {unlit_linear}"
        );
        let ratio = grey_linear / unlit_linear;
        assert!(
            (0.38..=0.62).contains(&ratio),
            "50% grey lightmap at scale 1.0 should give ~0.5x brightness (linear), got ratio {ratio} \
             (unlit {unlit_linear}, grey {grey_linear}, centre {:?})",
            center(&grey_image)
        );
        // Encoded-byte sanity: sRGB(0.5 linear) is ~188, well below 255
        // and well above the double-gamma mistake (~128).
        let px = center(&grey_image);
        for (channel, &value) in px.iter().enumerate().take(3) {
            assert!(
                (165..=215).contains(&value),
                "grey-lit channel {channel} = {value}, want sRGB-encoded ~188"
            );
        }
    }

    /// GPU (P1/T1–T4): HDR-linear default curve. RGBM pages preserve
    /// light up to 6.0, the light term is never clamped to [0,1], and
    /// the output stays monotonic across the old plateau knee. Expected
    /// bytes follow the noclip formula (`A_lin * L_lin`, exposure 1)
    /// with the hardware sRGB target encode; SHADER_FIDELITY §5 targets
    /// use pow(1/2.2) display encode for some probes, so the linear
    /// formula here is pinned with ±2 LSB and the target is logged.
    #[test]
    fn hdr_linear_curve_matches_noclip_probes_and_is_monotonic() {
        let Some(renderer) = try_renderer() else {
            return;
        };
        assert_eq!(
            renderer.lightmap_scale(),
            DEFAULT_LIGHTMAP_SCALE,
            "fresh renderer must default to scale 1.0"
        );
        assert_eq!(DEFAULT_LIGHTMAP_SCALE, 1.0);
        assert_eq!(renderer.lighting_mode(), LightingMode::Linear);
        // Release the GPU guard before the closure below creates fresh
        // renderers; the guard is not reentrant.
        drop(renderer);

        let camera = camera_looking_plus_x();
        // Fresh renderer per case: same-length page content swaps are
        // outside the cache signature's identity contract.
        let render_byte = |base_byte: u8, light: f32| -> Option<u8> {
            let mut fresh = try_renderer()?;
            assert_eq!(fresh.lighting_mode(), LightingMode::Linear);
            assert_eq!(fresh.lightmap_scale(), 1.0);
            let scene = RenderScene {
                chunks: vec![lightmapped_quad(Some(0), true)],
                textures: vec![solid_texture("test-hdr-curve-base", base_byte)],
                lightmap_pages: vec![solid_lightmap_page(light)],
                ..Default::default()
            };
            let image = fresh
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("HDR curve render should succeed");
            Some(center(&image)[0])
        };

        // T1: A=128, L=0.20 -> expected A_lin*L = 0.0432 -> ~59 (target 61 ±2 with pow2.2).
        let Some(t1) = render_byte(128, 0.20) else {
            return;
        };
        let t1_expected = linear_to_srgb_byte(srgb_to_linear(128) * 0.20);
        assert!(
            (t1 as f32 - t1_expected).abs() <= 2.0,
            "T1 A128 L0.2: got {t1}, hardware-sRGB formula {t1_expected:.1}, noclip target 61"
        );
        assert!((57..=63).contains(&t1), "T1 {t1} outside 61±~3");

        // T2: monotonic sweep across the old plateau knee (L=0.217).
        let mut previous = 0i32;
        for &light in &[0.20f32, 0.25, 0.50, 1.0, 2.0] {
            let Some(value) = render_byte(128, light) else {
                return;
            };
            assert!(
                i32::from(value) > previous,
                "HDR curve must be strictly increasing: L={light} gave {value}, previous {previous}"
            );
            previous = i32::from(value);
            println!("HDR curve evidence: A128 L={light} -> byte {value}");
        }
        let Some(at_half) = render_byte(128, 0.5) else {
            return;
        };
        assert!(
            at_half < 120,
            "old plateau pinned A128 L0.5 at ~123/187 depending on curve; got {at_half}"
        );

        // T3: A=120, L=2.00 (HDR RGBM page) -> target 163 ±3; old
        // clamp-to-1 decode gave 120.
        let Some(t3) = render_byte(120, 2.00) else {
            return;
        };
        let t3_expected = linear_to_srgb_byte(srgb_to_linear(120) * 2.0);
        assert!(
            (t3 as f32 - t3_expected).abs() <= 3.0,
            "T3 A120 L2.0: got {t3}, formula {t3_expected:.1}, target 163"
        );
        assert!(
            (160..=167).contains(&t3),
            "HDR range must survive: got {t3}, want ~163 (clamped decode would be ~120)"
        );

        // T4: A=200, L=0.01 -> deep-shadow floor. Hardware sRGB encode
        // gives ~17 (noclip's pow2.2 post-encode gives ~24; accepted
        // GAMMA divergence). Must not double-gamma to 45/105.
        let Some(t4) = render_byte(200, 0.01) else {
            return;
        };
        let t4_expected = linear_to_srgb_byte(srgb_to_linear(200) * 0.01);
        assert!(
            (t4 as f32 - t4_expected).abs() <= 2.0,
            "T4 A200 L0.01: got {t4}, hardware-sRGB formula {t4_expected:.1} (noclip pow2.2 target 24)"
        );
        assert!(t4 < 28, "shadow floor must not double-gamma: got {t4}");
        println!(
            "curve probe evidence: T1={t1} (formula {:.1}), T3={t3} (formula {:.1}), T4={t4} (formula {:.1})",
            t1_expected, t3_expected, t4_expected
        );
    }

    #[test]
    fn lightmap_page_out_of_range_and_empty_lm_uv_fall_back_to_white() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // A black page is present in every scene: if any case below
        // wrongly sampled it, the centre would go black instead of
        // staying at the white fallback.
        let cases: [(&str, MeshChunk); 3] = [
            ("page index out of range", lightmapped_quad(Some(99), true)),
            (
                "empty lm_uv with a valid page",
                lightmapped_quad(Some(0), false),
            ),
            ("no page selected", lightmapped_quad(None, true)),
        ];
        let camera = camera_looking_plus_x();
        for (label, chunk) in cases {
            let scene = RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_texture("test-lm-fallback-base", 255)],
                lightmap_pages: vec![solid_lightmap_page(0.0)],
                ..Default::default()
            };
            let image = renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .unwrap_or_else(|e| panic!("{label}: render should succeed, got {e:?}"));
            let centre = center(&image);
            assert!(
                centre[0] > 250 && centre[1] > 250 && centre[2] > 250,
                "{label}: should fall back to white light (no panic, no black page), got {centre:?}"
            );
        }
    }

    #[test]
    fn upload_cache_reuses_textures_across_identical_renders() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-cache", 255)],
            lightmap_pages: vec![solid_lightmap_page(1.0)],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        // One base texture + one lightmap page, uploaded once; the
        // single chunk's geometry is one vertex + one index buffer.
        assert_eq!(
            renderer.cache_stats(),
            CacheStats {
                uploads: 2,
                cache_rebuilds: 1,
                geometry_rebuilds: 1,
                geometry_uploads: 2,
            },
            "first render uploads each texture/page and the chunk geometry exactly once"
        );

        renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("second render should succeed");
        assert_eq!(
            renderer.cache_rebuilds(),
            1,
            "identical scene must not rebuild"
        );
        assert_eq!(renderer.uploads(), 2, "identical scene must not re-upload");
        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "identical scene must not rebuild geometry"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            2,
            "identical scene must not re-upload geometry"
        );
        assert_eq!(
            renderer.cache_stats().uploads,
            renderer.uploads(),
            "accessor and stats struct must agree"
        );
        assert_eq!(
            renderer.cache_stats().geometry_uploads,
            renderer.geometry_uploads(),
            "geometry accessor and stats struct must agree"
        );

        // Mutating a texture's pixel length changes the signature.
        let mut malformed = scene.clone();
        malformed.textures[0].rgba8.pop();
        renderer
            .render_rgba(&malformed, &camera, SIZE, SIZE)
            .expect("malformed-texture render should still succeed (flat fallback)");
        assert_eq!(
            renderer.cache_rebuilds(),
            2,
            "texture length mutation must rebuild the cache"
        );
        assert_eq!(
            renderer.uploads(),
            3,
            "rebuild re-uploads the still-valid page (+1); the malformed texture uploads nothing"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "texture mutation rebuilds geometry too (textured/flat baking may change)"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            4,
            "rebuild re-creates the chunk's vertex+index buffers (+2)"
        );

        // Mutating the lightmap page count changes the signature and
        // re-uploads the whole scene (1 texture + 2 pages).
        let mut more_pages = scene.clone();
        more_pages.lightmap_pages.push(solid_lightmap_page(1.0));
        renderer
            .render_rgba(&more_pages, &camera, SIZE, SIZE)
            .expect("extra-page render should succeed");
        assert_eq!(
            renderer.cache_rebuilds(),
            3,
            "page-count mutation must rebuild the cache"
        );
        assert_eq!(
            renderer.uploads(),
            6,
            "rebuild re-uploads every texture/page (1 texture + 2 pages on top of the previous 3)"
        );
        assert_eq!(renderer.geometry_rebuilds(), 3);
        assert_eq!(
            renderer.geometry_uploads(),
            6,
            "third rebuild re-creates the chunk's vertex+index buffers (+2)"
        );
    }

    #[test]
    fn lighting_mode_codes_roundtrip_and_default_is_linear() {
        // Pure-CPU: runnable even without a GPU.
        assert_eq!(LightingMode::from_code(0), Some(LightingMode::Linear));
        assert_eq!(LightingMode::from_code(1), Some(LightingMode::GammaSpace));
        assert_eq!(
            LightingMode::from_code(2),
            Some(LightingMode::GammaLightmap)
        );
        assert_eq!(LightingMode::from_code(3), None);
        assert_eq!(DEFAULT_LIGHTING_MODE, LightingMode::Linear);
        assert_eq!(LightingMode::default(), DEFAULT_LIGHTING_MODE);
    }

    /// Pure-CPU: RGBM page encoding roundtrip (scale 6, range ≤6) and
    /// the dummy white lookup page unpacking to ~1.0 linear.
    #[test]
    fn rgbm_white_constant_and_page_helper_roundtrip() {
        assert_eq!(RGBM_WHITE, pack_rgbm([1.0, 1.0, 1.0]));
        let white = unpack_rgbm(RGBM_WHITE);
        assert!(
            (white[0] - 1.0).abs() < 0.01 && white[0] <= 1.0,
            "dummy white page must unpack to ~1.0, got {white:?}"
        );
        let two = unpack_rgbm(pack_rgbm([2.0, 2.0, 2.0]));
        assert!(
            (1.9..=2.1).contains(&two[0]),
            "RGBM must preserve 2.0 (old 8-bit clamp lost it): {two:?}"
        );
        let six = unpack_rgbm(pack_rgbm([6.0, 6.0, 6.0]));
        assert!((six[0] - 6.0).abs() < 0.05, "range up to 6.0: {six:?}");
    }

    /// Pins the optional GammaSpace (Source DX9 gamma-space) A/B curve
    /// with known inputs. Expected values computed offline from the
    /// shader formula (sRGB decode/encode are the hardware piecewise
    /// curves; the 2.2 exponents are the DX9 gamma approximations):
    ///
    /// - T = sRGB 128 (A_lin ≈ 0.2159, A_g ≈ 0.4977), L = 0.5 linear
    ///   (RGBM page; L_g ≈ 0.730), scale 2.0: P2 — light_g =
    ///   0.730 × 2.0 ≈ 1.460, display gamma ≈ 0.498 × 1.460 ≈ 0.727
    ///   → linear ≈ 0.493 → byte ≈ 187. Band ±7 for the 2.2-vs-sRGB
    ///   curve mismatch and filtering.
    /// - Unlit (no lightmap) at any mode/scale: byte 128 (full
    ///   brightness, no gamma maths applied).
    /// - T = 128, L = 0.2: scales 0.5/1.0/2.0 display at ≈ 24 / 59 /
    ///   123 — strictly increasing.
    #[test]
    fn gamma_space_mode_pins_source_curve_and_scale_is_monotonic() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // GammaSpace is now an A/B mode; the default is Linear (P1).
        renderer.set_lighting_mode(LightingMode::GammaSpace);
        renderer.set_lightmap_scale(2.0);
        let camera = camera_looking_plus_x();

        let assert_centre_in = |image: &[u8], lo: u8, hi: u8, label: &str| {
            let px = center(image);
            for (channel, &value) in px.iter().enumerate().take(3) {
                assert!(
                    (lo..=hi).contains(&value),
                    "{label}: channel {channel} = {value}, want {lo}..={hi} (centre {px:?})"
                );
            }
        };

        // Unlit fallback: full authored brightness in the default mode.
        let unlit = RenderScene {
            chunks: vec![lightmapped_quad(None, false)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&unlit, &camera, SIZE, SIZE)
            .expect("unlit render should succeed");
        assert_centre_in(&image, 122, 134, "unlit mid-grey at default mode");

        // L = 0.5 (page byte 128) at the default scale 2.0. P2: no
        // longer saturated to full albedo (byte ≈ 128) — the
        // unclamped light term (1.462) brightens past the texel to
        // byte ≈ 187 (see doc comment for the arithmetic).
        let half_lit = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            lightmap_pages: vec![solid_lightmap_page(0.5)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&half_lit, &camera, SIZE, SIZE)
            .expect("half-lit render should succeed");
        assert_centre_in(&image, 180, 194, "L=0.5 gamma-space at scale 2.0");

        // Monotonicity in lightmap_scale at L = 0.2 (page byte 51) on a
        // fresh renderer (same-length page content swaps are outside
        // the upload-cache signature, per its documented contract).
        // Release the first renderer's GPU guard before creating another;
        // shadowing would otherwise keep it alive until scope end.
        drop(renderer);
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        renderer.set_lighting_mode(LightingMode::GammaSpace);
        let scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("test-gammaspace-base", 128)],
            lightmap_pages: vec![solid_lightmap_page(0.2)],
            ..Default::default()
        };
        let mut previous: i32 = -1;
        for (scale, lo, hi) in [(0.5f32, 19u8, 30u8), (1.0, 52, 66), (2.0, 117, 129)] {
            renderer.set_lightmap_scale(scale);
            let image = renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("monotonic render should succeed");
            assert_centre_in(&image, lo, hi, "L=0.2 gamma-space scale sweep");
            let value = i32::from(center(&image)[0]);
            assert!(
                value > previous,
                "output must increase with lightmap_scale: scale {scale} gave {value}, previous {previous}"
            );
            previous = value;
        }
    }

    /// Pure-CPU: the tint/vertex-light baking rules (`baked_color` /
    /// `baked_light`) and their cache-signature fields. Textured:
    /// matching `vertex_light` wins per-vertex, else tint, else white.
    /// Flat: tint replaces the surface colour and lighting falls back
    /// to white (no double-apply); flat water keeps the chunk colour.
    #[test]
    fn baked_light_and_color_follow_tint_and_vertex_light_rules() {
        let mut world = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
        // World chunk (tint None, no vertex light): unchanged.
        assert_eq!(baked_color(&world, true), [1.0, 1.0, 1.0]);
        assert_eq!(baked_light(&world, 0, true), [1.0, 1.0, 1.0]);
        assert_eq!(baked_color(&world, false), [1.0, 0.0, 0.0]);
        assert_eq!(baked_light(&world, 0, false), [1.0, 1.0, 1.0]);

        // Flat tint replaces the surface colour; no double-apply.
        world.tint = Some([0.2, 0.4, 0.6]);
        assert_eq!(baked_color(&world, false), [0.2, 0.4, 0.6]);
        assert_eq!(baked_light(&world, 0, false), [1.0, 1.0, 1.0]);
        // Textured tint is the lighting; colour stays white.
        assert_eq!(baked_color(&world, true), [1.0, 1.0, 1.0]);
        assert_eq!(baked_light(&world, 0, true), [0.2, 0.4, 0.6]);

        // Matching vertex_light wins per-vertex (both paths), over tint.
        world.vertex_light = vec![
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
            [1.0, 1.0, 1.0],
        ];
        assert!(vertex_light_matches(&world));
        assert_eq!(baked_light(&world, 2, true), [0.7, 0.8, 0.9]);
        assert_eq!(baked_light(&world, 3, false), [1.0, 1.0, 1.0]);

        // Short vertex_light does not match: tint/white fallbacks apply.
        world.vertex_light = vec![[0.2, 0.2, 0.2]; 2];
        assert!(!vertex_light_matches(&world));
        assert_eq!(baked_light(&world, 0, true), [0.2, 0.4, 0.6]);
        assert_eq!(baked_light(&world, 0, false), [1.0, 1.0, 1.0]);

        // Sanitization: negative floors to 0, non-finite becomes white,
        // values above 1 pass through (final clamp owns overbright).
        world.tint = Some([f32::NAN, -1.0, 2.0]);
        assert_eq!(chunk_tint(&world), Some([1.0, 0.0, 2.0]));

        // Flat water keeps the chunk colour even with a tint.
        world.surface = SurfaceKind::Water;
        assert_eq!(baked_color(&world, false), [1.0, 0.0, 0.0]);

        // Signature: tint bits and vertex-light length+digest all count.
        let base = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0))],
            textures: vec![solid_texture("test-tint-sig", 255)],
            ..Default::default()
        };
        let base_sig = scene_signature(&base);
        let mut tinted = base.clone();
        tinted.chunks[0].tint = Some([0.2, 0.2, 0.2]);
        assert_ne!(base_sig, scene_signature(&tinted), "tint must invalidate");
        let mut lit = base.clone();
        lit.chunks[0].vertex_light = vec![[1.0, 1.0, 1.0]; 4];
        assert_ne!(
            base_sig,
            scene_signature(&lit),
            "vertex_light presence must invalidate"
        );
        let mut lit_changed = lit.clone();
        lit_changed.chunks[0].vertex_light[1] = [0.5, 1.0, 1.0];
        assert_ne!(
            scene_signature(&lit),
            scene_signature(&lit_changed),
            "one vertex_light entry change must invalidate (digest)"
        );
        assert_eq!(
            lit_changed.chunks[0].vertex_light.len(),
            base.chunks[0].positions.len()
        );
    }

    /// GPU: a prop-like textured chunk (no lightmap) darkens by its
    /// per-vertex light or flat tint. 0.2 renders ~5x darker (linear)
    /// than 1.0; a short `vertex_light` is ignored (array must match
    /// `positions`), and matching vertex light beats the tint.
    #[test]
    fn textured_vertex_light_and_tint_darken_prop_quad() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let scene_with = |mutate: &dyn Fn(&mut MeshChunk)| RenderScene {
            chunks: {
                let mut chunk = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
                mutate(&mut chunk);
                vec![chunk]
            },
            textures: vec![solid_texture("test-prop-light-base", 255)],
            ..Default::default()
        };
        let render_linear = |renderer: &mut Renderer, scene: &RenderScene| {
            let image = renderer
                .render_rgba(scene, &camera, SIZE, SIZE)
                .expect("prop render should succeed");
            centre_linear(&image)
        };

        // Baseline: white texture, no tint/light -> full brightness.
        let bright = render_linear(
            &mut renderer,
            &scene_with(&|c: &mut MeshChunk| c.vertex_light = vec![[1.0, 1.0, 1.0]; 4]),
        );
        assert!(
            bright > 0.9,
            "baseline prop quad should be ~1.0 linear, got {bright}"
        );

        // Per-vertex light 0.2 -> ~0.2 linear (5x darker).
        let dark = render_linear(
            &mut renderer,
            &scene_with(&|c: &mut MeshChunk| c.vertex_light = vec![[0.2, 0.2, 0.2]; 4]),
        );
        let ratio = dark / bright;
        println!(
            "prop darkening evidence: vertex_light 1.0 -> {bright:.3}, 0.2 -> {dark:.3} (ratio {ratio:.3})"
        );
        assert!(
            (0.12..=0.32).contains(&ratio),
            "vertex_light 0.2 should render ~5x darker than 1.0, got ratio {ratio} (dark {dark}, bright {bright})"
        );

        // Short vertex_light (2 of 4) must not match: falls back to
        // tint.unwrap_or(white) = white here, so full brightness.
        let short = render_linear(
            &mut renderer,
            &scene_with(&|c: &mut MeshChunk| c.vertex_light = vec![[0.2, 0.2, 0.2]; 2]),
        );
        assert!(
            short > 0.9,
            "short vertex_light must be ignored (fallback white), got {short}"
        );

        // Flat tint 0.2 (no vertex light) darkens the same way.
        let tinted = render_linear(
            &mut renderer,
            &scene_with(&|c: &mut MeshChunk| c.tint = Some([0.2, 0.2, 0.2])),
        );
        let ratio = tinted / bright;
        assert!(
            (0.12..=0.32).contains(&ratio),
            "tint 0.2 should render ~5x darker than white, got ratio {ratio} (tinted {tinted})"
        );

        // Matching vertex_light takes priority over the tint.
        let priority = render_linear(
            &mut renderer,
            &scene_with(&|c: &mut MeshChunk| {
                c.tint = Some([1.0, 1.0, 1.0]);
                c.vertex_light = vec![[0.2, 0.2, 0.2]; 4];
            }),
        );
        assert!(
            (0.12..=0.32).contains(&(priority / bright)),
            "matching vertex_light must win over tint, got {priority} vs bright {bright}"
        );
    }

    /// GPU: flat chunks use `tint.unwrap_or(color)` as the surface
    /// colour (tint *replaces* colour); a world chunk with
    /// `tint = None` and empty vertex light is unchanged.
    #[test]
    fn flat_tint_replaces_colour_and_world_none_is_unchanged() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let flat_scene = |color: [f32; 3], tint: Option<[f32; 3]>| RenderScene {
            chunks: {
                let mut chunk = quad_at(10.0, 5.0, color, Vec::new(), None);
                chunk.tint = tint;
                vec![chunk]
            },
            ..Default::default()
        };

        // World flat white, tint None: unchanged (full white).
        let image = renderer
            .render_rgba(&flat_scene([1.0, 1.0, 1.0], None), &camera, SIZE, SIZE)
            .expect("flat white render should succeed");
        let plain = center(&image);
        assert!(
            plain.iter().take(3).all(|&v| v > 250),
            "flat white with tint None should stay white, got {plain:?}"
        );
        let plain_linear = centre_linear(&image);

        // Flat white with tint 0.2: ~0.2 linear (about 5x darker).
        let image = renderer
            .render_rgba(
                &flat_scene([1.0, 1.0, 1.0], Some([0.2, 0.2, 0.2])),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("flat tint render should succeed");
        let ratio = centre_linear(&image) / plain_linear;
        assert!(
            (0.12..=0.32).contains(&ratio),
            "flat tint 0.2 should be ~0.2x the untinted white, got ratio {ratio}"
        );

        // Tint replaces colour: red flat chunk tinted grey reads grey
        // (channels equal), not red*darkened.
        let image = renderer
            .render_rgba(
                &flat_scene([1.0, 0.0, 0.0], Some([0.2, 0.2, 0.2])),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("flat red tint render should succeed");
        let px = center(&image);
        let spread =
            i32::from(px[0].max(px[1]).max(px[2])) - i32::from(px[0].min(px[1]).min(px[2]));
        assert!(
            spread <= 3 && (90..=160).contains(&px[0]),
            "flat tint must replace the red surface colour with grey ~0.2, got {px:?}"
        );

        // World textured chunk (tint None, empty vertex_light, red
        // debug colour): unchanged white texel at full brightness.
        let textured = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![solid_texture("test-world-none-base", 255)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&textured, &camera, SIZE, SIZE)
            .expect("world textured render should succeed");
        assert!(
            center(&image).iter().take(3).all(|&v| v > 250),
            "world chunk with tint None must stay at full authored brightness, got {:?}",
            center(&image)
        );
    }

    /// GPU: per-vertex light interpolates across a quad — the
    /// screen-left edge at 0.5 shades about half as bright (linear)
    /// as the screen-right edge at 1.0.
    #[test]
    fn per_vertex_light_interpolates_across_quad() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // quad_at order: 0 = screen bottom-right, 1 = bottom-left,
        // 2 = top-left, 3 = top-right (world -Y = screen-right).
        let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.vertex_light = vec![
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
        ];
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![solid_texture("test-vl-gradient-base", 255)],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("gradient render should succeed");
        let mean_linear = |x: u32, y: u32| {
            let px = pixel(&image, x, y);
            (srgb_to_linear(px[0]) + srgb_to_linear(px[1]) + srgb_to_linear(px[2])) / 3.0
        };
        // Near the quad edges (x = 6 / 57 of 64) the affine per-vertex
        // light is ~0.52 / ~0.98, ratio ~1.9.
        let left = mean_linear(6, SIZE / 2);
        let right = mean_linear(57, SIZE / 2);
        assert!(
            (0.40..=0.65).contains(&left),
            "screen-left (light 0.5 edge) should be ~0.52 linear, got {left}"
        );
        assert!(
            (0.85..=1.0).contains(&right),
            "screen-right (light 1.0 edge) should be ~0.98 linear, got {right}"
        );
        let ratio = right / left;
        assert!(
            (1.55..=2.3).contains(&ratio),
            "per-vertex variation should roughly double shading across the quad, got ratio {ratio} (left {left}, right {right})"
        );
    }

    /// GPU (P2): the GammaSpace plateau is gone. At the default scale
    /// 2.0 a byte-128 page (L = 0.502) previously saturated to full
    /// albedo (byte ≈ 128 on a 128 texel); now the unclamped light
    /// term (1.462) displays at byte ≈ 187, and a white page (L = 1,
    /// light term 2.0) displays near white — bright gradients survive
    /// instead of collapsing to one value. New pinned values; see the
    /// `gamma_space_mode_pins...` doc for the arithmetic.
    #[test]
    fn gamma_space_plateau_removed_bright_gradients_survive() {
        let camera = camera_looking_plus_x();
        // Fresh renderer per page: same-length page swaps are outside
        // the cache signature (see `scene_signature`).
        let render_with_page = |linear: f32| -> Option<u8> {
            let mut fresh = try_renderer()?;
            fresh.set_lighting_mode(LightingMode::GammaSpace);
            fresh.set_lightmap_scale(2.0);
            assert_eq!(fresh.lighting_mode(), LightingMode::GammaSpace);
            assert_eq!(fresh.lightmap_scale(), 2.0);
            let scene = RenderScene {
                chunks: vec![lightmapped_quad(Some(0), true)],
                textures: vec![solid_texture("test-plateau-base", 128)],
                lightmap_pages: vec![solid_lightmap_page(linear)],
                ..Default::default()
            };
            let image = fresh
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("plateau render should succeed");
            Some(center(&image)[0])
        };
        let Some(half) = render_with_page(0.5) else {
            return;
        };
        let Some(full) = render_with_page(1.0) else {
            return;
        };
        assert!(
            (180..=194).contains(&half),
            "L=0.5 at scale 2.0 should now display ~187 (was plateau 128), got {half}"
        );
        assert!(
            full > 240,
            "L=1.0 at scale 2.0 should display near white, got {full}"
        );
        println!("plateau evidence: L=0.5 byte {half}, L=1.0 byte {full} (old curve: both 128)");
        assert!(
            full > half + 40,
            "bright lightmap gradient must survive: L=1.0 ({full}) vs L=0.5 ({half})"
        );
    }

    /// GPU: tint and vertex-light changes rebuild cached geometry
    /// (and re-upload the scene texture, per the one-signature
    /// rebuild), while identical re-renders reuse it.
    #[test]
    fn cache_rebuilds_on_tint_and_vertex_light_change() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let scene_with = |mutate: &dyn Fn(&mut MeshChunk)| RenderScene {
            chunks: {
                let mut chunk = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
                mutate(&mut chunk);
                vec![chunk]
            },
            textures: vec![solid_texture("test-tint-cache-base", 255)],
            ..Default::default()
        };

        let image = renderer
            .render_rgba(&scene_with(&|_| {}), &camera, SIZE, SIZE)
            .expect("first render should succeed");
        assert!(centre_linear(&image) > 0.9, "untinted baseline ~1.0");
        assert_eq!(renderer.cache_rebuilds(), 1);
        assert_eq!(renderer.geometry_rebuilds(), 1);
        assert_eq!(renderer.geometry_uploads(), 2);
        assert_eq!(renderer.uploads(), 1);

        renderer
            .render_rgba(&scene_with(&|_| {}), &camera, SIZE, SIZE)
            .expect("identical re-render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "identical scene must not rebuild"
        );

        // Tint change (same lengths): rebuilds, renders at 0.5.
        let image = renderer
            .render_rgba(
                &scene_with(&|c: &mut MeshChunk| c.tint = Some([0.5, 0.5, 0.5])),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("tint render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "tint change must rebuild geometry"
        );
        assert_eq!(renderer.geometry_uploads(), 4);
        assert_eq!(
            renderer.uploads(),
            2,
            "one-signature rebuild re-uploads the texture"
        );
        let tinted = centre_linear(&image);
        assert!(
            (0.38..=0.62).contains(&tinted),
            "tint 0.5 should render ~0.5 linear, got {tinted}"
        );

        // Vertex-light change at equal length (digest): rebuilds again
        // and vertex light (0.25) wins over the tint (0.5).
        let image = renderer
            .render_rgba(
                &scene_with(&|c: &mut MeshChunk| {
                    c.tint = Some([0.5, 0.5, 0.5]);
                    c.vertex_light = vec![[0.25, 0.25, 0.25]; 4];
                }),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("vertex-light render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            3,
            "vertex_light change must rebuild geometry"
        );
        assert_eq!(renderer.geometry_uploads(), 6);
        let lit = centre_linear(&image);
        assert!(
            (0.15..=0.38).contains(&lit),
            "vertex_light 0.25 should win over tint 0.5 (~0.25 linear), got {lit}"
        );

        // Any further vertex-light value change rebuilds by digest.
        renderer
            .render_rgba(
                &scene_with(&|c: &mut MeshChunk| {
                    c.tint = Some([0.5, 0.5, 0.5]);
                    c.vertex_light = vec![[0.2, 0.2, 0.2]; 4];
                }),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("second vertex-light render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            4,
            "equal-length vertex_light change must rebuild by digest"
        );
        renderer
            .render_rgba(
                &scene_with(&|c: &mut MeshChunk| {
                    c.tint = Some([0.5, 0.5, 0.5]);
                    c.vertex_light = vec![[0.2, 0.2, 0.2]; 4];
                }),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("identical vertex-light re-render should succeed");
        assert_eq!(renderer.geometry_rebuilds(), 4, "then it caches again");
    }

    /// 50-chunk synthetic scene: geometry (and texture) uploads happen
    /// on the first render only; identical re-renders reuse the cached
    /// buffers, and a chunk-shape mutation rebuilds exactly once.
    #[test]
    fn geometry_cache_reuses_buffers_and_rebuilds_once_on_shape_change() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        assert_eq!(renderer.geometry_rebuilds(), 0);
        assert_eq!(renderer.geometry_uploads(), 0);

        // Nearest chunk (i = 0, red) wins the depth test at the centre.
        let scene = RenderScene {
            chunks: (0..50)
                .map(|i| {
                    let color = if i % 2 == 0 {
                        [1.0, 0.0, 0.0]
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    triangle_at(10.0 + (i as f32) * 0.01, 3.0, color)
                })
                .collect(),
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        let centre = center(&image);
        assert!(
            centre[0] > 180 && centre[1] < 80 && centre[2] < 80,
            "nearest (red) chunk should win at the centre, got {centre:?}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 1, "first render builds");
        assert_eq!(renderer.cache_rebuilds(), 1);
        assert_eq!(
            renderer.geometry_uploads(),
            100,
            "50 drawable chunks x (vertex + index) buffers"
        );
        assert_eq!(renderer.uploads(), 0, "no textures in this scene");

        for _ in 0..3 {
            renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("identical re-render should succeed");
        }
        assert_eq!(renderer.geometry_rebuilds(), 1, "re-renders reuse geometry");
        assert_eq!(renderer.cache_rebuilds(), 1);
        assert_eq!(
            renderer.geometry_uploads(),
            100,
            "re-renders must not re-upload geometry"
        );
        assert_eq!(renderer.uploads(), 0);

        // Index-count mutation: one extra triangle in chunk 0.
        let mut mutated = scene.clone();
        mutated.chunks[0].indices.extend([0, 1, 2]);
        renderer
            .render_rgba(&mutated, &camera, SIZE, SIZE)
            .expect("index-mutated render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "index-count change rebuilds exactly once"
        );
        assert_eq!(renderer.geometry_uploads(), 200);
        renderer
            .render_rgba(&mutated, &camera, SIZE, SIZE)
            .expect("mutated re-render should succeed");
        assert_eq!(renderer.geometry_rebuilds(), 2, "mutated scene then caches");
        assert_eq!(renderer.geometry_uploads(), 200);

        // Chunk-count mutation: one more chunk.
        let mut more = mutated.clone();
        more.chunks.push(triangle_at(10.0, 3.0, [0.0, 0.0, 1.0]));
        renderer
            .render_rgba(&more, &camera, SIZE, SIZE)
            .expect("chunk-count-mutated render should succeed");
        assert_eq!(
            renderer.geometry_rebuilds(),
            3,
            "chunk-count change rebuilds exactly once"
        );
        assert_eq!(
            renderer.geometry_uploads(),
            302,
            "51 drawable chunks x 2 buffers on top of the previous 200"
        );
        renderer
            .render_rgba(&more, &camera, SIZE, SIZE)
            .expect("more-chunks re-render should succeed");
        assert_eq!(renderer.geometry_rebuilds(), 3);
        assert_eq!(renderer.geometry_uploads(), 302);
    }

    /// 300-chunk timing evidence (no threshold assertion): prints the
    /// build-inclusive first frame against the cached-frame average.
    /// Run with `--nocapture` to see the numbers. Before geometry
    /// caching this scene rebuilt 600 buffers + bind groups every
    /// frame (~9.5 ms/frame at 64x64 in a debug build); after caching
    /// only the first frame pays the build cost.
    #[test]
    fn three_hundred_chunks_reuses_geometry_and_reports_timing() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: (0..300)
                .map(|i| {
                    let shade = (i % 2) as f32;
                    quad_at(10.0, 5.0, [shade, 0.5, 1.0 - shade], Vec::new(), None)
                })
                .collect(),
            ..Default::default()
        };
        let camera = camera_looking_plus_x();

        let first_start = Instant::now();
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render should succeed");
        let first_frame = first_start.elapsed();
        assert!(
            center(&image)[2] > 180,
            "first-drawn (blue) quad should win at the centre, got {:?}",
            center(&image)
        );

        let cached_start = Instant::now();
        for _ in 0..9 {
            renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("cached render should succeed");
        }
        let cached_nine = cached_start.elapsed();

        println!(
            "300 chunks x10 headless: first frame (incl. geometry build) {:?}, \
             next 9 cached frames {:?} ({:?} avg/frame), geometry_rebuilds={} geometry_uploads={}",
            first_frame,
            cached_nine,
            cached_nine / 9,
            renderer.geometry_rebuilds(),
            renderer.geometry_uploads(),
        );
        assert_eq!(renderer.geometry_rebuilds(), 1);
        assert_eq!(renderer.geometry_uploads(), 600, "300 chunks x 2 buffers");
    }

    // ---------- M7: fog / sky / translucent / water ----------

    /// Pure-CPU: fog factor formula matches noclip `MaterialBase.ts:202`
    /// (`min(saturate(invlerp), maxDensity)` then squared) including
    /// disabled/degenerate guards; fog colour is linearised once on the
    /// CPU; the formula probes reproduce the SHADER_FIDELITY T6 target.
    #[test]
    fn fog_factor_and_uniforms_sanitize_like_the_shader() {
        assert_eq!(fog_factor(5.0, 10.0, 20.0, 1.0), 0.0, "before start");
        assert_eq!(
            fog_factor(15.0, 10.0, 20.0, 1.0),
            0.25,
            "midway 0.5 squared (noclip)"
        );
        assert!(
            (fog_factor(30.0, 10.0, 20.0, 0.8) - 0.64).abs() < 1e-6,
            "min(1, .8) squared"
        );
        assert!(
            (fog_factor(15.0, 10.0, 20.0, 0.8) - 0.25).abs() < 1e-6,
            "midway 0.5 is below max_density .8 -> 0.25"
        );
        assert!(
            (fog_factor(30.0, 10.0, 20.0, 0.5) - 0.25).abs() < 1e-6,
            "cap at .5 before squaring"
        );
        assert_eq!(fog_factor(30.0, 10.0, 20.0, 0.0), 0.0, "density 0 disables");
        assert_eq!(
            fog_factor(9.0, 10.0, 10.0, 1.0),
            0.0,
            "degenerate range, near"
        );
        assert_eq!(
            fog_factor(10.0, 10.0, 10.0, 1.0),
            1.0,
            "degenerate range, at end"
        );

        assert_eq!(size_of::<Uniforms>(), 272, "WGSL uniform struct size");

        let camera = camera_looking_plus_x();
        let disabled = uniforms_for(
            &camera,
            2.0,
            LightingMode::GammaSpace,
            Some(&fog_params(false, [0.0, 0.0, 0.0], 0.0, 10.0)),
            None,
            None,
            0.0,
            2.0,
        );
        assert_eq!(disabled.sky_enabled_pad, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(
            disabled.fog_color_max_density[3], 0.0,
            "disabled -> density 0"
        );
        let enabled = uniforms_for(
            &camera,
            2.0,
            LightingMode::GammaSpace,
            Some(&FogParams {
                enabled: true,
                color: [2.0, -1.0, f32::NAN],
                start: 10.0,
                end: 110.0,
                max_density: 2.0,
            }),
            None,
            None,
            0.0,
            f32::NAN,
        );
        assert_eq!(enabled.sky_enabled_pad, [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(enabled.fog_color_max_density, [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(enabled.fog_start, 10.0);
        assert_eq!(enabled.fog_end, 110.0);
        assert_eq!(enabled.camera_eye_zfar, [0.0, 0.0, 0.0, 1000.0]);

        // Linearised fog colour: display 0.6 -> pow(0.6, 2.2) ≈ 0.3252.
        let linear_fog = uniforms_for(
            &camera,
            1.0,
            LightingMode::Linear,
            Some(&fog_params(true, [0.6, 0.6, 0.6], 10.0, 20.0)),
            None,
            None,
            0.0,
            0.0,
        );
        let fog_lin = 0.6f32.powf(2.2);
        assert!(
            (linear_fog.fog_color_max_density[0] - fog_lin).abs() < 1e-5,
            "fog colour must be linearised on CPU: {:?} vs {fog_lin}",
            linear_fog.fog_color_max_density
        );

        // Formula probe (SHADER_FIDELITY T6): color_lin 0.04, fog γ 0.6,
        // t=0.5 -> factor 0.25 -> mix = 0.1113 -> sRGB byte ~94.
        let mixed = apply_fog_linear(
            [0.04, 0.04, 0.04],
            [fog_lin; 3],
            15.0,
            10.0,
            20.0,
            1.0,
            FogMode::Normal,
        );
        let probe_byte = linear_to_srgb_byte(mixed[0]).round() as u8;
        assert!(
            (93..=95).contains(&probe_byte),
            "T6 formula probe expected byte ~94, got {probe_byte} (linear {:?})",
            mixed[0]
        );
        // Same probe with the old gamma-space mix would be ~106.
        let no_fog = apply_fog_linear(
            [0.04; 3],
            [fog_lin; 3],
            15.0,
            10.0,
            20.0,
            1.0,
            FogMode::Disabled,
        );
        assert_eq!(no_fog, [0.04; 3], "$nofog is an exact no-op");
        let additive = apply_fog_linear(
            [0.04; 3],
            [fog_lin; 3],
            15.0,
            10.0,
            20.0,
            1.0,
            FogMode::Additive,
        );
        assert!(
            (additive[0] - 0.03).abs() < 1e-6,
            "additive fogs to black: {:?}",
            additive
        );

        let none = uniforms_for(
            &camera,
            2.0,
            LightingMode::GammaSpace,
            None,
            None,
            None,
            0.0,
            0.0,
        );
        assert_eq!(none.fog_color_max_density[3], 0.0, "no fog -> density 0");
        // Default water fallback colour is also linearised once.
        assert!((none.fog_color_max_density[0] - 0.45f32.powf(2.2)).abs() < 1e-5);
    }

    /// Pure-CPU: translucent/water flags and sky face indices join the
    /// signature; fog values do not (uniform-only, no geometry rebuild).
    #[test]
    fn m7_signature_tracks_pass_flags_and_sky_faces_but_not_fog() {
        let base = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            textures: vec![solid_texture("test-m7-sig", 255)],
            ..Default::default()
        };
        let signature = scene_signature(&base);

        let mut fogged = base.clone();
        fogged.fog = Some(fog_params(true, [0.0, 0.0, 0.0], 0.0, 10.0));
        assert_eq!(
            signature,
            scene_signature(&fogged),
            "fog values must not enter the signature (no geometry rebuild)"
        );

        let mut translucent = base.clone();
        translucent.chunks[0].translucent = true;
        assert_ne!(signature, scene_signature(&translucent), "translucent flag");

        let mut water = base.clone();
        water.chunks[0].surface = SurfaceKind::Water;
        assert_ne!(signature, scene_signature(&water), "water surface");

        let mut no_fog = base.clone();
        no_fog.chunks[0].fog_mode = FogMode::Disabled;
        assert_ne!(
            signature,
            scene_signature(&no_fog),
            "per-chunk fog mode is baked into vertices (must invalidate)"
        );
        let mut additive = base.clone();
        additive.chunks[0].fog_mode = FogMode::Additive;
        assert_ne!(
            scene_signature(&no_fog),
            scene_signature(&additive),
            "fog mode code distinguishes disabled vs additive"
        );

        let mut sky = base.clone();
        sky.sky = Some(sky_with_faces([Some(0), None, None, None, None, None]));
        assert_ne!(signature, scene_signature(&sky), "sky faces");

        let mut empty_sky = base.clone();
        empty_sky.sky = Some(sky_with_faces([None; 6]));
        assert_eq!(
            signature,
            scene_signature(&empty_sky),
            "an all-None sky draws nothing and must not invalidate"
        );
    }

    #[test]
    fn fog_darkens_distant_flat_and_textured_chunks_and_disabled_is_unchanged() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        // Flat white quad centred 100 units from the eye.
        let flat_scene = |fog: Option<FogParams>| RenderScene {
            chunks: vec![quad_at(100.0, 60.0, [1.0, 1.0, 1.0], Vec::new(), None)],
            fog,
            ..Default::default()
        };

        let image = renderer
            .render_rgba(&flat_scene(None), &camera, SIZE, SIZE)
            .expect("unfogged render should succeed");
        let clear = center(&image);
        assert!(
            clear.iter().take(3).all(|&v| v > 200),
            "unfogged flat white should stay bright, got {clear:?}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 1);

        // Fog start 10 / end 110 at distance 100: t=0.9, squared 0.81
        // toward black -> linear 0.19 -> sRGB byte ~121.
        let image = renderer
            .render_rgba(
                &flat_scene(Some(fog_params(true, [0.0, 0.0, 0.0], 10.0, 110.0))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("fogged render should succeed");
        let fogged = center(&image);
        let expected = linear_to_srgb_byte(0.19).round() as u8;
        assert!(
            fogged
                .iter()
                .take(3)
                .all(|&v| (i32::from(v) - i32::from(expected)).abs() <= 2),
            "distant flat white should darken toward black fog (~{expected}), got {fogged:?}"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "fog-only change must not rebuild geometry"
        );

        // Fog whose range starts beyond the quad: unchanged.
        let image = renderer
            .render_rgba(
                &flat_scene(Some(fog_params(true, [0.0, 0.0, 0.0], 200.0, 300.0))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("near-fog render should succeed");
        let near = center(&image);
        assert!(
            near.iter().take(3).all(|&v| v > 200),
            "fog starting past the surface should leave it unchanged, got {near:?}"
        );

        // Same black fog, disabled: exactly the unfogged look.
        let image = renderer
            .render_rgba(
                &flat_scene(Some(fog_params(false, [0.0, 0.0, 0.0], 0.0, 10.0))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("disabled-fog render should succeed");
        assert_eq!(center(&image), clear, "disabled fog must be unchanged");

        // Textured chunk fogs too (solid white texture, dist 100).
        let textured = RenderScene {
            chunks: vec![quad_at(100.0, 60.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0))],
            textures: vec![solid_color_texture("test-fog-tex", [255, 255, 255, 255])],
            fog: Some(fog_params(true, [0.0, 0.0, 0.0], 10.0, 110.0)),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&textured, &camera, SIZE, SIZE)
            .expect("textured fog render should succeed");
        let px = center(&image);
        let expected = linear_to_srgb_byte(0.19).round() as u8;
        assert!(
            px.iter()
                .take(3)
                .all(|&v| (i32::from(v) - i32::from(expected)).abs() <= 2),
            "distant textured white should darken toward fog (~{expected}), got {px:?}"
        );
    }

    /// GPU (P7/SHADER_FIDELITY T6): squared fog factor + linear mix in
    /// the shared shader helper; `$nofog` leaves the surface untouched;
    /// additive mode fogs toward black instead of the fog colour.
    /// Flat quad colour 0.04 at distance 100, fog γ=0.6, start 50,
    /// end 150, density 1 -> t=0.5 -> squared 0.25 -> linear
    /// mix(0.04, pow(0.6,2.2)=0.3252, 0.25)=0.1113 -> sRGB byte ~94.
    #[test]
    fn fog_probe_matches_noclip_formula_and_honours_nofog_and_additive() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let scene_with = |fog_mode: FogMode, color: [f32; 3]| RenderScene {
            chunks: {
                let mut chunk = quad_at(100.0, 60.0, color, Vec::new(), None);
                chunk.fog_mode = fog_mode;
                vec![chunk]
            },
            fog: Some(FogParams {
                enabled: true,
                color: [0.6, 0.6, 0.6],
                start: 50.0,
                end: 150.0,
                max_density: 1.0,
            }),
            ..Default::default()
        };
        let fog_lin = 0.6f32.powf(2.2);

        // Normal fog, nofog and additive modes on one renderer: each
        // fog_mode change must rebuild cached vertices (signature).
        let normal = renderer
            .render_rgba(&scene_with(FogMode::Normal, [0.04; 3]), &camera, SIZE, SIZE)
            .expect("normal fog render");
        let nofog = renderer
            .render_rgba(
                &scene_with(FogMode::Disabled, [0.04; 3]),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("nofog render");
        let additive = renderer
            .render_rgba(
                &scene_with(FogMode::Additive, [0.04; 3]),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("additive fog render");

        let normal_px = center(&normal)[0];
        let nofog_px = center(&nofog)[0];
        let additive_px = center(&additive)[0];
        println!(
            "fog probe evidence: normal={normal_px}, nofog={nofog_px}, additive={additive_px}"
        );
        let expected_normal = linear_to_srgb_byte(0.04 * 0.75 + fog_lin * 0.25).round() as u8;
        assert!(
            (i32::from(normal_px) - i32::from(expected_normal)).abs() <= 1,
            "T6 normal fog centre byte {normal_px} should match linear squared-factor formula {expected_normal}"
        );
        assert!(
            (92..=96).contains(&normal_px),
            "T6 fog probe expected ~94 (docs target), got {normal_px}"
        );
        let expected_nofog = linear_to_srgb_byte(0.04).round() as u8;
        assert!(
            (i32::from(nofog_px) - i32::from(expected_nofog)).abs() <= 1,
            "$nofog must leave colour untouched: got {nofog_px}, want ~{expected_nofog}"
        );
        let expected_additive = linear_to_srgb_byte(0.04 * 0.75).round() as u8;
        assert!(
            (i32::from(additive_px) - i32::from(expected_additive)).abs() <= 1,
            "additive fog must mix toward black: got {additive_px}, want ~{expected_additive}"
        );
        assert!(
            additive_px < nofog_px,
            "additive mode must darken more than $nofog: additive {additive_px}, nofog {nofog_px}"
        );
        assert!(
            renderer.geometry_rebuilds() >= 3,
            "fog_mode changes must rebuild cached vertex data"
        );

        // Textured pipeline also carries the fog_mode vertex attr: a
        // textured chunk tinted to linear 0.04 with $nofog keeps the
        // same unfogged byte.
        let mut tex_chunk = quad_at(100.0, 60.0, [1.0; 3], quad_uvs(), Some(0));
        tex_chunk.tint = Some([0.04; 3]);
        tex_chunk.fog_mode = FogMode::Disabled;
        let textured = RenderScene {
            chunks: vec![tex_chunk],
            textures: vec![solid_texture("test-fog-nofog-tex", 255)],
            fog: Some(FogParams {
                enabled: true,
                color: [0.6, 0.6, 0.6],
                start: 50.0,
                end: 150.0,
                max_density: 1.0,
            }),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&textured, &camera, SIZE, SIZE)
            .expect("textured nofog render");
        let tex_px = center(&image)[0];
        assert!(
            (i32::from(tex_px) - i32::from(expected_nofog)).abs() <= 1,
            "textured $nofog must leave colour untouched: got {tex_px}, want ~{expected_nofog}"
        );
    }

    #[test]
    fn sky_faces_show_solid_colours_by_direction_and_opaque_occludes() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // rt red, lf green, bk blue, ft yellow, up magenta, dn cyan.
        let faces: [Option<u32>; 6] = [Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)];
        let textures = vec![
            solid_color_texture("sky-rt", [255, 0, 0, 255]),
            solid_color_texture("sky-lf", [0, 255, 0, 255]),
            solid_color_texture("sky-bk", [0, 0, 255, 255]),
            solid_color_texture("sky-ft", [255, 255, 0, 255]),
            solid_color_texture("sky-up", [255, 0, 255, 255]),
            solid_color_texture("sky-dn", [0, 255, 255, 255]),
        ];
        let scene = RenderScene {
            textures: textures.clone(),
            sky: Some(sky_with_faces(faces)),
            ..Default::default()
        };
        let cases: [(Vec3, Vec3, [u8; 3], &str); 6] = [
            (Vec3::X, Vec3::Z, [255, 0, 0], "+X should show rt (red)"),
            (
                Vec3::NEG_X,
                Vec3::Z,
                [0, 255, 0],
                "-X should show lf (green)",
            ),
            (Vec3::Y, Vec3::Z, [0, 0, 255], "+Y should show bk (blue)"),
            (
                Vec3::NEG_Y,
                Vec3::Z,
                [255, 255, 0],
                "-Y should show ft (yellow)",
            ),
            (
                Vec3::Z,
                Vec3::Y,
                [255, 0, 255],
                "+Z should show up (magenta)",
            ),
            (
                Vec3::NEG_Z,
                Vec3::Y,
                [0, 255, 255],
                "-Z should show dn (cyan)",
            ),
        ];
        for (forward, up, expected, label) in cases {
            let image = renderer
                .render_rgba(&scene, &camera_with(forward, up), SIZE, SIZE)
                .expect("sky render should succeed");
            let px = center(&image);
            for channel in 0..3 {
                if expected[channel] > 0 {
                    assert!(
                        px[channel] > 180,
                        "{label}: channel {channel} should be >180, got {px:?}"
                    );
                } else {
                    assert!(
                        px[channel] < 80,
                        "{label}: channel {channel} should be <80, got {px:?}"
                    );
                }
            }
        }

        // No depth leakage: an opaque black quad in front of the +X
        // face stays black at the centre while corners show sky red.
        let occluded = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [0.0, 0.0, 0.0])],
            textures,
            sky: Some(sky_with_faces(faces)),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&occluded, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("occluded sky render should succeed");
        let centre = center(&image);
        assert!(
            centre.iter().take(3).all(|&v| v < 40),
            "opaque geometry must occlude the sky, centre = {centre:?}"
        );
        assert_dominant(pixel(&image, 0, 0), 0, "corner should stay sky rt (red)");
    }

    #[test]
    fn sky_labelled_faces_are_not_mirrored() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Same labelled texture on rt/lf/up; other faces reuse it too
        // (only the looked-at face is sampled here).
        let textures: Vec<TextureData> = (0..6)
            .map(|i| labelled_texture(&format!("sky-label-{i}")))
            .collect();
        let scene = RenderScene {
            textures,
            sky: Some(sky_with_faces([
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
            ])),
            ..Default::default()
        };
        // Sample inside each quadrant (NDC about +/-0.5).
        let (lo, hi) = (16, 48);
        let check = |renderer: &mut Renderer, forward: Vec3, up: Vec3, label: &str| {
            let image = renderer
                .render_rgba(&scene, &camera_with(forward, up), SIZE, SIZE)
                .unwrap_or_else(|e| panic!("{label}: render should succeed, got {e:?}"));
            let tl = pixel(&image, lo, lo);
            assert!(
                tl[0] > 180 && tl[1] < 80 && tl[2] < 80,
                "{label}: screen top-left should be texture TL (red), got {tl:?}"
            );
            let tr = pixel(&image, hi, lo);
            assert!(
                tr[1] > 180 && tr[0] < 80 && tr[2] < 80,
                "{label}: screen top-right should be texture TR (green), got {tr:?}"
            );
            let bl = pixel(&image, lo, hi);
            assert!(
                bl[2] > 180 && bl[0] < 80 && bl[1] < 80,
                "{label}: screen bottom-left should be texture BL (blue), got {bl:?}"
            );
            let br = pixel(&image, hi, hi);
            assert!(
                br.iter().take(3).all(|&v| v > 180),
                "{label}: screen bottom-right should be texture BR (white), got {br:?}"
            );
        };
        check(&mut renderer, Vec3::X, Vec3::Z, "rt (+X, up +Z)");
        check(&mut renderer, Vec3::NEG_X, Vec3::Z, "lf (-X, up +Z)");
        check(&mut renderer, Vec3::Y, Vec3::Z, "bk (+Y, up +Z)");
        check(&mut renderer, Vec3::NEG_Y, Vec3::Z, "ft (-Y, up +Z)");
        // M7b seam fix (noclip plane bases): the up face's screen-up is
        // -X and the dn face's is +X, NOT the naive face-centred
        // choices (+Y for both) the old shader used. Viewing each face
        // with its true basis as camera up must show the label
        // unmirrored (TL red / TR green / BL blue / BR white).
        check(&mut renderer, Vec3::Z, Vec3::NEG_X, "up (+Z, up -X)");
        check(&mut renderer, Vec3::NEG_Z, Vec3::X, "dn (-Z, up +X)");
    }

    #[test]
    fn translucent_blends_sorts_back_to_front_and_respects_depth_and_alpha_test() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();

        // White alpha-128 panel over a blue backdrop: centre is a
        // blend (not opaque white, not blue).
        let mut panel = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0));
        panel.translucent = true;
        let scene = RenderScene {
            chunks: vec![
                quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                panel,
            ],
            textures: vec![solid_color_texture("trans-panel", [255, 255, 255, 128])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("translucent render should succeed");
        let px = center(&image);
        assert!(
            (150..=230).contains(&px[0]) && px[2] > 200,
            "alpha-128 white over blue should blend to light blue, got {px:?}"
        );

        // Alpha test still discards in the translucent pass: a fully
        // transparent texel with a threshold shows the backdrop pure.
        let mut cutout_panel = quad_at(10.0, 5.0, [1.0, 0.0, 0.0], quad_uvs(), Some(0));
        cutout_panel.translucent = true;
        cutout_panel.alpha_test = Some(0.5);
        let scene = RenderScene {
            chunks: vec![
                quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                cutout_panel,
            ],
            textures: vec![solid_color_texture("trans-cutout", [255, 0, 0, 0])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("translucent alpha-test render should succeed");
        let px = center(&image);
        assert!(
            px[2] > 200 && px[0] < 80,
            "alpha-tested translucent texel should discard to blue backdrop, got {px:?}"
        );

        // Back-to-front sort: scene lists the near (green) panel
        // first, but the far (red) panel must blend first, giving
        // G > R at the centre (the reverse order gives R > G).
        let mut near = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(1));
        near.translucent = true;
        let mut far = quad_at(20.0, 10.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0));
        far.translucent = true;
        let scene = RenderScene {
            chunks: vec![
                quad_at(30.0, 15.0, [1.0, 1.0, 1.0], Vec::new(), None),
                near,
                far,
            ],
            textures: vec![
                solid_color_texture("trans-far-red", [255, 0, 0, 128]),
                solid_color_texture("trans-near-green", [0, 255, 0, 128]),
            ],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("sorted translucent render should succeed");
        let px = center(&image);
        assert!(
            i32::from(px[1]) > i32::from(px[0]) + 10,
            "far-to-near blending over white should give G > R, got {px:?}"
        );

        // An opaque chunk in front still occludes the translucent pass.
        let mut behind = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0));
        behind.translucent = true;
        let scene = RenderScene {
            chunks: vec![behind, quad_at(5.0, 2.5, [0.0, 0.0, 0.0], Vec::new(), None)],
            textures: vec![solid_color_texture("trans-panel", [255, 255, 255, 128])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("occluded translucent render should succeed");
        let px = center(&image);
        assert!(
            px.iter().take(3).all(|&v| v < 40),
            "opaque front quad must occlude translucent behind it, got {px:?}"
        );
    }

    #[test]
    fn water_refracts_scene_copy_and_tolerates_missing_sky_faces() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();

        // Textured water (surface=Water, translucent flag left false)
        // over a blue backdrop, with a sky whose faces are all None:
        // must render (no panic). M7b: the water samples the scene
        // copy, so the blue backdrop shows through tinted at alpha
        // 0.85 — strongly blue, NOT the old M7 white fresnel blend
        // and NOT black.
        let mut water = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0));
        water.surface = SurfaceKind::Water;
        let scene = RenderScene {
            chunks: vec![
                quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                water,
            ],
            textures: vec![solid_color_texture("water-tex", [255, 255, 255, 255])],
            sky: Some(sky_with_faces([None; 6])),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("water render should succeed");
        let px = center(&image);
        assert!(
            px[2] > 180 && px[0] < 100,
            "facing water should refract the blue backdrop (visible, tinted, not black/white), got {px:?}"
        );
        assert!(
            px[2] > 120,
            "refracted backdrop must not go black, got {px:?}"
        );

        // Flat water (no texture) refracts the same way.
        let mut flat_water = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], Vec::new(), None);
        flat_water.surface = SurfaceKind::Water;
        let scene = RenderScene {
            chunks: vec![
                quad_at(20.0, 10.0, [0.0, 0.0, 1.0], Vec::new(), None),
                flat_water,
            ],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("flat water render should succeed");
        let px = center(&image);
        assert!(
            px[2] > 180 && px[0] < 100,
            "flat facing water should refract the blue backdrop, got {px:?}"
        );
    }

    // ---------- M7b: terrain blend (WorldVertexTransition) ----------

    /// Pure-CPU: blend sanitizing defaults missing/short/non-finite
    /// weights to 0 and clamps the rest, like the shader-side clamp;
    /// the signature tracks texture2 routing and blend
    /// length/values (so changing either rebuilds geometry/bind
    /// groups per task 4).
    #[test]
    fn blend_value_sanitizes_and_signature_tracks_blend_and_texture2() {
        let chunk = MeshChunk {
            blend: vec![0.5, 2.0, f32::NAN, -1.0],
            ..Default::default()
        };
        assert_eq!(blend_value(&chunk, 0), 0.5);
        assert_eq!(blend_value(&chunk, 1), 1.0, "clamped to 1");
        assert_eq!(blend_value(&chunk, 2), 0.0, "NaN -> 0");
        assert_eq!(blend_value(&chunk, 3), 0.0, "clamped to 0");
        assert_eq!(blend_value(&chunk, 4), 0.0, "short blend -> 0");

        let base = RenderScene {
            chunks: vec![blended_quad(None, None)],
            textures: vec![
                solid_color_texture_2x2("test-blend-sig-base", [255, 0, 0, 255]),
                solid_color_texture_2x2("test-blend-sig-second", [0, 0, 255, 255]),
            ],
            ..Default::default()
        };
        let signature = scene_signature(&base);

        let mut routed = base.clone();
        routed.chunks[0].texture2 = Some(1);
        assert_ne!(signature, scene_signature(&routed), "texture2 routing");

        let mut weighted = base.clone();
        weighted.chunks[0].blend = vec![0.25];
        assert_ne!(signature, scene_signature(&weighted), "blend present");

        let weighted_signature = scene_signature(&weighted);
        let mut reweighted = weighted.clone();
        reweighted.chunks[0].blend[0] = 0.75;
        assert_ne!(
            weighted_signature,
            scene_signature(&reweighted),
            "blend value change at equal length"
        );

        let mut shortened = weighted.clone();
        shortened.chunks[0].blend.clear();
        assert_ne!(
            weighted_signature,
            scene_signature(&shortened),
            "blend length"
        );
    }

    /// GPU: 2x2 red base + 2x2 blue texture2 — blend 0 is red, blend 1
    /// is blue, blend 0.5 is the linear half-mix (≈188 per channel in
    /// sRGB for the mixed 0.5). Sequential renders on one renderer
    /// also prove the blend/texture2 signature rebuilds between them.
    #[test]
    fn terrain_blend_mixes_base_toward_texture2() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();

        let image = renderer
            .render_rgba(
                &blend_scene(blended_quad(Some(0.0), Some(1))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("blend-0 render should succeed");
        let px = center(&image);
        assert!(
            px[0] > 180 && px[1] < 80 && px[2] < 80,
            "blend 0 should show the red base, got {px:?}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 1);

        let image = renderer
            .render_rgba(
                &blend_scene(blended_quad(Some(1.0), Some(1))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("blend-1 render should succeed");
        let px = center(&image);
        assert!(
            px[2] > 180 && px[0] < 80 && px[1] < 80,
            "blend 1 should show the blue texture2, got {px:?}"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            2,
            "blend value change must rebuild the baked attribute"
        );

        let image = renderer
            .render_rgba(
                &blend_scene(blended_quad(Some(0.5), Some(1))),
                &camera,
                SIZE,
                SIZE,
            )
            .expect("blend-0.5 render should succeed");
        let px = center(&image);
        assert!(
            (140..=220).contains(&px[0]) && (140..=220).contains(&px[2]) && px[1] < 80,
            "blend 0.5 should be roughly half red / half blue, got {px:?}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 3);
    }

    /// GPU: with no usable texture2 (absent or out of range) or empty
    /// blend weights, the base texture renders unchanged — the
    /// texture2 slot binds the base view and blend 0 never samples it.
    #[test]
    fn blend_without_texture2_or_empty_blend_shows_base() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let cases: [(&str, MeshChunk); 3] = [
            ("blend 1, texture2 absent", blended_quad(Some(1.0), None)),
            (
                "blend 1, texture2 out of range",
                blended_quad(Some(1.0), Some(99)),
            ),
            ("empty blend, texture2 present", blended_quad(None, Some(1))),
        ];
        for (label, chunk) in cases {
            let image = renderer
                .render_rgba(&blend_scene(chunk), &camera, SIZE, SIZE)
                .unwrap_or_else(|e| panic!("{label}: render should succeed, got {e:?}"));
            let px = center(&image);
            assert!(
                px[0] > 180 && px[1] < 80 && px[2] < 80,
                "{label}: should show the red base unchanged, got {px:?}"
            );
        }
    }

    // ---------- M7b: sun disc / tonemap exposure / sky seam ----------

    /// Pure-CPU: exposure sanitizing (None/non-finite -> 1.0, clamp
    /// 0.1..10), sun sanitizing (direction normalized, size clamped
    /// to a 0.1..10 degree diameter, degenerate direction disabled),
    /// the depth linearisation endpoints, and sun/tonemap staying out
    /// of the scene signature (uniform-only, no geometry rebuild).
    #[test]
    fn sun_tonemap_sanitize_and_depth_linearize_like_the_shaders() {
        let tonemap = |exposure: f32| TonemapDesc {
            exposure,
            percent_target: 0.6,
            min_log_lum: -2.0,
            max_log_lum: 2.0,
            rate: 1.0,
            bloom_scale: 1.0,
        };
        assert_eq!(exposure_for(None), 1.0);
        assert_eq!(exposure_for(Some(&tonemap(2.0))), 2.0);
        assert_eq!(exposure_for(Some(&tonemap(100.0))), 10.0, "clamped high");
        assert_eq!(exposure_for(Some(&tonemap(0.001))), 0.1, "clamped low");
        assert_eq!(exposure_for(Some(&tonemap(f32::NAN))), 1.0);
        assert_eq!(exposure_for(Some(&tonemap(f32::INFINITY))), 1.0);

        let sun = SunDesc {
            direction: [2.0, 0.0, 0.0],
            color: [1.0, 0.5, -1.0],
            size: 4.0,
        };
        let uniforms = sun_uniforms(Some(&sun));
        assert_eq!(uniforms.enabled, 1.0);
        assert_eq!(uniforms.direction_cos_outer[0], 1.0, "direction normalized");
        // 4-degree diameter -> 2-degree outer radius, 1.6-degree inner.
        assert!((uniforms.direction_cos_outer[3] - 0.1f32.to_radians().cos()).abs() < 1e-6);
        assert!((uniforms.color_cos_inner[3] - 0.08f32.to_radians().cos()).abs() < 1e-6);
        assert_eq!(uniforms.color_cos_inner[2], 0.0, "colour clamped to [0,1]");

        let huge = sun_uniforms(Some(&SunDesc { size: 90.0, ..sun }));
        assert!(
            (huge.direction_cos_outer[3] - 2.25f32.to_radians().cos()).abs() < 1e-6,
            "size 90 -> 4.5-degree diameter disc"
        );
        assert_eq!(
            sun_uniforms(Some(&SunDesc {
                direction: [0.0, 0.0, 0.0],
                ..sun
            }))
            .enabled,
            0.0,
            "zero direction disables the disc"
        );
        assert_eq!(sun_uniforms(None).enabled, 0.0);

        // Depth linearisation: 0 -> znear, 1 -> zfar, monotone between.
        assert!((linearize_view_depth(0.0, 0.1, 1000.0) - 0.1).abs() < 1e-5);
        assert!((linearize_view_depth(1.0, 0.1, 1000.0) - 1000.0).abs() < 1e-3);
        let mid = linearize_view_depth(0.5, 0.1, 1000.0);
        assert!(mid > 0.1 && mid < 1000.0, "mid depth {mid} inside range");

        // Sun/tonemap are uniform-only data: neither may enter the
        // signature (fog-style no-rebuild guarantee).
        let base = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        let signature = scene_signature(&base);
        let mut with_sun = base.clone();
        with_sun.sun = Some(sun);
        with_sun.tonemap = Some(tonemap(2.0));
        assert_eq!(
            signature,
            scene_signature(&with_sun),
            "sun/tonemap changes must not rebuild the cache"
        );
    }

    /// GPU: red sun disc centered when looking at it, absent when
    /// looking away, offset to the expected screen position for a
    /// tilted direction, and occluded by opaque geometry.
    #[test]
    fn sun_disc_visible_at_expected_position_and_absent_looking_away() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let make_scene = |direction: [f32; 3]| RenderScene {
            sun: Some(SunDesc {
                direction,
                color: [1.0, 0.0, 0.0],
                size: 200.0,
            }),
            ..Default::default()
        };

        // Baseline: no sun -> clear colour at the centre.
        let baseline = renderer
            .render_rgba(
                &RenderScene::default(),
                &camera_looking_plus_x(),
                SIZE,
                SIZE,
            )
            .expect("baseline render should succeed");
        let clear = center(&baseline);

        // Looking straight at the sun (+X): centre gains strong red.
        let image = renderer
            .render_rgba(
                &make_scene([1.0, 0.0, 0.0]),
                &camera_looking_plus_x(),
                SIZE,
                SIZE,
            )
            .expect("sun render should succeed");
        let px = center(&image);
        assert!(
            px[0] > clear[0] + 60 && px[0] > 180,
            "sun disc should add red at the centre, got {px:?} over clear {clear:?}"
        );
        assert!(
            px[1] < 120 && px[2] < 160,
            "red sun over blue-grey clear should stay red-dominant, got {px:?}"
        );

        // Corner stays clear (disc is ~11 px across at 10 degrees).
        let corner = pixel(&image, 0, 0);
        assert_eq!(corner, clear, "sun corner should stay at the clear colour");

        // Looking away (-X): additive zero everywhere -> exact clear.
        let away = renderer
            .render_rgba(
                &make_scene([1.0, 0.0, 0.0]),
                &test_camera(Vec3::NEG_X),
                SIZE,
                SIZE,
            )
            .expect("looking-away render should succeed");
        assert_eq!(center(&away), clear, "sun behind the camera must be absent");

        // Tilted sun: direction (1, -0.18, 0.18) normalizes to a ray
        // whose screen-right component is +0.18 (right is -Y when
        // looking down +X) and screen-up +0.18, i.e. NDC about
        // (+0.30, +0.30) -> pixel about (42, 22). That pixel should be
        // sun-red while the centre (about 14 px from the disc centre,
        // outside its ~5-degree radius) is not.
        let tilted = renderer
            .render_rgba(
                &make_scene([1.0, -0.18, 0.18]),
                &camera_looking_plus_x(),
                SIZE,
                SIZE,
            )
            .expect("tilted sun render should succeed");
        let spot = pixel(&tilted, 42, 22);
        assert!(
            spot[0] > 160 && spot[0] > spot[2] + 40,
            "tilted sun should be at pixel ~(42,22), got {spot:?}"
        );
        let centre = center(&tilted);
        assert!(
            centre[0] < spot[0],
            "centre should be off-disc for the tilted sun: centre {centre:?} vs spot {spot:?}"
        );

        // Occlusion: an opaque black triangle in front hides the disc
        // at the centre (far-plane-only depth test).
        let mut occluded = make_scene([1.0, 0.0, 0.0]);
        occluded.chunks = vec![triangle_at(10.0, 3.0, [0.0, 0.0, 0.0])];
        let image = renderer
            .render_rgba(&occluded, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("occluded sun render should succeed");
        let px = center(&image);
        assert!(
            px.iter().take(3).all(|&v| v < 40),
            "opaque geometry must occlude the sun disc, centre = {px:?}"
        );
    }

    /// GPU: exposure 2.0 doubles linear brightness and 0.5 halves it
    /// (mid-grey flat quad, decoded back to linear), with no geometry
    /// rebuild between the three renders.
    #[test]
    fn exposure_doubles_and_halves_linear_brightness_without_rebuild() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = |exposure: Option<f32>| RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.25, 0.25, 0.25], Vec::new(), None)],
            tonemap: exposure.map(|exposure| TonemapDesc {
                exposure,
                percent_target: 0.6,
                min_log_lum: 0.0,
                max_log_lum: 0.0,
                rate: 0.0,
                bloom_scale: 1.0,
            }),
            ..Default::default()
        };

        let base_image = renderer
            .render_rgba(&make_scene(None), &camera, SIZE, SIZE)
            .expect("no-tonemap render should succeed");
        let base = centre_linear(&base_image);
        assert!(
            (0.20..=0.30).contains(&base),
            "unexposed 0.25 quad should read ~0.25 linear, got {base}"
        );
        assert_eq!(renderer.geometry_rebuilds(), 1);

        let image2x = renderer
            .render_rgba(&make_scene(Some(2.0)), &camera, SIZE, SIZE)
            .expect("exposure-2 render should succeed");
        let doubled = centre_linear(&image2x);
        let ratio2 = doubled / base;
        assert!(
            (1.7..=2.3).contains(&ratio2),
            "exposure 2.0 should double linear brightness, got ratio {ratio2} (base {base}, doubled {doubled})"
        );

        let image_half = renderer
            .render_rgba(&make_scene(Some(0.5)), &camera, SIZE, SIZE)
            .expect("exposure-0.5 render should succeed");
        let halved = centre_linear(&image_half);
        let ratio_half = halved / base;
        assert!(
            (0.35..=0.65).contains(&ratio_half),
            "exposure 0.5 should halve linear brightness, got ratio {ratio_half} (base {base}, halved {halved})"
        );

        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "tonemap-only changes must not rebuild geometry"
        );
    }

    // ---------- W10: auto-exposure (P22) / bloom (P23) / LUT (P24) ----------

    #[test]
    fn auto_exposure_formula_bounds_percentile_and_adaptation() {
        let desc = |percent_target: f32, min_log: f32, max_log: f32, rate: f32| TonemapDesc {
            exposure: 1.0,
            percent_target,
            min_log_lum: min_log,
            max_log_lum: max_log,
            rate,
            bloom_scale: 1.0,
        };

        // Default HL2 band [-8, -1] with percent 0.5 allows exposure 1..10
        // (upper end clamped by the global 10.0 exposure ceiling).
        let (lo, hi) = post::exposure_bounds(&desc(0.5, -8.0, -1.0, 1.0));
        assert!((lo - 1.0).abs() < 1e-5, "lo {lo}");
        assert!((hi - 10.0).abs() < 1e-5, "hi {hi}");

        // Runtime exposure limits [0.25, 1.5] map into the log-luminance
        // band [percent/max, percent/min] and recover the same exposure range.
        let mapped = desc(0.5, (0.5f32 / 1.5).log2(), (0.5f32 / 0.25).log2(), 1.0);
        let (lo, hi) = post::exposure_bounds(&mapped);
        assert!((lo - 0.25).abs() < 1e-3, "mapped lo {lo}");
        assert!((hi - 1.5).abs() < 1e-3, "mapped hi {hi}");

        // Histogram percentile: 4096 samples in the log2(-1.0..-0.9375)
        // bucket (bucket 112 of 256 over [-8, 8]); the 98th percentile lies
        // at the bright upper edge of that bucket (2^-0.9375 ≈ 0.5221) and
        // the median in the same bucket.
        let mut buckets = [0u32; HISTOGRAM_BUCKETS];
        buckets[112] = 4096;
        let p98 = post::percentile_luminance(&buckets, 0.02).expect("percentile");
        assert!(p98 > 0.5 && p98 <= 2.0f32.powf(-0.9375) + 1e-4, "p98 {p98}");
        let median = post::percentile_luminance(&buckets, 0.5).expect("median");
        assert!(median > 0.5 && median <= p98 + 1e-6);
        assert!(post::percentile_luminance(&[0u32; HISTOGRAM_BUCKETS], 0.5).is_none());

        // Goal: a 0.25-luminance scene with target 0.5 wants ~2x exposure.
        let goal_desc = desc(0.5, -4.0, 2.0, 1.0);
        let goal = post::auto_exposure_goal(&goal_desc, 0.25, 0.25);
        assert!((goal - 2.0).abs() < 1e-4, "goal {goal}");
        // Clamps: very dark hits upper exposure bound (percent/2^-4 = 8);
        // very bright hits lower bound (percent/2^2 = 0.125).
        assert!((post::auto_exposure_goal(&goal_desc, 1e-4, 1e-4) - 8.0).abs() < 1e-4);
        assert!((post::auto_exposure_goal(&goal_desc, 100.0, 100.0) - 0.125).abs() < 1e-4);
        // Secondary median floor overrides when the median is very dark.
        assert!((post::auto_exposure_goal(&goal_desc, 0.5, 0.001) - 8.0).abs() < 1e-4);

        // Adaptation is monotone, holds for rate/dt <= 0, and snaps for a
        // large time step; sanitizing bounds swaps reversed/NaN inputs.
        let next = post::adapt_exposure(1.0, 2.0, 1.0, 1.0 / 60.0);
        assert!(next > 1.0 && next < 2.0, "next {next}");
        assert_eq!(post::adapt_exposure(1.0, 2.0, 0.0, 1.0), 1.0);
        assert_eq!(post::adapt_exposure(1.0, 2.0, 1.0, 0.0), 1.0);
        assert!((post::adapt_exposure(1.0, 2.0, 1.0, 60.0) - 2.0).abs() < 1e-3);
        assert_eq!(post::sanitize_log_lum_bounds(2.0, -4.0), (-4.0, 2.0));
        assert_eq!(
            post::sanitize_log_lum_bounds(f32::NAN, f32::INFINITY),
            (-8.0, -1.0)
        );
        assert_eq!(post::sanitize_percent_target(f32::NAN), 0.5);
        assert_eq!(post::bloom_scale_for(None), 0.0);
        assert_eq!(
            post::bloom_scale_for(Some(&desc(0.5, -8.0, -1.0, 1.3))),
            1.0
        );
    }

    /// GPU: the histogram compute pass meters the linear HDR scene, the
    /// adaptive exposure brightens a dark scene toward `percent_target`
    /// over time, clamps at the exposure limit, and disabling auto-exposure
    /// returns to deterministic fixed exposure.
    #[test]
    fn gpu_auto_exposure_adapts_meters_and_clamps() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let full_quad = |color: [f32; 3]| RenderScene {
            chunks: vec![quad_at(10.0, 9.0, color, Vec::new(), None)],
            tonemap: Some(TonemapDesc {
                exposure: 1.0,
                percent_target: 0.5,
                min_log_lum: -4.0,
                max_log_lum: 2.0,
                rate: 2.0,
                bloom_scale: 0.0,
            }),
            ..Default::default()
        };
        let scene = full_quad([0.25, 0.25, 0.25]);
        renderer.set_auto_exposure(true);
        renderer.set_frame_dt(0.25);

        let first = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("auto-exposure render");
        // First frame renders with the seeded fixed exposure (1.0) and then
        // adapts from the GPU histogram; the meter saw 4096 samples.
        let histogram = renderer
            .last_luminance_histogram()
            .expect("gpu histogram readback");
        assert_eq!(
            histogram.iter().sum::<u32>(),
            post::HISTOGRAM_GRID * post::HISTOGRAM_GRID
        );
        let goal = renderer.last_auto_exposure_goal().expect("goal");
        assert!(goal > 1.85 && goal <= 2.01, "goal {goal}");
        assert!(
            (centre_linear(&first) - 0.25).abs() < 0.02,
            "first frame uses initial exposure 1.0"
        );
        let after_first = renderer.current_exposure();
        assert!(after_first > 1.0 && after_first <= goal + 1e-3);

        let mut last = first;
        for _ in 0..40 {
            last = renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("adaptive frame");
        }
        let settled = renderer.current_exposure();
        assert!(
            (settled - goal).abs() < 0.08 * goal,
            "exposure settles: {settled} vs goal {goal}"
        );
        let bright = centre_linear(&last);
        assert!(
            (0.42..=0.55).contains(&bright),
            "settled brightness {bright} near 0.5 target"
        );

        // Very dark scene drives the goal to the upper bound (percent / 2^-4 = 8)
        // and the exposure clamps there even with a fast rate.
        let dark = RenderScene {
            chunks: vec![quad_at(10.0, 9.0, [0.0005; 3], Vec::new(), None)],
            tonemap: Some(TonemapDesc {
                exposure: 1.0,
                percent_target: 0.5,
                min_log_lum: -4.0,
                max_log_lum: 2.0,
                rate: 50.0,
                bloom_scale: 0.0,
            }),
            ..Default::default()
        };
        let _ = renderer
            .render_rgba(&dark, &camera, SIZE, SIZE)
            .expect("dark frame");
        let dark_goal = renderer.last_auto_exposure_goal().expect("dark goal");
        assert!((dark_goal - 8.0).abs() < 0.01, "dark goal {dark_goal}");
        for _ in 0..5 {
            let _ = renderer
                .render_rgba(&dark, &camera, SIZE, SIZE)
                .expect("dark adaptive frame");
        }
        let clamped = renderer.current_exposure();
        assert!((clamped - 8.0).abs() < 0.05, "clamped exposure {clamped}");

        // Disabling adaptation restores deterministic fixed exposure.
        renderer.set_auto_exposure(false);
        let image_a = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("fixed frame a");
        let image_b = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("fixed frame b");
        assert_eq!(image_a, image_b, "fixed exposure renders are deterministic");
        assert!(
            (centre_linear(&image_a) - 0.25).abs() < 0.02,
            "fixed exposure returns to 1.0"
        );
        assert!(renderer.last_auto_exposure_goal().is_none());
    }

    /// GPU: bloom is HDR-gated (dim surfaces are byte-identical with bloom
    /// on/off), a bright highlight bleeds into neighbouring dark pixels, and
    /// `bloom_scale` scales the contribution.
    #[test]
    fn gpu_bloom_threshold_gates_and_scales_hl2_style() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let scene = |highlight: [f32; 3], bloom_scale: f32| RenderScene {
            chunks: vec![
                quad_at(10.0, 9.0, [0.0, 0.0, 0.0], Vec::new(), None),
                quad_at(5.0, 0.5, highlight, Vec::new(), None),
            ],
            tonemap: Some(TonemapDesc {
                exposure: 1.0,
                percent_target: 0.5,
                min_log_lum: -4.0,
                max_log_lum: 2.0,
                rate: 1.0,
                bloom_scale,
            }),
            ..Default::default()
        };
        let probe = |image: &[u8]| -> [u8; 4] { pixel(image, SIZE / 2, SIZE / 2 - 11) };

        // Below the HDR threshold (linear luminance 0.5 < 1.0): bloom is a
        // no-op and byte-identical to bloom disabled.
        let dim_off = renderer
            .render_rgba(&scene([0.5; 3], 0.0), &camera, SIZE, SIZE)
            .expect("dim bloom off");
        let dim_on = renderer
            .render_rgba(&scene([0.5; 3], 1.0), &camera, SIZE, SIZE)
            .expect("dim bloom on");
        assert_eq!(dim_off, dim_on, "dim scene must not bloom");

        let bright_off = renderer
            .render_rgba(&scene([4.0; 3], 0.0), &camera, SIZE, SIZE)
            .expect("bright bloom off");
        let bright_on = renderer
            .render_rgba(&scene([4.0; 3], 1.0), &camera, SIZE, SIZE)
            .expect("bright bloom on");
        let bright_more = renderer
            .render_rgba(&scene([4.0; 3], 2.0), &camera, SIZE, SIZE)
            .expect("bright bloom 2x");
        let off = probe(&bright_off);
        let on = probe(&bright_on);
        let more = probe(&bright_more);
        assert!(
            off[..3].iter().all(|&v| v <= 2),
            "dark background without bloom should be near black, got {off:?}"
        );
        assert!(
            on[0] > off[0] + 4,
            "bright HDR highlight should bloom into dark neighbour: off {off:?} on {on:?}"
        );
        assert!(
            more[0] > on[0] + 2,
            "bloom_scale 2.0 should add more than 1.0: on {on:?} 2x {more:?}"
        );
        assert_eq!(center(&bright_on)[3], 255, "bloom output stays opaque");
    }

    /// GPU: a synthetic colour-correction LUT applies in display space with
    /// weight blending, identity fallback when absent/disabled, and the
    /// texture upload is cached across weight-only changes.
    #[test]
    fn gpu_color_correction_lut_applies_weighted_with_identity_fallback() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let base_scene = RenderScene {
            chunks: vec![quad_at(10.0, 9.0, [0.2, 0.4, 0.8], Vec::new(), None)],
            ..Default::default()
        };
        let base = renderer
            .render_rgba(&base_scene, &camera, SIZE, SIZE)
            .expect("no-LUT base");
        let base_px = center(&base);
        assert!(
            base_px[2] > base_px[1] && base_px[1] > base_px[0],
            "blue-dominant base before LUT: {base_px:?}"
        );

        // Constant-red 32^3 LUT forces any input to pure red at weight 1.
        let red_lut = engine_core::scene::ColorCorrectionLut {
            size: 32,
            rgba8: [255u8, 0, 0, 255].repeat(32 * 32 * 32),
        };
        let lut_scene =
            |enabled: bool, weight: f32, lut: engine_core::scene::ColorCorrectionLut| RenderScene {
                color_correction: Some(engine_core::scene::ColorCorrectionDesc {
                    filename: "materials/correction/test.raw".to_string(),
                    lut,
                    enabled,
                    weight,
                }),
                ..base_scene.clone()
            };
        let red_full = renderer
            .render_rgba(&lut_scene(true, 1.0, red_lut.clone()), &camera, SIZE, SIZE)
            .expect("full red LUT");
        let red_px = center(&red_full);
        assert!(
            red_px[0] >= 250 && red_px[1] <= 3 && red_px[2] <= 3,
            "weight 1 constant-red LUT should output red, got {red_px:?}"
        );
        assert_eq!(red_px[3], 255);
        assert_eq!(renderer.lut_upload_count(), 1, "LUT uploaded once");

        // Weight 0.5 blends half-way in display/gamma space.
        let red_half = renderer
            .render_rgba(&lut_scene(true, 0.5, red_lut.clone()), &camera, SIZE, SIZE)
            .expect("half red LUT");
        assert_eq!(renderer.lut_upload_count(), 1, "weight change reuses LUT");
        let half_px = center(&red_half);
        for channel in 0..3 {
            let base_display = f32::from(base_px[channel]);
            let target = if channel == 0 { 255.0 } else { 0.0 };
            let expected = (base_display * 0.5 + target * 0.5).round();
            assert!(
                (f32::from(half_px[channel]) - expected).abs() <= 3.0,
                "weight 0.5 channel {channel}: got {} expected ~{expected}",
                half_px[channel]
            );
        }

        // Disabled and absent are exact identity fallbacks.
        let disabled = renderer
            .render_rgba(&lut_scene(false, 1.0, red_lut.clone()), &camera, SIZE, SIZE)
            .expect("disabled LUT");
        assert_eq!(disabled, base, "disabled LUT must be identity");
        let absent = renderer
            .render_rgba(&base_scene, &camera, SIZE, SIZE)
            .expect("absent LUT");
        assert_eq!(absent, base, "absent LUT must be identity");

        // Identity LUT at weight 1 matches the base (8-bit quantisation may
        // shift a channel by 1 between identity texels and the coordinate map).
        let identity = engine_core::scene::ColorCorrectionLut::identity(32);
        let identity_img = renderer
            .render_rgba(&lut_scene(true, 1.0, identity), &camera, SIZE, SIZE)
            .expect("identity LUT");
        let identity_px = center(&identity_img);
        for channel in 0..3 {
            assert!(
                (i16::from(identity_px[channel]) - i16::from(base_px[channel])).abs() <= 1,
                "identity LUT channel {channel}: got {} base {}",
                identity_px[channel],
                base_px[channel]
            );
        }

        // A different LUT payload re-uploads.
        let green_lut = engine_core::scene::ColorCorrectionLut {
            size: 32,
            rgba8: [0u8, 255, 0, 255].repeat(32 * 32 * 32),
        };
        let green = renderer
            .render_rgba(&lut_scene(true, 1.0, green_lut), &camera, SIZE, SIZE)
            .expect("green LUT");
        let green_px = center(&green);
        assert!(
            green_px[1] >= 250 && green_px[0] <= 3 && green_px[2] <= 3,
            "new LUT payload should re-upload and output green, got {green_px:?}"
        );
        assert_eq!(renderer.lut_upload_count(), 3);
    }

    /// GPU: sky top-edge seam. Camera pitched 45 degrees up from the
    /// back face (+Y toward +Z, up rotating +Z toward -Y) puts the
    /// bk/up cube edge through the screen centre. Just below the edge
    /// on the left is bk's top-left quadrant (red); just above it must
    /// be up's top-left quadrant (also red) with the corrected bases —
    /// the old rotated up basis sampled its top-RIGHT quadrant (green)
    /// there, mirroring the seam. On the right, just above the edge
    /// is up's bottom-LEFT quadrant (blue): bk's top-right corner
    /// (1,1,1) is up's bottom-left corner, which is the corner
    /// correspondence the old code got wrong (it showed red there).
    #[test]
    fn sky_top_edge_seam_lines_up_between_back_and_up_faces() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let textures: Vec<TextureData> = (0..6)
            .map(|i| labelled_texture(&format!("sky-seam-{i}")))
            .collect();
        let scene = RenderScene {
            textures,
            sky: Some(sky_with_faces([
                Some(0),
                Some(1),
                Some(2),
                Some(3),
                Some(4),
                Some(5),
            ])),
            ..Default::default()
        };
        let forward = Vec3::new(0.0, 1.0, 1.0).normalize();
        let up = Vec3::new(0.0, -1.0, 1.0).normalize();
        let image = renderer
            .render_rgba(&scene, &camera_with(forward, up), SIZE, SIZE)
            .expect("seam render should succeed");
        // Sample at x = 16/48 (well inside each quadrant, away from the
        // u = 0.5 texel blend at the centre column), rows 28/36
        // straddling the centre-row edge crossing.

        // Left of centre, straddling the edge (rows 28 above / 36
        // below the centre row 32, column 16 left of centre).
        let below_left = pixel(&image, 16, 36);
        assert!(
            below_left[0] > 180 && below_left[1] < 80 && below_left[2] < 80,
            "below-left of the top edge should be bk TL (red), got {below_left:?}"
        );
        let above_left = pixel(&image, 16, 28);
        assert!(
            above_left[0] > 180 && above_left[1] < 80 && above_left[2] < 80,
            "above-left of the top edge should continue as up TL (red), not mirror to green, got {above_left:?}"
        );

        // Right of centre straddling the edge: below is bk TR (green),
        // above is up BL (blue) by corner correspondence.
        let below_right = pixel(&image, 48, 36);
        assert!(
            below_right[1] > 180 && below_right[0] < 80 && below_right[2] < 80,
            "below-right of the top edge should be bk TR (green), got {below_right:?}"
        );
        let above_right = pixel(&image, 48, 28);
        assert!(
            above_right[2] > 180 && above_right[0] < 80 && above_right[1] < 80,
            "above-right of the top edge should be up BL (blue) by corner correspondence, got {above_right:?}"
        );
    }

    // ---------- P18: water ripple / sky reflection / height fog ----------

    /// Horizontal quad at height `z` spanning x/y ranges (water
    /// planes and submerged backdrops in the P18 tests).
    fn horizontal_quad(
        z: f32,
        x0: f32,
        x1: f32,
        y0: f32,
        y1: f32,
        color: [f32; 3],
        texture: Option<u32>,
    ) -> MeshChunk {
        MeshChunk {
            positions: vec![[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]],
            uv: if texture.is_some() {
                quad_uvs()
            } else {
                Vec::new()
            },
            indices: vec![0, 1, 2, 0, 2, 3],
            color,
            texture,
            ..Default::default()
        }
    }

    fn camera_pose(eye: Vec3, forward: Vec3, up: Vec3) -> Camera {
        Camera {
            eye,
            forward,
            up,
            fov_y_deg: 60.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 5000.0,
        }
    }

    /// Mean linear RGB over a pixel rectangle (x/y ranges inclusive-
    /// exclusive), for region assertions that average out ripples.
    fn mean_linear_region(image: &[u8], x0: u32, x1: u32, y0: u32, y1: u32) -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        let mut count = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = pixel(image, x, y);
                for c in 0..3 {
                    sum[c] += srgb_to_linear(px[c]);
                }
                count += 1.0;
            }
        }
        [sum[0] / count, sum[1] / count, sum[2] / count]
    }

    /// Pin `Renderer::started` so `water_time` is deterministic
    /// (the elapsed-since-set drift is milliseconds against the
    /// multi-second time steps the tests use).
    fn set_water_time(renderer: &mut Renderer, secs: f32) {
        renderer.started = Instant::now()
            .checked_sub(Duration::from_secs_f32(secs.max(0.0)))
            .expect("water_time test offset within clock range");
    }

    /// Pure-CPU: P18 water mirrors (Schlick fresnel with floor,
    /// height fog, LOD ramp, two-octave ripple slope) match the
    /// formulae documented in `water.wgsl`.
    #[test]
    fn water_mirrors_match_p18_formulae() {
        // Fresnel: floor 0.1 looking down, 1.0 at grazing.
        assert!((water_fresnel(1.0) - 0.1).abs() < 1e-6, "ndv 1 -> floor");
        assert!((water_fresnel(0.0) - 1.0).abs() < 1e-6, "ndv 0 -> 1");
        let expect = 0.02 + 0.98 * 0.8f32.powi(5);
        assert!((water_fresnel(0.2) - expect).abs() < 1e-6);
        assert!(
            (0.09..=0.11).contains(&water_fresnel(0.5)),
            "ndv 0.5 schlick below floor -> 0.1, got {}",
            water_fresnel(0.5)
        );

        // Height fog without scene fog: 0..200 unscaled.
        assert!((water_height_fog_amount(10.0, false, 0.0, 200.0, 0.0) - 0.05).abs() < 1e-6);
        assert!((water_height_fog_amount(100.0, false, 0.0, 200.0, 0.0) - 0.5).abs() < 1e-6);
        assert_eq!(water_height_fog_amount(300.0, false, 0.0, 200.0, 0.0), 1.0);
        // With scene fog: fog.start..fog.end scaled by max_density.
        assert_eq!(water_height_fog_amount(5.0, true, 10.0, 110.0, 1.0), 0.0);
        assert!((water_height_fog_amount(60.0, true, 10.0, 110.0, 1.0) - 0.5).abs() < 1e-6);
        assert!((water_height_fog_amount(60.0, true, 10.0, 110.0, 0.5) - 0.25).abs() < 1e-6);

        // LOD: full inside 800, none beyond 1600, smooth between.
        assert_eq!(water_lod_factor(0.0), 1.0);
        assert_eq!(water_lod_factor(800.0), 1.0);
        assert_eq!(water_lod_factor(1600.0), 0.0);
        assert!((water_lod_factor(1200.0) - 0.5).abs() < 1e-6);

        // Ripple slope: bounded, time-varying, far < near on average.
        let slope = |xy: [f32; 2], t: f32, d: f32| {
            let s = water_ripple_slope(xy, t, d);
            (s[0] * s[0] + s[1] * s[1]).sqrt()
        };
        let at_origin = slope([0.0, 0.0], 0.0, 10.0);
        assert!(
            (0.18..=0.25).contains(&at_origin),
            "origin slope at t=0 (unaligned wave directions) should be ~0.21, got {at_origin}"
        );
        let samples = [[3.0, -7.0], [12.0, 5.0], [-20.0, 11.0], [40.0, -33.0]];
        let mut near_sum = 0.0;
        let mut far_sum = 0.0;
        for xy in samples {
            near_sum += slope(xy, 0.7, 20.0);
            far_sum += slope(xy, 0.7, 3000.0);
            let a = water_ripple_slope(xy, 0.0, 20.0);
            let b = water_ripple_slope(xy, 1.7, 20.0);
            let delta = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
            assert!(
                delta > 0.03,
                "slope at {xy:?} must move with water_time (delta {delta})"
            );
        }
        assert!(
            far_sum < near_sum * 0.7,
            "far single-octave slope ({far_sum}) must be well under near ({near_sum})"
        );
    }

    /// GPU (P18): with a bright green sky and a red backdrop under
    /// horizontal water, a steep look-down refracted red dominates
    /// while a grazing look makes the reflected green sky dominate.
    /// Covers the textured water pipeline (sky group 3) and, at
    /// grazing, the flat pipeline (sky group 2).
    #[test]
    fn water_sky_reflection_dominates_grazing_refraction_steep() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let mut textures: Vec<TextureData> = (0..6)
            .map(|i| solid_color_texture_2x2(&format!("water-sky-{i}"), [0, 255, 0, 255]))
            .collect();
        textures.push(solid_color_texture_2x2(
            "water-refl-tex",
            [255, 255, 255, 255],
        ));
        let sky = Some(sky_with_faces([
            Some(0),
            Some(1),
            Some(2),
            Some(3),
            Some(4),
            Some(5),
        ]));
        let floor = horizontal_quad(-20.0, -400.0, 1000.0, -500.0, 500.0, [1.0, 0.0, 0.0], None);
        let mut water =
            horizontal_quad(0.0, -400.0, 1000.0, -500.0, 500.0, [1.0, 1.0, 1.0], Some(6));
        water.surface = SurfaceKind::Water;
        let scene = RenderScene {
            chunks: vec![floor.clone(), water.clone()],
            textures: textures.clone(),
            sky: sky.clone(),
            ..Default::default()
        };
        let steep = camera_pose(
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(0.35, 0.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, 0.35).normalize(),
        );
        let image = renderer
            .render_rgba(&scene, &steep, SIZE, SIZE)
            .expect("steep water render should succeed");
        let steep_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!(
            "P18 reflection steep evidence: mean linear R={:.3} G={:.3} B={:.3}",
            steep_mean[0], steep_mean[1], steep_mean[2]
        );
        assert!(
            steep_mean[0] > 0.5 && steep_mean[0] > steep_mean[1] + 0.25,
            "steep look-down should be refraction-dominated (red >> green), got {steep_mean:?}"
        );

        let grazing = camera_pose(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(1.0, 0.0, -0.08).normalize(),
            Vec3::new(0.08, 0.0, 1.0).normalize(),
        );
        let image = renderer
            .render_rgba(&scene, &grazing, SIZE, SIZE)
            .expect("grazing water render should succeed");
        let grazing_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!(
            "P18 reflection grazing evidence: mean linear R={:.3} G={:.3} B={:.3}",
            grazing_mean[0], grazing_mean[1], grazing_mean[2]
        );
        assert!(
            grazing_mean[1] > 0.35 && grazing_mean[1] > grazing_mean[0] + 0.08,
            "grazing look should be reflection-dominated (green sky > red refract), got {grazing_mean:?}"
        );

        // Flat water takes the same sky reflection (group 2 path).
        let mut flat_water = water.clone();
        flat_water.texture = None;
        flat_water.uv = Vec::new();
        let flat_scene = RenderScene {
            chunks: vec![floor, flat_water],
            textures,
            sky,
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&flat_scene, &grazing, SIZE, SIZE)
            .expect("flat grazing water render should succeed");
        let flat_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!(
            "P18 flat reflection grazing evidence: mean linear R={:.3} G={:.3} B={:.3}",
            flat_mean[0], flat_mean[1], flat_mean[2]
        );
        assert!(
            flat_mean[1] > flat_mean[0] + 0.05,
            "flat grazing water should also reflect the green sky, got {flat_mean:?}"
        );
    }

    /// GPU (P18): height fog — the same blue backdrop 80 units
    /// below the water fogs toward the yellow fog colour far more
    /// than the one 5 units below it (centre region, steep pose).
    #[test]
    fn water_height_fog_deeper_background_fogs_more() {
        let camera = camera_pose(
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(0.35, 0.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, 0.35).normalize(),
        );
        let make_scene = |depth_z: f32| {
            let mut water =
                horizontal_quad(0.0, -200.0, 200.0, -200.0, 200.0, [1.0, 1.0, 1.0], None);
            water.surface = SurfaceKind::Water;
            RenderScene {
                chunks: vec![
                    horizontal_quad(depth_z, -200.0, 200.0, -200.0, 200.0, [0.0, 0.0, 1.0], None),
                    water,
                ],
                fog: Some(FogParams {
                    enabled: true,
                    color: [1.0, 1.0, 0.0],
                    start: 0.0,
                    end: 200.0,
                    max_density: 1.0,
                }),
                ..Default::default()
            }
        };
        let fog_proxy = |mean: [f32; 3]| (mean[0] + mean[1]) * 0.5 - mean[2];

        // Fresh renderer per depth: the two scenes differ only in
        // vertex *contents* at equal lengths, which the upload-cache
        // signature deliberately does not track (see the plateau
        // test for the same pattern).
        let render_depth = |depth_z: f32| -> Option<[f32; 3]> {
            let mut fresh = try_renderer()?;
            let image = fresh
                .render_rgba(&make_scene(depth_z), &camera, SIZE, SIZE)
                .expect("height-fog render should succeed");
            Some(mean_linear_region(&image, 28, 36, 28, 36))
        };
        let Some(shallow) = render_depth(-5.0) else {
            return;
        };
        let Some(deep) = render_depth(-80.0) else {
            return;
        };
        println!(
            "P18 height-fog evidence: shallow(-5) RGB={shallow:?} proxy={:.3}; deep(-80) RGB={deep:?} proxy={:.3}",
            fog_proxy(shallow),
            fog_proxy(deep)
        );
        assert!(
            fog_proxy(deep) > fog_proxy(shallow) + 0.12,
            "deep background must fog more toward yellow: shallow {shallow:?} deep {deep:?}"
        );
        assert!(
            deep[2] < shallow[2],
            "deep blue must be more fogged away than shallow blue: shallow {shallow:?} deep {deep:?}"
        );
    }

    /// GPU (P18): ripple — two `water_time` values change pixels
    /// over a checker backdrop, and the same angular scene scaled
    /// past the 800-unit LOD threshold changes measurably less.
    #[test]
    fn water_ripple_time_changes_pixels_and_far_ripples_less() {
        // 64x64 black/white checker backdrop texture (~1 texel per
        // screen pixel): a screen-UV refraction shift flips pixels
        // between times. The backdrop sits 60 units behind the
        // water (scaled far with it) so the shallow factor is ~1 in
        // both scales and only the LOD amplitude differs.
        let mut checker_rgba = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                checker_rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let checker = TextureData {
            name: "water-checker".to_string(),
            width: 64,
            height: 64,
            rgba8: checker_rgba,
            mips: Vec::new(),
        };
        let make_scene = |scale: f32| {
            let backdrop = MeshChunk {
                positions: vec![
                    [80.0 * scale, -53.0 * scale, -53.0 * scale],
                    [80.0 * scale, 53.0 * scale, -53.0 * scale],
                    [80.0 * scale, 53.0 * scale, 53.0 * scale],
                    [80.0 * scale, -53.0 * scale, 53.0 * scale],
                ],
                uv: quad_uvs(),
                indices: vec![0, 1, 2, 0, 2, 3],
                color: [1.0, 1.0, 1.0],
                texture: Some(0),
                ..Default::default()
            };
            let mut water = MeshChunk {
                positions: vec![
                    [20.0 * scale, -13.0 * scale, -13.0 * scale],
                    [20.0 * scale, 13.0 * scale, -13.0 * scale],
                    [20.0 * scale, 13.0 * scale, 13.0 * scale],
                    [20.0 * scale, -13.0 * scale, 13.0 * scale],
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
                color: [1.0, 1.0, 1.0],
                surface: SurfaceKind::Water,
                ..Default::default()
            };
            water.surface = SurfaceKind::Water;
            RenderScene {
                chunks: vec![backdrop, water],
                textures: vec![checker.clone()],
                ..Default::default()
            }
        };
        let mut camera = camera_looking_plus_x();
        camera.zfar = 20000.0;
        let diff_stats = |a: &[u8], b: &[u8]| -> (f32, u32) {
            let mut sum = 0.0f32;
            let mut changed = 0u32;
            let mut count = 0.0f32;
            for y in 8..56 {
                for x in 8..56 {
                    let pa = pixel(a, x, y);
                    let pb = pixel(b, x, y);
                    let mut any = false;
                    for c in 0..3 {
                        let d = (i32::from(pa[c]) - i32::from(pb[c])).abs() as f32;
                        sum += d;
                        count += 1.0;
                        if d > 8.0 {
                            any = true;
                        }
                    }
                    if any {
                        changed += 1;
                    }
                }
            }
            (sum / count, changed)
        };
        // Fresh renderer per scale: near/far scenes differ only in
        // vertex contents at equal lengths (untracked by the cache
        // signature), so each scale renders on its own renderer.
        let render_pair = |scale: f32| -> Option<(Vec<u8>, Vec<u8>)> {
            let mut fresh = try_renderer()?;
            let scene = make_scene(scale);
            let mut images = Vec::new();
            for time in [0.0f32, 1.7] {
                set_water_time(&mut fresh, time);
                images.push(
                    fresh
                        .render_rgba(&scene, &camera, SIZE, SIZE)
                        .expect("ripple render should succeed"),
                );
            }
            let second = images.pop().expect("two ripple renders");
            let first = images.pop().expect("two ripple renders");
            Some((first, second))
        };
        let Some((near0, near1)) = render_pair(1.0) else {
            return;
        };
        let (near_mean, near_changed) = diff_stats(&near0, &near1);
        println!("P18 ripple evidence: near mean|diff|={near_mean:.2} changed={near_changed}/2304");
        assert!(
            near_changed > 150 && near_mean > 2.0,
            "near water must visibly ripple between water_times (mean {near_mean}, changed {near_changed})"
        );

        let Some((far0, far1)) = render_pair(100.0) else {
            return;
        };
        let (far_mean, far_changed) = diff_stats(&far0, &far1);
        println!(
            "P18 ripple evidence: far  mean|diff|={far_mean:.2} changed={far_changed}/2304 (near {near_mean:.2}/{near_changed})"
        );
        assert!(
            far_mean < near_mean * 0.75 && far_changed < near_changed,
            "far water (>800u LOD) must ripple less than near: far ({far_mean},{far_changed}) near ({near_mean},{near_changed})"
        );
    }

    /// GPU (P18): no self-sampling — two stacked textured waters
    /// (far black-tinted, near white) over a red backdrop. Because
    /// the scene copy is taken before any water draws, the near
    /// water refracts the bright red copy (centre stays bright red);
    /// sampling the far water's output instead would double-darken
    /// it (predicted red byte ~212 vs the copy-based ~240).
    #[test]
    fn water_does_not_sample_itself() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let mut far_water = quad_at(12.0, 6.0, [1.0, 1.0, 1.0], quad_uvs(), Some(1));
        far_water.surface = SurfaceKind::Water;
        let mut near_water = quad_at(10.0, 5.0, [1.0, 1.0, 1.0], quad_uvs(), Some(0));
        near_water.surface = SurfaceKind::Water;
        let scene = RenderScene {
            chunks: vec![
                quad_at(20.0, 10.0, [1.0, 0.0, 0.0], Vec::new(), None),
                far_water,
                near_water,
            ],
            textures: vec![
                solid_color_texture("selfsample-white", [255, 255, 255, 255]),
                solid_color_texture("selfsample-black", [0, 0, 0, 255]),
            ],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("self-sampling render should succeed");
        let px = center(&image);
        println!("P18 self-sampling evidence: centre pixel {px:?}");
        assert!(
            px[0] > 225 && px[0] > px[1] + 120,
            "near water must refract the pre-water copy (bright red), got {px:?}"
        );
    }

    /// GPU (Water VMT params): parsed `$fogcolor`/`$fogstart..$fogend`
    /// and `$refracttint` change the water output, proving the WaterFx
    /// storage buffer (group 1 binding 13) drives depth fog and
    /// refraction rather than the old hard-coded P18 constants. A white
    /// floor sits 30 units under horizontal white water; reflection is
    /// tinted black to isolate refraction + water fog.
    #[test]
    fn water_vmt_fog_and_refract_tint_params_apply() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let white = solid_color_texture_2x2("water-param-white", [255, 255, 255, 255]);
        let camera = camera_pose(
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(0.35, 0.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, 0.35).normalize(),
        );
        let make_scene = |params: WaterParams| {
            let mut floor =
                horizontal_quad(-30.0, -200.0, 200.0, -200.0, 200.0, [1.0, 1.0, 1.0], None);
            floor.surface = SurfaceKind::Opaque;
            let mut water =
                horizontal_quad(0.0, -200.0, 200.0, -200.0, 200.0, [1.0, 1.0, 1.0], Some(0));
            water.surface = SurfaceKind::Water;
            water.water = Some(params);
            RenderScene {
                chunks: vec![floor, water],
                textures: vec![white.clone()],
                // A very long black scene fog range (density 1) makes the
                // P18 fallback height fog effectively zero without
                // disabling scene fog parameters, so the refraction tint
                // is not masked by the default blue-grey sky fog.
                fog: Some(FogParams {
                    enabled: true,
                    color: [0.0, 0.0, 0.0],
                    start: 0.0,
                    end: 1_000_000.0,
                    max_density: 1.0,
                }),
                ..Default::default()
            }
        };
        let base_params = WaterParams {
            refract_amount: 0.0,
            reflect_amount: 0.0,
            reflect_tint: [0.0, 0.0, 0.0],
            fog_enabled: true,
            fog_start: 0.0,
            fog_end: 10.0,
            ..Default::default()
        };
        // Red `$fogcolor` + neutral tint.
        let red_fog = make_scene(WaterParams {
            fog_color: [1.0, 0.0, 0.0],
            refract_tint: [1.0, 1.0, 1.0],
            ..base_params
        });
        let image = renderer
            .render_rgba(&red_fog, &camera, SIZE, SIZE)
            .expect("water fog render");
        let red_mean = mean_linear_region(&image, 24, 40, 24, 40);
        println!("water VMT red fog evidence: {red_mean:?}");
        assert!(
            red_mean[0] > red_mean[1] + 0.3 && red_mean[0] > red_mean[2] + 0.3,
            "water `$fogcolor` red must dominate the refracted floor: {red_mean:?}"
        );

        // Green `$fogcolor` on the same geometry turns the pond green;
        // this also exercises scene-signature invalidation via water_digest.
        let green_fog = make_scene(WaterParams {
            fog_color: [0.0, 1.0, 0.0],
            refract_tint: [1.0, 1.0, 1.0],
            ..base_params
        });
        let image = renderer
            .render_rgba(&green_fog, &camera, SIZE, SIZE)
            .expect("water green fog render");
        let green_mean = mean_linear_region(&image, 24, 40, 24, 40);
        println!("water VMT green fog evidence: {green_mean:?}");
        assert!(
            green_mean[1] > green_mean[0] + 0.3 && green_mean[1] > green_mean[2] + 0.3,
            "water `$fogcolor` green must dominate: {green_mean:?}"
        );

        // Fog off + red `$refracttint`: the white floor shows through
        // tinted red (red channel dominates blue/green).
        let tinted = make_scene(WaterParams {
            fog_enabled: false,
            refract_tint: [1.0, 0.0, 0.0],
            ..base_params
        });
        let image = renderer
            .render_rgba(&tinted, &camera, SIZE, SIZE)
            .expect("water tint render");
        let tint_mean = mean_linear_region(&image, 24, 40, 24, 40);
        println!("water VMT refracttint evidence: {tint_mean:?}");
        assert!(
            tint_mean[0] > tint_mean[2] + 0.2 && tint_mean[2] < 0.25,
            "`$refracttint` red must tint the white floor: {tint_mean:?}"
        );
    }

    fn varying_map_texture(name: &str, size: u32, blue: bool) -> TextureData {
        let mut rgba8 = Vec::with_capacity((size * size * 4) as usize);
        for y in 0..size {
            for x in 0..size {
                let fx = (x as f32 + 0.5) / size as f32;
                let fy = (y as f32 + 0.5) / size as f32;
                let r = (128.0 + 90.0 * (fx * std::f32::consts::TAU).sin() * (fy * 3.1).cos())
                    .round() as u8;
                let g =
                    (128.0 + 90.0 * (fy * std::f32::consts::TAU + fx * 2.3).cos()).round() as u8;
                let b = if blue {
                    255
                } else {
                    (160.0 + 80.0 * fx).round() as u8
                };
                rgba8.extend_from_slice(&[r, g, b, 255]);
            }
        }
        TextureData {
            name: name.to_string(),
            width: size,
            height: size,
            rgba8,
            mips: Vec::new(),
        }
    }

    /// GPU (Water VMT params): a real `$normalmap` texture contributes to
    /// the water shading, `$scroll1`/`$scroll2` animate it over time, and
    /// a `$flowmap`/flow texture changes the refraction distortion. A
    /// busy checker floor under horizontal water turns normal/UV motion
    /// into large pixel deltas.
    #[test]
    fn water_vmt_normal_map_scroll_and_flow_map_affect_pixels() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // 4-pixel checker blocks (16x16 cells in 64x64): mapped through the
        // floor's 0..1 UVs the visible region is a few ~8-pixel cells per
        // screen pixel-row, avoiding 1-texel aliasing to uniform grey.
        let mut checker_rgba = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                let v = if ((x / 4) + (y / 4)) % 2 == 0 { 255 } else { 0 };
                checker_rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let textures = vec![
            solid_color_texture_2x2("water-map-white", [255, 255, 255, 255]),
            TextureData {
                name: "water-map-checker".to_string(),
                width: 64,
                height: 64,
                rgba8: checker_rgba,
                mips: Vec::new(),
            },
            varying_map_texture("water-map-normal", 8, true),
            varying_map_texture("water-map-flow", 8, false),
        ];
        let camera = camera_pose(
            Vec3::new(0.0, 0.0, 60.0),
            Vec3::new(0.35, 0.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, 0.35).normalize(),
        );
        let make_scene =
            |normal_map: Option<u32>, flow_map: Option<u32>, force_cheap: bool, scroll: f32| {
                let mut floor = horizontal_quad(
                    -80.0,
                    -200.0,
                    200.0,
                    -200.0,
                    200.0,
                    [1.0, 1.0, 1.0],
                    Some(1),
                );
                floor.surface = SurfaceKind::Opaque;
                let mut water =
                    horizontal_quad(0.0, -200.0, 200.0, -200.0, 200.0, [1.0, 1.0, 1.0], Some(0));
                // World-scaled water UVs so the tiled normal/flow maps vary
                // across the visible surface (the synthetic quad's default
                // 0..1 UV would stretch one tile over 400 units).
                water.uv = vec![[0.0, 16.0], [16.0, 16.0], [16.0, 0.0], [0.0, 0.0]];
                water.surface = SurfaceKind::Water;
                water.water = Some(WaterParams {
                    normal_map,
                    flow_map,
                    refract_amount: 3.0,
                    refract_tint: [1.0, 1.0, 1.0],
                    reflect_amount: 0.0,
                    reflect_tint: [0.0, 0.0, 0.0],
                    fog_enabled: false,
                    normal_scale: [1.0, 1.0],
                    scroll1: [0.15 * scroll, 0.08 * scroll],
                    scroll2: [-0.10 * scroll, 0.12 * scroll],
                    force_cheap,
                    flow_bump_strength: 2.5,
                    ..Default::default()
                });
                RenderScene {
                    chunks: vec![floor, water],
                    textures: textures.clone(),
                    ..Default::default()
                }
            };
        let diff_count = |a: &[u8], b: &[u8]| -> usize {
            let mut changed = 0usize;
            for y in 0..SIZE as usize {
                for x in 0..SIZE as usize {
                    let offset = (y * SIZE as usize + x) * 4;
                    if (0..3)
                        .any(|c| (i32::from(a[offset + c]) - i32::from(b[offset + c])).abs() > 8)
                    {
                        changed += 1;
                    }
                }
            }
            changed
        };
        let render = |renderer: &mut GpuRenderer, params: RenderScene, time: f32| -> Vec<u8> {
            set_water_time(renderer, time);
            renderer
                .render_rgba(&params, &camera, SIZE, SIZE)
                .expect("normal/flow water render")
        };

        let no_normal = render(&mut renderer, make_scene(None, None, false, 1.0), 0.0);
        let with_normal = render(&mut renderer, make_scene(Some(2), None, false, 1.0), 0.0);
        let normal_changed = diff_count(&no_normal, &with_normal);
        println!(
            "water normal-map evidence: changed {normal_changed}/{}",
            SIZE * SIZE
        );
        assert!(
            normal_changed > 200,
            "real `$normalmap` must visibly change shading vs procedural fallback, changed {normal_changed}"
        );

        let later = render(&mut renderer, make_scene(Some(2), None, false, 1.0), 1.7);
        let scroll_changed = diff_count(&with_normal, &later);
        println!(
            "water normal-scroll evidence: changed {scroll_changed}/{}",
            SIZE * SIZE
        );
        assert!(
            scroll_changed > 200,
            "`$scroll1`/`$scroll2` must animate the normal map, changed {scroll_changed}"
        );

        let no_flow = render(&mut renderer, make_scene(Some(2), None, false, 1.0), 0.0);
        let with_flow = render(&mut renderer, make_scene(Some(2), Some(3), false, 1.0), 0.0);
        let flow_changed = diff_count(&no_flow, &with_flow);
        println!(
            "water flow-map evidence: changed {flow_changed}/{}",
            SIZE * SIZE
        );
        assert!(
            flow_changed > 60,
            "`$flowmap`/`$bumpmap` DUDV distortion must change refraction UVs, changed {flow_changed}"
        );

        // `$forcecheap` pins the cheap LOD: normal detail strength drops
        // from 1.0 to 0.30 and the time delta is smaller than the near path.
        let cheap_t0 = render(&mut renderer, make_scene(Some(2), None, true, 1.0), 0.0);
        let cheap_t1 = render(&mut renderer, make_scene(Some(2), None, true, 1.0), 1.7);
        let cheap_scroll = diff_count(&cheap_t0, &cheap_t1);
        println!("water forcecheap evidence: changed {cheap_scroll} vs near {scroll_changed}");
        assert!(
            cheap_scroll < scroll_changed,
            "`$forcecheap` must reduce normal-map detail/motion: cheap {cheap_scroll} near {scroll_changed}"
        );
    }

    /// GPU (Water VMT params): reflection prefers the wired `$envmap`
    /// cubemap when `$forceenvmap` is set (red cube) and otherwise uses
    /// the high-res 2D sky cube (green sky), both tinted by the envmap
    /// reflection path. Also verifies `$abovewater` side filtering: paired
    /// above/beneath water chunks on the same plane draw only the one on
    /// the camera's side (no double blend), and above-water reflection is
    /// visibly stronger than the beneath-water side.
    #[test]
    fn water_vmt_forceenvmap_and_abovewater_side_filtering() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let white = solid_color_texture_2x2("water-envmap-white", [255, 255, 255, 255]);
        // textures[0]=white; [1..=6]=green sky faces referenced by the sky.
        let textures: Vec<TextureData> = std::iter::once(white.clone())
            .chain((0..6).map(|i| {
                solid_color_texture_2x2(&format!("water-envmap-sky-{i}"), [0, 255, 0, 255])
            }))
            .collect();
        let sky = sky_with_faces([Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)]);
        let green_sky_texture_scene = |water: MeshChunk, cubemaps: Vec<CubemapData>| RenderScene {
            chunks: vec![water],
            textures: textures.clone(),
            sky: Some(sky.clone()),
            cubemaps,
            ..Default::default()
        };
        // Above-water chunk at z=0, white base texture 0.
        let mut water =
            horizontal_quad(0.0, -500.0, 1000.0, -500.0, 500.0, [1.0, 1.0, 1.0], Some(0));
        water.surface = SurfaceKind::Water;
        let grazing = camera_pose(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(1.0, 0.0, -0.08).normalize(),
            Vec3::new(0.08, 0.0, 1.0).normalize(),
        );
        // No sky cube → wired `$envmap` cube is the reflection source.
        let red_cube = constant_cubemap("water-envmap-red", [255, 0, 0, 255]);
        let env = EnvmapParams {
            cubemap: 0,
            tint: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        let mut no_sky_water = water.clone();
        no_sky_water.envmap = Some(env);
        no_sky_water.water = Some(WaterParams {
            refract_amount: 0.0,
            reflect_amount: 1.0,
            reflect_tint: [1.0, 1.0, 1.0],
            fog_enabled: false,
            ..Default::default()
        });
        let no_sky_scene = RenderScene {
            chunks: vec![no_sky_water],
            textures: textures.clone(),
            cubemaps: vec![red_cube.clone()],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&no_sky_scene, &grazing, SIZE, SIZE)
            .expect("water envmap render");
        let mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!("water envmap no-sky evidence: {mean:?}");
        assert!(
            mean[0] > mean[1] + 0.25 && mean[0] > mean[2] + 0.25,
            "wired `$envmap` red cubemap must drive reflection when no sky: {mean:?}"
        );

        // With a green sky cube, default preference is sky (green).
        let mut sky_water = water.clone();
        sky_water.envmap = Some(env);
        sky_water.water = Some(WaterParams {
            refract_amount: 0.0,
            reflect_amount: 1.0,
            reflect_tint: [1.0, 1.0, 1.0],
            fog_enabled: false,
            ..Default::default()
        });
        let sky_scene = green_sky_texture_scene(sky_water.clone(), vec![red_cube.clone()]);
        let image = renderer
            .render_rgba(&sky_scene, &grazing, SIZE, SIZE)
            .expect("water sky reflection render");
        let sky_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!("water sky-over-envmap evidence: {sky_mean:?}");
        assert!(
            sky_mean[1] > sky_mean[0] + 0.2,
            "2D sky cube should win over 32x32 map cubemap by default: {sky_mean:?}"
        );
        // `$forceenvmap` flips the same scene to the red envmap cube.
        let mut forced_water = water.clone();
        forced_water.envmap = Some(env);
        forced_water.water = Some(WaterParams {
            force_envmap: true,
            refract_amount: 0.0,
            reflect_amount: 1.0,
            reflect_tint: [1.0, 1.0, 1.0],
            fog_enabled: false,
            ..Default::default()
        });
        let forced_scene = green_sky_texture_scene(forced_water, vec![red_cube.clone()]);
        let image = renderer
            .render_rgba(&forced_scene, &grazing, SIZE, SIZE)
            .expect("water forceenvmap render");
        let forced_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!("water forceenvmap evidence: {forced_mean:?}");
        assert!(
            forced_mean[0] > forced_mean[1] + 0.25,
            "`$forceenvmap` must reflect the red cubemap over the green sky: {forced_mean:?}"
        );

        // Above/beneath side filter: two water chunks on z=0 with
        // distinct refract tints (red above, green beneath), reflection
        // blacked out. The camera above sees red; the camera below (with
        // a blue backdrop above the water) sees green.
        let mut above =
            horizontal_quad(0.0, -100.0, 100.0, -100.0, 100.0, [1.0, 1.0, 1.0], Some(0));
        above.surface = SurfaceKind::Water;
        above.water = Some(WaterParams {
            refract_amount: 0.0,
            refract_tint: [1.0, 0.0, 0.0],
            reflect_amount: 0.0,
            reflect_tint: [0.0, 0.0, 0.0],
            fog_enabled: false,
            above_water: true,
            ..Default::default()
        });
        let mut beneath =
            horizontal_quad(0.0, -100.0, 100.0, -100.0, 100.0, [1.0, 1.0, 1.0], Some(0));
        beneath.surface = SurfaceKind::Water;
        beneath.water = Some(WaterParams {
            refract_amount: 0.0,
            refract_tint: [0.0, 1.0, 0.0],
            reflect_amount: 0.0,
            reflect_tint: [0.0, 0.0, 0.0],
            fog_enabled: false,
            above_water: false,
            ..Default::default()
        });
        let white_floor =
            horizontal_quad(-30.0, -100.0, 100.0, -100.0, 100.0, [1.0, 1.0, 1.0], None);
        let white_ceiling =
            horizontal_quad(30.0, -100.0, 100.0, -100.0, 100.0, [1.0, 1.0, 1.0], None);
        let both = RenderScene {
            chunks: vec![white_floor.clone(), white_ceiling.clone(), above, beneath],
            textures: vec![white.clone()],
            fog: Some(FogParams {
                enabled: true,
                color: [0.0, 0.0, 0.0],
                start: 0.0,
                end: 1_000_000.0,
                max_density: 1.0,
            }),
            ..Default::default()
        };
        let steep_above = camera_pose(
            Vec3::new(0.0, 0.0, 30.0),
            Vec3::new(0.35, 0.0, -1.0).normalize(),
            Vec3::new(1.0, 0.0, 0.35).normalize(),
        );
        let image = renderer
            .render_rgba(&both, &steep_above, SIZE, SIZE)
            .expect("paired water above render");
        let above_mean = mean_linear_region(&image, 24, 40, 24, 40);
        println!("water above-side evidence: {above_mean:?}");
        assert!(
            above_mean[0] > above_mean[1] + 0.3,
            "camera above must draw the above-water chunk (red), not beneath: {above_mean:?}"
        );

        let steep_below = camera_pose(
            Vec3::new(0.0, 0.0, -30.0),
            Vec3::new(0.35, 0.0, 1.0).normalize(),
            Vec3::new(1.0, 0.0, -0.35).normalize(),
        );
        let image = renderer
            .render_rgba(&both, &steep_below, SIZE, SIZE)
            .expect("paired water below render");
        let below_mean = mean_linear_region(&image, 24, 40, 24, 40);
        println!("water beneath-side evidence: {below_mean:?}");
        assert!(
            below_mean[1] > below_mean[0] + 0.3,
            "camera below must draw the beneath-water chunk (green), not above: {below_mean:?}"
        );
    }

    /// GPU (P21): 3D skybox chunks are drawn from the scaled sky camera
    /// (sky eye = main eye * SkyDesc.scale, translation cancels the
    /// sky_camera origin at chunk-build time), and main-world geometry
    /// drawn afterwards always occludes them regardless of depth.
    #[test]
    fn sky3d_chunks_render_with_scaled_camera_and_world_occludes() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Main camera eye (160, 320, 480) with scale 1/16 -> sky eye
        // (10, 20, 30). The sky quad sits on x = 20 around y=20,z=30,
        // dead ahead in the +X view.
        let mut sky_camera = camera_looking_plus_x();
        sky_camera.eye = Vec3::new(160.0, 320.0, 480.0);
        let mut sky_quad = quad_at(20.0, 5.0, [1.0, 0.0, 0.0], Vec::new(), None);
        for p in &mut sky_quad.positions {
            p[1] += 20.0;
            p[2] += 30.0;
        }
        let sky = SkyDesc {
            material_base: "test-sky".to_string(),
            faces: [None; 6],
            scale: 1.0 / 16.0,
            camera: [0.0; 3],
            chunks: vec![sky_quad.clone()],
        };
        let scene = RenderScene {
            sky: Some(sky),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &sky_camera, SIZE, SIZE)
            .expect("sky3d render succeeds");
        let px = center(&image);
        assert!(
            px[0] > 180 && px[0] > px[1].saturating_add(100),
            "3D sky quad must render red at centre with scaled sky eye, got {px:?}"
        );

        // Main-world geometry at 1x drawn over it (after the sky
        // prepass depth clear) must win even if farther than the sky
        // quad in main-world units. With main eye zero the sky eye is
        // zero too, so use a centred sky quad.
        let world = quad_at(1000.0, 400.0, [0.0, 1.0, 0.0], Vec::new(), None);
        let mut cam = camera_looking_plus_x();
        cam.zfar = 2000.0;
        let sky_center = quad_at(20.0, 5.0, [1.0, 0.0, 0.0], Vec::new(), None);
        let scene = RenderScene {
            chunks: vec![world],
            sky: Some(SkyDesc {
                material_base: "test-sky".to_string(),
                faces: [None; 6],
                scale: 1.0 / 16.0,
                camera: [0.0; 3],
                chunks: vec![sky_center],
            }),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &cam, SIZE, SIZE)
            .expect("world-over-sky render succeeds");
        let px = center(&image);
        assert!(
            px[1] > 180 && px[1] > px[0].saturating_add(100),
            "main world must occlude the 3D sky prepass, got {px:?}"
        );
    }

    /// CPU (P21): the sky uniform scales the main eye by
    /// `SkyDesc.scale` while keeping rotation/projection, scales the
    /// map fog start/end into skybox space, and the scene signature
    /// tracks changes to sky chunks.
    #[test]
    fn sky3d_params_scale_eye_and_fog_and_signature_tracks_chunks() {
        let camera = Camera {
            eye: Vec3::new(160.0, 320.0, 480.0),
            forward: Vec3::new(1.0, 0.0, 0.0),
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 16.0 / 9.0,
            znear: 1.0,
            zfar: 30000.0,
        };
        let sky = SkyDesc {
            material_base: "test".to_string(),
            faces: [None; 6],
            scale: 1.0 / 16.0,
            camera: [100.0, 200.0, 300.0],
            chunks: vec![quad_at(20.0, 5.0, [1.0, 0.0, 0.0], Vec::new(), None)],
        };
        let scene = RenderScene {
            fog: Some(fog_params(true, [1.0, 0.5, 0.25], 1600.0, 16000.0)),
            sky: Some(sky.clone()),
            ..Default::default()
        };
        let params = sky3d::Sky3dParams::for_frame(&camera, &scene);
        assert_eq!(params.sky_camera_eye, [10.0, 20.0, 30.0]);
        assert!((params.fog_start - 100.0).abs() < 1e-4);
        assert!((params.fog_end - 1000.0).abs() < 1e-4);
        // Compare against a direct sky camera at the scaled eye.
        let sky_camera = Camera {
            eye: Vec3::new(10.0, 20.0, 30.0),
            ..camera
        };
        for (a, b) in params
            .sky_view_proj
            .iter()
            .zip(sky_camera.view_proj().to_cols_array().iter())
        {
            assert!((a - b).abs() < 1e-4, "sky view_proj mismatch");
        }
        // Sky geometry is part of the cache signature.
        let base = scene_signature(&scene);
        let mut changed = scene.clone();
        changed.sky.as_mut().unwrap().chunks[0].positions[0][0] += 1.0;
        changed.sky.as_mut().unwrap().chunks[0].indices.push(0);
        assert_ne!(base, scene_signature(&changed), "sky chunk geometry");
    }

    // ---------- W3: envmap, phong, vertex-lit sun probes ----------

    fn linear_to_srgb_u8(value: f32) -> u8 {
        let v = value.clamp(0.0, 1.0);
        let encoded = if v <= 0.0031308 {
            12.92 * v
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (encoded * 255.0).round() as u8
    }

    fn solid_cubemap(name: &str, face_rgba: [[u8; 4]; 6]) -> CubemapData {
        CubemapData {
            name: name.to_string(),
            size: 1,
            faces: std::array::from_fn(|face| face_rgba[face].to_vec()),
        }
    }

    fn solid_cubemap_sized(name: &str, size: u32, face_rgba: [[u8; 4]; 6]) -> CubemapData {
        CubemapData {
            name: name.to_string(),
            size,
            faces: std::array::from_fn(|face| {
                face_rgba[face]
                    .iter()
                    .copied()
                    .cycle()
                    .take((size * size * 4) as usize)
                    .collect()
            }),
        }
    }

    fn constant_cubemap(name: &str, rgba: [u8; 4]) -> CubemapData {
        solid_cubemap(name, [rgba; 6])
    }

    fn black_base_envmap_scene(env: EnvmapParams, cubemap: CubemapData) -> RenderScene {
        let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.envmap = Some(env);
        RenderScene {
            chunks: vec![chunk],
            textures: vec![solid_color_texture("env-base-black", [0, 0, 0, 255])],
            cubemaps: vec![cubemap],
            ..Default::default()
        }
    }

    fn assert_pixel_close(got: [u8; 4], expected: [u8; 3], tolerance: u8, label: &str) {
        for channel in 0..3 {
            let diff = got[channel].abs_diff(expected[channel]);
            assert!(
                diff <= tolerance,
                "{label}: channel {channel} got {} expected {} (px {got:?})",
                got[channel],
                expected[channel]
            );
        }
    }

    /// GPU (P12): `textureSampleLevel` on the uploaded cube samples the
    /// face matching the world-space reflection vector. A quad facing the
    /// camera (normal toward camera = -X) reflects -X (left/green face);
    /// forcing vertex normals up rotates the reflection to +X (red face).
    #[test]
    fn envmap_reflection_samples_cube_face_by_normal() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let faces = [
            [255, 0, 0, 255],   // +X
            [0, 255, 0, 255],   // -X
            [0, 0, 255, 255],   // +Y
            [255, 255, 0, 255], // -Y
            [0, 255, 255, 255], // +Z
            [255, 0, 255, 255], // -Z
        ];
        let cube = solid_cubemap_sized("face-order", 4, faces);
        let env = EnvmapParams {
            cubemap: 0,
            ..Default::default()
        };
        let scene = black_base_envmap_scene(env, cube.clone());
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("envmap render");
        let px = center(&image);
        println!("P12 envmap reflection (-X face): centre pixel {px:?}");
        assert!(
            px[1] > 230 && px[0] < 10 && px[2] < 10,
            "camera-facing quad reflects the -X (green) face, got {px:?}"
        );

        // Vertex normals pointing up: to_eye = -X, N = +Z -> R = +X.
        let mut scene = scene;
        scene.chunks[0].normals = vec![[0.0, 0.0, 1.0]; 4];
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("envmap normal render");
        let px = center(&image);
        println!("P12 envmap reflection (+X via vertex normal): centre pixel {px:?}");
        assert!(
            px[0] > 230 && px[1] < 10 && px[2] < 10,
            "vertex normal +Z reflects the +X (red) face, got {px:?}"
        );
    }

    /// GPU (P12): tint, contrast, saturation, mask texture, base-alpha
    /// mask and fresnel reflection all move the reflection exactly like
    /// the noclip grading chain.
    #[test]
    fn envmap_grade_tint_mask_base_alpha_and_fresnel_probes() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();

        // Mid-grey cube with contrast 1 squares the linear sample.
        let grey = constant_cubemap("grey", [128, 128, 128, 255]);
        let grey_linear = srgb_to_linear(128);
        let expected = linear_to_srgb_u8(grey_linear * grey_linear);
        let mut scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                contrast: 1.0,
                ..Default::default()
            },
            grey,
        );
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P12 envmap contrast probe: {px:?} (expected ~{expected})");
        assert_pixel_close(px, [expected; 3], 2, "contrast=1");

        // Saturation 0 turns a red reflection into NTSC luma grey.
        let red = constant_cubemap("red", [255, 0, 0, 255]);
        let expected_grey = linear_to_srgb_u8(0.299);
        scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                saturation: 0.0,
                ..Default::default()
            },
            red.clone(),
        );
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P12 envmap saturation probe: {px:?} (expected ~{expected_grey})");
        assert_pixel_close(px, [expected_grey; 3], 2, "saturation=0");

        // Blue tint on a white cube: only blue survives.
        scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                tint: [0.0, 0.0, 1.0],
                ..Default::default()
            },
            constant_cubemap("white", [255, 255, 255, 255]),
        );
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P12 envmap tint probe: {px:?}");
        assert!(
            px[2] > 245 && px[0] < 5 && px[1] < 5,
            "blue tint keeps only blue, got {px:?}"
        );

        // Mask texture multiplies: black mask kills, white mask passes.
        for (mask_name, mask, expect_lit) in [
            ("mask-black", [0u8, 0, 0, 255], false),
            ("mask-white", [255, 255, 255, 255], true),
        ] {
            let mut scene = black_base_envmap_scene(
                EnvmapParams {
                    cubemap: 0,
                    mask_texture: Some(1),
                    ..Default::default()
                },
                red.clone(),
            );
            scene.textures.push(solid_color_texture(mask_name, mask));
            let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
            let px = center(&image);
            if expect_lit {
                assert!(px[0] > 230 && px[1] < 10, "white mask passes, got {px:?}");
            } else {
                assert!(
                    px[0] < 5 && px[1] < 5 && px[2] < 5,
                    "black mask kills, got {px:?}"
                );
            }
        }

        // Bumpmap-alpha mask samples the alpha channel only.
        for (name, mask, expect_lit) in [
            ("bump-alpha-clear", [255, 0, 0, 0], false),
            ("bump-alpha-solid", [0, 0, 0, 255], true),
        ] {
            let mut scene = black_base_envmap_scene(
                EnvmapParams {
                    cubemap: 0,
                    mask_texture: Some(1),
                    mask_alpha: true,
                    ..Default::default()
                },
                red.clone(),
            );
            scene.textures.push(solid_color_texture(name, mask));
            let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
            let px = center(&image);
            if expect_lit {
                assert!(
                    px[0] > 230,
                    "alpha-255 mask passes red reflection, got {px:?}"
                );
            } else {
                assert!(px[0] < 5, "alpha-0 mask kills reflection, got {px:?}");
            }
        }

        // $basealphaenvmapmask: transparent base (a=0) shows reflection,
        // opaque base (a=255) multiplies it by zero.
        for (base_name, alpha, expect_lit) in
            [("base-clear", 0u8, true), ("base-opaque", 255u8, false)]
        {
            let mut scene = black_base_envmap_scene(
                EnvmapParams {
                    cubemap: 0,
                    base_alpha_mask: true,
                    ..Default::default()
                },
                red.clone(),
            );
            scene.textures[0] = solid_color_texture(base_name, [0, 0, 0, alpha]);
            let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
            let px = center(&image);
            if expect_lit {
                assert!(px[0] > 230, "alpha 0 base shows reflection, got {px:?}");
            } else {
                assert!(px[0] < 5, "alpha 255 base blocks reflection, got {px:?}");
            }
        }

        // fresnel_reflection 0 = fresnel-weighted; at NdotV=1 the
        // fresnel term is 0, so the flat quad reflects nothing.
        let scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                fresnel_reflection: 0.0,
                ..Default::default()
            },
            red.clone(),
        );
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        assert!(
            px[0] < 5,
            "fresnel-weighted head-on reflection is 0, got {px:?}"
        );

        // $envmaplightscale scales the reflection by saturated diffuse light.
        let mut scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                light_scale: 1.0,
                ..Default::default()
            },
            red,
        );
        scene.chunks[0].vertex_light = vec![[0.5, 0.5, 0.5]; 4];
        let expected = linear_to_srgb_u8(0.5);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P12 envmap light-scale probe: {px:?} (expected ~{expected})");
        assert_pixel_close(px, [expected, 0, 0], 2, "light_scale=1");
    }

    /// GPU (P12): a missing/malformed cubemap disables the reflection
    /// stage gracefully (flat base colour, no panic).
    #[test]
    fn envmap_missing_or_invalid_cubemap_renders_base_gracefully() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let mut scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 7,
                ..Default::default()
            },
            constant_cubemap("unused", [255, 255, 255, 255]),
        );
        scene.textures[0] = solid_color_texture("env-base-red", [255, 0, 0, 255]);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        assert!(
            px[0] > 240 && px[1] < 5 && px[2] < 5,
            "out-of-range cubemap falls back to the flat red base, got {px:?}"
        );
        // Malformed face size upload fails too.
        let mut bad = constant_cubemap("bad", [255, 255, 255, 255]);
        bad.faces[0] = vec![0; 3];
        let scene = black_base_envmap_scene(
            EnvmapParams {
                cubemap: 0,
                ..Default::default()
            },
            bad,
        );
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(
            center(&image)[0] < 5,
            "malformed cubemap falls back to black base"
        );
    }

    /// GPU (P13): phong specular uses `pow(R┬ĚL, exponent) * N┬ĚL * sun *
    /// fresnel`, tint/boost/masks; no sun means no dynamic specular.
    #[test]
    fn phong_specular_probe_scales_with_boost_and_masks() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let sun = Some(SunDesc {
            direction: [-1.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            size: 1.0,
        });
        let make_scene = |phong: PhongParams, sun: Option<SunDesc>| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.phong = Some(phong);
            RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_color_texture("phong-base-black", [0, 0, 0, 255])],
                sun,
                ..Default::default()
            }
        };
        let aligned = PhongParams {
            exponent: 20.0,
            fresnel_ranges: [1.0, 1.0, 1.0],
            ..Default::default()
        };
        let scene = make_scene(aligned, sun);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P13 phong full specular probe: {px:?}");
        assert!(
            px[0] > 250 && px[1] > 250 && px[2] > 250,
            "aligned phong specular saturates white with fresnel 1, got {px:?}"
        );

        // Half boost -> linear 0.5.
        let mut half = aligned;
        half.boost = 0.5;
        let scene = make_scene(half, sun);
        let expected = linear_to_srgb_u8(0.5);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P13 phong boost 0.5 probe: {px:?} (expected ~{expected})");
        assert_pixel_close(px, [expected; 3], 2, "phong boost 0.5");

        // No sun -> no specular highlight.
        let scene = make_scene(aligned, None);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(center(&image)[0] < 5, "phong without sun renders black");

        // Fresnel ranges [0, 0.5, 1] give fresnel 0 at NdotV=1.
        let mut head_on = aligned;
        head_on.fresnel_ranges = [0.0, 0.5, 1.0];
        let scene = make_scene(head_on, sun);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(
            center(&image)[0] < 5,
            "fresnel range low=0 kills head-on spec"
        );

        // Vertex normal perpendicular to the light kills N┬ĚL.
        let mut scene = make_scene(aligned, sun);
        scene.chunks[0].normals = vec![[0.0, 0.0, 1.0]; 4];
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(center(&image)[0] < 5, "N┬ĚL=0 kills phong specular");

        // Base alpha mask: transparent base alpha = 0 -> spec mask 0.
        let mut masked = aligned;
        masked.base_alpha_mask = true;
        let mut scene = make_scene(masked, sun);
        scene.textures[0] = solid_color_texture("phong-base-clear", [0, 0, 0, 0]);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(center(&image)[0] < 5, "base alpha phong mask 0 kills spec");
        scene.textures[0] = solid_color_texture("phong-base-opaque", [0, 0, 0, 255]);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(
            center(&image)[0] > 250,
            "base alpha phong mask 1 passes spec"
        );

        // Blue tint + invert mask: base alpha 0 -> base mask 0, inverted
        // to 1, so the blue specular passes.
        let mut tinted = aligned;
        tinted.tint = [0.0, 0.0, 1.0];
        tinted.base_alpha_mask = true;
        tinted.invert_mask = true;
        let mut scene = make_scene(tinted, sun);
        scene.textures[0] = solid_color_texture("phong-base-clear", [0, 0, 0, 0]);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        assert!(
            px[2] > 250 && px[0] < 5 && px[1] < 5,
            "blue phong tint + inverted clear base mask, got {px:?}"
        );
    }

    /// GPU (P13): vertex-lit chunks add direct sun with normal┬Ěsun, or
    /// wrapped half-Lambert when `$halflambert` is set; faces away from
    /// the sun stay dark (no unconditional sun over-lighting).
    #[test]
    fn vertex_lit_sun_uses_normal_dot_sun_and_half_lambert() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = |sun_dir: [f32; 3], half_lambert: bool, vertex_lit: bool| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.vertex_light = vec![[0.0, 0.0, 0.0]; 4];
            chunk.normals = vec![[0.0, 0.0, 1.0]; 4];
            chunk.vertex_lit = vertex_lit;
            chunk.half_lambert = half_lambert;
            RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_color_texture("sun-base-white", [255, 255, 255, 255])],
                sun: Some(SunDesc {
                    direction: sun_dir,
                    color: [1.0, 1.0, 1.0],
                    size: 1.0,
                }),
                ..Default::default()
            }
        };

        // Sun overhead: N┬ĚL = 1 -> white for both curves.
        for half_lambert in [false, true] {
            let scene = make_scene([0.0, 0.0, 1.0], half_lambert, true);
            let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
            let px = center(&image);
            assert!(
                px[0] > 250 && px[1] > 250 && px[2] > 250,
                "overhead sun lights vertex-lit quad (half_lambert={half_lambert}), got {px:?}"
            );
        }

        // Sun perpendicular to the normal: N┬ĚL = 0 -> Lambert 0,
        // half-Lambert (0.5)^2 = 0.25.
        let scene = make_scene([1.0, 0.0, 0.0], false, true);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(
            center(&image)[0] < 5,
            "N┬ĚL=0 gives no Lambert sun diffuse, got {:?}",
            center(&image)
        );
        let scene = make_scene([1.0, 0.0, 0.0], true, true);
        let expected = linear_to_srgb_u8(0.25);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        let px = center(&image);
        println!("P13 half-Lambert N┬ĚL=0 probe: {px:?} (expected ~{expected})");
        assert_pixel_close(px, [expected; 3], 2, "half-Lambert 0.25");

        // Sun behind the face: N┬ĚL = -1 -> both curves 0 (shaded props
        // are not over-lit).
        for half_lambert in [false, true] {
            let scene = make_scene([0.0, 0.0, -1.0], half_lambert, true);
            let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
            assert!(
                center(&image)[0] < 5,
                "back-facing sun leaves face dark (half_lambert={half_lambert}), got {:?}",
                center(&image)
            );
        }

        // Non-vertex-lit chunks skip the in-shader sun stage.
        let scene = make_scene([0.0, 0.0, 1.0], false, false);
        let image = renderer.render_rgba(&scene, &camera, SIZE, SIZE).unwrap();
        assert!(
            center(&image)[0] < 5,
            "vertex_lit=false leaves zero-ambient quad unlit by sun, got {:?}",
            center(&image)
        );
    }

    /// CPU: scene signature tracks cubemaps, normals and fx params so
    /// cached geometry/buffers rebuild when material fx changes.
    #[test]
    fn signature_tracks_cubemaps_normals_and_material_fx() {
        let base = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0; 3], quad_uvs(), Some(0))],
            textures: vec![solid_color_texture("sig-base", [255, 255, 255, 255])],
            ..Default::default()
        };
        let baseline = scene_signature(&base);

        let mut with_cube = base.clone();
        with_cube
            .cubemaps
            .push(constant_cubemap("sig-cube", [128, 128, 128, 255]));
        assert_ne!(scene_signature(&with_cube), baseline);

        let mut with_env = base.clone();
        with_env.chunks[0].envmap = Some(EnvmapParams {
            cubemap: 0,
            ..Default::default()
        });
        assert_ne!(scene_signature(&with_env), baseline);

        let mut with_normals = base.clone();
        with_normals.chunks[0].normals = vec![[0.0, 0.0, 1.0]; 4];
        assert_ne!(scene_signature(&with_normals), baseline);

        let mut with_phong = base.clone();
        with_phong.chunks[0].phong = Some(engine_core::scene::PhongParams::default());
        assert_ne!(scene_signature(&with_phong), baseline);

        let mut with_half = base.clone();
        with_half.chunks[0].vertex_lit = true;
        with_half.chunks[0].half_lambert = true;
        assert_ne!(scene_signature(&with_half), baseline);
    }

    #[allow(clippy::too_many_arguments)]
    fn particle_draw(
        material: u32,
        pos: [f32; 3],
        size: f32,
        color: [f32; 3],
        alpha: f32,
        uv: [[f32; 4]; 5],
        blend0: f32,
        blend1: f32,
    ) -> particles::SpriteCardInstance {
        particles::SpriteCardInstance {
            material,
            pos,
            size,
            rotation: 0.0,
            color,
            alpha,
            uv,
            blend0,
            blend1,
            orientation_type: 0,
        }
    }

    /// GPU (W4/P17): dynamic sprite-card pass draws camera-facing billboards,
    /// honours alpha/additive blending, and is depth-tested against opaque
    /// geometry (no depth write).
    #[test]
    fn particle_sprite_card_billboard_blend_and_depth() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let full = particles::SpriteCardInstance::full_uv();
        let params = particles::SpriteCardParams {
            blend_frames: false,
            ..Default::default()
        };
        let materials = vec![
            particles::SpriteCardMaterial {
                name: "white".into(),
                texture: solid_color_texture("white", [255, 255, 255, 255]),
                params,
            },
            particles::SpriteCardMaterial {
                name: "blue-add".into(),
                texture: solid_color_texture("blue-add", [0, 0, 255, 255]),
                params: particles::SpriteCardParams {
                    blend_frames: false,
                    additive: true,
                    ..Default::default()
                },
            },
        ];
        let draws = vec![particle_draw(
            0,
            [10.0, 0.0, 0.0],
            2.0,
            [1.0, 1.0, 1.0],
            1.0,
            full,
            0.0,
            0.0,
        )];
        let frame = particles::ParticleFrame {
            materials: &materials,
            draws: &draws,
        };
        let image = renderer
            .render_rgba_with_particles(&RenderScene::default(), &camera, SIZE, SIZE, &frame)
            .expect("particle render");
        let centre = center(&image);
        assert!(
            centre[0] > 220 && centre[1] > 220 && centre[2] > 220,
            "white billboard should paint the centre, got {centre:?}"
        );
        let bg = pixel(&image, 0, 0);
        assert_ne!(centre, bg);
        assert_eq!(pixel(&image, SIZE - 1, SIZE - 1), bg, "corner stays clear");

        // Additive blue over the clear colour raises blue, leaves red alone.
        let draws = vec![particle_draw(
            1,
            [10.0, 0.0, 0.0],
            2.0,
            [1.0, 1.0, 1.0],
            1.0,
            full,
            0.0,
            0.0,
        )];
        let frame = particles::ParticleFrame {
            materials: &materials,
            draws: &draws,
        };
        let additive = renderer
            .render_rgba_with_particles(&RenderScene::default(), &camera, SIZE, SIZE, &frame)
            .expect("additive particle render");
        let centre = center(&additive);
        let bg = pixel(&additive, 0, 0);
        assert!(
            centre[2] > bg[2] + 80 && (i32::from(centre[0]) - i32::from(bg[0])).abs() < 8,
            "additive blue should add blue only: centre {centre:?} bg {bg:?}"
        );

        // Opaque geometry closer than the sprite hides it (depth test), and
        // a sprite in front of opaque geometry still shows.
        let scene = RenderScene {
            chunks: vec![triangle_at(5.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        let draws = vec![particle_draw(
            0,
            [10.0, 0.0, 0.0],
            2.0,
            [0.0, 1.0, 0.0],
            1.0,
            full,
            0.0,
            0.0,
        )];
        let frame = particles::ParticleFrame {
            materials: &materials,
            draws: &draws,
        };
        let occluded = renderer
            .render_rgba_with_particles(&scene, &camera, SIZE, SIZE, &frame)
            .expect("occluded particle render");
        let centre = center(&occluded);
        assert!(
            centre[0] > 180 && centre[1] < 80,
            "opaque red triangle must occlude sprite behind it, got {centre:?}"
        );
        let draws = vec![particle_draw(
            0,
            [3.0, 0.0, 0.0],
            1.0,
            [0.0, 1.0, 0.0],
            1.0,
            full,
            0.0,
            0.0,
        )];
        let frame = particles::ParticleFrame {
            materials: &materials,
            draws: &draws,
        };
        let front = renderer
            .render_rgba_with_particles(&scene, &camera, SIZE, SIZE, &frame)
            .expect("front particle render");
        let centre = center(&front);
        assert!(
            centre[1] > 180 && centre[0] < 80,
            "sprite in front of opaque triangle should show, got {centre:?}"
        );
    }

    /// GPU (W4/P17): SpriteCard sheet frame blending and max-luminance frame
    /// selection sample the two frames named by the per-instance UV rects.
    #[test]
    fn sprite_card_frame_blend_and_max_lum() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        // 2x1 texture: left texel red, right texel blue.
        let split = TextureData {
            name: "red-blue".into(),
            width: 2,
            height: 1,
            rgba8: vec![255, 0, 0, 255, 0, 0, 255, 255],
            mips: Vec::new(),
        };
        let params = particles::SpriteCardParams {
            blend_frames: true,
            ..Default::default()
        };
        let materials = vec![particles::SpriteCardMaterial {
            name: "sheet".into(),
            texture: split,
            params,
        }];
        let sheet_uv = [
            [0.5, 1.0, 0.0, 0.0],
            [0.5, 1.0, 0.5, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
        ];
        let render_with = |renderer: &mut Renderer,
                           blend: f32,
                           materials: &[particles::SpriteCardMaterial]|
         -> [u8; 4] {
            let draws = vec![particle_draw(
                0,
                [10.0, 0.0, 0.0],
                2.0,
                [1.0, 1.0, 1.0],
                1.0,
                sheet_uv,
                blend,
                0.0,
            )];
            let frame = particles::ParticleFrame {
                materials,
                draws: &draws,
            };
            let image = renderer
                .render_rgba_with_particles(&RenderScene::default(), &camera, SIZE, SIZE, &frame)
                .expect("sheet render");
            center(&image)
        };
        let red = render_with(&mut renderer, 0.0, &materials);
        assert!(red[0] > 200 && red[2] < 80, "blend 0 = red frame: {red:?}");
        let blue = render_with(&mut renderer, 1.0, &materials);
        assert!(
            blue[2] > 200 && blue[0] < 80,
            "blend 1 = blue frame: {blue:?}"
        );
        let half = render_with(&mut renderer, 0.5, &materials);
        assert!(
            half[0] > 140 && half[2] > 140 && half[1] < 40,
            "half blend should mix red+blue: {half:?}"
        );

        let mut maxlum_params = params;
        maxlum_params.max_lum_blend1 = true;
        let maxlum_materials = vec![particles::SpriteCardMaterial {
            name: "sheet-maxlum".into(),
            texture: materials[0].texture.clone(),
            params: maxlum_params,
        }];
        let picked = render_with(&mut renderer, 0.5, &maxlum_materials);
        // Luminance(red) > Luminance(blue), both scaled equally at 0.5.
        assert!(
            picked[0] > 200 && picked[2] < 80,
            "max-lum blend should pick the brighter red frame: {picked:?}"
        );
    }

    #[test]
    fn ui_overlay_draws_panel_and_text_over_scene() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();
        let base = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("base render");
        let mut list = engine_ui::DrawList::new();
        let panel = engine_ui::Rect::new(8.0, 8.0, 48.0, 32.0);
        list.rect(panel, engine_ui::Color::rgba8(0, 0, 0, 190));
        list.rect_outline(panel, 2.0, engine_ui::Color::rgba8(245, 166, 35, 255));
        list.text(12.0, 14.0, 2, "UI!", engine_ui::Color::rgb8(255, 255, 255));
        let overlayed = renderer
            .render_rgba_with_ui(
                &scene,
                &camera,
                SIZE,
                SIZE,
                &particles::ParticleFrame::default(),
                Some(&list),
            )
            .expect("ui render");
        assert_eq!(base.len(), overlayed.len());
        let mut changed_inside = 0;
        let mut changed_outside = 0;
        for y in 0..SIZE {
            for x in 0..SIZE {
                let differs = pixel(&base, x, y) != pixel(&overlayed, x, y);
                let inside = (8..56).contains(&x) && (8..40).contains(&y);
                if differs {
                    if inside {
                        changed_inside += 1;
                    } else {
                        changed_outside += 1;
                    }
                }
            }
        }
        assert!(
            changed_inside > 200,
            "panel+text must change covered pixels, changed {changed_inside}"
        );
        assert_eq!(
            changed_outside, 0,
            "UI overlay must leave pixels outside its rects untouched"
        );
        // The panel darkens the bright red triangle in its interior, and the
        // text produces near-white pixels inside the panel.
        let interior = pixel(&overlayed, 10, 34);
        let base_interior = pixel(&base, 10, 34);
        assert!(
            interior[0] < base_interior[0] || interior[1] < base_interior[1],
            "panel should darken base pixel: {base_interior:?} -> {interior:?}"
        );
        let white_pixels = (14..36)
            .flat_map(|y| (12..36).map(move |x| (x, y)))
            .filter(|&(x, y)| {
                let p = pixel(&overlayed, x, y);
                p[0] > 200 && p[1] > 200 && p[2] > 200
            })
            .count();
        assert!(white_pixels > 10, "text glyph pixels: {white_pixels}");
    }

    /// M8 P38: a per-chunk visibility mask skips hidden chunks in the
    /// opaque/translucent passes, reports accurate frame draw stats, and
    /// treats missing mask entries as visible.
    #[test]
    fn visibility_mask_skips_hidden_chunks_and_reports_frame_stats() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let scene = RenderScene {
            chunks: vec![
                triangle_at(10.0, 3.0, [1.0, 0.0, 0.0]),
                triangle_at(20.0, 6.0, [0.0, 1.0, 0.0]),
            ],
            ..Default::default()
        };
        let camera = camera_looking_plus_x();
        let frame = particles::ParticleFrame::default();

        let all = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("unmasked render");
        let near = center(&all);
        assert!(
            near[0] > 180 && near[1] < 80,
            "near red triangle wins without culling: {near:?}"
        );
        let stats = renderer.frame_stats();
        assert_eq!(
            stats,
            FrameStats {
                chunks_total: 2,
                chunks_drawn: 2,
                triangles_total: 2,
                triangles_drawn: 2,
            }
        );

        let culled = renderer
            .render_rgba_with_particles_culled(
                &scene,
                &camera,
                SIZE,
                SIZE,
                &frame,
                Some(&[false, true]),
            )
            .expect("masked render");
        let far = center(&culled);
        assert!(
            far[1] > 180 && far[0] < 80,
            "hiding the near chunk reveals the far green triangle: {far:?}"
        );
        let stats = renderer.frame_stats();
        assert_eq!(
            stats,
            FrameStats {
                chunks_total: 2,
                chunks_drawn: 1,
                triangles_total: 2,
                triangles_drawn: 1,
            }
        );

        // Short mask (missing entries default to visible) and hidden-last.
        let short = renderer
            .render_rgba_with_particles_culled(&scene, &camera, SIZE, SIZE, &frame, Some(&[true]))
            .expect("short mask render");
        assert!(center(&short)[0] > 180);
        assert_eq!(renderer.frame_stats().chunks_drawn, 2);
        let hide_far = renderer
            .render_rgba_with_particles_culled(
                &scene,
                &camera,
                SIZE,
                SIZE,
                &frame,
                Some(&[true, false]),
            )
            .expect("hidden-last render");
        assert!(center(&hide_far)[0] > 180);
        assert_eq!(renderer.frame_stats().chunks_drawn, 1);
        assert_eq!(renderer.frame_stats().triangles_drawn, 1);
    }

    /// M8: a static scene epoch skips the per-frame scene-signature scan
    /// (no cache rebuild on repeated renders) and still rebuilds when the
    /// epoch is bumped after a scene mutation.
    #[test]
    fn scene_epoch_skips_signature_scan_and_rebuilds_on_epoch_change() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let mut scene = RenderScene {
            chunks: vec![triangle_at(10.0, 3.0, [1.0, 0.0, 0.0])],
            ..Default::default()
        };
        renderer.set_scene_epoch(Some(1));
        let first = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("first render");
        assert!(center(&first)[0] > 180);
        assert_eq!(renderer.cache_rebuilds(), 1);
        for _ in 0..3 {
            renderer
                .render_rgba(&scene, &camera, SIZE, SIZE)
                .expect("cached render");
        }
        assert_eq!(renderer.cache_rebuilds(), 1);
        // Bump the epoch after an in-place scene mutation -> signature
        // verification runs again and rebuilds the cache.
        scene.chunks[0].color = [0.0, 1.0, 0.0];
        renderer.set_scene_epoch(Some(2));
        let second = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("mutated render");
        assert!(center(&second)[1] > 180);
        assert_eq!(renderer.cache_rebuilds(), 2);
    }

    #[test]
    fn dynamic_model_pass_draws_instanced_mesh_and_hides_when_empty() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let models = vec![DynamicModel {
            key: "test-red-quad".to_string(),
            revision: 1,
            meshes: vec![DynamicModelMesh {
                material: "test".to_string(),
                positions: vec![
                    [0.0, -0.5, -0.5],
                    [0.0, 0.5, -0.5],
                    [0.0, 0.5, 0.5],
                    [0.0, -0.5, 0.5],
                ],
                normals: vec![[-1.0, 0.0, 0.0]; 4],
                uv: vec![[0.0, 0.0]; 4],
                indices: vec![0, 1, 2, 0, 2, 3],
                texture: None,
                color: [1.0, 0.0, 0.0],
            }],
        }];
        let instances = vec![DynamicModelInstance {
            model: 0,
            transform: glam::Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            tint: [1.0, 1.0, 1.0],
        }];
        let model_frame = DynamicModelFrame {
            models: &models,
            instances: &instances,
            lighting: &[],
            fade: 0.0,
        };
        let image = renderer
            .render_rgba_with_particles_and_models(
                &RenderScene::default(),
                &camera,
                SIZE,
                SIZE,
                &particles::ParticleFrame::default(),
                &model_frame,
            )
            .expect("dynamic model render");
        assert_eq!(renderer.dynamic_instance_count(), 1);
        assert_eq!(renderer.dynamic_batch_count(), 1);
        let px = center(&image);
        assert!(
            px[0] > 120 && px[1] < 70 && px[2] < 70,
            "expected red dynamic quad at centre, got {px:?}"
        );
        // Screen-space fade overlay blends the whole frame toward black.
        let half_frame = DynamicModelFrame {
            fade: 0.5,
            ..model_frame
        };
        let half_image = renderer
            .render_rgba_with_particles_and_models(
                &RenderScene::default(),
                &camera,
                SIZE,
                SIZE,
                &particles::ParticleFrame::default(),
                &half_frame,
            )
            .expect("half fade render");
        let half_px = center(&half_image);
        assert!(
            half_px[0] < px[0] - 20 && half_px[1] < 70 && half_px[2] < 70,
            "half fade should darken the red quad: full={px:?} half={half_px:?}"
        );
        let black_frame = DynamicModelFrame {
            fade: 1.0,
            ..model_frame
        };
        let black_image = renderer
            .render_rgba_with_particles_and_models(
                &RenderScene::default(),
                &camera,
                SIZE,
                SIZE,
                &particles::ParticleFrame::default(),
                &black_frame,
            )
            .expect("black fade render");
        let black_px = center(&black_image);
        assert!(
            black_px[0] <= 4 && black_px[1] <= 4 && black_px[2] <= 4,
            "fade 1.0 must cover the frame in black, got {black_px:?}"
        );
        // An empty dynamic frame clears the instance buffer and fade returns
        // to clear once the frame has no fade.
        let image = renderer
            .render_rgba(&RenderScene::default(), &camera, SIZE, SIZE)
            .expect("plain render");
        assert_eq!(renderer.dynamic_instance_count(), 0);
        let px = center(&image);
        assert!(
            !(px[0] > 120 && px[1] < 70 && px[2] < 70),
            "dynamic model must not persist into an empty frame: {px:?}"
        );
    }

    /// GPU: dynamic models sample the map lighting cube and P6 world-light
    /// cache. A dark shadowed ambient cube renders far darker than a bright
    /// sunlit one, and a black-ambient model lit by a red point light at
    /// distance 5 (intensity 10, 1/d²) adds 0.4 linear red (~171 sRGB).
    #[test]
    fn dynamic_model_map_lighting_ambient_and_world_light_probes() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let models = vec![DynamicModel {
            key: "probe-dynamic-light-white".to_string(),
            revision: 1,
            meshes: vec![DynamicModelMesh {
                material: "probe".to_string(),
                positions: vec![
                    [0.0, -0.5, -0.5],
                    [0.0, 0.5, -0.5],
                    [0.0, 0.5, 0.5],
                    [0.0, -0.5, 0.5],
                ],
                normals: vec![[-1.0, 0.0, 0.0]; 4],
                uv: vec![[0.0, 0.0]; 4],
                indices: vec![0, 1, 2, 0, 2, 3],
                texture: None,
                color: [1.0, 1.0, 1.0],
            }],
        }];
        let instances = vec![DynamicModelInstance {
            model: 0,
            transform: Mat4::from_translation(Vec3::new(10.0, 0.0, 0.0)),
            tint: [1.0, 1.0, 1.0],
        }];
        let render = |renderer: &mut Renderer, lighting: &[DynamicModelLighting]| {
            let frame = DynamicModelFrame {
                models: &models,
                instances: &instances,
                lighting,
                fade: 0.0,
            };
            renderer
                .render_rgba_with_particles_and_models(
                    &RenderScene::default(),
                    &camera,
                    SIZE,
                    SIZE,
                    &particles::ParticleFrame::default(),
                    &frame,
                )
                .expect("map-lit dynamic model render")
        };

        let dark = DynamicModelLighting {
            ambient: [[0.04, 0.04, 0.06]; 6],
            ..Default::default()
        };
        let bright = DynamicModelLighting {
            ambient: [[0.8, 0.8, 0.8]; 6],
            ..Default::default()
        };
        let dark_px = center(&render(&mut renderer, std::slice::from_ref(&dark)));
        let bright_px = center(&render(&mut renderer, std::slice::from_ref(&bright)));
        println!("dynamic map-lit ambient probe: dark={dark_px:?} bright={bright_px:?}");
        assert!(
            dark_px[0] < 100 && bright_px[0] > 210 && bright_px[0] > dark_px[0] + 100,
            "shadowed dynamic prop must be much darker than sunlit: dark={dark_px:?} bright={bright_px:?}"
        );

        let point = DynamicLight {
            position: [5.0, 0.0, 0.0],
            color: [10.0, 0.0, 0.0],
            direction: [0.0; 3],
            attenuation: [0.0, 0.0, 1.0],
            kind: 1.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        };
        let world_lit = DynamicModelLighting {
            ambient: [[0.0; 3]; 6],
            dynamic_lights: DynamicLights {
                lights: [
                    point,
                    DynamicLight::default(),
                    DynamicLight::default(),
                    DynamicLight::default(),
                ],
            },
            ..Default::default()
        };
        let lit_px = center(&render(&mut renderer, std::slice::from_ref(&world_lit)));
        let expected = linear_to_srgb_byte(0.4).round() as u8;
        println!("dynamic P6 point-light probe: {lit_px:?} expected R~{expected}");
        assert_pixel_close(
            lit_px,
            [expected, 0, 0],
            4,
            "dynamic model P6 point light 10/25",
        );
    }

    /// GPU: runtime impact decals darken the surface under them, are
    /// depth-tested behind closer opaque geometry, and support both alpha
    /// and multiplicative `DecalModulate` blending.
    #[test]
    fn impact_decal_gpu_alpha_modulate_and_depth_probes() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let green_wall = || RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0, 1.0, 0.0], Vec::new(), None)],
            ..Default::default()
        };
        let base = renderer
            .render_rgba(&green_wall(), &camera, SIZE, SIZE)
            .expect("baseline wall render");
        let base_px = center(&base);
        assert!(base_px[1] > 180, "green wall baseline: {base_px:?}");

        let mut decal_scene = green_wall();
        decal_scene.impact_decals.push(ImpactDecal {
            position: [10.0, 0.0, 0.0],
            normal: [-1.0, 0.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            size: 3.5,
            rotation: 0.0,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            kind: engine_core::scene::ImpactDecalKind::Bullet,
            variant: 0,
            blend: engine_core::scene::ImpactDecalBlend::Alpha,
        });
        let with_hole = renderer
            .render_rgba(&decal_scene, &camera, SIZE, SIZE)
            .expect("decal render");
        let hole_px = center(&with_hole);
        assert_eq!(renderer.impact_decals.draw_count(), 1);
        assert!(
            hole_px[0] < 80 && hole_px[1] < 80,
            "bullet hole must darken the wall centre: base={base_px:?} hole={hole_px:?}"
        );

        // The same decal placed behind the wall must fail the depth test.
        let mut behind = green_wall();
        behind.impact_decals.push(ImpactDecal {
            position: [12.0, 0.0, 0.0],
            normal: [-1.0, 0.0, 0.0],
            tangent: [0.0, 0.0, 1.0],
            size: 3.5,
            color: [0.0, 0.0, 0.0],
            alpha: 1.0,
            ..Default::default()
        });
        let behind_px = center(
            &renderer
                .render_rgba(&behind, &camera, SIZE, SIZE)
                .expect("occluded decal render"),
        );
        assert_eq!(
            behind_px, base_px,
            "decal behind opaque wall must be occluded"
        );

        // Multiplicative scorch decal on a white wall.
        let white_wall = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 1.0, 1.0], Vec::new(), None)],
            ..Default::default()
        };
        let white_px = center(
            &renderer
                .render_rgba(&white_wall, &camera, SIZE, SIZE)
                .expect("white wall"),
        );
        assert!(white_px[0] > 240, "white wall: {white_px:?}");
        let mut scorch = white_wall;
        scorch.impact_decals.push(ImpactDecal {
            position: [10.0, 0.0, 0.0],
            normal: [-1.0, 0.0, 0.0],
            tangent: [0.0, 1.0, 0.0],
            size: 5.0,
            rotation: 0.0,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            kind: engine_core::scene::ImpactDecalKind::Scorch,
            variant: 0,
            blend: engine_core::scene::ImpactDecalBlend::Modulate,
        });
        let scorch_px = center(
            &renderer
                .render_rgba(&scorch, &camera, SIZE, SIZE)
                .expect("scorch render"),
        );
        assert!(
            scorch_px[0] < 220,
            "modulate scorch must darken white wall: {white_px:?} -> {scorch_px:?}"
        );
    }

    /// GPU: a shipped-style packed decal atlas with per-variant UV rects
    /// samples the selected real-texture cell (variant 0 black hole vs
    /// variant 1 red tile) through both alpha and DecalModulate pipelines;
    /// the procedural atlas remains only the fallback when no atlas is set.
    #[test]
    fn impact_decal_shipped_atlas_uv_variant_and_blend_gpu_probe() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let mut rgba = Vec::with_capacity(8 * 8 * 4);
        for _y in 0..8 {
            for x in 0..8 {
                if x < 4 {
                    rgba.extend_from_slice(&[0, 0, 0, 255]);
                } else {
                    rgba.extend_from_slice(&[255, 0, 0, 255]);
                }
            }
        }
        let mut atlas = engine_core::scene::ImpactDecalAtlas {
            texture: TextureData {
                name: "synthetic-shipped-impact-decal-atlas".to_string(),
                width: 8,
                height: 8,
                rgba8: rgba,
                mips: Vec::new(),
            },
            revision: 0x5eed_deca1,
            ..Default::default()
        };
        use engine_core::scene::{ImpactDecalBlend, ImpactDecalKind};
        atlas.uv_rects[ImpactDecalKind::Bullet.index()] =
            vec![[0.0, 0.0, 0.5, 1.0], [0.5, 0.0, 1.0, 1.0]];
        atlas.uv_rects[ImpactDecalKind::Energy.index()] = vec![[0.5, 0.0, 1.0, 1.0]];
        let green_wall = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0, 1.0, 0.0], Vec::new(), None)],
            impact_decal_atlas: Some(atlas.clone()),
            ..Default::default()
        };
        let base_px = center(
            &renderer
                .render_rgba(&green_wall, &camera, SIZE, SIZE)
                .expect("baseline wall"),
        );
        let wall_with = |variant: u8| {
            let mut scene = green_wall.clone();
            scene.impact_decals.push(ImpactDecal {
                position: [10.0, 0.0, 0.0],
                normal: [-1.0, 0.0, 0.0],
                tangent: [0.0, 0.0, 1.0],
                size: 4.0,
                rotation: 0.0,
                color: [1.0, 1.0, 1.0],
                alpha: 1.0,
                kind: ImpactDecalKind::Bullet,
                variant,
                blend: ImpactDecalBlend::Alpha,
            });
            scene
        };
        let black_px = center(
            &renderer
                .render_rgba(&wall_with(0), &camera, SIZE, SIZE)
                .expect("variant 0"),
        );
        assert!(
            renderer.impact_decals.using_shipped_atlas(),
            "renderer uploads the shipped atlas"
        );
        assert!(
            black_px[1] < base_px[1].saturating_sub(80),
            "variant 0 samples the black tile: base={base_px:?} black={black_px:?}"
        );
        let red_px = center(
            &renderer
                .render_rgba(&wall_with(1), &camera, SIZE, SIZE)
                .expect("variant 1"),
        );
        assert!(
            red_px[0] > 150 && red_px[1] < 100,
            "variant 1 samples the red atlas tile: base={base_px:?} red={red_px:?}"
        );

        // DecalModulate on a white wall samples the red tile via the same
        // atlas UV mapping (multiplicative: white * red = red).
        let mut white = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [1.0, 1.0, 1.0], Vec::new(), None)],
            impact_decal_atlas: Some(atlas),
            ..Default::default()
        };
        white.impact_decals.push(ImpactDecal {
            position: [10.0, 0.0, 0.0],
            normal: [-1.0, 0.0, 0.0],
            tangent: [0.0, 1.0, 0.0],
            size: 4.0,
            rotation: 0.0,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            kind: ImpactDecalKind::Energy,
            variant: 0,
            blend: ImpactDecalBlend::Modulate,
        });
        let mod_px = center(
            &renderer
                .render_rgba(&white, &camera, SIZE, SIZE)
                .expect("modulate atlas"),
        );
        assert!(
            mod_px[0] > 150 && mod_px[1] < 100,
            "modulate atlas tile must tint white wall red: {mod_px:?}"
        );
    }

    /// GPU: `$additive` unlit chunks blend additively in the translucent
    /// pass even with black prop vertex light (volumetric light shafts no
    /// longer render as opaque black geometry).
    #[test]
    fn additive_unlit_chunk_blends_additively_without_darkening() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let backdrop = quad_at(12.0, 6.0, [0.0, 1.0, 0.0], Vec::new(), None);
        let mut shaft = quad_at(10.0, 2.5, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        shaft.unlit = true;
        shaft.translucent = true;
        shaft.fog_mode = FogMode::Additive;
        shaft.vertex_light = vec![[0.0, 0.0, 0.0]; 4];
        let scene = RenderScene {
            chunks: vec![backdrop, shaft],
            textures: vec![solid_color_texture("additive-red", [255, 0, 0, 255])],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("additive shaft render");
        let px = center(&image);
        println!("additive unlit shaft probe: {px:?}");
        assert!(
            px[0] > 200 && px[1] > 200 && px[2] < 20,
            "additive red over green backdrop should read yellow, got {px:?}"
        );
    }

    #[test]
    fn hdr_texels_survive_f16_upload_and_sample_above_one() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Legacy rgba8 is clamped white; `mips[0]` carries linear 2.0.
        let hdr = TextureData {
            name: "hdr-2x".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
            mips: vec![TextureLevel::rgba32f(1, 1, vec![2.0, 2.0, 2.0, 1.0])],
        };
        let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        chunk.tint = Some([0.25, 0.25, 0.25]);
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![hdr],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("hdr render");
        let px = center(&image);
        // 2.0 * 0.25 = 0.5 linear -> ~188; clamping to 1.0 would be ~137.
        let expected = linear_to_srgb_byte(0.5);
        println!("HDR 2.0 * 0.25 probe: {px:?} expected ~{expected}");
        assert_pixel_close(px, [expected as u8; 3], 3, "HDR texel 2.0 * 0.25");
    }

    #[test]
    fn generated_mips_average_minified_checker_without_shimmer() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let mut rgba8 = Vec::new();
        for y in 0..8 {
            for x in 0..8 {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                rgba8.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let checker = TextureData {
            name: "checker-8x8".to_string(),
            width: 8,
            height: 8,
            rgba8,
            mips: Vec::new(),
        };
        // World-space UV tiling: 32 repeats across the quad minifies the
        // 8x8 checker so hardware selects mip levels ~2-3.
        let scale = 32.0;
        let uvs = quad_uvs()
            .into_iter()
            .map(|[u, v]| [u * scale, v * scale])
            .collect();
        let chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], uvs, Some(0));
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![checker],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("mip render");
        let mut min = 255u8;
        let mut max = 0u8;
        let mut sum = 0u32;
        let mut count = 0u32;
        for y in 16..48 {
            for x in 16..48 {
                let px = pixel(&image, x, y);
                let lum = ((u16::from(px[0]) + u16::from(px[1]) + u16::from(px[2])) / 3) as u8;
                min = min.min(lum);
                max = max.max(lum);
                sum += u32::from(lum);
                count += 1;
            }
        }
        let mean = sum as f32 / count as f32;
        println!("mip checker region: min={min} max={max} mean={mean:.1}");
        assert!(
            max - min <= 12,
            "trilinear mips should make the minified checker uniform, got range {min}..{max}"
        );
        assert!(
            (110.0..145.0).contains(&mean),
            "mip average of a black/white checker should be ~128, got {mean}"
        );
    }

    #[test]
    fn detail_modes_transform_base_texel_as_specified() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let make_scene = |detail: Option<DetailParams>| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.detail = detail;
            RenderScene {
                chunks: vec![chunk],
                textures: vec![
                    solid_color_texture("detail-base-grey", [128, 128, 128, 255]),
                    solid_color_texture("detail-map-grey", [128, 128, 128, 255]),
                ],
                ..Default::default()
            }
        };
        let camera = camera_looking_plus_x();
        let base = renderer
            .render_rgba(&make_scene(None), &camera, SIZE, SIZE)
            .unwrap();
        let base_px = center(&base);
        assert!((120..=136).contains(&base_px[0]), "base grey: {base_px:?}");

        let detail = |mode: u8, factor: f32| {
            Some(DetailParams {
                texture: 1,
                scale: [2.0, 2.0],
                offset: [0.0, 0.0],
                blend_factor: factor,
                blend_mode: mode,
                tint: [1.0, 1.0, 1.0],
            })
        };
        // Mode 8 Multiply: linear 0.2158 * raw(0.502) = 0.1083 -> ~92.
        let mult = renderer
            .render_rgba(
                &make_scene(detail(detail_mode::MULTIPLY, 1.0)),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        let mult_px = center(&mult);
        let expected_mult = linear_to_srgb_byte(srgb_to_linear(128) * (128.0f32 / 255.0)) as u8;
        println!("detail mode 8 probe: {mult_px:?} expected ~{expected_mult}");
        assert_pixel_close(mult_px, [expected_mult; 3], 4, "detail mode 8 multiply");

        // Mode 0 MulDetail2: base * 2*detail -> ~base (128).
        let mul2 = renderer
            .render_rgba(
                &make_scene(detail(detail_mode::MUL_DETAIL_2, 1.0)),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        assert_pixel_close(center(&mul2), [base_px[0]; 3], 4, "detail mode 0");

        // Mode 1 RgbAdditive: base + detail (linear 0.4316) -> ~175.
        let add = renderer
            .render_rgba(
                &make_scene(detail(detail_mode::RGB_ADDITIVE, 1.0)),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        let add_px = center(&add);
        let expected_add = linear_to_srgb_byte(srgb_to_linear(128) * 2.0) as u8;
        println!("detail mode 1 probe: {add_px:?} expected ~{expected_add}");
        assert_pixel_close(add_px, [expected_add; 3], 4, "detail mode 1 additive");

        // Blend factor 0 disables the detail contribution.
        let zero = renderer
            .render_rgba(
                &make_scene(detail(detail_mode::MULTIPLY, 0.0)),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        assert_pixel_close(center(&zero), [base_px[0]; 3], 2, "detail factor 0");
    }

    #[test]
    fn bump_lit_diffuse_responds_to_perturbed_normal() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = |bump: Option<BumpParams>, ssbump: bool| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.vertex_light = vec![[0.0; 3]; 4];
            chunk.normals = vec![[0.0, 0.0, 1.0]; 4];
            chunk.vertex_lit = true;
            chunk.bump = bump.map(|mut b| {
                b.ssbump = ssbump;
                b
            });
            RenderScene {
                chunks: vec![chunk],
                textures: vec![
                    solid_color_texture("bump-base-white", [255, 255, 255, 255]),
                    solid_color_texture("bump-flat", [128, 128, 255, 255]),
                    solid_color_texture("bump-tilted-away", [128, 128, 0, 255]),
                ],
                sun: Some(SunDesc {
                    direction: [0.0, 0.0, 1.0],
                    color: [1.0, 1.0, 1.0],
                    size: 1.0,
                }),
                ..Default::default()
            }
        };
        let flat = renderer
            .render_rgba(&make_scene(None, false), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&flat)[0] > 245,
            "flat normal under overhead sun: {:?}",
            center(&flat)
        );

        let bump = |texture| {
            Some(BumpParams {
                texture,
                scale: 1.0,
                ssbump: false,
                diffuse_bump: true,
            })
        };
        let lit = renderer
            .render_rgba(&make_scene(bump(1), false), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&lit)[0] > 245,
            "flat bump normal keeps overhead sun lighting: {:?}",
            center(&lit)
        );
        let away = renderer
            .render_rgba(&make_scene(bump(2), false), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&away)[0] < 10,
            "bump normal tilted away from the sun goes dark: {:?}",
            center(&away)
        );
        // $ssbump uses the same decoded normal while ignoring xy scale.
        let ssb = renderer
            .render_rgba(&make_scene(bump(2), true), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&ssb)[0] < 10,
            "$ssbump tilted-away normal also darkens: {:?}",
            center(&ssb)
        );
    }

    #[test]
    fn self_illum_mixes_over_dark_diffuse_with_mask_and_fresnel() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = |self_illum: Option<SelfIllumParams>, normals: Vec<[f32; 3]>| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.tint = Some([0.0, 0.0, 0.0]);
            chunk.self_illum = self_illum;
            chunk.normals = normals;
            RenderScene {
                chunks: vec![chunk],
                textures: vec![
                    solid_color_texture("selfillum-base-red", [255, 0, 0, 255]),
                    solid_color_texture("selfillum-mask-black", [0, 0, 0, 255]),
                ],
                ..Default::default()
            }
        };
        let dark = renderer
            .render_rgba(&make_scene(None, Vec::new()), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&dark)[0] < 8,
            "zero tint diffuses to black: {:?}",
            center(&dark)
        );

        let emissive = SelfIllumParams {
            mask_texture: None,
            mask_alpha: false,
            base_alpha_mask: false,
            color: [1.0, 1.0, 1.0],
            fresnel: false,
            fresnel_minmaxexp: [0.0, 1.0, 1.0],
        };
        let lit = renderer
            .render_rgba(&make_scene(Some(emissive), Vec::new()), &camera, SIZE, SIZE)
            .unwrap();
        let px = center(&lit);
        assert!(
            px[0] > 245 && px[1] < 10 && px[2] < 10,
            "self-illum red mixes over dark diffuse: {px:?}"
        );

        // Black selfillum mask suppresses emission.
        let masked = SelfIllumParams {
            mask_texture: Some(1),
            ..emissive
        };
        let dark_mask = renderer
            .render_rgba(&make_scene(Some(masked), Vec::new()), &camera, SIZE, SIZE)
            .unwrap();
        assert!(
            center(&dark_mask)[0] < 8,
            "black mask removes emission: {:?}",
            center(&dark_mask)
        );

        // Fresnel: normal perpendicular to view gives ndv=0 -> min 0.25
        // (linear 0.25 -> ~137); facing camera gives 1.0 -> 255.
        let fresnel = SelfIllumParams {
            fresnel: true,
            fresnel_minmaxexp: [0.25, 1.0, 1.0],
            ..emissive
        };
        let grazing = renderer
            .render_rgba(
                &make_scene(Some(fresnel), vec![[0.0, 0.0, 1.0]; 4]),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        let expected = linear_to_srgb_byte(0.25) as u8;
        assert_pixel_close(
            center(&grazing),
            [expected, 0, 0],
            3,
            "selfillum fresnel min",
        );
        let head_on = renderer
            .render_rgba(
                &make_scene(Some(fresnel), vec![[-1.0, 0.0, 0.0]; 4]),
                &camera,
                SIZE,
                SIZE,
            )
            .unwrap();
        assert!(
            center(&head_on)[0] > 245,
            "fresnel max at ndv=1: {:?}",
            center(&head_on)
        );
    }

    #[test]
    fn refract_glass_distorts_scene_copy_with_bump_and_tint() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        // Background: 2x1 red (u=0, screen right) / blue (u=1, screen left).
        let background = TextureData {
            name: "refract-bg".to_string(),
            width: 2,
            height: 1,
            rgba8: vec![255, 0, 0, 255, 0, 0, 255, 255],
            mips: Vec::new(),
        };
        let bump_plus = solid_color_texture("refract-bump-plus", [255, 128, 200, 255]);
        let bump_minus = solid_color_texture("refract-bump-minus", [0, 128, 200, 255]);
        let white = solid_color_texture("refract-glass-white", [255, 255, 255, 255]);
        let make_scene = |bump_tex: Option<u32>, tint: [f32; 3]| {
            let bg = quad_at(30.0, 15.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            let mut glass = quad_at(10.0, 3.0, [0.0, 0.0, 0.0], quad_uvs(), Some(2));
            glass.translucent = true;
            glass.refract = Some(RefractParams {
                amount: 2.0,
                tint,
                blur: 0.0,
                tint_texture: None,
                normal_map: bump_tex,
                local_refract: false,
            });
            glass.bump = bump_tex.map(|texture| BumpParams {
                texture,
                scale: 1.0,
                ssbump: false,
                diffuse_bump: true,
            });
            RenderScene {
                chunks: vec![bg, glass],
                textures: vec![background.clone(), bump_plus.clone(), white.clone()],
                ..Default::default()
            }
        };
        // Build separate scenes to select bump_plus/bump_minus at texture
        // indices 1 (plus) via replacement.
        let scene_plus = {
            let mut s = make_scene(Some(1), [1.0, 1.0, 1.0]);
            s.textures[1] = bump_plus.clone();
            s
        };
        let scene_minus = {
            let mut s = make_scene(Some(1), [1.0, 1.0, 1.0]);
            s.textures[1] = bump_minus.clone();
            s
        };
        let scene_none = make_scene(None, [1.0, 1.0, 1.0]);
        let img_plus = renderer
            .render_rgba(&scene_plus, &camera, SIZE, SIZE)
            .unwrap();
        let img_minus = renderer
            .render_rgba(&scene_minus, &camera, SIZE, SIZE)
            .unwrap();
        let img_none = renderer
            .render_rgba(&scene_none, &camera, SIZE, SIZE)
            .unwrap();
        let plus = center(&img_plus);
        let minus = center(&img_minus);
        let none = center(&img_none);
        println!("refract probes: plus={plus:?} minus={minus:?} none={none:?}");
        assert!(
            plus[0] > plus[2].saturating_add(40),
            "positive bump offset samples the red/blue background on one side: {plus:?}"
        );
        assert!(
            minus[2] > minus[0].saturating_add(40),
            "negative bump offset samples the opposite side: {minus:?}"
        );
        assert!(
            none[0].abs_diff(none[2]) < 40,
            "no bump map samples the background centre undistorted: {none:?}"
        );
        // Refract tint multiplies the refracted scene.
        let scene_tint = make_scene(Some(1), [1.0, 0.0, 0.0]);
        let img_tint = renderer
            .render_rgba(&scene_tint, &camera, SIZE, SIZE)
            .unwrap();
        let tint_px = center(&img_tint);
        assert!(
            tint_px[1] < 10 && tint_px[2] < 10,
            "red refract tint zeroes green/blue: {tint_px:?}"
        );
    }

    #[test]
    fn f32_to_f16_preserves_hdr_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(2.0), 0x4000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert!(f32_to_f16(70000.0) < 0x7c00, "clamps to finite half");
        assert_eq!(f32_to_f16(f32::NAN), 0);
    }

    #[test]
    fn provided_ldr_mips_are_uploaded_and_override_generation() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        // Legacy mip 0 is white, but the provided level 1 is solid red:
        // a minified quad must sample the supplied red mip, not a
        // generated grey one.
        let textured = TextureData {
            name: "provided-mips".to_string(),
            width: 2,
            height: 2,
            rgba8: vec![255; 2 * 2 * 4],
            mips: vec![
                TextureLevel::rgba8(2, 2, Vec::new()),
                TextureLevel::rgba8(1, 1, vec![255, 0, 0, 255]),
            ],
        };
        let scale = 256.0;
        let uvs = quad_uvs()
            .into_iter()
            .map(|[u, v]| [u * scale, v * scale])
            .collect();
        let chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], uvs, Some(0));
        let scene = RenderScene {
            chunks: vec![chunk],
            textures: vec![textured],
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_looking_plus_x(), SIZE, SIZE)
            .expect("provided mip render");
        let px = center(&image);
        println!("provided LDR mip probe: {px:?}");
        assert!(
            px[0] > 240 && px[1] < 15 && px[2] < 15,
            "supplied red mip level should be sampled at high minification: {px:?}"
        );
    }

    #[test]
    fn generated_mip_chain_averages_checker_to_mid_grey() {
        let base = vec![
            0, 0, 0, 255, 255, 255, 255, 255, //
            255, 255, 255, 255, 0, 0, 0, 255,
        ];
        let mips = generate_ldr_mips(2, 2, &base);
        assert_eq!(mips.len(), 2);
        assert_eq!((mips[1].0, mips[1].1), (1, 1));
        assert_eq!(mips[1].2, vec![128, 128, 128, 255]);
    }

    // ---------- P20/P18/P39/P1/P6 follow-up probes ----------

    /// CPU (P18): the mirrored planar-reflection view-projection replaces
    /// clip z with the plane equation `world.z - plane_z`, so geometry on
    /// the water plane clips to z=0 and below-plane geometry is clipped,
    /// while the camera itself is mirrored across the plane (eye z
    /// reflected, forward/up z negated). The reflection target and the
    /// water shader both project through this same matrix, so sampling a
    /// fragment's own projected UV resolves the mirrored eye's ray through
    /// that water point.
    #[test]
    fn reflection_view_proj_mirrors_plane_and_clips_below() {
        let camera = camera_pose(
            Vec3::new(0.0, 0.0, 5.0),
            Vec3::new(1.0, 0.0, -0.1).normalize(),
            Vec3::new(0.1, 0.0, 1.0).normalize(),
        );
        for plane_z in [0.0f32, 2.5] {
            let reflected_vp = reflection_view_proj(&camera, plane_z);
            for (point, expected_z) in [
                (Vec3::new(2.0, 3.0, plane_z), 0.0),
                (Vec3::new(-14.0, 8.0, plane_z), 0.0),
                (Vec3::new(2.0, 3.0, plane_z - 0.5), -0.5),
                (Vec3::new(2.0, 3.0, plane_z + 0.75), 0.75),
            ] {
                let clip = reflected_vp * point.extend(1.0);
                assert!(
                    (clip.z - expected_z).abs() < 1e-4,
                    "clip.z must equal world.z - plane_z: got {}, want {expected_z}",
                    clip.z
                );
            }
            assert_eq!(reflected_vp.z_axis.z, 1.0);
            assert_eq!(reflected_vp.w_axis.z, -plane_z);

            // Camera mirrored across the plane: eye z reflected,
            // forward/up z negated, horizontal components preserved.
            let mirrored = mirrored_reflection_camera(&camera, plane_z);
            assert_eq!(
                mirrored.eye,
                Vec3::new(camera.eye.x, camera.eye.y, 2.0 * plane_z - camera.eye.z)
            );
            assert_eq!(
                mirrored.forward,
                Vec3::new(camera.forward.x, camera.forward.y, -camera.forward.z)
            );
            assert_eq!(
                mirrored.up,
                Vec3::new(camera.up.x, camera.up.y, -camera.up.z)
            );
        }
    }

    /// GPU (P18): planar reflection samples opaque world geometry (red
    /// ceiling above the camera) projected through the mirrored camera,
    /// not the green 2D sky cube. Camera looks down at the water plane
    /// from z=1; a red opaque ceiling sits above it at z=2. The mirrored
    /// camera sees the ceiling; the water reflection fallback (sky cube
    /// sampled straight up) would be green, and SSR has no upward screen
    /// geometry to hit. `$forcecheap` disables the planar path to prove
    /// the red pixels come from the mirrored reflection target.
    #[test]
    fn planar_water_reflection_uses_mirrored_opaque_not_sky() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let white = solid_color_texture_2x2("planar-water-base", [255, 255, 255, 255]);
        let textures: Vec<TextureData> = std::iter::once(white)
            .chain(
                (0..6)
                    .map(|i| solid_color_texture_2x2(&format!("planar-sky-{i}"), [0, 255, 0, 255])),
            )
            .collect();
        let sky = sky_with_faces([Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)]);
        let mut water =
            horizontal_quad(0.0, -100.0, 100.0, -100.0, 100.0, [1.0, 1.0, 1.0], Some(0));
        water.surface = SurfaceKind::Water;
        let water_params = WaterParams {
            refract_amount: 0.0,
            refract_tint: [0.0, 0.0, 0.0],
            reflect_amount: 1.0,
            reflect_tint: [1.0, 1.0, 1.0],
            fog_enabled: false,
            above_water: true,
            ..Default::default()
        };
        water.water = Some(water_params);
        // Red opaque ceiling above the camera (z=2 > eye z=1).
        let ceiling = horizontal_quad(2.0, -30.0, 30.0, -30.0, 30.0, [1.0, 0.0, 0.0], None);
        let scene = RenderScene {
            chunks: vec![ceiling.clone(), water.clone()],
            textures: textures.clone(),
            sky: Some(sky.clone()),
            fog: Some(FogParams {
                enabled: true,
                color: [0.0, 0.0, 0.0],
                start: 0.0,
                end: 1_000_000.0,
                max_density: 1.0,
            }),
            ..Default::default()
        };
        // Look down at the water at (0, 5, 0) from eye (0, 0, 1): center
        // pixel is water with reflected ray going up through the ceiling.
        let camera = camera_pose(
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, 5.0, -1.0).normalize(),
            Vec3::new(0.0, 1.0, 5.0).normalize(),
        );
        let image = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("planar reflection render");
        let planar_mean = mean_linear_region(&image, 28, 36, 28, 36);
        println!("P18 planar reflection evidence: {planar_mean:?}");
        assert!(
            planar_mean[0] > planar_mean[1] + 0.08 && planar_mean[0] > 0.12,
            "planar water must reflect the red opaque ceiling, not green sky: {planar_mean:?}"
        );

        // Same scene with $forcecheap: planar target is skipped and the
        // reflection falls back to the green sky cube.
        let mut cheap_scene = scene.clone();
        cheap_scene.chunks[1]
            .water
            .as_mut()
            .expect("water params")
            .force_cheap = true;
        let cheap_image = renderer
            .render_rgba(&cheap_scene, &camera, SIZE, SIZE)
            .expect("cheap fallback render");
        let cheap_mean = mean_linear_region(&cheap_image, 28, 36, 28, 36);
        println!("P18 planar forced-cheap fallback evidence: {cheap_mean:?}");
        assert!(
            cheap_mean[1] > cheap_mean[0] + 0.08,
            "$forcecheap must fall back to the green sky, not the red reflected ceiling: {cheap_mean:?}"
        );
    }

    /// CPU (P39): effective_fog picks the containing fog_volume's target
    /// controller (or base fog fallback) and overrides it with underwater
    /// fog when the camera is inside a leaf-water volume below its
    /// surface; leaf_water_reflection_plane returns the surface z above
    /// the plane. `--no-fog` scenes clear the volume lists (app side).
    #[test]
    fn effective_fog_selects_fog_volume_and_underwater_fog() {
        let base = fog_params(true, [0.0, 0.0, 0.0], 10.0, 100.0);
        let volume_fog = fog_params(true, [1.0, 0.0, 0.0], 20.0, 200.0);
        let underwater_fog = fog_params(true, [0.0, 1.0, 0.0], 0.0, 50.0);
        let eye = Vec3::new(0.0, 0.0, 0.0);
        let mut scene = RenderScene {
            fog: Some(base),
            fog_volumes: vec![FogVolume {
                mins: [-5.0, -5.0, -5.0],
                maxs: [5.0, 5.0, 5.0],
                fog: Some(volume_fog),
            }],
            ..Default::default()
        };
        // Outside fields: base fog.
        assert_eq!(
            effective_fog(&scene, Vec3::new(100.0, 0.0, 0.0)),
            Some(base)
        );
        assert_eq!(effective_fog(&scene, eye), Some(volume_fog));
        // Fog volume with no resolved target controller falls back to base.
        scene.fog_volumes[0].fog = None;
        assert_eq!(effective_fog(&scene, eye), Some(base));
        scene.fog_volumes.clear();

        // Underwater volume below surface_z with the camera in-bounds:
        // resolves the water-material fog when present, else the
        // blue-green fallback; above the surface / outside bounds or
        // below the floor it does not apply.
        scene.underwater_volumes = vec![UnderwaterVolume {
            mins: [-20.0, -20.0, -20.0],
            maxs: [20.0, 20.0, 20.0],
            surface_z: 1.0,
            min_z: -10.0,
            surface_material: Some("water/canal".to_string()),
            fog: Some(underwater_fog),
        }];
        assert_eq!(effective_fog(&scene, eye), Some(underwater_fog));
        let above = Vec3::new(0.0, 0.0, 2.0);
        assert_eq!(effective_fog(&scene, above), Some(base));
        assert_eq!(
            leaf_water_reflection_plane(&scene, above),
            Some(1.0),
            "camera above the water plane gets its leaf-water plane"
        );
        assert_eq!(
            leaf_water_reflection_plane(&scene, eye),
            None,
            "camera below the surface has no reflection plane"
        );
        // Fallback fog when the app did not resolve a Water VMT.
        scene.underwater_volumes[0].fog = None;
        let fallback = effective_fog(&scene, eye).expect("underwater fallback fog");
        assert!(fallback.enabled);
        assert_ne!(fallback.color, base.color);
        assert_eq!(fallback.start, 0.0);
        // Floor and bounds guards.
        assert_eq!(
            effective_fog(&scene, Vec3::new(0.0, 0.0, -12.0)),
            Some(base)
        );
        assert_eq!(
            effective_fog(&scene, Vec3::new(100.0, 0.0, 0.0)),
            Some(base)
        );
    }

    /// GPU (P39): the renderer applies effective fog per frame from the
    /// scene's fog_volumes/underwater_volumes over the base fog. White
    /// wall at 10 units; a fog volume containing the camera turns it red
    /// (full-density short range), an underwater volume below the camera
    /// turns it green, and moving the camera outside / above reverts to
    /// the unfogged white wall. Fog stays uniform-only (no cache rebuild).
    #[test]
    fn fog_volumes_and_underwater_fog_apply_in_renderer() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let wall = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
        let base_scene = RenderScene {
            chunks: vec![wall],
            textures: vec![solid_color_texture("p39-wall", [255, 255, 255, 255])],
            ..Default::default()
        };
        let white = renderer
            .render_rgba(&base_scene, &camera, SIZE, SIZE)
            .expect("baseline render");
        let white_px = center(&white);
        assert!(
            white_px[0] > 240 && white_px[1] > 240 && white_px[2] > 240,
            "baseline white wall: {white_px:?}"
        );
        let rebuilds_before = renderer.cache_rebuilds();

        let full_red = fog_params(true, [1.0, 0.0, 0.0], 0.0, 1.0);
        let mut volume_scene = base_scene.clone();
        volume_scene.fog_volumes = vec![FogVolume {
            mins: [-1.0, -1.0, -1.0],
            maxs: [1.0, 1.0, 1.0],
            fog: Some(full_red),
        }];
        let red = renderer
            .render_rgba(&volume_scene, &camera, SIZE, SIZE)
            .expect("fog volume render");
        let red_px = center(&red);
        println!("P39 fog-volume evidence: {red_px:?}");
        assert!(
            red_px[0] > 240 && red_px[1] < 20 && red_px[2] < 20,
            "camera inside fog_volume must use its red target fog: {red_px:?}"
        );
        assert_eq!(
            renderer.cache_rebuilds(),
            rebuilds_before,
            "fog volumes must not rebuild cached geometry"
        );

        // Camera outside the fog volume reverts to the unfogged white wall.
        volume_scene.fog_volumes[0].mins = [10.0, 10.0, 10.0];
        volume_scene.fog_volumes[0].maxs = [11.0, 11.0, 11.0];
        let outside = renderer
            .render_rgba(&volume_scene, &camera, SIZE, SIZE)
            .expect("outside volume render");
        let outside_px = center(&outside);
        assert!(
            outside_px[0] > 240 && outside_px[1] > 240 && outside_px[2] > 240,
            "outside fog volume must keep base (disabled) fog: {outside_px:?}"
        );

        // Underwater volume: camera eye z=0 is below surface_z=0.5 and
        // above min_z -> green water fog; raising surface_z below the eye
        // disables it.
        let full_green = fog_params(true, [0.0, 1.0, 0.0], 0.0, 1.0);
        let mut underwater_scene = base_scene.clone();
        underwater_scene.underwater_volumes = vec![UnderwaterVolume {
            mins: [-1.0, -1.0, -1.0],
            maxs: [1.0, 1.0, 1.0],
            surface_z: 0.5,
            min_z: -10.0,
            surface_material: None,
            fog: Some(full_green),
        }];
        let green = renderer
            .render_rgba(&underwater_scene, &camera, SIZE, SIZE)
            .expect("underwater fog render");
        let green_px = center(&green);
        println!("P39 underwater-fog evidence: {green_px:?}");
        assert!(
            green_px[1] > 240 && green_px[0] < 20 && green_px[2] < 20,
            "camera underwater must use the green leaf-water fog: {green_px:?}"
        );
        underwater_scene.underwater_volumes[0].surface_z = -0.5;
        let surfaced = renderer
            .render_rgba(&underwater_scene, &camera, SIZE, SIZE)
            .expect("surfaced render");
        let surfaced_px = center(&surfaced);
        assert!(
            surfaced_px[0] > 240 && surfaced_px[1] > 240 && surfaced_px[2] > 240,
            "camera above surface_z must not use underwater fog: {surfaced_px:?}"
        );
    }

    /// GPU (P1): runtime light-style repacks update the scene's
    /// lightmap page bytes and bump `RenderScene::lightmap_revision`; the
    /// renderer re-uploads pages in place without rebuilding geometry or
    /// texture bind groups, including on the static scene-epoch fast path.
    #[test]
    fn lightmap_revision_reuploads_pages_in_place_without_cache_rebuild() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let mut scene = RenderScene {
            chunks: vec![lightmapped_quad(Some(0), true)],
            textures: vec![solid_texture("p1-base", 255)],
            lightmap_pages: vec![solid_lightmap_page(0.0)],
            ..Default::default()
        };
        renderer.set_scene_epoch(Some(1));
        let dark = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("dark lightmap render");
        assert!(
            center(&dark).iter().take(3).all(|&v| v < 20),
            "zero lightmap page renders black: {:?}",
            center(&dark)
        );
        assert_eq!(renderer.cache_rebuilds(), 1);
        let uploads_before = renderer.uploads();

        // Same page dimensions/length, rewritten contents + revision.
        scene.lightmap_pages[0] = solid_lightmap_page(1.0);
        scene.lightmap_revision += 1;
        let lit = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("relit lightmap render");
        assert!(
            center(&lit).iter().take(3).all(|&v| v > 120),
            "revision bump must re-upload the white page in place: {:?}",
            center(&lit)
        );
        assert_eq!(
            renderer.cache_rebuilds(),
            1,
            "lightmap content revision must not rebuild the scene cache"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            1,
            "lightmap content revision must not rebuild geometry"
        );
        assert_eq!(
            renderer.uploads(),
            uploads_before,
            "in-place page write must not create new texture uploads"
        );
        assert_eq!(
            scene_signature(&scene),
            scene_signature(&{
                let mut other = scene.clone();
                other.lightmap_revision = 99;
                other
            }),
            "lightmap_revision stays outside the cache signature"
        );
    }

    /// CPU (P6): the top-4 dynamic world-light buffer content is part of
    /// the scene signature (presence and value changes both invalidate so
    /// the storage buffer rebuilds), unlike lightmap revision.
    #[test]
    fn scene_signature_tracks_dynamic_world_lights() {
        let base = RenderScene {
            chunks: vec![quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0))],
            textures: vec![solid_color_texture("p6-sig", [255, 255, 255, 255])],
            ..Default::default()
        };
        let base_sig = scene_signature(&base);
        let point = DynamicLight {
            position: [5.0, 0.0, 0.0],
            color: [1.0, 0.0, 0.0],
            direction: [0.0; 3],
            attenuation: [0.0, 0.0, 1.0],
            kind: 1.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        };
        let mut with_lights = base.clone();
        with_lights.chunks[0].dynamic_lights = Some(DynamicLights {
            lights: [
                point,
                DynamicLight::default(),
                DynamicLight::default(),
                DynamicLight::default(),
            ],
        });
        let lit_sig = scene_signature(&with_lights);
        assert_ne!(base_sig, lit_sig, "dynamic lights presence must invalidate");
        let mut changed = with_lights.clone();
        changed.chunks[0]
            .dynamic_lights
            .as_mut()
            .expect("lights")
            .lights[0]
            .color = [0.5, 0.5, 0.0];
        assert_ne!(
            lit_sig,
            scene_signature(&changed),
            "a dynamic light color change must rebuild the storage buffer"
        );
    }

    /// GPU (P6): top-4 dynamic world lights add diffuse lighting to a
    /// prop-like textured chunk with no lightmap: white albedo, black
    /// baked vertex light, normal -X facing the camera; a red point light
    /// at (5,0,0) with intensity 10 and 1/d^2 attenuation yields
    /// 10/25 = 0.4 linear red at the centre (~171 sRGB), while no lights
    /// leaves it black.
    #[test]
    fn dynamic_world_point_light_lights_unlit_prop_chunk() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = |lights: Option<DynamicLights>| {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.normals = vec![[-1.0, 0.0, 0.0]; 4];
            chunk.vertex_light = vec![[0.0, 0.0, 0.0]; 4];
            chunk.dynamic_lights = lights;
            RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_color_texture("p6-prop-white", [255, 255, 255, 255])],
                ..Default::default()
            }
        };
        let dark = renderer
            .render_rgba(&make_scene(None), &camera, SIZE, SIZE)
            .expect("no dynamic light render");
        let dark_px = center(&dark);
        assert!(
            dark_px.iter().take(3).all(|&v| v < 20),
            "zero vertex light + no dynamic lights should render black: {dark_px:?}"
        );

        let point = DynamicLight {
            position: [5.0, 0.0, 0.0],
            color: [10.0, 0.0, 0.0],
            direction: [0.0; 3],
            attenuation: [0.0, 0.0, 1.0],
            kind: 1.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        };
        let lit_scene = make_scene(Some(DynamicLights {
            lights: [
                point,
                DynamicLight::default(),
                DynamicLight::default(),
                DynamicLight::default(),
            ],
        }));
        let lit = renderer
            .render_rgba(&lit_scene, &camera, SIZE, SIZE)
            .expect("dynamic point light render");
        let lit_px = center(&lit);
        let expected = linear_to_srgb_byte(0.4).round() as u8;
        println!("P6 dynamic point-light evidence: {lit_px:?} expected R~{expected}");
        assert_pixel_close(lit_px, [expected, 0, 0], 4, "dynamic point light 10/25");
    }

    /// GPU (P20): HDR-compressed sky faces are uploaded as linear float
    /// textures and sampled without the old 1.35 gain; a 0.2 linear face
    /// renders at sRGB(0.2) ~= 124. Missing faces bind black per-face
    /// fallback (looking at an unset face renders black, not a crash or
    /// the other face's colour).
    #[test]
    fn hdr_sky_face_renders_without_gain_and_missing_faces_fall_back_black() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let hdr_gray = TextureData {
            name: "sky-hdr-face".to_string(),
            width: 1,
            height: 1,
            rgba8: vec![255, 255, 255, 255],
            mips: vec![TextureLevel::rgba32f(1, 1, vec![0.2, 0.2, 0.2, 1.0])],
        };
        let scene = RenderScene {
            textures: vec![hdr_gray],
            sky: Some(sky_with_faces([Some(0), None, None, None, None, None])),
            ..Default::default()
        };
        let image = renderer
            .render_rgba(&scene, &camera_with(Vec3::X, Vec3::Z), SIZE, SIZE)
            .expect("HDR sky render");
        let px = center(&image);
        let expected = linear_to_srgb_byte(0.2).round() as u8;
        println!("P20 HDR sky probe: {px:?} expected ~{expected}");
        assert_pixel_close(px, [expected; 3], 4, "HDR sky face 0.2 linear, no gain");

        // -X (lf) face is unresolved: bind-group per-face black fallback.
        let missing = renderer
            .render_rgba(&scene, &camera_with(Vec3::NEG_X, Vec3::Z), SIZE, SIZE)
            .expect("partial sky render");
        let missing_px = center(&missing);
        assert!(
            missing_px.iter().take(3).all(|&v| v < 10),
            "missing sky face binds black fallback: {missing_px:?}"
        );
    }

    /// CPU: flashlight uniform sanitization (disabled is all-zero; default
    /// spot carries normalised direction and clamped cone cosines).
    #[test]
    fn flashlight_uniform_sanitizes_and_disables_cleanly() {
        let disabled = flashlight_uniforms(None);
        assert_eq!(disabled.pos_intensity, [0.0; 4]);
        assert_eq!(disabled.dir_range, [0.0; 4]);
        assert_eq!(disabled.color_spot, [0.0; 4]);
        assert_eq!(disabled.params, [0.0; 4]);
        // Zero/negative intensity or zero direction disables exactly.
        let mut desc = FlashlightDesc::spot([1.0, 2.0, 3.0], [2.0, 0.0, 0.0]);
        desc.intensity = 0.0;
        assert_eq!(flashlight_uniforms(Some(&desc)).pos_intensity, [0.0; 4]);
        let mut bad_dir = FlashlightDesc::spot([0.0; 3], [0.0; 3]);
        bad_dir.intensity = 1.0;
        assert_eq!(flashlight_uniforms(Some(&bad_dir)).pos_intensity, [0.0; 4]);
        // Valid spot: direction normalised, inner > outer, colour clamped.
        let mut valid = FlashlightDesc::spot([4.0, 5.0, 6.0], [0.0, 3.0, 0.0]);
        valid.intensity = 2.0;
        valid.range = 100.0;
        valid.color = [-1.0, 0.5, 2.0];
        valid.outer_cos = 0.7;
        valid.inner_cos = 0.9;
        let packed = flashlight_uniforms(Some(&valid));
        assert_eq!(packed.pos_intensity, [4.0, 5.0, 6.0, 2.0]);
        assert_eq!(packed.dir_range, [0.0, 1.0, 0.0, 100.0]);
        assert_eq!(packed.color_spot, [0.0, 0.5, 2.0, 0.7]);
        assert_eq!(packed.params, [0.9, 0.0, 0.0, 0.0]);
    }

    /// GPU probe: the player HEV flashlight lights a dark textured chunk in
    /// its cone with the analytic spot falloff, contributes nothing off-cone
    /// or when disabled, and toggling it never rebuilds scene caches.
    /// White albedo, zero baked vertex light, no lightmap; camera at origin
    /// looking +X at a quad at x=10 with normal -X. Flashlight at the eye:
    /// intensity 1, range 100 -> (1 - 10/100)^2 = 0.81 linear (~232 sRGB).
    #[test]
    fn flashlight_lights_dark_chunk_in_cone_and_is_uniform_only() {
        let Some(mut renderer) = try_renderer() else {
            return;
        };
        let camera = camera_looking_plus_x();
        let make_scene = || {
            let mut chunk = quad_at(10.0, 5.0, [0.0, 0.0, 0.0], quad_uvs(), Some(0));
            chunk.normals = vec![[-1.0, 0.0, 0.0]; 4];
            chunk.vertex_light = vec![[0.0, 0.0, 0.0]; 4];
            RenderScene {
                chunks: vec![chunk],
                textures: vec![solid_color_texture(
                    "flashlight-probe",
                    [255, 255, 255, 255],
                )],
                ..Default::default()
            }
        };
        let scene = make_scene();

        // Baseline: no flashlight -> black.
        renderer.set_flashlight(None);
        let dark = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("baseline render");
        let dark_px = center(&dark);
        assert!(
            dark_px.iter().take(3).all(|&v| v < 20),
            "no flashlight should render black: {dark_px:?}"
        );
        let cache_before = renderer.cache_rebuilds();
        let geometry_before = renderer.geometry_rebuilds();

        // In-cone flashlight: 0.81 linear white at the centre.
        let desc = FlashlightDesc {
            position: [0.0, 0.0, 0.0],
            direction: [1.0, 0.0, 0.0],
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range: 100.0,
            inner_cos: 0.9,
            outer_cos: 0.7,
        };
        renderer.set_flashlight(Some(desc));
        let lit = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("flashlight render");
        let lit_px = center(&lit);
        let expected = linear_to_srgb_byte(0.81).round() as u8;
        println!("flashlight GPU probe: {lit_px:?} expected ~{expected}");
        assert_pixel_close(lit_px, [expected; 3], 4, "flashlight 0.81 linear");

        // Off-cone (beam points away from quad): no contribution -> black.
        renderer.set_flashlight(Some(FlashlightDesc {
            direction: [-1.0, 0.0, 0.0],
            ..desc
        }));
        let off_cone = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("off-cone render");
        let off_px = center(&off_cone);
        assert!(
            off_px.iter().take(3).all(|&v| v < 20),
            "off-cone flashlight must not light the quad: {off_px:?}"
        );

        // Toggling back off restores the dark baseline; no cache rebuilds.
        renderer.set_flashlight(None);
        let dark_again = renderer
            .render_rgba(&scene, &camera, SIZE, SIZE)
            .expect("disabled render");
        let again_px = center(&dark_again);
        assert!(
            again_px.iter().take(3).all(|&v| v < 20),
            "flashlight off restores dark rendering: {again_px:?}"
        );
        assert_eq!(
            renderer.cache_rebuilds(),
            cache_before,
            "flashlight toggles are uniform-only (no scene cache rebuild)"
        );
        assert_eq!(
            renderer.geometry_rebuilds(),
            geometry_before,
            "flashlight toggles are uniform-only (no geometry rebuild)"
        );
    }
}
