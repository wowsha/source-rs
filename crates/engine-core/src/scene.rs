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

/// Pixel payload of one [`TextureLevel`]: tightly packed RGBA8 (sRGB for
/// colour textures) or tightly packed linear RGBA f32 (HDR textures, values
/// above 1.0 preserved).
#[derive(Debug, Clone, PartialEq)]
pub enum TextureLevelData {
    Rgba8(Vec<u8>),
    Rgba32F(Vec<f32>),
}

impl Default for TextureLevelData {
    fn default() -> Self {
        TextureLevelData::Rgba8(Vec::new())
    }
}

/// One mip level of a [`TextureData`], largest first (level 0 = full size).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextureLevel {
    pub width: u32,
    pub height: u32,
    /// Tightly packed pixel data: Rgba8 = `width * height * 4` bytes,
    /// Rgba32F = `width * height * 4` f32 values.
    pub data: TextureLevelData,
}

impl TextureLevel {
    pub fn rgba8(width: u32, height: u32, bytes: Vec<u8>) -> Self {
        Self {
            width,
            height,
            data: TextureLevelData::Rgba8(bytes),
        }
    }

    pub fn rgba32f(width: u32, height: u32, values: Vec<f32>) -> Self {
        Self {
            width,
            height,
            data: TextureLevelData::Rgba32F(values),
        }
    }
}

/// A CPU-side texture ready for upload.
///
/// Legacy fields (`width`, `height`, `rgba8`) always carry mip 0 as RGBA8
/// (HDR mip 0 clamped/rounded for compatibility). [`Self::mips`] optionally
/// carries the decoded mip chain starting at level 0, preserving HDR f32
/// texels; when `mips` is non-empty the renderer uploads it instead of the
/// legacy fields (and generates mips from `rgba8` when `mips` is empty).
/// For LDR textures level 0's payload may be left empty in `mips` to avoid
/// duplicating `rgba8`; the renderer then reads level 0 from `rgba8`.
#[derive(Debug, Clone, Default)]
pub struct TextureData {
    /// Asset path/key, e.g. `materials/brick/brickfloor001a.vtf`.
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    /// Optional mip chain (index 0 = full size, largest first). LDR level 0
    /// may have an empty byte payload (read from `rgba8`); HDR level 0
    /// carries its linear f32 texels. Empty keeps the legacy mip-0-only
    /// upload path (renderer generates the remaining mip levels).
    pub mips: Vec<TextureLevel>,
}

/// One CPU-side cubemap ready for upload as a cube texture.
///
/// Faces are RGBA8, tightly packed (`size * size * 4` bytes each), in
/// Source VTF face order, which is also the WebGPU/D3D cube-map face
/// order:
/// `0 = +X (right), 1 = -X (left), 2 = +Y (back), 3 = -Y (front),
/// 4 = +Z (up), 5 = -Z (down)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CubemapData {
    /// Asset path/key, e.g. `materials/maps/d1_trainstation_01/c-5360_-1771_26.vtf`.
    pub name: String,
    /// Face edge length in pixels.
    pub size: u32,
    /// Six faces in the order documented on [`CubemapData`].
    pub faces: [Vec<u8>; 6],
}

/// A lump-42 cubemap sample position and the cubemap resolved for it.
///
/// Source selects the environment cubemap for an entity or world face
/// by the nearest baked cubemap sample (`env_cubemap`). World faces
/// whose synthetic material name embeds an origin (`maps/<map>/<base>_<x>_<y>_<z>`)
/// use that origin; props use their origin/lighting origin; anything
/// else falls back to its centroid.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct CubemapSample {
    /// Sample origin in Hammer units (lump-42 integer origin as f32).
    pub origin: [f32; 3],
    /// Index into `RenderScene::cubemaps`; `None` when the baked cubemap
    /// VTF could not be resolved.
    pub cubemap: Option<u32>,
}

/// Neutral-centre squared distance from `pos` to `sample.origin`.
fn cubemap_distance2(pos: [f32; 3], origin: [f32; 3]) -> Option<f32> {
    let mut d2 = 0.0f32;
    for axis in 0..3 {
        let d = pos[axis] - origin[axis];
        if !d.is_finite() {
            return None;
        }
        d2 += d * d;
    }
    d2.is_finite().then_some(d2)
}

/// Nearest resolved cubemap sample to `pos` (squared Euclidean
/// distance, ties keep the earlier sample). Samples with no resolved
/// cubemap are skipped; a non-finite query position falls back to the
/// first resolved sample. `None` when no sample has a cubemap.
pub fn nearest_cubemap_sample(samples: &[CubemapSample], pos: [f32; 3]) -> Option<u32> {
    let mut best: Option<(f32, u32)> = None;
    for sample in samples {
        let Some(cubemap) = sample.cubemap else {
            continue;
        };
        let Some(d2) = cubemap_distance2(pos, sample.origin) else {
            continue;
        };
        if best.is_none_or(|(best_d2, _)| d2 < best_d2) {
            best = Some((d2, cubemap));
        }
    }
    best.map(|(_, cubemap)| cubemap)
        .or_else(|| samples.iter().find_map(|sample| sample.cubemap))
}

/// Environment-map (`$envmap`) reflection parameters for one
/// [`MeshChunk`]. Defaults mirror noclip's `Material_Generic`
/// parameters: white tint, no contrast boost, saturation 1, mirror-like
/// `$fresnelreflection` 1, no light scaling, no base-alpha mask.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvmapParams {
    /// Index into `RenderScene::cubemaps`.
    pub cubemap: u32,
    /// Optional `$envmapmask` (or bump-alpha mask) texture index into
    /// `RenderScene::textures`. `None` = factor 1.
    pub mask_texture: Option<u32>,
    /// Sample the mask's alpha channel (`$normalmapalphaenvmapmask` on a
    /// bumpmap's alpha) instead of its RGB (`$envmapmask`).
    pub mask_alpha: bool,
    /// `$envmaptint` (default white).
    pub tint: [f32; 3],
    /// `$envmapcontrast` (default 0): `mix(c, c*c, contrast)`.
    pub contrast: f32,
    /// `$envmapsaturation` (default 1): `mix(luma, c, saturation)`.
    pub saturation: f32,
    /// `$fresnelreflection` (default 1): `mix(fresnel, 1, value)`;
    /// 1 = mirror, 0 = fresnel-weighted.
    pub fresnel_reflection: f32,
    /// `$envmaplightscale` (default 0): scale reflection toward the
    /// diffuse light term.
    pub light_scale: f32,
    /// `$basealphaenvmapmask`: multiply by `1 - base_texture.a`.
    pub base_alpha_mask: bool,
}

impl Default for EnvmapParams {
    fn default() -> Self {
        Self {
            cubemap: 0,
            mask_texture: None,
            mask_alpha: false,
            tint: [1.0, 1.0, 1.0],
            contrast: 0.0,
            saturation: 1.0,
            fresnel_reflection: 1.0,
            light_scale: 0.0,
            base_alpha_mask: false,
        }
    }
}

/// Phong specular parameters (`$phong` on `VertexLitGeneric`, Source's
/// Skin path) for one [`MeshChunk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhongParams {
    /// `$phongexponent` (default 5) when no exponent texture is used.
    pub exponent: f32,
    /// `$phongexponentfactor` (default 149): with an exponent texture,
    /// `exponent = 1 + exponent_factor * texture.r`.
    pub exponent_factor: f32,
    /// Optional `$phongexponenttexture` index into `RenderScene::textures`.
    /// Red scales the exponent; green masks `$phongalbedotint`.
    pub exponent_texture: Option<u32>,
    /// `$phongtint` (default white).
    pub tint: [f32; 3],
    /// `$phongboost` (default 1).
    pub boost: f32,
    /// `$phongfresnelranges` `[low, mid, high]` (default `[0, 0.5, 1]`).
    pub fresnel_ranges: [f32; 3],
    /// `$phongalbedotint`: mix the tint toward albedo by the exponent
    /// texture's green channel.
    pub albedo_tint: bool,
    /// `$phongalbedoboost` (default 1).
    pub albedo_boost: f32,
    /// `$basemapalphaphongmask`: use the base texture alpha as the
    /// specular mask.
    pub base_alpha_mask: bool,
    /// `$invertphongmask`: invert the specular mask.
    pub invert_mask: bool,
}

impl Default for PhongParams {
    fn default() -> Self {
        Self {
            exponent: 5.0,
            exponent_factor: 149.0,
            exponent_texture: None,
            tint: [1.0, 1.0, 1.0],
            boost: 1.0,
            fresnel_ranges: [0.0, 0.5, 1.0],
            albedo_tint: false,
            albedo_boost: 1.0,
            base_alpha_mask: false,
            invert_mask: false,
        }
    }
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

/// Parsed `Water` shader parameters for one [`MeshChunk`] (see
/// `engine-assets::water_settings` and the shipped water VMTs).
///
/// Colours are linear-light RGB (display VMT colours are gamma-linearised
/// by the producer before they reach shaders). Texture fields are indices
/// into `RenderScene::textures`; `None` leaves the corresponding shader
/// branch disabled. Distances/amounts are in Source units / VMT units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterParams {
    /// `$normalmap` normal map (tangent-space RGB).
    pub normal_map: Option<u32>,
    /// `$normalmap2` optional second normal map (dual-layer scrolling).
    pub normal_map2: Option<u32>,
    /// `$flowmap` / `$bumpmap` flow/DUDV map (RG displacement).
    pub flow_map: Option<u32>,
    /// `$refractamount` (distortion scale; Source default 0).
    pub refract_amount: f32,
    /// `$refracttint` (linear).
    pub refract_tint: [f32; 3],
    /// `$reflectamount` (reflection strength/distortion scale, VMT default 0.8).
    pub reflect_amount: f32,
    /// `$reflecttint` (linear).
    pub reflect_tint: [f32; 3],
    /// `$fogenable` (water-volume fog on/off).
    pub fog_enabled: bool,
    /// `$fogcolor` (linear).
    pub fog_color: [f32; 3],
    /// `$fogstart` / `$fognear`.
    pub fog_start: f32,
    /// `$fogend` / `$fogfar`.
    pub fog_end: f32,
    /// `$scroll1` xy UV scroll velocity (UV units/second).
    pub scroll1: [f32; 2],
    /// `$scroll2` xy UV scroll velocity.
    pub scroll2: [f32; 2],
    /// `$scale` xy texture scale.
    pub normal_scale: [f32; 2],
    /// `$cheapwaterstartdistance` (default 500).
    pub cheap_start: f32,
    /// `$cheapwaterenddistance` (default 1000).
    pub cheap_end: f32,
    /// `$forcecheap`.
    pub force_cheap: bool,
    /// `$forceenvmap`.
    pub force_envmap: bool,
    /// `$waterblurrefract`.
    pub blur_refract: bool,
    /// `$abovewater` (default true; beneath-water materials set 0).
    pub above_water: bool,
    /// `$flow_bumpstrength` (default 1).
    pub flow_bump_strength: f32,
    /// `$flow_timeintervalinseconds` (default 0.4).
    pub flow_time_interval: f32,
    /// `$flow_uvscrolldistance` (default 0.2).
    pub flow_scroll_distance: f32,
}

impl Default for WaterParams {
    fn default() -> Self {
        Self {
            normal_map: None,
            normal_map2: None,
            flow_map: None,
            refract_amount: 0.0,
            refract_tint: [1.0, 1.0, 1.0],
            reflect_amount: 0.8,
            reflect_tint: [1.0, 1.0, 1.0],
            fog_enabled: false,
            fog_color: [0.0, 0.0, 0.0],
            fog_start: 0.0,
            fog_end: 200.0,
            scroll1: [0.015, 0.011],
            scroll2: [-0.012, 0.017],
            normal_scale: [1.0, 1.0],
            cheap_start: 500.0,
            cheap_end: 1000.0,
            force_cheap: false,
            force_envmap: false,
            blur_refract: false,
            above_water: true,
            flow_bump_strength: 1.0,
            flow_time_interval: 0.4,
            flow_scroll_distance: 0.2,
        }
    }
}

/// Detail-texture blend modes (`$detailblendmode`, formulas mirrored from
/// `docs/RENDERER.md` §A.4 / noclip `Material_Generic.ts`).
pub mod detail_mode {
    /// `base * mix(1, 2 * detail, factor)`
    pub const MUL_DETAIL_2: u8 = 0;
    /// `base + detail * factor` (detail sampled as sRGB)
    pub const RGB_ADDITIVE: u8 = 1;
    /// `mix(base, detail, factor * detail.a)`
    pub const DETAIL_OVER_BASE: u8 = 2;
    /// `mix(base, detail, factor)`
    pub const FADE: u8 = 3;
    /// `mix(base.rgb, detail.rgb, factor * (1 - base.a))`, alpha = detail.a
    pub const BASE_OVER_DETAIL: u8 = 4;
    /// Post-light `base + detail * factor`
    pub const RGB_ADDITIVE_SELF_ILLUM: u8 = 5;
    /// Post-light threshold fade add
    pub const THRESHOLD_FADE: u8 = 6;
    /// `base * mix(1, 2 * mix(detail.r, detail.a, base.a), factor)`
    pub const MOD2X_SELECT_TWO_PATTERNS: u8 = 7;
    /// `mix(base, base * detail, factor)`
    pub const MULTIPLY: u8 = 8;
    /// `saturate(saturate(2 * base) * detail.a + (1 - detail.a)) * detail.rgb`
    pub const MASK_BY_DETAIL_ALPHA: u8 = 9;
    /// `saturate(2 * base) * detail.rgb` (alpha-mask base texture variant)
    pub const ALPHA_MASK_BASE_TEXTURE: u8 = 12;
}

/// Detail texture parameters for one [`MeshChunk`] (`$detail` family).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailParams {
    /// Index into `RenderScene::textures`.
    pub texture: u32,
    /// `$detailscale` (scalar expands to `[s, s]`).
    pub scale: [f32; 2],
    /// `$detailtexturetransform` / scale UV offset.
    pub offset: [f32; 2],
    /// `$detailblendfactor` (default 1).
    pub blend_factor: f32,
    /// `$detailblendmode` (see [`detail_mode`]).
    pub blend_mode: u8,
    /// `$detailtint` (default white).
    pub tint: [f32; 3],
}

impl Default for DetailParams {
    fn default() -> Self {
        Self {
            texture: 0,
            scale: [1.0, 1.0],
            offset: [0.0, 0.0],
            blend_factor: 1.0,
            blend_mode: detail_mode::MUL_DETAIL_2,
            tint: [1.0, 1.0, 1.0],
        }
    }
}

/// Bump/normal map parameters (`$bumpmap` / `$normalmap` / `$ssbump`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BumpParams {
    /// Index into `RenderScene::textures` (normal-map VTF).
    pub texture: u32,
    /// `$bumpscale` (default 1): XY normal perturbation strength.
    pub scale: f32,
    /// `$ssbump`: self-shadowed bump texture (RGB weights, no scale).
    pub ssbump: bool,
    /// `!$nodiffusebumplighting`: perturb diffuse lighting with the bump.
    pub diffuse_bump: bool,
}

impl Default for BumpParams {
    fn default() -> Self {
        Self {
            texture: 0,
            scale: 1.0,
            ssbump: false,
            diffuse_bump: true,
        }
    }
}

/// Self-illumination parameters (`$selfillum`, `$selfillummask`,
/// `$selfillumtint`, `$selfillumfresnel`, `$selfillumfresnelminmaxexp`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfIllumParams {
    /// Optional `$selfillummask` (or bump/envmap mask) texture index.
    pub mask_texture: Option<u32>,
    /// Sample the mask's alpha channel instead of RGB.
    pub mask_alpha: bool,
    /// Multiply the mask by the base texture alpha (`$basemapalpha...`).
    pub base_alpha_mask: bool,
    /// `$selfillumtint` (default white).
    pub color: [f32; 3],
    /// `$selfillumfresnel`.
    pub fresnel: bool,
    /// `$selfillumfresnelminmaxexp` `[min, max, exp]` (default `[0, 1, 1]`).
    pub fresnel_minmaxexp: [f32; 3],
}

impl Default for SelfIllumParams {
    fn default() -> Self {
        Self {
            mask_texture: None,
            mask_alpha: false,
            base_alpha_mask: false,
            color: [1.0, 1.0, 1.0],
            fresnel: false,
            fresnel_minmaxexp: [0.0, 1.0, 1.0],
        }
    }
}

/// Refract glass parameters (`Refract` shader: `$refractamount`,
/// `$refracttint`, optional `$refracttinttexture`, blur radius and normal
/// map). Evaluated against the opaque scene copy in `refract.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefractParams {
    /// `$refractamount` (UV distortion scale).
    pub amount: f32,
    /// `$refracttint` (linear-light RGB).
    pub tint: [f32; 3],
    /// Blur tap radius in UV pixels (`$refractblur`, default 1).
    pub blur: f32,
    /// Optional `$refracttinttexture` index into `RenderScene::textures`.
    pub tint_texture: Option<u32>,
    /// Optional `$normalmap` index; `None` uses the chunk's bump map (if
    /// any) or an undistorted sample.
    pub normal_map: Option<u32>,
    /// `$localrefract` (screen-space look-direction warp).
    pub local_refract: bool,
}

impl Default for RefractParams {
    fn default() -> Self {
        Self {
            amount: 0.2,
            tint: [1.0, 1.0, 1.0],
            blur: 1.0,
            tint_texture: None,
            normal_map: None,
            local_refract: false,
        }
    }
}

/// One dynamic world light selected for prop/entity shading (P6/P33):
/// a point, spotlight, or directional sky light evaluated per fragment
/// in `textured.wgsl` (noclip `WorldLight` shader layout).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DynamicLight {
    /// World position (point/spot); zero for directional lights.
    pub position: [f32; 3],
    /// Linear-light intensity colour (already style-scaled by the CPU).
    pub color: [f32; 3],
    /// Direction vector (spot/surface cone axis or directional light
    /// direction; unit length where relevant).
    pub direction: [f32; 3],
    /// Distance attenuation coefficients `(constant, linear, quadratic)`:
    /// `1 / (c + l*d + q*d^2)`.
    pub attenuation: [f32; 3],
    /// Shader light type: `0` none, `1` point, `2` spot, `3` directional.
    pub kind: f32,
    /// Spot penumbra exponent.
    pub exponent: f32,
    /// Spot inner cone cosine (`stopdot`, DistAttenuation.w).
    pub stopdot: f32,
    /// Spot outer cone cosine (`stopdot2`, Direction.w).
    pub stopdot2: f32,
}

/// Up to four dynamic world lights cached at a prop/entity lighting
/// origin (noclip `LightCache` top-4 by distance falloff × intensity).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DynamicLights {
    pub lights: [DynamicLight; 4],
}

impl DynamicLights {
    pub fn any_enabled(&self) -> bool {
        self.lights.iter().any(|light| light.kind > 0.5)
    }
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
    /// World-space vertex normals parallel to `positions` (props /
    /// vertex-lit meshes). Empty or a zero normal makes the renderer
    /// derive the face normal from screen-space geometry derivatives
    /// (world BSP surfaces).
    pub normals: Vec<[f32; 3]>,
    /// Environment-map reflection parameters (`$envmap`). `None` = no
    /// reflection stage. Only consumed by the textured path.
    pub envmap: Option<EnvmapParams>,
    /// Phong specular parameters (`$phong`). `None` = no specular.
    pub phong: Option<PhongParams>,
    /// `$halflambert`: wrapped diffuse `(N·L*0.5+0.5)^2` for the direct
    /// sun contribution on vertex-lit chunks.
    pub half_lambert: bool,
    /// Vertex-lit chunk (props): the renderer adds the direct sun term
    /// (`sun_color * visibility(normal, sun)` with Lambert or
    /// half-Lambert wrapping) on top of `vertex_light` / `tint`.
    /// World lightmapped chunks keep this false because their baked
    /// lightmap already contains the sun.
    pub vertex_lit: bool,
    /// Origin used for entity lighting and nearest-cubemap selection
    /// (props: origin or `lighting_origin`). `None` = derive from the
    /// synthetic material-name origin or the chunk centroid.
    pub lighting_origin: Option<[f32; 3]>,
    /// Parsed `Water` shader material parameters (`$normalmap`,
    /// `$refractamount`, `$fogcolor`, `$scroll1`/`$scroll2`, ...) for
    /// `SurfaceKind::Water` chunks. `None` keeps the procedural P18
    /// fallback parameters in the renderer.
    pub water: Option<WaterParams>,
    /// `$detail` texture parameters (`$detailscale`, `$detailblendmode`,
    /// `$detailblendfactor`, `$detailtint`). `None` = no detail blend.
    pub detail: Option<DetailParams>,
    /// `$bumpmap` / `$normalmap` / `$ssbump` parameters. `None` = flat
    /// normal (unless the vertex normal is present).
    pub bump: Option<BumpParams>,
    /// `$selfillum` emission parameters. `None` = no self-illumination.
    pub self_illum: Option<SelfIllumParams>,
    /// `Refract` glass parameters. Chunks with this set are drawn with
    /// the refracted-framebuffer pipeline in the translucent pass.
    pub refract: Option<RefractParams>,
    /// Unlit material (`UnlitGeneric`, `SolidEnergy`, bare unlit): skip
    /// lightmap/vertex-light shading.
    pub unlit: bool,
    /// `UnlitTwoTexture`: multiply the second texture (`texture2`) into
    /// the unlit base colour.
    pub unlit_two_texture: bool,
    /// `$treesway`: gentle vertex-shader wind displacement.
    pub tree_sway: bool,
    /// Top-4 dynamic world lights cached at this prop/entity's lighting
    /// origin (P6). `None` = no dynamic contribution (world lightmapped
    /// chunks, environment geometry).
    pub dynamic_lights: Option<DynamicLights>,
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
    /// `DecalModulate` decal: drawn in the translucent pass with
    /// multiplicative blending (`dst * mix(0.5, tex, tex.a)`), depth-tested
    /// without depth writes (infodecal blood/scorch decals).
    DecalModulate,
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
    /// Fixed exposure multiplier (used when auto-exposure adaptation is
    /// disabled, and as the initial adapted exposure when it is enabled).
    pub exposure: f32,
    /// Target brightness fraction (`mat_tonemap_percent_target` / 100):
    /// the 98th-percentile scene luminance is driven toward this value by
    /// the auto-exposure histogram.
    pub percent_target: f32,
    /// Lower bound of the log2 scene-luminance band used to clamp the
    /// auto-exposure goal. The goal exposure is clamped to
    /// `percent_target / 2^max_log_lum ..= percent_target / 2^min_log_lum`
    /// (and then to the renderer's global exposure range).
    pub min_log_lum: f32,
    /// Upper bound of the log2 scene-luminance band (see [`Self::min_log_lum`]).
    pub max_log_lum: f32,
    /// Auto-exposure adaptation rate (Source `SetTonemapRate`); `0`
    /// holds the current exposure.
    pub rate: f32,
    /// Bloom intensity multiplier (`env_tonemap_controller`
    /// `SetBloomScale`). `0` disables bloom; sensible HL2 default `1.0`.
    pub bloom_scale: f32,
}

/// Decoded Source colour-correction lookup table (`.raw`).
///
/// Source `.raw` LUTs are a 32×32×32 RGB888 cube (98,304 bytes, red
/// varies fastest, then green, then blue; see
/// `engine_assets::decode_color_correction_lut`). The renderer uploads
/// the RGBA8 expansion as a 3D `Rgba8Unorm` texture (display/gamma space,
/// no sRGB decode).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorCorrectionLut {
    /// Cube edge length (Source ships 32).
    pub size: u32,
    /// Tightly packed RGBA8 texels, `((b * size + g) * size + r) * 4` bytes.
    pub rgba8: Vec<u8>,
}

impl ColorCorrectionLut {
    /// Build the identity LUT for `size` (each entry's RGB equals its
    /// normalised `(r, g, b)` coordinate, quantised to 8 bits).
    pub fn identity(size: u32) -> Self {
        let size = size.max(1);
        let mut rgba8 = Vec::with_capacity((size * size * size * 4) as usize);
        let scale = 255.0 / (size - 1).max(1) as f32;
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    rgba8.extend_from_slice(&[
                        (r as f32 * scale).round().clamp(0.0, 255.0) as u8,
                        (g as f32 * scale).round().clamp(0.0, 255.0) as u8,
                        (b as f32 * scale).round().clamp(0.0, 255.0) as u8,
                        255,
                    ]);
                }
            }
        }
        Self { size, rgba8 }
    }

    /// Whether the payload matches `size^3` RGBA8 texels.
    pub fn is_valid(&self) -> bool {
        let Some(len) = self
            .size
            .checked_mul(self.size)
            .and_then(|n| n.checked_mul(self.size))
            .and_then(|n| n.checked_mul(4))
        else {
            return false;
        };
        self.size > 0 && self.rgba8.len() as u64 == u64::from(len)
    }
}

/// Active weighted colour-correction LUT for the scene (P24).
///
/// Absent (`RenderScene::color_correction == None`), invalid, or
/// `enabled == false` all select the identity fallback in the post pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorCorrectionDesc {
    /// Source LUT filename (`materials/correction/<name>.raw`), for logging
    /// and cache identity only.
    pub filename: String,
    /// Decoded 32³ RGBA8 lookup cube.
    pub lut: ColorCorrectionLut,
    /// Entity enable flag; `false` forces identity even when `weight > 0`.
    pub enabled: bool,
    /// Blend toward the LUT in display/gamma space (`0` = identity,
    /// `1` = full LUT). Values outside `[0, 1]` are clamped by the renderer.
    pub weight: f32,
}

/// Per-frame fog parameters (from `env_fog_controller`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogParams {
    pub enabled: bool,
    pub color: [f32; 3],
    pub start: f32,
    pub end: f32,
    pub max_density: f32,
}

/// One `fog_volume` brush region (P39): when the camera is inside the
/// world-space bounds, the renderer switches the per-frame fog to
/// `fog` (`None` = fall back to the map's master/base fog). Uniform-only:
/// changing fog never rebuilds cached geometry/textures.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FogVolume {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    /// Resolved `fogname` controller (`None` = master/base fog).
    pub fog: Option<FogParams>,
}

/// One `LEAFWATERDATA` underwater leaf volume (P39): camera positions
/// inside the leaf bounds and at/below `surface_z` (but not below `min_z`)
/// are underwater. `fog` is the optional water-material fog resolved by
/// the app (`$fogenable`/`$fogcolor`/`$fogstart`/`$fogend`); `None` uses
/// the renderer's blue-green underwater fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct UnderwaterVolume {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    pub surface_z: f32,
    pub min_z: f32,
    /// Water surface material name from the lump-36 surface texinfo.
    pub surface_material: Option<String>,
    pub fog: Option<FogParams>,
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

/// Runtime surface decal shape; selects the matching variant group in the
/// shipped decal atlas (or the legacy procedural fallback when no atlas is
/// supplied).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImpactDecalKind {
    #[default]
    Bullet,
    Shotgun,
    Crossbow,
    Energy,
    Scorch,
}

impl ImpactDecalKind {
    pub const COUNT: usize = 5;

    pub fn index(self) -> usize {
        match self {
            ImpactDecalKind::Bullet => 0,
            ImpactDecalKind::Shotgun => 1,
            ImpactDecalKind::Crossbow => 2,
            ImpactDecalKind::Energy => 3,
            ImpactDecalKind::Scorch => 4,
        }
    }
}

/// Blend mode for a runtime impact decal. `Alpha` is standard source-alpha
/// blending; `Modulate` multiplies the destination (Source `DecalModulate`
/// / scorch marks).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ImpactDecalBlend {
    #[default]
    Alpha,
    Modulate,
}

/// One runtime impact decal quad (bullet hole / scorch mark) rendered in
/// the decal pass after opaque/translucent geometry with depth testing and
/// no depth writes. Positions are Hammer units in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactDecal {
    pub position: [f32; 3],
    /// Unit surface normal (decal faces along this direction).
    pub normal: [f32; 3],
    /// Surface tangent hint used to orient the quad (projected onto the
    /// plane perpendicular to `normal`; falls back to an arbitrary
    /// perpendicular when degenerate).
    pub tangent: [f32; 3],
    /// Quad half-extent in world units.
    pub size: f32,
    /// In-plane rotation in radians.
    pub rotation: f32,
    /// Linear RGB multiplier.
    pub color: [f32; 3],
    /// Opacity multiplier in `[0, 1]`.
    pub alpha: f32,
    pub kind: ImpactDecalKind,
    /// Variant index within `kind`'s shipped decal texture group (e.g.
    /// `decals/concrete/shot1..5` -> 0..4). Ignored by the procedural
    /// fallback atlas.
    pub variant: u8,
    pub blend: ImpactDecalBlend,
}

impl Default for ImpactDecal {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            size: 4.0,
            rotation: 0.0,
            color: [1.0, 1.0, 1.0],
            alpha: 1.0,
            kind: ImpactDecalKind::Bullet,
            variant: 0,
            blend: ImpactDecalBlend::Alpha,
        }
    }
}

/// Packed real decal textures loaded from the shipped HL2 `materials/decals`
/// VMT/VTF assets and mirrored into [`RenderScene`] for the runtime impact
/// decal pass.
#[derive(Debug, Clone, Default)]
pub struct ImpactDecalAtlas {
    /// Packed RGBA8 atlas (sRGB colour + straight alpha).
    pub texture: TextureData,
    /// `[u0, v0, u1, v1]` UV rectangles per variant for each
    /// [`ImpactDecalKind`] index (Bullet, Shotgun, Crossbow, Energy, Scorch).
    pub uv_rects: [Vec<[f32; 4]>; ImpactDecalKind::COUNT],
    /// Full world-space `[width, height]` per variant, derived from the VTF
    /// pixel dimensions and VMT `$decalscale`.
    pub world_sizes: [Vec<[f32; 2]>; ImpactDecalKind::COUNT],
    /// Blend mode derived from each variant's VMT shader (`DecalModulate`
    /// vs `$translucent` alpha).
    pub blends: [Vec<ImpactDecalBlend>; ImpactDecalKind::COUNT],
    /// Source material names (`materials/decals/...vmt`) per variant.
    pub sources: [Vec<String>; ImpactDecalKind::COUNT],
    /// Content digest used by the renderer to re-upload only when the atlas
    /// actually changes.
    pub revision: u64,
}

/// Everything the renderer needs for one frame.
#[derive(Debug, Clone, Default)]
pub struct RenderScene {
    pub chunks: Vec<MeshChunk>,
    pub textures: Vec<TextureData>,
    pub cubemaps: Vec<CubemapData>,
    /// Baked cubemap sample positions with their resolved `cubemaps` index.
    pub cubemap_samples: Vec<CubemapSample>,
    pub lightmap_pages: Vec<LightmapPage>,
    pub fog: Option<FogParams>,
    pub sky: Option<SkyDesc>,
    pub sun: Option<SunDesc>,
    pub tonemap: Option<TonemapDesc>,
    /// Active weighted colour-correction 3D LUT (`color_correction`
    /// entity / runtime event). `None` = identity fallback.
    pub color_correction: Option<ColorCorrectionDesc>,
    /// Optional override for the planar water-reflection plane height
    /// (`z` in Hammer units), e.g. the leaf-water surface under the
    /// camera. `None` lets the renderer derive it from the nearest visible
    /// above-water `Water` chunk. Uniform-only: not part of the cache
    /// signature.
    pub water_reflection_plane: Option<f32>,
    /// `fog_volume` regions (P39) and their optional target fog
    /// controllers; the renderer picks the first containing the camera.
    pub fog_volumes: Vec<FogVolume>,
    /// Leaf-water underwater volumes (P39) from lump 36 + leaf bboxes;
    /// drive camera-underwater fog and the planar reflection plane.
    pub underwater_volumes: Vec<UnderwaterVolume>,
    /// Revision counter for in-place `lightmap_pages` content updates
    /// (runtime light-style repacks, P1). The renderer re-uploads page
    /// textures when this changes without rebuilding geometry/bind groups.
    pub lightmap_revision: u64,
    /// Runtime impact decals (bullet holes / scorch marks) drawn in a
    /// per-frame decal pass after the static world. Kept outside the scene
    /// cache signature: changing this list never rebuilds cached geometry.
    pub impact_decals: Vec<ImpactDecal>,
    /// Real shipped decal textures packed by the app. `None` keeps the
    /// renderer's procedural fallback atlas (tests / content-less runs).
    pub impact_decal_atlas: Option<ImpactDecalAtlas>,
}

impl RenderScene {
    pub fn triangle_count(&self) -> usize {
        self.chunks.iter().map(|c| c.indices.len() / 3).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_cubemap_sample_picks_closest_resolved_sample() {
        let samples = [
            CubemapSample {
                origin: [0.0, 0.0, 0.0],
                cubemap: Some(10),
            },
            CubemapSample {
                origin: [100.0, 0.0, 0.0],
                cubemap: Some(11),
            },
            CubemapSample {
                origin: [5.0, 0.0, 0.0],
                cubemap: None,
            },
            CubemapSample {
                origin: [10.0, 0.0, 0.0],
                cubemap: Some(12),
            },
        ];
        assert_eq!(nearest_cubemap_sample(&samples, [4.0, 0.0, 0.0]), Some(10));
        // The nearer sample at (5,0,0) is unresolved (None) and skipped.
        assert_eq!(nearest_cubemap_sample(&samples, [6.0, 0.0, 0.0]), Some(12));
        assert_eq!(
            nearest_cubemap_sample(&samples, [100.0, 0.0, 0.0]),
            Some(11)
        );
        // Non-finite query falls back to the first resolved sample.
        assert_eq!(
            nearest_cubemap_sample(&samples, [f32::NAN, 0.0, 0.0]),
            Some(10)
        );
        assert_eq!(nearest_cubemap_sample(&[], [0.0; 3]), None);
        assert_eq!(
            nearest_cubemap_sample(
                &[CubemapSample {
                    origin: [0.0; 3],
                    cubemap: None,
                }],
                [0.0; 3]
            ),
            None
        );
    }

    #[test]
    fn envmap_and_phong_defaults_match_noclip() {
        let env = EnvmapParams::default();
        assert_eq!(env.tint, [1.0, 1.0, 1.0]);
        assert_eq!(env.contrast, 0.0);
        assert_eq!(env.saturation, 1.0);
        assert_eq!(env.fresnel_reflection, 1.0);
        assert_eq!(env.light_scale, 0.0);
        assert!(!env.base_alpha_mask);
        let phong = PhongParams::default();
        assert_eq!(phong.exponent, 5.0);
        assert_eq!(phong.boost, 1.0);
        assert_eq!(phong.fresnel_ranges, [0.0, 0.5, 1.0]);
    }
}
