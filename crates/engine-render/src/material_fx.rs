//! Environment-map reflection and Phong/half-Lambert material parameters.
//!
//! Material-fx parameters ride in one small storage buffer per scene
//! (group 1 binding 9), indexed per vertex through `Vertex::fx_index`
//! (location 9). The fragment shader (`textured.wgsl`) reads the
//! [`MaterialFxUniform`] for the chunk and evaluates:
//!
//! - envmap reflection (noclip `Material_Generic.ts:849-876`):
//!   `CalcReflection(N, toEye)` cube lookup, `$envmaptint`, optional mask
//!   texture (`$envmapmask` rgb or bumpmap alpha), `$basealphaenvmapmask`,
//!   optional diffuse-light scale, contrast/saturation grading, and the
//!   fresnel blend `mix(fresnel, 1, $fresnelreflection)`;
//! - Phong specular (`$phong` on `VertexLitGeneric`):
//!   `pow(saturate(R·L), exponent) * saturate(N·L) * light * fresnel`,
//!   with `$phongfresnelranges`, `$phongtint`/`$phongboost`,
//!   `$phongalbedotint` + `$phongexponenttexture`, specular masks;
//! - direct sun diffuse for vertex-lit chunks (props): `normal·sun` or
//!   the wrapped `$halflambert` term `(normal·sun * 0.5 + 0.5)^2`
//!   (phong forces half-Lambert on, matching noclip).
//!
//! This module also holds the cubemap GPU upload and the CPU mirrors of
//! the shader formulae used by tests.

use engine_core::scene::{CubemapData, DynamicLights, MeshChunk};

/// Per-chunk material-fx uniform, laid out like the WGSL
/// `MaterialFx` struct (seven `vec4<f32>`, 112 bytes).
///
/// Field packing:
/// - `envmap_tint_enabled`: rgb `$envmaptint`, w = envmap enabled (0/1)
/// - `envmap_grade`: x contrast, y saturation, z fresnel_reflection,
///   w light_scale
/// - `flags`: x envmap base alpha mask, y phong enabled, z phong albedo
///   tint, w base-map alpha phong mask
/// - `phong_tint_boost`: rgb `$phongtint`, w `$phongboost`
/// - `phong_params`: x exponent (or exponent factor), y albedo boost,
///   z invert phong mask, w vertex-lit (apply direct sun)
/// - `phong_fresnel`: xyz `$phongfresnelranges`, w half-Lambert
/// - `extra`: x envmap mask alpha channel, y phong exponent texture
///   present, zw reserved zero
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialFxUniform {
    pub envmap_tint_enabled: [f32; 4],
    pub envmap_grade: [f32; 4],
    pub flags: [f32; 4],
    pub phong_tint_boost: [f32; 4],
    pub phong_params: [f32; 4],
    pub phong_fresnel: [f32; 4],
    pub extra: [f32; 4],
}

fn finite_or(value: f32, fallback: f32) -> f32 {
    if value.is_finite() { value } else { fallback }
}

impl MaterialFxUniform {
    /// All-disabled entry (also bound at array index 0 for unused slots).
    pub(crate) fn disabled() -> Self {
        Self {
            envmap_tint_enabled: [1.0, 1.0, 1.0, 0.0],
            envmap_grade: [0.0, 1.0, 1.0, 0.0],
            flags: [0.0; 4],
            phong_tint_boost: [1.0, 1.0, 1.0, 1.0],
            phong_params: [5.0, 1.0, 0.0, 0.0],
            phong_fresnel: [0.0, 0.5, 1.0, 0.0],
            extra: [0.0; 4],
        }
    }

    /// Package a chunk's envmap/phong/sun flags. `envmap_valid` is false
    /// when the chunk requested an envmap but no usable cubemap uploaded;
    /// the reflection stage then stays disabled while the rest works.
    pub(crate) fn from_chunk(chunk: &MeshChunk, envmap_valid: bool) -> Self {
        let mut fx = Self::disabled();
        fx.phong_fresnel[3] = if chunk.half_lambert { 1.0 } else { 0.0 };
        fx.phong_params[3] = if chunk.vertex_lit { 1.0 } else { 0.0 };
        if let Some(env) = chunk.envmap {
            let tint = env.tint.map(|v| finite_or(v, 1.0));
            fx.envmap_tint_enabled = [
                tint[0],
                tint[1],
                tint[2],
                if envmap_valid { 1.0 } else { 0.0 },
            ];
            fx.envmap_grade = [
                finite_or(env.contrast, 0.0),
                finite_or(env.saturation, 1.0),
                finite_or(env.fresnel_reflection, 1.0),
                finite_or(env.light_scale, 0.0),
            ];
            fx.flags[0] = if env.base_alpha_mask { 1.0 } else { 0.0 };
            fx.extra[0] = if env.mask_alpha { 1.0 } else { 0.0 };
        }
        if let Some(ph) = chunk.phong {
            let tint = ph.tint.map(|v| finite_or(v, 1.0));
            let boost = finite_or(ph.boost, 1.0).max(0.0);
            fx.flags[1] = 1.0;
            // noclip only defines USE_PHONG_ALBEDO_TINT together with the
            // exponent texture (the green channel is the tint mask).
            fx.flags[2] = if ph.albedo_tint && ph.exponent_texture.is_some() {
                1.0
            } else {
                0.0
            };
            fx.flags[3] = if ph.base_alpha_mask { 1.0 } else { 0.0 };
            fx.phong_tint_boost = [tint[0], tint[1], tint[2], boost];
            let (exponent, has_exponent_texture) = match ph.exponent_texture {
                Some(_) => (finite_or(ph.exponent_factor, 149.0).max(0.0), 1.0),
                None => (finite_or(ph.exponent, 5.0).max(0.01), 0.0),
            };
            fx.phong_params = [
                exponent,
                finite_or(ph.albedo_boost, 1.0),
                if ph.invert_mask { 1.0 } else { 0.0 },
                if chunk.vertex_lit { 1.0 } else { 0.0 },
            ];
            let defaults = [0.0, 0.5, 1.0];
            fx.phong_fresnel = [
                finite_or(ph.fresnel_ranges[0], defaults[0]),
                finite_or(ph.fresnel_ranges[1], defaults[1]),
                finite_or(ph.fresnel_ranges[2], defaults[2]),
                if chunk.half_lambert { 1.0 } else { 0.0 },
            ];
            fx.extra[1] = has_exponent_texture;
        }
        fx
    }
}

/// Extended per-chunk material parameters (detail, bump, self-illum,
/// refract, unlit/two-texture/tree-sway flags), laid out like the WGSL
/// `MaterialExt` struct (ten `vec4<f32>`, 160 bytes).
///
/// Kept separate from [`MaterialFxUniform`] so the envmap/phong uniform
/// layout and its storage binding stay unchanged.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct MaterialExtUniform {
    /// detail: xy scale, z blend factor, w blend mode
    pub detail: [f32; 4],
    /// detail tint rgb, w blend enabled
    pub detail_tint: [f32; 4],
    /// detail offset xy, z detail texture valid, w 0
    pub detail_offset: [f32; 4],
    /// self-illum tint rgb, w enabled
    pub self_illum: [f32; 4],
    /// self-illum fresnel flag, min, max, exp
    pub self_illum_params: [f32; 4],
    /// mask alpha, base alpha mask, has mask texture, 0
    pub self_illum_flags: [f32; 4],
    /// bump enabled, scale, ssbump, diffuse bump
    pub bump: [f32; 4],
    /// refract enabled, amount, blur, local refract
    pub refract: [f32; 4],
    /// refract tint rgb, w has tint texture
    pub refract_tint: [f32; 4],
    /// unlit, unlit two texture, tree sway, 0
    pub flags: [f32; 4],
}

impl MaterialExtUniform {
    pub(crate) fn disabled() -> Self {
        Self {
            detail: [1.0, 1.0, 1.0, 0.0],
            detail_tint: [1.0, 1.0, 1.0, 0.0],
            detail_offset: [0.0, 0.0, 0.0, 0.0],
            self_illum: [1.0, 1.0, 1.0, 0.0],
            self_illum_params: [0.0, 0.0, 1.0, 1.0],
            self_illum_flags: [0.0, 0.0, 0.0, 0.0],
            bump: [0.0, 1.0, 0.0, 1.0],
            refract: [0.0, 0.2, 1.0, 0.0],
            refract_tint: [1.0, 1.0, 1.0, 0.0],
            flags: [0.0, 0.0, 0.0, 0.0],
        }
    }

    /// Package a chunk's detail/bump/self-illum/refract/unlit stages.
    /// Validity booleans disable stages whose texture failed to upload.
    pub(crate) fn from_chunk(
        chunk: &MeshChunk,
        detail_valid: bool,
        bump_valid: bool,
        self_mask_valid: bool,
        refract_normal_valid: bool,
        refract_tint_valid: bool,
    ) -> Self {
        let mut ext = Self::disabled();
        if let Some(detail) = chunk.detail {
            let scale = detail.scale.map(|v| finite_or(v, 1.0));
            ext.detail = [
                scale[0],
                scale[1],
                finite_or(detail.blend_factor, 1.0).clamp(0.0, 1.0),
                f32::from(detail.blend_mode & 0x0f),
            ];
            let tint = detail.tint.map(|v| finite_or(v, 1.0));
            ext.detail_tint = [
                tint[0],
                tint[1],
                tint[2],
                if detail_valid { 1.0 } else { 0.0 },
            ];
            let offset = detail.offset.map(|v| finite_or(v, 0.0));
            ext.detail_offset = [
                offset[0],
                offset[1],
                if detail_valid { 1.0 } else { 0.0 },
                0.0,
            ];
        }
        if let Some(bump) = chunk.bump {
            ext.bump = [
                if bump_valid { 1.0 } else { 0.0 },
                finite_or(bump.scale, 1.0).max(0.0),
                if bump.ssbump { 1.0 } else { 0.0 },
                if bump.diffuse_bump { 1.0 } else { 0.0 },
            ];
        }
        if let Some(self_illum) = chunk.self_illum {
            let color = self_illum.color.map(|v| finite_or(v, 1.0));
            let params = self_illum.fresnel_minmaxexp;
            let defaults = [0.0, 1.0, 1.0];
            ext.self_illum = [
                color[0],
                color[1],
                color[2],
                if self_illum.mask_texture.is_some() && !self_mask_valid {
                    0.0
                } else {
                    1.0
                },
            ];
            ext.self_illum_params = [
                if self_illum.fresnel { 1.0 } else { 0.0 },
                finite_or(params[0], defaults[0]),
                finite_or(params[1], defaults[1]),
                finite_or(params[2], defaults[2]).max(0.01),
            ];
            ext.self_illum_flags = [
                if self_illum.mask_alpha { 1.0 } else { 0.0 },
                if self_illum.base_alpha_mask { 1.0 } else { 0.0 },
                if self_illum.mask_texture.is_some() && self_mask_valid {
                    1.0
                } else {
                    0.0
                },
                0.0,
            ];
        }
        if let Some(refract) = chunk.refract {
            let tint = refract.tint.map(|v| finite_or(v, 1.0));
            let normal_ok = refract.normal_map.is_none_or(|_| refract_normal_valid);
            ext.refract = [
                if normal_ok { 1.0 } else { 0.0 },
                finite_or(refract.amount, 0.2),
                finite_or(refract.blur, 1.0).clamp(0.0, 2.0),
                if refract.local_refract { 1.0 } else { 0.0 },
            ];
            ext.refract_tint = [
                tint[0],
                tint[1],
                tint[2],
                if refract.tint_texture.is_some() && refract_tint_valid {
                    1.0
                } else {
                    0.0
                },
            ];
        }
        ext.flags = [
            if chunk.unlit { 1.0 } else { 0.0 },
            if chunk.unlit_two_texture { 1.0 } else { 0.0 },
            if chunk.tree_sway { 1.0 } else { 0.0 },
            0.0,
        ];
        ext
    }
}

/// One dynamic world light laid out like the WGSL `WorldLight` struct
/// (four `vec4<f32>`, 64 bytes): `position_kind` = xyz position, w type
/// (0 none, 1 point, 2 spot, 3 directional); `color_exponent` = rgb
/// intensity, w spot exponent; `attenuation_stopdot` = xyz
/// (constant, linear, quadratic) attenuation, w inner cone cosine;
/// `direction_stopdot2` = xyz direction, w outer cone cosine.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DynamicLightUniform {
    pub position_kind: [f32; 4],
    pub color_exponent: [f32; 4],
    pub attenuation_stopdot: [f32; 4],
    pub direction_stopdot2: [f32; 4],
}

impl DynamicLightUniform {
    pub(crate) fn disabled() -> Self {
        Self {
            position_kind: [0.0; 4],
            color_exponent: [0.0; 4],
            attenuation_stopdot: [0.0; 4],
            direction_stopdot2: [0.0; 4],
        }
    }
}

/// Per-chunk top-4 dynamic world lights (256 bytes, matches the WGSL
/// `DynamicLightsUniform.lights` array bound at group 1 binding 18).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct DynamicLightsUniform {
    pub lights: [DynamicLightUniform; 4],
}

impl DynamicLightsUniform {
    pub(crate) fn disabled() -> Self {
        Self {
            lights: [DynamicLightUniform::disabled(); 4],
        }
    }

    pub(crate) fn from_lights(lights: Option<&DynamicLights>) -> Self {
        let mut uniform = Self::disabled();
        let Some(lights) = lights else {
            return uniform;
        };
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        for (slot, light) in uniform.lights.iter_mut().zip(lights.lights.iter()) {
            let kind = finite(light.kind, 0.0).round().clamp(0.0, 3.0);
            if kind < 0.5 {
                continue;
            }
            *slot = DynamicLightUniform {
                position_kind: [
                    finite(light.position[0], 0.0),
                    finite(light.position[1], 0.0),
                    finite(light.position[2], 0.0),
                    kind,
                ],
                color_exponent: [
                    finite(light.color[0], 0.0).max(0.0),
                    finite(light.color[1], 0.0).max(0.0),
                    finite(light.color[2], 0.0).max(0.0),
                    finite(light.exponent, 1.0),
                ],
                attenuation_stopdot: [
                    finite(light.attenuation[0], 0.0),
                    finite(light.attenuation[1], 0.0),
                    finite(light.attenuation[2], 1.0),
                    finite(light.stopdot, 1.0),
                ],
                direction_stopdot2: [
                    finite(light.direction[0], 0.0),
                    finite(light.direction[1], 0.0),
                    finite(light.direction[2], 1.0),
                    finite(light.stopdot2, 0.0),
                ],
            };
        }
        uniform
    }
}

/// FNV-1a digest of one material-fx entry's bytes, used by the scene
/// signature so parameter changes invalidate cached geometry/buffers.
pub(crate) fn fx_digest<T: bytemuck::Pod>(fx: &T) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &byte in bytemuck::bytes_of(fx) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// World-space vertex normal for `index`: normalized when present,
/// finite and non-zero, else `[0, 0, 0]` (the shader's signal to derive
/// the face normal from geometry derivatives).
pub(crate) fn chunk_vertex_normal(chunk: &MeshChunk, index: usize) -> [f32; 3] {
    let Some(normal) = chunk.normals.get(index) else {
        return [0.0; 3];
    };
    if normal.iter().any(|v| !v.is_finite()) {
        return [0.0; 3];
    }
    let len2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if len2 <= 1e-12 {
        return [0.0; 3];
    }
    let inv = 1.0 / len2.sqrt();
    [normal[0] * inv, normal[1] * inv, normal[2] * inv]
}

/// One uploaded cubemap (`Texture` kept alive alongside its cube view).
pub(crate) struct UploadedCubemap {
    #[allow(dead_code)]
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
}

/// Upload six faces of an sRGB RGBA8 cubemap. Malformed entries (zero or
/// oversized size, mismatched face byte lengths) upload as `None`;
/// chunks referencing them simply disable the reflection stage.
pub(crate) fn upload_cubemap(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cubemap: &CubemapData,
) -> Option<UploadedCubemap> {
    let size = cubemap.size;
    let max_dimension = device.limits().max_texture_dimension_2d;
    if size == 0 || size > max_dimension {
        return None;
    }
    let expected_len = (size as usize).checked_mul(size as usize)?.checked_mul(4)?;
    if cubemap.faces.iter().any(|face| face.len() != expected_len) {
        return None;
    }
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("engine-render:cubemap"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let unpadded_row = size as usize * 4;
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
    let padded_row = unpadded_row.div_ceil(alignment) * alignment;
    let bytes_per_row = u32::try_from(padded_row).ok()?;
    for (face_index, face) in cubemap.faces.iter().enumerate() {
        let mut padded: Vec<u8> = Vec::new();
        let data: &[u8] = if padded_row == unpadded_row {
            face
        } else {
            padded.resize(padded_row * size as usize, 0);
            for row in 0..size as usize {
                let src = row * unpadded_row;
                let dst = row * padded_row;
                padded[dst..dst + unpadded_row].copy_from_slice(&face[src..src + unpadded_row]);
            }
            &padded
        };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: face_index as u32,
                },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(size),
            },
            wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
        );
    }
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("engine-render:cubemap-view"),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    Some(UploadedCubemap { texture, view })
}

/// Cubemap sampler: linear filtering, clamp-to-edge; mip 0 only.
pub(crate) fn make_cubemap_sampler(device: &wgpu::Device) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("engine-render:cubemap-sampler"),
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

/// CPU mirrors of the shader formulae below (tests / synthetic probes).
#[cfg(test)]
pub(crate) mod cpu {
    pub(crate) fn normalize(v: [f32; 3]) -> [f32; 3] {
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len <= 1e-12 {
            [0.0, 0.0, 1.0]
        } else {
            [v[0] / len, v[1] / len, v[2] / len]
        }
    }

    pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    /// noclip `CalcReflection(N, PositionToEye)`:
    /// `2 * dot(N, V) * N - dot(N, N) * V`, with `V` toward the eye.
    pub(crate) fn reflect_dir(normal: [f32; 3], to_eye: [f32; 3]) -> [f32; 3] {
        let n = normalize(normal);
        let v = normalize(to_eye);
        let d = dot(n, v);
        normalize([
            2.0 * d * n[0] - v[0],
            2.0 * d * n[1] - v[1],
            2.0 * d * n[2] - v[2],
        ])
    }

    /// noclip `CalcFresnelTerm2`: `(1 - max(0, NdotV))^2`.
    pub(crate) fn fresnel_term(dot_nv: f32) -> f32 {
        let f = (1.0 - dot_nv.max(0.0)).max(0.0);
        f * f
    }

    /// noclip `CalcFresnelTerm2Ranges` / SDK piecewise fresnel ranges.
    pub(crate) fn fresnel_ranges(dot_nv: f32, ranges: [f32; 3]) -> f32 {
        let f = fresnel_term(dot_nv);
        if f <= 0.5 {
            let t = (f / 0.5).clamp(0.0, 1.0);
            ranges[0] + (ranges[1] - ranges[0]) * t
        } else {
            let t = ((f - 0.5) / 0.5).clamp(0.0, 1.0);
            ranges[1] + (ranges[2] - ranges[1]) * t
        }
    }

    /// noclip `WorldLightCalcVisibility` half-Lambert term.
    pub(crate) fn half_lambert_visibility(ndl: f32) -> f32 {
        let wrapped = ndl * 0.5 + 0.5;
        wrapped * wrapped
    }

    /// Full noclip envmap grading chain for one reflected sample.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn envmap_grade(
        sample: [f32; 3],
        tint: [f32; 3],
        mask: [f32; 3],
        base_alpha_factor: f32,
        contrast: f32,
        saturation: f32,
        fresnel: f32,
        fresnel_reflection: f32,
        light_scale: f32,
        diffuse_light: [f32; 3],
    ) -> [f32; 3] {
        let mut c = std::array::from_fn(|i| sample[i] * tint[i] * mask[i] * base_alpha_factor);
        for (slot, light) in c.iter_mut().zip(diffuse_light) {
            let saturated_light = light.clamp(0.0, 1.0);
            *slot *= 1.0 + (saturated_light - 1.0) * light_scale;
        }
        for slot in &mut c {
            *slot += (*slot * *slot - *slot) * contrast;
        }
        let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
        for slot in &mut c {
            *slot = luma + (*slot - luma) * saturation;
        }
        let fresnel_mul = fresnel + (1.0 - fresnel) * fresnel_reflection;
        c.map(|v| v * fresnel_mul)
    }

    /// noclip `WorldLightCalcSpecular` + final specular tint/mask/boost.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn phong_specular(
        normal: [f32; 3],
        to_eye: [f32; 3],
        light_dir: [f32; 3],
        light_color: [f32; 3],
        exponent: f32,
        fresnel: f32,
        tint: [f32; 3],
        boost: f32,
        mask: f32,
    ) -> [f32; 3] {
        let n = normalize(normal);
        let l = normalize(light_dir);
        let reflect = reflect_dir(n, to_eye);
        let nol = dot(n, l).clamp(0.0, 1.0);
        let rol = dot(reflect, l).clamp(0.0, 1.0);
        let spec = rol.powf(exponent.max(1e-3)) * nol * fresnel * mask;
        [0, 1, 2].map(|i| light_color[i] * spec * tint[i] * boost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cpu::*;

    #[test]
    fn uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<MaterialFxUniform>(), 112);
        assert_eq!(std::mem::size_of::<MaterialExtUniform>(), 160);
        let fx = MaterialFxUniform::disabled();
        assert_eq!(fx.envmap_tint_enabled[3], 0.0);
        assert_eq!(fx.flags[1], 0.0);
        let ext = MaterialExtUniform::disabled();
        assert_eq!(ext.detail_tint[3], 0.0);
        assert_eq!(ext.flags[0], 0.0);
        let default = MeshChunk::default();
        let built = MaterialFxUniform::from_chunk(&default, true);
        assert_eq!(built.envmap_tint_enabled[3], 0.0);
        assert_eq!(built.flags[1], 0.0);
        let built_ext = MaterialExtUniform::from_chunk(&default, true, true, true, true, true);
        assert_eq!(built_ext, MaterialExtUniform::disabled());
    }

    #[test]
    fn ext_uniform_packs_detail_bump_selfillum_refract_and_flags() {
        use engine_core::scene::{BumpParams, DetailParams, RefractParams, SelfIllumParams};
        let chunk = MeshChunk {
            detail: Some(DetailParams {
                texture: 1,
                scale: [4.0, 8.0],
                offset: [0.25, 0.5],
                blend_factor: 0.75,
                blend_mode: 8,
                tint: [0.5, 0.6, 0.7],
            }),
            bump: Some(BumpParams {
                texture: 2,
                scale: 2.0,
                ssbump: true,
                diffuse_bump: false,
            }),
            self_illum: Some(SelfIllumParams {
                mask_texture: Some(3),
                mask_alpha: true,
                base_alpha_mask: true,
                color: [1.0, 0.5, 0.25],
                fresnel: true,
                fresnel_minmaxexp: [0.1, 0.9, 2.0],
            }),
            refract: Some(RefractParams {
                amount: 1.5,
                tint: [0.2, 0.4, 0.6],
                blur: 2.0,
                tint_texture: Some(4),
                normal_map: Some(2),
                local_refract: true,
            }),
            unlit: true,
            unlit_two_texture: true,
            tree_sway: true,
            ..Default::default()
        };
        let ext = MaterialExtUniform::from_chunk(&chunk, true, true, true, true, true);
        assert_eq!(ext.detail, [4.0, 8.0, 0.75, 8.0]);
        assert_eq!(ext.detail_tint, [0.5, 0.6, 0.7, 1.0]);
        assert_eq!(ext.detail_offset, [0.25, 0.5, 1.0, 0.0]);
        assert_eq!(ext.bump, [1.0, 2.0, 1.0, 0.0]);
        assert_eq!(ext.self_illum, [1.0, 0.5, 0.25, 1.0]);
        assert_eq!(ext.self_illum_params, [1.0, 0.1, 0.9, 2.0]);
        assert_eq!(ext.self_illum_flags, [1.0, 1.0, 1.0, 0.0]);
        assert_eq!(ext.refract, [1.0, 1.5, 2.0, 1.0]);
        assert_eq!(ext.refract_tint, [0.2, 0.4, 0.6, 1.0]);
        assert_eq!(ext.flags, [1.0, 1.0, 1.0, 0.0]);
        assert_ne!(fx_digest(&ext), fx_digest(&MaterialExtUniform::disabled()));

        // Invalid source textures disable the corresponding stages.
        let ext = MaterialExtUniform::from_chunk(&chunk, false, false, false, false, false);
        assert_eq!(ext.detail_tint[3], 0.0);
        assert_eq!(ext.detail_offset[2], 0.0);
        assert_eq!(ext.bump[0], 0.0);
        assert_eq!(ext.self_illum_flags[2], 0.0);
        assert_eq!(ext.refract[0], 0.0);
        assert_eq!(ext.refract_tint[3], 0.0);
    }

    #[test]
    fn reflection_and_fresnel_match_noclip_formulae() {
        // Quad facing the camera: N = -X, to_eye = -X -> reflection = -X.
        let r = reflect_dir([-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        assert!((r[0] + 1.0).abs() < 1e-6 && r[1].abs() < 1e-6 && r[2].abs() < 1e-6);
        // Grazing: N = +Z, to_eye = -X -> R = +X.
        let r = reflect_dir([0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]);
        assert!((r[0] - 1.0).abs() < 1e-6 && r[1].abs() < 1e-6 && r[2].abs() < 1e-6);
        assert!((fresnel_term(1.0) - 0.0).abs() < 1e-6);
        assert!((fresnel_term(0.0) - 1.0).abs() < 1e-6);
        assert!((fresnel_term(0.5) - 0.25).abs() < 1e-6);
        assert!((fresnel_ranges(0.0, [0.1, 0.5, 1.0]) - 1.0).abs() < 1e-6);
        assert!((fresnel_ranges(1.0, [0.1, 0.5, 1.0]) - 0.1).abs() < 1e-6);
        // f = (1 - 1/sqrt(2))^2 ~= 0.0858 -> low-mid interpolation.
        let mid = fresnel_ranges(1.0 / 2.0f32.sqrt(), [0.1, 0.5, 1.0]);
        let f = fresnel_term(1.0 / 2.0f32.sqrt());
        assert!((mid - (0.1 + 0.4 * (f / 0.5))).abs() < 1e-5, "{mid}");
    }

    #[test]
    fn envmap_grade_matches_noclip_op_order() {
        // Contrast 1 squares the colour; saturation 0 makes it luma grey.
        let graded = envmap_grade(
            [0.5, 0.5, 0.5],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            1.0,
            1.0,
            1.0,
            0.0,
            1.0,
            0.0,
            [1.0, 1.0, 1.0],
        );
        assert!(graded.iter().all(|v| (v - 0.25).abs() < 1e-6), "{graded:?}");
        let grey = envmap_grade(
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            0.0,
            [1.0, 1.0, 1.0],
        );
        assert!(grey.iter().all(|v| (v - 0.299).abs() < 1e-6), "{grey:?}");
        let fresnel_weighted = envmap_grade(
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            1.0,
            0.0,
            1.0,
            0.25,
            0.0,
            0.0,
            [1.0, 1.0, 1.0],
        );
        assert!(fresnel_weighted.iter().all(|v| (v - 0.25).abs() < 1e-6));
        let mirror = envmap_grade(
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            1.0,
            0.0,
            1.0,
            0.25,
            1.0,
            0.0,
            [1.0, 1.0, 1.0],
        );
        assert!(mirror.iter().all(|v| (v - 1.0).abs() < 1e-6));
        // Light scale 1 multiplies by saturated diffuse light.
        let lit = envmap_grade(
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            [0.5, 2.0, -1.0],
        );
        assert!((lit[0] - 0.5).abs() < 1e-6);
        assert!((lit[1] - 1.0).abs() < 1e-6);
        assert_eq!(lit[2], 0.0);
    }

    #[test]
    fn half_lambert_and_phong_formulae() {
        assert!((half_lambert_visibility(1.0) - 1.0).abs() < 1e-6);
        assert!((half_lambert_visibility(-1.0) - 0.0).abs() < 1e-6);
        assert!((half_lambert_visibility(0.0) - 0.25).abs() < 1e-6);
        // N = -X, eye at origin in front of plane x=10, sun from -X.
        let spec = phong_specular(
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            20.0,
            1.0,
            [1.0, 1.0, 1.0],
            2.0,
            1.0,
        );
        assert!(spec.iter().all(|v| (v - 1.0).abs() < 1e-5), "{spec:?}");
        // NoL = 0 when light is perpendicular to the normal -> no specular.
        let none = phong_specular(
            [-1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            20.0,
            1.0,
            [1.0, 1.0, 1.0],
            1.0,
            1.0,
        );
        assert_eq!(none, [0.0; 3]);
    }

    #[test]
    fn from_chunk_packs_envmap_phong_and_vertex_lit_flags() {
        use engine_core::scene::{EnvmapParams, PhongParams};
        let mut chunk = MeshChunk {
            envmap: Some(EnvmapParams {
                cubemap: 3,
                mask_texture: Some(1),
                mask_alpha: true,
                tint: [0.5, 0.75, 1.0],
                contrast: 1.0,
                saturation: 0.25,
                fresnel_reflection: 0.0,
                light_scale: 0.5,
                base_alpha_mask: true,
            }),
            phong: Some(PhongParams {
                exponent: 20.0,
                exponent_factor: 100.0,
                exponent_texture: Some(2),
                tint: [1.0, 0.8, 0.6],
                boost: 2.0,
                fresnel_ranges: [0.1, 0.5, 1.0],
                albedo_tint: true,
                albedo_boost: 3.0,
                base_alpha_mask: true,
                invert_mask: true,
            }),
            half_lambert: true,
            vertex_lit: true,
            ..Default::default()
        };
        let fx = MaterialFxUniform::from_chunk(&chunk, true);
        assert_eq!(fx.envmap_tint_enabled, [0.5, 0.75, 1.0, 1.0]);
        assert_eq!(fx.envmap_grade, [1.0, 0.25, 0.0, 0.5]);
        assert_eq!(fx.flags, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(fx.phong_tint_boost, [1.0, 0.8, 0.6, 2.0]);
        assert_eq!(fx.phong_params, [100.0, 3.0, 1.0, 1.0]);
        assert_eq!(fx.phong_fresnel, [0.1, 0.5, 1.0, 1.0]);
        assert_eq!(fx.extra[0], 1.0);
        assert_eq!(fx.extra[1], 1.0);
        assert_ne!(fx_digest(&fx), fx_digest(&MaterialFxUniform::disabled()));

        // Invalid cubemap disables only the envmap stage.
        let fx = MaterialFxUniform::from_chunk(&chunk, false);
        assert_eq!(fx.envmap_tint_enabled[3], 0.0);
        assert_eq!(fx.flags[1], 1.0);
        chunk.phong = None;
        let fx = MaterialFxUniform::from_chunk(&chunk, true);
        assert_eq!(fx.flags[1], 0.0);
    }

    #[test]
    fn vertex_normal_sanitizes_and_normalizes() {
        let chunk = MeshChunk {
            normals: vec![[0.0, 0.0, 2.0], [f32::NAN, 0.0, 1.0], [0.0; 3]],
            positions: vec![[0.0; 3]; 3],
            ..Default::default()
        };
        assert_eq!(chunk_vertex_normal(&chunk, 0), [0.0, 0.0, 1.0]);
        assert_eq!(chunk_vertex_normal(&chunk, 1), [0.0; 3]);
        assert_eq!(chunk_vertex_normal(&chunk, 2), [0.0; 3]);
        assert_eq!(chunk_vertex_normal(&chunk, 9), [0.0; 3]);
    }
}
