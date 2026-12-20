//! VMT environment-map and phong parameter extraction.
//!
//! Parses the `$envmap*` / `$fresnelreflection` / `$basealphaenvmapmask`
//! family (noclip `Material_Generic.ts` parameter list) and the
//! `VertexLitGeneric` `$phong*` family (Source Skin / noclip generic
//! Phong path) into plain settings the app layer turns into
//! [`engine_core::scene::EnvmapParams`] / [`engine_core::scene::PhongParams`].
//!
//! VMT vector values are whitespace-separated scalar lists wrapped in
//! `[...]`, `{...}` or bare (`"[.1 .5 1.0]"`, `"[ 0.8 0.8 0.8 ]"`).
//! Scalars accept the first component (`$envmapsaturation "[1 1 1]"`),
//! mirroring noclip's `ParameterNumber` parsing. Missing or malformed
//! components fall back to the documented Source/noclip defaults.

use asset_vmt::{ShaderKind, VmtMaterial};

/// Parsed `$envmap` settings for one VMT.
#[derive(Debug, Clone, PartialEq)]
pub struct EnvmapSettings {
    /// Raw `$envmap` value (`env_cubemap` or a cubemap texture name).
    pub env_map: String,
    /// Whether `$envmap` is the literal `env_cubemap` (use the nearest
    /// lump-42 sample) rather than an explicit cubemap asset.
    pub local_cubemap: bool,
    /// Normalized `materials/<name>.vtf` mask texture path, if any.
    pub mask_texture: Option<String>,
    /// True when the mask is a bumpmap alpha channel
    /// (`$normalmapalphaenvmapmask`), false for an RGB `$envmapmask`.
    pub mask_alpha: bool,
    /// `$envmaptint` (default white).
    pub tint: [f32; 3],
    /// `$envmapcontrast` (default 0).
    pub contrast: f32,
    /// `$envmapsaturation` (default 1).
    pub saturation: f32,
    /// `$fresnelreflection` (default 1: mirror; 0: fresnel-weighted).
    pub fresnel_reflection: f32,
    /// `$envmaplightscale` (default 0).
    pub light_scale: f32,
    /// `$basealphaenvmapmask`.
    pub base_alpha_mask: bool,
}

/// Parsed `$phong` settings for one `VertexLitGeneric` VMT.
#[derive(Debug, Clone, PartialEq)]
pub struct PhongSettings {
    /// `$phongexponent` (default 5).
    pub exponent: f32,
    /// `$phongexponentfactor` (default 149).
    pub exponent_factor: f32,
    /// Normalized `materials/<name>.vtf` `$phongexponenttexture` path.
    pub exponent_texture: Option<String>,
    /// `$phongtint` (default white).
    pub tint: [f32; 3],
    /// `$phongboost` (default 1).
    pub boost: f32,
    /// `$phongfresnelranges` `[low, mid, high]` (default `[0, 0.5, 1]`).
    pub fresnel_ranges: [f32; 3],
    /// `$phongalbedotint`.
    pub albedo_tint: bool,
    /// `$phongalbedoboost` (default 1).
    pub albedo_boost: f32,
    /// `$basemapalphaphongmask`.
    pub base_alpha_mask: bool,
    /// `$invertphongmask`.
    pub invert_mask: bool,
}

/// Parse the numeric components of a VMT vector string (brackets/braces/
/// parentheses and commas ignored; non-finite tokens dropped).
pub fn parse_vmt_floats(raw: &str) -> Vec<f32> {
    raw.trim_matches(|c: char| matches!(c, '[' | ']' | '{' | '}' | '(' | ')'))
        .replace(',', " ")
        .split_whitespace()
        .filter_map(|token| token.parse::<f32>().ok())
        .filter(|value| value.is_finite())
        .collect()
}

fn param_number(material: &VmtMaterial, key: &str, default: f32) -> f32 {
    if let Some(value) = material.params.get_f32(key) {
        if value.is_finite() {
            return value;
        }
    }
    material
        .params
        .get_str(key)
        .and_then(|raw| parse_vmt_floats(raw).first().copied())
        .unwrap_or(default)
}

fn param_color(material: &VmtMaterial, key: &str, default: [f32; 3]) -> [f32; 3] {
    let values = match material.params.get_str(key) {
        Some(raw) => parse_vmt_floats(raw),
        None => match material.params.get_f32(key) {
            Some(value) if value.is_finite() => vec![value],
            _ => Vec::new(),
        },
    };
    match values.as_slice() {
        [] => default,
        [only] => [*only, *only, *only],
        [r, g] => [*r, *g, default[2]],
        [r, g, b, ..] => [*r, *g, *b],
    }
}

fn param_vec3(material: &VmtMaterial, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(raw) = material.params.get_str(key) else {
        return match material.params.get_f32(key) {
            Some(value) if value.is_finite() => [value; 3],
            _ => default,
        };
    };
    let values = parse_vmt_floats(raw);
    match values.as_slice() {
        [] => default,
        [only] => [*only; 3],
        [a, b] => [*a, *b, *a],
        [a, b, c, ..] => [*a, *b, *c],
    }
}

fn param_bool(material: &VmtMaterial, key: &str) -> bool {
    material
        .params
        .get_bool(key)
        .or_else(|| material.params.get_f32(key).map(|value| value != 0.0))
        .unwrap_or(false)
}

/// Shader root string used for Skin/Phong vs VertexLitGeneric gating.
pub fn is_vertex_lit(material: &VmtMaterial) -> bool {
    matches!(material.shader_kind(), ShaderKind::VertexLitGeneric)
        || material.shader.eq_ignore_ascii_case("Skin")
}

/// Parse `$envmap` and its grading/mask parameters. `None` when the
/// material has no non-empty `$envmap`.
pub fn envmap_settings(material: &VmtMaterial) -> Option<EnvmapSettings> {
    let raw = material.env_map()?.trim();
    if raw.is_empty() {
        return None;
    }
    let local_cubemap = raw.eq_ignore_ascii_case("env_cubemap");
    let mut mask_texture = material.texture_path("$envmapmask");
    let mut mask_alpha = false;
    if mask_texture.is_none() && param_bool(material, "$normalmapalphaenvmapmask") {
        if let Some(bump) = material.texture_path("$bumpmap") {
            mask_texture = Some(bump);
            mask_alpha = true;
        }
    }
    Some(EnvmapSettings {
        env_map: raw.to_string(),
        local_cubemap,
        mask_texture,
        mask_alpha,
        tint: param_color(material, "$envmaptint", [1.0, 1.0, 1.0]),
        contrast: param_number(material, "$envmapcontrast", 0.0),
        saturation: param_number(material, "$envmapsaturation", 1.0),
        fresnel_reflection: param_number(material, "$fresnelreflection", 1.0),
        light_scale: param_number(material, "$envmaplightscale", 0.0),
        base_alpha_mask: param_bool(material, "$basealphaenvmapmask"),
    })
}

/// Parse `$phong` parameters on `VertexLitGeneric`/`Skin` materials.
/// `None` when the material is not vertex-lit or `$phong` is false.
pub fn phong_settings(material: &VmtMaterial) -> Option<PhongSettings> {
    if !is_vertex_lit(material) || !param_bool(material, "$phong") {
        return None;
    }
    let exponent = param_number(material, "$phongexponent", 5.0);
    let exponent = if exponent > 0.0 { exponent } else { 5.0 };
    let exponent_texture = material.texture_path("$phongexponenttexture");
    Some(PhongSettings {
        exponent,
        exponent_factor: param_number(material, "$phongexponentfactor", 149.0),
        exponent_texture,
        tint: param_color(material, "$phongtint", [1.0, 1.0, 1.0]),
        boost: param_number(material, "$phongboost", 1.0),
        fresnel_ranges: param_vec3(material, "$phongfresnelranges", [0.0, 0.5, 1.0]),
        albedo_tint: param_bool(material, "$phongalbedotint"),
        albedo_boost: param_number(material, "$phongalbedoboost", 1.0),
        base_alpha_mask: param_bool(material, "$basemapalphaphongmask"),
        invert_mask: param_bool(material, "$invertphongmask"),
    })
}

/// `$halflambert` flag (wrapped diffuse).
pub fn is_half_lambert(material: &VmtMaterial) -> bool {
    param_bool(material, "$halflambert")
}

/// Parsed `$detail*` settings for one VMT.
#[derive(Debug, Clone, PartialEq)]
pub struct DetailSettings {
    /// Normalized `materials/<name>.vtf` detail texture path.
    pub texture: String,
    /// UV scale (`$detailscale`, default `[1, 1]`).
    pub scale: [f32; 2],
    /// UV offset (`$detailtexturetransform` translation, default zero).
    pub offset: [f32; 2],
    /// `$detailblendfactor` (default 1).
    pub blend_factor: f32,
    /// `$detailblendmode` (0..=12, default 0).
    pub blend_mode: u8,
    /// `$detailtint` (default white).
    pub tint: [f32; 3],
}

/// Parse the `$detail` family. `None` when the material has no `$detail`.
pub fn detail_settings(material: &VmtMaterial) -> Option<DetailSettings> {
    let texture = material.texture_path("$detail")?;
    let scale = match parse_vmt_floats(material.get_str("$detailscale").unwrap_or("")) {
        values if values.len() >= 2 => [values[0], values[1]],
        values if values.len() == 1 => [values[0], values[0]],
        _ => [1.0, 1.0],
    };
    let offset = match parse_vmt_floats(material.get_str("$detailtexturetransform").unwrap_or("")) {
        values if values.len() >= 3 => [values[1], values[2]],
        _ => [0.0, 0.0],
    };
    let blend_mode = param_number(material, "$detailblendmode", 0.0)
        .round()
        .clamp(0.0, 12.0) as u8;
    Some(DetailSettings {
        texture,
        scale,
        offset,
        blend_factor: param_number(material, "$detailblendfactor", 1.0).clamp(0.0, 1.0),
        blend_mode,
        tint: param_color(material, "$detailtint", [1.0, 1.0, 1.0]),
    })
}

/// Parsed `$bumpmap` / `$ssbump` settings for one VMT.
#[derive(Debug, Clone, PartialEq)]
pub struct BumpSettings {
    /// Normalized `materials/<name>.vtf` bump/normal texture path.
    pub texture: String,
    /// `$bumpscale` (default 1).
    pub scale: f32,
    /// `$ssbump`.
    pub ssbump: bool,
    /// `!$nodiffusebumplighting`.
    pub diffuse_bump: bool,
}

/// Parse `$bumpmap` (or `$normalmap` on non-Water materials). `None` when
/// absent.
pub fn bump_settings(material: &VmtMaterial) -> Option<BumpSettings> {
    let texture = material.texture_path("$bumpmap").or_else(|| {
        (material.shader_kind() != ShaderKind::Water)
            .then(|| material.texture_path("$normalmap"))
            .flatten()
    })?;
    Some(BumpSettings {
        texture,
        scale: param_number(material, "$bumpscale", 1.0).max(0.0),
        ssbump: param_bool(material, "$ssbump"),
        diffuse_bump: !param_bool(material, "$nodiffusebumplighting"),
    })
}

/// Parsed `$selfillum*` settings for one VMT.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfIllumSettings {
    /// Optional normalized mask texture path (`$selfillummask`, falling
    /// back to `$envmapmask`).
    pub mask_texture: Option<String>,
    /// Sample the mask's alpha channel instead of RGB.
    pub mask_alpha: bool,
    /// Mask by base texture alpha (default when no mask texture exists).
    pub base_alpha_mask: bool,
    /// `$selfillumtint` (default white).
    pub color: [f32; 3],
    /// `$selfillumfresnel`.
    pub fresnel: bool,
    /// `$selfillumfresnelminmaxexp` `[min, max, exp]`.
    pub fresnel_minmaxexp: [f32; 3],
}

/// Parse the `$selfillum` family. `None` when `$selfillum` is absent/false
/// and the shader is not inherently emissive.
pub fn self_illum_settings(material: &VmtMaterial) -> Option<SelfIllumSettings> {
    let inherent = matches!(material.shader_kind(), ShaderKind::SolidEnergy);
    if !param_bool(material, "$selfillum") && !inherent {
        return None;
    }
    let mask_texture = material
        .texture_path("$selfillummask")
        .or_else(|| material.texture_path("$envmapmask"));
    let mask_alpha = param_bool(material, "$selfillummaskalpha")
        || (material.texture_path("$selfillummask").is_none()
            && param_bool(material, "$envmapmaskalpha"));
    let base_alpha_mask =
        mask_texture.is_none() || param_bool(material, "$basemapalphaselfillummask");
    Some(SelfIllumSettings {
        mask_texture,
        mask_alpha,
        base_alpha_mask,
        color: param_color(material, "$selfillumtint", [1.0, 1.0, 1.0]),
        fresnel: param_bool(material, "$selfillumfresnel"),
        fresnel_minmaxexp: param_vec3(material, "$selfillumfresnelminmaxexp", [0.0, 1.0, 1.0]),
    })
}

/// Parsed `Refract` shader settings.
#[derive(Debug, Clone, PartialEq)]
pub struct RefractSettings {
    /// `$refractamount` (default 0.2).
    pub amount: f32,
    /// `$refracttint` (linear-light).
    pub tint: [f32; 3],
    /// `$refractblur` tap radius (0..=2, default 1).
    pub blur: f32,
    /// Optional `$refracttinttexture`.
    pub tint_texture: Option<String>,
    /// Optional `$normalmap`/`$bumpmap` distortion source.
    pub normal_map: Option<String>,
    /// `$localrefract`.
    pub local_refract: bool,
}

fn linear_color(material: &VmtMaterial, key: &str, default: [f32; 3]) -> [f32; 3] {
    param_color(material, key, default).map(|c| c.clamp(0.0, 1.0).powf(2.2))
}

/// Parse the `Refract` shader family. `None` for other shaders.
pub fn refract_settings(material: &VmtMaterial) -> Option<RefractSettings> {
    if material.shader_kind() != ShaderKind::Refract {
        return None;
    }
    Some(RefractSettings {
        amount: param_number(material, "$refractamount", 0.2),
        tint: linear_color(material, "$refracttint", [1.0, 1.0, 1.0]),
        blur: param_number(material, "$refractblur", 1.0).clamp(0.0, 2.0),
        tint_texture: material.texture_path("$refracttinttexture"),
        normal_map: material
            .texture_path("$normalmap")
            .or_else(|| material.texture_path("$bumpmap")),
        local_refract: param_bool(material, "$localrefract"),
    })
}

/// The VMT's `$texture2` (or `$basetexture2`) path for `UnlitTwoTexture`.
pub fn unlit_texture2(material: &VmtMaterial) -> Option<String> {
    material
        .texture_path("$texture2")
        .or_else(|| material.texture_path("$basetexture2"))
}

/// Whether the shader is an unlit flavour that skips lightmap/vertex
/// lighting (`UnlitGeneric`, `UnlitTwoTexture`, `SolidEnergy`).
pub fn is_unlit(material: &VmtMaterial) -> bool {
    matches!(
        material.shader_kind(),
        ShaderKind::UnlitGeneric | ShaderKind::UnlitTwoTexture | ShaderKind::SolidEnergy
    )
}

/// Whether the material is `UnlitTwoTexture` (base * second texture).
pub fn is_unlit_two_texture(material: &VmtMaterial) -> bool {
    material.shader_kind() == ShaderKind::UnlitTwoTexture
}

/// `$treesway` (or `$treeSway`) flag.
pub fn is_tree_sway(material: &VmtMaterial) -> bool {
    param_bool(material, "$treesway") || param_bool(material, "$treeSway")
}

/// Parsed `AnimatedTexture` VMT proxy.
#[derive(Debug, Clone, PartialEq)]
pub struct AnimatedTextureProxy {
    /// Proxy block name as written (e.g. `AnimatedTexture`).
    pub name: String,
    /// Texture parameter animated by the proxy (`$basetexture` default).
    pub texture_var: String,
    /// Frame-number parameter (`$frame` default).
    pub frame_num_var: String,
    /// Frames per second (`animatedtextureframerate`, default 10).
    pub framerate: f32,
    /// First frame (`$frame` material param, default 0).
    pub start_frame: u16,
}

/// VMT proxy metadata (`proxies { ... }` block) relevant to material
/// animation. Unknown proxies are recorded by name only.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProxySettings {
    pub animated_texture: Option<AnimatedTextureProxy>,
    pub texture_toggle: bool,
    pub proxy_names: Vec<String>,
}

/// Animated-texture playback state combining a VMT proxy and the VTF's
/// frame count (frame-index plumbing for `$frame` materials).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnimatedTexture {
    pub frame_count: u16,
    pub framerate: f32,
    pub start_frame: u16,
}

impl AnimatedTexture {
    /// Frame index at `time` seconds (wraps modulo the VTF frame count;
    /// returns 0 for single-frame/degenerate inputs).
    pub fn frame_index_at(&self, time: f32) -> u16 {
        if self.frame_count == 0 {
            return 0;
        }
        let time = if time.is_finite() { time.max(0.0) } else { 0.0 };
        let rate = if self.framerate.is_finite() && self.framerate > 0.0 {
            self.framerate
        } else {
            10.0
        };
        let frame = (f32::from(self.start_frame) + time * rate).floor();
        let count = i64::from(self.frame_count);
        (frame as i64).rem_euclid(count) as u16
    }
}

/// Parse the `proxies` block of a VMT (presence of a proxy block is also
/// how Source marks materials as animated). `texture_toggle` detects
/// `TextureToggle`/`AnimateSpecificTexture` style proxies.
pub fn proxy_settings(material: &VmtMaterial) -> ProxySettings {
    let mut settings = ProxySettings::default();
    let Some(proxies) = material.params.get_object("proxies") else {
        return settings;
    };
    for (name, value) in &proxies.entries {
        settings.proxy_names.push(name.clone());
        let lower = name.to_ascii_lowercase();
        if lower.contains("toggle") {
            settings.texture_toggle = true;
        }
        if lower.contains("animated") || lower.contains("animate") {
            let Some(obj) = value.as_object() else {
                continue;
            };
            let get = |key: &str| obj.get_str(key).map(str::trim);
            let framerate = get("animatedtextureframerate")
                .and_then(|s| s.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(10.0);
            settings.animated_texture = Some(AnimatedTextureProxy {
                name: name.clone(),
                texture_var: get("animatedtexturevar")
                    .filter(|s| !s.is_empty())
                    .unwrap_or("$basetexture")
                    .to_string(),
                frame_num_var: get("animatedtextureframenumvar")
                    .filter(|s| !s.is_empty())
                    .unwrap_or("$frame")
                    .to_string(),
                framerate,
                start_frame: param_number(material, "$frame", 0.0).max(0.0) as u16,
            });
        }
    }
    settings
}

/// Build [`AnimatedTexture`] playback from a material's proxy/`$framerate`
/// and the VTF frame count. `None` when the VTF has a single frame.
pub fn animated_texture_settings(
    material: &VmtMaterial,
    frame_count: u16,
) -> Option<AnimatedTexture> {
    if frame_count <= 1 {
        return None;
    }
    let proxies = proxy_settings(material);
    let framerate = proxies
        .animated_texture
        .as_ref()
        .map(|p| p.framerate)
        .or_else(|| {
            material
                .params
                .get_f32("$framerate")
                .filter(|v| v.is_finite() && *v > 0.0)
        })
        .unwrap_or(10.0);
    let start_frame = param_number(material, "$frame", 0.0).max(0.0) as u16;
    Some(AnimatedTexture {
        frame_count,
        framerate,
        start_frame,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_parsing_accepts_brackets_commas_and_scalars() {
        assert_eq!(parse_vmt_floats("[.1 .5 1.0]"), vec![0.1, 0.5, 1.0]);
        assert_eq!(parse_vmt_floats("[ 0.2 0.6  1 ]"), vec![0.2, 0.6, 1.0]);
        assert_eq!(parse_vmt_floats("{1,2,3}"), vec![1.0, 2.0, 3.0]);
        assert_eq!(parse_vmt_floats("nope"), Vec::<f32>::new());
        assert_eq!(parse_vmt_floats("0.4"), vec![0.4]);
    }

    #[test]
    fn envmap_settings_parse_shipped_style_material() {
        let m = VmtMaterial::parse(
            r#""LightmappedGeneric"
            {
                "$basetexture" "metal/wall"
                "$envmap" "env_cubemap"
                "$envmaptint" "[.6 .7 .8]"
                "$envmapcontrast" "1"
                "$envmapsaturation" "[.5 .5 .5]"
                "$fresnelreflection" ".25"
                "$basealphaenvmapmask" "1"
                "$envmapmask" "metal/wall_mask"
            }"#,
        )
        .unwrap();
        let s = envmap_settings(&m).expect("envmap settings");
        assert_eq!(s.env_map, "env_cubemap");
        assert!(s.local_cubemap);
        assert_eq!(s.tint, [0.6, 0.7, 0.8]);
        assert_eq!(s.contrast, 1.0);
        assert_eq!(s.saturation, 0.5);
        assert_eq!(s.fresnel_reflection, 0.25);
        assert_eq!(s.light_scale, 0.0);
        assert!(s.base_alpha_mask);
        assert_eq!(
            s.mask_texture.as_deref(),
            Some("materials/metal/wall_mask.vtf")
        );
        assert!(!s.mask_alpha);
    }

    #[test]
    fn envmap_normalmap_alpha_mask_uses_bumpmap_alpha_and_defaults() {
        let m = VmtMaterial::parse(
            r#""VertexLitGeneric"
            {
                "$envmap" "env_cubemap"
                "$bumpmap" "models/props/foo_normal"
                "$normalmapalphaenvmapmask" "1"
            }"#,
        )
        .unwrap();
        let s = envmap_settings(&m).unwrap();
        assert_eq!(s.tint, [1.0, 1.0, 1.0]);
        assert_eq!(s.contrast, 0.0);
        assert_eq!(s.saturation, 1.0);
        assert_eq!(s.fresnel_reflection, 1.0);
        assert!(s.mask_alpha);
        assert_eq!(
            s.mask_texture.as_deref(),
            Some("materials/models/props/foo_normal.vtf")
        );
        assert!(
            envmap_settings(
                &VmtMaterial::parse(r#""UnlitGeneric" { "$basetexture" "x" }"#).unwrap()
            )
            .is_none()
        );
    }

    #[test]
    fn phong_settings_only_on_vertexlit_with_flag() {
        let m = VmtMaterial::parse(
            r#""VertexLitGeneric"
            {
                "$phong" "1"
                "$phongexponent" "20"
                "$phongexponenttexture" "models/props/metal_exp"
                "$phongexponentfactor" "100"
                "$phongtint" "[1 .8 .6]"
                "$phongboost" "2"
                "$phongfresnelranges" "[.1 .5 1.0]"
                "$phongalbedotint" "1"
                "$phongalbedoboost" "3"
                "$basemapalphaphongmask" "1"
                "$invertphongmask" "1"
            }"#,
        )
        .unwrap();
        let s = phong_settings(&m).expect("phong settings");
        assert_eq!(s.exponent, 20.0);
        assert_eq!(s.exponent_factor, 100.0);
        assert_eq!(
            s.exponent_texture.as_deref(),
            Some("materials/models/props/metal_exp.vtf")
        );
        assert_eq!(s.tint, [1.0, 0.8, 0.6]);
        assert_eq!(s.boost, 2.0);
        assert_eq!(s.fresnel_ranges, [0.1, 0.5, 1.0]);
        assert!(s.albedo_tint);
        assert_eq!(s.albedo_boost, 3.0);
        assert!(s.base_alpha_mask);
        assert!(s.invert_mask);

        // Phong on LightmappedGeneric is ignored (noclip only switches
        // VertexLitGeneric to the Skin path), and $phong 0 is off.
        let world =
            VmtMaterial::parse(r#""LightmappedGeneric" { "$phong" "1" "$envmap" "env_cubemap" }"#)
                .unwrap();
        assert!(phong_settings(&world).is_none());
        assert!(envmap_settings(&world).unwrap().local_cubemap);
        let off = VmtMaterial::parse(r#""VertexLitGeneric" { "$phong" "0" "$halflambert" "1" }"#)
            .unwrap();
        assert!(phong_settings(&off).is_none());
        assert!(is_half_lambert(&off));
    }

    #[test]
    fn detail_bump_selfillum_refract_and_shader_flags_parse() {
        let detail = VmtMaterial::parse(
            r#""LightmappedGeneric"
            {
                "$basetexture" "concrete/wall"
                "$detail" "detail/noise_detail_01"
                "$detailscale" "7.740"
                "$detailblendmode" "8"
                "$detailblendfactor" "0.6"
                "$detailtint" "[.8 .9 1.0]"
                "$bumpmap" "concrete/wall_normal"
                "$bumpscale" "2"
                "$ssbump" "1"
                "$selfillum" "1"
                "$selfillummask" "concrete/wall_emissive"
                "$selfillumtint" "[1 .5 .25]"
                "$selfillumfresnel" "1"
                "$selfillumfresnelminmaxexp" "[.1 1 3]"
                "$treesway" "1"
            }"#,
        )
        .unwrap();
        let d = detail_settings(&detail).unwrap();
        assert_eq!(d.texture, "materials/detail/noise_detail_01.vtf");
        assert_eq!(d.scale, [7.74, 7.74]);
        assert_eq!(d.blend_mode, 8);
        assert_eq!(d.blend_factor, 0.6);
        assert_eq!(d.tint, [0.8, 0.9, 1.0]);

        let b = bump_settings(&detail).unwrap();
        assert_eq!(b.texture, "materials/concrete/wall_normal.vtf");
        assert_eq!(b.scale, 2.0);
        assert!(b.ssbump);
        assert!(b.diffuse_bump);

        let s = self_illum_settings(&detail).unwrap();
        assert_eq!(
            s.mask_texture.as_deref(),
            Some("materials/concrete/wall_emissive.vtf")
        );
        assert_eq!(s.color, [1.0, 0.5, 0.25]);
        assert!(s.fresnel);
        assert_eq!(s.fresnel_minmaxexp, [0.1, 1.0, 3.0]);
        assert!(!s.base_alpha_mask);
        assert!(is_tree_sway(&detail));

        let refract = VmtMaterial::parse(
            r#""Refract"
            {
                "$basetexture" "glass/window"
                "$refractamount" "0.6"
                "$refracttint" "[.5 1 .25]"
                "$refractblur" "2"
                "$refracttinttexture" "glass/tintmask"
                "$normalmap" "glass/window_normal"
            }"#,
        )
        .unwrap();
        let r = refract_settings(&refract).unwrap();
        assert_eq!(r.amount, 0.6);
        assert!((r.tint[0] - 0.5f32.powf(2.2)).abs() < 1e-5);
        assert_eq!(r.tint[1], 1.0);
        assert_eq!(r.blur, 2.0);
        assert_eq!(
            r.tint_texture.as_deref(),
            Some("materials/glass/tintmask.vtf")
        );
        assert_eq!(
            r.normal_map.as_deref(),
            Some("materials/glass/window_normal.vtf")
        );
        assert!(refract_settings(&detail).is_none());

        let two = VmtMaterial::parse(
            r#""UnlitTwoTexture" { "$basetexture" "a/one" "$texture2" "a/two" }"#,
        )
        .unwrap();
        assert!(is_unlit(&two));
        assert!(is_unlit_two_texture(&two));
        assert_eq!(unlit_texture2(&two).as_deref(), Some("materials/a/two.vtf"));
        let solid =
            VmtMaterial::parse(r#""SolidEnergy" { "$basetexture" "citadel/core" }"#).unwrap();
        assert!(is_unlit(&solid));
        assert!(self_illum_settings(&solid).is_some());
        assert!(detail_settings(&VmtMaterial::parse(r#""UnlitGeneric" {}"#).unwrap()).is_none());
        assert!(bump_settings(&VmtMaterial::parse(r#""UnlitGeneric" {}"#).unwrap()).is_none());
    }

    #[test]
    fn animated_texture_proxy_parses_and_selects_frames() {
        let animated = VmtMaterial::parse(
            r#""UnlitGeneric"
            {
                "$basetexture" "screens/monitor"
                "$frame" "2"
                "proxies"
                {
                    "AnimatedTexture"
                    {
                        "animatedtexturevar" "$basetexture"
                        "animatedtextureframenumvar" "$frame"
                        "animatedtextureframerate" "8"
                    }
                    "TextureToggle" { "toggleTextureVar" "$basetexture" }
                }
            }"#,
        )
        .unwrap();
        let proxies = proxy_settings(&animated);
        assert!(proxies.texture_toggle);
        assert_eq!(proxies.proxy_names.len(), 2);
        let proxy = proxies.animated_texture.expect("animated proxy");
        assert_eq!(proxy.texture_var, "$basetexture");
        assert_eq!(proxy.frame_num_var, "$frame");
        assert_eq!(proxy.framerate, 8.0);
        assert_eq!(proxy.start_frame, 2);

        let anim = animated_texture_settings(&animated, 16).expect("animated");
        assert_eq!(anim.frame_count, 16);
        assert_eq!(anim.frame_index_at(0.0), 2);
        assert_eq!(anim.frame_index_at(0.125), 3);
        assert_eq!(anim.frame_index_at(0.25), 4);
        // Wraps modulo the VTF frame count.
        assert_eq!(anim.frame_index_at(10.0), 2);
        assert_eq!(anim.frame_index_at(f32::NAN), 2);
        assert!(animated_texture_settings(&animated, 1).is_none());

        // No proxies block: static material still animates if the VTF has
        // multiple frames and carries `$framerate`.
        let plain =
            VmtMaterial::parse(r#""UnlitGeneric" { "$basetexture" "a/b" "$framerate" "4" }"#)
                .unwrap();
        assert!(proxy_settings(&plain).animated_texture.is_none());
        let anim = animated_texture_settings(&plain, 4).unwrap();
        assert_eq!(anim.frame_index_at(0.25), 1);
    }
}
