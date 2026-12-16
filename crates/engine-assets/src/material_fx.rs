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
}
