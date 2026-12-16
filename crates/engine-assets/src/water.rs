//! `Water` shader VMT parameter extraction (`$normalmap`, `$flowmap`,
//! `$refractamount`/`$refracttint`, `$reflectamount`/`$reflecttint`,
//! `$fogcolor`/`$fogstart`/`$fogend` (and `$fognear`/`$fogfar` aliases),
//! `$scroll1`/`$scroll2`, `$scale`, `$cheapwaterstartdistance`/end,
//! `$forcecheap`, `$forceenvmap`, `$waterblurrefract`, `$abovewater`).
//!
//! Parameter names and defaults are reimplemented from the shipped water
//! VMTs and the public noclip `Material_Water.ts` parameter table (spec
//! only; no code copied). Colours are converted to linear light here so
//! shaders consume the same convention as the shared scene fog helper.

use asset_vmt::{ShaderKind, VmtMaterial};

use crate::material_fx::parse_vmt_floats;

/// Parsed `Water` material parameters; texture fields are normalized
/// `materials/<name>.vtf` paths for the app layer to decode/dedupe.
#[derive(Debug, Clone, PartialEq)]
pub struct WaterSettings {
    pub normal_map: Option<String>,
    pub normal_map2: Option<String>,
    pub flow_map: Option<String>,
    pub refract_amount: f32,
    /// Linear-light `$refracttint`.
    pub refract_tint: [f32; 3],
    pub reflect_amount: f32,
    /// Linear-light `$reflecttint`.
    pub reflect_tint: [f32; 3],
    pub fog_enabled: bool,
    /// Linear-light `$fogcolor`.
    pub fog_color: [f32; 3],
    pub fog_start: f32,
    pub fog_end: f32,
    pub scroll1: Option<[f32; 2]>,
    pub scroll2: Option<[f32; 2]>,
    pub normal_scale: [f32; 2],
    pub cheap_start: f32,
    pub cheap_end: f32,
    pub force_cheap: bool,
    pub force_envmap: bool,
    pub blur_refract: bool,
    pub above_water: bool,
    pub flow_bump_strength: f32,
    pub flow_time_interval: f32,
    pub flow_scroll_distance: f32,
}

fn number(material: &VmtMaterial, key: &str, default: f32) -> f32 {
    if let Some(value) = material.params.get_f32(key)
        && value.is_finite()
    {
        return value;
    }
    material
        .params
        .get_str(key)
        .and_then(|raw| parse_vmt_floats(raw).first().copied())
        .unwrap_or(default)
}

fn boolean(material: &VmtMaterial, key: &str, default: bool) -> bool {
    if let Some(value) = material.params.get_bool(key) {
        return value;
    }
    if let Some(value) = material.params.get_f32(key) {
        if value.is_finite() {
            return value != 0.0;
        }
    }
    material
        .params
        .get_str(key)
        .map(|raw| {
            let raw = raw.trim();
            !(raw.is_empty()
                || raw == "0"
                || raw.eq_ignore_ascii_case("false")
                || raw.eq_ignore_ascii_case("no"))
        })
        .unwrap_or(default)
}

fn linearize_component(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0).powf(2.2)
    } else {
        0.0
    }
}

fn linearize_color(values: [f32; 3]) -> [f32; 3] {
    values.map(linearize_component)
}

/// Parse a VMT colour: `{r g b}` values in 0..255 (Source's brace colour
/// syntax), or `[r g b]` typically in 0..1 (values above 1 are treated as
/// 0..255 byte values too). Result is linear light.
fn color(material: &VmtMaterial, key: &str, default: [f32; 3]) -> [f32; 3] {
    let raw = material.params.get_str(key);
    let mut values = match raw {
        Some(raw) => parse_vmt_floats(raw),
        None => match material.params.get_f32(key) {
            Some(value) if value.is_finite() => vec![value],
            _ => Vec::new(),
        },
    };
    if values.is_empty() {
        return linearize_color(default);
    }
    if values.len() == 1 {
        values = vec![values[0]; 3];
    }
    while values.len() < 3 {
        values.push(default[0]);
    }
    let mut rgb = [values[0], values[1], values[2]];
    // Source VMT `{r g b}` colours are 0..255 bytes even when a channel is
    // 0 or 1 (e.g. `{1 0 0}`); `[r g b]` is 0..1 but tolerate byte-valued
    // brackets too.
    let brace_bytes = raw.is_some_and(|raw| raw.trim_start().starts_with('{'));
    if brace_bytes || rgb.iter().any(|value| *value > 1.0) {
        for channel in &mut rgb {
            *channel /= 255.0;
        }
    }
    linearize_color(rgb)
}

fn vec2(material: &VmtMaterial, key: &str) -> Option<[f32; 2]> {
    let raw = material.params.get_str(key)?;
    let values = parse_vmt_floats(raw);
    match values.as_slice() {
        [] => None,
        [only] => Some([*only, *only]),
        [x, y, ..] => Some([*x, *y]),
    }
}

/// Parse `Water` shader settings. Returns `None` for non-`Water` shader
/// roots (`Refract`/`LightmappedGeneric` fallbacks are not water surfaces).
pub fn water_settings(material: &VmtMaterial) -> Option<WaterSettings> {
    if material.shader_kind() != ShaderKind::Water {
        return None;
    }
    let fog_start = if material.params.get_str("$fogstart").is_some()
        || material.params.get_f32("$fogstart").is_some()
    {
        number(material, "$fogstart", 0.0)
    } else {
        number(material, "$fognear", 0.0)
    };
    let fog_end = if material.params.get_str("$fogend").is_some()
        || material.params.get_f32("$fogend").is_some()
    {
        number(material, "$fogend", 200.0)
    } else {
        number(material, "$fogfar", 200.0)
    };
    let normal_scale = vec2(material, "$scale").unwrap_or([1.0, 1.0]);
    let flow_map = material
        .texture_path("$flowmap")
        .or_else(|| material.texture_path("$bumpmap"));
    Some(WaterSettings {
        normal_map: material.texture_path("$normalmap"),
        normal_map2: material.texture_path("$normalmap2"),
        flow_map,
        refract_amount: number(material, "$refractamount", 0.0),
        refract_tint: color(material, "$refracttint", [1.0, 1.0, 1.0]),
        reflect_amount: number(material, "$reflectamount", 0.8),
        reflect_tint: color(material, "$reflecttint", [1.0, 1.0, 1.0]),
        fog_enabled: boolean(material, "$fogenable", false),
        fog_color: color(material, "$fogcolor", [0.0, 0.0, 0.0]),
        fog_start,
        fog_end,
        scroll1: vec2(material, "$scroll1"),
        scroll2: vec2(material, "$scroll2"),
        normal_scale,
        cheap_start: number(material, "$cheapwaterstartdistance", 500.0),
        cheap_end: number(material, "$cheapwaterenddistance", 1000.0),
        force_cheap: boolean(material, "$forcecheap", false),
        force_envmap: boolean(material, "$forceenvmap", false),
        blur_refract: boolean(material, "$waterblurrefract", false),
        above_water: boolean(material, "$abovewater", true),
        flow_bump_strength: number(material, "$flow_bumpstrength", 1.0),
        flow_time_interval: number(material, "$flow_timeintervalinseconds", 0.4),
        flow_scroll_distance: number(material, "$flow_uvscrolldistance", 0.2),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coast_water_vmt_parses_expected_params() {
        let m = VmtMaterial::parse(
            r#""Water"
            {
                "$abovewater" 1
                "$envmap" "env_cubemap"
                "$refractamount" ".5"
                "$reflectamount" ".25"
                "$scale" "[1 1]"
                "$bumpmap" "nature/water_coast01_dudv"
                "$normalmap" "nature/water_coast01_normal"
                "$fogenable" 1
                "$fogcolor" "{7 16 18}"
                "$fogstart" 100.00
                "$fogend" 500.00
                "$scroll1" "[.01 .01 .05]"
                "$scroll2" "[-.025 .025 .075]"
            }"#,
        )
        .unwrap();
        let s = water_settings(&m).expect("water settings");
        assert_eq!(
            s.normal_map.as_deref(),
            Some("materials/nature/water_coast01_normal.vtf")
        );
        assert_eq!(
            s.flow_map.as_deref(),
            Some("materials/nature/water_coast01_dudv.vtf")
        );
        assert_eq!(s.refract_amount, 0.5);
        assert_eq!(s.reflect_amount, 0.25);
        assert_eq!(s.refract_tint, [1.0, 1.0, 1.0]);
        assert!(s.fog_enabled);
        assert!((s.fog_start - 100.0).abs() < 1e-6);
        assert!((s.fog_end - 500.0).abs() < 1e-6);
        assert_eq!(s.scroll1, Some([0.01, 0.01]));
        assert_eq!(s.scroll2, Some([-0.025, 0.025]));
        assert_eq!(s.normal_scale, [1.0, 1.0]);
        assert!(s.above_water);
        assert!(!s.force_cheap && !s.force_envmap && !s.blur_refract);
        // {7 16 18}/255 linearised.
        let expect = (7.0f32 / 255.0).powf(2.2);
        assert!((s.fog_color[0] - expect).abs() < 1e-6, "{:?}", s.fog_color);
        assert!(s.fog_color[2] > s.fog_color[0]);
    }

    #[test]
    fn canals_and_optional_params_parse() {
        let m = VmtMaterial::parse(
            r#""Water"
            {
                "$bumpmap" "dev/water_dudv"
                "$normalmap" "dev/water_normal"
                "$normalmap2" "x/normal2"
                "$flowmap" "x/flow"
                "$refractamount" ".7"
                "$refracttint" "[.68 .76 .76]"
                "$reflectamount" "0.5"
                "$reflecttint" "[1 .95 .85]"
                "$cheapwaterstartdistance" "2000"
                "$cheapwaterenddistance" "3000"
                "$forcecheap" "1"
                "$waterblurrefract" "1"
                "$abovewater" "0"
                "$fognear" "0"
                "$fogfar" "330"
                "$fogcolor" "{40 32 19}"
                "$fogstart" "2"
                "$fogend" "120"
                "$flow_bumpstrength" "1.5"
            }"#,
        )
        .unwrap();
        let s = water_settings(&m).unwrap();
        assert_eq!(s.normal_map2.as_deref(), Some("materials/x/normal2.vtf"));
        assert_eq!(s.flow_map.as_deref(), Some("materials/x/flow.vtf"));
        assert_eq!(s.refract_amount, 0.7);
        assert!((s.refract_tint[0] - 0.68f32.powf(2.2)).abs() < 1e-5);
        assert_eq!(s.reflect_amount, 0.5);
        assert!((s.reflect_tint[1] - 0.95f32.powf(2.2)).abs() < 1e-5);
        assert_eq!(s.cheap_start, 2000.0);
        assert_eq!(s.cheap_end, 3000.0);
        assert!(s.force_cheap && s.blur_refract && !s.above_water);
        assert_eq!(s.fog_start, 2.0);
        assert_eq!(s.fog_end, 120.0);
        assert_eq!(s.flow_bump_strength, 1.5);
        // Alias path when $fogstart/$fogend are absent.
        let alias =
            VmtMaterial::parse(r#""Water" { "$fognear" "10" "$fogfar" "90" "$fogenable" "1" }"#)
                .unwrap();
        let s = water_settings(&alias).unwrap();
        assert_eq!(s.fog_start, 10.0);
        assert_eq!(s.fog_end, 90.0);
        assert!(s.fog_enabled);
        // Non-Water shaders are not water settings.
        let other = VmtMaterial::parse(r#""LightmappedGeneric" { "$basetexture" "x" }"#).unwrap();
        assert!(water_settings(&other).is_none());
    }

    #[test]
    fn brace_color_low_channels_are_still_byte_values() {
        let m = VmtMaterial::parse(
            r#""Water" {
                "$fogcolor" "{1 0 2}"
                "$refracttint" "[0.5 1 0.25]"
                "$forceenvmap" "1"
                "$envmap" "env_cubemap"
                "$envmaptint" "[.2 .3 .4]"
            }"#,
        )
        .unwrap();
        let s = water_settings(&m).unwrap();
        // {1 0 2}/255 linearised, not treated as 0..1 because the channels
        // happen to be <= 1.
        let expect_r = (1.0f32 / 255.0).powf(2.2);
        let expect_b = (2.0f32 / 255.0).powf(2.2);
        assert!((s.fog_color[0] - expect_r).abs() < 1e-7);
        assert_eq!(s.fog_color[1], 0.0);
        assert!((s.fog_color[2] - expect_b).abs() < 1e-7);
        assert!((s.refract_tint[0] - 0.5f32.powf(2.2)).abs() < 1e-6);
        assert_eq!(s.refract_tint[1], 1.0);
        assert!(s.force_envmap);
        let env = crate::envmap_settings(&m).expect("envmap parsed");
        assert_eq!(env.tint, [0.2, 0.3, 0.4]);
    }
}
