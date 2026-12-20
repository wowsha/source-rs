//! `Sky` material resolution (P20): `$hdrcompressedtexture` decode and
//! per-face fallback.
//!
//! Shipped Half-Life 2 sky VMTs come in two flavours:
//! - LDR (`UnlitGeneric`, or the 2D sky's base name): `$basetexture` is an
//!   sRGB VTF (usually 512x256). The renderer uploads it through its normal
//!   sRGB path.
//! - HDR (`sky` shader, `*_hdr<suffix>.vmt`): `$hdrcompressedtexture`
//!   points at an RGBA8888 VTF whose RGB is compressed colour and whose
//!   alpha is a shared multiplier. The decoded linear light is
//!   `rgb * a * 8 * $color` (the manual-bilinear decode in noclip
//!   `Material_Sky.ts`). Because multiplication by alpha happens per texel
//!   before interpolation, this module decodes the texels CPU-side into a
//!   linear `f32` mip chain (`TextureData::mips`), which the renderer
//!   uploads as `Rgba16Float`; hardware bilinear filtering of the decoded
//!   texels is then mathematically equivalent to the manual four-tap blend.
//!   `$hdrbasetexture` is preferred when present and falls back to
//!   `$basetexture`.
//! - `$color` (default white) scales the face; when non-white on an LDR
//!   face the texels are linearised and tinted into an HDR chain too.
//!
//! Per-face fallback is the caller's loop: each face independently tries
//! its HDR material first and then its LDR material. A missing/unparseable
//! VTF for one face never discards the other five.

use asset_vmt::VmtMaterial;
use asset_vtf::{MipData, VtfImage};
use engine_core::scene::{TextureData, TextureLevel};

use crate::AssetDb;
use crate::material_fx::parse_vmt_floats;

/// Compression range of `$hdrcompressedtexture` (noclip `Material_Sky.ts`).
pub const SKY_HDR_COMPRESSED_SCALE: f32 = 8.0;

/// Resolved sky material parameters for one face.
#[derive(Debug, Clone, PartialEq)]
pub struct SkyFaceSettings {
    /// Normalized `materials/<name>.vtf` path of the sampled texture.
    pub texture: String,
    /// True when `$hdrcompressedtexture` is used (decode `rgb * a * 8`).
    pub hdr_compressed: bool,
    /// Linear `$color` multiplier (default white).
    pub color: [f32; 3],
    /// `$nofog` key presence (sky is never fogged regardless; kept for
    /// callers/diagnostics).
    pub no_fog: bool,
}

fn parse_color(material: &VmtMaterial) -> [f32; 3] {
    let raw = material.get_str("$color");
    let Some(raw) = raw else {
        return [1.0, 1.0, 1.0];
    };
    let mut values = parse_vmt_floats(raw);
    match values.len() {
        0 => return [1.0, 1.0, 1.0],
        1 => values = vec![values[0]; 3],
        2 => values.push(values[0]),
        _ => {}
    }
    let mut rgb = [values[0], values[1], values[2]];
    let brace_bytes = raw.trim_start().starts_with('{');
    if brace_bytes || rgb.iter().any(|v| *v > 1.0) {
        for c in &mut rgb {
            *c /= 255.0;
        }
    }
    rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 1.0 })
}

/// Extract the sampled texture path, HDR-compressed flag, `$color` and
/// `$nofog` from a sky VMT. Handles the `sky` shader's
/// `$hdrcompressedtexture` -> `$hdrbasetexture` -> `$basetexture` order
/// and LDR `UnlitGeneric`/other sky materials using `$basetexture`.
/// Returns `None` when the material names no resolvable texture parameter.
pub fn sky_face_settings(material: &VmtMaterial) -> Option<SkyFaceSettings> {
    if let Some(texture) = material.texture_path("$hdrcompressedtexture") {
        return Some(SkyFaceSettings {
            texture,
            hdr_compressed: true,
            color: parse_color(material),
            no_fog: material.is_no_fog(),
        });
    }
    let texture = material
        .texture_path("$hdrbasetexture")
        .or_else(|| material.texture_path("$basetexture"))?;
    Some(SkyFaceSettings {
        texture,
        hdr_compressed: false,
        color: parse_color(material),
        no_fog: material.is_no_fog(),
    })
}

/// Decode `$hdrcompressedtexture` mip 0 RGBA8 into linear RGB f32:
/// `(rgb / 255) * (a / 255) * 8 * color`. Only level 0 is emitted (the sky
/// is sampled at mip 0 with the half-texel inset in `sky.wgsl`); alpha is
/// set to 1.0 because the multiplier has already been folded into RGB.
pub fn decode_hdr_compressed_sky(
    texture_path: &str,
    image: &VtfImage,
    color: [f32; 3],
) -> Option<TextureData> {
    let mip = image.mips.first()?;
    let MipData::Rgba8(bytes) = &mip.data else {
        return None;
    };
    let width = mip.width;
    let height = mip.height;
    let pixels = (width as usize).checked_mul(height as usize)?;
    if pixels == 0 || bytes.len() < pixels.checked_mul(4)? {
        return None;
    }
    let mut values = Vec::with_capacity(pixels * 4);
    let mut legacy = Vec::with_capacity(pixels * 4);
    for px in bytes.chunks_exact(4).take(pixels) {
        let alpha = f32::from(px[3]) / 255.0;
        let scale = alpha * SKY_HDR_COMPRESSED_SCALE;
        let r = (f32::from(px[0]) / 255.0) * scale * color[0];
        let g = (f32::from(px[1]) / 255.0) * scale * color[1];
        let b = (f32::from(px[2]) / 255.0) * scale * color[2];
        values.extend_from_slice(&[r, g, b, 1.0]);
        legacy.extend_from_slice(&[
            (r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (b.clamp(0.0, 1.0) * 255.0).round() as u8,
            255,
        ]);
    }
    Some(TextureData {
        name: texture_path.to_string(),
        width,
        height,
        rgba8: legacy,
        mips: vec![TextureLevel::rgba32f(width, height, values)],
    })
}

/// sRGB byte -> linear light (piecewise IEC 61966-2-1).
fn srgb_byte_to_linear(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linearise an LDR sky mip chain and multiply by `color`, emitting an
/// HDR f32 chain (used when an LDR sky face carries a non-white `$color`).
pub fn tint_ldr_sky_to_hdr(
    texture_path: &str,
    image: &VtfImage,
    color: [f32; 3],
) -> Option<TextureData> {
    let mut mips = Vec::with_capacity(image.mips.len());
    for mip in &image.mips {
        let pixels = (mip.width as usize).checked_mul(mip.height as usize)?;
        if pixels == 0 {
            return None;
        }
        let values: Vec<f32> = match &mip.data {
            MipData::Rgba8(bytes) => {
                if bytes.len() < pixels.checked_mul(4)? {
                    return None;
                }
                let mut out = Vec::with_capacity(pixels * 4);
                for px in bytes.chunks_exact(4).take(pixels) {
                    out.extend_from_slice(&[
                        srgb_byte_to_linear(px[0]) * color[0],
                        srgb_byte_to_linear(px[1]) * color[1],
                        srgb_byte_to_linear(px[2]) * color[2],
                        1.0,
                    ]);
                }
                out
            }
            MipData::Rgba32F(values) => {
                if values.len() < pixels.checked_mul(4)? {
                    return None;
                }
                let mut out = Vec::with_capacity(pixels * 4);
                for px in values.chunks_exact(4).take(pixels) {
                    out.extend_from_slice(&[
                        px[0] * color[0],
                        px[1] * color[1],
                        px[2] * color[2],
                        1.0,
                    ]);
                }
                out
            }
        };
        mips.push(TextureLevel::rgba32f(mip.width, mip.height, values));
    }
    let first = mips.first()?;
    let legacy = match &first.data {
        engine_core::scene::TextureLevelData::Rgba32F(values) => values
            .iter()
            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect(),
        _ => Vec::new(),
    };
    Some(TextureData {
        name: texture_path.to_string(),
        width: first.width,
        height: first.height,
        rgba8: legacy,
        mips,
    })
}

/// Convert a decoded VTF image for a sky face to upload-ready
/// [`TextureData`], applying the HDR-compressed decode or `$color` tint.
pub fn sky_face_texture_data(
    texture_path: &str,
    image: &VtfImage,
    settings: &SkyFaceSettings,
) -> Option<TextureData> {
    if settings.hdr_compressed {
        return decode_hdr_compressed_sky(texture_path, image, settings.color);
    }
    let colored = settings.color.iter().any(|c| (c - 1.0).abs() > 1.0e-6);
    if colored {
        return tint_ldr_sky_to_hdr(texture_path, image, settings.color);
    }
    Some(crate::texture_data_from_vtf(texture_path, image))
}

/// Resolve one sky face material (`materials/skybox/<name>.vmt` or a bare
/// material name) through `db` and return its upload-ready texture.
/// Returns `None` when the material, its texture parameter, or the VTF is
/// absent/malformed; the caller tries the next candidate (per-face
/// fallback).
pub fn load_sky_face_texture(db: &AssetDb, material_name: &str) -> Option<TextureData> {
    let material = db.material(material_name).ok().flatten()?;
    let settings = sky_face_settings(&material)?;
    let image = db.texture(&settings.texture).ok().flatten()?;
    sky_face_texture_data(&settings.texture, &image, &settings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use asset_vtf::{Mip, PixelFormat};

    fn rgba_image(width: u32, height: u32, bytes: Vec<u8>) -> VtfImage {
        let mip = Mip {
            width,
            height,
            data: MipData::Rgba8(bytes),
        };
        VtfImage {
            width,
            height,
            format: PixelFormat::Rgba8888,
            flags: 0,
            mip_count: 1,
            frame_count: 1,
            is_cubemap: false,
            reflectivity: [0.0; 3],
            bump_scale: 1.0,
            mips: vec![mip.clone()],
            faces: vec![vec![mip]],
            frame_mips: Vec::new(),
        }
    }

    #[test]
    fn sky_vmt_keys_decode_hdr_compressed_and_color() {
        let hdr = VmtMaterial::parse(
            r#""sky" {
                "$hdrcompressedTexture" "skybox/sky_day01_01_hdrrt"
                "$basetexture" "skybox/sky_day01_01rt"
                "$color" "[0.5 1 0.25]"
                "$nofog" "1"
            }"#,
        )
        .unwrap();
        let s = sky_face_settings(&hdr).unwrap();
        assert_eq!(s.texture, "materials/skybox/sky_day01_01_hdrrt.vtf");
        assert!(s.hdr_compressed);
        assert_eq!(s.color, [0.5, 1.0, 0.25]);
        assert!(s.no_fog);

        // Decode: R=128/255, A=64/255 -> (128/255)*(64/255)*8*color.
        let img = rgba_image(1, 1, vec![128, 128, 128, 64]);
        let data = sky_face_texture_data(&s.texture, &img, &s).unwrap();
        assert_eq!(data.mips.len(), 1);
        let TextureLevel {
            data: engine_core::scene::TextureLevelData::Rgba32F(values),
            ..
        } = &data.mips[0]
        else {
            panic!("expected f32 sky mip");
        };
        let base = (128.0 / 255.0) * (64.0 / 255.0) * 8.0;
        assert!((values[0] - base * 0.5).abs() < 1e-5, "{values:?}");
        assert!((values[1] - base).abs() < 1e-5, "{values:?}");
        assert!((values[2] - base * 0.25).abs() < 1e-5, "{values:?}");
        assert_eq!(values[3], 1.0);

        // HDR base texture / base texture fallbacks when no compressed key.
        let hdr_base = VmtMaterial::parse(
            r#""sky" { "$hdrbasetexture" "skybox/h" "$basetexture" "skybox/l" }"#,
        )
        .unwrap();
        let s = sky_face_settings(&hdr_base).unwrap();
        assert_eq!(s.texture, "materials/skybox/h.vtf");
        assert!(!s.hdr_compressed);
        assert_eq!(s.color, [1.0, 1.0, 1.0]);

        let ldr = VmtMaterial::parse(
            r#""UnlitGeneric" { "$basetexture" "skybox/sky_day01_01rt" "$nofog" "1" }"#,
        )
        .unwrap();
        let s = sky_face_settings(&ldr).unwrap();
        assert_eq!(s.texture, "materials/skybox/sky_day01_01rt.vtf");
        assert!(!s.hdr_compressed);
        assert!(s.no_fog);
        assert!(sky_face_settings(&VmtMaterial::parse(r#""UnlitGeneric" {}"#).unwrap()).is_none());
    }

    #[test]
    fn ldr_sky_color_tints_linear_and_white_stays_ldr() {
        let white = SkyFaceSettings {
            texture: "materials/skybox/x.vtf".to_string(),
            hdr_compressed: false,
            color: [1.0, 1.0, 1.0],
            no_fog: true,
        };
        let img = rgba_image(1, 1, vec![255, 128, 0, 255]);
        let data = sky_face_texture_data(&white.texture, &img, &white).unwrap();
        assert!(data.mips.is_empty(), "white LDR stays lean sRGB upload");
        assert_eq!(data.rgba8, vec![255, 128, 0, 255]);

        let red = SkyFaceSettings {
            color: [1.0, 0.0, 0.0],
            ..white.clone()
        };
        let data = sky_face_texture_data(&white.texture, &img, &red).unwrap();
        let TextureLevel {
            data: engine_core::scene::TextureLevelData::Rgba32F(values),
            ..
        } = &data.mips[0]
        else {
            panic!("expected f32 tinted mip");
        };
        assert!((values[0] - 1.0).abs() < 1e-5);
        assert_eq!(values[1], 0.0);
        assert_eq!(values[2], 0.0);
        assert_eq!(values[3], 1.0);
    }

    #[test]
    fn brace_color_bytes_scale_by_255() {
        let m =
            VmtMaterial::parse(r#""sky" { "$basetexture" "x" "$color" "{128 0 255}" }"#).unwrap();
        let s = sky_face_settings(&m).unwrap();
        assert!((s.color[0] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(s.color[1], 0.0);
        assert!((s.color[2] - 1.0).abs() < 1e-6);
    }
}
