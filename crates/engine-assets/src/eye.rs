//! Eye-material helpers (`Eyes` / `EyeRefract` VMTs) and direct texture
//! loading by content path.
//!
//! Shipped HL2 character eye materials use shader names outside the world
//! shader set (`eyes`/`Eyes` for the sclera + projected iris pair and
//! `EyeRefract` for the DX8-compatible vortex eyes). Their texture slots are
//! named `$basetexture`/`$iris` (or `$Iris`, with an `Eyes_dx8` fallback
//! block). This module extracts those slots without adding renderer or
//! filesystem policy to the VMT parser.

use asset_vmt::VmtMaterial;
use engine_core::scene::TextureData;

use crate::{AssetDb, AssetError, lock, texture_asset_path, texture_data_from_vtf};

/// Texture names declared by an eye material.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EyeMaterialTextures {
    /// Sclera/base texture name (`$basetexture`), if present.
    pub base_texture: Option<String>,
    /// Iris/pupil texture name (`$iris` / `$Iris`), if present.
    pub iris_texture: Option<String>,
    /// Optional `$glint` texture name.
    pub glint_texture: Option<String>,
}

fn nonempty(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

/// Resolve an eye material's `$basetexture`/`$iris`/`$glint` parameters.
/// Returns `None` for non-eye shaders. `Eyes` uses top-level parameters;
/// `EyeRefract` prefers its nested `Eyes_dx8` fallback block (original HL2
/// eyeball textures) and falls back to the top-level `$Iris`.
pub fn eye_material_textures(mat: &VmtMaterial) -> Option<EyeMaterialTextures> {
    let shader = mat.shader.as_str();
    if shader.eq_ignore_ascii_case("eyes") {
        return Some(EyeMaterialTextures {
            base_texture: material_base_texture(mat),
            iris_texture: nonempty(mat.get_str("$iris")).map(str::to_string),
            glint_texture: nonempty(mat.get_str("$glint")).map(str::to_string),
        });
    }
    if shader.eq_ignore_ascii_case("eyerefract") {
        let dx8 = mat.params.get_object("Eyes_dx8");
        let base_texture = dx8
            .and_then(|params| params.get_str("$basetexture"))
            .and_then(|value| nonempty(Some(value)))
            .map(str::to_string)
            .or_else(|| material_base_texture(mat));
        let iris_texture = dx8
            .and_then(|params| params.get_str("$iris"))
            .and_then(|value| nonempty(Some(value)))
            .or_else(|| nonempty(mat.get_str("$Iris")))
            .map(str::to_string);
        let glint_texture = nonempty(mat.get_str("$glint")).map(str::to_string);
        return Some(EyeMaterialTextures {
            base_texture,
            iris_texture,
            glint_texture,
        });
    }
    None
}

/// Base texture name for any VMT, including materials whose `$basetexture`
/// lives in a platform conditional block (for example the shipped combine
/// soldier VMT keeps `$baseTexture` under `>=dx90_20b` / `<dx90_20b`). The
/// DX90 branch is preferred, then any other nested block with a base texture.
pub fn material_base_texture(mat: &VmtMaterial) -> Option<String> {
    if let Some(base) = nonempty(mat.base_texture()) {
        return Some(base.to_string());
    }
    let mut dx90_fallback: Option<&str> = None;
    let mut any_fallback: Option<&str> = None;
    for (key, value) in &mat.params.entries {
        let Some(obj) = value.as_object() else {
            continue;
        };
        let Some(base) = nonempty(obj.get_str("$basetexture")) else {
            continue;
        };
        let key_lower = key.to_ascii_lowercase();
        if key_lower.starts_with(">=") && key_lower.contains("dx90") {
            return Some(base.to_string());
        }
        if key_lower.contains("dx90") && dx90_fallback.is_none() {
            dx90_fallback = Some(base);
        }
        if any_fallback.is_none() {
            any_fallback = Some(base);
        }
    }
    dx90_fallback.or(any_fallback).map(str::to_string)
}

impl AssetDb {
    /// Resolve a texture by content name/path (not via a VMT): accepts bare
    /// names, `materials/` prefixes, `/` or `\` separators and optional
    /// `.vtf`, returning upload-ready RGBA8 data from the shared cache.
    pub fn texture_data_by_name(
        &self,
        texture_name: &str,
    ) -> Result<Option<TextureData>, AssetError> {
        let Some(normalized) = texture_asset_path(texture_name) else {
            return Ok(None);
        };
        if let Some(cached) = lock(&self.texture_data_cache).get(&normalized) {
            return Ok(cached.clone());
        }
        let converted = self
            .texture(texture_name)?
            .map(|image| texture_data_from_vtf(&normalized, &image));
        lock(&self.texture_data_cache).insert(normalized, converted.clone());
        Ok(converted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vmt(shader: &str, body: &str) -> VmtMaterial {
        VmtMaterial::parse(&format!("\"{shader}\" {{ {body} }}")).expect("parse VMT")
    }

    #[test]
    fn eyes_material_extracts_base_and_iris() {
        let mat = vmt(
            "eyes",
            r#""$basetexture" "models/Humans/Male/dark_eyeball_l"
               "$iris" "models/Humans/Male/pupil_l""#,
        );
        let info = eye_material_textures(&mat).expect("eye material");
        assert_eq!(
            info.base_texture.as_deref(),
            Some("models/Humans/Male/dark_eyeball_l")
        );
        assert_eq!(
            info.iris_texture.as_deref(),
            Some("models/Humans/Male/pupil_l")
        );
        assert_eq!(info.glint_texture, None);
    }

    #[test]
    fn eyerefract_prefers_dx8_fallback_textures() {
        let mat = vmt(
            "EyeRefract",
            r#""$Iris" "models/vortigaunt/new_vort_eye"
               "Eyes_dx8"
               {
                   "$basetexture" "models/vortigaunt/eyeball"
                   "$iris" "models/vortigaunt/pupil"
               }"#,
        );
        let info = eye_material_textures(&mat).expect("eye material");
        assert_eq!(
            info.base_texture.as_deref(),
            Some("models/vortigaunt/eyeball")
        );
        assert_eq!(
            info.iris_texture.as_deref(),
            Some("models/vortigaunt/pupil")
        );
    }

    #[test]
    fn conditional_vmt_blocks_supply_dx90_base_texture() {
        let mat = vmt(
            "VertexLitGeneric",
            r#""$phong" "1"
               ">=dx90_20b" { "$baseTexture" "Models/Combine_soldier/combinesoldier_noalpha" }
               "<dx90_20b" { "$baseTexture" "Models/Combine_soldier/combinesoldiersheet" }"#,
        );
        assert_eq!(mat.base_texture(), None);
        assert_eq!(
            material_base_texture(&mat).as_deref(),
            Some("Models/Combine_soldier/combinesoldier_noalpha")
        );
    }

    #[test]
    fn non_eye_material_is_not_classified_as_eye() {
        let mat = vmt("VertexLitGeneric", r#""$basetexture" "models/foo/sheet""#);
        assert!(eye_material_textures(&mat).is_none());
        assert_eq!(
            material_base_texture(&mat).as_deref(),
            Some("models/foo/sheet")
        );
    }
}
