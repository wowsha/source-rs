//! Per-camera environment resolution helpers (P39).
//!
//! The renderer itself selects `fog_volume` / underwater fog and the
//! leaf-water reflection plane per frame from the scene descriptors
//! (`effective_fog` / `leaf_water_reflection_plane` in `engine-render`).
//! This module only enriches `UnderwaterVolume::fog` at map-load time
//! from the surface water material's `Water` VMT (`$fogenable`,
//! `$fogcolor`, `$fogstart`/`$fogend`) when a content database is
//! available; volumes without a parsed water VMT keep `fog: None` and
//! use the renderer's blue-green fallback. Surface texinfos in shipped
//! maps often carry VRAD's synthetic `maps/<map>/<base>_<x>_<y>_<z>`
//! pseudo-material name, so those are retargeted to `<base>` first just
//! like the chunk material wiring does.

use engine_assets::AssetDb;
use engine_core::scene::{FogParams, RenderScene};

/// Retarget a synthetic cubemap-probe pseudo-material name
/// (`maps/<map>/<base>_<x>_<y>_<z>`) to its base material; plain names
/// pass through unchanged. Invalid synthetic names return `None`.
fn resolved_surface_material(name: &str) -> Option<&str> {
    if crate::is_synthetic_material_name(name) {
        crate::synthetic_base_material(name)
    } else {
        Some(name)
    }
}

/// Linear-light `Water` VMT `$fogcolor` -> display/gamma units expected by
/// [`FogParams::color`] (the renderer linearises it back with `pow(2.2)`).
fn display_from_linear(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0).powf(1.0 / 2.2)
    } else {
        0.0
    }
}

/// Fill `fog` on every underwater leaf-water volume whose
/// `surface_material` resolves to a `Water` VMT with `$fogenable`.
/// Malformed/absent VMTs or non-Water materials leave the volume's fog
/// untouched (renderer fallback).
pub fn wire_underwater_fog(scene: &mut RenderScene, db: Option<&AssetDb>) {
    let Some(db) = db else {
        return;
    };
    for volume in &mut scene.underwater_volumes {
        if volume.fog.is_some() {
            continue;
        }
        let Some(material_name) = volume.surface_material.as_deref() else {
            continue;
        };
        let Some(material_name) = resolved_surface_material(material_name) else {
            continue;
        };
        let Ok(Some(material)) = db.material(material_name) else {
            continue;
        };
        let Some(settings) = engine_assets::water_settings(&material) else {
            continue;
        };
        if !settings.fog_enabled {
            continue;
        }
        let start = if settings.fog_start.is_finite() {
            settings.fog_start.max(0.0)
        } else {
            0.0
        };
        let mut end = if settings.fog_end.is_finite() {
            settings.fog_end
        } else {
            200.0
        };
        if end <= start {
            end = start + 200.0;
        }
        volume.fog = Some(FogParams {
            enabled: true,
            color: settings.fog_color.map(display_from_linear),
            start,
            end,
            max_density: 1.0,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::UnderwaterVolume;

    #[test]
    fn display_and_linear_roundtrip() {
        let lin = (7.0f32 / 255.0).powf(2.2);
        let display = display_from_linear(lin);
        assert!((display - 7.0 / 255.0).abs() < 1e-5);
        assert_eq!(display_from_linear(f32::NAN), 0.0);
        assert_eq!(display_from_linear(5.304), 1.0);
        // Synthetic VRAD surface texinfo names retarget to their base
        // water material; plain names pass through; malformed synthetic
        // names are skipped.
        assert_eq!(
            resolved_surface_material("nature/toxicslime002a"),
            Some("nature/toxicslime002a")
        );
        assert_eq!(
            resolved_surface_material("maps/d1_canals_06/nature/toxicslime002a_12520_9067_-199"),
            Some("nature/toxicslime002a")
        );
        assert_eq!(
            resolved_surface_material("maps/d1_canals_06/nature/bad"),
            None
        );
        // No db leaves volume fog None (renderer fallback).
        let mut scene = RenderScene {
            underwater_volumes: vec![UnderwaterVolume {
                mins: [-10.0; 3],
                maxs: [10.0; 3],
                surface_z: 0.0,
                min_z: -100.0,
                surface_material: Some("water/canal".to_string()),
                fog: None,
            }],
            ..Default::default()
        };
        wire_underwater_fog(&mut scene, None);
        assert!(scene.underwater_volumes[0].fog.is_none());
    }
}
