//! App-side colour-correction wiring (P24).
//!
//! Source `color_correction` map entities are global in this implementation
//! (radial falloff volumes are not evaluated): the first enabled entity with
//! a resolvable `.raw` LUT is decoded through `engine-assets` and attached
//! to `RenderScene::color_correction`. Runtime story events (`Enable`,
//! `Disable`, `Toggle`, `SetWeight`) update the same scene field from the
//! story runtime's weighted colour-correction state.

use std::path::Path;

use asset_bsp::BspFile;
use engine_assets::AssetDb;
use engine_core::scene::{ColorCorrectionDesc, ColorCorrectionLut, RenderScene, TonemapDesc};

/// Apply an `env_tonemap_controller` runtime state snapshot onto the
/// scene tonemap descriptor (auto-exposure limits, percent target, rate,
/// bloom scale, and fixed exposure when no UI override is set).
///
/// Story `SetAutoExposureMin`/`SetAutoExposureMax` values are Source
/// exposure multipliers; they are converted into the descriptor's log2
/// scene-luminance band so the renderer's goal exposure is clamped to
/// `[min, max]`:
/// `lum_band = [percent_target / max_exposure, percent_target / min_exposure]`.
pub(crate) fn apply_tonemap_state(
    scene: &mut RenderScene,
    tm: &engine_story::TonemapState,
    exposure_override: Option<f32>,
) {
    if tm.auto_exposure_min.is_none()
        && tm.auto_exposure_max.is_none()
        && tm.bloom_scale.is_none()
        && tm.tonemap_rate.is_none()
        && tm.percent_target.is_none()
        && tm.exposure.is_none()
    {
        return;
    }
    let mut desc = scene.tonemap.unwrap_or(TonemapDesc {
        exposure: 1.0,
        percent_target: 0.5,
        min_log_lum: -8.0,
        max_log_lum: -1.0,
        rate: 1.0,
        bloom_scale: 1.0,
    });
    if let Some(percent) = tm.percent_target.filter(|p| p.is_finite()) {
        desc.percent_target = percent.clamp(0.001, 1.0);
    }
    if let Some(exposure) = tm.exposure.filter(|e| e.is_finite())
        && exposure_override.is_none()
    {
        desc.exposure = exposure.clamp(0.1, 10.0);
    }
    let percent = if desc.percent_target.is_finite() {
        desc.percent_target.clamp(0.001, 1.0)
    } else {
        0.5
    };
    if tm.auto_exposure_min.is_some() || tm.auto_exposure_max.is_some() {
        let mut lum_min = desc.min_log_lum;
        let mut lum_max = desc.max_log_lum;
        if let Some(exposure_max) = tm.auto_exposure_max.filter(|v| v.is_finite() && *v > 0.0) {
            lum_min = (percent / exposure_max).log2();
        }
        if let Some(exposure_min) = tm.auto_exposure_min.filter(|v| v.is_finite() && *v > 0.0) {
            lum_max = (percent / exposure_min).log2();
        }
        if lum_min > lum_max {
            std::mem::swap(&mut lum_min, &mut lum_max);
        }
        desc.min_log_lum = lum_min;
        desc.max_log_lum = lum_max;
    }
    if let Some(rate) = tm.tonemap_rate.filter(|v| v.is_finite()) {
        desc.rate = rate.max(0.0);
    }
    if let Some(bloom) = tm.bloom_scale.filter(|v| v.is_finite()) {
        desc.bloom_scale = bloom.clamp(0.0, 16.0);
    }
    scene.tonemap = Some(desc);
}

/// Apply runtime `color_correction` layers `(filename, weight, enabled)` to
/// the scene: the highest-weight enabled layer becomes the active weighted
/// LUT (reusing an already-loaded LUT with the same filename, otherwise
/// loading from `content`). Disabled/absent/zero-weight/missing-LUT cases
/// clear the scene field so the renderer uses the identity fallback.
pub(crate) fn apply_color_correction_layers(
    scene: &mut RenderScene,
    weights: &[(String, f32, bool)],
    content: Option<&Path>,
) {
    let active = weights
        .iter()
        .filter(|(filename, weight, enabled)| {
            *enabled && !filename.trim().is_empty() && weight.is_finite() && *weight > 0.0
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(filename, weight, _)| (filename.clone(), *weight));
    let Some((filename, weight)) = active else {
        scene.color_correction = None;
        return;
    };
    let existing = scene
        .color_correction
        .as_ref()
        .filter(|desc| desc.filename.eq_ignore_ascii_case(&filename))
        .map(|desc| desc.lut.clone());
    let Some(lut) = existing.or_else(|| load_color_correction_lut(content, &filename)) else {
        scene.color_correction = None;
        return;
    };
    scene.color_correction = Some(ColorCorrectionDesc {
        filename,
        lut,
        enabled: true,
        weight: weight.clamp(0.0, 1.0),
    });
}

fn key_f32(entity: &asset_bsp::EntityEntry, keys: &[&str]) -> Option<f32> {
    for key in keys {
        if let Some(raw) = entity.get_str(key)
            && let Ok(value) = raw.trim().parse::<f32>()
            && value.is_finite()
        {
            return Some(value);
        }
    }
    None
}

fn key_bool(entity: &asset_bsp::EntityEntry, keys: &[&str]) -> Option<bool> {
    for key in keys {
        let Some(raw) = entity.get_str(key) else {
            continue;
        };
        let lower = raw.trim().to_ascii_lowercase();
        if lower == "true" {
            return Some(true);
        }
        if lower == "false" {
            return Some(false);
        }
        if let Ok(value) = lower.parse::<f32>() {
            return Some(value != 0.0);
        }
    }
    None
}

/// Wire the first enabled static `color_correction` entity from a parsed
/// entity list, if its LUT resolves. Split from
/// [`wire_static_color_correction`] so entity-key handling is unit-testable
/// without a full BSP.
pub(crate) fn wire_color_correction_entities(
    scene: &mut RenderScene,
    entities: &[asset_bsp::EntityEntry],
    db: Option<&AssetDb>,
) {
    for entity in entities {
        if !entity
            .classname()
            .is_some_and(|class| class.trim().eq_ignore_ascii_case("color_correction"))
        {
            continue;
        }
        let filename = entity
            .get_str("filename")
            .map(str::trim)
            .unwrap_or_default()
            .to_string();
        if filename.is_empty() {
            continue;
        }
        let start_disabled = key_bool(entity, &["startdisabled"]).unwrap_or(false);
        let enabled_key = key_bool(entity, &["enabled"]).unwrap_or(true);
        if start_disabled || !enabled_key {
            continue;
        }
        let max_weight = key_f32(entity, &["maxweight"])
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        if max_weight <= 0.0 {
            continue;
        }
        let Some(db) = db else {
            eprintln!(
                "warning: color_correction entity references {filename} but no content database is open"
            );
            continue;
        };
        match db.color_correction_lut(&filename) {
            Ok(Some(lut)) => {
                eprintln!("color_correction: applied {filename} weight {max_weight:.2}");
                scene.color_correction = Some(ColorCorrectionDesc {
                    filename,
                    lut,
                    enabled: true,
                    weight: max_weight,
                });
                return;
            }
            Ok(None) => {
                eprintln!("warning: color_correction LUT `{filename}` not found; using identity");
            }
            Err(error) => {
                eprintln!(
                    "warning: color_correction LUT `{filename}` failed to decode ({error}); using identity"
                );
            }
        }
    }
}

/// Wire the first enabled static `color_correction` entity from the BSP
/// entity lump, if its LUT resolves. Missing/malformed LUTs log a warning
/// and leave the scene on the identity fallback.
pub(crate) fn wire_static_color_correction(
    scene: &mut RenderScene,
    bytes: &[u8],
    db: Option<&AssetDb>,
) {
    let Ok(bsp) = BspFile::parse(bytes) else {
        return;
    };
    let Ok(entities) = bsp.entities() else {
        return;
    };
    wire_color_correction_entities(scene, &entities, db);
}

/// Load a LUT on demand for runtime story events (opens the content
/// database lazily; events are rare and LUTs are tiny).
pub(crate) fn load_color_correction_lut(
    content: Option<&Path>,
    filename: &str,
) -> Option<ColorCorrectionLut> {
    let root = content?;
    let db = match AssetDb::open(root) {
        Ok(db) => db,
        Err(error) => {
            eprintln!("warning: color_correction: cannot open content for `{filename}`: {error}");
            return None;
        }
    };
    match db.color_correction_lut(filename) {
        Ok(Some(lut)) => Some(lut),
        Ok(None) => {
            eprintln!("warning: color_correction LUT `{filename}` not found; using identity");
            None
        }
        Err(error) => {
            eprintln!(
                "warning: color_correction LUT `{filename}` failed to decode ({error}); using identity"
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    struct TempRoot(PathBuf);

    impl TempRoot {
        fn new(name: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "source-rs-app-postfx-{name}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0)
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(path.join("hl2/materials/correction")).expect("temp root");
            Self(path)
        }
    }

    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// 32x32x32 RGB888 `.raw` LUT filled with `rgb` (entry order doesn't
    /// matter for the wiring assertions, which only inspect decoded bytes).
    fn raw_lut(rgb: [u8; 3]) -> Vec<u8> {
        rgb.iter()
            .copied()
            .cycle()
            .take(98_304)
            .collect::<Vec<u8>>()
    }

    /// Minimal BSP v20 header with only the entity lump populated.
    fn tiny_bsp(entities: &str) -> Vec<u8> {
        let mut bytes = vec![0u8; 1036];
        bytes[..4].copy_from_slice(b"VBSP");
        bytes[4..8].copy_from_slice(&20i32.to_le_bytes());
        let offset = 1036u32;
        bytes[8..12].copy_from_slice(&offset.to_le_bytes());
        bytes[12..16].copy_from_slice(&(entities.len() as u32).to_le_bytes());
        bytes.extend_from_slice(entities.as_bytes());
        bytes
    }

    #[test]
    fn static_entity_wires_enabled_weighted_lut_and_skips_disabled() {
        let root = TempRoot::new("entity");
        fs::write(
            root.0.join("hl2/materials/correction/test.raw"),
            raw_lut([10, 20, 30]),
        )
        .expect("write lut");
        let db = AssetDb::open(&root.0).expect("open temp content");

        // startdisabled entity is skipped; the first enabled one wins with
        // its clamped maxweight.
        let entities = r#"
        { "classname" "worldspawn" }
        { "classname" "color_correction" "filename" "materials/correction/test.raw"
          "startDisabled" "1" }
        { "classname" "color_correction" "filename" "materials/correction/test.raw"
          "maxweight" "0.6" "enabled" "1" }
        { "classname" "color_correction" "filename" "materials/correction/other.raw" }
        "#;
        let mut scene = RenderScene::default();
        wire_static_color_correction(&mut scene, &tiny_bsp(entities), Some(&db));
        let correction = scene.color_correction.expect("enabled correction wired");
        assert_eq!(correction.filename, "materials/correction/test.raw");
        assert!(correction.enabled);
        assert!((correction.weight - 0.6).abs() < 1e-6);
        assert_eq!(correction.lut.size, 32);
        assert_eq!(correction.lut.rgba8.len(), 32 * 32 * 32 * 4);
        assert_eq!(&correction.lut.rgba8[..4], &[10, 20, 30, 255]);

        // Only disabled / missing-LUT entities -> identity fallback.
        let disabled = r#"
        { "classname" "color_correction" "filename" "materials/correction/test.raw"
          "startdisabled" "1" }
        { "classname" "color_correction" "filename" "materials/correction/test.raw"
          "enabled" "0" }
        "#;
        let mut scene = RenderScene::default();
        wire_static_color_correction(&mut scene, &tiny_bsp(disabled), Some(&db));
        assert!(scene.color_correction.is_none());

        let missing = r#"
        { "classname" "color_correction" "filename" "materials/correction/missing.raw" }
        "#;
        let mut scene = RenderScene::default();
        wire_static_color_correction(&mut scene, &tiny_bsp(missing), Some(&db));
        assert!(scene.color_correction.is_none());
    }

    #[test]
    fn runtime_lut_loader_reads_content_root_and_falls_back_on_errors() {
        let root = TempRoot::new("loader");
        fs::write(
            root.0.join("hl2/materials/correction/test.raw"),
            raw_lut([1, 2, 3]),
        )
        .expect("write lut");
        let lut = load_color_correction_lut(Some(&root.0), "materials/correction/test.raw")
            .expect("lut loads");
        assert_eq!(lut.size, 32);
        assert_eq!(&lut.rgba8[..4], &[1, 2, 3, 255]);
        assert!(
            load_color_correction_lut(Some(&root.0), "materials/correction/nope.raw").is_none()
        );
        fs::write(root.0.join("hl2/materials/correction/bad.raw"), b"bad").expect("write bad");
        assert!(load_color_correction_lut(Some(&root.0), "materials/correction/bad.raw").is_none());
        assert!(load_color_correction_lut(None, "materials/correction/test.raw").is_none());
    }

    #[test]
    fn story_tonemap_state_maps_limits_bloom_and_rate() {
        let mut scene = RenderScene {
            tonemap: Some(TonemapDesc {
                exposure: 1.0,
                percent_target: 0.5,
                min_log_lum: -8.0,
                max_log_lum: -1.0,
                rate: 1.0,
                bloom_scale: 1.0,
            }),
            ..Default::default()
        };
        let state = engine_story::TonemapState {
            auto_exposure_min: Some(0.25),
            auto_exposure_max: Some(1.5),
            bloom_scale: Some(2.5),
            tonemap_rate: Some(0.5),
            percent_target: Some(0.8),
            exposure: Some(1.25),
        };
        apply_tonemap_state(&mut scene, &state, None);
        let desc = scene.tonemap.expect("tonemap updated");
        assert!((desc.bloom_scale - 2.5).abs() < 1e-6);
        assert!((desc.rate - 0.5).abs() < 1e-6);
        assert!((desc.percent_target - 0.8).abs() < 1e-6);
        assert!((desc.exposure - 1.25).abs() < 1e-6);
        assert!((desc.min_log_lum - (0.8f32 / 1.5).log2()).abs() < 1e-5);
        assert!((desc.max_log_lum - (0.8f32 / 0.25).log2()).abs() < 1e-5);
        // UI exposure override wins over the runtime fixed exposure.
        apply_tonemap_state(&mut scene, &state, Some(0.75));
        assert!((scene.tonemap.unwrap().exposure - 1.25).abs() < 1e-6);
        let mut scene_with_override = scene.clone();
        scene_with_override.tonemap.as_mut().unwrap().exposure = 0.75;
        apply_tonemap_state(&mut scene_with_override, &state, Some(0.75));
        assert!((scene_with_override.tonemap.unwrap().exposure - 0.75).abs() < 1e-6);
        // No runtime fields -> no-op (base descriptor unchanged).
        let before = scene.tonemap;
        apply_tonemap_state(&mut scene, &engine_story::TonemapState::default(), None);
        assert_eq!(scene.tonemap.unwrap().exposure, before.unwrap().exposure);
    }

    #[test]
    fn color_correction_layers_weight_fade_and_identity_fallback() {
        let root = TempRoot::new("layers");
        fs::write(
            root.0.join("hl2/materials/correction/test.raw"),
            raw_lut([7, 8, 9]),
        )
        .expect("write lut");
        let mut scene = RenderScene::default();
        let layer = |weight: f32, enabled: bool| {
            vec![("materials/correction/test.raw".to_string(), weight, enabled)]
        };
        apply_color_correction_layers(&mut scene, &layer(0.75, true), Some(&root.0));
        let correction = scene.color_correction.clone().expect("LUT applied");
        assert_eq!(correction.filename, "materials/correction/test.raw");
        assert!((correction.weight - 0.75).abs() < 1e-6);
        assert!(correction.enabled);
        assert_eq!(&correction.lut.rgba8[..4], &[7, 8, 9, 255]);
        // Weight-only change updates weight in place (same decoded LUT).
        apply_color_correction_layers(&mut scene, &layer(0.5, true), Some(&root.0));
        let faded = scene.color_correction.as_ref().expect("weighted LUT");
        assert!((faded.weight - 0.5).abs() < 1e-6);
        assert_eq!(faded.lut, correction.lut);
        // Disabled / zero weight / empty / missing LUT -> identity fallback.
        apply_color_correction_layers(&mut scene, &layer(0.75, false), Some(&root.0));
        assert!(scene.color_correction.is_none(), "disabled -> identity");
        apply_color_correction_layers(&mut scene, &layer(0.0, true), Some(&root.0));
        assert!(scene.color_correction.is_none(), "zero weight -> identity");
        apply_color_correction_layers(&mut scene, &[], Some(&root.0));
        assert!(scene.color_correction.is_none(), "no layers -> identity");
        apply_color_correction_layers(
            &mut scene,
            &[("materials/correction/nope.raw".to_string(), 1.0, true)],
            Some(&root.0),
        );
        assert!(scene.color_correction.is_none(), "missing LUT -> identity");
        // Multiple enabled layers pick the highest weight.
        apply_color_correction_layers(
            &mut scene,
            &[
                ("materials/correction/test.raw".to_string(), 0.25, true),
                ("materials/correction/test.raw".to_string(), 0.6, true),
            ],
            Some(&root.0),
        );
        assert!((scene.color_correction.unwrap().weight - 0.6).abs() < 1e-6);
    }
}
