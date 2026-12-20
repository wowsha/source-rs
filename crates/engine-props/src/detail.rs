//! Detail-prop placement helpers (`prpd` type=model records) and
//! `ColorRGBExp32` decoding.

use asset_bsp::{DetailProp, DetailProps};

/// Decoded detail-model placement (one `prpd` type=0 record with a valid
/// model-dict entry and finite placement).
#[derive(Debug, Clone, PartialEq)]
pub struct DetailModelPlacement {
    /// Model path from the `prpd` model dictionary.
    pub model: String,
    pub origin: [f32; 3],
    /// QAngle degrees `[pitch, yaw, roll]`.
    pub angles: [f32; 3],
    pub scale: f32,
    /// Decoded `ColorRGBExp32` lighting as linear-ish RGB.
    pub lighting: [f32; 3],
    pub leaf: u16,
    pub sway_amount: u8,
    pub orientation: u8,
}

/// Decode a `ColorRGBExp32` (`[r, g, b, signed_exp]`) as
/// `channel * 2^exp` (the ambient/detail-light `ColorRGBExp32ToVector`
/// scale; non-finite/huge values saturate to a finite f32).
pub fn color_rgb_exp32(bytes: [u8; 4]) -> [f32; 3] {
    let exp = bytes[3] as i8;
    let scale = 2f64.powi(i32::from(exp));
    let max = f64::from(f32::MAX);
    [bytes[0], bytes[1], bytes[2]].map(|b| (f64::from(b) * scale).min(max) as f32)
}

/// Extract all model-type (`detail_type == 0`) detail-prop placements from
/// a parsed `prpd`/`dprp` dictionary. Records with an out-of-range/empty
/// model dictionary entry or non-finite origin/angles are skipped (count
/// returned as `(placements, skipped)`).
///
/// Source's `DetailObjectLump_t::m_flScale` is "for sprites only currently"
/// (`detailobjectsystem.cpp` ignores it for `DETAIL_PROP_TYPE_MODEL`), and
/// shipped maps leave garbage (zero/negative) values in that field for model
/// records; those default to scale `1.0` rather than being dropped.
pub fn detail_model_placements(detail: &DetailProps) -> (Vec<DetailModelPlacement>, usize) {
    let mut out = Vec::new();
    let mut skipped = 0usize;
    for prop in &detail.props {
        if prop.detail_type != 0 {
            continue;
        }
        let Some(placement) = detail_model_placement(detail, prop) else {
            skipped += 1;
            continue;
        };
        out.push(placement);
    }
    (out, skipped)
}

/// Build one placement from a `prpd` record.
pub fn detail_model_placement(
    detail: &DetailProps,
    prop: &DetailProp,
) -> Option<DetailModelPlacement> {
    let model = detail
        .models
        .get(usize::from(prop.dict_index))?
        .trim()
        .replace('\\', "/");
    if model.is_empty() {
        return None;
    }
    if !prop.origin.iter().all(|v| v.is_finite()) || !prop.angles.iter().all(|v| v.is_finite()) {
        return None;
    }
    let angles = prop.angles;
    let scale = if prop.scale.is_finite() && prop.scale > 0.0 {
        prop.scale
    } else {
        1.0
    };
    Some(DetailModelPlacement {
        model,
        origin: prop.origin,
        angles,
        scale,
        lighting: color_rgb_exp32(prop.lighting),
        leaf: prop.leaf,
        sway_amount: prop.sway_amount,
        orientation: prop.orientation,
    })
}

/// Count `prpd` records by `detail_type` (0 model, 1 sprite, 2/3 shape) -
/// useful for census logs/tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DetailTypeCounts {
    pub models: usize,
    pub sprites: usize,
    pub shapes: usize,
    pub other: usize,
    pub sprite_orientation: [usize; 3],
    pub sprite_sway: usize,
}

pub fn count_detail_types(detail: &DetailProps) -> DetailTypeCounts {
    let mut counts = DetailTypeCounts::default();
    for prop in &detail.props {
        match prop.detail_type {
            0 => counts.models += 1,
            1 => {
                counts.sprites += 1;
                let orientation = usize::from(prop.orientation.min(2));
                counts.sprite_orientation[orientation] += 1;
                if prop.sway_amount > 0 {
                    counts.sprite_sway += 1;
                }
            }
            2 | 3 => counts.shapes += 1,
            _ => counts.other += 1,
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use asset_bsp::SpriteDef;

    fn sample_detail() -> DetailProps {
        let sprite = SpriteDef {
            tlx: -8.0,
            tly: 0.0,
            lrx: 8.0,
            lry: 16.0,
            tex_tlx: 0.0,
            tex_tly: 0.0,
            tex_lrx: 0.5,
            tex_lry: 0.5,
        };
        let prop = |origin: [f32; 3], dict_index: u16, detail_type: u8, scale: f32| DetailProp {
            origin,
            angles: [0.0, 45.0, 0.0],
            dict_index,
            leaf: 12,
            lighting: [128, 64, 0, 0],
            light_styles: 0,
            light_style_count: 0,
            sway_amount: 3,
            shape_angle: 0,
            shape_size: 0,
            orientation: 2,
            detail_type,
            scale,
        };
        DetailProps {
            version: 4,
            models: vec![
                "models/props_foliage/grass01.mdl".to_string(),
                "".to_string(),
            ],
            sprites: vec![sprite],
            props: vec![
                prop([1.0, 2.0, 3.0], 0, 0, 0.75),
                prop([1.0, 2.0, 3.0], 1, 0, 1.0), // empty dict entry
                prop([1.0, 2.0, 3.0], 5, 0, 1.0), // out of range
                prop([1.0, 2.0, 3.0], 0, 0, 0.0), // garbage model scale -> 1.0
                prop([1.0, 2.0, 3.0], 0, 0, -2.0), // negative garbage scale -> 1.0
                prop([1.0, 2.0, 3.0], 0, 1, 1.0), // sprite
            ],
        }
    }

    #[test]
    fn placements_extract_valid_models_and_skip_bad_records() {
        let detail = sample_detail();
        let (placements, skipped) = detail_model_placements(&detail);
        assert_eq!(placements.len(), 3);
        assert_eq!(skipped, 2);
        let p = &placements[0];
        assert_eq!(p.model, "models/props_foliage/grass01.mdl");
        assert_eq!(p.origin, [1.0, 2.0, 3.0]);
        assert_eq!(p.angles, [0.0, 45.0, 0.0]);
        assert_eq!(p.scale, 0.75);
        assert_eq!(p.lighting, [128.0, 64.0, 0.0]);
        // Model detail records ignore the sprite-only m_flScale field.
        assert_eq!(placements[1].scale, 1.0);
        assert_eq!(placements[2].scale, 1.0);
        let counts = count_detail_types(&detail);
        assert_eq!(counts.models, 5);
        assert_eq!(counts.sprites, 1);
        assert_eq!(counts.sprite_orientation[2], 1);
        assert_eq!(counts.sprite_sway, 1);
    }

    #[test]
    fn rgb_exp32_handles_negative_exponent() {
        // 128 * 2^-2 = 32; 0 stays 0; max exponent saturates finite.
        assert_eq!(color_rgb_exp32([128, 0, 1, 0xFE]), [32.0, 0.0, 0.25]);
        let huge = color_rgb_exp32([255, 255, 255, 127]);
        assert!(huge.iter().all(|v| v.is_finite()));
    }
}
