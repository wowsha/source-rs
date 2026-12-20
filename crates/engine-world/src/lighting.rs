//! Per-leaf ambient light cubes: lighting for props/entities that
//! have no baked lightmap of their own (`docs/FORMATS.md` §6.3,
//! `docs/WORLD.md` §6/§18.5).
//!
//! Verified lump layout (shipped HL2 v20 bytes + `docs/FORMATS.md`
//! §1.2/§2.14/§6.3):
//! - Lump 51 `LEAF_AMBIENT_INDEX_HDR` and lump 52 `LEAF_AMBIENT_INDEX`
//!   (LDR): one 4-byte `dleafambientindex_t` per leaf,
//!   `(ambientSampleCount u16, firstAmbientSample u16)`, little-endian.
//! - Lump 55 `LEAF_AMBIENT_LIGHTING_HDR` and lump 56
//!   `LEAF_AMBIENT_LIGHTING` (LDR): 28-byte `dleafambientlighting_t`
//!   samples — a `CompressedLightCube` (6 × `ColorRGBExp32` = 24 B),
//!   then x/y/z position-fraction bytes (0..255 across the leaf bbox),
//!   then 1 pad byte.
//! - The index entry count equals the leaf count, and the summed
//!   sample counts equal the sample lump's record count, on shipped
//!   maps (trainstation_01: 5558 leaves, 13350 HDR / 13479 LDR
//!   samples; coast_01: 1920 leaves, 10035 / 10063) — the tests
//!   re-verify this on real files.
//! - HDR selection (FORMATS §1.2): v20 maps carry both copies;
//!   prefer the HDR pair (51/55) when both lumps are non-empty, fall
//!   back to LDR (52/56). Selection is per-pair, not per-leaf.
//! - v19 maps (leaf lump version 0, 56-byte leaves) have no ambient
//!   lumps: each leaf carries a single inline cube at record offset
//!   30 (24 B, then 2 pad). [`ambient_at`] uses it directly.
//! - Leaves with sample count 0 (solid leaves; ~37–52% on shipped
//!   maps) yield `None`. VRAD writes the nearest lit leaf's index
//!   into such entries' `firstAmbientSample` as a reference hack;
//!   that value is not a sample offset and is deliberately not
//!   followed (noclip likewise reports no samples for them).
//!
//! RGBExp32 decode — a scale trap, verified against VRAD/mathlib:
//! `TexLightToLinear(byte, signed_exp) = byte * 2^signed_exp / 255`
//! is the *lightmap* consumer (the `power2_n` table is indexed
//! `2^(i-128)/255` at `i = signed_exp + 128`, which cancels to the
//! formula above; cf. `lightmap::decode_luxel_linear`). Ambient cubes are
//! instead decoded through `ColorRGBExp32ToVector`, which is
//! `255 * TexLightToLinear(...) = byte * 2^signed_exp` (mathlib's own
//! "FIXME: why is there a factor of 255 built into this?"; noclip
//! mirrors it as `unpack * 255`). VRAD encodes ambient cube vectors
//! (~0..1 irradiance) with `VectorToColorRGBExp32`, which normalises
//! the max channel into [128, 255] — hence shipped ambient exponents
//! cluster near −10 (byte·2^exp ≈ 0.2) while lightmap exponents sit
//! near −1..1. Decoding ambient with the lightmap `/255` would give
//! ~0.001 everywhere: props would tint from the minimum floor only.
//! [`AmbientCube`] faces therefore store `byte * 2^(signed exp)`,
//! unclamped (bright exterior samples can exceed 1.0; [`prop_tint`]
//! clamps its result).
//!
//! Face order is +x, −x, +y, −y, +z, −z (VRAD `g_BoxDirections`,
//! noclip `ambientCubeDirections`). Multi-sample leaves are
//! reconstructed with VRAD's inverse-square weighting
//! (`Mod_LeafAmbientColorAtPos`: weight `1/(dist²+1)` over sample
//! positions `mins + frac/255·(maxs−mins)`, normalised), with a
//! 1-sample fast path.

use asset_bsp::{BspFile, DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE, DWorldLight};
use engine_core::scene::{DynamicLight, DynamicLights, RenderScene};

/// `LEAF_AMBIENT_INDEX_HDR` (`dleafambientindex_t` × leaves, 4 B each).
const LUMP_LEAF_AMBIENT_INDEX_HDR: usize = 51;
/// `LEAF_AMBIENT_INDEX` (LDR).
const LUMP_LEAF_AMBIENT_INDEX: usize = 52;
/// `LEAF_AMBIENT_LIGHTING_HDR` (`dleafambientlighting_t`, 28 B/sample).
const LUMP_LEAF_AMBIENT_LIGHTING_HDR: usize = 55;
/// `LEAF_AMBIENT_LIGHTING` (LDR).
const LUMP_LEAF_AMBIENT_LIGHTING: usize = 56;

/// Bytes per `dleafambientindex_t` entry: `(count u16, first u16)`.
const AMBIENT_INDEX_SIZE: usize = 4;
/// Bytes per `dleafambientlighting_t` sample: 24 B cube + 3 fraction + 1 pad.
const AMBIENT_SAMPLE_SIZE: usize = 28;
/// Offset of the v0 inline cube inside a 56-byte leaf record.
const LEAF_V0_CUBE_OFFSET: usize = 30;
/// Minimum [`prop_tint`] channel: props are never pure black.
pub const PROP_TINT_MIN: f32 = 0.03;

/// A 6-axis ambient light cube in linear RGB (see module docs for
/// the RGBExp32 scale). `faces` order: +x, −x, +y, −y, +z, −z.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmbientCube {
    pub faces: [[f32; 3]; 6],
}

impl AmbientCube {
    /// Mean of the six faces, per channel.
    pub fn average(&self) -> [f32; 3] {
        let mut sum = [0.0f32; 3];
        for face in self.faces {
            for (c, v) in face.iter().enumerate() {
                sum[c] += *v;
            }
        }
        sum.map(|v| v / 6.0)
    }

    /// Ambient light arriving from `normal`'s direction: the
    /// squared-weight blend of the three faces facing the normal
    /// (Source/noclip light-cube sampling). Each axis contributes
    /// its sign-facing face with weight `n_i² / Σ n_j²`, so
    /// axis-aligned normals return that face exactly, equal
    /// diagonals blend the corner faces evenly, and off-axis
    /// normals bias more strongly toward the dominant axis than a
    /// linear `|n_i| / Σ|n|` blend would. The normal need not be
    /// normalised: the weights are scale-invariant (an extreme-magnitude
    /// fallback via the max component keeps that true even when the
    /// raw squares would overflow/underflow). A zero or non-finite
    /// normal yields [`Self::average`].
    pub fn directional(&self, normal: [f32; 3]) -> [f32; 3] {
        if normal.iter().any(|v| !v.is_finite()) {
            return self.average();
        }
        let squares = normal.map(|v| v * v);
        let sum_sq: f32 = squares.iter().sum();
        let weights = if sum_sq.is_finite() && sum_sq > 0.0 {
            squares.map(|s| s / sum_sq)
        } else {
            // Overflow (huge components) or underflow (tiny ones):
            // rescale by the max component first — the normalised
            // squared weights are unchanged by any positive scale.
            let max_abs = normal.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            if !max_abs.is_finite() || max_abs <= 0.0 {
                return self.average();
            }
            let scaled = normal.map(|v| {
                let s = v / max_abs;
                s * s
            });
            let scaled_sum: f32 = scaled.iter().sum();
            if !scaled_sum.is_finite() || scaled_sum <= 0.0 {
                return self.average();
            }
            scaled.map(|s| s / scaled_sum)
        };
        let face_index = [
            usize::from(normal[0] < 0.0),     // +x (0) or −x (1)
            2 + usize::from(normal[1] < 0.0), // +y (2) or −y (3)
            4 + usize::from(normal[2] < 0.0), // +z (4) or −z (5)
        ];
        let mut out = [0.0f32; 3];
        for axis in 0..3 {
            let w = weights[axis];
            if w == 0.0 {
                continue;
            }
            let face = self.faces[face_index[axis]];
            for c in 0..3 {
                out[c] += w * face[c];
            }
        }
        out
    }
}

/// Leaf layout from lump 10's version field (not the container
/// version): v0 = 56-byte records (v19), v1 = 32-byte records (v20).
/// Returns `(stride, leaf_count)`; `None` on an unknown version or a
/// lump length that is not a whole number of records (matching
/// `BspFile::leaves` strictness).
fn leaf_layout(bsp: &BspFile) -> Option<(usize, usize)> {
    let stride = match bsp.lumps[asset_bsp::LUMP_LEAVES].version {
        0 => 56,
        1 => 32,
        _ => return None,
    };
    let bytes = bsp.lump_bytes(asset_bsp::LUMP_LEAVES).ok()?;
    if bytes.len() % stride != 0 {
        return None;
    }
    Some((stride, bytes.len() / stride))
}

/// The worldspawn leaf containing `pos`, by walking the node tree
/// from node 0: at each node, `dist = n·pos − plane.dist`;
/// `dist >= 0` (the positive side, `n·x >= d`) takes `children[0]`,
/// otherwise `children[1]`; a negative child `c` is leaf `−c − 1`.
/// (Equivalently `n·x <= d` goes to `children[1]`, with points
/// exactly on a plane going to `children[0]`.) Verified against
/// shipped files: walking to a leaf-bbox centre lands in a leaf
/// whose bbox contains the point in 794/794 (trainstation) and
/// 918/920 (coast) checked cases under this convention, 0 under the
/// inverted one; noclip's `queryPoint` uses the same sign rule.
///
/// Returns `None` for a non-finite position, empty/malformed
/// planes/nodes/leaves, out-of-range references, or a cyclic tree
/// (visits are bounded by the node count). No allocation: the
/// planes/nodes accessors borrow typed slices of the file bytes.
pub fn leaf_at(bsp: &BspFile, pos: [f32; 3]) -> Option<u16> {
    if pos.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let nodes = bsp.nodes().ok()?;
    let planes = bsp.planes().ok()?;
    if nodes.is_empty() {
        return None;
    }
    let (_, leaf_count) = leaf_layout(bsp)?;
    let mut current: i32 = 0;
    for _ in 0..=nodes.len() {
        if current < 0 {
            let leaf = i64::from(current).checked_neg()?.checked_sub(1)?;
            if leaf < 0 || leaf as usize >= leaf_count {
                return None;
            }
            return u16::try_from(leaf).ok();
        }
        let node = nodes.get(usize::try_from(current).ok()?)?;
        let plane = planes.get(usize::try_from(node.planenum).ok()?)?;
        if plane.normal.iter().any(|v| !v.is_finite()) || !plane.dist.is_finite() {
            return None;
        }
        let dist = plane.normal[0] * pos[0] + plane.normal[1] * pos[1] + plane.normal[2] * pos[2]
            - plane.dist;
        if !dist.is_finite() {
            return None;
        }
        current = if dist >= 0.0 {
            node.children[0]
        } else {
            node.children[1]
        };
    }
    None
}

/// Decode one `ColorRGBExp32` face for an ambient cube:
/// `byte * 2^(signed exponent)` per channel (see module docs for
/// why there is no `/255` here, unlike lightmap luxels). Computed
/// in f64 and saturated to a finite f32 so a malformed huge
/// exponent cannot produce infinities.
fn decode_rgb_exp32(bytes: &[u8; 4]) -> [f32; 3] {
    let scale = 2f64.powi(i32::from(bytes[3] as i8));
    let max = f64::from(f32::MAX);
    [bytes[0], bytes[1], bytes[2]].map(|b| (f64::from(b) * scale).min(max) as f32)
}

/// Decode the 24-byte `CompressedLightCube` prefix of a sample (or a
/// v0 leaf's inline cube). Callers guarantee `bytes.len() >= 24`.
fn decode_cube(bytes: &[u8]) -> Option<AmbientCube> {
    let mut faces = [[0.0f32; 3]; 6];
    for (i, face) in faces.iter_mut().enumerate() {
        let raw: &[u8; 4] = bytes.get(i * 4..i * 4 + 4)?.try_into().ok()?;
        *face = decode_rgb_exp32(raw);
    }
    Some(AmbientCube { faces })
}

/// A leaf's bbox (`mins`, `maxs`) parsed in place from lump 10 —
/// no allocation, independent of the v0/v1 record stride.
fn leaf_bounds(bsp: &BspFile, leaf: u16) -> Option<([f32; 3], [f32; 3])> {
    let (stride, _) = leaf_layout(bsp)?;
    let bytes = bsp.lump_bytes(asset_bsp::LUMP_LEAVES).ok()?;
    let base = usize::from(leaf).checked_mul(stride)?;
    let i16_at = |off: usize| -> Option<i16> {
        let b = bytes.get(base + off..base + off + 2)?;
        Some(i16::from_le_bytes([b[0], b[1]]))
    };
    let mins = [i16_at(8)?, i16_at(10)?, i16_at(12)?].map(f32::from);
    let maxs = [i16_at(14)?, i16_at(16)?, i16_at(18)?].map(f32::from);
    Some((mins, maxs))
}

/// Ambient cube of `leaf` as seen from `pos` (multi-sample leaves
/// are inverse-square interpolated over their sample positions;
/// see module docs).
fn ambient_for_leaf(bsp: &BspFile, leaf: u16, pos: [f32; 3]) -> Option<AmbientCube> {
    // v0 leaves (BSP v19): single inline cube, no ambient lumps.
    if bsp.lumps[asset_bsp::LUMP_LEAVES].version == 0 {
        let (stride, _) = leaf_layout(bsp)?;
        let bytes = bsp.lump_bytes(asset_bsp::LUMP_LEAVES).ok()?;
        let base = usize::from(leaf).checked_mul(stride)?;
        let cube = bytes.get(base + LEAF_V0_CUBE_OFFSET..base + LEAF_V0_CUBE_OFFSET + 24)?;
        return decode_cube(cube);
    }

    // Prefer the HDR pair when both lumps are non-empty (v20 maps
    // carry both copies at different lengths); else LDR.
    let hdr_index = bsp.lump_bytes(LUMP_LEAF_AMBIENT_INDEX_HDR).ok();
    let hdr_samples = bsp.lump_bytes(LUMP_LEAF_AMBIENT_LIGHTING_HDR).ok();
    let (index, samples) = match (hdr_index, hdr_samples) {
        (Some(i), Some(s)) if !i.is_empty() && !s.is_empty() => (i, s),
        _ => (
            bsp.lump_bytes(LUMP_LEAF_AMBIENT_INDEX).ok()?,
            bsp.lump_bytes(LUMP_LEAF_AMBIENT_LIGHTING).ok()?,
        ),
    };

    let entry_off = usize::from(leaf).checked_mul(AMBIENT_INDEX_SIZE)?;
    let entry = index.get(entry_off..entry_off + AMBIENT_INDEX_SIZE)?;
    let count = usize::from(u16::from_le_bytes([entry[0], entry[1]]));
    let first = usize::from(u16::from_le_bytes([entry[2], entry[3]]));
    if count == 0 {
        return None;
    }
    let end = first.checked_add(count)?;
    let end_bytes = end.checked_mul(AMBIENT_SAMPLE_SIZE)?;
    if end_bytes > samples.len() {
        return None;
    }
    let sample_at = |k: usize| -> Option<&[u8]> {
        let off = first.checked_add(k)?.checked_mul(AMBIENT_SAMPLE_SIZE)?;
        samples.get(off..off + AMBIENT_SAMPLE_SIZE)
    };

    if count == 1 {
        return decode_cube(sample_at(0)?);
    }
    // Inverse-square interpolation over the leaf's samples (VRAD
    // `Mod_LeafAmbientColorAtPos` / noclip `computeAmbientCubeFromLeaf`).
    // Without a readable bbox there are no sample positions to
    // weight by; fall back to the first sample.
    let Some((mins, maxs)) = leaf_bounds(bsp, leaf) else {
        return decode_cube(sample_at(0)?);
    };
    let mut accum = [[0.0f32; 3]; 6];
    let mut total_weight = 0.0f32;
    for k in 0..count {
        let rec = sample_at(k)?;
        let cube = decode_cube(rec)?;
        let mut dist2 = 0.0f32;
        for a in 0..3 {
            let frac = f32::from(rec[24 + a]) / 255.0;
            let sample_pos = mins[a] + frac * (maxs[a] - mins[a]);
            let d = sample_pos - pos[a];
            dist2 += d * d;
        }
        let weight = 1.0 / (dist2 + 1.0);
        if !weight.is_finite() {
            continue;
        }
        total_weight += weight;
        for (acc_face, face) in accum.iter_mut().zip(cube.faces.iter()) {
            for (acc_v, v) in acc_face.iter_mut().zip(face.iter()) {
                *acc_v += weight * *v;
            }
        }
    }
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return decode_cube(sample_at(0)?);
    }
    for face in &mut accum {
        for v in face.iter_mut() {
            *v /= total_weight;
        }
    }
    Some(AmbientCube { faces: accum })
}

/// The ambient cube for a hypothetical prop at `pos`: the cube of
/// the leaf containing the point (see [`leaf_at`]), interpolated
/// over that leaf's samples (v0 leaves: the inline single cube).
/// `None` when the point is in no leaf, the leaf has no ambient
/// samples, or the ambient lumps are truncated/malformed.
pub fn ambient_at(bsp: &BspFile, pos: [f32; 3]) -> Option<AmbientCube> {
    let leaf = leaf_at(bsp, pos)?;
    ambient_for_leaf(bsp, leaf, pos)
}

/// A per-channel tint in `[PROP_TINT_MIN, 1.0]` for material at
/// `lighting_origin`: the [`AmbientCube::average`] of
/// [`ambient_at`], clamped so props are never pure black even in
/// unlit leaves (and never blow out past white). With no ambient
/// data at the point the result is the flat minimum grey.
pub fn prop_tint(bsp: &BspFile, lighting_origin: [f32; 3]) -> [f32; 3] {
    let avg = ambient_at(bsp, lighting_origin)
        .map(|cube| cube.average())
        .unwrap_or([0.0; 3]);
    avg.map(|v| {
        if v.is_nan() || v < PROP_TINT_MIN {
            PROP_TINT_MIN
        } else if v > 1.0 {
            1.0
        } else {
            v
        }
    })
}

/// Apply VRAD/HL2 world-light fixups (noclip `BSPFile.ts:1273-1309`):
/// all-zero distance attenuation on point/spot lights becomes pure
/// quadratic, point exponent 0 becomes 1, and radius 0 derives a cutoff
/// from the attenuation triple and intensity magnitude.
fn fixed_world_light(mut light: DWorldLight, min_light_value: f32) -> DWorldLight {
    let type_point = light.light_type == asset_bsp::DWORLD_LIGHT_POINT;
    let type_spot = light.light_type == asset_bsp::DWORLD_LIGHT_SPOTLIGHT;
    if light.quadratic_attn == 0.0
        && light.linear_attn == 0.0
        && light.constant_attn == 0.0
        && (type_point || type_spot)
    {
        light.quadratic_attn = 1.0;
    }
    if light.exponent == 0.0 && type_point {
        light.exponent = 1.0;
    }
    if light.radius == 0.0 {
        if light.quadratic_attn == 0.0 && light.linear_attn == 0.0 {
            light.radius = 2000.0;
        } else if light.quadratic_attn == 0.0 {
            let scalar = (light.intensity[0].powi(2)
                + light.intensity[1].powi(2)
                + light.intensity[2].powi(2))
            .sqrt();
            light.radius = (scalar / min_light_value - light.constant_attn) / light.linear_attn;
        } else {
            let scalar = (light.intensity[0].powi(2)
                + light.intensity[1].powi(2)
                + light.intensity[2].powi(2))
            .sqrt();
            let a = light.quadratic_attn;
            let b = light.linear_attn;
            let c = light.constant_attn - scalar / min_light_value;
            let rad = b * b - 4.0 * a * c;
            light.radius = if rad > 0.0 {
                (-b + rad.sqrt()) / (2.0 * a)
            } else {
                2000.0
            };
        }
        if !light.radius.is_finite() || light.radius <= 0.0 {
            light.radius = 2000.0;
        }
    }
    light
}

/// Distance falloff matching noclip `worldLightDistanceFalloff`.
fn world_light_distance_falloff(light: &DWorldLight, delta: [f32; 3]) -> f32 {
    let sqdist = delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2];
    if !sqdist.is_finite() {
        return 0.0;
    }
    if light.radius > 0.0 && sqdist > light.radius * light.radius {
        return 0.0;
    }
    match light.light_type {
        asset_bsp::DWORLD_LIGHT_POINT | asset_bsp::DWORLD_LIGHT_SPOTLIGHT => {
            let dist = sqdist.sqrt();
            let denom =
                light.constant_attn + dist * light.linear_attn + sqdist * light.quadratic_attn;
            if denom.is_finite() && denom > 1.0e-12 {
                1.0 / denom
            } else {
                0.0
            }
        }
        asset_bsp::DWORLD_LIGHT_SURFACE => 1.0 / sqdist.max(1.0),
        asset_bsp::DWORLD_LIGHT_SKY => 0.1,
        asset_bsp::DWORLD_LIGHT_SKY_AMBIENT => 0.0,
        asset_bsp::DWORLD_LIGHT_QUAKE => (light.linear_attn - sqdist.sqrt()).max(0.0),
        _ => 0.0,
    }
}

fn normalized_or(v: [f32; 3], fallback: [f32; 3]) -> [f32; 3] {
    if v.iter().any(|c| !c.is_finite()) {
        return fallback;
    }
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1.0e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        fallback
    }
}

/// Convert a selected `DWorldLight` to the shader-facing [`DynamicLight`]
/// layout (noclip `fillWorldLight`).
fn world_light_to_dynamic(light: &DWorldLight) -> DynamicLight {
    let color = light
        .intensity
        .map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 });
    let normal = normalized_or(light.normal, [0.0, 0.0, 1.0]);
    let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    match light.light_type {
        asset_bsp::DWORLD_LIGHT_POINT => DynamicLight {
            position: light.origin,
            color,
            direction: [0.0; 3],
            attenuation: [
                finite(light.constant_attn, 0.0),
                finite(light.linear_attn, 0.0),
                finite(light.quadratic_attn, 1.0),
            ],
            kind: 1.0,
            exponent: finite(light.exponent, 1.0),
            stopdot: 1.0,
            stopdot2: 0.0,
        },
        asset_bsp::DWORLD_LIGHT_SPOTLIGHT => DynamicLight {
            position: light.origin,
            color,
            direction: normal,
            attenuation: [
                finite(light.constant_attn, 0.0),
                finite(light.linear_attn, 0.0),
                finite(light.quadratic_attn, 1.0),
            ],
            kind: 2.0,
            exponent: finite(light.exponent, 1.0).max(0.01),
            stopdot: finite(light.stopdot, 1.0),
            stopdot2: finite(light.stopdot2, 0.0),
        },
        asset_bsp::DWORLD_LIGHT_SURFACE => DynamicLight {
            position: light.origin,
            color,
            direction: normal,
            attenuation: [0.0, 0.0, 1.0],
            kind: 1.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        },
        asset_bsp::DWORLD_LIGHT_SKY => DynamicLight {
            position: [0.0; 3],
            color,
            direction: normal,
            attenuation: [1.0, 0.0, 0.0],
            kind: 3.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        },
        asset_bsp::DWORLD_LIGHT_QUAKE => DynamicLight {
            position: light.origin,
            color,
            direction: [0.0; 3],
            attenuation: [0.0, finite(light.linear_attn, 1.0).max(1.0e-3), 0.0],
            kind: 1.0,
            exponent: 1.0,
            stopdot: 1.0,
            stopdot2: 0.0,
        },
        _ => DynamicLight::default(),
    }
}

/// Select the top-4 dynamic world lights for one lighting origin, ordered
/// by distance falloff × NTSC luminance intensity (noclip
/// `LightCache.cacheWorldLights`). Lights flagged `InAmbientCube` are
/// skipped when the leaf has baked ambient samples (they are already in
/// the prop's ambient cube); lights outside radius / zero intensity are
/// ignored, and non-positive/sky-ambient types never enter.
pub(crate) fn select_dynamic_world_lights(
    lights: &[DWorldLight],
    pos: [f32; 3],
    has_ambient_leaf_lighting: bool,
    min_light_value: f32,
) -> DynamicLights {
    let mut chosen: Vec<(f32, DynamicLight)> = Vec::with_capacity(4);
    for raw in lights {
        let light = fixed_world_light(*raw, min_light_value);
        if has_ambient_leaf_lighting && (light.flags & DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE) != 0 {
            continue;
        }
        let delta = [
            light.origin[0] - pos[0],
            light.origin[1] - pos[1],
            light.origin[2] - pos[2],
        ];
        let ratio = world_light_distance_falloff(&light, delta);
        if !ratio.is_finite() || ratio <= 0.0 {
            continue;
        }
        let luma =
            0.299 * light.intensity[0] + 0.587 * light.intensity[1] + 0.114 * light.intensity[2];
        let intensity = ratio * luma;
        if !intensity.is_finite() || intensity <= 0.0 {
            continue;
        }
        let dynamic = world_light_to_dynamic(&light);
        if dynamic.kind <= 0.5 {
            continue;
        }
        // Sorted insertion (descending), keeping at most 4.
        let insert_at = chosen
            .iter()
            .position(|(existing, _)| intensity > *existing)
            .unwrap_or(chosen.len());
        if insert_at < 4 {
            chosen.insert(insert_at, (intensity, dynamic));
            if chosen.len() > 4 {
                chosen.truncate(4);
            }
        }
    }
    let mut out = DynamicLights::default();
    for (slot, (_, light)) in chosen.into_iter().enumerate() {
        out.lights[slot] = light;
    }
    out
}

/// Entity / dynamic-prop lighting sampled from the map at a world point:
/// the leaf ambient cube (when the containing leaf has baked samples) and
/// the top-4 dynamic world-light cache (when any light is in range).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropLighting {
    pub ambient: Option<AmbientCube>,
    pub dynamic_lights: Option<DynamicLights>,
}

/// Minimal map-owned lighting description used by runtime dynamic props:
/// owns the parsed BSP bytes once and pre-parses the world-lights lump so
/// per-frame sampling only walks the node tree and ambient sample tables.
pub struct MapLighting {
    bsp: BspFile<'static>,
    world_lights: Vec<DWorldLight>,
    min_light_value: f32,
}

impl MapLighting {
    /// Build from raw BSP bytes. `None` when the file is not a parseable
    /// BSP; maps without ambient/world-light data still return `Some` so
    /// callers can use the standard `prop_tint` fallback floor.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let bsp = BspFile::parse_owned(bytes.to_vec()).ok()?;
        let world_lights = bsp.world_lights().unwrap_or_default();
        let min_light_value = if bsp.lighting_hdr().map(|l| !l.is_empty()).unwrap_or(false) {
            0.015
        } else {
            0.03
        };
        Some(Self {
            bsp,
            world_lights,
            min_light_value,
        })
    }

    /// Sample the ambient cube and top-4 dynamic world lights at `pos`.
    pub fn sample(&self, pos: [f32; 3]) -> PropLighting {
        let ambient = ambient_at(&self.bsp, pos);
        let dynamic_lights = if self.world_lights.is_empty() {
            None
        } else {
            let selected = select_dynamic_world_lights(
                &self.world_lights,
                pos,
                ambient.is_some(),
                self.min_light_value,
            );
            selected.any_enabled().then_some(selected)
        };
        PropLighting {
            ambient,
            dynamic_lights,
        }
    }

    /// Clamped flat fallback tint (see [`prop_tint`]) at `pos`.
    pub fn prop_tint_at(&self, pos: [f32; 3]) -> [f32; 3] {
        prop_tint(&self.bsp, pos)
    }
}

/// Top-4 dynamic world lights for an arbitrary point (same selection and
/// fixups as [`apply_dynamic_world_lights`]).
pub fn dynamic_lights_at(bsp: &BspFile, pos: [f32; 3]) -> Option<DynamicLights> {
    let lights = bsp.world_lights().ok()?;
    if lights.is_empty() {
        return None;
    }
    let min_light_value = if bsp.lighting_hdr().map(|l| !l.is_empty()).unwrap_or(false) {
        0.015
    } else {
        0.03
    };
    let has_ambient = ambient_at(bsp, pos).is_some();
    let selected = select_dynamic_world_lights(&lights, pos, has_ambient, min_light_value);
    selected.any_enabled().then_some(selected)
}

/// Populate `MeshChunk::dynamic_lights` for every prop/entity chunk with
/// a lighting origin (`lighting_origin`), using the map's world-lights
/// lump (HDR preferred). World/lightmapped chunks and environment
/// geometry stay `None`. Returns the number of chunks given lights.
pub fn apply_dynamic_world_lights(bsp: &BspFile, scene: &mut RenderScene) -> usize {
    let Ok(lights) = bsp.world_lights() else {
        return 0;
    };
    if lights.is_empty() {
        for chunk in &mut scene.chunks {
            chunk.dynamic_lights = None;
        }
        return 0;
    }
    let min_light_value = if bsp.lighting_hdr().map(|l| !l.is_empty()).unwrap_or(false) {
        0.015
    } else {
        0.03
    };
    let mut assigned = 0usize;
    for chunk in &mut scene.chunks {
        let Some(origin) = chunk.lighting_origin else {
            chunk.dynamic_lights = None;
            continue;
        };
        let has_ambient = ambient_at(bsp, origin).is_some();
        let selected = select_dynamic_world_lights(&lights, origin, has_ambient, min_light_value);
        if selected.any_enabled() {
            chunk.dynamic_lights = Some(selected);
            assigned += 1;
        } else {
            chunk.dynamic_lights = None;
        }
    }
    assigned
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- synthetic BSP builder ----------

    fn put_i16(buf: &mut [u8], at: usize, v: i16) {
        buf[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put_i32(buf: &mut [u8], at: usize, v: i32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn put_f32(buf: &mut [u8], at: usize, v: f32) {
        buf[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }

    fn plane_record(normal: [f32; 3], dist: f32) -> Vec<u8> {
        let mut rec = vec![0u8; 20];
        for (i, v) in normal.iter().enumerate() {
            put_f32(&mut rec, i * 4, *v);
        }
        put_f32(&mut rec, 12, dist);
        rec
    }

    fn node_record(planenum: i32, children: [i32; 2]) -> Vec<u8> {
        let mut rec = vec![0u8; 32];
        put_i32(&mut rec, 0, planenum);
        put_i32(&mut rec, 4, children[0]);
        put_i32(&mut rec, 8, children[1]);
        rec
    }

    fn leaf_record_v1(mins: [i16; 3], maxs: [i16; 3]) -> Vec<u8> {
        let mut rec = vec![0u8; 32];
        put_i16(&mut rec, 8, mins[0]);
        put_i16(&mut rec, 10, mins[1]);
        put_i16(&mut rec, 12, mins[2]);
        put_i16(&mut rec, 14, maxs[0]);
        put_i16(&mut rec, 16, maxs[1]);
        put_i16(&mut rec, 18, maxs[2]);
        rec
    }

    fn leaf_record_v0(mins: [i16; 3], maxs: [i16; 3], cube: &[u8; 24]) -> Vec<u8> {
        let mut rec = leaf_record_v1(mins, maxs);
        rec.resize(56, 0);
        rec[LEAF_V0_CUBE_OFFSET..LEAF_V0_CUBE_OFFSET + 24].copy_from_slice(cube);
        rec
    }

    fn rgbe(r: u8, g: u8, b: u8, exp: i8) -> [u8; 4] {
        [r, g, b, exp as u8]
    }

    fn ambient_sample(faces: [[u8; 4]; 6], frac: [u8; 3]) -> Vec<u8> {
        let mut rec = Vec::with_capacity(AMBIENT_SAMPLE_SIZE);
        for face in faces {
            rec.extend_from_slice(&face);
        }
        rec.extend_from_slice(&frac);
        rec.push(0);
        assert_eq!(rec.len(), AMBIENT_SAMPLE_SIZE);
        rec
    }

    fn ambient_index(entries: &[(u16, u16)]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(entries.len() * AMBIENT_INDEX_SIZE);
        for &(count, first) in entries {
            bytes.extend_from_slice(&count.to_le_bytes());
            bytes.extend_from_slice(&first.to_le_bytes());
        }
        bytes
    }

    /// Assemble a BSP from `(lump_index, bytes, lump_version)`
    /// triples at 4-byte-aligned offsets (typed lump slices need
    /// alignment).
    fn make_bsp(version: i32, lumps: &[(usize, Vec<u8>, u32)]) -> Vec<u8> {
        let mut file = vec![0u8; asset_bsp::HEADER_SIZE];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&version.to_le_bytes());
        let mut offsets = Vec::new();
        let mut off = asset_bsp::HEADER_SIZE;
        for (_, bytes, _) in lumps {
            offsets.push(off);
            off += (bytes.len() + 3) & !3;
        }
        file.resize(off, 0);
        for (i, (idx, bytes, lump_version)) in lumps.iter().enumerate() {
            let base = 8 + idx * 16;
            put_i32(&mut file, base, offsets[i] as i32);
            put_i32(&mut file, base + 4, bytes.len() as i32);
            put_i32(&mut file, base + 8, *lump_version as i32);
            file[offsets[i]..offsets[i] + bytes.len()].copy_from_slice(bytes);
        }
        file
    }

    /// One split plane (x = 0): `children[0]` leads to leaf 0 for
    /// x >= 0, `children[1]` to leaf 1 for x < 0. Two leaves with
    /// the unit bbox reused by the interpolation test.
    fn tree_lumps(leaves: Vec<u8>, leaf_version: u32) -> Vec<(usize, Vec<u8>, u32)> {
        vec![
            (
                asset_bsp::LUMP_PLANES,
                plane_record([1.0, 0.0, 0.0], 0.0),
                0,
            ),
            (asset_bsp::LUMP_NODES, node_record(0, [-1, -2]), 0),
            (asset_bsp::LUMP_LEAVES, leaves, leaf_version),
        ]
    }

    fn two_leaves_v1() -> Vec<u8> {
        let mut leaves = leaf_record_v1([0, 0, 0], [1, 1, 1]);
        leaves.extend_from_slice(&leaf_record_v1([-100, -100, -100], [100, 100, 100]));
        leaves
    }

    /// Six faces at exponent −8: channel values are `byte/256`.
    fn sample_faces() -> [[u8; 4]; 6] {
        [
            rgbe(255, 0, 0, -8),     // +x: (255/256, 0, 0)
            rgbe(0, 255, 0, -8),     // −x: (0, 255/256, 0)
            rgbe(0, 0, 255, -8),     // +y: (0, 0, 255/256)
            rgbe(128, 128, 128, -8), // −y: (0.5, 0.5, 0.5)
            rgbe(255, 255, 255, -8), // +z: (255/256, 255/256, 255/256)
            rgbe(0, 0, 0, 0),        // −z: (0, 0, 0)
        ]
    }

    fn expected_sample_cube() -> AmbientCube {
        let k = 255.0f32 / 256.0;
        AmbientCube {
            faces: [
                [k, 0.0, 0.0],
                [0.0, k, 0.0],
                [0.0, 0.0, k],
                [0.5, 0.5, 0.5],
                [k, k, k],
                [0.0, 0.0, 0.0],
            ],
        }
    }

    /// v1 BSP: leaf 0 has `index0`/`samples` (LDR; HDR pair passed
    /// separately when non-empty), leaf 1 has no samples.
    fn make_v1_bsp(
        leaf0_index: (u16, u16),
        samples: Vec<u8>,
        hdr: Option<(Vec<u8>, Vec<u8>)>,
    ) -> Vec<u8> {
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps.push((
            LUMP_LEAF_AMBIENT_INDEX,
            ambient_index(&[leaf0_index, (0, 0)]),
            0,
        ));
        lumps.push((LUMP_LEAF_AMBIENT_LIGHTING, samples, 1));
        if let Some((hdr_index, hdr_samples)) = hdr {
            lumps.push((LUMP_LEAF_AMBIENT_INDEX_HDR, hdr_index, 0));
            lumps.push((LUMP_LEAF_AMBIENT_LIGHTING_HDR, hdr_samples, 1));
        }
        make_bsp(20, &lumps)
    }

    fn assert_cube_close(actual: AmbientCube, expected: AmbientCube) {
        for f in 0..6 {
            for c in 0..3 {
                assert!(
                    (actual.faces[f][c] - expected.faces[f][c]).abs() < 1e-6,
                    "face {f} channel {c}: {} != {}",
                    actual.faces[f][c],
                    expected.faces[f][c]
                );
            }
        }
    }

    // ---------- AmbientCube math ----------

    fn distinct_cube() -> AmbientCube {
        AmbientCube {
            faces: [
                [1.0, 0.0, 0.0], // +x
                [0.0, 1.0, 0.0], // −x
                [0.0, 0.0, 1.0], // +y
                [1.0, 1.0, 0.0], // −y
                [0.0, 1.0, 1.0], // +z
                [0.5, 0.5, 0.5], // −z
            ],
        }
    }

    #[test]
    fn average_and_directional_hand_math() {
        let cube = distinct_cube();
        // r: (1+0+0+1+0+0.5)/6, g: (0+1+0+1+1+0.5)/6, b: (0+0+1+0+1+0.5)/6
        let avg = [2.5 / 6.0, 3.5 / 6.0, 2.5 / 6.0];
        assert_eq!(cube.average(), avg);
        // Axis-aligned normals return the facing face exactly.
        assert_eq!(cube.directional([1.0, 0.0, 0.0]), cube.faces[0]);
        assert_eq!(cube.directional([-1.0, 0.0, 0.0]), cube.faces[1]);
        assert_eq!(cube.directional([0.0, 1.0, 0.0]), cube.faces[2]);
        assert_eq!(cube.directional([0.0, -1.0, 0.0]), cube.faces[3]);
        assert_eq!(cube.directional([0.0, 0.0, 1.0]), cube.faces[4]);
        assert_eq!(cube.directional([0.0, 0.0, -1.0]), cube.faces[5]);
        // Unnormalised axes are scale-invariant.
        assert_eq!(cube.directional([10.0, 0.0, 0.0]), cube.faces[0]);
        assert_eq!(cube.directional([0.5, 0.0, 0.0]), cube.faces[0]);
        assert_eq!(cube.directional([-3.0, 0.0, 0.0]), cube.faces[1]);
        // Diagonal: squared weights are equal (1/3 each), so the
        // blend is (+x + +y + +z)/3 = ([1,0,0]+[0,0,1]+[0,1,1])/3.
        assert_eq!(
            cube.directional([1.0, 1.0, 1.0]),
            [1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0]
        );
        // Scale invariance: [2,2,2] blends exactly like [1,1,1].
        assert_eq!(
            cube.directional([2.0, 2.0, 2.0]),
            cube.directional([1.0, 1.0, 1.0])
        );
        // Negative diagonal: (−x + −y + −z)/3
        // = ([0,1,0]+[1,1,0]+[0.5,0.5,0.5])/3 = [0.5, 2.5/3, 0.5/3].
        let neg_diag = cube.directional([-1.0, -1.0, -1.0]);
        let want_neg_diag = [0.5, 2.5 / 3.0, 0.5 / 3.0];
        for c in 0..3 {
            assert!(
                (neg_diag[c] - want_neg_diag[c]).abs() < 1e-6,
                "neg diagonal channel {c}: {} != {}",
                neg_diag[c],
                want_neg_diag[c]
            );
        }
        // Squared weighting (not linear): (−2, 1, 0) → squares
        // (4, 1, 0)/5 → 4/5·(−x face) + 1/5·(+y face)
        // = 4/5·[0,1,0] + 1/5·[0,0,1]. A linear |n| blend would
        // give 2/3 : 1/3 instead.
        assert_eq!(
            cube.directional([-2.0, 1.0, 0.0]),
            [0.0, 4.0 / 5.0, 1.0 / 5.0]
        );
        // Hand-computed (1, 2, 3): squares (1, 4, 9)/14 over the
        // +x/+y/+z faces → r = 1/14·1, g = 9/14·1,
        // b = 4/14·1 + 9/14·1 = 13/14.
        let weighted = cube.directional([1.0, 2.0, 3.0]);
        let want_weighted = [1.0 / 14.0, 9.0 / 14.0, 13.0 / 14.0];
        for c in 0..3 {
            assert!(
                (weighted[c] - want_weighted[c]).abs() < 1e-6,
                "weighted (1,2,3) channel {c}: {} != {}",
                weighted[c],
                want_weighted[c]
            );
        }
        // Extreme magnitudes stay scale-invariant (raw squares
        // would overflow/underflow f32): [1e20, 1e20, 0] blends
        // +x/+y evenly; [1e-25, 0, 0] is the +x face.
        assert_eq!(
            cube.directional([1e20, 1e20, 0.0]),
            [0.5, 0.0, 0.5],
            "huge equal components blend 1/2 : 1/2 of +x/+y faces"
        );
        assert_eq!(cube.directional([1e-25, 0.0, 0.0]), cube.faces[0]);
        // Zero / non-finite normals (in any component) fall back
        // to the average.
        assert_eq!(cube.directional([0.0, 0.0, 0.0]), avg);
        assert_eq!(cube.directional([f32::NAN, 0.0, 0.0]), avg);
        assert_eq!(cube.directional([0.0, f32::NAN, 0.0]), avg);
        assert_eq!(cube.directional([0.0, 0.0, f32::NAN]), avg);
        assert_eq!(cube.directional([f32::INFINITY, 0.0, 0.0]), avg);
        assert_eq!(cube.directional([0.0, 0.0, f32::NEG_INFINITY]), avg);
    }

    #[test]
    fn rgbe_decode_signed_exponent() {
        // Ambient scale: byte * 2^signed_exp (no /255; see module docs).
        assert_eq!(
            decode_rgb_exp32(&rgbe(255, 128, 64, -8)),
            [255.0 / 256.0, 0.5, 0.25]
        );
        // exp byte 255 sign-extends to −1 (not +255, not 255−128).
        assert_eq!(decode_rgb_exp32(&rgbe(128, 64, 32, -1)), [64.0, 32.0, 16.0]);
        assert_eq!(decode_rgb_exp32(&rgbe(0, 0, 0, 0)), [0.0; 3]);
        // Extreme positive exponent saturates finite instead of inf.
        let hot = decode_rgb_exp32(&rgbe(255, 255, 255, 127));
        assert!(hot.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    // ---------- synthetic BSP: leaf_at / ambient_at ----------

    #[test]
    fn synthetic_leaf_at_and_single_sample() {
        let sample = ambient_sample(sample_faces(), [128, 128, 128]);
        let bytes = make_v1_bsp((1, 0), sample, None);
        let bsp = BspFile::parse(&bytes).expect("synthetic bsp parses");
        assert_eq!(leaf_at(&bsp, [10.0, 0.0, 0.0]), Some(0));
        assert_eq!(leaf_at(&bsp, [-10.0, 0.0, 0.0]), Some(1));
        // Exactly on the plane goes to children[0].
        assert_eq!(leaf_at(&bsp, [0.0, 5.0, 5.0]), Some(0));
        // Leaf 1 has no samples; leaf 0 decodes exactly.
        assert_eq!(ambient_at(&bsp, [-10.0, 0.0, 0.0]), None);
        let cube = ambient_at(&bsp, [10.0, 0.0, 0.0]).expect("leaf 0 cube");
        assert_cube_close(cube, expected_sample_cube());
        // average of the decoded cube (hand sums over faces):
        // r: (255/256 + 0 + 0 + 0.5 + 255/256 + 0)/6, etc.
        let k = 255.0f32 / 256.0;
        let avg = cube.average();
        assert!((avg[0] - (2.0 * k + 0.5) / 6.0).abs() < 1e-6, "{avg:?}");
        assert!((avg[1] - (2.0 * k + 0.5) / 6.0).abs() < 1e-6, "{avg:?}");
        assert!((avg[2] - (2.0 * k + 0.5) / 6.0).abs() < 1e-6, "{avg:?}");
        // directional on the decoded cube: +x face verbatim.
        assert_eq!(cube.directional([1.0, 0.0, 0.0]), [k, 0.0, 0.0]);
    }

    #[test]
    fn synthetic_hdr_preferred_then_ldr_fallback() {
        let mut hdr_faces = sample_faces();
        hdr_faces[4] = rgbe(0, 0, 0, 0); // HDR +z black, LDR +z white-ish
        let hdr_sample = ambient_sample(hdr_faces, [0, 0, 0]);
        let ldr_sample = ambient_sample(sample_faces(), [0, 0, 0]);
        let bytes = make_v1_bsp(
            (1, 0),
            ldr_sample,
            Some((ambient_index(&[(1, 0), (0, 0)]), hdr_sample)),
        );
        let bsp = BspFile::parse(&bytes).expect("parses");
        let cube = ambient_at(&bsp, [10.0, 0.0, 0.0]).expect("hdr cube");
        assert_eq!(cube.faces[4], [0.0, 0.0, 0.0], "HDR pair wins");
        assert_eq!(cube.faces[0], [255.0 / 256.0, 0.0, 0.0]);
    }

    #[test]
    fn synthetic_two_sample_inverse_square() {
        // Leaf 0 bbox is the unit cube [0,1]^3. Sample A at frac
        // (0,0,0) → pos (0,0,0); sample B at (255,255,255) → (1,1,1).
        // Query at (0,0,0): weights 1/(0+1)=1 and 1/(3+1)=1/4, so the
        // blend is (4A + B)/5 per face/channel.
        let face_a = rgbe(255, 0, 0, -8);
        let face_b = rgbe(0, 255, 0, -8);
        let mut samples = ambient_sample([face_a; 6], [0, 0, 0]);
        samples.extend_from_slice(&ambient_sample([face_b; 6], [255, 255, 255]));
        let bytes = make_v1_bsp((2, 0), samples, None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        let cube = ambient_at(&bsp, [0.0, 0.0, 0.0]).expect("interpolated cube");
        let k = 255.0f32 / 256.0;
        for face in cube.faces {
            assert!((face[0] - 4.0 * k / 5.0).abs() < 1e-6, "{face:?}");
            assert!((face[1] - k / 5.0).abs() < 1e-6, "{face:?}");
            assert_eq!(face[2], 0.0);
        }
    }

    #[test]
    fn synthetic_v0_inline_cube() {
        let mut cube_bytes = [0u8; 24];
        for (i, face) in sample_faces().iter().enumerate() {
            cube_bytes[i * 4..i * 4 + 4].copy_from_slice(face);
        }
        let mut leaves = leaf_record_v0([0, 0, 0], [1, 1, 1], &cube_bytes);
        leaves.extend_from_slice(&leaf_record_v0(
            [-100, -100, -100],
            [100, 100, 100],
            &cube_bytes,
        ));
        let lumps = tree_lumps(leaves, 0);
        let bytes = make_bsp(19, &lumps);
        let bsp = BspFile::parse(&bytes).expect("v19 parses");
        assert_eq!(leaf_at(&bsp, [10.0, 0.0, 0.0]), Some(0));
        let cube = ambient_at(&bsp, [10.0, 0.0, 0.0]).expect("inline cube");
        assert_cube_close(cube, expected_sample_cube());
    }

    #[test]
    fn synthetic_map_lighting_owned_sampler_matches_bsp_queries() {
        let bytes = make_v1_bsp((1, 0), ambient_sample(sample_faces(), [0, 0, 0]), None);
        let lighting = MapLighting::from_bytes(&bytes).expect("map lighting parses");
        let sample = lighting.sample([10.0, 0.0, 0.0]);
        let cube = ambient_at(&BspFile::parse(&bytes).unwrap(), [10.0, 0.0, 0.0]);
        assert_eq!(sample.ambient, cube);
        assert_eq!(sample.dynamic_lights, None);
        assert_eq!(
            lighting.prop_tint_at([-10.0, 0.0, 0.0]),
            prop_tint(&BspFile::parse(&bytes).unwrap(), [-10.0, 0.0, 0.0])
        );
        let bsp = BspFile::parse(&bytes).unwrap();
        assert_eq!(dynamic_lights_at(&bsp, [10.0, 0.0, 0.0]), None);
        assert!(MapLighting::from_bytes(b"not a bsp").is_none());
    }

    #[test]
    fn synthetic_prop_tint_clamps() {
        let tint_for = |faces: [[u8; 4]; 6]| -> [f32; 3] {
            let bytes = make_v1_bsp((1, 0), ambient_sample(faces, [0, 0, 0]), None);
            let bsp = BspFile::parse(&bytes).expect("parses");
            prop_tint(&bsp, [10.0, 0.0, 0.0])
        };
        // Mid-range passes through: avg = (255/256, 128/256, 64/256).
        assert_eq!(
            tint_for([rgbe(255, 128, 64, -8); 6]),
            [255.0 / 256.0, 0.5, 0.25]
        );
        // Black ambient floors at PROP_TINT_MIN, never pure black.
        assert_eq!(tint_for([rgbe(0, 0, 0, 0); 6]), [PROP_TINT_MIN; 3]);
        // Over-bright ambient clamps to 1.0.
        assert_eq!(tint_for([rgbe(255, 255, 255, 2); 6]), [1.0; 3]);
        // No leaf at all → floor grey, no panic.
        let empty = make_bsp(20, &[]);
        let bsp = BspFile::parse(&empty).expect("parses");
        assert_eq!(prop_tint(&bsp, [0.0, 0.0, 0.0]), [PROP_TINT_MIN; 3]);
        // Non-finite origin → floor grey.
        let bytes = make_v1_bsp((1, 0), ambient_sample(sample_faces(), [0, 0, 0]), None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(prop_tint(&bsp, [f32::NAN, 0.0, 0.0]), [PROP_TINT_MIN; 3]);
    }

    #[test]
    fn malformed_inputs_return_none() {
        // Truncated index lump (2 of 4 bytes for leaf 0).
        let sample = ambient_sample(sample_faces(), [0, 0, 0]);
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps.push((LUMP_LEAF_AMBIENT_INDEX, vec![1, 0], 0));
        lumps.push((LUMP_LEAF_AMBIENT_LIGHTING, sample.clone(), 1));
        let bytes = make_bsp(20, &lumps);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(ambient_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Truncated sample record (10 of 28 bytes).
        let bytes = make_v1_bsp((1, 0), sample[..10].to_vec(), None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(ambient_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Index range past the sample lump.
        let bytes = make_v1_bsp((1, 5), sample, None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(ambient_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Count claims 2 samples, only 1 present.
        let bytes = make_v1_bsp((2, 0), ambient_sample(sample_faces(), [0, 0, 0]), None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(ambient_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Cyclic node tree (node 0 is its own child) terminates.
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps[1].1 = node_record(0, [0, 0]);
        let bytes = make_bsp(20, &lumps);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(leaf_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Node referencing a missing plane.
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps[1].1 = node_record(99, [-1, -2]);
        let bytes = make_bsp(20, &lumps);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(leaf_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Leaf child past the leaf lump.
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps[1].1 = node_record(0, [-9, -2]);
        let bytes = make_bsp(20, &lumps);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(leaf_at(&bsp, [10.0, 0.0, 0.0]), None);

        // Non-finite query point.
        let bytes = make_v1_bsp((1, 0), ambient_sample(sample_faces(), [0, 0, 0]), None);
        let bsp = BspFile::parse(&bytes).expect("parses");
        assert_eq!(leaf_at(&bsp, [f32::INFINITY, 0.0, 0.0]), None);
        assert_eq!(ambient_at(&bsp, [f32::NAN, 0.0, 0.0]), None);
    }

    // ---------- real HL2 content (HL2_DIR-gated) ----------

    fn load_map(name: &str) -> Option<Vec<u8>> {
        let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
        let maps = [
            root.join("hl2").join("maps"),
            root.join("maps"),
            root.clone(),
        ]
        .into_iter()
        .find(|cand| cand.join(name).is_file())?;
        let path = maps.join(name);
        let bytes = std::fs::read(&path).expect("read map");
        Some(bytes)
    }

    /// Spawn (info_player_start origin) per shipped map, and the
    /// resulting leaf / ambient prints. `expected_luminance_range`
    /// is not asserted here; callers compare interior vs exterior.
    fn check_spawn(name: &str, spawn: [f32; 3]) -> Option<f32> {
        let bytes = load_map(name)?;
        let bsp = BspFile::parse(&bytes).expect("map parses");
        let leaf = leaf_at(&bsp, spawn);
        assert!(leaf.is_some(), "{name}: leaf_at(spawn) must be Some");
        let cube = ambient_at(&bsp, spawn)
            .unwrap_or_else(|| panic!("{name}: ambient_at(spawn) must be Some"));
        let avg = cube.average();
        assert!(
            avg.iter().all(|v| v.is_finite() && *v > 0.0),
            "{name}: spawn ambient must be non-zero and finite, got {avg:?}"
        );
        let tint = prop_tint(&bsp, spawn);
        eprintln!(
            "{name}: spawn={spawn:?} leaf={leaf:?} avg={avg:?} tint={tint:?} faces={:?}",
            cube.faces
        );
        // Index/sample lump accounting: entries == leaves, and the
        // summed counts == sample record counts, for both pairs.
        let leaves = bsp.leaves().expect("leaves");
        for (index_lump, sample_lump, label) in [
            (
                LUMP_LEAF_AMBIENT_INDEX_HDR,
                LUMP_LEAF_AMBIENT_LIGHTING_HDR,
                "HDR",
            ),
            (LUMP_LEAF_AMBIENT_INDEX, LUMP_LEAF_AMBIENT_LIGHTING, "LDR"),
        ] {
            let index = bsp.lump_bytes(index_lump).expect("index lump");
            let samples = bsp.lump_bytes(sample_lump).expect("sample lump");
            assert_eq!(
                index.len(),
                leaves.len() * AMBIENT_INDEX_SIZE,
                "{name} {label}: one index entry per leaf"
            );
            assert_eq!(
                samples.len() % AMBIENT_SAMPLE_SIZE,
                0,
                "{name} {label}: sample lump is whole 28-byte records"
            );
            let total: usize = index
                .chunks_exact(AMBIENT_INDEX_SIZE)
                .map(|e| usize::from(u16::from_le_bytes([e[0], e[1]])))
                .sum();
            assert_eq!(
                total,
                samples.len() / AMBIENT_SAMPLE_SIZE,
                "{name} {label}: summed index counts must equal sample count"
            );
            eprintln!(
                "{name} {label}: leaves={} samples={total} index_bytes={} sample_bytes={}",
                leaves.len(),
                index.len(),
                samples.len()
            );
        }
        Some(avg[0] * 0.299 + avg[1] * 0.587 + avg[2] * 0.114)
    }

    #[test]
    fn hl2_spawn_ambient() {
        let train = check_spawn("d1_trainstation_01.bsp", [-4690.0, -1186.0, -27.0]);
        let coast = check_spawn("d2_coast_01.bsp", [-7771.2, -10095.8, 903.0]);
        if let (Some(interior), Some(exterior)) = (train, coast) {
            // trainstation spawn sits under cover in a dark
            // interior; coast spawn is open sky. Verified shipped
            // values (HDR, interpolated): ~0.014 vs ~0.195 luminance
            // on the byte·2^exp ambient scale.
            eprintln!("spawn luminance: trainstation={interior:.5} coast={exterior:.5}");
            assert!(
                exterior > interior * 4.0,
                "exterior spawn must be far brighter than the interior one \
                 ({exterior} vs {interior})"
            );
        } else {
            eprintln!("skipping: HL2_DIR unset or maps not found");
        }
    }

    // ---------- P6 dynamic world lights (noclip WorldLight.ts spec) ----------

    fn test_point_light(origin: [f32; 3], intensity: [f32; 3], radius: f32) -> DWorldLight {
        DWorldLight {
            origin,
            intensity,
            normal: [0.0, 0.0, 1.0],
            shadow_cast_offset: [0.0; 3],
            cluster: -1,
            light_type: asset_bsp::DWORLD_LIGHT_POINT,
            style: 0,
            stopdot: 0.0,
            stopdot2: 0.0,
            exponent: 0.0,
            radius,
            constant_attn: 0.0,
            linear_attn: 0.0,
            quadratic_attn: 1.0,
            flags: 0,
            texinfo: -1,
            owner: -1,
        }
    }

    fn worldlight_record(light: &DWorldLight) -> Vec<u8> {
        let mut rec = vec![0u8; 88];
        for (i, v) in light.origin.iter().enumerate() {
            put_f32(&mut rec, i * 4, *v);
        }
        for (i, v) in light.intensity.iter().enumerate() {
            put_f32(&mut rec, 12 + i * 4, *v);
        }
        for (i, v) in light.normal.iter().enumerate() {
            put_f32(&mut rec, 24 + i * 4, *v);
        }
        put_i32(&mut rec, 36, light.cluster);
        put_i32(&mut rec, 40, light.light_type);
        put_i32(&mut rec, 44, light.style);
        put_f32(&mut rec, 48, light.stopdot);
        put_f32(&mut rec, 52, light.stopdot2);
        put_f32(&mut rec, 56, light.exponent);
        put_f32(&mut rec, 60, light.radius);
        put_f32(&mut rec, 64, light.constant_attn);
        put_f32(&mut rec, 68, light.linear_attn);
        put_f32(&mut rec, 72, light.quadratic_attn);
        put_i32(&mut rec, 76, light.flags);
        put_i32(&mut rec, 80, light.texinfo);
        put_i32(&mut rec, 84, light.owner);
        rec
    }

    #[test]
    fn fixed_world_light_defaults_and_radius_derivation() {
        // Point light with all-zero attenuation defaults to quadratic 1,
        // exponent 0 -> 1, and derives a finite positive radius from the
        // intensity/min-light-value quadratic.
        let mut point = test_point_light([0.0; 3], [1.0, 1.0, 1.0], 0.0);
        point.exponent = 0.0;
        point.quadratic_attn = 0.0;
        let fixed = fixed_world_light(point, 0.015);
        assert_eq!(fixed.quadratic_attn, 1.0);
        assert_eq!(fixed.exponent, 1.0);
        assert!(
            fixed.radius.is_finite() && fixed.radius > 0.0,
            "{}",
            fixed.radius
        );
        let scalar = 3.0f32.sqrt();
        let expected = (scalar / 0.015).sqrt();
        assert!(
            (fixed.radius - expected).abs() < 1e-3,
            "{} vs {expected}",
            fixed.radius
        );

        // Linear-only radius derivation: (|I|/min - c) / l.
        let mut linear = test_point_light([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        linear.constant_attn = 1.0;
        linear.linear_attn = 0.1;
        linear.quadratic_attn = 0.0;
        let fixed = fixed_world_light(linear, 0.03);
        assert!(
            (fixed.radius - ((1.0 / 0.03 - 1.0) / 0.1)).abs() < 1e-3,
            "{}",
            fixed.radius
        );

        // Non-finite / negative derived radius falls back to 2000; spot
        // lights do not get the point exponent fixup.
        let mut weird = test_point_light([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        weird.constant_attn = 1.0;
        weird.linear_attn = -1.0;
        weird.quadratic_attn = 0.0;
        let fixed = fixed_world_light(weird, 0.03);
        assert!(fixed.radius.is_finite() && fixed.radius > 0.0);
        let mut spot = test_point_light([0.0; 3], [1.0, 0.0, 0.0], 0.0);
        spot.light_type = asset_bsp::DWORLD_LIGHT_SPOTLIGHT;
        spot.exponent = 0.0;
        let fixed = fixed_world_light(spot, 0.03);
        assert_eq!(fixed.exponent, 0.0, "only point lights get exponent 1");
    }

    #[test]
    fn select_dynamic_world_lights_orders_top_four_and_filters() {
        // Five equal point lights at x=1..5: sorted by 1/d^2 descending,
        // the farthest (x=5) is dropped from the top-4 cache.
        let lights: Vec<DWorldLight> = (1..=5)
            .map(|x| test_point_light([x as f32, 0.0, 0.0], [10.0, 0.0, 0.0], 1000.0))
            .collect();
        let selected = select_dynamic_world_lights(&lights, [0.0; 3], false, 0.015);
        assert!(selected.any_enabled());
        let positions: Vec<f32> = selected.lights.iter().map(|l| l.position[0]).collect();
        assert_eq!(
            positions,
            vec![1.0, 2.0, 3.0, 4.0],
            "nearest top-4 in order"
        );
        assert!(selected.lights.iter().all(|l| l.kind == 1.0));
        for (got, want) in selected.lights[0].color.iter().zip([10.0, 0.0, 0.0]) {
            assert!((got - want).abs() < 1e-5);
        }

        // InAmbientCube flags are skipped only when the leaf has ambient
        // samples; without ambient samples the flagged light competes.
        let mut flagged = lights.clone();
        flagged[1].flags = DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE;
        let flagged_positions = |has_ambient: bool| -> Vec<f32> {
            select_dynamic_world_lights(&flagged, [0.0; 3], has_ambient, 0.015)
                .lights
                .iter()
                .filter(|l| l.kind > 0.5)
                .map(|l| l.position[0])
                .collect()
        };
        assert_eq!(flagged_positions(true), vec![1.0, 3.0, 4.0, 5.0]);
        assert_eq!(flagged_positions(false), vec![1.0, 2.0, 3.0, 4.0]);

        // Radius cutoff, zero/negative intensity, sky-ambient, and
        // non-finite origins never enter the cache.
        let mut rejected = vec![
            test_point_light([1.0, 0.0, 0.0], [10.0, 0.0, 0.0], 0.5), // out of radius
            test_point_light([1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 1000.0), // zero luma
            test_point_light([1.0, 0.0, 0.0], [-1.0, -1.0, -1.0], 1000.0), // negative
            test_point_light([f32::NAN, 0.0, 0.0], [10.0, 0.0, 0.0], 1000.0),
        ];
        let mut sky_ambient = test_point_light([1.0, 0.0, 0.0], [10.0, 0.0, 0.0], 1000.0);
        sky_ambient.light_type = asset_bsp::DWORLD_LIGHT_SKY_AMBIENT;
        rejected.push(sky_ambient);
        let none = select_dynamic_world_lights(&rejected, [0.0; 3], false, 0.015);
        assert!(!none.any_enabled());
        assert!(none.lights.iter().all(|l| l.kind == 0.0));

        // Spot conversion keeps direction/cone/exponent and normalizes
        // the axis; sky converts to directional type 3; quake linear
        // falloff converts to point attenuation (0, linear, 0).
        let mut spot = test_point_light([3.0, 4.0, 5.0], [1.0, 0.5, 0.25], 1000.0);
        spot.light_type = asset_bsp::DWORLD_LIGHT_SPOTLIGHT;
        spot.normal = [0.0, 0.0, 2.0];
        spot.stopdot = 0.9;
        spot.stopdot2 = 0.4;
        spot.exponent = 4.0;
        let mut sky = test_point_light([0.0; 3], [2.0, 0.0, 0.0], 1000.0);
        sky.light_type = asset_bsp::DWORLD_LIGHT_SKY;
        sky.normal = [3.0, 0.0, 4.0];
        let mut quake = test_point_light([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1000.0);
        quake.light_type = asset_bsp::DWORLD_LIGHT_QUAKE;
        quake.linear_attn = 10.0;
        let selected = select_dynamic_world_lights(&[spot, sky, quake], [0.0; 3], false, 0.015);
        let by_kind = |kind: f32, position: [f32; 3]| -> DynamicLight {
            *selected
                .lights
                .iter()
                .find(|l| l.kind == kind && l.position == position)
                .expect("converted light present")
        };
        let converted_spot = by_kind(2.0, [3.0, 4.0, 5.0]);
        assert!((converted_spot.direction[2] - 1.0).abs() < 1e-6);
        assert!((converted_spot.stopdot - 0.9).abs() < 1e-6);
        assert!((converted_spot.stopdot2 - 0.4).abs() < 1e-6);
        assert!((converted_spot.exponent - 4.0).abs() < 1e-6);
        let converted_sky = by_kind(3.0, [0.0; 3]);
        assert!((converted_sky.direction[0] - 0.6).abs() < 1e-6);
        assert!((converted_sky.direction[2] - 0.8).abs() < 1e-6);
        let converted_quake = by_kind(1.0, [0.0; 3]);
        assert_eq!(converted_quake.attenuation, [0.0, 10.0, 0.0]);

        // Surface lights use the 1/max(1,d^2) selection falloff and
        // convert to an omni point with quadratic attenuation.
        let mut surface = test_point_light([2.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1000.0);
        surface.light_type = asset_bsp::DWORLD_LIGHT_SURFACE;
        let selected = select_dynamic_world_lights(&[surface], [0.0; 3], false, 0.015);
        assert_eq!(selected.lights[0].kind, 1.0);
        assert_eq!(selected.lights[0].attenuation, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn apply_dynamic_world_lights_assigns_prop_chunks_from_worldlight_lump() {
        // Tree: x >= 0 -> leaf 0 (has one ambient sample), x < 0 -> leaf 1
        // (no ambient samples). Two world lights: red flagged
        // InAmbientCube at (5,0,0) and blue at (0,0,0).
        let mut lumps = tree_lumps(two_leaves_v1(), 1);
        lumps.push((LUMP_LEAF_AMBIENT_INDEX, ambient_index(&[(1, 0), (0, 0)]), 0));
        lumps.push((
            LUMP_LEAF_AMBIENT_LIGHTING,
            ambient_sample(sample_faces(), [0, 0, 0]),
            1,
        ));
        let mut red = test_point_light([5.0, 0.0, 0.0], [10.0, 0.0, 0.0], 1000.0);
        red.flags = DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE;
        let blue = test_point_light([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], 1000.0);
        let mut worldlights = worldlight_record(&red);
        worldlights.extend_from_slice(&worldlight_record(&blue));
        lumps.push((asset_bsp::LUMP_WORLDLIGHTS, worldlights, 0));
        let bytes = make_bsp(20, &lumps);
        let bsp = BspFile::parse(&bytes).expect("synthetic worldlight bsp parses");
        assert_eq!(bsp.world_lights().expect("world lights").len(), 2);

        let make_chunk = |lighting_origin: Option<[f32; 3]>| engine_core::scene::MeshChunk {
            lighting_origin,
            ..Default::default()
        };
        let mut scene = RenderScene {
            chunks: vec![
                make_chunk(None),                    // world chunk (no dynamic lights)
                make_chunk(Some([10.0, 0.0, 0.0])),  // leaf 0, has ambient
                make_chunk(Some([-10.0, 0.0, 0.0])), // leaf 1, no ambient
            ],
            ..Default::default()
        };
        assert_eq!(apply_dynamic_world_lights(&bsp, &mut scene), 2);
        assert!(
            scene.chunks[0].dynamic_lights.is_none(),
            "world chunk stays lightmapped"
        );
        let prop_a = scene.chunks[1].dynamic_lights.expect("prop A lights");
        let enabled_a: Vec<DynamicLight> = prop_a
            .lights
            .iter()
            .copied()
            .filter(|l| l.kind > 0.5)
            .collect();
        assert_eq!(
            enabled_a.len(),
            1,
            "InAmbientCube red skipped for ambient leaf"
        );
        assert_eq!(enabled_a[0].color, [5.0, 0.0, 0.0], "only blue remains");

        let prop_b = scene.chunks[2].dynamic_lights.expect("prop B lights");
        let enabled_b: Vec<DynamicLight> = prop_b
            .lights
            .iter()
            .copied()
            .filter(|l| l.kind > 0.5)
            .collect();
        assert_eq!(
            enabled_b.len(),
            2,
            "leaf without ambient includes flagged light"
        );
        for (got, want) in enabled_b[0].color.iter().zip([5.0, 0.0, 0.0]) {
            assert!((got - want).abs() < 1e-5, "blue is stronger at (-10,0,0)");
        }
        for (got, want) in enabled_b[1].color.iter().zip([10.0, 0.0, 0.0]) {
            assert!((got - want).abs() < 1e-5);
        }

        // A map with no world-light records clears stale assignments and
        // returns 0.
        let empty_bytes = make_bsp(20, &tree_lumps(two_leaves_v1(), 1));
        let empty_bsp = BspFile::parse(&empty_bytes).expect("empty worldlight bsp parses");
        assert_eq!(apply_dynamic_world_lights(&empty_bsp, &mut scene), 0);
        assert!(scene.chunks.iter().all(|c| c.dynamic_lights.is_none()));
    }
}
