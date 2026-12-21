//! Real HL2 impact-decal texture loading (original Rust implementation).
//!
//! HL2's bullet impact decals are surface-material decal groups listed in
//! `scripts/decals_subrect.txt` (`Impact.Concrete` -> `decals/concrete/shot1..5`,
//! `EnergyBall.Impact` -> `decals/smscorch1..3`, generic scorch ->
//! `decals/scorch1..3`). Those are world decals; each material's VMT carries
//! the shader blend mode (`DecalModulate` vs `$translucent` alpha) and
//! `$decalscale`, and its `$basetexture` names a VTF with straight alpha.
//!
//! This module resolves those shipped VMT/VTF assets through [`AssetDb`],
//! decodes them to RGBA8, packs the unique tiles into one padded RGBA8 atlas
//! (with a half-texel UV inset to avoid bilinear bleeding between tiles),
//! and preserves each variant's world-space size (`vtf size * $decalscale`)
//! and blend mode for the runtime impact-decal pass.

use std::collections::{HashMap, HashSet};

use asset_vmt::{ShaderKind, VmtMaterial};
use engine_assets::{AssetDb, texture_data_from_vtf};
use engine_core::scene::{ImpactDecalAtlas, ImpactDecalBlend, ImpactDecalKind, TextureData};

/// Source default `$decalscale` when a decal VMT omits the key (e.g.
/// `Decals/smscorch1`, `Decals/scorch1`).
const DEFAULT_DECAL_SCALE: f32 = 0.25;
const ATLAS_WIDTH: u32 = 512;
const ATLAS_PAD: u32 = 2;

/// Shipped material variants selected for each runtime decal kind.
///
/// Bullet-style weapons (pistol/SMG/shotgun/crossbow) use HL2's
/// `Impact.Concrete` `decals/concrete/shot1..5` group; AR2 energy hits use
/// `EnergyBall.Impact` (`decals/smscorch1..3`); explosion scorch uses
/// `decals/scorch1..3`. `scripts/decals_subrect.txt` maps these groups the
/// same way for world surfaces.
fn material_names(kind: ImpactDecalKind) -> &'static [&'static str] {
    match kind {
        ImpactDecalKind::Bullet | ImpactDecalKind::Shotgun | ImpactDecalKind::Crossbow => &[
            "decals/concrete/shot1",
            "decals/concrete/shot2",
            "decals/concrete/shot3",
            "decals/concrete/shot4",
            "decals/concrete/shot5",
        ],
        ImpactDecalKind::Energy => &["decals/smscorch1", "decals/smscorch2", "decals/smscorch3"],
        ImpactDecalKind::Scorch => &["decals/scorch1", "decals/scorch2", "decals/scorch3"],
    }
}

struct DecalTile {
    texture: TextureData,
    blend: ImpactDecalBlend,
    world_size: [f32; 2],
    source: String,
}

fn vmt_bool(mat: &VmtMaterial, key: &str) -> bool {
    mat.get_str(key)
        .map(|v| {
            let v = v.trim().to_ascii_lowercase();
            !(v.is_empty() || v == "0" || v == "false")
        })
        .unwrap_or(false)
}

fn load_tile(db: &AssetDb, material_name: &str) -> Option<DecalTile> {
    let source = format!("materials/{material_name}.vmt");
    let mat = db.material(material_name).ok().flatten()?;
    let base = mat.texture_path("$basetexture")?;
    let image = db.texture(&base).ok().flatten()?;
    let texture = texture_data_from_vtf(&base, &image);
    if texture.width == 0
        || texture.height == 0
        || texture.rgba8.len() != (texture.width as usize * texture.height as usize * 4)
    {
        return None;
    }
    let blend = match mat.shader_kind() {
        ShaderKind::DecalModulate | ShaderKind::Modulate => ImpactDecalBlend::Modulate,
        _ if vmt_bool(&mat, "$translucent") => ImpactDecalBlend::Alpha,
        _ => ImpactDecalBlend::Alpha,
    };
    let scale = mat
        .get_str("$decalscale")
        .and_then(|raw| raw.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_DECAL_SCALE);
    let world_size = [texture.width as f32 * scale, texture.height as f32 * scale];
    Some(DecalTile {
        texture,
        blend,
        world_size,
        source,
    })
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash
}

fn resolve_cached<'a>(
    db: &AssetDb,
    cache: &'a mut HashMap<String, Option<DecalTile>>,
    name: &str,
) -> Option<&'a DecalTile> {
    if !cache.contains_key(name) {
        let loaded = load_tile(db, name);
        cache.insert(name.to_string(), loaded);
    }
    cache.get(name).and_then(|entry| entry.as_ref())
}

/// Load the shipped HL2 decal VMTs/VTFs and pack them into one RGBA8 atlas.
/// Returns `None` when no decal material could be resolved (content-less /
/// `--no-textures` runs keep the renderer's procedural fallback).
pub fn load_real_decal_atlas(db: &AssetDb) -> Option<ImpactDecalAtlas> {
    let mut tile_cache: HashMap<String, Option<DecalTile>> = HashMap::new();

    // Resolve all kind/variant material names first (deduping atlas tiles by
    // material while preserving the first-seen deterministic order).
    let mut kinds_materials: [Vec<String>; ImpactDecalKind::COUNT] = Default::default();
    let mut unique_names: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for kind in [
        ImpactDecalKind::Bullet,
        ImpactDecalKind::Shotgun,
        ImpactDecalKind::Crossbow,
        ImpactDecalKind::Energy,
        ImpactDecalKind::Scorch,
    ] {
        for &name in material_names(kind) {
            if resolve_cached(db, &mut tile_cache, name).is_none() {
                continue;
            }
            kinds_materials[kind.index()].push(name.to_string());
            if seen.insert(name.to_string()) {
                unique_names.push(name.to_string());
            }
        }
    }
    if unique_names.is_empty() {
        return None;
    }

    // Deterministic shelf packing with 2px transparent/zero padding. Zero
    // padding is visually neutral for both alpha (transparent) and modulate
    // (with the half-texel UV inset the padding is never sampled at full
    // alpha and fades to the neutral 0.5 multiplier when mixed).
    let mut positions: HashMap<String, [u32; 4]> = HashMap::new();
    let mut cursor_x = ATLAS_PAD;
    let mut cursor_y = ATLAS_PAD;
    let mut row_height = 0u32;
    for name in &unique_names {
        let tile = resolve_cached(db, &mut tile_cache, name)?;
        let (w, h) = (tile.texture.width, tile.texture.height);
        if cursor_x + w + ATLAS_PAD > ATLAS_WIDTH {
            cursor_x = ATLAS_PAD;
            cursor_y += row_height + ATLAS_PAD;
            row_height = 0;
        }
        positions.insert(name.clone(), [cursor_x, cursor_y, w, h]);
        cursor_x += w + ATLAS_PAD;
        row_height = row_height.max(h);
    }
    let atlas_height = (cursor_y + row_height + ATLAS_PAD)
        .next_power_of_two()
        .max(64);
    let mut pixels = vec![0u8; (ATLAS_WIDTH as usize) * (atlas_height as usize) * 4];
    let mut revision = 0xcbf2_9ce4_8422_2325u64;
    for name in &unique_names {
        let tile = resolve_cached(db, &mut tile_cache, name)?;
        let [x, y, w, h] = *positions.get(name)?;
        let src_row = (w * 4) as usize;
        for row in 0..h as usize {
            let src = &tile.texture.rgba8[row * src_row..(row + 1) * src_row];
            let dst_off = ((y as usize + row) * ATLAS_WIDTH as usize + x as usize) * 4;
            pixels[dst_off..dst_off + src_row].copy_from_slice(src);
        }
        revision = fnv1a_update(revision, name.as_bytes());
        revision = fnv1a_update(revision, &tile.texture.rgba8);
    }

    let mut atlas = ImpactDecalAtlas {
        texture: TextureData {
            name: format!(
                "materials/_impact_decal_atlas_{}tiles.vtf",
                unique_names.len()
            ),
            width: ATLAS_WIDTH,
            height: atlas_height,
            rgba8: pixels,
            mips: Vec::new(),
        },
        uv_rects: Default::default(),
        world_sizes: Default::default(),
        blends: Default::default(),
        sources: Default::default(),
        revision,
    };

    for kind in [
        ImpactDecalKind::Bullet,
        ImpactDecalKind::Shotgun,
        ImpactDecalKind::Crossbow,
        ImpactDecalKind::Energy,
        ImpactDecalKind::Scorch,
    ] {
        let kind_index = kind.index();
        for name in &kinds_materials[kind_index] {
            let tile = resolve_cached(db, &mut tile_cache, name)?;
            let [x, y, w, h] = *positions.get(name)?;
            // Half-texel inset prevents linear filtering from bleeding into
            // the zero-filled padding (or adjacent atlas tiles).
            let u0 = (x as f32 + 0.5) / ATLAS_WIDTH as f32;
            let v0 = (y as f32 + 0.5) / atlas_height as f32;
            let u1 = ((x + w) as f32 - 0.5) / ATLAS_WIDTH as f32;
            let v1 = ((y + h) as f32 - 0.5) / atlas_height as f32;
            atlas.uv_rects[kind_index].push([u0, v0, u1, v1]);
            atlas.world_sizes[kind_index].push(tile.world_size);
            atlas.blends[kind_index].push(tile.blend);
            atlas.sources[kind_index].push(tile.source.clone());
        }
    }
    let has_any = (0..ImpactDecalKind::COUNT).any(|i| !atlas.uv_rects[i].is_empty());
    has_any.then_some(atlas)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn material_groups_follow_hl2_decal_subrect_conventions() {
        assert_eq!(
            material_names(ImpactDecalKind::Bullet),
            &[
                "decals/concrete/shot1",
                "decals/concrete/shot2",
                "decals/concrete/shot3",
                "decals/concrete/shot4",
                "decals/concrete/shot5",
            ]
        );
        assert_eq!(
            material_names(ImpactDecalKind::Energy),
            &["decals/smscorch1", "decals/smscorch2", "decals/smscorch3"]
        );
        assert_eq!(
            material_names(ImpactDecalKind::Scorch),
            &["decals/scorch1", "decals/scorch2", "decals/scorch3"]
        );
    }
}
