//! Asset layer: mount a content root, resolve material/texture names through
//! VPK search paths, and cache decoded results. No GPU types, no `wgpu`.
//!
//! M2 scope: `materials/<name>.vmt` -> `VmtMaterial`; `$basetexture` ->
//! `materials/<tex>.vtf` -> decoded `VtfImage`; map bytes.
//!
//! # Mounts and precedence (one place: this module)
//!
//! `AssetDb::open(content_root)` takes the HL2 install root (the directory
//! containing `hl2/`, `platform/`, … — `$env:HL2_DIR`) and mounts the base
//! Half-Life 2 game only, in this ascending-priority order ([`BASE_MOUNTS`]):
//!
//! ```text
//! hl2  <  platform
//! ```
//!
//! Campaign directories (`episodic`, `ep2`, `lostcoast`) are *not* mounted
//! for base HL2 maps: each has its own `gameinfo.txt` and overrides assets
//! such as `materials/detail/detailsprites.vtf` (Lost Coast ships a
//! 1024x1024 sunflower/reed atlas where base HL2 ships a 512x512 grass-tuft
//! atlas, so mounting `lostcoast` globally samples the wrong atlas for
//! every `d2_coast_*` map's `prpd` UV rects). Use
//! [`AssetDb::open_for_game`] to mount base + one campaign directory (it
//! takes priority over base), or [`AssetDb::open_for_map`] to pick the
//! campaign from a map's `<content>/<game>/maps/...` path. [`MOUNT_ORDER`]
//! lists every supported directory in ascending priority order:
//!
//! ```text
//! hl2  <  platform  <  episodic  <  ep2  <  lostcoast
//! ```
//!
//! Only directories that exist under the root become mounts; missing ones
//! are skipped. Lookup searches mounts in reverse (highest priority
//! first), so for the same normalized path a later mount's copy wins over
//! an earlier mount's. In this 20th-anniversary install `episodic/` and
//! `ep2/` contain only `save/` loose files.
//!
//! Within one mount the precedence follows the shipped
//! `hl2/gameinfo.txt` first-hit-wins search order (verified against the
//! file; see `docs/FORMATS.md` §8.3):
//!
//! 1. The mount's `*_dir.vpk` files are searched before loose files;
//!    loose files are the fallback. E.g. in `hl2`: `hl2_lv` ->
//!    `hl2_sound_vo_english` -> `hl2_pak` -> `hl2_textures` ->
//!    `hl2_sound_misc` -> `hl2_misc` -> loose `hl2\`; in `platform`:
//!    `platform_misc` -> loose `platform\`.
//! 2. Among the mount's VPKs, earlier in that `gameinfo.txt` order wins.
//!    Here that is descending order of the ascending ranks in
//!    `vpk_priority` (`hl2_misc` lowest … `hl2_lv`/`platform_misc`
//!    highest), with a suffix-based fallback for other packs
//!    (`*_textures` > `*_misc`, `*_pak` above both).
//!
//! (Precedence lives in exactly one place — here; see R-16 in
//! `docs/RISKS.md`.)
//!
//! BSP-embedded PAKFILEs (lump 40) are out of scope for this layer; the
//! caller resolves map-local content. `hl2/custom/*` user mounts from
//! `gameinfo.txt` are not mounted.
//!
//! If none of the known mount directories exist under the root (e.g. the
//! caller passed a game directory such as `.../hl2` directly), the root
//! itself is used as the single mount.
//!
//! # Path normalization
//!
//! All lookups are normalized: lowercased, `\` -> `/`, empty and `.`
//! segments dropped (which strips leading slashes). Paths with a `..`
//! segment or no segments normalize to `None` and are treated as absent
//! (`Ok(None)` for the `Option` APIs, [`AssetError::NotFound`] for
//! [`AssetDb::read`] / [`AssetDb::map_bytes`]) — never a panic.
//! `material()`/`texture()` additionally accept names with or without the
//! `materials/` prefix and the `.vmt`/`.vtf` extension; `map_bytes()`
//! accepts names with or without the `maps/` prefix and `.bsp`.
//!
//! The loose-file index is built by walking each mount at `open()` time,
//! mapping normalized relative paths to on-disk paths, so lookups are
//! case-insensitive even on case-sensitive filesystems. Files created
//! after `open()` are not seen.
//!
//! # Caching
//!
//! Decoded VMTs, decoded VTFs and converted `TextureData` are cached in
//! `Mutex<HashMap<_, Option<_>>>` maps keyed by normalized path (the
//! canonical `materials/<name>.vmt` / `.vtf` path; `TextureData` is keyed
//! by its normalized texture path, so materials sharing a `$basetexture`
//! share the entry). Negative results (`None`) are cached too — content
//! does not change after `open()`. `AssetDb` is `Send + Sync` and may be
//! shared across threads; cache locks are never held while decoding or
//! resolving `Patch` includes. Cached values are cloned out on return
//! (the `Option<VtfImage>`/`TextureData` APIs return owned values), so a
//! cache hit on a large texture still copies its pixels — an accepted M2
//! simplification.
//!
//! # HDR -> RGBA8 conversion (`texture_data`)
//!
//! `texture_data()` resolves material -> `$basetexture` ->
//! `materials/<tex>.vtf`, decodes the mip chain and returns [`TextureData`]:
//!
//! - Legacy `width`/`height`/`rgba8` fields hold mip 0 as RGBA8: `Rgba8`
//!   mips are used as-is; `Rgba32F` mips (e.g. `RGBA16161616F` half floats)
//!   are clamped to `[0.0, 1.0]` and scaled by 255 for compatibility.
//! - `TextureData::mips` holds linear `f32` texels preserved unclamped for
//!   HDR textures, so the renderer uploads exact HDR values and trilinear mip
//!   filtering. LDR `texture_data()` stays lean (renderer generates mips);
//!   `texture_data_with_mips_from_vtf()` materializes explicit decoded LDR
//!   mip chains.
//! - `animated_sprite_atlas()` flattens multi-frame VTF frames into a
//!   horizontal atlas with per-frame UV rects for sprite playback.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use asset_vmt::VmtMaterial;
use asset_vtf::{MipData, VtfImage};
use engine_core::scene::{TextureData, TextureLevel};
use thiserror::Error;

mod color_correction;
mod cubemap;
mod eye;
mod material_fx;
mod sky;
mod sprite;
mod water;

pub use color_correction::{
    COLOR_CORRECTION_LUT_ENTRIES, COLOR_CORRECTION_LUT_SIZE, COLOR_CORRECTION_RAW_LEN,
    ColorCorrectionError, decode_color_correction_lut,
};
pub use cubemap::{PakEntry, PakFile};
pub use eye::{EyeMaterialTextures, eye_material_textures, material_base_texture};
pub use material_fx::{
    AnimatedTexture, AnimatedTextureProxy, BumpSettings, DetailSettings, EnvmapSettings,
    PhongSettings, ProxySettings, RefractSettings, SelfIllumSettings, animated_texture_settings,
    bump_settings, detail_settings, envmap_settings, is_half_lambert, is_tree_sway, is_unlit,
    is_unlit_two_texture, is_vertex_lit, parse_vmt_floats, phong_settings, proxy_settings,
    refract_settings, self_illum_settings, unlit_texture2,
};
pub use sky::{
    SKY_HDR_COMPRESSED_SCALE, SkyFaceSettings, decode_hdr_compressed_sky, load_sky_face_texture,
    sky_face_settings, sky_face_texture_data, tint_ldr_sky_to_hdr,
};
pub use sprite::{SpriteFrame, SpriteSheet, parse_spr};
pub use water::{WaterSettings, water_settings};

#[derive(Debug, Error)]
pub enum AssetError {
    #[error("content root not found: {0}")]
    NoContent(PathBuf),
    #[error("vpk error: {0}")]
    Vpk(#[from] asset_vpk::VpkError),
    #[error("vmt error: {0}")]
    Vmt(#[from] asset_vmt::VmtError),
    #[error("vtf error: {0}")]
    Vtf(#[from] asset_vtf::VtfError),
    #[error("pakfile error: {0}")]
    Pak(String),
    #[error("color correction error: {0}")]
    ColorCorrection(#[from] ColorCorrectionError),
    #[error("asset not found: {0}")]
    NotFound(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Base Half-Life 2 mount directories under the content root, in
/// ascending priority order: a later entry overrides earlier entries for
/// the same normalized path. Campaign directories are never part of the
/// base set (see the crate docs).
pub const BASE_MOUNTS: [&str; 2] = ["hl2", "platform"];

/// Every supported content-root game directory in ascending priority
/// order. [`AssetDb::open`] mounts [`BASE_MOUNTS`] only;
/// [`AssetDb::open_for_game`] adds one campaign directory on top.
pub const MOUNT_ORDER: [&str; 5] = ["hl2", "platform", "episodic", "ep2", "lostcoast"];

/// One mounted game directory: loose-file index plus every `*_dir.vpk` in
/// the directory, in ascending VPK priority (see `vpk_priority`).
#[derive(Debug)]
struct Mount {
    /// Normalized relative path -> on-disk path, built at open time.
    loose: HashMap<String, PathBuf>,
    /// Ascending priority order (last wins within the mount).
    vpks: Vec<asset_vpk::VpkArchive>,
}

impl Mount {
    fn open(root: PathBuf) -> Result<Self, AssetError> {
        let loose = index_loose_files(&root);
        let mut vpk_paths: Vec<PathBuf> = Vec::new();
        if let Ok(entries) = fs::read_dir(&root) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else { continue };
                if name.to_ascii_lowercase().ends_with("_dir.vpk")
                    && entry.file_type().is_ok_and(|t| t.is_file())
                {
                    vpk_paths.push(entry.path());
                }
            }
        }
        // Ascending priority; lookup iterates in reverse.
        vpk_paths.sort_by_key(|path| {
            path.file_name()
                .and_then(|n| n.to_str())
                .map(vpk_priority)
                .unwrap_or((0, String::new()))
        });
        let mut vpks = Vec::with_capacity(vpk_paths.len());
        for path in vpk_paths {
            vpks.push(asset_vpk::VpkArchive::open(&path)?);
        }
        Ok(Mount { loose, vpks })
    }
}

/// Walk a mount directory, mapping normalized (`/`-joined, lowercased)
/// relative paths to on-disk paths. Unreadable directories and symlinks
/// are skipped (no cycles); the walk never errors.
fn index_loose_files(root: &Path) -> HashMap<String, PathBuf> {
    let mut index = HashMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            if file_type.is_dir() {
                stack.push(path);
            } else if file_type.is_file() {
                let Ok(relative) = path.strip_prefix(root) else {
                    continue;
                };
                let mut parts: Vec<String> = Vec::new();
                for component in relative.components() {
                    if let Component::Normal(os) = component {
                        parts.push(os.to_string_lossy().to_lowercase());
                    }
                }
                if !parts.is_empty() {
                    index.insert(parts.join("/"), path);
                }
            }
        }
    }
    index
}

/// Ascending VPK priority within a mount (higher wins; lookup reverses).
/// Mirrors reverse `gameinfo.txt` search order for shipped HL2 packs;
/// unknown packs fall back to suffix rules, then name order.
/// The key is `(rank, stem)` so equal ranks sort deterministically.
fn vpk_priority(file_name: &str) -> (u32, String) {
    let lower = file_name.to_ascii_lowercase();
    let stem = lower
        .strip_suffix("_dir.vpk")
        .or_else(|| lower.strip_suffix(".vpk"))
        .unwrap_or(&lower);
    let rank = match stem {
        "hl2_misc" => 10,
        "hl2_sound_misc" => 11,
        "hl2_textures" => 12,
        "hl2_pak" => 13,
        "hl2_sound_vo_english" => 14,
        "hl2_lv" => 15,
        "platform_misc" => 16,
        _ if stem.ends_with("_pak") => 13,
        _ if stem.ends_with("_textures") => 12,
        _ if stem.ends_with("_sound_misc") => 11,
        _ if stem.ends_with("_misc") => 10,
        _ => 5,
    };
    (rank, stem.to_string())
}

/// Lowercase, `/`-separated normalization: backslashes become slashes,
/// empty and `.` segments (incl. leading slashes) are dropped. Returns
/// `None` for paths with a `..` segment or no segments at all.
fn normalize_path(raw: &str) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    for segment in raw.replace('\\', "/").split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return None;
        }
        parts.push(segment.to_lowercase());
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("/"))
    }
}

/// Campaign directory owning `map_path`, for [`AssetDb::open_for_map`]:
/// checks the path relative to `content_root` first (so
/// `<root>/lostcoast/maps/x.bsp` yields `lostcoast`), then falls back to the
/// directory immediately above the last `maps` component. Base `hl2` maps
/// and unrecognised paths return `"hl2"`.
fn game_dir_for_map(content_root: &Path, map_path: &Path) -> &'static str {
    let is_campaign = |segment: &str| -> Option<&'static str> {
        MOUNT_ORDER
            .iter()
            .copied()
            .find(|dir| *dir != "hl2" && *dir != "platform" && *dir == segment)
    };
    let components: Vec<String> = match map_path.strip_prefix(content_root) {
        Ok(relative) => relative
            .components()
            .filter_map(|component| match component {
                Component::Normal(os) => Some(os.to_string_lossy().to_ascii_lowercase()),
                _ => None,
            })
            .collect(),
        Err(_) => map_path
            .components()
            .filter_map(|component| match component {
                Component::Normal(os) => Some(os.to_string_lossy().to_ascii_lowercase()),
                _ => None,
            })
            .collect(),
    };
    if let Some(first) = components.first().and_then(|dir| is_campaign(dir)) {
        return first;
    }
    if let Some(pos) = components.iter().rposition(|segment| segment == "maps")
        && pos > 0
        && let Some(campaign) = is_campaign(&components[pos - 1])
    {
        return campaign;
    }
    "hl2"
}

/// Normalize a material/texture/map name to its canonical asset path:
/// `<prefix><name>.<ext>`, accepting the name with or without the
/// `prefix` and `.<ext>`, in any case, with `\` or `/` separators.
/// Returns `None` for empty/`..`-containing names.
fn normalize_asset_name(name: &str, prefix: &str, ext: &str) -> Option<String> {
    let lowered = name.trim().replace('\\', "/").to_lowercase();
    let mut stripped = lowered.as_str();
    loop {
        if let Some(rest) = stripped.strip_prefix('/') {
            stripped = rest;
        } else if let Some(rest) = stripped.strip_prefix("./") {
            stripped = rest;
        } else {
            break;
        }
    }
    let stripped = stripped.strip_prefix(prefix).unwrap_or(stripped);
    let mut segments: Vec<&str> = Vec::new();
    for segment in stripped.split('/') {
        if segment.is_empty() || segment == "." {
            continue;
        }
        if segment == ".." {
            return None;
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        return None;
    }
    let joined = segments.join("/");
    let suffix = format!(".{ext}");
    let stem = joined.strip_suffix(&suffix).unwrap_or(&joined);
    if stem.is_empty() {
        return None;
    }
    Some(format!("{prefix}{stem}.{ext}"))
}

/// `foo/bar`, `materials/foo/bar`, `materials\foo\bar.vmt` ->
/// `materials/foo/bar.vmt`.
fn material_path(name: &str) -> Option<String> {
    normalize_asset_name(name, "materials/", "vmt")
}

/// `foo/bar`, `materials/foo/bar.vtf` -> `materials/foo/bar.vtf`.
fn texture_asset_path(path: &str) -> Option<String> {
    normalize_asset_name(path, "materials/", "vtf")
}

/// `d1_trainstation_01`, `maps/d1_trainstation_01.bsp` ->
/// `maps/d1_trainstation_01.bsp`.
fn map_asset_path(map: &str) -> Option<String> {
    normalize_asset_name(map, "maps/", "bsp")
}

/// Whether `name` is a synthetic cubemap-probe TEXDATA name of the form
/// `maps/<map>/<base>_<x>_<y>_<z>` (e.g.
/// `maps/d1_trainstation_01/brick/brickwall034d_-6656_-1536_448`, one per
/// cubemap sample position; see `docs/FORMATS.md` §12). Such names have
/// no shipped `.vmt` of their own — the base material is `<base>` — so
/// the world/app layer should resolve `<base>` instead of looking the
/// synthetic name up. Matching is case-insensitive and accepts `\` or
/// `/` separators, like other name handling in this crate.
pub fn is_synthetic_cubemap_name(name: &str) -> bool {
    let Some(normalized) = normalize_path(name) else {
        return false;
    };
    let Some(rest) = normalized.strip_prefix("maps/") else {
        return false;
    };
    // maps/<map>/<base>_<x>_<y>_<z>: a map segment, then a tail carrying
    // the base material name plus an _<i32>_<i32>_<i32> coordinate suffix.
    let Some((_, tail)) = rest.split_once('/') else {
        return false;
    };
    let Some((head, z)) = tail.rsplit_once('_') else {
        return false;
    };
    if z.parse::<i32>().is_err() {
        return false;
    }
    let Some((head, y)) = head.rsplit_once('_') else {
        return false;
    };
    if y.parse::<i32>().is_err() {
        return false;
    }
    let Some((base, x)) = head.rsplit_once('_') else {
        return false;
    };
    !base.is_empty() && x.parse::<i32>().is_ok()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// HDR (linear f32) -> RGBA8: clamp each channel to `[0, 1]` and round
/// `v * 255` (NaN -> 0). No tonemapping/gamma; see crate docs.
fn linear_rgba32f_to_rgba8(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .map(|&v| {
            let clamped = if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
            (clamped * 255.0).round() as u8
        })
        .collect()
}

/// Decode a [`TextureData`] from a decoded VTF image with explicit mip
/// chains in [`TextureData::mips`]: LDR level 0 payload is left empty to
/// avoid duplicating `rgba8`, deeper LDR mips carry their decoded bytes,
/// and HDR textures preserve every linear f32 mip level (including level
/// 0). Legacy fields stay mip-0 RGBA8 clamped for compatibility.
pub fn texture_data_with_mips_from_vtf(texture_path: &str, image: &VtfImage) -> TextureData {
    let name = texture_path.to_string();
    let mips: Vec<TextureLevel> = image
        .mips
        .iter()
        .enumerate()
        .map(|(level, mip)| match &mip.data {
            MipData::Rgba8(bytes) => TextureLevel::rgba8(
                mip.width,
                mip.height,
                if level == 0 {
                    Vec::new()
                } else {
                    bytes.clone()
                },
            ),
            MipData::Rgba32F(values) => {
                TextureLevel::rgba32f(mip.width, mip.height, values.clone())
            }
        })
        .collect();
    let Some(mip) = image.mips.first() else {
        return TextureData {
            name,
            width: image.width,
            height: image.height,
            rgba8: Vec::new(),
            mips: Vec::new(),
        };
    };
    let rgba8 = match &mip.data {
        MipData::Rgba8(bytes) => bytes.clone(),
        MipData::Rgba32F(values) => linear_rgba32f_to_rgba8(values),
    };
    TextureData {
        name,
        width: mip.width,
        height: mip.height,
        rgba8,
        mips,
    }
}

/// Decode a [`TextureData`] from a decoded VTF image for upload.
///
/// LDR textures stay lean (`mips` empty, legacy mip-0 RGBA8) so the
/// renderer generates the mip chain on upload without duplicating every
/// decoded mip in memory. HDR textures carry their linear f32 mip chain in
/// [`TextureData::mips`] so values above 1.0 survive the upload; use
/// [`texture_data_with_mips_from_vtf`] to materialize explicit LDR mips too.
pub fn texture_data_from_vtf(texture_path: &str, image: &VtfImage) -> TextureData {
    let hdr = image
        .mips
        .first()
        .is_some_and(|mip| matches!(mip.data, MipData::Rgba32F(_)));
    if hdr {
        return texture_data_with_mips_from_vtf(texture_path, image);
    }
    let name = texture_path.to_string();
    let Some(mip) = image.mips.first() else {
        return TextureData {
            name,
            width: image.width,
            height: image.height,
            rgba8: Vec::new(),
            mips: Vec::new(),
        };
    };
    let rgba8 = match &mip.data {
        MipData::Rgba8(bytes) => bytes.clone(),
        MipData::Rgba32F(values) => linear_rgba32f_to_rgba8(values),
    };
    TextureData {
        name,
        width: mip.width,
        height: mip.height,
        rgba8,
        mips: Vec::new(),
    }
}

/// Mip 0 of a decoded VTF as a [`TextureData`] named `texture_path`.
fn vtf_to_texture_data(texture_path: &str, image: &VtfImage) -> TextureData {
    texture_data_from_vtf(texture_path, image)
}

/// Build an animated horizontal atlas [`TextureData`] from a multi-frame
/// VTF (all decoded frames in `image.frame_mips`), plus the per-frame UV
/// transforms `[scale_u, scale_v, bias_u, bias_v]` for sprite playback.
/// `None` when the VTF has no multi-frame mips.
pub fn animated_sprite_atlas(
    texture_path: &str,
    image: &VtfImage,
) -> Option<(TextureData, Vec<[f32; 4]>)> {
    if image.frame_mips.len() <= 1 {
        return None;
    }
    let mut frames = Vec::with_capacity(image.frame_mips.len());
    for chain in &image.frame_mips {
        let mip = chain.first()?;
        let rgba8 = match &mip.data {
            MipData::Rgba8(bytes) => bytes.clone(),
            MipData::Rgba32F(values) => linear_rgba32f_to_rgba8(values),
        };
        frames.push(SpriteFrame {
            width: mip.width,
            height: mip.height,
            rgba8,
        });
    }
    sprite::build_frame_atlas(texture_path, &frames)
}

/// Mounted content: loose files + VPK packs in Source precedence order.
/// See the crate docs for the exact mount/VPK ordering rules.
#[derive(Debug)]
pub struct AssetDb {
    /// Ascending mount priority (base [`BASE_MOUNTS`] plus at most one
    /// campaign directory, see [`MOUNT_ORDER`]); lookup reverses.
    mounts: Vec<Mount>,
    /// Decoded materials by normalized `materials/<name>.vmt` path.
    material_cache: Mutex<HashMap<String, Option<VmtMaterial>>>,
    /// Decoded textures by normalized `materials/<name>.vtf` path.
    texture_cache: Mutex<HashMap<String, Option<VtfImage>>>,
    /// Decoded textures with every animation frame materialized, keyed
    /// like `texture_cache` (populated on demand by `texture_all_frames`).
    animated_texture_cache: Mutex<HashMap<String, Option<VtfImage>>>,
    /// Converted textures by normalized `materials/<name>.vtf` path.
    texture_data_cache: Mutex<HashMap<String, Option<TextureData>>>,
}

impl AssetDb {
    /// Open the base Half-Life 2 game under `content_root` (e.g.
    /// `.../common/Half-Life 2`): mounts [`BASE_MOUNTS`] (`hl2` <
    /// `platform`) only, matching base `hl2/gameinfo.txt`. Campaign
    /// overrides are not visible here; use [`AssetDb::open_for_game`] or
    /// [`AssetDb::open_for_map`] for campaign content.
    ///
    /// Errors with [`AssetError::NoContent`] when `content_root` is not an
    /// existing directory. A corrupt `*_dir.vpk` in a mount fails the open
    /// with [`AssetError::Vpk`].
    pub fn open(content_root: impl AsRef<Path>) -> Result<Self, AssetError> {
        Self::open_mounts(content_root.as_ref(), &BASE_MOUNTS)
    }

    /// Open base HL2 plus one campaign directory (`episodic`, `ep2` or
    /// `lostcoast`) layered on top with highest priority. An unknown or
    /// base game name (`hl2`, empty) mounts the base game only. Missing
    /// directories are skipped.
    pub fn open_for_game(content_root: impl AsRef<Path>, game: &str) -> Result<Self, AssetError> {
        let game = normalize_path(game).unwrap_or_default();
        let mut names: Vec<&str> = BASE_MOUNTS.to_vec();
        if let Some(&campaign) = MOUNT_ORDER
            .iter()
            .find(|&&dir| dir != "hl2" && dir != "platform" && dir == game)
        {
            names.push(campaign);
        }
        Self::open_mounts(content_root.as_ref(), &names)
    }

    /// Open base HL2 plus the campaign directory owning `map_path` (a
    /// path under `<content>/<game>/maps/...`, e.g. `lostcoast/maps/
    /// d2_lostcoast.bsp`). Paths outside a known campaign directory (base
    /// `hl2` maps, custom paths) open the base game only. The decision uses
    /// the map path only; if the content root itself was passed as a game
    /// directory (no `hl2/`/campaign subdirectories), the single-root
    /// fallback applies.
    pub fn open_for_map(
        content_root: impl AsRef<Path>,
        map_path: impl AsRef<Path>,
    ) -> Result<Self, AssetError> {
        let game = game_dir_for_map(content_root.as_ref(), map_path.as_ref());
        Self::open_for_game(content_root, game)
    }

    fn open_mounts(root: &Path, names: &[&str]) -> Result<Self, AssetError> {
        if !root.is_dir() {
            return Err(AssetError::NoContent(root.to_path_buf()));
        }
        let mut mount_roots: Vec<PathBuf> = names
            .iter()
            .map(|dir| root.join(dir))
            .filter(|path| path.is_dir())
            .collect();
        if mount_roots.is_empty() {
            // Caller passed a game directory directly (e.g. `.../hl2`).
            mount_roots.push(root.to_path_buf());
        }
        let mut mounts = Vec::with_capacity(mount_roots.len());
        for mount_root in mount_roots {
            mounts.push(Mount::open(mount_root)?);
        }
        Ok(AssetDb {
            mounts,
            material_cache: Mutex::new(HashMap::new()),
            texture_cache: Mutex::new(HashMap::new()),
            animated_texture_cache: Mutex::new(HashMap::new()),
            texture_data_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Read a raw asset by normalized path (e.g. `materials/foo.vmt`).
    ///
    /// The query is normalized (case-insensitive, `\` accepted, leading
    /// `/` ignored). Errors with [`AssetError::NotFound`] when no mount
    /// contains the path.
    pub fn read(&self, path: &str) -> Result<Vec<u8>, AssetError> {
        match self.read_optional(path)? {
            Some(bytes) => Ok(bytes),
            None => Err(AssetError::NotFound(path.to_string())),
        }
    }

    /// Raw lookup shared by all APIs: normalize, then search mounts from
    /// highest to lowest priority. Within a mount, VPKs (highest rank
    /// first, per `gameinfo.txt`) are searched before loose files, which
    /// are the fallback — see the crate docs.
    /// `Ok(None)` when absent everywhere (including invalid/`..` paths);
    /// IO/VPK errors from a present-but-unreadable asset propagate.
    fn read_optional(&self, path: &str) -> Result<Option<Vec<u8>>, AssetError> {
        let Some(normalized) = normalize_path(path) else {
            return Ok(None);
        };
        for mount in self.mounts.iter().rev() {
            for vpk in mount.vpks.iter().rev() {
                if let Some(entry) = vpk.find(&normalized) {
                    return Ok(Some(vpk.read(entry)?));
                }
            }
            if let Some(disk_path) = mount.loose.get(&normalized) {
                return Ok(Some(fs::read(disk_path)?));
            }
        }
        Ok(None)
    }

    /// Parse `materials/<name>.vmt`; `None` if absent.
    ///
    /// `name` may be `foo/bar`, `materials/foo/bar`, with or without
    /// `.vmt`, any case, `/` or `\` separators. `Patch` materials are
    /// resolved through this database (includes are relative to
    /// `materials/`, per `asset-vmt`).
    pub fn material(&self, name: &str) -> Result<Option<VmtMaterial>, AssetError> {
        let Some(path) = material_path(name) else {
            return Ok(None);
        };
        if let Some(cached) = lock(&self.material_cache).get(&path) {
            return Ok(cached.clone());
        }
        let parsed = match self.read_optional(&path)? {
            None => None,
            Some(bytes) => {
                let text = String::from_utf8_lossy(&bytes);
                // The resolver reads through this db (normalized lookups,
                // any candidate form asset-vmt offers). Read failures are
                // treated as "not found" for that candidate.
                let material = VmtMaterial::parse_with_resolver(&text, |candidate| {
                    self.read_optional(candidate)
                        .ok()
                        .flatten()
                        .map(|b| String::from_utf8_lossy(&b).into_owned())
                })?;
                Some(material)
            }
        };
        lock(&self.material_cache).insert(path, parsed.clone());
        Ok(parsed)
    }

    /// Decode `materials/<path>.vtf`; `None` if absent.
    ///
    /// `path` may be `foo/bar`, `materials/foo/bar`, with or without
    /// `.vtf`, any case, `/` or `\` separators.
    pub fn texture(&self, path: &str) -> Result<Option<VtfImage>, AssetError> {
        let Some(normalized) = texture_asset_path(path) else {
            return Ok(None);
        };
        if let Some(cached) = lock(&self.texture_cache).get(&normalized) {
            return Ok(cached.clone());
        }
        let decoded = match self.read_optional(&normalized)? {
            None => None,
            Some(bytes) => Some(asset_vtf::decode(&bytes)?),
        };
        lock(&self.texture_cache).insert(normalized, decoded.clone());
        Ok(decoded)
    }

    /// Decode `materials/<path>.vtf` with every animation frame
    /// materialized in [`VtfImage::frame_mips`] (for sprite playback).
    /// Frame-0-only callers should keep using [`Self::texture`].
    pub fn texture_all_frames(&self, path: &str) -> Result<Option<VtfImage>, AssetError> {
        let Some(normalized) = texture_asset_path(path) else {
            return Ok(None);
        };
        if let Some(cached) = lock(&self.animated_texture_cache).get(&normalized) {
            return Ok(cached.clone());
        }
        let decoded = match self.read_optional(&normalized)? {
            None => None,
            Some(bytes) => Some(asset_vtf::decode_all_frames(&bytes)?),
        };
        lock(&self.animated_texture_cache).insert(normalized, decoded.clone());
        Ok(decoded)
    }

    /// Resolve a material to its base texture as upload-ready RGBA8:
    /// material -> `$basetexture` -> VTF mip 0 -> [`TextureData`].
    /// Returns `Ok(None)` when the material, its `$basetexture`, or the
    /// texture itself is absent. HDR f32 mips are clamped/rounded to
    /// 8-bit (no tonemapping yet); see the crate docs.
    pub fn texture_data(&self, material_name: &str) -> Result<Option<TextureData>, AssetError> {
        let Some(material) = self.material(material_name)? else {
            return Ok(None);
        };
        let Some(texture_path) = material.texture_path("$basetexture") else {
            return Ok(None);
        };
        if let Some(cached) = lock(&self.texture_data_cache).get(&texture_path) {
            return Ok(cached.clone());
        }
        let converted = self
            .texture(&texture_path)?
            .map(|image| vtf_to_texture_data(&texture_path, &image));
        lock(&self.texture_data_cache).insert(texture_path, converted.clone());
        Ok(converted)
    }

    /// Read `maps/<name>.bsp`. `map` may be a bare name
    /// (`d1_trainstation_01`), with `.bsp`, and/or with the `maps/`
    /// prefix, in any case. Errors with [`AssetError::NotFound`] when no
    /// mount contains the map.
    pub fn map_bytes(&self, map: &str) -> Result<Vec<u8>, AssetError> {
        let Some(path) = map_asset_path(map) else {
            return Err(AssetError::NotFound(map.to_string()));
        };
        match self.read_optional(&path)? {
            Some(bytes) => Ok(bytes),
            None => Err(AssetError::NotFound(path)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Self-cleaning temporary directory (no extra dev-dependency).
    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let unique = format!(
                "engine-assets-test-{name}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            );
            let path = std::env::temp_dir().join(unique);
            fs::create_dir_all(&path).expect("create temp dir");
            TempDir { path }
        }

        fn join(&self, name: &str) -> PathBuf {
            self.path.join(name)
        }

        /// Write `bytes` to `<root>/<rel>` (`/`-separated), creating parents.
        fn write(&self, rel: &str, bytes: &[u8]) -> PathBuf {
            let path = self
                .path
                .join(rel.replace('/', std::path::MAIN_SEPARATOR_STR));
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create parent dirs");
            }
            fs::write(&path, bytes).expect("write fixture file");
            path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn push_cstr(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(text.as_bytes());
        out.push(0);
    }

    /// Write a minimal VPK v1 `_dir.vpk` whose entries are preload-only
    /// (whole payload inline in the tree; no chunk files). Each entry
    /// gets its own ext/dir group, as in `asset-vpk`'s test builder.
    fn write_preload_vpk(dir: &Path, file_name: &str, entries: &[(&str, &[u8])]) {
        let mut tree: Vec<u8> = Vec::new();
        for &(path, content) in entries {
            assert!(
                content.len() <= u16::MAX as usize,
                "preload-only test entries must fit a u16 length"
            );
            let (dir_part, file_part) = match path.rsplit_once('/') {
                Some((d, f)) => (d, f),
                None => (" ", path),
            };
            let (stem, ext) = file_part
                .rsplit_once('.')
                .expect("test VPK paths carry an extension");
            push_cstr(&mut tree, ext);
            push_cstr(&mut tree, dir_part);
            push_cstr(&mut tree, stem);
            tree.extend_from_slice(&0u32.to_le_bytes()); // crc (unverified)
            tree.extend_from_slice(&(content.len() as u16).to_le_bytes());
            tree.extend_from_slice(&asset_vpk::CHUNK_TERMINATOR.to_le_bytes());
            tree.extend_from_slice(content);
            push_cstr(&mut tree, ""); // end of filenames
            push_cstr(&mut tree, ""); // end of directories
        }
        push_cstr(&mut tree, ""); // end of extensions

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&asset_vpk::VPK_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes()); // version 1
        bytes.extend_from_slice(&(tree.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&tree);
        fs::write(dir.join(file_name), bytes).expect("write test vpk");
    }

    fn put_u16(buf: &mut Vec<u8>, offset: usize, value: u16) {
        if buf.len() < offset + 2 {
            buf.resize(offset + 2, 0);
        }
        buf[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn put_u32(buf: &mut Vec<u8>, offset: usize, value: u32) {
        if buf.len() < offset + 4 {
            buf.resize(offset + 4, 0);
        }
        buf[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Minimal VTF 7.2 file (80-byte header, no low-res image) the
    /// `asset-vtf` decoder accepts: legacy sequential layout.
    fn build_vtf(width: u16, height: u16, format_id: u32, image_data: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; 80];
        buf[0..4].copy_from_slice(b"VTF\0");
        put_u32(&mut buf, 4, 7);
        put_u32(&mut buf, 8, 2);
        put_u32(&mut buf, 12, 80); // headerSize
        put_u16(&mut buf, 16, width);
        put_u16(&mut buf, 18, height);
        put_u32(&mut buf, 20, 0); // flags
        put_u16(&mut buf, 24, 1); // frames
        put_u32(&mut buf, 48, 1.0f32.to_bits()); // bumpScale
        put_u32(&mut buf, 52, format_id);
        buf[56] = 1; // mip count
        put_u32(&mut buf, 57, u32::MAX); // low-res format = -1
        put_u16(&mut buf, 63, 1); // depth (shipped offset for >= 7.2)
        buf.extend_from_slice(image_data);
        buf
    }

    /// BGR888 (format 3) VTF from raw BGR triples.
    fn build_bgr888_vtf(width: u16, height: u16, bgr: &[u8]) -> Vec<u8> {
        build_vtf(width, height, 3, bgr)
    }

    #[test]
    fn normalization_table() {
        // Generic paths.
        assert_eq!(
            normalize_path("Materials\\Foo\\Bar.VMT").as_deref(),
            Some("materials/foo/bar.vmt")
        );
        assert_eq!(
            normalize_path("/materials//foo/./bar.vmt").as_deref(),
            Some("materials/foo/bar.vmt")
        );
        assert_eq!(normalize_path("../evil"), None);
        assert_eq!(normalize_path("materials/../../evil"), None);
        assert_eq!(normalize_path(""), None);
        assert_eq!(normalize_path("/"), None);

        // Material names: prefix/extension/case/backslash variants.
        for name in [
            "brick/brickfloor001a",
            "materials/brick/brickfloor001a",
            "materials/brick/brickfloor001a.vmt",
            "BRICK/BrickFloor001A.VMT",
            "Materials\\Brick\\BrickFloor001a",
            "/materials/brick/brickfloor001a.vmt",
        ] {
            assert_eq!(
                material_path(name).as_deref(),
                Some("materials/brick/brickfloor001a.vmt"),
                "material name {name:?}"
            );
        }
        assert_eq!(material_path(""), None);
        assert_eq!(material_path("../outside"), None);
        assert_eq!(material_path("materials/"), None);

        // Texture names.
        for path in [
            "concrete/wall001a",
            "materials/concrete/wall001a.vtf",
            "Concrete\\Wall001A",
        ] {
            assert_eq!(
                texture_asset_path(path).as_deref(),
                Some("materials/concrete/wall001a.vtf"),
                "texture path {path:?}"
            );
        }

        // Map names.
        for map in [
            "d1_trainstation_01",
            "d1_trainstation_01.bsp",
            "maps/d1_trainstation_01",
            "MAPS\\D1_Trainstation_01.BSP",
        ] {
            assert_eq!(
                map_asset_path(map).as_deref(),
                Some("maps/d1_trainstation_01.bsp"),
                "map name {map:?}"
            );
        }
        assert_eq!(map_asset_path(""), None);
    }

    #[test]
    fn db_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<AssetDb>();
    }

    #[test]
    fn mount_precedence_later_mount_wins() {
        // Base open mounts hl2 < platform only; ep2 is a campaign mount
        // selected explicitly via open_for_game / open_for_map.
        let tmp = TempDir::new("mounts");
        tmp.write("hl2/materials/shared.txt", b"from-hl2");
        tmp.write("platform/materials/shared.txt", b"from-platform");
        tmp.write("ep2/materials/shared.txt", b"from-ep2");
        let db = AssetDb::open(&tmp.path).expect("open mounts");
        assert_eq!(
            db.read("materials/shared.txt").expect("read shared"),
            b"from-platform",
            "base open mounts hl2 + platform, never campaign overrides"
        );
        let ep2 = AssetDb::open_for_game(&tmp.path, "ep2").expect("open ep2 mounts");
        assert_eq!(
            ep2.read("materials/shared.txt").expect("read shared ep2"),
            b"from-ep2",
            "explicit campaign game adds its directory on top"
        );
        // Lookup normalization: case, backslashes, leading slash.
        assert_eq!(
            ep2.read("/Materials\\SHARED.TXT").expect("read normalized"),
            b"from-ep2"
        );

        // Without ep2, platform overrides hl2.
        let tmp2 = TempDir::new("mounts2");
        tmp2.write("hl2/materials/shared.txt", b"from-hl2");
        tmp2.write("platform/materials/shared.txt", b"from-platform");
        let db2 = AssetDb::open(&tmp2.path).expect("open mounts2");
        assert_eq!(
            db2.read("materials/shared.txt").expect("read shared2"),
            b"from-platform",
            "later mount (platform) overrides hl2"
        );
    }

    #[test]
    fn campaign_mounts_only_apply_to_their_game_or_map() {
        let tmp = TempDir::new("campaign-mounts");
        tmp.write("hl2/materials/shared.txt", b"from-hl2");
        tmp.write("platform/materials/shared.txt", b"from-platform");
        tmp.write("lostcoast/materials/shared.txt", b"from-lostcoast");
        tmp.write("ep2/materials/shared.txt", b"from-ep2");

        // Base HL2 open must not see Lost Coast's overrides (e.g. the
        // 1024x1024 sunflower detail-sprite atlas).
        let base = AssetDb::open(&tmp.path).expect("open base");
        assert_eq!(
            base.read("materials/shared.txt").expect("read base"),
            b"from-platform"
        );
        let hl2 = AssetDb::open_for_game(&tmp.path, "hl2").expect("open hl2");
        assert_eq!(
            hl2.read("materials/shared.txt").expect("read hl2"),
            b"from-platform"
        );
        let lostcoast = AssetDb::open_for_game(&tmp.path, "lostcoast").expect("open lostcoast");
        assert_eq!(
            lostcoast.read("materials/shared.txt").expect("read lc"),
            b"from-lostcoast"
        );

        let root = tmp.path.clone();
        let lc_map = root.join("lostcoast/maps/d2_lostcoast.bsp");
        let lc_db = AssetDb::open_for_map(&root, &lc_map).expect("open lostcoast map");
        assert_eq!(
            lc_db.read("materials/shared.txt").expect("read lc map"),
            b"from-lostcoast"
        );
        let coast_map = root.join("hl2/maps/d2_coast_01.bsp");
        let coast_db = AssetDb::open_for_map(&root, &coast_map).expect("open hl2 map");
        assert_eq!(
            coast_db
                .read("materials/shared.txt")
                .expect("read coast map"),
            b"from-platform",
            "base HL2 map must not inherit Lost Coast's atlas override"
        );
        let outside_map = root.join("custom/elsewhere.bsp");
        let outside_db = AssetDb::open_for_map(&root, &outside_map).expect("open custom map");
        assert_eq!(
            outside_db
                .read("materials/shared.txt")
                .expect("read custom"),
            b"from-platform"
        );
    }

    #[test]
    fn vpk_beats_loose_within_a_mount() {
        // Per hl2/gameinfo.txt (docs/FORMATS.md §8.3): within a mount,
        // VPKs are searched before loose files; loose is the fallback.
        //
        // Two mounts, each with a loose duel.txt and a VPK duel.txt: the
        // later mount (platform) wins overall, and its VPK copy wins
        // within that mount. A loose-only file in the earlier mount
        // still resolves (loose fallback after both mounts' VPKs miss).
        let tmp = TempDir::new("vpkloose");
        tmp.write("hl2/materials/duel.txt", b"hl2-loose");
        tmp.write("hl2/materials/only_loose.txt", b"hl2-loose-only");
        write_preload_vpk(
            &tmp.join("hl2"),
            "sample_dir.vpk",
            &[("materials/duel.txt", b"hl2-vpk")],
        );
        tmp.write("platform/materials/duel.txt", b"platform-loose");
        write_preload_vpk(
            &tmp.join("platform"),
            "platform_misc_dir.vpk",
            &[("materials/duel.txt", b"platform-vpk")],
        );
        let db = AssetDb::open(&tmp.path).expect("open two-mount duel");
        assert_eq!(
            db.read("materials/duel.txt").expect("read duel"),
            b"platform-vpk",
            "later mount wins, and its VPK beats its loose copy"
        );
        assert_eq!(
            db.read("materials/only_loose.txt")
                .expect("read loose only"),
            b"hl2-loose-only",
            "loose-only file still resolves as the fallback"
        );

        // Single mount: VPK copy beats the loose copy directly.
        let tmp2 = TempDir::new("vpkloose2");
        tmp2.write("hl2/materials/duel.txt", b"from-loose");
        tmp2.write("hl2/materials/loose_only.txt", b"loose-only-body");
        write_preload_vpk(
            &tmp2.join("hl2"),
            "sample_dir.vpk",
            &[
                ("materials/duel.txt", b"from-vpk"),
                ("materials/vpk_only.txt", b"vpk-only-body"),
            ],
        );
        let db2 = AssetDb::open(&tmp2.path).expect("open single-mount duel");
        assert_eq!(
            db2.read("materials/duel.txt").expect("read duel2"),
            b"from-vpk",
            "VPK beats loose within a mount (gameinfo.txt order)"
        );
        assert_eq!(
            db2.read("materials/loose_only.txt")
                .expect("read loose only2"),
            b"loose-only-body",
            "file only in loose still resolves"
        );
        assert_eq!(
            db2.read("materials/vpk_only.txt").expect("read vpk only2"),
            b"vpk-only-body",
            "VPK-only path still resolves"
        );
    }

    #[test]
    fn synthetic_cubemap_name_detection() {
        for name in [
            "maps/d1_trainstation_01/brick/brickwall034d_-6656_-1536_448",
            "MAPS/D1_Trainstation_01/Brick/Brickwall034d_-6656_-1536_448",
            "maps\\d1_trainstation_01\\vehicle\\metaltrain001a_-5104_-2056_36",
            "maps/d1_canals_01/concrete/concretefloor039a_0_0_0",
        ] {
            assert!(is_synthetic_cubemap_name(name), "synthetic: {name}");
        }
        for name in [
            "brick/brickwall034d",
            "materials/brick/brickwall034d.vmt",
            "maps/d1_trainstation_01/brick/brickwall034d",
            "maps/d1_trainstation_01/brick/brickwall034d_-6656_-1536",
            "maps/d1_trainstation_01",
            "maps/d1_trainstation_01/brick/wall_1_2_x",
            "",
        ] {
            assert!(!is_synthetic_cubemap_name(name), "not synthetic: {name}");
        }
    }

    #[test]
    fn material_and_texture_data_synthetic() {
        let tmp = TempDir::new("synthetic");
        // BGR pixels (B,G,R): red-ish, green-ish, blue-ish, white.
        let bgr: [u8; 12] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        tmp.write("hl2/materials/test/tex.vtf", &build_bgr888_vtf(2, 2, &bgr));
        tmp.write(
            "hl2/materials/test/mat.vmt",
            b"\"LightmappedGeneric\"\n{\n\
              \"$basetexture\" \"test/tex\"\n\
              \"$surfaceprop\" \"concrete\"\n\
             }\n",
        );
        tmp.write(
            "hl2/materials/test/nobase.vmt",
            b"\"UnlitGeneric\" { \"$surfaceprop\" \"metal\" }\n",
        );
        let db = AssetDb::open(&tmp.path).expect("open synthetic");

        // Material accepted in bare and fully-qualified forms.
        for name in ["test/mat", "materials/test/mat.vmt"] {
            let material = db
                .material(name)
                .expect("material lookup")
                .unwrap_or_else(|| panic!("material {name:?} resolves"));
            assert_eq!(material.base_texture(), Some("test/tex"), "{name}");
        }

        // Texture accepted in bare and fully-qualified forms.
        for path in ["test/tex", "materials/test/tex.vtf"] {
            let image = db
                .texture(path)
                .expect("texture lookup")
                .unwrap_or_else(|| panic!("texture {path:?} resolves"));
            assert_eq!((image.width, image.height), (2, 2), "{path}");
        }

        // texture_data: mip 0 BGR888 -> RGBA8.
        let data = db
            .texture_data("test/mat")
            .expect("texture_data lookup")
            .expect("texture_data resolves");
        assert_eq!(data.name, "materials/test/tex.vtf");
        assert_eq!((data.width, data.height), (2, 2));
        assert_eq!(
            data.rgba8,
            vec![
                30, 20, 10, 255, //
                60, 50, 40, 255, //
                90, 80, 70, 255, //
                120, 110, 100, 255,
            ]
        );

        // Material without $basetexture -> Ok(None), no panic.
        assert!(
            db.texture_data("test/nobase")
                .expect("nobase lookup")
                .is_none()
        );
    }

    #[test]
    fn hdr_float_mip_clamps_to_rgba8() {
        let tmp = TempDir::new("hdr");
        // RGBA16161616F (format 24), 1x1: (2.0, 0.5, -0.5, 1.0) as halves
        // 0x4000, 0x3800, 0xB800, 0x3C00.
        let mut image_data: Vec<u8> = Vec::new();
        for half in [0x4000u16, 0x3800, 0xB800, 0x3C00] {
            image_data.extend_from_slice(&half.to_le_bytes());
        }
        tmp.write(
            "hl2/materials/hdr/tex.vtf",
            &build_vtf(1, 1, 24, &image_data),
        );
        tmp.write(
            "hl2/materials/hdr/mat.vmt",
            b"\"LightmappedGeneric\" { \"$basetexture\" \"hdr/tex\" }\n",
        );
        let db = AssetDb::open(&tmp.path).expect("open hdr");
        let data = db
            .texture_data("hdr/mat")
            .expect("texture_data lookup")
            .expect("texture_data resolves");
        // Legacy RGBA8 path clamps to [0,1], round(v*255):
        // 2.0->255, 0.5->128, -0.5->0, 1.0->255.
        assert_eq!(data.rgba8, vec![255, 128, 0, 255]);
        // HDR preservation: mips carry the unclamped linear f32 texels.
        assert_eq!(data.mips.len(), 1);
        assert_eq!(
            data.mips[0].data,
            engine_core::scene::TextureLevelData::Rgba32F(vec![2.0, 0.5, -0.5, 1.0])
        );
        assert_eq!((data.mips[0].width, data.mips[0].height), (1, 1));
    }

    #[test]
    fn multi_frame_vtf_builds_animated_sprite_atlas() {
        let tmp = TempDir::new("vtf-anim");
        let mut bytes = build_vtf(1, 1, 3, &[10, 20, 30, 40, 50, 60]);
        // Frame count = 2 (u16 at offset 24).
        bytes[24..26].copy_from_slice(&2u16.to_le_bytes());
        tmp.write("hl2/materials/test/anim.vtf", &bytes);
        tmp.write(
            "hl2/materials/test/anim.vmt",
            b"\"Sprite\" { \"$basetexture\" \"test/anim\" }\n",
        );
        tmp.write(
            "hl2/materials/test/still.vtf",
            &build_bgr888_vtf(1, 1, &[1, 2, 3]),
        );
        let db = AssetDb::open(&tmp.path).expect("open anim");
        let image = db
            .texture_all_frames("test/anim")
            .expect("texture")
            .expect("image");
        assert_eq!(image.frame_count, 2);
        assert_eq!(image.frame_mips.len(), 2);
        // Plain texture() queries stay frame-0 only.
        let lean = db.texture("test/anim").unwrap().unwrap();
        assert!(lean.frame_mips.is_empty());
        let (atlas, rects) =
            animated_sprite_atlas("materials/test/anim.vtf", &image).expect("animated atlas");
        assert_eq!((atlas.width, atlas.height), (2, 1));
        assert_eq!(rects.len(), 2);
        assert_eq!(rects[0], [0.5, 1.0, 0.0, 0.0]);
        assert_eq!(rects[1], [0.5, 1.0, 0.5, 0.0]);
        assert_eq!(atlas.rgba8, vec![30, 20, 10, 255, 60, 50, 40, 255]);
        assert!(atlas.mips.len() >= 2);
        // Single-frame textures produce no animation atlas.
        let still = db.texture("test/still").unwrap().unwrap();
        assert!(animated_sprite_atlas("materials/test/still.vtf", &still).is_none());
    }

    #[test]
    fn missing_assets_are_none_or_not_found_never_panic() {
        let tmp = TempDir::new("missing");
        tmp.write("hl2/materials/present.txt", b"here");
        let db = AssetDb::open(&tmp.path).expect("open missing-fixture");

        assert!(matches!(
            db.read("materials/absent.txt"),
            Err(AssetError::NotFound(_))
        ));
        assert!(matches!(
            db.read("../escape.txt"),
            Err(AssetError::NotFound(_))
        ));
        assert_eq!(db.material("no/such_material").expect("material"), None);
        assert_eq!(db.material("../../etc/passwd").expect("material"), None);
        assert!(db.texture("no/such_texture").expect("texture").is_none());
        assert!(
            db.texture_data("no/such_material")
                .expect("texture_data")
                .is_none()
        );
        assert!(matches!(
            db.map_bytes("no_such_map"),
            Err(AssetError::NotFound(_))
        ));

        // Nonexistent content root is a typed error, not a panic.
        let missing_root = tmp.join("does-not-exist");
        assert!(matches!(
            AssetDb::open(&missing_root),
            Err(AssetError::NoContent(_))
        ));
    }

    #[test]
    fn map_bytes_accepts_bare_and_qualified_names() {
        let tmp = TempDir::new("maps");
        // A stand-in payload: map_bytes is a raw read, no BSP validation here.
        tmp.write("hl2/maps/fake_map.bsp", b"VBSP-fake-payload");
        let db = AssetDb::open(&tmp.path).expect("open maps");
        for name in ["fake_map", "fake_map.bsp", "maps/fake_map.bsp"] {
            assert_eq!(
                db.map_bytes(name).expect("map lookup"),
                b"VBSP-fake-payload",
                "map name {name:?}"
            );
        }
    }

    // ---------- HL2_DIR-gated tests against the real install ----------

    /// Open the real install from `$env:HL2_DIR`; `None` = skip cleanly.
    fn hl2_db() -> Option<AssetDb> {
        let root = std::env::var_os("HL2_DIR")?;
        let root = Path::new(&root);
        if !root.join("hl2").is_dir() {
            return None;
        }
        Some(AssetDb::open(root).expect("open real HL2 install"))
    }

    /// Base material name for a BSP TEXDATA name. Cubemap-probe texdata
    /// entries are synthetic: `maps/<mapname>/<base>_<x>_<y>_<z>` (one per
    /// cubemap sample position; see `docs/FORMATS.md` §12) and have no
    /// shipped `.vmt` of their own — strip the `maps/<mapname>/` prefix
    /// and the `_<x>_<y>_<z>` coordinate suffix to get the base material.
    fn base_material_name(texdata_name: &str) -> String {
        let lowered = texdata_name.to_lowercase();
        let Some(rest) = lowered.strip_prefix("maps/") else {
            return lowered;
        };
        let Some((_, tail)) = rest.split_once('/') else {
            return lowered;
        };
        // Strip a trailing _<i32>_<i32>_<i32> coordinate suffix, if present.
        let mut base = tail;
        if let Some((head, z)) = base.rsplit_once('_')
            && z.parse::<i32>().is_ok()
            && let Some((head, y)) = head.rsplit_once('_')
            && y.parse::<i32>().is_ok()
            && let Some((head, x)) = head.rsplit_once('_')
            && x.parse::<i32>().is_ok()
        {
            base = head;
        }
        base.to_string()
    }

    /// Distinct base material names (lowercased) from a BSP's TEXDATA
    /// lump, via `asset-bsp` texdata -> string-table resolution.
    fn trainstation_material_names(db: &AssetDb) -> Vec<String> {
        let bytes = db
            .map_bytes("d1_trainstation_01")
            .expect("trainstation map");
        let bsp = asset_bsp::BspFile::parse_owned(bytes).expect("parse trainstation BSP");
        let tex_datas = bsp.tex_datas().expect("texdata lump");
        let mut names: HashSet<String> = HashSet::new();
        for index in 0..tex_datas.len() as i32 {
            if let Ok(name) = bsp.texdata_texture_name(index) {
                let base = base_material_name(name);
                if !base.is_empty() {
                    names.insert(base);
                }
            }
        }
        let mut sorted: Vec<String> = names.into_iter().collect();
        sorted.sort_unstable();
        sorted
    }

    #[test]
    fn hl2_real_install_material_texture_and_map() {
        let Some(db) = hl2_db() else { return };

        let material = db
            .material("brick/brickfloor001a")
            .expect("material lookup")
            .expect("brick/brickfloor001a resolves in the real install");
        let base_texture = material
            .base_texture()
            .expect("brickfloor001a has a $basetexture");
        println!(
            "real material brick/brickfloor001a: shader={} $basetexture={base_texture}",
            material.shader
        );

        let data = db
            .texture_data("brick/brickfloor001a")
            .expect("texture_data lookup")
            .expect("brickfloor001a texture_data resolves");
        println!(
            "real texture_data: {} {}x{} ({} bytes RGBA8)",
            data.name,
            data.width,
            data.height,
            data.rgba8.len()
        );
        assert!(
            data.width >= 32 && data.height >= 32,
            "expected >= 32x32 texture, got {}x{}",
            data.width,
            data.height
        );
        assert_eq!(
            data.rgba8.len(),
            data.width as usize * data.height as usize * 4
        );

        let map = db.map_bytes("d1_trainstation_01").expect("map lookup");
        println!("real map d1_trainstation_01: {} bytes", map.len());
        assert!(map.len() > 1_000_000, "trainstation BSP should exceed 1 MB");

        // Qualified spellings resolve to the same assets.
        assert!(
            db.material("materials/brick/brickfloor001a.vmt")
                .expect("qualified material lookup")
                .is_some()
        );
    }

    #[test]
    fn hl2_trainstation_hit_rate_and_timing() {
        let Some(db) = hl2_db() else { return };
        let names = trainstation_material_names(&db);
        assert!(
            !names.is_empty(),
            "trainstation BSP lists texdata materials"
        );
        println!("trainstation distinct materials: {}", names.len());

        // Deterministic 50-wide stride sample ("random" spread of the
        // sorted list, reproducible across runs).
        let sample_count = 50usize.min(names.len());
        let step = (names.len() / sample_count).max(1);
        let sample: Vec<&String> = (0..sample_count)
            .map(|i| &names[(i * step) % names.len()])
            .collect();
        let mut hits = 0usize;
        for name in &sample {
            if matches!(db.material(name), Ok(Some(_))) {
                hits += 1;
            }
        }
        let percent = hits * 100 / sample_count;
        println!("trainstation material hit rate: {hits}/{sample_count} ({percent}%)");
        assert!(
            hits * 100 >= sample_count * 80,
            "expected >= 80% of sampled trainstation materials to resolve, \
             got {hits}/{sample_count}"
        );

        // Timing: material + texture resolution for 100 distinct materials.
        let timing_count = 100usize.min(names.len());
        let timing_step = (names.len() / timing_count).max(1);
        let timing_names: Vec<&String> = (0..timing_count)
            .map(|i| &names[(i * timing_step) % names.len()])
            .collect();
        let started = std::time::Instant::now();
        let mut resolved = 0usize;
        for name in &timing_names {
            if db.texture_data(name).is_ok_and(|data| data.is_some()) {
                resolved += 1;
            }
        }
        let elapsed = started.elapsed();
        println!(
            "timing: material+texture_data for {timing_count} distinct materials \
             in {elapsed:?} ({resolved} with textures; {:.2} ms/material, debug build)",
            elapsed.as_secs_f64() * 1000.0 / timing_count as f64
        );
    }

    /// HL2-gated regression for the "all sunflowers instead of grass" bug:
    /// base `AssetDb::open` (used for `d2_coast_01`) must resolve the
    /// 512x512 HL2 `detail/detailsprites` grass atlas, not Lost Coast's
    /// 1024x1024 sunflower/reed atlas. Every coast `prpd` dict rect must
    /// sample non-empty alpha content from the base atlas (Lost Coast's
    /// 1024 atlas leaves several of the same normalized rects almost
    /// empty), and the explicit Lost Coast mount still exposes its atlas.
    #[test]
    fn hl2_detail_sprite_atlas_is_base_game_grass_not_lost_coast_sunflowers() {
        use std::collections::BTreeMap;
        let Some(root_os) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let root = Path::new(&root_os);
        if !root.join("hl2").is_dir() {
            return;
        }
        let db = AssetDb::open(root).expect("open base HL2");
        let material = db
            .material("detail/detailsprites")
            .expect("detailsprites material")
            .expect("detail/detailsprites.vmt resolves");
        assert_eq!(material.shader, "UnlitGeneric");
        assert_eq!(material.base_texture(), Some("detail/detailsprites"));
        let tex = db
            .texture_data("detail/detailsprites")
            .expect("detailsprites texture_data")
            .expect("detailsprites texture resolves");
        assert_eq!(
            (tex.width, tex.height),
            (512, 512),
            "base HL2 detail/detailsprites must be the 512x512 grass atlas, got {}x{} \
             (Lost Coast's 1024x1024 sunflower atlas leaked into the base mount?)",
            tex.width,
            tex.height
        );

        // Decode the coast map's prpd dictionary + placement counts.
        let map_bytes = db.map_bytes("d2_coast_01").expect("coast map");
        let bsp = asset_bsp::BspFile::parse(&map_bytes).expect("parse coast");
        let detail = bsp
            .detail_props()
            .expect("detail props parse")
            .expect("coast has prpd");
        let mut dict_usage: BTreeMap<usize, usize> = BTreeMap::new();
        for prop in &detail.props {
            if prop.detail_type == 1 {
                *dict_usage.entry(usize::from(prop.dict_index)).or_default() += 1;
            }
        }
        assert!(!dict_usage.is_empty(), "coast sprite placements");

        let mut distinct_rects: BTreeMap<(i64, i64, i64, i64), usize> = BTreeMap::new();
        for (&index, &placements) in &dict_usage {
            let sprite = &detail.sprites[index];
            let [u0, v0, u1, v1] = sprite.texcoord();
            assert!(
                sprite.atlas_rect_inside(),
                "dict sprite {index} rect in [0,1]"
            );
            let key = (
                (u0 * 1e6).round() as i64,
                (v0 * 1e6).round() as i64,
                (u1 * 1e6).round() as i64,
                (v1 * 1e6).round() as i64,
            );
            *distinct_rects.entry(key).or_default() += placements;
        }
        assert_eq!(distinct_rects.len(), 8, "coast distinct atlas rects");

        let width = tex.width as usize;
        let height = tex.height as usize;
        for (&key, &placements) in &distinct_rects {
            let u0 = key.0 as f32 / 1e6;
            let v0 = key.1 as f32 / 1e6;
            let u1 = key.2 as f32 / 1e6;
            let v1 = key.3 as f32 / 1e6;
            let x0 = ((u0 * width as f32).floor() as usize).min(width.saturating_sub(1));
            let x1 = ((u1 * width as f32).ceil() as usize).min(width);
            let y0 = ((v0 * height as f32).floor() as usize).min(height.saturating_sub(1));
            let y1 = ((v1 * height as f32).ceil() as usize).min(height);
            let (mut visible, mut total, mut petals) = (0usize, 0usize, 0usize);
            for y in y0..y1 {
                for x in x0..x1 {
                    let at = (y * width + x) * 4;
                    let px = &tex.rgba8[at..at + 4];
                    total += 1;
                    if px[3] >= 128 {
                        visible += 1;
                        // Bright sunflower-petal yellow (Lost Coast atlas
                        // has these; base HL2's grass tufts do not).
                        if px[0] > 170 && px[1] > 150 && px[2] < 90 {
                            petals += 1;
                        }
                    }
                }
            }
            let coverage = visible as f32 / total.max(1) as f32;
            let petal_fraction = petals as f32 / visible.max(1) as f32;
            println!(
                "coast rect ({u0:.4},{v0:.4})-({u1:.4},{v1:.4}) placements={placements} \
                 px=({x0},{y0})..({x1},{y1}) alpha_coverage={coverage:.3} \
                 petal_fraction={petal_fraction:.3}"
            );
            assert!(
                visible > 0,
                "coast rect {key:?} samples an empty atlas region"
            );
            assert!(
                (0.04..=0.5).contains(&coverage),
                "coast rect {key:?} alpha coverage {coverage:.3} is not grass-tuft \
                 geometry (wrong atlas? 1024 sunflower sheet?)"
            );
            assert!(
                petal_fraction < 0.05,
                "coast rect {key:?} is mostly bright sunflower petals ({petal_fraction:.3})"
            );
        }

        // Lost Coast content is still reachable when selected explicitly.
        let lc = AssetDb::open_for_game(root, "lostcoast").expect("open lostcoast");
        let lc_tex = lc
            .texture_data("detail/detailsprites")
            .expect("lc detailsprites texture_data")
            .expect("lc detailsprites texture resolves");
        assert_eq!(
            (lc_tex.width, lc_tex.height),
            (1024, 1024),
            "Lost Coast's own 1024x1024 detailsprites atlas"
        );
        let base_vbsp = db.read("detail.vbsp").expect("base detail.vbsp");
        let lc_vbsp = lc.read("detail.vbsp").expect("lostcoast detail.vbsp");
        assert_ne!(
            base_vbsp, lc_vbsp,
            "base and Lost Coast detail.vbsp are distinct files"
        );
    }

    #[test]
    fn hl2_real_texture_carries_decoded_mip_chain() {
        let Some(db) = hl2_db() else { return };
        let image = db
            .texture("brick/brickfloor001a")
            .expect("texture")
            .expect("brickfloor001a image");
        let data = texture_data_with_mips_from_vtf("materials/brick/brickfloor001a.vtf", &image);
        assert!(
            data.mips.len() >= 2,
            "decoded VTF should carry a mip chain, got {} level(s)",
            data.mips.len()
        );
        // Lean upload path keeps LDR mips empty (renderer generates mips).
        let lean = db
            .texture_data("brick/brickfloor001a")
            .expect("texture_data")
            .expect("brickfloor001a texture");
        assert!(lean.mips.is_empty());
        let first = &data.mips[0];
        assert_eq!((first.width, first.height), (data.width, data.height));
        let last = data.mips.last().expect("last mip");
        assert_eq!((last.width, last.height), (1, 1));
        for pair in data.mips.windows(2) {
            assert!(
                pair[1].width <= pair[0].width && pair[1].height <= pair[0].height,
                "mip chain must shrink monotonically"
            );
        }
        println!(
            "real VTF mips for brick/brickfloor001a: {} levels, {}x{} -> {}x{}",
            data.mips.len(),
            data.width,
            data.height,
            last.width,
            last.height
        );
    }

    /// HL2-gated census: shipped VMTs exercise the W10 material families
    /// (detail, bump/ssbump, self-illum, refract, specialty unlit/modulate).
    #[test]
    fn hl2_vmt_material_feature_census() {
        use std::path::Path;
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let vpk_path = Path::new(&hl2_dir).join("hl2").join("hl2_misc_dir.vpk");
        if !vpk_path.exists() {
            return;
        }
        let archive = asset_vpk::VpkArchive::open(&vpk_path).expect("open hl2_misc");
        let mut paths: Vec<&str> = archive
            .entries()
            .filter(|e| e.path.ends_with(".vmt"))
            .map(|e| e.path.as_str())
            .collect();
        paths.sort_unstable();
        let mut parsed = 0usize;
        let mut detail = 0usize;
        let mut bump = 0usize;
        let mut ssbump = 0usize;
        let mut self_illum = 0usize;
        let mut refract = 0usize;
        let mut unlit_two = 0usize;
        let mut solid_energy = 0usize;
        let mut modulate = 0usize;
        let mut tree_sway = 0usize;
        // Deterministic stride sample across the sorted catalog (bounded
        // test runtime; covers every alphabetical material family).
        let sample_count = 700usize.min(paths.len());
        let step = (paths.len() / sample_count.max(1)).max(1);
        for path in paths.iter().step_by(step).take(sample_count) {
            let Ok(bytes) = archive.read_path(path) else {
                continue;
            };
            let Ok(material) = VmtMaterial::parse(&String::from_utf8_lossy(&bytes)) else {
                continue;
            };
            parsed += 1;
            if detail_settings(&material).is_some() {
                detail += 1;
            }
            if bump_settings(&material).is_some() {
                bump += 1;
            }
            let ssbump_flag = material
                .params
                .get_bool("$ssbump")
                .unwrap_or_else(|| material.params.get_f32("$ssbump").is_some_and(|v| v != 0.0));
            if ssbump_flag {
                ssbump += 1;
            }
            if self_illum_settings(&material).is_some() {
                self_illum += 1;
            }
            if refract_settings(&material).is_some() {
                refract += 1;
            }
            if is_unlit_two_texture(&material) {
                unlit_two += 1;
            }
            if material.shader_kind() == asset_vmt::ShaderKind::SolidEnergy {
                solid_energy += 1;
            }
            if material.shader_kind() == asset_vmt::ShaderKind::Modulate {
                modulate += 1;
            }
            if is_tree_sway(&material) {
                tree_sway += 1;
            }
        }
        println!(
            "HL2 VMT census ({parsed} parsed): detail={detail} bump={bump} ssbump={ssbump} \
             selfillum={self_illum} refract={refract} unlit_two={unlit_two} \
             solid_energy={solid_energy} modulate={modulate} treesway={tree_sway}"
        );
        assert!(parsed > 100, "expected a substantial shipped VMT set");
        assert!(detail > 0, "shipped HL2 has $detail materials");
        assert!(bump > 0, "shipped HL2 has $bumpmap/$normalmap materials");
        assert!(self_illum > 0, "shipped HL2 has $selfillum materials");
    }

    /// HL2-gated: `.spr` files in the shipped VPKs decode into frames and
    /// an atlas texture.
    #[test]
    fn hl2_spr_files_parse_into_frames() {
        let Some(hl2_dir) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let root = Path::new(&hl2_dir);
        let mut archives = Vec::new();
        for game in ["hl2", "platform"] {
            let Ok(entries) = std::fs::read_dir(root.join(game)) else {
                continue;
            };
            let mut vpk_paths: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with("_dir.vpk"))
                })
                .collect();
            vpk_paths.sort();
            for path in vpk_paths {
                if let Ok(archive) = asset_vpk::VpkArchive::open(&path) {
                    archives.push(archive);
                }
            }
        }
        let mut found: Vec<(&asset_vpk::VpkArchive, &str)> = Vec::new();
        for archive in &archives {
            for entry in archive.entries() {
                if entry.path.ends_with(".spr") {
                    found.push((archive, entry.path.as_str()));
                }
            }
        }
        if found.is_empty() {
            println!("no .spr entries in hl2/platform VPKs; skipping");
            return;
        }
        let mut ok = 0usize;
        let mut failed: Vec<String> = Vec::new();
        for (archive, path) in &found {
            let bytes = archive.read_path(path).expect("read spr");
            match parse_spr(&bytes) {
                Some(sheet) => {
                    assert!(sheet.frame_count() >= 1);
                    let (atlas, rects) = sheet
                        .to_atlas_texture(path)
                        .unwrap_or_else(|| panic!("atlas for {path}"));
                    assert_eq!(rects.len(), sheet.frame_count());
                    assert_eq!(
                        atlas.rgba8.len(),
                        atlas.width as usize * atlas.height as usize * 4
                    );
                    ok += 1;
                }
                None => failed.push((*path).to_string()),
            }
        }
        println!(
            "HL2 .spr parse: {ok}/{} ok; failures: {:?}",
            found.len(),
            failed.iter().take(5).collect::<Vec<_>>()
        );
        assert!(ok > 0, "at least one shipped .spr should decode");
    }
}
