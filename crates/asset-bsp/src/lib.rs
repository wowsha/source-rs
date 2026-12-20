//! BSP container: header, 64-entry lump directory, typed lump access, and
//! the game lump (lump 35) — static props (`prps` legacy / `sprp` modern)
//! and detail props (`prpd` / `dprp`) — plus cubemap samples (lump 42).
//!
//! Layouts follow verified shipped HL2 bytes (`docs/FORMATS.md` §1/§6A,
//! `docs/VERIFICATION.md` V2/V3). All reads are bounds-checked; malformed
//! input yields [`BspError`], never a panic, and there is no `unsafe`.
//!
//! BSP versions 19, 20 and 21 are accepted. The task brief said 20/21, but
//! shipped `intro.bsp`/`credits.bsp` are v19 with an identical 1036-byte
//! container header (`docs/FORMATS.md` §1.1), and the all-map census must
//! parse them; accepting 19 is a strict superset that changes nothing for
//! v20/v21 files. Per-lump format differences are keyed off the lump
//! `version` fields, not the container version.

#![forbid(unsafe_code)]

use std::borrow::Cow;

use asset_kv::{KvObject, KvValue};
use thiserror::Error;

pub const LUMP_COUNT: usize = 64;
/// Size of the BSP header: magic + version + 64 lump entries + map revision.
pub const HEADER_SIZE: usize = 1036;
pub const LUMP_ENTITIES: usize = 0;
pub const LUMP_PLANES: usize = 1;
pub const LUMP_TEXDATA: usize = 2;
pub const LUMP_VERTEXES: usize = 3;
/// Visibility lump (`dvis_t` header + per-cluster RLE PVS/PAS rows).
/// `docs/FORMATS.md` §5; access via [`BspFile::visibility_lump`].
pub const LUMP_VISIBILITY: usize = 4;
pub const LUMP_NODES: usize = 5;
pub const LUMP_TEXINFO: usize = 6;
/// Per-leaf face lists (`LEAFFACES`, `u16` face index per entry;
/// leaf `i` lists `first_leafface..first_leafface + num_leaffaces`).
pub const LUMP_LEAFFACES: usize = 16;
pub const LUMP_FACES: usize = 7;
/// LDR face lightmap samples (`ColorRGBExp32` luxels, `docs/FORMATS.md`
/// §6.1). Raw bytes only — decoding lives in `engine-world`.
pub const LUMP_LIGHTING: usize = 8;
pub const LUMP_EDGES: usize = 12;
pub const LUMP_SURFEDGES: usize = 13;
pub const LUMP_MODELS: usize = 14;
/// Lump 9 is OCCLUSION in shipped Source 1 files (not Quake-era
/// CLIPNODES): there is no clipnode lump, so collision is rebuilt
/// from brushes (`docs/FORMATS.md` §1.2/§2.8).
pub const LUMP_OCCLUSION: usize = 9;
pub const LUMP_LEAVES: usize = 10;
/// `u16` brush index per leaf brush (`LEAFBRUSHES`, 2 bytes/entry).
pub const LUMP_LEAFBRUSHES: usize = 17;
pub const LUMP_BRUSHES: usize = 18;
pub const LUMP_BRUSHSIDES: usize = 19;
pub const LUMP_GAME_LUMP: usize = 35;
/// Concatenated NUL-terminated texture-name strings (`TEXDATA_STRING_DATA`).
pub const LUMP_TEXDATA_STRING_DATA: usize = 43;
/// `i32` byte offset per texture name into lump 43 (`TEXDATA_STRING_TABLE`).
pub const LUMP_TEXDATA_STRING_TABLE: usize = 44;
/// HDR face lump. M1 reads [`LUMP_FACES`]; in shipped v20 files the two
/// lumps have equal lengths (see `docs/FORMATS.md` §1.2).
pub const LUMP_FACES_HDR: usize = 58;
/// HDR face lightmap samples (same 4-byte luxel encoding as lump 8 in
/// shipped v20 files; prefer over [`LUMP_LIGHTING`] when non-empty,
/// `docs/FORMATS.md` §1.2). Leaf ambient light cubes (lumps
/// 51/52/55/56) are deliberately not exposed yet — later milestone.
pub const LUMP_LIGHTING_HDR: usize = 53;
/// World lights (`dworldlight_t`, lump 15; HDR twin lump 54). VRAD's
/// per-light records for prop/dynamic lighting: origin, intensity,
/// normal, emission type/style, spot cone, radius and the
/// constant/linear/quadratic attenuation triple. Version 0 records
/// are 88 bytes; version 1 records are 100 bytes with an extra
/// shadow-cast offset vector after `normal` (SDK `bspfile.h`,
/// verified on shipped HL2 v20 bytes: lump version 0, 88-byte stride).
pub const LUMP_WORLDLIGHTS: usize = 15;
pub const LUMP_WORLDLIGHTS_HDR: usize = 54;
/// Displacement infos (`ddispinfo_t`, 176 bytes; `docs/FORMATS.md` §2.9).
pub const LUMP_DISPINFO: usize = 26;
/// Per-sample displacement lightmap alpha bytes (lump 32). Empty in all
/// surveyed shipped HL2 maps; `ddispinfo_t.m_iLightmapAlphaStart` is 0
/// there (SDK `disp_vbsp.cpp`: "not used anymore").
pub const LUMP_DISP_LIGHTMAP_ALPHAS: usize = 32;
/// Displacement verts (`CDispVert`, 20 bytes: vector + dist + alpha).
pub const LUMP_DISP_VERTS: usize = 33;
/// Variable per-sample displacement lightmap sample positions (lump 34;
/// SDK `bspfile.h` comment). Raw bytes only — exact disp lightmap
/// sampling needs this lump (M7/M8); v1 uses the grid-fraction
/// approximation documented in `engine-world`.
pub const LUMP_DISP_LIGHTMAP_SAMPLE_POSITIONS: usize = 34;
/// Displacement triangle tags (`CDispTri`, `u16` per triangle, lump 48).
pub const LUMP_DISP_TRIS: usize = 48;
/// Lump 50. In shipped HL2 / SDK 2013 this is `LUMP_WATEROVERLAYS`
/// (`dwateroverlay_t`), **not** a displacement-multiblend lump: it is
/// empty in every surveyed HL2 map. [`BspFile::disp_multiblend`]
/// exposes these raw bytes under the name the M6 brief used, and
/// [`BspFile::water_overlays`] is the SDK-accurate alias for the same
/// lump. No multiblend record layout is defined for BSP v19/v20 HL2.
pub const LUMP_WATEROVERLAYS: usize = 50;
/// Displacement multiblend lump in newer branches (BSP v21+, e.g.
/// CS:GO-era compilers): per-vertex 4-layer blend alphas for
/// `Lightmapped_4WayBlend`-style materials. This crate accepts BSP
/// v19/v20/v21 containers, but the v21 `ddispinfo_t` layout (which
/// carries the multiblend start index) differs from the 176-byte HL2
/// record parsed here, and shipped HL2 v20 maps leave lump 63 empty
/// (verified on `d2_coast_01` / `d1_trainstation_01`), so no typed
/// record accessor is offered for HL2 content — see
/// [`BspFile::disp_multiblend_v21`] for the raw bytes and
/// [`CDispMultiBlend`] for the 4-layer alpha projection. HL2 terrain
/// blending comes from [`CDispVert::alpha`] instead (Paint Alpha;
/// see [`CDispVert::blend_weight`]).
pub const LUMP_DISP_MULTIBLEND: usize = 63;
/// Overlay (decal) records (`doverlay_t`, 352 bytes; `docs/FORMATS.md`
/// §2.12, SDK `bspfile.h`). Each record references up to 64 faces the
/// overlay is clipped onto; geometry construction (basis decode +
/// UV-space clipping) lives in `engine-world`.
pub const LUMP_OVERLAYS: usize = 45;
/// Cubemap samples (`dcubemapsample_t`, 16 bytes; `docs/FORMATS.md`
/// §2.11/§12, SDK `bspfile.h` `LUMP_CUBEMAPS`). This is the *only*
/// cubemap lump: Source 1 has no HDR twin for it (the HDR lumps
/// 51/53/54/55/58 cover leaf ambient, lighting, world lights and
/// faces only). HDR cubemap selection is by filename suffix — see
/// [`BspFile::cubemaps_hdr`] and [`cubemap_material_name`].
pub const LUMP_CUBEMAPS: usize = 42;
/// Embedded pakfile (lump 40): a ZIP archive searched *first* for
/// per-map content (`docs/FORMATS.md` §13.1) — shipped HL2 maps store
/// their baked cubemap VTFs here, not in the game VPKs. Raw bytes
/// only; ZIP decoding is the caller's job.
pub const LUMP_PAKFILE: usize = 40;
/// Per-leaf water surface data (`dleafwaterdata_t`, 12 bytes; SDK
/// `bspfile.h` `LUMP_LEAFWATERDATA = 36`): `surfaceZ` f32, `minZ` f32,
/// `surfaceTexInfoID` u16, 2 pad bytes. Leaves reference these by their
/// `leaf_water_data_id` (`DLeaf::leaf_water_data_id`, -1 = none).
pub const LUMP_LEAFWATERDATA: usize = 36;

/// Game-lump sub-lump ids, legacy (HL2) and modern spellings.
pub const GAME_LUMP_STATIC_PROPS_LEGACY: [u8; 4] = *b"prps";
pub const GAME_LUMP_STATIC_PROPS_MODERN: [u8; 4] = *b"sprp";
pub const GAME_LUMP_DETAIL_PROPS_LEGACY: [u8; 4] = *b"prpd";
pub const GAME_LUMP_DETAIL_PROPS_MODERN: [u8; 4] = *b"dprp";
pub const GAME_LUMP_DETAIL_LIGHTING_LEGACY: [u8; 4] = *b"tlpd";
pub const GAME_LUMP_DETAIL_LIGHTING_MODERN: [u8; 4] = *b"dplt";
pub const GAME_LUMP_DETAIL_LIGHTING_HDR_LEGACY: [u8; 4] = *b"hlpd";
pub const GAME_LUMP_DETAIL_LIGHTING_HDR_MODERN: [u8; 4] = *b"dplh";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lump {
    pub offset: u32,
    pub length: u32,
    pub version: u32,
}

#[derive(Debug, Error)]
pub enum BspError {
    #[error("file too short ({0} bytes)")]
    TooShort(usize),
    #[error("bad magic: expected VBSP, got {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported BSP version {0}")]
    UnsupportedVersion(i32),
    #[error("lump {lump} out of bounds: offset {offset} len {length} file {file_size}")]
    LumpOutOfBounds {
        lump: usize,
        offset: u32,
        length: u32,
        file_size: usize,
    },
    #[error("lump index {0} out of range (max {LUMP_COUNT})")]
    LumpIndexOutOfRange(usize),
    #[error("lump {lump} length {length} is not a multiple of record size {record_size}")]
    InvalidLumpLength {
        lump: usize,
        length: u32,
        record_size: usize,
    },
    #[error("lump {lump} cannot be viewed as typed records: {message}")]
    InvalidLumpData { lump: usize, message: String },
    #[error("malformed game lump: {0}")]
    GameLump(String),
    #[error("malformed entity lump: {0}")]
    Entities(String),
    #[error("truncated {context}: need {needed} bytes, only {available} remain")]
    Truncated {
        context: String,
        needed: usize,
        available: usize,
    },
    #[error("unsupported {id} version {version}")]
    UnsupportedGameVersion { id: String, version: u16 },
    #[error("invalid texture name (string-table index {index}): {message}")]
    InvalidTextureName { index: i32, message: String },
}

impl From<asset_kv::KvError> for BspError {
    fn from(e: asset_kv::KvError) -> Self {
        BspError::Entities(e.to_string())
    }
}

/// Heap or borrowed backing store.
pub enum Blob<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl Blob<'_> {
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Blob::Borrowed(b) => b,
            Blob::Owned(v) => v,
        }
    }
}

/// Bounds-checked little-endian cursor. Every read either stays inside the
/// slice or returns [`BspError::Truncated`]; `pos` never exceeds the length.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    context: &'static str,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], context: &'static str) -> Self {
        Cursor {
            data,
            pos: 0,
            context,
        }
    }

    fn remaining(&self) -> usize {
        self.data.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], BspError> {
        if self.remaining() < n {
            return Err(BspError::Truncated {
                context: self.context.to_string(),
                needed: n,
                available: self.remaining(),
            });
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.data[start..self.pos])
    }

    fn skip(&mut self, n: usize) -> Result<(), BspError> {
        self.take(n).map(|_| ())
    }

    fn u8(&mut self) -> Result<u8, BspError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, BspError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, BspError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self) -> Result<i32, BspError> {
        Ok(self.u32()? as i32)
    }

    fn f32(&mut self) -> Result<f32, BspError> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn vec3(&mut self) -> Result<[f32; 3], BspError> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }
}

/// Validate `count * each` against the remaining bytes before allocating.
/// Returns the byte total; errors on overflow or overrun.
fn checked_count(
    context: &str,
    count: u32,
    each: usize,
    remaining: usize,
) -> Result<usize, BspError> {
    let total = usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(each))
        .ok_or_else(|| BspError::GameLump(format!("{context} count {count} overflows")))?;
    if total > remaining {
        return Err(BspError::Truncated {
            context: context.to_string(),
            needed: total,
            available: remaining,
        });
    }
    Ok(total)
}

/// Read one fixed-width, NUL-padded name slot (128 bytes), lossily.
fn read_name_slot(slot: &[u8]) -> String {
    let end = slot.iter().position(|&b| b == 0).unwrap_or(slot.len());
    String::from_utf8_lossy(&slot[..end]).into_owned()
}

fn read_i32_at(data: &[u8], offset: usize) -> Option<i32> {
    let b = data.get(offset..offset.checked_add(4)?)?;
    Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// `dvertex_t` (lump 3, 12 bytes): a vertex position in Hammer units.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DVertex {
    pub position: [f32; 3],
}

/// `dedge_t` (lump 12, 4 bytes): a pair of vertex indices into lump 3.
/// Edge 0 is unused in shipped files. A negative surfedge referencing
/// this edge selects `v[1]` first (see `docs/FORMATS.md` §3.1).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DEdge {
    pub v: [u16; 2],
}

/// `dface_t` (lump 7, 56 bytes; layout `docs/FORMATS.md` §2.1).
///
/// `numedges` and `texinfo`/`dispinfo` are signed 16-bit in the file
/// (offset 8 is `i16` per FORMATS.md and the SDK `short`); shipped
/// values are small and positive. `surface_fog_volume_id` occupies the
/// often-omitted i16 at offset 14 (-1 normally).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DFace {
    pub planenum: u16,
    pub side: u8,
    pub on_node: u8,
    pub firstedge: i32,
    pub numedges: i16,
    pub texinfo: i16,
    pub dispinfo: i16,
    pub surface_fog_volume_id: i16,
    pub styles: [u8; 4],
    pub lightofs: i32,
    pub area: f32,
    pub lightmap_texture_mins_in_luxels: [i32; 2],
    pub lightmap_texture_size_in_luxels: [i32; 2],
    pub orig_face: i32,
    /// Raw prim field: bits 0..14 = prim count, bit 15 set =
    /// dynamic shadows disabled. Use [`DFace::prim_count`] /
    /// [`DFace::dynamic_shadows_enabled`] for the decoded views.
    pub num_prims: u16,
    pub first_prim_id: u16,
    pub smoothing_groups: u32,
}

impl DFace {
    /// Byte offset of the first lightstyle's samples into the lighting
    /// lump, or -1 when the face has no lightmap samples
    /// (`lightofs` @20, `docs/FORMATS.md` §2.1; SDK `dface_t::lightofs`).
    pub fn lightofs(&self) -> i32 {
        self.lightofs
    }

    /// Lightmap style ids (`styles` @16): entries up to the first
    /// `255` terminator. Empty means unlit (e.g. `(255,255,255,255)`).
    /// Shipped lit faces are typically `(0)`; animated/switchable
    /// styles (37, 35, ...) follow in the byte order stored.
    pub fn styles(&self) -> &[u8] {
        let end = self
            .styles
            .iter()
            .position(|&s| s == 255)
            .unwrap_or(self.styles.len());
        &self.styles[..end]
    }

    /// Lightmap texture minimums in luxels
    /// (`m_LightmapTextureMinsInLuxels` @28): the luxel-space origin
    /// subtracted by the per-vertex lightmap UV formula
    /// (`docs/FORMATS.md` §3.4). May be negative.
    pub fn lightmap_mins(&self) -> [i32; 2] {
        self.lightmap_texture_mins_in_luxels
    }

    /// Raw stored lightmap size (`m_LightmapTextureSizeInLuxels` @36).
    ///
    /// **This is the sample count minus one per axis**, not the count:
    /// shipped semantics (`docs/FORMATS.md` §2.1, SDK vrad
    /// `width = size[0] + 1` everywhere, e.g.
    /// `utils/vrad/lightmap.cpp:579`). A stored `[0, 0]` is a 1x1
    /// lightmap. Use [`DFace::lightmap_sample_count`] for the counts.
    pub fn lightmap_size(&self) -> [i32; 2] {
        self.lightmap_texture_size_in_luxels
    }

    /// Sample counts per axis (`lightmap_size() + 1`), or `None` if
    /// either stored component is negative (malformed).
    pub fn lightmap_sample_count(&self) -> Option<[u32; 2]> {
        let [w, h] = self.lightmap_texture_size_in_luxels;
        if w < 0 || h < 0 {
            return None;
        }
        Some([(w as u32) + 1, (h as u32) + 1])
    }

    /// Decoded prim count (low 15 bits of `num_prims`).
    pub fn prim_count(&self) -> u16 {
        self.num_prims & 0x7fff
    }

    /// True unless the top bit of `num_prims` is set (mirrors the SDK's
    /// `AreDynamicShadowsEnabled`).
    pub fn dynamic_shadows_enabled(&self) -> bool {
        self.num_prims & 0x8000 == 0
    }
}

/// `texinfo_t` (lump 6, 72 bytes; layout `docs/FORMATS.md` §2.5).
///
/// Each vector is `[x, y, z, offset]`, so texture/lightmap texel
/// coordinates are `dot(position, vec.xyz) + vec.w`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TexInfo {
    /// `[s, t]` texture vectors.
    pub texture_vecs: [[f32; 4]; 2],
    /// `[s, t]` lightmap vectors.
    pub lightmap_vecs: [[f32; 4]; 2],
    pub flags: i32,
    /// Index into the `TEXDATA` lump.
    pub texdata: i32,
}

impl TexInfo {
    /// Surface flags (`flags` field): `SKY 0x4`, `TRANS 0x10`,
    /// `NODRAW 0x80`, `NOLIGHT 0x400`, `BUMPLIGHT 0x800`, ...
    pub fn surface_flags(&self) -> i32 {
        self.flags
    }

    pub fn texture_s(&self) -> [f32; 4] {
        self.texture_vecs[0]
    }

    pub fn texture_t(&self) -> [f32; 4] {
        self.texture_vecs[1]
    }

    pub fn lightmap_s(&self) -> [f32; 4] {
        self.lightmap_vecs[0]
    }

    pub fn lightmap_t(&self) -> [f32; 4] {
        self.lightmap_vecs[1]
    }
}

/// `dtexdata_t` (lump 2, 32 bytes; layout `docs/FORMATS.md` §2.6).
///
/// Field order and types verified against shipped
/// `d1_trainstation_01.bsp` bytes, the SDK `dtexdata_t`, and noclip's
/// reader (all agree): `reflectivity` vec3, then five `i32`s --
/// `nameStringTableID`, `width`, `height`, `view_width`, `view_height`.
/// (An early brief guessed `u16` dimensions; the shipped records are
/// 32 bytes = 3*f32 + 5*i32 exactly, e.g. texdata 1 = 512x512 with the
/// upper `u16` halves zero, and the SDK declares `int width, height`.)
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TexData {
    pub reflectivity: [f32; 3],
    /// Index into the TEXDATA_STRING_TABLE lump (44), which holds a byte
    /// offset into TEXDATA_STRING_DATA (lump 43). See
    /// [`BspFile::texture_name`].
    pub name_index: i32,
    /// Source image width in pixels.
    pub width: i32,
    /// Source image height in pixels.
    pub height: i32,
    pub view_width: i32,
    pub view_height: i32,
}

/// Alias matching the SDK/`docs/FORMATS.md` struct name.
pub type DTexData = TexData;

/// `dplane_t` (lump 1, 20 bytes): plane `normal·p = dist`, unit
/// normal in shipped files. Planes come in opposite pairs
/// `(p & ~1)`, `(p & ~1) + 1`. `plane_type` is `PLANE_X..PLANE_ANYZ`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DPlane {
    pub normal: [f32; 3],
    pub dist: f32,
    pub plane_type: i32,
}

/// `dnode_t` (lump 5, 32 bytes, `docs/FORMATS.md` §2.3): a BSP split
/// plane plus child indices (`>= 0` node, `< 0` leaf `-(child + 1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DNode {
    pub planenum: i32,
    pub children: [i32; 2],
    pub mins: [i16; 3],
    pub maxs: [i16; 3],
    pub firstface: u16,
    pub numfaces: u16,
    pub area: i16,
    pub pad: i16,
}

/// `dleaf_t` common prefix (lump 10; `docs/FORMATS.md` §2.2).
///
/// v1 leaves are 32 bytes (30 used + 2 pad); v0 leaves (BSP v19
/// maps) are 56 bytes with an inline ambient-light cube after the
/// prefix in place of the pad. [`BspFile::leaves`] normalises both
/// versions to this prefix-only record. `area_flags` packs `area`
/// (low 9 bits, signed) and `flags` (high 7 bits) — see
/// [`DLeaf::area`] / [`DLeaf::flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DLeaf {
    pub contents: i32,
    pub cluster: i16,
    pub area_flags: u16,
    pub mins: [i16; 3],
    pub maxs: [i16; 3],
    pub first_leafface: u16,
    pub num_leaffaces: u16,
    pub first_leafbrush: u16,
    pub num_leafbrushes: u16,
    pub leaf_water_data_id: i16,
}

impl DLeaf {
    /// Signed 9-bit `area` field (`-1` = spans areas / solid leaf 0).
    pub fn area(&self) -> i16 {
        let area = (self.area_flags & 0x01ff) as i16;
        if area >= 0x0100 { area - 0x0200 } else { area }
    }

    /// 7-bit leaf `flags` field (sky / sky2D bits).
    pub fn flags(&self) -> i16 {
        ((self.area_flags >> 9) & 0x007f) as i16
    }
}

/// One `dleafwaterdata_t` record (lump 36): the water surface height,
/// water volume floor height, and the texinfo of the surface material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DLeafWaterData {
    pub surface_z: f32,
    pub min_z: f32,
    pub surface_texinfo: i16,
    pub pad: i16,
}

/// `dworldlight_t` emission types (`emittype_t`, SDK `bspfile.h`):
/// surface (area) light, point light, spotlight, directional sky
/// light, Quake-style linear-falloff light, and spherical sky ambient.
pub const DWORLD_LIGHT_SURFACE: i32 = 0;
pub const DWORLD_LIGHT_POINT: i32 = 1;
pub const DWORLD_LIGHT_SPOTLIGHT: i32 = 2;
pub const DWORLD_LIGHT_SKY: i32 = 3;
pub const DWORLD_LIGHT_QUAKE: i32 = 4;
pub const DWORLD_LIGHT_SKY_AMBIENT: i32 = 5;
/// `DWL_FLAGS_INAMBIENTCUBE`: the light was already baked into the
/// per-leaf ambient cubes, so prop lighting must not add it again
/// when leaf ambient samples exist.
pub const DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE: i32 = 0x01;

/// One `dworldlight_t` record (lumps 15/54), normalised to owned
/// fields because the two lump versions have different strides
/// (88 bytes v0; v1 inserts `shadow_cast_offset` after `normal`,
/// making 100 bytes — `shadow_cast_offset` is zero for v0). All
/// fields are preserved verbatim: consumers apply their own fixups
/// (e.g. deriving an effective radius from the attenuation triple
/// when `radius == 0`, or the all-zero-attenuation point/spot
/// default) at lighting time, never at parse time. Intensities are
/// linear HDR values in shipped files (the HDR lump is preferred by
/// [`BspFile::world_lights`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DWorldLight {
    pub origin: [f32; 3],
    pub intensity: [f32; 3],
    pub normal: [f32; 3],
    /// Present only in lump-version-1 records; `[0.0; 3]` for v0.
    pub shadow_cast_offset: [f32; 3],
    pub cluster: i32,
    /// One of the `DWORLD_LIGHT_*` emission types.
    pub light_type: i32,
    /// Light style index (`>= 0` scales intensity by the style).
    pub style: i32,
    /// Spot penumbra start/end cosines (`emit_spotlight` only).
    pub stopdot: f32,
    pub stopdot2: f32,
    pub exponent: f32,
    /// Cutoff distance; `0.0` means "derive from attenuation".
    pub radius: f32,
    /// Falloff: `1 / (constant_attn + linear_attn*d + quadratic_attn*d^2)`.
    pub constant_attn: f32,
    pub linear_attn: f32,
    pub quadratic_attn: f32,
    /// `DWORLD_LIGHT_FLAG_*` bits.
    pub flags: i32,
    pub texinfo: i32,
    /// Entity index this light is relative to (`-1` = world).
    pub owner: i32,
}

/// `dbrush_t` (lump 18, 12 bytes): a convex brush volume, the unit
/// of Source 1 collision (there is no clipnode lump; lump 9 is
/// OCCLUSION). `firstside..firstside + numsides` indexes
/// [`BspFile::brush_sides`]; `contents` is a `CONTENTS_*` bitmask.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DBrush {
    pub firstside: i32,
    pub numsides: i32,
    pub contents: i32,
}

/// `dbrushside_t` (lump 19, 8 bytes): one bounding plane of a brush.
/// `planenum` faces out of the brush (the brush interior is the
/// negative side, `normal·p <= dist`); `bevel != 0` marks a bevel
/// plane added by VBSP so the brush can be expanded against boxes.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DBrushSide {
    pub planenum: u16,
    pub texinfo: i16,
    pub dispinfo: i16,
    pub bevel: i16,
}

impl DBrushSide {
    pub fn is_bevel(&self) -> bool {
        self.bevel != 0
    }
}

/// `dmodel_t` (lump 14, 48 bytes; layout `docs/FORMATS.md` §2.4).
/// Model 0 is the worldspawn; its faces are
/// `firstface..firstface + numfaces` in the `FACES` lump.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DModel {
    pub mins: [f32; 3],
    pub maxs: [f32; 3],
    pub origin: [f32; 3],
    pub headnode: i32,
    pub firstface: i32,
    pub numfaces: i32,
}

/// Displacement edge-neighbour index order in
/// [`DDispInfo::edge_neighbors`] (`docs/FORMATS.md` §2.9, SDK
/// `NEIGHBOREDGE_*`): LEFT=0, TOP=1, RIGHT=2, BOTTOM=3.
pub const DISP_EDGE_LEFT: usize = 0;
pub const DISP_EDGE_TOP: usize = 1;
pub const DISP_EDGE_RIGHT: usize = 2;
pub const DISP_EDGE_BOTTOM: usize = 3;
/// Displacement corner-neighbour index order in
/// [`DDispInfo::corner_neighbors`] (SDK `CORNER_*`): LL=0, UL=1, UR=2,
/// LR=3. These index *neighbour displacements* at a grid corner; the
/// four geometric corner vertex indices of a displacement are not
/// stored in `ddispinfo_t` at all — they come from the parent face's
/// surfedge walk (see [`disp_start_corner`]).
pub const DISP_CORNER_LL: usize = 0;
pub const DISP_CORNER_UL: usize = 1;
pub const DISP_CORNER_UR: usize = 2;
pub const DISP_CORNER_LR: usize = 3;

/// One `CDispSubNeighbor` (6 bytes in the file): a neighbour
/// displacement filling (part of) one edge of this displacement.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CDispSubNeighbor {
    /// Index into the DISPINFO lump, or `0xFFFF` for none.
    pub neighbor: u16,
    /// CCW rotation of the neighbour wrt this displacement.
    pub orientation: u8,
    /// Where the neighbour fits on this side (`NeighborSpan`).
    pub span: u8,
    /// Where this displacement fits on the neighbour.
    pub neighbor_span: u8,
    pub pad: u8,
}

impl CDispSubNeighbor {
    pub fn is_valid(&self) -> bool {
        self.neighbor != 0xFFFF
    }
}

/// `CDispNeighbor` (12 bytes): the two sub-neighbours of one edge.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CDispNeighbor {
    pub sub_neighbors: [CDispSubNeighbor; 2],
}

impl CDispNeighbor {
    pub fn is_valid(&self) -> bool {
        self.sub_neighbors.iter().any(|s| s.is_valid())
    }
}

/// `CDispCornerNeighbors` (10 bytes): displacements touching one
/// corner. Only the first `count` entries of `neighbors` are valid.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CDispCornerNeighbors {
    pub neighbors: [u16; 4],
    pub count: u8,
    pub pad: u8,
}

impl CDispCornerNeighbors {
    /// Valid neighbour indices (at most [`Self::count`], clamped to
    /// the stored array length for malformed counts).
    pub fn valid_neighbors(&self) -> &[u16] {
        let n = (self.count as usize).min(self.neighbors.len());
        &self.neighbors[..n]
    }
}

/// `ddispinfo_t` (lump 26, 176 bytes; `docs/FORMATS.md` §2.9, SDK
/// `bspfile.h`). Field offsets are the aligned shipped layout:
/// `m_iLightmapAlphaStart` @40 and `m_iLightmapSamplePositionStart`
/// @44 (noclip reads them packed at 38/42 — the shipped bytes show
/// aligned ints with a garbage pad at 38–39; trust the aligned
/// layout).
///
/// There are no "corner vertex indices", "elevation", "subdiv" or
/// "multiblend offset" fields in the HL2 v19/v20 record (those names
/// belong to later branches / other tools): the grid side is derived
/// from `power`, the four corner positions come from the parent
/// face's surfedge walk rotated to [`DDispInfo::start_position`]
/// (see [`disp_start_corner`]), and the lightmap-alpha *count* is
/// derived from the parent face's lightmap sample count (see
/// [`DDispInfo::lightmap_alpha_range`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DDispInfo {
    /// World position of one grid corner (the grid's (0,0)).
    pub start_position: [f32; 3],
    /// Index of this displacement's first vert in lump 33.
    pub disp_vert_start: i32,
    /// Index of this displacement's first tag in lump 48.
    pub disp_tri_start: i32,
    /// Grid power: side has `2^power` quads (`2^power + 1` verts per
    /// side). Shipped HL2 values are 2, 3, 4 (one p4 in the corpus).
    pub power: i32,
    /// Stored minimum tessellation; `0x80000000` in every surveyed
    /// HL2 displacement — ignore.
    pub min_tess: i32,
    pub smoothing_angle: f32,
    pub contents: i32,
    /// Index of the parent `dface_t` (`m_iMapFace` @36).
    pub map_face: u16,
    pub pad: u16,
    /// Index into lump 32 (`m_iLightmapAlphaStart` @40); 0 in
    /// surveyed HL2 maps (lump empty, "not used anymore" per SDK).
    pub lightmap_alpha_start: i32,
    /// Index into lump 34 (`m_iLightmapSamplePositionStart` @44).
    pub lightmap_sample_position_start: i32,
    /// Edge neighbours, indexed by `DISP_EDGE_*`.
    pub edge_neighbors: [CDispNeighbor; 4],
    /// Corner neighbours, indexed by `DISP_CORNER_*`.
    pub corner_neighbors: [CDispCornerNeighbors; 4],
    /// Allowed-verts bitmask, 320 bits padded (289 real bits for a
    /// p4 grid): bit `i` = grid vertex `i` may be active at runtime
    /// tessellation. Static rendering ignores it (`docs/FORMATS.md`
    /// §4.3); exposed via [`DDispInfo::allows_vert`].
    pub allowed_verts: [u32; 10],
    // Deliberately no trailing fields: no elevation / subdiv /
    // multiblend-offset fields exist in the 176-byte HL2 record.
}

impl DDispInfo {
    /// The stored power (`power` field; alias matching the M6 brief's
    /// "disp_power" wording).
    pub fn disp_power(&self) -> i32 {
        self.power
    }

    /// True when `power` is one of the shipped values 2, 3, 4.
    pub fn is_valid_power(&self) -> bool {
        matches!(self.power, 2..=4)
    }

    /// Quads per grid side (`1 << power`), checked.
    pub fn subdivisions(&self) -> Option<usize> {
        if self.is_valid_power() {
            Some(1usize << (self.power as u32))
        } else {
            None
        }
    }

    /// Vertices per grid side (`2^power + 1`: 5, 9 or 17), checked.
    pub fn side_length(&self) -> Option<usize> {
        self.subdivisions().map(|s| s + 1)
    }

    /// Grid vertex count (`side_length^2`: 25, 81 or 289), checked.
    pub fn vert_count(&self) -> Option<usize> {
        self.side_length().map(|s| s * s)
    }

    /// Grid triangle count (`2 * subdivisions^2`: 32, 128 or 512),
    /// checked. Matches the lump-48 tag count per displacement.
    pub fn tri_count(&self) -> Option<usize> {
        self.subdivisions().map(|s| 2 * s * s)
    }

    /// Whether grid vertex `index` (row-major, `< vert_count()`) is
    /// allowed by the `allowed_verts` bitmask. Out-of-range indexes
    /// (or an invalid power) report `false`.
    pub fn allows_vert(&self, index: usize) -> bool {
        let Some(count) = self.vert_count() else {
            return false;
        };
        if index >= count {
            return false;
        }
        (self.allowed_verts[index / 32] >> (index % 32)) & 1 != 0
    }

    /// Byte range into lump 32 for this displacement's lightmap
    /// alphas, given its parent face. The count is the face's luxel
    /// sample count (`(size[0]+1) * (size[1]+1)` with the stored
    /// count-minus-one size semantics), per the SDK comment on
    /// `m_iLightmapAlphaStart`. `None` when the start is negative,
    /// the face size is malformed, or the multiplication overflows.
    /// (Lump 32 is empty in shipped HL2, so this is for completeness.)
    pub fn lightmap_alpha_range(&self, face: &DFace) -> Option<std::ops::Range<usize>> {
        let start = usize::try_from(self.lightmap_alpha_start).ok()?;
        let [w, h] = face.lightmap_sample_count()?;
        let count = (w as usize).checked_mul(h as usize)?;
        let end = start.checked_add(count)?;
        Some(start..end)
    }
}

/// Index (into the face-walk corner ring) of the corner nearest
/// `start_position` — the grid's (0,0) corner per `docs/FORMATS.md`
/// §4.2 / noclip's walk. Ties resolve to the first corner. The
/// rotated ring is `corners[start..] ++ corners[..start]`; grid rows
/// then go `rotated[0] -> rotated[1]` (left edge) and
/// `rotated[3] -> rotated[2]` (right edge). Distances are squared
/// (monotone, no sqrt needed).
pub fn disp_start_corner(corners: &[[f32; 3]; 4], start_position: [f32; 3]) -> usize {
    let dist2 = |c: &[f32; 3]| -> f32 {
        (c[0] - start_position[0]).powi(2)
            + (c[1] - start_position[1]).powi(2)
            + (c[2] - start_position[2]).powi(2)
    };
    let mut best = 0usize;
    let mut best_dist = dist2(&corners[0]);
    for (i, corner) in corners.iter().enumerate().skip(1) {
        let d = dist2(corner);
        if d < best_dist {
            best = i;
            best_dist = d;
        }
    }
    best
}

/// `CDispVert` (lump 33, 20 bytes; SDK `bspfile.h`): displacement
/// vector field + distance + per-vertex alpha. Final grid position
/// is `base + vector * dist`. `alpha` is an `f32` in shipped files
/// (not `u8` flags/alphas as the M6 brief guessed — noclip reads
/// five floats per vert).
///
/// `alpha` is Hammer's displacement Paint Alpha: the
/// `WorldVertexTransition` blend weight between the face material's
/// base texture ($\alpha = 0$) and its second texture
/// ($\alpha = 255$). Scale verified on shipped HL2 bytes
/// (`d2_coast_01` / `d1_trainstation_01`): values span painted
/// gradients in `0.0..=255.0` (trainstation disps quantize to
/// 0/32/64/.../255 steps; coast has 355 distinct values, max
/// legitimate 255.0) — i.e. a 0..255 byte-range value stored as
/// `f32`, NOT a 0..1 float. Nine coast verts in one displacement
/// carry corrupt-looking values ≫ 255 (6653…13181); they clamp to
/// 1.0 in [`CDispVert::blend_weight`]. This is HL2 v19/v20's only
/// terrain-blend source: lump 63 (`LUMP_DISP_MULTIBLEND`, v21+) is
/// empty/absent there and the 176-byte `ddispinfo_t` has no
/// multiblend-offset field (see [`LUMP_DISP_MULTIBLEND`]).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CDispVert {
    /// Displacement direction field (unit-ish, not the surface normal).
    pub vector: [f32; 3],
    pub dist: f32,
    pub alpha: f32,
}

impl CDispVert {
    /// Displaced position for a bilinear base point:
    /// `base + vector * dist` (plain f32 math; callers validate
    /// finiteness of the result if they need to).
    pub fn displaced_position(&self, base: [f32; 3]) -> [f32; 3] {
        [
            base[0] + self.vector[0] * self.dist,
            base[1] + self.vector[1] * self.dist,
            base[2] + self.vector[2] * self.dist,
        ]
    }

    /// Terrain-blend weight for this grid vertex in `[0, 1]`
    /// (0 = face material's base texture, 1 = its second texture):
    /// the stored Paint Alpha is on a 0..255 scale (see struct
    /// docs), so this is `alpha / 255` clamped to `[0, 1]`.
    /// Non-finite alphas (never seen in shipped HL2) yield 0.0
    /// rather than poisoning downstream interpolation.
    pub fn blend_weight(&self) -> f32 {
        if !self.alpha.is_finite() {
            return 0.0;
        }
        (self.alpha / 255.0).clamp(0.0, 1.0)
    }
}

/// One newer-branch (BSP v21+, lump 63 `LUMP_DISP_MULTIBLEND`)
/// displacement multiblend record's alpha payload: four per-layer
/// blend alphas (0..255) for a 4-way blend material.
///
/// HL2 v19/v20 maps never emit lump 63 (verified empty on shipped
/// `d2_coast_01` / `d1_trainstation_01`) and HL2 terrain blending
/// uses the single [`CDispVert::blend_weight`] instead, so this
/// type exists only to (a) name the lump-63 concept accurately and
/// (b) provide the 4-layer → single-scalar projection the scene
/// contract needs (`MeshChunk.blend` carries one weight for a
/// second texture). The full v21 record layout beyond these alpha
/// bytes is branch-specific and deliberately not parsed here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CDispMultiBlend {
    /// Per-layer alphas (0..255); layer 0 is the base texture.
    pub alphas: [u8; 4],
}

impl CDispMultiBlend {
    /// Dominant non-base layer: `(layer_index, weight)` for the
    /// largest alpha among layers 1..=3, weight in `[0, 1]`.
    /// Ties resolve to the lowest layer index. This is the
    /// documented approximation when projecting 4-layer data onto
    /// the contract's single second-texture weight: the blend
    /// target is whichever of layers 1..3 dominates this vertex.
    /// All-zero non-base layers yield `(1, 0.0)`.
    pub fn dominant_second_layer(&self) -> (usize, f32) {
        let mut best_layer = 1usize;
        let mut best_alpha = self.alphas[1];
        for layer in 2..self.alphas.len() {
            if self.alphas[layer] > best_alpha {
                best_layer = layer;
                best_alpha = self.alphas[layer];
            }
        }
        (best_layer, f32::from(best_alpha) / 255.0)
    }

    /// Single-scalar blend weight in `[0, 1]` for the second
    /// texture (see [`CDispMultiBlend::dominant_second_layer`]).
    pub fn second_layer_weight(&self) -> f32 {
        self.dominant_second_layer().1
    }
}

/// `CDispTri` tag bits (SDK `DISPTRI_TAG_*` / `DISPTRI_FLAG_*`).
pub const DISPTRI_TAG_SURFACE: u16 = 1 << 0;
pub const DISPTRI_TAG_WALKABLE: u16 = 1 << 1;
pub const DISPTRI_TAG_BUILDABLE: u16 = 1 << 2;
pub const DISPTRI_FLAG_SURFPROP1: u16 = 1 << 3;
pub const DISPTRI_FLAG_SURFPROP2: u16 = 1 << 4;
/// The engine's static mesh builder keeps surface triangles except
/// REMOVE-tagged ones (`docs/FORMATS.md` §4.1).
pub const DISPTRI_TAG_REMOVE: u16 = 1 << 5;

/// `CDispTri` (lump 48, 2 bytes): per-triangle tags in grid tri-walk
/// order (two tags per quad). Tags only — the triangle indices /
/// diagonal are *not* stored here; they are regenerated from the
/// grid (SDK `CCoreDispInfo::GenerateCollisionSurface` alternating
/// diagonal, see `engine-world`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CDispTri {
    pub tags: u16,
}

impl CDispTri {
    pub fn has_tag(&self, tag: u16) -> bool {
        self.tags & tag != 0
    }

    pub fn is_remove(&self) -> bool {
        self.has_tag(DISPTRI_TAG_REMOVE)
    }
}

/// Maximum faces one `doverlay_t` can reference (`OVERLAY_BSP_FACE_COUNT`
/// in the SDK).
pub const OVERLAY_MAX_FACES: usize = 64;

/// `doverlay_t` (lump 45, 352 bytes; `docs/FORMATS.md` §2.12, SDK
/// `bspfile.h`, VBSP `overlay.cpp` encoding):
/// - `n_id` — overlay id (matches `info_overlay_accessor.overlayid`),
/// - `texinfo` — texinfo whose texdata names the overlay material
///   (VBSP creates it from the map overlay's material name; its
///   texture/lightmap vectors are sentinel `-99999` offsets and carry
///   no usable axes),
/// - `face_count_and_render_order` — low 14 bits = face count into
///   [`Self::faces`], top 2 bits = render order (see
///   [`DOVerlay::face_count`] / [`DOVerlay::render_order`]),
/// - `fl_u`/`fl_v` — texture UV range `[start, end]` per axis
///   (either may be reversed, e.g. `fl_u = [0, -1]` in shipped HL2),
/// - `uv_points` — per-corner packed data, **not** world positions:
///   `[x, y]` of points 0..3 are coordinates along the overlay basis
///   (U then V) from `origin`; points 0..2's `z` components together
///   encode BasisU, and point 3's `z` is `1.0` when BasisV is flipped
///   (see `engine-world`'s basis decode, which mirrors noclip/SDK),
/// - `basis_normal` — the overlay plane normal (BasisN, unit).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DOVerlay {
    pub n_id: i32,
    /// Texinfo index carrying the overlay material name.
    pub texinfo: i16,
    /// Raw packed field: bits 0..13 face count, bits 14..15 render order.
    pub face_count_and_render_order: u16,
    pub faces: [i32; OVERLAY_MAX_FACES],
    pub fl_u: [f32; 2],
    pub fl_v: [f32; 2],
    /// Packed corner data (see struct docs); field name per FORMATS/SDK.
    pub uv_points: [[f32; 3]; 4],
    pub origin: [f32; 3],
    pub basis_normal: [f32; 3],
}

impl DOVerlay {
    /// Referenced face count (low 14 bits), clamped to the stored
    /// [`OVERLAY_MAX_FACES`] entries so a malformed count can never
    /// read past the array.
    pub fn face_count(&self) -> usize {
        (self.face_count_and_render_order & 0x3fff) as usize
    }

    /// Render order (top 2 bits, 0..3).
    pub fn render_order(&self) -> u16 {
        self.face_count_and_render_order >> 14
    }

    /// Referenced face indices (`faces[..face_count]`, clamped).
    pub fn referenced_faces(&self) -> &[i32] {
        &self.faces[..self.face_count().min(OVERLAY_MAX_FACES)]
    }
}

/// Size code meaning "default" in [`DCubemapSample::size`]: the SDK
/// (`bspfile.h`, `dcubemapsample_t`) documents `0` as default and any
/// other code `n` as a face edge of `1 << (n - 1)` pixels; the default
/// itself is code 6 (32 px), verified against the shipped pakfile VTFs
/// (see [`DCubemapSample::pixel_size`]).
pub const CUBEMAP_DEFAULT_SIZE_CODE: u8 = 6;
/// Face edge length in pixels for the default size code
/// ([`CUBEMAP_DEFAULT_SIZE_CODE`]).
pub const CUBEMAP_DEFAULT_PIXEL_SIZE: u32 = 32;

/// `dcubemapsample_t` (lump 42, 16 bytes; `docs/FORMATS.md` §2.11,
/// SDK `bspfile.h`): one baked-cubemap capture point written by VRAD
/// for each `env_cubemap` entity.
///
/// - `origin` — capture position snapped to integers (world units).
/// - `size` — resolution *code*, not a pixel count: `0` selects the
///   default ([`CUBEMAP_DEFAULT_SIZE_CODE`] = 6), otherwise the baked
///   VTF face edge is `1 << (size - 1)` pixels (SDK comment verbatim).
///   Verified on shipped bytes: every `d2_coast_01` sample carries
///   `size == 0` and its pakfile VTFs are 32×32, while
///   `d1_trainstation_01` samples with `size == 4` have 8×8 VTF faces
///   (`1 << 3` — a literal reading of the byte as pixels would be 4).
///   Use [`DCubemapSample::pixel_size`], never the raw byte.
/// - `pad` — 3 reserved bytes (zero in every surveyed shipped sample).
///
/// The baked images are not in this lump: each sample names a cubemap
/// VTF by [`cubemap_material_name`] (the same synthesis noclip's
/// `BSPFile.ts` cubemap pass performs), and shipped HL2 stores those
/// VTFs in the BSP pakfile (lump 40), not in the game VPKs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DCubemapSample {
    pub origin: [i32; 3],
    /// Resolution code: `0` = default (32 px), else `1 << (size - 1)`
    /// pixels per cubemap face edge. See [`DCubemapSample::pixel_size`].
    pub size: u8,
    pub pad: [u8; 3],
}

impl DCubemapSample {
    /// Baked cubemap face edge length in pixels:
    /// `size == 0 ? 32 : 1 << (size - 1)` (SDK `dcubemapsample_t`;
    /// default code 6 == 32 px, verified on shipped VTF headers —
    /// see the struct docs). Codes ≥ 33 would overflow a `u32` shift;
    /// shipped files use only 0 and 4, and such malformed codes
    /// saturate to [`u32::MAX`] instead of panicking.
    pub fn pixel_size(&self) -> u32 {
        if self.size == 0 {
            CUBEMAP_DEFAULT_PIXEL_SIZE
        } else {
            1u32.checked_shl(u32::from(self.size - 1))
                .unwrap_or(u32::MAX)
        }
    }

    /// Material name of this sample's baked cubemap; shorthand for
    /// [`cubemap_material_name`]`(map, self.origin, hdr)`.
    pub fn material_name(&self, map: &str, hdr: bool) -> String {
        cubemap_material_name(map, self.origin, hdr)
    }
}

/// Material name (no `.vtf` extension — callers append it, exactly as
/// for texdata material names) of the baked cubemap for a lump-42
/// sample at `origin`:
///
/// `materials/maps/<mapname>/c<x>_<y>_<z>`, with `.hdr` appended when
/// `hdr` is set — so the on-disk files are `…/c<x>_<y>_<z>.vtf` and
/// `…/c<x>_<y>_<z>.hdr.vtf` respectively. The HDR suffix is a *dot*
/// suffix (some docs write it loosely as "`_hdr`"); the dotted form
/// is what shipped pakfiles contain for every sample of
/// `d1_trainstation_01` and `d2_coast_01` (verified 2026-12-13). This
/// mirrors noclip's synthesis (`maps/${mapname}/c${x}_${y}_${z}${hdr ?
/// '.hdr' : ''}` in `BSPFile.ts`), with the `materials/` prefix added.
///
/// `<mapname>` is derived from the caller-supplied `map` argument —
/// the BSP itself does not store its own name: the last path
/// component (splitting on `/` and `\`, trailing separators ignored)
/// with any `.bsp` suffix stripped case-insensitively, lowercased.
/// So `"d1_trainstation_01"`, `"d1_trainstation_01.bsp"` and
/// `"hl2/maps/D1_Trainstation_01.BSP"` all yield
/// `materials/maps/d1_trainstation_01/c…`. Coordinates are the raw
/// signed integers (`-5360_-1771_26`), never zero-padded.
pub fn cubemap_material_name(map: &str, origin: [i32; 3], hdr: bool) -> String {
    let trimmed = map.trim_end_matches(['/', '\\']);
    let normalized = trimmed.replace('\\', "/");
    let last = normalized.rsplit('/').next().unwrap_or(&normalized);
    let last_bytes = last.as_bytes();
    let stem = if last.len() >= 4 && last_bytes[last.len() - 4..].eq_ignore_ascii_case(b".bsp") {
        // Slicing at the '.' of an ASCII ".bsp" suffix is always a
        // char boundary.
        &last[..last.len() - 4]
    } else {
        last
    };
    format!(
        "materials/maps/{}/c{}_{}_{}{}",
        stem.to_ascii_lowercase(),
        origin[0],
        origin[1],
        origin[2],
        if hdr { ".hdr" } else { "" }
    )
}

#[derive(Debug)]
pub struct BspFile<'a> {
    pub version: i32,
    pub lumps: [Lump; LUMP_COUNT],
    /// Header `mapRevision` (matches the worldspawn `mapversion` entity key).
    pub map_revision: i32,
    data: Cow<'a, [u8]>,
}

fn parse_bsp_inner<'b>(data: Cow<'b, [u8]>) -> Result<BspFile<'b>, BspError> {
    if data.len() < HEADER_SIZE {
        return Err(BspError::TooShort(data.len()));
    }
    let magic = [data[0], data[1], data[2], data[3]];
    if magic != *b"VBSP" {
        return Err(BspError::BadMagic(magic));
    }
    let version = i32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    if !matches!(version, 19..=21) {
        return Err(BspError::UnsupportedVersion(version));
    }
    let mut lumps = [Lump {
        offset: 0,
        length: 0,
        version: 0,
    }; LUMP_COUNT];
    for (i, lump) in lumps.iter_mut().enumerate() {
        let base = 8 + i * 16;
        let offset = read_i32_at(&data, base).unwrap_or(0);
        let length = read_i32_at(&data, base + 4).unwrap_or(0);
        let lump_version = read_i32_at(&data, base + 8).unwrap_or(0);
        // Checked in u64 so hostile i32s cannot wrap past the file size.
        let end_ok = offset >= 0
            && length >= 0
            && (offset as u64)
                .checked_add(length as u64)
                .is_some_and(|end| end <= data.len() as u64);
        if !end_ok {
            return Err(BspError::LumpOutOfBounds {
                lump: i,
                offset: offset as u32,
                length: length as u32,
                file_size: data.len(),
            });
        }
        *lump = Lump {
            offset: offset as u32,
            length: length as u32,
            version: lump_version as u32,
        };
    }
    let map_revision = read_i32_at(&data, 1032).unwrap_or(0);
    Ok(BspFile {
        version,
        lumps,
        map_revision,
        data,
    })
}

impl<'a> BspFile<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self, BspError> {
        parse_bsp_inner(Cow::Borrowed(data))
    }

    /// Like [`BspFile::parse`] but takes ownership of the backing bytes.
    pub fn parse_owned(data: Vec<u8>) -> Result<BspFile<'static>, BspError> {
        parse_bsp_inner(Cow::Owned(data))
    }

    /// The whole backing bytes.
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    pub fn lump_bytes(&self, index: usize) -> Result<&[u8], BspError> {
        if index >= LUMP_COUNT {
            return Err(BspError::LumpIndexOutOfRange(index));
        }
        let lump = &self.lumps[index];
        let start = lump.offset as usize;
        let end = start
            .checked_add(lump.length as usize)
            .ok_or(BspError::LumpOutOfBounds {
                lump: index,
                offset: lump.offset,
                length: lump.length,
                file_size: self.data.len(),
            })?;
        self.data.get(start..end).ok_or(BspError::LumpOutOfBounds {
            lump: index,
            offset: lump.offset,
            length: lump.length,
            file_size: self.data.len(),
        })
    }

    /// View a lump as typed records without copying.
    ///
    /// The record count is derived from the lump's actual byte length
    /// (which must be an exact multiple of the record size), so a
    /// malformed length errors instead of allocating or over-reading.
    /// The on-disk format is little-endian; all supported targets are
    /// little-endian (`docs/FORMATS.md` §1.1), and an alignment failure
    /// (a lump not 4-byte aligned in memory) is reported, not UB.
    fn typed_lump_slice<T>(&self, lump: usize) -> Result<&[T], BspError>
    where
        T: bytemuck::Pod,
    {
        if cfg!(not(target_endian = "little")) {
            return Err(BspError::InvalidLumpData {
                lump,
                message: "typed lump access requires a little-endian host".to_string(),
            });
        }
        let bytes = self.lump_bytes(lump)?;
        let record_size = std::mem::size_of::<T>();
        if record_size == 0 || bytes.len() % record_size != 0 {
            return Err(BspError::InvalidLumpLength {
                lump,
                length: bytes.len() as u32,
                record_size,
            });
        }
        bytemuck::try_cast_slice(bytes).map_err(|e| BspError::InvalidLumpData {
            lump,
            message: e.to_string(),
        })
    }

    /// Vertex positions (lump 3).
    pub fn vertices(&self) -> Result<&[DVertex], BspError> {
        self.typed_lump_slice(LUMP_VERTEXES)
    }

    /// Texture/lightmap info records (lump 6).
    pub fn tex_infos(&self) -> Result<&[TexInfo], BspError> {
        self.typed_lump_slice(LUMP_TEXINFO)
    }

    /// Texture data records (lump 2): dimensions + name-table index
    /// per distinct texture.
    pub fn tex_datas(&self) -> Result<&[TexData], BspError> {
        self.typed_lump_slice(LUMP_TEXDATA)
    }

    /// Texture-name string table (lump 44): one `i32` byte offset into
    /// lump 43 per entry, indexed by [`TexData::name_index`].
    pub fn texdata_string_table(&self) -> Result<&[i32], BspError> {
        self.typed_lump_slice(LUMP_TEXDATA_STRING_TABLE)
    }

    /// Texture-name string data (lump 43): concatenated NUL-terminated
    /// names at the offsets in [`BspFile::texdata_string_table`].
    pub fn texdata_string_data(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_TEXDATA_STRING_DATA)
    }

    /// Texture name for a string-table index (the second step of
    /// texinfo -> texdata -> name resolution):
    /// `texdata_string_table[index]` is a byte offset into lump 43,
    /// where a NUL-terminated name lives. The name is returned in its
    /// stored case (shipped names are uppercase ASCII, e.g.
    /// `CONCRETE/CONCRETEWALL071B`); callers lowercased it for material
    /// lookup. Out-of-range indexes/offsets, unterminated strings and
    /// non-UTF-8 bytes are [`BspError::InvalidTextureName`], never a
    /// panic.
    pub fn texture_name(&self, index: i32) -> Result<&str, BspError> {
        let invalid = |message: String| BspError::InvalidTextureName { index, message };
        let table = self.texdata_string_table()?;
        let entry = usize::try_from(index)
            .ok()
            .and_then(|i| table.get(i))
            .ok_or_else(|| {
                invalid(format!(
                    "string-table index out of range ({} entries)",
                    table.len()
                ))
            })?;
        let offset = usize::try_from(*entry)
            .map_err(|_| invalid(format!("string data offset {entry} is negative")))?;
        let data = self.texdata_string_data()?;
        let rest = data.get(offset..).ok_or_else(|| {
            invalid(format!(
                "string data offset {offset} out of range ({} bytes)",
                data.len()
            ))
        })?;
        let end = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| invalid("unterminated texture name".to_string()))?;
        std::str::from_utf8(&rest[..end])
            .map_err(|e| invalid(format!("texture name is not valid UTF-8: {e}")))
    }

    /// Convenience: texture name for a texdata record index (lump 2),
    /// resolving `texdata.name_index` through [`BspFile::texture_name`].
    pub fn texdata_texture_name(&self, texdata_index: i32) -> Result<&str, BspError> {
        let tex_datas = self.tex_datas()?;
        let texdata = usize::try_from(texdata_index)
            .ok()
            .and_then(|i| tex_datas.get(i))
            .ok_or_else(|| BspError::InvalidTextureName {
                index: texdata_index,
                message: format!("texdata index out of range ({} records)", tex_datas.len()),
            })?;
        self.texture_name(texdata.name_index)
    }

    /// Brush faces (lump 7). M1 uses the LDR faces lump; shipped v20
    /// files duplicate it as `FACES_HDR` (lump 58) at equal length.
    pub fn faces(&self) -> Result<&[DFace], BspError> {
        self.typed_lump_slice(LUMP_FACES)
    }

    /// Displacement infos (lump 26, 176-byte `ddispinfo_t` records).
    /// Empty when the map has no displacements (e.g. citadel maps).
    pub fn disp_infos(&self) -> Result<&[DDispInfo], BspError> {
        self.typed_lump_slice(LUMP_DISPINFO)
    }

    /// Displacement verts (lump 33, 20-byte `CDispVert` records),
    /// row-major per displacement starting at
    /// [`DDispInfo::disp_vert_start`].
    pub fn disp_verts(&self) -> Result<&[CDispVert], BspError> {
        self.typed_lump_slice(LUMP_DISP_VERTS)
    }

    /// Displacement triangle tags (lump 48, 2-byte `CDispTri`
    /// records), in grid tri-walk order starting at
    /// [`DDispInfo::disp_tri_start`]. Empty in maps without the lump;
    /// callers then emit all grid triangles.
    pub fn disp_tris(&self) -> Result<&[CDispTri], BspError> {
        self.typed_lump_slice(LUMP_DISP_TRIS)
    }

    /// Displacement lightmap alphas (lump 32, one byte per lightmap
    /// sample). Empty in all surveyed shipped HL2 maps.
    pub fn disp_lightmap_alphas(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_DISP_LIGHTMAP_ALPHAS)
    }

    /// Displacement lightmap sample positions (lump 34), raw bytes.
    /// Variable per-sample records keyed by
    /// [`DDispInfo::lightmap_sample_position_start`]; not decoded
    /// here (exact disp lightmap sampling is M7/M8 work).
    pub fn disp_lightmap_sample_positions(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_DISP_LIGHTMAP_SAMPLE_POSITIONS)
    }

    /// Lump 50 raw bytes under the M6 brief's "disp_multiblend" name.
    /// In shipped HL2 / SDK 2013 lump 50 is `LUMP_WATEROVERLAYS`
    /// (empty in every surveyed map) and no displacement-multiblend
    /// record layout exists for BSP v19/v20, so this returns the
    /// checked raw lump only — see [`BspFile::water_overlays`], the
    /// SDK-accurate name for the same bytes. For the actual
    /// newer-branch multiblend lump (63) see
    /// [`BspFile::disp_multiblend_v21`].
    pub fn disp_multiblend(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_WATEROVERLAYS)
    }

    /// Lump 63 raw bytes (`LUMP_DISP_MULTIBLEND`, BSP v21+ only;
    /// empty/absent in shipped HL2 v19/v20 maps). Raw only: the
    /// v21 record layout and its `ddispinfo_t` start index are
    /// branch-specific and not parsed for HL2 content. HL2 terrain
    /// blending reads [`CDispVert::blend_weight`] via
    /// [`BspFile::disp_blend_weights_for`] instead.
    pub fn disp_multiblend_v21(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_DISP_MULTIBLEND)
    }

    /// Water overlays (lump 50, SDK name for the same lump as
    /// [`BspFile::disp_multiblend`]); raw bytes, empty in shipped HL2.
    pub fn water_overlays(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_WATEROVERLAYS)
    }

    /// Overlay (decal) records (lump 45, 352-byte `doverlay_t`).
    /// Empty when the map has no overlays.
    pub fn overlays(&self) -> Result<&[DOVerlay], BspError> {
        self.typed_lump_slice(LUMP_OVERLAYS)
    }

    /// Cubemap samples (lump 42, 16-byte `dcubemapsample_t` records;
    /// `docs/FORMATS.md` §2.11). Empty when the map baked no cubemaps.
    /// Resolve a sample to its shipped VTF with
    /// [`cubemap_material_name`] (the caller supplies the map name —
    /// the BSP does not store it).
    pub fn cubemaps(&self) -> Result<&[DCubemapSample], BspError> {
        self.typed_lump_slice(LUMP_CUBEMAPS)
    }

    /// HDR view of the cubemap samples. Source 1 has **no separate
    /// HDR cubemap lump** — verified against the SDK lump enum
    /// (`bspfile.h`: `LUMP_CUBEMAPS = 42` is the only cubemap lump;
    /// the HDR twins 51/53/54/55/58 cover leaf-ambient index/lighting,
    /// face lighting, world lights and faces, never cubemaps) and
    /// against noclip (one `CUBEMAPS` lump, `.hdr` chosen purely by
    /// `usingHDR`). HDR selection is therefore a filename decision:
    /// [`cubemap_material_name`]`(map, origin, true)` appends `.hdr`
    /// to the same samples. This accessor exists for call-site
    /// symmetry with [`BspFile::lighting_hdr`] /
    /// [`BspFile::world_lights`] and returns the identical lump-42
    /// slice as [`BspFile::cubemaps`].
    pub fn cubemaps_hdr(&self) -> Result<&[DCubemapSample], BspError> {
        self.cubemaps()
    }

    /// Raw embedded pakfile bytes (lump 40, a ZIP archive). This is
    /// where shipped HL2 maps keep their baked cubemap VTFs (and
    /// other per-map content searched before the game VPKs,
    /// `docs/FORMATS.md` §13.1); ZIP decoding is left to callers.
    /// Empty in maps without a pakfile.
    pub fn pakfile(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_PAKFILE)
    }

    /// Checked sub-slice helper for displacement ranges: `start` +
    /// `count` must lie inside a lump of `total` entries.
    fn disp_range(
        lump: usize,
        what: &str,
        start: i32,
        count: usize,
        total: usize,
    ) -> Result<std::ops::Range<usize>, BspError> {
        let invalid = |message: String| BspError::InvalidLumpData { lump, message };
        let start = usize::try_from(start)
            .map_err(|_| invalid(format!("{what} start {start} is negative")))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| invalid(format!("{what} range {start}..+{count} overflows")))?;
        if end > total {
            return Err(invalid(format!(
                "{what} range {start}..{end} exceeds {total} entries in lump {lump}"
            )));
        }
        Ok(start..end)
    }

    /// This displacement's verts (lump 33 slice at
    /// [`DDispInfo::disp_vert_start`], `vert_count` long). Typed
    /// error on invalid power or an out-of-range start — never a
    /// panic.
    pub fn disp_verts_for(&self, info: &DDispInfo) -> Result<&[CDispVert], BspError> {
        let verts = self.disp_verts()?;
        let count = info.vert_count().ok_or_else(|| BspError::InvalidLumpData {
            lump: LUMP_DISPINFO,
            message: format!("invalid displacement power {}", info.power),
        })?;
        let range = Self::disp_range(
            LUMP_DISP_VERTS,
            "disp verts",
            info.disp_vert_start,
            count,
            verts.len(),
        )?;
        Ok(&verts[range])
    }

    /// This displacement's triangle tags (lump 48 slice at
    /// [`DDispInfo::disp_tri_start`], `tri_count` long). When lump 48
    /// is empty the result is an empty slice (caller falls back to
    /// emitting every grid triangle); when it is non-empty the range
    /// must fit or this is a typed error.
    pub fn disp_tris_for(&self, info: &DDispInfo) -> Result<&[CDispTri], BspError> {
        let tris = self.disp_tris()?;
        if tris.is_empty() {
            return Ok(&[]);
        }
        let count = info.tri_count().ok_or_else(|| BspError::InvalidLumpData {
            lump: LUMP_DISPINFO,
            message: format!("invalid displacement power {}", info.power),
        })?;
        let range = Self::disp_range(
            LUMP_DISP_TRIS,
            "disp tris",
            info.disp_tri_start,
            count,
            tris.len(),
        )?;
        Ok(&tris[range])
    }

    /// This displacement's lightmap alphas (lump 32 slice at
    /// [`DDispInfo::lightmap_alpha_start`], parent-face sample count
    /// long; see [`DDispInfo::lightmap_alpha_range`]). Empty lump 32
    /// yields an empty slice; a non-empty lump with a bad range (or
    /// a malformed face size) is a typed error.
    pub fn disp_lightmap_alphas_for(
        &self,
        info: &DDispInfo,
        face: &DFace,
    ) -> Result<&[u8], BspError> {
        let alphas = self.disp_lightmap_alphas()?;
        if alphas.is_empty() {
            return Ok(&[]);
        }
        let range = info
            .lightmap_alpha_range(face)
            .ok_or_else(|| BspError::InvalidLumpData {
                lump: LUMP_DISPINFO,
                message: format!(
                    "invalid lightmap alpha start/size (start {}, face size {:?})",
                    info.lightmap_alpha_start,
                    face.lightmap_size()
                ),
            })?;
        if range.end > alphas.len() {
            return Err(BspError::InvalidLumpData {
                lump: LUMP_DISP_LIGHTMAP_ALPHAS,
                message: format!(
                    "disp lightmap alphas range {}..{} exceeds {} bytes",
                    range.start,
                    range.end,
                    alphas.len()
                ),
            });
        }
        Ok(&alphas[range])
    }

    /// Per-vertex terrain-blend weights for one displacement:
    /// [`CDispVert::blend_weight`] over the displacement's grid
    /// verts (row-major, `vert_count` long, from
    /// [`BspFile::disp_verts_for`]). Every weight is in `[0, 1]`.
    /// Typed error on invalid power / out-of-range vert start
    /// (same conditions as [`BspFile::disp_verts_for`]).
    pub fn disp_blend_weights_for(&self, info: &DDispInfo) -> Result<Vec<f32>, BspError> {
        Ok(self
            .disp_verts_for(info)?
            .iter()
            .map(CDispVert::blend_weight)
            .collect())
    }

    /// Raw LDR lighting lump (lump 8): `ColorRGBExp32` luxels
    /// addressed by [`DFace::lightofs`]. Bounds-checked via the lump
    /// directory, but not decoded here — callers decode (and must
    /// bounds-check each face's `lightofs` block themselves).
    pub fn lighting(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_LIGHTING)
    }

    /// Raw HDR lighting lump (lump 53), same encoding as
    /// [`BspFile::lighting`]. Empty in v19 maps; prefer it over the
    /// LDR lump when non-empty (`docs/FORMATS.md` §1.2 HDR rule).
    pub fn lighting_hdr(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_LIGHTING_HDR)
    }

    /// Edge vertex-index pairs (lump 12).
    pub fn edges(&self) -> Result<&[DEdge], BspError> {
        self.typed_lump_slice(LUMP_EDGES)
    }

    /// Signed surfedge references (lump 13): index into [`BspFile::edges`],
    /// sign selects direction (`>= 0` forward, `< 0` reversed).
    pub fn surf_edges(&self) -> Result<&[i32], BspError> {
        self.typed_lump_slice(LUMP_SURFEDGES)
    }

    /// Brush models (lump 14); model 0 is the worldspawn.
    pub fn models(&self) -> Result<&[DModel], BspError> {
        self.typed_lump_slice(LUMP_MODELS)
    }

    /// Planes (lump 1, 20-byte `dplane_t` records).
    pub fn planes(&self) -> Result<&[DPlane], BspError> {
        self.typed_lump_slice(LUMP_PLANES)
    }

    /// BSP nodes (lump 5, 32-byte `dnode_t` records).
    pub fn nodes(&self) -> Result<&[DNode], BspError> {
        self.typed_lump_slice(LUMP_NODES)
    }

    /// Leaves (lump 10), normalised to the common [`DLeaf`] prefix.
    ///
    /// Keyed off the lump `version` field (not the container
    /// version): version 1 = 32-byte records (v20 maps), version 0 =
    /// 56-byte records with an inline ambient cube (v19 maps). Any
    /// other version, or a length that is not a multiple of the
    /// version's stride, is a typed error — never a panic. This is
    /// the one accessor that returns owned records: the two strides
    /// share only a 30-byte prefix, so no single Pod slice views both.
    pub fn leaves(&self) -> Result<Vec<DLeaf>, BspError> {
        let bytes = self.lump_bytes(LUMP_LEAVES)?;
        let version = self.lumps[LUMP_LEAVES].version;
        let stride: usize = match version {
            0 => 56,
            1 => 32,
            other => {
                return Err(BspError::InvalidLumpData {
                    lump: LUMP_LEAVES,
                    message: format!("unsupported leaf lump version {other}"),
                });
            }
        };
        if bytes.len() % stride != 0 {
            return Err(BspError::InvalidLumpLength {
                lump: LUMP_LEAVES,
                length: bytes.len() as u32,
                record_size: stride,
            });
        }
        let mut leaves = Vec::with_capacity(bytes.len() / stride);
        for rec in bytes.chunks_exact(stride) {
            let u16_at = |off: usize| u16::from_le_bytes([rec[off], rec[off + 1]]);
            let i16_at = |off: usize| i16::from_le_bytes([rec[off], rec[off + 1]]);
            leaves.push(DLeaf {
                contents: i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]),
                cluster: i16_at(4),
                area_flags: u16_at(6),
                mins: [i16_at(8), i16_at(10), i16_at(12)],
                maxs: [i16_at(14), i16_at(16), i16_at(18)],
                first_leafface: u16_at(20),
                num_leaffaces: u16_at(22),
                first_leafbrush: u16_at(24),
                num_leafbrushes: u16_at(26),
                leaf_water_data_id: i16_at(28),
            });
        }
        Ok(leaves)
    }

    /// Leaf water data (lump 36, 12-byte `dleafwaterdata_t` records).
    /// Empty when the map has no water leaf volumes. A length that is not
    /// a multiple of 12 is a typed [`BspError::InvalidLumpLength`].
    pub fn leaf_water_data(&self) -> Result<Vec<DLeafWaterData>, BspError> {
        let bytes = self.lump_bytes(LUMP_LEAFWATERDATA)?;
        if bytes.len() % 12 != 0 {
            return Err(BspError::InvalidLumpLength {
                lump: LUMP_LEAFWATERDATA,
                length: bytes.len() as u32,
                record_size: 12,
            });
        }
        let mut out = Vec::with_capacity(bytes.len() / 12);
        for rec in bytes.chunks_exact(12) {
            let f32_at = |off: usize| {
                f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]])
            };
            out.push(DLeafWaterData {
                surface_z: f32_at(0),
                min_z: f32_at(4),
                surface_texinfo: i16::from_le_bytes([rec[8], rec[9]]),
                pad: i16::from_le_bytes([rec[10], rec[11]]),
            });
        }
        Ok(out)
    }

    /// Visibility lump (lump 4): cluster count, PVS/PAS row offsets and
    /// the RLE stream. Parsed once; invalid header counts/offsets are
    /// typed errors.
    pub fn visibility_lump(&self) -> Result<VisLump, BspError> {
        VisLump::parse(self.lump_bytes(LUMP_VISIBILITY)?)
    }

    /// World lights (lump 54 HDR preferred, else lump 15), normalised
    /// to owned [`DWorldLight`] records like [`BspFile::leaves`]: the
    /// lump version selects the stride (v0 = 88 bytes, v1 = 100 bytes
    /// with a shadow-cast offset after `normal`). An unknown version
    /// or a length that is not a multiple of the stride is a typed
    /// error naming the chosen lump — never a panic. Empty lumps
    /// yield an empty vec. These records feed prop/dynamic lighting
    /// later; the world builder currently only counts them.
    pub fn world_lights(&self) -> Result<Vec<DWorldLight>, BspError> {
        let hdr = self.lump_bytes(LUMP_WORLDLIGHTS_HDR)?;
        let (lump, bytes) = if hdr.is_empty() {
            (LUMP_WORLDLIGHTS, self.lump_bytes(LUMP_WORLDLIGHTS)?)
        } else {
            (LUMP_WORLDLIGHTS_HDR, hdr)
        };
        let version = self.lumps[lump].version;
        let stride: usize = match version {
            0 => 88,
            1 => 100,
            other => {
                return Err(BspError::InvalidLumpData {
                    lump,
                    message: format!("unsupported worldlight lump version {other}"),
                });
            }
        };
        if bytes.len() % stride != 0 {
            return Err(BspError::InvalidLumpLength {
                lump,
                length: bytes.len() as u32,
                record_size: stride,
            });
        }
        let f32_at = |rec: &[u8], off: usize| {
            f32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]])
        };
        let i32_at = |rec: &[u8], off: usize| {
            i32::from_le_bytes([rec[off], rec[off + 1], rec[off + 2], rec[off + 3]])
        };
        let mut lights = Vec::with_capacity(bytes.len() / stride);
        for rec in bytes.chunks_exact(stride) {
            let vec3_at =
                |off: usize| [f32_at(rec, off), f32_at(rec, off + 4), f32_at(rec, off + 8)];
            let (shadow_cast_offset, base) = if version == 1 {
                (vec3_at(36), 48usize)
            } else {
                ([0.0; 3], 36usize)
            };
            lights.push(DWorldLight {
                origin: vec3_at(0),
                intensity: vec3_at(12),
                normal: vec3_at(24),
                shadow_cast_offset,
                cluster: i32_at(rec, base),
                light_type: i32_at(rec, base + 4),
                style: i32_at(rec, base + 8),
                stopdot: f32_at(rec, base + 12),
                stopdot2: f32_at(rec, base + 16),
                exponent: f32_at(rec, base + 20),
                radius: f32_at(rec, base + 24),
                constant_attn: f32_at(rec, base + 28),
                linear_attn: f32_at(rec, base + 32),
                quadratic_attn: f32_at(rec, base + 36),
                flags: i32_at(rec, base + 40),
                texinfo: i32_at(rec, base + 44),
                owner: i32_at(rec, base + 48),
            });
        }
        Ok(lights)
    }

    /// Per-leaf face indices (lump 16, `u16` per entry): leaf `i`
    /// lists faces `first_leafface..first_leafface + num_leaffaces`
    /// here (see [`DLeaf::first_leafface`]).
    pub fn leaf_faces(&self) -> Result<&[u16], BspError> {
        self.typed_lump_slice(LUMP_LEAFFACES)
    }

    /// Brushes (lump 18, 12-byte `dbrush_t` records) — the Source 1
    /// collision volumes. Lump 9 is OCCLUSION, not CLIPNODES, in
    /// shipped files, so there is no clipnode accessor.
    pub fn brushes(&self) -> Result<&[DBrush], BspError> {
        self.typed_lump_slice(LUMP_BRUSHES)
    }

    /// Brush sides (lump 19, 8-byte `dbrushside_t` records).
    pub fn brush_sides(&self) -> Result<&[DBrushSide], BspError> {
        self.typed_lump_slice(LUMP_BRUSHSIDES)
    }

    /// Per-leaf brush indices (lump 17, `u16` per entry): leaf `i`
    /// lists brushes `first_leafbrush..first_leafbrush +
    /// num_leafbrushes` here. This is how brushes are assigned to
    /// the model whose node tree reaches the leaf.
    pub fn leaf_brushes(&self) -> Result<&[u16], BspError> {
        self.typed_lump_slice(LUMP_LEAFBRUSHES)
    }

    /// Raw entity-lump text (UTF-8-ish ASCII KeyValues).
    pub fn entities_raw(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(LUMP_ENTITIES)
    }

    /// Entities parsed via `asset-kv`. The lump is a sequence of
    /// `{ ... }` blocks; see [`EntityEntry`] for accessors.
    pub fn entities(&self) -> Result<Vec<EntityEntry>, BspError> {
        let raw = self.entities_raw()?;
        let text = String::from_utf8_lossy(raw);
        let doc = asset_kv::parse(&text)?;
        // The entity lump is a sequence of anonymous `{ ... }` blocks,
        // which asset-kv surfaces via `KvDocument::entities()`. A flat
        // document (no blocks) is treated as a single entity.
        let mut entities: Vec<EntityEntry> = doc
            .entities()
            .cloned()
            .map(|fields| EntityEntry { fields })
            .collect();
        if entities.is_empty() && !doc.root.entries.is_empty() {
            entities.push(EntityEntry {
                fields: doc.root_object().clone(),
            });
        }
        Ok(entities)
    }

    /// Parsed game lump (lump 35), resolving sub-lump `fileofs` values
    /// absolutely from the start of the file. An empty lump 35 yields an
    /// empty [`GameLump`].
    pub fn game_lump(&self) -> Result<GameLump<'_>, BspError> {
        let lump = &self.lumps[LUMP_GAME_LUMP];
        if lump.length == 0 {
            return Ok(GameLump::default());
        }
        GameLump::parse_absolute(&self.data, lump.offset as usize)
    }

    /// Static props from the game lump, if present. Branch-sensitive
    /// versions (v7+) are selected using this file's BSP version.
    pub fn static_props(&self) -> Result<Option<StaticProps>, BspError> {
        let gl = self.game_lump()?;
        match gl.static_props_entry() {
            Some(e) => Ok(Some(StaticProps::parse_for_bsp_version(
                e.data,
                e.version,
                self.version,
            )?)),
            None => Ok(None),
        }
    }

    /// Detail props from the game lump, if present.
    pub fn detail_props(&self) -> Result<Option<DetailProps>, BspError> {
        let gl = self.game_lump()?;
        match gl.detail_props_entry() {
            Some(e) => Ok(Some(DetailProps::parse(e.data, e.version)?)),
            None => Ok(None),
        }
    }

    /// Detail-prop lighting (`tlpd`/`dplt`, or HDR `hlpd`/`dplh` when
    /// `hdr` is set) from the game lump, if present.
    pub fn detail_lighting(&self, hdr: bool) -> Result<Option<DetailPropLighting>, BspError> {
        let gl = self.game_lump()?;
        match gl.detail_lighting_entry(hdr) {
            Some(e) => Ok(Some(DetailPropLighting::parse(e.data, e.version)?)),
            None => Ok(None),
        }
    }
}

/// Parsed visibility lump (lump 4, `dvis_t` + RLE stream; shipped layout
/// verified in `docs/FORMATS.md` §5).
///
/// Header: `i32 num_clusters`, then `num_clusters` pairs of `i32`
/// `(pvs_offset, pas_offset)` relative to the lump start. Each row is an
/// RLE stream of `(num_clusters + 7) / 8` output bytes:
/// - a non-zero byte emits that byte's 8 cluster bits (LSB = lower
///   cluster id);
/// - a zero byte is followed by a count byte `c` and emits `c` zero
///   bytes (skipping `8 * c` clusters).
///
/// A row offset of 0 means "every cluster visible" (no stored row). The
/// PAS (potentially audible set) offsets are kept for completeness; the
/// renderer only consumes PVS rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisLump {
    num_clusters: usize,
    pvs_offsets: Vec<u32>,
    pas_offsets: Vec<u32>,
    data: Vec<u8>,
}

impl VisLump {
    /// Parse the raw lump-4 bytes. Empty input yields an empty lump
    /// (`num_clusters == 0`). Negative cluster counts, truncated headers,
    /// out-of-range row offsets and malformed RLE rows are typed errors.
    pub fn parse(bytes: &[u8]) -> Result<Self, BspError> {
        let invalid = |message: String| BspError::InvalidLumpData {
            lump: LUMP_VISIBILITY,
            message,
        };
        if bytes.is_empty() {
            return Ok(Self {
                num_clusters: 0,
                pvs_offsets: Vec::new(),
                pas_offsets: Vec::new(),
                data: Vec::new(),
            });
        }
        if bytes.len() < 4 {
            return Err(invalid(format!(
                "visibility header truncated: {} bytes",
                bytes.len()
            )));
        }
        let raw_clusters = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let num_clusters = usize::try_from(raw_clusters)
            .map_err(|_| invalid(format!("negative cluster count {raw_clusters}")))?;
        let header_len = 4usize
            .checked_add(
                num_clusters
                    .checked_mul(8)
                    .ok_or_else(|| invalid("cluster table length overflows".to_string()))?,
            )
            .ok_or_else(|| invalid("cluster table length overflows".to_string()))?;
        if bytes.len() < header_len {
            return Err(invalid(format!(
                "visibility header truncated: need {header_len} bytes for {num_clusters} clusters, have {}",
                bytes.len()
            )));
        }
        let mut pvs_offsets = Vec::with_capacity(num_clusters);
        let mut pas_offsets = Vec::with_capacity(num_clusters);
        for i in 0..num_clusters {
            let base = 4 + i * 8;
            let pvs = i32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]);
            let pas = i32::from_le_bytes([
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            if pvs < 0 || pas < 0 {
                return Err(invalid(format!(
                    "cluster {i} has negative row offset (pvs {pvs}, pas {pas})"
                )));
            }
            pvs_offsets.push(pvs as u32);
            pas_offsets.push(pas as u32);
        }
        let lump = Self {
            num_clusters,
            pvs_offsets,
            pas_offsets,
            data: bytes.to_vec(),
        };
        // Validate every stored row once, so `pvs_row` never surprises a
        // render loop with corrupt offsets (offset 0 = all visible).
        for cluster in 0..num_clusters {
            let offset = lump.pvs_offsets[cluster] as usize;
            if offset != 0 && offset >= bytes.len() {
                return Err(invalid(format!(
                    "cluster {cluster} pvs offset {offset} out of bounds ({} bytes)",
                    bytes.len()
                )));
            }
            // Validate decodability of non-zero rows (cheap: rows are small).
            let _ = lump.decode_row(lump.pvs_offsets[cluster])?;
        }
        Ok(lump)
    }

    pub fn num_clusters(&self) -> usize {
        self.num_clusters
    }

    pub fn pvs_offset(&self, cluster: usize) -> Option<u32> {
        self.pvs_offsets.get(cluster).copied()
    }

    pub fn pas_offset(&self, cluster: usize) -> Option<u32> {
        self.pas_offsets.get(cluster).copied()
    }

    /// True when `cluster`'s PVS row is the special offset-0 "all
    /// clusters visible" marker.
    pub fn pvs_all_visible(&self, cluster: usize) -> Option<bool> {
        self.pvs_offsets.get(cluster).map(|&offset| offset == 0)
    }

    /// Row length in bytes (`ceil(num_clusters / 8)`).
    pub fn row_bytes(&self) -> usize {
        self.num_clusters.div_ceil(8)
    }

    /// Decode the PVS row for `cluster`: `Ok(None)` when the row is
    /// "all clusters visible" (offset 0), otherwise `Ok(Some(bytes))`
    /// with one bit per cluster, LSB-first, `row_bytes()` bytes long.
    pub fn pvs_row(&self, cluster: usize) -> Result<Option<Vec<u8>>, BspError> {
        let offset =
            self.pvs_offsets
                .get(cluster)
                .copied()
                .ok_or_else(|| BspError::InvalidLumpData {
                    lump: LUMP_VISIBILITY,
                    message: format!("cluster {cluster} out of range (max {})", self.num_clusters),
                })?;
        self.decode_row(offset)
    }

    /// Decode a raw PAS row (same RLE encoding as PVS).
    pub fn pas_row(&self, cluster: usize) -> Result<Option<Vec<u8>>, BspError> {
        let offset =
            self.pas_offsets
                .get(cluster)
                .copied()
                .ok_or_else(|| BspError::InvalidLumpData {
                    lump: LUMP_VISIBILITY,
                    message: format!("cluster {cluster} out of range (max {})", self.num_clusters),
                })?;
        self.decode_row(offset)
    }

    fn decode_row(&self, offset: u32) -> Result<Option<Vec<u8>>, BspError> {
        let invalid = |message: String| BspError::InvalidLumpData {
            lump: LUMP_VISIBILITY,
            message,
        };
        if offset == 0 {
            return Ok(None);
        }
        let row_bytes = self.row_bytes();
        if row_bytes == 0 {
            return Ok(Some(Vec::new()));
        }
        let mut out = Vec::with_capacity(row_bytes);
        let mut pos = offset as usize;
        while out.len() < row_bytes {
            let Some(&b) = self.data.get(pos) else {
                return Err(invalid(format!(
                    "visibility row at offset {offset} truncated after {} of {row_bytes} bytes",
                    out.len()
                )));
            };
            pos += 1;
            if b != 0 {
                out.push(b);
            } else {
                let Some(&run) = self.data.get(pos) else {
                    return Err(invalid(format!(
                        "visibility row at offset {offset} truncated in zero run"
                    )));
                };
                pos += 1;
                if run == 0 {
                    return Err(invalid(format!(
                        "visibility row at offset {offset} has a zero-length zero run"
                    )));
                }
                let remaining = row_bytes - out.len();
                out.extend(std::iter::repeat_n(0u8, usize::from(run).min(remaining)));
            }
        }
        Ok(Some(out))
    }
}

/// One entity from the entity lump: its ordered key/value fields.
#[derive(Debug, Clone, PartialEq)]
pub struct EntityEntry {
    pub fields: KvObject,
}

fn parse_vec3(s: &str) -> Option<[f32; 3]> {
    let mut it = s.split_whitespace();
    let x: f32 = it.next()?.trim().parse().ok()?;
    let y: f32 = it.next()?.trim().parse().ok()?;
    let z: f32 = it.next()?.trim().parse().ok()?;
    Some([x, y, z])
}

impl EntityEntry {
    pub fn get(&self, key: &str) -> Option<&KvValue> {
        self.fields.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.fields.get_str(key)
    }

    pub fn classname(&self) -> Option<&str> {
        self.fields.get_str("classname")
    }

    pub fn targetname(&self) -> Option<&str> {
        self.fields.get_str("targetname")
    }

    /// Parsed `origin` (`"x y z"`), if present and well-formed.
    pub fn origin(&self) -> Option<[f32; 3]> {
        self.fields.get_str("origin").and_then(parse_vec3)
    }

    /// Parsed `angles` (`"pitch yaw roll"`, degrees), if present.
    pub fn angles(&self) -> Option<[f32; 3]> {
        self.fields.get_str("angles").and_then(parse_vec3)
    }
}

/// One entry of `LUMP_GAME_LUMP` (index 35).
#[derive(Debug, Clone, Copy)]
pub struct GameLumpEntry<'a> {
    pub id: [u8; 4],
    pub flags: u16,
    pub version: u16,
    pub data: &'a [u8],
}

impl<'a> GameLumpEntry<'a> {
    pub fn id_str(&self) -> String {
        String::from_utf8_lossy(&self.id).to_string()
    }

    pub fn is_compressed(&self) -> bool {
        self.flags & 1 != 0
    }
}

struct RawGameEntry {
    id: [u8; 4],
    flags: u16,
    version: u16,
    fileofs: i32,
    filelen: i32,
}

fn read_game_header(
    bytes: &[u8],
    header_offset: usize,
    context: &'static str,
) -> Result<(Vec<RawGameEntry>, usize), BspError> {
    if header_offset > bytes.len() {
        return Err(BspError::Truncated {
            context: context.to_string(),
            needed: 4,
            available: 0,
        });
    }
    let mut cur = Cursor {
        data: bytes,
        pos: header_offset,
        context,
    };
    let count = cur.i32()?;
    if count < 0 {
        return Err(BspError::GameLump(format!(
            "negative sub-lump count {count}"
        )));
    }
    let count_usize = count as usize;
    let header_size = 4usize
        .checked_add(count_usize.checked_mul(16).ok_or_else(|| {
            BspError::GameLump("sub-lump count overflows header size".to_string())
        })?)
        .ok_or_else(|| BspError::GameLump("sub-lump count overflows header size".to_string()))?;
    if header_size > bytes.len() - header_offset {
        return Err(BspError::Truncated {
            context: context.to_string(),
            needed: header_size,
            available: bytes.len(),
        });
    }
    let mut raw = Vec::with_capacity(count_usize);
    for _ in 0..count_usize {
        let id_bytes = cur.take(4)?;
        let id = [id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]];
        raw.push(RawGameEntry {
            id,
            flags: cur.u16()?,
            version: cur.u16()?,
            fileofs: cur.i32()?,
            filelen: cur.i32()?,
        });
    }
    Ok((raw, header_size))
}

fn build_game_lump<'a>(
    raw: Vec<RawGameEntry>,
    resolve: &dyn Fn(&RawGameEntry) -> Result<&'a [u8], BspError>,
) -> Result<GameLump<'a>, BspError> {
    let mut entries = Vec::with_capacity(raw.len());
    for r in &raw {
        if r.flags & 1 != 0 {
            // LZMA-compressed sub-lumps (newer branches): unsupported here
            // rather than guessed at. Documented limitation.
            return Err(BspError::GameLump(format!(
                "compressed sub-lump unsupported: {}",
                String::from_utf8_lossy(&r.id)
            )));
        }
        entries.push(GameLumpEntry {
            id: r.id,
            flags: r.flags,
            version: r.version,
            data: resolve(r)?,
        });
    }
    Ok(GameLump { entries })
}

/// Parsed game lump: sub-lumps addressed by 4CC.
#[derive(Debug, Clone, Default)]
pub struct GameLump<'a> {
    pub entries: Vec<GameLumpEntry<'a>>,
}

impl<'a> GameLump<'a> {
    /// Parse lump-35 bytes standalone.
    ///
    /// Sub-lump `fileofs` values are absolute from file start in real
    /// files, so standalone parsing infers the lump's file offset: offsets
    /// are first tried as lump-relative, then relative to
    /// `first_fileofs - header_size` (vbsp writes the first payload
    /// immediately after the header). Prefer
    /// [`BspFile::game_lump`] for real files, which resolves absolutely.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, BspError> {
        let (raw, header_size) = read_game_header(bytes, 0, "game lump header")?;
        if raw.is_empty() {
            return Ok(GameLump::default());
        }
        let fits = |base: i64| -> bool {
            raw.iter().all(|r| {
                let start = i64::from(r.fileofs) - base;
                let len = i64::from(r.filelen);
                start >= 0
                    && len >= 0
                    && (start as u64)
                        .checked_add(len as u64)
                        .is_some_and(|end| end <= bytes.len() as u64)
            })
        };
        let base: i64 = if fits(0) {
            0
        } else {
            let first = i64::from(raw[0].fileofs);
            let inferred = first - header_size as i64;
            if inferred >= 0 && fits(inferred) {
                inferred
            } else {
                let r = &raw[0];
                return Err(BspError::GameLump(format!(
                    "sub-lump {} out of bounds: offset {} len {} (lump {} bytes)",
                    String::from_utf8_lossy(&r.id),
                    r.fileofs,
                    r.filelen,
                    bytes.len()
                )));
            }
        };
        build_game_lump(raw, &|r| {
            let start = (i64::from(r.fileofs) - base) as usize;
            let len = r.filelen as usize;
            bytes.get(start..start.saturating_add(len)).ok_or_else(|| {
                BspError::GameLump(format!(
                    "sub-lump {} out of bounds",
                    String::from_utf8_lossy(&r.id)
                ))
            })
        })
    }

    /// Parse lump 35 out of a whole file, resolving `fileofs` absolutely.
    pub fn parse_absolute(file: &'a [u8], lump_offset: usize) -> Result<Self, BspError> {
        let (raw, _) = read_game_header(file, lump_offset, "game lump header")?;
        build_game_lump(raw, &|r| {
            if r.fileofs < 0 || r.filelen < 0 {
                return Err(BspError::GameLump(format!(
                    "sub-lump {} has negative offset/length",
                    String::from_utf8_lossy(&r.id)
                )));
            }
            let start = r.fileofs as usize;
            let end = start.checked_add(r.filelen as usize).ok_or_else(|| {
                BspError::GameLump(format!(
                    "sub-lump {} range overflows",
                    String::from_utf8_lossy(&r.id)
                ))
            })?;
            file.get(start..end).ok_or_else(|| {
                BspError::GameLump(format!(
                    "sub-lump {} out of bounds: offset {} len {} file {}",
                    String::from_utf8_lossy(&r.id),
                    r.fileofs,
                    r.filelen,
                    file.len()
                ))
            })
        })
    }

    pub fn entry(&self, id: &[u8; 4]) -> Option<&GameLumpEntry<'a>> {
        self.entries.iter().find(|e| &e.id == id)
    }

    pub fn entry_any(&self, ids: &[[u8; 4]]) -> Option<&GameLumpEntry<'a>> {
        ids.iter().find_map(|id| self.entry(id))
    }

    pub fn static_props_entry(&self) -> Option<&GameLumpEntry<'a>> {
        self.entry_any(&[GAME_LUMP_STATIC_PROPS_LEGACY, GAME_LUMP_STATIC_PROPS_MODERN])
    }

    pub fn detail_props_entry(&self) -> Option<&GameLumpEntry<'a>> {
        self.entry_any(&[GAME_LUMP_DETAIL_PROPS_LEGACY, GAME_LUMP_DETAIL_PROPS_MODERN])
    }

    pub fn detail_lighting_entry(&self, hdr: bool) -> Option<&GameLumpEntry<'a>> {
        if hdr {
            self.entry_any(&[
                GAME_LUMP_DETAIL_LIGHTING_HDR_LEGACY,
                GAME_LUMP_DETAIL_LIGHTING_HDR_MODERN,
            ])
        } else {
            self.entry_any(&[
                GAME_LUMP_DETAIL_LIGHTING_LEGACY,
                GAME_LUMP_DETAIL_LIGHTING_MODERN,
            ])
        }
    }

    /// Typed static props (HL2-branch layout; see [`BspFile::static_props`]
    /// for BSP-version-aware v7 parsing).
    pub fn static_props(&self) -> Result<Option<StaticProps>, BspError> {
        match self.static_props_entry() {
            Some(e) => Ok(Some(StaticProps::parse(e.data, e.version)?)),
            None => Ok(None),
        }
    }

    pub fn detail_props(&self) -> Result<Option<DetailProps>, BspError> {
        match self.detail_props_entry() {
            Some(e) => Ok(Some(DetailProps::parse(e.data, e.version)?)),
            None => Ok(None),
        }
    }

    pub fn detail_lighting(&self, hdr: bool) -> Result<Option<DetailPropLighting>, BspError> {
        match self.detail_lighting_entry(hdr) {
            Some(e) => Ok(Some(DetailPropLighting::parse(e.data, e.version)?)),
            None => Ok(None),
        }
    }
}

/// One static prop instance: the v6 record fields, with later-branch
/// fields defaulted (v4: `forced_fade_scale` 1.0, DX levels 0; mirroring
/// the SDK's V4→current conversion defaults).
#[derive(Debug, Clone, PartialEq)]
pub struct StaticProp {
    pub origin: [f32; 3],
    /// QAngle degrees (pitch, yaw, roll).
    pub angles: [f32; 3],
    /// Index into [`StaticProps::dict`].
    pub prop_type: u16,
    pub first_leaf: u16,
    pub leaf_count: u16,
    pub solid: u8,
    /// v7+ widens this to u32 on BSP 19/20; here it is always the full value.
    pub flags: u32,
    pub skin: i32,
    pub fade_min_dist: f32,
    pub fade_max_dist: f32,
    /// Only meaningful when `flags & 0x02`; otherwise unwritten garbage.
    pub lighting_origin: [f32; 3],
    pub forced_fade_scale: f32,
    pub min_dx_level: u16,
    pub max_dx_level: u16,
    /// v7 (BSP 19/20) lightmap resolution; zero for older versions.
    pub lightmap_resolution: [u16; 2],
    /// v7 (BSP 21/22) diffuse modulation RGBA; white for older versions.
    pub diffuse_modulation: u32,
    /// v9+ (BSP 21/22): not parsed (unsupported versions error); kept for
    /// the superset shape.
    pub disable_x360: u32,
    /// v10+ flags extension; unsupported, kept for the superset shape.
    pub flags_ex: u32,
    /// v11+ uniform scale; 1.0 for all supported versions.
    pub uniform_scale: f32,
}

impl StaticProp {
    pub fn uses_lighting_origin(&self) -> bool {
        self.flags & 0x02 != 0
    }

    pub fn usable_lighting_origin(&self) -> Option<[f32; 3]> {
        if self.uses_lighting_origin() {
            Some(self.lighting_origin)
        } else {
            None
        }
    }

    /// This prop's leaf indices within the lump's leaf array, if in range.
    pub fn leaves<'s>(&self, all: &'s [u16]) -> &'s [u16] {
        let start = self.first_leaf as usize;
        let end = start.saturating_add(self.leaf_count as usize);
        all.get(start..end).unwrap_or(&[])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct StaticProps {
    pub version: u16,
    /// Model paths (128-byte fixed slots in the file).
    pub dict: Vec<String>,
    pub leaves: Vec<u16>,
    pub props: Vec<StaticProp>,
}

impl StaticProps {
    /// Parse with the HL2/BSP-19-20 branch layout (v4–v7).
    pub fn parse(data: &[u8], version: u16) -> Result<Self, BspError> {
        Self::parse_for_bsp_version(data, version, 20)
    }

    /// Parse selecting the v7 extension layout by BSP version:
    /// BSP 19/20 (TF2): u32 flags + lightmap resolution (stride 72);
    /// BSP 21/22: diffuse-modulation u32 (stride 68).
    /// v8+ layouts are not verifiable against HL2 content and are
    /// rejected with [`BspError::UnsupportedGameVersion`] rather than
    /// guessed. The parser also requires the records to consume the
    /// sub-lump exactly.
    pub fn parse_for_bsp_version(
        data: &[u8],
        version: u16,
        bsp_version: i32,
    ) -> Result<Self, BspError> {
        let stride: usize = match (version, bsp_version) {
            (4, _) => 56,
            (5, _) => 60,
            (6, _) => 64,
            (7, 19 | 20) => 72,
            (7, 21 | 22) => 68,
            _ => {
                return Err(BspError::UnsupportedGameVersion {
                    id: "prps/sprp".to_string(),
                    version,
                });
            }
        };
        let mut cur = Cursor::new(data, "prps");
        let dict_count = cur.u32()?;
        checked_count("prps dict", dict_count, 128, cur.remaining())?;
        let mut dict = Vec::with_capacity(dict_count as usize);
        for _ in 0..dict_count {
            let slot = cur.take(128)?;
            dict.push(read_name_slot(slot));
        }
        let leaf_count = cur.u32()?;
        checked_count("prps leaves", leaf_count, 2, cur.remaining())?;
        let mut leaves = Vec::with_capacity(leaf_count as usize);
        for _ in 0..leaf_count {
            leaves.push(cur.u16()?);
        }
        let prop_count = cur.u32()?;
        let props_bytes = checked_count("prps props", prop_count, stride, cur.remaining())?;
        if props_bytes != cur.remaining() {
            return Err(BspError::GameLump(format!(
                "prps size mismatch: {prop_count} props x {stride} = {props_bytes}, {} bytes remain",
                cur.remaining()
            )));
        }
        let mut props = Vec::with_capacity(prop_count as usize);
        for _ in 0..prop_count {
            props.push(Self::parse_prop(&mut cur, version, bsp_version)?);
        }
        Ok(StaticProps {
            version,
            dict,
            leaves,
            props,
        })
    }

    fn parse_prop(
        cur: &mut Cursor,
        version: u16,
        bsp_version: i32,
    ) -> Result<StaticProp, BspError> {
        let mut prop = StaticProp {
            origin: cur.vec3()?,
            angles: cur.vec3()?,
            prop_type: cur.u16()?,
            first_leaf: cur.u16()?,
            leaf_count: cur.u16()?,
            solid: cur.u8()?,
            flags: u32::from(cur.u8()?),
            skin: cur.i32()?,
            fade_min_dist: cur.f32()?,
            fade_max_dist: cur.f32()?,
            lighting_origin: cur.vec3()?,
            forced_fade_scale: 1.0,
            min_dx_level: 0,
            max_dx_level: 0,
            lightmap_resolution: [0, 0],
            diffuse_modulation: u32::MAX,
            disable_x360: 0,
            flags_ex: 0,
            uniform_scale: 1.0,
        };
        if version >= 5 {
            prop.forced_fade_scale = cur.f32()?;
        }
        if version == 6 || version == 7 {
            prop.min_dx_level = cur.u16()?;
            prop.max_dx_level = cur.u16()?;
        }
        match (version, bsp_version) {
            (7, 19 | 20) => {
                prop.flags = cur.u32()?;
                prop.lightmap_resolution = [cur.u16()?, cur.u16()?];
            }
            (7, 21 | 22) => {
                prop.diffuse_modulation = cur.u32()?;
            }
            _ => {}
        }
        Ok(prop)
    }
}

/// Sprite dictionary entry (32 bytes): local quad + atlas texcoords.
///
/// Layout per SDK `DetailSpriteDictLump_t` (`public/gamebspfile.h`,
/// verified against shipped `d2_coast_01` bytes and VBSP's
/// `detail.vbsp` sprite table): `m_UL` / `m_LR` are the quad's
/// local (pre-scale/yaw) upper-left / lower-right corners in
/// Hammer units — shipped `m_LR.y` is 0 and `m_UL.y` positive, so
/// `height()` is negative as stored (callers take the magnitude;
/// see [`SpriteDef::height`]). `m_TexUL` / `m_TexLR` are the
/// corresponding atlas UVs in `[0, 1]` (NOT texels) in Source/DX
/// convention: `v` grows downward in the atlas image, so
/// `m_TexUL` is the tile's top-left (`tex_tly < tex_lry` in every
/// shipped entry). The unit quad's top vertices sample `m_TexUL`,
/// bottom vertices `m_TexLR` (SDK `DrawTypeSprite` / noclip
/// `StaticDetailObject.ts` agree). All shipped detailsprites
/// rects lie inside the 512x512 atlas (tile pitch 144px, rects
/// inset to texel centres: `(tile + 0.5) / 512 .. (tile + 127.5) /
/// 512`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteDef {
    pub tlx: f32,
    pub tly: f32,
    pub lrx: f32,
    pub lry: f32,
    pub tex_tlx: f32,
    pub tex_tly: f32,
    pub tex_lrx: f32,
    pub tex_lry: f32,
}

impl SpriteDef {
    pub fn half_width(&self) -> f32 {
        (self.lrx - self.tlx) * 0.5
    }

    pub fn height(&self) -> f32 {
        self.lry - self.tly
    }

    pub fn texcoord(&self) -> [f32; 4] {
        [self.tex_tlx, self.tex_tly, self.tex_lrx, self.tex_lry]
    }

    /// True when the atlas rect is usable as-is: all four texcoords
    /// finite, inside `[0, 1]` (the `detail/detailsprites` atlas
    /// bounds in UV units), and non-inverted
    /// (`tex_tlx <= tex_lrx`, `tex_tly <= tex_lry`). Every shipped
    /// HL2 entry satisfies this; the world builder skips (and
    /// counts) entries that do not rather than sampling outside
    /// the atlas.
    pub fn atlas_rect_inside(&self) -> bool {
        let inside = |v: f32| v.is_finite() && (0.0..=1.0).contains(&v);
        inside(self.tex_tlx)
            && inside(self.tex_tly)
            && inside(self.tex_lrx)
            && inside(self.tex_lry)
            && self.tex_tlx <= self.tex_lrx
            && self.tex_tly <= self.tex_lry
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailProp {
    pub origin: [f32; 3],
    /// QAngle degrees (pitch, yaw, roll).
    pub angles: [f32; 3],
    /// Model-dict index when `detail_type == 0`, sprite-dict index when 1.
    pub dict_index: u16,
    pub leaf: u16,
    /// `ColorRGBExp32` lighting bytes (RGB mantissas + signed exponent).
    pub lighting: [u8; 4],
    pub light_styles: i32,
    pub light_style_count: u8,
    pub sway_amount: u8,
    pub shape_angle: u8,
    pub shape_size: u8,
    /// 0 normal, 1 screen-aligned, 2 screen-aligned-vertical.
    pub orientation: u8,
    /// 0 model, 1 sprite, 2 shape-cross, 3 shape-tri.
    pub detail_type: u8,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DetailProps {
    pub version: u16,
    /// Model paths (128-byte fixed slots in the file).
    pub models: Vec<String>,
    pub sprites: Vec<SpriteDef>,
    pub props: Vec<DetailProp>,
}

impl DetailProps {
    /// Parse a `prpd`/`dprp` sub-lump. Only version 4 is defined; other
    /// versions are rejected. Records must consume the sub-lump exactly.
    pub fn parse(data: &[u8], version: u16) -> Result<Self, BspError> {
        if version != 4 {
            return Err(BspError::UnsupportedGameVersion {
                id: "prpd/dprp".to_string(),
                version,
            });
        }
        let mut cur = Cursor::new(data, "prpd");
        let model_count = cur.u32()?;
        checked_count("prpd models", model_count, 128, cur.remaining())?;
        let mut models = Vec::with_capacity(model_count as usize);
        for _ in 0..model_count {
            let slot = cur.take(128)?;
            models.push(read_name_slot(slot));
        }
        let sprite_count = cur.u32()?;
        checked_count("prpd sprites", sprite_count, 32, cur.remaining())?;
        let mut sprites = Vec::with_capacity(sprite_count as usize);
        for _ in 0..sprite_count {
            sprites.push(SpriteDef {
                tlx: cur.f32()?,
                tly: cur.f32()?,
                lrx: cur.f32()?,
                lry: cur.f32()?,
                tex_tlx: cur.f32()?,
                tex_tly: cur.f32()?,
                tex_lrx: cur.f32()?,
                tex_lry: cur.f32()?,
            });
        }
        let prop_count = cur.u32()?;
        let props_bytes = checked_count("prpd props", prop_count, 52, cur.remaining())?;
        if props_bytes != cur.remaining() {
            return Err(BspError::GameLump(format!(
                "prpd size mismatch: {prop_count} props x 52 = {props_bytes}, {} bytes remain",
                cur.remaining()
            )));
        }
        let mut props = Vec::with_capacity(prop_count as usize);
        for _ in 0..prop_count {
            // 52-byte record, read strictly in file order.
            let origin = cur.vec3()?;
            let angles = cur.vec3()?;
            let dict_index = cur.u16()?;
            let leaf = cur.u16()?;
            let lb = cur.take(4)?;
            let lighting = [lb[0], lb[1], lb[2], lb[3]];
            let light_styles = cur.i32()?;
            let light_style_count = cur.u8()?;
            let sway_amount = cur.u8()?;
            let shape_angle = cur.u8()?;
            let shape_size = cur.u8()?;
            let orientation = cur.u8()?;
            cur.skip(3)?;
            let detail_type = cur.u8()?;
            cur.skip(3)?;
            let scale = cur.f32()?;
            props.push(DetailProp {
                origin,
                angles,
                dict_index,
                leaf,
                lighting,
                light_styles,
                light_style_count,
                sway_amount,
                shape_angle,
                shape_size,
                orientation,
                detail_type,
                scale,
            });
        }
        Ok(DetailProps {
            version,
            models,
            sprites,
            props,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailPropLightstyle {
    /// `ColorRGBExp32` lighting bytes.
    pub lighting: [u8; 4],
    pub style: u8,
}

/// `tlpd`/`hlpd` (modern `dplt`/`dplh`) detail-prop lighting:
/// `u32 count` followed by count × 5-byte records. Verified exact
/// (`4 + 5*count == length`) on all 113 such sub-lumps in shipped HL2
/// maps, including the 4-byte empty case in the reference map.
#[derive(Debug, Clone, PartialEq)]
pub struct DetailPropLighting {
    pub version: u16,
    pub entries: Vec<DetailPropLightstyle>,
}

impl DetailPropLighting {
    pub fn parse(data: &[u8], version: u16) -> Result<Self, BspError> {
        if version != 0 {
            return Err(BspError::UnsupportedGameVersion {
                id: "tlpd/hlpd".to_string(),
                version,
            });
        }
        let mut cur = Cursor::new(data, "tlpd");
        let count = cur.u32()?;
        let bytes = checked_count("tlpd entries", count, 5, cur.remaining())?;
        if bytes != cur.remaining() {
            return Err(BspError::GameLump(format!(
                "tlpd size mismatch: {count} entries x 5 = {bytes}, {} bytes remain",
                cur.remaining()
            )));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let b = cur.take(4)?;
            entries.push(DetailPropLightstyle {
                lighting: [b[0], b[1], b[2], b[3]],
                style: cur.u8()?,
            });
        }
        Ok(DetailPropLighting { version, entries })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---------- synthetic builders ----------

    fn put_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_vec3(buf: &mut Vec<u8>, v: [f32; 3]) {
        for c in v {
            put_f32(buf, c);
        }
    }
    fn put_name_slot(buf: &mut Vec<u8>, name: &str) {
        let mut slot = [0u8; 128];
        slot[..name.len()].copy_from_slice(name.as_bytes());
        buf.extend_from_slice(&slot);
    }

    fn stride_for(version: u16) -> usize {
        match version {
            4 => 56,
            5 => 60,
            _ => 64,
        }
    }

    fn make_prps(version: u16, second_forced: f32) -> Vec<u8> {
        let mut buf = Vec::new();
        put_u32(&mut buf, 2);
        put_name_slot(&mut buf, "models/props_test/a.mdl");
        put_name_slot(&mut buf, "models/props_test/b.mdl");
        put_u32(&mut buf, 1);
        put_u16(&mut buf, 42);
        put_u32(&mut buf, 2);
        // prop 0
        put_vec3(&mut buf, [1.0, 2.0, 3.0]);
        put_vec3(&mut buf, [0.0, 90.0, 0.0]);
        put_u16(&mut buf, 0);
        put_u16(&mut buf, 0);
        put_u16(&mut buf, 1);
        buf.push(6);
        buf.push(0x10);
        put_i32(&mut buf, 3);
        put_f32(&mut buf, 100.0);
        put_f32(&mut buf, 1000.0);
        put_vec3(&mut buf, [4.0, 5.0, 6.0]);
        if version >= 5 {
            put_f32(&mut buf, 1.5);
        }
        if version >= 6 {
            put_u16(&mut buf, 0);
            put_u16(&mut buf, 9);
        }
        // prop 1
        put_vec3(&mut buf, [-1.0, -2.0, -3.0]);
        put_vec3(&mut buf, [10.0, 20.0, 30.0]);
        put_u16(&mut buf, 1);
        put_u16(&mut buf, 0);
        put_u16(&mut buf, 1);
        buf.push(0);
        buf.push(0x02);
        put_i32(&mut buf, -1);
        put_f32(&mut buf, 0.0);
        put_f32(&mut buf, 0.0);
        put_vec3(&mut buf, [7.0, 8.0, 9.0]);
        if version >= 5 {
            put_f32(&mut buf, second_forced);
        }
        if version >= 6 {
            put_u16(&mut buf, 1);
            put_u16(&mut buf, 2);
        }
        assert_eq!(buf.len(), 4 + 2 * 128 + 4 + 2 + 4 + 2 * stride_for(version));
        buf
    }

    fn make_prpd() -> Vec<u8> {
        let mut buf = Vec::new();
        put_u32(&mut buf, 0); // no model dict
        put_u32(&mut buf, 1); // one sprite dict entry
        for v in [-8.0f32, 0.0, 8.0, 16.0, 0.0, 0.0, 0.5, 0.5] {
            put_f32(&mut buf, v);
        }
        put_u32(&mut buf, 2);
        // prop 0: sprite
        put_vec3(&mut buf, [10.0, 20.0, 30.0]);
        put_vec3(&mut buf, [1.0, 2.0, 3.0]);
        put_u16(&mut buf, 0);
        put_u16(&mut buf, 7);
        buf.extend_from_slice(&[128, 64, 32, 1]);
        put_i32(&mut buf, 0x0102_0304);
        buf.push(1); // lightStyleCount
        buf.push(9); // sway
        buf.push(45); // shapeAngle
        buf.push(3); // shapeSize
        buf.push(2); // orientation
        buf.extend_from_slice(&[0xAA, 0xBB, 0xCC]);
        buf.push(1); // type sprite
        buf.extend_from_slice(&[0xDD, 0xEE, 0xFF]);
        put_f32(&mut buf, 1.25);
        // prop 1: model type
        put_vec3(&mut buf, [-5.0, -6.0, -7.0]);
        put_vec3(&mut buf, [0.0, 0.0, 0.0]);
        put_u16(&mut buf, 3);
        put_u16(&mut buf, 8);
        buf.extend_from_slice(&[255, 255, 255, 0]);
        put_i32(&mut buf, 0);
        buf.push(0);
        buf.push(0);
        buf.push(0);
        buf.push(0);
        buf.push(0);
        buf.extend_from_slice(&[0, 0, 0]);
        buf.push(0); // type model
        buf.extend_from_slice(&[0, 0, 0]);
        put_f32(&mut buf, 0.72);
        assert_eq!(buf.len(), 4 + 4 + 32 + 4 + 2 * 52);
        buf
    }

    fn make_tlpd() -> Vec<u8> {
        let mut buf = Vec::new();
        put_u32(&mut buf, 1);
        buf.extend_from_slice(&[10, 20, 30, 2]);
        buf.push(5);
        buf
    }

    /// Full synthetic BSP: entities lump + game lump (prpd, tlpd, prps).
    fn make_synthetic_bsp() -> Vec<u8> {
        let entities: &[u8] = b"{\n\"classname\" \"worldspawn\"\n\"detailmaterial\" \"detail/detailsprites\"\n}\n{\n\"classname\" \"info_player_start\"\n\"origin\" \"1 2 3\"\n\"angles\" \"0 90 0\"\n\"targetname\" \"spawn1\"\n}\n";
        let prpd = make_prpd();
        let tlpd = make_tlpd();
        let prps = make_prps(6, 0.5);
        let ent_off = HEADER_SIZE;
        let gl_off = ent_off + entities.len();
        let header = 4 + 3 * 16;
        let prpd_off = gl_off + header;
        let tlpd_off = prpd_off + prpd.len();
        let prps_off = tlpd_off + tlpd.len();

        let mut gl = Vec::new();
        put_i32(&mut gl, 3);
        for (id, ver, off, len) in [
            (*b"prpd", 4u16, prpd_off, prpd.len()),
            (*b"tlpd", 0u16, tlpd_off, tlpd.len()),
            (*b"prps", 6u16, prps_off, prps.len()),
        ] {
            gl.extend_from_slice(&id);
            put_u16(&mut gl, 0);
            put_u16(&mut gl, ver);
            put_i32(&mut gl, off as i32);
            put_i32(&mut gl, len as i32);
        }
        gl.extend_from_slice(&prpd);
        gl.extend_from_slice(&tlpd);
        gl.extend_from_slice(&prps);

        let mut file = vec![0u8; gl_off + gl.len()];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let write_lump = |file: &mut Vec<u8>, idx: usize, off: usize, len: usize| {
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(len as i32).to_le_bytes());
        };
        write_lump(&mut file, LUMP_ENTITIES, ent_off, entities.len());
        write_lump(&mut file, LUMP_GAME_LUMP, gl_off, gl.len());
        file[1032..1036].copy_from_slice(&7i32.to_le_bytes());
        file[ent_off..ent_off + entities.len()].copy_from_slice(entities);
        file[gl_off..gl_off + gl.len()].copy_from_slice(&gl);
        file
    }

    fn make_empty_bsp() -> Vec<u8> {
        let mut file = vec![0u8; HEADER_SIZE];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        file
    }

    // ---------- container ----------

    #[test]
    fn empty_lumps_parse() {
        let bytes = make_empty_bsp();
        let bsp = BspFile::parse(&bytes).expect("empty bsp parses");
        assert_eq!(bsp.version, 20);
        assert!(bsp.lump_bytes(0).expect("lump 0").is_empty());
        assert!(bsp.entities_raw().expect("entities").is_empty());
        assert!(bsp.game_lump().expect("game lump").entries.is_empty());
        assert!(bsp.static_props().expect("props").is_none());
        assert!(matches!(
            bsp.lump_bytes(LUMP_COUNT),
            Err(BspError::LumpIndexOutOfRange(_))
        ));
    }

    #[test]
    fn too_short_and_bad_magic_and_version() {
        assert!(matches!(BspFile::parse(&[]), Err(BspError::TooShort(0))));
        assert!(matches!(
            BspFile::parse(&[0u8; 100]),
            Err(BspError::TooShort(100))
        ));
        let mut bad = make_empty_bsp();
        bad[0..4].copy_from_slice(b"XXXX");
        assert!(matches!(BspFile::parse(&bad), Err(BspError::BadMagic(_))));
        let mut ver = make_empty_bsp();
        ver[4..8].copy_from_slice(&999i32.to_le_bytes());
        assert!(matches!(
            BspFile::parse(&ver),
            Err(BspError::UnsupportedVersion(999))
        ));
        let mut ver18 = make_empty_bsp();
        ver18[4..8].copy_from_slice(&18i32.to_le_bytes());
        assert!(matches!(
            BspFile::parse(&ver18),
            Err(BspError::UnsupportedVersion(18))
        ));
    }

    #[test]
    fn lump_out_of_bounds_rejected() {
        let mut bytes = make_empty_bsp();
        // lump 1: offset past EOF
        bytes[8 + 16..8 + 16 + 4].copy_from_slice(&5000i32.to_le_bytes());
        bytes[8 + 16 + 4..8 + 16 + 8].copy_from_slice(&16i32.to_le_bytes());
        assert!(matches!(
            BspFile::parse(&bytes),
            Err(BspError::LumpOutOfBounds { lump: 1, .. })
        ));
        // negative length
        let mut bytes2 = make_empty_bsp();
        bytes2[8 + 4..8 + 8].copy_from_slice(&(-1i32).to_le_bytes());
        assert!(BspFile::parse(&bytes2).is_err());
    }

    // ---------- static props ----------

    #[test]
    fn prps_v6_round_trip() {
        let data = make_prps(6, 0.5);
        let sp = StaticProps::parse(&data, 6).expect("prps v6");
        assert_eq!(sp.dict.len(), 2);
        assert_eq!(sp.dict[0], "models/props_test/a.mdl");
        assert_eq!(sp.dict[1], "models/props_test/b.mdl");
        assert_eq!(sp.leaves, vec![42]);
        assert_eq!(sp.props.len(), 2);
        let p0 = &sp.props[0];
        assert_eq!(p0.origin, [1.0, 2.0, 3.0]);
        assert_eq!(p0.angles, [0.0, 90.0, 0.0]);
        assert_eq!(p0.prop_type, 0);
        assert_eq!(p0.first_leaf, 0);
        assert_eq!(p0.leaf_count, 1);
        assert_eq!(p0.solid, 6);
        assert_eq!(p0.flags, 0x10);
        assert_eq!(p0.skin, 3);
        assert_eq!(p0.fade_min_dist, 100.0);
        assert_eq!(p0.fade_max_dist, 1000.0);
        assert_eq!(p0.lighting_origin, [4.0, 5.0, 6.0]);
        assert_eq!(p0.forced_fade_scale, 1.5);
        assert_eq!(p0.min_dx_level, 0);
        assert_eq!(p0.max_dx_level, 9);
        assert!(p0.usable_lighting_origin().is_none());
        let p1 = &sp.props[1];
        assert_eq!(p1.prop_type, 1);
        assert_eq!(p1.skin, -1);
        assert_eq!(p1.forced_fade_scale, 0.5);
        assert_eq!(p1.min_dx_level, 1);
        assert_eq!(p1.max_dx_level, 2);
        assert_eq!(p1.usable_lighting_origin(), Some([7.0, 8.0, 9.0]));
        assert_eq!(p1.leaves(&sp.leaves), &[42]);
        assert_eq!(p1.leaves(&[]), &[] as &[u16]);
    }

    #[test]
    fn prps_v4_and_v5_defaults() {
        let v4 = StaticProps::parse(&make_prps(4, 0.0), 4).expect("prps v4");
        assert_eq!(v4.props[0].forced_fade_scale, 1.0);
        assert_eq!(v4.props[0].min_dx_level, 0);
        assert_eq!(v4.props[0].max_dx_level, 0);
        assert_eq!(v4.props[0].origin, [1.0, 2.0, 3.0]);
        let v5 = StaticProps::parse(&make_prps(5, 2.5), 5).expect("prps v5");
        assert_eq!(v5.props[0].forced_fade_scale, 1.5);
        assert_eq!(v5.props[1].forced_fade_scale, 2.5);
        assert_eq!(v5.props[1].max_dx_level, 0);
    }

    #[test]
    fn prps_unknown_version_and_trailing_bytes() {
        assert!(matches!(
            StaticProps::parse(&make_prps(6, 0.5), 99),
            Err(BspError::UnsupportedGameVersion { version: 99, .. })
        ));
        assert!(matches!(
            StaticProps::parse(&make_prps(6, 0.5), 8),
            Err(BspError::UnsupportedGameVersion { version: 8, .. })
        ));
        let mut trailing = make_prps(6, 0.5);
        trailing.push(0);
        assert!(StaticProps::parse(&trailing, 6).is_err());
        let mut truncated = make_prps(6, 0.5);
        truncated.pop();
        assert!(StaticProps::parse(&truncated, 6).is_err());
    }

    // ---------- detail props ----------

    #[test]
    fn prpd_v4_round_trip() {
        let data = make_prpd();
        let dp = DetailProps::parse(&data, 4).expect("prpd v4");
        assert!(dp.models.is_empty());
        assert_eq!(dp.sprites.len(), 1);
        let s = dp.sprites[0];
        assert_eq!((s.tlx, s.tly, s.lrx, s.lry), (-8.0, 0.0, 8.0, 16.0));
        assert_eq!(s.half_width(), 8.0);
        assert_eq!(s.height(), 16.0);
        assert_eq!(s.texcoord(), [0.0, 0.0, 0.5, 0.5]);
        assert_eq!(dp.props.len(), 2);
        let p0 = &dp.props[0];
        assert_eq!(p0.origin, [10.0, 20.0, 30.0]);
        assert_eq!(p0.angles, [1.0, 2.0, 3.0]);
        assert_eq!(p0.dict_index, 0);
        assert_eq!(p0.leaf, 7);
        assert_eq!(p0.lighting, [128, 64, 32, 1]);
        assert_eq!(p0.light_styles, 0x0102_0304);
        assert_eq!(p0.light_style_count, 1);
        assert_eq!(p0.sway_amount, 9);
        assert_eq!(p0.shape_angle, 45);
        assert_eq!(p0.shape_size, 3);
        assert_eq!(p0.orientation, 2);
        assert_eq!(p0.detail_type, 1);
        assert_eq!(p0.scale, 1.25);
        let p1 = &dp.props[1];
        assert_eq!(p1.leaf, 8);
        assert_eq!(p1.dict_index, 3);
        assert_eq!(p1.detail_type, 0);
        assert_eq!(p1.scale, 0.72);
        assert!(matches!(
            DetailProps::parse(&data, 5),
            Err(BspError::UnsupportedGameVersion { version: 5, .. })
        ));
    }

    #[test]
    fn tlpd_round_trip() {
        let lit = DetailPropLighting::parse(&make_tlpd(), 0).expect("tlpd");
        assert_eq!(lit.entries.len(), 1);
        assert_eq!(lit.entries[0].lighting, [10, 20, 30, 2]);
        assert_eq!(lit.entries[0].style, 5);
        let empty = DetailPropLighting::parse(&0u32.to_le_bytes(), 0).expect("empty tlpd");
        assert!(empty.entries.is_empty());
    }

    // ---------- game lump container ----------

    #[test]
    fn synthetic_game_lump_absolute_and_standalone() {
        let bytes = make_synthetic_bsp();
        let bsp = BspFile::parse(&bytes).expect("synthetic bsp");
        assert_eq!(bsp.map_revision, 7);
        let gl = bsp.game_lump().expect("game lump");
        let ids: Vec<String> = gl.entries.iter().map(|e| e.id_str()).collect();
        assert_eq!(ids, vec!["prpd", "tlpd", "prps"]);
        assert!(gl.entry(b"prps").is_some());
        assert!(gl.entry(b"sprp").is_none());
        let sp = bsp.static_props().expect("props").expect("prps present");
        assert_eq!(sp.props.len(), 2);
        assert_eq!(sp.dict[1], "models/props_test/b.mdl");
        let dp = bsp.detail_props().expect("detail").expect("prpd present");
        assert_eq!(dp.props.len(), 2);
        let lit = bsp
            .detail_lighting(false)
            .expect("lighting")
            .expect("tlpd present");
        assert_eq!(lit.entries.len(), 1);

        // Standalone parse of the lump-35 slice (absolute offsets inferred).
        let lump35 = bsp.lump_bytes(LUMP_GAME_LUMP).expect("lump35");
        let gl2 = GameLump::parse(lump35).expect("standalone game lump");
        assert_eq!(gl2.entries.len(), 3);
        let sp2 = gl2.static_props().expect("props2").expect("present");
        assert_eq!(sp2.dict, sp.dict);
        assert_eq!(sp2.props.len(), 2);
    }

    #[test]
    fn game_lump_malformed_cases() {
        assert!(GameLump::parse(&[]).is_err());
        assert!(GameLump::parse(&[1, 0]).is_err());
        // count claims 2 entries but header truncated
        let mut b = Vec::new();
        put_i32(&mut b, 2);
        b.extend_from_slice(b"prps");
        assert!(GameLump::parse(&b).is_err());
        // negative count
        let mut b = Vec::new();
        put_i32(&mut b, -1);
        assert!(matches!(GameLump::parse(&b), Err(BspError::GameLump(_))));
        // entry offset beyond the lump
        let mut b = Vec::new();
        put_i32(&mut b, 1);
        b.extend_from_slice(b"prps");
        put_u16(&mut b, 0);
        put_u16(&mut b, 6);
        put_i32(&mut b, 10_000);
        put_i32(&mut b, 10_000);
        b.extend_from_slice(&[0; 4]);
        assert!(GameLump::parse(&b).is_err());
        // compressed flag must be a clear error
        let mut b = Vec::new();
        put_i32(&mut b, 1);
        b.extend_from_slice(b"sprp");
        put_u16(&mut b, 1);
        put_u16(&mut b, 6);
        put_i32(&mut b, 20);
        put_i32(&mut b, 0);
        b.extend_from_slice(&[0; 16]);
        match GameLump::parse(&b) {
            Err(BspError::GameLump(msg)) => {
                assert!(msg.contains("compressed sub-lump unsupported"), "{msg}")
            }
            other => panic!("expected compressed error, got {other:?}"),
        }
    }

    #[test]
    fn absurd_counts_do_not_allocate() {
        // prps dict count = u32::MAX on a tiny buffer
        let mut b = Vec::new();
        put_u32(&mut b, u32::MAX);
        b.extend_from_slice(&[0; 64]);
        assert!(StaticProps::parse(&b, 6).is_err());
        // prpd sprite count absurd
        let mut b = Vec::new();
        put_u32(&mut b, 0);
        put_u32(&mut b, u32::MAX);
        b.extend_from_slice(&[0; 64]);
        assert!(DetailProps::parse(&b, 4).is_err());
        // tlpd count absurd
        let mut b = Vec::new();
        put_u32(&mut b, u32::MAX);
        assert!(DetailPropLighting::parse(&b, 0).is_err());
    }

    // ---------- entities ----------

    #[test]
    fn entity_entry_helpers() {
        let entry = EntityEntry {
            fields: KvObject {
                entries: vec![
                    (
                        "ClassName".to_string(),
                        KvValue::Str("worldspawn".to_string()),
                    ),
                    ("targetname".to_string(), KvValue::Str("t1".to_string())),
                    (
                        "origin".to_string(),
                        KvValue::Str("-1.5 2 3.25".to_string()),
                    ),
                    ("angles".to_string(), KvValue::Str("0 90 0".to_string())),
                    ("bad".to_string(), KvValue::Str("x y z".to_string())),
                ],
            },
        };
        assert_eq!(entry.classname(), Some("worldspawn"));
        assert_eq!(entry.targetname(), Some("t1"));
        assert_eq!(entry.origin(), Some([-1.5, 2.0, 3.25]));
        assert_eq!(entry.angles(), Some([0.0, 90.0, 0.0]));
        assert_eq!(entry.get_str("missing"), None);
        let bad_origin = EntityEntry {
            fields: KvObject {
                entries: vec![("origin".to_string(), KvValue::Str("x y z".to_string()))],
            },
        };
        assert_eq!(bad_origin.origin(), None);
        assert_eq!(bad_origin.classname(), None);
    }

    #[test]
    fn entities_raw_round_trip() {
        let bytes = make_synthetic_bsp();
        let bsp = BspFile::parse(&bytes).expect("synthetic");
        let raw = bsp.entities_raw().expect("entities");
        assert!(String::from_utf8_lossy(raw).contains("info_player_start"));
    }

    #[test]
    fn entities_via_asset_kv() {
        let bytes = make_synthetic_bsp();
        let bsp = BspFile::parse(&bytes).expect("synthetic");
        let entities = bsp.entities().expect("entities via asset-kv");
        assert_eq!(entities.len(), 2, "two entity blocks");
        assert_eq!(entities[0].classname(), Some("worldspawn"));
        assert_eq!(entities[1].classname(), Some("info_player_start"));
        assert_eq!(entities[1].origin(), Some([1.0, 2.0, 3.0]));
        assert_eq!(entities[1].angles(), Some([0.0, 90.0, 0.0]));
        assert_eq!(entities[1].targetname(), Some("spawn1"));
    }

    // ---------- typed geometry lumps ----------

    /// Synthetic BSP carrying one record in each geometry lump, at
    /// 4-byte-aligned offsets (as vbsp writes them).
    fn make_geometry_bsp() -> Vec<u8> {
        // vertices: 2 x vec3
        let mut vertices = Vec::new();
        put_vec3(&mut vertices, [1.0, 2.0, 3.0]);
        put_vec3(&mut vertices, [-4.0, 5.0, 6.0]);
        // texinfo: 1 x 72 bytes
        let mut texinfo = Vec::new();
        for v in [1.0f32, 0.0, 0.0, 7.0, 0.0, 1.0, 0.0, 8.0] {
            put_f32(&mut texinfo, v);
        }
        for v in [0.125f32, 0.0, 0.0, 0.0, 0.0, 0.0, -0.125, 0.0] {
            put_f32(&mut texinfo, v);
        }
        put_i32(&mut texinfo, 2048);
        put_i32(&mut texinfo, 7);
        assert_eq!(texinfo.len(), 72);
        // face: 1 x 56 bytes, patched by offset
        let mut face = vec![0u8; 56];
        let patch = |buf: &mut [u8], at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes);
        };
        patch(&mut face, 0, &9u16.to_le_bytes()); // planenum
        face[2] = 1; // side
        face[3] = 0; // onNode
        patch(&mut face, 4, &12i32.to_le_bytes()); // firstedge
        patch(&mut face, 8, &4i16.to_le_bytes()); // numedges
        patch(&mut face, 10, &3i16.to_le_bytes()); // texinfo
        patch(&mut face, 12, &(-1i16).to_le_bytes()); // dispinfo
        patch(&mut face, 14, &(-1i16).to_le_bytes()); // surfaceFogVolumeID
        patch(&mut face, 16, &[0, 255, 255, 255]); // styles
        patch(&mut face, 20, &(-1i32).to_le_bytes()); // lightofs
        patch(&mut face, 24, &12.5f32.to_le_bytes()); // area
        patch(&mut face, 28, &2i32.to_le_bytes());
        patch(&mut face, 32, &3i32.to_le_bytes());
        patch(&mut face, 36, &4i32.to_le_bytes());
        patch(&mut face, 40, &5i32.to_le_bytes());
        patch(&mut face, 44, &11i32.to_le_bytes()); // origFace
        patch(&mut face, 48, &0x8002u16.to_le_bytes()); // numPrims: 2 prims, shadows off
        patch(&mut face, 50, &6u16.to_le_bytes()); // firstPrimID
        patch(&mut face, 52, &0xdead_beefu32.to_le_bytes()); // smoothingGroups
        // edges: 2 x u16 pair
        let mut edges = Vec::new();
        put_u16(&mut edges, 0);
        put_u16(&mut edges, 1);
        put_u16(&mut edges, 5);
        put_u16(&mut edges, 7);
        // surfedges: 2 x i32
        let mut surfedges = Vec::new();
        put_i32(&mut surfedges, 2);
        put_i32(&mut surfedges, -3);
        // model: 1 x 48 bytes
        let mut model = Vec::new();
        put_vec3(&mut model, [-1.0, -2.0, -3.0]);
        put_vec3(&mut model, [4.0, 5.0, 6.0]);
        put_vec3(&mut model, [7.0, 8.0, 9.0]);
        put_i32(&mut model, 42);
        put_i32(&mut model, 2);
        put_i32(&mut model, 3);
        assert_eq!(model.len(), 48);

        let lumps: [(usize, Vec<u8>); 6] = [
            (LUMP_VERTEXES, vertices),
            (LUMP_TEXINFO, texinfo),
            (LUMP_FACES, face),
            (LUMP_EDGES, edges),
            (LUMP_SURFEDGES, surfedges),
            (LUMP_MODELS, model),
        ];
        let total: usize = lumps.iter().map(|(_, b)| b.len()).sum();
        let mut file = vec![0u8; HEADER_SIZE + total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut off = HEADER_SIZE;
        for (idx, bytes) in &lumps {
            assert_eq!(off % 4, 0, "lump {idx} offset must stay 4-aligned");
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(bytes.len() as i32).to_le_bytes());
            file[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        }
        file
    }

    #[test]
    fn geometry_record_sizes() {
        assert_eq!(std::mem::size_of::<DVertex>(), 12);
        assert_eq!(std::mem::size_of::<DEdge>(), 4);
        assert_eq!(std::mem::size_of::<DFace>(), 56);
        assert_eq!(std::mem::size_of::<TexInfo>(), 72);
        assert_eq!(std::mem::size_of::<DModel>(), 48);
    }

    #[test]
    fn typed_geometry_lumps_round_trip() {
        let bytes = make_geometry_bsp();
        let bsp = BspFile::parse(&bytes).expect("geometry bsp");

        let vertices = bsp.vertices().expect("vertices");
        assert_eq!(vertices.len(), 2);
        assert_eq!(vertices[0].position, [1.0, 2.0, 3.0]);
        assert_eq!(vertices[1].position, [-4.0, 5.0, 6.0]);

        let tex_infos = bsp.tex_infos().expect("texinfos");
        assert_eq!(tex_infos.len(), 1);
        let ti = tex_infos[0];
        assert_eq!(ti.texture_s(), [1.0, 0.0, 0.0, 7.0]);
        assert_eq!(ti.texture_t(), [0.0, 1.0, 0.0, 8.0]);
        assert_eq!(ti.lightmap_s(), [0.125, 0.0, 0.0, 0.0]);
        assert_eq!(ti.lightmap_t(), [0.0, 0.0, -0.125, 0.0]);
        assert_eq!(ti.flags, 2048);
        assert_eq!(ti.texdata, 7);

        let faces = bsp.faces().expect("faces");
        assert_eq!(faces.len(), 1);
        let f = faces[0];
        assert_eq!(f.planenum, 9);
        assert_eq!(f.side, 1);
        assert_eq!(f.on_node, 0);
        assert_eq!(f.firstedge, 12);
        assert_eq!(f.numedges, 4);
        assert_eq!(f.texinfo, 3);
        assert_eq!(f.dispinfo, -1);
        assert_eq!(f.surface_fog_volume_id, -1);
        assert_eq!(f.styles, [0, 255, 255, 255]);
        assert_eq!(f.lightofs, -1);
        assert_eq!(f.area, 12.5);
        assert_eq!(f.lightmap_texture_mins_in_luxels, [2, 3]);
        assert_eq!(f.lightmap_texture_size_in_luxels, [4, 5]);
        assert_eq!(f.orig_face, 11);
        assert_eq!(f.num_prims, 0x8002);
        assert_eq!(f.prim_count(), 2);
        assert!(!f.dynamic_shadows_enabled());
        assert_eq!(f.first_prim_id, 6);
        assert_eq!(f.smoothing_groups, 0xdead_beef);

        let edges = bsp.edges().expect("edges");
        assert_eq!(edges.len(), 2);
        assert_eq!(edges[0].v, [0, 1]);
        assert_eq!(edges[1].v, [5, 7]);

        let surf_edges = bsp.surf_edges().expect("surfedges");
        assert_eq!(surf_edges, &[2, -3]);

        let models = bsp.models().expect("models");
        assert_eq!(models.len(), 1);
        let m = models[0];
        assert_eq!(m.mins, [-1.0, -2.0, -3.0]);
        assert_eq!(m.maxs, [4.0, 5.0, 6.0]);
        assert_eq!(m.origin, [7.0, 8.0, 9.0]);
        assert_eq!(m.headnode, 42);
        assert_eq!(m.firstface, 2);
        assert_eq!(m.numfaces, 3);
    }

    #[test]
    fn typed_geometry_lumps_empty_and_malformed_length() {
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.vertices().expect("vertices").is_empty());
        assert!(bsp.faces().expect("faces").is_empty());
        assert!(bsp.edges().expect("edges").is_empty());
        assert!(bsp.surf_edges().expect("surfedges").is_empty());
        assert!(bsp.tex_infos().expect("texinfos").is_empty());
        assert!(bsp.models().expect("models").is_empty());

        // Faces lump of 55 bytes: not a multiple of the 56-byte record.
        let mut bytes = vec![0u8; HEADER_SIZE + 55];
        bytes[0..4].copy_from_slice(b"VBSP");
        bytes[4..8].copy_from_slice(&20i32.to_le_bytes());
        let base = 8 + LUMP_FACES * 16;
        bytes[base..base + 4].copy_from_slice(&(HEADER_SIZE as i32).to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&55i32.to_le_bytes());
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.faces(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_FACES,
                length: 55,
                record_size: 56
            })
        ));
    }

    // ---------- collision lumps (planes/nodes/leaves/brushes) ----------

    fn assemble_versioned_lumps(lumps: &[(usize, u32, Vec<u8>)]) -> Vec<u8> {
        let total: usize = lumps.iter().map(|(_, _, b)| b.len()).sum();
        let mut file = vec![0u8; HEADER_SIZE + total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut off = HEADER_SIZE;
        for (idx, version, bytes) in lumps {
            assert_eq!(off % 4, 0, "lump {idx} offset must stay 4-aligned");
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(bytes.len() as i32).to_le_bytes());
            file[base + 8..base + 12].copy_from_slice(&version.to_le_bytes());
            file[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        }
        file
    }

    fn plane_record(normal: [f32; 3], dist: f32, plane_type: i32) -> Vec<u8> {
        let mut rec = Vec::with_capacity(20);
        for v in normal {
            put_f32(&mut rec, v);
        }
        put_f32(&mut rec, dist);
        put_i32(&mut rec, plane_type);
        assert_eq!(rec.len(), 20);
        rec
    }

    fn leaf_record(stride: usize) -> Vec<u8> {
        let mut rec = vec![0u8; stride];
        let patch = |buf: &mut [u8], at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes);
        };
        patch(&mut rec, 0, &1i32.to_le_bytes()); // contents = SOLID
        patch(&mut rec, 4, &(-1i16).to_le_bytes()); // cluster
        patch(&mut rec, 6, &0xffffu16.to_le_bytes()); // area -1, flags 127 packed
        patch(&mut rec, 8, &(-8i16).to_le_bytes());
        patch(&mut rec, 10, &9i16.to_le_bytes());
        patch(&mut rec, 12, &10i16.to_le_bytes());
        patch(&mut rec, 14, &11i16.to_le_bytes());
        patch(&mut rec, 16, &12i16.to_le_bytes());
        patch(&mut rec, 18, &13i16.to_le_bytes());
        patch(&mut rec, 20, &3u16.to_le_bytes()); // firstleafface
        patch(&mut rec, 22, &4u16.to_le_bytes()); // numleaffaces
        patch(&mut rec, 24, &5u16.to_le_bytes()); // firstleafbrush
        patch(&mut rec, 26, &6u16.to_le_bytes()); // numleafbrushes
        patch(&mut rec, 28, &(-1i16).to_le_bytes()); // leafWaterDataID
        rec
    }

    fn make_collision_bsp(leaf_stride: usize, leaf_version: u32) -> Vec<u8> {
        let mut planes = plane_record([1.0, 0.0, 0.0], 10.0, 0);
        planes.extend_from_slice(&plane_record([0.0, 0.0, -1.0], -2.5, 2));
        let mut node = vec![0u8; 32];
        node[0..4].copy_from_slice(&7i32.to_le_bytes()); // planenum
        node[4..8].copy_from_slice(&(-1i32).to_le_bytes()); // children[0] = leaf 0
        node[8..12].copy_from_slice(&(-2i32).to_le_bytes()); // children[1] = leaf 1
        node[12..14].copy_from_slice(&(-16i16).to_le_bytes()); // mins.x
        node[24..26].copy_from_slice(&2u16.to_le_bytes()); // firstface
        node[26..28].copy_from_slice(&1u16.to_le_bytes()); // numfaces
        node[28..30].copy_from_slice(&(-1i16).to_le_bytes()); // area
        let mut leaves = leaf_record(leaf_stride);
        leaves.extend_from_slice(&leaf_record(leaf_stride));
        let mut leafbrush_bytes = Vec::new();
        for v in [3u16, 4] {
            leafbrush_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut brush = Vec::new();
        put_i32(&mut brush, 2); // firstside
        put_i32(&mut brush, 3); // numsides
        put_i32(&mut brush, 1); // contents SOLID
        let brushside = |planenum: u16, texinfo: i16, dispinfo: i16, bevel: i16| {
            let mut rec = Vec::with_capacity(8);
            rec.extend_from_slice(&planenum.to_le_bytes());
            rec.extend_from_slice(&texinfo.to_le_bytes());
            rec.extend_from_slice(&dispinfo.to_le_bytes());
            rec.extend_from_slice(&bevel.to_le_bytes());
            rec
        };
        let mut brushsides = brushside(9, -1, -1, 1);
        brushsides.extend_from_slice(&brushside(10, 4, -1, 0));
        assemble_versioned_lumps(&[
            (LUMP_PLANES, 0, planes),
            (LUMP_NODES, 0, node),
            (LUMP_LEAVES, leaf_version, leaves),
            (LUMP_LEAFBRUSHES, 0, leafbrush_bytes),
            (LUMP_BRUSHES, 0, brush),
            (LUMP_BRUSHSIDES, 0, brushsides),
        ])
    }

    #[test]
    fn collision_record_sizes() {
        assert_eq!(std::mem::size_of::<DPlane>(), 20);
        assert_eq!(std::mem::size_of::<DNode>(), 32);
        assert_eq!(std::mem::size_of::<DBrush>(), 12);
        assert_eq!(std::mem::size_of::<DBrushSide>(), 8);
    }

    #[test]
    fn collision_lumps_round_trip_v1_and_v0_leaves() {
        for (stride, version) in [(32usize, 1u32), (56, 0)] {
            let bytes = make_collision_bsp(stride, version);
            let bsp = BspFile::parse(&bytes).expect("collision bsp");
            let planes = bsp.planes().expect("planes");
            assert_eq!(planes.len(), 2);
            assert_eq!(planes[0].normal, [1.0, 0.0, 0.0]);
            assert_eq!(planes[0].dist, 10.0);
            assert_eq!(planes[0].plane_type, 0);
            assert_eq!(planes[1].normal, [0.0, 0.0, -1.0]);
            assert_eq!(planes[1].dist, -2.5);
            assert_eq!(planes[1].plane_type, 2);

            let nodes = bsp.nodes().expect("nodes");
            assert_eq!(nodes.len(), 1);
            assert_eq!(nodes[0].planenum, 7);
            assert_eq!(nodes[0].children, [-1, -2]);
            assert_eq!(nodes[0].mins, [-16, 0, 0]);
            assert_eq!(nodes[0].firstface, 2);
            assert_eq!(nodes[0].numfaces, 1);
            assert_eq!(nodes[0].area, -1);

            let leaves = bsp.leaves().expect("leaves");
            assert_eq!(leaves.len(), 2);
            let leaf = leaves[0];
            assert_eq!(leaf.contents, 1);
            assert_eq!(leaf.cluster, -1);
            assert_eq!(leaf.area(), -1);
            assert_eq!(leaf.flags(), 127);
            assert_eq!(leaf.mins, [-8, 9, 10]);
            assert_eq!(leaf.maxs, [11, 12, 13]);
            assert_eq!(leaf.first_leafface, 3);
            assert_eq!(leaf.num_leaffaces, 4);
            assert_eq!(leaf.first_leafbrush, 5);
            assert_eq!(leaf.num_leafbrushes, 6);
            assert_eq!(leaf.leaf_water_data_id, -1);

            assert_eq!(bsp.leaf_brushes().expect("leafbrushes"), &[3, 4]);
            let brushes = bsp.brushes().expect("brushes");
            assert_eq!(brushes.len(), 1);
            assert_eq!(brushes[0].firstside, 2);
            assert_eq!(brushes[0].numsides, 3);
            assert_eq!(brushes[0].contents, 1);
            let sides = bsp.brush_sides().expect("brushsides");
            assert_eq!(sides.len(), 2);
            assert_eq!(sides[0].planenum, 9);
            assert!(sides[0].is_bevel());
            assert_eq!(sides[0].texinfo, -1);
            assert_eq!(sides[0].dispinfo, -1);
            assert_eq!(sides[1].planenum, 10);
            assert!(!sides[1].is_bevel());
            assert_eq!(sides[1].texinfo, 4);
        }
    }

    #[test]
    fn collision_lumps_malformed_lengths_are_typed_errors() {
        // Brushes lump of 13 bytes: not a multiple of the 12-byte record.
        let mut bytes = vec![0u8; HEADER_SIZE + 13];
        bytes[0..4].copy_from_slice(b"VBSP");
        bytes[4..8].copy_from_slice(&20i32.to_le_bytes());
        let base = 8 + LUMP_BRUSHES * 16;
        bytes[base..base + 4].copy_from_slice(&(HEADER_SIZE as i32).to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&13i32.to_le_bytes());
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.brushes(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_BRUSHES,
                length: 13,
                record_size: 12
            })
        ));
        assert!(bsp.brush_sides().expect("empty sides").is_empty());
        assert!(bsp.planes().expect("empty planes").is_empty());

        // Leaves with an unknown lump version and a truncated v1 record.
        let bytes = make_collision_bsp(32, 9);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.leaves(),
            Err(BspError::InvalidLumpData {
                lump: LUMP_LEAVES,
                ..
            })
        ));
        let mut bytes = vec![0u8; HEADER_SIZE + 33];
        bytes[0..4].copy_from_slice(b"VBSP");
        bytes[4..8].copy_from_slice(&20i32.to_le_bytes());
        let base = 8 + LUMP_LEAVES * 16;
        bytes[base..base + 4].copy_from_slice(&(HEADER_SIZE as i32).to_le_bytes());
        bytes[base + 4..base + 8].copy_from_slice(&33i32.to_le_bytes());
        bytes[base + 8..base + 12].copy_from_slice(&1i32.to_le_bytes());
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.leaves(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_LEAVES,
                length: 33,
                record_size: 32
            })
        ));

        // Empty lumps view as empty records.
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.leaves().expect("empty leaves").is_empty());
        assert!(bsp.brushes().expect("empty brushes").is_empty());
        assert!(bsp.nodes().expect("empty nodes").is_empty());
    }

    // ---------- world lights (dworldlight_t) ----------

    fn worldlight_record(version: u32, origin_x: f32) -> Vec<u8> {
        let stride = if version == 1 { 100 } else { 88 };
        let mut rec = vec![0u8; stride];
        let put_f = |rec: &mut [u8], off: usize, v: f32| {
            rec[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        let put_i = |rec: &mut [u8], off: usize, v: i32| {
            rec[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        for (i, v) in [origin_x, 2.0, 3.0].iter().enumerate() {
            put_f(&mut rec, i * 4, *v);
        }
        for (i, v) in [10.0, 20.0, 30.0].iter().enumerate() {
            put_f(&mut rec, 12 + i * 4, *v);
        }
        for (i, v) in [0.0, 0.0, 1.0].iter().enumerate() {
            put_f(&mut rec, 24 + i * 4, *v);
        }
        let base = if version == 1 {
            for (i, v) in [7.0, 8.0, 9.0].iter().enumerate() {
                put_f(&mut rec, 36 + i * 4, *v);
            }
            48
        } else {
            36
        };
        put_i(&mut rec, base, -1); // cluster
        put_i(&mut rec, base + 4, DWORLD_LIGHT_SPOTLIGHT);
        put_i(&mut rec, base + 8, 3); // style
        put_f(&mut rec, base + 12, 0.5);
        put_f(&mut rec, base + 16, 0.25);
        put_f(&mut rec, base + 20, 2.0);
        put_f(&mut rec, base + 24, 512.0);
        put_f(&mut rec, base + 28, 0.1);
        put_f(&mut rec, base + 32, 0.01);
        put_f(&mut rec, base + 36, 0.001);
        put_i(&mut rec, base + 40, DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE);
        put_i(&mut rec, base + 44, 17);
        put_i(&mut rec, base + 48, -1);
        rec
    }

    #[test]
    fn world_lights_round_trip_v0_v1_and_hdr_preference() {
        for version in [0u32, 1] {
            let bytes = assemble_versioned_lumps(&[(
                LUMP_WORLDLIGHTS,
                version,
                worldlight_record(version, 1.0),
            )]);
            let bsp = BspFile::parse(&bytes).expect("worldlight bsp");
            let lights = bsp.world_lights().expect("world lights");
            assert_eq!(lights.len(), 1);
            let light = lights[0];
            assert_eq!(light.origin, [1.0, 2.0, 3.0]);
            assert_eq!(light.intensity, [10.0, 20.0, 30.0]);
            assert_eq!(light.normal, [0.0, 0.0, 1.0]);
            assert_eq!(
                light.shadow_cast_offset,
                if version == 1 {
                    [7.0, 8.0, 9.0]
                } else {
                    [0.0; 3]
                }
            );
            assert_eq!(light.cluster, -1);
            assert_eq!(light.light_type, DWORLD_LIGHT_SPOTLIGHT);
            assert_eq!(light.style, 3);
            assert_eq!(light.stopdot, 0.5);
            assert_eq!(light.stopdot2, 0.25);
            assert_eq!(light.exponent, 2.0);
            assert_eq!(light.radius, 512.0);
            assert_eq!(light.constant_attn, 0.1);
            assert_eq!(light.linear_attn, 0.01);
            assert_eq!(light.quadratic_attn, 0.001);
            assert_eq!(light.flags, DWORLD_LIGHT_FLAG_IN_AMBIENT_CUBE);
            assert_eq!(light.texinfo, 17);
            assert_eq!(light.owner, -1);
        }
        // HDR lump (54) wins over LDR (15) when both are present.
        let bytes = assemble_versioned_lumps(&[
            (LUMP_WORLDLIGHTS, 0, worldlight_record(0, 1.0)),
            (LUMP_WORLDLIGHTS_HDR, 0, worldlight_record(0, 42.0)),
        ]);
        let bsp = BspFile::parse(&bytes).expect("hdr preference bsp");
        let lights = bsp.world_lights().expect("hdr world lights");
        assert_eq!(lights.len(), 1);
        assert_eq!(lights[0].origin[0], 42.0, "HDR lump preferred");
        // Empty lumps view as no lights.
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.world_lights().expect("empty lights").is_empty());
    }

    #[test]
    fn world_lights_malformed_are_typed_errors() {
        // Truncated v0 record (89 bytes): not a multiple of 88.
        let mut rec = worldlight_record(0, 1.0);
        rec.push(0);
        let bytes = assemble_versioned_lumps(&[(LUMP_WORLDLIGHTS, 0, rec)]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.world_lights(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_WORLDLIGHTS,
                length: 89,
                record_size: 88
            })
        ));
        // Unknown lump version.
        let bytes = assemble_versioned_lumps(&[(LUMP_WORLDLIGHTS, 9, worldlight_record(0, 1.0))]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.world_lights(),
            Err(BspError::InvalidLumpData {
                lump: LUMP_WORLDLIGHTS,
                ..
            })
        ));
    }

    // ---------- face lightmap fields + lighting lumps ----------

    fn bare_face(styles: [u8; 4], lightofs: i32, size: [i32; 2]) -> DFace {
        DFace {
            planenum: 0,
            side: 0,
            on_node: 0,
            firstedge: 0,
            numedges: 4,
            texinfo: 0,
            dispinfo: -1,
            surface_fog_volume_id: -1,
            styles,
            lightofs,
            area: 0.0,
            lightmap_texture_mins_in_luxels: [-3, 7],
            lightmap_texture_size_in_luxels: size,
            orig_face: 0,
            num_prims: 0,
            first_prim_id: 0,
            smoothing_groups: 0,
        }
    }

    #[test]
    fn leaf_water_data_round_trip_and_malformed_length() {
        // Lump 36: 12-byte `dleafwaterdata_t` records (surfaceZ f32,
        // minZ f32, surfaceTexInfoID u16, pad u16).
        let mut records = Vec::new();
        put_f32(&mut records, 12.5);
        put_f32(&mut records, -40.0);
        put_u16(&mut records, 7);
        put_u16(&mut records, 0);
        put_f32(&mut records, -3.25);
        put_f32(&mut records, -128.0);
        put_u16(&mut records, 19);
        put_u16(&mut records, 0);
        assert_eq!(records.len(), 24);
        let bytes = assemble_versioned_lumps(&[(LUMP_LEAFWATERDATA, 0, records)]);
        let bsp = BspFile::parse(&bytes).expect("synthetic leafwater bsp parses");
        let data = bsp.leaf_water_data().expect("leaf water data parses");
        assert_eq!(data.len(), 2);
        assert_eq!(data[0].surface_z, 12.5);
        assert_eq!(data[0].min_z, -40.0);
        assert_eq!(data[0].surface_texinfo, 7);
        assert_eq!(data[0].pad, 0);
        assert_eq!(data[1].surface_z, -3.25);
        assert_eq!(data[1].min_z, -128.0);
        assert_eq!(data[1].surface_texinfo, 19);

        // Empty lump -> empty vec.
        let empty = assemble_versioned_lumps(&[(LUMP_LEAFWATERDATA, 0, Vec::new())]);
        let bsp = BspFile::parse(&empty).expect("empty parses");
        assert!(bsp.leaf_water_data().expect("empty ok").is_empty());

        // Non-multiple-of-12 length is a typed error naming the lump.
        let bad = assemble_versioned_lumps(&[(LUMP_LEAFWATERDATA, 0, vec![0u8; 8])]);
        let bsp = BspFile::parse(&bad).expect("bad-length container parses");
        assert!(matches!(
            bsp.leaf_water_data(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_LEAFWATERDATA,
                length: 8,
                record_size: 12
            })
        ));
    }

    #[test]
    fn face_lightmap_accessors() {
        // Offsets verified in typed_geometry_lumps_round_trip above
        // (record bytes: styles @16, lightofs @20, mins @28, size @36).
        let lit = bare_face([0, 255, 255, 255], 4096, [4, 5]);
        assert_eq!(lit.lightofs(), 4096);
        assert_eq!(lit.styles(), &[0u8][..]);
        assert_eq!(lit.lightmap_mins(), [-3, 7]);
        assert_eq!(lit.lightmap_size(), [4, 5]);
        // Stored size is count-1 (SDK/Formats): [4,5] -> 5x6 samples.
        assert_eq!(lit.lightmap_sample_count(), Some([5, 6]));

        let multi = bare_face([0, 37, 33, 255], 0, [0, 0]);
        assert_eq!(multi.styles(), &[0u8, 37, 33][..]);
        // Stored [0,0] is a real 1x1 lightmap, not empty.
        assert_eq!(multi.lightmap_sample_count(), Some([1, 1]));

        let unlit = bare_face([255, 255, 255, 255], -1, [0, 0]);
        assert_eq!(unlit.lightofs(), -1);
        assert!(unlit.styles().is_empty());

        let full = bare_face([1, 2, 3, 4], 8, [9, 9]);
        assert_eq!(full.styles(), &[1u8, 2, 3, 4][..]);

        let negative = bare_face([0, 255, 255, 255], 0, [-1, 3]);
        assert_eq!(negative.lightmap_sample_count(), None);
    }

    #[test]
    fn lighting_lumps_round_trip() {
        // LDR lump 8 and HDR lump 53 payloads, both 4-aligned.
        let ldr: [u8; 8] = [10, 20, 30, 1, 40, 50, 60, 255];
        let hdr: [u8; 12] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        let total = HEADER_SIZE + ldr.len() + hdr.len();
        let mut file = vec![0u8; total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let write = |file: &mut Vec<u8>, idx: usize, off: usize, len: usize| {
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(len as i32).to_le_bytes());
        };
        write(&mut file, LUMP_LIGHTING, HEADER_SIZE, ldr.len());
        write(
            &mut file,
            LUMP_LIGHTING_HDR,
            HEADER_SIZE + ldr.len(),
            hdr.len(),
        );
        file[HEADER_SIZE..HEADER_SIZE + ldr.len()].copy_from_slice(&ldr);
        file[HEADER_SIZE + ldr.len()..].copy_from_slice(&hdr);

        let bsp = BspFile::parse(&file).expect("lighting bsp");
        assert_eq!(bsp.lighting().expect("ldr"), &ldr[..]);
        assert_eq!(bsp.lighting_hdr().expect("hdr"), &hdr[..]);

        // Empty lumps view as empty raw bytes (v19 maps have no HDR).
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.lighting().expect("ldr empty").is_empty());
        assert!(bsp.lighting_hdr().expect("hdr empty").is_empty());
    }

    // ---------- displacements (lumps 26/32/33/48/50) ----------

    fn dispinfo_record(power: i32, vert_start: i32, tri_start: i32) -> Vec<u8> {
        let mut rec = vec![0u8; 176];
        let patch = |buf: &mut [u8], at: usize, bytes: &[u8]| {
            buf[at..at + bytes.len()].copy_from_slice(bytes);
        };
        patch(&mut rec, 0, &1.0f32.to_le_bytes());
        patch(&mut rec, 4, &2.0f32.to_le_bytes());
        patch(&mut rec, 8, &3.0f32.to_le_bytes()); // start_position
        patch(&mut rec, 12, &vert_start.to_le_bytes());
        patch(&mut rec, 16, &tri_start.to_le_bytes());
        patch(&mut rec, 20, &power.to_le_bytes());
        patch(&mut rec, 24, &i32::MIN.to_le_bytes()); // minTess 0x80000000
        patch(&mut rec, 28, &30.0f32.to_le_bytes()); // smoothingAngle
        patch(&mut rec, 32, &1i32.to_le_bytes()); // contents
        patch(&mut rec, 36, &123u16.to_le_bytes()); // mapFace
        patch(&mut rec, 38, &0x0d36u16.to_le_bytes()); // garbage pad @38
        patch(&mut rec, 40, &5i32.to_le_bytes()); // lightmapAlphaStart
        patch(&mut rec, 44, &9i32.to_le_bytes()); // lightmapSamplePositionStart
        // All edge sub-neighbours start as none (0xFFFF); edge 0
        // sub0 is then set to neighbour 7 below.
        for off in [48usize, 54, 60, 66, 72, 78, 84, 90] {
            patch(&mut rec, off, &0xFFFFu16.to_le_bytes());
        }
        // Edge neighbor 0 @48: sub0 (7, orient1, span2, nspan3), sub1 none.
        patch(&mut rec, 48, &7u16.to_le_bytes());
        rec[50] = 1;
        rec[51] = 2;
        rec[52] = 3;
        patch(&mut rec, 54, &0xFFFFu16.to_le_bytes());
        // Corner neighbor 0 @96: [10, 11, none, none], count 2.
        patch(&mut rec, 96, &10u16.to_le_bytes());
        patch(&mut rec, 98, &11u16.to_le_bytes());
        patch(&mut rec, 100, &0xFFFFu16.to_le_bytes());
        patch(&mut rec, 102, &0xFFFFu16.to_le_bytes());
        rec[104] = 2;
        // AllowedVerts @136: bits 0 and 2 set in word 0.
        patch(&mut rec, 136, &0b101u32.to_le_bytes());
        rec
    }

    fn make_disp_bsp(power: i32, vert_start: i32, tri_start: i32) -> Vec<u8> {
        let dispinfo = dispinfo_record(power, vert_start, tri_start);
        // 25 verts (p2 grid): vert i = vector (0,0,1), dist i, alpha 0.5i.
        let mut verts = Vec::new();
        for i in 0..25 {
            put_vec3(&mut verts, [0.0, 0.0, 1.0]);
            put_f32(&mut verts, i as f32);
            put_f32(&mut verts, 0.5 * i as f32);
        }
        assert_eq!(verts.len(), 25 * 20);
        // 32 tri tags (p2): first is REMOVE, rest walkable|buildable.
        let mut tris = Vec::new();
        put_u16(&mut tris, DISPTRI_TAG_REMOVE);
        for _ in 1..32 {
            put_u16(&mut tris, 6);
        }
        let alphas: Vec<u8> = (0..12).collect();
        let lump50: Vec<u8> = vec![9, 9, 9, 9];
        assemble_versioned_lumps(&[
            (LUMP_DISPINFO, 0, dispinfo),
            (LUMP_DISP_VERTS, 0, verts),
            (LUMP_DISP_TRIS, 0, tris),
            (LUMP_DISP_LIGHTMAP_ALPHAS, 0, alphas),
            (LUMP_WATEROVERLAYS, 0, lump50),
        ])
    }

    #[test]
    fn disp_record_sizes_and_round_trip() {
        assert_eq!(std::mem::size_of::<DDispInfo>(), 176);
        assert_eq!(std::mem::size_of::<CDispVert>(), 20);
        assert_eq!(std::mem::size_of::<CDispTri>(), 2);
        assert_eq!(std::mem::size_of::<CDispNeighbor>(), 12);
        assert_eq!(std::mem::size_of::<CDispCornerNeighbors>(), 10);
        assert_eq!(std::mem::size_of::<CDispSubNeighbor>(), 6);

        let bytes = make_disp_bsp(2, 0, 0);
        let bsp = BspFile::parse(&bytes).expect("disp bsp");
        let infos = bsp.disp_infos().expect("disp_infos");
        assert_eq!(infos.len(), 1);
        let info = infos[0];
        assert_eq!(info.start_position, [1.0, 2.0, 3.0]);
        assert_eq!(info.disp_vert_start, 0);
        assert_eq!(info.disp_tri_start, 0);
        assert_eq!(info.power, 2);
        assert_eq!(info.disp_power(), 2);
        assert!(info.is_valid_power());
        assert_eq!(info.min_tess, i32::MIN);
        assert_eq!(info.smoothing_angle, 30.0);
        assert_eq!(info.contents, 1);
        assert_eq!(info.map_face, 123);
        assert_eq!(info.lightmap_alpha_start, 5);
        assert_eq!(info.lightmap_sample_position_start, 9);
        assert_eq!(info.subdivisions(), Some(4));
        assert_eq!(info.side_length(), Some(5));
        assert_eq!(info.vert_count(), Some(25));
        assert_eq!(info.tri_count(), Some(32));
        assert!(info.allows_vert(0));
        assert!(!info.allows_vert(1));
        assert!(info.allows_vert(2));
        assert!(!info.allows_vert(25), "past the p2 grid");
        let e0 = info.edge_neighbors[DISP_EDGE_LEFT];
        assert!(e0.is_valid());
        assert_eq!(e0.sub_neighbors[0].neighbor, 7);
        assert_eq!(e0.sub_neighbors[0].orientation, 1);
        assert_eq!(e0.sub_neighbors[0].span, 2);
        assert_eq!(e0.sub_neighbors[0].neighbor_span, 3);
        assert!(!e0.sub_neighbors[1].is_valid());
        assert!(!info.edge_neighbors[DISP_EDGE_TOP].is_valid());
        assert_eq!(
            info.corner_neighbors[DISP_CORNER_LL].valid_neighbors(),
            &[10u16, 11][..]
        );

        let verts = bsp.disp_verts_for(&info).expect("verts for");
        assert_eq!(verts.len(), 25);
        assert_eq!(verts[3].vector, [0.0, 0.0, 1.0]);
        assert_eq!(verts[3].dist, 3.0);
        assert_eq!(verts[3].alpha, 1.5);
        assert_eq!(
            verts[3].displaced_position([10.0, 20.0, 30.0]),
            [10.0, 20.0, 33.0]
        );

        let tris = bsp.disp_tris_for(&info).expect("tris for");
        assert_eq!(tris.len(), 32);
        assert!(tris[0].is_remove());
        assert!(tris[1].has_tag(DISPTRI_TAG_WALKABLE));
        assert!(!tris[1].is_remove());

        // Lightmap alphas: face size [1,1] -> 4 samples from start 5.
        let face = bare_face([0, 255, 255, 255], 0, [1, 1]);
        assert_eq!(info.lightmap_alpha_range(&face), Some(5..9));
        assert_eq!(
            bsp.disp_lightmap_alphas_for(&info, &face)
                .expect("alphas for"),
            &[5u8, 6, 7, 8][..]
        );
        assert_eq!(bsp.disp_multiblend().expect("lump50"), &[9u8, 9, 9, 9][..]);
        assert_eq!(
            bsp.water_overlays().expect("lump50 alias"),
            &[9u8, 9, 9, 9][..]
        );
        assert_eq!(bsp.disp_lightmap_alphas().expect("alphas").len(), 12);
    }

    #[test]
    fn disp_bad_power_and_ranges_are_typed_errors() {
        for power in [0, 1, 5, -1] {
            let bytes = make_disp_bsp(power, 0, 0);
            let bsp = BspFile::parse(&bytes).expect("parseable");
            let info = bsp.disp_infos().expect("infos")[0];
            assert!(!info.is_valid_power(), "power {power}");
            assert_eq!(info.side_length(), None);
            assert!(matches!(
                bsp.disp_verts_for(&info),
                Err(BspError::InvalidLumpData {
                    lump: LUMP_DISPINFO,
                    ..
                })
            ));
        }
        // Vert start past the 25-vert lump.
        let bytes = make_disp_bsp(2, 20, 0);
        let bsp = BspFile::parse(&bytes).expect("parseable");
        let info = bsp.disp_infos().expect("infos")[0];
        assert!(matches!(
            bsp.disp_verts_for(&info),
            Err(BspError::InvalidLumpData {
                lump: LUMP_DISP_VERTS,
                ..
            })
        ));
        // Tri start past the 32-tag lump (non-empty lump 48).
        let bytes = make_disp_bsp(2, 0, 30);
        let bsp = BspFile::parse(&bytes).expect("parseable");
        let info = bsp.disp_infos().expect("infos")[0];
        assert!(matches!(
            bsp.disp_tris_for(&info),
            Err(BspError::InvalidLumpData {
                lump: LUMP_DISP_TRIS,
                ..
            })
        ));
        // Negative starts.
        let bytes = make_disp_bsp(2, -1, 0);
        let bsp = BspFile::parse(&bytes).expect("parseable");
        let info = bsp.disp_infos().expect("infos")[0];
        assert!(bsp.disp_verts_for(&info).is_err());

        // Empty lumps view as empty; tris/alphas fall back to empty
        // slices, while verts_for with an invalid power errors.
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.disp_infos().expect("infos").is_empty());
        assert!(bsp.disp_verts().expect("verts").is_empty());
        assert!(bsp.disp_tris().expect("tris").is_empty());
        assert!(bsp.disp_lightmap_alphas().expect("alphas").is_empty());
        assert!(bsp.disp_multiblend().expect("lump50").is_empty());
        let zero_info = bsp.disp_infos().expect("infos");
        assert!(zero_info.is_empty());
        let bare = DDispInfo {
            start_position: [0.0; 3],
            disp_vert_start: 0,
            disp_tri_start: 0,
            power: 2,
            min_tess: 0,
            smoothing_angle: 0.0,
            contents: 0,
            map_face: 0,
            pad: 0,
            lightmap_alpha_start: 0,
            lightmap_sample_position_start: 0,
            edge_neighbors: [CDispNeighbor {
                sub_neighbors: [CDispSubNeighbor {
                    neighbor: 0xFFFF,
                    orientation: 0,
                    span: 0,
                    neighbor_span: 0,
                    pad: 0,
                }; 2],
            }; 4],
            corner_neighbors: [CDispCornerNeighbors {
                neighbors: [0xFFFF; 4],
                count: 0,
                pad: 0,
            }; 4],
            allowed_verts: [0; 10],
        };
        assert_eq!(bsp.disp_tris_for(&bare).expect("empty tris"), &[][..]);
        assert!(bsp.disp_verts_for(&bare).is_err(), "0 verts in lump");
    }

    #[test]
    fn disp_malformed_lump_lengths_are_typed_errors() {
        // Single-lump files with a non-multiple length (builder
        // asserts 4-alignment, so build these by hand).
        let make_single = |lump: usize, payload: Vec<u8>| -> Vec<u8> {
            let mut file = vec![0u8; HEADER_SIZE + payload.len()];
            file[0..4].copy_from_slice(b"VBSP");
            file[4..8].copy_from_slice(&20i32.to_le_bytes());
            let base = 8 + lump * 16;
            file[base..base + 4].copy_from_slice(&(HEADER_SIZE as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(payload.len() as i32).to_le_bytes());
            file[HEADER_SIZE..].copy_from_slice(&payload);
            file
        };
        let bytes = make_single(LUMP_DISPINFO, vec![0u8; 175]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.disp_infos(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_DISPINFO,
                record_size: 176,
                ..
            })
        ));
        let bytes = make_single(LUMP_DISP_VERTS, vec![0u8; 19]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.disp_verts(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_DISP_VERTS,
                record_size: 20,
                ..
            })
        ));
        let bytes = make_single(LUMP_DISP_TRIS, vec![0u8; 3]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.disp_tris(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_DISP_TRIS,
                record_size: 2,
                ..
            })
        ));
    }

    #[test]
    fn overlays_lump_decodes_packed_count_and_fields() {
        // One 352-byte record built field-by-field at FORMATS §2.12
        // offsets; face count/render order packed into one u16.
        let mut rec = vec![0u8; 352];
        let put = |rec: &mut [u8], at: usize, bytes: &[u8]| {
            rec[at..at + bytes.len()].copy_from_slice(bytes);
        };
        put(&mut rec, 0, &7i32.to_le_bytes()); // nId
        put(&mut rec, 4, &12i16.to_le_bytes()); // nTexInfo
        // 3 faces, render order 2: (2 << 14) | 3.
        put(&mut rec, 6, &((2u16 << 14) | 3).to_le_bytes());
        for (i, f) in [100i32, 200, 300].iter().enumerate() {
            put(&mut rec, 8 + i * 4, &f.to_le_bytes());
        }
        put(&mut rec, 264, &0.0f32.to_le_bytes());
        put(&mut rec, 268, &(-1.0f32).to_le_bytes()); // flU reversed, as shipped
        put(&mut rec, 272, &0.25f32.to_le_bytes());
        put(&mut rec, 276, &0.75f32.to_le_bytes());
        let uvp = [
            [-53.0f32, -68.0, 1.0],
            [-63.0, 68.0, 0.0],
            [56.0, 68.0, 0.0],
            [60.0, -68.0, 1.0],
        ];
        for (k, p) in uvp.iter().enumerate() {
            for (c, v) in p.iter().enumerate() {
                let at = 280 + k * 12 + c * 4;
                put(&mut rec, at, &v.to_le_bytes());
            }
        }
        put(&mut rec, 328, &(-4990.0f32).to_le_bytes());
        put(&mut rec, 332, &(-1360.0f32).to_le_bytes());
        put(&mut rec, 336, &(-32.0f32).to_le_bytes());
        put(&mut rec, 348, &1.0f32.to_le_bytes()); // basis normal (0,0,1): z at 340+8

        let mut file = vec![0u8; HEADER_SIZE + rec.len()];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let base = 8 + LUMP_OVERLAYS * 16;
        file[base..base + 4].copy_from_slice(&(HEADER_SIZE as i32).to_le_bytes());
        file[base + 4..base + 8].copy_from_slice(&(rec.len() as i32).to_le_bytes());
        file[HEADER_SIZE..].copy_from_slice(&rec);

        let bsp = BspFile::parse(&file).expect("parseable container");
        let overlays = bsp.overlays().expect("overlays parse");
        assert_eq!(overlays.len(), 1);
        let ov = &overlays[0];
        assert_eq!(ov.n_id, 7);
        assert_eq!(ov.texinfo, 12);
        assert_eq!(ov.face_count(), 3);
        assert_eq!(ov.render_order(), 2);
        assert_eq!(ov.referenced_faces(), &[100, 200, 300]);
        assert_eq!(ov.fl_u, [0.0, -1.0]);
        assert_eq!(ov.fl_v, [0.25, 0.75]);
        assert_eq!(ov.uv_points, uvp);
        assert_eq!(ov.origin, [-4990.0, -1360.0, -32.0]);
        assert_eq!(ov.basis_normal, [0.0, 0.0, 1.0]);
        assert_eq!(std::mem::size_of::<DOVerlay>(), 352);
    }

    #[test]
    fn disp_start_corner_rotation() {
        let corners = [
            [0.0, 0.0, 0.0],
            [128.0, 0.0, 0.0],
            [128.0, 128.0, 0.0],
            [0.0, 128.0, 0.0],
        ];
        assert_eq!(disp_start_corner(&corners, [0.0, 0.0, 0.0]), 0);
        assert_eq!(disp_start_corner(&corners, [128.0, 0.0, 0.0]), 1);
        assert_eq!(disp_start_corner(&corners, [128.0, 128.0, 0.0]), 2);
        assert_eq!(disp_start_corner(&corners, [0.0, 128.0, 0.0]), 3);
        // Nearest wins over exact equality elsewhere in the ring.
        assert_eq!(disp_start_corner(&corners, [127.0, 1.0, 0.0]), 1);
    }

    // ---------- texdata / texture names ----------

    /// BSP with 2 texdata records, 1 texinfo (flags 2048, texdata 1),
    /// and caller-supplied string data/table (string data last so lump
    /// offsets stay 4-aligned).
    fn make_texdata_bsp(string_data: &[u8], string_table: &[i32]) -> Vec<u8> {
        let mut texdata = Vec::new();
        // record 0
        for v in [0.25f32, 0.5, 0.75] {
            put_f32(&mut texdata, v);
        }
        put_i32(&mut texdata, 0); // name_index
        put_i32(&mut texdata, 512); // width
        put_i32(&mut texdata, 256); // height
        put_i32(&mut texdata, 512); // view_width
        put_i32(&mut texdata, 256); // view_height
        // record 1
        for v in [1.0f32, 0.0, 0.125] {
            put_f32(&mut texdata, v);
        }
        put_i32(&mut texdata, 1);
        put_i32(&mut texdata, 64);
        put_i32(&mut texdata, 64);
        put_i32(&mut texdata, 32);
        put_i32(&mut texdata, 32);
        assert_eq!(texdata.len(), 64);

        let mut texinfo = vec![0u8; 64];
        put_i32(&mut texinfo, 2048); // flags @64
        put_i32(&mut texinfo, 1); // texdata @68
        assert_eq!(texinfo.len(), 72);

        let mut table = Vec::new();
        for &off in string_table {
            put_i32(&mut table, off);
        }

        let lumps: [(usize, Vec<u8>); 4] = [
            (LUMP_TEXDATA, texdata),
            (LUMP_TEXINFO, texinfo),
            (LUMP_TEXDATA_STRING_TABLE, table),
            (LUMP_TEXDATA_STRING_DATA, string_data.to_vec()),
        ];
        let total: usize = lumps.iter().map(|(_, b)| b.len()).sum();
        let mut file = vec![0u8; HEADER_SIZE + total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut off = HEADER_SIZE;
        for (idx, bytes) in &lumps {
            assert_eq!(off % 4, 0, "lump {idx} offset must stay 4-aligned");
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(bytes.len() as i32).to_le_bytes());
            file[off..off + bytes.len()].copy_from_slice(bytes);
            off += bytes.len();
        }
        file
    }

    #[test]
    fn texdata_and_texture_names_round_trip() {
        assert_eq!(std::mem::size_of::<TexData>(), 32);
        // "DEV/DEV_MEASUREGENERIC01B" is 25 chars + NUL = offset 26 next.
        let data = b"DEV/DEV_MEASUREGENERIC01B\0NATURE/GRAVELFLOOR004A\0";
        let bytes = make_texdata_bsp(data, &[0, 26]);
        let bsp = BspFile::parse(&bytes).expect("texdata bsp");

        let tex_datas = bsp.tex_datas().expect("tex_datas");
        assert_eq!(tex_datas.len(), 2);
        let t0 = tex_datas[0];
        assert_eq!(t0.reflectivity, [0.25, 0.5, 0.75]);
        assert_eq!(t0.name_index, 0);
        assert_eq!(t0.width, 512);
        assert_eq!(t0.height, 256);
        assert_eq!(t0.view_width, 512);
        assert_eq!(t0.view_height, 256);
        let t1 = tex_datas[1];
        assert_eq!(t1.name_index, 1);
        assert_eq!((t1.width, t1.height), (64, 64));
        assert_eq!((t1.view_width, t1.view_height), (32, 32));

        assert_eq!(bsp.texdata_string_table().expect("table"), &[0, 26]);
        // Names come back in stored (uppercase) case; lowering is the
        // caller's material-lookup step.
        assert_eq!(
            bsp.texture_name(0).expect("name 0"),
            "DEV/DEV_MEASUREGENERIC01B"
        );
        assert_eq!(
            bsp.texture_name(1).expect("name 1"),
            "NATURE/GRAVELFLOOR004A"
        );
        assert_eq!(
            bsp.texdata_texture_name(1).expect("name via texdata"),
            "NATURE/GRAVELFLOOR004A"
        );

        let ti = bsp.tex_infos().expect("tex_infos")[0];
        assert_eq!(ti.flags, 2048);
        assert_eq!(ti.surface_flags(), 2048);
        assert_eq!(ti.texdata, 1);
    }

    #[test]
    fn texture_name_errors_are_typed_not_panics() {
        let data = b"DEV/DEV_MEASUREGENERIC01B\0NATURE/GRAVELFLOOR004A\0";
        let bsp_bytes = make_texdata_bsp(data, &[0, 26]);
        let bsp = BspFile::parse(&bsp_bytes).expect("bsp");
        for bad in [-1, 2, 99] {
            assert!(
                matches!(bsp.texture_name(bad), Err(BspError::InvalidTextureName { index, .. }) if index == bad),
                "index {bad}"
            );
        }
        assert!(matches!(
            bsp.texdata_texture_name(99),
            Err(BspError::InvalidTextureName { index: 99, .. })
        ));
        assert!(matches!(
            bsp.texdata_texture_name(-1),
            Err(BspError::InvalidTextureName { index: -1, .. })
        ));

        // Offset past the string data, negative offset.
        let bad_off_bytes = make_texdata_bsp(data, &[10_000]);
        let bad_off = BspFile::parse(&bad_off_bytes).expect("bsp");
        assert!(matches!(
            bad_off.texture_name(0),
            Err(BspError::InvalidTextureName { .. })
        ));
        let neg_off_bytes = make_texdata_bsp(data, &[-4]);
        let neg_off = BspFile::parse(&neg_off_bytes).expect("bsp");
        assert!(matches!(
            neg_off.texture_name(0),
            Err(BspError::InvalidTextureName { .. })
        ));
        // Unterminated name (no NUL before end of lump).
        let unterminated_bytes = make_texdata_bsp(b"NO_NUL_HERE", &[0]);
        let unterminated = BspFile::parse(&unterminated_bytes).expect("bsp");
        assert!(matches!(
            unterminated.texture_name(0),
            Err(BspError::InvalidTextureName { .. })
        ));
        // Non-UTF-8 name bytes.
        let non_utf8_bytes = make_texdata_bsp(&[0xff, 0x00], &[0]);
        let non_utf8 = BspFile::parse(&non_utf8_bytes).expect("bsp");
        assert!(matches!(
            non_utf8.texture_name(0),
            Err(BspError::InvalidTextureName { .. })
        ));

        // Empty lumps view as empty; any lookup is a typed error.
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.tex_datas().expect("tex_datas").is_empty());
        assert!(bsp.texdata_string_table().expect("table").is_empty());
        assert!(bsp.texdata_string_data().expect("data").is_empty());
        assert!(matches!(
            bsp.texture_name(0),
            Err(BspError::InvalidTextureName { .. })
        ));
    }

    // ---------- robustness fuzz-lite ----------

    #[test]
    fn truncation_never_panics() {
        let full = make_synthetic_bsp();
        let mut state: u64 = 0x853c_49e6_748f_ea9b;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        for _ in 0..1500 {
            let n = next() % (full.len() + 1);
            let slice = &full[..n];
            if let Ok(bsp) = BspFile::parse(slice) {
                let _ = bsp.lump_bytes(0);
                let _ = bsp.lump_bytes(LUMP_GAME_LUMP);
                let _ = bsp.entities_raw();
                if let Ok(gl) = bsp.game_lump() {
                    for e in &gl.entries {
                        let _ = StaticProps::parse(e.data, e.version);
                        let _ = DetailProps::parse(e.data, e.version);
                        let _ = DetailPropLighting::parse(e.data, e.version);
                    }
                }
                let _ = bsp.static_props();
                let _ = bsp.detail_props();
            }
            let _ = GameLump::parse(slice);
            let _ = StaticProps::parse(slice, 6);
            let _ = StaticProps::parse(slice, 4);
            let _ = DetailProps::parse(slice, 4);
            let _ = DetailPropLighting::parse(slice, 0);
        }
        // Bit-flip mutations of the header/game-lump region.
        for _ in 0..500 {
            let mut mutated = full.clone();
            let pos = next() % mutated.len().min(4096);
            mutated[pos] ^= (next() % 256) as u8;
            if let Ok(bsp) = BspFile::parse(&mutated) {
                let _ = bsp.game_lump();
                let _ = bsp.static_props();
                let _ = bsp.detail_props();
                let _ = bsp.detail_lighting(false);
            }
            let _ = GameLump::parse(&mutated[..mutated.len().min(4096)]);
        }
    }

    // ---------- real HL2 content (HL2_DIR-gated) ----------

    fn hl2_maps_dir() -> Option<std::path::PathBuf> {
        let root = std::path::PathBuf::from(std::env::var_os("HL2_DIR")?);
        [
            root.join("hl2").join("maps"),
            root.join("maps"),
            root.clone(),
        ]
        .into_iter()
        .find(|cand| cand.is_dir())
    }

    #[test]
    fn hl2_reference_map() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_trainstation_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read reference map");
        let bsp = BspFile::parse(&bytes).expect("parse reference map");
        assert_eq!(bsp.version, 20);
        assert_eq!(bsp.map_revision, 5366);

        let gl = bsp.game_lump().expect("game lump");
        let ids: Vec<String> = gl.entries.iter().map(|e| e.id_str()).collect();
        assert_eq!(ids, vec!["prpd", "tlpd", "hlpd", "prps"]);

        let prps_entry = gl.static_props_entry().expect("prps entry");
        assert_eq!(prps_entry.version, 6);
        // Exact-consumption arithmetic, independently of the parser.
        assert_eq!(
            4 + 86 * 128 + 4 + 807 * 2 + 4 + 300 * 64,
            prps_entry.data.len()
        );
        let sp = bsp.static_props().expect("static props").expect("present");
        assert_eq!(sp.version, 6);
        assert_eq!(sp.dict.len(), 86);
        assert_eq!(sp.leaves.len(), 807);
        assert_eq!(sp.props.len(), 300);
        assert_eq!(
            sp.dict[0],
            "models/props_trainstation/Ceiling_Truss001a.mdl"
        );
        let p0 = &sp.props[0];
        assert_eq!(p0.leaf_count, 2);
        assert_eq!(p0.solid, 6);
        assert_eq!(p0.flags, 16);
        assert!(
            (p0.origin[0] - -4208.07).abs() < 0.1,
            "origin {:?}",
            p0.origin
        );
        assert!(
            (p0.origin[1] - -2331.99).abs() < 0.1,
            "origin {:?}",
            p0.origin
        );
        assert_eq!(p0.angles, [0.0, 90.0, 0.0]);

        let prpd_entry = gl.detail_props_entry().expect("prpd entry");
        assert_eq!(prpd_entry.version, 4);
        assert_eq!(4 + 4 + 7 * 32 + 4 + 1010 * 52, prpd_entry.data.len());
        let dp = bsp.detail_props().expect("detail props").expect("present");
        assert_eq!(dp.version, 4);
        assert_eq!(dp.models.len(), 0);
        assert_eq!(dp.sprites.len(), 7);
        assert_eq!(dp.props.len(), 1010);

        for hdr in [false, true] {
            let lit = bsp.detail_lighting(hdr).expect("detail lighting");
            assert!(lit.is_some(), "tlpd/hlpd present in reference map");
            assert!(lit.expect("entry").entries.is_empty());
        }

        let raw = bsp.entities_raw().expect("entities");
        assert!(raw.starts_with(b"{"));
        assert!(String::from_utf8_lossy(raw).contains("worldspawn"));

        // Texdata / texture names: field order verified against the
        // shipped bytes (460 records of 32 bytes; string table[0] = 0).
        let tex_datas = bsp.tex_datas().expect("tex_datas");
        assert_eq!(tex_datas.len(), 460);
        assert_eq!(bsp.texdata_string_table().expect("table").len(), 460);
        let t0 = tex_datas[0];
        assert_eq!(t0.name_index, 0);
        assert_eq!((t0.width, t0.height), (128, 128));
        assert_eq!((t0.view_width, t0.view_height), (128, 128));
        assert_eq!(
            bsp.texture_name(t0.name_index).expect("name 0"),
            "DEV/DEV_MEASUREGENERIC01B"
        );
        assert_eq!(
            bsp.texdata_texture_name(1).expect("name 1"),
            "NATURE/GRAVELFLOOR004A"
        );
        for td in tex_datas {
            assert!(td.width > 0 && td.height > 0, "texdata dims {:?}", td);
            let name = bsp
                .texture_name(td.name_index)
                .expect("every texdata name resolves");
            assert!(!name.is_empty());
        }
        let ti1 = bsp.tex_infos().expect("tex_infos")[1];
        assert_eq!(ti1.texture_s(), [4.0, 0.0, 0.0, 0.0]);
        assert_eq!(ti1.texture_t(), [0.0, -4.0, 0.0, 0.0]);
        assert_eq!(ti1.surface_flags(), 2048);
        assert_eq!(ti1.texdata, 1);
    }

    #[test]
    fn hl2_coast_displacements() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let mut found = None;
        for name in ["d2_coast_01.bsp", "d2_coast_03.bsp"] {
            let path = maps.join(name);
            if path.exists() {
                let bytes = std::fs::read(&path).expect("read coast map");
                if !bytes.is_empty() {
                    found = Some((name, bytes));
                    break;
                }
            }
        }
        let Some((name, bytes)) = found else {
            eprintln!("skipping: no coast map found");
            return;
        };
        let bsp = BspFile::parse(&bytes).expect("parse coast map");
        let infos = bsp.disp_infos().expect("disp infos");
        let verts = bsp.disp_verts().expect("disp verts");
        let tris = bsp.disp_tris().expect("disp tris");
        eprintln!(
            "{name}: dispinfos={} dispverts={} disptris={} lm_alphas={} lump50={}",
            infos.len(),
            verts.len(),
            tris.len(),
            bsp.disp_lightmap_alphas().expect("lm alphas").len(),
            bsp.disp_multiblend().expect("lump50").len()
        );
        assert!(!infos.is_empty(), "{name}: expected displacements");
        let mut expected_verts = 0usize;
        let mut expected_tris = 0usize;
        for info in infos {
            assert!(info.is_valid_power(), "power {}", info.power);
            expected_verts += info.vert_count().expect("vert count");
            expected_tris += info.tri_count().expect("tri count");
            // Checked range accessors agree for every shipped disp.
            assert_eq!(
                bsp.disp_verts_for(info).expect("verts for").len(),
                info.vert_count().expect("vert count")
            );
            if !tris.is_empty() {
                assert_eq!(
                    bsp.disp_tris_for(info).expect("tris for").len(),
                    info.tri_count().expect("tri count")
                );
            }
        }
        assert_eq!(expected_verts, verts.len(), "{name} vert total");
        assert_eq!(expected_tris, tris.len(), "{name} tri total");
        if name == "d2_coast_01.bsp" {
            // Verified census (docs/FORMATS.md §4.1): 171x p2 + 40x p3.
            assert_eq!(infos.len(), 211);
            assert_eq!(verts.len(), 7515);
            assert_eq!(tris.len(), 10592);
        }
        // Lump 32/50 are empty in shipped HL2 coast maps.
        assert!(bsp.disp_lightmap_alphas().expect("lm alphas").is_empty());
        assert!(bsp.disp_multiblend().expect("lump50").is_empty());
        // Parent faces: coast disp faces all point back at themselves.
        let faces = bsp.faces().expect("faces");
        for (index, face) in faces.iter().enumerate() {
            if face.dispinfo >= 0 {
                let info = &infos[face.dispinfo as usize];
                assert_eq!(usize::from(info.map_face), index);
            }
        }
    }

    // ---------- displacement blend weights + multiblend ----------

    #[test]
    fn cdispvert_blend_weight_scale_and_clamps() {
        let vert = |alpha: f32| CDispVert {
            vector: [0.0, 0.0, 1.0],
            dist: 0.0,
            alpha,
        };
        // Shipped HL2 Paint Alpha is a 0..255-scale float (verified
        // on coast/trainstation bytes): 127.5 is the midpoint.
        assert_eq!(vert(0.0).blend_weight(), 0.0);
        assert_eq!(vert(255.0).blend_weight(), 1.0);
        assert_eq!(vert(127.5).blend_weight(), 0.5);
        assert_eq!(vert(51.0).blend_weight(), 0.2);
        // Out-of-range shipped outliers clamp instead of leaking.
        assert_eq!(vert(13181.5).blend_weight(), 1.0);
        assert_eq!(vert(-10.0).blend_weight(), 0.0);
        // Non-finite never poisons interpolation.
        assert_eq!(vert(f32::NAN).blend_weight(), 0.0);
        assert_eq!(vert(f32::INFINITY).blend_weight(), 0.0);
    }

    #[test]
    fn cdispmultiblend_dominant_second_layer_projection() {
        let mb = |alphas: [u8; 4]| CDispMultiBlend { alphas };
        // Base-only vertex: no second-texture weight.
        assert_eq!(mb([255, 0, 0, 0]).dominant_second_layer(), (1, 0.0));
        assert_eq!(mb([255, 0, 0, 0]).second_layer_weight(), 0.0);
        // Dominant non-base layer wins (documented projection).
        assert_eq!(mb([0, 128, 255, 64]).dominant_second_layer(), (2, 1.0));
        assert_eq!(
            mb([0, 0, 64, 128]).dominant_second_layer(),
            (3, 128.0 / 255.0)
        );
        // Ties resolve to the lowest layer index.
        assert_eq!(
            mb([10, 77, 77, 77]).dominant_second_layer(),
            (1, 77.0 / 255.0)
        );
        assert_eq!(mb([0, 255, 0, 0]).second_layer_weight(), 1.0);
    }

    /// HL2 coast sprite-dict audit (DEFECT 1 regression): the
    /// shipped `prpd` dict for `d2_coast_01` must resolve to
    /// exactly the `detail.vbsp` coastline grass entries, with
    /// indices used 0..10 and every atlas rect inside `[0, 1]`.
    ///
    /// How the expected entries were identified: decoded
    /// `materials/detail/detailsprites.vtf` (512x512 DXT5 in
    /// `hl2_textures_{000..011}.vpk`) and cropped each dict rect
    /// as a PPM — 7 of the 8 distinct rects are grass tufts /
    /// shrubs; the 8th, tile (288,288) at UV
    /// (0.563477,0.563477)-(0.811523,0.811523), is a pale
    /// seed-head/flower tuft. Cross-checked against the authored
    /// `detail.vbsp` (in `hl2_pak_dir.vpk`): coastline_grass01/02
    /// use tiles (288,0) 19x25, (0,0) 30x38, (144,0) 15x15,
    /// (144,144) 18x18, (288,144) 38x38 shrub;
    /// coastline_redgrass01 adds (144,144) 18x21, (0,0) 23x30,
    /// (144,288) 38x38 shrub, (0,288) 23x23 and (288,288) 42x42
    /// (amount 0.1 — the seed-head tile, genuinely compiled into
    /// coast by VBSP, 589 placements). Tile px (x,y) maps to UV
    /// ((x+0.5)/512, (y+0.5)/512) .. ((x+127.5)/512, (y+127.5)/512).
    /// Conclusion of the audit: index mapping (dict index, not
    /// record/model index), 0..1 UV units and UL/LR order all
    /// match the SDK client, VBSP and noclip; no rect is remapped.
    #[test]
    fn hl2_coast_sprite_dict_matches_detail_vbsp_grass_entries() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d2_coast_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read coast");
        let bsp = BspFile::parse(&bytes).expect("parse coast");
        let dp = bsp.detail_props().expect("detail").expect("prpd present");
        assert_eq!(dp.models.len(), 0, "coast has no detail models");
        assert_eq!(dp.sprites.len(), 10);
        // (tex rect, local w, local h) per dict index, from
        // detail.vbsp coastline sets (see doc comment above).
        let expected: [(f32, f32, f32, f32, f32, f32); 10] = [
            // (u0, v0, u1, v1, w, h) — tile (288,0) 19x25
            (0.563477, 0.000977, 0.811523, 0.249023, 19.0, 25.0),
            // tile (144,144) 18x18 (coastline_grass01 Model4)
            (0.282227, 0.282227, 0.530273, 0.530273, 18.0, 18.0),
            // tile (288,144) 38x38 shrub
            (0.563477, 0.282227, 0.811523, 0.530273, 38.0, 38.0),
            // tile (144,0) 15x15
            (0.282227, 0.000977, 0.530273, 0.249023, 15.0, 15.0),
            // tile (0,0) 30x38 (coastline_grass01 Model2)
            (0.000977, 0.000977, 0.249023, 0.249023, 30.0, 38.0),
            // tile (144,144) 18x21 (coastline_redgrass01 Model4)
            (0.282227, 0.282227, 0.530273, 0.530273, 18.0, 21.0),
            // tile (144,288) 38x38 shrub (redgrass Model5)
            (0.282227, 0.563477, 0.530273, 0.811523, 38.0, 38.0),
            // tile (288,288) 42x42 seed-heads (redgrass Model7)
            (0.563477, 0.563477, 0.811523, 0.811523, 42.0, 42.0),
            // tile (0,0) 23x30 (redgrass Model2; shares (0,0) rect)
            (0.000977, 0.000977, 0.249023, 0.249023, 23.0, 30.0),
            // tile (0,288) 23x23 (redgrass Model6)
            (0.000977, 0.563477, 0.249023, 0.811523, 23.0, 23.0),
        ];
        for (i, s) in dp.sprites.iter().enumerate() {
            let e = &expected[i];
            let tol = 1e-5;
            assert!(
                (s.tex_tlx - e.0).abs() < tol
                    && (s.tex_tly - e.1).abs() < tol
                    && (s.tex_lrx - e.2).abs() < tol
                    && (s.tex_lry - e.3).abs() < tol,
                "sprite {i} tex rect {:?}",
                s.texcoord()
            );
            assert!(
                (s.half_width() * 2.0 - e.4).abs() < 0.01,
                "sprite {i} local width {} != {}",
                s.half_width() * 2.0,
                e.4
            );
            assert!(
                (s.height().abs() - e.5).abs() < 0.01,
                "sprite {i} local height {} != {}",
                s.height().abs(),
                e.5
            );
            assert!(s.atlas_rect_inside(), "sprite {i} rect outside atlas");
        }
        // Every dict index is used by type-1 records; counts are
        // the shipped placement census.
        let mut counts = [0usize; 10];
        for p in &dp.props {
            assert_eq!(p.detail_type, 1, "coast detail props are all sprites");
            counts[p.dict_index as usize] += 1;
        }
        assert_eq!(
            counts,
            [4224, 2131, 1050, 4053, 1015, 1282, 1198, 589, 604, 585]
        );
        eprintln!(
            "coast sprite dict: 10 entries, 8 distinct atlas rects, \
             rect (0.563477,0.563477)-(0.811523,0.811523) used {}x \
             (detail.vbsp coastline_redgrass01 Model7 seed-head tile)",
            counts[7]
        );
    }

    /// HL2 displacement blend census (DEFECT 2): shipped Paint
    /// Alpha (lump 33 `CDispVert.alpha`, 0..255 float scale) must
    /// project to `[0, 1]` weights with real coverage on coast
    /// (211 disps) and trainstation (3 disps). Lump 63 multiblend
    /// and lump 32 lightmap alphas are empty in both maps, and
    /// lump 50 is water overlays — none carry blend data here.
    #[test]
    fn hl2_disp_blend_weights_coast_and_trainstation() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        for (name, expected_disps_with_blend) in [
            ("d2_coast_01.bsp", 142usize),
            ("d1_trainstation_01.bsp", 3usize),
        ] {
            let path = maps.join(name);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let bytes = std::fs::read(&path).expect("read map");
            let bsp = BspFile::parse(&bytes).expect("parse map");
            assert!(
                bsp.disp_multiblend_v21().expect("lump63").is_empty(),
                "{name}: lump 63 must be empty in HL2 v20"
            );
            assert!(
                bsp.disp_lightmap_alphas().expect("lump32").is_empty(),
                "{name}: lump 32 must be empty in shipped HL2"
            );
            let infos = bsp.disp_infos().expect("disp infos");
            let mut disps_with_blend = 0usize;
            let mut total_verts = 0usize;
            let mut nonzero = 0usize;
            let mut intermediate = 0usize;
            let mut full = 0usize;
            let mut min_w = f32::INFINITY;
            let mut max_w = f32::NEG_INFINITY;
            for info in infos {
                let weights = bsp.disp_blend_weights_for(info).expect("blend weights");
                assert_eq!(weights.len(), info.vert_count().expect("vert count"));
                let mut disp_nonzero = false;
                for &w in &weights {
                    assert!(
                        (0.0..=1.0).contains(&w),
                        "{name}: blend weight {w} outside [0,1]"
                    );
                    min_w = min_w.min(w);
                    max_w = max_w.max(w);
                    total_verts += 1;
                    if w > 0.0 {
                        nonzero += 1;
                        disp_nonzero = true;
                    }
                    if w > 0.0 && w < 1.0 {
                        intermediate += 1;
                    }
                    if w == 1.0 {
                        full += 1;
                    }
                }
                if disp_nonzero {
                    disps_with_blend += 1;
                }
            }
            eprintln!(
                "{name}: disps={} with_blend={} verts={} nonzero={} intermediate={} \
                 full={} weight_range=[{min_w:.4},{max_w:.4}]",
                infos.len(),
                disps_with_blend,
                total_verts,
                nonzero,
                intermediate,
                full
            );
            assert_eq!(
                disps_with_blend, expected_disps_with_blend,
                "{name}: displacement blend coverage drifted"
            );
            assert!(nonzero > 0 && intermediate > 0, "{name}: painted gradients");
            assert!(full > 0, "{name}: fully second-texture verts");
        }
    }

    #[test]
    fn hl2_all_maps_census() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&maps)
            .expect("read maps dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("bsp"))
            })
            .collect();
        paths.sort();
        assert!(!paths.is_empty(), "no .bsp files under {}", maps.display());
        let mut parsed_ok = 0usize;
        for path in &paths {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let bytes = std::fs::read(path).expect("read map");
            if name == "d2_coast_02.bsp" {
                assert_eq!(bytes.len(), 0, "d2_coast_02.bsp is the 0-byte map");
                assert!(matches!(BspFile::parse(&bytes), Err(BspError::TooShort(0))));
                continue;
            }
            // Every other shipped map must parse (incl. v19 intro/credits).
            let bsp =
                BspFile::parse(&bytes).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
            let gl = bsp
                .game_lump()
                .unwrap_or_else(|e| panic!("game lump {}: {e}", path.display()));
            assert!(gl.static_props_entry().is_some(), "{}: no prps/sprp", name);
            assert!(gl.detail_props_entry().is_some(), "{}: no prpd/dprp", name);
            let sp = bsp
                .static_props()
                .unwrap_or_else(|e| panic!("static props {}: {e}", name))
                .unwrap_or_else(|| panic!("{}: prps missing", name));
            // Exact consumption is enforced inside the parsers; re-derive
            // the byte total here as an independent check.
            let prps_len = gl.static_props_entry().expect("entry").data.len();
            let stride = match sp.version {
                4 => 56,
                5 => 60,
                6 => 64,
                7 => 72,
                v => panic!("{}: unexpected prps version {v}", name),
            };
            assert_eq!(
                4 + sp.dict.len() * 128 + 4 + sp.leaves.len() * 2 + 4 + sp.props.len() * stride,
                prps_len,
                "{}: prps does not consume exactly",
                name
            );
            let dp = bsp
                .detail_props()
                .unwrap_or_else(|e| panic!("detail props {}: {e}", name))
                .unwrap_or_else(|| panic!("{}: prpd missing", name));
            let prpd_len = gl.detail_props_entry().expect("entry").data.len();
            assert_eq!(
                4 + dp.models.len() * 128 + 4 + dp.sprites.len() * 32 + 4 + dp.props.len() * 52,
                prpd_len,
                "{}: prpd does not consume exactly",
                name
            );
            for hdr in [false, true] {
                if gl.detail_lighting_entry(hdr).is_some() {
                    let lit = bsp
                        .detail_lighting(hdr)
                        .unwrap_or_else(|e| panic!("detail lighting {} hdr={hdr}: {e}", name))
                        .expect("tlpd/hlpd entry present");
                    let len = gl.detail_lighting_entry(hdr).expect("entry").data.len();
                    assert_eq!(4 + lit.entries.len() * 5, len, "{}: tlpd/hlpd exact", name);
                }
            }
            parsed_ok += 1;
        }
        eprintln!(
            "census: {parsed_ok}/{} maps parsed + game lumps exact",
            paths.len()
        );
        assert!(parsed_ok > 0);
    }

    // ---------- cubemap samples (lump 42) ----------

    fn cubemap_record(origin: [i32; 3], size: u8, pad: [u8; 3]) -> Vec<u8> {
        let mut rec = Vec::with_capacity(16);
        for v in origin {
            put_i32(&mut rec, v);
        }
        rec.push(size);
        rec.extend_from_slice(&pad);
        assert_eq!(rec.len(), 16);
        rec
    }

    fn make_cubemap_bsp() -> Vec<u8> {
        let mut samples = cubemap_record([-5360, -1771, 26], 4, [0, 0, 0]);
        // Non-zero pad: the parser must preserve (not invent) it.
        samples.extend_from_slice(&cubemap_record([512, -64, 128], 0, [7, 8, 9]));
        assemble_versioned_lumps(&[(LUMP_CUBEMAPS, 0, samples)])
    }

    #[test]
    fn cubemap_lump_round_trip_and_names() {
        assert_eq!(std::mem::size_of::<DCubemapSample>(), 16);
        let bytes = make_cubemap_bsp();
        let bsp = BspFile::parse(&bytes).expect("cubemap bsp");
        let samples = bsp.cubemaps().expect("cubemaps");
        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].origin, [-5360, -1771, 26]);
        assert_eq!(samples[0].size, 4);
        assert_eq!(samples[0].pad, [0, 0, 0]);
        // size code 4 => 1 << (4 - 1) = 8 px (SDK), not literal 4.
        assert_eq!(samples[0].pixel_size(), 8);
        assert_eq!(samples[1].origin, [512, -64, 128]);
        assert_eq!(samples[1].size, 0);
        assert_eq!(samples[1].pad, [7, 8, 9]);
        // size 0 => default code 6 => 32 px.
        assert_eq!(samples[1].pixel_size(), CUBEMAP_DEFAULT_PIXEL_SIZE);
        assert_eq!(CUBEMAP_DEFAULT_PIXEL_SIZE, 32);
        // No separate HDR lump exists: the HDR accessor is the same slice.
        assert_eq!(bsp.cubemaps_hdr().expect("cubemaps hdr"), samples);

        // LDR/HDR material names (extension appended by callers).
        assert_eq!(
            cubemap_material_name("d1_trainstation_01", [-5360, -1771, 26], false),
            "materials/maps/d1_trainstation_01/c-5360_-1771_26"
        );
        assert_eq!(
            cubemap_material_name("d1_trainstation_01", [-5360, -1771, 26], true),
            "materials/maps/d1_trainstation_01/c-5360_-1771_26.hdr"
        );
        assert_eq!(
            samples[1].material_name("d2_coast_01", false),
            "materials/maps/d2_coast_01/c512_-64_128"
        );
        assert_eq!(
            samples[1].material_name("d2_coast_01", true),
            "materials/maps/d2_coast_01/c512_-64_128.hdr"
        );
        // Map-name normalisation: `.bsp` stripped, last component
        // taken, lowercased (the BSP does not store its own name).
        for map in [
            "d1_trainstation_01.bsp",
            "hl2/maps/D1_Trainstation_01.BSP",
            r"hl2\maps\D1_Trainstation_01.bsp",
            "maps/d1_trainstation_01/",
        ] {
            assert_eq!(
                cubemap_material_name(map, [-5360, -1771, 26], false),
                "materials/maps/d1_trainstation_01/c-5360_-1771_26",
                "map argument {map:?}"
            );
        }
    }

    #[test]
    fn cubemap_pixel_size_codes_and_malformed_length() {
        let sample = |size: u8| DCubemapSample {
            origin: [0, 0, 0],
            size,
            pad: [0, 0, 0],
        };
        assert_eq!(sample(0).pixel_size(), 32, "0 = default code 6");
        assert_eq!(sample(1).pixel_size(), 1);
        assert_eq!(sample(4).pixel_size(), 8);
        assert_eq!(sample(6).pixel_size(), 32, "explicit default code");
        assert_eq!(sample(12).pixel_size(), 2048);
        // Malformed huge codes saturate instead of overflowing.
        assert_eq!(sample(255).pixel_size(), u32::MAX);

        // 17-byte lump: not a multiple of the 16-byte record.
        let bytes = assemble_versioned_lumps(&[(LUMP_CUBEMAPS, 0, vec![0u8; 17])]);
        let bsp = BspFile::parse(&bytes).expect("parseable container");
        assert!(matches!(
            bsp.cubemaps(),
            Err(BspError::InvalidLumpLength {
                lump: LUMP_CUBEMAPS,
                length: 17,
                record_size: 16
            })
        ));

        // Empty lumps view as empty for both flavours.
        let empty = make_empty_bsp();
        let bsp = BspFile::parse(&empty).expect("empty bsp");
        assert!(bsp.cubemaps().expect("cubemaps").is_empty());
        assert!(bsp.cubemaps_hdr().expect("cubemaps hdr").is_empty());
        assert!(bsp.pakfile().expect("pakfile").is_empty());
    }

    /// Entry names from a pakfile ZIP central directory (test-only;
    /// the parser under test only exposes the raw lump-40 bytes).
    fn pakfile_entry_names(pak: &[u8]) -> Vec<String> {
        let tail_start = pak.len().saturating_sub(22 + 0xFFFF);
        let rel = pak[tail_start..]
            .windows(4)
            .rposition(|w| w == b"PK\x05\x06")
            .expect("pakfile has an end-of-central-directory record");
        let eocd = tail_start + rel;
        let u16_at = |off: usize| u16::from_le_bytes([pak[eocd + off], pak[eocd + off + 1]]);
        let u32_at = |off: usize| {
            u32::from_le_bytes([
                pak[eocd + off],
                pak[eocd + off + 1],
                pak[eocd + off + 2],
                pak[eocd + off + 3],
            ])
        };
        let count = usize::from(u16_at(10));
        let mut pos = u32_at(16) as usize;
        let mut names = Vec::with_capacity(count);
        for _ in 0..count {
            assert_eq!(&pak[pos..pos + 4], b"PK\x01\x02", "central entry at {pos}");
            let field =
                |off: usize| usize::from(u16::from_le_bytes([pak[pos + off], pak[pos + off + 1]]));
            let name_len = field(28);
            let extra_len = field(30);
            let comment_len = field(32);
            names.push(
                String::from_utf8_lossy(&pak[pos + 46..pos + 46 + name_len])
                    .into_owned()
                    .to_ascii_lowercase(),
            );
            pos += 46 + name_len + extra_len + comment_len;
        }
        names
    }

    /// HL2 cubemap census (P11): lump-42 samples of the two reference
    /// maps, their synthesised names, and where the baked VTFs
    /// actually live. Verified 2026-12-13 against this install: both
    /// maps ship every sample's LDR *and* HDR (`.hdr.vtf`) cubemap in
    /// the BSP pakfile (lump 40), and *no* `materials/maps/…` cubemap
    /// exists in any shipped `hl2/*_dir.vpk` — so the pakfile, not
    /// `hl2_textures`, is the resolve-first source for cubemaps.
    #[test]
    fn hl2_cubemaps_resolve_in_bsp_pakfile_not_vpk() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        // hl2_textures VPK next to the maps dir (`<root>/hl2/…`).
        let vpk_path = [
            maps.join("../hl2_textures_dir.vpk"),
            maps.join("../../hl2/hl2_textures_dir.vpk"),
        ]
        .into_iter()
        .find(|p| p.exists());
        let vpk = match &vpk_path {
            Some(path) => Some(
                asset_vpk::VpkArchive::open(path)
                    .unwrap_or_else(|e| panic!("open {}: {e}", path.display())),
            ),
            None => {
                eprintln!("hl2_textures_dir.vpk not found; VPK census skipped");
                None
            }
        };

        // (file, map stem, sample count, first origin, first size
        // code, first pixel size, first LDR name, first HDR name)
        #[allow(clippy::type_complexity)]
        let cases: [(&str, &str, usize, [i32; 3], u8, u32, &str, &str); 2] = [
            (
                "d1_trainstation_01.bsp",
                "d1_trainstation_01",
                79,
                [-5360, -1771, 26],
                4,
                8,
                "materials/maps/d1_trainstation_01/c-5360_-1771_26",
                "materials/maps/d1_trainstation_01/c-5360_-1771_26.hdr",
            ),
            (
                "d2_coast_01.bsp",
                "d2_coast_01",
                70,
                [-12934, 522, 1608],
                0,
                32,
                "materials/maps/d2_coast_01/c-12934_522_1608",
                "materials/maps/d2_coast_01/c-12934_522_1608.hdr",
            ),
        ];
        for (file, map, expected, first_origin, first_size, first_px, first_ldr, first_hdr) in cases
        {
            let path = maps.join(file);
            if !path.exists() {
                eprintln!("skipping: {} not found", path.display());
                continue;
            }
            let bytes = std::fs::read(&path).expect("read map");
            let bsp = BspFile::parse(&bytes).expect("parse map");
            let samples = bsp.cubemaps().expect("cubemaps");
            assert_eq!(samples.len(), expected, "{map}: cubemap count");
            assert_eq!(
                bsp.cubemaps_hdr().expect("cubemaps hdr").len(),
                expected,
                "{map}: no separate HDR lump, same samples"
            );
            assert_eq!(samples[0].origin, first_origin, "{map}: first origin");
            assert_eq!(samples[0].size, first_size, "{map}: first size code");
            assert_eq!(samples[0].pixel_size(), first_px, "{map}: first pixels");
            assert!(
                samples.iter().all(|s| s.pad == [0, 0, 0]),
                "{map}: shipped pad bytes are zero"
            );
            assert_eq!(
                cubemap_material_name(map, first_origin, false),
                first_ldr,
                "{map}: first LDR name"
            );
            assert_eq!(
                cubemap_material_name(map, first_origin, true),
                first_hdr,
                "{map}: first HDR name"
            );
            for s in samples.iter().take(3) {
                eprintln!(
                    "{map}: origin={:?} size_code={} px={} {} / {}",
                    s.origin,
                    s.size,
                    s.pixel_size(),
                    s.material_name(map, false),
                    s.material_name(map, true)
                );
            }

            // Pakfile (lump 40) holds every baked cubemap, both kinds.
            let pak_names: std::collections::HashSet<String> =
                pakfile_entry_names(bsp.pakfile().expect("pakfile"))
                    .into_iter()
                    .collect();
            let mut pak_ldr = 0usize;
            let mut pak_hdr = 0usize;
            let mut vpk_ldr = 0usize;
            let mut vpk_hdr = 0usize;
            for s in samples {
                if pak_names.contains(&format!("{}.vtf", s.material_name(map, false))) {
                    pak_ldr += 1;
                }
                if pak_names.contains(&format!("{}.vtf", s.material_name(map, true))) {
                    pak_hdr += 1;
                }
                if let Some(vpk) = &vpk {
                    if vpk
                        .find(&format!("{}.vtf", s.material_name(map, false)))
                        .is_some()
                    {
                        vpk_ldr += 1;
                    }
                    if vpk
                        .find(&format!("{}.vtf", s.material_name(map, true)))
                        .is_some()
                    {
                        vpk_hdr += 1;
                    }
                }
            }
            eprintln!(
                "{map}: cubemaps={} pakfile LDR={} HDR={} \
                 hl2_textures VPK LDR={} HDR={}",
                samples.len(),
                pak_ldr,
                pak_hdr,
                vpk_ldr,
                vpk_hdr
            );
            assert_eq!(pak_ldr, samples.len(), "{map}: all LDR in pakfile");
            assert_eq!(pak_hdr, samples.len(), "{map}: all HDR in pakfile");
            if vpk.is_some() {
                // Verified census: shipped hl2 VPKs contain no
                // per-map cubemaps at all (100% live in the pakfile).
                assert_eq!(vpk_ldr, 0, "{map}: no LDR cubemaps in hl2_textures");
                assert_eq!(vpk_hdr, 0, "{map}: no HDR cubemaps in hl2_textures");
            }
        }
    }

    // ---------- visibility lump (lump 4) ----------

    /// Synthetic VIS lump: 20 clusters, header 4 + 20*8 = 164 bytes.
    /// cluster 0: offset 0 (all visible); cluster 1: RLE row at 164
    /// = [0b00000101, 0, 1, 0b00000001] -> bytes [5, 0, 1];
    /// cluster 2: same row offset 164; all others offset 0.
    fn synthetic_vis_lump() -> Vec<u8> {
        let clusters = 20usize;
        let header_len = 4 + clusters * 8;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(clusters as i32).to_le_bytes());
        for i in 0..clusters {
            let pvs = if i == 1 || i == 2 {
                header_len as i32
            } else {
                0
            };
            let pas = 0i32;
            bytes.extend_from_slice(&pvs.to_le_bytes());
            bytes.extend_from_slice(&pas.to_le_bytes());
        }
        assert_eq!(bytes.len(), header_len);
        bytes.extend_from_slice(&[0b0000_0101, 0, 1, 0b0000_0001]);
        bytes
    }

    #[test]
    fn visibility_lump_decodes_rle_and_all_visible_rows() {
        let raw = synthetic_vis_lump();
        let vis = VisLump::parse(&raw).expect("synthetic vis parses");
        assert_eq!(vis.num_clusters(), 20);
        assert_eq!(vis.row_bytes(), 3);
        assert_eq!(vis.pvs_all_visible(0), Some(true));
        assert_eq!(vis.pvs_row(0).expect("cluster 0"), None);
        // LSB-first: byte 5 = clusters 0 and 2; zero run of 1 byte skips
        // clusters 8..15; byte 1 = cluster 16.
        let row = vis.pvs_row(1).expect("cluster 1").expect("stored row");
        assert_eq!(row, vec![0b0000_0101, 0, 0b0000_0001]);
        assert_eq!(vis.pvs_row(2).expect("cluster 2"), Some(row.clone()));
        assert_eq!(vis.pvs_row(19).expect("cluster 19"), None);
        assert!(vis.pvs_row(20).is_err(), "out-of-range cluster is an error");

        // Empty lump parses as zero clusters; malformed headers/offsets/
        // RLE rows are typed errors, never panics.
        let empty = VisLump::parse(&[]).expect("empty vis");
        assert_eq!(empty.num_clusters(), 0);
        assert!(VisLump::parse(&[1, 0]).is_err(), "short header");
        assert!(
            VisLump::parse(&(-1i32).to_le_bytes()).is_err(),
            "negative cluster count"
        );

        // Stored offset pointing past the lump.
        let mut bad_offset = raw.clone();
        let base = 4 + 8;
        bad_offset[base..base + 4].copy_from_slice(&9999i32.to_le_bytes());
        assert!(matches!(
            VisLump::parse(&bad_offset),
            Err(BspError::InvalidLumpData {
                lump: LUMP_VISIBILITY,
                ..
            })
        ));

        // Truncated RLE row (header_len is 164, row needs bytes 164..168).
        let mut cut = raw[..166].to_vec();
        cut[base..base + 4].copy_from_slice(&164i32.to_le_bytes());
        assert!(VisLump::parse(&cut).is_err(), "truncated RLE row");

        let mut zero_run = raw.clone();
        let row_start = 164;
        zero_run[row_start..].copy_from_slice(&[0, 0, 0, 0]);
        assert!(VisLump::parse(&zero_run).is_err(), "zero-length run");

        // Round-trip through a BSP container (`BspFile::visibility_lump`).
        let file = assemble_versioned_lumps(&[(LUMP_VISIBILITY, 0, raw.clone())]);
        let bsp = BspFile::parse(&file).expect("BSP with vis lump parses");
        let vis = bsp.visibility_lump().expect("vis lump accessor");
        assert_eq!(vis, VisLump::parse(&raw).expect("standalone parse"));
    }

    /// HL2_DIR-gated census: every shipped map's lump-4 visibility
    /// header parses and every non-zero PVS row decodes cleanly (M8 P38).
    #[test]
    fn hl2_visibility_lump_census() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let mut paths: Vec<std::path::PathBuf> = std::fs::read_dir(&maps)
            .expect("read maps dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|s| s.eq_ignore_ascii_case("bsp"))
            })
            .collect();
        paths.sort();
        let mut parsed = 0usize;
        let mut total_clusters = 0usize;
        let mut total_rows = 0usize;
        for path in &paths {
            let bytes = std::fs::read(path).expect("read map");
            if bytes.is_empty() {
                continue;
            }
            let bsp = BspFile::parse(&bytes).expect("parse map");
            let vis = bsp
                .visibility_lump()
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            assert!(
                vis.num_clusters() > 0,
                "{}: expected clusters",
                path.display()
            );
            // Decode every PVS row once (parse already validates them, this
            // pins the row length contract on shipped content).
            for cluster in 0..vis.num_clusters() {
                if vis.pvs_all_visible(cluster) == Some(false) {
                    let row = vis
                        .pvs_row(cluster)
                        .expect("stored row decodes")
                        .expect("non-zero offset yields bits");
                    assert_eq!(row.len(), vis.row_bytes());
                    total_rows += 1;
                }
            }
            total_clusters += vis.num_clusters();
            parsed += 1;
        }
        eprintln!(
            "visibility census: {parsed} maps, {total_clusters} clusters, {total_rows} stored rows decoded"
        );
        assert!(parsed >= 70, "expected shipped map set, parsed {parsed}");
        assert!(total_rows > 0);
    }
}
