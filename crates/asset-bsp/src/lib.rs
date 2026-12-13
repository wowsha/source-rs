//! BSP container: header, 64-entry lump directory, typed lump access, and
//! the game lump (lump 35) — static props (`prps` legacy / `sprp` modern)
//! and detail props (`prpd` / `dprp`).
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
pub const LUMP_GAME_LUMP: usize = 35;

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
}
