//! BSP v20/v21 container: header, 64-entry lump directory, typed lump access,
//! and the game lump (`prps`/`prpd` legacy 4CCs, `sprp`/`dprp` aliases).
//!
//! Normative layouts: `docs/FORMATS.md`. Implemented by the `bsp` agent.
//! Public surface is a contract: extend, do not rename.

use std::borrow::Cow;

use thiserror::Error;

pub const LUMP_COUNT: usize = 64;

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
    #[error("malformed game lump: {0}")]
    GameLump(String),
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

#[derive(Debug)]
pub struct BspFile<'a> {
    pub version: i32,
    pub lumps: [Lump; LUMP_COUNT],
    data: Cow<'a, [u8]>,
}

impl<'a> BspFile<'a> {
    pub fn parse(_data: &'a [u8]) -> Result<Self, BspError> {
        todo!("implemented by the bsp agent")
    }

    pub fn lump_bytes(&self, _index: usize) -> Result<&[u8], BspError> {
        todo!("implemented by the bsp agent")
    }

    /// Raw entity-lump text (UTF-8-ish ASCII KeyValues).
    pub fn entities_raw(&self) -> Result<&[u8], BspError> {
        self.lump_bytes(0)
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
}

/// Parsed game lump: sub-lumps addressed by 4CC.
#[derive(Debug, Clone, Default)]
pub struct GameLump<'a> {
    pub entries: Vec<GameLumpEntry<'a>>,
}

impl<'a> GameLump<'a> {
    pub fn parse(_bytes: &'a [u8]) -> Result<Self, BspError> {
        todo!("implemented by the bsp agent")
    }

    pub fn entry(&self, _id: &[u8; 4]) -> Option<&GameLumpEntry<'a>> {
        None
    }
}
