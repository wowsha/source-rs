//! Read-only VPK support: `_dir.vpk` tree, multi-chunk archives, preload bytes.
//!
//! Format notes live in `docs/FORMATS.md` (VPK section). Cross-checked against
//! noclip.website `src/SourceEngine/VPK.ts` (MIT, see repo `NOTICE`); the
//! implementation below is an original reimplementation from the format
//! behaviour both sources describe.
//!
//! # Versions
//!
//! Both header versions are accepted: v1 (12-byte header, tree at offset 12)
//! and v2 (28-byte header, tree at offset 28, followed by embedded-chunk,
//! chunk-hash, self-hash and signature sections that are bounds-checked but
//! otherwise ignored). The tree itself is identical in both. Any other
//! version is rejected with [`VpkError::UnsupportedVersion`]. Supporting v2
//! is not optional in practice: every shipped HL2 `_dir.vpk` on the dev
//! machine is version 2 (see `docs/FORMATS.md` §8.1).
//!
//! # Duplicate entries
//!
//! If the tree lists the same normalized path twice, the later entry wins
//! (its content replaces the earlier one in place, keeping the earlier
//! entry's position in [`VpkArchive::entries`]). This matches noclip's
//! `Map.set` directory build and Source packed-store update semantics.
//!
//! # Content assembly
//!
//! An entry's bytes are its preload bytes (stored inline in the dir file)
//! followed by each chunk in tree order. A chunk whose `archive_index` is
//! [`EMBEDDED_ARCHIVE_INDEX`] lives in the dir file itself, at `offset`
//! bytes past the end of the directory tree (the start of the embedded
//! section); any other chunk lives in the sibling `_<index:03>.vpk` file at
//! absolute `offset`. Zero-length chunks contribute no bytes and their
//! files are never opened. The per-entry CRC is passed through unverified
//! (the engine does not enforce it for loose viewing; `docs/FORMATS.md`
//! §8.1).

#![forbid(unsafe_code)]

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use thiserror::Error;

/// VPK directory signature (`0x55aa1234`, stored little-endian).
pub const VPK_MAGIC: u32 = 0x55AA_1234;
/// `archive_index` value marking a chunk embedded in the `_dir.vpk` file.
pub const EMBEDDED_ARCHIVE_INDEX: u16 = 0x7FFF;
/// `archive_index` value terminating an entry's chunk list.
pub const CHUNK_TERMINATOR: u16 = 0xFFFF;

const HEADER_V1_SIZE: usize = 12;
const HEADER_V2_SIZE: usize = 28;

/// One contiguous run of an entry's payload stored in a chunk file (or, for
/// [`EMBEDDED_ARCHIVE_INDEX`], in the dir file past the directory tree).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VpkChunk {
    pub archive_index: u16,
    pub offset: u32,
    pub length: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VpkEntry {
    /// Normalized, lowercase, `/`-separated path including extension, e.g. `materials/foo.vmt`.
    pub path: String,
    /// CRC stored in the directory tree; passed through, never verified.
    pub crc: u32,
    /// Inline preload bytes (the first `preload.len()` bytes of the content).
    pub preload: Vec<u8>,
    /// All chunks in tree order. Empty for a preload-only entry.
    pub chunks: Vec<VpkChunk>,
    /// First chunk's archive index, or [`EMBEDDED_ARCHIVE_INDEX`] when the
    /// entry has no chunks. Kept for callers that only handle single-chunk
    /// entries; use [`VpkEntry::chunks`] for the full picture.
    pub archive_index: u16,
    /// First chunk's offset (0 when there are no chunks).
    pub offset: u32,
    /// First chunk's length (0 when there are no chunks).
    pub length: u32,
}

impl VpkEntry {
    /// Total content length: preload bytes plus all chunk lengths.
    pub fn byte_len(&self) -> u64 {
        self.preload.len() as u64
            + self
                .chunks
                .iter()
                .map(|chunk| u64::from(chunk.length))
                .sum::<u64>()
    }
}

#[derive(Debug, Error)]
pub enum VpkError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a VPK (bad magic 0x{0:08x})")]
    BadMagic(u32),
    #[error("unsupported VPK version {0}")]
    UnsupportedVersion(u32),
    #[error("corrupt VPK: {0}")]
    Corrupt(String),
    #[error("entry not found: {0}")]
    NotFound(String),
}

/// One opened `_dir.vpk` plus its sibling chunk files.
pub struct VpkArchive {
    pub dir_path: PathBuf,
    /// Header version found in the dir file (1 or 2).
    pub version: u32,
    pub entries: Vec<VpkEntry>,
    /// `dir_path` with the `_dir` suffix removed; chunk files are this
    /// path plus `_<index:03>.vpk`.
    base_path: PathBuf,
    /// Byte offset in the dir file where embedded-chunk data starts
    /// (immediately after the directory tree).
    embedded_base: u64,
    /// Byte offset in the dir file where embedded-chunk data ends.
    embedded_end: u64,
    /// Whole dir file contents. Dir files are pure metadata (hundreds of
    /// KiB at most), so reading one fully is cheap and keeps embedded
    /// chunks and their bounds checks trivially safe.
    dir_data: Vec<u8>,
}

impl fmt::Debug for VpkArchive {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VpkArchive")
            .field("dir_path", &self.dir_path)
            .field("version", &self.version)
            .field("entries", &self.entries)
            .field("embedded_base", &self.embedded_base)
            .field("embedded_end", &self.embedded_end)
            .field("dir_bytes", &self.dir_data.len())
            .finish()
    }
}

fn io_with_context(err: io::Error, context: String) -> VpkError {
    VpkError::Io(io::Error::new(err.kind(), format!("{context}: {err}")))
}

/// Lowercase, `/`-separated normalization shared by tree entries and
/// lookups: backslashes become slashes, empty and `.` segments are dropped
/// (which also strips leading slashes). Returns `None` for paths with a
/// `..` segment or no segments at all.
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

/// Derive the chunk-file base path from a `_dir.vpk` path:
/// `…/foo_dir.vpk` → `…/foo`, so chunk 3 is `…/foo_003.vpk`.
fn derive_base_path(dir_path: &Path) -> PathBuf {
    if let Some(name) = dir_path.file_name().and_then(|n| n.to_str()) {
        let lowered = name.to_ascii_lowercase();
        for suffix in ["_dir.vpk", ".vpk"] {
            if lowered.ends_with(suffix) {
                let stem = &name[..name.len() - suffix.len()];
                let mut base = dir_path.to_path_buf();
                base.set_file_name(stem);
                return base;
            }
        }
        return dir_path.to_path_buf();
    }
    // Non-UTF-8 file name: fall back to the file stem.
    match dir_path.file_stem() {
        Some(stem) => dir_path.with_file_name(stem),
        None => dir_path.to_path_buf(),
    }
}

/// Bounds-checked cursor over the directory tree region of the dir file.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], start: usize, end: usize) -> Self {
        Cursor {
            data,
            pos: start,
            end,
        }
    }

    fn remaining(&self) -> usize {
        self.end - self.pos
    }

    fn read_cstr(&mut self, what: &str) -> Result<String, VpkError> {
        // `pos <= end` is an invariant maintained by every read below.
        let rest = &self.data[self.pos..self.end];
        let Some(nul) = rest.iter().position(|&byte| byte == 0) else {
            return Err(VpkError::Corrupt(format!(
                "unterminated {what} string at tree offset {}",
                self.pos
            )));
        };
        let text = std::str::from_utf8(&rest[..nul]).map_err(|err| {
            VpkError::Corrupt(format!(
                "invalid UTF-8 in {what} at tree offset {}: {err}",
                self.pos
            ))
        })?;
        self.pos += nul + 1;
        Ok(text.to_owned())
    }

    fn read_u16(&mut self, what: &str) -> Result<u16, VpkError> {
        if self.remaining() < 2 {
            return Err(VpkError::Corrupt(format!(
                "unexpected end of directory tree reading {what} at offset {}",
                self.pos
            )));
        }
        let bytes: [u8; 2] = self.data[self.pos..self.pos + 2]
            .try_into()
            .expect("length checked above");
        self.pos += 2;
        Ok(u16::from_le_bytes(bytes))
    }

    fn read_u32(&mut self, what: &str) -> Result<u32, VpkError> {
        if self.remaining() < 4 {
            return Err(VpkError::Corrupt(format!(
                "unexpected end of directory tree reading {what} at offset {}",
                self.pos
            )));
        }
        let bytes: [u8; 4] = self.data[self.pos..self.pos + 4]
            .try_into()
            .expect("length checked above");
        self.pos += 4;
        Ok(u32::from_le_bytes(bytes))
    }

    fn take(&mut self, count: usize, what: &str) -> Result<&'a [u8], VpkError> {
        if count > self.remaining() {
            return Err(VpkError::Corrupt(format!(
                "{what} of {count} bytes at tree offset {} runs past the end of the directory tree ({})",
                self.pos, self.end
            )));
        }
        let slice = &self.data[self.pos..self.pos + count];
        self.pos += count;
        Ok(slice)
    }
}

struct ParsedDirectory {
    version: u32,
    entries: Vec<VpkEntry>,
    embedded_base: u64,
    embedded_end: u64,
}

fn parse_directory(data: &[u8]) -> Result<ParsedDirectory, VpkError> {
    if data.len() < HEADER_V1_SIZE {
        return Err(VpkError::Corrupt(format!(
            "VPK directory file is {} bytes; the smallest header is {HEADER_V1_SIZE} bytes",
            data.len()
        )));
    }

    let mut header = Cursor::new(data, 0, data.len());
    let magic = header.read_u32("signature")?;
    if magic != VPK_MAGIC {
        return Err(VpkError::BadMagic(magic));
    }
    let version = header.read_u32("version")?;
    let tree_size = u64::from(header.read_u32("tree size")?);

    let (header_size, embedded_end) = match version {
        1 => (HEADER_V1_SIZE, data.len() as u64),
        2 => {
            if data.len() < HEADER_V2_SIZE {
                return Err(VpkError::Corrupt(format!(
                    "VPK v2 directory file is {} bytes; its header alone is {HEADER_V2_SIZE} bytes",
                    data.len()
                )));
            }
            let embedded_size = u64::from(header.read_u32("embedded chunk size")?);
            let chunk_hashes_size = u64::from(header.read_u32("chunk hashes size")?);
            let self_hashes_size = u64::from(header.read_u32("self hashes size")?);
            let signature_size = u64::from(header.read_u32("signature size")?);
            let required = (HEADER_V2_SIZE as u64)
                .checked_add(tree_size)
                .and_then(|size| size.checked_add(embedded_size))
                .and_then(|size| size.checked_add(chunk_hashes_size))
                .and_then(|size| size.checked_add(self_hashes_size))
                .and_then(|size| size.checked_add(signature_size))
                .ok_or_else(|| VpkError::Corrupt("v2 section sizes overflow".to_string()))?;
            if required > data.len() as u64 {
                return Err(VpkError::Corrupt(format!(
                    "v2 header sections (tree {tree_size} + embedded {embedded_size} + \
                     chunk hashes {chunk_hashes_size} + self hashes {self_hashes_size} + \
                     signature {signature_size}, plus {HEADER_V2_SIZE}-byte header) need \
                     {required} bytes but the file is {} bytes",
                    data.len()
                )));
            }
            (
                HEADER_V2_SIZE,
                HEADER_V2_SIZE as u64 + tree_size + embedded_size,
            )
        }
        other => return Err(VpkError::UnsupportedVersion(other)),
    };

    let tree_end = (header_size as u64).checked_add(tree_size).ok_or_else(|| {
        VpkError::Corrupt(format!(
            "directory tree size {tree_size} overflows with a {header_size}-byte header"
        ))
    })?;
    if tree_end > data.len() as u64 {
        return Err(VpkError::Corrupt(format!(
            "directory tree ends at byte {tree_end} but the file is only {} bytes",
            data.len()
        )));
    }
    // `tree_end <= data.len()`, so this cast cannot truncate.
    let tree_end = tree_end as usize;

    let mut cursor = Cursor::new(data, header_size, tree_end);
    let mut entries: Vec<VpkEntry> = Vec::new();

    loop {
        let ext = cursor.read_cstr("extension")?;
        if ext.is_empty() {
            break;
        }
        loop {
            let dir = cursor.read_cstr("directory")?;
            if dir.is_empty() {
                break;
            }
            loop {
                let filename = cursor.read_cstr("filename")?;
                if filename.is_empty() {
                    break;
                }
                let crc = cursor.read_u32("entry CRC")?;
                let preload_len = usize::from(cursor.read_u16("preload length")?);

                let mut chunks: Vec<VpkChunk> = Vec::new();
                loop {
                    let archive_index = cursor.read_u16("chunk archive index")?;
                    if archive_index == CHUNK_TERMINATOR {
                        break;
                    }
                    let offset = cursor.read_u32("chunk offset")?;
                    let length = cursor.read_u32("chunk length")?;
                    chunks.push(VpkChunk {
                        archive_index,
                        offset,
                        length,
                    });
                }

                let preload = cursor.take(preload_len, "preload data")?.to_vec();

                // Root directory is stored as a single space; anything else
                // is a path prefix. Empty strings never reach here (they
                // terminate the loops above).
                let mut raw = String::new();
                if dir != " " {
                    raw.push_str(&dir);
                    raw.push('/');
                }
                raw.push_str(&filename);
                raw.push('.');
                raw.push_str(&ext);
                let Some(path) = normalize_path(&raw) else {
                    return Err(VpkError::Corrupt(format!(
                        "entry path {raw:?} is empty or contains a '..' traversal segment"
                    )));
                };

                let (archive_index, offset, length) = chunks
                    .first()
                    .map(|chunk| (chunk.archive_index, chunk.offset, chunk.length))
                    .unwrap_or((EMBEDDED_ARCHIVE_INDEX, 0, 0));
                let entry = VpkEntry {
                    path,
                    crc,
                    preload,
                    chunks,
                    archive_index,
                    offset,
                    length,
                };
                // Duplicate paths: the later entry wins, in place.
                match entries
                    .iter()
                    .position(|existing| existing.path == entry.path)
                {
                    Some(index) => entries[index] = entry,
                    None => entries.push(entry),
                }
            }
        }
    }

    if cursor.pos != tree_end {
        return Err(VpkError::Corrupt(format!(
            "directory tree walk stopped at byte {} but the header declares the tree ends at byte {tree_end}",
            cursor.pos
        )));
    }

    Ok(ParsedDirectory {
        version,
        entries,
        embedded_base: tree_end as u64,
        embedded_end,
    })
}

impl VpkArchive {
    /// Open a `_dir.vpk` file, parse its directory tree, and remember how
    /// to resolve sibling chunk files. Chunk files are opened lazily, per
    /// [`VpkArchive::read`] call; nothing but the (small) dir file is read
    /// eagerly.
    pub fn open(dir_vpk: impl AsRef<Path>) -> Result<Self, VpkError> {
        let dir_path = dir_vpk.as_ref().to_path_buf();
        let dir_data = fs::read(&dir_path).map_err(|err| {
            io_with_context(err, format!("reading VPK directory {}", dir_path.display()))
        })?;
        let parsed = parse_directory(&dir_data)?;
        Ok(VpkArchive {
            dir_path: dir_path.clone(),
            version: parsed.version,
            entries: parsed.entries,
            base_path: derive_base_path(&dir_path),
            embedded_base: parsed.embedded_base,
            embedded_end: parsed.embedded_end,
            dir_data,
        })
    }

    pub fn entries(&self) -> impl Iterator<Item = &VpkEntry> {
        self.entries.iter()
    }

    /// Look up an entry by path. The query is normalized the same way as
    /// tree paths (case-insensitive, `\` accepted, leading `/` ignored),
    /// so `Materials\Foo.VTF` finds the entry stored as
    /// `materials/foo.vtf`. Queries containing `..` never match.
    pub fn find(&self, path: &str) -> Option<&VpkEntry> {
        let normalized = normalize_path(path)?;
        self.entries.iter().find(|entry| entry.path == normalized)
    }

    /// Path of the chunk file holding `archive_index`
    /// (`<base>_<index:03>.vpk`). For [`EMBEDDED_ARCHIVE_INDEX`] this name
    /// does not exist on disk: embedded chunks are read from the dir file.
    pub fn chunk_path(&self, archive_index: u16) -> PathBuf {
        let mut os = self.base_path.clone().into_os_string();
        os.push(format!("_{archive_index:03}.vpk"));
        PathBuf::from(os)
    }

    /// Read an entry's full bytes (preload + archive payload).
    ///
    /// Every chunk range is bounds-checked against the actual chunk file
    /// size (or the embedded region of the dir file) before any bytes are
    /// copied; truncated or corrupt inputs yield [`VpkError::Corrupt`] or
    /// [`VpkError::Io`], never a panic.
    pub fn read(&self, entry: &VpkEntry) -> Result<Vec<u8>, VpkError> {
        let mut out: Vec<u8> = Vec::with_capacity(entry.preload.len());
        out.extend_from_slice(&entry.preload);

        for (index, chunk) in entry.chunks.iter().enumerate() {
            if chunk.length == 0 {
                continue;
            }
            let length = u64::from(chunk.length);
            if chunk.archive_index == EMBEDDED_ARCHIVE_INDEX {
                let start = self
                    .embedded_base
                    .checked_add(u64::from(chunk.offset))
                    .ok_or_else(|| {
                        VpkError::Corrupt(format!(
                            "entry '{}' embedded chunk {index} offset {} overflows",
                            entry.path, chunk.offset
                        ))
                    })?;
                let end = start.checked_add(length).ok_or_else(|| {
                    VpkError::Corrupt(format!(
                        "entry '{}' embedded chunk {index} range overflows",
                        entry.path
                    ))
                })?;
                if end > self.embedded_end {
                    return Err(VpkError::Corrupt(format!(
                        "entry '{}' embedded chunk {index} range [{start}, {end}) is \
                         outside the embedded region of {} (ends at {})",
                        entry.path,
                        self.dir_path.display(),
                        self.embedded_end
                    )));
                }
                // Bounds above imply both fit in the in-memory dir file.
                out.extend_from_slice(&self.dir_data[start as usize..end as usize]);
                continue;
            }

            let chunk_path = self.chunk_path(chunk.archive_index);
            let mut file = File::open(&chunk_path).map_err(|err| {
                io_with_context(
                    err,
                    format!(
                        "opening chunk file {} for entry '{}'",
                        chunk_path.display(),
                        entry.path
                    ),
                )
            })?;
            let file_len = file
                .metadata()
                .map_err(|err| {
                    io_with_context(
                        err,
                        format!(
                            "stating chunk file {} for entry '{}'",
                            chunk_path.display(),
                            entry.path
                        ),
                    )
                })?
                .len();
            let start = u64::from(chunk.offset);
            let end = start + length;
            if end > file_len {
                return Err(VpkError::Corrupt(format!(
                    "entry '{}' chunk {index} (archive {}, range [{start}, {end})) \
                     exceeds chunk file {} ({file_len} bytes)",
                    entry.path,
                    chunk.archive_index,
                    chunk_path.display()
                )));
            }
            file.seek(SeekFrom::Start(start)).map_err(|err| {
                io_with_context(
                    err,
                    format!(
                        "seeking in chunk file {} for entry '{}'",
                        chunk_path.display(),
                        entry.path
                    ),
                )
            })?;
            // `length <= file_len` was just checked against the real file,
            // so this allocation is proportional to bytes actually present.
            let out_start = out.len();
            out.resize(out_start + chunk.length as usize, 0);
            file.read_exact(&mut out[out_start..]).map_err(|err| {
                io_with_context(
                    err,
                    format!(
                        "reading chunk file {} for entry '{}'",
                        chunk_path.display(),
                        entry.path
                    ),
                )
            })?;
        }

        Ok(out)
    }

    pub fn read_path(&self, path: &str) -> Result<Vec<u8>, VpkError> {
        match self.find(path) {
            Some(entry) => self.read(entry),
            None => Err(VpkError::NotFound(path.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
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
                "asset-vpk-test-{name}-{}-{}",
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
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    /// `payload: None` records a chunk pointing at a file the writer never
    /// creates (length 5 at offset 0), for the missing-chunk test.
    struct ChunkSpec {
        index: u16,
        payload: Option<Vec<u8>>,
    }

    fn chunk(index: u16, payload: &[u8]) -> ChunkSpec {
        ChunkSpec {
            index,
            payload: Some(payload.to_vec()),
        }
    }

    struct EntrySpec {
        ext: &'static str,
        dir: &'static str,
        filename: &'static str,
        crc: u32,
        preload: Vec<u8>,
        chunks: Vec<ChunkSpec>,
    }

    fn entry(
        ext: &'static str,
        dir: &'static str,
        filename: &'static str,
        crc: u32,
        preload: &[u8],
        chunks: Vec<ChunkSpec>,
    ) -> EntrySpec {
        EntrySpec {
            ext,
            dir,
            filename,
            crc,
            preload: preload.to_vec(),
            chunks,
        }
    }

    struct Built {
        dir_vpk: PathBuf,
        file_bytes: Vec<u8>,
        tree_end: usize,
    }

    fn push_cstr(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(text.as_bytes());
        out.push(0);
    }

    /// Synthetic VPK writer. Each entry gets its own ext/dir group (valid,
    /// if unfashionable, tree layout). Chunk payloads are appended to the
    /// matching `_NNN.vpk` file; `0x7FFF` payloads go to the embedded blob
    /// written right after the tree.
    fn build_vpk(tmp: &TempDir, version: u32, specs: &[EntrySpec]) -> Built {
        // Resolve chunk offsets/lengths first: the tree embeds them.
        let mut chunk_files: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
        let mut embedded: Vec<u8> = Vec::new();
        let mut resolved: Vec<Vec<(u16, u32, u32)>> = Vec::with_capacity(specs.len());
        for spec in specs {
            let mut entry_chunks = Vec::with_capacity(spec.chunks.len());
            for chunk in &spec.chunks {
                match &chunk.payload {
                    Some(payload) => {
                        let target = if chunk.index == EMBEDDED_ARCHIVE_INDEX {
                            &mut embedded
                        } else {
                            chunk_files.entry(chunk.index).or_default()
                        };
                        let offset = target.len() as u32;
                        target.extend_from_slice(payload);
                        entry_chunks.push((chunk.index, offset, payload.len() as u32));
                    }
                    None => entry_chunks.push((chunk.index, 0, 5)),
                }
            }
            resolved.push(entry_chunks);
        }

        let mut tree: Vec<u8> = Vec::new();
        for (spec, chunks) in specs.iter().zip(&resolved) {
            push_cstr(&mut tree, spec.ext);
            push_cstr(&mut tree, spec.dir);
            push_cstr(&mut tree, spec.filename);
            tree.extend_from_slice(&spec.crc.to_le_bytes());
            tree.extend_from_slice(&(spec.preload.len() as u16).to_le_bytes());
            for &(index, offset, length) in chunks {
                tree.extend_from_slice(&index.to_le_bytes());
                tree.extend_from_slice(&offset.to_le_bytes());
                tree.extend_from_slice(&length.to_le_bytes());
            }
            tree.extend_from_slice(&CHUNK_TERMINATOR.to_le_bytes());
            tree.extend_from_slice(&spec.preload);
            push_cstr(&mut tree, ""); // end of filenames
            push_cstr(&mut tree, ""); // end of directories
        }
        push_cstr(&mut tree, ""); // end of extensions

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&VPK_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&(tree.len() as u32).to_le_bytes());
        if version == 2 {
            bytes.extend_from_slice(&(embedded.len() as u32).to_le_bytes());
            bytes.extend_from_slice(&0u32.to_le_bytes()); // chunk hashes
            bytes.extend_from_slice(&0u32.to_le_bytes()); // self hashes
            bytes.extend_from_slice(&0u32.to_le_bytes()); // signature
        }
        let tree_end = bytes.len() + tree.len();
        bytes.extend_from_slice(&tree);
        bytes.extend_from_slice(&embedded);

        let dir_vpk = tmp.join("sample_dir.vpk");
        fs::write(&dir_vpk, &bytes).expect("write dir vpk");
        for (index, contents) in &chunk_files {
            let name = format!("sample_{index:03}.vpk");
            fs::write(tmp.join(&name), contents).expect("write chunk vpk");
        }
        Built {
            dir_vpk,
            file_bytes: bytes,
            tree_end,
        }
    }

    fn sample_specs() -> Vec<EntrySpec> {
        vec![
            // Preload-only entry at the root (dir == " ").
            entry(
                "txt",
                " ",
                "README",
                0x1111_2222,
                b"preload-only-body",
                vec![],
            ),
            // Preload + one chunk in _000; mixed-case path pieces.
            entry(
                "TXT",
                "Docs/Sub",
                "HeLLo",
                0xDEAD_BEEF,
                b"HELLO-",
                vec![chunk(0, b"world")],
            ),
            // Duplicate of the previous path (different case): must win.
            entry(
                "txt",
                "DOCS/SUB",
                "HELLO",
                0x3333_4444,
                b"SECOND-",
                vec![chunk(1, b"wins")],
            ),
            // Binary payload in _000, no preload.
            entry(
                "bin",
                "data",
                "raw",
                0xABCD_EF01,
                b"",
                vec![chunk(0, &[0, 1, 2, 255])],
            ),
            // Two chunks across two chunk files.
            entry(
                "dat",
                "multi",
                "split",
                7,
                b"P:",
                vec![chunk(0, b"AA"), chunk(1, b"BB")],
            ),
            // Embedded chunk (stored in the dir file after the tree).
            entry(
                "cfg",
                " ",
                "embedded",
                9,
                b"",
                vec![chunk(EMBEDDED_ARCHIVE_INDEX, b"<embedded/>")],
            ),
        ]
    }

    #[test]
    fn synthetic_v1_round_trip() {
        let tmp = TempDir::new("v1");
        let built = build_vpk(&tmp, 1, &sample_specs());
        let archive = VpkArchive::open(&built.dir_vpk).expect("open synthetic v1");

        assert_eq!(archive.version, 1);
        let paths: Vec<&str> = archive.entries().map(|e| e.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "readme.txt",
                "docs/sub/hello.txt",
                "data/raw.bin",
                "multi/split.dat",
                "embedded.cfg"
            ],
            "normalized paths, duplicate collapsed in place"
        );

        // Duplicate policy: the later tree entry wins.
        let hello = archive.find("docs/sub/hello.txt").expect("hello entry");
        assert_eq!(
            hello.crc, 0x3333_4444,
            "later duplicate's CRC passes through"
        );
        assert_eq!(
            hello.archive_index, 1,
            "legacy fields mirror the winning chunk"
        );
        assert_eq!(hello.length, 4);
        assert_eq!(archive.read(hello).expect("read hello"), b"SECOND-wins");

        // Lookup normalization: case, backslashes, leading slash.
        assert!(archive.find("DOCS\\SUB\\HELLO.TXT").is_some());
        assert!(archive.find("/docs/sub/hello.txt").is_some());
        assert!(archive.find("missing.txt").is_none());
        assert!(archive.find("../docs/sub/hello.txt").is_none());

        // Preload-only entry: no chunks, entirely from the dir file.
        let readme = archive.find("readme.txt").expect("readme entry");
        assert_eq!(readme.crc, 0x1111_2222);
        assert!(readme.chunks.is_empty());
        assert_eq!(readme.archive_index, EMBEDDED_ARCHIVE_INDEX);
        assert_eq!(
            archive.read(readme).expect("read readme"),
            b"preload-only-body"
        );

        // Chunk payloads, multi-chunk concatenation, embedded chunk.
        assert_eq!(
            archive.read_path("data/raw.bin").expect("read raw"),
            [0, 1, 2, 255]
        );
        assert_eq!(
            archive.read_path("multi/split.dat").expect("read multi"),
            b"P:AABB"
        );
        assert_eq!(
            archive.read_path("embedded.cfg").expect("read embedded"),
            b"<embedded/>"
        );

        // CRC passthrough on a sample entry.
        assert_eq!(archive.find("data/raw.bin").expect("raw").crc, 0xABCD_EF01);

        // Missing path is a typed error, not a panic.
        assert!(matches!(
            archive.read_path("nope.txt"),
            Err(VpkError::NotFound(_))
        ));
    }

    #[test]
    fn synthetic_v2_round_trip() {
        let tmp = TempDir::new("v2");
        let built = build_vpk(&tmp, 2, &sample_specs());
        let archive = VpkArchive::open(&built.dir_vpk).expect("open synthetic v2");
        assert_eq!(archive.version, 2);
        assert_eq!(archive.entries().count(), 5);
        assert_eq!(
            archive
                .read_path("docs/sub/hello.txt")
                .expect("read v2 hello"),
            b"SECOND-wins"
        );
        assert_eq!(
            archive.read_path("embedded.cfg").expect("read v2 embedded"),
            b"<embedded/>"
        );
    }

    #[test]
    fn missing_chunk_file_is_an_io_error() {
        let tmp = TempDir::new("missing");
        let specs = vec![entry(
            "txt",
            "docs",
            "gone",
            1,
            b"",
            vec![ChunkSpec {
                index: 7,
                payload: None,
            }],
        )];
        let built = build_vpk(&tmp, 1, &specs);
        let archive = VpkArchive::open(&built.dir_vpk).expect("open");
        match archive.read_path("docs/gone.txt") {
            Err(VpkError::Io(err)) => {
                assert_eq!(err.kind(), io::ErrorKind::NotFound);
            }
            other => panic!("expected Io(NotFound), got {other:?}"),
        }
    }

    #[test]
    fn bad_magic_short_and_unsupported_version() {
        let tmp = TempDir::new("headers");
        let built = build_vpk(&tmp, 1, &sample_specs());

        // Bad magic.
        let mut bad = built.file_bytes.clone();
        bad[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let bad_path = tmp.join("badmagic_dir.vpk");
        fs::write(&bad_path, &bad).expect("write bad magic");
        assert!(matches!(
            VpkArchive::open(&bad_path),
            Err(VpkError::BadMagic(0x1234_5678))
        ));

        // Empty and sub-header files.
        for (name, bytes) in [("empty", Vec::new()), ("tiny", vec![0u8; 5])] {
            let path = tmp.join(&format!("{name}_dir.vpk"));
            fs::write(&path, &bytes).expect("write short file");
            assert!(
                matches!(VpkArchive::open(&path), Err(VpkError::Corrupt(_))),
                "{name} file must be Corrupt"
            );
        }

        // Unsupported version reports the version number.
        let future = build_vpk(&tmp, 99, &sample_specs());
        assert!(matches!(
            VpkArchive::open(&future.dir_vpk),
            Err(VpkError::UnsupportedVersion(99))
        ));
    }

    #[test]
    fn path_traversal_entry_is_rejected() {
        let tmp = TempDir::new("traversal");
        let specs = vec![entry(
            "txt",
            "../evil",
            "x",
            1,
            b"",
            vec![chunk(0, b"boom")],
        )];
        let built = build_vpk(&tmp, 1, &specs);
        assert!(matches!(
            VpkArchive::open(&built.dir_vpk),
            Err(VpkError::Corrupt(_))
        ));
    }

    #[test]
    fn truncation_never_panics() {
        let tmp = TempDir::new("truncate");
        let built = build_vpk(&tmp, 1, &sample_specs());
        let cut_path = tmp.join("cut_dir.vpk");

        // Every cut inside the header+tree must be a clean error at open.
        for len in 0..built.tree_end {
            fs::write(&cut_path, &built.file_bytes[..len]).expect("write cut");
            assert!(
                VpkArchive::open(&cut_path).is_err(),
                "open of {len}-byte cut must fail"
            );
        }

        // Every cut overall: open/read may succeed or fail, never panic.
        for len in 0..=built.file_bytes.len() {
            fs::write(&cut_path, &built.file_bytes[..len]).expect("write cut");
            if let Ok(archive) = VpkArchive::open(&cut_path) {
                for entry in archive.entries() {
                    let _ = archive.read(entry);
                }
                let _ = archive.read_path("docs/sub/hello.txt");
            }
        }
    }

    #[test]
    fn chunk_path_derivation() {
        let tmp = TempDir::new("paths");
        let built = build_vpk(&tmp, 1, &sample_specs());
        let archive = VpkArchive::open(&built.dir_vpk).expect("open");
        assert_eq!(archive.chunk_path(0), tmp.join("sample_000.vpk"));
        assert_eq!(archive.chunk_path(12), tmp.join("sample_012.vpk"));
    }
}
