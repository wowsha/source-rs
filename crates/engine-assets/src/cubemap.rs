//! Embedded BSP pakfile (lump 40 ZIP) reading and cubemap VTF decoding.
//!
//! Shipped HL2 maps store their baked lump-42 cubemaps inside the BSP
//! pakfile as `materials/maps/<map>/c<x>_<y>_<z>[.hdr].vtf` (all 78 shipped
//! HL2 maps use stored/uncompressed ZIP entries; verified 2026-12-16).
//! The [`PakFile`] reader keeps that map-local path self-contained in this
//! crate (no ZIP dependency): it parses the central directory directly and
//! supports stored entries (method 0). Compressed entries are reported as an
//! [`AssetError::Pak`] rather than silently failing, so custom maps using
//! deflate surface a clear diagnostic.
//!
//! [`AssetDb::cubemap`] decodes cubemap VTFs from the mounted content
//! (VPK/loose, e.g. an explicit `$envmap "some/cubemap"` reference), and
//! [`AssetDb::cubemap_from_pakfile`] decodes them from a map's embedded
//! pakfile. Both expose [`engine_core::scene::CubemapData`] with all six
//! faces at mip 0 in Source face order (+X, -X, +Y, -Y, +Z, -Z).

use std::collections::HashMap;

use asset_vtf::{MipData, VtfImage};
use engine_core::scene::CubemapData;

use crate::{AssetDb, AssetError, linear_rgba32f_to_rgba8, normalize_path, texture_asset_path};

/// One file in a parsed BSP pakfile ZIP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PakEntry {
    /// Normalized lowercase `/`-separated path, e.g. `materials/maps/.../c0_0_0.vtf`.
    pub name: String,
    /// ZIP compression method (`0` = stored; method 8/deflate is unsupported).
    pub method: u16,
    /// Byte offset of the entry's payload within the pakfile bytes.
    pub data_offset: usize,
    /// Compressed payload size in bytes.
    pub compressed_size: usize,
    /// Uncompressed payload size in bytes.
    pub uncompressed_size: usize,
}

/// A read-only view of a BSP pakfile (lump 40) ZIP archive.
///
/// Owns a copy of the archive bytes so the parsed entry table and payload
/// reads are self-contained. Parsing is bounds-checked and never panics on
/// malformed input.
#[derive(Debug, Clone, Default)]
pub struct PakFile {
    data: Vec<u8>,
    entries: HashMap<String, PakEntry>,
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    Some(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    let tail_len = bytes.len().min(22 + 0xFFFF);
    let tail_start = bytes.len() - tail_len;
    let tail = &bytes[tail_start..];
    for rel in (0..=tail.len().checked_sub(4)?).rev() {
        if &tail[rel..rel + 4] == b"PK\x05\x06" {
            let eocd = tail_start + rel;
            let comment_len = usize::from(read_u16(bytes, eocd + 20)?);
            if eocd.checked_add(22)?.checked_add(comment_len)? <= bytes.len() {
                return Some(eocd);
            }
        }
    }
    None
}

impl PakFile {
    /// Parse the ZIP central directory of a BSP pakfile.
    ///
    /// Returns [`AssetError::Pak`] when the archive is not a ZIP, lacks an
    /// end-of-central-directory record, or has truncated/out-of-bounds
    /// directory records.
    pub fn parse(bytes: &[u8]) -> Result<Self, AssetError> {
        let eocd = find_eocd(bytes)
            .ok_or_else(|| AssetError::Pak("no ZIP end-of-central-directory record".to_string()))?;
        let total_entries = usize::from(
            read_u16(bytes, eocd + 10)
                .ok_or_else(|| AssetError::Pak("truncated EOCD".to_string()))?,
        );
        let cd_size = read_u32(bytes, eocd + 12)
            .ok_or_else(|| AssetError::Pak("truncated EOCD".to_string()))?
            as usize;
        let cd_offset = read_u32(bytes, eocd + 16)
            .ok_or_else(|| AssetError::Pak("truncated EOCD".to_string()))?
            as usize;
        let cd_end = cd_offset
            .checked_add(cd_size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| AssetError::Pak("central directory out of bounds".to_string()))?;
        let _ = cd_end;

        let mut entries = HashMap::new();
        let mut pos = cd_offset;
        for index in 0..total_entries {
            let sig = bytes
                .get(pos..pos.saturating_add(4))
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?;
            if sig != b"PK\x01\x02" {
                return Err(AssetError::Pak(format!(
                    "bad central directory signature at entry {index}"
                )));
            }
            let flags = read_u16(bytes, pos + 8)
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?;
            let method = read_u16(bytes, pos + 10)
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?;
            let compressed_size = read_u32(bytes, pos + 20)
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?
                as usize;
            let uncompressed_size = read_u32(bytes, pos + 24)
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?
                as usize;
            let name_len = usize::from(
                read_u16(bytes, pos + 28)
                    .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?,
            );
            let extra_len = usize::from(
                read_u16(bytes, pos + 30)
                    .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?,
            );
            let comment_len = usize::from(
                read_u16(bytes, pos + 32)
                    .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?,
            );
            let local_offset = read_u32(bytes, pos + 42)
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?
                as usize;
            let name_start = pos + 46;
            let name_end = name_start
                .checked_add(name_len)
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| AssetError::Pak(format!("truncated entry name {index}")))?;
            let raw_name = String::from_utf8_lossy(&bytes[name_start..name_end]);
            if flags & 1 == 0 && !raw_name.ends_with('/') {
                if let Some(name) = normalize_path(&raw_name) {
                    let data_offset = bytes
                        .get(local_offset..local_offset.saturating_add(4))
                        .filter(|sig| *sig == b"PK\x03\x04")
                        .and_then(|_| {
                            let local_name_len = usize::from(read_u16(bytes, local_offset + 26)?);
                            let local_extra_len = usize::from(read_u16(bytes, local_offset + 28)?);
                            local_offset
                                .checked_add(30)?
                                .checked_add(local_name_len)?
                                .checked_add(local_extra_len)
                        });
                    if let Some(data_offset) = data_offset {
                        entries.insert(
                            name.clone(),
                            PakEntry {
                                name,
                                method,
                                data_offset,
                                compressed_size,
                                uncompressed_size,
                            },
                        );
                    }
                }
            }
            pos = pos
                .checked_add(46)
                .and_then(|p| p.checked_add(name_len))
                .and_then(|p| p.checked_add(extra_len))
                .and_then(|p| p.checked_add(comment_len))
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| AssetError::Pak(format!("truncated central entry {index}")))?;
        }
        Ok(PakFile {
            data: bytes.to_vec(),
            entries,
        })
    }

    /// Number of regular-file entries in the archive.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the archive has no entries.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Whether `path` (normalized like all asset paths) is in the archive.
    pub fn contains(&self, path: &str) -> bool {
        normalize_path(path).is_some_and(|name| self.entries.contains_key(&name))
    }

    /// Read entry `path` (case-insensitive, `/` or `\\` accepted). `Ok(None)`
    /// when absent; [`AssetError::Pak`] for compressed or truncated entries.
    pub fn read(&self, path: &str) -> Result<Option<Vec<u8>>, AssetError> {
        let Some(name) = normalize_path(path) else {
            return Ok(None);
        };
        let Some(entry) = self.entries.get(&name) else {
            return Ok(None);
        };
        if entry.method != 0 {
            return Err(AssetError::Pak(format!(
                "compressed pakfile entry {name} (ZIP method {}) is unsupported",
                entry.method
            )));
        }
        let end = entry
            .data_offset
            .checked_add(entry.compressed_size)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| AssetError::Pak(format!("entry {name} data out of bounds")))?;
        Ok(Some(self.data[entry.data_offset..end].to_vec()))
    }
}

/// Convert a decoded VTF cubemap's face-0 mip-0 chain to [`CubemapData`].
/// `None` when the image is not a cubemap, lacks six faces, has non-square
/// or mismatched face sizes, or malformed pixel data.
fn vtf_to_cubemap(name: &str, image: &VtfImage) -> Option<CubemapData> {
    if !image.is_cubemap || image.faces.len() < 6 {
        return None;
    }
    let mut faces: [Vec<u8>; 6] = std::array::from_fn(|_| Vec::new());
    let mut size: Option<u32> = None;
    for (face, slot) in faces.iter_mut().enumerate() {
        let mip = image.faces[face].first()?;
        if mip.width == 0 || mip.width != mip.height {
            return None;
        }
        if let Some(expected) = size {
            if expected != mip.width {
                return None;
            }
        } else {
            size = Some(mip.width);
        }
        let rgba8 = match &mip.data {
            MipData::Rgba8(bytes) => bytes.clone(),
            MipData::Rgba32F(values) => linear_rgba32f_to_rgba8(values),
        };
        let expected_len = (mip.width as usize)
            .checked_mul(mip.height as usize)?
            .checked_mul(4)?;
        if rgba8.len() != expected_len {
            return None;
        }
        *slot = rgba8;
    }
    Some(CubemapData {
        name: name.to_string(),
        size: size?,
        faces,
    })
}

impl AssetDb {
    /// Decode `materials/<path>.vtf` as a cubemap. Returns `Ok(None)` when
    /// the file is absent or is not a cubemap (spherical envmaps are
    /// ignored, matching noclip's `ParameterTexture` envmap rule).
    pub fn cubemap(&self, path: &str) -> Result<Option<CubemapData>, AssetError> {
        let Some(normalized) = texture_asset_path(path) else {
            return Ok(None);
        };
        let Some(bytes) = self.read_optional(&normalized)? else {
            return Ok(None);
        };
        let image = asset_vtf::decode(&bytes)?;
        Ok(vtf_to_cubemap(&normalized, &image))
    }

    /// Decode a cubemap VTF from a map's embedded BSP pakfile.
    /// `path` accepts the same forms as [`AssetDb::cubemap`] (with or
    /// without `materials/` and `.vtf`). `Ok(None)` when the entry is
    /// absent or not a cubemap.
    pub fn cubemap_from_pakfile(
        &self,
        pak: &PakFile,
        path: &str,
    ) -> Result<Option<CubemapData>, AssetError> {
        let Some(normalized) = texture_asset_path(path) else {
            return Ok(None);
        };
        let Some(bytes) = pak.read(&normalized)? else {
            return Ok(None);
        };
        let image = asset_vtf::decode(&bytes)?;
        Ok(vtf_to_cubemap(&normalized, &image))
    }

    /// Resolve a cubemap from the map pakfile first, then the mounted
    /// content (matching Source's map-local search order).
    pub fn resolve_cubemap(
        &self,
        pak: Option<&PakFile>,
        path: &str,
    ) -> Result<Option<CubemapData>, AssetError> {
        if let Some(pak) = pak {
            if let Some(cubemap) = self.cubemap_from_pakfile(pak, path)? {
                return Ok(Some(cubemap));
            }
        }
        self.cubemap(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let unique = format!(
                "engine-assets-cube-test-{name}-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::SeqCst)
            );
            let path = std::env::temp_dir().join(unique);
            fs::create_dir_all(&path).expect("create temp dir");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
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

    /// Minimal stored-entry ZIP builder (one local header + central dir
    /// entry per file) the pakfile reader consumes.
    fn build_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut central: Vec<u8> = Vec::new();
        for &(name, data) in entries {
            let local_offset = out.len() as u32;
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&[20, 0, 0, 0]); // version, flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method: stored
            out.extend_from_slice(&[0; 8]); // time/date + crc
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra len
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);

            central.extend_from_slice(b"PK\x01\x02");
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0]);
            central.extend_from_slice(&0u16.to_le_bytes()); // method
            central.extend_from_slice(&[0; 8]);
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes()); // extra len
            central.extend_from_slice(&0u16.to_le_bytes()); // comment len
            central.extend_from_slice(&0u16.to_le_bytes()); // disk start
            central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            central.extend_from_slice(&[0; 4]); // external attrs
            central.extend_from_slice(&local_offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&[0; 4]); // disk numbers
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    /// Minimal 7.5 cubemap VTF: `size`×`size` BGR888, six solid faces
    /// filled with the face index in every channel so face order is
    /// observable in the decoded RGBA.
    fn build_cubemap_vtf(size: u16, format: u32) -> Vec<u8> {
        let mut buf = vec![0u8; 80];
        buf[0..4].copy_from_slice(b"VTF\0");
        put_u32(&mut buf, 4, 7);
        put_u32(&mut buf, 8, 5); // minor 5: no spheremap face
        put_u32(&mut buf, 12, 80); // header size
        put_u16(&mut buf, 16, size);
        put_u16(&mut buf, 18, size);
        put_u32(&mut buf, 20, 0x4000); // ENVMAP flag
        put_u16(&mut buf, 24, 1); // frames
        put_u32(&mut buf, 48, 1.0f32.to_bits()); // bump scale
        put_u32(&mut buf, 52, format);
        buf[56] = 1; // mip count
        put_u32(&mut buf, 57, u32::MAX); // low-res format -1
        put_u16(&mut buf, 63, 1); // depth
        // BGR888: face index in B, G and R for each texel.
        for face in 0..6u8 {
            for _ in 0..(size as usize * size as usize) {
                buf.extend_from_slice(&[face, face, face]);
            }
        }
        buf
    }

    #[test]
    fn pakfile_parses_stored_entries_and_normalizes_paths() {
        let zip = build_zip(&[
            ("materials/maps/m/c0_0_0.vtf", b"vtf-bytes"),
            ("materials/other.txt", b"other"),
        ]);
        let pak = PakFile::parse(&zip).expect("parse stored zip");
        assert_eq!(pak.len(), 2);
        assert!(pak.contains("materials/maps/m/c0_0_0.vtf"));
        assert!(pak.contains("MATERIALS\\MAPS\\M\\C0_0_0.VTF"));
        assert_eq!(
            pak.read("materials/maps/m/c0_0_0.vtf").unwrap().as_deref(),
            Some(&b"vtf-bytes"[..])
        );
        assert_eq!(
            pak.read("materials\\other.txt").unwrap().as_deref(),
            Some(&b"other"[..])
        );
        assert_eq!(pak.read("materials/absent.vtf").unwrap(), None);
        assert_eq!(pak.read("../escape").unwrap(), None);
    }

    #[test]
    fn pakfile_rejects_corrupt_and_compressed_entries() {
        assert!(matches!(
            PakFile::parse(b"not a zip"),
            Err(AssetError::Pak(_))
        ));
        assert!(matches!(
            PakFile::parse(build_zip(&[]).get(..10).unwrap_or(&[])),
            Err(AssetError::Pak(_))
        ));
        // Mark the first entry compressed (method 8) in both headers.
        let mut zip = build_zip(&[("materials/a.vtf", b"data")]);
        put_u16(&mut zip, 8, 8);
        let cd = zip.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
        put_u16(&mut zip, cd + 10, 8);
        let pak = PakFile::parse(&zip).expect("parse compressed entry table");
        assert!(matches!(
            pak.read("materials/a.vtf"),
            Err(AssetError::Pak(_))
        ));
    }

    #[test]
    fn cubemap_vtf_decodes_six_faces_in_order() {
        let tmp = TempDir::new("cube");
        let dir = tmp
            .path
            .join("hl2")
            .join("materials")
            .join("maps")
            .join("m");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("c1_2_3.vtf"), build_cubemap_vtf(2, 3 /* BGR888 */)).unwrap();
        let db = AssetDb::open(&tmp.path).expect("open fixture");
        let cube = db
            .cubemap("maps/m/c1_2_3")
            .expect("cubemap lookup")
            .expect("cubemap resolves");
        assert_eq!(cube.size, 2);
        for (face, pixels) in cube.faces.iter().enumerate() {
            assert_eq!(pixels.len(), 2 * 2 * 4);
            // BGR888 face index replicated across all channels -> RGBA + alpha 255.
            assert_eq!(pixels[0], face as u8, "face {face} red channel");
            assert_eq!(pixels[3], 255, "face {face} alpha");
        }
        // Non-cubemap / missing files yield None, not an error.
        assert_eq!(db.cubemap("maps/m/absent").unwrap(), None);

        // Pakfile lookup uses the same decoder.
        let zip = build_zip(&[("materials/maps/m/c1_2_3.vtf", &build_cubemap_vtf(1, 3))]);
        let pak = PakFile::parse(&zip).expect("parse zip");
        let from_pak = db
            .cubemap_from_pakfile(&pak, "materials/maps/m/c1_2_3.vtf")
            .expect("pak cubemap decode")
            .expect("pak cubemap resolves");
        assert_eq!(from_pak.size, 1);
        assert_eq!(from_pak.faces.len(), 6);
        assert!(
            db.resolve_cubemap(Some(&pak), "maps/m/c1_2_3")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn hl2_trainstation_pakfile_cubemap_decodes() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let root = PathBuf::from(root);
        let db = match AssetDb::open(&root) {
            Ok(db) => db,
            Err(_) => return,
        };
        let bytes = match db.map_bytes("d1_trainstation_01") {
            Ok(bytes) => bytes,
            Err(_) => return,
        };
        let bsp = asset_bsp::BspFile::parse(&bytes).expect("parse trainstation");
        let samples = bsp.cubemaps().expect("cubemap lump");
        assert_eq!(samples.len(), 79);
        let pak_bytes = bsp.pakfile().expect("pakfile lump");
        let pak = PakFile::parse(pak_bytes).expect("parse trainstation pakfile");
        assert!(pak.len() > 100);
        let first = &samples[0];
        let ldr_name = format!("{}.vtf", first.material_name("d1_trainstation_01", false));
        let ldr = db
            .cubemap_from_pakfile(&pak, &ldr_name)
            .expect("pak LDR cubemap")
            .expect("first trainstation LDR cubemap resolves");
        assert_eq!(ldr.size, first.pixel_size());
        assert_eq!(ldr.faces.len(), 6);
        for face in &ldr.faces {
            assert_eq!(face.len(), (ldr.size * ldr.size * 4) as usize);
            assert!(
                face.chunks_exact(4)
                    .any(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
            );
        }
        let hdr_name = format!("{}.vtf", first.material_name("d1_trainstation_01", true));
        let hdr = db
            .cubemap_from_pakfile(&pak, &hdr_name)
            .expect("pak HDR cubemap")
            .expect("first trainstation HDR cubemap resolves");
        assert_eq!(hdr.size, first.pixel_size());
        // The HL2 VPKs contain no per-map cubemap; only the pakfile has it.
        assert_eq!(db.cubemap(&ldr_name).unwrap(), None);
    }
}
