//! Sprite-sheet metadata (`VTF_RSRC_SHEET`, resource type 0x10000000).
//!
//! Particle sprite card materials carrying a VTF sheet resource map animation
//! sequences onto sprite-sheet rectangles. Each frame lists UV rectangles
//! (version 1 stores four equivalent orientation variants; the first is used)
//! and a frame duration. Sequence playback yields a pair of UV scale/bias
//! rectangles plus an interpolation factor between them, mirroring the
//! frame-blend inputs of Source's SpriteCard shader (semantic reference:
//! noclip `ParticleSystem.ts` `Sheet`, MIT; reimplemented in Rust).

/// One UV rectangle for a frame: `[u0, v0, u1, v1]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SheetFrame {
    pub coords: [[f32; 4]; 4],
    pub duration: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SheetSequence {
    pub clamp: bool,
    pub duration: f32,
    pub frames: Vec<SheetFrame>,
}

/// Parsed sprite sheet resource.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sheet {
    pub sequences: Vec<Option<SheetSequence>>,
}

fn u32_at(bytes: &[u8], off: usize) -> Option<u32> {
    let b = bytes.get(off..off + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn f32_at(bytes: &[u8], off: usize) -> Option<f32> {
    Some(f32::from_bits(u32_at(bytes, off)?))
}

fn from_coord(c: [f32; 4]) -> [f32; 4] {
    // [scale_u, scale_v, bias_u, bias_v]
    [c[2] - c[0], c[3] - c[1], c[0], c[1]]
}

impl Sheet {
    /// Parse the sheet resource payload (starting at the version field).
    pub fn parse(bytes: &[u8]) -> Option<Sheet> {
        let version = u32_at(bytes, 0)?;
        if version > 1 {
            return None;
        }
        let coords_per_frame = if version == 1 { 4 } else { 1 };
        let sequence_count = u32_at(bytes, 4)? as usize;
        if sequence_count > 4096 {
            return None;
        }
        let mut sequences: Vec<Option<SheetSequence>> = vec![None; sequence_count.max(1)];
        let mut off = 8usize;
        for _ in 0..sequence_count {
            let sequence_no = u32_at(bytes, off)? as usize;
            off += 4;
            let clamp = u32_at(bytes, off)? != 0;
            off += 4;
            let frame_count = u32_at(bytes, off)? as usize;
            off += 4;
            let duration = f32_at(bytes, off)?;
            off += 4;
            if frame_count > 100_000 {
                return None;
            }
            let mut frames = Vec::with_capacity(frame_count.min(4096));
            for _ in 0..frame_count {
                let frame_duration = f32_at(bytes, off)?;
                off += 4;
                let mut coords = [[0.0f32; 4]; 4];
                for c in coords.iter_mut().take(coords_per_frame) {
                    let u0 = f32_at(bytes, off)?;
                    let v0 = f32_at(bytes, off + 4)?;
                    let u1 = f32_at(bytes, off + 8)?;
                    let v1 = f32_at(bytes, off + 12)?;
                    off += 16;
                    *c = [u0, v0, u1, v1];
                }
                if coords_per_frame < 4 {
                    let first = coords[0];
                    for c in coords.iter_mut().skip(coords_per_frame) {
                        *c = first;
                    }
                }
                frames.push(SheetFrame {
                    coords,
                    duration: frame_duration,
                });
            }
            if sequence_no < sequences.len() {
                sequences[sequence_no] = Some(SheetSequence {
                    clamp,
                    duration,
                    frames,
                });
            }
        }
        Some(Sheet { sequences })
    }

    /// Extract and parse the sheet resource from raw VTF file bytes.
    ///
    /// Returns `None` when the VTF is older than 7.3, has no resource table,
    /// or has no sheet resource entry.
    pub fn from_vtf_bytes(vtf: &[u8]) -> Option<Sheet> {
        if vtf.len() < 80 || &vtf[0..4] != b"VTF\0" {
            return None;
        }
        let minor = u32_at(vtf, 8)?;
        if minor < 3 {
            return None;
        }
        let resource_count = u32_at(vtf, 68)? as usize;
        if resource_count == 0 || resource_count > 1024 || 80 + resource_count * 8 > vtf.len() {
            return None;
        }
        for i in 0..resource_count {
            let entry = 80 + i * 8;
            let type_bytes = vtf.get(entry..entry + 4)?;
            // Big-endian resource id 0x10000000 => bytes [0x10, 0, 0, 0].
            if type_bytes == [0x10, 0x00, 0x00, 0x00] {
                let offset = u32_at(vtf, entry + 4)? as usize;
                let size = u32_at(vtf, offset)? as usize;
                let start = offset.checked_add(4)?;
                let end = start.checked_add(size)?;
                let payload = vtf.get(start..end)?;
                return Sheet::parse(payload);
            }
        }
        None
    }

    /// Number of frames in `sequence_no`, if present.
    pub fn frame_count(&self, sequence_no: usize) -> Option<usize> {
        self.sequences
            .get(sequence_no)
            .and_then(|s| s.as_ref())
            .map(|s| s.frames.len())
    }

    /// Evaluate a sequence at `time` (in seconds/frame units of the sheet):
    /// returns `(current_rect, next_rect, blend)` where each rect is
    /// `[scale_u, scale_v, bias_u, bias_v]`; UV = base_uv * scale + bias.
    pub fn calc_scale_bias(
        &self,
        sequence_no: usize,
        coord: usize,
        time: f32,
    ) -> ([f32; 4], [f32; 4], f32) {
        const FULL: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
        let Some(seq) = self.sequences.get(sequence_no).and_then(|s| s.as_ref()) else {
            return (FULL, FULL, 0.0);
        };
        if seq.frames.is_empty() {
            return (FULL, FULL, 0.0);
        }
        let time = if seq.duration > 0.0 {
            time.rem_euclid(seq.duration)
        } else {
            0.0
        };
        let coord = coord.min(3);
        let mut t0 = 0.0f32;
        for i in 0..seq.frames.len() {
            let f0 = &seq.frames[i];
            let f1 = if i + 1 < seq.frames.len() {
                let t1 = t0 + f0.duration;
                if time >= t1 {
                    t0 = t1;
                    continue;
                }
                Some(&seq.frames[i + 1])
            } else if seq.clamp {
                let sb = from_coord(f0.coords[coord]);
                return (sb, sb, 0.0);
            } else {
                Some(&seq.frames[0])
            };
            let sb0 = from_coord(f0.coords[coord]);
            let sb1 = f1.map(|f| from_coord(f.coords[coord])).unwrap_or(sb0);
            let blend = if f0.duration > 0.0 {
                ((time - t0) / f0.duration).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return (sb0, sb1, blend);
        }
        let last = from_coord(seq.frames[seq.frames.len() - 1].coords[coord]);
        (last, last, 0.0)
    }
}

/// Parse a `particles_manifest.txt` document into the list of `.pcf` files it
/// references (stripping a leading `!` from optional files, as Source does).
pub fn parse_particles_manifest(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_manifest = false;
    let mut depth = 0i32;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if let Some(open) = trimmed.find('{') {
            depth += 1;
            if !in_manifest {
                in_manifest = true;
            }
            let _ = open;
            continue;
        }
        if trimmed.contains('}') {
            depth -= 1;
            continue;
        }
        if !in_manifest {
            continue;
        }
        // Parse simple quote pairs: "file" "particles/foo.pcf"
        let parts: Vec<&str> = trimmed.split('"').collect();
        if parts.len() >= 4 && parts[1].eq_ignore_ascii_case("file") {
            let mut path = parts[3].trim();
            if let Some(stripped) = path.strip_prefix('!') {
                path = stripped;
            }
            if !path.is_empty() {
                out.push(path.replace('\\', "/"));
            }
        }
    }
    if depth == 0 && out.is_empty() {
        // Fall back to a tolerant scan for lines mentioning .pcf.
        for line in text.lines() {
            if let Some(start) = line.find('"') {
                if let Some(end) = line[start + 1..].find('"') {
                    let val = &line[start + 1..start + 1 + end];
                    if val.to_ascii_lowercase().ends_with(".pcf") {
                        out.push(val.trim_start_matches('!').replace('\\', "/"));
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_f32(b: &mut Vec<u8>, v: f32) {
        b.extend_from_slice(&v.to_le_bytes());
    }

    fn two_frame_sheet() -> Vec<u8> {
        let mut d = Vec::new();
        put_u32(&mut d, 0); // version 0 (1 coord per frame)
        put_u32(&mut d, 1); // one sequence
        put_u32(&mut d, 0); // seq no
        put_u32(&mut d, 0); // clamp
        put_u32(&mut d, 2); // 2 frames
        put_f32(&mut d, 2.0); // duration
        // frame 0
        put_f32(&mut d, 1.0);
        put_f32(&mut d, 0.0);
        put_f32(&mut d, 0.0);
        put_f32(&mut d, 0.5);
        put_f32(&mut d, 1.0);
        // frame 1
        put_f32(&mut d, 1.0);
        put_f32(&mut d, 0.5);
        put_f32(&mut d, 0.0);
        put_f32(&mut d, 1.0);
        put_f32(&mut d, 1.0);
        d
    }

    #[test]
    fn sheet_sequence_scale_bias() {
        let sheet = Sheet::parse(&two_frame_sheet()).expect("sheet");
        assert_eq!(sheet.frame_count(0), Some(2));
        let (a, b, t) = sheet.calc_scale_bias(0, 0, 0.25);
        assert_eq!(a, [0.5, 1.0, 0.0, 0.0]);
        assert_eq!(b, [0.5, 1.0, 0.5, 0.0]);
        assert!((t - 0.25).abs() < 1e-6);
        let (a, b, t) = sheet.calc_scale_bias(0, 0, 1.5);
        assert_eq!(a, [0.5, 1.0, 0.5, 0.0]);
        assert_eq!(b, [0.5, 1.0, 0.0, 0.0]);
        assert!((t - 0.5).abs() < 1e-6);
        assert_eq!(sheet.calc_scale_bias(9, 0, 0.0).0, [1.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn vtf_sheet_resource_extraction() {
        let mut vtf = vec![0u8; 96];
        vtf[0..4].copy_from_slice(b"VTF\0");
        vtf[4..8].copy_from_slice(&7u32.to_le_bytes());
        vtf[8..12].copy_from_slice(&3u32.to_le_bytes());
        vtf[68..72].copy_from_slice(&2u32.to_le_bytes());
        // Resource entry 0: image type [0x30,0,0,0] at offset 80+16
        vtf[80..84].copy_from_slice(&[0x30, 0, 0, 0]);
        vtf[84..88].copy_from_slice(&96u32.to_le_bytes());
        // Resource entry 1: sheet type [0x10,0,0,0] at offset 104
        let sheet = two_frame_sheet();
        vtf[88..92].copy_from_slice(&[0x10, 0, 0, 0]);
        vtf[92..96].copy_from_slice(&112u32.to_le_bytes());
        // fake image at 96..112 (16 bytes)
        vtf.resize(112, 0);
        put_u32(&mut vtf, sheet.len() as u32);
        vtf.extend_from_slice(&sheet);
        let parsed = Sheet::from_vtf_bytes(&vtf).expect("sheet resource");
        assert_eq!(parsed.frame_count(0), Some(2));
        // Truncated VTF must return None, never panic.
        assert!(Sheet::from_vtf_bytes(&vtf[..40]).is_none());
        assert!(Sheet::from_vtf_bytes(&vtf[..115]).is_none());
    }

    #[test]
    fn manifest_parser() {
        let text = "particles_manifest\n{\n\t\"file\"\t\t\"particles/error.pcf\"\n\t\"file\"\t\t\"!particles/opt.pcf\"\n}\n";
        let list = parse_particles_manifest(text);
        assert_eq!(list, vec!["particles/error.pcf", "particles/opt.pcf"]);
    }
}
