//! Additive StudioMDL metadata parser: skin tables, `$cdmaterials`,
//! sequences (for `DefaultAnim` lookup), body parts and VTX LOD switch
//! points. Geometry loading lives in `asset-mdl` (`load_meshes_with_options`).

/// One sequence entry (`mstudioseqdesc_t`, stride 0xD4).
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceInfo {
    /// Sequence label (lowercase? preserved as stored; compare
    /// case-insensitively).
    pub name: String,
    pub activity_name: String,
    pub flags: u32,
    pub activity: u32,
    pub last_frame: u32,
}

/// One body part (`mstudiobodyparts_t`, stride 0x10).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyPartInfo {
    pub name: String,
    pub num_models: usize,
}

/// LOD switch point list.
#[derive(Debug, Clone, PartialEq)]
pub struct LodInfo {
    /// Distance at which each LOD becomes active (LOD index order).
    pub switch_points: Vec<f32>,
}

impl LodInfo {
    /// Select a LOD index for camera distance `distance` (Hammer units).
    /// Picks the highest LOD whose switch point is <= distance; empty
    /// switch points or non-finite distances fall back to LOD 0.
    pub fn lod_for_distance(&self, distance: f32) -> usize {
        if self.switch_points.is_empty() || !distance.is_finite() {
            return 0;
        }
        let mut chosen = 0usize;
        for (index, &point) in self.switch_points.iter().enumerate() {
            if index == 0 {
                continue;
            }
            if point.is_finite() && point > 0.0 && distance >= point {
                chosen = index;
            }
        }
        chosen
    }
}

/// Metadata parsed from a `.mdl` file header.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MdlMetadata {
    pub version: i32,
    pub checksum: u32,
    pub name: String,
    pub illum_position: [f32; 3],
    pub hull_min: [f32; 3],
    pub hull_max: [f32; 3],
    pub view_bbmin: [f32; 3],
    pub view_bbmax: [f32; 3],
    /// `$cdmaterials` search directories (stored slash form, no trailing
    /// slash normalization; may contain trailing slash like the file).
    pub cd_materials: Vec<String>,
    /// Raw texture table names (no `$cdmaterials` prefix, no extension).
    pub textures: Vec<String>,
    pub skin_ref_count: usize,
    pub skin_family_count: usize,
    /// Flattened family-major skin table (`u16` texture indices).
    pub skin_table: Vec<u16>,
    pub bodyparts: Vec<BodyPartInfo>,
    pub sequences: Vec<SequenceInfo>,
    pub lod_switch_points: Vec<f32>,
}

impl MdlMetadata {
    /// Number of LODs known from the VTX header (0 when no VTX points
    /// were supplied / parsed).
    pub fn num_lods(&self) -> usize {
        self.lod_switch_points.len().max(1)
    }

    pub fn lod_info(&self) -> LodInfo {
        LodInfo {
            switch_points: self.lod_switch_points.clone(),
        }
    }

    /// Find a sequence by name (case-insensitive), e.g. `DefaultAnim`.
    pub fn find_sequence(&self, name: &str) -> Option<&SequenceInfo> {
        let want = name.trim();
        self.sequences
            .iter()
            .find(|seq| seq.name.eq_ignore_ascii_case(want))
    }

    /// Skin family remap of a skinref for a given skin family; `None` if
    /// out of range.
    pub fn skin_texture_index(&self, family: usize, skinref: usize) -> Option<usize> {
        if self.skin_ref_count == 0 || self.skin_family_count == 0 {
            return Some(skinref);
        }
        if family >= self.skin_family_count || skinref >= self.skin_ref_count {
            return None;
        }
        self.skin_table
            .get(family * self.skin_ref_count + skinref)
            .map(|&idx| usize::from(idx))
    }
}

fn u16_at(data: &[u8], off: usize, ctx: &str) -> Result<u16, String> {
    let b = data
        .get(off..off + 2)
        .ok_or_else(|| format!("truncated {ctx} at {off}"))?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(data: &[u8], off: usize, ctx: &str) -> Result<u32, String> {
    let b = data
        .get(off..off + 4)
        .ok_or_else(|| format!("truncated {ctx} at {off}"))?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn i32_at(data: &[u8], off: usize, ctx: &str) -> Result<i32, String> {
    Ok(u32_at(data, off, ctx)? as i32)
}

fn f32_at(data: &[u8], off: usize, ctx: &str) -> Result<f32, String> {
    Ok(f32::from_bits(u32_at(data, off, ctx)?))
}

fn vec3_at(data: &[u8], off: usize, ctx: &str) -> Result<[f32; 3], String> {
    Ok([
        f32_at(data, off, ctx)?,
        f32_at(data, off + 4, ctx)?,
        f32_at(data, off + 8, ctx)?,
    ])
}

fn cstr_at(data: &[u8], off: usize, ctx: &str) -> Result<String, String> {
    let rest = data
        .get(off..)
        .ok_or_else(|| format!("{ctx} string offset {off} outside file"))?;
    let end = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| format!("unterminated {ctx} string at {off}"))?;
    Ok(String::from_utf8_lossy(&rest[..end]).into_owned())
}

fn rel(base: usize, delta: i32, ctx: &str) -> Result<usize, String> {
    let sum = i64::try_from(base)
        .unwrap_or(i64::MAX)
        .checked_add(i64::from(delta));
    match sum {
        Some(v) if v >= 0 => usize::try_from(v).map_err(|_| format!("{ctx} overflow")),
        _ => Err(format!("{ctx} negative relative offset at {base}: {delta}")),
    }
}

/// Parse MDL header metadata (no geometry). `lod_switch_points` stays
/// empty until [`parse_vtx_lods`] is merged via [`parse_mdl_metadata_with_vtx`].
pub fn parse_mdl_metadata(mdl: &[u8]) -> Result<MdlMetadata, String> {
    if mdl.len() < 0x100 {
        return Err("MDL too short".to_string());
    }
    if &mdl[0..4] != b"IDST" {
        return Err("bad MDL magic".to_string());
    }
    let version = i32_at(mdl, 0x04, "version")?;
    if !(44..=49).contains(&version) {
        return Err(format!("unsupported MDL version {version}"));
    }
    let checksum = u32_at(mdl, 0x08, "checksum")?;
    let mut name_bytes = &mdl[0x0C..0x4C];
    if let Some(end) = name_bytes.iter().position(|&b| b == 0) {
        name_bytes = &name_bytes[..end];
    }
    let name = String::from_utf8_lossy(name_bytes).into_owned();
    let illum_position = vec3_at(mdl, 0x5C, "illumposition")?;
    let hull_min = vec3_at(mdl, 0x68, "hull_min")?;
    let hull_max = vec3_at(mdl, 0x74, "hull_max")?;
    let view_bbmin = vec3_at(mdl, 0x80, "view_bbmin")?;
    let view_bbmax = vec3_at(mdl, 0x8C, "view_bbmax")?;

    let num_textures = i32_at(mdl, 0xCC, "numtextures")?;
    let texture_index = i32_at(mdl, 0xD0, "textureindex")?;
    let num_cd = i32_at(mdl, 0xD4, "numcdtextures")?;
    let cd_index = i32_at(mdl, 0xD8, "cdtextureindex")?;
    let num_skinref = i32_at(mdl, 0xDC, "numskinref")?;
    let num_skin_families = i32_at(mdl, 0xE0, "numskinfamilies")?;
    let skin_index = i32_at(mdl, 0xE4, "skinindex")?;
    let num_body_parts = i32_at(mdl, 0xE8, "numbodyparts")?;
    let body_part_index = i32_at(mdl, 0xEC, "bodypartindex")?;

    let count = |v: i32, what: &str| -> Result<usize, String> {
        usize::try_from(v).map_err(|_| format!("negative {what} ({v})"))
    };
    let num_textures = count(num_textures, "numtextures")?;
    let texture_index = count(texture_index, "textureindex")?;
    let num_cd = count(num_cd, "numcdtextures")?;
    let cd_index = count(cd_index, "cdtextureindex")?;
    let num_skinref = count(num_skinref, "numskinref")?;
    let num_skin_families = count(num_skin_families, "numskinfamilies")?;
    let skin_index = count(skin_index, "skinindex")?;
    let num_body_parts = count(num_body_parts, "numbodyparts")?;
    let body_part_index = count(body_part_index, "bodypartindex")?;

    let mut textures = Vec::with_capacity(num_textures.min(4096));
    for i in 0..num_textures {
        let rec = texture_index
            .checked_add(i.checked_mul(0x40).ok_or("texture index overflow")?)
            .ok_or("texture index overflow")?;
        if rec + 0x40 > mdl.len() {
            return Err(format!("texture record {i} outside MDL"));
        }
        let name_off = rel(
            rec,
            i32_at(mdl, rec, "texture name offset")?,
            "texture name",
        )?;
        textures.push(cstr_at(mdl, name_off, "texture")?);
    }
    let mut cd_materials = Vec::with_capacity(num_cd.min(256));
    for i in 0..num_cd {
        let rec = cd_index
            .checked_add(i.checked_mul(4).ok_or("cd index overflow")?)
            .ok_or("cd index overflow")?;
        // SDK `studio.h`: `pCdtexture(i) = (char*)this + *(int*)(this +
        // cdtextureindex + i)` - these offsets are absolute from the MDL
        // header start, unlike texture names which are record-relative.
        let off = rel(0, i32_at(mdl, rec, "cdtexture offset")?, "cdtexture offset")?;
        cd_materials.push(cstr_at(mdl, off, "cdtexture")?.replace('\\', "/"));
    }
    let skin_count = num_skinref
        .checked_mul(num_skin_families)
        .ok_or("skin table overflow")?;
    let skin_bytes = skin_count.checked_mul(2).ok_or("skin table overflow")?;
    if skin_index
        .checked_add(skin_bytes)
        .is_none_or(|end| end > mdl.len())
    {
        return Err("skin table outside MDL".to_string());
    }
    let mut skin_table = Vec::with_capacity(skin_count.min(1 << 20));
    for i in 0..skin_count {
        skin_table.push(u16_at(mdl, skin_index + i * 2, "skinref")?);
    }

    let mut bodyparts = Vec::with_capacity(num_body_parts.min(4096));
    for i in 0..num_body_parts {
        let rec = body_part_index
            .checked_add(i.checked_mul(0x10).ok_or("bodypart overflow")?)
            .ok_or("bodypart overflow")?;
        if rec + 0x10 > mdl.len() {
            return Err(format!("bodypart {i} outside MDL"));
        }
        let name_off = rel(
            rec,
            i32_at(mdl, rec, "bodypart name offset")?,
            "bodypart name",
        )?;
        let num_models = count(i32_at(mdl, rec + 0x04, "bodypart nummodels")?, "nummodels")?;
        bodyparts.push(BodyPartInfo {
            name: cstr_at(mdl, name_off, "bodypart name")?,
            num_models,
        });
    }

    let mut sequences = Vec::new();
    if mdl.len() >= 0xC4 {
        let num_local_seq = count(i32_at(mdl, 0xBC, "numlocalseq")?, "numlocalseq")?;
        let local_seq_index = count(i32_at(mdl, 0xC0, "localseqindex")?, "localseqindex")?;
        sequences = Vec::with_capacity(num_local_seq.min(4096));
        for i in 0..num_local_seq {
            let rec = local_seq_index
                .checked_add(i.checked_mul(0xD4).ok_or("sequence overflow")?)
                .ok_or("sequence overflow")?;
            if rec + 0xD4 > mdl.len() {
                break;
            }
            let label_off = rel(rec, i32_at(mdl, rec + 0x04, "seq label")?, "seq label")?;
            let activity_off = rel(
                rec,
                i32_at(mdl, rec + 0x08, "seq activity")?,
                "seq activity",
            )?;
            let flags = u32_at(mdl, rec + 0x0C, "seq flags")?;
            let activity = u32_at(mdl, rec + 0x10, "seq activity id")?;
            let last_frame = u32_at(mdl, rec + 0x84, "seq lastframe")?;
            sequences.push(SequenceInfo {
                name: cstr_at(mdl, label_off, "seq label")?,
                activity_name: cstr_at(mdl, activity_off, "seq activity")?,
                flags,
                activity,
                last_frame,
            });
        }
    }

    Ok(MdlMetadata {
        version,
        checksum,
        name,
        illum_position,
        hull_min,
        hull_max,
        view_bbmin,
        view_bbmax,
        cd_materials,
        textures,
        skin_ref_count: num_skinref,
        skin_family_count: num_skin_families,
        skin_table,
        bodyparts,
        sequences,
        lod_switch_points: Vec::new(),
    })
}

/// Parse the per-LOD switch points from a `.dx90.vtx` header/submodel LOD
/// table. Returns an empty vector for malformed/unsupported VTX rather
/// than failing.
pub fn parse_vtx_lods(vtx: &[u8]) -> Vec<f32> {
    if vtx.len() < 0x24 {
        return Vec::new();
    }
    let read_u32 = |off: usize| -> Option<u32> {
        let b = vtx.get(off..off + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    let read_i32 = |off: usize| -> Option<i32> { read_u32(off).map(|v| v as i32) };
    let read_f32 = |off: usize| -> Option<f32> { read_u32(off).map(f32::from_bits) };
    if read_i32(0) != Some(7) {
        return Vec::new();
    }
    let Some(num_lods) = read_i32(0x14)
        .filter(|&v| v > 0 && v <= 8)
        .map(|v| v as usize)
    else {
        return Vec::new();
    };
    let Some(num_body_parts) = read_i32(0x1C).filter(|&v| v > 0).map(|v| v as usize) else {
        return Vec::new();
    };
    let Some(body_part_offset) = read_i32(0x20).filter(|&v| v >= 0).map(|v| v as usize) else {
        return Vec::new();
    };
    let Some(first_bp) = body_part_offset.checked_add(0) else {
        return Vec::new();
    };
    if first_bp + 8 > vtx.len() || num_body_parts == 0 {
        return Vec::new();
    }
    let Some(model_off) = read_i32(first_bp + 4)
        .and_then(|delta| first_bp.checked_add_signed(delta as isize))
        .filter(|&off| off + 8 <= vtx.len())
    else {
        return Vec::new();
    };
    let Some(lod_off) = read_i32(model_off + 4)
        .and_then(|delta| model_off.checked_add_signed(delta as isize))
        .filter(|&off| off + num_lods * 12 <= vtx.len())
    else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(num_lods);
    for lod in 0..num_lods {
        let rec = lod_off + lod * 12;
        let switch = read_f32(rec + 8).unwrap_or(0.0);
        if switch.is_finite() {
            out.push(switch);
        } else {
            out.push(0.0);
        }
    }
    out
}

/// Parse MDL metadata and merge VTX LOD switch points.
pub fn parse_mdl_metadata_with_vtx(mdl: &[u8], vtx: &[u8]) -> Result<MdlMetadata, String> {
    let mut meta = parse_mdl_metadata(mdl)?;
    meta.lod_switch_points = parse_vtx_lods(vtx);
    Ok(meta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lod_selection_uses_switch_points() {
        let info = LodInfo {
            switch_points: vec![0.0, 100.0, 300.0],
        };
        assert_eq!(info.lod_for_distance(0.0), 0);
        assert_eq!(info.lod_for_distance(99.0), 0);
        assert_eq!(info.lod_for_distance(100.0), 1);
        assert_eq!(info.lod_for_distance(250.0), 1);
        assert_eq!(info.lod_for_distance(1000.0), 2);
        assert_eq!(info.lod_for_distance(f32::NAN), 0);
        let empty = LodInfo {
            switch_points: Vec::new(),
        };
        assert_eq!(empty.lod_for_distance(500.0), 0);
    }

    #[test]
    fn metadata_rejects_malformed_bytes() {
        assert!(parse_mdl_metadata(&[]).is_err());
        assert!(parse_mdl_metadata(&[0u8; 512]).is_err());
        assert!(parse_vtx_lods(&[]).is_empty());
        assert!(parse_vtx_lods(&[0u8; 64]).is_empty());
    }
}
