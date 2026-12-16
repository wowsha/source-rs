//! Source VPhysics collision model (`.phy`) reader: VPHY / IVP compact
//! surface convex hulls.
//!
//! Format sources, in trust order: shipped HL2 `.phy` bytes, Source SDK
//! 2013 (`public/phyfile.h`, `public/vcollide.h`, `utils/vbsp/ivp.cpp`),
//! and the public PHY/IVP compact-surface layout description. The file is
//! a 16-byte `phyheader_t` (size, id, solidCount, mdl checksum), then
//! `solidCount` length-prefixed solids, then KeyValues text (ignored).
//!
//! Each solid is either a modern `VPHY` header (28 bytes: magic,
//! version/modelType, surface size, drag axis areas, axis map size) followed
//! by an IVP compact surface (`IVPS` marker at +44), or a legacy bare
//! surface. The compact surface holds:
//!
//! - a 48-byte header with the signed offset to the ledge-tree root at +32;
//! - 28-byte ledge-tree nodes (`right offset`, `ledge offset`, centre,
//!   radius, box size): `right != 0` is an internal node whose left child is
//!   the next node and right child is `node + right`; otherwise the node's
//!   convex piece ("ledge") is at `node + ledge_offset`;
//! - a 16-byte ledge header (`point offset`, bone, flags, triangle count)
//!   followed by `triangle_count` 16-byte compact triangles: a 4-byte
//!   bitfield then three 4-byte edges (`u16 start_point_index`, `u16
//!   opposite`); the triangle's vertices are the three start-point indices;
//! - 16-byte `IVP_Compact_Poly_Point` positions shared by the ledges
//!   (`x, y, z` in metres in IVP's axes, one unused float).
//!
//! Coordinate conversion (verified against render mesh bounds on shipped
//! HL2 props): IVP metres to Source inches (`* 39.370079`) with axis map
//! `source = (ivp.x, -ivp.z, ivp.y)` - a proper rotation, so triangle
//! windings/normals stay outward. Triangle winding is vs repeated in
//! shipped `.phy` files; each convex ledge becomes a list of outward
//! half-space planes (`n . x <= d`) plus its vertices in Source model
//! space, ready for the swept-box clip in `engine-world`.
//!
//! Every offset/count is bounds-checked with checked arithmetic and hard
//! caps; malformed input returns [`PhyError`], never panics.

use thiserror::Error;

/// One convex collision hull of a `.phy` solid, in Source model space
/// (inches, +Z up), with the outward face planes `normal . x <= dist`.
#[derive(Debug, Clone, PartialEq)]
pub struct PhyHull {
    pub points: Vec<[f32; 3]>,
    pub planes: Vec<PhyPlane>,
    /// Triangulated surface as indices into `points` (for diagnostics
    /// and tests; collision sweeps use the half-space planes).
    pub triangles: Vec<[u16; 3]>,
    /// Raw `bone` field from the compact ledge header (0 for root/unbound
    /// static pieces; larger values name a studio bone + 1).
    pub bone: i32,
}

/// Outward half-space plane `normal . x <= dist`, `normal` unit length.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhyPlane {
    pub normal: [f32; 3],
    pub dist: f32,
}

/// Parsed `.phy` file: all convex hulls across its solids.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PhyCollision {
    pub solid_count: usize,
    pub hulls: Vec<PhyHull>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PhyError {
    #[error("file too short")]
    TooShort,
    #[error("bad VPHY magic {0:?}")]
    BadMagic([u8; 4]),
    #[error("unsupported VPHY version {0}")]
    UnsupportedVersion(u16),
    #[error("corrupt phy: {0}")]
    Corrupt(String),
}

fn corrupt(message: impl Into<String>) -> PhyError {
    PhyError::Corrupt(message.into())
}

const PHY_HEADER_SIZE: usize = 16;
const VPHY_HEADER_SIZE: usize = 28;
const SURFACE_HEADER_SIZE: usize = 48;
const LEDGE_TREE_NODE_SIZE: usize = 28;
const LEDGE_HEADER_SIZE: usize = 16;
const TRIANGLE_SIZE: usize = 16;
const POINT_SIZE: usize = 16;

/// Source units per metre (1 inch = 0.0254 m).
const INCHES_PER_METER: f32 = 39.370_08;

/// Hard caps protecting against adversarial counts/loops.
const MAX_SOLIDS: usize = 256;
const MAX_NODES_PER_SOLID: usize = 1 << 16;
const MAX_LEDGES_PER_SOLID: usize = 1 << 14;
const MAX_TRIANGLES_PER_LEDGE: usize = 1 << 16;

fn read_i16(data: &[u8], off: usize, ctx: &str) -> Result<i16, PhyError> {
    let bytes = data
        .get(off..off + 2)
        .ok_or_else(|| corrupt(format!("{ctx}: i16 at {off} outside {} bytes", data.len())))?;
    Ok(i16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u16(data: &[u8], off: usize, ctx: &str) -> Result<u16, PhyError> {
    let bytes = data
        .get(off..off + 2)
        .ok_or_else(|| corrupt(format!("{ctx}: u16 at {off} outside {} bytes", data.len())))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_i32(data: &[u8], off: usize, ctx: &str) -> Result<i32, PhyError> {
    let bytes = data
        .get(off..off + 4)
        .ok_or_else(|| corrupt(format!("{ctx}: i32 at {off} outside {} bytes", data.len())))?;
    Ok(i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_f32(data: &[u8], off: usize, ctx: &str) -> Result<f32, PhyError> {
    let bytes = data
        .get(off..off + 4)
        .ok_or_else(|| corrupt(format!("{ctx}: f32 at {off} outside {} bytes", data.len())))?;
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// `base + delta` for a signed offset, checked against `len`.
fn rel_offset(base: usize, delta: i32, len: usize, ctx: &str) -> Result<usize, PhyError> {
    let sum = i64::try_from(base)
        .unwrap_or(i64::MAX)
        .checked_add(i64::from(delta))
        .ok_or_else(|| corrupt(format!("{ctx}: offset overflow")))?;
    if sum < 0 || sum as u64 > len as u64 {
        return Err(corrupt(format!(
            "{ctx}: target {sum} outside 0..{len} (base {base}, delta {delta})"
        )));
    }
    usize::try_from(sum).map_err(|_| corrupt(format!("{ctx}: offset overflow")))
}

/// Convert an IVP point (metres) to Source model space (inches, Z-up).
fn ivp_to_source(x: f32, y: f32, z: f32) -> [f32; 3] {
    [
        x * INCHES_PER_METER,
        -z * INCHES_PER_METER,
        y * INCHES_PER_METER,
    ]
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize(v: [f32; 3]) -> Option<[f32; 3]> {
    let len = dot(v, v).sqrt();
    if !len.is_finite() || len < 1e-9 {
        return None;
    }
    Some([v[0] / len, v[1] / len, v[2] / len])
}

/// Parse a whole `.phy` file into convex hulls in Source model space.
pub fn parse(bytes: &[u8]) -> Result<PhyCollision, PhyError> {
    if bytes.len() < PHY_HEADER_SIZE {
        return Err(PhyError::TooShort);
    }
    let header_size = read_i32(bytes, 0, "phy header size")?;
    let solid_count_raw = read_i32(bytes, 8, "phy solid count")?;
    if header_size < PHY_HEADER_SIZE as i32 {
        return Err(corrupt(format!("phy header size {header_size} < 16")));
    }
    let header_size = header_size as usize;
    if header_size > bytes.len() {
        return Err(corrupt(format!(
            "phy header size {header_size} exceeds file length {}",
            bytes.len()
        )));
    }
    if solid_count_raw < 0 || solid_count_raw as usize > MAX_SOLIDS {
        return Err(corrupt(format!(
            "phy solid count {solid_count_raw} out of range"
        )));
    }
    let solid_count = solid_count_raw as usize;
    let mut cursor = header_size;
    let mut hulls = Vec::new();
    for solid_index in 0..solid_count {
        if cursor + 4 > bytes.len() {
            return Err(corrupt(format!(
                "solid {solid_index}: length field at {cursor} past end of {} bytes",
                bytes.len()
            )));
        }
        let size = read_i32(bytes, cursor, "solid size")?;
        cursor += 4;
        if size < 0 {
            return Err(corrupt(format!(
                "solid {solid_index}: negative size {size}"
            )));
        }
        let size = size as usize;
        let end = cursor
            .checked_add(size)
            .ok_or_else(|| corrupt(format!("solid {solid_index}: size overflow")))?;
        if end > bytes.len() {
            return Err(corrupt(format!(
                "solid {solid_index}: payload {cursor}..{end} past end of {} bytes",
                bytes.len()
            )));
        }
        let payload = &bytes[cursor..end];
        parse_solid(payload, solid_index, &mut hulls)?;
        cursor = end;
    }
    Ok(PhyCollision { solid_count, hulls })
}

fn parse_solid(payload: &[u8], solid_index: usize, out: &mut Vec<PhyHull>) -> Result<(), PhyError> {
    if payload.is_empty() {
        return Ok(());
    }
    let ctx = format!("solid {solid_index}");
    // Modern VPHY wrapper vs legacy bare compact surface.
    let (surface_offset, surface_end) =
        if payload.len() >= VPHY_HEADER_SIZE && &payload[0..4] == b"VPHY" {
            let version = read_u16(payload, 4, "VPHY version")?;
            // Shipped files are version 0x100 (256); accept only that
            // header layout for now.
            if version != 0x100 {
                return Err(PhyError::UnsupportedVersion(version));
            }
            let surface_size = read_i32(payload, 8, "VPHY surface size")?;
            if surface_size < 0 {
                return Err(corrupt(format!(
                    "{ctx}: negative surface size {surface_size}"
                )));
            }
            let end = VPHY_HEADER_SIZE
                .checked_add(surface_size as usize)
                .ok_or_else(|| corrupt(format!("{ctx}: surface size overflow")))?;
            if end > payload.len() {
                return Err(corrupt(format!(
                    "{ctx}: VPHY surface {VPHY_HEADER_SIZE}..{end} past payload {}",
                    payload.len()
                )));
            }
            (VPHY_HEADER_SIZE, end)
        } else {
            (0, payload.len())
        };
    let surface = payload
        .get(surface_offset..surface_end)
        .ok_or_else(|| corrupt(format!("{ctx}: missing compact surface")))?;
    if surface.len() < SURFACE_HEADER_SIZE {
        return Err(corrupt(format!(
            "{ctx}: compact surface too short ({} bytes)",
            surface.len()
        )));
    }
    // Marker at +44 is "IVPS" in modern files; legacy files may write 0.
    let marker = &surface[44..48];
    if marker != b"IVPS" && marker != [0, 0, 0, 0] {
        return Err(PhyError::BadMagic([
            marker[0], marker[1], marker[2], marker[3],
        ]));
    }
    let root_rel = read_i32(surface, 32, "ledgetree root offset")?;
    let root = rel_offset(0, root_rel, surface.len(), "ledgetree root")?;
    if root < SURFACE_HEADER_SIZE {
        return Err(corrupt(format!(
            "{ctx}: ledgetree root {root} overlaps surface header"
        )));
    }

    let mut stack = vec![root];
    let mut visited = 0usize;
    let mut ledges = 0usize;
    while let Some(node) = stack.pop() {
        visited += 1;
        if visited > MAX_NODES_PER_SOLID {
            return Err(corrupt(format!(
                "{ctx}: ledgetree traversal exceeded {MAX_NODES_PER_SOLID} nodes"
            )));
        }
        let node_end = node
            .checked_add(LEDGE_TREE_NODE_SIZE)
            .ok_or_else(|| corrupt(format!("{ctx}: node offset overflow")))?;
        if node_end > surface.len() {
            return Err(corrupt(format!(
                "{ctx}: ledgetree node at {node} outside {} bytes",
                surface.len()
            )));
        }
        let right = read_i32(surface, node, "ledgetree right offset")?;
        if right != 0 {
            // Internal node: left child follows this 28-byte node.
            let left_child = node + LEDGE_TREE_NODE_SIZE;
            let right_child = rel_offset(node, right, surface.len(), "ledgetree right child")?;
            stack.push(right_child);
            stack.push(left_child);
            continue;
        }
        let ledge_rel = read_i32(surface, node + 4, "ledgetree ledge offset")?;
        let ledge = rel_offset(node, ledge_rel, surface.len(), "ledgetree ledge")?;
        ledges += 1;
        if ledges > MAX_LEDGES_PER_SOLID {
            return Err(corrupt(format!(
                "{ctx}: more than {MAX_LEDGES_PER_SOLID} ledges"
            )));
        }
        if let Some(hull) = parse_ledge(surface, ledge, &ctx)? {
            out.push(hull);
        }
    }
    Ok(())
}

fn parse_ledge(surface: &[u8], ledge: usize, ctx: &str) -> Result<Option<PhyHull>, PhyError> {
    let header_end = ledge
        .checked_add(LEDGE_HEADER_SIZE)
        .ok_or_else(|| corrupt(format!("{ctx}: ledge offset overflow")))?;
    if header_end > surface.len() {
        return Err(corrupt(format!(
            "{ctx}: ledge at {ledge} outside {} bytes",
            surface.len()
        )));
    }
    let point_offset = read_i32(surface, ledge, "ledge point offset")?;
    let bone = read_i32(surface, ledge + 4, "ledge bone")?;
    let tri_count = read_i16(surface, ledge + 12, "ledge triangle count")?;
    if tri_count < 0 || tri_count as usize > MAX_TRIANGLES_PER_LEDGE {
        return Err(corrupt(format!(
            "{ctx}: ledge at {ledge} has invalid triangle count {tri_count}"
        )));
    }
    let tri_count = tri_count as usize;
    let points_base = rel_offset(ledge, point_offset, surface.len(), "ledge points")?;
    let tri_bytes = tri_count
        .checked_mul(TRIANGLE_SIZE)
        .ok_or_else(|| corrupt(format!("{ctx}: triangle table overflow")))?;
    let tri_table_end = header_end
        .checked_add(tri_bytes)
        .ok_or_else(|| corrupt(format!("{ctx}: triangle table end overflow")))?;
    if tri_table_end > surface.len() {
        return Err(corrupt(format!(
            "{ctx}: ledge at {ledge}: {tri_count} triangles run past {} bytes",
            surface.len()
        )));
    }

    // Collect referenced point indices and triangle topology.
    let mut raw_tris: Vec<[u16; 3]> = Vec::with_capacity(tri_count);
    let mut max_point: Option<u16> = None;
    for t in 0..tri_count {
        let tri_off = header_end + t * TRIANGLE_SIZE;
        let mut indices = [0u16; 3];
        for (edge_slot, slot) in indices.iter_mut().enumerate() {
            *slot = read_u16(surface, tri_off + 4 + edge_slot * 4, "triangle edge point")?;
            max_point = Some(max_point.map_or(*slot, |m| m.max(*slot)));
        }
        raw_tris.push(indices);
    }
    let Some(max_point) = max_point else {
        return Ok(None);
    };
    // Validate the highest referenced point record fits in the surface.
    let last_point_end = (usize::from(max_point) + 1)
        .checked_mul(POINT_SIZE)
        .and_then(|n| points_base.checked_add(n))
        .ok_or_else(|| corrupt(format!("{ctx}: point table overflow")))?;
    if last_point_end > surface.len() {
        return Err(corrupt(format!(
            "{ctx}: ledge at {ledge} references point {max_point} at {points_base} past {} bytes",
            surface.len()
        )));
    }

    // Read every point referenced by this ledge (sorted by global index so
    // local indices are deterministic).
    let mut used: Vec<u16> = raw_tris
        .iter()
        .flat_map(|tri| tri.iter().copied())
        .collect();
    used.sort_unstable();
    used.dedup();
    let mut points = Vec::with_capacity(used.len());
    for &global in &used {
        let off = points_base + usize::from(global) * POINT_SIZE;
        let x = read_f32(surface, off, "ledge point x")?;
        let y = read_f32(surface, off + 4, "ledge point y")?;
        let z = read_f32(surface, off + 8, "ledge point z")?;
        let p = ivp_to_source(x, y, z);
        if !p.iter().all(|v| v.is_finite()) {
            return Err(corrupt(format!(
                "{ctx}: ledge at {ledge} point {global} is non-finite"
            )));
        }
        points.push(p);
    }
    let remap = |global: u16| -> u16 {
        used.binary_search(&global)
            .map(|i| i as u16)
            .unwrap_or(u16::MAX)
    };
    let mut triangles = Vec::with_capacity(raw_tris.len());
    for tri in &raw_tris {
        let local = [remap(tri[0]), remap(tri[1]), remap(tri[2])];
        if local.contains(&u16::MAX) {
            continue;
        }
        triangles.push(local);
    }
    if points.len() < 4 || triangles.is_empty() {
        return Ok(None);
    }

    // Hull centroid for outward-orientation verification.
    let mut centroid = [0.0f64; 3];
    for p in &points {
        for axis in 0..3 {
            centroid[axis] += f64::from(p[axis]);
        }
    }
    for c in &mut centroid {
        *c /= points.len() as f64;
    }
    let centroid = [centroid[0] as f32, centroid[1] as f32, centroid[2] as f32];

    let mut planes: Vec<PhyPlane> = Vec::new();
    for tri in &triangles {
        let a = points[usize::from(tri[0])];
        let b = points[usize::from(tri[1])];
        let c = points[usize::from(tri[2])];
        let Some(mut n) = normalize(cross(sub(b, a), sub(c, a))) else {
            continue; // degenerate surface triangle
        };
        let mut dist = dot(n, a);
        // Orient outward relative to the hull centroid (guards against
        // reversed winding in an unexpected file).
        let tri_center = [
            (a[0] + b[0] + c[0]) / 3.0,
            (a[1] + b[1] + c[1]) / 3.0,
            (a[2] + b[2] + c[2]) / 3.0,
        ];
        if dot(n, sub(tri_center, centroid)) < 0.0 {
            n = [-n[0], -n[1], -n[2]];
            dist = -dist;
        }
        if planes
            .iter()
            .any(|p| dot(p.normal, n) > 0.9995 && (p.dist - dist).abs() < 0.05)
        {
            continue;
        }
        planes.push(PhyPlane { normal: n, dist });
    }
    if planes.len() < 4 {
        return Ok(None);
    }
    // Sanity: every point of a convex ledge must satisfy every plane (small
    // tolerance for float noise). A vertex violating a plane badly means the
    // ledge data was not the expected convex solid; reject it rather than
    // sweeping against bogus half-spaces.
    let extent = points.iter().fold(0.0f32, |m, p| {
        m.max(dot(sub(*p, centroid), sub(*p, centroid)).sqrt())
    });
    let tolerance = 0.5 + extent * 0.01;
    for plane in &planes {
        for p in &points {
            if dot(plane.normal, *p) - plane.dist > tolerance {
                return Ok(None);
            }
        }
    }

    Ok(Some(PhyHull {
        points,
        planes,
        triangles,
        bone,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_i32(out: &mut Vec<u8>, v: i32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_f32(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    /// Build a minimal modern `.phy` with one VPHY solid carrying a unit
    /// cube convex hull (8 IVP points, 12 triangles, one ledgetree node).
    fn cube_phy() -> Vec<u8> {
        let mut payload = Vec::new();
        payload.extend_from_slice(b"VPHY");
        push_u16(&mut payload, 0x100); // version
        push_u16(&mut payload, 0); // model type
        let surface_size_pos = payload.len();
        push_i32(&mut payload, 0); // patched below
        for _ in 0..3 {
            push_f32(&mut payload, 1.0);
        }
        push_i32(&mut payload, 0); // axis map size
        let surface_start = payload.len();
        // Compact surface header (48 bytes).
        for _ in 0..3 {
            push_f32(&mut payload, 0.0);
        }
        for _ in 0..3 {
            push_f32(&mut payload, 0.0);
        }
        push_f32(&mut payload, 1.0); // radius
        push_i32(&mut payload, 0); // deviation/size
        let root_offset_pos = payload.len();
        push_i32(&mut payload, 0); // patched below
        push_i32(&mut payload, 0);
        push_i32(&mut payload, 0);
        payload.extend_from_slice(b"IVPS");

        // Ledge at surface_start + 48: point table immediately after the
        // 12 triangles.
        let ledge_start = payload.len();
        let point_offset_pos = payload.len();
        push_i32(&mut payload, 0); // patched
        push_i32(&mut payload, 0); // bone
        push_i32(&mut payload, 0); // flags
        push_u16(&mut payload, 12); // triangles
        push_u16(&mut payload, 0);
        // Cube vertices in IVP coords (metres): +/-0.5 gives ~19.685 in.
        let cube = [
            [0.5f32, -0.5, -0.5],
            [-0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [0.5, -0.5, 0.5],
            [-0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ];
        // 12 outward triangles (same table as a shipped crate shape).
        let tris: [[u16; 3]; 12] = [
            [0, 1, 2],
            [2, 1, 3],
            [4, 5, 6],
            [6, 5, 7],
            [0, 4, 1],
            [1, 4, 5],
            [2, 3, 6],
            [6, 3, 7],
            [0, 2, 4],
            [4, 2, 6],
            [1, 5, 3],
            [3, 5, 7],
        ];
        for tri in tris {
            push_i32(&mut payload, 0);
            for p in tri {
                push_u16(&mut payload, p);
                push_u16(&mut payload, 0);
            }
        }
        let points_start = payload.len();
        for p in cube {
            push_f32(&mut payload, p[0]);
            push_f32(&mut payload, p[1]);
            push_f32(&mut payload, p[2]);
            push_f32(&mut payload, 0.0);
        }
        // One ledgetree leaf node after the points.
        let node_start = payload.len();
        push_i32(&mut payload, 0); // right offset 0 = leaf
        push_i32(&mut payload, (ledge_start as i32) - (node_start as i32));
        for _ in 0..3 {
            push_f32(&mut payload, 0.0);
        }
        push_f32(&mut payload, 1.0);
        push_i32(&mut payload, 0);
        // Patch offsets.
        let surface_size = (payload.len() - surface_start) as i32;
        payload[surface_size_pos..surface_size_pos + 4]
            .copy_from_slice(&surface_size.to_le_bytes());
        let root_rel = (node_start - surface_start) as i32;
        payload[root_offset_pos..root_offset_pos + 4].copy_from_slice(&root_rel.to_le_bytes());
        let point_rel = (points_start - ledge_start) as i32;
        payload[point_offset_pos..point_offset_pos + 4].copy_from_slice(&point_rel.to_le_bytes());

        let mut file = Vec::new();
        push_i32(&mut file, 16);
        push_i32(&mut file, 0);
        push_i32(&mut file, 1);
        push_i32(&mut file, 0x1234_5678);
        push_i32(&mut file, payload.len() as i32);
        file.extend_from_slice(&payload);
        file.extend_from_slice(b"solid {\n\"index\" \"0\"\n}\n\0");
        file
    }

    #[test]
    fn parses_vphy_cube_into_six_convex_planes() {
        let bytes = cube_phy();
        let phy = parse(&bytes).expect("synthetic phy parses");
        assert_eq!(phy.solid_count, 1);
        assert_eq!(phy.hulls.len(), 1);
        let hull = &phy.hulls[0];
        assert_eq!(hull.points.len(), 8);
        assert_eq!(hull.triangles.len(), 12);
        assert_eq!(hull.bone, 0);
        // Six unique box faces, each ~19.685 inches from the centre.
        assert_eq!(hull.planes.len(), 6, "planes: {:?}", hull.planes);
        let half = 0.5 * INCHES_PER_METER;
        for p in &hull.points {
            assert!(p.iter().all(|v| v.abs() <= half + 0.01), "{p:?}");
        }
        // Axis mapping: IVP y -> Source z, IVP z -> -Source y.
        assert!(
            hull.points
                .iter()
                .any(|p| (p[2] - half).abs() < 0.01 && (p[1] + half).abs() < 0.01),
            "IVP (+y, +z) maps to Source (+z, -y): {:?}",
            hull.points
        );
        for plane in &hull.planes {
            let len = dot(plane.normal, plane.normal).sqrt();
            assert!((len - 1.0).abs() < 1e-5);
            assert!((plane.dist - half).abs() < 0.05, "{plane:?}");
            // Every point satisfies n.x <= d and the opposite face balances.
            for p in &hull.points {
                assert!(dot(plane.normal, *p) <= plane.dist + 0.01);
            }
        }
    }

    #[test]
    fn rejects_truncated_and_malformed_phy() {
        assert_eq!(parse(&[]), Err(PhyError::TooShort));
        assert_eq!(parse(&[0u8; 12]), Err(PhyError::TooShort));
        let bytes = cube_phy();
        // Truncated payload is a typed error.
        for cut in [17, 24, 40, 64, 200, 360] {
            assert!(
                parse(&bytes[..cut]).is_err(),
                "truncated at {cut} must fail cleanly"
            );
        }
        // Trailing KeyValues text is not part of the collision data.
        assert!(parse(&bytes[..bytes.len() - 8]).is_ok());
        // Bad version.
        let mut bad_version = bytes.clone();
        bad_version[24..26].copy_from_slice(&0x0200u16.to_le_bytes());
        assert_eq!(
            parse(&bad_version),
            Err(PhyError::UnsupportedVersion(0x200))
        );
        // Absurd solid count.
        let mut huge_count = bytes.clone();
        huge_count[8..12].copy_from_slice(&100000i32.to_le_bytes());
        assert!(parse(&huge_count).is_err());
        // Negative solid size.
        let mut negative = bytes.clone();
        negative[16..20].copy_from_slice(&(-4i32).to_le_bytes());
        assert!(parse(&negative).is_err());
    }
}
