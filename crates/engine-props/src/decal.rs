//! `infodecal` decal projection onto BSP world faces.
//!
//! Mirrors noclip's `buildDecal` (`BSPFile.ts`): for each candidate surface
//! triangle near the decal origin, build a plane tangent basis (floor /
//! ceiling when the normal is vertical enough, otherwise wall with -Z up),
//! clip the triangle to the decal quad (`[-1, 1]^2` in half-width /
//! half-height units) and emit triangles with planar UVs and a 0.1u normal
//! lift. Candidate triangles are indexed in a uniform grid built once per
//! map.

use std::collections::{HashMap, HashSet};

use asset_bsp::{BspFile, DFace, DOVerlay, DPlane};
use glam::Vec3;

/// `SURF_*` bits (SDK `bspflags.h`) that reject decals.
const SURF_SKY: i32 = 0x0004;
const SURF_TRIGGER: i32 = 0x0040;
const SURF_SKY2D: i32 = 0x0002;
const SURF_NODRAW: i32 = 0x0080;
const SURF_NODECALS: i32 = 0x2000;

/// A projected decal mesh (world-space triangle list).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecalGeometry {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl DecalGeometry {
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Append `other` into this geometry (rebasing indices).
    pub fn append(&mut self, other: &DecalGeometry) {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(&other.positions);
        self.uvs.extend_from_slice(&other.uvs);
        self.indices.extend(other.indices.iter().map(|i| i + base));
    }
}

/// One input decal request from an `infodecal` entity.
#[derive(Debug, Clone, PartialEq)]
pub struct DecalQuad {
    pub texture: String,
    pub origin: [f32; 3],
    pub half_width: f32,
    pub half_height: f32,
}

#[derive(Debug, Clone)]
struct DecalTri {
    verts: [Vec3; 3],
    normal: Vec3,
    bounds_min: Vec3,
    bounds_max: Vec3,
}

const CELL_SIZE: f32 = 192.0;

/// BSP world-face triangle grid for decal projection.
#[derive(Debug, Clone, Default)]
pub struct DecalBuilder {
    triangles: Vec<DecalTri>,
    cells: HashMap<(i32, i32, i32), Vec<u32>>,
}

fn face_polygon(
    face: &DFace,
    vertices: &[asset_bsp::DVertex],
    edges: &[asset_bsp::DEdge],
    surfedges: &[i32],
) -> Option<Vec<Vec3>> {
    let first = usize::try_from(face.firstedge).ok()?;
    let count = usize::try_from(face.numedges).ok()?;
    if count < 3 {
        return None;
    }
    let mut polygon = Vec::with_capacity(count);
    for &se in surfedges.get(first..first.checked_add(count)?)? {
        let edge_index = usize::try_from(se.checked_abs()?).ok()?;
        let edge = edges.get(edge_index)?;
        let vertex_index = usize::from(if se >= 0 { edge.v[0] } else { edge.v[1] });
        let position = vertices.get(vertex_index)?.position;
        let p = Vec3::from_array(position);
        if !p.is_finite() {
            return None;
        }
        polygon.push(p);
    }
    Some(polygon)
}

impl DecalBuilder {
    /// Build the triangle grid from a BSP. Only world-model faces are
    /// considered (brush-model faces are model-local); malformed faces are
    /// skipped and never abort the map.
    pub fn from_bsp_bytes(bytes: &[u8]) -> Self {
        let Ok(bsp) = BspFile::parse(bytes) else {
            return Self::default();
        };
        Self::from_bsp(&bsp)
    }

    pub fn from_bsp(bsp: &BspFile) -> Self {
        let mut builder = DecalBuilder::default();
        let Ok(faces) = bsp.faces() else {
            return builder;
        };
        let Ok(vertices) = bsp.vertices() else {
            return builder;
        };
        let Ok(edges) = bsp.edges() else {
            return builder;
        };
        let Ok(surfedges) = bsp.surf_edges() else {
            return builder;
        };
        let Ok(planes) = bsp.planes() else {
            return builder;
        };
        let Ok(texinfos) = bsp.tex_infos() else {
            return builder;
        };
        let Ok(models) = bsp.models() else {
            return builder;
        };
        // Brush-model placements (doors/func_brush/...) from the entity
        // lump: each `*N` model is placed by the first non-invisible entity
        // referencing it, matching engine-world's brush renderer.
        let mut model_transforms: HashMap<usize, glam::Mat4> = HashMap::new();
        for entity in bsp.entities().unwrap_or_default() {
            let Some(model_str) = entity.get_str("model") else {
                continue;
            };
            let Some(index) = model_str
                .trim()
                .strip_prefix('*')
                .and_then(|n| n.trim().parse::<usize>().ok())
            else {
                continue;
            };
            if index == 0 || index >= models.len() || model_transforms.contains_key(&index) {
                continue;
            }
            let classname = entity.classname().unwrap_or("").trim().to_ascii_lowercase();
            if classname.starts_with("prop_")
                || classname.starts_with("trigger_")
                || matches!(
                    classname.as_str(),
                    "func_areaportal" | "func_areaportalwindow" | "func_occluder" | "func_lod"
                )
            {
                continue;
            }
            let origin = entity.origin().unwrap_or([0.0; 3]);
            let angles = entity.angles().unwrap_or([0.0; 3]);
            if origin.iter().all(|v| v.is_finite()) && angles.iter().all(|v| v.is_finite()) {
                model_transforms.insert(index, source_entity_transform(origin, angles));
            }
        }
        for (model_index, model) in models.iter().enumerate() {
            let transform = if model_index == 0 {
                None
            } else {
                model_transforms.get(&model_index).copied()
            };
            if model_index != 0 && transform.is_none() {
                continue;
            }
            let face_start = model.firstface.max(0) as usize;
            let face_end = face_start
                .saturating_add(model.numfaces.max(0) as usize)
                .min(faces.len());
            let normal_matrix = transform.map(glam::Mat3::from_mat4);
            for face in faces.iter().take(face_end).skip(face_start) {
                let texinfo_index = face.texinfo.max(0) as usize;
                let Some(texinfo) = texinfos.get(texinfo_index) else {
                    continue;
                };
                let flags = texinfo.surface_flags();
                if flags & (SURF_SKY | SURF_SKY2D | SURF_TRIGGER | SURF_NODRAW | SURF_NODECALS) != 0
                {
                    continue;
                }
                if let Ok(name) = bsp.texdata_texture_name(texinfo.texdata) {
                    let lower = name.to_ascii_lowercase();
                    if lower.starts_with("tools/")
                        || lower.starts_with("skybox/")
                        || lower.contains("toolsskybox")
                    {
                        continue;
                    }
                }
                let Some(polygon) = face_polygon(face, vertices, edges, surfedges) else {
                    continue;
                };
                if polygon.len() < 3 {
                    continue;
                }
                let Some(plane) = planes.get(face.planenum as usize) else {
                    continue;
                };
                let local_normal = plane_normal(plane, face);
                let normal = match normal_matrix {
                    Some(rot) => rot.mul_vec3(local_normal).normalize_or_zero(),
                    None => local_normal,
                };
                if normal.length_squared() < 0.5 {
                    continue;
                }
                let polygon: Vec<Vec3> = match transform {
                    Some(mat) => polygon
                        .into_iter()
                        .map(|p| mat.transform_point3(p))
                        .collect(),
                    None => polygon,
                };
                if !polygon.iter().all(|p| p.is_finite()) {
                    continue;
                }
                for i in 1..polygon.len() - 1 {
                    let verts = [polygon[0], polygon[i], polygon[i + 1]];
                    let mut area2 = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
                    if area2.length_squared() < 1e-8 {
                        continue;
                    }
                    if area2.dot(normal) < 0.0 {
                        area2 = -area2;
                    }
                    let bounds_min = verts[0].min(verts[1]).min(verts[2]);
                    let bounds_max = verts[0].max(verts[1]).max(verts[2]);
                    let tri = DecalTri {
                        verts,
                        normal,
                        bounds_min,
                        bounds_max,
                    };
                    let tri_index = builder.triangles.len() as u32;
                    builder.triangles.push(tri);
                    let cell_min = cell_coords(bounds_min);
                    let cell_max = cell_coords(bounds_max);
                    for cx in cell_min.0..=cell_max.0 {
                        for cy in cell_min.1..=cell_max.1 {
                            for cz in cell_min.2..=cell_max.2 {
                                builder
                                    .cells
                                    .entry((cx, cy, cz))
                                    .or_default()
                                    .push(tri_index);
                            }
                        }
                    }
                }
            }
        }
        builder
    }

    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Project one decal at `origin` with half extents
    /// `(half_width, half_height)`. Returns empty geometry when no nearby
    /// world face is hit.
    pub fn project(&self, origin: [f32; 3], half_width: f32, half_height: f32) -> DecalGeometry {
        let mut out = DecalGeometry::default();
        let origin_v = Vec3::from_array(origin);
        if !origin_v.is_finite()
            || !half_width.is_finite()
            || !half_height.is_finite()
            || half_width <= 1e-3
            || half_height <= 1e-3
        {
            return out;
        }
        let radius = half_width.max(half_height);
        let query_min = origin_v - Vec3::splat(radius + 1.0);
        let query_max = origin_v + Vec3::splat(radius + 1.0);
        let cell_min = cell_coords(query_min);
        let cell_max = cell_coords(query_max);
        let mut seen: HashSet<u32> = HashSet::new();
        let mut candidates: Vec<u32> = Vec::new();
        for cx in cell_min.0..=cell_max.0 {
            for cy in cell_min.1..=cell_max.1 {
                for cz in cell_min.2..=cell_max.2 {
                    if let Some(list) = self.cells.get(&(cx, cy, cz)) {
                        for &tri_index in list {
                            if seen.insert(tri_index) {
                                candidates.push(tri_index);
                            }
                        }
                    }
                }
            }
        }
        candidates.sort_unstable();
        for tri_index in candidates {
            let Some(tri) = self.triangles.get(tri_index as usize) else {
                continue;
            };
            if tri.bounds_max.x < query_min.x
                || tri.bounds_min.x > query_max.x
                || tri.bounds_max.y < query_min.y
                || tri.bounds_min.y > query_max.y
                || tri.bounds_max.z < query_min.z
                || tri.bounds_min.z > query_max.z
            {
                continue;
            }
            // Plane distance gate: `infodecal` origins sit on the surface
            // they decal; reject faces well off the origin (otherwise a
            // floor decal near a wall would also wrap onto the wall).
            const MAX_DECAL_PLANE_DISTANCE: f32 = 2.0;
            let plane_dist = (origin_v - tri.verts[0]).dot(tri.normal).abs();
            if plane_dist > MAX_DECAL_PLANE_DISTANCE {
                continue;
            }
            project_onto_triangle(tri, origin_v, half_width, half_height, &mut out);
        }
        // Drop unused vertices (clipping may skip triangles).
        compact_geometry(&mut out);
        out
    }
}

/// Source QAngle rotation (`R = Rz(yaw) * Ry(pitch) * Rx(roll)`, columns
/// are the images of +X/+Y/+Z); mirrors `engine_world::entity_angle_matrix`.
fn source_angle_matrix(pitch_yaw_roll: [f32; 3]) -> glam::Mat4 {
    let (sp, cp) = pitch_yaw_roll[0].to_radians().sin_cos();
    let (sy, cy) = pitch_yaw_roll[1].to_radians().sin_cos();
    let (sr, cr) = pitch_yaw_roll[2].to_radians().sin_cos();
    glam::Mat4::from_mat3(glam::Mat3::from_cols(
        Vec3::new(cp * cy, cp * sy, -sp),
        Vec3::new(sp * sr * cy - cr * sy, sp * sr * sy + cr * cy, sr * cp),
        Vec3::new(sp * cr * cy + sr * sy, sp * cr * sy - sr * cy, cr * cp),
    ))
}

fn source_entity_transform(origin: [f32; 3], angles: [f32; 3]) -> glam::Mat4 {
    let mut mat = source_angle_matrix(angles);
    mat.w_axis = Vec3::from_array(origin).extend(1.0);
    mat
}

fn plane_normal(plane: &DPlane, face: &DFace) -> Vec3 {
    let n = Vec3::from_array(plane.normal);
    let len = n.length();
    let unit = if len > 1e-6 && n.is_finite() {
        n / len
    } else {
        Vec3::Z
    };
    if face.side != 0 { -unit } else { unit }
}

fn cell_coords(p: Vec3) -> (i32, i32, i32) {
    (
        (p.x / CELL_SIZE).floor() as i32,
        (p.y / CELL_SIZE).floor() as i32,
        (p.z / CELL_SIZE).floor() as i32,
    )
}

/// Decal tangent basis: floor/ceiling uses +X reference, walls use -Z up
/// (noclip `buildDecal`).
fn decal_basis(normal: Vec3) -> (Vec3, Vec3) {
    if normal.z.abs() >= 0.7 {
        let u = Vec3::X;
        let v = u.cross(normal);
        let u = normal.cross(v);
        (u.normalize_or_zero(), v.normalize_or_zero())
    } else {
        let v = -Vec3::Z;
        let u = normal.cross(v);
        let v = u.cross(normal);
        (u.normalize_or_zero(), v.normalize_or_zero())
    }
}

/// Clip a triangle (in decal local 2D `[-1,1]^2` units) against the unit
/// square using Sutherland-Hodgman. Each vertex carries `(x, y)` in decal
/// space. Returns polygon vertices in order.
fn clip_polygon_to_square(mut poly: Vec<(f32, f32)>) -> Vec<(f32, f32)> {
    let edges: [(f32, f32, f32); 4] = [
        // (axis, bound, keep_above_sign): keep axis*keep >= bound*keep
        (0.0, -1.0, 1.0),
        (0.0, 1.0, -1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
    ];
    for (axis, bound, keep_sign) in edges {
        if poly.is_empty() {
            break;
        }
        let coord = |p: (f32, f32)| if axis == 0.0 { p.0 } else { p.1 };
        let inside = |p: (f32, f32)| coord(p) * keep_sign >= bound * keep_sign - 1e-9;
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let cur = poly[i];
            let prev = poly[(i + poly.len() - 1) % poly.len()];
            let (cur_in, prev_in) = (inside(cur), inside(prev));
            if cur_in != prev_in {
                let c_cur = coord(cur);
                let c_prev = coord(prev);
                let denom = c_cur - c_prev;
                let t = if denom.abs() > 1e-12 {
                    (bound - c_prev) / denom
                } else {
                    0.0
                };
                out.push((prev.0 + (cur.0 - prev.0) * t, prev.1 + (cur.1 - prev.1) * t));
            }
            if cur_in {
                out.push(cur);
            }
        }
        poly = out;
    }
    poly
}

fn project_onto_triangle(
    tri: &DecalTri,
    origin: Vec3,
    half_width: f32,
    half_height: f32,
    out: &mut DecalGeometry,
) -> bool {
    let n = tri.normal;
    let plane_point = origin - n * (origin - tri.verts[0]).dot(n);
    let (basis_u, basis_v) = decal_basis(n);
    if basis_u.length_squared() < 0.5 || basis_v.length_squared() < 0.5 {
        return false;
    }
    let to_local = |p: Vec3| -> (f32, f32) {
        let d = p - origin;
        (d.dot(basis_u) / half_width, d.dot(basis_v) / half_height)
    };
    // Reject triangles entirely outside the decal square quickly.
    let local: Vec<(f32, f32)> = tri.verts.iter().map(|&v| to_local(v)).collect();
    let min_x = local.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
    let max_x = local.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
    let min_y = local.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let max_y = local.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    if max_x < -1.0 || min_x > 1.0 || max_y < -1.0 || min_y > 1.0 {
        return false;
    }
    let clipped = clip_polygon_to_square(local);
    if clipped.len() < 3 {
        return false;
    }
    let base = out.positions.len() as u32;
    for (lx, ly) in &clipped {
        if !lx.is_finite() || !ly.is_finite() {
            return false;
        }
        let world =
            plane_point + basis_u * (*lx * half_width) + basis_v * (*ly * half_height) + n * 0.1;
        if !world.is_finite() {
            return false;
        }
        out.positions.push(world.to_array());
        out.uvs.push([(*lx + 1.0) * 0.5, (*ly + 1.0) * 0.5]);
    }
    for i in 1..clipped.len() - 1 {
        out.indices
            .extend_from_slice(&[base, base + i as u32, base + (i + 1) as u32]);
    }
    true
}

/// Remove vertices not referenced by any index (clipping can leave unused
/// vertices if a later triangle aborts mid-way; normally a no-op).
fn compact_geometry(geom: &mut DecalGeometry) {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::with_capacity(geom.indices.len());
    for &old in &geom.indices {
        let new_index = *remap.entry(old).or_insert_with(|| {
            let new_index = positions.len() as u32;
            if let (Some(&p), Some(&uv)) =
                (geom.positions.get(old as usize), geom.uvs.get(old as usize))
            {
                positions.push(p);
                uvs.push(uv);
            }
            new_index
        });
        indices.push(new_index);
    }
    geom.positions = positions;
    geom.uvs = uvs;
    geom.indices = indices;
}

/// Parse `infodecal` entities from BSP entity entries: `(texture, origin)`
/// pairs. Entities without `texture` or `origin` are skipped.
pub fn parse_infodecals(entries: &[asset_bsp::EntityEntry]) -> Vec<(String, [f32; 3])> {
    let mut out = Vec::new();
    for entry in entries {
        let Some(class) = entry.classname() else {
            continue;
        };
        if !class.trim().eq_ignore_ascii_case("infodecal") {
            continue;
        }
        let Some(texture) = entry
            .get_str("texture")
            .map(|s| s.trim().replace('\\', "/"))
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let Some(origin) = entry.origin() else {
            continue;
        };
        if origin.iter().all(|v| v.is_finite()) {
            out.push((texture, origin));
        }
    }
    out
}

/// Extract overlay/decal material names (used by census/tests).
pub fn overlay_material_names(bsp: &BspFile, overlays: &[DOVerlay]) -> Vec<Option<String>> {
    let texinfos = bsp.tex_infos().unwrap_or(&[]);
    overlays
        .iter()
        .map(|o| {
            let idx = usize::try_from(o.texinfo).ok()?;
            let texinfo = texinfos.get(idx)?;
            bsp.texdata_texture_name(texinfo.texdata)
                .ok()
                .map(|s| s.to_string())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_lump(file: &mut Vec<u8>, bytes: &[u8]) -> usize {
        let off = file.len();
        file.extend_from_slice(bytes);
        off
    }

    fn write_lump(file: &mut [u8], idx: usize, off: usize, len: usize) {
        let base = 8 + idx * 16;
        file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
        file[base + 4..base + 8].copy_from_slice(&(len as i32).to_le_bytes());
    }

    fn synthetic_bsp_with_floor_and_wall() -> Vec<u8> {
        let mut file = vec![0u8; 1036];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        // planes: 0 = floor normal +Z dist 0; 1 = wall normal +X dist 10.
        let mut planes = Vec::new();
        for (n, d) in [([0.0f32, 0.0, 1.0], 0.0f32), ([1.0, 0.0, 0.0], 10.0)] {
            for v in n {
                planes.extend_from_slice(&v.to_le_bytes());
            }
            planes.extend_from_slice(&d.to_le_bytes());
            planes.extend_from_slice(&0i32.to_le_bytes());
        }
        let planes_off = append_lump(&mut file, &planes);
        write_lump(&mut file, 1, planes_off, planes.len());
        let verts: [[f32; 3]; 8] = [
            [-64.0, -64.0, 0.0],
            [64.0, -64.0, 0.0],
            [64.0, 64.0, 0.0],
            [-64.0, 64.0, 0.0],
            [10.0, -20.0, -20.0],
            [10.0, 20.0, -20.0],
            [10.0, 20.0, 20.0],
            [10.0, -20.0, 20.0],
        ];
        let mut vbytes = Vec::new();
        for v in verts {
            for c in v {
                vbytes.extend_from_slice(&c.to_le_bytes());
            }
        }
        let verts_off = append_lump(&mut file, &vbytes);
        write_lump(&mut file, 3, verts_off, vbytes.len());
        let edge_pairs: [(u16, u16); 8] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
        ];
        let mut ebytes = Vec::new();
        for (a, b) in edge_pairs {
            ebytes.extend_from_slice(&a.to_le_bytes());
            ebytes.extend_from_slice(&b.to_le_bytes());
        }
        let edges_off = append_lump(&mut file, &ebytes);
        write_lump(&mut file, 12, edges_off, ebytes.len());
        let se: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut sebytes = Vec::new();
        for s in se {
            sebytes.extend_from_slice(&s.to_le_bytes());
        }
        let se_off = append_lump(&mut file, &sebytes);
        write_lump(&mut file, 13, se_off, sebytes.len());
        // texinfos: 2 entries, 72 bytes each (flags @0, texdata @4).
        let mut tinfo = vec![0u8; 72 * 2];
        tinfo[4..8].copy_from_slice(&0i32.to_le_bytes());
        tinfo[72 + 4..72 + 8].copy_from_slice(&1i32.to_le_bytes());
        let tinfo_off = append_lump(&mut file, &tinfo);
        write_lump(&mut file, 6, tinfo_off, tinfo.len());
        // faces: 2 faces x 56 bytes; planenum u16@0, side u8@2,
        // firstedge i32@4, numedges i16@8, texinfo i16@10.
        let mut fbytes = vec![0u8; 56 * 2];
        let write_face =
            |buf: &mut [u8], idx: usize, plane: u16, side: u8, first: i32, n: i16, ti: i16| {
                let b = idx * 56;
                buf[b..b + 2].copy_from_slice(&plane.to_le_bytes());
                buf[b + 2] = side;
                buf[b + 4..b + 8].copy_from_slice(&first.to_le_bytes());
                buf[b + 8..b + 10].copy_from_slice(&n.to_le_bytes());
                buf[b + 10..b + 12].copy_from_slice(&ti.to_le_bytes());
            };
        write_face(&mut fbytes, 0, 0, 0, 0, 4, 0);
        write_face(&mut fbytes, 1, 1, 0, 4, 4, 1);
        let faces_off = append_lump(&mut file, &fbytes);
        write_lump(&mut file, 7, faces_off, fbytes.len());
        let mut td = vec![0u8; 32 * 2];
        for i in 0..2 {
            td[i * 32 + 12..i * 32 + 16].copy_from_slice(&32i32.to_le_bytes());
            td[i * 32 + 16..i * 32 + 20].copy_from_slice(&32i32.to_le_bytes());
        }
        let td_off = append_lump(&mut file, &td);
        write_lump(&mut file, 2, td_off, td.len());
        let mut model = vec![0u8; 48];
        model[40..44].copy_from_slice(&0i32.to_le_bytes());
        model[44..48].copy_from_slice(&2i32.to_le_bytes());
        let model_off = append_lump(&mut file, &model);
        write_lump(&mut file, 14, model_off, model.len());
        let entities = b"{\"classname\" \"worldspawn\"}\n";
        let ent_off = append_lump(&mut file, entities);
        write_lump(&mut file, 0, ent_off, entities.len());
        file
    }
    #[test]
    fn decal_projects_onto_floor_and_wall_and_clips() {
        let bytes = synthetic_bsp_with_floor_and_wall();
        let builder = DecalBuilder::from_bsp_bytes(&bytes);
        assert!(builder.triangle_count() >= 4, "floor+wall triangles");
        // Floor decal at (0,0,0) with half extents 16.
        let floor = builder.project([0.0, 0.0, 0.0], 16.0, 16.0);
        assert!(!floor.is_empty());
        assert!(floor.triangle_count() >= 2);
        for p in &floor.positions {
            assert!(p[2] > 0.05 && p[2] < 0.2, "floor decal lifted: {p:?}");
            assert!(
                p[0].abs() <= 16.001 && p[1].abs() <= 16.001,
                "clipped: {p:?}"
            );
        }
        for uv in &floor.uvs {
            assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]));
        }
        // Wall decal at (10, 0, 10): plane tangent basis spans Y/Z.
        let wall = builder.project([10.0, 0.0, 10.0], 8.0, 8.0);
        assert!(!wall.is_empty());
        for p in &wall.positions {
            assert!(
                (p[0] - 10.1).abs() < 0.01,
                "wall decal lifted along +X: {p:?}"
            );
            assert!(
                (p[2] - 10.0).abs() <= 8.001,
                "clipped to decal extent: {p:?}"
            );
            assert!(p[1].abs() <= 8.001);
        }
        // Far from any face -> empty.
        let none = builder.project([500.0, 500.0, 500.0], 8.0, 8.0);
        assert!(none.is_empty());
        // Degenerate inputs -> empty, no panic.
        assert!(builder.project([0.0, 0.0, 0.0], 0.0, 8.0).is_empty());
        assert!(builder.project([f32::NAN; 3], 8.0, 8.0).is_empty());
        // Append rebases indices.
        let mut combined = floor.clone();
        combined.append(&wall);
        assert_eq!(
            combined.positions.len(),
            floor.positions.len() + wall.positions.len()
        );
        assert!(
            combined
                .indices
                .iter()
                .all(|&i| (i as usize) < combined.positions.len())
        );
    }

    #[test]
    fn parse_infodecals_reads_texture_and_origin() {
        let bsp = {
            let bytes = synthetic_bsp_with_floor_and_wall();
            BspFile::parse_owned(bytes).expect("bsp")
        };
        let mut entries = bsp.entities().expect("entities");
        // Add synthetic infodecal via KvObject isn't public-constructible here;
        // instead test the parser against a tiny entity text via asset_bsp.
        let _ = &mut entries;
        let mut data = synthetic_bsp_with_floor_and_wall();
        let entities = b"{\"classname\" \"infodecal\" \"texture\" \"decals/stain01\" \"origin\" \"12 34 56\"}\n{\"classname\" \"infodecal\" \"origin\" \"1 2 3\"}\n{\"classname\" \"worldspawn\"}\n";
        let ent_off = data.len();
        data.extend_from_slice(entities);
        let base = 8;
        data[base..base + 4].copy_from_slice(&(ent_off as i32).to_le_bytes());
        data[base + 4..base + 8].copy_from_slice(&(entities.len() as i32).to_le_bytes());
        let bsp = BspFile::parse_owned(data).expect("bsp");
        let parsed = parse_infodecals(&bsp.entities().expect("entities"));
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "decals/stain01");
        assert_eq!(parsed[0].1, [12.0, 34.0, 56.0]);
    }
}
