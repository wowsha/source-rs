//! Visibility (M8 P38): BSP lump-4 PVS lookup + camera frustum culling.
//!
//! The world builder splits drawable world geometry into spatial cells
//! (see [`crate::geometry::build_scene_with_culling`]) so each chunk has
//! a compact AABB and a small set of BSP clusters derived from
//! `LEAFFACES`. [`SceneCull`] holds one [`ChunkCull`] descriptor per
//! scene chunk (parallel to `RenderScene.chunks`) and evaluates both
//! tests per frame:
//!
//! - **PVS**: camera eye -> BSP leaf via the node tree -> leaf cluster ->
//!   decompressed PVS row (`docs/FORMATS.md` §5). A chunk is visible when
//!   any of its clusters is set in the row. Missing/invalid camera leaf,
//!   solid leaf (`cluster < 0`), missing VIS lump, offset-0 rows and
//!   any decode error conservatively mean *all clusters visible*.
//! - **Frustum**: AABB vs the six camera frustum planes derived from
//!   `Camera::view_proj()` (`[0, 1]` wgpu/DX depth range).
//!
//! Chunks without PVS metadata (`pv_always_visible`, e.g. brush models,
//! detail sprites, overlays, props whose `prps` leaf list is unusable)
//! still get frustum-tested; empty chunks are always visible. This is
//! deliberately conservative: culling can only drop geometry that is
//! provably outside the view or the static PVS.

use asset_bsp::{BspError, BspFile, DLeaf, DNode, DPlane, VisLump};
use engine_core::scene::Camera;
use glam::Mat4;

use crate::WorldError;

/// Per-chunk culling descriptor, aligned with `RenderScene::chunks`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ChunkCull {
    /// World-space AABB minimum (Hammer units) when `has_bounds`.
    pub bounds_min: [f32; 3],
    /// World-space AABB maximum (Hammer units) when `has_bounds`.
    pub bounds_max: [f32; 3],
    /// True when the chunk has at least one finite vertex (AABB valid).
    pub has_bounds: bool,
    /// Union of BSP clusters of the leaves referencing the chunk's faces
    /// (sorted, deduplicated, `cluster >= 0`). Empty with
    /// `pv_always_visible = false` means "no cluster can see it" only if
    /// a producer deliberately made it PVS-only; producers in this crate
    /// and `app` set `pv_always_visible = true` when cluster data is
    /// missing.
    pub clusters: Vec<u16>,
    /// Skip the PVS test (always visible to PVS; frustum still applies).
    pub pv_always_visible: bool,
}

impl ChunkCull {
    /// Build bounds from a chunk's world-space positions. Empty or
    /// non-finite-only position lists yield `has_bounds = false`.
    pub fn from_positions(positions: &[[f32; 3]]) -> Self {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        let mut seen = false;
        for p in positions {
            if p.iter().all(|c| c.is_finite()) {
                for axis in 0..3 {
                    min[axis] = min[axis].min(p[axis]);
                    max[axis] = max[axis].max(p[axis]);
                }
                seen = true;
            }
        }
        if seen {
            Self {
                bounds_min: min,
                bounds_max: max,
                has_bounds: true,
                clusters: Vec::new(),
                pv_always_visible: true,
            }
        } else {
            Self {
                pv_always_visible: true,
                ..Self::default()
            }
        }
    }

    /// Attach a cluster union (sorted/deduplicated here).
    pub fn with_clusters(mut self, mut clusters: Vec<u16>) -> Self {
        clusters.sort_unstable();
        clusters.dedup();
        self.clusters = clusters;
        self.pv_always_visible = false;
        self
    }

    /// Mark the PVS test as skipped for this chunk.
    pub fn always_visible_pvs(mut self) -> Self {
        self.clusters.clear();
        self.pv_always_visible = true;
        self
    }
}

/// Decoded camera PVS row: a cluster bitset or the conservative
/// all-visible fallback.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PvsView {
    bits: Vec<u64>,
    all_visible: bool,
    /// Camera leaf index (`None` when the point lookup failed).
    pub leaf: Option<usize>,
    /// Camera leaf cluster (`None` for solid/cluster -1 leaves or lookup
    /// failure).
    pub cluster: Option<u16>,
    /// True when PVS data was unavailable/malformed and culling falls
    /// back to all clusters visible.
    pub fallback: bool,
}

impl PvsView {
    pub fn all_visible() -> Self {
        Self {
            bits: Vec::new(),
            all_visible: true,
            leaf: None,
            cluster: None,
            fallback: true,
        }
    }

    /// True when every cluster is treated as visible.
    pub fn is_all_visible(&self) -> bool {
        self.all_visible
    }

    /// Test one cluster id against this view (ids outside the bitset are
    /// not visible; callers use the all-visible fallback for bad ids).
    pub fn contains(&self, cluster: u16) -> bool {
        if self.all_visible {
            return true;
        }
        let index = usize::from(cluster);
        let word = index / 64;
        let bit = index % 64;
        self.bits
            .get(word)
            .is_some_and(|word| (word & (1u64 << bit)) != 0)
    }

    fn from_row(row: &[u8], leaf: Option<usize>, cluster: Option<u16>) -> Self {
        let mut bits = vec![0u64; row.len().div_ceil(8)];
        for (byte_index, &byte) in row.iter().enumerate() {
            if byte == 0 {
                continue;
            }
            let base_bit = byte_index * 8;
            for bit in 0..8u8 {
                if byte & (1 << bit) != 0 {
                    let index = base_bit + usize::from(bit);
                    bits[index / 64] |= 1u64 << (index % 64);
                }
            }
        }
        Self {
            bits,
            all_visible: false,
            leaf,
            cluster,
            fallback: false,
        }
    }
}

/// BSP visibility data (nodes, planes, leaves, lump-4 PVS rows).
#[derive(Debug, Clone)]
pub struct VisibilityWorld {
    planes: Vec<DPlane>,
    nodes: Vec<DNode>,
    leaves: Vec<DLeaf>,
    headnode: i32,
    vis: Option<VisLump>,
    /// True when the VIS lump parsed and has a non-zero cluster count.
    pvs_available: bool,
}

impl VisibilityWorld {
    /// Build visibility state from BSP bytes. Missing/malformed
    /// node/leaf/vis lumps degrade to the conservative all-visible
    /// fallback rather than failing the map (geometry already validated
    /// the map; culling is an optimization, never a load blocker).
    pub fn from_bytes(data: &[u8]) -> Result<Self, WorldError> {
        let bsp = BspFile::parse(data)?;
        Ok(Self::from_bsp(&bsp))
    }

    /// Build visibility state from an already-parsed BSP.
    pub fn from_bsp(bsp: &BspFile) -> Self {
        let planes = bsp.planes().map(<[DPlane]>::to_vec).unwrap_or_default();
        let nodes = bsp.nodes().map(<[DNode]>::to_vec).unwrap_or_default();
        let leaves = bsp.leaves().unwrap_or_default();
        let headnode = bsp
            .models()
            .ok()
            .and_then(|models| models.first().map(|model| model.headnode))
            .filter(|&head| head >= 0)
            .unwrap_or(0);
        let vis = bsp.visibility_lump().ok();
        let pvs_available = vis.as_ref().is_some_and(|vis| vis.num_clusters() > 0);
        Self {
            planes,
            nodes,
            leaves,
            headnode,
            vis,
            pvs_available,
        }
    }

    /// Number of PVS clusters in the visibility lump (0 when absent).
    pub fn cluster_count(&self) -> usize {
        self.vis.as_ref().map_or(0, VisLump::num_clusters)
    }

    /// True when lump-4 PVS rows are usable.
    pub fn pvs_available(&self) -> bool {
        self.pvs_available
    }

    /// Number of leaves in the BSP.
    pub fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    /// Walk the model-0 node tree to the leaf containing `point`
    /// (`docs/WORLD.md` §4.1: `dot(plane.normal, p) - plane.dist >= 0`
    /// takes `children[0]`). Returns `None` on malformed/cyclic trees or
    /// out-of-range indices.
    pub fn leaf_at(&self, point: [f32; 3]) -> Option<usize> {
        if !point.iter().all(|c| c.is_finite()) {
            return None;
        }
        let mut node_index = self.headnode;
        let mut steps = 0usize;
        while node_index >= 0 {
            steps += 1;
            if steps > self.nodes.len().saturating_add(1) {
                return None;
            }
            let node = self.nodes.get(usize::try_from(node_index).ok()?)?;
            let plane = self.planes.get(usize::try_from(node.planenum).ok()?)?;
            let dot = plane.normal[0] * point[0]
                + plane.normal[1] * point[1]
                + plane.normal[2] * point[2]
                - plane.dist;
            node_index = if dot >= 0.0 {
                node.children[0]
            } else {
                node.children[1]
            };
        }
        let leaf_index = usize::try_from(node_index.checked_neg()? - 1).ok()?;
        (leaf_index < self.leaves.len()).then_some(leaf_index)
    }

    /// Cluster id (`>= 0`) of a leaf, if that leaf is enterable/has PVS.
    pub fn cluster_of_leaf(&self, leaf: usize) -> Option<u16> {
        let cluster = self.leaves.get(leaf)?.cluster;
        (cluster >= 0).then_some(cluster as u16)
    }

    /// Conservative PVS view for a camera eye position. Any lookup/
    /// decode problem yields the all-visible fallback.
    pub fn pvs_for_point(&self, eye: [f32; 3]) -> PvsView {
        let Some(leaf) = self.leaf_at(eye) else {
            return PvsView::all_visible();
        };
        self.pvs_for_leaf(leaf)
    }

    /// PVS view for an explicit leaf index.
    pub fn pvs_for_leaf(&self, leaf: usize) -> PvsView {
        let Some(cluster) = self.cluster_of_leaf(leaf) else {
            return PvsView {
                leaf: Some(leaf),
                ..PvsView::all_visible()
            };
        };
        // Clusters without a valid row (beyond num_clusters) fall back
        // to all visible rather than black-holing the frame.
        if !self.pvs_available {
            return PvsView {
                leaf: Some(leaf),
                cluster: Some(cluster),
                ..PvsView::all_visible()
            };
        }
        let vis = self.vis.as_ref().expect("pvs_available implies vis");
        match vis.pvs_row(usize::from(cluster)) {
            Ok(None) => PvsView {
                bits: Vec::new(),
                all_visible: true,
                leaf: Some(leaf),
                cluster: Some(cluster),
                fallback: false,
            },
            Ok(Some(row)) => PvsView::from_row(&row, Some(leaf), Some(cluster)),
            Err(_) => PvsView {
                leaf: Some(leaf),
                cluster: Some(cluster),
                ..PvsView::all_visible()
            },
        }
    }

    /// Map every face index to the union of clusters of leaves that list
    /// it in `LEAFFACES` (`docs/FORMATS.md` §2.2/§5). Faces not listed in
    /// any non-solid leaf (or with malformed leaves/leaf-face data) map
    /// to `None`, which producers treat as `pv_always_visible`.
    pub fn face_clusters(&self, face_count: usize, leaf_faces: &[u16]) -> Vec<Option<Vec<u16>>> {
        let mut out: Vec<Option<Vec<u16>>> = vec![None; face_count];
        for leaf in &self.leaves {
            let Some(cluster) = (leaf.cluster >= 0).then_some(leaf.cluster as u16) else {
                continue;
            };
            let first = usize::from(leaf.first_leafface);
            let count = usize::from(leaf.num_leaffaces);
            let Some(end) = first.checked_add(count) else {
                continue;
            };
            let Some(faces) = leaf_faces.get(first..end) else {
                continue;
            };
            for &face in faces {
                let index = usize::from(face);
                let Some(slot) = out.get_mut(index) else {
                    continue;
                };
                let list = slot.get_or_insert_with(Vec::new);
                if !list.contains(&cluster) {
                    list.push(cluster);
                }
            }
        }
        for list in out.iter_mut().flatten() {
            list.sort_unstable();
            list.dedup();
        }
        out
    }

    /// Cluster union for a static prop's `prps` leaf-index list. Returns
    /// `None` when any leaf index is out of range or no leaf has a
    /// non-negative cluster (callers then mark the chunk
    /// `pv_always_visible`).
    pub fn clusters_for_leaves(&self, leaf_indices: &[u16]) -> Option<Vec<u16>> {
        if leaf_indices.is_empty() {
            return None;
        }
        let mut clusters = Vec::new();
        for &leaf_index in leaf_indices {
            let leaf = self.leaves.get(usize::from(leaf_index))?;
            if leaf.cluster >= 0 {
                clusters.push(leaf.cluster as u16);
            }
        }
        clusters.sort_unstable();
        clusters.dedup();
        if clusters.is_empty() {
            None
        } else {
            Some(clusters)
        }
    }
}

/// Six inward-facing frustum planes (`normal · p + d >= 0` inside).
#[derive(Debug, Clone, Copy)]
pub struct Frustum {
    planes: [[f32; 4]; 6],
    valid: bool,
}

impl Frustum {
    /// Build from a camera's `view_proj` (`[0, 1]` depth range).
    /// Non-finite matrices disable culling (`valid = false`), so a bad
    /// camera can never empty the frame.
    pub fn from_camera(camera: &Camera) -> Self {
        let m: Mat4 = camera.view_proj();
        let cols = m.to_cols_array_2d();
        // Row-major rows of the column-major matrix.
        let row = |r: usize| [cols[0][r], cols[1][r], cols[2][r], cols[3][r]];
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        if [r0, r1, r2, r3]
            .iter()
            .any(|row| row.iter().any(|v| !v.is_finite()))
        {
            return Self {
                planes: [[0.0; 4]; 6],
                valid: false,
            };
        }
        let add = |a: [f32; 4], b: [f32; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
        let sub = |a: [f32; 4], b: [f32; 4]| [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]];
        let raw = [
            add(r3, r0), // left:   w + x >= 0
            sub(r3, r0), // right:  w - x >= 0
            add(r3, r1), // bottom: w + y >= 0
            sub(r3, r1), // top:    w - y >= 0
            r2,          // near:   z >= 0 (wgpu/DX [0,1] depth)
            sub(r3, r2), // far:    w - z >= 0
        ];
        let mut planes = [[0.0f32; 4]; 6];
        let mut valid = true;
        for (i, plane) in raw.iter().enumerate() {
            let len = (plane[0] * plane[0] + plane[1] * plane[1] + plane[2] * plane[2]).sqrt();
            if !len.is_finite() || len <= 1e-20 {
                valid = false;
                break;
            }
            let inv = 1.0 / len;
            planes[i] = [
                plane[0] * inv,
                plane[1] * inv,
                plane[2] * inv,
                plane[3] * inv,
            ];
        }
        Self { planes, valid }
    }

    /// Conservative AABB test: false only when the box is entirely
    /// outside at least one plane (small epsilon keeps edge-touching
    /// geometry).
    pub fn intersects_aabb(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        if !self.valid {
            return true;
        }
        if !min.iter().chain(max.iter()).all(|c| c.is_finite()) {
            return true;
        }
        let center = [
            (min[0] + max[0]) * 0.5,
            (min[1] + max[1]) * 0.5,
            (min[2] + max[2]) * 0.5,
        ];
        let half = [
            (max[0] - min[0]).abs() * 0.5,
            (max[1] - min[1]).abs() * 0.5,
            (max[2] - min[2]).abs() * 0.5,
        ];
        for plane in &self.planes {
            let dist =
                plane[0] * center[0] + plane[1] * center[1] + plane[2] * center[2] + plane[3];
            let radius =
                plane[0].abs() * half[0] + plane[1].abs() * half[1] + plane[2].abs() * half[2];
            if dist + radius < -1e-3 {
                return false;
            }
        }
        true
    }
}

/// Chunk-level visibility descriptors plus the BSP visibility world.
#[derive(Debug, Clone)]
pub struct SceneCull {
    pub world: VisibilityWorld,
    /// One entry per `RenderScene::chunks` element (world chunks first
    /// from the builder, then props appended by the app).
    pub chunks: Vec<ChunkCull>,
}

impl SceneCull {
    /// Frame-level culling counters (filled by [`Self::fill_visible`]).
    pub fn fill_visible(
        &self,
        camera: &Camera,
        out: &mut Vec<bool>,
        stats: &mut CullFrameStats,
    ) -> PvsView {
        let pvs = self.world.pvs_for_point(camera.eye.to_array());
        let frustum = Frustum::from_camera(camera);
        out.clear();
        out.reserve(self.chunks.len());
        stats.total_chunks = self.chunks.len();
        stats.visible_chunks = 0;
        stats.pvs_culled = 0;
        stats.frustum_culled = 0;
        stats.pvs_fallback = pvs.fallback || pvs.is_all_visible();
        stats.camera_leaf = pvs.leaf;
        stats.camera_cluster = pvs.cluster;
        for chunk in &self.chunks {
            let mut visible = true;
            if chunk.has_bounds {
                if !frustum.intersects_aabb(chunk.bounds_min, chunk.bounds_max) {
                    stats.frustum_culled += 1;
                    visible = false;
                } else if !chunk.pv_always_visible
                    && !pvs.is_all_visible()
                    && !chunk.clusters.iter().any(|&cluster| pvs.contains(cluster))
                {
                    stats.pvs_culled += 1;
                    visible = false;
                }
            }
            if visible {
                stats.visible_chunks += 1;
            }
            out.push(visible);
        }
        pvs
    }
}

/// Per-frame culling statistics (logged by the app/benchmark).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CullFrameStats {
    pub total_chunks: usize,
    pub visible_chunks: usize,
    pub pvs_culled: usize,
    pub frustum_culled: usize,
    pub pvs_fallback: bool,
    pub camera_leaf: Option<usize>,
    pub camera_cluster: Option<u16>,
}

/// Ergonomic wrapper for `VisibilityWorld::from_bytes` errors that are
/// only BSP parse failures; kept for callers that want a typed result.
pub fn parse_visibility(data: &[u8]) -> Result<VisibilityWorld, BspError> {
    let bsp = BspFile::parse(data)?;
    Ok(VisibilityWorld::from_bsp(&bsp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::scene::Camera;
    use glam::Vec3;

    fn camera(eye: Vec3, forward: Vec3) -> Camera {
        Camera {
            eye,
            forward: forward.normalize(),
            up: Vec3::Z,
            fov_y_deg: 90.0,
            aspect: 1.0,
            znear: 0.1,
            zfar: 100.0,
        }
    }

    #[test]
    fn frustum_keeps_inside_and_culls_behind_side_and_far() {
        let cam = camera(Vec3::ZERO, Vec3::X);
        let frustum = Frustum::from_camera(&cam);
        assert!(frustum.intersects_aabb([5.0, -1.0, -1.0], [6.0, 1.0, 1.0]));
        assert!(frustum.intersects_aabb([5.0, -100.0, -100.0], [6.0, 100.0, 100.0]));
        assert!(!frustum.intersects_aabb([-20.0, -1.0, -1.0], [-10.0, 1.0, 1.0]));
        assert!(!frustum.intersects_aabb([5.0, 50.0, -1.0], [6.0, 60.0, 1.0]));
        assert!(!frustum.intersects_aabb([5.0, -1.0, -60.0], [6.0, 1.0, -50.0]));
        assert!(!frustum.intersects_aabb([200.0, -1.0, -1.0], [210.0, 1.0, 1.0]));
        assert!(!frustum.intersects_aabb([-1.0, -1.0, -1.0], [-0.5, 1.0, 1.0]));
        // Non-finite boxes stay visible (conservative).
        assert!(frustum.intersects_aabb([f32::NAN; 3], [1.0; 3]));
    }

    fn write_lump(file: &mut [u8], lump: usize, offset: usize, len: usize, version: i32) {
        let base = 8 + lump * 16;
        file[base..base + 4].copy_from_slice(&(offset as i32).to_le_bytes());
        file[base + 4..base + 8].copy_from_slice(&(len as i32).to_le_bytes());
        file[base + 8..base + 12].copy_from_slice(&version.to_le_bytes());
    }

    /// Minimal synthetic BSP: one node splitting x=0 into leaf 0 (x >= 0,
    /// cluster 0) and leaf 1 (x < 0, cluster 1), plus leaf 2 (cluster 2).
    /// VIS rows (3 clusters, 1 byte/row): cluster 0 -> clusters 0+1,
    /// cluster 1 -> cluster 0, cluster 2 -> offset 0 (all visible).
    fn synthetic_visibility_bsp() -> Vec<u8> {
        let header = 1036usize;
        let mut planes = Vec::new();
        for value in [1.0f32, 0.0, 0.0, 0.0] {
            planes.extend_from_slice(&value.to_le_bytes());
        }
        planes.extend_from_slice(&0i32.to_le_bytes()); // type
        assert_eq!(planes.len(), 20);

        // node: planenum 0, children [leaf0=-1, leaf1=-2]
        let mut node = Vec::new();
        node.extend_from_slice(&0i32.to_le_bytes());
        node.extend_from_slice(&(-1i32).to_le_bytes());
        node.extend_from_slice(&(-2i32).to_le_bytes());
        node.extend_from_slice(&[0u8; 12]); // mins/maxs
        node.extend_from_slice(&0u16.to_le_bytes()); // firstface
        node.extend_from_slice(&0u16.to_le_bytes()); // numfaces
        node.extend_from_slice(&(-1i16).to_le_bytes()); // area
        node.extend_from_slice(&0i16.to_le_bytes()); // pad
        assert_eq!(node.len(), 32);

        let mut leaves = Vec::new();
        for cluster in [0i16, 1, 2] {
            let mut leaf = vec![0u8; 32];
            leaf[0..4].copy_from_slice(&1i32.to_le_bytes()); // contents solid? irrelevant
            leaf[4..6].copy_from_slice(&cluster.to_le_bytes());
            leaves.extend_from_slice(&leaf);
        }

        // model 0: mins/maxs/origin 9 f32 = 36 bytes, headnode @36,
        // firstface @40, numfaces @44
        let mut model = vec![0u8; 48];
        model[36..40].copy_from_slice(&0i32.to_le_bytes());
        model[40..44].copy_from_slice(&0i32.to_le_bytes());
        model[44..48].copy_from_slice(&0i32.to_le_bytes());

        // vis: 3 clusters, header 4 + 3*8 = 28 bytes; rows at 28, 29, 30
        let mut vis = Vec::new();
        vis.extend_from_slice(&3i32.to_le_bytes());
        for (pvs, pas) in [(28i32, 0i32), (29, 0), (0, 0)] {
            vis.extend_from_slice(&pvs.to_le_bytes());
            vis.extend_from_slice(&pas.to_le_bytes());
        }
        assert_eq!(vis.len(), 28);
        vis.extend_from_slice(&[0b0000_0011, 0b0000_0001, 0]);

        let mut file = vec![0u8; header];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut offset = header;
        let mut place = |lump: usize, bytes: &[u8], version: i32| {
            let start = offset;
            file.extend_from_slice(bytes);
            write_lump(&mut file, lump, start, bytes.len(), version);
            offset += bytes.len();
        };
        place(asset_bsp::LUMP_PLANES, &planes, 0);
        place(asset_bsp::LUMP_NODES, &node, 0);
        place(asset_bsp::LUMP_LEAVES, &leaves, 1);
        place(asset_bsp::LUMP_MODELS, &model, 0);
        place(asset_bsp::LUMP_VISIBILITY, &vis, 0);
        file
    }

    #[test]
    fn synthetic_pvs_leaf_lookup_and_visible_sets() {
        let bytes = synthetic_visibility_bsp();
        let world = VisibilityWorld::from_bytes(&bytes).expect("visibility world");
        assert_eq!(world.cluster_count(), 3);
        assert_eq!(world.leaf_count(), 3);
        assert!(world.pvs_available());
        assert_eq!(world.leaf_at([10.0, 0.0, 0.0]), Some(0));
        assert_eq!(world.leaf_at([-10.0, 0.0, 0.0]), Some(1));
        assert_eq!(world.leaf_at([f32::NAN, 0.0, 0.0]), None);

        let pvs0 = world.pvs_for_point([10.0, 0.0, 0.0]);
        assert_eq!(pvs0.leaf, Some(0));
        assert_eq!(pvs0.cluster, Some(0));
        assert!(!pvs0.is_all_visible());
        assert!(pvs0.contains(0) && pvs0.contains(1));
        assert!(!pvs0.contains(2));

        let pvs1 = world.pvs_for_point([-10.0, 0.0, 0.0]);
        assert_eq!(pvs1.cluster, Some(1));
        assert!(pvs1.contains(0));
        assert!(!pvs1.contains(1) && !pvs1.contains(2));

        let pvs2 = world.pvs_for_leaf(2);
        assert_eq!(pvs2.cluster, Some(2));
        assert!(pvs2.is_all_visible(), "offset-0 row means all visible");
        assert!(pvs2.contains(2) && pvs2.contains(99));

        // Out-of-range leaf -> conservative fallback.
        let bad = world.pvs_for_leaf(99);
        assert!(bad.is_all_visible());
        assert!(bad.fallback);
    }

    #[test]
    fn synthetic_chunk_cull_tests_pvs_and_frustum() {
        let bytes = synthetic_visibility_bsp();
        let world = VisibilityWorld::from_bytes(&bytes).expect("visibility world");
        let in_front = ChunkCull::from_positions(&[[5.0, -1.0, -1.0], [6.0, 1.0, 1.0]]);
        let behind = ChunkCull::from_positions(&[[-20.0, -1.0, -1.0], [-10.0, 1.0, 1.0]]);
        let visible_cluster = in_front.clone().with_clusters(vec![1]);
        let hidden_cluster = in_front.clone().with_clusters(vec![2]);
        let mid = ChunkCull::from_positions(&[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]);
        let cull = SceneCull {
            world,
            chunks: vec![
                visible_cluster,
                hidden_cluster,
                in_front.clone().always_visible_pvs(),
                behind.always_visible_pvs(),
                mid.with_clusters(vec![0, 1]),
                ChunkCull::default(), // empty chunk: always visible
            ],
        };
        let cam = camera(Vec3::ZERO, Vec3::X);
        let mut mask = Vec::new();
        let mut stats = CullFrameStats::default();
        let pvs = cull.fill_visible(&cam, &mut mask, &mut stats);
        assert_eq!(pvs.cluster, Some(0));
        assert_eq!(
            mask,
            vec![true, false, true, false, true, true],
            "visible cluster / hidden PVS cluster / always-visible in front / frustum culled / union cluster / empty"
        );
        assert_eq!(stats.total_chunks, 6);
        assert_eq!(stats.visible_chunks, 4);
        assert_eq!(stats.pvs_culled, 1);
        assert_eq!(stats.frustum_culled, 1);
        assert!(!stats.pvs_fallback);
        assert_eq!(stats.camera_leaf, Some(0));
        assert_eq!(stats.camera_cluster, Some(0));

        // Eye in cluster 1: chunk with cluster 1 hidden (only cluster 0
        // visible in cluster-1's row), all-visible chunk stays.
        let cam_neg = camera(Vec3::new(-5.0, 0.0, 0.0), Vec3::X);
        cull.fill_visible(&cam_neg, &mut mask, &mut stats);
        assert_eq!(stats.camera_cluster, Some(1));
        assert!(!mask[0], "cluster 1 is not visible from cluster 1's row");
        assert!(!mask[0]);
        assert!(mask[4], "union {{0,1}} should be visible via cluster 0");
        assert!(mask[2] && mask[5]);
    }

    #[test]
    fn face_clusters_and_leaf_lists_map_to_pvs() {
        let bytes = synthetic_visibility_bsp();
        let bsp = BspFile::parse(&bytes).expect("bsp");
        let mut world = VisibilityWorld::from_bsp(&bsp);
        // Give leaves 0 and 1 one face each via synthetic LEAFFACES data.
        world.leaves[0].first_leafface = 0;
        world.leaves[0].num_leaffaces = 1;
        world.leaves[1].first_leafface = 1;
        world.leaves[1].num_leaffaces = 1;
        let map = world.face_clusters(8, &[7, 7, 3, 0]);
        assert_eq!(map[7], Some(vec![0, 1]), "face 7 listed by leaves 0,1");
        assert_eq!(map[0], None, "unlisted face");
        assert_eq!(map[1], None, "unlisted face");
        assert_eq!(map[3], None, "leaf-face 0 invalid index ignored");

        assert_eq!(world.clusters_for_leaves(&[0]), Some(vec![0]));
        assert_eq!(world.clusters_for_leaves(&[0, 1]), Some(vec![0, 1]));
        assert_eq!(world.clusters_for_leaves(&[99]), None);
        assert_eq!(world.clusters_for_leaves(&[]), None);
    }
}
