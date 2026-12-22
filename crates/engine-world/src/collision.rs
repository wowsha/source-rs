//! Analytic brush collision: swept-AABB trace against BSP brushes.
//!
//! Source 1 ships no clipnode lump (lump 9 is OCCLUSION in v19/v20
//! files — see `docs/FORMATS.md` §1.2/§2.8), so collision is rebuilt
//! from brushes (lumps 18/19) plus planes (lump 1). The trace is
//! analytic, not a triangle soup: a brush is the convex polyhedron
//! `normal·x <= dist` for each side plane (sides face out of the
//! brush), and a swept hull is reduced to a point trace against
//! planes expanded by the hull — the same expansion the SDK tool
//! trace uses (`DM_ClipBoxToBrush`, `ref/source-sdk-2013`
//! `src/utils/vrad/trace.cpp`): for plane normal `n`, the expanded
//! plane is `n·x <= dist - min_b(n·b)` over hull corners `b`, i.e.
//! `dist - dot(ofs, n)` with `ofs` picking `hull.mins` where
//! `n >= 0` and `hull.maxs` where `n < 0`. For symmetric hulls this
//! is the `docs/WORLD.md` §11.2 support expansion; the
//! `min`-corner form is the correct generalisation to asymmetric
//! hulls (e.g. Source's feet-origin player hull
//! `(-16,-16,0)..(16,16,72)`), which the tests exercise both ways.
//! Bevel planes are included for box hulls and skipped for point
//! hulls, mirroring the SDK's box/point cases.
//!
//! Brush-to-model assignment follows the format: each model's
//! `headnode` tree is walked to its leaves and the brushes listed
//! in `LEAFBRUSHES` for those leaves belong to that model (a brush
//! is assigned to the first model whose leaves list it). Model 0
//! is world space. Models 1..n store geometry relative to their
//! entity origin (VBSP subtracts the origin from every plane
//! distance at compile time), so each model>0 brush plane is
//! transformed by the owning entity's spawn pose
//! (`T(origin) · R(angles)`, Source `AngleMatrix` convention)
//! parsed from the entity lump's `model "*N"` key. Brushes no
//! model's leaves list are not traced: VBSP omits brushes that
//! are fully embedded (no exposed surface) from leaf lists —
//! `d1_trainstation_01` has 35 such brushes (32 solid), none of
//! them reachable without passing through a listed brush — and
//! including them would misplace model-local brushes whose
//! space is otherwise unknown. Brushes whose contents do not intersect
//! `MASK_PLAYERSOLID_BRUSHONLY` (SOLID|MOVEABLE|PLAYERCLIP|WINDOW|
//! GRATE) are excluded, which drops detail/water/ladder/trigger/
//! monsterclip brushes. `dmodel.origin` is not used: VBSP never
//! writes it (always zero in shipped files).
//!
//! Ladder entities (`func_useableladder`, paired `func_ladderendpoint`,
//! legacy `func_ladder` brush volumes and `info_ladder_dismount`) are parsed
//! alongside collision and exposed through
//! [`engine_core::collision::CollisionQuery::ladders`] (see
//! [`crate::ladder`]); ladder brushes themselves are non-player-solid and
//! excluded from the solid brush set.
//!
//! Known limitations (documented, not silent): brush entities
//! are frozen at spawn pose, and `allsolid` is per-brush (a
//! segment solid across a union of brushes with no single
//! all-solid brush reports `allsolid = false`). Runtime-disabled
//! brush models ([`CollisionWorld::disable_brush_model`], used for
//! destroyed breakable brushes) are skipped by every query and
//! [`CollisionWorld::physics_export`] without rebuilding grids.
//!
//! Displacement terrain (M7): the tessellated displacement
//! surface — the exact grid `geometry` renders (`2^power + 1`,
//! corner rotation, alternating diagonals, REMOVE-tagged
//! triangles dropped exactly as for rendering) — is traced as a
//! triangle list alongside the brushes, because Source terrain
//! collision comes from the displaced surface, not the flat
//! brush underneath it (which otherwise lets the player sink
//! into / fall through slopes). See [`sweep_triangle`] for
//! the two tests (footprint rays + expanded-plane crossing)
//! and their conservatism. Terrain triangles are world-space
//! (brush-model placements applied), with per-triangle AABBs.
//!
//! Static props collide with the convex hulls parsed from their Source
//! `.phy` VPHY/IVP compact surfaces ([`CollisionWorld::add_collision_hull`],
//! one collider per convex ledge, transformed by the prop pose and tagged
//! [`CollisionSource::Prop`]). Hulls use the same plane-sweep as brushes
//! (`sweep_planes`), so compound prop collision stays convex and exact
//! through doorways/arches/ship interiors. The single-OBB per prop helper
//! ([`CollisionWorld::add_collision_obb`]) remains for synthetic callers
//! and as the final fallback when a solid prop model has neither `.phy`
//! hulls nor render triangles. Models without `.phy` collision data fall
//! back to their render mesh triangles via `add_collision_mesh` (spatial
//! grid accelerated). Triangle, OBB and hull broadphase is
//! a uniform XY spatial grid ([`GRID_CELL_SIZE`] units): each
//! entry is indexed into every cell its XY AABB overlaps, the
//! grids are built by [`CollisionWorld::finalize`] (once, after
//! terrain construction and after all props are added; `from_bsp`
//! finalizes internally), and queries only visit cells overlapped
//! by the swept hull / query point. Unfinalized worlds (synthetic
//! tests) fall back to linear scans. Brush broadphase remains a
//! linear scan over solid-brush AABBs. Malformed
//! brushes (bad side/plane ranges, degenerate normals) are
//! skipped and counted in [`CollisionStats::brushes_skipped`];
//! malformed displacement faces are skipped and counted in
//! `terrain_faces_skipped`; malformed lump lengths are typed
//! [`WorldError::Bsp`] errors from `asset-bsp`. Nothing here
//! panics on bad input.

#[path = "collision_export.rs"]
pub mod physics_export;

pub use physics_export::{PhysicsBrushExport, PhysicsCollisionExport, PhysicsObbExport};

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use asset_bsp::{BspFile, DFace, EntityEntry};
use engine_core::collision::{CollisionQuery, Hull, Ladder, Trace};
use glam::{Mat3, Mat4, Vec3};

use crate::WorldError;

/// Plane-distance tolerance in Hammer units (`DIST_EPSILON`,
/// `ref/source-sdk-2013/src/public/coordsize.h`): hits stop this
/// far short of the surface, and hulls resting within it of a
/// plane count as touching it, not as inside it.
const EPS: f32 = 0.03125;

/// `MASK_PLAYERSOLID_BRUSHONLY` contents bits (`bspflags.h`).
const MASK_PLAYERSOLID_BRUSHONLY: i32 = 0x1 /* SOLID */
    | 0x2 /* WINDOW */
    | 0x8 /* GRATE */
    | 0x4000 /* MOVEABLE */
    | 0x10000; /* PLAYERCLIP */

/// Counts from building a [`CollisionWorld`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CollisionStats {
    /// Brush models in the BSP (model 0 = world).
    pub models: usize,
    /// Brush models skipped because their entity is not player-solid
    /// (`func_lod`, `func_illusionary`, `func_brush` Solidity=Never or
    /// StartDisabled, areaportals/occluders).
    pub models_non_solid: usize,
    /// Brush records in lump 18.
    pub brushes_total: usize,
    /// Brushes assigned to a model via leaf brushes.
    pub brushes_assigned: usize,
    /// Brushes kept as solid collision after the contents filter.
    pub brushes_solid: usize,
    /// Assigned solid brushes dropped as malformed (bad side or
    /// plane range, non-finite/zero plane normal).
    pub brushes_skipped: usize,
    /// Bounding planes stored across all solid brushes.
    pub planes: usize,
    /// Displacement terrain triangles kept for tracing.
    pub terrain_triangles: usize,
    /// Displacement faces dropped as malformed (bad polygon walk,
    /// dispinfo range, or grid tessellation error).
    pub terrain_faces_skipped: usize,
    /// Static-prop triangles added via `add_collision_mesh`.
    pub prop_triangles: usize,
    /// `add_collision_mesh` calls (prop-sourced) that added at
    /// least one triangle.
    pub prop_meshes: usize,
    /// Prop-sourced OBB colliders added via `add_collision_obb`.
    pub prop_obbs: usize,
    /// Prop-sourced convex hulls added via `add_collision_hull`.
    pub prop_hulls: usize,
}

/// Returns a reason when a brush entity must not contribute player collision.
///
/// Source semantics (`src/game/server/modelentities.cpp`, `func_lod.cpp`):
/// `func_lod` adds `FSOLID_NOT_SOLID`; `func_brush` has `Solidity`
/// (`0=Toggle, 1=Never, 2=Always`) and `StartDisabled`; areaportals and
/// occluders are non-solid. Missing `Solidity` means Toggle (solid unless
/// disabled).
/// Whether a brush model's leaf brushes intersect the player-solid contents
/// mask (`MASK_PLAYERSOLID_BRUSHONLY`). Used by the dynamic `func_brush` /
/// brush-door pass so NPC/monster clips (MONSTERCLIP-only) are not promoted
/// to invisible player blockers.
pub fn brush_model_is_player_solid(bsp: &BspFile, model_index: usize) -> bool {
    let Ok(models) = bsp.models() else {
        return false;
    };
    let Some(model) = models.get(model_index) else {
        return false;
    };
    let (Ok(nodes), Ok(leaves), Ok(leaf_brushes), Ok(brushes)) =
        (bsp.nodes(), bsp.leaves(), bsp.leaf_brushes(), bsp.brushes())
    else {
        return false;
    };
    for leaf_index in collect_model_leaves(model.headnode, nodes, leaves.len()) {
        let Some(leaf) = leaves.get(leaf_index) else {
            continue;
        };
        let first = usize::from(leaf.first_leafbrush);
        let count = usize::from(leaf.num_leafbrushes);
        let Some(ids) = first
            .checked_add(count)
            .and_then(|end| leaf_brushes.get(first..end))
        else {
            continue;
        };
        for &brush_index in ids {
            let Some(brush) = brushes.get(usize::from(brush_index)) else {
                continue;
            };
            if brush.contents & MASK_PLAYERSOLID_BRUSHONLY != 0 {
                return true;
            }
        }
    }
    false
}

/// Parse `data` and classify brush model `model_index` for player-solid
/// contents (see [`brush_model_is_player_solid`]). Malformed maps return
/// `false` rather than manufacturing collision.
pub fn brush_model_is_player_solid_from_bytes(data: &[u8], model_index: usize) -> bool {
    BspFile::parse(data)
        .map(|bsp| brush_model_is_player_solid(&bsp, model_index))
        .unwrap_or(false)
}

fn non_solid_entity(entity: &EntityEntry) -> Option<&'static str> {
    let class = entity.classname()?.trim().to_ascii_lowercase();
    if class.starts_with("trigger_") {
        return Some("trigger volume");
    }
    match class.as_str() {
        "func_lod" => Some("FSOLID_NOT_SOLID"),
        "func_illusionary" => Some("illusionary"),
        "func_areaportal" | "func_areaportalwindow" => Some("areaportal"),
        "func_occluder" => Some("occluder"),
        "func_brush" => {
            let solidity = entity.fields.get_i64("Solidity").unwrap_or(0);
            let start_disabled = entity.fields.get_i64("StartDisabled").unwrap_or(0) != 0;
            if solidity == 1 {
                Some("Solidity=Never")
            } else if solidity != 2 && start_disabled {
                Some("StartDisabled")
            } else {
                None
            }
        }
        _ => None,
    }
}

/// normal facing out of the brush, unit length).
#[derive(Debug, Clone, Copy, PartialEq)]
struct BrushPlane {
    normal: Vec3,
    dist: f32,
    bevel: bool,
}

/// A solid brush in world space: convex half-space intersection
/// plus the AABB used for broadphase.
#[derive(Debug, Clone, PartialEq)]
struct SolidBrush {
    planes: Vec<BrushPlane>,
    mins: Vec3,
    maxs: Vec3,
    model_index: u32,
    brush_index: u32,
    #[allow(dead_code)]
    contents: i32,
}

/// `DebugHit::model_index` sentinel for triangle hits (displacement
/// terrain and static props): triangles belong to no brush model, so
/// they report this index and carry the triangle index in
/// `DebugHit::brush_index`, with [`DebugHit::source`] distinguishing
/// terrain from prop triangles.
pub const TERRAIN_MODEL_INDEX: u32 = u32::MAX;

/// XY cell size (Hammer units) of the triangle spatial grid.
pub const GRID_CELL_SIZE: f32 = 128.0;

/// Provenance of a collision triangle (or, for brush hits, a brush).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CollisionSource {
    /// Displacement terrain triangle from the BSP.
    #[default]
    Terrain,
    /// Static-prop collider (OBB, or a triangle from
    /// `add_collision_mesh`); the payload is the prop instance
    /// index in the map's `prps` list.
    Prop(u32),
    /// Analytic brush hit (no triangle involved).
    Brush,
}

/// One world-space collision triangle (displacement terrain or a
/// static-prop mesh face). `normal` is the unit geometric normal
/// oriented to the outward (visible) side; the solid side is
/// `-normal`. For prop meshes the normal comes from the mesh
/// winding as rendered.
#[derive(Debug, Clone, PartialEq)]
struct CollisionTri {
    verts: [Vec3; 3],
    normal: Vec3,
    mins: Vec3,
    maxs: Vec3,
    source: CollisionSource,
    /// Owning brush model for terrain triangles (`0` = worldspawn,
    /// `> 0` = brush entity model `*N`); [`TERRAIN_MODEL_INDEX`] for
    /// prop-sourced triangles (never disabled by model).
    model_index: u32,
}

/// One oriented bounding box collider (a static prop instance):
/// local box `[-half, half]` mapped to world by
/// `world = rotation * local + center`, with `rotation`
/// orthonormal. `planes` are the six world-space face planes
/// (outward normals, `n·x <= dist` inside) so the exact brush
/// clipping sweep applies unchanged; `mins`/`maxs` are the world
/// AABB for broadphase. Convexity means no interior creases.
#[derive(Debug, Clone, PartialEq)]
struct ObbCollider {
    center: Vec3,
    half: Vec3,
    rotation: Mat3,
    /// `rotation.transpose()` (the inverse, rotation orthonormal).
    inv_rotation: Mat3,
    planes: Vec<BrushPlane>,
    mins: Vec3,
    maxs: Vec3,
    source: CollisionSource,
}

impl ObbCollider {
    /// Highest world Z of the box along the vertical line `(x, y)`
    /// (the top of the box there), by intersecting that line with
    /// the box in local space: as world Z varies the local point
    /// moves along `inv_rotation * +Z`, and each local axis gives
    /// a linear Z interval from `|q_i| <= half_i`.
    fn top_at(&self, x: f32, y: f32) -> Option<f32> {
        let origin_local =
            self.inv_rotation * Vec3::new(x - self.center.x, y - self.center.y, -self.center.z);
        let dir_local = self.inv_rotation * Vec3::Z;
        let origin = [origin_local.x, origin_local.y, origin_local.z];
        let dir = [dir_local.x, dir_local.y, dir_local.z];
        let half = [self.half.x, self.half.y, self.half.z];
        let (mut lo, mut hi) = (f32::NEG_INFINITY, f32::INFINITY);
        for i in 0..3 {
            if dir[i].abs() < 1e-12 {
                if origin[i].abs() > half[i] {
                    return None;
                }
                continue;
            }
            let z1 = (-half[i] - origin[i]) / dir[i];
            let z2 = (half[i] - origin[i]) / dir[i];
            lo = lo.max(z1.min(z2));
            hi = hi.min(z1.max(z2));
        }
        (hi.is_finite() && lo <= hi).then_some(hi)
    }
}

/// One convex solid collider (one `.phy` convex ledge of a static
/// prop instance): world-space outward half-space planes `n·x <= dist`,
/// swept with the exact brush clip. Bounds are the world AABB of the
/// hull vertices for grid broadphase.
#[derive(Debug, Clone, PartialEq)]
struct ConvexHullCollider {
    planes: Vec<BrushPlane>,
    mins: Vec3,
    maxs: Vec3,
    source: CollisionSource,
}

impl ConvexHullCollider {
    /// Highest world Z of the convex hull along the vertical line
    /// `(x, y)`: clip the line's Z interval against every half-space.
    /// `None` when the line misses the hull.
    fn top_at(&self, x: f32, y: f32) -> Option<f32> {
        let mut lo = f32::NEG_INFINITY;
        let mut hi = f32::INFINITY;
        for plane in &self.planes {
            let n = plane.normal;
            let rhs = plane.dist - n.x * x - n.y * y;
            if n.z.abs() < 1e-9 {
                if rhs < -0.01 {
                    return None;
                }
                continue;
            }
            let z = rhs / n.z;
            if n.z > 0.0 {
                hi = hi.min(z);
            } else {
                lo = lo.max(z);
            }
        }
        (hi.is_finite() && lo <= hi + 0.01).then_some(hi)
    }
}

/// One brush that a diagnostic sweep touched (used by tests/tools to map an
/// invisible blocker back to its owning entity). For triangle and
/// OBB hits `model_index == TERRAIN_MODEL_INDEX` and `brush_index`
/// is the triangle index (terrain) or OBB index (prop) (see
/// [`TERRAIN_MODEL_INDEX`]); `source` is [`CollisionSource::Terrain`]
/// or `Prop(index)` there and [`CollisionSource::Brush`] for brush hits.
#[derive(Debug, Clone, Copy)]
pub struct DebugHit {
    pub brush_index: u32,
    pub model_index: u32,
    pub fraction: f32,
    pub normal: Vec3,
    pub mins: Vec3,
    pub maxs: Vec3,
    pub source: CollisionSource,
}

/// Uniform XY spatial grid over collision triangles: cell ->
/// triangle indices (ascending; a triangle appears in every cell
/// its XY AABB overlaps). Built once by
/// [`CollisionWorld::finalize`]; `add_collision_mesh` extends a
/// live grid incrementally so it stays valid between finalizes.
#[derive(Debug, Clone, Default)]
struct TriangleGrid {
    cells: HashMap<(i32, i32), Vec<u32>>,
}

fn grid_cell_coord(value: f32) -> i32 {
    (value / GRID_CELL_SIZE).floor() as i32
}

/// Inclusive cell range overlapped by an XY box.
fn grid_cell_range(mins: Vec3, maxs: Vec3) -> ((i32, i32), (i32, i32)) {
    (
        (grid_cell_coord(mins.x), grid_cell_coord(mins.y)),
        (grid_cell_coord(maxs.x), grid_cell_coord(maxs.y)),
    )
}

impl TriangleGrid {
    fn build(tris: &[CollisionTri]) -> Self {
        let mut grid = TriangleGrid::default();
        for (index, tri) in tris.iter().enumerate() {
            grid.insert(index as u32, tri);
        }
        grid
    }

    fn insert(&mut self, index: u32, tri: &CollisionTri) {
        self.insert_box(index, tri.mins, tri.maxs);
    }

    fn insert_box(&mut self, index: u32, mins: Vec3, maxs: Vec3) {
        let ((x0, y0), (x1, y1)) = grid_cell_range(mins, maxs);
        // Triangle AABBs come from finite vertex checks upstream,
        // so cell counts stay sane; saturating i64 math keeps the
        // loop overflow-free even on absurd coordinates.
        let nx = i64::from(x1) - i64::from(x0) + 1;
        let ny = i64::from(y1) - i64::from(y0) + 1;
        if nx <= 0 || ny <= 0 || nx.saturating_mul(ny) > 1_000_000 {
            return;
        }
        for cy in y0..=y1 {
            for cx in x0..=x1 {
                self.cells.entry((cx, cy)).or_default().push(index);
            }
        }
    }

    /// Cell holding an XY point (empty when the grid has no entry).
    fn at(&self, x: f32, y: f32) -> &[u32] {
        self.cells
            .get(&(grid_cell_coord(x), grid_cell_coord(y)))
            .map_or(&[], Vec::as_slice)
    }

    /// Sorted, deduplicated triangle indices in cells overlapped
    /// by the box's XY extent (ascending = insertion order, which
    /// queries rely on for first-covering / tie-break semantics).
    fn candidates(&self, mins: Vec3, maxs: Vec3) -> Vec<u32> {
        let ((x0, y0), (x1, y1)) = grid_cell_range(mins, maxs);
        let mut out: Vec<u32> = Vec::new();
        let nx = i64::from(x1) - i64::from(x0) + 1;
        let ny = i64::from(y1) - i64::from(y0) + 1;
        if nx > 0 && ny > 0 && nx.saturating_mul(ny) <= 16_384 {
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    if let Some(idxs) = self.cells.get(&(cx, cy)) {
                        out.extend_from_slice(idxs);
                    }
                }
            }
        } else {
            // Enormous query box: walk occupied cells instead of
            // the (mostly empty) cell range.
            for (&(cx, cy), idxs) in &self.cells {
                if cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1 {
                    out.extend_from_slice(idxs);
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// Runtime-disabled brush-model flags (one atomic per BSP brush model).
/// Cloning deep-copies the current flags so a cloned collision world keeps
/// independent runtime edits (the original is unaffected by later disables).
#[derive(Debug, Default)]
struct DisabledModelSet {
    flags: Arc<Vec<AtomicBool>>,
}

impl Clone for DisabledModelSet {
    fn clone(&self) -> Self {
        let flags = self
            .flags
            .iter()
            .map(|flag| AtomicBool::new(flag.load(Ordering::Acquire)))
            .collect();
        Self {
            flags: Arc::new(flags),
        }
    }
}

impl DisabledModelSet {
    fn with_models(model_count: usize) -> Self {
        let mut flags = Vec::with_capacity(model_count);
        flags.resize_with(model_count, || AtomicBool::new(false));
        Self {
            flags: Arc::new(flags),
        }
    }

    fn set(&self, model_index: u32, disabled: bool) -> bool {
        if model_index == 0 {
            return false;
        }
        let Ok(index) = usize::try_from(model_index) else {
            return false;
        };
        let Some(flag) = self.flags.get(index) else {
            return false;
        };
        let previous = flag.swap(disabled, Ordering::Release);
        previous != disabled
    }

    fn is_disabled(&self, model_index: u32) -> bool {
        if model_index == 0 {
            return false;
        }
        usize::try_from(model_index)
            .ok()
            .and_then(|index| self.flags.get(index))
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

/// Player-solid collision world built from BSP brushes.
#[derive(Debug, Clone, Default)]
pub struct CollisionWorld {
    brushes: Vec<SolidBrush>,
    /// Displacement terrain triangles first, then prop triangles
    /// (see [`CollisionSource`]); indices into this vec are the
    /// `brush_index` reported for triangle debug hits.
    triangles: Vec<CollisionTri>,
    /// Spatial grid over `triangles`; `None` until `finalize`
    /// (queries then fall back to a linear scan).
    grid: Option<TriangleGrid>,
    /// Static-prop OBB colliders (synthetic/fallback, one per box).
    obbs: Vec<ObbCollider>,
    /// Spatial grid over `obbs` by world AABB; `None` until
    /// `finalize` (queries then fall back to a linear scan).
    obb_grid: Option<TriangleGrid>,
    /// Static-prop convex hull colliders (one per `.phy` convex ledge).
    hulls: Vec<ConvexHullCollider>,
    /// Spatial grid over `hulls` by world AABB; `None` until `finalize`.
    hull_grid: Option<TriangleGrid>,
    /// Runtime-disabled brush models (broken `func_breakable`/`func_breakable_surf`
    /// entity brushes). Queries skip these models' brushes and terrain
    /// triangles; no rebuild or re-finalize is needed.
    disabled_models: DisabledModelSet,
    /// Climbable ladders parsed from map entities (`func_useableladder`,
    /// `func_ladderendpoint` pairs and `func_ladder` brush volumes).
    ladders: Vec<Ladder>,
    stats: CollisionStats,
}

/// Source `AngleMatrix` rotation, shared with geometry building
/// (see `crate::transform` for the convention and its tests).
fn angle_matrix(pitch_deg: f32, yaw_deg: f32, roll_deg: f32) -> Mat3 {
    crate::transform::entity_rotation([pitch_deg, yaw_deg, roll_deg])
}

/// Transform a local plane by `x_world = R·x_local + origin`:
/// the normal rotates, `dist_world = dist_local + n_world·origin`.
fn transform_plane(normal_local: Vec3, dist_local: f32, rot: Mat3, origin: Vec3) -> BrushPlane {
    let normal = rot * normal_local;
    let dist = dist_local + normal.dot(origin);
    BrushPlane {
        normal,
        dist,
        bevel: false,
    }
}

/// AABB (expanded by 0.05u) of the convex polyhedron defined by
/// `planes`, by vertex enumeration: every triple intersection
/// satisfying all half-spaces is a vertex. `fallback` (the owning
/// model's transformed AABB) is used when no vertex is found
/// (degenerate/unbounded brush) so broadphase stays conservative
/// and the analytic test still decides.
fn brush_bounds(planes: &[BrushPlane], fallback: (Vec3, Vec3)) -> (Vec3, Vec3) {
    let mut mins = Vec3::splat(f32::INFINITY);
    let mut maxs = Vec3::splat(f32::NEG_INFINITY);
    let mut found = false;
    for i in 0..planes.len() {
        for j in (i + 1)..planes.len() {
            for k in (j + 1)..planes.len() {
                let (a, b, c) = (planes[i], planes[j], planes[k]);
                let det = a.normal.dot(b.normal.cross(c.normal));
                if det.abs() < 1e-8 {
                    continue;
                }
                let x = (a.dist * b.normal.cross(c.normal)
                    + b.dist * c.normal.cross(a.normal)
                    + c.dist * a.normal.cross(b.normal))
                    / det;
                if !x.is_finite() {
                    continue;
                }
                if planes.iter().all(|p| p.normal.dot(x) <= p.dist + 0.01) {
                    found = true;
                    mins = mins.min(x);
                    maxs = maxs.max(x);
                }
            }
        }
    }
    if !found {
        return fallback;
    }
    let pad = Vec3::splat(0.05);
    (mins - pad, maxs + pad)
}

/// Transformed AABB of a model's local bounds (8 corners through
/// `R·x + origin`); non-finite or inverted input collapses to a
/// world-sized box so it can only over-include in broadphase.
fn transformed_bounds(mins: [f32; 3], maxs: [f32; 3], rot: Mat3, origin: Vec3) -> (Vec3, Vec3) {
    let lo = Vec3::from_array(mins);
    let hi = Vec3::from_array(maxs);
    if !lo.is_finite() || !hi.is_finite() || (lo.cmple(hi).bitmask() != 0b111) {
        return (Vec3::splat(-32768.0), Vec3::splat(32768.0));
    }
    let mut out_min = Vec3::splat(f32::INFINITY);
    let mut out_max = Vec3::splat(f32::NEG_INFINITY);
    for bits in 0..8u32 {
        let corner = Vec3::new(
            if bits & 1 != 0 { hi.x } else { lo.x },
            if bits & 2 != 0 { hi.y } else { lo.y },
            if bits & 4 != 0 { hi.z } else { lo.z },
        );
        let world = rot * corner + origin;
        out_min = out_min.min(world);
        out_max = out_max.max(world);
    }
    (out_min, out_max)
}

/// Leaf indices reachable from a model headnode: `>= 0` node
/// indices, `< 0` leaf `-(child + 1)`. Visited guards make cycles
/// and out-of-range references harmless on malformed files.
fn collect_model_leaves(
    headnode: i32,
    nodes: &[asset_bsp::DNode],
    leaf_count: usize,
) -> Vec<usize> {
    let mut leaves = Vec::new();
    let mut seen_leaf = vec![false; leaf_count];
    let mut seen_node = vec![false; nodes.len()];
    let mut stack = vec![headnode];
    while let Some(idx) = stack.pop() {
        if idx >= 0 {
            let Some(node_index) = usize::try_from(idx).ok().filter(|&i| i < nodes.len()) else {
                continue;
            };
            if seen_node[node_index] {
                continue;
            }
            seen_node[node_index] = true;
            let children = nodes[node_index].children;
            stack.push(children[0]);
            stack.push(children[1]);
        } else {
            let leaf = i64::from(idx)
                .checked_neg()
                .and_then(|n| n.checked_sub(1))
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&l| l < leaf_count);
            if let Some(leaf) = leaf {
                if !seen_leaf[leaf] {
                    seen_leaf[leaf] = true;
                    leaves.push(leaf);
                }
            }
        }
    }
    leaves
}

fn player_solid(contents: i32) -> bool {
    contents & MASK_PLAYERSOLID_BRUSHONLY != 0
}

/// How deeply (Hammer units, minimum over face planes of the
/// hull-expanded start margin) a hull must penetrate an OBB
/// before it counts as startsolid inside it. OBBs approximate
/// irregular prop surfaces: a hull resting on the real surface
/// can sit a few units below the box's top face (empty AABB
/// corners), which must read as standing on the surface — the
/// height clamp then snaps it to the top — not as embedded.
/// Deeper penetration (teleport/spawn inside the volume) is
/// startsolid as usual. Brushes ignore this margin.
const OBB_STARTSOLID_SLOP: f32 = 4.0;

/// Outcome of sweeping one brush.
enum BrushOutcome {
    None,
    Hit {
        fraction: f32,
        normal: Vec3,
    },
    StartSolid {
        allsolid: bool,
        /// Minimum hull-expanded plane margin at `start`
        /// (penetration depth when startsolid; >0 inside).
        margin: f32,
    },
}

/// SDK `DM_ClipBoxToBrush` against one convex polyhedron given
/// by its planes (brush or OBB faces), with the tolerance band
/// treated as "touching, not inside" so a hull resting on a floor
/// and sliding along it is not startsolid.
fn sweep_planes(
    planes: &[BrushPlane],
    hull_mins: Vec3,
    hull_maxs: Vec3,
    point_hull: bool,
    start: Vec3,
    end: Vec3,
) -> BrushOutcome {
    let mut enterfrac = f32::NEG_INFINITY;
    let mut leavefrac = 1.0f32;
    let mut clip_normal = Vec3::ZERO;
    let mut clip_found = false;
    let mut startout = false;
    let mut getout = false;
    let mut min_margin = f32::INFINITY;

    for plane in planes {
        if point_hull && plane.bevel {
            continue;
        }
        let n = plane.normal;
        // Hull corner minimising n·b: mins where n >= 0, maxs else.
        let ofs = Vec3::new(
            if n.x < 0.0 { hull_maxs.x } else { hull_mins.x },
            if n.y < 0.0 { hull_maxs.y } else { hull_mins.y },
            if n.z < 0.0 { hull_maxs.z } else { hull_mins.z },
        );
        let dist = plane.dist - ofs.dot(n);
        let d1 = start.dot(n) - dist;
        let d2 = end.dot(n) - dist;

        if d1 > 0.0 && d2 > 0.0 {
            // Strictly outside this half-space for the whole sweep (SDK uses
            // `> 0`, not `> EPS`): a hull resting on top of a brush must not
            // fall through to that brush's side planes and report a phantom
            // wall at fraction 0.
            return BrushOutcome::None;
        }
        min_margin = min_margin.min(-d1);
        if d1 > -EPS {
            startout = true;
        }
        if d2 > -EPS {
            getout = true;
        }
        if d1 <= EPS && d2 <= EPS {
            // Both ends inside/at this plane. Starting on the plane
            // (within the band, not strictly inside) and moving
            // strictly in is a hit at fraction 0.
            if d1 > d2 && d1 > -EPS && d2 < -EPS && enterfrac < 0.0 {
                enterfrac = 0.0;
                clip_normal = n;
                clip_found = true;
            }
            continue;
        }
        if d1 > d2 {
            // Entering this half-space.
            let f = ((d1 - EPS) / (d1 - d2)).clamp(0.0, 1.0);
            if f > enterfrac {
                enterfrac = f;
                clip_normal = n;
                clip_found = true;
            }
        } else if d2 > d1 {
            // Leaving this half-space.
            let f = ((d1 + EPS) / (d1 - d2)).clamp(0.0, 1.0);
            if f < leavefrac {
                leavefrac = f;
            }
        }
    }

    if !startout {
        return BrushOutcome::StartSolid {
            allsolid: !getout,
            margin: min_margin,
        };
    }
    if clip_found && enterfrac < leavefrac && enterfrac < 1.0 {
        BrushOutcome::Hit {
            fraction: enterfrac.clamp(0.0, 1.0),
            normal: clip_normal,
        }
    } else {
        BrushOutcome::None
    }
}

/// Sweep an axis-aligned `hull` against one dynamic oriented box
/// `(center, half_extents, rotation)` (rotation orthonormal, columns are the
/// box's local axes in world space). Returns `(fraction, normal, startsolid)`
/// or `None` when the sweep does not touch the box. Uses the same convex
/// plane clipper as static OBB prop collision so dynamic doors / movers
/// behave like static geometry.
pub fn sweep_oriented_box(
    hull: Hull,
    start: Vec3,
    end: Vec3,
    center: Vec3,
    half_extents: Vec3,
    rotation: Mat3,
) -> Option<(f32, Vec3, bool)> {
    if !start.is_finite()
        || !end.is_finite()
        || !center.is_finite()
        || !half_extents.is_finite()
        || !rotation.is_finite()
        || half_extents.min_element() <= 0.0
    {
        return None;
    }
    let hull_mins = hull.mins.min(hull.maxs);
    let hull_maxs = hull.mins.max(hull.maxs);
    if !hull_mins.is_finite() || !hull_maxs.is_finite() {
        return None;
    }
    let mut planes = [BrushPlane {
        normal: Vec3::Z,
        dist: 0.0,
        bevel: false,
    }; 6];
    for (slot, (axis, half)) in [
        (Vec3::X, half_extents.x),
        (Vec3::Y, half_extents.y),
        (Vec3::Z, half_extents.z),
    ]
    .into_iter()
    .enumerate()
    {
        let normal = rotation * axis;
        let len = normal.length();
        if !normal.is_finite() || len < 1e-6 {
            return None;
        }
        let normal = normal / len;
        let dist = normal.dot(center);
        planes[slot * 2] = BrushPlane {
            normal,
            dist: dist + half,
            bevel: false,
        };
        planes[slot * 2 + 1] = BrushPlane {
            normal: -normal,
            dist: -dist + half,
            bevel: false,
        };
    }
    let point_hull = hull_mins == Vec3::ZERO && hull_maxs == Vec3::ZERO;
    match sweep_planes(&planes, hull_mins, hull_maxs, point_hull, start, end) {
        BrushOutcome::None => None,
        BrushOutcome::Hit { fraction, normal } => Some((fraction, normal, false)),
        BrushOutcome::StartSolid { .. } => Some((0.0, Vec3::ZERO, true)),
    }
}

/// Hull footprint sample offsets: 3×3 grid over the hull's
/// bottom face (`z = hull_mins.z`). Terrain landing traces cast
/// one ray per sample; 3×3 (16u spacing for the player hull) is
/// far finer than shipped displacement grid cells.
fn footprint_offsets(hull_mins: Vec3, hull_maxs: Vec3) -> [Vec3; 9] {
    let xs = [hull_mins.x, (hull_mins.x + hull_maxs.x) * 0.5, hull_maxs.x];
    let ys = [hull_mins.y, (hull_mins.y + hull_maxs.y) * 0.5, hull_maxs.y];
    let mut offsets = [Vec3::ZERO; 9];
    for (i, x) in xs.iter().enumerate() {
        for (j, y) in ys.iter().enumerate() {
            offsets[i * 3 + j] = Vec3::new(*x, *y, hull_mins.z);
        }
    }
    offsets
}

fn aabb_overlap(a_mins: Vec3, a_maxs: Vec3, b_mins: Vec3, b_maxs: Vec3) -> bool {
    a_mins.x <= b_maxs.x
        && a_maxs.x >= b_mins.x
        && a_mins.y <= b_maxs.y
        && a_maxs.y >= b_mins.y
        && a_mins.z <= b_maxs.z
        && a_maxs.z >= b_mins.z
}

/// Möller–Trumbore ray/triangle (two-sided), returning the ray
/// parameter `t` (origin + t·dir), with a small barycentric
/// tolerance so shared edges hit from either adjacent triangle.
fn ray_triangle(origin: Vec3, dir: Vec3, verts: [Vec3; 3]) -> Option<f32> {
    let edge1 = verts[1] - verts[0];
    let edge2 = verts[2] - verts[0];
    let pvec = dir.cross(edge2);
    let det = edge1.dot(pvec);
    if det.abs() < 1e-12 {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = origin - verts[0];
    let u = tvec.dot(pvec) * inv_det;
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(edge1);
    let v = dir.dot(qvec) * inv_det;
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = edge2.dot(qvec) * inv_det;
    t.is_finite().then_some(t)
}

/// Signed distance from `p` to the triangle plane plus the
/// barycentric coordinates of `p` projected onto the plane
/// (inside iff every component is in `[0, 1]`).
fn plane_signed_and_barycentric(p: Vec3, tri: &CollisionTri) -> (f32, [f32; 3]) {
    let signed = tri.normal.dot(p - tri.verts[0]);
    let proj = p - tri.normal * signed;
    let (a, b, c) = (tri.verts[0], tri.verts[1], tri.verts[2]);
    let v0 = b - a;
    let v1 = c - a;
    let v2 = proj - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-12 {
        return (signed, [-1.0, -1.0, -1.0]);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    (signed, [1.0 - v - w, v, w])
}

/// Triangle vs AABB overlap (13-axis SAT; standard tri-box test).
fn box_triangle_overlap(verts: [Vec3; 3], box_mins: Vec3, box_maxs: Vec3) -> bool {
    let center = (box_mins + box_maxs) * 0.5;
    let half = (box_maxs - box_mins) * 0.5;
    let overlaps_on = |axis: Vec3| -> bool {
        let radius = half.x * axis.x.abs() + half.y * axis.y.abs() + half.z * axis.z.abs();
        let c = center.dot(axis);
        let lo = verts[0]
            .dot(axis)
            .min(verts[1].dot(axis))
            .min(verts[2].dot(axis));
        let hi = verts[0]
            .dot(axis)
            .max(verts[1].dot(axis))
            .max(verts[2].dot(axis));
        hi >= c - radius - 1e-4 && lo <= c + radius + 1e-4
    };
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        if !overlaps_on(axis) {
            return false;
        }
    }
    let normal = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
    if normal.length_squared() > 1e-12 && !overlaps_on(normal) {
        return false;
    }
    let edges = [
        verts[1] - verts[0],
        verts[2] - verts[1],
        verts[0] - verts[2],
    ];
    for edge in edges {
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let test = edge.cross(axis);
            if test.length_squared() > 1e-12 && !overlaps_on(test) {
                return false;
            }
        }
    }
    true
}

/// Sweep one collision triangle (terrain or prop); returns the
/// earliest `(fraction, normal)` hit, normal flipped to oppose
/// `delta`.
///
/// Two complementary tests (terrain solid = half-space behind
/// the outward normal):
/// - **Footprint rays** (the landing case): one Möller–Trumbore
///   ray per hull-bottom sample along `delta`. Only front-side
///   entries count (origin not strictly behind the plane,
///   direction into the solid), so sliding downhill out of a
///   slope is not blocked at the exit point. This is exact for
///   the contact a bottom sample makes, and with 3×3 samples
///   over displacement cells (tens of units across) a hull
///   cannot fall through between samples undetected — the
///   plane test below covers the between-sample peak case.
/// - **Expanded-plane crossing** (side contacts, e.g. a
///   horizontal sweep into a steep slope whose face is above
///   the footprint samples): the segment of the hull reference
///   point crosses the hull-expanded triangle plane; at the
///   exact crossing instant the hull box is tested against the
///   triangle (SAT). Conservatism: contact that begins at a
///   hull edge / triangle edge skew crossing *after* the
///   reference point has crossed the plane is missed here
///   (the footprint rays and the solid brush underneath the
///   displacement cover those in shipped maps), and the
///   reported fraction backs off `EPS` along the plane
///   normal like the brush trace.
fn sweep_triangle(
    tri: &CollisionTri,
    hull_mins: Vec3,
    hull_maxs: Vec3,
    offsets: &[Vec3; 9],
    start: Vec3,
    end: Vec3,
    delta: Vec3,
) -> Option<(f32, Vec3)> {
    let mut best: Option<(f32, Vec3)> = None;
    let consider = |fraction: f32, normal: Vec3, best: &mut Option<(f32, Vec3)>| {
        if fraction < 1.0 && best.is_none_or(|(b, _)| fraction < b) {
            *best = Some((fraction, normal));
        }
    };

    // Method A: footprint rays.
    let dn = delta.dot(tri.normal);
    if dn < 0.0 {
        for offset in offsets {
            let origin = start + *offset;
            let signed0 = tri.normal.dot(origin - tri.verts[0]);
            if signed0 < -EPS {
                continue; // already behind the plane: emergence, not entry
            }
            let Some(t) = ray_triangle(origin, delta, tri.verts) else {
                continue;
            };
            if !(-1e-6..=1.0 + 1e-6).contains(&t) {
                continue;
            }
            let t = t.clamp(0.0, 1.0);
            let fraction = (t - EPS / -dn).clamp(0.0, 1.0);
            consider(fraction, tri.normal, &mut best);
        }
    }

    // Method B: expanded-plane crossing + box/triangle at crossing.
    if dn < 0.0 {
        let n = tri.normal;
        let d = n.dot(tri.verts[0]);
        let ofs = Vec3::new(
            if n.x < 0.0 { hull_maxs.x } else { hull_mins.x },
            if n.y < 0.0 { hull_maxs.y } else { hull_mins.y },
            if n.z < 0.0 { hull_maxs.z } else { hull_mins.z },
        );
        let dist = d - ofs.dot(n);
        let s1 = start.dot(n) - dist;
        let s2 = end.dot(n) - dist;
        if s1 > 0.0 && s2 <= 0.0 && s1 > s2 {
            let denom = s1 - s2;
            let f_exact = s1 / denom;
            let p_exact = start + delta * f_exact;
            if (0.0..=1.0).contains(&f_exact)
                && box_triangle_overlap(tri.verts, p_exact + hull_mins, p_exact + hull_maxs)
            {
                let fraction = ((s1 - EPS) / denom).clamp(0.0, 1.0);
                consider(fraction, tri.normal, &mut best);
            }
        }
    }

    best.map(|(fraction, normal)| {
        let normal = if normal.dot(delta) > 0.0 {
            -normal
        } else {
            normal
        };
        (fraction, normal)
    })
}

/// True iff every hull-bottom footprint sample at `reference` is
/// covered by a *terrain* triangle and strictly below its plane —
/// the hull is fully below the surface (terrain startsolid).
/// The first covering terrain triangle decides per sample
/// (overlapping projected triangles at folds/layered terrain are
/// resolved conservatively: a sample over a surface it is not
/// below defeats startsolid). Prop triangles are excluded: they
/// are thin shells / closed volumes, so being below a deck face
/// is not being inside the prop (a hull standing on terrain
/// beneath a ship must not read as startsolid).
fn terrain_fully_below(
    tris: &[CollisionTri],
    candidates: &[u32],
    offsets: &[Vec3; 9],
    reference: Vec3,
    disabled: &DisabledModelSet,
) -> bool {
    'samples: for offset in offsets {
        let sample = reference + *offset;
        for &index in candidates {
            let Some(tri) = tris.get(index as usize) else {
                continue;
            };
            if tri.source != CollisionSource::Terrain || disabled.is_disabled(tri.model_index) {
                continue;
            }
            // XY containment only: the surface a sample is below
            // can be far above the hull box (e.g. tunneled under
            // a hill), so a 3D box overlap test would miss it.
            if sample.x < tri.mins.x - 1e-4
                || sample.x > tri.maxs.x + 1e-4
                || sample.y < tri.mins.y - 1e-4
                || sample.y > tri.maxs.y + 1e-4
            {
                continue;
            }
            let (signed, bary) = plane_signed_and_barycentric(sample, tri);
            if bary.iter().all(|&b| (-1e-4..=1.0 + 1e-4).contains(&b)) {
                if signed < -EPS {
                    continue 'samples;
                }
                return false;
            }
        }
        return false; // sample not covered by any terrain triangle
    }
    true
}

/// Face polygon walk (collision-local copy of the geometry walk:
/// checked, `None` on any malformed reference).
fn face_polygon(
    face: &DFace,
    vertices: &[asset_bsp::DVertex],
    edges: &[asset_bsp::DEdge],
    surf_edges: &[i32],
) -> Option<Vec<[f32; 3]>> {
    if face.numedges < 0 {
        return None;
    }
    let numedges = face.numedges as usize;
    let firstedge = usize::try_from(face.firstedge).ok()?;
    let end = firstedge.checked_add(numedges)?;
    let range = surf_edges.get(firstedge..end)?;
    let mut polygon = Vec::with_capacity(numedges);
    for &surfedge in range {
        let edge_index = surfedge.checked_abs()? as usize;
        let edge = edges.get(edge_index)?;
        let vertex_index = usize::from(if surfedge >= 0 { edge.v[0] } else { edge.v[1] });
        polygon.push(vertices.get(vertex_index)?.position);
    }
    Some(polygon)
}

/// Build the world-space terrain triangle list from every
/// rendered displacement face (model 0 plus brush-model
/// placements, water-analog models excluded — their surface is
/// water, not walkable terrain), reusing
/// `geometry::displacement_grid` verbatim so collision matches
/// the rendered tessellation exactly (grid, corner rotation,
/// alternating diagonals, REMOVE filtering). Returns the
/// triangles and the count of displacement faces skipped as
/// malformed (one bad face never loses the rest of the terrain).
fn build_terrain_triangles(
    bsp: &BspFile,
    models: &[asset_bsp::DModel],
    entities: &[EntityEntry],
) -> Result<(Vec<CollisionTri>, usize), WorldError> {
    let faces = bsp.faces()?;
    let vertices = bsp.vertices()?;
    let edges = bsp.edges()?;
    let surf_edges = bsp.surf_edges()?;
    let planes = bsp.planes()?;
    let disp_infos = bsp.disp_infos()?;
    let disp_verts = bsp.disp_verts()?;
    let disp_tris = bsp.disp_tris()?;
    let mut skipped = 0usize;
    let mut tris: Vec<CollisionTri> = Vec::new();
    if faces.is_empty() || models.is_empty() {
        return Ok((tris, skipped));
    }

    // (face range, spawn transform, owning brush model) jobs, model 0
    // first — the same emission set as geometry's rendered displacements.
    let mut jobs: Vec<(usize, usize, Option<Mat4>, u32)> = Vec::new();
    let model_range = |model: &asset_bsp::DModel| -> Option<(usize, usize)> {
        let first = usize::try_from(model.firstface).ok()?;
        let count = usize::try_from(model.numfaces).ok()?;
        let end = first.checked_add(count)?;
        (end <= faces.len()).then_some((first, end))
    };
    if let Some((first, end)) = model_range(&models[0]) {
        jobs.push((first, end, None, 0));
    }
    let (placements, _) =
        crate::geometry::brush_placements(entities, models, faces, &HashSet::new());
    for placement in &placements {
        if placement.is_water {
            continue;
        }
        let Some(model) = models.get(placement.model_index) else {
            continue;
        };
        if let Some((first, end)) = model_range(model) {
            jobs.push((
                first,
                end,
                Some(placement.transform),
                placement.model_index as u32,
            ));
        }
    }

    for (first, end, transform, model_index) in jobs {
        for (face_index, face) in faces.iter().enumerate().skip(first).take(end - first) {
            if face.dispinfo < 0 {
                continue;
            }
            let Some(polygon) = face_polygon(face, vertices, edges, surf_edges) else {
                skipped += 1;
                continue;
            };
            let Some(info) = usize::try_from(face.dispinfo)
                .ok()
                .and_then(|i| disp_infos.get(i))
            else {
                skipped += 1;
                continue;
            };
            let Ok(grid) = crate::geometry::displacement_grid(
                face_index, info, &polygon, disp_verts, disp_tris,
            ) else {
                skipped += 1;
                continue;
            };
            // Outward reference normal from the face plane
            // (`side` = face on the negative side of the plane).
            let plane_normal = planes.get(usize::from(face.planenum)).and_then(|p| {
                let n = Vec3::from_array(p.normal);
                let len = n.length();
                (n.is_finite() && len > 1e-6).then(|| {
                    let n = n / len;
                    if face.side != 0 { -n } else { n }
                })
            });
            for tri in &grid.indices {
                let mut verts = [Vec3::ZERO; 3];
                let mut bad = false;
                for (slot, &local_index) in verts.iter_mut().zip(tri.iter()) {
                    let Some(&local) = grid.positions.get(local_index as usize) else {
                        bad = true;
                        break;
                    };
                    let world = match transform {
                        Some(mat) => mat.transform_point3(Vec3::from_array(local)),
                        None => Vec3::from_array(local),
                    };
                    if !world.is_finite() {
                        bad = true;
                        break;
                    }
                    *slot = world;
                }
                if bad {
                    continue;
                }
                let winding = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
                let len = winding.length();
                if len < 1e-9 {
                    continue; // degenerate triangle: no surface to land on
                }
                let mut normal = winding / len;
                if let Some(reference) = plane_normal {
                    if normal.dot(reference) < 0.0 {
                        normal = -normal;
                    }
                }
                let mut mins = verts[0];
                let mut maxs = verts[0];
                for v in &verts[1..] {
                    mins = mins.min(*v);
                    maxs = maxs.max(*v);
                }
                tris.push(CollisionTri {
                    verts,
                    normal,
                    mins,
                    maxs,
                    source: CollisionSource::Terrain,
                    model_index,
                });
            }
        }
    }
    Ok((tris, skipped))
}

impl CollisionWorld {
    /// An empty world: every sweep is clear.
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.brushes.is_empty()
            && self.triangles.is_empty()
            && self.obbs.is_empty()
            && self.hulls.is_empty()
    }

    /// Runtime-disable every collision brush and terrain triangle owned by
    /// BSP brush model `model_index` (`model "*N"` from a brush entity, e.g.
    /// a destroyed `func_breakable`/`func_breakable_surf`). Model 0
    /// (worldspawn) is never disabled. Returns `true` when the model's
    /// disabled flag changed from enabled to disabled. Queries (`sweep`,
    /// `debug_hits`, `terrain_height_at`), `physics_export` and rasterization
    /// read the flag immediately; no world rebuild or grid re-finalize is
    /// required and no per-query allocation is added.
    pub fn disable_brush_model(&self, model_index: u32) -> bool {
        self.disabled_models.set(model_index, true)
    }

    /// Re-enable (or disable) a brush model; returns `true` when the flag
    /// changed. Mostly useful for tests/undo; model 0 is a no-op.
    pub fn set_brush_model_disabled(&self, model_index: u32, disabled: bool) -> bool {
        self.disabled_models.set(model_index, disabled)
    }

    /// Whether brush model `model_index` is currently runtime-disabled.
    pub fn is_brush_model_disabled(&self, model_index: u32) -> bool {
        self.disabled_models.is_disabled(model_index)
    }

    /// Number of solid brushes kept for tracing.
    pub fn brush_count(&self) -> usize {
        self.brushes.len()
    }

    /// Climbable ladders parsed from the map (Source `func_useableladder`,
    /// paired `func_ladderendpoint` entities and `func_ladder` brush volumes).
    pub fn ladders(&self) -> &[Ladder] {
        &self.ladders
    }

    /// Append a ladder to the world (synthetic tests / runtime additions).
    pub fn add_ladder(&mut self, ladder: Ladder) {
        self.ladders.push(ladder);
    }

    /// Number of displacement terrain triangles kept for tracing
    /// (prop triangles excluded; see [`Self::prop_triangle_count`]).
    pub fn terrain_triangle_count(&self) -> usize {
        self.triangles
            .iter()
            .filter(|tri| tri.source == CollisionSource::Terrain)
            .count()
    }

    /// Number of static-prop triangles added via
    /// [`Self::add_collision_mesh`] with a `Prop` source.
    pub fn prop_triangle_count(&self) -> usize {
        self.triangles
            .iter()
            .filter(|tri| matches!(tri.source, CollisionSource::Prop(_)))
            .count()
    }

    /// Total collision triangles (terrain + props).
    pub fn triangle_count(&self) -> usize {
        self.triangles.len()
    }

    /// Number of OBB colliders stored (synthetic/fallback boxes).
    pub fn obb_count(&self) -> usize {
        self.obbs.len()
    }

    /// Number of convex hull colliders stored (one per `.phy` ledge).
    pub fn hull_count(&self) -> usize {
        self.hulls.len()
    }

    /// Number of XY grid cells in the finalized spatial grids
    /// (triangle + OBB + hull; 0 when unfinalized).
    pub fn grid_cell_count(&self) -> usize {
        let tris = self.grid.as_ref().map_or(0, |grid| grid.cells.len());
        let obbs = self.obb_grid.as_ref().map_or(0, |grid| grid.cells.len());
        let hulls = self.hull_grid.as_ref().map_or(0, |grid| grid.cells.len());
        tris + obbs + hulls
    }

    /// Append a world-space triangle mesh (e.g. one static-prop
    /// chunk, already transformed into world space) to the
    /// triangle collision set and return how many triangles were
    /// added. Triangles with out-of-range/non-finite vertices or
    /// degenerate (zero-area) winding are skipped. Normals come
    /// from the winding. When the grid is live it is extended
    /// incrementally; call [`Self::finalize`] to (re)build it
    /// once after all meshes are added.
    pub fn add_collision_mesh(
        &mut self,
        positions: &[[f32; 3]],
        indices: &[u32],
        source: CollisionSource,
    ) -> usize {
        let mut added = 0usize;
        for chunk in indices.chunks_exact(3) {
            let mut verts = [Vec3::ZERO; 3];
            let mut bad = false;
            for (slot, &vertex_index) in verts.iter_mut().zip(chunk.iter()) {
                let Some(&position) = positions.get(vertex_index as usize) else {
                    bad = true;
                    break;
                };
                let vertex = Vec3::from_array(position);
                if !vertex.is_finite() {
                    bad = true;
                    break;
                }
                *slot = vertex;
            }
            if bad {
                continue;
            }
            let winding = (verts[1] - verts[0]).cross(verts[2] - verts[0]);
            let length = winding.length();
            if length < 1e-9 {
                continue; // degenerate triangle: no surface to trace
            }
            let mut mins = verts[0];
            let mut maxs = verts[0];
            for vertex in &verts[1..] {
                mins = mins.min(*vertex);
                maxs = maxs.max(*vertex);
            }
            let tri = CollisionTri {
                verts,
                normal: winding / length,
                mins,
                maxs,
                source,
                model_index: match source {
                    CollisionSource::Terrain => 0,
                    CollisionSource::Prop(_) | CollisionSource::Brush => TERRAIN_MODEL_INDEX,
                },
            };
            let index = self.triangles.len() as u32;
            self.triangles.push(tri);
            if let Some(grid) = &mut self.grid {
                grid.insert(index, &self.triangles[index as usize]);
            }
            added += 1;
        }
        match source {
            CollisionSource::Prop(_) => {
                self.stats.prop_triangles += added;
                if added > 0 {
                    self.stats.prop_meshes += 1;
                }
            }
            CollisionSource::Terrain => {
                self.stats.terrain_triangles += added;
            }
            CollisionSource::Brush => {}
        }
        added
    }

    /// Add one oriented bounding box collider: the local box
    /// `[-half_extents, half_extents]` mapped to world by
    /// `rotation * local + center`. `rotation` must be orthonormal
    /// (e.g. from `entity_angle_matrix`); its transpose is used as
    /// the inverse. Returns false (adding nothing) on non-finite
    /// input, negative half extents, or a degenerate axis.
    /// Sweeps test the box's six world face planes with the brush
    /// clipper (the world-space image of a local-space slab test,
    /// exact for box hulls); `terrain_height_at` intersects the
    /// vertical line in local space. When the OBB grid is live it
    /// is extended incrementally by the box's world AABB.
    pub fn add_collision_obb(
        &mut self,
        center: Vec3,
        half_extents: Vec3,
        rotation: Mat3,
        source: CollisionSource,
    ) -> bool {
        if !center.is_finite() || !half_extents.is_finite() || !rotation.is_finite() {
            return false;
        }
        // Negative half extents are malformed.
        if half_extents.x < 0.0 || half_extents.y < 0.0 || half_extents.z < 0.0 {
            return false;
        }
        let mut planes = Vec::with_capacity(6);
        for (axis, half) in [
            (Vec3::X, half_extents.x),
            (Vec3::Y, half_extents.y),
            (Vec3::Z, half_extents.z),
        ] {
            let normal = rotation * axis;
            if !normal.is_finite() || normal.length_squared() < 1e-12 {
                return false;
            }
            let dist = normal.dot(center);
            planes.push(BrushPlane {
                normal,
                dist: dist + half,
                bevel: false,
            });
            planes.push(BrushPlane {
                normal: -normal,
                dist: -dist + half,
                bevel: false,
            });
        }
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    let corner = center
                        + rotation
                            * Vec3::new(
                                sx * half_extents.x,
                                sy * half_extents.y,
                                sz * half_extents.z,
                            );
                    mins = mins.min(corner);
                    maxs = maxs.max(corner);
                }
            }
        }
        if !mins.is_finite() || !maxs.is_finite() {
            return false;
        }
        let index = self.obbs.len() as u32;
        self.obbs.push(ObbCollider {
            center,
            half: half_extents,
            rotation,
            inv_rotation: rotation.transpose(),
            planes,
            mins,
            maxs,
            source,
        });
        if let Some(grid) = &mut self.obb_grid {
            grid.insert_box(index, mins, maxs);
        }
        if matches!(source, CollisionSource::Prop(_)) {
            self.stats.prop_obbs += 1;
        }
        true
    }

    /// Add one convex hull collider from world-space outward planes
    /// `normal·x <= dist` and world-space hull vertices (for the AABB).
    /// Planes are normalized and deduplicated; the input is rejected
    /// (adding nothing) when non-finite, degenerate (fewer than 4
    /// effective planes, no finite bounds), or otherwise malformed.
    pub fn add_collision_hull(
        &mut self,
        planes: &[([f32; 3], f32)],
        points: &[[f32; 3]],
        source: CollisionSource,
    ) -> bool {
        if points.is_empty() {
            return false;
        }
        let mut mins = Vec3::splat(f32::INFINITY);
        let mut maxs = Vec3::splat(f32::NEG_INFINITY);
        for point in points {
            let p = Vec3::from_array(*point);
            if !p.is_finite() {
                return false;
            }
            mins = mins.min(p);
            maxs = maxs.max(p);
        }
        if !mins.is_finite() || !maxs.is_finite() {
            return false;
        }
        let mut world_planes: Vec<BrushPlane> = Vec::with_capacity(planes.len());
        for &(normal_raw, dist) in planes {
            let raw = Vec3::from_array(normal_raw);
            let len = raw.length();
            if !raw.is_finite() || !dist.is_finite() || len < 1e-6 {
                return false;
            }
            let n = raw / len;
            let d = dist / len;
            if world_planes
                .iter()
                .any(|existing| existing.normal.dot(n) > 0.9995 && (existing.dist - d).abs() < 0.05)
            {
                continue;
            }
            world_planes.push(BrushPlane {
                normal: n,
                dist: d,
                bevel: false,
            });
        }
        if world_planes.len() < 4 {
            return false;
        }
        let pad = Vec3::splat(0.05);
        let index = self.hulls.len() as u32;
        self.hulls.push(ConvexHullCollider {
            planes: world_planes,
            mins: mins - pad,
            maxs: maxs + pad,
            source,
        });
        if let Some(grid) = &mut self.hull_grid {
            grid.insert_box(index, mins - pad, maxs + pad);
        }
        if matches!(source, CollisionSource::Prop(_)) {
            self.stats.prop_hulls += 1;
        }
        true
    }

    /// (Re)build the XY spatial grids over every triangle, OBB and
    /// convex hull currently stored and return the occupied cell count.
    /// `from_bsp` calls this internally; callers appending props
    /// should call it once afterwards so queries inspect only
    /// cells overlapped by the swept hull / query point.
    pub fn finalize(&mut self) -> usize {
        self.grid = Some(TriangleGrid::build(&self.triangles));
        let mut obb_grid = TriangleGrid::default();
        for (index, obb) in self.obbs.iter().enumerate() {
            obb_grid.insert_box(index as u32, obb.mins, obb.maxs);
        }
        self.obb_grid = Some(obb_grid);
        let mut hull_grid = TriangleGrid::default();
        for (index, hull) in self.hulls.iter().enumerate() {
            hull_grid.insert_box(index as u32, hull.mins, hull.maxs);
        }
        self.hull_grid = Some(hull_grid);
        self.grid_cell_count()
    }

    /// Triangle indices to test for a query box: grid candidates
    /// when finalized, otherwise every triangle (linear fallback
    /// for unfinalized, synthetic worlds).
    fn triangle_candidates(&self, mins: Vec3, maxs: Vec3) -> Vec<u32> {
        match &self.grid {
            Some(grid) => grid.candidates(mins, maxs),
            None => (0..self.triangles.len() as u32).collect(),
        }
    }

    /// OBB indices to test for a query box: grid candidates when
    /// finalized, otherwise every OBB (linear fallback).
    fn obb_candidates(&self, mins: Vec3, maxs: Vec3) -> Vec<u32> {
        match &self.obb_grid {
            Some(grid) => grid.candidates(mins, maxs),
            None => (0..self.obbs.len() as u32).collect(),
        }
    }

    /// Convex hull indices to test for a query box: grid candidates when
    /// finalized, otherwise every hull (linear fallback).
    fn hull_candidates(&self, mins: Vec3, maxs: Vec3) -> Vec<u32> {
        match &self.hull_grid {
            Some(grid) => grid.candidates(mins, maxs),
            None => (0..self.hulls.len() as u32).collect(),
        }
    }

    /// Highest walkable surface height at `(x, y)` across *all*
    /// collision geometry (displacement terrain triangles and
    /// prop OBBs — standing on a ship deck or crate top counts):
    /// every triangle whose XY bounding box contains the point
    /// contributes its barycentric height (XY-projected
    /// barycentrics, so vertical-ish triangles with a near-zero XY
    /// determinant are skipped), every OBB whose XY footprint
    /// contains the point contributes its top (vertical line
    /// intersected with the box in local space), and the maximum
    /// wins. `None` when nothing covers the point (or the point
    /// is non-finite).
    pub fn terrain_height_at(&self, x: f32, y: f32) -> Option<f32> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        // Finalized worlds consult only the point's grid cell;
        // unfinalized worlds scan every triangle.
        let owned: Vec<u32>;
        let indices: &[u32] = match &self.grid {
            Some(grid) => grid.at(x, y),
            None => {
                owned = (0..self.triangles.len() as u32).collect();
                &owned
            }
        };
        let mut best: Option<f32> = None;
        for &index in indices {
            let Some(tri) = self.triangles.get(index as usize) else {
                continue;
            };
            if self.disabled_models.is_disabled(tri.model_index) {
                continue;
            }
            if x < tri.mins.x || x > tri.maxs.x || y < tri.mins.y || y > tri.maxs.y {
                continue;
            }
            let [a, b, c] = tri.verts;
            let denom = (b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y);
            if denom.abs() < 1e-9 {
                continue; // (near-)vertical in XY: no heightfield value
            }
            let u = ((x - a.x) * (c.y - a.y) - (c.x - a.x) * (y - a.y)) / denom;
            let v = ((b.x - a.x) * (y - a.y) - (x - a.x) * (b.y - a.y)) / denom;
            let w = 1.0 - u - v;
            const EDGE_TOL: f32 = 1e-4;
            if (-EDGE_TOL..=1.0 + EDGE_TOL).contains(&u)
                && (-EDGE_TOL..=1.0 + EDGE_TOL).contains(&v)
                && (-EDGE_TOL..=1.0 + EDGE_TOL).contains(&w)
            {
                let z = w * a.z + u * b.z + v * c.z;
                if z.is_finite() {
                    best = Some(best.map_or(z, |current| current.max(z)));
                }
            }
        }
        // Prop OBB tops at this XY (point-cell candidates when
        // finalized, every OBB otherwise).
        let owned_obbs: Vec<u32>;
        let obb_indices: &[u32] = match &self.obb_grid {
            Some(grid) => grid.at(x, y),
            None => {
                owned_obbs = (0..self.obbs.len() as u32).collect();
                &owned_obbs
            }
        };
        for &index in obb_indices {
            let Some(obb) = self.obbs.get(index as usize) else {
                continue;
            };
            if let Some(z) = obb.top_at(x, y)
                && z.is_finite()
            {
                best = Some(best.map_or(z, |current| current.max(z)));
            }
        }
        // Prop convex hull tops at this XY (one convex solid per .phy
        // ledge; the vertical line clip is exact for convex solids).
        let owned_hulls: Vec<u32>;
        let hull_indices: &[u32] = match &self.hull_grid {
            Some(grid) => grid.at(x, y),
            None => {
                owned_hulls = (0..self.hulls.len() as u32).collect();
                &owned_hulls
            }
        };
        for &index in hull_indices {
            let Some(hull) = self.hulls.get(index as usize) else {
                continue;
            };
            if let Some(z) = hull.top_at(x, y)
                && z.is_finite()
            {
                best = Some(best.map_or(z, |current| current.max(z)));
            }
        }
        best
    }

    pub fn stats(&self) -> CollisionStats {
        self.stats
    }

    /// Diagnostic: every brush a sweep touches, with its owning model index,
    /// so a reported blocked position can be mapped back to an entity class.
    pub fn debug_hits(&self, hull: Hull, start: Vec3, end: Vec3) -> Vec<DebugHit> {
        let hull_mins = hull.mins.min(hull.maxs);
        let hull_maxs = hull.mins.max(hull.maxs);
        let swept_mins = start.min(end) + hull_mins - Vec3::splat(EPS);
        let swept_maxs = start.max(end) + hull_maxs + Vec3::splat(EPS);
        let point_hull = hull_mins == Vec3::ZERO && hull_maxs == Vec3::ZERO;
        let mut hits = Vec::new();
        for brush in &self.brushes {
            if self.disabled_models.is_disabled(brush.model_index) {
                continue;
            }
            if brush.maxs.x < swept_mins.x
                || brush.mins.x > swept_maxs.x
                || brush.maxs.y < swept_mins.y
                || brush.mins.y > swept_maxs.y
                || brush.maxs.z < swept_mins.z
                || brush.mins.z > swept_maxs.z
            {
                continue;
            }
            match sweep_planes(&brush.planes, hull_mins, hull_maxs, point_hull, start, end) {
                BrushOutcome::None => {}
                BrushOutcome::StartSolid { .. } => hits.push(DebugHit {
                    brush_index: brush.brush_index,
                    model_index: brush.model_index,
                    fraction: 0.0,
                    normal: Vec3::ZERO,
                    mins: brush.mins,
                    maxs: brush.maxs,
                    source: CollisionSource::Brush,
                }),
                BrushOutcome::Hit { fraction, normal } => hits.push(DebugHit {
                    brush_index: brush.brush_index,
                    model_index: brush.model_index,
                    fraction,
                    normal,
                    mins: brush.mins,
                    maxs: brush.maxs,
                    source: CollisionSource::Brush,
                }),
            }
        }
        // Triangle hits after the brush hits, in triangle order,
        // sentinel-tagged (see TERRAIN_MODEL_INDEX). Candidates
        // come from the swept box's grid cells (its XY extent
        // contains the start footprint, so startsolid-covering
        // triangles are included too).
        if !self.triangles.is_empty() {
            let offsets = footprint_offsets(hull_mins, hull_maxs);
            let delta = end - start;
            let candidates = self.triangle_candidates(swept_mins, swept_maxs);
            let terrain_start_solid = terrain_fully_below(
                &self.triangles,
                &candidates,
                &offsets,
                start,
                &self.disabled_models,
            );
            for &u32_index in &candidates {
                let Some(tri) = self.triangles.get(u32_index as usize) else {
                    continue;
                };
                if self.disabled_models.is_disabled(tri.model_index) {
                    continue;
                }
                // Broadphase: swept-hull AABB, plus (for the
                // startsolid attribution below) triangles whose
                // XY extent covers the start footprint — the
                // surface burying the hull can lie above the box.
                let footprint_mins = start + hull_mins;
                let footprint_maxs = start + hull_maxs;
                let xy_covers_footprint = tri.mins.x <= footprint_maxs.x
                    && tri.maxs.x >= footprint_mins.x
                    && tri.mins.y <= footprint_maxs.y
                    && tri.maxs.y >= footprint_mins.y;
                if !aabb_overlap(tri.mins, tri.maxs, swept_mins, swept_maxs)
                    && !(terrain_start_solid && xy_covers_footprint)
                {
                    continue;
                }
                let mut entry: Option<(f32, Vec3)> =
                    sweep_triangle(tri, hull_mins, hull_maxs, &offsets, start, end, delta);
                if entry.is_none() && terrain_start_solid && tri.source == CollisionSource::Terrain
                {
                    // Attribute startsolid only to terrain triangles that
                    // actually cover a strictly-below sample.
                    let covers_below = offsets.iter().any(|offset| {
                        let sample = start + *offset;
                        let (signed, bary) = plane_signed_and_barycentric(sample, tri);
                        signed < -EPS && bary.iter().all(|&b| (-1e-4..=1.0 + 1e-4).contains(&b))
                    });
                    if covers_below {
                        entry = Some((0.0, Vec3::ZERO));
                    }
                }
                if let Some((fraction, normal)) = entry {
                    hits.push(DebugHit {
                        brush_index: u32_index,
                        model_index: TERRAIN_MODEL_INDEX,
                        fraction,
                        normal,
                        mins: tri.mins,
                        maxs: tri.maxs,
                        source: tri.source,
                    });
                }
            }
        }
        // OBB hits after the brush and triangle hits, in OBB
        // order, sentinel-tagged like triangles (source carries
        // the prop index; `brush_index` is the OBB index).
        if !self.obbs.is_empty() {
            for index in self.obb_candidates(swept_mins, swept_maxs) {
                let Some(obb) = self.obbs.get(index as usize) else {
                    continue;
                };
                if !aabb_overlap(obb.mins, obb.maxs, swept_mins, swept_maxs) {
                    continue;
                }
                match sweep_planes(&obb.planes, hull_mins, hull_maxs, point_hull, start, end) {
                    BrushOutcome::None => {}
                    // Shallow OBB penetration is surface slop, not
                    // embedded (matches `sweep`).
                    BrushOutcome::StartSolid { margin, .. } if margin <= OBB_STARTSOLID_SLOP => {}
                    BrushOutcome::StartSolid { .. } => hits.push(DebugHit {
                        brush_index: index,
                        model_index: TERRAIN_MODEL_INDEX,
                        fraction: 0.0,
                        normal: Vec3::ZERO,
                        mins: obb.mins,
                        maxs: obb.maxs,
                        source: obb.source,
                    }),
                    BrushOutcome::Hit { fraction, normal } => hits.push(DebugHit {
                        brush_index: index,
                        model_index: TERRAIN_MODEL_INDEX,
                        fraction,
                        normal,
                        mins: obb.mins,
                        maxs: obb.maxs,
                        source: obb.source,
                    }),
                }
            }
        }
        // Convex hull hits after OBB hits, in hull order, sentinel-tagged
        // like OBBs (`brush_index` is the hull index).
        if !self.hulls.is_empty() {
            for index in self.hull_candidates(swept_mins, swept_maxs) {
                let Some(hull) = self.hulls.get(index as usize) else {
                    continue;
                };
                if !aabb_overlap(hull.mins, hull.maxs, swept_mins, swept_maxs) {
                    continue;
                }
                match sweep_planes(&hull.planes, hull_mins, hull_maxs, point_hull, start, end) {
                    BrushOutcome::None => {}
                    BrushOutcome::StartSolid { .. } => hits.push(DebugHit {
                        brush_index: index,
                        model_index: TERRAIN_MODEL_INDEX,
                        fraction: 0.0,
                        normal: Vec3::ZERO,
                        mins: hull.mins,
                        maxs: hull.maxs,
                        source: hull.source,
                    }),
                    BrushOutcome::Hit { fraction, normal } => hits.push(DebugHit {
                        brush_index: index,
                        model_index: TERRAIN_MODEL_INDEX,
                        fraction,
                        normal,
                        mins: hull.mins,
                        maxs: hull.maxs,
                        source: hull.source,
                    }),
                }
            }
        }
        hits
    }

    /// Build from parsed BSP lumps (see module docs for the
    /// assignment and transform rules). Malformed lump lengths
    /// propagate as [`WorldError::Bsp`]; an entity lump that fails
    /// to parse loses brush-model transforms (models 1..n fall
    /// back to identity at the origin) rather than failing model 0.
    pub fn from_bsp(bsp: &BspFile) -> Result<Self, WorldError> {
        Self::from_bsp_excluding(bsp, &HashSet::new())
    }

    /// Build from a BSP while excluding the brush models of dynamically
    /// simulated entities (see [`crate::dynamic::dynamic_brush_model_indices`]):
    /// their brushes are omitted from static collision because the runtime
    /// collides/render them from live transforms instead.
    pub fn from_bsp_excluding(
        bsp: &BspFile,
        skip_models: &HashSet<usize>,
    ) -> Result<Self, WorldError> {
        let planes = bsp.planes()?;
        let nodes = bsp.nodes()?;
        let leaves = bsp.leaves()?;
        let leaf_brushes = bsp.leaf_brushes()?;
        let brushes = bsp.brushes()?;
        let brush_sides = bsp.brush_sides()?;
        let models = bsp.models()?;
        let entities = bsp.entities().unwrap_or_default();

        let mut stats = CollisionStats {
            models: models.len(),
            brushes_total: brushes.len(),
            ..CollisionStats::default()
        };
        let ladders = crate::ladder::parse_ladders(&entities, models);
        if models.is_empty() {
            return Ok(Self {
                brushes: Vec::new(),
                triangles: Vec::new(),
                grid: None,
                obbs: Vec::new(),
                obb_grid: None,
                hulls: Vec::new(),
                hull_grid: None,
                disabled_models: DisabledModelSet::default(),
                ladders,
                stats,
            });
        }

        // model index -> (rotation, origin) from the owning entity.
        let mut transforms: HashMap<i32, (Mat3, Vec3)> = HashMap::new();
        // Model indices whose entity is not player-solid at spawn.
        let mut non_solid_models: HashSet<i32> = HashSet::new();
        for entity in &entities {
            let Some(model_str) = entity.get_str("model") else {
                continue;
            };
            let Some(index_str) = model_str.trim().strip_prefix('*') else {
                continue;
            };
            let Ok(index) = index_str.trim().parse::<i32>() else {
                continue;
            };
            if index <= 0 {
                continue;
            }
            if let Some(reason) = non_solid_entity(entity) {
                let _ = reason;
                stats.models_non_solid += 1;
                non_solid_models.insert(index);
                continue;
            }
            if transforms.contains_key(&index) {
                continue;
            }
            let origin = entity.origin().map(Vec3::from_array).unwrap_or(Vec3::ZERO);
            let angles = entity.angles().unwrap_or([0.0, 0.0, 0.0]);
            let rot = angle_matrix(angles[0], angles[1], angles[2]);
            transforms.insert(index, (rot, origin));
        }

        let mut assigned = vec![false; brushes.len()];
        let mut solid: Vec<SolidBrush> = Vec::new();
        // Brushes referenced by non-solid entity models must be excluded even
        // if world (model 0) leaves also list them: LEAFBRUSHES is global, and
        // the assignment below is first-model-wins, so model 0 would otherwise
        // claim trigger/func_lod brushes as world geometry.
        let mut non_solid_brushes: HashSet<usize> = HashSet::new();
        for &model_index in &non_solid_models {
            let Some(model) = models.get(model_index as usize) else {
                continue;
            };
            for leaf_index in collect_model_leaves(model.headnode, nodes, leaves.len()) {
                let leaf = &leaves[leaf_index];
                let first = usize::from(leaf.first_leafbrush);
                let count = usize::from(leaf.num_leafbrushes);
                for k in 0..count {
                    if let Some(&brush) = leaf_brushes.get(first + k) {
                        non_solid_brushes.insert(usize::from(brush));
                    }
                }
            }
        }
        let skip_model_ids: HashSet<i32> = skip_models
            .iter()
            .filter_map(|&index| i32::try_from(index).ok())
            .collect();
        // Skip dynamic brush models entirely (both assignment and
        // collision) so their brushes are not claimed by model 0 either.
        for &model_index in &skip_model_ids {
            let Some(model) = models.get(model_index as usize) else {
                continue;
            };
            for leaf_index in collect_model_leaves(model.headnode, nodes, leaves.len()) {
                let leaf = &leaves[leaf_index];
                let first = usize::from(leaf.first_leafbrush);
                let count = usize::from(leaf.num_leafbrushes);
                for k in 0..count {
                    if let Some(&brush) = leaf_brushes.get(first + k) {
                        non_solid_brushes.insert(usize::from(brush));
                    }
                }
            }
        }
        for (model_index, model) in models.iter().enumerate() {
            if non_solid_models.contains(&(model_index as i32))
                || skip_model_ids.contains(&(model_index as i32))
            {
                continue;
            }
            let (rot, origin) = if model_index == 0 {
                (Mat3::IDENTITY, Vec3::ZERO)
            } else {
                transforms
                    .get(&(model_index as i32))
                    .copied()
                    .unwrap_or((Mat3::IDENTITY, Vec3::ZERO))
            };
            let fallback = transformed_bounds(model.mins, model.maxs, rot, origin);
            let model_leaves = collect_model_leaves(model.headnode, nodes, leaves.len());
            for leaf_index in model_leaves {
                let leaf = &leaves[leaf_index];
                let first = usize::from(leaf.first_leafbrush);
                let Some(end) = first.checked_add(usize::from(leaf.num_leafbrushes)) else {
                    continue;
                };
                let Some(brush_ids) = leaf_brushes.get(first..end) else {
                    continue;
                };
                for &brush_id in brush_ids {
                    let brush_index = usize::from(brush_id);
                    if brush_index >= brushes.len() || assigned[brush_index] {
                        continue;
                    }
                    if non_solid_brushes.contains(&brush_index) {
                        assigned[brush_index] = true;
                        continue;
                    }
                    assigned[brush_index] = true;
                    stats.brushes_assigned += 1;
                    let brush = &brushes[brush_index];
                    if !player_solid(brush.contents) {
                        continue;
                    }
                    let malformed = |stats: &mut CollisionStats| stats.brushes_skipped += 1;
                    let Ok(first_side) = usize::try_from(brush.firstside) else {
                        malformed(&mut stats);
                        continue;
                    };
                    let Ok(num_sides) = usize::try_from(brush.numsides) else {
                        malformed(&mut stats);
                        continue;
                    };
                    let Some(sides) = first_side
                        .checked_add(num_sides)
                        .and_then(|end| brush_sides.get(first_side..end))
                    else {
                        malformed(&mut stats);
                        continue;
                    };
                    if sides.is_empty() {
                        malformed(&mut stats);
                        continue;
                    }
                    let mut brush_planes: Vec<BrushPlane> = Vec::with_capacity(sides.len());
                    let mut bad = false;
                    for side in sides {
                        let Some(plane) = planes.get(usize::from(side.planenum)) else {
                            bad = true;
                            break;
                        };
                        let normal = Vec3::from_array(plane.normal);
                        let length = normal.length();
                        if !normal.is_finite() || !plane.dist.is_finite() || length < 1e-6 {
                            bad = true;
                            break;
                        }
                        let mut transformed =
                            transform_plane(normal / length, plane.dist / length, rot, origin);
                        transformed.bevel = side.is_bevel();
                        brush_planes.push(transformed);
                    }
                    if bad {
                        malformed(&mut stats);
                        continue;
                    }
                    let (mins, maxs) = brush_bounds(&brush_planes, fallback);
                    stats.brushes_solid += 1;
                    stats.planes += brush_planes.len();
                    solid.push(SolidBrush {
                        planes: brush_planes,
                        mins,
                        maxs,
                        model_index: model_index as u32,
                        brush_index: brush_index as u32,
                        contents: brush.contents,
                    });
                }
            }
        }
        // Deterministic sweep order (ties keep the earliest brush).
        solid.sort_by_key(|b| b.brush_index);
        // Displacement terrain triangles (same tessellation as
        // rendering; see build_terrain_triangles).
        let (terrain, terrain_faces_skipped) = build_terrain_triangles(bsp, models, &entities)?;
        stats.terrain_triangles = terrain.len();
        stats.terrain_faces_skipped = terrain_faces_skipped;
        let mut world = Self {
            brushes: solid,
            triangles: terrain,
            grid: None,
            obbs: Vec::new(),
            obb_grid: None,
            hulls: Vec::new(),
            hull_grid: None,
            disabled_models: DisabledModelSet::with_models(models.len()),
            ladders,
            stats,
        };
        // Build the spatial grid once, here, so BSP worlds are
        // query-ready; prop meshes added later extend it and the
        // caller re-finalizes (see `finalize`).
        world.finalize();
        Ok(world)
    }

    /// Build from whole BSP bytes.
    pub fn from_bytes(data: &[u8]) -> Result<Self, WorldError> {
        Self::from_bsp(&BspFile::parse(data)?)
    }

    /// Like [`Self::from_bytes`] but excludes dynamic brush models from
    /// static collision (see [`Self::from_bsp_excluding`]).
    pub fn from_bytes_excluding(
        data: &[u8],
        skip_models: &HashSet<usize>,
    ) -> Result<Self, WorldError> {
        Self::from_bsp_excluding(&BspFile::parse(data)?, skip_models)
    }

    /// Swept-hull trace; see [`CollisionQuery::sweep`]. `start` and
    /// `end` are the points `hull.mins/hull.maxs` are relative to
    /// (feet-origin hulls pass feet positions, centre hulls pass
    /// centres — the expansion handles both).
    pub fn trace_hull(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
        <Self as CollisionQuery>::sweep(self, hull, start, end)
    }

    #[cfg(test)]
    fn from_test_brushes(brushes: Vec<SolidBrush>) -> Self {
        let stats = CollisionStats {
            brushes_total: brushes.len(),
            brushes_assigned: brushes.len(),
            brushes_solid: brushes.len(),
            planes: brushes.iter().map(|b| b.planes.len()).sum(),
            ..CollisionStats::default()
        };
        let model_count = brushes
            .iter()
            .map(|brush| brush.model_index as usize + 1)
            .max()
            .unwrap_or(0)
            .max(1);
        Self {
            brushes,
            triangles: Vec::new(),
            grid: None,
            obbs: Vec::new(),
            obb_grid: None,
            hulls: Vec::new(),
            hull_grid: None,
            disabled_models: DisabledModelSet::with_models(model_count),
            ladders: Vec::new(),
            stats,
        }
    }
}

impl CollisionQuery for CollisionWorld {
    fn terrain_height(&self, x: f32, y: f32) -> Option<f32> {
        self.terrain_height_at(x, y)
    }

    fn ladders(&self) -> &[Ladder] {
        &self.ladders
    }

    fn sweep(&self, hull: Hull, start: Vec3, end: Vec3) -> Trace {
        let hull_mins = hull.mins.min(hull.maxs);
        let hull_maxs = hull.mins.max(hull.maxs);
        if !start.is_finite()
            || !end.is_finite()
            || !hull_mins.is_finite()
            || !hull_maxs.is_finite()
        {
            return Trace {
                end,
                ..Trace::CLEAR
            };
        }
        let swept_mins = start.min(end) + hull_mins - Vec3::splat(EPS);
        let swept_maxs = start.max(end) + hull_maxs + Vec3::splat(EPS);
        let point_hull = hull_mins == Vec3::ZERO && hull_maxs == Vec3::ZERO;

        let mut best_fraction = 1.0f32;
        let mut best_normal = Vec3::ZERO;
        let mut startsolid = false;
        let mut allsolid = false;

        for brush in &self.brushes {
            if self.disabled_models.is_disabled(brush.model_index) {
                continue;
            }
            // AABB broadphase against the swept hull.
            if brush.maxs.x < swept_mins.x
                || brush.mins.x > swept_maxs.x
                || brush.maxs.y < swept_mins.y
                || brush.mins.y > swept_maxs.y
                || brush.maxs.z < swept_mins.z
                || brush.mins.z > swept_maxs.z
            {
                continue;
            }
            match sweep_planes(&brush.planes, hull_mins, hull_maxs, point_hull, start, end) {
                BrushOutcome::None => {}
                BrushOutcome::StartSolid {
                    allsolid: brush_allsolid,
                    ..
                } => {
                    startsolid = true;
                    allsolid |= brush_allsolid;
                    best_fraction = 0.0;
                    best_normal = Vec3::ZERO;
                }
                BrushOutcome::Hit { fraction, normal } => {
                    if !startsolid && fraction < best_fraction {
                        best_fraction = fraction;
                        best_normal = normal;
                    }
                }
            }
        }

        // Triangles (displacement terrain + static props): earliest
        // hit across brushes and triangles wins. Terrain startsolid
        // only when the hull footprint is fully below the terrain
        // surface at `start` (and allsolid when also fully below
        // at `end`); prop triangles never trigger startsolid (see
        // `terrain_fully_below`). Candidates are the swept box's
        // grid cells, whose XY extent contains both footprints.
        if !self.triangles.is_empty() {
            let offsets = footprint_offsets(hull_mins, hull_maxs);
            let delta = end - start;
            let candidates = self.triangle_candidates(swept_mins, swept_maxs);
            if terrain_fully_below(
                &self.triangles,
                &candidates,
                &offsets,
                start,
                &self.disabled_models,
            ) {
                startsolid = true;
                allsolid |= terrain_fully_below(
                    &self.triangles,
                    &candidates,
                    &offsets,
                    end,
                    &self.disabled_models,
                );
                best_fraction = 0.0;
                best_normal = Vec3::ZERO;
            } else if !startsolid {
                for &index in &candidates {
                    let Some(tri) = self.triangles.get(index as usize) else {
                        continue;
                    };
                    if self.disabled_models.is_disabled(tri.model_index) {
                        continue;
                    }
                    if !aabb_overlap(tri.mins, tri.maxs, swept_mins, swept_maxs) {
                        continue;
                    }
                    if let Some((fraction, normal)) =
                        sweep_triangle(tri, hull_mins, hull_maxs, &offsets, start, end, delta)
                        && fraction < best_fraction
                    {
                        best_fraction = fraction;
                        best_normal = normal;
                    }
                }
            }
        }

        // Prop OBBs: convex solids swept with the brush clipper
        // against their six world planes (merged like brushes, so
        // a hull starting inside a prop box is startsolid).
        if !self.obbs.is_empty() {
            for index in self.obb_candidates(swept_mins, swept_maxs) {
                let Some(obb) = self.obbs.get(index as usize) else {
                    continue;
                };
                if !aabb_overlap(obb.mins, obb.maxs, swept_mins, swept_maxs) {
                    continue;
                }
                match sweep_planes(&obb.planes, hull_mins, hull_maxs, point_hull, start, end) {
                    BrushOutcome::None => {}
                    // Shallow penetration (<= slop on the nearest
                    // face, e.g. resting a few units below the
                    // approximated top face) is standing on the
                    // surface, not embedded: ignore this OBB.
                    BrushOutcome::StartSolid { margin, .. } if margin <= OBB_STARTSOLID_SLOP => {}
                    BrushOutcome::StartSolid {
                        allsolid: obb_allsolid,
                        ..
                    } => {
                        startsolid = true;
                        allsolid |= obb_allsolid;
                        best_fraction = 0.0;
                        best_normal = Vec3::ZERO;
                    }
                    BrushOutcome::Hit { fraction, normal } => {
                        if !startsolid && fraction < best_fraction {
                            best_fraction = fraction;
                            best_normal = normal;
                        }
                    }
                }
            }
        }

        // Static-prop convex hulls: exact sweep per convex ledge (one
        // collider per `.phy` convex piece; compound props test each).
        if !self.hulls.is_empty() {
            for index in self.hull_candidates(swept_mins, swept_maxs) {
                let Some(hull) = self.hulls.get(index as usize) else {
                    continue;
                };
                if !aabb_overlap(hull.mins, hull.maxs, swept_mins, swept_maxs) {
                    continue;
                }
                match sweep_planes(&hull.planes, hull_mins, hull_maxs, point_hull, start, end) {
                    BrushOutcome::None => {}
                    BrushOutcome::StartSolid {
                        allsolid: hull_allsolid,
                        ..
                    } => {
                        startsolid = true;
                        allsolid |= hull_allsolid;
                        best_fraction = 0.0;
                        best_normal = Vec3::ZERO;
                    }
                    BrushOutcome::Hit { fraction, normal } => {
                        if !startsolid && fraction < best_fraction {
                            best_fraction = fraction;
                            best_normal = normal;
                        }
                    }
                }
            }
        }

        // Terrain safety net (live fall-through fix): if the
        // traced sweep ends with the hull bottom below the
        // heightfield surface at the end XY while the start was
        // above it, the footprint/plane tests missed the surface
        // (narrow ridge between samples, edge crossing) — clamp
        // to the surface crossing fraction with a +Z normal.
        if !startsolid && end.z < start.z {
            if let Some(height) = self.terrain_height_at(end.x, end.y) {
                let start_bottom = start.z + hull_mins.z;
                let end_bottom = end.z + hull_mins.z;
                let traced_end_z = start.z + (end.z - start.z) * best_fraction;
                let traced_bottom = traced_end_z + hull_mins.z;
                if start_bottom > height && traced_bottom < height && end_bottom < height {
                    let t = (start_bottom - height) / (start_bottom - end_bottom);
                    if t.is_finite() && (0.0..best_fraction).contains(&t) {
                        best_fraction = t;
                        best_normal = Vec3::Z;
                    }
                }
            }
        }

        let endpos = if best_fraction >= 1.0 {
            end
        } else {
            start + (end - start) * best_fraction
        };
        Trace {
            fraction: best_fraction,
            end: endpos,
            normal: best_normal,
            startsolid,
            allsolid: startsolid && allsolid,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::collision::{CollisionQuery, Hull};

    /// Source feet-origin standing hull (PLAYER.md §1).
    fn feet_hull() -> Hull {
        Hull {
            mins: Vec3::new(-16.0, -16.0, 0.0),
            maxs: Vec3::new(16.0, 16.0, 72.0),
        }
    }

    fn axis_box(mins: Vec3, maxs: Vec3, model_index: u32, brush_index: u32) -> SolidBrush {
        let plane = |normal: Vec3, dist: f32| BrushPlane {
            normal,
            dist,
            bevel: false,
        };
        SolidBrush {
            planes: vec![
                plane(Vec3::new(1.0, 0.0, 0.0), maxs.x),
                plane(Vec3::new(-1.0, 0.0, 0.0), -mins.x),
                plane(Vec3::new(0.0, 1.0, 0.0), maxs.y),
                plane(Vec3::new(0.0, -1.0, 0.0), -mins.y),
                plane(Vec3::new(0.0, 0.0, 1.0), maxs.z),
                plane(Vec3::new(0.0, 0.0, -1.0), -mins.z),
            ],
            mins,
            maxs,
            model_index,
            brush_index,
            contents: 1,
        }
    }

    /// Sealed 128x128x128 room (floor top z = 0, ceiling underside
    /// z = 128) made of 6 brushes.
    fn room_world() -> CollisionWorld {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        CollisionWorld::from_test_brushes(vec![
            axis_box(v(-64.0, -64.0, -16.0), v(64.0, 64.0, 0.0), 0, 0), // floor
            axis_box(v(-64.0, -64.0, 128.0), v(64.0, 64.0, 144.0), 0, 1), // ceiling
            axis_box(v(-80.0, -64.0, 0.0), v(-64.0, 64.0, 128.0), 0, 2), // west
            axis_box(v(64.0, -64.0, 0.0), v(80.0, 64.0, 128.0), 0, 3),  // east
            axis_box(v(-64.0, -80.0, 0.0), v(64.0, -64.0, 128.0), 0, 4), // south
            axis_box(v(-64.0, 64.0, 0.0), v(64.0, 80.0, 128.0), 0, 5),  // north
        ])
    }

    #[test]
    fn angle_matrix_matches_source_convention() {
        let yaw90 = angle_matrix(0.0, 90.0, 0.0);
        assert!(
            (yaw90 * Vec3::X - Vec3::Y).length() < 1e-6,
            "yaw 90 maps +X to +Y"
        );
        assert!(
            (yaw90 * Vec3::Y + Vec3::X).length() < 1e-6,
            "yaw 90 maps +Y to -X"
        );
        assert!((yaw90 * Vec3::Z - Vec3::Z).length() < 1e-6);
        let pitch_down = angle_matrix(90.0, 0.0, 0.0);
        assert!(
            (pitch_down * Vec3::X + Vec3::Z).length() < 1e-6,
            "pitch +90 looks down: +X maps to -Z"
        );
        let roll90 = angle_matrix(0.0, 0.0, 90.0);
        assert!(
            (roll90 * Vec3::Y - Vec3::Z).length() < 1e-6,
            "roll 90 maps +Y to +Z"
        );
        assert!(
            (roll90 * Vec3::Z + Vec3::Y).length() < 1e-6,
            "roll 90 maps +Z to -Y"
        );
        // Orthonormal for a mixed rotation.
        let mixed = angle_matrix(30.0, 40.0, 50.0);
        assert!((mixed.determinant() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn room_sweep_down_lands_on_floor_feet_and_centre_hulls() {
        let world = room_world();
        // Feet hull: feet at z=50 sweep down 100 to z=-50; feet
        // touch the floor top (z=0) halfway. EPS backoff stops
        // 0.03125 short, so fraction = (50-EPS)/100.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal - Vec3::Z).length() < 1e-6,
            "normal {:?}",
            trace.normal
        );
        assert!(trace.end.z.abs() < 0.05, "end {:?}", trace.end);
        assert!(!trace.startsolid && !trace.allsolid);

        // Centre hull (engine-core PLAYER_STANDING): centre at
        // z=86 is the same physical pose (bottom at z=50).
        let trace = world.sweep(
            Hull::PLAYER_STANDING,
            Vec3::new(0.0, 0.0, 86.0),
            Vec3::new(0.0, 0.0, -14.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal - Vec3::Z).length() < 1e-6,
            "normal {:?}",
            trace.normal
        );
        assert!(trace.end.z - 36.0 < 0.05 && trace.end.z - 36.0 > -0.05);

        // Point hull drops the point itself onto the floor.
        let trace = world.sweep(
            Hull::POINT,
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!((trace.fraction - 0.5).abs() < 0.001);
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
    }

    #[test]
    fn room_sweep_into_wall_open_space_and_startsolid() {
        let world = room_world();
        // Open space: short move inside the room is clear.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(10.0, 0.0, 10.0),
        );
        assert_eq!(trace.fraction, 1.0);
        assert_eq!(trace.normal, Vec3::ZERO);
        assert!(!trace.startsolid && !trace.allsolid);
        assert_eq!(trace.end, Vec3::new(10.0, 0.0, 10.0));

        // Into the east wall: hull east face (feet.x + 16) reaches
        // the wall face (x=64) at feet.x = 48, fraction 48/200.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 10.0),
            Vec3::new(200.0, 0.0, 10.0),
        );
        assert!(
            (trace.fraction - 0.24).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal + Vec3::X).length() < 1e-6,
            "normal {:?}",
            trace.normal
        );
        assert!(!trace.startsolid);

        // Starting embedded in the east wall: startsolid at 0,
        // and allsolid for a zero-length sweep inside it.
        let embedded = world.sweep(
            feet_hull(),
            Vec3::new(70.0, 0.0, 10.0),
            Vec3::new(70.0, 0.0, 10.0),
        );
        assert_eq!(embedded.fraction, 0.0);
        assert!(embedded.startsolid, "inside wall must be startsolid");
        assert!(
            embedded.allsolid,
            "zero-length inside wall must be allsolid"
        );

        // Embedded but exiting the far side: still startsolid at
        // 0, not allsolid.
        let exiting = world.sweep(
            feet_hull(),
            Vec3::new(70.0, 0.0, 10.0),
            Vec3::new(200.0, 0.0, 10.0),
        );
        assert_eq!(exiting.fraction, 0.0);
        assert!(exiting.startsolid);
        assert!(!exiting.allsolid);
    }

    #[test]
    fn ledge_blocks_horizontally_and_lands_from_above() {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        // Floor with a 16-unit ledge/step on its east half.
        let world = CollisionWorld::from_test_brushes(vec![
            axis_box(v(-64.0, -64.0, -16.0), v(64.0, 64.0, 0.0), 0, 0),
            axis_box(v(0.0, -64.0, 0.0), v(64.0, 64.0, 16.0), 0, 1),
        ]);

        // Horizontal sweep at floor level (feet exactly on the
        // floor top) is blocked by the ledge face at x=0: hull
        // east face reaches it at feet.x = -16, fraction 34/100.
        // Resting on the floor must not read as startsolid.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-50.0, 0.0, 0.0),
            Vec3::new(50.0, 0.0, 0.0),
        );
        assert!(!trace.startsolid, "grazing the floor is not startsolid");
        assert!(
            (trace.fraction - 0.34).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal + Vec3::X).length() < 1e-6,
            "normal {:?}",
            trace.normal
        );

        // From above the ledge the same hull lands on its top
        // (z=16): fraction = (100-16)/184.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(32.0, 0.0, 100.0),
            Vec3::new(32.0, 0.0, -84.0),
        );
        assert!(
            (trace.fraction - 84.0 / 184.0).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!((trace.end.z - 16.0).abs() < 0.05, "end {:?}", trace.end);

        // Beside the ledge it lands on the floor instead.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-32.0, 0.0, 100.0),
            Vec3::new(-32.0, 0.0, -100.0),
        );
        assert!((trace.fraction - 0.5).abs() < 0.001);
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!(trace.end.z.abs() < 0.05);
    }

    #[test]
    fn parallel_and_zero_length_sweeps() {
        let world = room_world();
        // Sliding along the floor (feet exactly on its top) is
        // clear, not startsolid.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-40.0, 0.0, 0.0),
            Vec3::new(40.0, 0.0, 0.0),
        );
        assert_eq!(trace.fraction, 1.0, "floor graze must be clear: {trace:?}");
        assert!(!trace.startsolid);

        // Straight down from resting contact hits at fraction ~0
        // with the floor normal (not startsolid).
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -10.0),
        );
        assert!(trace.fraction < 0.01, "fraction {}", trace.fraction);
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!(!trace.startsolid);

        // Empty world never blocks.
        let empty = CollisionWorld::empty();
        let trace = empty.sweep(feet_hull(), Vec3::ZERO, Vec3::new(100.0, 0.0, -100.0));
        assert_eq!(trace.fraction, 1.0);
        assert_eq!(trace.end, Vec3::new(100.0, 0.0, -100.0));
    }

    #[test]
    fn disabling_brush_model_filters_queries_and_export_and_clones_are_independent() {
        let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
        let mut world = CollisionWorld::from_test_brushes(vec![
            axis_box(v(-64.0, -64.0, -16.0), v(64.0, 64.0, 0.0), 0, 0), // floor
            axis_box(v(-8.0, -64.0, 0.0), v(8.0, 64.0, 128.0), 1, 1),   // breakable wall
        ]);
        world.finalize();
        let start = v(-60.0, 0.0, 0.0);
        let end = v(60.0, 0.0, 0.0);
        let blocked = world.sweep(feet_hull(), start, end);
        assert!(
            blocked.fraction < 1.0,
            "wall must block before disable: {blocked:?}"
        );
        assert!(
            world
                .debug_hits(feet_hull(), start, end)
                .iter()
                .any(|hit| hit.model_index == 1 && hit.source == CollisionSource::Brush)
        );
        let export_before = world.physics_export();
        assert!(
            export_before
                .brushes
                .iter()
                .any(|brush| brush.model_index == 1)
        );
        let clone_before_disable = world.clone();

        // Model 0 (worldspawn) can never be disabled; model 1 is idempotent.
        assert!(!world.disable_brush_model(0));
        assert!(world.disable_brush_model(1));
        assert!(world.is_brush_model_disabled(1));
        assert!(!world.disable_brush_model(1), "second disable is a no-op");

        let clear = world.sweep(feet_hull(), start, end);
        assert_eq!(
            clear.fraction, 1.0,
            "disabled wall must not block: {clear:?}"
        );
        assert!(!clear.startsolid && !clear.allsolid);
        assert!(
            world
                .debug_hits(feet_hull(), start, end)
                .iter()
                .all(|hit| hit.model_index != 1),
            "disabled wall must not appear in debug hits"
        );
        let export_after = world.physics_export();
        assert!(
            export_after
                .brushes
                .iter()
                .all(|brush| brush.model_index != 1),
            "disabled brush model must be omitted from physics export"
        );
        assert_eq!(export_after.brushes.len(), export_before.brushes.len() - 1);

        // Clones snapshot the disable state: the pre-disable clone still
        // blocks, and a clone of the disabled world stays passable.
        assert!(clone_before_disable.sweep(feet_hull(), start, end).fraction < 1.0);
        let clone_after_disable = world.clone();
        assert_eq!(
            clone_after_disable.sweep(feet_hull(), start, end).fraction,
            1.0
        );
        // Re-enabling restores collision on the original without touching
        // the disabled clone.
        assert!(world.set_brush_model_disabled(1, false));
        assert!(world.sweep(feet_hull(), start, end).fraction < 1.0);
        assert_eq!(
            clone_after_disable.sweep(feet_hull(), start, end).fraction,
            1.0
        );
    }

    #[test]
    fn disabling_brush_model_filters_terrain_triangles_too() {
        let mut world = CollisionWorld::from_test_brushes(vec![axis_box(
            Vec3::new(-1.0, -1.0, -1.0),
            Vec3::new(1.0, 1.0, 1.0),
            1,
            0,
        )]);
        let ramp = gentle_ramp();
        world.triangles = vec![CollisionTri {
            model_index: 1,
            ..ramp
        }];
        world.finalize();
        assert!(world.terrain_height_at(-32.0, -32.0).is_some());
        assert!(world.disable_brush_model(1));
        assert_eq!(world.terrain_height_at(-32.0, -32.0), None);
        assert!(world.physics_export().triangles.is_empty());
    }

    // ---------- displacement terrain (synthetic) ----------

    fn terrain_tri(a: Vec3, b: Vec3, c: Vec3) -> CollisionTri {
        let normal = (b - a).cross(c - a).normalize();
        CollisionTri {
            verts: [a, b, c],
            normal,
            mins: a.min(b).min(c),
            maxs: a.max(b).max(c),
            source: CollisionSource::Terrain,
            model_index: 0,
        }
    }

    fn terrain_world(tris: Vec<CollisionTri>) -> CollisionWorld {
        let mut world = CollisionWorld::from_test_brushes(vec![]);
        world.stats.terrain_triangles = tris.len();
        world.triangles = tris;
        world
    }

    /// Gentle ramp: plane `z = (x + 128)/2`, outward normal
    /// `(-0.4472, 0, 0.8944)`, triangle region `x+y <= 0` in XY.
    fn gentle_ramp() -> CollisionTri {
        terrain_tri(
            Vec3::new(-128.0, -128.0, 0.0),
            Vec3::new(128.0, -128.0, 128.0),
            Vec3::new(-128.0, 128.0, 0.0),
        )
    }

    const RAMP_NORMAL: [f32; 3] = [-0.447_213_6, 0.0, 0.894_427_2];

    #[test]
    fn terrain_drop_lands_on_ramp() {
        let world = terrain_world(vec![gentle_ramp()]);
        assert_eq!(world.terrain_triangle_count(), 1);
        // Highest footprint sample inside the triangle is the
        // east edge (x=+16, y=-16, on the BC edge) where the ramp
        // is at z=72: drop 200 from feet z=100 lands at ~0.14.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 100.0),
            Vec3::new(0.0, 0.0, -100.0),
        );
        assert!(
            (trace.fraction - 0.14).abs() < 0.002,
            "fraction {}",
            trace.fraction
        );
        let expected = Vec3::from_array(RAMP_NORMAL);
        assert!(
            (trace.normal - expected).length() < 1e-4,
            "normal {:?}",
            trace.normal
        );
        assert!(
            (trace.end.z - 72.0).abs() < 0.25,
            "must land on the ramp at z~=72, end {:?}",
            trace.end
        );
        assert!(!trace.startsolid && !trace.allsolid);

        // Resting exactly on the ramp (east-bottom sample on the
        // plane) is not startsolid.
        let resting = world.sweep(
            feet_hull(),
            Vec3::new(0.0, -16.0, 72.0),
            Vec3::new(0.0, -16.0, 72.0),
        );
        assert_eq!(resting.fraction, 1.0);
        assert!(!resting.startsolid);

        // debug_hits identifies the terrain triangle via the sentinel.
        let hits = world.debug_hits(
            feet_hull(),
            Vec3::new(0.0, 0.0, 100.0),
            Vec3::new(0.0, 0.0, -100.0),
        );
        assert!(
            hits.iter().any(|h| h.model_index == TERRAIN_MODEL_INDEX
                && h.brush_index == 0
                && (h.fraction - trace.fraction).abs() < 1e-4),
            "terrain debug hit missing: {hits:?}"
        );
    }

    #[test]
    fn terrain_slide_along_slope_then_land_again() {
        let world = terrain_world(vec![gentle_ramp()]);
        // East-bottom sample resting on the ramp; sliding
        // horizontally downhill (west) must not block at the
        // exit point and must not sink.
        let slide = world.sweep(
            feet_hull(),
            Vec3::new(0.0, -16.0, 72.0),
            Vec3::new(-100.0, -16.0, 72.0),
        );
        assert_eq!(
            slide.fraction, 1.0,
            "downhill slide must be clear: {slide:?}"
        );
        assert!(!slide.startsolid);
        assert_eq!(slide.end.z, 72.0);

        // From the slid position the hull drops onto the ramp
        // again: highest sample x=-84 sits over z=22.
        let land = world.sweep(
            feet_hull(),
            Vec3::new(-100.0, -16.0, 72.0),
            Vec3::new(-100.0, -16.0, -100.0),
        );
        assert!(
            (land.fraction - 50.0 / 172.0).abs() < 0.002,
            "fraction {}",
            land.fraction
        );
        assert!((land.end.z - 22.0).abs() < 0.25, "end {:?}", land.end);
        let expected = Vec3::from_array(RAMP_NORMAL);
        assert!((land.normal - expected).length() < 1e-4);
    }

    #[test]
    fn terrain_steep_slope_blocks_horizontal_sweep() {
        // Steep ramp: plane `z = 2x`, normal (-0.8944, 0, 0.4472).
        let steep = terrain_tri(
            Vec3::new(-64.0, -128.0, -128.0),
            Vec3::new(64.0, -128.0, 128.0),
            Vec3::new(-64.0, 128.0, -128.0),
        );
        let world = terrain_world(vec![steep]);
        // Hull east-bottom edge (feet.x+16, z=0) meets the slope
        // face at x=0 -> feet.x=-16, fraction 84/200 = 0.42.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-100.0, 0.0, 0.0),
            Vec3::new(100.0, 0.0, 0.0),
        );
        assert!(
            (trace.fraction - 0.42).abs() < 0.002,
            "fraction {}",
            trace.fraction
        );
        let expected = Vec3::new(-0.894_427_2, 0.0, 0.447_213_6);
        assert!(
            (trace.normal - expected).length() < 1e-4,
            "normal {:?}",
            trace.normal
        );
        assert!(!trace.startsolid);
    }

    #[test]
    fn terrain_fully_below_is_startsolid() {
        let world = terrain_world(vec![gentle_ramp()]);
        // Bottom at z=40 is below the ramp everywhere under the
        // footprint (heights 56..72, all samples inside the
        // triangle at y=-64): startsolid, and allsolid while
        // the sweep stays below.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, -64.0, 40.0),
            Vec3::new(0.0, -64.0, 0.0),
        );
        assert_eq!(trace.fraction, 0.0);
        assert!(trace.startsolid, "fully below terrain must be startsolid");
        assert!(trace.allsolid, "still fully below at end must be allsolid");
    }

    #[test]
    fn terrain_beats_underlying_brush_and_vice_versa() {
        // Flat terrain sheet at z=32 over a brush floor (top z=0).
        let sheet = terrain_tri(
            Vec3::new(-128.0, -128.0, 32.0),
            Vec3::new(128.0, -128.0, 32.0),
            Vec3::new(-128.0, 128.0, 32.0),
        );
        let mut world = CollisionWorld::from_test_brushes(vec![axis_box(
            Vec3::new(-128.0, -128.0, -16.0),
            Vec3::new(128.0, 128.0, 0.0),
            0,
            0,
        )]);
        world.triangles = vec![sheet];
        world.stats.terrain_triangles = 1;

        // Over the sheet: terrain wins (z=32, fraction 0.34).
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, -32.0, 100.0),
            Vec3::new(0.0, -32.0, -100.0),
        );
        assert!(
            (trace.fraction - 0.34).abs() < 0.002,
            "terrain fraction {}",
            trace.fraction
        );
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!((trace.end.z - 32.0).abs() < 0.1, "end {:?}", trace.end);

        // Outside the sheet (x+y>0): the brush floor wins (z=0).
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(64.0, 64.0, 100.0),
            Vec3::new(64.0, 64.0, -100.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.002,
            "brush fraction {}",
            trace.fraction
        );
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!(trace.end.z.abs() < 0.1, "end {:?}", trace.end);
    }

    // ---------- static-prop meshes (synthetic) ----------

    /// Axis-aligned box mesh (8 corners, 12 outward-wound triangles)
    /// spanning x/y ±32, z 0..50.
    fn prop_box_mesh() -> (Vec<[f32; 3]>, Vec<u32>) {
        let positions = vec![
            [-32.0, -32.0, 0.0],
            [32.0, -32.0, 0.0],
            [32.0, 32.0, 0.0],
            [-32.0, 32.0, 0.0],
            [-32.0, -32.0, 50.0],
            [32.0, -32.0, 50.0],
            [32.0, 32.0, 50.0],
            [-32.0, 32.0, 50.0],
        ];
        let indices: Vec<u32> = vec![
            4, 5, 6, 4, 6, 7, // top (+Z)
            0, 3, 2, 0, 2, 1, // bottom (-Z)
            0, 1, 5, 0, 5, 4, // south (-Y)
            3, 7, 6, 3, 6, 2, // north (+Y)
            0, 4, 7, 0, 7, 3, // west (-X)
            1, 2, 6, 1, 6, 5, // east (+X)
        ];
        (positions, indices)
    }

    #[test]
    fn prop_mesh_box_lands_height_and_blocks_horizontally() {
        let (positions, indices) = prop_box_mesh();
        let mut world = CollisionWorld::empty();
        let added = world.add_collision_mesh(&positions, &indices, CollisionSource::Prop(7));
        assert_eq!(added, 12);
        assert_eq!(world.prop_triangle_count(), 12);
        assert_eq!(world.terrain_triangle_count(), 0);
        assert_eq!(world.stats().prop_triangles, 12);
        assert_eq!(world.stats().prop_meshes, 1);
        let cells = world.finalize();
        assert!(cells > 0, "grid must have cells");
        // Degenerate/empty meshes add nothing.
        assert_eq!(
            world.add_collision_mesh(&[], &[], CollisionSource::Prop(7)),
            0
        );
        assert_eq!(
            world.add_collision_mesh(&positions, &[0, 0, 0], CollisionSource::Prop(7)),
            0
        );

        // Height: top face at z=50 over the box, nothing outside XY.
        let height = world.terrain_height_at(0.0, 0.0);
        assert!(
            height.is_some_and(|z| (z - 50.0).abs() < 1e-4),
            "box top height: {height:?}"
        );
        assert_eq!(
            world.terrain_height_at(100.0, 100.0),
            None,
            "outside the box XY extent"
        );
        // Trait delegation sees prop heights too.
        assert_eq!(
            <CollisionWorld as CollisionQuery>::terrain_height(&world, 0.0, 0.0),
            height
        );

        // Down sweep lands on the box top (fraction 100/200 = 0.5).
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 150.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.002,
            "down fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal - Vec3::Z).length() < 1e-6,
            "{:?}",
            trace.normal
        );
        assert!((trace.end.z - 50.0).abs() < 0.1, "end {:?}", trace.end);
        assert!(
            !trace.startsolid,
            "above the box is not inside it: {trace:?}"
        );

        // debug_hits tag the top face as a Prop(7) triangle hit.
        let hits = world.debug_hits(
            feet_hull(),
            Vec3::new(0.0, 0.0, 150.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            hits.iter().any(|h| h.model_index == TERRAIN_MODEL_INDEX
                && h.source == CollisionSource::Prop(7)
                && (h.fraction - trace.fraction).abs() < 1e-4),
            "prop debug hit missing: {hits:?}"
        );

        // Horizontal sweep into the west face at mid-height blocks:
        // hull east face (feet.x+16) meets x=-32 at feet.x=-48.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-100.0, 0.0, 25.0),
            Vec3::new(100.0, 0.0, 25.0),
        );
        assert!(
            (trace.fraction - 52.0 / 200.0).abs() < 0.002,
            "side fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal + Vec3::X).length() < 1e-6,
            "{:?}",
            trace.normal
        );
        assert!(!trace.startsolid);

        // Beside the box the same drop is clear (no floor at all).
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(200.0, 0.0, 150.0),
            Vec3::new(200.0, 0.0, -50.0),
        );
        assert_eq!(
            trace.fraction, 1.0,
            "beside the box must be clear: {trace:?}"
        );
    }

    // ---------- prop OBBs (synthetic) ----------

    #[test]
    fn prop_obb_lands_blocks_and_reports_startsolid() {
        let mut world = CollisionWorld::empty();
        // Malformed OBBs are rejected.
        assert!(!world.add_collision_obb(
            Vec3::ZERO,
            Vec3::new(-1.0, 1.0, 1.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(7)
        ));
        assert!(!world.add_collision_obb(
            Vec3::new(f32::NAN, 0.0, 0.0),
            Vec3::ONE,
            Mat3::IDENTITY,
            CollisionSource::Prop(7)
        ));
        assert_eq!(world.obb_count(), 0);

        // Axis-aligned box: x/y ±32, z 0..50 (same box as the
        // triangle-mesh test above, now one convex collider).
        assert!(world.add_collision_obb(
            Vec3::new(0.0, 0.0, 25.0),
            Vec3::new(32.0, 32.0, 25.0),
            Mat3::IDENTITY,
            CollisionSource::Prop(7)
        ));
        assert_eq!(world.obb_count(), 1);
        assert_eq!(world.stats().prop_obbs, 1);
        assert!(world.finalize() > 0, "OBB grid cells");

        let height = world.terrain_height_at(0.0, 0.0);
        assert!(
            height.is_some_and(|z| (z - 50.0).abs() < 1e-4),
            "OBB top height: {height:?}"
        );
        assert_eq!(world.terrain_height_at(100.0, 100.0), None);
        assert_eq!(
            <CollisionWorld as CollisionQuery>::terrain_height(&world, 0.0, 0.0),
            height
        );

        // Down sweep lands on the top face.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 150.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.002,
            "down fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal - Vec3::Z).length() < 1e-6,
            "{:?}",
            trace.normal
        );
        assert!((trace.end.z - 50.0).abs() < 0.1, "end {:?}", trace.end);
        assert!(!trace.startsolid, "{trace:?}");

        // Horizontal sweep blocks on the west face.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-100.0, 0.0, 25.0),
            Vec3::new(100.0, 0.0, 25.0),
        );
        assert!(
            (trace.fraction - 52.0 / 200.0).abs() < 0.002,
            "side fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal + Vec3::X).length() < 1e-6,
            "{:?}",
            trace.normal
        );
        assert!(!trace.startsolid);

        // debug_hits tag the OBB hit (sentinel model, OBB index 0).
        let hits = world.debug_hits(
            feet_hull(),
            Vec3::new(0.0, 0.0, 150.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            hits.iter().any(|h| h.model_index == TERRAIN_MODEL_INDEX
                && h.brush_index == 0
                && h.source == CollisionSource::Prop(7)),
            "OBB debug hit missing: {hits:?}"
        );

        // Inside the box: startsolid (allsolid when trapped).
        let inside = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 25.0),
            Vec3::new(0.0, 0.0, 25.0),
        );
        assert_eq!(inside.fraction, 0.0);
        assert!(
            inside.startsolid && inside.allsolid,
            "inside OBB: {inside:?}"
        );
        let exiting = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 25.0),
            Vec3::new(300.0, 0.0, 25.0),
        );
        assert!(
            exiting.startsolid && !exiting.allsolid,
            "exiting: {exiting:?}"
        );

        // Shallow penetration (feet 3u below the top face, as when
        // standing on a real surface a few units below the
        // approximated OBB top) is surface slop, not embedded:
        // not startsolid, and walking out of the box succeeds.
        let shallow = Vec3::new(0.0, 0.0, 47.0);
        let resting = world.sweep(feet_hull(), shallow, shallow);
        assert!(!resting.startsolid, "shallow OBB penetration: {resting:?}");
        let out = world.sweep(feet_hull(), shallow, shallow + Vec3::X * 200.0);
        assert_eq!(
            out.fraction, 1.0,
            "walk out of shallow penetration: {out:?}"
        );
    }

    #[test]
    fn prop_obb_rotated_45_blocks_at_expected_plane() {
        let mut world = CollisionWorld::empty();
        let rotation = Mat3::from_rotation_z(std::f32::consts::FRAC_PI_4);
        assert!(world.add_collision_obb(
            Vec3::new(0.0, 0.0, 25.0),
            Vec3::new(32.0, 32.0, 25.0),
            rotation,
            CollisionSource::Prop(3)
        ));
        world.finalize();

        // Top stays the horizontal plane z=50 under yaw rotation.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 150.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.002 && (trace.end.z - 50.0).abs() < 0.1,
            "rotated top landing: {trace:?}"
        );
        assert!(
            (trace.normal - Vec3::Z).length() < 1e-6,
            "{:?}",
            trace.normal
        );

        // Height query follows the rotated footprint (diamond with
        // vertices at ±45.25): (40,0) is inside, (32,32) and
        // (50,0) are outside.
        assert_eq!(world.terrain_height_at(0.0, 0.0), Some(50.0));
        assert_eq!(world.terrain_height_at(40.0, 0.0), Some(50.0));
        assert_eq!(world.terrain_height_at(50.0, 0.0), None);
        assert_eq!(world.terrain_height_at(32.0, 32.0), None);

        // +X sweep meets a 45° face: expanded-plane crossing at
        // fraction ~0.3067 (hull corner vs the (-cos45,-sin45)
        // face), normal on that face's normal.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(-200.0, 0.0, 25.0),
            Vec3::new(200.0, 0.0, 25.0),
        );
        assert!(
            (trace.fraction - 0.3067).abs() < 0.002,
            "rotated face fraction {}",
            trace.fraction
        );
        let diag = std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            (trace.normal.x + diag).abs() < 1e-4 && (trace.normal.y.abs() - diag).abs() < 1e-4,
            "rotated face normal {:?}",
            trace.normal
        );
        assert!(!trace.startsolid, "{trace:?}");
    }

    // ---------- synthetic BSP through from_bsp ----------

    fn put_at(buf: &mut [u8], at: usize, bytes: &[u8]) {
        buf[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn box_planes(mins: [f32; 3], maxs: [f32; 3]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut plane = |normal: [f32; 3], dist: f32| {
            for c in normal {
                out.extend_from_slice(&c.to_le_bytes());
            }
            out.extend_from_slice(&dist.to_le_bytes());
            out.extend_from_slice(&0i32.to_le_bytes());
        };
        plane([1.0, 0.0, 0.0], maxs[0]);
        plane([-1.0, 0.0, 0.0], -mins[0]);
        plane([0.0, 1.0, 0.0], maxs[1]);
        plane([0.0, -1.0, 0.0], -mins[1]);
        plane([0.0, 0.0, 1.0], maxs[2]);
        plane([0.0, 0.0, -1.0], -mins[2]);
        out
    }

    /// Minimal BSP: model 0 = floor box brush, model 1 = door box
    /// brush owned by a `func_door` at origin (100,0,0). Headnodes
    /// point straight at leaves (-1 / -2) so no node records are
    /// needed; leaf brushes are [0, 1].
    fn synthetic_bsp() -> Vec<u8> {
        let mut entities: Vec<u8> = b"{\n\"classname\" \"worldspawn\"\n}\n{\n\"classname\" \"func_door\"\n\"model\" \"*1\"\n\"origin\" \"100 0 0\"\n\"angles\" \"0 0 0\"\n}\n".to_vec();
        while entities.len() % 4 != 0 {
            entities.push(b'\n');
        }
        let mut planes = box_planes([-64.0, -64.0, -16.0], [64.0, 64.0, 0.0]);
        planes.extend_from_slice(&box_planes([-8.0, -16.0, -16.0], [8.0, 16.0, 16.0]));
        let mut leafbrushes = Vec::new();
        for id in [0u16, 1] {
            leafbrushes.extend_from_slice(&id.to_le_bytes());
        }
        let mut leaves = Vec::new();
        for first in [0u16, 1] {
            let mut rec = vec![0u8; 32];
            put_at(&mut rec, 24, &first.to_le_bytes()); // firstleafbrush
            put_at(&mut rec, 26, &1u16.to_le_bytes()); // numleafbrushes
            leaves.extend_from_slice(&rec);
        }
        let mut brushes = Vec::new();
        for firstside in [0i32, 6] {
            brushes.extend_from_slice(&firstside.to_le_bytes());
            brushes.extend_from_slice(&6i32.to_le_bytes());
            brushes.extend_from_slice(&1i32.to_le_bytes()); // CONTENTS_SOLID
        }
        let mut sides = Vec::new();
        for planenum in 0..12u16 {
            sides.extend_from_slice(&planenum.to_le_bytes());
            sides.extend_from_slice(&(-1i16).to_le_bytes()); // texinfo
            sides.extend_from_slice(&(-1i16).to_le_bytes()); // dispinfo
            sides.extend_from_slice(&0i16.to_le_bytes()); // bevel
        }
        let model = |mins: [f32; 3], maxs: [f32; 3], headnode: i32| {
            let mut rec = vec![0u8; 48];
            for (i, c) in mins.iter().enumerate() {
                put_at(&mut rec, i * 4, &c.to_le_bytes());
            }
            for (i, c) in maxs.iter().enumerate() {
                put_at(&mut rec, 12 + i * 4, &c.to_le_bytes());
            }
            put_at(&mut rec, 36, &headnode.to_le_bytes());
            rec
        };
        let mut models = model([-64.0, -64.0, -16.0], [64.0, 64.0, 0.0], -1);
        models.extend_from_slice(&model([-8.0, -16.0, -16.0], [8.0, 16.0, 16.0], -2));

        let lumps: Vec<(usize, Vec<u8>)> = vec![
            (asset_bsp::LUMP_ENTITIES, entities),
            (asset_bsp::LUMP_PLANES, planes),
            (asset_bsp::LUMP_LEAVES, leaves),
            (asset_bsp::LUMP_LEAFBRUSHES, leafbrushes),
            (asset_bsp::LUMP_BRUSHES, brushes),
            (asset_bsp::LUMP_BRUSHSIDES, sides),
            (asset_bsp::LUMP_MODELS, models),
        ];
        let total: usize = lumps.iter().map(|(_, b)| b.len()).sum();
        let mut file = vec![0u8; asset_bsp::HEADER_SIZE + total];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let mut off = asset_bsp::HEADER_SIZE;
        for (idx, bytes) in &lumps {
            assert_eq!(off % 4, 0, "lump {idx} offset must stay 4-aligned");
            let base = 8 + idx * 16;
            put_at(&mut file, base, &(off as i32).to_le_bytes());
            put_at(&mut file, base + 4, &(bytes.len() as i32).to_le_bytes());
            if *idx == asset_bsp::LUMP_LEAVES {
                put_at(&mut file, base + 8, &1i32.to_le_bytes()); // leaf v1 (32-byte records)
            }
            put_at(&mut file, off, bytes);
            off += bytes.len();
        }
        file
    }

    #[test]
    fn from_bsp_assigns_models_and_transforms_door() {
        let bytes = synthetic_bsp();
        let world = CollisionWorld::from_bytes(&bytes).expect("synthetic builds");
        let stats = world.stats();
        assert_eq!(stats.models, 2);
        assert_eq!(stats.brushes_total, 2);
        assert_eq!(stats.brushes_assigned, 2);
        assert_eq!(stats.brushes_solid, 2);
        assert_eq!(stats.brushes_skipped, 0);

        // Point sweep into the transformed door: local x=8 face
        // sits at world x=100-8=92 (west face), fraction ~92/200.
        let trace = world.sweep(
            Hull::POINT,
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(200.0, 0.0, 0.0),
        );
        assert!(
            (trace.fraction - 92.0 / 200.0).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!(
            (trace.normal + Vec3::X).length() < 1e-6,
            "normal {:?}",
            trace.normal
        );

        // Feet hull lands on the model-0 floor.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::new(0.0, 0.0, -50.0),
        );
        assert!((trace.fraction - 0.5).abs() < 0.001);
        assert!((trace.normal - Vec3::Z).length() < 1e-6);

        // And on top of the transformed door (top z=16) at x=100.
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(100.0, 0.0, 116.0),
            Vec3::new(100.0, 0.0, -84.0),
        );
        assert!(
            (trace.fraction - 0.5).abs() < 0.001,
            "fraction {}",
            trace.fraction
        );
        assert!((trace.normal - Vec3::Z).length() < 1e-6);
        assert!((trace.end.z - 16.0).abs() < 0.05);
    }

    #[test]
    fn malformed_inputs_error_or_empty_never_panic() {
        let bytes = synthetic_bsp();
        // Truncated file cannot parse.
        assert!(CollisionWorld::from_bytes(&bytes[..100]).is_err());
        assert!(CollisionWorld::from_bytes(&[]).is_err());

        // Brush lump length not a multiple of 12: typed BSP error.
        let mut bad = bytes.clone();
        let base = 8 + asset_bsp::LUMP_BRUSHES * 16;
        bad[base + 4..base + 8].copy_from_slice(&13i32.to_le_bytes());
        match CollisionWorld::from_bytes(&bad) {
            Err(WorldError::Bsp(asset_bsp::BspError::InvalidLumpLength {
                lump: asset_bsp::LUMP_BRUSHES,
                length: 13,
                record_size: 12,
            })) => {}
            other => panic!("expected typed InvalidLumpLength, got {other:?}"),
        }

        // Header-only BSP (all lumps empty): empty world, clear traces.
        let mut empty = vec![0u8; asset_bsp::HEADER_SIZE];
        empty[0..4].copy_from_slice(b"VBSP");
        empty[4..8].copy_from_slice(&20i32.to_le_bytes());
        let world = CollisionWorld::from_bytes(&empty).expect("empty bsp builds empty world");
        assert!(world.is_empty());
        assert_eq!(world.stats().brushes_solid, 0);
        let trace = world.sweep(feet_hull(), Vec3::ZERO, Vec3::new(0.0, 0.0, -100.0));
        assert_eq!(trace.fraction, 1.0);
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
    fn hl2_trainstation_collision() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_trainstation_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read trainstation");
        let bsp = BspFile::parse(&bytes).expect("parse trainstation");
        let models = bsp.models().expect("models").len();
        let brushes_total = bsp.brushes().expect("brushes").len();
        let planes_total = bsp.planes().expect("planes").len();

        let build_start = std::time::Instant::now();
        let world = CollisionWorld::from_bytes(&bytes).expect("collision world builds");
        let build_elapsed = build_start.elapsed();
        let stats = world.stats();
        eprintln!(
            "trainstation collision: build {:?}, models {}, brushes total {} assigned {} solid {} skipped {}, stored planes {} (lump planes {})",
            build_elapsed,
            stats.models,
            stats.brushes_total,
            stats.brushes_assigned,
            stats.brushes_solid,
            stats.brushes_skipped,
            stats.planes,
            planes_total
        );
        assert_eq!(stats.models, models);
        assert_eq!(stats.brushes_total, brushes_total);
        assert!(
            stats.brushes_solid > 1000,
            "solid brushes {}",
            stats.brushes_solid
        );
        // Regression (M7): brush-model terrain exists in
        // trainstation (384 triangles), but it must not change
        // the spawn brush traces: with terrain cleared, the
        // down/forward sweeps below match exactly (asserted
        // after the sweeps).
        eprintln!(
            "trainstation terrain triangles: {} (faces skipped {})",
            stats.terrain_triangles, stats.terrain_faces_skipped
        );

        let entities = bsp.entities().expect("entities");
        let spawn = entities
            .iter()
            .find(|e| e.classname() == Some("info_player_start"))
            .expect("info_player_start present");
        let origin = Vec3::from_array(spawn.origin().expect("spawn origin"));
        let angles = spawn.angles().unwrap_or([0.0, 0.0, 0.0]);
        let hull = feet_hull();

        // Down 200 from spawn feet: must land on a floor.
        let down_end = origin + Vec3::new(0.0, 0.0, -200.0);
        let down = world.sweep(hull, origin, down_end);
        eprintln!(
            "down sweep: fraction {:.4} normal {:?} end {:?} startsolid {} allsolid {}",
            down.fraction, down.normal, down.end, down.startsolid, down.allsolid
        );
        assert!(
            down.fraction < 1.0,
            "down sweep must hit the floor: {down:?}"
        );
        assert!(
            !down.startsolid,
            "spawn must not start inside solid: {down:?}"
        );
        assert!(
            down.normal.z > 0.7,
            "floor normal must point up: {:?}",
            down.normal
        );

        // Forward 512 along spawn yaw: either clear, or a hit
        // with a real surface normal.
        let yaw = angles[1].to_radians();
        let forward = Vec3::new(yaw.cos(), yaw.sin(), 0.0);
        let fwd_end = origin + forward * 512.0;
        let fwd = world.sweep(hull, origin, fwd_end);
        eprintln!(
            "forward sweep (yaw {}): fraction {:.4} normal {:?} end {:?} startsolid {}",
            angles[1], fwd.fraction, fwd.normal, fwd.end, fwd.startsolid
        );
        // M7 regression: clearing terrain must not change these
        // spawn traces (terrain triangles are elsewhere).
        let mut brushes_only = world.clone();
        brushes_only.triangles = Vec::new();
        brushes_only.grid = None;
        let down_brushes_only = brushes_only.sweep(hull, origin, down_end);
        let fwd_brushes_only = brushes_only.sweep(hull, origin, fwd_end);
        assert_eq!(down.fraction, down_brushes_only.fraction);
        assert_eq!(down.normal, down_brushes_only.normal);
        assert_eq!(down.end, down_brushes_only.end);
        assert_eq!(fwd.fraction, fwd_brushes_only.fraction);
        assert_eq!(fwd.normal, fwd_brushes_only.normal);

        assert!(
            (0.0..=1.0).contains(&fwd.fraction),
            "fraction in range: {fwd:?}"
        );
        if fwd.fraction < 1.0 {
            assert!(
                fwd.normal.length() > 0.5,
                "a hit must carry a surface normal: {fwd:?}"
            );
        }

        // Timing: repeat both sweeps; linear candidate scan must
        // stay cheap at trainstation brush counts.
        let reps = 100;
        let sweep_start = std::time::Instant::now();
        for _ in 0..reps {
            let _ = world.sweep(hull, origin, down_end);
            let _ = world.sweep(hull, origin, fwd_end);
        }
        let per_sweep = sweep_start.elapsed() / (2 * reps);
        eprintln!(
            "sweep time: {:?} per sweep over {} solid brushes",
            per_sweep, stats.brushes_solid
        );
    }

    #[test]
    fn terrain_height_at_ramp_overlaps_and_off_mesh() {
        let world = terrain_world(vec![gentle_ramp()]);
        // Ramp plane z = (x + 128) / 2 over the region x + y <= 0.
        let at = world.terrain_height_at(0.0, -64.0);
        assert!(
            at.is_some_and(|z| (z - 64.0).abs() < 1e-4),
            "height at (0,-64): {at:?}"
        );
        let corner = world.terrain_height_at(-128.0, -128.0);
        assert!(
            corner.is_some_and(|z| z.abs() < 1e-4),
            "corner height: {corner:?}"
        );
        assert_eq!(
            world.terrain_height_at(0.0, 64.0),
            None,
            "outside the triangle"
        );
        assert_eq!(
            world.terrain_height_at(1000.0, 1000.0),
            None,
            "off the mesh"
        );
        assert_eq!(
            world.terrain_height_at(f32::NAN, 0.0),
            None,
            "non-finite point"
        );

        // Overlapping surfaces: the highest wins.
        let sheet = terrain_tri(
            Vec3::new(-128.0, -128.0, 80.0),
            Vec3::new(128.0, -128.0, 80.0),
            Vec3::new(-128.0, 128.0, 80.0),
        );
        let layered = terrain_world(vec![gentle_ramp(), sheet]);
        let top = layered.terrain_height_at(0.0, -64.0);
        assert!(
            top.is_some_and(|z| (z - 80.0).abs() < 1e-4),
            "top height: {top:?}"
        );
    }

    #[test]
    fn downward_sweep_safety_net_clamps_tunneled_fall() {
        // Flat terrain patch at z=100 over x in [90,130], y in
        // [-20,20]. A diagonal fall from (0,0,200) to (110,0,-100)
        // passes beside/above the patch: footprint rays descend
        // to z=100 at x≈53 (west of the patch) and the expanded
        // plane crossing box test misses, so the plain trace
        // tunnels to fraction 1. The height safety net must clamp
        // it at the z=100 crossing (t = 100/300) with normal +Z.
        let patch = |a: Vec3, b: Vec3, c: Vec3| terrain_tri(a, b, c);
        let world = terrain_world(vec![
            patch(
                Vec3::new(90.0, -20.0, 100.0),
                Vec3::new(130.0, -20.0, 100.0),
                Vec3::new(130.0, 20.0, 100.0),
            ),
            patch(
                Vec3::new(90.0, -20.0, 100.0),
                Vec3::new(130.0, 20.0, 100.0),
                Vec3::new(90.0, 20.0, 100.0),
            ),
        ]);
        assert_eq!(world.terrain_height_at(110.0, 0.0), Some(100.0));
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(0.0, 0.0, 200.0),
            Vec3::new(110.0, 0.0, -100.0),
        );
        assert!(!trace.startsolid, "fall starts in air: {trace:?}");
        assert!(
            (trace.fraction - 1.0 / 3.0).abs() < 1e-4,
            "safety net must clamp at the surface crossing, fraction {}",
            trace.fraction
        );
        assert!(
            (trace.end.z - 100.0).abs() < 1e-3,
            "clamped end must sit on the surface: {:?}",
            trace.end
        );
        assert_eq!(trace.normal, Vec3::Z, "safety-net normal is +Z");
    }

    /// Live F2 fall-through point: height query must find the
    /// displaced surface (z well above the old 256.03 brush
    /// landing) and a down sweep from z=1200 must end above it.
    #[test]
    fn hl2_coast_terrain_height_at_f2_point() {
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
        let world = CollisionWorld::from_bytes(&bytes).expect("collision world builds");
        let (x, y) = (-9640.69f32, -173.79f32);
        let height = world.terrain_height_at(x, y);
        let trace = world.sweep(
            feet_hull(),
            Vec3::new(x, y, 1200.0),
            Vec3::new(x, y, -400.0),
        );
        eprintln!(
            "coast F2 point ({x}, {y}): terrain_height={height:?} \
             down-sweep fraction={:.4} end={:?} normal={:?} startsolid={}",
            trace.fraction, trace.end, trace.normal, trace.startsolid
        );
        let height = height.expect("terrain must cover the F2 point");
        assert!(height > 256.0, "terrain height {height} must be above 256");
        assert!(trace.fraction < 1.0, "down sweep must land: {trace:?}");
        assert!(!trace.startsolid, "sweep starts in air: {trace:?}");
        assert!(
            trace.end.z > 256.0,
            "sweep end z {} must end above 256 (surface {height})",
            trace.end.z
        );
    }

    /// M7: coast terrain. The player fell through displacement
    /// terrain to the brush underneath (F2 `pos z=256.03,
    /// on_ground=true`); terrain triangles must now catch the
    /// fall at the displaced surface, at spawn and at the
    /// reported position.
    #[test]
    fn hl2_coast_terrain_collision() {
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

        let build_start = std::time::Instant::now();
        let world = CollisionWorld::from_bytes(&bytes).expect("collision world builds");
        let build_elapsed = build_start.elapsed();
        let stats = world.stats();
        eprintln!(
            "coast collision: build {:?}, brushes solid {}, terrain triangles {} (faces skipped {}), terrain skipped {}",
            build_elapsed,
            stats.brushes_solid,
            stats.terrain_triangles,
            stats.terrain_faces_skipped,
            stats.brushes_skipped
        );
        assert!(
            stats.terrain_triangles > 5000,
            "coast terrain triangles {}",
            stats.terrain_triangles
        );
        assert_eq!(stats.terrain_triangles, world.terrain_triangle_count());

        let hull = feet_hull();
        let earliest_terrain = |from: Vec3, to: Vec3| -> Option<f32> {
            world
                .debug_hits(hull, from, to)
                .into_iter()
                .filter(|h| h.model_index == TERRAIN_MODEL_INDEX)
                .map(|h| h.fraction)
                .reduce(f32::min)
        };

        // Spawn: down 512 must land (see evidence note at the
        // assertions below) and must pass terrain within the sweep.
        let entities = bsp.entities().expect("entities");
        let spawn = entities
            .iter()
            .find(|e| e.classname() == Some("info_player_start"))
            .expect("info_player_start present");
        let origin = Vec3::from_array(spawn.origin().expect("spawn origin"));
        let down_end = origin + Vec3::new(0.0, 0.0, -512.0);
        let down = world.sweep(hull, origin, down_end);
        let terrain_frac = earliest_terrain(origin, down_end);
        eprintln!(
            "coast spawn down: fraction {:.4} normal {:?} end {:?} startsolid {}, earliest terrain {:?}",
            down.fraction, down.normal, down.end, down.startsolid, terrain_frac
        );
        assert!(down.fraction < 1.0, "spawn down sweep must hit: {down:?}");
        assert!(
            !down.startsolid,
            "spawn must not start inside solid: {down:?}"
        );
        assert!(
            down.normal.z > 0.5,
            "landing normal must face up: {:?}",
            down.normal
        );
        // Evidence note: at the exact spawn point the first
        // surface is a flat brush platform ~7u below the feet
        // (down fraction ~0.014, z~896), so the earliest hit
        // there is correctly the brush, not terrain; a terrain
        // hit still occurs within the same 512u sweep past the
        // platform edge (fraction ~0.64). The terrain-landing
        // proof is the F2 replay below.
        let terrain_frac = terrain_frac.expect("spawn down sweep must pass terrain");
        assert!(
            terrain_frac < 1.0 && terrain_frac > down.fraction,
            "terrain should be hit below the spawn platform (terrain {terrain_frac}, sweep {})",
            down.fraction
        );
        assert!(
            down.end.z > origin.z - 512.0,
            "end z {} must be above the sweep bottom",
            down.end.z
        );

        // Reported F2 fall-through position. Evidence: the
        // displaced surface over this xy is at z~=544 (face 2686,
        // base plane z=512), far above the old brush landing
        // z=256.03 — the player had fallen *through* it. So:
        // (a) a drop from above the surface (z=900) must land on
        // terrain well before z=256;
        let above = Vec3::new(-7660.50, -7540.41, 900.0);
        let below = Vec3::new(-7660.50, -7540.41, -400.0);
        let trace = world.sweep(hull, above, below);
        let terrain_frac = earliest_terrain(above, below);
        eprintln!(
            "coast F2 fall from above: fraction {:.4} normal {:?} end {:?} startsolid {}, earliest terrain {:?}",
            trace.fraction, trace.normal, trace.end, trace.startsolid, terrain_frac
        );
        assert!(trace.fraction < 1.0, "F2 fall must hit: {trace:?}");
        assert!(!trace.startsolid, "F2 fall start is in air: {trace:?}");
        assert!(
            trace.end.z > 256.03,
            "must land on terrain above the old brush landing z=256.03, got {}",
            trace.end.z
        );
        assert!(trace.normal.z > 0.5, "terrain normal: {:?}", trace.normal);
        let terrain_frac = terrain_frac.expect("F2 fall must hit terrain");
        assert!(
            (terrain_frac - trace.fraction).abs() < 1e-4,
            "earliest hit on F2 fall must be terrain (terrain {terrain_frac}, sweep {})",
            trace.fraction
        );

        // (b) the prescribed teleport point z=400 is already
        // ~144u *below* that surface (underground, mid-fall-
        // through-earth): sweeping down from there must report
        // terrain startsolid at the start (end z=400 > 256.03),
        // not fall through to the brush at 256.
        let start = Vec3::new(-7660.50, -7540.41, 400.0);
        let end = Vec3::new(-7660.50, -7540.41, -400.0);
        let trace = world.sweep(hull, start, end);
        let terrain_frac = earliest_terrain(start, end);
        eprintln!(
            "coast F2 replay at z=400: fraction {:.4} normal {:?} end {:?} startsolid {} allsolid {}, earliest terrain {:?}",
            trace.fraction, trace.normal, trace.end, trace.startsolid, trace.allsolid, terrain_frac
        );
        assert!(
            trace.startsolid && trace.fraction == 0.0,
            "z=400 start is fully below the terrain surface: {trace:?}"
        );
        assert!(
            trace.end.z > 256.03,
            "must not reach the old brush landing z=256.03, got {}",
            trace.end.z
        );
        assert_eq!(
            terrain_frac,
            Some(0.0),
            "terrain startsolid must be reported in debug_hits"
        );

        // Sweep timing over the full terrain list (linear
        // candidate scan; no allocation in `sweep`).
        let reps = 20;
        let sweep_start = std::time::Instant::now();
        for _ in 0..reps {
            let _ = world.sweep(hull, origin, down_end);
            let _ = world.sweep(hull, start, end);
        }
        let per_sweep = sweep_start.elapsed() / (2 * reps);
        eprintln!(
            "coast sweep time: {:?} per sweep over {} terrain triangles + {} solid brushes",
            per_sweep, stats.terrain_triangles, stats.brushes_solid
        );
    }

    /// Regression: a live session got stuck at this exact position (F2
    /// readout) with `on_ground=false` and zero horizontal velocity. The
    /// player was embedded in a brush that world-model leaves had claimed
    /// (a trigger/`func_lod` brush). After entity-solidity filtering, the
    /// standing hull there must be free, and a downward probe must land.
    #[test]
    fn hl2_reported_stuck_position_is_not_embedded() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_trainstation_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read trainstation");
        let world = CollisionWorld::from_bytes(&bytes).expect("collision world builds");
        let hull = feet_hull();
        let stuck = Vec3::new(-4304.03, -820.80, -31.97);

        let zero = world.sweep(hull, stuck, stuck);
        eprintln!("reported stuck pos zero-length sweep: {zero:?}");
        assert!(
            !zero.startsolid,
            "reported stuck position must not be inside solid: {zero:?}"
        );

        let down = world.sweep(hull, stuck, stuck + Vec3::new(0.0, 0.0, -4.0));
        eprintln!("reported stuck pos down sweep: {down:?}");
        assert!(
            down.fraction < 1.0,
            "must find the floor below the reported position: {down:?}"
        );
        assert!(down.normal.z > 0.7, "floor normal: {:?}", down.normal);

        // Slide in the eight horizontal directions: none may start solid.
        for (dx, dy) in [
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (0.7, 0.7),
            (-0.7, 0.7),
            (0.7, -0.7),
            (-0.7, -0.7),
        ] {
            let dir = Vec3::new(dx, dy, 0.0).normalize() * 64.0;
            let t = world.sweep(hull, stuck, stuck + dir);
            assert!(
                !t.startsolid,
                "stuck position must not be embedded when sliding {dx},{dy}: {t:?}"
            );
        }
    }

    #[test]
    fn sweep_oriented_box_handles_rotation_start_solid_and_clear_paths() {
        let point = Hull::POINT;
        // Axis-aligned thin slab: x[-30,30], y[-2,2], z[-50,50].
        let center = Vec3::ZERO;
        let half = Vec3::new(30.0, 2.0, 50.0);
        let hit = sweep_oriented_box(
            point,
            Vec3::new(0.0, -20.0, 0.0),
            Vec3::new(0.0, 20.0, 0.0),
            center,
            half,
            Mat3::IDENTITY,
        )
        .expect("sweep hits the slab");
        assert!(!hit.2, "outside start is not startsolid");
        assert!((hit.0 - 18.0 / 40.0).abs() < 0.05, "hit fraction {}", hit.0);
        assert!(
            hit.1.y < -0.9,
            "hit normal points back at start: {:?}",
            hit.1
        );

        // Starting inside the box reports startsolid.
        let inside = sweep_oriented_box(
            point,
            Vec3::ZERO,
            Vec3::new(20.0, 0.0, 0.0),
            center,
            half,
            Mat3::IDENTITY,
        )
        .expect("inside start");
        assert!(inside.2, "inside start must report startsolid");

        // Rotating 90 degrees around Z swaps the thin axis to world X; the
        // same local box now blocks a sweep along X and leaves Y=10 clear.
        let rotation = Mat3::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let rotated_hit = sweep_oriented_box(
            point,
            Vec3::new(-20.0, 0.0, 0.0),
            Vec3::new(20.0, 0.0, 0.0),
            center,
            half,
            rotation,
        )
        .expect("rotated sweep hits the thin face");
        assert!(
            (rotated_hit.0 - 18.0 / 40.0).abs() < 0.05,
            "rotated hit fraction {}",
            rotated_hit.0
        );
        assert!(
            rotated_hit.1.x < -0.9,
            "rotated normal points back at start: {:?}",
            rotated_hit.1
        );
        assert!(
            sweep_oriented_box(
                point,
                Vec3::new(10.0, 50.0, 0.0),
                Vec3::new(10.0, -50.0, 0.0),
                center,
                half,
                rotation,
            )
            .is_none(),
            "sweep beside the rotated slab is clear"
        );
    }

    /// Diagnostic for the four F2 positions where the user could not walk
    /// forward but could jump over the blocker. Prints the owning entity class
    /// and brush top height for each blocking direction.
    #[test]
    fn hl2_reported_blockers_identify_entity() {
        let Some(maps) = hl2_maps_dir() else {
            eprintln!("skipping: HL2_DIR unset");
            return;
        };
        let path = maps.join("d1_trainstation_01.bsp");
        if !path.exists() {
            eprintln!("skipping: {} not found", path.display());
            return;
        }
        let bytes = std::fs::read(&path).expect("read trainstation");
        let bsp = BspFile::parse(&bytes).expect("parse");
        let world = CollisionWorld::from_bytes(&bytes).expect("collision");
        let mut class_by_model = std::collections::HashMap::new();
        for entity in bsp.entities().unwrap_or_default() {
            if let Some(m) = entity.get_str("model") {
                if let Some(n) = m
                    .trim()
                    .strip_prefix('*')
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    class_by_model.insert(n, entity.classname().unwrap_or("?").to_string());
                }
            }
        }
        let positions = [
            Vec3::new(-4826.03, -1258.94, -31.97),
            Vec3::new(-5008.11, -1039.98, -31.97),
            Vec3::new(-5264.03, -750.66, -31.97),
            Vec3::new(-4880.03, -699.15, -31.97),
            // Mid-air embed while jumping into the fence/wall (F2 report).
            Vec3::new(-4868.97, -790.79, -19.22),
        ];
        let dirs = [
            ("+x", Vec3::X),
            ("-x", Vec3::NEG_X),
            ("+y", Vec3::Y),
            ("-y", Vec3::NEG_Y),
        ];
        for pos in positions {
            for (name, d) in dirs {
                let hits = world.debug_hits(feet_hull(), pos, pos + d * 48.0);
                for h in hits.iter().take(3) {
                    eprintln!(
                        "pos ({:.1},{:.1}) dir {} -> model *{} {} brush {} frac {:.3} top {:.1} (feet {:.1}) normal {:?}",
                        pos.x,
                        pos.y,
                        name,
                        h.model_index,
                        class_by_model
                            .get(&h.model_index)
                            .map(String::as_str)
                            .unwrap_or("?"),
                        h.brush_index,
                        h.fraction,
                        h.maxs.z,
                        pos.z,
                        h.normal
                    );
                    assert!(
                        h.maxs.z > pos.z + 1.0,
                        "phantom floor-level blocker: brush {} top {:.2} at feet {:.2} ({name})",
                        h.brush_index,
                        h.maxs.z,
                        pos.z
                    );
                }
            }
        }
    }
}
