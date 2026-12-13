# WORLD.md — CPU-Side World Subsystem

Status: draft v0.1
Owner: world agent
Last updated: 2026-12-13
Scope: BSP bytes → renderable/queryable world for the renderer, visibility
decisions, and player-hull collision. Phase 1 = map viewer, visual parity.
Targets: Windows / Linux / macOS. No gameplay, NPCs, or physics simulation.

Companion docs (not duplicated here):

- `docs/FORMATS.md` — lump layouts, MDL/VTX/VVD, VMT/VTF, entity-lump syntax.
- `docs/RENDERER.md` — wgpu pipelines, materials/shaders, lightmap sampling,
  tonemapping, water shading, draw submission.

This doc owns everything between parsing and the renderer boundary:
geometry construction, chunking, PVS handling, prop/brush-entity placement,
detail props, overlays, skybox extraction, fog/tonemap *state selection*,
water tagging, loading budgets, threading, and the BSP collision trace.

**Naming note (verified 2026-12-13).** Shipped HL2 20th-anniversary BSPs use the
legacy game-lump 4CCs `prps` (static props) and `prpd` (detail props); later
branches use `sprp`/`dprp` for the same payloads. This doc uses "sprp"/"dprp"
generically and "prps"/"prpd" when reporting shipped-file facts — key off the
4CC, never the name. Normative byte layouts: `FORMATS.md` §6A. On
`d1_trainstation_01.bsp`: `prps` v6 (86 dict entries, 807 leaves, 300 props at a
64-byte stride), `prpd` v4 (0 model dicts, 7 sprite dicts, 1010 props at a
52-byte stride), `tlpd`/`hlpd` empty.

## 0. Module boundaries

```
world/
  mod.rs        World struct, load orchestration, progress state
  loader.rs     mmap/read, header+lump validation, stage scheduling
  entities.rs   KeyValue parse, EntityRecord, brush-model index assignment
  geometry.rs   brush faces (surfedge walk), displacements, face records
  chunks.rs     ChunkId, chunk AABBs, cluster sets, material runs
  visibility.rs BSP point-leaf lookup, PVS bitsets, rebuild + hysteresis
  props.rs      prop_static/dynamic/physics instances, LOD/fade buckets
  detail.rs     detail.vbsp registry, placement, detail sprites
  overlays.rs   doverlay polygon construction
  sky.rs        skyname resolution, 3D-skybox extraction + transform
  envstate.rs   fog / tonemap / color-correction / sun selection per frame
  water.rs      water tagging, underwater test, water-surface list
  collision.rs  clipnode hull expansion, swept-AABB trace
  brushmodels.rs func_* geometry at spawn pose, model→geometry mapping
  stats.rs      WorldStats snapshot, bsp_stats / ent_dump output
  debug.rs      r_drawleaf / vis_show / F3 overlay data supply
```

Dependency direction is one-way, to keep the viewer testable headlessly:

```
FORMATS (pure parse, borrowed slices) ─┐
                                        ├─► world ─► renderer (upload, materials)
assets/VFS (model/texture handles) ─────┘        └─► player controller (trace)
```

- `world` never issues wgpu calls directly. It produces `Chunk`, `PropInstance`,
  `DetailInstance`, `OverlayMesh`, `SkyScene` values and hands them to a
  renderer sink trait (`WorldSink::upload_chunk`, `::set_fog`, …). The renderer
  doc defines the sink; the signatures sketched here are the contract we need.
- `world` never decodes VTF pixels. It resolves material *names* to IDs via the
  renderer's material registry and passes IDs + UVs. Texture residency policy
  (§12) is shared, but the cache itself lives with the renderer.
- Headless tests (geometry counts, PVS, traces) must run without a GPU.

```rust
pub struct World {
    pub header: MapHeaderInfo,          // name, version, lump directory size
    pub models: Vec<BrushModel>,        // 0 = world, 1..n = brush entities
    pub chunks: Vec<Chunk>,             // draw/cull unit, §3.4
    pub props: Vec<PropInstance>,       // §5
    pub details: DetailInstances,       // §6, cat. by detail-material name
    pub overlays: Vec<OverlayMesh>,     // §7
    pub sky: Option<SkyScene>,          // §8
    pub water: WaterInfo,               // §10
    pub faces: Vec<FaceRecord>,         // persistent CPU side table, §3.5
    pub stats: WorldStats,              // §14
    // collision + visibility trees stay resident for the map's lifetime:
    clip: ClipTrees,                    // per-model clipnode arrays
    vis: VisData,                       // decompressed PVS rows
    controllers: EnvControllers,        // fog/tonemap/sun entities, §9
}
```

## 1. Conventions

### 1.1 Units and axes (kept native, converted once)

- 1 Source unit = 1 inch ≈ **0.0254 m**. 12u = 1 ft, 36u ≈ 1 yd ≈ 0.9144 m.
- Player hull (standing): 32×32×**72u** tall, eye at **64u** above feet.
  Crouch hull: 36u tall, eye ≈ 45u [UNVERIFIED eye height for HL2 retail values;
  hull dims are from the SDK hull table].
- Axes: **+Z up, +X forward/east, +Y left/north**, right-handed
  (X × Y = Z). Hammer's top view is X-right/Y-up; the engine stores X-east.
- Angles (entity `angles` key, `sky_camera`, prop orientation): degrees,
  `pitch yaw roll`. Yaw rotates about +Z, pitch about the (post-yaw) Y axis
  (positive pitch = looking down in Source convention), roll about X.
  Composition order for props is `R = Rz(yaw) · Ry(pitch) · Rx(roll)`
  [UNVERIFIED whether VBSP/entity placement uses exactly this order in all
  tools; verify against a prop with non-zero pitch+roll in `d1_trainstation_01`].

**Decision: keep Source space natively everywhere in `world`.** Convert only
when building the camera view matrix at the wgpu boundary.

Justification:

1. All source data (planes, nodes, clipnodes, texinfo axes, lightmap texel
   coordinates, overlay axes) is defined in this basis. A global axis swap
   would touch every formula in §§3–11 and invite a handedness bug in exactly
   one place (usually the trace, which never gets screenshot-tested).
2. PVS/cluster identity, leaf lookup, and collision are frame-free; converting
   them buys nothing.
3. The conversion surface is tiny and testable: one matrix, built from camera
   yaw/pitch/roll, with a golden-image test (§15 step 1).

wgpu clip space is right-handed view looking down **−Z**, X-right, Y-up,
depth 0..1. The camera basis mapping is therefore:

```
Source forward (+X) ─► view −Z        Source left (+Y) ─► view −X?  no:
view_right = normalize(cross(view_forward_world, world_up))  etc. — build the
view matrix from an orthonormal basis (right, up, −forward) sampled at the eye,
do not hand-rotate Euler angles into clip space.
```

Practical rule: construct view from explicit basis vectors in Source space
(`forward`, `right = forward × up` normalised, `up2 = right × forward`), then
emit the standard look-at matrix. Any Euler→basis bug shows up in step 1 of
§15 as a mirrored or rolled world and is fixed in one function.

### 1.2 Precision policy

- Vertex positions are stored **f32 world-space**, as authored. BSP coordinates
  are (near-)integers; f32 is exact for integers up to 2^24, and at the engine
  limit ±16384 the ulp is 2^14 · 2^-23 ≈ **0.00195u** ≈ 0.05 mm — invisible.
- The jitter risk is not vertex storage, it is the view matrix: a f32
  translation of −16384 multiplied against f32 vertices loses the same 0.002u,
  still invisible at ORG distances. Policy for v1:
  - Camera eye position tracked in **f64** (`DVec3`) in the controller.
  - View matrix composed in f64, cast to f32 once. No per-vertex CPU rebase.
  - Accept the residual sub-0.01u swimming at map extremes [UNVERIFIED that
    retail HL2 maps stay within ±16384; if a map uses an `origin` brush to
    shift the playfield, that origin is applied to entity transforms only and
    the ±16384 budget still applies to stored geometry].
- If profiling later shows swimming (it should not within budget), the fix is
  renderer-side camera-relative rendering via per-chunk origins — chunk-local
  vertices (origin = chunk AABB min rounded down to 32u) already allow this
  without changing `world`'s data. Do not pre-optimise v1 for it.
- Lightmap UVs, material UVs: f32, computed from texinfo axes in f64 then cast
  (world coords up to 16384 × texinfo scale cancellation is the one place f32
  intermediate arithmetic *can* bite; see FORMATS.md for the texinfo formula).

### 1.3 Transforms

Three transform kinds, kept distinct — conflating them is the classic bug:

| Kind | Where | Representation |
|---|---|---|
| Static placement | `prop_static` origin/angles/scale | `Mat4` f32, composed once at load, sent per instance |
| Brush-model spawn pose | `func_*` geometry | Identity: verts already in world coords at spawn. Stored transform may be non-identity only for `func_rotating` authored rotated by Hammer (baked into verts) |
| Moving entity (later) | doors, rotating, `prop_dynamic` anim | Per-frame `Mat4`; v1: excluded, spawn pose baked |

```rust
pub struct Placement {
    pub origin: Vec3,        // Source units, world space
    pub angles_deg: [f32; 3],// pitch, yaw, roll as authored
    pub scale: f32,          // uniform; 1.0 unless modelscale key present
}
impl Placement { pub fn matrix(&self) -> Mat4; } // T · Rz · Ry · Rx · S (f64 compose)
```

Non-uniform scale does not exist in HL2 prop placement [UNVERIFIED for
`modelscale` in later branches]; if a map authors it, take the scalar from the
first component and log. Rotations are rigid (no shear), so instance matrices
are safe to send straight to the renderer.

## 2. Load pipeline

### 2.1 Stages and budgets (86 MB worst-case map, NVMe, warm cache)

Target: **≤ 2 s wall** from `load_map(path)` to first frame, on a worker
thread, with the render thread free to draw a placeholder/progress scene.
Cold-cache page faults may add ~0.5–1 s [UNVERIFIED on target hardware];
the budget below is the acceptance gate on a warm-cache dev machine.

| # | Stage | Thread | Budget | Notes |
|---|---|---|---|---|
| 0 | Read file bytes | worker | 80 ms | `fs::read` of 86 MB ≈ 1 GB/s sequential; see mmap note below |
| 1 | Header + lump validation | worker | 10 ms | Bounds-check *every* lump; reject 0-byte file |
| 2 | Entity parse | worker | 30–80 ms | Entity lump is a text block, up to a few MB on big maps |
| 3 | Geometry build (faces) | rayon pool | 250–450 ms | Parallel over face ranges; surfedge walk + fan + records |
| 4 | Displacement build | rayon pool | 150–350 ms | Per-displacement grids; overlaps stage 5 wall-time |
| 5 | Lightmap atlas assembly | worker + pool | 100–200 ms | Tile copy into atlas pages; UV remap per face |
| 6 | Prop/model spawn | rayon pool | 200–400 ms | Unique-model decode once; instances are cheap transforms |
| 7 | Detail props / overlays / sky / water tagging | worker | 30–80 ms | Placement sampling; overlays are polygon clips |
| 8 | Vis/PVS prepare | worker | 10–30 ms | Header parse + lazy row decompression (§4) |
| 9 | Upload to GPU | render thread | 150–250 ms | Staging belt, spread over frames (§13) |
| | **Total (pipelined wall)** | | **≈ 1.0–1.9 s** | Stages 3–7 overlap; stage 9 interleaves |

### 2.2 Memory-mapped vs read

Recommendation: **`fs::read` into an owned `Arc<[u8]>` for v1.**

- 86 MB copy costs ~80 ms and removes a lifetime problem: validation and
  parallel geometry build borrow from the blob; an mmap keeps the `World`
  build tied to a mapping that must outlive the pool join.
- mmap's benefit (OS page cache, no copy) matters for *streaming*, which v1
  does not do (§12). Revisit when profiling shows stage 0 dominating.
- Drop the blob (`Arc` refcount → 0) as soon as stage 7 completes. The parsed
  `World` must not retain references into it.

### 2.3 Validation (stage 1) — reject early, never panic

1. File size ≥ header size (1032 bytes: ident + version + 64 lump entries)
   and **> 0**. The retail HL2 install ships at least one 0-byte map the user
   has already hit (`hl2/maps/d2_coast_02.bsp`); that must produce
   `LoadError::EmptyFile`, not a slice panic.
2. `ident == b"BSP\xxx"` convention per FORMATS.md and version ∈ {20, 21}.
   (v19 maps from older games: reject with a clear message in v1.)
3. For **all 64 lumps**: `fileofs ≥ 0`, `filelen ≥ 0`, and
   `fileofs + filelen ≤ file_size` (checked arithmetic, `u64` to avoid wrap).
   A lump pointing past EOF invalidates the map even if we never read it —
   corrupt installs fail here, not mid-frame.
4. Required lumps non-empty and length divisible by their record size:
   `PLANES, NODES, LEAVES, FACES, SURFEDGES, EDGES, TEXDATA/TEXINFO,
   ENTITIES, MODELS, VIS, CLIPNODES, LIGHTMAPS` (exact list per FORMATS.md).
   Divisibility failure ⇒ truncated/corrupt file ⇒ reject.
5. `ENTITIES` must be NUL-terminated text; missing terminator ⇒ reject.
6. Cheap sanity counts: face/edge/vertex counts within [UNVERIFIED] engine
   maxima are *logged*, not enforced — being stricter than the engine only
   risks rejecting maps HL2 itself loads.

Index-range validation (surfedge→edge, face→texinfo, leaf→face lists) happens
during geometry build: an out-of-range record drops that face with a counted
warning (`stats.build_warnings`), never aborts the load. Full-map rejection is
for structural damage; single bad faces are cosmetic.

### 2.4 Progress and cancellation

```rust
pub enum LoadStage { Reading, Validating, Entities, Geometry,
                     Displacements, Lightmaps, Props, Details,
                     Overlays, Sky, Upload, Ready }
pub struct LoadProgress { pub stage: LoadStage, pub fraction: f32, // 0..1 in stage
                          pub bytes_done: u64, pub bytes_total: u64 }
```

- Workers publish progress over a channel at most every 50 ms; the render
  thread polls and draws a loading screen (stage name + bar). No locks shared
  with the build.
- A monotonically increasing `load_id: u64` tags every task; cancelling =
  bumping the id. Workers check between chunks and bail. This is the whole
  cancellation mechanism — no thread killing, no poisoned state.
- The previous `World` stays alive and renderable until the new one reports
  `Ready`. Swap is a single pointer exchange on the render thread.

### 2.5 ASCII data flow

```
 disk ──fs::read──► Arc<[u8]> ──validate──► lump slices (borrowed)
                                              │
                        ┌───────────────────┼───────────────────┐
                        ▼                   ▼                   ▼
                   entity parse      geometry build      vis header parse
                   (sequential)      faces+disps (rayon) (lazy rows)
                        │                   │                   │
                        ▼                   ▼                   ▼
                   EntityRecord[]    FaceRecord[] +      PVS rows (cache)
                   model index map   vertex/index buffers     │
                        │                   │                   │
                        └──► prop spawn ◄───┘                   │
                             (rayon, uniq models)               │
                                    │                           │
              lightmap atlas ◄──────┤  detail/overlay/sky/water │
                                    ▼                           ▼
                        CPU-side World ──staging──► GPU buffers   per-frame:
                        (chunks, props,        (render thread)    PVS → visible
                         faces, clip trees)                       set → draws
```

## 3. Geometry construction

### 3.1 Brush faces: surfedge walk

For each `dface_t` (layout in FORMATS.md):

1. Walk `surfedges[firstedge .. firstedge+numedges]`. Each entry `s`:
   `s > 0` ⇒ edge `edges[s]` forward `(v0 → v1)`; `s < 0` ⇒ edge `edges[-s]`
   reversed `(v1 → v0)`. Positions come from the `VERTEXES` lump.
2. The walk yields the polygon in order. Source brush faces are wound
   counter-clockwise seen from the front (the side the plane normal points
   to, i.e. outside the brush). **Do not re-wind.** If a face renders
   inside-out, the bug is in the walk, not a reason to flip triangles.
3. Drop a duplicated closing vertex (last == first) if present; drop
   consecutive duplicates (zero-length edges occur where faces were clipped).
4. Normal = face plane normal from the `PLANES` lump (authoritative, matches
   lighting), **not** recomputed from the polygon. Per-face flat normals are
   correct: brush faces are planar by construction.
5. UV1 (material) from texinfo texture axes over world position
   (formula in FORMATS.md; compute in f64, §1.2).
6. UV2 (lightmap): from the face's lightmap texel bounds
   (`smin/smax/tmin/tmax` + lightmap-axis projection, FORMATS.md) remapped
   into the atlas page assigned in §3.3. Displacement faces use their own
   grid texcoords with the same page-assignment logic.

### 3.2 Triangulation policy

**Fan from vertex 0: `(v0, vi, vi+1)` for `i = 1..n-2`.**

Justification: a brush face is the intersection of a convex brush with a
plane — it is a *convex planar polygon* by construction, and a fan
triangulates any convex polygon correctly regardless of vertex 0's position.

Verification obligations (cheap, done once at load):

- Debug builds: per face, check all turns have the same sign (convexity) and
  that fan triangle areas sum to the polygon area (Newell). Count violations
  in `stats.nonconvex_faces`.
- [UNVERIFIED] that user-authored or compiler-buggy maps never violate
  convexity (e.g. faces with holes are impossible in BSP, but near-degenerate
  collinear chains are common — fan handles those, zero-area tris are dropped).
- If `nonconvex_faces > 0` on a retail map, fall back for those faces only to
  an ear-clipping triangulator (e.g. `earcut` crate) behind the same
  `FaceRecord` interface. Triangulation is an internal detail; the record and
  chunking do not change.

Winding consistency check: signed area of the (2D-projected) polygon must
agree with the plane normal; if a face disagrees, trust the plane normal for
lighting and the walk for geometry, and count it — do not silently flip.

### 3.3 Displacements

A displacement replaces its underlying brush face: the face with
`dispinfo_index ≥ 0` is **not** emitted as a brush polygon (it would z-fight
underneath the displaced surface). Instead the displacement grid is emitted
with the face's material, texinfo axes, and lightstyle set.

Grid facts (per FORMATS.md `dispinfo_t`):

- `power ∈ {2, 3, 4}` ⇒ **2^power quads per side** (4×4, 8×8, 16×16 quads),
  i.e. **(2^power + 1)² vertices** (5², 9², 17²). Vertex ordering is
  row-major over the grid; index = `row * (size+1) + col`, `size = 1<<power`.
- Vertex position = base grid point interpolated from the four corner
  positions, displaced along the stored per-vertex normal by `DispVert.dist`.
- Vertex normal = `DispVert` normal **as stored** (smooth, authored by the
  compiler's smoothing groups). Do not recompute flat normals — that is the
  single fastest way to make HL2 terrain look faceted-fake.
- Per-vertex `alpha` is handed to the renderer (blend between two materials
  on the same displacement in later passes; v1: store, pass through UV-fallback
  if the material has no second layer).

Triangulation: 2 triangles per quad. Diagonal choice honours Source's
per-quad diagonal/orientation flags where present [UNVERIFIED: exact flag
encoding in `dispinfo_t` — confirm against FORMATS.md/corpus before coding;
fallback: pick the diagonal whose edge is shorter, tie → fixed `╲` diagonal].
The diagonal matters only through normal interpolation across the quad;
getting it wrong on gentle terrain is invisible, on sharp ridges it shifts
the highlight by one quad. It is a parity detail, not a correctness one.

Lightmap UVs on displacements use the same texinfo-axis projection as brush
faces but sampled per grid vertex, so lightmaps drape over bumps correctly.

### 3.4 Chunking — the draw/cull unit

**Proposal (hybrid leaf+spatial, material-split):**

- Primary group key = **grid cell, 1024u × 1024u × 1024u** (world-space,
  floor-divided cell coordinates). A face/disp belongs to the cell containing
  its centroid. Its triangle indices are appended to that cell's buffer.
- Within a cell, indices are **sorted into runs by material ID**
  (+ lightmap page, + water flag). A *chunk* for drawing = one cell; a *draw*
  = one (cell, material-run). One GPU vertex/index buffer per cell.
- Each chunk precomputes:
  - `aabb` (expanded to actual geometry, not the cell bounds),
  - `clusters: SmallVec<u16>` — the **union of PVS clusters of every leaf
    that lists any face in the chunk** (via `LEAFFACES`, §4.3 — not by
    centroid containment; a big floor face belongs to many leaves),
  - `leaf_ids` for debug colouring (`r_drawleaf`),
  - `tri_count`, `face_range` into `World.faces` records.

Why not pure per-leaf chunks? Leaf counts on big maps reach 10⁴-ish; leaves
are small (a doorway leaf has a handful of faces), so per-leaf drawing would
explode draw calls and buffer count for no culling gain beyond PVS, which the
cluster-union already provides.

Why not per-material global buckets? No spatial culling at all — one giant
city block face forces drawing the whole material layer. Frustum culling
needs spatial extent.

Why 1024u cells? At HL2 scale 1024u ≈ 26 m — roughly one street frontage or
two rooms. Big ground displacements span many cells and are split by
centroid per grid-quad triangle [impl note: assign displacement *triangles*,
not whole displacements, to cells, so terrain chunks stay tight; the
vertex buffer is shared per cell, faces keep their `dispinfo_index`].

Chunk count estimate (largest maps, extents ~20000×20000×4000u):
grid cells exist only where geometry is ≈ 20×20×4 = 1600 theoretical,
**occupied ≈ 800–1500**. With ~3–5 material runs per visible chunk and
PVS+frustum removing 80–90%, steady-state draws ≈ **300–800/frame** — fine
for wgpu without instancing tricks. [UNVERIFIED until measured on the
86 MB map; `bsp_stats` prints the real numbers, §14.]

Brush-model geometry (func_* entities) forms its own chunks with cell =
model index, `clusters` = clusters of leaves overlapped by the model AABB at
spawn, identity transform. Same buffer machinery, different key namespace.

### 3.5 Face identity (debugging substrate)

Every emitted triangle range must answer "which BSP face/dispinfo made you?"
— half of §4.4 and all of `mat_wireframe` debugging depend on it.

```rust
pub struct FaceRecord {
    pub face_index: u32,        // into FACES lump; u32::MAX for pure disp tris? no:
    pub dispinfo_index: i32,    // -1 = brush face, else into DISPINFO lump
    pub texinfo_index: u32,
    pub material_id: u32,       // renderer material registry ID
    pub lightstyles: [u8; 4],   // 255 = none (per FORMATS.md)
    pub plane_index: u32,
    pub surface_flags: u32,     // from texinfo (+ §10 water flag OR-ed in)
    pub chunk_id: u32,
    pub index_range: (u32, u32),// into chunk index buffer
    pub render_flags: u32,      // WATER | OVERLAY_BASE | SKY | DETAIL_OK …
}
```

Cost: ~48 B/face × ~150k faces ≈ 7 MB resident — acceptable, and it is the
only per-face CPU data kept after upload (§12). Displacement records exist
per dispinfo (not per triangle); triangles reference via `index_range` →
record. Picking/debug hover searches records by chunk + index range, O(log).

Vertex attributes handed to the renderer per vertex (final layout owned by
RENDERER.md, world guarantees availability of): position, normal, uv1,
uv2-lightmap, disp-alpha-or-0, lightstyle nibbles packed or via face record.
World emits *separate* buffers for: world brush+disp chunks, brush-model
chunks, prop meshes (via model loader), overlay meshes, sky scene. Never
interleave them into one buffer — lifetimes differ (§12).

## 4. Visibility

### 4.1 Camera leaf and PVS lookup

```
descend model-0 node tree by sign of plane distance at the eye point;
leaf = -child - 1 on terminal negative children.  →  leaf.cluster
PVS(leaf) = decompressed vis row for leaf.cluster   (bit i = cluster i visible)
cluster == -1 (areaportal/outside leaves) ⇒ PVS := all clusters
```

- Vis lump decode (RLE rows) is FORMATS.md's; `world` owns the *cache*:
  decompress a row on first use, keep all rows (cluster count × row size is
  ≲ 1 MB [UNVERIFIED per map; measure at load]). No LRU needed at this size.
- Eye outside the world (spectating, sky leaf): fall back to "all clusters
  visible" and set `stats.vis_fallback = true` for that frame. Correctness
  over speed; holes are worse than overdraw.

### 4.2 Visible-set rebuild with hysteresis

The visible *chunk* set is derived state, rebuilt when its inputs change:

```
rebuild when:  camera cluster changed
            OR (same cluster AND camera moved > 512u since rebuild)  // cheap guard
            OR areaportal state changed (v1: never)                   // §4.3
per frame:     frustum-test each visible-set chunk (AABB vs 6 planes); emit draws
```

Notes:

- Rebuilding on **cluster** change (not leaf) is the hysteresis: many leaves
  share one cluster, so walking within a room crosses leaves without touching
  PVS. Source rebuilds view-leaf surfaces on leaf crossings; cluster-level
  rebuild is a superset-stable equivalent for chunk purposes because chunks
  are tested by cluster union, not leaf membership.
- Frustum culling runs per frame regardless of rebuild state — turning your
  head is free; only the PVS-derived set is sticky.
- Rebuild cost: for each chunk (≤ ~1500), test `chunk.clusters ∩ PVS ≠ ∅`
  (one bit-test per cluster in the chunk's small list) ≈ **0.02–0.1 ms**.
  Spikes only on cluster crossing, amortised to nothing per frame.
- Per-frame visibility CPU total (traversal + set test + frustum):
  **< 0.2 ms** expected. Draw submission dominates. [UNVERIFIED until profiled;
  `vis_show` overlay prints measured numbers, §14.]

### 4.3 Areaportals and occluders (v1: ignore both, no holes)

- **Areaportals** (`dareportal_t`, leaves with `CONTENTS_AREPORTAL`-ish
  linkage): Source can close a portal (door shut) and cull everything seen
  *only* through it, beyond what static PVS says. v1 ignores portal state:
  anything in the static PVS is drawn. Cost: overdraw through closed doors.
  Benefit: **zero visual holes** — the failure mode of half-done portal
  culling is walls vanishing, which is unshippable in a viewer.
- **Occluder brushes** (`OCCLUDERS` lump, worldspawn only): Source rasterises
  occluder depth and culls occluded chunks per frame. v1 skips them entirely.
  Look difference: none in correctness, some overdraw/perf difference in
  dense interiors. Revisit only if interiors profile hot.
- Both are noted in `bsp_stats` (counts present) so skipping is a conscious,
  measurable decision.

### 4.4 "Why didn't my walls disappear" debugging story

The failure mode: visible set contains chunks that should be PVS-culled.
Checklist, in order (each maps to a debug view in §14):

1. **Camera in cluster −1?** Eye in an areaportal/outside leaf ⇒ fallback
   "everything visible" (§4.1). `vis_show` prints cluster id. Legitimate
   when spectating into the void.
2. **Chunk cluster-union poisoned?** A chunk containing one face that is
   listed (via LEAFFACES) in a leaf of a visible cluster will draw — even if
   95% of the chunk is in a hidden cluster. This is *correct* (coarse
   chunks), and the fix is smaller cells, not PVS surgery. `vis_show=clusters`
   colours chunks by their union size; a giant ground chunk lighting up
   everywhere is this, §3.4's known trade.
3. **Face↔leaf assignment wrong?** If geometry was chunked by centroid
   containment instead of LEAFFACES membership, big spanning faces (floors,
   roads) get one cluster and either over-draw or — worse — hole. This is
   why §3.4 mandates LEAFFACES union.
4. **PVS row offset/decode wrong?** Compare drawn set against engine
   `vis` counts in `bsp_stats` (clusters, avg PVS popcount). A byte-order or
   RLE bug shows as popcount ≈ 0 or ≈ all.
5. **Frustum test inverted?** Walls *behind* you not disappearing is the
   frustum test, not PVS. `r_drawleaf` + wireframe separates the two.

The inverse bug (walls *do* disappear) is almost always #3 with the wrong
sign, or treating areaportal leaves as cluster −1 = "invisible" instead of
"assume visible".

## 5. Static props and brush entities

### 5.1 Entity class handling table

Brush-model index rule (applies to every `func_*` row): model 0 is the world;
brush entities consume models **1..n in entity-lump encounter order**.
`EntityRecord.model_index` is assigned at parse time by this rule
[UNVERIFIED: exact set of model-consuming classes — pin down against
FORMATS.md + a corpus map's entity/model counts before coding].

| Class | Key fields used (v1) | Geometry source | Transform | v1 behaviour |
|---|---|---|---|---|
| `prop_static` | `model, origin, angles, skin, fademindist/maxdist, lightingorigin, disableshadows, modelscale`[UNVERIFIED in HL2] | MDL/VTX/VVD via model loader | `Placement::matrix()` | Instance; LOD+fade per §5.2 |
| `prop_dynamic` | same subset | MDL, frame-0 pose | placement | Rendered static at initial pose; **no animation/bones in v1** |
| `prop_physics` / `prop_physics_multiplayer` | same subset | MDL frame-0 pose | placement | Static render, **no sim, no collision in v1** (player walks through; accepted) |
| `func_detail` | `model` (implied) | brush model | identity | Geometry; **no collision** (contents = detail) |
| `func_brush` | — | brush model | identity | Geometry + collision at spawn pose |
| `func_wall` | — | brush model | identity | Geometry + collision; shadow-off flag passed on |
| `func_door` | `origin` (pivot, if authored) | brush model | identity (spawn) | Rendered + collided at spawn pose only; motion is later work |
| `func_rotating` | `origin` (pivot) | brush model | identity (spawn) | As `func_door` |
| `func_water_analog` | — | brush model faces | identity | §10 water tagging, not opaque |
| `func_areaportal` | — | portal leaf linkage | — | Parsed, ignored for culling (§4.3) |
| `func_occluder` | — | occluder lump | — | Parsed, counted, not culled (§4.3) |
| `sky_camera` | `origin, angles, scale` | — | §8 transform | Defines 3D-skybox mapping |
| `env_fog_controller` etc. | §9 keys | — | — | §9 state selection |
| `color_correction` | `filename, exposure`[UNVERIFIED keys] | — | — | §9 |
| `env_sun` | `pitch/yaw`-ish direction keys[UNVERIFIED] | — | — | §9 (sprite later) |
| anything else | — | — | — | Logged once per class (`ent_dump` lists counts); no geometry |

Entity keys are case-insensitive in Source KeyValues handling for our
purposes: parser lowercases keys, preserves values verbatim. `origin` parses
as three floats `"x y z"`; `angles` as `"pitch yaw roll"`; missing keys ⇒
defaults (origin 0,0,0; angles 0; skin 0; fade 0/0 = disabled).

### 5.2 prop_static policy (world owns; mesh internals are FORMATS')

- **Placement**: one `PropInstance { model_id, skin, matrix, lighting_origin,
  fade_min, fade_max, disableshadows, aabb_world }` per entity. Mesh data is
  loaded **once per unique model path** (dedupe at spawn, refcounted); 300–800
  unique models per big map is the expected range [UNVERIFIED per map].
- **Skin**: passed through as an integer family index. The renderer maps
  skin → texture remap per material; `world` never touches pixels.
- **`lightingorigin`**: the point Source samples static lighting from for
  this prop (instead of the prop origin). v1 use: hand renderer the
  lighting-origin *leaf/cluster* computed at load (point-leaf lookup), so
  lightmap/cubemap selection is per-prop stable. If absent, use `origin`.
  This matters in mixed-light rooms: a prop lit from its own position picks
  the wrong cubemap and glows/shades wrong against static geometry.
- **Fade**: `fademindist > 0` enables fading. Per frame, world computes
  distance camera→prop (bounding-sphere centre) and buckets:
  `d ≤ fade_min` ⇒ opaque; `fade_min < d < fade_max` ⇒ alpha =
  `(fade_max − d)/(fade_max − fade_min)` (renderer blends, `depth_write` off
  for faded bucket [renderer detail]); `d ≥ fade_max` (and fade_max > 0) ⇒
  skipped this frame. `0/0` or negative ⇒ never fades. [UNVERIFIED default
  values Hammer writes; treat ≤0 as disabled-to-infinite.]
- **LOD**: model loader exposes LOD meshes with switch distances. World picks
  LOD index range per prop per frame by camera distance, buckets props by
  `(model, skin, lod)`. Fade decision precedes LOD (a faded-out prop costs
  nothing regardless of LOD). LOD distance is to prop centre.
- **`disableshadows`**: stored flag; v1 renderer may have no shadow pass —
  the flag rides along so enabling shadows later needs no data change.
- **Draw-batch composition**: instances grouped/sorted by
  `(model_id, skin, material_run, lod)`; per-instance matrix array uploaded
  once (static buffer, rewritten only on map load — props don't move in v1).
  The renderer draws instanced where the mesh/material allows, else falls
  back to per-instance draws from the same ordering. Ordering cost at load:
  sort ~10⁴ instances, trivial.

Why not bake static props into world chunks? It would destroy fade/LOD/skin,
duplicate mesh vertices per placement (the common case is many copies of few
models), and lose `prop_static` identity for `ent_dump`/picking. Instancing
is strictly better and not harder.

Brush-entity geometry, by contrast, **is** baked: verts are authored in world
space, there is exactly one placement, and identity baking is what Source
does at spawn. `func_door` motion, when it lands, re-uploads one model's
buffer — the chunk machinery already isolates it.

## 6. Detail props and detail sprites

### 6.1 Registry and selection

- `detail.vbsp` is a text registry (format in FORMATS.md): named entries,
  each either a **model** detail (MDL path) or a **sprite** detail, with
  density, scale range, colour, fade distances, orientation behaviour.
- Which entry applies to a face: the face's material may name a detail entry
  (`$detail`-style key, renderer/materials territory), and `worldspawn`
  carries `detailmaterial` (default entry name) and `detailvbsp` (registry
  path override). Precedence between material-level and worldspawn-default
  is [UNVERIFIED] — resolve by inspecting a retail map's materials + a
  known-good detail-dense area (`d1_trainstation_01` plaza) before freezing
  the rule; code the resolver as one function so the fix is local.
- If `detailvbsp`/registry is missing or unparseable: log, disable detail
  props for the map (never fail the load).

### 6.2 Placement algorithm (cheap v1, exact rules)

For every eligible surface (brush face or displacement **quad** whose
material resolves to a detail entry):

1. **Count**: `n = round(density × area_cells)` where area is measured in the
   detail entry's density units [UNVERIFIED units — calibrate against a
   reference area; clamp `n ≤ 64` per surface, global cap 200k instances].
   Density semantics in the registry are per-unit-area scaled by the
   entry's own constant; calibration procedure: place on `d1_trainstation_01`
   plaza, compare prop density in a screenshot to HL2, adjust one constant.
2. **Positions**: deterministic hash RNG seeded by `(face_index, i)`
   (SplitMix64): rejection-sample points uniformly in the face polygon
   (brush) or bilinear quad (displacement, normal interpolated at the point).
   Deterministic ⇒ stable across loads/reloads, generation-order independent
   ⇒ parallel-safe (§13).
3. **Orientation**: surface-aligned — build basis from surface normal,
   random yaw about the normal, random pitch/roll tilt within the entry's
   documented range [UNVERIFIED field names; use 0 tilt if entry lacks them].
   Sprite details ignore orientation (billboard, §6.3).
4. **Scale**: uniform random in entry `[scale_min, scale_max]` (default 1.0).
5. **Colour modulation**: instance tint = entry colour × random 0.8–1.0
   brightness jitter [tunable constant]; renderer multiplies material colour.
6. **Fade**: entry fade start/end distances stored per instance; renderer
   fades alpha and the instance is dropped beyond fade-end (world also
   buckets by distance for CPU cull of far instances).
7. **Exclusions**: water-tagged faces (§10), sky faces (§8), and faces whose
   material resolves to no detail entry get nothing. Overlap with props is
   *not* checked in v1 (Source doesn't either at this fidelity).

Instances are static (wind sway for sprites is renderer-later): one
instance buffer per detail entry, `DetailInstance { matrix, tint,
fade_params }`. Count estimate for a big map: 20k–150k instances — one
instanced draw per entry, negligible GPU cost, and the reason ground reads
as HL2 instead of a texture exhibit.

### 6.3 Detail sprites

Same placement pipeline; instance flag `billboard = true`, orientation
fields ignored. The renderer expands a camera-facing quad, applies distance
alpha falloff from the entry's fade params. Grass tufts and paper scraps in
HL2 are mostly this; without them the ground plane is bare concrete even
with perfect lightmaps.

### 6.4 Why omitting these looks empty (parity note)

HL2's ground/wall textures repeat at 128–256u period and are deliberately
low-contrast; the *perceived* richness comes from detail props breaking the
tiling, giving eye-level parallax, and catching light at grazing angles.
A viewer with perfect textures+lightmaps but no detail props reads as
"clean Source SDK map", not HL2. This is a §15 acceptance item, not polish.

## 7. Overlays and decals

### 7.1 Construction

`doverlay_t` (layout in FORMATS.md) gives: overlay texinfo (material),
a face list, `origin`, `normal`, and the overlay's U/V axes + size
(UV bounds). Construction per overlay:

1. For each listed face, take its world polygon (§3.1 walk; displacement
   faces see §7.2).
2. Parameterise each vertex: `u = dot(pos − origin, axis_u)`,
   `v = dot(pos − origin, axis_v)`.
3. **Clip the polygon by the overlay UV rectangle** `[0, w] × [0, h]`
   (Sutherland–Hodgman in UV space). Clipped vertices interpolate 3D
   position along the original edges (positions lie on the face plane, so
   interpolation is exact).
4. Emit clipped polygon as a decal mesh: positions slightly offset along
   the face normal (renderer polygon-offset/depth-bias does the real work —
   wgpu pipelines expose depth bias; world requests slope-scaled bias from
   the renderer sink and does **not** bake a large normal offset, which
   would slide decals sideways on grazing faces).
5. UV = `(u/w, v/h)` over the clipped polygon. Triangles fan-triangulated
   (clipped polygon of a convex face by a rectangle is convex).
6. Record `overlay_id` per mesh for `ent_dump`/debug; render order: after
   opaque world, depth-test on, depth-write off (renderer pass ordering).

An overlay whose face list is empty, or whose clip removes everything,
emits nothing and is counted, not fatal.

### 7.2 The displacement pitfall

Overlay-on-displacement is the known hard case: the overlay rectangle is
planar, the ground is not. Options:

- **v1**: overlays on displacement faces are emitted as the planar clipped
  polygon lifted by a small constant along the overlay normal. On bumpy
  ground this **will** intersect/float visibly in places.
- **Later**: tessellate — intersect the overlay rectangle with the
  displacement grid quads, sample displaced positions per grid vertex,
  clip per quad. Doable with §3.3 machinery; deferred until a target map
  demonstrably needs it (posters/signs, the common overlay use, are on flat
  walls and work in v1).

Mitigation cheap enough for v1: if the overlay's normal is near-vertical
(ground decal) and the face is displaced, lift by the displacement's max
`|dist|` variance over the clip region… still intersects on slopes. Accept
and document per-map; do not silently drop ground overlays (dirt decals are
load-bearing for the "lived-in" look).

## 8. Skybox

### 8.1 2D skybox

- `worldspawn.skyname` (e.g. the map's sky prefix) resolves to six material
  faces in `materials/skybox/<skyname>{bk,dn,ft,lf,rt,up}` [suffix→face
  mapping/order owned by FORMATS.md + renderer; world supplies the resolved
  name list in canonical order].
- World hands the renderer: six material IDs (or a fallback clear colour if
  any is missing — log loudly, never black-hole the sky).
- Drawing (cubemap/box render, depth-write-off background pass) is
  `CL_Skybox` territory in the renderer doc. In 3D-skybox maps the 2D faces
  are still drawn behind the 3D scene.

### 8.2 3D skybox extraction

The 3D skybox is ordinary BSP geometry in the same file, authored at
**1:16 scale** inside a sealed-off region of the map, and rendered around
the camera through the `sky_camera` entity (`origin`, `angles`, `scale`
— default scale 16 [UNVERIFIED default; read the key, default 16]).

Extraction (v1 heuristic, flagged honestly): partition the leaf graph by
adjacency. The component containing the bulk of clusters (and the player
spawn) is the main world; sealed components disconnected from it — the
skybox volume — form the sky scene. Faces listed in sky leaves (LEAFFACES)
are extracted into a **separate small chunk set** with their own transform.

```
sky_render_pos = eye + R_cam · R_sky⁻¹ · (sky_vertex − sky_camera.origin) / scale
```

(rotation composition [UNVERIFIED] — validate on a map with pitched
`sky_camera`; the common case, yaw-only, is insensitive to composition order).

V1 policy (accepted scope cut):

- 2D skybox always; 3D skybox positions static (spawn pose), `sky_camera`
  fixed — **no moving brush entities in the skybox** (any `func_*` found in
  sky leaves is baked at spawn and noted in stats).
- Sky faces are **excluded** from main-world chunks and from player
  collision in v1. If extraction misclassifies, failure is visible
  immediately (miniature world in the sky, or missing skyline) → `bsp_stats`
  prints sky face/chunk counts and `vis_show=sky` highlights the partition.
- If no `sky_camera` entity exists: 2D only, no extraction attempted.
- If the leaf partition is ambiguous (more than one large sealed component),
  fall back to treating all sealed components as sky and log — a slightly
  wrong sky beats no sky.

World feeds the renderer a `SkyScene { chunks (subset of geometry buffers,
own index ranges), sky_camera: Placement, scale }`; per frame, world computes
the sky transform from camera eye/angles and passes it as a uniform. The
renderer draws sky scene + 2D faces before the main world (depth cleared or
far-plane). The 2D sky cube is **never fogged** (Valve's `Sky` shader sets
`MATERIAL_VAR_NOFOG`; `sky_ps2x.fxc`: "This is never fogged") — horizon haze is
authored into the textures. The 3D skybox sub-scene *is* fogged, using the
`sky_camera`'s fog keys (renderer detail).

## 9. Fog and color state

### 9.1 Controllers (per-frame global state)

Fog/tonemap are **global scalars**, not per-chunk properties. The renderer
consumes one `EnvState` per frame; `world` selects and interpolates it.

```rust
pub struct FogState { pub start: f32, pub end: f32,      // Source units
                      pub color_hdr: [f32; 3],             // linear, >1 allowed
                      pub max_density: f32 }               // no sky-fog term: 2D sky is unfogged
pub struct TonemapState { pub exposure: f32, pub percent_target: f32,
                          pub min_log_lum: f32, pub max_log_lum: f32, pub rate: f32 }
pub struct EnvState { pub fog: FogState, pub tonemap: TonemapState,
                      pub sun_dir: Option<Vec3>, pub underwater: bool }
```

Entity sources (`env_fog_controller`, `env_tonemap_controller`,
`color_correction`, `env_sun`): keys per FORMATS.md [UNVERIFIED exact key
spellings for `env_sun` direction and `color_correction` exposure — confirm
in corpus]. `fogcolor` authored 0–255 ints (two colours + lerp factor for
sky/background blend); conversion to linear HDR is the renderer's, world
passes raw values + a `hdr` flag from any `worldspawn` HDR keys.

### 9.2 Selection approximation

Source picks, per frame, the "most influential" fog/tonemap controller for
the camera's area. v1 approximation, in priority order:

1. Underwater (§10) overrides fog entirely (own colour/density), tonemap
   state still applies.
2. If multiple enabled fog controllers exist: the one whose… [UNVERIFIED
   association mechanism — area/volume membership vs nearest-to-camera].
   v1: nearest controller origin to camera, tie-break first in entity order.
3. One controller (the HL2-common case): use it always.
4. None: defaults `start=0 (∞), end=∞, colour=clear colour` — no fog.
5. On switch, **lerp fog start/end/colour over 0.5 s** toward the new target
   (Source blends fog transitions; a hard pop at a trigger boundary is
   visibly wrong). Tonemap rate limiting is the renderer's auto-exposure.

`env_sun` sprite rendering is renderer-later; world supplies direction
(derived from pitch/yaw keys) now so lighting/fog colour can agree with it.

### 9.3 color_correction

Filename + strength handed to the renderer (lookup texture via material
service). If the renderer ignores it in v1, interiors that rely on it
(several HL2 indoor areas) will look washed/different — listed in §15's
"looks broken if skipped". World must at least *report* presence/count.

## 10. Water surfaces

### 10.1 Identification

A surface is water if any of:

- its material's `$surface` / surfaceprop (via texinfo surfaceprop +
  material-file lookup [FORMATS.md]) names water (`water`, `wade`, …),
- the material name/path is a known water material (`materials/water/*`,
  textures named `water*` [heuristic list, UNVERIFIED completeness]),
- it belongs to a `func_water_analog` brush model (all its faces), or
- the face is the top surface of a `func_water*` brush [v1 func_water_analog
  only, per scope].

Tagged at geometry build: `render_flags |= WATER`, surface removed from
opaque chunk runs and appended to `WaterInfo.surfaces` (face records +
chunk index ranges) for the renderer's water pass. Water geometry is
**subdivided** at build (grid ≲ 64u cells over large water faces) so the
renderer's vertex waves have vertices to displace; subdivision follows the
face polygon fan cells, not a resampling of the texture.

### 10.2 Underwater detection and leaf data

- `LeafMinDistToWater`: the BSP leaf carries a min-distance-to-water value
  Source uses for cheap water proximity. Whether it is a lump field or
  engine-derived is [UNVERIFIED]; world computes its own equivalent at load
  (distance from each leaf's AABB centre sample to nearest water face,
  stored per leaf) — same purpose, no dependency on the answer.
- Player underwater state (for §9 fog override + renderer underwater tint):
  point-contents at the eye (§11 trace with fraction 0): inside
  `CONTENTS_WATER` leaf of model 0, or inside a `func_water_analog` brush
  volume (point-in-brush test against its clip tree, hull 0). Eye-below-
  surface alone is *not* sufficient (standing in a puddle ≠ submerged).
- `WaterInfo` also answers "nearest water surface distance/direction from
  eye" per frame for the renderer (reflection clip plane height).

Renderer owns: reflection/refraction, wave normals, underwater colour
grade. World owns: which triangles, the subdivision, the state.

## 11. Collision for the player

Input: `CLIPNODES` lump + per-model headnodes (`dmodel_t` headnode for
hull 0, headnodes[1..3] for hulls 1–3 [exact field layout in FORMATS.md]).
Output: swept-AABB trace. This is the *only* physics in Phase 1; a player
controller (step-up, gravity, duck) sits on top later and is out of scope,
except that the interface below is designed for it (feet-origin traces).

### 11.1 Hulls

| Hull | Size (w×d×h units) | Use |
|---|---|---|
| 0 | point | `point_contents`, eye tests, prop/brush point checks |
| 1 | 32×32×72 | player standing |
| 2 | 36×36×84-ish [UNVERIFIED] | large NPCs; parsed, unused in v1 |
| 3 | 32×32×36 | player crouched |

Player box relative to a **feet-origin** trace start `p`:
`mins = (−16, −16, 0)`, `maxs = (+16, +16, 72)` standing (duck: `maxs.z = 36`).

### 11.2 The expand-by-hull math (precise)

For a clip plane `n·x ≤ d` (solid on the negative side per Source clipnode
convention [FORMATS.md pins the sign; code asserts it against a known map]):

```
support(n) = max over box corners c of n·c
           = Σ_i ( n_i ≥ 0 ? maxs_i : mins_i ) · n_i        // asymmetric box
expanded plane:  n·x ≤ d + support(n)
```

Tracing the box along `p(t) = start + t·delta` is then exactly tracing the
**point** `p(t)` against expanded planes. This is the whole algorithm;
everything else is traversal bookkeeping. (Source does the equivalent
expansion inline with hull mins/maxs; the support-function form is identical
for AABB hulls and avoids per-plane sign bugs.)

### 11.3 Traversal

```
trace_node(node, t0, t1) -> earliest hit in [t0, t1]:
  plane := expanded plane (normal n, dist d')          // §11.2
  ds := n·start' − d'   where start' accounts: distance of segment start
  de := n·end'   − d'   // segment end; both in expanded space
  if ds ≥ −eps and de ≥ −eps:  entirely front  → visit front child only
  if ds ≤  eps and de ≤  eps:  entirely back   → visit back child only
  else: crossing; tc := ds / (ds − de)          // plane crossing fraction
  visit front child over [t0, min(t1,tc)], back child over [max(t0,tc), t1]
leaf (child < 0): contents := CONTENTS[−child−1]
  if contents is solid (CONTENTS_SOLID):
     if t0 == 0 → startsolid (and allsolid if segment never exits — see below)
     hit.fraction := t0 (entry fraction from the crossing that led here)
```

```rust
pub struct TraceResult {
    pub fraction: f32,          // 1.0 = no hit; 0.0 = started inside
    pub endpos_feet: Vec3,
    pub plane_normal: Vec3,     // original (unexpanded) plane normal
    pub plane_dist: f32,        // original plane dist
    pub startsolid: bool, pub allsolid: bool,
    pub contents: i32,          // contents at endpos (water/empty/solid…)
    pub model_index: u16,       // 0 = world, 1..n brush entity
    pub surface_id: u32,        // texinfo/surfaceprop id if known, else 0
}
pub fn trace(&self, start_feet: Vec3, end_feet: Vec3, hull: Hull,
             model: u16 /* 0 for world; brush models traced in §11.4 */) -> TraceResult;
```

- **Earliest hit wins**: traversal prunes subtrees whose interval starts at
  or after the best `fraction` found. Front/back visitation order (near
  segment first) makes pruning effective immediately.
- `fraction` is parametrised on the *segment*, so partial moves
  (`start + delta·0.37`) are just shorter traces — the controller composes.
- `allsolid`: start point inside solid *and* end point inside solid with no
  exit crossing (track whether any front-side exit was seen). The controller
  uses `startsolid/allsolid` to unstuck/teleport-out; the viewer logs it.
- Epsilon: `eps = 0.03125u` (1/32) plane-distance tolerance [UNVERIFIED
  Source value; tune against wall-sliding feel — too small sticks, too large
  sinks into walls].
- Recursion depth ≤ node-tree depth (~30); implement iteratively with an
  explicit interval stack to keep the trace allocation-free (called 10–100×
  per controller frame later; v1: movement code only).

### 11.4 Brush models and transforms

- v1 brush entities are at spawn pose with world-authored verts ⇒ their
  clip trees are traced in world space directly (model index recorded in
  `TraceResult` for stats/debugging). `func_detail` models are **excluded**
  from the traceable set (non-solid).
- General form (for moving entities, later): transform start/end into model
  space by the inverse placement matrix, trace, return fraction unchanged
  (rigid + uniform scale preserves segment parametrisation), transform the
  normal by the rotation part (inverse-transpose). Implemented behind the
  same `trace(model)` API now, exercised only with identity.
- Props: no collision in v1 (§5). `TraceResult.surface_id` lets a later
  controller apply friction/surfaceprop; v1 needs only
  normal/fraction/contents. `FL_TOUCH` and friends are gameplay, absent here.

## 12. Streaming and memory

### 12.1 What 86 MB of BSP becomes (estimates; measure at load)

| Structure | CPU resident | GPU resident | Lifetime |
|---|---|---|---|
| File bytes | 86 MB transient → 0 | — | Until stage 7 (§2.2) |
| Geometry (verts+indices, all chunks+brush models) | 0 after upload* | 30–80 MB | Map lifetime |
| Lightmap atlas pages | 0 after upload | 16 MB/page × pages (est. 4–12) ≈ 64–192 MB | Map lifetime |
| FaceRecord side table | ~7 MB | — | Map lifetime |
| Clip/node/leaf trees (models 0..n) | 5–15 MB | — | Map lifetime (collision) |
| PVS decompressed rows | ≲1 MB | — | Map lifetime |
| Prop meshes (unique models) | 0 after upload* | 50–150 MB est. | Map lifetime |
| Detail/prop instance buffers | ~2–5 MB | ~2–5 MB | Map lifetime |
| Materials/textures (all referenced) | renderer cache | 300–800 MB worst-case at full mip | Cache across maps (§12.3) |

\* CPU copy dropped after upload except where noted. Keeping a positions-only
CPU mirror (+12 MB) is sanctioned *only* if F3 picking needs it before §14
exists; default is drop. Ranges are [UNVERIFIED] until `bsp_stats` prints a
real 86 MB map's numbers — the table's job is sizing the design, not quoting
measurements.

Lightmap memory deserves its sizing note: atlas pages are RGBA8 in the
renderer [RENDERER.md owns format]; if pages blow the budget, options in
order: cap atlas at 2048² (more pages, same texels), then BC7 compression
(renderer), never texel dropping (holes in lighting).

### 12.2 PAKFILE lump

Decision: **detect, report, do not decompress in v1.** HL2 retail BSPs
essentially never embed a PAKFILE (that is a later-engine pattern); the
86 MB is geometry/lightmaps/entities. If `PAKFILE` is non-empty: log size,
continue (embedded content is for custom assets; base-game maps don't need
it). ZIP extraction into the VFS is a FORMATS.md-owned later feature; the
loader hook is a single match arm.

### 12.3 Texture residency + cache sketch

Policy v1: **load all materials referenced by this map at load time**
(faces + props + details + overlays + sky). Rationale: on-demand loading
turns first-corner-turns into hitch enumerations; a viewer session is one
map at a time, so "workers decode everything up front" is predictable and
fits the 2 s budget (texture decode overlaps stages 3–7 on the pool).

The cache exists anyway, keyed globally so map switching reuses assets:

```rust
pub struct MaterialCache {              // renderer-owned, world holds refs
    entries: HashMap<MaterialKey, Entry>,// key: canonical VMT path (lowercase)
    lru: VecDeque<MaterialKey>,         // eviction order, touched on use
    resident_bytes: u64, budget_bytes: u64, // env-tunable, default ~1 GB [tunable]
}
// world: acquire(materials_of_map) -> MapMaterialRefs (refcounted set)
// on map unload: release refs; eviction only of refcount-0 entries, LRU first
```

This scales to multi-map sessions without redesign: resident set = current
map's refs ∪ whatever LRU hasn't evicted yet. Mip policy (max size 2048,
half-res on tiny screens) is a loader flag, not a world concern.
[UNVERIFIED: total texture footprint of the largest HL2 map; measure with
`bsp_stats.material_bytes` before setting the default budget.]

## 13. Threading model

### 13.1 Job graph

```
read ─► validate ─► entities ─┬─► faces (rayon par_chunks) ──┐
                              ├─► displacements (par_iter) ──┤
                              ├─► unique-model decode (par) ─┤► upload ─► Ready
                              └─► lightmap tiles (par) ──────┤
        detail/overlay/sky/water tagging (after faces) ─────┘
        PVS header (trivial, anywhere)
```

Parallel: face ranges, displacements, unique-model decode, lightmap tile
decode. Sequential: validation, entity parse (small, and brush-model indices
depend on order), chunk assembly (merge of parallel outputs), atlas packing
(single allocator, small). Upload: render thread only (§13.2).

### 13.2 Handoff to wgpu without hitches

- Workers produce finished CPU buffers (vertex/index/instance `Vec<u8>` or
  typed vecs). The render thread creates GPU buffers at final sizes and
  fills them via a **staging belt** (our own ring of staging buffers +
  `queue.write_buffer` for small ones, `copy_buffer_to_buffer` for large
  chunks) — `wgpu::util::DeviceExt::create_buffer_init` is acceptable for
  one-shot small buffers but allocates per call; for chunk buffers the belt
  gives bounded per-frame upload work.
- Upload is **budgeted per frame** (≈8 ms/frame of copies during loading):
  the loading screen keeps animating, no 300 ms freeze at the end.
- No locks between worker pool and render thread except the progress channel
  (§2.4) and the final `World` swap.
- A map is not interactive until upload completes (`Ready`); there is no
  partial-world rendering in v1. (Progressive reveal is a later nicety the
  chunk design already permits.)

### 13.3 Pool choice: rayon scoped tasks

**Recommendation: `rayon` scoped thread pool (`ThreadPool::scope` /
`par_chunks` on slices), one pool for the process.**

- Scoped tasks borrow the file blob and lump slices without `Arc` sprinkling;
  the scope join *is* the stage barrier — matches the job graph exactly.
- Work-stealing absorbs the unevenness (one huge displacement vs many tiny
  faces) that a static split would suffer.
- Cancellation via §2.4's `load_id` checks between chunks; scoped tasks are
  short (≤ face-range sized), so abandonment latency is milliseconds.
- A custom pool buys priority scheduling (interactive traces vs load) that
  v1 doesn't need; revisit only if load work starves input latency
  observably. Texture decode (§12.3) joins the same pool — one pool, no
  oversubscription surprises.

## 14. Debug and observability

### 14.1 Console commands

| Command | Args | Effect | Owner |
|---|---|---|---|
| `bsp_stats` | — | Print §14.2 stats block | world |
| `ent_dump` | `[classname]` | All entities (or per-class) to console | world |
| `r_drawleaf` | `0/1` | Highlight camera leaf's faces/chunks | world→renderer |
| `vis_show` | `off\|pvs\|clusters\|sky` | Colour chunks by PVS/cluster/sky partition | world→renderer |
| `mat_wireframe` | `0/1` | Wireframe world (renderer flag) | renderer (world supplies chunk set) |
| `mat_fullbright` | `0/1` | Unlit materials (renderer) | renderer |
| `show_fog` / `show_water` | `0/1` | EnvState / water-surface debug tint | world→renderer |
| `trace_test` | — | Cast hull traces forward/down from camera, print results | world |

Command *registration* is the app shell's; world provides handlers + the
`WorldStats` snapshot. `mat_wireframe`/`mat_fullbright` are listed because
the workflow needs them; their rendering is RENDERER.md's.

### 14.2 `bsp_stats` output (printed at every load; example layout)

Numbers below are **format examples**, not measurements [replace with real
values from the largest map on first run].

```
BSP d2_coast_…  version 20  86.4 MB  load 1.62 s (read 0.08 / geom 0.55 / props 0.31 / upload 0.24 …)
faces        148213   (nonconvex 0, dropped 2)      displacements   6311  (5k quads …)
surfedges    632940   edges 210077                  texinfos        412
materials    287      (water 41, detail-capable 96) lightmap pages  7 (styles used: 0,1,2,3)
leaf/nodes   9120 / 5402    clusters 1877  avg PVS 214
chunks       1248     tris resident 1_930_000       visible tris (spawn view) 182_400
props        static 4210 (512 unique models)  dynamic 118  physics 36
brush models 64        overlays 233   detail instances 84_120 (19 entries)
sky          name "sky_d2_coast_02"  3d: yes, camera scale 16, sky faces 9_840
occluders 40 (ignored v1)   areaportals 12 (ignored v1)
env          fog controllers 1  tonemap 1  color_correction 0  sun 1
memory est.  CPU resident 38 MB   GPU  ~410 MB (textures 260 MB)
```

### 14.3 F3 overlay spec

Toggle `F3`; fixed panel (renderer draws text, world fills):

- Map name, load time (total + slowest stage), FPS + frame ms (app-supplied).
- Camera: pos (Source units), yaw/pitch, leaf id, cluster id, PVS popcount.
- Last frame: chunks tested / visible / drawn, triangles resident / drawn,
  props drawn / faded / LOD histogram (collapsed to counts).
- Env state: fog start/end/colour, tonemap exposure, underwater Y/N.
- Trace (on demand, key `T`): last trace fraction/normal/model.
- Update at 4 Hz (text churn is not free); values still live.

```rust
pub struct WorldStats { /* everything above, plain data, no GPU handles */ }
impl World { pub fn stats_snapshot(&self, frame: &FrameInfo) -> WorldStats; }
```

## 15. Ordered implementation checklist (vertical-slice-first)

Each step ends with a screenshot comparison against retail HL2 from the same
camera (fixed pose in `d1_trainstation_01`), because several later steps are
invisible in a unit test and obvious in a frame.

1. **Flat-shaded world** (`d1_trainstation_01`, no textures/lightmaps).
   Loader+validation, surfedge walk, fan triangulation, chunking, PVS
   frustum draws, player trace movement. *Accept*: plaza proportions match;
   walk into walls stops; no holes from any spawn viewpoint; load < 2 s.
   *Broken if skipped*: everything downstream is built on wrong geometry.
2. **Textures.** Material resolution for all faces; UV1. *Accept*: textures
   unmirrored at correct scale/orientation on walls, ground, displacements-
   less areas; no purple checkerboard beyond logged missing-material count.
3. **Lightmaps** (style 0, then 1–3 animated styles if cheap).
   *Accept*: plaza reads lit-vs-shadowed like retail; `mat_fullbright`
   toggle proves the delta is lightmap, not texture. *Broken if skipped*:
   flat neon — the single biggest "not HL2" signal.
4. **Props** (`prop_static` first, then dynamic/physics as static).
   *Accept*: trainstation clutter present, right scale/facing/skin; fade
   pops absent at `fademindist`; lightingorigin cubemap mismatch absent.
5. **Displacements.** *Accept*: terrain/sand areas continuous with brush
   geometry (no cracks at edges — the classic failure: corner mismatch
   between disp grid and neighbouring face verts, visible as seams); normal
   smoothing present.
6. **Sky** (2D, then 3D extraction). *Accept*: skyline + clouds match
   retail from plaza and from a high view; no miniature-world artefact.
   *Broken if skipped*: black/flat sky kills every outdoor shot.
7. **Water.** *Accept*: station-adjacent water animated (renderer), eye
   dips below surface ⇒ fog switch with no pop; shoreline blends.
8. **Detail props/sprites.** *Accept*: ground texture tiling visibly broken
   up; counts in `bsp_stats` within 2× of density calibration target.
   *Broken if skipped*: §6.4 empty-plaza look.
9. **Overlays/decals.** *Accept*: signage/poster overlays flush on walls at
   grazing angles (no swimming/shimmer at 1 m); ground dirt decals present
   (displacement case accepted per §7.2).
10. **Fog/tonemap polish.** *Accept*: Citadel-distance haze matches retail;
    fog colour is tuned to meet the sky horizon (the 2D sky itself is unfogged);
    interior/exterior transitions lerp.

"Looks broken if skipped" summary, in damage order: lightmaps (3) > sky (6)
> displacements (5, seams/terrain) > fog/tonemap (10) > detail props (8) >
overlays (9) > water detail (7). Steps 1–4 are prerequisites, not polish.

## 16. Risks and open questions

Highest parity risks (things that will visibly not look like HL2 if done naively):

1. **Lightmap style/UV errors** — a flipped axis or wrong texel bounds makes
   lighting bleed across walls; everything looks "off" with no geometry bug.
   Mitigation: golden-image step 3 + `mat_fullbright` A/B built in from day 1.
2. **3D-skybox extraction heuristic** (§8.2) — wrong partition shows a
   miniature map in the sky or a missing skyline; both are screenshot-obvious
   but the fix may need a better rule than leaf-components.
3. **Displacement normals/diagonals + overlay-on-disp** (§3.3, §7.2) — faceted
   or seamed terrain and floating decals are the most likely "almost HL2"
   tells after lighting.

Open questions for the human / corpus verification (all marked
`[UNVERIFIED]` inline):

- Exact hull table (hulls 2/3 dims+eye heights) and epsilon (§11).
- Displacement diagonal flag encoding (§3.3); detail density units and
  material-vs-worldspawn precedence (§6.1); `sky_camera` rotation composition
  (§8.2); fog-controller association rule (§9.2); leaf min-dist-to-water
  lump-vs-derived (§10.2).
- Real budgets on the 86 MB map: chunk count, texture footprint, stage
  times — first `bsp_stats` run replaces every estimate in §2/§12.
- `d1_trainstation_01` as the reference map for golden screenshots: confirm
  spawn pose + a second interior pose before step 1.

## 17. References (Valve Developer Community wiki) and ground truth

Wiki pages were checked 2026-12-13 (the wiki serves a bot wall to fetchers;
URLs below confirmed via search index). Trust key: **high** = key lists /
FGD-derived facts we would code against after one corpus check; **medium** =
community-maintained, directionally right, verify numbers/structs in corpus;
**low** = stub, historical, or game-specific — background only.

| Topic | URL | Trust / use |
|---|---|---|
| BSP format, lumps, leaf/cluster/PVS overview | https://developer.valvesoftware.com/wiki/.bsp_(Source) | Medium-high for lump layout & visleaf/cluster model; reverse-engineered spec, not Valve-official — every struct still corpus-checked (FORMATS.md owns this) |
| Visleaf concept | https://developer.valvesoftware.com/wiki/Visleaf | Medium; useful mental model (enterable leaf = one cluster), thin on RLE encoding |
| VIS tool / PVS generation | https://developer.valvesoftware.com/wiki/VIS | Medium; compile-time flags only, encodes nothing we decode |
| Detail props (concept, `%detailtype`) | https://developer.valvesoftware.com/wiki/Detail_props | Medium; compile-time emission story — **superseded at runtime by `dprp`**, see §18.2 |
| detail.vbsp registry format | https://developer.valvesoftware.com/wiki/Detail.vbsp | Medium-low; compile-time input to VBSP, not shipped-map runtime data |
| `prop_static` | https://developer.valvesoftware.com/wiki/Prop_static | High for authored key list/defaults; runtime authority is the `sprp` game lump (§18.2), which VBSP writes from these entities |
| `env_fog_controller` | https://developer.valvesoftware.com/wiki/Env_fog_controller | Medium-high for keys; master-spawnflag + `fog_volume` selection confirmed in shipped code behaviour (§18.4), not in this page's depth |
| `env_tonemap_controller` | https://developer.valvesoftware.com/wiki/Env_tonemap_controller | Medium; key semantics fine, runtime values are per-map workloads (inputs), measure in corpus |
| `env_cubemap` | https://developer.valvesoftware.com/wiki/Env_cubemap | High for the entity; note shipped maps also carry cubemap *lump* samples (nearest-by-distance is what renderers use) |
| `sky_camera` | https://developer.valvesoftware.com/wiki/Sky_camera | Medium-high for origin/scale semantics; the view-transform rendering method is §18.4, not wiki |
| 3D skybox authoring | https://developer.valvesoftware.com/wiki/3D_Skybox | Medium; Hammer workflow + 1:16 scale convention, no rendering rules |
| 2D skybox | https://developer.valvesoftware.com/wiki/Toolsskybox | Medium; face naming/order background for §8.1 |
| `func_water_analog` | https://developer.valvesoftware.com/wiki/Func_water_analog | Medium; moving-water brush semantics, deprecated-`func_water` lineage |
| `func_water` (deprecated) | https://developer.valvesoftware.com/wiki/Func_water_(Source) | Low-medium; historical, explains why HL2 maps vary — still seen in older maps |
| `info_player_start` | https://developer.valvesoftware.com/wiki/Info_player_start | High; trivial but short — origin+angles are all we use (§18.1) |
| Clipnodes / collision | (no dedicated trustworthy page found) | **Low/none** — wiki has no authoritative clipnode page; trust `.bsp_(Source)` struct layout + SDK hull constants + corpus traces (§11). Flagged gap, not a citation |
| Source units / dimensions | https://developer.valvesoftware.com/wiki/Dimensions_(Half-Life_2_and_Counter-Strike:_Source) | Medium; 1 HU ≈ 1 inch + player-dimension tables, community-measured |
| Unit (stub) | https://developer.valvesoftware.com/wiki/Unit | Low; redirect-grade stub, cite Dimensions instead |

### 17.1 Ground truth: `bin\vbspinfo.exe` on real maps

Shipshipped with HL2 at `D:\SteamLibrary\steamapps\common\Half-Life 2\bin\vbspinfo.exe`.
It prints lump object counts/sizes and total triangle count — our `bsp_stats`
(§14.2) must reconcile with it before any budget in §2/§12 is believed.

```powershell
# exact command (PowerShell, paths quoted — spaces in install path):
& "D:\SteamLibrary\steamapps\common\Half-Life 2\bin\vbspinfo.exe" "D:\SteamLibrary\steamapps\common\Half-Life 2\hl2\maps\d3_citadel_02.bsp"
# smallest useful form, from bin\:
.\vbspinfo.exe ..\hl2\maps\d1_trainstation_01.bsp
```

Measured 2026-12-13 (this machine): `d3_citadel_02.bsp` is the 86.9 MB
largest map, but only **11,293 faces / 37,794 tris / 2,548 leaves** —
48.5 MB is `PAKFILE`, 16.5 MB lightdata (LDR and HDR listed separately).
`d1_trainstation_01`: 9,502 faces / 25,793 tris / 5,558 leaves / 22 overlays /
169 models / 4.3 MB PAKFILE (625 embedded per-face VMTs — see §18.6 correction
to §12.2). `d2_coast_09`: 341 displacements, 25,142 tris. **Corollaries**:
(a) face/triangle budgets in §12 were pessimistic by ~10×; (b) HL2 maps are
small enough that PVS-free world drawing is GPU-cheap (§18.6) — PVS is kept
for correctness (detail gating, lightmap subsets, sky), not survival;
(c) `vbspinfo` does **not** count `dprp`/`sprp` instances (shows `[variable]`),
so detail/static-prop counts come from parsing those game lumps ourselves.

### 17.2 Values relied on from memory — marked, with settling checks

| Value [all UNVERIFIED until checked] | Current assumption in this doc | Check that settles it |
|---|---|---|
| Detail-prop/sprite fade distance | Registry-level; wiki snippet suggests ~1200u default fade-out | In HL2: `r_drawdetailprops 0/1` toggle A/B walking a flat, measured straightaway (canals), screenshot every 100u until tufts vanish; confirm cvar exists via `cvarlist r_*detail*` first |
| Detail density units (§6.1) | Per-unit-area scaled by entry constant | Moot for shipped maps — `dprp` placements are pre-baked (§18.2); only needed for a fallback generator: count `dprp` instances per leaf area in corpus BSPs and fit the constant |
| `env_fog_controller` defaults (`fogmaxdensity`) | Assumed 1.0 (noclip code falls back to `'1'`) | Read shipped BSP entity dumps (our `ent_dump`): values authored per map are ground truth; default only matters for maps omitting the key |
| Fog start/end/`fogcolor2` use | Passed through, colour2 blending TODO | Screenshot-distance series in a foggy map (`d1_canals_*`) vs retail, toggling via a test map with controller removed |
| `sky_camera` scale default (§8.2) | 16 (1:16 convention) | Read `scale` key in shipped BSPs (`ent_dump`); noclip reads it per-entity with no fallback I found — absent key = NaN risk there, default ours explicitly |
| Prop fade defaults (§5.2) | ≤0 = disabled/infinite | Dump `sprp` fadeMin/Max per instance from corpus BSPs (file data, no in-game test needed); `fademindist` authored defaults from `prop_static` wiki/FGD |
| Hull 2/3 dims, crouch eye (§11.1) | SDK table from memory | In-game probes: stand/crouch vs known-clearance doorways in `d1_trainstation_01` with our `trace_test`; cross-check SDK `hull` enum at implementation time |
| Trace epsilon (§11.3) | 1/32u | Feel test only: wall-slide + step-up behaviour in our viewer vs retail at same doorway; no console readout exists |
| Sprite (`env_sprite`) fade behaviour | Renderer-later | `r_drawsprites 0/1` toggle comparison at distance in-game |

Rule going forward: any numeric default not present in a shipped BSP file
is `[UNVERIFIED]` in this doc and gets a settling check here before it is
hard-coded.

## 18. Cross-check against noclip.website

Source: https://github.com/magcius/noclip.website — TypeScript/WebGL2 viewer
(also WebGPU backends), MIT-licensed (Copyright 2018 Jasper St. Pierre; its
LICENSE note extends MIT to reverse-engineered portions). Files below read
at `src/SourceEngine/` on `main`, 2026-12-13, behaviour only — no code copied.
This section *revises* §§5/6/8/9/12 where noclip's shipped-map handling is
authoritative; the earlier text stands where marked AGREE.

### 18.1 `EntitySystem.ts` (~177 KB) — entity classes for rendering

**Verdict: DISAGREE with our §5 table in scope; AGREE on brush-model basics
with one correction. Overall: adopt their generic-fallback shape.**

What they do:

- One generic `BaseEntity` handles *every* classname: parses `model`
  (`*N` ⇒ BSP brush model, `.mdl` ⇒ studio model, `.vmt/.spr` ⇒ sprite),
  `origin`, `angles`, `rendercolor/renderamt/rendermode`, `targetname`
  (lowercased), `skin`, `startdisabled`, animation fields, and `on*` output
  strings; registers common inputs (`enable/disable/kill/skin/setparent…`).
  Unknown classes still render their model through this fallback, except a
  small hide-list (`func_clip_vphysics`, `func_smokevolume`, `func_nav_*`).
  Dedicated subclasses exist only where behaviour differs.
- Correction to §5.1: brush-model index comes from the entity's explicit
  `model "*N"` key (VBSP writes it), **not** encounter order. Our
  `[UNVERIFIED]` encounter-order rule is withdrawn.
- `prop_static` has **no dedicated class at all** — static props come from
  the `sprp` game lump (§18.2). `prop_dynamic`/`prop_physics` likewise have
  no dedicated classes: the generic path loads the `.mdl`, plays sequences
  (`defaultanim`, `setanimation` inputs, playback rate), i.e. they
  **animate**. Our "render static at initial pose" is a v1 scope cut, not
  parity — noclip proves animated studio props are cheap once the model
  loader poses bones. Still acceptable for step 1–4 of §15; scheduled, not
  dismissed.
- Brush entities with real spawn behaviour we had flatlined: `func_door`,
  `func_door_rotating`, `func_movelinear` (linear/angular travel from
  `movedir/startposition/movedistance/speed` + open/close inputs),
  `func_rotating` (start-on/backwards/axis spawnflags, accel curves),
  `func_tracktrain` (path trains), `func_monitor`. They move by updating
  the model's matrix only — geometry is never rebuilt. **This is the cheap
  shape for our later door work**: per-model matrix + separate chunk
  (§3.4 already isolates brush models). For v1 spawn-pose remains fine.
- `sky_camera`: reads `scale` verbatim, records its leaf's `area`, builds
  matrix `S(scale)·T(−origin)`, and parses its *own* fog keys scaled by
  `1/scale`. No partition/extraction — sky rendering is a view transform
  (§18.4). **DISAGREE with §8.2 extraction heuristic: replace it.**
- `info_player_start`: registered as a bare class, no positioning logic
  (their camera is a free-fly viewer camera). **THEY-SKIP-IT for spawn**;
  we still use first `info_player_start` for the viewer start pose — free
  win, keep ours.
- Water brushes: no `func_water_analog` class (only `water_lod_control`,
  which sets global cheap-water distances). Water identification lives in
  BSP/material handling (§18.3), **AGREE-ish with §10** but entity-level
  tagging is unnecessary for shipped maps.
- Fog/colour selection — the class we **omitted entirely**: a synthetic
  `player` entity (`!player`) tracks fog/colour-correction. Rule: master
  controller = first `env_fog_controller`, overridden by any with the
  IsMaster spawnflag; a `fog_volume` brush containing the player origin
  overrides with its own controller + colour correction; `setfogcontroller`
  input can force one. Same master logic for `color_correction`.
  **Our §9.2 "nearest controller" approximation is wrong — adopt master +
  `fog_volume` point-containment.** This is the top wrongly-excluded class:
  `fog_volume` (point entity? brush — containment via its model AABB/query).
- `env_tonemap_controller`: input-driven writes into a global tonemap
  params struct (bloom scale, auto-exposure min/max, rate, percent target…);
  spawn-key reading is thin/absent in what I read — treat corpus BSP values
  as the source, per §17.2.
- Visibility for entities: `checkVisible` = frustum on render-bounds AABB
  **and** PVS test via leaves overlapping that AABB (queryAABB, §18.3) —
  same union-of-leaves idea as our chunk clusters (§3.4), per entity.
  Entities without bounds (particles etc.) always pass.
- Areaportals: `func_areaportalwindow` exists but explicitly does not
  implement areaportals (hides its target entity). Occluders: **no code
  found — THEY-SKIP-IT**, matching our §4.3 v1 call. Static PVS-only
  culling is the proven viewer approach at HL2 scale.
- A full I/O runtime exists (logic_*, math_*, triggers, outputs queue) —
  far beyond viewer scope; we need only `logic_auto`-class spawn-time
  effects that alter fog/tonemap/visibility state (e.g. `SetFogController`
  on spawn). Note one bug-shaped detail not to emulate: their code parses
  `onuser1` four times for user1–4 outputs. Our parser stores raw strings;
  behaviour is ours to define.

### 18.2 `StaticDetailObject.ts` — detail props, sprites, static props

**Verdict: DISAGREE with §6 (our runtime generation). This file changes
the plan most. AGREE with per-leaf grouping; THEY-SKIP-IT for cross/tri
shapes, non-vertical sprites, and model-detail scale.**

- Runtime detail placement is **pre-baked by VBSP into the `dprp` game
  lump** (v4): dictionaries (model names; sprite sub-rects as
  half-width/height/texcoords) + per-instance records (pos, rot angles,
  dict index, **leaf index**, baked RGBExp32 lighting colour, lightstyles,
  sway amount, shape angle/size, orientation enum, type enum, scale).
  There is no density table, no `$detail` lookup, no random sampling at
  runtime — `detail.vbsp`/`%detailtype` are compile-time only (wiki §17
  agrees). **Revision to §6: consume `dprp` as authoritative for shipped
  maps; generation from surfaces is demoted to a fallback for maps lacking
  `dprp`.** This also deletes the §6.1 precedence question for HL2 retail.
- Rendering is grouped **per leaf** (one renderer per leaf that has
  details), gated by the live-leaf set (§18.3) — same granularity instinct
  as our chunks. Sprite material for a leaf is the single
  `worldspawn.detailmaterial` (default `detail/detailsprites`).
- Sprites: only `SPRITE` + `SCREEN_ALIGNED_VERTICAL` is implemented —
  upright billboards yaw-facing the camera, anchored at bottom-centre.
  Per frame on CPU: sphere-frustum cull per sprite, sort far→near, rebuild
  a dynamic vertex buffer. Cross/tri shapes and plain screen-aligned
  sprites are TODO/skipped — acceptable v1 gaps, count them in stats.
  Parsed-but-unused in the paths I read: sway amount, model-detail scale.
- Model details: one studio-model instance **per placement** (not
  instanced) — simple, wasteful, fine in a browser at HL2 counts; our
  instanced bucket (§6.2) stays better on native. Their baked per-instance
  lighting colour feeds material params directly.
- No per-instance LOD-distance field exists in `dprp`; fade is a
  material/registry property (compile-time), culling is leaf-PVS +
  frustum. Our §6.2 fade-per-instance from entry params is likewise
  demoted to the fallback generator only.
- Static props (`sprp` game lump, versions 4–11 handled): authoritative
  list with pos/rot, model-dict index, **leaf list** (global leaf-list
  slice — PVS test is per-prop against those leaves, no AABB query),
  skin, fade min/max, flags (`USE_LIGHTING_ORIGIN`, `NO_SHADOW`,
  `SCREEN_SPACE_FADE`, …), lighting origin (flag-gated, else model
  illum-position transformed), per-prop static-lighting file
  `sp_<index>.vhv` / `sp_hdr_<index>.vhv` (their comment: static lighting
  1 only, not SL3). Scale is read only for newer BSP21+ `sprp` v≥11 —
  HL2 (BSP20) static props are scale 1 in their path, matching §5.2's
  caveat. **Revision to §5: `sprp` instances are the render list;**
  `prop_static` entities remain for `ent_dump`/provenance. Fade values are
  parsed (application inside their studio/material layer).

### 18.3 `BSPFile.ts` — chunking, batching, PVS, water data

**Verdict: they DO use PVS (our §4 stands, simplified). DISAGREE with
§3.4 spatial cells as *necessary* — their merged-surface + live-leaf
gating is simpler and sufficient at measured HL2 sizes (§17.1).**

- Geometry: **one global vertex/index buffer for all models**, faces
  sorted by texture name and merged into surface runs on
  `(texName, lightmap packer page, model)` equality; translucent faces
  never merge (centre computed for sort). Per-face records keep
  index range, surface index, plane, bbox, overlay list — same
  `FaceRecord` idea as §3.5, leaner.
- Per frame: traverse the node tree (node-bbox frustum prune) collecting
  **live faces** from leaves passing PVS-cluster + leaf-frustum tests;
  map live faces → live surfaces (+ their overlays); draw each live
  surface whose merged bbox passes frustum. Culling granularity = bitset
  leaf for *inclusion*, whole material-run for *draw* (overdraw bounded by
  run size; runs are page-split, so bounded in practice).
- Brush submodels (1..n): drawn whole-model when entity-visible (model
  bbox frustum + entity PVS test §18.1), each of their surfaces
  frustum-tested. No per-leaf PVS for submodels. **AGREE** with our
  per-model chunks, minus spatial cells.
- PVS decode: all rows decompressed up front to bitmaps; row offset 0 ⇒
  all-visible. At HL2 cluster counts this is nothing (§12) — our lazy-row
  cache is fine too; upfront is simpler. Their `calcPVS` (Main.ts) also
  handles cluster `0xFFFF` ⇒ fallback-all, exactly our §4.1, and can
  *union* a parent view's PVS (reflection/sky views) — adopt the union
  trick for water reflections later, free.
- Normals: brush faces use the `VERTNORMALS` lump per-vertex normals, not
  the plane normal (**DISAGREE §3.1** — stored vertnormals are what the
  compiler emitted; adopting them costs nothing and matches their
  lighting). Displacements: they **recompute** smooth normals from grid
  positions and ignore stored `DispVert` normals (**DISAGREE §3.3** —
  recompute crosses smoothing-group seams; keep stored normals, A/B on
  `d2_coast_09`'s 341 displacements, §17.1). Fan triangulation from
  prim indices when present, else fan — **AGREE §3.2**.
- Displacement faces are **not** reliably in leaf face lists: they patch
  membership by AABB query into leaves. **Adopt** — this was a hole in
  §3.4's LEAFFACES-union story for displacements specifically.
- Overlays: built **per triangle** of the already-built mesh — project the
  triangle to the overlay plane, clip the overlay quad against the
  triangle, project back +0.1u along normal, lightmap UV by barycentrics.
  This handles displacement-backed overlays correctly, dissolving §7.2's
  pitfall for the common cases. **Adopt per-triangle overlay construction;
  drop the planar-lift v1.** Runtime decals use the same machinery.
- Water: `LEAFWATERDATA` lump parsed (`surfaceZ`, `minZ`, surface material
  via texinfo); per-leaf index into it; underwater lookup searches **live
  leaves** (both tree children) for the first water record — not just the
  camera leaf. **Adopt the lump** instead of §10.2's derived distance;
  keep eye-contents test as the state definition.
- Loader: synchronous whole-file parse on the (JS) main thread, per-lump
  LZMA decompression where flagged, game-lump (`dprp`/`sprp`) extraction,
  PAKFILE zip parse, cubemap + worldlight fixups. No streaming.

**PVS-free viability, quantified:** measured HL2 totals are 25k–38k tris
per map (§17.1) with ≤ ~150 unique materials-runs per page/model split —
drawing everything frustum-culled by merged surface would cost a few
hundred draws and trivial vertex load on any modern GPU. So PVS-free is
*viable as a fallback* (spectate, sky view, cluster −1) and even as a
simplification — but PVS also gates detail leaves, lightmap updates, and
the sky view, and costs <0.2 ms (§4.2) at ≤7.5k leaves. **Keep PVS; drop
the spatial-cell requirement to optional** — i.e. adopt their
live-face→live-surface gather over our 1024u cells, keep cell AABBs only
if profiling on canals/coast maps wants finer frustum rejects. This is a
simplification of §3.4, recorded here rather than rewritten there.

### 18.4 `Main.ts` / `Scenes_HalfLife2.ts` — views, skybox, load ordering

**Verdict: DISAGREE §8.2 (view-transform beats extraction). AGREE load-all
shape; DISAGREE main-thread parse (native workers stay).**

- Views: main + sky views per renderer. Sky view = main view premultiplied
  by `sky_camera` matrix `S(scale)·T(−origin)`; PVS computed from the
  transformed camera position inside the sky area (fallback=false ⇒ skip
  sky if no PVS there); fog = sky_camera's own fog keys (start/end divided
  by scale); render mask = world spawn + static props only (entities in
  sky skipped, their TODO). 2D skybox drawn first into its own depth
  pass, then 3D sky, then main. **No geometry extraction, no partition
  heuristic — the same live-set gather in transformed space decides.**
  Replace §8.2 with this; keep §8.1 and the static-only policy (theirs is
  static-props-only in sky, entities excluded — close enough).
- Fog per frame comes from the `player` entity state (§18.1: master /
  `fog_volume` / setfogcontroller), filled into the view; sky view gets
  sky_camera fog. Cheap-water distances are globals from
  `water_lod_control`. Nearest `env_projectedtexture` (or viewer
  flashlight) becomes the single projected-light shadow view — renderer
  territory, noted for completeness. `point_camera` entities get their
  own view renderers (camera textures) — out of viewer scope.
- Load order (`Scenes_HalfLife2.createScene` + `Scenes.createScene`):
  mount `hl2_textures`+`hl2_misc` packages once (cached across maps) →
  fetch BSP bytes (loose file in their web extraction,
  `HalfLife2_2024/hl2/maps/<id>.bsp`; cached per path) → synchronous
  `BSPFile` parse → **add BSP PAKFILE to the filesystem** → bind first
  cubemap → construct renderer (upload one big buffer, spawn entities,
  spawn sprp props, spawn per-leaf detail renderers; materials/models
  bind **async**, entities sit in `FetchingResources` until loaded,
  unloaded materials simply don't draw that frame) → build 2D skybox
  renderer from `worldspawn.skyname`.
- Versus §2/§13: ours is worker-parallel with budgeted upload and
  all-textures-up-front (§12.3). Theirs is load-all for geometry,
  on-demand-with-gating for materials/models. **Adopt two things**:
  (1) PAKFILE registered before any material bind (§18.6 — ordering bug
  otherwise); (2) package mounts + parsed-map cache across map switches
  (our §12.3 cache analogue). Keep our threading/progress; their
  main-thread parse is a JS constraint, not a model.

### 18.5 `Materials/WorldLight.ts` — world-light consumption

**Verdict: AGREE with §5.2's lighting-origin direction, much more
concrete. World must hand over: worldlights, leaf ambient samples,
cubemap list, and a spawn-time light cache per prop/entity.**

- Inputs (parsed in BSPFile): `WORLDLIGHTS`/`_HDR` records (pos, intensity,
  normal, attenuation, style, type; radius *derived* by solving falloff
  when 0 — replicate that fixup or lights get wrong range), leaf ambient
  lighting lumps (per-leaf ambient-cube samples, HDR/LDR variants),
  cubemap lump (pos + `maps/<map>/c<x>_<y>_<z>[.hdr]` naming).
- `LightCache` is built **once per prop/entity at spawn** from its
  lighting origin: point-leaf lookup → ambient cube interpolated over
  that leaf's samples (inverse-square weights; 1-sample fast path) →
  top-4 worldlights ranked by intensity × distance-falloff ×
  angle-falloff (NTSC-grayscale intensity), losers folded into the
  ambient cube; lights already in the ambient cube skipped when leaf
  ambient exists. Nearest cubemap by squared distance (linear scan).
  Styles scale intensity at uniform-fill time via a style-intensity
  table (dynamic lightstyles plumbing the renderer must expose).
- Shader consumption: ≤4 lights as uniforms; surface lights become
  180° spots, skylight directional, spot cones use stopdot/stopdot2/
  exponent. **THEY-SKIP-IT**: occlusion/shadow raycasts (skylight is a
  flat 0.1 multiplier hack "until we can do a raycast"), surface-light
  owner/texinfo, cubemap blending (nearest only; scenes bind cubemap[0]
  as the local cubemap).
- For us: this is renderer-adjacent but the *data* is world's — expose
  `World::light_cache_at(pos) -> LightCacheData { ambient_cube[6],
  lights[4], cubemap }` computed at prop spawn (§5.2's
  `lighting_origin` leaf resolves here, in full). Cache at load = zero
  per-frame cost, matches §13. Known wart they document: a prop can sit
  outside its leaf bbox by fp rounding (`d2_coast_01`) — our point-leaf
  lookup must tolerate near-boundary origins (it returns *a* leaf anyway).

### 18.6 Corrections register (what this cross-check changes above)

1. **§5/§6 (biggest):** shipped HL2 maps carry pre-baked `dprp` (detail
   placements) and `sprp` (static props + leaf lists + fade + flags) game
   lumps. Consume them; entity-lump generation is fallback-only.
2. **§12.2 is wrong for HL2:** `PAKFILE` is **not** empty on retail maps
   (4.3 MB / 48.5 MB measured, §17.1) — it holds per-face generated VMTs
   the world material lookup needs. Parse the zip, register before
   material bind (noclip order §18.4), keep the file resident only as a
   name→bytes VFS (decompress entries on demand). Ignoring it = missing
   materials checkerboard on exactly the maps we target.
3. **§8.2:** delete leaf-partition extraction; use sky view-transform +
   PVS-in-sky-area (§18.4). Simpler and correct by construction.
4. **§9.2:** fog/colour selection = master controller (IsMaster spawnflag)
   overridden by containing `fog_volume`; nearest-controller heuristic
   withdrawn (§18.1).
5. **§3.4:** spatial cells demoted to optional; adopt live-face gather →
   merged-surface draw (§18.3). PVS kept (gates details/lightmaps/sky),
   PVS-free kept as fallback mode (viable: ≤38k tris/map measured).
6. **§3.1/§3.3:** brush normals from `VERTNORMALS` lump (adopt);
   displacement normals: A/B stored-vs-recomputed on `d2_coast_09`
   before deciding (their recompute loses smoothing seams in principle).
7. **§7:** per-triangle overlay construction replaces planar-clip v1
   (§18.3). **§10.2:** use `LEAFWATERDATA` lump (adopt).
8. **§5.1:** brush-model index from explicit `model "*N"` key; generic
   fallback renders any entity with a model; animated
   `prop_dynamic`/`prop_physics` and moving `func_door`/`func_rotating`
   are scheduled scope, proven cheap (matrix-only) by §18.1.
9. Budgets (§2/§12) shrink: faces ~10k, tris ≤38k, leaves ≤7.5k on the
   largest measured maps — load/upload targets get easier; texture/PAKFILE
   bytes dominate instead. Update `bsp_stats` expectations from §17.1
   measurements at first run.
