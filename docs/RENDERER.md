# Renderer — GPU Architecture (wgpu)

- **Status:** draft v0.1
- **Owner:** renderer agent
- **Last updated:** 2026-12-13
- **Scope:** Phase 1 map viewer only: load a Half-Life 2 (20th Anniversary,
  BSP v20/21) map, walk around it, visual parity with Source 1. No gameplay,
  no dynamic entities, no shadow maps. Desktop Windows/Linux/macOS.
- **Assumed wgpu version:** `wgpu = "31.0"` (31.0.0 cut 2026-12-04; 31.0.1 on
  crates.io at time of writing). All API/feature claims below are against
  31.0.x unless marked `[UNVERIFIED]`. Re-check before pinning in `Cargo.toml`;
  wgpu breaks API roughly quarterly.
- **Content source:** user-owned HL2 install, e.g.
  `D:\SteamLibrary\steamapps\common\Half-Life 2`. No content is shipped.

## Vocabulary (shared with sibling docs)

| Term | Meaning here |
|---|---|
| world | Static BSP geometry: brush faces + displacements. |
| surface | One BSP face, or one (material, leaf-chunk) run of faces. |
| material | A VMT (with its VTF textures), resolved to one PipelineKey + one material bind group. |
| lightmap page | One 1024² (or 2048²) atlas page of baked luxels. |
| luxel | One lightmap texel for a face; 4th byte / direction where present. |
| leaf | BSP leaf (PVS cell). Camera leaf + cluster visibility drives culling. |
| prop | A `.mdl` model instance placed by an entity (`prop_static` in v1). |

---

## 1. Assumed baseline

### 1.1 Targets

| Item | Decision |
|---|---|
| Backends | DX12 (Windows), Vulkan (Windows/Linux), Metal (macOS). No OpenGL/GLES/WebGPU/wasm target in v1; do not pay downlevel tax for them. |
| Reference GPU | GTX 1660 (6 GB), RX 6600 (8 GB), Apple M1/M2 (8–16 GB unified). Design must hold 60 fps on the 1660. |
| Resolution / aspect | 1920×1080 (16:9) primary, 1920×1200 (16:10) supported. Render scale = window pixels, capped at 1.0 in v1. |
| Frame budget | 16.6 ms @60 Hz. GPU ≤ ~11 ms, CPU frame ≤ ~5 ms (see §12). |
| Swapchain colour | SDR only in v1 (`*UnormSrgb`, see §7.4). HDR swapchain is a presentation-mode decision deferred (§1.3), scene is HDR internally regardless. |
| Colour space (internal) | Linear working space, `Rgba16Float` scene target. This is a *storage* choice, not Source parity: Source blended and gamma-corrected differently (§7.4). |

### 1.2 wgpu feature/limit requirements (31.0.x, verified 2026-12-13)

Request `Limits::default()` as the base and raise only what is listed.
Requesting limits above the adapter panics, so probe `adapter.features()` /
`adapter.limits()` and degrade feature-by-feature. Anything marked
"optional" must have a working fallback path compiled in.

| Need | wgpu surface | Requirement | Notes |
|---|---|---|---|
| Bind groups | `Limits::max_bind_groups` | ≥4 (default 4) | We use exactly 4 (§5). Do not design a 5th. |
| Bindings/group | `max_bindings_per_bind_group` | default 1000, we need ≤32 | Non-issue. |
| Dynamic uniforms/layout | `max_dynamic_uniform_buffers_per_pipeline_layout` | default 8, we need 1 | Group 2 dynamic offset (§5). |
| Texture array layers | `max_texture_array_layers` | default 256; request up to 2048 if adapter offers | Lightmap pages are layers of one array texture (§5); >256 pages is the only reason to raise this. Fallback: second array texture (§5.2). |
| Texture dimension 2D | `max_texture_dimension_2d` | default 8192 | Cubemap atlas 2048², lightmap pages 1024/2048². Fine. |
| Binding arrays for textures | `Features::TEXTURE_BINDING_ARRAY` | **Optional, not required v1** | Native-only. DX12 at Resource Binding Tier 3, Vulkan with descriptor indexing, Metal with MSL ≥2.0 (large arrays need argument-buffer Tier 2 / macOS 13+ class hardware). Default-without-feature limit for binding-array elements is 0; with the feature ≥500,000. Deferred (§13). |
| Partially bound arrays | `Features::PARTIALLY_BOUND_BINDING_ARRAY` | Optional | Vulkan/DX12 only per wgpu docs; Metal support `[UNVERIFIED]` in 31.0. Another reason bindless is not core (§5.3). |
| Timestamp queries | `Features::TIMESTAMP_QUERY`, `TIMESTAMP_QUERY_INSIDE_PASSES` | Optional (§12) | Pass-boundary timestamps generally available. **In-pass timestamps are not available on Apple GPUs** (Metal on AMD/Intel only, per wgpu docs). Fall back to encoder-boundary writes between passes, and to CPU timing on Apple Silicon. |
| Immediates (ex-push-constants) | `Features::IMMEDIATES`, `PipelineLayoutDescriptor::immediate_size`, `RenderPass::set_immediates` | Optional fast path only | `PUSH_CONSTANTS` was renamed to immediates in wgpu 29–30. Expected sizes: DX12 128 B, Vulkan 128–256 B, Metal up to 4096 B. **Portable WebGPU has no push constants** and wgpu's immediates are still settling (DX12 root-signature DWORD budget is shared with descriptors). v1 design must not depend on them (§5.4). |
| Pipeline cache | `Features::PIPELINE_CACHE`, `Device::create_pipeline_cache`, `util::pipeline_cache_key` | Optional | Documented/implemented on Vulkan; treat DX12/Metal as `[UNVERIFIED]`. Never let cache absence block startup (§11.5). |
| Multi-draw indirect count | MULTI_DRAW_INDIRECT_COUNT-class features | **Not used** | DX12/Vulkan only, absent on Metal. Plain `draw_indexed` loop in v1 (§4.5). |
| Indirect first instance | `INDIRECT_FIRST_INSTANCE` | Optional | Reported on all three native backends; used only if indirect draws are adopted later. |
| Compressed textures | `TextureFormat::Bc1/Bc2/Bc3/Bc4/Bc5/Bc6h/Bc7…` | Required at runtime-check level | VTF DXT1/3/5 decode to BC1/2/3 core formats. Check `get_texture_format_features` per format; fall back to CPU-decompressed `Rgba8UnormSrgb` upload if a format is not texture-compressed-capable on the adapter. |
| Renderable/depth/filterable core formats | `Rgba16Float`, `Depth32Float` | Required core | No feature requests needed. Depth texture is sampled by water (§9) — `Depth32Float` is sampleable as a depth texture in core WebGPU/wgpu. |
| Anisotropy | `SamplerDescriptor::anisotropy_clamp` | Request 8, accept less | Probe; if validation rejects on a backend, clamp to adapter max. `[UNVERIFIED]` uniformity across wgpu 31 backends — smoke-test per backend (§11). |
| MSAA | `sample_count` 1 (core), 4 (core) | 1 required, 4 optional setting | §3.5. |

Minimum viable adapter: any DX12 Tier≥2 / Vulkan 1.1+ / Metal Apple6+
device that satisfies the default limits. Integrated GPUs (Intel Iris Xe,
M1) should work at 1080p with the budgets in §12, but the *guaranteed*
target is the reference list in §1.1.

### 1.3 HDR swapchain — deferred, seam preserved

wgpu 30+ exposes explicit surface colour spaces
(`SurfaceConfiguration::color_space`, `Surface::get_capabilities().format_capabilities`,
e.g. `ExtendedSrgbLinear` on `Rgba16Float` (scRGB, native only),
`Bt2100Pq` on `Rgb10a2Unorm` (HDR10)). `SurfaceColorSpace::Auto` never
picks HDR. v1 presents SDR (`Auto` + first `*UnormSrgb`) and the tonemap
pass (§3) is the single place that would later branch on colour space.
Do not scatter HDR assumptions into scene passes.

---

## 2. Pipeline choice: plain forward

### 2.1 Decision

**Single-pass forward rendering.** One opaque pass shades world, props
and 3D sky directly against the baked lightmaps; one translucent pass
follows. No G-buffer, no light-volume/cluster pass, no visibility buffer.

The architectural bet of this whole document: **Source's lighting is
already baked into the lightmap and the per-face cubemap**. There is no
per-pixel dynamic light evaluation for the world in v1, so every
deferred/forward+ benefit (many dynamic lights, shadow maps) is absent,
while every deferred cost (G-buffer bandwidth, tile-memory flushes on
Metal, extra passes) is present.

### 2.2 Tradeoff table

| Criterion | Deferred (G-buffer + lighting pass) | Forward+ (tiled/clustered) | Visibility buffer (SW raster in compute) | **Forward (chosen)** |
|---|---|---|---|---|
| Dynamic lights | Good | Good | Good | None in v1 — fine |
| Shadow maps | Natural | Natural | Hard | Not needed: baked (§13) |
| Baked lightmap fit | Poor: albedo/luxel must be packed into G-buffer then multiplied back out | Poor: same, plus cluster setup | Poor | **Exact: sample once, multiply, done** |
| Bandwidth @1080p on GTX 1660 / M1 | G-buffer ~64–96 B/px traffic + lighting read | Cluster build + light read | Material-ID buffer + fetch | HDR colour + depth only; cheapest |
| Tile-based Metal | G-buffer forces tile flushes, expensive | Compute passes cheaper but still flushes | Compute-friendly | **Single pass is TBDR-friendly** |
| Translucency / alpha-test / decals | Extra lighting-pass special cases | Normal forward rules after | Normal forward rules after | **Native, Source-like order** |
| Water refraction (needs scene copy) | Copy G-buffer or lit result | Copy lit result | Copy lit result | **Copy lit result (§9)** |
| MSAA | Awkward (resolve G-buffer) | Same as forward | Awkward | Trivial or none (§3.5) |
| Draw calls | Same | Same | Indirect-friendly | Same; batched by material (§4) |
| Implementation risk in wgpu | Medium | High (compute culling, barriers, limits) | Very high (WGSL rasteriser, no mesh shaders assumed) | **Low** |

### 2.3 Why not forward+ "just in case"

Forward+ only pays when the number of *dynamic* lights per pixel is high
and unpredictable. v1 has zero dynamic lights on the world (baked) and
at most one directional (`light_environment`) on props. Adding cluster
culling would be machinery with no workload to amortise it. If a future
phase adds dynamic point lights to props, forward+ can be layered onto
the prop pass only, without touching the world pass. Deferred/visibility
would require rewriting the world pass; forward does not.

### 2.4 Consequences accepted

- Opaque overdraw is paid in full (no depth prepass by default, §3.4).
  Mitigated by PVS/chunk culling (§4.4) and small fragment cost.
- Translucent sorting is CPU painter's sort (§3.3).
- No per-pixel dynamic GI of any kind. Non-goal.

---

## 3. Frame graph

### 3.1 Pass order (one command encoder per frame)

Logical passes; several merge into one `RenderPass` where stated.
Attachments follow §3.2.

```
frame start (CPU)
  cull: camera leaf -> PVS leaves -> visible chunks/props/decals/water (§4.4)
  upload: frame uniform (group 0), style colors, group-2 ring slices (§5)
        |
 [1] OPAQUE ----------------------------------------------------------+
 |   single render pass, depthWrite=on, blend=none                   |
 |   1a world chunks (lightmapped / transition / unlit opaque)       |
 |   1b props (vertex-lit / phong, instanced by model+material)      |
 |   1c alpha-tested surfaces (same pass, discard; depthWrite=on)    |
 |   1d 3D skybox geometry (sky vertex transform, depthWrite=on)     |
 +-------------------------------------------------------------------+
 [2] DECALS / OVERLAYS ----------------------------------------------+
 |   depthTest=on (offset toward camera), depthWrite=off             |
 |   decal-modulate quads + lightmapped decals, after all opaque     |
 +-------------------------------------------------------------------+
 [3] 2D SKY ----------------------------------------------------------+
 |   fullscreen cube, depthCompare=LessEqual, depthWrite=off         |
 |   fragments survive only where depth == far (no opaque drew)      |
 +-------------------------------------------------------------------+
 [4] SCENE COPY (only if any visible water/refract surface) --------+
 |   copyTextureToTexture: sceneHdr -> refractSnapshot               |
 |   copyTextureToTexture: sceneDepth -> depthSnapshot               |
 +-------------------------------------------------------------------+
 [5] TRANSLUCENT -----------------------------------------------------+
 |   back-to-front CPU sort; depthWrite=off, depthTest=on            |
 |   water, glass, translucent props, refract materials              |
 +-------------------------------------------------------------------+
 [6] VIEWMODEL / HANDS (later phase, placeholder) -------------------+
 |   cleared depth, drawn last in tools; skipped in v1               |
 +-------------------------------------------------------------------+
 [7] TONEMAP + OUTPUT ENCODE ----------------------------------------+
 |   fullscreen triangle: HDR -> swapchain texture                   |
 |   fog already applied in scene passes; correction here (§7.5)     |
 +-------------------------------------------------------------------+
 [8] UI --------------------------------------------------------------+
 |   LoadOp::Load on swapchain; egui/debug overlay; sRGB space       |
 +-------------------------------------------------------------------+
frame end: submit, timestamp resolve (every N frames, §12)
```

Ordering rationale, including deviations from the naive list:

- **Sky (2D) after opaque, before translucent.** With
  `depthCompare=LessEqual` and a cube pushed to the far plane, the sky
  only paints pixels no opaque surface touched (depth still 1.0). If it
  ran *after* translucent, glass/water (which do not write depth) would
  be painted over by sky. If it ran first with depth writes on, every
  wall would overdraw a full-screen sky fragment — pure waste.
- **Decals before sky:** decals sit on opaque surfaces, so sky pixels
  (depth test against the world depth) cannot cover them either way;
  before-sky keeps the "decal uses world depth" invariant obvious.
- **3D skybox inside opaque (1d):** it is real occluding geometry (with
  its own scaled transform, §10.2) and must write depth before decals
  and translucent test against it.
- **Copy between opaque and translucent:** refracts must see the fully
  lit opaque+sky scene but *not* other translucent surfaces (matches
  Source: the refract render target is built before transparent sorting,
  and translucent objects do not appear in each other's refraction).
- **Tonemap is a real pass, not a swapchain format trick:** Source
  applies tonemap + gamma before UI (§7.5); UI must not be tonemapped.

### 3.2 Attachments and formats

| Resource | Format | Size | Usage | Lives in |
|---|---|---|---|---|
| `sceneHdr` | `Rgba16Float` | window | RENDER_ATTACHMENT, COPY_SRC | passes 1–5, read by 7 |
| `sceneDepth` | `Depth32Float` | window | RENDER_ATTACHMENT, COPY_SRC, TEXTURE_BINDING (snapshot only) | passes 1–6 |
| `refractSnapshot` | `Rgba16Float` | window | COPY_DST, TEXTURE_BINDING | pass 4 → 5 |
| `depthSnapshot` | `Depth32Float` | window | COPY_DST, TEXTURE_BINDING (depth sample) | pass 4 → 5 |
| swapchain texture | `Bgra8UnormSrgb` / `Rgba8UnormSrgb` (caps order) | window | RENDER_ATTACHMENT | passes 7–8 |
| lightmap atlas | `Rgba8Unorm` (LDR) or `Rgba16Float` (HDR) | 1024²×pages array | TEXTURE_BINDING | group 0 (§5) |
| cubemap atlas | `Rgba8UnormSrgb` (LDR) / `Rgba16Float` (HDR) | 2048² 2D packed tiles | TEXTURE_BINDING | group 0 (§5) |
| material textures | BC1/2/3 (`*UnormSrgb`) or `Rgba8UnormSrgb` | per VTF | TEXTURE_BINDING | group 1 (§5) |

Clear values: `sceneHdr` clear `(0,0,0,1)` with `LoadOp::Clear` on
pass 1 only; `sceneDepth` clear `1.0`. Passes 2–6 use `LoadOp`. Depth
clear of 1.0 is load-bearing for the sky trick (§10.1).

wgpu notes: `copyTextureToTexture` between same-format textures needs
no staging buffer. Sampling `sceneDepth` *directly* in pass 5 is not
allowed (same texture render-attachment + binding in overlapping
passes is a validation error across passes in one encoder only if
usages overlap within a pass; the snapshot copy sidesteps this and is
the portable pattern). Depth-as-texture sample type is `depth`:
`texture_depth_2d`, compare sampler not needed (we need raw depth for
linearisation, §9).

### 3.3 Sorting rules

| Pass | Order |
|---|---|
| Opaque world | Arbitrary within a material chunk. Chunks sorted by material, then by chunk-centre distance front-to-back (helps early-z reject). |
| Opaque props | By (model, material) to maximise instanced runs; front-to-back within a run is irrelevant (instanced draw is one call). |
| Decals | Any order vs each other except stacked decals on the same surface: sort by surface distance. DepthWrite off means coplanar decals z-fight at the offset distance; Source has the same behaviour. |
| Translucent | Strict back-to-front by surface centroid view depth. Water surfaces are single large quads/displacements: sort per-surface, not per-vertex. |

### 3.4 Depth prepass: rejected for v1 (revisit trigger)

A depth-only prepass for opaque would save fragment cost on overdrawn
interiors but costs a second vertex pass over the whole visible world
and a tile flush on Metal. Our opaque fragment is cheap (≤6 texture
samples, §6) and HL2 world overdraw is modest because BSP geometry is
mostly closed/non-overlapping. Hardware early-z handles most rejection.
**Revisit trigger:** profiled opaque overdraw >2.5× at 1080p on the
reference GPUs (§12) — then add prepass behind a `PipelineKey` flag,
costing one extra pipeline per opaque variant.

### 3.5 MSAA: none by default, 4× as a user setting later

Decision: **v1 ships `sample_count = 1` only.** Rationale:

- Source/HL2 at era resolutions was effectively un-antialiased in most
  shipped configs; stills comparison for parity is *easier* at 1×
  (edge crawl is then a known, comparable artefact, not a difference).
- 4× MSAA on an `Rgba16Float`+`Depth32Float` target costs renderpoint
  bandwidth and a resolve on every discrete GPU, and on tile-based
  Metal forces the multisampled tile to spill more often. On the GTX
  1660 target this is the difference between meeting and missing 11 ms
  (§12) in exterior citadel views.
- Alpha-tested foliage (§6) cannot use alpha-to-coverage coherently
  across all three backends in wgpu without a variant explosion;
  without it, MSAA does not fix the worst aliasing (fences, foliage).
- TAA is explicitly not a v1 substitute (§13).

If a 4× setting is added, it is a single `PipelineKey.sample_count`
axis (§11.4): scene colour+depth become multisampled, an implicit
resolve (`LoadOp`/resolve target on `sceneHdr`) produces the
single-sample texture the copy and tonemap passes read. Expect to
re-measure §12 budgets before enabling by default.

### 3.6 Resolves

At 1× there are no resolves. The only "resolve-like" operations are the
pass-4 copies. With 4× MSAA all scene passes render multisampled and
resolve once into `sceneHdr` for pass 4 onward.

---

## 4. Geometry representation

### 4.1 CPU layout (SoA) → GPU layout (AoS)

CPU builds per-vertex data in structure-of-arrays form while parsing
(append position, normal, … independently — cache-friendly for the
loader's per-attribute passes over BSP faces/displacements), then
interleaves once into the GPU vertex buffer. wgpu vertex buffers are
interleaved by definition; the SoA stage is a loader-internal detail
and never reaches the GPU.

### 4.2 Vertex format (one layout for world + props + decals)

One layout for everything (except fullscreen/sky/sprite specials)
keeps pipeline count down and lets static props share the world
pipeline family. Stride 64 B, deliberately padded to a multiple of 16:

| Offset | Attribute (WGSL location) | Format | Source data |
|---:|---|---|---|
| 0 | `@location(0) pos: vec3<f32>` | `Float32x3` | BSP face/displacement vertex, world space (Hammer units→metres conversion is a load-time transform in sibling doc) |
| 16 | `@location(1) normal: vec3<f32>` | `Float32x3` | Face normal, or displacement grid normal |
| 32 | `@location(2) tangent: vec3<f32>` | `Float32x3` | Texinfo U axis (sign of V axis = `dot(cross(N,T),V)<0` carried in w of next attr where needed) |
| 48 | `@location(3) uv0: vec2<f32>` | `Float32x2` | Texinfo UV, world-space-scaled as authored |
| 56 | `@location(4) uv1_lm: vec2<f32>` + packed high bits | `Float32x2` | Lightmap atlas UV (page-local, pre-shrunk §5.2) |
| 64−8=56.. | `@location(5) misc: vec4<u32>` packed | `Uint32x4` (see note) | lightmap page, face record index, vertex colour/alpha, flags |

Honest sizing note: the table above wants 64 B for pos/normal/tangent
alone at 16 B alignment each (vec3 attributes are 12 B of payload in a
16 B slot when the next attribute is 16-aligned). Two acceptable
encodings; pick (a) for v1, (b) is the optimisation if §12 says so:

- **(a) v1: stride 64 B, f32 normals/tangents.** Simple, exact for flat
  brush faces (texinfo axes are axis-aligned/slanted planes — precision
  matters for decal/lightmap alignment), memory is affordable (§4.6).
- (b) Later: octahedral-encode normal+tangent as `Snorm16x2` pairs
  (stride 40 B). Saves ~35 % vertex memory; risks tangent-frame seams
  on displacements. Not v1.

Normal precision note: brush-face normals must be *face* normals
(flat), displacement normals are grid-smoothed. Vertex duplication at
face boundaries is therefore mandatory — no vertex sharing between
faces, ever. Sharing is only legal *within* one displacement grid and
*within* one prop submesh.

`misc` packing (one `vec4<u8>`-equivalent colour + one `u32` id — final
bit layout is an implementation detail of the loader/renderer shared
header, sketched here as WGSL):

```wgsl
struct Misc {
  color: vec4<f32>,      // decoded: vertex colour rgb, alpha (transition blend / decal alpha)
  face_index: u32,       // index into face-record storage buffer (§5.2), or 0 for props
  lm_page: u32,          // lightmap array layer base (style 0)
  flags: u32,            // bit0 has_uv1, bit1 is_displacement, bit2 double_sided handled by pipeline not here
}
```

In memory this is location 5 `Float32x4` (colour) + location 6
`Uint32x3`; the stride table must be finalised in code against wgpu
attribute alignment rules. Do not let the sketch above force a bad
packing — the contract is "colour+alpha and face/page ids travel with
the vertex", not the exact bytes.

### 4.3 Indices: 32-bit everywhere in v1

- World: each brush face = 4 verts, 6 indices. Displacement (power
  `p`, grid `(2^p+1)²` verts) = `(2^p)² × 6` indices, grid sharing.
- One index buffer per map (world+decals), `IndexFormat::Uint32`
  (core in wgpu). 16-bit indices would require per-chunk vertex
  rebasing and a second format path for marginal savings (§4.6 shows
  indices are ≤3 MB for citadel). Wrong trade for v1.
- Prop models: per-model index buffer, `Uint32` likewise; a model
  exceeding 65,535 verts is handled naturally.

### 4.4 Chunking and culling granularity

The megabuffer is committed at load; draws are *ranges* into it.

```
BSP faces ──► sort by (material_id, leaf_id)
          ──► split into chunks: new chunk when
              material changes OR vertex count > 16384 OR
              chunk bounds diagonal > 2048 units
          ──► Chunk { material, index_range, vertex_range, bounds,
                      leaf_set (sorted leaf ids), class }
```

CPU per-frame culling, two levels:

1. **PVS level:** camera position → camera leaf → cluster PVS bitset
   (`VIS` lump) → visible leaf set. Chunk passes if
   `chunk.leaf_set ∩ visible_leaves ≠ ∅` (sorted-merge or bitset test;
   chunk leaf sets are small).
2. **Frustum level:** chunk AABB vs frustum planes. Chunks are sized so
   this test is meaningful (a whole-material batch bbox is the whole
   map and tests nothing).

Draw emission: visible chunks grouped by material (chunks already
material-sorted), one `draw_indexed` per chunk with the material bind
group bound. Expected visible draw count §12. No per-face CPU work per
frame beyond the chunk tests (thousands, trivial).

Props: per-instance bounds + leaf of prop origin tested the same way;
instances then grouped by (model, material) for instanced draws (§4.5).

GPU culling (compute/indirect-from-GPU) is deferred (§13): CPU chunk
tests over ≤ a few thousand chunks are well under 1 ms and keep wgpu
validation/debuggability simple.

### 4.5 Draw model

| Geometry class | Draw call shape | Transform |
|---|---|---|
| World chunks | `draw_indexed(index_range)` per visible chunk | Baked in vertices; group 2 = identity slice |
| Static/dynamic props, per (model, material) | `draw_indexed(..., instance_count = n)` | Per-instance record in storage buffer (§5.2), `@builtin(instance_index)` |
| Decals | `draw_indexed` per decal (few hundred max) | Baked world pos (projected at load), polygon offset in pipeline (§6) |
| Water | `draw_indexed` per water surface | Baked; time/scroll in frame+material uniforms |
| 2D sky | `draw(3)` fullscreen cube via vertex shader | Derived from camera (§10.1) |
| 3D skybox | `draw_indexed` per chunk, class=Sky3D | Scaled/rotated in vertex shader (§10.2) |
| UI/debug | per overlay batch | — |

No indirect draws in v1. CPU loops over ≤ ~1200 draws/frame are fine
(§12); indirect would not remove the per-material bind-group switches
that dominate, and multi-draw-indirect-count is unavailable on Metal
(§1.2). An indirect buffer mirroring chunk ranges may be recorded at
load as a future optimisation seam, unused.

Static props are *not* baked into the world megabuffer: model vertex
buffers are stored once per unique model and instanced. Baking would
duplicate a 500-vert crate a thousand times. (Memory math §4.6 assumes
this.) Dynamic props (moving/rotating) slot into the same instanced
path later by rewriting their instance record — no renderer redesign.

### 4.6 Memory math — worked example: `d3_citadel_02.bsp` (~86 MB on disk)

Exact counts come from the BSP loader (sibling doc). The formulas are
the contract; numbers below are estimates to size budgets, marked as
such, with the citadel used because it is the largest HL2 SP map
(tall exterior + interior, water at base, heavy props).

Vertex/index memory (world megabuffer):

```
brush:        faces F × 4 verts × 64 B ;  indices F × 6 × 4 B
displacement: Σ_d (2^p+1)² verts × 64 B ; indices Σ_d (2^p)² × 6 × 4 B
```

| Item | Assumed count | Vertices | GPU bytes |
|---|---|---:|---:|
| Brush faces | 30,000 faces | 120,000 | 7.7 MB verts + 0.7 MB idx |
| Displacements | 800, avg grid 9×9 (`p=3`) | 64,800 | 4.1 MB verts + 0.8 MB idx |
| Decals | 2,000 quads | 8,000 | 0.5 MB |
| **World total** | | ~193,000 | **~13 MB** |

Props (instanced, deduplicated):

| Item | Assumed | GPU bytes |
|---|---|---:|
| Unique static-prop models in map | 120 models, avg 2,000 verts / 3,000 tris | 120 × 2,000 × 64 B ≈ 15 MB verts + ~14 MB idx (U32) |
| Instances | 2,500 instances × 128 B record | 0.3 MB |

Textures (the dominant cost, all loaded in v1, §12.4):

| Item | Estimate | GPU bytes |
|---|---|---:|
| Lightmap atlas (LDR RGBA8 + mips ×1.33) | 8 pages × 1024² ×4 B ×1.33 | ~42 MB (range 20–90 MB by page count) |
| Cubemap atlas (128² faces packed, +mips) | ~60 cubemaps × 6 faces | <2 MB |
| Material diffuse/normal/emissive (BC compressed, +mips ×1.33) | ~350 materials in map, avg 512² BC1/3 ≈ 170 KB+mips | ~60 MB (range 30–150 MB) |

**Citadel GPU total: roughly 120–250 MB**, dominated by textures.
Comfortable on 6 GB discrete and 8 GB unified; the binding constraint
is unified-memory bandwidth on M1, not capacity. Vertex format (a) vs
(b) (§4.2) moves ±5 MB — irrelevant; do not optimise early.

---

## 5. Bind group architecture

### 5.1 Layout

Four groups, fixed for every pipeline. Group indices are part of the
`PipelineKey` (§11.4) — pipelines with different group layouts are
different keys.

```
Group 0  FRAME        (1 per frame, triple-buffered ring)
  b0  uniform FrameUniform        viewProj, invProj, camPos, camDir,
                                    time, sun, fog, tonemap, viewport
  b1  texture_2d_array  lightmapAtlas          (§5.2)
  b2  sampler           clampLinear            (§5.5)
  b3  texture_2d        cubemapAtlas           (§8)
  b4  sampler           clampRepeat?? -> clampLinear reuse
  b5  storage (read)    faceRecords[]          (§5.2)
  b6  storage (read)    styleColors[256]       (§7.2)
  b7  texture_2d_array  (reserved: HDR lightmap pages if LDR+HDR both)

Group 1  MATERIAL     (1 per material, created at load, immutable)
  b0  uniform MaterialUniform      all §6 params (≤256 B)
  b1  texture_2d        baseMap    ($basetexture)
  b2  texture_2d        detailMap  ($detail or $bumpmap slot A)
  b3  texture_2d        baseMap2   ($basetexture2; dummy 1x1 if absent)
  b4  texture_2d        bumpMap    ($bumpmap / $ssbump source, dummy if absent)
  b5  texture_2d        envMapTex  (optional explicit cube texture view;
                                    dummy 2D 1x1 if unused — see §8.3 branch)
  b6  texture_2d        miscMap    (lightwarp / $translucentmap / blend
                                    modulate — dummy if absent)
  b7  sampler           repeatAniso8
  b8  sampler           repeatLinear
  (samplers shared objects; dummy textures are one shared 1×1 texture
   per format sampled in place of absent slots — branches in §6 key off
   MaterialUniform flags, never off "is this bound", which WGSL cannot test)

Group 2  DRAW/INSTANCE (dynamic-offset uniform ring, §5.4)
  b0  uniform DrawUniform  (dynamic offset, 256 B stride, ring sized
                            for max draws/frame ×3 frames)
        modelMatrix (props), instanceRecordIndex, chunkTint/ambient,
        cubemapIndex override, flags

Group 3  SCENE COPY / POST (fullscreen passes only)
  b0  uniform PostUniform (tonemap params, water params where needed)
  b1  texture_2d  sceneHdrCopy / refractSnapshot / depthSnapshot
  b2  sampler     clampLinear
```

ASCII summary:

```
┌──────────────────────────── per frame ────────────────────────────┐
│ G0 FRAME: uniforms │ lightmap[array] │ cubemap atlas │ faceRecs   │
│                   │ styleColors[256]                                   │
├──────────────────────────── per material ─────────────────────────┤
│ G1 MATERIAL: params │ base │ detail/bump │ base2 │ bump │ env │ misc │
│              repeatAniso8 │ repeatLinear                              │
├──────────────────────────── per draw ─────────────────────────────┤
│ G2 DRAW (dyn off): modelMatrix │ instanceIdx │ cubemapIdx │ tint    │
├──────────────────────────── post only ────────────────────────────┤
│ G3 POST: tonemap/water params │ scene copy │ depth copy            │
└────────────────────────────────────────────────────────────────────┘
```

### 5.2 Global atlases in group 0

- **Lightmap atlas:** one `texture_2d_array`, layer = page. Vertex
  `uv1_lm` is already atlas-normalised (page-local 0..1, shrunk by
  half a luxel at each edge *in the vertex data* so mip sampling does
  not bleed neighbouring faces' luxels — the standard shrink, done at
  load where face rects are known). Page index is a flat interpolated
  `@location` varying (§6 entry points). LDR maps: `Rgba8Unorm`,
  alpha unused (luxel-normal byte, if the loader surfaces it for
  `$ssbump`/bumped surfaces, goes in a face record, not the texture —
  §7.1). HDR maps: `Rgba16Float` pages, same layout.
  Layer count >256 needs the §1.2 limit raise; if unavailable, split
  into two array textures and select by a frame-uniform branch on
  page range (2× sampling code paths behind one uniform bool — ugly
  but contained in the lightmap.sample helper only).
- **Cubemap atlas:** one 2D texture, all cubemap faces packed as tiles
  (§8.2). Manual cubemap sampling in WGSL. No cube-array limit issues
  on any backend, at the cost of ~15 lines of direction→tile maths.
- **Face records:** read-only storage buffer, one 64 B record per BSP
  face: lightmap styles[4] (u8×4), cubemap index (i16), texinfo-derived
  env/phong defaults where material lacks them, luxel-normal scale.
  Indexed by flat-varying `face_index`. Only fragment shaders that need
  styles/cubemap read it; reads are uniform-ish per quad.
- **Style colours:** storage buffer `array<vec4<f32>, 256>` (xyz =
  style brightness colour, w unused), rebuilt on CPU per frame (§7.2).

### 5.3 Why per-material bind groups, not bindless

Bindless (`binding_array<texture_2d<f32>>` + material index) would
allow one megadraw for the whole world. Rejected for v1:

1. `TEXTURE_BINDING_ARRAY` + non-uniform indexing + large arrays are
   available on all three target backends (§1.2) but with different
   tier conditions (DX12 Tier 3, Metal argument buffers macOS 13+ for
   the large limits, Vulkan descriptor indexing). The fallback path
   for older macOS would be a second renderer configuration anyway.
2. Partially-bound arrays are documented Vulkan/DX12 only; Metal
   behaviour `[UNVERIFIED]` for 31.0. A bindless design whose
   correctness depends on that is not shippable blind.
3. Draw-call savings are small: we already group by material (§4.4),
   so per-frame bind-group switches ≈ visible materials (~hundreds),
   not per-face. Bindless trades a solved problem for limits risk.
4. Per-material groups are created once at load, immutable, and share
   sampler objects — creation cost is not per-frame.

Deferred trigger: visible-material bind switches profiled as >1 ms CPU
per frame on reference hardware. Then bindless textures (not samplers)
in group 1 behind a runtime feature check, with per-material groups as
the fallback. Keep material records as plain arrays so that migration
is mechanical.

Texture arrays vs individual textures *within* a material: individual
(§5.1). Materials have ≤6 texture slots with different formats
addresses/mip needs; packing them into one array texture would force
one size/format per material. Arrays are used only where Source itself
is array-like: lightmap pages, cubemap faces.

### 5.4 Group 2 and the push-constant question

Portable WebGPU has no push constants; wgpu 31 exposes immediates
(§1.2) but with backend-dependent sizes and a DX12 root-signature
budget shared with every descriptor. **v1 uses a dynamic-offset uniform
ring and does not depend on immediates:**

- One large uniform buffer, 256 B slots. CPU writes this frame's draw
  records at a rotating base offset (3× ring), uploads with
  `queue.writeBuffer` once per frame (before encoding passes — wgpu
  orders the write before the submit that uses it).
- Per draw: `set_bind_group(2, &recordBuffer, &[offset])`.
- World chunks mostly need the identity record; they can all share
  slot 0's offset (no per-chunk writes) — only props/decals/water
  allocate slots. This keeps the common case at one bind-group bind
  for the whole opaque pass.
- If profiling shows bind overhead mattering, immediates (≤64 B of the
  record: instance index, cubemap index, tint) become an optional
  fast path behind `Features::IMMEDIATES`, with the ring as fallback.
  The shader reads via a `DrawUniform` accessor abstraction so both
  paths share WGSL bodies. (`var<immediate>` must be a struct on DX12
  per wgpu changelog — note for whoever implements it.)

Uniform alignment: WGSL `uniform` address space rules (vec3 = 16 B
stride etc.) and wgpu's 256 B dynamic-offset alignment govern the
256 B slot size. Pack structs accordingly; do not use tight C packing.

### 5.5 Samplers

Shared sampler objects, never per-material instances:

| Sampler | Address | Filter | Aniso | Used for |
|---|---|---|---|---|
| `sRepeatAniso` | repeat | linear mip linear | 8 (probe, §1.2) | base, base2, detail (world+props) |
| `sRepeatLinear` | repeat | linear mip linear | 1 | bump, water normals, misc |
| `sClampLinear` | clamp-to-edge | linear mip linear | 1–4 | lightmap atlas, cubemap atlas, scene copies |
| `sClampPoint` | clamp | nearest | — | debug views only (overdraw/face-id) |

Rules:

- **sRGB vs linear is a texture-format property, not a sampler
  property.** Colour textures (base, detail-as-colour, cubemap LDR) are
  `*UnormSrgb` formats (hardware decode). Data textures (bump, lightmap
  LDR, water normals, misc masks) are `*Unorm` / `*Float` (no decode).
  Getting this backwards is the single easiest way to wash out or
  crush the image (§7.4).
- wgpu/WebGPU samplers have **no LOD bias field**. Where Source/glTF
  would use bias (lightmaps at grazing angles, detail at distance),
  use `textureSampleBias` in WGSL explicitly in the sampling helpers.
- Lightmap sampling: clamp addressing + the shrunk UVs (§5.2) +
  bias −0.5 (tune) to keep luxels crisp. Cubemap atlas: clamp +
  tile-gutter shrink in the sampling helper (§8.2) + mips (§8.2).

---

## 6. Material → pipeline mapping

### 6.1 Pipeline variants actually needed in v1

A variant is (entry-point pair × blend/depth/cull state × sample
count). Feature differences *inside* a shader (detail on/off, envmap
on/off, phong params) are runtime uniforms in group 1, not variants
(§11.3). Target ≤40 live pipelines per map; lazy-create on first use.

| # | Variant (`PipelineKey` name) | Vertex | Fragment | Blend / depth / cull | Covers |
|---|---|---|---|---|---|
| 1 | `WorldOpaque` | `vs_world` | `fs_lightmapped` | none / write+test Less / back | LightmappedGeneric opaque |
| 2 | `WorldCutout` | `vs_world` | `fs_lightmapped` | none / write+test / back (or none if `$double-sided` on material) | LightmappedGeneric `$alphatest` |
| 3 | `WorldTransition` | `vs_world` | `fs_lightmapped` (base2 branch) | none / write+test / back | WorldVertexTransition, `$basetexture2` displacements |
| 4 | `PropOpaque` | `vs_prop` | `fs_vertexlit` | none / write+test / back | VertexLitGeneric, Phong (§6.3) |
| 5 | `PropCutout` | `vs_prop` | `fs_vertexlit` | none / write+test / both-if-flag | VertexLitGeneric/Phong `$alphatest` (fences, foliage cards) |
| 6 | `UnlitOpaque` | `vs_world`/`vs_prop` | `fs_unlit` | none / write+test / back | UnlitGeneric, emissive screens, `MaterialFog`-only surfaces |
| 7 | `TranslucentLit` | `vs_world`/`vs_prop` | `fs_lightmapped`/`fs_vertexlit` translucent branch | alpha / no-write+test / back | Lightmapped/VertexLit Translucent glass |
| 8 | `TranslucentUnlit` | either | `fs_unlit` | alpha (or additive if `$additive`) / no-write / back | glass overlays, sprites-later |
| 9 | `Water` | `vs_world` | `fs_water` | alpha / no-write+test / back (two-sided branch by uniform+variant) | `Water` shader (§9) |
| 10 | `Decal` | `vs_world` | `fs_decal` | decal / no-write+test-offset / front | `$decal`, DecalModulate, overlays (lightmapped decals reuse fs_decal_lightmapped body) |
| 11 | `Sky2D` | `vs_sky2d` | `fs_sky2d` | none / no-write + LessEqual / none | 2D skybox (§10.1) |
| 12 | `Sky3D` | `vs_sky3d` | `fs_lightmapped`/`fs_unlit` branch | none / write+test / back | 3D skybox geometry (§10.2) |
| 13 | `Refract` | `vs_world` | `fs_water` (refract-only branch) | alpha / no-write / back | `$refract` materials (non-water) |
| 14 | `Tonemap` / `FsCopy` | `vs_fullscreen` | `fs_tonemap` | none / no depth | §3 pass 7 |
| 15 | `UiQuad` | `vs_fullscreen`-family | `fs_ui` | alpha / none | debug overlay, later egui |

Notes:

- `$translucent` + `$alphatest` together (Source "translucent alpha
  test" materials) → `TranslucentLit/Unlit` with the cutout branch
  active (discard before blending). One uniform flag, no new variant.
- `$ignorez` (decals, sky-adjacent) → depth test state is part of the
  key; `Decal` covers the v1 cases.
- `$additive` → blend state is part of the key (variants 8/13 flags);
  the fragment body is unchanged.
- Sprites (`sprite`, `Sprite` material) are **deferred** (§13): the
  billboard vertex shader (`vs_sprite`) and variant are reserved in
  the key space but not built in v1.

Entry-point signatures (sketch; shared helpers in §11.1):

```wgsl
@vertex fn vs_world(@location(0) pos: vec3<f32>,
  @location(1) nrm: vec3<f32>, @location(2) tan_: vec3<f32>,
  @location(3) uv0: vec2<f32>, @location(4) uv1: vec2<f32>,
  @location(5) color: vec4<f32>, @location(6) ids: vec3<u32>) -> VsOut;

@fragment fn fs_lightmapped(in: VsOut) -> @location(0) vec4<f32>; // linear HDR
@fragment fn fs_vertexlit(in: VsOut)   -> @location(0) vec4<f32>;
@fragment fn fs_unlit(in: VsOut)       -> @location(0) vec4<f32>;
@fragment fn fs_water(in: VsOut)       -> @location(0) vec4<f32>;
@fragment fn fs_decal(in: VsOut)       -> @location(0) vec4<f32>;
@fragment fn fs_sky2d(in: VsOut)       -> @location(0) vec4<f32>;
@fragment fn fs_tonemap(in: VsOut)     -> @location(0) vec4<f32>;
```

All scene fragments output **linear HDR** (`Rgba16Float`); the only
fragment that touches the swapchain is `fs_tonemap` (§7.5). Fog is
applied inside each scene fragment via one shared `apply_fog()` helper
so pass 7 never sees unfogged colour.

### 6.2 Shared shading skeleton (lightmapped)

```
base     = sample(baseMap, uv0)                       // sRGB-decoded by format
if has_base2: base = mix(base, sample(baseMap2, uv0), vtxAlphaOrBlendTex)
if has_detail: base = detail_blend(base, sample(detail, uv0*detailScale))   // §6.4
light    = Σ_styles styleColor[s] * sampleLightmap(page, uv1, styleSlot)    // §7.2, usually 1 term
col      = base * light * vertexColor(if $vertexcolor)
if bump: N = perturb(N, T, B, sample(bumpMap, uv0))    // §6.5
col     += env_specular(N, V, faceCubemapIdx, mat)     // §8
col     += phong_specular(N, V, sun) if $phong         // §6.3
if selfIllum: col += base * selfIllumColor * (1-lightClamp)   // $selfillum branch
alpha    = base.a * matAlpha * vertexAlpha(if flags)
if cutout && alpha < cutoff: discard
col      = apply_fog(col, viewDist)                    // §7.3
return vec4(col, alpha)
```

VertexLit skeleton differs only in the light term:
`light = leafAmbient(inst) + sunColour * max(dot(N,sunDir),0) * warp` (§7.2),
and vertex colour defaults to baked per-vertex light from the model
file (`$vertexcolor` semantics: model colour channel is lighting ×
tint — loader decides; renderer multiplies, never re-derives).

### 6.3 Feature-by-feature mapping

VMT key → renderer treatment. "Branch" = MaterialUniform flag/param
read in fragment; "key" = PipelineKey axis. Defaults are Source's.

| VMT feature | Treatment |
|---|---|
| `$basetexture` | group1 b1. Missing texture → magenta placeholder material (never silent black), counted in diagnostics. |
| `$basetexture2` + `$basetexture` (WorldVertexTransition) | §6.4; variant 3. |
| `$detail`, `$detailscale`, `$detailblendmode` | §6.4. Detail texture bound in b2 (or b4 if slot taken by bump; loader assigns ownership, shader reads one slot per use — detail and bump cannot both occupy b2; priority: bump wins b4, detail b2). |
| `$bumpmap`, `$bumpmap` scale via `$bumpscale` | Tangent-space perturb (§6.5). |
| `$alphatest`, `$alphaTestReference`, `$transparent`/`$translucent` | cutout branch + variant choice (§6.1). `$alphatest` materials also respect `$alphaTestReference` default 0.5 `[UNVERIFIED default]`. |
| `$color`, `$color2` | MaterialUniform vec4 multipliers. `$color2` animates (some materials pulse) — CPU updates uniform per frame only for materials flagged animated; v1 static value. |
| `$vertexcolor`, `$vertexalpha` | Multiply by vertex colour/alpha attribute (location 5). Displacement blend alpha is vertex alpha regardless of `$vertexalpha` on displacement materials. |
| `$envmap` | §8. "envmap" (string) = use face/instance cubemap atlas; naming a texture = bind that cube texture view in b5 and take the `envSource=2` branch. |
| `$envmaptint`, `$envmapcontrast`, `$envmapsaturation` | §8.1 formula order. |
| `$phong`, `$phongboost`, `$phongexponent`, `$phongfresnelranges`, `$phongdisablehalflambert` | §6.3a. |
| `$speaker`, `$bumpmapping`… | ignore (audio/other shaders). Unknown `$shader` → UnlitGeneric fallback + diagnostics counter. |
| `$selfillum`, `$selfIllumTint` | §6.2 branch. |
| `$halflambert` / `$lightwarp` | §7.2 warp for VertexLit/Phong. `$lightwarp` texture in b6, sampled by `dot(N,L)*0.5+0.5`. |
| `$notint`, `$ignorefog` (Unlit), `$fogexit` | fog branch off in `apply_fog` call. |
| `$additive`, `$softparticles` | additive = blend key. Soft particles **not in v1** (needs depth texture in translucent generic pass; water already does this — reuse later). |
| `$nocull` / `$double-sided` (custom) | cull key axis. |
| `$translucentmap` | alpha from miscMap.r instead of base.a (branch). |
| `$edgesmooth` etc. | ignore v1. |

#### 6.3a Phong specifics (props and spec highlights on world)

```
spec_sun = pow(max(dot(N,H),0), phongExponent*phongBoost)   // Blinn, H=normalize(L+V)
fresnel  = fresnelRanges.x + (fresnelRanges.y-fresnelRanges.x) * pow(1-max(dot(N,V),0), fresnelRanges.z)
             // [UNVERIFIED exact Source parameterisation — spike against SDK Phong shader]
env      = sampleCubemap(...) * envTint * fresnel
phongMask = $basemapalphaphongmask ? base.a : 1.0           // branch: masks env+spec by base alpha
col += (spec_sun * sunColour * phongMask + env * phongMask)  // wrapped diffuse if not disabled
```

`$phongexponent` also drives cubemap mip selection in low-fidelity
mode (higher exponent → sharper reflection → lower mip); the mapping
is a calibration constant, flagged `[UNVERIFIED]` (§8).

### 6.4 Two-texture world blend + detail textures

**WorldVertexTransition / displacements.** Displacement vertices carry
blend alpha (BSP displacement alpha grid → vertex colour alpha at
load, location 5.a). Fragment:

```
c1 = sample(base , uv0)
c2 = sample(base2, uv0)
base = mix(c1, c2, vertexAlpha * blendModulate)   // $blendmodulatetexture sampled at uv0 × its scale multiplies alpha when present (branch)
```

Brush faces of WorldVertexTransition materials use the same code with
per-face vertex alpha 0/1 (from the face's vertex colours in the BSP
model lump). This is *the* displacement shading path in outdoor
citadel/canals maps — priority correctness over exotic features.

**Detail textures.** `detail = sample(detailMap, uv0 * detailScale)`.
Blend modes (`$detailblendmode` int; Source SDK `detail` shader
modes — exact enum→formula mapping `[UNVERIFIED]`, spike-confirmed):

| Mode (working names) | Formula (v1, calibrate) |
|---|---|
| Modulate (default) | `base *= detail.rgb` |
| Add | `base += detail.rgb * base.a` |
| SoftAdd / Screen-ish | `base = mix(base, 1.0-(1.0-base)*(1.0-detail), k)` |
| Overlay-ish | per-channel overlay(base, detail) |

Uniform int branch; cost is one extra sample only when enabled.
Detail on displacements uses the same uv0 (displacement UVs are
already texinfo-scaled).

### 6.5 Bump mapping and `$ssbump` decision

`$bumpmap`: tangent-space normal perturb from texture (texture stores
a normal map, green-flip convention `[UNVERIFIED]` per VTF flag —
loader normalises to OpenGL-style at upload by flipping G if the VTF
says DirectX convention).

**`$ssbump` (self-shadowed bumpmapping): decide — fake-lite in v1, not
real ssbump.** Real ssbump warps the *lightmap/UV lookup* by the bump
height derivative so grooves self-shadow in the baked light — in
Source it is a lightmap-space trick, not a normal perturb. Reproducing
it faithfully requires the luxel-normal data (§7.1) and derivative
textures (`$bumpscale`, ssbump texture encodes gx/gy in RG `[UNVERIFIED]`
channel packing), and it interacts with lightmap filtering in fragile
ways.

v1 treatment (documented visual delta, revisit if close-up screenshots
fail):

- Treat `$ssbump` texture as a bump source for the **specular/env
  normal only**: perturb N by its gradients for env/phong terms.
- Do **not** warp the lightmap sample. Diffuse self-shadowing from
  ssbump surfaces (plaster grooves, rock) will be flatter than Source
  at close range, correct at walk-around distance.
- If the material has no `$bumpmap`, skip perturb entirely (flat N).
  Most HL2 world surfaces read fine flat because the *bake* carries
  the detail.

Escalation path (v2 candidate): warp `uv1_lm` by
`grad * ssbumpScale * luxelWorldSize` before the lightmap sample,
using per-face luxel-normal from the face record. Isolated change in
`sampleLightmap()`; the face-record storage (§5.2) already reserves
the field.

### 6.6 Decals (`DecalModulate` et al.)

Decal geometry is baked at load into the decal class of the megabuffer:
Source decals are brush-adjacent quads already oriented to their wall;
no projection pass at runtime (projection is an editor-time concept —
the BSP/VMF representation is final quads; `infodecal`/entity decals
from engine content are resolved by the loader, sibling doc).

Shading/blending:

| Material kind | Fragment | Blend |
|---|---|---|
| `$decal` normal | `result = decalTex` (premultiplied by its alpha in shader) | SrcAlpha/OneMinusSrcAlpha over framebuffer |
| `DecalModulate` | `rgb = dst * decalTex.rgb` achieved via blend `src=DstColor?, dst=Zero` `[UNVERIFIED: wgpu BlendFactor::DstColor availability per backend]` + alpha pass | fallback if unavailable: translucent pass reading framebuffer is impossible (no feedback) → emulate with a multiply in a dedicated pass is *not* possible → fallback is plain alpha decal with colour darkened at load. Flagged as parity risk (§14). |
| Lightmapped decal | `tex * lightmap at decal uv` | normal alpha; lightmap of the *host* face isn't known per-decal-vertex cheaply — decals baked with their own lightmap rects during load from host face data (loader responsibility, sibling doc). |

Depth: test LessEqual with polygon offset — wgpu
`depth_bias` + `depth_bias_slope_factor` on the decal pipeline
(tune: slope −1..−2 typical) **toward** camera. `depth_write=false`.
Decals render after opaque (§3) so they test against final world depth.

### 6.7 Unlit, sky, glass

- **Unlit** (`UnlitGeneric`): `base * $color`, fog unless `$ignorefog`.
  Used for emissive screens, sky-adjacent geometry, `func_wall`-style
  debug volumes in viewer mode. No lightmap sample (branch skips it —
  a separate entry point, not a uniform in `fs_lightmapped`, because
  unlit props need `vs_prop` and no face record).
- **Sky:** §10.
- **Glass / translucent lit:** `fs_lightmapped`/`fs_vertexlit` with
  alpha output; env reflection is typically the dominant term
  (`fresnel` near 1 at grazing). No refraction except `$refract`
  materials (§6.1 variant 13) and water (§9).

---

## 7. Lighting and colour pipeline

### 7.1 Baked lightmap decode

| Map kind | Lump data (loader-normalised) | GPU texture | Fragment decode |
|---|---|---|---|
| LDR (classic HL2) | RGB888 per luxel per style; 4th byte = luxel normal direction code where the face is bumped `[UNVERIFIED packing]` | `Rgba8Unorm` atlas, A=0 (or luxel-normal unpacked to face record) | `lm_lin = tex.rgb` then `pow(lm_lin, lightmapGamma)` if gamma-decode enabled (§7.4) |
| HDR (20th Anniversary HDR lightmaps) | f16/f32 RGB per luxel `[UNVERIFIED exact lump]` | `Rgba16Float` atlas | `lm_lin = tex.rgb` direct, values may exceed 1.0 → tonemap (§7.5) must be on |

Alpha-byte luxel normal: v1 **ignores** it except as reserved face-record
data for the ssbump escalation (§6.5). LDR decoding in the fragment is
one `pow` per style-sample behind a frame-uniform exponent; when
`lightmapGamma == 1.0` (raw-linear interpretation) the branch is
uniform and free.

### 7.2 Styles, leaf ambient, sun

**Lightstyles (4 per face).** Each face record carries `styles[4]`
(255 = unused). The loader expands the BSP lighting lump into atlas
layers `page×4+slot` *or* — preferred, avoids 4× atlas memory —
atlas layer = page, and each style's luxels for a face are stored in
the *same* page slot only when the face uses one style; faces with
multiple styles get replicated pages. (Loader owns this packing;
renderer contract: `sampleLightmap(face, slot)`.) Fragment:

```
light = vec3(0)
for s in 0..4:
  idx = faceRec.styles[s]; if idx==255: break
  light += styleColors[idx].rgb * sample(pageSlot(s), uv1).rgb
```

99 % of faces break after one iteration (uniform branch per quad —
cheap). `styleColors[256]` is recomputed on CPU each frame from the
map's lightstyle patterns (pattern chars `'a'..'z'` = brightness steps
0..22/22 `[UNVERIFIED exact table]`; `switch`/flicker timing from the
entity pattern string — loader supplies patterns, renderer evaluates
timing). Static maps: pattern evaluation is trivially constant, and we
can skip re-upload if no animated style exists (flag from loader).

**Per-vertex leaf ambient (props).** CPU computes the ambient colour
of the leaf containing each prop instance origin (from the map's
ambient data / `light_environment` + leaf ambient lump `[UNVERIFIED
availability per lump]`), writes it into the instance record.
`fs_vertexlit`: `light = instanceAmbient * (vertexColour baked
light)`. If a prop model carries baked per-vertex lighting (`.mdl`
illumination), the loader folds it into vertex colour; the instance
ambient then acts as the dynamic tint. Never both double-counted —
loader documents which; default: model baked light wins, instance
ambient multiplies only `$color`-tinted response… *calibration spike
required, flagged §14.*

**`light_environment` sun.** Entities of this class (one per map
typically) supply: sun direction (from `angles`), sun colour
(`_light`), ambient colour/intensity (`_ambient`). Frame uniform.
World lightmapped surfaces do **not** re-apply the sun (it's in the
bake); the sun affects only: props diffuse/specular, unlit-vs-lit
decals' specular, sky fog colour default, water sun glint (§9).

**Half-Lambert / lightwarp (props).** Source character/prop diffuse
uses wrapped lighting: `wrap = clamp((dot(N,L)+w)/(1+w))` with
`w≈0.5` (`$halflambert`) or a `$lightwarp` texture lookup by
`dot(N,L)*0.5+0.5`. Implement warp-then-multiply in `fs_vertexlit`;
world surfaces bypass (baked).

### 7.3 Fog (`env_fog_controller`)

Frame uniform carries: `fogColourLin`, `fogStart`, `fogEnd`,
`fogDensity`, `fogMode` (0 none, 1 linear, 2 exp, 3 exp2), plus
height-fog params reserved-zero for v1. `apply_fog(col, dist)`:

```
linear: f = clamp((dist - fogStart) / (fogEnd - fogStart), 0, 1)
exp:    f = 1 - exp(-fogDensity * dist)
exp2:   f = 1 - exp(-(fogDensity*dist)²)
col = mix(col, fogColourLin, f * fogMaxDensity(≤1))
```

Source's actual model is selected by controller keys (`fogstart/
fogend` ⇒ linear; exponential density ⇒ exp-family with its own
`c_fog`/`FogParams` math in the SDK). Exact Source exponential curve
and the secondary/directional fog terms are `[UNVERIFIED]` — the
formulas above are the v1 approximation, calibrated against SDK
`fogparams` in a spike (§14). Distance is view-space depth from the
fragment (reconstruct from `-viewPos.z` varying, not from the depth
buffer — cheaper and exact for opaque; translucent uses the same).

Sky fog: §10.1. Underwater fog tint (camera below water): §9.

### 7.4 Colour pipeline — the parity-critical decisions

Working space: **linear**, textures tagged by format (§5.5), scene
target linear `Rgba16Float`. End-to-end for a lightmapped world pixel:

```
A_lin  = sRGB_decode(baseTexel)        // hardware, *UnormSrgb format
L      = lightmapSample                // LDR: byte/255 [gamma-decoded if enabled]
C_lin  = A_lin * L                     // + env/phong terms, fog in linear
C_out  = tonemap(C_lin)                // §7.5, linear→linear curve
store  = sRGB_encode(C_out)            // hardware, *UnormSrgb swapchain
```

**The Source mismatch (why this is hard).** Classic Source (DX9 era)
sampled textures *without* sRGB decode, multiplied gamma-space albedo
× gamma-space lightmap, and applied a gamma (2.2-style) correction at
output, with an HDR tonemap curve in front of it on HDR maps. There is
no linear-space pipeline that reproduces that *exactly* with separable
albedo/lightmap decode, because the operations don't commute (§7.4's
`A_lin × L` cannot equal `gamma(A_g × L_g)` for all A). The 20th
Anniversary re-release's own pipeline is closer to modern sRGB
`[UNVERIFIED]`, which is our calibration target — "looks like the
anniversary build" not "bit-matches 2004".

v1 decisions (all behind one frame-uniform block so calibration is a
config change, not a rewrite):

1. Albedo/detail colour textures: hardware sRGB decode. (Modern, and
   matches how the anniversary build presents.)
2. LDR lightmaps: uploaded **non-sRGB**, decoded in shader by
   `pow(c, frame.lightmapGamma)` with default `1.0` (raw bytes as
   linear multiplier) — *tune by screenshot-diff against reference
   captures*; candidate values 1.0 / 2.2 / sRGB-piecewise. This single
   constant is expected to absorb most of the Source mismatch.
3. Output encode: hardware sRGB via `*UnormSrgb` swapchain (shader
   writes linear). Optional exact-Source mode `gamma=2.2`: tonemap
   pass computes `pow(x, 1/2.2)` and renders to a non-sRGB surface
   format — requires the swapchain to advertise it; off by default.
4. Translucent blending happens in linear (modern) not gamma (Source
   framebuffer blending). Edge halos on glass/foliage may differ
   slightly; accepted, listed in §14.

Screenshot-diff harness (tooling, sibling concern, renderer contract):
fixed-camera captures of ≥5 canonical HL2 views (canal water, citadel
exterior/interior, a flickering-light interior, a foggy exterior, a
sunlit street) compared numerically + by eye; `lightmapGamma` and
tonemap constants tuned against those, not by taste.

### 7.5 Tonemap and colour correction

Order (pass 7, then UI in pass 8):

```
HDR scene (linear, fogged)
  -> colour correction (global entity if present, §7.5a)
  -> exposure (×tonemapExposure, CPU-smoothed if env_tonemap_controller)
  -> Source-like curve (per-channel soft clip, §7.5b)
  -> output encode (hardware sRGB, or manual 2.2 in exact mode)
```

**7.5a `env_tonemap_controller` / `color_correction`.**

| Entity/key | v1 handling |
|---|---|
| `env_tonemap_controller` (`autoExposureMin/Max`, `tonemappercent`, `tonemapscale`, `minLevel`…) | CPU reads keys; exposure = clamp(percent-based fixed value between min/max) smoothed over time toward it. No GPU histogram in v1 (no eye-adaptation metering). If absent: exposure 1.0, curve on. |
| `color_correction` (global weight, `.raw` LUT file, brightness/contrast/saturation vectors) | Apply in tonemap pass *before* curve if entity is global: tint/multiply, brightness+contrast in display space… Source applies correction to the tonemapped LDR image. v1: apply after curve, before encode, as `col = (col*tint - 0.5)*contrast + 0.5 + brightness`, saturation mix — matching Source's post-tonemap placement. LUT texture (32³) support: deferred hook (bind in group 3 b3 when present; v1 ignores LUT files, applies vector params only, logs). Volumes (entity bounds) deferred — global only. |

**7.5b Curve.** Source HDR tonemapping is a filmic-ish S-curve
implemented in its shaders; exact constants are `[UNVERIFIED]`.
v1 uses per-channel `x/(1+x/exposureWhite)`-family soft clip with a
`tonemapCurve` vec4 uniform (white point, etc.) so calibration is data,
not code. LDR maps (values ≤1 pre-tonemap) run the same path with
exposureWhite high enough to be near-identity — one code path for both.

---

## 8. Cubemaps and env reflections

### 8.1 Where reflections come from

| Surface | Cubemap source |
|---|---|
| World face | Face record `cubemapIdx` (BSP cubemap lump patch per face; −1 = none) |
| Prop instance | Nearest cubemap to instance origin (CPU at load, from `env_cubemap` entities / lump entries) |
| Material with named `$envmap` texture | That texture (group1 b5, `envSource=2`) |
| Water | Face cubemap index of the water surface |

`CUBEMAPS` lump (LDR, RGBA8 per face, size 32–256²) and
`CUBEMAPS_HDR` (f16) both feed the same atlas; if HDR lump present,
atlas is `Rgba16Float` and LDR lump is ignored `[UNVERIFIED precedence —
loader confirms]`. Per-face indices are patched into the BSP by
`buildcubemaps`; maps that were never built have idx=−1 everywhere and
env reflections simply vanish (correct Source behaviour — do not
synthesise).

### 8.2 Atlas packing + sampling

All cubemap faces (every cubemap × 6) are packed as tiles into one
2048² texture (tile grid 128 px slots; smaller/larger faces padded —
loader chooses slot size = max face size in map, pow2). Face order in
BSP cubemaps is `+X,−X,+Y,−Y,+Z,−Z` (VTF cube order) `[UNVERIFIED —
verify against a known cubemap]`. WGSL helper:

```wgsl
fn sampleCubemap(idx: u32, dir: vec3<f32>, mip: f32) -> vec3<f32> {
  // pick major axis -> face f, uv in [-1,1]; tile = atlasBase(idx)*6+f
  // shrink uv by half texel of mip level to avoid tile bleed (§5.5)
  // textureSampleLevel(atlas, sClampLinear, tileUv, mip)
}
```

Mips: wgpu does not generate mipmaps. The loader generates cubemap
mips on CPU (box filter per tile with edge-clamp per tile — correct
results, load-time only, ≤ a few MB of work) — no compute pass needed
in v1. (Compute mip generation for the atlas is a clean v2 swap if
load time matters.)

### 8.3 Reflection maths (Source model, not PBR)

```
R = reflect(-V, N)
env = sampleCubemap(...)                       // §8.2, mip by $phongexponent calibration
env = mix(vec3(luma(env)), env, $envmapcontrast)      // contrast, 1.0 neutral
env = mix(vec3(luma(env)), env, $envmapsaturation)    // saturation, 1.0 neutral
env *= $envmaptint
fres = fresnelRanges.x + (fresnelRanges.y - ranges.x) * pow(1-NdV, ranges.z)   // §6.3a, [UNVERIFIED params]
col += env * fres * phongMask(if $basemapalphaphongmask)
```

Order note: contrast/saturation operate on the sampled env colour
(before tint/fresnel) — matches Source material semantics ("how the
reflection image is graded"), calibration-verifiable on a chrome-like
prop. No roughness/GGX: reflections are sharp (mip ≤2 by exponent
tier). Metalness/GGX would be a different material universe; Source
has neither.

**Explicitly no SSR.** Screen-space reflections are not in Source,
not needed for parity, and would sample a scene that (being forward,
no G-buffer) we do not retain in usable form. The baked cubemaps are
the reflections. Water's "reflection" is likewise the cubemap (§9),
except Source's projected-reflection mode which v1 does not implement
(§9, §13).

---

## 9. Water and refraction

HL2 water (`Water` shader, `$abovewater`, displacements/flat quads
with water material) is the one place Source does something genuinely
two-pass. Our pass 4/5 split (§3) mirrors it:

```
pass 4: refractSnapshot = copy(sceneHdr); depthSnapshot = copy(sceneDepth)
pass 5 (per water surface, back-to-front among translucent):
  N = scrolling double-sample normal map (uv0*timeFlow1, uv0*timeFlow2 flipped)
        // $water dudv/bump texture; flow offsets from material $...scroll keys [loader]
  duv = (N.xy - 0.5) * refractScale
  refr = sample(refractSnapshot, screenUv + duv)          // distorted scene behind water
  R = reflect(-V, N); refl = sampleCubemap(faceIdx, R)    // §8
  fres = schlick-ish(1-NdV)                                // Source uses its fresnel curve; calibrate
  shoreFade = clamp((distToScene - distWater) / fadeLen)  // from depthSnapshot linearised (§3.2)
  fogCol = underwaterFog if camera below surface else normal fog
  col = mix(refr, refl, fres) ; alpha = mix(minAlpha, 1, fres) * shoreFade
  col = apply_fog(col, distWater)  (or underwater density blend if below)
```

Details/decisions:

- **Screen UV** from clip position (`in.clip.xy / in.clip.w * 0.5 + 0.5`,
  Y-flip for wgpu UV origin) — no extra varying needed.
- **Depth linearisation:** `viewZ = proj[3][2] / (depth - proj[2][2])`
  style reconstruction from `invProj` (frame uniform); compare against
  water fragment's `-viewPos.z`. Both distances in view space.
- **`$abovewater`**: 1 = surface can be viewed from below (Source sets
  normals/flips for underside). v1: if camera is below the surface
  plane (CPU test per surface, uniform), flip N and use the refract
  term dominantly (viewing the scene through the surface from below).
  Underwater full-screen fog/tint when the *camera* is submerged:
  frame-uniform fog switch (§7.3 params swapped by CPU per frame based
  on camera-vs-water-volume test — cheap point-in-volume against
  visible water surfaces' bounds) + slight blue-green tint in tonemap
  pass input. Keep simple v1: camera-under test vs nearest visible
  water AABB.
- **Refract-only materials** (`$refract`, shader `Refract`): same
  snapshot + distortion, no cubemap term, alpha from base texture.
  Reuses `fs_water` with branch (§6.1 variant 13).
- **No projected reflection** (§8.3): Source water can reflect the
  actual scene via a mirrored render (`$reflect` in SDK water) —
  v1 uses cubemap only; mirrored-world rendering is a v2 candidate
  with real cost (second scene render). Documented divergence.
- Copy cost: full-screen `Rgba16Float` + depth copies ≈ 25 MB traffic
  @1080p — ~0.3 ms on reference GPUs. Skipped entirely when culling
  finds no visible water/refract surface (§3 pass 4).

---

## 10. Sky

### 10.1 2D skybox

- Source: 6-face sky material (`*_hdr`/`_rt` variants for HDR maps) on
  an implicit cube. Renderer draws it as a fullscreen cube:
  `vs_sky2d` emits a cube whose vertices are `camPos + dir * far`
  (position-independent trick: emit clip-space direction, set
  `z = w` in the vertex shader so depth = 1.0 exactly).
- Pipeline: `depthCompare=LessEqual`, `depthWrite=false`, no cull.
  Drawn in pass 3 (§3): survives only where nothing opaque wrote depth
  (depth still 1.0 from clear). **This replaces Source's "writes but
  clears" two-buffer dance with the standard single-buffer equivalent:**
  Source (DX9 era, no reverse-Z, tight depth precision) needed the
  sky to write depth then fix the depth buffer so later translucents
  tested correctly. With `LessEqual` at far + no write + translucent
  drawing after with `Less`, translucents in front of sky test against
  1.0 and pass — same end result, one depth buffer, no clear tricks.
- Sampling: direction = normalised view ray (from inv view-proj
  rotation part); face select identical to cubemap maths (§8.2) but
  sampling the sky cube texture (bound in group 3 for this pass, or
  reuse envmap slot pattern — implement as dedicated sky bind group
  layout instance of group-1 shape with the sky texture in b1).
- **Sky is never fogged.** Valve's `Sky` shader sets `MATERIAL_VAR_NOFOG` and its pixel
  shader returns `PIXEL_FOG_TYPE_NONE` ("This is never fogged", `sky_ps2x.fxc`). Horizon
  haze is authored into the sky textures, and the map's fog colour is chosen to match.
  Do **not** apply `apply_fog()` to the 2D sky cube; double-fogging is the failure mode.
  (An earlier draft of this section proposed an elevation-scaled sky-fog factor; that is
  withdrawn — see §A.4 "Sky fog blend".) The 3D skybox is ordinary geometry and *does*
  receive fog, using the `sky_camera`'s fog state (`WORLD.md` §8.2). If a 20th-anniversary
  capture ever shows the 2D sky fogged, re-add it behind a material flag.

### 10.2 3D skybox (`sky_camera`, scale 1/16)

3D sky geometry lives in the same BSP (flagged by brush material /
sky classification in loader) around a `sky_camera` entity. It is
rendered *as if* the main camera were the sky camera, with geometry
compressed by the entity's scale (default 16, i.e. 1/16) around the
main camera, preserving direction and, approximately, foreground
parallax/occlusion against the main world:

```wgsl
// vs_sky3d (sketch — exact SDK transform is a spike item, §14)
vec3 rel = (pos - skyCamPosSkyCoords) / skyScale;       // compressed offset
vec3 rot = rotMainFromSky * rel;                        // main cam rotation vs sky cam rotation
vec3 worldPos = camPos + rot;                           // rides with main camera
clip = viewProj * vec4(worldPos, 1.0)
```

(Sky-camera rotation handling: `sky_camera`'s own angles vs main
camera angles — Source renders the sky scene from the sky camera's
view matrix under the main projection; the sketch above is the
equivalent rigid-transform composition. Spike must confirm against
SDK `Render3DSkybox` before shipping; the pipeline slot and pass order
do not change either way.)

- Drawn **inside opaque** (§3 pass 1d) with depth write on: its
  relocated depth compresses to just inside the far plane region, so
  main-world geometry (nearer) correctly occludes it, and it occludes
  the 2D sky (drawn later, `LessEqual` fails where 3D sky wrote).
- Lighting: 3D sky surfaces are mostly unlit/lightmapped with their
  own lightmaps; treat with `fs_lightmapped`/`fs_unlit` + sky fog
  using *uncompressed* distance (`length(pos - skyCamPos)`) in
  `apply_fog` via a sky3d flag — compressed depth would under-fog.
- If a map has no `sky_camera`, skip pass-1d draws entirely.

### 10.3 Two-buffer summary

| Concern | Source (historical) | This design |
|---|---|---|
| 2D sky depth | Writes far depth, then depth cleared/fixed for later passes | `LessEqual`, no write; later passes test against cleared 1.0 — equivalent result (§10.1) |
| 3D sky vs world depth | Separate sky render with own depth handling into same framebuffer | Relocated geometry shares the one depth buffer; compression keeps it behind world (§10.2) |
| Resolution | Sky rendered at main res | Same |

---

## 11. Shader authoring workflow

### 11.1 Composition strategy (naga_oil: evaluated, not adopted)

`naga_oil` (Bevy's WGSL module composer) is **archived/unmaintained**
as of 2026; Bevy migrated to WESL. Adopting it now would pin us to a
dead dependency whose WGSL dialect drifts from stock naga. Decision:

- **v1: plain WGSL files + a trivial build/test-time concatenation.**
  One `common.wgsl` (frame/material structs, fog, cubemap sample,
  lightmap sample, fresnel) is textually prepended to each entry-point
  file by a small Rust helper (`concat!` of `include_str!`s at build;
  dev hot-reload path §11.6 reads and concatenates at runtime). No
  `#import` semantics, no virtual functions — helpers are plain
  functions, entry points are thin. This is deliberately boring:
  our shader count is ~10 entry points, not Bevy-scale.
- **WESL** is the named successor if module pain materialises
  (conditional compilation, typed modules). Maturity/31.0 compatibility
  `[UNVERIFIED]` — spike before adopting; do not block v1 on it.
- GLSL inputs: not used. All WGSL.

### 11.2 File layout (sketch)

```
shaders/
  common.wgsl        // structs, helpers (fog, cubemap, lightmap, fresnel)
  vs_world.wgsl  fs_lightmapped.wgsl  fs_vertexlit.wgsl  fs_unlit.wgsl
  fs_water.wgsl  fs_decal.wgsl  fs_sky.wgsl  fs_tonemap.wgsl  vs_sky3d.wgsl …
```

### 11.3 Permutation policy

**Runtime uniforms first; permutations are taxed.** Every `$param`
that can be a uniform field *is* (§5/§6). Permitted `PipelineKey`
axes, exhaustive list:

| Axis | Values | Why it must be a key |
|---|---|---|
| shader class (§6.1) | ~15 | different bodies/entry points |
| blend mode | opaque / cutout(no blend, discard) / alpha / additive / decal-modulate | pipeline state, not shader-expressible in wgpu |
| depth write | on/off | pipeline state |
| cull | back/front/none | pipeline state |
| sample_count | 1 (4 later) | render target config |
| surface format | swapchain format (tonemap pass only) | target format |

Everything else — detail on/off, envmap source, phong params, styles,
bump — is group-0/1/2 uniform data. WGSL `override` constants are
allowed for *structural* constants only (e.g. max styles loop bound if
made compile-time); each override value multiplies pipeline count and
must be justified in the key's doc comment. **Anti-patterns (reject in
review):** pipeline per material; pipeline per texture presence;
`shader_def` for material flags; generating a shader source string per
VMT. Target: ≤40 pipelines created per map load, most maps ~25.

Branch cost honesty: uniform branches in fragment (detail/env/bump)
are coherent per-draw (uniform per material) — GPUs predicated/null-
branch these cheaply; the texture sample behind a false branch costs
nothing. This is the right trade vs permutation explosion in wgpu,
where every pipeline is a driver compile (~10–100 ms hitch each).

### 11.4 `PipelineKey` design (sketch — API shape, not shipped code)

```rust
pub struct PipelineKey {
    pub class: ShaderClass,          // enum §6.1
    pub blend: BlendKind,            // Opaque|Cutout|Alpha|Additive|DecalModulate
    pub depth_write: bool,
    pub cull: CullKind,              // Back|Front|None
    pub sample_count: u32,           // 1 | 4
    pub target_format: TextureFormat,// sceneHdr except Tonemap class
}
pub struct PipelineCache2 {           // naming: avoid clash with wgpu::PipelineCache
    map: HashMap<PipelineKey, RenderPipeline>,
    layouts: SharedLayouts,           // group 0..3 layouts, created once
}
```

Bind-group *layouts* are created once globally and shared by all
pipelines (manual `PipelineLayout`, never `layout: "auto"` — auto
layouts make bind-group compatibility opaque and break hot-reload
mixing; explicit layouts also make RenderDoc/PIX captures legible).

### 11.5 Pipeline cache (wgpu)

If `Features::PIPELINE_CACHE` is present on the adapter: create a
`wgpu::PipelineCache` at startup, load persisted data from
`<cache_dir>/<wgpu::util::pipeline_cache_key(&adapter_info)>` (atomic
rename on save, `fallback: true`), pass it to pipeline creation.
Vulkan: documented to work. DX12/Metal: treat as no-op if feature
absent (`[UNVERIFIED]` in 31.0). Never block first frame on cache I/O;
create pipelines lazily on first use per key (first-seen hitch is
acceptable in a viewer; a startup hitch compiling all permutations is
not).

### 11.6 Hot reload + validation

- Shader sources: embedded by default. With env
  `SOURCE_VIEWER_SHADER_DIR=<path>`, runtime reads files from disk;
  a dev-only watcher (file mtime poll per frame is enough; no notify
  dependency required) rebuilds affected modules → creates replacement
  pipelines for existing keys → swaps map entries. Bind groups/layouts
  unchanged (same structs), so in-flight frames are safe across the
  swap (old pipelines dropped after submit — rely on wgpu refcounting).
- Validation: every composed shader goes through naga validation
  (`Composer`-free: `naga::valid::Validator` or wgpu's module creation
  error path) in debug/dev; failures panic with file+line in dev,
  and in release fall back to a magenta unlit pipeline + diagnostics
  entry (never a validation-error death).
- CI smoke (§11.7) creates every pipeline in §6.1 on each backend.

### 11.7 Cross-backend validation

wgpu/naga translates one WGSL to SPIR-V (Vulkan), DXIL (DX12), MSL
(Metal). Backend-specific WGSL pitfalls are real (immediates struct
rule §5.4, binding-array tiers §1.2, timestamp absence §1.2). Policy:
CI matrix runs a headless `wgpu-info`-style smoke binary on
Windows-DX12, Linux-Vulkan, macOS-Metal that (1) enumerates required
features/limits and prints gaps, (2) compiles all §6.1 pipelines with
a dummy scene, (3) renders 3 frames of a builtin test cube scene.
A pipeline that validates on one backend and fails on another is a
release blocker, caught here, not by users.

---

## 12. Performance and diagnostics

### 12.1 Frame budget table (1080p60, GTX 1660 class)

| Stage | Budget | Notes |
|---|---:|---|
| CPU: input + camera leaf/PVS | 0.3 ms | bitset ops only |
| CPU: chunk/prop cull + draw list build | 1.0 ms | ≤ few k chunks (§4.4); no allocation per frame (reused Vecs) |
| CPU: uniform/style upload + encode | 0.8 ms | one writeBuffer + pass encoding |
| CPU total (aim) | **≤3 ms** | headroom to 5 ms before GPU-bound |
| GPU: opaque pass | ≤6 ms | incl. overdraw; §3.4 revisit trigger |
| GPU: decals+sky | ≤0.7 ms | sky is fullscreen fragment-cheap |
| GPU: copies (water maps only) | ≤0.4 ms | skipped otherwise |
| GPU: translucent+water | ≤2.5 ms | worst case canals/citadel base |
| GPU: tonemap+UI | ≤0.6 ms | bandwidth-bound fullscreen |
| GPU total (aim) | **≤10 ms** | leaves margin inside 16.6 ms |
| Draw calls / frame | ≤1,200 visible | chunks+instances+decals |
| Triangles visible | ≤1.5 M | citadel exterior worst case |

### 12.2 Instrumentation

- **Timestamp queries:** if `TIMESTAMP_QUERY_INSIDE_PASSES` present,
  per-pass timestamps inside passes 1/5/7. Else encoder-boundary
  writes between passes (available on Metal incl. Apple per wgpu docs
  for `TIMESTAMP_QUERY_INSIDE_ENCODERS` `[UNVERIFIED on Apple Silicon —
  probe at runtime]`). Resolve asynchronously every 30 frames into a
  ring; stale data is fine (rolling average overlay).
- **Labels everywhere:** `CommandEncoder`/`RenderPass` labels,
  pipeline labels = `PipelineKey` debug string, texture labels
  (material path), bind-group labels (material path). In RenderDoc/PIX
  an unlabelled resource is a bug.
- **Counters overlay (F-key debug HUD):** visible chunks, draws,
  triangles (CPU-side sums from culling — no GPU occlusion query),
  materials bound, frame ms CPU/GPU, adapter name/features dump.
- **Debug views (PipelineKey-gated impostor shaders):** overdraw heat
  (additive accumulation into sceneHdr with a dedicated blend variant,
  readback-free: toggle renders zinc… implement as `DebugOverdraw`
  class reusing `fs_unlit`), face-id view (face record index → colour),
  lightmap-only view (`fs_lightmapped` with a debug uniform zeroing
  albedo). These three views pay for themselves the first time a
  parity bug is filed.

### 12.3 Capture workflow

| Platform | Tool | Notes |
|---|---|---|
| Windows DX12 | RenderDoc (Vulkan/DX12) + PIX | PIX for DX12 timeline/memory; RenderDoc for pass inspection. Launch with backend forced (§11.7 flags) — capture the *failing* backend, not the convenient one. |
| Linux Vulkan | RenderDoc + `VK_LAYER_KHRONOS_validation` | wgpu validation + Vulkan validation both on in dev (`WGPU` validation layers are on by default when the `validation` feature… probe `[UNVERIFIED env]`; rely on wgpu's error scopes in code as the portable signal). |
| macOS Metal | Xcode GPU Frame Debugger + Metal signposts | `os_signpost` intervals around passes in dev builds; capture .metal replay. Apple Silicon has no in-pass timestamps (§1.2) — rely on Xcode timing. |

All shader changes: capture the 5 canonical views (§7.4) pre/post.
Parity is judged from captures, not memory.

### 12.4 Memory budget + streaming hooks

| Class | Budget (citadel-class map) | Policy v1 |
|---|---:|---|
| Textures (material+lightmap+cubemap, incl. mips) | ≤350 MB | Load all referenced by visible-PVS-independent map content at map load. |
| Geometry (world+props+instances) | ≤80 MB | §4.6 math fits easily. |
| Frame targets | ~35 MB @1080p (HDR+depth+2 snapshots) | Recreated on resize; snapshots allocated lazily on first water. |
| Staging/misc | ≤50 MB | Load-time only, freed after upload. |

Streaming (v1 seam, not v1 feature): `TextureManager` interface is
`ensureResident(material) / evict(material)` with a load-all default
impl. The renderer must never hold a raw `wgpu::Texture` outside the
manager for material textures (bind groups hold manager-issued views
and are rebuilt on eviction — expensive, so eviction is whole-material
and LRU-by-last-visible-frame, designed now, enabled when a map
exceeds budget). Async upload queue (VTF decode on worker threads →
staging ring) is the loader's concern; renderer contract is only
"views appear when `ensureResident` completes". Do not design buffer
code assuming textures are immortal.

### 12.5 Perf checklist — 86 MB citadel map

Run per release candidate; record in the capture session notes:

- [ ] Spawn views: exterior overlook (whole citadel + sky), interior
      fall shaft, canal water level, foggy street — 60 fps sustained
      (rolling avg, not best frame) on GTX 1660 + M1.
- [ ] Draw calls ≤1,200 and CPU frame ≤3 ms in exterior view (§12.1).
- [ ] Overdraw view <2.5× in interior; if exceeded, evaluate §3.4
      depth prepass on this map specifically.
- [ ] First-frame time after map load <5 s on SSD (parse+VTF decode+
      upload); pipeline lazy-compile hitches during first walk <50 ms
      (cache §11.5 should shrink across runs on Vulkan).
- [ ] VRAM/unified memory ≤ budget (§12.4) via wgpu allocator report
      where available (`generate_allocator_report` — Metal returns
      None `[UNVERIFIED]`; fall back to OS process footprint).
- [ ] Resize to 16:10 1920×1200: no aspect stretch, no target leak
      (snapshot textures recreated lazily).
- [ ] No visible water-copy hitch when entering canal view (copy
      allocated at load if water entities exist, not on first sight).

---

## 13. What NOT to do in v1 (explicit deferrals)

| Don't | Why | Revisit when |
|---|---|---|
| Shadow maps (any kind) | Lighting is baked; dynamic shadows would not match VRAD and double the pass graph | A fixture needs moving-object shadows (dynamic-props phase) |
| Dynamic GI / light probes / DDGI | Same; lightmaps *are* the GI | Never for world; N/A phase 1 |
| SSR / planar reflections | §8.3: cubemaps are the Source model | Water projected reflection only (§9), behind cost review |
| PBR (GGX/metalness/roughness workflow) | Materials have no such parameters; would actively break parity (§6/§8) | Never — Source model is fixed-function-ish Phong+env |
| TAA / temporal anything | Motion-vector machinery, ghosting on flicker styles, non-goal parity | Post-v1 AA discussion only (§3.5) |
| GPU-driven culling (compute frustum/PVS, GPU indirect) | CPU chunk culling ≪1 ms (§4.4); GPU path costs barriers/limits/debuggability | Draw-list CPU >2 ms profiled |
| Bindless (`TEXTURE_BINDING_ARRAY` megadraw) | Backend tier variance, partially-bound Metal risk (§5.3) | Material bind switches >1 ms CPU profiled |
| Compute light culling / Forward+ clustering | No dynamic lights to cull (§2.3) | Dynamic point lights on props phase |
| Mesh shaders | wgpu support is Vulkan-first, WGSL mesh on Metal has panicked in testing `[UNVERIFIED, 2026 reports]`; chunking already solves draw count | wgpu ≥32 + Metal path stable |
| Ray queries / RT reflections | Same tier of risk; wrong model anyway (§8.3) | Never for phase-1 parity |
| Soft particles | Needs depth in generic translucent; do water's version first | After water (§9) ships and profiles |
| Animated materials texture flipping (`$frame` spritesheets etc.) | CPU uniform updates only (`$color2`); texture-array frame select is a v2 material-uniform extension | A map whose look depends on it (checklist during calibration) |
| Multi-threaded command encoding | wgpu encoders are cheap to build single-threaded at our draw counts; thread-ownership of bind groups/ring adds risk | CPU encode >2 ms profiled |

Deferral discipline: each row names the *measurement* that reopens it.
No speculative systems work in phase 1 beyond the seams noted
(streaming interface §12.4, ssbump escalation §6.5, style/LUT hooks
§7.5a).

---

## 14. Open decisions, risks, calibration spikes

Items the human (or a spike) must settle; none block writing the
loader/renderer skeleton, all block calling parity done.

| # | Decision / risk | Blocks | Default assumed above |
|---|---|---|---|
| D1 | LDR lightmap gamma interpretation (§7.4) — biggest single parity lever | Screenshot parity | `lightmapGamma` uniform, start 1.0, tune on canonical views |
| D2 | True Source pipeline of the *20th Anniversary* build (sRGB-correct?) `[UNVERIFIED]` | D1 method | Calibrate against anniversary captures, not 2004 memory |
| D3 | Exact Source fog curve (linear/exp/exp2); 2D sky confirmed unfogged (`VERIFICATION.md` V5) | Foggy maps | Linear/exp/exp2 approximations, tune constants; `NOFOG` already verified |
| D4 | 3D-skybox exact transform vs SDK `Render3DSkybox` (§10.2) | Maps with `sky_camera` (citadel exterior) | Rigid-composition sketch; spike before relying |
| D5 | `$phongfresnelranges` parameterisation + `$phongexponent`→mip map (§6.3a/§8) | Chrome/specular props | Linear-in-power fresnel, exponent→mip tier; spike vs SDK shader |
| D6 | Detail blend mode enum→formula (§6.4) `[UNVERIFIED]` | Textured surfaces with `$detail` (many) | Modulate default; spike vs SDK |
| D7 | DecalModulate blend-factor support per backend (§6.6) | Poster/decal-heavy interiors | Try `DstColor`; fallback degrades decal look, logged |
| D8 | Lightmap style atlas packing + pattern timing table (§7.2) — needs BSP doc's lump layout first | Flickering-light maps | Loader-normalised contract; renderer loop ready |
| D9 | `$ssbump` texture channel packing + whether fake-lite passes eyeball test (§6.5) | Close-up plaster/rock | Fake-lite (specular-only perturb) |
| D10 | Tonemap curve constants + `env_tonemap_controller` exposure semantics (§7.5b) | HDR maps / bright exteriors | Soft-clip with uniform constants, tune |
| D11 | Prop lighting double-count rule: baked model light vs instance leaf ambient (§7.2) | All props | Spike on one model + one leaf, then codify |
| D12 | MSAA default (§3.5) and HDR swapchain (§1.3) — product calls | Ship config | 1×, SDR for v1 (this doc); human may override to 4×/HDR after §12 numbers |
| D13 | Cubemap face order + LDR/HDR lump precedence (§8.1–8.2) `[UNVERIFIED]` | All reflections | `+X,−X,+Y,−Y,+Z,−Z`; HDR wins if present |
| D14 | Normal-map green convention per VTF (§6.5) `[UNVERIFIED]` | Bumped props | Loader flips per VTF flag |

Highest-risk three (called out for the human): **D1** (colour/lightmap
interpretation — every pixel), **D4** (3D sky transform — citadel
exterior correctness), **D5/D6** (specular/detail formulas — every
prop and most walls). Build the screenshot harness (§7.4) before
tuning any of them.

---

*End of draft v0.1. Sibling contracts referenced: BSP lump layouts and
entity keyvalues (level-format doc), VMT/VTF parsing and texture
upload (material doc), camera/controls and PVS leaf computation
(world/gameplay doc). Where this doc says `[UNVERIFIED]` or "loader
owns", the sibling doc or a spike is the source of truth — this doc
owns only how bits become pixels.*

---

## Source shader transliteration

> Added 2026-12-13. This section amends §6/§7/§11: the user directive is
> to reproduce Valve's shader *mathematics* in original WGSL wherever
> that is possible, and to say so explicitly where it is not. It does
> not amend the forward pipeline choice (§2) or the frame graph (§3)
> except where noted in the cross-check appendix that follows.

### A.1 Verdict up front

Transliterate **formulae and data-dependent behaviour**, not the DX9
code structure. Valve's stdshaders are C++ "shader dictionaries" plus
HLSL fragments compiled into dozens of register-allocation variants;
the portable, parity-bearing content is a handful of math blocks
(fresnel ranges, envmap grading, detail blends, bumped-lightmap basis
weights, water refract/reflect composition, fog point). Those port
cleanly to WGSL `common.wgsl` helpers (§11.1) shared by our entry
points. The DX9 state machine around them (constant registers,
`SHADER_SPECIFIC_CONST`, fixed-function fog/alpha fallbacks, ps_1_4/
ps_2_x variant files) does not port and is not attempted (§A.6).

Priority order (payoff first, §A.2): `LightmappedGeneric` →
`VertexLitGeneric` (incl. Phong/Skin subset) → `WorldVertexTransition`
→ `Water` (HL2 classic branch) → `Sky` → `DecalModulate`. First three
share one skeleton and cover essentially every pixel of a walkaround.

### A.2 Where the reference material lives

| Source | Location | What it is | Trust level |
|---|---|---|---|
| Public SDK (primary) | `ValveSoftware/source-sdk-2013`, `src/materialsystem/stdshaders/` on GitHub, e.g. https://github.com/ValveSoftware/source-sdk-2013/blob/master/src/materialsystem/stdshaders/lightmappedgeneric_dx9.cpp | C++ shader dictionaries (`BEGIN_VS_SHADER`…`SHADER_PARAM` tables: parameter names, defaults, types) in `*_dx9.cpp` / `*_dx9_helper.cpp`; shared HLSL in `common_ps_fxc.h`, `common_vs_fxc.h`, `common_fxc.h`, `common_vertexlitgeneric_dx9.h`, `common_lightmappedgeneric_fxc.h`; per-variant shader texts as `.fxc`/`.psh`/`.vsh` files and/or embedded C strings selected via `pShaderSrc`-style plumbing in helpers. Exact embedding mechanism varies by file/branch `[UNVERIFIED]` — the tree contains both standalone shader files and helper-generated variants. | Authority for *intent*: parameter dictionaries, defaults, formula shape. This is the Orange Box-era branch, not the Anniversary build (below). |
| Shipped game shader cache | User's HL2 install: `bin/shaderapidx9.dll` and compiled shader caches (`shaders/fxc`-style trees) | DX9 bytecode (vs/ps 2.x/3.x-era). Disassembly-only reference. Contains no readable parameters, no VMT defaults, and may not correspond to the SDK 2013 source version. | Low: useful only to confirm "the shipped build does X at this pixel", never as a source of parameters. Do not build tooling that depends on parsing it. |
| 20th Anniversary build | Shipped game (2024 re-release) | Internals `[UNVERIFIED]`: contemporary reports describe a modernised engine branch. Treat SDK 2013 + noclip (below) as the *look* reference and the Anniversary build's pixels (captured by us, §A.5) as ground truth. Where they disagree, captures win. | Ground truth for screenshots only. |
| VDC wiki (behaviour prose) | https://developer.valvesoftware.com/wiki/Shader · https://developer.valvesoftware.com/wiki/List_of_VMT_parameters · https://developer.valvesoftware.com/wiki/$phong · https://developer.valvesoftware.com/wiki/$envmap · https://developer.valvesoftware.com/wiki/Lightmap · https://developer.valvesoftware.com/wiki/Bump_mapping · https://developer.valvesoftware.com/wiki/Cubemap · https://developer.valvesoftware.com/wiki/Water_(shader) · https://developer.valvesoftware.com/wiki/Skybox · https://developer.valvesoftware.com/wiki/2D_skybox | Parameter semantics as understood by mappers: defaults, ranges, which shader honours which `$param`, gotchas (e.g. `$abovewater` required, sky `$nofog`/`$ignorez`). | Secondary. Wikis contain errors and CS:GO-era additions (brush `$phong` on LightmappedGeneric is CS:GO+, not HL2 — do not import it into HL2 parity scope `[UNVERIFIED per-game applicability; check per parameter]`). Cross-check against SDK dictionaries. |

Per-shader SDK files for the port list (all under the `stdshaders/`
path above): `lightmappedgeneric_dx9.cpp` (+ `_helper.cpp/.h`,
`common_lightmappedgeneric_fxc.h`, `lightmappedgeneric_ps2x.fxc`,
`lightmappedgeneric_vs20.fxc`), `vertexlitgeneric_dx9.cpp`
(+ `common_vertexlitgeneric_dx9.h`, skin/phong helpers),
`worldvertextransition_dx9.cpp` (+ dx8 helper for the blend-factor
essence), `water_dx9.cpp` (+ `water_ps2x_helper.h`), `sky_dx9.cpp`,
`decalmodulate_dx9.cpp`, and for reference-only: `sprite_dx9.cpp`,
`shadow_dx9.cpp`, `refract.cpp`. `[UNVERIFIED: exact filename for the
sky dictionary in every branch — verify in-tree before citing in code
comments.]`

### A.3 Transliteration plan per shader

Input sets use our §5 bind-group slots (G1 b1 base, b2 detail, b3 base2,
b4 bump, b5 envmap-$named, b6 misc/masks) — several Source textures
(bumpmap2, bumpmask, envmapmask, blendmodulate, phongexponenttexture,
selfillummask, decaltexture) exceed the six slots sketched in §5.1.
Amendment: G1 grows to ≤10 texture bindings (base, base2/decal,
bump, bump2, bumpmask, detail, envmapmask, blendmodulate,
phongexponent, selfillummask/lightwarp); still one bind group, still
≤32 bindings (§1.2 headroom is ample). Dummy-texture policy (§5.1)
unchanged.

| Shader (priority) | Inputs beyond §4.2 vertex | Math blocks to reproduce 1:1 (in WGSL helper form) | WGSL mapping in our design | Skip / diverge |
|---|---|---|---|---|
| **LightmappedGeneric** (1) | base; detail; bump (+bump2/mask); envmap (face cubemap §8 overrides `$envmap`); envmapmask; selfillummask; decaltexture. Constants: modulation colour, alpha-test ref, detail blend factor/mode, envmap tint/contrast/sat/lightscale, fresnel ranges | base×lightmap; bumped-lightmap 3-basis weighting (§A.4); detail blend (§A.4); envmap grading chain; self-illum (mask/fresnel); in-shader decal mix; fog last | `fs_lightmapped` body (§6.2) becomes: shared `shade_generic()` with `useLightmap=true`. Bumped slices sampled from same array texture slices 1–3 (§A.4, cross-check §B.3). | Flashlight/projected-texture path (no flashlight in viewer v1). `$seamless_*` triplanar sampling of base/detail/bump: implement as helper branch — HL2 displacements use it; cost is 3 samples when on (§B.2). |
| **VertexLitGeneric / Phong(Skin)** (2) | base; bump; envmap(+mask); phongexponenttexture; lightwarp. Constants: phong tint/boost/exponent/fresnelranges, halflambert flag | vertex/ambient-cube + top-4 world-light diffuse (§B.6); half-lambert wrap; phong specular RoL pow ×NoL×fresnel; spec mask chain; envmap chain shared with above | `fs_vertexlit` = same `shade_generic()` with light term from instance LightCache (ambient cube + ≤4 lights, §B.6) instead of lightmap. Static-baked props: light term = model vertex lighting (gamma-decoded — §A.4 row "static vertex lighting"). | Skin-specific warp/rim extras `[UNVERIFIED HL2 relevance — characters are out of scope; props with $phong on VertexLitGeneric are in]`. Rimlight proper is a TODO even in noclip (§B.2). |
| **WorldVertexTransition** (3) | + base2, blendmodulate texture; blend factor from vertex alpha (displacement alpha grid / face vertex colour) | `f = smoothstep(min,max,vertexAlpha)` where min/max from blendmodulate `.g∓.r` when present; `base=mix(base,base2,f)`; remainder identical to LightmappedGeneric | Variant 3 (§6.1) is `fs_lightmapped` with base2 branch — no separate entry point needed. Displacement alpha → vertex colour alpha at load (§6.4). | DX8-era separate path. CS:GO brush-phong extras (out of scope, §A.2). |
| **Water** (HL2 classic) (4) | normalmap (du/dv-style), refract snapshot, reflect (cubemap or projected RT), depth snapshot, lightmap (only for `$lightmapwaterfog`) | refract offset `projUV + bumpNormal.xy*bumpStrength*refractAmount*(1-fogBend)`; in-front-of-distorted-sample guard; height-based refract fog; `final = refract + reflect*fresnelTerm5-mixed`; fog last | `fs_water` (§9) with formulae replaced by §A.4 water row. Snapshot is linear pre-tonemap in our graph, so no divide-back-out (noclip needs it, §B.4). | Flowmap water (L4D2+, not HL2). Projected reflection view: v1 uses cubemap path only (§9); cheap/expensive distance switching simplified to always-cubemap. |
| **Sky** (5) | `$basetexture` or `$hdrbasetexture`; `$hdrcompressedtexture` (HDR skies); `$color` scale | sample × colour scale; HDR-compressed 4-tap bilinear reconstruction ×alpha, ×8 colour scale (noclip constants `[UNVERIFIED vs SDK sky_dx9]`); **no fog term in shader** (`$nofog` semantics) | `fs_sky2d` (§10.1) + HDR-compressed decoder branch keyed by material flag. Drawn as camera-centred far cube (§B.4). | Our §10.1 sky-fog blend: **superseded** — see cross-check (§B.4). Sky horizon haze is authored in the texture. |
| **DecalModulate** (6) | base (modulate) texture, sampled **non-sRGB** | `dst = dst × src` via reversed blend factors; **not tonemapped** (post-tonemap placement in Source order) | Special case in our graph: either (a) decal pass after tonemap with multiply blend on the swapchain target (needs tonemap pass to not be final — restructure pass 7/8: tonemap→decalmodulate→UI), or (b) accept linear-space multiply before tonemap and log divergence. Preference: (a) — it is a one-pass move and matches Source's LDR-framebuffer semantics. `[UNVERIFIED: wgpu BlendFactor::DstColor/SrcColor support per backend — probe; fallback (b).]` | Decal *projection/clipping* against walls is loader/geometry territory (baked quads, §6.6), not shader math. |

Shared helpers extracted once into `common.wgsl` (§11.1):
`fresnel2`, `fresnel2Ranges`, `fresnel5`, `envmapGrade()`,
`detailBlend(mode,…)` (all modes §A.4), `bumpedLightmap()`,
`ambientCube()`, `halfLambert()`, `applyFog()` (point: last, §A.4),
`sampleSeamless()`. Transliteration work is writing these helpers from
the formulae, then deleting the branches that the parity harness (§A.5)
proves unnecessary — not the reverse.

### A.4 Math parity table

Formulae as behaviour (read SDK dictionary + common headers for the
canonical statement; constants marked `[UNVERIFIED]` need the spike).
"Divergence" = where our WGSL necessarily differs from DX9 Source.

| Block | Source formula (text) | Divergence in ours |
|---|---|---|
| Lightmap × base | `diffuse = diffuseLight * albedo.rgb`; albedo includes vertex colour (`$vertexcolor`) and, for non-lightmapped, modulation colour. Lightmapped modulation colour is a lightmap-scale factor, *not* a tint `[per noclip comment — UNVERIFIED vs SDK]`. | Lightmap sample is sRGB/gamma-decoded per §7.4 calibration; Source DX9 sampled raw bytes into an 8-bit pipeline. The `lightmapGamma` uniform exists precisely to absorb this. |
| Lightmap data decode | Lump luxels are **RGBE** (`colorRGBExp32`: r,g,b bytes + signed exponent byte): `lin = byte * 2^exp / 255` — *not* RGB888+normal-byte (see §B.3; this supersedes the §7.1 sketch). Bumped faces: lump sets 2–4 are directional basis lightmaps, not extra styles. | We decode RGBE→linear at load into `Rgba16Float` pages (memory §B.3). Exact values, no RGBM quantisation (noclip quantises — §B.3). |
| Bumped lightmap (diffuse bump) | Basis vectors `g_RNBasis0/1/2` = the 3 vectors `(√3/2,0,√(1/3))`, `(−√(1/6),±√(1/2),√(1/3))`. Influence `wᵢ = saturate(dot(N_tangent, basisᵢ))` (or, for `$ssbump`, the bump sample's rgb directly = precomputed weights); optional `×(1/√3)` renormalisation (`$ssbumpnormalize`). `light = Σᵢ sliceᵢ₊₁ * wᵢ`. Disabled by `$nodiffusebumplighting`. | Same maths; slices are array layers 1–3 of the same page texture (no extra binding). |
| `$ssbump` normal | Bump texture is *pre-convolved*: world/tangent normal reconstructed as `normalize(basis0*s.r + basis1*s.g + basis2*s.b)`; tangent-space normal for other uses derived from that. Detail mode 10 (`SsbumpBump`) additionally scales influence by `mix(1, 2*detail, base.a)`. | **Upgraded from §6.5 fake-lite:** with slices 1–3 available, real ssbump weighting is ~10 lines in `bumpedLightmap()`. Do the real thing; §6.5's "specular-only perturb" is superseded. Remaining divergence: none known in the weighting math itself. |
| Detail blend (`$detailblendmode` 0–12, `$detailblendfactor` f, detail sample D, base B) | 0 MulDetail2: `B*mix(1,2D,f)` · 1 RgbAdditive: `B+D*f` (detail loaded sRGB *only* in this mode) · 2 DetailOverBase: `mix(B.rgb,D.rgb,f*D.a)` · 3 Fade: `mix(B,D,f)` · 4 BaseOverDetail: `mix(B.rgb,D.rgb,f*(1−B.a))`, alpha=D.a · 5 RgbAdditiveSelfIllum: post-light `+D*f` · 6 …ThresholdFade: post-light remapped add (piecewise on f≷0.5) · 7 Mod2xSelectTwoPatterns: `B*mix(1,2*mix(D.r,D.a,B.a),f)` · 8 Multiply: `mix(B,B*D,f)` · 9 MaskByDetailAlpha: `saturate(saturate(2B)*D.a+(1−D.a))*D.rgb` · 10/11 ssbump (above/average-luma) · 12 AlphaMaskBaseTexture (WorldTwoTextureBlend) | Branch on uniform int mode (§6.1 policy). Post-lighting modes 5/6 apply after diffuse (hook exists in §6.2 skeleton). sRGB tagging of detail texture is mode-dependent — loader must know mode before upload (noclip does exactly this). |
| Seamless sampling (`$seamless_base/detail`, `$seamless_scale`) | Triplanar: weights `N²` per world axis, sample XY/YZ/ZX projections scaled by world pos × scale, weighted sum (PC branch; X360 branch subtracts 0.3 bias + renormalises — not ported). | Helper branch in base/detail/bump sampling. Costs ×3 samples when on; HL2 displacement materials use it — not optional for outdoor parity. |
| Envmap fresnel | Non-phong: `fres = pow(1−saturate(NdV), 2)`. Phong: two-range remap of that: `f≤0.5 ? mix(r.x,r.y, f/0.5) : mix(r.y,r.z,(f−0.5)/0.5)` (`$phongfresnelranges`). Water uses term5 mixed toward 1 by reflectance 0.2. | Identical helpers; `dot` saturations explicit (DX9-era code relied on saturating arithmetic in places `[UNVERIFIED]`). |
| Envmap grading chain | `env *= $envmaptint * envmapMaskTex(if $envmapmask) * (1−base.a)(if $basealphaenvmapmask) * (bumpMask.a / bump.a if respective mask flags)` → `env = mix(env, env², $envmapcontrast)` (default 0) → `env = mix(luma(env), env, $envmapsaturation)` luma weights `(0.299,0.587,0.114)` → `env *= mix(fresnel, 1, $fresnelreflection)` (default 1 ⇒ full fresnel) → `env *= mix(1, saturate(diffuseLight), $envmaplightscale)` (default 0 ⇒ no light scaling) | Order reproduced exactly; note `$envmaplightscale` was missing from §8.1 (added §B.2). Cubemap sampled from our atlas (§8.2) or named texture; `g_EnvmapScale` is 1.0 in noclip's reading `[UNVERIFIED vs SDK]`. No mip-by-exponent in Source envmap path — sharp reflections (our §8.3 mip tier idea dropped). |
| Phong specular | `R = reflect(N,V)` (Source form `2(N·V)N − V` for unit N,V); `specᵢ = pow(saturate(R·Lᵢ), exp) * saturate(N·Lᵢ) * lightColᵢ * attenᵢ * fresnel` summed over lights; exponent from `$phongexponent` or texture: `1 + $phongexponentfactor * tex.r` (factor default 149); tint: `$phongtint*$phongboost`, or if `$phongalbedotint` + exponent texture: `mix(boostScalar, albedo*$phongalbedoboost, tex.g)`; mask: `$basemapalphaphongmask` ⇒ base.a, else bump.a if bump present, else 1; `$invertphongmask` inverts. Diffuse for phong is forced half-lambert. | Our single-sun specular (§6.3a Blinn) is **superseded**: Source uses reflection-vector pow (Phong, not Blinn) per light, scaled by NoL. With one directional + LightCache lights (§B.6) the loop is ≤4 lights. |
| Half-lambert | `w = (saturate-ish(NdL)*0.5+0.5)²` (noclip form; SDK form `[UNVERIFIED]` clamp details) | Shared helper; forced on for phong. |
| Static vertex lighting (props) | `diffuse = GammaToLinear(vertexLight * 2.0)` (`pow(c,2.2)`); 3-set variant mixes three sets by bump-basis influence (normalised), or equal thirds without bump | Loader folds the ×2/gamma into vertex colour? **No** — keep raw in model data, apply in shader, so debug views can show either; cost nil. |
| Alpha test point | Discard after albedo×vertexcolour, before diffuse/specular accumulation: `if (albedo.a < $alphatestreference) discard` (reference default `[UNVERIFIED]` — VMTs that set `$alphatest` usually also set reference; SDK dictionary default is the authority) | Same point in `shade_generic()`. Note Source's alpha-writeback wart (depth→alpha fixup in helper, §A.6) is *not* reproduced — our HDR target alpha is unused. |
| Translucency | Framebuffer alpha blend in Source's output space (gamma/LDR on DX9 path, HDR-linear when tonemapping in later branches — branch-dependent `[UNVERIFIED]`) | We blend in linear (§7.4 item 4). Known divergence, accepted; glass edges may differ by <1 LSB-step visually. |
| Fog application point | Last shading op per fragment: all terms (diffuse+specular+env+selfillum+decal) fogged together; factor from world distance, linear invlerp(start,end), clamped by maxdensity, **squared** to approximate fixed-function HW fog ("Square the fog factor…" — noclip comment on Valve behaviour) | `apply_fog()` called at end of every scene fragment (§6.2). Exponent/exp2 modes from §7.3 retained as extension; squared-linear is the HL2 default path. Additive materials: fog colour forced black (noclip `blackFogParams` for additive — adopt). |
| Gamma / tonemap order | Scene rendered linear-HDR (HDR maps) → fog in linear → tonemap scale applied at output (`OutputLinearColor: rgb *= toneMapScale`; curve/post in separate passes) → gamma encode/copy to screen. LDR maps: no curve, gamma only. DecalModulate bypasses tonemap entirely. | Our pass 7 (§7.5) same order: correction → exposure/scale → curve → encode. Divergence: hardware sRGB encode vs Source's shader gamma — calibration item D1/D2 (§14), unchanged. |
| Water composition | `refractCol = refractSample(distortedUV) * refractTint`, then `mix(refractCol, waterFogColour, heightFog)` where heightFog from reconstructed scene world pos vs water surface height / eye height / fogRange(`$fogend−$fogstart`), waterFogColour optionally lightmap-modulated (`$lightmapwaterfog`, bumped variant uses basis slices) · `reflectCol = reflectSample * reflectTint` · `final = refractCol + reflectCol * mix(pow(1−NdV,5), 1, 0.2)` · then normal fog | Adopted wholesale (§B.4). Reflection source: cubemap (`$reflectamount<0` convention) in v1; projected RT is the expensive branch (§A.6). Alpha: opaque-ish (final alpha from blend factor only in flowmap branch; classic HL2 water writes alpha 1 and relies on refract/reflect mix — `[UNVERIFIED vs SDK water helper]`, spike item). |
| Sky fog blend | **There is none in the sky shader.** `$nofog` is always set for Sky materials; horizon blend is authored into sky textures + fog colour chosen to match. | §10.1 sky-fog application **removed** (cross-check §B.4). If a future capture proves anniversary sky *is* fogged, re-add behind a material flag. |

### A.5 Validation: shader-parity harness

Transliteration without captures is astrology. Minimum harness
(extends §7.4's screenshot-diff requirement):

- **Pose files.** `--pose <file>` (also usable by the game for
  debugging): lines `map <bsp>`, `pos <x y z>`, `angles <pitch yaw roll>`,
  `fov <deg>`, `leaf <id|auto>`, `exposure <fixed|auto> <scale>`,
  `gamma <srgb|2.2>`, `time <s>`, `styles <override…>`. Deterministic:
  same file ⇒ same pixels (time frozen, style patterns evaluated at
  fixed t, exposure fixed unless pose says auto with warm-up frames=120).
- **Golden diff.** Render pose → PNG (post-tonemap swapchain readback
  via `copyTextureToTexture` to a map-able buffer or PNG screenshot
  path). Compare vs reference capture from the real game at the same
  pose (manual camera placement in HL2 console: `noclip`, `setpos`/
  `setang` values transferred into the pose file). Metrics per pose:
  mean abs diff, % pixels with Δ>8/255 in any channel, worst-region
  bounding box. Pass bar for "transliterated": mean <1.0/255 and
  Δ>8 fraction <0.5% on its canonical pose — then residual goes on the
  divergence list with a reason, not a shrug.
- **Canonical pose per shader** (map, view): LightmappedGeneric —
  sunlit plaster/brick street (`d1_trainstation_01`); WorldVertexTransition
  — displacement blend seam (canal/coast `d2_coast_01`); VertexLit/Phong —
  prop_cluster midground (`d1_town_01`); Water — canal surface at
  grazing angle + looking down (`d1_canals_*` / citadel base);
  Sky (+HDR compressed) — exterior horizon with fog (`d2_coast_01`
  overlook); DecalModulate — poster wall close-up. `[UNVERIFIED map
  choices — confirm poses show the feature dominant in frame.]`
- **Per-shader known-divergence list:** a checked-in table (this doc's
  §A.4 "Divergence" column, copied into harness output) that must name
  every accepted delta with its cause code: `GAMMA` (colour-space),
  `LINBLEND` (linear blending), `NOCUBEMIP`, `NOREFLECTVIEW`, `AA`.
  A diff regression without a list entry is a bug; with one, it's a
  documented decision.
- **Checklist per shader port:** ☐ dictionary defaults transcribed
  ☐ each `$param` branch exercised by ≥1 pose ☐ formula constants
  `[UNVERIFIED]` cleared or listed ☐ provenance comment present (§A.7)
  ☐ canonical pose diff at bar ☐ divergence list updated.

### A.6 Explicitly "not possible / not worth it"

| Item | Reason |
|---|---|
| ps_1_4/ps_2_0/ps_2_3/ps_3_0 register-variant files, `SHADER_MODEL`, `$X360`, `$PIXELSHADER` preprocessor soup | These exist to fit DX9 register budgets. WGSL has no equivalent constraint; porting the *variant structure* would multiply pipelines (§11.3) for zero visual gain. Port the math once. |
| Fixed-function fallbacks (FF fog approximation beyond the squared-factor emulation, FF alpha blend quirks, depth-to-dest-alpha fixup pass in lightmapped helper) | Artefacts of DX9 pipelines that no longer exist. The squared fog factor *is* ported (one line); the alpha fixup exists only because DX9 alpha-test couldn't write dest alpha — our HDR alpha is dead weight. |
| Shipped DX9 bytecode as a build/read dependency | §A.2: disassembly reference at best; brittle, version-skewed, parameter-free. Captures replace it. |
| Flashlight / projected-texture with shadowmap PCF (VertexLitGeneric `USE_PROJECTED_LIGHT`) | No flashlight actor in a viewer; `env_projected_texture` is a gameplay-lighting feature for a later phase. The PCF5 shadow sampling is 20 lines when needed. |
| Full Skin shader (character warp, rimlight systems, gonochromatic extras) | Characters are out of scope; props-as-Phong is covered by the VertexLit subset. noclip itself leaves rimlight TODO. |
| Sprite orientation modes (`parallel_upright` etc.), particle/cloak/toon shaders, `shadow_dx9` | Later phases or non-goals; sprite *entry* already reserved (§6.1). |
| Water flowmaps, sludge parallax layer, `$lightmapwaterfog` bumped variant | L4D2-era features (`$flowmap` absent in HL2). Classic branch only. `$lightmapwaterfog` non-bumped variant is cheap once water ships — include; bumped variant needs water-surface basis slices — defer. |
| Expensive projected water reflection (mirrored scene render) | A second scene render per water view; cubemap path is the documented v1 divergence (§9). Revisit only if canal captures fail visibly. |
| Bicubic lightmap filtering seen in some branches/forks | `[UNVERIFIED relevance to shipped HL2]` — Source hardware-filtered luxels bilinearly; if captures show shimmer we revisit. |
| Helper C++ state logic (`Draw…/Init…` SetState calls, blend/cull/depth setup) | That logic is *our* PipelineKey/material-uniforms (§6.1/§6.3 tables already encode its decisions). Transliterating C++ state code would be transliterating DX9. |

### A.7 Legal / process guardrail (binding for shader work)

- **Reimplement, don't transcribe.** The repo contains only original
  WGSL written by us from the formulae and behaviour. No Valve HLSL
  text, no SDK file copies, no vendored `stdshaders/` tree, no
  generated code that embeds SDK strings. Consulting the SDK and
  noclip locally is fine; committing derived text is not. (Planning
  assumption per user direction: the Source SDK licence is not
  permissive for redistribution of its source — treat it as
  consult-only reference regardless of its exact terms; this doc is
  not legal advice.)
- **Provenance comments** in our WGSL name the technique and the
  consulted reference, in our own words, e.g.:
  `// Envmap grading chain (tint->contrast->saturation->fresnel->lightscale):`
  `// technique from Source SDK 2013 stdshaders (lightmappedgeneric/vertexlit), reimplemented.`
  Short, factual, no copied code. Same pattern for noclip-derived
  *behaviour* notes (§B): `// behaviour cross-checked against noclip.website SourceEngine materials, reimplemented.`
- **noclip.website is MIT** (Copyright 2018 Jasper St. Pierre; its
  LICENSE notes reverse-engineered portions are likewise MIT) — a
  more permissive reference than the SDK, but §B's policy is identical:
  describe and reimplement behaviour/formulas; do not paste their GLSL.
  Keeping one rule for both references avoids provenance accidents.
- Screenshots used for goldens are our own captures of the user's own
  game install (§A.5); reference images are not committed wholesale —
  store diffs/metrics, and small crops only if needed for review,
  per project policy `[UNVERIFIED — human to confirm crop policy]`.

---

## Cross-check against noclip.website

> Added 2026-12-13. Reference: https://github.com/magcius/noclip.website
> (web viewer; Source materials under `src/SourceEngine/`, raw files via
> `raw.githubusercontent.com/magcius/noclip.website/main/src/SourceEngine/<path>`).
> Licence: MIT, Copyright 2018 Jasper St. Pierre; its LICENSE states
> reverse-engineered portions are also MIT. Policy per §A.7: behaviour
> and formulae below are described and will be reimplemented; no code
> is copied.
>
> Caveats before comparing: noclip is a WebGL2/WebGPU-abstraction
> viewer in Source's Z-up world space with reversed-depth helpers and
> its own tonemapped render targets; coordinate/tonemap plumbing
> differences are flagged NOT-APPLICABLE rather than DIVERGE where they
> carry no shading intent. Where noclip contradicts §§6–10, the
> verdict below states which text is amended (this appendix) — the
> earlier sections are not rewritten.

### B.1 `Materials/Material_Generic.ts` — parameter → effect

One templated GLSL shader (`ShaderTemplate_Generic`) serves
LightmappedGeneric, VertexLitGeneric, UnlitGeneric,
WorldVertexTransition, WorldTwoTextureBlend, Skin, Black,
DecalModulate and Sprite (their `GenericShaderType`), with
per-material compile-time defines set from VMT parameters. Effects
extracted (formulae in §A.4; this table is the inventory + verdict):

| Parameter(s) | noclip behaviour | vs §§6–8 | Verdict / action |
|---|---|---|---|
| `$basetexture[transform]`, frames | sRGB decode by texture tagging; transform matrix in uniform; missing base → black if envmap else white | AGREE (§5.5, §6.3) | Adopt white/black missing-texture convention in loader (diagnostics still count it, §6.3 magenta policy superseded for envmap-only materials). |
| `$color` / modulation | Non-lightmapped: multiplied into albedo. Lightmapped: modulation colour treated as lightmap scale, deliberately *not* applied as tint (their comment) | DIVERGE (§6.2 multiplies vertex colour unconditionally) | **Amend:** lightmapped path must not tint by `$color`; apply only vertex colour. `[UNVERIFIED vs SDK — spike]` |
| `$vertexcolor`/`$vertexalpha` | Gate is *model has colour input* ∧ param set | AGREE-with-refinement | Loader decides at mesh build; no shader branch needed beyond §6.3 flag. |
| `$alphatest`, `$alphatestreference` | Discard in fragment after albedo×vtxcolour (§A.4 point) | AGREE | — |
| `$detail`, `$detailscale`, `$detailblendfactor`, `$detailtint`, `$detailblendmode` | Full 13-mode table (§A.4) incl. post-lighting modes 5/6 and ssbump modes 10/11; detail transform = `$detailtexturetransform` (fallback `$basetexturetransform`) × scale × texcoord scale; detail texture tagged sRGB **only for mode 1** | §6.4 had only modes 0–2 sketches | **DIVERGE→adopt theirs.** `$detailtint` is declared; no use found in the shader text `[UNVERIFIED — treat as parsed-but-unused until SDK spike]`. |
| `$bumpmap[transform]` | Tangent-space normal; `$bumptransform` reportedly ignored for lightmapped (their TODO comment) | AGREE (perturb) | Spike the transform comment against SDK; default: honour transform (cheap matrix) unless captures say otherwise. |
| `$bumpmap2`, `$bumpmask` | bump2 blended by world blend factor, or summed+normalised then mixed by bumpmask.a; bumpmask.a also multiplies envmap factor | OMITTED in §6.3 | **Adopt.** Two more G1 slots (§A.3 amendment). |
| `$ssbump`, `$ssbumpnormalize`, `$nodiffusebumplighting` | §A.4 ssbump rows; normalize is a *global cache toggle* (`materialCache.ssbumpNormalize`), not per-material | §6.5 fake-lite superseded (§A.4) | Adopt real ssbump; normalize becomes a frame-uniform bool (one global A/B in harness) instead of a scene toggle. |
| `$envmap`, `$envmaptint` | Cube sample × tint (gamma-decoded tint) × `g_EnvmapScale` (=1.0 in their reading) | AGREE (§8) | World faces: they null `$envmap: env_cubemap` for LightmappedGeneric (per-face cubemap supplied by BSP layer) — matches our face-record idx design (§5.2). |
| `$envmapmask[transform]` | Multiplies env factor rgb | OMITTED (§6.3 listed name only) | **Adopt** (G1 slot, §A.3). |
| `$envmapcontrast` (default 0) | `mix(env, env*env, contrast)` — square-blend, *not* luma contrast | §8.3 said luma-mix (wrong) | **Correct per §A.4.** |
| `$envmapsaturation` (default 1) | `mix(luma, env, saturation)`, NTSC luma | AGREE | — |
| `$fresnelreflection` (default 1) | `env *= mix(fresnel, 1.0, value)` | §8.3 folded this into fresnel ranges | **Separate param, adopt.** |
| `$envmaplightscale` (default 0) | `env *= mix(1, saturate(diffuseLight), value)` | **OMITTED in §8** | **Adopt — visibly matters:** without it, env reflections ignore whether the surface is in shadow; bright chrome in dark rooms is the tell. |
| `$basealphaenvmapmask`, `$normalmapalphaenvmapmask` | env factor × `(1−base.a)` / × `bump.a` respectively (note inverted sense vs phong mask) | OMITTED | Adopt both flags (one line each in `envmapGrade()`). |
| `$phong` on VertexLitGeneric | Promotes material to Skin path: forced half-lambert, dynamic *pixel* lighting | AGREE-ish (§6.3a) | Keep our single entry; force warp when phong. |
| `$phongexponent`, `$phongexponenttexture`, `$phongexponentfactor` (149) | `exp = 1 + factor*tex.r` or scalar (§A.4) | OMITTED texture path | Adopt texture path (G1 slot); it is how HL2 props get per-texel gloss variation. |
| `$phongtint`, `$phongboost`, `$phongalbedoboost`, `$phongalbedotint` | §A.4 tint chain | Partial (§6.3a Blinn superseded) | Adopt §A.4 chain. |
| `$phongfresnelranges` | Two-range remap of fresnel² (§A.4) | §6.3a guessed linear form | **Correct per §A.4** — closes spike D5's formula half. |
| `$basemapalphaphongmask`, `$invertphongmask` | Spec mask = base.a else bump.a else 1; optional invert | AGREE (mask) + invert adopted | Note envmap-mask sense is opposite (`1−base.a` in `$basealphaenvmapmask`) — do not unify. |
| `$halflambert` | `(NdL*0.5+0.5)²` wrap | AGREE (§7.2) | Clamp details `[UNVERIFIED]`. |
| `$lightwarp` | **Not implemented as texture lookup in their Generic** (phong-warp TODO comment; half-lambert flag instead) | §7.2 planned texture | Follow noclip/SDK spike: if HL2 props rely on `$lightwarp` textures, captures will show; v1 = half-lambert only, lightwarp slot reserved (§A.3 b6). |
| `$rimlight*` | Computed rim term exists in their spec struct but application is TODO | OMITTED §6 | Defer with them; characters out of scope. |
| `$selfillum`, `$selfillumtint`, `$selfillummask`, `$selfillumfresnel`, `$selfillumfresnelminmaxexp` | Mask from mask-texture/envmapmask.a/base.a; result *mixed over* diffuse (not added); fresnel = `mix(min,max,pow(saturate(NdV),exp))` — note NdV (centre-bright), not 1−NdV | §6.2 "add" skeleton wrong | **Adopt mix form.** |
| `$decaltexture`, `$decalblendmode` (in-shader decal, VertexLit/Lightmapped) | Mode 0 alpha-blend decal×decalLighting over base; mode 1 multiply rgb | §6.6 covered standalone decals only | Adopt modes 0/1 in `shade_generic()` (decal reuses base2 slot — one or the other per material). |
| `$blendmodulatetexture`, `$blendmasktransform` | `f=smoothstep(g−r, g+r, vertexBlend)` (§A.3 WVT row) | §6.4 sketched multiply | **Correct per §A.4/A.3.** |
| `$seamless_base/detail/scale` | Triplanar N² (§A.4) | OMITTED entirely | **Adopt — highest-value omission after bumped lightmaps.** |
| `$treesway*` (12 params) | Vertex-shader wind sway (height/radius falloff, speed lerp by hardcoded wind (0.5,0.5), scrumble) | OMITTED | Defer: static trees are a minor parity delta in a walkaround viewer; vertex-shader sway lands with animated props. Recorded so foliage freeze is a known divergence, not a surprise. |
| `$translucentmap`/`$alpha`, `$rendermode` (Glow/TransAdd/TransTexture/WorldGlow) | `$rendermode` selects blend state; glow traces TODO | Partial | Adopt rendermode→blend mapping in material loader; glow deferred. |
| `$nofog`, additive fog | Additive materials get black fog params regardless of view fog | §6.3 `$ignorefog` only | Adopt black-fog-for-additive rule in `apply_fog()` call sites. |
| Projected light (flashlight/`env_projected_texture`) | Full frustum-projected texture + PCF5 shadow-map sampling, per-material enable by bboxvs frustum | NOT-APPLICABLE v1 | Defer (§A.6). |
| `DecalModulate` shader type | Blend factors reversed (src=Dst, dst=Src, Add); material marked **not tonemapped**; base texture forced non-sRGB | §6.6 | Adopt (a)-form in §A.3 row (post-tonemap multiply pass); blend-factor probe still required. |
| Skin/Black types | Black = opaque black × alpha | AGREE (Unlit covers) | — |

Net: noclip implements **more** of the VMT surface than §6.3 credited,
and three of its items visibly move pixels at walkaround distance:
bumped-lightmap slices (next subsection), `$envmaplightscale` + env
mask chain (reflections respecting baked shadow), and seamless
triplanar sampling (displacement texture swimming/cropping without
it). Detail modes 5–12 and the phong exponent texture are the next tier.

### B.2 `Materials/Lightmap.ts` — page assembly, luxels, styles

| Aspect | noclip | Ours (§§5.2/7.1–7.2) | Verdict |
|---|---|---|---|
| Page texture | One 2048² `2DArray`, **4 slices**, RGBA8 (RGBM-packed), **1 mip level**, clamp/bilinear sampler | 1024² pages, 1 array layer/page, RGBA8 or RGBA16F, mips planned | **ADOPT layout, DIVERGE encoding:** slices = [0]=diffuse, [1..3]=bumped basis (below) is a *data-layout* truth we missed. Encoding: we upload decoded `Rgba16Float` (exact RGBE decode, §A.4) instead of RGBM (their RGBM_SCALE=6 pack is a WebGL2-era bandwidth compromise; on native wgpu f16 pages at 2048²×4 slices = 128 MB/page is too much — compromise: 1024² pages f16×4 slices = 32 MB/page, or RGBM-pack LDR pages like theirs and f16 only for HDR maps. **Decision: RGBM-pack for LDR (matches their quantisation error profile, halved memory), f16 for HDR.** `[UNVERIFIED page counts make either acceptable — measure citadel first.]` |
| Luxel source decode | Lump samples unpacked as **RGBE**: `byte * 2^(signed exp) / 255` | §7.1 said RGB888 + luxel-normal 4th byte | **DIVERGE — noclip (and `colorRGBExp32` in SDK bspfile) corrected:** 4th byte is a signed exponent. Bump directionality lives in slices 1–3, not an alpha byte. §7.1 amended hereby; luxel-normal byte concept deleted. |
| Style handling | **CPU accumulation:** per face, scratchpad = Σ `styleIntensity[styleᵢ] * lumpSetᵢ`; dirty-check per frame per face; repack + re-upload whole page when any used style's intensity changed; white-filled if face has no samples | GPU loop: sample ≤4 style layers × `styleColors[256]` | **DIVERGE (hybrid adopted):** GPU loop needs style-sliced storage (memory ×styles-per-face) and still needs slices 1–3 for bumped faces — the two multiply out. Adopt noclip's model with one optimisation: accumulate at *load* for all faces (single style snapshot = lump authored state), mark faces using *animated* styles dirty-tracking copies; repack only those faces' rects on intensity change (sub-rect upload if wgpu allows `queue.writeTexture` per rect — it does; whole-page re-upload is their WebGL constraint, NOT-APPLICABLE). GPU fragment then samples slice 0 (normal) or slices 1–3 weighted (bumped): one code path, no style loop, no `styleColors` storage buffer needed in fragment (CPU keeps intensities). §7.2's GPU loop is superseded by this. |
| Bumped faces | If material wants diffuse bump (`!$nodiffusebumplighting`): lump sets 1–3 → slices 1–3, each normalised by `set0/avg(sets1..3)` per channel ("very wrong, but it's what Valve appears to do" — their comment); missing sets copy set 0. Shader: `Σ sliceᵢ₊₁ * saturate(dot(N_tan,basisᵢ))` (or ssbump weights direct) | §7.1/§6.5 had no slices; fake-lite ssbump | **ADOPT including the normalisation quirk** (it is presumably VRAD-convention compensation; captures arbitrate). This is the single biggest lightmap correctness item noclip revealed. |
| Mips / bleed | No mips; UV shrink presumably from BSP packer rects | Mips + vertex UV shrink planned | **DIVERGE:** follow them (L0 only, shrink in UVs). Distant luxels will shimmer exactly as shipped Source does; adding mips would *change* the look we're chasing. Revisit only on capture evidence. |
| Page count/size | 2048² pages appended per BSP (multi-BSP scenes append more) | 1024/2048 by count | AGREE (2048 if counts allow; array-layer limit §1.2 applies to pages×4 slices now — watch: 256-layer default ⇒ ≤64 pages at 4 slices; raise limit or split textures per §5.2 fallback). |

### B.3 `Material_Water.ts` / `Material_Sky.ts` / `Material_Refract.ts` vs pass design

**Water.** noclip renders *three* extra views: refract RT (`_rt_WaterRefraction`),
reflected RT (`_rt_WaterReflection` from a mirrored `WaterReflectView`),
and depth RT (`_rt_Depth`); all tonemapped, water shader divides by
`u_ToneMapScale` to re-linearise. Composition (§A.4 water row) otherwise
matches §9's structure.

| Item | Verdict |
|---|---|
| Snapshot-before-translucent ordering | **AGREE** — our pass 4 (§3) is the same idea minus their extra views. |
| Refract offset + in-front guard + height fog | **AGREE/adopt formulae** (§A.4). Guard: if distorted UV samples scene in front of water fragment, revert to undistorted UV/fog — prevents shoreline smear through geometry. Our §9 lacked the guard; add it. |
| Reflection source | **DIVERGE (v1):** their expensive path re-renders the scene mirrored; cheap path (`reflectamount<0` / `$forcecheap`/`$forceenvmap`) is cubemap — exactly our §9 plan. Adopt their sign convention: `$reflectamount>0` = expensive (unimplemented v1 ⇒ cubemap + divergence log), `<0` = cubemap, `=0` = none. `$cheapwaterstart/enddistance` parsed by them but switching is view-level `[UNVERIFIED]`; we switch never (always cubemap). |
| Tonemap divide-back-out | NOT-APPLICABLE: our snapshot is pre-tonemap linear (§3 pass 4). Simpler *and* more correct; keep. |
| Bump scroll | **DIVERGE from §9 sketch:** HL2 classic water averages **3** scrolling normal taps (coords `(u+v, u−v)*0.1` diagonals + base) ×⅓, strength from normalmap alpha, `$scroll1/$scroll2` texscroll2-style. Adopt 3-tap classic; 2-tap flowmap crossfade is L4D2 — NOT-APPLICABLE to HL2 (their `USE_FLOWMAP` branch). |
| `final = refract + reflect*fresnel` (additive reflection, alpha≈1) | **Adopt** over §9's mix guess (§A.4). |
| Pass-graph impact | None: still one copy pass (colour+depth). Their mirrored view would add a full scene re-render pass — rejected §A.6. |

**Sky.** noclip's `Material_Sky` is an ordinary textured material on the
2D-skybox cube *geometry* (skybox brush faces), `blend=none`,
`$color`-scaled, fog define set but shader applies **no fog**
(`$nofog` semantics, §A.4). HDR variant decodes `$hdrcompressedtexture`
with a manual 4-tap bilinear reconstruction (`rgb *= a` per tap) and
colour scale ×8. 3D skybox geometry is likewise ordinary BSP geometry
(the scaled-sky transform lives in their view/BSP layer, not the sky
material) `[UNVERIFIED exact transform location]`.

| Item | Verdict |
|---|---|
| No sky fog in shader | **DIVERGE from §10.1 — adopt noclip.** Remove sky fog blend; horizon haze is authored. (If Anniversary captures show fogged sky, re-add as material flag.) |
| Sky as geometry vs far-cube trick | **AGREE-in-effect:** our camera-centred far cube with `LessEqual` (§10.1) produces identical pixels to drawing the skybox cube at far radius; theirs additionally gets correct cube-face UVs from brush texinfo for free. Our manual direction→face sampling must match VTF cube face order (`bk,dn,ft,lf,rt,up` = −X,−Y,+X,−Z,+Z,+Y in DX convention per VDC) `[UNVERIFIED order — spike vs a known sky]`. Either implementation passes; keep ours (no dependence on sky-brush geometry being in PVS). |
| HDR-compressed decode (4-tap, ×8) | **Adopt** (§A.3 Sky row). Omitted from §10 entirely — HL2 HDR skies need it. |
| 3D sky | NOT-APPLICABLE detail: their transform is outside the material; our §10.2 spike (D4) remains the open item. |

**Refract.** Classic path: snapshot sample offset by
`refractAmount * bump.a * bumpNormal.xy`, box-blurred
(`(2·blurAmount+1)²` taps, blurAmount default 1, divide by tonemap
scale in theirs), × `$refracttint` (+ optional tint texture ×2), plus
envmap term with contrast/saturation grading and no fresnel;
alpha = bump.a. Local-refract path (look-direction-based UV warp) is a
Portal-era glass trick.

| Item | Verdict |
|---|---|
| Snapshot + offset + `bump.a` strength | **AGREE** with our variant 13 (§6.1); adopt their exact offset form. |
| Box blur taps | **Adopt blurAmount≤2** loop (≤25 taps, only on refract surfaces); loop bound as WGSL override (§11.3 exception granted: tap count is structural). Tonemap divide-back: NOT-APPLICABLE (linear snapshot). |
| Local refract | NOT-APPLICABLE for HL2 scope; skip (note in divergence list if a HL2 material uses `$localrefract` `[UNVERIFIED frequency]`). |
| Pass impact | None beyond pass 4 copy (already conditional on refract/water visibility). |

### B.4 `UberShader.ts` — verdict on the ubershader question

What noclip actually does: one GLSL template string per class;
a material's parameters become a *defines map*; programs are compiled
lazily per distinct defines-map and cached in a hash map keyed by
those defines (`UberShaderTemplateBasic`). Inside the GLSL, most
"branches" are preprocessor-generated from defines
(`getDefineBool` baked as literals) — i.e. **it is a permutation
system with lazy caching**, not a runtime-branch ubershader. The
genuine runtime branch (`use_detail` bool literal after baking) is
dead-code-eliminated by the GLSL compiler. They also ship a live
shader-text editor that patches programs in-browser — the ancestor of
our §11.6 hot-reload.

Verdict for us: **keep §11.3 (uniform branches first, ≤40 lazy
pipelines), borrow their organisation.** Reasoning:

1. *Native driver compile cost is the tax noclip doesn't pay.* WebGL
   program compile in-browser is fast and invisible; wgpu pipeline
   creation on DX12/Vulkan/Metal is 10–100 ms each and happens on our
   main thread at first sight of a material. A noclip-style
   defines-per-material explosion (HL2 maps reference hundreds of
   distinct VMTs; distinct define-sets plausibly 100+) would hitch
   every first-view. Lazy+cache (their model) fixes repeats, not first
   encounter. Our uniform-branch model compiles ~15 pipelines total.
2. *WGSL uniform branches are cheaper than GLSL ones were.* Textures
   are bound unconditionally with dummy stand-ins (§5.1), so a branch
   skips a sample, not a binding. Per-draw uniform coherence makes the
   branch effectively free.
3. *Where noclip is right:* structural choices — loop bounds (refract
   blur taps), entry-point-class differences, blend/depth state —
   belong in the PipelineKey, exactly as their defines do. Their
   detail-mode switch (13-way runtime int in GLSL after baking… in
   their case compile-time) maps to our uniform-int switch; both
   evaluate one path per draw.
4. *Where we differ in our favour:* explicit bind-group layouts
   (§11.4) vs their per-program sampler binding tables; pipeline cache
   (§11.5) has no browser analogue.
5. *Borrow:* template-per-class source layout (one `shade_generic`
   body, one `common.wgsl`) and the live-edit idea (§11.6 hot reload).
   Do not borrow defines-as-material-identity.

So: ubershader-as-template **yes** (source organisation), ubershader-
as-permutation-engine **no** (native compile economics invert the
browser trade-off).

### B.5 `LuminanceHistogram.ts` — auto-exposure

Implements Valve's Orange Box HDR eye adaptation (their comment cites
GDC2008 Post-Processing): 16 luminance buckets (exponent 1.5),
find the luminance at which the brightest `percentBrightPixels`
(default 2%) sit, drive `toneMapScale` so that percentile lands at
`percentTarget` (default 0.60), floored by `minAvgLum` (0.03) at the
50% point, clamped `[autoExposureMin..Max]` (defaults 0.5–2.0),
smoothed with a 10-sample weighted history and asymmetric
adjust/accelerate rates, sticky-bin anti-oscillation. Two histogram
backends: conservative occlusion queries (WebGL2 workaround, 256
quads/frame) and a **WGSL compute histogram** (their WebGPU path —
directly portable to wgpu).

Is it relevant to HL2's look? **Yes, but phase 1.5, not v1 skeleton.**
HL2 HDR (and the Anniversary build by default `[UNVERIFIED]`) adapts
exposure when walking indoors↔outdoors; several maps ship
`env_tonemap_controller` with tuned min/max/percent values. A fixed
exposure will look *wrong in transitions* but *right in stills* —
and stills are our calibration target (§A.5). Plan:

- v1: fixed exposure per map from controller (midpoint of min/max if
  present, else 1.0), curve on (§7.5). Histogram **off** in harness
  poses (pose file `exposure fixed <scale>`), because adaptation
  history makes goldens non-deterministic.
- 1.5: wgpu compute histogram over a downsampled `sceneHdr`
  (centre-weighted region like theirs), async readback every frame,
  Valve algorithm on CPU (formulas above), smoothed scale into frame
  uniform. ~150 lines; no occlusion-query nonsense needed on native.
- Risk if deferred too long: maps authored assuming adaptation
  (dark interiors) read crushed at fixed exposure — the pose harness
  will catch this per-map; accept until then.

### B.6 `Materials/WorldLight.ts` — `dworldlight_t` dynamic lights

noclip's per-entity **LightCache**: at an instance origin, find the
BSP leaf, take its ambient-cube samples (inverse-square weighted
blend of leaf `ambientLightSamples` → 6-direction cube), then scan the
map's dworldlight list (point/spot/surface(=180° spot)/sky-directional/
sky-ambient/quake types with colour, radius, quadratic distance
attenuation coefficients, spot exponent + stopdot/stopdot2 cone,
normal, lightstyle index) scoring `falloff × luma(intensity)`,
keeping the **top 4** as pixel/vertex lights, folding overflow into
the ambient cube, skipping cube-folded lights when leaf ambient exists
(flags). Styles scale intensity per frame. Nearest env cubemap by
distance is also resolved here (matches our §8.1 prop rule).

| Aspect | Verdict |
|---|---|
| Top-4 + ambient cube per instance | **Adopt — supersedes §7.2's single ambient tint + sun.** Instance record grows: ambientCube[6]×vec4 + lights[4]×(pos/type, colour/exp, atten/stopdot, dir/stopdot2) ≈ 88 floats ≈ 352 B/instance in group-2 storage (2,500 instances ≈ 0.9 MB, §4.6 still fine). World surfaces unaffected (baked). |
| Ambient cube shading `Σ Nᵢ²·cube[axis±]` | Adopt (6 lines). |
| Light style scaling | CPU per frame for ≤4 lights × instances — recompute LightCache only when a used style is animated (dirty flag per instance; static maps: once at load). |
| `light_environment` sun in this scheme | Enters as sky-directional dworldlight(s) `[UNVERIFIED — loader/spike]`; do not also add §7.2's separate sun term for props (double-count). World still ignores it (baked). D11 (§14) updated accordingly. |
| ProjectedLight (flashlight) class in same file | NOT-APPLICABLE v1 (§B.1). |

### B.7 Reconciliation: SDK transliteration vs noclip behaviour

Rule: **SDK = authority on formula intent; noclip = authority on
shipped data formats and quirks-soaked behaviour; captures (§A.5) =
final court.** Where they conflict, follow the right-hand column:

| Feature | Follow | Why |
|---|---|---|
| Optical formulae (fresnel ranges, envmap grading order, phong RoL×NoL, half-lambert) | SDK, as corroborated by noclip's GLSL | noclip's own TODOs ("double-check all of this with Phong", rimlight, `$blendtint*`) mark its guesses; SDK dictionaries are canonical. |
| Lightmap lump decode (RGBE), bumped slices 1–3 + normalisation quirk, style accumulation | **noclip** | Data-format facts; SDK shader code assumes an engine-side lightmap builder that noclip had to re-derive from shipped BSPs. The quirk comment ("what Valve appears to do") is exactly the kind of shipped-behaviour truth a transliteration of *shader text alone* would miss. |
| Detail mode inventory 0–12 + per-mode sRGB tagging | **noclip** (verify vs SDK dictionary) | The SDK spreads modes across helper variants; noclip's table is complete and capture-testable. |
| Water height-fog + in-front guard + additive reflect | **noclip** | `water_dx9` helper C++ (state/RT plumbing) is the part we're not transliterating; noclip's GLSL is the shipped composite behaviour. |
| Sky: no-fog, HDR-compressed 4-tap decode, ×8 scale | **noclip**, spike constants vs SDK `sky_dx9` | Shader text alone wouldn't reveal the compressed-format convention (a *texture format* fact). |
| DecalModulate blend + not-tonemapped placement | **noclip** | A framebuffer-semantics fact invisible in the fragment formula; also cheapest to adopt (§A.3). |
| `$envmaplightscale`, env-mask chain, `$seamless_*` | **noclip** (SDK confirms intent) | §8 omitted them; noclip proves they affect shipped pixels. |
| `$ssbumpnormalize` scope | Ours (frame uniform) over theirs (global cache toggle) | Same math, sane scoping. |
| WorldLight top-4/ambient-cube | **noclip** | Engine-side lightcache behaviour; no shader-text equivalent exists to transliterate. |
| Auto-exposure algorithm | **noclip/Valve GDC2008** | §B.5; SDK has the post-process shaders but noclip has the tuned CPU algorithm as shipped-behaviour. |
| Anything noclip marks TODO (`$rimlight`, `$blendtintbybasealpha`, `$bumptransform` in lightmapped, `$phongwarptexture`) | SDK spike or defer | Their TODO is a warning light, not a spec. |

Amendments to earlier sections effected by this appendix (collected
here so §14's owners don't re-litigate): §6.3a Blinn→Phong-RoL (§A.4);
§6.4 detail modes→§A.4 table; §6.5 ssbump fake-lite→real weighting;
§7.1 RGB888/luxel-normal→RGBE + slices; §7.2 GPU style loop→CPU
accumulation + dirty-face repack, prop lighting→LightCache top-4 +
ambient cube (§B.6); §8.3 envmaplightscale/fresnelreflection added,
mip-by-exponent dropped, contrast formula corrected; §9 water
3-tap scroll + guard + additive reflect; §10.1 sky fog removed +
HDR-compressed decode; §12 gain: seamless sampling cost when enabled
(×3 base samples) — re-profile outdoor displacement views after §A.3
port lands.


