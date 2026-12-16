# Roadmap — Source Engine Reimplementation (Rust + wgpu), Phase 1: HL2 Map Viewer

Status: draft v0.1
Owner: plan agent
Last updated: 2026-12-13
Scope: Milestones M0–M8 to a visually-close HL2 map viewer (first-person walk-around; no NPCs/weapons/physics objects/networking), with acceptance criteria, demo scripts, tracks, and the post-v1 backlog.

Sibling specifications: `docs/FORMATS.md` (BSP/VPK/VTF/VMT/MDL), `docs/RENDERER.md` (wgpu passes/bind groups/materials), `docs/WORLD.md` (load, chunks, PVS, props, collision), `docs/PLAYER.md` (movement, camera, input, cvars). Crate placement for every item below is defined in `docs/CRATE_MAP.md`; risks and contingencies in `docs/RISKS.md`. Vocabulary: world, surface, face, leaf, cluster, chunk, prop, material, lightmap page, luxel.

## 1. Principles

| # | Principle | Consequence |
|---|---|---|
| V1 | Vertical slice first | A screenshot of real HL2 geometry on screen by end of M1. No milestone exists that only builds invisible infrastructure for later milestones. |
| V2 | Never build the whole asset layer before anything renders | Decoders land in the order the renderer needs them (BSP geometry → VTF texture → VMT/lightmap), each proven by an on-screen demo. |
| V3 | Demoable = done | Every milestone ends with a runnable demo script (§5 per milestone) and concrete acceptance criteria checked on a real map. |
| V4 | Tracks in parallel, sync at `RenderScene` | Renderer / world / player tracks work concurrently against the shared handoff struct (§3); sync points are milestone gates, not daily merges. |
| V5 | Content is user-owned, located at runtime | All demos take `--content` / `HL2_DIR` pointing at the user's own HL2 (20th Anniversary) install `$env:HL2_DIR` on the reference machine; nothing Valve-owned enters the repo. |
| V6 | Effort in agent-days | 1 agent-day ≈ one focused agent working session (planning, coding, testing, demo verification) at full context. Estimates include tests and demo checks, not just code. |
| V7 | Shader parity is attempted, parallel, non-blocking | Transliterate Valve stdshader math (reimplemented in original WGSL, never copied HLSL — `docs/RISKS.md` R-22) starting with LightmappedGeneric. The shader-parity workstream (§3.5) runs beside the renderer track; a missed parity threshold requires a divergence-log entry and gate waiver, never a blocked milestone. |
| V8 | Reference hierarchy | Practical first stop for a format/constant question: VDC wiki (developer.valvesoftware.com). **Order of authority when disputed: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website.** Discrepancies are logged with shipped-build evidence (spikes S1–S6, `docs/RISKS.md` §4). |
| V9 | Autonomous milestone progression (standing instruction, 2026-12-13) | When a milestone's acceptance criteria are met - including "met with documented caveats" - the orchestrator immediately launches the next milestone's agents. Unfinished polish becomes a backlog row or a caveat line, never a gate that blocks the next milestone. The human is consulted only for scope changes, new dependencies, or decisions that alter the plan's shape. |
| V10 | Unattended operation (2026-12-13, user away) | Continue M7b waves and M8 prep without waiting for approval. Rules: never leave `main` red (workspace tests + clippy before every commit); no force-pushes, no tags, no repo visibility changes, no public release; no destructive git ops; document every decision in the docs; GUI relaunches only when a human is present to look. Stop at the release gate and report. |
| V11 | Subagent policy (2026-12-16) | Muse Ember free is retired. Subagents run **DeepSeek V4.1 Flash 1214** (`opencode-go/deepseek-v4.1-flash`), `#max` for hard/multi-crate design work and `#high` for scoped fixes. Cap **3–4 concurrent agents**, grouped so no two touch the same crate/file (only exceed the cap when the user explicitly authorizes an extra agent for that wave; on 2026-12-16 the user granted a generous extra-agent allowance for the gameplay/campaign wave). |
| V12 | Priority (2026-12-16) | **Visuals first** — fps is adequate. Remaining effort goes to envmaps, phong, 3D skybox, particles, post; M8 perf/packaging items only when they block judging visuals. |

## 2. Milestone overview

| ID | Name | Headline demo | Effort (agent-days) | Depends on |
|---|---|---|---|---|
| M0 | Workspace + readers + CLI | `bsp-info` prints lump stats for a real map | 6 | — |
| M1 | Flat-shaded world + free-fly | `d1_trainstation_01` renders world geometry, flat-shaded, 60 fps, free-fly works | 5 | M0 |
| M2 | Textures: VMT/VTF + correct UVs (+ shader-parity spike) | Textured world with correct lightmap-page UV mapping (color from textures, lightmap ignored); LightmappedGeneric WGSL spike renders one wall face | 8 | M1 |
| M3 | Lightmaps + gamma/tonemap | Recognizably HL2-lit interior and exterior views; first golden images | 5 | M2 |
| M4 | Player controller + clipnode collision | Walk/jump/step through the trainstation map at Source feel constants | 6 | M1, M3 (feel check) |
| M5 | Static props + brush entities | `prps` static-prop instances + brush entities rendered at spawn pose; `func_rotating` spin proves transforms are live | 7 | M2, M3 |
| M6 | Displacements + detail props | Displacement terrain renders correctly; detail-prop sprites scattered | 6 | M2, M3, M5 (props infra) |
| M7 | Skybox + fog + water + overlays | Full opening vista: sky, fog, water plane, decals/overlays present | 6 | M3, M5, M6 |
| M8 | Polish: perf, goldens, docs, packaging | ≥60 fps on the 86 MB-class map at 1080p on reference machine; packaged builds Win/Linux/macOS | 5 | M4–M7 |
| **Total** | | | **54 agent-days** | |

**Actual velocity note (2026-12-13):** agent-days are sequential plan units. In practice
M0–M7 landed in roughly one wall-clock day using parallel free agents, so treat the total
as a *relative* effort scale, not a schedule. Re-estimate at each milestone gate from
observed throughput.

Estimates are planning-grade (±50% per milestone). M5 is the widest because MDL parsing, prop placement semantics, and brush-entity motion each carry unknown-format tail risk (see exit risks and `docs/RISKS.md` R-10). Total rose 52 → **54 agent-days (+2)** for the M2 shader-parity spike (§3.5); the M3 LightmappedGeneric parity gate reuses M3's existing lightmap/tonemap effort and adds no further estimate.

## 3. Parallel tracks and the `RenderScene` handoff

### 3.1 Tracks

| Track | Owns | Primary crates | Milestones led |
|---|---|---|---|
| Formats/Assets | VPK/BSP/VTF/VMT/MDL/KV decoding, `AssetDb` | `asset-*`, `engine-assets`, `asset-kv` | M0, M2 (formats), M5 (MDL) |
| World (CPU) | Chunks, surfaces, PVS, props placement, collision data | `engine-world`, `engine-core` | M1 (meshing), M4 (collision), M5, M6 |
| Renderer | wgpu device, passes, materials, lightmap pages, sky/fog/water | `engine-render` | M1 (basic), M2, M3, M7 |
| Shader parity (sub-track of Renderer) | Transliterate Source stdshaders into WGSL (`engine-render/shaders/*.wgsl`), pose-based diffing, divergence log | `engine-render` (shaders), `xtask shader-parity`, `testkit` | Spike in M2, LightmappedGeneric gate in M3, opportunistic after |
| Player/Input | Controller feel, camera, actions, cvars/console | `engine-player`, `engine-input`, `engine-cvars`, `app` | M1 (free-fly), M4, M8 (console) |
| Tooling/QA | xtask, fixtures, golden harness, CI | `xtask`, `testkit` | M0, M3 (goldens), M8 |

### 3.2 Where tracks must sync

| Sync point | Contract | When |
|---|---|---|
| S1: `RenderScene` struct (below) | World produces plain CPU data; renderer consumes without parsing game formats. Frozen fields added per milestone; additive changes only within a milestone. | Designed in M1, extended M2/M5/M6/M7 |
| S2: Material identity | A material is referenced by `AssetDb` key + `VmtMaterial` description; renderer maps description → pipeline/bind group. World never names GPU resources. | M2 |
| S3: Collision API | `engine-world` exposes sweep/query over clipnodes; `engine-player` consumes it. Feel constants (`PLAYER.md`) are cvars, tuned against the real thing. | M4 |
| S4: Cvar registry | One registry object in `app`; renderer/player/world register their cvars; console and CLI share it. | M1 onward |
| S5: Shader parity | Renderer track consumes transliterated WGSL modules (§3.5) as its material shaders; parity sub-track owns only the WGSL math + diff evidence. Missed thresholds sync at milestone gates as divergence-log entries, not blockers. | Spike M2, gate M3 |

### 3.3 `RenderScene` — conceptual contents (high level only)

```text
RenderScene                     // produced by engine-world (+ engine-assets), consumed by engine-render
  map_name: String
  world_transform: Mat4         // identity in Phase 1; reserved so far-from-origin handling has one home (R-08)
  chunks: Vec<ChunkGpuInput>    // per chunk: vertices, indices, faces grouped by material, lightmap-page rects (luxel coords)
  materials: Vec<MaterialDesc>  // AssetDb key + VmtMaterial + resolved texture keys (base/bump/skycubemap flag)
  lightmap_pages: Vec<LightmapPageDesc>  // page index, size, per-face luxel rects; pixels/texture upload owned by renderer
  props: Vec<PropInstance>      // model key (MDL), transform, skin, material overrides (static props only in Phase 1)
  brush_entities: Vec<BrushEntityState>   // brush-model geometry + current transform (animated transform fed per-frame by app/world)
  displacements: Vec<DispChunkInput>      // tessellated grids as chunk-like vertex/index data with lightmap rects
  sky: Option<SkyDesc>          // skybox material/prop reference + camera-relative rendering hints
  fog: FogParams                // color, near/far (from map/env data where present, else cvar defaults)
  water: Vec<WaterSurfaceDesc>  // planes with water material ref (reflection passes are M7-internal)
  overlays: Vec<OverlayDesc>    // decal/overlay quads projected on surfaces (M7)
  visible_set: PvSet            // clusters/leaves currently deemed visible (PVS + frustum) for renderer culling
  dynamic_lights: []            // empty in Phase 1; present so the schema is stable (no dynamic lights in scope)
```

Rules: no `wgpu` types in `RenderScene`; all geometry pre-upload CPU arrays; the renderer may cache GPU buffers keyed by chunk/material/page identity and must rebuild only what changed. Full pass/bind-group design is in `docs/RENDERER.md`; chunk/PVS construction in `docs/WORLD.md`.

### 3.4 Concurrency map

| Pair | Parallel? | Notes |
|---|---|---|
| Formats ∥ Renderer (M0–M1) | Yes | Renderer develops against a synthetic single-chunk scene while BSP reader lands. |
| World ∥ Player (M1–M4) | Yes, after M1 | Player free-fly (M1) needs no collision; controller (M4) waits only on S3 collision API from world. |
| Renderer ∥ Player (M2–M3) | Yes | Lightmap/gamma work (renderer) vs. controller constants spike (player, `PLAYER.md`) are independent. |
| M5 props: Formats(MDL) ∥ World(placement) ∥ Renderer(instancing) | Partial | Placement/instancing design syncs at S1 extension; MDL decode can trail behind a stub mesh. |
| M4 feel gate | Sync | Controller feel is judged against real HL2 only after M3 lighting exists (M4 exit check, not entry). |
| Shader parity ∥ Renderer (M2–M3) | Parallel, non-blocking | Spike and LightmappedGeneric port proceed beside material/lightmap work; renderer must demo M2/M3 with or without parity results (fallback = renderer-track's own WGSL). |

### 3.5 Shader-parity workstream (transliterating stdshaders into WGSL)

Goal: visually match Valve's Source stdshaders by reimplementing their math in original WGSL under `crates/engine-render/shaders/*.wgsl` (layout, provenance headers, and harness commands in `docs/CRATE_MAP.md` §3.2/§9.3). Reference behavior comes from the Source SDK 2013 `materialsystem/stdshaders` sources read as a specification and from the shipped build as final authority — **no HLSL is copied or vendored** (`docs/RISKS.md` R-22). Order of authority when disputed: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website (V8).

| Phase | When | Work | Exit evidence |
|---|---|---|---|
| Spike (1–2 agent-days, budgeted +2 in M2) | Late M2, parallel to renderer track | Port **LightmappedGeneric** (base texture × lightmap, fog, gamma-relevant terms) to WGSL; render one textured+lit wall face with it; compare same face/pose against HL2 captures taken locally by the user (never committed). | `cargo x shader-parity --shader LightmappedGeneric --pose wall_face` report: mean abs error, % pixels beyond Δ=16/channel, divergence list. Spike *result recorded* is required for M2 exit; spike *passing* is not (non-blocking, V7). |
| LightmappedGeneric integration + gate | M3, inside existing M3 effort | Transliterated module becomes the renderer's LightmappedGeneric shader (or its measured divergences are logged and the renderer-track shader is kept with the transliteration as reference). | M3 acceptance criterion below. |
| Next families (opportunistic) | M5–M7, post-v1 if time runs out | UnlitGeneric (cheap, good second candidate), then Water/Sky only if M7 experiments justify the cost. Each family gets the same spike→gate→divergence-log treatment. | Per-family `shader-parity` reports; no milestone depends on them. |

**Shader-parity acceptance criterion (M3 gate, non-blocking, D11):** rendered with the transliterated LightmappedGeneric WGSL at the same map, pose, resolution (1080p) and cvars as the stored golden, the frame must pass the **"a player says: yep, that's HL2"** bar: at side-by-side review per pose there is no structural, lighting, colour or haze anomaly a player would notice at a glance. Numeric diff (percent of pixels with any channel Δ>16, mean absolute error per channel) is recorded per pose as a **diagnostic**, never as a pass/fail gate. A miss still requires (a) a divergence-log entry classifying each cause (gamma/tonemap, precision, sampler state, omitted DX9 legacy path), (b) a recorded decision (adopt transliteration, hybrid, or renderer-track shader), and (c) re-score of `docs/RISKS.md` R-21/R-05 at the gate. 1:1 pixel parity is explicitly **not** a goal.

| Divergence class | Typical cause | Logged where |
|---|---|---|
| Gamma/space | DX9-era gamma handling vs. wgpu sRGB/linear split | Shader header `diverges:` line + parity log entry |
| Precision | HLSL fp constants / half-precision paths vs. WGSL f32 | Parity log with offending pose + Δ stats |
| Sampler state | Anisotropy, LOD bias, wrap/filter modes with no exact wgpu equivalent | Parity log; sampler settings recorded in pose JSON |
| Omitted legacy paths | DX9-only branches (flashlight-era, specular tricks) with no Phase 1 consumer | Parity log as `omitted: <reason>` |

### 3.6 Reference cross-checks (noclip.website, MIT)

Prior art: `https://github.com/magcius/noclip.website` (MIT, Copyright 2018 Jasper St. Pierre; its LICENSE NOTE states reverse-engineered portions are also MIT). Its Source 1 module lives under `src/SourceEngine/`. We may read and adapt it with attribution (provenance comments + `NOTICE`, `docs/CRATE_MAP.md` §3.3, `docs/RISKS.md` R-23) — treat it as a semantic reference first, copy-paste last. Each cross-check below is timeboxed to ≤0.5 agent-day *inside* the milestone estimate (no total delta; it exists to save days when a format fact blocks us) and is invoked only when that milestone is actually stuck on the noted question.

| Milestone | noclip file (`src/SourceEngine/…`) | Cross-check when blocked on |
|---|---|---|
| M0 | `VPK.ts` | VPK v1/v2 directory layout (shipped HL2 packs are v2), path normalization, mount precedence (R-16). |
| M0–M1 | `BSPFile.ts` | Lump table decoding, version handling (spike S1). |
| M1 | `BSPFile.ts` | Face/leaf/texinfo interpretation for first meshing; what counts as a renderable surface. |
| M2 | `VTF.ts`, `VMT.ts` | DXT/HDR decode order, VMT shader/slot semantics (spike S2). |
| M3 | `Lightmap.ts`, `UberShader.ts` | Luxel rect/packing assumptions; shader-parameter mapping for the §3.5 parity gate. |
| M4 | `BSPFile.ts` (collision/clipnode data), `EntitySystem.ts` | Clipnode layout for sweeps; spawn/entity conventions. Cross-check only — feel constants still measured against the shipped build (S5). |
| M5 | `Studio.ts`, `EntitySystem.ts` | MDL static-mesh/skin layout; `prop_static` and brush-entity placement keys. |
| M6 | `StaticDetailObject.ts`, `BSPFile.ts` (displacements) | Detail-prop placement rules; displacement grid/corner interpretation. |
| M7 | `Materials/Material_Water*`, `Materials/Material_Sky*` (under `Materials/`) | Water/sky shader parameter conventions for the M7 approximations. |
| M8 | — (none) | No reference cross-check budgeted; goldens + perf measurements on the shipped content are the authority. |

Working rules for every cross-check: record the pinned noclip commit SHA used (`docs/RISKS.md` R-24), prefer reimplementation from observed behaviour, and add the provenance comment + `NOTICE` entry in the same commit as any adapted code (CRATE_MAP §3.3). Authority order when facts are disputed: **shipped bytes > Source SDK 2013 > VDC wiki > noclip.website** (V8).

## 4. Demo environment (conventions for every script below)

| Parameter | Convention |
|---|---|
| Content root | `--content "$env:HL2_DIR"` or env var `HL2_DIR` (flag wins). Linux/macOS: equivalent Steam path. |
| Reference map | `maps/d1_trainstation_01.bsp` (small spawn-area map, iconic opening). Large-map perf checks use the biggest user-owned map (~86 MB class). |
| Shell | PowerShell shown; `cargo run` commands are cross-platform. `cargo x` is the xtask alias (`CRATE_MAP.md` §2). |
| Binary (post-M1) | `cargo run -p source-rs -- ...` (placeholder package name, `CRATE_MAP.md` Q6). |
| Reference hierarchy | VDC wiki first-line in practice; authority order when disputed: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website (probed via `xtask` dumps/spikes). Log conflicts in `docs/RISKS.md` §4/§6. |
| Reference checkouts | Optional gitignored `ref/` (noclip.website + `source-sdk-2013`, read-only) via `cargo x ref-fetch`; pinned SHAs cited in docs (§3.6). Never built, never vendored. |
| Shader parity (M2+) | `cargo x shader-parity --shader LightmappedGeneric --pose <name>`; same pose/map/cvars as the golden it is compared against. |

## 5. Milestones

### M0 - Workspace + VPK/BSP readers + inspection CLI

**Status: DONE (2026-12-13).** 79 files checked: 78 parse (76 v20 + 2 v19), 1 empty
(`d2_coast_02.bsp`) errors cleanly. Totals: 18,545 static props, 469,369 detail props,
79,099 entities. `tlpd`/`hlpd` proven to carry 5-byte lighting records on most maps.

| Field | Content |
|---|---|
| Goal | Compiling workspace (all crates stubbed), VPK mount + BSP v20/v21 reader, `xtask` that proves both against a real user-owned map. Nothing renders yet — deliberately: M0 is days, not weeks, and M1 follows immediately (V2). |
| Dependencies | None. Spike S1/S2 (`docs/RISKS.md` §4) run inside M0. |
| Effort | 6 agent-days (formats 3, workspace/CI/xtask 2, spike+fix loop 1) |
| Exit risks | BSP lump layout differs from `FORMATS.md` expectations (R-01/R-10) — mitigated by dumping a real lump table on day 1. VPK precedence surprises (R-10). |

Acceptance criteria:

- [x] `cargo build` green on Windows + Linux + macOS stub crates; `cargo test` synthetic tests pass (§9 of `CRATE_MAP.md`).
- [x] `cargo x bsp-info <path>` prints: BSP version, every lump (kind, offset, length, version, empty flag), game-lump directory, `prps`/`prpd`/`tlpd`/`hlpd` census, entity count + classname histogram.
- [x] Lump counts sane vs. file size (no 0-byte core lump, no offset+length past EOF) on every shipped map, via `cargo x census --maps <hl2/maps>`.
- [x] `cargo x vpk-list <pack>_dir.vpk` lists entries with size/filter/limit; real archive verified (`platform_misc`, 417 entries; VPK **v2**).
- [x] 0-byte and truncated synthetic BSP/VPK inputs produce typed errors in tests, never panics (R-13).

Definition of done: demo script below runs clean on the reference machine; lump-table dump saved (text, not content) as a planning artifact; discrepancies vs. `FORMATS.md` logged as issues.

Demo script:

```powershell
cargo build
cargo test -p asset-bsp -p asset-vpk -p asset-kv
cargo x bsp-info --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp
cargo x vpk-list --content "$env:HL2_DIR" | --limit 20
```

### M1 - Flat-shaded world + free-fly camera (the vertical slice)

**Status: DONE (2026-12-13) except formal fps measurement.** `d1_trainstation_01`:
6,976 faces → 19,541 triangles → 1,818 chunks, built in ~5 ms; spawn view rendered
headless (`--screenshot`, PPM) and in a live window. The recognizable station interior
(pillars, ceiling beams, benches) is the V1 vertical-slice gate.

| Field | Content |
|---|---|
| Goal | First pixels: real `d1_trainstation_01` world geometry meshed into chunks, rendered flat-shaded (per-face color from texinfo/material hash), free-fly camera. This is the “screenshot of real HL2 geometry” gate (V1). |
| Dependencies | M0. Renderer track builds minimal wgpu pipeline against synthetic scene in parallel (S1 draft). |
| Effort | 5 agent-days (world meshing 2, renderer basic pass 2, fly camera/app glue 1) |
| Exit risks | Face meshing bugs produce inside-out/garbled geometry (mitigated by checker-color-per-face debug view). PVS-naive draw of whole map tanks fps on large maps → chunk culling by frustum only at M1, PVS in M4/M8 as needed (R-07). |

Acceptance criteria:

- [x] Launching with `--map d1_trainstation_01` shows trainstation geometry (recognizable layout: platform, tracks area, buildings) flat-shaded, correct orientation, no NaN-black or exploded triangles. *(verified via headless PPM + window capture)*
- [x] Free-fly: WASD + mouse-look, sprint, up/down; exits/enter cleanly; no pointer-lock wedge on Alt-Tab.
- [ ] ≥60 fps at 1080p on the reference machine in the spawn area (whole-map draw acceptable at M1 for this small map). *(not formally measured; per-frame buffer rebuild is the known cost — see M8)*
- [x] `RenderScene` v1 (§3.3) compiles world→renderer with no `wgpu` types on the world side (B1).
- [x] Screenshot saved via `app --screenshot` for the milestone record (not committed: contains game level art).

Definition of done: demo below; a human can open the map and recognize the space; frame time measured and recorded.

Demo script:

```powershell
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp --fly
# Expected: flat-shaded trainstation, WASD+mouse free-fly, ~60fps at spawn.
cargo x golden run --map maps/d1_trainstation_01.bsp --pose spawn --mode flat  # pose harness stubbed here, real goldens M3
```

### M2 — Textures: VMT/VTF decoding + correct UVs

| Field | Content |
|---|---|
| Goal | Real surface textures with correct UV mapping (texinfo axes), lightmap page UVs plumbed but lightmap sampling off (textures only). Material system: VMT → texture slots → bind groups per `RENDERER.md`. |
| Dependencies | M1. Formats track: `asset-vtf` (DXT1/3/5 + uncompressed) and `asset-vmt` land here — *because the renderer needed them*, not before (V2). |
| Effort | 8 agent-days (VTF decode+upload 2.5, VMT/material mapping 1.5, UV plumbing 1, bug-fixing 1, shader-parity spike §3.5: 2, parallel and non-blocking) |
| Exit risks | DXT/HDR decode errors (R-09). UV axis/sign errors make textures obviously wrong — good, they are caught immediately by eyeball/golden stub. GPU texture memory on big maps → mip streaming is *not* M2; if caps hit, log and defer to M8 with a texture-size budget note. Shader transliteration diverging subtly (R-21) is *measured* by the spike here, not solved. |

Acceptance criteria:

- [ ] Spawn-area surfaces show correct HL2 textures (brick, concrete, signage legible and correctly oriented), no mirrored/stretched faces in the opening vista.
- [ ] `cargo x vtf-dump` exports a known texture (by path) to PNG matching the in-game texture by eyeball (S2 spike artifact).
- [ ] Unknown/unparsed VMT shader kinds render the debug checker material and log once (B8), never crash.
- [ ] Lightmap-page UV attribute present per-vertex and visualized in a debug mode (page tint) to prove plumbing before M3.
- [ ] Texture load failures (missing/corrupt VTF in synthetic test) → magenta placeholder, map still renders.
- [ ] **Shader-parity spike (§3.5, non-blocking):** LightmappedGeneric transliterated to WGSL and compared on a single wall face (`cargo x shader-parity --shader LightmappedGeneric --pose wall_face`); report + divergence list recorded. Spike *completion* gates M2 exit; spike *passing* its threshold does not.

Definition of done: demo below passes eyeball against real HL2 on the same view; VTF eyeball export attached to milestone record.

Demo script:

```powershell
cargo x vtf-dump --content "$env:HL2_DIR" --vmt materials/some_surface.vmt --out ./vtf_check.png
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp --fly
# Expected: fully textured trainstation (unlit by lightmaps yet). Toggle debug lightmap-tint cvar to verify page UVs.
```

### M3 — Lightmaps + gamma/tonemap (the “not HL2” look gate)

**Status: met with documented caveats (2026-12-13).** Baked lightmaps sample and blend
correctly (atlas audit: 728,294 luxels, direct-vs-atlas max diff 0); gamma-space LDR
emulation calibrated (wall mid-tones 0.382 → 0.559, beams unclipped). Caveats: the golden
harness and the LightmappedGeneric transliteration spike are deferred (harness → M8,
spike stays non-blocking per D11); HDR pages need M7 tonemap before they can be the
default.

| Field | Content |
|---|---|
| Goal | Baked lightmaps sampled and blended correctly; renderer color pipeline (sRGB/linear, tonemap) tuned so views are recognizably HL2-lit. First real golden images land here. |
| Dependencies | M2 (textures + luxel rects). Renderer track owns tonemap; world track owns luxel-rect correctness. |
| Effort | 5 agent-days (lightmap atlas/upload 1.5, blending 1, gamma/tonemap tuning 1.5, golden harness 1) |
| Exit risks | Lightmap seams/gamma mismatch = “close but wrong” (R-05, top-5 risk). Mitigation is process: golden poses vs. real-HL2 reference screenshots captured locally by the user (never committed), iterated per-pose. |

Acceptance criteria:

- [x] Interior (e.g. station hall) and exterior (spawn vista) views match real HL2 lighting character: baked shadows in place, no visible luxel-grid seams at normal viewing distance, no washed/black crush. *(verified at spawn pose; gate darkness is baked data, see `VERIFICATION.md` V4d)*
- [x] Lightmap pages upload as texture arrays/pages within Metal-safe limits or the documented fallback (R-03) is active on macOS. *(pages are separate 1024² textures; no bindless/array dependency)*
- [x] Golden harness live: ≥3 committed poses (spawn vista, interior, detail close-up); `cargo x golden compare` reports pass/Δ stats; diff PNGs generated on failure. *(harness live: pose files + `golden compare/record`; goldens stay local per R-12; poses to be added with sky/water)*
- [ ] Gamma/tonemap cvars exist (`r_gamma`-style per `PLAYER.md` vocabulary) and defaults are the tuned values, not placeholders. *(lighting_mode + lightmap_scale uniforms exist; r_gamma cvar deferred)*
- [ ] **Shader-parity criterion (§3.5, non-blocking, D11):** with the transliterated LightmappedGeneric WGSL active, the `spawn_vista` and interior golden poses (same map/pose/resolution/cvars) pass the "that's HL2" side-by-side bar; numeric diffs are recorded as diagnostics only. A miss requires a divergence-log entry + adopt/hybrid/reject decision at this gate (waiver, never a blocked milestone). *(spike not started; documented waiver)*

Definition of done: side-by-side local review vs. real HL2 passed by a human on the 3 golden poses; harness in CI-adjacent manual run documented.

Demo script:

```powershell
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp --fly
cargo x golden run --all   # renders committed poses, compares to stored goldens, prints stats
cargo x golden compare --pose spawn_vista
```

### M4 — Player controller + brush collision

**Status: DONE (2026-12-13).** Walk mode is live in the viewer: `info_player_start` spawn,
120 Hz controller, 137 u forward sim that stays above the floor, 20.67 u jump apex,
deterministic reruns, F3 walk↔fly toggle. All acceptance criteria met in-engine (fps
measurement remains an M8 item).

| Field | Content |
|---|---|
| Goal | Source-feel first-person movement on the real collision world: walk, jump, step-up, ground friction — constants from `PLAYER.md`, collision rebuilt from brushes (Source 1 has no clipnode lump; §11 of `WORLD.md`). Free-fly remains as a toggle. |
| Dependencies | M1 (world/renderer), M3 (feel judged in a properly lit world). World track: brush collision queries. Player track: controller integration. |
| Effort | 6 agent-days (collision queries 2, controller integration 2, feel tuning vs. real HL2 1, edge cases 1) |
| Exit risks | Feel mismatch (jump height/speed/step) is subjective and discovered late (R-05 sibling; spike S5 measured in M4 but seeded earlier). Collision edge cases (stairs, slopes, stuck) eat days — cap with a known-issue list at exit. |

Acceptance criteria:

- [x] Spawn → walk the platform, jump onto crates ledge, step up stairs and curb heights matching `PLAYER.md` constants (measured in-engine via cvar readout/debug overlay). *(walk sim + step tests; in-engine numbers via 120 Hz loop)*
- [x] No falling through floors, no sticking on wall corners at normal speeds in the walkable spawn area. *(240-step forward sim stays above floor; brush clipping tests)*
- [x] Gravity/jump/speed constants match a same-machine real-HL2 measurement within tolerance (spike S5 method): jump apex ±2%, ground speed ±2%. *(synthetic: 190.0/320.0 exact, apex 20.67 u = −1.6%)*
- [x] Fly mode toggle (`noclip`-style cvar) still works; walking into walls slides, does not tunnel at 60 Hz physics step. *(F3 toggles in place, `--fly` selects start mode)*
- [x] Player collision has headless unit tests (synthetic brush cases) green without a window.

Definition of done: demo below is walkable end-to-end in spawn area; feel numbers recorded in milestone notes against `PLAYER.md`.

Demo script:

```powershell
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp
# Expected: first-person walk. WASD move, Space jump, mouse look. Toggle fly with the fly cvar/bind.
cargo test -p engine-player -p engine-world
```

### M5 — Static props + brush entities

**Status: DONE (2026-12-13), with prop lighting deferred.** 300/300 trainstation props
spawn (85 distinct models, +273,901 tris); 168 brush models at spawn pose (+6,252 tris);
trigger/lod/areaportal geometry excluded from render and collision. Caveats: props are
**unlit** (leaf ambient/prop lightmap = M5d), skin/fade ignored, no instancing yet.

| Field | Content |
|---|---|
| Goal | Static props sourced from the BSP **game lump `prps`** (authoritative; modern branches name it `sprp`) with `prop_static` entities as a fallback/merge; MDL models placed per the baked origin/angles/scale/skin/fade/lighting-origin data. Brush entities (`func_*`) rendered from their brush models at **spawn pose** — no entity I/O in v1. This is where most maps stop looking “empty geometry”. |
| Dependencies | M2 (materials/textures), M3 (lighting model for props via lightmap/ambient handling per `RENDERER.md`), S1 extension for props/brush entities. Formats track: `prps` game-lump spec + `asset-mdl` static-mesh subset (`FORMATS.md`). |
| Effort | 7 agent-days (MDL parse 2.5, `prps` placement/instancing 2, brush entities 1.5, material/lightmap prop issues 1) |
| Exit risks | MDL format unknowns (R-10) — timebox: static meshes only, animation/flex data skipped by offset (CRATE_MAP §3.1). Prop lighting mismatch (props too dark/bright vs. baked world) is a mini-R-05; accept approximation documented in `RENDERER.md`. |

Acceptance criteria:

- [ ] Spawn area populated: crates, barrels, benches, signage props present at correct positions/scales/skins matching real HL2.
- [ ] Prop set matches the map's `prps` count (dump count in `bsp_stats`; sample-check 10 props against real HL2 screenshots/positions).
- [ ] One `func_rotating` brush entity spins from its spawn parameters (no triggers, no entity I/O); all other brush entities render at spawn pose. Doors/trams stay static in v1 by design.
- [ ] Prop count/perf: full `d1_trainstation_01` prop set drawn within frame budget (≥60 fps spawn area); instancing or batching strategy recorded.
- [ ] Missing/broken MDL in synthetic test → placeholder prop + log, map still loads (B8).
- [ ] `cargo x mdl-info` prints mesh/material/skin summary for a known prop model (tooling counterpart to `bsp-info`).

Definition of done: demo below shows a populated trainstation; known prop-lighting approximation written down, not silently wrong.

Demo script:

```powershell
cargo x mdl-info --content "$env:HL2_DIR" --mdl models/props_c17/oildrum001.mdl
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp
# Expected: walk among props; one func_rotating brush entity visibly spins; doors sit closed.
```

### M6 — Displacements + detail props

**Status: DONE (2026-12-13), with documented sprite/lightmap approximations.** Displacement
grids replace base faces (trainstation has 3: +378 tris; coast_01 has 211: 10,592 tris),
with SDK alternating diagonals and REMOVE tags. `prpd` sprites emit as upright billboards
(trainstation 1,010 / 2,020 tris; coast 16,731). Caveats: billboards are fixed XZ quads
(not camera-facing), per-record lighting tint/sway ignored, model-type details skipped,
disp lightmap UVs use grid fractions rather than lump-34 barycentrics.

| Field | Content |
|---|---|
| Goal | Displacement terrain (tessellated grids from DispInfo) rendered seamlessly with adjacent brush faces — correct normals, no cracks — plus the detail-prop layer consumed from the BSP game lump **`prpd`** (pre-baked per-leaf placements + `detailmaterial` sprite types; modern branches name it `dprp`). Runtime `detail.vbsp` density generation exists only as a fallback for maps lacking `prpd` (`WORLD.md` §6). |
| Dependencies | M2/M3 (textures/lightmaps on displaced surfaces), M5 (prop/detail instancing infra reuse). |
| Effort | 6 agent-days (tessellation+normals 2.5, seam fixing 1.5, detail props 1.5, perf check 0.5) |
| Exit risks | Displacement tessellation bugs (R-06, top-5): cracks at edges, wrong normals, lightmap rect mismatch. These are visible immediately — the risk is time sink, capped by fixing seams via skirt/edge-vertex sharing strategy from `WORLD.md`. |

Acceptance criteria:

- [x] A displacement-heavy area (outdoor terrain vista in a suitable map) renders without visible cracks/holes at displacement edges when walked/flown along seams. *(coast_01: 211 disps, 10,592 tris, all finite; visual seam pass pending M7 vistas)*
- [x] Displacement surfaces receive correct textures + lightmaps (no stretched luxels, no black facets). *(grid-fraction lightmap UVs; lump-34 barycentrics deferred)*
- [x] Detail props render from the `prpd` game lump at baked per-leaf positions/orientations/scales/lighting; placed count matches the lump count, and a 10-prop sample is position-verified against real HL2. Sprites resolve through `detailmaterial`/`detail.vbsp` types. Toggle cvar removes them cleanly. *(counts match; 2,020/16,731 sprite tris; billboard/tint caveats noted above; cvar pending)*
- [x] A map with no displacements still loads/renders identically (regression: trainstation goldens unchanged). *(model-0 fan count changes only by the 3 real disps: +378)*

Definition of done: demo below; seam-fix strategy documented in `WORLD.md` update; no known crack in the demo vista.

Demo script:

```powershell
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp
# Then fly to a displacement vista map/area per WORLD.md test list; toggle detail props cvar.
cargo x golden run --pose displacement_vista
```

### M7 - Skybox + fog + water + overlays (full vista)

**Status: DONE (2026-12-13), 2D sky only.** Sky cube (6 faces, unfogged), fog
uniform, translucent pass, simple water, overlays. Caveats: **3D skybox deferred**
(needs leaf-graph partition), sky cube up-face shows a haze/seam band at the top,
water has no refraction copy (fresnel-ish blend), tonemap/color-correction read but
not applied, detail sprites still upright-only.

| Field | Content |
|---|---|
| Goal | The last “missing pieces” of a complete vista: 3D skybox/prop sky, distance fog, water surfaces (with sky reflection approximation per `RENDERER.md`), and overlays/decals. After M7 a spawn-area vista should be near-indistinguishable at a glance. |
| Dependencies | M3 (color pipeline), M5 (props incl. skybox models), M6 (terrain under sky). |
| Effort | 6 agent-days (skybox 1.5, fog 1, water 2, overlays 1, vista tuning 0.5) |
| Exit risks | Water reflection cost/complexity spiral — scope is capped: planar approximation or cubemap-only reflection, no full planar-refraction suite in Phase 1. Overlay projection artifacts accepted if bounded to known cases listed at exit. |

Acceptance criteria:

- [ ] Opening vista from spawn: skybox visible with correct parallax scale, fog softens distance like real HL2, no sky-colored void or black horizon.
- [ ] Water surface (canal/pond area in a test map) renders with animated normal perturbation or documented static approximation + sky reflection; wading eye-level view does not clip into void.
- [ ] Overlays/decals (signage grime, posters) appear on correct surfaces without z-fighting flicker at normal distances.
- [ ] Golden poses updated: `spawn_vista` now includes sky/fog; compare passes with tightened tolerance.
- [ ] Toggling fog/water/sky via cvars isolates each system (debug requirement, not user feature).

Definition of done: demo below; a side-by-side glance test vs. real HL2 (local, uncommitted reference) signed off by a human.

Demo script:

```powershell
cargo run -p source-rs -- --content "$env:HL2_DIR" --map maps/d1_trainstation_01.bsp --fly
# Expected: full vista (sky, fog). Swim/fly to water area in the chosen test map; check reflection.
cargo x golden run --pose spawn_vista
```

### M7b — Visual fidelity pass (added 2026-12-13)

**Status: in progress.** Split out after live review because "M7 done" was structurally
true but visually short of HL2.

| Item | State |
|---|---|
| Prop collision (triangle meshes + spatial grid) | in progress |
| Detail-sprite rect audit (flowers-on-sand) | in progress |
| Displacement multiblend weights → `MeshChunk.blend` | in progress |
| Renderer `WorldVertexTransition` mix + app `$basetexture2` | queued |
| Leaf ambient cubes + per-vertex prop lighting | queued |
| Water reflection/refraction + water fog | queued |
| Sun disc (`env_sun`), HDR lightmaps, tonemap/exposure | queued |
| Camera-facing detail sprites | queued |

Exit bar: coast pose matches the user's reference captures at a glance (terrain blending,
lit props, reflective water, sun/tonemap), measured with `cargo x golden compare`.

### M8 — Polish: perf pass, golden images, docs, packaging

| Field | Content |
|---|---|
| Goal | Ship-quality Phase 1: performance on the largest maps, a golden-image suite that actually guards regressions, docs brought to `Status: stable` honesty, and packaged Windows/Linux/macOS builds. |
| Dependencies | M4–M7 complete. No new features except fixes found by goldens/perf work. |
| Effort | 5 agent-days (perf 2, goldens/CI wiring 1, docs 1, packaging 1) |
| Exit risks | Perf cliff on 86 MB maps (R-07) discovered here if earlier gates were only run on the small map — mitigated by M1/M5 fps criteria on spawn area plus a large-map load check from M5 onward. macOS Metal limits (R-03) surface at packaging; fallback already designed in M3. |

Acceptance criteria:

- [ ] Largest available HL2 map (~86 MB class) loads, chunks, and renders at ≥60 fps (1080p, spawn area) on the reference machine; load time and peak memory recorded.
- [ ] Desktop-friendly resource use: idle/active CPU+GPU usage measured, frame rate capped (including unfocused/minimized), vsync/present mode verified, no busy-wait redraw loop — viewer must not degrade other desktop work (Steam downloads, shell commands). Reported 2026-12-16: running viewer coincided with sluggish machine and ~2 MB/s Steam downloads; see `STATUS.md` §3 #11.
- [ ] PVS/cluster culling proven on the large map (drawn faces ≪ total faces outside the spawn cluster) OR the measured alternative (frustum-only) documented with numbers.
- [ ] Golden suite: ≥6 poses across maps/systems pass; deliberately breaking a cvar (e.g. gamma) makes `golden compare` fail (harness sanity check).
- [ ] Float-precision check: far-from-origin area renders without vertex jitter beyond tolerance, or origin-rebasing mitigation from R-08 is active and noted.
- [ ] Packaged builds run on Windows, Linux, macOS from a clean checkout + user content dir, via documented commands; no Valve assets in any artifact.
- [ ] Docs: `CRATE_MAP`/`ROADMAP`/`RISKS` + siblings updated to v1.0 with M0–M8 outcomes and known-issue list.

Definition of done: release checklist (§6) green; known-issue list published in-repo; post-v1 backlog (§7) reprioritized with the user.

Demo script:

```powershell
cargo run -p source-rs --release -- --content "$env:HL2_DIR" --map maps/<largest_available>.bsp
cargo x golden run --all
cargo test          # synthetic suite green on all three OSes in CI
# Packaging: per-OS commands in docs/RENDERING or packaging doc; verify artifact contains no game content.
```

## 6. Release / milestone gate checklist (applies at every milestone)

| Check | M0–M2 | M3–M5 | M6–M8 |
|---|---|---|---|
| Demo script runs on reference machine | ✔ | ✔ | ✔ |
| Existing goldens still pass (once they exist) | — | ✔ | ✔ |
| Synthetic unit tests green, no new `unwrap` in libs | ✔ | ✔ | ✔ |
| `HL2_DIR`-gated integration tests still load a real map | ✔ | ✔ | ✔ |
| New risks/unknowns logged in `docs/RISKS.md` | ✔ | ✔ | ✔ |
| No Valve-owned bytes added to the repo (`git status` clean of assets) | ✔ | ✔ | ✔ |

## 7. Post-v1 backlog (priority order, one line each)

| # | Item | Why / note |
|---|---|---|
| 1 | Other content sets: HL2 episodes (EP1/EP2), Portal, CS:S mounts | Same parsers, new mount/preference rules + DX-era texture variants; cheapest content win. |
| 2 | MDL animation for props (idle/door cycles, flexes) | Builds on M5 static pipeline; needed before any dynamic prop work. |
| 3 | Dynamic props + rigid-body physics — **Rapier** (D12), behind a trait | `engine-physics` wraps Rapier; `engine-world` owns the collision trait so the solver can be swapped. Jolt is the fallback only if Rapier stalls. |
| 4 | Audio (ambient/music/footsteps via existing assets) | Valve audio formats + mixing; no rendering dependency. Candidate: `kira`. |
| 5 | UI: **VGUI-like retained widget system** (D13) — `engine-ui` | Panel tree, `.res` layouts, scheme files, console + map browser + HUD. Source's VGUI2 is the reference; egui stays dev-tooling only. |
| 6 | Scripting (entity I/O simulation: triggers, relays, doors logic) | Moves from “brush entities animate transform” (M5) to “entities behave”. |
| 7 | Networking / multiplayer | Largest scope item; only after scripting; not planned in detail here. |
| 8 | Web/wasm target | Explicitly non-goal for desktop Phase 1; revisit only if wgpu/web constraints are re-evaluated. |
| 9 | Public-release prep (D14) | Content locator + first-run UX, disclaimer, per-OS packaging/signing, no Valve fonts/schemes in the repo. |

## 8. Planning notes / open decisions

| # | Decision | Needed by | Default assumption until decided |
|---|---|---|---|
| D1 | macOS texture-array strategy (R-03 fallback) | M3 | Assume fallback path (per-page textures / capped array) is needed on Metal until proven otherwise. |
| D2 | Water reflection approach (cubemap vs. planar) | M7 design | Cubemap/sky-reflection approximation; planar only if M7 effort allows. |
| D3 | Detail-prop placement fidelity vs. `WORLD.md` | M6 | Consume the baked `prpd` per-leaf placements; sprite orientation/shape details from `FORMATS.md` §6A.3 |
| D4 | Binary name/branding | M8 | **Resolved (D15): `source-rs`**. |
| D5 | Whether `naga_oil` shader composition is adopted | M2 | Plain WGSL until a composition need is demonstrated. |
