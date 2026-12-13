# Crate Map — Source Engine Reimplementation (Rust + wgpu)

Status: draft v0.1
Owner: plan agent
Last updated: 2026-12-13
Scope: Cargo workspace layout, crate boundaries, external dependencies, testing layout, and bootstrap file order for the Phase 1 HL2 map viewer.

Sibling specifications: `docs/FORMATS.md` (BSP/VPK/VTF/VMT/MDL/KV layouts), `docs/RENDERER.md` (wgpu passes, bind groups, materials), `docs/WORLD.md` (load pipeline, chunks, PVS, props, collision), `docs/PLAYER.md` (movement constants, camera, input, cvars). This document decides *which crate owns which types*; those documents decide *what the data means*. Where they conflict, the sibling technical document wins on semantics and this document wins on placement, and the conflict is logged in §11.

Shared vocabulary used throughout: world, surface, face, leaf, cluster, chunk, prop, material, lightmap page, luxel.

## 1. Principles

| # | Principle | Consequence |
|---|---|---|
| P1 | One shippable binary, many libraries | Exactly one binary crate (`app`); every capability is a library reusable by `xtask` and tests without a GPU. |
| P2 | Decoders know nothing about rendering | `asset-*` crates produce plain Rust data (bytes, images, face geometry); no `wgpu` types leak into them (§6). |
| P3 | The world is CPU data until the renderer asks | `engine-world` builds chunks/surfaces/props in memory; `engine-render` uploads. Neither guesses the other's job. |
| P4 | Fallible everywhere at boundaries | File, parse, GPU, and shader paths return `Result`; `unwrap`/`expect` only in `xtask`, tests, and proven invariants with a `SAFETY`/invariant comment. |
| P5 | No Valve asset ships in the repo | All content is located at runtime via `HL2_DIR` env var or `--content` flag (§9.4, `docs/RISKS.md`). |
| P6 | Headless-first verification | Asset loading, PVS, and collision must be testable without opening a window; rendering is verified by golden images, not by manual eyeballing alone. |
| P7 | Docs hierarchy for format/constant questions | Consult the VDC wiki (developer.valvesoftware.com) first in practice. **Order of authority when disputed: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website.** Any disagreement is logged in §11 with shipped-build evidence winning. |
| P8 | Shader parity is reimplementation, not transcription | WGSL in `engine-render` reimplements Source stdshader math in original code (§3.2); no Valve HLSL or SDK files are copied or vendored (`docs/RISKS.md` R-22). |

## 2. Workspace strategy

### 2.1 Layout

| Decision | Choice | Rationale |
|---|---|---|
| Workspace shape | Single Cargo workspace at repo root; all crates under `crates/`, plus `xtask/` and `testkit/` | One lockfile pins one `wgpu`/`winit` version everywhere; cross-crate refactors are single commits. |
| Edition | Rust edition 2024 for every crate | Current edition at planning time; no mixed-edition friction. Stable since Rust 1.85. |
| MSRV policy | `rust-version` set at workspace root to the then-current stable; CI tests MSRV + stable; bump at most once per milestone | Edition 2024 sets a hard floor (1.85). A rolling MSRV avoids surprise breakages from new std APIs while not freezing on an old compiler. The concrete MSRV number is recorded at M0 and marked `[UNVERIFIED]` until `rustc --version` is checked on the dev machine. |
| Binary count | One binary (`crates/app`, package `source-rs`) | Phase 1 is one product: the map viewer. Extra binaries (asset inspector) live in `xtask`, not in the shipped set. |
| Library count | ~16 v1 crates (§3) + 2 planned post-v1 (`engine-ui`, `engine-physics`) | Decoders must be fuzzable/testable headlessly; renderer and world must evolve in parallel tracks (`docs/ROADMAP.md` §3). |
| Feature flags | Minimal: `meshopt` optimization and `dev-console` (egui) are opt-in features | Default build stays lean for packaging; experiments never become implicit dependencies. |
| Profiles | `[profile.dev]` keeps debug assertions for world/render invariants; `[profile.release]` = `lto = "thin"`, `codegen-units = 1` for the shipped binary only | Perf work on 86 MB maps needs a meaningful release profile early, but dev iteration speed matters more in M0–M2. |
| Toolchain file | `rust-toolchain.toml` pinning channel + components (`rustfmt`, `clippy`) | Reproducible builds across Windows/Linux/macOS dev machines. |
| xtask pattern | `xtask` binary crate run via `cargo run -p xtask -- <task>` (with `.cargo/config.toml` alias `x`) | Standard cargo-xtask; asset inspection and golden-image running must not pollute the shipped binary. |

### 2.2 Workspace manifest sketch (illustrative, not shipped code)

```toml
[workspace]
resolver = "2"
members = ["crates/*", "xtask", "testkit"]

[workspace.package]
edition = "2024"
rust-version = "1.85"        # floor for edition 2024; re-pinned at M0 [UNVERIFIED vs installed toolchain]
license = "MIT"                # project code only; third-party attributions in repo-root NOTICE (section 3.3)

[workspace.dependencies]
# Central version pins live here; crates inherit with { workspace = true }.
# See section 5 for the full table and maturity notes.
```

### 2.3 Why one binary + libraries (not a plugin model, not a monolith)

| Alternative considered | Rejected because |
|---|---|
| Single monolithic crate | Decoders (`asset-vtf` DXT decode etc.) cannot be fuzzed or golden-tested without dragging in `wgpu`; parallel tracks collide in one namespace. |
| Binary-per-tool (`bspinfo`, `vpklist`, … as shipped binaries) | Packaging/versioning multiplies; users need one viewer. Inspection tools belong in `xtask`. |
| Dynamic plugin architecture | Scope: Phase 1 loads one known content set (HL2 20th Anniversary). Plugins add ABI/versioning cost with no Phase 1 consumer. |
| Chosen: one binary + internal libraries | `xtask` reuses decoders headlessly; tests link decoders without a GPU; the binary is the only artifact that must be packaged per OS. |

## 3. Crate table

Key public types are listed per crate; detailed semantics live in the sibling docs named in the last column.

| Crate | Responsibility | Key public types | Depends on | Used by | Spec |
|---|---|---|---|---|---|
| `engine-core` | Thin foundation: units, id newtypes, shared error kinds (M0). Math aliases over `glam` land in M1. | `FaceId`/`LeafId`/`ClusterId`/`EntityId`/`ModelId`, `units::{METERS_PER_UNIT,to_meters,to_units}`, `CoreError` | `thiserror` | (almost) every crate | `WORLD.md`, `PLAYER.md` |
| `asset-kv` | KeyValues parser shared by VMT, BSP entity lump, and config files | `KvDocument`, `KvObject`, `KvValue::{Str,Object}` (scalars keep exact text; `Int`/`Float` exist for construction), `kv::parse(&str)`, `get_str/get_f32/get_i64/get_object` | `engine-core` (errors/ids only, or none) | `asset-vmt`, `asset-bsp`, `engine-cvars`, `xtask` | `FORMATS.md` §10 |
| `asset-vpk` | Read-only VPK v1/v2 archives (shipped HL2 packs are v2); path normalization; precedence across mounted packs | `VpkArchive`, `VpkMount` (ordered pack list), `VpkEntry`, `open_mount(&[PathBuf])` | `engine-core`, `memmap2` (optional behind feature), `std::fs` | `engine-assets`, `xtask`, `testkit` | `FORMATS.md` |
| `asset-bsp` | Parse BSP v19/v20/v21: header, lump directory, lumps into typed tables, game lump (`prps`/`prpd` + modern aliases) | `BspFile`, `BspHeader`, `LumpKind`, `BspLump<T>`; typed lump structs (`BModel`, `CurveNode`, `Node`, `Leaf`, `Face`, `TexInfo`, `DispInfo`, `StaticProps`, `DetailProps`, `Entity` via `asset-kv`) | `engine-core`, `asset-kv`, `bytemuck` (checked casts) | `engine-world`, `xtask`, `testkit` | `FORMATS.md`, `WORLD.md` |
| `asset-vtf` | Decode VTF textures: DXT1/3/5, uncompressed, HDR paths as encountered | `VtfImage`, `VtfFrame` (decoded RGBA8 or linear HDR as `Vec<f32>`), `VtfError`, `decode(&[u8])` | `engine-core`, `bytemuck`; `image` **dev-only** for fixture export | `engine-assets`, `engine-render` (via assets), `xtask` | `FORMATS.md`, `RENDERER.md` |
| `asset-vmt` | Parse VMT materials on top of KeyValues | `VmtMaterial`, `VmtShaderKind` (LightmappedGeneric, UnlitGeneric, …), `SurfaceProp` enum, texture slot map (base, bump, lightmap-relevant flags) | `asset-kv`, `engine-core` | `engine-assets`, `engine-world`, `xtask` | `FORMATS.md` |
| `asset-mdl` | Parse MDL headers/models for static props: meshes, materials, eye/bone stubs needed for static placement | `MdlModel`, `MdlMesh`, `MdlSkin`, `parse_header(bytes)`, `load_meshes(...)` | `engine-core`, `bytemuck` | `engine-world` (props), `xtask` | `FORMATS.md`, `WORLD.md` |
| `engine-assets` | Umbrella: resolves `(mounts, vmt, vtf, mdl, bsp)` into owned CPU assets; caches by normalized path; owns no GPU state | `AssetDb`, `LoadedMaterial`, `LoadedTexture`, `AssetKey` (normalized path), `AssetError` | `asset-vpk`, `asset-bsp`, `asset-vtf`, `asset-vmt`, `asset-mdl`, `engine-core`, `parking_lot` (cache lock) | `app`, `engine-world`, `engine-render`, `xtask` | `FORMATS.md` |
| `engine-render` | wgpu device/queue/surface, frame graph, pipelines, bind groups, texture/lightmap-page upload, sky/fog/water passes; owns all WGSL sources under `shaders/` (§3.2) | `Renderer`, `FrameGraph`, `RenderScene` (consumer side), `MaterialRegistry`, `LightmapAtlas`, `TextureCache`, `GpuChunk` | `wgpu`, `naga_oil` (shader composition; may be dropped for plain WGSL), `bytemuck`, `engine-core`, `engine-assets` (types) | `app` | `RENDERER.md` |
| `engine-world` | CPU world: BSP→chunks, materials assignment, PVS/cluster culling data, static prop instances, brush entities, clipnode collision queries | `World`, `Chunk`, `Surface` (render-ready face geometry, pre-upload), `PropInstance`, `BrushEntity`, `CollisionWorld`, `PvSet` | `engine-core`, `engine-assets`, `asset-bsp`, `rayon` (chunk building) | `app`, `engine-render` (via `RenderScene`), `engine-player` (collision) | `WORLD.md` |
| `engine-player` | First-person controller: movement integration, gravity/jump, step, clipnode collision response, view bob (feel only) | `PlayerController`, `PlayerState` (pos/vel/on-ground), `MoveInput` (wish-move), `collision::sweep(...)` | `engine-core`, `engine-world` (collision traits/structs) | `app` | `PLAYER.md`, `WORLD.md` |
| `engine-input` | Translate winit events into abstract actions; mouse-look accumulation; rebinding data | `InputState`, `Action` enum (Move, Jump, FlyToggle, Console, …), `MouseDelta`, `capture_mouse(bool)` handling helpers | `winit` (event types re-exported minimally), `engine-core` | `app`, `engine-player` (consumes `Action`/`MoveInput`) | `PLAYER.md` |
| `engine-cvars` | Cvar registry, console commands, key binds, config file (KeyValues or simple `key value` lines — decide in M0, see §11) | `CvarRegistry`, `CvarValue` (`Bool`/`Int`/`Float`/`Str`), `Console`, `BindMap`, `Config` load/save | `asset-kv`, `engine-core`, `serde`/`serde_json` (pose saving only, §5) | `app`, `engine-player`, `engine-render` (debug cvars), `xtask` | `PLAYER.md` |
| `app` | Binary: winit event loop, window/surface setup, owns `Renderer` + `World` + `PlayerController` + `Cvars`, per-frame orchestration, CLI args (`--content`, `--map`, `--fly`, …) | `main()`, `App`, `Frame` orchestration (private) | all `engine-*`, `winit`, `wgpu` (surface glue only), `clap`, `tracing` | — (shipped binary `source-viewer`) | `RENDERER.md`, `PLAYER.md` |
| `xtask` | Dev/inspection binary: lump stats, VPK listing, VTF eyeball export, golden-image/pose harness, shader-parity compare, reference-checkout fetcher, fixture generation triggers | CLI subcommands: `bsp-info`, `vpk-list`, `vtf-dump`, `golden`, `shader-parity`, `pose`, `ref-fetch`, `bench-load` | `asset-*`, `engine-assets`, `engine-world`, `clap`, `anyhow`, `testkit` | — (dev only, never shipped) | `FORMATS.md` |
| `testkit` | Test support: synthetic fixture builders (minimal BSP/VPK/VTF bytes), golden-image compare with tolerance, temp-dir and env gating helpers | `fixtures::minimal_bsp()`, `fixtures::tiny_vtf()`, `golden::compare(png_a, png_b, tol)`, `require_hl2_dir() -> Option<PathBuf>` | `asset-*` (read-back checks), `image` (dev compare) | `xtask`, integration tests in every crate | §9 |
| `engine-ui` *(post-v1, D13)* | VGUI-like retained UI: panel tree, `.res` layout + scheme parsing (via `asset-kv`), font atlas, input routing, wgpu quad/text renderer | `UiRoot`, `Panel` trait, `PanelId`, `UiEvent`, `Scheme`, `Layout`, `UiRenderer` | `engine-render` (wgpu types), `asset-kv`, `engine-core`, `engine-input` | `app` | `ROADMAP.md` §7 |
| `engine-physics` *(post-v1, D12)* | Rapier wrapper: static colliders built from world geometry, rigid bodies, character proxy; no gameplay logic | `PhysicsWorld`, `BodyHandle`, `ColliderDesc`, `StepParams`, `RayHit` | `rapier3d`, `engine-core`, `engine-world` (collider source) | `engine-world`, `app` | `ROADMAP.md` §7 |

### 3.1 Crate notes (boundaries that are easy to get wrong)

| Crate | Note |
|---|---|
| `engine-core` | Deliberately thin. If a type needs I/O, GPU, or parsing, it does not belong here. `glam` re-exports and Hammer-unit math types arrive in M1; until then only units/ids/errors live here. |
| `asset-kv` | The single KeyValues parser. VMT and BSP entities must not grow private ad-hoc parsers; quirks (comments, conditional tokens) are handled once, here. |
| `asset-vpk` | Owns VPK path semantics: case-insensitivity, `/` normalization, and mount precedence (later packs override earlier, matching Source lookup order). Consumers never see raw pack offsets. |
| `asset-bsp` | Pure byte→struct decoding. No chunking, no PVS, no material resolution — that is `engine-world`'s job (`WORLD.md`). |
| `asset-vtf` | Decode time matters on big maps: DXT decode is the sanctioned `unsafe`/SIMD hotpath (§7). Output type distinguishes LDR RGBA8 from HDR linear data; the renderer decides the GPU format. |
| `asset-vmt` | Produces a material *description*; converting it to pipelines/bind groups is `engine-render`'s job (`RENDERER.md`). Unknown shader kinds degrade to a visible debug material, never a panic. |
| `asset-mdl` | Phase 1 needs static-prop meshes only: no animation, no bone posing. Parsing stops at mesh/material/skin data needed for placement (`WORLD.md`); animation tables may be skipped with a documented `todo`-free skip (offset advance), not a failure. |
| `engine-assets` | The only crate allowed to know "which pack wins" at load time. `engine-world` asks for `LoadedMaterial` by name; it never opens VPKs itself. |
| `engine-render` | The only crate allowed to hold `wgpu` handles long-term. `app` holds the surface/window and hands them in. |
| `engine-world` | Owns `RenderScene` *production* (CPU side); `engine-render` owns its GPU interpretation. The handoff struct is sketched in `docs/ROADMAP.md` §3. |
| `engine-player` | Depends on `engine-world` collision data, never on `engine-render`. Feel constants come from `PLAYER.md` via cvars, not literals scattered in code. |
| `engine-input` | Abstracts winit so `engine-player` tests can feed synthetic `Action`s. Raw winit types stop at this crate's edge (except `app`, which forwards events). |
| `engine-cvars` | Console/binds/config. Debug draw and renderer toggles register here so the dev console (egui, dev feature) and CLI flags share one source of truth. |
| `app` | Orchestration only: no decoding, no meshing, no movement math. If a function needs a unit test with fabricated inputs, it probably belongs in a library crate. |
| `xtask` | May `unwrap` and print freely. Must reuse library crates — a second private BSP parser in xtask is a defect. |
| `testkit` | Test-only crate: excluded from the shipped binary's dependency graph. Golden comparison logic lives here so `xtask golden` and `cargo test` share it. |

### 3.2 Shader sources (inside `engine-render`)

| Convention | Rule |
|---|---|
| Location | `crates/engine-render/shaders/*.wgsl`, one file per Source shader family — e.g. `lightmapped_generic.wgsl`, `unlit_generic.wgsl`, `water.wgsl`, `sky.wgsl`, `debug.wgsl`. No WGSL string literals embedded in `.rs` files; `include_str!` (or build-time glob) loads from this directory only. |
| Module granularity | One WGSL module per stdshader family, mirroring material classes from `docs/RENDERER.md`. Shared chunks (fog, gamma/tonemap, sampler helpers) live in `common.wgsl` and are included explicitly; per-material variation goes in uniforms, not new modules (R-04). |
| Provenance header | Every shader file starts with a `shader_parity` doc-comment header naming the Source stdshader it reimplements, the SDK source file consulted as reference, the date, and the known-divergence log location. Header template below. |
| Parity status values | `status: transliterated|adapted|original` — `transliterated` = math follows the stdshader's structure in original WGSL code; `adapted` = structure changed for wgpu/Metal; `original` = written for wgpu with no stdshader counterpart (e.g. `debug`). |
| Divergence log | Each non-`original` shader lists known divergences (gamma, precision, sampler state, missing features) in its header and in the parity log owned by `docs/ROADMAP.md` §3.5 / `docs/RISKS.md` R-21. |

```wgsl
// shader_parity: family = LightmappedGeneric
// reference    = Source SDK 2013 materialsystem/stdshaders (behavioral reference only; no code copied)
// status       = transliterated
// diverges     = samplerState approximations (anisotropy, LOD bias); DX9 fixed-function legacy paths omitted
// divergences  = see docs/ROADMAP.md shader-parity log, entry LightmappedGeneric
```

Ordering: `LightmappedGeneric` is transliterated first (spike in M2, gate in M3, `docs/ROADMAP.md` §3.5); other families follow opportunistically and never block the renderer track.

### 3.3 Reference implementations and attribution

Our code is **MIT** licensed (workspace `license = "MIT"`). Reading prior art is encouraged; recording where it came from is mandatory.

| Item | Convention |
|---|---|
| Prior art | `noclip.website` — `https://github.com/magcius/noclip.website`, MIT (Copyright 2018 Jasper St. Pierre). Its LICENSE NOTE states reverse-engineered portions are also MIT. Its Source 1 module (`src/SourceEngine/`: `BSPFile.ts`, `VPK.ts`, `VTF.ts`, `VMT.ts`, `Studio.ts`, `EntitySystem.ts`, `StaticDetailObject.ts`, `UberShader.ts`, `Materials/*`, `Lightmap.ts`) may be read and adapted with attribution. Cross-check map per milestone: `docs/ROADMAP.md` §3.6. |
| SDK reference | Source SDK 2013 (`materialsystem/stdshaders` etc.) is a **read-only behavioral specification**, not MIT code to adapt. Reimplement math in original code; do not copy HLSL (`docs/RISKS.md` R-22). Authority order: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website. |
| `NOTICE` file | Repo-root `NOTICE` lists every third-party work we adapted (noclip.website first entry: name, URL, copyright line, license name, pinned commit SHA, and the files/modules it informed). A `NOTICE` entry is added **in the same commit** as the first adapted code; no entry, no merge. |
| Per-file provenance | Any file adapted from noclip carries a header comment, e.g. `// Derived from noclip.website src/SourceEngine/VPK.ts (MIT) — path normalization reimplemented for asset-vpk; see NOTICE.` For WGSL the `shader_parity` header (§3.2) plus the same provenance line. Prefer reimplementation from observed behaviour; treat noclip as semantic reference rather than copy-paste source (`docs/RISKS.md` R-23). |
| No vendoring | No reference code is vendored as a crate, copied tree, or git submodule. Nothing under `ref/` (below) is a build input, a dependency, or shipped. |
| `ref/` folder (optional) | Gitignored `ref/` at repo root holds read-only reference checkouts only: `ref/noclip.website` and `ref/source-sdk-2013`. It is never compiled, never linked, and CI never fetches it. `.gitignore` must contain `ref/`. |
| `xtask ref-fetch` | `cargo x ref-fetch` (idempotent; `--update` refreshes) clones/pulls the two reference repos into `ref/` at documented pinned SHAs and prints those SHAs for citation in docs/comments. It never builds them and fails soft (instructions printed) without network. Risk R-24 covers upstream moves; pinned SHAs are the mitigation. |
| Pinned SHAs | Every doc/comment citing a reference checkout cites its commit SHA (e.g. in `NOTICE` and `ROADMAP.md` §3.6 notes), so a later upstream move cannot silently change what a cross-check meant. |

## 4. Dependency direction (summary)

| Layer | Crates | May depend on |
|---|---|---|
| L0 foundation | `engine-core`, `asset-kv` | external math/error crates only |
| L1 formats | `asset-vpk`, `asset-bsp`, `asset-vtf`, `asset-vmt`, `asset-mdl` | L0 |
| L2 assets/world | `engine-assets`, `engine-world` | L0–L1 (`engine-world` also: `rayon`) |
| L3 systems | `engine-render`, `engine-player`, `engine-input`, `engine-cvars` | L0–L2 as noted in §3 (siblings only via traits/plain data: player↔world collision data, render↔world `RenderScene`) |
| L4 composition | `app`, `xtask`, `testkit` | everything below; nothing depends on L4 |

Rules: no upward dependencies, no cycles, no sibling-to-sibling concrete coupling except (a) `engine-player` → `engine-world` collision types and (b) `engine-render` consuming `engine-world`'s `RenderScene` plain data. Any new cross-crate dependency requires updating §3 and a note in §11.

## 5. External dependencies (versions believed current in 2026)

All versions are planning estimates to be pinned at M0 with `cargo add` against the live registry. `[UNVERIFIED]` = not checked against crates.io at writing time; verify before first lockfile commit. Maturity: **S**table / **U**nstable-API / **W**atch (low bus factor or slow releases).

| Crate | Believed version | Maturity | Used by | Risk / note |
|---|---|---|---|---|
| `wgpu` | 26.x `[UNVERIFIED]` | U | `engine-render`, `app` | Fast-moving API; expect breaking changes per minor. Pin exactly, upgrade deliberately behind facade (`Renderer`). See `docs/RISKS.md` R-02. |
| `naga` / `naga_oil` | matches `wgpu` release train `[UNVERIFIED]` | U | `engine-render` (optional) | Only if shader composition/includes are needed; plain WGSL avoids the dependency. Decide at M2 (`RENDERER.md`). |
| `winit` | 0.31.x `[UNVERIFIED]` | U (pre-1.0) | `engine-input`, `app` | Event-loop API churn is known; isolate behind `engine-input`. |
| `glam` | 0.30.x `[UNVERIFIED]` | S | `engine-core` (M1+) | Stable, ubiquitous. Wrap in `engine-core` to insulate call sites. Not a dependency yet: M0 is parsing only. |
| `bytemuck` | 1.2x `[UNVERIFIED]` | S | `asset-bsp`, `asset-mdl`, `engine-render` | Checked byte casts; `try_cast` paths only on untrusted file data (§7). |
| `memmap2` | 0.9.x `[UNVERIFIED]` | S | `asset-vpk`, `asset-bsp` (optional feature) | mmap of user files: handle 0-byte/truncated files explicitly (R-13). Feature-gated so tests can use `Vec<u8>` fixtures. |
| `zip` | 4.x `[UNVERIFIED]` | S-ish | — (none in Phase 1) | Listed only for future BSP-zip/packaging needs; **do not add** until a consumer exists. BSP/VPK are not ZIPs. |
| `thiserror` | 2.x `[UNVERIFIED]` | S | all library crates | Typed errors per crate (§8). |
| `anyhow` | 1.0.x | S | `app`, `xtask` only | Binary/CLI error context glue; banned from library crates. |
| `tracing` (+ `tracing-subscriber`) | 0.1.x / 0.3.x `[UNVERIFIED]` | S | all crates (facade/targets) | Structured logs with crate targets; no `println!` outside `xtask`. |
| `clap` | 4.5.x `[UNVERIFIED]` | S | `app`, `xtask` | Derive API for `--content`, `--map`, `--fly`, golden-runner flags. |
| `rayon` | 1.10.x `[UNVERIFIED]` | S | `engine-world`, `engine-assets` | Parallel chunk building / VTF decode. Keep threadpool lifecycle in `app`/`engine-world` init, not per-call. |
| `parking_lot` | 0.12.x `[UNVERIFIED]` | S | `engine-assets` cache, `engine-cvars` | Faster mutexes for caches; std fallback acceptable if dropped. |
| `meshoptimizer` (`meshopt`) | crate name/version `[UNVERIFIED]` | W | `engine-world` (optional feature) | Only behind feature flag for vertex-cache/index optimization of chunks; hand-rolled meshing must work without it. |
| `image` | 0.25.x `[UNVERIFIED]` | S | `testkit`, `xtask` (dev) | PNG export/compare for golden images and VTF eyeballing. **Dev-only**; never in shipped binary graph. |
| `egui` + `egui-wgpu` | 0.3x `[UNVERIFIED]`, pairs with `wgpu` version | U | `app` (dev feature `dev-console`) | Dev console overlay only. Feature-gated; shipped default build excludes it to avoid extra API churn surface. |
| `serde` + `serde_json` | 1.0.x | S | `engine-cvars` / `testkit` (pose saving) | Only for saving camera poses/golden metadata as JSON. Not a general config format (config stays KeyValues/simple lines per `PLAYER.md`). |

Dependency policy: versions enter via `[workspace.dependencies]` only; each addition needs a row here (version, maturity, consumer, risk) in the same commit. `cargo audit` runs in CI (§9.3). Any crate moving to **W** or unmaintained triggers the contingency in `docs/RISKS.md` R-14.

## 6. Boundary rules

| # | Rule | Enforcement |
|---|---|---|
| B1 | No `wgpu` types in `asset-*`, `asset-kv`, or `engine-world`'s public API. Decoders return CPU data; `engine-world` geometries are plain vertex/index/lightmap-rect data. | CI grep for `use wgpu` outside `engine-render`/`app`; review. |
| B2 | No game-asset paths hardcoded anywhere. Content root comes from `--content` flag, else `HL2_DIR` env var, else a documented default search (Steam library paths) — all in `app`/`xtask` arg handling, passed down as `PathBuf`. | Grep for `Half-Life 2` / `steamapps` literals outside the path-resolution module; fixtures use synthetic bytes. |
| B3 | All decoding is fallible: `Result<T, E>` with typed errors; lengths/offsets from files are checked before slicing. | `#[deny(clippy::unwrap_used)]`-style lints in lib crates (allowlist in tests/`xtask`); fuzz targets (§9.1). |
| B4 | `engine-world` never opens files. It receives `BspFile` + an `AssetDb` (or trait over it). `engine-render` never parses game formats. | Module review; the `RenderScene` handoff (§4, `ROADMAP.md` §3) is the only world→renderer interface. |
| B5 | No `println!`/`eprintln!` in library crates; use `tracing` with crate targets. | Clippy `print_stdout`/`print_stderr` deny in libs. |
| B6 | No global mutable state except inside `engine-render` (GPU) and `engine-assets` cache (locked). Cvars are an explicit registry object owned by `app` and passed by reference. | Review; cvar access goes through `CvarRegistry`, not statics. |
| B7 | Units are explicit: Hammer units at the world/player boundary, meters only inside renderer constants if needed, converted once in `engine-core`. Seconds for time. Luxels (lightmap texels) are renderer/atlas units, opaque to world code except rects. | Type aliases in `engine-core`; comments at conversion points. |
| B8 | Unknown-but-valid content degrades visibly, never panics: unknown material shader → checker/debug material; unknown lump version → typed error naming the version; missing texture → magenta placeholder registered in `AssetDb`. | Golden tests include a "broken content" synthetic map (§9.2). |
| B9 | No vendored reference code: no noclip/SDK files as crates, submodules, or copied trees; `ref/` is read-only and never a build input. Adapted code carries the §3.3 provenance comment + `NOTICE` entry in the same commit. | Review + grep for `ref/` paths in manifests/build scripts; `NOTICE` diff required when provenance comments appear. |

## 7. `unsafe` policy

| Where | Allowed? | Justification / constraint |
|---|---|---|
| `asset-vtf` DXT decode hotpath | Yes, scoped | Per-block DXT decode is the phase's hottest CPU loop on large texture sets; `unsafe` only for unchecked block indexing after length validation, or via `bytemuck` checked casts. Every block carries a `// SAFETY:` comment. |
| `asset-vpk` / `asset-bsp` mmap slicing | Yes, scoped | Zero-copy slicing of memory-mapped user files. All offsets/lengths validated with checked arithmetic *before* the `unsafe` slice construction; truncated/0-byte files are typed errors, never UB (R-13). `memmap2` behind a feature so pure-`Vec<u8>` fuzzing needs no mmap. |
| `engine-render` | Minimal | `bytemuck` zero-copy vertex/uniform uploads via safe `try_cast`/pod paths preferred. Raw pointer GPU interop requires a named justification in review. |
| `engine-core`, `engine-world`, `engine-player`, `engine-input`, `engine-cvars`, `app` | **Forbidden** (`#![forbid(unsafe_code)]`) | No hotpath need; math and collision stay auditable. Lifting this requires a §11 entry and a benchmark showing the win. |
| `xtask`, `testkit`, tests | Discouraged | Prefer safe APIs; convenience is not justification. |

Workspace default: `#![forbid(unsafe_code)]` in every crate manifest/lib root, with per-crate exemptions only for `asset-vtf`, `asset-vpk`, `asset-bsp` (mmap feature), granted by changing that crate root to `#![warn(unsafe_code)]` plus a policy note. Fuzzing (§9.1) must cover every `unsafe` site's input validation.

## 8. Error handling conventions

| Layer | Type | Notes |
|---|---|---|
| Library crates | Typed error enum per crate via `thiserror` (e.g. `BspError::BadVersion(u32)`, `VtfError::Truncated`) | Variants carry offsets/lump names where known; implement `std::error::Error`. |
| `engine-assets` | `AssetError` wrapping decoder errors + `NotFound(path)` + `MissingTexture(path)` | Missing *optional* content (texture) is a recoverable placeholder at this layer (B8), not a hard error. |
| `app` / `xtask` | `anyhow::Result` with `.context(...)` at each boundary (“loading map d1_trainstation_01”, “mounting VPKs from …”) | Error printed once at top level with `tracing`/stderr; no error strings built deep in libs. |
| `engine-render` | `RenderError` for device/adapter/surface/shader-compile failures | Shader compile errors surface naga/wgpu diagnostics in dev builds; release falls back to debug material (B8). |

## 9. Testing layout

### 9.1 Unit tests (per decoder, synthetic fixtures)

| Area | Fixtures | Asserts |
|---|---|---|
| `asset-kv` | Inline strings: nested objects, comments, quoted/unquoted values, malformed inputs | Parse trees equal expected; malformed → `Err`, never panic (proptest/fuzz seed corpus). |
| `asset-vpk` | `testkit` builds minimal VPK v1 + v2 archives in memory/tempdir (header, directory tree, fake `.vtf` payload) | Lookup, normalized paths, override precedence across two mounted packs. |
| `asset-bsp` | `testkit::fixtures::minimal_bsp()` — valid header + lump directory with tiny face/leaf/texinfo tables; mutated variants (bad version, truncated lump, 0-byte file) | Typed tables decode; every mutation → typed `Err`. |
| `asset-vtf` | Tiny hand-built VTFs (uncompressed 2×2; DXT1 4×4) with known texels | Decoded pixels exact; HDR-flagged fixture decodes to linear floats (per `FORMATS.md`). |
| `asset-vmt` | Sample VMT strings (LightmappedGeneric with `$basetexture`) | Shader kind + slots extracted; unknown keys preserved/ignored per `FORMATS.md`. |
| `engine-world` | Synthetic BSP → chunks on CPU | Face→surface meshing counts, PVS/cluster sets for a tiny hand-built tree, clipnode sweep vs. hand-computed cases. |
| `engine-player` | Fixed-timestep integration with synthetic collision | Jump height/gravity constants from `PLAYER.md` reproduced within tolerance; no GPU, no window. |
| `engine-cvars` | Registry + config round-trip in tempdir | Set/get, clamp, bind parse, save/load idempotent. |

Fuzzing: `cargo-fuzz` targets for `asset-kv`, `asset-bsp` header/lump-dir, `asset-vtf` header, `asset-vpk` directory parsing — run nightly/short-burst locally, not as a CI gate in M0–M2. The invariant under test is always *no panic, no UB, typed error or success*.

### 9.2 Integration tests (real HL2 content, opt-in)

| Test | Gating | Maps / content |
|---|---|---|
| `load_real_map` | `HL2_DIR` env var set (skip]: pass with message if unset) | Load `maps/d1_trainstation_01.bsp` (small, first view); assert lump counts > 0, entities parse, world builds chunks without error. |
| `load_large_map` | `HL2_DIR` + `#[ignore]` (explicit `--ignored`) | Largest available map (~86 MB class): load + chunk build completes; report time/memory via `tracing` (not asserted tight in CI). |
| `mount_content` | `HL2_DIR` | Mount all `hl2_*_dir.vpk` packs in documented order; resolve a known material + texture by path through `AssetDb`. |
| `broken_content` | synthetic (no `HL2_DIR`) | Map referencing a missing texture/material renders placeholders (world builds; renderer debug material selected) — validates B8. |

Rule: no test asserts on Valve-owned bytes beyond counts/parseability; no fixture derived from game content is committed (§9.4).

### 9.3 Golden-image harness

| Aspect | Design |
|---|---|
| Runner | `cargo run -p xtask -- golden run --map <bsp> --view <pose> --out <png>` reuses `app`'s renderer in headless/offscreen mode where `wgpu` allows, else windowed on dev machines. |
| Poses | Fixed camera poses saved as JSON (`pos`, `yaw`, `pitch`, `fov`, map name, cvar overrides) by `testkit`/cvar pose saving (`serde_json`, §5); committed poses reference maps by *name*, never by asset bytes. |
| Compare | `testkit::golden::compare`: per-pixel tolerance + max differing-pixel fraction (e.g. ≤0.1% pixels beyond Δ=8) to absorb AA/driver jitter; outputs diff PNG + stats. Thresholds tuned at M3 (gamma/tonemap) and re-tuned at M8. |
| Coverage | One pose per milestone demo view (trainstation opening vista is the canonical first pose, M1) + interior/lightmap-heavy pose (M3) + prop/displacement vista (M5/M6). |
| Determinism | Fixed timestep for any sim-dependent pose; static scene only in Phase 1 (no NPCs/physics), so poses are pure camera + cvars. |
| Storage | Golden PNGs are *our renders* (generated from user-owned content on a dev machine) — committable. Source-game screenshots for side-by-side reference are **not** committed (`docs/RISKS.md` R-12). |

Golden-image / pose harness subcommands (owned by `xtask`, logic in `testkit`):

| Subcommand | Purpose |
|---|---|
| `cargo x golden run [--map <bsp>] [--pose <name>\|--all]` | Render committed poses (fixed camera + cvars) headlessly where possible; writes our PNGs + per-pose stats. |
| `cargo x golden compare --pose <name> [--threshold-pct <f>]` | Compare a fresh render to the stored golden; prints differing-pixel fraction / max Δ; nonzero exit on threshold breach. |
| `cargo x golden capture --pose <name>` | Promote a fresh render to the stored golden after a reviewed change (never in CI). |
| `cargo x shader-parity --shader <Family> --pose <name> [--max-diff-pct <f>]` | Shader-parity mode of the same harness: renders the pose with the family's WGSL module, compares to the stored golden/reference stats, and appends divergences beyond threshold to the parity log (`docs/ROADMAP.md` §3.5). Used by the M2 spike (single wall face) and the M3 gate. |
| `cargo x pose list\|show <name>` | List/inspect committed pose JSON (map, camera, cvars, expected shader families) without rendering. |

### 9.4 CI matrix

| Job | OS | Toolchain | Runs | Assets |
|---|---|---|---|---|
| unit | windows-latest, ubuntu-latest, macos-latest | stable | `cargo test` (synthetic fixtures only), clippy `-D warnings`, rustfmt check | none |
| msrv | ubuntu-latest | MSRV pinned in workspace | `cargo check` + lib unit tests | none |
| audit/fuzz-smoke | ubuntu-latest | stable | `cargo audit`; short fuzz-seed corpus replay via testkit | none |
| integration (manual/nightly, self-hosted only) | windows (dev machine class) | stable | `HL2_DIR`-gated tests §9.2 with a locally mounted content dir | user-owned local install; **never uploaded to CI** |
| golden (manual, M3+) | dev machine | stable | `xtask golden` + compare; diffs posted as artifacts only from dev runs | local |

Headless GPU note: hosted runners lack reliable GPUs/drivers for `wgpu`; golden rendering is a dev-machine/self-hosted activity by design. Unit/integration coverage must therefore be strong enough that a renderer break is caught by compilation + synthetic scene tests, with goldens as the visual backstop.

## 10. First 10 files to create (workspace bootstrap, M0)

| # | Path | Purpose |
|---|---|---|
| 1 | `Cargo.toml` | Workspace root: members, `workspace.package` (edition 2024, MSRV), `[workspace.dependencies]` pins (§5), release profile. |
| 2 | `rust-toolchain.toml` | Pin stable channel + `rustfmt`/`clippy` components. |
| 3 | `.cargo/config.toml` | `x` alias for xtask (`cargo x <task>`). |
| 4 | `.gitignore` | Target dir, local content references, golden diff outputs; explicitly ignores any copied game files and the read-only `ref/` reference checkouts (§3.3). Repo-root `NOTICE` (§3.3) is created with the first adapted file, not before. |
| 5 | `crates/engine-core/Cargo.toml` + `src/lib.rs` | Foundation crate: IDs, units, error (glam math arrives M1); `#![forbid(unsafe_code)]`. |
| 6 | `crates/asset-kv/src/lib.rs` | KeyValues parser stub with tests — needed by both VMT and BSP entities; smallest useful first decoder. |
| 7 | `crates/asset-vpk/src/lib.rs` | VPK reader over `&[u8]`/`Vec<u8>` first (mmap feature later); in-memory fixture tests. |
| 8 | `crates/asset-bsp/src/lib.rs` | Header + lump directory parser; `xtask bsp-info` reads a real map against it (M0 demo). |
| 9 | `xtask/src/main.rs` | CLI skeleton: `bsp-info`, `vpk-list` subcommands using `clap` + `anyhow`. |
| 10 | `testkit/src/lib.rs` | Fixture builders + `require_hl2_dir()` gating helper; first synthetic-BSP test proves the harness before any real content is touched. |

After these 10: stub crates (`asset-vtf`, `asset-vmt`, `asset-mdl`, `engine-assets`, `engine-world`, `engine-render`, `engine-player`, `engine-input`, `engine-cvars`, `app`) are created empty-but-compiling in the same M0 pass so CI is green on the full graph from day one; implementations land per `docs/ROADMAP.md`.

## 11. Open questions / cross-document conflicts to resolve

| # | Question | Owner doc | Needed by |
|---|---|---|---|
| Q1 | Config file format: KeyValues vs. simple `key value` lines (`engine-cvars` §3)? | `PLAYER.md` decides; `asset-kv` reuse follows. | M0 |
| Q2 | Is `naga_oil` adopted, or plain WGSL strings? Affects `engine-render` deps (§5). | `RENDERER.md` | M2 |
| Q3 | `meshopt` crate identity/version and whether chunk optimization is in Phase 1 at all. | `WORLD.md` | M5 |
| Q4 | Project license for the repo (code only; assets never included). **Decided: MIT** (`license = "MIT"` in workspace manifest); third-party attributions in repo-root `NOTICE` (§3.3). | Closed — recorded in root `Cargo.toml` + `NOTICE` | Done (before first public push) |
| Q5 | Does `asset-mdl` need any animation-table parsing for static props (flexes/attachments ignored vs. error)? | `FORMATS.md` + `WORLD.md` | M5 |
| Q6 | Binary name/branding: placeholder `source-viewer` used here; avoid implying Valve endorsement in packaging. | Project owner | M8 |
| Q7 | egui dev-console: default-on dev feature or opt-in only? (Assumed opt-in, §5.) | `PLAYER.md` / `RENDERER.md` | M3 |

No inconsistencies were visible at planning time between the sibling docs' implied boundaries and this map beyond Q1–Q7: formats live in `asset-*`, CPU world in `engine-world`, GPU in `engine-render`, movement in `engine-player`, matching the module vocabulary (world/surface/face/leaf/cluster/chunk/prop/material/lightmap page/luxel) used in `WORLD.md` and `RENDERER.md`.
