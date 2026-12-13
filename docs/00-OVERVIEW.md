# HL2 Viewer — Project Overview

**Status:** draft v0.1
**Owner:** orchestrator (planning session)
**Last updated:** 2026-12-13
**Scope:** What we are building, what we are not, and how the planning docs fit together.

---

## 1. One-paragraph pitch

A from-scratch reimplementation of the relevant parts of Source 1 in Rust + wgpu, whose
first deliverable is a **map viewer**: point it at a Half-Life 2 installation, give it a
map name, and you spawn inside that map and can walk around. World geometry, materials,
baked lighting, props, skybox, fog and water must read as *the same game* to someone who
has played HL2. Underneath, the code is modern, safe, and testable — parsers are pure
functions over byte slices, the renderer is an explicit frame graph, and nothing depends on
Valve's DLLs or toolchain.

---

## 2. Locked decisions

| # | Decision | Value | Locked |
|---|----------|-------|--------|
| D1 | v1 scope | Map viewer / free exploration. No gameplay sim. | 2026-12-13 |
| D2 | Content target | Half-Life 2 (20th Anniversary build), Source 1, BSP v19/20/21, VPK **v2** (v1 also supported) | 2026-12-13 |
| D3 | Later content | HL2 episodes, EP2, Lost Coast, Portal, CS:S — *after* all of HL2 works | 2026-12-13 |
| D4 | Fidelity | Visual + feel parity; clean internals; not bit-exact, not demo-compatible | 2026-12-13 |
| D5 | Platforms | Windows, Linux, macOS desktop (native). No web/wasm in v1. | 2026-12-13 |
| D6 | Language/stack | Rust, wgpu, winit, glam | 2026-12-13 |
| D7 | Shader approach | Transliterate Valve stdshader math into original WGSL where it pays off | 2026-12-13 |
| D8 | Planning artifact | Doc set under `docs\`, consumable by later coding agents | 2026-12-13 |
| D9 | License | MIT for all our code; third-party attributions in `NOTICE` | 2026-12-13 |
| D10 | Prior art | `magcius/noclip.website` (MIT) is an allowed reference; read + adapt, attribute | 2026-12-13 |
| D11 | Shader bar | "A player says *yep, that's HL2*" — close, not 1:1. Numeric diffs are diagnostics, not gates. | 2026-12-13 |
| D12 | Physics engine (post-v1) | **Rapier**, behind a trait so it can be swapped; Havok is legacy, Jolt is the fallback if Rapier stalls. | 2026-12-13 |
| D13 | UI (v1.5+) | Own **VGUI-like** retained widget system (panels, `.res` layouts, scheme), not a debug-only egui overlay. egui is allowed for dev tools only. | 2026-12-13 |
| D14 | Distribution | Eventual **public release**; repo ships no Valve assets, fonts, schemes or UI skins. | 2026-12-13 |
| D15 | Name | **`source-rs`** (binary + crates prefix stays `asset-*`/`engine-*`) | 2026-12-13 |
| D16 | Repo visibility | **Private until the human says release.** No public README/packaging push before that. | 2026-12-13 |
| D17 | Audio fidelity (post-v1) | "A little bit accurate": HL2-like mixing, attenuation and footsteps; not bit-exact DSP emulation. | 2026-12-13 |

### Content location

The user's own install:

```
D:\SteamLibrary\steamapps\common\Half-Life 2
├─ hl2\maps\*.bsp            loose BSP v20/21 (largest: d3_citadel_02.bsp ≈ 86 MB)
├─ hl2\*.vpk                 textures / sounds / misc (VPK v2, multi-chunk)
├─ hl2_complete\             combined 20th-anniversary app (later)
├─ platform\platform_misc_*.vpk
├─ episodic\, ep2\, lostcoast\, hl2mp\
└─ bin\vbspinfo.exe, vpk.exe, bsppack.exe, studiomdl.exe
```

Convention (enforced everywhere): the binary takes `--content <dir>` and/or reads
`HL2_DIR`. No Valve asset ever enters this repository, no CI job downloads or uploads game
content, and no test fixture is a real map file. Tests that need real content are
`#[ignore]`d and gated on the env var.

---

## 3. In scope for v1

- BSP v20/21: lumps, entities, brush faces, displacements, lightmaps, PVS, cubemap indices.
- VPK v2 (`_dir.vpk` tree, multi-chunk archives, preload bytes); v1 layout also parsed.
- VTF 7.x: DXT1/3/5, BGR888/BGRA8888, paletted, HDR variants; mip chains; cubemaps.
- VMT: KeyValues, shader-name dispatch, the parameter subset that defines the look.
- MDL/VVD/VTX: enough to draw `prop_static` meshes at their spawn transform.
- World build: geometry chunks, PVS + frustum culling, lightmap atlas, detail props,
  overlays, static/brush entities merged into the scene.
- Renderer: opaque lightmapped world, two-texture blends, detail textures, alpha-tested
  foliage, translucent glass, env-cubemap specular, phong approximation, water
  refraction/reflection, skybox (2D + static 3D), fog, Source's gamma/tonemap path.
- Player: HL2 movement constants, BSP clipnode collision, step-up, air-strafe quirk,
  duck, head bob, view punch stub, raw mouse input, `config.cfg` binds.
- Runtime: cvars, console commands, dev console overlay, `--map`/`--pose` CLI,
  free-fly noclip, spawn at `info_player_start`, pose save/restore for golden images.

## 4. Explicitly out of scope for v1

NPCs, weapons, viewmodel, animation playback, ragdolls, physics simulation
(`prop_physics` renders static), audio, UI/HUD, save games, networking, prediction,
scripts/VScript, particles/effects, sprites (except detail sprites if cheap), triggers,
ladders (revisit), move entities (doors render at spawn pose), `func_*` logic, VR,
texture streaming beyond a simple cache, level editing/compiling.

Documented as v1.1+ backlog, in priority order, in `ROADMAP.md`.

---

## 5. Definition of done for v1

Falsifiable, in priority order:

1. `hl2view --map d1_trainstation_01` loads in under 2 s from NVMe on a dev machine.
2. The spawn view at `info_player_start` is recognisably the same view as real HL2 —
   geometry, textures, lightmap mood, sky, fog all correct at the same FOV.
3. Golden-image harness: for a set of saved poses across ≥ 6 maps, our frame differs from
   a real-HL2 screenshot only within a stated perceptual threshold; divergences are
   catalogued per shader in `FORMATS`/`RENDERER` "known divergence" lists.
4. Walking feels like HL2: 320 u/s ground speed, ~54–58 u jump apex, 18 u step-up, air
   strafing gains speed, ducked eye height correct — measured against real HL2 traces.
5. 1080p60 on a mid-range 2020-era GPU in a heavy map (`d3_citadel_02`, `d2_coast_09`).
6. A clean map statistics dump (`bsp_stats`) for every HL2 map, including the 0-byte
   `d2_coast_02.bsp`, which must fail gracefully with a clear message.

Anything not covered by 1–6 is polish.

---

## 6. Doc map

| Doc | Owns | Read it when |
|-----|------|--------------|
| `00-OVERVIEW.md` | scope, decisions, vocabulary, done criteria | first |
| `FORMATS.md` | BSP/VPK/VTF/VMT/MDL byte layouts and parse order | writing any parser |
| `RENDERER.md` | wgpu frame graph, bind groups, pipelines, shader transliteration | touching GPU code |
| `WORLD.md` | load pipeline, chunks, PVS, props, detail props, collision data | touching scene build |
| `PLAYER.md` | movement constants, camera, input, cvars, console, timing | touching controller |
| `CRATE_MAP.md` | workspace layout, crate responsibilities, dependencies, tests | starting code |
| `ROADMAP.md` | milestones M0–M8, acceptance criteria, parallel tracks | planning work |
| `RISKS.md` | risk register, contingencies, early spikes, legal notes | before each milestone |

Docs are written for **coding agents with no conversation history**. Every claim that can
be checked carries either a verification method or an `[UNVERIFIED]` marker. No doc may be
"aspirational": if a decision is open, it says so.

---

## 7. Shared vocabulary

| Term | Meaning |
|------|---------|
| **world** | The BSP's static geometry and everything derived from it |
| **surface / face** | One BSP `dface_t`: a convex polygon with one texinfo |
| **material** | A resolved VMT: shader family + parameters + textures |
| **texture** | A decoded VTF mip chain |
| **lump** | A BSP section (entities, faces, lightmaps, …) |
| **leaf** | BSP spatial cell; owns vis data and ambient lighting |
| **cluster** | PVS unit; a leaf's visibility set (Source: visleaf) |
| **chunk** | Our unit of culling/draw batching (a group of faces) |
| **luxel** | One lightmap texel; 16×16 world units in Source |
| **lightmap page** | The atlas texture holding many faces' luxels |
| **prop** | An entity with a model (`prop_static`, `prop_dynamic`, …) |
| **pose** | A saved camera position/angle/fov + map + frame state, for golden images |

Conventions: Source units (1 u ≈ 0.0254 m), Z-up right-handed world, `f32` world space,
convert to Y-up only at the wgpu/glam boundary. Tick/timing policy is decided in
`PLAYER.md`. Coordinate flips are documented exactly once (in `WORLD.md`) and referenced
everywhere else.

---

## 8. Working conventions

- Valve Developer Community wiki (`developer.valvesoftware.com`) is the **first-line
  reference** for format/constant questions. The **shipped 20th-anniversary build is the
  final authority**; where they disagree, the bytes win and the discrepancy is recorded.
- Reference implementation for shading: Valve's public `source-sdk-2013`
  `materialsystem/stdshaders`. We read it; we do not vendor it. Our WGSL is original code
  implementing the same math, with a provenance comment naming the Source shader.
- Every parser is fuzzable and total: no panics on malformed input, no unbounded
  allocation driven by file-supplied counts.
- Every visual feature gets a golden-image pose and a "looks wrong if omitted" note.

---

## 9. References and prior art

All three sources below are **read**, never vendored. Our code is MIT (D9). Anything we
adapt gets a provenance comment and an entry in `NOTICE`.

### 9.1 noclip.website — MIT, closest prior art

`https://github.com/magcius/noclip.website` — a WebGL2 viewer of game levels, with a
mature Source 1 module. MIT license (Copyright 2018 Jasper St. Pierre). Its LICENSE NOTE
states some code was reverse-engineered rather than clean-room, and those
re-interpretations are released under the same MIT license.

Most relevant files (paths under `src/SourceEngine/`):

| File | Why it matters to us |
|------|----------------------|
| `BSPFile.ts` (~89 KB) | Lump parsing, face/displacement/vis reconstruction, lightmap layout |
| `VPK.ts` | VPK v1/v2 tree + multi-chunk archive resolution |
| `VTF.ts` | VTF header, formats, cubemaps, mip handling |
| `VMT.ts` | KeyValues + shader-parameter extraction |
| `Studio.ts` (~105 KB) | MDL/VVD/VTX mesh extraction, bones, LODs |
| `EntitySystem.ts` (~177 KB) | Entity classes, prop spawn, brush models, world setup |
| `StaticDetailObject.ts` | `detail.vbsp` detail-prop/sprite placement |
| `UberShader.ts` | Their single-shader-with-branches strategy (contrast with our permutation plan) |
| `Materials/Lightmap.ts` | Lightmap page assembly and luxel addressing |
| `Materials/Material_Generic.ts` (~77 KB) | LightmappedGeneric/VertexLitGeneric parameter handling |
| `Materials/Material_Water.ts` | Water refract/reflect/fog composition |
| `Materials/Material_Sky.ts` | Skybox rendering semantics |
| `Materials/Material_Refract.ts` | Refraction pass |
| `Materials/WorldLight.ts` | `dworldlight_t` handling |
| `LuminanceHistogram.ts` | Their auto-exposure/HDR normalization experiment |
| `Scenes_HalfLife2.ts` | Content root layout and BSP load entry point |
| `Main.ts` (~90 KB) | Overall scene/render loop wiring |

Caveats: TypeScript, WebGL2, targets several Source branches (CS:GO, Portal 2, L4D2) so
its struct handling is *broader* than HL2 but not always exact for BSP v20. Treat it as a
semantic cross-check, not an authority — `FORMATS.md` and the shipped bytes win. It has no
player movement/physics, so it is not useful for `PLAYER.md`.

### 9.2 Valve references

- **Source SDK 2013** (public, `ValveSoftware/source-sdk-2013`):
  `src/materialsystem/stdshaders/*` for the stdshader HLSL and shader dictionaries.
  Consult for shading math; do not copy source into this repo.
- **Valve Developer Community wiki** (`developer.valvesoftware.com`): first-line reference
  for formats (`BSP`, `VPK`, `VTF`, `VMT`, `MDL`), lightmaps, displacements, entities,
  cvars. Stale in places; shipped build is final authority.
- **Shipped content** (`HL2_DIR`): BSPs, VPKs, VMTs, VTFs — the ground truth for every
  ambiguity, including the 0-byte `d2_coast_02.bsp` edge case.

### 9.3 Attribution mechanics

- `NOTICE` lists: noclip.website (MIT, Jasper St. Pierre) + any crate or snippet we adapt.
- Per-file provenance comment when a file is derived from a reference:
  `// Derived from noclip.website <path> (MIT) — <what was adapted>.`
- Never copy a whole file. Reimplement against the reference; if a small algorithm is
  genuinely lifted, keep the comment and the NOTICE entry.

---

## 10. Decisions resolved at plan review (2026-12-13)

| # | Question | Answer | Consequence |
|---|---|---|---|
| Q1 | Repo bootstrap | **Yes** — `git init` done, docs committed as `e721807` | Future agents may commit; `.gitattributes` normalizes LF |
| Q2 | Reference checkouts | **Yes** — `ref/noclip`, `ref/source-sdk-2013`, gitignored | Pinned SHAs in `VERIFICATION.md` V6 / `NOTICE`; `xtask ref-fetch` recreates them |
| Q3 | Shader parity ambition | **"Close", not 1:1** (D11) | Gate is perceptual; numeric diff is logged, never blocking |
| Q4 | Physics later | **Rapier** behind a trait (D12) | `engine-physics` crate is post-v1; collision trait in `engine-world` stays engine-agnostic |
| Q5 | Audio later | Not yet decided; `kira` is the default candidate | Out of v1; no crate commitment |
| Q6 | UI ambition | **VGUI-like retained UI** (D13) | `engine-ui` crate + `.res`/scheme parsing post-v1; egui stays dev-only |
| Q7 | Distribution | **Public release eventually** (D14) | Content locator UX, no assets/fonts/schemes in repo, disclaimer in README |

### Remaining small questions (non-blocking)

None blocking. Name (`source-rs`), visibility (private until release) and audio fidelity
("a little bit accurate") are decided in D15–D17. Rename the repo/product only on a
deliberate rebrand, not per milestone.
