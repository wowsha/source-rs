# Risks — Source Engine Reimplementation (Rust + wgpu), Phase 1: HL2 Map Viewer

Status: draft v0.1
Owner: plan agent
Last updated: 2026-12-13
Scope: Risk register, top-5 contingencies, early spike experiments, and the legal/content-boundary rules for a parsers-only repository.

Sibling specifications: `docs/FORMATS.md`, `docs/RENDERER.md`, `docs/WORLD.md`, `docs/PLAYER.md`. Crate placement: `docs/CRATE_MAP.md`. Milestone plan and demo gates: `docs/ROADMAP.md`. Vocabulary: world, surface, face, leaf, cluster, chunk, prop, material, lightmap page, luxel.

## 1. How to use this register

| Rule | Detail |
|---|---|
| Review cadence | Re-score at every milestone gate (`ROADMAP.md` §6). A risk's likelihood/impact is re-rated with evidence from the last demo, not optimism. |
| Owner-track | `Formats` / `World` / `Renderer` / `Player` / `Tooling` / `PM` (program management). The owner-track runs the early-signal check at its milestone. |
| Scoring | Likelihood and Impact each L/M/H. H×H risks get a §3 contingency. Any risk hitting its early signal is escalated to the next milestone gate immediately. |
| Reference machine | Content at `D:\SteamLibrary\steamapps\common\Half-Life 2` (user's HL2 20th Anniversary install); reference map `d1_trainstation_01`. Sizes up to ~86 MB. |
| Residual risk | After mitigation, residual exposure is accepted explicitly at the gate; “mitigated” never means “deleted from the register”. |
| Authority order | When a format/constant fact is disputed: **shipped bytes > Source SDK 2013 > VDC wiki (developer.valvesoftware.com) > noclip.website**. VDC is the practical first stop; shipped-build probes (spikes, `xtask` dumps) settle disputes. Record the winning source + pinned SHA where a reference checkout was used. |

### 1.1 Scoring definitions

| Score | Likelihood (within Phase 1) | Impact (on Phase 1 goals) |
|---|---|---|
| L | Would surprise us; no early evidence | Cosmetic or single-screen issue; workaround in <0.5 day |
| M | Plausible; seen in similar Source/wgpu projects | Visible quality loss, milestone slip of days, or one platform degraded |
| H | Expected unless actively prevented; early signs already possible | “Not HL2” look, milestone blocked, legal exposure, or viewer unusable on a target platform |

Escalation rule: any risk whose early signal fires is re-scored at the *next* gate regardless of optimism, and H×H risks keep a §3-style contingency until two consecutive gates pass without signal.

## 2. Risk register

| ID | Risk | L | I | Early signal | Mitigation | Owner-track |
|---|---|---|---|---|---|---|
| R-01 | BSP version/lump drift between HL2 builds (20th Anniversary vs. older docs): lump sizes/orders differ from `FORMATS.md` expectations | M | H | M0 lump dump shows unknown lump ids, version ≠ expected, or element counts off by a stride | Dump the real lump table for ≥2 maps on day 1 (spike S1); parse by lump id + declared length, tolerate unknown lumps by skipping; version-gate with typed errors naming the version | Formats |
| R-02 | wgpu API churn breaks the renderer between pin bumps (pre-1.0, fast train) | H | M | `cargo update` diff shows breaking signature changes in device/bind-group/surface APIs | Pin exactly in `[workspace.dependencies]`; isolate all wgpu types in `engine-render` behind `Renderer`; upgrade deliberately once per milestone with golden re-run | Renderer |
| R-03 | Bindless/texture-array limits on Metal (macOS): texture-array sizes/page counts exceed Metal limits | H | M | macOS runs drop lightmap pages, cap array length below map needs, or shader compile rejects array indexing | Design the atlas fallback now: capped arrays + per-page textures; probe limits at M3 on real hardware; never assume discrete-GPU limits (see top-5 #3) | Renderer |
| R-04 | Shader permutation explosion: material flags × lightmap × fog × water × platform features multiply pipelines | M | M | Pipeline count in the hundreds; compile hitches on map load; binary size creep | Permute by material *class* only (LightmappedGeneric, Unlit, Water, Sky, Debug); push per-material variation into uniforms/textures; lazy pipeline compile with debug-material fallback | Renderer |
| R-05 | Lightmap seams / gamma mismatch → “close but not HL2” look (the core Phase 1 failure mode) | H | H | Golden diffs show grid seams, wrong interior brightness, or skin-tone-independent color cast vs. local reference shots | Early golden poses (M3) + per-pose iteration vs. user-captured local reference images; tune tone mapping as cvars with committed defaults; seam inspection pass at luxel-rect level (`WORLD.md`) | Renderer + World |
| R-06 | Displacement tessellation bugs: cracks at skirt edges, wrong normals, lightmap-rect mismatch on DispInfo grids | M | H | Visible holes/light leaks along displacement edges in M6 demo vista; black facets from flipped normals | Tessellate with shared edge vertices per `WORLD.md`; debug views (wireframe/normal/lightmap-rect tint) built in M2 so M6 bugs are diagnosable in minutes; timebox seam fixes (top-5 #1) | World |
| R-07 | PVS/perf failure on 86 MB maps: whole-map draw or naive culling misses 60 fps | M | H | Large-map fps <30 outside spawn cluster; chunk-build times in minutes; memory spikes during VTF decode | Frustum culling M1, PVS/cluster culling proven at M8 gate with drawn-vs-total face counts; parallel chunk build (`rayon`); texture memory budget from M2 | World + Renderer |
| R-08 | Float precision far from origin: Hammer-unit coordinates at map edges jitter/swim in f32 | M | M | Vertex wobble on distant geometry; overlay flicker growing with distance from origin | Keep world data in f32 Hammer units but render camera-relative (subtract camera origin in `RenderScene`/renderer, `ROADMAP.md` §3.3); verify with a far-corner golden pose at M8 | Renderer + World |
| R-09 | DXT/HDR decode errors: silent corruption (dark/garbled textures), HDR path misread as LDR | M | M | `vtf-dump` eyeball mismatch (S2); textures with wrong brightness that VMT changes cannot explain | Exact-pixel unit tests on hand-built DXT1/3/5 fixtures; HDR fixtures assert linear-float output per `FORMATS.md`; golden close-up poses catch regressions | Formats |
| R-10 | File-format unknowns discovered late (MDL tables, VMT flags, BSP entity keys, VPK precedence edge cases) | H | M | A map/prop/material hits an unhandled key/table during M5–M7 demos, weeks after formats “done” | Unknown-tolerant parsing everywhere (skip-by-offset, preserve unknown KV); B8 debug degradation; each milestone demo uses a *different* real map area to surface unknowns early (§4) | Formats |
| R-11 | Scope creep into gameplay (weapons, NPCs, physics objects, networking “while we're here”) | M | H | Milestone demos start needing systems Phase 1 excluded; effort estimates grow between gates | Phase 1 scope is fixed in this plan (viewer only); new gameplay items go to `ROADMAP.md` §7 backlog with no milestone impact; PM re-scores at each gate | PM |
| R-12 | Legal/IP: redistributing Valve assets (accidentally committing content, screenshots, or fixtures) | M | H | Any `.bsp/.vtf/.vpk/.mdl` or game screenshot appears in `git status`/CI artifacts | Parsers-only repo (§5): `HL2_DIR`/`--content` location, `.gitignore` asset patterns, synthetic fixtures only, no asset upload to CI; license decision before first public push | PM |
| R-13 | 0-byte/corrupt/truncated map handling: panics or UB on user files instead of clean errors | M | M | Fuzz-seed test or manual truncated-file test panics; copy of a half-downloaded map crashes the viewer | Checked arithmetic before every slice; typed errors (B3); fuzz targets for `asset-bsp`/`asset-vpk`/`asset-vtf` headers; explicit 0-byte tests from M0 | Formats |
| R-14 | Third-party crate abandonment/API break (wgpu-adjacent helpers, `naga_oil`, `meshopt`, `egui-wgpu`) | M | M | Release drought >12 months, breaking pre-1.0 churn, or maintainer notices | Minimize surface: optional crates behind features (`CRATE_MAP.md` §5); core deps are stable crates only; `cargo audit` + version pins; fallback = drop the feature, not the milestone | PM (all tracks) |
| R-15 | Solo-dev burnout / effort underestimation inflating the 54 agent-day plan (`ROADMAP.md` §2) | H | M | Milestone slips twice in a row; demo gates skipped “just this once”; estimate confidence drops at gate review | Vertical-slice ordering (every milestone demoable, V1) so a stop anywhere leaves a working viewer; ±50% estimate bands stated openly; cut order pre-agreed: M7 water fidelity → M6 detail density → M5 prop-lighting polish, never M0–M3 core | PM |
| R-16 | VPK mount precedence / override order misunderstood → wrong texture/map version loaded | M | M | A texture/map differs from real HL2 while parsing is provably correct; `_dir.vpk` vs loose-file precedence surprises | Encode precedence in one place (`asset-vpk` `VpkMount`); S1/S2 spikes resolve a path that exists in two packs and compare bytes-outcome vs. real HL2 behavior | Formats |
| R-17 | Lightmap page memory blow-up on large maps (pages × 1024² × 4 bytes, all resident) | M | M | GPU memory warnings on the 86 MB map; page count in the thousands in M3 logs | Page budget counted at world-build time; evict/resident policy in `engine-render`; M8 gate measures peak memory on the largest map before sign-off | Renderer |
| R-18 | Platform packaging friction (macOS signing/notarization, Linux GPU driver variance) eats M8 | M | L | M8 builds run on dev machines but fail clean-machine smoke tests | Package-smoke-test on a clean VM/user account at M8 start, not end; unsigned-dev-build path documented honestly; no app-store ambitions in Phase 1 | Tooling |
| R-19 | Input edge cases (pointer lock, Alt-Tab, multi-monitor, IME) wedge the viewer | L | M | Mouse-look lost after focus change in M1/M4 demos | `engine-input` owns capture state machine; manual Alt-Tab checklist in M1/M4 demo scripts | Player |
| R-20 | Determinism drift in goldens across GPUs/drivers (CI/dev machines disagree) | M | L | Same pose passes locally, fails elsewhere with small Δ everywhere | Percentile tolerance in `testkit::golden::compare` (not exact equality); goldens are dev-machine artifacts with recorded GPU/driver in pose metadata | Tooling |
| R-21 | Shader transliteration diverges subtly from the DX9 pipeline (gamma, precision, sampler state) — looks close but wrong, a shader-level R-05 | H | H | M2 spike / M3 goldens: structure correct, but Δ concentrated in shadowed or grazing-angle areas; single-face compare passes while the vista fails | Pose-based diff harness (`xtask shader-parity`) from the spike onward; per-shader divergence log classifying gamma/precision/sampler/omitted-path causes (`ROADMAP.md` §3.5); LightmappedGeneric first, one face before any vista claim; shipped build settles disputes | Renderer (shader parity) |
| R-22 | SDK license misstep: copying Valve HLSL/WGSL verbatim or vendoring Source SDK 2013 files into the repo/build | M | H | SDK filenames, HLSL identifiers, or verbatim blocks appear in `engine-render/shaders/` or elsewhere in git history | Reimplement stdshader math in original WGSL code; `shader_parity` provenance header per file (`CRATE_MAP.md` §3.2); SDK 2013 is read-only reference in gitignored `ref/`; no SDK files in repo, crates, or submodules; legal note §5.1 | PM + Renderer |
| R-23 | MIT-but-reverse-engineered code mixing: adapting noclip.website code without recording provenance, or pulling in code whose origin is unclear | M | M | Adapted logic in a commit with no provenance comment and no `NOTICE` diff; a snippet nobody can attribute | Provenance comment + `NOTICE` entry every time, same commit (`CRATE_MAP.md` §3.3); prefer reimplementation from observed behaviour; treat noclip as semantic reference rather than copy-paste source; unclear origin = do not use | PM (all tracks) |
| R-24 | Reference rot: noclip.website / Source SDK 2013 move, are rewritten, or disappear, breaking documented cross-checks | M | L | `ref-fetch` or a documented path (`src/SourceEngine/…`) no longer resolves; upstream file renamed/restructured | Cite pinned commit SHAs in docs/`NOTICE`/provenance comments; `ref/` checkouts are consumable offline once fetched; re-verify cross-check table at M8 and record the SHAs used per milestone | Tooling + PM |
| R-25 | Public-release legal/UX exposure (D14): users expect a playable HL2, or the project reads as Valve-affiliated; a stray asset/font/scheme ships | M | H | First public build requires a paid game nobody mentions; repo contains a Valve font, VGUI scheme, or screenshot; product name uses Valve trademarks | README disclaimer ("not affiliated with Valve; you must own Half-Life 2"), content locator as first-run step, asset/font/scheme `.gitignore` rules, neutral product name, no Valve icons/screenshots in marketing, license review before first public push | PM |
| R-26 | UI scope creep (D13): a VGUI-like retained UI grows into skin/layout fidelity work and eats engine milestones | M | M | Panel system starts consuming renderer/world time; `.res` compatibility edge cases multiply; "make it look exactly like HL2's menu" requests | UI is post-v1 (`ROADMAP.md` §7 row 5); v1 shell stays egui/dev-console; panel set capped (Frame, Panel, Button, Label, TextEntry, List); no Valve skins/fonts shipped; review at each gate | PM + Renderer |

## 3. Top-5 contingencies (“if this happens, do X”)

### #1 — R-06 Displacement tessellation cracks cannot be eliminated in M6 timebox

If M6 seam cracks persist past the timebox, then:
1. Freeze tessellation at the last crack-free subset (interior grids correct, edges skirted generously) and ship M6 with the documented seam limitation.
2. Add the failing edges as a `testkit` synthetic displacement fixture + golden pose so the bug is reproducible without content.
3. Reallocate remaining M6 effort to normals/lightmap correctness (visible everywhere) over edge perfection (visible at seams).
4. Record the skirt/edge strategy and the exact failing DispInfo cases in `WORLD.md` as known issues for post-v1.
5. Re-enter only via the post-v1 backlog; M7/M8 proceed — displacements must not block sky/fog/water or packaging.

### #2 — R-05 Lightmaps look “not HL2” despite correct luxel rects

If golden poses are structurally correct but luminance/color is off after tuning, then:
1. Stop tweaking blindly: capture the same pose in real HL2 locally (user-owned install) and diff histograms/channel means to quantify the error.
2. Isolate the pipeline stage: test with lightmaps off (M2 state) vs. on, gamma cvar swept in recorded steps, tonemap curves compared per `RENDERER.md`.
3. Check data assumptions first (luxel scale, page filtering, sRGB flags on pages) before changing the tonemap — data errors masquerade as curve errors.
4. If the curve truly differs, adopt the measured curve as cvar defaults and commit the *numbers* (not reference images) to the repo.
5. Accept a documented tolerance: goldens pass at the loosened percentile with a known-issue note, rather than blocking M4+ on aesthetics.

### #3 — R-03 Metal texture-array limits reject the lightmap/texture design on macOS

If macOS cannot host the planned arrays/bindless scheme, then:
1. Switch `engine-render` to the pre-designed fallback: capped texture arrays + overflow as individual 2D textures in a page pool.
2. Re-run M3 goldens on macOS hardware; accept at most a small perf delta, not a visual delta, from the fallback.
3. Cap resident lightmap pages (R-17 budget) so the pool stays bounded on the largest maps.
4. Document the per-platform limits and the chosen caps in `RENDERER.md`; Windows/Linux keep the array path behind the same material interface.
5. Remove any code path that assumed a single global bindless table — materials must resolve through the `MaterialRegistry` either way.

### #4 — R-02 wgpu breaking upgrade lands mid-milestone

If a required wgpu bump (driver bug, macOS fix) breaks renderer APIs mid-milestone, then:
1. Freeze features on the old pin and finish the milestone demo on the known-good version; note the debt in the gate checklist.
2. Timebox the upgrade to 2 agent-days: `Renderer` facade first, call sites second, shader (naga) third.
3. Re-run the full golden suite + frame-time record before merging the bump; a visual regression blocks the bump, not the milestone.
4. If the timebox blows, stay pinned and document the specific driver/platform bug being tolerated.
5. Never upgrade wgpu in the same commit as a feature that changes pixels — attribution of golden diffs must stay unambiguous.

### #5 — R-15 Effort underestimation / burnout stalls the plan

If two consecutive gates slip or demo quality drops, then:
1. Cut in the pre-agreed order (`ROADMAP.md` R-15 row): M7 water fidelity → M6 detail density → M5 prop-lighting polish. M0–M3 core is never cut.
2. Re-plan the remainder as a *smaller complete viewer* (textured, lit, walkable trainstation) and re-baseline the total openly.
3. Preserve the vertical-slice property: the last green demo becomes the shipped Phase 1 if stopping entirely.
4. Log the revised estimates and reasons in `ROADMAP.md`; silent slippage is the failure mode, not slippage itself.
5. Take the recovery time before resuming; a burned-out solo dev is the one risk no contingency code can fix.

### Additional contingencies — R-21 to R-24 (5 lines each)

**R-21 Shader transliteration close-but-wrong.** If the M3 parity criterion misses (>2% pixels Δ>16 on golden poses), then:
1. Classify every divergence cluster (gamma vs. precision vs. sampler vs. omitted DX9 path) in the per-shader divergence log before touching code.
2. Fix data-level causes first (sRGB flags, sampler LOD/anisotropy settings recorded in pose JSON) — most “transliteration” gaps are state, not math.
3. Re-run the *single-face* spike pose; if it passes alone but vistas fail, the gap is pipeline-level (tonemap/fog order), owned by R-05 tuning, not the shader.
4. Adopt/hybrid/reject decision recorded at the gate with the numbers; a documented reject is a successful outcome of a non-blocking workstream.
5. Never claim parity in docs beyond the poses/thresholds actually measured.

**R-22 SDK copying misstep.** If Valve/SDK-derived text is found in our tree, then:
1. Remove/replace the offending code immediately with an original reimplementation from observed behavior; purge from git history if ever pushed publicly.
2. Audit `engine-render/shaders/*` headers manually — every file must carry a valid `shader_parity` header (CRATE_MAP §3.2) naming its behavioral reference without containing SDK code.
3. Confirm `ref/source-sdk-2013` is present only as a gitignored, read-only checkout and is not a build input.
4. Add/extend the `NOTICE` entry documenting the reference's role (specification only) and the reimplementation.
5. Record the incident + fix in the §7 review log; treat recurrence as an H-impact gate blocker.

**R-23 Provenance mixing (noclip/MIT-RE).** If adapted code is found without attribution, then:
1. Halt merging that file until its provenance comment (`// Derived from noclip.website src/SourceEngine/X.ts (MIT) — …`) and `NOTICE` entry land in the same commit.
2. Verify the upstream license note at the pinned SHA actually covers that portion (MIT per its LICENSE NOTE for RE portions); if unclear, reimplement from behavior instead.
3. Prefer semantic reimplementation over paste: keep the *idea* (layout, order of operations), write original Rust/WGSL.
4. If origin cannot be established at all, delete the code — no orphan snippets survive.
5. Sweep `git log` for other unattributed adaptations at the next gate.

**R-24 Reference rot.** If an upstream reference moves or vanishes, then:
1. Fall back to the pinned SHA recorded in `NOTICE`/docs and the offline `ref/` checkout; do not chase a moving HEAD mid-milestone.
2. Update the cross-check table (`ROADMAP.md` §3.6) with old→new path mapping and the new SHA at the next gate.
3. Re-run any spike whose conclusion cited the moved file (S1/S2/S6) against shipped bytes — the final authority needs no upstream.
4. If the reference is gone entirely, mark its cross-checks `unavailable (SHA …)`; shipped-build probes replace them.
5. Never let a doc citation silently point at different code than the SHA it names.

## 4. Known unknowns to spike early (one-day experiments)

Run S1–S3 inside M0, S4 inside M2, S5 seeded in M1 and confirmed in M4. Each spike ends with a written result (numbers/dump) committed as text — never as game bytes.

| ID | Experiment (≤1 agent-day each) | Question it answers | Pass artifact |
|---|---|---|---|
| S1 | Dump the full lump table of `d1_trainstation_01.bsp` (+ one large map) via a throwaway reader/`xtask bsp-info` draft; diff against `docs/FORMATS.md` lump expectations. | R-01/R-10: does the 20th Anniversary build match documented BSP v20/21 lumps? Any drift in ids/strides/versions? | Lump dump text + discrepancy list filed against `FORMATS.md` before M1 meshing starts. |
| S2 | Decode one real VTF (and its VMT) to PNG via a minimal `asset-vtf` draft; eyeball against the in-game texture; also resolve the same path through two mounted VPKs and compare precedence behavior. | R-09/R-16: DXT path correct? VMT `$basetexture` semantics? Which pack wins? | PNG eyeball verdict (local only, not committed) + precedence rule confirmed in `asset-vpk` design. |
| S3 | Render one face (single surface) with a checkerboard/glow material through a minimal wgpu triangle pipeline; screenshot it. | Renderer end-to-end sanity (device, surface, shader compile) on the real dev machines incl. macOS if available — before M1 invests days. | Local screenshot + recorded adapter/driver/limits (feeds R-03 planning). |
| S4 | Decode one full lightmap page set for a tiny area; print luxel rects for its faces and verify page bounds/coverage on paper. | R-05/R-17: luxel packing assumptions from `WORLD.md` hold on real data? Page count/memory scale sane? | Rect-coverage check output + page-count extrapolation for the 86 MB map. |
| S5 | Measure real HL2 feel on this machine: jump apex height/time-to-apex, ground speed, step-up heights (stairs/curbs), via console/debug or manual ruler methods per `PLAYER.md`. | M4 constants: are `PLAYER.md` values right for the 20th Anniversary build, and by how much? | Numbers table committed as text; `PLAYER.md` constants confirmed or corrected before M4 tuning. |
| S6 | Shader-parity spike (1–2 agent-days, late M2): transliterate LightmappedGeneric math into original WGSL, render one wall face, compare same face/pose vs. locally captured HL2 (`cargo x shader-parity`). | R-21/R-22/R-05: how large is the DX9→wgpu divergence on the simplest real surface, and is it gamma, precision, sampler state, or omitted paths? | Diff report (mean abs error, % pixels Δ>16) + divergence log entries; adopt/hybrid/reject input for the M3 gate (`ROADMAP.md` §3.5). |

### 4.1 Spike runbook (method + failure action per spike)

| ID | Method sketch | If it fails / surprises |
|---|---|---|
| S1 | `xtask bsp-info` draft prints (version, lump id, offset, length, count) for trainstation + largest map; diff vs. `FORMATS.md` table; run the noclip `BSPFile.ts` cross-check only for disputed fields (authority: shipped bytes). | File a `FORMATS.md` discrepancy list before M1; parser keyed on lump id + declared length with unknown-lump skipping absorbs drift. |
| S2 | Resolve one `.vmt` by path through two mounted packs (which bytes win?); decode its `.vtf` to PNG; compare against in-game texture locally; cross-check `VTF.ts`/`VMT.ts` only for disputed decode order. | Fix precedence in `asset-vpk` once (R-16); DXT bugs get exact-pixel fixtures before any texture ships (R-09). |
| S3 | Minimal wgpu clear + one textured quad (or single BSP face) on each dev OS available; record adapter, limits (max texture array, bind groups), and a local screenshot. | Renderer design records Metal caps now (R-03 fallback) instead of discovering them at M3/M8 packaging. |
| S4 | For one small area, recompute lightmap page rects from BSP data; assert every face's luxels lie inside its page; extrapolate page count × bytes to the 86 MB map. | Luxel packing is a world/renderer contract bug — fix before M3 atlas work; memory extrapolation feeds R-17 budget. |
| S5 | Same-machine real-HL2 measurements (jump apex, ground speed, step heights) recorded as text with method notes; compare to `PLAYER.md` constants in a table. | Correct `PLAYER.md` before M4 coding; feel tuning then starts from measured values, not wiki values alone. |
| S6 | Port LightmappedGeneric in original WGSL (SDK read as spec; noclip `UberShader.ts`/`Lightmap.ts` cross-check for parameter meaning only); render one wall face at a fixed pose; `xtask shader-parity` diff vs. local HL2 capture. | Log divergences by class (gamma/precision/sampler/omitted); decide adopt/hybrid/reject for M3 — spike outcome never blocks M2 exit. |

## 5. Legal / content-boundary note

| Topic | Rule |
|---|---|
| Whose content | Half-Life 2 assets are Valve's. The user owns a licensed local install; this project reads it at runtime on the user's machine. Nothing about that license transfers redistribution rights. |
| What the repo contains | Parsers, renderer, world/player code, synthetic fixtures built from code, our own golden *renders*, and text dumps (lump tables, counts, measurements). **No** `.bsp`, `.vpk`, `.vtf`, `.vmt`, `.mdl`, or extracted derivatives thereof. |
| How content is located | `--content <path>` CLI flag first, else `HL2_DIR` environment variable, else documented Steam-library search defaults. Resolution lives in `app`/`xtask` only (B2, `CRATE_MAP.md` §6). |
| CI | No Valve assets in CI, ever. Integration tests (§9.2 of `CRATE_MAP.md`) skip cleanly without `HL2_DIR`; goldens were rendered on a dev machine from local content and contain our pixels only. |
| Reference images | Side-by-side real-HL2 screenshots are local QA aids only — never committed, never published with the repo. Golden *pose metadata* (camera + cvars + map name) is committable; source pixels are not. |
| Naming/branding | Placeholder binary name `source-viewer`; avoid Valve trademarks in packaging/artifacts implying endorsement (CRATE_MAP Q6). |
| Project license | **Our code is MIT licensed** (`license = "MIT"` in the workspace manifest; Q4 in `CRATE_MAP.md` closed). It covers our code only and grants no rights in Valve content. Third-party attributions live in the repo-root `NOTICE` file (§5.1). |
| Enforcement | `.gitignore` covers asset extensions, content dirs, and `ref/`; pre-push grep for asset extensions in the tree; milestone gate checklist includes “no Valve-owned bytes added” (`ROADMAP.md` §6). |

### 5.1 SDK and prior-art provenance rules (R-22, R-23, R-24)

| Topic | Rule |
|---|---|
| Our license | MIT for all code we write. `NOTICE` at repo root is the single attribution ledger for third-party works we adapt. |
| noclip.website (MIT) | `https://github.com/magcius/noclip.website`, Copyright 2018 Jasper St. Pierre, MIT; its LICENSE NOTE states reverse-engineered portions are also MIT. Its Source 1 module (`src/SourceEngine/`) may be read and adapted **with attribution**: per-file provenance comment (`// Derived from noclip.website src/SourceEngine/X.ts (MIT) — …`), a `NOTICE` entry (URL, copyright, license, pinned SHA), added in the same commit as the adaptation. |
| Working preference | Reimplement from observed behaviour; treat noclip as a semantic reference rather than a copy-paste source. Unclear origin ⇒ do not use the code at all. |
| Source SDK 2013 | Read-only behavioural specification (e.g. `materialsystem/stdshaders` for shader math). **Do not copy HLSL, do not vendor SDK files**, do not make the SDK a build input. WGSL transliterations are original code with a `shader_parity` header (`CRATE_MAP.md` §3.2). |
| Reference checkouts | Optional gitignored `ref/` holds `ref/noclip.website` + `ref/source-sdk-2013`, fetched read-only by `cargo x ref-fetch` at pinned SHAs, never built. Pinned SHAs are cited in `NOTICE`, provenance comments, and cross-check docs so upstream moves cannot silently change citations (R-24). |
| Authority order | shipped bytes > Source SDK 2013 > VDC wiki > noclip.website. A lower source never overrides a higher one; log the dispute and the winning evidence. |
| Enforcement | Review checks: provenance comment present ⇒ `NOTICE` diff present; grep for SDK/noclip file paths inside build inputs (`crates/**`, `Cargo.toml`) outside comments; `ref/` absent from `git ls-files`. |

## 6. Early-signal dashboard (checked at every milestone gate)

| Gate | Signals to check before sign-off |
|---|---|
| M0 | S1 lump dump matches `FORMATS.md` (R-01); S2 precedence/VTF eyeball done (R-09/R-16); 0-byte tests pass (R-13); `NOTICE` + `ref/` rules in place (R-23). |
| M1 | Recognizable geometry + fps at spawn (R-07 early); Alt-Tab/pointer-lock manual check (R-19); no `wgpu` types in world (boundary B1). |
| M2 | VTF eyeball matches (R-09); texture memory headroom noted (R-17); S6 spike report filed, divergences classified (R-21); shader headers all present (R-22). |
| M3 | Golden poses vs. localHL2 reference reviewed by a human (R-05); Metal limits probed or fallback active (R-03); parity criterion measured, waiver if missed (R-21); pipeline count sane (R-04). |
| M4 | Feel numbers vs. S5 measurements within tolerance; synthetic collision tests green; no tunnel/stick in spawn walk. |
| M5 | MDL unknowns encountered logged (R-10); prop fps within budget; provenances for any `Studio.ts`/`EntitySystem.ts` adaptation present (R-23). |
| M6 | Displacement seam inspection passed or limitation logged (R-06); detail props toggle clean; trainstation goldens unchanged. |
| M7 | Vista glance test vs. local reference (R-05/R-21); water cost bounded (no reflection spiral); overlay flicker bounded/list­ed. |
| M8 | Largest-map load/fps/memory measured (R-07/R-17); far-corner jitter pose checked (R-08); clean-machine packaging smoke test (R-18); pinned reference SHAs re-verified (R-24). |

## 7. Review log (template — append one row per gate)

| Date | Gate | Risks re-scored | Signals fired | Decisions / waivers | SHAs cited (noclip/SDK) |
|---|---|---|---|---|---|
| 2026-12-13 | Planning (v0.1) | All (initial) | None yet — spikes S1–S6 scheduled | Shader parity adopted as parallel non-blocking workstream (+2d, total 54); MIT license + `NOTICE` convention adopted | none yet (record at `ref-fetch`) |
| _next_ | _M0_ | _R-01, R-09, R-13, R-16, R-23_ | _S1/S2 outcomes_ | _parser tolerance decisions_ | _noclip SHA from first cross-check_ |

## 8. Residual risk posture at planning time

| Stance | Detail |
|---|---|
| Accepted knowingly | R-02 (manage by pinning/facade), R-15 (manage by vertical slices + cut order), R-20 (tolerant goldens). |
| Never accepted | R-12 (redistribution), crashes/UB on corrupt user files (R-13) — these block gates until fixed. |
| Watch list | R-03 until macOS hardware probe (S3), R-07/R-17 until the first large-map measurement (M5 at the latest), R-08 until the M8 far-corner pose, R-21 until the S6/M3 parity measurements. |
| Managed by convention | R-22/R-23 (provenance headers + `NOTICE`, same-commit rule), R-24 (pinned SHAs): cheap daily habits, gate-checked, never “solved once”. |
| Assumption log | Versions in `CRATE_MAP.md` §5 are `[UNVERIFIED]` planning estimates; MSRV/edition-2024 pin is confirmed at M0 against the installed toolchain. Effort bands are ±50% (`ROADMAP.md` §2). |
