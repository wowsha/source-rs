# Shader Fidelity Audit — source-rs vs noclip (HL2 look)

- **Date:** 2026-12-13. **Auditor:** shader-fidelity subagent (read-only; no crates edited).
- **Complaint under audit:** "right now it's just unlit stuff with shadows — make it look like noclip."
- **Ours:** `crates/engine-render/src/{shader,textured,sky,water}.wgsl`, `lib.rs` (uniforms/passes),
  `crates/engine-world/src/{geometry,lightmap,lighting}.rs`, `crates/app/src/main.rs` (material wiring, prop spawn),
  `crates/engine-core/src/scene.rs` (`MeshChunk` handoff), `crates/asset-vmt/src/lib.rs`, `crates/asset-mdl/src/lib.rs`.
- **Oracle (pinned):** `ref/noclip` @ `2cebac2a` (MIT, see `NOTICE`): `src/SourceEngine/Materials/*`,
  `UberShader.ts`, `LuminanceHistogram.ts`, `Main.ts` (render loop/tonemap), `BSPFile.ts`, `StaticDetailObject.ts`.
- **Tie-breaker:** Source SDK 2013 stdshaders in `ref/source-sdk-2013/src/materialsystem/stdshaders/` where noclip and we disagree.
  Authority order per `NOTICE`: shipped bytes > SDK 2013 > VDC wiki > noclip. Where noclip is itself suspect, marked `[VERIFY]`.
- **Reading guide:** Impact H/M/L = how much of the HL2 look it moves. Confidence = evidence strength for the *divergence* (not the fix).
  All byte values in §2/§5 were computed from the cited formulas (sRGB piecewise decode/encode, pow 2.2 where noclip uses it), toneScale = 1 unless stated.

## TL;DR verdict

1. **Props/sprites are literally fullbright when textured.** `build_chunk_buffers` (`engine-render/src/lib.rs:1782-1788`)
   forces vertex colour to white for every textured chunk, discarding the CPU tint for props and detail sprites.
   With `lm_enabled = 0` the shader then returns raw albedo (`textured.wgsl:152`). That is the "unlit stuff".
2. **The world curve is the 2004 DX9 gamma product, not noclip's HDR-linear pipeline.** Default `GammaSpace` + `lightmap_scale 2.0`
   + clamp saturates every luxel above L≈0.217 (linear) to full albedo — baked shading above that knee is erased.
   noclip prefers the HDR lighting lump, preserves L up to 6 (RGBM), multiplies in linear, and auto-exposes.
   Mid-grey probe (A=128, L=0.2): noclip byte **61**, ours **123**.
3. **Highest payoff per effort:** Wave 1 tint split (rows 2/16/17 in §1): stop forcing white, apply per-vertex
   directional ambient-cube tint to props (normals already exist in `ModelMesh`, `asset-mdl/src/lib.rs:95`, but are dropped),
   and fix `AmbientCube::directional` weights (`|n|/Σ|n|` today; SDK+noclip use `n²`). Small diff, kills the sticker look.
4. **noclip cannot be screenshot-compared automatically in any reliable way** (§4): manual one-time captures only.
   The repeatable oracle is the synthetic harness in §5 (extends the existing headless `Renderer::render_rgba` tests).

---

## 1. Feature-by-feature comparison

`Ours` cites are to files in this repo; `noclip` cites to `ref/noclip/src/SourceEngine/...` unless noted.
"None" means the stage does not exist in our renderer at all (no uniform field, no texture slot, or no pass).

| # | Feature | Ours | noclip | Source intent | Impact | Conf. |
|---|---|---|---|---|---|---|
| 1 | Lightmapped diffuse | `A_lin·clamp(L_lin·2)` (Linear) or gamma product (default GammaSpace), clamp [0,1] (`textured.wgsl:153-178`, `lib.rs:73,147`) | `A_lin · (RGBM-unpacked L, ≤6) · toneScale`, no clamp, HDR lump preferred (`Lightmap.ts:11,114-150`; `MaterialBase.ts:228`; `BSPFile.ts:1123-1131`) | DX9 era: gamma product `A_g·clamp(L_g·ob)` into non-sRGB FB. Anniversary/HDR: linear + tonemap (noclip model) | H | High |
| 2 | Overbright / scale | `lightmap_scale=2.0` applied in gamma space, then clamped (knee L=2^-2.2≈0.217) | No lightmap overbright; exposure via `toneMapScale` 0.5–2.0 auto (HDR only) | DX9: ×2 in lightmap texture stage. HDR: exposure | H | High |
| 3 | Luxel range preserved | Decode clamps to [0,1] → 8-bit page (`lightmap.rs:280-294` `decode_luxel`) | RGBM pack `saturate(c/6)`, unpack `rgb·a·6` (`Lightmap.ts:133-150`) | HDR luxels legitimately >1 (sun) | H | High |
| 4 | LDR vs HDR lump | Prefers LDR lump 8, HDR lump 53 fallback (`geometry.rs:1719-1720`) | Prefers HDR 53, LDR fallback; drives cubemap `.hdr`, ambient HDR, autoexp/bloom gates (`BSPFile.ts:1120-1141,1212,1529-1540`) | Ships both in v20; HDR is the anniversary look | H | High |
| 5 | Lightstyles | Style 0 only (`lightmap.rs:21-24,308`) | Σ all styles × live `styleIntensities`, re-packed on change (`Lightmap.ts:280-286`) | Flicker/switchable lights animate | M | High |
| 6 | Bumpped lightmap / $ssbump | None. No normals in vertex (`lib.rs:193-201`) | 4-slice lightmap: slice0 + 3 basis slices renormalised (`Lightmap.ts:177-216`; `Material_Generic.ts:734-774`) | Bump grooves self-shadow in bake | M | High |
| 7 | Final encode | Hardware piecewise sRGB via `Rgba8UnormSrgb` target (`lib.rs:175`) | Linear stored ×toneScale, post pass `pow(c,1/2.2)` + bloom + 3D-LUT correction (`MaterialBase.ts:271-276`; `Main.ts:1521-1533`) | noclip: pow 2.2. DX9: gamma in shader, linear FB | M | High |
| 8 | Base texture sampling | `Rgba8UnormSrgb`, **mip 0 only** (`upload_rgba8` 1 mip; sampler lod clamp 32) | Full VTF mip chain; float HDR variants where VTF is HDR (`MaterialParameters.ts:38-62`) | Mips kill distance shimmer | M | High |
| 9 | HDR (f32) textures | Clamped to 8-bit at decode (`engine-assets/src/lib.rs:351-375`) | Sampled float, graded by tonemap | HDR sky/water/cubemaps >1 | M | High |
| 10 | Vertex colour (`$vertexcolor/$vertexalpha`) | Always multiplied into albedo (`textured.wgsl:151`); no alpha channel in `MeshChunk` (`scene.rs:62-93`) | Only when VMT sets flags; `v_Color=1` otherwise; includes alpha, feeds alpha-test (`Material_Generic.ts:340-344,804`) | Opt-in per material | M | High |
| 11 | `$color · $color2 · $srgbtint · $alpha` modulation | **Absent.** `MaterialResolution` carries texture/αtest/translucent only (`app/main.rs:884-902`); no fields in `MeshChunk` | `calcModulationColor` = `$color·$color2·$srgbtint`, α=`$alpha`; post-lighting for VertexLit/Unlit; **not** applied to Lightmapped (`MaterialBase.ts:771-776`; `Material_Generic.ts:994-996,1365-1378`) | Tints/screens/animating colours | M | High |
| 12 | Detail textures | None (`$detail` parsed in `asset-vmt:290` but never wired) | `CalcDetail` 13 blend modes × `$detailblendfactor`, `$detailscale` UV transform; sRGB only for mode 1 (`Material_Generic.ts:416-479,1233-1235`) | High-frequency breakup on big walls | M | High |
| 13 | Bump normal perturb | None (no normals/tangents anywhere) | Tangent-space normal from `$bumpmap`(+`2`/`$bumpmask`), drives diffuse-bump slices + env/phong (`Material_Generic.ts:684-723`) | Surface relief | M | High |
| 14 | Envmap (`$envmap`) | None. No cubemap loader/sampler (`asset-vmt:302` accessor unused) | Reflection `CalcReflection`, graded contrast→saturation→fresnel→lightscale, added (`Material_Generic.ts:849-876`); `env_cubemap` → nearest cubemap to LightCache pos (`MaterialParameters.ts:43-60`; `WorldLight.ts:15-31`); stripped for LightmappedGeneric (`Material_Generic.ts:1248-1249`) | Glass/metal/water reflections | H | High |
| 15 | Phong + dynamic lights | None | Skin/Phong: top-4 world lights, half-Lambert diffuse, `pow(RoL,exp)·NoL·atten·fresnel` specular, masks/tints (`Material_Generic.ts:536-555,812-903,954-984`; `WorldLight.ts:304-373`) | Character/prop specular + flashlight | M | High |
| 16 | Leaf ambient on props | Per-prop **average** tint clamped [0.03,1] (`lighting.rs:342-355`), then **discarded when textured** (`lib.rs:1784-1788`); `directional()` exists but only tests call it | Per-instance LightCache cube sampled by normal² in vertex shader + ejected/dynamic lights folded in (`Material_Generic.ts:279-288,368-382`; `WorldLight.ts:283-358`) | Directional bounce (sky up, ground/bounce down) | H | High |
| 17 | Baked prop vertex lighting | Ignored (no `.vhv` read anywhere in crates) | Fetches `sp_hdr_<i>.vhv`/`sp_<i>.vhv` per static prop → StaticVertexLighting ×2 gamma-to-linear (`StaticDetailObject.ts:563-572`; `Material_Generic.ts:357-366`) | Props carry authored bake | H | High |
| 18 | Ambient cube weights | `|n_axis|/Σ|n|` (`lighting.rs:104-130`) | `n_axis²` (unit normal ⇒ Σ=1) (`Material_Generic.ts:281-287`) | SDK `common_vertexlitgeneric_dx9.h:54-63`: **n²** — ours diverges from both | M | High (SDK) |
| 19 | Detail sprites (prpd) | Static yaw-free quads along +X; nearest-luxel tint bucketed to 8 levels/ch (`geometry.rs:100-118,1171-1176`); tint then discarded when textured (row 16) | Per-frame SCREEN_ALIGNED_VERTICAL billboard, back-to-front sorted, vertex colour = baked per-sprite `lighting` (`StaticDetailObject.ts:200-213,260-351`) | Camera-facing tufts, baked tint | M | High |
| 20 | SpriteCard materials | Generic textured path only | Frame blend/max-lum, dual-sequence, additive premultiply `rgb·a²`, no fog in shader (`Material_SpriteCard.ts:68-148`) | Animated sprites/glows | M | High |
| 21 | Water | Lightmapped albedo sheet; geometric (derivative) normal; `fres=pow(1-NdV,3)` mix to fog colour; α∈[0.65,0.80] const band, texel α ignored (`water.wgsl:106-165`; flat twin `shader.wgsl:132-146`) | Normal-map scroll/flow; refract RT distorted + depth-based water fog; reflect RT or envmap cube; `fres=mix(pow5,1,0.2)`; `out=refract+reflect·fres` (`Material_Water.ts:248-360`) | Two-pass scene refract/reflect | H | High |
| 22 | Refract materials | Treated as tinted translucent textured (no refract pass) | Blurred framebuffer refract × tint texture, glass term `pow(nz,3)`, envmap add (`Material_Generic.ts`... `Material_Refract.ts:91-195`) | Distorting glass/forcefields | M | High |
| 23 | Sky 2D | Camera cube, dominant-axis faces, mip0 LDR 8-bit, all-6-or-nothing, no `$color` (`sky.wgsl:64-99`; `lib.rs:1230+`; `app/main.rs:1263-1284` LDR candidates first) | Per-face sky materials; HDR-compressed: manual bilinear, `rgb·a`, ×`$color`×**8**; else `$hdrbasetexture` (`Material_Sky.ts:52-118,189-205`) | HDR sky brightness matches fog colour | M | High |
| 24 | Sky 3D | Not extracted (`SkyDesc.chunks` empty, `geometry.rs:139-152`) | Separate skybox view from `sky_camera` matrix + its own fog, drawn with world (`Main.ts:1283-1308`) | Scaled distant geometry | M | High |
| 25 | Fog formula | `clamp((d-start)/range)·clamp(maxDensity)`, mixed in **gamma** space (`shader.wgsl:72-88`, duplicated ×3) | `min(saturate(invlerp),maxDensity)` then **squared**, mixed in linear; fog colour pre-converted `pow(c,2.2)` (`MaterialBase.ts:202-213,352-358`) | Source fog is linear-factor, squared to mimic clip-space HW fog | H | High |
| 26 | Fog placement / `$nofog` / additive | Every fragment incl. flat debug; sky exempt only by separate pipeline; additive mats fogged *to fog colour* (brightens) | `CalcFog` pre-output per material (`$nofog` define, `MaterialBase.ts:605-607`); additive ⇒ black fog params (`:802-808`) | Additive glow must fade to black with distance | M | High |
| 27 | Tonemap / exposure / bloom / colour-correction | None. `TonemapDesc`/`SunDesc` exist in `scene.rs:107-122` but are never populated or consumed; controllers presence-only (`geometry.rs:999-1021`) | `toneMapScale`× in every `OutputLinearColor`; histogram autoexp 0.5–2.0, bloom, LUT correction — all HDR-gated (`MaterialBase.ts:271-276,281-307`; `LuminanceHistogram.ts:723-773`; `Main.ts:1904-1929,2022-2026`) | HDR maps need exposure to separate sun/interior | H | High |
| 28 | Alpha test | `texel.a < ref` after base/base2 mix, before tint; default ref **0.5** (`textured.wgsl:147-149`; `app/main.rs:864`) | `t_Albedo.a < $alphatestreference` after vertex-colour multiply; param default **0.7** (`Material_Generic.ts:804-809,1169`) | Default differs noclip-vs-ours; SDK default `[VERIFY]` 0.5 vs 0.7 | M | Med |
| 29 | Translucent blend modes | One `SrcAlpha/OneMinusSrcAlpha` for everything (`lib.rs:651-662`); α = texel.a (no `$alpha`/vertex α) | Blend/Add/Glow per material + render-mode; α composed from albedo×base×modulation (`Material_Generic.ts:1401-1435`; `MaterialBase.ts:616-670`) | `$additive` glass/sprites wrong in ours | M | High |
| 30 | Pass order / sorting / cull | Single pass: opaque → sky → translucent+water by centroid dist² (`lib.rs:1814-1859`); `cull_mode=None` all pipelines; no scene copy | Graph: indirect (water/refract/reflect) → opaque → translucent (per-inst depth sort); CW front face, `$nocull` opt-out (`MaterialBase.ts:609-614`; `Main.ts:2013-2017`) | Translucent-in-refraction excluded; backfaces culled | M | High |

Computed probes (A = albedo byte, L = linear luxel; ours at default GammaSpace/scale 2.0 unless noted):

| Probe | noclip (HDR-linear) | Ours GammaSpace | Ours Linear | Reading |
|---|---|---|---|---|
| A128 L0.20 | **61** | 123 | 83 | Ours ≈2× display brightness — matches classic DX9 (123), not noclip |
| A128 L0.25 | 68 | **128** (plateau: L≥0.217 saturates) | 92 | Baked gradient above knee erased |
| A128 L0.50 | 93 | 128 | 128 | Sunlit faces pinned at texel value |
| A120 L2.00 | 163 | 120 (decode clamps L→1 first) | 120 | HDR range lost at decode (`lightmap.rs:284`) |
| A200 L0.01 | 24 | 45 | 28 | Linear mode is closest to noclip in shadows |
| Fog t=0.5, col 0.04, fogγ 0.6 | 94 | 106 | — | Squared factor + linear mix vs ours γ-mix |

---

## 2. Top 10 ranked inaccuracies (formula/fix + file to change; no code changed by this audit)

### #1 — Textured chunks forced white: prop/sprite tint discarded → fullbright props
- **Evidence:** `build_chunk_buffers` (`crates/engine-render/src/lib.rs:1782-1788`):
  `let color = if textured { [1,1,1] } else { chunk.color }`, replicated to every vertex (`lib.rs:1796+`).
  The comment at `lib.rs:1792-1794` ("Textured chunks store a white vertex colour") is true only because of this override —
  world chunks carry a hash debug colour (`geometry.rs:293,1990`) that *must* be ignored when textured, but the same
  `MeshChunk.color` field (`scene.rs:73`) is also the prop ambient tint (`app/main.rs:1654,1716`) and sprite luxel tint
  (`geometry.rs:1171`). One field, two semantics, renderer picks the wrong one for props/sprites.
- **Fix:** Split semantics in `engine-core/src/scene.rs`: keep `color` as flat/debug fallback; add per-vertex
  `tint: Vec<[f32;3]>` (parallel to `uv`/`lm_uv`/`blend`, empty = white) used by the textured/water paths.
  World/overlay chunks leave it empty; props/sprites fill it. `build_chunk_buffers` multiplies tint (not white) when textured.
- **Owner:** engine-core (field) → engine-world + app (producers) → engine-render (consume). See §6 Wave 1.

### #2 — GammaSpace + scale-2 clamp plateau erases baked shading (world)
- **Evidence:** `textured.wgsl:163-176` (duplicated in `water.wgsl:123-141`): `light_γ = clamp(pow(L,1/2.2)·2, 0, 1)`.
  Saturates at `L = 2^-2.2 ≈ 0.217`. Probe A128: L0.25→128 (full albedo), L0.5→128. Any luxel brighter than ~0.22 linear
  displays at authored texel brightness; sun patches, bounce gradients and style variation above the knee vanish.
  This mode faithfully reproduces the *believed DX9* product (`lib.rs:78-96` doc) — but the requested oracle is noclip,
  whose HDR path is linear with no clamp (probe: L0.2→61 vs ours 123).
- **Fix:** Make the HDR-linear formula the default and keep GammaSpace only as an A/B mode:
  `out_lin = A_lin · L_lin` (L from RGBM/float page, #3), exposure applied at output (#5).
  Remove the `[0,1]` clamp on the light term (keep a sanity clamp ≥0). Update the pinning test
  `lib.rs:4189-4243` which currently asserts the plateau (byte≈128 at L=0.5).
- **Owner:** engine-render (`textured.wgsl`, `water.wgsl`, `LightingMode`/`DEFAULT_*` in `lib.rs:73-147`).

### #3 — LDR lump preferred + luxel clamped to [0,1] at decode
- **Evidence:** `geometry.rs:1719-1720` prefers lump 8; `lightmap.rs:280-294` `decode_luxel` clamps each channel to 1.0
  and quantises to 8-bit. noclip prefers lump 53 (`BSPFile.ts:1123-1131`) and RGBM-packs with scale 6.0
  (`Lightmap.ts:11,133-150`), unpacking `rgb·a·6` (`MaterialBase.ts:228`) — luxels to 6.0 survive.
- **Fix:** Prefer lump 53 (fallback 8) in `geometry.rs` lighting selection; pack pages RGBM-style
  (fits existing `Rgba8Unorm` plumbing: rgb = c/6·saturate, a = max/6... mirror `packRGBM`) or move pages to
  `Rgba16Float` (`LightmapPage` in `scene.rs:53-57` is currently RGBA8 — RGBM avoids the scene-format change; float is cleaner).
  Shader unpack must match: either `lm.rgb·lm.a·6.0` (RGBM) or raw float. Flag `[VERIFY]` which lump-53 vs lump-8 the 20th-Anniversary
  build samples per map flag — shipped v20 maps carry both (`lightmap.rs:9-16` verified on bytes).
- **Owner:** engine-world (`geometry.rs`, `lightmap.rs`) + engine-render (page upload format + unpack).

### #4 — Props: average ambient instead of directional cube; no `.vhv`; no dynamic lights
- **Evidence:** `prop_tint` (`lighting.rs:342-355`) averages the cube, clamps to [0.03, 1.0], one value per prop
  (`app/main.rs:1654` computed once per instance, applied to all vertices). `AmbientCube::directional`
  (`lighting.rs:104-130`) is never called outside tests (grep: only `lighting.rs:559-621` test asserts) and uses
  `|n|/Σ|n|` weights vs SDK/noclip `n²` (`common_vertexlitgeneric_dx9.h:54-63`; `Material_Generic.ts:281-287`).
  MDL normals exist (`asset-mdl/src/lib.rs:95`) but spawn rotates positions only (`app/main.rs:1659-1663`).
  No `.vhv` fetch anywhere (noclip: `StaticDetailObject.ts:563-572`); no top-4 dynamic world lights
  (noclip `WorldLight.ts:304-343`, ejected lights folded into cube `:329-332`); no nearest-cubemap envmap.
- **Fix:** At spawn, per vertex: `tint_v = cube.directional(rot(n_v))` with n² weights (fix `directional` first),
  unclamped above (keep only a ≥0 floor; drop the 1.0 cap — bright faces >1 come back via #3/#5).
  Then layer `.vhv` static vertex lighting when present: `light_v = GammaToLinear(vhv·2.0)` replacing/augmenting cube
  per noclip's StaticVertexLighting path (`Material_Generic.ts:357-366`). World-light top-4 is Wave 3 (needs falloff code
  port from `WorldLight.ts:33-100`).
- **Owner:** engine-world (`lighting.rs` weights/`prop_tint` successor) + app (`spawn_static_props_with`, normal rotation).

### #5 — No tonemap/exposure: direct-to-sRGB with everything clamped ≤1
- **Evidence:** Single `Rgba8UnormSrgb` target, no exposure uniform (`Uniforms` in `lib.rs:217-230` has fog/scale/mode only);
  `TonemapDesc` never populated/consumed. noclip multiplies every output by `toneMapScale`
  (`Material_Generic.ts` `OutputLinearColor`, `MaterialBase.ts:271-276`), auto-exposes from a luminance histogram
  (HDR maps only, `Main.ts:2022-2026`), adds HDR bloom and a gamma-space 3D-LUT correction pass (`Main.ts:1521-1533,1904-1929`).
- **Fix (staged):** Wave 1/2: add `exposure: f32` to the shared uniform block, multiply in each fragment before fog-output
  (noclip order is lighting → fog → ×toneScale; fog colour is *not* scaled — match that order).
  Populate from `env_tonemap_controller` (autoExposureMin/Max/percentTarget/minAvgLum per `EntitySystem.ts:3688-3716`
  mapping; `TonemapDesc` fields already exist in `scene.rs:116-122`). Full histogram autoexp + bloom + LUT = Wave 3.
- **Owner:** engine-world (populate `scene.tonemap`) + engine-render (uniform + passes).

### #6 — Fog: linear×maxDensity gamma-mix vs min-cap squared-factor linear-mix; no `$nofog`
- **Evidence:** `apply_fog` ×3 copies (`shader.wgsl:72-88`, `textured.wgsl:109-125`, `water.wgsl:75-91`):
  `factor = clamp((d-start)/range)·clamp(maxDensity)`, then `pow(mix(pow(c,γ), fog_γ, f), 2.2)`.
  noclip (`MaterialBase.ts:202-213`): `f = min(saturate(invlerp(start,end,d)), maxDensity); f·=f; mix(c, fog_lin, f)`
  with `fog_lin = pow(fog_γ, 2.2)` uploaded once (`:352-358`). Probe t=0.5: noclip 94 vs ours 106; at t=0.25: 70 vs 82 —
  ours fogs too early (unsquared) and in the wrong space. No per-material `$nofog` (noclip `MaterialBase.ts:605-607`);
  additive materials must use black fog (`:802-808`), ours has no additive path at all (row 29).
- **Fix:** Replace all three copies with the noclip formula (dedupe into one shared snippet while touching them);
  convert fog colour to linear on CPU in `fog_uniforms` (`lib.rs:256-285`) instead of per-fragment pow round-trip.
  Add per-material fog-disable flag with the modulation work (#7). `[VERIFY]` Source's own fog is the SDK `fog_ps2x`
  linear factor — noclip's squaring is its HW-fog approximation; either is closer than current gamma-mix.
- **Owner:** engine-render (shaders + `fog_uniforms`).

### #7 — `$color/$color2/$srgbtint/$alpha` and `$vertexcolor` gating missing entirely
- **Evidence:** `wire_textures_with` (`app/main.rs:943-1096`) resolves only texture/texture2/alpha_test/translucent.
  `MeshChunk` (`scene.rs:62-93`) has no modulation field. Ours always multiplies vertex colour (`textured.wgsl:151`)
  even when `$vertexcolor` is absent (noclip: `v_Color=1` unless flag, `Material_Generic.ts:340-344,1380-1381`),
  and never applies `$color2` pulse tints. Application point also differs: noclip multiplies modulation **post-lighting**
  for VertexLit/Unlit (`:994-996`) and not at all for Lightmapped (`:1365-1378`); ours multiplies tint **pre-lightmap**
  inside `albedo`, so its effective exponent depends on `lighting_mode` (GammaSpace: `tint^(1/2.2)`).
- **Fix:** Add `modulation: [f32;4]` per material (wired in `app/main.rs` from `$color·$color2·$srgbtint`, α=`$alpha`),
  uploaded per-draw or baked into tint; apply post-lighting in textured path for non-lightmapped chunks, gated by
  shader kind from `asset-vmt` `shader_kind()` (`asset-vmt/src/lib.rs:235`). Gate vertex-colour multiply on
  `$vertexcolor/$vertexalpha`. `[VERIFY]` gamma handling: noclip Generic uploads modulation via `fillColor` (raw,
  `Material_Generic.ts:1662`) while SpriteCard uses `fillGammaColor` (`Material_SpriteCard.ts:240`) — SDK intent
  is gamma-authored `$color` values; pick pow-2.2 decode and note the noclip inconsistency.
- **Owner:** app (wire) + engine-core (field) + engine-render (apply point).

### #8 — Water is a tinted sheet: no refraction, no reflection scene, fake fresnel/alpha
- **Evidence:** `water.wgsl:144-165`: base = lightmapped albedo (clamped #2), normal = screen-derivative geometric
  (constant per triangle — flat quads get one fresnel for the whole plane), `mix(base, fog²·², pow(1-NdV,3))`,
  `α = mix(0.65, 0.80, fres)` ignoring texel α and every `$refract*/$reflect*/$normalmap/$scroll*` VMT key;
  no time uniform exists. noclip (`Material_Water.ts:248-360`): scrolling normal map perturbs both scene-UVs;
  refract sample from scene copy, fogged by `CalcFogAmountFromScreenPos` (depth-reconstructed height fog `:168-186`);
  reflect from planar reflection RT (expensive) or envmap cube (`reflectAmount<0`, `:321-324`);
  `fres = mix(pow(1-NoV,5), 1, 0.2)`; `out = refract + reflect·fres`.
- **Fix (staged):** Wave 2 cheap path: bind `$normalmap` scrolled by time, envmap-cube reflection (needs #3 cubemap work),
  `out = waterfog_colour·(1-fres) + reflect·fres` shape with noclip constants, α from `$waterblendfactor`/texel if set else per-material.
  Wave 3: scene-copy pass (colour+depth snapshot after opaque+sky, before translucent — `docs/RENDERER.md` §3 already designs this)
  + planar reflection view. Detection/heuristic routing (`geometry.rs:417-440`) stays.
- **Owner:** engine-render (new pass + `water.wgsl`) + engine-world/app (water VMT params into scene).

### #9 — No detail / bump / envmap / phong stage at all (no normals in the vertex format)
- **Evidence:** `Vertex` (`lib.rs:193-201`) has position/uv/colour/lm_uv/lm_enabled/alpha_test/blend — no normal, no tangent.
  `$detail/$bumpmap/$envmap/$phong` are parsed (`asset-vmt/src/lib.rs:280-332,634-646` tests) but dropped by wiring.
  noclip's Generic shader is one uber-shader with all of these as defines (`UberShader.ts` program cache, 15 sampler slots).
- **Fix:** Add normal (+tangent derived from texinfo axes for world; MDL normals for props) to the vertex layout and
  `MeshChunk`; wire detail (modes 0,8,1 first — MulDetail2/Multiply/RgbAdditive cover most HL2 walls, `Material_Generic.ts:424-435`),
  bump perturb for env/phong normals, envmap reflection grading (`:849-876`), phong only for VertexLitGeneric+$phong (Skin path).
  This is the largest wave; sequence after #1/#4 which reuse the same per-vertex plumbing.
- **Owner:** engine-core (layout) + engine-world (normals) + app (VMT params) + engine-render (shader stages). Wave 3.

### #10 — One blend mode for all translucents; alpha composition incomplete; alpha-test default divergent
- **Evidence:** `ALPHA_BLEND` (`lib.rs:651-662`) is the only translucent state; `$additive` materials (wired as
  `translucent=true`, `app/main.rs:1212`) get SrcAlpha blending instead of Add/Glow (`MaterialBase.ts:616-654`).
  Output α = texel.a only — no `$alpha`, no vertex α, no modulation α (noclip `Material_Generic.ts:1031-1033`).
  Alpha-test runs before vertex-colour multiply (noclip after, `:804-809`) with default ref 0.5 (ours, `app/main.rs:864`)
  vs noclip param default 0.7 (`Material_Generic.ts:1169`) `[VERIFY]` against SDK/shipped VMTs — most shipped VMTs specify it.
- **Fix:** Add blend-mode to the per-material wiring (`Blend/Add/Glow` from `$additive`/`$rendermode`), build the extra
  pipelines in `build_pipelines`, route in `draw_one_chunk`; compose α as `texel.a · modulation.a · (vertex.a if $vertexalpha)`;
  move alpha-test after tint multiply. Additive mats also get black fog (#6).
- **Owner:** app (wire blend kind) + engine-render (pipelines/routing). Wave 2/3.

Runner-ups (real, lower rank): no texture mips anywhere (distance shimmer, row 8); `cull_mode=None` everywhere
(`lib.rs:808` — interior faces/backfaces double-drawn, perf + halo risk); lightstyles ignored (flicker areas static, row 5);
3D skybox missing (row 24); sprites not billboarded (row 19); sky all-or-nothing faces + LDR-first candidates + no ×8 HDR scale (row 23);
`$mostlyopaque/$opaquetexture/$selfillum` translucency exemptions ignored (`asset-vmt:365-369` vs `MaterialBase.ts:582-599`).

---

## 3. The "unlit stuff" diagnosis (concrete chain)

The complaint is three separate bugs wearing one coat. In order of visual responsibility:

**Props (static + dynamic) — literally fullbright.** Chain: (a) spawn computes a leaf-ambient average tint
(`app/main.rs:1654` → `lighting.rs:342`); (b) `build_chunk_buffers` throws it away for every textured chunk
(white override, `lib.rs:1784-1788`); (c) prop chunks carry no lightmap (`lm_enabled=0`, `app/main.rs:1668-1669`),
so `textured.wgsl:152` returns `out = albedo` untouched. Result: a crate in a dark interior displays at authored
texel brightness — byte 128 grey texture reads 128, while the wall behind it is baked down to ~30 by its lightmap.
The prop pops like a sticker *because* the world has shadows and it doesn't. Even if (b) were fixed, (d) the tint is a
single per-prop average (no per-vertex normal term — `ModelMesh.normals` dropped at spawn), so sun-facing and
ground-facing sides share one fill value; (e) `.vhv` baked vertex lighting and top-4 dynamic lights never enter;
(f) `$color` modulation and envmap/phong specular (the things that make metal/glass read as lit) don't exist.
Fix path: #1 (stop discarding) + #4 (directional per-vertex, n² weights, unclamped) — then (e)/(f) in later waves.

**Detail sprites — same discard, plus wrong shape.** Sprite tint is sampled from the nearest luxel and bucket-quantised
(`geometry.rs:1137-1176`), stored in the same `chunk.color`, then white-overridden when textured (#1) — so grass tufts
render fullbright against lit terrain (the exact sparkle the 0.5-grey fallback at `geometry.rs:1043` was meant to avoid,
now moot). Quads are also yaw-locked along world +X (`geometry.rs:105-118`) instead of camera-billboarded per frame
(noclip rebuilds verts per frame, `StaticDetailObject.ts:286-332`), so half the tufts are edge-on/invisible from side views.

**Water — a lightmapped sheet, not a surface.** Our water shader tints the *albedo* by the (clamped, #2) lightmap and
fresnel-mixes toward the fog colour (`water.wgsl:163-164`). With a derivative normal on flat quads, fresnel is constant
per triangle; α is pinned to 0.65–0.80 regardless of material. There is no scene behind the surface (no refract copy),
nothing reflected (no cubemap/planar), and no moving normal detail (no normal map, no time). It reads as a semi-transparent
textured plane — brighter than the waterline shadow it should refract. Fix path: #8 staged.

**World contributes contrast, not the bug.** Baked lightmaps are present and shaded, but the GammaSpace plateau (#2)
flattens everything above L≈0.22 to full texel value, and LDR-preference + decode clamp (#3) cap sunlit faces —
interiors/exteriors compress toward the same display range, which makes the fullbright props above look even more alien.
Note the hash debug colour on world chunks (`geometry.rs:293`) is **not** a factor in the textured look — the white
override (#1) correctly discards it there; it only shows in `--no-textures` flat mode, as intended.

---

## 4. Battle-test procedure: rendering noclip locally for screenshot comparison

**Short answer: manual captures only. Automatic screenshot comparison is not viable** (reasons at the end).
What follows is the procedure that does work, with effort noted honestly.

### 4.1 Build/serve the pinned noclip (one-time, ~10–30 min first build)
Prereqs from `ref/noclip/README.md`: Node ≥22 (pnpm via corepack: `corepack enable`), Rust wasm target:
`rustup target add wasm32-unknown-unknown`, then in `ref/noclip`: `cd rust && cargo install cargo-run-bin && cargo bin --install`
(installs `wasm-bindgen-cli`/`wasm-opt` used by wireit). Then either:

- **Dev server (recommended):** `pnpm install && pnpm start` → rsbuild dev server (default port 3000 `[VERIFY]`),
  with the `/data` middleware serving `ref/noclip/data/` (`rsbuild.config.ts:67-75`). Open `http://localhost:3000`.
  Note: shipping `data/` contains only `Examples/` + `.gitkeep`, so the built-in Half-Life 2 scene's VPK fetches
  (`HalfLife2/hl2_textures`, … in `Scenes_FileDrops.ts:24-25`) will 404 without copied content — use file-drop (§4.2).
- **Static build:** `pnpm build`, then `npx http-server dist -p 8080` (or any static server). Caveat: the `/data`
  middleware is dev-only; built-in scenes expecting `/data/...` VPKs break the same way. File-drop still works.
- `npx http-server` on the raw repo root does **not** work: the entry is TypeScript (`src/main.ts`) needing the rsbuild bundle.

### 4.2 Load HL2 content (file drop)
noclip's viewer accepts drops on the page (`src/main.ts:432-442` `ondrop` → `traverseFileSystemDataTransfer`).
For a Source map: drag the `.bsp` (plus, when prompted by missing textures, the HL2 VPKs from your install:
`hl2/hl2_textures_dir.vpk`, `hl2/hl2_misc_dir.vpk`, …) onto the browser window. `createFileDropsScene`
(`Scenes_FileDrops.ts:30-65`) mounts the dropped pakfiles + the BSP's internal pakfile and builds the skybox from
worldspawn `skyname`. `[VERIFY]` exact drop set for your install layout (folder drop of the `hl2/` directory is the
commonly-working variant upstream). Choose the resulting scene from the "Dropped Files" group (`src/main.ts:460-462`).

### 4.3 Make the shot comparable (determinism checklist)
1. **Render Hacks panel** (`Main.ts:1751-1823`): disable **Auto-Exposure** (pins `toneMapScale=1.0`, `:1771-1772`),
   disable **Bloom** (HDR-only anyway), leave Fog on for fog shots / off for lighting-only shots, note Expensive Water state.
2. **Freeze time** (`.` key) so water/scrolls/lightstyles stop mid-frame between captures.
3. **Camera matching is manual.** noclip camera: WASD + mouse-look (README controls); no URL/deep-link camera params
   were found in the pinned tree `[VERIFY]`. Our side is exact: `--position X,Y,Z --angles PITCH,YAW --fov N --screenshot out.ppm`
   (`app/main.rs:97-112,1895-1937`). Procedure: pick the view in ours first (scriptable), then fly noclip's camera to
   approximate it by eye (noclip shows position readouts in its UI `[VERIFY]`), iterate 2–3 rounds. Savestate export
   (Numpad 3 per README) can preserve a matched noclip camera for re-shoots `[VERIFY]` format/re-import.
4. **Capture:** browser screenshot of the canvas (OS snipping / DevTools capture). Canvas-toDataURL reliability depends
   on the gfx backend's `preserveDrawingBuffer` `[VERIFY]` — OS-level capture always works.
5. **Compare:** convert our PPM (binary P6) to PNG (`ffmpeg -i out.ppm out.png`); overlay/diff in an image tool.
   Expect residual differences from autoexp-off vs our (future) exposure, shader compile timing (first-frame lightmap upload),
   and TAA/AA settings — judge by region averages (§5 probes), not pixel-exact diff.

### 4.4 Why not automated
- noclip needs **WebGPU** in Chrome/Edge; headless CI Chrome WebGPU support is unreliable (SwiftShader/ANGLE fallbacks
  either fail or take a different code path in `gfx/`). Even locally, Playwright would need: file-drop injection via
  synthetic `DataTransfer` with directory entries, keyboard-fly camera homing with no reset API, exposure-settle waits,
  and canvas readback — four flaky subsystems to save a 5-minute manual capture. **Verdict: manual one-time captures for
  calibration; §5 synthetic harness as the automated regression oracle.** Revisit only if noclip gains a headless/URL camera mode.

---

## 5. Acceptance harness (synthetic shader tests, no HL2 content, no browser)

Pattern: extend the existing headless tests in `crates/engine-render/src/lib.rs` (synthetic 1-quad `MeshChunk`,
`Renderer::render_rgba`, centre-pixel assert — see the GammaSpace pinning test at `lib.rs:4189-4243` and the
tint/white-override path it must grow alongside). Each test pins `lighting_mode`, scale/exposure = 1.0 where applicable,
fog off unless the test is about fog. Expected bytes below are the **noclip-formula targets** (computed §1 probes);
tolerance ±2 (±3 only where sRGB-piecewise vs pow-1/2.2 encode ambiguity remains `[VERIFY]` per test).

| ID | Setup (synthetic) | Expected centre pixel | Catches |
|---|---|---|---|
| T1 | Textured quad A=`(128,128,128,255)`, lightmap page constant L=0.20 linear, Linear/HDR mode, exposure 1 | **61** (±2) all channels | GammaSpace default regression (today: 123), clamp/scale drift |
| T2 | Same as T1, sweep L ∈ {0.20, 0.25, 0.50} | **61 → 68 → 93**, strictly increasing, none ≥120 | The 0.217 clamp plateau (#2); assert monotonic + L0.25 < 90 |
| T3 | A=120 grey, L=2.00 (HDR/RGBM page value) | **163** (±3) | Decode clamp to 1.0 (#3) — today yields 120 |
| T4 | A=200, L=0.01 | **24** (±2) | Shadow floor / double-gamma darkening; GammaLightmap today yields 105 |
| T5 | Untextured-lightmap prop quad pair: white texel, cube tint +X=(0.8,0,0), −X=(0,0,0.8); two quads facing +X / −X | +X quad ≈ **(231,0,0)**, −X quad ≈ **(0,0,231)** (±3); third quad in all-black leaf = **0** | White-override discard (#1: today all read 255 white), average-vs-directional (#4), 0.03 floor glow |
| T6 | A=51 (≈lin 0.033… use page/texel combo giving col_lin 0.04), fog γ=0.6 grey, dist at t=0.5 (midpoint start..end), maxDensity 1 | **94** (±2) | Fog formula/space/squaring (#6) — today 106 |
| T7 | Additive quad: texel (255,0,0, α=128) material `$additive`, over black clear, fog off | R=**255** (added, clamped), G=B=0 | Single-blend-mode bug (#10) — today SrcAlpha gives ≈128 |
| T8 | Alpha-test quad α=100/255 with ref 0.7; twin α=200/255, over magenta clear | First shows **magenta** (discarded), second shows texel colour | Alpha-test point/default (#10); ref default `[VERIFY]` 0.5 vs 0.7 — pin whichever §6 decides, test both sides of it |

Mechanics notes: (a) tests must skip gracefully when no GPU adapter exists, following the existing tests' pattern in
`lib.rs` (`[VERIFY]` current skip idiom before adding); (b) T3/T5-unclamped require the Wave-1/2 page/tint plumbing —
land them with their waves, marked `#[ignore]` with a reason until then rather than asserting today's wrong bytes;
(c) update the existing plateau assertion (`lib.rs:4231` "L=0.5 saturates → byte ≈128") in the same change as #2;
(d) a CPU-side mirror of the formulas (like `fog_factor` at `lib.rs:291-304`) makes T6's factor assertable without a GPU.

---

## 6. Implementation plan (3 waves, ownership, dependencies)

Ownership rule: one agent per crate per wave; `engine-core` scene-format changes land first and freeze the contract
before producers/consumers build on them. No wave touches another wave's files except through the frozen `scene.rs` fields.

### Wave 1 — Kill the "unlit" look (highest payoff per effort; do first)
| Task | Change | Owner | Depends |
|---|---|---|---|
| W1.1 | `scene.rs`: add `MeshChunk.tint: Vec<[f32;3]>` (empty = white), keep `color` as flat/debug only | engine-core | — (freeze first) |
| W1.2 | `build_chunk_buffers`: textured path uses per-vertex tint (fallback white), flat path keeps `color` | engine-render | W1.1 |
| W1.3 | Fix `AmbientCube::directional` weights to n² (`lighting.rs:104-130`); replace `prop_tint` average with per-vertex directional at spawn (rotate `ModelMesh.normals`, `app/main.rs:1579-1679`); drop the 1.0 cap, keep ≥0 floor | engine-world + app | W1.1 |
| W1.4 | Sprites: write luxel tint into `tint` (drop 8-level bucketing to per-sprite value; keep bucket only if draw-count demands) | engine-world | W1.1 |
| W1.5 | Default lighting → Linear (scale 1.0), remove `[0,1]` light clamp in `textured.wgsl`/`water.wgsl`; update pinning test | engine-render | — |
| W1.6 | Flip lump preference HDR-first (`geometry.rs` lighting selection) — bytes still clamped 8-bit this wave, noted | engine-world | — |
| W1.7 | Fog formula → noclip (min-cap, squared, linear mix; fog colour linearised in `fog_uniforms`) | engine-render | — |

Wave 1 alone: props/sprites stop being fullbright and gain sky/ground directionality; world shadows stop plateauing
at L>0.22 in Linear mode (still LDR-clamped, so sun faces stay capped — honest partial). Expected probe movement:
T1 123→83 (Linear/LDR), T2 plateau gone, T5 passes, T6 passes.

### Wave 2 — HDR pipeline + material modulation + cheap water
| Task | Change | Owner | Depends |
|---|---|---|---|
| W2.1 | RGBM-6 page packing (mirror `Lightmap.ts:133-150`) or `Rgba16Float` pages; shader unpack `rgb·a·6` | engine-world + engine-render | W1.1, #3 |
| W2.2 | `exposure` uniform (× after fog, before encode) + populate `scene.tonemap` from `env_tonemap_controller` | engine-render + engine-world | W1.5 |
| W2.3 | Modulation: `modulation [f32;4]` field + app wiring (`$color·$color2·$srgbtint`, `$alpha`, `$vertexcolor` gate), post-lighting apply for non-lightmapped | engine-core → app → engine-render | W1.1 |
| W2.4 | Blend kinds Add/Glow pipelines + α composition + alpha-test after tint | engine-render + app | W2.3 |
| W2.5 | Texture mips (generate chain at upload for base/sky textures) | engine-render | — |
| W2.6 | Water cheap path: `$normalmap` scroll + time uniform, envmap reflection (nearest cubemap per face — needs cubemap load, may slip to W3), noclip fresnel constants | engine-render + app | W2.1 (exposure), normals |

Wave 2 completes the noclip colour pipeline for opaque world+props: T1→61, T3→163, T4→24, T7 passes.

### Wave 3 — Full shader stages (largest; schedule after W1/W2 visuals are verified)
| Task | Change | Owner | Depends |
|---|---|---|---|
| W3.1 | Vertex normals/tangents (world texinfo axes, prop MDL normals already used by W1.3) | engine-core + engine-world | W1.1 |
| W3.2 | Detail textures (modes 0/8/1 first), bump perturb, envmap grading, phong (VertexLit+$phong skin path) | app + engine-render | W3.1, W2.3 |
| W3.3 | Lightstyles Σ + bumped-lightmap 4-slice pages (needs page-format work from W2.1) | engine-world + engine-render | W2.1 |
| W3.4 | Scene-copy pass + water planar reflect/refract; Refract material path | engine-render | W2.6 |
| W3.5 | Static-prop `.vhv` vertex lighting; top-4 dynamic world lights (port `WorldLight.ts:33-373` falloffs) | app + engine-world | W1.3 |
| W3.6 | Billboard detail sprites (per-frame vertex rewrite or camera-facing expansion in renderer) | engine-render + engine-world | W1.4 |
| W3.7 | Sky HDR-compressed decode (×8, manual bilinear) + per-face fallback (drop all-6-or-nothing); 3D skybox extraction | engine-assets/app + engine-world + engine-render | W2.1 |
| W3.8 | Auto-exposure histogram (HDR only) + bloom + colour-correction LUT post pass | engine-render | W2.2, HDR render target decision |

**Sequencing advice:** W1.1–W1.4 is the single highest-payoff bundle (props/sprites) — land it before anything else,
even before W1.5/W1.7, since it's self-contained and user-visible in the first screenshot. W2.1+W2.2 is the world-look
bundle (T1/T3). W3 items are independent of each other after their stated deps and can parallelise across owners.

---

## Appendix A. Formula reference (noclip oracle, condensed)

- Luxel decode: `lin = byte · 2^signed(exp) / 255` (`Lightmap.ts:114-119`); styles accumulate × intensity (`Lightmap.ts:280-286`).
- RGBM pack/unpack: `scale=1/6; c=saturate(c·scale); mul=ceil(max(c)·255)/255; store rgb/mul, a=mul`; sample `rgb·a·6` (`Lightmap.ts:11,133-150`; `MaterialBase.ts:228`).
- Ambient cube: `Σ n_axis² · cube[sign]`, n unit (`Material_Generic.ts:281-287`; SDK `common_vertexlitgeneric_dx9.h:54-63`).
- Static vertex light: `lin = pow(v·2.0, 2.2)` (`Material_Generic.ts:360-364`); no-light materials fullbright 1.0 (`:348-351`).
- Modulation (non-lightmapped, post-lighting): `col ·= ($color·$color2·$srgbtint)` linear-uploaded, α=`$alpha` (`MaterialBase.ts:546-549,771-776`; `Material_Generic.ts:994-996,1662`).
- Envmap grade order: tint/mask → lightscale mix → contrast `mix(c,c²,k)` → saturation luma mix → fresnel mix (`Material_Generic.ts:849-876`).
- Fog: `f=min(saturate(invlerp(start,end,d)),maxDensity); f²; mix(c, pow(fogγ,2.2), f)` (`MaterialBase.ts:202-213,352-358`).
- Output: `rgb · toneMapScale`, then post `pow(rgb,1/2.2)` (+bloom, +LUT) (`MaterialBase.ts:271-276`; `Main.ts:1521-1533`).
- Water fresnel: `mix(pow(1-NoV,5), 1, 0.2)`; `out = refract + reflect·fres` (`Material_Water.ts:256-258,353`).
- Sky HDR-compressed: bilinear manual taps `rgb·a`, ×`$color`×8 (`Material_Sky.ts:95-115,195-198`).

## Appendix B. Open `[VERIFY]` items for the implementing agents

1. `$alphatestreference` default: ours 0.5 (`app/main.rs:864`) vs noclip param 0.7 (`Material_Generic.ts:1169`) vs SDK helper default — check SDK `lightmappedgeneric_dx9_helper.cpp` and shipped VMT prevalence; pin T8 accordingly.
2. Which lump the Anniversary build samples (53 HDR preferred per noclip `preferHDR=true` hardcoded `BSPFile.ts:1123` — is that ever wrong per-map?) and whether cubemap `.hdr` suffixing (`BSPFile.ts:1212`) matches shipped files.
3. noclip modulation gamma inconsistency (Generic raw `fillColor` `:1662` vs SpriteCard `fillGammaColor` `:240`) vs SDK `$color` handling in `vertexlitgeneric_dx9_helper.cpp` — decide pow-2.2 decode, document deviation from noclip if chosen.
4. Sky `$hdrbasetexture` VTF format (float?) and whether sky VMTs set `$nofog` (`Material_Sky.ts:163` calls `setFogMode`).
5. Water shader output α when not flowmap (`Material_Water.ts:326-360` sets `.rgb` only) — what blend state/α does the graph use?
6. noclip burn-in: auto-exposure settling time constant (`LuminanceHistogram.ts:751-773`) if anyone re-attempts automated captures; rsbuild dev port; savestate export format for camera matching.
7. `detail/detailsprites` material shader kind in shipped HL2 (UnlitGeneric?) and whether its `$vertexcolor` gate is set — determines sprite tint application point in Wave 1.
