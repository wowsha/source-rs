# Feature Gap — source-rs vs noclip (complete HL2 render inventory)

- **Date:** 2026-12-13 (evening tree; parallel agents landed M7b exposure/sun/water-refract during this audit —
  statuses below are against the *current* tree, not the `SHADER_FIDELITY.md` snapshot taken earlier today).
- **Companion:** `docs/SHADER_FIDELITY.md` has the shader-math depth (formulas, probes, top-10). This doc is the
  breadth inventory: everything noclip renders for Source that we do or don't, plus the parallel plan.
  Where a row says "see SHADER §2 #n", the formula/fix already lives there.
- **Oracle:** noclip pinned `2cebac2a` (`ref/noclip`) unless a row says SDK 2013. Rule of thumb: noclip for
  *rendered behaviour in the shipped games*, SDK for *movement/logic/anim math noclip approximates*.
- **Status:** DONE (at parity for HL2 v20 content) / PARTIAL (exists, visibly divergent) / MISSING (absent) /
  N-A (noclip doesn't do it either, or not an HL2-v20 concept). **Effort** in agent-days (0.5/1/2/3), MISSING/PARTIAL only.
  **Payoff** H/M/L = visible difference in a typical HL2 vista/chapter. `[VERIFY]` = evidence incomplete.

## 1. noclip Source feature inventory (file by file)

| File (lines) | Implements | HL2 relevance |
|---|---|---|
| `BSPFile.ts` (2191) | Lump parse (ENTITIES…LIGHTING_HDR 53, WORLDLIGHTS_HDR 54, LEAF_AMBIENT_* 51/52/55/56, CUBEMAPS 42, OVERLAYS 45, LEAFWATERDATA 36, GAME_LUMP 35); faces→meshes via prims/primindices; displacements; overlays+decals (`buildOverlay/buildDecal`); lightmap packer (HDR pref, all styles, RGBM, bump slices); leaf ambient cubes; worldlights; `BSPVisibility` PVS; leaf-water query | Core data path — everything |
| `Studio.ts` (2208) | MDL/VVD/VTX: bodyparts/submodels, **all LODs** distance-selected, skins, eyeballs (iris+glint data), bones, animation tracks (RLE/quat decode), attachments, include-models, `.vhv` hardware vertex data | Props, dynamic props, NPC-class models |
| `StaticDetailObject.ts` (618) | Game-lump `dprp` detail sprites (billboarded per-frame, baked per-sprite colour) + detail models; `sprp` static props (LightCache at lighting origin, `.vhv` fetch) | Grass tufts, all static props |
| `EntitySystem.ts` (4588) | 48 registered factories: worldspawn, sky_camera, movers (door/rotating/tracktrain/movelinear), logic_*/math_*, triggers, env_fog_controller, env_tonemap_controller, color_correction, lights (light/spot/glspot/environment), env_projectedtexture, point_camera, env_sprite/env_glow, env_steam, info_particle_system, infodecal, func_monitor, fog_volume, water_lod_control, point_template… Outputs/toggles drive doors, textures, fog, tonemap | What actually gets spawned/animated |
| `ParticleSystem.ts` (1992) | PCF particle files: continuous emitters, 11 initializers, 9 operators (fade/movement/radius/colour…), animated-sprite renderer, control points | Steam, smoke, fire, jets |
| `Sprite.ts` (87) | `env_sprite` billboards: vp_parallel orientation, Glow/WorldGlow distance alpha+scale | Lamp glows, muzzle/lens sprites |
| `Main.ts` (2091) | Render graph: main view + reflected-water view + shadow-map view; skybox 2D+3D views; indirect (refract/reflect/depth late-bindings); top-4 world lights + LightCache; flashlight/projected light w/ PCF shadow; bloom; colour-correction; luminance histogram auto-exposure; PVS gather | Pass structure we mirror in §4 waves |
| `Materials/Material_Generic.ts` (1680) | Uber-shader: Lightmapped/VertexLit/Unlit/WorldVertexTransition/Skin(Phong)/DecalModulate/Sprite — lightmap (+bump slices), detail (13 modes), bump/ssbump, envmap grading, phong specular, self-illum, vertex/static lighting, ambient cube, projected light, tree sway, seamless, blend-modulate | 90% of HL2 surfaces |
| `Materials/Lightmap.ts` (311) | Style accumulation × intensities, RGBM-6 pack, bump-slice renormalisation, per-face updater (repack on style change) | Animated baked light |
| `Materials/WorldLight.ts` (375) | LightCache: leaf cube interp., nearest cubemap, top-4 world lights by falloff×angle, ejected→cube fold | Prop/entity lighting |
| `Materials/Material_Water.ts` (581) | Normal scroll/flowmap, refract RT + depth water-fog, planar reflect RT *or* envmap cube, Schlick-5.5 fresnel w/ 0.2 floor | Water surfaces |
| `Materials/Material_Refract.ts` (319) | Blurred framebuffer refract (CLASSIC) + local-refract glass, tint texture, envmap add | `$refract` glass/effects |
| `Materials/Material_Sky.ts` (213) | `$hdrcompressedtexture` (manual bilinear, rgb·a, ×8·$color) else `$hdrbasetexture`; per-face materials | Skybox faces |
| `Materials/Material_SpriteCard.ts` (249) | Frame blend/max-lum, dual-sequence, additive premultiply — particle sprite cards | PCF sprites |
| `Materials/Material_SolidEnergy.ts` (321) | Flowmap energy (citadel core): flow bounds/noise, dual detail, camera fade | `d3_citadel_01` core, strider energy `[VERIFY]` |
| `Materials/Material_Eyes.ts` (124) | Iris UV from world pos, base×lighting + glint | NPC/character eyes (needs studio eyeballs) |
| `Materials/Material_Modulate.ts` (122) | DecalModulate: `mix(0.5, tex, α)` multiply-decal blend | Posters/grime decals |
| `Materials/Material_UnlitTwoTexture.ts` (120) | `tex1·tex2·modulation` unlit | Overlays/screens `[VERIFY]` HL2 usage |
| `Materials/MaterialBase.ts` (889) | Scene params (fog/tonemap), `CalcFog` (squared factor, linear), `OutputLinearColor` (×toneScale), blend-mode state machine, modulation colour, `$nofog` | Shared by all shaders |
| `Materials/MaterialParameters.ts` (966) | VMT param system: textures (sRGB/envmap/.hdr preference), colours, matrices, **material proxies** (animated `$color`/frames) | `$envmap="env_cubemap"` resolution etc. |
| `Materials/MaterialCache.ts` (318) | Material factory by shader root, VTF fetch (+`.hdr` envmap preference), late-binding RTs (`_rt_Camera/Refract/WaterRefraction/WaterReflection/Depth`), local cubemap bind | RT plumbing for water/refract |
| `UberShader.ts` (242) | Define-keyed program cache (15 sampler slots incl. cube+shadow) | noclip's permutation strategy (we use uniforms instead — fine) |
| `LuminanceHistogram.ts` (783) | GPU histogram auto-exposure (16 buckets^1.5, 2%-bright/60% target, rate-limited), HDR-gated | Exposure adaptation |
| `VTF.ts` (422) / `VMT.ts` (303) / `VPK.ts` (178) | Texture decode (all formats incl. float HDR, cubemaps, animated frames), KV parse, VPK mounts | Asset layer parity |
| `Scenes_HalfLife2.ts` (+Ep1/Ep2/DM/LostCoast) | Content roots `HalfLife2_2024/hl2/hl2_{textures,misc}` VPK mounts; chapter map list | Local-content equivalent: our `$HL2_DIR` + `engine-assets` mounts |
| `Scenes_FileDrops.ts` (65) | Drag-drop scene: kitchen-sink VPK mounts from dropped files + BSP pakfile | Custom maps w/ embedded pakfiles |
| `DMX.ts` (229) / `GMA.ts` (118) | DMX (Source Filmmaker/Portal2 data), Garry's Mod addon archives | **N-A for HL2** |
| `gfx/*` (not in SourceEngine/) | noclip's own WebGPU renderer abstraction | **N-A** — we have wgpu native |

## 2. Classification vs our engine

### 2a. DONE / N-A (parity for HL2 v20; no action)

| # | Capability | Status | Evidence (ours) |
|---|---|---|---|
| D1 | BSP static geometry (faces, brush models at spawn pose) | DONE | `engine-world/geometry.rs` build_scene; `asset-bsp` faces/edges/texinfo |
| D2 | Displacements + Paint-Alpha terrain blend → `$basetexture2` | DONE (v20) | `geometry.rs` disp grids + `blend`; lump63 multiblend is v21+ `[VERIFY]` noclip also lacks it |
| D3 | Lump-45 overlays | DONE | `geometry.rs` overlay projection/clipping |
| D4 | Leaf ambient cube data (HDR pref, inverse-square interp, v0 inline) | DONE | `engine-world/lighting.rs` (complete; application is P4) |
| D5 | WORLD_LIGHTS lump 15/54 parse (`world_lights()`, `DWorldLight`) | DONE (data + P6 dynamic use) | `asset-bsp/src/lib.rs`; `engine-world/lighting.rs` top-4 selection feeds prop chunks |
| D6 | Static-prop geometry spawn (`sprp`/`prps`, LOD0 meshes) | DONE | `app/main.rs:1579-1720`; `asset-mdl` LOD0/VTX replacements |
| D7 | VPK + loose-file mounts w/ precedence | DONE | `engine-assets` `MOUNT_ORDER` |
| D8 | Fixed exposure from `env_tonemap_controller` | DONE (M7b) | `geometry.rs:1163-1185` → `TonemapDesc` → renderer `exposure_for` (no adaptation = P22) |
| D9 | `env_sun` disc (SDK CSun semantics) | DONE (M7b) | `geometry.rs:1132-1162`; renderer sun pass after sky |
| D10 | 2D sky cube (LDR + HDR faces) | DONE (P20) | `sky.wgsl` dominant-axis; `engine-assets/sky.rs` HDR-compressed decode + per-face fallback |
| D11 | Water refraction copy (scene colour+depth after opaque) | DONE (base, M7b) | `water.wgsl` group-2 copy; full fidelity is P18 |
| D12 | Viewmodel (hands/weapon) | **N-A vs noclip** | noclip SourceEngine has no viewmodel code (grep: 0 hits) — parity excludes it |
| D13 | NPC characters | **N-A vs noclip** `[VERIFY]` | noclip registers no `npc_*` factories (0 hits); studio instances serve props/detail models only |
| D14 | DMX / GMA / non-HL2 games | N-A | Out of HL2 scope |

### 2b. MISSING / PARTIAL — the gap list (40 items)

Effort = agent-days. Owner = crate that must change (main). Oracle = better reference for the fix.

| # | Item | Status | Effort | Payoff | Owner | Oracle | Notes / blocker |
|---|---|---|---|---|---|---|---|
| P1 | Lightmap data path: HDR lump preferred, **all styles** × intensities, RGBM/float range ≤6 | DONE (runtime lightstyles) | 1 | H | engine-world+render+app | noclip `Lightmap.ts`, `BSPFile.ts:1120` | HDR-preferred RGBM pages + all style blocks; 64-slot `LightStyleState` (default patterns, `light*` entity overrides, 10 Hz), `LightmapStyleAnimator` repacks changed faces with padding, renderer in-place page re-upload on `lightmap_revision` (no cache rebuild); probes + `d1_eli_01` style-1 content evidence |
| P2 | Default diffuse curve: GammaSpace+scale2 clamp plateau (L≥0.217→full albedo) | PARTIAL | 1 | H | engine-render | noclip HDR-linear | Switch default, drop clamp; update pinning test `lib.rs:4504` (SHADER §2 #2) |
| P3 | Tint semantics: textured chunks forced white, prop/sprite tint discarded | PARTIAL (bug) | 0.5 | H | engine-core+render | — (own design) | Root cause of "unlit" props; needs `MeshChunk.tint` split (SHADER §2 #1) |
| P4 | Prop lighting application: per-vertex **directional** ambient cube (n² weights) | PARTIAL | 1 | H | engine-world+app | noclip `WorldLight.ts`; SDK `common_vertexlitgeneric_dx9.h:54` | `directional()` exists uncalled + wrong weights; MDL normals dropped at spawn |
| P5 | `.vhv` baked static-prop vertex lighting | MISSING | 1 | M | app | noclip `StaticDetailObject.ts:563` | `sp_hdr_<i>.vhv` per prop; loader + `GammaToLinear(v·2)` |
| P6 | Dynamic world lights (top-4 by falloff×angle) for props | DONE (cached top-4) | 1 | M | engine-world+render | noclip `WorldLight.ts:33-100,304` | Per-prop top-4 `dynamic_lights` from lump 54/15 with falloff×luma ordering, `InAmbientCube` skip when leaf ambient exists, radius/type filtering and point/spot/directional shader diffuse+specular; unit + GPU probes, 245-1215 prop chunks cached on surveyed maps. Residual: static cache (no world-light style animation / overflow ambient-cube fold), surface lights are omni points, no visibility raycast for sky lights |
| P7 | Fog: squared factor + linear mix + `$nofog` + additive-black | PARTIAL | 0.5 | H | engine-render | noclip `MaterialBase.ts:202` | 3 duplicated `apply_fog`s; probes in SHADER §1 |
| P8 | Modulation `$color·$color2·$srgbtint`, `$alpha`, `$vertexcolor` gate | MISSING | 1 | M | app+engine-core | noclip `MaterialBase.ts:771` | Post-lighting apply for non-lightmapped only `[VERIFY]` gamma (§SHADER B3) |
| P9 | Detail textures + blend modes (13) | DONE (W10) | 1 | M | app+engine-render | noclip `Material_Generic.ts:416` | `$detail`/`$detailscale`/`$detailblendfactor`/`$detailtint`/`$detailblendmode` wired; modes 0–9/12 in `textured.wgsl` (`detail_mode`), unit + GPU probes |
| P10 | Bump normals + bumped-lightmap 4-slice / $ssbump | PARTIAL (W10) | 2 | M | engine-world+render | noclip; SDK for ssbump math | `$bumpmap`/`$normalmap`/`$ssbump` wired with derivative tangent frames; perturbed normals drive sun/envmap/phong and a lightmap diffuse modulation (no 4-slice lightmap slices yet) |
| P11 | Cubemap lump 42 parse + per-face/nearest selection | MISSING | 1 | H | asset-bsp | noclip `BSPFile.ts:1210` | Zero cubemap code today (grep: 0); `.hdr` suffix when HDR |
| P12 | Envmap sampling, masks, contrast/saturation/fresnel grading | DONE (W3, W10 bump perturbation) | 1 | H | engine-render | noclip `Material_Generic.ts:849` | `EnvmapParams` + `material_fx.rs`; bump normals perturb reflection direction |
| P13 | Phong specular + half-Lambert wrapped diffuse | MISSING | 1 | M | engine-render | SDK `phong_ps20b` + noclip `WorldLightCalcSpecular` | Needs normals (P10-lite for props already in MDL) |
| P14 | Self-illum (+mask/fresnel variants) | DONE (W10) | 0.5 | M | engine-render | noclip `:998` | `$selfillum`/`$selfillummask`/`$selfillumtint`/`$selfillumfresnel` mixed over diffuse post-lighting |
| P15 | Specialty shaders: Modulate, UnlitTwoTexture, SolidEnergy | PARTIAL (W10) | 1 | M | engine-render | noclip (3 files) | Modulate routed to decal-modulate pipeline; UnlitTwoTexture and SolidEnergy unlit/self-illum paths wired |
| P16 | Eyes material (iris+glint) | MISSING | 0.5 | L | engine-render+asset-mdl | noclip `Material_Eyes.ts` | Pointless until characters exist (D13 N-A) — do last |
| P17 | SpriteCard (frame-blend particle sprites) | DONE (W4, W10 env_sprite frames) | 1 | M | engine-render | noclip `Material_SpriteCard.ts` | `particles.wgsl` + `Sheet`; env_sprite `.spr`/animated-VTF atlas frames + framerate/blend |
| P18 | Water full: `$normalmap` scroll/flow, height-based water fog, env/planar reflect, cheap-water LOD | DONE (HL2 core) | 2 | H | engine-render | noclip `Material_Water.ts` | VMT-driven normals/scroll/flow (two-phase DUDV blend + `$scale` UV alignment), refract/fog/cheap LOD, HDR mirrored-camera planar reflection target for eligible above-water parsed chunks with sky/envmap/SSR fallback; probes cover planar opaque reflection vs sky fallback and flowmap/normal scroll. Residual: planar prepass excludes 3D sky/dynamic models, flowmap lerp exponent fixed 1.0 |
| P19 | Refract materials (blurred framebuffer, local-refract glass) | DONE (W10) | 1 | M | engine-render | noclip `Material_Refract.ts` | `refract.wgsl` samples/blur-distorts the scene copy with `$refracttint`, tint texture, envmap add and local-refract warp |
| P20 | Sky HDR: `$hdrcompressedtexture` decode (rgb·a, ×8·$color), per-face fallback | DONE | 1 | M | app+engine-assets | noclip `Material_Sky.ts:52` | HDR material candidates preferred per face with LDR fallback; `$hdrcompressedtexture` decoded to linear `rgb*a*8*$color` f32 mips uploaded `Rgba16Float` (plus `$hdrbasetexture`/tinted LDR), sky shader gain removed, missing faces bind black; decode unit + GPU probe, shipped maps report 6/6 HDR-compressed faces |
| P21 | 3D skybox (`sky_camera` scaled view + sky fog) | DONE (geometry/props + render) | 2 | H | engine-world+render+app | noclip `Main.ts:1283`; SDK `Render3DSkybox` | `sky_camera` areaportal leaf area extraction into `SkyDesc.chunks` (brush entities + model-0 faces) with scaled view/depth; app routes sky-area static props/`prop_dynamic`/detail models (translated by -sky_camera origin, no collision/culling, LOD0) into the 3D sky pass; content `d2_coast_01` extracts chunks + 4 sky props, `d1_canals_06` 38; residual: 3D-sky materials use the existing textured/flat subset |
| P22 | Auto-exposure adaptation (luminance histogram) | DONE (v1) | 2 | M | engine-render | noclip `LuminanceHistogram.ts`; SDK tonemap | GPU compute histogram (64×64 HDR samples, 256 log2 buckets) + adaptive controller over `TonemapDesc` (`percent_target`/log-lum band/`rate`); fixed exposure remains deterministic for headless screenshots/tests, live window enables adaptation; runtime `Tonemap` events wired |
| P23 | Bloom (HDR-gated downsample/blur/add) | DONE (v1) | 1 | L | engine-render | noclip `Main.ts:1904` | Linear-HDR threshold (1.0 + 0.5 knee), quarter-res downsample + separable Gaussian blur + display-space add; `bloom_scale` on `TonemapDesc` (HL2 default 1.0) |
| P24 | Colour-correction 3D LUT (`color_correction` entity) | DONE (v1) | 1 | M | engine-assets+render | noclip `SourceColorCorrection` | Source 32³ RGB888 `.raw` decoder + 3D `Rgba8Unorm` post LUT with weighted identity fallback; static entities + runtime events wired; shipped HL2 survey has 0 entities/LUTs, synthetic tests pin format/application |
| P25 | MDL skins + full `$cdmaterials` search | PARTIAL | 1 | M | asset-mdl+app | noclip `Studio.ts` | Today: first `$cdmaterials` dir only, no skin-family remap |
| P26 | MDL LOD distance selection | MISSING | 0.5 | L | asset-mdl+app | noclip `StudioModelLODInstance` | LOD0 always; mostly perf/aliasing |
| P27 | Bones/animation/eyeballs/attachments (dynamic props) | MISSING | 3 | M | asset-mdl+render | SDK anim system; noclip `Studio.ts` | Identity-root assumption (`asset-mdl:67-76`); gate for any animated content |
| P28 | Detail-prop **models** (`prpd` type=model) | MISSING | 1 | M | app+engine-world | noclip `StaticDetailObject.ts:246` | Counted/skipped today (`detail_model_skipped` stat) |
| P29 | Detail sprites: billboard + baked per-sprite tint | PARTIAL | 1 | M | engine-world+render | noclip `StaticDetailObject.ts:260` | Yaw-locked quads today; tint discarded (P3) |
| P30 | Brush movers + logic outputs (doors, rotating, tracktrain) | MISSING | 2 | M | engine-world+app | SDK `func_*` + noclip `EntitySystem.ts` | Spawn-pose only today; needs time-stepped transforms + output eval |
| P31 | `env_sprite`/`env_glow` billboards | MISSING | 1 | M | app+engine-render | noclip `Sprite.ts` | Lamp glows are everywhere in HL2 interiors |
| P32 | Particle systems (PCF: emitters/initializers/operators) | MISSING | 3 | H | app+engine-render | noclip `ParticleSystem.ts` (1992 ln) | Blocker: renderer is static-scene-cached; needs dynamic buffers + per-frame sim |
| P33 | Dynamic lights for props, flashlight, projected-light shadow maps | PARTIAL (P6 props landed) | 2 | M | engine-world+render | noclip `ProjectedLightRenderer`/`Flashlight` | Top-4 point/spot/sky world lights now shade props and phong specular; flashlight and `env_projected_texture` gobo/shadow-map path remain unimplemented |
| P34 | `point_camera` + `func_monitor` screen textures | MISSING | 2 | L | engine-render+app | noclip `EntitySystem.ts:point_camera` | Eli lab monitors etc.; needs per-camera RT renders |
| P35 | Animated VMT frames, material proxies, `env_texturetoggle` | PARTIAL (W10) | 1 | M | engine-assets+app | noclip `MaterialParameters.ts` proxies | Multi-frame VTF decode + sprite atlas + VMT `AnimatedTexture`/proxy parsing & frame-index helper; static world textures still upload frame 0 |
| P36 | Tree sway (`$treesway`) | DONE (W10) | 0.5 | L | engine-render | noclip `Material_Generic.ts:1388` param block | `$treesway` flag drives bounded vertex wind sway using the existing time uniform |
| P37 | Texture mip chains + HDR float preservation | DONE (W10) | 1 | M | engine-assets+render | noclip `VTF.ts` | Full VTF mips decoded (`texture_data_with_mips_from_vtf`), lean LDR upload + CPU mip generation, HDR f32 chain in `TextureData::mips` uploaded as linear `Rgba16Float`; trilinear/aniso sampler |
| P38 | VIS/PVS culling from lump 4 | MISSING | 1 | L | engine-world+render | noclip `BSPVisibility` | Perf only — image identical; do when frame time demands |
| P39 | Leaf-water data, underwater fog, `fog_volume` switching | DONE | 1 | M | engine-world+render+app | noclip `findLeafWaterForPoint`; SDK fog volumes | Lump 36 parse + leaf AABB volumes, `fog_volume` brush AABB/target controller resolution, per-frame `effective_fog` (fog volume then underwater override; Water VMT fog with blue-green fallback incl. synthetic surface-material retargeting), leaf-water reflection plane, `--no-fog` clears volumes; `d1_canals_06` 335 underwater volumes (279 VMT-fogged); shipped maps have no `fog_volume` entities so that path is synthetic+GPU tested |
| P40 | Decals: `infodecal` entities + DecalModulate blend | DONE (W10) | 1 | M | engine-world+render | noclip `buildDecal`, `Material_Modulate.ts` | `infodecal` projection + `DecalModulate`/`Modulate` multiplicative pass, `$decalscale` and alpha-cutout edge cases |

**Tally:** statuses are living and updated as waves land; DONE rows carry residual limitations in their notes. See `docs/STATUS.md` §6 for the latest visuals-wave evidence.
Effort sum ≈ 48 agent-days (critical path much shorter via parallelism, §4).

## 3. "As good as noclip" — definition of done (player-visible, priority order)

A knowledgeable player stopping at each vista should find nothing obviously absent. In order:

1. **Props sit in the light** — crates/barrels/cars shaded directionally, none fullbright. *Test:* `d1_trainstation_01` spawn vista (`poses/station_spawn.pose`).
2. **Sun/interior separation** — exterior HDR-bright, interior falls off, no plateau at texel value. *Test:* `d2_coast_01` spawn → `poses/coast_bridge.pose`, `coast_cliff.pose`.
3. **Distance melts into fog colour** at the right rate. *Test:* `d1_canals_01` long sightline, `d2_coast_01` citadel vista.
4. **Water shows the scene behind it** with moving ripple + sky reflection. *Test:* `d1_canals_01` canal level, `d1_canals_06`.
5. **3D skybox citadel/mountains** at correct scale behind the 2D sky. *Test:* `d2_coast_01`, `d1_trainstation_01` rooftop glance `[VERIFY]` exact vista.
6. **Metal/glass reflect their cubemap** (oil drums, windows). *Test:* `d1_trainstation_01` yard, `d1_eli_02` lab `[VERIFY]`.
7. **Steam/fire/smoke move.** *Test:* `d1_trainstation_01` vents, `d2_coast_01` burning wreck `[VERIFY]`.
8. **Lamp glows halo** in interiors. *Test:* `d1_trainstation_01` concourse, `d1_eli_01`.
9. **Screens/signs animate and self-illuminate.** *Test:* `d1_eli_02` monitors, `d1_town_01` signage `[VERIFY]`.
10. **Walls break up at close range** (detail texture). *Test:* canals wall close-up pose (new).
11. **Decals/grime/posters** stick to walls. *Test:* `d1_trainstation_01` posters, Ravenholm scorch `[VERIFY]`.
12. **Broken light flickers** (lightstyles). *Test:* `d1_town_01` flickering interior.
13. **Doors/trains move when triggered.** *Test:* `d1_trainstation_02` train `[VERIFY]`, canals locks.
14. **Citadel energy core flows.** *Test:* `d3_citadel_01` core room (SolidEnergy).
Explicitly **not** required for noclip parity: viewmodel (D12), NPC characters (D13), dynamic shadows everywhere (P33 is flashlight-only scope, matching noclip).

## 4. Parallel implementation waves (no two agents sharing a file within a wave)

Interface rule: `engine-core/src/scene.rs` contract changes land in the first lane of Wave 1 and freeze;
all later waves extend it only via new fields owned by the lane that needs them (announced in the wave plan).
Within a wave, lanes own disjoint files; cross-lane dependencies are interface-first, never file-sharing.

### Wave 1 — Unlit killers (highest payoff per day; ~4 agent-days)
| Lane | Files owned | Items | Acceptance |
|---|---|---|---|
| 1A (hour 0, freezes contract) | `engine-core/src/scene.rs` | P3 field split: add `MeshChunk.tint` (per-vertex, empty=white) + placeholder `modulation`/`blend_kind` fields for W2 | `cargo check` all crates green with producers defaulting empty |
| 1B | `engine-render/src/lib.rs` + `*.wgsl` | P3 consume (no white override), P2 Linear default + declamp, P7 fog formula | SHADER harness T1/T2/T5/T6 (tests in §5) |
| 1C | `engine-world/src/{lighting,geometry,lightmap}.rs` | P4 n² weights + directional tint API, P1 HDR-lump preference (still 8-bit) | `lighting` unit tests: diagonal normal = n² blend; spawn tint ≠ average on synthetic cube leaf |
| 1D | `crates/app/src/main.rs` | P4 spawn per-vertex tint (rotate MDL normals), P29 sprite tint into `tint` | Screenshot: station_spawn props no longer fullbright (golden pose diff vs pre-W1 baseline recorded, not necessarily PASS) |

Why first: kills the literal complaint (P3+P4), fixes global tone (P2+P7) for ~0.5–1d each. **Highest visual payoff/day of all waves.**

### Wave 2 — HDR colour pipeline + material parameters (~5d)
| Lane | Files owned | Items | Acceptance |
|---|---|---|---|
| 2A | `engine-world/src/lightmap.rs` | P1 complete: RGBM pack (or float pages via W1A-announced field) | CPU test: luxel 2.0 round-trips ≥1.9 after pack/unpack |
| 2B | `engine-render/src/lib.rs` + `*.wgsl` | P1 shader unpack, P37 mip-chain upload | T3 probe = 163±3; distant-wall shimmer gone in coast pose |
| 2C | `crates/app/src/main.rs` | P8 modulation wiring from VMT, P35 frame-index plumbing (data side) | Synthetic VMT `$color2` tint visible in headless render |
| 2D | `engine-assets/src/lib.rs` (+announce `scene.rs` TextureData change first) | P37 HDR float preservation | Unit: f32 VTF texel 2.0 survives to upload value 2.0 |

### Wave 3 — Shader stages + cubemaps + sky (~8d)
| Lane | Files owned | Items | Acceptance |
|---|---|---|---|
| 3A | `asset-bsp/src/lib.rs` | P11 cubemap lump + face indices | Census: cubemap count matches noclip BSPFile on trainstation/coast |
| 3B | `engine-world/src/geometry.rs` | P10 world normals emission, P28 detail-prop models, P29 billboard verts, P21 sky extraction (data half) | Stats counters: `detail_model_skipped`→0 on coast; sky chunk tri-count >0 |
| 3C | `engine-render/src/lib.rs` + `*.wgsl` | P9 detail, P10 bump stage, P12 envmap grade, P13 phong, P14 self-illum, P20 sky HDR, P15 specialty shaders | Synthetic probes: detail-mode byte, envmap reflect byte (§5); coast sky matches fog colour |
| 3D | `crates/app/src/main.rs` | P31 env_sprite/glow spawn, P35 proxy evaluation, P5 `.vhv` load (consumer half) | Glow sprite visible in trainstation interior headless shot |

### Wave 4 — Systems: particles, post, movers, dynamics (~11d)
| Lane | Files owned | Items | Acceptance |
|---|---|---|---|
| 4A | `engine-render/src/lib.rs` + new `particles`/`post` modules | P17 SpriteCard feed, P32 particle renderer, P22 auto-exposure, P23 bloom, P24 LUT, P33 projected shadow, P21 sky render transform | Steam column in trainstation pose at fixed time seed (§5a caveat); exposure settles ±10% of noclip manual reference |
| 4B | `asset-mdl/src/lib.rs` | P25 skins, P26 LOD select, P27 bones/anim/eyeballs/attachments | Dynamic-prop test model poses correctly; LOD switch at distance in census |
| 4C | `engine-world/src/geometry.rs` + `crates/app/src/main.rs` (sequential, one agent) | P30 movers+logic, P34 point_camera data, P39 leaf-water/fog volumes, P40 infodecal spawn | Door in trainstation test pose opens on trigger input `[VERIFY]` trigger entity; underwater pose fogs blue-green |
| 4D | `engine-assets/src/lib.rs` | P34 camera RT plumbing support, P20/P24 asset decode completion | Monitor texture non-black in eli_02 headless shot |

Sequencing notes: Wave 4A is the long pole (dynamic buffers break the static-cache assumption — design the
per-frame particle buffer as an *addition* to `SceneCache`, not a rewrite). P38 (PVS) slots into any wave's
engine-world lane when profiling demands; P16 (eyes) only after P27 makes characters possible at all (D13 says noclip parity doesn't need it).

## 5. Testing strategy to converge

Current assets: `crates/testkit` (`pose.rs` 6-field pose format, `golden.rs` compare: threshold 8 default in tests,
xtask defaults θ=16/pct≤2%/mean≤4.0), 3 poses in `poses/` (station/coast_bridge/coast_cliff), xtask `golden record/compare`.

### 5a. Golden poses — expand coverage per system (poses/ + xtask)
Existing 3 poses cover spawn/coast vistas. Add (each ~15 min to author once camera is findable in fly mode):
| Pose | Map | Exercises |
|---|---|---|
| `canals_water` | d1_canals_01 | P18 water, P7 fog, P12 reflections |
| `eli_lab` | d1_eli_02 | P14 self-illum, P34 monitors, P35 animated frames, P31 glows |
| `town_flicker` | d1_town_01 | P1 lightstyles (needs time seed — see caveat) |
| `citadel_core` | d3_citadel_01 | P15 SolidEnergy, P21 sky3d, P22 exposure range |
| `station_yard` | d1_trainstation_01 | P12 cubemaps on drums, P31 glows, P40 decals |
| `coast_sky3d` | d2_coast_01 (high vista) | P21, P20, P9 detail on cliffs |
| `town_detail` | d1_town_01 close wall | P9 detail modes, P10 bump |
Caveat (blocker for time-based poses): `PoseFile` has no time field and the app's water/particle time is wall-clock —
extend the pose format with optional `time <secs>` (testkit owner) and seed `water_time`/sim clocks from it in
screenshot mode, or time-dependent items (flicker, particles, sway, animated frames) can only be judged manually.
Golden workflow stays: `xtask golden record --pose …` prints the app command; `golden compare` checks PPMs.
Record baselines *before* each wave, then require mean_abs strictly improves per affected pose (not absolute PASS —
noclip-matching is the target, self-consistency is the regression gate).

### 5b. Synthetic expectation tests (from noclip formulas; no content needed)
Extend `docs/SHADER_FIDELITY.md` §5 T1–T8 (lightmap curve, plateau, HDR range, shadow floor, prop directional,
fog, additive, alpha-test) — those eight are the Wave-1/2 gate. Add per later wave, same headless pattern:
envmap probe (constant cubemap → known reflect byte), detail-mode probe (mode 8 multiply byte),
`.vhv` decode unit test, cubemap nearest-selection unit test (synthetic BSP cubemap lump),
skin-remap unit test (asset-mdl, synthetic VTX/MDL), LOD-select unit test (distance thresholds).
CPU mirrors (like existing `fog_factor`) keep formula tests GPU-free where possible.

### 5c. Manual noclip screenshot procedure (calibration, not regression)
Full procedure in `SHADER_FIDELITY.md` §4. Condensed: build once (`corepack enable; pnpm install; rustup target add
wasm32-unknown-unknown; cd rust && cargo install cargo-run-bin && cargo bin --install; pnpm start` in `ref/noclip/`),
drag-drop the `.bsp` + HL2 VPKs onto the page, disable Auto-Exposure/Bloom in Render Hacks, freeze time (`.`),
fly camera to match a `poses/*.pose` by eye (our `--position/--angles` are exact; noclip's are manual `[VERIFY]`
savestate export), OS-screenshot, diff against our PPM→PNG conversion. Automation verdict stands: **not automatable
reliably** (WebGPU headless + drop injection + camera homing); use for one-time calibration per wave, §5a/5b for regression.

### 5d. Visual status checklist per wave (definition-of-done gate)
| Wave | Gate poses must improve | Manual noclip check |
|---|---|---|
| W1 | station_spawn (props lit), coast_bridge (tone) | Prop brightness vs wall shadow matches noclip free-fly |
| W2 | coast_cliff (HDR sun), canals_water (exposure) | Exterior/interior separation at toneScale-locked settings |
| W3 | canals_water, eli_lab, coast_sky3d, station_yard | Cubemap drums, sky citadel scale, screen glow |
| W4 | citadel_core, town_flicker, station steam (new pose) | Moving steam/doors/flicker present; exposure settles |

## 6. Cross-reference: these waves supersede SHADER_FIDELITY §6

`SHADER_FIDELITY.md` §6 proposed 3 waves scoped to colour-math only. The waves in §4 above are the superseding
plan (same Wave-1 core, extended with the breadth items). Mapping for agents holding the older doc:

| SHADER_FIDELITY §6 | Here | Delta |
|---|---|---|
| Wave 1 (tint, Linear default, HDR-pref, fog) | §4 Wave 1 (lanes 1A–1D) | Identical core; lane 1A (`scene.rs` freeze) made explicit so 1B/1C/1D never share files |
| Wave 2 (RGBM, exposure, modulation, blends, water-cheap) | §4 Wave 2 + Wave 3 lane 3C (P18 completion) | Exposure-fixed already landed (D8) → Wave 2 drops it; blend kinds fold into 2C; water completion split to W3/W4 |
| Wave 3 (detail/bump/env/phong, water copies, sky3d, styles) | §4 Waves 3–4 | Water *refract copy* already landed (D11) → W4A is reflect/flow completion, not greenfield; styles stay in P1 (Wave 2 lane 2A) |
| — | §4 Wave 4 (particles, bones, movers, post) | New breadth from this inventory; no SHADER_FIDELITY counterpart |

Errata against the older snapshot (already reflected in §2 statuses): fixed exposure, `env_sun` disc, and the
water scene-copy pass landed after `SHADER_FIDELITY.md` was written (M7b). Its GammaSpace/white-override/fog
findings remain current — all three are unchanged in today's tree.

## Appendix. Open `[VERIFY]` items

1. Noclip NPC spawning beyond prop/dynamic studio instances (grep found no `npc_*` factories; `prop_dynamic` appears once —
   confirm whether dynamic props animate in noclip or are static-posed like ours).
2. Lump 50 water overlays: neither noclip's LumpType enum nor ours renders them distinctly (`asset-bsp:89-92` alias exists) —
   confirm shipped HL2 maps actually use lump 50 data before scheduling anything for it.
3. Exact vista entities for §3 items 5/6/9/11/13 (sky3d citadel sightline, cubemap showcase props, animated screens, posters, train door trigger).
4. Pose time-seed: does `--screenshot` currently fix `water_time` or use wall clock? (Determines §5a blocker size.)
5. BSP pakfile (lump 40) consumption in `engine-assets`: mounted or silently ignored? (Affects custom-map parity only.)
6. `$alphatestreference` default (0.5 ours vs 0.7 noclip param) — shared with SHADER_FIDELITY Appendix B1.
7. SolidEnergy's HL2 footprint beyond `d3_citadel_01` (strider/ca​p effects?) and UnlitTwoTexture content in shipped HL2 VMTs — census VMT shader roots in `HL2_DIR` before sizing P15.
8. Whether noclip's `getLODModelIndex` distance switching is per-instance or per-submodel (Studio.ts instance code) — affects P26 acceptance test design.
9. `env_projectedtexture` in HL2 maps outside flashlight contexts (security-camera feeders are `point_camera`; projected texture is mostly the flashlight) — confirm P33/P34 split against shipped entity censuses (`xtask census`).
