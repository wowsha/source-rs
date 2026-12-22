# STATUS - autonomous session summary

**Status:** living document
**Last updated:** 2026-12-22 (dynamic collision, loading speed/latency, VGUI, G-Man intro and explosive props landed)
**Purpose:** what changed, what it measures, what is still wrong.

---

## 1. Where the project stands

| Area | State |
|---|---|
| Phase 1 viewer (M0-M7) | done, committed, CI green on Win/Linux/macOS |
| M7b fidelity | W1 lighting, sun/tonemap, overlays, collision, **W2** HDR lightmaps/fog, **W3** envmaps/phong, **W3b** 3D skybox, **W4** particles/sprites done |
| UI / shell | VGUI layer (`engine-ui::vgui`): `.res` layout expressions + scheme/font resolution, TTF/bitmap font atlases, content `materials/vgui/...` textures (fallback theme), retained panel tree with input/focus/drag/wheel, HL2-style main menu over live `background01..07` maps, chapter/map select, tabbed options with sliders/checkboxes/dropdowns, pause, VGUI HUD, console, loading overlay, settings persistence, M8 frame pacing/vsync/focus pause |
| Interactables | physics props, auto-collect pickups, hold-E stations, loot crates, breakables with shipped chunk debris, runtime breakable-brush collision disabling + static chunk hiding, `trigger_changelevel` transitions with landmark landing |
| Physics / NPCs | `engine-physics` (Rapier 3D, Hammer units): static brush/terrain/prop collision, `.phy` hull world, dynamic props, ragdolls, gravity gun (slot 6); 13-class `engine-ai` roster with allies, turrets, flying manhacks and `NpcAnimator` |
| Vehicles | `engine-vehicle`: deterministic jeep/airboat simulation (land/slope/water, boost, health, seats, swept dynamic prop/NPC collisions with momentum exchange, visual suspension/hover tilt); `app/vehicle.rs` spawns map entities, loads shipped buggy/airboat MDLs, enter/exit with safe dry-ground/ring exit + chase camera/HUD health-boost meters/F2/F4 + soundscript events, routes prop impulses/breakable damage/NPC hurt/knock/ragdoll and destruction blasts through existing physics/interact/NPC paths, content probes on `d2_coast_01` and `d1_canals_07` (`docs/VEHICLES.md`) |
| Animation / audio | `engine-anim` MDL studio tables + GPU skinning, animated weapon viewmodels with spring sway/bob/inertia, `engine-audio` (cpal/symphonia, 3D mixer with optional per-voice occlusion, soundscripts/soundscapes with `playrandom` one-shots + positional layers, talker/response rules + `sentences.txt` parser, citizen gender placeholders, ambient_generic volume/flags/fades) |
| Templates | `engine-entities`/`engine-story`/app: `point_template` template slots (numbered keys/wildcards), runtime entity cloning with relocated origins/angles, parent/output/AddOutput preservation, `OnEntitySpawned` outputs, `env_entity_maker` `ForceSpawn`/`ForceSpawnAtEntity`/`ForceSpawnAtPosition`; spawned clones register as NPCs, interactables, dynamic/brush renders, story states and vehicles (`docs/TEMPLATES.md`) |
| Story / combat | 10-weapon roster + projectiles/traces/vitals, `engine-story` chapter table, scripted sequences/scenes, dialogue, triggers, logic classes, env effects; turnstile + train arrival intro (`--skip-intro`) |

### Landed waves (2026-12-16 to 2026-12-20)

| Wave | Landed | Notes / remaining |
|---|---|---|
| **UI** | `wave-ui` | Menus/HUD/console; pointer capture/cursor sync; live background map camera |
| **M8 perf** | `wave-m8` | PVS+frustum culling, frame pacing, vsync/focus throttling, benchmark/output guards |
| **Combat / story weapons** | `wave-combat`, `wave-story-weapons` | Full HL2 weapon roster + viewmodel fallbacks; script parsing/traces; chapter/objective runtime |
| **Interactables** | `wave-interact` | Props, pickups, stations, crates, breakables, changelevel fade/landing, combat carry |
| **Plants** | `wave-plants` | Billboard detail sprites, base-HL2 grass atlas mount fix |
| **Animation** | `wave-anim`, `6b0c759` | Studio MDL/VVD/VTX animation runtime, CPU skeleton/attachments, GPU skinned world + viewmodel passes, camera-local viewmodel + procedural spring sway/bob/inertia/landing dip |
| **Audio** | `wave-audio`, `6b0c759`, `ad3ab17` | WAV/MP3/OGG decode, deterministic mixer, soundscript + soundscape parsing, 3D event mapping, console audio commands; SDK ambient_generic spawnflags (16 start-silent / 32 not-looped) + `health` volume and chopper loudness scale; mixer reverb/DSP presets + soundscape DSP/crossfade layering |
| **Audio depth 2** | `wave-audio-deep2` | Soundscape `playrandom` one-shot scheduler (seedable, deterministic), positional `playlooping`/`playrandom` slots resolved from `env_soundscape` `position0..3` targetnames, `soundlevel`/`soundmixer`/`suppress_on_restore` parsing; talker/response-rule parser + runtime (criteria ranges/enums, sequential/norepeat/speakonce/weighted response groups, includes/nags/terminal_pa) + `sentences.txt` parser; speaker context inputs + `DispatchResponse`; citizen `$gender01`/`$gender` placeholder expansion (`male01`/`female01`) and seeded alert/pain response variation; ambient_generic FadeIn restart/ramp fix + music soundscript/raw-path Static channel handling; optional per-voice spatial occlusion low-pass/volume (`PlayRequest::occlusion`, `SoundEvent::occlusion`, `Mixer::set_voice_occlusion`) |
| **World** | `wave-world` | `.phy` VPHY convex-hull prop collision (coast/station doorways/arch/ship/crane), VMT-driven water (normals/flow/refraction/reflection/fog/fresnel/sun glint) |
| **Physics / NPCs** | `wave-physics-npc` (`1134cae`) | `engine-physics`: Rapier 3D, static brush hulls + trimesh export, dynamic/fixed/kinematic bodies, joints, CCD, explosion, ragdolls, gravity gun, player support/push-out bridge; expanded 13-class NPC roster (metropolice, citizen ally, vortigaunt, floor turret, manhack, fast/poison zombie, torso, rollermine), weapon drops, procedural activity poses; natural shot impulses + shipped broken-model debris, canals route regression probes |
| **Story runtime** | `wave-story-weapons` | `logic_branch/compare/measure_movement/proximity`, `math_remap`, scene/template/command classes, env hooks, HUD syncing, fade/shake/flash, story triggers; `engine-entities` runtime offset support for moved unparented entities |
| **Campaign / props** | `wave-campaign-props` | `engine-campaign` (chapter flow, save/progress, transition, all-map census), campaign menu + chapter cards, `--campaign`/`--chapter`/`--census`; `engine-props` helpers (MDL skin/LOD/bodygroup metadata, DecalModulate, `.vhv`, broken-model specs); enhanced static props (skin/LOD/`.vhv`/fade rules) with `.phy` hull collision preserved, `prop_dynamic`/detail-prop models, `infodecal` decals, canals AIN/route probes, shipped broken-wood/crate swap recipes with persistent remains; `DecalModulate` shader pass |
| **Post-processing** | `wave-postfx` | HDR `Rgba16Float` scene target + post pass, GPU luminance-histogram auto-exposure (`TonemapDesc`/`env_tonemap_controller` live limits, percent target, rate; fixed exposure remains deterministic for headless screenshots/tests), HDR-gated quarter-res bloom (`bloom_scale`), Source 32³ RGB888 `.raw` colour-correction LUT decode/weighted apply (identity fallback; static entities + runtime events); UI stays LDR after tonemap |
| **Vehicles** | `wave-vehicles-w10` | New `engine-vehicle` crate (deterministic jeep/airboat physics: throttle/steer/brake/handbrake, gravity + slope tangent/terrain following via `engine_world::CollisionWorld` sweeps, obstacle/wall collision response, airboat water buoyancy/drag/thrust from water scene chunks, jeep boost meter, health/damage, driver seats, entity parsing, bit-identical replay tests) + `app/vehicle.rs` bridge (content-gated `models/buggy.mdl`/`models/airboat.mdl` models in the shared dynamic palette, proximity `E` prompt enter/exit with safe player restore, chase camera + mouse orbit, HUD status, F2/F4 logs, soundscript events via existing `AudioSystem`); APC-model `prop_vehicle_jeep` entries skipped. See `docs/VEHICLES.md` for controls/limitations. |
| **Visuals wave 2** | `wave-visuals2` | HDR-compressed sky decode + per-face fallback (P20), 3D-sky brush/prop/entity routing (P21), planar water reflection RT + flowmap alignment (P18), leaf-water underwater / `fog_volume` behavior (P39), runtime light-style animation via in-place lightmap repack (P1), top-4 dynamic world lights for props (P6); evidence in §6 |
| **Prop lighting / visual FX** | `wave-prop-lighting` | Dynamic props/pickups/debris/vehicles sample leaf ambient cubes, top-4 P6 world lights and occlusion-folded sun shading; `$additive` materials render as additive translucent shafts (fixes trainstation concourse `vol_light*` geometry); runtime impact decal pass (bullet/shotgun/crossbow/AR2 holes + modulate scorch, bounded pool/lifetime); visible projectile models/trails for all projectile kinds with crossbow bolt fly visuals and deterministic explosion bursts; evidence in §7 |
| **Explosive props / shipped decals** | `wave-explosive-props` | Explosive `prop_physics` barrels (including shipped `oildrum001_explosive.mdl` entities without a `health` key) catch fire after accumulated non-lethal damage, burn with fire/smoke/sparks and sound cues before auto-exploding, detonate directly on extra/lethal damage, detonate on high-speed physics impacts using speed/mass thresholds, damage nearby breakables/props/NPCs/player and chain-detonate barrels with existing explosion audio/FX; impact decals now load real shipped HL2 VMT/VTF decal textures (`decals/concrete/shot1..5`, `decals/smscorch1..3`, `decals/scorch1..3`) with VMT blend/`$decalscale` and VTF alpha handling; evidence in §10 |
| **Intro / campaign start** | `wave-intro-trains` | Point Insertion train intro: train-parented `prop_dynamic` shell/interior props excluded from the static scene so the arriving cars no longer overlap an idle duplicate car (live dynamic transforms only, final stops non-intersecting); map `cycler_actor` G-Man rendered via the world skinned pass with the shipped `models/gman_high.mdl` + idle pose and positional audio watcher; shipped G-Man opening lines (`GMan_RiseShine`, `GMan_02..04` → real `sound/vo/gman_misc/*.wav`) queued through the story dialogue/subtitle/log path during the intro with no duplicate triggers; HL2 Chapter 1 campaign-start loadout (no weapons selected/ammo/HEV suit or health HUD; internal vitals safe) applied for `--campaign`/Point Insertion/menu PLAY, while direct `--map`/map-select stay sandbox; weapon/suit pickups restore HUD/viewmodel and `CombatCarry` persists suit/loadout across chapter transitions |
| **Vehicle polish** | `wave-vehicle-polish` | Swept vehicle-vs-dynamic prop/NPC collisions with inelastic momentum exchange, prop pushing via existing Rapier bodies + breakable damage at speed, NPC hurt/knock + ragdoll event path, high-speed no-tunneling, impact damage/damping; deterministic suspension pitch/roll/heave + airboat hover bob/tilt in model transform; HUD vehicle health/boost meters; destruction radial explosion through shared physics/NPC/player blast path; safe exit dry-footing + ring bank search with open-water/air refusal and forced destruction ejection; synthetic + `d2_coast_01`/`d1_canals_07` probes (`docs/VEHICLES.md`). APC/crane classes, wheel animation and map-template airboat relocation remain. |
| **Map templates** | `wave-template-spawn` | `point_template` runtime cloning (numbered keys/wildcards, relocated clone ids, parent/output relinking, `AddOutput`, `OnEntitySpawned`, latent template sources) + `env_entity_maker` `ForceSpawn`/`ForceSpawnAtEntity`/`ForceSpawnAtPosition`; app registers spawned NPCs, interactables, dynamic/brush renders, story states and template/relocated airboats (toxic-slime water, embedded-hull fallback relocation, source fallback replacement); content probes on `d1_canals_05`/`d1_canals_06`/`d1_canals_07`. See `docs/TEMPLATES.md`. |
| **Docs cleanup** | `ca37da7` | Generic documentation without machine-specific paths or operational notes |
| **VGUI / UI overhaul** | `wave-vgui` | `engine-ui::vgui` resource-driven `.res` layout parser (anchors/percent/fill/inset), ClientScheme colour/font resolution with platform conditionals, `ab_glyph` TTF atlases with embedded bitmap fallback, multi-texture/clip/gradient UI renderer, retained panel tree (hover/press/drag/wheel/focus/keyboard/z-order/clipping), HL2-styled main/chapter/map/options/pause/loading/console screens, VGUI HUD (health/armor/AUX/ammo/vehicle/objective/subtitle/toast), tabbed settings (video/effects/HUD/audio) persisted to disk, content-backed skin probes; deterministic headless UI gallery (`--ui-gallery <DIR>`, `--menu --ui-screen <screen> --screenshot`) |
| **Loading / perf / stuck** | `wave-loading-perf` | Async windowed map loading overlay (map name, phase, animated progress bar; startup/campaign/menu/changelevel/background paths; headless-safe), perf passes + `--benchmark-sim-frames` profile harness + release launch docs, `d1_trainstation_01` route/stair/door/AIN/prop probes + anti-stuck corner escapes + richer F2 line, and deterministic lifetime/look-away despawning of broken remains/debris/ragdolls with physics + skinned cleanup (persistent map entities untouched) |
| **Playtest collision / loading fixes** | `wave-playtest-fixes` | Dynamic OBB collision/render for `func_door*`, `prop_door_rotating`, `func_brush` (contents-aware, runtime Enable/Disable) synced to Rapier so props/ragdolls cannot tunnel through walls/closed doors; loading overlay renders across Alt-Tab while hidden windows keep polling the worker; parallel model/material/interactable/NPC loading; low-latency cpal buffer + G-Man voice predecode + decode fast path; fast local release profile (`run-release-fast`) and content-gated room/door/brush/route probes |

**Test/CI:** workspace tests green, `clippy -D warnings` clean, `fmt` clean at every commit.
GPU tests are serialized by a global guard (parallel device creation livelocks).

## 2. Verification on return

```powershell
$env:HL2_DIR = "<path to Half-Life 2>"
cargo fmt --all -- --check
cargo clippy -q --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run-release -- --width 1600 --height 900            # main menu (optimized)
cargo run-release -- --map d1_trainstation_01             # direct map
cargo run-release -- --map d1_trainstation_01 --skip-intro
cargo run-release -- --benchmark-frames 300 --map d1_trainstation_01  # render stats
cargo run-release -- --benchmark-sim-frames 120 --map d1_trainstation_01  # CPU loop phases
cargo x golden run --poses poses --goldens goldens        # local goldens only
```

`--benchmark-frames N` reports render-frame statistics headlessly;
`--benchmark-sim-frames N` runs the 60 Hz gameplay path without a window and
prints milliseconds per frame for player movement, gameplay/physics,
render-frame build, lighting/FX and UI. `--map ... --no-textures --no-audio`
isolates loop cost from asset loading. The debug `cargo run -p source-rs` path
remains for development but is much slower; playtests and perf runs should use
`cargo run-release`.

Walk-mode controls: `WASD` move, `Space` jump, `Shift` sprint, mouse look,
`LMB` fire/use gravity gun, `RMB` alt-fire/launch, `R` reload, `1-5`
weapons + `6` gravity gun, `Q` last weapon, wheel cycles/rolls held prop,
`E` hold to interact (stations/chargers/crates), `G` push prop, `F2` status,
`F4` entity/NPC/physics/interactable/vehicle dump, `F3` walk/fly, `Esc` pause
menu, `` ` ``/`F10` console. Vehicles: `E` enter/exit when near a
jeep/airboat (or driving), `W/S` throttle/reverse, `A/D` steer, `Space`
brake/handbrake, `Shift` jeep boost, mouse orbits the chase camera. Flags:
`--no-audio`, `--no-viewmodel`, `--no-particles`, `--no-sprites`,
`--no-entities`, `--no-cull`.

## 3. Known wrong / still missing (ranked)

1. **Post-processing**: HDR auto-exposure (P22), bloom (P23) and
   colour-correction 3D LUT (P24) are landed; fixed exposure remains the
   deterministic default for headless screenshots/tests and the live
   window adapts from the GPU histogram. The tonemap curve is still
   gamma + clamp rather than a filmic S-curve, and shipped HL2 content
   contains no `color_correction` entities/LUTs (synthetic LUT probes
   pin the decode/apply path).
2. **Material fidelity**: detail textures (`$detail*` modes 0-9/12),
   bump/normal/ssbump perturbation (single-direction diffuse modulation,
   no 4-slice lightmap), self-illumination (mask/fresnel), refract glass
   (scene-copy blur + tint + envmap), envmap bump perturbation, and
   UnlitTwoTexture/Modulate/SolidEnergy specialty paths landed; phong from
   world lights beyond `env_sun` and 4-slice bumped lightmaps remain.
3. **Texture pipeline**: full VTF mip chains + CPU mip fallback, HDR f32
   texels via `Rgba16Float` (P37), multi-frame VTF decode + `.spr`/VMT
   animated sprite atlases and proxy/frame-index plumbing (P35; static
   world animated textures still use frame 0); pakfile PCF lookup and
   parented particle control points remain.
4. **Sky / water**: `$hdrcompressedtexture` HDR sky (P20), 3D-sky
   geometry plus static-prop/dynamic-prop/detail-model routing (P21),
   planar water reflection RT and flowmap alignment (P18) are landed.
   Residual: the planar reflection prepass renders opaque chunks + 2D sky
   + sun (not 3D sky or dynamic models), flowmap two-phase blend fixes the
   lerp exponent at 1.0, and projected-light/reflection fidelity beyond
   the shipped HL2 water path remains open.
5. **Props / lighting**: `.vhv` baked prop vertex lighting, static-prop LOD
   chunks, `prop_dynamic`/detail-prop models, `infodecal` decals,
   DecalModulate, runtime light-style animation (P1) and top-4 dynamic
   world lights for props (P6) are landed. Residual: dynamic world-light
   colours are a load-time cache (no per-frame style animation), overflow
   lights are not folded into the ambient cube, surface lights are treated
   as omni points, specialty shaders (P15), 4-slice bumped lightmaps and
   flashlight/projected-light shadow maps (P33) remain.
6. **Physics / NPC scope**: broken brush `func_breakable` models now stop
   colliding (runtime disabled per brush model + Rapier static collider
   removal) and hide their tagged static scene chunks; mapped wood/metal/
   concrete brushes use shipped debris gibs (glass/unmapped materials still
   use placeholder cubes). Ragdolls render as proxy parts rather than skinned
   MDLs; jeep/airboat vehicles, squads/cover, NPC-vs-NPC faction combat, A*
   follower pathing and simplified boss NPC classes
   (helicopter/gunship/strider/dropship) are landed; vehicles now include
   swept dynamic prop/NPC collisions, prop pushing/breakable damage, NPC
   hurt/knock/ragdoll events, suspension/hover visual tilt, HUD health/boost
   meters, destruction blasts and safe exit (`docs/VEHICLES.md`). Remaining:
   large scripted boss/set-piece parity (spawnflags/leg IK/deployment
   scripting/passengers), APC/crane vehicle classes, wheel animation and
   additional scripted set-piece parity; map-template spawning/relocation is landed (`docs/TEMPLATES.md`).
7. **Campaign / props scope**: campaign flow/chapter cards/menu/census plus
   the full-map chain audit are landed (`engine-campaign` `CampaignAudit`,
   story chapter table aligned with the shipped chapter configs including
   `9a`, normalized campaign saves, `env_credits` rollout to credits /
   menu return, and census campaign/entity-class/model/script coverage);
   remaining work is large scripted set-piece coverage, additional
   interactable coverage and release/M8 sign-off. Keep docs free of
   machine-specific paths and operational notes.
8. **Audio fidelity**: soundscape `playrandom`/positional layers, talker
   response rules + `sentences.txt` parsing, citizen `$gender01` voice
   variants, ambient/music fade fixes and a per-voice occlusion API are
   landed (`wave-audio-deep2`); remaining: multi-word synthesized sentence
   concatenation, `.vcd` scene cue playback from talker rules,
   `applycontext`/delay/`respeakdelay` timing, multi-track music crossfades,
   and wiring listener/world occlusion queries into gameplay.

## 4. Next waves (queued)

| Wave | Items | Crates |
|---|---|---|
| W10 | Auto-exposure (P22) + bloom (P23) + colour-correction LUT (P24); detail textures (P9), bump/ssbump (P10), self-illum (P14), refract (P19); texture mips/HDR preservation (P37); decals/sprite completeness | engine-render, engine-assets, engine-world, asset-vmt, app |
| W11 residual | Projected-light/flashlight shadow maps (P33), dynamic-world-light style animation + overflow ambient-cube fold, planar reflection 3D-sky/dynamic-model content, 4-slice bumped lightmaps | engine-world, engine-render, app |
| Later | Campaign/menu polish, remaining interactable/level coverage, release/M8 sign-off | all |

## 5. Historical wave evidence (2026-12-16 visual wave)

- **W1 lighting**: `AmbientCube::directional` with `n_i^2` weights; per-vertex
  prop light from rotated MDL normals; coast 134,861 verts / 198 chunks lit;
  station 354,449 / 368; tint luminance coast 0.169 vs station 0.0385 (4.4x).
- **Tint contract**: `MeshChunk.tint` + `vertex_light`; renderer multiplies
  texel by vertex light.
- **Diffuse curve plateau removed**: GammaSpace L=0.5/scale2 renders byte 187;
  L=1.0 -> 254.
- **Sun disc** (`env_sun`): coast direction (0.520,0.742,0.423), colour
  (0.5,0.478,0.418).
- **Exposure/tonemap**: `env_tonemap_controller` params; exposure clamped
  0.1-10 before encode.
- **Water P18 base**: 3-wave procedural normals, sky-cube reflection + Schlick
  fresnel, height fog, distance LOD (later extended by VMT-driven water).
- **Sky seam fixed**: up/dn face bases transposed; half-texel inset; labelled
  cube tests.
- **Terrain blend**: 19 coast chunks / 7,515 verts from paint alpha; 8
  `WorldVertexTransition` materials resolve `$basetexture2`.
- **Prop collision**: 181 static-prop OBBs then `.phy` convex hulls (W-world);
  ship deck 1041-1047.
- **Cubemap data**: lump 42 + names + pakfile access; cubemaps live in the
  BSP pakfile (79/70 per map), 0 in VPKs.
- **Harness v2**: PNG views, diff heatmap, region metrics, batch mode,
  manifest, pose exposure/sky options.

## 6. Visuals wave 2 evidence (2026-12-20)

- **P20 HDR sky**: sky materials resolve `$hdrcompressedtexture` first and
  decode CPU-side to linear `rgb * a * 8 * $color` float mips (`Rgba16Float`
  upload), falling back per face to LDR materials; the sky shader's old
  1.35 gain is removed. Shipped `d1_trainstation_01` (`sky_day01_01`),
  `d2_coast_01` (`sky_day02_02`) and `d1_canals_06` (`sky_day01_05`) all
  report 6/6 HDR-compressed faces. GPU probe: a 0.2-linear HDR sky face
  renders sRGB ~124 (no gain), and a missing face binds black without
  affecting the other faces.
- **P21 3D skybox**: geometry routes `sky_camera`-area brush entities to
  `SkyDesc.chunks`; app static props / `prop_dynamic` / detail models in
  the sky area translate by `-sky_camera.origin`, skip collision/culling and
  emit LOD0 only. Content: `d2_coast_01` extracts sky chunks with 4 routed
  static props, `d1_canals_06` 38; routing helper test confirms the
  sky_camera leaf area contains the skybox origin and excludes the
  main-world player spawn.
- **P18 planar water reflection + flowmap**: parsed above-water Water
  chunks with positive `$reflectamount`, no `$forceenvmap`/`$forcecheap`
  and non-cheap LOD render an HDR mirrored-camera target (opaque chunks +
  2D sky + sun, clip z = `world.z - plane_z`) and sample it projected
  through the reflected view-projection with normal/flow distortion;
  sky/envmap/SSR remain the fallback. GPU probe: a red opaque ceiling above
  the water reflects as linear RGB (0.328, 0.150, 0.000), while
  `$forcecheap` falls back to the green sky cube (0.000, 0.313, 0.000).
  Flowmap DUDV uses two-phase phase-offset samples, triangle weights,
  unsigned 0.5-neutral decode and `$scale` UV alignment.
- **P39 underwater / fog volumes**: lump 36 `dleafwaterdata_t` records plus
  leaf bounds become `UnderwaterVolume`s; `fog_volume` brush entities
  become transformed AABBs referencing named `env_fog_controller`s; per-frame
  `effective_fog` applies the first containing fog volume then underwater
  fog (water VMT `$fogenable`/`$fogcolor`/`$fogstart`/`$fogend`, with a
  blue-green fallback) and `leaf_water_reflection_plane` supplies the
  water-plane reflection height. Content: `d1_canals_06` produces 335
  underwater volumes (279 wired to water-VMT fog); shipped HL2 maps in the
  survey contain no `fog_volume` entities, so that path is covered by
  synthetic AABB/target/fog probes plus a GPU probe rendering red fog inside
  a fog volume, green underwater fog below `surface_z`, and unfogged white
  outside/above.
- **P1 runtime lightstyles**: engine-world 64-slot `LightStyleState`
  samples default patterns 0-12 and `light*` entity overrides at 10 Hz;
  `LightmapStyleAnimator` repacks only changed faces (edge-replicated
  padding) and the renderer re-uploads lightmap pages in place when
  `RenderScene::lightmap_revision` changes without a cache/geometry rebuild.
  GPU probe verifies dark -> lit page swap with cache rebuild count
  unchanged; shipped `d1_eli_01` has baked style-1 faces that animate;
  `d1_trainstation_01` tracks 7,733 lightmap faces and `d1_town_01` 7,067.
- **P6 top-4 dynamic world lights**: `world_lights()` records are cache-
  selected per prop/entity `lighting_origin` (normalized distance falloff ×
  luma, skipping `InAmbientCube` when leaf ambient exists, radius/luma/type
  filtering) and supplied per chunk to `textured.wgsl` for diffuse and
  phong specular (point/spot/directional attenuation and cone formulas).
  CPU tests cover ordering, filtering/fixups and synthetic BSP assignment;
  GPU probe: a red point light (intensity 10, 1/d² at distance 5) adds
  0.4 linear red -> sRGB ~170 over a black-baked prop chunk. Content maps
  assign caches to hundreds of prop chunks (`d2_coast_01` 483,
  `d1_trainstation_01` 1,215, `d1_canals_06` 245, `d1_town_01` 542).
- **Residual limitations**: P33 flashlight/projected-light shadow maps are
  not implemented; dynamic world lights are a static load-time cache (no
  light-style animation, ejected overflow lights are not folded into the
  ambient cube, surface lights map to an omni point); planar reflections
  omit 3D-sky/dynamic-model content; flowmap uses blend exponent 1.0; 3D-sky
  material coverage remains the existing textured/flat pipeline subset.

## 7. Prop lighting, volumetric-light prop classification and combat visual FX (2026-12-20)

- **Dynamic prop lighting**: `DynamicModelFrame` optionally carries a
  per-instance `DynamicModelLighting` slice. `engine-world` exposes
  `MapLighting` (owned BSP bytes + pre-parsed world-lights lump),
  `PropLighting` and `dynamic_lights_at`; the app samples each dynamic
  instance's world position for the leaf ambient cube, clamped `prop_tint`
  fallback and top-4 P6 world lights, folding a rough ambient-luminance
  occlusion factor into `sun_scale`. `dynamic_model.wgsl` evaluates the same
  squared-weight ambient-cube blend, direct sun diffuse (Lambert or
  half-Lambert), world-light attenuation/cone terms and emissive override as
  the static-prop path, preserving tint/alpha. Empty lighting slices retain
  the legacy shader fallback for synthetic callers.
- **GPU probes**: dynamic map-lit quad ambient `0.04..0.06` renders sRGB
  `(56,56,69)` vs bright `0.8` `(231,231,231)`; a red P6 point light
  (intensity 10, `1/d^2`, distance 5) adds linear 0.4 red -> sRGB red 170.
- **Content probes**: `d1_trainstation_01` dynamic frame has lighting
  parallel to every instance; shadowed concourse physics props sample very
  dark ambient cubes (darkest large prop `ambient_luma ~0.0008`). Rendering a
  shadowed `wood_crate002a` interact prop alone against the clear scene shows
  map-lit pixels darker than legacy flat shading (3.12% luminance drop on a
  dark wood texture, 49,728-channel visible delta), and all four projectile
  kinds plus a crossbow bolt appear at their true world positions with +X
  aligned to velocity and emissive lighting.
- **Volumetric light props / concourse ceiling**: the large black jagged
  sheets in `d1_trainstation_01` were `prop_dynamic` volumetric light-shaft
  models (`models/effects/vol_light*.mdl` using `UnlitGeneric` + `$additive`)
  drawn as opaque unlit geometry because `$additive` did not enter the
  translucent pass. `$additive` chunks are now translucent, use additive
  (`One/One`) textured/flat pipelines and fullbright additive unlit sampling;
  all 42 `vol_light` chunks on the map classify translucent + unlit +
  `FogMode::Additive` with resolved textures. Rendering the concourse
  skylight pose with the shafts removed is darker (44,089,231 vs 62,064,844
  summed RGB), proving they add light instead of occluding the view.
- **Runtime impact decals**: a per-frame `engine-render::impact_decals` pass
  expands `RenderScene::impact_decals` into surface-oriented quads lifted
  `0.35u` along the hit normal, samples a procedural 5-kind decal atlas
  (bullet, shotgun cluster, crossbow puncture, AR2 energy burn, scorch) and
  draws with depth test/no write in alpha or `DecalModulate` blend passes.
  `WorldFx` owns the bounded pool (128 decals, 45s lifetime with fade),
  maps weapon/surface events and mirrors active decals into the scene each
  frame. GPU probes cover alpha darkening, depth occlusion behind walls,
  modulate scorch and draw counts; HL2 content probe confirms all four
  runtime combat FX materials resolve and combat events mirror independently
  from audio events.
- **Projectile visuals and effects**: fixed projectile transform order
  (`translation * rotation` instead of rotating the world position), added
  distinct placeholder models per kind (frag grenade, SMG grenade, elongated
  RPG rocket, AR2 energy orb, crossbow bolt), emissive lighting for
  projectile/effect instances, and a transient crossbow bolt that flies from
  hitscan fired/impact events along the trace. `WorldFx` emits deterministic
  bounded sprite-card trails (rocket/grenade smoke, energy glow/sparks) and
  explosion bursts (additive flash, fire, smoke, sparks) from combat events.
- **Limitations**: dynamic model lighting is per-frame CPU sampling of the
  load-time world-light cache (no shadow maps/projected shadows, no
  light-style animation on dynamic props); dynamic models remain an opaque
  alpha-tested pass (per-mesh translucent material splitting is not wired);
  projectile visual models are deterministic placeholders rather than shipped
  weapon world MDLs; crossbow bolts are visual-only (the underlying damage is
  hitscan); decals use the procedural atlas rather than per-surface shipped
  decal VMTs and explosion scorch decals are not projected (no hit normal on
  radial explosion events).

## 8. Loading / perf / stuck / despawn evidence (wave-loading-perf, 2026-12-20)

- **Windowed loading overlay**: `engine_ui::loading::LoadingState` owns a
  renderer-independent eased progress bar (monotonic target, animated sheen,
  map name + phase label) and `App` draws it over a clear scene while a worker
  thread runs `load_map_with_entities_progress` (coarse `Read`/`Geometry`/
  `Collision`/`StaticProps`/`MapDetails`/`Materials`/`Gameplay`/`Physics`/
  `Lighting`/`Done` stages streamed over a channel). Startup game/menu,
  campaign start, menu/console map switches, changelevels and non-blocking
  periodic menu-background cycling all load asynchronously; input is latched
  while the blocking overlay is up. Headless callers
  (`--screenshot`/`--benchmark-frames`/`--benchmark-sim-frames`, tests with no
  renderer, changelevel fade in a null-renderer app) keep the synchronous
  deterministic loader/fade. Unit tests cover state easing/clamping/monotonic
  progress/ignored stale samples, overlay draw output and sheen animation;
  the `HL2_DIR`-gated orchestration test loads `d1_trainstation_02` through
  the worker, asserts monotonic intermediate stages, then swaps a headless
  `App` through `start_runtime_map_load` and checks title/map/scene
  epoch/collision/error state.
- **Anti-stuck (`d1_trainstation_01`)**: embedded-player recovery in
  `engine-player` now runs even while `on_ground` (props/movers can embed a
  grounded player) and tries combined lateral + step-up corner/ledge probes
  after the pure lateral and upward sweeps. F2 status adds `map`, `mode`,
  `eye`, `startsolid` and `dynamic_colliders` to the player line. The new
  `HL2_DIR`-gated route test audits every human-hull AIN ground node and
  ground-to-ground link for startsolid/blocked world geometry (flagging any
  non-solid prop hits), walks from the real spawn forward, traverses the
  turnstile corridor, walks real vertical ground AIN links (ramps/stairs)
  through `PlayerController` + gameplay/physics, probes dynamic doorways for
  clearance, checks extreme-quadrant plaza boundary nodes and walks into a
  real station prop to verify push-out without ending startsolid; existing
  train-exit/prop-hull and spinning-turnstile tests remain. Observed on
  `d1_trainstation_01`: 142 ground nodes (8 legacy nodes intersect static
  world brushes, 0 non-solid prop hits), spawn walk 251u progress in 418
  ticks / 0 unstuck lifts, turnstile corridor 144u in 98 ticks / 0 lifts,
  vertical links 64->65 (+55.8u), 72->101 (+47.8u) and 101->102 (-40.2u) all
  traversed in <=106 ticks / 0 lifts, 4 doorway probes, 4 extreme-quadrant
  plaza probes, and a real prop push moved 3.3u after 34.9u approach in 29
  ticks.
- **Deterministic despawn + view hysteresis**: `engine_interact::despawn`
  defines `ViewCull` (perspective cone from eye/forward/FOV/aspect with
  `1.15` latched-visible hysteresis margin) and `DespawnTracker` age/unseen
  timers. `DespawnPolicy::REMAIN` and `RAGDOLL` use max 20 s / min 5 s /
  unseen grace 1.5 s; `DEBRIS` uses min 2 s / grace 1.5 s plus its existing
  hard `life` cap. `InteractWorld::step_with_view` drives remains + debris
  (broken shells/chunks = temporary objects), while `PhysicsRuntime` drives
  dead ragdoll bodies from the player camera, removes joints/bodies and
  reports despawned NPC ids so `Gameplay` drops `ragdolled`, marks the NPC
  despawned and deletes its skinned rig state (`NpcSkinnedRuntime::
  despawn_npc` + hidden set; no render instance/skinned draw). Persistent map
  entities (static/world geometry, stations, pickups, surviving props,
  broken-brush state, live NPCs) never despawn; `view = None` keeps
  timer-only cleanup for headless callers. Unit tests cover frustum/hysteresis,
  minimum lifetime, grace reset, max lifetime and timer-only mode; synthetic
  physics tests cover body/collider removal and id reporting; the
  `HL2_DIR`-gated `d1_trainstation_01` probe kills a real NPC and verifies
  visible persistence, graceful look-away reset, then despawn + skinned state
  + body/collider cleanup, then breaks a wooden crate and verifies remains/
  debris persist in view, despawn after look-away and leave persistent
  stations/props intact.
- **Perf pass**: reusable animation scratch buffers (`bind_pose_into`,
  `sample_sequence_with_scratch`, `AnimInstance::scratch`); allocation-free
  FNV structural hash for the dynamic model palette and no per-frame skinned
  signature Vec; entity transform/trigger scratch Vecs and a stopped-tracktrain
  fast path; dormant-prop fast paths, cached dormant AABBs, reusable physics
  HashMap/HashSet/Vec scratch, skipped dormant writes/redundant NPC pose sets,
  and an early-return `freeze_body`; gameplay NPC actor/story scratch Vecs and
  NPC prop AABBs built from interact props; App caches applied UI settings.
  The new headless `--benchmark-sim-frames N` harness mirrors the 60 Hz
  window loop (two fixed 120 Hz steps per frame + render-frame build +
  lighting/FX + UI) and prints ms/frame per phase with synthetic instances/
  skinned draws and the physics summary line.
  - **Before/after evidence** (optimized release binary, same
    `d1_trainstation_01 --no-textures --no-entities --width 320 --height 180
    --benchmark-frames 1` command): baseline `f41440b` log recorded load
    complete `8201.2ms` (`load+trace 8026.3ms`), peak `148.5 MB`, benchmark
    avg `0.82 ms` (one-frame sample), draws `236/2646` chunks
    (`11490/878849` tris), cull `277/2646` chunks visible at `0.025 ms/frame`.
    Post-change release run on the final binary recorded load complete
    `846.5ms` (`load+trace 838.1ms`), peak `149.1 MB`, identical draw/cull
    counts at `0.028 ms/frame`, one-frame benchmark avg `0.68 ms`
    (`1465.4 fps`, warm-up `15.61 ms`); the same scene with
    `--benchmark-frames 60` measured avg `0.29 ms` (`3418.8 fps`, p50
    `0.26 ms`, p95 `0.41 ms`, warm-up `17.09 ms`, load complete `822.6ms`).
    One-frame repeat timings varied from `0.68` to `6.02 ms` under shared
    host load, and load-time deltas are likewise dominated by host contention
    (the baseline log was captured while the machine was loaded), so the
    reliable comparison is the identical scene/cull/draw counts plus the
    steady-state 60-frame figure. New headless
    `--benchmark-sim-frames 120 --no-textures --no-audio` on
    `d1_trainstation_01` (full gameplay/physics, final release binary) measured
    avg `1.947 ms/frame` (`513.7 fps`) with per-phase breakdown: player
    `0.059 ms`, gameplay/physics `1.870 ms` (two fixed 120 Hz steps per 60 Hz
    frame), render-build `0.009 ms`, lighting-fx `0.005 ms`, UI `0.003 ms`;
    `211` model instances and `26` skinned draws; load complete `1184.3ms`
    (peak `686.2 MB`), physics `205` bodies / `4` awake / `178` props /
    `2277` static brushes / `384` triangles. No sim-breakdown harness existed
    at baseline, so that table is absolute post-change evidence rather than a
    before/after delta.
- **Residual limitations**: loading progress is coarse-stage (not
  byte/texture-level); the loading overlay is a 2D UI pass over a clear scene
  (no animated 3D background); despawn visibility uses a single-FOV frustum
  cone (90 deg, 16:9, no occlusion/PVS ray) with hysteresis, so walls do not
  keep an object "visible" and off-aspect cameras may cull slightly
  differently; FX particles/sprites keep their existing lifetime/visibility
  rules and weapon projectiles are frame-synced from the combat simulation.
  Sim benchmark numbers measure CPU loop cost without GPU presentation; GPU
  frame times depend on driver/machine load. Debug launches (`cargo run -p
  source-rs`) are far slower than the documented release launch
  (`cargo run-release -- ...`).
## 9. NPC scripted sequences and held weapon attachments

- **Scripted sequences**: `engine-story` `scripted_sequence` now parses the
  Source keyvalues/flags (`m_iszEntity`, `m_iszIdle`, `m_iszPlay`,
  `m_iszPostIdle`, `m_fMoveTo`, `m_flRadius`, start-on-spawn, loop-in-post-idle,
  loop-action), matches actors by targetname/classname/wildcard/nearest, and
  emits start/move/end/cancel events with waiting/idle/post-idle/loop metadata
  plus `OnBeginSequence`/`OnEndSequence`/`OnScriptEventNN` outputs.
- **NPC lock/pose**: `engine-ai` adds an additive per-NPC scripted lock that
  freezes AI/movement, snapshots and restores the prior AI state/schedule/path,
  teleports/turns actors for `MoveToPosition`/`m_fMoveTo`, and exposes a
  scripted pose request. `logic_choreographed_scene` actor events use the same
  lock (`ACT_IDLE` fallback). The app chooses exact model sequence labels,
  activity names, token/sit fallbacks, or nearest idle, so sitting/standing
  trainstation actors hold their poses despite player proximity.
- **Held weapons**: armed Combine/Metropolice/citizens with
  `additionalequipment` (and class defaults when the key is absent) render
  shipped world models attached through the animated hand attachment
  (`anim_attachment_RH`/`RHand`, with hand-bone fallback): stunstick carriers
  use `models/weapons/w_stunbaton.mdl`, plus `w_pistol`, `w_smg1`,
  `w_shotgun`, `w_crowbar`, `w_irifle`, `w_crossbow`, `w_rocket_launcher`.
  Weapon models are cached once per path, follow scripted/death/live body and
  scale transforms, and fall back gracefully when missing. Explicit `"0"`
  equipment means no held weapon and drops nothing; stunstick carriers do not
  drop a phantom pistol (other weapons drop matching pickups).
- **Evidence/limits**: synthetic story→gameplay lock/pose/output and weapon
  attachment-matrix/cache tests; content-gated `d1_trainstation_01` probe
  checks start-on-spawn sit/stand actors hold position under proximity, scene
  lock/release, `ss_luggageShove` MoveToPosition/BeginSequence, held stunbatons
  and pistols in skinned draws, and two cached weapon models. VCD scene files
  are not parsed: choreographed scenes lock actors to an idle pose rather than
  per-scene animation; mapped skinned ragdolls keep the held weapon attached to
  the ragdoll hand bone (unmapped/no-content proxy ragdolls still fall back to
  proxy boxes without a held weapon; pickup drops remain).

## 10. Explosive props and shipped HL2 impact-decal textures (2026-12-21)

- **Explosive prop state**: `engine-interact` detects explosive props from the
  `explosive` model name or positive `ExplodeRadius`/`ExplodeDamage` keys and
  supplies `EXPLOSIVE_DEFAULT_HEALTH = 30` when the map omits `health`
  (shipped `oildrum001_explosive.mdl` `prop_physics` entities do). Small
  hits accumulate without igniting; crossing 50% damage starts a 4 s burn
  (`ExplosiveIgnited` + periodic `ExplosiveBurning` events) instead of popping
  immediately. Any further positive hit while burning, or any lethal hit,
  detonates directly; otherwise the burn timer auto-detonates.
- **Impacts, chain blasts**: physics pre-step speed and body mass are sampled
  for fast bodies; an explosive prop detonating on a collision with world
  geometry or another body requires both speed >= 360 u/s and momentum >=
  6000 (`speed * mass`), covering gravity-gun throws and fast props striking
  a stationary barrel. `apply_explosion_damage` applies falloff blast damage
  to nearby breakable props/brushes, directly chain-detonates explosive
  barrels, and the gameplay event pump drains chained events in bounded
  passes; `apply_radial_explosion` still applies physics impulses and
  NPC/player damage. Burning/detonation emits `GameplayEvent` cues mapped by
  audio to `ambient/fire/ignite.wav`, `ambient/fire/fire_small_loop2.wav`
  and the existing explosion sounds, and `WorldFx` emits ignition bursts,
  continuous burning fire/smoke/spark sprite cards and the existing explosion
  burst with deterministic bounded pools.
- **Evidence**: synthetic tests cover damage ignition -> burn timer -> auto
  explosion, extra hit/lethal direct detonation, no premature explosion from
  small hits, blast damage to breakable props/brushes, chain-detonation,
  fast-vs-low-speed world impacts and fast props striking a barrel, plus a
  synthetic gameplay chain blast damaging a crate, an NPC and the player and
  queueing FX bursts. The `HL2_DIR`-gated `d1_canals_01` probe loads the real
  map, finds shipped `oildrum001_explosive.mdl` barrels with default health,
  verifies small hits do not ignite, three 5-damage hits ignite, burning is
  reported to FX, the timer auto-explodes after ~4 s and chain-detonates the
  neighbouring shipped barrel.
- **Shipped decal textures**: following `scripts/decals_subrect.txt`
  (`Impact.Concrete` -> `decals/concrete/shot1..5`, `EnergyBall.Impact` ->
  `decals/smscorch1..3`, generic scorch -> `decals/scorch1..3`) and the VMT
  conventions (`DecalModulate` multiplicative vs `$translucent` alpha,
  `$decalscale 0.10`, VTF straight alpha), the app loads the real VMT/VTF
  assets through `AssetDb`, decodes them to RGBA8, packs unique tiles into a
  padded RGBA8 atlas with half-texel UV insets, preserves per-variant
  world-space size (`VTF dimensions * $decalscale`, default 0.25 when absent)
  and blend mode, and selects a real variant per impact. The renderer uploads
  the packed atlas when its content digest changes and maps `(kind, variant)`
  UV rects through both alpha and multiplicative pipelines; the procedural
  atlas remains only as the content-less fallback. Evidence: synthetic GPU
  atlas UV/variant/blend probe; `HL2_DIR`-gated resolution test checks the
  concrete/smscorch/scorch source groups, UV bounds, world sizes, blend modes
  and real VTF alpha variation; a headless GPU probe renders the real atlas
  on a green wall (centre green 255 -> 75 at the bullet hole). Bounded decal
  pool/lifetime/depth/fade behavior is unchanged.
- **Limitations**: decal selection still uses the concrete `shot1..5` group
  for bullet-style weapons (pistol/SMG/shotgun/crossbow) because the combat
  event carries only coarse surface kind, not the hit surface material
  (wood/metal/glass shot groups are not selected yet); `CombatEvent::TargetHit`
  on NPCs/interactable props does not spawn decals; explosion scorch decals
  are not projected onto surfaces. Explosive barrels use fixed blast
  radius/damage constants (220/55) rather than per-entity `ExplodeRadius`/
  `ExplodeDamage` amounts, have no line-of-sight occlusion for blast damage,
  chain-detonate immediately without a fuse delay, and burning visuals are
  emitted-only (the prop model itself does not char/swap to a burned texture).

## 11. VGUI / UI overhaul evidence (wave-vgui, 2026-12-21)

- **VGUI core (`engine-ui::vgui`)**: original Rust implementation of Source
  `.res` layout parsing (`xpos`/`ypos`/`wide`/`tall` with start/`c`/`r`
  anchors, `%`, `fill`/`fill-parent`, optional `inset`, nested `controls`,
  control classification) and `ClientScheme.res` parsing (platform
  `[$WIN32]`/`[$X360]`/`[$DECK]` conditionals stripped, colour references,
  base settings, `yres`-ranged font variants resolved for the viewport
  height). `ab_glyph` rasterises shipped `resource/halflife2.ttf` and the
  shipped DejaVu face into per-size white-alpha atlases; the embedded 5x7
  bitmap font remains the deterministic fallback when content is absent.
- **Rendering**: `DrawList` now supports per-vertex gradient colours,
  arbitrary quad corners (rotated/scaled quads, lines), clip-rectangle
  stacking (polygon-clipped quads), and RGBA8 `UiTexture`s uploaded/cached by
  pixel hash in `UiRenderer` with one bind group per contiguous texture batch.
  Shipped `materials/vgui/...` VMT/VTF textures (title art, `vgui_bg`, HUD
  icons, chapter thumbnails) are loaded through `engine-assets` and fall back
  to procedural panel/button/glow textures.
- **Retained panels and input**: `PanelTree` provides panel/container,
  button, label, image, checkbox, slider, text entry, dropdown, list, frame,
  tabs, progress bar and scrollbar kinds with hover/pressed/click/drag/
  wheel/focus/Tab/keyboard navigation, z-order, ancestor clipping, opacity
  fades and event emission; unit tests cover hit-testing, clipping, sliders,
  lists, dropdowns, tabs, text entry, z-order and animation.
- **Screens**: main menu over the live background map (shipped title art or
  text fallback, VGUI buttons/focus/selection chevron, background gradient),
  chapter select (shipped `NewGameChapterPanel.res` preview layout + chapter
  thumbnails), map select with scrollbar/range, tabbed options
  (VIDEO/EFFECTS/HUD/AUDIO pages with sliders/checkboxes/dropdown, mouse
  slider fraction setting + keyboard adjust), pause menu, VGUI loading
  overlay (title art, map/phase, animated bar/sheen), VGUI console and error
  banner, and a VGUI chapter card. HUD keeps the existing `HudState` contract
  (crosshair, health, armor/battery, separate AUX power, ammo/clip/reserve,
  weapon, vehicle health/boost, objective, subtitle, prompt, toast, FPS,
  underwater/suit/flashlight/breather gating) with HL2-style panels/icons and
  `HudNumbers` TTF digits.
- **Settings**: options are grouped into pages with normalized slider
  fractions; added `hud`, `crosshair`, `viewmodel`, `volume` and `snd_mute`
  options wired live into the HUD/crosshair/viewmodel/audio paths. Settings
  serialise to a small key=value config persisted to the per-user config path
  (override with `SOURCE_RS_SETTINGS`), seeded with persisted values before
  CLI overrides.
- **Headless evidence**: `--ui-gallery <DIR>` renders deterministic
  `main/options/campaign/maps/pause/hud/loading.ppm` screens over a cleared
  scene without loading a map; `--menu --ui-screen <screen|all> --screenshot`
  renders the same screens over the live background map. Unit/GPU tests cover
  layout/scheme parsing, font atlases, panel tree input/focus/drag/wheel,
  menu/HUD/loading draw output, texture-clipped GPU quads, settings roundtrip
  and application, and `HL2_DIR`-gated probes for `ClientScheme.res`, shipped
  `.res` layouts, custom fonts and VGUI/HUD/chapter textures.
- **Limitations**: only the platform-neutral subset of Source VGUI control
  properties is interpreted (no sibling pinning constraints, animated
  materials, HTML/Menu controls, or full localization tables; `#GameUI_*`
  labels use a small built-in mapping); shipped `halflife2.ttf` is a symbol/
  numeric HUD face and is used only for `HudNumbers`/HUD digits while titles
  and labels use the shipped DejaVu face (closest practical substitute for the
  system Verdana/Tahoma families); chapter preview thumbnails are drawn as
  shipped without aspect cropping; VGUI screens are drawn immediately each
  frame from pure state rather than running a separate retained GUI thread.

## 12. Playtest fixes: dynamic collision, loading visibility/speed, audio latency (wave-playtest-fixes, 2026-12-22)

- **Dynamic collision + door/brush semantics**:
  - `engine-world::dynamic_brush_model_indices` now excludes all
    `func_door`/`func_door_rotating` models and all `func_brush` models (plus
    tracktrain/hinged-physbox descendants) from static scene/collision; the
    gameplay pass renders brush meshes, prop_door models and dynamic-parented
    child props at live entity transforms (disabled `func_brush` hidden).
  - `engine-entities` parses `prop_door_rotating` as `EntityState::Door` with
    `spawnpos`/`returndelay`/`distance`/axis semantics and keeps
    `DoorStateData::player_solid` (func_door Non-solid-to-Player/Passable flags
    clear player collision; prop doors remain solid).
  - `Gameplay::dynamic_colliders` carries OBBs (`DynamicBox` center/half
    extents/rotation/owner) for live solid doors, enabled `func_brush` boxes
    and the six train-interior slabs; `engine-world::sweep_oriented_box`
    implements hull sweeps with the static OBB plane clipper. Player movement,
    prop push-out clipping, support-snap validation and route probes use
    `GameplayCollision`; `PhysicsRuntime::sync_dynamic_colliders` recreates
    Rapier static colliders for moved/removed boxes so props and ragdolls
    collide with closed doors/train walls and cannot tunnel through static
    walls (CCD + player-push squeeze test).
  - Brush model leaf contents are classified with
    `engine_world::brush_model_is_player_solid` so MONSTERCLIP-only
    `func_brush` volumes (`*155/*156/*162`, NPC/turnstile clips) are never
    promoted to invisible player blockers; playerclip/grate boxes and the
    toggleable blockers still collide.
  - Evidence (`HL2_DIR`-gated): new
    `real_map_trainstation_01_dynamic_doors_brushes_and_room_routes` reports
    15 solid doors (9 `prop_door_rotating` colliders), 10 passable/non-solid
    doors (razor gate, `*93..*95`, six player-non-solid locker doors); all four
    named prop doors block closed, refuse locked Open, unlock/open to a
    passable sweep, and block again after Close; `route_walk` crosses the
    introom and Barney doorways (28 and 53 ticks, 0 unstuck lifts); authored
    `StartDisabled` states and runtime Enable/Disable collision toggles pass
    for blocker/blocker_2/cage clips while the monsterclip hallway clip adds no
    player collider. Synthetic tests cover rotated OBB sweeps and fast/squeezed
    props against static walls and a synced dynamic door. Existing
    `d1_trainstation_01` route/AIN probe still passes (spawn 251u/418 ticks,
    turnstile 144u/98 ticks, vertical links +55.8/+47.8/-40.2u, 4 doorway +
    4 plaza probes, prop push 3.3u moved in 29 ticks); train-intro exit and
    turnstile gameplay tests pass with the dynamic collider set.
- **Loading visibility / focus**: `render_allowed` keeps drawing the loading
  overlay when the window is visible but unfocused (Alt-Tab), pauses rendering
  when occluded/minimized, and `about_to_wait` continues polling/ticking the
  worker load every 33 ms while rendering is paused (clearing a stale redraw
  pending guard on resume) so progress and completion are current when the
  window reappears. Unit test covers the focus/occlusion/minimize gates.
- **Loading speed**: independent model parsing/texture resolution now runs in
  worker threads while preserving palette insertion order/determinism:
  `spawn_prop_dynamics` model cache, `spawn_static_props_enhanced` distinct
  model/skin LOD preload, `spawn_detail_models` model cache,
  `Gameplay` static NPC/dynamic world/NPC skinned + held-weapon model batches,
  `InteractRuntime` real prop model batch, and `wire_textures` distinct
  material resolutions. Per-instance map lighting is cached by
  `(instance slot, origin)` so stationary props/doors/NPCs do not re-walk the
  BSP leaf tree/world-light list every render frame. (See section 8 for the
  prior phase baseline.)
- **Benchmark evidence**: same `release-fast`-equivalent build (release opts,
  LTO off, 16 CGUs) for baseline `b055689` and this branch, headless
  `d1_trainstation_01` (`HL2_DIR` set), sequential runs on an idle host:
  - `--benchmark-sim-frames 1 --no-audio` (full textures): baseline load
    complete `3118.1/3308.9 ms`, peak memory `2002.7/2001.7 MB`, one-frame sim
    avg `5.579/5.383 ms` (`gameplay 2.886/2.679 ms`, `render-build
    2.620/2.632 ms`, `instances 211`). Branch: load complete
    `1892.6/1893.7 ms`, peak memory `2027.6/2027.8 MB`, one-frame sim avg
    `2.769/2.746 ms` (`gameplay 2.641/2.620 ms`, `render-build 0.050 ms`,
    `instances 240`, `dynamic_world=64` with 17 brush meshes / 16 prop models
    vs baseline `dynamic_world=32` with 5/9). Static props `139.5/152.9 ms ->
    103.1/96.8 ms`; material/texture `load+trace 2534.5/2678.9 ms ->
    1513.0/1503.4 ms`.
  - `--benchmark-sim-frames 120 --no-textures --no-audio`: baseline load
    complete `1854.1 ms`, peak `816.2 MB`, avg `5.520 ms` (`181.2 fps`;
    `gameplay 2.717 ms`, `render-build 2.685 ms`). Branch: load complete
    `1519.2 ms`, peak `888.4 MB`, avg `2.917 ms` (`342.9 fps`; `gameplay
    2.699 ms`, `render-build 0.074 ms`).
  - Full-texture load peak memory is comparable (`+~26 MB` for the added live
    door/brush/prop instances); `--no-textures` peak rises `+72 MB` for the
    additional dynamic models/children. Absolute timings vary with shared host
    load; the simulation-phase delta comes from caching static map lighting.
- **Audio latency / delayed G-Man lines**: cpal output requests a short fixed
  buffer (~5 ms, bounded 128..1024 frames) with default-config fallback;
  stereo WAVs at the output rate take a direct copy fast path; and
  `AudioSystem::new` warms the decoded cache for the four G-Man opening WAV
  aliases on a background thread so the first story line does not stall on
  WAV decode. Intro camera/timing remains unchanged. Unit test covers the
  decode fast path; existing content-gated audio tests still resolve/decode
  the shipped G-Man/soundscript assets offline.
- **Release launch**: `.cargo/config.toml` adds `run-release-fast` backed by a
  `release-fast` profile (release optimizations, LTO off, 16 CGUs) for quick
  local playtests/benchmarks; shipped release remains `cargo build --release`.
  `README.md`/`docs/PACKAGING.md` document release vs fast-release vs debug
  launches and the per-profile env override equivalent;
  `cargo run-release-fast -- --help` verified with the local target directory.
- **Validation**: `cargo fmt --all -- --check` clean; `cargo clippy -q
  --workspace --all-targets -- -D warnings` clean; `cargo test --workspace
  --exclude source-rs` passed with `HL2_DIR` set; `cargo test -p source-rs --
  --test-threads=1` passed all 213 tests in 636.80s with `HL2_DIR` set.
- **Residual limitations**: dynamic `func_brush`/door collision uses one OBB
  around the brush/model AABB (fine for rectangular doors/clips, approximate
  for unusual non-box brush shapes); NPC movement collision still uses the
  static `PropAwareCollision` path (dynamic door/brush boxes are enforced for
  the player and Rapier props/ragdolls, not yet for AI pathing); ajar
  `spawnpos 3` prop doors start closed; real audio-device latency/underrun
  behavior and visual animation smoothness under a minimized/occluded desktop
  cannot be measured headlessly—the loading gates/worker polling and decode
  paths are covered by tests and code inspection.