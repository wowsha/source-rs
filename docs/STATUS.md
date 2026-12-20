# STATUS - autonomous session summary

**Status:** living document
**Last updated:** 2026-12-20 (vehicles slice landed)
**Purpose:** what changed, what it measures, what is still wrong.

---

## 1. Where the project stands

| Area | State |
|---|---|
| Phase 1 viewer (M0-M7) | done, committed, CI green on Win/Linux/macOS |
| M7b fidelity | W1 lighting, sun/tonemap, overlays, collision, **W2** HDR lightmaps/fog, **W3** envmaps/phong, **W3b** 3D skybox, **W4** particles/sprites done |
| UI / shell | main menu over live `background01..07` maps, map select, options, pause, HUD, developer console, M8 frame pacing/vsync/focus pause |
| Interactables | physics props, auto-collect pickups, hold-E stations, loot crates, breakables with shipped chunk debris, runtime breakable-brush collision disabling + static chunk hiding, `trigger_changelevel` transitions with landmark landing |
| Physics / NPCs | `engine-physics` (Rapier 3D, Hammer units): static brush/terrain/prop collision, `.phy` hull world, dynamic props, ragdolls, gravity gun (slot 6); 13-class `engine-ai` roster with allies, turrets, flying manhacks and `NpcAnimator` |
| Vehicles | `engine-vehicle`: deterministic jeep/airboat simulation (land/slope/water, boost, health, seats, swept dynamic prop/NPC collisions with momentum exchange, visual suspension/hover tilt); `app/vehicle.rs` spawns map entities, loads shipped buggy/airboat MDLs, enter/exit with safe dry-ground/ring exit + chase camera/HUD health-boost meters/F2/F4 + soundscript events, routes prop impulses/breakable damage/NPC hurt/knock/ragdoll and destruction blasts through existing physics/interact/NPC paths, content probes on `d2_coast_01` and `d1_canals_07` (`docs/VEHICLES.md`) |
| Animation / audio | `engine-anim` MDL studio tables + GPU skinning, animated weapon viewmodels with spring sway/bob/inertia, `engine-audio` (cpal/symphonia, 3D mixer with optional per-voice occlusion, soundscripts/soundscapes with `playrandom` one-shots + positional layers, talker/response rules + `sentences.txt` parser, citizen gender placeholders, ambient_generic volume/flags/fades) |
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
| **Vehicle polish** | `wave-vehicle-polish` | Swept vehicle-vs-dynamic prop/NPC collisions with inelastic momentum exchange, prop pushing via existing Rapier bodies + breakable damage at speed, NPC hurt/knock + ragdoll event path, high-speed no-tunneling, impact damage/damping; deterministic suspension pitch/roll/heave + airboat hover bob/tilt in model transform; HUD vehicle health/boost meters; destruction radial explosion through shared physics/NPC/player blast path; safe exit dry-footing + ring bank search with open-water/air refusal and forced destruction ejection; synthetic + `d2_coast_01`/`d1_canals_07` probes (`docs/VEHICLES.md`). APC/crane classes, wheel animation and map-template airboat relocation remain. |
| **Docs cleanup** | `ca37da7` | Generic documentation without machine-specific paths or operational notes |

**Test/CI:** workspace tests green, `clippy -D warnings` clean, `fmt` clean at every commit.
GPU tests are serialized by a global guard (parallel device creation livelocks).

## 2. Verification on return

```powershell
$env:HL2_DIR = "<path to Half-Life 2>"
cargo fmt --all -- --check
cargo clippy -q --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -q -p source-rs -- --width 1600 --height 900            # main menu
cargo run -q -p source-rs -- --map d1_trainstation_01             # direct map
cargo run -q -p source-rs -- --map d1_trainstation_01 --skip-intro
cargo x golden run --poses poses --goldens goldens                # local goldens only
```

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
4. **Sky / water**: `$hdrcompressedtexture` HDR sky (P20), 3D-sky static
   props/brush entities, water planar reflection RT and flowmap alignment.
5. **Props / lighting**: `.vhv` baked prop vertex lighting, static-prop LOD
   chunks, `prop_dynamic`/detail-prop models, `infodecal` decals and
   DecalModulate are landed; dynamic top-4 world lights (P6), specialty
   shaders (P15) and minor prop-detail edge cases remain.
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
   map-template airboat relocation.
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
| W11 | HDR sky (P20), 3D-sky props, water planar reflection/flowmap, prop LOD / `.vhv` / dynamic world lights, lightstyle animation | engine-assets, engine-world, engine-render, app |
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
