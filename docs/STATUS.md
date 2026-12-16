# STATUS — autonomous session summary

**Status:** living document
**Last updated:** 2026-12-16 (W2/W3/W3b/W4 visual wave merged)
**Purpose:** what changed, what it measures, what is still wrong.

---

## 1. Where the project stands

| Area | State |
|---|---|
| Phase 1 viewer (M0–M7) | done, committed, CI green on Win/Linux/macOS |
| M7b fidelity | W1 lighting, sun/tonemap, water, overlays, collision, **W2** HDR lightmaps/fog, **W3** envmaps/phong, **W3b** 3D skybox, **W4** particles/sprites done |
| Phase 2 (playable HL2) | planned only (`ROADMAP_PHASE2.md`, `PHASE2_AI_ANIM.md`); no code |

### 2026-12-16 visual wave (W2/W3/W3b/W4)

| Wave | Landed | Notes / remaining |
|---|---|---|
| **W2** (`4fbcc71`) | HDR LIGHTING_HDR lump preferred (RGBM ×6, all styles × intensities), default `LightingMode::Linear` and `DEFAULT_LIGHTMAP_SCALE = 1.0`, no upper light clamps; unified P7 fog (`scene_common.wgsl`: squared factor, linear mix, `$nofog`, additive-black) | Runtime lightstyle animation loop and bumped 4-slice shading still missing; default HDR-linear is darker indoors until auto-exposure (P22) |
| **W3** (`c0d6b96`) | BSP-pakfile cubemaps → cube textures (`engine-assets/cubemap.rs`), `$envmap*` grading/masks/fresnel, `$phong*` specular, half-Lambert; props use normal·sun and ambient-cube-only vertex light (`06d6504`) | Pakfile ZIP reader supports stored entries (all shipped HL2 maps); `.hdr` cubemaps fall back to 8-bit; envmap mask transforms and bump perturbation missing; phong uses env_sun only |
| **W3b** (`d516bf6`) | `sky_camera` extraction via leaf area/LEAFFACES, world geometry moved into `SkyDesc.chunks`, scaled-camera 3D sky prepass with 2D fallback, sky fog (`d540c79`) | 3D-sky static props/brush entities/detail sprites not extracted; sky shader has no envmap/phong path; `sky_camera` own fog keys/`fogcolor2` unused |
| **W4** (`7049b64`) | `engine-particles`: PCF/DMX parser, deterministic sim, VTF sheet frames; dynamic sprite-card renderer pass; app spawns `info_particle_system`, `env_steam`/`env_smoke`/`env_smokestack`/`env_fire`/`env_spark`, `env_sprite`/`env_glow`; CLI `--no-particles`, `--no-sprites`, `--particle-time` (`c106e5b`) | Pakfile PCFs not searched; no entity I/O triggering (only start-active); `.spr` without VMT skipped; sprites frame 0 only; rare PCF modules and parented transforms ignored |

**Test/CI:** workspace tests green, `clippy -D warnings` clean, `fmt` clean at every commit.
GPU tests are serialized by a global guard (parallel device creation livelocks).

## 2. What landed in this session (M7b)

| Change | Evidence |
|---|---|
| **W1 lighting**: `AmbientCube::directional` with `n_i^2` weights; per-vertex prop light from rotated MDL normals | coast 134,861 verts / 198 chunks lit; station 354,449 / 368; tint luminance coast 0.169 vs station 0.0385 (4.4×) |
| **Tint contract**: `MeshChunk.tint` + `vertex_light`; renderer multiplies texel by vertex light | GPU: light 0.2 → output 0.202; per-vertex 0.5 vs 1.0 → 0.52/0.98 |
| **Diffuse curve plateau removed** | GammaSpace L=0.5/scale2 renders byte 187 (was 128); L=1.0 → 254 |
| **Sun disc** (`env_sun`) | coast direction (0.520,0.742,0.423), colour (0.5,0.478,0.418); size is a sprite scale → 1.2° disc |
| **Exposure/tonemap** | `env_tonemap_controller` params; exposure clamped 0.1–10 before encode |
| **Water P18** | 3-wave procedural normals, sky-cube reflection + Schlick fresnel, height fog, distance LOD; steep R0.85/G0.11 vs grazing R0.34/G0.65 |
| **Sky seam fixed** | up/dn face bases were transposed; half-texel inset; labelled-cube tests |
| **Terrain blend** | 19 coast chunks / 7,515 verts from paint alpha; 8 `WorldVertexTransition` materials resolve `$basetexture2` |
| **Prop collision** | 181 convex OBBs (was 106k triangles); 4.9 µs/sweep; ship deck 1041–1047; wedge position free 8/8 |
| **Tool/overlay filtering** | trigger/invisible/clip faces and overlays on them are skipped |
| **Sprite audit** | mapping/UV/units were correct; flowers are real redgrass seed-heads on unblended sand; rect bounds hardened |
| **Cubemap data** | lump 42 + names + pakfile access; **all cubemaps live in the BSP PAKFILE** (79/70 per map), 0 in VPKs |
| **Gap inventory** | `FEATURE_GAP.md`: 40 missing/partial items, 4 waves, ~48 plan-days |
| **Harness v2** | PNG views, diff heatmap, region metrics, batch mode, manifest, pose exposure/sky options |

## 3. Known wrong / still missing (ranked)

1. **Tonemap / post**: fixed exposure only; no auto-adaptation/histogram (P22), bloom (P23), colour-correction LUT (P24). New HDR-linear default reads darker indoors until P22.
2. **Detail textures (P9), bump normals / ssbump (P10), self-illum (P14)** — large remaining material-fidelity gaps.
3. **Refract materials (P19)** (`$refract` glass) and **HDR sky** `$hdrcompressedtexture` (P20).
4. **3D-sky static props / brush entities** not extracted; **skybox shader** lacks envmap/phong parity.
5. **Prop LOD0 only**; `.phy` hulls not used (OBB trade-off: ship interiors solid); `.vhv` baked prop lighting (P5) and dynamic world lights (P6) missing.
6. **Camera-facing grass** (P29) — detail sprites still static upright quads; tint discarded.
7. **Water**: no planar reflection RT, no normal map, no flowmap.
8. **Sun**: no bloom/halo; disc is a soft dot.
9. **Sprites/particles**: no entity I/O triggering, `.spr` frame animation, pakfile PCF lookup, parented control points.
10. **Detail sprite density/scale** may still differ from retail; requires pose comparison.
11. **Viewer starves the desktop while open (perf/power TODO, reported 2026-12-16):** with the viewer running, the
    user's machine felt sluggish — Steam downloads dropped to ~2 MB/s and agent shell commands slowed; closing the
    viewer restored normal behaviour. Suspect an unthrottled redraw/render loop (continuous `request_redraw`,
    present mode / vsync, per-frame CPU work, or GPU contention). M8 item: measure idle/active CPU+GPU usage and
    fps, cap frame rate (including when unfocused/minimized), verify vsync/present mode, avoid busy-waiting, and
    make the viewer polite to the rest of the desktop. Visuals still take priority; investigate before public
    release / M8 sign-off.

## 3b. Old note (resolved by 2026-12-16 wave)

Envmap reflections (P11/P12), 3D skybox world geometry (P21), particles/sprites (P17/P31/P32) and HDR lightmaps (P1) landed - see §1 table.

## 4. Next waves (queued)

| Wave | Items | Crates |
|---|---|---|
| W5 | Auto-exposure (P22) + bloom (P23) + colour-correction LUT (P24) | engine-render, engine-assets, app |
| W6 | Detail textures (P9) + bump normals/ssbump (P10) + self-illum (P14) | asset-vmt, engine-core, engine-world, engine-render |
| W7 | Refract (P19), HDR sky (P20), 3D-sky props, camera-facing grass (P29), water planar reflection | engine-render, engine-world, app |
| W8 | Prop `.vhv` (P5), dynamic world lights (P6), skins (P25), movers (P30) as needed | engine-assets, asset-mdl, engine-world, app |
| W9 (landed 2026-12-16) | **Audio:** `engine-audio` (cpal + symphonia; WAV/MP3/OGG decode, deterministic mixer, soundscript + soundscape parse); app audio director maps combat/impact/NPC/doors/ambient/pickup/G-Man events to HL2 sounds; console `volume`/`snd_mute`/`snd_restart`/`play`/`voice`/`gman`, `--no-audio` | new audio crate + engine-assets + app |
| W10 (later) | **Post-processing + materials wave (after current gameplay agents):** auto-exposure, bloom, colour-correction LUT; detail textures, bump/normal/ssbump, self-illum, refract; texture pipeline (mips/HDR), sprite/decal completeness | engine-render, engine-assets, engine-world, app |

## 7. User playtest feedback — follow-ups (2026-12-16 evening)

1. **Stuck in `d1_canals_01`:** player got stuck in multiple places on the first canals map (brush/collision/prop geometry or dynamic prop colliders). Investigate spawn/tunnel/warehouse paths, add unstuck/regression probes for the reported areas.
2. **Helicopter/chopper sound too loud:** `chopper_flyby_*`/ambient sound events in canals are far too prominent. Rebalance vehicle/NPC loop/event volume + distance attenuation (audio follow-up).
3. **Viewmodel sway/bob/inertia:** HL2 weapon viewmodels move with physics-like sway/lag/bob when turning/moving; our viewmodel is rigid with fixed projection/once-played sequences. Add camera-motion-driven bob/sway/lag/landing/recoil blend layers (animation/viewmodel follow-up).
4. **Physics barricades/barrels pop upward when shot + broken wood models:** shots launched wooden barricades/barrels upward rather than reacting naturally; when barricades break, HL2 swaps to shipped broken-wood/broken-crate model files (e.g. models/props_c17 / props_junk broken variants) instead of the whole prop flying away/vanishing. Fix impulse distribution (avoid vertical pop), use real broken model assets + debris/cleanup, preserve working collision until break.
5. Agent note: the three late agents (`wave-story-weapons`, `wave-physics-npc`, `wave-campaign-props`) errored once on provider authentication and were retried from their worktrees; partial work remains to be merged as they finish.

## 5. How to verify on return

```powershell
$env:HL2_DIR="D:\SteamLibrary\steamapps\common\Half-Life 2"
cargo run -p source-rs -- --map d2_coast_01
cargo run -p source-rs -- --map d1_trainstation_01
cargo x golden run --poses poses --goldens goldens   # goldens local only
```

Record goldens with `cargo x golden record --pose poses/coast_bridge.pose --out goldens`
and run the printed command; `golden view` writes PNGs + diff heatmap + region report.
