# STATUS — autonomous session summary

**Status:** living document
**Last updated:** 2026-12-13 (overnight session, user away)
**Purpose:** what changed while unattended, what it measures, what is still wrong.

---

## 1. Where the project stands

| Area | State |
|---|---|
| Phase 1 viewer (M0–M7) | done, committed, CI green on Win/Linux/macOS |
| M7b fidelity | W1 (lighting) + sun/tonemap + water + overlays + collision done; envmaps/3D sky/particles/HDR remain |
| Phase 2 (playable HL2) | planned only (`ROADMAP_PHASE2.md`, `PHASE2_AI_ANIM.md`); no code |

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

1. **Envmap reflections** (glass/metal) — data parsed, no consumer; needs `AssetDb` pakfile path + renderer sampling.
2. **3D skybox** — `sky_camera` scaled view; extraction needs a leaf-graph partition.
3. **Particles** (steam/fire/smoke) and sprites-cards — none.
4. **HDR lightmaps** — LDR+style0 only; HDR lump decode with float pages unstarted.
5. **Prop per-vertex light is applied per vertex but geometry still uses render LOD0**; `.phy` hulls not used (OBB trade-off: ship interiors solid).
6. **Camera-facing grass** — sprites are static upright quads; edge-on at some angles.
7. **Water**: no planar reflection RT, no normal map, no flowmap.
8. **Sun**: no bloom/halo; disc is a soft dot.
9. **Tonemap**: fixed exposure only; no auto-adaptation/histogram, no bloom, no color-correction LUT.
10. **Detail sprite density/scale** may still differ from retail; requires pose comparison.
11. **Viewer starves the desktop while open (perf/power TODO, reported 2026-12-16):** with the viewer running, the
    user's machine felt sluggish — Steam downloads dropped to ~2 MB/s and agent shell commands slowed; closing the
    viewer restored normal behaviour. Suspect an unthrottled redraw/render loop (continuous `request_redraw`,
    present mode / vsync, per-frame CPU work, or GPU contention). M8 item: measure idle/active CPU+GPU usage and
    fps, cap frame rate (including when unfocused/minimized), verify vsync/present mode, avoid busy-waiting, and
    make the viewer polite to the rest of the desktop. Visuals still take priority; investigate before public
    release / M8 sign-off.

## 4. Next waves (queued)

| Wave | Items | Crates |
|---|---|---|
| W2 | HDR lightmap pages (float) + curve calibration | engine-world, engine-render |
| W3 | envmap sampling/grading + `$phong`/half-lambert | engine-assets, engine-render, app |
| W3b | 3D skybox extraction | engine-world, engine-render |
| W4 | particles/sprites-cards, bloom, LUT, bones/skins | new crate + engine-render |

## 5. How to verify on return

```powershell
$env:HL2_DIR="D:\SteamLibrary\steamapps\common\Half-Life 2"
cargo run -p source-rs -- --map d2_coast_01
cargo run -p source-rs -- --map d1_trainstation_01
cargo x golden run --poses poses --goldens goldens   # goldens local only
```

Record goldens with `cargo x golden record --pose poses/coast_bridge.pose --out goldens`
and run the printed command; `golden view` writes PNGs + diff heatmap + region report.
