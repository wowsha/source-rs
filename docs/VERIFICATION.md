# Verification log

**Status:** draft v0.1
**Owner:** orchestrator (planning session)
**Last updated:** 2026-12-13
**Purpose:** Facts that were checked against shipped bytes or reference source during
planning, with the evidence and a reproduction command. Docs cite this file instead of
re-arguing. Anything not listed here is a claim with a confidence marker in its own doc.

Authorities: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website.

---

## V1. Content install layout

| Fact | Value | Evidence |
|---|---|---|
| Game build | Half-Life 2 (20th Anniversary), Source 1 | install tree at `$env:HL2_DIR` |
| Content roots | `hl2`, `hl2_complete`, `episodic`, `ep2`, `lostcoast`, `hl2mp`, `platform` | directory listing |
| Maps | loose `hl2\maps\*.bsp`, not VPK-packed — 79 files: 76 × BSP v20, 2 × BSP v19 (`intro.bsp`, `credits.bsp`), 1 × 0 bytes | directory listing + header scan |
| Largest map | `d3_citadel_02.bsp` ≈ 86,920,996 B | directory listing |
| Broken map | `d2_coast_02.bsp` is **0 bytes** | directory listing — must fail gracefully |
| Archives | **VPK v2** (verified: all `*_dir.vpk` headers report version 2), multi-chunk (`hl2_textures_000..011.vpk`, `hl2_misc_*`, `hl2_sound_*`); v1 layout also supported by the reader | binary header + tree-size arithmetic |
| SDK tools present | `bin\vbspinfo.exe`, `vpk.exe`, `bsppack.exe`, `studiomdl.exe`, `vtex*.dll` | directory listing |

## V2. BSP container

Verified on `hl2\maps\d1_trainstation_01.bsp`:

| Fact | Value |
|---|---|
| Magic / version | `VBSP` / **20** in 76 maps, **19** in `intro.bsp`/`credits.bsp` (same container, older lumps) |
| Lump directory | 64 entries × 16 B (offset i32, length i32, version i32, 4 B unused) |
| `LUMP_GAME_LUMP` index | **35** (off 23,150,976; len 84,666; ver 0) |

Reproduce:

```powershell
$p="$env:HL2_DIR\hl2\maps\d1_trainstation_01.bsp"
$fs=[IO.File]::OpenRead($p); $br=[IO.BinaryReader]::new($fs)
[Text.Encoding]::ASCII.GetString($br.ReadBytes(4)); $br.ReadInt32()   # VBSP, 20
# then 64 × (i32 off, i32 len, i32 ver, i32 pad)
```

## V3. Game lump IDs are legacy in HL2 (important)

HL2 maps ship **`prps`/`prpd`**, not the `sprp`/`dprp` named in SDK 2013
`gamebspfile.h`. Same payloads, older 4CCs.

| 4CC | Version | Meaning | Modern name |
|---|---|---|---|
| `prps` | 6 | static props | `sprp` |
| `prpd` | 4 | detail props + detail sprites | `dprp` |
| `tlpd` | 0 | detail-prop lighting, LDR | `dplt` |
| `hlpd` | 0 | detail-prop lighting, HDR | `dplh` |

Observed on `d1_trainstation_01.bsp`:

```
prpd v4  off=23151044 len=52756
tlpd v0  off=23203800 len=4      (count 0)
hlpd v0  off=23203804 len=4      (count 0)
prps v6  off=23203808 len=31834
```

### V3.1 `prps` v6 layout — proven by exact arithmetic

```
u32 dictEntries                       = 86
dictEntries × 128-byte name strings    fixed-width, null-padded (NOT a packed blob)
u32 leafCount                          = 807
leafCount × u16
u32 propCount                          = 300
propCount × 64-byte records            (StaticPropLumpV6_t)

4 + 86*128 + 4 + 807*2 + 4 + 300*64 = 31834   ← exactly the lump length
```

Name table begins at +4 and repeats every 128 B (`models/props_trainstation/Ceiling_Truss001a.mdl`,
`...prison_lamp001b.mdl`, `...BenchOutdoor01a.mdl`, …). A packed string-blob parse
misreads this lump — the 128-byte stride is mandatory.

Decoded `prop[0]`: origin `(-4208.07, -2331.99, 590.0)`, angles `(0, 90, 0)`, propType 0,
firstLeaf 0, leafCount 2, solid 6, flags 16, skin 0 — sane for a ceiling truss.

### V3.2 `prpd` v4 layout — proven by exact arithmetic

```
u32 modelDictCount                     = 0
modelDict × 32 B
u32 spriteDictCount                    = 7
spriteDict × 32 B
u32 detailPropCount                    = 1010
detailPropCount × 52-byte records

4 + 4 + 7*32 + 4 + 1010*52 = 52756    ← exactly the lump length
```

So this map's ground clutter is **1010 sprite detail props** and zero model details.

### V3.3 Sub-lump placement and detail lighting

| Fact | Value | Evidence |
|---|---|---|
| Sub-lump payload location | **Inside** lump 35's declared range, contiguous after the directory header; last sub-lump ends exactly at `lumpStart + lumpLen` | `d1_trainstation_01`: 68 + 52,756 + 4 + 4 + 31,834 = 84,666 = lump length |
| `fileofs` base | Absolute from file start | first entry 23,151,044 = 23,150,976 + 68 |
| `tlpd`/`hlpd` | Not always stubs: `u32 count` + `count × 5-byte` records (`ColorRGBExp32` + `u8 style`, SDK `DetailPropLightstylesLump_t`) | `d1_canals_03.bsp` `tlpd` len 24 = 4 + 4×5; empty (len 4) in 21/22 maps |
| Presence | `tlpd` non-empty in 57/78 maps, `hlpd` in 56/78 | all-map census |

## V4. Player movement constants (SDK 2013)

| Fact | Value | Evidence |
|---|---|---|
| Jump impulse, HL2 | **160.0 u/s**, `// approx. 21 units` | `src/game/shared/gamemovement.cpp:2433-2435` (`#if defined(HL2_DLL) || defined(HL2_CLIENT_DLL)`, `Assert(GetCurrentGravity() == 600.0f)`) |
| Jump impulse, non-HL2 | 268.3281572999747 u/s (800 g / 45 u) | same file, `:2437-2438` |
| Jump height macro | `GAMEMOVEMENT_JUMP_HEIGHT 21.0f` u | `src/game/shared/gamemovement.h:24` |
| Single-player jump boost | 50% of forward speed (10% while sprinting or ducked), `maxClients == 1` | `gamemovement.cpp:2466-2477` |
| Walk / normal / sprint | `hl2_walkspeed 150`, `hl2_normspeed 190`, `hl2_sprintspeed 320` | `src/game/server/hl2/hl2_player.cpp:86-88` |

Implication: HL2's jump is a ~21 u hop, not 54 u. Reach onto taller ledges comes from the
crouch hull shrink and the forward boost, not from jump height. `PLAYER.md` is correct;
this entry exists because the number is counter-intuitive.

Pending in-game confirmation on the 20th-anniversary build (`cl_showpos` z-max on a jump):
log it here when measured.

## V4b. Texture coordinates: width/height types and the `w` offset

| Fact | Value | Evidence |
|---|---|---|
| `dtexdata_t` is 32 B: `reflectivity f32[3]`, `name_index i32`, `width/height/view_width/view_height` **i32** | not u16 | FORMATS §2.6; SDK `dtexdata_t`; noclip reads at 0x10/0x14 as u32 |
| UV needs the vector `w` term | `u = dot(pos, S.xyz) + S.w` (same for T) | FORMATS §3.4; noclip `calcTexCoord` |
| How often `w != 0` | **2,728 of 2,873** trainstation texinfos | agent census, 2026-12-13 |

Consequence: dropping `+ w` corrupts almost every texture; treating width/height as u16
misreads the struct by 8 bytes.

## V4c. Asset search precedence

| Fact | Value | Evidence |
|---|---|---|
| Intra-mount order | VPKs are searched **before** loose files; loose is the fallback | `hl2/gameinfo.txt` `SearchPaths` block; `FORMATS.md` §8.3 |
| Pack order | `hl2_lv` → `hl2_sound_vo_english` → `hl2_pak` → `hl2_textures` → `hl2_sound_misc` → `hl2_misc` → `platform_misc` → loose `hl2`, loose `platform` | same |
| Cross-mount | later mounts win (`hl2` < `platform` < `episodic` < `ep2` < `lostcoast`) | implementation choice, documented in `engine-assets` |
| BSP PAKFILE | wins over everything for that map | `FORMATS.md` §13 |

`engine-assets` has a regression test for the VPK-beats-loose rule; the earlier draft had it
inverted (my brief, not the docs).

## V4d. Synthetic cubemap texdata names

| Fact | Value | Evidence |
|---|---|---|
| Shape | `maps/<map>/<base>_<x>_<y>_<z>`, coords are `i32` (negative allowed) | dumped 305 synthetic names from `d1_trainstation_01` TEXDATA |
| `<base>` is a real material | e.g. `maps/d1_trainstation_01/metal/metalwall063a_-10432_-13632_-1403` → `metal/metalwall063a` | same dump |
| Retargeting result | 215/216 synthetic chunks resolve; textured chunks 126/342 → **341/342** | app run, 2026-12-13 |
| Visual check | floor tiles, benches and gate render correctly; no z-fighting at spawn | PPM → PNG inspection |

## V4e. Collision and movement numbers (measured)

| Fact | Value | Evidence |
|---|---|---|
| Source 1 has no clipnode lump | lump 9 is `OCCLUSION` (216 B, v2, count 3) | `d1_trainstation_01` |
| Collision source | brushes: `PLANES`/`BRUSHES`/`BRUSHSIDES` + leaf→brush mapping; 2,618 solid brushes | `engine-world::collision` |
| Build / sweep cost | ~162 ms build (debug), ~10.8 µs/sweep | 100-rep mean |
| Spawn down-sweep | fraction 0.0248, normal (0,0,1), floor top z=−32 | real map |
| Ground speed | 190.0 exact (150 / 320 tiers) | synthetic 120 Hz sim |
| Jump apex | 20.67 u vs 21 nominal (−1.6 %) | same |
| Step-up | 16 u traversed, 20 u blocked | same |
| Air-strafe | +15.83 u/s per step at wishdir ⊥ velocity | same |
| Determinism | 300-step script twice → bit-identical | same |

## V4f. M7 world facts (measured)

| Fact | Value | Evidence |
|---|---|---|
| Water tag | shipped water uses `SURF_WARP 0x8`, not `SURF_WATER 0x20` (zero faces set 0x20) | canals census |
| Water geometry | canals 26 faces / 98 tris; trainstation 0 | `WorldStats` |
| Fog | master spawnflag wins; trainstation `fog_gman` black 2000→8000; canals warm (1.0, 0.81, 0.55) 2048→30000 | entities |
| Overlays | trainstation 22 overlays / 253 tris; canals 2 / 12 | `doverlay_t` projection |
| Sky base | trainstation `sky_day01_01`; canals `sky_day01_04`, sky_camera scale 1/16 | worldspawn + `sky_camera` |
| 3D sky | not identifiable from `LEAF_FLAGS_SKY` (6,899 faces; PVS of sky_camera leaf = 1 leaf) | defer to leaf-graph partition |
| Terrain collision | coast 10,592 triangles; F2 replay from z=900 lands z≈545 vs brush 256 | displacement tessellation |

## V5. The 2D sky is never fogged

| Fact | Value | Evidence |
|---|---|---|
| `Sky` shader disables fog | `SET_FLAGS( MATERIAL_VAR_NOFOG )` | `src/materialsystem/stdshaders/sky_dx9.cpp:33` |
| Pixel shader returns no fog | `PIXEL_FOG_TYPE_NONE`, comment *"This is never fogged."* | `stdshaders/sky_ps2x.fxc:25-26` |
| HDR sky variant | same `NOFOG` flag | `stdshaders/sky_hdr_dx9.cpp:44` |
| 3D skybox | ordinary geometry; fogged with the `sky_camera`'s fog state | `WORLD.md` §8.2 |

Consequence: horizon haze is authored into sky textures; the map's fog colour is tuned to
meet the sky, not blended into it. Any "sky-fog factor" is a divergence, not parity.

## V6. Reference checkouts (pinned)
| Ref | SHA | License | Local path |
|---|---|---|---|
| noclip.website | `2cebac2a5d1d7c44535397a14f51e764ca823767` | MIT | `ref/noclip` |
| source-sdk-2013 | `80092f45d567dd680e798f1f9245e719f5fe2155` | SDK license, spec-only | `ref/source-sdk-2013` |

Both gitignored, never vendored or built. See `NOTICE`.

---

## Pending checks

| # | Check | Why it matters | How |
|---|---|---|---|
| P1 | Do `ep2`/`episodic`/`lostcoast`/`portal` maps use `prps`/`prpd` or `sprp`/`dprp`? | v1.1 content support | run the V3 dump per content root |
| P2 | 20th-anniversary jump apex vs SDK 2013 (160 / 21 u) | feel parity | `sv_cheats 1; cl_showpos 1`, record z-max |
| P3 | Is the 400-prop cap / `prps` v6 universal on HL2 maps? | parser branching | census across `hl2\maps` (FORMATS.md §6A reports 78 maps) |
| P4 | Lightmap HDR path actually used by 20th-anniversary `mat_hdr_level` default | M3 colour pipeline | dump `LIGHTING_HDR` presence + in-game `mat_hdr_level` |
