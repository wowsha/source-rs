# Source Engine On-Disk Formats — Map Viewer (Phase 1)

Status: draft v0.1
Owner: formats agent
Last updated: 2026-12-13
Scope: Reading shipped Half-Life 2 (20th Anniversary, Source 1) data for a Rust + wgpu first-person BSP map viewer; no writing of Valve-format files.
Provenance: Inspected `$env:HL2_DIR` on disk — `hl2\maps\*.bsp` lump directories, `bin\vbspinfo.exe` output, `hl2\*.vpk` directory trees and sampled VTF/VMT/MDL payloads, `hl2\gameinfo.txt`; cross-checked Valve's public `source-sdk-2013` headers (`bspfile.h`, `vtf.h`) fetched from GitHub, and (see §15) noclip.website's Source parser. VDC wiki pages were bot-blocked on fetch (Anubis); only search snippets were obtained — see References.

Evidence tags: **[VERIFIED]** = bytes/counts read from the shipped install in this session (method in §13.3). **[SDK]** = Valve `source-sdk-2013` header. **[UNVERIFIED]** = recalled or inferred, not checked against shipped bytes. **[UNVERIFIED — web unavailable]** = VDC page could not be fetched.

Vocabulary: *world* (the BSP), *surface* (a rendered face/displacement/overlay/model mesh), *face*, *material* (VMT+VTF), *lump*, *leaf*, *cluster* (PVS cell). All integers little-endian. Coordinates are Source units (16 units = 1 foot nominally), X/Y horizontal, Z up.

> **Wiki vs shipped data** callouts appear inline. Rule everywhere: shipped bytes > Valve SDK headers > VDC wiki > third-party parsers.

---

## 1. BSP container

### 1.1 Header — 1036 bytes `[VERIFIED]`

Read on `d1_trainstation_01.bsp`, `d3_c17_01.bsp`, `d2_coast_01.bsp`, `credits.bsp`:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | magic `VBSP` (bytes `56 42 53 50`) |
| 4 | 4 | version i32: **20** in 76 of 78 shipped maps, **19** in 2 (`intro.bsp`, `credits.bsp`); no v21 in this install `[VERIFIED: scanned all 78 maps]` |
| 8 | 64×16 | lump directory (below) |
| 1032 | 4 | `mapRevision` i32 (e.g. 5366 for trainstation_01 = worldspawn `mapversion`) |

Lump directory entry (16 bytes — **the trap**: many summaries say 12):

| Offset | Size | Field |
|---:|---:|---|
| +0 | 4 | `fileofs` i32 |
| +4 | 4 | `filelen` i32 (on-disk length; if compressed, see +12) |
| +8 | 4 | `version` i32 (per-lump format version; mostly 0, faces/lighting/leaves = 1, occlusion = 2) |
| +12 | 4 | `uncompressedSize` i32 — 0 in every surveyed HL2 lump ⇒ uncompressed. Repurposed ex-`fourCC` field `[SDK]`. Non-zero ⇒ Valve LZMA stream (`LZMA` header) in newer branches; noclip handles it, HL2 v20 does not need it. |

Endianness: little-endian throughout; no byteswap path needed on Windows/Linux/macOS (all LE-capable).

Failure cases to handle: 0-byte `hl2\maps\d2_coast_02.bsp` exists in this install `[VERIFIED]` — reject files < 1036 bytes with a clean error, do not panic.

### 1.2 Lump table (index, name, element, size, v1 relevance)

Sizes verified by lump length ÷ `vbspinfo.exe` object count where a count exists `[VERIFIED]`; names from `[SDK]` bspfile.h, reconciled with shipped lengths.

| Idx | Name | Element struct | Bytes | v1 |
|---:|---|---|---:|---|
| 0 | ENTITIES | ASCII KeyValues blob | var | **must** |
| 1 | PLANES | `dplane_t` | 20 | **must** |
| 2 | TEXDATA | `dtexdata_t` | 32 | **must** |
| 3 | VERTEXES | `dvertex_t` (vec3 f32) | 12 | **must** |
| 4 | VISIBILITY | `dvis_t` + RLE stream | var | **must** |
| 5 | NODES | `dnode_t` | 32 | **must** (point→leaf for PVS) |
| 6 | TEXINFO | `texinfo_t` | 72 | **must** |
| 7 | FACES | `dface_t` | 56 | **must** |
| 8 | LIGHTING | luxel = `ColorRGBExp32` | 4/luxel | **must** (LDR) |
| 9 | OCCLUSION | occluder blob, version 2 | var | later |
| 10 | LEAVES | `dleaf_t` | 32 (v1) / 56 (v0) | **must** |
| 11 | FACEIDS | u16 Hammer face id per face | 2 | no |
| 12 | EDGES | `dedge_t` u16[2] | 4 | **must** |
| 13 | SURFEDGES | i32 signed edge refs | 4 | **must** |
| 14 | MODELS | `dmodel_t` | 48 | **must** |
| 15 | WORLDLIGHTS | `dworldlight_t` | 88 | should |
| 16 | LEAFFACES | u16 face idx per leaf-face | 2 | **must** (PVS gather) |
| 17 | LEAFBRUSHES | u16 brush idx | 2 | later (collision) |
| 18 | BRUSHES | `dbrush_t` | 12 | later (collision) |
| 19 | BRUSHSIDES | `dbrushside_t` | 8 | later |
| 20 | AREAS | `darea_t` | 8 | later |
| 21 | AREAPORTALS | `dareaportal_t` | 12 | later |
| 22–25 | UNUSED0–3 | — | 0 in all surveyed maps | no |
| 26 | DISPINFO | `ddispinfo_t` | 176 | **must** |
| 27 | ORIGINALFACES | `dface_t` (pre-clip) | 56 | later (editing only) |
| 28 | PHYSDISP | displacement physics blob | var | later (no physics in v1) |
| 29 | PHYSCOLLIDE | per-model collide blob | var | later |
| 30 | VERTNORMALS | vec3 f32 unit normals | 12 | **must** (face vtx normals) |
| 31 | VERTNORMALINDICES | u16 into lump 30 | 2 | **must** |
| 32 | DISP_LIGHTMAP_ALPHAS | byte per disp lightmap sample | var (0 in surveyed v20 maps) | later |
| 33 | DISP_VERTS | `CDispVert` | 20 | **must** |
| 34 | DISP_LIGHTMAP_SAMPLE_POSITIONS | variable per-sample records | var | should (exact disp LM) |
| 35 | GAME_LUMP | `dgamelumpheader_t` + sub-lumps, keyed by 4CC (`prps`=`sprp`, `prpd`=`dprp`, `tlpd`=`dplt`, `hlpd`=`dplh`) | var | **must** — all static props + detail sprites; see §6A |
| 36 | LEAFWATERDATA | `dleafwaterdata_t` | 12 | should |
| 37 | PRIMITIVES | `dprimitive_t` | 10 | should (water strips) |
| 38 | PRIMVERTS | vec3 | 12 (0 in surveyed maps) | later |
| 39 | PRIMINDICES | u16 | 2 | should |
| 40 | PAKFILE | ZIP archive | var | **must** (search first) |
| 41 | CLIPPORTALVERTS | vec3 | 12 | later |
| 42 | CUBEMAPS | `dcubemapsample_t` | 16 | **must** |
| 43 | TEXDATA_STRING_DATA | concatenated NUL strings | var | **must** |
| 44 | TEXDATA_STRING_TABLE | i32 offset per texdata | 4 | **must** |
| 45 | OVERLAYS | `doverlay_t` | 352 | should |
| 46 | LEAFMINDISTTOWATER | u16 per leaf | 2 | should |
| 47 | FACE_MACRO_TEXTURE_INFO | u16 per face (0xFFFF = none) | 2 | later |
| 48 | DISP_TRIS | `CDispTri` u16 tags | 2 | should (see §4) |
| 49 | PHYSCOLLIDESURFACE | deprecated | var (only v19 maps; duplicate of 29) | no |
| 50 | WATEROVERLAYS | `dwateroverlay_t` | 1120 `[UNVERIFIED]` | no (empty in HL2) |
| 51 | LEAF_AMBIENT_INDEX_HDR | `dleafambientindex_t` | 4/leaf | should |
| 52 | LEAF_AMBIENT_INDEX | `dleafambientindex_t` | 4/leaf | should |
| 53 | LIGHTING_HDR | luxel | 4/luxel | **must** (prefer over 8) |
| 54 | WORLDLIGHTS_HDR | `dworldlight_t` | 88 | should |
| 55 | LEAF_AMBIENT_LIGHTING_HDR | `dleafambientlighting_t` | 28/sample | should |
| 56 | LEAF_AMBIENT_LIGHTING | `dleafambientlighting_t` | 28/sample | should |
| 57 | XZIPPAKFILE | Xbox legacy | 0 | no |
| 58 | FACES_HDR | `dface_t` | 56 | **must** if HDR present |
| 59 | MAP_FLAGS | u32 level flags | 4 | should |
| 60 | OVERLAY_FADES | `doverlayfade_t` | 8/overlay | should |
| 61–63 | — | empty in every surveyed HL2 map | 0 | no |

HDR selection rule `[VERIFIED]`: v20 maps carry both LDR (8/15/52/56/7) and HDR (53/54/51/55/58) copies at equal lengths. Prefer HDR lumps when non-empty; fall back to LDR (v19 maps have no HDR lumps at all). Lump *versions* are 1 for 7/8/10/53/55/56/58 in v20 maps.

**Level flags (lump 59)** `[VERIFIED]`: u32 at offset 0. trainstation/coast = `0x200` (512; `vbspinfo` prints it as hex "200"), citadel_02 = `0x203`. Bits `0x01`/`0x02` = baked static-prop lighting (non-HDR/HDR) `[SDK]`; bit `0x200` name `[UNVERIFIED]` — ignore in v1.

> **Wiki vs shipped data — lump numbering.** The task brief's guesses (DISPINFO 33, ORIGINALFACES 35, LEAF_MIN_DIST_TO_WATER 51, DISP_VERTS 57, FACE_IDS 61/62, CLIPNODES 9, MARKSURFACES 11) do **not** match the shipped files or the SDK header. Shipped truth: DISPINFO=26, DISP_VERTS=33, ORIGINALFACES=27, LEAFMINDISTTOWATER=46, lump 9 = OCCLUSION (version 2, first i32 = occluder count, e.g. 3 in trainstation_01, 0 elsewhere surveyed), lump 11 = FACEIDS (u16 values are Hammer ids up to 65160, not face indices) `[VERIFIED by value ranges]`. There is no clipnode lump in Source 1; collision is rebuilt from brushes. Lump 47 is u16-per-face macro-texture info (all `0xFFFF` in trainstation_01) `[VERIFIED]`. Presence survey over 76 v20 maps: lumps 22–25, 32 (one map), 38, 49, 50, 57, 61–63 are empty/absent; 28 present in 44, 36 in 36, 45/60 in 62 (overlays), 41 in 66 `[VERIFIED]`.

---

## 2. Struct layouts

Conventions: offsets decimal; "pad" bytes are present in the file (sometimes garbage — observed non-zero pad bytes in `dface_t`/`ddispinfo_t`; never assume zero, always skip by offset). Engine structs are naturally aligned in memory; the file image includes that alignment padding. Sizes below were confirmed by lump-length ÷ count `[VERIFIED]` unless marked `[SDK]`.

### 2.1 `dface_t` — 56 bytes `[VERIFIED + SDK]`

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 2 | u16 | `planenum` |
| 2 | 1 | u8 | `side` (1 = face is on negative side of plane) |
| 3 | 1 | u8 | `onNode` (1 if face belongs to a node, 0 if leaf-only) |
| 4 | 4 | i32 | `firstedge` — **32-bit** (see note) |
| 8 | 2 | i16 | `numedges` |
| 10 | 2 | i16 | `texinfo` |
| 12 | 2 | i16 | `dispinfo` (−1 = not a displacement) |
| 14 | 2 | i16/u16 | `surfaceFogVolumeID` (−1 normally) |
| 16 | 4 | u8[4] | lightmap `styles`; first `0xFF` terminates the list |
| 20 | 4 | i32 | `lightofs` (−1 = no lightmap samples) |
| 24 | 4 | f32 | `area` |
| 28 | 8 | i32[2] | `m_LightmapTextureMinsInLuxels` |
| 36 | 8 | i32[2] | `m_LightmapTextureSizeInLuxels` (× and y sample counts − 1) |
| 44 | 4 | i32 | `origFace` (index into ORIGINALFACES) |
| 48 | 2 | u16 | `m_NumPrims` bits 0–14 = prim count, bit 15 = dynamic-shadows-off |
| 50 | 2 | u16 | `firstPrimID` |
| 52 | 4 | u32 | `smoothingGroups` |

Traps:
- **`firstedge` is i32, not u16** — the "32-vs-16-bit" question resolves to 32-bit offset 4; survey values exceed 64k routinely (face 6973 has `firstedge` 52849, later faces far beyond) `[VERIFIED]`. Only `numedges`/`texinfo`/`dispinfo` are 16-bit.
- Offset 14 exists in shipped files although the SDK header shows `dispinfo`/`surfaceFogVolumeID` as a *commented-out union*. Proof: displacement face 6973 has bytes 12–13 = `00 00` (dispinfo 0) and 14–15 = `FF FF`; `styles` at 16 = `(0,255,255,255)` across 7506 faces, whereas styles-at-14 would give `(255,255,0,255)` `[VERIFIED]`. Trust shipped bytes over the SDK comment.
- No padding between 14 and 16; `lightofs` at 20 is 4-aligned by construction (styles end at 20 exactly).

### 2.2 `dleaf_t` — v1: 32 bytes (30 used + 2 pad); v0: 56 bytes `[VERIFIED]`

v20 maps: lump version 1, stride 32. v19 maps (`intro`, `credits`): version 0, stride 56 (`1624/29` in credits) — the ambient cube is inline in v0 and moved to lumps 51/52/55/56 in v1.

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 4 | i32 | `contents` (bitmask; 1 = solid) |
| 4 | 2 | i16 | `cluster` (−1 for leaf 0 / solid) |
| 6 | 2 | bitfield | `area` low 9 bits, `flags` high 7 bits (0x01 sky/3D-sky in PVS, 0x04 sky2D) `[SDK]` |
| 8 | 6 | i16[3] | `mins` |
| 14 | 6 | i16[3] | `maxs` |
| 20 | 2 | u16 | `firstleafface` |
| 22 | 2 | u16 | `numleaffaces` |
| 24 | 2 | u16 | `firstleafbrush` |
| 26 | 2 | u16 | `numleafbrushes` |
| 28 | 2 | i16 | `leafWaterDataID` (−1 = not in water) |
| 30 | 2 | pad | (v0 only: `CompressedLightCube` 24 bytes here, then 2 pad → 56) |

There is **no** `visofs` field in Source leaves (unlike Quake) — PVS is indexed by `cluster` (§5). Leaf 0 in coast_01: contents 1, cluster −1, mins/maxs all 0 `[VERIFIED]`.

### 2.3 `dnode_t` — 32 bytes (30 + 2 pad) `[VERIFIED]`

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 4 | i32 | `planenum` |
| 4 | 8 | i32[2] | `children` (≥0 = node index; <0 = leaf `-(child+1)`) |
| 12 | 6 | i16[3] | `mins` |
| 18 | 6 | i16[3] | `maxs` |
| 24 | 2 | u16 | `firstface` |
| 26 | 2 | u16 | `numfaces` |
| 28 | 2 | i16 | `area` (−1 = spans areas) |
| 30 | 2 | pad | |

### 2.4 `dmodel_t` — 48 bytes `[VERIFIED]`

`mins` vec3 f32 @0, `maxs` @12, `origin` @24, `headnode` i32 @36, `firstface` i32 @40, `numfaces` i32 @44. Model 0 = worldspawn (faces 0..numfaces−1). Brush-model entities reference model `*N` = index N. Example (trainstation_01 model 1): mins(−10,−16,−16) maxs(10,16,16) headnode 2612 firstface 6976 numfaces 6 `[VERIFIED]`.

### 2.5 `texinfo_t` — 72 bytes `[VERIFIED]`

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 16 | f32[4] | texture S vector (xyz0, xyz1, xyz2, offset) |
| 16 | 16 | f32[4] | texture T vector |
| 32 | 16 | f32[4] | lightmap S vector |
| 48 | 16 | f32[4] | lightmap T vector |
| 64 | 4 | i32 | `flags` (SKY 0x4, TRANS 0x10, NODRAW 0x80, NOLIGHT 0x400, BUMPLIGHT 0x800…) `[SDK]` |
| 68 | 4 | i32 | `texdata` index |

Example texinfo 1 (trainstation_01): textureS=(4,0,0,0), textureT=(0,−4,0,0), lmS=(0.125,0,0,0), lmT=(0,0,−0.125,0), flags 2048 (BUMPLIGHT), texdata 1 `[VERIFIED]`. Note the lightmap vectors were already premultiplied by the inverse lightmap scale by vrad in v20 files (0.125 = 1/8) — do not apply a separate 1/16 scale (see §6).

### 2.6 `dtexdata_t` — 32 bytes `[VERIFIED]`

`reflectivity` vec3 f32 @0 (RGB), `nameStringTableID` i32 @12, `width` @16, `height` @20, `view_width` @24, `view_height` @28. Name resolution is two-step: `STRING_TABLE[nameStringTableID]` = i32 byte offset into STRING_DATA, NUL-terminated ASCII (uppercase, e.g. `DEV/DEV_MEASUREGENERIC01B`) `[VERIFIED: table[0..4] = 0,26,49,67,93]`. Lowercase before material lookup.

### 2.7 `dplane_t` (20), `dvertex_t` (12), `dedge_t` (4) `[VERIFIED]`

Plane: `normal` vec3 f32 @0, `dist` f32 @12, `type` i32 @16. Plane equation `normal·p = dist`; planes come in opposite pairs `(p & ~1)`, `(p & ~1)+1`. Vertex: vec3 f32 point. Edge: `v[2]` u16 (vertex indices; edge 0 unused).

### 2.8 `dclipnode_t` — not shipped; legacy 8 bytes `[SDK/UNVERIFIED]` `[UNVERIFIED]`

Quake-era layout `planenum` i32 @0, `children` i16[2] @4. **No clipnode lump exists in shipped v19/v20 files** — lump 9 is OCCLUSION v2. Provided only so a reader comparing old docs is not misled. Collision in v1 viewer: none required.

### 2.9 `ddispinfo_t` — 176 bytes `[VERIFIED + SDK]`

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 12 | vec3 f32 | `startPosition` (= one corner's world position) |
| 12 | 4 | i32 | `m_iDispVertStart` (index into DISP_VERTS) |
| 16 | 4 | i32 | `m_iDispTriStart` (index into DISP_TRIS) |
| 20 | 4 | i32 | `power` (2, 3, or 4; side = 2^power + 1) |
| 24 | 4 | i32/u32 | `minTess` — value `0x80000000` in every surveyed HL2 disp `[VERIFIED]`; ignore |
| 28 | 4 | f32 | `smoothingAngle` — 0.0 in surveyed maps; ignore for v1 |
| 32 | 4 | i32 | `contents` (1, or flags like `0x10000002` in coast) |
| 36 | 2 | u16 | `m_iMapFace` |
| 38 | 2 | pad | (garbage bytes observed, e.g. `36 0d`) |
| 40 | 4 | i32 | `m_iLightmapAlphaStart` (0 in coast/canals surveyed; lump 32 empty) |
| 44 | 4 | i32 | `m_iLightmapSamplePositionStart` (index into lump 34; increments plausibly: 0, 720, 2016… in coast) `[VERIFIED]` |
| 48 | 48 | 4× `CDispNeighbor` | edge neighbors (12 B each: 2 sub-neighbors × [u16 neighbor idx (0xFFFF=none), u8 orient, u8 span, u8 neighborSpan, u8 pad]) `[SDK]` |
| 96 | 40 | 4× `CDispCornerNeighbors` | corner neighbors (10 B each: u16[4] + u8 count + u8 pad) |
| 136 | 40 | u32[10] | `m_AllowedVerts` bitmask, 289 bits→320 padded (all-`FF` in surveyed examples) |

Neighbor edge order: LEFT=0, TOP=1, RIGHT=2, BOTTOM=3; corner order: LL=0, UL=1, UR=2, LR=3 `[SDK]`. v1 renderer may ignore neighbors/allowedVerts entirely (§4).

> **noclip disagreement:** noclip's BSPFile.ts DISPINFO parse reads `m_iLightmapAlphaStart` at byte 38 and sample-position start at 42 (packed, unaligned). Shipped bytes show aligned ints at 40/44 with garbage pad at 38–39 `[VERIFIED]`. Trust the aligned layout; noclip doesn't use those two fields, so it never noticed.

### 2.10 `dworldlight_t` — 88 bytes (v20 lump version 0) `[VERIFIED + SDK]`

origin vec3 @0, intensity vec3 @12, normal vec3 @24, cluster i32 @36, type i32 @40 (0 surface,1 point,2 spotlight,3 skylight,4 quakelight,5 skyambient), style i32 @44, stopdot f32 @48, stopdot2 @52, exponent @56, radius @60, constant_attn @64, linear_attn @68, quadratic_attn @72, flags i32 @76 (1 = baked into ambient cubes), texinfo i32 @80, owner i32 @84.

> **Broader elsewhere:** newer branches (BSP v22 / Portal 2+) insert `shadow_cast_offset` vec3 at 36 in worldlight v1, making 100-byte records. HL2 v20 ships version 0 / 88 bytes. Key off the lump `version`, not the BSP version, if supporting both.

### 2.11 `dcubemapsample_t` — 16 bytes `[VERIFIED]`

`origin` i32[3] @0 (world position, integral), `size` u8 @12 (0 = default 128? `[UNVERIFIED]` semantics: 1<<(size−1)), bytes 13–15 reserved/flags (0 in coast_01 sample: origin (−12934, 522, 1608)) `[VERIFIED]`. Filename derived in §12.

### 2.12 `doverlay_t` — 352 bytes `[SDK + VERIFIED size]`

`nId` i32 @0, `nTexInfo` i16 @4, face-count/render-order u16 @6 (low 14 bits = count, top 2 bits = render order), `aFaces` i32[64] @8, `flU` f32[2] @264, `flV` f32[2] @272, `vecUVPoints` vec3[4] @280, `vecOrigin` @328, `vecBasisNormal` @340. Companion lump 60 `doverlayfade_t` = 2×f32 (min²/max² fade distances) per overlay `[SDK; VERIFIED: 8×overlayCount]`.

### 2.13 Brushes (collision only; later)

`dbrush_t` 12 B: `firstside` i32, `numsides` i32, `contents` i32. `dbrushside_t` 8 B: `planenum` u16, `texinfo` i16, `dispinfo` i16, `bevel` i16. `dleafbrush` is not a struct — lump 17 is u16 brush indices. `[SDK; sizes VERIFIED via vbspinfo]`

### 2.14 Ambient / water small structs `[SDK]`

- `dleafambientindex_t` 4 B: `ambientSampleCount` u16, `firstAmbientSample` u16.
- `dleafambientlighting_t` 28 B: `CompressedLightCube` (6× `ColorRGBExp32` = 24 B), then x/y/z fraction bytes (0–255 of leaf bbox), pad.
- `dleafwaterdata_t` 12 B: `surfaceZ` f32, `minZ` f32, `surfaceTexInfoID` i16, pad i16.
- `dprimitive_t` 10 B (v20): `type` u8, pad u8, `firstIndex` u16, `indexCount` u16, `firstVert` u16, `vertCount` u16. v22 triples the u16s to u32 (16 B) — broader, not in HL2 `[UNVERIFIED]` beyond noclip.
- `darea_t` 8 B: `numareaportals` i32, `firstareaportal` i32. `dareaportal_t` 12 B: `m_PortalKey` u16, `otherarea` u16, `m_FirstClipPortalVert` u16, `m_nClipPortalVerts` u16, `planenum` i32. (trainstation_01: 12 areas, 7 areaportals = 84 B) `[VERIFIED]`.

---

## 3. Geometry reconstruction (brush faces)

### 3.1 Vertex walk `[VERIFIED]`

For each face, walk `numedges` surfedges starting at `firstedge`:

```
se = SURFEDGES[firstedge + j]          // i32
if se >= 0: vertex = EDGES[se].v[0]
else:       vertex = EDGES[-se].v[1]
```

This convention gives a perfectly continuous polygon loop on all 9502 trainstation_01 faces; the three alternative sign conventions do not `[VERIFIED]`.

### 3.2 Winding — Source faces are clockwise from the visible side `[VERIFIED]`

Newell normal of the stored vertex order points **inward** on closed brush models: 100% of faces in sampled small models (models 1,2,3,10,100 of trainstation_01, 6 faces each) have Newell normal opposing the outward direction; over all non-displacement faces the Newell normal = −`plane.normal` regardless of `side` (~99.9%, remainder degenerate) `[VERIFIED]`. Practical rules:

- Visible/front side = opposite the stored-order Newell normal. Do **not** use `side` alone to orient a face; `side` records node-plane relation, not winding.
- Triangulate as a fan `(0, i, i+1)` in stored order, then emit triangles **reversed** (`(0, i+1, i)`) if your pipeline expects counter-clockwise front faces in a right-handed view space (wgpu default `front_face: Ccw` with a standard RH projection). If you flip an axis converting Source LH-style coords to RH, that flip reverses winding again — decide once, verify with a single cube model, and lock it in a test.
- Beware the naive first-triangle normal test: on concave faces the `(v0,v1,v2)` cross disagrees with the polygon normal ~60% of the time in trainstation_01 `[VERIFIED]` — use Newell or the plane, never the first triad.

### 3.3 Per-vertex normals — lumps 30/31 `[VERIFIED]`

Face vertex normals are **not** the plane normal. Lump 31 gives, **in face order, one u16 per face vertex** (cumulative `numedges` across all faces including sky and displacements — count = Σ numedges = 44797 in trainstation_01, `44797 = lump31 count` `[VERIFIED]`), indexing lump 30's vec3 unit normals (1165 entries, axis-aligned samples observed). Displacement faces also consume entries (their verts' normals are then replaced by grid-computed normals, §4). At concave edges the stored normals are smoothed per-vertex; use them directly for dynamic/specular terms. (This sequential packing is the single most valuable fact confirmed by noclip — see §15.)

### 3.4 UVs

Texture UV (texel space, divide by texdata width/height for 0–1):

```
u_texel = dot(v, texS.xyz) + texS.w
v_texel = dot(v, texT.xyz) + texT.w
uv = (u_texel / texdata.width, v_texel / texdata.height)   // flip V per pipeline convention: uv.y = 1 - v_texel/height if sampling top-down images
```

`[UNVERIFIED]` V-flip choice depends on your image convention; Source materials sample V-up from the bottom in its own pipeline. Fix by comparing a known asymmetric texture, once.

Lightmap UV (luxel space):

```
u_lux = dot(v, lmS.xyz) + lmS.w + 0.5 - lmMins.x
v_lux = dot(v, lmT.xyz) + lmT.w + 0.5 - lmMins.y
```

(the +0.5 centres texels; subtract mins) `[VERIFIED vs noclip lines 1856–1859; SDK-consistent]`. Then pack luxels into atlas pages yourself (§6) — the file stores no page assignment.

### 3.5 Tangents for normal mapping

Source derives tangents from texinfo axes, not geometry: `S = normalize(texS.xyz)`, `T = normalize(texT.xyz)`. Handedness sign: `w = (dot(planeNormal_adjusted, cross(S,T)) > 0) ? -1 : +1` where the adjusted normal accounts for face `side`; equivalently compute the geometric front normal `N` and set `w = sign(dot(N, cross(S,T)))` with the sign convention matching your winding fix in §3.2 `[SDK-consistent; noclip lines 1739–1750]`. Pack tangent = normalize(cross(N, T)) with `w` in the 4th component if your shader builds TBN as `TBN = (tangent, cross(N,T)*w, N)` — pick one convention and test against a known normal-mapped wall. Note texinfo texture vectors can be non-orthogonal-scaled (e.g. (4,0,0)/(0,−4,0)); normalize before use.

### 3.6 Primitives (lumps 37/38/39)

Water surfaces (and in newer games general surfaces) may carry `m_NumPrims > 0`: indices come from lump 39 at `prim.firstIndex`, referencing the face's vertex run (lump 38 primverts is empty in surveyed HL2 maps — the referenced verts are the face verts). `vbspinfo` labels these "waterstrips/waterverts/waterindices". v1: rendering water faces via the normal face walk is acceptable; use prims in v1.1 for exact water strips `[UNVERIFIED order details]`.

---

## 4. Displacements

### 4.1 Data

- `ddispinfo_t` (§2.9): `power` 2–4 → grid side `2^power + 1` vertices (**5×5, 9×9, 17×17** per noclip/SDK "power = size" convention; the brief's "4×4/8×8/16×16" counts *quads*). Surveyed powers: coast 171×p2 + 40×p3; canals_07 has one p4 `[VERIFIED]`.
- `CDispVert` (lump 33, 20 B): offset `vec3` f32 @0 (unit-ish direction), `dist` f32 @12, `alpha` f32 @16. Sample coast dispvert0: dir (0.506,−0.377,−0.776), dist 168.53, alpha 0 `[VERIFIED]`. Final position = base + dir × dist. Alpha scale (0–1 vs 0–255 float) `[UNVERIFIED]` — noclip divides by 0xFF (their line in `buildDisplacement`); check a displacement with non-zero alpha in `d2_coast_01` while implementing.
- `CDispTri` (lump 48, u16 tags): bits SURFACE=1, WALKABLE=2, BUILDABLE=4, SURFPROP1=8, SURFPROP2=16, REMOVE=32 `[SDK]`. Coast tag histogram: 6 (walkable|buildable) ×7278, 0 ×3066, 2 ×248 `[VERIFIED]`. Tag 0 triangles: included by noclip (they ignore lump 48 entirely); the engine's static mesh builder keeps surface triangles except REMOVE-tagged. v1 guidance: generate all grid triangles, skip only tags with REMOVE bit set; revisit if holes appear `[UNVERIFIED]`.
- Lump 34 (sample positions): variable records consumed via `m_iLightmapSamplePositionStart` — per lightmap sample an index byte (255-escape) + 3 barycentric bytes `[SDK comment]`. Needed for exact displacement lightmap sampling; noclip ignores it and uses regular `(tx,ty)` fractions (see §15 risk).

### 4.2 Grid construction

1. Take the 4 corner vertices from the displacement's map face (via §3.1 walk; `numedges` must be 4).
2. **Rotate** the corner ring so the corner nearest `dispinfo.startPosition` is first (distance test) `[VERIFIED vs noclip lines 1777–1795; startPosition equals a corner in shipped data]`. This rotation is load-bearing: grid rows go corners[0]→corners[1] (left edge) and corners[3]→corners[2] (right edge).
3. For row `y` (0..side−1), bilinear-interpolate base positions; col `x` likewise. Vertex index = `m_iDispVertStart + y*side + x` (row-major) `[VERIFIED: vertStart strides 25/81 match 5×5/9×9]`.
4. Position = base + dispVert.vector × dist. Pre-displacement UV from texinfo (§3.4) or from `(tx,ty)` fractions — identical result for texture UV.
5. Triangles per quad (x,y): `(a, a+side, a+side+1)` and `(a, a+side+1, a+1)` in grid index space (noclip lines 1814–1825), then apply the same global winding correction as §3.2 and verify the resulting normal matches the face plane on a flat displacement.

### 4.3 Normals, lightmaps, seams

- Normals: average of normalized adjacent-triangle crosses over the grid (noclip does 4-neighbour accumulation, dividing by neighbour count) — or use each CDispVert's vector blended toward the geometric normal; the displacement direction field is *not* the surface normal. v1: grid-average normals are visually fine.
- Lightmap UV: regular fraction × face LM size + 0.5 (noclip approximation) vs true lump-34 barycentric positions. Use the approximation in v1; flag displacement lightmap swim as a known risk.
- Seams: neighbouring displacements store **cloned** corner/edge verts (distinct DISP_VERTS entries). Full-power grids meet exactly because edge base interpolation coincides and edge dispVerts were authored to match; `m_AllowedVerts` only matters for runtime tessellation trimming, which we do not do. No stitching code needed for v1 static geometry. Neighbour metadata (edge/corner neighbours in `ddispinfo_t`) is for the editor/runtime tessellator — ignore.

---

## 5. Visibility / PVS

Lump 4 layout `[VERIFIED + SDK]`: `numclusters` i32 @0, then `bitofs[numclusters][2]` i32 pairs (PVS, PAS) @4. Coast_01: 662 clusters, offsets 5300/58718… `[VERIFIED]`. Leaf→cluster via `dleaf.cluster`; leaf 0's cluster is −1.

Decompression (per cluster, PVS only needed for rendering):

```
if offset == 0: all clusters visible
else walk bytes from offset:
  b != 0: emit bits b[0..7] LSB-first for the next 8 clusters
  b == 0: next byte c = count of all-zero bytes; skip c*8 clusters
```

`[VERIFIED vs noclip BSPVisibility.decodeClusterTable]` — note the run-length unit is whole zero *bytes* (×8 clusters), and bits are LSB-first within a byte.

Culling policy for v1: find camera leaf by walking NODES (or test leaf bboxes backwards — nodes are authoritative and cheap), get its cluster PVS bitset, render faces from LEAFFACES of visible leaves (lump 16), plus model faces for brush models whose headnode intersects visible leaves (simpler: render model faces unconditionally in v1, PVS only leaf faces of model 0; add full model PVS in v1.1). Areaportals (lumps 20/21/41) refine PVS further — skip in v1. PAS (audibility) unused.

Related per-leaf data: lump 46 `LEAFMINDISTTOWATER` u16/leaf (verified length = 2×leaves) `[VERIFIED]` — distance to water surface for fog-of-war-ish underwater tint; `leafWaterDataID` → lump 36 gives surfaceZ/minZ/material for water leaves (§2.14). Ambient lighting per leaf: §6.3.

---

## 6. Lighting data

### 6.1 Luxel encoding — both LDR and HDR `[VERIFIED + SDK]`

Each luxel is 4 bytes `ColorRGBExp32`: R, G, B mantissas (0–255) + **signed** exponent byte. Linear value per channel: `byte × 2^signedExp / 255`. (noclip `unpackColorRGBExp32`: sign-extends the byte, scales by 2^exp/255.) First luxels of coast_01 LDR: `92 8b 6f 01` → ≈ (0.57, 0.54, 0.44) × 2 `[VERIFIED]`.

> **Wiki/brief correction:** the 4th byte is a shared exponent, **not** a luxel normal/casing. LDR and HDR lumps use the *same* encoding in v20 (equal lengths; ~76% of first 1 MB of bytes identical in coast_01, values differ where HDR range is used) `[VERIFIED]`. There is no RGB16F lightmap in shipped HL2 BSPS.

### 6.2 Face lightmap addressing

- `lightofs` = byte offset into the lighting lump for style 0; each subsequent style block is `(lmSizeX+1)*(lmSizeY+1)*4` bytes appended consecutively. Styles list from `dface.styles` until `0xFF` (typ. `(0,255,255,255)` = style 0 only; 1477 trainstation faces have `0xFF` first = unlit/`lightofs` −1) `[VERIFIED]`.
- `lightofs == −1`: no samples (sky, NOLIGHT, emissive-only). Render with material colour/sun only `[UNVERIFIED exact engine fallback]`.
- BUMPLIGHT texinfo flag (0x800): block size ×4 (four sample sets for bump-lighting) — noclip handles by multiplying; v1 may sample set 0 and ignore the rest `[UNVERIFIED which sets the engine uses]`.
- Lightstyle animation: at runtime the engine selects style-block *k* and attenuates by that style's animated brightness (switching between blocks via `lightofs + k*blockSize`). v1 map viewer: always style index 0's block (the first listed style's samples), brightness 1. Muzzle-flash/flicker styles are gameplay-time phenomena, out of scope.
- Atlas: original engine packed faces into 256×128 pages at *runtime*; the file has no page assignment. Your renderer must atlas-pack (e.g. shelf/skyline packer into 2048² or fp16 textures) using `m_LightmapTextureSizeInLuxels`. Decode RGBExp32 → linear f32 (or RGBM8) per luxel at load; sample with clamp filtering, texel-centre offsets.

### 6.3 Leaf ambient cubes (props / dynamic fallback)

Per-leaf hemispherical ambient for entities/props: index lumps 51 (HDR) / 52 (LDR) give `(count, first)` per leaf; samples (28 B) = 6-axis cube of RGBExp32 + bbox-fraction position. Axis order `[UNVERIFIED]` — SDK `CompressedLightCube` order is +x,−x,+y,−y,+z,−z by convention in the mathlib header; verify with a known directional case while implementing. Sample position = `mins + frac*(maxs−mins)`. v0 leaves (v19 maps): single cube inline, position = leaf bbox centre `[VERIFIED vs noclip lines 1566–1588]`.

For `prop_static` lighting in v1, shipped maps also carry baked static-prop lightmaps when level flag bits 0x1/0x2 set (`LVLFLAGS_BAKED_STATIC_PROP_LIGHTING_*`); otherwise sample the leaf ambient cube at the prop's lighting origin (prps field) projected onto vertex normals. Single-luxel-at-origin sampling is the older fallback. `[UNVERIFIED which path 20th-anniversary maps take per-map — read lump 59 bits at load and log]`

### 6.4 World lights

Lump 15/54 (88 B, §2.10) record the lights vrad baked from — useful for: ambient-cube reconstruction, sun approximation, and debugging. Not needed to render baked lightmaps in v1. `light_environment` entities (§7) carry the sun direction/colour for any dynamic-lit surfaces.

---

## 6A. Game lump (lump 35): `prps` static props + `prpd` detail props — MUST

HL2 maps do **not** place static props or detail density via entities or runtime `detail.vbsp` expansion. Both big visual layers are pre-baked into GAME_LUMP sub-lumps shipped under **legacy 4CCs** `prps` (static props) and `prpd` (detail props/sprites), with `tlpd`/`hlpd` holding detail-prop lighting records (`u32 count` + 5-byte records) `[VERIFIED 2026-12-13: zero `prop_static` entities in surveyed maps; prps/prpd present in all 78]`. The modern names `sprp`/`dprp`/`dplt`/`dplh` (the only ones in the SDK's `gamebspfile.h`) are later-branch aliases for the same payloads — handle **both, keyed by 4CC**: `prps`=`sprp`, `prpd`=`dprp`, `tlpd`=`dplt` (detail-prop lighting LDR), `hlpd`=`dplh` (detail-prop lighting HDR). Without lump 35 the viewer shows bare geometry and `prop_static` entities alone are **not** sufficient (they do not occur in HL2 maps); with it, props are correct. Optional for v1 rendering: `prop_static`, `func_detail`, stale `prop_dynamic` placements (§11.4 summarises; this section is normative).

### 6A.1 Container: `dgamelumpheader_t` + `dgamelumpentry_t[]` `[VERIFIED]`

Lump 35 layout (little-endian):

| Off | Size | Field |
|---:|---:|---|
| 0 | 4 | `lumpCount` i32 |
| 4 | 16×count | entries: `id` FourCC i32 (HL2 legacy: `prpd`/`tlpd`/`hlpd`/`prps` in file order; modern branches: `dprp`/`dplt`/`dplh`/`sprp`), `flags` u16 (1 = LZMA-compressed sub-lump; 0 in all shipped HL2), `version` u16, `fileofs` i32, `filelen` i32 (uncompressed length) |

**`fileofs` is an absolute offset from file start, not lump-relative — the classic trap, verified:** trainstation_01 lump 35 starts at 23150976; its first entry (`prpd` v4) has `fileofs` 23151044 = lumpStart + 4 + 4×16 (header size), and `prps` has `fileofs` 23203808 `[VERIFIED]`. A lump-relative read lands 23 MB early in garbage. Payloads live **inside** lump 35's declared range, laid out contiguously after the directory header (the last sub-lump ends exactly at `lumpStart + lumpLen`); still, only `fileofs`/`filelen` are authoritative — seek to absolute offsets. HL2 ships exactly these ids: `prps` (static props), `prpd` (detail props), `tlpd`/`hlpd` (detail-prop lighting, LDR/HDR: `u32 count` then `count × 5-byte` `DetailPropLightstylesLump_t` = `ColorRGBExp32` + `u8 style`). An empty lighting lump is 4 bytes (`count = 0`), which is what `d1_trainstation_01` has; **57/56 of 78 maps carry real data** (e.g. `d1_canals_03` `tlpd` len 24 = 4 + 4×5) `[VERIFIED 2026-12-13]`. Mapping (legacy → modern, same payload): `prps`→`sprp`, `prpd`→`dprp`, `tlpd`→`dplt`, `hlpd`→`dplh`. Survey over all 78 parseable maps `[VERIFIED 2026-12-13]`: `prps` versions {4: 2 maps, 5: 1, 6: 75}, flags always 0; `prpd` version 4 in all 78. v7/v9/v10/v11 `sprp` exist only in other branches (TF2/Portal 2/CS:GO) — §6A.2.1, not shipped here.

### 6A.2 `prps` (modern `sprp`) — static prop dictionary + instances

Header (all shipped versions). **Loud warning:** the model dictionary is **128-byte fixed-width slots** — a normal null-terminated name-blob parse (read string, advance past NUL) fails immediately on HL2 maps; names begin at +4, +132, +260, +388, … `[VERIFIED 2026-12-13]`:

| Off | Size | Field |
|---:|---:|---|
| 0 | 4 | model-dict count u32 |
| 4 | 128×count | model names, **fixed 128-byte NUL-padded slots** (not an offset blob) — e.g. slot 0 of trainstation_01 = `models/props_trainstation/Ceiling_Truss001a.mdl` `[VERIFIED]` |
| … | 4 | leaf-list count u32 |
| … | 2×count | leaf indices u16 (v4–v6 shipped; per-prop `firstLeaf`/`leafCount` index into this array) `[VERIFIED]` |
| … | 4 | static-prop count u32 |
| … | records | per-prop records, stride by version (below) |

Per-prop base record (v4, stride 56; v6 layout matches SDK `StaticPropLumpV6_t`): prop[0] of trainstation_01 (`02 00` @28–29 = leafCount 2, `06 10` @30–31 = solid 6, flags 16) confirms the offsets below `[VERIFIED 2026-12-13]`:

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 12 | vec3 f32 | `origin` (world placement) |
| 12 | 12 | vec3 f32 | `angles` — QAngle **degrees** (pitch, yaw, roll), e.g. (0,90,0) `[VERIFIED values]` |
| 24 | 2 | u16 | model-dict index |
| 26 | 2 | u16 | `firstLeaf` (into leaf array) |
| 28 | 2 | u16 | `leafCount` |
| 30 | 1 | u8 | `solidity` (0 = none, 6 observed = vphysics-type `[UNVERIFIED enum]`) |
| 31 | 1 | u8 | `flags` (v7+ widens to u32 in the extension, §6A.2.1) |
| 32 | 4 | i32 | `skin` |
| 36 | 4 | f32 | `fadeMinDist` (0 = no fade in surveyed props) |
| 40 | 4 | f32 | `fadeMaxDist` |
| 44 | 12 | vec3 f32 | `lightingOrigin` — **only valid if flags & 0x02**; otherwise unwritten garbage (observed denormal noise) — do not read unconditionally `[VERIFIED]` |

Version extensions appended after byte 56, changing stride (`stride × count = remaining bytes` verified exactly on shipped maps `[VERIFIED]`):

| Version | Stride | Appended fields |
|---|---:|---|
| v4 (intro, credits) | 56 | — |
| v5 (1 shipped map) | 60 | `forcedFadeScale` f32 @56 (= 1.0 observed) |
| v6 (75 shipped maps) | 64 | forcedFadeScale @56, `minDXLevel` u16 @60, `maxDXLevel` u16 @64−4 (both 0 observed → all DX levels) |

#### 6A.2.1 Broader `sprp` versions (modern 4CC, not in HL2 20th) `[noclip StaticDetailObject.ts lines 415–528]`

- v7 on BSP v19/v20 branch (TF2): `flags` becomes u32, plus `m_nLightmapResolution` u16[2] (8 B extension) → stride 72 with v5/v6 extensions.
- v8+: CPU/GPU level bytes replace DX levels (4 B).
- BSP v21/v22 branch (Portal 2/CS:GO): v7 adds diffuse-modulation RGBA u32, v9 `disableX360` u32, v10 `flagsEx` u32, v11 `m_flUniformScale` f32 — **the shipped HL2 viewer needs none of these**; uniform scale is therefore always 1.0 for our content. Leaf array element width (u32) in v10+ is `[UNVERIFIED]` (noclip reads u16 unconditionally).

Render-relevant `STATIC_PROP_FLAG_*` bits `[noclip enum lines 388–395]`: `USE_LIGHTING_ORIGIN 0x02` (sample ambient at lightingOrigin instead of origin), `IGNORE_NORMALS 0x08`, `NO_SHADOW 0x10` (v1: no shadow maps anyway), `SCREEN_SPACE_FADE 0x20` (fade by screen size — v1: apply distance fade only), `NO_PER_VERTEX_LIGHTING 0x40`, `NO_PER_TEXEL_LIGHTING 0x100` (v7+ u32 flags; affects prop lightmap path choice). Fade: beyond `fadeMaxDist` scale to 0 between min/max unless `forcedFadeScale` overrides (`actualMax = fadeMaxDist × forcedFadeScale` `[UNVERIFIED exact formula]`).

### 6A.3 `prpd` (modern `dprp`) — detail props/sprites (version 4 only, shipped)

Header:

| Off | Size | Field |
|---:|---:|---|
| 0 | 4 | detail-model dict count u32 |
| 4 | 128×count | model paths, fixed 128-B slots (as `prps`; note: the 32-B stride is the *sprite* dict below, model dict stride is 128) |
| … | 4 | detail-sprite dict count u32 |
| … | 32×count | sprite defs: 8×f32 — local left/top/right/bottom then texcoords (u0,v0,u1,v1) into the `detailmaterial` atlas; `halfWidth=(right−left)/2`, `height=bottom−top` `[VERIFIED layout; noclip lines 70–87]` |
| … | 4 | detail-prop count u32 |
| … | 52×count | records (below) |

`[VERIFIED]` stride accounting is exact on surveyed maps (e.g. coast_01: 0 models + 10 sprites + 16731 records × 52 = file length). **There is no per-leaf offset/count table** — each record carries its own leaf (below) and the renderer buckets by leaf; the header+records account for every byte.

Per-record layout (52 B, packed with explicit holes — read by offset, never by C struct stride):

| Off | Size | Type | Field |
|---:|---:|---|---|
| 0 | 12 | vec3 f32 | `origin` |
| 12 | 12 | vec3 f32 | `angles` QAngle **degrees** (pitch,yaw,roll) — e.g. coast record 0: (20.99, −171.69, 8.60) `[VERIFIED]` |
| 24 | 2 | u16 | dict index (model dict if type=0, sprite dict if type=1) |
| 26 | 2 | u16 | `leaf` |
| 28 | 4 | u8[4] | lighting `ColorRGBExp32` (RGB + signed-exp byte, §6.1) |
| 32 | 4 | i32 | `lightStyles` (packed style ids `[UNVERIFIED packing]`) |
| 36 | 1 | u8 | `lightStyleCount` |
| 37 | 1 | u8 | `swayAmount` (wind sway phase/amount — animation, later) |
| 38 | 1 | u8 | `shapeAngle` (cross/tri shape rotation) |
| 39 | 1 | u8 | `shapeSize` |
| 40 | 1 | u8 | `orientation`: 0 normal, 1 screen-aligned, 2 screen-aligned-vertical `[noclip enum]` (2 observed in samples) |
| 41 | 3 | pad | (garbage observed — skip) |
| 44 | 1 | u8 | `type`: 0 model, 1 sprite, 2 shape-cross, 3 shape-tri `[noclip enum]`; shipped census: type1 ×466,799, type0 ×2,570, types 2–3 never `[VERIFIED]` |
| 45 | 3 | pad | (garbage observed — skip) |
| 48 | 4 | f32 | `scale` (0.72, 1.11 observed) |

Survey: model-dict non-empty in only 10/78 maps `[VERIFIED]`. In the common HL2 case (`detailModelDictCount == 0`, sprite dict > 0) every record is a *sprite*: a camera-facing (per orientation) quad using sprite-dict texcoords into the worldspawn `detailmaterial` atlas (`detail/detailsprites` in surveyed maps), tinted by the record's RGBExp32 lighting, scaled by `scale`. Model-type records resolve their index directly through the prpd model dict (128-B slots) to an MDL (§11) — no other lookup.

### 6A.4 Interaction with `detailmaterial` / `detail.vbsp`

- `worldspawn.detailmaterial` = atlas material for detail *sprites* (`detail/detailsprites`, VMT in hl2_misc; texture `materials/detail/detailsprites.vtf`). Sprite-dict texcoords address this atlas. `[VERIFIED names]`
- `worldspawn.detailvbsp` = `detail.vbsp` — **not a binary BSP**: the shipped file (in `hl2_pak.vpk` root `[VERIFIED]`) is a text KeyValues file (`detail { swamp_land_001 { "density" "800.0" Group1 { "alpha" "1.0" Model1 { "model" "models/props_foliage/grass_swamp_001a.mdl" "amount" "0.3" } …`).
- **What is known:** these named detail types (with density + model groups/amounts) are *compile-time* definitions. By map-load time, vrad/vbsp has already baked concrete placements into `prpd` (sprites resolved to atlas rects; models resolved to dict paths). The runtime viewer therefore does **not** need to parse `detail.vbsp` for shipped HL2 maps, and must not try to density-expand it. `[VERIFIED by prpd census: model dict empty in 68/78 maps yet detail sprites render from sprite dict alone]`
- **What needs a spike (open question §14):** whether any shipped content expects runtime `detail.vbsp` resolution (e.g. model-type records in the 10 maps with a non-empty model dict — we read their paths directly from the dict, which shipped data supports), and the exact `$detail`-texture (non-sprite detail layer, §10.3) relationship, which is a *material* detail, unrelated to `prpd`. If a future map arrives with model-type records but an empty model dict, that is the spike trigger.

### 6A.5 Verification (observed, reproducible)

Exact game-lump dump, `d1_trainstation_01.bsp` (BSP v20, lump 35 off=23150976 len=84666) `[VERIFIED 2026-12-13]`:

```text
id=prpd flags=0 ver=4 off=23151044 len=52756
id=tlpd flags=0 ver=0 off=23203800 len=4
id=hlpd flags=0 ver=0 off=23203804 len=4
id=prps flags=0 ver=6 off=23203808 len=31834
```

PowerShell cross-check: `& "$env:HL2_DIR\bin\vbspinfo.exe" "...\d1_trainstation_01.bsp"` (expect static props 31834 B). Arithmetic proving record sizes `[VERIFIED 2026-12-13]`: `prps` 4 + 86×128 + 4 + 807×2 + 4 + 300×**64** = 31834 exactly; `prpd` 4 + 0×128 + 4 + 7×32 + 4 + 1010×**52** = 52756 exactly (model-dict stride is 128 B, sprite-dict stride 32 B — verified on maps with modelDict>0, e.g. d1_canals_06: 128-stride accounting is exact, 32-stride is not).

| Map | prps ver | dict | leaves | props (stride) | prpd ver | model/sprite dict | detail props |
|---|---:|---:|---:|---:|---:|---:|---:|
| d1_trainstation_01 | 6 | 86 | 807 | 300 (64) | 4 | 0 / 7 | 1010 |
| d2_coast_01 | 6 | 49 | 411 | 181 (64) | 4 | 0 / 10 | 16731 |
| d3_citadel_02 | 6 | 29 | 984 | 387 (64) | 4 | 0 / 0 | 0 |
| intro (v19) | 4 | 49 | 316 | 147 (56) | 4 | 0 / 0 | 0 |

First prop names: trainstation `models/props_trainstation/Ceiling_Truss001a.mdl`, coast `models/props_c17/utilitypole01b.mdl` `[VERIFIED]`.

### 6A.6 Impact on v1 scope

With `prps`+`prpd` (modern `sprp`+`dprp`): static props and all detail sprites/grass appear with **zero** entity-driven prop code. Consequently **optional for v1 rendering**: `prop_static` (does not occur), `func_detail` (does not occur as entity), `point_template`/prop spawn logic, and `detail.vbsp` parsing. `prop_dynamic` remains needed only for animated/dynamic props (static pose subset). Do not remove GAME_LUMP parsing from the critical path — it is as mandatory as FACES.

---

## 7. Entities lump

### 7.1 Format

ASCII text, Valve KeyValues v1: sequence of `{ "key" "value" … }` blocks, keys/values quoted strings, nested blocks allowed (e.g. `connections`), `//` and `/* */` comments, backslash escapes inside quoted strings, duplicate keys possible, key case preserved in file (engine lookup is case-insensitive for keys; `classname` values are lowercase in practice) `[VERIFIED by inspection; parser rules §15.4]`. Bytes are ASCII; a trailing EOF is normal, but braces must balance — our parser rejects a stray `}` or unterminated block with a byte offset instead of silently accepting it. Preserve *all* pairs in order (duplicate keys, case) in your internal representation; provide case-insensitive lookup returning the first match.

### 7.2 Real example (trimmed, `d1_trainstation_01.bsp` lump 0) `[VERIFIED]`

```text
{
"world_maxs" "4144 2496 2560"
"world_mins" "-15856 -15344 -3908"
"skyname" "sky_day01_01_hdr"
"maxpropscreenwidth" "-1"
"fogcolor" "220 221 196"
"fogend" "7900.0"
"fogenable" "1"
"detailvbsp" "detail.vbsp"
"detailmaterial" "detail/detailsprites"
"classname" "worldspawn"
"mapversion" "5366"
"hammerid" "0"
}
{
"origin" "-7424 -4608 924"
"pitch" "-35"
"angles" "0 165 0"
"_lightscaleHDR" ".7"
"_lightHDR" "-1 -1 -1 1"
"_light" "237 218 143 800"
"_ambient" "190 201 220 100"
"classname" "light_environment"
"hammerid" "168830"
}
```

### 7.3 Renderer-relevant entities/fields

| Class | Fields the viewer must read | Notes |
|---|---|---|
| `worldspawn` (exactly 1, first block) | `skyname`, `detailmaterial`, `detailvbsp`, `maxpropscreenwidth` (note spelling: file says `maxpropscreenwidth`), `world_mins/maxs`, legacy fog keys `fogcolor/fogcolor2/fogstart/fogend/fogdir/fogblend/fogenable`, `_light`, `_ambient`, `pitch`, `angles` | `mapversion` = header mapRevision. No lightmap-scale key in surveyed maps (vrad already baked vectors, §2.5). |
| `light_environment` | `angles`/`pitch` (sun dir), `_light`/`_lightHDR` ("r g b brightness"), `_lightscaleHDR`, `_ambient`/`_ambientHDR`, `_AmbientScaleHDR` | Direction from yaw/pitch: forward = angles→vector with Source pitch convention. `_lightHDR` = `-1 -1 -1 1` repeated in surveyed maps = "same as _light" sentinel `[UNVERIFIED]` — treat −1 colour components as copy of LDR. |
| `env_fog_controller` | `fogstart`, `fogend`, `fogcolor`, `fogcolor2`, `fogcolor_hdr`, `fogdir`, `fogblend`, `fogradial`, `farz`, `targetname` | Overrides worldspawn fog when enabled. Surveyed trainstation: fogstart 2000, fogend 8000, colour 0 0 0 (an inactive second controller) vs coast: 1024/30000 colour 232 240 216 `[VERIFIED]`. Picks: the controller the engine activates at load (`targetname` referenced by game logic — v1: use the first enabled one, log choice). |
| `env_tonemap_controller` | `targetname` (e.g. `tonemap_controller`), min/max exposure keys if present | Surveyed instances carry almost no keys (defaults). v1: fixed exposure; read keys opportunistically. |
| `color_correction` | `filename` (correction lut), `targetname`, `faderange`… | Not present in surveyed maps; later. |
| `env_cubemap` | `origin`, `cubemapsize`, `bmodels` | Brush-model cubemap override volumes; rare. Cubemap *samples* come from lump 42 regardless. |
| `sky_camera` | `origin`, `scale` (16 in surveyed maps), fog keys (mirror fog controller), `use_angles`, `angles` | 3D skybox camera (§12). |
| `info_player_start` | `origin`, `angles` (+`spawnflags` bit0 = master?) | v1 spawn point. trainstation: origin (−4690,−1186,−27), angles (0,165,0) `[VERIFIED]`. Map `angles` (pitch,yaw,roll) → view direction. |
| `prop_static` | — | **Zero instances in surveyed HL2 maps** `[VERIFIED]` — static props live in the GAME_LUMP `prps` (§6A), not entities. Do not look for them here. |
| `prop_dynamic` | `model`, `origin`, `angles`, `skin`, `modelscale`, `rendercolor/renderamt`, `fademindist/fademaxdist`, `disableshadows` | Static pose only (v1); skip animation. |
| `func_detail` | — | Zero entity instances surveyed; detail brushes are baked as plain brush models. Render models ≥1 unconditionally. |
| `func_brush` | `model` (`*N`), `origin`, `renderamt/rendercolor/rendermode`, `spawnflags` bit1 = initially invisible in surveyed examples | Invisible func_brush (e.g. `entrance_clip`, StartDisabled) must be skipped — its faces are clip-only. Rule `[UNVERIFIED]`: skip model faces for entities with `StartDisabled=1` or spawnflag initial-invisible; verify per-map. |
| `func_water_analog` / water | Brushes whose texinfo material has `$surfaceprop` = `water` (via VMT) | Water identification is by material surfaceprop, **not** entity classname. Render via faces/prims (§3.6) with water material (§10). |
| `env_sun` | `angles`, `pitch`, `material`/`overlaymaterial` (sun sprite) | Optional sun billboard; skip in v1 or render as sprite later. |

Other classes (triggers, NPCs, logic, ropes…) are ignored by the viewer except: brush entities (`func_*` with `model=*N`) define model visibility/origin offsets. Model `origin` field (dmodel.origin) is the pivot: entity `origin` positions it; faces are stored in world coords minus origin for models >0 — **must** add entity origin (surveyed model 1: faces near origin, entity supplies placement) `[VERIFIED pattern]`.

---

## 8. VPK archives

### 8.1 Shipped reality: version 2 `[VERIFIED]`

All surveyed `*_dir.vpk` files (hl2_textures, hl2_misc, platform_misc, hl2_pak) are **VPK version 2**, contradicting the brief's "VPK v1" assumption. v1 layout still must be supported for older/third-party packs (and pakfile-embedded tools may write v1), so both are specified:

| Off | v1 | v2 |
|---:|---|---|
| 0 | signature `0x55AA1234` | same |
| 4 | version = 1 | version = 2 |
| 8 | tree size u32 | tree size u32 |
| 12 | tree starts | embeddedChunkSize u32 |
| 16 | | chunkHashesSize u32 |
| 20 | | selfHashesSize u32 |
| 24 | | signatureSize u32; tree starts at 28 |

Verified: `hl2_textures_dir.vpk` = header 28 + tree 187925 + chunkHashes 35980 + selfHashes 48 + signature 296 = file length 224277 exactly `[VERIFIED]`. Hash/signature sections: ignore for reading (verify nothing at load; CRC per entry is stored but the engine does not enforce it for loose viewing — `[UNVERIFIED]`, v1 viewer: ignore).

### 8.2 Directory tree (both versions)

Sequence of NUL-terminated strings, nested loops:

```
loop ext   = cstr; if ext == "" break;
  loop dir = cstr; if dir == "" break;          // " " (space) = root directory
    loop filename = cstr; if filename == "" break;
      u32 crc
      u16 preloadBytes
      loop { u16 archiveIndex; if == 0xFFFF break; u32 offset; u32 length; }   // terminator is 2 bytes only
      preloadBytes of inline preload data     // file content prefix, stored in the dir file
```

Full path = `(dir == " " ? "" : dir + "/") + filename + "." + ext`, lowercased by the engine's filesystem; entries in shipped VPKs are already lowercase. `[VERIFIED: parsed 5232 textures, 18796 misc, 417 platform entries; tree end landed exactly on 28+treeSize]`

Chunk semantics:
- `archiveIndex == 0x7FFF`: chunk data is embedded in the `_dir.vpk` file itself (offset semantics `[UNVERIFIED]` — relative to end of header/tree in v2; appears once in hl2_pak). Handle by seeking in the dir file; exact base needs one targeted test while implementing.
- otherwise chunk lives in `<base>_<archiveIndex:03d>.vpk` (e.g. `hl2_textures_000.vpk` … `_011.vpk`), at byte `offset`, `length` bytes.
- File content = preload bytes **followed by** chunks concatenated in order.
- Surveyed 20th-anniversary sets: **preloadBytes = 0 for every entry** in textures/misc/platform (all content in numbered chunks) `[VERIFIED]` — but implement preload concatenation anyway (v1 packs and pakfiles use it).

### 8.3 Search path (shipped `hl2\gameinfo.txt`) `[VERIFIED]`

Order (first hit wins): `hl2/custom/*` → `hl2_lv.vpk` (absent here) → `hl2_sound_vo_english.vpk` → `hl2_pak.vpk` → `hl2_textures.vpk` → `hl2_sound_misc.vpk` → `hl2_misc.vpk` → `platform/platform_misc.vpk` → loose `hl2\` → loose `platform\`. Additionally the BSP PAKFILE (§13) is searched **before** all of these for that map. For v1 viewer, mount order: pakfile → hl2_textures → hl2_misc → hl2_pak → platform_misc → loose `hl2\`, `platform\`, `ep2\`, `episodic\`, `lostcoast\` (present in this install, same layout). Paths are case-insensitive; VPK provides lowercase names (§10.1).

v2 vs v1 differences beyond the header: hash sections (ignored), embedded chunks, and per-chunk (not per-file) CRCs in the hash section. Tree entry format is identical.

---

## 9. VTF textures

### 9.1 Header `[VERIFIED + SDK + noclip VTF.ts lines 259–286]`

| Off | Size | Field |
|---:|---:|---|
| 0 | 4 | signature bytes `VTF\0` (= u32 `0x00465456`) |
| 4 | 4 | version major (7) |
| 8 | 4 | version minor (surveyed on this install: **0 and 1 dominate** — 4,257 of 5,232 files are 7.0/7.1; 7.2/7.3/7.4 also occur; exactly **2 files are 7.5**). Accept 7.0–7.5 `[VERIFIED 2026-12-13]` |
| 12 | 4 | `headerSize` (varies: 64 for 7.0/7.1, 80 for 7.2, 88–112 for 7.3/7.4 incl. resource entries) |
| 16 | 2 | width u16 |
| 18 | 2 | height u16 |
| 20 | 4 | flags u32 (§9.3) |
| 24 | 2 | frames u16 |
| 26 | 2 | startFrame u16 (0xFFFF observed in samples — treat as opaque) `[VERIFIED value; semantics UNVERIFIED]` |
| 28 | 4 | padding (alignment) |
| 32 | 12 | reflectivity f32[3] — **order trap:** SDK comment says component [0] is blue (i.e. stored B,G,R); noclip labels the same floats R,G,B and never uses them. v1: ignore reflectivity (it's a vtex-computed average for legacy specular). |
| 44 | 4 | padding |
| 48 | 4 | bumpScale f32 |
| 52 | 4 | imageFormat enum (i32) |
| 56 | 1 | numMipLevels u8 |
| 57 | 4 | lowResImageFormat i32 (unaligned read; `0xFFFFFFFF`/−1 = none) |
| 61 | 1 | lowResWidth u8 |
| 62 | 1 | lowResHeight u8 |
| 63 | 1 | pad |
| 64 | 2 | depth u16 (≥7.2; pad before it makes parsers disagree — **shipped files put it at +63**, noclip reads at +65, the SDK declares +64. Tolerate all three and sanity-check: depth must be 1 for 2D textures) `[VERIFIED 2026-12-13]` |
| 68 | 4 | numResources u32 (≥7.3 only) |

Resource entries (7.3+): start at byte **80** on PC files (struct counted size is 72 — the SDK documents this compiler-padding trap explicitly) `[SDK; VERIFIED headerSize pattern]`. Each entry 8 B: type u32 (big-endian-ish FourCC read as bytes: legacy low-res `01 00 00 00`, legacy image `30 00 00 00`, sheet `10 00 00 00`, CRC `'CRC'`, LOD `'LOD'`, settings `'TS0'`), data offset u32. Flag bit in the type's top byte (`0x02` in the 4th byte per noclip) = no data chunk. Non-legacy resources are length-prefixed (u32 size at data offset). For ≤7.2: low-res image (if any) follows the header, then image data.

**Decoder census `[VERIFIED 2026-12-13]`:** `asset-vtf` decoded **all 5,232 VTFs in the shipped `hl2_textures` VPK with 0 errors**. Formats seen: DXT1/DXT3/DXT5, BGR888, RGB888, BGRA8888/BGRX8888, RGBA8888, A8, UV88, paletted, RGBA16161616F. Non-obvious facts confirmed against bytes: cubemaps store **6 faces** (not 7) in this content; mips are smallest-first in the file; `mip_count = 0/1` and NPOT occur.

### 9.2 Image data order `[VERIFIED + SDK]`

After header (+ resources for 7.3+): **for each mip level from smallest (1×1) to largest, for each frame, for each face: the mip block.** noclip reads exactly this order (their loop iterates levels high→low and `unshift`s). Cubemaps: 6 faces (order §9.4) plus a 7th spheremap face when minor < 5 (noclip `faceDataCount`; for 7.5 spheremap omitted) `[SDK comment; VERIFIED noclip lines 327–334]`.

Size per mip: uncompressed = `w*h*bpp` (w,h clamped ≥1); DXT1 (BC1) = `max(w,4)*max(h,4)/16*8`; DXT3/5 (BC2/BC3) = ×16. wgpu exposes BC1/BC2/BC3 natively on desktop — upload compressed blocks directly, no CPU decode needed for DXT1/3/5 (decode only for validation/debug).

### 9.3 Flags (selected) `[SDK]`

POINTSAMPLE 0x1, TRILINEAR 0x2, CLAMPS 0x4, CLAMPT 0x8, ANISOTROPIC 0x10, HINT_DXT5 0x20, SRGB 0x40, NORMAL 0x80, NOMIP 0x100, ONEBITALPHA 0x1000, EIGHTBITALPHA 0x2000, ENVMAP 0x4000, SSBUMP 0x08000000.

> **SRGB trap:** noclip notes "the srgb flag in the file does nothing — we have to know from the material system instead" (VTF.ts lines 328–329). Engine decides sRGB per *texture slot* ($basetexture = sRGB, $bumpmap = linear). Do not trust flag 0x40.

### 9.4 Formats — what HL2 actually ships `[VERIFIED: all 5232 hl2_textures entries]`

| Enum | Name | Count | Notes |
|---:|---|---:|---|
| 3 | BGR888 (3 B/px) | 143 | convert→RGBA add alpha=255 |
| 12 | BGRA8888 (4 B/px) | 184 | channel-swap BGRA→RGBA |
| 13 | DXT1 / BC1 (8 B/4×4) | 2790 | dominant colour format |
| 15 | DXT5 / BC3 (16 B/4×4) | 2058 | dominant alpha/normal-ish format |
| 16 | BGRX8888 | 10 | alpha := 255 |
| 22 | UV88 (2 B/px) | 19 | tangent-space data (legacy bump) |
| 24 | RGBA16161616F (8 B/px, half floats) | 21 | HDR cubemap faces |

Not present in the survey: DXT3, paletted formats, RGB565/5551. Support the table above; error (checker texture) on anything else. Cubemap VTFs (ENVMAP flag) number 23 in hl2_textures (skybox faces are *separate* single-face VTFs, §12 — don't confuse the two).

Mip count = log2(max(w,h))+1 typ.; honour `NOMIP`.

### 9.5 DXT decoding rules (for completeness / fallback decode)

- BC1 (DXT1): two RGB565 endpoints c0,c1; 2-bit indices; if c0>c1 interpolate 4 colours incl. alpha=255; else 3 colours + transparent (1-bit alpha). 
- BC2 (DXT3): 4-bit alpha per texel (16 nibbles) + BC1-style colour with c0>c1 always (4 colours).
- BC3 (DXT5): alpha block (a0,a1, 3-bit indices, either ramp) + independent colour block (same as BC1 with 4-colour ramp).
Block order in stream: BC3 alpha block first, then colour; BC2 nibbles first, then colour.

### 9.6 Pairing

VTFs are addressed only via VMTs: `$basetexture` → colour VTF, `$bumpmap` → normal VTF under `materials/`, extension `.vtf`, backslashes→forward slashes, lowercase. Bump VTFs carry NORMAL flag and DXT5/RGBA16161616F formats; `$bumpmap` sampled linear, no sRGB. Animated textures: `frames > 1` — advance by `$frame`/time in engine; v1 static frame 0 acceptable, animated water/sprite textures flagged later.

---

## 10. VMT materials

### 10.1 Parsing

KeyValues v1 (§7.1) with shipped-file quirks `[VERIFIED samples + noclip VMT.ts]`:
- Root: `"ShaderName" { … }`; shader name is the root *key* (noclip lowercases all keys incl. root — dispatch case-insensitively).
- Comments `// …` and `/* … */` (noclip also treats `#` to EOL as comment-ish — harmless to support).
- Unquoted tokens allowed from charset `[0-9a-zA-Z$%<>=/\\_,-]`; numbers may have trailing garbage letters (noclip strips them — the `printout_sheet.vmt` "y" case). Our parser preserves the exact token text and tolerates the quirk in typed getters (`get_f32` parses a leading numeric prefix), so nothing is lost on round-trip. `#` is a normal token for us, not a comment.
- **Duplicate keys: first wins** at material level (noclip `convertPairsToObj(..., supportsMultiple=false)`); nested `Proxies` blocks are multi-valued and special-cased. `%keywords` lines load extra cvars — ignore in v1.
- `Patch` shader: `"include"` + `"replace"`/`"insert"` blocks (noclip implements; Valve SDK semantics in `materialpatch.cpp`). **Our install ships 0 Patch VMTs** in `hl2_misc`/`hl2_textures`/`hl2_pak` `[VERIFIED 2026-12-13]`, but support it anyway: mods and other content roots use it heavily, and it composes real materials. Resolution is relative to `materials/` with cycle detection and a depth cap.
- Path resolution: material name `foo/bar` → `materials/foo/bar.vmt`; fallback `materials/editor/obsolete.vmt` (checker) `[VERIFIED behaviour pattern]`; also the `materials/materials/…` double-prefix fallback noclip notes.

### 10.2 Shader dispatch `[VERIFIED counts over hl2_misc .vmt survey]`

Top shipped shaders: LightmappedGeneric (2018), VertexLitGeneric (1321), UnlitGeneric (936), Sprite (204), Sky (144), SubRect, SpriteCard, DecalModulate, WorldVertexTransition, Water, UnlitTwoTexture, Refract, Modulate… Renderer mapping for v1:

| Shader | v1 look |
|---|---|
| LightmappedGeneric | World faces: base × lightmap (baked). Detail/bump/envmap as below. |
| VertexLitGeneric | Models/props: base × vertexColour × (ambient cube / baked prop lightmap), Phong spec if set. |
| UnlitGeneric | Base only (× vertex colour if `$vertexcolor`), no lighting. |
| WorldVertexTransition | `$basetexture` × vertex-alpha blend with `$basetexture2` (per-vertex alpha from face/model vertex alpha channel). |
| Water | Animated normal-distorted reflection/refraction of scene behind; v1: translucent blue-ish with `$normalmap` scroll approximation or flat translucent — must not be opaque. |
| Sky | Skybox (§12); ignore culling/fog as engine does. |
| Sprite / SpriteCard / SubRect | Billboard/quad sprites — later (skip hidden), except env_sun glow. |
| DecalModulate | Multiply-over decal surfaces (infodecal/renders) — later. |
| Refract / UnlitTwoTexture / Modulate / Eyeball / Eyes / Teeth / Cable / Wireframe / LightmappedReflective… | Later; fall back to UnlitGeneric/VertexLitGeneric approximation with `$basetexture`. |

### 10.3 Parameters that must be honoured in v1

| Param | Meaning → renderer implication |
|---|---|
| `$basetexture` | albedo VTF (sRGB) |
| `$basetexture2`, `$blendmodulatetexture` | second albedo / blend mask for WorldVertexTransition & blends |
| `$detail`, `$detailscale`, `$detailblendmode`, `$detailblendfactor` | detail texture tiled by `$detailscale` (most common extra params in survey: ~1000 files) blended per `$detailblendmode` (0=add,1=lerp-by-mask…) `[UNVERIFIED mode numbers]` — implement mode 0/1 correctly, others approximate |
| `$bumpmap` | normal map (linear). `$ssbump` 1 = screen-space tangent perturbation (approximation: treat as bumpmap in v1) `[UNVERIFIED]` |
| `$normalmapalphaenvmapmask` | envmap mask from bumpmap alpha |
| `$envmap`, `$envmaptint`, `$envmapcontrast`, `$envmapsaturation` | cubemap reflection (sampled by reflect(normal)), tinted; survey: ~1200 files set `$envmap` (often literal `env_cubemap` = use nearest lump-42 sample) |
| `$phong`, `$phongexponent`, `$phongboost`, `$phongfresnelranges` | Blinn-Phong specular from baked/dynamic lights; fresnel ranges = 3 floats "RGB at 0°,45°,90°" — v1: exponent+boost only, fresnel later |
| `$translucent`, `$alphatest`, `$alpha`, `$selfillum` | transparency / cutout (alphatest + reference via `$alphatestreference`, name **verified**, 25 shipped uses) / emissive add |
| `$vertexcolor`, `$vertexalpha` | multiply by / use vertex colour+alpha channels (BSP vertex alpha only from displacements/overlays; models from VVD) |
| `$lightmap` (on non-LightmappedGeneric) | use baked lightmap texture named instead of BSP luxels (props) |
| `$surfaceprop` | physics/sound material id — renderer uses it **only** to identify water (`water`) and solids; ~2400 files set it |
| `$surface` | shader override for surface identification (rare) |
| `$mostlyopaque` | keep in opaque pass despite alpha |
| `$nocull` | disable backface culling |
| `$skybox` 1 | material is sky (§12) |
| `$water`/`$abovewater` | water shader texture slots (surface normal / refraction tint) |
| `$model` 1 | material used on models (vertex-lit path expectations) |
| `%keywords`, `$color`, `$basealphaenvmapmask`, `$envmapmask`, `$halflambert`, `$nofog`, `$ignorez`, `$additive`, `$decal`, `$basetexturetransform` | survey-frequent; handle opportunistically: `$envmapmask`/`$basealphaenvmapmask` = envmap mask texture; others later/no for v1 |

Normalisation rule (noclip `pairs2obj` + `vmtParseVector`): keys lowercased; values are strings; numeric vectors may be `[r g b]` (0–1 floats), `{r g b}` (0–255, divide by 255), mixed braces (start delimiter decides scale), or bare space lists. Implement exactly that.

---

## 11. Models (MDL/VVD/VTX) and static props

### 11.1 Files `[VERIFIED survey]`

Per model: `models/.../<name>.mdl` (skeleton, materials, LOD tree), `.vvd` (vertex data), `.vt`x (optimised strips, DX90 flavour), `.phy` (Havok collision — presence only matters in v1; do not parse). hl2_misc counts: 2209 mdl, 2171 vvd, 6516 vtx (multiple LOD `.vtx` files `modeldx90.vtx`, `.vtx` per LOD via `lod1` suffix conventions), 1955 phy `[VERIFIED]`.

MDL header: magic `IDST` @0, version i32 @4 — **surveyed sample of 600: v44 ×578, v48 ×19, v45 ×3** `[VERIFIED sample]`. HL2 ships predominantly **44**, some 48 (newer props), 49 elsewhere in Source. noclip supports 44–49 and reads v48/49's `studiohdr2index` at 0x190 for extra LOD data (lines 1031, 634). v1 viewer: support 44 + 48 (same core layout; 48 adds fields after the classic Kd-tree offsets — read via header's own count/index fields, never fixed strides beyond the well-known header prefix). Header prefix used by noclip (Studio.ts 631–671): checksum @8 (must match VVD/VTX), name 64 B @12, length @76, eyePosition @80, illumPosition @92, hull min/max @104/116, view min/max @128/140, flags @152 (`0x02` = static_prop `[UNVERIFIED bit]`), numbones @156, boneindex @160. `$staticprop` in QC ⇒ flag; static props are placed unskinned regardless.

Body structure: bodyparts[] → models[] (submodels: name, nummeshes, meshindex, numvertices, vertexindex, tangentsindex) → meshes[] (skinref → material name via skin families, vert counts/offsets). Materials: MDL texture table is a list of material *names* (paths relative to search dirs — same resolution as VMT names) + VTX material-replacement lists per LOD (noclip lines 1112–1150). Bones/animations/controllers: parse counts only if needed for placement; static props need the root transform only.

### 11.2 VVD (version 4) `[VERIFIED via noclip Studio.ts 1036–1088]`

Magic `IDSV`, version 4 @4, checksum @8 (= MDL), numLODs @12, numLODVertexes[8] @16, numFixups @48, fixupTableStart @52, vertexDataStart @56, tangentDataStart @60.
Vertex record **48 B**: boneWeights f32[3] @0, boneIndices u8[3] @12, numBones u8 @15, position vec3 @16, normal vec3 @28, uv vec2 @40. Tangent record **16 B** separate array: tangent vec3 @0, tangentW f32 @12 (±1). Fixups remap MDL-space vertex indices → VVD-space via (lod, copySrc, count) runs.

For static props: ignore bone weights/indices (identity skin), take position+normal+uv+tangent as-is.

### 11.3 VTX (version 7) `[VERIFIED via noclip Studio.ts 1090–1106, 1226–1480]`

Header: version=7 @0 (u32, no magic), maxBones* @8…, checksum @16 (= MDL), numLODs @20 (= VVD), materialReplacementListOffset @24, numBodyParts @28 (=MDL), bodyPartOffset @32. BodyPart→LOD (switchPoint f32)→Mesh (numStripGroups, flags)→StripGroup (numVerts @0, vertOffset @4, numIndices @8, indexOffset @12, numStrips @16, stripOffset @20, flags @24; **+8 B topology fields when MDL ≥ 49**)→ Strips (numIndices, indexOffset, vertOffset, boneCount, flags, boneAssignment…). Per-vertex VTX record (9 B): boneWeightIdx u8[3], numBones u8, origMeshVertID u16, boneID u8[3]. Indices are u16 into the strip-group's vertex run. Hardware-skin groups encode a per-strip bone remap table; static props: use one strip group, ignore remap.

LOD choice in v1: always LOD 0 (all triangles). Switch points are distance-based; ignoring them is a perf issue, not correctness.

### 11.4 Static/detail props in the BSP — GAME_LUMP `prps`/`prpd` (modern `sprp`/`dprp`)

Normative layouts, version strides (prps v4=56/v5=60/v6=64; prpd v4=52), the absolute-`fileofs` rule, and observed counts are specified in **§6A** (inserted with the geometry sections because this data is mandatory, not optional). Placement summary: transform = T(origin)·R(QAngle degrees)·S(1) (no uniform scale in shipped prps ≤ v6) applied to LOD0; cull by prop leaf list ∩ PVS; light by §6.3 (lighting origin only when flag 0x02). Detail sprites render from the `prpd` sprite dict into the worldspawn `detailmaterial` atlas; `detail.vbsp` is compile-time text and is not parsed at runtime (§6A.4).

### 11.5 Compiled shader cache — `shaders/fxc/*.vcs` (not needed)

The install ships precompiled DX9 shader blobs under `shaders/fxc/` (366 `.vcs` entries in hl2_misc, plus legacy `shaders/vsh|psh/*.vcs`) `[VERIFIED]`. These are Valve's compiled HLSL bytecode for the original D3D9 renderer. **v1 viewer does not need them**: we compile our own wgpu shaders from the VMT parameter semantics in §10. Ignore `.vcs` entirely; do not mount `shaders/fxc` specially.

---

## 12. Skybox

- `worldspawn.skyname` (e.g. `sky_day01_01_hdr`) `[VERIFIED]`. Faces whose texinfo material is a sky material (shader `Sky`, or texinfo flags SKY/SKY2D) are not drawn as world geometry. Shader dispatch is case-insensitive; shipped sky VMTs use lowercase `sky` (144 uses) even though the SDK constant is `Sky`.
- 2D sky: six single-face VTFs in hl2_textures: `materials/skybox/<skyname>rt.vtf`, `lf`, `bk`, `ft`, `up`, `dn` (plus matching `.vmt`s shipping as `Sky` materials) `[VERIFIED names]` — note suffixes are appended **without separator** (`…_hdrrt.vtf`). Cube order for rendering: rt=+x, lf=−x, bk=+y, ft=−y, up=+z, dn=−z `[UNVERIFIED sign conventions — verify against a horizon landmark]`.
- The skybox is rendered **camera-centred**: it never translates with the viewer (only rotates). Implement as a fullscreen/background cube with view rotation only, depth = far.
- 3D skybox: `sky_camera` entity with `scale` (typically 16). The "sky" region of the map (separate brush geometry, often in a sealed area around the camera origin) is rendered with the camera transformed: `eye_sky = (eye_world − cam.origin)/scale + cam.origin` conceptually — i.e. geometry at 1/16 scale around the sky camera origin, drawn through the main view. Leaves with LEAF_FLAGS_SKY (0x01) in PVS trigger it `[SDK]`. v1 approach: render sky-model faces (faces in leaves flagged sky, found via sky_camera's headnode subtree `[UNVERIFIED exact selection rule]`) with the scaled transform, no PVS culling, after opaque world. Fog for the sky comes from `sky_camera`'s own fog keys (surveyed mirrors of the fog controller) `[VERIFIED pattern]`.
- `env_cubemap` material override: `$envmap "env_cubemap"` samples use the nearest lump-42 cubemap sample, whose baked cubemap files live at `materials/maps/<mapname>/c<x>_<y>_<z>.vtf` (suffix `.hdr` when using HDR lighting) `[VERIFIED vs noclip cubemap filename code]`.
- **Synthetic TEXDATA entries:** a map's texture table also contains pseudo-materials of the form `maps/<mapname>/<base>_<x>_<y>_<z>` (cubemap-build copies). They have **no `.vmt`**, but the `<base>` is the real material and the trailing three tokens are the cubemap origin as `i32`. **Retarget them:** strip `maps/<map>/` and the trailing `_<x>_<y>_<z>`, then resolve `<base>` normally `[VERIFIED 2026-12-13: 215/216 synthetic chunks on trainstation retarget successfully; textured chunks rise 126/342 → 341/342, and the floor/benches that were flat in the first textured build became correct]`. Do not render them flat or skip them — they carry real faces.

---

## 13. Practical notes

### 13.1 PAKFILE (lump 40)

ZIP archive (starts `PK\x03\x04`, central directory present) `[VERIFIED]`, 4.3 MB in trainstation_01, 48 MB in citadel_02. Search it **first** for that map (custom content, cubemaps, sounds). Implement a minimal read-only ZIP reader (stored + deflate; entries are paths like `materials/...`). Missing-name fallthrough to VPKs is normal.

### 13.2 Degenerate inputs

- `d2_coast_02.bsp` is 0 bytes — clean error path `[VERIFIED]`. v19 maps (`intro`, `credits`, old backgrounds) lack HDR lumps and use leaf v0 — fallback paths in §1.2/§2.2 cover them.
- Faces with `lightofs=-1`, texinfo `NODRAW` (0x80): skip geometry entirely for NODRAW (tools/Trans textures are editor-only) `[SDK]`; keep SKY faces out (§12).

### 13.3 Verification toolkit (how every `[VERIFIED]` claim above was checked)

1. `bin\vbspinfo.exe <map>.bsp` — object counts/sizes per lump type; correlate `length = count × elemSize` to identify lump indices (§1.2) and confirm e.g. `prps` = 31834 inside the game lump.
2. PowerShell + Python one-liners (inline, no files written): parse the 1036-byte header, dump lump directory; slice lumps by offset/length; unpack structs at candidate offsets and test value plausibility (e.g. styles pattern at 16 vs 14, `fistedge` growth, Newell-vs-plane winding statistics, cube-model inward-normal test).
3. VPK directory walk (own 30-line parser in the shell) → entry census by extension/format; fetch individual VTF/VMT/MDL payloads by chunk offsets to sample headers/versions/shader names.
4. `hl2\gameinfo.txt` for search-path order; entity lump greps for field spellings (`maxpropscreenwidth`) and class censuses.


---

## 14. Open questions / must-verify while implementing

1. **Winding × coordinate handedness**: §3.2 gives stored-order facts; lock the wgpu front-face combination with a cube-model test (model 1 of trainstation_01) before building content pipelines.
2. **V-flip** for texture/lightmap sampling (§3.4) — one asymmetric-texture screenshot settles it.
3. **Displacement alpha scale** and **lump-34 lightmap positions** (§4.1) — inspect a p4 displacement (`d1_canals_07`) and a non-zero-alpha disp vert.
4. **DISP_TRIS tag-0 triangles** — do they render? Compare coast terrain hole-presence with tags skipped vs included.
5. **Ambient cube axis order** (§6.3) and **static-prop lightmap path** per map flags (§6.3/§11.4).
6. **`func_brush` invisibility rule** (§7.3) and brush-model origin application for entities with non-zero `origin` but model faces stored in world space — verify against `func_brush` model 33 in trainstation_01.
7. **VPK 0x7FFF embedded chunk offset base** (§8.2) — one entry in hl2_pak; targeted hex test.
8. **VTF reflectivity channel order / headerSize vs resource-table start for 7.4** (§9.1) — parser should prefer the resource table (entries at 80) over `headerSize` arithmetic; validate against all 5232 shipped VTFs (headerSize ∈ {64,80,88,96,104,112}).
9. **$detailblendmode numbers**, **$phongfresnelranges semantics**, **$alphatestreference name** (§10.3).
10. **Sky cubemap face signs** (§12) and **3D-sky face selection rule**.
11. **`minTess` = 0x80000000 / smoothingAngle = 0** in all surveyed disps — confirm no shipped map uses non-default values before ignoring forever (sampled 3 maps, ~550 disps). **Fog controller selection** when several exist (§7.3) — what does the engine activate at map load without game logic?
12. **Game-lump leftovers:** `tlpd`/`hlpd` style-index-to-lightstyle mapping (records themselves now parsed: `u32 count` + 5-byte `ColorRGBExp32 + style`) (§6A.1); `prpd` `lightStyles` i32 packing (§6A.3); shape-cross/shape-tri detail types (never in shipped census); sprite `orientation` 1/2 quad construction; prps solidity enum (§6A.2); runtime `detail.vbsp` resolution trigger (§6A.4). **Per-content-root 4CC check:** run the §6A.5 dump on one map each in `ep2\`, `episodic\`, `lostcoast\`, `hl2mp\` (and any Portal root) before trusting legacy-vs-modern mapping there — 20th-anniversary HL2 is legacy, other roots unverified.

---

## 15. Cross-check against noclip.website

Source: `https://github.com/magcius/noclip.website` (MIT; files fetched raw from `raw.githubusercontent.com/magcius/noclip.website/main/src/SourceEngine/…`). Verdicts per file: AGREE / DISAGREE / THEIR-CODE-IS-BROADER / CANNOT-VERIFY. Trust order where disagreeing: shipped bytes > SDK headers > noclip.

### 15.1 `BSPFile.ts` (2191 lines) — mostly AGREE, two DISAGREEs

- AGREE: lump indices (§1.2) incl. VERTNORMALS=30/VERTNORMALINDICES=31, GAME_LUMP=35, FACES_HDR=58 (their `LumpType` enum); face field offsets (styles @0x10, lightofs @0x14, LM size @0x24 — lines 1490–1500, 1721–1737) **confirming the offset-14 fogVolumeID short**; surfedge walk (lines 1379–1385); nodes/models/texinfo/texdata offsets; leaf v0/v1 handling incl. stride arithmetic (lines 1525–1657); vis RLE (§5, `BSPVisibility`); tangent sign derivation (lines 1739–1750); displacement corner rotation by `startPosition` (lines 1777–1795) and grid indexing (1814–1825); cubemap filename synthesis (§12); their game-lump lookup uses modern `dprp`/`sprp` IDs only (BSPFile.ts getGameLumpData) — our parser must match HL2 legacy `prpd`/`prps` first (§6A).
- **Fact noclip revealed that we had missed**: vertnormalindices are packed **sequentially per face vertex in face order** (lines 1474–1485) — we verified this against shipped counts (§3.3). Also: faces with primitives (m_NumPrims>0) take indices from PRIMINDICES instead of a fan (lines 1868–1896) — adopted in §3.6.
- DISAGREE (ddispinfo packed offsets): they read lightmap-alpha/sample-position starts at bytes 38/42; shipped files are 4-aligned at 40/44 with garbage pad at 38–39 `[VERIFIED]`. They never use those fields. Trust shipped bytes (§2.9).
- DISAGREE (displacement lightmaps/tris): they ignore lump 34 sample positions, lump 48 tri tags, and `m_AllowedVerts`, using regular grid fractions — an approximation, not engine behaviour. Acceptable for v1 with the flagged visual risk (§4.3); shipped/SDK semantics win for exactness.
- THEIR-CODE-IS-BROADER: BSP versions 19–22 asserted; L4D2 lump-entry field order variant; LZMA-compressed lumps/game-lumps (§1.1, §11.4); worldlight v1 with shadow offset (§2.10); primitive stride 16 in v22 (lines 1870–1884); HDR-prefers-HDR lump selection with LDR fallback (theirs `preferHDR=true` hardcoded). None of the broader paths trigger on HL2 v20 files.

### 15.2 `VPK.ts` (178 lines) — AGREE, one CANNOT-VERIFY

- AGREE: signature/version handling for **both v1 and v2** (lines 26–44; comment "only handles newest version" is stale relative to their own code); tree walk with space-dir rule; chunk terminator = lone u16 `0xFFFF`; preload/metadata bytes precede chunks (lines 74–102, 125–163); archive file naming `_<idx:03d>.vpk` (line 118) — all match §8 `[VERIFIED against shipped trees]`.
- CANNOT-VERIFY / likely bug: chunk with `archiveIndex == 0x7FFF` — they push it as a normal chunk and would fetch `<base>_7FF.vpk`, which does not exist; embedded-in-dir resolution is not implemented there. Shipped HL2 sets have exactly one such chunk (hl2_pak), so the gap is invisible in practice. We specify §8.2 from the format definition and flag the offset base as to-verify.

### 15.3 `VTF.ts` (422 lines) — AGREE, format list narrower `[VERIFIED]`

- AGREE: header offsets incl. reflectivity @32/36/40, bumpScale @48, format @52, mips @56, low-res fields @57–62, depth read at 0x41, numResources @0x44 for ≥7.3, resource entries starting at dataIdx 0x50 (lines 259–313) — matches §9.1 incl. the 72-vs-80 padding trap; legacy resource ids `0x01000000`/`0x30000000` checked as big-endian-read u32s are consistent with the byte-wise FourCCs.
- AGREE: disk mip order smallest→largest (lines 355–366), cubemap = ENVMAP flag with 6 faces + 1 spheremap face for minor <5 (lines 327–334), DXT1→BC1/DXT3→BC2/DXT5→BC3 GPU pass-through (lines 82–89) — same plan as §9.2.
- THEIR-CODE-IS-BROADER/NARROWER: version asserted 7.0–7.5 (broader); format enum omits paletted/565 formats entirely (throws) — consistent with our shipped survey (none present). **Useful missed fact**: their comment that the VTF SRGB flag "does nothing" and sRGB is a material-slot property (§9.3) — adopted.
- DISAGREE (minor): reflectivity components labelled R,G,B there vs SDK's B,G,R note — they never consume the values; we ignore reflectivity in v1 (§9.1).

### 15.4 `VMT.ts` (303 lines) — AGREE

- AGREE with §10.1 quirks, with line-level confirmation: comment handling incl. `/* */` and `#` (lines 48-75), unquoted-token charset (line 141), trailing-garbage numbers (lines 132-138), keys lowercased in `pair()` (line 164), duplicate keys first-wins at top level with `Proxies` multi-value special case (lines 170-258), `Patch` include/replace/insert (lines 251-275), vector scale by leading brace (lines 278-286). Their `parseVMT` fallback chain (`materials/materials/…`, then `editor/obsolete.vmt`) matches §10.1. Difference from our parser: we keep duplicate keys in order and preserve scalar text; `#` is a token, not a comment.
- CANNOT-VERIFY: shader-name → parameter-consumption semantics live in their `Materials/` directory (not reviewed here); §10.2/10.3 rest on shipped VMT census + SDK knowledge, tagged accordingly.

### 15.5 `Studio.ts` (2208 lines) — AGREE, broader versions

- AGREE: MDL versions supported 44–49 (line 634) vs shipped dominance of 44 with some 48 (§11.1); VVD v4 header + fixup remapping semantics (lines 1036–1088); VTX v7 header/checksum/body-part assertions (lines 1090–1110); VVD vertex = 48 B (weights f32[3], boneIdx u8[3]+numBones u8, pos, normal, uv) and tangent = 16 B records (lines 1348–1409) — adopted as §11.2 (cross-checked only against noclip for stride, `[VERIFIED]` indirectly: HL2 models render in their viewer, and header checksums/LOD counts align).
- THEIR-CODE-IS-BROADER: MDL ≥49 VTX topology strides (+8 B per strip group/strip, lines 1270–1280), DX90-only strip-group assumption (lines 1258–1265), extra-vertex-data texcoord1 path (lines 1052–1073). For HL2 v44 props, index/strip-group handling is identical to §11.3.

### 15.6 `Scenes_HalfLife2.ts` (136 lines) — AGREE on content roots, narrower than `gameinfo.txt`

- AGREE: HL2 content root `hl2/` with maps at `hl2/maps/<id>.bsp` and materials mounted from `hl2_textures` + `hl2_misc` VPKs (lines 6–24) — the two mounts that matter for rendering.
- DISAGREE (by omission): they do not mount `hl2_pak`, `platform_misc`, sound VPKs, or loose files, and have no pakfile-first rule (pakfile handled inside BSPFile). Shipped `gameinfo.txt` order (§8.3) is authoritative for our viewer; platform_misc is required for some UI/editor materials. Trust shipped `gameinfo.txt`.

**Biggest noclip contributions adopted:** vertnormalindices sequential packing (§3.3), displacement corner rotation (§4.2), VTF sRGB-flag-is-ignored (§9.3), VMT duplicate-key/first-wins + brace-scale rules (§10.3). **Biggest noclip errors found:** ddispinfo unaligned offsets (§2.9), VPK 0x7FFF embedded chunks unimplemented (§15.2).

---

## References

VDC wiki fetch status: `developer.valvesoftware.com` returned an Anubis bot-check to automated fetch on 2026-12-13 `[UNVERIFIED — web unavailable via fetch]`; pages below were corroborated where possible by search snippets, shipped bytes, and Valve's SDK headers. Assessments: **authoritative** = matches shipped files; **stale** = predates 20th-anniversary rebuild; **contradicted** = shipped bytes differ.

- BSP file format — https://developer.valvesoftware.com/wiki/BSP_(Source) — authoritative on core structs (dface 56 B confirmed by snippet + shipped bytes); lump list incomplete vs §1.2 (omits HDR/ambient/game-lump lumps) → treat as stale for the lump table, authoritative for struct shapes. Also: https://developer.valvesoftware.com/wiki/BSP_(Source)/Game-Specific — L4D2 variant notes (lump entry order) are real but irrelevant to HL2 v20.
- VPK — https://developer.valvesoftware.com/wiki/VPK — **contradicted by shipped files on version**: describes v1 prominently; the 20th-anniversary install ships v2 dirs (§8.1). Tree format itself agrees `[VERIFIED]`.
- VTF — https://developer.valvesoftware.com/wiki/Valve_Texture_File — authoritative on layout/resource entries (matches SDK `vtf.h` and shipped headers); survey formats in §9.4 are narrower than the page's full enum. Alternate title seen in search: https://developer.valvesoftware.com/wiki/VTF_(Valve_Texture_Format)
- VMT — https://developer.valvesoftware.com/wiki/VMT — authoritative on KeyValues syntax and Patch/Proxies; parameter semantics split across sub-pages (next item).
- `$` VMT parameters — https://developer.valvesoftware.com/wiki/Category:VMT_parameters (per-parameter articles under the VMT page, e.g. `$basetexture`) — generally authoritative but incomplete/stale corners (e.g. `$detailblendmode` enumerations vary by source) → shipped `.vmt` census (§10.3 counts) wins for prevalence, page for meaning. `[UNVERIFIED — web unavailable]`
- MDL file format — https://developer.valvesoftware.com/wiki/MDL — correct on IDST/VVD/VTX relationship; version coverage (44–49) better taken from noclip/SDK-headers consensus. `[UNVERIFIED — web unavailable]`
- Lightmap — https://developer.valvesoftware.com/wiki/Lightmaps (see also the BSP page's lighting section) — conceptually authoritative (luxel size, styles); RGBExp32 exponent detail is in SDK headers/code, not the wiki prose. `[UNVERIFIED — web unavailable]`
- Displacements — https://developer.valvesoftware.com/wiki/Displacements — authoritative on power/corner concepts; corner-order diagram matches SDK neighbor comments (§2.9/§4). `[UNVERIFIED — web unavailable]`
- Entities / KeyValues — https://developer.valvesoftware.com/wiki/KeyValues and https://developer.valvesoftware.com/wiki/Entities — authoritative on syntax; field spellings in shipped files (`maxpropscreenwidth`) override page examples. `[UNVERIFIED — web unavailable]`
- Cubemaps — https://developer.valvesoftware.com/wiki/Cubemaps — authoritative on `env_cubemap`, lump-42 samples and `maps/<map>/c…` naming (matches §12). `[UNVERIFIED — web unavailable]`
- Skybox — https://developer.valvesoftware.com/wiki/Skybox — authoritative on `skyname` suffixes and 3D-sky `sky_camera` scale; suffix-append-without-separator and camera-centred rule verified against shipped VPK names (§12). `[UNVERIFIED — web unavailable]`

Non-wiki authorities actually relied on: Valve `source-sdk-2013` `src/public/bspfile.h` and `src/public/vtf/vtf.h` (fetched raw from github.com/ValveSoftware/source-sdk-2013) — authoritative for struct layouts where they agree with shipped bytes; and noclip.website (MIT) per §15.
