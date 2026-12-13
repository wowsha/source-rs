# HL2 Viewer — planning doc set

Read in this order. Every doc is written for a coding agent with no conversation
history: claims carry a verification method or an `[UNVERIFIED]` marker, and open
decisions are stated as open.

| Order | Doc | Purpose |
|---|---|---|
| 1 | [`00-OVERVIEW.md`](00-OVERVIEW.md) | Scope, locked decisions (D1–D10), in/out of scope, done criteria, vocabulary, prior art |
| 2 | [`CRATE_MAP.md`](CRATE_MAP.md) | Cargo workspace, 16 crates, boundaries, dependencies, testing layout, bootstrap order |
| 3 | [`ROADMAP.md`](ROADMAP.md) | Milestones M0–M8, acceptance criteria, parallel tracks, `RenderScene` contract, post-v1 backlog |
| 4 | [`RISKS.md`](RISKS.md) | Risk register R-01…R-24, top-5 contingencies, early spikes, legal rules |
| 5 | [`FORMATS.md`](FORMATS.md) | BSP/VPK/VTF/VMT/MDL byte layouts, game lump (`prps`/`prpd`), parse order |
| 6 | [`WORLD.md`](WORLD.md) | Load pipeline, chunking, PVS, props, detail props, overlays, sky, collision data |
| 7 | [`RENDERER.md`](RENDERER.md) | wgpu frame graph, bind groups, pipeline variants, Source shader transliteration |
| 8 | [`PLAYER.md`](PLAYER.md) | Movement constants, camera, input, cvars, console, timing, parity checks |
| 9 | [`VERIFICATION.md`](VERIFICATION.md) | Dated evidence log: game-lump layouts, jump constants, pinned reference SHAs, pending checks |
| 10 | [`ROADMAP_PHASE2.md`](ROADMAP_PHASE2.md) | Playable-HL2 milestones P0–P8: entity runtime, physics, animation, AI, combat, audio/UI, campaign |

## Ground rules that span all docs

- **Content never enters the repo.** `HL2_DIR` / `--content` only; see `NOTICE`.
- **Authority order**: shipped bytes > Source SDK 2013 > VDC wiki > noclip.website.
- **Shaders**: reimplement Source stdshader math in original WGSL; no HLSL copying.
- **v1 is a viewer.** No NPCs, weapons, physics objects, or networking.
- **Shaders aim for "that's HL2", not 1:1** (D11); diffs are diagnostics.
- **Post-v1:** Rapier physics (D12), VGUI-like UI (D13), eventual public release (D14).
- **Every milestone is demoable**, or it is not done.
- **Milestones advance automatically** (V9): when one is met, the next starts; polish becomes backlog, not a blocker.

## Reference checkouts (optional, local only)

```
ref/noclip             noclip.website  @ 2cebac2a5d1d7c44535397a14f51e764ca823767 (MIT)
ref/source-sdk-2013    source-sdk-2013 @ 80092f45d567dd680e798f1f9245e719f5fe2155 (spec only)
```

Both are gitignored and never built or vendored. `cargo x ref-fetch` (planned) recreates
them at those SHAs.
