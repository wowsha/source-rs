# source-rs — Half-Life 2 map viewer (Rust + wgpu)

A from-scratch reimplementation of Source 1 formats and rendering in Rust on
wgpu, starting as a map viewer for your own Half-Life 2 install. Early: the
format readers (KeyValues, VPK, BSP) are in and unit-tested with synthetic
fixtures; the windowed viewer is next.

## Run

```sh
cargo run -p source-rs            # viewer (stub for now)
cargo x bsp-info <map.bsp>        # dump a map's lump table
```

## Content

No game assets live in this repo (or in CI). Set `HL2_DIR` to your own
licensed Half-Life 2 install (e.g. `…\steamapps\common\Half-Life 2`) or pass
`--content <dir>`; content is read locally at runtime. Content-gated tests
skip cleanly when `HL2_DIR` is unset.

Plan and design docs: [`docs/README.md`](docs/README.md).

License: MIT (our code only; see `NOTICE`).

Not affiliated with Valve. Half-Life 2 is a Valve Corporation trademark; you
must own the game to use this project.
