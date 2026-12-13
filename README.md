# source-rs — Half-Life 2 map viewer (Rust + wgpu)

[![CI](https://github.com/wowsha/source-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/wowsha/source-rs/actions/workflows/ci.yml)

A from-scratch reimplementation of Source 1 formats and rendering in Rust on
wgpu, starting as a map viewer for your own Half-Life 2 install.

**Status:** early. The format readers (KeyValues, VPK, BSP) are in, fuzz-tested
and verified against all 78 shipped HL2 maps; the windowed viewer is next.
No gameplay, weapons, NPCs or networking — this is a viewer first.

## Build and run

Requires a stable Rust toolchain (1.85+) and a GPU with a working Vulkan, DX12
or Metal driver.

```sh
cargo run -p source-rs                 # viewer (stub until M1)
cargo x bsp-info <map.bsp>             # dump a map's lump table and census
cargo x vpk-list <pack>_dir.vpk        # list archive contents
cargo test --workspace                 # content-gated tests skip cleanly
```

Examples in the docs use `$env:HL2_DIR` (PowerShell) as a placeholder for your
own install; on Linux/macOS use `$HL2_DIR`.

## Content

No game assets live in this repository or in CI. Point `HL2_DIR` at your own
licensed Half-Life 2 installation (e.g. `…/steamapps/common/Half-Life 2`) or
pass `--content <dir>`; content is read locally at runtime. Tests that need
real content print a `SKIP:` line when the variable is unset.

## Platforms

Windows, Linux and macOS are supported targets and are all built and tested in
CI. The renderer (M1+) uses wgpu, so any backend wgpu supports on your machine
works: DX12 or Vulkan on Windows, Vulkan on Linux, Metal on macOS.

Plan and design docs: [`docs/README.md`](docs/README.md).

## Releases

Prebuilt archives for Windows, Linux and macOS are attached to GitHub
Releases by the `v*` tag workflow: each `source-rs-<version>-<os>-<arch>`
`.zip`/`.tar.gz` contains only the binary, `README.md`, `LICENSE` and
`NOTICE` — no game assets, fonts or skins, ever. You must own Half-Life 2;
see [`docs/PACKAGING.md`](docs/PACKAGING.md) for build and run notes.

## License

MIT — our code only. Third-party references and attributions are listed in
[`NOTICE`](NOTICE). Valve game content is never distributed here.

Not affiliated with Valve. Half-Life 2 is a trademark of Valve Corporation;
you must own the game to use this project.
