# Packaging — building and releases

How to build `source-rs` locally, what a release archive contains (and what
it never contains), and how the release workflow works. The binding rules are
in `docs/00-OVERVIEW.md` §2/§4 and `docs/RISKS.md` R-12/R-18; this doc is the
user-facing summary of them.

## The content rule (applies everywhere)

- **You must own Half-Life 2.** `source-rs` contains no Valve game content
  and works only with a licensed install on your own machine. Not affiliated
  with Valve; Half-Life 2 is a trademark of Valve Corporation.
- No game assets — maps (`.bsp`), packs (`.vpk`), textures/materials
  (`.vtf`/`.vmt`), models (`.mdl` etc.), **fonts, VGUI schemes or skins**,
  screenshots — ever enter this repository, CI, or a release archive.
  Content is read locally at runtime from your install.
- Point the viewer at your install with `--content <dir>` or the `HL2_DIR`
  environment variable (the flag wins when both are set):

  ```sh
  # Windows (PowerShell)
  $env:HL2_DIR = "<path to Half-Life 2>"
  .\target\release\source-rs.exe --content $env:HL2_DIR --map maps/d1_trainstation_01.bsp

  # Linux / macOS
  export HL2_DIR="$HOME/.steam/steam/steamapps/common/Half-Life 2"
  ./target/release/source-rs --content "$HL2_DIR" --map maps/d1_trainstation_01.bsp
  ```

  `HL2_DIR` is the Half-Life 2 install root (the directory containing the
  `hl2\`/`hl2/` folder), e.g. `…/steamapps/common/Half-Life 2`. Tests and CI
  run with `HL2_DIR` unset and simply skip the content-gated cases.

## Build locally

Prerequisites on every platform: stable Rust (1.85+, via
[rustup](https://rustup.rs)) and a GPU with a working driver for the OS
backend wgpu picks there (see per-OS notes below).

```sh
git clone https://github.com/wowsha/source-rs.git
cd source-rs
cargo test --workspace                 # no HL2_DIR needed; content tests skip
cargo build --release -p source-rs     # the shipped binary (thin LTO, 1 CGU)
cargo run-release -- --help            # optimized run (same as cargo run --release -p source-rs --)
cargo run-release-fast -- --help       # faster local compile: release opts, LTO off, 16 CGUs
cargo run -p source-rs -- --help       # debug run (unoptimized)
```

For play and performance checks use an optimized launch (`cargo run-release -- ...`
or the quicker-to-compile local `cargo run-release-fast -- ...`, which writes to
`target/release-fast/`). The debug launch (`cargo run -p source-rs`) is
unoptimized and much slower at map loading and per-frame simulation; if a debug
run is needed, expect lower frame rates and coarser timing. Local contributors
can also override the shipped profile's slow LTO step directly, e.g.
`CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 cargo run-release -- ...`.
Shipping/release archives still use `cargo build --release -p source-rs`.

The binary is `source-rs` (`source-rs.exe` on Windows) in
`target/release/`. From-source builds are unsigned (see macOS/Windows notes).

### Windows

- Backend: DX12 or Vulkan, whichever wgpu finds first. Keep your GPU driver
  reasonably current; there is no bundled driver and no installer.
- Binary: `target\release\source-rs.exe`. Set `$env:HL2_DIR` in PowerShell
  as shown above, or pass `--content`.
- Release builds are **not code-signed**, so SmartScreen may show a warning
  on first run ("More info" → "Run anyway"). That is expected for v1.

### Linux

- Backend: **Vulkan is required.** You need a working Vulkan driver for your
  GPU (Mesa for AMD/Intel, the vendor driver for NVIDIA) — `vulkaninfo`
  (from `vulkan-tools`) listing your GPU is a good pre-flight check. If wgpu
  reports no adapter, fix the driver before filing a bug.
- Binary: `target/release/source-rs`.
- Steam content paths to try for `HL2_DIR`, depending on how Steam was
  installed; confirm the exact library location in Steam →
  Settings → Storage if none of these match:

  ```text
  ~/.steam/steam/steamapps/common/Half-Life 2
  ~/.local/share/Steam/steamapps/common/Half-Life 2
  ```

### macOS

- Backend: Metal (via wgpu). Current release archives are built for Apple
  Silicon (`arm64`); on an Intel Mac, build from source instead.
- Binary: `target/release/source-rs` (a plain executable, launched from a
  terminal — there is no `.app` bundle in v1).
- **Unsigned builds and Gatekeeper:** v1 archives are unsigned developer
  builds with **no notarization**. On first launch macOS will refuse to open
  a downloaded binary with a warning like *“cannot be opened because the
  developer cannot be verified”*. Right-click (or Control-click) the binary
  in Finder → **Open** → **Open** to allow it once, or clear the quarantine
  flag from a terminal:

  ```sh
  xattr -d com.apple.quarantine ./source-rs
  ```

  Signing/notarization is a later step, not part of v1 (`docs/RISKS.md`
  R-18; unsigned-dev-build path documented honestly rather than faked).

## What a release contains

One archive per OS, named
`source-rs-<version>-<os>-<arch>.zip` (Windows) or `.tar.gz` (Linux/macOS) —
e.g. `source-rs-0.1.0-windows-x86_64.zip` for tag `v0.1.0`:

| Archive | OS / arch | Format |
|---|---|---|
| `source-rs-<version>-windows-x86_64.zip` | Windows, x86_64 | `.zip` |
| `source-rs-<version>-linux-x86_64.tar.gz` | Linux, x86_64 | `.tar.gz` |
| `source-rs-<version>-macos-arm64.tar.gz` | macOS, Apple Silicon | `.tar.gz` |

Each archive contains exactly four files: the `source-rs` binary
(`source-rs.exe` on Windows), `README.md`, `LICENSE` (MIT, our code only)
and `NOTICE`.

Explicitly **not** in any archive: game assets of any kind, Valve fonts,
VGUI schemes/skins, screenshots, configuration containing your paths, or
anything from `HL2_DIR`. Extract, then run the binary with `--content` /
`HL2_DIR` pointing at your own Half-Life 2 install.

## How releases are made

`.github/workflows/release.yml` triggers on tags matching `v*` (and
`workflow_dispatch` for a manual run). A `verify` job on Ubuntu first runs
`cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D
warnings` and the tracked-assets check (the same gates as CI). For each of
`windows-latest`, `ubuntu-latest` and `macos-latest` it then: installs stable
Rust, runs `cargo test --workspace` with `HL2_DIR` unset (the same test run as
CI), builds with `cargo build --release -p source-rs`, packages the four files
above, and verifies the archive contains exactly those four entries (and no
game-content/screenshot extensions) before uploading it. A final job (the only
one with `contents: write`) attaches all three archives to a GitHub Release
named after the tag. Manual dispatch from a non-tag ref packages the workspace
version (`Cargo.toml`) as `v<version>` — dispatch from the intended release
tag/commit only.

## Release checklist

- [ ] Workspace version in `Cargo.toml` matches the intended tag, CI green
      on that commit (fmt, clippy, no-assets check, tests on all three OSes).
- [ ] `git status` clean of game content; no screenshots/assets staged
      (`docs/RISKS.md` R-12).
- [ ] Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`
      (or dispatch *Release* from that tag).
- [ ] Workflow completes: all three archives attached to the GitHub Release.
- [ ] List one archive from each OS and confirm it contains only the binary,
      `README.md`, `LICENSE`, `NOTICE` — nothing else.
- [ ] Smoke-test each archive on a clean machine/VM or fresh user account:
      extract, confirm first launch, run against your own HL2 install
      (`--content <dir> --map maps/d1_trainstation_01.bsp`). Includes the
      macOS Gatekeeper right-click-open path and a Linux Vulkan check.
- [ ] Release notes state the version, the content rule (“you must own
      Half-Life 2; no assets included”) and any known issues.
