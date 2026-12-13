//! `HL2_DIR`-gated integration tests against a real Half-Life 2 install.
//! Skipped cleanly when `HL2_DIR` is unset (synthetic files live in
//! `src/main.rs` unit tests). `HL2_DIR` is the game root, i.e. the folder
//! containing `hl2\` (and `platform\`, `bin\`, ...).

use std::path::PathBuf;
use std::process::Command;

fn hl2_dir() -> Option<PathBuf> {
    std::env::var_os("HL2_DIR").map(PathBuf::from)
}

fn run_xtask(args: &[&str]) -> (bool, String, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(args)
        .output()
        .expect("run xtask binary");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

#[test]
fn hl2_bsp_info_trainstation() {
    let Some(hl2) = hl2_dir() else {
        return;
    };
    let map = hl2.join("hl2").join("maps").join("d1_trainstation_01.bsp");
    assert!(map.exists(), "reference map missing: {}", map.display());

    let (success, stdout, stderr) = run_xtask(&["bsp-info", map.to_str().expect("utf8 path")]);
    assert!(success, "bsp-info failed: {stderr}");
    assert!(stdout.contains("map: d1_trainstation_01"), "{stdout}");
    assert!(stdout.contains("version: 20"), "{stdout}");
    // FORMATS.md §6A.5 / VERIFICATION.md V3: 300 static props, 1010 detail.
    assert!(
        stdout.contains("prps version=6 dict=86 leaves=807 props=300"),
        "{stdout}"
    );
    assert!(
        stdout.contains("prpd version=4 models=0 sprites=7 props=1010"),
        "{stdout}"
    );
}

#[test]
fn hl2_census_maps() {
    let Some(hl2) = hl2_dir() else {
        return;
    };
    let maps = hl2.join("hl2").join("maps");
    assert!(maps.is_dir(), "maps dir missing: {}", maps.display());

    let (success, stdout, stderr) =
        run_xtask(&["census", "--maps", maps.to_str().expect("utf8 path")]);
    assert!(success, "census over shipped maps must exit 0: {stderr}");
    // VERIFICATION.md V1: 79 files — 76 v20, 2 v19 (intro/credits), 1 empty.
    assert!(stdout.contains("maps=79"), "{stdout}");
    assert!(stdout.contains("version20=76"), "{stdout}");
    assert!(stdout.contains("version19=2"), "{stdout}");
    assert!(stdout.contains("empty=1"), "{stdout}");
    assert!(stdout.contains("errors=0"), "{stdout}");
    assert!(
        stdout.contains("d2_coast_02 0 0 0 0 empty (expected)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("d1_trainstation_01 20 300 1010"),
        "{stdout}"
    );
}
