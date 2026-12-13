//! Black-box tests for `golden compare`, `golden record`, and
//! `pose show`: exit codes and stdout shape of the shipped xtask
//! binary. All inputs are synthetic (hand-built PPM bytes, text poses);
//! nothing here needs game content. The one `HL2_DIR`-dependent check
//! sets the variable explicitly for the child process, so it runs
//! regardless of the ambient environment.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let unique = format!(
            "xtask-golden-test-{name}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        );
        let path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&path).expect("create temp dir");
        TempDir { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn run_xtask(args: &[&str]) -> (bool, String, String) {
    run_xtask_env(args, &[])
}

fn run_xtask_env(args: &[&str], env: &[(&str, &str)]) -> (bool, String, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_xtask"));
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let output = command.output().expect("run xtask binary");
    (
        output.status.success(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Hand-built 2x1 PPM: first pixel `px0`, second `px1` (RGB triples).
fn ppm_2x1(px0: [u8; 3], px1: [u8; 3]) -> Vec<u8> {
    let mut bytes = b"P6\n2 1\n255\n".to_vec();
    bytes.extend_from_slice(&px0);
    bytes.extend_from_slice(&px1);
    bytes
}

fn write(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, bytes).expect("write test file");
    path
}

const POSE: &str = "\
map d1_trainstation_01
pos 128 -64 64.5
angles -5 90
fov 90
size 1920 1080
mode fly
";

#[test]
fn golden_compare_pass_exits_zero() {
    let tmp = TempDir::new("pass");
    let a = write(&tmp.path, "a.ppm", &ppm_2x1([10, 20, 30], [200, 210, 220]));
    let b = write(&tmp.path, "b.ppm", &ppm_2x1([10, 20, 30], [200, 210, 220]));
    let (success, stdout, stderr) = run_xtask(&[
        "golden",
        "compare",
        a.to_str().expect("utf8"),
        b.to_str().expect("utf8"),
        "--threshold",
        "8",
    ]);
    assert!(success, "identical PPMs must exit 0: {stderr} {stdout}");
    assert!(stdout.contains("width: 2"), "{stdout}");
    assert!(stdout.contains("height: 1"), "{stdout}");
    assert!(stdout.contains("mean_abs_error: 0.000"), "{stdout}");
    assert!(stdout.contains("result: PASS"), "{stdout}");
}

#[test]
fn golden_compare_fail_exits_one() {
    let tmp = TempDir::new("fail");
    let a = write(&tmp.path, "a.ppm", &ppm_2x1([0, 0, 0], [255, 255, 255]));
    let b = write(&tmp.path, "b.ppm", &ppm_2x1([0, 0, 0], [0, 0, 0]));
    let (success, stdout, stderr) = run_xtask(&[
        "golden",
        "compare",
        a.to_str().expect("utf8"),
        b.to_str().expect("utf8"),
        "--threshold",
        "8",
        "--max-pct",
        "2.0",
        "--max-mean",
        "4.0",
    ]);
    assert!(!success, "differing PPMs must exit 1: {stderr} {stdout}");
    assert!(stdout.contains("result: FAIL"), "{stdout}");
    assert!(
        stdout.contains("percent_over_threshold: 50.00%"),
        "{stdout}"
    );
    assert!(stdout.contains("mean_abs_error:"), "{stdout}");
}

#[test]
fn golden_compare_bad_input_exits_one() {
    let tmp = TempDir::new("bad");
    let bad = write(&tmp.path, "bad.ppm", b"P3\n1 1\n255\n");
    let good = write(&tmp.path, "good.ppm", &ppm_2x1([0, 0, 0], [0, 0, 0]));
    let (success, _stdout, stderr) = run_xtask(&[
        "golden",
        "compare",
        bad.to_str().expect("utf8"),
        good.to_str().expect("utf8"),
    ]);
    assert!(!success, "malformed PPM must exit 1: {stderr}");
    assert!(stderr.contains("P6"), "error names the magic: {stderr}");
}

#[test]
fn pose_show_prints_normalized_fields() {
    let tmp = TempDir::new("pose-show");
    let pose = write(&tmp.path, "spawn.pose", POSE.as_bytes());
    let (success, stdout, stderr) = run_xtask(&["pose", "show", pose.to_str().expect("utf8")]);
    assert!(success, "pose show must exit 0: {stderr}");
    assert_eq!(stdout, POSE);
}

#[test]
fn pose_show_bad_file_exits_one() {
    let tmp = TempDir::new("pose-bad");
    let pose = write(&tmp.path, "bad.pose", b"map m\npos 1 2\n");
    let (success, _stdout, stderr) = run_xtask(&["pose", "show", pose.to_str().expect("utf8")]);
    assert!(!success, "bad pose must exit 1: {stderr}");
    assert!(stderr.contains("line 2"), "{stderr}");
}

#[test]
fn golden_record_prints_app_command() {
    let tmp = TempDir::new("record");
    let pose = write(&tmp.path, "spawn.pose", POSE.as_bytes());
    let out_dir = tmp.path.join("goldens");
    let screenshot = out_dir.join("spawn.ppm");
    // Explicit HL2_DIR for the child process: deterministic with or
    // without an ambient HL2_DIR on the test machine.
    let (success, stdout, stderr) = run_xtask_env(
        &[
            "golden",
            "record",
            "--pose",
            pose.to_str().expect("utf8"),
            "--out",
            out_dir.to_str().expect("utf8"),
        ],
        &[("HL2_DIR", "/hl2")],
    );
    assert!(success, "record must exit 0: {stderr}");
    let expected = format!(
        "cargo run -p source-rs -- --content /hl2 --map d1_trainstation_01 --fly \
         --position 128,-64,64.5 --angles -5,90 --fov 90 --width 1920 --height 1080 \
         --screenshot {}\n",
        screenshot.display()
    );
    assert_eq!(stdout, expected);
}

#[test]
fn golden_record_walk_mode_omits_fly_flag() {
    let tmp = TempDir::new("record-walk");
    let walk = POSE.replace("mode fly", "mode walk");
    let pose = write(&tmp.path, "vista.pose", walk.as_bytes());
    let out_dir = tmp.path.join("out");
    let (success, stdout, stderr) = run_xtask_env(
        &[
            "golden",
            "record",
            "--pose",
            pose.to_str().expect("utf8"),
            "--out",
            out_dir.to_str().expect("utf8"),
            "--content",
            "HL2ROOT",
        ],
        &[],
    );
    assert!(success, "record must exit 0: {stderr}");
    assert!(stdout.contains("--content HL2ROOT"), "{stdout}");
    assert!(
        !stdout.contains("--fly"),
        "walk must not add --fly: {stdout}"
    );
    assert!(
        stdout.contains(&format!(
            "--screenshot {}",
            out_dir.join("vista.ppm").display()
        )),
        "{stdout}"
    );
}
