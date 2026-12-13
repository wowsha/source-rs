//! Black-box tests for `golden compare`, `golden record`, `golden view`,
//! `golden run`, and `pose show`: exit codes and stdout shape of the
//! shipped xtask binary. All inputs are synthetic (hand-built PPM bytes,
//! text poses); nothing here needs game content. The one `HL2_DIR`-
//! dependent check sets the variable explicitly for the child process,
//! so it runs regardless of the ambient environment.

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

/// Hand-built 4x2 PPM, all pixels `[100,100,100]` except (when
/// `right_changed`) the right half whose red channel is 110.
fn ppm_4x2(right_changed: bool) -> Vec<u8> {
    let mut bytes = b"P6\n4 2\n255\n".to_vec();
    for _y in 0..2 {
        for x in 0..4 {
            if right_changed && x >= 2 {
                bytes.extend_from_slice(&[110, 100, 100]);
            } else {
                bytes.extend_from_slice(&[100, 100, 100]);
            }
        }
    }
    bytes
}

#[test]
fn golden_compare_rect_reports_region_metrics() {
    let tmp = TempDir::new("rect");
    let a = write(&tmp.path, "a.ppm", &ppm_4x2(false));
    let b = write(&tmp.path, "b.ppm", &ppm_4x2(true));
    let (success, stdout, stderr) = run_xtask(&[
        "golden",
        "compare",
        a.to_str().expect("utf8"),
        b.to_str().expect("utf8"),
        "--threshold",
        "8",
        "--rect",
        "left=0,0,2,2",
        "--rect",
        "right=2,0,2,2",
    ]);
    // Full-image verdict: pct 50% over the 2% default => FAIL/exit 1,
    // but the region lines still isolate the clean left half.
    assert!(!success, "full image must FAIL: {stderr} {stdout}");
    assert!(
        stdout.contains("region left rect=0,0,2,2 mean_abs_error: 0.000 percent_over_threshold: 0.00% result: PASS"),
        "{stdout}"
    );
    assert!(
        stdout.contains("region right rect=2,0,2,2 mean_abs_error: 2.500 percent_over_threshold: 100.00% result: FAIL"),
        "{stdout}"
    );
    // Out-of-bounds rect: clean error, exit 1, no panic/backtrace.
    let (success, _stdout, stderr) = run_xtask(&[
        "golden",
        "compare",
        a.to_str().expect("utf8"),
        b.to_str().expect("utf8"),
        "--rect",
        "sky=0,0,99,2",
    ]);
    assert!(!success, "out-of-bounds rect must exit 1: {stderr}");
    assert!(stderr.contains("outside image"), "{stderr}");
}

#[test]
fn golden_view_writes_pngs_and_report() {
    let tmp = TempDir::new("view");
    let a = write(&tmp.path, "golden.ppm", &ppm_4x2(false));
    let b = write(&tmp.path, "actual.ppm", &ppm_4x2(true));
    let out = tmp.path.join("view");
    let (success, stdout, stderr) = run_xtask(&[
        "golden",
        "view",
        a.to_str().expect("utf8"),
        b.to_str().expect("utf8"),
        "--out",
        out.to_str().expect("utf8"),
        "--threshold",
        "8",
        "--rect",
        "right=2,0,2,2",
    ]);
    assert!(success, "view exits 0 when artifacts are written: {stderr}");
    for name in ["a.png", "b.png", "diff.png"] {
        let bytes = fs::read(out.join(name)).expect("artifact exists");
        assert!(
            bytes.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]),
            "{name} carries the PNG signature"
        );
    }
    let report = fs::read_to_string(out.join("report.txt")).expect("report.txt");
    assert!(report.contains("result: FAIL"), "{report}");
    assert!(report.contains("region right rect=2,0,2,2"), "{report}");
    assert!(report.contains("worst_rows:"), "{report}");
    assert!(report.contains("row 0 mean_abs_error: 1.250"), "{report}");
    assert!(
        report.contains("column 2 mean_abs_error: 2.500"),
        "{report}"
    );
    assert!(stdout.contains("wrote:"), "{stdout}");
}

#[test]
fn golden_run_batch_exit_codes_and_not_recorded() {
    let tmp = TempDir::new("run");
    let poses = tmp.path.join("poses");
    let goldens = tmp.path.join("goldens");
    fs::create_dir_all(&poses).expect("poses dir");
    fs::create_dir_all(&goldens).expect("goldens dir");
    write(&poses, "alpha_pass.pose", POSE.as_bytes());
    write(&poses, "beta_fail.pose", POSE.as_bytes());
    write(&poses, "gamma_missing.pose", POSE.as_bytes());
    write(
        &goldens,
        "alpha_pass.ppm",
        &ppm_2x1([10, 20, 30], [40, 50, 60]),
    );
    write(
        &goldens,
        "alpha_pass.actual.ppm",
        &ppm_2x1([10, 20, 30], [40, 50, 60]),
    );
    write(
        &goldens,
        "beta_fail.ppm",
        &ppm_2x1([0, 0, 0], [255, 255, 255]),
    );
    write(
        &goldens,
        "beta_fail.actual.ppm",
        &ppm_2x1([0, 0, 0], [0, 0, 0]),
    );

    let args = [
        "golden",
        "run",
        "--poses",
        poses.to_str().expect("utf8"),
        "--goldens",
        goldens.to_str().expect("utf8"),
        "--threshold",
        "8",
    ];
    let (success, stdout, stderr) = run_xtask(&args);
    assert!(!success, "one FAIL must exit 1: {stderr} {stdout}");
    assert!(
        stdout.contains("alpha_pass") && stdout.contains("PASS 0.000 0.00%"),
        "{stdout}"
    );
    assert!(
        stdout.contains("beta_fail") && stdout.contains("FAIL"),
        "{stdout}"
    );
    assert!(
        stdout.contains("gamma_missing") && stdout.contains("not recorded"),
        "{stdout}"
    );
    assert!(
        stdout.contains("total: 3 pass=1 fail=1 not_recorded=1 errors=0"),
        "{stdout}"
    );

    // Fix the failing actual: only PASS + not recorded remain => exit 0.
    write(
        &goldens,
        "beta_fail.actual.ppm",
        &ppm_2x1([0, 0, 0], [255, 255, 255]),
    );
    let (success, stdout, stderr) = run_xtask(&args);
    assert!(
        success,
        "PASS + not recorded must exit 0: {stderr} {stdout}"
    );
    assert!(
        stdout.contains("total: 3 pass=2 fail=0 not_recorded=1 errors=0"),
        "{stdout}"
    );
}

#[test]
fn golden_run_manifest_override_and_bad_manifest_line() {
    let tmp = TempDir::new("run-manifest");
    let poses = tmp.path.join("poses");
    let goldens = tmp.path.join("goldens");
    fs::create_dir_all(&poses).expect("poses dir");
    fs::create_dir_all(&goldens).expect("goldens dir");
    write(&poses, "coast_bridge.pose", POSE.as_bytes());
    write(
        &goldens,
        "coast_bridge.ppm",
        &ppm_2x1([100, 100, 100], [100, 100, 100]),
    );
    write(
        &goldens,
        "coast_bridge.actual.ppm",
        &ppm_2x1([200, 100, 100], [100, 100, 100]),
    );
    let args = [
        "golden",
        "run",
        "--poses",
        poses.to_str().expect("utf8"),
        "--goldens",
        goldens.to_str().expect("utf8"),
        "--threshold",
        "8",
    ];
    let (success, stdout, _stderr) = run_xtask(&args);
    assert!(
        !success && stdout.contains("FAIL"),
        "strict run fails: {stdout}"
    );

    write(
        &goldens,
        "manifest.toml",
        b"[poses.coast_bridge]\nsource = \"noclip\"\nmax_pct = 100.0\nmax_mean = 20.0\n",
    );
    let (success, stdout, stderr) = run_xtask(&args);
    assert!(
        success,
        "manifest override loosens to PASS: {stderr} {stdout}"
    );
    assert!(stdout.contains("source=noclip"), "{stdout}");

    write(
        &goldens,
        "manifest.toml",
        b"[poses.coast_bridge]\nbogus = 1\n",
    );
    let (success, stdout, stderr) = run_xtask(&args);
    assert!(!success, "invalid manifest must exit 1: {stdout}");
    assert!(stderr.contains("manifest.toml"), "{stderr}");
    assert!(stderr.contains("line 2"), "{stderr}");
    assert!(stderr.contains("unknown key"), "{stderr}");
}

#[test]
fn pose_extensions_show_record_and_backwards_compat() {
    let tmp = TempDir::new("pose-ext");
    // Legacy pose (no optional lines) still shows byte-identical output.
    let legacy = write(&tmp.path, "legacy.pose", POSE.as_bytes());
    let (success, stdout, stderr) = run_xtask(&["pose", "show", legacy.to_str().expect("utf8")]);
    assert!(success, "legacy pose show: {stderr}");
    assert_eq!(stdout, POSE);

    let extended_text = format!("{POSE}exposure 1.5\nsun 0\nsky 0\nwater 1\n");
    let extended = write(&tmp.path, "spawn.pose", extended_text.as_bytes());
    let (success, stdout, stderr) = run_xtask(&["pose", "show", extended.to_str().expect("utf8")]);
    assert!(success, "extended pose show: {stderr}");
    assert!(
        stdout.ends_with("mode fly\nexposure 1.5\nsun 0\nsky 0\nwater 1\n"),
        "{stdout}"
    );

    let out_dir = tmp.path.join("goldens");
    let (success, stdout, stderr) = run_xtask(&[
        "golden",
        "record",
        "--pose",
        extended.to_str().expect("utf8"),
        "--out",
        out_dir.to_str().expect("utf8"),
        "--content",
        "/hl2",
    ]);
    assert!(success, "record with extensions: {stderr}");
    assert!(
        stdout.contains("--fly --no-sky --no-sun --exposure 1.5 --position"),
        "{stdout}"
    );
    assert!(
        !stdout.contains("--no-water"),
        "water 1 emits nothing: {stdout}"
    );

    // Invalid optional value: line-numbered error, exit 1.
    let bad = write(&tmp.path, "bad.pose", format!("{POSE}sky 2\n").as_bytes());
    let (success, _stdout, stderr) = run_xtask(&["pose", "show", bad.to_str().expect("utf8")]);
    assert!(!success, "sky 2 must exit 1: {stderr}");
    assert!(stderr.contains("line 7"), "{stderr}");
}
