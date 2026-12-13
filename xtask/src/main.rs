//! Developer tooling: asset inspection and test harnesses. Never shipped.
//!
//! Commands:
//! - `bsp-info <bsp>`: BSP header, lump table, game-lump listing, prop and
//!   entity census for one map.
//! - `vpk-list <dir.vpk> [--limit N] [--filter <substr>]`: header plus
//!   `size path` lines for a VPK directory archive.
//! - `census --maps <dir>`: one greppable line per `*.bsp` file plus a
//!   totals line; the CI-friendly regression format over a maps folder.
//! - `golden compare <a> <b> [--threshold N] [--max-pct P] [--max-mean M]
//!   [--rect name=x,y,w,h ...]`: compare two golden images (PPM storage or
//!   PNG view, by magic bytes); prints dimensions, mean absolute error,
//!   percent over threshold and PASS/FAIL, plus one line per `--rect`
//!   region; exit 1 on FAIL (or on unreadable/mismatched inputs).
//! - `golden view <a> <b> --out <dir> [same tolerances/rects]`: write
//!   `a.png`, `b.png`, a ×4 amplified `diff.png` heatmap and a diagnostic
//!   `report.txt` (stats, region metrics, top-10 worst rows/columns) into
//!   `<dir>`; PNG is view-only, PPM stays the golden storage format.
//!   Exits 0 when the artifacts were written (the PASS/FAIL verdict is in
//!   `report.txt`); bad inputs/rects exit 1.
//! - `golden run --poses <dir> --goldens <dir> [--actuals <dir>]
//!   [--threshold N] [--max-pct P] [--max-mean M]`: batch-compare every
//!   pose (`<poses>/<stem>.pose`) that has a golden
//!   (`<goldens>/<stem>.ppm|.png`) against its actual
//!   (`<actuals>/<stem>.ppm|.png`, or `<goldens>/<stem>.actual.ppm|.png`
//!   when `--actuals` is omitted). Renders nothing. Prints one compact
//!   `stem PASS|FAIL mean pct` line per compared pose, `stem not recorded`
//!   for poses without a golden (not a failure) and `stem ERROR ...` for
//!   unreadable/mismatched pairs; exit 1 if any pose FAILs or ERRORs.
//!   `goldens/manifest.toml` (see `testkit::manifest`) supplies per-pose
//!   `source` provenance and tolerance overrides (entry > `[defaults]` >
//!   CLI > built-ins); a present-but-invalid manifest is fatal.
//! - `golden record --pose <file> --out <dir>`: does not render (the app
//!   owns rendering); prints the exact `source-rs --screenshot` command
//!   to run for the pose (including `--no-sky`/`--no-sun`/`--no-water`/
//!   `--exposure` from the pose's optional fields). Workflow: record
//!   prints commands, the user runs them, `golden compare`/`run` checks
//!   the results.
//! - `pose show <file>`: parse a golden pose file and print its
//!   normalized fields (verifies the file).
//!
//! Every command body is a pure-ish `run_*` function returning its full
//! output as a `String`, so tests assert on strings instead of captured
//! stdout. Output is stable, plain-text and greppable: no colours, no
//! box-drawing tables.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow};
use asset_bsp::{
    BspFile, DetailPropLighting, DetailProps, EntityEntry, GAME_LUMP_DETAIL_LIGHTING_HDR_LEGACY,
    GAME_LUMP_DETAIL_LIGHTING_HDR_MODERN, GAME_LUMP_DETAIL_LIGHTING_LEGACY,
    GAME_LUMP_DETAIL_LIGHTING_MODERN, GAME_LUMP_DETAIL_PROPS_LEGACY, GAME_LUMP_DETAIL_PROPS_MODERN,
    GAME_LUMP_STATIC_PROPS_LEGACY, GAME_LUMP_STATIC_PROPS_MODERN, LUMP_GAME_LUMP, StaticProps,
};
use asset_vpk::VpkArchive;
use clap::{Parser, Subcommand};
use testkit::{
    GoldenManifest, PoseFile, PoseMode, Rect, compare_images, compare_region, diff_heatmap,
    format_number, read_image, worst_columns, worst_rows, write_png,
};

#[derive(Parser)]
#[command(name = "xtask", about = "source-rs developer tooling")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print BSP header, lump table and game-lump census for one map.
    BspInfo {
        /// Path to a .bsp file.
        bsp: PathBuf,
    },
    /// List entries in a `*_dir.vpk` archive.
    VpkList {
        dir_vpk: PathBuf,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Only show entries whose path contains this substring
        /// (case-insensitive).
        #[arg(long)]
        filter: Option<String>,
    },
    /// Census every `*.bsp` in a directory: one line per map plus totals.
    Census {
        /// Directory containing `.bsp` files.
        #[arg(long)]
        maps: PathBuf,
    },
    /// Golden-image workflow: `record` prints app screenshot commands,
    /// `compare` checks two PPMs (exit 1 on FAIL).
    Golden {
        #[command(subcommand)]
        command: GoldenCommand,
    },
    /// Inspect golden pose files.
    Pose {
        #[command(subcommand)]
        command: PoseCommand,
    },
}

#[derive(Subcommand)]
enum GoldenCommand {
    /// Compare two images (PPM or PNG); PASS iff percent-over-threshold
    /// and mean absolute error are within the limits. Exit 1 on FAIL.
    /// `--rect` lines are diagnostic extras and do not change the verdict.
    Compare {
        /// First (golden) image, PPM or PNG.
        a: PathBuf,
        /// Second (actual) image, PPM or PNG.
        b: PathBuf,
        /// Per-channel delta strictly above this counts as "over".
        #[arg(long, default_value_t = 16)]
        threshold: u8,
        /// Max percent of pixels over the threshold (inclusive).
        #[arg(long = "max-pct", default_value_t = 2.0)]
        max_pct: f32,
        /// Max mean absolute error per channel, 0..=255 (inclusive).
        #[arg(long = "max-mean", default_value_t = 4.0)]
        max_mean: f32,
        /// Region to also report on, repeatable: `x,y,w,h` or
        /// `name=x,y,w,h` (e.g. `--rect sky=0,0,800,200`).
        #[arg(long = "rect")]
        rects: Vec<String>,
    },
    /// Write `a.png`, `b.png`, `diff.png` (×4 heatmap) and `report.txt`
    /// (stats, regions, worst rows/columns) into `--out` for eyeballing.
    /// Exits 0 when artifacts are written, even on FAIL.
    View {
        /// First (golden) image, PPM or PNG.
        a: PathBuf,
        /// Second (actual) image, PPM or PNG.
        b: PathBuf,
        /// Output directory for the PNGs and `report.txt` (created).
        #[arg(long)]
        out: PathBuf,
        /// Per-channel delta strictly above this counts as "over".
        #[arg(long, default_value_t = 16)]
        threshold: u8,
        /// Max percent of pixels over the threshold (inclusive).
        #[arg(long = "max-pct", default_value_t = 2.0)]
        max_pct: f32,
        /// Max mean absolute error per channel, 0..=255 (inclusive).
        #[arg(long = "max-mean", default_value_t = 4.0)]
        max_mean: f32,
        /// Region to also report on, repeatable: `x,y,w,h` or
        /// `name=x,y,w,h`.
        #[arg(long = "rect")]
        rects: Vec<String>,
    },
    /// Batch-compare every pose with a golden; renders nothing.
    /// Exit 1 if any compared pose FAILs or ERRORs (not-recorded is not
    /// a failure). Golden: `<goldens>/<stem>.ppm|.png`; actual:
    /// `<actuals>/<stem>.ppm|.png`, or `<goldens>/<stem>.actual.*` when
    /// `--actuals` is omitted. Per-pose manifest overrides win over the
    /// CLI tolerances given here.
    Run {
        /// Directory of `*.pose` files.
        #[arg(long)]
        poses: PathBuf,
        /// Directory of golden images (and optional `manifest.toml`).
        #[arg(long)]
        goldens: PathBuf,
        /// Directory of actual renders named `<stem>.ppm|.png`.
        #[arg(long)]
        actuals: Option<PathBuf>,
        /// Per-channel delta strictly above this counts as "over".
        #[arg(long)]
        threshold: Option<u8>,
        /// Max percent of pixels over the threshold (inclusive).
        #[arg(long = "max-pct")]
        max_pct: Option<f32>,
        /// Max mean absolute error per channel, 0..=255 (inclusive).
        #[arg(long = "max-mean")]
        max_mean: Option<f32>,
    },
    /// Print the exact `source-rs --screenshot` command for a pose.
    /// Does not render: run the printed command, then `golden compare`.
    Record {
        /// Pose file (see `testkit::pose` for the format).
        #[arg(long)]
        pose: PathBuf,
        /// Directory the screenshot PPM will be written to
        /// (`<out>/<pose-stem>.ppm`); created if missing.
        #[arg(long)]
        out: PathBuf,
        /// Content root for `--content`; defaults to `$HL2_DIR`.
        #[arg(long)]
        content: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum PoseCommand {
    /// Parse a pose file and print its normalized fields.
    Show {
        /// Pose file to parse and print.
        file: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();
    let outcome: Result<(String, bool)> = match cli.command {
        Command::BspInfo { bsp } => run_bsp_info(&bsp).map(|text| (text, false)),
        Command::VpkList {
            dir_vpk,
            limit,
            filter,
        } => run_vpk_list(&dir_vpk, limit, filter.as_deref()).map(|text| (text, false)),
        Command::Census { maps } => run_census(&maps).map(|census| {
            let failed = !census.success;
            (census.text, failed)
        }),
        Command::Golden {
            command:
                GoldenCommand::Compare {
                    a,
                    b,
                    threshold,
                    max_pct,
                    max_mean,
                    rects,
                },
        } => run_golden_compare(&a, &b, threshold, max_pct, max_mean, &rects)
            .map(|outcome| (outcome.text, !outcome.passed)),
        Command::Golden {
            command:
                GoldenCommand::View {
                    a,
                    b,
                    out,
                    threshold,
                    max_pct,
                    max_mean,
                    rects,
                },
        } => run_golden_view(&a, &b, &out, threshold, max_pct, max_mean, &rects)
            .map(|text| (text, false)),
        Command::Golden {
            command:
                GoldenCommand::Run {
                    poses,
                    goldens,
                    actuals,
                    threshold,
                    max_pct,
                    max_mean,
                },
        } => run_golden_run(
            &poses,
            &goldens,
            actuals.as_deref(),
            threshold,
            max_pct,
            max_mean,
        )
        .map(|outcome| (outcome.text, !outcome.success)),
        Command::Golden {
            command: GoldenCommand::Record { pose, out, content },
        } => run_golden_record(&pose, &out, content.as_deref()).map(|text| (text, false)),
        Command::Pose {
            command: PoseCommand::Show { file },
        } => run_pose_show(&file).map(|text| (text, false)),
    };
    match outcome {
        Ok((text, failed)) => {
            print!("{text}");
            if failed {
                std::process::exit(1);
            }
        }
        Err(err) => {
            // One clean line, never a backtrace.
            eprintln!("error: {:#}", one_line(err));
            std::process::exit(1);
        }
    }
}

/// Collapse any embedded newlines so errors are always one line.
fn one_line(text: impl std::fmt::Display) -> String {
    let raw = text.to_string();
    let cleaned: String = raw
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    cleaned.trim().to_string()
}

/// File stem (map name), falling back to the file name, then "unknown".
fn map_name(path: &Path) -> String {
    if let Some(stem) = path.file_stem() {
        let stem = stem.to_string_lossy();
        if !stem.is_empty() {
            return stem.into_owned();
        }
    }
    if let Some(name) = path.file_name() {
        let name = name.to_string_lossy();
        if !name.is_empty() {
            return name.into_owned();
        }
    }
    "unknown".to_string()
}

// ---------------------------------------------------------------------------
// Lump names (docs/FORMATS.md §1.2)
// ---------------------------------------------------------------------------

const LUMP_NAMES: [&str; 64] = [
    "ENTITIES",                       // 0
    "PLANES",                         // 1
    "TEXDATA",                        // 2
    "VERTEXES",                       // 3
    "VISIBILITY",                     // 4
    "NODES",                          // 5
    "TEXINFO",                        // 6
    "FACES",                          // 7
    "LIGHTING",                       // 8
    "OCCLUSION",                      // 9
    "LEAVES",                         // 10
    "FACEIDS",                        // 11
    "EDGES",                          // 12
    "SURFEDGES",                      // 13
    "MODELS",                         // 14
    "WORLDLIGHTS",                    // 15
    "LEAFFACES",                      // 16
    "LEAFBRUSHES",                    // 17
    "BRUSHES",                        // 18
    "BRUSHSIDES",                     // 19
    "AREAS",                          // 20
    "AREAPORTALS",                    // 21
    "UNUSED0",                        // 22
    "UNUSED1",                        // 23
    "UNUSED2",                        // 24
    "UNUSED3",                        // 25
    "DISPINFO",                       // 26
    "ORIGINALFACES",                  // 27
    "PHYSDISP",                       // 28
    "PHYSCOLLIDE",                    // 29
    "VERTNORMALS",                    // 30
    "VERTNORMALINDICES",              // 31
    "DISP_LIGHTMAP_ALPHAS",           // 32
    "DISP_VERTS",                     // 33
    "DISP_LIGHTMAP_SAMPLE_POSITIONS", // 34
    "GAME_LUMP",                      // 35
    "LEAFWATERDATA",                  // 36
    "PRIMITIVES",                     // 37
    "PRIMVERTS",                      // 38
    "PRIMINDICES",                    // 39
    "PAKFILE",                        // 40
    "CLIPPORTALVERTS",                // 41
    "CUBEMAPS",                       // 42
    "TEXDATA_STRING_DATA",            // 43
    "TEXDATA_STRING_TABLE",           // 44
    "OVERLAYS",                       // 45
    "LEAFMINDISTTOWATER",             // 46
    "FACE_MACRO_TEXTURE_INFO",        // 47
    "DISP_TRIS",                      // 48
    "PHYSCOLLIDESURFACE",             // 49
    "WATEROVERLAYS",                  // 50
    "LEAF_AMBIENT_INDEX_HDR",         // 51
    "LEAF_AMBIENT_INDEX",             // 52
    "LIGHTING_HDR",                   // 53
    "WORLDLIGHTS_HDR",                // 54
    "LEAF_AMBIENT_LIGHTING_HDR",      // 55
    "LEAF_AMBIENT_LIGHTING",          // 56
    "XZIPPAKFILE",                    // 57
    "FACES_HDR",                      // 58
    "MAP_FLAGS",                      // 59
    "OVERLAY_FADES",                  // 60
    "lump61",                         // 61 (no known name in shipped HL2)
    "lump62",                         // 62
    "lump63",                         // 63
];

fn lump_name(idx: usize) -> String {
    match LUMP_NAMES.get(idx) {
        Some(name) => (*name).to_string(),
        None => format!("lump{idx}"),
    }
}

// ---------------------------------------------------------------------------
// Game lump header (lump 35 directory only)
// ---------------------------------------------------------------------------

/// One game-lump directory entry, as stored in the file.
///
/// `asset-bsp` deliberately rejects a whole game lump when any sub-lump
/// has the LZMA flag set, and exposes no header-only listing, so xtask
/// reads the 16-byte directory entries itself and only then calls the
/// typed sub-lump parsers per entry. That lets `bsp-info` report the
/// LZMA flag (and still census the uncompressed siblings) instead of
/// failing outright on a compressed sibling.
#[derive(Debug, Clone)]
struct GameEntryInfo {
    id: String,
    id_bytes: [u8; 4],
    flags: u16,
    version: u16,
    fileofs: i32,
    filelen: i32,
}

impl GameEntryInfo {
    fn is_compressed(&self) -> bool {
        self.flags & 1 != 0
    }
}

fn u16_at(bytes: &[u8], offset: usize) -> std::result::Result<u16, String> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| format!("truncated game lump header at byte {offset}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn i32_at(bytes: &[u8], offset: usize) -> std::result::Result<i32, String> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| format!("truncated game lump header at byte {offset}"))?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Parse just the lump-35 directory, in file order.
fn parse_game_lump_header(bsp: &BspFile) -> std::result::Result<Vec<GameEntryInfo>, String> {
    let lump = bsp.lumps[LUMP_GAME_LUMP];
    if lump.length == 0 {
        return Ok(Vec::new());
    }
    let bytes = bsp.bytes();
    let lump_start = lump.offset as usize;
    let count = i32_at(bytes, lump_start)?;
    if count < 0 {
        return Err(format!("negative game-lump sub-lump count {count}"));
    }
    let count = count as usize;
    let header_size = 4usize
        .checked_add(count.checked_mul(16).ok_or("game-lump count overflows")?)
        .ok_or("game-lump count overflows")?;
    if header_size > lump.length as usize {
        return Err(format!(
            "game lump header ({count} entries, {header_size} bytes) exceeds lump length {}",
            lump.length
        ));
    }
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let base = lump_start + 4 + i * 16;
        let id_slice = bytes
            .get(base..base + 4)
            .ok_or_else(|| format!("truncated game lump entry {i}"))?;
        let id_bytes = [id_slice[0], id_slice[1], id_slice[2], id_slice[3]];
        let entry = GameEntryInfo {
            id: String::from_utf8_lossy(&id_bytes).into_owned(),
            id_bytes,
            flags: u16_at(bytes, base + 4)?,
            version: u16_at(bytes, base + 6)?,
            fileofs: i32_at(bytes, base + 8)?,
            filelen: i32_at(bytes, base + 12)?,
        };
        if entry.fileofs < 0 || entry.filelen < 0 {
            return Err(format!("sub-lump {} has negative offset/length", entry.id));
        }
        let end = (entry.fileofs as usize)
            .checked_add(entry.filelen as usize)
            .ok_or_else(|| format!("sub-lump {} range overflows", entry.id))?;
        if end > bytes.len() {
            return Err(format!(
                "sub-lump {} out of bounds: offset {} len {} file {}",
                entry.id,
                entry.fileofs,
                entry.filelen,
                bytes.len()
            ));
        }
        entries.push(entry);
    }
    Ok(entries)
}

fn find_entry<'a>(entries: &'a [GameEntryInfo], ids: &[[u8; 4]]) -> Option<&'a GameEntryInfo> {
    entries.iter().find(|e| ids.contains(&e.id_bytes))
}

fn entry_data<'a>(
    bsp: &'a BspFile,
    entry: &GameEntryInfo,
) -> std::result::Result<&'a [u8], String> {
    let start = entry.fileofs as usize;
    let end = start
        .checked_add(entry.filelen as usize)
        .ok_or_else(|| format!("sub-lump {} range overflows", entry.id))?;
    bsp.bytes()
        .get(start..end)
        .ok_or_else(|| format!("sub-lump {} out of bounds", entry.id))
}

// ---------------------------------------------------------------------------
// Per-map census extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct StaticSummary {
    version: u16,
    dict: usize,
    leaves: usize,
    props: usize,
}

#[derive(Debug, Clone, Copy)]
struct DetailSummary {
    version: u16,
    models: usize,
    sprites: usize,
    props: usize,
}

#[derive(Debug, Clone, Copy)]
struct LightingSummary {
    version: u16,
    records: usize,
}

#[derive(Debug)]
enum SubLumpCensus<T> {
    Absent,
    Present(T),
    /// Present in the directory but not parsed (e.g. LZMA-flagged).
    Unavailable(String),
}

#[derive(Debug)]
struct ExtractedCensus {
    static_props: SubLumpCensus<StaticSummary>,
    detail_props: SubLumpCensus<DetailSummary>,
    tlpd: SubLumpCensus<LightingSummary>,
    hlpd: SubLumpCensus<LightingSummary>,
    entities: Vec<EntityEntry>,
}

/// Extract census counts. Hard parse errors (malformed uncompressed
/// sub-lumps, malformed entities) are `Err`; LZMA-flagged sub-lumps are
/// reported as `Unavailable` so sibling sub-lumps still census.
fn extract_census(
    bsp: &BspFile,
    entries: &[GameEntryInfo],
) -> std::result::Result<ExtractedCensus, String> {
    let static_props = match find_entry(
        entries,
        &[GAME_LUMP_STATIC_PROPS_LEGACY, GAME_LUMP_STATIC_PROPS_MODERN],
    ) {
        None => SubLumpCensus::Absent,
        Some(entry) if entry.is_compressed() => {
            SubLumpCensus::Unavailable(format!("{} lzma", entry.id))
        }
        Some(entry) => {
            let data = entry_data(bsp, entry)?;
            let parsed = StaticProps::parse_for_bsp_version(data, entry.version, bsp.version)
                .map_err(one_line)?;
            SubLumpCensus::Present(StaticSummary {
                version: parsed.version,
                dict: parsed.dict.len(),
                leaves: parsed.leaves.len(),
                props: parsed.props.len(),
            })
        }
    };

    let detail_props = match find_entry(
        entries,
        &[GAME_LUMP_DETAIL_PROPS_LEGACY, GAME_LUMP_DETAIL_PROPS_MODERN],
    ) {
        None => SubLumpCensus::Absent,
        Some(entry) if entry.is_compressed() => {
            SubLumpCensus::Unavailable(format!("{} lzma", entry.id))
        }
        Some(entry) => {
            let data = entry_data(bsp, entry)?;
            let parsed = DetailProps::parse(data, entry.version).map_err(one_line)?;
            SubLumpCensus::Present(DetailSummary {
                version: parsed.version,
                models: parsed.models.len(),
                sprites: parsed.sprites.len(),
                props: parsed.props.len(),
            })
        }
    };

    let tlpd = lighting_census(
        bsp,
        entries,
        &[
            GAME_LUMP_DETAIL_LIGHTING_LEGACY,
            GAME_LUMP_DETAIL_LIGHTING_MODERN,
        ],
    )?;
    let hlpd = lighting_census(
        bsp,
        entries,
        &[
            GAME_LUMP_DETAIL_LIGHTING_HDR_LEGACY,
            GAME_LUMP_DETAIL_LIGHTING_HDR_MODERN,
        ],
    )?;

    let entities = bsp.entities().map_err(one_line)?;

    Ok(ExtractedCensus {
        static_props,
        detail_props,
        tlpd,
        hlpd,
        entities,
    })
}

fn lighting_census(
    bsp: &BspFile,
    entries: &[GameEntryInfo],
    ids: &[[u8; 4]],
) -> std::result::Result<SubLumpCensus<LightingSummary>, String> {
    match find_entry(entries, ids) {
        None => Ok(SubLumpCensus::Absent),
        Some(entry) if entry.is_compressed() => {
            Ok(SubLumpCensus::Unavailable(format!("{} lzma", entry.id)))
        }
        Some(entry) => {
            let data = entry_data(bsp, entry)?;
            let parsed = DetailPropLighting::parse(data, entry.version).map_err(one_line)?;
            Ok(SubLumpCensus::Present(LightingSummary {
                version: parsed.version,
                records: parsed.entries.len(),
            }))
        }
    }
}

/// Top-10 classname histogram: count descending, classname ascending on
/// ties (deterministic). Entities without a classname count as `(none)`.
fn classname_histogram(entities: &[EntityEntry]) -> Vec<(String, usize)> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for entity in entities {
        let name = entity.classname().unwrap_or("(none)");
        *counts.entry(name.to_string()).or_insert(0) += 1;
    }
    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(10);
    ranked
}

// ---------------------------------------------------------------------------
// bsp-info
// ---------------------------------------------------------------------------

fn run_bsp_info(path: &Path) -> Result<String> {
    let bytes = fs::read(path).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    if bytes.is_empty() {
        return Err(anyhow!("{}: empty file (0 bytes)", path.display()));
    }
    let bsp = BspFile::parse(&bytes).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    format_bsp_info(path, &bsp).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))
}

fn format_bsp_info(path: &Path, bsp: &BspFile) -> std::result::Result<String, String> {
    let bytes = bsp.bytes();
    let magic = bytes
        .get(0..4)
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_else(|| "?".to_string());

    let mut out = String::new();
    out.push_str(&format!("map: {}\n", map_name(path)));
    out.push_str(&format!("magic: {magic}\n"));
    out.push_str(&format!("version: {}\n", bsp.version));
    out.push_str(&format!("size: {}\n", bytes.len()));
    out.push_str(&format!("map_revision: {}\n", bsp.map_revision));

    out.push_str("lumps:\n");
    for (idx, lump) in bsp.lumps.iter().enumerate() {
        let name = lump_name(idx);
        if lump.length == 0 {
            out.push_str(&format!(
                "{idx} {name} {} {} {} empty\n",
                lump.offset, lump.length, lump.version
            ));
        } else {
            out.push_str(&format!(
                "{idx} {name} {} {} {}\n",
                lump.offset, lump.length, lump.version
            ));
        }
    }

    let entries = parse_game_lump_header(bsp)?;
    if entries.is_empty() {
        out.push_str("game_lump: empty\n");
    } else {
        out.push_str("game_lump:\n");
        for entry in &entries {
            if entry.is_compressed() {
                out.push_str(&format!(
                    "{} {} {} lzma\n",
                    entry.id, entry.version, entry.filelen
                ));
            } else {
                out.push_str(&format!(
                    "{} {} {}\n",
                    entry.id, entry.version, entry.filelen
                ));
            }
        }
    }

    let census = extract_census(bsp, &entries)?;
    out.push_str("census:\n");
    match &census.static_props {
        SubLumpCensus::Absent => out.push_str("prps: none\n"),
        SubLumpCensus::Present(s) => out.push_str(&format!(
            "prps version={} dict={} leaves={} props={}\n",
            s.version, s.dict, s.leaves, s.props
        )),
        SubLumpCensus::Unavailable(reason) => {
            out.push_str(&format!("prps: unavailable ({reason})\n"));
        }
    }
    match &census.detail_props {
        SubLumpCensus::Absent => out.push_str("prpd: none\n"),
        SubLumpCensus::Present(s) => out.push_str(&format!(
            "prpd version={} models={} sprites={} props={}\n",
            s.version, s.models, s.sprites, s.props
        )),
        SubLumpCensus::Unavailable(reason) => {
            out.push_str(&format!("prpd: unavailable ({reason})\n"));
        }
    }
    match &census.tlpd {
        SubLumpCensus::Absent => out.push_str("tlpd: none\n"),
        SubLumpCensus::Present(s) => out.push_str(&format!(
            "tlpd version={} records={}\n",
            s.version, s.records
        )),
        SubLumpCensus::Unavailable(reason) => {
            out.push_str(&format!("tlpd: unavailable ({reason})\n"));
        }
    }
    match &census.hlpd {
        SubLumpCensus::Absent => out.push_str("hlpd: none\n"),
        SubLumpCensus::Present(s) => out.push_str(&format!(
            "hlpd version={} records={}\n",
            s.version, s.records
        )),
        SubLumpCensus::Unavailable(reason) => {
            out.push_str(&format!("hlpd: unavailable ({reason})\n"));
        }
    }
    out.push_str(&format!("entities={}\n", census.entities.len()));

    let histogram = classname_histogram(&census.entities);
    if histogram.is_empty() {
        out.push_str("classnames: none\n");
    } else {
        out.push_str("classnames:\n");
        for (classname, count) in &histogram {
            out.push_str(&format!("{classname} {count}\n"));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// vpk-list
// ---------------------------------------------------------------------------

fn run_vpk_list(path: &Path, limit: usize, filter: Option<&str>) -> Result<String> {
    let archive =
        VpkArchive::open(path).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    let needle = filter.map(str::to_lowercase);
    let mut out = String::new();
    out.push_str(&format!("version: {}\n", archive.version));
    out.push_str(&format!("entries: {}\n", archive.entries.len()));
    let shown = archive
        .entries
        .iter()
        .filter(|entry| {
            needle
                .as_ref()
                .is_none_or(|n| entry.path.to_lowercase().contains(n.as_str()))
        })
        .take(limit);
    for entry in shown {
        out.push_str(&format!("{} {}\n", entry.byte_len(), entry.path));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// census
// ---------------------------------------------------------------------------

struct CensusOutcome {
    text: String,
    success: bool,
}

#[derive(Debug)]
struct MapSummary {
    name: String,
    version: i32,
    prps_props: usize,
    prpd_props: usize,
    entities: usize,
    status: String,
}

impl MapSummary {
    fn error(name: String, version: i32, message: String) -> Self {
        MapSummary {
            name,
            version,
            prps_props: 0,
            prpd_props: 0,
            entities: 0,
            status: format!("error: {}", one_line(message)),
        }
    }
}

fn summarize_map(path: &Path) -> MapSummary {
    let name = map_name(path);
    match fs::metadata(path) {
        Ok(meta) if meta.len() == 0 => {
            return MapSummary {
                name,
                version: 0,
                prps_props: 0,
                prpd_props: 0,
                entities: 0,
                status: "empty (expected)".to_string(),
            };
        }
        Ok(_) => {}
        Err(e) => return MapSummary::error(name, 0, e.to_string()),
    }
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) => return MapSummary::error(name, 0, e.to_string()),
    };
    if bytes.is_empty() {
        return MapSummary {
            name,
            version: 0,
            prps_props: 0,
            prpd_props: 0,
            entities: 0,
            status: "empty (expected)".to_string(),
        };
    }
    let bsp = match BspFile::parse(&bytes) {
        Ok(bsp) => bsp,
        Err(e) => return MapSummary::error(name, 0, e.to_string()),
    };
    let version = bsp.version;
    let entries = match parse_game_lump_header(&bsp) {
        Ok(entries) => entries,
        Err(e) => return MapSummary::error(name, version, e),
    };
    let census = match extract_census(&bsp, &entries) {
        Ok(census) => census,
        Err(e) => return MapSummary::error(name, version, e),
    };

    let prps_props = match &census.static_props {
        SubLumpCensus::Present(s) => s.props,
        _ => 0,
    };
    let prpd_props = match &census.detail_props {
        SubLumpCensus::Present(s) => s.props,
        _ => 0,
    };

    // Any unavailable (LZMA) sub-lump is a census error: its count
    // cannot be reported, so the run must fail loudly (exit 1).
    let mut unavailable: Vec<String> = Vec::new();
    if let SubLumpCensus::Unavailable(reason) = &census.static_props {
        unavailable.push(format!("prps unavailable ({reason})"));
    }
    if let SubLumpCensus::Unavailable(reason) = &census.detail_props {
        unavailable.push(format!("prpd unavailable ({reason})"));
    }
    if let SubLumpCensus::Unavailable(reason) = &census.tlpd {
        unavailable.push(format!("tlpd unavailable ({reason})"));
    }
    if let SubLumpCensus::Unavailable(reason) = &census.hlpd {
        unavailable.push(format!("hlpd unavailable ({reason})"));
    }
    let status = if unavailable.is_empty() {
        "ok".to_string()
    } else {
        format!("error: {}", unavailable.join("; "))
    };

    MapSummary {
        name,
        version,
        prps_props,
        prpd_props,
        entities: census.entities.len(),
        status,
    }
}

fn run_census(maps_dir: &Path) -> Result<CensusOutcome> {
    let read_dir =
        fs::read_dir(maps_dir).map_err(|e| anyhow!("{}: {}", maps_dir.display(), one_line(e)))?;
    let mut paths: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| anyhow!("{}: {}", maps_dir.display(), one_line(e)))?;
        let path = entry.path();
        let is_bsp = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("bsp"));
        if is_bsp {
            paths.push(path);
        }
    }
    paths.sort_by(|a, b| {
        let a_name = a
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let b_name = b
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        a_name.cmp(&b_name).then_with(|| a.cmp(b))
    });

    let summaries: Vec<MapSummary> = paths.iter().map(|p| summarize_map(p)).collect();

    let mut out = String::new();
    let mut ok = 0usize;
    let mut empty = 0usize;
    let mut errors = 0usize;
    let mut version19 = 0usize;
    let mut version20 = 0usize;
    let mut version21 = 0usize;
    let mut total_prps = 0usize;
    let mut total_prpd = 0usize;
    let mut total_entities = 0usize;
    for summary in &summaries {
        out.push_str(&format!(
            "{} {} {} {} {} {}\n",
            summary.name,
            summary.version,
            summary.prps_props,
            summary.prpd_props,
            summary.entities,
            summary.status
        ));
        match summary.status.as_str() {
            "ok" => ok += 1,
            "empty (expected)" => empty += 1,
            _ => errors += 1,
        }
        match summary.version {
            19 => version19 += 1,
            20 => version20 += 1,
            21 => version21 += 1,
            _ => {}
        }
        total_prps += summary.prps_props;
        total_prpd += summary.prpd_props;
        total_entities += summary.entities;
    }
    out.push_str(&format!(
        "total maps={} ok={} empty={} errors={} version19={} version20={} version21={} prps_props={} prpd_props={} entities={}\n",
        summaries.len(),
        ok,
        empty,
        errors,
        version19,
        version20,
        version21,
        total_prps,
        total_prpd,
        total_entities
    ));

    Ok(CensusOutcome {
        text: out,
        success: errors == 0,
    })
}

// ---------------------------------------------------------------------------
// golden compare / record, pose show (testkit PPM + pose)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct GoldenCompareOutcome {
    text: String,
    passed: bool,
}

fn read_image_for_compare(path: &Path) -> Result<testkit::Image> {
    read_image(path).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))
}

fn check_limits(max_pct: f32, max_mean: f32) -> Result<()> {
    if !max_pct.is_finite() || max_pct < 0.0 {
        return Err(anyhow!("--max-pct must be finite and >= 0, got {max_pct}"));
    }
    if !max_mean.is_finite() || max_mean < 0.0 {
        return Err(anyhow!(
            "--max-mean must be finite and >= 0, got {max_mean}"
        ));
    }
    Ok(())
}

/// One parsed `--rect` argument: explicit `name=` or an auto `rectN` name.
#[derive(Debug, Clone)]
struct NamedRect {
    name: String,
    rect: Rect,
}

fn parse_rect_args(raw_rects: &[String]) -> Result<Vec<NamedRect>> {
    let mut rects = Vec::with_capacity(raw_rects.len());
    let mut unnamed = 0usize;
    for raw in raw_rects {
        let (name, rect_text) = match raw.split_once('=') {
            Some((name, rest)) => {
                let name = name.trim();
                if name.is_empty()
                    || !name
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
                {
                    return Err(anyhow!(
                        "invalid --rect name `{name}` (expected [A-Za-z0-9_.-]+ before `=`)"
                    ));
                }
                (name.to_string(), rest)
            }
            None => {
                unnamed += 1;
                (format!("rect{unnamed}"), raw.as_str())
            }
        };
        if rects
            .iter()
            .any(|existing: &NamedRect| existing.name == name)
        {
            return Err(anyhow!("duplicate --rect name `{name}`"));
        }
        let rect =
            Rect::parse(rect_text).map_err(|e| anyhow!("{}: {}", one_line(e), raw.trim()))?;
        rects.push(NamedRect { name, rect });
    }
    Ok(rects)
}

/// Per-region report lines (diagnostic; verdict uses the same limits).
fn region_report_lines(
    a: &testkit::Image,
    b: &testkit::Image,
    rects: &[NamedRect],
    threshold: u8,
    max_pct: f32,
    max_mean: f32,
) -> Result<String> {
    let mut out = String::new();
    for named in rects {
        let stats = compare_region(a, b, named.rect, threshold)
            .map_err(|e| anyhow!("region {} rect={}: {}", named.name, named.rect, one_line(e)))?;
        out.push_str(&format!(
            "region {} rect={} mean_abs_error: {:.3} percent_over_threshold: {:.2}% result: {}\n",
            named.name,
            named.rect,
            stats.mean_abs,
            stats.pct_over,
            if stats.passes(max_pct, max_mean) {
                "PASS"
            } else {
                "FAIL"
            },
        ));
    }
    Ok(out)
}

fn run_golden_compare(
    a_path: &Path,
    b_path: &Path,
    threshold: u8,
    max_pct: f32,
    max_mean: f32,
    rects: &[String],
) -> Result<GoldenCompareOutcome> {
    check_limits(max_pct, max_mean)?;
    let named_rects = parse_rect_args(rects)?;
    let a = read_image_for_compare(a_path)?;
    let b = read_image_for_compare(b_path)?;
    let stats = compare_images(&a, &b, threshold).map_err(|e| {
        anyhow!(
            "{} vs {}: {}",
            a_path.display(),
            b_path.display(),
            one_line(e)
        )
    })?;
    let passed = stats.passes(max_pct, max_mean);
    let mut text = format!("width: {}\nheight: {}\n", a.width, a.height);
    text.push_str(&stats.report(threshold, max_pct, max_mean));
    text.push_str(&region_report_lines(
        &a,
        &b,
        &named_rects,
        threshold,
        max_pct,
        max_mean,
    )?);
    Ok(GoldenCompareOutcome { text, passed })
}

fn worst_profile_lines(label: &str, ranked: &[(u32, f32)]) -> String {
    if ranked.is_empty() {
        return format!("worst_{label}s: none\n");
    }
    let mut out = format!("worst_{label}s:\n");
    for (index, mean) in ranked {
        out.push_str(&format!("{label} {index} mean_abs_error: {mean:.3}\n"));
    }
    out
}

fn run_golden_view(
    a_path: &Path,
    b_path: &Path,
    out_dir: &Path,
    threshold: u8,
    max_pct: f32,
    max_mean: f32,
    rects: &[String],
) -> Result<String> {
    check_limits(max_pct, max_mean)?;
    let named_rects = parse_rect_args(rects)?;
    let a = read_image_for_compare(a_path)?;
    let b = read_image_for_compare(b_path)?;
    let stats = compare_images(&a, &b, threshold).map_err(|e| {
        anyhow!(
            "{} vs {}: {}",
            a_path.display(),
            b_path.display(),
            one_line(e)
        )
    })?;
    // Compute every diagnostic before writing anything, so a bad rect or
    // mismatched pair never leaves a partial artifact set behind.
    let heatmap = diff_heatmap(&a, &b).map_err(|e| anyhow!(one_line(e)))?;
    let region_lines = region_report_lines(&a, &b, &named_rects, threshold, max_pct, max_mean)?;
    let worst_rows = worst_rows(&a, &b, 10).map_err(|e| anyhow!(one_line(e)))?;
    let worst_cols = worst_columns(&a, &b, 10).map_err(|e| anyhow!(one_line(e)))?;

    let mut report = format!(
        "a: {}\nb: {}\nwidth: {}\nheight: {}\n",
        a_path.display(),
        b_path.display(),
        a.width,
        a.height
    );
    report.push_str(&stats.report(threshold, max_pct, max_mean));
    report.push_str(&region_lines);
    report.push_str(&worst_profile_lines("row", &worst_rows));
    report.push_str(&worst_profile_lines("column", &worst_cols));

    fs::create_dir_all(out_dir).map_err(|e| anyhow!("{}: {}", out_dir.display(), one_line(e)))?;
    let a_png = out_dir.join("a.png");
    let b_png = out_dir.join("b.png");
    let diff_png = out_dir.join("diff.png");
    let report_txt = out_dir.join("report.txt");
    for (path, image) in [(&a_png, &a), (&b_png, &b), (&diff_png, &heatmap)] {
        write_png(path, image).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    }
    fs::write(&report_txt, &report)
        .map_err(|e| anyhow!("{}: {}", report_txt.display(), one_line(e)))?;

    let mut text = report;
    for path in [&a_png, &b_png, &diff_png, &report_txt] {
        text.push_str(&format!("wrote: {}\n", path.display()));
    }
    Ok(text)
}

#[derive(Debug)]
struct GoldenRunOutcome {
    text: String,
    success: bool,
}

/// First existing of `<stem>.ppm` / `<stem>.png` under `dir`.
fn golden_or_actual_path(dir: &Path, stem: &str, suffix: &str) -> Option<PathBuf> {
    for ext in ["ppm", "png"] {
        let candidate = dir.join(format!("{stem}{suffix}.{ext}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn run_golden_run(
    poses_dir: &Path,
    goldens_dir: &Path,
    actuals_dir: Option<&Path>,
    cli_threshold: Option<u8>,
    cli_max_pct: Option<f32>,
    cli_max_mean: Option<f32>,
) -> Result<GoldenRunOutcome> {
    if let Some(value) = cli_max_pct {
        check_limits(value, testkit::DEFAULT_MAX_MEAN)?;
    }
    if let Some(value) = cli_max_mean {
        check_limits(testkit::DEFAULT_MAX_PCT, value)?;
    }
    let read_dir =
        fs::read_dir(poses_dir).map_err(|e| anyhow!("{}: {}", poses_dir.display(), one_line(e)))?;
    let mut pose_paths: Vec<PathBuf> = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| anyhow!("{}: {}", poses_dir.display(), one_line(e)))?;
        let path = entry.path();
        let is_pose = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("pose"));
        if is_pose {
            pose_paths.push(path);
        }
    }
    pose_paths.sort_by(|left, right| {
        let left_stem = left
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let right_stem = right
            .file_stem()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        left_stem.cmp(&right_stem).then_with(|| left.cmp(right))
    });

    // Optional manifest: absent = empty; present-but-invalid is fatal.
    let manifest_path = goldens_dir.join("manifest.toml");
    let manifest = if manifest_path.is_file() {
        let text = fs::read_to_string(&manifest_path)
            .map_err(|e| anyhow!("{}: {}", manifest_path.display(), one_line(e)))?;
        GoldenManifest::parse(&text)
            .map_err(|e| anyhow!("{}: {}", manifest_path.display(), one_line(e)))?
    } else {
        GoldenManifest::default()
    };

    let stems: Vec<String> = pose_paths
        .iter()
        .map(|path| {
            path.file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "pose".to_string())
        })
        .collect();
    let stem_width = stems.iter().map(String::len).max().unwrap_or(4).max(4);

    let mut out = format!("{:<width$} result mean pct\n", "pose", width = stem_width);
    let (mut pass, mut fail, mut not_recorded, mut errors) = (0usize, 0usize, 0usize, 0usize);
    for (pose_path, stem) in pose_paths.iter().zip(&stems) {
        let label = format!("{stem:<stem_width$}", stem_width = stem_width);
        // A pose that does not parse is a batch ERROR, never a silent skip.
        let pose_text = match fs::read_to_string(pose_path) {
            Ok(text) => text,
            Err(e) => {
                errors += 1;
                out.push_str(&format!(
                    "{label} ERROR - - {}: {}\n",
                    pose_path.display(),
                    one_line(e)
                ));
                continue;
            }
        };
        if let Err(e) = PoseFile::parse(&pose_text) {
            errors += 1;
            out.push_str(&format!(
                "{label} ERROR - - {}: {}\n",
                pose_path.display(),
                one_line(e)
            ));
            continue;
        }

        let Some(golden_path) = golden_or_actual_path(goldens_dir, stem, "") else {
            not_recorded += 1;
            out.push_str(&format!("{label} not recorded - -\n"));
            continue;
        };
        let actual_path = match actuals_dir {
            Some(dir) => golden_or_actual_path(dir, stem, ""),
            None => golden_or_actual_path(goldens_dir, stem, ".actual"),
        };
        let Some(actual_path) = actual_path else {
            errors += 1;
            let expected = match actuals_dir {
                Some(dir) => dir.join(format!("{stem}.ppm")),
                None => goldens_dir.join(format!("{stem}.actual.ppm")),
            };
            out.push_str(&format!(
                "{label} ERROR - - missing actual {}\n",
                expected.display()
            ));
            continue;
        };

        let compared = (|| -> Result<testkit::DiffStats> {
            let golden = read_image_for_compare(&golden_path)?;
            let actual = read_image_for_compare(&actual_path)?;
            compare_images(
                &golden,
                &actual,
                manifest.threshold_for(stem, cli_threshold),
            )
            .map_err(|e| {
                anyhow!(
                    "{} vs {}: {}",
                    golden_path.display(),
                    actual_path.display(),
                    one_line(e)
                )
            })
        })();
        match compared {
            Ok(stats) => {
                let passed = stats.passes(
                    manifest.max_pct_for(stem, cli_max_pct),
                    manifest.max_mean_for(stem, cli_max_mean),
                );
                if passed {
                    pass += 1;
                } else {
                    fail += 1;
                }
                out.push_str(&format!(
                    "{label} {} {:.3} {:.2}%",
                    if passed { "PASS" } else { "FAIL" },
                    stats.mean_abs,
                    stats.pct_over,
                ));
                if let Some(source) = manifest.source_for(stem) {
                    out.push_str(&format!(" source={source}"));
                }
                out.push('\n');
            }
            Err(e) => {
                errors += 1;
                out.push_str(&format!("{label} ERROR - - {}\n", one_line(e)));
            }
        }
    }
    out.push_str(&format!(
        "total: {} pass={pass} fail={fail} not_recorded={not_recorded} errors={errors}\n",
        pose_paths.len()
    ));
    Ok(GoldenRunOutcome {
        success: fail == 0 && errors == 0,
        text: out,
    })
}

/// Quote a path/value for the printed shell command only when it
/// contains whitespace (PowerShell and POSIX shells both accept the
/// double quotes; the `$env:HL2_DIR` placeholder needs no quoting in
/// PowerShell and is left bare).
fn shell_quote_if_needed(value: &str) -> String {
    if value.chars().any(char::is_whitespace) {
        format!("\"{value}\"")
    } else {
        value.to_string()
    }
}

fn run_golden_record(pose_path: &Path, out_dir: &Path, content: Option<&Path>) -> Result<String> {
    let text = fs::read_to_string(pose_path)
        .map_err(|e| anyhow!("{}: {}", pose_path.display(), one_line(e)))?;
    let pose =
        PoseFile::parse(&text).map_err(|e| anyhow!("{}: {}", pose_path.display(), one_line(e)))?;
    fs::create_dir_all(out_dir).map_err(|e| anyhow!("{}: {}", out_dir.display(), one_line(e)))?;

    let stem = pose_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "pose".to_string());
    let screenshot = out_dir.join(format!("{stem}.ppm"));

    let content_display = match content {
        Some(content) => content.display().to_string(),
        None => match testkit::hl2_dir() {
            Some(dir) => dir.display().to_string(),
            None => "$env:HL2_DIR".to_string(),
        },
    };
    let fly_flag = match pose.mode {
        PoseMode::Fly => " --fly",
        PoseMode::Walk => "",
    };
    // Optional pose fields (sky/sun/water off, exposure) map to app flags
    // in stable order; empty for poses without those lines, so existing
    // record output is byte-identical for legacy poses.
    let extra_flags = pose
        .app_flag_args()
        .iter()
        .map(|arg| format!(" {}", shell_quote_if_needed(arg)))
        .collect::<String>();

    Ok(format!(
        "cargo run -p source-rs -- --content {} --map {}{}{} --position {} --angles {} --fov {} --width {} --height {} --screenshot {}\n",
        shell_quote_if_needed(&content_display),
        pose.map,
        fly_flag,
        extra_flags,
        pose.position_arg(),
        pose.angles_arg(),
        format_number(pose.fov),
        pose.width,
        pose.height,
        shell_quote_if_needed(&screenshot.display().to_string()),
    ))
}

fn run_pose_show(path: &Path) -> Result<String> {
    let text =
        fs::read_to_string(path).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    let pose =
        PoseFile::parse(&text).map_err(|e| anyhow!("{}: {}", path.display(), one_line(e)))?;
    Ok(pose.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ---------- temp dir ----------

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static COUNTER: AtomicUsize = AtomicUsize::new(0);
            let unique = format!(
                "xtask-test-{name}-{}-{}",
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

    // ---------- synthetic BSP builder ----------

    fn put_u16(buf: &mut Vec<u8>, v: u16) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_i32(buf: &mut Vec<u8>, v: i32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fn put_vec3(buf: &mut Vec<u8>, v: [f32; 3]) {
        for c in v {
            put_f32(buf, c);
        }
    }
    fn put_name_slot(buf: &mut Vec<u8>, name: &str) {
        let mut slot = [0u8; 128];
        slot[..name.len()].copy_from_slice(name.as_bytes());
        buf.extend_from_slice(&slot);
    }

    /// `prps` v6: dict=2, leaves=1, props=2 (stride 64).
    fn make_prps() -> Vec<u8> {
        let mut buf = Vec::new();
        put_u32(&mut buf, 2);
        put_name_slot(&mut buf, "models/props_test/a.mdl");
        put_name_slot(&mut buf, "models/props_test/b.mdl");
        put_u32(&mut buf, 1);
        put_u16(&mut buf, 42);
        put_u32(&mut buf, 2);
        for _ in 0..2 {
            put_vec3(&mut buf, [1.0, 2.0, 3.0]); // origin
            put_vec3(&mut buf, [0.0, 90.0, 0.0]); // angles
            put_u16(&mut buf, 0); // prop_type
            put_u16(&mut buf, 0); // first_leaf
            put_u16(&mut buf, 1); // leaf_count
            buf.push(6); // solid
            buf.push(0x10); // flags
            put_i32(&mut buf, 0); // skin
            put_f32(&mut buf, 0.0);
            put_f32(&mut buf, 0.0);
            put_vec3(&mut buf, [4.0, 5.0, 6.0]); // lighting origin
            put_f32(&mut buf, 1.0); // forced fade scale (v5+)
            put_u16(&mut buf, 0); // min dx (v6)
            put_u16(&mut buf, 9); // max dx (v6)
        }
        assert_eq!(buf.len(), 4 + 2 * 128 + 4 + 2 + 4 + 2 * 64);
        buf
    }

    /// `prpd` v4: models=0, sprites=1, props=2 (52-byte records).
    fn make_prpd() -> Vec<u8> {
        let mut buf = Vec::new();
        put_u32(&mut buf, 0);
        put_u32(&mut buf, 1);
        for v in [-8.0f32, 0.0, 8.0, 16.0, 0.0, 0.0, 0.5, 0.5] {
            put_f32(&mut buf, v);
        }
        put_u32(&mut buf, 2);
        buf.extend_from_slice(&[0u8; 52]);
        buf.extend_from_slice(&[0u8; 52]);
        assert_eq!(buf.len(), 4 + 4 + 32 + 4 + 2 * 52);
        buf
    }

    struct SyntheticBsp {
        bytes: Vec<u8>,
        entities_len: usize,
        prpd_len: usize,
        tlpd_len: usize,
        hlpd_len: usize,
        prps_len: usize,
    }

    fn make_synthetic_bsp(prps_flags: u16) -> SyntheticBsp {
        let entities: &[u8] = b"{\n\"classname\" \"worldspawn\"\n}\n{\n\"classname\" \"info_player_start\"\n}\n{\n\"classname\" \"info_player_start\"\n}\n{\n\"classname\" \"prop_static\"\n}\n{\n\"classname\" \"prop_static\"\n}\n{\n\"classname\" \"prop_static\"\n}\n";
        let prpd = make_prpd();
        // tlpd: one 5-byte record; hlpd: empty (count 0, 4 bytes).
        let mut tlpd = Vec::new();
        put_u32(&mut tlpd, 1);
        tlpd.extend_from_slice(&[10, 20, 30, 2, 5]);
        let mut hlpd = Vec::new();
        put_u32(&mut hlpd, 0);
        let prps = make_prps();

        let ent_off = 1036usize; // HEADER_SIZE
        let gl_off = ent_off + entities.len();
        let header = 4 + 4 * 16;
        let prpd_off = gl_off + header;
        let tlpd_off = prpd_off + prpd.len();
        let hlpd_off = tlpd_off + tlpd.len();
        let prps_off = hlpd_off + hlpd.len();

        let mut gl = Vec::new();
        put_i32(&mut gl, 4);
        for (id, flags, ver, off, len) in [
            (*b"prpd", 0u16, 4u16, prpd_off, prpd.len()),
            (*b"tlpd", 0u16, 0u16, tlpd_off, tlpd.len()),
            (*b"hlpd", 0u16, 0u16, hlpd_off, hlpd.len()),
            (*b"prps", prps_flags, 6u16, prps_off, prps.len()),
        ] {
            gl.extend_from_slice(&id);
            put_u16(&mut gl, flags);
            put_u16(&mut gl, ver);
            put_i32(&mut gl, off as i32);
            put_i32(&mut gl, len as i32);
        }
        gl.extend_from_slice(&prpd);
        gl.extend_from_slice(&tlpd);
        gl.extend_from_slice(&hlpd);
        gl.extend_from_slice(&prps);

        let mut file = vec![0u8; gl_off + gl.len()];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        let write_lump = |file: &mut Vec<u8>, idx: usize, off: usize, len: usize| {
            let base = 8 + idx * 16;
            file[base..base + 4].copy_from_slice(&(off as i32).to_le_bytes());
            file[base + 4..base + 8].copy_from_slice(&(len as i32).to_le_bytes());
        };
        write_lump(&mut file, 0, ent_off, entities.len());
        write_lump(&mut file, 35, gl_off, gl.len());
        file[1032..1036].copy_from_slice(&7i32.to_le_bytes());
        file[ent_off..ent_off + entities.len()].copy_from_slice(entities);
        file[gl_off..gl_off + gl.len()].copy_from_slice(&gl);

        SyntheticBsp {
            bytes: file,
            entities_len: entities.len(),
            prpd_len: prpd.len(),
            tlpd_len: tlpd.len(),
            hlpd_len: hlpd.len(),
            prps_len: prps.len(),
        }
    }

    fn make_empty_bsp() -> Vec<u8> {
        let mut file = vec![0u8; 1036];
        file[0..4].copy_from_slice(b"VBSP");
        file[4..8].copy_from_slice(&20i32.to_le_bytes());
        file
    }

    fn write_file(dir: &Path, name: &str, bytes: &[u8]) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, bytes).expect("write test file");
        path
    }

    // ---------- bsp-info tests ----------

    #[test]
    fn bsp_info_synthetic_contains_expected_lines() {
        let tmp = TempDir::new("bsp-info");
        let built = make_synthetic_bsp(0);
        assert_eq!(built.prpd_len, 148);
        assert_eq!(built.tlpd_len, 9);
        assert_eq!(built.hlpd_len, 4);
        assert_eq!(built.prps_len, 398);
        let path = write_file(&tmp.path, "testmap.bsp", &built.bytes);

        let out = run_bsp_info(&path).expect("bsp-info should succeed");

        assert!(out.contains("map: testmap"), "{out}");
        assert!(out.contains("magic: VBSP"), "{out}");
        assert!(out.contains("version: 20"), "{out}");
        assert!(
            out.contains(&format!("size: {}\n", built.bytes.len())),
            "{out}"
        );
        assert!(out.contains("map_revision: 7"), "{out}");

        // Lump table: idx name offset length version, empty flagged.
        assert!(
            out.contains(&format!("0 ENTITIES 1036 {} 0\n", built.entities_len)),
            "{out}"
        );
        assert!(out.contains("1 PLANES 0 0 0 empty"), "{out}");
        assert!(out.contains("35 GAME_LUMP"), "{out}");
        assert!(out.contains("61 lump61 0 0 0 empty"), "{out}");
        assert!(out.contains("63 lump63 0 0 0 empty"), "{out}");
        assert_eq!(out.lines().filter(|l| l.contains(" empty")).count(), 62);

        // Game lump sub-lumps, in file order.
        let p_prpd = out.find("prpd 4 148").expect("prpd line");
        let p_tlpd = out.find("tlpd 0 9").expect("tlpd line");
        let p_hlpd = out.find("hlpd 0 4").expect("hlpd line");
        let p_prps = out.find("prps 6 398").expect("prps line");
        assert!(
            p_prpd < p_tlpd && p_tlpd < p_hlpd && p_hlpd < p_prps,
            "{out}"
        );

        // Census.
        assert!(
            out.contains("prps version=6 dict=2 leaves=1 props=2"),
            "{out}"
        );
        assert!(
            out.contains("prpd version=4 models=0 sprites=1 props=2"),
            "{out}"
        );
        assert!(out.contains("tlpd version=0 records=1"), "{out}");
        assert!(out.contains("hlpd version=0 records=0"), "{out}");
        assert!(out.contains("entities=6"), "{out}");

        // Histogram: top 10 descending, ties by name.
        assert!(out.contains("prop_static 3"), "{out}");
        assert!(out.contains("info_player_start 2"), "{out}");
        assert!(out.contains("worldspawn 1"), "{out}");
        let h1 = out.find("prop_static 3").expect("histogram 1");
        let h2 = out.find("info_player_start 2").expect("histogram 2");
        let h3 = out.find("worldspawn 1").expect("histogram 3");
        assert!(h1 < h2 && h2 < h3, "{out}");
    }

    #[test]
    fn bsp_info_empty_bsp_header_only() {
        let tmp = TempDir::new("bsp-empty");
        let path = write_file(&tmp.path, "hollow.bsp", &make_empty_bsp());
        let out = run_bsp_info(&path).expect("empty-lump bsp should succeed");
        assert!(out.contains("game_lump: empty"), "{out}");
        assert!(out.contains("prps: none"), "{out}");
        assert!(out.contains("prpd: none"), "{out}");
        assert!(out.contains("tlpd: none"), "{out}");
        assert!(out.contains("hlpd: none"), "{out}");
        assert!(out.contains("entities=0"), "{out}");
        assert!(out.contains("classnames: none"), "{out}");
    }

    #[test]
    fn bsp_info_zero_byte_file_is_one_line_error() {
        let tmp = TempDir::new("bsp-zero");
        let path = write_file(&tmp.path, "zero.bsp", &[]);
        let err = run_bsp_info(&path).expect_err("0-byte file must be an error");
        let msg = format!("{err}");
        assert!(msg.contains("empty file (0 bytes)"), "{msg}");
        assert!(!msg.contains('\n'), "error must be one line: {msg}");
    }

    #[test]
    fn bsp_info_malformed_inputs_do_not_panic() {
        let tmp = TempDir::new("bsp-bad");
        // Truncated (shorter than the 1036-byte header).
        let short = write_file(&tmp.path, "short.bsp", &[0u8; 100]);
        assert!(run_bsp_info(&short).is_err());
        // Bad magic.
        let mut bad = make_empty_bsp();
        bad[0..4].copy_from_slice(b"XXXX");
        let bad_path = write_file(&tmp.path, "badmagic.bsp", &bad);
        assert!(run_bsp_info(&bad_path).is_err());
        // Lump out of bounds.
        let mut oob = make_empty_bsp();
        oob[8 + 16..8 + 16 + 4].copy_from_slice(&5000i32.to_le_bytes());
        oob[8 + 16 + 4..8 + 16 + 8].copy_from_slice(&16i32.to_le_bytes());
        let oob_path = write_file(&tmp.path, "oob.bsp", &oob);
        assert!(run_bsp_info(&oob_path).is_err());
        // Missing file.
        assert!(run_bsp_info(&tmp.path.join("missing.bsp")).is_err());
    }

    #[test]
    fn bsp_info_reports_lzma_flag_without_failing() {
        let tmp = TempDir::new("bsp-lzma");
        let built = make_synthetic_bsp(1); // LZMA flag on prps only
        let path = write_file(&tmp.path, "compressed.bsp", &built.bytes);
        let out = run_bsp_info(&path).expect("lzma-flagged bsp-info should succeed");
        assert!(out.contains("prps 6 398 lzma"), "{out}");
        assert!(out.contains("prps: unavailable (prps lzma)"), "{out}");
        // Uncompressed siblings still census.
        assert!(
            out.contains("prpd version=4 models=0 sprites=1 props=2"),
            "{out}"
        );
        assert!(out.contains("tlpd version=0 records=1"), "{out}");
    }

    // ---------- census tests ----------

    #[test]
    fn census_synthetic_ok_and_empty() {
        let tmp = TempDir::new("census-ok");
        let built = make_synthetic_bsp(0);
        write_file(&tmp.path, "a_map.bsp", &built.bytes);
        write_file(&tmp.path, "b_empty.bsp", &[]);
        // Non-BSP files are ignored.
        write_file(&tmp.path, "notes.txt", b"not a map");

        let outcome = run_census(&tmp.path).expect("census should run");
        assert!(outcome.success, "{}", outcome.text);
        assert!(
            outcome.text.contains("a_map 20 2 2 6 ok"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("b_empty 0 0 0 0 empty (expected)"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains(
                "total maps=2 ok=1 empty=1 errors=0 version19=0 version20=1 version21=0 prps_props=2 prpd_props=2 entities=6"
            ),
            "{}",
            outcome.text
        );
        // Sorted by file name.
        let pa = outcome.text.find("a_map").expect("a line");
        let pb = outcome.text.find("b_empty").expect("b line");
        assert!(pa < pb);
    }

    #[test]
    fn census_parse_error_fails_but_prints_summary() {
        let tmp = TempDir::new("census-err");
        write_file(&tmp.path, "bad.bsp", b"not a bsp at all");
        let outcome = run_census(&tmp.path).expect("census should run");
        assert!(!outcome.success);
        assert!(
            outcome.text.contains("bad 0 0 0 0 error:"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("total maps=1 ok=0 empty=0 errors=1"),
            "{}",
            outcome.text
        );
    }

    #[test]
    fn census_missing_dir_is_error() {
        let tmp = TempDir::new("census-missing");
        assert!(run_census(&tmp.path.join("nope")).is_err());
    }

    // ---------- synthetic VPK builder + tests ----------

    struct VpkSpec {
        ext: &'static str,
        dir: &'static str,
        filename: &'static str,
        preload: &'static [u8],
        chunks: Vec<(u16, u32, u32)>, // archive_index, offset, length
    }

    fn push_cstr(out: &mut Vec<u8>, text: &str) {
        out.extend_from_slice(text.as_bytes());
        out.push(0);
    }

    fn build_vpk(tmp: &TempDir, version: u32, specs: &[VpkSpec]) -> PathBuf {
        let mut tree: Vec<u8> = Vec::new();
        for spec in specs {
            push_cstr(&mut tree, spec.ext);
            push_cstr(&mut tree, spec.dir);
            push_cstr(&mut tree, spec.filename);
            tree.extend_from_slice(&0u32.to_le_bytes()); // crc
            tree.extend_from_slice(&(spec.preload.len() as u16).to_le_bytes());
            for &(index, offset, length) in &spec.chunks {
                tree.extend_from_slice(&index.to_le_bytes());
                tree.extend_from_slice(&offset.to_le_bytes());
                tree.extend_from_slice(&length.to_le_bytes());
            }
            tree.extend_from_slice(&0xFFFFu16.to_le_bytes()); // chunk terminator
            tree.extend_from_slice(spec.preload);
            push_cstr(&mut tree, ""); // end of filenames
            push_cstr(&mut tree, ""); // end of directories
        }
        push_cstr(&mut tree, ""); // end of extensions

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&0x55AA_1234u32.to_le_bytes());
        bytes.extend_from_slice(&version.to_le_bytes());
        bytes.extend_from_slice(&(tree.len() as u32).to_le_bytes());
        if version == 2 {
            bytes.extend_from_slice(&0u32.to_le_bytes()); // embedded chunk size
            bytes.extend_from_slice(&0u32.to_le_bytes()); // chunk hashes size
            bytes.extend_from_slice(&0u32.to_le_bytes()); // self hashes size
            bytes.extend_from_slice(&0u32.to_le_bytes()); // signature size
        }
        bytes.extend_from_slice(&tree);
        write_file(&tmp.path, "sample_dir.vpk", &bytes)
    }

    fn sample_vpk_specs() -> Vec<VpkSpec> {
        vec![
            VpkSpec {
                ext: "txt",
                dir: " ",
                filename: "README",
                preload: b"hello", // 5, preload-only
                chunks: vec![],
            },
            VpkSpec {
                ext: "txt",
                dir: "docs",
                filename: "notes",
                preload: b"ab", // 2 + chunk 10 = 12
                chunks: vec![(0, 0, 10)],
            },
            VpkSpec {
                ext: "bin",
                dir: "data",
                filename: "raw",
                preload: b"", // chunk only, 4
                chunks: vec![(0, 10, 4)],
            },
        ]
    }

    #[test]
    fn vpk_list_v1_sizes_limit_and_filter() {
        let tmp = TempDir::new("vpk-v1");
        let path = build_vpk(&tmp, 1, &sample_vpk_specs());

        let out = run_vpk_list(&path, 50, None).expect("vpk-list v1");
        assert!(out.contains("version: 1"), "{out}");
        assert!(out.contains("entries: 3"), "{out}");
        assert!(out.contains("5 readme.txt"), "{out}");
        assert!(out.contains("12 docs/notes.txt"), "{out}");
        assert!(out.contains("4 data/raw.bin"), "{out}");

        // Limit applies after filtering.
        let limited = run_vpk_list(&path, 1, None).expect("limited");
        assert!(limited.contains("5 readme.txt"), "{limited}");
        assert!(!limited.contains("docs/notes.txt"), "{limited}");

        // Filter is case-insensitive.
        let filtered = run_vpk_list(&path, 50, Some("NOTES")).expect("filtered");
        assert!(filtered.contains("12 docs/notes.txt"), "{filtered}");
        assert!(!filtered.contains("readme.txt"), "{filtered}");
        assert!(filtered.contains("entries: 3"), "{filtered}");

        // No match: headers only.
        let none = run_vpk_list(&path, 50, Some("zzz")).expect("no match");
        assert!(none.contains("entries: 3"), "{none}");
        assert!(!none.contains(".txt"), "{none}");
    }

    #[test]
    fn vpk_list_v2_header() {
        let tmp = TempDir::new("vpk-v2");
        let path = build_vpk(&tmp, 2, &sample_vpk_specs());
        let out = run_vpk_list(&path, 50, None).expect("vpk-list v2");
        assert!(out.contains("version: 2"), "{out}");
        assert!(out.contains("entries: 3"), "{out}");
        assert!(out.contains("12 docs/notes.txt"), "{out}");
    }

    #[test]
    fn vpk_list_malformed_does_not_panic() {
        let tmp = TempDir::new("vpk-bad");
        let path = write_file(&tmp.path, "bad_dir.vpk", b"garbage-data");
        assert!(run_vpk_list(&path, 50, None).is_err());
        let empty = write_file(&tmp.path, "empty_dir.vpk", &[]);
        assert!(run_vpk_list(&empty, 50, None).is_err());
        assert!(run_vpk_list(&tmp.path.join("missing_dir.vpk"), 50, None).is_err());
    }

    // ---------- golden / pose tests ----------

    fn write_ppm_file(dir: &Path, name: &str, image: &testkit::Image) -> PathBuf {
        let path = dir.join(name);
        testkit::write_ppm(&path, image).expect("write synthetic ppm");
        path
    }

    #[test]
    fn golden_compare_identical_passes() {
        let tmp = TempDir::new("golden-pass");
        let image = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![10, 20, 30, 255, 200, 210, 220, 255],
        };
        let a = write_ppm_file(&tmp.path, "a.ppm", &image);
        let b = write_ppm_file(&tmp.path, "b.ppm", &image);

        let outcome = run_golden_compare(&a, &b, 8, 2.0, 4.0, &[]).expect("compare runs");
        assert!(
            outcome.passed,
            "identical images must pass: {}",
            outcome.text
        );
        assert!(outcome.text.contains("width: 2"), "{}", outcome.text);
        assert!(outcome.text.contains("height: 1"), "{}", outcome.text);
        assert!(
            outcome.text.contains("mean_abs_error: 0.000"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("percent_over_threshold: 0.00%"),
            "{}",
            outcome.text
        );
        assert!(outcome.text.contains("result: PASS"), "{}", outcome.text);
    }

    #[test]
    fn golden_compare_large_difference_fails() {
        let tmp = TempDir::new("golden-fail");
        let a_img = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![0, 0, 0, 255, 255, 255, 255, 255],
        };
        let b_img = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![0, 0, 0, 255, 0, 0, 0, 255],
        };
        let a = write_ppm_file(&tmp.path, "a.ppm", &a_img);
        let b = write_ppm_file(&tmp.path, "b.ppm", &b_img);

        // One of two pixels differs by 255 per channel: pct_over=50%,
        // mean_abs = 3*255/8 = 95.625. Both breach the default limits;
        // loosening only the limits to exactly the stats passes.
        let outcome = run_golden_compare(&a, &b, 8, 2.0, 4.0, &[]).expect("compare runs");
        assert!(
            !outcome.passed,
            "large difference must fail: {}",
            outcome.text
        );
        assert!(outcome.text.contains("result: FAIL"), "{}", outcome.text);
        assert!(
            outcome.text.contains("percent_over_threshold: 50.00%"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("mean_abs_error: 95.625"),
            "{}",
            outcome.text
        );
        let loosened = run_golden_compare(&a, &b, 8, 50.0, 95.625, &[]).expect("compare runs");
        assert!(loosened.passed, "boundary limits are inclusive");
    }

    #[test]
    fn golden_compare_errors_are_clean() {
        let tmp = TempDir::new("golden-err");
        let a_img = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![0u8; 8],
        };
        let b_img = testkit::Image {
            width: 1,
            height: 1,
            rgba8: vec![0u8; 4],
        };
        let a = write_ppm_file(&tmp.path, "a.ppm", &a_img);
        let b = write_ppm_file(&tmp.path, "b.ppm", &b_img);
        let err = run_golden_compare(&a, &b, 8, 2.0, 4.0, &[]).expect_err("size mismatch");
        assert!(format!("{err}").contains("dimension mismatch"), "{err}");

        let bad = write_file(&tmp.path, "bad.ppm", b"P6\n1 1\n65535\n\x00\x00\x00");
        assert!(run_golden_compare(&bad, &a, 8, 2.0, 4.0, &[]).is_err());
        assert!(run_golden_compare(&tmp.path.join("missing.ppm"), &a, 8, 2.0, 4.0, &[]).is_err());
        assert!(run_golden_compare(&a, &b, 8, -1.0, 4.0, &[]).is_err());
        assert!(run_golden_compare(&a, &b, 8, 2.0, f32::NAN, &[]).is_err());
    }

    const POSE_TEXT: &str = "\
map d1_trainstation_01
pos 128 -64 64.5
angles -5 90
fov 90
size 1920 1080
mode fly
";

    #[test]
    fn pose_show_prints_normalized_fields() {
        let tmp = TempDir::new("pose-show");
        // Shuffled input with a comment still prints normalized order.
        let path = write_file(
            &tmp.path,
            "spawn.pose",
            b"# c\nmode fly\nsize 1920 1080\nfov 90\nangles -5 90\npos 128 -64 64.5\nmap d1_trainstation_01\n",
        );
        let out = run_pose_show(&path).expect("pose show runs");
        assert_eq!(out, POSE_TEXT);
    }

    #[test]
    fn pose_show_bad_file_errors_with_line() {
        let tmp = TempDir::new("pose-bad");
        let path = write_file(&tmp.path, "bad.pose", b"map m\nbogus 1\n");
        let err = run_pose_show(&path).expect_err("bad pose must error");
        let msg = format!("{err}");
        assert!(msg.contains("line 2"), "{msg}");
        assert!(msg.contains("unknown key"), "{msg}");
        assert!(run_pose_show(&tmp.path.join("missing.pose")).is_err());
    }

    #[test]
    fn golden_record_prints_exact_app_command_fly() {
        let tmp = TempDir::new("golden-record");
        let pose = write_file(&tmp.path, "spawn.pose", POSE_TEXT.as_bytes());
        let out_dir = tmp.path.join("goldens");
        let content = PathBuf::from("/hl2");
        let out = run_golden_record(&pose, &out_dir, Some(&content)).expect("record runs");
        let screenshot = out_dir.join("spawn.ppm");
        let expected = format!(
            "cargo run -p source-rs -- --content /hl2 --map d1_trainstation_01 --fly \
             --position 128,-64,64.5 --angles -5,90 --fov 90 --width 1920 --height 1080 \
             --screenshot {}\n",
            screenshot.display()
        );
        assert_eq!(out, expected);
        assert!(
            out_dir.is_dir(),
            "record creates the output dir for the app"
        );
    }

    #[test]
    fn golden_record_walk_has_no_fly_flag_and_placeholder_content() {
        let tmp = TempDir::new("golden-record-walk");
        let walk = POSE_TEXT.replace("mode fly", "mode walk");
        let pose = write_file(&tmp.path, "vista.pose", walk.as_bytes());
        let out_dir = tmp.path.join("out");
        let out = run_golden_record(&pose, &out_dir, Some(&PathBuf::from("HL2ROOT")))
            .expect("record runs");
        assert!(out.contains("--content HL2ROOT"), "{out}");
        assert!(
            !out.contains("--fly"),
            "walk mode must not pass --fly: {out}"
        );
        assert!(
            out.contains(&format!(
                "--screenshot {}",
                out_dir.join("vista.ppm").display()
            )),
            "{out}"
        );
        // Bad pose file: clean error, no command.
        let bad = write_file(&tmp.path, "bad.pose", b"nonsense\n");
        assert!(run_golden_record(&bad, &out_dir, None).is_err());
        // The no-content-override path resolves HL2_DIR or the placeholder;
        // either way the command skeleton is present.
        let out = run_golden_record(&pose, &out_dir, None).expect("record runs");
        assert!(out.contains("--content "), "{out}");
        assert!(out.contains("--map d1_trainstation_01"), "{out}");
    }

    // ---------- golden view / regions / run ----------

    /// 4x2 pair differing only in the right half (red +10).
    fn region_images() -> (testkit::Image, testkit::Image) {
        let a = testkit::Image {
            width: 4,
            height: 2,
            rgba8: [100, 100, 100, 255].repeat(8),
        };
        let mut b = a.clone();
        for y in 0..2 {
            for x in 2..4 {
                b.rgba8[(y * 4 + x) * 4] = 110;
            }
        }
        (a, b)
    }

    #[test]
    fn golden_compare_rects_report_region_lines() {
        let tmp = TempDir::new("golden-rect");
        let (a_img, b_img) = region_images();
        let a = write_ppm_file(&tmp.path, "a.ppm", &a_img);
        let b = write_ppm_file(&tmp.path, "b.ppm", &b_img);
        let rects = vec!["left=0,0,2,2".to_string(), "right=2,0,2,2".to_string()];
        let outcome = run_golden_compare(&a, &b, 8, 2.0, 4.0, &rects).expect("compare with rects");
        assert!(
            outcome
                .text
                .contains("region left rect=0,0,2,2 mean_abs_error: 0.000 percent_over_threshold: 0.00% result: PASS"),
            "{}",
            outcome.text
        );
        assert!(
            outcome
                .text
                .contains("region right rect=2,0,2,2 mean_abs_error: 2.500 percent_over_threshold: 100.00% result: FAIL"),
            "{}",
            outcome.text
        );
        // Unnamed rects get rect1... names; bad rects are clean errors.
        let unnamed = run_golden_compare(&a, &b, 8, 2.0, 4.0, &["0,0,1,1".to_string()])
            .expect("unnamed rect");
        assert!(
            unnamed.text.contains("region rect1 rect=0,0,1,1"),
            "{}",
            unnamed.text
        );
        assert!(run_golden_compare(&a, &b, 8, 2.0, 4.0, &["3,0,2,2".to_string()]).is_err());
        assert!(run_golden_compare(&a, &b, 8, 2.0, 4.0, &["0,0,0,2".to_string()]).is_err());
        assert!(run_golden_compare(&a, &b, 8, 2.0, 4.0, &["x=0,0".to_string()]).is_err());
        assert!(
            run_golden_compare(
                &a,
                &b,
                8,
                2.0,
                4.0,
                &["dup=0,0,1,1".to_string(), "dup=0,0,1,1".to_string()],
            )
            .is_err()
        );
    }

    #[test]
    fn golden_view_writes_pngs_heatmap_and_report() {
        let tmp = TempDir::new("golden-view");
        let (a_img, b_img) = region_images();
        let a = write_ppm_file(&tmp.path, "golden.ppm", &a_img);
        let b = write_ppm_file(&tmp.path, "actual.ppm", &b_img);
        let out_dir = tmp.path.join("view");
        let text = run_golden_view(
            &a,
            &b,
            &out_dir,
            8,
            2.0,
            4.0,
            &["right=2,0,2,2".to_string()],
        )
        .expect("view runs");
        for name in ["a.png", "b.png", "diff.png", "report.txt"] {
            assert!(out_dir.join(name).is_file(), "{name} written: {text}");
            assert!(
                text.contains(&format!("wrote: {}", out_dir.join(name).display())),
                "{text}"
            );
        }
        // PNG artifacts decode back to the inputs; diff is the ×4 heatmap.
        let a_png = testkit::read_image(&out_dir.join("a.png")).expect("a.png reads");
        assert_eq!(a_png.rgba8, a_img.rgba8);
        let diff = testkit::read_image(&out_dir.join("diff.png")).expect("diff.png reads");
        let mut expected_diff = [0u8, 0, 0, 255].repeat(8);
        for y in 0..2 {
            for x in 2..4 {
                let at = (y * 4 + x) * 4;
                expected_diff[at] = 40;
            }
        }
        assert_eq!(diff.rgba8, expected_diff);
        let report = fs::read_to_string(out_dir.join("report.txt")).expect("report reads");
        assert!(report.contains("result: FAIL"), "{report}");
        assert!(report.contains("region right rect=2,0,2,2"), "{report}");
        assert!(
            report.contains("worst_rows:\nrow 0 mean_abs_error: 1.250"),
            "{report}"
        );
        assert!(
            report.contains("worst_columns:\ncolumn 2 mean_abs_error: 2.500"),
            "{report}"
        );
        assert!(report.contains(&format!("a: {}", a.display())), "{report}");
        // PNG inputs are equally viewable.
        let png_out = tmp.path.join("view-png");
        run_golden_view(
            &out_dir.join("a.png"),
            &out_dir.join("b.png"),
            &png_out,
            8,
            2.0,
            4.0,
            &[],
        )
        .expect("png inputs view");
        assert!(png_out.join("diff.png").is_file());
        // Bad rect: error before any artifact is written.
        let bad_out = tmp.path.join("view-bad");
        assert!(run_golden_view(&a, &b, &bad_out, 8, 2.0, 4.0, &["9,9,2,2".to_string()]).is_err());
        assert!(!bad_out.exists(), "no partial artifacts on error");
    }

    fn write_pose(dir: &Path, stem: &str) -> PathBuf {
        write_file(dir, &format!("{stem}.pose"), POSE_TEXT.as_bytes())
    }

    #[test]
    fn golden_run_batch_pass_fail_not_recorded_and_missing_actual() {
        let tmp = TempDir::new("golden-run");
        let poses = tmp.path.join("poses");
        let goldens = tmp.path.join("goldens");
        fs::create_dir_all(&poses).expect("poses dir");
        fs::create_dir_all(&goldens).expect("goldens dir");
        write_pose(&poses, "alpha_pass");
        write_pose(&poses, "beta_fail");
        write_pose(&poses, "gamma_missing");
        write_pose(&poses, "delta_noactual");

        let base = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![100, 100, 100, 255, 100, 100, 100, 255],
        };
        let mut changed = base.clone();
        changed.rgba8[0] = 200;
        write_ppm_file(&goldens, "alpha_pass.ppm", &base);
        write_ppm_file(&goldens, "alpha_pass.actual.ppm", &base);
        write_ppm_file(&goldens, "beta_fail.ppm", &base);
        write_ppm_file(&goldens, "beta_fail.actual.ppm", &changed);
        write_ppm_file(&goldens, "delta_noactual.ppm", &base);

        let outcome = run_golden_run(&poses, &goldens, None, Some(8), Some(2.0), Some(4.0))
            .expect("run completes");
        assert!(
            !outcome.success,
            "a FAIL plus an ERROR must fail the batch: {}",
            outcome.text
        );
        assert!(
            outcome.text.contains("alpha_pass") && outcome.text.contains("PASS 0.000 0.00%"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("beta_fail") && outcome.text.contains("FAIL 12.500 50.00%"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("gamma_missing") && outcome.text.contains("not recorded - -"),
            "{}",
            outcome.text
        );
        assert!(
            outcome
                .text
                .contains("delta_noactual ERROR - - missing actual"),
            "{}",
            outcome.text
        );
        assert!(
            outcome
                .text
                .contains("total: 4 pass=1 fail=1 not_recorded=1 errors=1"),
            "{}",
            outcome.text
        );
        // Sorted by stem.
        let pa = outcome.text.find("alpha_pass").expect("alpha");
        let pb = outcome.text.find("beta_fail").expect("beta");
        let pg = outcome.text.find("gamma_missing").expect("gamma");
        assert!(pa < pb && pb < pg, "{}", outcome.text);

        // Removing the failing pair's difference + the unrendered pose
        // (renamed away) leaves only PASS/not-recorded: success.
        write_ppm_file(&goldens, "beta_fail.actual.ppm", &base);
        fs::rename(
            poses.join("delta_noactual.pose"),
            poses.join("delta_noactual.pose.bak"),
        )
        .expect("hide pose");
        let passing = run_golden_run(&poses, &goldens, None, Some(8), Some(2.0), Some(4.0))
            .expect("run completes");
        assert!(
            passing.success,
            "PASS + not recorded must succeed: {}",
            passing.text
        );
        assert!(
            passing
                .text
                .contains("total: 3 pass=2 fail=0 not_recorded=1 errors=0"),
            "{}",
            passing.text
        );
    }

    #[test]
    fn golden_run_manifest_source_and_tolerance_override() {
        let tmp = TempDir::new("golden-run-manifest");
        let poses = tmp.path.join("poses");
        let goldens = tmp.path.join("goldens");
        fs::create_dir_all(&poses).expect("poses dir");
        fs::create_dir_all(&goldens).expect("goldens dir");
        write_pose(&poses, "coast_bridge");
        let base = testkit::Image {
            width: 2,
            height: 1,
            rgba8: vec![100, 100, 100, 255, 100, 100, 100, 255],
        };
        let mut changed = base.clone();
        changed.rgba8[0] = 200;
        write_ppm_file(&goldens, "coast_bridge.ppm", &base);
        write_ppm_file(&goldens, "coast_bridge.actual.ppm", &changed);
        // Without the manifest override this pair FAILs (mean 12.5, pct 50).
        let strict =
            run_golden_run(&poses, &goldens, None, Some(8), None, None).expect("strict run");
        assert!(
            !strict.success && strict.text.contains("FAIL"),
            "{}",
            strict.text
        );

        write_file(
            &goldens,
            "manifest.toml",
            b"[poses.coast_bridge]\nsource = \"hl2\"\nnotes = \"reference\"\nmax_pct = 100.0\nmax_mean = 20.0\n",
        );
        let outcome =
            run_golden_run(&poses, &goldens, None, Some(8), None, None).expect("manifest run");
        assert!(
            outcome.success,
            "manifest loosening must pass: {}",
            outcome.text
        );
        assert!(
            outcome
                .text
                .contains("coast_bridge PASS 12.500 50.00% source=hl2"),
            "{}",
            outcome.text
        );
    }

    #[test]
    fn golden_run_bad_manifest_is_fatal_with_line_number() {
        let tmp = TempDir::new("golden-run-badmanifest");
        let poses = tmp.path.join("poses");
        let goldens = tmp.path.join("goldens");
        fs::create_dir_all(&poses).expect("poses dir");
        fs::create_dir_all(&goldens).expect("goldens dir");
        write_pose(&poses, "alpha");
        write_file(
            &goldens,
            "manifest.toml",
            b"[poses.alpha]\nthreshold = 999\n",
        );
        let err = run_golden_run(&poses, &goldens, None, None, None, None)
            .expect_err("bad manifest must error");
        let msg = format!("{err}");
        assert!(msg.contains("manifest.toml"), "{msg}");
        assert!(msg.contains("line 2"), "{msg}");
        assert!(msg.contains("out of range"), "{msg}");
    }

    #[test]
    fn golden_run_actuals_dir_and_bad_pose_error_line() {
        let tmp = TempDir::new("golden-run-actuals");
        let poses = tmp.path.join("poses");
        let goldens = tmp.path.join("goldens");
        let actuals = tmp.path.join("actuals");
        for dir in [&poses, &goldens, &actuals] {
            fs::create_dir_all(dir).expect("create dir");
        }
        write_pose(&poses, "alpha_pass");
        write_file(&poses, "zeta_bad.pose", b"map m\nbogus 1\n");
        let base = testkit::Image {
            width: 1,
            height: 1,
            rgba8: vec![1, 2, 3, 255],
        };
        write_ppm_file(&goldens, "alpha_pass.ppm", &base);
        write_ppm_file(&actuals, "alpha_pass.ppm", &base);
        let outcome = run_golden_run(&poses, &goldens, Some(&actuals), None, None, None)
            .expect("run completes");
        assert!(!outcome.success, "bad pose is an ERROR: {}", outcome.text);
        assert!(
            outcome.text.contains("alpha_pass") && outcome.text.contains("PASS 0.000"),
            "{}",
            outcome.text
        );
        assert!(
            outcome.text.contains("zeta_bad") && outcome.text.contains("ERROR - -"),
            "{}",
            outcome.text
        );
        assert!(outcome.text.contains("line 2"), "{}", outcome.text);
        assert!(run_golden_run(&tmp.path.join("nope"), &goldens, None, None, None, None).is_err());
    }

    #[test]
    fn golden_record_maps_optional_pose_fields_to_flags() {
        let tmp = TempDir::new("golden-record-flags");
        let extended = format!("{POSE_TEXT}exposure 1.5\nsun 0\nsky 0\nwater 1\n");
        let pose = write_file(&tmp.path, "spawn.pose", extended.as_bytes());
        let out_dir = tmp.path.join("goldens");
        let out =
            run_golden_record(&pose, &out_dir, Some(&PathBuf::from("/hl2"))).expect("record runs");
        assert!(
            out.contains("--fly --no-sky --no-sun --exposure 1.5 --position"),
            "{out}"
        );
        assert!(!out.contains("--no-water"), "water 1 is the default: {out}");
        // Full pose extension lines also round-trip through pose show.
        let shown = run_pose_show(&pose).expect("pose show runs");
        assert!(
            shown.ends_with("exposure 1.5\nsun 0\nsky 0\nwater 1\n"),
            "{shown}"
        );
    }
}
