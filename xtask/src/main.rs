//! Developer tooling: asset inspection and test harnesses. Never shipped.
//!
//! M0 subcommand: `bsp-info` (lump table + game lump census).

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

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
    },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::BspInfo { bsp } => bsp_info(&bsp),
        Command::VpkList { dir_vpk, limit } => vpk_list(&dir_vpk, limit),
    }
}

fn bsp_info(_bsp: &PathBuf) -> Result<()> {
    anyhow::bail!("bsp-info not implemented yet (M0)")
}

fn vpk_list(_dir_vpk: &PathBuf, _limit: usize) -> Result<()> {
    anyhow::bail!("vpk-list not implemented yet (M0)")
}
