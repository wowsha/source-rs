//! Developer helper: print header facts for a VTF inside a mounted content root.
//!
//! Usage:
//!   HL2_DIR=... cargo run -p asset-vtf --example vtf_info -- materials/skybox/sky_day02_02rt.vtf

use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arg = std::env::args()
        .nth(1)
        .expect("usage: vtf_info <materials/...vtf>");
    let root = std::env::var("HL2_DIR").expect("HL2_DIR");
    let root = PathBuf::from(root);
    let mut found = None;
    for dir in ["hl2", "platform", "episodic", "ep2", "lostcoast"] {
        let base = root.join(dir);
        let Ok(entries) = std::fs::read_dir(&base) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !name.ends_with("_dir.vpk") {
                continue;
            }
            let Ok(vpk) = asset_vpk::VpkArchive::open(entry.path()) else {
                continue;
            };
            if let Ok(bytes) = vpk.read_path(&arg) {
                found = Some(bytes);
                break;
            }
        }
        if found.is_some() {
            break;
        }
    }
    let bytes = found.expect("vtf not found in mounted packs");
    let img = asset_vtf::decode(&bytes)?;
    println!(
        "{}: {}x{}, format {:?}, mips {}, frames {}, cubemap {}",
        arg, img.width, img.height, img.format, img.mip_count, img.frame_count, img.is_cubemap
    );
    if let Some(out) = std::env::args().nth(2) {
        let mip = &img.mips[0];
        let (w, h) = (mip.width, mip.height);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        match &mip.data {
            asset_vtf::MipData::Rgba8(bytes) => rgba.extend_from_slice(bytes),
            asset_vtf::MipData::Rgba32F(vals) => {
                for c in vals.chunks_exact(4) {
                    for v in c {
                        rgba.push((v.clamp(0.0, 1.0) * 255.0).round() as u8);
                    }
                }
            }
        }
        // PPM P6 (RGB only).
        let mut ppm = format!("P6\n{} {}\n255\n", w, h).into_bytes();
        for px in rgba.chunks_exact(4) {
            ppm.extend_from_slice(&px[..3]);
        }
        std::fs::write(&out, ppm)?;
        println!("wrote {out}");
    }
    Ok(())
}
