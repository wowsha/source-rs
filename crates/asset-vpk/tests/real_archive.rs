//! Integration test against a real Half-Life 2 install, gated on the
//! `HL2_DIR` environment variable. Skips cleanly (passes) when `HL2_DIR`
//! is unset or the archive is absent, so CI without game content stays
//! green. No game bytes are copied into the repo; only counts and a
//! payload-prefix plausibility check are asserted.

use std::env;
use std::path::Path;

use asset_vpk::VpkArchive;

#[test]
fn real_platform_misc_archive() {
    let Some(hl2_dir) = env::var_os("HL2_DIR") else {
        eprintln!("skipping real-archive test: HL2_DIR is not set");
        return;
    };
    let dir_vpk = Path::new(&hl2_dir)
        .join("platform")
        .join("platform_misc_dir.vpk");
    if !dir_vpk.exists() {
        eprintln!(
            "skipping real-archive test: {} does not exist",
            dir_vpk.display()
        );
        return;
    }

    let archive = VpkArchive::open(&dir_vpk).expect("open platform_misc_dir.vpk");
    let count = archive.entries.len();
    assert!(count > 0, "platform_misc should contain entries");
    eprintln!(
        "platform_misc_dir.vpk: version {}, {count} entries",
        archive.version
    );

    // Known shipped sample: fontconfig/fonts.conf is stored as XML text.
    let entry = archive
        .find("fontconfig/fonts.conf")
        .expect("fontconfig/fonts.conf entry present");
    eprintln!(
        "sample entry: {} (crc {:#010x}, {} bytes)",
        entry.path,
        entry.crc,
        entry.byte_len()
    );
    let data = archive.read(entry).expect("read fontconfig/fonts.conf");
    assert!(!data.is_empty(), "sample payload must not be empty");
    assert_eq!(data.len() as u64, entry.byte_len());
    assert!(
        data.starts_with(b"<?xml"),
        "fonts.conf payload should start with an XML prolog, got {:?}",
        &data[..data.len().min(16)]
    );

    // read_path agrees with read(entry).
    let via_path = archive
        .read_path("FontConfig\\Fonts.Conf")
        .expect("read via normalized path");
    assert_eq!(via_path, data);

    // Second real archive, multi-chunk set: hl2_textures. The first .vtf
    // entry's payload must start with the VTF signature.
    let textures_dir = Path::new(&hl2_dir).join("hl2").join("hl2_textures_dir.vpk");
    if textures_dir.exists() {
        let textures = VpkArchive::open(&textures_dir).expect("open hl2_textures_dir.vpk");
        assert!(!textures.entries.is_empty());
        eprintln!(
            "hl2_textures_dir.vpk: version {}, {} entries",
            textures.version,
            textures.entries.len()
        );
        let vtf = textures
            .entries()
            .find(|entry| entry.path.ends_with(".vtf"))
            .expect("a .vtf entry");
        let vtf_bytes = textures.read(vtf).expect("read sample .vtf");
        assert!(
            vtf_bytes.starts_with(b"VTF\0"),
            "sample .vtf {} should start with the VTF signature, got {:?}",
            vtf.path,
            &vtf_bytes[..vtf_bytes.len().min(8)]
        );
    }

    // Third real archive: hl2_pak holds the shipped install's one
    // embedded (0x7FFF) chunk, the zero-length stats.txt; reading it must
    // succeed with empty content and no chunk file access.
    let pak_dir = Path::new(&hl2_dir).join("hl2").join("hl2_pak_dir.vpk");
    if pak_dir.exists() {
        let pak = VpkArchive::open(&pak_dir).expect("open hl2_pak_dir.vpk");
        eprintln!(
            "hl2_pak_dir.vpk: version {}, {} entries",
            pak.version,
            pak.entries.len()
        );
        let stats = pak.read_path("stats.txt").expect("read embedded stats.txt");
        assert!(stats.is_empty(), "shipped stats.txt entry is zero-length");
    }
}
