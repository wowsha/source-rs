//! Content-backed VGUI skin loading.
//!
//! Reads the shipped `ClientScheme.res`, selected `.res` layouts, custom
//! fonts (`halflife2.ttf`, DejaVu fallback) and `materials/vgui`, `hud` and
//! chapter artwork through [`engine_assets::AssetDb`]. When content is absent
//! or an asset is missing the [`VguiSkin`] keeps its original procedural
//! fallback, so every screen still renders deterministically.

use std::path::Path;

use engine_assets::AssetDb;
use engine_ui::vgui::VguiSkin;

/// Resources parsed into the skin for layout reuse / probes.
pub const RES_NAMES: [&str; 5] = [
    "newgamechapterpanel",
    "optionssubvideo",
    "optionssubaudio",
    "newgamedialog",
    "savegamedialog",
];

/// Materials probed/loaded into the skin.
pub const TEXTURE_NAMES: [&str; 10] = [
    "vgui/appchooser/hl2",
    "vgui/appchooser/hl2_widescreen",
    "vgui/screens/vgui_bg",
    "vgui/screens/vgui_button_enabled",
    "vgui/screens/vgui_button_hover",
    "vgui/screens/vgui_button_pushed",
    "vgui/maps/menu_thumb_default",
    "vgui/hud/icon_commentary_small",
    "vgui/hud/icon_check",
    "vgui/hud/autoaim",
];

/// Snapshot of what content loading found (useful for logs and probes).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SkinLoadReport {
    pub content_opened: bool,
    pub scheme_loaded: bool,
    pub resources_loaded: usize,
    pub textures_loaded: usize,
    pub fonts_loaded: usize,
}

impl SkinLoadReport {
    pub fn summary_line(&self) -> String {
        format!(
            "vgui skin: scheme={} resources={} textures={} fonts={}",
            self.scheme_loaded, self.resources_loaded, self.textures_loaded, self.fonts_loaded
        )
    }
}

/// Build a VGUI skin from the content root (if any). Never fails: missing
/// content leaves the procedural fallback theme active.
pub fn load_skin(content: Option<&Path>) -> (VguiSkin, SkinLoadReport) {
    let mut skin = VguiSkin::fallback();
    let mut report = SkinLoadReport::default();
    let Some(root) = content else {
        return (skin, report);
    };
    let Ok(db) = AssetDb::open(root) else {
        return (skin, report);
    };
    report.content_opened = true;

    if let Ok(bytes) = db.read("resource/clientscheme.res") {
        let text = String::from_utf8_lossy(&bytes);
        skin.load_scheme_text(&text);
        report.scheme_loaded = true;
        skin.content_tag = Some("hl2".to_string());
    }

    for name in RES_NAMES {
        let path = format!("resource/{name}.res");
        if let Ok(bytes) = db.read(&path) {
            let text = String::from_utf8_lossy(&bytes);
            skin.load_res_text(name, &text);
            report.resources_loaded += 1;
        }
    }

    // Custom Source fonts and the shipped DejaVu face (used as the closest
    // practical stand-in for the system UI families named in the scheme).
    let font_sources: [(&[&str], &str); 3] = [
        (&["halflife2", "HalfLife2", "hl2"], "resource/halflife2.ttf"),
        (&["hl2crosshairs"], "resource/hl2crosshairs.ttf"),
        (
            &[
                "verdana",
                "tahoma",
                "trebuchet ms",
                "arial",
                "dejavu sans",
                "dejavusans",
                "sans",
            ],
            "resource/linux_fonts/dejavusans.ttf",
        ),
    ];
    for (aliases, path) in font_sources {
        if let Ok(bytes) = db.read(path) {
            skin.register_font(aliases, bytes);
            report.fonts_loaded += 1;
        }
    }
    // Bold DejaVu as an alias for "verdana bold" / "tahoma bold" if present.
    if let Ok(bytes) = db.read("resource/linux_fonts/dejavusans-bold.ttf") {
        skin.register_font(&["verdana bold", "tahoma bold", "trebuchet ms bold"], bytes);
        report.fonts_loaded += 1;
    }

    let mut material_names: Vec<String> = TEXTURE_NAMES.iter().map(|s| s.to_string()).collect();
    for i in 1..=14 {
        material_names.push(format!("vgui/chapters/chapter{i}"));
    }
    material_names.push("vgui/chapters/chapter9a".to_string());
    for name in material_names {
        if let Ok(Some(tex)) = db.texture_data(&name) {
            skin.register_texture(&name, tex.width, tex.height, tex.rgba8);
            report.textures_loaded += 1;
        }
    }
    (skin, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_ui::vgui::HAlign;
    use engine_ui::{Color, DrawList, Rect};

    #[test]
    fn fallback_skin_without_content() {
        let (skin, report) = load_skin(None);
        assert!(!report.content_opened);
        assert!(!report.scheme_loaded);
        assert_eq!(report.resources_loaded, 0);
        assert_eq!(report.textures_loaded, 0);
        assert!(skin.has_texture("ui/panel"));
        assert!(skin.font("Default", 720).is_fallback());
        assert!(report.summary_line().contains("scheme=false"));
    }

    #[test]
    fn hl2_content_skin_probe() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            println!("SKIP: HL2_DIR unset");
            return;
        };
        let (skin, report) = load_skin(Some(Path::new(&root)));
        assert!(report.content_opened, "asset db opens");
        assert!(report.scheme_loaded, "ClientScheme.res parsed");
        assert!(
            report.resources_loaded >= 3,
            "shipped .res files loaded: {}",
            report.resources_loaded
        );
        assert!(skin.res("newgamechapterpanel").is_some());
        assert!(skin.res("optionssubvideo").is_some());
        assert!(skin.res("optionssubaudio").is_some());
        assert!(skin.res("savegamedialog").is_some());
        assert!(
            report.fonts_loaded >= 2,
            "fonts loaded: {}",
            report.fonts_loaded
        );
        assert!(skin.has_font_bytes("halflife2"));
        assert!(
            report.textures_loaded >= 8,
            "vgui/hud/chapter textures loaded: {}",
            report.textures_loaded
        );
        assert!(skin.has_texture("vgui/screens/vgui_bg"));
        assert!(skin.has_texture("vgui/appchooser/hl2"));
        assert!(skin.has_texture("vgui/hud/icon_commentary_small"));
        assert!(skin.has_texture("vgui/chapters/chapter1"));
        assert!(skin.has_texture("vgui/chapters/chapter9a"));
        // Shipped scheme palette wins over the fallback.
        let fg = skin.scheme.color("FgColor").expect("FgColor");
        assert!(fg.r > 0.9 && fg.g > 0.7 && fg.b < 0.1);
        // Custom Source font resolves to the shipped TrueType rasteriser.
        let hud_font = skin.font("HudNumbers", 720);
        assert!(!hud_font.is_fallback(), "HalfLife2 TTF should rasterise");
        // DejaVu alias provides a real TTF for the generic UI font.
        let default_font = skin.font("Default", 720);
        assert!(!default_font.is_fallback(), "DejaVu TTF should rasterise");
        // Title art texture dimensions are sane.
        let art = skin.texture("vgui/appchooser/hl2").unwrap();
        assert!(art.width > 32 && art.height > 16);
        // Render a VGUI panel with content skin and confirm texture references.
        let mut draw = DrawList::new();
        skin.draw_panel(&mut draw, Rect::new(0.0, 0.0, 320.0, 180.0), 1.0);
        skin.draw_button(
            &mut draw,
            Rect::new(20.0, 20.0, 180.0, 30.0),
            720,
            "NEW GAME",
            engine_ui::vgui::ButtonState::Hovered,
            HAlign::Left,
        );
        assert!(draw.vertex_count() > 30);
        assert!(draw.textures.iter().any(|t| t.id != 0));
        assert!(draw.vertex_count() > 0);
        let _ = Color::rgb8(1, 2, 3);
    }
}
