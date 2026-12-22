//! Source VGUI `.res` / scheme conditionals, colour and font resolution.
//!
//! Source KeyValues files embed platform conditionals such as
//! `"tall" "16" [$WIN32]` or `"1" [$X360] { ... }`. This module strips or
//! keeps those entries for a target profile before handing the text to the
//! shared `asset-kv` parser, then exposes a scheme model (colours, base
//! settings, font families/variants resolved against screen height).

use std::collections::HashMap;

use asset_kv::{KvObject, KvValue};

use crate::draw::Color;

/// Platform profile used when evaluating `[...]` conditionals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Win32,
    Linux,
}

impl Platform {
    fn cond(self, token: &str) -> bool {
        let token = token.trim();
        let (negate, name) = if let Some(rest) = token.strip_prefix('!') {
            (true, rest)
        } else {
            (false, token)
        };
        let name = name.trim();
        let raw = match self {
            Platform::Win32 => matches!(name, "$WIN32" | "$WINDOWS"),
            Platform::Linux => matches!(name, "$LINUX" | "$POSIX"),
        };
        raw != negate
    }

    fn eval(self, expr: &str) -> bool {
        let tokens: Vec<&str> = expr.split_whitespace().collect();
        if tokens.is_empty() {
            return true;
        }
        tokens.iter().all(|t| self.cond(t))
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Quoted(String),
    Word(String),
    Open,
    Close,
    Cond(bool),
}

fn tokenize(input: &str) -> Vec<Token> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if b == b'{' {
            out.push(Token::Open);
            i += 1;
            continue;
        }
        if b == b'}' {
            out.push(Token::Close);
            i += 1;
            continue;
        }
        if b == b'[' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != b']' {
                end += 1;
            }
            let expr = String::from_utf8_lossy(&bytes[start..end]);
            out.push(Token::Cond(Platform::Win32.eval(&expr)));
            i = (end + 1).min(bytes.len());
            continue;
        }
        if b == b'"' {
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push(Token::Quoted(
                String::from_utf8_lossy(&bytes[start..i]).into_owned(),
            ));
            continue;
        }
        let start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && !matches!(bytes[i], b'{' | b'}' | b'[' | b'"')
        {
            i += 1;
        }
        if i == start {
            i += 1;
            continue;
        }
        out.push(Token::Word(
            String::from_utf8_lossy(&bytes[start..i]).into_owned(),
        ));
    }
    out
}

fn token_text(tok: &Token) -> &str {
    match tok {
        Token::Quoted(s) | Token::Word(s) => s,
        Token::Open => "{",
        Token::Close => "}",
        Token::Cond(_) => "",
    }
}

/// Evaluate Source `[...]` platform conditionals and emit KeyValues text
/// containing only active entries.
pub fn strip_conditionals(text: &str) -> String {
    let tokens = tokenize(text);
    let mut out = String::new();
    let mut i = 0usize;
    process_block(&tokens, &mut i, &mut out, true, false);
    out
}

fn process_block(
    tokens: &[Token],
    i: &mut usize,
    out: &mut String,
    active: bool,
    stop_at_close: bool,
) {
    while *i < tokens.len() {
        if matches!(tokens[*i], Token::Close) {
            *i += 1;
            if stop_at_close {
                return;
            }
            continue;
        }
        if matches!(tokens[*i], Token::Open) {
            // Anonymous block: recurse without a key.
            *i += 1;
            process_block(tokens, i, out, active, true);
            continue;
        }
        if matches!(tokens[*i], Token::Cond(_)) {
            *i += 1;
            continue;
        }
        // Key token.
        let key = token_text(&tokens[*i]).to_string();
        *i += 1;
        // Optional condition(s) before value/block.
        let mut cond = true;
        while *i < tokens.len() {
            if let Token::Cond(c) = tokens[*i] {
                cond &= c;
                *i += 1;
            } else {
                break;
            }
        }
        if *i >= tokens.len() {
            break;
        }
        let keep = active && cond;
        if matches!(tokens[*i], Token::Open) {
            *i += 1;
            let mut inner = String::new();
            process_block(tokens, i, &mut inner, keep, true);
            if keep {
                out.push_str(&key);
                out.push_str("\n{\n");
                out.push_str(&inner);
                out.push_str("}\n");
            }
        } else {
            let value = token_text(&tokens[*i]).to_string();
            *i += 1;
            // Optional condition(s) after value.
            while *i < tokens.len() {
                if let Token::Cond(c) = tokens[*i] {
                    cond &= c;
                    *i += 1;
                } else {
                    break;
                }
            }
            let keep = active && cond;
            if keep {
                out.push_str(&key);
                out.push(' ');
                out.push_str(&value);
                out.push('\n');
            }
        }
    }
}

/// A font variant declared in a scheme.
#[derive(Debug, Clone, PartialEq)]
pub struct FontVariant {
    pub family: String,
    pub tall: f32,
    pub weight: u32,
    pub yres: Option<(i32, i32)>,
    pub additive: bool,
    pub italic: bool,
    pub custom: bool,
    pub bitmap: bool,
    pub outline: bool,
    pub min_range: u32,
    pub max_range: u32,
}

/// Resolved font description for a given viewport height.
#[derive(Debug, Clone, PartialEq)]
pub struct FontSpec {
    pub family: String,
    pub tall: f32,
    pub weight: u32,
    pub additive: bool,
    pub italic: bool,
    pub custom: bool,
    pub bitmap: bool,
    pub outline: bool,
}

impl FontSpec {
    pub fn new(family: &str, tall: f32) -> Self {
        Self {
            family: family.to_string(),
            tall,
            weight: 700,
            additive: false,
            italic: false,
            custom: false,
            bitmap: false,
            outline: false,
        }
    }
}

/// Parsed VGUI scheme (colours, base settings, fonts).
#[derive(Debug, Clone, Default)]
pub struct Scheme {
    colors: HashMap<String, String>,
    settings: HashMap<String, String>,
    fonts: HashMap<String, Vec<FontVariant>>,
}

impl Scheme {
    /// Original fallback theme matching the generic HL2-style VGUI palette;
    /// used when shipped content/scheme is absent.
    pub fn fallback() -> Self {
        let mut scheme = Self::default();
        let colors = [
            ("White", "255 255 255 255"),
            ("OffWhite", "225 225 225 255"),
            ("DullWhite", "150 150 150 255"),
            ("Orange", "255 155 0 255"),
            ("Yellow", "255 208 64 255"),
            ("TransparentBlack", "0 0 0 140"),
            ("Dark", "12 14 18 235"),
            ("Black", "0 0 0 255"),
            ("Blank", "0 0 0 0"),
        ];
        for (k, v) in colors {
            scheme.colors.insert(k.to_ascii_lowercase(), v.to_string());
        }
        let settings = [
            ("FgColor", "255 220 0 100"),
            ("BgColor", "0 0 0 76"),
            ("BrightFg", "255 220 0 255"),
            ("Yellowish", "255 160 0 255"),
            ("Normal", "255 208 64 255"),
            ("Caution", "255 48 0 255"),
            ("DamagedBg", "180 0 0 200"),
            ("DamagedFg", "180 0 0 230"),
            ("BrightDamagedFg", "255 0 0 255"),
            ("Button.TextColor", "OffWhite"),
            ("Button.ArmedTextColor", "White"),
            ("Button.DepressedTextColor", "Orange"),
            ("Button.DisabledTextColor", "DullWhite"),
            ("Button.ArmedBgColor", "255 155 0 46"),
            ("Button.BgColor", "0 0 0 0"),
            ("Button.FocusBorderColor", "Orange"),
            ("Label.TextColor", "OffWhite"),
            ("Label.TextDullColor", "DullWhite"),
            ("Label.TextBrightColor", "White"),
            ("Label.SelectedTextColor", "Orange"),
            ("CheckButton.TextColor", "OffWhite"),
            ("CheckButton.SelectedTextColor", "White"),
            ("CheckButton.Check", "Orange"),
            ("ComboBoxButton.ArrowColor", "OffWhite"),
            ("ComboBoxButton.ArmedArrowColor", "Orange"),
            ("ComboBoxButton.BgColor", "20 22 26 200"),
            ("Frame.BgColor", "18 20 24 235"),
            ("Frame.OutOfFocusBgColor", "18 20 24 180"),
            ("Frame.TitleBar.BgColor", "32 34 40 235"),
            ("Frame.TitleBar.TextColor", "White"),
            ("FrameTitleBar.TextColor", "White"),
            ("CheckButton.BgColor", "14 16 20 200"),
            ("CheckButton.Border1", "20 20 20 200"),
            ("CheckButton.Border2", "200 200 200 196"),
            ("Slider.BarColor", "40 42 48 220"),
            ("Slider.FillColor", "255 155 0 230"),
            ("Slider.KnobColor", "OffWhite"),
            ("ListPanel.BgColor", "16 18 22 210"),
            ("ListPanel.SelectedBgColor", "255 155 0 60"),
            ("ListPanel.SelectedTextColor", "Orange"),
            ("Main.Title1.X", "76"),
            ("Main.Title1.Y", "145"),
            ("Main.Title1.Color", "255 255 255 255"),
            ("Main.Title2.X", "291"),
            ("Main.Title2.Y", "207"),
            ("Main.Title2.Color", "255 255 255 200"),
            ("Main.Menu.X", "76"),
            ("Main.Menu.Y", "240"),
            ("Main.BottomBorder", "32"),
        ];
        for (k, v) in settings {
            scheme
                .settings
                .insert(k.to_ascii_lowercase(), v.to_string());
        }
        let families: [(&str, &str, f32, u32, bool); 8] = [
            ("Default", "Verdana", 15.0, 600, false),
            ("DefaultSmall", "Verdana", 13.0, 500, false),
            ("DefaultBold", "Verdana", 17.0, 800, false),
            ("UiBold", "Verdana", 15.0, 800, false),
            ("Title", "Verdana", 34.0, 900, false),
            ("HudNumbers", "HalfLife2", 28.0, 700, true),
            ("HudHintTextLarge", "Verdana", 17.0, 800, false),
            ("HudHintTextSmall", "Verdana", 13.0, 500, false),
        ];
        for (name, family, tall, weight, custom) in families {
            scheme.fonts.insert(
                name.to_ascii_lowercase(),
                vec![FontVariant {
                    family: family.to_string(),
                    tall,
                    weight,
                    yres: None,
                    additive: name.starts_with("Hud") || name == "Title",
                    italic: false,
                    custom,
                    bitmap: false,
                    outline: false,
                    min_range: 0,
                    max_range: 0x024f,
                }],
            );
        }
        scheme
    }

    /// Parse a scheme resource (`ClientScheme.res` or a synthetic scheme).
    pub fn parse(text: &str) -> Self {
        let cleaned = strip_conditionals(text);
        let Ok(doc) = asset_kv::parse(&cleaned) else {
            return Self::default();
        };
        let root = doc.root_object();
        let scheme_obj = root
            .get_object("Scheme")
            .or_else(|| {
                root.entries
                    .iter()
                    .find_map(|(_, v)| v.as_object().filter(|o| o.contains_key("Fonts")))
            })
            .unwrap_or(root);
        let mut scheme = Self::default();
        if let Some(colors) = scheme_obj.get_object("Colors") {
            for (key, value) in &colors.entries {
                if let Some(text) = scalar_text(value) {
                    scheme.colors.insert(key.to_ascii_lowercase(), text);
                }
            }
        }
        if let Some(settings) = scheme_obj.get_object("BaseSettings") {
            for (key, value) in &settings.entries {
                if let Some(text) = scalar_text(value) {
                    scheme.settings.insert(key.to_ascii_lowercase(), text);
                }
            }
        }
        if let Some(fonts) = scheme_obj.get_object("Fonts") {
            for (font_name, value) in &fonts.entries {
                let Some(font_obj) = value.as_object() else {
                    continue;
                };
                let mut variants = Vec::new();
                for (_, variant_value) in &font_obj.entries {
                    let Some(obj) = variant_value.as_object() else {
                        continue;
                    };
                    if let Some(variant) = parse_font_variant(obj) {
                        variants.push(variant);
                    }
                }
                if !variants.is_empty() {
                    scheme
                        .fonts
                        .insert(font_name.to_ascii_lowercase(), variants);
                }
            }
        }
        scheme
    }

    /// Merge another scheme on top of this one (used for base/override files).
    pub fn merge(&mut self, other: &Scheme) {
        for (k, v) in &other.colors {
            self.colors.insert(k.clone(), v.clone());
        }
        for (k, v) in &other.settings {
            self.settings.insert(k.clone(), v.clone());
        }
        for (k, v) in &other.fonts {
            self.fonts.insert(k.clone(), v.clone());
        }
    }

    pub fn has_color(&self, name: &str) -> bool {
        self.color(name).is_some()
    }

    /// Resolve a named colour (`Colors` entry, `BaseSettings` entry, or a
    /// literal `"r g b a"` string). References are followed up to 8 hops.
    pub fn color(&self, name: &str) -> Option<Color> {
        let mut current = name.trim().to_ascii_lowercase();
        for _ in 0..8 {
            let raw = self
                .colors
                .get(&current)
                .or_else(|| self.settings.get(&current))?;
            if let Some(color) = parse_color_text(raw) {
                return Some(color);
            }
            current = raw.trim().to_ascii_lowercase();
        }
        None
    }

    /// Resolve a colour with a fallback.
    pub fn color_or(&self, name: &str, fallback: Color) -> Color {
        self.color(name).unwrap_or(fallback)
    }

    /// Raw base setting string (case-insensitive).
    pub fn setting(&self, name: &str) -> Option<&str> {
        self.settings
            .get(&name.trim().to_ascii_lowercase())
            .map(String::as_str)
    }

    /// Numeric base setting with fallback.
    pub fn setting_f32(&self, name: &str, fallback: f32) -> f32 {
        self.setting(name)
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(fallback)
    }

    pub fn font_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self
            .fonts
            .values()
            .flat_map(|variants| variants.first().map(|v| v.family.as_str()))
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    pub fn has_font(&self, name: &str) -> bool {
        self.fonts.contains_key(&name.trim().to_ascii_lowercase())
    }

    /// Resolve `name` for a viewport of `screen_height` pixels, choosing the
    /// variant whose `yres` range contains the height (or the closest one).
    pub fn resolve_font(&self, name: &str, screen_height: u32) -> FontSpec {
        let key = name.trim().to_ascii_lowercase();
        if let Some(variants) = self.fonts.get(&key).or_else(|| self.fonts.get("default")) {
            let height = screen_height as i32;
            let matching: Vec<&FontVariant> = variants
                .iter()
                .filter(|v| v.yres.is_some_and(|(lo, hi)| height >= lo && height <= hi))
                .collect();
            let chosen = matching
                .iter()
                .copied()
                .find(|v| !v.additive)
                .or_else(|| matching.first().copied())
                .or_else(|| {
                    // No exact range: pick the variant with the highest upper
                    // bound <= height, else the one with the largest range.
                    variants
                        .iter()
                        .filter(|v| v.yres.is_some())
                        .max_by_key(|v| {
                            let (lo, hi) = v.yres.unwrap_or((0, 0));
                            let fits = i32::from(hi <= height);
                            fits * 1_000_000 + fits * hi + lo
                        })
                })
                .or_else(|| variants.first());
            if let Some(v) = chosen {
                return FontSpec {
                    family: v.family.clone(),
                    tall: if v.tall > 0.0 { v.tall } else { 14.0 },
                    weight: v.weight,
                    additive: v.additive,
                    italic: v.italic,
                    custom: v.custom,
                    bitmap: v.bitmap,
                    outline: v.outline,
                };
            }
        }
        let tall = (screen_height as f32 / 46.0).clamp(11.0, 30.0);
        FontSpec::new("Verdana", tall)
    }
}

fn parse_font_variant(obj: &KvObject) -> Option<FontVariant> {
    let family = obj.get_str("name").unwrap_or("Verdana").trim().to_string();
    let tall = obj
        .get_f32("tall")
        .or_else(|| obj.get_f32("tall_hidef"))
        .unwrap_or(14.0);
    let weight = obj.get_i64("weight").unwrap_or(500).clamp(0, 1000) as u32;
    let yres = obj.get_str("yres").and_then(parse_range_i32);
    let (min_range, max_range) = obj
        .get_str("range")
        .and_then(parse_hex_range)
        .unwrap_or((0, 0x024f));
    let flag = |key: &str| obj.get_bool(key).unwrap_or(false);
    Some(FontVariant {
        family,
        tall,
        weight,
        yres,
        additive: flag("additive"),
        italic: flag("italic"),
        custom: flag("custom"),
        bitmap: flag("bitmap"),
        outline: flag("outline"),
        min_range,
        max_range,
    })
}

fn parse_range_i32(text: &str) -> Option<(i32, i32)> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let lo = parts[0].parse::<i32>().ok()?;
    let hi = parts[1].parse::<i32>().ok()?;
    Some((lo.min(hi), lo.max(hi)))
}

fn parse_hex_range(text: &str) -> Option<(u32, u32)> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() < 2 {
        return None;
    }
    let parse = |s: &str| -> Option<u32> {
        let s = s.trim();
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u32::from_str_radix(hex, 16).ok()
        } else {
            s.parse::<u32>().ok()
        }
    };
    let lo = parse(parts[0])?;
    let hi = parse(parts[1])?;
    Some((lo.min(hi), lo.max(hi)))
}

fn scalar_text(value: &KvValue) -> Option<String> {
    match value {
        KvValue::Str(s) => Some(s.clone()),
        KvValue::Int(i) => Some(i.to_string()),
        KvValue::Float(f) => Some(f.to_string()),
        KvValue::Object(_) => None,
    }
}

/// Parse a `"r g b a"` colour string (3 components get alpha 255).
pub fn parse_color_text(text: &str) -> Option<Color> {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() != 3 && parts.len() != 4 {
        return None;
    }
    let mut vals = [0u8; 4];
    for (i, part) in parts.iter().enumerate() {
        let v = part.parse::<f32>().ok()?;
        if !v.is_finite() {
            return None;
        }
        vals[i] = v.clamp(0.0, 255.0).round() as u8;
    }
    if parts.len() == 3 {
        vals[3] = 255;
    }
    Some(Color::rgba8(vals[0], vals[1], vals[2], vals[3]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditionals_keep_win32_and_drop_console_deck_entries() {
        let text = r#"
            "Scheme"
            {
            "Fonts"
            {
            "Font"
            {
                "1" [$X360]
                {
                    "name" "Console"
                    "tall" "40"
                }
                "1" [$WIN32]
                {
                    "name" "Verdana"
                    "tall" "16" [$DECK]
                    "tall" "9"
                    "weight" "700"
                    "yres" "1 599"
                }
                "2"
                {
                    "name" "Verdana"
                    "tall" "12" [!$LINUX]
                    "weight" "700"
                    "yres" "600 767"
                }
                "3"
                {
                    "name" "Verdana"
                    "tall" "20" [$LINUX]
                    "tall" "14" [!$LINUX]
                    "weight" "900"
                    "yres" "768 1023"
                }
            }
            }
            }
        "#;
        let scheme = Scheme::parse(text);
        let spec_480 = scheme.resolve_font("Font", 480);
        assert_eq!(spec_480.tall, 9.0);
        let spec_720 = scheme.resolve_font("Font", 720);
        assert_eq!(spec_720.tall, 12.0);
        assert_eq!(spec_720.weight, 700);
        let spec_900 = scheme.resolve_font("Font", 900);
        assert_eq!(spec_900.tall, 14.0);
        assert_eq!(spec_900.weight, 900);
        // Missing fonts fall back to a sane default.
        let missing = scheme.resolve_font("NoSuchFont", 720);
        assert!(missing.tall > 8.0);
    }

    #[test]
    fn colors_settings_and_references_resolve() {
        let text = r#"
            "Scheme"
            {
                Colors
                {
                    "White" "255 255 255 255"
                    "Orange" "255 155 0 255"
                    "Blank" "0 0 0 0"
                }
                BaseSettings
                {
                    "FgColor" "255 220 0 100"
                    "Button.TextColor" "White"
                    "Button.ArmedTextColor" "Orange"
                    "Main.Menu.X" "76"
                    "Frame.BgColor" "160 160 160 128" [$WIN32]
                    "Frame.BgColor" "80 80 80 192" [$X360]
                }
                Fonts
                {
                    "Default"
                    {
                        "1" { "name" "Verdana" "tall" "12" "weight" "700" "yres" "1 599" }
                        "2" { "name" "Verdana" "tall" "16" "weight" "700" "yres" "600 767" }
                        "3" { "name" "Verdana" "tall" "19" "weight" "900" "yres" "768 1023" }
                    }
                }
            }
        "#;
        let scheme = Scheme::parse(text);
        assert_eq!(scheme.color("White"), Some(Color::rgb8(255, 255, 255)));
        assert_eq!(
            scheme.color("Button.TextColor"),
            Some(Color::rgb8(255, 255, 255))
        );
        assert_eq!(
            scheme.color("Button.ArmedTextColor"),
            Some(Color::rgb8(255, 155, 0))
        );
        assert_eq!(
            scheme.color("FgColor"),
            Some(Color::rgba8(255, 220, 0, 100))
        );
        assert_eq!(
            scheme.color("Frame.BgColor"),
            Some(Color::rgba8(160, 160, 160, 128))
        );
        assert_eq!(scheme.color("nope"), None);
        assert_eq!(
            scheme.color_or("nope", Color::rgb8(1, 2, 3)),
            Color::rgb8(1, 2, 3)
        );
        assert_eq!(scheme.setting_f32("Main.Menu.X", 0.0), 76.0);
        assert_eq!(scheme.resolve_font("default", 720).tall, 16.0);
        assert_eq!(scheme.resolve_font("Default", 900).tall, 19.0);
        assert!(scheme.has_font("Default"));
    }

    #[test]
    fn fallback_scheme_has_core_theme_entries() {
        let scheme = Scheme::fallback();
        assert!(scheme.color("FgColor").is_some());
        assert!(scheme.color("Button.ArmedTextColor").is_some());
        assert!(scheme.color("Normal").is_some());
        assert!(scheme.setting_f32("Main.Menu.Y", 0.0) > 0.0);
        assert!(scheme.resolve_font("Default", 720).tall >= 12.0);
        assert!(scheme.resolve_font("HudNumbers", 720).tall >= 20.0);
        assert_eq!(parse_color_text("1 2 3"), Some(Color::rgb8(1, 2, 3)));
        assert_eq!(parse_color_text("bad"), None);
    }

    #[test]
    fn shipped_clientscheme_probe() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let path = std::path::PathBuf::from(root)
            .join("hl2")
            .join("resource")
            .join("clientscheme.res");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return;
        };
        let scheme = Scheme::parse(&text);
        // HL2 ClientScheme defines the yellow HUD/UI palette and fonts.
        let fg = scheme.color("FgColor").expect("FgColor parsed");
        assert!(fg.r > 0.9 && fg.g > 0.7 && fg.b < 0.1, "{fg:?}");
        let normal = scheme.color("Normal").expect("Normal color");
        assert!(normal.r > 0.9 && normal.g > 0.7);
        assert_eq!(scheme.setting_f32("Main.Menu.X", 0.0), 76.0);
        assert_eq!(scheme.setting_f32("Main.Menu.Y", 0.0), 240.0);
        let default_720 = scheme.resolve_font("Default", 720);
        assert!(default_720.tall >= 8.0 && default_720.tall <= 24.0);
        let hud = scheme.resolve_font("HudNumbers", 720);
        assert!(hud.tall >= 20.0);
        assert!(hud.additive);
        for name in [
            "DefaultSmall",
            "HudHintTextLarge",
            "Crosshairs",
            "HudNumbersGlow",
        ] {
            assert!(scheme.has_font(name), "missing font {name}");
        }
    }
}
