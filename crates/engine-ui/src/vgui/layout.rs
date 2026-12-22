//! Source VGUI `.res` layout parsing and coordinate expression evaluation.
//!
//! Layout expressions support pixel offsets, `%` fractions, `fill` sizing and
//! the Source edge anchors: `c` (parent centre), `r` (parent right/bottom)
//! plus an optional signed offset, e.g. `c-140`, `r8`, `50%`, `fill`.
//! Screen constants scale proportionally from the 480-unit design height.

use std::collections::HashMap;

use asset_kv::{KvObject, KvValue};

use crate::draw::Rect;
use crate::vgui::scheme::strip_conditionals;

/// Resolved scaling context for a viewport.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayoutContext {
    pub width: f32,
    pub height: f32,
    /// Design-unit -> pixel scale (`height / 480`).
    pub scale: f32,
}

impl LayoutContext {
    pub fn new(width: u32, height: u32) -> Self {
        let w = width as f32;
        let h = height as f32;
        let scale = (h / 480.0).max(0.25);
        Self {
            width: w,
            height: h,
            scale,
        }
    }

    pub fn screen_rect(&self) -> Rect {
        Rect::new(0.0, 0.0, self.width, self.height)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Anchor {
    Start,
    Center,
    End,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeValue {
    Pixels(f32),
    Fraction(f32),
    Fill,
}

/// Parsed layout coordinate expression.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EdgeExpr {
    pub anchor: Anchor,
    pub value: EdgeValue,
    pub offset: f32,
}

impl Default for EdgeExpr {
    fn default() -> Self {
        Self {
            anchor: Anchor::Start,
            value: EdgeValue::Pixels(0.0),
            offset: 0.0,
        }
    }
}

/// Parse a coordinate expression (`c-140`, `r10`, `50%`, `fill`, `120`).
pub fn parse_edge_expr(text: &str) -> EdgeExpr {
    let mut s = text.trim();
    if s.is_empty() {
        return EdgeExpr::default();
    }
    let lower = s.to_ascii_lowercase();
    if lower == "fill" || lower == "fill-parent" || lower == "fill_parent" {
        return EdgeExpr {
            anchor: Anchor::Start,
            value: EdgeValue::Fill,
            offset: 0.0,
        };
    }
    let mut anchor = Anchor::Start;
    if let Some(rest) = lower.strip_prefix('c') {
        anchor = Anchor::Center;
        s = &s[1..];
        let _ = rest;
    } else if let Some(rest) = lower.strip_prefix('r') {
        anchor = Anchor::End;
        s = &s[1..];
        let _ = rest;
    }
    let s = s.trim();
    if s.is_empty() {
        return EdgeExpr {
            anchor,
            value: EdgeValue::Pixels(0.0),
            offset: 0.0,
        };
    }
    // Split optional trailing offset: after a `%` or numeric literal, a
    // second `+n` / `-n` term adjusts the result (e.g. `50%+8`, `c-4-8`).
    if let Some(pct_idx) = s.find('%') {
        let number = s[..pct_idx].trim();
        let fraction = number.parse::<f32>().unwrap_or(0.0) / 100.0;
        let rest = s[pct_idx + 1..].trim();
        let offset = parse_offset(rest);
        return EdgeExpr {
            anchor,
            value: EdgeValue::Fraction(fraction),
            offset,
        };
    }
    let (number, rest) = split_signed_number(s);
    let pixels = number.parse::<f32>().unwrap_or(0.0);
    let offset = parse_offset(rest);
    EdgeExpr {
        anchor,
        value: EdgeValue::Pixels(pixels),
        offset,
    }
}

fn split_signed_number(s: &str) -> (&str, &str) {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
        i += 1;
    }
    let mut seen_dot = false;
    while i < bytes.len() {
        match bytes[i] {
            b'0'..=b'9' => i += 1,
            b'.' if !seen_dot => {
                seen_dot = true;
                i += 1;
            }
            _ => break,
        }
    }
    if i == 0 {
        return ("", s);
    }
    (&s[..i], s[i..].trim())
}

fn parse_offset(rest: &str) -> f32 {
    let rest = rest.trim();
    if rest.is_empty() {
        return 0.0;
    }
    // `+n` or `-n` (or a bare number treated as positive).
    let (number, _) = split_signed_number(rest);
    number.parse::<f32>().unwrap_or(0.0)
}

/// Evaluate a coordinate expression against a parent span.
///
/// `is_size` treats the value as a width/height (anchors ignored, `fill`
/// returns the parent size).
pub fn eval_edge(
    expr: EdgeExpr,
    parent_start: f32,
    parent_size: f32,
    scale: f32,
    is_size: bool,
) -> f32 {
    if is_size {
        return match expr.value {
            EdgeValue::Fill => parent_size,
            EdgeValue::Fraction(f) => parent_size * f,
            EdgeValue::Pixels(p) => p * scale,
        };
    }
    let base = match expr.anchor {
        Anchor::Start => parent_start,
        Anchor::Center => parent_start + parent_size * 0.5,
        Anchor::End => parent_start + parent_size,
    };
    match expr.value {
        EdgeValue::Fill => parent_size,
        EdgeValue::Fraction(f) => parent_start + parent_size * f + expr.offset * scale,
        EdgeValue::Pixels(p) => base + p * scale + expr.offset * scale,
    }
}

/// One panel entry parsed from a `.res` file.
#[derive(Debug, Clone, Default)]
pub struct PanelSpec {
    pub name: String,
    pub control_name: String,
    pub field_name: String,
    pub xpos: String,
    pub ypos: String,
    pub wide: String,
    pub tall: String,
    pub visible: bool,
    pub enabled: bool,
    pub zpos: Option<i32>,
    pub fgcolor: Option<String>,
    pub bgcolor: Option<String>,
    pub fillcolor: Option<String>,
    pub border: Option<String>,
    pub font: Option<String>,
    pub label_text: Option<String>,
    pub command: Option<String>,
    pub image: Option<String>,
    pub text_alignment: Option<String>,
    pub wrap: bool,
    pub tab_position: i32,
    pub raw: HashMap<String, String>,
    pub children: Vec<PanelSpec>,
}

impl PanelSpec {
    /// Resolve this panel's absolute rectangle inside `parent`.
    pub fn resolve_rect(&self, parent: Rect, ctx: &LayoutContext) -> Rect {
        let scale = ctx.scale;
        let x = eval_edge(
            parse_edge_expr(&self.xpos),
            parent.x,
            parent.w,
            scale,
            false,
        );
        let y = eval_edge(
            parse_edge_expr(&self.ypos),
            parent.y,
            parent.h,
            scale,
            false,
        );
        let w = eval_edge(parse_edge_expr(&self.wide), parent.x, parent.w, scale, true);
        let h = eval_edge(parse_edge_expr(&self.tall), parent.y, parent.h, scale, true);
        let mut rect = Rect::new(x, y, w.max(0.0), h.max(0.0));
        // Optional `inset` block: `"inset" { "left" "4" "top" "4" ... }`.
        if let Some(inset) = self.raw.get("__inset") {
            let parts: Vec<f32> = inset
                .split(',')
                .map(|p| p.trim().parse::<f32>().unwrap_or(0.0) * scale)
                .collect();
            if parts.len() == 4 {
                let (left, top, right, bottom) = (parts[0], parts[1], parts[2], parts[3]);
                rect = Rect::new(
                    rect.x + left,
                    rect.y + top,
                    (rect.w - left - right).max(0.0),
                    (rect.h - top - bottom).max(0.0),
                );
            }
        }
        rect
    }

    /// Flattened control kind based on `ControlName`.
    pub fn kind_name(&self) -> &str {
        let lower = self.control_name.to_ascii_lowercase();
        if lower.contains("button") && !lower.contains("check") {
            "button"
        } else if lower.contains("check") {
            "checkbox"
        } else if lower.contains("combo") || lower.contains("dropdown") {
            "dropdown"
        } else if lower.contains("slider") {
            "slider"
        } else if lower.contains("textentry") {
            "textentry"
        } else if lower.contains("image") {
            "image"
        } else if lower.contains("progress") {
            "progress"
        } else if lower.contains("list") {
            "list"
        } else if lower.contains("tab") || lower.contains("sheet") || lower.contains("property") {
            "tabs"
        } else if lower.contains("label") || lower.contains("urllabel") {
            "label"
        } else if lower.contains("divider") {
            "divider"
        } else if lower.contains("frame") || lower.contains("dialog") || lower.contains("menu") {
            "frame"
        } else {
            "panel"
        }
    }
}

/// A parsed `.res` document.
#[derive(Debug, Clone, Default)]
pub struct ResDocument {
    pub name: String,
    pub panels: Vec<PanelSpec>,
}

impl ResDocument {
    /// Parse a Source `.res` KeyValues resource.
    pub fn parse(text: &str) -> Self {
        let cleaned = strip_conditionals(text);
        let Ok(doc) = asset_kv::parse(&cleaned) else {
            return Self::default();
        };
        let root = doc.root_object();
        let name = doc.root_name().unwrap_or("Resource").to_string();
        let mut panels = Vec::new();
        for (key, value) in &root.entries {
            if let Some(obj) = value.as_object() {
                if looks_like_panel(obj) {
                    panels.push(parse_panel(key, obj));
                } else {
                    // A nested container (e.g. `Resource/UI/...`) may hold
                    // the controls directly.
                    collect_panels(obj, &mut panels);
                }
            }
        }
        Self { name, panels }
    }

    /// Resolve all panels (depth-first) into absolute viewport rectangles.
    pub fn resolve(&self, root: Rect, ctx: &LayoutContext) -> Vec<ResolvedPanel> {
        let mut out = Vec::new();
        for panel in &self.panels {
            resolve_panel_rec(panel, root, ctx, None, 0, &mut out);
        }
        out
    }

    /// Find the first panel matching `field_name`/`name`/`control_name`.
    pub fn find(&self, name: &str) -> Option<&PanelSpec> {
        fn walk<'a>(panels: &'a [PanelSpec], name: &str) -> Option<&'a PanelSpec> {
            for p in panels {
                if p.field_name.eq_ignore_ascii_case(name)
                    || p.name.eq_ignore_ascii_case(name)
                    || p.control_name.eq_ignore_ascii_case(name)
                {
                    return Some(p);
                }
                if let Some(found) = walk(&p.children, name) {
                    return Some(found);
                }
            }
            None
        }
        walk(&self.panels, name)
    }
}

/// Flattened resolved panel entry.
#[derive(Debug, Clone)]
pub struct ResolvedPanel {
    pub name: String,
    pub control_name: String,
    pub field_name: String,
    pub kind: String,
    pub rect: Rect,
    pub parent: Option<usize>,
    pub depth: usize,
    pub visible: bool,
    pub enabled: bool,
    pub zpos: i32,
    pub label: Option<String>,
    pub image: Option<String>,
    pub command: Option<String>,
    pub font: Option<String>,
    pub fgcolor: Option<String>,
    pub bgcolor: Option<String>,
    pub fillcolor: Option<String>,
    pub text_alignment: String,
}

fn resolve_panel_rec(
    spec: &PanelSpec,
    parent: Rect,
    ctx: &LayoutContext,
    parent_index: Option<usize>,
    depth: usize,
    out: &mut Vec<ResolvedPanel>,
) {
    let rect = spec.resolve_rect(parent, ctx);
    let index = out.len();
    out.push(ResolvedPanel {
        name: spec.name.clone(),
        control_name: spec.control_name.clone(),
        field_name: spec.field_name.clone(),
        kind: spec.kind_name().to_string(),
        rect,
        parent: parent_index,
        depth,
        visible: spec.visible,
        enabled: spec.enabled,
        zpos: spec.zpos.unwrap_or(0),
        label: spec.label_text.clone(),
        image: spec.image.clone(),
        command: spec.command.clone(),
        font: spec.font.clone(),
        fgcolor: spec.fgcolor.clone(),
        bgcolor: spec.bgcolor.clone(),
        fillcolor: spec.fillcolor.clone(),
        text_alignment: spec
            .text_alignment
            .clone()
            .unwrap_or_else(|| "west".to_string()),
    });
    for child in &spec.children {
        resolve_panel_rec(child, rect, ctx, Some(index), depth + 1, out);
    }
}

fn looks_like_panel(obj: &KvObject) -> bool {
    const KEYS: [&str; 9] = [
        "ControlName",
        "fieldName",
        "xpos",
        "ypos",
        "wide",
        "tall",
        "labelText",
        "image",
        "tabPosition",
    ];
    KEYS.iter().any(|key| obj.contains_key(key))
}

fn parse_panel(name: &str, obj: &KvObject) -> PanelSpec {
    let mut spec = PanelSpec {
        name: name.to_string(),
        visible: true,
        enabled: true,
        ..Default::default()
    };
    let mut children = Vec::new();
    for (key, value) in &obj.entries {
        match value {
            KvValue::Object(child_obj) => {
                if key.eq_ignore_ascii_case("controls") {
                    for (child_name, child_val) in &child_obj.entries {
                        if let Some(child) = child_val.as_object() {
                            children.push(parse_panel(child_name, child));
                        }
                    }
                } else if key.eq_ignore_ascii_case("inset") {
                    let num = |k: &str| child_obj.get_f32(k).unwrap_or(0.0).to_string();
                    let encoded = format!(
                        "{},{},{},{}",
                        num("left"),
                        num("top"),
                        num("right"),
                        num("bottom")
                    );
                    spec.raw.insert("__inset".to_string(), encoded);
                } else if looks_like_panel(child_obj) {
                    children.push(parse_panel(key, child_obj));
                }
            }
            KvValue::Str(s) => {
                let lower = key.to_ascii_lowercase();
                spec.raw.insert(lower.clone(), s.clone());
                match lower.as_str() {
                    "controlname" => spec.control_name = s.clone(),
                    "fieldname" => spec.field_name = s.clone(),
                    "xpos" => spec.xpos = s.clone(),
                    "ypos" => spec.ypos = s.clone(),
                    "wide" => spec.wide = s.clone(),
                    "tall" => spec.tall = s.clone(),
                    "visible" => spec.visible = parse_bool_text(s).unwrap_or(true),
                    "enabled" => spec.enabled = parse_bool_text(s).unwrap_or(true),
                    "zpos" => spec.zpos = s.trim().parse::<i32>().ok(),
                    "fgcolor_override" | "fgcolor" => spec.fgcolor = Some(s.clone()),
                    "bgcolor_override" | "bgcolor" => spec.bgcolor = Some(s.clone()),
                    "fillcolor" => spec.fillcolor = Some(s.clone()),
                    "border" => spec.border = Some(s.clone()),
                    "font" => spec.font = Some(s.clone()),
                    "labeltext" => spec.label_text = Some(s.clone()),
                    "command" => spec.command = Some(s.clone()),
                    "image" => spec.image = Some(s.clone()),
                    "textalignment" => spec.text_alignment = Some(s.clone()),
                    "wrap" => spec.wrap = parse_bool_text(s).unwrap_or(false),
                    "tabposition" => spec.tab_position = s.trim().parse::<i32>().unwrap_or(0),
                    _ => {}
                }
            }
            KvValue::Int(v) => {
                let lower = key.to_ascii_lowercase();
                spec.raw.insert(lower.clone(), v.to_string());
                match lower.as_str() {
                    "visible" => spec.visible = *v != 0,
                    "enabled" => spec.enabled = *v != 0,
                    "zpos" => spec.zpos = Some(*v as i32),
                    "tabposition" => spec.tab_position = *v as i32,
                    "xpos" => spec.xpos = v.to_string(),
                    "ypos" => spec.ypos = v.to_string(),
                    "wide" => spec.wide = v.to_string(),
                    "tall" => spec.tall = v.to_string(),
                    _ => {}
                }
            }
            KvValue::Float(f) => {
                let lower = key.to_ascii_lowercase();
                spec.raw.insert(lower.clone(), f.to_string());
            }
        }
    }
    if spec.control_name.is_empty() {
        spec.control_name = "Panel".to_string();
    }
    if spec.field_name.is_empty() {
        spec.field_name = spec.name.clone();
    }
    spec.children = children;
    spec
}

fn parse_bool_text(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn collect_panels(obj: &KvObject, out: &mut Vec<PanelSpec>) {
    for (key, value) in &obj.entries {
        if let Some(child) = value.as_object() {
            if looks_like_panel(child) {
                out.push(parse_panel(key, child));
            } else {
                collect_panels(child, out);
            }
        }
    }
}

/// Map shipped localization tokens used by the stock `.res` files to
/// readable fallback labels (the game's localized string tables are not
/// required for the UI shell).
pub fn localize_label(text: &str) -> String {
    let trimmed = text.trim();
    if !trimmed.starts_with('#') {
        return trimmed.to_string();
    }
    let known = match trimmed {
        "#GameUI_Resolution" => "RESOLUTION",
        "#GameUI_DisplayMode" => "DISPLAY MODE",
        "#GameUI_AspectRatio" => "ASPECT RATIO",
        "#GameUI_HUDAspectRatio" => "HUD ASPECT RATIO",
        "#GameUI_Gamma" => "BRIGHTNESS",
        "#GameUI_AdjustGamma" => "ADJUST BRIGHTNESS",
        "#GameUI_AdvancedEllipsis" => "ADVANCED...",
        "#GameUI_LaunchBenchmarkVideoPanel" => "VIDEO BENCHMARK",
        "#GameUI_ThirdPartyTechCredits" => "THIRD-PARTY CREDITS",
        "#GameUI_Renderer" => "RENDERER",
        "#GameUI_HDR" => "HDR",
        "#GameUI_Low" => "LOW",
        "#GameUI_High" => "HIGH",
        "#GameUI_SndMuteLoseFocus" => "MUTE AUDIO IN BACKGROUND",
        "#GameUI_SaveGame" => "SAVE GAME",
        "#GameUI_Save" => "SAVE",
        "#GameUI_Cancel" => "CANCEL",
        "#GameUI_Next" => "NEXT",
        "#GameUI_Prev" => "BACK",
        "#GameUI_NewGame" => "NEW GAME",
        "#GameUI_StartNewGame" => "START NEW GAME",
        "#GameUI_GameMenu_ResumeGame" => "RESUME GAME",
        "#GameUI_GameMenu_NewGame" => "NEW GAME",
        "#GameUI_GameMenu_LoadGame" => "LOAD GAME",
        "#GameUI_GameMenu_SaveGame" => "SAVE GAME",
        "#GameUI_GameMenu_Options" => "OPTIONS",
        "#GameUI_GameMenu_ReturnToMainMenu" => "MAIN MENU",
        "#GameUI_GameMenu_Quit" => "QUIT",
        "#GameUI_SaveGameHelp" => "SELECT A SAVE SLOT",
        _ => {
            let stripped = trimmed.trim_start_matches('#');
            return stripped
                .strip_prefix("GameUI_")
                .unwrap_or(stripped)
                .to_ascii_uppercase();
        }
    };
    known.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edge_expressions_parse_and_evaluate() {
        let e = parse_edge_expr("c-140");
        assert_eq!(e.anchor, Anchor::Center);
        assert_eq!(e.value, EdgeValue::Pixels(-140.0));
        // 1280x720 -> scale 1.5; parent 0..1280
        assert_eq!(eval_edge(e, 0.0, 1280.0, 1.5, false), 640.0 - 210.0);

        let r = parse_edge_expr("r10");
        assert_eq!(r.anchor, Anchor::End);
        assert_eq!(eval_edge(r, 100.0, 500.0, 2.0, false), 620.0);

        let pct = parse_edge_expr("50%");
        assert_eq!(pct.value, EdgeValue::Fraction(0.5));
        assert_eq!(eval_edge(pct, 100.0, 500.0, 1.0, false), 350.0);
        assert_eq!(eval_edge(pct, 0.0, 400.0, 1.0, true), 200.0);

        let pct_off = parse_edge_expr("50%+8");
        assert!((eval_edge(pct_off, 0.0, 200.0, 2.0, false) - 116.0).abs() < 1e-4);

        let fill = parse_edge_expr("fill");
        assert_eq!(fill.value, EdgeValue::Fill);
        assert_eq!(eval_edge(fill, 30.0, 90.0, 1.0, true), 90.0);
        // `fill` as a position is unusual; it does not panic.
        assert_eq!(eval_edge(fill, 30.0, 90.0, 1.0, false), 90.0);

        let num = parse_edge_expr("120");
        assert_eq!(eval_edge(num, 10.0, 400.0, 1.5, true), 180.0);
        assert_eq!(parse_edge_expr("").value, EdgeValue::Pixels(0.0));
        assert_eq!(parse_edge_expr("c").value, EdgeValue::Pixels(0.0));
    }

    #[test]
    fn res_parser_handles_nested_controls_and_layout() {
        let res = r##"
            "Resource/UI/TestPanel.res"
            {
                "Root"
                {
                    "ControlName" "EditablePanel"
                    "fieldName" "Root"
                    "xpos" "0"
                    "ypos" "0"
                    "wide" "fill"
                    "tall" "fill"
                    "visible" "1"
                    "enabled" "1"
                    "controls"
                    {
                        "Title"
                        {
                            "ControlName" "Label"
                            "fieldName" "Title"
                            "xpos" "c-100"
                            "ypos" "20"
                            "wide" "200"
                            "tall" "24"
                            "labelText" "HELLO"
                            "textAlignment" "center"
                            "font" "UiBold"
                            "fgcolor_override" "255 200 0 255"
                        }
                        "OkButton"
                        {
                            "ControlName" "Button"
                            "fieldName" "OkButton"
                            "xpos" "c-40"
                            "ypos" "r-40"
                            "wide" "80"
                            "tall" "24"
                            "labelText" "#GameUI_Next"
                            "command" "next"
                            "visible" "0"
                            "enabled" "1"
                        }
                    }
                }
            }
        "##;
        let doc = ResDocument::parse(res);
        assert_eq!(doc.panels.len(), 1);
        let root = &doc.panels[0];
        assert_eq!(root.field_name, "Root");
        assert_eq!(root.children.len(), 2);
        assert_eq!(root.children[0].kind_name(), "label");
        assert_eq!(root.children[1].kind_name(), "button");

        let ctx = LayoutContext::new(1280, 720);
        let resolved = doc.resolve(ctx.screen_rect(), &ctx);
        assert_eq!(resolved.len(), 3);
        let root_r = resolved[0].rect;
        assert_eq!(root_r, Rect::new(0.0, 0.0, 1280.0, 720.0));
        let title = resolved[1].rect;
        // 1280x720 scale=1.5: x = 640 - 150 = 490, y=30, w=300, h=36
        assert!((title.x - 490.0).abs() < 1e-3);
        assert!((title.y - 30.0).abs() < 1e-3);
        assert!((title.w - 300.0).abs() < 1e-3);
        assert!((title.h - 36.0).abs() < 1e-3);
        let button = resolved[2].rect;
        // y = 720 - 40*1.5 = 660
        assert!((button.y - 660.0).abs() < 1e-3);
        assert!(!resolved[2].visible, "visible 0 preserved");
        assert_eq!(resolved[2].label.as_deref(), Some("#GameUI_Next"));
        assert_eq!(localize_label("#GameUI_Next"), "NEXT");
        assert_eq!(localize_label("plain"), "plain");
        assert_eq!(localize_label("#GameUI_UnknownThing"), "UNKNOWNTHING");
        assert!(doc.find("Title").is_some());
        assert!(doc.find("Missing").is_none());
    }

    #[test]
    fn inset_and_nested_panel_layout_resolve() {
        let res = r#"
            "R"
            {
                "Frame" { "ControlName" "Frame" "fieldName" "Frame" "xpos" "100" "ypos" "50" "wide" "400" "tall" "300"
                    "controls" {
                        "Inner" { "ControlName" "Panel" "fieldName" "Inner" "xpos" "10" "ypos" "20" "wide" "fill-parent" "tall" "50%" }
                    }
                }
                "InsetPanel" { "ControlName" "Panel" "fieldName" "InsetPanel" "xpos" "0" "ypos" "0" "wide" "100" "tall" "100" "inset" { "left" "5" "top" "4" "right" "5" "bottom" "6" } }
            }
        "#;
        let doc = ResDocument::parse(res);
        let ctx = LayoutContext::new(1280, 720);
        let resolved = doc.resolve(ctx.screen_rect(), &ctx);
        let inner = resolved.iter().find(|p| p.field_name == "Inner").unwrap();
        // Frame at (150,75) size (600,450); Inner at +15,+30 size (600,225)
        assert!((inner.rect.x - 165.0).abs() < 1e-3);
        assert!((inner.rect.y - 105.0).abs() < 1e-3);
        assert!((inner.rect.w - 600.0).abs() < 1e-3);
        assert!((inner.rect.h - 225.0).abs() < 1e-3);
        let inset = resolved
            .iter()
            .find(|p| p.field_name == "InsetPanel")
            .unwrap();
        // x=0+7.5, y=0+6, w=150-15, h=150-15
        assert!((inset.rect.x - 7.5).abs() < 1e-3);
        assert!((inset.rect.y - 6.0).abs() < 1e-3);
        assert!((inset.rect.w - 135.0).abs() < 1e-3);
        assert!((inset.rect.h - 135.0).abs() < 1e-3);
    }

    #[test]
    fn shipped_res_probes_parse_when_content_present() {
        let Some(root) = std::env::var_os("HL2_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(root).join("hl2").join("resource");
        let Ok(chapter) = std::fs::read_to_string(dir.join("newgamechapterpanel.res")) else {
            return;
        };
        let doc = ResDocument::parse(&chapter);
        assert!(doc.find("LevelPic").is_some());
        assert!(doc.find("ChapterLabel").is_some());
        let ctx = LayoutContext::new(1280, 720);
        let resolved = doc.resolve(ctx.screen_rect(), &ctx);
        assert!(resolved.len() >= 5);
        assert!(resolved.iter().any(|p| p.kind == "image"));

        let Ok(video) = std::fs::read_to_string(dir.join("optionssubvideo.res")) else {
            return;
        };
        let video_doc = ResDocument::parse(&video);
        assert!(video_doc.find("Resolution").is_some());
        assert!(video_doc.find("GammaButton").is_some());
        let resolved = video_doc.resolve(ctx.screen_rect(), &ctx);
        assert!(
            resolved
                .iter()
                .any(|p| p.field_name == "Resolution" && p.kind == "dropdown")
        );
        assert!(
            resolved
                .iter()
                .any(|p| p.field_name == "GammaButton" && p.kind == "button")
        );

        let Ok(audio) = std::fs::read_to_string(dir.join("optionssubaudio.res")) else {
            return;
        };
        let audio_doc = ResDocument::parse(&audio);
        let resolved = audio_doc.resolve(ctx.screen_rect(), &ctx);
        assert!(
            resolved
                .iter()
                .any(|p| p.field_name == "SFXSlider" && p.kind == "slider")
        );
        assert!(audio_doc.panels.len() > 6);
    }
}
