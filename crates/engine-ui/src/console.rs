//! Developer console: log buffer, line editor, history, tab completion,
//! command metadata registry and CPU tests. The app owns command execution
//! and feeds app log lines into [`Console::push_log`].

use std::collections::VecDeque;
use std::sync::OnceLock;

use crate::draw::{Color, DrawList, Rect};
use crate::ui_scale;
use crate::vgui::VguiSkin;

/// Maximum number of log lines retained (oldest dropped first).
pub const MAX_LOG_LINES: usize = 1000;
/// Maximum number of submitted history entries retained.
pub const MAX_HISTORY: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogKind {
    /// Diagnostic / app log line.
    Info,
    /// Command output.
    Output,
    /// Error feedback.
    Error,
    /// Submitted command echo.
    Command,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogLine {
    pub kind: LogKind,
    pub text: String,
}

/// Keys the console line editor consumes (mapped from winit in the app).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsoleKey {
    Char(char),
    Backspace,
    Delete,
    Left,
    Right,
    Home,
    End,
    Up,
    Down,
    Tab,
    Enter,
    Escape,
    PageUp,
    PageDown,
}

/// Result of feeding one key to the console.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsoleEvent {
    /// Key consumed with no side effect for the host.
    None,
    /// The user submitted a non-empty command line.
    Submit(String),
    /// The console was closed (Esc).
    Closed,
}

/// Metadata for one console command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandSpec {
    pub name: &'static str,
    pub usage: &'static str,
    pub description: &'static str,
}

/// Registry of console command names/usage/descriptions used by `help` and
/// Tab completion.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CommandRegistry {
    specs: Vec<CommandSpec>,
}

impl CommandRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Registry pre-populated with the source-rs built-in command set.
    pub fn with_builtin_commands() -> Self {
        let mut registry = Self::new();
        for (name, usage, description) in [
            (
                "help",
                "help [command]",
                "list commands or show one command's usage",
            ),
            ("clear", "clear", "clear the console log"),
            ("echo", "echo <text>", "print text to the console"),
            ("quit", "quit", "quit the game"),
            ("map", "map <name>", "load a map by name"),
            (
                "status",
                "status",
                "show map, camera, renderer and cvar status",
            ),
            ("pos", "pos", "print current camera position and angles"),
            (
                "fps",
                "fps [0|1]",
                "show measured fps; 0|1 toggles the fps counter",
            ),
            (
                "noclip",
                "noclip [0|1]",
                "toggle free-fly (no collision) camera mode",
            ),
            ("fly", "fly [0|1]", "alias for noclip"),
            (
                "god",
                "god [0|1]",
                "toggle the god-mode flag (readable by gameplay)",
            ),
            (
                "particles",
                "particles [0|1]",
                "query or toggle particle systems",
            ),
            ("sprites", "sprites [0|1]", "query or toggle sprite cards"),
            (
                "exposure",
                "exposure <factor|map>",
                "set tonemap exposure override ('map' restores the map default)",
            ),
            (
                "lightmap_scale",
                "lightmap_scale <factor>",
                "set lightmap overbright scale",
            ),
            (
                "lighting_mode",
                "lighting_mode <0|1|2>",
                "lightmap colour curve: linear|gamma|gamma-lm",
            ),
            (
                "volume",
                "volume <0..1>",
                "set master audio output gain (0..1)",
            ),
            ("snd_mute", "snd_mute [0|1]", "query or toggle audio mute"),
            (
                "snd_restart",
                "snd_restart",
                "restart the audio device and flush active voices",
            ),
            (
                "play",
                "play <soundscript|wave>",
                "play a sound once through the audio system",
            ),
            (
                "voice",
                "voice <name>",
                "play a voice line (e.g. GMan_Exit01, GMan_02)",
            ),
            ("gman", "gman", "play the next shipped G-Man voice line"),
        ] {
            registry.register(name, usage, description);
        }
        registry
    }

    /// Register a command (ignored if the name is already present).
    pub fn register(&mut self, name: &'static str, usage: &'static str, description: &'static str) {
        if self.get(name).is_none() {
            self.specs.push(CommandSpec {
                name,
                usage,
                description,
            });
        }
    }

    pub fn specs(&self) -> &[CommandSpec] {
        &self.specs
    }

    /// Case-insensitive lookup by command name.
    pub fn get(&self, name: &str) -> Option<&CommandSpec> {
        let needle = name.to_ascii_lowercase();
        self.specs.iter().find(|s| s.name == needle)
    }

    /// Sorted command names starting with `prefix` (case-insensitive).
    pub fn complete(&self, prefix: &str) -> Vec<String> {
        let needle = prefix.to_ascii_lowercase();
        let mut matches: Vec<String> = self
            .specs
            .iter()
            .filter(|s| s.name.starts_with(&needle))
            .map(|s| s.name.to_string())
            .collect();
        matches.sort();
        matches
    }

    /// `help` output lines sorted by name.
    pub fn help_lines(&self) -> Vec<String> {
        let mut specs = self.specs.clone();
        specs.sort_by_key(|s| s.name);
        let width = specs.iter().map(|s| s.name.len()).max().unwrap_or(0);
        specs
            .into_iter()
            .map(|s| {
                format!(
                    "{:width$}  {} - {}",
                    s.name,
                    s.usage,
                    s.description,
                    width = width
                )
            })
            .collect()
    }
}

/// A parsed command line: lowercase name, split args and trimmed raw args.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandLine {
    pub name: String,
    pub args: Vec<String>,
    pub raw_args: String,
}

/// Parse `line` into command name + args. Empty/whitespace-only returns
/// `None`. The name is lowercased; argument case is preserved.
pub fn parse_command_line(line: &str) -> Option<CommandLine> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let name = parts.next().unwrap_or("").to_ascii_lowercase();
    if name.is_empty() {
        return None;
    }
    let raw_args = parts.next().unwrap_or("").trim().to_string();
    let args = raw_args.split_whitespace().map(str::to_string).collect();
    Some(CommandLine {
        name,
        args,
        raw_args,
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TabCycle {
    matches: Vec<String>,
    next: usize,
}

/// Console state: log ring buffer, open flag and the line editor.
#[derive(Debug, Clone)]
pub struct Console {
    pub open: bool,
    log: VecDeque<LogLine>,
    registry: CommandRegistry,
    input: String,
    caret: usize,
    history: Vec<String>,
    history_pos: Option<usize>,
    draft: String,
    scroll: usize,
    tab_cycle: Option<TabCycle>,
}

impl Default for Console {
    fn default() -> Self {
        Self::new(CommandRegistry::with_builtin_commands())
    }
}

impl Console {
    pub fn new(registry: CommandRegistry) -> Self {
        Self {
            open: false,
            log: VecDeque::new(),
            registry,
            input: String::new(),
            caret: 0,
            history: Vec::new(),
            history_pos: None,
            draft: String::new(),
            scroll: 0,
            tab_cycle: None,
        }
    }

    pub fn registry(&self) -> &CommandRegistry {
        &self.registry
    }

    pub fn open(&mut self) {
        self.open = true;
        self.scroll = 0;
    }

    /// Close and reset the line editor state.
    pub fn close(&mut self) {
        self.open = false;
        self.input.clear();
        self.caret = 0;
        self.history_pos = None;
        self.draft.clear();
        self.scroll = 0;
        self.tab_cycle = None;
    }

    pub fn toggle(&mut self) {
        if self.open {
            self.close();
        } else {
            self.open();
        }
    }

    pub fn input(&self) -> &str {
        &self.input
    }

    pub fn caret(&self) -> usize {
        self.caret
    }

    /// Lines scrolled up from the tail (0 = following newest line).
    pub fn scroll(&self) -> usize {
        self.scroll
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    pub fn log_len(&self) -> usize {
        self.log.len()
    }

    pub fn log_lines(&self) -> impl Iterator<Item = &LogLine> {
        self.log.iter()
    }

    pub fn push_log(&mut self, kind: LogKind, text: impl Into<String>) {
        let text = text.into();
        for line in text.split('\n') {
            let line = line.trim_end_matches('\r');
            self.log.push_back(LogLine {
                kind,
                text: line.to_string(),
            });
            while self.log.len() > MAX_LOG_LINES {
                self.log.pop_front();
            }
        }
        self.scroll = self.scroll.min(self.log.len());
    }

    pub fn print(&mut self, text: impl Into<String>) {
        self.push_log(LogKind::Output, text);
    }

    pub fn print_error(&mut self, text: impl Into<String>) {
        self.push_log(LogKind::Error, text);
    }

    pub fn print_info(&mut self, text: impl Into<String>) {
        self.push_log(LogKind::Info, text);
    }

    pub fn print_command(&mut self, text: impl Into<String>) {
        self.push_log(LogKind::Command, text);
    }

    pub fn clear(&mut self) {
        self.log.clear();
        self.scroll = 0;
    }

    fn reset_editing(&mut self) {
        self.input.clear();
        self.caret = 0;
        self.history_pos = None;
        self.draft.clear();
        self.tab_cycle = None;
    }

    fn set_input(&mut self, text: String) {
        self.input = text;
        self.caret = self.input.len();
        self.scroll = 0;
    }

    fn submit(&mut self) -> ConsoleEvent {
        let line = self.input.trim().to_string();
        self.reset_editing();
        self.scroll = 0;
        if line.is_empty() {
            return ConsoleEvent::None;
        }
        if self.history.last().map(String::as_str) != Some(line.as_str()) {
            self.history.push(line.clone());
            while self.history.len() > MAX_HISTORY {
                self.history.remove(0);
            }
        }
        self.print_command(&line);
        ConsoleEvent::Submit(line)
    }

    fn prev_boundary(&self, idx: usize) -> usize {
        self.input[..idx]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    fn next_boundary(&self, idx: usize) -> usize {
        self.input[idx..]
            .chars()
            .next()
            .map(|c| idx + c.len_utf8())
            .unwrap_or(idx)
    }

    fn insert_char(&mut self, ch: char) {
        self.input.insert(self.caret, ch);
        self.caret += ch.len_utf8();
        self.tab_cycle = None;
    }

    fn backspace(&mut self) {
        if self.caret > 0 {
            let prev = self.prev_boundary(self.caret);
            self.input.replace_range(prev..self.caret, "");
            self.caret = prev;
        }
        self.tab_cycle = None;
    }

    fn delete(&mut self) {
        if self.caret < self.input.len() {
            let next = self.next_boundary(self.caret);
            self.input.replace_range(self.caret..next, "");
        }
        self.tab_cycle = None;
    }

    fn history_up(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next_pos = match self.history_pos {
            None => {
                self.draft = self.input.clone();
                self.history.len() - 1
            }
            Some(0) => 0,
            Some(p) => p - 1,
        };
        self.history_pos = Some(next_pos);
        let text = self.history[next_pos].clone();
        self.set_input(text);
        self.tab_cycle = None;
    }

    fn history_down(&mut self) {
        let Some(pos) = self.history_pos else {
            return;
        };
        self.tab_cycle = None;
        if pos + 1 < self.history.len() {
            self.history_pos = Some(pos + 1);
            let text = self.history[pos + 1].clone();
            self.set_input(text);
        } else {
            self.history_pos = None;
            let draft = std::mem::take(&mut self.draft);
            self.set_input(draft);
        }
    }

    fn complete_tab(&mut self) {
        if self.input.chars().any(char::is_whitespace) {
            return;
        }
        if let Some(cycle) = self.tab_cycle.clone() {
            if let Some(next) = cycle.matches.get(cycle.next) {
                self.set_input(next.clone());
                let next_index = (cycle.next + 1) % cycle.matches.len();
                self.tab_cycle = Some(TabCycle {
                    matches: cycle.matches,
                    next: next_index,
                });
                return;
            }
        }
        let matches = self.registry.complete(&self.input);
        if matches.is_empty() {
            return;
        }
        if matches.len() == 1 {
            self.set_input(format!("{} ", matches[0]));
            self.tab_cycle = None;
            return;
        }
        let lcp = longest_common_prefix(&matches);
        if lcp.chars().count() > self.input.chars().count() {
            self.set_input(lcp);
            self.tab_cycle = Some(TabCycle { matches, next: 0 });
            return;
        }
        self.print_info(format!("matches: {}", matches.join(" ")));
        let first = matches[0].clone();
        let next = 1 % matches.len().max(1);
        self.set_input(first);
        self.tab_cycle = Some(TabCycle { matches, next });
    }

    /// Feed one key to the console. Returns a submit or close event for the
    /// host; all keys are consumed while the console is open.
    pub fn handle_key(&mut self, key: ConsoleKey) -> ConsoleEvent {
        match key {
            ConsoleKey::Char(ch) => {
                if !ch.is_control() {
                    self.insert_char(ch);
                }
            }
            ConsoleKey::Backspace => self.backspace(),
            ConsoleKey::Delete => self.delete(),
            ConsoleKey::Left => {
                self.caret = self.prev_boundary(self.caret);
                self.tab_cycle = None;
            }
            ConsoleKey::Right => {
                self.caret = self.next_boundary(self.caret);
                self.tab_cycle = None;
            }
            ConsoleKey::Home => {
                self.caret = 0;
                self.tab_cycle = None;
            }
            ConsoleKey::End => {
                self.caret = self.input.len();
                self.tab_cycle = None;
            }
            ConsoleKey::Up => self.history_up(),
            ConsoleKey::Down => self.history_down(),
            ConsoleKey::Tab => self.complete_tab(),
            ConsoleKey::Enter => return self.submit(),
            ConsoleKey::Escape => {
                self.close();
                return ConsoleEvent::Closed;
            }
            ConsoleKey::PageUp => {
                self.scroll = (self.scroll + 5).min(self.log.len());
            }
            ConsoleKey::PageDown => {
                self.scroll = self.scroll.saturating_sub(5);
            }
        }
        ConsoleEvent::None
    }
}

fn longest_common_prefix(items: &[String]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut prefix: Vec<char> = first.chars().collect();
    for item in &items[1..] {
        let chars: Vec<char> = item.chars().collect();
        let keep = prefix
            .iter()
            .zip(&chars)
            .take_while(|(a, b)| a == b)
            .count();
        prefix.truncate(keep);
        if prefix.is_empty() {
            break;
        }
    }
    prefix.into_iter().collect()
}

/// Layout summary for the console overlay (useful for tests and input).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConsoleLayout {
    pub panel: Rect,
    pub input_y: f32,
    pub prompt_x: f32,
    pub text_x: f32,
    pub line_height: f32,
    pub font_scale: u32,
    pub visible_rows: usize,
}

/// Compute the console panel layout for a `width`x`height` viewport.
pub fn console_layout(width: u32, height: u32) -> ConsoleLayout {
    let s = ui_scale(height) as f32;
    let w = width as f32;
    let h = height as f32;
    let pad = 12.0 * s;
    let font_scale = ui_scale(height);
    let line_height = 11.0 * s;
    let panel_h = (h * 0.56).max(line_height * 8.0).min(h);
    let panel = Rect::new(0.0, h - panel_h, w, panel_h);
    let input_h = 10.0 * s;
    let input_y = h - pad - input_h;
    let prompt_x = pad;
    let text_x = prompt_x + 2.0 * DrawList::char_advance(font_scale);
    let top = panel.y + 24.0 * s;
    let log_bottom = input_y - 6.0 * s;
    let visible_rows = (((log_bottom - top) / line_height).floor()).max(0.0) as usize;
    ConsoleLayout {
        panel,
        input_y,
        prompt_x,
        text_x,
        line_height,
        font_scale,
        visible_rows,
    }
}

fn fallback_skin() -> &'static VguiSkin {
    static SKIN: OnceLock<VguiSkin> = OnceLock::new();
    SKIN.get_or_init(VguiSkin::fallback)
}

fn log_color_skin(kind: LogKind, skin: &VguiSkin) -> Color {
    match kind {
        LogKind::Info => skin.text_dull(),
        LogKind::Output => skin.text_bright(),
        LogKind::Error => skin.caution(),
        LogKind::Command => skin.accent(),
    }
}

/// Render the console overlay with the fallback skin.
pub fn draw_console(console: &Console, draw: &mut DrawList, width: u32, height: u32) {
    draw_console_skin(console, fallback_skin(), draw, width, height);
}

/// Render the console overlay (VGUI panel, scrolling log, input line with
/// caret) using a content-backed VGUI skin.
pub fn draw_console_skin(
    console: &Console,
    skin: &VguiSkin,
    draw: &mut DrawList,
    width: u32,
    height: u32,
) {
    let layout = console_layout(width, height);
    let s = layout.font_scale;
    let font_px = DrawList::text_height(s);
    let w = width as f32;
    let shadow = s as f32;
    let pad = 12.0 * s as f32;

    // VGUI panel backdrop with a subtle gradient and accent rule.
    skin.draw_panel(draw, layout.panel, 0.94);
    draw.rect_gradient(
        Rect::new(0.0, layout.panel.y, w, layout.panel.h),
        Color::rgba8(8, 10, 14, 120),
        Color::rgba8(2, 3, 5, 200),
    );
    draw.rect(
        Rect::new(0.0, layout.panel.y, w, 2.0 * s as f32),
        skin.accent().with_alpha(0.75),
    );
    draw.text_shadowed(
        pad,
        layout.panel.y + 4.0 * s as f32,
        s,
        "CONSOLE  -  ESC close",
        skin.text_dull(),
        shadow,
        skin.shade(0.72),
    );

    // Log lines: newest at the bottom, scrolled up by `scroll`.
    let max_width = w - 2.0 * pad;
    let end = console.log.len().saturating_sub(console.scroll);
    let start = end.saturating_sub(layout.visible_rows);
    if console.log.is_empty() {
        let hint_y = layout.input_y - layout.line_height - font_px;
        draw.text_shadowed(
            layout.text_x,
            hint_y,
            s,
            "type 'help' for commands, Tab completes",
            skin.text_faint(),
            shadow,
            skin.shade(0.72),
        );
    } else {
        for (row, line) in console.log.iter().skip(start).take(end - start).enumerate() {
            let y = layout.panel.y + 24.0 * s as f32 + row as f32 * layout.line_height;
            let prefix = if line.kind == LogKind::Command {
                "> "
            } else {
                ""
            };
            let text = if prefix.is_empty() {
                line.text.clone()
            } else {
                format!("{prefix}{}", line.text)
            };
            draw.text_shadowed_clipped(
                layout.text_x,
                y,
                s,
                &text,
                log_color_skin(line.kind, skin),
                shadow,
                skin.shade(0.72),
                max_width,
            );
        }
    }
    if console.scroll > 0 {
        let label = format!("SCROLL UP {}", console.scroll);
        draw.text_right_shadowed(
            w - pad,
            layout.panel.y + 4.0 * s as f32,
            s,
            &label,
            skin.accent(),
            shadow,
            skin.shade(0.72),
        );
    }

    // Input line.
    let sep_y = layout.input_y - 4.0 * s as f32;
    draw.rect(
        Rect::new(pad, sep_y, w - 2.0 * pad, (s as f32).max(1.0)),
        skin.text_dull().with_alpha(0.35),
    );
    draw.text_shadowed(
        layout.prompt_x,
        layout.input_y,
        s,
        "]",
        skin.accent(),
        shadow,
        skin.shade(0.72),
    );
    let input_max = w - layout.text_x - pad;
    draw.text_shadowed_clipped(
        layout.text_x,
        layout.input_y,
        s,
        console.input(),
        skin.text_bright(),
        shadow,
        skin.shade(0.72),
        input_max,
    );
    let prefix = &console.input()[..console.caret().min(console.input().len())];
    let caret_x = layout.text_x + DrawList::text_width(prefix, s);
    draw.rect(
        Rect::new(caret_x, layout.input_y, 2.0 * s as f32, font_px),
        skin.accent(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_lists_and_completes_builtin_commands() {
        let registry = CommandRegistry::with_builtin_commands();
        assert!(registry.get("MAP").is_some());
        assert!(registry.get("nope").is_none());
        assert_eq!(registry.complete("exp"), vec!["exposure".to_string()]);
        assert_eq!(
            registry.complete("s"),
            vec![
                "snd_mute".to_string(),
                "snd_restart".to_string(),
                "sprites".to_string(),
                "status".to_string()
            ]
        );
        assert!(registry.complete("zzz").is_empty());
        let help = registry.help_lines();
        assert_eq!(help.len(), registry.specs().len());
        assert!(
            help.iter()
                .any(|l| l.starts_with("map ") && l.contains("map <name>"))
        );
    }

    #[test]
    fn parse_command_line_splits_name_and_args() {
        let parsed = parse_command_line("  LiGhTiNg_MoDe   gamma-lm ").unwrap();
        assert_eq!(parsed.name, "lighting_mode");
        assert_eq!(parsed.args, vec!["gamma-lm".to_string()]);
        assert_eq!(parsed.raw_args, "gamma-lm");
        let echo = parse_command_line("echo   hello   world ").unwrap();
        assert_eq!(echo.name, "echo");
        assert_eq!(echo.raw_args, "hello   world");
        assert_eq!(echo.args, vec!["hello", "world"]);
        assert!(parse_command_line("   ").is_none());
    }

    #[test]
    fn line_editor_supports_caret_editing_and_unicode() {
        let mut console = Console::default();
        console.open();
        for ch in "map d1".chars() {
            assert_eq!(console.handle_key(ConsoleKey::Char(ch)), ConsoleEvent::None);
        }
        assert_eq!(console.input(), "map d1");
        // Home, right twice, delete the 'p'? Move: "map d1" -> home at 0.
        console.handle_key(ConsoleKey::Home);
        assert_eq!(console.caret(), 0);
        console.handle_key(ConsoleKey::Delete); // removes 'm'
        assert_eq!(console.input(), "ap d1");
        console.handle_key(ConsoleKey::Char('m'));
        assert_eq!(console.input(), "map d1");
        console.handle_key(ConsoleKey::End);
        console.handle_key(ConsoleKey::Left);
        console.handle_key(ConsoleKey::Left);
        console.handle_key(ConsoleKey::Left); // before ' ' -> "map| d1"
        console.handle_key(ConsoleKey::Backspace);
        assert_eq!(console.input(), "ma d1");
        console.handle_key(ConsoleKey::Char('p'));
        assert_eq!(console.input(), "map d1");
        // Unicode char boundaries.
        let mut c2 = Console::default();
        for ch in "echo é".chars() {
            c2.handle_key(ConsoleKey::Char(ch));
        }
        c2.handle_key(ConsoleKey::Backspace);
        assert_eq!(c2.input(), "echo ");
    }

    #[test]
    fn enter_submits_records_history_and_skips_duplicates() {
        let mut console = Console::default();
        console.open();
        for ch in "echo one".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        assert_eq!(
            console.handle_key(ConsoleKey::Enter),
            ConsoleEvent::Submit("echo one".to_string())
        );
        assert_eq!(console.input(), "");
        assert_eq!(console.history(), ["echo one".to_string()]);
        assert_eq!(console.log_lines().last().unwrap().kind, LogKind::Command);
        // Empty enter is ignored.
        assert_eq!(console.handle_key(ConsoleKey::Enter), ConsoleEvent::None);
        // Duplicate consecutive entry is not stored twice.
        for ch in "echo one".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        console.handle_key(ConsoleKey::Enter);
        assert_eq!(console.history().len(), 1);
        // Up recalls it; Up at oldest stays; Down restores the draft.
        console.handle_key(ConsoleKey::Up);
        assert_eq!(console.input(), "echo one");
        // Editing after recall keeps the line; submit stores a second entry.
        console.handle_key(ConsoleKey::Backspace);
        console.handle_key(ConsoleKey::Backspace);
        console.handle_key(ConsoleKey::Backspace);
        for ch in "two".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        assert_eq!(
            console.handle_key(ConsoleKey::Enter),
            ConsoleEvent::Submit("echo two".to_string())
        );
        assert_eq!(console.history().len(), 2);
        // Up twice -> first entry; Down twice -> back to empty draft.
        console.handle_key(ConsoleKey::Up);
        console.handle_key(ConsoleKey::Up);
        assert_eq!(console.input(), "echo one");
        console.handle_key(ConsoleKey::Down);
        assert_eq!(console.input(), "echo two");
        console.handle_key(ConsoleKey::Down);
        assert_eq!(console.input(), "");
        // A draft typed before recalling history is restored by Down.
        console.handle_key(ConsoleKey::Char('x'));
        console.handle_key(ConsoleKey::Up);
        assert_eq!(console.input(), "echo two");
        console.handle_key(ConsoleKey::Down);
        assert_eq!(console.input(), "x", "draft round-trips through history");
    }

    #[test]
    fn tab_completes_unique_and_cycles_ambiguous_commands() {
        let mut console = Console::default();
        console.open();
        for ch in "exp".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        console.handle_key(ConsoleKey::Tab);
        assert_eq!(console.input(), "exposure ");
        // With whitespace, Tab does nothing.
        for ch in "1.5".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        console.handle_key(ConsoleKey::Tab);
        assert_eq!(console.input(), "exposure 1.5");
        // Ambiguous prefix: common prefix "s" is already typed; cycle
        // through every matching builtin in sorted order.
        let mut c2 = Console::default();
        c2.open();
        for ch in "s".chars() {
            c2.handle_key(ConsoleKey::Char(ch));
        }
        c2.handle_key(ConsoleKey::Tab);
        assert_eq!(c2.input(), "snd_mute");
        assert!(
            c2.log_lines()
                .any(|l| l.text == "matches: snd_mute snd_restart sprites status")
        );
        c2.handle_key(ConsoleKey::Tab);
        assert_eq!(c2.input(), "snd_restart");
        c2.handle_key(ConsoleKey::Tab);
        assert_eq!(c2.input(), "sprites");
        c2.handle_key(ConsoleKey::Tab);
        assert_eq!(c2.input(), "status");
        c2.handle_key(ConsoleKey::Tab);
        assert_eq!(c2.input(), "snd_mute");
        // Common-prefix extension: "light" -> matches lighting_mode only? add
        // a synthetic registry with a shared prefix.
        let mut registry = CommandRegistry::new();
        registry.register("foobar", "foobar", "a");
        registry.register("foobaz", "foobaz", "b");
        let mut c3 = Console::new(registry);
        c3.open();
        for ch in "foo".chars() {
            c3.handle_key(ConsoleKey::Char(ch));
        }
        c3.handle_key(ConsoleKey::Tab);
        assert_eq!(c3.input(), "fooba");
        c3.handle_key(ConsoleKey::Tab);
        assert_eq!(c3.input(), "foobar");
    }

    #[test]
    fn escape_closes_and_page_keys_scroll_log() {
        let mut console = Console::default();
        console.open();
        for i in 0..20 {
            console.print(format!("line {i}"));
        }
        console.handle_key(ConsoleKey::PageUp);
        assert_eq!(console.scroll(), 5);
        console.handle_key(ConsoleKey::PageUp);
        assert_eq!(console.scroll(), 10);
        console.handle_key(ConsoleKey::PageDown);
        assert_eq!(console.scroll(), 5);
        console.handle_key(ConsoleKey::Char('a'));
        assert_eq!(console.handle_key(ConsoleKey::Escape), ConsoleEvent::Closed);
        assert!(!console.open);
        assert_eq!(console.input(), "");
        assert_eq!(console.scroll(), 0);
    }

    #[test]
    fn log_ring_buffer_caps_and_splits_lines() {
        let mut console = Console::default();
        console.print("a\nb");
        assert_eq!(console.log_len(), 2);
        for i in 0..MAX_LOG_LINES + 50 {
            console.print(format!("x{i}"));
        }
        assert_eq!(console.log_len(), MAX_LOG_LINES);
        assert_eq!(console.log_lines().last().unwrap().text, "x1049");
        console.clear();
        assert_eq!(console.log_len(), 0);
    }

    #[test]
    fn console_layout_scales_for_target_resolutions() {
        let l720 = console_layout(1280, 720);
        let l900 = console_layout(1600, 900);
        let l1080 = console_layout(1920, 1080);
        assert_eq!(l720.font_scale, 2);
        assert_eq!(l900.font_scale, 2);
        assert_eq!(l1080.font_scale, 3);
        assert!(l720.panel.y > 0.0 && l720.panel.bottom() == 720.0);
        assert!(l720.visible_rows >= 8);
        assert!(l900.visible_rows >= 8);
        assert!(l1080.text_x > l720.text_x);
        assert!(l900.panel.y > l720.panel.y);
        assert!(l1080.visible_rows >= 8);
        // Draw produces vertices without panicking.
        let mut console = Console::default();
        console.open();
        console.print("hello console");
        for ch in "map d1_trainstation_01".chars() {
            console.handle_key(ConsoleKey::Char(ch));
        }
        for (w, h) in [(1280, 720), (1600, 900)] {
            let mut draw = DrawList::new();
            draw_console(&console, &mut draw, w, h);
            assert!(draw.vertex_count() > 100);
        }
    }
}
