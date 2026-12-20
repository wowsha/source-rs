//! Parser and evaluator for HL2's talker/response-rule scripts
//! (`scripts/talker/response_rules.txt`, its `#include`s, and the extra
//! `nags_*.txt` / `terminal_pa.txt` rule files referenced by map
//! `env_speaker` `rulescript` keys).
//!
//! Supported subset (documented limitations):
//! * `#include` resolution in [`TalkerScripts::load_from_db`];
//! * `enumeration` tables and bracket values like `[NPCState::Idle]`;
//! * `criterion` definitions with `required`/`weight`, ordering/equality
//!   expressions and comma-separated ranges (`>10,<=50`, `!=0`);
//! * `rule` blocks with named and inline criteria, `response` lists,
//!   `matchonce`, `applycontext` (stored, not applied to the map);
//! * `response` groups with `scene`/`speak`/`sentence`/`response`/`print`
//!   entries, `sequential`, `norepeat`, `permitrepeats`, per-entry `weight`,
//!   `speakonce`, `odds`, `respeakdelay`, `delay`/`nodelay`/`defaultdelay`,
//!   `noscene` and `displayfirst`/`displaylast`.
//!
//! Scene (`.vcd`) playback, map context mutation via `applycontext`, and
//! timing-driven `respeakdelay`/`delay` scheduling are not executed here;
//! the app resolves `speak`/`sentence` entries to shipped voice waves and
//! falls back to the legacy speaker/concept path for scene-only rules.

use std::collections::{HashMap, HashSet};

use engine_assets::AssetDb;

pub const TALKER_BASE_FILE: &str = "scripts/talker/response_rules.txt";

/// Extra shipped talker scripts not included from `response_rules.txt`.
const EXTRA_TALKER_FILES: &[&str] = &[
    "scripts/talker/terminal_pa.txt",
    "scripts/talker/nags.txt",
    "scripts/talker/nags_canals.txt",
    "scripts/talker/nags_citadel.txt",
    "scripts/talker/nags_eli_lab.txt",
    "scripts/talker/nags_k_lab.txt",
    "scripts/talker/nags_prison.txt",
    "scripts/talker/nags_trainyard.txt",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TalkerLineKind {
    Scene(String),
    Speak(String),
    Sentence(String),
    Response(String),
    Print(String),
}

impl TalkerLineKind {
    pub fn target(&self) -> &str {
        match self {
            Self::Scene(value)
            | Self::Speak(value)
            | Self::Sentence(value)
            | Self::Response(value)
            | Self::Print(value) => value,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Scene(_) => "scene",
            Self::Speak(_) => "speak",
            Self::Sentence(_) => "sentence",
            Self::Response(_) => "response",
            Self::Print(_) => "print",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerEntry {
    pub kind: TalkerLineKind,
    pub weight: f32,
    pub speak_once: bool,
    pub odds: u32,
    pub respeak_delay: Option<f32>,
    pub delay: Option<(f32, f32)>,
    pub display_first: bool,
    pub display_last: bool,
    pub noscene: bool,
}

impl TalkerEntry {
    fn new(kind: TalkerLineKind) -> Self {
        Self {
            kind,
            weight: 1.0,
            speak_once: false,
            odds: 100,
            respeak_delay: None,
            delay: None,
            display_first: false,
            display_last: false,
            noscene: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerResponseGroup {
    pub name: String,
    pub entries: Vec<TalkerEntry>,
    pub sequential: bool,
    pub norepeat: bool,
    pub permit_repeats: bool,
    pub respeak_delay: Option<f32>,
}

impl TalkerResponseGroup {
    fn new(name: String) -> Self {
        Self {
            name,
            entries: Vec::new(),
            sequential: false,
            norepeat: false,
            permit_repeats: false,
            respeak_delay: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerCriterion {
    pub name: String,
    pub match_key: String,
    pub match_value: String,
    pub weight: f32,
    pub required: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TalkerRule {
    pub name: String,
    pub criteria: Vec<String>,
    pub inline_criteria: Vec<TalkerCriterion>,
    pub responses: Vec<String>,
    pub match_once: bool,
    pub apply_context: Vec<String>,
}

impl TalkerRule {
    fn new(name: String) -> Self {
        Self {
            name,
            criteria: Vec::new(),
            inline_criteria: Vec::new(),
            responses: Vec::new(),
            match_once: false,
            apply_context: Vec::new(),
        }
    }
}

/// Criteria key/value set supplied to the response-rule evaluator (keys are
/// matched case-insensitively).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CriteriaSet {
    values: HashMap<String, String>,
}

impl CriteriaSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, key: &str, value: impl Into<String>) {
        self.values
            .insert(key.trim().to_ascii_lowercase(), value.into());
    }

    pub fn with(mut self, key: &str, value: impl Into<String>) -> Self {
        self.set(key, value);
        self
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.values
            .get(&key.trim().to_ascii_lowercase())
            .map(String::as_str)
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.values
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
    }
}

#[derive(Debug, Clone, Default)]
pub struct TalkerScripts {
    criteria: HashMap<String, TalkerCriterion>,
    responses: HashMap<String, TalkerResponseGroup>,
    rules: Vec<TalkerRule>,
    enumerations: HashMap<String, HashMap<String, String>>,
    pub files_loaded: usize,
    pub files_failed: Vec<(String, String)>,
    pub includes_followed: usize,
}

impl TalkerScripts {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }

    pub fn criteria_count(&self) -> usize {
        self.criteria.len()
    }

    pub fn response_count(&self) -> usize {
        self.responses.len()
    }

    pub fn enumeration_count(&self) -> usize {
        self.enumerations.len()
    }

    pub fn get_rule(&self, name: &str) -> Option<&TalkerRule> {
        let needle = name.trim().to_ascii_lowercase();
        self.rules
            .iter()
            .find(|rule| rule.name.to_ascii_lowercase() == needle)
    }

    pub fn get_criterion(&self, name: &str) -> Option<&TalkerCriterion> {
        self.criteria.get(&name.trim().to_ascii_lowercase())
    }

    pub fn get_response(&self, name: &str) -> Option<&TalkerResponseGroup> {
        self.responses.get(&name.trim().to_ascii_lowercase())
    }

    pub fn response_group_names(&self) -> impl Iterator<Item = &str> {
        self.responses.values().map(|group| group.name.as_str())
    }

    pub fn rule_names(&self) -> impl Iterator<Item = &str> {
        self.rules.iter().map(|rule| rule.name.as_str())
    }

    /// Parse one talker script's text into this database. `#include`
    /// directives are collected by the database loader, not followed here.
    pub fn parse_into(&mut self, text: &str) -> Result<usize, String> {
        let (added, _) = self.parse_text_into(text)?;
        Ok(added)
    }

    fn parse_text_into(&mut self, text: &str) -> Result<(usize, Vec<String>), String> {
        enum Pending {
            Response(String),
            Rule(String),
            Enumeration(String),
        }
        enum Active {
            Response(TalkerResponseGroup),
            Rule(TalkerRule),
            Enumeration {
                name: String,
                map: HashMap<String, String>,
            },
        }

        let mut added = 0usize;
        let mut includes = Vec::new();
        let mut pending: Option<Pending> = None;
        let mut active: Option<Active> = None;

        let begin = |pending: Pending, active: &mut Option<Active>| match pending {
            Pending::Response(name) => {
                *active = Some(Active::Response(TalkerResponseGroup::new(name)));
            }
            Pending::Rule(name) => {
                *active = Some(Active::Rule(TalkerRule::new(name)));
            }
            Pending::Enumeration(name) => {
                *active = Some(Active::Enumeration {
                    name,
                    map: HashMap::new(),
                });
            }
        };

        for raw_line in text.lines() {
            let line = strip_line_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line == "{" {
                if let Some(kind) = pending.take() {
                    begin(kind, &mut active);
                }
                continue;
            }
            if line == "}" {
                pending = None;
                if let Some(finished) = active.take() {
                    match finished {
                        Active::Response(group) => {
                            self.responses
                                .insert(group.name.to_ascii_lowercase(), group);
                            added += 1;
                        }
                        Active::Rule(rule) => {
                            self.rules.push(rule);
                            added += 1;
                        }
                        Active::Enumeration { name, map } => {
                            self.enumerations.insert(name.to_ascii_lowercase(), map);
                            added += 1;
                        }
                    }
                }
                continue;
            }
            // A pending header without a `{` block is a standalone/empty
            // definition (e.g. `response "NullResponse"`).
            if let Some(kind) = pending.take() {
                match kind {
                    Pending::Response(name) => {
                        self.responses
                            .insert(name.to_ascii_lowercase(), TalkerResponseGroup::new(name));
                        added += 1;
                    }
                    Pending::Rule(rule) => {
                        self.rules.push(TalkerRule::new(rule));
                        added += 1;
                    }
                    Pending::Enumeration(name) => {
                        self.enumerations
                            .insert(name.to_ascii_lowercase(), HashMap::new());
                        added += 1;
                    }
                }
            }

            if let Some(block) = active.as_mut() {
                match block {
                    Active::Response(group) => parse_response_line(group, line),
                    Active::Rule(rule) => parse_rule_line(rule, line),
                    Active::Enumeration { map, .. } => {
                        parse_enumeration_line(map, line);
                    }
                }
                continue;
            }

            if let Some(rest) = line.strip_prefix("#include") {
                let tokens = tokenize_line(rest);
                if let Some(path) = tokens.first() {
                    includes.push(resolve_talker_path(path));
                }
                continue;
            }

            let tokens = tokenize_line(line);
            let Some(keyword) = tokens.first() else {
                continue;
            };
            match keyword.to_ascii_lowercase().as_str() {
                "criterion" => {
                    if let Some(criterion) = parse_criterion_slice(&tokens[1..]) {
                        self.criteria
                            .insert(criterion.name.to_ascii_lowercase(), criterion);
                        added += 1;
                    }
                }
                "response" => {
                    let Some(name) = tokens.get(1).cloned() else {
                        continue;
                    };
                    if tokens.iter().skip(2).any(|token| token == "{") {
                        active = Some(Active::Response(TalkerResponseGroup::new(name)));
                    } else if tokens.len() > 2 {
                        // Single-line response definition (rare/custom).
                        let mut group = TalkerResponseGroup::new(name.clone());
                        parse_response_tokens(&mut group, &tokens[2..]);
                        self.responses.insert(name.to_ascii_lowercase(), group);
                        added += 1;
                    } else {
                        pending = Some(Pending::Response(name));
                    }
                }
                "rule" => {
                    let Some(name) = tokens.get(1).cloned() else {
                        continue;
                    };
                    if tokens.iter().skip(2).any(|token| token == "{") {
                        active = Some(Active::Rule(TalkerRule::new(name)));
                    } else {
                        pending = Some(Pending::Rule(name));
                    }
                }
                "enumeration" => {
                    let Some(name) = tokens.get(1).cloned() else {
                        continue;
                    };
                    if tokens.iter().skip(2).any(|token| token == "{") {
                        active = Some(Active::Enumeration {
                            name,
                            map: HashMap::new(),
                        });
                    } else {
                        pending = Some(Pending::Enumeration(name));
                    }
                }
                _ => {}
            }
        }
        // Unterminated header: finalize as empty definition.
        if let Some(kind) = pending {
            match kind {
                Pending::Response(name) => {
                    self.responses
                        .insert(name.to_ascii_lowercase(), TalkerResponseGroup::new(name));
                    added += 1;
                }
                Pending::Rule(name) => {
                    self.rules.push(TalkerRule::new(name));
                    added += 1;
                }
                Pending::Enumeration(name) => {
                    self.enumerations
                        .insert(name.to_ascii_lowercase(), HashMap::new());
                    added += 1;
                }
            }
        }
        Ok((added, includes))
    }

    pub fn load_from_db(db: &AssetDb) -> Self {
        let mut out = Self::default();
        let mut visited = HashSet::new();
        out.load_file_recursive(db, TALKER_BASE_FILE, &mut visited, false, 0);
        for path in EXTRA_TALKER_FILES {
            out.load_file_recursive(db, path, &mut visited, true, 0);
        }
        out
    }

    fn load_file_recursive(
        &mut self,
        db: &AssetDb,
        path: &str,
        visited: &mut HashSet<String>,
        optional: bool,
        depth: usize,
    ) {
        if depth > 16 {
            return;
        }
        let normalized = path.trim().replace('\\', "/").to_ascii_lowercase();
        if !visited.insert(normalized) {
            return;
        }
        let bytes = match db.read(path) {
            Ok(bytes) => bytes,
            Err(err) => {
                if !optional {
                    self.files_failed
                        .push((path.to_string(), format!("read: {err}")));
                }
                return;
            }
        };
        let text = String::from_utf8_lossy(&bytes);
        match self.parse_text_into(&text) {
            Ok((_, includes)) => {
                self.files_loaded += 1;
                for include in includes {
                    self.includes_followed += 1;
                    self.load_file_recursive(db, &include, visited, false, depth + 1);
                }
            }
            Err(err) => self.files_failed.push((path.to_string(), err)),
        }
    }

    /// Evaluate a rule against a criteria set; returns the accumulated
    /// score, or `None` when any required criterion fails (or a named
    /// criterion is unknown).
    pub fn evaluate_rule(&self, rule: &TalkerRule, criteria: &CriteriaSet) -> Option<f32> {
        let mut score = 0.0f32;
        for name in &rule.criteria {
            let criterion = self.criteria.get(&name.to_ascii_lowercase())?;
            if self.matches_criterion(criterion, criteria) {
                score += criterion.weight;
            } else if criterion.required {
                return None;
            }
        }
        for criterion in &rule.inline_criteria {
            if self.matches_criterion(criterion, criteria) {
                score += criterion.weight;
            } else if criterion.required {
                return None;
            }
        }
        Some(score)
    }

    pub fn matches_criterion(&self, criterion: &TalkerCriterion, criteria: &CriteriaSet) -> bool {
        let Some(actual) = criteria.get(&criterion.match_key) else {
            return false;
        };
        match_value_matches(&criterion.match_value, actual, &self.enumerations)
    }

    /// Return the highest-scoring rule for `criteria` (ties keep script
    /// order). `used_rules` contains lowercase names of matched
    /// `matchonce` rules to skip.
    pub fn best_rule(
        &self,
        criteria: &CriteriaSet,
        used_rules: &HashSet<String>,
    ) -> Option<(&TalkerRule, f32)> {
        let mut best: Option<(&TalkerRule, f32)> = None;
        for rule in &self.rules {
            if rule.match_once && used_rules.contains(&rule.name.to_ascii_lowercase()) {
                continue;
            }
            let Some(score) = self.evaluate_rule(rule, criteria) else {
                continue;
            };
            if best
                .as_ref()
                .is_none_or(|(_, best_score)| score > *best_score)
            {
                best = Some((rule, score));
            }
        }
        best
    }
}

/// Result of a talker rule match and response group selection.
#[derive(Debug, Clone, PartialEq)]
pub struct TalkerSelection {
    pub rule: String,
    /// Final response group name whose entry was selected.
    pub response: String,
    pub entry_index: usize,
    pub kind: TalkerLineKind,
}

#[derive(Debug, Clone, Default)]
struct GroupRuntimeState {
    visited: Vec<bool>,
    disabled: bool,
    sequential_cursor: usize,
}

/// Stateful, seedable response-rule runtime. Tracks visited response
/// entries (`norepeat`/`permitrepeats`), sequential cursors, `speakonce`
/// entries and `matchonce` rules so repeated dispatches vary deterministically.
#[derive(Debug, Clone)]
pub struct TalkerRuntime {
    seed: u32,
    rng: u32,
    used_entries: HashSet<(String, usize)>,
    matched_once_rules: HashSet<String>,
    groups: HashMap<String, GroupRuntimeState>,
}

impl Default for TalkerRuntime {
    fn default() -> Self {
        Self::with_seed(0x5eed_1234)
    }
}

impl TalkerRuntime {
    pub fn with_seed(seed: u32) -> Self {
        Self {
            seed,
            rng: seed ^ 0x9e37_79b9,
            used_entries: HashSet::new(),
            matched_once_rules: HashSet::new(),
            groups: HashMap::new(),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::with_seed(self.seed);
    }

    pub fn seed(&self) -> u32 {
        self.seed
    }

    fn next_u32(&mut self) -> u32 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.rng >> 8
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() & 0xffff) as f32 / 65_535.0
    }

    /// Match criteria against the script database and select an entry from
    /// the winning rule's response group(s). Returns `None` when no rule
    /// matches, the selected group is exhausted (`norepeat`), or the
    /// selected entry fails its `odds` roll.
    pub fn resolve(
        &mut self,
        scripts: &TalkerScripts,
        criteria: &CriteriaSet,
    ) -> Option<TalkerSelection> {
        let (rule, _score) = scripts.best_rule(criteria, &self.matched_once_rules)?;
        let rule_name = rule.name.clone();
        if rule.match_once {
            self.matched_once_rules
                .insert(rule_name.to_ascii_lowercase());
        }
        for response in &rule.responses {
            let mut path = Vec::new();
            if let Some(selection) = self.select_group(scripts, &rule_name, response, &mut path, 0)
            {
                return Some(selection);
            }
        }
        None
    }

    fn select_group(
        &mut self,
        scripts: &TalkerScripts,
        rule_name: &str,
        group_name: &str,
        path: &mut Vec<String>,
        depth: usize,
    ) -> Option<TalkerSelection> {
        if depth > 8 {
            return None;
        }
        let key = group_name.trim().to_ascii_lowercase();
        if path.iter().any(|entry| entry == &key) {
            return None;
        }
        let group = scripts.responses.get(&key)?;
        if group.entries.is_empty() {
            return None;
        }
        let mut state = self
            .groups
            .remove(&key)
            .unwrap_or_else(|| GroupRuntimeState {
                visited: vec![false; group.entries.len()],
                disabled: false,
                sequential_cursor: 0,
            });
        if state.visited.len() != group.entries.len() {
            state.visited = vec![false; group.entries.len()];
            state.sequential_cursor = 0;
        }
        let result =
            self.select_from_group_state(scripts, rule_name, &key, group, &mut state, path, depth);
        self.groups.insert(key, state);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn select_from_group_state(
        &mut self,
        scripts: &TalkerScripts,
        rule_name: &str,
        key: &str,
        group: &TalkerResponseGroup,
        state: &mut GroupRuntimeState,
        path: &mut Vec<String>,
        depth: usize,
    ) -> Option<TalkerSelection> {
        if state.disabled {
            return None;
        }
        let len = group.entries.len();
        if len == 0 {
            return None;
        }
        let is_available = |runtime: &TalkerRuntime, state: &GroupRuntimeState, index: usize| {
            let entry = &group.entries[index];
            if entry.speak_once && runtime.used_entries.contains(&(key.to_string(), index)) {
                return false;
            }
            if !group.permit_repeats && state.visited.get(index).copied().unwrap_or(false) {
                return false;
            }
            true
        };

        let chosen = if group.sequential {
            let start_cursor = state.sequential_cursor % len;
            let mut found = None;
            for offset in 0..len {
                let index = (start_cursor + offset) % len;
                if is_available(self, state, index) {
                    found = Some(index);
                    break;
                }
            }
            if found.is_none() {
                if !group.permit_repeats {
                    let any_eligible = (0..len).any(|index| {
                        !(group.entries[index].speak_once
                            && self.used_entries.contains(&(key.to_string(), index)))
                    });
                    if group.norepeat || !any_eligible {
                        state.disabled = true;
                        return None;
                    }
                    state.visited.fill(false);
                    state.sequential_cursor = 0;
                    for index in 0..len {
                        if is_available(self, state, index) {
                            found = Some(index);
                            break;
                        }
                    }
                } else {
                    state.disabled = true;
                    return None;
                }
            }
            let index = found?;
            state.sequential_cursor = (index + 1) % len;
            Some(index)
        } else {
            let mut eligible: Vec<usize> = (0..len)
                .filter(|index| is_available(self, state, *index))
                .collect();
            if eligible.is_empty() {
                if group.norepeat {
                    state.disabled = true;
                    return None;
                }
                state.visited.fill(false);
                eligible = (0..len)
                    .filter(|index| is_available(self, state, *index))
                    .collect();
                if eligible.is_empty() {
                    state.disabled = true;
                    return None;
                }
            }
            let total: f32 = eligible
                .iter()
                .map(|index| group.entries[*index].weight.max(0.0))
                .sum();
            let roll = self.unit() * total;
            let mut acc = 0.0f32;
            let mut chosen = *eligible.last().unwrap();
            if total <= 0.0 {
                let pick = (self.next_u32() as usize) % eligible.len();
                chosen = eligible[pick];
            } else {
                for index in eligible {
                    acc += group.entries[index].weight.max(0.0);
                    if roll <= acc {
                        chosen = index;
                        break;
                    }
                }
            }
            Some(chosen)
        }?;

        if !group.permit_repeats {
            if let Some(slot) = state.visited.get_mut(chosen) {
                *slot = true;
            }
        }
        let entry = &group.entries[chosen];
        if entry.speak_once {
            self.used_entries.insert((key.to_string(), chosen));
        }
        if entry.odds < 100 {
            let roll = self.unit() * 100.0;
            if roll >= entry.odds as f32 {
                return None;
            }
        }
        match &entry.kind {
            TalkerLineKind::Response(target) => {
                let target = target.clone();
                path.push(key.to_string());
                let result = self.select_group(scripts, rule_name, &target, path, depth + 1);
                path.pop();
                result
            }
            kind => Some(TalkerSelection {
                rule: rule_name.to_string(),
                response: group.name.clone(),
                entry_index: chosen,
                kind: kind.clone(),
            }),
        }
    }
}

fn strip_line_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => in_quotes = !in_quotes,
            b'/' if !in_quotes && i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                return &line[..i];
            }
            _ => {}
        }
        i += 1;
    }
    line
}

fn tokenize_line(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    for ch in line.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                has_token = true;
            }
            c if c.is_whitespace() && !in_quotes => {
                if has_token {
                    out.push(std::mem::take(&mut current));
                    has_token = false;
                }
            }
            '{' | '}' if !in_quotes => {
                if has_token {
                    out.push(std::mem::take(&mut current));
                    has_token = false;
                }
                out.push(ch.to_string());
            }
            c => {
                current.push(c);
                has_token = true;
            }
        }
    }
    if has_token {
        out.push(current);
    }
    out
}

fn resolve_talker_path(raw: &str) -> String {
    let path = raw.trim().replace('\\', "/");
    let path = path.trim_start_matches('/');
    if path.to_ascii_lowercase().starts_with("scripts/") {
        path.to_string()
    } else {
        format!("scripts/{path}")
    }
}

fn parse_criterion_slice(tokens: &[String]) -> Option<TalkerCriterion> {
    if tokens.len() < 3 {
        return None;
    }
    let name = tokens[0].trim().to_string();
    let match_key = tokens[1].trim().to_string();
    let match_value = tokens[2].trim().to_string();
    let (weight, required) = parse_criterion_options(&tokens[3..]);
    Some(TalkerCriterion {
        name,
        match_key,
        match_value,
        weight,
        required,
    })
}

fn parse_inline_criterion(tokens: &[String]) -> Option<TalkerCriterion> {
    if tokens.len() < 2 {
        return None;
    }
    let match_key = tokens[0].trim().to_string();
    let match_value = tokens[1].trim().to_string();
    let (weight, required) = parse_criterion_options(&tokens[2..]);
    Some(TalkerCriterion {
        name: format!("inline_{match_key}"),
        match_key,
        match_value,
        weight,
        required,
    })
}

fn parse_criterion_options(tokens: &[String]) -> (f32, bool) {
    let mut weight = 1.0f32;
    let mut required = false;
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i].to_ascii_lowercase().as_str() {
            "required" => {
                required = true;
                i += 1;
            }
            "weight" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<f32>().ok()) {
                    if value.is_finite() {
                        weight = value;
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            _ => i += 1,
        }
    }
    (weight, required)
}

fn parse_time_value(raw: &str) -> Option<(f32, f32)> {
    let mut parts = raw.trim().trim_matches('"').split(',');
    let first = parts.next()?.trim().parse::<f32>().ok()?;
    let second = match parts.next() {
        Some(token) => token.trim().parse::<f32>().ok()?,
        None => first,
    };
    if !first.is_finite() || !second.is_finite() {
        return None;
    }
    let lo = first.min(second).max(0.0);
    let hi = first.max(second).max(0.0);
    Some((lo, hi))
}

fn parse_entry_tokens(tokens: &[String]) -> Option<TalkerEntry> {
    if tokens.len() < 2 {
        return None;
    }
    let kind_label = tokens[0].to_ascii_lowercase();
    let target = tokens[1].trim().to_string();
    if target.is_empty() {
        return None;
    }
    let kind = match kind_label.as_str() {
        "scene" => TalkerLineKind::Scene(target),
        "speak" => TalkerLineKind::Speak(target),
        "sentence" => TalkerLineKind::Sentence(target),
        "response" => TalkerLineKind::Response(target),
        "print" => TalkerLineKind::Print(target),
        _ => return None,
    };
    let mut entry = TalkerEntry::new(kind);
    let mut i = 2usize;
    while i < tokens.len() {
        match tokens[i].to_ascii_lowercase().as_str() {
            "weight" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<f32>().ok()) {
                    if value.is_finite() {
                        entry.weight = value.max(0.0);
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "speakonce" => {
                entry.speak_once = true;
                i += 1;
            }
            "noscene" => {
                entry.noscene = true;
                i += 1;
            }
            "displayfirst" => {
                entry.display_first = true;
                i += 1;
            }
            "displaylast" => {
                entry.display_last = true;
                i += 1;
            }
            "odds" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<f32>().ok()) {
                    if value.is_finite() {
                        entry.odds = value.clamp(0.0, 100.0).round() as u32;
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "respeakdelay" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| v.parse::<f32>().ok()) {
                    if value.is_finite() {
                        entry.respeak_delay = Some(value.max(0.0));
                    }
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "delay" => {
                if let Some(value) = tokens.get(i + 1).and_then(|v| parse_time_value(v)) {
                    entry.delay = Some(value);
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "nodelay" => {
                entry.delay = Some((0.0, 0.0));
                i += 1;
            }
            "defaultdelay" => {
                entry.delay = Some((2.8, 3.2));
                i += 1;
            }
            "rescenedelay" | "soundlevel" | "applycontext" | "respeakdelayextra" => {
                // Skip the option's value token when present.
                i += if i + 1 < tokens.len() { 2 } else { 1 };
            }
            _ => i += 1,
        }
    }
    Some(entry)
}

fn parse_response_tokens(group: &mut TalkerResponseGroup, tokens: &[String]) {
    if tokens.is_empty() {
        return;
    }
    let keyword = tokens[0].to_ascii_lowercase();
    match keyword.as_str() {
        "sequential" => group.sequential = true,
        "norepeat" => group.norepeat = true,
        "permitrepeats" => group.permit_repeats = true,
        "respeakdelay" => {
            if let Some(value) = tokens.get(1).and_then(|v| v.parse::<f32>().ok()) {
                if value.is_finite() {
                    group.respeak_delay = Some(value.max(0.0));
                }
            }
        }
        "rescenedelay" => {}
        _ => {
            if let Some(entry) = parse_entry_tokens(tokens) {
                group.entries.push(entry);
            }
        }
    }
}

fn parse_response_line(group: &mut TalkerResponseGroup, line: &str) {
    let tokens = tokenize_line(line);
    parse_response_tokens(group, &tokens);
}

fn parse_rule_line(rule: &mut TalkerRule, line: &str) {
    let tokens = tokenize_line(line);
    let Some(keyword) = tokens.first() else {
        return;
    };
    match keyword.to_ascii_lowercase().as_str() {
        "criteria" => {
            for name in tokens.iter().skip(1) {
                if !name.is_empty() {
                    rule.criteria.push(name.clone());
                }
            }
        }
        "response" => {
            for name in tokens.iter().skip(1) {
                if !name.is_empty() {
                    rule.responses.push(name.clone());
                }
            }
        }
        "matchonce" => rule.match_once = true,
        "applycontext" => {
            if tokens.len() > 1 {
                rule.apply_context.push(tokens[1..].join(" "));
            }
        }
        "norepeat" => {}
        _ => {
            if let Some(criterion) = parse_inline_criterion(&tokens) {
                rule.inline_criteria.push(criterion);
            }
        }
    }
}

fn parse_enumeration_line(map: &mut HashMap<String, String>, line: &str) {
    let tokens = tokenize_line(line);
    if tokens.len() >= 2 {
        map.insert(tokens[0].to_ascii_lowercase(), tokens[1].trim().to_string());
    }
}

fn resolve_match_token(
    token: &str,
    enumerations: &HashMap<String, HashMap<String, String>>,
) -> String {
    let trimmed = token.trim().trim_matches('"');
    if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2 {
        let inner = &trimmed[1..trimmed.len() - 1];
        if let Some((enumeration, key)) = inner.split_once("::") {
            if let Some(map) = enumerations.get(&enumeration.trim().to_ascii_lowercase()) {
                if let Some(value) = map.get(&key.trim().to_ascii_lowercase()) {
                    return value.clone();
                }
            }
        }
    }
    trimmed.to_string()
}

fn parse_f64(text: &str) -> Option<f64> {
    let value = text.trim().parse::<f64>().ok()?;
    value.is_finite().then_some(value)
}

fn wildcard_match(pattern: &str, actual: &str) -> bool {
    let pattern = pattern.to_ascii_lowercase();
    let actual = actual.to_ascii_lowercase();
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == actual;
    }
    let mut position = 0usize;
    for (index, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if index == 0 {
            if !actual.starts_with(part) {
                return false;
            }
            position = part.len();
        } else if index == parts.len() - 1 {
            if !actual[position..].ends_with(part) {
                return false;
            }
        } else if let Some(found) = actual[position..].find(part) {
            position += found + part.len();
        } else {
            return false;
        }
    }
    true
}

fn match_clause(
    clause: &str,
    actual: &str,
    enumerations: &HashMap<String, HashMap<String, String>>,
) -> bool {
    let clause = clause.trim();
    if clause.is_empty() {
        return true;
    }
    let (op, operand_raw) = if let Some(rest) = clause.strip_prefix(">=") {
        (">=", rest)
    } else if let Some(rest) = clause.strip_prefix("<=") {
        ("<=", rest)
    } else if let Some(rest) = clause.strip_prefix("!=") {
        ("!=", rest)
    } else if let Some(rest) = clause.strip_prefix("==") {
        ("=", rest)
    } else if let Some(rest) = clause.strip_prefix('>') {
        (">", rest)
    } else if let Some(rest) = clause.strip_prefix('<') {
        ("<", rest)
    } else if let Some(rest) = clause.strip_prefix('=') {
        ("=", rest)
    } else {
        ("=", clause)
    };
    let operand = resolve_match_token(operand_raw, enumerations);
    let numeric_left = parse_f64(actual.trim());
    let numeric_right = parse_f64(operand.trim());
    let ordering = match (numeric_left, numeric_right) {
        (Some(left), Some(right)) => left.partial_cmp(&right),
        _ => None,
    };
    match op {
        ">=" => ordering.is_some_and(|ord| ord.is_ge()),
        "<=" => ordering.is_some_and(|ord| ord.is_le()),
        ">" => ordering.is_some_and(|ord| ord.is_gt()),
        "<" => ordering.is_some_and(|ord| ord.is_lt()),
        "!=" => match (numeric_left, numeric_right) {
            (Some(left), Some(right)) => left != right,
            _ => !wildcard_match(operand.trim(), actual.trim()),
        },
        "=" => {
            if let (Some(left), Some(right)) = (numeric_left, numeric_right) {
                left == right
            } else if operand.contains('*') {
                wildcard_match(operand.trim(), actual.trim())
            } else {
                operand.trim().eq_ignore_ascii_case(actual.trim())
            }
        }
        _ => false,
    }
}

/// Evaluate a criterion `match_value` expression (comma-separated clauses
/// are ANDed).
pub fn match_value_matches(
    expression: &str,
    actual: &str,
    enumerations: &HashMap<String, HashMap<String, String>>,
) -> bool {
    expression
        .split(',')
        .all(|clause| match_clause(clause, actual, enumerations))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
enumeration "NPCState"
{
    "None" "0"
    "Idle" "1"
    "Alert" "2"
}
criterion "IsCitizen" "classname" "npc_citizen" required
criterion "ConceptTalkHello" "concept" "TLK_HELLO" required
criterion "IsIdle" "NPCState" "[NPCState::Idle]" required
criterion "Close" "distancetoplayer" ">0,<=500" required
criterion "PlayerWounded" "PlayerHealthFrac" ">0,<=.5"
criterion "IsSeq" "seqmode" "1" required
criterion "IsNoRep" "norepmode" "1" required
response "CitizenHello"
{
    scene "scenes/npc/$gender01/hi01.vcd"
    speak "npc_citizen.help01" weight 3
    speak "npc_citizen.startle01" speakonce weight 1
}
response "Sequential"
{
    sequential
    speak "Trainyard.pasystem_01"
    speak "Trainyard.pasystem_02"
}
response "NoRepeat"
{
    norepeat
    scene "scenes/a.vcd"
    scene "scenes/b.vcd"
}
response "Ouch"
{
    scene "scenes/npc/$gender01/ow01.vcd"
    speak "npc_citizen.die" weight 9
}
rule "CitizenHello"
{
    criteria IsCitizen ConceptTalkHello IsIdle Close
    response CitizenHello
}
rule "Wounded"
{
    criteria IsCitizen PlayerWounded
    response Ouch
}
rule "OneShotRule"
{
    matchonce
    criteria IsCitizen ConceptTalkHello
    response Sequential
}
rule "Seq"
{
    criteria IsCitizen IsSeq
    response Sequential
}
rule "NoRep"
{
    criteria IsCitizen IsNoRep
    response NoRepeat
}
"#;

    #[test]
    fn parses_rules_criteria_responses_and_inline_conditions() {
        let mut scripts = TalkerScripts::new();
        assert_eq!(scripts.parse_into(SAMPLE).unwrap(), 17);
        assert_eq!(scripts.enumeration_count(), 1);
        assert_eq!(scripts.criteria_count(), 7);
        assert_eq!(scripts.response_count(), 4);
        assert_eq!(scripts.rule_count(), 5);
        assert!(scripts.get_criterion("iscitizen").unwrap().required);

        let criteria = CriteriaSet::new()
            .with("classname", "npc_citizen")
            .with("NPCState", "1")
            .with("distancetoplayer", "250")
            .with("Concept", "TLK_HELLO");
        let (rule, score) = scripts
            .best_rule(&criteria, &HashSet::new())
            .expect("matching rule");
        assert_eq!(rule.name, "CitizenHello");
        assert!(score >= 4.0, "score {score}");
        // Wrong enum value / out-of-range distance reject the rule.
        let bad_enum = criteria.clone().with("NPCState", "2");
        assert!(
            scripts
                .evaluate_rule(scripts.get_rule("CitizenHello").unwrap(), &bad_enum)
                .is_none()
        );
        let far = criteria.clone().with("distancetoplayer", "900");
        assert!(
            scripts
                .evaluate_rule(scripts.get_rule("CitizenHello").unwrap(), &far)
                .is_none()
        );
        // Optional criterion mismatch keeps the rule but lowers the score.
        let wounded = CriteriaSet::new()
            .with("classname", "npc_citizen")
            .with("PlayerHealthFrac", "0.25");
        assert!(
            scripts
                .evaluate_rule(scripts.get_rule("Wounded").unwrap(), &wounded)
                .is_some()
        );
        let healthy = wounded.clone().with("PlayerHealthFrac", "1.0");
        assert!(
            scripts
                .evaluate_rule(scripts.get_rule("Wounded").unwrap(), &healthy)
                .is_some()
        );
    }

    #[test]
    fn runtime_sequential_norepeat_speakonce_and_seeded_random_selection() {
        let mut scripts = TalkerScripts::new();
        scripts.parse_into(SAMPLE).unwrap();
        let citizen = CriteriaSet::new()
            .with("classname", "npc_citizen")
            .with("Concept", "TLK_HELLO")
            .with("NPCState", "1")
            .with("distancetoplayer", "250");
        let plain = CriteriaSet::new()
            .with("classname", "npc_citizen")
            .with("seqmode", "1");

        // Sequential response walks entries in order and wraps.
        let mut seq_runtime = TalkerRuntime::with_seed(7);
        let first = seq_runtime.resolve(&scripts, &plain).expect("rule match");
        assert_eq!(first.rule, "Seq");
        assert_eq!(
            first.kind,
            TalkerLineKind::Speak("Trainyard.pasystem_01".into())
        );
        let second = seq_runtime.resolve(&scripts, &plain).expect("next");
        assert_eq!(
            second.kind,
            TalkerLineKind::Speak("Trainyard.pasystem_02".into())
        );
        let third = seq_runtime.resolve(&scripts, &plain).expect("wrap");
        assert_eq!(
            third.kind,
            TalkerLineKind::Speak("Trainyard.pasystem_01".into())
        );

        // Random weighted group is reproducible by seed and picks among entries.
        let mut runtime = TalkerRuntime::with_seed(7);
        let a = runtime.resolve(&scripts, &citizen).expect("hello a");
        runtime.reset();
        let b = runtime.resolve(&scripts, &citizen).expect("hello b");
        assert_eq!(a, b, "seeded runtime is deterministic after reset");
        let mut kinds = HashSet::new();
        for _ in 0..24 {
            if let Some(sel) = runtime.resolve(&scripts, &citizen) {
                kinds.insert(format!("{:?}", sel.kind));
            }
        }
        assert!(kinds.len() >= 2, "response variation produced {kinds:?}");
        // The speakonce entry appears at most once.
        let mut saw_once = false;
        for _ in 0..24 {
            if let Some(sel) = runtime.resolve(&scripts, &citizen) {
                if sel.kind == TalkerLineKind::Speak("npc_citizen.startle01".into()) {
                    assert!(!saw_once, "speakonce entry selected twice");
                    saw_once = true;
                }
            }
        }

        // Dedicated norepeat group disables itself once exhausted.
        let mut nr_scripts = TalkerScripts::new();
        nr_scripts
            .parse_into(
                r#"
criterion "IsCitizen" "classname" "npc_citizen" required
response "NoRepeat"
{
    norepeat
    speak "a.one"
    speak "a.two"
}
rule "NoRep"
{
    criteria IsCitizen
    response NoRepeat
}
"#,
            )
            .unwrap();
        let mut nr = TalkerRuntime::with_seed(1);
        let plain_nr = CriteriaSet::new().with("classname", "npc_citizen");
        let one = nr.resolve(&nr_scripts, &plain_nr).expect("first");
        let two = nr.resolve(&nr_scripts, &plain_nr).expect("second");
        assert_ne!(one.kind, two.kind);
        assert!(
            nr.resolve(&nr_scripts, &plain_nr).is_none(),
            "norepeat disables group"
        );
    }

    #[test]
    fn match_value_ranges_enums_and_wildcards() {
        let mut enums = HashMap::new();
        let mut state = HashMap::new();
        state.insert("idle".to_string(), "1".to_string());
        state.insert("alert".to_string(), "2".to_string());
        enums.insert("npcstate".to_string(), state);
        assert!(match_value_matches("[NPCState::Idle]", "1", &enums));
        assert!(!match_value_matches("[NPCState::Alert]", "1", &enums));
        assert!(match_value_matches(">0,<=.5", "0.25", &enums));
        assert!(!match_value_matches(">0,<=.5", "0", &enums));
        assert!(match_value_matches("!=0", "1", &enums));
        assert!(match_value_matches(
            ">=[NPCState::Idle],<[NPCState::Alert]",
            "1",
            &enums
        ));
        assert!(match_value_matches("npc_citizen", "NPC_CITIZEN", &enums));
        assert!(match_value_matches("weapon_*", "weapon_smg1", &enums));
    }
}
