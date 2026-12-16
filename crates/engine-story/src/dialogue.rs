//! Dialogue queue, speaker identification and subtitle helpers for the
//! story runtime. No Valve dialogue text is stored here: captions come from
//! map keyvalues (`caption` / `subtitle` / `message`) or are derived from
//! sound/concept tokens at runtime.

use std::collections::VecDeque;

use engine_core::ids::EntityId;
use glam::Vec3;

use crate::campaign::humanize_message_token;

/// One queued dialogue line (G-Man speech, Breen broadcast, citizen bark,
/// announcer cue, ...). Sound names are emitted as events for the audio
/// runtime; subtitles come from `text`.
#[derive(Debug, Clone, PartialEq)]
pub struct DialogueLine {
    pub speaker: String,
    pub text: String,
    /// Sound-script / voice-concept name for the audio runtime.
    pub sound: Option<String>,
    pub duration: f32,
    /// Entity that sourced the line (if any).
    pub entity: Option<EntityId>,
    pub concept: Option<String>,
    /// World-space origin of the sound source.
    pub origin: Vec3,
}

impl DialogueLine {
    pub fn new(
        speaker: impl Into<String>,
        text: impl Into<String>,
        sound: Option<String>,
        duration: f32,
        entity: Option<EntityId>,
    ) -> Self {
        Self {
            speaker: speaker.into(),
            text: text.into(),
            sound,
            duration: if duration.is_finite() && duration > 0.0 {
                duration
            } else {
                DEFAULT_DIALOGUE_DURATION
            },
            entity,
            concept: None,
            origin: Vec3::ZERO,
        }
    }

    pub fn with_concept(mut self, concept: impl Into<String>) -> Self {
        self.concept = Some(concept.into());
        self
    }

    pub fn with_origin(mut self, origin: Vec3) -> Self {
        self.origin = origin;
        self
    }

    /// HUD subtitle text (`Speaker: text`; falls back to either part).
    pub fn subtitle(&self) -> String {
        match (self.speaker.trim().is_empty(), self.text.trim().is_empty()) {
            (true, true) => String::new(),
            (true, false) => self.text.clone(),
            (false, true) => self.speaker.clone(),
            (false, false) => format!("{}: {}", self.speaker, self.text),
        }
    }
}

/// Default subtitle / voice line duration when no map timing is provided.
pub const DEFAULT_DIALOGUE_DURATION: f32 = 3.0;
/// Default `env_speaker` / `scripted_sentence` refire delay.
pub const DEFAULT_SENTENCE_DELAY: f32 = 1.5;
/// Maximum queued lines retained (oldest dropped when exceeded).
pub const MAX_DIALOGUE_QUEUE: usize = 24;

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveDialogue {
    pub line: DialogueLine,
    pub elapsed: f32,
}

impl ActiveDialogue {
    pub fn remaining(&self) -> f32 {
        (self.line.duration - self.elapsed).max(0.0)
    }
}

/// Result of advancing the queue by one tick.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DialogueTick {
    /// Line that finished this tick (if any).
    pub ended: Option<DialogueLine>,
    /// Next line that started this tick (if any).
    pub started: Option<DialogueLine>,
}

/// FIFO subtitle/voice queue with one active line at a time.
#[derive(Debug, Clone, Default)]
pub struct DialogueQueue {
    queue: VecDeque<DialogueLine>,
    current: Option<ActiveDialogue>,
    total_started: u64,
}

impl DialogueQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Enqueue a line. If nothing is active the line starts immediately and
    /// is returned so the caller can emit its `Dialogue`/`Subtitle` event.
    pub fn enqueue(&mut self, line: DialogueLine) -> Option<DialogueLine> {
        if self.current.is_none() {
            self.total_started += 1;
            let started = line.clone();
            self.current = Some(ActiveDialogue { line, elapsed: 0.0 });
            return Some(started);
        }
        if self.queue.len() >= MAX_DIALOGUE_QUEUE {
            self.queue.pop_front();
        }
        self.queue.push_back(line);
        None
    }

    /// Advance the active line by `dt`; returns the finished/next lines.
    pub fn tick(&mut self, dt: f32) -> DialogueTick {
        let mut tick = DialogueTick::default();
        if self.current.is_none() {
            if let Some(next) = self.queue.pop_front() {
                self.total_started += 1;
                let started = next.clone();
                self.current = Some(ActiveDialogue {
                    line: next,
                    elapsed: 0.0,
                });
                tick.started = Some(started);
            }
            return tick;
        }
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        if let Some(active) = self.current.as_mut() {
            active.elapsed += dt;
            if active.elapsed + 1e-6 >= active.line.duration {
                let finished = self.current.take().map(|a| a.line);
                tick.ended = finished;
                if let Some(next) = self.queue.pop_front() {
                    self.total_started += 1;
                    let started = next.clone();
                    self.current = Some(ActiveDialogue {
                        line: next,
                        elapsed: 0.0,
                    });
                    tick.started = Some(started);
                }
            }
        }
        tick
    }

    pub fn current(&self) -> Option<&ActiveDialogue> {
        self.current.as_ref()
    }

    pub fn current_line(&self) -> Option<&DialogueLine> {
        self.current.as_ref().map(|a| &a.line)
    }

    /// Current subtitle text for the HUD.
    pub fn current_subtitle(&self) -> Option<String> {
        self.current
            .as_ref()
            .map(|a| a.line.subtitle())
            .filter(|s| !s.is_empty())
    }

    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    /// Seconds until a line enqueued right now would start playing.
    pub fn delay_before_next_slot(&self) -> f32 {
        let mut delay = 0.0;
        if let Some(active) = &self.current {
            delay += active.remaining();
        }
        for line in &self.queue {
            delay += line.duration.max(0.0);
        }
        delay
    }

    pub fn active_len(&self) -> usize {
        usize::from(self.current.is_some())
    }

    pub fn is_active(&self) -> bool {
        self.current.is_some()
    }

    pub fn total_started(&self) -> u64 {
        self.total_started
    }

    pub fn clear(&mut self) {
        self.queue.clear();
        self.current = None;
    }
}

/// Infer a speaker label from map entity data and sound/concept tokens.
/// `explicit` comes from a `speaker` / `speakername` keyvalue when present.
pub fn speaker_label(
    classname: &str,
    targetname: &str,
    sound: Option<&str>,
    concept: Option<&str>,
    explicit: Option<&str>,
) -> String {
    if let Some(name) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        return name.to_string();
    }
    let haystack = format!(
        "{} {} {} {}",
        targetname,
        sound.unwrap_or(""),
        concept.unwrap_or(""),
        classname
    )
    .to_ascii_lowercase();
    let known: &[(&str, &str)] = &[
        ("gman", "G-Man"),
        ("g-man", "G-Man"),
        ("breen", "Dr. Breen"),
        ("overwatch", "Overwatch"),
        ("announcer", "Announcer"),
        ("alyx", "Alyx"),
        ("barney", "Barney"),
        ("eli", "Eli Vance"),
        ("kleiner", "Dr. Kleiner"),
        ("vort", "Vortigaunt"),
        ("grigori", "Father Grigori"),
        ("mossman", "Dr. Mossman"),
        ("citizen", "Citizen"),
    ];
    for (needle, label) in known {
        if haystack.contains(needle) {
            return (*label).to_string();
        }
    }
    if !targetname.trim().is_empty() {
        let trimmed = targetname.trim();
        if let Some(rest) = trimmed
            .strip_prefix("speaker_")
            .or_else(|| trimmed.strip_prefix("Speaker_"))
            .or_else(|| trimmed.strip_prefix("SPEAKER_"))
            && !rest.is_empty()
        {
            return humanize_message_token(rest);
        }
        return humanize_message_token(trimmed);
    }
    match classname {
        "env_message" => "Announcement".to_string(),
        "env_speaker" => "Speaker".to_string(),
        "scripted_sentence" => "Speaker".to_string(),
        _ => "Voice".to_string(),
    }
}

/// Derive a readable caption when the map provides no `caption` /
/// `subtitle` / `text` keyvalue. Never returns an empty string.
pub fn default_caption(
    message: Option<&str>,
    concept: Option<&str>,
    sound: Option<&str>,
) -> String {
    for token in [message, concept, sound].into_iter().flatten() {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Sound script entries look like `Script.Entry.Name`; keep the last
        // dotted component for the caption.
        let tail = trimmed.rsplit('.').next().unwrap_or(trimmed);
        let human = humanize_message_token(tail);
        let human = if human.trim().is_empty() {
            human
        } else {
            let mut chars = human.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => human,
            }
        };
        if !human.trim().is_empty() {
            return human;
        }
    }
    "speaks".to_string()
}

/// Duration heuristic for a line when the map has no explicit timing: one
/// second per ~12 characters, clamped to 1.5..=6 seconds.
pub fn estimate_duration(text: &str) -> f32 {
    let chars = text.chars().count().max(8) as f32;
    (chars / 12.0).clamp(1.5, 6.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_starts_plays_and_advances_lines_in_order() {
        let mut q = DialogueQueue::new();
        let first = q.enqueue(DialogueLine::new(
            "G-Man",
            "Rise and shine",
            None,
            1.0,
            None,
        ));
        assert!(first.is_some());
        assert!(
            q.enqueue(DialogueLine::new(
                "Breen",
                "Welcome to City 17",
                None,
                2.0,
                None
            ))
            .is_none()
        );
        assert_eq!(q.queued_len(), 1);
        assert_eq!(
            q.current_subtitle().as_deref(),
            Some("G-Man: Rise and shine")
        );
        let t = q.tick(0.5);
        assert!(t.ended.is_none() && t.started.is_none());
        assert!((q.current().unwrap().remaining() - 0.5).abs() < 1e-4);
        let t = q.tick(0.6);
        assert_eq!(t.ended.as_ref().map(|l| l.speaker.as_str()), Some("G-Man"));
        assert_eq!(
            t.started.as_ref().map(|l| l.speaker.as_str()),
            Some("Breen")
        );
        assert_eq!(q.queued_len(), 0);
        assert_eq!(
            q.current_subtitle().as_deref(),
            Some("Breen: Welcome to City 17")
        );
        let t = q.tick(2.1);
        assert!(t.ended.is_some());
        assert!(t.started.is_none());
        assert!(q.current_subtitle().is_none());
        assert_eq!(q.total_started(), 2);
    }

    #[test]
    fn speaker_inference_recognizes_gman_breen_overwatch_and_citizens() {
        assert_eq!(
            speaker_label(
                "env_speaker",
                "speaker_gman_1",
                None,
                Some("GManGreeting"),
                None
            ),
            "G-Man"
        );
        assert_eq!(
            speaker_label("env_speaker", "speaker_breen_cast", None, None, None),
            "Dr. Breen"
        );
        assert_eq!(
            speaker_label(
                "scripted_sentence",
                "sentence_1",
                Some("Overwatch.Broadcast"),
                None,
                None
            ),
            "Overwatch"
        );
        assert_eq!(
            speaker_label("env_speaker", "speaker_citizen_hello", None, None, None),
            "Citizen"
        );
        assert_eq!(
            speaker_label("env_speaker", "vox", None, None, Some("Custom Speaker")),
            "Custom Speaker"
        );
        assert_eq!(
            default_caption(Some("Trainyard.sodamachine_dispense"), None, None),
            "Sodamachine dispense"
        );
        assert_eq!(default_caption(None, None, None), "speaks");
    }
}
