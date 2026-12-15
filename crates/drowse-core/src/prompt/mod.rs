//! The prompt renderer: a conversation (a scene) to the text a model ingests,
//! as segments each runtime tokenizes.
//!
//! A [`TurnGrammar`] is a chat family's turn segments as data: the prelude,
//! each seat's header around its label site and its close, the system shape
//! (a real turn, or Gemma's fold into the first turn) and the shape of a
//! system turn mid-conversation, what the generation prompt adds after the
//! assistant header (`gen_extra`, and its thinking-mode variant), what a
//! render whose turns end on an assistant turn adds to the assistant turns
//! after its last user turn (Qwen's empty think block), the trims, the think pair and its history policy. Python derives
//! one from a live Hugging Face chat template by template autopsy
//! (`drowse/model/scene.py`) and checks it round-trips the template;
//! [`builtin`] holds the grammars of the families drowse.ai runs, which have
//! no template engine to autopsy with. [`render`] stitches a [`Scene`] through
//! a grammar: `open(seat, label) + content + close` per turn, any seat order,
//! plus the header of the seat about to be generated. [`render_markers`] is
//! the template-less base model's `Label: text` form.
//!
//! **Tokenization stays with the host.** A [`Prompt`] is a list of
//! [`Segment`]s whose texts concatenate to the whole prompt. A segment is
//! either one of the grammar's special tokens (`special`, so a host can
//! resolve it by vocabulary lookup) or text; segments split only at special
//! tokens and the think pair, never inside content, so on a tokenizer that
//! splits its added tokens out first (every Hugging Face tokenizer), encoding
//! each segment on its own and concatenating gives the ids of encoding the
//! whole text, provided the grammar's think pair is among its specials (every
//! builtin's is). Python encodes the whole text; the browser encodes segment
//! by segment, which is how it finds the thinking boundaries. Each segment's
//! `thinking` is the thinking-section state after it, the flag the forward
//! that ingests it runs under (the decode loop's convention: the opening
//! delimiter is thinking, the closing one is not), so the last segment's
//! flag is the state the first decode step starts in. Content (turn text,
//! labels, the system prompt, a turn's thinking) is never searched for
//! special tokens: a literal `<|im_end|>` a user typed is left to the
//! tokenizer, which parses it as Hugging Face's does.

mod builtin;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, ErrorKind, Result};
use crate::pyfmt::{str_repr, strip};

pub use builtin::{builtin, builtin_names};

/// The literal text a family wraps around one seat's turn:
/// `open_before + <label> + open_after`, the content, then `close`. `label`
/// is the family's standard label for the seat (`model` for Gemma's
/// assistant).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeatWrapper {
    pub open_before: String,
    pub open_after: String,
    pub close: String,
    pub label: String,
}

/// A system turn: `before + content + after`. Leading the scene it takes the
/// prelude's place; mid-conversation it is one more turn.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SystemShape {
    pub before: String,
    pub after: String,
}

/// One chat family's turn segments (Python's `TurnGrammar`, field for field,
/// plus `specials`).
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnGrammar {
    /// Names the family in error text.
    pub model_type: String,
    /// What precedes the first turn when no system prompt is given (a BOS, a
    /// template's default system block).
    pub prelude: String,
    pub user: SeatWrapper,
    pub assistant: SeatWrapper,
    /// At most one of `system` and `system_fold_sep` is set; neither means
    /// the family refuses a system prompt (Gemma 2).
    pub system: Option<SystemShape>,
    /// Gemma's fold: the system prompt and this separator lead the first
    /// turn's content, whatever its seat.
    pub system_fold_sep: Option<String>,
    /// What the assistant generation header adds after the open, thinking
    /// off (Qwen 3's empty think block).
    pub gen_extra: String,
    /// The same with thinking on; `None` when the autopsy could not recover
    /// it, and a thinking render then refuses.
    pub gen_extra_thinking: Option<String>,
    /// The think pair; `None` means a turn cannot carry thinking.
    pub think_open: Option<String>,
    pub think_close: Option<String>,
    /// Whether the family drops thinking from history, so a turn's thinking
    /// renders only while it is the scene's last turn.
    pub strips_history_thinking: bool,
    /// Whether turn text, and a real system turn's content, is
    /// `str.strip()`ped. Gemma 3 trims the text but folds the system prompt
    /// as given.
    pub content_trim: bool,
    pub system_trim: bool,
    /// Whether the template rewrites an assistant turn that ends the
    /// conversation (Qwen's empty think block), whether or not a generation
    /// prompt follows it.
    pub last_assistant_special: bool,
    /// The rewrite, when the autopsy recovered it: what a render whose turns
    /// end on an assistant turn (closed, or generating the assistant seat)
    /// puts after the assistant open of a turn that follows the scene's last
    /// user turn (Qwen's `<think>\n\n</think>\n\n`), the turn's text then
    /// losing its leading newlines. `None` while `last_assistant_special`
    /// holds means the rewrite was not recovered, and those shapes refuse.
    /// (The name predates the open renders taking it too.)
    #[serde(default)]
    pub closed_assistant_extra: Option<String>,
    /// Whether every assistant turn after the last user turn takes the
    /// rewrite (Qwen 3.5) or only the final turn (Qwen 3).
    #[serde(default)]
    pub closed_assistant_every_turn: bool,
    /// A system turn after the first (a `system` seat in the scene's turns),
    /// its content trimmed with `content_trim`; `None` when the template
    /// refuses one (Qwen 3.5).
    #[serde(default)]
    pub mid_system: Option<SystemShape>,
    /// The family's special tokens that occur in the strings above, each a
    /// single token id; rendering splits structural text at them.
    #[serde(default)]
    pub specials: Vec<String>,
}

/// One turn of a scene. `seat` is the structural side, `user` or `assistant`
/// (a marker render takes any role name); `label` the cast label put in its
/// header (a role slug, `None` for the family's standard label); `thinking`
/// a reasoning block rendered through the think pair.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Turn {
    pub seat: String,
    pub text: String,
    pub label: Option<String>,
    pub thinking: Option<String>,
}

/// A conversation to render: an optional leading system prompt, turns in any
/// seat order, and the seat about to be generated (`None` renders a closed
/// transcript) with its label and thinking switch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Scene {
    pub turns: Vec<Turn>,
    pub system: Option<String>,
    pub gen_seat: Option<String>,
    pub gen_label: Option<String>,
    pub gen_thinking: bool,
}

/// A run of the prompt: one special token, or text between special tokens.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub text: String,
    /// The text is exactly one of the grammar's special tokens.
    pub special: bool,
    /// The thinking-section state after this segment.
    pub thinking: bool,
}

/// A rendered prompt. `add_special_tokens` says whether the tokenizer adds
/// its own special tokens (a BOS) in front: a grammar's prelude already
/// carries them, a marker render does not.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Prompt {
    pub segments: Vec<Segment>,
    pub add_special_tokens: bool,
}

impl Prompt {
    /// The whole prompt text.
    pub fn text(&self) -> String {
        self.segments.iter().map(|s| s.text.as_str()).collect()
    }

    /// Whether the prompt ends inside a thinking section (the first decode
    /// step's state).
    pub fn ends_in_thinking(&self) -> bool {
        self.segments.last().is_some_and(|s| s.thinking)
    }
}

impl TurnGrammar {
    /// Parse a grammar from its JSON (the field names above; `specials` may
    /// be omitted), refusing unknown fields and an inconsistent shape.
    pub fn from_json(text: &str) -> Result<Self> {
        let grammar: Self = serde_json::from_str(text)
            .map_err(|e| CoreError::new(ErrorKind::Value, format!("bad turn grammar JSON: {e}")))?;
        grammar.check()?;
        Ok(grammar)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("a grammar serializes")
    }

    /// Refuse a grammar with both system shapes, half a think pair, or a
    /// closed-render rewrite on a family that does not rewrite.
    pub fn check(&self) -> Result<()> {
        if self.system.is_some() && self.system_fold_sep.is_some() {
            return Err(CoreError::new(
                ErrorKind::Value,
                "a grammar has a real system turn or a fold separator, not both",
            ));
        }
        if self.think_open.is_some() != self.think_close.is_some() {
            return Err(CoreError::new(
                ErrorKind::Value,
                "think_open and think_close are set together",
            ));
        }
        if self.closed_assistant_extra.is_some() && !self.last_assistant_special {
            return Err(CoreError::new(
                ErrorKind::Value,
                "closed_assistant_extra is the rewrite of a last_assistant_special family",
            ));
        }
        if self.closed_assistant_every_turn && self.closed_assistant_extra.is_none() {
            return Err(CoreError::new(
                ErrorKind::Value,
                "closed_assistant_every_turn needs closed_assistant_extra",
            ));
        }
        Ok(())
    }

    /// The wrapper of seat `name`, a seat a turn is spoken from and a
    /// generation opens.
    pub fn seat(&self, name: &str) -> Result<&SeatWrapper> {
        match name {
            "user" => Ok(&self.user),
            "assistant" => Ok(&self.assistant),
            _ => Err(scene_error(format!(
                "unknown seat {}: a scene turn occupies 'user' or 'assistant', or 'system' for \
                 a system turn after the first, and a generation opens 'user' or 'assistant'",
                str_repr(name)
            ))),
        }
    }

    /// Whether a system prompt renders (a real turn or a fold).
    pub fn system_supported(&self) -> bool {
        self.system.is_some() || self.system_fold_sep.is_some()
    }

    /// `stop` plus what generating into `gen_seat` must also stop on: that
    /// seat's close, when it differs from the assistant's. On every validated
    /// family the seats share a close, which the end-of-turn ids already
    /// catch, so this adds nothing; gpt-oss's user `<|end|>` against its
    /// assistant `<|return|>` gains a stop string.
    pub fn seat_stop_strings(
        &self,
        stop: Option<Vec<String>>,
        gen_seat: &str,
    ) -> Result<Option<Vec<String>>> {
        if gen_seat == "assistant" {
            return Ok(stop);
        }
        let close = strip(&self.seat(gen_seat)?.close);
        if close.is_empty() || close == strip(&self.assistant.close) {
            return Ok(stop);
        }
        let mut out = stop.unwrap_or_default();
        if !out.iter().any(|s| s == close) {
            out.push(close.to_owned());
        }
        Ok(Some(out))
    }

    fn model_type_repr(&self) -> String {
        str_repr(&self.model_type)
    }
}

fn scene_error(message: String) -> CoreError {
    CoreError::new(ErrorKind::SceneRender, message)
}

impl SeatWrapper {
    fn label_text(&self, label: Option<&str>) -> String {
        match label {
            None => self.label.clone(),
            Some(label) => render_role_label(&self.label, label),
        }
    }
}

// ----------------------------------------------------------------- roles ---

/// Refuse a cast label that is not a role slug, `[a-z0-9._-]+`: every surface
/// that takes one (extraction roles, manifold node roles, cast labels, scene
/// turns) checks it here.
pub fn validate_role(role: &str) -> Result<()> {
    if role.is_empty() {
        return Err(CoreError::new(
            ErrorKind::InvalidRole,
            "role must be a non-empty string",
        ));
    }
    let slug =
        |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-');
    if !role.chars().all(slug) {
        return Err(CoreError::new(
            ErrorKind::InvalidRole,
            format!(
                "role {} must match [a-z0-9._-]+ (lowercase alphanumeric, dot/underscore/dash only)",
                str_repr(role)
            ),
        ));
    }
    Ok(())
}

/// The label a header shows for a role slug: `_` reads as a space (hyphens
/// stay), cased like `case_from` (upper, title or as is), as Python's
/// `str.upper()` / `str.title()` would.
pub fn render_role_label(case_from: &str, role: &str) -> String {
    let label = role.replace('_', " ");
    if is_upper(case_from) {
        label.to_uppercase()
    } else if is_title(case_from) {
        title(&label)
    } else {
        label
    }
}

fn is_cased(c: char) -> bool {
    c.is_uppercase() || c.is_lowercase()
}

/// Python's `str.isupper()`.
fn is_upper(s: &str) -> bool {
    s.chars().any(is_cased) && !s.chars().any(char::is_lowercase)
}

/// Python's `str.istitle()`.
fn is_title(s: &str) -> bool {
    let (mut cased, mut previous_cased) = (false, false);
    for c in s.chars() {
        if c.is_uppercase() {
            if previous_cased {
                return false;
            }
            previous_cased = true;
            cased = true;
        } else if c.is_lowercase() {
            if !previous_cased {
                return false;
            }
            previous_cased = true;
            cased = true;
        } else {
            previous_cased = false;
        }
    }
    cased
}

/// Python's `str.title()`: a letter after a cased one lowers, any other
/// uppers.
fn title(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut previous_cased = false;
    for c in s.chars() {
        if previous_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        previous_cased = is_cased(c);
    }
    out
}

/// Python's `str.capitalize()`.
fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect(),
    }
}

// ------------------------------------------------------------- segments ---

/// Builds the segments: structural text is split at the specials and the
/// think pair, content is appended whole.
struct Segments<'g> {
    /// Specials and the think pair, longest first.
    splitters: Vec<&'g str>,
    specials: &'g [String],
    think_open: Option<&'g str>,
    think_close: Option<&'g str>,
    out: Vec<Segment>,
    text: String,
    thinking: bool,
}

impl<'g> Segments<'g> {
    fn new(grammar: &'g TurnGrammar) -> Self {
        let mut splitters: Vec<&str> = grammar.specials.iter().map(String::as_str).collect();
        splitters.extend(grammar.think_open.as_deref());
        splitters.extend(grammar.think_close.as_deref());
        splitters.retain(|s| !s.is_empty());
        splitters.sort_by(|a, b| b.len().cmp(&a.len()).then(a.cmp(b)));
        splitters.dedup();
        Self {
            splitters,
            specials: &grammar.specials,
            think_open: grammar.think_open.as_deref(),
            think_close: grammar.think_close.as_deref(),
            out: Vec::new(),
            text: String::new(),
            thinking: false,
        }
    }

    fn flush(&mut self) {
        if !self.text.is_empty() {
            self.out.push(Segment {
                text: std::mem::take(&mut self.text),
                special: false,
                thinking: self.thinking,
            });
        }
    }

    /// Text from the user's side of the render (turn text, labels, the
    /// system prompt, thinking): never split.
    fn content(&mut self, text: &str) {
        self.text.push_str(text);
    }

    /// Text from the grammar: split at the leftmost, longest splitter.
    fn structural(&mut self, mut text: &str) {
        while !text.is_empty() {
            let hit = text.char_indices().find_map(|(at, _)| {
                self.splitters
                    .iter()
                    .find(|s| text[at..].starts_with(**s))
                    .map(|s| (at, *s))
            });
            let Some((at, token)) = hit else {
                self.text.push_str(text);
                return;
            };
            self.text.push_str(&text[..at]);
            self.flush();
            if Some(token) == self.think_open {
                self.thinking = true;
            } else if Some(token) == self.think_close {
                self.thinking = false;
            }
            self.out.push(Segment {
                text: token.to_owned(),
                special: self.specials.iter().any(|s| s == token),
                thinking: self.thinking,
            });
            text = &text[at + token.len()..];
        }
    }

    fn finish(mut self) -> Vec<Segment> {
        self.flush();
        self.out
    }
}

// ---------------------------------------------------------------- render ---

/// Stitch `scene` through `grammar`.
///
/// A `system` turn in `turns` is a system turn after the first, wrapped in
/// `mid_system`; it takes no label and no thinking. When the turns end on an
/// assistant turn of a family that rewrites that turn (Qwen) and the render
/// is closed or generates the assistant seat, the turns after the last user
/// turn (the final one, or every one) take `closed_assistant_extra` after
/// their assistant open, as the family's chat template renders them with or
/// without a generation prompt after. A closed render of that shape renders
/// no thinking at all: it reproduces the template's render, and drowse never
/// handed the template a turn's thinking. An open one keeps the thinking the
/// history policy keeps, which takes the place of the empty block.
///
/// Refuses (`SceneRenderError`) a seat other than `user`, `assistant` and
/// `system`, a system prompt or a mid-conversation system turn on a family
/// without one, a render the rewrite applies to when the autopsy could not
/// recover the rewrite, and a thinking
/// generation header the autopsy could not recover; Python renders what a
/// grammar has no shape for through the chat template instead. A turn with
/// thinking on a grammar without a think pair raises
/// `SceneThinkingUnsupportedError`, a bad label `InvalidRoleError`.
pub fn render(grammar: &TurnGrammar, scene: &Scene) -> Result<Prompt> {
    for turn in scene.turns.iter().filter(|t| t.seat != "system") {
        if let Some(label) = &turn.label {
            validate_role(label)?;
        }
        if turn.thinking.is_some() && grammar.think_open.is_none() {
            return Err(CoreError::new(
                ErrorKind::SceneThinkingUnsupported,
                format!(
                    "model_type {} has no thinking delimiters; a scene turn cannot carry a \
                     thinking block",
                    grammar.model_type_repr()
                ),
            ));
        }
    }
    if let Some(label) = &scene.gen_label {
        validate_role(label)?;
    }

    let mut out = Segments::new(grammar);
    let mut fold: Option<&str> = None;
    match (&scene.system, &grammar.system, &grammar.system_fold_sep) {
        (Some(system), Some(shape), _) => {
            out.structural(&shape.before);
            out.content(if grammar.system_trim {
                strip(system)
            } else {
                system
            });
            out.structural(&shape.after);
        }
        (Some(system), None, Some(_)) => {
            out.structural(&grammar.prelude);
            fold = Some(system);
        }
        (Some(_), None, None) => {
            return Err(scene_error(format!(
                "model_type {} does not support system prompts (the chat template refuses the \
                 system role)",
                grammar.model_type_repr()
            )));
        }
        (None, _, _) => out.structural(&grammar.prelude),
    }

    let rewrite = assistant_rewrite(grammar, scene)?;
    // A closed render the rewrite applies to reproduces the family's chat
    // template, which drowse never handed a turn's thinking, so it renders
    // none; every other render follows the family's history policy (a
    // stripping family keeps a turn's thinking only while the turn is the
    // scene's last).
    let closed_rewrite = scene.gen_seat.is_none() && rewrite.is_some();
    let last = scene.turns.len().saturating_sub(1);
    let last_user = scene.turns.iter().rposition(|t| t.seat == "user");
    for (i, turn) in scene.turns.iter().enumerate() {
        // Trim takes the turn text before the fold and thinking compose
        // around it (Gemma 3 folds the raw system prompt).
        let text = if grammar.content_trim {
            strip(&turn.text)
        } else {
            &turn.text
        };
        let close = if turn.seat == "system" {
            let Some(shape) = &grammar.mid_system else {
                return Err(scene_error(format!(
                    "model_type {} does not support a system turn mid-conversation (the chat \
                     template refuses one)",
                    grammar.model_type_repr()
                )));
            };
            out.structural(&shape.before);
            &shape.after
        } else {
            let wrapper = grammar.seat(&turn.seat)?;
            out.structural(&wrapper.open_before);
            out.content(&wrapper.label_text(turn.label.as_deref()));
            out.structural(&wrapper.open_after);
            &wrapper.close
        };
        if i == 0
            && let (Some(system), Some(sep)) = (fold, &grammar.system_fold_sep)
        {
            out.content(system);
            out.structural(sep);
        }
        let thinking = turn.thinking.as_ref().filter(|_| {
            turn.seat != "system"
                && !closed_rewrite
                && (!grammar.strips_history_thinking || i == last)
        });
        if let Some(thinking) = thinking {
            // A turn's own think block takes the place of the rewrite's
            // empty one.
            let (open, close) = (
                grammar.think_open.as_deref().unwrap_or_default(),
                grammar.think_close.as_deref().unwrap_or_default(),
            );
            out.structural(open);
            out.content(thinking);
            out.structural(close);
            out.content(text);
        } else if let Some(rewrite) = rewrite.filter(|r| r.applies(i, turn, last, last_user)) {
            out.structural(rewrite.extra);
            out.content(text.trim_start_matches('\n'));
        } else {
            out.content(text);
        }
        out.structural(close);
    }

    if let Some(seat) = &scene.gen_seat {
        let wrapper = grammar.seat(seat)?;
        out.structural(&wrapper.open_before);
        out.content(&wrapper.label_text(scene.gen_label.as_deref()));
        out.structural(&wrapper.open_after);
        if seat == "assistant" {
            if scene.gen_thinking {
                let Some(extra) = &grammar.gen_extra_thinking else {
                    return Err(scene_error(format!(
                        "model_type {}: the thinking-mode generation appendix defeated the \
                         template autopsy; render with gen_thinking=False or fall back to the \
                         chat template",
                        grammar.model_type_repr()
                    )));
                };
                out.structural(extra);
            } else {
                out.structural(&grammar.gen_extra);
            }
        }
    }
    Ok(Prompt {
        segments: out.finish(),
        add_special_tokens: false,
    })
}

/// How a render whose turns end on an assistant turn rewrites the assistant
/// turns after its last user turn.
#[derive(Clone, Copy)]
struct Rewrite<'g> {
    extra: &'g str,
    every_turn: bool,
}

impl Rewrite<'_> {
    fn applies(self, i: usize, turn: &Turn, last: usize, last_user: Option<usize>) -> bool {
        turn.seat == "assistant"
            && last_user.is_some_and(|user| i > user)
            && (self.every_turn || i == last)
    }
}

/// The rewrite `scene` takes: `Some` when its turns end on an assistant turn,
/// the render is closed or generates the assistant seat, and the family
/// rewrites that turn; refusing when the autopsy could not recover the
/// rewrite. The template rewrites from the messages alone, so a generation
/// prompt after the turn changes nothing (Qwen 3's `loop.last`, Qwen 3.5's
/// every turn after the last user query). A user-seat generation, which no
/// template renders, leaves the turn as history before a user turn is.
fn assistant_rewrite<'g>(grammar: &'g TurnGrammar, scene: &Scene) -> Result<Option<Rewrite<'g>>> {
    let ends_on_assistant = scene.turns.last().is_some_and(|t| t.seat == "assistant");
    let assistant_side = scene
        .gen_seat
        .as_deref()
        .is_none_or(|seat| seat == "assistant");
    if !(ends_on_assistant && assistant_side && grammar.last_assistant_special) {
        return Ok(None);
    }
    let Some(extra) = &grammar.closed_assistant_extra else {
        return Err(scene_error(format!(
            "model_type {} rewrites an assistant turn that ends the scene in a way the template \
             autopsy could not recover; this shape must render through the chat template",
            grammar.model_type_repr()
        )));
    };
    Ok(Some(Rewrite {
        extra,
        every_turn: grammar.closed_assistant_every_turn,
    }))
}

/// A template-less base model's render: the system prompt, then `Label:
/// text` per turn, blank-line separated, and `Label:` for the generated
/// seat. A turn's label is its cast label (validated, `_` as a space) or its
/// seat, capitalized; thinking is not rendered. The tokenizer adds its
/// special tokens.
pub fn render_markers(scene: &Scene) -> Result<Prompt> {
    let display = |label: Option<&str>, seat: &str| -> Result<String> {
        Ok(match label {
            Some(label) => {
                validate_role(label)?;
                capitalize(&render_role_label(seat, label))
            }
            None => capitalize(seat),
        })
    };
    let mut parts: Vec<String> = scene.system.iter().cloned().collect();
    for turn in &scene.turns {
        parts.push(format!(
            "{}: {}",
            display(turn.label.as_deref(), &turn.seat)?,
            turn.text
        ));
    }
    let mut text = parts.join("\n\n");
    if let Some(seat) = &scene.gen_seat {
        text.push_str(&format!(
            "\n\n{}:",
            display(scene.gen_label.as_deref(), seat)?
        ));
    }
    let segments = if text.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            text,
            special: false,
            thinking: false,
        }]
    };
    Ok(Prompt {
        segments,
        add_special_tokens: true,
    })
}

#[cfg(test)]
mod tests;
