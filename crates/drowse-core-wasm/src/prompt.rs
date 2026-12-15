//! The prompt renderer for the browser: `renderPrompt` stitches a scene
//! through a chat family's turn grammar into segments drowse.ai tokenizes,
//! as `drowse._core.TurnGrammar.render` does for Python
//! (`crates/drowse-core-py/src/prompt.rs`).
//!
//! A grammar is a plain object with Python's field names, the JSON
//! `TurnGrammar.to_json()` writes; `builtinGrammar(name)` returns the ones
//! drowse-core builds in. A prompt's `segments` concatenate to the whole
//! text; a `special` segment is one special token, resolved by vocabulary
//! lookup, and every other segment is text the tokenizer encodes on its own
//! (`addSpecialTokens` says whether the tokenizer adds its BOS in front).
//! A segment's `thinking` is the thinking-section state after it, so a
//! prefill split where the flag changes runs `<think>` under thinking and
//! `</think>` out of it, and the last segment's flag is where decode starts.
//! `crates/drowse-core-wasm/tests/prompt_render.mjs` pins these to the
//! Python binding's.

use drowse_core::prompt::{self, Prompt, Scene, Segment, Turn, TurnGrammar};
use js_sys::{Array, Reflect};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use crate::values::{is_absent, known_keys};
use crate::{JsResult, core, from_js, to_js, type_error};

#[wasm_bindgen(typescript_custom_section)]
const TYPES: &'static str = r#"
/** The text a family wraps around one seat's turn: `open_before + label + open_after`, content, `close`. */
export interface SeatWrapper { open_before: string; open_after: string; close: string; label: string }
/** One chat family's turn segments, with Python's field names (`TurnGrammar.to_json()`). */
export interface TurnGrammar {
  model_type: string; prelude: string; user: SeatWrapper; assistant: SeatWrapper;
  system: { before: string; after: string } | null; system_fold_sep: string | null;
  gen_extra: string; gen_extra_thinking: string | null; think_open: string | null; think_close: string | null;
  strips_history_thinking: boolean; content_trim: boolean; system_trim: boolean;
  last_assistant_special: boolean; closed_assistant_extra?: string | null;
  closed_assistant_every_turn?: boolean; mid_system?: { before: string; after: string } | null;
  specials?: string[];
}
/** One turn: `seat` is "user", "assistant" or, after the first turn, "system" (a marker render takes any role); `label` a role slug. */
export interface SceneTurn { seat: string; text: string; label?: string | null; thinking?: string | null }
/** A conversation to render; no `genSeat` renders a closed transcript. */
export interface Scene {
  turns: SceneTurn[]; system?: string | null; genSeat?: string | null; genLabel?: string | null;
  genThinking?: boolean;
}
/** A run of the prompt: one special token, or text; `thinking` is the state after it. */
export interface PromptSegment { text: string; special: boolean; thinking: boolean }
export interface Prompt { segments: PromptSegment[]; addSpecialTokens: boolean }
"#;

const GRAMMAR_KEYS: [&str; 18] = [
    "model_type",
    "prelude",
    "user",
    "assistant",
    "system",
    "system_fold_sep",
    "gen_extra",
    "gen_extra_thinking",
    "think_open",
    "think_close",
    "strips_history_thinking",
    "content_trim",
    "system_trim",
    "last_assistant_special",
    "closed_assistant_extra",
    "closed_assistant_every_turn",
    "mid_system",
    "specials",
];
const SEAT_KEYS: [&str; 4] = ["open_before", "open_after", "close", "label"];
const SCENE_KEYS: [&str; 5] = ["turns", "system", "genSeat", "genLabel", "genThinking"];
const TURN_KEYS: [&str; 4] = ["seat", "text", "label", "thinking"];

fn get(obj: &JsValue, key: &str) -> JsResult<JsValue> {
    Reflect::get(obj, &JsValue::from_str(key))
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SceneIn {
    turns: Vec<Turn>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    gen_seat: Option<String>,
    #[serde(default)]
    gen_label: Option<String>,
    #[serde(default)]
    gen_thinking: Option<bool>,
}

/// A scene object, refusing a key outside the scene's and the turns' (serde
/// would skip a misspelt `gen_seat` and render a closed transcript).
fn scene_in(value: JsValue) -> JsResult<Scene> {
    known_keys(&value, &SCENE_KEYS, "scene")?;
    let turns = get(&value, "turns")?;
    if !Array::is_array(&turns) {
        return Err(type_error("scene: turns must be an array"));
    }
    for turn in Array::from(&turns).iter() {
        known_keys(&turn, &TURN_KEYS, "scene turn")?;
    }
    let scene: SceneIn = from_js(value, "scene")?;
    Ok(Scene {
        turns: scene.turns,
        system: scene.system,
        gen_seat: scene.gen_seat,
        gen_label: scene.gen_label,
        gen_thinking: scene.gen_thinking.unwrap_or(false),
    })
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PromptOut<'a> {
    segments: &'a [Segment],
    add_special_tokens: bool,
}

fn prompt_out(prompt: &Prompt) -> JsResult<JsValue> {
    to_js(&PromptOut {
        segments: &prompt.segments,
        add_special_tokens: prompt.add_special_tokens,
    })
}

fn grammar_in(value: JsValue) -> JsResult<TurnGrammar> {
    known_keys(&value, &GRAMMAR_KEYS, "grammar")?;
    for seat in ["user", "assistant"] {
        known_keys(&get(&value, seat)?, &SEAT_KEYS, "grammar seat")?;
    }
    for (key, what) in [
        ("system", "grammar system"),
        ("mid_system", "grammar mid_system"),
    ] {
        let shape = get(&value, key)?;
        if !is_absent(&shape) {
            known_keys(&shape, &["before", "after"], what)?;
        }
    }
    let grammar: TurnGrammar = from_js(value, "grammar")?;
    core(grammar.check())?;
    Ok(grammar)
}

/// The built-in grammar called `name` (`gemma2`, `gemma3`, `qwen3`,
/// `qwen3_5`, `smollm2`), or `null`.
#[wasm_bindgen(js_name = builtinGrammar, unchecked_return_type = "TurnGrammar | null")]
pub fn builtin_grammar(name: &str) -> JsResult<JsValue> {
    match prompt::builtin(name) {
        Some(grammar) => to_js(&grammar),
        None => Ok(JsValue::NULL),
    }
}

/// The built-in grammars' names, sorted.
#[wasm_bindgen(js_name = builtinGrammarNames, unchecked_return_type = "string[]")]
pub fn builtin_grammar_names() -> JsResult<JsValue> {
    to_js(&prompt::builtin_names())
}

/// Stitch `scene` through `grammar`. Throws `SceneRenderError`,
/// `SceneThinkingUnsupportedError` or `InvalidRoleError` as Python raises
/// them.
#[wasm_bindgen(js_name = renderPrompt, unchecked_return_type = "Prompt")]
pub fn render_prompt(
    #[wasm_bindgen(unchecked_param_type = "TurnGrammar")] grammar: JsValue,
    #[wasm_bindgen(unchecked_param_type = "Scene")] scene: JsValue,
) -> JsResult<JsValue> {
    let grammar = grammar_in(grammar)?;
    prompt_out(&core(prompt::render(&grammar, &scene_in(scene)?))?)
}

/// A template-less base model's `Label: text` render (`genThinking` is
/// ignored: a marker render has no thinking section).
#[wasm_bindgen(js_name = renderMarkers, unchecked_return_type = "Prompt")]
pub fn render_markers(
    #[wasm_bindgen(unchecked_param_type = "Scene")] scene: JsValue,
) -> JsResult<JsValue> {
    prompt_out(&core(prompt::render_markers(&scene_in(scene)?))?)
}

/// What generating into `genSeat` stops on: `stop` plus that seat's close
/// when it differs from the assistant's.
#[wasm_bindgen(js_name = seatStopStrings, unchecked_return_type = "string[] | null")]
pub fn seat_stop_strings(
    #[wasm_bindgen(unchecked_param_type = "TurnGrammar")] grammar: JsValue,
    stop: Option<Vec<String>>,
    gen_seat: &str,
) -> JsResult<JsValue> {
    let grammar = grammar_in(grammar)?;
    to_js(&core(grammar.seat_stop_strings(stop, gen_seat))?)
}

/// Throw `InvalidRoleError` unless `role` is a role slug, `[a-z0-9._-]+`.
#[wasm_bindgen(js_name = validateRole)]
pub fn validate_role(role: &str) -> JsResult<()> {
    core(prompt::validate_role(role))
}

/// The header text for a role slug: `_` as a space, cased like `caseFrom`.
#[wasm_bindgen(js_name = renderRoleLabel)]
pub fn render_role_label(case_from: &str, role: &str) -> String {
    prompt::render_role_label(case_from, role)
}
