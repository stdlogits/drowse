//! The built-in grammars: the chat families drowse.ai runs, as data, for a
//! host that has no template engine to autopsy a chat template with.
//!
//! Each is what drowse's template autopsy derives from the family's chat
//! template, `specials` included (`model_type` is the entry's name, which
//! error text quotes); `tests/generation/test_prompt_goldens.py` re-derives
//! every entry from a cached tokenizer of the family and asserts they agree.
//! They are Rust rather than JSON so the wasm build carries no JSON parser. A
//! family absent here can still render in the browser from a grammar Python
//! exports (`TurnGrammar.to_json()` after autopsy and validation); without
//! one the host has no chat renderer for it.

use super::{SeatWrapper, SystemShape, TurnGrammar};

/// The built-in grammars' names, sorted.
const NAMES: [&str; 5] = ["gemma2", "gemma3", "qwen3", "qwen3_5", "smollm2"];

fn s(text: &str) -> String {
    text.to_owned()
}

fn seat(open_before: &str, close: &str, label: &str) -> SeatWrapper {
    SeatWrapper {
        open_before: s(open_before),
        open_after: s("\n"),
        close: s(close),
        label: s(label),
    }
}

/// Gemma 2 and 3: `<start_of_turn>{label}\n…<end_of_turn>\n`, the assistant
/// labelled `model`, a BOS prelude and trimmed turn text, a later system turn
/// labelled `system`. Gemma 3 folds a leading system prompt into the first
/// turn; Gemma 2 refuses one.
fn gemma(name: &str, fold: bool) -> TurnGrammar {
    TurnGrammar {
        model_type: s(name),
        prelude: s("<bos>"),
        user: seat("<start_of_turn>", "<end_of_turn>\n", "user"),
        assistant: seat("<start_of_turn>", "<end_of_turn>\n", "model"),
        system: None,
        system_fold_sep: fold.then(|| s("\n\n")),
        gen_extra: String::new(),
        gen_extra_thinking: Some(String::new()),
        think_open: None,
        think_close: None,
        strips_history_thinking: false,
        content_trim: true,
        system_trim: false,
        last_assistant_special: false,
        closed_assistant_extra: None,
        closed_assistant_every_turn: false,
        mid_system: Some(SystemShape {
            before: s("<start_of_turn>system\n"),
            after: s("<end_of_turn>\n"),
        }),
        specials: vec![s("<bos>"), s("<end_of_turn>"), s("<start_of_turn>")],
    }
}

/// ChatML (`<|im_start|>{label}\n…<|im_end|>\n`) with a real system turn,
/// leading or later.
fn chatml(name: &str, prelude: &str) -> TurnGrammar {
    let system = SystemShape {
        before: s("<|im_start|>system\n"),
        after: s("<|im_end|>\n"),
    };
    TurnGrammar {
        model_type: s(name),
        prelude: s(prelude),
        user: seat("<|im_start|>", "<|im_end|>\n", "user"),
        assistant: seat("<|im_start|>", "<|im_end|>\n", "assistant"),
        system: Some(system.clone()),
        system_fold_sep: None,
        gen_extra: String::new(),
        gen_extra_thinking: Some(String::new()),
        think_open: None,
        think_close: None,
        strips_history_thinking: false,
        content_trim: false,
        system_trim: false,
        last_assistant_special: false,
        closed_assistant_extra: None,
        closed_assistant_every_turn: false,
        mid_system: Some(system),
        specials: vec![s("<|im_end|>"), s("<|im_start|>")],
    }
}

/// Qwen 3 and 3.5: ChatML with the think pair, history thinking stripped,
/// an empty think block opening the assistant header with thinking off,
/// and the same block on a closed render's assistant turns after its last
/// user turn. With thinking on, Qwen 3 adds nothing and Qwen 3.5 opens the
/// block. Qwen 3 rewrites only the final assistant turn and takes a later
/// system turn; Qwen 3.5 rewrites every one after the last user turn,
/// refuses a later system turn, and trims.
fn qwen(name: &str, thinking_extra: &str, v3_5: bool) -> TurnGrammar {
    let base = chatml(name, "");
    TurnGrammar {
        gen_extra: s("<think>\n\n</think>\n\n"),
        gen_extra_thinking: Some(s(thinking_extra)),
        think_open: Some(s("<think>")),
        think_close: Some(s("</think>")),
        strips_history_thinking: true,
        content_trim: v3_5,
        system_trim: v3_5,
        last_assistant_special: true,
        closed_assistant_extra: Some(s("<think>\n\n</think>\n\n")),
        closed_assistant_every_turn: v3_5,
        mid_system: if v3_5 { None } else { base.mid_system.clone() },
        specials: vec![
            s("</think>"),
            s("<think>"),
            s("<|im_end|>"),
            s("<|im_start|>"),
        ],
        ..base
    }
}

/// The built-in grammar called `name` (`gemma2`, `gemma3`, `qwen3`,
/// `qwen3_5`, `smollm2`).
pub fn builtin(name: &str) -> Option<TurnGrammar> {
    Some(match name {
        "gemma2" => gemma(name, false),
        "gemma3" => gemma(name, true),
        "qwen3" => qwen(name, "", false),
        "qwen3_5" => qwen(name, "<think>\n", true),
        "smollm2" => chatml(
            name,
            "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by \
             Hugging Face<|im_end|>\n",
        ),
        _ => return None,
    })
}

/// The built-in grammars' names, sorted.
pub fn builtin_names() -> Vec<&'static str> {
    NAMES.to_vec()
}
