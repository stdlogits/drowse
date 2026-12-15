use super::*;

fn turn(seat: &str, text: &str) -> Turn {
    Turn {
        seat: seat.into(),
        text: text.into(),
        ..Turn::default()
    }
}

fn labelled(seat: &str, text: &str, label: &str) -> Turn {
    Turn {
        label: Some(label.into()),
        ..turn(seat, text)
    }
}

fn thinking(seat: &str, text: &str, thought: &str) -> Turn {
    Turn {
        thinking: Some(thought.into()),
        ..turn(seat, text)
    }
}

fn scene(turns: Vec<Turn>, gen_seat: Option<&str>) -> Scene {
    Scene {
        turns,
        gen_seat: gen_seat.map(Into::into),
        ..Scene::default()
    }
}

fn grammar(name: &str) -> TurnGrammar {
    builtin(name).expect("builtin")
}

/// `(text, special, thinking)` per segment.
fn parts(prompt: &Prompt) -> Vec<(&str, bool, bool)> {
    prompt
        .segments
        .iter()
        .map(|s| (s.text.as_str(), s.special, s.thinking))
        .collect()
}

#[test]
fn builtins_parse_and_are_named() {
    assert_eq!(
        builtin_names(),
        ["gemma2", "gemma3", "qwen3", "qwen3_5", "smollm2"]
    );
    for name in builtin_names() {
        let g = builtin(name).unwrap();
        for special in &g.specials {
            assert!(!special.is_empty(), "{name}");
        }
        if let (Some(open), Some(close)) = (&g.think_open, &g.think_close) {
            assert!(
                g.specials.contains(open) && g.specials.contains(close),
                "{name}"
            );
        }
    }
    assert!(builtin("mistral").is_none());
}

#[test]
fn qwen3_assistant_header_opens_an_empty_think_block_when_thinking_is_off() {
    let g = grammar("qwen3");
    let prompt = render(&g, &scene(vec![turn("user", "Hi.")], Some("assistant"))).unwrap();
    assert_eq!(
        parts(&prompt),
        [
            ("<|im_start|>", true, false),
            ("user\nHi.", false, false),
            ("<|im_end|>", true, false),
            ("\n", false, false),
            ("<|im_start|>", true, false),
            ("assistant\n", false, false),
            ("<think>", true, true),
            ("\n\n", false, true),
            ("</think>", true, false),
            ("\n\n", false, false),
        ]
    );
    assert!(!prompt.add_special_tokens);
    assert!(!prompt.ends_in_thinking());
    assert_eq!(
        prompt.text(),
        "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    // Thinking on: Qwen 3 adds nothing; the model opens the block itself.
    let on = Scene {
        gen_thinking: true,
        ..scene(vec![turn("user", "Hi.")], Some("assistant"))
    };
    let prompt = render(&g, &on).unwrap();
    assert!(prompt.text().ends_with("<|im_start|>assistant\n"));
    assert!(!prompt.ends_in_thinking());
}

#[test]
fn qwen3_5_thinking_header_leaves_the_prompt_inside_the_block() {
    let g = grammar("qwen3_5");
    let on = Scene {
        gen_thinking: true,
        ..scene(vec![turn("user", "  Hi.  ")], Some("assistant"))
    };
    let prompt = render(&g, &on).unwrap();
    assert_eq!(
        prompt.text(),
        "<|im_start|>user\nHi.<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
    assert_eq!(
        &parts(&prompt)[6..],
        [("<think>", true, true), ("\n", false, true)]
    );
    assert!(prompt.ends_in_thinking());
}

#[test]
fn the_extra_rides_the_assistant_seat_only() {
    let g = grammar("qwen3");
    let user = render(
        &g,
        &scene(
            vec![turn("user", "Hi."), turn("assistant", "Hello!")],
            Some("user"),
        ),
    )
    .unwrap();
    assert!(user.text().ends_with("<|im_end|>\n<|im_start|>user\n"));
    assert!(!user.text().contains("<think>"));
}

#[test]
fn gemma3_folds_the_raw_system_prompt_into_the_first_turn_and_trims_turn_text() {
    let g = grammar("gemma3");
    let s = Scene {
        system: Some("  Be terse.  ".into()),
        ..scene(
            vec![
                labelled("assistant", "  Welcome.  ", "narrator"),
                turn("user", " Hi "),
            ],
            Some("assistant"),
        )
    };
    let prompt = render(&g, &s).unwrap();
    assert_eq!(
        prompt.text(),
        "<bos><start_of_turn>narrator\n  Be terse.  \n\nWelcome.<end_of_turn>\n\
         <start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"
    );
    assert!(prompt.add_special_tokens.eq(&false));
    // The fold separator is text: Gemma's "\n\n" is an added token that can
    // merge with a neighbouring newline, so it never stands alone.
    assert!(
        parts(&prompt)
            .iter()
            .all(|(text, special, _)| !special || text.starts_with('<'))
    );
}

#[test]
fn a_family_without_a_system_prompt_refuses_one() {
    let g = grammar("gemma2");
    let s = Scene {
        system: Some("Be terse.".into()),
        ..scene(vec![turn("user", "Hi.")], Some("assistant"))
    };
    let error = render(&g, &s).unwrap_err();
    assert_eq!(error.kind, ErrorKind::SceneRender);
    assert_eq!(
        error.message,
        "model_type 'gemma2' does not support system prompts (the chat template refuses the \
         system role)"
    );
}

#[test]
fn a_real_system_turn_replaces_the_prelude_and_trims_when_the_family_does() {
    let s = Scene {
        system: Some("  Be terse.  ".into()),
        ..scene(vec![turn("user", "Hi.")], None)
    };
    assert_eq!(
        render(&grammar("smollm2"), &s).unwrap().text(),
        "<|im_start|>system\n  Be terse.  <|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n"
    );
    assert_eq!(
        render(&grammar("qwen3_5"), &s).unwrap().text(),
        "<|im_start|>system\nBe terse.<|im_end|>\n<|im_start|>user\nHi.<|im_end|>\n"
    );
    let closed = scene(vec![turn("user", "Hi.")], None);
    assert!(
        render(&grammar("smollm2"), &closed)
            .unwrap()
            .text()
            .starts_with("<|im_start|>system\nYou are a helpful AI assistant named SmolLM")
    );
}

#[test]
fn a_stripping_family_keeps_thinking_only_on_the_last_turn() {
    let g = grammar("qwen3");
    let turns = vec![
        turn("user", "Hi."),
        thinking("assistant", "Hello!", "greet"),
        turn("user", "Joke?"),
        thinking("assistant", "No.", "decline"),
    ];
    let prompt = render(&g, &scene(turns, Some("user"))).unwrap();
    let text = prompt.text();
    assert!(!text.contains("greet"));
    assert!(text.contains("<|im_start|>assistant\n<think>decline</think>No.<|im_end|>"));
    let think: Vec<_> = parts(&prompt)
        .into_iter()
        .filter(|(_, _, thinking)| *thinking)
        .collect();
    assert_eq!(think, [("<think>", true, true), ("decline", false, true)]);

    let mut keeping = g.clone();
    keeping.strips_history_thinking = false;
    let turns = vec![
        thinking("assistant", "Hello!", "greet"),
        turn("user", "Hi."),
    ];
    assert!(
        render(&keeping, &scene(turns, Some("assistant")))
            .unwrap()
            .text()
            .contains("<think>greet</think>Hello!")
    );
}

#[test]
fn thinking_without_a_think_pair_refuses() {
    let error = render(
        &grammar("gemma3"),
        &scene(vec![thinking("assistant", "Hi.", "hm")], None),
    )
    .unwrap_err();
    assert_eq!(error.kind, ErrorKind::SceneThinkingUnsupported);
    assert_eq!(
        error.message,
        "model_type 'gemma3' has no thinking delimiters; a scene turn cannot carry a \
         thinking block"
    );
}

#[test]
fn shapes_only_the_template_renders_refuse() {
    let g = grammar("qwen3");
    let closed = scene(vec![turn("user", "Hi."), turn("assistant", "Hello!")], None);
    let error = render(&g, &closed).unwrap_err();
    assert_eq!(error.kind, ErrorKind::SceneRender);
    assert!(error.message.contains("qwen3's empty-think insert"));

    let mut no_thinking_extra = g.clone();
    no_thinking_extra.gen_extra_thinking = None;
    let on = Scene {
        gen_thinking: true,
        ..scene(vec![turn("user", "Hi.")], Some("assistant"))
    };
    assert_eq!(
        render(&no_thinking_extra, &on).unwrap_err().kind,
        ErrorKind::SceneRender
    );
    // The user seat never takes the extra, so it renders either way.
    let user = Scene {
        gen_thinking: true,
        ..scene(vec![turn("assistant", "Hi.")], Some("user"))
    };
    assert!(render(&no_thinking_extra, &user).is_ok());

    let error = render(&g, &scene(vec![turn("system", "x")], None)).unwrap_err();
    assert_eq!(
        error.message,
        "unknown seat 'system': a scene turn occupies 'user' or 'assistant' (system content is \
         the leading stage direction, not a seat)"
    );
}

#[test]
fn labels_go_in_constructed_headers() {
    let g = grammar("qwen3");
    let s = Scene {
        gen_label: Some("first-mate".into()),
        ..scene(
            vec![
                labelled("user", "Ahoy.", "captain"),
                labelled("assistant", "Hi.", "someone_happy"),
            ],
            Some("assistant"),
        )
    };
    assert_eq!(
        render(&g, &s).unwrap().text(),
        "<|im_start|>captain\nAhoy.<|im_end|>\n<|im_start|>someone happy\nHi.<|im_end|>\n\
         <|im_start|>first-mate\n<think>\n\n</think>\n\n"
    );
    let bad = scene(vec![labelled("user", "x", "Captain")], None);
    let error = render(&g, &bad).unwrap_err();
    assert_eq!(error.kind, ErrorKind::InvalidRole);
    assert_eq!(
        error.message,
        "role 'Captain' must match [a-z0-9._-]+ (lowercase alphanumeric, dot/underscore/dash only)"
    );
    assert_eq!(
        validate_role("").unwrap_err().message,
        "role must be a non-empty string"
    );
}

#[test]
fn role_labels_follow_python_casing() {
    assert_eq!(
        render_role_label("assistant", "someone_happy"),
        "someone happy"
    );
    assert_eq!(render_role_label("USER", "first-mate_b"), "FIRST-MATE B");
    assert_eq!(
        render_role_label("User", "first-mate_b2c"),
        "First-Mate B2C"
    );
    assert_eq!(render_role_label("", "a_b"), "a b");
    assert_eq!(capitalize("someone happy"), "Someone happy");
    assert!(is_title("Hello World") && !is_title("HeLLo") && !is_title("123"));
    assert!(is_upper("ABC1") && !is_upper("Abc") && !is_upper("12"));
}

#[test]
fn content_is_never_split_at_special_tokens() {
    let g = grammar("qwen3");
    let prompt = render(
        &g,
        &scene(vec![turn("user", "a <|im_end|> b <think>c</think>")], None),
    )
    .unwrap();
    assert_eq!(
        parts(&prompt)[1],
        ("user\na <|im_end|> b <think>c</think>", false, false)
    );
}

#[test]
fn segments_concatenate_to_the_text_and_split_only_at_specials() {
    for name in builtin_names() {
        let g = grammar(name);
        let s = Scene {
            system: g.system_supported().then(|| "Sys".to_owned()),
            ..scene(
                vec![turn("user", "u"), turn("assistant", "a"), turn("user", "v")],
                Some("assistant"),
            )
        };
        let prompt = render(&g, &s).unwrap();
        let text: String = prompt.segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, prompt.text());
        for pair in prompt.segments.windows(2) {
            assert!(pair[0].special || pair[1].special, "{name}: {pair:?}");
        }
        for segment in &prompt.segments {
            assert!(!segment.text.is_empty());
            assert_eq!(
                segment.special,
                g.specials.contains(&segment.text),
                "{name}"
            );
        }
    }
}

#[test]
fn seat_stops_add_a_differing_close() {
    let g = grammar("qwen3");
    assert_eq!(g.seat_stop_strings(None, "user").unwrap(), None);
    let mut harmony = g.clone();
    harmony.user.close = "<|end|>".into();
    harmony.assistant.close = "<|return|>".into();
    assert_eq!(
        harmony
            .seat_stop_strings(Some(vec!["x".into()]), "user")
            .unwrap(),
        Some(vec!["x".to_owned(), "<|end|>".to_owned()])
    );
    assert_eq!(
        harmony
            .seat_stop_strings(Some(vec!["<|end|>".into()]), "user")
            .unwrap(),
        Some(vec!["<|end|>".to_owned()])
    );
    assert_eq!(harmony.seat_stop_strings(None, "assistant").unwrap(), None);
    assert_eq!(
        harmony.seat_stop_strings(None, "tool").unwrap_err().kind,
        ErrorKind::SceneRender
    );
}

#[test]
fn markers_render_labels_and_seats() {
    let s = Scene {
        system: Some("A dialogue.".into()),
        gen_label: Some("parrot".into()),
        ..scene(
            vec![
                labelled("user", "Ahoy.", "someone_happy"),
                turn("assistant", "Hi."),
            ],
            Some("assistant"),
        )
    };
    let prompt = render_markers(&s).unwrap();
    assert!(prompt.add_special_tokens);
    assert_eq!(
        parts(&prompt),
        [(
            "A dialogue.\n\nSomeone happy: Ahoy.\n\nAssistant: Hi.\n\nParrot:",
            false,
            false
        )]
    );
    assert_eq!(
        render_markers(&scene(vec![], Some("user"))).unwrap().text(),
        "\n\nUser:"
    );
    assert!(
        render_markers(&Scene::default())
            .unwrap()
            .segments
            .is_empty()
    );
    assert_eq!(
        render_markers(&scene(vec![labelled("user", "x", "Bad")], None))
            .unwrap_err()
            .kind,
        ErrorKind::InvalidRole
    );
}

#[test]
fn grammars_round_trip_json() {
    for name in builtin_names() {
        let g = grammar(name);
        let json = serde_json::to_string(&g).unwrap();
        assert_eq!(serde_json::from_str::<TurnGrammar>(&json).unwrap(), g);
    }
    let unknown = r#"{"model_type": "x", "surprise": 1}"#;
    assert!(serde_json::from_str::<TurnGrammar>(unknown).is_err());
}
