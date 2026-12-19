use std::collections::HashSet;

use proptest::prelude::*;

use super::*;
use crate::error::ErrorKind;
use crate::ir::{Cmp, Control, Entry, LayerScope, Position, ProjOp, Term};
use crate::naming::{UnitKind, UnitRef};
use crate::selectors::{ManifoldEntry, SelectorIndex, StaticAtoms};

fn installed() -> StaticAtoms {
    let entry = |ns: &str, name: &str, fit: &str, labels: &[&str]| ManifoldEntry {
        namespace: ns.into(),
        name: name.into(),
        fit_mode: fit.into(),
        labels: labels.iter().map(|s| s.to_string()).collect(),
    };
    StaticAtoms {
        index: SelectorIndex::new(vec![
            entry("default", "formal.casual", "pca", &["formal", "casual"]),
            entry("default", "personas", "pca", &["pirate", "wizard", "sage"]),
        ]),
        profile_names: HashSet::new(),
    }
}

fn parse(text: &str) -> Steering {
    parse_expr(text, None, &mut StaticAtoms::default()).unwrap()
}

fn error(text: &str) -> crate::CoreError {
    parse_expr(text, None, &mut StaticAtoms::default()).unwrap_err()
}

fn roundtrip(text: &str) -> String {
    format_expr(&parse(text)).unwrap()
}

#[test]
fn plain_terms_merge_and_default() {
    let s = parse("x + 0.25 x - y@both");
    assert_eq!(
        s.get("x"),
        Some(&Term::Vector {
            coeff: 0.75,
            control: None
        })
    );
    assert_eq!(
        s.get("y"),
        Some(&Term::Vector {
            coeff: -0.5,
            control: None
        })
    );
    assert_eq!(roundtrip("0.5 x@prompt"), "0.5 x@before");
    assert_eq!(roundtrip("0.5 x@generated"), "0.5 x@response");
    assert_eq!(
        error("x + x@response").message,
        "concept 'x' appears with conflicting triggers; merge triggers explicitly or split into \
         separate Steering entries"
    );
}

#[test]
fn atoms_canonicalize() {
    let s = parse("0.5 High-Context + 0.5 alice/Foo_Bar:sae + jlens/Paris + slens/#12 + sae/7");
    let keys: Vec<&str> = s.terms.iter().map(|e| e.key.as_str()).collect();
    assert_eq!(
        keys,
        [
            "high_context",
            "alice/foo_bar:sae",
            "jlens/Paris",
            "slens/#12",
            "sae/7"
        ]
    );
    assert_eq!(
        error("0.5 a:weird").kind,
        ErrorKind::Selector,
        "an unknown variant is a selector error"
    );
}

#[test]
fn bare_atoms_climb_the_ladder() {
    let mut atoms = installed();
    let s = parse_expr("0.4 pirate + formal.casual", None, &mut atoms).unwrap();
    let keys: Vec<&str> = s.terms.iter().map(|e| e.key.as_str()).collect();
    assert_eq!(
        keys,
        ["default/personas%pirate", "default/formal.casual%formal"]
    );
    atoms.profile_names.insert("formal.casual".into());
    let s = parse_expr("formal.casual", None, &mut atoms).unwrap();
    assert_eq!(s.terms[0].key, "formal.casual");
    let s = parse_expr("0.6,0.3 pirate", None, &mut atoms).unwrap();
    assert!(matches!(
        s.terms[0].term,
        Term::Manifold { along, onto, .. } if along == 0.6 && onto == 0.3
    ));
}

#[test]
fn ablations_projections_and_units() {
    let s = parse("!a + 0.5 !b{4,5}@response - !L08/mlp0344 + 0.3 a~b - 0.2 c|d{workspace}");
    assert_eq!(
        s.get("!a"),
        Some(&Term::Ablation {
            coeff: 1.0,
            control: Control::BOTH,
            target: "a".into(),
            layers: LayerScope::Fitted
        })
    );
    assert!(s.get("!b{4-5}").is_some());
    assert_eq!(
        s.get("!L8/mlp344"),
        Some(&Term::UnitAblation {
            unit: UnitRef {
                kind: UnitKind::Mlp,
                layer: 8,
                index: 344,
                deltanet: false,
            },
            coeff: -1.0,
            control: Control::BOTH
        })
    );
    assert!(matches!(
        s.get("c|d{workspace}"),
        Some(Term::Projected { operator: ProjOp::Remove, coeff, .. }) if *coeff == -0.2
    ));
    assert_eq!(
        format_expr(&s).unwrap(),
        "!a + 0.5 !b{4-5}@response - !L8/mlp344 + 0.3 a~b - 0.2 c|d{workspace}"
    );
}

#[test]
fn triggers_round_trip() {
    for text in [
        "0.5 x@first:5",
        "0.5 x@after:3",
        "0.5 x@after",
        "0.5 x@thinking",
        "0.5 x@when:angry.calm>0.4",
        "0.5 x@when:default/emotions@happy>-1.5",
        "0.5 x@after&when:p[3]<=0",
        "0.5 x@both&when:L8/mlp344>=-0.5",
        "0.5 x@first:16&when:jlens/#12<0.05",
        "0.5 x@when:m:fraction>0.3",
        "0.5 x@when:m~a>0.3",
    ] {
        assert_eq!(roundtrip(text), text);
    }
    assert_eq!(roundtrip("x@when:a>-0"), "0.5 x@when:a>-0");
}

#[test]
fn positions() {
    let s = parse("-0.6,0.3 m%0.3,-0.8{2-3}@response");
    assert_eq!(
        s.terms[0],
        Entry {
            key: "m%0.3,-0.8{2-3}".into(),
            term: Term::Manifold {
                along: -0.6,
                onto: -0.3,
                control: Control::GENERATED_ONLY,
                manifold: "m".into(),
                position: Position::Coords(vec![0.3, -0.8]),
                layers: LayerScope::Indices(vec![2, 3])
            }
        }
    );
    assert_eq!(
        format_expr(&s).unwrap(),
        "-0.6,0.3 m%0.3,-0.8{2-3}@response"
    );
    assert!(error("m%0.1234561 + m%0.1234562").message.contains(
        "names two positions that agree to six significant digits (0.1234561 and 0.1234562)"
    ));
}

#[test]
fn errors_point_at_columns() {
    let cases: &[(&str, &str, Option<usize>)] = &[
        ("", "empty steering expression", None),
        ("0.5 a-0.3 b", "unexpected token NUM (0.3)", Some(7)),
        ("a b", "unexpected identifier 'b'", Some(2)),
        (
            "x{4-8,6}",
            "layer clause: layer 6 is named twice in '4-8,6'",
            Some(6),
        ),
        ("x{}", "empty layer clause", Some(1)),
        (
            "x{sample}",
            "layer clause: unknown layer mode 'sample'",
            Some(2),
        ),
        ("x{4}{5}", "a term takes one layer clause", Some(4)),
        ("x@response{4}", "the layer clause goes before", Some(10)),
        (
            "L8/mlp344{4}",
            "a unit ('L8/…') carries its own layer",
            Some(9),
        ),
        (
            "0.5 L20/Q3",
            "a head has no single write direction; silence it with !L20/Q3",
            Some(4),
        ),
        (
            "L8/Mlp344",
            "'L8/Mlp344' names no unit; write L<layer>/",
            Some(3),
        ),
        ("L21/QK9", "'L21/QK9' names no unit", Some(4)),
        (
            "L8/mlp344.x",
            "'L8/mlp344' is a whole unit and takes no '.'",
            Some(9),
        ),
        ("L8/mlp344~a", "a unit ('L8/mlp344', 'L20/Q17', …)", Some(9)),
        (
            "jlens/a:raw",
            "'jlens/' atoms name instrument units and take no ':raw' variant",
            Some(8),
        ),
        (
            "jlens/# 12",
            "token id must follow '#' with no space",
            Some(8),
        ),
        ("x@first", "trigger '@first' requires ':'", Some(2)),
        (
            "x@first:2.5",
            "trigger '@first:' takes a non-negative integer token count, got '2.5'",
            Some(8),
        ),
        (
            "x@nope",
            "unknown trigger '@nope'; valid: after, before, both, generated, prompt, response, thinking;",
            Some(2),
        ),
        ("x@when:a=1", "unexpected character '='", Some(8)),
        (
            "x@when:a",
            "expected comparison op (>, >=, <, <=) in '@when:' clause, got EOF ('')",
            Some(8),
        ),
        (
            "x@when:L8/mlp344:fraction>1",
            "a unit probe ('L8/mlp344') is one scalar and takes no channel suffix (':')",
            Some(16),
        ),
        (
            "x@when:m:frac>1",
            "unknown manifold gate channel 'm:frac'",
            Some(9),
        ),
        (
            "x@after&first:3",
            "a compound trigger's second clause must be a probe gate",
            Some(8),
        ),
        (
            "0.1,0.2,0.3 m%x",
            "at most 2 comma-separated values",
            Some(8),
        ),
        (
            "0.1,0.2 x",
            "comma-separated coefficients are only valid",
            None,
        ),
        ("!m%0.5", MANIFOLD_COMPOSE_MSG, None),
        ("m%0.5~a", MANIFOLD_COMPOSE_MSG, Some(5)),
        ("a~b|c", "chained projection is not allowed", Some(3)),
        (
            "!a~b",
            "ablation does not compose with projection operators",
            None,
        ),
        ("'a'", "quoted identifiers are not supported", Some(0)),
        (
            "x@when:p[1.5]>0",
            "coordinate index must be a non-negative integer, got '1.5'",
            Some(9),
        ),
        (
            "sae/1.5",
            "SAE feature id must be a non-negative integer",
            Some(4),
        ),
        ("x{4", "unterminated layer clause", Some(1)),
        ("x + * y", "expected IDENT, got STAR ('*')", Some(4)),
    ];
    for &(text, needle, col) in cases {
        let err = error(text);
        assert_eq!(err.kind, ErrorKind::SteeringExpr, "{text}");
        assert!(
            err.message.contains(needle),
            "{text}: {:?} lacks {needle:?}",
            err.message
        );
        assert_eq!(err.col, col, "{text}: {}", err.message);
    }
}

#[test]
fn hand_built_controls_without_a_form_refuse() {
    let control = Control {
        first_n: Some(3),
        after_n: Some(1),
        ..Control::GENERATED_ONLY
    };
    let steering = Steering::new(vec![Entry {
        key: "x".into(),
        term: Term::Vector {
            coeff: 0.5,
            control: Some(control),
        },
    }]);
    let err = format_expr(&steering).unwrap_err();
    assert!(err.message.starts_with(
        "trigger Trigger(prompt=False, generated=True, thinking=True, response=True, first_n=3, \
         after_n=1, gate=None) has no steering-expression form"
    ));
}

#[test]
fn referenced_selectors_skip_positions() {
    assert_eq!(
        referenced_selectors("0.5 alice/a:sae{3} + b~c + m%x + !jlens/T").unwrap(),
        vec![
            (Some("alice".into()), "a".into(), "sae".into()),
            (None, "b".into(), "raw".into()),
            (None, "c".into(), "raw".into()),
            (Some("jlens".into()), "T".into(), "raw".into()),
        ]
    );
    assert!(referenced_selectors(" ").unwrap().is_empty());
}

#[test]
fn parts_describe_each_term() {
    let s = parse("0.4 a~b{2}@after:4&when:jlens/storm>0.1");
    let parts = term_parts(&s).unwrap();
    let p = &parts[0];
    assert_eq!(p.text, "0.4 a~b{2}@after:4&when:jlens/storm>0.1");
    assert_eq!(p.op, TermOp::Project);
    assert_eq!(p.trigger.as_deref(), Some("after:4&when:jlens/storm>0.1"));
    assert_eq!(p.phase, None);
    assert_eq!(p.after_n, Some(4));
    assert_eq!(p.gate.as_ref().map(|g| g.op), Some(Cmp::Gt));
    assert_eq!(p.layers, LayerScope::Indices(vec![2]));
}

// --- parse(format(x)) == x over generated IR ---------------------------------

/// A coefficient `%g` writes exactly: at most six significant digits.
fn g_exact() -> impl Strategy<Value = f64> {
    (0u32..1_000_000, -7i32..7, any::<bool>()).prop_map(|(m, e, neg)| {
        let v: f64 = format!("{m}e{e}").parse().unwrap();
        if neg { -v } else { v }
    })
}

fn ident() -> impl Strategy<Value = String> {
    "[a-z][a-z0-9_]{0,6}".prop_filter("not a reserved word", |s| {
        !crate::naming::is_reserved_namespace(s)
    })
}

fn slug_name() -> impl Strategy<Value = String> {
    "[a-z][a-z0-9]{0,5}(_[a-z0-9]{1,3})?"
}

fn variant() -> impl Strategy<Value = String> {
    prop_oneof![
        3 => Just("raw".to_owned()),
        1 => Just("sae".to_owned()),
        1 => "role-[a-z0-9]{1,4}",
    ]
}

/// A resolved vector key without its clause: a concept (bare or
/// namespaced, maybe bipolar, maybe a variant) or an instrument atom.
fn vector_key(pushable_units: bool) -> impl Strategy<Value = String> {
    let concept = (
        prop::option::of(ident()),
        slug_name(),
        prop::option::of(slug_name()),
        variant(),
    )
        .prop_map(|(ns, a, b, v)| {
            let mut key = match b {
                Some(b) => format!("{a}.{b}"),
                None => a,
            };
            if let Some(ns) = ns {
                key = format!("{ns}/{key}");
            }
            if v != "raw" {
                key = format!("{key}:{v}");
            }
            key
        });
    let unit_kinds: Vec<UnitKind> = if pushable_units {
        vec![UnitKind::Mlp, UnitKind::Ov]
    } else {
        UnitKind::ALL.to_vec()
    };
    prop_oneof![
        4 => concept,
        1 => "[A-Za-z][A-Za-z0-9_]{0,5}".prop_map(|n| format!("jlens/{n}")),
        1 => (0u32..50_000).prop_map(|n| format!("slens/#{n}")),
        1 => (0u32..50_000).prop_map(|n| format!("sae/{n}")),
        1 => (prop::sample::select(unit_kinds), 0u32..80, 0u32..20_000, any::<bool>()).prop_map(
            |(kind, layer, index, v)| {
                let deltanet = v && kind == UnitKind::Head;
                UnitRef { kind, layer, index, deltanet }.to_string()
            }
        ),
    ]
}

fn scope() -> impl Strategy<Value = LayerScope> {
    prop_oneof![
        3 => Just(LayerScope::Fitted),
        1 => Just(LayerScope::Workspace),
        2 => prop::collection::btree_set(0u32..64, 1..6)
            .prop_map(|set| LayerScope::Indices(set.into_iter().collect())),
    ]
}

fn probe() -> impl Strategy<Value = String> {
    prop_oneof![
        ident(),
        (ident(), ident()).prop_map(|(a, b)| format!("{a}/{b}")),
        (ident(), ident()).prop_map(|(a, b)| format!("{a}.{b}")),
        (ident(), 0u32..8).prop_map(|(a, i)| format!("{a}[{i}]")),
        (
            ident(),
            prop::sample::select(vec!["fraction", "membership"])
        )
            .prop_map(|(a, c)| format!("{a}:{c}")),
        (ident(), prop::sample::select(vec!['@', '~']), ident())
            .prop_map(|(a, m, l)| format!("{a}{m}{l}")),
        (0u32..9999).prop_map(|n| format!("jlens/#{n}")),
        (0u32..9999).prop_map(|n| format!("sae/{n}")),
        Just("L8/mlp344".to_owned()),
    ]
}

fn control() -> impl Strategy<Value = Control> {
    let window = prop_oneof![
        Just(Control::BOTH),
        Just(Control::GENERATED_ONLY),
        Just(Control::PROMPT_ONLY),
        Just(Control::AFTER_THINKING),
        Just(Control::THINKING_ONLY),
        (0u32..500).prop_map(Control::first),
        (0u32..500).prop_map(Control::after),
    ];
    let cmp = prop::sample::select(vec![Cmp::Gt, Cmp::Ge, Cmp::Lt, Cmp::Le]);
    (window, prop::option::of((probe(), cmp, g_exact()))).prop_map(|(window, gate)| match gate {
        None => window,
        Some((probe, op, threshold)) => Control {
            gate: Control::when(probe, op, threshold).gate,
            ..window
        },
    })
}

fn position() -> impl Strategy<Value = Position> {
    prop_oneof![
        ident().prop_map(Position::Label),
        prop::collection::vec(g_exact(), 1..4).prop_map(Position::Coords),
    ]
}

fn entry() -> impl Strategy<Value = Entry> {
    let vector = (vector_key(true), scope(), g_exact(), control()).prop_map(
        |(key, scope, coeff, control)| {
            let units = key
                .split('/')
                .next()
                .is_some_and(crate::naming::is_unit_namespace);
            let clause = if units { String::new() } else { scope.clause() };
            Entry {
                key: format!("{key}{clause}"),
                term: Term::Vector {
                    coeff,
                    control: (!control.is_both()).then_some(control),
                },
            }
        },
    );
    let ablation = (vector_key(false), scope(), g_exact(), control()).prop_map(
        |(target, layers, coeff, control)| match target.split_once('/') {
            Some((ns, name)) if crate::naming::is_unit_namespace(ns) => {
                let unit = crate::naming::parse_unit_ref(ns, name).unwrap();
                Entry {
                    key: format!("!{target}"),
                    term: Term::UnitAblation {
                        unit,
                        coeff,
                        control,
                    },
                }
            }
            _ => Entry {
                key: format!("!{target}{}", layers.clause()),
                term: Term::Ablation {
                    coeff,
                    control,
                    target,
                    layers,
                },
            },
        },
    );
    let not_unit = |k: &String| {
        !k.split('/')
            .next()
            .is_some_and(crate::naming::is_unit_namespace)
    };
    let projected = (
        vector_key(true).prop_filter("units do not project", not_unit),
        vector_key(true).prop_filter("units do not project", not_unit),
        prop::sample::select(vec![ProjOp::Keep, ProjOp::Remove]),
        scope(),
        g_exact(),
        control(),
    )
        .prop_map(|(base, onto, operator, layers, coeff, control)| Entry {
            key: format!("{base}{}{onto}{}", operator.as_str(), layers.clause()),
            term: Term::Projected {
                coeff,
                control,
                operator,
                base,
                onto,
                layers,
            },
        });
    let manifold = (
        prop::option::of(ident()),
        "[A-Za-z][A-Za-z0-9_]{0,5}",
        variant(),
        position(),
        scope(),
        g_exact(),
        prop_oneof![Just(0.0), g_exact()],
        control(),
    )
        .prop_map(|(ns, name, v, position, layers, along, onto, control)| {
            let mut manifold = match ns {
                Some(ns) => format!("{ns}/{name}"),
                None => name,
            };
            if v != "raw" {
                manifold = format!("{manifold}:{v}");
            }
            Entry {
                key: format!("{manifold}%{}{}", position.text(), layers.clause()),
                term: Term::Manifold {
                    along,
                    onto: if onto == 0.0 { 0.0 } else { onto },
                    control,
                    manifold,
                    position,
                    layers,
                },
            }
        });
    prop_oneof![3 => vector, 2 => ablation, 1 => projected, 2 => manifold]
}

fn steering() -> impl Strategy<Value = Steering> {
    prop::collection::vec(entry(), 1..6).prop_map(|entries| {
        let mut seen = HashSet::new();
        Steering::new(
            entries
                .into_iter()
                .filter(|e| seen.insert(e.key.clone()))
                .collect(),
        )
    })
}

/// Bit-level equality, so `-0.0` and `0.0` differ.
fn same(a: &Steering, b: &Steering) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(2000))]

    #[test]
    fn format_then_parse_is_identity(s in steering()) {
        let text = format_expr(&s).unwrap();
        let back = parse_expr(&text, None, &mut StaticAtoms::default())
            .unwrap_or_else(|e| panic!("{text:?} does not parse: {e}"));
        prop_assert!(same(&back, &s), "{text:?}\n{back:?}\n!=\n{s:?}");
    }

    /// The JSON the wasm build hands out reads back to the same IR, signed
    /// zeros included.
    #[test]
    fn ir_json_reads_back(s in steering()) {
        let json = serde_json::to_string(&s).unwrap();
        let back: Steering = serde_json::from_str(&json)
            .unwrap_or_else(|e| panic!("{json} does not read back: {e}"));
        prop_assert!(same(&back, &s), "{json}\n{back:?}\n!=\n{s:?}");
    }

    #[test]
    fn parsing_never_panics_and_formats_to_a_fixed_point(
        text in "[ a-z0-9.,:/#%~|!@&{}\\[\\]<>=+*-]{0,40}"
    ) {
        if let Ok(s) = parse_expr(&text, None, &mut installed()) {
            let once = format_expr(&s).unwrap();
            // `%g` spells an overflowed number `inf`, which reads back as a name.
            prop_assume!(!once.contains("inf"));
            let again = parse_expr(&once, None, &mut installed()).unwrap();
            prop_assert_eq!(format_expr(&again).unwrap(), once);
        }
    }
}

#[test]
fn ir_json_reads_fields_in_any_order() {
    let json = r#"{"terms": [
        {"key": "m%x", "term": {"onto": -0.0, "position": [0.5, -0.0], "kind": "manifold",
                                "along": -0.0, "manifold": "m", "layers": "workspace"}},
        {"key": "a~b", "term": {"onto": "b", "kind": "projected", "coeff": 0.5,
                                "operator": "~", "base": "a", "layers": [3, 1]}},
        {"key": "!L8/mlp344", "term": {"kind": "unit_ablation", "unit": "L8/mlp344",
                                           "coeff": 1.0, "control": {"prompt": false}}},
        {"key": "x", "term": {"kind": "vector", "coeff": 2}}
    ]}"#;
    let s: Steering = serde_json::from_str(json).unwrap();
    let Term::Manifold {
        along,
        onto,
        position,
        layers,
        ..
    } = &s.terms[0].term
    else {
        panic!("{s:?}")
    };
    assert!(along.is_sign_negative() && onto.is_sign_negative());
    assert_eq!(position, &Position::Coords(vec![0.5, -0.0]));
    assert_eq!(layers, &LayerScope::Workspace);
    assert!(matches!(&s.terms[1].term, Term::Projected { onto, .. } if onto == "b"));
    assert_eq!(
        s.terms[2].term.control(&Control::BOTH),
        &Control::GENERATED_ONLY
    );
    assert_eq!(s.control, Control::BOTH);
    assert_eq!(
        format_expr(&s).unwrap(),
        "-0 m%0.5,-0{workspace} + 0.5 a~b{1,3} + !L8/mlp344@response + 2 x"
    );
    let bad = r#"{"terms": [{"key": "x", "term": {"kind": "unit_ablation", "unit": "neuron/8", "coeff": 1}}]}"#;
    let error = serde_json::from_str::<Steering>(bad)
        .unwrap_err()
        .to_string();
    assert!(error.contains("'neuron/8' names no unit"), "{error}");
}
