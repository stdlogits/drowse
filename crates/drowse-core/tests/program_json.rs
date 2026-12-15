//! A program's JSON: exact round trips over every write kind and domain,
//! the pinned layout of a small program, and the refusals.
//!
//! Fixtures use std math (native only, outside the bit-identity lint).
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeMap;

use drowse_core::ErrorKind;
use drowse_core::fit::domain::{BoxAxis, Domain};
use drowse_core::ir::{Cmp, Control, ProbeGate};
use drowse_core::program::{
    ALWAYS, Ablate, Affine, Curved, DenseUnits, Frame, LayerOps, ModelShape, PROGRAM_FORMAT,
    Program, ReadRows, ResidualWrite, Rows, SitePoint, SparseExpert, SparseNeuron, SparseUnits,
    StateDecl, Surface, UnitWrite, WriteRows,
};
use drowse_core::program_json::PROGRAM_JSON_VERSION;
use drowse_core::reads::lower_reads;
use proptest::prelude::*;
use serde_json::Value;

const D: usize = 6;

/// Awkward f32s: signed zeros, a subnormal, huge and tiny magnitudes and
/// values with no short decimal.
fn values(n: usize, phase: f32) -> Vec<f32> {
    const ODD: [f32; 6] = [-0.0, 1e-42, 3.4e38, -1.17e-38, 0.1, 1.0 / 3.0];
    (0..n)
        .map(|i| {
            if i % 7 == 3 {
                ODD[(i / 7) % ODD.len()]
            } else {
                ((i as f32 + 1.0) * 0.37 + phase).sin()
            }
        })
        .collect()
}

fn rows(rows: usize, cols: usize, phase: f32) -> Rows {
    Rows {
        rows,
        cols,
        data: values(rows * cols, phase),
    }
}

fn gated(probe: &str, op: Cmp, threshold: f64) -> Control {
    Control {
        gate: Some(ProbeGate {
            probe: probe.to_owned(),
            op,
            threshold,
        }),
        ..Control::GENERATED_ONLY
    }
}

fn curved(control: u32, domain: Domain, foot: u32, sigma: bool, phase: f32) -> ResidualWrite {
    let (n, m, r, k) = (domain.intrinsic_dim(), domain.embed_dim(), 2, 3);
    ResidualWrite::Curved(Box::new(Curved {
        control,
        name: format!("curve{foot}"),
        frame: Frame {
            mean: values(D, phase),
            basis: WriteRows(rows(r, D, phase + 1.0)),
            read: ReadRows(rows(r, D, phase + 2.0)),
        },
        surface: Surface {
            node_params: rows(k, m, phase + 3.0),
            rbf_weights: rows(k, r, phase + 4.0),
            poly_coeffs: rows(m + 1, r, phase + 5.0),
            coord_offset: values(m, phase + 6.0),
            coord_scale: values(m, phase + 7.0),
            sigma: sigma.then(|| (rows(k, 1, phase + 8.0), rows(m + 1, 1, phase + 9.0))),
        },
        domain,
        target: values(n, phase + 10.0),
        origin: values(n, phase + 11.0),
        along: 0.3,
        onto: 1e-8,
        norm_cap: 3.0,
        damping: 1e-3,
        foot,
        cold_steps: 4,
        warm_steps: 1,
    }))
}

/// Every write kind, three domains, gates on two reads.
fn full() -> Program {
    let gate_keys: Vec<String> = ["curve[0]", "curve@n1", "neuron/L1n3"]
        .map(str::to_owned)
        .to_vec();
    let (reads, gate_sources) = lower_reads(&gate_keys);
    let controls = vec![
        Control::BOTH,
        Control::first(3),
        gated("curve[0]", Cmp::Gt, 0.1),
        Control {
            after_n: Some(2),
            ..gated("neuron/L1n3", Cmp::Le, -2.5e-7)
        },
        gated("curve@n1", Cmp::Ge, 1.0 / 3.0),
        Control::THINKING_ONLY,
    ];
    let mut layers = BTreeMap::new();
    layers.insert(
        0,
        LayerOps {
            residual: vec![
                ResidualWrite::Affine(Affine {
                    control: ALWAYS,
                    eff_along: 8.0,
                    push: Some(values(D, 0.5)),
                    ablate: None,
                }),
                ResidualWrite::Affine(Affine {
                    control: 1,
                    eff_along: 0.1,
                    push: None,
                    ablate: Some(Ablate {
                        read: ReadRows(rows(2, D, 0.7)),
                        write: WriteRows(rows(2, D, 0.9)),
                        scale: values(2, 1.1),
                        mean_proj: values(2, 1.3),
                    }),
                }),
            ],
            units: Vec::new(),
        },
    );
    let periodic = Domain::Box(vec![
        BoxAxis {
            name: "theta".into(),
            periodic: true,
            period: std::f64::consts::TAU,
            lo: 0.0,
            hi: 1.0,
        },
        BoxAxis {
            name: "warmth".into(),
            periodic: false,
            period: 1.0,
            lo: -0.1,
            hi: 2.0 / 3.0,
        },
    ]);
    layers.insert(
        2,
        LayerOps {
            residual: vec![curved(2, periodic, 0, true, 0.2)],
            units: vec![UnitWrite::Dense(DenseUnits {
                control: 3,
                point: SitePoint::AttnZ,
                width: 8,
                coords: vec![2, 3, 7],
                keep: values(3, 1.7),
                shift: values(3, 1.9),
                from_position: 1,
            })],
        },
    );
    layers.insert(
        3,
        LayerOps {
            residual: vec![
                curved(4, Domain::Sphere(2), 1, false, 2.2),
                curved(
                    5,
                    Domain::Custom {
                        embed_dim: 2,
                        bounds: Some(vec![(-1.0, 1.0), (0.0, 0.1)]),
                    },
                    2,
                    false,
                    2.4,
                ),
                curved(0, Domain::Klein, 3, true, 2.6),
                curved(0, Domain::Projective, 4, false, 2.8),
            ],
            units: vec![
                UnitWrite::Sparse(SparseUnits {
                    control: ALWAYS,
                    neurons: vec![
                        SparseNeuron {
                            index: 5,
                            keep: 0.0,
                            bias: -0.0,
                        },
                        SparseNeuron {
                            index: 70,
                            keep: 0.5,
                            bias: 1e-40,
                        },
                    ],
                    experts: vec![SparseExpert {
                        index: 1,
                        keep: 0.25,
                        bias: values(D, 3.1),
                    }],
                    from_position: 1,
                }),
                UnitWrite::Dense(DenseUnits {
                    control: ALWAYS,
                    point: SitePoint::MlpAct,
                    width: 16,
                    coords: vec![],
                    keep: vec![],
                    shift: vec![],
                    from_position: 1,
                }),
            ],
        },
    );
    Program {
        format: PROGRAM_FORMAT,
        shape: ModelShape {
            n_layers: 4,
            d_model: D as u32,
        },
        controls,
        gate_keys,
        layers,
        state: [2, 2, 2, 2, 2].map(|len| StateDecl { len }).to_vec(),
        reads,
        gate_sources,
    }
}

fn bits(program: &Program) -> Vec<u32> {
    // `PartialEq` on f32 calls -0.0 == 0.0 and NaN != NaN; compare bits.
    let mut out = Vec::new();
    for ops in program.layers.values() {
        for write in &ops.residual {
            match write {
                ResidualWrite::Affine(a) => {
                    out.push(a.eff_along.to_bits());
                    out.extend(a.push.iter().flatten().map(|v| v.to_bits()));
                }
                ResidualWrite::Curved(c) => {
                    out.extend(c.frame.mean.iter().map(|v| v.to_bits()));
                    out.extend(c.target.iter().map(|v| v.to_bits()));
                    out.push(c.onto.to_bits());
                }
            }
        }
        for write in &ops.units {
            if let UnitWrite::Sparse(s) = write {
                out.extend(
                    s.neurons
                        .iter()
                        .flat_map(|n| [n.keep.to_bits(), n.bias.to_bits()]),
                );
            }
        }
    }
    out
}

#[test]
fn every_write_kind_round_trips_exactly() {
    let program = full();
    let text = program.to_json().unwrap();
    let back = Program::from_json(&text).unwrap();
    assert_eq!(back, program);
    assert_eq!(bits(&back), bits(&program));
    assert_eq!(
        back.to_json().unwrap(),
        text,
        "re-serializing changes no byte"
    );
    // The frame and the wire read the decoded program as they read the
    // original.
    let state = drowse_core::program::TriggerState {
        prefill: true,
        ends_prompt: true,
        rows: 4,
        thinking: false,
        gen_step: 2,
        gates: &[0.2, 0.5, -1.0],
    };
    assert_eq!(back.frame(&state), program.frame(&state));
}

#[test]
fn a_small_program_has_this_layout() {
    let mut layers = BTreeMap::new();
    layers.insert(
        1,
        LayerOps {
            residual: vec![ResidualWrite::Affine(Affine {
                control: 1,
                eff_along: 0.3,
                push: Some(vec![1.0, -0.5]),
                ablate: None,
            })],
            units: Vec::new(),
        },
    );
    let program = Program {
        format: PROGRAM_FORMAT,
        shape: ModelShape {
            n_layers: 2,
            d_model: 2,
        },
        controls: vec![Control::BOTH, gated("a", Cmp::Gt, 0.25)],
        gate_keys: vec!["a".into()],
        layers,
        state: Vec::new(),
        reads: lower_reads(&["a".to_owned()]).0,
        gate_sources: lower_reads(&["a".to_owned()]).1,
    };
    let both = r#"{"prompt":true,"generated":true,"thinking":true,"response":true,"first_n":null,"after_n":null,"gate":null}"#;
    let gate = r#"{"prompt":false,"generated":true,"thinking":true,"response":true,"first_n":null,"after_n":null,"gate":{"probe":"a","op":">","threshold":0.25}}"#;
    let expected = format!(
        r#"{{"program_json":1,"format":1,"shape":{{"n_layers":2,"d_model":2}},"controls":[{both},{gate}],"gate_keys":["a"],"layers":[{{"layer":1,"residual":[{{"kind":"affine","control":1,"eff_along":0.30000001192092896,"push":"AACAPwAAAL8=","ablate":null}}],"units":[]}}],"state":[],"reads":[{{"probe":"a","channels":[{{"kind":"axis","index":0}}]}}],"gate_sources":[{{"read":0,"channel":{{"kind":"axis","index":0}}}}]}}"#
    );
    assert_eq!(program.to_json().unwrap(), expected);
    assert_eq!(PROGRAM_JSON_VERSION, 1);
}

fn refusal(text: &str) -> String {
    let error = Program::from_json(text).expect_err(text);
    assert_eq!(error.kind, ErrorKind::Request, "{}", error.message);
    error.message
}

/// `full()`'s JSON with `edit` applied to its value.
fn edited(edit: impl FnOnce(&mut Value)) -> String {
    let mut value: Value = serde_json::from_str(&full().to_json().unwrap()).unwrap();
    edit(&mut value);
    value.to_string()
}

#[test]
fn the_reader_refuses_what_it_cannot_trust() {
    let cases: Vec<(String, &str)> = vec![
        ("[1, 2]".into(), "the program must be a JSON object"),
        (
            edited(|v| v["program_json"] = 2.into()),
            "version 2 is not 1",
        ),
        (
            edited(|v| drop(v.as_object_mut().unwrap().remove("program_json"))),
            "version missing",
        ),
        (
            edited(|v| v["format"] = 9.into()),
            "program format 9 is not 1",
        ),
        (
            edited(|v| v["extra"] = true.into()),
            "the program: unknown key \"extra\"",
        ),
        (
            edited(|v| drop(v.as_object_mut().unwrap().remove("state"))),
            "the program: missing key \"state\"",
        ),
        (
            edited(|v| v["controls"][0]["prompt"] = false.into()),
            "controls[0] must be the always-on control",
        ),
        (
            edited(|v| v["controls"][1]["first"] = 3.into()),
            "controls[1]: unknown key \"first\"",
        ),
        (
            edited(|v| v["layers"][0]["residual"][0]["push"] = "AAA".into()),
            "layers[0].residual[0].push: base64 length is not a multiple of 4",
        ),
        (
            edited(|v| v["layers"][0]["residual"][0]["push"] = "AACAPw==".into()),
            "a push at layer 0 has 1 values, not 6",
        ),
        (
            edited(|v| v["layers"][0]["residual"][1]["ablate"]["read"]["rows"] = 3.into()),
            "layers[0].residual[1].ablate.read holds 12 values, not 3 x 6",
        ),
        (
            edited(|v| v["layers"][0]["residual"][1]["control"] = 6.into()),
            "a write at layer 0 names control 6 of 6",
        ),
        (
            edited(|v| v["layers"][2]["layer"] = 4.into()),
            "layer 4 is outside the model's 4",
        ),
        (
            edited(|v| v["layers"][1]["layer"] = 0.into()),
            "layer 0 is out of order or repeated",
        ),
        (
            edited(|v| v["state"] = Value::Array(vec![])),
            "keeps its foot in state 0 of 0",
        ),
        (
            edited(|v| v["layers"][1]["residual"][0]["domain"]["axes"][1]["hi"] = (-1.0).into()),
            "layers[1].residual[0].domain: box axis 1 has invalid bounds/period",
        ),
        (
            edited(|v| v["layers"][1]["units"][0]["point"] = "mlp.out".into()),
            "unknown unit site",
        ),
        (
            edited(|v| v["layers"][1]["units"][0]["coords"][0] = 8.into()),
            "names a coordinate past its width 8",
        ),
        (
            edited(|v| v["gate_sources"][0]["read"] = 5.into()),
            "names read 5 of 2",
        ),
        (
            edited(|v| v["gate_keys"][2] = "neuron/L1n4".into()),
            "a control gates on \"neuron/L1n3\", which is not a gate key",
        ),
        (
            edited(|v| v["layers"][1]["residual"][0]["along"] = 1e300.into()),
            "layers[1].residual[0].along must be within the f32 range",
        ),
        (
            edited(|v| v["reads"][0]["channels"][0]["kind"] = "nope".into()),
            "reads[0].channels[0]: unknown kind \"nope\"",
        ),
    ];
    for (text, want) in cases {
        let got = refusal(&text);
        assert!(got.starts_with("program JSON: "), "{got}");
        assert!(got.contains(want), "{got:?} lacks {want:?}");
    }
}

#[test]
fn the_writer_refuses_a_non_finite_scalar() {
    let mut program = full();
    if let ResidualWrite::Affine(a) = &mut program.layers.get_mut(&0).unwrap().residual[0] {
        a.eff_along = f32::NAN;
    }
    let error = program.to_json().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Value);
    assert!(
        error.message.contains("JSON holds only finite numbers"),
        "{}",
        error.message
    );
}

proptest! {
    #[test]
    fn every_finite_scalar_survives(along in any::<u32>(), threshold in any::<u64>()) {
        let along = f32::from_bits(along);
        let threshold = f64::from_bits(threshold);
        prop_assume!(along.is_finite() && threshold.is_finite());
        let mut program = full();
        program.controls[2].gate.as_mut().unwrap().threshold = threshold;
        if let ResidualWrite::Curved(c) = &mut program.layers.get_mut(&2).unwrap().residual[0] {
            c.along = along;
        }
        let back = Program::from_json(&program.to_json().unwrap()).unwrap();
        let ResidualWrite::Curved(c) = &back.layers[&2].residual[0] else { unreachable!() };
        prop_assert_eq!(c.along.to_bits(), along.to_bits());
        let got = back.controls[2].gate.as_ref().unwrap().threshold;
        prop_assert_eq!(got.to_bits(), threshold.to_bits());
    }

    #[test]
    fn every_f32_array_survives(words in proptest::collection::vec(any::<u32>(), 0..40)) {
        // Arrays carry any bit pattern, NaN payloads included.
        let mut program = full();
        if let UnitWrite::Dense(d) = &mut program.layers.get_mut(&3).unwrap().units[1] {
            d.coords = (0..words.len() as u32).map(|i| i % 16).collect();
            d.keep = words.iter().map(|w| f32::from_bits(*w)).collect();
            d.shift = words.iter().rev().map(|w| f32::from_bits(*w)).collect();
        }
        let program_text = program.to_json().unwrap();
        let back = Program::from_json(&program_text).unwrap();
        let UnitWrite::Dense(d) = &back.layers[&3].units[1] else { unreachable!() };
        let keep: Vec<u32> = d.keep.iter().map(|v| v.to_bits()).collect();
        prop_assert_eq!(keep, words.clone());
        prop_assert_eq!(back.to_json().unwrap(), program_text);
    }
}
