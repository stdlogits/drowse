//! The wire's shape (format, action order and fields) and its meaning: a
//! small f64 interpreter of the emitted actions agrees with the reference
//! executor on affine and dense unit writes.
//!
//! Fixtures use std math (native only, outside the bit-identity lint).
#![allow(clippy::disallowed_methods)]

use std::collections::BTreeMap;

use serde_json::Value;

use super::*;
use crate::fit::subspace::Matrix;
use crate::ir::{Cmp, Control, ProbeGate};
use crate::program::{
    Ablate, Fire, LayerOps, ModelShape, PROGRAM_FORMAT, ReadRows, Rows, SitePoint, SparseExpert,
    SparseNeuron, TriggerState, WriteRows,
};
use crate::reads::{Channel, GateSource, ReadOp};
use crate::reference::{apply_residual, apply_units};

const D: u32 = 6;
const LAYERS: u32 = 4;

fn sites() -> MelatoninSites {
    MelatoninSites {
        n_layers: LAYERS,
        d_model: D,
        layers: vec![
            LayerSites {
                head_dim: 2,
                attn_proj: false,
                mlp_proj: false,
            };
            LAYERS as usize
        ],
        residual_probes: BTreeMap::new(),
    }
}

fn program(controls: Vec<Control>, layers: BTreeMap<u32, LayerOps>) -> Program {
    Program {
        format: PROGRAM_FORMAT,
        shape: ModelShape {
            n_layers: LAYERS,
            d_model: D,
        },
        controls,
        gate_keys: Vec::new(),
        layers,
        state: Vec::new(),
        reads: Vec::new(),
        gate_sources: Vec::new(),
    }
}

fn wave(n: usize, phase: f32) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as f32 + 1.0) * 0.37 + phase).sin())
        .collect()
}

fn rows(n: usize, phase: f32) -> Rows {
    Rows {
        rows: n,
        cols: D as usize,
        data: wave(n * D as usize, phase),
    }
}

fn gated(probe: &str) -> Control {
    let mut control = Control::BOTH;
    control.gate = Some(ProbeGate {
        probe: probe.to_owned(),
        op: Cmp::Gt,
        threshold: 0.5,
    });
    control
}

fn affine(control: ControlId, push: bool, rank: usize) -> ResidualWrite {
    ResidualWrite::Affine(Affine {
        control,
        eff_along: 1.0,
        push: push.then(|| wave(D as usize, 0.3)),
        ablate: (rank > 0).then(|| Ablate {
            read: ReadRows(rows(rank, 1.1)),
            write: WriteRows(rows(rank, 2.3)),
            scale: wave(rank, 0.7),
            mean_proj: wave(rank, 1.9),
        }),
    })
}

fn wire_json(wire: &MelatoninWire) -> Value {
    serde_json::from_str(&wire.json).unwrap()
}

fn actions(wire: &MelatoninWire) -> Vec<Value> {
    wire_json(wire)["actions"].as_array().unwrap().clone()
}

fn ops(wire: &MelatoninWire) -> Vec<(String, String)> {
    actions(wire)
        .iter()
        .map(|a| {
            (
                a["op"].as_str().unwrap().to_owned(),
                a["site"].as_str().unwrap().to_owned(),
            )
        })
        .collect()
}

/// Run the wire's writes at `site` on `x` (`T × width` rows at absolute
/// positions `offset..offset + T`) in f64, honoring `mask`.
fn interpret(wire: &MelatoninWire, mask: &[bool], site: &str, x: &mut Matrix, offset: u32) {
    for (id, action) in actions(wire).iter().enumerate() {
        if !mask[id] || action["site"] != site {
            continue;
        }
        let selected: Vec<usize> = (0..x.rows)
            .filter(|t| match action["positions"]["kind"].as_str().unwrap() {
                "all" => true,
                "last" => *t + 1 == x.rows,
                "from_abs" => {
                    offset + *t as u32 >= action["positions"]["start"].as_u64().unwrap() as u32
                }
                other => panic!("positions {other}"),
            })
            .collect();
        let buf = |key: &str| -> Vec<f64> {
            let i = action[key].as_u64().unwrap() as usize;
            wire.buffers[i].iter().map(|v| f64::from(*v)).collect()
        };
        match action["op"].as_str().unwrap() {
            "add" => {
                let c = buf("buf_idx");
                for t in &selected {
                    for (slot, v) in x.row_mut(*t).iter_mut().zip(&c) {
                        *slot += v;
                    }
                }
            }
            "project_out" => {
                let (read, write) = (buf("read_buf_idx"), buf("write_buf_idx"));
                let (rank, dim) = (
                    action["rank"].as_u64().unwrap() as usize,
                    action["dim"].as_u64().unwrap() as usize,
                );
                for t in &selected {
                    let row = x.row_mut(*t);
                    let q: Vec<f64> = (0..rank)
                        .map(|k| (0..dim).map(|j| row[j] * read[k * dim + j]).sum())
                        .collect();
                    for (k, qk) in q.iter().enumerate() {
                        for j in 0..dim {
                            row[j] -= qk * write[k * dim + j];
                        }
                    }
                }
            }
            "scale_shift_units" => {
                let (scale, shift) = (buf("scale_buf_idx"), buf("shift_buf_idx"));
                let pick = |v: &[f64], i: usize| if v.len() == 1 { v[0] } else { v[i] };
                for t in &selected {
                    let row = x.row_mut(*t);
                    for (i, index) in action["indices"].as_array().unwrap().iter().enumerate() {
                        let slot = &mut row[index.as_u64().unwrap() as usize];
                        *slot = pick(&scale, i) * *slot + pick(&shift, i);
                    }
                }
            }
            other => panic!("op {other}"),
        }
    }
}

fn hidden(t: usize, width: usize, phase: f32) -> Matrix {
    Matrix::new(
        t,
        width,
        wave(t * width, phase)
            .iter()
            .map(|v| 3.0 * f64::from(*v))
            .collect(),
    )
    .unwrap()
}

fn max_diff(a: &Matrix, b: &Matrix) -> f64 {
    a.data
        .iter()
        .zip(&b.data)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn envelope_names_the_wire_format() {
    let p = program(vec![Control::BOTH], BTreeMap::new());
    let wire = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap();
    let json = wire_json(&wire);
    assert_eq!(json["format"], HOOK_WIRE_FORMAT);
    assert_eq!(HOOK_WIRE_FORMAT, 1);
    assert!(json["actions"].as_array().unwrap().is_empty());
    assert!(wire.buffers.is_empty());
    assert_eq!(wire.control_actions, vec![Vec::<u32>::new()]);
}

#[test]
fn affine_writes_match_the_reference() {
    let controls = vec![Control::BOTH, gated("p")];
    let layers = BTreeMap::from([
        (
            1,
            LayerOps {
                residual: vec![affine(0, true, 0), affine(1, true, 2)],
                units: Vec::new(),
            },
        ),
        (
            3,
            LayerOps {
                residual: vec![affine(1, false, 3)],
                units: Vec::new(),
            },
        ),
    ]);
    let p = program(controls, layers);
    let wire = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap();
    assert_eq!(
        ops(&wire),
        [
            ("add", "blocks.1.resid_post"),
            ("project_out", "blocks.1.resid_post"),
            ("add", "blocks.1.resid_post"),
            ("project_out", "blocks.3.resid_post"),
            ("add", "blocks.3.resid_post"),
        ]
        .map(|(a, b)| (a.to_owned(), b.to_owned()))
    );
    assert_eq!(wire.action_controls, [0, 1, 1, 1, 1]);
    assert_eq!(wire.control_actions, [vec![0], vec![1, 2, 3, 4]]);
    let pushes = actions(&wire);
    assert_eq!(pushes[1]["rank"], 2);
    assert_eq!(pushes[1]["dim"], D);
    for frame in [[Fire::All, Fire::Off], [Fire::All, Fire::All]] {
        let mask = wire.mask(&frame).unwrap();
        for layer in [1, 3] {
            let mut want = hidden(5, D as usize, 0.1 * layer as f32);
            let mut got = want.clone();
            apply_residual(&p, layer, &mut want, &frame, &mut []).unwrap();
            interpret(
                &wire,
                &mask,
                &format!("blocks.{layer}.resid_post"),
                &mut got,
                0,
            );
            assert!(max_diff(&want, &got) < 1e-5, "{}", max_diff(&want, &got));
        }
    }
}

#[test]
fn a_generated_scope_write_takes_the_prompts_last_row_in_its_last_row_form() {
    // `@first:2` fires on generated positions 0 and 1: the last row of the
    // forward that ends the prompt, then the first decode step.
    let controls = vec![Control::BOTH, Control::first(2)];
    let layers = BTreeMap::from([(
        1,
        LayerOps {
            residual: vec![affine(1, true, 2)],
            units: vec![UnitWrite::Dense(DenseUnits {
                control: 1,
                point: SitePoint::MlpAct,
                width: 12,
                coords: vec![1, 4],
                keep: vec![0.0, 0.5],
                shift: vec![0.25, -1.0],
                from_position: 1,
            })],
        },
    )]);
    let p = program(controls, layers);
    let wire = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap();
    // Each action, then its last-row twin.
    assert_eq!(wire.action_controls, [1, 1, 1, 1, 1, 1]);
    assert_eq!(wire.action_last, [false, true, false, true, false, true]);
    let acts = actions(&wire);
    assert_eq!(
        acts[0]["positions"],
        serde_json::json!({"kind": "from_abs", "start": 1})
    );
    assert_eq!(acts[1]["positions"], serde_json::json!({"kind": "last"}));
    let state = |prefill, ends_prompt, rows, gen_step| TriggerState {
        prefill,
        ends_prompt,
        rows,
        thinking: false,
        gen_step,
        gates: &[],
    };
    // A prompt chunk short of the end, the chunk that ends it, a prompt of
    // one token (the attention sink alone), and decode steps 1 and 2.
    for (st, offset) in [
        (state(true, false, 5, 0), 0),
        (state(true, true, 5, 0), 5),
        (state(true, true, 1, 0), 0),
        (state(false, false, 1, 1), 10),
        (state(false, false, 1, 2), 11),
    ] {
        let frame = p.frame(&st);
        let mask = wire.mask(&frame).unwrap();
        let rows = st.rows as usize;
        let sink = (offset == 0).then_some(0);
        let mut want = hidden(rows, D as usize, 0.3);
        let mut got = want.clone();
        apply_residual(&p, 1, &mut want, &frame, &mut []).unwrap();
        interpret(&wire, &mask, "blocks.1.resid_post", &mut got, offset);
        assert!(max_diff(&want, &got) < 1e-5, "{st:?}");
        let mut want = hidden(rows, 12, 0.4);
        let mut got = want.clone();
        apply_units(&p, 1, SitePoint::MlpAct, &mut want, &frame, sink).unwrap();
        interpret(&wire, &mask, "blocks.1.mlp.act", &mut got, offset);
        assert!(max_diff(&want, &got) < 1e-6, "{st:?}");
        let fired = match (st.prefill, st.ends_prompt, st.gen_step) {
            (true, false, _) | (false, _, 2) => Fire::Off,
            (true, true, _) if rows > 1 => Fire::Last,
            _ => Fire::All,
        };
        assert_eq!(frame[1], fired, "{st:?}");
    }
}

#[test]
fn dense_unit_writes_match_the_reference_past_the_sink() {
    let dense = |control, point, width: u32| {
        UnitWrite::Dense(DenseUnits {
            control,
            point,
            width,
            coords: vec![1, 4, 7],
            keep: vec![0.0, 0.5, 2.0],
            shift: vec![0.25, -1.0, 0.0],
            from_position: 1,
        })
    };
    let layers = BTreeMap::from([(
        2,
        LayerOps {
            residual: Vec::new(),
            units: vec![
                dense(0, SitePoint::MlpAct, 12),
                dense(0, SitePoint::AttnZ, 8),
            ],
        },
    )]);
    let p = program(vec![Control::BOTH], layers);
    let wire = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap();
    let acts = actions(&wire);
    assert_eq!(acts[0]["op"], "scale_shift_units");
    assert_eq!(acts[0]["site"], "blocks.2.mlp.act");
    assert_eq!(acts[1]["site"], "blocks.2.attn.z");
    assert_eq!(
        acts[0]["positions"],
        serde_json::json!({"kind": "from_abs", "start": 1})
    );
    let mask = wire.mask(&[Fire::All]).unwrap();
    for (point, width) in [(SitePoint::MlpAct, 12), (SitePoint::AttnZ, 8)] {
        // A prefill from position 0 (the sink keeps its row), then a decode
        // step at position 5.
        for (t, offset, sink) in [(4, 0, Some(0)), (1, 5, None)] {
            let mut want = hidden(t, width, 0.4);
            let mut got = want.clone();
            apply_units(&p, 2, point, &mut want, &[Fire::All], sink).unwrap();
            interpret(
                &wire,
                &mask,
                &format!("blocks.2.{}", point.as_str()),
                &mut got,
                offset,
            );
            assert!(max_diff(&want, &got) < 1e-6);
        }
    }
}

#[test]
fn sparse_writes_scale_units_and_add_their_summed_bias() {
    let layers = BTreeMap::from([(
        1,
        LayerOps {
            residual: vec![affine(0, true, 0)],
            units: vec![UnitWrite::Sparse(SparseUnits {
                control: 0,
                neurons: vec![
                    SparseNeuron {
                        index: 9,
                        keep: 0.0,
                        bias: 0.5,
                    },
                    SparseNeuron {
                        index: 3,
                        keep: 0.25,
                        bias: 0.0,
                    },
                ],
                experts: vec![SparseExpert {
                    index: 2,
                    keep: 0.0,
                    bias: wave(D as usize, 4.0),
                }],
                from_position: 1,
            })],
        },
    )]);
    let p = program(vec![Control::BOTH], layers);
    assert_eq!(p.sparse_down_needed(), BTreeMap::from([(1, vec![9])]));
    let missing = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap_err();
    assert_eq!(missing.kind, ErrorKind::Value);
    let column = wave(D as usize, 5.0);
    let down = BTreeMap::from([(1, BTreeMap::from([(9, column.clone())]))]);
    let wire = p.to_melatonin_wire(&sites(), &down).unwrap();
    // Unit writes before the layer's residual writes.
    assert_eq!(
        ops(&wire),
        [
            ("scale_shift_units", "blocks.1.mlp.act"),
            ("scale_shift_units", "blocks.1.mlp.expert_norm"),
            ("add", "blocks.1.mlp.out"),
            ("add", "blocks.1.resid_post"),
        ]
        .map(|(a, b)| (a.to_owned(), b.to_owned()))
    );
    let acts = actions(&wire);
    assert_eq!(acts[0]["indices"], serde_json::json!([9, 3]));
    assert_eq!(wire.buffers[0], [0.0, 0.25]);
    assert_eq!(wire.buffers[1], [0.0]);
    assert_eq!(acts[1]["indices"], serde_json::json!([2]));
    let bias = &wire.buffers[acts[2]["buf_idx"].as_u64().unwrap() as usize];
    let expert = wave(D as usize, 4.0);
    for j in 0..D as usize {
        assert!((bias[j] - (0.5 * column[j] + expert[j])).abs() < 1e-6);
    }
    assert_eq!(
        acts[2]["positions"],
        serde_json::json!({"kind": "from_abs", "start": 1})
    );

    let mut normed = sites();
    normed.layers[1].mlp_proj = true;
    let err = p.to_melatonin_wire(&normed, &down).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Unexecutable);
}

#[test]
fn reads_follow_the_writes_and_share_residual_rows() {
    let mut p = program(
        vec![
            Control::BOTH,
            gated("L1/mlp5"),
            gated("local/mood:fraction"),
        ],
        BTreeMap::from([(
            0,
            LayerOps {
                residual: vec![affine(1, true, 0), affine(2, true, 0)],
                units: Vec::new(),
            },
        )]),
    );
    p.gate_keys = vec![
        "L1/mlp5".into(),
        "local/mood:fraction".into(),
        "L2/Q1".into(),
        "L3/MLP0".into(),
        "jlens/none".into(),
        "local/other".into(),
    ];
    let probes = [
        "L1/mlp5",
        "local/mood",
        "L2/Q1",
        "L3/MLP0",
        "jlens/none",
        "local/other",
    ];
    p.reads = probes
        .iter()
        .map(|probe| ReadOp {
            probe: (*probe).into(),
            channels: vec![Channel::Axis { index: 0 }],
        })
        .collect();
    p.gate_sources = (0..probes.len() as u32)
        .map(|read| GateSource {
            read,
            channel: Channel::Axis { index: 0 },
        })
        .collect();
    let mut s = sites();
    s.layers[2].attn_proj = true;
    s.residual_probes.insert("local/mood".into(), vec![1, 3]);
    s.residual_probes.insert("local/other".into(), vec![3]);
    let wire = p.to_melatonin_wire(&s, &BTreeMap::new()).unwrap();
    assert_eq!(
        ops(&wire),
        [
            ("add", "blocks.0.resid_post"),
            ("add", "blocks.0.resid_post"),
            ("read_units", "blocks.1.mlp.act"),
            ("read", "blocks.1.resid_post"),
            ("read", "blocks.3.resid_post"),
            ("read_units", "blocks.2.attn.z"),
            ("read", "blocks.2.attn.proj"),
            ("read_units", "blocks.3.mlp.expert_norm"),
        ]
        .map(|(a, b)| (a.to_owned(), b.to_owned()))
    );
    assert_eq!(wire.action_controls, [1, 2, 0, 0, 0, 0, 0, 0]);
    let acts = actions(&wire);
    assert_eq!(acts[5]["unit_width"], 2);
    assert_eq!(acts[5]["indices"], serde_json::json!([1]));
    for read in &acts[2..] {
        assert_eq!(read["positions"], serde_json::json!({"kind": "last"}));
    }
    // A unit tap reads its site before the writes there (melatonin's
    // pre-write pass, ids unchanged); residual and projection rows follow
    // them, and leave the flag out (melatonin's default).
    let before: Vec<Option<bool>> = acts[2..]
        .iter()
        .map(|read| {
            read.get("before_writes")
                .and_then(serde_json::Value::as_bool)
        })
        .collect();
    assert_eq!(
        before,
        [Some(true), None, None, Some(true), None, Some(true)]
    );
    assert_eq!(
        wire.reads,
        vec![
            WireRead::Unit {
                unit: UnitRef {
                    kind: UnitKind::Mlp,
                    layer: 1,
                    index: 5,
                    deltanet: false,
                },
                tag: "drowse.read.0".into(),
                proj_tag: None,
            },
            WireRead::Residual {
                layers: vec![
                    (1, "drowse.resid_post.1".into()),
                    (3, "drowse.resid_post.3".into())
                ],
            },
            WireRead::Unit {
                unit: UnitRef {
                    kind: UnitKind::Head,
                    layer: 2,
                    index: 1,
                    deltanet: false,
                },
                tag: "drowse.read.2".into(),
                proj_tag: Some("drowse.attn.proj.2".into()),
            },
            WireRead::Unit {
                unit: UnitRef {
                    kind: UnitKind::Expert,
                    layer: 3,
                    index: 0,
                    deltanet: false,
                },
                tag: "drowse.read.3".into(),
                proj_tag: None,
            },
            WireRead::Unbound,
            WireRead::Residual {
                layers: vec![(3, "drowse.resid_post.3".into())],
            },
        ]
    );
    // The gated pushes run only when their controls fire; reads always.
    let frame = p.frame(&TriggerState {
        prefill: false,
        ends_prompt: false,
        rows: 1,
        thinking: false,
        gen_step: 1,
        gates: &[0.9, 0.1, f64::NAN, f64::NAN, f64::NAN, f64::NAN],
    });
    assert_eq!(
        wire.mask(&frame).unwrap(),
        [true, false, true, true, true, true, true, true]
    );
    assert_eq!(wire.mask(&[Fire::All]).unwrap_err().kind, ErrorKind::Value);
}

#[test]
fn unexecutable_programs_say_why() {
    let mut p = program(vec![Control::BOTH], BTreeMap::new());
    p.reads = vec![ReadOp {
        probe: "L1/qk2".into(),
        channels: vec![Channel::Axis { index: 0 }],
    }];
    let err = p.to_melatonin_wire(&sites(), &BTreeMap::new()).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Unexecutable);

    let mut short = sites();
    short.n_layers = 3;
    let p = program(vec![Control::BOTH], BTreeMap::new());
    let err = p.to_melatonin_wire(&short, &BTreeMap::new()).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Value);
}
