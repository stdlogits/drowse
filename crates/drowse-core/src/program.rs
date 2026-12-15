//! The lowered steering program: what an executor runs, with nothing left
//! to compose.
//!
//! [`crate::compose`] lowers a steering stack head into one [`Program`]:
//! arrays and indices, no artifact references and no model weights. Gains,
//! share normalization, κ compensation and the affine/curved
//! orthogonalization are folded in. Python runs it with torch hooks
//! (`drowse/steering/hooks.py`), [`crate::reference`] runs it in f64 to check
//! them, and the browser will run it on melatonin.
//!
//! Each steered layer holds residual writes (curved first, then affine, the
//! order §2.3 of DESIGN.md pins) and unit writes. Every write names a
//! [`ControlId`]; the host evaluates every control once per forward
//! ([`Program::frame`]) and a hook only reads the frame. Arrays are stored
//! f32 (computed in f64).

use std::collections::BTreeMap;

use crate::fit::domain::Domain;
use crate::ir::Control;
pub use crate::ir::Fire;
use crate::reads::{GateSource, ReadOp};

/// The program format; an executor refuses any other.
pub const PROGRAM_FORMAT: u32 = 1;

/// An index into [`Program::controls`].
pub type ControlId = u32;

/// The control of an always-on write ([`Control::BOTH`]); every program's
/// `controls[0]`.
pub const ALWAYS: ControlId = 0;

/// An index into [`Program::state`].
pub type StateId = u32;

/// Row-major f32 rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Rows {
    /// Rows from f64 values (rounded to f32).
    pub fn from_f64(rows: usize, cols: usize, data: &[f64]) -> Self {
        debug_assert_eq!(data.len(), rows * cols);
        Self {
            rows,
            cols,
            data: to_f32(data),
        }
    }

    pub fn row(&self, index: usize) -> &[f32] {
        &self.data[index * self.cols..(index + 1) * self.cols]
    }
}

/// Write rows: directions a write moves the residual along. Never read
/// with them; a [`ReadRows`] reads the same frame's coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct WriteRows(pub Rows);

/// Read rows: covectors that read a frame's coordinates (`read·basisᵀ = I`
/// against the frame's write rows).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadRows(pub Rows);

/// An affine frame: its anchor and dual write/read rows (`R × D` each).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub mean: Vec<f32>,
    pub basis: WriteRows,
    pub read: ReadRows,
}

/// A curved write's RBF surface from the normalized embedding (`m`) to the
/// frame's reduced coordinates (`R`), over `K` nodes, with its optional
/// σ-field (`K × 1` weights, `(m + 1) × 1` polynomial).
#[derive(Clone, Debug, PartialEq)]
pub struct Surface {
    pub node_params: Rows,
    pub rbf_weights: Rows,
    pub poly_coeffs: Rows,
    pub coord_offset: Vec<f32>,
    pub coord_scale: Vec<f32>,
    pub sigma: Option<(Rows, Rows)>,
}

/// One curved `%` term at one layer: the two-operation kernel (translate the
/// foot by `along`, collapse the off-surface residual by `onto`) with its
/// soft norm cap. Its foot persists in state `foot`.
#[derive(Clone, Debug, PartialEq)]
pub struct Curved {
    pub control: ControlId,
    /// The term (its registry key), for error text and diagnostics.
    pub name: String,
    pub frame: Frame,
    pub surface: Surface,
    pub domain: Domain,
    /// Authoring coordinates (`n`), clamped to the domain.
    pub target: Vec<f32>,
    /// This layer's neutral foot (`n`), clamped: the cold seed and the
    /// translate reference.
    pub origin: Vec<f32>,
    /// The per-layer slide after gain and share.
    pub along: f32,
    /// The per-layer collapse after gain and share, in `[0, 1]`.
    pub onto: f32,
    pub norm_cap: f32,
    pub damping: f32,
    pub foot: StateId,
    /// Gauss-Newton steps from the origin on a cold forward.
    pub cold_steps: u8,
    /// Gauss-Newton steps from the carried foot on a warm forward.
    pub warm_steps: u8,
}

/// The activation-dependent part of an affine write, on the axes that
/// ablate: `h −= ((h·readᵀ − mean_proj) ⊙ scale)·write`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ablate {
    pub read: ReadRows,
    pub write: WriteRows,
    /// `eff_along·κ` per axis: the requested ablation coefficient.
    pub scale: Vec<f32>,
    /// `mean·readᵀ` per axis.
    pub mean_proj: Vec<f32>,
}

/// One trigger group's merged affine subspace at one layer:
/// `h += push − ((h·Pₐᵀ − μPₐᵀ) ⊙ s)·Bₐ`. A full `!` axis reads with the
/// `Σ⁻¹` covector and writes along the direction (LEACE against the
/// neutral mean). No norm cap: a flat frame has nothing to extrapolate.
#[derive(Clone, Debug, PartialEq)]
pub struct Affine {
    pub control: ControlId,
    /// `share_L · gain`, the layer's slide budget (diagnostic; already
    /// folded into `push` and `ablate.scale`).
    pub eff_along: f32,
    /// The constant push `eff_along·target·B` (`D`); `None` when zero.
    pub push: Option<Vec<f32>>,
    /// `None` when no axis ablates (a pure push is one add).
    pub ablate: Option<Ablate>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ResidualWrite {
    Curved(Box<Curved>),
    Affine(Affine),
}

impl ResidualWrite {
    pub fn control(&self) -> ControlId {
        match self {
            ResidualWrite::Curved(c) => c.control,
            ResidualWrite::Affine(a) => a.control,
        }
    }
}

/// Where a dense unit write applies: the input of the layer's MLP down
/// projection (`mlp.act`) or of its attention output projection (`attn.z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SitePoint {
    MlpAct,
    AttnZ,
}

impl SitePoint {
    pub fn as_str(self) -> &'static str {
        match self {
            SitePoint::MlpAct => "mlp.act",
            SitePoint::AttnZ => "attn.z",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "mlp.act" => Some(SitePoint::MlpAct),
            "attn.z" => Some(SitePoint::AttnZ),
            _ => None,
        }
    }
}

/// Dense unit mean-ablations on one site under one control, composed per
/// coordinate in registration order: `x[c] ← x[c]·keep + shift` on each
/// listed coordinate of a `width`-wide input, at positions from
/// `from_position` on (the attention sink keeps its own activation; unit
/// means count positions from 1). Per coordinate rather than per unit
/// because heads and attention neurons share one input.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseUnits {
    pub control: ControlId,
    pub point: SitePoint,
    pub width: u32,
    pub coords: Vec<u32>,
    pub keep: Vec<f32>,
    pub shift: Vec<f32>,
    pub from_position: u32,
}

/// One routed or shared neuron of a sparse layer: its activation `a`
/// becomes `keep·a + bias`.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseNeuron {
    pub index: u32,
    pub keep: f32,
    pub bias: f32,
}

/// One expert of a sparse layer: its weighted output `o` becomes
/// `keep·o + bias` (`bias` is `[D]`).
#[derive(Clone, Debug, PartialEq)]
pub struct SparseExpert {
    pub index: u32,
    pub keep: f32,
    pub bias: Vec<f32>,
}

/// A sparse layer's unit ablations under one control. Each keep acts where
/// the model computes the unit: a neuron's inside its expert, an expert's on
/// the output its neurons (as written) make, so an expert ablated with one
/// of its own neurons scales the neuron's edit; each bias adds to the
/// experts' output. Groups under different controls compose the same way
/// when both fire (keeps multiply, biases add), as melatonin's chained
/// `mlp.act` and `mlp.expert_norm` writes do. The executor reads the expert
/// weights itself; the program carries no write rows.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseUnits {
    pub control: ControlId,
    pub neurons: Vec<SparseNeuron>,
    pub experts: Vec<SparseExpert>,
    pub from_position: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum UnitWrite {
    Dense(DenseUnits),
    Sparse(SparseUnits),
}

impl UnitWrite {
    pub fn control(&self) -> ControlId {
        match self {
            UnitWrite::Dense(d) => d.control,
            UnitWrite::Sparse(s) => s.control,
        }
    }
}

/// One layer's writes: residual writes at `resid_post` in order (curved,
/// then affine), and unit writes in registration order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerOps {
    pub residual: Vec<ResidualWrite>,
    pub units: Vec<UnitWrite>,
}

/// Executor state: one curved foot of `len` authoring coordinates. Every
/// foot starts cold (seeded from its write's origin), resets each
/// generation and carries the last row of a forward to the next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateDecl {
    pub len: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelShape {
    pub n_layers: u32,
    pub d_model: u32,
}

/// What a forward is, for [`Program::frame`]: a prefill (whose last row may
/// be the prompt's last position) or a decode step, its row count, the
/// thinking phase, the generated token it produces, and each gate's last
/// score in [`Program::gate_keys`] order (NaN when missing).
#[derive(Clone, Copy, Debug)]
pub struct TriggerState<'a> {
    pub prefill: bool,
    /// A prefill whose last row is the prompt's last position (the whole
    /// prompt's prefill, its last chunk, a prefix-cache hit's suffix, a
    /// replay's prefill that reaches the prompt's end): that row is
    /// generated position 0, which a generated-scope control steers.
    pub ends_prompt: bool,
    /// The rows the forward carries; a prompt end of one row fires its
    /// generated-scope controls on the whole forward ([`Control::fire`]).
    pub rows: u32,
    /// The thinking phase of the position the forward produces (in a
    /// prefill, the phase the prompt ends in).
    pub thinking: bool,
    /// The index of the generated token the forward produces: 0 for the
    /// prefill (whose last row samples the first token), `n` for the decode
    /// step that feeds token `n − 1` back. Every driver counts this way
    /// (Python's decode loop passes `len(generated_ids)`), so `@first:N`
    /// steers the prompt's last position and the decode steps producing
    /// tokens 1 through `N − 1`, `N` tokens in all, and `@after:N` those
    /// producing token `N` on.
    pub gen_step: u32,
    pub gates: &'a [f64],
}

impl TriggerState<'_> {
    /// The rest state: no forward driven, every trigger on a response
    /// decode slot with `gen_step` 0, which no generation's decode step
    /// takes (a replay or capture forward runs here).
    pub const REST: TriggerState<'static> = TriggerState {
        prefill: false,
        ends_prompt: false,
        rows: 0,
        thinking: false,
        gen_step: 0,
        gates: &[],
    };
}

/// A lowered steering stack head.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub format: u32,
    pub shape: ModelShape,
    /// `controls[0]` is [`Control::BOTH`] ([`ALWAYS`]); the rest are the
    /// distinct controls the writes use, in first-use order.
    pub controls: Vec<Control>,
    /// The scalar keys gates read, in first-use order.
    pub gate_keys: Vec<String>,
    pub layers: BTreeMap<u32, LayerOps>,
    pub state: Vec<StateDecl>,
    /// What the program reads back each forward: one read per gated probe.
    pub reads: Vec<ReadOp>,
    /// Each gate key's read and channel, parallel to `gate_keys`.
    pub gate_sources: Vec<GateSource>,
}

impl Program {
    /// No writes at all.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Where each control fires on a forward in `state`: one host
    /// evaluation per forward, read by every hook as `frame[control]`.
    pub fn frame(&self, state: &TriggerState<'_>) -> Vec<Fire> {
        self.controls
            .iter()
            .map(|control| {
                let score = control
                    .gate
                    .as_ref()
                    .and_then(|gate| self.gate_keys.iter().position(|k| *k == gate.probe))
                    .and_then(|i| state.gates.get(i).copied())
                    .unwrap_or(f64::NAN);
                control.fire(
                    state.prefill,
                    state.ends_prompt,
                    state.rows,
                    state.thinking,
                    state.gen_step,
                    score,
                )
            })
            .collect()
    }

    /// The per-layer constant offsets when the whole program is one add per
    /// layer, else `None`: every write an always-on affine push (no curved
    /// write, no ablation, no unit write). The compiled path adds these
    /// through persistent buffers; an empty program gives `{}`.
    pub fn static_offsets(&self) -> Option<BTreeMap<u32, Vec<f32>>> {
        let width = self.shape.d_model as usize;
        let mut out = BTreeMap::new();
        for (layer, ops) in &self.layers {
            if !ops.units.is_empty() {
                return None;
            }
            for write in &ops.residual {
                let ResidualWrite::Affine(affine) = write else {
                    return None;
                };
                if affine.control != ALWAYS || affine.ablate.is_some() {
                    return None;
                }
                let offset = out.entry(*layer).or_insert_with(|| vec![0.0_f32; width]);
                if let Some(push) = &affine.push {
                    for (slot, value) in offset.iter_mut().zip(push) {
                        *slot += value;
                    }
                }
            }
        }
        Some(out)
    }
}

pub(crate) fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|v| *v as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Cmp;

    fn program(controls: Vec<Control>, gate_keys: Vec<&str>) -> Program {
        Program {
            format: PROGRAM_FORMAT,
            shape: ModelShape {
                n_layers: 2,
                d_model: 2,
            },
            controls,
            gate_keys: gate_keys.into_iter().map(str::to_owned).collect(),
            layers: BTreeMap::new(),
            state: Vec::new(),
            reads: Vec::new(),
            gate_sources: Vec::new(),
        }
    }

    #[test]
    fn frame_follows_trigger_semantics() {
        let p = program(
            vec![
                Control::BOTH,
                Control::GENERATED_ONLY,
                Control::PROMPT_ONLY,
                Control::AFTER_THINKING,
                Control::THINKING_ONLY,
                Control::first(2),
                Control::after(2),
                Control::when("angry.calm", Cmp::Gt, 0.4),
            ],
            vec!["angry.calm"],
        );
        let frame = |prefill, ends_prompt, rows, thinking, gen_step, score: f64| {
            p.frame(&TriggerState {
                prefill,
                ends_prompt,
                rows,
                thinking,
                gen_step,
                gates: &[score],
            })
        };
        let (t, f) = (true, false);
        let (o, a, l) = (Fire::Off, Fire::All, Fire::Last);
        // A prefill that does not reach the prompt's end: only prompt slots,
        // never a gate.
        assert_eq!(frame(t, f, 8, f, 0, 0.9), vec![a, o, a, o, o, o, o, o]);
        // The prompt's end: generated-scope controls take its last row, in
        // the phase the prompt ends in; a gate still has no score.
        assert_eq!(frame(t, t, 8, f, 0, 0.9), vec![a, l, a, l, o, l, o, o]);
        assert_eq!(frame(t, t, 8, t, 0, 0.9), vec![a, l, a, o, l, l, o, o]);
        // A prompt end of one row is the whole forward.
        assert_eq!(frame(t, t, 1, f, 0, 0.9), vec![a, a, a, a, o, a, o, o]);
        // Rest state (decode step 0, response, no score).
        assert_eq!(p.frame(&TriggerState::REST), vec![a, a, o, a, o, a, o, o]);
        // @first:2 steers generated positions 0 and 1, @after:2 from 2.
        assert_eq!(frame(f, f, 1, f, 1, 0.9)[5..7], [a, o]);
        assert_eq!(frame(f, f, 1, f, 2, 0.9)[5..7], [o, a]);
        // Thinking decode step 3 with a passing gate.
        assert_eq!(frame(f, f, 1, t, 3, 0.9), vec![a, a, o, o, a, o, a, a]);
        // A failing and a missing score shut the gate.
        assert_eq!(frame(f, f, 1, f, 3, 0.1)[7], o);
        assert_eq!(frame(f, f, 1, f, 3, f64::NAN)[7], o);
        // Which controls may fire on a last row alone.
        let last: Vec<bool> = p.controls.iter().map(Control::may_fire_last).collect();
        assert_eq!(last, vec![f, t, f, t, t, t, f, f]);
        assert!(!Control::first(0).may_fire_last());
    }

    #[test]
    fn static_offsets_sum_always_pushes() {
        let mut p = program(vec![Control::BOTH], vec![]);
        let push = |v: [f32; 2]| {
            ResidualWrite::Affine(Affine {
                control: ALWAYS,
                eff_along: 8.0,
                push: Some(v.to_vec()),
                ablate: None,
            })
        };
        p.layers.insert(
            1,
            LayerOps {
                residual: vec![push([1.0, 2.0]), push([0.5, -1.0])],
                units: Vec::new(),
            },
        );
        let offsets = p.static_offsets().expect("static");
        assert_eq!(offsets[&1], vec![1.5, 1.0]);
        p.controls.push(Control::GENERATED_ONLY);
        if let ResidualWrite::Affine(a) = &mut p.layers.get_mut(&1).unwrap().residual[0] {
            a.control = 1;
        }
        assert!(p.static_offsets().is_none());
    }
}
