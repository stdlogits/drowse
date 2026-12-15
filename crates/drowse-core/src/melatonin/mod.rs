//! A [`Program`] as melatonin runs it: its hook-program wire format v1,
//! emitted as data.
//!
//! drowse-core never links melatonin (DESIGN.md §2.5, §8 decision 5). It
//! writes the `(json, buffers)` pair melatonin's single decoder takes
//! (`melatonin_core::decode_hook_program_wire`, reached as
//! `HookProgram.from_wire` / `Model.prepare_hooks_from_wire` in melatonin-py
//! and `prepareHooksFromWire` in the browser), plus what the host loop needs
//! to drive it: each action's control, so a forward's
//! [`Program::frame`] becomes melatonin's per-action active mask
//! ([`MelatoninWire::mask`]), and where each of the program's reads lands
//! in the readback.
//!
//! The mapping (§2.5):
//!
//! | Program op | melatonin actions |
//! |---|---|
//! | affine push | `add{c}` at `resid_post` |
//! | affine ablation | `project_out{read = diag(s)·P, write = B}`, then `add{c + (s⊙μP)·B}`: the projection reads the residual before the push |
//! | dense unit write | `scale_shift_units` on `mlp.act` / `attn.z` (`keep`, `shift` per coordinate), from absolute position 1 |
//! | sparse unit write | `scale_shift_units` on `mlp.act` (neurons) and `mlp.expert_norm` (experts) by `keep`, then `add{Σ biasₙ·downₙ + Σ biasₑ}` on `mlp.out`, all from position 1 |
//! | curved write | the curved kernel ([`crate::curved_wgsl`]) as `custom_wgsl` with one workgroup per row, its foot and warm flag in a state slot the wire declares (`state_slots`; melatonin zeroes it on `Session::reset`), its tile count a uniform |
//! | unit tap | `read_units` at the last position with `before_writes` (a head behind a normed mixer also reads `attn.proj`) |
//! | residual probe | `read` of `resid_post` at the last position, one per layer, shared |
//!
//! A write whose control can fire on the last row alone (a generated-scope
//! control, at the forward that ends the prompt: [`Control::may_fire_last`])
//! is emitted twice, its ordinary actions each followed by the same action
//! at the forward's last position; the mask runs one form or the other
//! ([`Fire::All`] the first, [`Fire::Last`] the second), so melatonin, whose
//! positions are fixed when a program is prepared, steers the prompt's last
//! position as the torch hooks do. A curved write's two forms share its
//! state slot.
//!
//! Actions follow the program, layer by layer (unit writes, then residual
//! writes, curved before affine), then the reads, so on every site the
//! writes run in the program's order. A gate reads a unit before the
//! forward's writes at its site (DESIGN.md §8, decision 12: a gate
//! describes the model's state, not the echo of our own intervention), so a
//! unit tap carries `before_writes` and melatonin runs it in its pre-write
//! pass there; its action id still follows every write, so the ids the
//! active mask indexes do not shift. Writes at earlier sites reach it: an
//! expert's `mlp.expert_norm` is computed from its `mlp.act`, so it sees its
//! neurons' keeps (the torch tap applies them too), and a head's `attn.proj`
//! row, which no program writes, is the projection of the written `attn.z`.
//! A residual probe reads `resid_post` after the writes there, as the torch
//! capture does (see DESIGN.md §2.5). A read is always active; a write is
//! active when its control fires.

pub(crate) mod wire;

use std::collections::BTreeMap;

use serde::Serialize;

use crate::curved_wgsl::pack_curved;
use crate::error::{CoreError, ErrorKind, Result};
use crate::ir::Control;
use crate::naming::{UnitKind, UnitRef, is_unit_namespace, parse_unit_ref};
use crate::program::{
    ALWAYS, Affine, ControlId, Curved, DenseUnits, Fire, Program, ResidualWrite, SparseUnits,
    UnitWrite,
};

pub use wire::HOOK_WIRE_FORMAT;
use wire::{Action, Envelope, Positions, Workgroups};

/// What the emitter needs to know about the model melatonin runs (its
/// `info()` and `sites()`), and the roster's binding of the probes that
/// read the residual.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MelatoninSites {
    pub n_layers: u32,
    pub d_model: u32,
    /// One entry per layer.
    pub layers: Vec<LayerSites>,
    /// Each residual-reading probe (geometry, lens, SAE) the generation's
    /// roster serves, with the layers it reads. A program read that is
    /// neither a unit nor listed here is unbound: its gates stay shut, as a
    /// gate naming no attached probe does in Python.
    pub residual_probes: BTreeMap<String, Vec<u32>>,
}

/// One layer's sites, as far as the emitter cares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerSites {
    /// One head's width in `attn.z` (a DeltaNet's value-head width); `0`
    /// when the layer has no heads to tap.
    pub head_dim: u32,
    /// The layer has `attn.proj`: a norm follows the mixer's output
    /// projection, so a head tap also reads the projection's output (its
    /// row norm undoes the norm's scale).
    pub attn_proj: bool,
    /// The layer has `mlp.proj`: a norm follows the MLP, so `mlp.out` is not
    /// the experts' sum and a sparse write's bias has nowhere to go.
    pub mlp_proj: bool,
}

/// The down-projection column `[D]` of each sparse neuron a program's
/// bias reaches, by layer and neuron (melatonin's
/// `neuron_weights(layer, ids)["down"]` rows); see
/// [`Program::sparse_down_needed`].
pub type SparseDownRows = BTreeMap<u32, BTreeMap<u32, Vec<f32>>>;

/// Where one of the program's reads ([`Program::reads`], same index) lands
/// in a forward's readback, keyed by melatonin read tag.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WireRead {
    /// A unit tap: the unit's last-row activation (a head's `z` slice, an
    /// expert's output norm) under `tag`, and for a head whose mixer output
    /// is normed, the last row of `attn.proj` under `proj_tag`.
    Unit {
        unit: UnitRef,
        tag: String,
        proj_tag: Option<String>,
    },
    /// A residual probe: the last row of `resid_post` at each of its layers.
    Residual { layers: Vec<(u32, String)> },
    /// Nothing on this target serves the probe.
    Unbound,
}

/// One state slot the wire declares (a curved foot).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct WireState {
    pub slot: String,
    pub len: u32,
}

/// A program as melatonin hook-program wire v1, and how to drive it.
#[derive(Clone, Debug, PartialEq)]
pub struct MelatoninWire {
    /// The wire JSON (`{"format": 1, "actions": [...]}`).
    pub json: String,
    /// The out-of-band `f32` payloads the JSON's `*_buf_idx` fields name.
    pub buffers: Vec<Vec<f32>>,
    /// Each action's control (`actions[i]` is melatonin action id `i`);
    /// reads are [`ALWAYS`].
    pub action_controls: Vec<ControlId>,
    /// Whether each action is a write's last-row form, active when its
    /// control fires [`Fire::Last`]; the ordinary form runs on [`Fire::All`].
    pub action_last: Vec<bool>,
    /// The action ids each control gates (both forms), indexed by
    /// [`ControlId`].
    pub control_actions: Vec<Vec<u32>>,
    /// Where each program read lands, parallel to [`Program::reads`].
    pub reads: Vec<WireRead>,
    /// The state slots the session holds (one per curved foot: `n`
    /// coordinates and a warm flag), declared in the JSON's `state_slots`:
    /// melatonin allocates them zeroed and its `Session::reset` zeroes them
    /// in place, so a generation start needs no state bookkeeping.
    pub state: Vec<WireState>,
}

impl MelatoninWire {
    /// melatonin's active mask for a forward whose controls fire as `frame`
    /// ([`Program::frame`]): one entry per action.
    pub fn mask(&self, frame: &[Fire]) -> Result<Vec<bool>> {
        if frame.len() != self.control_actions.len() {
            return Err(CoreError::new(
                ErrorKind::Value,
                format!(
                    "frame has {} entries for {} controls",
                    frame.len(),
                    self.control_actions.len()
                ),
            ));
        }
        Ok(self
            .action_controls
            .iter()
            .zip(&self.action_last)
            .map(|(c, last)| action_active(frame, *c, *last))
            .collect())
    }
}

/// Whether an action of control `control`, in its last-row form or not,
/// runs on a forward whose controls fire as `frame`.
pub(crate) fn action_active(frame: &[Fire], control: ControlId, last: bool) -> bool {
    frame[control as usize] == if last { Fire::Last } else { Fire::All }
}

fn site(layer: u32, point: &str) -> String {
    format!("blocks.{layer}.{point}")
}

/// The unit a probe name taps (`neuron/L8n344`), or `None` for a probe of
/// another family.
fn unit_probe(probe: &str) -> Result<Option<UnitRef>> {
    match probe.split_once('/') {
        Some((namespace, name)) if is_unit_namespace(namespace) => {
            parse_unit_ref(namespace, name).map(Some)
        }
        _ => Ok(None),
    }
}

fn unexecutable(message: String) -> CoreError {
    CoreError::new(ErrorKind::Unexecutable, message)
}

fn value(message: String) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

fn widths(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(value(format!("{what} has width {got}, not d_model {want}")))
    }
}

impl Program {
    /// The sparse neurons whose bias a wire emission adds through their
    /// down columns, by layer (ascending, each list ascending): what
    /// [`Program::to_melatonin_wire`] needs in its [`SparseDownRows`].
    pub fn sparse_down_needed(&self) -> BTreeMap<u32, Vec<u32>> {
        let mut out: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (layer, ops) in &self.layers {
            for write in &ops.units {
                if let UnitWrite::Sparse(sparse) = write {
                    for neuron in &sparse.neurons {
                        if neuron.bias != 0.0 {
                            out.entry(*layer).or_default().push(neuron.index);
                        }
                    }
                }
            }
        }
        for indices in out.values_mut() {
            indices.sort_unstable();
            indices.dedup();
        }
        out
    }

    /// The program as melatonin hook-program wire v1 on the model `sites`
    /// describes; `down` holds the columns [`Program::sparse_down_needed`]
    /// lists. A write melatonin cannot express on this model is an
    /// [`ErrorKind::Unexecutable`] error; sites that disagree with the
    /// program, or a missing down column, are [`ErrorKind::Value`].
    pub fn to_melatonin_wire(
        &self,
        sites: &MelatoninSites,
        down: &SparseDownRows,
    ) -> Result<MelatoninWire> {
        Emitter::new(self, sites, down)?.emit()
    }
}

pub(crate) fn emit_program_into(
    program: &Program,
    sites: &MelatoninSites,
    down: &SparseDownRows,
    actions: &mut Vec<Action>,
    buffers: &mut Vec<Vec<f32>>,
    state: &mut Vec<WireState>,
) -> Result<EmittedActions> {
    Emitter::emit_into(program, sites, down, actions, buffers, state)
}

/// What [`emit_program_into`] appended: each new action's control and form
/// (the last-row form or not), how many of them are writes (the reads
/// follow), and where each program read lands.
pub(crate) struct EmittedActions {
    pub controls: Vec<ControlId>,
    pub last: Vec<bool>,
    pub n_writes: usize,
    pub reads: Vec<WireRead>,
}

struct Emitter<'a> {
    program: &'a Program,
    sites: &'a MelatoninSites,
    down: &'a SparseDownRows,
    d: usize,
    actions: Vec<Action>,
    controls: Vec<ControlId>,
    last: Vec<bool>,
    buffers: Vec<Vec<f32>>,
    state: Vec<WireState>,
}

impl<'a> Emitter<'a> {
    fn new(
        program: &'a Program,
        sites: &'a MelatoninSites,
        down: &'a SparseDownRows,
    ) -> Result<Self> {
        let shape = program.shape;
        if sites.n_layers != shape.n_layers || sites.d_model != shape.d_model {
            return Err(value(format!(
                "the target has {} layers of width {}; the program was composed for {} of {}",
                sites.n_layers, sites.d_model, shape.n_layers, shape.d_model
            )));
        }
        if sites.layers.len() != sites.n_layers as usize {
            return Err(value(format!(
                "the target describes {} layers of {}",
                sites.layers.len(),
                sites.n_layers
            )));
        }
        Ok(Self {
            program,
            sites,
            down,
            d: shape.d_model as usize,
            actions: Vec::new(),
            controls: Vec::new(),
            last: Vec::new(),
            buffers: Vec::new(),
            state: Vec::new(),
        })
    }

    fn layer(&self, layer: u32) -> Result<LayerSites> {
        self.sites
            .layers
            .get(layer as usize)
            .copied()
            .ok_or_else(|| {
                value(format!(
                    "layer {layer} is outside the target ({} layers)",
                    self.sites.n_layers
                ))
            })
    }

    fn buffer(&mut self, data: Vec<f32>) -> usize {
        self.buffers.push(data);
        self.buffers.len() - 1
    }

    /// Register `action` under `control`, followed by its last-row form when
    /// the control can fire on a last row alone.
    fn push(&mut self, control: ControlId, action: Action) {
        let twin = self
            .program
            .controls
            .get(control as usize)
            .is_some_and(Control::may_fire_last)
            .then(|| action.at_last());
        self.actions.push(action);
        self.controls.push(control);
        self.last.push(false);
        if let Some(twin) = twin {
            self.actions.push(twin);
            self.controls.push(control);
            self.last.push(true);
        }
    }

    pub(crate) fn emit_into(
        program: &Program,
        sites: &MelatoninSites,
        down: &SparseDownRows,
        actions: &mut Vec<Action>,
        buffers: &mut Vec<Vec<f32>>,
        state: &mut Vec<WireState>,
    ) -> Result<EmittedActions> {
        let mut emitter = Emitter::new(program, sites, down)?;
        let base_buf = buffers.len();
        emitter.buffers = std::mem::take(buffers);
        emitter.state = std::mem::take(state);
        let base_actions = actions.len();
        emitter.actions = std::mem::take(actions);
        for (layer, ops) in &program.layers {
            emitter.layer(*layer)?;
            for write in &ops.units {
                match write {
                    UnitWrite::Dense(dense) => emitter.dense(*layer, dense),
                    UnitWrite::Sparse(sparse) => emitter.sparse(*layer, sparse)?,
                }
            }
            for write in &ops.residual {
                match write {
                    ResidualWrite::Curved(curved) => emitter.curved(*layer, curved)?,
                    ResidualWrite::Affine(affine) => emitter.affine(*layer, affine)?,
                }
            }
        }
        let n_write_actions = emitter.actions.len() - base_actions;
        let reads = emitter.reads()?;
        debug_assert!(emitter.buffers.len() >= base_buf);
        *actions = emitter.actions;
        *buffers = emitter.buffers;
        *state = emitter.state;
        Ok(EmittedActions {
            controls: emitter.controls,
            last: emitter.last,
            n_writes: n_write_actions,
            reads,
        })
    }

    fn emit(mut self) -> Result<MelatoninWire> {
        let program = self.program;
        for (layer, ops) in &program.layers {
            self.layer(*layer)?;
            for write in &ops.units {
                match write {
                    UnitWrite::Dense(dense) => self.dense(*layer, dense),
                    UnitWrite::Sparse(sparse) => self.sparse(*layer, sparse)?,
                }
            }
            for write in &ops.residual {
                match write {
                    ResidualWrite::Curved(curved) => self.curved(*layer, curved)?,
                    ResidualWrite::Affine(affine) => self.affine(*layer, affine)?,
                }
            }
        }
        let reads = self.reads()?;
        let json = serde_json::to_string(&Envelope {
            format: HOOK_WIRE_FORMAT,
            state_slots: self
                .state
                .iter()
                .map(|s| (s.slot.as_str(), s.len))
                .collect(),
            actions: &self.actions,
        })
        .map_err(|e| CoreError::new(ErrorKind::Runtime, format!("wire JSON: {e}")))?;
        let mut control_actions = vec![Vec::new(); program.controls.len()];
        for (id, control) in self.controls.iter().enumerate() {
            let slot = control_actions.get_mut(*control as usize).ok_or_else(|| {
                value(format!(
                    "a write names control {control} of {}",
                    program.controls.len()
                ))
            })?;
            slot.push(id as u32);
        }
        Ok(MelatoninWire {
            json,
            buffers: self.buffers,
            action_controls: self.controls,
            action_last: self.last,
            control_actions,
            reads,
            state: self.state,
        })
    }

    /// `h += push − ((h·Pᵀ − μPᵀ) ⊙ s)·B` as `project_out{diag(s)·P, B}`
    /// then one `add` of `push + (s ⊙ μPᵀ)·B`.
    fn affine(&mut self, layer: u32, write: &Affine) -> Result<()> {
        let d = self.d;
        let mut constant: Option<Vec<f64>> = match &write.push {
            Some(push) => {
                widths("an affine push", push.len(), d)?;
                Some(push.iter().map(|v| f64::from(*v)).collect())
            }
            None => None,
        };
        if let Some(ablate) = &write.ablate {
            let (read, rows) = (&ablate.read.0, &ablate.write.0);
            let rank = read.rows;
            widths("an ablation's read rows", read.cols, d)?;
            widths("an ablation's write rows", rows.cols, d)?;
            if rows.rows != rank || ablate.scale.len() != rank || ablate.mean_proj.len() != rank {
                return Err(value(format!(
                    "an ablation of rank {rank} has {} write rows, {} scales and {} mean projections",
                    rows.rows,
                    ablate.scale.len(),
                    ablate.mean_proj.len()
                )));
            }
            let mut scaled = Vec::with_capacity(rank * d);
            let shift = constant.get_or_insert_with(|| vec![0.0; d]);
            for k in 0..rank {
                let s = ablate.scale[k];
                scaled.extend(read.row(k).iter().map(|v| v * s));
                let coef = f64::from(s) * f64::from(ablate.mean_proj[k]);
                for (slot, b) in shift.iter_mut().zip(rows.row(k)) {
                    *slot += coef * f64::from(*b);
                }
            }
            let read_buf_idx = self.buffer(scaled);
            let write_buf_idx = self.buffer(rows.data.clone());
            self.push(
                write.control,
                Action::ProjectOut {
                    site: site(layer, "resid_post"),
                    read_buf_idx,
                    write_buf_idx,
                    rank,
                    dim: d,
                    positions: Positions::All,
                },
            );
        }
        if let Some(constant) = constant {
            let buf_idx = self.buffer(constant.iter().map(|v| *v as f32).collect());
            self.push(
                write.control,
                Action::Add {
                    site: site(layer, "resid_post"),
                    buf_idx,
                    positions: Positions::All,
                },
            );
        }
        Ok(())
    }

    /// The curved kernel ([`crate::curved_wgsl`]) as `custom_wgsl` with one
    /// workgroup per row, its foot (`n` coordinates and a warm flag) in the
    /// state slot of the write's [`Program::state`] entry.
    fn curved(&mut self, layer: u32, write: &Curved) -> Result<()> {
        let kernel = pack_curved(write).map_err(|e| {
            unexecutable(format!(
                "curved write '{}' at layer {layer} does not fit the curved kernel: {}",
                write.name, e.message
            ))
        })?;
        if kernel.params.get(5).copied() != Some(self.d as f32) {
            return Err(value(format!(
                "curved write '{}' at layer {layer} has width {}, not d_model {}",
                write.name, write.frame.basis.0.cols, self.d
            )));
        }
        let slot = format!("drowse.foot.{}", write.foot);
        if !self.state.iter().any(|s| s.slot == slot) {
            self.state.push(WireState {
                slot: slot.clone(),
                len: kernel.state_len as u32,
            });
        }
        let params_buf_idx = self.buffer(kernel.params);
        self.push(
            write.control,
            Action::CustomWgsl {
                site: site(layer, "resid_post"),
                source: kernel.source,
                entry_point: kernel.entry_point,
                params_buf_idx,
                uniforms: kernel.uniforms,
                state_slot: slot,
                workgroups: Workgroups::PerRow,
                positions: Positions::All,
            },
        );
        Ok(())
    }

    /// `x[c] ← keep·x[c] + shift` per listed coordinate.
    fn dense(&mut self, layer: u32, write: &DenseUnits) {
        if write.coords.is_empty() {
            return;
        }
        let scale_buf_idx = self.buffer(write.keep.clone());
        let shift_buf_idx = self.buffer(write.shift.clone());
        self.push(
            write.control,
            Action::ScaleShiftUnits {
                site: site(layer, write.point.as_str()),
                indices: write.coords.clone(),
                scale_buf_idx,
                shift_buf_idx,
                unit_width: 1,
                positions: Positions::FromAbs {
                    start: write.from_position,
                },
            },
        );
    }

    /// Each neuron's and expert's activation scaled by its `keep`, and the
    /// group's constant bias (`Σ biasₙ·downₙ + Σ biasₑ`) added to the MLP's
    /// output.
    fn sparse(&mut self, layer: u32, write: &SparseUnits) -> Result<()> {
        if self.layer(layer)?.mlp_proj {
            return Err(unexecutable(format!(
                "a sparse unit write at layer {layer}, whose MLP output is normed: its bias has \
                 no melatonin site"
            )));
        }
        let d = self.d;
        let positions = Positions::FromAbs {
            start: write.from_position,
        };
        if !write.neurons.is_empty() {
            let scale_buf_idx = self.buffer(write.neurons.iter().map(|n| n.keep).collect());
            let shift_buf_idx = self.buffer(vec![0.0]);
            self.push(
                write.control,
                Action::ScaleShiftUnits {
                    site: site(layer, "mlp.act"),
                    indices: write.neurons.iter().map(|n| n.index).collect(),
                    scale_buf_idx,
                    shift_buf_idx,
                    unit_width: 1,
                    positions: positions.clone(),
                },
            );
        }
        if !write.experts.is_empty() {
            let scale_buf_idx = self.buffer(write.experts.iter().map(|e| e.keep).collect());
            let shift_buf_idx = self.buffer(vec![0.0]);
            self.push(
                write.control,
                Action::ScaleShiftUnits {
                    site: site(layer, "mlp.expert_norm"),
                    indices: write.experts.iter().map(|e| e.index).collect(),
                    scale_buf_idx,
                    shift_buf_idx,
                    unit_width: 1,
                    positions: positions.clone(),
                },
            );
        }
        let mut bias = vec![0.0_f64; d];
        let mut any = false;
        for neuron in write.neurons.iter().filter(|n| n.bias != 0.0) {
            let column = self
                .down
                .get(&layer)
                .and_then(|columns| columns.get(&neuron.index))
                .ok_or_else(|| {
                    value(format!(
                        "no down column for neuron {} of layer {layer} (Program.sparse_down_needed)",
                        neuron.index
                    ))
                })?;
            widths("a down column", column.len(), d)?;
            let coef = f64::from(neuron.bias);
            for (slot, w) in bias.iter_mut().zip(column) {
                *slot += coef * f64::from(*w);
            }
            any = true;
        }
        for expert in &write.experts {
            widths("an expert's mean output", expert.bias.len(), d)?;
            if expert.bias.iter().any(|b| *b != 0.0) {
                for (slot, b) in bias.iter_mut().zip(&expert.bias) {
                    *slot += f64::from(*b);
                }
                any = true;
            }
        }
        if any {
            let buf_idx = self.buffer(bias.iter().map(|v| *v as f32).collect());
            self.push(
                write.control,
                Action::Add {
                    site: site(layer, "mlp.out"),
                    buf_idx,
                    positions,
                },
            );
        }
        Ok(())
    }

    /// One read per program read, registered after every write: a unit tap
    /// with `before_writes`, so it sees its site before the writes there; a
    /// residual row after them. Residual rows and `attn.proj` rows are read
    /// once per layer and shared.
    fn reads(&mut self) -> Result<Vec<WireRead>> {
        let mut residual: BTreeMap<u32, String> = BTreeMap::new();
        let mut projections: BTreeMap<u32, String> = BTreeMap::new();
        let mut out = Vec::with_capacity(self.program.reads.len());
        for (index, read) in self.program.reads.iter().enumerate() {
            if let Some(unit) = unit_probe(&read.probe)? {
                let sites = self.layer(unit.layer)?;
                let (point, unit_width) = match unit.kind {
                    UnitKind::Neuron => ("mlp.act", 1),
                    UnitKind::Attn => ("attn.z", 1),
                    UnitKind::Expert => ("mlp.expert_norm", 1),
                    UnitKind::Head if sites.head_dim == 0 => {
                        return Err(value(format!(
                            "{}: the target describes no heads at layer {}",
                            read.probe, unit.layer
                        )));
                    }
                    UnitKind::Head => ("attn.z", sites.head_dim),
                    UnitKind::Query => {
                        return Err(unexecutable(format!(
                            "{}: query neurons are not tapped",
                            read.probe
                        )));
                    }
                };
                let tag = format!("drowse.read.{index}");
                self.push(
                    ALWAYS,
                    Action::ReadUnits {
                        site: site(unit.layer, point),
                        tag: tag.clone(),
                        indices: vec![unit.index],
                        unit_width,
                        positions: Positions::Last,
                        before_writes: true,
                    },
                );
                let proj_tag = if unit.kind == UnitKind::Head && sites.attn_proj {
                    Some(self.shared_read(&mut projections, unit.layer, "attn.proj"))
                } else {
                    None
                };
                out.push(WireRead::Unit {
                    unit,
                    tag,
                    proj_tag,
                });
            } else if let Some(layers) = self.sites.residual_probes.get(&read.probe) {
                let mut tags = Vec::with_capacity(layers.len());
                for layer in layers {
                    self.layer(*layer)?;
                    tags.push((
                        *layer,
                        self.shared_read(&mut residual, *layer, "resid_post"),
                    ));
                }
                out.push(WireRead::Residual { layers: tags });
            } else {
                out.push(WireRead::Unbound);
            }
        }
        Ok(out)
    }

    fn shared_read(&mut self, seen: &mut BTreeMap<u32, String>, layer: u32, point: &str) -> String {
        if let Some(tag) = seen.get(&layer) {
            return tag.clone();
        }
        let tag = format!("drowse.{point}.{layer}");
        self.push(
            ALWAYS,
            Action::Read {
                site: site(layer, point),
                tag: tag.clone(),
                positions: Positions::Last,
                before_writes: false,
            },
        );
        seen.insert(layer, tag.clone());
        tag
    }
}

#[cfg(test)]
mod tests;
