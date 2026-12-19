//! On-device unit-activity replay reducers and head-gram builder for melatonin.
//!
//! Node replay (`session.unit_activity`) reduces every dense block's neuron
//! activations (`blocks.{L}.mlp.act`) and head write norms (`blocks.{L}.attn.z`
//! plus `blocks.{L}.attn.proj` on sandwich-norm models) over all node rows on
//! the GPU without reading `[T, d_ff]` or `[T, H·hd]` back to the host.
//!
//! # Execution model
//!
//! - **Activity reduction (`build_activity_wire` / `Program::to_activity_wire`)**
//!   emits melatonin hook-program wire v1 `custom_wgsl` actions sharing one
//!   persistent `StateBank` slot ([`ACTIVITY_STATE_SLOT`], `"drowse.activity"`),
//!   declared in `state_slots` so melatonin allocates it zeroed and
//!   `Session::reset` zeroes it in place.
//!   - All replay reducer actions are emitted **ahead** of any steering
//!     program's writes on `mlp.act` and `attn.z` (and leave `site_data`
//!     unmodified), so they read pre-write activations while steering writes
//!     apply immediately after (DESIGN.md §8 decision 12; matches torch
//!     `node_replay.py`'s `prepend=True` hooks).
//!   - On sandwich-norm layers (`attn_out_norm_eps.is_some()`), head reduction
//!     splits across `blocks.{L}.attn.z` (`head_norms`, raw `sqrt(max(0, zᵀGz))`
//!     into the shared scratch tail of `"drowse.activity"`) and
//!     `blocks.{L}.attn.proj` (`head_sandwich_scale` multiplies by
//!     `r_ao / scale`, then `head_peak_reduce` updates peaks, traces, and
//!     population). On non-sandwich layers both `head_norms` (with scale applied)
//!     and `head_peak_reduce` run on `blocks.{L}.attn.z`.
//!   - All replay measurement actions stay active (`true`) in
//!     [`ActivityWire::mask`] regardless of `frame` (including out-of-span
//!     all-false frames), and after the final replay segment a single
//!     `session.read_state("drowse.activity")` / `session.getState("drowse.activity")`
//!     feeds [`ActivityWire::decode`].
//! - **Head-gram construction (`pack_head_gram`)** emits a standalone
//!   `run_custom_wgsl` kernel ([`REPLAY_HEAD_GRAM_WGSL`]) that turns one
//!   layer's `head_weights(L, 0..H)["o"]` (`[H·hd, D]`), optional sandwich gain
//!   `gamma`, and optional LayerNorm `centred` flag into symmetric `[H, hd, hd]`
//!   Gram matrices once per loaded model.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::error::{CoreError, ErrorKind, Result};
use crate::melatonin::wire::{Action, Envelope, HOOK_WIRE_FORMAT, Positions, Workgroups};
use crate::melatonin::{
    MelatoninSites, SparseDownRows, WireRead, WireState, action_active, emit_program_into,
};
use crate::naming::{UnitKind, UnitRef};
use crate::program::{ControlId, Fire, Program};
use crate::reads::UNIT_SCALE_FLOOR;

/// Name of the single shared `StateBank` slot holding all layers' reduced
/// activity peaks, requested traces, optional population, and shared per-row
/// head scratch.
pub const ACTIVITY_STATE_SLOT: &str = "drowse.activity";

/// WGSL source for the per-layer neuron activity reducer (`blocks.{L}.mlp.act`).
pub const REPLAY_NEURON_WGSL: &str = include_str!("../wgsl/replay_neuron.wgsl");
/// Compute entry point in [`REPLAY_NEURON_WGSL`].
pub const REPLAY_NEURON_ENTRY_POINT: &str = "main";

/// WGSL source for the per-layer head activity reducers (`blocks.{L}.attn.z`
/// and optional `blocks.{L}.attn.proj`).
pub const REPLAY_HEAD_WGSL: &str = include_str!("../wgsl/replay_head.wgsl");
/// Entry point computing per-row head write norms on `blocks.{L}.attn.z`.
pub const REPLAY_HEAD_NORMS_ENTRY_POINT: &str = "head_norms";
/// Entry point applying sandwich-norm scaling on `blocks.{L}.attn.proj`.
pub const REPLAY_HEAD_SANDWICH_ENTRY_POINT: &str = "head_sandwich_scale";
/// Entry point reducing per-row head values into peaks, traces and population.
pub const REPLAY_HEAD_REDUCE_ENTRY_POINT: &str = "head_peak_reduce";

/// WGSL source for the standalone per-layer head write Gram builder.
pub const REPLAY_HEAD_GRAM_WGSL: &str = include_str!("../wgsl/replay_head_gram.wgsl");
/// Compute entry point in [`REPLAY_HEAD_GRAM_WGSL`].
pub const REPLAY_HEAD_GRAM_ENTRY_POINT: &str = "main";

/// Maximum `head_dim` supported by [`REPLAY_HEAD_WGSL`] shared-memory `z_h` cache.
pub const MAX_HEAD_DIM: u32 = 512;

/// WebGPU minimum `maxComputeWorkgroupsPerDimension`.
const MAX_WORKGROUPS_PER_DIM: u32 = 65_535;

/// Largest integer magnitude exactly representable in IEEE 754 `f32`.
const MAX_EXACT_F32_INT: i64 = 1 << 24;

/// Sentinel uniform value indicating no population capture for a layer/replay.
const NO_POP: u32 = u32::MAX;

fn value_err(msg: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, msg)
}

fn request_err(msg: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Request, msg)
}

fn unexecutable_err(msg: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Unexecutable, msg)
}

fn site(layer: u32, point: &str) -> String {
    format!("blocks.{layer}.{point}")
}

fn clamp_scale(v: f32, what: &str) -> Result<f32> {
    if !v.is_finite() {
        return Err(value_err(format!("{what} must be finite, got {v}")));
    }
    let floor = UNIT_SCALE_FLOOR as f32;
    Ok(if v < floor { floor } else { v })
}

// ------------------------------------------------------------ head grams ---

/// A packed head write Gram kernel ready for melatonin's standalone
/// `run_custom_wgsl` (`data = head_weights["o"]` shaped `[n_heads * head_dim, d_model]`).
#[derive(Clone, Debug, PartialEq)]
pub struct HeadGramKernel {
    pub source: &'static str,
    pub entry_point: &'static str,
    pub params: Vec<f32>,
    pub uniforms: [u32; 8],
    pub workgroups: [u32; 3],
    pub state_len: usize,
}

/// Pack parameters for [`REPLAY_HEAD_GRAM_WGSL`] to compute one layer's
/// `[n_heads, head_dim, head_dim]` write Gram matrices on GPU via
/// `melatonin.run_custom_wgsl`.
///
/// `gamma` is the post-attention sandwich norm's effective gain `[d_model]`
/// (from `model.norm_weights("blocks.{L}.attn.post_norm")["weight"]`), or
/// `None` without a sandwich norm. Set `centred = true` on LayerNorm models
/// (GPT-2, Pythia) to centre each output column over `d_model` before scaling,
/// matching `drowse.model.units.head_write_matrix`.
pub fn pack_head_gram(
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    gamma: Option<&[f32]>,
    centred: bool,
) -> Result<HeadGramKernel> {
    if n_heads == 0 || head_dim == 0 || d_model == 0 {
        return Err(value_err(format!(
            "head gram dimensions must be >= 1, got n_heads={n_heads}, head_dim={head_dim}, d_model={d_model}"
        )));
    }
    let wg_xy = head_dim.div_ceil(16);
    if wg_xy > MAX_WORKGROUPS_PER_DIM || n_heads > MAX_WORKGROUPS_PER_DIM {
        return Err(unexecutable_err(format!(
            "head gram dispatch [{wg_xy}, {wg_xy}, {n_heads}] exceeds WebGPU workgroup limit {MAX_WORKGROUPS_PER_DIM}"
        )));
    }
    let mut flags: u32 = 0;
    let params = match gamma {
        Some(g) => {
            if g.len() != d_model as usize {
                return Err(value_err(format!(
                    "head gram gamma length {} != d_model {d_model}",
                    g.len()
                )));
            }
            flags |= 1;
            g.to_vec()
        }
        None => Vec::new(),
    };
    if centred {
        flags |= 2;
    }
    let n_k_tiles = d_model.div_ceil(16);
    let state_len = (n_heads as usize)
        .checked_mul(head_dim as usize)
        .and_then(|v| v.checked_mul(head_dim as usize))
        .ok_or_else(|| value_err("head gram state_len overflow"))?;
    Ok(HeadGramKernel {
        source: REPLAY_HEAD_GRAM_WGSL,
        entry_point: REPLAY_HEAD_GRAM_ENTRY_POINT,
        params,
        uniforms: [n_heads, head_dim, d_model, flags, n_k_tiles, 0, 0, 0],
        workgroups: [wg_xy, wg_xy, n_heads],
        state_len,
    })
}

/// CPU f64-accumulated reference for one layer's head write Gram matrices
/// `[n_heads, head_dim, head_dim]` from `o` shaped `[n_heads * head_dim, d_model]`.
pub fn compute_head_grams_cpu(
    o: &[f32],
    n_heads: u32,
    head_dim: u32,
    d_model: u32,
    gamma: Option<&[f32]>,
    centred: bool,
) -> Result<Vec<f32>> {
    let h_n = n_heads as usize;
    let hd = head_dim as usize;
    let d = d_model as usize;
    if h_n == 0 || hd == 0 || d == 0 {
        return Err(value_err("head gram dimensions must be >= 1"));
    }
    if o.len() != h_n * hd * d {
        return Err(value_err(format!(
            "head weights o length {} != {h_n} * {hd} * {d}",
            o.len()
        )));
    }
    if let Some(g) = gamma
        && g.len() != d
    {
        return Err(value_err(format!(
            "head gram gamma length {} != d_model {d}",
            g.len()
        )));
    }
    let mut out = vec![0.0_f32; h_n * hd * hd];
    let mut work = vec![0.0_f64; hd * d];
    for h in 0..h_n {
        let base_o = h * hd * d;
        for a in 0..hd {
            let row = &o[base_o + a * d..base_o + (a + 1) * d];
            let mean = if centred {
                row.iter().map(|&v| f64::from(v)).sum::<f64>() / (d as f64)
            } else {
                0.0
            };
            let dst = &mut work[a * d..(a + 1) * d];
            match gamma {
                Some(g) => {
                    for (k, (&v, &gk)) in row.iter().zip(g).enumerate() {
                        dst[k] = (f64::from(v) - mean) * f64::from(gk);
                    }
                }
                None => {
                    for (k, &v) in row.iter().enumerate() {
                        dst[k] = f64::from(v) - mean;
                    }
                }
            }
        }
        let base_g = h * hd * hd;
        for a in 0..hd {
            let ra = &work[a * d..(a + 1) * d];
            for b in a..hd {
                let rb = &work[b * d..(b + 1) * d];
                let dot: f64 = ra.iter().zip(rb).map(|(&x, &y)| x * y).sum();
                let v = dot as f32;
                out[base_g + a * hd + b] = v;
                out[base_g + b * hd + a] = v;
            }
        }
    }
    Ok(out)
}

// -------------------------------------------------------------- activity ---

/// One contiguous span mapping node token rows to absolute forward positions:
/// row `first_row + i` (`0 <= i < rows`) is produced at absolute position
/// `first_position + i` (positions `< 1` are sink or unproduced and read `0.0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivitySpan {
    pub first_row: u32,
    pub rows: u32,
    pub first_position: i32,
}

/// Which unit kind an activity entry addresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActivityKind {
    Mlp,
    Head,
}

impl ActivityKind {
    pub fn as_str(self) -> &'static str {
        self.unit_kind().name()
    }

    pub fn unit_kind(self) -> UnitKind {
        match self {
            ActivityKind::Mlp => UnitKind::Mlp,
            ActivityKind::Head => UnitKind::Head,
        }
    }
}

/// One requested per-token trace `(kind, layer, index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ActivityTrace {
    pub kind: ActivityKind,
    pub layer: u32,
    pub index: u32,
}

/// Per-layer inputs for unit activity reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityLayer {
    /// A Gated DeltaNet layer: its heads are V heads (`L21/V19`), not Q heads.
    pub deltanet: bool,
    pub d_ff: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    /// `Some(eps)` when a post-attention sandwich norm follows `o_proj`
    /// (`blocks.{L}.attn.proj` exists); `None` otherwise.
    pub attn_out_norm_eps: Option<f32>,
    /// Positive-pole soft reading scales `[d_ff]` (clamped to `>= UNIT_SCALE_FLOOR`).
    pub neuron_scale_plus: Vec<f32>,
    /// Negative-pole soft reading scales `[d_ff]` (clamped to `>= UNIT_SCALE_FLOOR`).
    pub neuron_scale_minus: Vec<f32>,
    /// Head soft reading scales `[n_heads]` (clamped to `>= UNIT_SCALE_FLOOR`).
    pub head_scale: Vec<f32>,
    /// Head write Gram matrices `[n_heads * head_dim * head_dim]`, row-major.
    pub head_grams: Vec<f32>,
}

/// Complete specification of a node-replay unit activity reduction.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityPlan {
    pub layers: Vec<ActivityLayer>,
    /// Total number of token rows in the node (`raw_ids.len()`).
    pub row_count: u32,
    /// Disjoint spans mapping node rows to absolute forward positions.
    pub spans: Vec<ActivitySpan>,
    /// Distinct units whose full `[row_count]` traces are recorded.
    pub traces: Vec<ActivityTrace>,
    /// Optional node row whose whole population is recorded.
    pub population_row: Option<u32>,
    /// Layers included in `population` (empty when `population_row` is `None`;
    /// when `population_row` is `Some` and empty, defaults to all layers).
    pub population_layers: Vec<u32>,
}

/// One decoded unit peak (`drowse/loom/node_replay.py::ActivityPeak`).
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityPeak {
    pub kind: ActivityKind,
    pub layer: u32,
    pub index: u32,
    /// A V head's peak (its layer is a Gated DeltaNet's).
    pub deltanet: bool,
    pub peak: f32,
    pub raw_index: u32,
    pub rank: f32,
}

impl ActivityPeak {
    pub fn unit(&self) -> UnitRef {
        UnitRef {
            kind: self.kind.unit_kind(),
            layer: self.layer,
            index: self.index,
            deltanet: self.deltanet,
        }
    }
}

/// One layer's decoded population at `population_row`.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityPopulationLayer {
    pub layer: u32,
    pub neurons: Vec<f32>,
    pub heads: Vec<f32>,
}

/// Decoded output of a finished unit-activity replay.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityResult {
    /// Up to `top` neurons (ranked by `rank` desc, layer asc, index asc)
    /// followed by up to `top` heads; units with no non-sink row are omitted.
    pub top: Vec<ActivityPeak>,
    /// Full `[row_count]` trace per requested unit in `plan.traces` order.
    pub traces: Vec<Vec<f32>>,
    /// Per-layer population at `population_row` in ascending layer order, or
    /// `None` when no population was requested.
    pub population: Option<Vec<ActivityPopulationLayer>>,
}

/// Internal layout of the single shared `"drowse.activity"` state slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivityLayout {
    pub row_count: u32,
    pub n_traces: u32,
    pub traces_off: u32,
    pub population_row: Option<u32>,
    pub head_scratch_off: u32,
    pub state_len: usize,
    pub layers: Vec<ActivityLayerLayout>,
}

/// Per-layer slice offsets inside `"drowse.activity"`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivityLayerLayout {
    pub layer: u32,
    pub deltanet: bool,
    pub d_ff: u32,
    pub n_heads: u32,
    pub neuron_peak_off: u32,
    pub head_peak_off: u32,
    pub neuron_pop_off: Option<u32>,
    pub head_pop_off: Option<u32>,
}

/// A compiled activity replay wire (optionally composed with a steering
/// [`Program`]) and its state decoder.
#[derive(Clone, Debug, PartialEq)]
pub struct ActivityWire {
    /// Melatonin hook-program wire v1 JSON (`{"format": 1, "state_slots": ..., "actions": [...]}`).
    pub json: String,
    /// Out-of-band `f32` payload buffers indexed by `*_buf_idx` in `json`.
    pub buffers: Vec<Vec<f32>>,
    /// Name of the single `StateBank` slot holding reduced activity state (`"drowse.activity"`).
    pub state_slot: String,
    /// Element count (`f32`) of `state_slot`.
    pub state_len: usize,
    /// Number of replay reducer actions prefixed ahead of any steering actions.
    pub replay_actions: usize,
    /// Total action count (`replay_actions + steering_actions`).
    pub num_actions: usize,
    /// Control id for each steering write action (indices `replay_actions .. replay_actions + steering_write_controls.len()`).
    pub steering_write_controls: Vec<ControlId>,
    /// Whether each steering write action is its write's last-row form
    /// (parallel to `steering_write_controls`; see the wire's `action_last`).
    pub steering_write_last: Vec<bool>,
    /// Number of trailing steering read actions (always active in `mask`).
    pub steering_read_actions: usize,
    /// The action ids in `json` each steering control gates, indexed by `ControlId` (empty when unsteered).
    pub control_actions: Vec<Vec<u32>>,
    /// Where each steering program read lands, parallel to `Program::reads` (empty when unsteered).
    pub reads: Vec<WireRead>,
    /// Every state slot declared in `json`'s `state_slots` (activity slot plus any curved feet).
    pub state: Vec<WireState>,
    /// State layout used by [`ActivityWire::decode`].
    pub layout: ActivityLayout,
}

impl ActivityWire {
    /// Melatonin active mask for one replay forward.
    ///
    /// Replay reducer actions and steering gate reads stay `true`
    /// unconditionally (measurements are never gated, including on out-of-span
    /// all-off frames); steering write actions follow `frame[control]`, a
    /// write's last-row form running on [`Fire::Last`] and its ordinary form
    /// on [`Fire::All`]. When unsteered (`control_actions.is_empty()`),
    /// `frame` must be empty.
    pub fn mask(&self, frame: &[Fire]) -> Result<Vec<bool>> {
        if frame.len() != self.control_actions.len() {
            return Err(value_err(format!(
                "frame has {} entries for {} controls",
                frame.len(),
                self.control_actions.len()
            )));
        }
        let mut out = Vec::with_capacity(self.num_actions);
        out.resize(self.replay_actions, true);
        for (&cid, &last) in self
            .steering_write_controls
            .iter()
            .zip(&self.steering_write_last)
        {
            out.push(action_active(frame, cid, last));
        }
        out.extend(std::iter::repeat_n(true, self.steering_read_actions));
        debug_assert_eq!(out.len(), self.num_actions);
        Ok(out)
    }

    /// Decode the read-back `"drowse.activity"` state buffer into ranked top
    /// units (up to `top` neurons followed by up to `top` heads), traces, and
    /// optional population.
    pub fn decode(&self, state: &[f32], top: usize) -> Result<ActivityResult> {
        decode_activity(&self.layout, state, top)
    }
}

/// Build an unsteered unit-activity replay wire.
pub fn build_activity_wire(plan: &ActivityPlan) -> Result<ActivityWire> {
    build_activity_wire_with_steering(plan, None)
}

/// Build a unit-activity replay wire optionally composed with a steering
/// [`Program`]. Replay reducer actions are registered ahead of any steering
/// writes on `mlp.act` and `attn.z` so they observe pre-write activations.
pub fn build_activity_wire_with_steering(
    plan: &ActivityPlan,
    steering: Option<(&Program, &MelatoninSites, &SparseDownRows)>,
) -> Result<ActivityWire> {
    let n_layers = plan.layers.len();
    if n_layers == 0 {
        return Err(value_err("activity plan needs at least one layer"));
    }
    if plan.row_count == 0 {
        return Err(value_err("activity plan row_count must be >= 1"));
    }
    if i64::from(plan.row_count) >= MAX_EXACT_F32_INT {
        return Err(value_err(format!(
            "activity plan row_count {} exceeds exact f32 integer range",
            plan.row_count
        )));
    }
    if plan.spans.is_empty() {
        return Err(value_err("activity plan needs at least one span"));
    }
    if plan.spans.len() > u16::MAX as usize {
        return Err(value_err(format!(
            "activity plan has {} spans (max {})",
            plan.spans.len(),
            u16::MAX
        )));
    }

    // Validate spans (bounds, exact f32 integer range, disjoint rows & positions).
    for (idx, sp) in plan.spans.iter().enumerate() {
        if sp.rows == 0 {
            return Err(value_err(format!("activity span {idx} rows must be >= 1")));
        }
        let end_row = u64::from(sp.first_row) + u64::from(sp.rows);
        if end_row > u64::from(plan.row_count) {
            return Err(value_err(format!(
                "activity span {idx} rows [{}..{end_row}) exceed row_count {}",
                sp.first_row, plan.row_count
            )));
        }
        let pos_lo = i64::from(sp.first_position);
        let pos_hi = pos_lo + i64::from(sp.rows);
        if pos_lo.abs() > MAX_EXACT_F32_INT || pos_hi.abs() > MAX_EXACT_F32_INT {
            return Err(value_err(format!(
                "activity span {idx} positions [{pos_lo}..{pos_hi}) exceed exact f32 integer range"
            )));
        }
    }
    for i in 0..plan.spans.len() {
        let a = plan.spans[i];
        let a_r0 = a.first_row;
        let a_r1 = a.first_row + a.rows;
        let a_p0 = i64::from(a.first_position).max(1);
        let a_p1 = i64::from(a.first_position) + i64::from(a.rows);
        for b in &plan.spans[i + 1..] {
            let b_r0 = b.first_row;
            let b_r1 = b.first_row + b.rows;
            if a_r0 < b_r1 && b_r0 < a_r1 {
                return Err(value_err("activity spans overlap in row indices"));
            }
            let b_p0 = i64::from(b.first_position).max(1);
            let b_p1 = i64::from(b.first_position) + i64::from(b.rows);
            if a_p0 < a_p1 && b_p0 < b_p1 && a_p0 < b_p1 && b_p0 < a_p1 {
                return Err(value_err(
                    "activity spans overlap in positive producing positions",
                ));
            }
        }
    }

    // Validate layers.
    let mut max_heads: u32 = 0;
    for (layer_idx, layer) in plan.layers.iter().enumerate() {
        let d_ff = layer.d_ff as usize;
        if d_ff > 0 {
            if layer.neuron_scale_plus.len() != d_ff || layer.neuron_scale_minus.len() != d_ff {
                return Err(value_err(format!(
                    "layer {layer_idx} neuron scales len ({}, {}) != d_ff {d_ff}",
                    layer.neuron_scale_plus.len(),
                    layer.neuron_scale_minus.len()
                )));
            }
            if layer.d_ff.div_ceil(256) > MAX_WORKGROUPS_PER_DIM {
                return Err(unexecutable_err(format!(
                    "layer {layer_idx} d_ff {} exceeds workgroup limit",
                    layer.d_ff
                )));
            }
        }
        let h = layer.n_heads as usize;
        let hd = layer.head_dim as usize;
        if h > 0 {
            if layer.head_dim == 0 {
                return Err(value_err(format!(
                    "layer {layer_idx} has {h} heads with head_dim 0"
                )));
            }
            if layer.head_dim > MAX_HEAD_DIM {
                return Err(unexecutable_err(format!(
                    "layer {layer_idx} head_dim {} exceeds replay kernel limit {MAX_HEAD_DIM}",
                    layer.head_dim
                )));
            }
            if layer.head_scale.len() != h {
                return Err(value_err(format!(
                    "layer {layer_idx} head_scale len {} != n_heads {h}",
                    layer.head_scale.len()
                )));
            }
            if layer.head_grams.len() != h * hd * hd {
                return Err(value_err(format!(
                    "layer {layer_idx} head_grams len {} != {h} * {hd} * {hd}",
                    layer.head_grams.len()
                )));
            }
            if layer.n_heads.div_ceil(64) > MAX_WORKGROUPS_PER_DIM {
                return Err(unexecutable_err(format!(
                    "layer {layer_idx} n_heads {} exceeds workgroup limit",
                    layer.n_heads
                )));
            }
            max_heads = max_heads.max(layer.n_heads);
        }
        if let Some(eps) = layer.attn_out_norm_eps
            && (!eps.is_finite() || eps < 0.0)
        {
            return Err(value_err(format!(
                "layer {layer_idx} attn_out_norm_eps must be finite and >= 0, got {eps}"
            )));
        }
    }

    // Validate steering compatibility if present.
    if let Some((_program, sites, _down)) = steering {
        if sites.n_layers as usize != n_layers || sites.layers.len() != n_layers {
            return Err(value_err(format!(
                "activity plan has {n_layers} layers, melatonin sites describes {}",
                sites.n_layers
            )));
        }
        for (layer_idx, (layer, lsite)) in plan.layers.iter().zip(&sites.layers).enumerate() {
            if layer.n_heads > 0 && layer.attn_out_norm_eps.is_some() != lsite.attn_proj {
                return Err(value_err(format!(
                    "layer {layer_idx} sandwich norm ({}) disagrees with melatonin sites.attn_proj ({})",
                    layer.attn_out_norm_eps.is_some(),
                    lsite.attn_proj
                )));
            }
            if layer.n_heads > 0 && lsite.head_dim != 0 && layer.head_dim != lsite.head_dim {
                return Err(value_err(format!(
                    "layer {layer_idx} head_dim {} disagrees with melatonin sites.head_dim {}",
                    layer.head_dim, lsite.head_dim
                )));
            }
        }
    }

    // Validate traces and group per layer.
    let mut layer_neuron_traces: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_layers];
    let mut layer_head_traces: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_layers];
    for (slot, tr) in plan.traces.iter().enumerate() {
        let l = tr.layer as usize;
        if l >= n_layers {
            return Err(value_err(format!(
                "trace unit layer {} out of range (0..{n_layers})",
                tr.layer
            )));
        }
        if plan.traces[..slot].contains(tr) {
            return Err(request_err("units names a unit twice"));
        }
        match tr.kind {
            ActivityKind::Mlp => {
                if tr.index >= plan.layers[l].d_ff {
                    return Err(value_err(format!(
                        "trace neuron {} out of range at layer {} (d_ff={})",
                        tr.index, tr.layer, plan.layers[l].d_ff
                    )));
                }
                layer_neuron_traces[l].push((tr.index, slot as u32));
            }
            ActivityKind::Head => {
                if tr.index >= plan.layers[l].n_heads {
                    return Err(value_err(format!(
                        "trace head {} out of range at layer {} (n_heads={})",
                        tr.index, tr.layer, plan.layers[l].n_heads
                    )));
                }
                layer_head_traces[l].push((tr.index, slot as u32));
            }
        }
    }
    for (l, htr) in layer_head_traces.iter().enumerate() {
        if htr.len() > u16::MAX as usize {
            return Err(value_err(format!(
                "layer {l} has {} head traces (max {})",
                htr.len(),
                u16::MAX
            )));
        }
    }

    // Validate population request.
    let mut pop_mask = vec![false; n_layers];
    if let Some(pop_row) = plan.population_row {
        if pop_row >= plan.row_count {
            return Err(value_err(format!(
                "population_row {pop_row} out of range (row_count={})",
                plan.row_count
            )));
        }
        if plan.population_layers.is_empty() {
            pop_mask.fill(true);
        } else {
            for &l in &plan.population_layers {
                let idx = l as usize;
                if idx >= n_layers {
                    return Err(value_err(format!(
                        "population layer {l} out of range (0..{n_layers})"
                    )));
                }
                if pop_mask[idx] {
                    return Err(value_err(format!("duplicate population layer {l}")));
                }
                pop_mask[idx] = true;
            }
        }
    } else if !plan.population_layers.is_empty() {
        return Err(request_err(
            "layers selects a population, which needs raw_index",
        ));
    }

    // Compute unified "drowse.activity" state slot layout.
    let mut cursor: usize = 0;
    let mut neuron_peak_offs = vec![0u32; n_layers];
    let mut head_peak_offs = vec![0u32; n_layers];
    for (l, layer) in plan.layers.iter().enumerate() {
        neuron_peak_offs[l] = cursor as u32;
        cursor = cursor
            .checked_add(2 * layer.d_ff as usize)
            .ok_or_else(|| value_err("activity state_len overflow"))?;
    }
    for (l, layer) in plan.layers.iter().enumerate() {
        head_peak_offs[l] = cursor as u32;
        cursor = cursor
            .checked_add(2 * layer.n_heads as usize)
            .ok_or_else(|| value_err("activity state_len overflow"))?;
    }
    let traces_off = cursor as u32;
    cursor = cursor
        .checked_add(plan.traces.len() * plan.row_count as usize)
        .ok_or_else(|| value_err("activity state_len overflow"))?;
    let mut neuron_pop_offs = vec![None; n_layers];
    let mut head_pop_offs = vec![None; n_layers];
    if plan.population_row.is_some() {
        for (l, layer) in plan.layers.iter().enumerate() {
            if pop_mask[l] {
                neuron_pop_offs[l] = Some(cursor as u32);
                cursor = cursor
                    .checked_add(layer.d_ff as usize)
                    .ok_or_else(|| value_err("activity state_len overflow"))?;
                head_pop_offs[l] = Some(cursor as u32);
                cursor = cursor
                    .checked_add(layer.n_heads as usize)
                    .ok_or_else(|| value_err("activity state_len overflow"))?;
            }
        }
    }
    let head_scratch_off = cursor as u32;
    if max_heads > 0 {
        cursor = cursor
            .checked_add((plan.row_count as usize) * (max_heads as usize))
            .ok_or_else(|| value_err("activity state_len overflow"))?;
    }
    if cursor == 0 {
        return Err(value_err("activity plan has no units to reduce"));
    }
    if cursor > u32::MAX as usize {
        return Err(value_err("activity state_len exceeds u32 range"));
    }
    let state_len = cursor;

    let mut layer_layouts = Vec::with_capacity(n_layers);
    for (l, layer) in plan.layers.iter().enumerate() {
        layer_layouts.push(ActivityLayerLayout {
            layer: l as u32,
            deltanet: layer.deltanet,
            d_ff: layer.d_ff,
            n_heads: layer.n_heads,
            neuron_peak_off: neuron_peak_offs[l],
            head_peak_off: head_peak_offs[l],
            neuron_pop_off: neuron_pop_offs[l],
            head_pop_off: head_pop_offs[l],
        });
    }
    let layout = ActivityLayout {
        row_count: plan.row_count,
        n_traces: plan.traces.len() as u32,
        traces_off,
        population_row: plan.population_row,
        head_scratch_off,
        state_len,
        layers: layer_layouts,
    };

    // Pack flat spans once.
    let mut spans_flat = Vec::with_capacity(plan.spans.len() * 3);
    for sp in &plan.spans {
        spans_flat.push(sp.first_row as f32);
        spans_flat.push(sp.rows as f32);
        spans_flat.push(sp.first_position as f32);
    }
    let n_spans = plan.spans.len() as u32;
    let pop_row_u32 = plan.population_row.unwrap_or(NO_POP);

    let mut actions: Vec<Action> = Vec::new();
    let mut buffers: Vec<Vec<f32>> = Vec::new();
    let mut state: Vec<WireState> = vec![WireState {
        slot: ACTIVITY_STATE_SLOT.to_owned(),
        len: state_len as u32,
    }];

    let push_buf = |buffers: &mut Vec<Vec<f32>>, data: Vec<f32>| -> usize {
        buffers.push(data);
        buffers.len() - 1
    };

    // Emit replay reducer actions layer by layer.
    for (l, layer) in plan.layers.iter().enumerate() {
        let layer_u32 = l as u32;

        // 1. Head reducers (on attn.z, plus attn.proj if sandwich).
        if layer.n_heads > 0 {
            let mut clamped_head_scales = Vec::with_capacity(layer.n_heads as usize);
            for (h, &s) in layer.head_scale.iter().enumerate() {
                clamped_head_scales.push(clamp_scale(s, &format!("L{l} head {h} scale"))?);
            }
            let sandwich = layer.attn_out_norm_eps.is_some();

            // Stage A: head_norms on blocks.{L}.attn.z
            let mut norms_params = Vec::with_capacity(
                spans_flat.len() + clamped_head_scales.len() + layer.head_grams.len(),
            );
            norms_params.extend_from_slice(&spans_flat);
            norms_params.extend_from_slice(&clamped_head_scales);
            norms_params.extend_from_slice(&layer.head_grams);
            let norms_buf = push_buf(&mut buffers, norms_params);
            actions.push(Action::CustomWgsl {
                site: site(layer_u32, "attn.z"),
                source: REPLAY_HEAD_WGSL,
                entry_point: REPLAY_HEAD_NORMS_ENTRY_POINT,
                params_buf_idx: norms_buf,
                uniforms: vec![
                    layer.n_heads,
                    layer.head_dim,
                    head_scratch_off,
                    n_spans,
                    if sandwich { 0 } else { 1 },
                ],
                state_slot: ACTIVITY_STATE_SLOT.to_owned(),
                workgroups: Workgroups::PerRow,
                positions: Positions::All,
            });

            // Optional Stage B1 (sandwich): head_sandwich_scale on blocks.{L}.attn.proj
            let reduce_site = if let Some(eps) = layer.attn_out_norm_eps {
                let mut sw_params =
                    Vec::with_capacity(1 + spans_flat.len() + clamped_head_scales.len());
                sw_params.push(eps);
                sw_params.extend_from_slice(&spans_flat);
                sw_params.extend_from_slice(&clamped_head_scales);
                let sw_buf = push_buf(&mut buffers, sw_params);
                actions.push(Action::CustomWgsl {
                    site: site(layer_u32, "attn.proj"),
                    source: REPLAY_HEAD_WGSL,
                    entry_point: REPLAY_HEAD_SANDWICH_ENTRY_POINT,
                    params_buf_idx: sw_buf,
                    uniforms: vec![layer.n_heads, head_scratch_off, n_spans],
                    state_slot: ACTIVITY_STATE_SLOT.to_owned(),
                    workgroups: Workgroups::PerRow,
                    positions: Positions::All,
                });
                site(layer_u32, "attn.proj")
            } else {
                site(layer_u32, "attn.z")
            };

            // Stage B2: head_peak_reduce on reduce_site
            let htr = &layer_head_traces[l];
            let mut red_params = Vec::with_capacity(spans_flat.len() + 2 * htr.len());
            red_params.extend_from_slice(&spans_flat);
            for &(unit_idx, trace_slot) in htr {
                red_params.push(unit_idx as f32);
                red_params.push(trace_slot as f32);
            }
            let red_buf = push_buf(&mut buffers, red_params);
            let packed_counts = (n_spans & 0xFFFF) | (((htr.len() as u32) & 0xFFFF) << 16);
            actions.push(Action::CustomWgsl {
                site: reduce_site,
                source: REPLAY_HEAD_WGSL,
                entry_point: REPLAY_HEAD_REDUCE_ENTRY_POINT,
                params_buf_idx: red_buf,
                uniforms: vec![
                    layer.n_heads,
                    plan.row_count,
                    head_peak_offs[l],
                    traces_off,
                    head_pop_offs[l].unwrap_or(NO_POP),
                    pop_row_u32,
                    head_scratch_off,
                    packed_counts,
                ],
                state_slot: ACTIVITY_STATE_SLOT.to_owned(),
                workgroups: Workgroups::Explicit {
                    dims: [layer.n_heads.div_ceil(64), 1, 1],
                },
                positions: Positions::All,
            });
        }

        // 2. Neuron reducer on blocks.{L}.mlp.act
        if layer.d_ff > 0 {
            let ntr = &layer_neuron_traces[l];
            let mut n_params =
                Vec::with_capacity(spans_flat.len() + 2 * ntr.len() + 2 * layer.d_ff as usize);
            n_params.extend_from_slice(&spans_flat);
            for &(unit_idx, trace_slot) in ntr {
                n_params.push(unit_idx as f32);
                n_params.push(trace_slot as f32);
            }
            for (u, &s) in layer.neuron_scale_plus.iter().enumerate() {
                n_params.push(clamp_scale(s, &format!("L{l} neuron {u} + scale"))?);
            }
            for (u, &s) in layer.neuron_scale_minus.iter().enumerate() {
                n_params.push(clamp_scale(s, &format!("L{l} neuron {u} - scale"))?);
            }
            let n_buf = push_buf(&mut buffers, n_params);
            actions.push(Action::CustomWgsl {
                site: site(layer_u32, "mlp.act"),
                source: REPLAY_NEURON_WGSL,
                entry_point: REPLAY_NEURON_ENTRY_POINT,
                params_buf_idx: n_buf,
                uniforms: vec![
                    layer.d_ff,
                    plan.row_count,
                    neuron_peak_offs[l],
                    traces_off,
                    neuron_pop_offs[l].unwrap_or(NO_POP),
                    pop_row_u32,
                    n_spans,
                    ntr.len() as u32,
                ],
                state_slot: ACTIVITY_STATE_SLOT.to_owned(),
                workgroups: Workgroups::Explicit {
                    dims: [layer.d_ff.div_ceil(256), 1, 1],
                },
                positions: Positions::All,
            });
        }
    }

    let replay_actions = actions.len();

    // Optionally append steering program writes and reads after replay reducers.
    let (
        steering_write_controls,
        steering_write_last,
        steering_read_actions,
        control_actions,
        reads,
    ) = if let Some((program, sites, down)) = steering {
        let emitted =
            emit_program_into(program, sites, down, &mut actions, &mut buffers, &mut state)?;
        let n_writes = emitted.n_writes;
        let n_reads = emitted.controls.len() - n_writes;
        let write_controls = emitted.controls[..n_writes].to_vec();
        let write_last = emitted.last[..n_writes].to_vec();
        let mut control_actions = vec![Vec::new(); program.controls.len()];
        for (offset, &cid) in write_controls.iter().enumerate() {
            let slot = control_actions.get_mut(cid as usize).ok_or_else(|| {
                value_err(format!(
                    "a write names control {cid} of {}",
                    program.controls.len()
                ))
            })?;
            slot.push((replay_actions + offset) as u32);
        }
        (
            write_controls,
            write_last,
            n_reads,
            control_actions,
            emitted.reads,
        )
    } else {
        (Vec::new(), Vec::new(), 0, Vec::new(), Vec::new())
    };

    let mut state_slots: BTreeMap<&str, u32> = BTreeMap::new();
    for s in &state {
        state_slots.insert(s.slot.as_str(), s.len);
    }
    let json = serde_json::to_string(&Envelope {
        format: HOOK_WIRE_FORMAT,
        state_slots,
        actions: &actions,
    })
    .map_err(|e| CoreError::new(ErrorKind::Runtime, format!("activity wire JSON: {e}")))?;

    let num_actions = actions.len();
    Ok(ActivityWire {
        json,
        buffers,
        state_slot: ACTIVITY_STATE_SLOT.to_owned(),
        state_len,
        replay_actions,
        num_actions,
        steering_write_controls,
        steering_write_last,
        steering_read_actions,
        control_actions,
        reads,
        state,
        layout,
    })
}

impl Program {
    /// Emit a combined melatonin hook-program wire v1 running unit-activity
    /// replay reducers alongside this steering program.
    pub fn to_activity_wire(
        &self,
        plan: &ActivityPlan,
        sites: &MelatoninSites,
        down: &SparseDownRows,
    ) -> Result<ActivityWire> {
        build_activity_wire_with_steering(plan, Some((self, sites, down)))
    }
}

// --------------------------------------------------------------- decoding ---

/// Deterministic peak ordering: higher `rank` first, then lower `layer`, then
/// lower `index` (matching native `node_replay.py` flat order within a kind).
fn cmp_peak_best_first(a: &ActivityPeak, b: &ActivityPeak) -> Ordering {
    b.rank
        .total_cmp(&a.rank)
        .then_with(|| a.layer.cmp(&b.layer))
        .then_with(|| a.index.cmp(&b.index))
}

/// Fixed-capacity min-heap (worst retained entry at index 0) keeping the top
/// `k` peaks in O(N) comparisons with zero `core::slice::sort` bloat.
struct TopKHeap {
    k: usize,
    items: Vec<ActivityPeak>,
}

impl TopKHeap {
    fn new(k: usize) -> Self {
        Self {
            k,
            items: Vec::with_capacity(k),
        }
    }

    /// Returns `true` if `a` is strictly worse than `b` (so `a` sits nearer the root).
    fn is_worse(a: &ActivityPeak, b: &ActivityPeak) -> bool {
        cmp_peak_best_first(a, b) == Ordering::Greater
    }

    fn push(&mut self, entry: ActivityPeak) {
        if self.k == 0 {
            return;
        }
        if self.items.len() < self.k {
            self.items.push(entry);
            self.sift_up(self.items.len() - 1);
        } else if Self::is_worse(&self.items[0], &entry) {
            self.items[0] = entry;
            self.sift_down(0);
        }
    }

    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 2;
            if Self::is_worse(&self.items[idx], &self.items[parent]) {
                self.items.swap(idx, parent);
                idx = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.items.len();
        loop {
            let left = 2 * idx + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut worst = left;
            if right < len && Self::is_worse(&self.items[right], &self.items[left]) {
                worst = right;
            }
            if Self::is_worse(&self.items[worst], &self.items[idx]) {
                self.items.swap(idx, worst);
                idx = worst;
            } else {
                break;
            }
        }
    }

    /// Drain in descending best-first order (heapsort on the ≤ `k` winners).
    fn into_sorted_vec(mut self) -> Vec<ActivityPeak> {
        let mut out = Vec::with_capacity(self.items.len());
        while !self.items.is_empty() {
            let last = self.items.len() - 1;
            self.items.swap(0, last);
            out.push(self.items.pop().unwrap());
            if !self.items.is_empty() {
                self.sift_down(0);
            }
        }
        out.reverse();
        out
    }
}

/// Decode a read-back `"drowse.activity"` state slice according to `layout`.
pub fn decode_activity(
    layout: &ActivityLayout,
    state: &[f32],
    top: usize,
) -> Result<ActivityResult> {
    if state.len() != layout.state_len {
        return Err(value_err(format!(
            "activity state length {} != expected {}",
            state.len(),
            layout.state_len
        )));
    }
    let mut neuron_heap = TopKHeap::new(top);
    let mut head_heap = TopKHeap::new(top);

    for ll in &layout.layers {
        let nf = ll.d_ff as usize;
        if nf > 0 {
            let off = ll.neuron_peak_off as usize;
            let vals = &state[off..off + nf];
            let rows = &state[off + nf..off + 2 * nf];
            for idx in 0..nf {
                let rp1 = rows[idx];
                if rp1 > 0.0 {
                    let peak = vals[idx];
                    neuron_heap.push(ActivityPeak {
                        kind: ActivityKind::Mlp,
                        layer: ll.layer,
                        index: idx as u32,
                        deltanet: false,
                        peak,
                        raw_index: (rp1 as u32) - 1,
                        rank: peak.abs(),
                    });
                }
            }
        }
        let nh = ll.n_heads as usize;
        if nh > 0 {
            let off = ll.head_peak_off as usize;
            let vals = &state[off..off + nh];
            let rows = &state[off + nh..off + 2 * nh];
            for idx in 0..nh {
                let rp1 = rows[idx];
                if rp1 > 0.0 {
                    let peak = vals[idx];
                    head_heap.push(ActivityPeak {
                        kind: ActivityKind::Head,
                        layer: ll.layer,
                        index: idx as u32,
                        deltanet: ll.deltanet,
                        peak,
                        raw_index: (rp1 as u32) - 1,
                        rank: peak.abs(),
                    });
                }
            }
        }
    }

    let mut top_out = neuron_heap.into_sorted_vec();
    top_out.extend(head_heap.into_sorted_vec());

    let row_count = layout.row_count as usize;
    let t_base = layout.traces_off as usize;
    let mut traces = Vec::with_capacity(layout.n_traces as usize);
    for s in 0..layout.n_traces as usize {
        let start = t_base + s * row_count;
        traces.push(state[start..start + row_count].to_vec());
    }

    let population = if layout.population_row.is_some() {
        let mut pop_layers = Vec::new();
        for ll in &layout.layers {
            if let (Some(n_off), Some(h_off)) = (ll.neuron_pop_off, ll.head_pop_off) {
                let ns = n_off as usize;
                let hs = h_off as usize;
                pop_layers.push(ActivityPopulationLayer {
                    layer: ll.layer,
                    neurons: state[ns..ns + ll.d_ff as usize].to_vec(),
                    heads: state[hs..hs + ll.n_heads as usize].to_vec(),
                });
            }
        }
        Some(pop_layers)
    } else {
        None
    };

    Ok(ActivityResult {
        top: top_out,
        traces,
        population,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate_wgsl(source: &str, expected_eps: &[(&str, [u32; 3])]) {
        let module = naga::front::wgsl::parse_str(source).expect("WGSL must parse cleanly");
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        let _info = validator
            .validate(&module)
            .expect("WGSL must pass full naga validation (incl. uniformity)");

        for &(ep_name, wg_size) in expected_eps {
            let ep = module
                .entry_points
                .iter()
                .find(|e| e.name == ep_name)
                .unwrap_or_else(|| panic!("missing entry point {ep_name}"));
            assert_eq!(ep.stage, naga::ShaderStage::Compute);
            assert_eq!(ep.workgroup_size, wg_size);
        }

        let mut bindings: Vec<u32> = module
            .global_variables
            .iter()
            .filter_map(|(_, gv)| gv.binding.as_ref())
            .map(|rb| {
                assert_eq!(rb.group, 0);
                rb.binding
            })
            .collect();
        bindings.sort_unstable();
        assert_eq!(bindings, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn replay_wgsl_validates_with_naga() {
        validate_wgsl(
            REPLAY_NEURON_WGSL,
            &[(REPLAY_NEURON_ENTRY_POINT, [256, 1, 1])],
        );
        validate_wgsl(
            REPLAY_HEAD_WGSL,
            &[
                (REPLAY_HEAD_NORMS_ENTRY_POINT, [128, 1, 1]),
                (REPLAY_HEAD_SANDWICH_ENTRY_POINT, [128, 1, 1]),
                (REPLAY_HEAD_REDUCE_ENTRY_POINT, [64, 1, 1]),
            ],
        );
        validate_wgsl(
            REPLAY_HEAD_GRAM_WGSL,
            &[(REPLAY_HEAD_GRAM_ENTRY_POINT, [16, 16, 1])],
        );
    }

    #[test]
    fn head_gram_pack_and_cpu_reference() {
        let k = pack_head_gram(4, 20, 32, Some(&[1.5; 32]), true).unwrap();
        assert_eq!(k.workgroups, [2, 2, 4]);
        assert_eq!(k.uniforms, [4, 20, 32, 3, 2, 0, 0, 0]);
        assert_eq!(k.state_len, 4 * 20 * 20);
        assert_eq!(k.params.len(), 32);

        // Simple 1-head 2x3 matrix with centring + gamma.
        let o = [1.0f32, 2.0, 3.0, 4.0, 5.0, 9.0];
        let g = [2.0f32, 1.0, 0.5];
        let grams = compute_head_grams_cpu(&o, 1, 2, 3, Some(&g), true).unwrap();
        // row 0: [1,2,3], mean=2 -> [-1,0,1] * [2,1,0.5] = [-2, 0, 0.5]
        // row 1: [4,5,9], mean=6 -> [-2,-1,3] * [2,1,0.5] = [-4, -1, 1.5]
        // g00 = 4 + 0 + 0.25 = 4.25
        // g01 = 8 + 0 + 0.75 = 8.75
        // g11 = 16 + 1 + 2.25 = 19.25
        assert!((grams[0] - 4.25).abs() < 1e-6);
        assert!((grams[1] - 8.75).abs() < 1e-6);
        assert!((grams[2] - 8.75).abs() < 1e-6);
        assert!((grams[3] - 19.25).abs() < 1e-6);
    }

    #[test]
    fn activity_wire_build_and_decode_ranking_tie_breaking() {
        let plan = ActivityPlan {
            layers: vec![
                ActivityLayer {
                    deltanet: false,
                    d_ff: 3,
                    n_heads: 2,
                    head_dim: 4,
                    attn_out_norm_eps: None,
                    neuron_scale_plus: vec![1.0; 3],
                    neuron_scale_minus: vec![1.0; 3],
                    head_scale: vec![1.0; 2],
                    head_grams: vec![0.0; 2 * 4 * 4],
                },
                ActivityLayer {
                    deltanet: true,
                    d_ff: 2,
                    n_heads: 1,
                    head_dim: 4,
                    attn_out_norm_eps: Some(1e-6),
                    neuron_scale_plus: vec![1.0; 2],
                    neuron_scale_minus: vec![1.0; 2],
                    head_scale: vec![1.0; 1],
                    head_grams: vec![0.0; 4 * 4],
                },
            ],
            row_count: 5,
            spans: vec![ActivitySpan {
                first_row: 0,
                rows: 5,
                first_position: 3,
            }],
            traces: vec![
                ActivityTrace {
                    kind: ActivityKind::Mlp,
                    layer: 0,
                    index: 2,
                },
                ActivityTrace {
                    kind: ActivityKind::Head,
                    layer: 1,
                    index: 0,
                },
            ],
            population_row: Some(2),
            population_layers: vec![1],
        };

        let wire = build_activity_wire(&plan).unwrap();
        // L0: head_norms + head_peak_reduce + neuron = 3
        // L1 (sandwich): head_norms + head_sandwich_scale + head_peak_reduce + neuron = 4
        assert_eq!(wire.replay_actions, 7);
        assert_eq!(wire.num_actions, 7);
        assert_eq!(wire.mask(&[]).unwrap(), vec![true; 7]);

        // Populate synthetic state to verify exact tie-breaking and rank-(-1) drop.
        let mut st = vec![0.0f32; wire.state_len];
        let l0 = &wire.layout.layers[0];
        let l1 = &wire.layout.layers[1];
        // L0 neurons: n0=-2.0 @ row 1, n1=2.0 @ row 3 (tie in |val| -> L0/mlp0 wins!), n2=never seen
        st[l0.neuron_peak_off as usize] = -2.0;
        st[l0.neuron_peak_off as usize + 3] = 2.0; // row 1 + 1
        st[l0.neuron_peak_off as usize + 1] = 2.0;
        st[l0.neuron_peak_off as usize + 4] = 4.0; // row 3 + 1
        // L1 neurons: n0=0.0 @ row 0 (valid zero ranks!), n1=3.5 @ row 4
        st[l1.neuron_peak_off as usize] = 0.0;
        st[l1.neuron_peak_off as usize + 2] = 1.0; // row 0 + 1
        st[l1.neuron_peak_off as usize + 1] = 3.5;
        st[l1.neuron_peak_off as usize + 3] = 5.0; // row 4 + 1
        // Heads: L0/Q0=1.5 @ row 2, L0/Q1=never seen, L1/V0=1.5 @ row 0 (tie -> L0/Q0 wins!; layer 1 is a DeltaNet)
        st[l0.head_peak_off as usize] = 1.5;
        st[l0.head_peak_off as usize + 2] = 3.0;
        st[l1.head_peak_off as usize] = 1.5;
        st[l1.head_peak_off as usize + 1] = 1.0;

        // Trace 0 & 1
        let t0 = wire.layout.traces_off as usize;
        st[t0 + 2] = -0.75;
        st[t0 + 5 + 4] = 1.25;
        // Population at L1
        let p_n = l1.neuron_pop_off.unwrap() as usize;
        let p_h = l1.head_pop_off.unwrap() as usize;
        st[p_n] = 0.1;
        st[p_n + 1] = -0.2;
        st[p_h] = 0.9;

        let res = wire.decode(&st, 10).unwrap();
        let summary: Vec<_> = res
            .top
            .iter()
            .map(|p| (p.unit().to_string(), p.peak, p.raw_index))
            .collect();
        assert_eq!(
            summary,
            vec![
                ("L1/mlp1".to_owned(), 3.5, 4),
                ("L0/mlp0".to_owned(), -2.0, 1),
                ("L0/mlp1".to_owned(), 2.0, 3),
                ("L1/mlp0".to_owned(), 0.0, 0),
                ("L0/Q0".to_owned(), 1.5, 2),
                ("L1/V0".to_owned(), 1.5, 0),
            ]
        );
        assert_eq!(res.traces[0], vec![0.0, 0.0, -0.75, 0.0, 0.0]);
        assert_eq!(res.traces[1], vec![0.0, 0.0, 0.0, 0.0, 1.25]);
        let pop = res.population.unwrap();
        assert_eq!(pop.len(), 1);
        assert_eq!(pop[0].layer, 1);
        assert_eq!(pop[0].neurons, vec![0.1, -0.2]);
        assert_eq!(pop[0].heads, vec![0.9]);
    }

    #[test]
    fn activity_plan_rejects_invalid_inputs() {
        let good_layer = ActivityLayer {
            deltanet: false,
            d_ff: 2,
            n_heads: 1,
            head_dim: 4,
            attn_out_norm_eps: None,
            neuron_scale_plus: vec![1.0; 2],
            neuron_scale_minus: vec![1.0; 2],
            head_scale: vec![1.0; 1],
            head_grams: vec![0.0; 16],
        };
        // Duplicate trace unit -> Request error.
        let dup_trace = ActivityPlan {
            layers: vec![good_layer.clone()],
            row_count: 3,
            spans: vec![ActivitySpan {
                first_row: 0,
                rows: 3,
                first_position: 1,
            }],
            traces: vec![
                ActivityTrace {
                    kind: ActivityKind::Mlp,
                    layer: 0,
                    index: 0,
                },
                ActivityTrace {
                    kind: ActivityKind::Mlp,
                    layer: 0,
                    index: 0,
                },
            ],
            population_row: None,
            population_layers: vec![],
        };
        assert_eq!(
            build_activity_wire(&dup_trace).unwrap_err().kind,
            ErrorKind::Request
        );

        // Population layers without population_row -> Request error.
        let pop_no_row = ActivityPlan {
            layers: vec![good_layer.clone()],
            row_count: 3,
            spans: vec![ActivitySpan {
                first_row: 0,
                rows: 3,
                first_position: 1,
            }],
            traces: vec![],
            population_row: None,
            population_layers: vec![0],
        };
        assert_eq!(
            build_activity_wire(&pop_no_row).unwrap_err().kind,
            ErrorKind::Request
        );

        // Overlapping positive spans -> Value error.
        let overlap = ActivityPlan {
            layers: vec![good_layer.clone()],
            row_count: 4,
            spans: vec![
                ActivitySpan {
                    first_row: 0,
                    rows: 2,
                    first_position: 2,
                },
                ActivitySpan {
                    first_row: 2,
                    rows: 2,
                    first_position: 3,
                },
            ],
            traces: vec![],
            population_row: None,
            population_layers: vec![],
        };
        assert_eq!(
            build_activity_wire(&overlap).unwrap_err().kind,
            ErrorKind::Value
        );

        // head_dim > MAX_HEAD_DIM -> Unexecutable error.
        let huge_hd = ActivityPlan {
            layers: vec![ActivityLayer {
                deltanet: false,
                d_ff: 0,
                n_heads: 1,
                head_dim: MAX_HEAD_DIM + 1,
                attn_out_norm_eps: None,
                neuron_scale_plus: vec![],
                neuron_scale_minus: vec![],
                head_scale: vec![1.0],
                head_grams: vec![0.0; ((MAX_HEAD_DIM + 1) * (MAX_HEAD_DIM + 1)) as usize],
            }],
            row_count: 2,
            spans: vec![ActivitySpan {
                first_row: 0,
                rows: 2,
                first_position: 1,
            }],
            traces: vec![],
            population_row: None,
            population_layers: vec![],
        };
        assert_eq!(
            build_activity_wire(&huge_hd).unwrap_err().kind,
            ErrorKind::Unexecutable
        );
    }
}
