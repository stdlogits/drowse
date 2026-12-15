//! melatonin's hook-program wire format v1, the subset drowse emits.
//!
//! These mirror `melatonin_core::wire` (`crates/melatonin-core/src/wire.rs`
//! in the melatonin repository) field for field: melatonin decodes with
//! `deny_unknown_fields`, so a misspelled key fails there rather than being
//! ignored. Array payloads travel out of band as `f32` buffers named by
//! index. drowse emits every `positions` explicitly and leaves `phase` at its
//! default (`any`): the host's per-forward active mask, not melatonin's
//! phase filter, decides when a write runs.

use std::collections::BTreeMap;

use serde::Serialize;

/// The hook-program wire format version drowse emits (melatonin's
/// `HOOK_PROGRAM_WIRE_VERSION`).
pub const HOOK_WIRE_FORMAT: u32 = 1;

/// The envelope: `actions[i]` registers as melatonin action id `i`, and
/// `state_slots` declares each persistent slot's `f32` length (melatonin
/// allocates them zeroed on first use and zeroes them in place on
/// `Session::reset`; omitted when there are none).
#[derive(Debug, Serialize)]
pub(crate) struct Envelope<'a> {
    pub format: u32,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub state_slots: BTreeMap<&'a str, u32>,
    pub actions: &'a [Action],
}

/// Which positions of a forward an action touches.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Positions {
    All,
    Last,
    /// Every position whose absolute index is at least `start` (a unit write
    /// leaves the attention sink, position 0, alone).
    FromAbs {
        start: u32,
    },
}

/// How a custom kernel dispatches.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Workgroups {
    /// One workgroup per selected `(batch, position)` row.
    PerRow,
    /// Explicit `[x, y, z]` workgroup dimensions.
    Explicit { dims: [u32; 3] },
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// One action, tagged by `op`. A read with `before_writes` runs in
/// melatonin's pre-write pass at its site: it sees the site before any
/// write there, wherever it sits in `actions`, so appending it after the
/// writes leaves their action ids alone (omitted when false, melatonin's
/// default: the read follows the writes registered before it).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub(crate) enum Action {
    Read {
        site: String,
        tag: String,
        positions: Positions,
        #[serde(skip_serializing_if = "is_false")]
        before_writes: bool,
    },
    ReadUnits {
        site: String,
        tag: String,
        indices: Vec<u32>,
        unit_width: u32,
        positions: Positions,
        #[serde(skip_serializing_if = "is_false")]
        before_writes: bool,
    },
    Add {
        site: String,
        buf_idx: usize,
        positions: Positions,
    },
    ProjectOut {
        site: String,
        read_buf_idx: usize,
        write_buf_idx: usize,
        rank: usize,
        dim: usize,
        positions: Positions,
    },
    ScaleShiftUnits {
        site: String,
        indices: Vec<u32>,
        scale_buf_idx: usize,
        shift_buf_idx: usize,
        unit_width: u32,
        positions: Positions,
    },
    CustomWgsl {
        site: String,
        source: &'static str,
        entry_point: &'static str,
        params_buf_idx: usize,
        uniforms: Vec<u32>,
        state_slot: String,
        workgroups: Workgroups,
        positions: Positions,
    },
}

impl Action {
    /// The same action on the forward's last row alone: a write's form for
    /// a forward whose control fires on its last row only.
    pub(crate) fn at_last(&self) -> Action {
        let mut action = self.clone();
        match &mut action {
            Action::Read { positions, .. }
            | Action::ReadUnits { positions, .. }
            | Action::Add { positions, .. }
            | Action::ProjectOut { positions, .. }
            | Action::ScaleShiftUnits { positions, .. }
            | Action::CustomWgsl { positions, .. } => *positions = Positions::Last,
        }
        action
    }
}
