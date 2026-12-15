//! The read side's host algebra: what a program reads back and how.
//!
//! A [`Program`](crate::program::Program) says what to write and, through
//! its [`ReadOp`]s and [`GateSource`]s, what to read back: one read per gated
//! probe, and for each gate key the read and the scalar channel it consumes.
//! [`gate`] parses gate keys and checks a channel against the read family
//! that will produce it. [`geometry`] is the geometry family: the attach
//! algebra (whitened factors, bandwidths, the label scale) and the f64 host
//! read with its nearest/assignment ranking. [`scales`] holds the unit taps'
//! reading scales, [`unit_gate`] how a unit tap's readback becomes its gate
//! value, and [`lens`] the lens family's depth weights and its read-covector
//! raise. Model weights and lens/SAE matrices never enter core;
//! a read is given its rows.

pub mod gate;
pub mod geometry;
pub mod lens;
pub mod scales;
pub mod unit_gate;

use serde::Serialize;

pub use gate::{Channel, GateRef, ReadFamily};
pub use unit_gate::{MixerNorm, UNIT_SCALE_FLOOR, UnitGate};

/// One probe a program reads back each forward (once per distinct gated
/// probe, in first-use order). Which family serves it is the host's roster
/// question, settled at generation preflight: a program is roster-free.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ReadOp {
    /// The attached probe name, verbatim.
    pub probe: String,
    /// Every channel the program's gates consume from it, in first-use
    /// order.
    pub channels: Vec<Channel>,
}

/// Where a gate's scalar comes from: a read and one channel of it
/// (parallel to [`Program::gate_keys`](crate::program::Program::gate_keys),
/// which holds the verbatim key the scores mapping uses).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GateSource {
    /// Index into [`Program::reads`](crate::program::Program::reads).
    pub read: u32,
    pub channel: Channel,
}

/// The reads and gate sources for `gate_keys` (in first-use order).
pub fn lower_reads(gate_keys: &[String]) -> (Vec<ReadOp>, Vec<GateSource>) {
    let mut reads: Vec<ReadOp> = Vec::new();
    let mut sources = Vec::with_capacity(gate_keys.len());
    for key in gate_keys {
        let GateRef { probe, channel } = GateRef::parse(key);
        let read = match reads.iter().position(|r| r.probe == probe) {
            Some(index) => index,
            None => {
                reads.push(ReadOp {
                    probe,
                    channels: Vec::new(),
                });
                reads.len() - 1
            }
        };
        if !reads[read].channels.contains(&channel) {
            reads[read].channels.push(channel.clone());
        }
        sources.push(GateSource {
            read: read as u32,
            channel,
        });
    }
    (reads, sources)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_group_gate_keys_by_probe() {
        let keys: Vec<String> = ["emo", "emo:fraction", "jlens/x", "emo[0]", "emo@calm"]
            .iter()
            .map(|k| k.to_string())
            .collect();
        let (reads, sources) = lower_reads(&keys);
        assert_eq!(reads.len(), 2);
        assert_eq!(reads[0].probe, "emo");
        assert_eq!(
            reads[0].channels,
            vec![
                Channel::Axis { index: 0 },
                Channel::Fraction,
                Channel::Distance {
                    label: "calm".into()
                },
            ]
        );
        assert_eq!(reads[1].probe, "jlens/x");
        let reads_of: Vec<u32> = sources.iter().map(|s| s.read).collect();
        assert_eq!(reads_of, vec![0, 0, 1, 0, 0]);
        assert_eq!(sources[3].channel, Channel::Axis { index: 0 });
    }
}
