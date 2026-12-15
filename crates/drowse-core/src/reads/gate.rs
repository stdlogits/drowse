//! Gate scalar keys: what a probe gate reads, and which read family can
//! produce it.
//!
//! A gate names one scalar of one probe's reading by a verbatim key:
//!
//! | Key | Channel |
//! |---|---|
//! | `<probe>` / `<probe>[i]` | [`Channel::Axis`] (`[0]` is the bare form) |
//! | `<probe>:fraction` | [`Channel::Fraction`] |
//! | `<probe>:membership` | [`Channel::Membership`] |
//! | `<probe>@<label>` | [`Channel::Distance`] (negated, label spacings) |
//! | `<probe>~<label>` | [`Channel::Assignment`] (probability) |
//!
//! Parsing is unambiguous because probe names and node labels may hold
//! neither `@` nor `~`, and `:` splits only on the two channel words.
//! Geometry probes produce every channel; lens, SAE and unit readings have
//! one axis, so a gate on any other channel of theirs is a preflight error
//! ([`ReadFamily::validate`]) rather than a gate that silently never fires.

use serde::Serialize;

use crate::error::{CoreError, ErrorKind};

/// Which scalar of a probe's reading a gate reads.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Channel {
    /// Coordinate axis `index` of the primary reading (axis 0 is the bare
    /// name; lens, SAE and unit readings have exactly this one axis).
    Axis { index: usize },
    /// The geometry probe's subspace fraction.
    Fraction,
    /// The geometry probe's tube membership.
    Membership,
    /// The negated whitened distance to a node, in label spacings.
    Distance { label: String },
    /// The soft assignment probability of a node.
    Assignment { label: String },
}

impl Channel {
    /// How an error message names the channel.
    pub fn describe(&self) -> &'static str {
        match self {
            Channel::Axis { .. } => "coordinate axis",
            Channel::Fraction => "subspace fraction",
            Channel::Membership => "tube membership",
            Channel::Distance { .. } => "label distance",
            Channel::Assignment { .. } => "soft assignment",
        }
    }
}

/// One gate key, parsed: the attached probe name verbatim and the channel.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize)]
pub struct GateRef {
    pub probe: String,
    pub channel: Channel,
}

impl GateRef {
    /// Parse a verbatim gate key (the inverse of [`GateRef::scalar_key`]).
    /// Every string parses: a key with no channel suffix reads axis 0.
    pub fn parse(key: &str) -> GateRef {
        if let Some(body) = key.strip_suffix(']')
            && let Some(open) = body.rfind('[')
        {
            let (head, index) = (&body[..open], &body[open + 1..]);
            if !head.is_empty() && !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()) {
                return GateRef::new(
                    head,
                    Channel::Axis {
                        index: index.parse().unwrap_or(usize::MAX),
                    },
                );
            }
        }
        if let Some(head) = key.strip_suffix(":fraction") {
            return GateRef::new(head, Channel::Fraction);
        }
        if let Some(head) = key.strip_suffix(":membership") {
            return GateRef::new(head, Channel::Membership);
        }
        for sep in ['@', '~'] {
            if let Some((head, label)) = key.split_once(sep)
                && !head.is_empty()
                && !label.is_empty()
            {
                let label = label.to_owned();
                let channel = if sep == '@' {
                    Channel::Distance { label }
                } else {
                    Channel::Assignment { label }
                };
                return GateRef::new(head, channel);
            }
        }
        GateRef::new(key, Channel::Axis { index: 0 })
    }

    fn new(probe: &str, channel: Channel) -> GateRef {
        GateRef {
            probe: probe.to_owned(),
            channel,
        }
    }

    /// The canonical key: `parse(ref.scalar_key()) == ref` always, and
    /// `parse(key).scalar_key() == key` except that `[0]` normalizes to the
    /// bare name.
    pub fn scalar_key(&self) -> String {
        let probe = &self.probe;
        match &self.channel {
            Channel::Axis { index: 0 } => probe.clone(),
            Channel::Axis { index } => format!("{probe}[{index}]"),
            Channel::Fraction => format!("{probe}:fraction"),
            Channel::Membership => format!("{probe}:membership"),
            Channel::Distance { label } => format!("{probe}@{label}"),
            Channel::Assignment { label } => format!("{probe}~{label}"),
        }
    }
}

/// The four read families, as a gate key's probe resolves to one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadFamily {
    /// Whitened subspace probes: every channel.
    Geometry,
    /// `jlens/` and `slens/` probes: the strength axis.
    Lens,
    /// `sae/` probes: the strength axis.
    Sae,
    /// Unit taps (neurons, heads, attention and query neurons, experts):
    /// the strength axis.
    Units,
}

impl ReadFamily {
    /// The family's wire name (Python's `InstrumentFamily`).
    pub fn name(self) -> &'static str {
        match self {
            ReadFamily::Geometry => "geometry",
            ReadFamily::Lens => "lens",
            ReadFamily::Sae => "sae",
            ReadFamily::Units => "units",
        }
    }

    pub fn parse(name: &str) -> Option<ReadFamily> {
        Some(match name {
            "geometry" => ReadFamily::Geometry,
            "lens" => ReadFamily::Lens,
            "sae" => ReadFamily::Sae,
            "units" => ReadFamily::Units,
            _ => return None,
        })
    }

    /// Whether a probe of this family can ever produce `channel`.
    pub fn produces(self, channel: &Channel) -> bool {
        self == ReadFamily::Geometry || matches!(channel, Channel::Axis { .. })
    }

    /// Refuse a gate on a channel this family never produces
    /// (`UnsupportedProbeChannelError`, a 400 at generation preflight). A
    /// channel it does produce that is absent on some step (the prefill, an
    /// empty capture) is no error: the gate is quietly inactive there.
    pub fn validate(self, gate: &GateRef) -> crate::Result<()> {
        if self.produces(&gate.channel) {
            return Ok(());
        }
        Err(CoreError::new(
            ErrorKind::UnsupportedProbeChannel,
            format!(
                "probe gate '{}' references the {} channel, which a {} probe does not produce",
                gate.scalar_key(),
                gate.channel.describe(),
                self.name()
            ),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(index: usize) -> Channel {
        Channel::Axis { index }
    }

    #[test]
    fn keys_parse_into_their_channels() {
        let cases = [
            ("emotions", "emotions", axis(0)),
            ("emotions[0]", "emotions", axis(0)),
            ("emotions[2]", "emotions", axis(2)),
            (
                "default/emotions:fraction",
                "default/emotions",
                Channel::Fraction,
            ),
            (
                "pirate:role-x:membership",
                "pirate:role-x",
                Channel::Membership,
            ),
            ("pirate:role-x", "pirate:role-x", axis(0)),
            (
                "ns/months@may",
                "ns/months",
                Channel::Distance {
                    label: "may".into(),
                },
            ),
            (
                "ns/months~may",
                "ns/months",
                Channel::Assignment {
                    label: "may".into(),
                },
            ),
            ("jlens/fake", "jlens/fake", axis(0)),
            // Not a channel: an empty head or index, a non-digit index.
            ("[3]", "[3]", axis(0)),
            ("p[]", "p[]", axis(0)),
            ("p[x]", "p[x]", axis(0)),
            ("@x", "@x", axis(0)),
            ("p@", "p@", axis(0)),
            // `:fraction` wins over a later separator only as a suffix.
            ("a@b:fraction", "a@b", Channel::Fraction),
        ];
        for (key, probe, channel) in cases {
            let parsed = GateRef::parse(key);
            assert_eq!(parsed.probe, probe, "{key}");
            assert_eq!(parsed.channel, channel, "{key}");
            assert_eq!(GateRef::parse(&parsed.scalar_key()), parsed, "{key}");
        }
        assert_eq!(GateRef::parse("emotions[0]").scalar_key(), "emotions");
        assert_eq!(GateRef::parse("emotions[3]").scalar_key(), "emotions[3]");
    }

    #[test]
    fn single_axis_families_refuse_geometry_channels() {
        let fraction = GateRef::parse("sae/123:fraction");
        assert!(ReadFamily::Geometry.validate(&fraction).is_ok());
        let err = ReadFamily::Sae.validate(&fraction).unwrap_err();
        assert_eq!(err.kind, ErrorKind::UnsupportedProbeChannel);
        assert_eq!(
            err.message,
            "probe gate 'sae/123:fraction' references the subspace fraction channel, \
             which a sae probe does not produce"
        );
        for family in [ReadFamily::Lens, ReadFamily::Sae, ReadFamily::Units] {
            assert!(family.validate(&GateRef::parse("x[1]")).is_ok());
            assert!(family.validate(&GateRef::parse("x~a")).is_err());
        }
        assert_eq!(ReadFamily::parse("units"), Some(ReadFamily::Units));
        assert_eq!(ReadFamily::parse("monitor"), None);
    }
}
