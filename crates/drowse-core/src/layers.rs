//! Layer selectors: the one parser, formatter and resolver for layer choices.
//!
//! A selector is every layer (`all`, or nothing), the 40–90% depth band
//! (`workspace`), nine evenly spaced layers (`sample`, a readout convenience
//! that fits and steering refuse), or an index list: comma-separated entries,
//! each an index (`12`) or an inclusive range (`4-8`), so `4-8,20` is
//! `[4, 5, 6, 7, 8, 20]`. The steering grammar's `{…}` clause, the CLI, the
//! server, lens and manifold fits all parse and resolve through here.

use std::collections::BTreeSet;

use serde::Serialize;

use crate::error::{CoreError, ErrorKind, Result};
use crate::pyfmt::{lstrip, str_repr, strip};

/// How many layers `sample` picks.
pub const SAMPLE_COUNT: usize = 9;

/// The largest layer index a selector may name. No model is near it; the
/// bound keeps a typo like `{0-999999999}` from expanding into gigabytes.
pub const MAX_LAYER: u32 = (1 << 20) - 1;

/// A parsed selector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerSelection {
    All,
    Workspace,
    Sample,
    /// Indices in written order, each range expanded in place.
    Indices(Vec<u32>),
}

fn modes_text(allow_sample: bool) -> &'static str {
    if allow_sample {
        "all, workspace, sample"
    } else {
        "all, workspace"
    }
}

fn selector_error(message: String, offset: usize) -> CoreError {
    CoreError::at(ErrorKind::LayerSelector, message, offset)
}

/// One entry, `\d+\s*(?:-\s*\d+)?` with ASCII digits and ASCII whitespace:
/// the low and high index texts.
fn match_entry(body: &str) -> Option<(&str, Option<&str>)> {
    let ascii_space = |c: char| matches!(c, ' ' | '\t' | '\n' | '\r' | '\x0b' | '\x0c');
    let digits_end = |s: &str| s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
    let lo_end = digits_end(body);
    if lo_end == 0 {
        return None;
    }
    let (lo, rest) = body.split_at(lo_end);
    let rest = rest.trim_start_matches(ascii_space);
    if rest.is_empty() {
        return Some((lo, None));
    }
    let rest = rest.strip_prefix('-')?.trim_start_matches(ascii_space);
    let hi_end = digits_end(rest);
    if hi_end == 0 || hi_end != rest.len() {
        return None;
    }
    Some((lo, Some(rest)))
}

fn layer_index(digits: &str, offset: usize) -> Result<u32> {
    match digits.parse::<u32>() {
        Ok(layer) if layer <= MAX_LAYER => Ok(layer),
        _ => Err(selector_error(
            format!(
                "layer index {} is out of range (at most {MAX_LAYER})",
                digits.trim_start_matches('0')
            ),
            offset,
        )),
    }
}

/// Parse selector text: `4-6,11` is `[4, 5, 6, 11]`; a mode name in any case
/// is that mode; blank text is `None` (the caller's default). An empty
/// entry, a negative index, a reversed range (`8-4`), a layer named twice, or
/// `sample` without `allow_sample` is an error carrying the failing entry's
/// character offset.
pub fn parse_layer_selector(text: &str, allow_sample: bool) -> Result<Option<LayerSelection>> {
    let stripped = strip(text);
    if stripped.is_empty() {
        return Ok(None);
    }
    let lowered = stripped.to_lowercase();
    let mode = match lowered.as_str() {
        "all" => Some(LayerSelection::All),
        "workspace" => Some(LayerSelection::Workspace),
        "sample" => Some(LayerSelection::Sample),
        _ => None,
    };
    if let Some(mode) = mode {
        if mode == LayerSelection::Sample && !allow_sample {
            let offset = text
                .chars()
                .take_while(|&c| crate::pyfmt::is_space(c))
                .count();
            return Err(selector_error(
                format!(
                    "unknown layer mode {} (want {}, or an index list)",
                    str_repr(stripped),
                    modes_text(allow_sample)
                ),
                offset,
            ));
        }
        return Ok(Some(mode));
    }
    let mut layers = Vec::new();
    let mut seen = BTreeSet::new();
    let mut start = 0usize;
    for part in text.split(',') {
        let body = strip(part);
        let part_len = part.chars().count();
        let offset = start
            + if body.is_empty() {
                part_len
            } else {
                part.chars()
                    .take_while(|&c| crate::pyfmt::is_space(c))
                    .count()
            };
        start += part_len + 1;
        if body.is_empty() {
            return Err(selector_error(
                format!("empty entry in layers {}", str_repr(text)),
                offset,
            ));
        }
        let Some((lo, hi)) = match_entry(body) else {
            if let Some(rest) = body.strip_prefix('-')
                && match_entry(lstrip(rest)).is_some()
            {
                return Err(selector_error(
                    format!("layer indices are non-negative; got {}", str_repr(body)),
                    offset,
                ));
            }
            return Err(selector_error(
                format!(
                    "malformed layers {} (want comma-separated indices or a-b ranges, or one of {})",
                    str_repr(text),
                    modes_text(allow_sample)
                ),
                offset,
            ));
        };
        let lo_value = layer_index(lo, offset)?;
        let hi_value = match hi {
            Some(hi) => layer_index(hi, offset)?,
            None => lo_value,
        };
        if hi_value < lo_value {
            return Err(selector_error(
                format!(
                    "reversed layer range {} (write {hi_value}-{lo_value})",
                    str_repr(body)
                ),
                offset,
            ));
        }
        for layer in lo_value..=hi_value {
            if !seen.insert(layer) {
                return Err(selector_error(
                    format!("layer {layer} is named twice in {}", str_repr(text)),
                    offset,
                ));
            }
            layers.push(layer);
        }
    }
    Ok(Some(LayerSelection::Indices(layers)))
}

/// The canonical text of an index set: sorted, each maximal run of
/// consecutive indices as `a-b`, a lone index as `a` (`4-8,20`).
pub fn format_layer_indices(indices: impl IntoIterator<Item = i64>) -> String {
    let ordered: Vec<i64> = indices
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mut runs = Vec::new();
    let mut i = 0;
    while i < ordered.len() {
        let mut j = i;
        while j + 1 < ordered.len() && ordered[j + 1] == ordered[j] + 1 {
            j += 1;
        }
        runs.push(if i == j {
            ordered[i].to_string()
        } else {
            format!("{}-{}", ordered[i], ordered[j])
        });
        i = j + 1;
    }
    runs.join(",")
}

/// The 40–90% depth band of `candidates` in an `n_layers` model, or every
/// candidate when the band holds none (a shallow model).
pub fn workspace_layer_indices(candidates: &[i64], n_layers: i64) -> Vec<i64> {
    let depth = (n_layers - 1).max(1) as f64;
    let band: Vec<i64> = candidates
        .iter()
        .copied()
        .filter(|&layer| {
            let at = layer as f64 / depth;
            (0.40..=0.90).contains(&at)
        })
        .collect();
    if band.is_empty() {
        candidates.to_vec()
    } else {
        band
    }
}

/// A selector as a host passes it: nothing (every layer), a mode name, or an
/// explicit list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectorArg<'a> {
    None,
    Mode(&'a str),
    List(Vec<i64>),
}

/// Resolve a selector against the `available` layers (what the selection
/// draws from), measuring the workspace band against `n_layers`. An explicit
/// list comes back as given, in order. A mode is matched lower-cased, except
/// that only the exact text `all` means every layer.
pub fn resolve_layer_selector(
    selector: &SelectorArg<'_>,
    available: &[i64],
    n_layers: i64,
    allow_sample: bool,
) -> Result<Vec<i64>> {
    let pool = available.to_vec();
    match selector {
        SelectorArg::None => Ok(pool),
        SelectorArg::Mode("all") => Ok(pool),
        SelectorArg::Mode(text) => {
            let mode = text.to_lowercase();
            if mode == "workspace" {
                return Ok(workspace_layer_indices(&pool, n_layers));
            }
            if mode == "sample" && allow_sample {
                if pool.len() <= SAMPLE_COUNT {
                    return Ok(pool);
                }
                let step = (pool.len() - 1) as f64 / (SAMPLE_COUNT - 1) as f64;
                let picked: BTreeSet<i64> = (0..SAMPLE_COUNT)
                    .map(|i| pool[(i as f64 * step).round_ties_even() as usize])
                    .collect();
                return Ok(picked.into_iter().collect());
            }
            Err(CoreError::new(
                ErrorKind::Request,
                format!(
                    "unknown layer mode {} (want {}, or an index list)",
                    str_repr(text),
                    modes_text(allow_sample)
                ),
            ))
        }
        SelectorArg::List(list) => Ok(list.clone()),
    }
}

/// Resolve a fit's layer request against every layer of an `n_layers`
/// model: the sorted, de-duplicated index set. Text parses as a selector
/// (`sample` refused); an empty request or an index outside `[0, n_layers)`
/// is an error.
pub fn resolve_model_layers(selector: &SelectorArg<'_>, n_layers: i64) -> Result<Vec<i64>> {
    let empty = || CoreError::new(ErrorKind::Request, "layers must name at least one layer");
    let parsed;
    let selector = match selector {
        SelectorArg::Mode(text) => {
            parsed = match parse_layer_selector(text, false)? {
                None => return Err(empty()),
                Some(LayerSelection::All) => SelectorArg::Mode("all"),
                Some(LayerSelection::Workspace) => SelectorArg::Mode("workspace"),
                Some(LayerSelection::Sample) => SelectorArg::Mode("sample"),
                Some(LayerSelection::Indices(indices)) => {
                    SelectorArg::List(indices.into_iter().map(i64::from).collect())
                }
            };
            &parsed
        }
        other => other,
    };
    let every: Vec<i64> = (0..n_layers.max(0)).collect();
    let requested: Vec<i64> = resolve_layer_selector(selector, &every, n_layers, false)?
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let (Some(&first), Some(&last)) = (requested.first(), requested.last()) else {
        return Err(empty());
    };
    if first < 0 || last >= n_layers {
        let listed: Vec<String> = requested.iter().map(i64::to_string).collect();
        return Err(CoreError::new(
            ErrorKind::Request,
            format!(
                "layers must lie in [0, {n_layers}); got [{}]",
                listed.join(", ")
            ),
        ));
    }
    Ok(requested)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn indices(text: &str) -> Vec<u32> {
        match parse_layer_selector(text, true).unwrap() {
            Some(LayerSelection::Indices(v)) => v,
            other => panic!("{other:?}"),
        }
    }

    fn err(text: &str) -> CoreError {
        parse_layer_selector(text, false).unwrap_err()
    }

    #[test]
    fn parses_lists_and_modes() {
        assert_eq!(indices("4-6,11"), vec![4, 5, 6, 11]);
        assert_eq!(indices(" 8 , 2 - 3"), vec![8, 2, 3]);
        assert_eq!(parse_layer_selector("  ", true).unwrap(), None);
        assert_eq!(
            parse_layer_selector(" Workspace ", true).unwrap(),
            Some(LayerSelection::Workspace)
        );
        assert_eq!(
            parse_layer_selector("sample", true).unwrap(),
            Some(LayerSelection::Sample)
        );
    }

    #[test]
    fn errors_carry_offsets() {
        let e = err("4,,5");
        assert_eq!(e.message, "empty entry in layers '4,,5'");
        assert_eq!(e.col, Some(2));
        let e = err("4, 8-4");
        assert_eq!(e.message, "reversed layer range '8-4' (write 4-8)");
        assert_eq!(e.col, Some(3));
        let e = err("-3");
        assert_eq!(e.message, "layer indices are non-negative; got '-3'");
        let e = err("4-8,6");
        assert_eq!(e.message, "layer 6 is named twice in '4-8,6'");
        assert_eq!(e.col, Some(4));
        let e = err(" sample");
        assert_eq!(
            e.message,
            "unknown layer mode 'sample' (want all, workspace, or an index list)"
        );
        assert_eq!(e.col, Some(1));
        let e = err("x");
        assert_eq!(
            e.message,
            "malformed layers 'x' (want comma-separated indices or a-b ranges, or one of all, workspace)"
        );
        assert!(err("0-99999999").message.contains("out of range"));
    }

    #[test]
    fn formats_runs() {
        assert_eq!(format_layer_indices([20, 4, 5, 6, 7, 8, 5]), "4-8,20");
        assert_eq!(format_layer_indices([]), "");
    }

    #[test]
    fn resolves() {
        let pool: Vec<i64> = (0..30).collect();
        let sample = resolve_layer_selector(&SelectorArg::Mode("sample"), &pool, 30, true).unwrap();
        assert_eq!(sample.len(), 9);
        assert_eq!(sample.first(), Some(&0));
        assert_eq!(sample.last(), Some(&29));
        let ws = resolve_layer_selector(&SelectorArg::Mode("workspace"), &pool, 30, true).unwrap();
        assert_eq!(ws.first(), Some(&12));
        assert_eq!(ws.last(), Some(&26));
        assert!(resolve_layer_selector(&SelectorArg::Mode("ALL"), &pool, 30, true).is_err());
        assert_eq!(
            resolve_model_layers(&SelectorArg::Mode("2,1"), 4).unwrap(),
            vec![1, 2]
        );
        assert_eq!(
            resolve_model_layers(&SelectorArg::Mode("2,9"), 4)
                .unwrap_err()
                .message,
            "layers must lie in [0, 4); got [2, 9]"
        );
    }
}
