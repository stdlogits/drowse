//! A manifold fit's capture identity: the digests a fitted sidecar records to
//! say which residuals its rows produced, computed the same way by every
//! runtime that fits.
//!
//! A fit's activations are a function of the model and the token rows fed
//! to it: every row's ids and the index its state pools at (the last content
//! token), grouped into nodes. Fit geometry, hyperparameters and the layer
//! scope are not inputs, so geometry-only refits and identical corpora share
//! one capture. Nor is the tokenizer: the ids are what it contributes. Three
//! digests name those inputs, and a fitted sidecar records all three beside
//! [`CAPTURE_VERSION`]:
//!
//! - [`capture_render_sha256`], the rows: the node partition and every row's
//!   ids and pool index. A tokenizer reproduces it with no weights loaded,
//!   which is how Python's weight-free preflight proves a refit is a no-op.
//! - [`capture_sha256`], the whole identity: the render digest bound to the
//!   model fingerprint the sidecar records as `model_fingerprint`. A runtime
//!   names its loaded model however it does (Python's
//!   `loaded_model_fingerprint`, the browser's model identity), and the
//!   capture identity takes that string as given, so two runtimes agree on a
//!   capture exactly when they agree on the model and the rows. It keys
//!   Python's capture cache and is what a load checks a fit against.
//! - [`baseline_prompts_sha256`], the prompts the node responses answer,
//!   named directly (the render already holds them as ids).
//!
//! The bytes hashed are fixed here, so any runtime can recompute a digest
//! from its definition (`tests/fixtures/capture_identity.json` pins them for
//! both bindings, and `tests/fit/test_capture_identity.py` recomputes them
//! with `hashlib` and `struct`). Integers are little-endian `u32`:
//!
//! - render: `b"drowse.capture.render\0"`, [`CAPTURE_VERSION`], the node
//!   count, each node's row count, then per row its id count, its ids and
//!   its pool index;
//! - capture: `b"drowse.capture\0"`, [`CAPTURE_VERSION`], the render digest's
//!   32 bytes, the fingerprint's UTF-8 byte length and its bytes;
//! - baseline prompts: the UTF-8 of Python's `json.dumps(prompts,
//!   sort_keys=True, separators=(",", ":"))`, ASCII-escaped as Python
//!   writes it. Version 3 hashed the same text, so this digest is unchanged.
//!
//! Version 3, before the identity moved here, was Python's own: a JSON
//! header naming the loaded model (its id, torch class, config path, commit
//! and fingerprint) and each row as Python's `repr`. The class and path are
//! torch's and machine's, so no other runtime could reproduce it. Python
//! still verifies the fits it wrote that way (`drowse/fit/pipeline.py`).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::error::{CoreError, ErrorKind, Result};

/// The capture identity's version, recorded as a fitted sidecar's
/// `capture_version`. A runtime that writes a fit writes this value with
/// the digests below; a change to what they hash bumps it.
pub const CAPTURE_VERSION: u32 = 4;

const RENDER_TAG: &[u8] = b"drowse.capture.render\0";
const CAPTURE_TAG: &[u8] = b"drowse.capture\0";

fn value_error(message: impl Into<String>) -> CoreError {
    CoreError::new(ErrorKind::Value, message)
}

fn put_u32(hasher: &mut Sha256, value: u32) {
    hasher.update(value.to_le_bytes());
}

fn len_u32(len: usize, what: &str) -> Result<u32> {
    u32::try_from(len).map_err(|_| value_error(format!("capture identity: {what} too long")))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// The digest of a fit's rendered rows: `node_sizes[i]` rows belong to node
/// `i`, in order, and each row is its token ids and the index its state
/// pools at. Refuses rows that do not fill the partition, an empty row and
/// a pool index outside its row.
pub fn capture_render_sha256<'a, I>(node_sizes: &[u32], rows: I) -> Result<String>
where
    I: IntoIterator<Item = (&'a [u32], u32)>,
{
    let expected: u64 = node_sizes.iter().map(|&size| u64::from(size)).sum();
    let mut hasher = Sha256::new();
    hasher.update(RENDER_TAG);
    put_u32(&mut hasher, CAPTURE_VERSION);
    put_u32(&mut hasher, len_u32(node_sizes.len(), "node partition")?);
    for &size in node_sizes {
        put_u32(&mut hasher, size);
    }
    let mut count: u64 = 0;
    for (ids, pool) in rows {
        if ids.is_empty() {
            return Err(value_error(format!("capture row {count} has no tokens")));
        }
        if pool as usize >= ids.len() {
            return Err(value_error(format!(
                "capture row {count} pools at {pool}, outside its {} tokens",
                ids.len()
            )));
        }
        put_u32(&mut hasher, len_u32(ids.len(), "capture row")?);
        for &id in ids {
            put_u32(&mut hasher, id);
        }
        put_u32(&mut hasher, pool);
        count += 1;
    }
    if count != expected {
        return Err(value_error(format!(
            "capture render has {count} rows for nodes holding {expected}"
        )));
    }
    Ok(hex(&hasher.finalize()))
}

/// The whole capture identity: `capture_render_sha256` (64 lowercase hex
/// digits) bound to `model_fingerprint`, the loaded model's identity exactly
/// as the fit's sidecar records it.
pub fn capture_sha256(capture_render_sha256: &str, model_fingerprint: &str) -> Result<String> {
    let render = decode_sha256(capture_render_sha256)
        .ok_or_else(|| value_error("capture_render_sha256 must be 64 lowercase hex digits"))?;
    if model_fingerprint.is_empty() {
        return Err(value_error("a capture identity needs a model fingerprint"));
    }
    let mut hasher = Sha256::new();
    hasher.update(CAPTURE_TAG);
    put_u32(&mut hasher, CAPTURE_VERSION);
    hasher.update(render);
    put_u32(
        &mut hasher,
        len_u32(model_fingerprint.len(), "model fingerprint")?,
    );
    hasher.update(model_fingerprint.as_bytes());
    Ok(hex(&hasher.finalize()))
}

fn decode_sha256(text: &str) -> Option<[u8; 32]> {
    let digits = text.as_bytes();
    if digits.len() != 64 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut out = [0u8; 32];
    let (pairs, _) = digits.as_chunks::<2>();
    for (byte, &[high, low]) in out.iter_mut().zip(pairs) {
        *byte = (nibble(high)? << 4) | nibble(low)?;
    }
    Some(out)
}

/// One prompt a fit's node responses answer: a user turn's text (the shared
/// baseline set), or a template context's history turns, each a map of
/// strings (`{"role": …, "content": …}`).
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum ElicitationPrompt {
    Text(String),
    Turns(Vec<BTreeMap<String, String>>),
}

/// The digest of the elicitation prompts a fit paired its rows against, in
/// order: SHA-256 of Python's `json.dumps(prompts, sort_keys=True,
/// separators=(",", ":"))`.
pub fn baseline_prompts_sha256(prompts: &[ElicitationPrompt]) -> String {
    let mut text = String::from("[");
    for (i, prompt) in prompts.iter().enumerate() {
        if i > 0 {
            text.push(',');
        }
        match prompt {
            ElicitationPrompt::Text(prompt) => push_json_str(&mut text, prompt),
            ElicitationPrompt::Turns(turns) => {
                text.push('[');
                for (j, turn) in turns.iter().enumerate() {
                    if j > 0 {
                        text.push(',');
                    }
                    text.push('{');
                    // A BTreeMap orders keys by their UTF-8 bytes, which is
                    // code-point order, as `sort_keys` sorts.
                    for (k, (key, value)) in turn.iter().enumerate() {
                        if k > 0 {
                            text.push(',');
                        }
                        push_json_str(&mut text, key);
                        text.push(':');
                        push_json_str(&mut text, value);
                    }
                    text.push('}');
                }
                text.push(']');
            }
        }
    }
    text.push(']');
    hex(&Sha256::digest(text.as_bytes()))
}

/// A JSON string as Python's `json.dumps` writes it with `ensure_ascii`:
/// the two-character escapes for `"`, `\`, `\b`, `\f`, `\n`, `\r` and `\t`,
/// and `\uXXXX` (lowercase, a surrogate pair past the BMP) for every other
/// character outside printable ASCII.
fn push_json_str(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    const FINGERPRINT: &str = "5f2b9c1e0a7d4e3f8b6c2a1d0e9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f";

    fn render(node_sizes: &[u32], rows: &[(Vec<u32>, u32)]) -> Result<String> {
        capture_render_sha256(node_sizes, rows.iter().map(|(ids, pool)| (&ids[..], *pool)))
    }

    #[test]
    fn digests_are_pinned() {
        // tests/fit/test_capture_identity.py recomputes these from the byte
        // layout in the module docs with hashlib and struct.
        let rows = vec![
            (vec![1, 2, 3], 2),
            (vec![7], 0),
            (vec![151644, 8948, 198], 1),
        ];
        let render_sha = render(&[2, 1], &rows).unwrap();
        assert_eq!(
            render_sha,
            "97f22fcc24aa67e1f1067757fac9b6c67a171dbd4b74d0760555497888f424a2"
        );
        assert_eq!(
            capture_sha256(&render_sha, FINGERPRINT).unwrap(),
            "e751c98ebf010f6b649fd5b870384e739db307eb891041b6ed6db9bc119055c0"
        );
    }

    #[test]
    fn the_partition_and_pool_are_part_of_the_render() {
        let rows = vec![(vec![1, 2, 3], 2), (vec![4, 5], 1)];
        let base = render(&[1, 1], &rows).unwrap();
        assert_ne!(base, render(&[2, 0], &rows).unwrap());
        assert_ne!(base, render(&[2], &rows).unwrap());
        let moved = vec![(vec![1, 2, 3], 1), (vec![4, 5], 1)];
        assert_ne!(base, render(&[1, 1], &moved).unwrap());
        // Row boundaries are length-prefixed: the same ids split differently differ.
        let split = vec![(vec![1, 2], 1), (vec![3, 4, 5], 2)];
        assert_ne!(base, render(&[1, 1], &split).unwrap());
    }

    #[test]
    fn the_model_is_part_of_the_capture() {
        let render_sha = render(&[1], &[(vec![9, 9], 1)]).unwrap();
        let a = capture_sha256(&render_sha, FINGERPRINT).unwrap();
        let b = capture_sha256(&render_sha, "another-model").unwrap();
        assert_ne!(a, b);
        assert_ne!(a, render_sha);
    }

    #[test]
    fn malformed_inputs_are_refused() {
        let message = |r: Result<String>| r.unwrap_err().message;
        assert_eq!(
            message(render(&[2], &[(vec![1], 0)])),
            "capture render has 1 rows for nodes holding 2"
        );
        assert_eq!(
            message(render(&[1], &[(vec![], 0)])),
            "capture row 0 has no tokens"
        );
        assert_eq!(
            message(render(&[1, 1], &[(vec![1], 0), (vec![1, 2], 2)])),
            "capture row 1 pools at 2, outside its 2 tokens"
        );
        let render_sha = render(&[1], &[(vec![1], 0)]).unwrap();
        assert_eq!(
            message(capture_sha256(&render_sha.to_uppercase(), FINGERPRINT)),
            "capture_render_sha256 must be 64 lowercase hex digits"
        );
        assert_eq!(
            message(capture_sha256(&render_sha, "")),
            "a capture identity needs a model fingerprint"
        );
    }

    #[test]
    fn baseline_prompts_hash_python_json() {
        let text = |s: &str| ElicitationPrompt::Text(s.to_owned());
        let turn = |role: &str, content: &str| {
            BTreeMap::from([
                ("role".to_owned(), role.to_owned()),
                ("content".to_owned(), content.to_owned()),
            ])
        };
        let mut json = String::new();
        push_json_str(&mut json, "a\"b\\c\u{8}\u{c}\n\r\t\u{1}\u{7f} é😀");
        assert_eq!(
            json,
            r#""a\"b\\c\b\f\n\r\t\u0001\u007f \u00e9\ud83d\ude00""#
        );
        // hashlib.sha256(json.dumps(["Who are you?"], sort_keys=True,
        // separators=(",", ":")).encode()).hexdigest()
        assert_eq!(
            baseline_prompts_sha256(&[text("Who are you?")]),
            "7390a0b318f014c5163e66a8adfcd93cd5ccca5ade2d222ead1f558ac063ae94"
        );
        let turns = ElicitationPrompt::Turns(vec![turn("user", "Hi."), turn("assistant", "Hey.")]);
        assert_eq!(
            baseline_prompts_sha256(&[turns]),
            hex(&Sha256::digest(
                br#"[[{"content":"Hi.","role":"user"},{"content":"Hey.","role":"assistant"}]]"#
            ))
        );
        assert_eq!(baseline_prompts_sha256(&[]), hex(&Sha256::digest(b"[]")));
    }
}
