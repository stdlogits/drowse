//! Python's spellings of numbers, strings and whitespace.
//!
//! drowse's canonical expressions and error text were first written by
//! Python, and tests, recipes and clients key on them: `%g` numbers in
//! `format_expr`, `repr` of floats and strings in error messages, and
//! Python's `str.isspace` in the lexer and in `strip()`. These reproduce
//! them, so the text is the same whichever runtime produced it.

/// Python's `str.isspace` for one character: Unicode `White_Space` plus the
/// four information separators `\x1c`–`\x1f`, which Python also counts.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// Python's `str.lstrip()`.
pub fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

/// The significant digits (no trailing zeros, at least one) and decimal
/// exponent of a finite, positive `x`: rounded to `precision` significant
/// digits, or the shortest digits that read back as `x`.
fn digits_and_exponent(x: f64, precision: Option<usize>) -> (String, i32) {
    let text = match precision {
        Some(p) => format!("{:.*e}", p - 1, x),
        None => format!("{x:e}"),
    };
    let (mantissa, exponent) = text.split_once('e').expect("exponent form");
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let trimmed = digits.trim_end_matches('0');
    let digits = if trimmed.is_empty() { "0" } else { trimmed };
    (
        digits.to_owned(),
        exponent.parse().expect("integer exponent"),
    )
}

/// `d.ddd × 10^exponent` in positional notation; `dot_zero` keeps `.0` on an
/// integer (`repr`), otherwise the point goes (`%g`).
fn positional(sign: &str, digits: &str, exponent: i32, dot_zero: bool) -> String {
    let mut out = String::from(sign);
    if exponent < 0 {
        out.push_str("0.");
        for _ in 0..(-exponent - 1) {
            out.push('0');
        }
        out.push_str(digits);
        return out;
    }
    let whole = exponent as usize + 1;
    if digits.len() <= whole {
        out.push_str(digits);
        for _ in digits.len()..whole {
            out.push('0');
        }
        if dot_zero {
            out.push_str(".0");
        }
    } else {
        out.push_str(&digits[..whole]);
        out.push('.');
        out.push_str(&digits[whole..]);
    }
    out
}

/// `d.ddde±XX`, the exponent signed and at least two digits.
fn scientific(sign: &str, digits: &str, exponent: i32) -> String {
    let mut out = String::from(sign);
    out.push_str(&digits[..1]);
    if digits.len() > 1 {
        out.push('.');
        out.push_str(&digits[1..]);
    }
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    out.push_str(&format!("e{exponent_sign}{:02}", exponent.unsigned_abs()));
    out
}

/// Python's `format(x, "g")`: six significant digits, positional when the
/// rounded exponent lies in `[-4, 6)`, trailing zeros and point dropped.
pub fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}inf");
    }
    if x == 0.0 {
        return format!("{sign}0");
    }
    let (digits, exponent) = digits_and_exponent(x.abs(), Some(6));
    if (-4..6).contains(&exponent) {
        positional(sign, &digits, exponent, false)
    } else {
        scientific(sign, &digits, exponent)
    }
}

/// Python's `repr(x)` (and `str(x)`) of a float: the shortest digits that
/// read back as `x`, positional when the exponent lies in `[-4, 16)`.
pub fn float_repr(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    if x.is_infinite() {
        return format!("{sign}inf");
    }
    if x == 0.0 {
        return format!("{sign}0.0");
    }
    let (digits, exponent) = digits_and_exponent(x.abs(), None);
    if (-4..16).contains(&exponent) {
        positional(sign, &digits, exponent, true)
    } else {
        scientific(sign, &digits, exponent)
    }
}

/// Python's `str(int(x))` for a finite, integral, non-negative `x`: every
/// digit, however large.
pub fn int_text(x: f64) -> String {
    format!("{x:.0}")
}

/// Python's `str.isprintable` for one character. Exact for ASCII and for the
/// assigned format, separator and private-use ranges; an unassigned code
/// point counts as printable here, where Python would escape it.
fn is_printable(c: char) -> bool {
    let n = c as u32;
    if n < 0x7f {
        return n >= 0x20;
    }
    !matches!(
        n,
        0x7f..=0xa0
            | 0xad
            | 0x600..=0x605
            | 0x61c
            | 0x6dd
            | 0x70f
            | 0x890..=0x891
            | 0x8e2
            | 0x1680
            | 0x180e
            | 0x2000..=0x200f
            | 0x2028..=0x202f
            | 0x205f..=0x2064
            | 0x2066..=0x206f
            | 0x3000
            | 0xe000..=0xf8ff
            | 0xfdd0..=0xfdef
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0xfffe..=0xffff
            | 0x110bd
            | 0x110cd
            | 0x13430..=0x1343f
            | 0x1bca0..=0x1bca3
            | 0x1d173..=0x1d17a
            | 0xe0001
            | 0xe0020..=0xe007f
            | 0xf0000..=0x10ffff
    )
}

/// Python's `repr(s)` of a string: single quotes unless the text holds a
/// single quote and no double one, with Python's escapes.
pub fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let n = c as u32;
                if n < 0x100 {
                    out.push_str(&format!("\\x{n:02x}"));
                } else if n < 0x10000 {
                    out.push_str(&format!("\\u{n:04x}"));
                } else {
                    out.push_str(&format!("\\U{n:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// Python's `repr(b)` of a bool.
pub fn bool_repr(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_matches_python() {
        let cases: &[(f64, &str)] = &[
            (0.5, "0.5"),
            (1.0, "1"),
            (-0.0, "-0"),
            (0.0, "0"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (-1234567.0, "-1.23457e+06"),
            (0.1234567, "0.123457"),
            (999999.5, "1e+06"),
            (1e100, "1e+100"),
            (2.5e-7, "2.5e-07"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
            (f64::NAN, "nan"),
            (0.1015625, "0.101562"),
            (0.01953125, "0.0195312"),
            (1234565.0, "1.23456e+06"),
            (100.0, "100"),
        ];
        for &(x, want) in cases {
            assert_eq!(fmt_g(x), want, "{x}");
        }
    }

    #[test]
    fn repr_matches_python() {
        let cases: &[(f64, &str)] = &[
            (0.5, "0.5"),
            (1.0, "1.0"),
            (-0.0, "-0.0"),
            (1e-5, "1e-05"),
            (0.0001, "0.0001"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (0.1, "0.1"),
            (2.5, "2.5"),
            (f64::INFINITY, "inf"),
            (123.456, "123.456"),
        ];
        for &(x, want) in cases {
            assert_eq!(float_repr(x), want, "{x}");
        }
    }

    #[test]
    fn str_repr_matches_python() {
        assert_eq!(str_repr("abc"), "'abc'");
        assert_eq!(str_repr(""), "''");
        assert_eq!(str_repr("it's"), "\"it's\"");
        assert_eq!(str_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(str_repr("a\\b\n"), "'a\\\\b\\n'");
        assert_eq!(str_repr("\u{0}"), "'\\x00'");
        assert_eq!(str_repr("\u{a0}é"), "'\\xa0é'");
        assert_eq!(str_repr("\u{200b}"), "'\\u200b'");
    }

    #[test]
    fn whitespace_matches_python() {
        assert!(is_space('\u{1c}'));
        assert!(is_space('\u{3000}'));
        assert!(!is_space('\u{200b}'));
        assert_eq!(strip("\u{1f} a \t"), "a");
    }

    #[test]
    fn integers_print_every_digit() {
        assert_eq!(int_text(1e20), "100000000000000000000");
        assert_eq!(int_text(7.0), "7");
    }
}
