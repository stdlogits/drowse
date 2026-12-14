//! The lexer. Columns count Unicode scalar values, as Python indexes text.

use crate::error::{CoreError, Result};
use crate::pyfmt::{float_repr, is_space, str_repr};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Num,
    Ident,
    Layers,
    Dot,
    Slash,
    Colon,
    Star,
    Plus,
    Minus,
    At,
    Tilde,
    Ortho,
    Bang,
    Percent,
    Comma,
    LBrack,
    RBrack,
    Amp,
    Hash,
    Gt,
    Gte,
    Lt,
    Lte,
    Eof,
}

impl Kind {
    /// The token's name in error text.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kind::Num => "NUM",
            Kind::Ident => "IDENT",
            Kind::Layers => "LAYERS",
            Kind::Dot => "DOT",
            Kind::Slash => "SLASH",
            Kind::Colon => "COLON",
            Kind::Star => "STAR",
            Kind::Plus => "PLUS",
            Kind::Minus => "MINUS",
            Kind::At => "AT",
            Kind::Tilde => "TILDE",
            Kind::Ortho => "ORTHO",
            Kind::Bang => "BANG",
            Kind::Percent => "PERCENT",
            Kind::Comma => "COMMA",
            Kind::LBrack => "LBRACK",
            Kind::RBrack => "RBRACK",
            Kind::Amp => "AMP",
            Kind::Hash => "HASH",
            Kind::Gt => "GT",
            Kind::Gte => "GTE",
            Kind::Lt => "LT",
            Kind::Lte => "LTE",
            Kind::Eof => "EOF",
        }
    }

    fn single(c: char) -> Option<Kind> {
        Some(match c {
            '.' => Kind::Dot,
            '/' => Kind::Slash,
            ':' => Kind::Colon,
            '*' => Kind::Star,
            '+' => Kind::Plus,
            '-' => Kind::Minus,
            '@' => Kind::At,
            '~' => Kind::Tilde,
            '|' => Kind::Ortho,
            '!' => Kind::Bang,
            '%' => Kind::Percent,
            ',' => Kind::Comma,
            '[' => Kind::LBrack,
            ']' => Kind::RBrack,
            '&' => Kind::Amp,
            '#' => Kind::Hash,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tok {
    pub kind: Kind,
    /// The source text (an identifier, an operator, a layer clause's body).
    pub text: String,
    /// A number's value; 0 for every other kind.
    pub num: f64,
    pub col: usize,
}

impl Tok {
    /// Python's `repr` of the token's value: a number's float repr, else the
    /// quoted text.
    pub(crate) fn value_repr(&self) -> String {
        if self.kind == Kind::Num {
            float_repr(self.num)
        } else {
            str_repr(&self.text)
        }
    }

    /// Python's `str` of the token's value.
    pub(crate) fn value_str(&self) -> String {
        if self.kind == Kind::Num {
            float_repr(self.num)
        } else {
            self.text.clone()
        }
    }
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The length of the number at `i`: `(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?`,
/// ASCII digits only.
fn number_len(chars: &[char], i: usize) -> usize {
    let digit = |j: usize| chars.get(j).is_some_and(char::is_ascii_digit);
    let mut j = i;
    if digit(j) {
        while digit(j) {
            j += 1;
        }
        if chars.get(j) == Some(&'.') {
            j += 1;
            while digit(j) {
                j += 1;
            }
        }
    } else {
        j += 1; // the '.', followed by a digit
        while digit(j) {
            j += 1;
        }
    }
    if matches!(chars.get(j), Some('e' | 'E')) {
        let mut k = j + 1;
        if matches!(chars.get(k), Some('+' | '-')) {
            k += 1;
        }
        if digit(k) {
            while digit(k) {
                k += 1;
            }
            j = k;
        }
    }
    j - i
}

pub(crate) fn lex(text: &str) -> Result<Vec<Tok>> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut toks = Vec::new();
    let tok = |kind, text: String, col| Tok {
        kind,
        text,
        num: 0.0,
        col,
    };
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if is_space(c) {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let len = number_len(&chars, i);
            let source: String = chars[i..i + len].iter().collect();
            let num = source.parse::<f64>().map_err(|_| {
                CoreError::expr_at(
                    format!("malformed number at {}", str_repr(&c.to_string())),
                    i,
                )
            })?;
            toks.push(Tok {
                kind: Kind::Num,
                text: source,
                num,
                col: i,
            });
            i += len;
            continue;
        }
        if c == '>' || c == '<' {
            let two = chars.get(i + 1) == Some(&'=');
            let kind = match (c, two) {
                ('>', true) => Kind::Gte,
                ('<', true) => Kind::Lte,
                ('>', false) => Kind::Gt,
                _ => Kind::Lt,
            };
            let len = if two { 2 } else { 1 };
            toks.push(tok(kind, chars[i..i + len].iter().collect(), i));
            i += len;
            continue;
        }
        if let Some(kind) = Kind::single(c) {
            toks.push(tok(kind, c.to_string(), i));
            i += 1;
            continue;
        }
        if c == '{' {
            // A layer clause: its body is the layer-selector language, handed
            // to that parser whole.
            let Some(close) = chars[i + 1..].iter().position(|&ch| ch == '}') else {
                return Err(CoreError::expr_at(
                    "unterminated layer clause; close it with '}'",
                    i,
                ));
            };
            let close = i + 1 + close;
            toks.push(tok(Kind::Layers, chars[i + 1..close].iter().collect(), i));
            i = close + 1;
            continue;
        }
        if c.is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < n {
                let ch = chars[i];
                // A '-' joins two identifier segments (`sae-release`) only with
                // an identifier character on each side; otherwise it is MINUS.
                if is_ident_char(ch)
                    || (ch == '-' && chars.get(i + 1).is_some_and(|&next| is_ident_char(next)))
                {
                    i += 1;
                    continue;
                }
                break;
            }
            toks.push(tok(Kind::Ident, chars[start..i].iter().collect(), start));
            continue;
        }
        if c == '"' || c == '\'' {
            return Err(CoreError::expr_at(
                "quoted identifiers are not supported; use underscores for multi-word concept \
                 names (e.g. 'artificial_intelligence') and '.' for bipolar pairs (e.g. \
                 'human.artificial_intelligence')",
                i,
            ));
        }
        return Err(CoreError::expr_at(
            format!("unexpected character {}", str_repr(&c.to_string())),
            i,
        ));
    }
    toks.push(tok(Kind::Eof, String::new(), n));
    Ok(toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<Kind> {
        lex(text).unwrap().into_iter().map(|t| t.kind).collect()
    }

    #[test]
    fn numbers() {
        for (text, want) in [
            ("1", 1.0),
            (".5", 0.5),
            ("2.", 2.0),
            ("1e-3", 1e-3),
            ("2.e5", 2e5),
            ("1E+2", 100.0),
        ] {
            let toks = lex(text).unwrap();
            assert_eq!(toks[0].kind, Kind::Num, "{text}");
            assert_eq!(toks[0].num, want, "{text}");
            assert_eq!(toks.len(), 2, "{text}");
        }
        assert_eq!(kinds("1e"), vec![Kind::Num, Kind::Ident, Kind::Eof]);
    }

    #[test]
    fn identifiers_join_dashes() {
        let toks = lex("a-b - c-").unwrap();
        assert_eq!(toks[0].text, "a-b");
        assert_eq!(toks[1].kind, Kind::Minus);
        assert_eq!(toks[2].text, "c");
        assert_eq!(toks[3].kind, Kind::Minus);
    }

    #[test]
    fn columns_count_characters() {
        let err = lex("é x").unwrap_err();
        assert_eq!(err.col, Some(0));
        assert_eq!(err.message, "unexpected character 'é'");
        let toks = lex("ü{4} x").unwrap_err();
        assert_eq!(toks.col, Some(0));
        let toks = lex("\u{3000}x").unwrap();
        assert_eq!(toks[0].col, 1);
    }

    #[test]
    fn layer_clauses_lex_whole() {
        let toks = lex("x{4-8, 20}@y").unwrap();
        assert_eq!(toks[1].kind, Kind::Layers);
        assert_eq!(toks[1].text, "4-8, 20");
        assert_eq!(toks[2].col, 10);
        assert_eq!(
            lex("x{4").unwrap_err().message,
            "unterminated layer clause; close it with '}'"
        );
    }
}
