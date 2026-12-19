//! The parser: tokens to [`SyntaxTerm`]s.

use super::lex::{Kind, Tok};
use super::syntax::{Atom, Selector, Shape, SyntaxTerm, WrittenLayers};
use super::{DEFAULT_ABLATION_COEFF, DEFAULT_COEFF, MANIFOLD_COMPOSE_MSG, UNIT_COMPOSE_MSG};
use crate::error::{CoreError, Result};
use crate::ir::{Cmp, Control, Position, ProjOp};
use crate::layers::{LayerSelection, parse_layer_selector};
use crate::naming::{UNIT_FORM, is_reserved_namespace, is_unit_namespace, parse_unit_ref};
use crate::pyfmt::int_text;

/// Every trigger preset, by its grammar names.
pub(crate) fn preset(name: &str) -> Option<Control> {
    Some(match name {
        "both" => Control::BOTH,
        "after" => Control::AFTER_THINKING,
        "before" | "prompt" => Control::PROMPT_ONLY,
        "thinking" => Control::THINKING_ONLY,
        "response" | "generated" => Control::GENERATED_ONLY,
        _ => return None,
    })
}

/// Everything `@` accepts, for the parse errors.
const TRIGGER_FORMS_HELP: &str = "valid: after, before, both, generated, prompt, response, \
     thinking; 'first:<n>' / 'after:<n>' token windows; 'when:<probe><op><threshold>' probe \
     gates; or a compound '<preset>&when:<probe><op><threshold>'";

pub(crate) struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    pub(crate) fn new(toks: Vec<Tok>) -> Self {
        Self { toks, pos: 0 }
    }

    fn peek(&self) -> &Tok {
        &self.toks[self.pos.min(self.toks.len() - 1)]
    }

    fn peek_kind(&self) -> Kind {
        self.peek().kind
    }

    fn consume(&mut self) -> Tok {
        let tok = self.peek().clone();
        self.pos += 1;
        tok
    }

    fn expect(&mut self, kind: Kind) -> Result<Tok> {
        let tok = self.peek();
        if tok.kind != kind {
            return Err(CoreError::expr_at(
                format!(
                    "expected {}, got {} ({})",
                    kind.name(),
                    tok.kind.name(),
                    tok.value_repr()
                ),
                tok.col,
            ));
        }
        Ok(self.consume())
    }

    pub(crate) fn parse(mut self) -> Result<Vec<SyntaxTerm>> {
        let mut sign = 1.0;
        if matches!(self.peek_kind(), Kind::Plus | Kind::Minus) {
            sign = if self.consume().kind == Kind::Minus {
                -1.0
            } else {
                1.0
            };
        }
        let mut terms = vec![self.term(sign)?];
        while matches!(self.peek_kind(), Kind::Plus | Kind::Minus) {
            let sign = if self.consume().kind == Kind::Minus {
                -1.0
            } else {
                1.0
            };
            terms.push(self.term(sign)?);
        }
        let tok = self.peek();
        match tok.kind {
            Kind::Eof => Ok(terms),
            Kind::Ident => Err(CoreError::expr_at(
                format!(
                    "unexpected identifier {} after a complete term; multi-word concept names \
                     use underscores (e.g. 'artificial_intelligence', not 'artificial \
                     intelligence'), and bipolar pairs join with '.' (e.g. \
                     'human.artificial_intelligence')",
                    tok.value_repr()
                ),
                tok.col,
            )),
            _ => Err(CoreError::expr_at(
                format!(
                    "unexpected token {} ({})",
                    tok.kind.name(),
                    tok.value_repr()
                ),
                tok.col,
            )),
        }
    }

    fn term(&mut self, sign: f64) -> Result<SyntaxTerm> {
        let mut explicit = false;
        let mut coeffs = vec![sign * DEFAULT_COEFF];
        if self.peek_kind() == Kind::Num {
            coeffs = vec![sign * self.consume().num];
            explicit = true;
            // The comma run: up to two values, (along, onto) on a `%` term,
            // each carrying the term's sign. Whether a run is legal for the
            // selector is the fold's call.
            while self.peek_kind() == Kind::Comma {
                self.consume();
                coeffs.push(sign * self.signed_num()?);
                if coeffs.len() > 2 {
                    return Err(CoreError::expr_at(
                        "a manifold coefficient slot takes at most 2 comma-separated values \
                         (along, onto); got more",
                        self.toks[self.pos - 1].col,
                    ));
                }
            }
            if self.peek_kind() == Kind::Star {
                self.consume();
            }
        }
        let mut ablation = false;
        if self.peek_kind() == Kind::Bang {
            self.consume();
            ablation = true;
            if !explicit {
                coeffs = vec![sign * DEFAULT_ABLATION_COEFF];
            }
        }
        let selector = self.selector()?;
        let base = &selector.base;
        let unpushable = base
            .namespace
            .as_deref()
            .filter(|ns| is_unit_namespace(ns))
            .and_then(|ns| parse_unit_ref(ns, &base.concept).ok())
            .and_then(|unit| unit.kind.unpushable_reason());
        if let (Some(why), false) = (unpushable, ablation) {
            return Err(CoreError::expr_at(
                format!(
                    "{why}; silence it with !{}/{}",
                    base.namespace.as_deref().unwrap_or_default(),
                    base.concept
                ),
                base.col,
            ));
        }
        let mut layers = None;
        if self.peek_kind() == Kind::Layers {
            layers = Some(self.layer_clause(&selector)?);
        }
        let mut control = None;
        if self.peek_kind() == Kind::At {
            self.consume();
            control = Some(self.trigger()?);
            if self.peek_kind() == Kind::Layers {
                return Err(CoreError::expr_at(
                    "the layer clause goes before the '@' trigger (e.g. 'x{4-8}@response'); \
                     gate probes take no layer clause",
                    self.peek().col,
                ));
            }
        }
        Ok(SyntaxTerm {
            coeffs,
            selector,
            control,
            ablation,
            layers,
        })
    }

    /// A `{…}` clause through the one layer-selector parser.
    fn layer_clause(&mut self, selector: &Selector) -> Result<WrittenLayers> {
        let tok = self.consume();
        for atom in std::iter::once(&selector.base).chain(selector.onto()) {
            if let Some(ns) = atom.namespace.as_deref().filter(|ns| is_unit_namespace(ns)) {
                return Err(CoreError::expr_at(
                    format!("a unit ('{ns}/…') carries its own layer and takes no layer clause"),
                    tok.col,
                ));
            }
        }
        let parsed = parse_layer_selector(&tok.text, false).map_err(|e| {
            CoreError::expr_at(
                format!("layer clause: {}", e.message),
                tok.col + 1 + e.col.unwrap_or(0),
            )
        })?;
        let Some(parsed) = parsed else {
            return Err(CoreError::expr_at(
                "empty layer clause; name layers ('{4-8,20}'), 'workspace' or 'all'",
                tok.col,
            ));
        };
        let next = self.peek();
        match next.kind {
            Kind::Layers => {
                return Err(CoreError::expr_at(
                    "a term takes one layer clause",
                    next.col,
                ));
            }
            Kind::Tilde | Kind::Ortho | Kind::Percent => {
                return Err(CoreError::expr_at(
                    "the layer clause follows the whole selector (e.g. 'a~b{4-8}', 'm%x{4-8}')",
                    next.col,
                ));
            }
            _ => {}
        }
        Ok(match parsed {
            LayerSelection::Indices(mut indices) => {
                indices.sort_unstable();
                WrittenLayers::Indices(indices)
            }
            LayerSelection::Workspace => WrittenLayers::Workspace,
            LayerSelection::All | LayerSelection::Sample => WrittenLayers::All,
        })
    }

    /// The whole `@` clause (the `@` consumed): `phase ["&" gate] | gate`.
    fn trigger(&mut self) -> Result<Control> {
        let tok = self.expect(Kind::Ident)?;
        if tok.text == "when" {
            return self.when_gate_clause();
        }
        let base = self.phase(&tok)?;
        if self.peek_kind() != Kind::Amp {
            return Ok(base);
        }
        self.consume();
        let gate_tok = self.expect(Kind::Ident)?;
        if gate_tok.text != "when" {
            return Err(CoreError::expr_at(
                format!(
                    "a compound trigger's second clause must be a probe gate \
                     ('&when:<probe><op><threshold>'); got '{}'",
                    gate_tok.text
                ),
                gate_tok.col,
            ));
        }
        let gated = self.when_gate_clause()?;
        // The phase supplies the window verbatim and the gate the condition,
        // so `@<preset>&when:…` round-trips a gated preset exactly.
        Ok(Control {
            gate: gated.gate,
            ..base
        })
    }

    /// A preset name, or a `first:N` / `after:N` token window.
    fn phase(&mut self, tok: &Tok) -> Result<Control> {
        let kw = tok.text.as_str();
        if matches!(kw, "first" | "after") && self.peek_kind() == Kind::Colon {
            self.consume();
            let n_tok = self.expect(Kind::Num)?;
            let n = n_tok.num;
            if n.fract() != 0.0 || !n.is_finite() || n > f64::from(u32::MAX) {
                return Err(CoreError::expr_at(
                    format!(
                        "trigger '@{kw}:' takes a non-negative integer token count, got '{}'",
                        n_tok.value_str()
                    ),
                    n_tok.col,
                ));
            }
            let n = n as u32;
            return Ok(if kw == "first" {
                Control::first(n)
            } else {
                Control::after(n)
            });
        }
        if kw == "first" {
            return Err(CoreError::expr_at(
                "trigger '@first' requires ':' followed by a token count (e.g. '@first:5')",
                tok.col,
            ));
        }
        preset(kw).ok_or_else(|| {
            CoreError::expr_at(
                format!(
                    "unknown trigger '@{kw}'; {TRIGGER_FORMS_HELP}.  Note: '@' is for triggers \
                     only; HF revisions are not accepted inside steering expressions."
                ),
                tok.col,
            )
        })
    }

    /// The `:` after `when`, then the gate.
    fn when_gate_clause(&mut self) -> Result<Control> {
        if self.peek_kind() != Kind::Colon {
            return Err(CoreError::expr_at(
                format!(
                    "trigger '@when' requires ':' followed by a probe gate (e.g. \
                     '@when:angry.calm>0.4'); got {}",
                    self.peek_kind().name()
                ),
                self.peek().col,
            ));
        }
        self.consume();
        self.when_gate()
    }

    /// `probe op signed_num`, the probe stored verbatim as the scalar key the
    /// read side writes: `p`, `p.q`, `p[i]`, `p:fraction`, `p:membership`,
    /// `p@label`, `p~label`, each optionally `ns/`-qualified.
    fn when_gate(&mut self) -> Result<Control> {
        let probe_tok = self.expect(Kind::Ident)?;
        let mut probe = probe_tok.text.clone();
        if self.peek_kind() == Kind::Slash {
            self.consume();
            let (namespace, name) = self.namespaced(probe)?;
            probe = format!("{namespace}/{name}");
            if is_unit_namespace(&namespace)
                && matches!(
                    self.peek_kind(),
                    Kind::Colon | Kind::At | Kind::Tilde | Kind::LBrack
                )
            {
                // A unit emits one scalar under its bare name; a channel
                // suffix would name a key nothing writes.
                return Err(CoreError::expr_at(
                    format!(
                        "a unit probe ('{probe}') is one scalar and takes no channel suffix ('{}')",
                        self.peek().value_str()
                    ),
                    self.peek().col,
                ));
            }
        }
        match self.peek_kind() {
            Kind::Colon => {
                self.consume();
                let suffix = self.expect(Kind::Ident)?;
                if suffix.text != "fraction" && suffix.text != "membership" {
                    return Err(CoreError::expr_at(
                        format!(
                            "unknown manifold gate channel '{probe}:{}'; expected \
                             '<manifold>:fraction', '<manifold>:membership', \
                             '<manifold>@<label>', or '<manifold>~<label>'",
                            suffix.text
                        ),
                        suffix.col,
                    ));
                }
                probe = format!("{probe}:{}", suffix.text);
            }
            Kind::At | Kind::Tilde => {
                let mark = if self.consume().kind == Kind::At {
                    '@'
                } else {
                    '~'
                };
                let label = self.expect(Kind::Ident)?;
                probe = format!("{probe}{mark}{}", label.text);
            }
            _ => {
                if self.peek_kind() == Kind::Dot {
                    self.consume();
                    let rhs = self.expect(Kind::Ident)?;
                    probe = format!("{probe}.{}", rhs.text);
                }
                if self.peek_kind() == Kind::LBrack {
                    self.consume();
                    let idx = self.expect(Kind::Num)?;
                    if idx.num.fract() != 0.0 || !idx.num.is_finite() {
                        return Err(CoreError::expr_at(
                            format!(
                                "coordinate index must be a non-negative integer, got '{}'",
                                idx.value_str()
                            ),
                            idx.col,
                        ));
                    }
                    self.expect(Kind::RBrack)?;
                    probe = format!("{probe}[{}]", int_text(idx.num));
                }
            }
        }
        let op_tok = self.consume();
        let op = match op_tok.kind {
            Kind::Gt => Cmp::Gt,
            Kind::Gte => Cmp::Ge,
            Kind::Lt => Cmp::Lt,
            Kind::Lte => Cmp::Le,
            other => {
                return Err(CoreError::expr_at(
                    format!(
                        "expected comparison op (>, >=, <, <=) in '@when:' clause, got {} ({})",
                        other.name(),
                        op_tok.value_repr()
                    ),
                    op_tok.col,
                ));
            }
        };
        let threshold = self.signed_num()?;
        Ok(Control::when(probe, op, threshold))
    }

    fn signed_num(&mut self) -> Result<f64> {
        let mut sign = 1.0;
        match self.peek_kind() {
            Kind::Minus => {
                self.consume();
                sign = -1.0;
            }
            Kind::Plus => {
                self.consume();
            }
            _ => {}
        }
        Ok(sign * self.expect(Kind::Num)?.num)
    }

    fn selector(&mut self) -> Result<Selector> {
        let base = self.atom()?;
        let is_unit = base.namespace.as_deref().is_some_and(is_unit_namespace);
        if is_unit && matches!(self.peek_kind(), Kind::Percent | Kind::Tilde | Kind::Ortho) {
            return Err(CoreError::expr_at(UNIT_COMPOSE_MSG, self.peek().col));
        }
        match self.peek_kind() {
            Kind::Percent => {
                // `base % NUM(,NUM)*` or `base % label`; arity and label
                // existence are checked when the manifold loads.
                self.consume();
                let position = if self.peek_kind() == Kind::Ident {
                    Position::Label(self.consume().text)
                } else {
                    let mut coords = vec![self.signed_num()?];
                    while self.peek_kind() == Kind::Comma {
                        self.consume();
                        coords.push(self.signed_num()?);
                    }
                    Position::Coords(coords)
                };
                if matches!(self.peek_kind(), Kind::Tilde | Kind::Ortho | Kind::Percent) {
                    return Err(CoreError::expr_at(MANIFOLD_COMPOSE_MSG, self.peek().col));
                }
                Ok(Selector {
                    base,
                    shape: Shape::Position { position },
                })
            }
            Kind::Tilde | Kind::Ortho => {
                let operator = if self.consume().kind == Kind::Tilde {
                    ProjOp::Keep
                } else {
                    ProjOp::Remove
                };
                let onto = self.atom()?;
                if onto.namespace.as_deref().is_some_and(is_unit_namespace) {
                    return Err(CoreError::expr_at(UNIT_COMPOSE_MSG, onto.col));
                }
                if matches!(self.peek_kind(), Kind::Tilde | Kind::Ortho) {
                    return Err(CoreError::expr_at(
                        "chained projection is not allowed; use one '~' or '|' per term",
                        self.peek().col,
                    ));
                }
                Ok(Selector {
                    base,
                    shape: Shape::Projection { operator, onto },
                })
            }
            _ => Ok(Selector {
                base,
                shape: Shape::Plain,
            }),
        }
    }

    /// The namespace and the name after `<namespace>/`: a feature id after
    /// `sae/`, a vocab id `#<int>` after `jlens/`/`slens/`, a unit's id after
    /// its layer (both canonical: `L08/mlp0344` is `L8/mlp344`), else an
    /// identifier.
    fn namespaced(&mut self, namespace: String) -> Result<(String, String)> {
        if is_unit_namespace(&namespace) {
            return self.unit(&namespace);
        }
        let name = self.namespaced_name(&namespace)?;
        Ok((namespace, name))
    }

    fn namespaced_name(&mut self, namespace: &str) -> Result<String> {
        if namespace == "sae" && self.peek_kind() == Kind::Num {
            return self.non_negative_int("SAE feature id");
        }
        if matches!(namespace, "jlens" | "slens") && self.peek_kind() == Kind::Hash {
            let hash = self.consume();
            if self.peek().col != hash.col + 1 {
                return Err(CoreError::expr_at(
                    "token id must follow '#' with no space",
                    self.peek().col,
                ));
            }
            return Ok(format!("#{}", self.non_negative_int("token id")?));
        }
        Ok(self.expect(Kind::Ident)?.text)
    }

    fn unit(&mut self, namespace: &str) -> Result<(String, String)> {
        let tok = self.peek().clone();
        if tok.kind != Kind::Ident {
            return Err(CoreError::expr_at(
                format!("'{namespace}/' takes a unit, e.g. '{namespace}/mlp344'; {UNIT_FORM}"),
                tok.col,
            ));
        }
        self.consume();
        let unit = parse_unit_ref(namespace, &tok.text)
            .map_err(|e| CoreError::expr_at(e.message, tok.col))?;
        if self.peek_kind() == Kind::Dot {
            return Err(CoreError::expr_at(
                format!("'{unit}' is a whole unit and takes no '.'"),
                self.peek().col,
            ));
        }
        Ok((
            format!("L{}", unit.layer),
            format!("{}{}", unit.token(), unit.index),
        ))
    }

    fn non_negative_int(&mut self, what: &str) -> Result<String> {
        let tok = self.expect(Kind::Num)?;
        if tok.num.fract() != 0.0 || !tok.num.is_finite() {
            return Err(CoreError::expr_at(
                format!("{what} must be a non-negative integer"),
                tok.col,
            ));
        }
        Ok(int_text(tok.num))
    }

    fn atom(&mut self) -> Result<Atom> {
        let first = self.expect(Kind::Ident)?;
        let col = first.col;
        let mut namespace = None;
        let mut concept = first.text;
        if self.peek_kind() == Kind::Slash {
            self.consume();
            let (ns, name) = self.namespaced(concept)?;
            namespace = Some(ns);
            concept = name;
        }
        if self.peek_kind() == Kind::Dot {
            self.consume();
            let rhs = self.expect(Kind::Ident)?;
            concept = format!("{concept}.{}", rhs.text);
        }
        let mut variant = "raw".to_owned();
        if self.peek_kind() == Kind::Colon {
            self.consume();
            let v = self.expect(Kind::Ident)?;
            variant = v.text;
            if let Some(ns) = namespace.as_deref().filter(|ns| is_reserved_namespace(ns)) {
                return Err(CoreError::expr_at(
                    format!("'{ns}/' atoms name instrument units and take no ':{variant}' variant"),
                    v.col,
                ));
            }
        }
        Ok(Atom {
            namespace,
            concept,
            variant,
            col,
        })
    }
}
