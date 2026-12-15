//! drowse-core: the one implementation of drowse's steering semantics.
//!
//! It owns the steering grammar and IR, lowering to a backend-neutral program,
//! per-forward control evaluation, the read-side host algebra and the fit
//! math. It depends on no binding layer and no GPU runtime: `drowse-core-py`
//! exposes it to Python as `drowse._core`, and `drowse-core-wasm` to drowse.ai.
//! Python executes a program with torch hooks; the browser executes it on
//! melatonin. The migration is staged; `crates/drowse-core/DESIGN.md` is the
//! plan and records which stage has landed.
//!
//! Stage 1 holds the language: [`grammar`] (lexer, parser, fold, formatter),
//! its IR ([`ir`]), layer selectors ([`layers`]), naming and unit references
//! ([`naming`]), the bare-atom ladder over the installed manifolds
//! ([`selectors`]) and the offline merge subset ([`bake`]).
//!
//! Stage 2 holds the fit and metric math, [`fit`]: the whitener, frames and
//! RBF surfaces, domains and the foot solve, the σ-field, topology, fold,
//! Procrustes, transfer, DLS and the geometry stage `fit::pipeline::fit_geometry`,
//! bit-identical natively and under wasm32.
//!
//! Stage 3 holds composition and lowering: [`compose`] turns a resolved
//! steering stack head into one backend-neutral [`program::Program`]
//! (synthesis, gains, shares, κ compensation, the curved/affine
//! orthogonalization, unit lowering), [`program::Program::frame`] evaluates
//! its controls once per forward, and [`reference`] runs it in f64 to check
//! the executors.
//!
//! Stage 4 holds the read side, [`reads`]: gate keys and the read families
//! that produce them, a program's [`reads::ReadOp`]s and
//! [`reads::GateSource`]s, the geometry probe's attach algebra and f64 host
//! read, the unit taps' reading scales and the lens family's depth weights
//! and read raise.
//!
//! Stage 5a holds the melatonin executor's side, as data: [`melatonin`]
//! emits a program as melatonin's hook-program wire v1 (the actions, their
//! buffers, each action's control and where each read lands) and
//! [`curved_wgsl`] packs a curved write for the per-row WGSL kernel it
//! lowers to. drowse-core never links melatonin. [`program_json`] writes a
//! program as versioned, byte-stable JSON and reads it back.
//!
//! The prompt renderer is [`prompt`]: a chat family's turn grammar as data
//! (built in for the families drowse.ai runs, derived from a live chat
//! template in Python), stitched into segments each runtime tokenizes, so
//! Python and the browser feed a model the same prompt ids. [`capture`] names
//! what a fit fed it: the capture identity a fitted sidecar records, so a
//! fit one runtime made is current in the other.

#![forbid(unsafe_code)]

pub mod bake;
pub mod capture;
pub mod compose;
pub mod curved_wgsl;
pub mod error;
pub mod fit;
pub mod grammar;
pub mod ir;
pub mod layers;
pub mod melatonin;
pub mod naming;
pub mod program;
pub mod program_json;
pub mod prompt;
pub mod pyfmt;
mod pyfmt_printable;
pub mod reads;
pub mod reference;
pub mod replay;
pub mod selectors;

pub use error::{CoreError, ErrorKind, Result};
pub use grammar::{format_expr, parse_expr, parse_terms, referenced_selectors, term_parts};
pub use ir::{Cmp, Control, Entry, LayerScope, Position, ProbeGate, ProjOp, Steering, Term};
pub use selectors::{Atoms, ManifoldEntry, SelectorIndex, StaticAtoms};
