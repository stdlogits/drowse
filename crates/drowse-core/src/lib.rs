//! drowse-core: the one implementation of drowse's steering semantics.
//!
//! It owns the steering grammar and IR, lowering to a backend-neutral program,
//! per-forward control evaluation, the read-side host algebra and the fit
//! math. It depends on no binding layer and no GPU runtime: `drowse-core-py`
//! exposes it to Python as `drowse._core`, and `drowse-core-wasm` to drowse.ai.
//! Python executes a program with torch hooks; the browser executes it on
//! melatonin. The migration is staged; `crates/drowse-core/DESIGN.md` is the
//! plan and records which stage has landed.

#![forbid(unsafe_code)]
