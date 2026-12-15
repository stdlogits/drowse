//! The one error type every core function returns.
//!
//! A binding maps `kind` onto its host's error classes: Python raises the
//! existing `drowse.errors` family (so HTTP statuses and the wire `code` stay
//! what they were), the wasm build throws an `Error` carrying `kind` and `col`.

use std::fmt;

use serde::Serialize;

/// What went wrong, as the host's error class names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    /// A steering expression that does not parse or fold (`SteeringExprError`,
    /// 400); `col` is the failing character's index when the parser knows it.
    SteeringExpr,
    /// A malformed layer selector (`LayerSelectorError`, 400); `col` is the
    /// failing entry's offset into the selector text.
    LayerSelector,
    /// Any other caller mistake (`RequestError`, 400).
    Request,
    /// A malformed unit name (`UnitRefError`, 400).
    UnitRef,
    /// A selector that names no valid variant (`SelectorError`, 400).
    Selector,
    /// A bare name that matches more than one installed manifold
    /// (`AmbiguousSelectorError`, 400).
    AmbiguousSelector,
    /// An expression outside the offline merge subset (`MergeError`, 422).
    Merge,
    /// A host callback failed (the binding re-raises the host's own error).
    Host,
    /// Fit or metric input the math cannot take: wrong shapes, non-finite
    /// values, a size past a ceiling (`ValueError`).
    Value,
    /// A manifold spec the fit rejects (`ManifoldSpecError`, 400).
    ManifoldSpec,
    /// RBF nodes that are not affinely poised (`PoisednessError`, 400).
    Poisedness,
    /// A neutral whitener that cannot be fitted or applied (`WhitenerError`).
    Whitener,
    /// A cross-model alignment that cannot be fitted (`AlignmentError`, 422).
    Alignment,
    /// A profile operation on incompatible operands (`ProfileError`).
    Profile,
    /// Steering terms that cannot compose (`SteeringCompositionError`).
    SteeringComposition,
    /// A `%` position whose coordinate count does not match the manifold's
    /// domain (`ManifoldArityError`, a `SteeringCompositionError`).
    ManifoldArity,
    /// Two curved manifolds whose spans collide at a shared layer
    /// (`OverlappingManifoldError`, a `SteeringCompositionError`).
    OverlappingManifold,
    /// A `%` position naming a node the manifold does not have
    /// (`UnknownManifoldLabelError`, a 404).
    UnknownManifoldLabel,
    /// A numerical step that failed to converge or decide (`RuntimeError`).
    Runtime,
    /// A probe gate on a channel its read family never produces
    /// (`UnsupportedProbeChannelError`, a `RequestError`, 400).
    UnsupportedProbeChannel,
    /// A program the target executor cannot run as written: a write with
    /// no lowering on melatonin, or a site the model lacks
    /// (`UnexecutableProgramError`, a `SteeringCompositionError`, 422).
    Unexecutable,
    /// A scene the grammar cannot stitch: an unknown seat, a system prompt
    /// the family refuses, a shape only the chat template renders
    /// (`SceneRenderError`, 400).
    SceneRender,
    /// A scene turn carrying thinking on a grammar without a think pair
    /// (`SceneThinkingUnsupportedError`, 400).
    SceneThinkingUnsupported,
    /// A cast label that is not a role slug (`InvalidRoleError`, a
    /// `RequestError`, 400).
    InvalidRole,
}

/// A typed core error: its kind, its text and, for parse errors, the
/// character column (counted in Unicode scalar values, as Python indexes
/// strings) it points at.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CoreError {
    pub kind: ErrorKind,
    pub message: String,
    pub col: Option<usize>,
}

impl CoreError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            col: None,
        }
    }

    pub fn at(kind: ErrorKind, message: impl Into<String>, col: usize) -> Self {
        Self {
            kind,
            message: message.into(),
            col: Some(col),
        }
    }

    /// A steering-expression error without a column (fold-time errors).
    pub fn expr(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::SteeringExpr, message)
    }

    /// A steering-expression error at `col`.
    pub fn expr_at(message: impl Into<String>, col: usize) -> Self {
        Self::at(ErrorKind::SteeringExpr, message, col)
    }
}

impl fmt::Display for CoreError {
    /// The text a host shows: a steering-expression error ends in `(col N)`,
    /// as `SteeringExprError` renders it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.kind, self.col) {
            (ErrorKind::SteeringExpr, Some(col)) => write!(f, "{} (col {col})", self.message),
            _ => f.write_str(&self.message),
        }
    }
}

impl std::error::Error for CoreError {}

pub type Result<T> = std::result::Result<T, CoreError>;
