"""Pre-core ``fit.bake._parse_merge_expr`` (shadow mode only)."""
from __future__ import annotations

from drowse._shadow.legacy_grammar import SteeringExprError, _Parser, _lex
from drowse.errors import MergeError
from drowse.fit.bake import _MergeTerm


def _parse_merge_expr(expression: str) -> "list[_MergeTerm]":
    """Parse an additive merge expression into qualified scalar terms.

    Raises :class:`MergeError` on any parser-level issue or when a term
    uses a feature merge doesn't support (triggers, layer clauses, bare
    poles without namespaces).
    """
    if not expression or not expression.strip():
        raise MergeError("merge requires at least one component")

    try:
        toks = _lex(expression)
        terms = _Parser(toks).parse()
    except SteeringExprError as e:
        raise MergeError(f"merge expression: {e}") from e

    out: list[_MergeTerm] = []
    for term in terms:
        if term.ablation:
            raise MergeError(
                "merge expressions cannot bake dynamic mean-ablation terms ('!')"
            )
        if len(term.coeffs) != 1:
            raise MergeError(
                "merge expressions require one scalar coefficient per term"
            )
        if term.trigger is not None:
            raise MergeError(
                "merge expressions do not accept triggers "
                f"(got @{term.trigger})"
            )
        if term.layers is not None:
            raise MergeError(
                "merge expressions are layer-agnostic and take no layer "
                "clause ('{…}'); scope the baked manifold when steering it"
            )
        sel = term.selector
        if sel.manifold_position is not None:
            raise MergeError(
                "merge expressions cannot bake manifold-position ('%') terms"
            )
        if sel.operator is not None:
            raise MergeError(
                "offline merge cannot bake projection operators; live '~' and "
                "'|' require an identity-matched Mahalanobis whitener"
            )
        base = sel.base
        if base.namespace is None:
            raise MergeError(
                f"merge component '{base.concept}' must be namespace-qualified "
                f"(e.g. 'default/{base.concept}')"
            )
        out.append(_MergeTerm(
            ns=base.namespace,
            name=base.concept,
            variant=base.variant,
            coeff=term.coeff,
        ))
    return out
