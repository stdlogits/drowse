"""The steering kernel.

:func:`subspace_inject` is the along/onto kernel a curved ``%`` write runs
(:class:`~drowse.steering.hooks.CurvedOp`); its affine branch is the
algebra an affine write's split push + ablation reproduces.  Composition —
the per-group synthesis of the affine terms into one merged subspace and the
gains — is drowse-core's (``compose``); the hooks run the lowered program.
The kernel is hot-path code: no host syncs, fp32 arithmetic.  drowse-core's
``reference`` executor is its f64 twin.
"""
from __future__ import annotations

import torch

from drowse.geometry.domains import ManifoldDomain
from drowse.geometry.invert import DEFAULT_INVERSION_DAMPING, _gn_step
from drowse.geometry.rbf import eval_rbf, eval_rbf_jet
from drowse.geometry.subspace import LayerSubspace

# Per-position guard for the principal-angle residual transport in
# :func:`_frame_rotation_transport`: a principal plane whose ``sin θ`` is below
# this is treated as a no-op rotation (its in-plane direction ``nᵢ`` is a 0/0),
# which is also exactly the ``p_new == p`` identity-at-rest case.
_ROTATE_EPSILON: float = 1e-6


def _soft_norm_cap_scale(
    norm_pre: torch.Tensor, norm_post_sq: torch.Tensor, norm_cap: float,
) -> torch.Tensor:
    """Per-row shrink ``min(1, norm_cap·‖h‖ / ‖h_new‖)``.

    The curved kernel's soft cap against off-domain RBF extrapolation.
    ``norm_pre`` is ``‖h‖`` and ``norm_post_sq`` is ``‖h_new‖²``, both
    ``(.., 1)``; the result is the ``(.., 1)`` scale (``1`` within the cap).
    Affine injection is uncapped.
    """
    return (
        norm_cap * norm_pre
        / norm_post_sq.clamp_min(0.0).sqrt().clamp(min=1e-6)
    ).clamp_(max=1.0)


def _orthonormalize_columns(
    m: torch.Tensor, *, eps: float = _ROTATE_EPSILON,
) -> torch.Tensor:
    """Modified Gram-Schmidt orthonormalization of the columns of ``m`` (.., R, n).

    Returns ``(.., R, n)`` with orthonormal columns spanning the same range.
    Pure matmul / elementwise — **no** ``torch.linalg.qr``, which is
    unimplemented on the MPS backend (no autograd-fallback either), so this runs
    natively on every device.  ``n`` is the small intrinsic dim (≤ a handful),
    so the Python loop is cheap.  A column that collapses to ~0 after
    orthogonalization (a rank-deficient frame at a fold) is zeroed rather than
    amplified by the norm division — the downstream principal-angle SVD treats
    the resulting zero overlap row as a 90° angle, i.e. no transport in it.
    """
    cols: list[torch.Tensor] = []
    for i in range(m.shape[-1]):
        v = m[..., i]                                       # (.., R)
        for u in cols:
            v = v - (u * v).sum(dim=-1, keepdim=True) * u
        norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        v = torch.where(norm > eps, v / norm.clamp(min=eps), torch.zeros_like(v))
        cols.append(v)
    return torch.stack(cols, dim=-1)                        # (.., R, n)


def _principal_pairs_1d(
    qa: torch.Tensor, qb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Principal pair of two lines: ``a = qa``, ``b = ±qb`` with ``aᵀb = c ≥ 0``.

    The 1×1 overlap ``[c0] = qaᵀqb`` has the trivial SVD ``|c0|`` with the
    sign absorbed into ``b`` — exactly what ``linalg.svd`` returns, on-device.
    """
    c0 = (qa * qb).sum(dim=-2, keepdim=True)       # (.., 1, 1) = qaᵀqb
    sign = torch.where(c0 >= 0.0, torch.ones_like(c0), -torch.ones_like(c0))
    return qa, qb * sign, c0.squeeze(-2).abs().clamp(0.0, 1.0)


def _principal_pairs_2d(
    qa: torch.Tensor, qb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Principal pairs of two planes from a closed-form 2×2 SVD, on-device.

    ``M = qaᵀqb``; the right singular vectors are the eigenvectors of the
    symmetric ``MᵀM`` at angle ``θ = ½·atan2(2r, p − q)``.  ``u₁ = Mv₁/‖Mv₁‖``
    and ``u₂ = ±u₁^⊥`` with the sign that makes ``σ₂ = u₂ᵀMv₂ ≥ 0``, so ``U``
    is exactly orthonormal and ``aᵢᵀbⱼ = σᵢδᵢⱼ`` holds to the eigenvector
    accuracy.  Replaces the MPS CPU hop of ``linalg.svd`` for the 2-D case.
    """
    m = qa.transpose(-1, -2) @ qb                  # (.., 2, 2)
    g = m.transpose(-1, -2) @ m                    # (.., 2, 2) MᵀM
    theta = 0.5 * torch.atan2(2.0 * g[..., 0, 1], g[..., 0, 0] - g[..., 1, 1])
    cs, sn = torch.cos(theta), torch.sin(theta)
    v = torch.stack((
        torch.stack((cs, -sn), dim=-1),
        torch.stack((sn, cs), dim=-1),
    ), dim=-2)                                     # (.., 2, 2) columns v₁, v₂
    mv = m @ v                                     # columns Mv₁, Mv₂
    s1 = torch.linalg.vector_norm(mv[..., 0], dim=-1)          # (..,)
    fallback = torch.zeros_like(mv[..., 0])
    fallback[..., 0] = 1.0                          # M ≈ 0: any orthonormal U
    u1 = torch.where(
        (s1 > _ROTATE_EPSILON).unsqueeze(-1),
        mv[..., 0] / s1.clamp(min=_ROTATE_EPSILON).unsqueeze(-1),
        fallback,
    )
    u1_perp = torch.stack((-u1[..., 1], u1[..., 0]), dim=-1)
    d2 = (u1_perp * mv[..., 1]).sum(dim=-1)        # signed σ₂
    u2 = u1_perp * torch.where(d2 >= 0.0, 1.0, -1.0).unsqueeze(-1)
    u = torch.stack((u1, u2), dim=-1)              # (.., 2, 2)
    c = torch.stack((s1, d2.abs()), dim=-1).clamp(0.0, 1.0)
    return qa @ u, qb @ v, c


def _principal_pairs_svd(
    qa: torch.Tensor, qb: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Principal pairs from ``linalg.svd`` of the ``n×n`` overlap (``n ≥ 3``).

    ``linalg.svd`` is unimplemented on Metal, so on MPS the tiny overlap hops
    to CPU explicitly (one round trip per call).
    """
    m = qa.transpose(-1, -2) @ qb
    if m.device.type == "mps":
        u, s, vh = (t.to(m.device) for t in torch.linalg.svd(m.cpu()))
    else:
        u, s, vh = torch.linalg.svd(m)
    return qa @ u, qb @ vh.transpose(-1, -2), s.clamp(-1.0, 1.0)


def _rotate_planes(
    Hn: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
) -> torch.Tensor:
    """Apply the planar rotations ``aᵢ → bᵢ`` (``cos θᵢ = cᵢ``) to ``Hn``."""
    s = (1.0 - c * c).clamp(min=0.0).sqrt()        # (.., n) sin θᵢ
    # nᵢ = unit(bᵢ − cᵢ aᵢ): the in-(aᵢ,bᵢ)-plane direction ⊥ aᵢ that aᵢ rotates
    # toward (‖bᵢ − cᵢ aᵢ‖ = sᵢ).  Guard the sᵢ≈0 (no-rotation) planes — their
    # nᵢ is a 0/0 and their planar rotation is the identity anyway.
    perp = b - c.unsqueeze(-2) * a                 # (.., R, n)
    perp_norm = torch.linalg.vector_norm(perp, dim=-2, keepdim=True)  # (.., 1, n)
    n_dir = perp / perp_norm.clamp(min=_ROTATE_EPSILON)  # (.., R, n) unit nᵢ
    # Hn's components in each plane and the planar-rotation change
    # (aᵢ → cᵢaᵢ + sᵢnᵢ, nᵢ → −sᵢaᵢ + cᵢnᵢ):
    #   Δ = Σᵢ [(cᵢ−1)αᵢ − sᵢβᵢ] aᵢ + [sᵢαᵢ + (cᵢ−1)βᵢ] nᵢ.
    alpha = (a * Hn.unsqueeze(-1)).sum(dim=-2)     # (.., n)  aᵢᵀ Hn
    beta = (n_dir * Hn.unsqueeze(-1)).sum(dim=-2)  # (.., n)  nᵢᵀ Hn
    active = (s > _ROTATE_EPSILON).to(Hn.dtype)    # (.., n) skip sᵢ≈0 planes
    d_a = ((c - 1.0) * alpha - s * beta) * active  # (.., n)
    d_n = (s * alpha + (c - 1.0) * beta) * active  # (.., n)
    delta = (
        (a * d_a.unsqueeze(-2)).sum(dim=-1) + (n_dir * d_n.unsqueeze(-2)).sum(dim=-1)
    )                                              # (.., R)
    return Hn + delta


def _frame_rotation_transport(
    Hn: torch.Tensor,      # (.., R) off-surface residual to transport
    j_old: torch.Tensor,   # (.., R, n) tangent at the old foot p
    j_new: torch.Tensor,   # (.., R, n) tangent at the new foot p_new
) -> torch.Tensor:
    """Transport ``Hn`` from the tangent frame at the old foot to the frame at
    the new foot by the minimal (principal-angle) orthogonal rotation between
    the two tangent subspaces.

    The rotation maps ``span(j_old) → span(j_new)`` (and hence their normal
    complements) by rotating each pair of principal vectors ``aᵢ → bᵢ`` in its
    own plane, identity on the orthogonal complement of both frames.  Two
    load-bearing guarantees follow:

    - **Identity at rest.**  When the foot doesn't move (``p_new == p``, i.e.
      ``along == 0``) the frames coincide, every principal angle is 0, and the
      rotation is *exactly* the identity — so ``subspace_inject`` returns its
      input untouched regardless of foot-solve accuracy.  Anything that
      reprojects ``Hn`` onto the normal space instead corrupts an off-neutral
      activation by the residual's tangential part, which never vanishes at an
      approximate foot; the guarantee is why this is a rotation.
    - **No information loss.**  A rotation preserves ``‖Hn‖`` and discards no
      component; the residual's full content rides the frame as it turns.

    All ``O(R·n)`` per position, no ``(R, R)`` matrix materialized.  fp32.  The
    principal pairs are closed-form on-device for ``n ≤ 2``; ``n ≥ 3`` takes
    the SVD (a CPU hop on MPS).
    """
    # Orthonormal bases of the two tangent spaces (basis-choice-arbitrary; the
    # principal pairs are invariant to that choice).  Modified Gram-Schmidt,
    # not ``torch.linalg.qr`` — the latter is unimplemented on MPS.
    qa = _orthonormalize_columns(j_old)            # (.., R, n)
    qb = _orthonormalize_columns(j_new)            # (.., R, n)
    n = qa.shape[-1]
    pairs = (
        _principal_pairs_1d if n == 1
        else _principal_pairs_2d if n == 2
        else _principal_pairs_svd
    )
    return _rotate_planes(Hn, *pairs(qa, qb))


def subspace_inject(
    h: torch.Tensor,
    subspace: LayerSubspace,
    domain: ManifoldDomain,
    target_coord: torch.Tensor,
    foot_seed: torch.Tensor,
    along: "float | torch.Tensor",
    onto: "float | torch.Tensor",
    *,
    gn_steps: int = 1,
    norm_cap: float = 3.0,
    damping: float = DEFAULT_INVERSION_DAMPING,
    mean_proj: "torch.Tensor | None" = None,
    origin: "torch.Tensor | None" = None,
    kappa: "float | torch.Tensor" = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The unified two-operation manifold injection — drowse's one steering kernel.

    Decomposes ``h = mean + H_m + H_n + H_o`` against the layer's affine
    subspace and its RBF surface ``M``, then applies two near-orthogonal
    operations (``along`` is unclamped on the affine path; ``onto`` is in ``[0, 1]``):

    - **along** (``a``): **translate** the projected foot ``p*`` by the fixed
      neutral→target offset (scaled by ``a``) via
      :meth:`ManifoldDomain.translate_foot` — every token's foot shifts by the
      same displacement, which preserves the per-token in-subspace spread and
      keeps strong steer coherent (collapsing each foot onto the absolute target
      instead erases that spread and degenerates into looping).  Then transport
      the off-manifold residual ``H_n`` from the tangent frame at the old foot to
      the frame at the new foot by the minimal orthogonal (principal-angle)
      rotation between the two tangent subspaces
      (:func:`_frame_rotation_transport`) — *exactly* the identity when the foot
      didn't move, so the curved path is identity at ``along == 0`` regardless of
      foot-solve accuracy; norm-preserving and lossless.  Tangential /
      directional; leaves ``H_o`` untouched.  By moving *on the surface* it never
      cuts through the off-manifold low-density region.

    ``origin`` is the neutral foot — the translate reference; it is coord 0 for
    an affine fit, so the affine path ignores it.  ``kappa`` is the per-axis
    collapse blend on the affine path: scalar ``0.0`` ⇒ pure translate, or a
    ``(R,)`` mask (drowse-core's synthesis) whose ``κ=1`` ablation axes
    collapse toward 0 while ``κ=0`` push axes translate.  (Curved manifolds are
    push-only, so they take the scalar-0 / pure-translate :meth:`translate_foot`.)
    - **onto** (``o``): collapse the off-surface residual ``H_n`` toward the
      surface within the subspace.  With no σ-field (zero-thickness wire) this
      scales ``H_n`` by ``(1 − o)`` — at ``o = 1`` the activation lands on the
      mean surface.  With a fuzzy-manifold σ-field (:meth:`~drowse.geometry.subspace.LayerSubspace.sigma_at`)
      it instead shrinks ``‖H_n‖`` toward the local within-node thickness
      ``σ(z)`` (the *tube*), so ``o = 1`` lands one-σ off the wire — a sample-like
      point on the surface's typical set — direction preserved and never
      expanding a residual already inside the tube.  Vacuous when the surface
      fills its subspace (``H_n ≈ 0``, every affine term).

    The off-*subspace* residual ``H_o`` is **always kept verbatim**.  That is the
    composition invariant: ``H_o`` is the Mahalanobis-orthogonal complement of
    *this* subspace, i.e. every composing neighbor's span, so touching it would
    couple otherwise-orthogonal terms.  ``~``/``|`` semantics live inside the
    subspace instead, as push/ablation axes of the merged affine basis.

    All subspace arithmetic runs in **reduced (R-dim) coordinates**: ``read``
    rows read them and ``basis`` rows write them back.  The frame is
    Mahalanobis-orthonormal, so ``‖H_n_reduced‖ = ‖H_n‖_M`` exactly, the
    transport's norm-preservation holds in that metric, and the cost is
    ``O(R)`` not ``O(D)``.  fp32 throughout (fp16 sum-of-squares overflows at
    large ``D``).

    ``foot_seed`` ``(.., n)`` is the warm start for the nearest-point foot — the
    previous token's foot on the hot path, refined by ``gn_steps`` shared
    :func:`_gn_step` iterations (one per token in steady state).  Returns
    ``(h_new, foot)`` where ``foot`` ``(.., n)`` is *this* token's refined
    pre-slide foot, to seed the next token.

    Order is fixed **along → onto**: the transport (along) must run before
    ``onto`` scales the transported residual.  No global norm preservation —
    ``onto`` is *meant* to shrink ``‖h − mean‖``, and the apply-time (mean-1)
    share normalization controls the per-α magnitude; a soft cap
    ``‖h_new‖ ≤ norm_cap·‖h‖`` guards only against off-domain RBF extrapolation
    blowup.
    """
    h_f32 = h.to(torch.float32)
    mean = subspace.mean.to(torch.float32)            # (D,)
    basis = subspace.basis.to(torch.float32)          # (R, D) write rows
    read = subspace.read.to(torch.float32)            # (R, D) read rows
    target = target_coord.to(device=h_f32.device, dtype=torch.float32)

    if subspace.is_affine:
        # --- flat (folded-vector) shortcut --------------------------------
        # The surface fills the subspace, so the injected target is already in
        # the layer's reduced frame: the foot is ``q`` exactly,
        # ``H_n ≡ 0`` and ``onto`` is vacuous (ignored).  Ordinary fits have an
        # identity authoring→reduced map; rectangular transfers bake their
        # explicit map into the resolved per-layer target before this kernel.
        # No GN solve, no RBF eval, no tangent Gram-solve — the cost the common
        # steering case can't pay.
        #
        # ``q = (h − mean)·readᵀ = h·readᵀ − mean·readᵀ`` is computed
        # **without** the full-width ``centered = h − mean`` temporary: the
        # ``(R,)`` ``mean_proj = mean·readᵀ`` is a tiny reduced-space constant
        # (one dot product at R=1).  Hot callers (the single-affine fast hook)
        # precompute it once at ``recompose`` and thread it in; everyone else
        # gets the inline ``mean @ read.T``.  ALONG translates ``q`` by the
        # fixed offset ``along·target``; the off-subspace residual ``H_o`` (the
        # Mahalanobis-orthogonal complement, ``(I − basisᵀ read)(h − mean)``)
        # is kept verbatim (``h_new = h + Δ·basis`` is a fresh tensor, never an
        # in-place mutation of ``h``).
        mp = mean_proj if mean_proj is not None else (mean @ read.T)  # (R,)
        q = h_f32 @ read.T - mp                         # (.., R)
        # Per-axis κ-blend of the foot toward ``target`` (``origin`` is span-coord
        # 0 in the ν-anchored affine frame; an affine fit is always on the flat
        # ``CustomDomain`` — identity clamp — so this analytic is exact):
        #   push axis   (κ=0): ``q + along·target``        — translate by the
        #     fixed offset, preserving the per-token in-subspace spread (coherent);
        #   ablate axis (κ=1): ``q + along·(0 − q)``       — collapse the
        #     component toward 0 (remove the ablated direction).
        # ``kappa`` is a scalar (``0.0`` ⇒ pure translate) or a per-axis ``(R,)``
        # mask from drowse-core's synthesis (0 push / 1 ablate).
        p_new = q + along * (target - kappa * q)        # (.., n==R)
        h_new = h_f32 + ((p_new - q) @ basis)           # keep H_o verbatim
        # No soft norm cap on the affine branch.  The cap only ever guarded
        # off-domain RBF *extrapolation* blowup; a flat affine fit has no RBF
        # surface (``clamp_position`` is identity on the flat ``CustomDomain``),
        # so ``p_new`` is always in-frame and the displacement ``(p_new − q)@basis``
        # is a bounded steering offset added to a large-norm residual stream — it
        # cannot plausibly push ``‖h_new‖`` past ``3·‖h‖``.  This is the same
        # reasoning (and now the same behavior) as the runtime affine path
        # (``drowse.steering.hooks.AffineOp``), which never caps; the
        # mixed push+ablate (κ≠0) affine term only *shrinks* the ablated axes, so
        # it can't grow the norm past the pure-push case either.  Dropping it
        # removes the two per-fire full-width norm reductions on the affine kernel
        # path (curved fits keep the cap below).
        # Return fp32; the caller's ``hidden.copy_(h_new)`` downcasts to the
        # model dtype on the copy, so an explicit ``.to(h.dtype)`` here would
        # only allocate a redundant full-width model-dtype temporary per fire.
        return h_new, q

    # Reduced coords of ``h`` without a full-width ``h − mean`` temporary: the
    # read rows are dual to the basis, so ``q = h·Pᵀ − mean·Pᵀ`` and the whole
    # update is one reduced displacement ``δ`` added back as ``h + δ·B``.
    # Reduced coordinates are Mahalanobis-orthonormal, so the foot solve,
    # the residual transport and the σ-tube below all measure in that metric.
    mp = mean_proj if mean_proj is not None else (mean @ read.T)  # (R,)
    q = h_f32 @ read.T - mp                            # (.., R)

    np_, rw, pc = subspace.rbf_params()
    np_ = np_.to(torch.float32)
    rw = rw.to(torch.float32)
    pc = pc.to(torch.float32)
    offset = subspace.coord_offset.to(torch.float32)  # (m,)
    scale = subspace.coord_scale.to(torch.float32)    # (m,)

    # --- foot p* : nearest point on M to q, warm-started from foot_seed ---
    p = foot_seed
    for _ in range(int(gn_steps)):
        p = _gn_step(p, q, np_, rw, pc, offset, scale, domain, damping)

    along_zero = not isinstance(along, torch.Tensor) and float(along) == 0.0
    onto_zero = not isinstance(onto, torch.Tensor) and float(onto) == 0.0

    emb_old = (domain.embed(p) - offset) / scale       # (.., m)

    # --- ALONG: translate the foot along the surface ---
    # Translate p* by the parallel-transported neutral→target offset (scaled by
    # ``along``), preserving the per-token foot spread rather than collapsing
    # every foot onto the absolute target.  ``origin`` is this layer's neutral
    # foot; falls back to coord 0.  When along == 0 the transport is exactly
    # the identity, so the tangent frames (and the n>=2 SVD) are skipped.
    if along_zero:
        foot_red = eval_rbf(np_, rw, pc, emb_old)      # (.., R)
        emb_new = emb_old
        foot_new_red = foot_red
        Hn_trans = q - foot_red                        # off-manifold-in-subspace
    else:
        foot_red, jac_old = eval_rbf_jet(np_, rw, pc, emb_old)
        org = origin if origin is not None else torch.zeros_like(target)
        p_new = domain.translate_foot(p, org, target, along)  # (.., n)
        emb_new = (domain.embed(p_new) - offset) / scale       # (.., m)
        foot_new_red, jac_new = eval_rbf_jet(np_, rw, pc, emb_new)
        # World-reduced tangent columns of M at the old/new feet: dRBF/dcoord
        # chained through the embedding Jacobian.
        j_old = (jac_old / scale) @ domain.tangent_jacobian(p)      # (.., R, n)
        j_new = (jac_new / scale) @ domain.tangent_jacobian(p_new)  # (.., R, n)
        Hn_trans = _frame_rotation_transport(q - foot_red, j_old, j_new)

    # --- ONTO: collapse the transported off-manifold residual toward the tube ---
    # Zero-thickness wire (no sigma field — SAE-curved fits): scale ``H_n`` by
    # ``(1 − o)``, landing on the mean surface at ``o = 1``.  Fuzzy (sigma field
    # present): shrink ``‖H_n‖`` toward the local within-node thickness
    # ``σ(z)`` instead, so ``o = 1`` lands one-σ off the wire — the surface's
    # typical set — direction preserved, never expanding a residual already
    # inside the tube.  ``σ = 0`` reproduces the ``(1 − o)`` collapse exactly.
    if onto_zero:
        Hn_final = Hn_trans
    else:
        sigma = subspace.sigma_at(emb_new, normalized=True)  # (..,) σ(z)
        hn_norm = torch.linalg.vector_norm(Hn_trans, dim=-1)  # (..,)
        shrink = torch.clamp(
            1.0 - sigma / hn_norm.clamp(min=1e-6), min=0.0,
        )                                                     # (..,)
        onto_scale = 1.0 - onto * shrink                     # (..,) in [1−o, 1]
        Hn_final = onto_scale.unsqueeze(-1) * Hn_trans        # (.., R)

    # The off-subspace residual ``H_o`` rides ``h`` untouched: it is every
    # composing neighbor's span, so only the in-subspace displacement is added.
    delta = foot_new_red + Hn_final - q                       # (.., R)
    # Soft cap ``‖h_new‖ ≤ norm_cap·‖h‖`` against off-domain RBF extrapolation:
    # a guard on the raw residual norm, so Euclidean.  ``‖h + δ·B‖² = ‖h‖²
    # + 2 (h·Bᵀ)·δ + δ (B Bᵀ) δᵀ`` evaluated in reduced space (the frame is
    # Mahalanobis-, not Euclidean-orthonormal, hence the ``B Bᵀ`` Gram): one
    # full-width reduction and one ``R``-wide product, one full-width write.
    norm_pre = torch.linalg.vector_norm(h_f32, dim=-1, keepdim=True)   # (.., 1)
    h_on_basis = h_f32 @ basis.T                              # (.., R)
    norm_post_sq = (
        norm_pre * norm_pre
        + 2.0 * (h_on_basis * delta).sum(dim=-1, keepdim=True)
        + ((delta @ (basis @ basis.T)) * delta).sum(dim=-1, keepdim=True)
    )
    cap = _soft_norm_cap_scale(norm_pre, norm_post_sq, norm_cap)  # (.., 1)
    h_new = (delta @ basis).add_(h_f32).mul_(cap)        # (.., D)
    # Return fp32 (see the affine branch): the caller's ``hidden.copy_`` does
    # the model-dtype downcast, so no per-fire ``.to(h.dtype)`` temporary.
    return h_new, p


__all__ = [
    "subspace_inject",
]
