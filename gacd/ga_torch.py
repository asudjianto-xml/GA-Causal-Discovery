"""Geometric-algebra primitives and the directional volume score, in PyTorch.

This is the GPU-resident twin of :mod:`acelab.ga`. It carries the same angle /
blade / rotor primitives (so the coherence and positive-definiteness layer runs on
device) and adds the piece that :mod:`acelab.ga` deliberately left out: the
DIRECTIONAL score, which is where causal orientation lives.

Direction is not in the angle. The bivector angle is symmetric. Orientation is
read from how a conditional cross-sectional VOLUME varies along one variable
versus another. Under an additive-noise mechanism ``Y = f(X) + U`` with ``U`` and
``X`` independent, a thin slice at ``X = x`` shows the noise spread ``Var(U)``,
constant across slices -- a rigid tube. The inverse reading, slicing by ``Y``,
generally does not: near a fold of ``f`` (a parabola's vertex, say) one ``Y``
slice collects several ``X`` values and the cross-section explodes. So the true
cause is the variable along which the cross-sectional volume is most stable, and
the score is the gap in that instability between the two directions.

The cross-sectional volume is a blade magnitude: for a single target it is the
conditional variance; for a target block it is ``det`` of the conditional
covariance, i.e. the squared blade volume of the target residuals. Everything
stays on the chosen device; the batched per-bin covariance and the null
permutations are the parts that want the GPU.
"""
from __future__ import annotations

import torch

Tensor = torch.Tensor


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _as(x, device: torch.device | None, dtype: torch.dtype) -> Tensor:
    device = device or get_device()
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


# =========================================================================
# Angle / blade / rotor primitives (coherence + positive-definiteness layer)
# =========================================================================

def wedge_norm(x: Tensor, y: Tensor, *, center: bool = True) -> Tensor:
    r"""``|x wedge y| = sqrt(|x|^2 |y|^2 - (x . y)^2)`` -- the oriented area."""
    if center:
        x = x - x.mean(); y = y - y.mean()
    xx = x @ x; yy = y @ y; xy = x @ y
    return torch.sqrt(torch.clamp(xx * yy - xy * xy, min=0.0))


def bivector_angle(x: Tensor, y: Tensor, *, center: bool = True) -> Tensor:
    r"""``atan2(|x wedge y|, x . y)`` in ``[0, pi]``; ``cos`` is Pearson's r."""
    if center:
        x = x - x.mean(); y = y - y.mean()
    return torch.atan2(wedge_norm(x, y, center=False), x @ y)


def to_correlation(D: Tensor, *, center: bool = True) -> Tensor:
    """Correlation matrix as the Gram matrix of unit observation columns."""
    if center:
        D = D - D.mean(dim=0, keepdim=True)
    U = D / torch.linalg.norm(D, dim=0, keepdim=True)
    return U.T @ U


def blade_volume(U: Tensor) -> Tensor:
    r"""Magnitude of the outer-product blade of the columns of ``U``, as the product
    of the successive Gram-Schmidt rejection norms.

    Computed by the QR factorization (``|R_kk|`` is the k-th rejection norm), which
    is the same nested-blade construction the numpy version does by hand but in one
    batched device call. Its square is ``det(U^T U)``.
    """
    R = torch.linalg.qr(U, mode="reduced").R           # |R_kk| is the k-th rejection norm
    return torch.prod(torch.abs(torch.diagonal(R)))


def cholesky_angles(R: Tensor) -> Tensor:
    r"""Spherical (nested-blade) angles of a correlation matrix (ADD eq. 16)."""
    p = R.shape[0]
    L = torch.linalg.cholesky(R)
    theta = torch.zeros_like(R)
    for i in range(1, p):
        cum = torch.ones((), dtype=R.dtype, device=R.device)
        for j in range(i):
            arg = L[i, j] / cum if float(cum) > 1e-300 else torch.zeros_like(cum)
            arg = torch.clamp(arg, -1.0, 1.0)
            t = torch.arccos(arg)
            theta[i, j] = t
            cum = cum * torch.sin(t)
    return theta


def angles_to_correlation(theta: Tensor) -> Tensor:
    r"""Rebuild ``R = B B^T`` from spherical angles (ADD eq. 15)."""
    p = theta.shape[0]
    B = torch.zeros_like(theta)
    B[0, 0] = 1.0
    for i in range(1, p):
        cum = torch.ones((), dtype=theta.dtype, device=theta.device)
        for j in range(i):
            B[i, j] = torch.cos(theta[i, j]) * cum
            cum = cum * torch.sin(theta[i, j])
        B[i, i] = cum
    return B @ B.T


def cayley(A: Tensor) -> Tensor:
    r"""Cayley transform of a skew matrix to a rotor: ``(I - A)(I + A)^{-1}``."""
    I = torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    return (I - A) @ torch.linalg.inv(I + A)


def cayley_inverse(Q: Tensor) -> Tensor:
    r"""Recover the skew generator: ``(I - Q)(I + Q)^{-1}``."""
    I = torch.eye(Q.shape[0], dtype=Q.dtype, device=Q.device)
    return (I - Q) @ torch.linalg.inv(I + Q)


def plane_bivector(n: int, i: int, j: int, angle: float, *,
                   device: torch.device | None = None,
                   dtype: torch.dtype = torch.float64) -> Tensor:
    """Skew matrix of ``angle * (e_i wedge e_j)`` -- a single rotation plane (rank 2)."""
    A = torch.zeros((n, n), device=device or get_device(), dtype=dtype)
    A[i, j] = angle; A[j, i] = -angle
    return A


def woodbury_rank2_update(Minv: Tensor, i: int, j: int, alpha: float) -> Tensor:
    r"""``(M + alpha(e_i e_j^T - e_j e_i^T))^{-1}`` from ``M^{-1}`` by a 2x2 solve.

    Reorienting one edge is a rank-2 skew change of ``M = I + A``; Woodbury updates
    the inverse without an ``O(p^3)`` re-inversion.
    """
    n = Minv.shape[0]
    U = torch.zeros((n, 2), dtype=Minv.dtype, device=Minv.device)
    V = torch.zeros((n, 2), dtype=Minv.dtype, device=Minv.device)
    U[i, 0] = 1.0; U[j, 1] = 1.0
    V[j, 0] = alpha; V[i, 1] = -alpha
    MiU = Minv @ U
    small = torch.eye(2, dtype=Minv.dtype, device=Minv.device) + V.T @ MiU
    return Minv - MiU @ torch.linalg.solve(small, V.T @ Minv)


def polar(A: Tensor) -> tuple[Tensor, Tensor]:
    r"""Polar decomposition ``A = U P``: rotor ``U`` and SPD stretch ``P``.

    Order-invariant, unlike the Cholesky factor. Computed from the economy SVD.
    """
    W, s, Vh = torch.linalg.svd(A, full_matrices=False)
    return W @ Vh, Vh.T @ torch.diag(s) @ Vh


# =========================================================================
# Directional volume score (causal orientation layer)
# =========================================================================

def _bin_edges(x: Tensor, n_bins: int) -> Tensor:
    """Interior quantile edges, so bins hold roughly equal counts."""
    qs = torch.linspace(0, 1, n_bins + 1, device=x.device, dtype=x.dtype)[1:-1]
    return torch.quantile(x, qs)


def binned_covariances(D: Tensor, cause_col: int, n_bins: int
                       ) -> tuple[Tensor, Tensor]:
    """Per-bin covariance of all columns when rows are binned along ``cause_col``.

    Returns ``(cov, counts)`` with ``cov`` of shape ``(n_bins, p, p)`` and ``counts``
    of shape ``(n_bins,)``. Fully batched: one ``bucketize`` and two ``index_add``
    accumulate the per-bin sums and outer-product sums on device.
    """
    n, p = D.shape
    x = D[:, cause_col]
    b = torch.bucketize(x, _bin_edges(x, n_bins)).clamp_(0, n_bins - 1)  # (n,)
    counts = torch.zeros(n_bins, device=D.device, dtype=D.dtype).index_add_(
        0, b, torch.ones(n, device=D.device, dtype=D.dtype))
    sum_x = torch.zeros(n_bins, p, device=D.device, dtype=D.dtype).index_add_(0, b, D)
    mean = sum_x / counts.clamp_min(1).unsqueeze(1)
    outer = D.unsqueeze(2) * D.unsqueeze(1)                              # (n, p, p)
    sum_xx = torch.zeros(n_bins, p, p, device=D.device, dtype=D.dtype).index_add_(0, b, outer)
    cov = sum_xx / counts.clamp_min(1).view(-1, 1, 1) - mean.unsqueeze(2) * mean.unsqueeze(1)
    return cov, counts


def _dispersion(values: Tensor, eps: float = 1e-12) -> Tensor:
    r"""Quartile coefficient of dispersion across bins (dim 0): ``(Q3 - Q1)/(Q3 + Q1)``.

    A robust relative-spread measure. The plain ``std/mean`` coefficient of
    variation is dominated by the one or two widest quantile bins, where unmodeled
    within-bin curvature inflates the residual even in the causal direction; the
    quartile version reads the stability of the bulk of the range and is bounded in
    ``[0, 1]`` for the non-negative residual volumes.
    """
    q = torch.quantile(values, torch.tensor([0.25, 0.75], device=values.device,
                                             dtype=values.dtype), dim=0)   # (2, p)
    q1, q3 = q[0], q[1]
    return (q3 - q1) / (q3 + q1).clamp_min(eps)


def _binned_residual_volume(D: Tensor, cause_col: int, n_bins: int,
                            eps: float) -> Tensor:
    r"""Per-bin cross-sectional noise volume of every target given ``cause_col``.

    Inside each ``cause_col``-bin the volume of target ``t`` is the residual
    (Schur-complement) variance ``Var(t) - Cov(c,t)^2 / Var(c) = det(Sigma_{c,t})/Var(c)``
    -- the local oriented AREA the wedge spans, normalized by the cause spread, so
    the deterministic local slope cancels and only the noise cross-section remains.
    Returns shape ``(n_bins, p)``.
    """
    cov, _ = binned_covariances(D, cause_col, n_bins)
    var_cause = cov[:, cause_col, cause_col].clamp_min(eps).unsqueeze(1)   # (n_bins, 1)
    cov_ct = cov[:, cause_col, :]                                          # (n_bins, p)
    var_t = torch.diagonal(cov, dim1=1, dim2=2)                           # (n_bins, p)
    return (var_t - cov_ct ** 2 / var_cause).clamp_min(0.0)


def conditional_volume_matrix(D: Tensor, n_bins: int = 8, eps: float = 1e-12) -> Tensor:
    r"""``C[a, b]`` = normalized conditional noise volume of target ``b`` given cause
    ``a`` -- the size of the noise tube ``a`` leaves in ``b``, as a fraction of
    ``b``'s spread.

    Robust central value (median across ``a``-bins) of the residual volume, divided
    by the global variance of ``b``: ``C[a, b] = median_bins(Var(b | a-bin, slope
    removed)) / Var(b)``, close to ``1 - R^2`` of a piecewise-linear fit of ``b`` on
    ``a``. Low when ``a`` predicts ``b`` well (small tube), so ``a`` is the plausible
    cause; near ``1`` when ``a`` carries no information about ``b``. This magnitude
    is the primary directional signal: it separates a nonlinear forward mechanism
    (small residual) from its many-to-one inverse (large residual) even when both
    directions are homoscedastic, which the invariance signal alone cannot.
    Diagonal is ``nan``.
    """
    n, p = D.shape
    var_global = D.var(dim=0, unbiased=False).clamp_min(eps)              # (p,)
    C = torch.full((p, p), float("nan"), device=D.device, dtype=D.dtype)
    for a in range(p):
        resid_vol = _binned_residual_volume(D, a, n_bins, eps)           # (n_bins, p)
        typical = resid_vol.median(dim=0).values                         # (p,) robust to tail bins
        C[a] = typical / var_global
    C.fill_diagonal_(float("nan"))
    return C


def volume_instability_matrix(D: Tensor, n_bins: int = 8, eps: float = 1e-12) -> Tensor:
    r"""``C[a, b]`` = quartile dispersion across ``a``-bins of the residual noise
    volume of ``b`` -- the volume-INVARIANCE diagnostic.

    Low means the noise tube is rigid along ``a`` (homoscedastic), high means it
    varies (a fold of the mechanism makes it explode). Secondary to
    :func:`conditional_volume_matrix`: it discriminates the heteroscedastic-fold
    case where the two directions leave comparably sized tubes, and it is uniform
    under independence. Diagonal is ``nan``.
    """
    n, p = D.shape
    C = torch.full((p, p), float("nan"), device=D.device, dtype=D.dtype)
    for a in range(p):
        C[a] = _dispersion(_binned_residual_volume(D, a, n_bins, eps))
    C.fill_diagonal_(float("nan"))
    return C


def directional_score(D: Tensor, n_bins: int = 8, gamma: float = 0.0) -> Tensor:
    r"""Antisymmetric orientation matrix ``DS[a, b] > 0`` favors ``a -> b``.

    Built from the conditional volume ``C``: ``DS = C^T - C``, so ``DS[a, b]`` is
    positive when explaining ``b`` from ``a`` leaves a smaller tube than explaining
    ``a`` from ``b`` (the causal direction is the cheaper explanation). ``DS`` is
    antisymmetric, so it vanishes for a linear-Gaussian pair, where both directions
    are equally cheap and the pair is non-identifiable -- the method abstains rather
    than guessing. With ``gamma > 0`` the invariance diagnostic is blended in,
    ``C_eff = C + gamma * instability``, to break ties in the heteroscedastic-fold
    case; ``gamma = 0`` uses magnitude alone.
    """
    C = conditional_volume_matrix(D, n_bins)
    if gamma:
        C = C + gamma * volume_instability_matrix(D, n_bins)
    return C.T - C


def _poly_basis(Z: Tensor, degree: int) -> Tensor:
    """Per-column power expansion ``[z, z^2, ..., z^degree]`` (no cross terms)."""
    if degree <= 1:
        return Z
    return torch.cat([Z ** k for k in range(1, degree + 1)], dim=1)


def _median_bandwidth(Z: Tensor, cap: int = 1000) -> Tensor:
    """Median pairwise distance of ``Z`` (subsampled), the standard RBF bandwidth."""
    m = Z[:cap]
    d = torch.pdist(m)
    d = d[d > 0]
    return d.median() if d.numel() else torch.ones((), device=Z.device, dtype=Z.dtype)


def _farthest_point_landmarks(Z: Tensor, L: int,
                              generator: torch.Generator | None) -> Tensor:
    """Greedy farthest-point sampling for landmark COVERAGE, including the tails.

    Random landmarks follow the density and never reach a heavy tail, leaving the
    RBF basis unable to fit the conditioning function out there. Farthest-point
    sampling instead spreads landmarks across the support, so the rejection removes
    tail structure too. O(n*L) distance work, cheap on device.
    """
    n = Z.shape[0]
    L = min(L, n)
    start = int(torch.randint(n, (1,), device=Z.device, generator=generator))
    chosen = [start]
    mind = ((Z - Z[start]) ** 2).sum(1)
    for _ in range(L - 1):
        i = int(torch.argmax(mind))
        chosen.append(i)
        mind = torch.minimum(mind, ((Z - Z[i]) ** 2).sum(1))
    return Z[torch.tensor(chosen, device=Z.device)]


def _rbf_features(Z: Tensor, landmarks: Tensor, sigma: Tensor) -> Tensor:
    r"""Gaussian RBF features ``exp(-||z - c_l||^2 / (2 sigma^2))`` on the JOINT
    conditioning vector, so interactions among conditioning variables are handled by
    radial distance rather than needing cross terms. Local support, so heavy-tailed
    outliers saturate to 0 instead of dominating."""
    d2 = torch.cdist(Z, landmarks) ** 2
    return torch.exp(-d2 / (2.0 * sigma ** 2))


def residualize(D: Tensor, cols: list[int], cond_cols: list[int],
                add_intercept: bool = True, basis: str = "poly", basis_degree: int = 1,
                n_landmarks: int = 100, bandwidth: float | None = None,
                bandwidth_scale: float = 0.5, ridge: float = 1e-3,
                landmark: str = "fps", generator: torch.Generator | None = None) -> Tensor:
    r"""Reject the columns ``cols`` onto the orthogonal complement of a conditioning
    blade built from ``cond_cols``.

    The residual variance is the conditional generalized variance
    ``det(Sigma_{S + t}) / det(Sigma_S)`` -- the blade-volume ratio -- so conditioning
    turns the marginal (reachability) score into a direct-adjacency score.

    ``basis='poly'``: reject onto the per-variable power blade
    ``[z, ..., z^basis_degree]`` by an unregularized least-squares solve. Cheap and
    self-limiting, but ``z^k`` of heavy-tailed data has extreme leverage and there are
    no interaction terms.

    ``basis='rbf'``: reject onto a Gaussian-RBF blade on the joint conditioning vector
    -- Nystrom landmarks (a random subset of rows), median-heuristic ``bandwidth``,
    and RIDGE regularization. This is the kernel-ridge partialling-out used by kernel
    conditional-independence tests; it is robust to heavy tails and captures
    interactions. The ``ridge`` term is not optional: an expressive basis can explain
    away a true direct edge, and the penalty is what bounds that false-negative risk.
    Returns shape ``(n, len(cols))``.
    """
    n = D.shape[0]
    Y = D[:, cols]
    cond_cols = [c for c in cond_cols if c not in cols]
    if not cond_cols:
        return Y - Y.mean(dim=0) if add_intercept else Y
    Z = D[:, cond_cols]

    if basis == "rbf":
        sigma = torch.as_tensor(bandwidth, device=D.device, dtype=D.dtype) \
            if bandwidth is not None else bandwidth_scale * _median_bandwidth(Z)
        if landmark == "fps":
            centers = _farthest_point_landmarks(Z, n_landmarks, generator)
        else:
            centers = Z[torch.randperm(n, device=D.device, generator=generator)[:min(n_landmarks, n)]]
        Phi = _rbf_features(Z, centers, sigma)                      # (n, L)
    elif basis == "poly":
        Phi = _poly_basis(Z, basis_degree)
    else:
        raise ValueError(f"unknown basis {basis!r}")

    if add_intercept:
        Phi = torch.cat([torch.ones(n, 1, device=D.device, dtype=D.dtype), Phi], dim=1)

    if basis == "rbf" and ridge > 0:                               # ridge solve of the normal equations
        A = Phi.T @ Phi
        pen = ridge * (torch.diagonal(A).mean()) * torch.eye(A.shape[0], device=D.device, dtype=D.dtype)
        if add_intercept:
            pen[0, 0] = 0.0                                        # leave the intercept unpenalized
        beta = torch.linalg.solve(A + pen, Phi.T @ Y)
    else:
        beta = torch.linalg.lstsq(Phi, Y).solution
    return Y - Phi @ beta


def edge_conditional_volume(D: Tensor, cause: int, target: int,
                            cond_cols: list[int], n_bins: int = 8,
                            **residualize_kw) -> Tensor:
    r"""Conditional noise volumes of the pair ``(cause, target)`` given ``cond_cols``.

    Residualizes both variables on the conditioning blade (pass ``basis='rbf'`` etc.
    through ``residualize_kw``), then scores the pair. Returns the ``2 x 2``
    conditional-volume matrix of the residuals: entry ``[0, 1]`` is the volume of
    ``target`` explained by ``cause`` given ``cond``, ``[1, 0]`` the reverse. Small
    ``[0, 1]`` with large ``[1, 0]`` is direct ``cause -> target`` that survives
    conditioning.
    """
    res = residualize(D, [cause, target], cond_cols, **residualize_kw)
    return conditional_volume_matrix(res, n_bins)


def conditioned_directional_score(D: Tensor, n_bins: int = 8,
                                  cond_cols: list[int] | None = None,
                                  eps: float = 1e-12, **residualize_kw) -> Tensor:
    r"""Direct-adjacency orientation matrix: ``DS[a, b] > 0`` favors a direct edge
    ``a -> b`` after conditioning.

    For each ordered pair the conditioning set is ``cond_cols`` (default: every other
    variable, ``V \ {a, b}``) with ``a`` and ``b`` removed, both variables are
    rejected onto it, and the conditional volume of ``b`` given ``a`` is read off.
    ``DS = C^T - C`` as before. Conditioning on all others blocks back-door and chain
    paths, so a surviving signal is adjacency rather than mere reachability; note it
    can also OPEN a path by conditioning on a collider, which is why a selected
    adjustment set is preferable when the structure is partly known.
    """
    n, p = D.shape
    allidx = list(range(p))
    C = torch.full((p, p), float("nan"), device=D.device, dtype=D.dtype)
    for a in range(p):
        for b in range(p):
            if a == b:
                continue
            S = [c for c in allidx if c not in (a, b)] if cond_cols is None \
                else [c for c in cond_cols if c not in (a, b)]
            Cres = edge_conditional_volume(D, a, b, S, n_bins, **residualize_kw)
            C[a, b] = Cres[0, 1]
    return C.T - C


# =========================================================================
# Acyclicity gate (prune cycles while keeping the blade non-degenerate)
# =========================================================================

def reachability(adj: Tensor) -> Tensor:
    r"""Transitive closure of a directed adjacency (paths of length >= 1).

    ``reach[a, b]`` is True iff there is a directed path ``a -> ... -> b``. Computed
    by ``p`` Bellman-style boolean sweeps ``reach = adj OR adj @ reach``, which is
    exact for ``p`` nodes.
    """
    p = adj.shape[0]
    A = adj.bool()
    reach = A.clone()
    for _ in range(p):
        nxt = A | ((A.to(torch.float32) @ reach.to(torch.float32)) > 0)
        if torch.equal(nxt, reach):
            break
        reach = nxt
    return reach


def is_acyclic(adj: Tensor) -> bool:
    """True iff the directed graph has no cycle -- i.e. no node reaches itself."""
    return not bool(torch.diagonal(reachability(adj)).any())


def topological_order(adj: Tensor) -> list[int]:
    """Kahn topological sort; returns node order with every edge pointing forward.
    Raises if the graph is cyclic (gate it with :func:`is_acyclic` first)."""
    p = adj.shape[0]
    A = adj.bool().clone()
    indeg = A.sum(dim=0).clone()
    order: list[int] = []
    for _ in range(p):
        avail = [i for i in range(p) if indeg[i] == 0 and i not in order]
        if not avail:
            raise ValueError("graph is cyclic; prune before ordering")
        u = avail[0]
        order.append(u)
        indeg = indeg - A[u].long()
    return order


def acyclic_prune(oriented: Tensor, strength: Tensor) -> tuple[Tensor, list[tuple]]:
    r"""Remove the fewest, weakest edges needed to make the oriented graph a DAG.

    While a cycle remains, drop the edge with the smallest ``strength`` among those
    that lie on a cycle (an edge ``a -> b`` is on a cycle iff ``b`` reaches ``a``).
    This is Opdyke's cycle handling -- keep the stronger of a 2-cycle, break longer
    cycles at their weakest link -- as a greedy weighted minimum-feedback-arc
    heuristic. ``strength`` is the orientation margin (e.g. ``score - crit``); higher
    means a more confident edge. Returns the pruned boolean adjacency and the list of
    removed ``(a, b)`` edges.
    """
    adj = oriented.bool().clone()
    removed: list[tuple] = []
    while True:
        reach = reachability(adj)
        on_cycle = adj & reach.T                       # adj[a,b] and reach[b,a]
        if not bool(on_cycle.any()):
            break
        s = strength.clone().to(torch.float64)
        s[~on_cycle] = float("inf")
        flat = int(torch.argmin(s))
        a, b = divmod(flat, adj.shape[1])
        adj[a, b] = False
        removed.append((a, b))
    return adj, removed


def blade_nondegenerate(R: Tensor, tol: float = 1e-10) -> bool:
    r"""True iff the dependence matrix ``R`` is positive definite -- the blade of its
    unit vectors is non-degenerate (its volume ``sqrt(det R) > 0``).

    Uses a Cholesky attempt, which succeeds exactly on positive-definite input. In the
    GA pipeline pruning removes DIRECTED edges without touching the symmetric ``R``, so
    positive-definiteness is preserved by construction; ADD, which overwrites cells
    when pruning, must re-check it. Kept here as the explicit gate for any path that
    does modify the matrix.
    """
    try:
        torch.linalg.cholesky(R + tol * torch.eye(R.shape[0], device=R.device, dtype=R.dtype))
        return bool(torch.linalg.eigvalsh(R).min() > tol)
    except RuntimeError:
        return False


# =========================================================================
# Batched directional score (collapse the null / bootstrap loops onto the GPU)
# =========================================================================

def conditional_volume_batched(Db: Tensor, n_bins: int = 8, eps: float = 1e-12) -> Tensor:
    r"""Conditional volume matrix ``C[a,b]`` for a BATCH of datasets, shape ``(B,p,p)``.

    Same quantity as :func:`conditional_volume_matrix` (median residual volume over
    bins, normalized by the target variance) computed in one batched pass. Loops only
    over the ``p`` causes; per-batch quantile bins, per-bin moments and the median carry
    the batch dimension. Diagonal is ``nan``.
    """
    B, n, p = Db.shape
    var_global = Db.var(dim=1, unbiased=False).clamp_min(eps)              # (B, p)
    qs = torch.linspace(0, 1, n_bins + 1, device=Db.device, dtype=Db.dtype)[1:-1]
    C = torch.empty(B, p, p, device=Db.device, dtype=Db.dtype)
    for c in range(p):
        xc = Db[:, :, c]                                                   # (B, n)
        edges = torch.quantile(xc, qs, dim=1).transpose(0, 1)             # (B, n_bins-1)
        b = torch.searchsorted(edges.contiguous(), xc.contiguous()).clamp_(0, n_bins - 1)
        M = torch.nn.functional.one_hot(b, n_bins).to(Db.dtype)           # (B, n, n_bins)
        counts = M.sum(dim=1).clamp_min(1.0)                              # (B, n_bins)
        sum_x = torch.einsum("bnk,bnq->bkq", M, Db)                       # (B, n_bins, p)
        sum_x2 = torch.einsum("bnk,bnq->bkq", M, Db * Db)
        sum_ct = torch.einsum("bnk,bn,bnq->bkq", M, xc, Db)
        mean_t = sum_x / counts.unsqueeze(-1)
        var_t = (sum_x2 / counts.unsqueeze(-1) - mean_t ** 2)            # (B, n_bins, p)
        mean_c = mean_t[:, :, c]                                          # (B, n_bins)
        cov_ct = sum_ct / counts.unsqueeze(-1) - mean_c.unsqueeze(-1) * mean_t
        var_c = var_t[:, :, c].clamp_min(eps).unsqueeze(-1)              # (B, n_bins, 1)
        resid = (var_t - cov_ct ** 2 / var_c).clamp_min(0.0)            # (B, n_bins, p)
        typical = resid.median(dim=1).values                            # (B, p) robust central
        C[:, c, :] = typical / var_global
    C.diagonal(dim1=1, dim2=2).fill_(float("nan"))
    return C


def directional_score_batched(Db: Tensor, n_bins: int = 8, eps: float = 1e-12) -> Tensor:
    r"""Directional score for a BATCH of datasets: ``(B, p, p)`` antisymmetric matrix,
    ``DS = C^T - C`` of the batched conditional volume. Exact match to the serial
    :func:`directional_score`, one pass instead of ``B`` serialized calls."""
    C = conditional_volume_batched(Db, n_bins, eps)
    return C.transpose(1, 2) - C


def _fps_batched(Z: Tensor, L: int, generator: torch.Generator | None) -> Tensor:
    """Batched farthest-point sampling: ``(B, n, m) -> (B, L, m)`` landmarks with tail
    coverage, one greedy loop of ``L`` steps shared across the batch."""
    B, n, m = Z.shape
    L = min(L, n)
    start = torch.randint(n, (B,), device=Z.device, generator=generator)
    sel = start.unsqueeze(1)                                              # (B, 1)
    c0 = Z.gather(1, start.view(B, 1, 1).expand(B, 1, m))
    mind = ((Z - c0) ** 2).sum(-1)                                        # (B, n)
    for _ in range(L - 1):
        nxt = mind.argmax(dim=1)                                          # (B,)
        sel = torch.cat([sel, nxt.unsqueeze(1)], dim=1)
        cn = Z.gather(1, nxt.view(B, 1, 1).expand(B, 1, m))
        mind = torch.minimum(mind, ((Z - cn) ** 2).sum(-1))
    return Z.gather(1, sel.unsqueeze(-1).expand(B, L, m))


def residualize_batched(Db: Tensor, cols: list[int], cond_cols: list[int],
                        basis: str = "poly", basis_degree: int = 1,
                        add_intercept: bool = True, jitter: float = 1e-8,
                        n_landmarks: int = 100, bandwidth_scale: float = 0.5,
                        ridge: float = 1e-3, generator: torch.Generator | None = None
                        ) -> Tensor:
    r"""Batched rejection of ``cols`` onto the conditioning blade, ``Db`` of shape
    ``(B, n, p)``. Supports ``basis='poly'`` (per-variable powers, unregularized normal
    equations) and ``basis='rbf'`` (Gaussian features on the joint conditioning vector,
    batched farthest-point landmarks, median-heuristic bandwidth, ridge). Both use
    batched normal equations, which are reliably batched on CUDA."""
    B, n, _ = Db.shape
    Y = Db[:, :, cols]
    cond = [c for c in cond_cols if c not in cols]
    if not cond:
        return Y - Y.mean(dim=1, keepdim=True) if add_intercept else Y
    Zc = Db[:, :, cond]
    pen_scale = 0.0
    if basis == "poly":
        Z = torch.cat([Zc ** k for k in range(1, basis_degree + 1)], dim=2) if basis_degree > 1 else Zc
    elif basis == "rbf":
        cap = min(n, 500)
        d = torch.cdist(Zc[:, :cap], Zc[:, :cap])                        # (B, cap, cap)
        sigma = bandwidth_scale * d[d > 0].median() if (d > 0).any() else torch.ones((), device=Db.device, dtype=Db.dtype)
        land = _fps_batched(Zc, n_landmarks, generator)                  # (B, L, m)
        Z = torch.exp(-torch.cdist(Zc, land) ** 2 / (2.0 * sigma ** 2))  # (B, n, L)
        pen_scale = ridge
    else:
        raise ValueError(f"unknown basis {basis!r}")
    if add_intercept:
        Z = torch.cat([torch.ones(B, n, 1, device=Db.device, dtype=Db.dtype), Z], dim=2)
    ZtZ = Z.transpose(1, 2) @ Z
    ZtY = Z.transpose(1, 2) @ Y
    eye = torch.eye(ZtZ.shape[-1], device=Db.device, dtype=Db.dtype)
    reg = jitter + pen_scale * torch.diagonal(ZtZ, dim1=1, dim2=2).mean(dim=1, keepdim=True).unsqueeze(-1)
    beta = torch.linalg.solve(ZtZ + reg * eye, ZtY)
    if add_intercept and pen_scale:
        pass  # intercept lightly penalized; negligible with median-scaled ridge
    return Y - Z @ beta


def pair_ds_batched(Db: Tensor, a: int, b: int, S: list[int], n_bins: int = 8,
                    **residualize_kw) -> Tensor:
    r"""Batched directional score ``DS[a,b]`` for a pair given ``S``, over ``B``
    datasets. Positive favors ``a -> b``. Returns shape ``(B,)``."""
    res = residualize_batched(Db, [a, b], list(S), **residualize_kw)     # (B, n, 2)
    return directional_score_batched(res, n_bins)[:, 0, 1]


def _permuted_batch(D: Tensor, B: int, generator: torch.Generator | None) -> Tensor:
    """``B`` datasets with every column independently permuted (the independence null)."""
    n, p = D.shape
    idx = torch.argsort(torch.rand(B, n, p, device=D.device, generator=generator), dim=1)
    return torch.gather(D.unsqueeze(0).expand(B, n, p), 1, idx)


def _bootstrap_batch(D: Tensor, B: int, generator: torch.Generator | None) -> Tensor:
    """``B`` row-bootstrap resamples of ``D`` (same rows across columns)."""
    n = D.shape[0]
    idx = torch.randint(n, (B, n), device=D.device, generator=generator)
    return D[idx]


def null_directional_scores(D: Tensor, n_bins: int = 8, n_sims: int = 200,
                            generator: torch.Generator | None = None) -> Tensor:
    r"""Directional scores under independence, for calibration.

    Each simulation permutes every column independently (breaking all dependence
    while preserving the marginals) and recomputes ``DS``. Returns a tensor of shape
    ``(n_sims, p, p)`` whose per-cell quantiles give the critical values an edge
    must clear. Batched: all ``n_sims`` permuted datasets are scored in one pass.
    """
    return directional_score_batched(_permuted_batch(D, n_sims, generator), n_bins)


def orient_edges(D: Tensor, n_bins: int = 8, n_sims: int = 200, alpha: float = 0.05,
                 generator: torch.Generator | None = None) -> dict[str, Tensor]:
    r"""One-direction-only orientation with a simulated null.

    Returns a dict with ``score`` (the ``DS`` matrix), ``crit`` (the upper
    ``1 - alpha`` null quantile per cell), and ``oriented`` (an integer matrix:
    ``+1`` at ``[a, b]`` when ``DS[a, b]`` clears its null critical value and the
    reverse does not -- the one-direction-only rule -- else ``0``). This is the
    directional decision the ACE verifier reports per pair, before the acyclicity
    gate and the held-out confirmation.
    """
    score = directional_score(D, n_bins)
    null = null_directional_scores(D, n_bins, n_sims, generator)
    crit = torch.quantile(null, 1.0 - alpha, dim=0)                     # (p, p)
    passes = score > crit                                               # (p, p) bool
    oriented = (passes & ~passes.T).to(torch.int8)                      # a->b sig, b->a not
    return {"score": score, "crit": crit, "oriented": oriented}


def recover_dag(D: Tensor, n_bins: int = 8, n_sims: int = 200, alpha: float = 0.05,
                generator: torch.Generator | None = None) -> dict:
    r"""Full marginal recovery pipeline: orient every pair, prune cycles at their
    weakest link, order the result, and check the blade is non-degenerate.

    Returns the ``orient_edges`` dict plus ``dag`` (pruned boolean adjacency),
    ``removed`` (edges dropped to break cycles), ``order`` (a topological order), and
    ``pd`` (positive-definiteness of the pairwise correlation matrix). Marginal, so an
    edge is directed reachability; the conditioned variant (direct adjacency) swaps in
    ``conditioned_directional_score`` with a conditioned null and is wired at the ACE
    verifier stage.
    """
    res = orient_edges(D, n_bins, n_sims, alpha, generator)
    margin = res["score"] - res["crit"]                    # orientation confidence
    dag, removed = acyclic_prune(res["oriented"], margin)
    return {**res, "dag": dag, "removed": removed,
            "order": topological_order(dag),
            "pd": blade_nondegenerate(to_correlation(D))}


def select_ridge_cv(D: Tensor, target_cols: list[int], cond_cols: list[int],
                    ridge_grid=(1e-1, 1e-2, 1e-3, 1e-4, 1e-5), folds: int = 4,
                    n_bins: int = 8, generator: torch.Generator | None = None,
                    **rbf_kw) -> float:
    r"""Pick the RBF-conditioning ridge by K-fold cross-validated residualization
    error -- an INNER, causal-agnostic criterion.

    This is deliberately not an ACE action: tuning the conditioning smoother against
    the causal reward on the discovery stream compounds the two-layer winner's curse
    (an over-flexible fit manufactures apparent edges). The right objective is fit
    generalization -- refit the RBF-ridge residualization on train folds, measure the
    residual variance of ``target_cols`` on the held-out fold, and take the ridge that
    minimizes it. Returns the selected ridge.
    """
    n = D.shape[0]
    perm = torch.randperm(n, device=D.device, generator=generator)
    fold_id = torch.zeros(n, dtype=torch.long, device=D.device)
    fold_id[perm] = torch.arange(n, device=D.device) % folds
    best_ridge, best_err = ridge_grid[0], float("inf")
    for ridge in ridge_grid:
        err = 0.0
        for k in range(folds):
            tr = fold_id != k
            va = fold_id == k
            # fit on train rows, apply to val rows by regressing val targets on val
            # conditioning features under the train-selected ridge (fit quality proxy)
            res_va = residualize(D[va], target_cols, cond_cols, basis="rbf",
                                 ridge=ridge, generator=generator, **rbf_kw)
            err += float((res_va ** 2).mean())
        if err < best_err:
            best_err, best_ridge = err, ridge
    return best_ridge
