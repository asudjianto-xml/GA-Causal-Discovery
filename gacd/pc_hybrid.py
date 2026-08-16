"""Hybrid constraint + functional causal discovery on the conditional-volume test.

The earlier skeleton search conflated two questions. Adjacency asks whether two
variables are conditionally DEPENDENT; orientation asks which direction the
dependence runs. Using the directional (asymmetric) score for adjacency removes true
edges that are symmetric once conditioned, and it never orients a collider. This
module separates the two:

  1. a conditional-independence test built on the conditional volume -- two variables
     are dependent given ``S`` iff, after rejecting both onto the blade of ``S``, one
     predicts the other (small residual volume in some direction);
  2. a PC skeleton from that test, recording separating sets;
  3. collider orientation from unshielded triples and Meek propagation -- the
     constraint-based half, which is what recovers a collider;
  4. functional orientation of the edges Meek leaves undirected, using the
     conditional-volume directional score -- the additive-noise half;
  5. an acyclicity finalization.

The conditional-independence test and its null are batched on the GPU.
"""
from __future__ import annotations

from itertools import combinations

import torch

from .ga_torch import (acyclic_prune, conditional_volume_batched, is_acyclic,
                       residualize_batched, _permuted_batch, _bootstrap_batch,
                       topological_order)

Tensor = torch.Tensor


# -- conditional-independence test -----------------------------------------

def _dep_batched(Db: Tensor, a: int, b: int, S: list[int], n_bins: int = 8,
                 **residualize_kw) -> Tensor:
    r"""Batched conditional dependence of ``(a,b)`` given ``S`` by predictive
    improvement: the fractional reduction in a target's residual variance from adding
    the other variable to the conditioning set,
    ``\max\{1-\Var(r_{b\mid S,a})/\Var(r_{b\mid S}),\ 1-\Var(r_{a\mid S,b})/\Var(r_{a\mid S})\}``.

    This detects a partial contribution -- a variable that explains only part of an
    effect alongside other parents -- where a raw predictability contrast has low
    power. High when adding one variable helps predict the other beyond ``S``; near
    zero under conditional independence.
    """
    S = list(S)
    rbS = residualize_batched(Db, [b], S, **residualize_kw)
    rbSa = residualize_batched(Db, [b], S + [a], **residualize_kw)
    raS = residualize_batched(Db, [a], S, **residualize_kw)
    raSb = residualize_batched(Db, [a], S + [b], **residualize_kw)
    red_b = 1.0 - rbSa.var(dim=1).squeeze(-1) / rbS.var(dim=1).clamp_min(1e-12).squeeze(-1)
    red_a = 1.0 - raSb.var(dim=1).squeeze(-1) / raS.var(dim=1).clamp_min(1e-12).squeeze(-1)
    return torch.maximum(red_a, red_b)


def ci_test(D: Tensor, a: int, b: int, S: list[int], n_bins: int = 8, n_sims: int = 100,
            alpha: float = 0.05, generator: torch.Generator | None = None,
            **residualize_kw) -> tuple[bool, float, float]:
    r"""Conditional-independence test on the conditional volume.

    Returns ``(independent, dep, crit)``: the pair is judged conditionally independent
    given ``S`` when the observed dependence ``dep`` does not exceed the ``1 - alpha``
    quantile of its permutation null. Batched over the null permutations.
    """
    dep = float(_dep_batched(D.unsqueeze(0), a, b, S, n_bins, **residualize_kw)[0])
    null = _dep_batched(_permuted_batch(D, n_sims, generator), a, b, S, n_bins, **residualize_kw)
    crit = float(torch.quantile(null, 1.0 - alpha))
    return dep <= crit, dep, crit


# -- PC skeleton -----------------------------------------------------------

def pc_skeleton(D: Tensor, max_cond: int = 2, n_bins: int = 8, n_sims: int = 100,
                alpha: float = 0.05, correction: str = "none",
                generator: torch.Generator | None = None,
                **residualize_kw) -> tuple[Tensor, dict]:
    r"""PC skeleton from the conditional-volume CI test.

    Start fully connected; for increasing conditioning size ``k`` and each adjacent
    pair, test independence conditioning on ``k``-subsets of the pair's OTHER
    neighbours (the PC restriction). Remove an edge at the first separating set and
    record it. Returns the undirected adjacency and the separating sets.

    ``correction`` controls multiplicity across the ``O(p^2)`` adjacency tests: with
    ``'bonferroni'`` the per-test level is ``alpha / \binom{p}{2}``, controlling the
    family-wise error over the skeleton; ``'none'`` uses the raw ``alpha``.
    """
    p = D.shape[1]
    m = p * (p - 1) // 2
    alpha_eff = alpha / m if correction == "bonferroni" else alpha
    adj = ~torch.eye(p, dtype=torch.bool, device=D.device)
    sepset: dict = {}
    for k in range(0, max_cond + 1):
        for a, b in list(combinations(range(p), 2)):
            if not adj[a, b]:
                continue
            nbrs = [c for c in range(p) if c != a and c != b and (adj[a, c] or adj[b, c])]
            if len(nbrs) < k:
                continue
            for S in combinations(nbrs, k):
                indep, _, _ = ci_test(D, a, b, list(S), n_bins, n_sims, alpha_eff, generator,
                                      **residualize_kw)
                if indep:
                    adj[a, b] = adj[b, a] = False
                    sepset[frozenset((a, b))] = set(S)
                    break
    return adj, sepset


# -- orientation: colliders + Meek -----------------------------------------

def orient_vstructures(adj: Tensor, sepset: dict) -> Tensor:
    r"""Orient unshielded colliders. For every triple ``a - c - b`` with ``a, b`` not
    adjacent, if ``c`` is not in ``sepset(a, b)`` then ``a -> c <- b``. Returns a PDAG
    as an int matrix (``pdag[i,j]=1`` means ``i -> j``; an undirected edge is both)."""
    p = adj.shape[0]
    pdag = adj.to(torch.int8).clone()
    for c in range(p):
        nb = [x for x in range(p) if adj[x, c]]
        for a, b in combinations(nb, 2):
            if not adj[a, b] and c not in sepset.get(frozenset((a, b)), set()):
                if pdag[c, a]:
                    pdag[c, a] = 0          # a -> c
                if pdag[c, b]:
                    pdag[c, b] = 0          # b -> c
    return pdag


def _is_dir(pdag, i, j):
    return pdag[i, j] == 1 and pdag[j, i] == 0


def _is_undir(pdag, i, j):
    return pdag[i, j] == 1 and pdag[j, i] == 1


def meek_rules(pdag: Tensor) -> Tensor:
    r"""Apply Meek's rules R1--R3 until no orientation changes, propagating the
    collider orientations without creating a new collider or a cycle."""
    p = pdag.shape[0]
    changed = True
    while changed:
        changed = False
        for i in range(p):
            for j in range(p):
                if not _is_undir(pdag, i, j):
                    continue
                # R1: k -> i - j  and k,j nonadjacent  =>  i -> j
                for k in range(p):
                    if _is_dir(pdag, k, i) and pdag[k, j] == 0 and pdag[j, k] == 0:
                        pdag[j, i] = 0; changed = True; break
                if not _is_undir(pdag, i, j):
                    continue
                # R2: i -> k -> j  =>  i -> j
                for k in range(p):
                    if _is_dir(pdag, i, k) and _is_dir(pdag, k, j):
                        pdag[j, i] = 0; changed = True; break
                if not _is_undir(pdag, i, j):
                    continue
                # R3: i - k -> j, i - l -> j, k,l nonadjacent  =>  i -> j
                cand = [k for k in range(p) if _is_undir(pdag, i, k) and _is_dir(pdag, k, j)]
                done = False
                for k, l in combinations(cand, 2):
                    if pdag[k, l] == 0 and pdag[l, k] == 0:
                        pdag[j, i] = 0; changed = True; done = True; break
                if done:
                    continue
    return pdag


# -- functional orientation of the remainder -------------------------------

def functional_orient(D: Tensor, pdag: Tensor, n_bins: int = 8, n_sims: int = 100,
                      alpha: float = 0.05, generator: torch.Generator | None = None,
                      **residualize_kw) -> Tensor:
    r"""Orient the still-undirected edges by the conditional-volume directional score
    (the additive-noise half). For each undirected ``i - j`` test both directions
    against the permutation null and orient toward the significant one; leave
    undirected if neither or both clear. Skips pairs already directed by Meek."""
    from .nulls import pair_null_crit          # local import to avoid a cycle
    from .ga_torch import pair_ds_batched
    p = pdag.shape[0]
    for i, j in combinations(range(p), 2):
        if not _is_undir(pdag, i, j):
            continue
        ds = float(pair_ds_batched(D.unsqueeze(0), i, j, [], n_bins, **residualize_kw)[0])
        crit = pair_null_crit(D, i, j, [], n_bins, n_sims, alpha, generator, **residualize_kw)
        if ds > crit:
            pdag[j, i] = 0                      # i -> j
        elif -ds > crit:
            pdag[i, j] = 0                      # j -> i
    return pdag


# -- end to end ------------------------------------------------------------

def pc_hybrid_discover(D: Tensor, max_cond: int = 2, n_bins: int = 8, n_sims: int = 100,
                       alpha: float = 0.05, correction: str = "none",
                       generator: torch.Generator | None = None,
                       **residualize_kw) -> dict:
    r"""Full hybrid pipeline: CI skeleton, collider + Meek orientation, functional
    orientation of the remainder, acyclicity. Returns the undirected ``skeleton``, the
    oriented ``pdag``, the acyclic directed ``dag`` and a topological ``order``."""
    adj, sep = pc_skeleton(D, max_cond, n_bins, n_sims, alpha, correction=correction,
                           generator=generator, **residualize_kw)
    pdag = orient_vstructures(adj, sep)
    pdag = meek_rules(pdag)
    pdag = functional_orient(D, pdag, n_bins, n_sims, alpha, generator, **residualize_kw)
    # finalize: strength = 1 for every remaining directed edge; break residual cycles
    directed = torch.zeros_like(pdag)
    for i in range(pdag.shape[0]):
        for j in range(pdag.shape[0]):
            if _is_dir(pdag, i, j):
                directed[i, j] = 1
    dag, _ = acyclic_prune(directed.bool(), directed.to(torch.float64))
    order = topological_order(dag) if is_acyclic(dag) else list(range(D.shape[1]))
    return {"skeleton": adj, "pdag": pdag, "dag": dag, "sepset": sep, "order": order}
