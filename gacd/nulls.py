"""Permutation-null critical values for the directional (lead-lag) score.

Extracted from the discovery pipeline so the hybrid needs only the geometric core, not the
agentic-campaign machinery. The score ``DS[a,b]`` is the antisymmetric conditional-volume
contrast; a pair orients ``a -> b`` when ``DS[a,b]`` exceeds the ``1 - alpha`` quantile of its
value under independent column permutations.
"""
from __future__ import annotations

import torch

from .ga_torch import edge_conditional_volume, _permuted_batch, pair_ds_batched

Tensor = torch.Tensor


def _pair_ds(D: Tensor, a: int, b: int, S: list[int], n_bins: int, **residualize_kw) -> float:
    """Directional score ``DS[a,b]`` for the pair given ``S``: positive favors ``a -> b``."""
    C = edge_conditional_volume(D, a, b, S, n_bins, **residualize_kw)   # 2x2
    return float(C[1, 0] - C[0, 1])                                     # vol(a|b) - vol(b|a)


def _batchable(residualize_kw) -> bool:
    """The batched null covers the poly/empty basis; RBF keeps its per-call landmark
    selection and falls back to the scalar loop."""
    return residualize_kw.get("basis", "poly") == "poly"


def pair_null_crit(D: Tensor, a: int, b: int, S: list[int], n_bins: int = 8,
                   n_sims: int = 100, alpha: float = 0.05,
                   generator: torch.Generator | None = None, **residualize_kw) -> float:
    """Upper ``1 - alpha`` quantile of ``DS[a,b]`` under independence (all relevant columns
    permuted independently) -- the critical value the edge must clear."""
    if _batchable(residualize_kw):
        Dp = _permuted_batch(D, n_sims, generator)                     # (n_sims, n, p)
        vals = pair_ds_batched(Dp, a, b, list(S), n_bins, **residualize_kw)
        return float(torch.quantile(vals, 1.0 - alpha))
    n = D.shape[0]
    cols = sorted({a, b, *S})
    vals = torch.empty(n_sims, device=D.device, dtype=D.dtype)
    for s in range(n_sims):
        Dp = D.clone()
        for c in cols:
            Dp[:, c] = D[torch.randperm(n, device=D.device, generator=generator), c]
        vals[s] = _pair_ds(Dp, a, b, S, n_bins, **residualize_kw)
    return float(torch.quantile(vals, 1.0 - alpha))
