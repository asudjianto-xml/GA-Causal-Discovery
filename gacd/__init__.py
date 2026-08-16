"""GA-Causal-Discovery: causal discovery using geometric algebra.

Causal direction is read from the antisymmetric grade of a conditional-volume affinity, with
conditioning done by a radial-basis (blade) rejection. The public API:

    from gacd import pc_hybrid_discover      # full hybrid discovery -> DAG
    from gacd import directional_score       # pairwise directional score matrix
    from gacd import residualize_batched     # RBF / polynomial conditioning
    from gacd import our_direction           # bivariate cause->effect (+1/-1)

Reference: Sudjianto and Setiawan, "Causal Discovery using Geometric Algebra"
(SSRN 7291638).
"""
from .ga_torch import (
    directional_score,
    conditional_volume_matrix,
    conditional_volume_batched,
    residualize_batched,
    edge_conditional_volume,
    is_acyclic,
    acyclic_prune,
    topological_order,
    get_device,
)
from .pc_hybrid import pc_hybrid_discover, ci_test, pc_skeleton
from .nulls import pair_null_crit
from .bivariate import our_direction, anm_direction, loci_direction, igci_direction

__version__ = "0.1.0"

__all__ = [
    "pc_hybrid_discover",
    "ci_test",
    "pc_skeleton",
    "directional_score",
    "conditional_volume_matrix",
    "conditional_volume_batched",
    "residualize_batched",
    "edge_conditional_volume",
    "pair_null_crit",
    "is_acyclic",
    "acyclic_prune",
    "topological_order",
    "get_device",
    "our_direction",
    "anm_direction",
    "loci_direction",
    "igci_direction",
]
