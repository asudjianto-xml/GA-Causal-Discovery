# GA-Causal-Discovery

Causal discovery using geometric algebra. Causal **direction** is read from the
*antisymmetric grade* of a conditional-volume affinity, and **conditioning** is a
radial-basis (blade) rejection. The method targets nonlinear, heavy-tailed data and
separates a direct causal edge from a confounded association.

Reference: Sudjianto & Setiawan, *Causal Discovery using Geometric Algebra*,
SSRN 7291638 — https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7291638

## Install

```bash
pip install git+https://github.com/asudjianto-xml/GA-Causal-Discovery
# with bivariate baselines and the finance reproduction:
pip install "ga-causal-discovery[all] @ git+https://github.com/asudjianto-xml/GA-Causal-Discovery"
```

Core depends only on `torch` and `numpy`; a CUDA GPU is used automatically if present.

## Quickstart

```python
import numpy as np, torch
from gacd import pc_hybrid_discover, our_direction, get_device

# bivariate direction (+1 means x -> y)
rng = np.random.default_rng(0)
x = rng.standard_normal(500)
y = x**3 + 0.3*rng.standard_normal(500)      # x -> y
print(our_direction(x, y))                    # 1

# full graph
dev = get_device()
D = torch.tensor(np.stack([x, y, x+y], 1), device=dev, dtype=torch.float64)
g = torch.Generator(device=dev); g.manual_seed(0)
out = pc_hybrid_discover(D, max_cond=2, n_bins=10, n_sims=40, alpha=0.1,
                         basis="rbf", n_landmarks=64, generator=g)
print(out["dag"])                             # directed 0/1 adjacency
```

## Reproduce the results

```bash
pip install -e ".[all]"
pytest -q                                     # smoke tests

python reproduce/synthetic_demo.py            # nonlinear DAG recovery (SHD)

# Sector-rotation case study (Journal of Financial Data Science paper).
# Downloads SPDR sector ETFs via yfinance; writes result JSONs into reproduce/.
python reproduce/finance_sector.py            # conditioning ladder + controls
python reproduce/finance_market.py            # market-factor causal role
python reproduce/finance_regime.py            # wedge-volume regime split
python reproduce/figures.py                   # exhibits -> reproduce/figs/
```

The finance scripts cache prices in `reproduce/finance_sector_data.csv`, so re-runs are
offline. Results are written as `reproduce/finance_*_result.json`.

## Method, in one paragraph

For mean-centered vectors the geometric product splits into a symmetric inner part
(correlation, `cos θ`) and an antisymmetric outer part (a bivector, oriented area). The
lagged or conditional second moment splits the same way: the symmetric grade is
co-movement, the antisymmetric grade is direction. Conditioning on a set `S` is a
radial-basis rejection onto the blade of `S`; the residual variance is a ratio of blade
volumes (a Schur complement). The directional score is the antisymmetric grade of the
conditional predictive-improvement affinity, and an edge is oriented when the score clears
a permutation null. The companion paper proves orientation is identifiable exactly when a
residual-independence grade is nonzero.

## Package layout

```
gacd/
  ga_torch.py    GA primitives, directional score, RBF conditioning, acyclicity (GPU)
  pc_hybrid.py   hybrid: CI skeleton + collider/Meek + functional orientation
  nulls.py       permutation-null critical values for the directional score
  bivariate.py   bivariate direction rules (ours, ANM, LOCI, IGCI)
reproduce/       synthetic demo and the sector-rotation case study + figures
tests/           smoke tests
```

## Citation

```bibtex
@techreport{sudjianto2026gacd,
  title  = {Causal Discovery using Geometric Algebra},
  author = {Sudjianto, Agus and Setiawan, Sandi},
  year   = {2026},
  type   = {SSRN working paper},
  number = {7291638}
}
```
