"""Bivariate cause-effect direction methods and the Tuebingen benchmark.

Baselines: ANM with an HSIC residual-independence test (Hoyer et al. 2009), a
location-scale variant in the spirit of LOCI (Immer et al. 2023), and IGCI
(Janzing et al. 2012). Our method uses the sign of the marginal conditional-volume
directional score. Ground truth and pair weights follow the Tuebingen protocol
(Mooij et al. 2016)."""
from __future__ import annotations
import warnings
import numpy as np
warnings.filterwarnings("ignore")
from sklearn.ensemble import GradientBoostingRegressor


def _median_bw(x):
    d = np.abs(x[:, None] - x[None, :])
    m = np.median(d[d > 0]) if (d > 0).any() else 1.0
    return m + 1e-9


def hsic(x, y, cap=400):
    """Biased HSIC with Gaussian kernels and the median heuristic (lower = more
    independent). Subsampled to ``cap`` points for speed."""
    x = np.asarray(x, float).ravel(); y = np.asarray(y, float).ravel()
    n = len(x)
    if n > cap:
        idx = np.random.default_rng(0).choice(n, cap, replace=False); x, y = x[idx], y[idx]
    n = len(x)
    sx, sy = _median_bw(x), _median_bw(y)
    K = np.exp(-(x[:, None] - x[None, :]) ** 2 / (2 * sx ** 2))
    L = np.exp(-(y[:, None] - y[None, :]) ** 2 / (2 * sy ** 2))
    H = np.eye(n) - 1.0 / n
    return float(np.trace(K @ H @ L @ H) / (n - 1) ** 2)


def _fit_resid(x, y):
    """Residual of y on x under a gradient-boosted regression."""
    m = GradientBoostingRegressor(n_estimators=100, max_depth=3, subsample=0.8,
                                  random_state=0)
    m.fit(x.reshape(-1, 1), y)
    return y - m.predict(x.reshape(-1, 1))


def anm_direction(x, y):
    """+1 for x->y, -1 for y->x: the direction whose residual is more independent of the
    cause (Hoyer et al. 2009)."""
    r_yx = _fit_resid(x, y); r_xy = _fit_resid(y, x)
    return 1 if hsic(r_yx, x) < hsic(r_xy, y) else -1


def loci_direction(x, y):
    """Location-scale (LOCI-style): fit mean and log-variance of the effect given the
    cause, standardize the residual, and pick the direction with the more
    cause-independent standardized residual."""
    def std_resid(x, y):
        m = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
        m.fit(x.reshape(-1, 1), y); mu = m.predict(x.reshape(-1, 1))
        r = y - mu
        s = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=0)
        s.fit(x.reshape(-1, 1), np.log(r ** 2 + 1e-6)); sig = np.exp(0.5 * s.predict(x.reshape(-1, 1)))
        return r / (sig + 1e-6)
    z_yx = std_resid(x, y); z_xy = std_resid(y, x)
    return 1 if hsic(z_yx, x) < hsic(z_xy, y) else -1


def igci_direction(x, y):
    """Information-geometric causal inference, slope-based estimator (Janzing et al.
    2012): compare integrated log-slope in both directions on uniform-rank scores."""
    def rank_unif(v):
        r = np.argsort(np.argsort(v)); return (r + 0.5) / len(v)
    xu, yu = rank_unif(x), rank_unif(y)
    def C(a, b):
        o = np.argsort(a); a, b = a[o], b[o]
        da, db = np.diff(a), np.diff(b)
        mask = (da > 0) & (db > 0)
        return np.mean(np.log(db[mask] / da[mask])) if mask.any() else 0.0
    return 1 if (C(xu, yu) - C(yu, xu)) < 0 else -1


def our_direction(x, y, device=None, n_bins=10):
    import torch
    from .ga_torch import directional_score, get_device
    dev = device or get_device()
    D = torch.tensor(np.stack([x, y], 1), device=dev, dtype=torch.float64)
    return 1 if float(directional_score(D, n_bins)[0, 1]) > 0 else -1
