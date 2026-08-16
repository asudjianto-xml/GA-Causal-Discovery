"""Smoke tests: the package imports and the core paths run on a tiny problem."""
import numpy as np
import torch

from gacd import (pc_hybrid_discover, directional_score, residualize_batched,
                  our_direction, get_device)


def _cubic_pair(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    y = x ** 3 + 0.3 * rng.standard_normal(n)      # x -> y, nonlinear additive noise
    return x, y


def test_bivariate_direction():
    x, y = _cubic_pair()
    assert our_direction(x, y) == 1               # recovers x -> y


def test_directional_score_shape():
    dev = get_device()
    D = torch.tensor(np.random.default_rng(1).standard_normal((300, 3)), device=dev, dtype=torch.float64)
    S = directional_score(D, n_bins=8)
    assert S.shape == (3, 3)
    off = ~torch.eye(3, dtype=torch.bool, device=S.device)   # diagonal is NaN by design
    assert torch.allclose((S + S.T)[off], torch.zeros(6, device=S.device, dtype=S.dtype), atol=1e-6)


def test_hybrid_discover_runs():
    dev = get_device()
    rng = np.random.default_rng(2)
    x = rng.standard_normal(400)
    m = np.tanh(x) + 0.3 * rng.standard_normal(400)     # x -> m
    y = m ** 2 + 0.3 * rng.standard_normal(400)         # m -> y
    D = torch.tensor(np.stack([x, m, y], 1), device=dev, dtype=torch.float64)
    g = torch.Generator(device=dev); g.manual_seed(2)
    out = pc_hybrid_discover(D, max_cond=1, n_bins=8, n_sims=20, alpha=0.1,
                             basis="rbf", n_landmarks=32, generator=g)
    A = out["dag"].cpu().numpy()
    assert A.shape == (3, 3)
    assert (np.diag(A) == 0).all()


def test_residualize_reduces_variance():
    dev = get_device()
    rng = np.random.default_rng(3)
    z = rng.standard_normal(300)
    b = np.sin(z) + 0.1 * rng.standard_normal(300)
    D = torch.tensor(np.stack([z, b], 1), device=dev, dtype=torch.float64).unsqueeze(0)
    r = residualize_batched(D, [1], [0], basis="rbf", n_landmarks=32)
    assert float(r.var()) < float(D[:, :, 1].var())
