"""Minimal synthetic demonstration: the geometric hybrid recovers a nonlinear DAG.

Generates a random additive-noise SCM with nonlinear mechanisms and heavy-tailed (Student-t)
noise using the same generator as the benchmark in the paper, runs the GA hybrid, and reports
the structural Hamming distance (SHD) to the truth. Core package only; no external baselines.

    python reproduce/synthetic_demo.py
"""
from __future__ import annotations

import math

import numpy as np
import torch

from gacd import pc_hybrid_discover, get_device


def random_dag(p, edge_prob, rng):
    A = np.zeros((p, p), int)
    for i in range(p):
        for j in range(i + 1, p):
            if rng.random() < edge_prob:
                A[i, j] = 1
    return A


def _noise(kind, n, rng):
    if kind == "gaussian":
        e = rng.standard_normal(n)
    elif kind == "student_t":
        e = rng.standard_t(3, n)
    else:
        raise ValueError(kind)
    return e / (e.std() + 1e-12)


def _nl(z, rng):
    a, b, c = rng.uniform(0.6, 1.4), rng.uniform(1.0, 2.5), rng.uniform(0, 2 * math.pi)
    t = rng.integers(0, 3)
    if t == 0:
        return a * np.sin(b * z + c)
    if t == 1:
        return a * np.tanh(b * z)
    return a * (z ** 3 - 3 * z) / 3.0


def simulate(A, n, noise_kind, rng, snr=2.0):
    p = A.shape[0]
    X = np.zeros((n, p))
    for j in range(p):
        pa = np.where(A[:, j])[0]
        if len(pa) == 0:
            X[:, j] = _noise(noise_kind, n, rng)
            continue
        sig = np.zeros(n)
        for k in pa:
            z = (X[:, k] - X[:, k].mean()) / (X[:, k].std() + 1e-8)
            sig += _nl(z, rng)
        sig = sig / max(1, math.sqrt(len(pa)))
        e = _noise(noise_kind, n, rng)
        X[:, j] = sig + (sig.std() / snr) * e
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def shd(Ap, At):
    p = len(At); s = 0
    for i in range(p):
        for j in range(i + 1, p):
            if (Ap[i, j], Ap[j, i]) != (At[i, j], At[j, i]):
                s += 1
    return s


def main(p=10, n=500, noise="student_t", seed=0):
    rng = np.random.default_rng(seed)
    dev = get_device()
    g = torch.Generator(device=dev); g.manual_seed(seed)
    A = random_dag(p, 1.5 / (p - 1), rng)
    X = simulate(A, n, noise, rng, snr=2.0)
    D = torch.tensor(X, device=dev, dtype=torch.float64)
    out = pc_hybrid_discover(D, max_cond=2, n_bins=10, n_sims=100, alpha=0.1,
                             basis="rbf", n_landmarks=64, generator=g)
    Ahat = out["dag"].cpu().numpy().astype(int)
    print(f"device={dev}, p={p}, n={n}, noise={noise}, snr=2.0")
    print(f"true edges     : {int(A.sum())}")
    print(f"recovered edges: {int(Ahat.sum())}")
    print(f"structural Hamming distance to truth: {shd(Ahat, A)}")


if __name__ == "__main__":
    main()
