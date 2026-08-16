"""Financial case study: causal lead-lag of U.S. sector rotation.

Bivector Component Analysis (BCA; Sudjianto and Setiawan) extracts the antisymmetric part
of the lag-1 second moment, B_1 = 1/2(M_1 - M_1^T), and finds that growth sectors
(Technology, Industrials, Consumer Discretionary) lead defensive sectors (Consumer Staples,
Healthcare, Utilities). B_1 is a linear, unconditioned lead-lag association. Here we ask
whether that rotation is causal: does the growth->defensive lead survive conditioning on the
common market factor and admit a nonlinear reading?

For each ordered pair (i, j) at daily lag 1 we measure the predictive improvement of the
next-day effect from the current-day cause beyond a conditioning set, using the paper's
RBF-conditioned residualization:
    PI(i -> j | S) = 1 - Var(resid(j_{t+1} | S, i_t)) / Var(resid(j_{t+1} | S)),
and the causal lead-lag score DS_lead[i,j] = PI(i->j|S) - PI(j->i|S) (antisymmetric).
With S = {market_t} this partials out the common factor; with S = {} it reduces to a
nonlinear analogue of B_1. Ground truth (temporal precedence + BCA + rotation economics):
growth leads defensive, so DS_lead[growth, defensive] > 0.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gacd.ga_torch import residualize_batched

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.float64
CACHE = Path(__file__).resolve().parent / "finance_sector_data.csv"

TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC"]
NAME = {"XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Healthcare",
        "XLI": "Industrials", "XLP": "ConsStaples", "XLY": "ConsDiscr", "XLU": "Utilities",
        "XLB": "Materials", "XLRE": "RealEstate", "XLC": "Communication"}
GROWTH = ["XLK", "XLY", "XLI"]
DEFENSIVE = ["XLP", "XLV", "XLU"]
START, END = "2020-11-04", "2025-10-31"


def load_returns() -> pd.DataFrame:
    if CACHE.exists():
        px = pd.read_csv(CACHE, index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        px = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)["Close"][TICKERS]
        px.to_csv(CACHE)
    r = np.log(px[TICKERS]).diff().dropna()
    return (r - r.mean()) / r.std()


def _PI(W, target, cond_base, cond_add, basis="rbf"):
    kw = dict(basis="rbf", n_landmarks=64, ridge=1e-3) if basis == "rbf" else dict(basis="poly", basis_degree=1)
    rb = residualize_batched(W, [target], cond_base, **kw)
    rf = residualize_batched(W, [target], cond_base + [cond_add], **kw)
    pi = 1.0 - float(rf.var(dim=1).squeeze()) / max(float(rb.var(dim=1).squeeze()), 1e-12)
    return max(pi, 0.0)


def _pair_lead(Xt, Xn, i, j, mode: str, perm=None):
    """DS_lead[i,j] = PI(i_t->j_{t+1}|S) - PI(j_t->i_{t+1}|S), antisymmetric.

    mode:
      'uncond'  S = {}                          -- nonlinear lead-lag (B_1 analogue)
      'ownlag'  S = {effect_t}                  -- control for the effect's own persistence
      'causal'  S = {effect_t, market_excl_ij}  -- clean causal test (no cause leakage)
      'placebo' S = {effect_t, market shuffled}  -- market present but time-scrambled
    """
    n, d = Xt.shape
    others = [k for k in range(d) if k not in (i, j)]
    m = Xt[:, others].mean(1)
    if mode == "placebo":
        m = m[perm]
    cols = np.stack([Xt[:, i], Xt[:, j], Xn[:, i], Xn[:, j], m], axis=1)  # it,jt,in,jn,m
    W = torch.tensor(cols, device=DEV, dtype=DT).unsqueeze(0)
    if mode == "uncond":
        pi_ij = _PI(W, 3, [], 0); pi_ji = _PI(W, 2, [], 1)
    elif mode == "ownlag":
        pi_ij = _PI(W, 3, [1], 0); pi_ji = _PI(W, 2, [0], 1)
    elif mode == "causal_linear":                              # linear conditioning on {effect_t, market}
        pi_ij = _PI(W, 3, [1, 4], 0, basis="poly"); pi_ji = _PI(W, 2, [0, 4], 1, basis="poly")
    else:  # causal or placebo (RBF, market present)
        pi_ij = _PI(W, 3, [1, 4], 0); pi_ji = _PI(W, 2, [0, 4], 1)
    return pi_ij - pi_ji


def lead_matrix(Xt, Xn, mode: str, perm=None):
    d = Xt.shape[1]
    DS = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            v = _pair_lead(Xt, Xn, i, j, mode, perm)
            DS[i, j] = v; DS[j, i] = -v
    return DS


def net_leader(DS):
    return DS.sum(1) / 2.0


def growth_def_accuracy(DS):
    gi = [TICKERS.index(g) for g in GROWTH]
    di = [TICKERS.index(x) for x in DEFENSIVE]
    correct = sum(DS[g, d] > 0 for g in gi for d in di)
    return correct, len(gi) * len(di)


def _summ(DS):
    nl = net_leader(DS)
    g = float(np.mean([nl[TICKERS.index(x)] for x in GROWTH]))
    dd = float(np.mean([nl[TICKERS.index(x)] for x in DEFENSIVE]))
    c, t = growth_def_accuracy(DS)
    return nl, g, dd, g - dd, c, t


def main():
    Z = load_returns()
    X = Z.to_numpy(); n, d = X.shape
    print(f"n={n} days, d={d} sectors ({Z.index.min().date()}..{Z.index.max().date()})")
    Xt, Xn = X[:-1], X[1:]
    perm = np.random.default_rng(7).permutation(Xt.shape[0])   # fixed placebo shuffle

    out = {}
    modes = [("uncond", "unconditioned (nonlinear B1 analogue)"),
             ("ownlag", "conditioned on effect's own lag"),
             ("placebo", "conditioned on shuffled market (placebo)"),
             ("causal_linear", "linear conditioning on market (insufficient)"),
             ("causal", "RBF conditioning on real market factor (causal)")]
    for mode, label in modes:
        DS = lead_matrix(Xt, Xn, mode, perm)
        nl, g, dd, gap, c, t = _summ(DS)
        s = pd.Series(nl, index=TICKERS).sort_values(ascending=False)
        print(f"\n[{mode}] {label}: net lead score (positive => leads)")
        for k, v in s.items():
            tag = "growth" if k in GROWTH else ("defensive" if k in DEFENSIVE else "")
            print(f"  {k:5s} {NAME[k]:13s} {v:+.4f}  {tag}")
        print(f"  mean growth={g:+.4f}  defensive={dd:+.4f}  gap={gap:+.4f}  gd-pairs={c}/{t}")
        out[mode] = {"label": label, "net_leader": {k: float(nl[TICKERS.index(k)]) for k in TICKERS},
                     "growth_mean": g, "defensive_mean": dd, "gap": float(gap),
                     "gd_correct": int(c), "gd_total": int(t)}

    # bootstrap the growth-defensive gap for uncond, placebo, causal
    rng = np.random.default_rng(0); blk = 20; B = 100
    nrows = Xt.shape[0]
    boot = {m: [] for m in ["uncond", "placebo", "causal"]}
    for b in range(B):
        ix = []
        while len(ix) < nrows:
            st = rng.integers(0, nrows); ix.extend(range(st, min(st + blk, nrows)))
        ix = np.array(ix[:nrows])
        pb = np.random.default_rng(7).permutation(len(ix))
        for m in boot:
            DSb = lead_matrix(Xt[ix], Xn[ix], m, pb)
            _, g, dd, gap, _, _ = _summ(DSb)
            boot[m].append(gap)
    print(f"\nbootstrap ({B} block resamples) growth-defensive gap:")
    for m in ["uncond", "placebo", "causal"]:
        a = np.array(boot[m])
        print(f"  {m:8s} mean={a.mean():+.4f}  [{np.quantile(a,.05):+.4f}, {np.quantile(a,.95):+.4f}]  "
              f"P(gap>0)={float((a>0).mean()):.3f}")
        out.setdefault("bootstrap", {})[m] = {"mean": float(a.mean()), "q05": float(np.quantile(a, .05)),
                                              "q95": float(np.quantile(a, .95)), "prob_pos": float((a > 0).mean())}
    out["bootstrap"]["B"] = B

    (Path(__file__).resolve().parent / "finance_sector_result.json").write_text(json.dumps(out, indent=2))
    print("\nsaved finance_sector_result.json")


if __name__ == "__main__":
    main()
