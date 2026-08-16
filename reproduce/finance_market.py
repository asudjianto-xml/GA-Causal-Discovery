r"""Causal role of the market factor in sector rotation.

The sector study shows the growth->defensive lead-lag is not a direct cross-sector edge: it
vanishes once the common market factor is conditioned out. This asks what the market factor's
own causal role is. For each sector j we form a market factor M_{\j} that EXCLUDES j (so j
never leaks into it) and measure, at daily lag 1 and conditioning on the effect's own lag,
    lead(j -> M) = PI(j_t -> M_{t+1} | M_t)      -- sector j leads the market
    lead(M -> j) = PI(M_t -> j_{t+1} | j_t)      -- the market leads sector j
    net(j) = lead(j -> M) - lead(M -> j)          -- positive: j leads the market.

If growth sectors lead the market and the market leads defensive sectors, the apparent
growth->defensive rotation is the composition growth -> market -> defensive, with the market
factor as mediator -- which is why conditioning on it removes the direct edge.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from finance_sector import (load_returns, _PI, TICKERS, NAME, GROWTH, DEFENSIVE, DEV, DT)


def market_lead(Xt, Xn, j, basis="rbf"):
    n, d = Xt.shape
    others = [k for k in range(d) if k != j]
    Mt = Xt[:, others].mean(1)
    Mn = Xn[:, others].mean(1)
    cols = np.stack([Xt[:, j], Xn[:, j], Mt, Mn], axis=1)      # jt=0, jn=1, Mt=2, Mn=3
    W = torch.tensor(cols, device=DEV, dtype=DT).unsqueeze(0)
    lead_j_to_M = _PI(W, 3, [2], 0, basis=basis)              # Mn | {Mt} + jt
    lead_M_to_j = _PI(W, 1, [0], 2, basis=basis)              # jn | {jt} + Mt
    return lead_j_to_M, lead_M_to_j


def main():
    Z = load_returns()
    X = Z.to_numpy(); n, d = X.shape
    Xt, Xn = X[:-1], X[1:]
    print(f"n={Xt.shape[0]} lagged obs, d={d} sectors ({Z.index.min().date()}..{Z.index.max().date()})")

    rows = []
    for j, tk in enumerate(TICKERS):
        ljm, lmj = market_lead(Xt, Xn, j)
        rows.append({"ticker": tk, "name": NAME[tk], "lead_to_market": ljm,
                     "market_leads": lmj, "net": ljm - lmj,
                     "type": "growth" if tk in GROWTH else ("defensive" if tk in DEFENSIVE else "")})
    df = pd.DataFrame(rows).sort_values("net", ascending=False)
    print("\nper-sector market lead-lag (net>0 => sector leads the market):")
    print(f"  {'tkr':5s} {'name':13s} {'j->M':>7s} {'M->j':>7s} {'net':>8s}  type")
    for _, r in df.iterrows():
        print(f"  {r['ticker']:5s} {r['name']:13s} {r['lead_to_market']:7.4f} {r['market_leads']:7.4f} "
              f"{r['net']:+8.4f}  {r['type']}")

    def m(sub, col): return float(np.mean([df.set_index('ticker').loc[t, col] for t in sub]))
    g_to_M = m(GROWTH, "lead_to_market"); M_to_g = m(GROWTH, "market_leads")
    d_to_M = m(DEFENSIVE, "lead_to_market"); M_to_d = m(DEFENSIVE, "market_leads")
    print("\nmediation test (growth -> market -> defensive):")
    print(f"  growth -> market : {g_to_M:.4f}   market -> growth : {M_to_g:.4f}   "
          f"net growth={g_to_M - M_to_g:+.4f}")
    print(f"  defensive -> market: {d_to_M:.4f}   market -> defensive: {M_to_d:.4f}   "
          f"net defensive={d_to_M - M_to_d:+.4f}")
    print(f"  => growth {'leads' if g_to_M > M_to_g else 'lags'} the market; "
          f"market {'leads' if M_to_d > d_to_M else 'lags'} defensive")

    # block bootstrap for CIs on the aggregate net leads and sign consistency
    rng = np.random.default_rng(0); blk = 20; B = 200
    nrows = Xt.shape[0]
    ng, nd, consistent = [], [], 0
    gi = [TICKERS.index(t) for t in GROWTH]; di = [TICKERS.index(t) for t in DEFENSIVE]
    for b in range(B):
        ix = []
        while len(ix) < nrows:
            st = rng.integers(0, nrows); ix.extend(range(st, min(st + blk, nrows)))
        ix = np.array(ix[:nrows]); Xtb, Xnb = Xt[ix], Xn[ix]
        nets = {}
        for j in set(gi + di):
            ljm, lmj = market_lead(Xtb, Xnb, j); nets[j] = ljm - lmj
        gvals = [nets[j] for j in gi]; dvals = [nets[j] for j in di]
        ng.append(np.mean(gvals)); nd.append(np.mean(dvals))
        consistent += int(all(v > 0 for v in gvals) and all(v < 0 for v in dvals))
    ng, nd = np.array(ng), np.array(nd)
    print(f"\nbootstrap ({B} block resamples):")
    print(f"  net growth lead : mean={ng.mean():+.4f} [{np.quantile(ng,.05):+.4f}, {np.quantile(ng,.95):+.4f}]  "
          f"P(>0)={float((ng>0).mean()):.3f}")
    print(f"  net defensive lead: mean={nd.mean():+.4f} [{np.quantile(nd,.05):+.4f}, {np.quantile(nd,.95):+.4f}]  "
          f"P(<0)={float((nd<0).mean()):.3f}")
    print(f"  all-growth-lead & all-defensive-lag: {consistent/B:.3f}")

    out = {"per_sector": df.to_dict("records"),
           "growth_to_market": g_to_M, "market_to_growth": M_to_g,
           "defensive_to_market": d_to_M, "market_to_defensive": M_to_d,
           "net_growth": g_to_M - M_to_g, "net_defensive": d_to_M - M_to_d,
           "bootstrap": {"B": B, "net_growth_mean": float(ng.mean()),
                         "net_growth_q05": float(np.quantile(ng, .05)), "net_growth_q95": float(np.quantile(ng, .95)),
                         "prob_growth_pos": float((ng > 0).mean()),
                         "net_defensive_mean": float(nd.mean()),
                         "net_defensive_q05": float(np.quantile(nd, .05)), "net_defensive_q95": float(np.quantile(nd, .95)),
                         "prob_defensive_neg": float((nd < 0).mean()),
                         "sign_consistent": consistent / B}}
    (Path(__file__).resolve().parent / "finance_market_result.json").write_text(json.dumps(out, indent=2))
    print("\nsaved finance_market_result.json")


if __name__ == "__main__":
    main()
