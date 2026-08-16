"""Regime-conditional causal structure of sector rotation.

Combines three GA-finance strands on the same SPDR sector ETFs:
  * BCA (Sudjianto and Setiawan): linear lagged antisymmetry finds growth leads defensive.
  * Geometric portfolio diversification (Sudjianto and Narain): the rolling wedge volume
    V = sqrt(det G_tilde) of unit-normalized returns is a market-state signal; low V is the
    "Risk Pancake" collapse (stress), high V is a healthy, diversified market.
  * This paper: the growth->defensive lead-lag is confounded by the market factor; the
    market causally leads defensive sectors.

Here we ask whether that causal structure is regime-dependent. We label each day by the
wedge-volume tercile (collapse / normal / healthy) and recompute, within each regime, the
unconditioned rotation, the market-conditioned (causal) rotation, and the market->sector
lead-lag. Hypothesis: in low-volume (stress) regimes the market factor dominates, so the
market->defensive mediation strengthens.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finance_sector import (load_returns, lead_matrix, net_leader, growth_def_accuracy,
                            TICKERS, NAME, GROWTH, DEFENSIVE)
from finance_market import market_lead


def wedge_volume(win):
    """V = sqrt(det G) of unit-normalized returns over the window (Sudjianto and Narain)."""
    R = win / np.maximum(np.linalg.norm(win, axis=0, keepdims=True), 1e-12)
    G = R.T @ R + 1e-6 * np.eye(win.shape[1])
    sign, logdet = np.linalg.slogdet(G)
    return float(np.exp(0.5 * logdet)) if sign > 0 else 0.0


def rolling_wedge(X, window=60):
    T = X.shape[0]
    v = np.full(T, np.nan)
    for t in range(window - 1, T):
        v[t] = wedge_volume(X[t - window + 1:t + 1])
    return v


def _agg(sub, col, tbl):
    return float(np.mean([tbl[t][col] for t in sub]))


def regime_report(Xt, Xn, mask, label):
    Xti, Xni = Xt[mask], Xn[mask]
    n = Xti.shape[0]
    DSu = lead_matrix(Xti, Xni, "uncond")
    DSc = lead_matrix(Xti, Xni, "causal")
    nlu, nlc = net_leader(DSu), net_leader(DSc)
    gu = np.mean([nlu[TICKERS.index(x)] for x in GROWTH]) - np.mean([nlu[TICKERS.index(x)] for x in DEFENSIVE])
    gc = np.mean([nlc[TICKERS.index(x)] for x in GROWTH]) - np.mean([nlc[TICKERS.index(x)] for x in DEFENSIVE])
    # market -> sector lead per sector (net>0 => sector leads market)
    tbl = {}
    for j, tk in enumerate(TICKERS):
        ljm, lmj = market_lead(Xti, Xni, j)
        tbl[tk] = {"lead_to_market": ljm, "market_leads": lmj, "net": ljm - lmj}
    net_def = _agg(DEFENSIVE, "net", tbl)          # <0 => market leads defensive
    net_gro = _agg(GROWTH, "net", tbl)
    md_def = _agg(DEFENSIVE, "market_leads", tbl)
    cu, _ = growth_def_accuracy(DSu)
    print(f"\n[{label}] n={n}")
    print(f"  uncond growth-def gap   = {gu:+.4f}  (growth-leads-def {cu}/9)")
    print(f"  market-conditioned gap  = {gc:+.4f}")
    print(f"  net growth lead vs mkt  = {net_gro:+.4f}")
    print(f"  net defensive lead vs mkt = {net_def:+.4f}  (market->defensive strength {md_def:.4f})")
    return {"label": label, "n": int(n), "uncond_gap": float(gu), "causal_gap": float(gc),
            "net_growth": float(net_gro), "net_defensive": float(net_def),
            "market_to_defensive": float(md_def)}


def main():
    Z = load_returns()
    X = Z.to_numpy(); n, d = X.shape
    window = 60
    vol = rolling_wedge(X, window)
    print(f"n={n} days, wedge-volume window={window}; "
          f"volume range [{np.nanmin(vol):.3f}, {np.nanmax(vol):.3f}]")

    # regimes by volume tercile on days where volume is defined; low vol = collapse/stress
    valid = ~np.isnan(vol)
    q1, q2 = np.nanquantile(vol, [1 / 3, 2 / 3])
    regime = np.full(n, "na", dtype=object)
    regime[valid & (vol <= q1)] = "collapse"      # low diversification (Risk Pancake)
    regime[valid & (vol > q1) & (vol <= q2)] = "normal"
    regime[valid & (vol > q2)] = "healthy"        # high diversification
    for r in ["collapse", "normal", "healthy"]:
        m = regime == r
        print(f"  {r:9s}: {int(m.sum())} days, mean vol={np.nanmean(vol[m]):.3f}")

    # align lagged design: cause day t in [0, n-2], regime of day t
    Xt, Xn = X[:-1], X[1:]
    reg_t = regime[:-1]

    out = {"window": window, "vol_q33": float(q1), "vol_q66": float(q2), "regimes": {}}
    out["all"] = regime_report(Xt, Xn, np.ones(Xt.shape[0], bool), "ALL")
    for r in ["healthy", "normal", "collapse"]:
        out["regimes"][r] = regime_report(Xt, Xn, reg_t == r, r)

    print("\nsummary (market->defensive strength by regime):")
    for r in ["healthy", "normal", "collapse"]:
        rr = out["regimes"][r]
        print(f"  {r:9s} net_defensive={rr['net_defensive']:+.4f}  "
              f"market->def={rr['market_to_defensive']:.4f}  uncond_gap={rr['uncond_gap']:+.4f}")

    # block bootstrap within collapse and healthy: uncond gap and market->defensive strength
    def _boot(idx, B=100, blk=20):
        rng = np.random.default_rng(0); m = len(idx); gaps, mds = [], []
        for _ in range(B):
            take = []
            while len(take) < m:
                s = rng.integers(0, m); take.extend(idx[s:s + blk])
            take = np.array(take[:m])
            DSu = lead_matrix(Xt[take], Xn[take], "uncond"); nl = net_leader(DSu)
            gaps.append(np.mean([nl[TICKERS.index(x)] for x in GROWTH]) -
                        np.mean([nl[TICKERS.index(x)] for x in DEFENSIVE]))
            md = np.mean([market_lead(Xt[take], Xn[take], TICKERS.index(x))[1] for x in DEFENSIVE])
            mds.append(md)
        return np.array(gaps), np.array(mds)
    ci = {}
    idx_c = np.where(reg_t == "collapse")[0]; idx_h = np.where(reg_t == "healthy")[0]
    gc_b, mdc_b = _boot(idx_c); gh_b, mdh_b = _boot(idx_h)
    print("\nbootstrap (100 block resamples within regime):")
    print(f"  collapse uncond gap: {gc_b.mean():+.4f} [{np.quantile(gc_b,.05):+.4f}, {np.quantile(gc_b,.95):+.4f}]")
    print(f"  healthy  uncond gap: {gh_b.mean():+.4f} [{np.quantile(gh_b,.05):+.4f}, {np.quantile(gh_b,.95):+.4f}]")
    print(f"  P(collapse gap > healthy gap) = {float((gc_b > gh_b).mean()):.3f}")
    print(f"  collapse market->def: {mdc_b.mean():.4f}  healthy market->def: {mdh_b.mean():.4f}  "
          f"P(collapse>healthy)={float((mdc_b > mdh_b).mean()):.3f}")
    out["bootstrap"] = {"collapse_gap_mean": float(gc_b.mean()),
                        "collapse_gap_q05": float(np.quantile(gc_b, .05)), "collapse_gap_q95": float(np.quantile(gc_b, .95)),
                        "healthy_gap_mean": float(gh_b.mean()),
                        "healthy_gap_q05": float(np.quantile(gh_b, .05)), "healthy_gap_q95": float(np.quantile(gh_b, .95)),
                        "prob_collapse_gt_healthy_gap": float((gc_b > gh_b).mean()),
                        "collapse_md_mean": float(mdc_b.mean()), "healthy_md_mean": float(mdh_b.mean()),
                        "prob_collapse_gt_healthy_md": float((mdc_b > mdh_b).mean())}

    (Path(__file__).resolve().parent / "finance_regime_result.json").write_text(json.dumps(out, indent=2))
    print("\nsaved finance_regime_result.json")


if __name__ == "__main__":
    main()
