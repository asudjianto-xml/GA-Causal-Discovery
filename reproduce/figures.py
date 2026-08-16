"""Figures for the JFDS sector-rotation paper. Reads cached prices and the result JSONs,
writes vector PDFs to the causal-discovery paper directory."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)
TICK = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLY", "XLU", "XLB", "XLRE", "XLC"]
NAME = {"XLK": "Technology", "XLF": "Financials", "XLE": "Energy", "XLV": "Healthcare",
        "XLI": "Industrials", "XLP": "Cons. Staples", "XLY": "Cons. Discr.", "XLU": "Utilities",
        "XLB": "Materials", "XLRE": "Real Estate", "XLC": "Communication"}
GROWTH = {"XLK", "XLY", "XLI"}; DEFENSIVE = {"XLP", "XLV", "XLU"}
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})


def wedge_volume(win):
    R = win / np.maximum(np.linalg.norm(win, axis=0, keepdims=True), 1e-12)
    G = R.T @ R + 1e-6 * np.eye(win.shape[1])
    s, ld = np.linalg.slogdet(G)
    return float(np.exp(0.5 * ld)) if s > 0 else 0.0


def fig_regime_timeline():
    px = pd.read_csv(HERE / "finance_sector_data.csv", index_col=0, parse_dates=True)[TICK]
    r = np.log(px).diff().dropna()
    X = ((r - r.mean()) / r.std()).to_numpy()
    dates = r.index
    win = 60
    V = np.full(len(X), np.nan)
    for t in range(win - 1, len(X)):
        V[t] = wedge_volume(X[t - win + 1:t + 1])
    valid = ~np.isnan(V)
    q1, q2 = np.nanquantile(V, [1 / 3, 2 / 3])
    floor = np.nanmin(V[valid & (V > 0)]) * 0.5
    Vp = np.where(valid, np.maximum(V, floor), np.nan)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    # shade contiguous collapse spans across the full height
    coll = valid & (V <= q1)
    d = dates.to_numpy()
    in_span = False
    for k in range(len(coll)):
        if coll[k] and not in_span:
            start = d[k]; in_span = True
        if in_span and (k == len(coll) - 1 or not coll[k + 1]):
            ax.axvspan(start, d[k], color="C3", alpha=0.15, lw=0)
            in_span = False
    ax.plot(dates, Vp, color="black", lw=0.9)
    ax.axhline(q1, color="C3", ls="--", lw=0.8); ax.axhline(q2, color="C2", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylabel(r"wedge volume $V=\sqrt{\det \tilde G}$  (log scale)")
    ax.set_title("Sector-cross-section diversification and the collapse regime (60-day window)")
    ax.text(dates[int(len(dates)*0.012)], q1, " collapse threshold", color="C3", va="bottom", fontsize=9)
    ax.text(dates[int(len(dates)*0.012)], q2, " healthy threshold", color="C2", va="bottom", fontsize=9)
    ax.text(dates[int(len(dates)*0.60)], np.nanmax(Vp)*0.9, "shaded = collapse regime", color="C3", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "fig_regime_timeline.pdf"); plt.close(fig)


def fig_ladder():
    d = json.load(open(HERE / "finance_sector_result.json"))
    b = d["bootstrap"]
    rows = [("none\n(nonlinear $B_1$)", d["uncond"]["gap"], b["uncond"]),
            ("+ own lag", d["ownlag"]["gap"], None),
            ("+ shuffled market\n(placebo)", d["placebo"]["gap"], b["placebo"]),
            ("+ market factor\n(causal)", d["causal"]["gap"], b["causal"])]
    labels = [r[0] for r in rows]; gaps = [r[1] for r in rows]
    err = []
    for r in rows:
        if r[2]: err.append([r[1] - r[2]["q05"], r[2]["q95"] - r[1]])
        else: err.append([0, 0])
    err = np.array(err).T
    colors = ["C0", "C0", "C0", "C3"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(rows))
    ax.bar(x, gaps, yerr=err, color=colors, capsize=4, width=0.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("growth $-$ defensive lead gap")
    ax.set_title("The rotation survives the controls but vanishes under the market factor")
    fig.tight_layout(); fig.savefig(OUT / "fig_ladder.pdf"); plt.close(fig)


def fig_regime_bars():
    d = json.load(open(HERE / "finance_regime_result.json"))
    reg = d["regimes"]; bt = d["bootstrap"]
    order = ["healthy", "normal", "collapse"]
    gaps = [reg[r]["uncond_gap"] for r in order]
    err = np.zeros((2, 3))
    err[0, 0] = reg["healthy"]["uncond_gap"] - bt["healthy_gap_q05"]; err[1, 0] = bt["healthy_gap_q95"] - reg["healthy"]["uncond_gap"]
    err[0, 2] = reg["collapse"]["uncond_gap"] - bt["collapse_gap_q05"]; err[1, 2] = bt["collapse_gap_q95"] - reg["collapse"]["uncond_gap"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(3)
    ax.bar(x, gaps, yerr=err, color=["C2", "C7", "C3"], capsize=4, width=0.6)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(["healthy\n(diversified)", "normal", "collapse\n(risk pancake)"])
    ax.set_ylabel("uncond. growth $-$ defensive gap")
    ax.set_title("Rotation is a stress-regime phenomenon")
    fig.tight_layout(); fig.savefig(OUT / "fig_regime_bars.pdf"); plt.close(fig)


def fig_persector():
    d = json.load(open(HERE / "finance_market_result.json"))
    rec = sorted(d["per_sector"], key=lambda r: r["net"])
    names = [NAME[r["ticker"]] for r in rec]; nets = [r["net"] for r in rec]
    cols = ["C2" if r["ticker"] in GROWTH else ("C3" if r["ticker"] in DEFENSIVE else "C7") for r in rec]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    y = np.arange(len(rec))
    ax.barh(y, nets, color=cols)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("net lead over the market  (positive = leads market)")
    ax.set_title("Growth sectors lead the market; defensive sectors lag")
    ax.legend(handles=[Patch(color="C2", label="growth"), Patch(color="C3", label="defensive"),
                       Patch(color="C7", label="other")], fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig_persector.pdf"); plt.close(fig)


def fig_mediation():
    from matplotlib.patches import FancyArrowPatch, Circle
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    pos = {"Growth\nsectors": (1.4, 1.2), "Market\nfactor": (5.0, 4.0), "Defensive\nsectors": (8.6, 1.2)}
    cols = {"Growth\nsectors": "C2", "Market\nfactor": "C0", "Defensive\nsectors": "C3"}
    for name, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.75, color=cols[name], alpha=0.25, zorder=1))
        ax.add_patch(Circle((x, y), 0.75, fill=False, color=cols[name], lw=1.5, zorder=2))
        ax.text(x, y, name, ha="center", va="center", fontsize=10, zorder=3)

    def arrow(a, b, color, style="-", lw=2, rad=0.0):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        p = FancyArrowPatch((x0, y0), (x1, y1), connectionstyle=f"arc3,rad={rad}",
                            arrowstyle="-|>", mutation_scale=18, color=color, lw=lw,
                            linestyle=style, shrinkA=30, shrinkB=30, zorder=2)
        ax.add_patch(p)
    arrow("Growth\nsectors", "Market\nfactor", "C2", style="--", lw=1.6, rad=0.15)
    arrow("Market\nfactor", "Defensive\nsectors", "C0", style="-", lw=2.6, rad=0.15)
    # confounded direct edge, crossed out
    arrow("Growth\nsectors", "Defensive\nsectors", "C3", style=":", lw=1.6, rad=-0.25)
    ax.text(5.0, 0.35, r"apparent rotation (confounded, vanishes under conditioning)",
            ha="center", color="C3", fontsize=9)
    ax.text(2.9, 3.1, r"leads, $P{=}0.72$" + "\n(not robust)", ha="center", color="C2", fontsize=9)
    ax.text(7.2, 3.1, r"leads, $P{=}0.95$" + "\n(robust)", ha="center", color="C0", fontsize=9)
    ax.set_title("Growth $\\to$ market $\\to$ defensive: the rotation is market-mediated")
    fig.tight_layout(); fig.savefig(OUT / "fig_mediation.pdf"); plt.close(fig)


def fig_grades():
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    for ax in axes:
        ax.set_xlim(-1.2, 1.6); ax.set_ylim(-0.6, 1.6); ax.set_aspect("equal"); ax.axis("off")
    # symmetric: angle between two vectors
    a = axes[0]
    a.annotate("", (1.0, 0.0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    a.annotate("", (0.55, 0.83), (0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    th = np.linspace(0, np.deg2rad(56), 30)
    a.plot(0.3 * np.cos(th), 0.3 * np.sin(th), color="C0")
    a.text(0.34, 0.16, r"$\theta$", color="C0")
    a.set_title("symmetric grade\nco-movement  ($\\cos\\theta$, correlation)", fontsize=10)
    # antisymmetric: oriented area (bivector)
    b = axes[1]
    P = np.array([[0, 0], [1.0, 0.0], [1.55, 0.83], [0.55, 0.83]])
    b.fill(P[:, 0], P[:, 1], color="C3", alpha=0.25)
    b.annotate("", (1.0, 0.0), (0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    b.annotate("", (0.55, 0.83), (0, 0), arrowprops=dict(arrowstyle="-|>", color="black", lw=2))
    b.annotate("", (0.9, 0.55), (0.35, 0.45), arrowprops=dict(arrowstyle="-|>", color="C3", lw=1.6,
               connectionstyle="arc3,rad=0.5"))
    b.set_title("antisymmetric grade\nlead-lag  (bivector $B_1$)", fontsize=10)
    # volume: parallelepiped from 3 vectors
    c = axes[2]
    o = np.array([0, 0]); u = np.array([1.0, 0.0]); v = np.array([0.5, 0.8]); w = np.array([0.35, 0.35])
    for vec in (u, v, w):
        c.annotate("", vec, o, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.6))
    for base in (o, u, v, w):
        pass
    # draw parallelepiped edges
    pts = {"o": o, "u": u, "v": v, "w": w, "uv": u + v, "uw": u + w, "vw": v + w, "uvw": u + v + w}
    edges = [("o", "u"), ("o", "v"), ("o", "w"), ("u", "uv"), ("v", "uv"), ("u", "uw"),
             ("w", "uw"), ("v", "vw"), ("w", "vw"), ("uv", "uvw"), ("uw", "uvw"), ("vw", "uvw")]
    for e0, e1 in edges:
        p0, p1 = pts[e0], pts[e1]
        c.plot([p0[0], p1[0]], [p0[1], p1[1]], color="C2", lw=1.0, alpha=0.8)
    c.fill([o[0], u[0], (u+v)[0], v[0]], [o[1], u[1], (u+v)[1], v[1]], color="C2", alpha=0.15)
    c.set_title("volume grade\ndiversification  ($\\sqrt{\\det}$, wedge $V$)", fontsize=10)
    fig.suptitle("Three grades of the second-moment geometry", y=1.02, fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "fig_grades.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    fig_regime_timeline(); fig_ladder(); fig_regime_bars(); fig_persector()
    fig_mediation(); fig_grades()
    print("wrote figures to", OUT)
    for f in sorted(OUT.glob("*.pdf")):
        print(" ", f.name)
