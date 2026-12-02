"""Final-report figures from saved experiment results (no new simulations).

  report/figures/fig1d_optimized.pdf      optimized vs random Fig. 1d baselines
  report/figures/homo_landscape.pdf       homogeneous KE landscape + optima of each method
  report/figures/inverse_design_curves.pdf  (copied from experiments/results)
"""
import json
import os
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
sys.path.insert(0, os.path.join(ROOT, "fast"))
from check_simulation import OPT  # noqa: E402  (paper SI Table S1 coefficients)
PAPER_HOMO = OPT["homogeneous bistable"]
OUT = os.path.join(ROOT, "report", "figures")
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})
CATS = [("homo", 0, "Homogeneous"), ("hetero", 1, "Heterogeneous"),
        ("hetero_excl", 2, "Het. excl. bistability")]


def fig1d():
    opt = json.load(open(os.path.join(RES, "fig1d_optimized.json")))["categories"]
    rnd = np.load(os.path.join(RES, "robust_random.npz"))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, (name, code, title) in zip(axes, CATS):
        sets = [(np.array(opt[name]["mu_ke"]), C[0], "optimized"),
                (rnd["mu_ke"][rnd["category"] == code], C[1], "random")]
        labels = []
        for i, (v, col, lab) in enumerate(sets):
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(v)), v, s=10, color=col, alpha=0.6, lw=0)
            med = np.median(v)
            ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=1.8)
            labels.append(f"{lab} (n={len(v)})\nmedian {med:.3f}\n"
                          f"$P(\\mu<0.03)$ = {100 * (v < 0.03).mean():.0f}%")
        ax.axhline(opt[name]["paper_median_mu_ke"], color=INK2, ls="--", lw=1)
        ax.axhline(0.03, color=INK2, ls=":", lw=1)
        ax.set_xticks([0, 1], labels, fontsize=8)
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}\npaper: median {opt[name]['paper_median_mu_ke']}, "
                     f"P = {opt[name]['paper_p_mu_below']:.0f}%", fontsize=9)
    axes[0].set_ylabel(r"$\mu_{\mathrm{KE}}$ over 100 copies, $\epsilon=5\%$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1d_optimized.pdf"))
    fig.savefig(os.path.join(RES, "fig1d_optimized_report.png"), dpi=130)


def landscape():
    g = np.load(os.path.join(RES, "homo_grid.npz"))
    inv = json.load(open(os.path.join(RES, "inverse_design.json")))["homo"]
    grid = json.load(open(os.path.join(RES, "homo_grid.json")))
    n = int(np.sqrt(len(g["ke"])))
    c2 = g["c2"].reshape(n, n); c3 = g["c3"].reshape(n, n); L = np.log10(g["ke"]).reshape(n, n)
    cmap = LinearSegmentedColormap.from_list("blue", ["#0e3d7e", "#2370cd", "#6aabf1", "#cce3fd", "#ffffff"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, zoom in zip(axes, (False, True)):
        pc = ax.pcolormesh(c2, c3, L, cmap=cmap, vmin=-2.05, vmax=0.5, shading="auto",
                           rasterized=True)
        x = np.linspace(-120, 0, 400)
        for rr, ls, lab in ((3, ":", "$r=3$"), (4, "--", "$r=4$"), (4.5, "-", "$r=4.5$ (admissible edge)")):
            ax.plot(x, x ** 2 / rr, color=INK, ls=ls, lw=0.9, label=lab)
        pts = [(grid["polished"][0], "grid + polish", "*", 140),
               ({"c2": inv["gp"]["best_c2"][0], "c3": inv["gp"]["best_c3"][0], "ke": inv["gp"]["best"]},
                "GP-BO", "o", 40),
               ({"c2": inv["slsqp"]["best_c2"][0], "c3": inv["slsqp"]["best_c3"][0], "ke": inv["slsqp"]["best"]},
                "SLSQP", "s", 40),
               ({"c2": PAPER_HOMO[0][0], "c3": PAPER_HOMO[1][0], "ke": None}, "paper Table S1 (2 decimals)", "^", 40)]
        for (p, lab, mk, s), col in zip(pts, [C[3], C[0], C[1], INK2]):
            ax.scatter(p["c2"], p["c3"], marker=mk, s=s, color=col, edgecolor="white", lw=0.8,
                       zorder=5, label=lab + (f" {p['ke']:.4f}" if p["ke"] else ""))
        ax.grid(False)
        if zoom:
            ax.set(xlim=(-120, -80), ylim=(1350, 3300), title="zoom on the bistable band")
        else:
            ax.set(xlim=(-120, 0), ylim=(0, 4000), title="homogeneous design space, $\\log_{10}$ KE")
            ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=0.9)
        ax.set_xlabel("$c_2$"); ax.set_ylabel("$c_3$")
    fig.colorbar(pc, ax=axes, label="$\\log_{10}$ KE ratio", shrink=0.9)
    fig.savefig(os.path.join(OUT, "homo_landscape.pdf"))
    fig.savefig(os.path.join(RES, "homo_landscape.png"), dpi=130)


if __name__ == "__main__":
    fig1d()
    landscape()
    shutil.copy(os.path.join(RES, "inverse_design_curves.pdf"), OUT)
    print("wrote report/figures/fig1d_optimized.pdf, homo_landscape.pdf, inverse_design_curves.pdf")
