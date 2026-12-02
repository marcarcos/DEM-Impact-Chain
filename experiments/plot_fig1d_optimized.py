"""Figure: per-design mu_KE under 5 % noise, optimized vs random baselines, per category.

Reads experiments/results/fig1d_optimized.json (optimized, this experiment) and
experiments/results/robust_random.npz (fast/good.py on dataset.npz: RANDOM designs).
Dashed line = paper Fig. 1d median; dotted = the 0.03 target.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
CATS = [("homo", 0, "Homogeneous"), ("hetero", 1, "Heterogeneous"),
        ("hetero_excl", 2, "Hetero, no bistable")]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"

opt = json.load(open(os.path.join(RES, "fig1d_optimized.json")))["categories"]
rnd = np.load(os.path.join(RES, "robust_random.npz"))

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
rng = np.random.default_rng(0)
for ax, (name, code, title) in zip(axes, CATS):
    o = np.array(opt[name]["mu_ke"])
    r = rnd["mu_ke"][rnd["category"] == code]
    stats = []
    for i, (vals, col, lab) in enumerate([(o, BLUE, "optimized (SLSQP)"), (r, ORANGE, "random (dataset)")]):
        x = i + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(x, vals, s=14, color=col, alpha=0.55, linewidths=0)
        med = np.median(vals)
        ax.plot([i - 0.28, i + 0.28], [med, med], color=INK, lw=2)
        stats.append(f"{lab}\nmedian {med:.3f}\nP(<0.03) {100 * (vals < 0.03).mean():.0f}%, n={len(vals)}")
    ax.axhline(opt[name]["paper_median_mu_ke"], color=INK2, ls="--", lw=1)
    ax.axhline(0.03, color=INK2, ls=":", lw=1)
    ax.set_xticks([0, 1], stats, fontsize=8.5)
    ax.set_xlim(-0.5, 1.5)
    ax.set_title(f"{title}  (paper: {opt[name]['paper_median_mu_ke']}, "
                 f"{opt[name]['paper_p_mu_below']:.0f}%)", fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"$\mu_{KE}$ over 100 copies, $\epsilon$ = 5%")
fig.suptitle("Fig. 1d protocol: baselines with nominal KE in [0.01, 0.03]  "
             "(dotted = 0.03 target, dashed = paper median)", fontsize=10, color=INK)
fig.tight_layout()
out = os.path.join(RES, "fig1d_optimized_vs_random.png")
fig.savefig(out, dpi=160)
print("saved ->", out)
