"""Compare inverse-design methods: GP-BO vs multi-start SLSQP vs random search.

Inputs (all produced by scripts in this repo):
  experiments/results/gp_bo/<cat>_seed<s>.jsonl      (gp_bo.py, every simulation in order)
  experiments/results/fig1d_optima_<cat>.jsonl       (fig1d_optimized.py, 300 SLSQP starts)
  fast/dataset.npz                                   (120k uniform random designs per category)

Outputs: experiments/results/inverse_design.json, and
  experiments/results/inverse_design_curves.pdf / .png

Best-so-far vs simulator calls:
  GP-BO   each seed's own sequence (every simulation counted).
  SLSQP   starts in a random order, cumulative function evaluations (incl. finite-
          difference sims, run at tol 1e-10); final designs re-scored at 1e-12.
          Median over 500 random orderings of the 300 starts.
  random  median of the best of n iid designs = the (1 - 0.5^(1/n)) quantile of the
          120k dataset KE values (exact order statistic, plotted while q*N >= 5).
Robustness of each method's single best design: mu_KE over 500 copies at eps = 5 %
(paper Fig. 1c protocol). Surrogate accuracy: GP predictions logged BEFORE each proposal
was simulated (prospective), and a stage-1 GP refit on the first 896 sims, tested on 1000
random dataset designs.
"""
import glob
import json
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
RES = os.path.join(ROOT, "experiments", "results")
import fast_dem as F                                   # noqa: E402
from generate_dataset import perturb, CATEGORIES       # noqa: E402
import gp_bo                                           # noqa: E402

CATS = ["homo", "hetero", "hetero_excl"]
TITLE = {"homo": "Homogeneous", "hetero": "Heterogeneous", "hetero_excl": "Het. excl. bistability"}
PAPER_BEST = {"homo": 0.0117, "hetero": 0.0056, "hetero_excl": 0.0086}
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]        # report palette (make_figures.py)
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
})


def robust(c2, c3, cat, rng, k=500, eps=0.05):
    p2, p3 = perturb(rng, np.array([c2]), np.array([c3]), k, eps, homogeneous=(cat == "homo"))
    r = F.main_disorder_v2(p2, p3)
    return float(np.nanmean(r)), float(np.nanstd(r))


def main():
    rng = np.random.default_rng(7)
    d = np.load(os.path.join(ROOT, "fast", "dataset.npz"))
    out = {}
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=False)
    for ax, cat in zip(axes, CATS):
        res = {}
        # ---------------- GP-BO
        runs = []
        for path in sorted(glob.glob(os.path.join(RES, "gp_bo", f"{cat}_seed*.jsonl"))):
            rows = [json.loads(l) for l in open(path)]
            ke = np.array([r["ke"] if r["admissible"] else np.inf for r in rows])
            runs.append((path, rows, np.minimum.accumulate(ke)))
        n_gp = min(len(r[2]) for r in runs)
        gp_curves = np.array([r[2][:n_gp] for r in runs])
        best_run = min(runs, key=lambda r: r[2][-1])
        b = min((r for r in best_run[1] if r["admissible"]), key=lambda r: r["ke"])
        # stage-1 sims reach 0.5 % above their final best at
        hit = [int(np.argmax(r[2] <= 1.005 * r[2][-1])) + 1 for r in runs]
        res["gp"] = dict(seeds=len(runs), sims=n_gp, best_per_seed=[float(r[2][-1]) for r in runs],
                         sims_to_within_0p5pct_of_final=hit,
                         best=float(b["ke"]), best_c2=b["c2"], best_c3=b["c3"])
        # prospective accuracy: predictions made before simulating
        pr = [(r["pred_log10"], np.log10(r["ke"])) for _, rows, _ in runs for r in rows
              if r["pred_log10"] is not None and r["phase"].startswith("s1_")]
        pr = np.array(pr)
        resid = pr[:, 0] - pr[:, 1]
        res["gp"]["prospective"] = dict(
            n=len(pr), mae_log10=float(np.abs(resid).mean()),
            r2=float(1 - (resid ** 2).sum() / ((pr[:, 1] - pr[:, 1].mean()) ** 2).sum()),
            spearman=float(np.corrcoef(np.argsort(np.argsort(pr[:, 0])),
                                       np.argsort(np.argsort(pr[:, 1])))[0, 1]))
        # global accuracy: GP on the first 896 sims of seed 2026, tested on random designs
        rows0 = runs[0][1][:896]
        X = np.array([r["z"] for r in rows0]); y = np.log10([r["ke"] for r in rows0])
        dd = gp_bo.dim(cat)
        kern = (gp_bo.ConstantKernel(1.0, (0.1, 10.0)) *
                gp_bo.Matern(np.full(dd, 0.15), (0.004, 2.0), nu=1.5) +
                gp_bo.WhiteKernel(1e-5, (1e-8, 0.02)))
        gp = gp_bo.fit_gp(X, y, kern, 1e-9)
        m = np.flatnonzero(d["category"] == CATEGORIES[cat])
        test = rng.choice(m, 1000, replace=False)
        Zt = np.array([gp_bo.encode(d["c2"][i], d["c3"][i], cat) for i in test])
        yt = np.log10(d["ratio"][test])
        pt = gp.predict(Zt)
        res["gp"]["global_test"] = dict(
            n=1000, mae_log10=float(np.abs(pt - yt).mean()),
            r2=float(1 - ((pt - yt) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()))
        # ---------------- SLSQP
        sl = [json.loads(l) for l in open(os.path.join(RES, f"fig1d_optima_{cat}.jsonl"))]
        ke = np.array([r["ke"] if r["admissible"] else np.inf for r in sl])
        nf = np.array([r["nfev"] for r in sl])
        grid = np.unique(np.logspace(1, np.log10(nf.sum()), 200).astype(int))
        curves = []
        for _ in range(500):
            o = rng.permutation(len(sl))
            cum, best = np.cumsum(nf[o]), np.minimum.accumulate(ke[o])
            j = np.searchsorted(cum, grid, side="right") - 1      # last start finished by n
            curves.append(np.where(j >= 0, best[np.maximum(j, 0)], np.nan))
        sl_med = np.nanmedian(np.array(curves), axis=0)
        bs = sl[int(np.argmin(ke))]
        res["slsqp"] = dict(starts=len(sl), sims=int(nf.sum()), best=float(ke.min()),
                            best_c2=bs["c2"], best_c3=bs["c3"],
                            median_best_at_gp_budget=float(np.interp(n_gp, grid, sl_med)),
                            mean_sims_per_start=float(nf.mean()))
        # ---------------- random
        kr = np.sort(d["ratio"][m])
        nr = np.unique(np.logspace(0, np.log10(len(kr) * np.log(2) / 5), 200).astype(int))
        q = 1 - 0.5 ** (1.0 / nr)
        rnd_med = np.quantile(kr, q)
        ib = m[np.argmin(d["ratio"][m])]
        res["random"] = dict(n=len(kr), best=float(kr[0]), best_c2=d["c2"][ib].tolist(),
                             best_c3=d["c3"][ib].tolist(),
                             median_best_at_gp_budget=float(np.quantile(kr, 1 - 0.5 ** (1 / n_gp))))
        # ---------------- robustness of each method's best design
        for key in ("gp", "slsqp", "random"):
            mu, sd = robust(res[key]["best_c2"], res[key]["best_c3"], cat, rng)
            res[key]["robust_mu_ke"], res[key]["robust_sd_ke"] = mu, sd
        res["paper_best"] = PAPER_BEST[cat]
        out[cat] = res
        # ---------------- plot
        x = np.arange(1, n_gp + 1)
        ax.fill_between(x, gp_curves.min(0), gp_curves.max(0), color=C[0], alpha=0.18, lw=0)
        ax.plot(x, np.median(gp_curves, 0), color=C[0], label="GP-BO (3 seeds)")
        ax.plot(grid, sl_med, color=C[1], ls="--", label="SLSQP multi-start")
        ax.plot(nr, rnd_med, color=C[2], ls="-.", label="random search")
        ax.axhline(PAPER_BEST[cat], color=INK2, ls=":", lw=1.2, label="paper optimum")
        ax.set(xscale="log", yscale="log", xlabel="simulator calls", title=TITLE[cat],
               xlim=(10, 3e5))
        ax.set_ylim(0.004, 0.3)
    axes[0].set_ylabel("best KE ratio found (median)")
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(RES, f"inverse_design_curves.{ext}"), dpi=160)
    json.dump(out, open(os.path.join(RES, "inverse_design.json"), "w"), indent=1)

    print(f"{'category':12s} {'method':7s} {'sims':>7s} {'best KE':>9s} {'paper':>7s} "
          f"{'mu_KE 5%':>9s} {'sd':>7s}")
    for cat, r in out.items():
        for key, label in (("gp", "GP-BO"), ("slsqp", "SLSQP"), ("random", "random")):
            sims = r[key].get("sims", r[key].get("n"))
            print(f"{cat:12s} {label:7s} {sims:7d} {r[key]['best']:9.5f} {r['paper_best']:7.4f} "
                  f"{r[key]['robust_mu_ke']:9.4f} {r[key]['robust_sd_ke']:7.4f}")
        g = r["gp"]
        print(f"{'':12s} GP per seed {[round(v, 5) for v in g['best_per_seed']]}, sims to within "
              f"0.5% of final {g['sims_to_within_0p5pct_of_final']}; at GP budget ({g['sims']}) "
              f"median best: SLSQP {r['slsqp']['median_best_at_gp_budget']:.4f}, random "
              f"{r['random']['median_best_at_gp_budget']:.4f}")
        print(f"{'':12s} GP accuracy (log10 KE): prospective n={g['prospective']['n']} "
              f"MAE {g['prospective']['mae_log10']:.3f} R2 {g['prospective']['r2']:.2f} "
              f"Spearman {g['prospective']['spearman']:.2f}; random designs MAE "
              f"{g['global_test']['mae_log10']:.3f} R2 {g['global_test']['r2']:.2f}")
    print("saved -> experiments/results/inverse_design.json, inverse_design_curves.pdf")


if __name__ == "__main__":
    main()
