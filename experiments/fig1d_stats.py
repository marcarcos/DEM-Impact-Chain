"""Bootstrap 95% CIs of the median mu_KE and pairwise Mann-Whitney tests for the
optimized-baseline Fig. 1d ensembles (experiments/results/fig1d_optimized.json)."""
import json, os
import numpy as np
from scipy.stats import mannwhitneyu
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "experiments/results/fig1d_optimized.json")))["categories"]
rng = np.random.default_rng(0)
out = {}
for c, v in d.items():
    mu = np.array(v["mu_ke"])
    meds = [np.median(rng.choice(mu, len(mu))) for _ in range(5000)]
    p = (mu < 0.03)
    out[c] = dict(median=float(np.median(mu)), ci=[float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))],
                  p_below=float(100 * p.mean()), n=len(mu))
    print(f"{c:12s} n={len(mu):3d} median {np.median(mu):.4f} 95% CI [{out[c]['ci'][0]:.4f}, {out[c]['ci'][1]:.4f}]  "
          f"paper {v['paper_median_mu_ke']}  P(<0.03) {p.mean()*100:.1f}%")
for a, b in (("homo", "hetero"), ("homo", "hetero_excl"), ("hetero", "hetero_excl")):
    s = mannwhitneyu(d[a]["mu_ke"], d[b]["mu_ke"])
    out[f"{a}_vs_{b}_mannwhitney_p"] = float(s.pvalue)
    print(f"Mann-Whitney {a} vs {b}: p = {s.pvalue:.2g}")
json.dump(out, open(os.path.join(ROOT, "experiments/results/fig1d_stats.json"), "w"), indent=1)
