"""Why do our heterogeneous and bistability-free ensembles tie (Section 4)?
For every in-window SLSQP optimum (nominal KE in [0.01, 0.03]) of the heterogeneous
category, recompute mu_KE (100 copies, eps = 5 %) and split by how many families are
bistable (r = c2^2/c3 > 4). Same for the bistability-free category for reference."""
import json, os, sys
import numpy as np
from scipy.stats import mannwhitneyu
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
import fast_dem as F
from generate_dataset import perturb
rng = np.random.default_rng(3)
out = {}
for cat in ("hetero", "hetero_excl"):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, f"experiments/results/fig1d_optima_{cat}.jsonl"))]
    rows = [r for r in rows if r["admissible"] and 0.01 <= r["ke"] <= 0.03]
    c2 = np.array([r["c2"] for r in rows]); c3 = np.array([r["c3"] for r in rows])
    r_ = c2 ** 2 / c3
    p2, p3 = perturb(rng, c2, c3, 100, 0.05, homogeneous=False)
    mu = np.nanmean(F.main_disorder_v2(p2, p3).reshape(len(rows), 100), axis=1)
    nb = (r_ > 4).sum(1)
    res = dict(n=len(rows), median_mu=float(np.median(mu)), groups={})
    print(f"\n{cat}: n={len(rows)}, median mu_KE {np.median(mu):.4f}")
    for k in sorted(set(nb)):
        m = nb == k
        res["groups"][int(k)] = dict(n=int(m.sum()), median_mu=float(np.median(mu[m])),
                                     median_nominal=float(np.median([rows[i]["ke"] for i in np.flatnonzero(m)])),
                                     p_below=float(100 * (mu[m] < 0.03).mean()))
        print(f"  {k} bistable families: n={m.sum():3d}  median mu_KE {np.median(mu[m]):.4f}  "
              f"median nominal {res['groups'][int(k)]['median_nominal']:.4f}  P(mu<0.03) {100*(mu[m]<0.03).mean():.0f}%")
    if cat == "hetero" and (nb == 0).any() and (nb > 0).any():
        p = mannwhitneyu(mu[nb == 0], mu[nb > 0]).pvalue
        res["mw_p_none_vs_any"] = float(p)
        res["any_bistable"] = dict(n=int((nb > 0).sum()), median_mu=float(np.median(mu[nb > 0])),
                                   p_below=float(100 * (mu[nb > 0] < 0.03).mean()))
        print(f"  any bistable family: n={(nb > 0).sum()}  median mu_KE {np.median(mu[nb > 0]):.4f}  "
              f"P(mu<0.03) {100 * (mu[nb > 0] < 0.03).mean():.0f}%")
        print(f"  none vs any bistable: Mann-Whitney p = {p:.2g}")
    fam = ["A", "B", "C", "D"]
    res["share_bistable_by_family"] = {f: float((r_[:, j] > 4).mean()) for j, f in enumerate(fam)}
    print("  share of designs with a bistable family:", {f: round(v, 2) for f, v in res["share_bistable_by_family"].items()})
    out[cat] = res
json.dump(out, open(os.path.join(ROOT, "experiments/results/fig1d_bistability_split.json"), "w"), indent=1)
