"""Re-simulate the 15 archived designs hard-coded in DEM_All_Models.ipynb (Zhang, Dec 2026)
with the verified fast_dem solver (tol 1e-12), check admissibility, and measure robustness
(mean/sd of KE over 500 copies at eps = 5 %, paper Eq. 4).  Notebook values are its own
'verified_percent' claims; ours are recomputed here."""
import json, os, re, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
import fast_dem as F
from generate_dataset import perturb

nb = json.load(open(os.path.join(ROOT, "DEM_All_Models.ipynb")))
s = "".join(nb["cells"][3]["source"])
i = s.index("{", s.index("ARCHIVED = ")); depth = 0
for j in range(i, len(s)):
    depth += {"{": 1, "}": -1}.get(s[j], 0)
    if depth == 0:
        break
ARCH = eval(s[i:j + 1])
CAT = {"homogeneous": "homo", "heterogeneous": "hetero", "nonbistable": "hetero_excl"}
PAPER = {"homogeneous": 0.0117, "heterogeneous": 0.0056, "nonbistable": 0.0086}
OURS = json.load(open(os.path.join(ROOT, "experiments/results/inverse_design.json")))

rng = np.random.default_rng(11)
rows = []
for method, table in ARCH.items():
    for cat, d in table.items():
        c2, c3 = np.array(d["c2"]), np.array(d["c3"])
        r = c2 ** 2 / c3
        adm = bool(np.all((c2 >= -120) & (c2 <= 0) & (c3 >= 0) & (c3 <= 4000) & (c3 > (2 / 9) * c2 ** 2)))
        if cat == "nonbistable":
            adm &= bool(np.all(r <= 4))
        ke = float(F.main_disorder_v2(c2, c3))
        p2, p3 = perturb(rng, c2[None], c3[None], 500, 0.05, homogeneous=(cat == "homogeneous"))
        k = F.main_disorder_v2(p2, p3)
        rows.append(dict(method=method, category=cat, notebook_ke=d["verified_percent"] / 100, ke=ke,
                         rel_diff=ke / (d["verified_percent"] / 100) - 1, admissible=adm,
                         r=r.round(3).tolist(), mu5=float(np.nanmean(k)), sd5=float(np.nanstd(k)),
                         paper=PAPER[cat], ours_gpbo=OURS[CAT[cat]]["gp"]["best"],
                         ours_gpbo_mu5=OURS[CAT[cat]]["gp"]["robust_mu_ke"]))
print(f"{'method':20s} {'category':13s} {'notebook':>9s} {'fast_dem':>9s} {'rel diff':>9s} {'adm':>4s} "
      f"{'mu_KE 5%':>8s} {'sd':>6s}   r per family")
for r in rows:
    print(f"{r['method']:20s} {r['category']:13s} {r['notebook_ke']:9.6f} {r['ke']:9.6f} {r['rel_diff']:9.1e} "
          f"{str(r['admissible'])[0]:>4s} {r['mu5']:8.4f} {r['sd5']:6.4f}   {r['r']}")
print("\nreference: paper optimum / our GP-BO best (mu_KE 5%)")
for cat in PAPER:
    o = OURS[CAT[cat]]
    print(f"  {cat:13s} paper {PAPER[cat]:.4f}   GP-BO {o['gp']['best']:.5f} ({o['gp']['robust_mu_ke']:.4f})"
          f"   SLSQP {o['slsqp']['best']:.5f} ({o['slsqp']['robust_mu_ke']:.4f})")
json.dump(rows, open(os.path.join(ROOT, "experiments/results/all_models_archive_check.json"), "w"), indent=1)
