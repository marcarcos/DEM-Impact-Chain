"""Ground truth for the 2-variable homogeneous problem: a dense grid over the admissible
(c2, c3) region (squared-slack coordinates of gp_bo.py), then Nelder-Mead polishing of the
10 best grid cells. Tells us how close each optimizer got to the global minimum.

    python experiments/homo_grid.py --n 300
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import fast_dem as F      # noqa: E402
import gp_bo              # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300)
a = ap.parse_args()
g = (np.arange(a.n) + 0.5) / a.n
Z = np.array([(u, v) for u in g for v in g])
C = [gp_bo.decode(z, "homo") for z in Z]
c2 = np.array([c[0] for c in C]); c3 = np.array([c[1] for c in C])
ke = F.main_disorder_v2(c2, c3)
print(f"grid {a.n}x{a.n} = {len(ke)} sims, NaN {np.isnan(ke).sum()}, "
      f"best cell {np.nanmin(ke):.5f} at c2={c2[np.nanargmin(ke), 0]:.3f} c3={c3[np.nanargmin(ke), 0]:.2f}")
print(f"fraction of grid with KE <= 0.03: {np.mean(ke <= 0.03):.4f}; <= 0.0117: {np.mean(ke <= 0.0117):.5f}")


def f(z):
    if np.any(z < 0) or np.any(z > 1):
        return 1.0
    return float(F.main_disorder_v2(*gp_bo.decode(z, "homo")))


polished = []
for i in np.argsort(ke)[:10]:
    r = minimize(f, Z[i], method="Nelder-Mead",
                 options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 400})
    p2, p3 = gp_bo.decode(r.x, "homo")
    polished.append(dict(start_ke=float(ke[i]), ke=float(r.fun), c2=float(p2[0]), c3=float(p3[0]),
                         admissible=gp_bo.admissible(p2, p3, "homo"),
                         r=float(p2[0] ** 2 / p3[0]), nfev=int(r.nfev)))
polished.sort(key=lambda p: p["ke"])
for p in polished[:5]:
    print(f"  polished {p['start_ke']:.5f} -> {p['ke']:.6f}  c2={p['c2']:.4f} c3={p['c3']:.3f} "
          f"r=c2^2/c3={p['r']:.3f} admissible={p['admissible']}")
np.savez_compressed(os.path.join(ROOT, "experiments", "results", "homo_grid.npz"),
                    z=Z, c2=c2[:, 0], c3=c3[:, 0], ke=ke)
json.dump(dict(n=a.n, best_cell=float(np.nanmin(ke)), polished=polished,
               frac_le_003=float(np.mean(ke <= 0.03))),
          open(os.path.join(ROOT, "experiments", "results", "homo_grid.json"), "w"), indent=1)
print("saved -> experiments/results/homo_grid.json")
