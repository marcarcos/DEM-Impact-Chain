"""Independent cross-check of the best archived DEM_All_Models.ipynb designs with the
line-by-line scipy port of the MATLAB code (scipy_ref/main_disorder_v2.py)."""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scipy_ref"))
import numpy as np
from main_disorder_v2 import main_disorder_v2 as scipy_md
rows = json.load(open(os.path.join(ROOT, "experiments/results/all_models_archive_check.json")))
nb = json.load(open(os.path.join(ROOT, "DEM_All_Models.ipynb")))
s = "".join(nb["cells"][3]["source"]); i = s.index("{", s.index("ARCHIVED = ")); d = 0
for j in range(i, len(s)):
    d += {"{": 1, "}": -1}.get(s[j], 0)
    if d == 0: break
ARCH = eval(s[i:j + 1])
pick = [("first_gp", "homogeneous"), ("sensitivity_minimax", "heterogeneous"), ("rbf", "heterogeneous"),
        ("rbf", "nonbistable"), ("gp_minimax", "nonbistable")]
out = []
for m, c in pick:
    a = ARCH[m][c]
    ke = float(scipy_md(np.array(a["c2"]), np.array(a["c3"])))
    fast = next(r["ke"] for r in rows if r["method"] == m and r["category"] == c)
    out.append(dict(method=m, category=c, scipy=ke, fast=fast, notebook=a["verified_percent"] / 100))
    print(f"{m:20s} {c:13s} scipy {ke:.7f}  fast_dem {fast:.7f}  notebook {a['verified_percent']/100:.7f}  "
          f"scipy/fast-1 {ke/fast-1:+.1e}", flush=True)
json.dump(out, open(os.path.join(ROOT, "experiments/results/all_models_scipy_check.json"), "w"), indent=1)
