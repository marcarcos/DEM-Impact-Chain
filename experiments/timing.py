"""Wall-clock cost of one KE-ratio evaluation: scipy port vs fast_dem (this machine).
MATLAB code timed separately under GNU Octave (see timing_octave.log)."""
import json, os, sys, time, platform
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast")); sys.path.insert(0, os.path.join(ROOT, "scipy_ref"))
import fast_dem as F
from generate_dataset import sample_design_space
from main_disorder_v2 import main_disorder_v2 as scipy_md
c2, c3 = np.array([-70., -100, -5, -35]), np.array([1200., 2000, 1500, 3000])
t = time.time(); r_s = scipy_md(c2, c3); ts = time.time() - t
F.main_disorder_v2(c2, c3)
t = time.time(); r_f = F.main_disorder_v2(c2, c3); tf1 = time.time() - t
rng = np.random.default_rng(0); B2, B3 = sample_design_space(rng, 2000, "hetero")
t = time.time(); F.main_disorder_v2(B2, B3); tb = time.time() - t
out = dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(),
           scipy_seconds_one=ts, fast_seconds_one=tf1, fast_batch_per_s=2000 / tb,
           ke_scipy=float(r_s), ke_fast=float(r_f))
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "experiments", "results", "timing.json"), "w"), indent=1)
