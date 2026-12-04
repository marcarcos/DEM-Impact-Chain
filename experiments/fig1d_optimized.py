"""Fig. 1d with OPTIMIZED baselines (paper protocol), instead of random dataset designs.

Paper (main text, Fig. 1d): "we generate sets of optimized designs by solving the
corresponding inverse-design problem from randomized initializations and retaining
solutions whose nominal (undisturbed) KE ratio falls within KE in [0.01, 0.03]. From
these solutions, we construct a set of 200 baseline samples per category such that their
nominal KE values are approximately uniformly distributed over [0.01, 0.03]."
Then 5 % perturbations, 100 Monte Carlo copies each.
Paper values: median mu_KE 0.105 / 0.067 / 0.050, P(mu_KE < 0.03) 0 % / 0 % / 9 %.

The paper used MATLAB fmincon (SQP-type, finite-difference gradients). Our analogue:
scipy SLSQP, forward finite differences, bounds c2 in [-120, 0], c3 in [0, 4000],
constraint c3 >= (2/9) c2^2 (hetero_excl: c2^2 <= 4 c3). Variables are scaled to [0, 1].
Optimization runs at tol 1e-10 (2.5x faster); every final design is re-evaluated at the
verified 1e-12 before it is used.

    python experiments/fig1d_optimized.py optimize --category hetero --starts 40
    python experiments/fig1d_optimized.py robust
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
RES = os.path.join(ROOT, "experiments", "results")
os.makedirs(RES, exist_ok=True)

C2_MAX, C3_MAX = 120.0, 4000.0
OPT_TOL = 1e-10
FD_STEP = 1e-3          # in scaled units: 0.12 in c2, 4 in c3 (sim noise ~1e-5 relative)
PAPER = {"homo": (0.105, 0.0), "hetero": (0.067, 0.0), "hetero_excl": (0.050, 9.0)}
PAPER_BEST = {"homo": 0.0117, "hetero": 0.0056, "hetero_excl": 0.0086}   # SI Table S1 / Sec. 2.1


def to_design(x, category):
    if category == "homo":
        u2, u3 = np.full(4, x[0]), np.full(4, x[1])
    else:
        u2, u3 = x[:4], x[4:]
    return -C2_MAX * u2, C3_MAX * u3


def to_x(c2, c3, category):
    if category == "homo":
        return np.array([-c2[0] / C2_MAX, c3[0] / C3_MAX])
    return np.concatenate([-c2 / C2_MAX, c3 / C3_MAX])


def constraints(category):
    n = 1 if category == "homo" else 4
    k = 0.9 if category == "hetero_excl" else 0.8   # (2/9)*120^2/4000 = 0.8; 120^2/(4*4000) = 0.9

    def g(x):
        return x[n:] - k * x[:n] ** 2 - 1e-6

    def dg(x):
        J = np.zeros((n, 2 * n))
        J[np.arange(n), np.arange(n)] = -2 * k * x[:n]
        J[np.arange(n), n + np.arange(n)] = 1.0
        return J
    return [{"type": "ineq", "fun": g, "jac": dg}]


def admissible(c2, c3, category):
    ok = (c2 >= -C2_MAX) & (c2 <= 0) & (c3 >= 0) & (c3 <= C3_MAX) & (c3 > (2 / 9) * c2 ** 2)
    if category == "hetero_excl":
        ok &= c2 ** 2 <= 4 * c3
    return bool(ok.all())


def _init_worker():
    import numba
    numba.set_num_threads(1)


def optimize_one(args):
    """One SLSQP run from a random admissible start. Returns a result dict."""
    category, seed, maxiter = args
    import fast_dem as F
    from generate_dataset import sample_design_space
    # independent start streams per category (seed s of homo != seed s of hetero)
    rng = np.random.default_rng([["homo", "hetero", "hetero_excl"].index(category), seed])
    c2s, c3s = sample_design_space(rng, 1, category)
    x0 = to_x(c2s[0], c3s[0], category)
    nfev = [0]

    def sim(X):
        P2, P3 = zip(*(to_design(x, category) for x in X))
        nfev[0] += len(X)
        r = F.main_disorder_v2(np.array(P2), np.array(P3), rtol=OPT_TOL, atol=OPT_TOL)
        return np.where(np.isfinite(r), r, 1.0)

    cache = {}

    def fun(x):
        key = x.tobytes()
        if key not in cache:
            cache[key] = sim(x[None])[0]
        return cache[key]

    def jac(x):
        f0 = fun(x)
        d = len(x)
        h = np.where(x + FD_STEP <= 1.0, FD_STEP, -FD_STEP)
        X = x[None] + np.diag(h)
        return (sim(X) - f0) / h

    t = time.time()
    res = minimize(fun, x0, jac=jac, method="SLSQP", bounds=[(0, 1)] * len(x0),
                   constraints=constraints(category),
                   options={"maxiter": maxiter, "ftol": 1e-9})
    c2, c3 = to_design(np.clip(res.x, 0, 1), category)
    ke12 = float(F.main_disorder_v2(c2, c3))            # verified tolerance
    ke0 = float(F.main_disorder_v2(c2s[0], c3s[0]))
    return dict(category=category, seed=seed, c2=c2.tolist(), c3=c3.tolist(),
                ke=ke12, ke_start=ke0, admissible=admissible(c2, c3, category),
                nit=int(res.nit), nfev=nfev[0], success=bool(res.success),
                message=str(res.message), seconds=time.time() - t)


def cmd_optimize(a):
    out = os.path.join(RES, f"fig1d_optima_{a.category}.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["seed"] for l in open(out)}
    seeds = [s for s in range(a.seed0, a.seed0 + a.starts) if s not in done]
    print(f"{a.category}: {len(seeds)} SLSQP starts ({len(done)} already in {out}), "
          f"{a.workers} workers", flush=True)
    t = time.time()
    with Pool(a.workers, initializer=_init_worker) as pool, open(out, "a") as f:
        for i, r in enumerate(pool.imap_unordered(optimize_one,
                                                  [(a.category, s, a.maxiter) for s in seeds])):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if (i + 1) % a.report == 0 or i + 1 == len(seeds):
                print(f"  {i + 1}/{len(seeds)}  {time.time() - t:7.0f}s  last: KE {r['ke_start']:.4f}"
                      f" -> {r['ke']:.5f}  nit {r['nit']}  nfev {r['nfev']}  {r['seconds']:.1f}s",
                      flush=True)


def load_optima(category):
    path = os.path.join(RES, f"fig1d_optima_{category}.jsonl")
    rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
    return [r for r in rows if r["admissible"] and np.isfinite(r["ke"])]


def cmd_summary(a):
    for cat in ("homo", "hetero", "hetero_excl"):
        rows = load_optima(cat)
        if not rows:
            continue
        ke = np.array([r["ke"] for r in rows])
        counts = np.histogram(ke, bins=np.linspace(0.01, 0.03, 5))[0]
        print(f"{cat:12s} n={len(ke):4d}  best {ke.min():.5f} (paper {PAPER_BEST[cat]})  "
              f"median {np.median(ke):.4f}  below 0.01: {(ke < 0.01).sum()}  "
              f"in [0.01,0.03] bins: {counts.tolist()}  above 0.03: {(ke > 0.03).sum()}  "
              f"mean time {np.mean([r['seconds'] for r in rows]):.1f}s")


def cmd_robust(a):
    import fast_dem as F
    from generate_dataset import perturb
    rng = np.random.default_rng(a.seed)
    edges = np.linspace(a.lo, a.hi, a.bins + 1)
    summary = {}
    for cat in ("homo", "hetero", "hetero_excl"):
        rows = load_optima(cat)
        ke = np.array([r["ke"] for r in rows])
        idx = np.flatnonzero((ke >= a.lo) & (ke <= a.hi))
        b = np.clip(np.digitize(ke[idx], edges) - 1, 0, a.bins - 1)
        counts = np.bincount(b, minlength=a.bins)
        # up to per_category/bins from each bin ("approximately uniform"); a sparse bin
        # contributes what it has, and the note says so
        want = a.per_category // a.bins
        takes = np.minimum(counts, want)
        sel = np.concatenate([rng.choice(idx[b == j], takes[j], replace=False)
                              for j in range(a.bins)]).astype(int)
        note = f"in-window bin counts {counts.tolist()} -> used {takes.tolist()} per bin"
        c2 = np.array([rows[i]["c2"] for i in sel])
        c3 = np.array([rows[i]["c3"] for i in sel])
        p2, p3 = perturb(rng, c2, c3, a.k, a.eps, homogeneous=(cat == "homo"))
        r = F.main_disorder_v2(p2, p3).reshape(len(sel), a.k)
        mu = np.nanmean(r, axis=1)
        summary[cat] = dict(
            n_optima=len(rows), n_in_window=int(len(idx)), n_baseline=int(len(sel)), note=note,
            best_optimum=float(ke.min()), paper_best=PAPER_BEST[cat],
            median_nominal=float(np.median(ke[sel])),
            median_mu_ke=float(np.median(mu)), p_mu_below=float(100 * (mu < a.hi).mean()),
            paper_median_mu_ke=PAPER[cat][0], paper_p_mu_below=PAPER[cat][1],
            n_nan=int(np.isnan(r).sum()),
            mu_ke=mu.tolist(), nominal=ke[sel].tolist())
    print(f"\nOPTIMIZED baselines (SLSQP multi-start), eps={a.eps}, k={a.k}, window [{a.lo}, {a.hi}]")
    print(f"{'category':12s} {'optima':>6s} {'in win':>6s} {'used':>5s} {'best':>8s} {'paper':>7s} "
          f"{'med mu_KE':>9s} {'paper':>6s} {'P<0.03':>7s} {'paper':>6s}")
    for cat, s in summary.items():
        print(f"{cat:12s} {s['n_optima']:6d} {s['n_in_window']:6d} {s['n_baseline']:5d} "
              f"{s['best_optimum']:8.5f} {s['paper_best']:7.4f} {s['median_mu_ke']:9.4f} "
              f"{s['paper_median_mu_ke']:6.3f} {s['p_mu_below']:6.1f}% {s['paper_p_mu_below']:5.0f}%")
        print(f"{'':12s} {s['note']}")
    out = os.path.join(RES, a.out)
    json.dump(dict(eps=a.eps, k=a.k, lo=a.lo, hi=a.hi, seed=a.seed, opt_tol=OPT_TOL,
                   fd_step=FD_STEP, categories=summary), open(out, "w"), indent=1)
    print(f"saved -> {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("optimize")
    o.add_argument("--category", required=True, choices=["homo", "hetero", "hetero_excl"])
    o.add_argument("--starts", type=int, default=20)
    o.add_argument("--seed0", type=int, default=0)
    o.add_argument("--maxiter", type=int, default=200)
    o.add_argument("--workers", type=int, default=os.cpu_count())
    o.add_argument("--report", type=int, default=5)
    sub.add_parser("summary")
    r = sub.add_parser("robust")
    r.add_argument("--lo", type=float, default=0.01)
    r.add_argument("--hi", type=float, default=0.03)
    r.add_argument("--bins", type=int, default=4)
    r.add_argument("--per-category", type=int, default=200)
    r.add_argument("--k", type=int, default=100)
    r.add_argument("--eps", type=float, default=0.05)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--out", default="fig1d_optimized.json")
    a = ap.parse_args()
    {"optimize": cmd_optimize, "summary": cmd_summary, "robust": cmd_robust}[a.cmd](a)


if __name__ == "__main__":
    main()
