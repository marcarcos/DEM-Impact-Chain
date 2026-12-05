"""GP Bayesian optimization of the KE ratio (the team's Spring_GP_Colab.ipynb pipeline,
re-run on the verified fast_dem simulator so every number is reproducible from this repo).

Pipeline (same design choices as the notebook, smaller continuation budget):
  encoding   squared-slack map z in [0,1]^d -> admissible (c2, c3):
             c2 = -120 z[:k],  lower = a c2^2 + 1e-7 (a = 2/9, or 1/4 for hetero_excl),
             c3 = lower + (4000 - lower) z[k:]^2.  Every z is admissible, so the optimizer
             needs no constraint handling.  d = 2 (homo) or 8.
  stage 1    256 scrambled-Sobol designs, then ROUNDS1 rounds of 16 proposals.
             GP on log10 KE: Const * Matern(nu=3/2, ARD) + White, normalized y,
             hyperparameters refit every 5 rounds.  Candidate pool: 2048 uniform +
             4096 Gaussian moves around the 8 best designs (log-uniform scales).
             Half the batch by expected improvement, half by lowest GP mean.
  stage 2    REGIONS well-separated good designs (distance > 0.3) each get a local GP
             (Matern 5/2 on the 160 nearest points, scaled by a trust radius) and
             ROUNDS2 rounds of 7 proposals: minima of the GP mean (L-BFGS-B) + EI;
             the radius grows after 2 successes and shrinks after 3 failures.
All simulations use fast_dem at the verified tolerance 1e-12.

    python experiments/gp_bo.py --category hetero --seed 2026
"""
import argparse
import json
import os
import sys
import time
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "fast"))
RES = os.path.join(ROOT, "experiments", "results", "gp_bo")
os.makedirs(RES, exist_ok=True)


def dim(cat):
    return 2 if cat == "homo" else 8


def decode(z, cat):
    z = np.asarray(z, float)
    k = len(z) // 2
    c2 = -120.0 * z[:k]
    a = 0.25 if cat == "hetero_excl" else 2.0 / 9.0
    lower = a * c2 ** 2 + 1e-7
    c3 = lower + (4000.0 - lower) * z[k:] ** 2
    if k == 1:
        c2, c3 = np.repeat(c2, 4), np.repeat(c3, 4)
    return c2, c3


def encode(c2, c3, cat):
    if cat == "homo":
        c2, c3 = c2[:1], c3[:1]
    a = 0.25 if cat == "hetero_excl" else 2.0 / 9.0
    lower = a * c2 ** 2 + 1e-7
    return np.r_[-c2 / 120.0, np.sqrt(np.clip((c3 - lower) / (4000.0 - lower), 0, 1))]


def admissible(c2, c3, cat):
    ok = (c2 >= -120) & (c2 <= 0) & (c3 >= 0) & (c3 <= 4000) & (c3 > (2 / 9) * c2 ** 2)
    if cat == "hetero_excl":
        ok &= c2 ** 2 <= 4 * c3
    return bool(ok.all())


def fit_gp(X, y, kernel, alpha, optimize=True, maxiter=40):
    def opt(obj, theta, bounds):
        r = minimize(obj, theta, jac=True, bounds=bounds, method="L-BFGS-B",
                     options={"maxiter": maxiter, "ftol": 1e-8})
        return r.x, r.fun
    gp = GaussianProcessRegressor(kernel=kernel, alpha=alpha, normalize_y=True,
                                  optimizer=opt if optimize else None, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(X, y)
    return gp


def ei(mean, std, best, margin=0.0):
    g = best - mean - margin
    s = g / np.maximum(std, 1e-12)
    return g * norm.cdf(s) + std * norm.pdf(s)


class Evaluator:
    """Runs fast_dem on batches of z and logs every simulation in order."""
    def __init__(self, cat, path):
        import fast_dem as F
        self.F, self.cat, self.path = F, cat, path
        self.rows = []
        open(path, "w").close()

    def __call__(self, Z, phase, pred=None):
        Z = np.atleast_2d(Z)
        C = [decode(z, self.cat) for z in Z]
        c2 = np.array([c[0] for c in C]); c3 = np.array([c[1] for c in C])
        r = self.F.main_disorder_v2(c2, c3)
        y = np.log10(np.where(np.isfinite(r), r, 10.0))
        with open(self.path, "a") as f:
            for i in range(len(Z)):
                row = dict(n=len(self.rows) + 1, phase=phase, z=Z[i].tolist(), c2=c2[i].tolist(),
                           c3=c3[i].tolist(), ke=float(r[i]),
                           admissible=admissible(c2[i], c3[i], self.cat),
                           pred_log10=None if pred is None or pred[i] is None else float(pred[i]))
                self.rows.append(row)
                f.write(json.dumps(row) + "\n")
        return y


def stage1(ev, d, rng, seed, n_init, rounds, batch=16):
    X = qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(int(np.log2(n_init)))
    y = ev(X, "sobol")
    kernel = (ConstantKernel(1.0, (0.1, 10.0)) * Matern(np.full(d, 0.15), (0.004, 2.0), nu=1.5)
              + WhiteKernel(1e-5, (1e-8, 0.02)))
    length = 0.15
    for it in range(rounds):
        center = X[np.argmin(y)]
        if len(X) <= 384:
            ids = np.arange(len(X))
        else:
            ids = np.unique(np.r_[np.argsort(y)[:128],
                                  np.argsort(((X - center) ** 2).sum(1))[:128],
                                  rng.choice(len(X), 128, replace=False)])
        gp = fit_gp(X[ids], y[ids], kernel, 1e-9, optimize=(it % 5 == 0))
        kernel = gp.kernel_
        elite = X[np.argsort(y)[:8]]
        cen = elite[rng.integers(len(elite), size=4096)]
        sc = 10 ** rng.uniform(-3.2, np.log10(length), size=(4096, 1))
        pool = np.vstack([rng.random((2048, d)), np.clip(cen + rng.normal(size=(4096, d)) * sc, 0, 1)])
        pool = pool[cdist(pool, X).min(1) > 1e-6]
        mu, sd = gp.predict(pool, return_std=True)
        score = ei(mu, sd, y.min(), 0.002)
        idx = []
        for order in (np.argsort(-score), np.argsort(mu)):
            added = 0
            for j in order:
                if idx and np.linalg.norm(pool[idx] - pool[j], axis=1).min() < 0.005:
                    continue
                idx.append(int(j)); added += 1
                if added == (batch - 2) // 2:
                    break
        Z = [pool[j] for j in idx]
        P = [float(mu[j]) for j in idx]
        while len(Z) < batch:
            Z.append(rng.random(d)); P.append(None)
        prev = y.min()
        yn = ev(np.array(Z), f"s1_round{it + 1}", P)
        X, y = np.vstack([X, Z]), np.r_[y, yn]
        length = min(0.3, length * 1.12) if y.min() < prev - 0.01 else max(0.01, length * 0.93)
    return X, y


def gp_mean_grad(gp, x):
    """Mean and gradient of a Const*Matern(5/2) GP (normalized y) at x."""
    ls = np.asarray(gp.kernel_.k2.length_scale)
    amp = gp.kernel_.k1.constant_value
    delta = x - gp.X_train_
    r = np.sqrt(((delta / ls) ** 2).sum(1))
    e = np.exp(-np.sqrt(5) * r)
    k = amp * (1 + np.sqrt(5) * r + 5 / 3 * r ** 2) * e
    dk = -amp * 5 / 3 * (1 + np.sqrt(5) * r)[:, None] * e[:, None] * delta / ls ** 2
    ys = float(np.asarray(gp._y_train_std).item())
    return float(np.asarray(gp._y_train_mean).item() + ys * k @ gp.alpha_), ys * dk.T @ gp.alpha_


def stage2(ev, X, y, d, rng, regions, rounds, batch=7):
    seeds = []
    for j in np.argsort(y):
        if not seeds or min(np.linalg.norm(X[j] - X[s]) for s in seeds) > 0.3:
            seeds.append(j)
        if len(seeds) == regions:
            break
    states = []
    for s in seeds:
        c = X[s]
        Z = np.clip(c + rng.normal(size=(40, d)) * 0.04, 0, 1)
        yz = ev(Z, "s2_init")
        states.append(dict(X=np.vstack([c, Z]), y=np.r_[y[s], yz], radius=0.07, succ=0, fail=0))
    for it in range(rounds):
        for st in states:
            Xs, ys, rad = st["X"], st["y"], st["radius"]
            c = Xs[np.argmin(ys)]
            ids = np.argsort(np.linalg.norm(Xs - c, axis=1))[:160]
            kern = ConstantKernel(1.0, (0.01, 100.0)) * Matern(np.ones(d), (0.01, 30.0), nu=2.5)
            gp = fit_gp((Xs[ids] - c) / rad, ys[ids], kern, 1e-5, maxiter=25)
            bounds = list(zip(np.maximum(-1, -c / rad), np.minimum(1, (1 - c) / rad)))
            lo, hi = np.array(bounds).T
            props = []
            for j in range(4):
                x0 = np.zeros(d) if j == 0 else np.clip(rng.uniform(-0.6, 0.6, d), lo, hi)
                r = minimize(lambda v: gp_mean_grad(gp, v), x0, jac=True, method="L-BFGS-B",
                             bounds=bounds, options={"maxiter": 60})
                z = np.clip(c + rad * r.x, 0, 1)
                if np.linalg.norm(Xs - z, axis=1).min() > 1e-7 and \
                        (not props or min(np.linalg.norm(p - z) for p in props) > 1e-6):
                    props.append(z)
            pool = np.clip(c + rng.normal(size=(1600, d)) * rad * 0.45, 0, 1)
            mu, sd = gp.predict((pool - c) / rad, return_std=True)
            for j in np.argsort(-ei(mu, sd, ys.min())):
                if len(props) >= batch - 1:
                    break
                if np.linalg.norm(Xs - pool[j], axis=1).min() > 1e-9 and \
                        (not props or min(np.linalg.norm(p - pool[j]) for p in props) > 0.02 * rad):
                    props.append(pool[j])
            props = props[:batch - 1]
            while len(props) < batch:
                props.append(np.clip(c + rng.normal(size=d) * rad * 0.4, 0, 1))
            props = np.array(props)
            pred = gp.predict((props - c) / rad)
            prev = ys.min()
            yn = ev(props, f"s2_round{it + 1}", pred)
            st["X"], st["y"] = np.vstack([Xs, props]), np.r_[ys, yn]
            if st["y"].min() < prev - 1e-4:
                st["succ"] += 1; st["fail"] = 0
                if st["succ"] >= 2:
                    st["radius"] = min(0.2, rad * 1.4); st["succ"] = 0
            else:
                st["fail"] += 1; st["succ"] = 0
                if st["fail"] >= 3:
                    st["radius"] = max(2e-4, rad * 0.55); st["fail"] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", required=True, choices=["homo", "hetero", "hetero_excl"])
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-init", type=int, default=256)
    ap.add_argument("--rounds1", type=int, default=40)
    ap.add_argument("--regions", type=int, default=6)
    ap.add_argument("--rounds2", type=int, default=35)
    a = ap.parse_args()
    import numba
    numba.set_num_threads(1)
    tag = f"{a.category}_seed{a.seed}"
    ev = Evaluator(a.category, os.path.join(RES, f"{tag}.jsonl"))
    rng = np.random.default_rng(a.seed)
    d = dim(a.category)
    t = time.time()
    X, y = stage1(ev, d, rng, a.seed, a.n_init, a.rounds1)
    t1 = time.time() - t
    print(f"{tag}: stage 1 {len(y)} sims, best {10 ** y.min():.5f}, {t1:.0f}s", flush=True)
    stage2(ev, X, y, d, rng, a.regions, a.rounds2)
    rows = ev.rows
    best = min((r for r in rows if r["admissible"]), key=lambda r: r["ke"])
    summary = dict(category=a.category, seed=a.seed, sims=len(rows), stage1_sims=len(y),
                   best_ke=best["ke"], best_at=best["n"], best_c2=best["c2"], best_c3=best["c3"],
                   seconds=time.time() - t, stage1_seconds=t1,
                   n_inadmissible=sum(not r["admissible"] for r in rows))
    json.dump(summary, open(os.path.join(RES, f"{tag}_summary.json"), "w"), indent=1)
    print(f"{tag}: {len(rows)} sims, best {best['ke']:.5f} at sim {best['n']}, "
          f"{summary['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
