#!/usr/bin/env python3
"""Run a fresh, direct-DEM multi-start L-BFGS-B experiment and plot the results.

run:
    py fast/run_gradient_experiment.py

Requires numpy, scipy, matplotlib, numba, and the repo's existing fast_dem.py.
No trained GP, old experiment folders, or previous scripts are required.
No measured KE ratios are hardcoded. Output is a NEW timestamped folder in
fast/gradient_experiments/, containing CSV/JSON logs and three PNG graphs.

Graphs:
  01_iterations.png  Actual accepted L-BFGS-B iterations of the best start
  02_all_starts.png   Best evaluated KE ratio reached from each starting point
  03_dem_evaluations.png  All tried designs vs best so far for the best start

Scientific setup (as in the team's heterogeneous design search):
  8-dimensional design, four c2 and four c3 coefficients; 20-spring DEM;
  feasible bounds and positive strain energy imposed by a normalized mapping.
  The optimizer minimizes log10(KE ratio) with finite-difference gradients.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

import fast_dem as dem  # existing simulator; never modified

HERE = Path(__file__).resolve().parent
# Physical/optimization settings, NOT experimental results.
DIM = 8
C2_BOUND = 120.0
C3_BOUND = 4000.0
ENERGY_MARGIN = 1e-7


class BudgetReached(Exception):
    pass


def coefficients(z):
    """Same heterogeneous, squared-slack feasible mapping as the team's GP search."""
    z = np.asarray(z, dtype=float)
    if z.shape != (DIM,) or not np.all(np.isfinite(z)):
        raise ValueError("Expected eight finite optimization parameters")
    if np.any(z < -1e-10) or np.any(z > 1.0 + 1e-10):
        raise ValueError("Normalized parameters must be in [0, 1]")
    z = np.clip(z, 0.0, 1.0)
    c2 = -C2_BOUND * z[:4]
    low = (2.0 / 9.0) * c2**2 + ENERGY_MARGIN
    c3 = low + (C3_BOUND - low) * z[4:]**2
    if np.any(c3 <= (2.0 / 9.0) * c2**2):
        raise RuntimeError("Generated an invalid spring design")
    return c2, c3


def save_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def save_chart(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_results(out, starts_rows, evaluations, iterations):
    # Derive both the best start and all plotted measurements from THIS run.
    best_start = min(starts_rows, key=lambda x: x["best_ke_ratio"])["start"]
    trial = [x for x in evaluations if x["start"] == best_start]
    accepted = sorted((x for x in iterations if x["start"] == best_start),
                      key=lambda x: x["iteration"])

    # 1: Real L-BFGS-B iterations: callback is invoked for accepted parameter updates,
    # NOT for finite-difference probes or line-search trial evaluations.
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.plot([x["iteration"] for x in accepted],
            [100 * x["ke_ratio"] for x in accepted], marker="o", markersize=3.4)
    ax.set(xlabel="L-BFGS-B iteration", ylabel="KE ratio (%)",
           title=f"Accepted optimization iterations — Start {best_start}")
    ax.grid(alpha=0.2)
    save_chart(fig, out / "01_iterations.png")

    # 2: Compare independently optimized starts. Do not mix in later refinement runs.
    starts_sorted = sorted(starts_rows, key=lambda x: x["start"])
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    bars = ax.bar([str(x["start"]) for x in starts_sorted],
                  [100 * x["best_ke_ratio"] for x in starts_sorted])
    for bar, row in zip(bars, starts_sorted):
        number = 100 * row["best_ke_ratio"]
        ax.annotate(f"{number:.3f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set(xlabel="Starting configuration", ylabel="Best KE ratio (%)",
           title="Result of each independent start")
    ax.set_ylim(bottom=0, top=max(100 * x["best_ke_ratio"] for x in starts_sorted) * 1.22)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    save_chart(fig, out / "02_all_starts.png")

    # 3: Every DEM evaluation, including gradient probes and line-search trials,
    # contrasted with the monotonically improving best-observed KE ratio.
    xs = [x["local_eval"] for x in trial]
    ys = np.array([100 * x["ke_ratio"] for x in trial])
    best_so_far = np.minimum.accumulate(ys)
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    ax.scatter(xs, ys, s=10, alpha=0.3, label="Tested designs")
    ax.step(xs, best_so_far, where="post", linewidth=1.8, label="Best so far")
    # The KE ratio of trial designs often spans several orders of magnitude.
    # A log y-axis keeps both the probes and actual improvements readable.
    if ys.max() / ys.min() > 12:
        ax.set_yscale("log")
        ylabel = "KE ratio (%) — log scale"
    else:
        ylabel = "KE ratio (%)"
    ax.set(xlabel="DEM evaluation", ylabel=ylabel,
           title=f"Evaluated spring designs — Start {best_start}")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    save_chart(fig, out / "03_dem_evaluations.png")
    return best_start


def run(args):
    if args.starts < 1 or args.starts & (args.starts - 1):
        raise ValueError("--starts must be a power of 2 for Sobol sampling")
    if args.budget < DIM + 2:
        raise ValueError("--budget is too small for an eight-parameter gradient")
    if not (0 < args.fd_step < 0.1):
        raise ValueError("--fd-step must be between 0 and 0.1")

    import numba
    numba.set_num_threads(args.threads)

    root = HERE / "gradient_experiments"
    root.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = root / timestamp
    counter = 1
    while out.exists():
        out = root / f"{timestamp}_{counter}"
        counter += 1
    out.mkdir()

    # This is the SAME shared reference used by the original fast_dem.py API.
    # The warm-up and linear reference are not charged to the candidate budget.
    print("Compiling DEM...", flush=True)
    denominator = float(dem.linear_max_ke())
    if not np.isfinite(denominator) or denominator <= 0:
        raise RuntimeError("Invalid linear DEM reference")
    c2, c3 = coefficients(np.full(DIM, 0.5))
    _, _, warm_status = dem.batch_max_ke(c2, c3, rtol=args.rtol, atol=args.atol)
    if int(warm_status[0]) != 0:
        raise RuntimeError("DEM warm-up failed")

    sample = qmc.Sobol(d=DIM, scramble=True, seed=args.seed)
    initial_points = sample.random_base2(int(np.log2(args.starts)))

    evaluations = []
    iterations = []
    starts_rows = []
    best_design = None
    started_at = perf_counter()
    eval_fields = ["start", "local_eval", "global_eval", "ke_ratio", "z", "c2", "c3"]
    iteration_fields = ["start", "iteration", "local_eval", "ke_ratio", "best_evaluated_ke_ratio", "z"]
    start_fields = ["start", "initial_ke_ratio", "best_ke_ratio", "evaluations", "iterations", "status", "message"]
    global_eval = 0

    # Create logs before running so incomplete runs still have a recognizable directory.
    for path, fields in [(out / "evaluations.csv", eval_fields),
                         (out / "iterations.csv", iteration_fields),
                         (out / "starts.csv", start_fields)]:
        save_csv(path, [], fields)

    for start_num, z0 in enumerate(initial_points, 1):
        local_eval = 0
        local_best = None
        initial_ratio = None
        trial_points = []
        status = "unknown"
        message = ""
        accepted_count = 0
        print(f"Start {start_num}/{args.starts}", flush=True)

        def evaluate(z):
            nonlocal local_eval, global_eval, local_best, initial_ratio, best_design
            if local_eval >= args.budget:
                raise BudgetReached()
            c2, c3 = coefficients(z)
            peak_ke, _, state = dem.batch_max_ke(c2, c3, rtol=args.rtol, atol=args.atol)
            if int(state[0]) != 0:
                raise RuntimeError(f"DEM integrator failed in start {start_num}, evaluation {local_eval + 1}")
            ratio = float(peak_ke[0]) / denominator
            if not np.isfinite(ratio) or ratio <= 0:
                raise RuntimeError(f"Invalid KE ratio in start {start_num}, evaluation {local_eval + 1}")
            local_eval += 1
            global_eval += 1
            if initial_ratio is None:
                initial_ratio = ratio
            row = {
                "start": start_num, "local_eval": local_eval, "global_eval": global_eval,
                "ke_ratio": ratio, "z": json.dumps(np.asarray(z).tolist()),
                "c2": json.dumps(c2.tolist()), "c3": json.dumps(c3.tolist()),
            }
            evaluations.append(row)
            trial_points.append((np.asarray(z).copy(), ratio, local_eval))
            if local_best is None or ratio < local_best["ke_ratio"]:
                local_best = {"ke_ratio": ratio, "z": np.asarray(z).tolist(),
                              "c2": c2.tolist(), "c3": c3.tolist(),
                              "start": start_num, "local_eval": local_eval}
            if best_design is None or ratio < best_design["ke_ratio"]:
                best_design = dict(local_best)
            # Log every real forward DEM call, not just accepted optimizer updates.
            with (out / "evaluations.csv").open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, eval_fields)
                writer.writerow(row)
            return np.log10(ratio)

        def on_iteration(xk):
            nonlocal accepted_count
            # Find KE at the actual accepted iterate among ALREADY evaluated designs.
            # Calling DEM from here would bias the DEM evaluation budget.
            x = np.asarray(xk, dtype=float)
            close = [(ratio, at_eval) for evaluated_z, ratio, at_eval in trial_points
                     if np.max(np.abs(evaluated_z - x)) < 1e-9]
            if not close:
                raise RuntimeError("Accepted L-BFGS-B point was not among evaluated designs")
            ratio, at_eval = close[-1]
            accepted_count += 1
            row = {"start": start_num, "iteration": accepted_count,
                   "local_eval": at_eval, "ke_ratio": ratio,
                   "best_evaluated_ke_ratio": local_best["ke_ratio"],
                   "z": json.dumps(x.tolist())}
            iterations.append(row)
            with (out / "iterations.csv").open("a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, iteration_fields).writerow(row)

        try:
            result = minimize(
                evaluate, z0, method="L-BFGS-B",
                bounds=[(0.0, 1.0)] * DIM,
                callback=on_iteration,
                options={"eps": args.fd_step, "maxiter": args.maxiter,
                         "maxfun": args.budget, "ftol": 1e-9,
                         "gtol": 1e-5, "maxls": 20},
            )
            status = "converged" if result.success else "stopped"
            message = str(result.message)
        except BudgetReached:
            status, message = "budget_reached", "DEM evaluation budget reached"

        if initial_ratio is None or local_best is None:
            raise RuntimeError("No successful DEM evaluations")
        # Count the starting configuration as iteration zero; no extra DEM call.
        first = trial_points[0]
        zero_row = {"start": start_num, "iteration": 0, "local_eval": 1,
                    "ke_ratio": first[1], "best_evaluated_ke_ratio": first[1],
                    "z": json.dumps(first[0].tolist())}
        iterations.append(zero_row)
        # Rewrite once to put iteration 0 before iterations 1..N in the actual CSV.
        save_csv(out / "iterations.csv",
                 sorted(iterations, key=lambda x: (x["start"], x["iteration"])), iteration_fields)
        starts_rows.append({"start": start_num, "initial_ke_ratio": initial_ratio,
                           "best_ke_ratio": local_best["ke_ratio"],
                           "evaluations": local_eval, "iterations": accepted_count,
                           "status": status, "message": message})
        save_csv(out / "starts.csv", starts_rows, start_fields)
        save_json(out / "best_design.json", best_design)
        print(f"  initial {100*initial_ratio:.4f}%, best {100*local_best['ke_ratio']:.4f}%, "
              f"iterations {accepted_count}, DEM evaluations {local_eval} ({status})", flush=True)

    best_start = plot_results(out, starts_rows, evaluations, iterations)
    summary = {
        "algorithm": "direct DEM L-BFGS-B; numeric finite-difference gradients",
        "design": "heterogeneous; 8 variables; 4 spring families",
        "starts": args.starts, "seed": args.seed, "budget_per_start": args.budget,
        "maxiter": args.maxiter, "fd_step": args.fd_step, "rtol": args.rtol,
        "atol": args.atol, "numba_threads": args.threads,
        "total_dem_evaluations": global_eval,
        "elapsed_seconds_excluding_warmup": round(perf_counter() - started_at, 3),
        "best_start": best_start, "best_ke_ratio": best_design["ke_ratio"],
        "best_ke_percent": 100 * best_design["ke_ratio"],
    }
    save_json(out / "summary.json", summary)
    print(f"\nBest KE ratio: {summary['best_ke_percent']:.6f}%")
    print(f"Saved PNGs and CSVs: {out}")


def main():
    p = argparse.ArgumentParser(description="Run and graph multi-start direct DEM optimization")
    p.add_argument("--starts", type=int, default=8)
    p.add_argument("--budget", type=int, default=500, help="DEM evaluations per start")
    p.add_argument("--maxiter", type=int, default=40, help="L-BFGS-B iterations per start")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fd-step", type=float, default=0.003)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--rtol", type=float, default=1e-12)
    p.add_argument("--atol", type=float, default=1e-12)
    run(p.parse_args())


if __name__ == "__main__":
    main()
