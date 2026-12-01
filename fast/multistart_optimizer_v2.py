#!/usr/bin/env python3
"""Independent multi-start DEM gradient-based baseline for DEM-Impact-Chain.

run:
    py fast/multistart_optimizer_v2.py --starts 2 --budget-per-start 60
    py fast/multistart_optimizer_v2.py --starts 8 --budget-per-start 150

Uses the existing fast_dem.py as-is; does NOT train or query a Gaussian Process.
Each forward evaluation of the nonlinear DEM counts toward the per-start budget,
including finite-difference gradient calculations and line searches.

Outputs to a new, timestamped fast/multistart_results/ folder:

To refine only the best design from a previous run:
    py fast/multistart_optimizer_v2.py --starts 1 --budget-per-start 1000 --maxiter 120 --resume-best "PATH_TO_PREVIOUS_RUN/best_design.json"

Files saved:
  evaluations.csv, starts.csv, best_design.json, summary.json, convergence.png

Dependencies: numpy, scipy, numba (for fast_dem), matplotlib.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import fast_dem as DEM

HERE = Path(__file__).resolve().parent
# Match the heterogeneous (4-family; 8-parameter) design space in Spring_GP_Colab.ipynb.
D = 8
ENERGY_MARGIN = 1e-7


class EvaluationBudgetReached(Exception):
    """Stop gracefully, preserving the best evaluated design so far."""


def decode(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map a normalized 8D point to feasible spring coefficients.

    This is the same squared-slack mapping used in the team's GP notebook.
    c2 in [-120, 0]; c3 in [0, 4000] and c3 > (2/9)*c2**2.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.shape != (D,) or not np.all(np.isfinite(z)):
        raise ValueError("Expected finite normalized vector of length 8")
    if np.any(z < -1e-9) or np.any(z > 1 + 1e-9):
        raise ValueError("Normalized design outside [0, 1]")
    z = np.clip(z, 0.0, 1.0)
    c2 = -120.0 * z[:4]
    lower = (2.0 / 9.0) * c2 ** 2 + ENERGY_MARGIN
    c3 = lower + (4000.0 - lower) * z[4:] ** 2
    if np.any(c3 <= (2.0 / 9.0) * c2 ** 2):
        raise ValueError("Design violates positive strain-energy constraint")
    return c2, c3


def csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, obj: object) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, indent=2, allow_nan=False)


def run(args: argparse.Namespace) -> None:
    if args.resume_best and args.starts != 1:
        raise ValueError("Use --starts 1 with --resume-best to refine only the saved design")
    if args.starts < 1 or args.starts & (args.starts - 1):
        raise ValueError("--starts must be a power of two (1, 2, 4, 8, ...), for Sobol sampling")
    if args.budget_per_start < 10:
        raise ValueError("--budget-per-start must be at least 10")
    if not (0.0 < args.fd_step < 0.1):
        raise ValueError("--fd-step must be between 0 and 0.1")

    import numba
    if args.threads:
        numba.set_num_threads(args.threads)

    if args.out:
        output = Path(args.out).resolve()
        output.mkdir(parents=True, exist_ok=False)
    else:
        base = HERE / "multistart_results"
        base.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = base / f"starts_{args.starts}_budget_{args.budget_per_start}_{stamp}"
        counter = 1
        while output.exists():
            output = base / f"starts_{args.starts}_budget_{args.budget_per_start}_{stamp}_{counter}"
            counter += 1
        output.mkdir()

    print(f"Results folder: {output}", flush=True)
    print("Initializing DEM / compiling Numba (not counted in benchmark budgets)...", flush=True)
    # A zero-coefficient linear reference is fixed across all candidate designs.
    # Use the same linear normalization as fast_dem.main_disorder_v2().
    linear_ke = DEM.linear_max_ke()
    warm_z = np.full(D, 0.5)
    warm_c2, warm_c3 = decode(warm_z)
    _, _, warm_status = DEM.batch_max_ke(warm_c2, warm_c3, rtol=args.rtol, atol=args.atol)
    if int(warm_status[0]) != 0:
        raise RuntimeError("DEM warm-up simulation failed")

    if args.resume_best:
        saved = json.loads(Path(args.resume_best).read_text(encoding="utf-8"))
        saved_z = np.asarray(saved["z"], dtype=float)
        decode(saved_z)  # validate saved point and its constraints
        starts = saved_z.reshape(1, D)
        print(f"Refining saved design; baseline = {100 * saved['ke_ratio']:.6f}%")
    else:
        starts = qmc.Sobol(d=D, scramble=True, seed=args.seed).random_base2(int(np.log2(args.starts)))
    bounds = [(0.0, 1.0)] * D
    evaluation_path = output / "evaluations.csv"
    fieldnames = ["global_eval", "start", "local_eval", "seconds_elapsed", "ke_ratio",
                  "ke_percent", "best_this_start", "integrator_steps", "z", "c2", "c3"]
    starts_rows: list[dict] = []
    global_history: list[dict] = []
    global_best: dict | None = None
    actual_dem_calls = 0
    t0 = perf_counter()

    with evaluation_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for start_i, z0 in enumerate(starts, 1):
            local_calls = 0
            local_best: dict | None = None
            start_ratio: float | None = None
            print(f"\nStart {start_i}/{args.starts}; budget {args.budget_per_start} DEM evaluations", flush=True)

            def objective(z: np.ndarray) -> float:
                nonlocal local_calls, actual_dem_calls, local_best, global_best, start_ratio
                if local_calls >= args.budget_per_start:
                    raise EvaluationBudgetReached()
                c2, c3 = decode(z)
                nonlinear_ke, integrator_steps, statuses = DEM.batch_max_ke(
                    c2, c3, rtol=args.rtol, atol=args.atol)
                local_calls += 1
                actual_dem_calls += 1
                status = int(statuses[0])
                ratio = float(nonlinear_ke[0]) / float(linear_ke)
                if status != 0 or not np.isfinite(ratio) or ratio <= 0:
                    raise RuntimeError(
                        f"DEM failed at start {start_i} / evaluation {local_calls}: "
                        f"status={status}, ratio={ratio}"
                    )
                if start_ratio is None:
                    start_ratio = ratio
                point = {"ke_ratio": ratio, "start": start_i,
                         "z": np.asarray(z, dtype=float).tolist(),
                         "c2": c2.tolist(), "c3": c3.tolist(),
                         "local_eval": local_calls, "global_eval": actual_dem_calls}
                if local_best is None or ratio < local_best["ke_ratio"]:
                    local_best = point
                    print(f"  eval {local_calls:>3}: best = {100 * ratio:.6f}%", flush=True)
                if global_best is None or ratio < global_best["ke_ratio"]:
                    global_best = point
                row = {"global_eval": actual_dem_calls, "start": start_i,
                       "local_eval": local_calls,
                       "seconds_elapsed": round(perf_counter() - t0, 4),
                       "ke_ratio": ratio, "ke_percent": 100 * ratio,
                       "best_this_start": local_best["ke_ratio"],
                       "integrator_steps": int(integrator_steps[0]),
                       "z": json.dumps(point["z"]),
                       "c2": json.dumps(point["c2"]),
                       "c3": json.dumps(point["c3"])}
                writer.writerow(row)
                file.flush()  # keep results even if interrupted
                global_history.append({"evaluation": actual_dem_calls,
                                       "best_ratio": global_best["ke_ratio"]})
                # Optimize log10 of KE ratio; ranking of designs stays unchanged.
                return float(np.log10(ratio))

            status_text = "unknown"
            solver_message = ""
            try:
                result = minimize(
                    objective, z0, method="L-BFGS-B", bounds=bounds,
                    options={"eps": args.fd_step,
                             "maxiter": args.maxiter,
                             "maxfun": args.budget_per_start,
                             "ftol": 1e-9, "gtol": 1e-5, "maxls": 20},
                )
                status_text = "converged" if result.success else "stopped"
                solver_message = str(result.message)
            except EvaluationBudgetReached:
                status_text = "budget_reached"
                solver_message = "Reached strict per-start DEM evaluation budget"

            assert local_best is not None
            summary_row = {
                "start": start_i, "initial_ratio": start_ratio,
                "initial_percent": 100 * start_ratio,
                "best_ratio": local_best["ke_ratio"],
                "best_percent": 100 * local_best["ke_ratio"],
                "improvement_factor": start_ratio / local_best["ke_ratio"],
                "evaluations": local_calls,
                "solver_status": status_text,
                "solver_message": solver_message,
                "best_c2": json.dumps(local_best["c2"]),
                "best_c3": json.dumps(local_best["c3"]),
            }
            starts_rows.append(summary_row)
            csv_write(output / "starts.csv", starts_rows)
            save_json(output / "best_design.json", global_best)
            print(f"  finished: initial={100*start_ratio:.6f}%, "
                  f"best={100*local_best['ke_ratio']:.6f}%, "
                  f"evaluations={local_calls}, status={status_text}", flush=True)

    assert global_best is not None
    summary = {
        "experiment": ("Warm-start direct-DEM L-BFGS-B refinement" if args.resume_best
                       else "Independent direct-DEM multi-start L-BFGS-B baseline"),
        "category": "heterogeneous (8 parameters, four families)",
        "objective": "minimize log10(KE ratio) of the validated Numba DEM",
        "reference": "fast_dem.linear_max_ke() (same as fast_dem.main_disorder_v2)",
        "start_sampling": ("saved best design (warm start, NOT independent)" if args.resume_best
                           else "scrambled Sobol; no GP warm starts or previously optimized designs"),
        "resume_best_path": str(Path(args.resume_best).resolve()) if args.resume_best else None,
        "starts": args.starts, "seed": args.seed,
        "per_start_budget": args.budget_per_start,
        "finite_difference_absolute_step": args.fd_step,
        "maxiter": args.maxiter,
        "rtol": args.rtol, "atol": args.atol,
        "requested_numba_threads": args.threads,
        "total_dem_evaluations": actual_dem_calls,
        "wall_seconds_excluding_warmup": round(perf_counter() - t0, 3),
        "best_ke_ratio": global_best["ke_ratio"],
        "best_ke_percent": 100 * global_best["ke_ratio"],
        "best_start": global_best["start"],
        "note": "This does not prove a global minimum. Fair comparison to GP requires a matched DEM evaluation budget and re-evaluation with the same DEM solver.",
    }
    save_json(output / "summary.json", summary)

    values = np.array([x["best_ratio"] for x in global_history])
    indices = np.array([x["evaluation"] for x in global_history])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.step(indices, 100 * values, where="post")
    ax.set(xlabel="Cumulative nonlinear DEM evaluations (all starts)",
           ylabel="Best-so-far KE ratio (%)",
           title="Multi-start L-BFGS-B direct DEM optimization")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "convergence.png", dpi=160)
    plt.close(fig)
    print(f"\nBEST: {100*global_best['ke_ratio']:.8f}% "
          f"({actual_dem_calls} DEM calls across {args.starts} starts)")
    print(f"Saved: {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--starts", type=int, default=2,
                        help="Sobol initial points, power of two; default 2 for a smoke test")
    parser.add_argument("--budget-per-start", type=int, default=60,
                        help="Strict nonlinear DEM evaluation budget per start")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume-best", type=str, default=None,
                        help="Path to previous best_design.json; use with --starts 1")
    parser.add_argument("--fd-step", type=float, default=0.003,
                        help="Absolute step in normalized parameter space for finite differences")
    parser.add_argument("--maxiter", type=int, default=40)
    parser.add_argument("--threads", type=int, default=1,
                        help="Numba threads; 1 is usually appropriate for single-design evaluations")
    parser.add_argument("--rtol", type=float, default=1e-12)
    parser.add_argument("--atol", type=float, default=1e-12)
    parser.add_argument("--out", type=str, default=None,
                        help="Optional new, nonexistent results directory")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
