#!/usr/bin/env python3
"""Reproducible CPU benchmark of DEM SciPy and Numba implementations.

Optional:
    python benchmark_dem.py --threads 1 2 4 8 --sizes 64 256 1024 4096
    python benchmark_dem.py --scipy-samples 3 --repeats 5
    python benchmark_dem.py --skip-scipy

Requires numpy, numba, scipy, matplotlib and the repository files.
Outputs CSVs, plots and a summary in fast/benchmark_results/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np

import fast_dem as F
from generate_dataset import sample_design_space

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_test_designs(count: int, seed: int, use_dataset: bool):
    """Stable selection of admissible design parameters for every benchmark run."""
    rng = np.random.default_rng(seed)
    path = HERE / "dataset.npz"
    if use_dataset and path.exists():
        with np.load(path, allow_pickle=False) as d:
            valid = np.isfinite(d["ratio"]) & (d["status"] == 0)
            available = np.flatnonzero(valid)
            if len(available) < count:
                raise ValueError(f"Only {len(available)} valid designs available, need {count}")
            idx = rng.choice(available, count, replace=False)
            c2 = np.ascontiguousarray(d["c2"][idx], dtype=np.float64)
            c3 = np.ascontiguousarray(d["c3"][idx], dtype=np.float64)
        return c2, c3, f"dataset.npz (seed {seed}; {count} designs)"
    # Fallback: same sampler used to generate the repo dataset.
    cats = ["homo", "hetero", "hetero_excl"]
    sizes = [count // 3] * 3
    for i in range(count % 3):
        sizes[i] += 1
    rows = [sample_design_space(rng, n, name) for n, name in zip(sizes, cats) if n]
    return (np.ascontiguousarray(np.concatenate([r[0] for r in rows])),
            np.ascontiguousarray(np.concatenate([r[1] for r in rows])),
            f"paper-space sampler (seed {seed}; {count} designs)")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_numba(c2, c3, n, thread_count, repeats):
    """Only run pre-compiled code. Same inputs for all thread counts."""
    numba.set_num_threads(thread_count)
    # Short non-timed warmup also stabilizes Numba's thread pool for this setting.
    warm = np.asarray(F.main_disorder_v2(c2[: min(n, 2)], c3[: min(n, 2)]))
    if not np.isfinite(warm).all():
        raise RuntimeError("Numba warmup returned non-finite values")
    durations = []
    for _ in range(repeats):
        t0 = perf_counter()
        result, _, statuses = F.main_disorder_v2(c2[:n], c3[:n], return_info=True)
        sec = perf_counter() - t0
        if np.any(statuses != 0) or not np.isfinite(result).all():
            raise RuntimeError("Numba simulation failed during timed benchmark")
        durations.append(sec)
    med = statistics.median(durations)
    return {
        "method": "Numba", "threads": thread_count, "designs": n,
        "repeats": repeats, "median_seconds": round(med, 8),
        "min_seconds": round(min(durations), 8),
        "max_seconds": round(max(durations), 8),
        "designs_per_second": round(n / med, 3),
    }


def run_scipy(c2, c3, n):
    """Run original (unmodified) SciPy reference serially on identical designs."""
    from validate import _load_reference
    reference = _load_reference(str(ROOT / "scipy_ref"))
    numba.set_num_threads(1)
    rows = []
    t0 = perf_counter()
    for i in range(n):
        start = perf_counter()
        ref = float(reference(c2[i], c3[i]))
        elapsed = perf_counter() - start
        fast = float(F.main_disorder_v2(c2[i], c3[i]))
        if not np.isfinite(ref) or not np.isfinite(fast):
            raise RuntimeError(f"Non-finite value for SciPy comparison design {i}")
        rows.append({
            "design_index": i, "scipy_ke_ratio": ref, "numba_ke_ratio": fast,
            "relative_error": abs(fast - ref) / abs(ref) if ref else np.nan,
            "scipy_seconds": round(elapsed, 6),
        })
    total = perf_counter() - t0
    # Exclude the Numba validation calls from the SciPy timing.
    scipy_only_seconds = sum(row["scipy_seconds"] for row in rows)
    return rows, scipy_only_seconds, total


def plot_scaling(rows, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    sizes = sorted({r["designs"] for r in rows})
    for n in sizes:
        group = sorted((r for r in rows if r["designs"] == n), key=lambda r: r["threads"])
        ax.plot([r["threads"] for r in group],
                [r["designs_per_second"] for r in group], marker="o", label=f"{n} designs")
    ax.set(xlabel="Numba CPU threads", ylabel="Completed designs per second",
           title="CPU scaling of the Numba DEM simulator")
    ax.set_xticks(sorted({r["threads"] for r in rows}))
    ax.grid(alpha=0.3)
    ax.legend(title="Batch size")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4, 8],
                        help="Requested CPU thread counts (unavailable counts are skipped)")
    parser.add_argument("--sizes", nargs="+", type=int, default=[64, 256, 1024],
                        help="Designs per timed Numba batch")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--scipy-samples", type=int, default=3,
                        help="SciPy is slow: start with 2-3 designs")
    parser.add_argument("--skip-scipy", action="store_true")
    parser.add_argument("--generated", action="store_true", help="Sample fresh admissible designs instead of dataset.npz")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=HERE / "benchmark_results")
    args = parser.parse_args()

    if args.repeats < 1 or any(n < 1 for n in args.sizes) or args.scipy_samples < 0:
        parser.error("All batch sizes and repeats must be positive; scipy-samples must be >= 0")
    max_threads = numba.get_num_threads()
    threads = sorted({t for t in args.threads if 1 <= t <= max_threads})
    if not threads:
        parser.error(f"No requested thread counts available; Numba permits 1..{max_threads}")
    args.out.mkdir(parents=True, exist_ok=True)
    count = max([*args.sizes, args.scipy_samples, 2])
    c2, c3, source = load_test_designs(count, args.seed, not args.generated)

    hardware = {
        "system": platform.platform(), "cpu_description": platform.processor(),
        "logical_cpu_count": os.cpu_count(), "max_numba_threads": max_threads,
        "numpy": np.__version__, "numba": numba.__version__,
        "design_source": source, "seed": args.seed,
        "rtol": 1e-12, "atol": 1e-12,
        "method_note": "Numba cache and JIT compilation are warmed before timing. "
                       "SciPy is serial and recomputes its linear baseline for each design; "
                       "Numba batches and caches the linear baseline. These are "
                       "real pipeline throughput comparisons, not identical numerical workloads.",
    }
    (args.out / "hardware.json").write_text(json.dumps(hardware, indent=2), encoding="utf-8")

    print(f"Inputs: {source}")
    print(f"Available Numba threads: {max_threads}; testing {threads}")
    print("Warming JIT compilation and caching linear reference OUTSIDE the timed loop...")
    numba.set_num_threads(max(threads))
    F.main_disorder_v2(c2[:2], c3[:2])

    all_rows = []
    for n in sorted(set(args.sizes)):
        for t in threads:
            row = run_numba(c2, c3, n, t, args.repeats)
            all_rows.append(row)
            print(f"{n:5d} designs | {t:2d} threads | {row['designs_per_second']:8.1f} designs/s")
    write_csv(args.out / "numba_timings.csv", all_rows)
    plot_scaling(all_rows, args.out / "cpu_scaling.png")

    lines = ["DEM CPU BENCHMARK", f"Inputs: {source}",
             "Note: JIT compilation is excluded. NumPy/Numba versions and hardware in hardware.json.",
             "SciPy's original routine solves a linear reference per design; Numba caches that reference.",
             "Numba is batched/multithreaded; SciPy is serial. Speed ratios are end-to-end, not kernel-only.", ""]
    for n in sorted(set(args.sizes)):
        sub = sorted([r for r in all_rows if r["designs"] == n], key=lambda x: x["threads"])
        base = next((r for r in sub if r["threads"] == 1), None)
        if base is not None:
            fastest = max(sub, key=lambda r: r["designs_per_second"])
            scaling = fastest["designs_per_second"] / base["designs_per_second"]
            lines.append(f"Batch {n}: 1-thread {base['designs_per_second']:.1f}/s; "
                         f"best {fastest['threads']}-thread {fastest['designs_per_second']:.1f}/s "
                         f"({scaling:.2f}x CPU scaling)")

    if not args.skip_scipy and args.scipy_samples:
        print(f"\nRunning original SciPy on {args.scipy_samples} shared designs (slow)...")
        ref_rows, scipy_seconds, _ = run_scipy(c2, c3, args.scipy_samples)
        write_csv(args.out / "scipy_comparison.csv", ref_rows)
        n = args.scipy_samples
        # Numba on the same exact shared designs in 1 CPU thread, timed as a batch.
        numba_row = run_numba(c2, c3, n, 1, max(5, args.repeats))
        speedup = scipy_seconds / numba_row["median_seconds"]
        err = max(row["relative_error"] for row in ref_rows)
        lines.append("")
        lines.append(f"SciPy: {n} serial designs, {scipy_seconds:.3f} s total ({n/scipy_seconds:.3f}/s)")
        lines.append(f"Numba: same {n} designs, 1 thread, {numba_row['median_seconds']:.6f} s median")
        lines.append(f"End-to-end throughput speedup on same designs: {speedup:.1f}x")
        lines.append(f"Maximum relative KE-ratio difference vs SciPy: {err:.3g}")

    report = "\n".join(lines) + "\n"
    (args.out / "summary.txt").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Output directory: {args.out}")


if __name__ == "__main__":
    main()
