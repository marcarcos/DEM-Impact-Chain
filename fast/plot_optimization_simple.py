#!/usr/bin/env python3
"""Generate simple, separate optimization plots from CSV/JSON run results.

run:
    py fast/plot_optimization_simple.py

Reads existing runs from fast/multistart_results/; runs NO simulations.
The plotted values are all loaded/calculated from evaluations.csv, starts.csv,
summary.json and best_design.json. There are no hardcoded experimental values.

Optional:
    py fast/plot_optimization_simple.py --main "PATH_TO_MAIN_RUN_FOLDER"
    py fast/plot_optimization_simple.py --main "..." --refine "PATH_TO_REFINEMENT_FOLDER"
"""
from __future__ import annotations

import argparse
import csv
import json
import ntpath
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REQUIRED = ("summary.json", "starts.csv", "evaluations.csv", "best_design.json")


def read_json(path: Path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_run(folder: Path):
    if not all((folder / p).is_file() for p in REQUIRED):
        raise ValueError(f"Missing results files in {folder}")
    summary = read_json(folder / "summary.json")
    evaluations = read_csv(folder / "evaluations.csv")
    starts = read_csv(folder / "starts.csv")
    best = read_json(folder / "best_design.json")
    if not evaluations or not starts:
        raise ValueError(f"Empty result CSV in {folder}")

    ratio_values = np.array([float(r["ke_ratio"]) for r in evaluations])
    if not np.isfinite(ratio_values).all() or np.any(ratio_values <= 0):
        raise ValueError(f"Invalid KE ratios in {folder}")
    actual_best = float(ratio_values.min())
    for label, saved_best in (("summary", summary["best_ke_ratio"]),
                              ("best_design", best["ke_ratio"])):
        if not np.isclose(actual_best, float(saved_best), rtol=1e-9, atol=1e-12):
            raise ValueError(f"{label} best KE ratio disagrees with CSV in {folder}")
    if len(evaluations) != int(summary["total_dem_evaluations"]):
        raise ValueError(f"Number of evaluations disagrees with summary in {folder}")

    for row in starts:
        key = int(row["start"])
        rows = [r for r in evaluations if int(r["start"]) == key]
        if not rows:
            raise ValueError(f"Start {key} has no evaluations in {folder}")
        if not np.isclose(min(float(r["ke_ratio"]) for r in rows),
                          float(row["best_ratio"]), rtol=1e-9, atol=1e-12):
            raise ValueError(f"Start {key} result disagrees with CSV in {folder}")
    return {"dir": folder, "summary": summary, "evaluations": evaluations,
            "starts": starts, "best": best, "actual_best": actual_best}


def find_runs(results_dir: Path):
    return [load_run(p.parent) for p in results_dir.rglob("summary.json")
            if all((p.parent / name).is_file() for name in REQUIRED)]


def linked_to(refinement, main):
    saved = refinement["summary"].get("resume_best_path")
    if not saved:
        return False
    # Works for Windows paths saved on the user's laptop and POSIX paths.
    return ntpath.basename(ntpath.dirname(str(saved))) == main["dir"].name


def select_runs(runs, main_path=None, refine_path=None):
    if main_path is not None:
        main = load_run(main_path.resolve())
        if main["summary"].get("resume_best_path"):
            raise ValueError("--main must point to an independent run, not refinement")
    else:
        independent = [r for r in runs if not r["summary"].get("resume_best_path")]
        if not independent:
            raise ValueError("No independent optimization run was found")
        # Choose the run with the best achieved value including any linked refinement.
        def best_achieved(r):
            related = [x["actual_best"] for x in runs if linked_to(x, r)]
            return min([r["actual_best"], *related])
        main = min(independent, key=lambda r: (best_achieved(r), -len(r["evaluations"])))

    if refine_path is not None:
        refine = load_run(refine_path.resolve())
        if not refine["summary"].get("resume_best_path"):
            raise ValueError("--refine must point to a warm-start refinement")
    else:
        related = [r for r in runs if linked_to(r, main)]
        refine = min(related, key=lambda r: r["actual_best"]) if related else None

    if refine is not None:
        initial_ref = float(refine["evaluations"][0]["ke_ratio"])
        if not np.isclose(initial_ref, main["actual_best"], rtol=1e-8, atol=1e-10):
            raise ValueError("Refinement does not start from this main run's best design")
    return main, refine


def save_plot(path: Path):
    plt.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print("Saved:", path)


def make_plots(main, refine, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(main["starts"], key=lambda r: int(r["start"]))
    winner = int(main["best"]["start"])
    winners_rows = sorted((r for r in main["evaluations"] if int(r["start"]) == winner),
                          key=lambda r: int(r["local_eval"]))
    if not winners_rows:
        raise ValueError("No evaluations found for winning start")

    initial = float(winners_rows[0]["ke_percent"])
    main_progress = np.minimum.accumulate([float(r["ke_percent"]) for r in winners_rows])
    best_main = float(main_progress[-1])
    refine_progress = np.array([])
    if refine is not None:
        refinement_percent = [float(r["ke_percent"]) for r in
                              sorted(refine["evaluations"], key=lambda r: int(r["global_eval"]))]
        refine_progress = np.minimum.accumulate(np.r_[best_main, refinement_percent])[1:]
    final = min(best_main, float(refine_progress[-1]) if len(refine_progress) else best_main)

    # 1: Simplest figure: before and after, for the winning starting configuration.
    fig, ax = plt.subplots(figsize=(7, 4.6))
    bars = ax.bar(["Initial design", "Optimized design"], [initial, final], width=0.55)
    ax.set_ylabel("KE ratio (%)")
    ax.set_title(f"Optimization result — Start {winner}")
    ax.set_ylim(0, max(initial, final) * 1.18)
    for bar, val in zip(bars, (initial, final)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(initial, final)*0.025,
                f"{val:.3f}%", ha="center", va="bottom", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(output_dir / "01_before_after.png")

    # 2: All independent starting configurations (the same main-run conditions).
    ids = [int(r["start"]) for r in rows]
    values = [float(r["best_percent"]) for r in rows]
    fig, ax = plt.subplots(figsize=(8, max(4.5, len(ids) * 0.47 + 1.7)))
    ys = np.arange(len(ids))
    bars = ax.barh(ys, values, height=0.66)
    for i, b in zip(ids, bars):
        if i == winner:
            b.set_hatch("///")
    ax.set_yticks(ys, [f"Start {i}" for i in ids])
    ax.invert_yaxis()
    ax.set_xlabel("Best KE ratio (%)")
    ax.set_title("Best result per start (before refinement)")
    ax.set_xlim(0, max(values) * 1.22)
    for y, val in zip(ys, values):
        ax.text(val + max(values) * 0.025, y, f"{val:.3f}%", va="center", fontsize=10)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    save_plot(output_dir / "02_all_starts.png")

    # 3: Best-so-far convergence of the winning start; separate refinement if present.
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x_main = np.arange(1, len(main_progress) + 1)
    ax.step(x_main, main_progress, where="post", label="Initial optimization", linewidth=2)
    if len(refine_progress):
        x_ref = np.arange(len(main_progress) + 1,
                          len(main_progress) + len(refine_progress) + 1)
        ax.step(np.r_[len(main_progress), x_ref],
                np.r_[best_main, refine_progress], where="post", linestyle="--",
                label="Refinement", linewidth=2)
        ax.legend(frameon=False)
    ax.set_xlabel("DEM evaluations (winning start" + (" + refinement" if len(refine_progress) else "") + ")")
    ax.set_ylabel("Best-so-far KE ratio (%)")
    ax.set_title(f"Optimization progress — Start {winner}")
    ax.set_xlim(left=1)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_plot(output_dir / "03_progress.png")

    print(f"Main run: {main['dir']}")
    print(f"Refinement: {refine['dir'] if refine else 'none'}")
    print(f"Best start: {winner}; initial = {initial:.6f}%; final = {final:.6f}%")
    print(f"Independent starts = {len(rows)}, main evaluations = {len(main['evaluations'])}, "
          f"refinement evaluations = {len(refine['evaluations']) if refine else 0}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "multistart_results")
    parser.add_argument("--main", type=Path, help="Use a specific independent-run directory")
    parser.add_argument("--refine", type=Path, help="Use a specific refinement-run directory")
    parser.add_argument("--output-dir", type=Path,
                        default=HERE / "multistart_results" / "simple_plots")
    args = parser.parse_args()
    runs = find_runs(args.results_dir) if args.results_dir.exists() else []
    chosen_main, chosen_ref = select_runs(runs, args.main, args.refine)
    make_plots(chosen_main, chosen_ref, args.output_dir)


if __name__ == "__main__":
    main()
