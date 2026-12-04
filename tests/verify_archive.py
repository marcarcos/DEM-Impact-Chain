"""Regression checks against the committed report archive after running run.py all.

Exact comparisons are used for archived counts and best nominal design values.
Fresh numerical simulations allow small cross-platform differences. These checks
are not a substitute for rerunning the expensive optimizers from scratch.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "build" / "q1" / "archive"


def read(root, relative):
    with (root / relative).open(encoding="utf-8") as stream:
        return json.load(stream)


def check_close(label, actual, expected, *, rel=1e-5, abs_tol=1e-8):
    if not math.isclose(actual, expected, rel_tol=rel, abs_tol=abs_tol):
        raise AssertionError(f"{label}: got {actual}, archive {expected}")
    print(f"PASS {label}: {actual:.8g} (archive {expected:.8g})")


def main():
    a = read(ROOT, "report/figures/numbers.json")
    b = read(WORK, "report/figures/numbers.json")
    for key in ("data_rows", "data_failed", *(f"data_n_{i}" for i in range(3)),
                *(f"data_n_le003_{i}" for i in range(3))):
        check_close(key, b[key], a[key], rel=0, abs_tol=0)
    for name, expected in a["opt_sim"].items():
        check_close("nominal " + name, b["opt_sim"][name], expected, rel=1e-4)
    for i in range(3):
        check_close(f"noise mean category {i}", b[f"noise_mu5_{i}"], a[f"noise_mu5_{i}"], rel=.01, abs_tol=.001)
    a = read(ROOT, "experiments/results/fig1d_optimized.json")["categories"]
    b = read(WORK, "experiments/results/fig1d_optimized.json")["categories"]
    x = read(ROOT, "experiments/results/inverse_design.json")
    y = read(WORK, "experiments/results/inverse_design.json")
    for category in ("homo", "hetero", "hetero_excl"):
        check_close(f"{category} baseline count", b[category]["n_baseline"], a[category]["n_baseline"], rel=0, abs_tol=0)
        check_close(f"{category} robustness median", b[category]["median_mu_ke"], a[category]["median_mu_ke"], rel=.01, abs_tol=.001)
        check_close(f"{category} robustness probability (%)", b[category]["p_mu_below"], a[category]["p_mu_below"], rel=0, abs_tol=1)
        for method in ("gp", "slsqp", "random"):
            check_close(f"{category} {method} best nominal KE", y[category][method]["best"], x[category][method]["best"], rel=0, abs_tol=1e-12)
    if (ROOT / "experiments/verify_all_models_archive.py").is_file():
        rows = read(WORK, "experiments/results/all_models_archive_check.json")
        assert len(rows) == 15
        for row in rows:
            assert row["admissible"]
            check_close(f"{row['method']} {row['category']} archived design", row["ke"], row["notebook_ke"], rel=1e-4)
        rows = read(WORK, "experiments/results/all_models_scipy_check.json")
        assert len(rows) == 5
        for row in rows:
            check_close(f"{row['method']} {row['category']} independent solver", row["scipy"], row["fast"], rel=1e-4)
        for name in ("fig1d_optimized_2bins.json", "fig1d_optimized_2bins_balanced.json"):
            a = read(ROOT, "experiments/results/" + name)["categories"]
            b = read(WORK, "experiments/results/" + name)["categories"]
            for cat in a:
                check_close(f"{name}: {cat} median", b[cat]["median_mu_ke"], a[cat]["median_mu_ke"], rel=.01, abs_tol=.001)
    print("ARCHIVE REGRESSION CHECKS PASSED")


if __name__ == "__main__":
    main()
