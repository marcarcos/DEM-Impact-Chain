# DEM Impact Chain

Discrete-element simulation of an impacted 1D chain with heterogeneous nonlinear springs,
replicating Tamur, Brandy, Kim & Boechler, *Heterogeneity in constitutive nonlinearity
enhances impact mitigation robustness* (main text + SI).

A rigid impactor (mass M, velocity V) hits a chain of N = 20 unit masses joined by
springs that are linear in tension and cubic in compression,
`f(Δx) = Δx + c2 Δx² + c3 Δx³`, with linear dampers (ζ = 0.02) and a fixed wall at the far end.
The 20 springs form four families A–D of 5 springs, so a design is `c2, c3 ∈ R⁴`.
The performance metric is the **KE ratio** = peak kinetic energy of the last mass,
nonlinear chain / linear chain (lower is better).

## Quick start

```bash
pip install numpy numba scipy matplotlib
```

```bash
cd fast && python check_simulation.py
```

`check_simulation.py` verifies the simulator against MATLAB and the paper in seconds
(see [REPLICATION.md](REPLICATION.md)). To compute KE ratios in Python:

```python
import fast_dem as F
F.main_disorder_v2([-84.36, -94.08, -10.11, -33.35], [1589.77, 2426.41, 1682.13, 3300.14])  # 0.00569
F.main_disorder_v2(c2_batch, c3_batch)            # (B, 4) arrays -> (B,) ratios, all cores
F.main_disorder_v2(c2, c3, m_imp=1.01 * F.M_IMPACTOR, v_imp=0.25)  # other impact condition
```

## All-model inverse design notebook

[DEM_All_Models.ipynb](DEM_All_Models.ipynb) compares GP, RBF, MLP, and CNN
surrogate searches with random, Sobol, evolutionary, and direct optimization
baselines using a shared DEM model.

```bash
pip install numpy pandas matplotlib torch numba scipy scikit-learn threadpoolctl
```

Run the cells from top to bottom in Colab or Jupyter. The default `PROFILE = 'quick'`
uses smaller budgets; set it to `'full'` for larger experiments. Results and plots
are saved in `dem_all_results/`.

## DEM and Gaussian process notebook

[Spring_GP_Colab.ipynb](Spring_GP_Colab.ipynb) provides a self-contained Python
workflow for DEM simulation and Gaussian process (GP) optimization of the spring
coefficients. It includes constrained Sobol initialization, GP-guided search,
regional refinement, optional one-at-a-time sensitivity sweeps, candidate checks
with RK45 and DOP853, and result visualizations. It uses its own SciPy solver;
no MATLAB installation or repository dataset is required for a fresh search.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marcarcos/DEM-Impact-Chain/blob/main/Spring_GP_Colab.ipynb)

1. Open the notebook in Google Colab, or open it locally in Jupyter with a Python 3 kernel.
2. Review the settings in **Section 1** before running the remaining cells in order.
   The setup cell installs missing dependencies: NumPy, pandas, SciPy,
   scikit-learn, Matplotlib, Numba, joblib, and threadpoolctl.
3. Start with the supplied `RUN_MODE = "small_test"`. This runs a reduced search
   for the heterogeneous category with fewer designs and rounds; it still
   performs fresh DEM solves and is not a full reproduction of the experiment.
4. Set `RUN_MODE = "new_search"` for the full configured search across homogeneous,
   heterogeneous, and heterogeneous excluding bistability designs. This performs
   substantially more simulations and GP fits, so allow additional runtime.

| Setting | Default | Effect |
|---|---|---|
| `RUN_SENSITIVITY` | `False` | Enable one-at-a-time coefficient perturbations around the notebook baseline. These sweeps do not enforce design feasibility. |
| `RECHECK_SELECTED_DESIGNS` | `True` | Recompute selected candidates with both RK45 and DOP853. |
| `RUN_PREDICTION_TEST` | `False` | Enable an independent local prediction test using additional DEM evaluations. |
| `USE_GOOGLE_DRIVE` | `False` | Mount Google Drive and save results there when running in Colab. |
| `DOWNLOAD_RESULTS` | `True` | Download the result ZIP automatically at the end of a Colab run. |

The optional `RUN_MODE = "saved_presentation"` requires a separate historical
results archive, which is not bundled with this notebook. Before using that mode,
define `PRESENTATION_DATA = Path("/path/to/extracted/archive")` before Section 10.
The archive must contain `results/`, `IMPROVED_CANDIDATES.json`, and the regional
logs under `improvement/multiregion_gp/` and `improvement/gp_resume/` expected by
`load_presentation_records` in Section 8.

Results are saved under `/content/Week6_DEM_GP/<RUN_MODE>/` in Colab, or
`Week6_DEM_GP/<RUN_MODE>/` relative to the working directory locally. With Drive
enabled, the root is `/content/drive/MyDrive/Week6_DEM_GP/<RUN_MODE>/`.
Outputs include CSV and JSON evaluation records, search checkpoints, serialized
GP models, PNG/SVG figures, final design summaries, and provenance/validation
manifests. The final cell creates `Week6_GP_Results_<RUN_MODE>.zip` alongside the
run directory. Keep the same output directory and configuration to reuse logged
evaluations and available checkpoints; use a new directory when changing settings.

The uploaded notebook contains no executed cell outputs. Historical reference
values are distinct from fresh search results, and a new search does not guarantee
the same optimum. The notebook does not execute native MATLAB validation; see
[REPLICATION.md](REPLICATION.md) for the repository's simulator validation.

## Layout

| Path | What it is |
|---|---|
| `DEM_All_Models.ipynb` | Unified DEM inverse design comparisons across surrogate models and optimizer baselines, with independent SciPy verification. |
| `Spring_GP_Colab.ipynb` | Self-contained Colab/Jupyter DEM and GP optimization workflow; run modes, sensitivity analysis, candidate verification, and exports. |
| `matlab/` | Original MATLAB model (reference; not modified). `main_disorder.m` example, `main_disorder_fn.m` function form, `impact_equation_of_motion_hetero.m` EOM, `run_validation.m` / `rhs_check.m` produce the stored `matlab_results.csv` / `rhs_matlab.csv`. `plot_matrices.m` plots the space-time velocity matrices after `main_disorder.m`. |
| `scipy_ref/` | Line-by-line scipy port of the MATLAB code (slow, ~6 s/design). Used to arbitrate between MATLAB and the fast code. `sim_data.py` is an exploratory one-at-a-time sensitivity sweep. `plot_matrices.py` plots the space-time velocity / displacement / KE matrices of `main_disorder.m`; `plot_fig3.py` reproduces paper Fig. 3 (a–d) and, with `--mass 1.01`, Fig. 4. |
| `fast/fast_dem.py` | **Production simulator.** Numba-compiled Dormand–Prince 5(4) (same as scipy RK45 / MATLAB ode45), batched over CPU threads, continuous peak-KE detection. ~500–650 designs/s on 4 cores. |
| `fast/check_simulation.py` | One-command pass/fail check vs MATLAB and the paper. |
| `fast/rhs_check.py` | Equations of motion: fast vs scipy vs MATLAB on 5000 random states. |
| `fast/validate_all.py` | KE ratio: fast vs scipy vs MATLAB vs paper on 16 designs. |
| `fast/validate.py` | KE ratio: fast vs scipy on random designs near the MATLAB example. |
| `fast/generate_dataset.py` | Random designs from the paper's design space (per category, optional Monte Carlo perturbations) → `.npz`. |
| `fast/good.py` | Paper Fig. 1d protocol: balanced baseline in a KE window + 5 % Monte Carlo design uncertainty. |
| `fast/dataset.npz` | 360k random nominal designs (equal thirds homo / hetero / hetero-excl), from `generate_dataset.py --seed 0`. |
| `fast/data_exp.ipynb` | Quick exploration of `dataset.npz`. |

## Conventions

* Everything is non-dimensional (SI-1): m = c1 = a = 1, V0 = 1 (linear sound speed),
  M0 = N/2 = 10. Design point M/M0 = 0.01, V/V0 = 0.25, C_imp = 1.2e4, T = 25/f0 ≈ 496.7.
* Families A→D run from the impacted end to the wall.
* Chain categories: `homo` (one spring law), `hetero` (four), `hetero_excl` (four, none
  bistable: c2² ≤ 4c3). All designs must satisfy positive strain energy c3 > (2/9)c2².
* Spring types (SI-3): monotonic c2² ≤ 3c3, snap-through 3c3 < c2² ≤ 4c3, bistable c2² > 4c3.

## AI Usage Statement

We used AI tools to assist with code documentation and optimization. AI was used to improve and optimize code based on our own implementations.

## Q1 reproduction workflow

Run these commands from the repository root on Python 3.12. The simulator is CPU-based; native MATLAB is not required to check the included MATLAB reference CSVs. Use the same interpreter for installation and execution.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Alternatively, from the repository root, `conda env create -f environment.yml` followed by `conda activate dem-q1` creates the candidate environment. The pinned core packages have been installed and tested on clean Python 3.12 environments on Linux and Windows using GitHub Actions. They are not claimed to be the original experiment machine's exact environment. BLAS, platform and optimizer differences can affect numerical results and timings; the archived experiment logs are the reference for the submitted numbers.

### Quick checks and figures from the archived experiments

```bash
python -m unittest discover -s tests -v
python run.py test
python run.py figures
```

The first command tests the build driver; the second executes the actual DEM validation against MATLAB and published values (two known coefficient-rounding cases are skipped by the original validation script). The third regenerates the robustness and homogeneous-landscape plots from the saved experiment summaries/grid and copies the archived inverse-design curve. It does not rerun the expensive optimizations.

### Reproduction targets

| Target | Purpose |
|---|---|
| `python run.py test` | Validate the fast solver against the included reference fixtures (report Table 2). |
| `python run.py data --mode full` | Generate the 360,000-design dataset with seed 0. |
| `python run.py optimize --mode full` | Run the 900 SLSQP starts, nine GP-BO runs and 300×300 homogeneous grid. |
| `python run.py analyze` | Recompute the robustness ensembles, statistical summaries and inverse-design comparison from saved primary outputs. |
| `python run.py analyze --mode full` | Generate robustness samples from newly computed designs, then recompute statistics and the optimizer comparison. Requires data and optimize in full mode. |
| `python run.py replicate` | Regenerate sensitivity, noise, distribution and space-time figures using the archived dataset and OAT CSV. |
| `python run.py replicate --mode full` | Also recompute the OAT sweep using the SciPy reference. Requires full dataset. |
| `python run.py figures` | Generate report plots from saved experiment summaries; add --mode full to use newly generated results. |
| `python run.py extended` | Reproduce the revised report's two-bin checks, bistability split and Table 6 archived-design validation (available after the report updates are merged). Add `--mode full` for new base optimization results. |
| `python run.py benchmark` | Time the SciPy/Numba solvers on the current machine (not expected to match historical timings). |
| `python run.py all` | Archive-based validation, robustness/optimizer analysis, revised report checks when available, replication and figure generation. |
| `python run.py all --mode full` | End-to-end fresh Python reproduction (expensive). |
| `python run.py clean` | Remove only the generated archive-mode workspace; use --mode full for the full workspace. |

Preview the commands before running them with `python run.py all --mode full --dry-run`.

All generated outputs are isolated in `build/q1/archive/` or `build/q1/full/`. This includes a copy of the relevant source folders, result files and report figures; the checked-in dataset, experiments/results/ and report/figures/ are not overwritten by the build. The full workspace starts without the archived dataset, optimization results, OAT CSV and report figures, but retains MATLAB reference fixtures. Clean the appropriate workspace before rerunning from scratch or after changing source code/configuration. The workspace checks its source-file fingerprint and Python package versions before reuse; do not run multiple builds or clean concurrently in the same mode. Do not edit generated copies as a substitute for editing repository source. The test target runs directly on the original reference fixtures.

### Report-to-code mapping

The output names below remain stable across report revisions even when figure numbering changes.

| Report output | Source script |
|---|---|
| Numerical validation (Table 2) | fast/check_simulation.py |
| Dataset (Table 1; dataset_hist.pdf) | fast/generate_dataset.py, report/make_figures.py |
| Space-time fields (fig3_reproduction_abc.png and fig4_reproduction.png / fig4_reproduction_body.png) | scipy_ref/plot_fig3.py --no-fft and --mass 1.01; use --no-title for revised report |
| Impact/noise/OAT sensitivity (impact_slices.pdf, noise_sweep.pdf, oat_sensitivity.pdf) | report/make_figures.py, scipy_ref/sim_data.py |
| Table 4 and optimized/random robustness (fig1d_optimized.pdf) | experiments/fig1d_optimized.py, fast/good.py, experiments/fig1d_stats.py, experiments/report_figures.py |
| Table 5 and inverse-design comparison (inverse_design_curves.pdf) | experiments/gp_bo.py, experiments/fig1d_optimized.py, experiments/compare_inverse_design.py |
| Homogeneous landscape (homo_landscape.pdf) | experiments/homo_grid.py, experiments/report_figures.py |
| Revised report: Table 6 archived-design verification, two-bin checks and bistability split | python run.py extended (requires the revised report scripts) |

The full run uses the budgets in config/reproduction.json, including 300 SLSQP starts per category, the GP budgets/seeds and the Monte Carlo robustness settings. The revised report's two-bin checks use the same 200/72-design limits as the saved results. Adjust only worker/thread counts if necessary to fit your allocation. Changing scientific budgets is an exploratory run, not a reproduction of the report. The full run is computationally expensive (over a million simulator calls in the SLSQP comparison alone); the archive route is recommended for inspecting the submitted results. Archive and full runs are separate; use clean to restart a run without mixing partial results. For a one-core machine set both workers and numba_threads to 1. Reproduction of the historical GNU Octave benchmark and PDF compilation requires separate Octave/LaTeX installations; neither is part of all. The MATLAB fixtures are supplied rather than regenerated by the Python driver. Appendix A of report/final_report.tex describes the individual experiments. To rerun the Python timing benchmark separately, use `python run.py benchmark` (add `--mode full` for the fresh workspace). The driver verifies that every image referenced by the report exists after `all`. The report's LaTeX style dependency (`report/style/dsc180reportstyle.sty`) must be supplied from the [official DSC 180 Overleaf template](https://www.overleaf.com/read/swwcqhtsdwbg) if it is missing; then run `latexmk -pdf final_report.tex` from the generated workspace's `report/` directory. The code workflow itself does not need LaTeX.

AI assistance was used to draft the reproduction driver, documentation and tests; scientific algorithms and archived experiment results are unchanged. Clean-install, solver validation, archive-plot, and small fresh-data checks passed in GitHub Actions on Linux and Windows. The full optimization campaigns have not been rerun in this environment.

### Additional model notebook and revised report

The core reproduction environment does not install PyTorch or a notebook server. For fresh notebook experiments, install the optional dependencies with `python -m pip install -r requirements-notebooks.txt`, then select that Python kernel in VS Code/Jupyter. The default quick profile of DEM_All_Models.ipynb can also be run non-interactively with `python -m nbconvert --execute --to notebook --ExecutePreprocessor.timeout=600 --output-dir build/notebooks DEM_All_Models.ipynb`; this writes an executed copy rather than replacing the source notebook. On a CPU-only Linux or Windows machine, the official PyTorch CPU wheel may be installed first using `python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu`. The notebooks are supplementary experiments; the report verifies the historical design coefficients from `DEM_All_Models.ipynb` using the independent solvers, rather than claiming a fresh notebook search recreates the exact historical trajectories. The notebook's `quick` and `full` profiles use different experiment budgets. The revised report's verification scripts run automatically in `all` once they are present; the explicit `extended` target fails with instructions if they are absent. The revised report checks do not require PyTorch because they read the archived coefficients without running the notebook.  `run.py figures` alone regenerates the robustness and landscape plots from saved summaries and copies the inverse-design plot; `replicate` regenerates the remaining report plots. Use `all` to run both stages.

### Automated checks

The [Q1 reproducibility workflow](.github/workflows/q1-reproducibility.yml) installs the environment on clean Windows/Linux runners, checks the driver, validates against the MATLAB fixtures, regenerates archive-based plots, and tests a small fresh dataset. The archive-reproduction job runs the entire archive-based workflow on Linux, checks key regenerated report quantities against the committed archive, and smoke-tests reduced fresh SLSQP, GP-BO and grid-search jobs in the isolated full workspace. These checks do not run the complete 900-start and nine-seed campaigns. Locally, after `python run.py all`, run `python tests/verify_archive.py` to check report quantities with documented tolerances. The checks are specific to the submitted report configuration; exploratory changes to the configuration may deliberately produce different results.

### Supplementary CPU performance benchmark

The [CPU scaling graph](fast/benchmark_results/cpu_scaling.png), [timings](fast/benchmark_results/numba_timings.csv), [SciPy comparison](fast/benchmark_results/scipy_comparison.csv), [hardware metadata](fast/benchmark_results/hardware.json), and [summary](fast/benchmark_results/summary.txt) preserve Ahmad Ageel's separate CPU benchmark from the backup-optimization branch.

On the recorded eight-logical-CPU Windows machine, the benchmark measured up to 453.7 designs/s (batch 256, eight threads), 3.19× thread scaling at batch 256, and a 900.9× end-to-end throughput speedup over serial SciPy for three shared designs. JIT compilation was excluded; Numba batches simulations and caches the linear reference, whereas SciPy recomputes it. These are machine- and workload-specific measurements, not a replacement for the final report's separate timing experiment.

To run the supplementary benchmark from the repository root without overwriting the saved results:

```bash
python fast/benchmark_dem.py --threads 1 2 4 8 --sizes 64 256 1024 --repeats 3 --scipy-samples 3 --out build/cpu-benchmark
```

Unavailable thread counts are skipped. The original environment is recorded in the hardware metadata; the repository's current pinned environment may produce different timings. This optional benchmark is not part of the report's required reproduction pipeline.
