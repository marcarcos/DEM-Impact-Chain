"""Reproduce the Q1 report without changing the committed experiment archive."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build' / 'q1'
MARKER = '.dem-q1-workspace.json'
CATEGORIES = ('homo', 'hetero', 'hetero_excl')
TARGETS = ('test', 'data', 'optimize', 'analyze', 'replicate', 'figures', 'extended', 'benchmark', 'all', 'clean')


CORE_DIRS = ('fast', 'matlab', 'scipy_ref', 'experiments', 'report')
NOTEBOOKS = ('Spring_GP_Colab.ipynb', 'DEM_All_Models.ipynb')
EXTENDED_SCRIPTS = ('experiments/fig1d_bistability_split.py',
                    'experiments/verify_all_models_archive.py',
                    'experiments/verify_all_models_scipy.py')
PACKAGES = ('numpy', 'scipy', 'numba', 'llvmlite', 'matplotlib', 'scikit-learn',
            'pandas', 'joblib', 'threadpoolctl')


def load_config():
    cfg = json.loads((ROOT / 'config' / 'reproduction.json').read_text(encoding='utf-8'))
    positive = ('dataset_rows', 'slsqp_starts', 'grid_size', 'workers', 'numba_threads',
                'blas_threads', 'gp_n_init', 'gp_rounds1', 'gp_regions', 'gp_rounds2',
                'slsqp_maxiter', 'robust_bins', 'robust_per_category', 'robust_copies')
    for key in positive:
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('dataset_seed', 'slsqp_seed0', 'robust_seed'):
        if type(cfg.get(key)) is not int or cfg[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    seeds = cfg.get('gp_seeds')
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('gp_seeds must be a nonempty list of distinct nonnegative integers')
    if cfg['gp_n_init'] & (cfg['gp_n_init'] - 1):
        raise ValueError('gp_n_init must be a power of two for Sobol sampling')
    if cfg['dataset_rows'] % len(CATEGORIES):
        raise ValueError('dataset_rows must be divisible by three')
    if not 0 <= cfg['robust_lo'] < cfg['robust_hi'] or not 0 < cfg['robust_eps'] <= 1:
        raise ValueError('Invalid robustness window or noise level')
    return cfg


def extended_available(root=None):
    root = ROOT if root is None else root
    present = [(root / p).is_file() for p in EXTENDED_SCRIPTS]
    report = root / 'report' / 'final_report.tex'
    expects_extended = report.is_file() and 'verify\\_all\\_models\\_archive.py' in report.read_text(encoding='utf-8')
    if any(present) or expects_extended:
        if not all(present) or not (root / 'DEM_All_Models.ipynb').is_file():
            raise ValueError('Extended report is incomplete: merge the report branch and notebook first.')
        return True
    return False


def title_free_report(root=None):
    root = ROOT if root is None else root
    report = root / 'report' / 'final_report.tex'
    return report.is_file() and 'fig4_reproduction_body.png' in report.read_text(encoding='utf-8')


def environment_info():
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {'python': sys.version, 'packages': versions}


def ignored(name):
    return (name in ('__pycache__', '.ipynb_checkpoints', '.DS_Store') or
            name.endswith(('.pyc', '.nbc', '.nbi', '.partial.npz')))


def source_signature():
    # Include inputs, scripts and notebooks; detect uncommitted changes too.
    digest = hashlib.sha256()
    paths = []
    for folder in CORE_DIRS:
        for directory, dirs, files in os.walk(ROOT / folder):
            dirs[:] = [d for d in dirs if not ignored(d)]
            paths.extend(Path(directory) / f for f in files if not ignored(f))
    paths.extend(ROOT / f for f in NOTEBOOKS if (ROOT / f).is_file())
    for f in sorted(paths):
        digest.update(f.relative_to(ROOT).as_posix().encode('utf-8') + b'\0')
        with f.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
    return digest.hexdigest()


def source_commit():
    try:
        return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def workspace(mode):
    return BUILD / mode


def owned(path):
    if BUILD.is_symlink() or BUILD.parent.is_symlink() or path.is_symlink():
        raise ValueError('Refusing symlinked build workspace')
    if path.exists() and ((path / MARKER).is_symlink() or not (path / MARKER).is_file()):
        raise ValueError(f'Refusing to use or delete unmarked directory: {path}')


def prepare(mode, cfg):
    path = workspace(mode)
    owned(path)
    info = {'mode': mode, 'source_commit': source_commit(), 'source_signature': source_signature(),
            'config': cfg, 'environment': environment_info()}
    if path.exists():
        previous = json.loads((path / MARKER).read_text(encoding='utf-8'))
        if previous != info:
            raise ValueError(f'Workspace source/config changed; run clean --mode {mode} first.')
        return path
    BUILD.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f'.{mode}-', dir=BUILD))
    try:
        for name in CORE_DIRS:
            shutil.copytree(ROOT / name, temporary / name,
                            ignore=lambda _directory, names: [n for n in names if ignored(n)])
        for name in NOTEBOOKS:
            if (ROOT / name).is_file():
                shutil.copy2(ROOT / name, temporary / name)
        if mode == 'full':
            (temporary / 'fast' / 'dataset.npz').unlink(missing_ok=True)
            for name in ('experiments/results', 'report/figures'):
                folder = temporary / name
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir(parents=True)
            for p in (temporary / 'scipy_ref' / 'data').glob('sensitivity_*.csv'):
                p.unlink()
        # Retain all reference MATLAB CSVs as independent validation fixtures.
        (temporary / MARKER).write_text(json.dumps(info, indent=2), encoding='utf-8')
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return path


def plan(target, mode, cfg):
    """Return (relative working directory, Python arguments) in dependency order."""
    if target in ('data', 'optimize') and mode != 'full':
        raise ValueError(f'{target} regenerates primary data; use --mode full.')
    if target == 'test':
        return [('.', ['fast/check_simulation.py'])]
    if target == 'data':
        return [('.', ['fast/generate_dataset.py', '--rows', str(cfg['dataset_rows']), '--seed', str(cfg['dataset_seed']), '--category', 'mixed', '--out', 'fast/dataset.npz'])]
    if target == 'optimize':
        jobs = [('.', ['experiments/fig1d_optimized.py', 'optimize', '--category', c, '--starts', str(cfg['slsqp_starts']), '--seed0', str(cfg['slsqp_seed0']), '--workers', str(cfg['workers']), '--maxiter', str(cfg['slsqp_maxiter']), '--report', '25']) for c in CATEGORIES]
        jobs += [('.', ['experiments/gp_bo.py', '--category', c, '--seed', str(s), '--n-init', str(cfg['gp_n_init']), '--rounds1', str(cfg['gp_rounds1']), '--regions', str(cfg['gp_regions']), '--rounds2', str(cfg['gp_rounds2'])]) for c in CATEGORIES for s in cfg['gp_seeds']]
        jobs += [('.', ['experiments/homo_grid.py', '--n', str(cfg['grid_size'])])]
        return jobs
    if target == 'analyze':
        robust = ['--lo', str(cfg['robust_lo']), '--bins', str(cfg['robust_bins']),
                  '--per-category', str(cfg['robust_per_category']), '--k', str(cfg['robust_copies']),
                  '--eps', str(cfg['robust_eps']), '--seed', str(cfg['robust_seed'])]
        return [('.', ['experiments/fig1d_optimized.py', 'summary']),
                ('.', ['experiments/fig1d_optimized.py', 'robust', *robust, '--hi', str(cfg['robust_hi'])]),
                ('.', ['fast/good.py', '--data', 'fast/dataset.npz', '--out', 'experiments/results/robust_random.npz',
                       *robust, '--threshold', str(cfg['robust_hi'])]),
                ('.', ['experiments/fig1d_stats.py']),
                ('.', ['experiments/compare_inverse_design.py'])]
    if target == 'extended':
        if not extended_available():
            raise ValueError('Extended report scripts are not on this branch; merge the report updates first.')
        return [('.', ['experiments/fig1d_optimized.py', 'robust', '--bins', '2', '--per-category', '200',
                       '--out', 'fig1d_optimized_2bins.json']),
                ('.', ['experiments/fig1d_optimized.py', 'robust', '--bins', '2', '--per-category', '72',
                       '--out', 'fig1d_optimized_2bins_balanced.json']),
                ('.', ['experiments/fig1d_bistability_split.py']),
                ('.', ['experiments/verify_all_models_archive.py']),
                ('.', ['experiments/verify_all_models_scipy.py'])]
    if target == 'replicate':
        jobs = [('scipy_ref', ['sim_data.py'])] if mode == 'full' else []
        no_title = ['--no-title'] if title_free_report() else []
        figure4 = 'fig4_reproduction_body.png' if no_title else 'fig4_reproduction.png'
        jobs += [('.', ['report/make_figures.py']),
                 ('.', ['scipy_ref/plot_fig3.py', '--no-fft', *no_title, '--out', 'report/figures/fig3_reproduction_abc.png']),
                 ('.', ['scipy_ref/plot_fig3.py', '--mass', '1.01', *no_title, '--out', 'report/figures/' + figure4])]
        return jobs
    if target == 'figures':
        return [('.', ['experiments/report_figures.py'])]
    if target == 'benchmark':
        return [('.', ['experiments/timing.py'])]
    if target == 'all':
        steps = ['test', 'data', 'optimize', 'analyze'] if mode == 'full' else ['test', 'analyze']
        if extended_available():
            steps.append('extended')
        steps += ['replicate', 'figures']
        return [job for step in steps for job in plan(step, mode, cfg)]
    raise ValueError(f'Unknown target: {target}')


def preflight(path, target, mode):
    # Fail before the expensive stages when known necessary inputs are missing.
    needed = []
    if target in ('analyze', 'replicate', 'all') and (mode == 'archive' or target != 'all'):
        needed += ['fast/dataset.npz']
    if target in ('analyze', 'all') and (mode == 'archive' or target != 'all'):
        needed += [f'experiments/results/fig1d_optima_{c}.jsonl' for c in CATEGORIES]
        needed += [f'experiments/results/gp_bo/{c}_seed{s}.jsonl' for c in CATEGORIES for s in load_config()['gp_seeds']]
    if target == 'figures':
        needed += ['experiments/results/' + n for n in ('fig1d_optimized.json', 'robust_random.npz', 'homo_grid.npz', 'homo_grid.json', 'inverse_design.json', 'inverse_design_curves.pdf')]
    if target == 'all' and mode == 'archive':
        needed += ['experiments/results/' + n for n in ('homo_grid.npz', 'homo_grid.json')]
    if target == 'extended':
        needed += ['DEM_All_Models.ipynb', 'experiments/results/inverse_design.json']
        needed += [f'experiments/results/fig1d_optima_{c}.jsonl' for c in CATEGORIES]
    if mode == 'archive' and target in ('replicate', 'all'):
        if not list((path / 'scipy_ref' / 'data').glob('sensitivity_*.csv')):
            raise ValueError('Missing saved OAT sensitivity CSV.')
    missing = [p for p in needed if not (path / p).is_file()]
    if missing:
        raise ValueError('Missing inputs; run preceding targets or restore the archive:\n  ' + '\n  '.join(missing))


def verify_report_figures(path):
    import re
    tex = path / 'report' / 'final_report.tex'
    names = re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', tex.read_text(encoding='utf-8'))
    missing = [n for n in names if not (tex.parent / n).is_file()]
    if missing:
        raise ValueError('Missing final-report figures: ' + ', '.join(missing))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=TARGETS)
    parser.add_argument('--mode', choices=('archive', 'full'), default='archive', help='archive: use saved primary data; full: regenerate experiments')
    parser.add_argument('--dry-run', action='store_true', help='print commands without writing or running anything')
    args = parser.parse_args(argv)
    path = workspace(args.mode)
    try:
        if args.target == 'clean':
            owned(path)
            if args.dry_run:
                print(f'Would remove {path} (only if present and marked).')
            elif path.exists():
                shutil.rmtree(path)
                print(f'Removed {path}; source archive untouched.')
            else:
                print('Nothing to clean.')
            return 0
        cfg = load_config()
        jobs = plan(args.target, args.mode, cfg)
        if args.dry_run:
            for cwd, cmd in jobs:
                print(f'[{path / cwd}] {sys.executable} {subprocess.list2cmdline(cmd)}')
            return 0
        if args.target == 'test':
            # Validation does not modify scientific data; use original fixtures directly.
            path = ROOT
        else:
            path = prepare(args.mode, cfg)
            preflight(path, args.target, args.mode)
        env = os.environ.copy()
        env['MPLBACKEND'] = 'Agg'
        env['PYTHONUNBUFFERED'] = '1'
        for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
            env[key] = str(cfg['blas_threads'])
        available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
        env['NUMBA_NUM_THREADS'] = str(min(cfg['numba_threads'], available))
        for cwd, cmd in jobs:
            print(f'\n>>> [{path / cwd}] {subprocess.list2cmdline(cmd)}', flush=True)
            subprocess.run([sys.executable, *cmd], cwd=path / cwd, env=env, check=True)
        if args.target == 'all':
            verify_report_figures(path)
        print(f'Completed {args.target}. Outputs: {path}')
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        print(f'Build failed: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
