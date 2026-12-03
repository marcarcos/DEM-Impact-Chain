"""Reproduce the Q1 report without changing the committed experiment archive."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / 'build' / 'q1'
MARKER = '.dem-q1-workspace.json'
CATEGORIES = ('homo', 'hetero', 'hetero_excl')
TARGETS = ('test', 'data', 'optimize', 'analyze', 'replicate', 'figures', 'benchmark', 'all', 'clean')


def load_config():
    return json.loads((ROOT / 'config' / 'reproduction.json').read_text(encoding='utf-8'))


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
    info = {'mode': mode, 'source_commit': source_commit(), 'config': cfg}
    if path.exists():
        previous = json.loads((path / MARKER).read_text(encoding='utf-8'))
        if previous != info:
            raise ValueError(f'Workspace source/config changed; run clean --mode {mode} first.')
        return path
    path.mkdir(parents=True)
    (path / MARKER).write_text(json.dumps(info, indent=2), encoding='utf-8')
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '*.nbc', '*.nbi', '*.partial.npz', '.ipynb_checkpoints')
    try:
        for name in ('fast', 'matlab', 'scipy_ref', 'experiments', 'report'):
            shutil.copytree(ROOT / name, path / name, ignore=ignore)
        if mode == 'full':
            (path / 'fast' / 'dataset.npz').unlink(missing_ok=True)
            for name in ('experiments/results', 'report/figures'):
                folder = path / name
                if folder.exists():
                    shutil.rmtree(folder)
                folder.mkdir(parents=True)
            for p in (path / 'scipy_ref' / 'data').glob('sensitivity_*.csv'):
                p.unlink()
        # Retain all reference MATLAB CSVs as independent validation fixtures.
    except Exception:
        shutil.rmtree(path)
        raise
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
        jobs = [('.', ['experiments/fig1d_optimized.py', 'optimize', '--category', c, '--starts', str(cfg['slsqp_starts']), '--seed0', str(cfg['slsqp_seed0']), '--workers', str(cfg['workers']), '--report', '25']) for c in CATEGORIES]
        jobs += [('.', ['experiments/gp_bo.py', '--category', c, '--seed', str(s)]) for c in CATEGORIES for s in cfg['gp_seeds']]
        jobs += [('.', ['experiments/homo_grid.py', '--n', str(cfg['grid_size'])])]
        return jobs
    if target == 'analyze':
        jobs = []
        if mode == 'full':
            jobs += [('.', ['experiments/fig1d_optimized.py', 'summary']), ('.', ['experiments/fig1d_optimized.py', 'robust']), ('.', ['fast/good.py', '--data', 'fast/dataset.npz', '--out', 'experiments/results/robust_random.npz'])]
        jobs += [('.', ['experiments/fig1d_stats.py']), ('.', ['experiments/compare_inverse_design.py'])]
        return jobs
    if target == 'replicate':
        jobs = [('scipy_ref', ['sim_data.py'])] if mode == 'full' else []
        jobs += [('.', ['report/make_figures.py']), ('.', ['scipy_ref/plot_fig3.py', '--no-fft', '--out', 'report/figures/fig3_reproduction_abc.png']), ('.', ['scipy_ref/plot_fig3.py', '--mass', '1.01', '--out', 'report/figures/fig4_reproduction.png'])]
        return jobs
    if target == 'figures':
        return [('.', ['experiments/report_figures.py'])]
    if target == 'benchmark':
        return [('.', ['experiments/timing.py'])]
    if target == 'all':
        steps = ['test', 'data', 'optimize', 'analyze', 'replicate', 'figures'] if mode == 'full' else ['test', 'analyze', 'replicate', 'figures']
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
    if target in ('figures', 'all') and (mode == 'archive' or target != 'all'):
        needed += ['experiments/results/' + n for n in ('fig1d_optimized.json', 'robust_random.npz', 'homo_grid.npz', 'homo_grid.json', 'inverse_design.json', 'inverse_design_curves.pdf')]
    if mode == 'archive' and target in ('replicate', 'all'):
        if not list((path / 'scipy_ref' / 'data').glob('sensitivity_*.csv')):
            raise ValueError('Missing saved OAT sensitivity CSV.')
    missing = [p for p in needed if not (path / p).is_file()]
    if missing:
        raise ValueError('Missing inputs; run preceding targets or restore the archive:\n  ' + '\n  '.join(missing))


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
        env['NUMBA_NUM_THREADS'] = str(cfg['numba_threads'])
        for cwd, cmd in jobs:
            print(f'\n>>> [{path / cwd}] {subprocess.list2cmdline(cmd)}', flush=True)
            subprocess.run([sys.executable, *cmd], cwd=path / cwd, env=env, check=True)
        print(f'Completed {args.target}. Outputs: {path}')
        return 0
    except (OSError, ValueError, subprocess.CalledProcessError) as err:
        print(f'Build failed: {err}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
