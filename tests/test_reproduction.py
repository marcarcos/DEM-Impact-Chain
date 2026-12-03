import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.cfg = run.load_config()

    def test_full_order(self):
        commands = [a for _, a in run.plan('all', 'full', self.cfg)]
        self.assertEqual(commands[0], ['fast/check_simulation.py'])
        self.assertEqual(commands[1][0], 'fast/generate_dataset.py')
        self.assertEqual(sum(a[0] == 'experiments/gp_bo.py' for a in commands), 9)
        self.assertEqual(commands[-1], ['experiments/report_figures.py'])
        self.assertIn('experiments/results/robust_random.npz', next(a for a in commands if a[0] == 'fast/good.py'))

    def test_archive_uses_saved_primary_data(self):
        commands = [a[0] for _, a in run.plan('all', 'archive', self.cfg)]
        for script in ('fast/generate_dataset.py', 'experiments/gp_bo.py', 'experiments/fig1d_optimized.py', 'sim_data.py'):
            self.assertNotIn(script, commands)
        with self.assertRaises(ValueError):
            run.plan('optimize', 'archive', self.cfg)

    def test_clean_refuses_unmarked_directory(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, 'BUILD', Path(tmp) / 'q1'):
            path = run.workspace('archive')
            path.mkdir(parents=True)
            important = path / 'keep.txt'
            important.write_text('keep')
            self.assertEqual(run.main(['clean']), 1)
            self.assertTrue(important.exists())
            (path / run.MARKER).write_text('{}')
            self.assertEqual(run.main(['clean']), 0)
            self.assertFalse(path.exists())

    def test_workspace_preserves_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for directory in ('fast', 'matlab', 'scipy_ref/data', 'experiments/results', 'report/figures'):
                (root / directory).mkdir(parents=True)
            for file in ('fast/dataset.npz', 'experiments/results/archive.json', 'scipy_ref/data/sensitivity_a.csv', 'report/figures/a.pdf', 'matlab/matlab_results.csv'):
                (root / file).write_text('original')
            with patch.object(run, 'ROOT', root), patch.object(run, 'BUILD', root / 'build/q1'), patch.object(run, 'source_commit', return_value='test'):
                work = run.prepare('full', self.cfg)
                self.assertFalse((work / 'fast/dataset.npz').exists())
                self.assertFalse((work / 'experiments/results/archive.json').exists())
                self.assertTrue((work / 'matlab/matlab_results.csv').exists())
                self.assertEqual((root / 'fast/dataset.npz').read_text(), 'original')
                self.assertEqual(run.prepare('full', self.cfg), work)
                self.assertEqual(run.main(['clean', '--mode', 'full']), 0)
                self.assertTrue((root / 'experiments/results/archive.json').exists())


if __name__ == '__main__':
    unittest.main()
