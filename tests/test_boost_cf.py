"""Cross-fitted boosting (ver1/boost_cf.py): the bound labels, the adoption rule and the writer's view (no GPU)."""
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import boost.core  # noqa: E402,F401  (the package, before ver1/ goes on sys.path)
from boost import writer  # noqa: E402
from boost.envs import alfworld as A, webarena as W  # noqa: E402

spec = importlib.util.spec_from_file_location('v1_boost_cf', ROOT / 'ver1' / 'boost_cf.py')
CF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CF)


class TestPieces(unittest.TestCase):
    def test_bound_of(self):
        c = 1 / 3
        self.assertEqual(CF.bound_of(c, c, c), 'clip')
        self.assertEqual(CF.bound_of(0.2, c, 0.2), 'cap')        # the remaining budget 0.2 < c
        self.assertEqual(CF.bound_of(0.1, c, c), 'interior')
        self.assertEqual(CF.bound_of(0.1, c, 0.2), 'interior')

    def test_choose_by_reduction_per_step(self):
        cands = [dict(alpha=0.3, reduction_per_step=0.1), dict(alpha=0.0, reduction_per_step=0.0),
                 dict(alpha=0.2, reduction_per_step=0.4)]
        self.assertEqual(CF.choose(cands), 2)
        self.assertIsNone(CF.choose([dict(alpha=0.0, reduction_per_step=0.0)] * 3))
        self.assertEqual(CF.choose([dict(alpha=0.1, reduction_per_step=0.2)] * 2), 0)  # ties: the earlier

    def test_choose_min_gain(self):
        # cf3 bedroom round 2: the note changed no sampled action on its 5 steps, alpha went to the bound on noise
        cands = [dict(alpha=0.0, reduction_per_step=0.0), dict(alpha=0.0, reduction_per_step=0.0),
                 dict(alpha=1 / 3, reduction_per_step=1.66e-7)]
        self.assertEqual(CF.choose(cands), 2)
        self.assertIsNone(CF.choose(cands, 1e-3))
        cands.append(dict(alpha=0.05, reduction_per_step=2e-3))
        self.assertEqual(CF.choose(cands, 1e-3), 3)
        self.assertTrue(CF.eligible(dict(alpha=0.1, reduction_per_step=1e-3), 1e-3))

    def test_writer_view(self):
        self.assertEqual(writer.cf_mark(0.9, 'x', 0.05), '[model: 0.90]')
        self.assertEqual(writer.cf_mark(0.1, 'x', 0.7), '[model: 0.10; preferred x (0.70)]')
        t = writer.cf_trajectory_text(1, 'TASK: t', [('> a\n   obs', '[model: 0.10]'), ('> b', '[model: 0.90]')])
        self.assertEqual(t, '### Task 1\nTASK: t\n1. > a  [model: 0.10]\n   obs\n2. > b  [model: 0.90]')
        p = writer.cf_prompt(['T1', 'T2'])
        self.assertTrue(p.startswith('You are studying expert demonstrations') and '2 tasks' in p and 'T1\n\nT2' in p)
        self.assertTrue(writer.cf_well_formed('A note.') and not writer.cf_well_formed('  ') and not writer.cf_well_formed('x' * 2000))

    def test_env_views(self):
        st = dict(goal='g', url='http://h:1/a/b?q=1', title='Orders', axtree="RootWebArea 'Orders'\n[952] textbox 'from'")
        self.assertEqual(W.writer_action(st, "click('952')"), "click('952')  (textbox 'from')")
        self.assertEqual(W.writer_step(st, "click('952')", 'ignored'), "[/a/b?q=1 | Orders] click('952')  (textbox 'from')")
        self.assertEqual(W.writer_header(st), 'TASK: g')
        a = dict(init_obs=' room\nYour task is to: x. ', steps=[], admissible=[])
        self.assertEqual(A.writer_header(a), 'room\nYour task is to: x.')
        self.assertEqual(A.writer_step(a, 'open drawer 1', 'You open  the drawer 1.'), '> open drawer 1\n   You open the drawer 1.')


if __name__ == '__main__':
    unittest.main()
