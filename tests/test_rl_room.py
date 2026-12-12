"""Checks of ver1/rl_room.py (Table, clipped J, gradient, line search, smoothing) on a tiny hand-made room, and of the
shared rollout data as baselines/run.py reads it."""
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'ver1'))
import rl_room  # noqa: E402


def step(adm, probs, action, obs='ok'):
    return dict(admissible=adm, logp=[math.log(p) for p in probs], action=action, observation=obs)


def room():
    """Two instructions: the first has 1 success of 2 attempts, the second 2 of 2 (no signal)."""
    adm = ['go to a', 'go to b']
    i1 = dict(id='x:0', init_obs='room 1', runs=[dict(success=True, steps=[step(adm, [.6, .4], 'go to a')]),
                                                 dict(success=False, steps=[step(adm, [.6, .4], 'go to b')])])
    i2 = dict(id='x:1', init_obs='room 2', runs=[dict(success=True, steps=[step(adm, [.5, .5], 'go to a')]),
                                                 dict(success=True, steps=[step(adm, [.5, .5], 'go to b')])])
    return [i1, i2]


class TestTable(unittest.TestCase):
    def test_advantage_per_instruction(self):
        T = rl_room.Table(room())
        np.testing.assert_allclose(T.A, [.5, -.5, 0, 0])

    def test_states_of_different_instructions_differ(self):
        T = rl_room.Table(room())
        self.assertEqual(T.sid[0], T.sid[1])  # same instruction, same (initial) state
        self.assertNotEqual(T.sid[0], T.sid[2])  # same empty history, other instruction

    def test_gradient_round1(self):
        T = rl_room.Table(room())
        gs, mag = T.grad_states(T.base)
        s = int(T.sid[0])  # A = +.5 took a, A = -.5 took b, pi = (.6, .4)
        self.assertAlmostEqual(gs[s]['go to a'], .5 * (1 - .6) - .5 * (0 - .6))
        self.assertAlmostEqual(gs[s]['go to b'], .5 * (0 - .4) - .5 * (1 - .4))
        self.assertAlmostEqual(mag[int(T.sid[2])], 0.0)

    def test_clip_and_line_search(self):
        T = rl_room.Table(room())
        h = np.zeros_like(T.base)
        h[:, 0], h[:, 1] = 1.0, -1.0  # raises a everywhere: good for both cells of the first instruction
        a, info = rl_room.line_search(T, T.base, h)
        self.assertGreater(info['dJ0'], 0)
        self.assertGreater(a, 0)
        self.assertGreater(T.J(T.base + a * h), T.J(T.base))
        rho = T.rho(T.base + h)
        self.assertLessEqual(T.J_cells(T.base + h)[0], .5 * (1 + rl_room.EPS) + 1e-12)  # gain clipped
        self.assertGreater(rho[0], 1 + rl_room.EPS)

    def test_log_smooth_bounds_h(self):
        lp_a = np.log([1 - 1e-20, 1e-20, 1e-30])
        lp_b = np.log([0.875, 0.125, 1e-30])
        h = rl_room.log_smooth(lp_b) - rl_room.log_smooth(lp_a)
        self.assertLess(np.abs(h).max(), math.log(3 / rl_room.H_EPS))


class TestSharedRollouts(unittest.TestCase):
    def test_data_file(self):
        if not rl_room.ROLLOUTS.exists():
            self.skipTest('no data/alf_rollouts_pibar.json')
        from baselines.run import rollout_episodes
        data = json.loads(rl_room.ROLLOUTS.read_text())
        for r in rl_room.ROOMS:
            self.assertEqual(len(data['groups'][r]), rl_room.N_INSTR)
            eps = rollout_episodes(rl_room.ROLLOUTS, r)
            self.assertEqual(len(eps), rl_room.N_INSTR * 8)
            for e in eps:
                self.assertTrue(e['steps'])
                for s in e['steps']:
                    self.assertIn(s['action'], s['admissible'])
            T = rl_room.Table(data['groups'][r])
            for g in range(rl_room.N_INSTR):
                self.assertAlmostEqual(float(T.adv_run[T.grp_run == g].sum()), 0.0, places=9)


if __name__ == '__main__':
    unittest.main()
