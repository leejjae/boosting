"""Checks of ver1/rl3.py and the rl3 parts of baselines/ (repeated batches) with a fake LLM (no network, no GPU): the
step distributions of the thought-sampled policy, the boosted policy, one round of boosting (clip width, one lesson per
instruction), the lessons of earlier rounds, and the baselines' thought-free actor (kept as an option)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'ver1'))
sys.path.insert(2, str(ROOT / 'tests'))
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import rl2  # noqa: E402
import rl3  # noqa: E402
import rl_room as R  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402

ADM = ['go to a', 'go to b', 'look']


class Teacher(FakeLLM):
    """FakeLLM plus the teacher: a well-formed lesson whose action line differs with the seed (so the notes block, which
    the fake scorer reads at the end of the prompt, differs between candidates)."""

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if 'Lesson: ONE rule' in user_prompt:
            self.calls.append(('teacher', seed))
            return [f'Analysis: the successful attempts went to a.\nLesson:\nSituation: the target is not visible\n'
                    f'Action: go to the receptacle {seed % 7}\nEvidence: attempt {seed % 5} showed the target'] * n
        return super().chat(sys_prompt, user_prompt, n, temperature, max_tokens, seed, stop)


def pols(n=4):
    from boost.envs import alfworld as A
    from boost.think import SampledThinkPolicy
    pol = SampledThinkPolicy(Teacher(), A, None, workers=4, n=max(n, 2), temperature=0.7, seed=0)
    pol.n, pol.eps = n, 0.0
    return [pol]


def base_lp(pol, st, adm=ADM):
    return rl3.step_dist(pol, st, adm, form='base')[0]


def stored(pol, init_obs, hist, action, obs):
    st = dict(init_obs=init_obs, steps=list(hist), admissible=ADM)
    lp = base_lp(pol, st)
    return dict(admissible=ADM, logp=list(lp), logp0=list(lp), action=action, observation=obs)


def room(pol):
    """Instruction 0: 2 of 4 succeed. Instruction 1: 1 of 2. Instruction 2: all succeed (no signal)."""
    def run(init, plan, ok):
        hist, steps = [], []
        for a, o in plan:
            steps.append(stored(pol, init, hist, a, o))
            hist.append((a, o))
        return dict(success=ok, steps=steps)
    i0 = 'room 0. Your task is to: find the key.'
    good = [('go to a', 'you see the key'), ('look', 'done')]
    bad = [('go to b', 'nothing here'), ('look', 'nothing'), ('look', 'nothing')]
    i1 = 'room 1. Your task is to: find the cup.'
    i2 = 'room 2. Your task is to: look around.'
    return [dict(id='x:0', goal='find the key', init_obs=i0, runs=[run(i0, good, True), run(i0, good, True),
                                                                    run(i0, bad, False), run(i0, bad, False)]),
            dict(id='x:1', goal='find the cup', init_obs=i1, runs=[run(i1, [('go to b', 'you see the cup')], True),
                                                                    run(i1, [('go to a', 'nothing here')], False)]),
            dict(id='x:2', goal='look around', init_obs=i2, runs=[run(i2, [('look', 'ok')], True), run(i2, [('go to a', 'ok')], True)])]


class Policy(unittest.TestCase):
    def setUp(self):
        self.pol = pols()[0]
        self.st = dict(init_obs='room 0. Your task is to: find the key.', steps=[], admissible=ADM)

    def test_distributions_are_normalized(self):
        for form in ('base', 'ens', 'prompt'):
            lp, lp0, _ = rl3.step_dist(self.pol, self.st, ADM, ['note one', 'note two'], [0.3, 0.6], form)
            self.assertAlmostEqual(float(np.exp(lp).sum()), 1.0, places=9)
            if lp0 is not None:
                self.assertAlmostEqual(float(np.exp(lp0).sum()), 1.0, places=9)

    def test_no_lesson_is_the_base_actor(self):
        lp, lp0, _ = rl3.step_dist(self.pol, self.st, ADM, [], [], 'ens')
        np.testing.assert_allclose(lp, lp0)

    def test_boosted_policy_is_rl2s(self):
        texts, alphas = ['note one', 'note two'], [0.3, 0.6]
        F, base = rl2.step_dist(self.pol, self.st, ADM, 'ens', texts, alphas, ThreadPoolExecutor(3))
        lp, lp0, _ = rl3.step_dist(self.pol, self.st, ADM, texts, alphas, 'ens')
        np.testing.assert_allclose(lp0, base - np.logaddexp.reduce(base), atol=1e-9)
        np.testing.assert_allclose(lp, F - np.logaddexp.reduce(F), atol=1e-9)

    def test_thought_of_the_taken_action(self):
        _, _, (lps, smp) = rl3.step_dist(self.pol, self.st, ADM, form='base')
        for j in range(len(ADM)):
            t = rl3.thought_of(lps, smp, j)
            self.assertFalse(t.endswith('Action:'))


class Boosting(unittest.TestCase):
    def test_one_round(self):
        ps = pols()
        instrs = room(ps[0])
        eps_before = R.EPS
        res = rl3.boost_round('kitchen', instrs, ps, 1, workers=1, log=lambda *a: None)
        self.assertEqual(R.EPS, eps_before, 'the clip width of rl_room is put back')
        self.assertEqual(res['eps'], 0.5)
        self.assertEqual(res['stage0']['mixed'], ['x:0', 'x:1'])
        self.assertEqual([st['instr'] for st in res['steps']], ['x:0', 'x:1'], 'one step per mixed instruction')
        self.assertLessEqual(len(res['accepted']), 2)
        for st in res['steps']:
            if 'alpha' in st:
                self.assertTrue(0.0 <= st['alpha'] <= 1.0)
                self.assertGreaterEqual(st['gain'], -1e-12)
                self.assertLessEqual(len(st['candidates']), rl3.CANDS)

    def test_notes_are_not_adopted_again(self):
        ps = pols()
        instrs = room(ps[0])
        first = rl3.boost_round('kitchen', instrs, ps, 1, workers=1, log=lambda *a: None)
        texts = [a['text'] for a in first['accepted']]
        again = rl3.boost_round('kitchen', instrs, ps, 1, notes=texts, workers=1, log=lambda *a: None)
        for a in again['accepted']:
            self.assertNotIn(a['text'], texts)

    def test_lessons_by_round(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            b = dict(room='kitchen', rounds=[], texts=['a', 'b', 'c'], alphas=[.1, .2, .3], rounds_of=[1, 2, 2], instr_of=['x', 'y', 'z'])
            (Path(d) / 'boost').mkdir()
            (Path(d) / 'boost' / 'kitchen.json').write_text(json.dumps(b))
            self.assertEqual(rl3.lessons(d, 'kitchen', 0), ([], []))
            self.assertEqual(rl3.lessons(d, 'kitchen', 1), (['a'], [.1]))
            self.assertEqual(rl3.lessons(d, 'kitchen'), (['a', 'b', 'c'], [.1, .2, .3]))

    def test_seeds_differ_by_round(self):
        seeds = {rl3.roll_seed(r, g, i, k) for r in rl3.ROOMS for g in range(3) for i in range(8) for k in range(1, 5)}
        self.assertEqual(len(seeds), 4 * 3 * 8 * 4)


class BaselineActor(unittest.TestCase):
    def test_score_actor_without_guide_is_the_base_actor(self):
        from baselines.actors import AlfScore
        from boost.envs import alfworld as A
        llm = Teacher()
        actor = AlfScore(A, llm, [])
        st = dict(init_obs='room 0. Your task is to: find the key.', steps=[('look', 'ok')], admissible=ADM)
        self.assertEqual(actor.prompt(st, ''), A.policy_prompt(st, (), ()))
        p = actor.dist(st, '')
        self.assertAlmostEqual(sum(p), 1.0, places=9)
        self.assertIn('# Guide\nuse it', actor.prompt(st, 'use it')[0])
        a, info = actor.act(st, '', 5)
        self.assertIn(a, ADM)
        self.assertEqual(actor.act(st, '', 5)[0], a, 'the same seed samples the same action')


if __name__ == '__main__':
    unittest.main()
