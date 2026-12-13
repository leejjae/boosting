"""Checks of ver1/rl2.py on a tiny hand-made room with a fake LLM (no network, no GPU): the teacher's view, the lesson
parser, the cosine selection, the two alpha scopes, the variants, the evaluation forms, and the v2 rollout data."""
import json
import math
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'ver1'))
sys.path.insert(2, str(ROOT / 'tests'))
import rl2  # noqa: E402
import rl_room as R  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402

ADM = ['go to a', 'go to b', 'look']


def step(probs, action, obs='ok', adm=ADM):
    return dict(admissible=adm, logp=[math.log(p) for p in probs], action=action, observation=obs)


def room():
    """Instruction 0: 2 of 4 succeed (they go to a first). Instruction 1: 1 of 2. Instruction 2: all succeed (no signal)."""
    p = [.5, .3, .2]
    good = [step(p, 'go to a', 'you see the key'), step(p, 'look', 'done')]
    bad = [step(p, 'go to b', 'nothing here'), step(p, 'look', 'nothing'), step(p, 'look', 'nothing')]
    i0 = dict(id='x:0', goal='find the key', init_obs='room 0. Your task is to: find the key.',
              runs=[dict(success=True, steps=good), dict(success=True, steps=good),
                    dict(success=False, steps=bad), dict(success=False, steps=bad)])
    i1 = dict(id='x:1', goal='find the cup', init_obs='room 1. Your task is to: find the cup.',
              runs=[dict(success=True, steps=[step(p, 'go to b', 'you see the cup')]),
                    dict(success=False, steps=[step(p, 'go to a', 'nothing here')])])
    i2 = dict(id='x:2', goal='look around', init_obs='room 2. Your task is to: look around.',
              runs=[dict(success=True, steps=[step(p, 'look')]), dict(success=True, steps=[step(p, 'go to a')])])
    return [i0, i1, i2]


class Teacher(FakeLLM):
    """FakeLLM plus the rl2 teacher: a well-formed lesson that differs with the seed."""

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if 'Lesson: ONE rule' in user_prompt:
            self.calls.append(('teacher', seed))
            return [f'Analysis: the successful attempts went to a.\nLesson:\nSituation: the target is not visible ({seed})\n'
                    'Action: go to the receptacle; do not look\nEvidence: the receptacle showed the target'] * n
        return super().chat(sys_prompt, user_prompt, n, temperature, max_tokens, seed, stop)


def fake_pols(n=8, cache=None):
    from boost.envs import alfworld as A
    from boost.store import KV
    from boost.think import SampledThinkPolicy
    pol = SampledThinkPolicy(Teacher(), A, KV(cache) if cache else None, workers=4, n=max(n, 2), temperature=0.7, seed=0)
    pol.n, pol.eps = n, 0.0
    return [pol]


class TestTeacherView(unittest.TestCase):
    def test_prompt_marks_and_split(self):
        ins = room()
        T = R.Table(ins)
        prompt, info = rl2.teacher_prompt(T, T.base, 0, ins[0], 'kitchen')
        self.assertIn('2 attempts SUCCEEDED and 2 FAILED', prompt)
        self.assertIn('### Attempt 1: SUCCESS in 2 steps', prompt)
        self.assertIn('### Attempt 3: FAILED after 3 steps', prompt)
        self.assertIn('1. [MORE!] go to a -> you see the key', prompt)
        self.assertIn('1. [LESS!] go to b -> nothing here', prompt)
        self.assertIn('SPLIT: go to a: 2 attempts, 2 succeeded | go to b: 2 attempts, 0 succeeded', prompt)
        self.assertIn('TASK: find the key', prompt)
        self.assertNotIn('find the cup', prompt)  # the other instructions are not shown
        self.assertEqual(info['cells'], 10)
        self.assertEqual(info['split_states'], 1)

    def test_no_marks_without_signal(self):
        ins = room()
        T = R.Table(ins)
        prompt, info = rl2.teacher_prompt(T, T.base, 2, ins[2], 'kitchen')
        self.assertEqual(info['grad_max'], 0.0)
        self.assertEqual(info['marks'], {})
        self.assertNotIn('. [MORE', prompt)
        self.assertNotIn('. [LESS', prompt)

    def test_notes_are_listed(self):
        ins = room()
        T = R.Table(ins)
        prompt, _ = rl2.teacher_prompt(T, T.base, 0, ins[0], 'kitchen', notes=['Situation: s\nAction: a; b\nEvidence: e'])
        self.assertIn('do not repeat them):\nSituation: s', prompt)

    def test_lesson_parser(self):
        out = 'Analysis: x. In this Situation: nothing.\n\nLesson:\n**Situation:** the target is not visible\n' \
              '- Action: open it; do not examine\nEvidence: it opened\nextra line'
        self.assertEqual(rl2.lesson_of(out), 'Situation: the target is not visible\nAction: open it; do not examine\nEvidence: it opened')
        self.assertEqual(rl2.lesson_of('Analysis only.'), '')
        self.assertEqual(rl2.lesson_of('Situation: a\nEvidence: b'), '')


class TestScores(unittest.TestCase):
    def test_cosine_sign_and_scope(self):
        ins = room()
        T = R.Table(ins)
        grp = np.array([c['g'] for c in T.cells])
        own = np.where(grp == 0)[0]
        up = np.zeros_like(T.base)
        up[:, 0] = 1.0  # raises 'go to a': what the successful attempts of instruction 0 did
        c_up, d_up = rl2.cosine(T, T.base, up, own)
        c_dn, d_dn = rl2.cosine(T, T.base, -up, own)
        self.assertGreater(c_up, 0)
        self.assertAlmostEqual(c_up, -c_dn, places=9)
        self.assertAlmostEqual(d_up, T.dJ(T.base, np.where((grp == 0)[:, None], up, 0.0)), places=9)
        c_other, _ = rl2.cosine(T, T.base, up, np.where(grp == 1)[0])  # instruction 1 succeeded by going to b
        self.assertLess(c_other, 0)
        self.assertEqual(rl2.cosine(T, T.base, up, np.where(grp == 2)[0])[1], 0.0)

    def test_null_restores_advantages(self):
        ins = room()
        T = R.Table(ins)
        A0 = T.A.copy()
        up = np.zeros_like(T.base)
        up[:, 0] = 1.0
        a, _ = R.line_search(T, T.base, up)
        p = rl2.null_p(T, T.base, up, T.J(T.base + a * up) - T.J(T.base), n=50)
        np.testing.assert_allclose(T.A, A0)
        self.assertTrue(0.0 <= p <= 1.0)


class TestBoost(unittest.TestCase):
    def run_variant(self, variant, cache=None, **kw):
        cfg = rl2.VARIANTS[variant]
        pols = fake_pols(cfg['n'], cache)
        return rl2.boost_room('kitchen', room(), pols, cfg, workers=2, log=lambda *a: None, **kw), pols

    def test_main(self):
        res, pols = self.run_variant('main')
        self.assertEqual(res['stage0']['mixed'], ['x:0', 'x:1'])
        self.assertEqual([(s['k'], s['instr']) for s in res['steps']], [(1, 'x:0'), (1, 'x:1'), (2, 'x:0'), (2, 'x:1')])
        for s in res['steps']:
            if 'candidates' in s:
                self.assertEqual(len(s['candidates']), 3)
                self.assertEqual(s['chosen'], int(np.argmax([c['cos'] for c in s['candidates']])))
            if 'text' in s:
                self.assertEqual(s['alpha'], s['alpha_room'])
                self.assertGreaterEqual(s['gain'], 0.0)
                self.assertAlmostEqual(s['gain'], s['gain_own'] + s['gain_rest'], places=9)
        self.assertEqual(len(res['texts']), len(res['alphas']))
        self.assertTrue(all(a > 0 for a in res['alphas']))
        self.assertGreaterEqual(res['J_last'], res['J_first'])
        self.assertEqual(len(res['rounds_of']), len(res['texts']))

    def test_c1_has_one_candidate(self):
        res, _ = self.run_variant('c1')
        self.assertTrue(all(len(s['candidates']) == 1 for s in res['steps'] if 'candidates' in s))

    def test_own_scope_uses_own_alpha(self):
        res, _ = self.run_variant('own')
        for s in res['steps']:
            if 'text' in s:
                self.assertEqual(s['alpha'], s['alpha_own'])

    def test_t4_samples_four_thoughts(self):
        res, pols = self.run_variant('t4')
        self.assertEqual(pols[0].n, 4)
        self.assertEqual(res['cfg']['n'], 4)

    def test_rerun_from_cache_is_identical(self):
        with tempfile.TemporaryDirectory() as d:
            a, _ = self.run_variant('main', cache=f'{d}/c.sqlite')
            b, pols = self.run_variant('main', cache=f'{d}/c.sqlite')
            self.assertEqual(a['texts'], b['texts'])
            np.testing.assert_allclose(a['alphas'], b['alphas'])
            self.assertFalse([c for c in pols[0].llm.calls if c[0] in ('teacher', 'score_after')])  # all from the cache

    def test_max_instr_and_rounds(self):
        res, _ = self.run_variant('main', rounds=1, max_instr=1)
        self.assertEqual([(s['k'], s['instr']) for s in res['steps']], [(1, 'x:0')])


class TestEval(unittest.TestCase):
    def test_forms(self):
        pol = fake_pols(8)[0]
        st = dict(init_obs='room 0. Your task is to: find the key.', steps=[], admissible=ADM)
        outer = ThreadPoolExecutor(max_workers=3)
        F0, base = rl2.step_dist(pol, st, ADM, 'ens', [], [], outer)
        np.testing.assert_allclose(F0, base)
        self.assertAlmostEqual(float(np.exp(base).sum()), 1.0, places=6)
        note = 'Situation: s\nAction: a; b\nEvidence: e'
        F1, _ = rl2.step_dist(pol, st, ADM, 'ens', [note], [0.5], outer)
        self.assertEqual(F1.shape, base.shape)
        Fz, _ = rl2.step_dist(pol, st, ADM, 'ens', [note], [0.0], outer)
        np.testing.assert_allclose(Fz, base)
        one = fake_pols(1)[0]
        Fp, bp = rl2.step_dist(one, st, ADM, 'prompt', [note], [0.5], outer)
        self.assertIsNone(bp)
        self.assertAlmostEqual(float(np.exp(Fp).sum()), 1.0, places=6)

    def test_arm_lessons(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'boost' / 'main'
            p.mkdir(parents=True)
            (p / 'kitchen.json').write_text(json.dumps(dict(texts=['a', 'b', 'c'], alphas=[.1, .2, .3], rounds_of=[1, 1, 2])))
            self.assertEqual(rl2.arm_lessons('main', 'kitchen', d), (['a', 'b', 'c'], [.1, .2, .3]))
            self.assertEqual(rl2.arm_lessons('main_r1', 'kitchen', d), (['a', 'b'], [.1, .2]))
            self.assertEqual(rl2.arm_lessons('main_prompt', 'kitchen', d)[0], ['a', 'b', 'c'])
            self.assertEqual(rl2.arm_lessons('pibar4', 'kitchen', d), ([], []))


class TestData(unittest.TestCase):
    def test_v2_file(self):
        if not rl2.ROLLOUTS.exists():
            self.skipTest('no data/alf_rollouts_pibar_v2.json')
        from baselines.run import rollout_episodes
        data = json.loads(rl2.ROLLOUTS.read_text())
        pools = json.loads(R.DEMOS.read_text())['groups']
        for r in rl2.ROOMS:
            rows = data['groups'][r]
            self.assertEqual([x['pool_position'] for x in rows], list(rl2.PICKS[r]))
            self.assertEqual(sorted(x['task_type'] for x in rows), sorted(d['task_type'] for d in pools[r][:3]))
            for x in rows:
                self.assertEqual(len(x['runs']), 8)
                self.assertGreaterEqual(sum(run['success'] for run in x['runs']), 1)
            self.assertEqual(len(rollout_episodes(rl2.ROLLOUTS, r)), 24)
            T = R.Table(rows)
            self.assertAlmostEqual(float(np.abs(np.exp(T.base) * T.mask).sum(1).mean()), 1.0, places=3)


if __name__ == '__main__':
    unittest.main()
