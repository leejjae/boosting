"""ver2 TaskLearner with fake models (no LLM): rounds, adoption, observation records, re-fit and restore."""
import math
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ver2'))
from learner import TaskLearner  # noqa: E402

GOOD = 'Condition: drawers\nAction: open\nResult: empty'
BAD = 'Condition: drawers\nAction: open\nResult: full of apples'


class FakeLLM:
    model = 'fake'

    def chat(self, sys_prompt, prompt, n=1, **kw):
        return [GOOD, BAD][:n]


class FakeWM:
    """Two classes + other per token; the observed token is 'empty' (class 0) for every transition. GOOD raises it."""

    def base_classes(self, s, a, target):
        rows = [list(np.log([0.3, 0.6, 0.1]))]
        return [[1, 2]], [0], rows

    def teacher_rows(self, s, a, target, cls, texts):
        p = [0.3, 0.6, 0.1]
        if any(GOOD in t for t in texts):
            p = [0.8, 0.15, 0.05]
        if any(BAD in t for t in texts):
            p = [0.1, 0.85, 0.05]
        return [list(np.log(p))]


class FakePolicy:
    llm = FakeLLM()

    def log_probs(self, state, cands, demos, sets):
        return [np.log(np.ones(len(cands)) / len(cands)) for _ in sets]


env = types.SimpleNamespace(render_transition=lambda s, a, t: f'{a} -> {t}', record_line=lambda s, a, t: f'{a} -> {t}')


class TestLearner(unittest.TestCase):
    def test_round_adopts_good_description(self):
        L = TaskLearner(env, FakePolicy(), FakeWM(), m=1, N=2, T=1, workers=1, log=lambda s: None)
        log = L.after_trial(1, [(None, f'open drawer {i}', 'empty') for i in range(5)])
        self.assertEqual(len(L.feedbacks), 1)
        f = L.feedbacks[0]
        self.assertEqual((f['kind'], f['text']), ('description', GOOD))
        self.assertEqual(f['alpha'], 1.0)  # every transition agrees -> still descending at the upper bound
        cands = {c['text']: c for c in log['rounds'][0]['candidates']}
        self.assertGreater(cands[GOOD]['check'], 0)
        self.assertLess(cands[BAD]['check'], 0)
        self.assertLess(log['token_loss_after'], log['token_loss_before'])

    def test_record_when_nothing_passes(self):
        class OnlyBad(FakeLLM):
            def chat(self, *a, **kw):
                return [BAD]
        pol = FakePolicy()
        pol.llm = OnlyBad()
        L = TaskLearner(env, pol, FakeWM(), m=2, N=1, T=1, workers=1, log=lambda s: None)
        L.after_trial(1, [(None, f'open drawer {i}', 'empty') for i in range(4)])
        self.assertEqual(L.feedbacks[0]['kind'], 'record')
        self.assertEqual(L.feedbacks[0]['alpha'], 1.0)
        self.assertEqual(len(L.feedbacks[0]['A']), 2)

    def test_records_are_one_term_and_never_repeated(self):
        """Records enter the loss as ONE alpha-1 teacher (all record texts in one prompt, as at action time), and a
        transition is recorded once: k identical records used to extrapolate the teacher k times (loss rose per round)."""
        class OnlyBad(FakeLLM):
            def chat(self, *a, **kw):
                return [BAD]

        class RecWM(FakeWM):
            seen = []

            def teacher_rows(self, s, a, target, cls, texts):
                if any(t.startswith('Observed earlier') for t in texts):
                    RecWM.seen.append(len(texts))
                    return [list(np.log([0.7, 0.2, 0.1]))]
                return super().teacher_rows(s, a, target, cls, texts)
        pol = FakePolicy()
        pol.llm = OnlyBad()
        L = TaskLearner(env, pol, RecWM(), m=3, N=1, T=5, workers=1, log=lambda s: None)
        log = L.after_trial(1, [(None, f'open drawer {i}', 'empty') for i in range(3)])
        self.assertEqual([f['kind'] for f in L.feedbacks], ['record'])           # round 2 has nothing new to record
        self.assertIn('already recorded', log['rounds'][1]['stop'])  # all 3 recorded in round 1
        self.assertLess(log['token_loss_after'], log['token_loss_before'])
        log2 = L.after_trial(2, [(None, f'open drawer {i}', 'empty') for i in range(3, 6)])
        self.assertEqual([f['kind'] for f in L.feedbacks], ['record', 'record'])  # the new transitions, once
        self.assertEqual(sorted(t for f in L.feedbacks for t in f['A']), list(range(6)))
        self.assertIn(2, RecWM.seen)                                              # both records in one prompt
        one = log['rounds'][0]['mean_token_loss_after']
        self.assertAlmostEqual(log2['token_loss_after'], one, places=9)           # same teacher rows -> same loss as 1 record
        sets, alphas = L.teacher_sets()
        self.assertEqual((len(sets), alphas, len(sets[-1])), (1, [1.0], 2))

    def test_restore_and_second_trial(self):
        L = TaskLearner(env, FakePolicy(), FakeWM(), m=1, N=2, T=2, workers=1, log=lambda s: None)
        L.after_trial(1, [(None, f'open drawer {i}', 'empty') for i in range(3)])
        M = TaskLearner(env, FakePolicy(), FakeWM(), m=1, N=2, T=2, workers=1, log=lambda s: None)
        M.load(L.to_dict())
        M.after_trial(2, [(None, 'open drawer 9', 'empty')])
        self.assertEqual(len(M.transitions), 4)
        self.assertTrue(all(('f0', t) in M.rows for t in range(4)))
        sets, alphas = M.teacher_sets()
        self.assertEqual(len(sets), len(alphas))
        score, base = M.policy_scores(None, ['a', 'b'])
        self.assertAlmostEqual(float(np.exp(score).sum()), 1.0)


if __name__ == '__main__':
    unittest.main()
