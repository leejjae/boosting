"""b2lr (ver1/boost2.py): the pieces (B_k, the writer prompts) and the rules of the round loop on a fake LLM (no GPU, no
vLLM; the demonstrations are the stored ALFWorld ones, the policy is the ReAct form on sampled thoughts):
  - alpha = nu * min(alpha_all, alpha_unseen); a candidate is eligible when alpha > 0 and L_U falls by >= min_gain per step
  - the eligible candidate with the largest training-loss reduction is adopted
  - a step is read at most once (adopted or not), the coefficients sum to at most 1, the loss never rises
"""
import json
import re
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import offline_harness as H  # noqa: E402  (puts ROOT on sys.path)
from boost import writer  # noqa: E402
from boost.core import Problem  # noqa: E402

DEMOS = H.ROOT / 'data/alfworld_room_demos.json'
WRITER = 'You are studying expert demonstrations'


class Fake(H.Fake):
    """The writer answers in the 3-line format; every third seed gives a malformed answer (drawn again by write_one)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.writer_prompts = []

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if user_prompt.startswith(WRITER):
            self.writer_prompts.append(user_prompt)
            k = (seed or 0) % 97
            if (seed or 0) % 3 == 0:
                return ['A plain sentence, not in the format.'] * n
            return [f'Situation: the target is not in sight ({k}).\nAction: open the closest closed receptacle; do not walk on.\n'
                    'Evidence: the opened receptacle listed its contents.'] * n
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


def boost(fake, *extra, rounds=4, group='living_room'):
    H.FAKE = fake
    H.SHIM.from_port = lambda port, **kw: fake
    B2 = H.load('boost2')
    with tempfile.TemporaryDirectory() as d:
        H.run(B2, '--env', 'alfworld', '--demos', DEMOS, '--groups', group, '--rounds', rounds, '--thought_samples', 2,
              '--workers', 2, '--out', d, *extra)
        return json.loads((Path(d) / f'{group}.json').read_text())


class TestPieces(unittest.TestCase):
    def test_wrong_argmax_skips_the_expert_action(self):
        base = np.log([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [1.0, 1.0, 1.0]])
        mask = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 0]], bool)
        P = Problem(base, mask, [0, 2, 0], [0, 1, 2])
        self.assertEqual(P.wrong_argmax(P.scores()).tolist(), [1, 1, -1])  # the last position has one class only

    def test_select_batch_ranks_by_loss_and_skips_excluded(self):
        B2 = H.load('boost2')
        losses = np.array([0.1, 3.0, 50.0, 60.0, 2.0])
        self.assertEqual(B2.select_batch(losses, set(), 2), [3, 2])
        self.assertEqual(B2.select_batch(losses, {3, 2}, 2), [1, 4])
        self.assertEqual(B2.select_batch(losses, {0, 1, 2, 3, 4}, 2), [])

    def test_writer_prompts(self):
        good = 'Situation: holding the object.\nAction: go to the microwave; do not search on.\nEvidence: the door must be open.'
        self.assertTrue(writer.b2_well_formed(good))
        self.assertFalse(writer.b2_well_formed('Situation: x.\nEvidence: y.'))
        self.assertFalse(writer.b2_well_formed('Go to the microwave.'))
        steps = [writer.b2_step_text(1, 'You are in a kitchen.', 'open drawer 1', 'You open the drawer 1.', 'go to sink 1'),
                 writer.b2_step_text(2, 'You are in a kitchen.', 'take mug 1', None, None)]
        self.assertIn("MODEL'S WRONG CHOICE: go to sink 1", steps[0])
        self.assertIn('RESPONSE TO THE EXPERT ACTION: You open the drawer 1.', steps[0])
        self.assertNotIn('WRONG', steps[1])
        p = writer.b2_prompt(steps)
        self.assertTrue(p.startswith(WRITER) and 'Output only the 3 lines' in p)
        traj = writer.b2_trajectory_text(1, 'Task: put a mug in the sink.', ['open drawer 1\nYou open it.', 'take mug 1\nTaken.'], {1: 1})
        t = writer.b2_traj_prompt([traj], steps)
        self.assertTrue(t.startswith(WRITER) and '>>> MARKED STEP' in t and 'Output only the 3 lines' in t)
        self.assertNotIn('>>> MARKED STEP', p)


class TestRounds(unittest.TestCase):
    def check(self, rec):
        self.assertEqual((rec['status'], rec['method'], rec['policy'], rec['prompt_mode'], rec['K']), ('complete', 'boost2', 'think', 'loo', 3))
        pr = rec['params']
        self.assertEqual((pr['alpha_rule'], pr['learning_rate'], pr['candidates'], pr['B']), ('min', 0.9, 3, 2))
        nu, gain = pr['learning_rate'], pr['min_gain']
        seen, total, prev = set(), 0.0, rec['stage0']['mean_step_loss']
        for r in rec['rounds']:
            shown = {(s['demo'], s['t']) for s in r['B']}
            self.assertFalse(shown & seen, 'a step was read twice')
            seen |= shown
            self.assertAlmostEqual(r['line_search_hi'], min(1.0, 1.0 - total), places=9)
            self.assertAlmostEqual(r['mean_loss'], prev, places=9)
            cs = r['candidates']
            self.assertTrue(1 <= len(cs) <= 3 and len({c['feedback'] for c in cs}) == len(cs))
            for c in cs:
                self.assertAlmostEqual(c['alpha_rule'], nu * min(c['alpha_all'], c['alpha_unseen']), places=12)
                self.assertEqual(c['eligible'], c['alpha_rule'] > 0 and c['reduction_unseen_per_step'] >= gain)
                self.assertEqual(c['alpha'], c['alpha_rule'] if c['eligible'] else 0.0)
                self.assertLessEqual(c['alpha'], r['line_search_hi'] + 1e-12)
            ok = [c for c in cs if c['alpha'] > 0]
            chosen = [c for c in cs if c['chosen']]
            self.assertEqual((r['adopted'], len(chosen)), (bool(ok), int(bool(ok))))
            if r['adopted']:
                self.assertEqual(chosen[0]['reduction'], max(c['reduction'] for c in ok))
                self.assertLessEqual(r['mean_loss_after'], r['mean_loss'] + 1e-9)
                u = r['unseen_loss']
                self.assertLessEqual(u['after'], u['before'] + 1e-9)
                self.assertFalse(set(u['demos']) & set(r['read_demos']))
                total += chosen[0]['alpha']
            else:
                self.assertEqual(r['mean_loss_after'], r['mean_loss'])
            prev = r['mean_loss_after']
        fb = rec['feedbacks']
        self.assertEqual([f['round'] for f in fb], [r['round'] for r in rec['rounds'] if r['adopted']])
        self.assertLessEqual(sum(f['alpha'] for f in fb), 1.0 + 1e-9)
        self.assertAlmostEqual(rec['final']['alpha_sum'], sum(f['alpha'] for f in fb), places=12)
        self.assertEqual(rec['final']['taken_steps'] + rec['final']['excluded_steps'], len(seen))
        self.assertIn('t0', rec['final'])

    def test_steps_context(self):
        fake = Fake(model='fake')
        rec = boost(fake, rounds=5)
        self.check(rec)
        self.assertTrue(rec['feedbacks'], 'the fake notes should be adopted at least once; change the fake if this fails')
        self.assertTrue(any(c['writer_samples'] > 1 for r in rec['rounds'] for c in r['candidates']), 'no malformed sample was drawn again')
        self.assertTrue(all('>>> MARKED STEP' not in p and "MODEL'S WRONG CHOICE:" in p for p in fake.writer_prompts))

    def test_trajectory_context_and_no_wrong_action(self):
        fake = Fake(model='fake')
        rec = boost(fake, '--writer_context', 'trajectory', '--no_wrong_action', rounds=3)
        self.check(rec)
        self.assertTrue(all('>>> MARKED STEP' in p and "MODEL'S WRONG CHOICE:" not in p for p in fake.writer_prompts))

    def test_B_must_leave_an_unread_demonstration(self):
        with self.assertRaises(AssertionError):
            boost(Fake(model='fake'), '--B', 3, rounds=1)

    def test_stops_when_no_candidate_step_is_left(self):
        note = 'Situation: any.\nAction: any.\nEvidence: any.'
        strip = lambda u: re.sub(r'NOTES:\n.*?Use the notes when they apply to the current situation\.\n\n', '', u, flags=re.S)

        class Useless(Fake):  # every note is the same text and changes no prompt the policy reads: none is ever eligible
            def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
                if user_prompt.startswith(WRITER):
                    return [note] * n
                u = strip(user_prompt)  # the sampling seed of the policy hashes the prompt: take it from the prompt without the note
                return super().chat(sys_prompt, u, n=n, temperature=temperature, max_tokens=max_tokens,
                                    seed=None if seed is None else zlib.crc32(u.encode()), stop=stop)

            def complete(self, prefix_text, n=1, temperature=0.0, max_tokens=200, seed=None, stop=None):
                return super().complete(strip(prefix_text), n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)

            def score_after(self, sys_prompt, user_prompt, lead, answers):
                return super().score_after(sys_prompt, strip(user_prompt), lead, answers)

        rec = boost(Useless(model='fake'), rounds=40)
        n = rec['stage0']['n_steps']
        self.check(rec)
        self.assertEqual(rec['final']['stop'], 'no candidate step left')
        self.assertEqual(len(rec['rounds']), (n + 1) // 2)
        self.assertEqual((rec['final']['n_feedbacks'], rec['final']['excluded_steps']), (0, n))
        self.assertAlmostEqual(rec['final']['mean_step_loss'], rec['stage0']['mean_step_loss'], places=12)


if __name__ == '__main__':
    unittest.main()
