"""boosting2 (ver1/boost2.py, spec_boosting2.md): the choice of B_k, the scoring steps, the writer formats and the
round loop on a fake LLM (no GPU, no vLLM; the demonstrations are the stored ALFWorld ones)."""
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
import boost.core  # noqa: E402,F401  (the package, before ver1/ goes on sys.path)
from boost import writer  # noqa: E402
from boost.core import Problem  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402

DEMOS = ROOT / 'data/alfworld_room_demos.json'


class Fake(FakeLLM):
    """The writer answers in the asked format; every third sample is malformed (drawn again by boost2.write_one)."""

    def chat(self, sys_prompt, user_prompt, n=1, temperature=0.0, max_tokens=512, seed=None, stop=None):
        if user_prompt.startswith('You are studying expert demonstrations'):
            self.calls.append(('writer', user_prompt))
            k = (seed or 0) % 97
            if (seed or 0) % 3 == 0:
                return ['A plain sentence, not in the format.'] * n
            if 'Observation: <' in user_prompt:
                return [f'Observation: a closed receptacle shows nothing until it is opened ({k}).'] * n
            lines = [f'Situation: the target is not in sight ({k}).', 'Action: open the closest closed receptacle; do not walk on.']
            if 'Evidence: <' in user_prompt:
                lines.append('Evidence: the opened receptacle listed its contents.')
            return ['\n'.join(lines)] * n
        return super().chat(sys_prompt, user_prompt, n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, stop=stop)


def load_boost2(fake):
    spec = importlib.util.spec_from_file_location('v1_boost2', ROOT / 'ver1' / 'boost2.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.LLM = types.SimpleNamespace(from_port=lambda port, **kw: fake)
    return mod


def run(mod, *argv):
    old = sys.argv
    sys.argv = ['x'] + [str(a) for a in argv]
    try:
        mod.main()
    finally:
        sys.argv = old


class TestPieces(unittest.TestCase):
    def test_wrong_argmax_skips_the_expert_action(self):
        base = np.log([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [1.0, 1.0, 1.0]])
        mask = np.array([[1, 1, 1], [1, 1, 1], [1, 0, 0]], bool)
        P = Problem(base, mask, [0, 2, 0], [0, 1, 2])
        self.assertEqual(P.wrong_argmax(P.scores()).tolist(), [1, 1, -1])  # the last position has one class only

    def test_select_batch_ranks_by_gradient_and_skips_excluded(self):
        B2 = load_boost2(Fake())
        losses = np.array([0.1, 3.0, 50.0, 60.0, 2.0])  # g saturates at 1.0 for 50 and 60: the loss still orders them
        self.assertEqual(B2.select_batch(losses, set(), 2), [3, 2])
        self.assertEqual(B2.select_batch(losses, {3, 2}, 2), [1, 4])
        self.assertEqual(B2.select_batch(losses, {0, 1, 2, 3, 4}, 2), [])

    def test_scoring_mask_units(self):
        B2 = load_boost2(Fake())
        pos = [dict(i=i) for i in (0, 0, 1, 1, 2, 2)]
        sel, read = B2.scoring_mask(pos, [1, 2], 'demo')
        self.assertEqual((sel.tolist(), read), ([False, False, False, False, True, True], [0, 1]))
        sel, read = B2.scoring_mask(pos, [1, 2], 'step')
        self.assertEqual(sel.tolist(), [True, False, False, True, True, True])

    def test_formats(self):
        good = 'Situation: holding the object.\nAction: go to the microwave; do not search on.\nEvidence: the door must be open.'
        self.assertTrue(writer.b2_well_formed(good))
        self.assertTrue(writer.b2_well_formed(good, 'rule'))  # a rule with an extra line is still a rule
        self.assertFalse(writer.b2_well_formed('Situation: x.\nEvidence: y.'))
        self.assertFalse(writer.b2_well_formed('Go to the microwave.'))
        self.assertTrue(writer.b2_well_formed('Observation: the drawer is closed.', 'obs'))
        self.assertFalse(writer.b2_well_formed(good, 'obs'))
        steps = [writer.b2_step_text(1, 'You are in a kitchen.', 'open drawer 1', 'You open the drawer 1.', 'go to sink 1'),
                 writer.b2_step_text(2, 'You are in a kitchen.', 'take mug 1', None, None)]
        self.assertIn("MODEL'S WRONG CHOICE: go to sink 1", steps[0])
        self.assertIn('RESPONSE TO THE EXPERT ACTION: You open the drawer 1.', steps[0])
        self.assertNotIn('WRONG', steps[1])
        for fmt, n in (('rule_evidence', 3), ('rule', 2), ('obs', 1)):
            p = writer.b2_prompt(steps, fmt)
            self.assertIn(f'Output only the {n} line', p)
            self.assertEqual('Evidence: <' in p, fmt == 'rule_evidence')


class TestRounds(unittest.TestCase):
    def boost(self, *extra, n_demos=3, B=2, rounds=6, group='living_room'):
        fake = Fake()
        B2 = load_boost2(fake)
        with tempfile.TemporaryDirectory() as d:
            run(B2, '--env', 'alfworld', '--demos', DEMOS, '--groups', group, '--n_demos', n_demos, '--B', B, '--rounds', rounds,
                '--workers', 2, '--out', d, *extra)
            return json.loads((Path(d) / f'{group}.json').read_text()), fake

    def check_rounds(self, rec, unit):
        excluded = set()
        for r in rec['rounds']:
            shown = {(s['demo'], s['t']) for s in r['B']}
            self.assertFalse(shown & excluded, 'a step of a round that ended with alpha = 0 was shown again')
            if unit == 'demo':
                self.assertFalse(set(r['read_demos']) & set(r['scoring']['demos']))
                self.assertEqual({s['demo'] for s in r['B']}, set(r['read_demos']))
            else:
                self.assertFalse(shown & {(s['demo'], s['t']) for s in r['scoring_steps']})
            self.assertLessEqual(r['scoring_loss_after'], r['scoring_loss_before'] + 1e-9)  # 5: never increases
            self.assertEqual(r['alpha'] > 0, r['check'] > 0)  # 5: adopted exactly when the inner product is positive
            self.assertEqual(r['adopted'], r['alpha'] > 0)
            self.assertTrue(0.0 <= r['alpha'] <= 1.0)
            self.assertAlmostEqual(sum(s['before'] - s['after'] for s in r['scoring_steps']), r['reduction'], places=6)
            for s in r['B']:
                self.assertNotEqual(s['wrong_action'], s['action'])
                self.assertAlmostEqual(s['g'], 1 - np.exp(-s['loss']), places=12)
            if not r['adopted']:
                excluded |= shown
            self.assertEqual(r['excluded_steps'], len(excluded))
        fb = rec['feedbacks']
        self.assertEqual([f['round'] for f in fb], [r['round'] for r in rec['rounds'] if r['adopted']])
        self.assertEqual(rec['final']['n_feedbacks'], len(fb))
        return excluded

    def test_leave_one_out_run(self):
        rec, fake = self.boost('--probes', 'rule,obs,nowrong')
        self.assertEqual((rec['version'], rec['method'], rec['K'], rec['prompt_mode']), ('ver1', 'boost2', 3, 'loo'))
        self.assertEqual(rec['params']['score_unit'], 'demo')
        self.assertEqual(len(rec['rounds']), 6)
        self.check_rounds(rec, 'demo')
        self.assertTrue(any(r['adopted'] for r in rec['rounds']) and any(not r['adopted'] for r in rec['rounds']),
                        'the fake notes should give both outcomes; change the fake if this fails')
        self.assertTrue(any(r['writer_samples'] > 1 for r in rec['rounds']), 'no malformed sample was drawn again')
        for r in rec['rounds']:
            self.assertEqual([p['probe'] for p in r['probes']], ['rule', 'obs', 'nowrong'])
            self.assertTrue(all({'check', 'alpha', 'reduction'} <= set(p) for p in r['probes']))
            if r['adopted']:
                self.assertEqual(r['read_loss']['n_steps'] + r['scoring']['n_steps'], rec['stage0']['n_steps'])
        prompts = [c[1] for c in fake.calls if c[0] == 'writer']
        full = [p for p in prompts if 'Evidence: <' in p]  # the run's own format: the feedback of the round and the nowrong probe
        self.assertTrue(any("MODEL'S WRONG CHOICE:" in p for p in full) and any("MODEL'S WRONG CHOICE:" not in p for p in full))
        self.assertTrue(all("MODEL'S WRONG CHOICE:" in p for p in prompts if 'Evidence: <' not in p))  # rule and obs probes
        self.assertTrue(all('RESPONSE TO THE EXPERT ACTION:' in p for p in prompts))

    def test_no_fewshot_and_no_wrong_action(self):
        rec, fake = self.boost('--no_fewshot', '--no_wrong_action', rounds=4)
        self.assertEqual(rec['prompt_mode'], 'none')
        self.check_rounds(rec, 'demo')
        self.assertTrue(all("MODEL'S WRONG CHOICE:" not in c[1] for c in fake.calls if c[0] == 'writer'))

    def test_step_unit_and_one_demonstration(self):
        rec, _ = self.boost('--score_unit', 'step', rounds=4)
        self.assertEqual(rec['params']['score_unit'], 'step')
        self.check_rounds(rec, 'step')
        self.assertEqual(rec['rounds'][0]['scoring']['n_steps'], rec['stage0']['n_steps'] - 2)
        rec, _ = self.boost(n_demos=1, B=3, rounds=3)  # 3.9: no demonstrations in the prompt, scoring inside the trajectory
        self.assertEqual((rec['prompt_mode'], rec['params']['score_unit'], rec['K']), ('none', 'step', 1))
        self.check_rounds(rec, 'step')

    def test_B_must_leave_a_scoring_demonstration(self):
        with self.assertRaises(AssertionError):
            self.boost(B=3, rounds=1)

    def test_stops_when_no_candidate_step_is_left(self):
        class Bad(Fake):  # a writer whose notes never help: every round ends with alpha = 0
            def score_many(self, sys_prompt, user_prompts, actions):
                return [[-1.0 - 3.0 * self._h(a) for a in actions] for u in user_prompts]  # the prompt changes nothing: h = 0
        fake = Bad()
        B2 = load_boost2(fake)
        with tempfile.TemporaryDirectory() as d:
            run(B2, '--env', 'alfworld', '--demos', DEMOS, '--groups', 'living_room', '--n_demos', 3, '--B', 2, '--rounds', 40,
                '--workers', 2, '--out', d)
            rec = json.loads((Path(d) / 'living_room.json').read_text())
        n = rec['stage0']['n_steps']
        self.assertEqual(rec['final']['stop'], 'no candidate step left')
        self.assertEqual(len(rec['rounds']), (n + 1) // 2)
        self.assertEqual((rec['final']['n_feedbacks'], rec['final']['excluded_steps'], rec['final']['alpha_zero_rounds']), (0, n, 1.0))
        self.assertEqual(rec['final']['mean_step_loss'], rec['stage0']['mean_step_loss'])


if __name__ == '__main__':
    unittest.main()
