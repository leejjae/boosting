"""ReAct-form policy (boost/think.py) and its use in ver1 (ver1/v1common.py): prompts, thought split, class sets."""
import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.append(str(ROOT / 'ver1'))  # after ROOT: ver1/boost.py must not shadow the boost package
from baselines import actors  # noqa: E402
from boost import think as T  # noqa: E402
from boost.envs import alfworld as A  # noqa: E402
from boost.envs import webarena as W  # noqa: E402
from boost.llm import END_TOKEN, END_TOKEN_ID, LLM  # noqa: E402
from boost.models import Policy, make_policy  # noqa: E402
import v1common as V  # noqa: E402
from fake_llm import FakeLLM  # noqa: E402

try:
    import browsergym.core  # noqa: F401
except ImportError:  # venvs/jitrl has no BrowserGym: a syntactic stand-in for its action parser
    def _repair(text, axtree):
        a = ((text or '').strip().strip('`').strip().splitlines() or [''])[0].strip()
        m = re.match(r"^(click|fill|hover|press)\('(\d+)'.*\)$", a)
        if m:
            return a if re.search(rf'^\s*\[{m.group(2)}\]', axtree or '', re.M) else None
        return a if re.match(r"^(send_msg_to_user|goto|scroll|go_back)\(.*\)$", a) else None
    W.repair_action = _repair

TREE = ("RootWebArea 'Forum'\n[12] link 'Forums'\n[13] link 'Submissions'\n[14] searchbox 'Search query'\n"
        "[15] button 'Search'\n[16] link 'Wiki'\n[17] link 'Log in'\n[18] link 'Sign up'")
NOTE = 'Open the forum list before searching.'


class Mem:
    """The get/put part of boost.store.KV."""

    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def put(self, k, v):
        self.d[k] = json.loads(json.dumps(v))


def web_state(i=0, history=(), **kw):
    return dict(goal='Find the newest post', url=f'http://x:9999/f/{i}', title='Forum', axtree=TREE,
                axtree_full_chars=len(TREE), error='', history=list(history), **kw)


def web_demo(i, n=3):
    steps, hist = [], []
    for t in range(n):
        a = ["click('12')", "fill('14', 'cats')", "click('15')"][(t + i) % 3]
        st = web_state(t, hist)
        st['goal'] = f'Open forum {i}'
        steps.append(dict(state=st, action=a, candidates=["click('13')"], next_text='URL: /f\nTITLE: Forum\nNEW CONTENT:\n(none)'))
        hist.append(dict(action=a, element=W.element_of(a, TREE), url=st['url']))
    return dict(id=f'demo{i}', goal=f'Open forum {i}', steps=steps)


def alf_demos(k=2):
    return json.loads((ROOT / 'data/alfworld_room_demos.json').read_text())['groups']['kitchen'][:k]


def alf_state(D):
    return A.demo_steps(D[0])[2][0]


class Prompts(unittest.TestCase):
    def test_alfworld_prompt_is_the_react_actors(self):
        D = alf_demos()
        s = alf_state(D)
        pol = T.ThinkPolicy(FakeLLM(), A)
        self.assertEqual(pol.prompt(s, D, []), actors.AlfReAct(A, None, D, 0.7).prompt(s, ''))
        self.assertEqual(pol.prompt(s, [], []), actors.AlfReAct(A, None, [], 0.7).prompt(s, ''))

    def test_webarena_prompt_is_the_react_actors(self):
        D = [web_demo(0), web_demo(1)]
        pol = T.ThinkPolicy(FakeLLM(), W)
        actor = actors.WebReAct(W, None, D, 0.7)
        self.assertEqual(pol.prompt(web_state(), D, []), actor.prompt(web_state(), ''))
        thoughts = [f'thought {i} ' + 'x' * 400 for i in range(7)]  # more than 5, longer than 300 characters
        actor.thoughts = list(thoughts)
        self.assertEqual(pol.prompt(web_state(thoughts=thoughts), D, []), actor.prompt(web_state(), ''))

    def test_notes_sit_right_before_the_instruction(self):
        D = alf_demos()
        pol = T.ThinkPolicy(FakeLLM(), A)
        for state, env in ((alf_state(D), A), (web_state(thoughts=['a']), W)):
            pol = T.ThinkPolicy(FakeLLM(), env)
            demos = D if env is A else [web_demo(0)]
            sys0, u0 = pol.prompt(state, demos, [])
            sys1, u1 = pol.prompt(state, demos, [NOTE])
            tail = 'Think, then give the next action.'
            self.assertEqual(sys0, sys1)
            self.assertTrue(u0.endswith(tail) and u1.endswith(tail))
            self.assertEqual(u1, u0[:-len(tail)] + env.feedback_block([NOTE]) + tail)  # one shared prefix (prefix cache)

    def test_split_thought(self):
        self.assertEqual(T.split_thought('Think: a\nAction: go'), ('Think: a', True))
        self.assertEqual(T.split_thought('Think: an Action: x is needed\nAction: go to bed 1'), ('Think: an Action: x is needed', True))
        self.assertEqual(T.split_thought('Think: no action line'), ('Think: no action line', False))
        self.assertEqual(T.split_thought(''), ('', False))
        self.assertEqual(T.thought_line('a\nb'), 'a b')


class AlfThink(unittest.TestCase):
    def setUp(self):
        self.D = alf_demos()
        self.s = alf_state(self.D)
        self.llm = FakeLLM()
        self.pol = T.ThinkPolicy(self.llm, A, Mem())

    def test_probabilities_follow_the_thought(self):
        cands = A.candidates(self.s)
        lp_base, lp_note = self.pol.log_probs(self.s, cands, self.D, [[], [NOTE]])
        for lp in (lp_base, lp_note):
            self.assertAlmostEqual(float(np.exp(lp).sum()), 1.0, places=9)
        g_base, g_note = self.pol.greedy_actions(self.s, self.D, [[], [NOTE]])
        self.assertEqual(cands[int(np.argmax(lp_base))], g_base)  # the fake model is sharp on the action it reasoned to
        self.assertEqual(cands[int(np.argmax(lp_note))], g_note)
        self.assertIn(g_base, cands)
        self.assertEqual(self.pol.extend(self.s, cands, self.D, [[NOTE]]), cands)  # ALFWorld: the admissible list is the class set

    def test_forwards_are_cached(self):
        cands = A.candidates(self.s)
        a = self.pol.log_probs(self.s, cands, self.D, [[], [NOTE]])
        n = len(self.llm.calls)
        b = self.pol.log_probs(self.s, cands, self.D, [[], [NOTE]])
        self.assertEqual(len(self.llm.calls), n)
        np.testing.assert_allclose(a, b)

    def test_factory(self):
        self.assertIsInstance(make_policy('think', self.llm, A), T.ThinkPolicy)
        self.assertIs(type(make_policy('score', self.llm, A)), Policy)
        self.assertEqual((make_policy('think', self.llm, A).form, make_policy('score', self.llm, A).form), ('think', 'score'))

    def test_demo_positions_are_the_score_forms(self):
        got = V.think_positions(self.pol, A, self.D, 'loo', workers=1)
        want = V.build_positions(A, self.D, 'loo')
        self.assertEqual(got, want)


class WebThink(unittest.TestCase):
    def setUp(self):
        self.D = [web_demo(i) for i in range(3)]
        self.llm = FakeLLM()
        self.pol = T.ThinkPolicy(self.llm, W, Mem())

    def test_class_set_starts_with_the_own_action(self):
        s = web_state(thoughts=[])
        cands, raw = self.pol.propose(s, self.D, n=2, temperature=0.7, seed=3)
        self.assertEqual(cands[0], self.pol.greedy_actions(s, self.D, [[]])[0])
        self.assertEqual(len(raw), 2)
        self.assertEqual(len(set(cands)), len(cands))
        self.assertTrue(all(W.repair_action(c, TREE) == c for c in cands))

    def test_class_set_takes_each_teachers_own_action(self):
        s = web_state(thoughts=[])
        cands, _ = self.pol.propose(s, self.D, n=0)
        notes = [f'{NOTE} ({i})' for i in range(6)]
        own = self.pol.greedy_actions(s, self.D, [[n] for n in notes])
        self.assertTrue(any(a not in cands for a in own), 'the fake notes must move the action for this test')
        ext = self.pol.extend(s, cands, self.D, [[n] for n in notes])
        self.assertEqual(ext[:len(cands)], cands)  # only appended: stored indices stay valid
        self.assertEqual(set(ext), set(cands) | set(own))
        lps = self.pol.log_probs(s, ext, self.D, [[]] + [[n] for n in notes])
        self.assertTrue(all(len(lp) == len(ext) for lp in lps))

    def test_demo_steps_carry_the_earlier_thoughts(self):
        steps = V.think_steps(self.pol, W, self.D[0], self.D[1:], n=2)
        self.assertEqual([len(s['thoughts']) for s, _a, _c in steps], [0, 1, 2])
        for (s, a, cands), raw in zip(steps, self.D[0]['steps']):
            self.assertEqual(a, raw['action'])
            self.assertIn(a, cands)
            self.assertEqual(cands[0], self.pol.greedy_actions(s, self.D[1:], [[]])[0])
            self.assertEqual({k: v for k, v in s.items() if k != 'thoughts'}, raw['state'])
        self.assertEqual(steps[2][0]['thoughts'][0], T.thought_line(self.pol.thought(steps[0][0], self.D[1:], [])['think']))
        pos = V.think_positions(self.pol, W, self.D, 'loo', n=2, workers=2)
        self.assertEqual([(p['i'], p['t']) for p in pos], [(i, t) for i in range(3) for t in range(3)])
        self.assertEqual(pos[0]['cands'], steps[0][2])
        self.assertEqual(V.demo_seed('a', 1), V.demo_seed('a', 1))
        self.assertNotEqual(V.demo_seed('a', 1), V.demo_seed('a', 2))

    def test_view_grows_with_a_teacher_and_keeps_the_old_one(self):
        pos = V.think_positions(self.pol, W, self.D, 'loo', n=0, workers=1)  # class set = own action + expert action
        view = V.View(pos, V.rows(self.pol, pos, range(len(pos)), [], 1))
        sizes = [len(p['cands']) for p in view.positions]
        idxs = [k for k, p in enumerate(pos) if p['i'] != 0]
        note = next(n for n in (f'{NOTE} ({i})' for i in range(20))
                    if any(self.pol.greedy_actions(pos[k]['state'], pos[k]['demos'], [[n]])[0] not in pos[k]['cands'] for k in idxs))
        v2, q, grown = view.with_teacher(self.pol, note, [], idxs, 1, grows=True)
        self.assertGreater(grown, 0)
        self.assertIsNot(v2, view)
        self.assertEqual([len(p['cands']) for p in view.positions], sizes)  # the earlier class sets are untouched
        for k in idxs:
            own = self.pol.greedy_actions(pos[k]['state'], pos[k]['demos'], [[note]])[0]
            self.assertIn(own, v2.positions[k]['cands'])
            self.assertEqual(len(q[k]), len(v2.positions[k]['cands']))
            self.assertEqual(len(v2.base_rows[k]), len(v2.positions[k]['cands']))
            self.assertAlmostEqual(float(np.exp(v2.base_rows[k]).sum()), 1.0, places=9)
        self.assertEqual(v2.P.y.tolist(), view.P.y.tolist())  # the expert action keeps its index
        # adopt it, then a second teacher: the first teacher's rows are re-read where the class set grows again
        rest = [k for k in range(len(pos)) if k not in idxs]
        v3, q_rest, _ = v2.with_teacher(self.pol, note, [], rest, 1, grows=True)
        v3.adopt({**q, **q_rest})
        self.assertEqual(len(v3.hs), 1)
        note2 = next(n for n in (f'Search first. ({i})' for i in range(40))
                     if any(self.pol.greedy_actions(v3.positions[k]['state'], v3.positions[k]['demos'], [[n]])[0]
                            not in v3.positions[k]['cands'] for k in idxs))
        v4, q4, grown4 = v3.with_teacher(self.pol, note2, [note], idxs, 1, grows=True)
        self.assertGreater(grown4, 0)
        for k in idxs:
            self.assertEqual(len(v4.teacher_rows[0][k]), len(v4.positions[k]['cands']))
        self.assertEqual(v4.hs[0].shape, v4.P.base.shape)
        ev = v4.P.evaluate_candidate(v4.P.scores(v4.hs, [1.0]), V.h_matrix(v4.P, v4.base_rows, q4), np.array([p['i'] != 0 for p in pos]))
        self.assertTrue(np.isfinite(ev['check']) and 0.0 <= ev['alpha'] <= 1.0)
        # the score form never grows: the same view comes back
        v5, _q, g5 = view.with_teacher(self.pol, note, [], idxs, 1, grows=False)
        self.assertIs(v5, view)
        self.assertEqual(g5, 0)

    def test_greedy_moves(self):
        pos = V.think_positions(self.pol, W, self.D, 'loo', n=2, workers=1)
        m = V.greedy_moves(self.pol, pos, range(len(pos)), NOTE, 1)
        self.assertEqual(m['of'], len(pos))
        self.assertLessEqual(m['fixed'] + m['broke'], m['moved'])


class SequenceAfter(unittest.TestCase):
    """LLM.sequence_after with a character tokenizer in which ': ' is one token (a merge across the lead / answer boundary)."""

    def llm(self, merge):
        llm = LLM('http://localhost:1')

        def tokenize(text):
            ids, i = [], 0
            while i < len(text):
                if text.startswith(END_TOKEN, i):
                    ids.append(END_TOKEN_ID)
                    i += len(END_TOKEN)
                elif merge and text.startswith(': ', i):
                    ids.append(999999)
                    i += 2
                else:
                    ids.append(ord(text[i]))
                    i += 1
            return ids
        llm.tokenize = tokenize
        return llm

    def test_clean_boundary(self):
        llm = self.llm(merge=False)
        full, start = llm.sequence_after('s', 'u', 'Think: x\nAction:', ' go')
        self.assertEqual(full[start:], [ord(' '), ord('g'), ord('o'), END_TOKEN_ID])
        self.assertEqual(llm.stats['boundary_moved'], 0)

    def test_merged_boundary_starts_at_the_first_changed_token(self):
        llm = self.llm(merge=True)
        full, start = llm.sequence_after('s', 'u', 'x\nAction:', ' go')
        self.assertEqual(full[start:], [999999, ord('g'), ord('o'), END_TOKEN_ID])
        self.assertEqual(llm.stats['boundary_moved'], 1)


if __name__ == '__main__':
    unittest.main()
