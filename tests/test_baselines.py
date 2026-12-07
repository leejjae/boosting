"""Offline checks of the baselines (no network, no GPU, no environment): method memories, JitRL retrieval and Eq. 25,
the JitRL episode store, the ReAct parsers, and the resume rule of baselines/run.py."""
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import actors, jitrl  # noqa: E402
from baselines.common import decode_scores, prompts  # noqa: E402
from baselines.methods import METHODS  # noqa: E402
from baselines.run import resume  # noqa: E402
from fake_llm import FakeEmbedder, FakeLLM  # noqa: E402

ALF_INIT = ('-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, you see '
            'a cabinet 1, a countertop 1, and a microwave 1.\n\nYour task is to: heat some egg and put it in countertop.')


class Methods(unittest.TestCase):
    def setUp(self):
        self.P = prompts('alfworld')

    def test_prompts_present(self):
        for env in ('alfworld', 'webarena'):
            P = prompts(env)
            for k in ('judge', 'awm_induce', 'evotest_evolver', 'reflexion_few_shot_examples', 'step_score_system'):
                self.assertIn(k, P, (env, k))
            self.assertNotIn('same task', P['evotest_evolver'])  # one trial per task: the memory spans tasks

    def test_reflexion_memory_spans_tasks(self):
        m = METHODS['reflexion']('alfworld', FakeLLM(judge_yes=False), self.P)
        self.assertEqual(m.guide('g1'), ('', {}))
        for k in range(5):
            log = m.after_task(f'g{k}', 'transcript', 'transcript')
            self.assertFalse(log['judge']['judged_success'])
        guide, _ = m.guide('g9')
        self.assertIn('earlier tasks', guide)
        self.assertEqual(guide.count('Trial '), 3)  # the last 3 reflections
        m2 = METHODS['reflexion']('alfworld', FakeLLM(), self.P)
        m2.load(m.state())
        self.assertEqual(m2.guide('x'), m.guide('x'))

    def test_reflexion_no_reflection_when_judged_success(self):
        m = METHODS['reflexion']('alfworld', FakeLLM(judge_yes=True), self.P)
        log = m.after_task('g', 't', 't')
        self.assertTrue(log['judge']['judged_success'])
        self.assertIsNone(log['reflection'])

    def test_evotest_root_evolve_freeze(self):
        llm = FakeLLM(judge_yes=False)
        m = METHODS['evotest']('alfworld', llm, self.P)
        g, log = m.guide('task A')
        self.assertEqual(log['evo_action'], 'root')
        m.after_task('task A', 'transcript A', 'transcript A')
        g, log = m.guide('task B')
        self.assertEqual(log['evo_action'], 'evolve')
        self.assertTrue(g.startswith('Essential Actions'))
        llm.judge_yes = True
        m.after_task('task B', 'transcript B', 'transcript B')
        _, log = m.guide('task C')
        self.assertEqual(log['evo_action'], 'freeze')
        self.assertEqual(m.nodes[0]['task'], 'task A')  # the evolver reads the parent's own task

    def test_awm_induces_only_on_judged_success(self):
        llm = FakeLLM(judge_yes=False)
        m = METHODS['awm']('webarena', llm, prompts('webarena'))
        m.after_task('g', 't', 't')
        self.assertEqual(m.workflows, '')
        llm.judge_yes = True
        log = m.after_task('g', 't', 't')
        self.assertIn('Workflow', log['induced'])
        self.assertIn('Workflow', m.guide('h')[0])

    def test_ace_playbook_grows_by_delta(self):
        m = METHODS['ace']('alfworld', FakeLLM(), self.P)
        self.assertEqual(m.guide('g')[0], '')  # empty sections: no guide
        log = m.after_task('g', 'transcript', [])
        self.assertEqual(len(log['operations']), 1)
        self.assertIn('[shr-00001] When the target is not visible', m.playbook)
        guide, _ = m.guide('h')
        self.assertTrue(guide.startswith('PLAYBOOK'))
        m.after_task('h', 'transcript', [])
        self.assertIn('[shr-00002]', m.playbook)
        m2 = METHODS['ace']('alfworld', FakeLLM(), self.P)
        m2.load(m.state())
        self.assertEqual(m2.guide('x'), m.guide('x'))

    def test_reasoningbank_top1_retrieval(self):
        llm = FakeLLM(judge_yes=False)
        m = METHODS['reasoningbank']('webarena', llm, prompts('webarena'), FakeEmbedder())
        self.assertEqual(m.guide('q')[0], '')
        steps = [dict(think='look', action="click('3')")]
        log = m.after_task('find the cheapest wireless mouse', 't', steps)
        self.assertEqual(m.bank[0]['status'], 'fail')
        self.assertEqual(len(m.bank[0]['memory_items']), 2)  # split on blank lines
        llm.judge_yes = True
        m.after_task('post a comment in the gardening forum', 't', steps)
        self.assertEqual(m.bank[1]['status'], 'success')
        guide, glog = m.guide('find the cheapest wired keyboard')
        self.assertTrue(guide.startswith('Below are some memory items'))
        self.assertEqual(len(glog['retrieved']), 1)  # top-1 task
        self.assertEqual(glog['retrieved'][0]['query'], 'find the cheapest wireless mouse')
        self.assertIn('Memory Item 1', guide)


class JitRL(unittest.TestCase):
    def make(self):
        a = jitrl.AlfAdapter(prompts('alfworld'))
        a.start(ALF_INIT.split('\n\n', 1)[1], 'pick_heat_then_place_in_recep')
        return jitrl.JitRL(a, FakeLLM())

    def test_goal_slots_from_the_sentence(self):
        j = self.make()
        self.assertEqual((j.A.goal.target, j.A.goal.dest, j.A.goal.treatment), ('egg', 'countertop', 'heat'))
        self.assertEqual(j.A.norm('take egg 1 from cabinet 1', None), 'take <target> from cabinet')

    def test_no_memory_is_the_fewshot_argmax(self):
        j = self.make()
        j.start_episode(1)
        cands = ['go to cabinet 1', 'go to countertop 1', 'go to microwave 1']
        lp = [math.log(0.2), math.log(0.5), math.log(0.3)]
        a, log = j.decide({'admissible': cands}, cands, lp)
        self.assertEqual(a, 'go to countertop 1')
        self.assertFalse(log['changed'])
        self.assertEqual(log['n_retrieved'], 0)

    def test_memory_flips_the_choice_eq25(self):
        j = self.make()
        goal_t = jitrl.tokens(j.A.goal_text)
        for k, (act, ret) in enumerate((('go to cabinet', 1.0), ('go to cabinet', 0.9), ('go to countertop', -1.0))):
            j.memory.append(dict(ep=k + 1, loc='room', goal_tokens=goal_t, hist_tokens=[], action=act, future=[ret]))
        j.episodes = 3
        j.start_episode(1)
        cands = ['go to cabinet 1', 'go to countertop 1', 'go to microwave 1']
        lp = [math.log(0.3), math.log(0.4), math.log(0.3)]
        a, log = j.decide({'admissible': cands}, cands, lp)
        self.assertEqual(log['n_retrieved'], 3)
        self.assertEqual(a, 'go to cabinet 1')
        advs = {o['action']: o['adv'] for o in log['options']}
        self.assertLessEqual(max(abs(v) for v in advs.values()), 1.0 + 1e-9)  # Eq. 25: |A_tilde| <= 1 over C
        self.assertTrue(log['changed'])

    def test_other_location_or_goal_is_not_retrieved(self):
        j = self.make()
        j.memory.append(dict(ep=1, loc='cabinet', goal_tokens=jitrl.tokens(j.A.goal_text), hist_tokens=[],
                             action='go to cabinet', future=[1.0]))
        j.memory.append(dict(ep=1, loc='room', goal_tokens=jitrl.tokens('put two pencil in drawer'), hist_tokens=[],
                             action='go to cabinet', future=[1.0]))
        j.start_episode(1)
        self.assertEqual(j.retrieve({'admissible': []}), [])

    def test_end_episode_stores_scaled_returns(self):
        j = self.make()
        j.start_episode(1)
        for k, (a, o) in enumerate((('go to microwave 1', 'You arrive at microwave 1.'), ('open microwave 1', 'You open it.'))):
            st = {'admissible': [a]}
            j.record(st, a, state_text=o, next_text=o, phase=j.A.tracker.phase)
            j.A.observe(a, o, [a])
        log = j.end_episode(j.A.goal_text)
        self.assertTrue(log['stored'], log)
        self.assertEqual(len(j.memory), 2)
        futures = [[round(x, 9) for x in m['future']] for m in j.memory]
        self.assertEqual(futures, [[-0.3, 0.0], [0.0]])  # x 0.1
        self.assertEqual([m['loc'] for m in j.memory], ['room', 'microwave'])  # the key of each step's own state
        j2 = self.make()
        j2.load(j.state())
        self.assertEqual(j2.episodes, 1)

    def test_decode_scores_rejects_incomplete(self):
        with self.assertRaises(ValueError):
            decode_scores('{"step_analysis": [{"step": 0, "score": 3}]}', 2)

    def test_web_keys(self):
        class W:
            BID_ACTIONS = {'click', 'fill'}

            @staticmethod
            def element_of(action, axtree):
                return "link 'Orders'"
        a = jitrl.WebAdapter(prompts('webarena'), W, 'shopping_admin')
        st = {'url': 'http://172.17.0.1:7780/admin/sales/order/view/order_id/123/', 'axtree': ''}
        self.assertEqual(a.location(st), 'shopping_admin/admin/sales/order/view/order_id/ID')
        self.assertEqual(a.norm("click('42')", st), "click([link 'Orders'])")
        self.assertEqual(a.norm("send_msg_to_user('$5')", st), "send_msg_to_user('xxx')")


class WarmStart(unittest.TestCase):
    """spec_ver1 6.3: the memory of every method but ReAct is filled from D before the first test task."""

    def setUp(self):
        import json
        pool = json.loads((Path(__file__).resolve().parents[1] / 'data/alfworld_room_demos.json').read_text())
        self.D = pool['groups']['kitchen'][:3]
        tree = "RootWebArea 'Forum'\n[12] link 'Forums'\n[13] button 'Search'"
        st = dict(url='http://x:9999/f/1', title='Forum', axtree=tree)
        self.WD = [dict(id=f'w{i}', goal=f'open the forums {i}', steps=[
            dict(state=st, action="click('12')", next_text='URL: /forums', next_url='http://x:9999/forums'),
            dict(state=st, action="send_msg_to_user('done')", next_text='', next_url='http://x:9999/forums')])
            for i in range(3)]

    def episodes(self, env):
        from baselines.run import demo_episodes
        return demo_episodes(env, self.D if env == 'alfworld' else self.WD)

    def test_demo_episodes(self):
        eps = self.episodes('alfworld')
        self.assertEqual([len(e['steps']) for e in eps], [d['n_steps'] for d in self.D])
        self.assertIn('> ' + self.D[0]['steps'][0]['action'], eps[0]['transcript'])
        web = self.episodes('webarena')
        self.assertIn('Final message to user: done', web[0]['transcript'])

    def test_memory_methods_learn_from_D_without_judge(self):
        for env in ('alfworld', 'webarena'):
            for name in ('awm', 'ace', 'reasoningbank'):
                llm = FakeLLM()
                m = METHODS[name](env, llm, prompts(env), FakeEmbedder())
                self.assertEqual(m.guide('heat some egg and put it in countertop.')[0], '')
                logs = m.warm_start(self.episodes(env))
                self.assertEqual(len(logs), 3, (env, name))
                self.assertFalse([c for c in llm.calls if c[0] == 'post'], (env, name))  # success is known: no judge
                self.assertTrue(m.guide('heat some egg and put it in countertop.')[0], (env, name))
            m = METHODS['reasoningbank'](env, FakeLLM(), prompts(env), FakeEmbedder())
            m.warm_start(self.episodes(env))
            self.assertEqual([b['status'] for b in m.bank], ['success'] * 3)

    def test_react_reflexion_evotest_unchanged(self):
        for name in ('react', 'reflexion', 'evotest'):
            m = METHODS[name]('alfworld', FakeLLM(), prompts('alfworld'))
            before = m.state()
            self.assertEqual(m.warm_start(self.episodes('alfworld')), [])
            self.assertEqual(m.state(), before)

    def test_jitrl_replays_D(self):
        from baselines.run import warm_jitrl
        jit = jitrl.JitRL(jitrl.AlfAdapter(prompts('alfworld')), FakeLLM())
        logs = warm_jitrl(jit, 'alfworld', self.D)
        self.assertTrue(all(lg['stored'] for lg in logs), logs)
        self.assertEqual(jit.episodes, 3)
        self.assertEqual(len(jit.memory), sum(d['n_steps'] for d in self.D))
        self.assertGreater(len({m['loc'] for m in jit.memory}), 1)  # the tracker followed the agent around

        class W:
            BID_ACTIONS = ('click', 'fill')

            @staticmethod
            def element_of(a, tree):
                return "link 'Forums'"
        wj = jitrl.JitRL(jitrl.WebAdapter(prompts('webarena'), W, 'reddit'), FakeLLM())
        logs = warm_jitrl(wj, 'webarena', self.WD)
        self.assertEqual(wj.episodes, 3)
        self.assertEqual({m['loc'] for m in wj.memory}, {'reddit/f/ID'})
        self.assertIn("click([link 'Forums'])", {m['action'] for m in wj.memory})


class Parsers(unittest.TestCase):
    def test_alf_ground(self):
        adm = ['go to cabinet 1', 'open microwave 1']
        self.assertEqual(actors.alf_ground('go to cabinet 1', adm), ('go to cabinet 1', 'exact'))
        self.assertEqual(actors.alf_ground('Go to  Cabinet 1.', adm), ('go to cabinet 1', 'normalized'))
        self.assertEqual(actors.alf_ground('open the microwave 1', adm)[1], 'closest')
        self.assertEqual(actors.alf_ground('fly away', adm), ('fly away', 'unmatched'))
        self.assertEqual(actors.last_action_text('Think: a\nAction: x\nAction: open microwave 1'), 'open microwave 1')

    def test_first_call(self):
        self.assertEqual(actors.first_call("fill('12', 'a (b) c') and more"), "fill('12', 'a (b) c')")
        self.assertEqual(actors.first_call("send_msg_to_user('it\\'s 5')"), "send_msg_to_user('it\\'s 5')")


class Resume(unittest.TestCase):
    def test_prefix(self):
        with tempfile.TemporaryDirectory() as d:
            paths = [Path(d) / f'task_{i}.json' for i in range(3)]
            self.assertEqual(resume(paths), (0, None))
            paths[0].write_text('{"method_state_after": {"memory": [1]}}')
            self.assertEqual(resume(paths), (1, {'memory': [1]}))
            paths[2].write_text('{"method_state_after": {}}')
            with self.assertRaises(AssertionError):
                resume(paths)


if __name__ == '__main__':
    unittest.main()
