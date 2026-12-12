"""ReAct, Reflexion, EvoTest and AWM as guides of one ReAct actor (ported from experiment_1
experiments/{alfworld,webarena}_baselines/methods.py).

ver1 solves every test task once, so a method's memory cannot live inside one task: it is kept per group (ALFWorld
task type, WebArena site) and carried from task to task in plan order, as AWM and JitRL already do upstream. Changes
from experiment_1, all forced by one trial per task:
  Reflexion  the last 3 reflections of earlier tasks of the group are the memory (was: of earlier trials of this task);
             the reflection query says the plan is for a later task of the same kind (was: the same task).
  EvoTest    one prompt tree per group; the evolver rewrites the parent node's prompt from the parent's transcript, which
             belongs to an earlier task (prompts/*/evotest_evolver.txt say so). UCB, freeze_on_win, temperature unchanged.
  AWM        unchanged (per room -> per group).
  ReAct      the actor alone; with D in the prompt this is the K-shot ReAct baseline.
  ACE        online, label-free (playbook carried through the group; see class ACE).
  ReasoningBank  memory items from judged successes and failures, top-1 retrieval by embedding (class ReasoningBank).
The default set run by scripts/run_v1_4s.sh is react, jitrl, awm, ace, reasoningbank: with one trial per task
Reflexion and EvoTest lose the repeated attempts they are built on, so they are kept only as options.
Where a method needs success it asks the actor model (YES/NO judge); the evaluation result never reaches any role.

Warm start (spec_ver1 6.3, every method receives the same demonstrations): before the first test task the memory of
AWM, ACE and ReasoningBank (and JitRL, baselines/jitrl.py) is filled from D, the K expert demonstrations of the group,
which are successful by construction; each demonstration goes through the method's own update, in D order, with
success known instead of judged. ReAct receives D only as the few-shot prompt. Reflexion learns only from failures and
EvoTest only from its own rollouts, so for them warm_start does nothing.
Every method keeps its state as a JSON-able dict, stored in each task file, so a stream resumes after the last task.
"""
import math

import json

from . import ace_playbook as ace
from .common import call, judge

ROOT_PROMPTS = {
    'alfworld': 'Explore systematically and examine objects to make progress.',
    'webarena': 'Explore the website systematically and verify the result before finishing.',
}
GUIDE_HEADS = {
    'alfworld': 'Use these workflows induced from previously solved household tasks when they apply.',
    'webarena': 'Use these workflows induced from previously solved tasks on this website when they apply.',
}


class Method:
    name = 'react'

    def __init__(self, env, llm, P, embedder=None):
        self.env, self.llm, self.P, self.embedder = env, llm, P, embedder

    def state(self):
        return {}

    def load(self, state):
        pass

    def guide(self, goal):
        return '', {}

    def after_task(self, goal, transcript, steps):
        return {}

    def warm_start(self, demos):
        """Fill the memory from D. demos: dict(goal, transcript, steps) per expert demonstration (all successful)."""
        return [self.learn_demo(d['goal'], d['transcript'], d['steps']) for d in demos] if hasattr(self, 'learn_demo') else []

    def warm_rollouts(self, episodes):
        """Fill the memory from the shared rollouts (baselines/run.py --warm_rollouts). episodes: dict(id, goal,
        transcript, steps, success) with the environment's reward; each method uses it as its own design does."""
        return [dict(id=e['id'], success=e['success'], **(self.learn_rollout(e) or {})) for e in episodes] \
            if hasattr(self, 'learn_rollout') else []


class ReAct(Method):
    name = 'react'


class Reflexion(Method):
    name = 'reflexion'

    def __init__(self, *a):
        super().__init__(*a)
        self.memory = []

    def state(self):
        return dict(memory=self.memory)

    def load(self, state):
        self.memory = list(state['memory'])

    def guide(self, goal):
        if not self.memory:
            return '', {}
        body = '\n'.join(f'Trial {i}:\n{m}' for i, m in enumerate(self.memory[-3:]))
        return f'Your memory (plans from your past attempts at earlier tasks of this kind):\n{body}', {}

    def after_task(self, goal, transcript, steps):
        verdict = judge(self.llm, self.P, goal, transcript)
        log = dict(judge=verdict, reflection=None)
        if not verdict['judged_success']:
            query = ('You will be given the history of a past experience in which you were placed in an environment and '
                     'given a task to complete. You were unsuccessful in completing the task. Do not summarize your '
                     'environment, but rather think about the strategy and path you took to attempt to complete the task. '
                     'Devise a concise, new plan of action that accounts for your mistake with reference to specific '
                     'actions that you should have taken. For example, if you tried A and B but forgot C, then devise a '
                     'plan to achieve C with environment-specific actions. You will need this later when you are solving '
                     'a similar task of the same kind. Give your plan after "Plan". Here are two examples:\n\n'
                     f"{self.P['reflexion_few_shot_examples']}\n\n{transcript}\nSTATUS: FAIL")
            memory = self.memory[-3:]
            if memory:
                query += '\n\nPlans from past attempts:\n' + ''.join(f'Trial #{i}: {m}\n' for i, m in enumerate(memory))
            query += '\n\nNew plan:'
            log['reflection'] = call(self.llm, query)
            self.memory.append(log['reflection'])
        return log


class EvoTest(Method):
    name = 'evotest'
    C, D = 1.0, 0.8
    EVOL_TEMPERATURE = 0.7

    def __init__(self, *a):
        super().__init__(*a)
        self.nodes = []  # dict(prompt, parent, depth, children, score, success, trajectory, task)
        self.current = None

    def state(self):
        return dict(nodes=self.nodes, current=self.current)

    def load(self, state):
        self.nodes, self.current = [dict(n) for n in state['nodes']], state['current']

    def _ucb(self, n):
        big_n = max(2, len(self.nodes))
        return n['score'] + self.C * self.D ** n['depth'] * math.sqrt(math.log(big_n) / (1 + n['children']))

    def guide(self, goal):
        root = ROOT_PROMPTS[self.env]
        if not self.nodes:
            self.nodes.append(dict(prompt=root, parent=None, depth=0, children=0))
            self.current = 0
            return root, dict(evo_action='root', node=0)
        scored = [i for i, n in enumerate(self.nodes) if 'score' in n]
        if any(self.nodes[i]['success'] for i in scored):  # freeze_on_win
            self.current = max(scored, key=lambda i: self.nodes[i]['score'])
            return self.nodes[self.current]['prompt'], dict(evo_action='freeze', node=self.current)
        ucb = {i: self._ucb(self.nodes[i]) for i in scored}
        parent = max(ucb, key=ucb.get)
        p = self.nodes[parent]
        prompt = (self.P['evotest_evolver'].replace('{{prompt}}', p['prompt']).replace('{{task}}', p['task'])
                  .replace('{{trajectory}}', p['trajectory']))
        new = call(self.llm, prompt, temperature=self.EVOL_TEMPERATURE)
        if len(new) <= 10:  # EvoTest keeps the parent prompt when the evolver output is unusable
            new = p['prompt']
        p['children'] += 1
        self.nodes.append(dict(prompt=new, parent=parent, depth=p['depth'] + 1, children=0))
        self.current = len(self.nodes) - 1
        return new, dict(evo_action='evolve', node=self.current, parent=parent, ucb={str(k): v for k, v in ucb.items()})

    def after_task(self, goal, transcript, steps):
        verdict = judge(self.llm, self.P, goal, transcript)
        n = self.nodes[self.current]
        if 'score' in n:  # rerun of a frozen node: running mean
            n['runs'] = n.get('runs', 1) + 1
            n['score'] += (verdict['p_success'] - n['score']) / n['runs']
        else:
            n['score'] = verdict['p_success']
        n['success'] = n['score'] > 0.5
        n['trajectory'], n['task'] = transcript, goal
        return dict(judge=verdict, node=self.current)


class AWM(Method):
    name = 'awm'

    def __init__(self, *a):
        super().__init__(*a)
        self.workflows = ''

    def state(self):
        return dict(workflows=self.workflows)

    def load(self, state):
        self.workflows = state['workflows']

    def guide(self, goal):
        if not self.workflows:
            return '', {}
        return f'{GUIDE_HEADS[self.env]}\n{self.workflows}', {}

    def induce(self, goal, transcript):
        prompt = (self.P['awm_induce'].replace('{{workflows}}', self.workflows or '(none)')
                  .replace('{{task}}', goal).replace('{{trajectory}}', transcript))
        out = call(self.llm, prompt)
        if 'Workflow' in out:
            self.workflows = out
            return out
        return None

    def after_task(self, goal, transcript, steps):
        verdict = judge(self.llm, self.P, goal, transcript)
        return dict(judge=verdict, induced=self.induce(goal, transcript) if verdict['judged_success'] else None)

    def learn_demo(self, goal, transcript, steps):
        """AWM offline induction: an expert demonstration is a solved task."""
        return dict(goal=goal, induced=self.induce(goal, transcript))

    def learn_rollout(self, e):
        """AWM induces workflows from successful episodes only (the reward replaces the judge)."""
        return dict(induced=self.induce(e['goal'], e['transcript']) if e['success'] else None)



class ACE(Method):
    """ACE online adaptation without labels (ace-agent/ace, mode='online', no_ground_truth): the playbook is the
    actor's guide; after each task the Reflector diagnoses the trajectory against the playbook and the Curator adds
    delta bullets (ADD operations, ace-appworld playbook.py). Reflector and Curator run at T = 0. Prompts: the
    label-free ALFWorld port of experiment_1 (alfworld_ace_sd) and its web rewording (prompts/*/ace_*.txt)."""
    name = 'ace'
    INITIAL = '## STRATEGIES AND HARD RULES\n## VERIFICATION CHECKLIST\n## OTHERS'
    GUIDE = ('PLAYBOOK (strategies accumulated from earlier tasks; use the bullets that apply to the current '
             'situation):\n{playbook}')

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.playbook = self.INITIAL

    def state(self):
        return dict(playbook=self.playbook)

    def load(self, state):
        self.playbook = state['playbook']

    def has_bullets(self):
        return any(line.lstrip().startswith('[') for line in self.playbook.splitlines())

    def guide(self, goal):
        return (self.GUIDE.format(playbook=self.playbook) if self.has_bullets() else ''), dict(playbook_chars=len(self.playbook))

    def after_task(self, goal, transcript, steps):
        reflection = call(self.llm, self.P['ace_reflector'].replace('{{task}}', goal).replace('{{trajectory}}', transcript)
                          .replace('{{playbook}}', self.playbook))
        curator_raw = call(self.llm, self.P['ace_curator'].replace('{{question_context}}', goal)
                           .replace('{{current_playbook}}', self.playbook).replace('{{final_generated_code}}', transcript)
                           .replace('{{guidebook}}', reflection))
        parsed = ace.extract_json_from_text(curator_raw, 'operations')
        ops, error = [], None
        if isinstance(parsed, dict) and isinstance(parsed.get('operations'), list):
            ops = [op for op in parsed['operations'] if isinstance(op, dict) and op.get('type') == 'ADD']
        else:
            error = 'Curator JSON invalid; skipped (ACE behaviour)'
        self.playbook, _ = ace.apply_curator_operations(self.playbook, ops, ace.get_next_global_id(self.playbook))
        return dict(reflection=reflection, curator_raw=curator_raw, operations=ops, curator_error=error)

    def learn_demo(self, goal, transcript, steps):
        """ACE offline pass over D (one epoch, label-free prompts as online), then online on the test tasks."""
        return dict(goal=goal, **self.after_task(goal, transcript, steps))

    def learn_rollout(self, e):
        """ACE offline pass over the rollouts (one epoch); the Reflector and Curator also see the environment's outcome,
        appended to the trajectory (ACE's ground-truth feedback)."""
        outcome = ('OUTCOME (from the environment): the task was completed successfully.' if e['success'] else
                   'OUTCOME (from the environment): the task was NOT completed.')
        return self.after_task(e['goal'], e['transcript'] + '\n\n' + outcome, e['steps'])


class ReasoningBank(Method):
    """ReasoningBank (google-research/reasoning-bank, WebArena pipeline_memory.py / induce_memory.py /
    memory_management.py), without MaTTS (it needs several rollouts per task). Before a task: embed the
    instruction-aware query, take the top-1 earlier task of the group by cosine similarity to its query embedding, and
    put that task's memory items in the system prompt with the original preface. After the task: the YES/NO judge
    decides success, and the success or failure instruction (T = 1.0) extracts at most 3 memory items from the query
    and the think/action trajectory; items are split on blank lines. Embeddings: Qwen3-Embedding-8B on CPU
    (baselines/embed_server.py); the original's judge rationale ("The task succeeded because ...") is not appended,
    since our judge is a single YES/NO token."""
    name = 'reasoningbank'
    TOP_N = 1
    PREFACE = ("Below are some memory items that I accumulated from past interaction from the environment that may be "
               "helpful to solve the task. You can use it when you feel it's relevant. In each step, please first "
               "explicitly discuss if you want to use each memory item or not, and then take action.")
    INSTRUCT = {
        'webarena': ('Given the prior web navigation queries, your task is to analyze a current query\'s intent and '
                     'select relevant prior queries that could help resolve it.'),
        'alfworld': ('Given the prior household task queries, your task is to analyze a current query\'s intent and '
                     'select relevant prior queries that could help resolve it.'),
    }

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.bank = []  # dict(query, status, memory_items)

    def state(self):
        return dict(bank=self.bank)

    def load(self, state):
        self.bank = list(state['bank'])

    def guide(self, goal):
        if not self.bank:
            return '', dict(retrieved=[])
        q = self.embedder([f'Instruct: {self.INSTRUCT[self.env]}\nQuery: {goal}'])[0]
        keys = self.embedder([b['query'] for b in self.bank])
        scores = [sum(x * y for x, y in zip(q, k)) * 100.0 for k in keys]
        order = sorted(range(len(self.bank)), key=lambda i: -scores[i])[:self.TOP_N]
        items = [it for i in order for it in self.bank[i]['memory_items']]
        log = dict(retrieved=[dict(query=self.bank[i]['query'], score=round(scores[i], 3)) for i in order])
        return (self.PREFACE + '\n\n' + '\n\n'.join(items)).strip(), log

    def extract(self, goal, steps, success):
        traj = '\n\n'.join(f"<think>\n{s.get('think', '')}\n</think>\n<action>\n{s['action']}\n</action>" for s in steps)
        prompt = f'**Query:** {goal}\n\n**Trajectory:**\n{traj}'
        out = (self.llm.chat(self.P['rb_success' if success else 'rb_failure'], prompt, n=1, temperature=1.0,
                             max_tokens=2048)[0] or '').strip()
        self.bank.append(dict(query=goal, status='success' if success else 'fail', memory_items=out.split('\n\n')))
        return out

    def after_task(self, goal, transcript, steps):
        verdict = judge(self.llm, self.P, goal, transcript)
        return dict(judge=verdict, memory=self.extract(goal, steps, verdict['judged_success']))

    def learn_demo(self, goal, transcript, steps):
        """An expert demonstration enters the bank as a success (the success instruction, no judge)."""
        return dict(goal=goal, memory=self.extract(goal, steps, True))

    def learn_rollout(self, e):
        """A rollout enters the bank with the environment's outcome (the success or failure instruction, no judge)."""
        return dict(memory=self.extract(e['goal'], e['steps'], e['success']))


METHODS = {m.name: m for m in (ReAct, Reflexion, EvoTest, AWM, ACE, ReasoningBank)}
