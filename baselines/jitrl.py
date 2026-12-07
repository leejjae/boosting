"""Memory-on JitRL with judge-only step rewards, Eq. 25 normalization and the logit update (ported from experiment_1
experiments/alfworld_jitrl/{agent,upstream_retrieval,judge}.py and webarena_baselines/jitrl.py).

Per step:  score(a) = log p(a) + w * A_tilde(s, a),  action = argmax over the candidate set C.
  p          ver1's policy pi_theta(a | s, D) renormalized over the state's class set (ALFWorld: admissible commands;
             WebArena: the distinct valid proposals of pi_theta(. | s, D), n = 5, T = 0.7). With no retrieval the
             choice is ver1's fewshot arm. (experiment_1 read p from 3 actions the actor verbalized; here the class set
             and its probabilities are ver1's, so JitRL differs from the fewshot arm only by its memory.)
  retrieval  WebArena upstream (experiment_1 upstream_retrieval.py): same location key (ALFWorld: the receptacle the agent
             is at, goal slots abstracted; WebArena: normalized URL), task-goal 1-gram Jaccard > 0.27,
             similarity = 0.7 * history Jaccard + 0.3 * task Jaccard >= r - 0.1 * min(step / 20, 1), top k = 3.
  A_tilde    A(s, a) = mean discounted return of a among the retrieved steps (gamma 0.95) - overall mean; actions of
             C without a retrieved return get an exploration bonus with probability exploration_prob (ALFWorld: adaptive,
             jitrl_agent.calculate_exploration_probability; WebArena: upstream's fixed 0.05). Eq. 25: A / (max_C |A| + eps).
             Historical actions with a positive mean return are added to C when they can be grounded on this state.
  w          episode weight min(1 + episode / 50 * 0.5, 1.5).
After each task the actor model itself scores every step (ALFWorld: the seven-level rubric, x 0.1; WebArena: upstream's
-3..+3 rubric in its evaluate_success mode, i.e. without the outcome), and the steps enter the group's memory. The goal
slots of ALFWorld come from the task sentence (jitrl_alf/goal_predicate.py), not from privileged pddl parameters.
Warm start (spec_ver1 6.3): before the first test task the K expert demonstrations of D are replayed through the same
location/action keys (baselines/run.py warm_jitrl) and stored as episodes; their steps are scored by the same judge as
the test episodes (the step rubric, not the outcome), so a demonstration enters the memory exactly as a solved episode.
"""
import math
import random
import re
from collections import Counter

import numpy as np

from .common import step_scores
from .jitrl_alf import action_utils as AU
from .jitrl_alf import goal_predicate as GP
from .jitrl_alf.state_construction import EpisodeState

EPS = 1e-8
GAMMA = 0.95
TOP_K, R_THRESHOLD, TASK_SIM_THRESHOLD = 3, 0.1, 0.27
HISTORY_WEIGHT, TASK_WEIGHT = 0.7, 0.3
EXPLORATION_RATE, EXPLORATION_ALPHA = 0.65, 1.0
WEB_EXPLORATION_PROB = 0.05
ALF_REWARD_SCALE = 0.1
ALF_ALLOWED = (-10.0, -6.0, -3.0, 0.0, 3.0, 6.0, 10.0)
P_FLOOR = 1e-6


def tokens(text):
    return [t for t in (text or '').lower().replace('\n', ' ').split() if t.isalpha() or t.isalnum()]


def jaccard1(a, b):
    ca, cb = Counter(a), Counter(b)
    if not ca or not cb:
        return 0.0
    return sum((ca & cb).values()) / sum((ca | cb).values())


def discounted(rewards, gamma=GAMMA):
    return sum((gamma ** u) * r for u, r in enumerate(rewards or ()))


def exploration_probability(action_rewards):
    """ALFWorld/src/jitrl_agent.py calculate_exploration_probability."""
    scores = []
    for _a, rewards in action_rewards.items():
        if len(rewards) < 2:
            continue
        mean, std = float(np.mean(rewards)), float(np.std(rewards))
        cv = std / mean if mean > 0 else float('inf')
        conf = (max(0.0, mean) * (1.0 / (1.0 + cv))) ** EXPLORATION_RATE * max(len(rewards) / 4.0, 1)
        scores.append(conf)
    if not scores:
        return 0.8
    return max(0.05, min(0.8, 1 / (1 + max(scores))))


# ---- environment adapters: location key, action normalization, grounding, judge prompt --------------------------------
class _Goal:
    def __init__(self, pred, task_type):
        self.target = pred.target if pred else ''
        self.dest = pred.dest if pred else ''
        self.treatment = pred.treatment if pred else None
        self.n_required = pred.n_required if pred else 1
        self.task_type = task_type

    @property
    def treatment_tool(self):
        return GP.TREATMENT_TOOL.get(self.treatment)


class AlfAdapter:
    """Episode tracker (phase, location) and goal-slot action keys of experiment_1's ALFWorld JitRL."""
    env = 'alfworld'

    def __init__(self, P):
        self.sys_prompt = P['step_score_system']

    def start(self, init_obs, task_type):
        self.goal_text = GP.extract_instruction(init_obs)
        self.goal = _Goal(GP.parse_instruction(self.goal_text), task_type)
        self.tracker = EpisodeState(self.goal)
        self.carrying_text = 'You are not carrying anything.'

    def observe(self, action, obs, admissible):
        """Fold one executed step into the tracker (carrying is read from the take/put observations)."""
        low = (obs or '').lower()
        m = re.match(r'take (.+?) from ', (action or '').lower())
        if m and 'you pick up' in low:
            self.carrying_text = f'You are carrying: a {m.group(1)}.'
        elif re.match(r'(put|move) ', (action or '').lower()) and ('you put' in low or 'you move' in low):
            self.carrying_text = 'You are not carrying anything.'
        self.tracker.update(obs, action, self.carrying_text, admissible, False)

    def location(self, state):
        return self.tracker.location_key()

    def norm(self, action, state):
        return AU.normalize_action(action, self.goal)

    def ground(self, norm_action, state, cands):
        return AU.denormalize_action(norm_action, state['admissible'], self.goal)

    def explore_prob(self, action_rewards):
        return exploration_probability(action_rewards)

    def reward_scale(self):
        return ALF_REWARD_SCALE

    def allowed(self):
        return ALF_ALLOWED

    def judge_prompt(self, goal, records):
        lines = []
        for i, r in enumerate(records):
            lines.append(f"Step {i}: [PHASE] {r['phase']}")
            lines.append(f"  State: {r['state_text'][:400]}")
            lines.append(f"  Action: {r['action']}")
        lines.append(f"Step {len(records)}: State: {(records[-1]['next_text'] if records else '')[:400]}")
        return (f'Score each action in this episode.\n\nTASK GOAL: {goal}\n\n\nTrajectory:\n' + '\n'.join(lines) +
                f'\n\nReturn one entry per step (steps 0..{len(records) - 1}), with\n'
                '`detailed_reasoning` as ONE sentence of at most 25 words.')


NUM_SEG = re.compile(r'^\d+$')
HASH_SEG = re.compile(r'^[A-Za-z0-9_\-=]{20,}$')
BID_CALL = re.compile(r"^(\w+)\(\s*['\"]([^'\"]+)['\"]\s*(,.*)?\)$", re.S)


class WebAdapter:
    """Normalized URL key and bid-free action keys of the upstream WebArena JitRL (memory_agents/utils/utils.py)."""
    env = 'webarena'

    def __init__(self, P, envmod, site):
        self.sys_prompt, self.W, self.site = P['step_score_system'], envmod, site

    def start(self, goal, task_type=None):
        self.goal_text = goal

    def observe(self, action, obs, admissible):
        pass

    def location(self, state):
        from urllib.parse import urlsplit
        segs = [s for s in urlsplit(state['url'] or '').path.split('/') if s]
        segs = ['ID' if NUM_SEG.match(s) else 'HASH' if HASH_SEG.match(s) else s for s in segs]
        return f"{self.site}/{'/'.join(segs)}"

    def norm(self, action, state):
        a = (action or '').strip()
        if a.startswith('send_msg_to_user('):
            return "send_msg_to_user('xxx')"
        m = BID_CALL.match(a)
        if m and m.group(1) in self.W.BID_ACTIONS:
            el = self.W.element_of(a, state['axtree']) or 'element'
            return f"{m.group(1)}([{el}]{m.group(3) or ''})"
        return a

    def ground(self, norm_action, state, cands):
        m = re.match(r'^(\w+)\(\[(.*?)\](,.*)?\)$', norm_action, re.S)
        if not m:
            return None if norm_action.startswith('send_msg_to_user(') else norm_action
        name, el, rest = m.group(1), m.group(2), m.group(3) or ''
        for line in (state['axtree'] or '').splitlines():
            hit = re.match(r'^\s*\[([^\]]+)\]\s*(.*)$', line)
            if hit and hit.group(2).strip()[:120] == el:
                return self.W.repair_action(f"{name}('{hit.group(1)}'{rest})", state['axtree'])
        return None

    def explore_prob(self, action_rewards):
        return WEB_EXPLORATION_PROB

    def reward_scale(self):
        return 1.0

    def allowed(self):
        return None

    def judge_prompt(self, goal, records):
        traj = ''
        for i, r in enumerate(records):
            traj += f"Step {i}:\nState: {r['state_text'][:1500]}\nAction: {r['norm']}\nReward: 0\n\n"
        traj += f"Step: {len(records)}:\nState: {(records[-1]['next_text'] if records else '')[:1500]}\n"
        return f"""You are evaluating a web agent's trajectory to determine if it successfully completed the task.

TASK GOAL: {goal}

Based on the trajectory below, score each action based on whether it led to helpful webpage results toward the goal.

For each step, write "detailed_reasoning" in this exact order:
1. Describe the webpage result: start with "After this action, the webpage showed:" and describe what appeared in the NEXT step's State
2. Evaluate if it is helpful: write "This result is [helpful/unhelpful] because:" and explain why
3. Give the score with justification: write "Score: [number] - Future agents should [repeat/avoid] this"

Score range: -3 to +3 (use +-3 for certain cases, only lower magnitude when uncertain).

Trajectory:
{traj}
Return one entry per step (steps 0..{len(records) - 1})."""


# ---- the JitRL memory and decision --------------------------------------------------------------------------------------
class JitRL:
    name = 'jitrl'

    def __init__(self, adapter, llm, rng_seed=0):
        self.A, self.llm = adapter, llm
        self.memory = []      # one entry per stored step
        self.episodes = 0
        self.rng = random.Random(rng_seed)

    def state(self):
        return dict(memory=self.memory, episodes=self.episodes)

    def load(self, state):
        self.memory, self.episodes = list(state['memory']), state['episodes']

    def start_episode(self, seed):
        self.rng = random.Random(seed)
        self.history, self.records = [], []

    def retrieve(self, state):
        loc, goal_t = self.A.location(state), tokens(self.A.goal_text)
        hist_t = tokens(' '.join(self.history))
        thr = R_THRESHOLD - 0.1 * min(len(self.history) / 20.0, 1.0)
        scored = []
        for m in self.memory:
            if m['loc'] != loc:
                continue
            task_sim = jaccard1(goal_t, m['goal_tokens'])
            if task_sim <= TASK_SIM_THRESHOLD:
                continue
            sim = HISTORY_WEIGHT * jaccard1(hist_t, m['hist_tokens']) + TASK_WEIGHT * task_sim
            if sim < thr:
                continue
            scored.append((sim, discounted(m['future']), m['action']))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        return scored[:TOP_K]

    def decide(self, state, cands, logp):
        """(chosen action, log). cands/logp: the class set and its normalized log pi_theta(. | s, D)."""
        opts = [dict(action=a, norm=self.A.norm(a, state), p=math.exp(lp)) for a, lp in zip(cands, logp)]
        nearest = self.retrieve(state)
        log = dict(n_retrieved=len(nearest), injected=[])
        if nearest:
            action_rewards = {}
            for _sim, dret, a in nearest:
                action_rewards.setdefault(a, []).append(dret)
            have = {o['norm'] for o in opts}
            for norm_a, rewards in action_rewards.items():
                if norm_a in have or not rewards or sum(rewards) / len(rewards) <= 0:
                    continue
                g = self.A.ground(norm_a, state, cands)
                if g is None:
                    continue
                opts.append(dict(action=g, norm=norm_a, p=0.0))
                have.add(norm_a)
                log['injected'].append(g)
            avg = {a: sum(v) / len(v) for a, v in action_rewards.items()}
            allr = [x for v in action_rewards.values() for x in v]
            count = len(allr)
            overall = sum(allr) / count if count else 0.0
            explore = self.A.explore_prob(action_rewards)
            added = False
            for o in opts:
                if o['norm'] not in avg:
                    avg[o['norm']] = (overall + (EXPLORATION_ALPHA / count if count else EXPLORATION_ALPHA)
                                      if self.rng.random() < explore else 0.0)
                    added = True
            if added and avg:
                overall = sum(avg.values()) / len(avg)
            adv = {a: v - overall for a, v in avg.items()}
            denom = max([abs(adv[o['norm']]) for o in opts if o['norm'] in adv] or [0.0]) + EPS  # Eq. 25 over C
            w = min(1.0 + (self.episodes / 50.0) * 0.5, 1.5)
            for o in opts:
                o['adv'] = adv.get(o['norm'], 0.0) / denom
                o['score'] = math.log(max(o['p'], P_FLOOR)) + w * o['adv']
            log.update(exploration_prob=explore, episode_weight=w)
        else:
            for o in opts:
                o['adv'], o['score'] = 0.0, math.log(max(o['p'], P_FLOOR))
        best = max(range(len(opts)), key=lambda i: (opts[i]['score'], -i))
        base = int(np.argmax(logp))
        log.update(chosen=opts[best]['action'], base_choice=cands[base], changed=opts[best]['action'] != cands[base],
                   options=[dict(action=o['action'], p=round(o['p'], 4), adv=round(o['adv'], 4), score=round(o['score'], 4))
                            for o in opts])
        return opts[best]['action'], log

    def record(self, state, action, state_text, next_text, phase=None):
        self.records.append(dict(action=action, norm=self.A.norm(action, state), loc=self.A.location(state),
                                 hist_tokens=tokens(' '.join(self.history)), state_text=state_text, next_text=next_text,
                                 phase=phase))
        self.history.append(self.records[-1]['norm'])

    def end_episode(self, goal):
        """Judge every step with the actor model and add the episode to the memory. Returns the judge log."""
        if not self.records:
            return dict(stored=False, reason='no steps')
        scores, reasons, attempts = step_scores(self.llm, self.A.sys_prompt, self.A.judge_prompt(goal, self.records),
                                                [r['action'] for r in self.records], allowed=self.A.allowed())
        if scores is None:
            return dict(stored=False, reason='judge failed', attempts=attempts)
        scale = self.A.reward_scale()
        rewards = [s * scale for s in scores]
        self.episodes += 1
        goal_t = tokens(goal)
        for i, r in enumerate(self.records):
            self.memory.append(dict(ep=self.episodes, loc=r['loc'], goal_tokens=goal_t, hist_tokens=r['hist_tokens'],
                                    action=r['norm'], future=rewards[i:]))
        return dict(stored=True, raw_scores=scores, reasons=reasons, attempts=attempts)
