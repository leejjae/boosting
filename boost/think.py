"""ReAct-form policy: think, then act, with exact action probabilities (spec_ver1 7, 'thought를 쓰는 agent의 action 확률').

pi_theta(a | s, D, f) in ReAct form:
  1. The prompt is the one of the baselines' ReAct actor (baselines/actors.py: same system prompt, demonstrations,
     state text and final instruction 'Think, then give the next action.'). The notes f go right before that
     instruction (the place they have in the score-form prompt).
  2. z = the thought the model writes at temperature 0: its output up to the 'Action:' line. One generation per
     (state, D, f), cached. Nothing is sampled, so z is a function of the prompt.
  3. log pi(a | s, D, f) = log-probability of ' a<|im_end|>' right after '<z>\\nAction:', renormalized over the class
     set of the state.
pi is an ordinary conditional distribution over the class set, so spec_ver1 3.2-3.8 applies unchanged
(h = log q - log pi_theta, the check, the line search, the ensemble). No votes, no extra samples.

Class set
  ALFWorld   the admissible commands (as in score form).
  WebArena   base set = the action pi_theta writes after its own thought + the distinct valid actions among n samples
             of that same position (T = 0.7, the plan's temperature). Every other prompt whose distribution enters the
             decision (each teacher, the context arm) adds the action it writes after its own thought (`extend`), so
             no distribution is renormalized over a set that lacks its own choice. At a demonstration step the expert
             action is in the set as well.
WebArena state: like the ReAct actor, the prompt shows the last 5 thoughts of the earlier steps. They are the
thoughts of pi_theta (no notes) at those steps, state['thoughts'], the same for pi_theta and every teacher, so all
distributions are conditioned on one state.
"""
import math
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from baselines.actors import ACTION_RE, ALF_SYSTEM, WEB_FORMAT, alf_ground, first_call, last_action_text, think_of

from .core import normalize, smooth
from .llm import render_chat_prefix
from .store import sha

RECENT_THOUGHTS, THOUGHT_CHARS = 5, 300  # as baselines.actors.WebReAct
MAX_TOKENS = dict(alfworld=512, webarena=1024)  # as the ReAct actors
ACTION_TOKENS = 200  # a sampled action after the thought (WebArena proposals)


def split_thought(raw):
    """(text before the last 'Action:' of the output, True if there is such a line)."""
    m = None
    for m in ACTION_RE.finditer(raw or ''):
        pass
    if m is None:
        return (raw or '').rstrip(), False
    return raw[:m.start()].rstrip(), True


def recent_block(thoughts):
    if not thoughts:
        return ''
    rows = thoughts[-RECENT_THOUGHTS:]
    off = len(thoughts) - len(rows)
    return 'YOUR RECENT THOUGHTS:\n' + '\n'.join(f'{off + i + 1}. {t[:THOUGHT_CHARS]}' for i, t in enumerate(rows)) + '\n\n'


def thought_line(think):
    """A thought as it is kept for the next steps' prompts (baselines.actors.WebReAct.act)."""
    return (think or '').replace('\n', ' ')


class ThinkPolicy:
    form = 'think'
    eps = 0.0  # log_probs are mixed with the uniform distribution over the class set (core.smooth); 0 = off

    def __init__(self, llm, envmod, kv=None, workers=8):
        self.llm, self.env, self.kv = llm, envmod, kv
        self.kind = envmod.__name__.rsplit('.', 1)[-1]
        assert self.kind in MAX_TOKENS, self.kind
        self.max_tokens = MAX_TOKENS[self.kind]
        self._pool = ThreadPoolExecutor(max_workers=workers)

    # ---- prompt ----------------------------------------------------------------------------------------------------
    def prompt(self, state, demos=(), feedbacks=()):
        """(system, user): the ReAct actor's prompt, the notes right before the final instruction."""
        E = self.env
        if self.kind == 'alfworld':
            adm = '\n'.join(state['admissible'])
            user = (f"{E.demos_block(demos)}Here is the task.\n{E.transcript(state['init_obs'], state['steps'])}\n\n"
                    f"ADMISSIBLE ACTIONS:\n{adm}\n\n{E.feedback_block(feedbacks)}Think, then give the next action.")
            return ALF_SYSTEM, user
        user = (f'{E.demos_block(demos)}Here is the task.\n{E.state_text(state)}\n\n{recent_block(state.get("thoughts"))}'
                f'{E.feedback_block(feedbacks)}Think, then give the next action.')
        return E.SYS_POLICY + WEB_FORMAT, user

    def _cached(self, key, fn):
        hit = self.kv.get(key) if self.kv else None
        if hit is None:
            hit = fn()
            if self.kv:
                self.kv.put(key, hit)
        return hit

    # ---- thought ---------------------------------------------------------------------------------------------------
    def ground(self, text, state):
        """The action the output names, as an element of the environment's action space, or None."""
        if self.kind == 'alfworld':
            a, how = alf_ground(text, state['admissible'])
            return None if how == 'unmatched' else a
        return self.env.repair_action(first_call(text), state['axtree'])

    def thought(self, state, demos=(), feedbacks=()):
        """dict(raw, lead, think, action): the T = 0 output for this prompt; lead = '<thought>\\nAction:' (the text
        the action is scored after), think = the thought as logged / shown at later steps, action = the action the
        output itself names (None if it names no valid one)."""
        sys_p, user = self.prompt(state, demos, feedbacks)
        raw = self._cached(sha('think', self.llm.model, sys_p, user, self.max_tokens),
                           lambda: self.llm.chat(sys_p, user, n=1, temperature=0.0, max_tokens=self.max_tokens)[0])
        thought, has_action = split_thought(raw)
        lead = (thought + '\n' if thought else '') + 'Action:'
        action = self.ground(last_action_text(raw), state) if has_action else None
        return dict(raw=raw, lead=lead, think=think_of(raw), action=action, sys=sys_p, user=user)

    def thoughts(self, state, demos, feedback_sets):
        sets = [list(fs) for fs in feedback_sets]
        if len(sets) == 1:
            return [self.thought(state, demos, sets[0])]
        return list(self._pool.map(lambda fs: self.thought(state, demos, fs), sets))

    def greedy_actions(self, state, demos=(), feedback_sets=((),)):
        return [t['action'] for t in self.thoughts(state, demos, feedback_sets)]

    # ---- class set (WebArena) ---------------------------------------------------------------------------------------
    def propose(self, state, demos=(), n=5, temperature=0.7, seed=None):
        """(base class set, raw samples): pi_theta's own action after its thought, then the distinct valid actions
        among n samples of the same position."""
        t = self.thought(state, demos, [])
        outs = []
        if n:
            outs = self._cached(sha('think_propose', self.llm.model, t['sys'], t['user'], t['lead'], n, temperature, seed),
                                lambda: self.llm.complete(render_chat_prefix(t['sys'], t['user']) + t['lead'], n=n,
                                                          temperature=temperature, max_tokens=ACTION_TOKENS, seed=seed))
        cands = [t['action']] if t['action'] else []
        for o in outs:
            a = self.ground((o or '').strip().strip('`').strip(), state)
            if a and a not in cands:
                cands.append(a)
        return cands or [self.env.FALLBACK_ACTION], outs

    def extend(self, state, cands, demos=(), feedback_sets=((),)):
        """cands + the action each prompt writes after its own thought (WebArena; ALFWorld's set is already complete)."""
        if self.kind == 'alfworld':
            return list(cands)
        out = list(cands)
        for a in self.greedy_actions(state, demos, feedback_sets):
            if a and a not in out:
                out.append(a)
        return out

    # ---- probabilities ----------------------------------------------------------------------------------------------
    def raw(self, state, cands, demos=(), feedback_sets=((),)):
        """[[log-prob of ' a<|im_end|>' after the thought of this feedback set for a in cands] for each set] (cached)."""
        cands = list(cands)
        ths = self.thoughts(state, demos, feedback_sets)

        def one(t):
            r = self._cached(sha('think_policy', self.llm.model, t['sys'], t['user'], t['lead'], cands),
                             lambda: self.llm.score_after(t['sys'], t['user'], t['lead'], [' ' + a for a in cands]))
            return [x if x == x and x not in (float('inf'), float('-inf')) else -1e9 for x in r]
        if len(ths) == 1:
            return [one(ths[0])]
        return list(self._pool.map(one, ths))

    def log_probs(self, state, cands, demos=(), feedback_sets=((),)):
        """[normalized log pi(. | s, D, fs) over cands for fs in feedback_sets]."""
        return [smooth(normalize(r), self.eps) for r in self.raw(state, cands, demos, feedback_sets)]

    # ---- sampled thoughts (boosting only) -----------------------------------------------------------------------------
    def sampled_probs(self, state, cands, action, demos=(), feedbacks=(), n=8, temperature=0.7, seed=0):
        """[pi(action | s, D, f, z_j) for n thoughts z_j sampled at `temperature`]: their mean estimates the probability
        of `action` with the thought marginalized. Used by ver1/boost2.py --adopt sedge to judge a feedback; pi itself
        (the policy that is boosted and evaluated) stays the T = 0 thought above. Each value is exact after its thought,
        normalized over cands + the action that output itself names when it is a valid one outside cands (what `extend`
        does for the T = 0 thoughts). 0.0 for every thought if `action` is not in cands."""
        cands = list(cands)
        if action not in cands:
            return [0.0] * n
        sys_p, user = self.prompt(state, demos, feedbacks)
        raws = self._cached(sha('think_samples', self.llm.model, sys_p, user, self.max_tokens, n, temperature, seed),
                            lambda: self.llm.chat(sys_p, user, n=n, temperature=temperature, max_tokens=self.max_tokens, seed=seed))

        def one(raw):
            thought, has_action = split_thought(raw)
            lead = (thought + '\n' if thought else '') + 'Action:'
            own = self.ground(last_action_text(raw), state) if has_action else None
            cs = cands + [own] if own and own not in cands else cands
            r = self._cached(sha('think_policy', self.llm.model, sys_p, user, lead, cs),
                             lambda: self.llm.score_after(sys_p, user, lead, [' ' + a for a in cs]))
            lp = normalize([x if x == x and x not in (float('inf'), float('-inf')) else -1e9 for x in r])
            return float(math.exp(lp[cands.index(action)]))
        return list(self._pool.map(one, list(raws)))


class SampledThinkPolicy(ThinkPolicy):
    """The ReAct-form policy with the thought marginalized by sampling, for BOOSTING ONLY (ver1/boost2.py
    --sampled_policy): pi_bar(a | s, D, f) = (1 / n) sum_j pi(a | s, D, f, z_j), z_j = n thoughts sampled at
    `temperature` for the prompt (s, D, f), each pi(. | ., z_j) exact after its thought.

    Why: after ONE thought almost all the probability sits on one action, so the loss and the line search are carried
    by the tail values of the steps the policy gets wrong, and a feedback acts only by flipping whole steps. The mean
    over sampled thoughts moves in steps of 1 / n thoughts, so a feedback that turns some of the thoughts to the expert
    action lowers the loss before the first choice flips.

    eps = 1 / (n + 1): n samples cannot tell a probability below about 1 / n from 0, so one more thought with the
    uniform distribution is added to the mean (add-one smoothing). A step where no sampled thought reaches the expert
    action then has the loss log((n + 1) |A|) whatever its tail values are; without it those steps (half of the
    ALFWorld training steps at n = 8) would again carry the loss by their tails.

    The evaluated policy is NOT this one: ver1/evaluate.py and ver1/stage1.py use ThinkPolicy (one T = 0 thought) with
    the feedbacks and coefficients found here. thought() / greedy_actions() are the T = 0 ones of the base class (the
    WebArena state keeps pi_theta's T = 0 thoughts of the earlier steps, as an episode does).
    WebArena class sets: besides what ThinkPolicy puts in, the action every sampled thought names (`propose` for
    pi_theta's samples, `extend` for a teacher's), so no sampled distribution lacks its own choice."""

    def __init__(self, llm, envmod, kv=None, workers=8, n=8, temperature=0.7, seed=0):
        super().__init__(llm, envmod, kv, workers)
        assert n >= 2, n
        self.n, self.temperature, self.seed = n, temperature, seed
        self.eps = 1.0 / (n + 1)

    def samples(self, state, demos=(), feedbacks=()):
        """[dict(lead, action, sys, user)] of the n sampled outputs for this prompt (cached)."""
        sys_p, user = self.prompt(state, demos, feedbacks)
        seed = (zlib.crc32(user.encode()) + 1000003 * self.seed) % 2 ** 31
        raws = self._cached(sha('think_samples', self.llm.model, sys_p, user, self.max_tokens, self.n, self.temperature, seed),
                            lambda: self.llm.chat(sys_p, user, n=self.n, temperature=self.temperature,
                                                  max_tokens=self.max_tokens, seed=seed))
        out = []
        for raw in raws:
            thought, has_action = split_thought(raw)
            out.append(dict(lead=(thought + '\n' if thought else '') + 'Action:', sys=sys_p, user=user,
                            action=self.ground(last_action_text(raw), state) if has_action else None))
        return out

    def raw(self, state, cands, demos=(), feedback_sets=((),)):
        """[log of the mean over the sampled thoughts of pi(. | s, D, fs, z_j) over cands, for each feedback set]."""
        cands = list(cands)

        def one(t):
            r = self._cached(sha('think_policy', self.llm.model, t['sys'], t['user'], t['lead'], cands),
                             lambda: self.llm.score_after(t['sys'], t['user'], t['lead'], [' ' + a for a in cands]))
            return normalize([x if x == x and x not in (float('inf'), float('-inf')) else -1e9 for x in r])
        out = []
        for fs in feedback_sets:
            lps = np.array(list(self._pool.map(one, self.samples(state, demos, list(fs)))))
            out.append(list(np.logaddexp.reduce(lps, axis=0) - math.log(len(lps))))
        return out

    def extend(self, state, cands, demos=(), feedback_sets=((),)):
        if self.kind == 'alfworld':
            return list(cands)
        out = list(cands)
        for fs in feedback_sets:
            for t in self.samples(state, demos, list(fs)):
                if t['action'] and t['action'] not in out:
                    out.append(t['action'])
        return out

    def propose(self, state, demos=(), n=5, temperature=0.7, seed=None):
        cands, outs = super().propose(state, demos, n, temperature, seed)
        return self.extend(state, cands, demos, [[]]), outs
