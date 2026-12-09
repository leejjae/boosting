"""The two probability models read off the frozen LLM, with forward results cached on disk.

Policy (spec_ver1 3.1-3.3, spec_ver2 3.8)
  log pi_theta(a | s, D, f) over the class set of s (admissible commands / proposed actions), renormalized over it.
  One forward per (prompt, action); a feedback set is one prompt (an empty set is pi_theta itself).

World model (spec_ver2 3.1-3.3, 3.11)
  Per token position (t, i) of the observed response s'_t: the next-token distribution of pi_theta(. | x_{t,i}, f).
  The vocabulary is lumped into classes C_{t,i} = top-k tokens of pi_theta(. | x_{t,i}) + the observed token + 'other'
  (spec_ver2 7: "상위 token과 실제 token으로 근사"). For pi_theta every value is exact (top-k entries and the observed
  token's log-prob come from the server; 'other' = 1 - their mass). For a teacher q, the observed token is exact and a
  base top-k token that is outside q's own top-k is imputed as (q's k-th log-prob - margin), an upper-bounded guess
  (the true value is below q's k-th log-prob); 'other' takes the remaining mass and the vector is renormalized.
"""
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .core import normalize, smooth
from .store import sha

IMPUTE_MARGIN = 1.0
OTHER_FLOOR = 1e-6


class Policy:
    form = 'score'  # the action is scored right after the prompt (no thought); boost/think.py holds the ReAct form
    eps = 0.0  # log_probs are mixed with the uniform distribution over the class set (core.smooth); 0 = off

    def __init__(self, llm, envmod, kv=None):
        self.llm, self.env, self.kv = llm, envmod, kv

    def propose(self, state, demos=(), n=5, temperature=0.7, seed=None):
        """WebArena class set of a non-demonstration state: (distinct valid proposals of pi_theta, raw samples)."""
        return self.env.propose(self.llm, state, demos, n=n, temperature=temperature, seed=seed)

    def extend(self, state, cands, demos=(), feedback_sets=((),)):
        """Score form: the class set does not depend on the feedback sets."""
        return list(cands)

    def raw(self, state, cands, demos, feedback_sets):
        """[[sequence log-prob of a for a in cands] for each feedback set] (cached)."""
        prompts = [self.env.policy_prompt(state, demos, fs) for fs in feedback_sets]
        sys_p = prompts[0][0]
        out, todo = [None] * len(prompts), []
        for j, (s, u) in enumerate(prompts):
            key = sha('policy', self.llm.model, s, u, cands)
            hit = self.kv.get(key) if self.kv else None
            if hit is not None:
                out[j] = hit
            else:
                todo.append((j, key, u))
        if todo:
            res = self.llm.score_many(sys_p, [u for _, _, u in todo], cands)
            for (j, key, _), r in zip(todo, res):
                r = [x if math.isfinite(x) else -1e9 for x in r]
                out[j] = r
                if self.kv:
                    self.kv.put(key, r)
        return out

    def log_probs(self, state, cands, demos=(), feedback_sets=((),)):
        """[normalized log pi(. | s, D, fs) over cands for fs in feedback_sets]."""
        return [smooth(normalize(r), self.eps) for r in self.raw(state, cands, demos, feedback_sets)]


def make_policy(form, llm, envmod, kv=None, eps=0.0):
    """'score' (spec_ver1 3.1: the action right after the prompt) or 'think' (ReAct form: boost/think.py).
    eps: every distribution is mixed with the uniform one over its class set (core.smooth)."""
    if form == 'think':
        from .think import ThinkPolicy
        policy = ThinkPolicy(llm, envmod, kv)
    else:
        assert form == 'score', form
        policy = Policy(llm, envmod, kv)
    assert 0.0 <= eps < 1.0, eps
    policy.eps = eps
    return policy


def lump(dist, class_ids, margin=IMPUTE_MARGIN):
    """Per position: log-probs over class_ids[i] + ['other'], renormalized (see the module docstring)."""
    rows = []
    for i, ids in enumerate(class_ids):
        top = dict(dist['topk'][i] or {})
        top[dist['ids'][i]] = dist['logprobs'][i]
        floor = (min(top.values()) - margin) if top else -30.0
        vals = [top.get(t, floor) for t in ids]
        mass = sum(math.exp(v) for v in vals)
        other = math.log(max(1.0 - mass, OTHER_FLOOR))
        rows.append(list(normalize(vals + [other])))
    return rows


def classes_from_base(dist, k):
    """C_{t,i} = top-k of pi_theta + the observed token (its index is y). Returns (class ids per position, y)."""
    class_ids, y = [], []
    for i, obs in enumerate(dist['ids']):
        top = sorted((dist['topk'][i] or {}).items(), key=lambda kv: -kv[1])[:k]
        ids = [int(t) for t, _ in top]
        if obs not in ids:
            ids.append(obs)
        class_ids.append(ids)
        y.append(ids.index(obs))
    return class_ids, y


class WorldModel:
    def __init__(self, llm, envmod, kv=None, topk=20, margin=IMPUTE_MARGIN):
        self.llm, self.env, self.kv, self.topk, self.margin = llm, envmod, kv, topk, margin

    def dist(self, state, action, target, feedbacks=()):
        sys_p, user = self.env.wm_prompt(state, action, feedbacks)
        key = sha('wm', self.llm.model, self.topk, sys_p, user, target)
        hit = self.kv.get(key) if self.kv else None
        if hit is None:
            hit = self.llm.token_dists(sys_p, [user], target, topk=self.topk)[0]
            hit['topk'] = [{int(k): v for k, v in t.items()} if t else {} for t in hit['topk']]
            if self.kv:
                self.kv.put(key, dict(ids=hit['ids'], logprobs=hit['logprobs'],
                                      topk=[[[k, v] for k, v in t.items()] for t in hit['topk']]))
        else:
            hit = dict(ids=hit['ids'], logprobs=hit['logprobs'], topk=[{int(k): v for k, v in t} for t in hit['topk']])
        return hit

    def base_classes(self, state, action, target):
        """(class ids per position, y, lumped log pi_theta rows) of one transition."""
        d = self.dist(state, action, target)
        class_ids, y = classes_from_base(d, self.topk)
        return class_ids, y, lump(d, class_ids, self.margin)

    def teacher_rows(self, state, action, target, class_ids, feedbacks):
        return lump(self.dist(state, action, target, feedbacks), class_ids, self.margin)


def parallel_map(fn, items, workers=16):
    if workers <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def as_array(rows):
    return np.asarray(rows, dtype=np.float64)
