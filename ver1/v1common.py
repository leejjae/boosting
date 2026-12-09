"""Shared pieces of ver1: demonstrations, positions (demonstration steps) and their log-prob rows."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from boost.core import Problem, pad  # noqa: E402
from boost.models import parallel_map  # noqa: E402


def load_demos(path):
    return json.loads(Path(path).read_text())


def group_key(data):
    """Field of an ALFWorld plan task that names its group in this demo file: 'room_type' for
    data/alfworld_room_demos.json (GUIDE_DEMOS.md), 'task_type' for the older data/alfworld_demos.json."""
    return data.get('grouping', 'task_type')


def select_D(pool, K):
    assert len(pool) >= K, f'pool has {len(pool)} demonstrations, K = {K}'
    return pool[:K]


def prompt_demos(D, i, mode):
    """Demonstrations in the prompt when scoring a step of D[i] (spec_ver1 3.3 prompt rule).
    mode: 'loo' = D_{-i} (K >= 2), 'none' = no demonstrations (K = 1 and the no-few-shot ablation 6.4)."""
    if mode == 'none':
        return []
    return [d for j, d in enumerate(D) if j != i]


def build_positions(envmod, D, mode):
    """One position per demonstration step: state, expert action, class set, the demonstrations in its prompt.
    group = the demonstration index for K >= 2 (d* is held out), the global step index for K = 1 (A is held out)."""
    K = len(D)
    out = []
    for i, d in enumerate(D):
        demos = prompt_demos(D, i, mode)
        for t, (state, action, cands, _nxt) in enumerate(envmod.demo_steps(d)):
            out.append(dict(i=i, t=t, demo_id=d['id'], state=state, action=action, cands=cands, demos=demos,
                            group=i if K >= 2 else len(out)))
    return out


def demo_seed(demo_id, t):
    """vLLM seed of the proposal samples at a demonstration step (ReAct form, WebArena)."""
    return zlib.crc32(f'{demo_id}:{t}'.encode())


def think_steps(policy, envmod, demo, demos, n=5, temperature=0.7):
    """[(state, expert action, class set)] of one demonstration for the ReAct-form policy (boost/think.py).
    ALFWorld: the stored admissible commands. WebArena: the state also carries pi_theta's thoughts at the earlier steps
    of the demonstration (as an episode does), and the class set is pi_theta's own action after its thought + n samples
    of that position + the expert action; the proposals stored in the demonstration file belong to the score form."""
    from boost.think import thought_line
    out, thoughts = [], []
    for t, (state, action, cands, _nxt) in enumerate(envmod.demo_steps(demo)):
        if policy.kind == 'webarena':
            state = dict(state, thoughts=list(thoughts))
            cands, _raw = policy.propose(state, demos, n=n, temperature=temperature, seed=demo_seed(demo['id'], t))
            if action not in cands:
                cands.append(action)
            thoughts.append(thought_line(policy.thought(state, demos, [])['think']))
        out.append((state, action, list(cands)))
    return out


def think_positions(policy, envmod, D, mode, n=5, temperature=0.7, workers=4):
    """build_positions for the ReAct-form policy (same fields; the demonstrations are walked in parallel, their steps
    in order because a WebArena state holds the thoughts of the steps before it)."""
    K = len(D)
    per_demo = parallel_map(lambda i: think_steps(policy, envmod, D[i], prompt_demos(D, i, mode), n, temperature),
                            list(range(K)), workers)
    out = []
    for i, steps in enumerate(per_demo):
        demos = prompt_demos(D, i, mode)
        for t, (state, action, cands) in enumerate(steps):
            out.append(dict(i=i, t=t, demo_id=D[i]['id'], state=state, action=action, cands=cands, demos=demos,
                            group=i if K >= 2 else len(out)))
    return out


def extend_positions(policy, positions, idxs, texts, workers):
    """ReAct form, WebArena: add to the class set of each listed position the action every teacher (one per text)
    writes after its own thought. Returns the positions whose class set grew (the dicts in `positions` are replaced,
    not changed, so a copied list keeps the earlier class sets)."""
    sets = [[t] for t in texts]
    idxs = list(idxs)
    if not sets or not idxs:
        return []

    def one(k):
        p = positions[k]
        return policy.extend(p['state'], p['cands'], p['demos'], sets)
    grown = []
    for k, new in zip(idxs, parallel_map(one, idxs, workers)):
        if len(new) > len(positions[k]['cands']):
            positions[k] = dict(positions[k], cands=new)
            grown.append(k)
    return grown


def greedy_moves(policy, positions, idxs, text, workers):
    """ReAct form: how the action written after the thought changes when the note `text` is in the prompt, on the
    listed positions: moved = differs from pi_theta's, fixed = pi_theta's is not the expert action and the teacher's
    is, broke = the reverse."""
    idxs = list(idxs)

    def one(k):
        p = positions[k]
        b, q = policy.greedy_actions(p['state'], p['demos'], [[], [text]])
        return b != q, b != p['action'] and q == p['action'], b == p['action'] and q != p['action']
    res = parallel_map(one, idxs, workers)
    return dict(moved=sum(r[0] for r in res), fixed=sum(r[1] for r in res), broke=sum(r[2] for r in res), of=len(idxs))


class View:
    """The classification problem on the current class sets: pi_theta's rows, each adopted teacher's rows, the padded
    Problem and the teachers' h matrices. The score form has one View for the whole run; in the ReAct form on WebArena
    a class set grows with each teacher's own action, and the View is rebuilt on the changed positions."""

    def __init__(self, positions, base_rows, teacher_rows=()):
        self.positions, self.base_rows, self.teacher_rows = positions, base_rows, list(teacher_rows)
        self.P = problem(positions, base_rows)
        self.hs = [h_matrix(self.P, base_rows, r) for r in self.teacher_rows]

    def adopt(self, teacher_rows):
        self.teacher_rows.append(teacher_rows)
        self.hs.append(h_matrix(self.P, self.base_rows, teacher_rows))

    def with_teacher(self, policy, text, texts, idxs, workers, grows):
        """(view, the teacher's rows on idxs, number of grown class sets). grows: the class set of each position of
        idxs first takes the teacher's own action; pi_theta and the adopted teachers (their notes: texts) are then
        scored again there. Otherwise the view is this one."""
        view, grown = self, []
        if grows:
            trial = list(self.positions)
            grown = extend_positions(policy, trial, idxs, [text], workers)
            if grown:
                base_rows = {**self.base_rows, **rows(policy, trial, grown, [], workers)}
                teacher_rows = [{**r, **rows(policy, trial, [k for k in grown if k in r], [t], workers)}
                                for r, t in zip(self.teacher_rows, texts)]
                view = View(trial, base_rows, teacher_rows)
        return view, rows(policy, view.positions, idxs, [text], workers), len(grown)


def rows(policy, positions, idxs, feedbacks, workers):
    """{position index: normalized log pi(. | s, demos, feedbacks) over its class set}."""
    def one(k):
        p = positions[k]
        return list(policy.log_probs(p['state'], p['cands'], p['demos'], [list(feedbacks)])[0])
    return dict(zip(idxs, parallel_map(one, list(idxs), workers)))


def problem(positions, base_rows):
    base, mask = pad([base_rows[k] for k in range(len(positions))])
    y = [p['cands'].index(p['action']) for p in positions]
    return Problem(base, mask, y, [p['group'] for p in positions])


def h_matrix(P, base_rows, teacher_rows):
    """h = log q - log pi_theta on the positions where the teacher was computed, 0 elsewhere."""
    h = np.zeros_like(P.base)
    for k, r in teacher_rows.items():
        h[k, :len(r)] = np.asarray(r) - np.asarray(base_rows[k])
    return P.clean(h)
