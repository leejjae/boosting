"""Shared pieces of ver1: demonstrations, positions (demonstration steps) and their log-prob rows."""
import json
import sys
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
