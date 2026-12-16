"""Stage 1: expert-action log-probability on held-out validation demonstrations of each group.

Validation demonstrations are pool[--val_from : --val_from + --n_val] of each group (never in D). D is in every prompt.
Per step, the log-prob of the expert action and whether it is the first choice (top1) under
  (i) pi_theta (few-shot),  (c) the boosted ensemble log pi_theta + sum_j alpha_j h_j.
The states and class sets are built as in ver1/boost2.py (v1common.think_steps: ReAct form, one thought at T = 0);
on WebArena the class set also takes the own action of every feedback prompt, so (i) and (c) are read on one set.
top1 is a count on states the run did not choose, so two runs of it do not drift apart as two episodes do.

  python ver1/stage1.py --env alfworld --boost runs/b2lr/alf/boost/lr09 --demos data/alfworld_room_demos.json --port 8004
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import load_demos, select_D, think_steps  # noqa: E402
from boost.core import ensemble_log_policy  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy, parallel_map  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402


KEYS = ('i', 'c')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--boost', type=Path, required=True)
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--val_from', type=int, default=10)
    p.add_argument('--n_val', type=int, default=10)
    p.add_argument('--proposals', type=int, default=5, help='WebArena: samples of the action after the thought')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--report', default='stage1.json', help='file name in --out (one per server when groups are split)')
    p.add_argument('--out', type=Path, default=None, help='folder of the report and the forward cache (default: --boost)')
    args = p.parse_args()
    args.out = args.out or args.boost
    args.out.mkdir(parents=True, exist_ok=True)

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    policy = make_policy('think', LLM.from_port(args.port, read_cache=not args.no_read_cache), envmod,
                         KV(args.out / 'cache_stage1.sqlite'))
    report = dict(version='ver1', stage=1, boost=str(args.boost), val_from=args.val_from, n_val=args.n_val, groups={},
                  created_utc=now(), policy='think')
    for f in sorted(args.boost.glob('*.json')):
        ens = json.loads(f.read_text())
        if ens.get('version') != 'ver1' or ens.get('status') != 'complete':
            continue
        g = ens['group']
        assert ens.get('policy') == 'think' and ens.get('prompt_mode') == 'loo', f'{f}: not a ReAct-form run with D in the prompt'
        pool = data['groups'][g]
        assert args.val_from >= ens['K'], 'validation demonstrations overlap D'
        D = select_D(pool, ens['K'])
        val = pool[args.val_from:args.val_from + args.n_val]
        fbs = [x for x in ens['feedbacks'] if x['alpha'] > 0]
        texts, alphas = [x['text'] for x in fbs], [x['alpha'] for x in fbs]
        per = parallel_map(lambda d: think_steps(policy, envmod, d, D, args.proposals, args.proposal_temperature),
                           val, args.workers)
        steps = [x for st in per for x in st]

        def one(item):
            s, a, cands = item
            sets = [[]] + [[t] for t in texts]
            cands = policy.extend(s, cands, D, sets[1:])  # WebArena: + the own action of each feedback prompt
            y = cands.index(a)
            lps = policy.log_probs(s, cands, D, sets)
            dists = dict(i=lps[0])
            if texts:
                dists['c'] = ensemble_log_policy(lps[0], lps[1:], alphas)
            out = {k: float(v[y]) for k, v in dists.items()}
            out['top1'] = {k: bool(int(np.argmax(v)) == y) for k, v in dists.items()}
            for k in KEYS:  # no adopted feedback: every arm is pi_0
                out.setdefault(k, out['i'])
                out['top1'].setdefault(k, out['top1']['i'])
            return out

        res = parallel_map(one, steps, args.workers)
        means = {k: float(np.mean([r[k] for r in res])) for k in KEYS}
        top = {k: float(np.mean([r[k] > -np.log(2) for r in res])) for k in KEYS}
        top1 = {k: float(np.mean([r['top1'][k] for r in res])) for k in KEYS}
        report['groups'][g] = dict(K=ens['K'], n_feedbacks=len(texts), alphas=alphas, n_val_demos=len(val), n_steps=len(steps),
                                   prompt_demos=len(D), mean_logprob=means, frac_prob_above_half=top, top1=top1,
                                   steps_top1={k: [int(r['top1'][k]) for r in res] for k in KEYS})
        print(f"{g:32s} K={ens['K']} fb={len(texts)} steps={len(steps)} | " +
              ' '.join(f'({k}) {means[k]:+.4f}' for k in KEYS) + ' | top1 ' + ' '.join(f'({k}) {top1[k]:.3f}' for k in KEYS), flush=True)
    atomic_json(args.out / args.report, report)


if __name__ == '__main__':
    main()
