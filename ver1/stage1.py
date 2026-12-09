"""ver1 stage 1 (spec_ver1 6.2): expert-action log-probability on held-out validation demonstrations.

Validation demonstrations are pool[--val_from : --val_from + --n_val] of each group (never in D when K <= val_from).
D (all K) is in every prompt. Per step, the mean log-prob of the expert action under
  (i) few-shot pi_0, (a) every adopted feedback in context, (b) ensemble alpha = 1, (c) ensemble with boosted alphas.
(c) > (i): boosting adds something on top of few-shot; (c) > (a): a reason to use the ensemble; (c) - (b): the
coefficients' contribution.
--policy think (the form of the boosting run): the states and class sets of the validation steps are built as in
ver1/boost.py (v1common.think_steps), and on WebArena the class set also takes the own action of every teacher and of
the all-notes prompt, so (i), (a), (b), (c) are read on one class set.

  python ver1/stage1.py --env alfworld --boost runs/v1/alf_K3 --demos data/alfworld_demos.json --port 8000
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--boost', type=Path, required=True)
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--val_from', type=int, default=10)
    p.add_argument('--n_val', type=int, default=10)
    p.add_argument('--eval_demos', default='all', choices=('all', 'none'))
    p.add_argument('--policy', default='score', choices=('score', 'think'), help='the form of the boosting run (ver1/boost.py)')
    p.add_argument('--proposals', type=int, default=5, help='--policy think, WebArena: samples of the action after the thought')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--report', default='stage1.json', help='file name in --boost (one per server when groups are split)')
    args = p.parse_args()

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    policy = make_policy(args.policy, LLM.from_port(args.port, read_cache=not args.no_read_cache), envmod,
                         KV(args.boost / 'cache_stage1.sqlite'))
    think = policy.form == 'think'
    report = dict(version='ver1', stage=1, boost=str(args.boost), val_from=args.val_from, n_val=args.n_val, groups={}, created_utc=now())
    if think:
        report['policy'] = 'think'
    for f in sorted(args.boost.glob('*.json')):
        ens = json.loads(f.read_text())
        if ens.get('version') != 'ver1' or ens.get('status') != 'complete':
            continue
        g = ens['group']
        assert ens.get('policy', 'score') == args.policy, f'{f}: boosted with --policy {ens.get("policy", "score")}'
        pool = data['groups'][g]
        assert args.val_from >= ens['K'], 'validation demonstrations overlap D'
        D = select_D(pool, ens['K']) if args.eval_demos == 'all' else []
        val = pool[args.val_from:args.val_from + args.n_val]
        fbs = [x for x in ens['feedbacks'] if x['alpha'] > 0]
        texts, alphas = [x['text'] for x in fbs], [x['alpha'] for x in fbs]
        if think:
            per = parallel_map(lambda d: think_steps(policy, envmod, d, D, args.proposals, args.proposal_temperature),
                               val, args.workers)
            steps = [x for st in per for x in st]
        else:
            steps = [(s, a, c) for d in val for (s, a, c, _n) in envmod.demo_steps(d)]

        def one(item):
            s, a, cands = item
            sets = [[]] + ([[t] for t in texts] + [texts] if texts else [])
            cands = policy.extend(s, cands, D, sets[1:])  # ReAct form on WebArena: + the own action of each prompt
            y = cands.index(a)
            lps = policy.log_probs(s, cands, D, sets)
            out = dict(i=lps[0][y])
            if texts:
                out['a'] = lps[-1][y]
                out['b'] = ensemble_log_policy(lps[0], lps[1:-1], [1.0] * len(texts))[y]
                out['c'] = ensemble_log_policy(lps[0], lps[1:-1], alphas)[y]
            else:
                out['a'] = out['b'] = out['c'] = out['i']
            return out

        res = parallel_map(one, steps, args.workers)
        means = {k: float(np.mean([r[k] for r in res])) for k in ('i', 'a', 'b', 'c')}
        top = {k: float(np.mean([r[k] > -np.log(2) for r in res])) for k in ('i', 'a', 'b', 'c')}
        report['groups'][g] = dict(K=ens['K'], n_feedbacks=len(texts), alphas=alphas, n_val_demos=len(val), n_steps=len(steps),
                                   mean_logprob=means, frac_prob_above_half=top)
        print(f"{g:32s} K={ens['K']} fb={len(texts)} steps={len(steps)} | " +
              ' '.join(f'({k}) {means[k]:+.4f}' for k in ('i', 'a', 'b', 'c')), flush=True)
    atomic_json(args.boost / args.report, report)


if __name__ == '__main__':
    main()
