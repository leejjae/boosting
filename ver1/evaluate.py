"""ver1 evaluation (spec_ver1 3.8, 6.3): solve each test task once with the fitted ensemble of its group.

Arms (6.2 / 6.3):
  fewshot  (i)  pi_0 = pi_theta(. | s, D)
  context  (a)  pi_theta(. | s, D, f_1..f_k): every adopted feedback in one prompt
  ens1     (b)  ensemble with every alpha = 1
  ens      (c)  ensemble with the boosted alphas:  log pi_k = log pi_theta + sum_j alpha_j (log q_j - log pi_theta)
--eval_demos all (default) puts D in every prompt; 'none' is K = 1 (가) and the no-few-shot ablation (6.4).
--alpha_sum_cap C scales the coefficients of ens / ens1 so that their sum is at most C (C = 1: pi_theta's exponent
1 - sum alpha is never negative). The smoothing of the boosting run (--smooth of ver1/boost.py) is read from the group
files and applied to every distribution here too.
The action is the argmax of the arm's policy over the state's class set (ALFWorld: admissible commands; WebArena:
distinct valid proposals of pi_theta(. | s, D), n = --proposals, T = 0.7). No reward or success reaches the agent.
--policy think (the form of the boosting run; boost/think.py): every prompt writes a thought first (T = 0) and the
action's probability is read after it. WebArena: the state also holds pi_theta's thoughts of the earlier steps (the
ReAct actor's 'recent thoughts'), and the class set is pi_theta's own action + its --proposals samples after the
thought + the own action of each prompt the arm reads.

  ALFWorld (venvs/jitrl):  python ver1/evaluate.py --env alfworld --boost runs/v1/alf_K3 --demos data/alfworld_demos.json \\
                              --arm ens --port 8000 --out runs/v1/alf_K3/eval --shard 0/2
  WebArena (venvs/webarena): python ver1/evaluate.py --env webarena --boost runs/v1/web_K3 --demos data/webarena_demos.json \\
                              --arm ens --site reddit --port 8000 --out runs/v1/web_K3/eval
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import ROOT, group_key, load_demos, select_D  # noqa: E402
from boost.core import cap_sum, ensemble_log_policy  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402

ARMS = ('fewshot', 'context', 'ens1', 'ens')


def arm_sets(arm, feedbacks):
    """The feedback sets whose prompts the arm reads besides pi_theta's own: none (fewshot), one holding every note
    (context), one per note (ens1, ens)."""
    texts = [f['text'] for f in feedbacks if f['alpha'] > 0]
    if arm == 'fewshot' or not texts:
        return []
    return [texts] if arm == 'context' else [[t] for t in texts]


def think_log(policy, state, demos, sets):
    """ReAct form: pi_theta's thought, and the action each prompt (pi_theta, then the arm's sets) writes after its own."""
    ths = policy.thoughts(state, demos, [[]] + sets)
    return dict(think=ths[0]['think'], greedy=[t['action'] for t in ths])


def decide(policy, state, cands, demos, arm, feedbacks, log_base=True, cap=None):
    """(chosen index, base choice, scores) of one state."""
    texts = [f['text'] for f in feedbacks if f['alpha'] > 0]
    if arm == 'fewshot' or not texts:
        lp = policy.log_probs(state, cands, demos, [[]])[0]
        j = int(np.argmax(lp))
        return j, j, list(lp)
    if arm == 'context':
        sets = ([[]] if log_base else []) + [texts]
        lps = policy.log_probs(state, cands, demos, sets)
        score = lps[-1]
        base = int(np.argmax(lps[0])) if log_base else None
        return int(np.argmax(score)), base, list(score)
    alphas = cap_sum([1.0 if arm == 'ens1' else f['alpha'] for f in feedbacks if f['alpha'] > 0], cap)
    lps = policy.log_probs(state, cands, demos, [[]] + [[t] for t in texts])
    score = ensemble_log_policy(lps[0], lps[1:], alphas)
    return int(np.argmax(score)), int(np.argmax(lps[0])), list(score)


def alfworld(args, envmod, policy, ens, D_by_group):
    plan = json.loads((ROOT / 'data/alfworld_valid_unseen_134.json').read_text())
    tasks = plan['splits'][args.split]
    i, n = map(int, args.shard.split('/'))
    key = args.group_key  # room_type (GUIDE_DEMOS.md) or task_type (older pool)
    tasks = [t for k, t in enumerate(tasks) if k % n == i and t[key] in ens]  # only boosted groups
    if args.limit:
        tasks = tasks[:args.limit]
    fac = envmod.AlfFactory(split='eval_out_of_distribution')
    think = policy.form == 'think'
    for rec in tasks:
        dest = args.out / args.arm / f"task_{rec['index']:04d}.json"
        if dest.exists():
            continue
        group = rec[key]
        feedbacks = ens[group]['feedbacks'] if args.arm != 'fewshot' else []
        demos = D_by_group[group] if args.eval_demos == 'all' else []
        seed = plan['seed'] + rec['index'] * 101 + 1
        random.seed(seed)
        env = fac.make(rec['gamefile'], step_limit=plan['max_steps'])
        started = time.time()
        try:
            init_obs, adm = env.reset()
            state = dict(init_obs=init_obs, steps=[], admissible=adm)
            steps = []
            while not env.done:
                cands = envmod.candidates(state)
                j, base_j, score = decide(policy, state, cands, demos, args.arm, feedbacks, cap=args.alpha_sum_cap)
                a = cands[j]
                extra = think_log(policy, state, demos, arm_sets(args.arm, feedbacks)) if think else {}
                obs, adm = env.step(a)
                steps.append(dict(action=a, observation=obs, n_cands=len(cands), chosen=j, base_choice=base_j,
                                  changed=base_j is not None and j != base_j, top_scores=sorted(score, reverse=True)[:3],
                                  **extra))
                state = dict(init_obs=init_obs, steps=state['steps'] + [(a, obs)], admissible=adm)
            won = env.won
        finally:
            env.close()
        atomic_json(dest, dict(version='ver1', env='alfworld', arm=args.arm, K=ens_K(ens), eval_demos=args.eval_demos,
                               index=rec['index'], gamefile=rec['gamefile'], group=group, task_type=rec['task_type'], seed=seed, goal=envmod.goal_of(init_obs),
                               n_feedbacks=sum(f['alpha'] > 0 for f in feedbacks), success=bool(won), steps=steps,
                               n_changed=sum(s['changed'] for s in steps), elapsed_seconds=round(time.time() - started, 1),
                               completed_utc=now(), **({'policy': 'think'} if think else {}), **variant(args, policy)))
        print(f"task {rec['index']} {group} arm={args.arm} success={won} steps={len(steps)} "
              f"changed={sum(s['changed'] for s in steps)}", flush=True)


def webarena(args, envmod, policy, ens, D_by_group):
    plan = json.loads((ROOT / 'data/webarena_lite_129.json').read_text())
    rows = [r for r in plan['splits']['lite'] if r['site'] == args.site]
    if args.limit:
        rows = rows[:args.limit]
    runner = envmod.Runner(args.port, args.site_set, out_dir=args.out)
    feedbacks = ens[args.site]['feedbacks'] if args.arm != 'fewshot' else []
    demos = D_by_group[args.site] if args.eval_demos == 'all' else []
    think = policy.form == 'think'
    sets = arm_sets(args.arm, feedbacks)
    for rec in rows:
        tid = rec['task_id']
        dest = args.out / args.arm / args.site / f'task_{tid:04d}.json'
        if dest.exists():
            continue
        seed = plan['seed'] + tid * 101 + 1
        random.seed(seed)
        counter, thoughts = {'t': 0}, []

        def act(state):
            counter['t'] += 1
            if think:  # the ReAct actor's memory: pi_theta's thoughts of the earlier steps (the same for every prompt)
                state = dict(state, thoughts=list(thoughts))
            cands, raw = policy.propose(state, demos, n=args.proposals, temperature=plan['eval_temperature'],
                                        seed=seed * 1000 + counter['t'])
            cands = policy.extend(state, cands, demos, sets)
            j, base_j, score = decide(policy, state, cands, demos, args.arm, feedbacks, cap=args.alpha_sum_cap)
            rec = dict(candidates=cands, chosen=j, base_choice=base_j, changed=base_j is not None and j != base_j,
                       scores=score, proposals_raw=raw)
            if think:
                from boost.think import thought_line
                rec.update(think_log(policy, state, demos, sets))
                thoughts.append(thought_line(rec['think']))
            return cands[j], rec

        started = time.time()
        res = runner.run('lite', tid, seed, act, max_steps=plan['max_steps'])
        for s in res['steps']:
            s['state'] = dict(url=s['state']['url'], title=s['state']['title'])  # keep the log small
        atomic_json(dest, dict(version='ver1', env='webarena', arm=args.arm, K=ens_K(ens), eval_demos=args.eval_demos,
                               task_id=tid, site=args.site, site_set=args.site_set, seed=seed,
                               n_feedbacks=sum(f['alpha'] > 0 for f in feedbacks), elapsed_seconds=round(time.time() - started, 1),
                               completed_utc=now(), **({'policy': 'think'} if think else {}), **variant(args, policy), **res))
        print(f"task {tid} {args.site} arm={args.arm} success={res['success']} steps={len(res['steps'])} stop={res['stop_reason']}", flush=True)


def variant(args, policy):
    """The non-default settings of the run, for the task file."""
    out = {}
    if policy.eps:
        out['smooth'] = policy.eps
    if args.alpha_sum_cap:
        out['alpha_sum_cap'] = args.alpha_sum_cap
    return out


def ens_K(ens):
    return next(iter(ens.values()))['K'] if ens else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--boost', type=Path, required=True, help='output folder of ver1/boost.py (one <group>.json per group)')
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--eval_demos', default='all', choices=('all', 'none'))
    p.add_argument('--split', default='valid_unseen_all', help='ALFWorld plan split')
    p.add_argument('--shard', default='0/1', help='ALFWorld: i/n, this process takes tasks with index %% n == i')
    p.add_argument('--site', choices=('shopping', 'shopping_admin', 'gitlab', 'reddit'), help='WebArena site (one stream per site)')
    p.add_argument('--site_set', default='a')
    p.add_argument('--proposals', type=int, default=5)
    p.add_argument('--policy', default='score', choices=('score', 'think'), help='the form of the boosting run (ver1/boost.py)')
    p.add_argument('--alpha_sum_cap', type=float, default=None, help='ens / ens1: scale the coefficients to a sum of at most this')
    p.add_argument('--limit', type=int, default=None, help='pilot: first N tasks')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    args.group_key = group_key(data)
    ens = {}
    for f in sorted(args.boost.glob('*.json')):
        r = json.loads(f.read_text())
        if r.get('version') == 'ver1' and 'group' in r:  # skip stage1 reports
            assert r['status'] == 'complete', f'{f} is not complete'
            assert r.get('policy', 'score') == args.policy, f'{f}: boosted with --policy {r.get("policy", "score")}'
            ens[r['group']] = r
    assert ens, f'no ensembles in {args.boost}'
    modes = {r.get('prompt_mode') for r in ens.values()}
    assert modes != {'none'} or args.eval_demos == 'none' or ens_K(ens) == 1, f'{args.boost} was boosted without demonstrations: --eval_demos none'
    assert 'none' in modes or args.eval_demos == 'all', f'{args.boost} was boosted with demonstrations in the prompt: --eval_demos all'
    eps = {float(r['params'].get('smooth', 0.0)) for r in ens.values()}
    assert len(eps) == 1, f'{args.boost}: the groups were boosted with different --smooth values {sorted(eps)}'
    D_by_group = {g: select_D(data['groups'][g], r['K']) for g, r in ens.items()}
    for g, r in ens.items():
        assert [d['id'] for d in D_by_group[g]] == r['demos'], f'{g}: the demonstrations differ from the boosting run'
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.env == 'webarena':  # the jitrl-release LLM helper (used by the judge) writes prompts.txt into the cwd
        os.chdir(args.out)
    stream = args.site if args.env == 'webarena' else args.shard.replace('/', 'of')
    policy = make_policy(args.policy, LLM.from_port(args.port, read_cache=not args.no_read_cache), envmod,
                         KV(args.out / f'cache_{args.arm}_{stream}.sqlite'), eps=eps.pop())
    (alfworld if args.env == 'alfworld' else webarena)(args, envmod, policy, ens, D_by_group)


if __name__ == '__main__':
    main()
