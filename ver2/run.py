"""ver2: one task, several trials, world-model boosting between trials (spec_ver2 3.10, 6.2).

Per task (feedback kept per task and reset when the task changes):
  trial k   act with pi_k (3.8; trial 1 = pi_theta), collect (s_t, a_t, s'_t)
  after k   TaskLearner.after_trial: forwards on the new transitions, re-fit the descriptions, up to T rounds
Arms (6.2): none (i) pi_theta, no learning | context (a) every feedback in one prompt | ens1 (b) ensemble, alpha = 1 |
ens (c) ensemble with the boosted alphas. The learner is the same in (a)-(c); only the acting rule differs.
The success flag is written to the trial file for evaluation only; no role ever reads it.

  ALFWorld (venvs/jitrl):    python ver2/run.py --env alfworld --arm ens --port 8000 --out runs/v2/alf --shard 0/4
  WebArena (venvs/webarena): python ver2/run.py --env webarena --arm ens --site reddit --port 8000 --out runs/v2/web
WebArena trials start on a freshly restored site (--restore every): otherwise a later trial of a database-changing task
could pass on the change an earlier trial made (as JitRL's --restore_each_trial).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ver2'))
from learner import TaskLearner  # noqa: E402
from boost.core import ensemble_log_policy, normalize  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import Policy, WorldModel  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402

ARMS = ('none', 'context', 'ens1', 'ens')


def act_scores(arm, learner, state, cands):
    """(scores over cands, log pi_theta over cands) for the arm."""
    if arm == 'none' or not learner.feedbacks:
        lp = learner.policy.log_probs(state, cands, (), [[]])[0]
        return lp, lp
    if arm == 'ens':
        return learner.policy_scores(state, cands)
    if arm == 'context':
        texts = [f['text'] for f in learner.feedbacks if f['kind'] == 'record' or f['alpha'] > 0]
        lps = learner.policy.log_probs(state, cands, (), [[], texts])
        return lps[1], lps[0]
    sets, _ = learner.teacher_sets()  # ens1
    lps = learner.policy.log_probs(state, cands, (), [[]] + sets)
    return ensemble_log_policy(lps[0], lps[1:], [1.0] * len(sets)), lps[0]


def choose(scores, decode, rng):
    if decode == 'argmax':
        return int(np.argmax(scores))
    p = np.exp(normalize(scores))
    return int(rng.choice(len(p), p=p / p.sum()))


def resume(task_dir, learner, trials):
    done = 0
    for k in range(1, trials + 1):
        if (task_dir / f'trial_{k:02d}.json').exists():
            done = k
    if done:
        last = json.loads((task_dir / f'trial_{done:02d}.json').read_text())
        if last.get('learner'):
            learner.load(last['learner'])
    return done


def make_learner(args, envmod, policy, wm, log):
    return TaskLearner(envmod, policy, wm, m=args.m, N=args.N, T=args.T, writer_temperature=args.writer_temperature,
                       refit=not args.no_refit, seed=args.seed, workers=args.workers, min_token_loss=args.min_token_loss,
                       kinds=args.kinds, no_check=args.no_check, log=log)


def finish_trial(args, learner, task_dir, trial, transitions, payload, log):
    trial_log = None
    if args.arm != 'none' and trial < args.trials:  # the last trial's feedback is never used
        trial_log = learner.after_trial(trial, transitions)
    atomic_json(task_dir / f'trial_{trial:02d}.json', dict(
        payload, trial=trial, arm=args.arm, trial_log=trial_log,
        learner=learner.to_dict() if args.arm != 'none' else None,
        llm_stats=dict(learner.policy.llm.stats), completed_utc=now()))


def alfworld(args, envmod, policy, wm, log):
    plan = json.loads((ROOT / 'data/alfworld_valid_unseen_134.json').read_text())
    tasks = plan['splits'][args.split]
    i, n = map(int, args.shard.split('/'))
    tasks = [t for k, t in enumerate(tasks) if k % n == i and (not args.groups or t['task_type'] in args.groups)]
    if args.limit:
        tasks = tasks[:args.limit]
    fac = envmod.AlfFactory(split='eval_out_of_distribution')
    for rec in tasks:
        task_dir = args.out / args.arm / f"task_{rec['index']:04d}"
        learner = make_learner(args, envmod, policy, wm, log)
        done = resume(task_dir, learner, args.trials)
        for trial in range(done + 1, args.trials + 1):
            seed = plan['seed'] + rec['index'] * 101 + trial
            rng = np.random.default_rng(seed)
            random.seed(seed)
            env = fac.make(rec['gamefile'], step_limit=plan['max_steps'])
            started = time.time()
            try:
                init_obs, adm = env.reset()
                state = dict(init_obs=init_obs, steps=[], admissible=adm)
                steps, transitions = [], []
                while not env.done:
                    cands = envmod.candidates(state)
                    scores, lp = act_scores(args.arm, learner, state, cands)
                    j, base_j = choose(scores, args.decode, rng), int(np.argmax(lp))
                    a = cands[j]
                    obs, adm = env.step(a)
                    transitions.append((state, a, envmod.wm_target(obs)))
                    steps.append(dict(action=a, observation=obs, n_cands=len(cands), chosen=j, base_choice=base_j, changed=j != base_j))
                    state = dict(init_obs=init_obs, steps=state['steps'] + [(a, obs)], admissible=adm)
                won = env.won
            finally:
                env.close()
            log(f"task {rec['index']} trial {trial} arm={args.arm} success={won} steps={len(steps)} "
                f"changed={sum(s['changed'] for s in steps)} feedbacks={len(learner.feedbacks)} {time.time() - started:.0f}s")
            finish_trial(args, learner, task_dir, trial, transitions, dict(
                version='ver2', env='alfworld', index=rec['index'], gamefile=rec['gamefile'], task_type=rec['task_type'],
                seed=seed, decode=args.decode, success=bool(won), steps=steps,
                feedbacks_used=[dict(id=f['id'], kind=f['kind'], alpha=f['alpha']) for f in learner.feedbacks],
                n_changed=sum(s['changed'] for s in steps), act_seconds=round(time.time() - started, 1)), log)


def webarena(args, envmod, policy, wm, log):
    plan = json.loads((ROOT / 'data/webarena_lite_129.json').read_text())
    rows = [r for r in plan['splits']['lite'] if r['site'] == args.site]
    i, n = map(int, args.shard.split('/'))
    rows = [r for k, r in enumerate(rows) if k % n == i]
    if args.task_ids:
        rows = [r for r in rows if r['task_id'] in args.task_ids]
    if args.limit:
        rows = rows[:args.limit]
    runner = envmod.Runner(args.port, args.site_set, out_dir=args.out)
    for rec in rows:
        tid = rec['task_id']
        task_dir = args.out / args.arm / args.site / f'task_{tid:04d}'
        learner = make_learner(args, envmod, policy, wm, log)
        done = resume(task_dir, learner, args.trials)
        for trial in range(done + 1, args.trials + 1):
            seed = plan['seed'] + tid * 101 + trial
            rng = np.random.default_rng(seed)
            random.seed(seed)
            ctr = {'t': 0}

            def act(state):
                ctr['t'] += 1
                cands, raw = envmod.propose(policy.llm, state, (), n=args.proposals, temperature=plan['eval_temperature'],
                                            seed=seed * 1000 + ctr['t'])
                scores, lp = act_scores(args.arm, learner, state, cands)
                j, base_j = choose(scores, args.decode, rng), int(np.argmax(lp))
                return cands[j], dict(candidates=cands, chosen=j, base_choice=base_j, changed=j != base_j, scores=list(scores))

            restored = None
            if args.restore == 'every' or (args.restore == 'state' and 'program_html' in rec['eval_types']):
                restored = envmod.restore_site(args.site, args.site_set, log=log)
            started = time.time()
            res = runner.run('lite', tid, seed, act, max_steps=plan['max_steps'])
            transitions = [(s['state'], s['action'], s['next_text']) for s in res['steps']]
            log(f"task {tid} trial {trial} arm={args.arm} success={res['success']} steps={len(res['steps'])} "
                f"stop={res['stop_reason']} feedbacks={len(learner.feedbacks)} {time.time() - started:.0f}s")
            steps = [dict({k: v for k, v in s.items() if k != 'state'}, url=s['state']['url']) for s in res['steps']]
            finish_trial(args, learner, task_dir, trial, transitions, dict(
                version='ver2', env='webarena', task_id=tid, site=args.site, site_set=args.site_set, seed=seed,
                restored_before=restored is not None, restore_seconds=restored,
                decode=args.decode, success=res['success'], verdict=res['verdict'], stop_reason=res['stop_reason'],
                final_message=res['final_message'], goal=res['goal'], steps=steps,
                feedbacks_used=[dict(id=f['id'], kind=f['kind'], alpha=f['alpha']) for f in learner.feedbacks],
                n_changed=sum(s.get('changed', False) for s in steps), act_seconds=round(time.time() - started, 1)), log)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--arm', required=True, choices=ARMS)
    p.add_argument('--trials', type=int, default=5)
    p.add_argument('--m', type=int, default=3)
    p.add_argument('--N', type=int, default=5)
    p.add_argument('--T', type=int, default=5)
    p.add_argument('--topk', type=int, default=20, help='world-model class set: top-k of pi_theta (<= server --max-logprobs)')
    p.add_argument('--writer_temperature', type=float, default=1.0)
    p.add_argument('--min_token_loss', type=float, default=0.0, help='skip a round when the largest loss per token is below this')
    p.add_argument('--no_refit', action='store_true', help='ablation 6.3: keep the first alpha of each description')
    p.add_argument('--kinds', default='both', choices=('both', 'descriptions', 'records'), help='ablation 6.3')
    p.add_argument('--no_check', action='store_true', help='ablation 6.3: adopt every candidate (alpha still line-searched)')
    p.add_argument('--decode', default='argmax', choices=('argmax', 'sample'))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split', default='valid_unseen_all')
    p.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th task (ALFWorld and WebArena)')
    p.add_argument('--groups', default=None, help='ALFWorld: comma-separated task types (default: all)')
    p.add_argument('--task_ids', default=None, help='WebArena: comma-separated Lite task ids (default: all of the site)')
    p.add_argument('--site', choices=('shopping', 'shopping_admin', 'gitlab', 'reddit'))
    p.add_argument('--site_set', default='a')
    p.add_argument('--proposals', type=int, default=5)
    p.add_argument('--restore', default='every', choices=('every', 'state', 'none'),
                   help='WebArena: restore the site before every trial (no carry-over between trials or tasks) / before '
                        'the trials of database-changing tasks only / never')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    envmod = load_env(args.env)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.env == 'webarena':  # the jitrl-release LLM helper (used by the judge) writes prompts.txt into the cwd
        os.chdir(args.out)
    args.groups = sorted(args.groups.split(',')) if args.groups else None
    args.task_ids = [int(t) for t in args.task_ids.split(',')] if args.task_ids else None
    shard = args.shard.replace('/', 'of')
    stream = (args.site if args.shard == '0/1' else f'{args.site}_{shard}') if args.env == 'webarena' else shard
    kv = KV(args.out / f'cache_{args.arm}_{stream}.sqlite')
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    policy, wm = Policy(llm, envmod, kv), WorldModel(llm, envmod, kv, topk=args.topk)
    atomic_json(args.out / f'config_{args.arm}_{stream}.json', dict(vars(args), out=str(args.out), started_utc=now()))

    def log(msg):
        print(msg, flush=True)
        with open(args.out / f'log_{args.arm}_{stream}.txt', 'a') as f:
            f.write(f'{now()} {msg}\n')

    (alfworld if args.env == 'alfworld' else webarena)(args, envmod, policy, wm, log)


if __name__ == '__main__':
    main()
