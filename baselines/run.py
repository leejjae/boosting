"""One baseline stream: one method on one group (ALFWorld task type / WebArena site), each test task solved once, in plan
order, with the method's memory carried from task to task (baselines/methods.py, baselines/jitrl.py).

Same as ver1/evaluate.py: task plans, seeds (plan seed + index * 101 + 1), step budget, the demonstrations D (first K of
the group's pool; --eval_demos none drops them), the environment wrappers and the hidden evaluator. One JSON per task:
<out>/<method>/<group>/task_XXXX.json, with the method state after the task, so a restarted stream resumes after the
last finished task (a WebArena stream must restart on a freshly restored site, as scripts/run_v1_4s.sh does).

Warm start (spec_ver1 6.3): before the first test task, every method but ReAct fills its memory from D (methods.py,
jitrl.py); the log and the state after it are <out>/<method>/<group>/warm_start.json, reused if the stream restarts
before its first task finishes. --no_warm_start: memory starts empty (D only in the prompt, as ReAct).

--policy think (JitRL only): p is ver1's ReAct-form pi_theta (boost/think.py): one thought (T = 0), then the exact
probability of every action of the class set after it; on WebArena the class set is pi_theta's own action after the
thought + the distinct valid actions among --proposals samples of that position, and the state holds the thoughts
of the earlier steps. The other baselines act through the ReAct actor already (baselines/actors.py).

  ALFWorld (venvs/jitrl):   BOOST_MODEL=qwen3-8b python -m baselines.run --env alfworld --method ace \\
                               --group kitchen --demos data/alfworld_room_demos.json --port 8004 --out runs/v1_4s/alf_base_K3
  WebArena (venvs/webarena): python -m baselines.run --env webarena --method jitrl --group reddit --site_set a \\
                               --demos data/webarena_demos.json --port 8000 --out runs/v1_4s/web_base_K3
"""
import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / 'ver1'))  # after ROOT: ver1/boost.py must not shadow the boost package

from v1common import group_key, load_demos, select_D  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402
from baselines.actors import AlfReAct, AlfScore, WebReAct  # noqa: E402
from baselines.common import Embedder, alf_transcript, prompts, web_transcript  # noqa: E402
from baselines.jitrl import AlfAdapter, JitRL, WebAdapter  # noqa: E402
from baselines.methods import METHODS  # noqa: E402
from boost.think import thought_line  # noqa: E402

ALL_METHODS = tuple(METHODS) + ('jitrl',)


def task_list(env, group, split, key='task_type'):
    if env == 'alfworld':  # key: room_type (GUIDE_DEMOS.md) or task_type (older pool)
        plan = json.loads((ROOT / 'data/alfworld_valid_unseen_134.json').read_text())
        rows = [t for t in plan['splits'][split] if t[key] == group]
        return plan, rows, (lambda r: r['index'])
    plan = json.loads((ROOT / 'data/webarena_lite_129.json').read_text())
    return plan, [r for r in plan['splits']['lite'] if r['site'] == group], (lambda r: r['task_id'])


def resume(paths):
    """Number of finished tasks (a prefix) and the state of the last one."""
    done = [p.exists() for p in paths]
    n = sum(done)
    assert done == [True] * n + [False] * (len(done) - n), 'finished tasks are not a prefix of the plan order'
    return n, (json.loads(paths[n - 1].read_text())['method_state_after'] if n else None)


def small(rec):
    """The step record kept in the task file (no prompts, no trees)."""
    out = {k: v for k, v in (rec or {}).items() if k != 'options'}
    if rec and 'options' in rec:  # JitRL: the 8 best-scored options
        out['options'] = sorted(rec['options'], key=lambda o: -o['score'])[:8]
    return out


def demo_episodes(env, D):
    """D as the episodes the methods learn from: dict(goal, transcript, steps), steps shaped as a test episode's."""
    out = []
    for d in D:
        if env == 'alfworld':
            steps = [dict(action=s['action'], observation=s['next_obs']) for s in d['steps']]
            out.append(dict(goal=d['goal'], steps=steps, transcript=alf_transcript(d['init_obs'], steps)))
        else:
            steps = [dict(s, index=i) for i, s in enumerate(d['steps'])]
            m = re.match(r"^send_msg_to_user\((['\"])(.*)\1\)$", (steps[-1]['action'] if steps else '').strip(), re.S)
            out.append(dict(goal=d['goal'], steps=steps, transcript=web_transcript(d['goal'], steps, m.group(2) if m else '')))
    return out


def warm_jitrl(jit, env, D):
    """Replay each demonstration through JitRL's keys (location, normalized action, history) and store it."""
    logs = []
    for i, d in enumerate(D):
        jit.start_episode(i)
        if env == 'alfworld':
            jit.A.start(d['init_obs'], d['task_type'])
            init_obs, prev_obs, done = d['init_obs'], d['init_obs'], []
            for j, s in enumerate(d['steps']):
                state = dict(init_obs=init_obs, steps=list(done), admissible=s['admissible'])
                jit.record(state, s['action'], state_text=prev_obs, next_text=s['next_obs'], phase=jit.A.tracker.phase)
                nxt = d['steps'][j + 1]['admissible'] if j + 1 < len(d['steps']) else []
                jit.A.observe(s['action'], s['next_obs'], nxt)
                done.append((s['action'], s['next_obs']))
                prev_obs = s['next_obs']
        else:
            jit.A.start(d['goal'])
            for s in d['steps']:
                jit.record(s['state'], s['action'], state_text=web_state_text(s['state']), next_text=s.get('next_text', ''))
        logs.append(dict(demo=d['id'], steps=len(d['steps']), **jit.end_episode(d['goal'])))
    return logs


def rollout_episodes(path, group):
    """The shared rollouts of a group (ver1/rl_room.py export: data/alf_rollouts_pibar.json) as learning episodes:
    dict(id, goal, init_obs, task_type, success, transcript, steps), steps shaped as a test episode's (action,
    observation, think) plus the admissible commands and next_obs (warm_jitrl). success is the environment's reward."""
    out = []
    for ins in json.loads(Path(path).read_text())['groups'][group]:
        for k, run in enumerate(ins['runs']):
            steps = [dict(action=s['action'], observation=s['observation'], next_obs=s['observation'], think=s.get('think', ''),
                          admissible=s['admissible']) for s in run['steps']]
            out.append(dict(id=f"{ins['id']}#r{k + 1}", goal=ins['goal'], init_obs=ins['init_obs'], task_type=ins['task_type'],
                            success=bool(run['success']), steps=steps, transcript=alf_transcript(ins['init_obs'], steps)))
    return out


def warm_start(args, D, method, jit):
    """Fill the memory from D (or from the shared rollouts, --warm_rollouts) once per stream (reused from
    warm_start.json after a restart)."""
    path = args.dir / 'warm_start.json'
    obj = jit or method
    if path.exists():
        obj.load(json.loads(path.read_text())['state_after'])
        return
    started = time.time()
    if args.warm_rollouts:
        assert args.env == 'alfworld', '--warm_rollouts: ALFWorld only'
        D = rollout_episodes(args.warm_rollouts, args.group)
        logs = warm_jitrl(jit, args.env, D) if jit else method.warm_rollouts(D)
    else:
        logs = warm_jitrl(jit, args.env, D) if jit else method.warm_start(demo_episodes(args.env, D))
    atomic_json(path, dict(method=args.method, group=args.group, demos=[d['id'] for d in D], log=logs,
                           warm_rollouts=str(args.warm_rollouts) if args.warm_rollouts else None,
                           state_after=obj.state(), elapsed_seconds=round(time.time() - started, 1), completed_utc=now()))
    print(f'warm start from {len(D)} demonstrations: {len(logs)} updates, {time.time() - started:.0f}s', flush=True)


TRAIN_ROOMS = ('kitchen', 'living_room', 'bedroom', 'bathroom')


def alf_actor(args, envmod, llm, D, plan):
    if getattr(args, 'actor', 'think') == 'score':
        return AlfScore(envmod, llm, D)
    return AlfReAct(envmod, llm, D, plan['eval_temperature'])


def alf_episode(envmod, fac, gamefile, seed, max_steps, task_type, D, actor, method, jit, policy):
    """One ALFWorld episode of the method's agent; the memory is only read. dict(init_obs, goal, steps, admissible, won,
    guide, guide_log): steps as a task file keeps them, admissible[t] = the commands step t chose from. JitRL: the
    episode's records stay in jit.records (jit.end_episode judges and stores them)."""
    adapter = jit.A if jit else None
    think = policy is not None and policy.form == 'think'
    random.seed(seed)
    np.random.seed(seed)
    env = fac.make(gamefile, step_limit=max_steps)
    try:
        init_obs, adm = env.reset()
        goal = envmod.goal_of(init_obs)
        state = dict(init_obs=init_obs, steps=[], admissible=adm)
        guide, guide_log = ('', {}) if jit else method.guide(goal)
        if jit:
            adapter.start(init_obs, task_type)
            jit.start_episode(seed)
        steps, adms, prev_obs, t = [], [], init_obs, 0
        while not env.done:
            t += 1
            if jit:
                cands = envmod.candidates(state)
                lp = policy.log_probs(state, cands, D)[0]
                action, info = jit.decide(state, cands, list(lp))
                if think:
                    info['think'] = policy.thought(state, D, [])['think']
                jit.record(state, action, state_text=prev_obs, next_text=None, phase=adapter.tracker.phase)
            else:
                action, info = actor.act(state, guide, seed * 1000 + t)
            adms.append(list(state['admissible']))
            obs, adm = env.step(action)
            if jit:
                jit.records[-1]['next_text'] = obs
                adapter.observe(action, obs, adm)
            steps.append(dict(action=action, observation=obs, **small(info)))
            state = dict(init_obs=init_obs, steps=state['steps'] + [(action, obs)], admissible=adm)
            prev_obs = obs
        won = bool(env.won)  # evaluation only; never shown to any role at test time
    finally:
        env.close()
    return dict(init_obs=init_obs, goal=goal, steps=steps, admissible=adms, won=won, guide=guide, guide_log=guide_log)


def train_batches(args, envmod, llm, D, plan, method, jit, policy):
    """The rl3 schedule (--train_rollouts FILE --train_rounds N): batch 1 = the shared batch of the base actor (FILE);
    batches 2 .. N = this method's own agent on the group's instructions of FILE, --train_attempts attempts each, the
    memory fixed during a batch; after each of the N batches the memory learns from that batch's episodes as it does from
    shared rollouts (Method.warm_rollouts with the environment's outcome, warm_jitrl). Batch N + 1 is rolled out and only
    counted. One file train_r<b>.json per batch (a restart continues after the last one)."""
    obj = jit or method
    instrs = json.loads(args.train_rollouts.read_text())['groups'][args.group]
    fac = actor = None
    for b in range(1, args.train_rounds + 2):
        path = args.dir / f'train_r{b}.json'
        if path.exists():
            obj.load(json.loads(path.read_text())['state_after'])
            continue
        started = time.time()
        if b == 1:
            eps = rollout_episodes(args.train_rollouts, args.group)
        else:
            fac = fac or envmod.AlfFactory(split='eval_out_of_distribution')  # make() pins the game file, whatever the split
            actor = actor or (alf_actor(args, envmod, llm, D, plan) if jit is None else None)
            eps = []
            for g, ins in enumerate(instrs):
                for i in range(args.train_attempts):
                    seed = 7_000_000 + 100_000 * b + 10_000 * TRAIN_ROOMS.index(args.group) + 100 * g + i  # ver1/rl3.py roll_seed
                    e = alf_episode(envmod, fac, ins['gamefile'], seed, plan['max_steps'], ins['task_type'], D, actor, method,
                                    jit, policy)
                    steps = [dict(action=s['action'], observation=s['observation'], next_obs=s['observation'],
                                  think=s.get('think', ''), admissible=a) for s, a in zip(e['steps'], e['admissible'])]
                    eps.append(dict(id=f"{ins['id']}#b{b}r{i + 1}", goal=ins['goal'], init_obs=e['init_obs'],
                                    task_type=ins['task_type'], success=e['won'], steps=steps,
                                    transcript=alf_transcript(e['init_obs'], steps)))
                    print(f"train batch {b} {ins['id']} attempt {i}: success={e['won']} steps={len(steps)}", flush=True)
        rolled = time.time() - started
        learn = b <= args.train_rounds and args.method != 'react'
        logs = (warm_jitrl(jit, args.env, eps) if jit else method.warm_rollouts(eps)) if learn else []
        succ = {ins['id']: sum(e['success'] for e in eps if e['id'].startswith(ins['id'] + '#')) for ins in instrs}
        atomic_json(path, dict(method=args.method, group=args.group, batch=b, learned=learn, successes=succ,
                               episodes=[dict(id=e['id'], success=e['success'], steps=len(e['steps'])) for e in eps],
                               log=logs, state_after=obj.state(), roll_seconds=round(rolled, 1),
                               elapsed_seconds=round(time.time() - started, 1), completed_utc=now()))
        print(f'train batch {b}: successes {succ}, learned={learn}, {time.time() - started:.0f}s', flush=True)


def run_alfworld(args, envmod, llm, D, plan, rows, key, method, jit, policy):
    fac = envmod.AlfFactory(split='eval_out_of_distribution')
    actor = alf_actor(args, envmod, llm, D, plan) if jit is None else None
    think = policy is not None and policy.form == 'think'
    for rec in rows:
        dest = args.dir / f'task_{key(rec):04d}.json'
        if dest.exists():
            continue
        seed = plan['seed'] + rec['index'] * 101 + 1
        started = time.time()
        e = alf_episode(envmod, fac, rec['gamefile'], seed, plan['max_steps'], rec['task_type'], D, actor, method, jit, policy)
        goal, steps, won, guide = e['goal'], e['steps'], e['won'], e['guide']
        transcript = alf_transcript(e['init_obs'], steps)
        method_log = jit.end_episode(goal) if jit else method.after_task(goal, transcript, steps)
        state_after = (jit or method).state()
        atomic_json(dest, dict(version='ver1-baseline', env='alfworld', method=args.method, K=args.K,
                               eval_demos=args.eval_demos, demos=[d['id'] for d in D], group=args.group,
                               index=rec['index'], gamefile=rec['gamefile'], task_type=rec['task_type'], room_type=rec.get('room_type'), seed=seed,
                               goal=goal, success=bool(won), steps=steps, guide_used=guide, guide_log=e['guide_log'],
                               method_log=method_log, method_state_after=state_after, model=llm.model,
                               elapsed_seconds=round(time.time() - started, 1), completed_utc=now(),
                               **({'policy': 'think'} if think else {}),
                               **({'actor': 'score'} if getattr(args, 'actor', 'think') == 'score' else {})))
        print(f"task {rec['index']} {rec['task_type']} method={args.method} success={won} steps={len(steps)} "
              f"guide_chars={len(guide)}", flush=True)


def web_state_text(state):
    return f"URL: {state['url']}\nTITLE: {state['title']}\n{state['axtree'][:1300]}"[:1500]


def run_webarena(args, envmod, llm, D, plan, rows, key, method, jit, policy):
    runner = envmod.Runner(args.port, args.site_set, out_dir=args.dir)
    actor = WebReAct(envmod, llm, D, plan['eval_temperature']) if jit is None else None
    think = policy is not None and policy.form == 'think'
    for rec in rows:
        tid = key(rec)
        dest = args.dir / f'task_{tid:04d}.json'
        if dest.exists():
            continue
        seed = plan['seed'] + tid * 101 + 1
        random.seed(seed)
        np.random.seed(seed)
        goal_box, counter, thoughts = {}, {'t': 0}, []
        guide, guide_log = '', {}
        if jit:
            jit.start_episode(seed)
        else:
            actor.start()

        def act(state):
            nonlocal guide, guide_log
            counter['t'] += 1
            if counter['t'] == 1:  # the goal is known only once the episode has started
                goal_box['goal'] = state['goal']
                if jit:
                    jit.A.start(state['goal'])
                else:
                    guide, guide_log = method.guide(state['goal'])
            if jit:
                if think:  # the ReAct actor's memory: the thoughts of the earlier steps
                    state = dict(state, thoughts=list(thoughts))
                cands, raw = policy.propose(state, D, n=args.proposals, temperature=plan['eval_temperature'],
                                            seed=seed * 1000 + counter['t'])
                lp = policy.log_probs(state, cands, D)[0]
                action, info = jit.decide(state, cands, list(lp))
                jit.record(state, action, state_text=web_state_text(state), next_text=None)
                info['proposals_raw'] = raw
                if think:
                    info['think'] = policy.thought(state, D, [])['think']
                    thoughts.append(thought_line(info['think']))
                return action, small(info)
            return actor.act(state, guide, seed * 1000 + counter['t'])

        started = time.time()
        res = runner.run('lite', tid, seed, act, max_steps=plan['max_steps'])
        goal = res['goal']
        if jit:
            for r, s in zip(jit.records, res['steps']):
                r['next_text'] = s['next_text']
        transcript = web_transcript(goal, res['steps'], res['final_message'])
        method_log = jit.end_episode(goal) if jit else method.after_task(goal, transcript, res['steps'])
        for s in res['steps']:
            s['state'] = dict(url=s['state']['url'], title=s['state']['title'])  # keep the log small
        atomic_json(dest, dict(version='ver1-baseline', env='webarena', method=args.method, K=args.K,
                               eval_demos=args.eval_demos, demos=[d['id'] for d in D], group=args.group,
                               task_id=tid, site=args.group, site_set=args.site_set, seed=seed, guide_used=guide,
                               guide_log=guide_log, method_log=method_log, method_state_after=(jit or method).state(),
                               model=llm.model, elapsed_seconds=round(time.time() - started, 1), completed_utc=now(),
                               **({'policy': 'think'} if think else {}), **res))
        print(f"task {tid} {args.group} method={args.method} success={res['success']} steps={len(res['steps'])} "
              f"stop={res['stop_reason']} guide_chars={len(guide)}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--method', required=True, choices=ALL_METHODS)
    p.add_argument('--group', required=True, help='ALFWorld task type or WebArena site')
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--eval_demos', default='all', choices=('all', 'none'))
    p.add_argument('--no_warm_start', action='store_true', help='memory starts empty (D only in the prompt)')
    p.add_argument('--warm_rollouts', type=Path, default=None,
                   help='ALFWorld: warm start from the shared rollouts of the group (data/alf_rollouts_pibar.json) instead of D')
    p.add_argument('--train_rollouts', type=Path, default=None,
                   help='ALFWorld rl3: the shared batch of the base actor (data/alf_rollouts_score_v1.json); with --train_rounds')
    p.add_argument('--train_rounds', type=int, default=0,
                   help='rl3: batches the memory learns from (the first is --train_rollouts, the others are the own agent\'s)')
    p.add_argument('--train_attempts', type=int, default=8)
    p.add_argument('--actor', default='think', choices=('think', 'score'),
                   help='ALFWorld actor of the non-JitRL methods: think = ReAct form, score = thought-free (actors.AlfScore)')
    p.add_argument('--split', default='valid_unseen_all', help='ALFWorld plan split')
    p.add_argument('--site_set', default='a')
    p.add_argument('--proposals', type=int, default=5, help='WebArena JitRL: class set = distinct valid proposals of n samples')
    p.add_argument('--policy', default='score', choices=('score', 'think'),
                   help="JitRL: the form of p. score = the action right after the prompt; think = ReAct form (boost/think.py)")
    p.add_argument('--limit', type=int, default=None, help='pilot: first N tasks of the group')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--embed_url', default=os.environ.get('EMBED_URL', 'http://localhost:8010'),
                   help='reasoningbank: baselines/embed_server.py (CPU)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    D = select_D(data['groups'][args.group], args.K)
    demos = D if args.eval_demos == 'all' else []
    plan, rows, key = task_list(args.env, args.group, args.split, group_key(data))
    assert rows, f'no tasks of group {args.group}'
    rows = rows[:args.limit] if args.limit else rows
    args.dir = (args.out / args.method / args.group).resolve()
    args.dir.mkdir(parents=True, exist_ok=True)
    if args.env == 'webarena':  # the jitrl-release LLM helper (used by the evaluator's judge) writes prompts.txt into the cwd
        os.chdir(args.dir)
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    P = prompts(args.env)
    n_done, state = resume([args.dir / f'task_{key(r):04d}.json' for r in rows])
    method = jit = policy = None
    if args.method == 'jitrl':
        adapter = AlfAdapter(P) if args.env == 'alfworld' else WebAdapter(P, envmod, args.group)
        jit = JitRL(adapter, llm)
        policy = make_policy(args.policy, llm, envmod, KV(args.dir / 'cache.sqlite'))
        if state:
            jit.load(state)
    else:
        embedder = Embedder(args.embed_url, KV(args.dir / 'embed_cache.sqlite')) if args.method == 'reasoningbank' else None
        method = METHODS[args.method](args.env, llm, P, embedder)
        if state:
            method.load(state)
    if not state and args.train_rounds:
        assert args.env == 'alfworld' and args.train_rollouts, '--train_rounds: ALFWorld with --train_rollouts'
        train_batches(args, envmod, llm, demos, plan, method, jit, policy)
    elif not state and not args.no_warm_start and args.method != 'react':
        warm_start(args, D, method, jit)
    print(f'{args.env} {args.method} {args.group}: {len(rows)} tasks, {n_done} done, K={args.K} '
          f'eval_demos={args.eval_demos} warm_start={not args.no_warm_start and args.method != "react"} model={llm.model} port={args.port}', flush=True)
    (run_alfworld if args.env == 'alfworld' else run_webarena)(args, envmod, llm, demos, plan, rows, key, method, jit, policy)


if __name__ == '__main__':
    main()
