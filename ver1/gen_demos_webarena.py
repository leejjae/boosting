"""WebArena demonstrations for ver1 (spec_ver1 7 'WebArena의 demonstration 출처'): successful trajectories on the
single-site tasks of the 812-task WebArena set that are NOT in WebArena-Lite, judged by the hidden task evaluator.

The demonstrator is pi_theta itself (no demonstrations, no feedback): per step it proposes --proposals actions
(T = 0.7) and executes the argmax of log pi_theta over them; the proposals are stored as the step's class set.
A task is attempted up to --tries times (different seeds) until one attempt succeeds. Only the success verdict of the
official evaluator decides what is kept; nothing of it is shown to the agent.

Every attempt starts on a freshly restored site (--restore every, the default): an attempt that changed the database
(e.g. added a product to the wishlist) would otherwise let a later attempt of the same kind pass in one step without
doing anything. --restore state restores only before database-changing (program_html) tasks; the replaced container is
dropped (no backup is kept). Restoring needs host/host_restore_connection.json (see third_party/jitrl).

  1) collect (one stream per site and container set; resumable; --shard i/n splits a site over n container sets):
     /workspace/venvs/webarena/bin/python ver1/gen_demos_webarena.py collect --site reddit --site_set b --port 8000 --work runs/web_demos
  2) assemble the pool file (successes in a seeded order per site; scripts/collect_web_demos.sh does 1 and 2):
     /workspace/venvs/webarena/bin/python ver1/gen_demos_webarena.py assemble --work runs/web_demos --out data/webarena_demos.json
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.envs import webarena as W  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import Policy  # noqa: E402
from boost.store import atomic_json, now  # noqa: E402


def collect(args):
    runner = W.Runner(args.port, args.site_set, out_dir=args.work)
    policy = Policy(LLM.from_port(args.port, read_cache=not args.no_read_cache), W)
    tids = W.nonlite_task_ids(args.site, exclude_lite_templates=args.exclude_lite_templates)
    random.Random(f'{args.seed}:{args.site}').shuffle(tids)
    raw = W.configs('full')
    if args.skip_state_change:
        tids = [t for t in tids if 'program_html' not in raw[t]['eval']['eval_types']]
    if args.limit:
        tids = tids[:args.limit]
    i, n = map(int, args.shard.split('/'))
    tids = [t for j, t in enumerate(tids) if j % n == i]

    def n_ok():  # counted on disk, so shards of one site sharing --work stop together at --max_success
        return len(list((args.work / args.site).glob('*_ok.json')))
    for tid in tids:
        if args.max_success and n_ok() >= args.max_success:
            break
        for k in range(1, args.tries + 1):
            done = list((args.work / args.site).glob(f'task_{tid:04d}_try{k}_*.json'))
            if done:
                if done[0].name.endswith('_ok.json'):
                    break
                continue
            state_change = 'program_html' in raw[tid]['eval']['eval_types']
            restored = None
            if args.restore == 'every' or (args.restore == 'state' and state_change):
                restored = W.restore_site(args.site, args.site_set, log=lambda m: print(m, flush=True))
            seed = args.seed + tid * 101 + k
            random.seed(seed)
            ctr = {'t': 0}

            def act(state):
                ctr['t'] += 1
                cands, outs = W.propose(policy.llm, state, (), n=args.proposals, temperature=0.7, seed=seed * 1000 + ctr['t'])
                lp = policy.log_probs(state, cands, (), [[]])[0]
                j = max(range(len(cands)), key=lambda i: lp[i])
                return cands[j], dict(candidates=cands, log_p=list(lp), chosen=j)

            t0 = time.time()
            try:
                res = runner.run('full', tid, seed, act, max_steps=args.max_steps)
            except Exception as e:  # noqa: BLE001 - a broken task must not stop the stream
                print(f'[error] task {tid} try {k}: {type(e).__name__}: {e}', flush=True)
                atomic_json(args.work / args.site / f'task_{tid:04d}_try{k}_error.json', dict(task_id=tid, error=repr(e)))
                continue
            tag = 'ok' if res['success'] else 'fail'
            atomic_json(args.work / args.site / f'task_{tid:04d}_try{k}_{tag}.json',
                        dict(task_id=tid, site=args.site, try_=k, seed=seed, intent_template_id=raw[tid]['intent_template_id'],
                             eval_types=raw[tid]['eval']['eval_types'], restored_before=restored is not None,
                             restore_seconds=restored, elapsed_seconds=round(time.time() - t0, 1),
                             completed_utc=now(), **res))
            print(f'task {tid} try {k}: success={res["success"]} steps={len(res["steps"])} stop={res["stop_reason"]}', flush=True)
            if res['success']:
                break


def assemble(args):
    groups = {}
    for site in W.SITES:
        files = sorted((args.work / site).glob('*_ok.json')) if (args.work / site).exists() else []
        demos = []
        for f in files:
            r = json.loads(f.read_text())
            steps = [dict(state=s['state'], action=s['action'], candidates=s.get('candidates', []), next_text=s['next_text'],
                          next_url=s['next_url']) for s in r['steps']]
            demos.append(dict(id=f"{site}:{r['task_id']}", task_id=r['task_id'], site=site, goal=r['goal'],
                              intent_template_id=r['intent_template_id'], eval_types=r['eval_types'], steps=steps,
                              n_steps=len(steps)))
        random.Random(f'{args.seed}:{site}:pool').shuffle(demos)
        groups[site] = demos
        print(site, len(demos))
    atomic_json(args.out, dict(env='webarena', source='non-Lite single-site WebArena tasks, successful pi_theta trajectories',
                               seed=args.seed, created_utc=now(), groups=groups))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('collect')
    c.add_argument('--site', required=True, choices=W.SITES)
    c.add_argument('--site_set', default='b')
    c.add_argument('--port', type=int, default=8000)
    c.add_argument('--work', type=Path, required=True)
    c.add_argument('--seed', type=int, default=42)
    c.add_argument('--tries', type=int, default=2)
    c.add_argument('--proposals', type=int, default=5)
    c.add_argument('--max_steps', type=int, default=30)
    c.add_argument('--max_success', type=int, default=25, help='stop the site once this many demonstrations exist')
    c.add_argument('--limit', type=int, default=None)
    c.add_argument('--shard', default='0/1', help='i/n: this process takes every n-th task (one shard per container set, same --work)')
    c.add_argument('--exclude_lite_templates', action='store_true', help='skip tasks whose intent template is in Lite')
    c.add_argument('--skip_state_change', action='store_true', help='skip program_html (database-changing) tasks')
    c.add_argument('--restore', default='every', choices=('every', 'state', 'none'),
                   help='restore the site before every attempt / before database-changing tasks only / never')
    c.add_argument('--no_read_cache', action='store_true')
    a = sub.add_parser('assemble')
    a.add_argument('--work', type=Path, required=True)
    a.add_argument('--out', type=Path, default=Path('data/webarena_demos.json'))
    a.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if args.cmd == 'collect':
        args.work = args.work.resolve()
        (args.work / args.site).mkdir(parents=True, exist_ok=True)
        os.chdir(args.work)  # the jitrl-release LLM helper (used by the judge) writes prompts.txt into the cwd
    (collect if args.cmd == 'collect' else assemble)(args)


if __name__ == '__main__':
    main()
