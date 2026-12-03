"""ALFWorld expert demonstrations for ver1 (spec_ver1 2.1, 6.2): the official handcoded expert on the train split.

Per task type, train games are shuffled with --seed and the expert is run until --pool won demonstrations are
collected. A run that does not win within --max_steps is skipped. Pool order is fixed: ver1/boost.py takes the first K
of a type as D, and ver1/stage1.py takes demos from index --val_from on as held-out validation demonstrations
(never in D for K <= val_from).

  /workspace/venvs/jitrl/bin/python ver1/gen_demos_alfworld.py --out data/alfworld_demos.json --pool 20
"""
import argparse
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.envs import alfworld as A  # noqa: E402
from boost.store import atomic_json, now  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('data/alfworld_demos.json'))
    p.add_argument('--pool', type=int, default=20, help='won demonstrations per task type')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_steps', type=int, default=30)
    p.add_argument('--types', default=','.join(A.TASK_TYPES))
    args = p.parse_args()
    os.environ.setdefault('ALFWORLD_DATA', A.data_root())

    fac = A.AlfFactory(split='train', expert=True)
    by_type = defaultdict(list)
    for g in fac.game_files:
        by_type[A.task_type_of(g)].append(g)
    root = A.data_root().rstrip('/') + '/'
    groups, skipped = {}, defaultdict(int)
    for t in args.types.split(','):
        games = sorted(by_type[t])
        random.Random(f'{args.seed}:{t}').shuffle(games)
        demos = []
        for g in games:
            if len(demos) >= args.pool:
                break
            env = fac.make(g, step_limit=args.max_steps)
            try:
                init_obs, adm = env.reset()
                steps = []
                while not env.done:
                    a = env.expert_action()
                    if a is None:
                        break
                    if a not in adm:
                        adm = adm + [a]
                    obs, nadm = env.step(a)
                    steps.append(dict(action=a, admissible=adm, next_obs=obs))
                    adm = nadm
                won = env.won
            except Exception as e:  # unsolvable game or expert failure
                print(f'[skip] {g}: {type(e).__name__}: {e}', flush=True)
                won = False
            finally:
                env.close()
            if not won:
                skipped[t] += 1
                continue
            rel = g[len(root):] if g.startswith(root) else g
            demos.append(dict(id=f'{t}:{len(demos)}', gamefile=rel, task_type=t, init_obs=init_obs, goal=A.goal_of(init_obs),
                              steps=steps, n_steps=len(steps)))
            print(f'{t} {len(demos)}/{args.pool} steps={len(steps)} {rel}', flush=True)
        groups[t] = demos
    atomic_json(args.out, dict(env='alfworld', source='train split, handcoded expert', seed=args.seed, pool=args.pool,
                               max_steps=args.max_steps, skipped=dict(skipped), created_utc=now(), groups=groups))
    print('wrote', args.out, {t: len(d) for t, d in groups.items()})


if __name__ == '__main__':
    main()
