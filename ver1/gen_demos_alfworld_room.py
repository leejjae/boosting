"""ALFWorld expert demonstrations grouped by ROOM TYPE (kitchen, living_room, bedroom, bathroom) instead of task type.

Source: the official handcoded expert on the train split only. Evaluation is valid_unseen (one unseen scene per room
type: FloorPlan10, 219, 308, 424); valid_seen is not used. A run that does not win within --max_steps is skipped.

Per room the pool has --pool demonstrations in a fixed order (every method uses the same ones):
  pool[:K]  = D: one demonstration of each of the K task types with the most train games in that room (most first),
              each from a different scene;
  pool[K:]  = validation: round robin over all task types of the room (most train games first).
Inside a (room, task type) the train games are shuffled with --seed; the first won run is taken.

  /workspace/venvs/jitrl/bin/python ver1/gen_demos_alfworld_room.py --out data/alfworld_room_demos.json
"""
import argparse
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.envs import alfworld as A  # noqa: E402
from boost.store import atomic_json, now  # noqa: E402

ROOMS = ('kitchen', 'living_room', 'bedroom', 'bathroom')


def scene_of(gamefile):
    return int(gamefile.replace('\\', '/').split('json_2.1.1/')[-1].split('/')[1].rsplit('-', 1)[1])


def room_of(scene):  # ALFRED floor plans: 1-30 kitchen, 201-230 living room, 301-330 bedroom, 401-430 bathroom
    return ROOMS[0] if scene < 200 else ROOMS[1] if scene < 300 else ROOMS[2] if scene < 400 else ROOMS[3]


def run_expert(fac, g, max_steps):
    """(init_obs, steps) of a won expert run, or None."""
    env = fac.make(g, step_limit=max_steps)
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
        return (init_obs, steps) if env.won else None
    except Exception as e:  # unsolvable game or expert failure
        print(f'[skip] {g}: {type(e).__name__}: {e}', flush=True)
        return None
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('data/alfworld_room_demos.json'))
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--pool', type=int, default=13, help='demonstrations per room: K for D + the validation ones')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--max_steps', type=int, default=30)
    args = p.parse_args()
    os.environ.setdefault('ALFWORLD_DATA', A.data_root())

    fac = A.AlfFactory(split='train', expert=True)
    root = A.data_root().rstrip('/') + '/'
    games = defaultdict(lambda: defaultdict(list))  # room -> task type -> [gamefile]
    for g in fac.game_files:
        games[room_of(scene_of(g))][A.task_type_of(g)].append(g)
    groups, skipped, type_counts = {}, Counter(), {}
    for room in ROOMS:
        counts = {t: len(v) for t, v in games[room].items()}
        types = sorted(counts, key=lambda t: (-counts[t], t))
        type_counts[room] = {t: counts[t] for t in types}
        queue = {}
        for t in types:
            q = sorted(games[room][t])
            random.Random(f'{args.seed}:{room}:{t}').shuffle(q)
            queue[t] = q
        demos, d_scenes = [], set()

        def take(t, avoid_scenes):
            while queue[t]:
                g = queue[t].pop(0)
                if scene_of(g) in avoid_scenes:
                    continue
                got = run_expert(fac, g, args.max_steps)
                if got is None:
                    skipped[f'{room}/{t}'] += 1
                    continue
                init_obs, steps = got
                rel = g[len(root):] if g.startswith(root) else g
                role = 'D' if len(demos) < args.K else 'val'
                demos.append(dict(id=f'{room}:{len(demos)}', role=role, room_type=room, scene_num=scene_of(g),
                                  task_type=t, gamefile=rel, init_obs=init_obs, goal=A.goal_of(init_obs),
                                  steps=steps, n_steps=len(steps)))
                print(f'{room} {len(demos)}/{args.pool} {role} {t} scene={scene_of(g)} steps={len(steps)}', flush=True)
                return scene_of(g)
            raise RuntimeError(f'{room}/{t}: no won expert run left')

        assert len(types) >= args.K, f'{room} has {len(types)} task types < K'
        for t in types[:args.K]:  # D: the K most common task types, one each, distinct scenes
            d_scenes.add(take(t, d_scenes))
        i = 0
        while len(demos) < args.pool:  # validation: round robin over every task type of the room
            t = types[i % len(types)]
            i += 1
            if queue[t]:
                take(t, set())
        groups[room] = demos
    atomic_json(args.out, dict(env='alfworld', grouping='room_type', K=args.K, seed=args.seed, pool=args.pool,
                               max_steps=args.max_steps, source='train split, handcoded expert',
                               rule=('D = pool[:K]: one won expert run of each of the K task types with the most train '
                                     'games in the room, distinct scenes; validation = pool[K:], round robin over the '
                                     "room's task types; shuffle seed f'{seed}:{room}:{task_type}'"),
                               train_games_per_type=type_counts, skipped=dict(skipped), created_utc=now(),
                               groups=groups))
    print('wrote', args.out, {r: len(d) for r, d in groups.items()})


if __name__ == '__main__':
    main()
