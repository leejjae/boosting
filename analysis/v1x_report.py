"""Report of the ver1 variant runs on ALFWorld (scripts/run_v1x_alf.sh): boosting per config, success per case.

  python analysis/v1x_report.py runs/v1x data/v1r_boost/alf_K3 [more runs dirs ...]

A runs dir holds boost/<config>/<room>.json and eval/<case>/<arm>/task_*.json. The published fs_b0c0 boosting is read
from the second argument. Extra runs dirs (other servers' results, copied side by side) are read the same way.
"""
import collections
import glob
import json
import os
import sys

ROOMS = ['kitchen', 'living_room', 'bedroom', 'bathroom']
N = dict(kitchen=77, living_room=11, bedroom=27, bathroom=19)


def boost_row(d):
    cells, notes, fixed, broke, sums, counted = [], 0, 0, 0, [], True
    for g in ROOMS:
        f = f'{d}/{g}.json'
        if not os.path.exists(f):
            return None
        r = json.load(open(f))
        if r.get('status') != 'complete':
            return None
        a = [x['alpha'] for x in r['feedbacks']]
        notes += len(a)
        sums.append(sum(a))
        for rnd in r['rounds']:
            for c in rnd['candidates']:
                if c.get('adopted') and 'top1' in c:
                    fixed += c['top1']['fixed']
                    broke += c['top1']['broke']
                elif c.get('adopted'):
                    counted = False  # a run from before the count was logged
        cells.append(f"{g} {len(a)} notes sum(alpha)={sum(a):.2f} loss {r['stage0']['mean_step_loss']:.2f}->{r['final']['mean_step_loss']:.2f} "
                     f"top1 {r['stage0']['top1_rate']:.2f}->{r['final']['top1_rate']:.2f}")
    return notes, fixed if counted else 'n/a', broke if counted else 'n/a', sums, cells


def eval_row(d):
    by, steps, changed = collections.Counter(), 0, 0
    won = collections.Counter()
    for f in glob.glob(f'{d}/task_*.json'):
        t = json.load(open(f))
        by[t['group']] += 1
        won[t['group']] += bool(t['success'])
        steps += len(t['steps'])
        changed += t.get('n_changed', 0)
    return by, won, steps, changed


def main():
    runs, pub = sys.argv[1], sys.argv[2]
    dirs = [runs] + sys.argv[3:]
    print('== boosting (adopted teachers; fixed / broke = first places of the expert action outside d*, summed over the adopted)')
    boosts = {'fs_b0c0': pub}
    for d in dirs:
        for b in sorted(glob.glob(f'{d}/boost/*')):
            boosts.setdefault(os.path.basename(b), b)
    for name, b in sorted(boosts.items()):
        row = boost_row(b)
        if row is None:
            print(f'{name:11s} not complete')
            continue
        notes, fixed, broke, sums, cells = row
        print(f"{name:11s} notes={notes:2d} fixed={fixed} broke={broke} sum(alpha) per room={[round(s, 2) for s in sums]}")
        for c in cells:
            print('            ' + c)
    print('== success (%), n = finished tasks')
    seen = set()
    for d in dirs:
        for e in sorted(glob.glob(f'{d}/eval/*/*')):
            if not os.path.isdir(e):
                continue
            case, arm = e.split('/')[-2:]
            by, won, steps, changed = eval_row(e)
            n = sum(by.values())
            if not n:
                continue
            tag = f'{case}/{arm}' + ('' if d == runs else f' [{d}]')
            rooms = ' '.join(f"{g}={100 * won[g] / by[g]:.2f}({by[g]}/{N[g]})" for g in ROOMS if by[g])
            print(f"{tag:22s} all={100 * sum(won.values()) / n:.2f} ({sum(won.values())}/{n}) | {rooms} | changed steps {100 * changed / max(steps, 1):.1f}%"
                  + ('' if os.path.exists(f'{e}/.complete') else '  (running)'))
            seen.add(tag)
    print('== held-out demonstrations (10 per room, not in D): steps where the expert action is the first choice')
    print('   (i) no notes  (a) all notes in one prompt  (b) ensemble alpha = 1  (c) ensemble  (d) ensemble, sum(alpha) <= 1')
    for d in dirs:
        for f in sorted(glob.glob(f'{d}/heldout/*/stage1.json')):
            g = json.load(open(f))['groups']
            n = sum(v['n_steps'] for v in g.values())
            tot = {k: sum(sum(v['steps_top1'][k]) for v in g.values()) for k in 'iabcd'}
            rooms = ' '.join(f"{room}: " + '/'.join(str(sum(g[room]['steps_top1'][k])) for k in 'iabcd') + f" of {g[room]['n_steps']}"
                             for room in ROOMS if room in g)
            print(f"{f.split('/')[-2]:11s} " + ' '.join(f"({k}) {tot[k]:3d}" for k in 'iabcd') + f" of {n} | {rooms}" + ('' if d == runs else f' [{d}]'))


if __name__ == '__main__':
    main()
