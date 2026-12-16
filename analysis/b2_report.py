"""Report of b2lr runs (scripts/run_b2lr.sh, ver1/boost2.py): boosting per config and group, the held-out comparison
(ver1/stage1.py), task success per arm (ver1/evaluate.py).

  python analysis/b2_report.py runs/b2lr [more runs dirs ...]

A runs dir holds {alf,web}/boost/<config>/<group>.json, {alf,web}/heldout/<config>/stage1*.json and
{alf,web}/eval/<config>/<arm>/[<site>/]task_*.json. Other servers' results (copied side by side, or the exported
data/b2lr_boost) are read the same way when given as extra dirs.
"""
import collections
import glob
import json
import os
import sys

ARMS = [('fewshot', 'fewshot (pi_theta)'), ('ens', 'ens (boosted)')]
KEYS = [('i', 'fewshot'), ('c', 'ens')]


def boosting(d):
    for b in sorted(glob.glob(f'{d}/*/boost/*')):
        env, cfg = b.split('/')[-3], os.path.basename(b)
        recs = [json.load(open(f)) for f in sorted(glob.glob(f'{b}/*.json'))]
        recs = [r for r in recs if r.get('method') == 'boost2']
        if not recs:
            continue
        print(f'-- {env} {cfg}')
        for r in recs:
            if r.get('status') != 'complete':
                print(f"   {r['group']:15s} running, round {len(r['rounds'])}")
                continue
            fb, fin, s0 = r['feedbacks'], r['final'], r['stage0']
            loss = [s0['mean_step_loss']] + [x['mean_loss_after'] for x in r['rounds']]
            bad = [x['round'] for x, a, b in zip(r['rounds'], loss, loss[1:]) if b > a + 1e-9]
            print(f"   {r['group']:15s} steps {s0['n_steps']:3d} | feedbacks {len(fb)}/{fin['rounds']} rounds, alpha "
                  f"{[round(x['alpha'], 2) for x in fb]} (sum {fin['alpha_sum']:.2f}) | loss {loss[0]:.2f} -> {loss[-1]:.2f} "
                  f"top1 {s0['top1_rate']:.2f} -> {fin['top1_rate']:.2f} | stop: {fin['stop']}"
                  + (f' | LOSS ROSE in rounds {bad}' if bad else ''))
            if 't0' in fin:
                t = fin['t0']
                print(f"   {'':15s} T = 0 policy on the training steps: loss {t['mean_step_loss_before']:.2f} -> {t['mean_step_loss']:.2f}, "
                      f"top1 {t['top1_rate_before']:.2f} -> {t['top1_rate']:.2f}")


def heldout(d):
    for f in sorted(glob.glob(f'{d}/*/heldout/*/stage1*.json')):
        env, cfg = f.split('/')[-4], f.split('/')[-2]
        g = json.load(open(f))['groups']
        if not g:
            continue
        n = sum(v['n_steps'] for v in g.values())
        lp = {k: sum(v['mean_logprob'][k] * v['n_steps'] for v in g.values()) / n for k, _ in KEYS}
        top = {k: sum(sum(v['steps_top1'][k]) for v in g.values()) for k, _ in KEYS}
        print(f"-- {env} {cfg} ({n} steps): mean log-prob " + ' '.join(f'{name} {lp[k]:+.3f}' for k, name in KEYS)
              + ' | first choice ' + ' '.join(f'{name} {top[k]}' for k, name in KEYS))
        for name, v in g.items():
            print(f"   {name:15s} {v['n_steps']:3d} steps, {v['n_feedbacks']} feedbacks | "
                  + ' '.join(f"{a} {v['mean_logprob'][k]:+.3f}" for k, a in KEYS) + ' | first choice '
                  + '/'.join(str(sum(v['steps_top1'][k])) for k, _ in KEYS))


def success(d):
    for e in sorted(glob.glob(f'{d}/*/eval/*')):
        env, cfg = e.split('/')[-3], os.path.basename(e)
        rows = []
        for arm, label in ARMS:
            by, won, steps, changed = collections.Counter(), collections.Counter(), 0, 0
            for f in glob.glob(f'{e}/{arm}/**/task_*.json', recursive=True):
                t = json.load(open(f))
                g = t.get('group', t.get('site'))
                by[g] += 1
                won[g] += bool(t['success'])
                steps += len(t['steps'])
                changed += sum(bool(s.get('changed')) for s in t['steps'])
            if by:
                n = sum(by.values())
                rows.append(f"   {label:18s} {100 * sum(won.values()) / n:6.2f}% ({sum(won.values())}/{n}) | "
                            + ' '.join(f'{g} {won[g]}/{by[g]}' for g in sorted(by)) + f' | changed steps {100 * changed / max(steps, 1):.1f}%')
        if rows:
            print(f'-- {env} {cfg}')
            print('\n'.join(rows))


def main():
    dirs = sys.argv[1:]
    for title, fn in (('boosting: training loss and coefficients', boosting),
                      ('held-out demonstrations, expert action: fewshot vs the boosted ensemble', heldout),
                      ('task success; unfinished arms show the tasks done so far', success)):
        print(f'== {title}')
        for d in dirs:
            if len(dirs) > 1:
                print(f'[{d}]')
            fn(d)


if __name__ == '__main__':
    main()
