"""Report of the boosting2 runs (scripts/run_b2.sh, spec_boosting2.md 6): boosting per config, the held-out comparison
(6.2), success per arm (6.3).

  python analysis/b2_report.py runs/b2 [more runs dirs ...]

A runs dir holds {alf,web}/boost/<config>/<group>.json, {alf,web}/heldout/<config>/stage1*.json and
{alf,web}/eval/<config>/<arm>/[<site>/]task_*.json. Other servers' results (copied side by side, or the exported
data/b2_boost) are read the same way when given as extra dirs.
"""
import collections
import glob
import json
import os
import sys

ARMS = [('fewshot', '(i) few-shot'), ('context', '(a) all in prompt'), ('ens1', '(b) alpha = 1'), ('ens', '(c) boosting2')]


def boosting(d):
    for b in sorted(glob.glob(f'{d}/*/boost/*')):
        env, cfg = b.split('/')[-3], os.path.basename(b)
        recs = [json.load(open(f)) for f in sorted(glob.glob(f'{b}/*.json'))]
        recs = [r for r in recs if r.get('method') == 'boost2']
        if not recs:
            continue
        print(f'-- {env} {cfg}')
        probes = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])  # name -> rounds, alpha > 0, reduction, the round's own reduction
        for r in recs:
            if r.get('status') != 'complete':
                print(f"   {r['group']:15s} running, round {len(r['rounds'])}")
                continue
            fb, fin, s0 = r['feedbacks'], r['final'], r['stage0']
            bad = [x['round'] for x in r['rounds'] if x.get('feedback') and
                   (x['scoring_loss_after'] > x['scoring_loss_before'] + 1e-6 or (x['alpha'] > 0) != (x['check'] > 0))]
            red = sum(x['reduction'] for x in r['rounds'] if x['adopted'])
            edge = sum(x.get('rejected_by') == 'edge' for x in r['rounds'])
            print(f"   {r['group']:15s} steps {s0['n_steps']:3d} | feedbacks {len(fb)}/{fin['rounds']} rounds, alpha "
                  f"{[round(x['alpha'], 2) for x in fb]} (sum {sum(x['alpha'] for x in fb):.2f}) | loss {s0['mean_step_loss']:.2f} -> {fin['mean_step_loss']:.2f} "
                  f"top1 {s0['top1_rate']:.2f} -> {fin['top1_rate']:.2f} | scoring-loss reduction {red:.1f} | demos read "
                  f"{fin['demos_read']}/{r['K']}, excluded steps {fin['excluded_steps']}, stop: {fin['stop']}"
                  + (f' | {edge} rounds rejected by the edge rule' if edge else '') + (f' | GUARANTEE BROKEN in rounds {bad}' if bad else '')
                  + (f" | cross-fitted, clip {r['params']['clip']:.3f}: bounds {fin['bound']} (at the clip {fin['alpha_at_clip']})"
                     if r.get('variant') == 'crossfit' and 'bound' in fin else ''))
            if r.get('variant') == 'crossfit':
                low = sum(c.get('below_min_gain', False) for x in r['rounds'] for c in x.get('candidates', []))
                if low:
                    print(f"   {'':15s} candidates with alpha > 0 below min_gain {r['params'].get('min_gain')}: {low} (not eligible)")
            if r.get('variant') == 'crossfit' and 't0' in fin:
                t = fin['t0']
                print(f"   {'':15s} T = 0 policy on the training steps: loss {t['mean_step_loss_before']:.2f} -> {t['mean_step_loss']:.2f}, "
                      f"top1 {t['top1_rate_before']:.2f} -> {t['top1_rate']:.2f}")
            for x in r['rounds']:
                for p in x.get('probes', []):
                    c = probes[p['probe']]
                    c[0] += 1
                    c[1] += p.get('alpha', 0) > 0
                    c[2] += p.get('reduction', 0.0)
                    c[3] += x['reduction']
        if probes:
            n = max(c[0] for c in probes.values())
            own = next(iter(probes.values()))
            adopted = sum(x['adopted'] for r in recs for x in r['rounds'] if x.get('probes'))
            print(f'   same B_k, other writer inputs (6.4), over {n} rounds: the run\'s own format alpha > 0 in {adopted}, '
                  f'scoring-loss reduction {own[3]:.1f}')
            for name, c in probes.items():
                print(f'     {name:8s} alpha > 0 in {c[1]:2d}, scoring-loss reduction {c[2]:.1f}')


def heldout(d):
    for f in sorted(glob.glob(f'{d}/*/heldout/*/stage1*.json')):
        env, cfg = f.split('/')[-4], f.split('/')[-2]
        g = json.load(open(f))['groups']
        if not g:
            continue
        n = sum(v['n_steps'] for v in g.values())
        lp = {k: sum(v['mean_logprob'][k] * v['n_steps'] for v in g.values()) / n for k in 'iabc'}
        top = {k: sum(sum(v['steps_top1'][k]) for v in g.values()) for k in 'iabc'}
        print(f"-- {env} {cfg} ({n} steps): mean log-prob " + ' '.join(f'({k}) {lp[k]:+.3f}' for k in 'iabc')
              + ' | first choice ' + ' '.join(f'({k}) {top[k]}' for k in 'iabc'))
        for name, v in g.items():
            print(f"   {name:15s} {v['n_steps']:3d} steps, {v['n_feedbacks']} feedbacks | "
                  + ' '.join(f"({k}) {v['mean_logprob'][k]:+.3f}" for k in 'iabc') + ' | first choice '
                  + '/'.join(str(sum(v['steps_top1'][k])) for k in 'iabc'))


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
    for title, fn in (('boosting (6.1 loss left, 6.5 logs)', boosting),
                      ('held-out demonstrations, expert action (6.2): (i) few-shot (a) all feedbacks in the prompt (b) alpha = 1 (c) boosting2', heldout),
                      ('task success (6.3); unfinished arms show the tasks done so far', success)):
        print(f'== {title}')
        for d in dirs:
            if len(dirs) > 1:
                print(f'[{d}]')
            fn(d)


if __name__ == '__main__':
    main()
