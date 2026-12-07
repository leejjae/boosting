"""Success-rate tables of ver1 / ver2 runs (reads the stored task/trial files only).

  python analysis/summarize.py ver1 runs/v1/alf_K3/eval            # per arm, per group
  python analysis/summarize.py ver2 runs/v2/alf                    # per arm, per trial (Average / Final)
  python analysis/summarize.py boost runs/v1/alf_K3                # per group: stage-0 loss, feedbacks, alphas
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def ver1(root):
    for arm_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        by = defaultdict(list)
        for f in arm_dir.rglob('task_*.json'):
            r = json.loads(f.read_text())
            by[r.get('group') or r.get('task_type') or r.get('site')].append(r['success'])
        tot = [x for v in by.values() for x in v]
        if not tot:
            continue
        cells = ' '.join(f'{g}={100 * sum(v) / len(v):.1f}({len(v)})' for g, v in sorted(by.items()))
        print(f'{arm_dir.name:8s} all={100 * sum(tot) / len(tot):.2f} (n={len(tot)}) | {cells}')


def ver2(root):
    for arm_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        per_trial = defaultdict(list)
        for f in arm_dir.rglob('trial_*.json'):
            r = json.loads(f.read_text())
            per_trial[r['trial']].append(r['success'])
        if not per_trial:
            continue
        rates = {k: 100 * sum(v) / len(v) for k, v in sorted(per_trial.items())}
        avg = sum(rates.values()) / len(rates)
        print(f"{arm_dir.name:8s} " + ' '.join(f'T{k}={v:.1f}({len(per_trial[k])})' for k, v in rates.items())
              + f' | Average={avg:.2f} Final={rates[max(rates)]:.2f}')


def boost(root):
    for f in sorted(Path(root).glob('*.json')):
        r = json.loads(f.read_text())
        if r.get('version') != 'ver1' or 'group' not in r:  # skip stage1 reports
            continue
        s0, fin = r['stage0'], r.get('final') or {}
        alphas = [round(x['alpha'], 3) for x in r['feedbacks']]
        print(f"{r['group']:32s} K={r['K']} status={r['status']} stage0 loss={s0['mean_step_loss']:.3f} top1={s0['top1_rate']:.3f}"
              f" -> loss={fin.get('mean_step_loss', float('nan')):.3f} top1={fin.get('top1_rate', float('nan')):.3f} alphas={alphas}")


if __name__ == '__main__':
    {'ver1': ver1, 'ver2': ver2, 'boost': boost}[sys.argv[1]](sys.argv[2])
