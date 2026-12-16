"""Success-rate table of evaluation runs with one folder per arm or method (reads the stored task files only):
ver1/evaluate.py (<out>/<arm>/...), baselines/run.py (<out>/<method>/<group>/...).

  python analysis/success.py runs/b2lr/alf/eval/lr09        # per arm, per group
  python analysis/success.py <baselines/run.py --out>        # per baseline method, per room
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def table(root):
    for arm_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        by = defaultdict(list)
        for f in arm_dir.rglob('task_*.json'):
            r = json.loads(f.read_text())
            by[r.get('group') or r.get('task_type') or r.get('site')].append(r['success'])
        tot = [x for v in by.values() for x in v]
        if not tot:
            continue
        cells = ' '.join(f'{g}={100 * sum(v) / len(v):.1f}({len(v)})' for g, v in sorted(by.items()))
        print(f'{arm_dir.name:12s} all={100 * sum(tot) / len(tot):.2f} (n={len(tot)}) | {cells}')


if __name__ == '__main__':
    for d in sys.argv[1:]:
        if len(sys.argv) > 2:
            print(f'[{d}]')
        table(d)
