"""Compact results of one server's ver1 variant runs (scripts/run_v1x_alf.sh), small enough for git:
  data/v1x_boost/<config>/<room>.json   the boosting group files (notes, coefficients, per-round candidates)
  docs/results/v1x_<server>.json        per case and task: success, steps, changed steps, first changed step;
                                        per config: the held-out report (ver1/stage1.py), per step first-choice flags

  python analysis/v1x_export.py <server> runs/v1x
"""
import glob
import json
import os
import shutil
import sys

server, runs = sys.argv[1], sys.argv[2]
out = dict(server=server, cases={}, boost={})
for b in sorted(glob.glob(f'{runs}/boost/*')):
    cfg = os.path.basename(b)
    files = sorted(glob.glob(f'{b}/*.json'))
    recs = [json.load(open(f)) for f in files]
    if not recs or any(r.get('status') != 'complete' for r in recs):
        continue
    os.makedirs(f'data/v1x_boost/{cfg}', exist_ok=True)
    for f in files:
        shutil.copyfile(f, f'data/v1x_boost/{cfg}/{os.path.basename(f)}')
    out['boost'][cfg] = {r['group']: dict(alphas=[x['alpha'] for x in r['feedbacks']], rounds=len(r['rounds']),
                                          loss=[r['stage0']['mean_step_loss'], r['final']['mean_step_loss']],
                                          top1=[r['stage0']['top1_rate'], r['final']['top1_rate']]) for r in recs}
for e in sorted(glob.glob(f'{runs}/eval/*/*')):
    if not os.path.isdir(e):
        continue
    case, arm = e.split('/')[-2:]
    tasks = []
    for f in sorted(glob.glob(f'{e}/task_*.json')):
        t = json.load(open(f))
        ch = [i for i, s in enumerate(t['steps']) if s.get('changed')]
        tasks.append(dict(index=t['index'], group=t['group'], success=bool(t['success']), steps=len(t['steps']), changed=len(ch),
                          first_changed=ch[0] if ch else None, seconds=t.get('elapsed_seconds'), completed_utc=t.get('completed_utc'),
                          actions=[s['action'] for s in t['steps']]))
    out['cases'][f'{case}/{arm}'] = dict(complete=os.path.exists(f'{e}/.complete'), n=len(tasks), success=sum(t['success'] for t in tasks),
                                         tasks=tasks)
out['heldout'] = {}
for f in sorted(glob.glob(f'{runs}/heldout/*/stage1.json')):
    r = json.load(open(f))
    out['heldout'][f.split('/')[-2]] = {g: {k: v[k] for k in ('n_steps', 'n_feedbacks', 'alphas', 'prompt_demos', 'smooth', 'mean_logprob',
                                                             'top1', 'steps_top1')} for g, v in r['groups'].items()}
os.makedirs('docs/results', exist_ok=True)
dest = f'docs/results/v1x_{server}.json'
with open(dest, 'w') as f:
    json.dump(out, f, indent=1)
print(f"wrote {dest} ({os.path.getsize(dest) // 1024} KB): {len(out['cases'])} cases, {len(out['boost'])} boosting configs -> data/v1x_boost/, "
      f"{len(out['heldout'])} held-out reports")
