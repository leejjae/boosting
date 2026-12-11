"""Compact results of one server's boosting2 runs (scripts/run_b2.sh), small enough for git:
  data/b2_boost/<env>/<config>/<group>.json   the boosting group files (feedbacks, coefficients, per-round logs)
  docs/results/b2_<server>.json               per case and task: success, steps, changed steps, the actions;
                                              per config: the held-out report (ver1/stage1.py)

  python analysis/b2_export.py <server> runs/b2 [tag]     tag (default b2) names the outputs: scripts/run_b2fix.sh uses b2fix
"""
import glob
import json
import os
import shutil
import sys

server, runs = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else 'b2'
out = dict(server=server, boost={}, heldout={}, cases={})
for b in sorted(glob.glob(f'{runs}/*/boost/*')):
    env, cfg = b.split('/')[-3], os.path.basename(b)
    for f in sorted(glob.glob(f'{b}/*.json')):
        r = json.load(open(f))
        if r.get('method') != 'boost2' or r.get('status') != 'complete':
            continue
        os.makedirs(f'data/{tag}_boost/{env}/{cfg}', exist_ok=True)
        shutil.copyfile(f, f'data/{tag}_boost/{env}/{cfg}/{os.path.basename(f)}')
        out['boost'].setdefault(f'{env}/{cfg}', {})[r['group']] = dict(
            alphas=[x['alpha'] for x in r['feedbacks']], rounds=len(r['rounds']), final=r['final'],
            loss=[r['stage0']['mean_step_loss'], r['final']['mean_step_loss']], top1=[r['stage0']['top1_rate'], r['final']['top1_rate']])
for f in sorted(glob.glob(f'{runs}/*/heldout/*/stage1*.json')):
    env, cfg = f.split('/')[-4], f.split('/')[-2]
    r = json.load(open(f))
    out['heldout'][f'{env}/{cfg}'] = {g: {k: v[k] for k in ('n_steps', 'n_feedbacks', 'alphas', 'prompt_demos', 'mean_logprob', 'top1',
                                                           'steps_top1')} for g, v in r['groups'].items()}
for e in sorted(glob.glob(f'{runs}/*/eval/*/*')):
    if not os.path.isdir(e):
        continue
    env, cfg, arm = e.split('/')[-4], e.split('/')[-2], e.split('/')[-1]
    tasks = []
    for f in sorted(glob.glob(f'{e}/**/task_*.json', recursive=True)):
        t = json.load(open(f))
        ch = [i for i, s in enumerate(t['steps']) if s.get('changed')]
        tasks.append(dict(index=t.get('index', t.get('task_id')), group=t.get('group', t.get('site')), success=bool(t['success']),
                          steps=len(t['steps']), changed=len(ch), first_changed=ch[0] if ch else None, n_feedbacks=t.get('n_feedbacks'),
                          seconds=t.get('elapsed_seconds'), completed_utc=t.get('completed_utc'), stop_reason=t.get('stop_reason'),
                          actions=[s['action'] for s in t['steps']]))
    if tasks:
        done = os.path.exists(f'{e}/.complete') or (env == 'web' and all(os.path.exists(f'{s}/.complete') for s in glob.glob(f'{e}/*/')))
        out['cases'][f'{env}/{cfg}/{arm}'] = dict(complete=bool(done), n=len(tasks), success=sum(t['success'] for t in tasks), tasks=tasks)
os.makedirs('docs/results', exist_ok=True)
dest = f'docs/results/{tag}_{server}.json'
with open(dest, 'w') as f:
    json.dump(out, f, indent=1)
print(f"wrote {dest} ({os.path.getsize(dest) // 1024} KB): {len(out['boost'])} boosting configs -> data/{tag}_boost/, "
      f"{len(out['heldout'])} held-out reports, {len(out['cases'])} cases")
