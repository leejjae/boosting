"""Audit of the WebArena state checks (program_html): every such task is judged after an agent that does nothing.

The agent's only action is send_msg_to_user('Done.') on the start page of a freshly restored site, so a correct check
must say "not solved". A task that passes is pre-satisfied or has a broken check; a task whose check raises (printed as
"HTML evaluation error" by autoeval.live_evaluator) cannot be judged. Both kinds must not be used for demonstrations or
counted in the evaluation until they are understood.

  /workspace/venvs/webarena/bin/python analysis/audit_live_eval.py --site shopping --site_set c --out runs/audit_live_eval
  /workspace/venvs/webarena/bin/python analysis/audit_live_eval.py --report --out runs/audit_live_eval
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from boost.envs import webarena as W  # noqa: E402
from boost.store import atomic_json, now  # noqa: E402


def tasks(site):
    """(source, task_id) of the single-site program_html tasks of the site: Lite first, then the non-Lite pool."""
    lite = [('lite', c['task_id']) for c in W.configs('lite').values()
            if c['sites'] == [site] and 'program_html' in c['eval']['eval_types']]
    full = W.configs('full')
    pool = [('full', t) for t in W.nonlite_task_ids(site) if 'program_html' in full[t]['eval']['eval_types']]
    return lite + pool


def audit(args):
    runner = W.Runner(args.port, args.site_set, out_dir=args.out)
    todo = tasks(args.site)
    i, n = map(int, args.shard.split('/'))
    todo = [t for j, t in enumerate(todo) if j % n == i]
    if args.limit:
        todo = todo[:args.limit]
    for source, tid in todo:
        dest = args.out / args.site / f'{source}_{tid:04d}.json'
        if dest.exists():
            continue
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                res = runner.run(source, tid, 0, lambda state: ("send_msg_to_user('Done.')", {}), max_steps=1)
            rec = dict(success=res['success'], verdict=res['verdict'], stop_reason=res['stop_reason'])
        except Exception as e:  # noqa: BLE001
            rec = dict(success=None, run_error=f'{type(e).__name__}: {e}'[:500])
        text = buf.getvalue()
        rec.update(source=source, task_id=tid, site=args.site, site_set=args.site_set,
                   html_error='HTML evaluation error' in text or 'live check error' in text,
                   error_lines=[ln for ln in text.splitlines() if 'error' in ln.lower()][:10], completed_utc=now())
        atomic_json(dest, rec)
        print(f"{source} {tid}: success={rec['success']} html_error={rec['html_error']}", flush=True)


def report(args):
    rows = [json.loads((args.out / s / f.name).read_text()) for s in W.SITES if (args.out / s).is_dir() for f in sorted((args.out / s).glob('*_*.json'))]
    for site in W.SITES:
        r = [x for x in rows if x['site'] == site]
        if not r:
            continue
        bad = [x for x in r if x['success'] or x['html_error'] or x['success'] is None]
        print(f'{site}: {len(r)} audited, {sum(bool(x["success"]) for x in r)} pass with no action, '
              f'{sum(x["html_error"] for x in r)} check errors, {sum(x["success"] is None for x in r)} run errors')
        for x in bad:
            why = 'PASS' if x['success'] else 'CHECK_ERROR' if x['html_error'] else 'RUN_ERROR'
            print(f"  {x['source']} {x['task_id']} {why} {(x.get('error_lines') or [x.get('run_error', '')])[:1]}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--site', choices=W.SITES)
    p.add_argument('--site_set', default='c')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--shard', default='0/1')
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--report', action='store_true')
    p.add_argument('--out', type=Path, default=Path('runs/audit_live_eval'))
    args = p.parse_args()
    args.out = args.out.resolve()
    if args.report:
        return report(args)
    (args.out / args.site).mkdir(parents=True, exist_ok=True)
    import os
    os.chdir(args.out)  # the jitrl-release LLM helper writes prompts.txt into the cwd
    audit(args)


if __name__ == '__main__':
    main()
