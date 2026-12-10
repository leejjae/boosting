"""Status, export and report of the expert-demo instruction rollouts (ver1/rollouts.py, GUIDE_rollouts.md). stdlib only.

  python analysis/rollouts.py status [--server s5090]     attempts done per group (this server's share, or all)
  python analysis/rollouts.py export --server s5090        data/rollouts/<env>_demo/<group>/<name>.json.gz for every
                                                           instruction of the server whose 8 attempts are done
  python analysis/rollouts.py report [--json out.json]     successes out of 8 per instruction: histogram 0..8 per
                                                           group and kind, pass@k, all-fail / all-success lists
`report` reads the exported files (data/, merged over servers with git) and the full ones of this server (runs/).
"""
import argparse
import collections
import gzip
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ver1'))
import rollouts as R  # noqa: E402

ENVS = ('webarena', 'alfworld')


def compact_step(env, s):
    if env == 'webarena':
        st = s.get('state') or {}
        return dict(url=st.get('url'), title=st.get('title'), action=s.get('action'), think=s.get('think'),
                    raw=s.get('raw'), valid=s.get('valid'), error=s.get('error'), next_url=s.get('next_url'))
    return dict(action=s.get('action'), observation=s.get('observation'), think=s.get('think'), raw=s.get('raw'),
                grounding=s.get('grounding'))


DROP = {'steps', 'llm_stats', 'init_obs'}


def compact(it, rolls):
    head = {k: it[k] for k in it if k not in ('env',)}
    out = []
    for r in rolls:
        c = {k: v for k, v in r.items() if k not in DROP and k not in head}
        c['n_steps'] = len(r['steps'])
        c['steps'] = [compact_step(it['env'], s) for s in r['steps']]
        out.append(c)
    return dict(env=it['env'], **head, n=len(out), successes=sum(bool(r['success']) for r in out), rollouts=out)


def load_rollouts(it, runs):
    return [json.loads(R.rollout_path(it, k, runs).read_text()) for k in range(1, R.K + 1)
            if R.rollout_path(it, k, runs).exists()]


def cmd_status(args):
    for env in ENVS:
        its = R.items(env)
        a = R.assign(env, its)
        if args.server:
            its = [it for it in its if a[it['id']] == args.server]
        if not its:
            continue
        by = collections.defaultdict(lambda: [0, 0, 0, 0, 0])  # attempts done, total, successes, errors, exported
        for it in its:
            g = by[it['group']]
            g[1] += R.K
            if R.export_path(it, args.data).exists():
                d = json.loads(gzip.open(R.export_path(it, args.data)).read())
                g[0] += d['n']
                g[2] += d['successes']
                g[4] += 1
                continue
            rolls = load_rollouts(it, args.runs)
            g[0] += len(rolls)
            g[2] += sum(bool(r['success']) for r in rolls)
            g[3] += sum(R.error_path(it, k, args.runs).exists() and not R.rollout_path(it, k, args.runs).exists()
                        for k in range(1, R.K + 1))
        tot = [sum(v[i] for v in by.values()) for i in range(5)]
        print(f"{env}{' (' + args.server + ')' if args.server else ''}: {tot[0]}/{tot[1]} attempts, {tot[2]} successes, "
              f"{tot[3]} errors without result, {tot[4]} instructions exported")
        for g, v in by.items():
            print(f'  {g:15s} {v[0]:4d}/{v[1]:<4d} success {v[2]:4d}  errors {v[3]}  exported {v[4]}')


def cmd_export(args):
    n = 0
    for env in ENVS:
        its = R.owned(env, args.owners or [args.server])
        for it in its:
            dest = R.export_path(it, args.data)
            rolls = load_rollouts(it, args.runs)
            if len(rolls) < R.K:
                continue
            obj = compact(it, rolls)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name('.' + dest.name + '.tmp')
            with gzip.open(tmp, 'wt', compresslevel=9) as f:
                json.dump(obj, f, ensure_ascii=False)
            tmp.replace(dest)
            n += 1
    print(f'exported {n} instructions of {args.owners or [args.server]} to {args.data}')


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def collect(args):
    """{env: [dict(item, successes, n, steps of successful attempts)]} from data/ (exported) and runs/ (full)."""
    out = {}
    for env in ENVS:
        rows = []
        for it in R.items(env):
            p = R.export_path(it, args.data)
            if p.exists():
                d = json.loads(gzip.open(p).read())
                rolls = d['rollouts']
            else:
                rolls = load_rollouts(it, args.runs)
                for r in rolls:
                    r['n_steps'] = len(r['steps'])
            if len(rolls) < R.K and not args.partial:
                continue
            if not rolls:
                continue
            rows.append(dict(it=it, n=len(rolls), c=sum(bool(r['success']) for r in rolls),
                             ok_steps=[r['n_steps'] for r in rolls if r['success']],
                             stops=collections.Counter(r.get('stop_reason') for r in rolls)))
        out[env] = rows
    return out


def summarize(rows, ks=(1, 2, 4, 8)):
    if not rows:
        return None
    hist = collections.Counter(r['c'] for r in rows)
    return dict(instructions=len(rows), attempts=sum(r['n'] for r in rows),
                hist={c: hist.get(c, 0) for c in range(R.K + 1)},
                **{f'pass@{k}': round(sum(pass_at_k(r['n'], r['c'], k) for r in rows) / len(rows), 4) for k in ks},
                all_fail=sum(r['c'] == 0 for r in rows), all_success=sum(r['c'] == r['n'] for r in rows))


def cmd_report(args):
    data = collect(args)
    rep = {}
    for env, rows in data.items():
        if not rows:
            print(f'{env}: no instruction with {R.K} attempts yet' + ('' if args.partial else ' (--partial to include)'))
            continue
        kind = (lambda r: 'state' if r['it']['state'] else 'read') if env == 'webarena' else (lambda r: r['it']['task_type'])
        parts = {'all': rows}
        for r in rows:
            parts.setdefault(f"group:{r['it']['group']}", []).append(r)
        for r in rows:
            parts.setdefault(f'kind:{kind(r)}', []).append(r)
        rep[env] = {name: summarize(rs) for name, rs in parts.items()}
        print(f'\n== {env}: successes out of {R.K} per instruction ==')
        print(f"{'':32s} {'n':>4s}  " + ' '.join(f'{c:>3d}' for c in range(R.K + 1))
              + '   pass@1 pass@2 pass@4 pass@8  all0 all8')
        for name, s in rep[env].items():
            print(f"{name:32s} {s['instructions']:4d}  " + ' '.join(f"{s['hist'][c]:3d}" for c in range(R.K + 1))
                  + f"   {s['pass@1']:.3f}  {s['pass@2']:.3f}  {s['pass@4']:.3f}  {s['pass@8']:.3f}  {s['all_fail']:4d} {s['all_success']:4d}")
        print(f'\n{env}: per instruction (successes/n, expert steps, mean steps of successful attempts, goal)')
        for r in sorted(rows, key=lambda r: (r['it']['group'], -r['c'])):
            ms = f"{sum(r['ok_steps']) / len(r['ok_steps']):.1f}" if r['ok_steps'] else '-'
            print(f"  {r['it']['id']:20s} {r['c']}/{r['n']}  expert {r['it']['expert_steps']:2d}  ok {ms:>5s}  "
                  f"{'S ' if r['it']['state'] else '  '}{r['it']['goal'][:90]}")
        rep[env + '_items'] = [dict(id=r['it']['id'], group=r['it']['group'], successes=r['c'], n=r['n'],
                                    expert_steps=r['it']['expert_steps'], ok_steps=r['ok_steps'],
                                    state=r['it']['state'], stops=dict(r['stops'])) for r in rows]
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        print(f'\nwrote {args.json}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=('status', 'export', 'report'))
    p.add_argument('--server', default=None, choices=R.SERVERS)
    p.add_argument('--owners', nargs='+', choices=R.SERVERS, default=None)
    p.add_argument('--runs', type=Path, default=R.RUNS)
    p.add_argument('--data', type=Path, default=R.DATA)
    p.add_argument('--partial', action='store_true', help='report: include instructions with fewer than 8 attempts')
    p.add_argument('--json', default=None)
    args = p.parse_args()
    if args.cmd == 'export' and not (args.server or args.owners):
        p.error('export needs --server')
    {'status': cmd_status, 'export': cmd_export, 'report': cmd_report}[args.cmd](args)


if __name__ == '__main__':
    main()
