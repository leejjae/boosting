"""Offline tests of ver1/rollouts.py and analysis/rollouts.py (no LLM, no site, no GPU): the assignment, the WebArena
scheduler on fake attempts (restore per attempt for database-changing tasks, one restore and parallel attempts
otherwise, the per-port bound, resume, retry, timeout, a failed restore), the ALFWorld claims, export and report.

  /workspace/venvs/jitrl/bin/python tests/test_rollouts.py
"""
import gzip
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ver1'))
import rollouts as R  # noqa: E402

PY = sys.executable


def test_assign():
    for env in ('webarena', 'alfworld'):
        its = R.items(env)
        a1, a2 = R.assign(env, its), R.assign(env, R.items(env))
        assert a1 == a2, 'assignment must be deterministic'
        assert set(a1) == {it['id'] for it in its} and len(a1) == len(its)
        assert len({it['id'] for it in its}) == len(its), 'ids must be unique'
        assert len({(it['group'], it['name']) for it in its}) == len(its), 'file names must be unique'
        assert len({it['num'] for it in its}) == len(its), 'seeds must differ between instructions'
        n = Counter(a1.values())
        w = R.WEB_WEIGHTS if env == 'webarena' else R.ALF_WEIGHTS
        for s, x in w.items():
            assert abs(n[s] - len(its) * x / sum(w.values())) <= 2, (env, s, n[s])
    assert len(R.items('webarena')) == 71 and len(R.items('alfworld')) == 52
    print('assign ok')


def run(args, env=None, check=True):
    e = dict(os.environ, **(env or {}))
    p = subprocess.run([PY, str(ROOT / 'ver1/rollouts.py'), *args], capture_output=True, text=True, env=e, timeout=600)
    if check and p.returncode != 0:
        raise AssertionError(f'{args} failed:\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}')
    return p


def events(log):
    return [json.loads(l) for l in Path(log).read_text().splitlines()] if Path(log).exists() else []


def max_overlap(evs, pred):
    cur = best = 0
    for e in sorted((e for e in evs if e['ev'] in ('start', 'one') and pred(e)), key=lambda e: (e['t'], e['ev'] == 'start')):
        cur += 1 if e['ev'] == 'start' else -1
        best = max(best, cur)
    return best


def test_scheduler():
    mine = R.owned('webarena', ['s5090'])
    site = 'gitlab'
    state = next(it for it in mine if it['group'] == site and it['state'])
    read = next(it for it in mine if it['group'] == site and not it['state'])
    read2 = next(it for it in mine if it['group'] == 'shopping' and not it['state'])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        log = d / 'fake.log'
        base = ['run', '--server', 's5090', '--runs', str(d / 'runs'), '--data', str(d / 'data'), '--logs', str(d / 'logs'),
                '--fake', '--fake_seconds', '0.5', '--sets', 'a', '--ports', '8000', '8002', '--slots', '3']
        env = dict(ROLLOUT_FAKE_LOG=str(log), ROLLOUT_FAKE_FAIL=f"{read['id']}:3")
        run(base + ['--only', state['id'], read['id'], read2['id']], env)
        for it in (state, read, read2):
            assert R.pending(it, d / 'runs', d / 'data') == [], it['id']
        evs = events(log)
        rest = [e for e in evs if e['ev'] == 'restore']
        assert sum(e['site'] == site for e in rest) == 8 + 2, Counter(e['site'] for e in rest)  # 8 (state) + 1 + 1 retry (read)
        assert sum(e['site'] == 'shopping' for e in rest) == 1
        assert max_overlap(evs, lambda e: e['id'] == state['id']) == 1, 'state attempts must not overlap'
        assert max_overlap(evs, lambda e: e['id'] == read2['id']) >= 2, 'read attempts must run in parallel'
        for port in (8000, 8002):
            assert max_overlap(evs, lambda e: e['port'] == port) <= 3, 'slots per port'
        r = json.loads(R.rollout_path(state, 5, d / 'runs').read_text())
        assert r['seed'] == R.seed_of(state, 5) and r['restored_before'] and r['concurrency'] == 1 and r['server'] == 's5090'
        n_before = len(events(log))
        run(base + ['--only', state['id'], read['id'], read2['id']], env)  # resume: nothing left to do
        assert len(events(log)) == n_before, 'a finished attempt must not run again'

        # a hung attempt is killed after --timeout and counted missing; the run exits non-zero
        hang = next(it for it in mine if it['group'] == 'shopping_admin' and not it['state'])
        p = run(base + ['--only', hang['id'], '--timeout', '3'], dict(ROLLOUT_FAKE_LOG=str(log), ROLLOUT_FAKE_HANG=f"{hang['id']}:2"),
                check=False)
        assert p.returncode == 1, p.stdout[-2000:]
        assert R.pending(hang, d / 'runs', d / 'data') == [2]
        assert 'timeout' in (d / 'logs/web' / f"{hang['group']}_{hang['name']}_r2.log").read_text()

        # a failed restore stops that instance only; the item goes to the other set
        st2 = next(it for it in mine if it['group'] == 'reddit')
        run(base[:-7] + ['--sets', 'a', 'b', '--ports', '8000', '--slots', '4', '--only', st2['id']],
            dict(ROLLOUT_FAKE_LOG=str(log), ROLLOUT_FAKE_RESTORE_FAIL='reddit:a'))
        assert R.pending(st2, d / 'runs', d / 'data') == []
        assert all(json.loads(R.rollout_path(st2, k, d / 'runs').read_text())['site_set'] == 'b' for k in range(1, 9))
    print('scheduler ok')


def test_alf_and_report():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        log = d / 'fake.log'
        mine = R.owned('alfworld', ['r4090'])[:3]
        args = ['alf_worker', '--server', 'r4090', '--runs', str(d / 'runs'), '--data', str(d / 'data'), '--fake',
                '--fake_seconds', '0.05', '--port', '8004', '--claims', str(d / 'claims'), '--only', *[it['id'] for it in mine]]
        e = dict(os.environ, ROLLOUT_FAKE_LOG=str(log))
        ps = [subprocess.Popen([PY, str(ROOT / 'ver1/rollouts.py'), *args], env=e, stdout=subprocess.DEVNULL) for _ in range(3)]
        assert all(p.wait(timeout=300) == 0 for p in ps)
        c = Counter((x['id'], x['k']) for x in events(log) if x['ev'] == 'one')
        assert len(c) == 3 * 8 and set(c.values()) == {1}, 'every (game, k) exactly once'
        # a web item too, then export and report
        web = R.owned('webarena', ['r4090'])[:1]
        run(['run', '--server', 'r4090', '--runs', str(d / 'runs'), '--data', str(d / 'data'), '--logs', str(d / 'logs'),
             '--fake', '--fake_seconds', '0.05', '--sets', 'a', '--ports', '8000', '--only', web[0]['id']])
        a = subprocess.run([PY, str(ROOT / 'analysis/rollouts.py'), 'export', '--server', 'r4090', '--runs', str(d / 'runs'),
                            '--data', str(d / 'data')], capture_output=True, text=True, check=True)
        assert 'exported 4 instructions' in a.stdout, a.stdout
        obj = json.loads(gzip.open(R.export_path(web[0], d / 'data')).read())
        assert obj['n'] == 8 and 'axtree' not in json.dumps(obj) and obj['rollouts'][0]['steps'][0]['url'] == 'http://x/'
        assert R.pending(web[0], d / 'runs', d / 'data') == []
        rep = subprocess.run([PY, str(ROOT / 'analysis/rollouts.py'), 'report', '--runs', str(d / 'nothing'),
                              '--data', str(d / 'data'), '--json', str(d / 'rep.json')], capture_output=True, text=True, check=True)
        r = json.loads((d / 'rep.json').read_text())
        assert r['alfworld']['all']['instructions'] == 3 and r['webarena']['all']['instructions'] == 1
        assert sum(r['alfworld']['all']['hist'].values()) == 3
        st = subprocess.run([PY, str(ROOT / 'analysis/rollouts.py'), 'status', '--server', 'r4090', '--runs', str(d / 'runs'),
                             '--data', str(d / 'data')], capture_output=True, text=True, check=True)
        assert 'alfworld (r4090)' in st.stdout, st.stdout
    print('alf, export, report ok')


def test_pass_at_k():
    import importlib.util
    spec = importlib.util.spec_from_file_location('analysis_rollouts', ROOT / 'analysis/rollouts.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert abs(m.pass_at_k(8, 2, 1) - 0.25) < 1e-9
    assert m.pass_at_k(8, 0, 8) == 0.0 and m.pass_at_k(8, 1, 8) == 1.0
    assert abs(m.pass_at_k(8, 2, 2) - (1 - 15 / 28)) < 1e-9
    print('pass@k ok')


if __name__ == '__main__':
    test_assign()
    test_pass_at_k()
    test_scheduler()
    test_alf_and_report()
    print('all rollout tests passed')
