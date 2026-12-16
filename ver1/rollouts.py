"""Rollouts on the instructions of the expert-demonstration pools: K = 8 attempts per instruction, to see how many of
the 8 succeed (finished; scripts/run_b2lr.sh still uses `restore`). The evaluation sets (WebArena-Lite, ALFWorld valid_unseen) are never touched.

  WebArena  data/webarena_demos.json      71 non-Lite tasks (per site: shopping 24, shopping_admin 19, gitlab 18,
                                          reddit 10), Qwen3-32B-AWQ (BOOST_MODEL=qwen3-32b), venvs/webarena
  ALFWorld  data/alfworld_room_demos.json 52 train games (13 per room), Qwen3-8B (BOOST_MODEL=qwen3-8b), venvs/jitrl

Agent: the ReAct actor of the baselines (baselines/actors.py WebReAct / AlfReAct) with no demonstrations and no guide,
T = 0.7, max 30 steps. Attempt k (1..8) of instruction j has seed 42 + j * 101 + k (j = the WebArena task id, or the
position of the ALFWorld game in ALF_ORDER); step t of it asks vLLM with seed seed * 1000 + t. Only the official
evaluator (WebArena) / the game (ALFWorld) decides success; nothing of it reaches the agent.

Assignment: assign() is a fixed function of the pool files, so every server computes the same split and the result
files of two servers never collide (git merges without conflicts). All attempts of one instruction run on one server.
`--owners` lets a server take the not yet finished instructions of other servers (after a git pull).

WebArena on one server (`run`): one worker per site instance (container set x site). A database-changing task
(program_html) runs its attempts one after another, each on a freshly restored site; any other task gets one restore
and its attempts run at the same time on that instance. A semaphore per vLLM port bounds the attempts in flight.
Every attempt and every restore is a subprocess (common.load_env is process-wide; a hung browser can be killed).
ALFWorld (`alf_worker`): no restore; long-lived worker processes claim (game, k) through mkdir in a claims folder.

  python ver1/rollouts.py assign
  python ver1/rollouts.py run --server s5090 --sets a b c --ports 8000 8002          (venvs/webarena)
  python ver1/rollouts.py alf_worker --server b3090 --port 8004 --claims logs/rollouts/b3090/alf_claims  (venvs/jitrl)
Outputs: runs/rollouts/{webarena,alfworld}/<group>/<name>_r<k>.json (full trajectory), <name>_r<k>.error.json.
"""
import argparse
import collections
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SERVERS = ('s5090', 'a3090', 'b3090', 'r4090')
WEB_WEIGHTS = {'s5090': 0.35, 'a3090': 0.30, 'b3090': 0.20, 'r4090': 0.15}
ALF_WEIGHTS = {'b3090': 2.0, 'r4090': 1.0}  # by the number of 8B servers (4 and 2)
K = 8
SEED = 42
MAX_STEPS = 30
TEMPERATURE = 0.7
WEB_DEMOS = ROOT / 'data/webarena_demos.json'
ALF_DEMOS = ROOT / 'data/alfworld_room_demos.json'
WEB_SITES = ('shopping', 'shopping_admin', 'gitlab', 'reddit')
ALF_ROOMS = ('kitchen', 'living_room', 'bedroom', 'bathroom')
RUNS = ROOT / 'runs/rollouts'
DATA = ROOT / 'data/rollouts'


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S+00:00', time.gmtime())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(tmp, path)


def git_commit():
    try:
        return subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ---- instructions ------------------------------------------------------------------------------------------------------
def web_items(path=WEB_DEMOS):
    """[item] in site order, database-changing tasks first within a site (they take longest: one restore per attempt)."""
    groups = json.loads(Path(path).read_text())['groups']
    out = []
    for site in WEB_SITES:
        rows = [dict(env='webarena', id=d['id'], num=d['task_id'], group=site, name=f"task_{d['task_id']:04d}",
                     goal=d['goal'], state='program_html' in d['eval_types'], eval_types=d['eval_types'],
                     expert_steps=d['n_steps'], expert_actions=[s['action'] for s in d['steps']],
                     demonstrator=d.get('demonstrator'), source=d.get('source'))
                for d in groups.get(site, [])]
        out += [r for r in rows if r['state']] + [r for r in rows if not r['state']]
    return out


def alf_items(path=ALF_DEMOS):
    """[item] in room order, pool order within a room; num = position in this list (the seed's j)."""
    groups = json.loads(Path(path).read_text())['groups']
    out = []
    for room in ALF_ROOMS:
        for i, d in enumerate(groups.get(room, [])):
            out.append(dict(env='alfworld', id=d['id'], num=len(out), group=room, name=f'demo_{i:02d}', goal=d['goal'],
                            state=False, task_type=d['task_type'], gamefile=d['gamefile'], role=d.get('role'),
                            expert_steps=d['n_steps'], expert_actions=[s['action'] for s in d['steps']]))
    return out


def items(env):
    return web_items() if env == 'webarena' else alf_items()


def assign(env, its=None):
    """{item id: server}: smooth weighted round-robin over the item order (one sequence over all groups)."""
    weights = WEB_WEIGHTS if env == 'webarena' else ALF_WEIGHTS
    total = sum(weights.values())
    cur = {s: 0.0 for s in weights}
    out = {}
    for it in (its if its is not None else items(env)):
        for s in weights:
            cur[s] += weights[s]
        best = max(weights, key=lambda s: (cur[s], -SERVERS.index(s)))
        cur[best] -= total
        out[it['id']] = best
    return out


def seed_of(it, k):
    return SEED + it['num'] * 101 + k


def rollout_path(it, k, runs=RUNS):
    return Path(runs) / it['env'] / it['group'] / f"{it['name']}_r{k}.json"


def error_path(it, k, runs=RUNS):
    return Path(runs) / it['env'] / it['group'] / f"{it['name']}_r{k}.error.json"


def export_path(it, data=DATA):
    return Path(data) / f"{it['env']}_demo" / it['group'] / f"{it['name']}.json.gz"


def pending(it, runs=RUNS, data=DATA):
    """Attempts of the item that have no result yet (an exported item is finished on some server)."""
    if export_path(it, data).exists():
        return []
    return [k for k in range(1, K + 1) if not rollout_path(it, k, runs).exists()]


def find(env, ident):
    for it in items(env):
        if it['id'] == ident or str(it['num']) == str(ident) or it['name'] == ident:
            return it
    raise SystemExit(f'no {env} item {ident}')


# ---- one attempt ---------------------------------------------------------------------------------------------------------
def one_web(it, k, args):
    from baselines.actors import WebReAct
    from boost.envs import webarena as W
    from boost.llm import LLM
    work = Path(args.work).resolve() if args.work else Path.cwd()
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)  # the jitrl-release judge writes prompts.txt into the cwd
    runner = W.Runner(args.port, args.site_set, out_dir=work)  # the evaluator's configs_<set>/ under this attempt's folder
    llm = LLM.from_port(args.port)
    actor = WebReAct(W, llm, [], TEMPERATURE)
    actor.start()
    seed = seed_of(it, k)
    random.seed(seed)
    ctr = {'t': 0}

    def act(state):
        ctr['t'] += 1
        return actor.act(state, '', seed * 1000 + ctr['t'])

    started = time.time()
    res = runner.run('full', it['num'], seed, act, max_steps=MAX_STEPS)
    return dict(elapsed_seconds=round(time.time() - started, 1), model=llm.model,
                llm_stats=dict(llm.stats), **res)


def alf_episode(fac, actor, it, k):
    from boost.envs import alfworld as A
    seed = seed_of(it, k)
    random.seed(seed)
    env = fac.make(it['gamefile'], step_limit=MAX_STEPS)
    started = time.time()
    try:
        init_obs, adm = env.reset()
        state = dict(init_obs=init_obs, steps=[], admissible=adm)
        steps, t = [], 0
        while not env.done:
            t += 1
            action, info = actor.act(state, '', seed * 1000 + t)
            obs, adm = env.step(action)
            steps.append(dict(action=action, observation=obs, **info))
            state = dict(init_obs=init_obs, steps=state['steps'] + [(action, obs)], admissible=adm)
        won = env.won  # never shown to the agent
    finally:
        env.close()
    return dict(init_obs=init_obs, goal_text=A.goal_of(init_obs), success=bool(won), steps=steps,
                stop_reason='won' if won else ('max_steps' if len(steps) >= MAX_STEPS else 'done'),
                elapsed_seconds=round(time.time() - started, 1), model=actor.llm.model)


def record(it, k, args, res, concurrency=None, restored=None):
    head = {key: it[key] for key in ('env', 'id', 'num', 'group', 'name', 'goal', 'expert_steps') if key in it}
    for key in ('eval_types', 'task_type', 'gamefile'):
        if key in it:
            head[key] = it[key]
    return dict(head, k=k, seed=seed_of(it, k), agent='react_nodemo', temperature=TEMPERATURE, max_steps=MAX_STEPS,
                server=args.server, site_set=getattr(args, 'site_set', None), port=args.port, git=git_commit(), concurrency=concurrency, restored_before=restored,
                completed_utc=now(), **res)


def fake_result(it, k, args):
    """--fake: no LLM, no site; a deterministic outcome after --fake_seconds (scheduling tests)."""
    log = os.environ.get('ROLLOUT_FAKE_LOG')

    def ev(name):
        if log:
            with open(log, 'a') as f:
                f.write(json.dumps(dict(ev=name, id=it['id'], k=k, set=getattr(args, 'site_set', None), port=args.port,
                                        t=time.time())) + '\n')
    ev('start')
    time.sleep(float(args.fake_seconds))
    ev('one')
    if os.environ.get('ROLLOUT_FAKE_FAIL') == f"{it['id']}:{k}":
        marker = Path(os.environ['ROLLOUT_FAKE_LOG'] + f".failed_{it['num']}_{k}")
        if not marker.exists():  # fail once, then succeed
            marker.write_text('x')
            raise RuntimeError('fake failure')
    if os.environ.get('ROLLOUT_FAKE_HANG') == f"{it['id']}:{k}":
        time.sleep(3600)
    ok = (it['num'] * 7 + k * 3) % 5 < 2
    steps = [dict(action='click(\'1\')', think='t', raw='Think: t\nAction: click(\'1\')',
                  state=dict(url='http://x/', title='T', axtree='[1] link'), next_url='http://x/', error='')] * 3
    if it['env'] == 'alfworld':
        steps = [dict(action='look', observation='You see a room.', think='t', raw='Think: t\nAction: look')] * 3
    return dict(success=ok, steps=steps, stop_reason='message', verdict='fake', final_message='', elapsed_seconds=0.1,
                model='fake')


def cmd_one(args):
    it = find(args.env, args.id)
    dest = rollout_path(it, args.k, args.runs)
    if dest.exists():
        print(f'exists: {dest}')
        return
    try:
        res = fake_result(it, args.k, args) if args.fake else one_web(it, args.k, args)
    except Exception as e:  # noqa: BLE001
        atomic_json(error_path(it, args.k, args.runs), dict(id=it['id'], k=args.k, error=f'{type(e).__name__}: {e}',
                                                           server=args.server, completed_utc=now()))
        raise
    atomic_json(dest, record(it, args.k, args, res, args.concurrency, args.restored))
    print(f"{it['id']} r{args.k} success={res['success']} steps={len(res['steps'])} stop={res.get('stop_reason')}", flush=True)


def cmd_restore(args):
    if args.fake:
        time.sleep(float(args.fake_seconds))
        log = os.environ.get('ROLLOUT_FAKE_LOG')
        if log:
            with open(log, 'a') as f:
                f.write(json.dumps(dict(ev='restore', site=args.site, set=args.site_set, t=time.time())) + '\n')
        if os.environ.get('ROLLOUT_FAKE_RESTORE_FAIL') == f'{args.site}:{args.site_set}':
            raise SystemExit('fake restore failure')
        return
    from boost.envs import webarena as W
    W.setup(args.port, args.site_set)
    secs = W.restore_site(args.site, args.site_set, log=lambda m: print(m, flush=True))
    print(f'restored {args.site} set {args.site_set} in {secs}s', flush=True)


# ---- WebArena scheduler --------------------------------------------------------------------------------------------------
class Scheduler:
    def __init__(self, args, its):
        self.args = args
        self.logs = Path(args.logs)
        (self.logs / 'web').mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.queues = {s: collections.deque(it for it in its if it['group'] == s) for s in WEB_SITES}
        self.sems = {p: threading.BoundedSemaphore(args.slots) for p in args.ports}
        self.busy = collections.Counter()
        self._stop = set()
        self.failed = []
        self.started = time.time()

    def say(self, msg):
        line = f"[{time.strftime('%F %T')}] {msg}"
        with self.lock:
            print(line, flush=True)
            with open(self.logs / 'progress.txt', 'a') as f:
                f.write(line + '\n')

    def _py(self, *argv):
        cmd = [sys.executable, str(ROOT / 'ver1/rollouts.py'), *argv, '--server', self.args.server,
               '--runs', str(self.args.runs)]
        if self.args.fake:
            cmd += ['--fake', '--fake_seconds', str(self.args.fake_seconds)]
        return cmd

    def _call(self, cmd, log, cwd, timeout):
        with open(log, 'a') as f:
            f.write(f"\n=== {time.strftime('%F %T')} {' '.join(cmd)}\n")
            f.flush()
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return proc.wait(timeout=timeout) == 0
            except subprocess.TimeoutExpired:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, sig)
                    except ProcessLookupError:
                        break
                    try:
                        proc.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                f.write(f'\n=== timeout after {timeout}s: killed\n')
                return False

    def restore(self, site, site_set, port):
        if self.args.skip_restore:
            return True
        ok = self._call(self._py('restore', '--site', site, '--site_set', site_set, '--port', str(port)),
                        self.logs / 'web' / f'restore_{site}_{site_set}.log', ROOT, self.args.restore_timeout)
        if not ok:
            self.say(f'FAILED restore {site} set {site_set} (see {self.logs}/web/restore_{site}_{site_set}.log)')
        return ok

    def attempt(self, it, k, site_set, port, concurrency, restored):
        """One attempt in a subprocess; True if its result file exists afterwards."""
        work = Path(self.args.runs) / '_work' / f"{site_set}_{it['group']}_{it['name']}_r{k}"
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        cmd = self._py('one', '--env', 'webarena', '--id', it['id'], '--k', str(k), '--site_set', site_set,
                       '--port', str(port), '--work', str(work), '--concurrency', str(concurrency))
        if restored:
            cmd.append('--restored')
        with self.sems[port]:
            t0 = time.time()
            self._call(cmd, self.logs / 'web' / f"{it['group']}_{it['name']}_r{k}.log", work, self.args.timeout)
        ok = rollout_path(it, k, self.args.runs).exists()
        if ok:
            shutil.rmtree(work, ignore_errors=True)
            r = json.loads(rollout_path(it, k, self.args.runs).read_text())
            self.say(f"done  {it['id']} r{k} set {site_set} :{port} success={r['success']} steps={len(r['steps'])} "
                     f"{time.time() - t0:.0f}s")
        else:
            self.say(f"FAILED {it['id']} r{k} set {site_set} :{port} (see {self.logs}/web/{it['group']}_{it['name']}_r{k}.log)")
        return ok

    def run_item(self, it, site_set, port):
        """False if the instance must stop (a restore failed); the item then goes back to the queue."""
        ks = pending(it, self.args.runs, self.args.data)
        if not ks:
            return True
        if it['state']:
            for k in ks:
                for tries in (1, 2):
                    if not self.restore(it['group'], site_set, port):
                        return False
                    if self.attempt(it, k, site_set, port, 1, True):
                        break
                    if tries == 2:
                        self.failed.append((it['id'], k))
            return True
        todo = ks
        for tries in (1, 2):
            if not self.restore(it['group'], site_set, port):
                return False
            res = {}
            ths = [threading.Thread(target=lambda k=k: res.__setitem__(k, self.attempt(it, k, site_set, port, len(todo), True)))
                   for k in todo]
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            todo = [k for k in todo if not res.get(k)]
            if not todo:
                break
        self.failed += [(it['id'], k) for k in todo]
        return True

    def worker(self, site, site_set, port):
        while True:
            with self.lock:
                if not self.queues[site]:
                    if not self.busy[site]:  # nothing can come back to the queue
                        return
                    it = None
                else:
                    it = self.queues[site].popleft()
                    self.busy[site] += 1
            if it is None:  # another instance may still hand its item back (failed restore)
                time.sleep(5 if not self.args.fake else 0.2)
                continue
            try:
                self.work_on(it, site, site_set, port)
                if (site, site_set) in self._stop:
                    return
            finally:
                with self.lock:
                    self.busy[site] -= 1

    def work_on(self, it, site, site_set, port):
        if not pending(it, self.args.runs, self.args.data):
            return
        self.say(f"start {it['id']} ({'state' if it['state'] else 'read'}) set {site_set} :{port} "
                 f"pending {len(pending(it, self.args.runs, self.args.data))}")
        if not self.run_item(it, site_set, port):
            with self.lock:
                self.queues[site].appendleft(it)
                self._stop.add((site, site_set))
            self.say(f'instance {site} set {site_set} stopped after a failed restore')

    def run(self):
        instances = [(site, s) for s in self.args.sets for site in WEB_SITES if self.queues[site]]
        n = sum(len(pending(it, self.args.runs, self.args.data)) for q in self.queues.values() for it in q)
        self.say(f"=== web rollouts {self.args.server}: {sum(len(q) for q in self.queues.values())} instructions, "
                 f"{n} attempts pending, sets {' '.join(self.args.sets)}, ports {' '.join(map(str, self.args.ports))}, "
                 f"slots/port {self.args.slots} (git {git_commit()})")
        ths = []
        for i, (site, s) in enumerate(instances):
            port = self.args.ports[i % len(self.args.ports)]
            t = threading.Thread(target=self.worker, args=(site, s, port), daemon=True)
            t.start()
            ths.append(t)
        for t in ths:
            t.join()
        left = [(it['id'], len(pending(it, self.args.runs, self.args.data))) for q in self.queues.values() for it in q]
        missing = sum(len(pending(it, self.args.runs, self.args.data)) for it in self.all_items)
        self.say(f"web rollouts {self.args.server}: {missing} attempts missing, failed twice: {self.failed or 'none'}"
                 f"{', not started: ' + str(left) if left else ''} ({(time.time() - self.started) / 60:.0f} min)")
        return missing == 0


def owned(env, owners, its=None):
    its = its if its is not None else items(env)
    a = assign(env, its)
    return [it for it in its if a[it['id']] in owners]


def cmd_run(args):
    its = owned('webarena', args.owners or [args.server])
    if args.only:
        its = [it for it in its if it['id'] in args.only]
    sch = Scheduler(args, its)
    sch.all_items = its
    if args.k_only:  # smoke: only these attempt numbers
        global K
        K = max(args.k_only)
    ok = sch.run()
    sys.exit(0 if ok else 1)


# ---- ALFWorld worker -----------------------------------------------------------------------------------------------------
def cmd_alf_worker(args):
    its = owned('alfworld', args.owners or [args.server])
    if args.only:
        its = [it for it in its if it['id'] in args.only]
    ks = args.k_only or list(range(1, K + 1))
    claims = Path(args.claims)
    claims.mkdir(parents=True, exist_ok=True)
    fac = actor = None
    if not args.fake:
        from baselines.actors import AlfReAct
        from boost.envs import alfworld as A
        from boost.llm import LLM
        fac = A.AlfFactory(split='train')
        actor = AlfReAct(A, LLM.from_port(args.port), [], TEMPERATURE)
    for it in its:
        for k in ks:
            if export_path(it, args.data).exists() or rollout_path(it, k, args.runs).exists():
                continue
            try:
                os.mkdir(claims / f"{it['group']}_{it['name']}_r{k}")  # atomic: one worker takes it
            except FileExistsError:
                continue
            res = None
            for tries in (1, 2):
                try:
                    res = fake_result(it, k, args) if args.fake else alf_episode(fac, actor, it, k)
                    break
                except Exception as e:  # noqa: BLE001
                    print(f"[error] {it['id']} r{k} try {tries}: {type(e).__name__}: {e}", flush=True)
                    if tries == 2:
                        atomic_json(error_path(it, k, args.runs), dict(id=it['id'], k=k, error=f'{type(e).__name__}: {e}',
                                                                       server=args.server, completed_utc=now()))
            if res is None:
                continue
            atomic_json(rollout_path(it, k, args.runs), record(it, k, args, res, args.concurrency))
            print(f"[{time.strftime('%F %T')}] {it['id']} r{k} success={res['success']} steps={len(res['steps'])} "
                  f"{res['elapsed_seconds']:.0f}s", flush=True)


# ---- assign --------------------------------------------------------------------------------------------------------------
def cmd_assign(args):
    for env in ('webarena', 'alfworld'):
        its = items(env)
        a = assign(env, its)
        print(f'{env}: {len(its)} instructions x {K} = {len(its) * K} attempts')
        for s in SERVERS:
            mine = [it for it in its if a[it['id']] == s]
            if not mine:
                continue
            by = collections.Counter(it['group'] for it in mine)
            st = sum(it['state'] for it in mine)
            print(f"  {s}: {len(mine):3d} instructions ({len(mine) * K} attempts)"
                  + (f', state {st}' if env == 'webarena' else '') + '  ' + ' '.join(f'{g} {n}' for g, n in by.items()))
        if args.list:
            for it in its:
                print(f"    {a[it['id']]:6s} {it['id']:20s} {'state' if it['state'] else ''}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(q):
        q.add_argument('--server', default='s5090', choices=SERVERS)
        q.add_argument('--runs', type=Path, default=RUNS)
        q.add_argument('--data', type=Path, default=DATA)
        q.add_argument('--fake', action='store_true', help='no LLM, no site (tests)')
        q.add_argument('--fake_seconds', type=float, default=0.2)

    a = sub.add_parser('assign')
    a.add_argument('--list', action='store_true')
    o = sub.add_parser('one')
    common(o)
    o.add_argument('--env', default='webarena', choices=('webarena',))
    o.add_argument('--id', required=True)
    o.add_argument('--k', type=int, required=True)
    o.add_argument('--site_set', default='a')
    o.add_argument('--port', type=int, default=8000)
    o.add_argument('--work', type=Path, default=None)
    o.add_argument('--concurrency', type=int, default=None)
    o.add_argument('--restored', action='store_true')
    r = sub.add_parser('restore')
    common(r)
    r.add_argument('--site', required=True, choices=WEB_SITES)
    r.add_argument('--site_set', required=True)
    r.add_argument('--port', type=int, default=8000)
    w = sub.add_parser('run')
    common(w)
    w.add_argument('--sets', nargs='+', required=True)
    w.add_argument('--ports', nargs='+', type=int, required=True)
    w.add_argument('--slots', type=int, default=6, help='attempts in flight per vLLM port')
    w.add_argument('--owners', nargs='+', choices=SERVERS, default=None, help='take these servers\' instructions')
    w.add_argument('--only', nargs='+', default=None, help='smoke: these item ids only')
    w.add_argument('--k_only', nargs='+', type=int, default=None, help='smoke: these attempt numbers only')
    w.add_argument('--timeout', type=float, default=2400, help='seconds per attempt')
    w.add_argument('--restore_timeout', type=float, default=2400)
    w.add_argument('--skip_restore', action='store_true')
    w.add_argument('--logs', type=Path, required=True)
    f = sub.add_parser('alf_worker')
    common(f)
    f.add_argument('--port', type=int, required=True)
    f.add_argument('--claims', type=Path, required=True)
    f.add_argument('--owners', nargs='+', choices=SERVERS, default=None)
    f.add_argument('--only', nargs='+', default=None)
    f.add_argument('--k_only', nargs='+', type=int, default=None)
    f.add_argument('--concurrency', type=int, default=None)
    args = p.parse_args()
    if hasattr(args, 'runs'):
        args.runs = args.runs.resolve()
        args.data = args.data.resolve()
    {'assign': cmd_assign, 'one': cmd_one, 'restore': cmd_restore, 'run': cmd_run, 'alf_worker': cmd_alf_worker}[args.cmd](args)


if __name__ == '__main__':
    main()
