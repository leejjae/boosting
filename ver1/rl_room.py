"""Setting 2 boosting (specification_boosting_rl.md) per ALFWorld room, from rollouts shared with the baselines.

Data (data/alf_rollouts_pibar.json, `export`): per room the first 3 instructions of data/alfworld_room_demos.json
(pool[:3]), 8 attempts each, sampled from pi_bar with no demonstrations in the prompt. Every step keeps the admissible
commands, log pi_bar over them, the action and the observation, and the sampled thought that gave the action the
highest probability (for the baselines that read thoughts).

pi_bar(a | s, f) = (1/8) sum_j pi(a | s, f, z_j): z_j = 8 thoughts sampled at T = 0.7 for the prompt (seeded by the
prompt, cached), pi(. | ., z_j) the exact distribution over the admissible commands after '<z_j>\\nAction:'
(boost/think.py SampledThinkPolicy). The rollouts sampled their actions from pi_bar and stored it, so pi_bar is both the
sampling distribution and the denominator of rho (spec 2.1).

boost (per room): the table is the room's 24 attempts; A_i = r_i - mean of the 8 attempts at the same instruction (one
GRPO group per instruction). The spec as written: J = sum min(A rho, A clip(rho, 1 - eps, 1 + eps)), eps = 0.2; the B = 2
states with the largest |g_k(s)| shown with the sign of g; one feedback per round; alpha_k: J'(alpha) = 0 on [0, 1] by
bisection with the improvement check; alpha = 0 ends; K = 5. The weak learner is smoothed:
    h_k = log smooth(pi_bar(. | s, f_k)) - log smooth(pi_bar(. | s)),  smooth(p) = (1 - e) p + e / |A|,  e = 1/9
(without it, an action that no thought picks has pi_bar ~ e^-50 and h jumps by +-50 when one thought changes, which
stopped the line search at alpha ~ 0.01). rho, the gradient and J use pi_bar itself.

eval (per room, valid_unseen tasks of the room, the baselines' seeds and step budget): the action is sampled from
pi_K(a | s) = softmax(log pi_bar(a | s) + sum_k alpha_k h_k(s, a)), every h_k from 8 thoughts under the prompt with f_k.
Arm `pibar` is K = 0 (pi_bar alone, the ReAct form with sampled thoughts); arm `rl` uses this room's boosting result.

  python ver1/rl_room.py export                                   (s5090: from runs/rlspec/ts)
  BOOST_MODEL=qwen3-8b python ver1/rl_room.py boost --room kitchen --port 8004
  BOOST_MODEL=qwen3-8b python ver1/rl_room.py eval --room kitchen --arm rl --shard 0/2 --port 8004
  python ver1/rl_room.py report
Outputs: runs/rl_room/boost/<room>.json, runs/rl_room/eval/<arm>/<room>/task_XXXX.json
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('BOOST_MODEL', 'qwen3-8b')

ROLLOUTS = ROOT / 'data/alf_rollouts_pibar.json'
DEMOS = ROOT / 'data/alfworld_room_demos.json'
PLAN = ROOT / 'data/alfworld_valid_unseen_134.json'
ROOMS = ('kitchen', 'living_room', 'bedroom', 'bathroom')
N_INSTR, N_THOUGHTS, T_THOUGHT = 3, 8, 0.7
B, K_ROUNDS, EPS, H_EPS = 2, 5, 0.2, 1.0 / 9

HEAD = """You are studying attempts of a model at {nt} different tasks in the same kind of household environment ({room}), {n} attempts per task. In the situations below, an action marked MORE was taken in attempts that went better than the average attempt at the same task and should be chosen more often; an action marked LESS was taken in attempts that went worse than that average and should be chosen less often. Your note will be put in the model's prompt at EVERY step of NEW tasks in this kind of environment.

{steps}

Write ONE lesson that would make the model choose the MORE actions and avoid the LESS actions in situations like these, in exactly this format:
Situation: <a condition that can be checked from what is observed>
Action: <the kind of action to take>; <the kind of action not to take>
Evidence: <one line: how the environment responded in the attempts>
Rules:
- One lesson only. If the situations show different mistakes, write the one that is common to the most situations.
- Write it so that it applies to other tasks in this kind of environment: no object or receptacle numbers.
- Do not mention situation numbers or these attempts.
Output only the 3 lines."""


# ---- policy -------------------------------------------------------------------------------------------------------------
def make_policy(port, cache):
    from boost.envs import alfworld as A
    from boost.llm import LLM
    from boost.store import KV
    from boost.think import SampledThinkPolicy
    pol = SampledThinkPolicy(LLM.from_port(port, model=os.environ['BOOST_MODEL']), A, KV(cache) if cache else None,
                             workers=8, n=N_THOUGHTS, temperature=T_THOUGHT, seed=0)
    pol.eps = 0.0
    return A, pol


def per_thought(pol, state, cands, feedbacks=()):
    """(n x |cands|) log-probabilities after each of the n sampled thoughts (the cache keys of SampledThinkPolicy.raw),
    and the samples (lead, action)."""
    from boost.core import normalize
    from boost.store import sha
    cands = list(cands)
    smp = pol.samples(state, (), list(feedbacks))

    def one(t):
        r = pol._cached(sha('think_policy', pol.llm.model, t['sys'], t['user'], t['lead'], cands),
                        lambda: pol.llm.score_after(t['sys'], t['user'], t['lead'], [' ' + a for a in cands]))
        return normalize([x if x == x and x not in (float('inf'), float('-inf')) else -1e9 for x in r])
    return np.array(list(pol._pool.map(one, smp)), float), smp


def log_mean(lps):
    return np.logaddexp.reduce(lps, axis=0) - math.log(len(lps))


def log_smooth(lp, e=H_EPS):
    lp = np.asarray(lp, float)
    return np.log((1 - e) * np.exp(lp) + e / len(lp))


# ---- export (s5090 only) -----------------------------------------------------------------------------------------------
def cmd_export(args):
    """data/alf_rollouts_pibar.json from runs/rlspec/ts/roll (the pi_bar rollouts) and their thought caches (no LLM call)."""
    from boost.envs import alfworld as A
    from boost.store import KV
    from boost.think import SampledThinkPolicy
    src = ROOT / 'runs/rlspec/ts'
    kvs_all = {p: KV(p) for p in sorted(glob.glob(str(src / 'cache_roll_*.sqlite')))}
    order = [Path(f).stem for f in sorted(glob.glob(str(ROOT / 'runs/rlspec/table/*.json')))]  # rl_ts.py roll: part = index % 8
    kvs = []

    class Stub:
        model = 'qwen3-8b'

        def __getattr__(self, k):
            raise RuntimeError(f'cache miss ({k}): export reads the rollout caches only')

    pol = SampledThinkPolicy(Stub(), A, None, workers=8, n=N_THOUGHTS, temperature=T_THOUGHT, seed=0)

    def cached(key, fn):
        for kv in kvs:
            v = kv.get(key)
            if v is not None:
                return v
        return fn()
    pol._cached = cached
    pools = json.loads(DEMOS.read_text())['groups']
    out = dict(source='runs/rlspec/ts/roll (rl_ts.py roll, 2026-12-12)', model='qwen3-8b', demos_in_prompt=0,
               policy=f'pi_bar: mean over {N_THOUGHTS} thoughts at T = {T_THOUGHT}, exact action distribution after each; '
                      'actions sampled from pi_bar', n_attempts=8, max_steps=30, groups={})
    devs = []
    for room in ROOMS:
        rows = []
        for d in pools[room][:N_INSTR]:
            own = str(src / f"cache_roll_{order.index(d['id'].replace(':', '_')) % 8}of8.sqlite")
            kvs[:] = [kvs_all[own]] + [v for k, v in kvs_all.items() if k != own]
            r = json.loads((src / 'roll' / f"{d['id'].replace(':', '_')}.json").read_text())
            runs = []
            for run in r['runs']:
                hist, steps = [], []
                for s in run['steps']:
                    st = dict(init_obs=run['init_obs'], steps=list(hist), admissible=list(s['admissible']))
                    lps, smp = per_thought(pol, st, s['admissible'])
                    a = s['admissible'].index(s['action'])
                    lead = smp[int(np.argmax(lps[:, a]))]['lead']
                    think = lead[:-len('Action:')].strip() if lead.endswith('Action:') else lead.strip()
                    dev = float(np.max(np.abs(np.exp(log_mean(lps)) - np.exp(s["logp"]))))
                    devs.append(dev)
                    steps.append(dict(action=s['action'], observation=s['obs'], admissible=s['admissible'],
                                      logp=[round(x, 5) for x in s['logp']], think=think))
                    hist.append((s['action'], s['obs']))
                runs.append(dict(success=run['success'], steps=steps))
            rows.append(dict(id=d['id'], goal=r['goal'], task_type=r['task_type'], gamefile=r['gamefile'],
                             init_obs=r['runs'][0]['init_obs'], runs=runs))
            print(room, d['id'], 'successes', sum(x['success'] for x in runs), flush=True)
        out['groups'][room] = rows
    # the stored logp (what the actions were sampled from) is exported; the caches only pick the thought text
    print(f'pi_bar from the caches vs stored, {len(devs)} steps: max |diff| {max(devs):.2e}, '
          f'steps with |diff| > 1e-3: {sum(x > 1e-3 for x in devs)}')
    out['cache_check'] = dict(steps=len(devs), max_abs_diff=max(devs), steps_diff_gt_1e3=sum(x > 1e-3 for x in devs))
    ROLLOUTS.write_text(json.dumps(out))
    print('wrote', ROLLOUTS, f'{ROLLOUTS.stat().st_size / 1e6:.1f} MB')


def load_room(room):
    return json.loads(ROLLOUTS.read_text())['groups'][room]


# ---- table and objective -------------------------------------------------------------------------------------------------
class Table:
    def __init__(self, instrs):
        self.cells, succ, grp = [], [], []
        for g, ins in enumerate(instrs):
            for run in ins['runs']:
                i = len(succ)
                succ.append(float(run['success']))
                grp.append(g)
                hist = []
                for t, s in enumerate(run['steps']):
                    self.cells.append(dict(i=i, g=g, t=t, success=run['success'], init_obs=ins['init_obs'], steps=list(hist),
                                           admissible=s['admissible'], action=s['action'], obs=s['observation'], logp=s['logp']))
                    hist.append((s['action'], s['observation']))
        succ, grp = np.array(succ), np.array(grp)
        adv = np.array([succ[i] - succ[grp == grp[i]].mean() for i in range(len(succ))])
        self.adv_run, self.succ_run, self.grp_run = adv, succ, grp
        n, C = len(self.cells), max(len(c['admissible']) for c in self.cells)
        self.mask = np.zeros((n, C), bool)
        self.base = np.zeros((n, C))
        for j, c in enumerate(self.cells):
            self.mask[j, :len(c['logp'])] = True
            self.base[j, :len(c['logp'])] = c['logp']
        self.rows = np.arange(n)
        self.y = np.array([c['admissible'].index(c['action']) for c in self.cells])
        self.A = np.array([adv[c['i']] for c in self.cells])
        self.succ = np.array([c['success'] for c in self.cells])
        keys = {}
        self.sid = np.array([keys.setdefault(json.dumps([c['init_obs'], c['steps']]), len(keys)) for c in self.cells])
        self.visits = {int(s): len({self.cells[j]['i'] for j in np.where(self.sid == s)[0]}) for s in set(self.sid)}

    def logp(self, F):
        Fm = np.where(self.mask, F, -np.inf)
        m = Fm.max(1, keepdims=True)
        return np.where(self.mask, Fm - (m + np.log(np.exp(Fm - m).sum(1, keepdims=True))), -np.inf)

    def rho(self, F):
        return np.exp(self.logp(F)[self.rows, self.y] - self.base[self.rows, self.y])

    def active(self, rho):
        return ~(((self.A > 0) & (rho > 1 + EPS)) | ((self.A < 0) & (rho < 1 - EPS)))

    def J_cells(self, F):
        rho = self.rho(F)
        return np.minimum(self.A * rho, self.A * np.clip(rho, 1 - EPS, 1 + EPS))

    def J(self, F):
        return float(self.J_cells(F).sum())

    def weights(self, F):
        rho = self.rho(F)
        return self.A * rho * self.active(rho)

    def dJ(self, F, h):
        p = np.exp(self.logp(F))
        return float((self.weights(F) * (h[self.rows, self.y] - np.where(self.mask, p * h, 0.0).sum(1))).sum())

    def grad_states(self, F):
        p = np.exp(self.logp(F))
        g = -p
        g[self.rows, self.y] += 1.0
        gc = np.where(self.mask, self.weights(F)[:, None] * g, 0.0)
        out = collections.defaultdict(lambda: collections.defaultdict(float))
        for j, c in enumerate(self.cells):
            for b, name in enumerate(c['admissible']):
                out[int(self.sid[j])][name] += gc[j, b]
        return out, {s: sum(abs(v) for v in d.values()) for s, d in out.items()}

    def top1(self, F):
        return np.where(self.mask, F, -np.inf).argmax(1)


def line_search(T, F, h):
    grid = np.linspace(0, 1, 101)
    curve = np.array([T.J(F + a * h) for a in grid])
    peaks = int(sum(1 for i in range(1, 100) if curve[i] > curve[i - 1] and curve[i] >= curve[i + 1]) + (curve[100] > curve[99]))
    d0 = T.dJ(F, h)
    info = dict(dJ0=d0, J0=float(curve[0]), grid_argmax=float(grid[curve.argmax()]), grid_max=float(curve.max()), peaks=peaks)
    if d0 <= 0:
        return 0.0, dict(info, how='dJ(0)<=0')
    if T.dJ(F + h, h) >= 0:
        a, how = 1.0, 'dJ(1)>=0'
    else:
        lo, up = 0.0, 1.0
        for _ in range(20):
            mid = 0.5 * (lo + up)
            if T.dJ(F + mid * h, h) > 0:
                lo = mid
            else:
                up = mid
        a, how = 0.5 * (lo + up), 'bisection'
    halv = 0
    while a > 1e-6 and not T.J(F + a * h) > curve[0]:
        a, halv = a / 2, halv + 1
    return (a if a > 1e-6 else 0.0), dict(info, how=how, halvings=halv)


# ---- boosting ------------------------------------------------------------------------------------------------------------
def boost_room(room, instrs, pol, A_env, seed=0, workers=16, rounds=K_ROUNDS, log=print):
    from boost import writer
    from boost.models import parallel_map
    T = Table(instrs)
    cells, n = T.cells, len(T.cells)

    def teacher_h(text):
        def one(j):
            c = cells[j]
            st = dict(init_obs=c['init_obs'], steps=[tuple(x) for x in c['steps']], admissible=list(c['admissible']))
            lps, _ = per_thought(pol, st, c['admissible'], [text])
            return log_smooth(log_mean(lps)) - log_smooth(c['logp'])
        h = np.zeros_like(T.base)
        for j, row in enumerate(parallel_map(one, list(range(n)), workers)):
            h[j, :len(row)] = row
        return np.where(T.mask & np.isfinite(h), h, 0.0)

    p0 = np.exp(T.base) * T.mask
    rec = p0[T.rows, T.y]
    stage0 = dict(cells=n, states=len(T.visits), successes=[int(sum(r['success'] for r in ins['runs'])) for ins in instrs],
                  cells_signal=int((T.A != 0).sum()), rec_prob_gt_099=float((rec > .99).mean()),
                  rec_prob_signal_gt_099=float((rec[T.A != 0] > .99).mean()) if (T.A != 0).any() else None)
    log(f'{room}: {n} cells, successes {stage0["successes"]}, cells with A != 0: {stage0["cells_signal"]}')
    F = T.base.copy()
    texts, alphas, out_rounds = [], [], []
    for k in range(1, rounds + 1):
        gs, mag = T.grad_states(F)
        clipped = float((~T.active(T.rho(F)))[T.A != 0].mean()) if (T.A != 0).any() else 0.0
        if not mag or max(mag.values()) <= 1e-12:
            out_rounds.append(dict(k=k, stop='no state with a gradient', clipped=clipped))
            break
        order = sorted(mag, key=lambda s: (-mag[s], s))[:B]
        pk = np.exp(T.logp(F))
        shown, step_texts = [], []
        for q, s in enumerate(order, 1):
            js = np.where(T.sid == s)[0]
            c = cells[js[0]]
            taken = collections.OrderedDict()
            for j in js:
                v = taken.setdefault(cells[j]['action'], dict(resp=cells[j]['obs'], ns=0, nf=0))
                v['ns' if cells[j]['success'] else 'nf'] += 1
            lines = [f"- [{'MORE' if gs[s][a] > 0 else 'LESS'}] {a}   -> response: {' '.join(v['resp'].split())[:300]}"
                     for a, v in taken.items()]
            st = dict(init_obs=c['init_obs'], steps=[tuple(x) for x in c['steps']], admissible=list(c['admissible']))
            step_texts.append(f"### Situation {q}\n{A_env.situation(st)}\nACTIONS TAKEN HERE:\n" + '\n'.join(lines))
            shown.append(dict(sid=int(s), instr=instrs[c['g']]['id'], t=c['t'], mag=mag[s], share=mag[s] / sum(mag.values()),
                              trials=T.visits[int(s)],
                              actions={a: dict(g=gs[s][a], ns=v['ns'], nf=v['nf'], p_prev=float(pk[js[0], c['admissible'].index(a)]))
                                       for a, v in taken.items()}))
        prompt = HEAD.format(nt=len(instrs), room=room.replace('_', ' '), n=len(instrs[0]['runs']), steps='\n\n'.join(step_texts))
        text = ''
        for a in range(3):
            got, _ = writer.write_candidates(pol.llm, prompt, 1, 1.0, seed=seed + 1000 * k + a)
            text = got[0] if got else ''
            if text and writer.b2_well_formed(text):
                break
        if not text:
            out_rounds.append(dict(k=k, stop='no feedback written', clipped=clipped))
            break
        h = teacher_h(text)
        alpha, ls = line_search(T, F, h)
        dlt = T.J_cells(F + alpha * h) - T.J_cells(F)
        rho_a = T.rho(F + alpha * h)
        out_rounds.append(dict(k=k, shown=shown, prompt=prompt, text=text, alpha=alpha, ls=ls, clipped=clipped, J=T.J(F),
                               gain=float(dlt.sum()), cells_gain=int((dlt > 1e-9).sum()), cells_loss=int((dlt < -1e-9).sum()),
                               max_rho=float(rho_a.max()), min_rho=float(rho_a.min()),
                               h_abs_max=float(np.abs(h[T.mask]).max()), top1_changed=int((T.top1(F) != T.top1(F + alpha * h)).sum())))
        log(f"{room} round {k}: dJ(0) {ls['dJ0']:.3f}, alpha {alpha:.3f}, J {T.J(F):.3f} -> {T.J(F + alpha * h):.3f}, "
            f"clipped {clipped:.2f}, |h| max {np.abs(h[T.mask]).max():.1f}")
        if alpha <= 0:
            break
        F = F + alpha * h
        texts.append(text)
        alphas.append(alpha)
    return dict(room=room, instructions=[ins['id'] for ins in instrs], stage0=stage0, rounds=out_rounds, texts=texts,
                alphas=alphas, J_first=T.J(T.base), J_last=T.J(F), h_eps=H_EPS, eps=EPS, K=rounds, B=B)


def out_dir(args):
    return Path(args.out)


def cmd_boost(args):
    A, pol = make_policy(args.port, out_dir(args) / f'cache_boost_{args.room}.sqlite')
    dest = out_dir(args) / 'boost' / f'{args.room}.json'
    if dest.exists():
        print(dest, 'exists')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    res = boost_room(args.room, load_room(args.room), pol, A, args.seed, args.workers, args.rounds)
    res.update(elapsed_seconds=round(time.time() - started, 1), port=args.port)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(res))
    tmp.rename(dest)
    print(args.room, 'alphas', [round(a, 3) for a in res['alphas']], 'J %.3f -> %.3f' % (res['J_first'], res['J_last']), flush=True)


# ---- evaluation ----------------------------------------------------------------------------------------------------------
def cmd_eval(args):
    from boost.store import atomic_json, now
    sys.path.append(str(ROOT / 'ver1'))
    from baselines.run import task_list
    A, pol = make_policy(args.port, out_dir(args) / f"cache_eval_{args.arm}_{args.room}_{args.shard.replace('/', 'of')}.sqlite")
    texts, alphas = [], []
    if args.arm == 'rl':
        b = json.loads((out_dir(args) / 'boost' / f'{args.room}.json').read_text())
        texts, alphas = b['texts'], b['alphas']
    plan, rows, key = task_list('alfworld', args.room, 'valid_unseen_all', 'room_type')
    si, sn = map(int, args.shard.split('/'))
    rows = [r for j, r in enumerate(rows) if j % sn == si][:args.limit or None]
    dest_dir = out_dir(args) / 'eval' / args.arm / args.room
    dest_dir.mkdir(parents=True, exist_ok=True)
    fac = A.AlfFactory(split='eval_out_of_distribution')
    sets = [[]] + [[t] for t in texts]
    outer = ThreadPoolExecutor(max_workers=len(sets))
    for rec in rows:
        dest = dest_dir / f'task_{key(rec):04d}.json'
        if dest.exists():
            continue
        seed = plan['seed'] + rec['index'] * 101 + 1
        rng = np.random.default_rng(seed)
        random.seed(seed)
        env = fac.make(rec['gamefile'], step_limit=plan['max_steps'])
        started = time.time()
        try:
            init_obs, adm = env.reset()
            hist, steps = [], []
            while not env.done:
                st = dict(init_obs=init_obs, steps=list(hist), admissible=list(adm))
                res = list(outer.map(lambda fs: per_thought(pol, st, adm, fs), sets))
                base = log_mean(res[0][0])
                F = base.copy()
                for a_k, (lps, _) in zip(alphas, res[1:]):
                    F = F + a_k * (log_smooth(log_mean(lps)) - log_smooth(base))
                p = np.exp(F - F.max())
                p = p / p.sum()
                j = int(rng.choice(len(adm), p=p))
                obs, adm2 = env.step(adm[j])
                steps.append(dict(action=adm[j], observation=obs, p=float(p[j]), p_base=float(math.exp(base[j])),
                                  top=adm[int(np.argmax(p))]))
                hist.append((adm[j], obs))
                adm = adm2
            won = env.won
        finally:
            env.close()
        atomic_json(dest, dict(version='rl_room', env='alfworld', method=args.arm, group=args.room, index=rec['index'],
                               gamefile=rec['gamefile'], task_type=rec['task_type'], room_type=rec.get('room_type'), seed=seed,
                               success=bool(won), steps=steps, feedbacks=texts, alphas=alphas, model=pol.llm.model,
                               elapsed_seconds=round(time.time() - started, 1), completed_utc=now()))
        print(f"task {rec['index']} {rec['task_type']} arm={args.arm} success={won} steps={len(steps)}", flush=True)


# ---- report --------------------------------------------------------------------------------------------------------------
def cmd_report(args):
    d = out_dir(args)
    for room in ROOMS:
        f = d / 'boost' / f'{room}.json'
        if not f.exists():
            continue
        b = json.loads(f.read_text())
        s0 = b['stage0']
        print(f"{room:12s} successes {s0['successes']} cells {s0['cells']} (A != 0: {s0['cells_signal']}, rec prob > 0.99 there "
              f"{s0['rec_prob_signal_gt_099']}) | J {b['J_first']:.3f} -> {b['J_last']:.3f} | alphas {[round(a, 3) for a in b['alphas']]}")
        for r in b['rounds']:
            if 'ls' in r:
                print(f"    round {r['k']}: dJ0 {r['ls']['dJ0']:+.3f} alpha {r['alpha']:.3f} clipped {r['clipped']:.2f} "
                      f"cells +{r['cells_gain']}/-{r['cells_loss']} |h|max {r['h_abs_max']:.1f} :: {r['text'][:100]!r}")
            else:
                print(f"    round {r['k']}: {r['stop']}")
    plan = json.loads(PLAN.read_text())
    n_room = collections.Counter(t['room_type'] for t in plan['splits']['valid_unseen_all'])
    for arm_dir in sorted(glob.glob(str(d / 'eval' / '*'))):
        cells = []
        tot = [0, 0]
        for room in ROOMS:
            fs = glob.glob(f'{arm_dir}/{room}/task_*.json')
            s = sum(json.loads(Path(x).read_text())['success'] for x in fs)
            cells.append(f'{room} {s}/{len(fs)} (of {n_room[room]})')
            tot[0] += s
            tot[1] += len(fs)
        print(f"eval {Path(arm_dir).name:6s} {tot[0]}/{tot[1]} | " + ', '.join(cells))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('export')
    for name in ('boost', 'eval', 'report'):
        q = sub.add_parser(name)
        q.add_argument('--out', default=str(ROOT / 'runs/rl_room'))
        if name == 'report':
            continue
        q.add_argument('--room', required=True, choices=ROOMS)
        q.add_argument('--port', type=int, default=8004)
        q.add_argument('--seed', type=int, default=0)
        q.add_argument('--workers', type=int, default=16)
        if name == 'boost':
            q.add_argument('--rounds', type=int, default=K_ROUNDS)
        if name == 'eval':
            q.add_argument('--arm', required=True, choices=('pibar', 'rl'))
            q.add_argument('--shard', default='0/1')
            q.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    {'export': cmd_export, 'boost': cmd_boost, 'eval': cmd_eval, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
