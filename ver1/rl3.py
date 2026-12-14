"""rl3: RL boosting with repeated rollouts (GUIDE_rl3.md). ALFWorld, the thought-sampled actor of rl2.

Actor: pi_bar(a | s, f) = mean over n sampled thoughts (T = 0.7) of the exact action distribution after each thought
(boost/think.py SampledThinkPolicy via rl2.policies; n = 8 for our method). The action is sampled from the distribution.

Boosted policy (as rl2):  F(s, .) = log pi_bar(. | s) + sum_k alpha_k [log smooth(pi_bar(. | s, f_k)) - log smooth(pi_bar(. | s))],
pi_F = softmax F, smooth = mixing with the uniform distribution (rl_room.H_EPS = 1/9). One step costs n (1 + k) thoughts.

Training instructions: the 12 of data/alf_rollouts_pibar_v2.json (3 per room), 8 attempts each, the same ones in every
round. Round r = 1, 2, 3:
  roll   3 x 8 attempts sampled from the current policy. Round 1 is the stored pi_bar batch of rl2 (the same file,
         shared by every method). Each step stores the distribution it was sampled from (logp), pi_bar's (logp0), and
         the thought (the sampled thought of the base prompt that gave the taken action the highest probability).
  boost  on that batch only (rl_room.Table, base = the stored logp, clip EPS = 0.5): every instruction with mixed
         outcomes, in pool order: the teacher sees its 8 attempts (rl2.teacher_prompt), 3 candidate lessons, the one
         with the largest cosine to the gradient on the instruction's cells, alpha in [0, 1] by line search on the
         room's J; adopted if alpha > 0. At most one lesson per instruction and round (3 per room and round, the same
         cap in every room); an instruction without a lesson leaves its slot empty.
After round 3 one more batch is rolled out (round 4): it is only counted (training successes), nothing learns from it.

eval arms (valid_unseen, 134 tasks, the seeds of rl2 and the baselines): rl3 (pi_F with every adopted lesson, 8
thoughts), rl3_prompt (all lessons in ONE prompt, 1 thought), lora_grpo1 / lora_grpo8 (a served model, --model, no
lesson, 1 / 8 thoughts). The no-lesson controls are rl2's pibar1, pibar4 and rl_room's pibar (8), same seeds.

  BOOST_MODEL=qwen3-8b python ver1/rl3.py train --room kitchen --ports 8004 8006      (roll, boost x 3, then the counted batch)
  BOOST_MODEL=qwen3-8b python ver1/rl3.py roll --room kitchen --round 2 --policy lora --model lora_r1_kitchen --thoughts 1 --port 8004
  BOOST_MODEL=qwen3-8b python ver1/rl3.py eval --room kitchen --arm rl3 --shard 0/4 --port 8004
  python ver1/rl3.py report
Outputs: runs/rl3/roll/<policy>/<room>/r<round>/<instruction>_a<attempt>.json, runs/rl3/boost/<room>.json,
runs/rl3/eval/<arm>/<room>/task_XXXX.json
"""
import argparse
import collections
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl2  # noqa: E402
import rl_room as R  # noqa: E402

ROOMS = R.ROOMS
INSTRUCTIONS = rl2.ROLLOUTS  # the 12 training instructions (id, goal, task_type, gamefile) come from the rl2 file
ROLL1 = rl2.ROLLOUTS  # round 1: rl2's pi_bar batch (8 thoughts), shared by every method
ROUNDS = 3  # rounds that learn; round ROUNDS + 1 is rolled out and only counted
N_ATTEMPTS = 8
MAX_STEPS = 30
CANDS = 3
EPS = 0.5  # clip width of J (rl2: 0.2); set in rl_room before every use
LP_FLOOR = -50.0  # a log-probability below this (a scoring failure gives -1e9) is raised to it
N_THOUGHTS = 8
ARMS = dict(rl3=dict(form='ens', n=8), rl3_prompt=dict(form='prompt', n=1), lora_grpo1=dict(form='base', n=1),
            lora_grpo8=dict(form='base', n=8), pibar1=dict(form='base', n=1), pibar8=dict(form='base', n=8))


# ---- policy --------------------------------------------------------------------------------------------------------------
def policies(ports, cache, n=N_THOUGHTS, model=None, workers=32):
    """One SampledThinkPolicy with n thoughts per vLLM port, all on one cache file (rl2.policies)."""
    return rl2.policies(ports, cache, n, workers, model)


def _norm(lp):
    lp = np.maximum(np.asarray(lp, float), LP_FLOOR)
    m = lp.max()
    return lp - (m + math.log(np.exp(lp - m).sum()))


def thought_of(lps, smp, j):
    """The sampled thought that gave action j the highest probability ('' if there is none)."""
    lead = smp[int(np.argmax(lps[:, j]))]['lead'] if len(smp) else ''
    return (lead[:-len('Action:')] if lead.endswith('Action:') else lead).strip()


def step_dist(pol, st, adm, texts=(), alphas=(), form='ens', outer=None):
    """(log pi over adm, log pi_bar over adm or None, (lps, samples) of the base prompt or None) at a state.
    form: 'ens' = F with the lessons' alphas (rl2.step_dist), 'prompt' = all lessons in one prompt, 'base' = no lesson."""
    if form == 'prompt' and texts:
        lps, _ = R.per_thought(pol, st, adm, texts)
        return _norm(R.log_mean(lps)), None, None
    sets = [[]] + ([[t] for t in texts] if form == 'ens' else [])
    if outer is not None and len(sets) > 1:
        res = list(outer.map(lambda fs: R.per_thought(pol, st, adm, fs), sets))
    else:
        res = [R.per_thought(pol, st, adm, fs) for fs in sets]
    base = R.log_mean(res[0][0])
    F = base.copy()
    for a_k, (lps, _) in zip(alphas, res[1:]):
        F = F + a_k * (R.log_smooth(R.log_mean(lps)) - R.log_smooth(base))
    return _norm(F), _norm(base), res[0]


def run_episode(fac, pol, gamefile, seed, texts=(), alphas=(), form='ens', max_steps=MAX_STEPS, full=True):
    """(init_obs, won, steps): actions sampled from the policy. full: keep the admissible commands, both distributions
    and the thought of every step (training batches); otherwise the probability of the taken action only."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    env = fac.make(gamefile, step_limit=max_steps)
    outer = ThreadPoolExecutor(max_workers=1 + len(texts))
    try:
        init_obs, adm = env.reset()
        hist, steps = [], []
        while not env.done:
            st = dict(init_obs=init_obs, steps=list(hist), admissible=list(adm))
            lp, lp0, smp = step_dist(pol, st, adm, texts, alphas, form, outer)
            p = np.exp(lp)
            p = p / p.sum()
            j = int(rng.choice(len(adm), p=p))
            obs, adm2 = env.step(adm[j])
            row = dict(action=adm[j], observation=obs)
            if full:
                row.update(admissible=list(adm), logp=[round(float(x), 5) for x in lp], logp0=[round(float(x), 5) for x in lp0],
                           think=thought_of(smp[0], smp[1], j))
            else:
                row.update(p=float(p[j]), p_base=float(math.exp(lp0[j])) if lp0 is not None else None, top=adm[int(np.argmax(p))])
            steps.append(row)
            hist.append((adm[j], obs))
            adm = adm2
        return init_obs, bool(env.won), steps
    finally:
        env.close()
        outer.shutdown(wait=False)


# ---- batches -------------------------------------------------------------------------------------------------------------
def instructions(room):
    return [{k: ins[k] for k in ('id', 'goal', 'task_type', 'gamefile')}
            for ins in json.loads(INSTRUCTIONS.read_text())['groups'][room]]


def slug(instr_id):
    return instr_id.replace(':', '_')


def roll_dir(out, policy, room, r):
    return Path(out) / 'roll' / policy / room / f'r{r}'


def roll_seed(room, g, i, r):
    return 7_000_000 + 100_000 * r + 10_000 * ROOMS.index(room) + 100 * g + i


def boost_state(out, room):
    """The room's boosting record: dict(rounds=[...], texts, alphas, rounds_of, instr_of)."""
    p = Path(out) / 'boost' / f'{room}.json'
    return json.loads(p.read_text()) if p.exists() else dict(room=room, rounds=[], texts=[], alphas=[], rounds_of=[], instr_of=[])


def lessons(out, room, upto=10 ** 9):
    """(texts, alphas) adopted in rounds <= upto."""
    b = boost_state(out, room)
    keep = [i for i, k in enumerate(b['rounds_of']) if k <= upto]
    return [b['texts'][i] for i in keep], [b['alphas'][i] for i in keep]


def cmd_roll(args):
    """Attempts of the room's 3 instructions under a policy: ours (the lessons of the rounds before this one) or a
    served model (--model, e.g. a merged LoRA adapter; no lesson), with --thoughts sampled thoughts per step."""
    from boost.store import atomic_json, now
    dest_dir = roll_dir(args.out, args.policy, args.room, args.round)
    dest_dir.mkdir(parents=True, exist_ok=True)
    texts, alphas = lessons(args.out, args.room, args.round - 1) if args.policy == 'ours' else ([], [])
    jobs = [(g, ins, i) for g, ins in enumerate(instructions(args.room)) for i in range(N_ATTEMPTS)]
    si, sn = map(int, args.shard.split('/'))
    jobs = [j for q, j in enumerate(jobs) if q % sn == si][:args.limit or None]
    jobs = [(g, ins, i) for g, ins, i in jobs if not (dest_dir / f"{slug(ins['id'])}_a{i}.json").exists()]
    if not jobs:
        return
    A, pols = policies([args.port], dest_dir / f"cache_{args.shard.replace('/', 'of')}.sqlite", args.thoughts, args.model)
    pol = pols[0]
    fac = A.AlfFactory(split='eval_out_of_distribution')  # make() pins the game file, whatever the split
    for g, ins, i in jobs:
        seed = roll_seed(args.room, g, i, args.round)
        started, s0 = time.time(), rl2.llm_stats(pols)
        init_obs, won, steps = run_episode(fac, pol, ins['gamefile'], seed, texts, alphas, 'ens', MAX_STEPS)
        atomic_json(dest_dir / f"{slug(ins['id'])}_a{i}.json",
                    dict(version='rl3', room=args.room, round=args.round, policy=args.policy, instr=ins['id'], attempt=i,
                         seed=seed, goal=ins['goal'], task_type=ins['task_type'], gamefile=ins['gamefile'], init_obs=init_obs,
                         success=won, steps=steps, feedbacks=texts, alphas=alphas, model=pol.llm.model,
                         llm=rl2.stats_delta(rl2.llm_stats(pols), s0), elapsed_seconds=round(time.time() - started, 1),
                         completed_utc=now()))
        print(f"roll {args.policy} r{args.round} {ins['id']} attempt {i}: success={won} steps={len(steps)} "
              f"{time.time() - started:.0f}s", flush=True)


def read_batch(out, policy, room, r):
    """The batch of a round as rl_room.Table reads it ([dict(id, goal, task_type, gamefile, init_obs, runs)]), or None
    if an attempt is missing."""
    d = roll_dir(out, policy, room, r)
    rows = []
    for ins in instructions(room):
        runs = []
        for i in range(N_ATTEMPTS):
            p = d / f"{slug(ins['id'])}_a{i}.json"
            if not p.exists():
                return None
            a = json.loads(p.read_text())
            runs.append(dict(success=a['success'], steps=a['steps'], seed=a['seed']))
        rows.append(dict(ins, init_obs=a['init_obs'], runs=runs))
    return rows


def load_batch(out, policy, room, r):
    """Round 1 is the shared file (every method starts from the base actor's batch)."""
    if r == 1:
        return json.loads(ROLL1.read_text())['groups'][room]
    rows = read_batch(out, policy, room, r)
    assert rows is not None, f'batch {policy} {room} r{r} is not complete'
    return rows


def successes(instrs):
    return [int(sum(bool(run['success']) for run in ins['runs'])) for ins in instrs]


def cmd_batch(args):
    """A round's batch as one file (dict(groups={room: rows})), for ver1/lora_rl.py --rollouts."""
    rows = load_batch(args.out, args.policy, args.room, args.round)
    Path(args.dest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.dest).write_text(json.dumps(dict(groups={args.room: rows}, policy=args.policy, round=args.round)))
    print(args.dest, successes(rows))


# ---- boosting on one batch -----------------------------------------------------------------------------------------------
class _Writer:
    """What rl2.write_lessons needs of a policy: the LLM and a cache."""

    def __init__(self, pol):
        self.llm, self.kv = pol.llm, pol.kv

    def _cached(self, key, fn):
        hit = self.kv.get(key) if self.kv else None
        if hit is None:
            hit = fn()
            if self.kv:
                self.kv.put(key, hit)
        return hit


def make_table(instrs):
    """rl_room.Table of a batch (base = the distribution the actions were sampled from), each cell with the base actor's
    distribution logp0."""
    T = R.Table(instrs)
    flat = [s for ins in instrs for run in ins['runs'] for s in run['steps']]
    assert len(flat) == len(T.cells)
    for c, s in zip(T.cells, flat):
        c['logp0'] = np.asarray(s.get('logp0', s['logp']), float)
    return T


def h_of(pols, T, texts, idx, workers):
    """{text: h}, h = log smooth(pi_bar(. | s, f)) - log smooth(pi_bar(. | s)) on the cells idx (0 elsewhere)."""
    texts, idx = list(texts), list(idx)
    flat = [(t, j) for t in texts for j in idx]

    def one(job):
        t, j = job
        c = T.cells[j]
        st = dict(init_obs=c['init_obs'], steps=[tuple(x) for x in c['steps']], admissible=list(c['admissible']))
        lps, _ = R.per_thought(pols[j % len(pols)], st, c['admissible'], [t])
        return R.log_smooth(R.log_mean(lps)) - R.log_smooth(c['logp0'])
    if workers <= 1:
        rows = [one(x) for x in flat]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, flat))
    out = {t: np.zeros_like(T.base) for t in texts}
    for (t, j), h in zip(flat, rows):
        out[t][j, :len(h)] = h
    return {t: np.where(T.mask & np.isfinite(h), h, 0.0) for t, h in out.items()}


def boost_round(room, instrs, pols, r, notes=(), seed=0, workers=16, cands=CANDS, log=print):
    """One round on one batch: every instruction with mixed outcomes, in pool order, gets at most one lesson.
    notes: the lessons adopted in earlier rounds (shown to the teacher; they are already in the batch's policy).
    J uses the clip width EPS (rl_room reads R.EPS at call time; it is put back afterwards)."""
    old, R.EPS = R.EPS, EPS
    try:
        return _boost_round(room, instrs, pols, r, notes, seed, workers, cands, log)
    finally:
        R.EPS = old


def _boost_round(room, instrs, pols, r, notes, seed, workers, cands, log):
    T = make_table(instrs)
    grp = np.array([c['g'] for c in T.cells])
    signal = T.A != 0
    succ = successes(instrs)
    mixed = [g for g, ins in enumerate(instrs) if 0 < succ[g] < len(ins['runs'])]
    stage0 = dict(cells=len(T.cells), successes=succ, mixed=[instrs[g]['id'] for g in mixed], cells_signal=int(signal.sum()))
    log(f'{room} round {r}: {len(T.cells)} cells, successes {succ}, cells with A != 0: {stage0["cells_signal"]}')
    F = T.base.copy()
    accepted, steps = [], []
    writer = _Writer(pols[0])
    for g in mixed:
        t0, s0 = time.time(), rl2.llm_stats(pols)
        own = np.where(grp == g)[0]
        rest = np.where(signal & (grp != g))[0]
        prompt, pinfo = rl2.teacher_prompt(T, F, g, instrs[g], room, list(notes) + [a['text'] for a in accepted])
        st = dict(round=r, instr=instrs[g]['id'], prompt=prompt, prompt_info=pinfo, J=T.J(F), J_own=float(T.J_cells(F)[own].sum()),
                  clipped_own=float((~T.active(T.rho(F)))[own].mean()))
        cs = rl2.write_lessons(writer, prompt, cands, seed + 10000 * r + 100 * g) if pinfo['grad_max'] > 1e-12 else []
        cs = [c for c in cs if c['text'] not in notes]
        if not cs:
            steps.append(dict(st, stop='no gradient' if pinfo['grad_max'] <= 1e-12 else 'no lesson written',
                              seconds=round(time.time() - t0, 1)))
            log(f"{room} round {r} {instrs[g]['id']}: {steps[-1]['stop']}")
            continue
        hs = h_of(pols, T, [c['text'] for c in cs], own, workers)
        for c in cs:
            c['cos'], c['dJ0_own'] = rl2.cosine(T, F, hs[c['text']], own)
        best = max(range(len(cs)), key=lambda i: cs[i]['cos'])
        st.update(candidates=[{x: c[x] for x in ('text', 'seed', 'cos', 'dJ0_own')} for c in cs],
                  analyses=[c['raw'] for c in cs], chosen=best)
        if cs[best]['dJ0_own'] <= 0:
            steps.append(dict(st, stop='no candidate with a positive inner product', seconds=round(time.time() - t0, 1),
                              llm=rl2.stats_delta(rl2.llm_stats(pols), s0)))
            log(f"{room} round {r} {instrs[g]['id']}: cos {[round(c['cos'], 4) for c in cs]}, none kept")
            continue
        text = cs[best]['text']
        h = hs[text] + (h_of(pols, T, [text], rest, workers)[text] if len(rest) else 0.0)
        alpha, ls = R.line_search(T, F, h)
        dlt = T.J_cells(F + alpha * h) - T.J_cells(F)
        st.update(text=text, alpha=alpha, line_search=ls, gain=float(dlt.sum()), gain_own=float(dlt[own].sum()),
                  gain_by_instr={instrs[q]['id']: float(dlt[grp == q].sum()) for q in range(len(instrs))},
                  h_abs_max=float(np.abs(h[T.mask]).max()),
                  top1_changed=int((T.top1(F) != T.top1(F + alpha * h))[signal].sum()),
                  seconds=round(time.time() - t0, 1), llm=rl2.stats_delta(rl2.llm_stats(pols), s0))
        steps.append(st)
        log(f"{room} round {r} {instrs[g]['id']}: cos {[round(c['cos'], 4) for c in cs]} kept {best}, alpha {alpha:.3f}, "
            f"J {T.J(F):.3f} -> {T.J(F + alpha * h):.3f}, {st['seconds']:.0f}s")
        if alpha > 0:
            F = F + alpha * h
            accepted.append(dict(text=text, alpha=alpha, instr=instrs[g]['id']))
    return dict(round=r, stage0=stage0, steps=steps, accepted=accepted, J_first=T.J(T.base), J_last=T.J(F), eps=EPS)


def save_state(out, room, b):
    from boost.store import atomic_json
    p = Path(out) / 'boost' / f'{room}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(p, b)


def cmd_boost(args):
    b = boost_state(args.out, args.room)
    if any(x['round'] == args.round for x in b['rounds']):
        print(f'{args.room} round {args.round}: already boosted')
        return
    assert len(b['rounds']) == args.round - 1, f"{args.room}: round {len(b['rounds']) + 1} comes first"
    instrs = load_batch(args.out, 'ours', args.room, args.round)
    _, pols = policies(args.ports, Path(args.out) / f'cache_boost_{args.room}.sqlite')
    started, s0 = time.time(), rl2.llm_stats(pols)
    res = boost_round(args.room, instrs, pols, args.round, b['texts'], args.seed, args.workers)
    res.update(seconds=round(time.time() - started, 1), llm=rl2.stats_delta(rl2.llm_stats(pols), s0), ports=args.ports,
               model=pols[0].llm.model)
    b['rounds'].append(res)
    for a in res['accepted']:
        b['texts'].append(a['text'])
        b['alphas'].append(a['alpha'])
        b['rounds_of'].append(args.round)
        b['instr_of'].append(a['instr'])
    save_state(args.out, args.room, b)
    print(f"{args.room} round {args.round}: adopted {len(res['accepted'])}, alphas {[round(a['alpha'], 3) for a in res['accepted']]}, "
          f"{res['seconds']:.0f}s", flush=True)


def roll_all(args, policy, r, model=None):
    """The round's 24 attempts in args.procs processes over args.ports; seconds it took (0 if they were there)."""
    if read_batch(args.out, policy, args.room, r) is not None:
        return 0.0
    logs = Path(args.out) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    started, procs = time.time(), []
    for s in range(args.procs):
        cmd = [sys.executable, str(Path(__file__).resolve()), 'roll', '--out', str(args.out), '--room', args.room, '--round', str(r),
               '--policy', policy, '--shard', f'{s}/{args.procs}', '--port', str(args.ports[s % len(args.ports)])]
        if model:
            cmd += ['--model', model]
        procs.append(subprocess.Popen(cmd, stdout=open(logs / f'roll_{policy}_{args.room}_r{r}_{s}.log', 'a'), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    assert not any(codes) and read_batch(args.out, policy, args.room, r) is not None, \
        f'roll {policy} {args.room} r{r} failed (exit codes {codes}; see {logs})'
    return round(time.time() - started, 1)


def cmd_train(args):
    """Rounds 1 .. ROUNDS: the batch (round 1: the shared file), then boosting on it; then the counted batch. Resumes."""
    assert ROLL1.exists(), f'{ROLL1} is missing'
    from boost.store import atomic_json
    tpath = Path(args.out) / 'boost' / f'{args.room}_train.json'
    times = json.loads(tpath.read_text()) if tpath.exists() else dict(room=args.room, rounds={})
    for r in range(1, ROUNDS + 2):
        t = times['rounds'].setdefault(str(r), {})
        if r > 1:
            t['roll_seconds'] = t.get('roll_seconds', 0.0) + roll_all(args, 'ours', r)
        t['successes'] = successes(load_batch(args.out, 'ours', args.room, r))
        if r <= ROUNDS and not any(x['round'] == r for x in boost_state(args.out, args.room)['rounds']):
            t0 = time.time()
            cmd_boost(argparse.Namespace(out=args.out, room=args.room, round=r, ports=args.ports, seed=args.seed, workers=args.workers))
            t['boost_seconds'] = round(time.time() - t0, 1)
        tpath.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(tpath, times)
        print(f"{args.room} round {r}: training successes {t['successes']} (of {N_ATTEMPTS} each)", flush=True)


# ---- evaluation ----------------------------------------------------------------------------------------------------------
def cmd_eval(args):
    from boost.store import atomic_json, now
    from baselines.run import task_list
    spec = ARMS[args.arm]
    form = spec['form']
    texts, alphas = lessons(args.out, args.room) if form in ('ens', 'prompt') else ([], [])
    plan, rows, key = task_list('alfworld', args.room, 'valid_unseen_all', 'room_type')
    si, sn = map(int, args.shard.split('/'))
    rows = [r for j, r in enumerate(rows) if j % sn == si][:args.limit or None]
    dest_dir = Path(args.out) / 'eval' / args.arm / args.room
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for r in rows if not (dest_dir / f'task_{key(r):04d}.json').exists()]
    if not rows:
        return
    A, pols = policies([args.port], Path(args.out) / f"cache_eval_{args.arm}_{args.room}_{args.shard.replace('/', 'of')}.sqlite",
                       spec['n'], args.model)
    pol = pols[0]
    fac = A.AlfFactory(split='eval_out_of_distribution')
    for rec in rows:
        seed = plan['seed'] + rec['index'] * 101 + 1
        started, s0 = time.time(), rl2.llm_stats(pols)
        _, won, steps = run_episode(fac, pol, rec['gamefile'], seed, texts, alphas, form, plan['max_steps'], full=False)
        atomic_json(dest_dir / f'task_{key(rec):04d}.json',
                    dict(version='rl3', env='alfworld', method=args.arm, group=args.room, index=rec['index'],
                         gamefile=rec['gamefile'], task_type=rec['task_type'], room_type=rec.get('room_type'), seed=seed,
                         success=won, steps=steps, feedbacks=texts, alphas=alphas, form=form, thoughts=spec['n'], model=pol.llm.model,
                         llm=rl2.stats_delta(rl2.llm_stats(pols), s0), elapsed_seconds=round(time.time() - started, 1),
                         completed_utc=now()))
        print(f"task {rec['index']} {rec['task_type']} arm={args.arm} success={won} steps={len(steps)}", flush=True)


def cmd_report(args):
    out = Path(args.out)
    for room in ROOMS:
        b = boost_state(out, room)
        tp = out / 'boost' / f'{room}_train.json'
        if tp.exists():
            t = json.loads(tp.read_text())['rounds']
            print(f"{room}: training successes by round " + ' -> '.join(str(t[k].get('successes')) for k in sorted(t, key=int)))
        for x in b['rounds']:
            for st in x['steps']:
                if 'alpha' in st:
                    print(f"  round {x['round']} {st['instr']}: cos {[round(c['cos'], 3) for c in st['candidates']]} alpha {st['alpha']:.3f} "
                          f"gain {st['gain']:+.3f} | {st['text'].splitlines()[0][:110]}")
                else:
                    print(f"  round {x['round']} {st['instr']}: {st['stop']}")
    arms = sorted(p.name for p in (out / 'eval').glob('*')) if (out / 'eval').exists() else []
    res = {a: {json.loads(f.read_text())['index']: json.loads(f.read_text())['success'] for f in (out / 'eval' / a).glob('*/task_*.json')}
           for a in arms}
    for a in arms:
        line = f'{a}: {sum(res[a].values())}/{len(res[a])}'
        if a != 'score0' and 'score0' in res:
            both = [i for i in res[a] if i in res['score0']]
            up = sum(res[a][i] and not res['score0'][i] for i in both)
            down = sum(res['score0'][i] and not res[a][i] for i in both)
            line += f' (against score0 on {len(both)} tasks: +{up} -{down})'
        print(line)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)

    def common(q, room=True):
        q.add_argument('--out', default=str(ROOT / 'runs/rl3'))
        if room:
            q.add_argument('--room', required=True, choices=ROOMS)
        return q
    q = common(sub.add_parser('roll'))
    q.add_argument('--round', type=int, required=True)
    q.add_argument('--policy', default='ours', help="ours | a name for a served model's batches (with --model)")
    q.add_argument('--thoughts', type=int, default=N_THOUGHTS, help='sampled thoughts per step (LoRA: 1)')
    q.add_argument('--model', default=None, help='served model name (default: BOOST_MODEL)')
    q.add_argument('--shard', default='0/1')
    q.add_argument('--port', type=int, default=8004)
    q.add_argument('--limit', type=int, default=0)
    q = common(sub.add_parser('eval'))
    q.add_argument('--arm', required=True, choices=sorted(ARMS))
    q.add_argument('--model', default=None)
    q.add_argument('--shard', default='0/1')
    q.add_argument('--port', type=int, default=8004)
    q.add_argument('--limit', type=int, default=0)
    q = common(sub.add_parser('batch'))
    q.add_argument('--round', type=int, required=True)
    q.add_argument('--policy', required=True)
    q.add_argument('--dest', required=True)
    q = common(sub.add_parser('boost'))
    q.add_argument('--round', type=int, required=True)
    q.add_argument('--ports', type=int, nargs='+', default=[8004, 8006])
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--workers', type=int, default=16)
    q = common(sub.add_parser('train'))
    q.add_argument('--ports', type=int, nargs='+', default=[8004, 8006])
    q.add_argument('--procs', type=int, default=4, help='processes of one batch of rollouts')
    q.add_argument('--seed', type=int, default=0)
    q.add_argument('--workers', type=int, default=16)
    common(sub.add_parser('report'), room=False)
    a = p.parse_args()
    dict(roll=cmd_roll, batch=cmd_batch, boost=cmd_boost, train=cmd_train, eval=cmd_eval,
         report=cmd_report)[a.cmd](a)


if __name__ == '__main__':
    main()
