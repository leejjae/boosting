"""rl2: Setting 2 boosting with one feedback per instruction (finished; ver1/rl3.py builds on it, GUIDE_rl3.md). ALFWorld, rollouts only.

Data (data/alf_rollouts_pibar_v2.json, `export`): per room 3 train instructions x 8 attempts sampled from pi_bar, every
instruction with at least one success: the first instruction with a success, in pool order, of each of the room's 3 task
types (data/alfworld_room_demos.json). Only the kitchen differs from data/alf_rollouts_pibar.json (ver1/rl_room.py).

boost (per room, ROUNDS rounds; in each round every instruction in pool order whose 8 outcomes are not all the same):
  1. the gradient of the clipped objective J at the current F, on the room's table (rl_room.Table; A_i = r_i - mean of
     the 8 attempts at the same instruction);
  2. the teacher sees ALL 8 attempts of the instruction with their outcomes; every step carries the sign of the
     state-action gradient ([MORE] / [LESS], "!" when large) and a SPLIT line where the attempts took different actions;
  3. `cands` candidate lessons (same prompt, different seeds);
  4. h_c = log smooth(pi_bar_f) - log smooth(pi_bar) on the instruction's cells for every candidate; the candidate with
     the largest cosine <G, h_c> / (|G| |h_c|) there is kept (G = the gradient, h_c centred under pi); none if all <= 0;
  5. h of the kept candidate on the other cells with A != 0; alpha by line search (rl_room.line_search) on the room's J
     (scope 'room') or on the instruction's own J (scope 'own'); both are logged; alpha = 0 drops the lesson;
  6. F <- F + alpha h; the next instruction starts from the new F.

Variants: main (3 candidates, room J, 8 thoughts for the feedback policy), t4 (4 thoughts), c1 (1 candidate, no
selection), own (alpha from the instruction's own J). The base pi_bar of the table is always the stored one (8 thoughts,
the distribution the rollouts were sampled from).

eval arms (valid_unseen, the baselines' seeds): a variant's pi_F (main, t4, c1, own), main_r1 (round-1 lessons only),
main_prompt (all lessons of main in ONE prompt, one sampled thought), pibar<n> (no lesson, n thoughts), lora_grpo<n>
(pi_bar form with the room's LoRA adapter served by vLLM, ver1/lora_rl.py).

  python ver1/rl2.py export                                             (s5090: from runs/rlspec/ts, no LLM call)
  BOOST_MODEL=qwen3-8b python ver1/rl2.py boost --room kitchen --variant main --ports 8004 8006
  BOOST_MODEL=qwen3-8b python ver1/rl2.py eval --room kitchen --arm main --shard 0/4 --port 8004
  python ver1/rl2.py report
Outputs: runs/rl2/boost/<variant>/<room>.json, runs/rl2/eval/<arm>/<room>/task_XXXX.json
"""
import argparse
import collections
import glob
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'ver1'))
os.environ.setdefault('BOOST_MODEL', 'qwen3-8b')
import rl_room as R  # noqa: E402

ROLLOUTS = ROOT / 'data/alf_rollouts_pibar_v2.json'
ROOMS = R.ROOMS
PICKS = dict(kitchen=(1, 3, 10), living_room=(0, 1, 2), bedroom=(0, 1, 2), bathroom=(0, 1, 2))  # pool positions
ROUNDS = 2
VARIANTS = dict(main=dict(cands=3, scope='room', n=8), t4=dict(cands=3, scope='room', n=4),
                c1=dict(cands=1, scope='room', n=8), own=dict(cands=3, scope='own', n=8))
ARMS = dict(main=dict(variant='main', n=8), t4=dict(variant='t4', n=4), c1=dict(variant='c1', n=8),
            own=dict(variant='own', n=8), main_r1=dict(variant='main', n=8, rounds=1),
            main_prompt=dict(variant='main', n=1, form='prompt'),
            pibar1=dict(n=1), pibar4=dict(n=4), pibar8=dict(n=8),
            lora_grpo1=dict(n=1, lora='grpo'), lora_grpo8=dict(n=8, lora='grpo'))
MARK_MIN, MARK_STRONG = 0.1, 0.5  # a step is marked from 10 % of the instruction's largest |gradient|, "!" from 50 %
PROMPT_CHARS = 90000  # the teacher's prompt stays under ~25k tokens (the 8B server has a 32,768 token window)
NULL_SHUFFLES = 300

PROMPT = """You are studying {n} attempts of a model at the same task in a household environment ({room}).
{ns} attempts SUCCEEDED and {nf} FAILED (the task was not completed within {max_steps} steps).

TASK: {goal}
START: {init_obs}

Each step shows the action the model chose and the environment's response. Marks compare the attempts:
  [MORE] choosing this action here went with success: the model should choose it more often
  [LESS] choosing this action here went with failure: the model should choose it less often
  "!" after a mark means the difference is large. A step without a mark does not separate success from failure.
Where the attempts split, a SPLIT line says how many attempts took each action there and how many of them succeeded.

{attempts}

NOTES ALREADY IN THE MODEL'S PROMPT (do not repeat them):
{notes}

Write two parts.
Analysis: 3 to 5 sentences. What did the successful attempts do that the failed attempts did not? Where did the failed attempts go wrong, and what did they keep doing instead?
Lesson: ONE rule that would make the model act like the successful attempts at that point, in exactly this format:
Situation: <when the rule applies; something the model can check from what it has observed and done so far>
Action: <the kind of action to take>; <the kind of action to avoid>
Evidence: <one line: how the environment responded when each was done>

Rules for the lesson:
- One rule only: the one that accounts for the most marks. Other differences are handled later.
- It will be put in the model's prompt at EVERY step of NEW tasks in this kind of environment. It must make sense for a task with other objects: no object or receptacle numbers.
- Do not mention attempts, marks or this analysis."""


def load_room(room, path=ROLLOUTS):
    return json.loads(Path(path).read_text())['groups'][room]


# ---- export (s5090 only) -----------------------------------------------------------------------------------------------
def cmd_export(args):
    """data/alf_rollouts_pibar_v2.json from runs/rlspec/ts/roll and its thought caches, as rl_room.cmd_export (no LLM
    call); the instructions are PICKS instead of pool[:3]."""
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

    pol = SampledThinkPolicy(Stub(), A, None, workers=8, n=R.N_THOUGHTS, temperature=R.T_THOUGHT, seed=0)

    def cached(key, fn):
        for kv in kvs:
            v = kv.get(key)
            if v is not None:
                return v
        return fn()
    pol._cached = cached
    pools = json.loads(R.DEMOS.read_text())['groups']
    out = dict(source='runs/rlspec/ts/roll (rl_ts.py roll, 2026-12-12)', model='qwen3-8b', demos_in_prompt=0,
               policy=f'pi_bar: mean over {R.N_THOUGHTS} thoughts at T = {R.T_THOUGHT}, exact action distribution after each; '
                      'actions sampled from pi_bar', n_attempts=8, max_steps=30,
               rule='per room: the first instruction with >= 1 success of 8, in pool order, of each task type of pool[:3]',
               picks={r: list(v) for r, v in PICKS.items()}, groups={})
    devs = []
    for room in ROOMS:
        rows = []
        types = [pools[room][i]['task_type'] for i in range(R.N_INSTR)]
        for pos in PICKS[room]:
            d = pools[room][pos]
            name = d['id'].replace(':', '_')
            own = str(src / f'cache_roll_{order.index(name) % 8}of8.sqlite')
            kvs[:] = [kvs_all[own]] + [v for k, v in kvs_all.items() if k != own]
            r = json.loads((src / 'roll' / f'{name}.json').read_text())
            runs = []
            for run in r['runs']:
                hist, steps = [], []
                for s in run['steps']:
                    st = dict(init_obs=run['init_obs'], steps=list(hist), admissible=list(s['admissible']))
                    lps, smp = R.per_thought(pol, st, s['admissible'])
                    a = s['admissible'].index(s['action'])
                    lead = smp[int(np.argmax(lps[:, a]))]['lead']
                    think = lead[:-len('Action:')].strip() if lead.endswith('Action:') else lead.strip()
                    devs.append(float(np.max(np.abs(np.exp(R.log_mean(lps)) - np.exp(s['logp'])))))
                    steps.append(dict(action=s['action'], observation=s['obs'], admissible=s['admissible'],
                                      logp=[round(x, 5) for x in s['logp']], think=think))
                    hist.append((s['action'], s['obs']))
                runs.append(dict(success=run['success'], steps=steps))
            n_succ = sum(x['success'] for x in runs)
            assert n_succ >= 1, (room, d['id'], 'no success')
            assert d['task_type'] in types, (room, d['id'], d['task_type'])
            rows.append(dict(id=d['id'], pool_position=pos, goal=r['goal'], task_type=r['task_type'], gamefile=r['gamefile'],
                             init_obs=r['runs'][0]['init_obs'], runs=runs))
            print(room, d['id'], d['task_type'], 'successes', n_succ, flush=True)
        assert sorted(x['task_type'] for x in rows) == sorted(types), (room, 'task types differ from pool[:3]')
        out['groups'][room] = rows
    print(f'pi_bar from the caches vs stored, {len(devs)} steps: max |diff| {max(devs):.2e}, '
          f'steps with |diff| > 1e-3: {sum(x > 1e-3 for x in devs)}')
    out['cache_check'] = dict(steps=len(devs), max_abs_diff=max(devs), steps_diff_gt_1e3=sum(x > 1e-3 for x in devs))
    ROLLOUTS.write_text(json.dumps(out))
    print('wrote', ROLLOUTS, f'{ROLLOUTS.stat().st_size / 1e6:.1f} MB')


# ---- policies -------------------------------------------------------------------------------------------------------------
def policies(ports, cache, n, workers=32, model=None):
    """One SampledThinkPolicy with n thoughts per vLLM port, all on one cache file. n = 1 is one sampled thought."""
    from boost.envs import alfworld as A
    from boost.llm import LLM
    from boost.store import KV
    from boost.think import SampledThinkPolicy
    kv = KV(cache) if cache else None
    out = []
    for p in ports:
        pol = SampledThinkPolicy(LLM.from_port(p, model=model or os.environ['BOOST_MODEL']), A, kv, workers=workers,
                                 n=max(n, 2), temperature=R.T_THOUGHT, seed=0)
        pol.n, pol.eps = n, 0.0
        out.append(pol)
    return A, out


def llm_stats(pols):
    keys = ('chat_calls', 'chat_prompt_tokens', 'chat_completion_tokens', 'requests', 'sequences', 'prompt_tokens', 'cached_tokens')
    seen, tot = set(), collections.Counter()
    for pol in pols:
        if id(pol.llm) in seen:
            continue
        seen.add(id(pol.llm))
        for k in keys:
            tot[k] += int(getattr(pol.llm, 'stats', {}).get(k, 0))
    return dict(tot)


def stats_delta(after, before):
    return {k: after.get(k, 0) - before.get(k, 0) for k in after}


# ---- the teacher's view ------------------------------------------------------------------------------------------------
def _short(text, chars):
    t = ' '.join(str(text).split())
    return t if len(t) <= chars else t[:chars] + ' ...'


def teacher_prompt(T, F, g, instr, room, notes=(), max_steps=30, obs_chars=200):
    """(prompt, info) for instruction g: its 8 attempts in full. A step's mark is the sign of the gradient of J at
    (state, taken action), summed over the attempts that visit the state (rl_room.Table.grad_states)."""
    gs, _ = T.grad_states(F)
    rows = [j for j, c in enumerate(T.cells) if c['g'] == g]
    val = {j: gs[int(T.sid[j])][T.cells[j]['action']] for j in rows}
    vmax = max((abs(v) for v in val.values()), default=0.0)
    by_state = collections.defaultdict(lambda: collections.OrderedDict())
    for j in rows:
        d = by_state[int(T.sid[j])].setdefault(T.cells[j]['action'], [0, 0])
        d[0] += 1
        d[1] += int(bool(T.cells[j]['success']))
    marks = collections.Counter()

    def mark(j):
        v = val[j]
        if vmax <= 1e-12 or abs(v) < MARK_MIN * vmax:
            return ''
        m = ('MORE' if v > 0 else 'LESS') + ('!' if abs(v) >= MARK_STRONG * vmax else '')
        marks[m] += 1
        return f'[{m}] '

    def render(chars):
        marks.clear()
        blocks = []
        runs = collections.defaultdict(list)
        for j in rows:
            runs[T.cells[j]['i']].append(j)
        for q, (i, js) in enumerate(sorted(runs.items()), 1):
            ok = bool(T.cells[js[0]]['success'])
            lines = [f"### Attempt {q}: {'SUCCESS in' if ok else 'FAILED after'} {len(js)} steps"]
            for j in js:
                c = T.cells[j]
                lines.append(f"{c['t'] + 1}. {mark(j)}{c['action']} -> {_short(c['obs'], chars)}")
                split = by_state[int(T.sid[j])]
                if len(split) > 1:
                    lines.append('   SPLIT: ' + ' | '.join(f"{a}: {n} attempt{'s' if n > 1 else ''}, {s} succeeded"
                                                          for a, (n, s) in split.items()))
            blocks.append('\n'.join(lines))
        succ = [bool(T.cells[js[0]]['success']) for js in runs.values()]
        return PROMPT.format(n=len(runs), room=room.replace('_', ' '), ns=sum(succ), nf=len(succ) - sum(succ),
                             max_steps=max_steps, goal=instr.get('goal') or '', init_obs=' '.join(instr['init_obs'].split()),
                             attempts='\n\n'.join(blocks),
                             notes='\n\n'.join(n.strip() for n in notes) if notes else 'none')
    chars = obs_chars
    prompt = render(chars)
    while len(prompt) > PROMPT_CHARS and chars > 40:
        chars = max(40, chars // 2)
        prompt = render(chars)
    info = dict(cells=len(rows), marks=dict(marks), split_states=sum(len(v) > 1 for v in by_state.values()),
                grad_max=vmax, obs_chars=chars, prompt_chars=len(prompt))
    return prompt, info


LESSON_RE = re.compile(r'^[\s*#>\-]*situation\s*:', re.I | re.M)


def lesson_of(text):
    """The 3 lines Situation / Action / Evidence of a teacher output ('' if they are not there)."""
    from boost import writer
    ms = list(LESSON_RE.finditer(text or ''))
    if not ms:
        return ''
    lines = [re.sub(r'^[\s*#>\-]+', '', ln).replace('**', '').strip() for ln in text[ms[-1].start():].splitlines()]
    lines = [ln for ln in lines if ln][:3]
    out = '\n'.join(lines)
    return out if writer.b2_well_formed(out) else ''


def write_lessons(pol, prompt, n, seed, tries=3, max_tokens=700):
    """Up to n distinct well-formed lessons: candidate c is the first well-formed output of seeds seed + 10 c + try."""
    from boost.store import sha
    out = []
    for c in range(n):
        got = ''
        for t in range(tries):
            s = seed + 10 * c + t
            raw = pol._cached(sha('rl2_teacher', pol.llm.model, prompt, max_tokens, s),
                              lambda: pol.llm.chat('', prompt, n=1, temperature=1.0, max_tokens=max_tokens, seed=s))
            got = lesson_of(raw[0] if raw else '')
            if got:
                break
        if got and got not in [x['text'] for x in out]:
            out.append(dict(text=got, seed=s, raw=raw[0]))
    return out


# ---- weak learners and their scores ---------------------------------------------------------------------------------------
def h_of(pols, T, jobs, workers):
    """{text: h} with h computed on the listed cells only (0 elsewhere). jobs: [(text, [cell index])]."""
    flat = [(text, j) for text, idx in jobs for j in idx]

    def one(job):
        text, j = job
        c = T.cells[j]
        st = dict(init_obs=c['init_obs'], steps=[tuple(x) for x in c['steps']], admissible=list(c['admissible']))
        lps, _ = R.per_thought(pols[j % len(pols)], st, c['admissible'], [text])
        return R.log_smooth(R.log_mean(lps)) - R.log_smooth(c['logp'])
    if workers <= 1:
        rows = [one(x) for x in flat]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(one, flat))
    out = {text: np.zeros_like(T.base) for text, _ in jobs}
    for (text, j), row in zip(flat, rows):
        out[text][j, :len(row)] = row
    return {text: np.where(T.mask & np.isfinite(h), h, 0.0) for text, h in out.items()}


def cosine(T, F, h, rows):
    """(cosine, <G, h>) on the cells `rows`: G = the gradient of J in the scores F, h centred under pi (G's rows sum to 0)."""
    p = np.where(T.mask, np.exp(T.logp(F)), 0.0)
    g = -p.copy()
    g[T.rows, T.y] += 1.0
    G = np.where(T.mask, T.weights(F)[:, None] * g, 0.0)[rows]
    hc = np.where(T.mask, h - (p * h).sum(1, keepdims=True), 0.0)[rows]
    num = float((G * hc).sum())
    return num / (float(np.linalg.norm(G) * np.linalg.norm(hc)) + 1e-12), num


def null_p(T, F, h, gain, n=NULL_SHUFFLES, seed=0):
    """P(gain of the line search >= `gain`) when the 8 outcomes of every instruction are shuffled over its attempts
    (h fixed): how often labels that say nothing about the attempts give this much."""
    rng = np.random.default_rng(seed)
    A0, idx = T.A.copy(), np.array([c['i'] for c in T.cells])
    succ0, grp, gains = T.succ_run, T.grp_run, []
    try:
        for _ in range(n):
            succ = succ0.copy()
            for g in set(grp.tolist()):
                m = np.where(grp == g)[0]
                succ[m] = rng.permutation(succ0[m])
            adv = np.array([succ[i] - succ[grp == grp[i]].mean() for i in range(len(succ))])
            T.A = adv[idx]
            a, _ = R.line_search(T, F, h)
            gains.append(T.J(F + a * h) - T.J(F))
    finally:
        T.A = A0
    return float((np.array(gains) >= gain - 1e-9).mean())


# ---- boosting ------------------------------------------------------------------------------------------------------------
def boost_room(room, instrs, pols, cfg, seed=0, workers=32, rounds=ROUNDS, max_instr=None, log=print):
    T = R.Table(instrs)
    grp = np.array([c['g'] for c in T.cells])
    signal = T.A != 0
    succ = [int(sum(r['success'] for r in ins['runs'])) for ins in instrs]
    mixed = [g for g, ins in enumerate(instrs) if 0 < succ[g] < len(ins['runs'])][:max_instr]
    rec = (np.exp(T.base) * T.mask)[T.rows, T.y]
    stage0 = dict(cells=len(T.cells), successes=succ, mixed=[instrs[g]['id'] for g in mixed], cells_signal=int(signal.sum()),
                  rec_prob_signal_gt_099=float((rec[signal] > .99).mean()) if signal.any() else None)
    log(f'{room}: {len(T.cells)} cells, successes {succ}, cells with A != 0: {stage0["cells_signal"]}')
    F = T.base.copy()
    accepted, steps = [], []
    for k in range(1, rounds + 1):
        for g in mixed:
            t0, s0 = time.time(), llm_stats(pols)
            own = np.where(grp == g)[0]
            rest = np.where(signal & (grp != g))[0]
            clipped = float((~T.active(T.rho(F)))[own].mean())
            prompt, pinfo = teacher_prompt(T, F, g, instrs[g], room, [a['text'] for a in accepted])
            st = dict(k=k, instr=instrs[g]['id'], prompt=prompt, prompt_info=pinfo, clipped_own=clipped, J=T.J(F),
                      J_own=float(T.J_cells(F)[own].sum()))
            cands = write_lessons(pols[0], prompt, cfg['cands'], seed + 10000 * k + 100 * g) if pinfo['grad_max'] > 1e-12 else []
            if not cands:
                steps.append(dict(st, stop='no gradient' if pinfo['grad_max'] <= 1e-12 else 'no lesson written',
                                  seconds=round(time.time() - t0, 1)))
                log(f"{room} round {k} {instrs[g]['id']}: {steps[-1]['stop']}")
                continue
            hs = h_of(pols, T, [(c['text'], own.tolist()) for c in cands], workers)
            for c in cands:
                c['cos'], c['dJ0_own'] = cosine(T, F, hs[c['text']], own)
            best = max(range(len(cands)), key=lambda i: cands[i]['cos'])
            st.update(candidates=[{x: c[x] for x in ('text', 'seed', 'cos', 'dJ0_own')} for c in cands],
                      analyses=[c['raw'] for c in cands], chosen=best, cell_evals=len(cands) * len(own))
            if cands[best]['dJ0_own'] <= 0:
                steps.append(dict(st, stop='no candidate with a positive inner product', seconds=round(time.time() - t0, 1),
                                  llm=stats_delta(llm_stats(pols), s0)))
                log(f"{room} round {k} {instrs[g]['id']}: cos {[round(c['cos'], 4) for c in cands]}, none kept")
                continue
            text = cands[best]['text']
            h_own = hs[text]
            h = h_own + h_of(pols, T, [(text, rest.tolist())], workers)[text] if len(rest) else h_own
            a_room, ls_room = R.line_search(T, F, h)
            a_own, ls_own = R.line_search(T, F, h_own)
            alpha, h_used = (a_room, h) if cfg['scope'] == 'room' else (a_own, h_own)
            dlt = T.J_cells(F + alpha * h) - T.J_cells(F)
            gain_scope = T.J(F + alpha * h_used) - T.J(F)
            st.update(text=text, alpha=alpha, alpha_room=a_room, alpha_own=a_own, ls_room=ls_room, ls_own=ls_own,
                      gain=float(dlt.sum()), gain_own=float(dlt[own].sum()), gain_rest=float(dlt[rest].sum()),
                      gain_by_instr={instrs[q]['id']: float(dlt[grp == q].sum()) for q in range(len(instrs))},
                      null_p=null_p(T, F, h_used, gain_scope) if alpha > 0 else None,
                      h_abs_max=float(np.abs(h[T.mask]).max()), cell_evals=st['cell_evals'] + len(rest),
                      top1_changed=int((T.top1(F) != T.top1(F + alpha * h))[signal].sum()),
                      seconds=round(time.time() - t0, 1), llm=stats_delta(llm_stats(pols), s0))
            steps.append(st)
            log(f"{room} round {k} {instrs[g]['id']}: cos {[round(c['cos'], 4) for c in cands]} kept {best}, "
                f"alpha room {a_room:.3f} own {a_own:.3f} -> {alpha:.3f}, J {T.J(F):.3f} -> {T.J(F + alpha * h):.3f}, "
                f"null p {st['null_p']}, {st['seconds']:.0f}s")
            if alpha > 0:
                F = F + alpha * h
                accepted.append(dict(text=text, alpha=alpha, k=k, instr=instrs[g]['id']))
    return dict(room=room, instructions=[ins['id'] for ins in instrs], stage0=stage0, steps=steps,
                texts=[a['text'] for a in accepted], alphas=[a['alpha'] for a in accepted],
                rounds_of=[a['k'] for a in accepted], instr_of=[a['instr'] for a in accepted],
                J_first=T.J(T.base), J_last=T.J(F), h_eps=R.H_EPS, eps=R.EPS, rounds=rounds, cfg=cfg)


def out_dir(args):
    return Path(args.out)


def cmd_boost(args):
    cfg = VARIANTS[args.variant]
    dest = out_dir(args) / 'boost' / args.variant / f'{args.room}.json'
    if dest.exists():
        print(dest, 'exists')
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir or args.out)  # the smoke run writes its result elsewhere but fills the real run's cache
    cache_dir.mkdir(parents=True, exist_ok=True)
    _, pols = policies(args.ports, cache_dir / f'cache_boost_{args.variant}_{args.room}.sqlite', cfg['n'], args.workers)
    started, s0 = time.time(), llm_stats(pols)
    res = boost_room(args.room, load_room(args.room), pols, cfg, args.seed, args.workers, args.rounds, args.max_instr or None)
    res.update(variant=args.variant, elapsed_seconds=round(time.time() - started, 1), ports=args.ports, workers=args.workers,
               llm=stats_delta(llm_stats(pols), s0), model=pols[0].llm.model)
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(res))
    tmp.rename(dest)
    print(args.room, args.variant, 'alphas', [round(a, 3) for a in res['alphas']],
          'J %.3f -> %.3f' % (res['J_first'], res['J_last']), f"{res['elapsed_seconds']:.0f}s", flush=True)


# ---- evaluation ----------------------------------------------------------------------------------------------------------
def arm_lessons(arm, room, out):
    """(texts, alphas) of an arm in a room."""
    spec = ARMS[arm]
    if 'variant' not in spec:
        return [], []
    b = json.loads((Path(out) / 'boost' / spec['variant'] / f'{room}.json').read_text())
    keep = [i for i, k in enumerate(b['rounds_of']) if k <= spec.get('rounds', 10 ** 9)]
    return [b['texts'][i] for i in keep], [b['alphas'][i] for i in keep]


def step_dist(pol, st, adm, form, texts, alphas, outer):
    """(log pi over adm, log pi_bar over adm or None) of the arm at a state."""
    if form == 'prompt':
        lps, _ = R.per_thought(pol, st, adm, texts)
        return R.log_mean(lps), None
    res = list(outer.map(lambda fs: R.per_thought(pol, st, adm, fs), [[]] + [[t] for t in texts]))
    base = R.log_mean(res[0][0])
    F = base.copy()
    for a_k, (lps, _) in zip(alphas, res[1:]):
        F = F + a_k * (R.log_smooth(R.log_mean(lps)) - R.log_smooth(base))
    return F, base


def cmd_eval(args):
    from boost.store import atomic_json, now
    from baselines.run import task_list
    spec = ARMS[args.arm]
    model = f"lora_{spec['lora']}_{args.room}" if spec.get('lora') else None
    A, pols = policies([args.port], out_dir(args) / f"cache_eval_{args.arm}_{args.room}_{args.shard.replace('/', 'of')}.sqlite",
                       spec['n'], args.workers, model)
    pol = pols[0]
    texts, alphas = arm_lessons(args.arm, args.room, args.out)
    form = spec.get('form', 'ens')
    plan, rows, key = task_list('alfworld', args.room, 'valid_unseen_all', 'room_type')
    si, sn = map(int, args.shard.split('/'))
    rows = [r for j, r in enumerate(rows) if j % sn == si][:args.limit or None]
    dest_dir = out_dir(args) / 'eval' / args.arm / args.room
    dest_dir.mkdir(parents=True, exist_ok=True)
    fac = A.AlfFactory(split='eval_out_of_distribution')
    outer = ThreadPoolExecutor(max_workers=1 + len(texts))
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
                F, base = step_dist(pol, st, adm, form, texts, alphas, outer)
                p = np.exp(F - F.max())
                p = p / p.sum()
                j = int(rng.choice(len(adm), p=p))
                obs, adm2 = env.step(adm[j])
                steps.append(dict(action=adm[j], observation=obs, p=float(p[j]),
                                  p_base=float(math.exp(base[j])) if base is not None else None, top=adm[int(np.argmax(p))]))
                hist.append((adm[j], obs))
                adm = adm2
            won = env.won
        finally:
            env.close()
        atomic_json(dest, dict(version='rl2', env='alfworld', method=args.arm, group=args.room, index=rec['index'],
                               gamefile=rec['gamefile'], task_type=rec['task_type'], room_type=rec.get('room_type'), seed=seed,
                               success=bool(won), steps=steps, feedbacks=texts, alphas=alphas, thoughts=spec['n'], form=form,
                               model=pol.llm.model, elapsed_seconds=round(time.time() - started, 1), completed_utc=now()))
        print(f"task {rec['index']} {rec['task_type']} arm={args.arm} success={won} steps={len(steps)}", flush=True)


# ---- report --------------------------------------------------------------------------------------------------------------
def cmd_report(args):
    d = out_dir(args)
    for variant in VARIANTS:
        for room in ROOMS:
            f = d / 'boost' / variant / f'{room}.json'
            if not f.exists():
                continue
            b = json.loads(f.read_text())
            print(f"{variant:5s} {room:12s} successes {b['stage0']['successes']} cells A != 0 {b['stage0']['cells_signal']} | "
                  f"J {b['J_first']:.3f} -> {b['J_last']:.3f} | alphas {[round(a, 3) for a in b['alphas']]} | "
                  f"{b['elapsed_seconds'] / 60:.0f} min, chat {b['llm'].get('chat_calls')} score {b['llm'].get('requests')}")
            for s in b['steps']:
                head = f"    round {s['k']} {s['instr']}:"
                if 'candidates' not in s:
                    print(head, s['stop'])
                    continue
                cos = [round(c['cos'], 4) for c in s['candidates']]
                if 'text' not in s:
                    print(head, f'cos {cos}', s['stop'])
                    continue
                print(head, f"cos {cos} kept {s['chosen']} | alpha room {s['alpha_room']:.3f} own {s['alpha_own']:.3f} used "
                            f"{s['alpha']:.3f} | gain own {s['gain_own']:+.3f} rest {s['gain_rest']:+.3f} | null p {s['null_p']} | "
                            f"{s['seconds']:.0f}s :: {' / '.join(s['text'].splitlines())[:160]!r}")
    plan = json.loads(R.PLAN.read_text())
    n_room = collections.Counter(t['room_type'] for t in plan['splits']['valid_unseen_all'])
    for arm_dir in sorted(glob.glob(str(d / 'eval' / '*'))):
        cells, tot = [], [0, 0]
        for room in ROOMS:
            fs = glob.glob(f'{arm_dir}/{room}/task_*.json')
            s = sum(json.loads(Path(x).read_text())['success'] for x in fs)
            cells.append(f'{room} {s}/{len(fs)} (of {n_room[room]})')
            tot[0] += s
            tot[1] += len(fs)
        print(f"eval {Path(arm_dir).name:12s} {tot[0]}/{tot[1]} | " + ', '.join(cells))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('export')
    for name in ('boost', 'eval', 'report'):
        q = sub.add_parser(name)
        q.add_argument('--out', default=str(ROOT / 'runs/rl2'))
        if name == 'report':
            continue
        q.add_argument('--room', required=True, choices=ROOMS)
        q.add_argument('--seed', type=int, default=0)
        q.add_argument('--workers', type=int, default=32)
        if name == 'boost':
            q.add_argument('--variant', required=True, choices=sorted(VARIANTS))
            q.add_argument('--ports', type=int, nargs='+', default=[8004])
            q.add_argument('--rounds', type=int, default=ROUNDS)
            q.add_argument('--max_instr', type=int, default=0, help='smoke: only the first N instructions with mixed outcomes')
            q.add_argument('--cache_dir', default=None, help='folder of the forward cache (default: --out)')
        if name == 'eval':
            q.add_argument('--arm', required=True, choices=sorted(ARMS))
            q.add_argument('--port', type=int, default=8004)
            q.add_argument('--shard', default='0/1')
            q.add_argument('--limit', type=int, default=0)
    a = p.parse_args()
    {'export': cmd_export, 'boost': cmd_boost, 'eval': cmd_eval, 'report': cmd_report}[a.cmd](a)


if __name__ == '__main__':
    main()
