"""Cross-fitted boosting: boosting2 (ver1/boost2.py) with the feedback written from whole demonstrations and its
coefficient fit only on the demonstration the writer did not see.

Model (as in boosting2):
  h_k(s, a) = log pi(a | s, f_k) - log pi_0(a | s),  F_k = log pi_0 + sum_{i <= k} alpha_i h_i,  p_F = softmax over A(s)
  l_t(F) = -log p_F(a*_t | s_t),  L_j(F) = mean of l_t(F) over the steps T_j of demonstration D_j
  pi_0 has D_{-j} in its prompt at a step of D_j (prompt mode 'loo'). With --sampled_policy every pi is the mean over
  sampled thoughts (boost/think.py SampledThinkPolicy); the evaluated policy writes one T = 0 thought, as before.

Round k (N = --n_demos demonstrations, N >= 2):
  1. p_F(a*_t | s_t) at every step under F_{k-1}.
  2. For each j: the writer sees the WHOLE demonstrations D_i, i != j (task, every expert action, ALFWorld also the
     observation it returned; WebArena the page path and title and the element of the action), each expert action
     marked with p_F(a*_t | s_t) and, when the model preferred another action, that action and its probability. It
     writes one free-form note f^(j).
  3. alpha^(j) = argmin over [0, b_k] of L_j(F_{k-1} + alpha h^(j)),  b_k = min(c, cap - sum_{i < k} alpha_i)
     Delta^(j) = L_j(F_{k-1}) - L_j(F_{k-1} + alpha^(j) h^(j))      (per-step reduction: the T_j differ in size)
     h^(j) is computed on T_j only: the note is never scored on a demonstration it was written from.
  4. Candidate j is eligible when alpha^(j) > 0 and Delta^(j) >= delta (--min_gain, nats per scored step).
     j* = argmax over eligible j of Delta^(j): f_k = f^(j*), alpha_k = alpha^(j*), not fit again (fitting it on all of
     T would score the note on the demonstrations it read). h_k is then also computed on T \\ T_j* for the next
     round's p_F.
  Stops when no candidate is eligible, when b_{k+1} = 0 (the sum reached the cap), or after --rounds rounds.

Why delta (fixed before the cf3g / cf1g runs, from the cf3 run): when the note changes no sampled thought's action on
D_j (every one of the n thoughts names the same action with and without the note, at every step of D_j), h^(j) on T_j
is numerical noise (1e-6 or smaller) and L_j is flat in alpha. The sign of the noise then sends alpha^(j) to the bound
b_k: alpha is not identified by D_j, yet it was adopted (cf3, bedroom round 2: alpha = 1/3, Delta = 1.7e-7 per step).
One thought that turns to the expert action where none named it raises the expert's probability from eps/|A| to
1/(n+1) + eps/|A|, so the loss of that step falls by about alpha * log(1 + |A|) (0.1 nats or more at alpha >= 0.05
when |A| >= 7); per step of D_j that is 1e-3 or more for |T_j| up to about 30 and alpha above 0.01. delta = 1e-3 lies
between the two (cf3: noise 2e-12 and 1.7e-7; the other candidates 4.6e-4 to 0.53).

--clip c = --alpha_sum_cap (cf1g) is cross-fitting without the clip: b_k = cap - sum_{i < k} alpha_i only.

Report of the clip (--clip c, chosen before any result: c = 1/3 means at least three feedbacks share the policy): every
adopted alpha is labelled 'clip' (alpha = c), 'cap' (alpha = b_k < c, the remaining budget) or 'interior'; final.bound
counts them. Most adopted alphas at the clip means the clip, not the line search, sets the coefficients: report it.

Output: <out>/<group>.json with the keys ver1/evaluate.py and ver1/stage1.py read (feedbacks[{text, alpha}], K,
prompt_mode, demos, policy, params.smooth) and those analysis/b2_report.py and b2_export.py read (method 'boost2',
rounds[] with check / alpha / reduction / scoring losses / adopted, final). variant = 'crossfit'.

  python ver1/boost_cf.py --env alfworld --demos data/alfworld_room_demos.json --n_demos 3 --policy think \\
      --sampled_policy --port 8004 --out runs/b2cf/alf/boost/cf3
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from boost2 import LINE_SEARCH_ITERS, line_search_eval, per_demo_means, stage0  # noqa: E402
from v1common import View, build_positions, extend_positions, rows, select_D, think_positions  # noqa: E402
from boost import writer  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402

TOL = 1e-6


def bound_of(alpha, c, b):
    """Which bound an adopted alpha sits on: 'clip' (= c), 'cap' (= the remaining budget b < c) or 'interior'."""
    if alpha >= c - TOL:
        return 'clip'
    if b < c - TOL and alpha >= b - TOL:
        return 'cap'
    return 'interior'


def eligible(cand, min_gain=0.0):
    """alpha > 0 and the per-step reduction on the held-out demonstration at least min_gain (alpha identified)."""
    return cand['alpha'] > 0 and cand['reduction_per_step'] >= min_gain


def choose(cands, min_gain=0.0):
    """Index of the candidate to adopt: the largest per-step reduction among the eligible ones (earlier j on ties)."""
    ok = [i for i, c in enumerate(cands) if eligible(c, min_gain)]
    return max(ok, key=lambda i: (cands[i]['reduction_per_step'], -i)) if ok else None


def write_note(llm, prompt, temperature, seed, tries=3):
    """(note, well formed, samples drawn): an empty or over-long note is drawn again, at most `tries` samples."""
    text = ''
    for a in range(tries):
        cands, _ = writer.write_candidates(llm, prompt, 1, temperature, seed=seed + a)
        text = cands[0] if cands else ''
        if writer.cf_well_formed(text):
            return text, True, a + 1
    return text, False, tries


def trajectory_texts(envmod, P, F, positions, responses, N):
    """The writer's view of each demonstration under the current F: header, every expert step with its bracket."""
    pi = np.exp(P.log_probs(F))
    wrong = P.wrong_argmax(F)
    by_demo = {i: [] for i in range(N)}
    for j, p in enumerate(positions):
        w = int(wrong[j])
        other = envmod.writer_action(p['state'], p['cands'][w]) if w >= 0 else None
        mark = writer.cf_mark(float(pi[j, P.y[j]]), other, float(pi[j, w]) if w >= 0 else None)
        by_demo[p['i']].append((p['t'], envmod.writer_step(p['state'], p['action'], responses[(p['i'], p['t'])]), mark))
    out = []
    for i in range(N):
        steps = sorted(by_demo[i])
        head = envmod.writer_header(next(p['state'] for p in positions if p['i'] == i and p['t'] == 0))
        out.append((head, [(s, m) for _t, s, m in steps]))
    return out


def run_group(args, envmod, group, pool, policy, log):
    out_path = args.out / f'{group}.json'
    if out_path.exists():
        import json
        prev = json.loads(out_path.read_text())
        if prev.get('status') == 'complete':
            log(f'[{group}] complete, skipped')
            return prev
    D = select_D(pool, args.n_demos)
    N = len(D)
    assert N >= 2, 'cross-fitting needs at least two demonstrations'
    ids = [d['id'] for d in D]
    mode = 'loo'
    think = policy.form == 'think'
    grows = think and args.env == 'webarena'  # a class set also takes each teacher's own action (boost/think.py)
    t0 = time.time()
    positions = (think_positions(policy, envmod, D, mode, args.proposals, args.proposal_temperature, args.workers) if think
                 else build_positions(envmod, D, mode))
    n = len(positions)
    responses = {(i, t): nxt for i, d in enumerate(D) for t, (_s, _a, _c, nxt) in enumerate(envmod.demo_steps(d))}
    T = {j: [k for k, p in enumerate(positions) if p['i'] == j] for j in range(N)}
    log(f'[{group}] N={N} steps={n} per demonstration {[len(T[j]) for j in range(N)]} '
        f'mean classes={np.mean([len(p["cands"]) for p in positions]):.1f} clip={args.clip:.4f} cap={args.alpha_sum_cap:g}')
    positions0 = list(positions)
    view = View(positions, rows(policy, positions, range(n), [], args.workers))
    log(f'[{group}] base forwards done in {time.time() - t0:.0f}s')
    record = dict(status='running', version='ver1', method='boost2', variant='crossfit', env=args.env, group=group, K=N,
                  prompt_mode=mode, demos=ids,
                  params=dict(n_demos=N, rounds=args.rounds, seed=args.seed, writer_temperature=args.writer_temperature,
                              clip=args.clip, alpha_sum_cap=args.alpha_sum_cap, min_gain=args.min_gain, candidates=N,
                              adopt='per-step reduction',
                              line_search_iters=LINE_SEARCH_ITERS, smooth=0.0, score_unit='held-out demonstration'),
                  stage0=stage0(view.P, view.P.scores(), positions), feedbacks=[], rounds=[], started_utc=now())
    if think:
        record.update(policy='think')
        record['params'].update(proposals=args.proposals, proposal_temperature=args.proposal_temperature)
    sampled = hasattr(policy, 'samples')
    if sampled:
        record['params'].update(sampled_policy=dict(n=policy.n, temperature=policy.temperature, smooth=policy.eps))
    atomic_json(out_path, record)
    log(f"[{group}] stage0: mean step loss {record['stage0']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f}")

    texts, alphas, stop = [], [], 'rounds'
    for k in range(1, args.rounds + 1):
        P, positions = view.P, view.positions
        F = P.scores(view.hs, alphas)
        losses = P.losses(F)
        b = min(args.clip, args.alpha_sum_cap - sum(alphas))
        if b < 1e-3:
            stop = 'coefficient sum at the cap'
            log(f'[{group}] round {k}: {stop} ({sum(alphas):.3f}); stop')
            break
        trajs = trajectory_texts(envmod, P, F, positions, responses, N)
        rnd = dict(round=k, mean_loss=float(losses.mean()), top1_rate=float(P.top1(F).mean()),
                   per_demo_loss=per_demo_means(losses, positions, ids), line_search_hi=float(b))
        cands, evs = [], []
        for j in range(N):  # candidate j: written from D_{-j}, scored on D_j
            read = [i for i in range(N) if i != j]
            wprompt = writer.cf_prompt([writer.cf_trajectory_text(m, *trajs[i]) for m, i in enumerate(read, 1)])
            seed = random.Random(f'{args.seed}:{group}:{k}:{j}').randrange(2 ** 30)
            text, well, tries = write_note(policy.llm, wprompt, args.writer_temperature, seed)
            idx = T[j]
            sel = np.zeros(n, dtype=bool)
            sel[idx] = True
            base = dict(candidate=j, scored_demo=ids[j], read_demos=[ids[i] for i in read], feedback=text, well_formed=well,
                        writer_samples=tries, writer_prompt_chars=len(wprompt), n_scored_steps=len(idx))
            if not text:
                cands.append(dict(base, check=0.0, alpha=0.0, reduction=0.0, reduction_per_step=0.0,
                                  scoring_loss_before=float(losses[idx].sum()), scoring_loss_after=float(losses[idx].sum())))
                evs.append(None)
                log(f'[{group}] round {k} candidate {j}: empty note')
                continue
            entry, sc_steps, v, q_rows = line_search_eval(view, policy, text, texts, alphas, idx, sel, args.workers, grows, b)
            entry['reduction_per_step'] = entry['reduction'] / len(idx)
            if entry['alpha'] > 0:
                entry['bound'] = bound_of(entry['alpha'], args.clip, b)
                entry['below_min_gain'] = entry['reduction_per_step'] < args.min_gain
            cands.append(dict(base, **entry))
            evs.append(dict(view=v, q_rows=q_rows, scoring_steps=sc_steps))
            log(f"[{group}] round {k} candidate {j} (scored on {ids[j]}, {len(idx)} steps): check={entry['check']:+.3g} "
                f"alpha={entry['alpha']:.3f}{' (' + entry['bound'] + ')' if 'bound' in entry else ''} "
                f"reduction/step={entry['reduction_per_step']:.3g}{' BELOW min_gain' if entry.get('below_min_gain') else ''} "
                f"well_formed={well} | {text[:100]!r}")
        pick = choose(cands, args.min_gain)
        rnd['candidates'] = [dict(c, chosen=(i == pick)) for i, c in enumerate(cands)]
        show = pick if pick is not None else max(range(len(cands)), key=lambda i: (cands[i]['reduction_per_step'], -i))
        rnd.update({x: y for x, y in cands[show].items() if x not in ('candidate',)},
                   scoring=dict(unit='held-out demonstration', demos=[ids[cands[show]['candidate']]], n_steps=cands[show]['n_scored_steps']),
                   scoring_steps=evs[show]['scoring_steps'] if evs[show] else [])
        rnd['adopted'] = pick is not None
        if pick is None:
            rnd['mean_loss_after'] = rnd['mean_loss']
            record['rounds'].append(rnd)
            stop = 'no eligible candidate (alpha > 0 and reduction per step >= min_gain)'
            atomic_json(out_path, record)
            log(f'[{group}] round {k}: {stop}; stop')
            break
        c, ev = cands[pick], evs[pick]
        j = c['candidate']
        rest = [m for m in range(n) if m not in set(T[j])]
        view, q_rest, _ = ev['view'].with_teacher(policy, c['feedback'], texts, rest, args.workers, grows)
        view.adopt({**ev['q_rows'], **q_rest})
        P = view.P
        before = P.losses(P.scores(view.hs[:-1], alphas))
        texts.append(c['feedback'])
        alphas.append(c['alpha'])
        after = P.losses(P.scores(view.hs, alphas))
        rnd['alpha_used'] = c['alpha']
        rnd['read_loss'] = dict(n_steps=len(rest), before=float(before[rest].sum()), after=float(after[rest].sum()))  # diagnostic
        rnd['mean_loss_after'] = float(after.mean())
        rnd['per_demo_loss_after'] = per_demo_means(after, view.positions, ids)
        record['feedbacks'].append(dict(text=c['feedback'], alpha=c['alpha'], round=k, scored_demo=ids[j],
                                        read_demos=c['read_demos'], bound=c['bound'], line_search_hi=float(b)))
        record['rounds'].append(rnd)
        atomic_json(out_path, record)
        log(f"[{group}] round {k}: adopted candidate {j} alpha={c['alpha']:.3f} ({c['bound']}), "
            f"mean loss {rnd['mean_loss']:.4f} -> {rnd['mean_loss_after']:.4f}")

    P = view.P
    F = P.scores(view.hs, alphas)
    a = np.array(alphas) if alphas else np.zeros(0)
    n_rounds = len(record['rounds'])
    bounds = [f['bound'] for f in record['feedbacks']]
    if grows:
        record['class_sets'] = dict(mean_start=float(np.mean([len(p['cands']) for p in positions0])),
                                    mean_final=float(np.mean([len(p['cands']) for p in view.positions])))
    record.update(status='complete', completed_utc=now(), final=dict(
        mean_step_loss=float(P.losses(F).mean()), top1_rate=float(P.top1(F).mean()), n_feedbacks=len(alphas),
        rounds=n_rounds, stop=stop, alpha_zero_rounds=float(np.mean([not r['adopted'] for r in record['rounds']])) if n_rounds else None,
        alpha_sum=float(a.sum()), bound={x: bounds.count(x) for x in ('clip', 'cap', 'interior')},
        alpha_at_clip=float(np.mean([x == 'clip' for x in bounds])) if bounds else None,
        demos_read=N, excluded_steps=0, taken_steps=0),
        llm_stats=dict(policy.llm.stats), seconds=round(time.time() - t0, 1))
    if sampled:  # what the evaluated policy (one T = 0 thought per prompt) does with these feedbacks on the training steps
        plain = make_policy('think', policy.llm, envmod, policy.kv)
        pos = list(view.positions)
        if grows:
            extend_positions(plain, pos, range(n), texts, args.workers)
        V0 = View(pos, rows(plain, pos, range(n), [], args.workers), [rows(plain, pos, range(n), [t], args.workers) for t in texts])
        b0, f0 = V0.P.scores(), V0.P.scores(V0.hs, alphas)
        record['final']['t0'] = dict(mean_step_loss_before=float(V0.P.losses(b0).mean()), mean_step_loss=float(V0.P.losses(f0).mean()),
                                     top1_rate_before=float(V0.P.top1(b0).mean()), top1_rate=float(V0.P.top1(f0).mean()))
        log(f"[{group}] T = 0 policy on the training steps: mean step loss {record['final']['t0']['mean_step_loss_before']:.3f} -> "
            f"{record['final']['t0']['mean_step_loss']:.3f}, expert top-1 {record['final']['t0']['top1_rate_before']:.3f} -> "
            f"{record['final']['t0']['top1_rate']:.3f}")
    atomic_json(out_path, record)
    log(f"[{group}] done: {len(alphas)} feedbacks in {n_rounds} rounds ({stop}), alphas {[round(x, 3) for x in alphas]} "
        f"bounds {record['final']['bound']}, mean step loss {record['stage0']['mean_step_loss']:.3f} -> "
        f"{record['final']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f} -> {record['final']['top1_rate']:.3f}, "
        f"{record['seconds']:.0f}s")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--groups', default=None, help='comma-separated room types / sites (default: all in the demo file)')
    p.add_argument('--n_demos', type=int, default=3, help='D = the first N demonstrations of the pool; one candidate per demonstration')
    p.add_argument('--rounds', type=int, default=10)
    p.add_argument('--clip', type=float, default=1 / 3, help='upper bound of one coefficient (fixed before any result)')
    p.add_argument('--alpha_sum_cap', type=float, default=1.0, help='upper bound of the sum of the coefficients')
    p.add_argument('--min_gain', type=float, default=1e-3,
                   help='least loss reduction per scored step for a candidate to be adopted (alpha is not identified below it)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--writer_temperature', type=float, default=1.0)
    p.add_argument('--sampled_policy', action='store_true',
                   help='--policy think: boosting on the mean over --thought_samples sampled thoughts (evaluation stays T = 0)')
    p.add_argument('--thought_samples', type=int, default=8)
    p.add_argument('--thought_temperature', type=float, default=0.7)
    p.add_argument('--policy', default='score', choices=('score', 'think'))
    p.add_argument('--proposals', type=int, default=5, help='--policy think, WebArena: samples of the action after the thought')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true', help='plain vLLM server (no prefix-cache reading)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert 0 < args.clip <= args.alpha_sum_cap, '--clip: in (0, --alpha_sum_cap]'
    assert args.n_demos >= 2, '--n_demos: at least 2'
    assert not args.sampled_policy or args.policy == 'think', '--sampled_policy: --policy think'

    envmod = load_env(args.env)
    from v1common import load_demos
    data = load_demos(args.demos)
    assert data['env'] == args.env
    groups = args.groups.split(',') if args.groups else list(data['groups'])
    args.out.mkdir(parents=True, exist_ok=True)
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    policy = make_policy(args.policy, llm, envmod, KV(args.out / 'cache.sqlite'))
    if args.sampled_policy:
        from boost.think import SampledThinkPolicy
        policy = SampledThinkPolicy(llm, envmod, policy.kv, n=args.thought_samples, temperature=args.thought_temperature, seed=args.seed)

    def log(msg):
        print(msg, flush=True)
        with open(args.out / 'log.txt', 'a') as f:
            f.write(f'{now()} {msg}\n')

    for g in groups:
        run_group(args, envmod, g, data['groups'][g], policy, log)


if __name__ == '__main__':
    main()
