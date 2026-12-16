"""Boosting from N expert demonstrations (Setting 1, configurations lr09 and lr09_traj of scripts/run_b2lr.sh).

The policy is the ReAct form with the thought marginalized by sampling (boost/think.py SampledThinkPolicy): every
distribution, pi_theta's and each teacher's, is the mean over --thought_samples thoughts sampled at
--thought_temperature, with add-one smoothing. The ensemble after k rounds is
    F_k = log pi_theta + sum_j alpha_j h_j,   h_j = log pi_theta(. | s, f_j) - log pi_theta(. | s),
i.e. pi_k is proportional to pi_theta^(1 - sum alpha) prod_j pi_theta(. | s, f_j)^alpha_j, with sum alpha <= 1.

Per group (ALFWorld room type / WebArena site), with D = the first --n_demos demonstrations of the pool (each step of
d_n is scored with D without d_n in the prompt):
  0. pi_theta's distribution at every demonstration step (stage 0).
  per round k (at most --rounds):
  1. B_k = the --B steps with the largest loss -log pi_{k-1}(expert action), among the steps no earlier round read
     (adopted or not). T = every step; U = the steps of the demonstrations with no step in B_k (the writer read nothing
     of them).
  2. The writer sees, per step of B_k, the situation, the expert action, the environment's response to it and the wrong
     action the ensemble prefers (--writer_context trajectory: also the whole trajectory of the demonstration), and
     writes --candidates feedbacks (Situation / Action / Evidence), one per seed.
  3. Per candidate, with b_k = 1 - sum of the adopted coefficients:
       alpha_all    = argmin over [0, b_k] of L_T(F_{k-1} + alpha h)
       alpha_unseen = argmin over [0, b_k] of L_U(F_{k-1} + alpha h)
       alpha        = nu * min(alpha_all, alpha_unseen)       (nu = --learning_rate)
     L_T and L_U are convex in alpha, so both fall at every adoption. What the writer read can only make alpha_all
     large; alpha_unseen bounds it. A candidate is eligible when alpha > 0 and its reduction of L_U is at least
     --min_gain per step of U (below it alpha_unseen is set by noise).
  4. The eligible candidate with the largest reduction of L_T is adopted.
  Stops after --rounds rounds, when less than 1e-3 is left below the coefficient cap of 1, when no step is left to
  read, or (--stop_below r) after a round that adopts nothing when less than r is left below the cap.
WebArena: the class set of a step is the one of stage 0 for the whole run, so consecutive rounds are on the same classes.

Output: <out>/<group>.json, read by ver1/evaluate.py and ver1/stage1.py (version 'ver1', K, prompt_mode, demos,
params.smooth, policy, feedbacks[{text, alpha}]), with the per-round logs. The evaluated policy writes ONE T = 0
thought per prompt and combines the feedbacks with the coefficients found here; final.t0 reports that T = 0 ensemble
on the training steps. Forward results are cached in <out>/cache.sqlite; a group file with status 'complete' is skipped.

  python ver1/boost2.py --env alfworld --demos data/alfworld_room_demos.json --port 8004 --out runs/b2lr/alf/boost/lr09
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import View, greedy_moves, h_matrix, load_demos, rows, select_D, think_positions  # noqa: E402
from boost import writer  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402
from boost.think import SampledThinkPolicy  # noqa: E402

LINE_SEARCH_ITERS = 20  # 20 halvings of [0, b_k]: an interval shorter than 1e-6
CAP_LEFT = 1e-3  # the run stops when less than this is left below the coefficient cap of 1


def stage0(P, F, positions):
    l = P.losses(F)
    top = P.top1(F)
    per_demo = {}
    for k, p in enumerate(positions):
        per_demo.setdefault(p['demo_id'], []).append(dict(t=p['t'], loss=float(l[k]), top1=bool(top[k]), n_cands=len(p['cands'])))
    return dict(mean_step_loss=float(l.mean()), top1_rate=float(top.mean()), n_steps=len(l),
                per_demo={d: dict(mean_loss=float(np.mean([s['loss'] for s in v])), top1_rate=float(np.mean([s['top1'] for s in v])),
                                  steps=v) for d, v in per_demo.items()})


def select_batch(losses, excluded, B):
    """B_k: the B candidate steps with the largest loss (ties by position)."""
    cand = [j for j in range(len(losses)) if j not in excluded]
    return sorted(cand, key=lambda j: (-losses[j], j))[:B]


def trajectory_blocks(envmod, positions, A, responses):
    """--writer_context trajectory: the whole trajectory of each demonstration with a step in A, A's steps marked."""
    out = []
    for i in sorted({positions[j]['i'] for j in A}):
        steps = sorted((p['t'], k) for k, p in enumerate(positions) if p['i'] == i)
        marked = {pos: A.index(k) + 1 for pos, (_t, k) in enumerate(steps) if k in A}
        head = envmod.writer_header(positions[steps[0][1]]['state'])
        texts = [envmod.writer_step(positions[k]['state'], positions[k]['action'], responses[(i, t)]) for t, k in steps]
        out.append(writer.b2_trajectory_text(len(out) + 1, head, texts, marked))
    return out


def per_demo_means(losses, positions, ids):
    return {ids[i]: float(np.mean([losses[j] for j, p in enumerate(positions) if p['i'] == i])) for i in range(len(ids))}


def write_one(llm, prompt, temperature, seed, tries=3):
    """(feedback text, well formed, samples drawn). A malformed text is drawn again (at most `tries` samples); the
    last one is kept as it is: whether a feedback is used is decided by the line search, not by its format."""
    text = ''
    for a in range(tries):
        cands, _ = writer.write_candidates(llm, prompt, 1, temperature, seed=seed + a)
        text = cands[0] if cands else ''
        if text and writer.b2_well_formed(text):
            return text, True, a + 1
    return text, False, tries


def evaluate_candidate(view, policy, text, alphas, unseen, hi, nu, min_gain, workers):
    """The feedback `text` on every step: its rows, h, the two line searches and alpha = nu * min(alpha_all,
    alpha_unseen), the reductions of L_T (sum) and L_U (per step) at that alpha, and the first-choice changes there.
    Returns the log entry and the teacher's rows (what an adoption needs)."""
    n = len(view.positions)
    q_rows = rows(policy, view.positions, range(n), [text], workers)
    P = view.P
    F = P.scores(view.hs, alphas)
    h = h_matrix(P, view.base_rows, q_rows)
    check = P.directional(F, h)

    def search(sel):
        return P.line_search(F, h, sel, hi=hi, iters=LINE_SEARCH_ITERS, tol=0.0) if P.directional(F, h, sel) > 0 else 0.0
    a_all, a_un = search(None), search(unseen)
    a = nu * min(a_all, a_un)
    before, after = P.losses(F), P.losses(F + a * h)
    red_all = float(before.sum() - after.sum())
    red_un = float(before[unseen].sum() - after[unseen].sum()) / int(unseen.sum())
    assert red_all >= -1e-7 * max(1.0, float(before.sum())) and red_un >= -1e-7, (red_all, red_un)  # convexity
    eligible = bool(a > 0 and red_un >= min_gain)
    t0, t1 = P.top1(F) > 0, P.top1(F + a * h) > 0
    entry = dict(check=float(check), alpha_all=float(a_all), alpha_unseen=float(a_un), alpha_rule=float(a),
                 alpha=float(a) if eligible else 0.0, reduction=red_all if eligible else 0.0, reduction_all=red_all,
                 reduction_unseen_per_step=red_un, unseen_steps=int(unseen.sum()), eligible=eligible,
                 top1=dict(fixed=int(np.sum(~t0 & t1)), broke=int(np.sum(t0 & ~t1)), of=int(len(t0))))
    return entry, q_rows


def run_group(args, envmod, group, pool, policy, log):
    out_path = args.out / f'{group}.json'
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        if prev.get('status') == 'complete':
            log(f'[{group}] complete, skipped')
            return prev
    D = select_D(pool, args.n_demos)
    N = len(D)
    ids = [d['id'] for d in D]
    assert 2 <= N and args.B < N, f'N = {N}, B = {args.B}: need N >= 2 and B < N (U holds the demonstrations B_k does not touch)'
    t0 = time.time()
    positions = think_positions(policy, envmod, D, 'loo', args.proposals, args.proposal_temperature, args.workers)
    n = len(positions)
    responses = {(i, t): nxt for i, d in enumerate(D) for t, (_s, _a, _c, nxt) in enumerate(envmod.demo_steps(d))}
    log(f'[{group}] N={N} steps={n} mean classes={np.mean([len(p["cands"]) for p in positions]):.1f}')
    view = View(positions, rows(policy, positions, range(n), [], args.workers))
    log(f'[{group}] base forwards done in {time.time() - t0:.0f}s')
    record = dict(status='running', version='ver1', method='boost2', env=args.env, group=group, K=N, prompt_mode='loo', demos=ids,
                  policy='think',
                  params=dict(n_demos=N, B=args.B, rounds=args.rounds, seed=args.seed, writer_temperature=args.writer_temperature,
                              show_wrong_action=not args.no_wrong_action, line_search_iters=LINE_SEARCH_ITERS, smooth=0.0,
                              alpha_sum_cap=1.0, stop_below=args.stop_below, learning_rate=args.learning_rate, alpha_rule='min',
                              min_gain=args.min_gain, writer_context=args.writer_context, candidates=args.candidates,
                              proposals=args.proposals, proposal_temperature=args.proposal_temperature,
                              sampled_policy=dict(n=policy.n, temperature=policy.temperature, smooth=policy.eps)),
                  stage0=stage0(view.P, view.P.scores(), positions), feedbacks=[], rounds=[], started_utc=now())
    atomic_json(out_path, record)
    log(f"[{group}] stage0: mean step loss {record['stage0']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f}")

    texts, alphas = [], []
    excluded, taken, ever_read, stop = set(), set(), set(), 'rounds'
    for k in range(1, args.rounds + 1):
        P, positions = view.P, view.positions
        F = P.scores(view.hs, alphas)
        losses = P.losses(F)
        hi = min(1.0, 1.0 - sum(alphas))
        if hi < CAP_LEFT + 1e-9:  # the tolerance: 1 - (0.9 + 0.09 + 0.009) is 0.0010000000000000009 in floating point
            stop = 'coefficient sum at the cap'
            log(f'[{group}] round {k}: {stop} ({sum(alphas):.3f}); stop')
            break
        A = select_batch(losses, excluded | taken, args.B)
        if not A:
            stop = 'no candidate step left'
            log(f'[{group}] round {k}: {stop}; stop')
            break
        read = sorted({positions[j]['i'] for j in A})
        unseen = np.array([p['i'] not in read for p in positions], dtype=bool)
        ever_read.update(read)
        wrong = P.wrong_argmax(F)
        pi = np.exp(P.log_probs(F))
        shown, sit = [], []
        for j in A:
            p, w = positions[j], int(wrong[j])
            shown.append(dict(demo=p['demo_id'], t=p['t'], loss=float(losses[j]), action=p['action'],
                              wrong_action=p['cands'][w] if w >= 0 else None, wrong_prob=float(pi[j, w]) if w >= 0 else None))
            sit.append((envmod.situation(p['state']), p['action'], responses[(p['i'], p['t'])],
                        None if args.no_wrong_action else shown[-1]['wrong_action']))
        steps_text = [writer.b2_step_text(i, s, a, r, w) for i, (s, a, r, w) in enumerate(sit, 1)]
        if args.writer_context == 'trajectory':
            wprompt = writer.b2_traj_prompt(trajectory_blocks(envmod, positions, A, responses), steps_text)
        else:
            wprompt = writer.b2_prompt(steps_text)
        seed = random.Random(f'{args.seed}:{group}:{k}').randrange(2 ** 30)
        rnd = dict(round=k, B=shown, read_demos=[ids[i] for i in read], mean_loss=float(losses.mean()),
                   top1_rate=float(P.top1(F).mean()), per_demo_loss=per_demo_means(losses, positions, ids),
                   line_search_hi=float(hi), writer_prompt_chars=len(wprompt))
        cands, q_by_cand = [], []
        draws, max_draws = 0, (1 if args.candidates == 1 else 3 * args.candidates)
        while len(cands) < args.candidates and draws < max_draws:  # M different texts; an empty or repeated one is drawn again
            c, draws = draws, draws + 1
            text, well, tries = write_one(policy.llm, wprompt, args.writer_temperature, seed + 100 * c)
            if not text or text in [x['feedback'] for x in cands]:
                continue
            entry, q_rows = evaluate_candidate(view, policy, text, alphas, unseen, hi, args.learning_rate, args.min_gain, args.workers)
            # how the feedback changes the action written after the T = 0 thought (diagnostic)
            entry['greedy'] = greedy_moves(policy, positions, range(n), text, args.workers)
            cands.append(dict(candidate=c, feedback=text, well_formed=well, writer_samples=tries, **entry))
            q_by_cand.append(q_rows)
            log(f"[{group}] round {k} candidate {c} B={[(s['demo'], s['t']) for s in shown]}: alpha_all={entry['alpha_all']:.3f} "
                f"alpha_unseen={entry['alpha_unseen']:.3f} -> alpha={entry['alpha_rule']:.3f}, reduction on T={entry['reduction_all']:.4f}, "
                f"on U per step={entry['reduction_unseen_per_step']:.4g} ({entry['unseen_steps']} steps) eligible={entry['eligible']} "
                f"well_formed={well} | {text[:100]!r}")
        ok = [i for i, c in enumerate(cands) if c['alpha'] > 0]
        pick = max(ok, key=lambda i: (cands[i]['reduction'], -i)) if ok else None
        # the round's own fields: the adopted candidate, else the one with the largest reduction of L_T (logged only)
        shown_c = pick if pick is not None else (max(range(len(cands)), key=lambda i: (cands[i]['reduction_all'], -i)) if cands else None)
        if shown_c is not None:
            rnd.update({x: y for x, y in cands[shown_c].items() if x != 'candidate'})
        else:
            rnd.update(feedback='', well_formed=False, writer_samples=0, check=0.0, alpha=0.0, reduction=0.0)
        rnd['candidates'] = [dict(c, chosen=(i == pick)) for i, c in enumerate(cands)]
        rnd['writer_draws'] = draws

        adopted = pick is not None
        rnd['adopted'] = adopted
        (taken if adopted else excluded).update(A)  # a step is read at most once
        if adopted:
            text, a_k = cands[pick]['feedback'], cands[pick]['alpha']
            before = P.losses(F)
            view.adopt(q_by_cand[pick])
            texts.append(text)
            alphas.append(a_k)
            rnd['alpha_used'] = a_k
            record['feedbacks'].append(dict(text=text, alpha=a_k, round=k, read_demos=rnd['read_demos'],
                                            B=[(s['demo'], s['t']) for s in shown],
                                            alpha_all=cands[pick]['alpha_all'], alpha_unseen=cands[pick]['alpha_unseen']))
            after = view.P.losses(view.P.scores(view.hs, alphas))
            lb = float(before.sum())
            assert after.sum() <= lb + 1e-7 * max(1.0, abs(lb)), ('the training loss rose', lb, float(after.sum()))
            rnd['mean_loss_after'] = float(after.mean())
            rnd['per_demo_loss_after'] = per_demo_means(after, view.positions, ids)
            rnd['unseen_loss'] = dict(demos=[ids[i] for i in range(N) if i not in read], n_steps=int(unseen.sum()),
                                      before=float(before[unseen].sum()), after=float(after[unseen].sum()))
        else:
            rnd['mean_loss_after'] = rnd['mean_loss']
        rnd['excluded_steps'] = len(excluded)
        rnd['taken_steps'] = len(taken)
        record['rounds'].append(rnd)
        atomic_json(out_path, record)
        log(f"[{group}] round {k}: " + (f"adopted alpha={a_k:.3f} (min({cands[pick]['alpha_all']:.3f}, {cands[pick]['alpha_unseen']:.3f}) "
                                        f"x {args.learning_rate:g}), mean loss {rnd['mean_loss']:.4f} -> {rnd['mean_loss_after']:.4f}"
                                        if adopted else f"not adopted, {len(A)} steps leave the candidates ({len(excluded)} excluded)"))
        if not adopted and hi < args.stop_below:
            # nothing was adopted, so the next round has the same small budget: with alpha <= hi a candidate rarely meets
            # --min_gain, and the remaining rounds would only repeat this one (seen in b2lr, 2026-12-15)
            stop = f'no adoption with less than {args.stop_below:g} left below the cap'
            log(f'[{group}] round {k}: {stop} ({sum(alphas):.3f}); stop')
            break

    P = view.P
    F = P.scores(view.hs, alphas)
    a = np.array(alphas) if alphas else np.zeros(0)
    n_rounds = len(record['rounds'])
    record.update(status='complete', completed_utc=now(), final=dict(
        mean_step_loss=float(P.losses(F).mean()), top1_rate=float(P.top1(F).mean()), n_feedbacks=len(alphas),
        rounds=n_rounds, stop=stop, alpha_zero_rounds=float(np.mean([not r['adopted'] for r in record['rounds']])) if n_rounds else None,
        demos_read=len(ever_read), excluded_steps=len(excluded), taken_steps=len(taken), alpha_sum=float(a.sum())),
        llm_stats=dict(policy.llm.stats))
    # what the evaluated policy (one T = 0 thought per prompt) does with these feedbacks on the training steps
    plain = make_policy('think', policy.llm, envmod, policy.kv)
    pos = list(view.positions)
    V0 = View(pos, rows(plain, pos, range(n), [], args.workers), [rows(plain, pos, range(n), [t], args.workers) for t in texts])
    b0, f0 = V0.P.scores(), V0.P.scores(V0.hs, alphas)
    record['final']['t0'] = dict(mean_step_loss_before=float(V0.P.losses(b0).mean()), mean_step_loss=float(V0.P.losses(f0).mean()),
                                 top1_rate_before=float(V0.P.top1(b0).mean()), top1_rate=float(V0.P.top1(f0).mean()))
    log(f"[{group}] T = 0 policy on the training steps: mean step loss {record['final']['t0']['mean_step_loss_before']:.3f} -> "
        f"{record['final']['t0']['mean_step_loss']:.3f}, expert top-1 {record['final']['t0']['top1_rate_before']:.3f} -> "
        f"{record['final']['t0']['top1_rate']:.3f}")
    atomic_json(out_path, record)
    log(f"[{group}] done: {len(alphas)} feedbacks in {n_rounds} rounds, mean step loss {record['stage0']['mean_step_loss']:.3f} -> "
        f"{record['final']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f} -> {record['final']['top1_rate']:.3f}")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--groups', default=None, help='comma-separated room types / sites (default: all in the demo file)')
    p.add_argument('--n_demos', type=int, default=3, help='N: D = the first N demonstrations of the pool')
    p.add_argument('--B', type=int, default=2, help='steps shown to the writer per round (B < N)')
    p.add_argument('--rounds', type=int, default=10, help='at most this many rounds; 0 = stage 0 only')
    p.add_argument('--candidates', type=int, default=3, help='feedbacks written per round for the same B_k; one at most is adopted')
    p.add_argument('--learning_rate', type=float, default=0.9, help='nu in (0, 1]: alpha = nu * min(alpha_all, alpha_unseen)')
    p.add_argument('--min_gain', type=float, default=1e-3, help='least reduction of L_U per step of U for an eligible candidate')
    p.add_argument('--stop_below', type=float, default=0.0,
                   help='stop after a round that adopts nothing when less than this is left below the cap (0 = off)')
    p.add_argument('--writer_context', default='steps', choices=('steps', 'trajectory'),
                   help='trajectory: the writer also sees the whole trajectory of each read step')
    p.add_argument('--no_wrong_action', action='store_true', help='ablation: the writer does not see the wrong action')
    p.add_argument('--writer_temperature', type=float, default=1.0)
    p.add_argument('--thought_samples', type=int, default=8, help='thoughts sampled per prompt and step')
    p.add_argument('--thought_temperature', type=float, default=0.7)
    p.add_argument('--proposals', type=int, default=5, help='WebArena: samples of the action after the thought (class sets)')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true', help='plain vLLM server (no prefix-cache reading)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    assert args.candidates >= 1 and 0.0 < args.learning_rate <= 1.0 and args.thought_samples >= 1

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    assert data['env'] == args.env
    groups = args.groups.split(',') if args.groups else list(data['groups'])
    args.out.mkdir(parents=True, exist_ok=True)
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    policy = SampledThinkPolicy(llm, envmod, KV(args.out / 'cache.sqlite'), n=args.thought_samples,
                                temperature=args.thought_temperature, seed=args.seed)

    def log(msg):
        print(msg, flush=True)
        with open(args.out / 'log.txt', 'a') as f:
            f.write(f'{now()} {msg}\n')

    for g in groups:
        run_group(args, envmod, g, data['groups'][g], policy, log)


if __name__ == '__main__':
    main()
