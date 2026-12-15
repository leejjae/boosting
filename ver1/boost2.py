"""boosting2 (spec_boosting2.md 3.4-3.7, 3.10): self-teacher boosting from N expert demonstrations, the revision of
ver1/boost.py. Names: the spec's N (demonstrations) is --n_demos, its B is --B, its K (rounds) is --rounds; ver1's
--K / --N / --T mean other things and are not used here.

Per group (ALFWorld room type / WebArena site), with D = the first --n_demos demonstrations of the pool:
  0. pi_theta's log-probs at every demonstration step (prompt rule 3.3: D without d_n in the prompt for a step of d_n
     when N >= 2; no demonstrations for N = 1 or --no_fewshot). Stage-0 diagnostics (6.1) are written from these.
  per round k (at most --rounds):
  1. g_t(a_t) = 1 - pi_{k-1}(a_t | s_t) at every step of every demonstration                                 (1, 3.4)
  2. B_k = the --B steps with the largest g_t(a_t) among the candidate steps (all steps but those of the B_j of the
     earlier rounds that ended with alpha_j = 0). The writer sees, per step, the state, the expert action, the
     environment's response to it and the wrong action with the highest probability, and writes ONE feedback in the
     format situation / action / evidence. h_k = log pi_theta(. | ., f_k) - log pi_theta on the scoring steps  (2, 3.5)
  3. alpha_k = argmin over [0, 1] of the loss on the scoring demonstrations (those with no step in B_k), by the sign
     of the derivative: 0 if it is >= 0 at 0, 1 if it is <= 0 at 1, else 20 halvings                           (3, 3.6)
  4. alpha_k > 0: the feedback is adopted and h_k is also computed on the read demonstrations. alpha_k = 0: the steps
     of B_k leave the candidates and the next round goes on                                                   (4, 3.7)
  Stops after --rounds rounds or when no candidate step is left.

Order of B_k: g_t(a_t) = 1 - exp(-l_t) is increasing in the loss l_t, so the steps are ranked by l_t (the same order;
g itself saturates at 1.0 in floating point once l_t > 36), ties by position.

Ablations of 6.4:
  --probes rule,obs,nowrong   per round, for the SAME B_k, a feedback written in another format (rule: situation and
                              action; obs: the environment's response only) or without the wrong action; its check
                              value, alpha and loss reduction are logged and it is never adopted
  --no_wrong_action           the writer sees the state and the expert action only
  --score_unit step           the scoring steps are all steps outside B_k (N = 1 always scores this way, 3.9)
  --no_fewshot                no demonstrations in any prompt (the configuration implemented first, 6.6)
  --format rule|obs           the format of the adopted feedbacks
  --refit                     3.7 optional step: re-line-search every earlier coefficient on its own scoring steps

Revisions after the first four-server run (scripts/run_b2fix.sh; all off by default, the defaults reproduce the spec):
  --alpha_sum_cap 1           the line search of round k runs on [0, min(1, cap - sum of the adopted coefficients)], so
                              the exponent of pi_theta in pi_k ∝ pi_theta^(1 - sum alpha) prod q_j^alpha_j is never
                              negative; the run stops when less than 1e-3 is left below the cap (with a 1e-9
                              tolerance: 1 - (0.9 + 0.09 + 0.009) is 0.0010000000000000009 in floating point)
  --stop_below r              with --alpha_sum_cap: stop after a round that adopts nothing when less than r is left
                              below the cap (the next round would have the same budget; 0 = off, b2lr used 0)
  --no_repick                the steps of B_k also leave the candidates when round k is adopted (no step is read twice)
  --candidates M              M different feedbacks are written per round for the same B_k (seeds seed, seed + 100, ...;
                              an empty or repeated text is drawn again, at most 3 M draws); each gets its own line
                              search on the scoring steps; one of them at most is adopted
  --adopt loss|edge           which candidate is adopted. loss (the spec): the largest loss reduction, if its alpha > 0.
                              edge: a candidate needs alpha > 0 AND a positive edge, edge = (scoring steps where the
                              teacher alone, pi_theta with the feedback, has the expert action as its first choice and
                              pi_theta has not) - (steps where pi_theta has it and the teacher has not); the largest
                              edge is adopted, ties by the loss reduction. With a think-then-act policy almost all the
                              probability sits on one action, so the loss is carried by the tail values of the steps
                              the policy gets wrong, and a feedback acts by switching the first choice of whole steps:
                              the edge counts exactly that (the weak-learning condition of AdaBoost on hard labels).
  --adopt sedge               (--policy think) the edge measured with sampled thoughts. With one T = 0 thought per step a
                              feedback is seen only where it flips the first choice of a whole step. Here, per scoring
                              step, --thought_samples thoughts are sampled at --thought_temperature with and without the
                              feedback, and the edge is the sum over the scoring steps of (mean probability of the expert
                              action over the thoughts with the feedback) - (the same without it); se is its standard
                              error from the spread over the thoughts. A candidate needs alpha > 0 AND edge > --edge_z * se
                              (a null comparison, the same prompts under two sampling seeds, gave edge / se = +1.2, -0.8,
                              0.0, +0.4 on the four ALFWorld rooms); the largest edge is adopted. The sampled thoughts are
                              used for this decision only: the coefficients, the ensemble and the evaluated policy use the
                              T = 0 thought as before. A candidate with alpha = 0 is not sampled.
  --sampled_policy            (--policy think) the whole boosting runs on the policy with the thought marginalized by
                              sampling (boost/think.py SampledThinkPolicy): every distribution, pi_theta's and each
                              teacher's, is the mean over --thought_samples thoughts sampled at --thought_temperature,
                              with add-one smoothing. The distributions are no longer one-hot, so the spec's own rule
                              (one candidate, adopted when alpha > 0) is used: no --candidates, no --adopt edge. The
                              group file is read by ver1/evaluate.py and ver1/stage1.py as before: the evaluated policy
                              writes ONE T = 0 thought per prompt and combines the feedbacks with the coefficients found
                              here. final.t0 reports that T = 0 ensemble on the training steps.
  --shrink NU                 shrinkage (Friedman 2001), NU in (0, 1], default 1: an adopted feedback gets NU times
                              the alpha its line search found (feedbacks[].alpha; alpha_line_search keeps the found
                              one). Adoption is unchanged. With --alpha_sum_cap the cap still bounds the sum, so a
                              feedback that alone would take the whole budget leaves room for later rounds.

  --learning_rate NU          the same as --shrink (the name used from 2026-12-15 on).

Revisions of 2026-12-15 (scripts/run_b2lr.sh; off by default):
  --alpha_rule min            T = every training step, U = the steps of the demonstrations with no step in B_k (the
                              writer read nothing of them, whatever --writer_context shows). Per candidate:
                                alpha_all    = argmin over [0, b_k] of L_T(F_{k-1} + alpha h)
                                alpha_unseen = argmin over [0, b_k] of L_U(F_{k-1} + alpha h)
                                alpha        = NU * min(alpha_all, alpha_unseen)
                              L_T and L_U are convex in alpha, so every alpha between 0 and the minimizer of either one
                              lowers it: the training loss L_T and the loss L_U on the unread demonstrations both fall at
                              each adoption. What the writer read can only make alpha_all large; alpha_unseen bounds it. A
                              candidate is eligible when alpha > 0 and its loss reduction on U is at least --min_gain per
                              step of U (below it alpha_unseen is set by noise, see ver1/boost_cf.py); the largest
                              reduction of L_T among the eligible ones is adopted. The round loop stops when U is empty.
  --writer_context trajectory the writer also sees, for each step of B_k, the whole expert trajectory of its demonstration
                              (every step before and after it, ALFWorld with the observation each action returned,
                              WebArena with the page path and title and the action's element); the steps of B_k are
                              marked there and detailed as before.
  --freeze_classes            (WebArena, --policy think) the class set of a step is the one of stage 0 for the whole run
                              (no teacher's own action is added), so the loss of one round and the next are on the same
                              classes and the adopted coefficient lowers the training loss as measured.

Output: <out>/<group>.json. The file keeps the keys ver1/evaluate.py and ver1/stage1.py read (version 'ver1',
K = number of demonstrations, prompt_mode, demos, params.smooth, policy, feedbacks[{text, alpha}]) and adds
method 'boost2' and the per-round logs of 6.5. Forward results are cached in <out>/cache.sqlite; a group file with
status 'complete' is skipped.

  python ver1/boost2.py --env alfworld --demos data/alfworld_room_demos.json --n_demos 3 --B 2 --policy think \\
      --port 8004 --out runs/b2/alf/boost/main
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import (View, build_positions, demo_seed, extend_positions, greedy_moves, h_matrix, load_demos,  # noqa: E402
                      parallel_map, rows, select_D, think_positions)
from boost import writer  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402

LINE_SEARCH_ITERS = 20  # spec 3.6: 20 halvings of [0, 1], an interval shorter than 1e-6
CAP_LEFT = 1e-3  # --alpha_sum_cap: the run stops when less than this is left below the cap
PROBES = {'rule': ('rule', True), 'obs': ('obs', True), 'nowrong': (None, False)}  # name -> (format or the run's, wrong shown)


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
    """B_k: the B candidate steps with the largest g_t(a_t) (ranked by the loss, ties by position)."""
    cand = [j for j in range(len(losses)) if j not in excluded]
    return sorted(cand, key=lambda j: (-losses[j], j))[:B]


def scoring_mask(positions, A, unit):
    """(selection of the scoring steps, indices of the read demonstrations). unit 'demo': the steps of the
    demonstrations with no step in A (3.6); 'step': every step outside A (N = 1, and the 6.4 ablation)."""
    read = sorted({positions[j]['i'] for j in A})
    if unit == 'demo':
        return np.array([p['i'] not in read for p in positions], dtype=bool), read
    inA = set(A)
    return np.array([j not in inA for j in range(len(positions))], dtype=bool), read


def edge_ok(c, z=0.0):
    """edge / sedge: a positive edge, above z standard errors when the edge has one (sedge)."""
    e = c['edge']
    return e['value'] > 0 and e['value'] > z * e.get('se', 0.0)


def choose(cands, adopt, z=0.0):
    """Index of the candidate to adopt among the evaluated ones (dicts with alpha, reduction, edge), or None.
    loss: the largest loss reduction among those with alpha > 0. edge: alpha > 0 and edge > 0; the largest edge, ties
    by the loss reduction. sedge: as edge, with the sampled edge and edge > z * se. Earlier candidates win remaining ties."""
    ok = [i for i, c in enumerate(cands) if c['alpha'] > 0 and (adopt == 'loss' or edge_ok(c, z))]
    if not ok:
        return None
    key = (lambda i: (cands[i]['reduction'], -i)) if adopt == 'loss' else (lambda i: (cands[i]['edge']['value'], cands[i]['reduction'], -i))
    return max(ok, key=key)


def sampled_edge(policy, positions, idxs, text, n, temperature, seed, workers):
    """--adopt sedge: the edge of the teacher alone (pi_theta with the feedback `text`) over pi_theta on the listed steps,
    with n sampled thoughts per step and prompt (boost/think.py sampled_probs). value = sum over the steps of the change
    of the mean probability of the expert action; se = its standard error (the two means of a step are independent
    samples); to_expert / off_expert = the steps where the mean went up / down by more than half a thought (0.5 / n)."""
    idxs = list(idxs)

    def one(j):
        p = positions[j]
        s = (demo_seed(p['demo_id'], p['t']) + 1000003 * seed) % 2 ** 31
        return [policy.sampled_probs(p['state'], p['cands'], p['action'], p['demos'], fs, n, temperature, s) for fs in ([], [text])]
    res = parallel_map(one, idxs, workers)
    d = np.array([np.mean(q) - np.mean(b) for b, q in res]) if res else np.zeros(0)
    var = sum((np.var(b, ddof=1) + np.var(q, ddof=1)) / n for b, q in res) if n > 1 else 0.0
    return dict(value=float(d.sum()), se=float(np.sqrt(var)), to_expert=int(np.sum(d > 0.5 / n)), off_expert=int(np.sum(d < -0.5 / n)),
                of=len(idxs), base_mean=float(np.mean([np.mean(b) for b, _ in res])) if res else None,
                teacher_mean=float(np.mean([np.mean(q) for _, q in res])) if res else None, samples=n, temperature=temperature)


def min_rule(v, q_rows, alphas, sel_unseen, hi, nu, min_gain):
    """--alpha_rule min for one candidate, on its view v and its rows on every step: alpha_all on all steps, alpha_unseen
    on the unread demonstrations, alpha = nu * min(both); the reductions of L_T and of L_U (per step) at that alpha."""
    P = v.P
    F = P.scores(v.hs, alphas)
    h = h_matrix(P, v.base_rows, q_rows)

    def search(sel):
        return P.line_search(F, h, sel, hi=hi, iters=LINE_SEARCH_ITERS, tol=0.0) if P.directional(F, h, sel) > 0 else 0.0
    a_all, a_un = search(None), search(sel_unseen)
    a = nu * min(a_all, a_un)
    before, after = P.losses(F), P.losses(F + a * h)
    red_all = float(before.sum() - after.sum())
    red_un = float(before[sel_unseen].sum() - after[sel_unseen].sum()) / int(sel_unseen.sum())
    assert red_all >= -1e-7 * max(1.0, float(before.sum())) and red_un >= -1e-7, (red_all, red_un)  # convexity
    return dict(alpha_all=float(a_all), alpha_unseen=float(a_un), alpha_rule=float(a), reduction_all=red_all,
                reduction_unseen_per_step=red_un, unseen_steps=int(sel_unseen.sum()),
                eligible=bool(a > 0 and red_un >= min_gain))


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


def write_one(llm, prompt, fmt, temperature, seed, tries=3):
    """(feedback text, well formed, samples drawn). A malformed text is drawn again (at most `tries` samples); the
    last one is kept as it is: whether a feedback is used is decided by the line search, not by its format."""
    text = ''
    for a in range(tries):
        cands, _ = writer.write_candidates(llm, prompt, 1, temperature, seed=seed + a)
        text = cands[0] if cands else ''
        if text and writer.b2_well_formed(text, fmt):
            return text, True, a + 1
    return text, False, tries


def line_search_eval(view, policy, text, texts, alphas, outside, sel, workers, grows, hi=1.0):
    """The feedback `text` on the scoring steps: check value (the inner product there), alpha in [0, hi], the losses
    before and after, and the edge of the teacher alone over pi_theta (--adopt edge). Returns the log entry and what an
    adoption needs (the view with the feedback's class sets, its rows)."""
    v, q_rows, grown = view.with_teacher(policy, text, texts, outside, workers, grows)
    P = v.P
    F = P.scores(v.hs, alphas)
    h = h_matrix(P, v.base_rows, q_rows)
    check = P.directional(F, h, sel)
    alpha = P.line_search(F, h, sel, hi=hi, iters=LINE_SEARCH_ITERS, tol=0.0) if check > 0 else 0.0
    before = P.losses(F)
    after = P.losses(F + alpha * h) if alpha else before
    t0, t1 = P.top1(F)[sel] > 0, P.top1(F + alpha * h)[sel] > 0
    lb, la = float(before[sel].sum()), float(after[sel].sum())
    assert la <= lb + 1e-7 * max(1.0, abs(lb)), (lb, la)  # 5: the scoring loss never increases
    b1, q1 = P.top1(P.scores())[sel] > 0, P.top1(P.scores() + h)[sel] > 0  # first choice = expert: pi_theta, the teacher alone
    to, off = int(np.sum(~b1 & q1)), int(np.sum(b1 & ~q1))
    entry = dict(check=float(check), alpha=float(alpha), scoring_loss_before=lb, scoring_loss_after=la, reduction=lb - la,
                 top1=dict(fixed=int(np.sum(~t0 & t1)), broke=int(np.sum(t0 & ~t1)), of=int(len(t0))),
                 edge=dict(value=to - off, to_expert=to, off_expert=off, of=int(len(b1))))
    if grows:
        entry['grown_class_sets'] = grown
    steps = [dict(demo=v.positions[j]['demo_id'], t=v.positions[j]['t'], before=float(before[j]), after=float(after[j]))
             for j in outside]
    return entry, steps, v, q_rows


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
    ids = [d['id'] for d in D]
    mode = 'none' if (N == 1 or args.no_fewshot) else 'loo'
    unit = 'step' if (N == 1 or args.score_unit == 'step') else 'demo'
    assert unit == 'step' or args.B < N, f'B = {args.B} must be below N = {N} (3.5: N - B scoring demonstrations are left)'
    think = policy.form == 'think'
    grows = think and args.env == 'webarena' and not args.freeze_classes  # a class set also takes each teacher's own action
    t0 = time.time()
    positions = (think_positions(policy, envmod, D, mode, args.proposals, args.proposal_temperature, args.workers) if think
                 else build_positions(envmod, D, mode))
    n = len(positions)
    responses = {(i, t): nxt for i, d in enumerate(D) for t, (_s, _a, _c, nxt) in enumerate(envmod.demo_steps(d))}
    log(f'[{group}] N={N} mode={mode} unit={unit} steps={n} mean classes={np.mean([len(p["cands"]) for p in positions]):.1f}')
    positions0 = list(positions)
    view = View(positions, rows(policy, positions, range(n), [], args.workers))
    log(f'[{group}] base forwards done in {time.time() - t0:.0f}s')
    record = dict(status='running', version='ver1', method='boost2', env=args.env, group=group, K=N, prompt_mode=mode, demos=ids,
                  params=dict(n_demos=N, B=args.B, rounds=args.rounds, seed=args.seed, writer_temperature=args.writer_temperature,
                              format=args.format, show_wrong_action=not args.no_wrong_action, score_unit=unit,
                              probes=args.probes, refit=args.refit, line_search_iters=LINE_SEARCH_ITERS, smooth=0.0,
                              alpha_sum_cap=args.alpha_sum_cap, stop_below=args.stop_below, shrink=args.shrink, learning_rate=args.shrink, alpha_rule=args.alpha_rule,
                              min_gain=args.min_gain, writer_context=args.writer_context, freeze_classes=args.freeze_classes,
                              no_repick=args.no_repick, candidates=args.candidates, adopt=args.adopt,
                              **(dict(thought_samples=args.thought_samples, thought_temperature=args.thought_temperature,
                                      edge_z=args.edge_z) if args.adopt == 'sedge' else {})),
                  stage0=stage0(view.P, view.P.scores(), positions), feedbacks=[], rounds=[], started_utc=now())
    if think:
        record.update(policy='think')
        record['params'].update(proposals=args.proposals, proposal_temperature=args.proposal_temperature)
    sampled = hasattr(policy, 'samples')
    if sampled:
        record['params'].update(sampled_policy=dict(n=policy.n, temperature=policy.temperature, smooth=policy.eps))
    atomic_json(out_path, record)
    log(f"[{group}] stage0: mean step loss {record['stage0']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f}")

    texts, alphas, sels = [], [], []
    excluded, taken, ever_read, stop = set(), set(), set(), 'rounds'
    for k in range(1, args.rounds + 1):
        P, hs, positions = view.P, view.hs, view.positions
        F = P.scores(hs, alphas)
        losses = P.losses(F)
        g = 1.0 - np.exp(-losses)
        hi = min(1.0, args.alpha_sum_cap - sum(alphas)) if args.alpha_sum_cap else 1.0
        if hi < CAP_LEFT + 1e-9:  # the tolerance: 1 - (0.9 + 0.09 + 0.009) is 0.0010000000000000009 in floating point
            stop = 'coefficient sum at the cap'
            log(f'[{group}] round {k}: {stop} ({sum(alphas):.3f}); stop')
            break
        A = select_batch(losses, excluded | taken, args.B)
        if not A:
            stop = 'no candidate step left'
            log(f'[{group}] round {k}: {stop}; stop')
            break
        sel, read = scoring_mask(positions, A, unit)
        if args.alpha_rule == 'min':  # line searches on every step (T) and on the unread demonstrations (U)
            unseen = np.array([p['i'] not in read for p in positions], dtype=bool)
            if not unseen.any():
                stop = 'no unread demonstration (U is empty)'
                log(f'[{group}] round {k}: {stop}; stop')
                break
            sel = np.ones(n, dtype=bool)
        outside = [j for j in range(n) if sel[j]]
        if not outside:
            stop = 'no scoring step left'
            log(f'[{group}] round {k}: {stop}; stop')
            break
        ever_read.update(read)
        wrong = P.wrong_argmax(F)
        pi = np.exp(P.log_probs(F))
        shown, sit = [], []
        for j in A:
            p, w = positions[j], int(wrong[j])
            shown.append(dict(demo=p['demo_id'], t=p['t'], g=float(g[j]), loss=float(losses[j]), action=p['action'],
                              wrong_action=p['cands'][w] if w >= 0 else None, wrong_prob=float(pi[j, w]) if w >= 0 else None))
            sit.append((envmod.situation(p['state']), p['action'], responses[(p['i'], p['t'])], shown[-1]['wrong_action']))

        def steps_text(show_wrong):
            return [writer.b2_step_text(i, s, a, r, w if show_wrong else None) for i, (s, a, r, w) in enumerate(sit, 1)]
        seed = random.Random(f'{args.seed}:{group}:{k}').randrange(2 ** 30)
        if args.writer_context == 'trajectory':
            wprompt = writer.b2_traj_prompt(trajectory_blocks(envmod, positions, A, responses), steps_text(not args.no_wrong_action), args.format)
        else:
            wprompt = writer.b2_prompt(steps_text(not args.no_wrong_action), args.format)
        rnd = dict(round=k, B=shown, read_demos=[ids[i] for i in read],
                   scoring=dict(unit=unit, demos=sorted({positions[j]['demo_id'] for j in outside}), n_steps=len(outside)),
                   mean_loss=float(losses.mean()), top1_rate=float(P.top1(F).mean()), per_demo_loss=per_demo_means(losses, positions, ids),
                   line_search_hi=float(hi))
        cands, evs = [], []  # the round's candidate feedbacks (--candidates): log entries, and what an adoption needs
        draws, max_draws = 0, (1 if args.candidates == 1 else 3 * args.candidates)
        while len(cands) < args.candidates and draws < max_draws:  # M different texts; an empty or repeated one is drawn again
            c, draws = draws, draws + 1
            text, well, tries = write_one(policy.llm, wprompt, args.format, args.writer_temperature, seed + 100 * c)
            if not text or text in [x['feedback'] for x in cands]:
                continue
            entry, sc_steps, v, q_rows = line_search_eval(view, policy, text, texts, alphas, outside, sel, args.workers, grows, hi)
            if args.alpha_rule == 'min':  # alpha = nu * min(alpha_all, alpha_unseen); not eligible -> alpha 0 for the choice
                mr = min_rule(v, q_rows, alphas, unseen, hi, args.shrink, args.min_gain)
                entry.update(mr, alpha=mr['alpha_rule'] if mr['eligible'] else 0.0, reduction=mr['reduction_all'] if mr['eligible'] else 0.0)
            if args.adopt == 'sedge':  # the edge with sampled thoughts; the T = 0 edge stays in the log
                entry['edge_t0'] = entry['edge']
                entry['edge'] = (sampled_edge(policy, v.positions, outside, text, args.thought_samples, args.thought_temperature,
                                              args.seed, args.workers) if entry['alpha'] > 0 else
                                 dict(value=0.0, se=0.0, to_expert=0, off_expert=0, of=len(outside), skipped='alpha = 0'))
            cand = dict(candidate=c, feedback=text, well_formed=well, writer_samples=tries, **entry)
            if think:  # how the feedback changes the action written after the thought, on the scoring steps
                cand['greedy'] = greedy_moves(policy, v.positions, outside, text, args.workers)
            cands.append(cand)
            evs.append(dict(view=v, q_rows=q_rows, scoring_steps=sc_steps))
            if args.alpha_rule == 'min':
                log(f"[{group}] round {k} candidate {c}: alpha_all={entry['alpha_all']:.3f} alpha_unseen={entry['alpha_unseen']:.3f} "
                    f"-> alpha={entry['alpha_rule']:.3f} reduction on T={entry['reduction_all']:.4f}, on U per step="
                    f"{entry['reduction_unseen_per_step']:.4g} ({entry['unseen_steps']} steps) eligible={entry['eligible']}")
            log(f"[{group}] round {k} candidate {c} B={[(s['demo'], s['t']) for s in shown]} check={entry['check']:+.3f} "
                f"alpha={entry['alpha']:.3f} reduction={entry['reduction']:.4f} edge={entry['edge']['value']:+.3g} "
                f"(+{entry['edge']['to_expert']} -{entry['edge']['off_expert']}"
                + (f", se {entry['edge']['se']:.2f}" if 'se' in entry['edge'] else '') + f") well_formed={well} | {text[:100]!r}")
        pick = choose(cands, args.adopt, args.edge_z)
        # the round's own fields: the adopted candidate, else the one the rule ranks first among all (logged only)
        shown_c = pick if pick is not None else (max(range(len(cands)), key=lambda i: (
            (cands[i]['reduction'],) if args.adopt == 'loss' else (cands[i]['edge']['value'], cands[i]['reduction'])) + (-i,)) if cands else None)
        ev = None
        if shown_c is not None:
            rnd.update({x: y for x, y in cands[shown_c].items() if x != 'candidate'}, scoring_steps=evs[shown_c]['scoring_steps'],
                       writer_prompt_chars=len(wprompt))
            ev = dict(cands[shown_c], **evs[shown_c])
            text = cands[shown_c]['feedback']
        else:
            text = ''
            rnd.update(feedback='', well_formed=False, writer_samples=0, writer_prompt_chars=len(wprompt), check=0.0, alpha=0.0,
                       reduction=0.0, scoring_steps=[])
        if args.candidates > 1:
            rnd['candidates'] = [dict(c, chosen=(i == pick)) for i, c in enumerate(cands)]
            rnd['writer_draws'] = draws

        probes = []
        for name in args.probes:  # 6.4: the same B_k, another format / no wrong action; logged only
            fmt, show_wrong = PROBES[name]
            fmt = fmt or args.format
            pprompt = writer.b2_prompt(steps_text(show_wrong and not args.no_wrong_action), fmt)
            ptext, pwell, _ = write_one(policy.llm, pprompt, fmt, args.writer_temperature, seed + 1000 * (1 + list(PROBES).index(name)))
            pe = dict(probe=name, format=fmt, feedback=ptext, well_formed=pwell)
            if ptext:
                pentry, _steps, _v, _q = line_search_eval(view, policy, ptext, texts, alphas, outside, sel, args.workers, grows, hi)
                pe.update(pentry)
            probes.append(pe)
            log(f"[{group}] round {k} probe {name}: check={pe.get('check', 0):+.3f} alpha={pe.get('alpha', 0):.3f} "
                f"reduction={pe.get('reduction', 0):.4f} | {ptext[:80]!r}")
        if probes:
            rnd['probes'] = probes

        adopted = pick is not None
        rnd['adopted'] = adopted
        if ev is not None and ev['alpha'] > 0 and not adopted:
            rnd['rejected_by'] = 'edge'  # --adopt edge / sedge: a positive alpha but no candidate passes the edge rule
        if adopted:
            rest = [j for j in range(n) if not sel[j]]
            if rest:
                view, q_rest, _ = ev['view'].with_teacher(policy, text, texts, rest, args.workers, grows)
            else:  # --alpha_rule min: the teacher is already scored on every step
                view, q_rest = ev['view'], {}
            view.adopt({**ev['q_rows'], **q_rest})
            P = view.P
            before = P.losses(P.scores(view.hs[:-1], alphas))
            # --shrink / --learning_rate: the line search's alpha scaled by nu (--alpha_rule min: nu * min, already in alpha)
            a_k = ev['alpha'] if args.alpha_rule == 'min' else args.shrink * ev['alpha']
            texts.append(text)
            alphas.append(a_k)
            sels.append(sel)
            rnd['alpha_used'] = a_k
            record['feedbacks'].append(dict(text=text, alpha=a_k, alpha_line_search=ev['alpha'], round=k, read_demos=rnd['read_demos'],
                                            B=[(s['demo'], s['t']) for s in shown],
                                            **({x: ev[x] for x in ('alpha_all', 'alpha_unseen')} if args.alpha_rule == 'min' else {})))
            if args.refit and len(alphas) > 1:
                new = P.refit(view.hs, alphas, sels, list(range(len(alphas))))
                rnd['refit'] = dict(before=list(alphas), after=list(new))
                alphas = list(new)
                for f, a in zip(record['feedbacks'], alphas):
                    f['alpha'] = a
            after = P.losses(P.scores(view.hs, alphas))
            rnd['read_loss'] = dict(n_steps=len(rest), before=float(before[rest].sum()), after=float(after[rest].sum()))  # diagnostic
            rnd['mean_loss_after'] = float(after.mean())
            rnd['per_demo_loss_after'] = per_demo_means(after, view.positions, ids)
            if args.alpha_rule == 'min':
                lb = float(before.sum())
                assert after.sum() <= lb + 1e-7 * max(1.0, abs(lb)), ('the training loss rose', lb, float(after.sum()))
                rnd['unseen_loss'] = dict(demos=[ids[i] for i in range(N) if i not in read], n_steps=int(unseen.sum()),
                                          before=float(before[unseen].sum()), after=float(after[unseen].sum()))
            if args.no_repick:
                taken.update(A)
        else:
            excluded.update(A)
            rnd['mean_loss_after'] = rnd['mean_loss']
        rnd['excluded_steps'] = len(excluded)
        rnd['taken_steps'] = len(taken)
        record['rounds'].append(rnd)
        atomic_json(out_path, record)
        log(f"[{group}] round {k}: " + (f"adopted alpha={rnd['alpha_used']:.3f}"
                                        + (f" (min({ev['alpha_all']:.3f}, {ev['alpha_unseen']:.3f}) x {args.shrink:g})" if args.alpha_rule == 'min'
                                           else f" (line search {ev['alpha']:.3f} x {args.shrink:g})" if args.shrink != 1.0 else '')
                                        + f", mean loss {rnd['mean_loss']:.4f} -> {rnd['mean_loss_after']:.4f}"
                                        if adopted else f"not adopted ({rnd.get('rejected_by', 'alpha = 0')}), {len(A)} steps leave the candidates ({len(excluded)} excluded)"))
        if not adopted and args.alpha_sum_cap and hi < args.stop_below:
            # nothing was adopted, so the next round has the same small budget: with alpha <= hi a candidate rarely meets
            # --min_gain, and the remaining rounds would only repeat this one (seen in b2lr, 2026-12-15)
            stop = f'no adoption with less than {args.stop_below:g} left below the cap'
            log(f'[{group}] round {k}: {stop} ({sum(alphas):.3f}); stop')
            break

    P = view.P
    F = P.scores(view.hs, alphas)
    a = np.array(alphas) if alphas else np.zeros(0)
    n_rounds = len(record['rounds'])
    if grows:
        record['class_sets'] = dict(mean_start=float(np.mean([len(p['cands']) for p in positions0])),
                                    mean_final=float(np.mean([len(p['cands']) for p in view.positions])))
    record.update(status='complete', completed_utc=now(), final=dict(
        mean_step_loss=float(P.losses(F).mean()), top1_rate=float(P.top1(F).mean()), n_feedbacks=len(alphas),
        rounds=n_rounds, stop=stop, alpha_zero_rounds=float(np.mean([not r['adopted'] for r in record['rounds']])) if n_rounds else None,
        alpha_at_1=float(np.mean(a >= 1.0 - 1e-6)) if len(a) else None,
        alpha_between=float(np.mean((a > 0) & (a < 1.0 - 1e-6))) if len(a) else None,
        demos_read=len(ever_read), excluded_steps=len(excluded), taken_steps=len(taken), alpha_sum=float(a.sum())),
        llm_stats=dict(policy.llm.stats))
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
    log(f"[{group}] done: {len(alphas)} feedbacks in {n_rounds} rounds, mean step loss {record['stage0']['mean_step_loss']:.3f} -> "
        f"{record['final']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f} -> {record['final']['top1_rate']:.3f}")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--groups', default=None, help='comma-separated room types / sites (default: all in the demo file)')
    p.add_argument('--n_demos', type=int, required=True, help="the spec's N: D = the first N demonstrations of the pool")
    p.add_argument('--B', type=int, default=3, help='steps shown to the writer per round (N >= 2: B < N; N = 3: 2)')
    p.add_argument('--rounds', type=int, default=10, help="the spec's K; 0 = stage-0 diagnostics only")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--writer_temperature', type=float, default=1.0)
    p.add_argument('--format', default='rule_evidence', choices=tuple(writer.B2_FORMATS))
    p.add_argument('--probes', default='', help='comma-separated: rule, obs, nowrong (6.4, logged only)')
    p.add_argument('--no_wrong_action', action='store_true', help='6.4: the writer does not see the wrong action')
    p.add_argument('--score_unit', default='demo', choices=('demo', 'step'), help='6.4: step = every step outside B_k')
    p.add_argument('--no_fewshot', action='store_true', help='6.4 / 6.6: no demonstrations in any prompt')
    p.add_argument('--refit', action='store_true', help='re-line-search earlier coefficients after each adoption (3.7)')
    p.add_argument('--alpha_sum_cap', type=float, default=0.0, help='line search on [0, min(1, cap - sum of the coefficients)]; 0 = no cap')
    p.add_argument('--stop_below', type=float, default=0.0,
                   help='with --alpha_sum_cap: stop after a round that adopts nothing when less than this is left below the cap (0 = off)')
    p.add_argument('--no_repick', action='store_true', help='the steps of an adopted round are not read again')
    p.add_argument('--candidates', type=int, default=1, help='feedbacks written per round for the same B_k; one at most is adopted')
    p.add_argument('--adopt', default='loss', choices=('loss', 'edge', 'sedge'),
                   help='edge: alpha > 0 and more scoring steps fixed than broken by the teacher alone; sedge: the edge with sampled thoughts')
    p.add_argument('--thought_samples', type=int, default=8, help='--adopt sedge: thoughts sampled per scoring step and prompt')
    p.add_argument('--thought_temperature', type=float, default=0.7, help='--adopt sedge')
    p.add_argument('--edge_z', type=float, default=2.0, help='--adopt sedge: a candidate needs edge > edge_z * se')
    p.add_argument('--shrink', '--learning_rate', dest='shrink', type=float, default=1.0,
                   help='learning rate (shrinkage) nu in (0, 1]: an adopted feedback gets nu times the alpha of its line search')
    p.add_argument('--alpha_rule', default='scoring', choices=('scoring', 'min'),
                   help='scoring: the line search on the scoring steps; min: nu * min(alpha on every step, alpha on the unread demonstrations)')
    p.add_argument('--min_gain', type=float, default=0.0, help='--alpha_rule min: least loss reduction per step of the unread demonstrations')
    p.add_argument('--writer_context', default='steps', choices=('steps', 'trajectory'),
                   help='trajectory: the writer also sees the whole trajectory of each read step')
    p.add_argument('--freeze_classes', action='store_true', help='WebArena: the class sets of stage 0 for the whole run')
    p.add_argument('--sampled_policy', action='store_true',
                   help='--policy think: boosting on the mean over --thought_samples sampled thoughts (evaluation stays T = 0)')
    p.add_argument('--policy', default='score', choices=('score', 'think'),
                   help='score: the action right after the prompt (3.1); think: ReAct form, a thought first (boost/think.py)')
    p.add_argument('--proposals', type=int, default=5, help='--policy think, WebArena: samples of the action after the thought')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true', help='plain vLLM server (no prefix-cache reading)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.probes = [x for x in args.probes.split(',') if x]
    assert all(x in PROBES for x in args.probes), f'--probes: {sorted(PROBES)}'
    assert args.candidates >= 1 and not (args.refit and args.alpha_sum_cap), '--refit ignores --alpha_sum_cap: use one of them'
    assert args.adopt != 'sedge' or (args.policy == 'think' and args.thought_samples >= 2), '--adopt sedge: --policy think, >= 2 thoughts'
    assert 0.0 < args.shrink <= 1.0, '--shrink: nu in (0, 1]'
    assert args.shrink == 1.0 or not args.refit, '--shrink with --refit: not defined'
    assert args.alpha_rule == 'scoring' or (args.adopt == 'loss' and not args.refit and args.alpha_sum_cap), \
        '--alpha_rule min: with --adopt loss, --alpha_sum_cap, no --refit'
    assert not args.sampled_policy or (args.policy == 'think' and args.adopt != 'sedge'), '--sampled_policy: --policy think, not with --adopt sedge'

    envmod = load_env(args.env)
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
