"""ver1 boosting (spec_ver1 3.4-3.7, 3.10 'Boosting'): fit feedbacks and coefficients on K expert demonstrations.

Per group (ALFWorld task type / WebArena site), with D = the first K demonstrations of the pool:
  0. pi_theta's log-probs at every demonstration step (prompt rule 3.3: D_{-i} in the prompt for a step of d_i when
     K >= 2; no demonstrations for K = 1 or --no_fewshot). Stage-0 diagnostics (6.1) are written from these.
  per round k (at most --T):
  1. l_t, g_t under F_{k-1}                                                                         (① 3.4)
  2. d* = the demonstration with the largest mean step loss, A = its --m largest-loss steps (K = 1: A = the --m
     largest-loss steps, d* := A). The writer sees A and proposes --N notes. For each candidate c, q_c = pi_theta(.|s, c)
     on every step outside d*; keep c if sum_{t not in d*} [h_c(s_t, a_t) - E_{pi_{k-1}} h_c] > 0              (② 3.5)
  3. alpha_c in [0, 1] with dL_{\\d*}/dalpha = 0 (bisection; L is convex)                                (③ 3.6)
  4. adopt the candidate with the largest loss reduction on the steps outside d*; compute its q on d* too
     (--refit: re-line-search every earlier coefficient on its own held-out steps)                          (④ 3.7)
  Stop when no candidate passes or after T rounds.

Variants of the rounds (default: off, the spec as written):
  --smooth EPS   every distribution (pi_theta and each teacher) is mixed with the uniform one over the class set,
                 (1 - EPS) p + EPS / n, so the loss of one step is bounded and cannot hold d*, A and the adoption.
                 ver1/evaluate.py reads EPS from the group file and uses the same distributions.
  --adopt fix    a candidate also has to move the expert action into the first place on more steps outside d* than
                 it moves out of it (at its alpha, under F_{k-1} + alpha h).

Output: <out>/<group>.json (feedbacks + coefficients, per-round logs of 6.5, stage-0 diagnostics). Resumable: forward
results are cached in <out>/cache.sqlite and a group file with status 'complete' is skipped.

--policy think (ReAct form, boost/think.py): pi_theta and every teacher write a thought first (T = 0) and the action's
probability is read after it; the rounds are the same. On WebArena the class set of a step is pi_theta's own action
after its thought + the distinct valid actions among --proposals samples + the expert action, and it also takes the
own action of each teacher of the ensemble: a candidate is checked on the class sets that hold its action, and the
class sets of an adopted candidate are kept (pi_theta and the earlier teachers are scored again on the new actions).

  python ver1/boost.py --env alfworld --demos data/alfworld_demos.json --K 3 --port 8000 --out runs/v1/alf_K3
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import View, build_positions, greedy_moves, h_matrix, load_demos, rows, select_D, think_positions  # noqa: E402
from boost import writer  # noqa: E402
from boost.core import group_mask  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import make_policy  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402


def stage0(P, F, positions):
    l = P.losses(F)
    top = P.top1(F)
    per_demo = {}
    for k, p in enumerate(positions):
        per_demo.setdefault(p['demo_id'], []).append(dict(t=p['t'], loss=float(l[k]), top1=bool(top[k]), n_cands=len(p['cands'])))
    return dict(mean_step_loss=float(l.mean()), top1_rate=float(top.mean()), n_steps=len(l),
                per_demo={d: dict(mean_loss=float(np.mean([s['loss'] for s in v])), top1_rate=float(np.mean([s['top1'] for s in v])),
                                  steps=v) for d, v in per_demo.items()})


def run_group(args, envmod, group, pool, policy, log):
    out_path = args.out / f'{group}.json'
    if out_path.exists():
        import json
        prev = json.loads(out_path.read_text())
        if prev.get('status') == 'complete':
            log(f'[{group}] complete, skipped')
            return prev
    D = select_D(pool, args.K)
    mode = 'none' if (args.K == 1 or args.no_fewshot) else 'loo'
    think = policy.form == 'think'
    grows = think and args.env == 'webarena'  # a class set also takes each teacher's own action (boost/think.py)
    t0 = time.time()
    positions = (think_positions(policy, envmod, D, mode, args.proposals, args.proposal_temperature, args.workers) if think
                 else build_positions(envmod, D, mode))
    n = len(positions)
    log(f'[{group}] K={args.K} mode={mode} steps={n} mean classes={np.mean([len(p["cands"]) for p in positions]):.1f}')
    positions0 = list(positions)
    view = View(positions, rows(policy, positions, range(n), [], args.workers))
    P = view.P
    log(f'[{group}] base forwards done in {time.time() - t0:.0f}s')
    record = dict(status='running', version='ver1', env=args.env, group=group, K=args.K, prompt_mode=mode, demos=[d['id'] for d in D],
                  params=dict(m=args.m, N=args.N, T=args.T, seed=args.seed, writer_temperature=args.writer_temperature,
                              show_model_choice=args.show_model_choice, refit=args.refit, smooth=args.smooth, adopt=args.adopt),
                  stage0=stage0(P, P.scores(), positions), feedbacks=[], rounds=[], started_utc=now())
    if think:
        record.update(policy='think')
        record['params'].update(proposals=args.proposals, proposal_temperature=args.proposal_temperature)
    atomic_json(out_path, record)
    log(f"[{group}] stage0: mean step loss {record['stage0']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f}")

    texts, alphas, sels = [], [], []
    for k in range(1, args.T + 1):
        P, hs, positions = view.P, view.hs, view.positions
        F = P.scores(hs, alphas)
        losses = P.losses(F)
        if args.K >= 2:
            per_demo = {i: losses[[j for j, p in enumerate(positions) if p['i'] == i]].mean() for i in range(len(D))}
            d_star = max(per_demo, key=per_demo.get)
            in_d = [j for j, p in enumerate(positions) if p['i'] == d_star]
            A = sorted(in_d, key=lambda j: -losses[j])[:args.m]
            held = {d_star}
        else:
            per_demo = {0: losses.mean()}
            d_star = None
            A = sorted(range(n), key=lambda j: -losses[j])[:args.m]
            held = set(A)
        sel = group_mask(P.group, held)
        outside = [j for j in range(n) if sel[j]]
        if not outside:
            log(f'[{group}] round {k}: no step outside the held-out set; stop')
            break
        Fm = np.where(P.mask, F, -np.inf)
        steps_text = []
        for idx, j in enumerate(A, 1):
            p = positions[j]
            model_a = p['cands'][int(np.argmax(Fm[j]))] if args.show_model_choice else None
            steps_text.append(writer.v1_step_text(idx, envmod.situation(p['state']), p['action'], model_a))
        cands, wprompt = writer.write_candidates(policy.llm, writer.v1_prompt(steps_text), args.N, args.writer_temperature,
                                                 seed=random.Random(f'{args.seed}:{group}:{k}').randrange(2 ** 31))
        evals = []
        for c in cands:
            v, q_rows, grown = view.with_teacher(policy, c, texts, outside, args.workers, grows)
            ev = v.P.evaluate_candidate(v.P.scores(v.hs, alphas), h_matrix(v.P, v.base_rows, q_rows), sel)
            extra = {}
            if think:  # how the note changes the action written after the thought, on the steps outside d*
                extra = dict(greedy=greedy_moves(policy, v.positions, outside, c, args.workers))
                if grows:
                    extra['grown_class_sets'] = grown
            evals.append(dict(text=c, view=v, q_rows=q_rows, extra=extra, **ev))
            log(f"[{group}] round {k} cand check={ev['check']:+.3f} alpha={ev['alpha']:.3f} reduction={ev['reduction']:.4f} "
                + f"top1 +{ev['top1']['fixed']}/-{ev['top1']['broke']} "
                + (f"greedy +{extra['greedy']['fixed']}/-{extra['greedy']['broke']} " if think else '') + f"| {c[:100]!r}")
        passing = [e for e in evals if e['check'] > 0 and e['alpha'] > 0
                   and (args.adopt == 'loss' or e['top1']['fixed'] > e['top1']['broke'])]
        best = max(passing, key=lambda e: e['reduction']) if passing else None
        rnd = dict(round=k, d_star=None if d_star is None else D[d_star]['id'], A=[dict(demo=positions[j]['demo_id'], t=positions[j]['t'],
                   loss=float(losses[j]), action=positions[j]['action']) for j in A],
                   mean_loss=float(losses.mean()), per_demo_loss={D[i]['id'] if args.K >= 2 else 'all': float(v) for i, v in per_demo.items()},
                   writer_prompt_chars=len(wprompt),
                   candidates=[dict(text=e['text'], check=e['check'], alpha=e['alpha'], loss_before=e['loss_before'],
                                    loss_after=e['loss_after'], reduction=e['reduction'], top1=e['top1'], adopted=e is best,
                                    **e['extra'])
                               for e in evals])
        if best is None:
            rnd['stop'] = 'no candidate passed the check'
            record['rounds'].append(rnd)
            atomic_json(out_path, record)
            log(f'[{group}] round {k}: no candidate passed; stop')
            break
        rest = [j for j in range(n) if not sel[j]]
        view, q_rest, _ = best['view'].with_teacher(policy, best['text'], texts, rest, args.workers, grows)
        view.adopt({**best['q_rows'], **q_rest})
        P, hs = view.P, view.hs
        texts.append(best['text'])
        alphas.append(best['alpha'])
        sels.append(sel)
        record['feedbacks'].append(dict(text=best['text'], alpha=best['alpha'], round=k, held_out=sorted(map(str, held)),
                                        d_star=rnd['d_star']))
        if args.refit and len(hs) > 1:
            new = P.refit(hs, alphas, sels, list(range(len(hs))))
            rnd['refit'] = dict(before=list(alphas), after=list(new))
            alphas = new
            for f, a in zip(record['feedbacks'], alphas):
                f['alpha'] = a
        rnd['mean_loss_after'] = float(P.losses(P.scores(hs, alphas)).mean())
        record['rounds'].append(rnd)
        atomic_json(out_path, record)
        log(f"[{group}] round {k}: adopted alpha={best['alpha']:.3f}, mean loss {rnd['mean_loss']:.4f} -> {rnd['mean_loss_after']:.4f}")

    P = view.P
    F = P.scores(view.hs, alphas)
    a = np.array(alphas) if alphas else np.zeros(0)
    if grows:
        record['class_sets'] = dict(mean_start=float(np.mean([len(p['cands']) for p in positions0])),
                                    mean_final=float(np.mean([len(p['cands']) for p in view.positions])))
    record.update(status='complete', completed_utc=now(), final=dict(
        mean_step_loss=float(P.losses(F).mean()), top1_rate=float(P.top1(F).mean()), n_feedbacks=len(alphas),
        alpha_at_1=float(np.mean(a >= 1.0 - 1e-6)) if len(a) else None,
        alpha_between=float(np.mean((a > 0) & (a < 1.0 - 1e-6))) if len(a) else None),
        llm_stats=dict(policy.llm.stats))
    atomic_json(out_path, record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--groups', default=None, help='comma-separated task types / sites (default: all in the demo file)')
    p.add_argument('--K', type=int, required=True)
    p.add_argument('--m', type=int, default=3)
    p.add_argument('--N', type=int, default=5)
    p.add_argument('--T', type=int, default=5, help='0 = stage-0 diagnostics only')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--writer_temperature', type=float, default=1.0)
    p.add_argument('--show_model_choice', action='store_true', help='show the writer the action the model preferred (7)')
    p.add_argument('--refit', action='store_true', help='re-line-search earlier coefficients after each round (3.7)')
    p.add_argument('--no_fewshot', action='store_true', help='ablation 6.4: no demonstrations in any prompt')
    p.add_argument('--smooth', type=float, default=0.0, help='EPS: mix every distribution with the uniform one over the class set')
    p.add_argument('--adopt', default='loss', choices=('loss', 'fix'),
                   help='fix: a candidate also has to fix more first places than it breaks outside d*')
    p.add_argument('--policy', default='score', choices=('score', 'think'),
                   help='score: the action right after the prompt (spec_ver1 3.1); think: ReAct form, a thought first (boost/think.py)')
    p.add_argument('--proposals', type=int, default=5, help='--policy think, WebArena: samples of the action after the thought')
    p.add_argument('--proposal_temperature', type=float, default=0.7)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--no_read_cache', action='store_true', help='plain vLLM server (no prefix-cache reading)')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    envmod = load_env(args.env)
    data = load_demos(args.demos)
    assert data['env'] == args.env
    groups = args.groups.split(',') if args.groups else list(data['groups'])
    args.out.mkdir(parents=True, exist_ok=True)
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    policy = make_policy(args.policy, llm, envmod, KV(args.out / 'cache.sqlite'), eps=args.smooth)

    def log(msg):
        print(msg, flush=True)
        with open(args.out / 'log.txt', 'a') as f:
            f.write(f'{now()} {msg}\n')

    for g in groups:
        run_group(args, envmod, g, data['groups'][g], policy, log)


if __name__ == '__main__':
    main()
