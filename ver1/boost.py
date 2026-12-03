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

Output: <out>/<group>.json (feedbacks + coefficients, per-round logs of 6.5, stage-0 diagnostics). Resumable: forward
results are cached in <out>/cache.sqlite and a group file with status 'complete' is skipped.

  python ver1/boost.py --env alfworld --demos data/alfworld_demos.json --K 3 --port 8000 --out runs/v1/alf_K3
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v1common import build_positions, h_matrix, load_demos, problem, rows, select_D  # noqa: E402
from boost import writer  # noqa: E402
from boost.core import group_mask  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import Policy  # noqa: E402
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
    positions = build_positions(envmod, D, mode)
    n = len(positions)
    log(f'[{group}] K={args.K} mode={mode} steps={n} mean classes={np.mean([len(p["cands"]) for p in positions]):.1f}')
    t0 = time.time()
    base_rows = rows(policy, positions, range(n), [], args.workers)
    P = problem(positions, base_rows)
    log(f'[{group}] base forwards done in {time.time() - t0:.0f}s')
    record = dict(status='running', version='ver1', env=args.env, group=group, K=args.K, prompt_mode=mode, demos=[d['id'] for d in D],
                  params=dict(m=args.m, N=args.N, T=args.T, seed=args.seed, writer_temperature=args.writer_temperature,
                              show_model_choice=args.show_model_choice, refit=args.refit),
                  stage0=stage0(P, P.scores(), positions), feedbacks=[], rounds=[], started_utc=now())
    atomic_json(out_path, record)
    log(f"[{group}] stage0: mean step loss {record['stage0']['mean_step_loss']:.3f}, expert top-1 {record['stage0']['top1_rate']:.3f}")

    hs, alphas, sels = [], [], []
    for k in range(1, args.T + 1):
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
            q_rows = rows(policy, positions, outside, [c], args.workers)
            h = h_matrix(P, base_rows, q_rows)
            ev = P.evaluate_candidate(F, h, sel)
            evals.append(dict(text=c, h=h, q_rows=q_rows, **ev))
            log(f"[{group}] round {k} cand check={ev['check']:+.3f} alpha={ev['alpha']:.3f} reduction={ev['reduction']:.4f} | {c[:100]!r}")
        passing = [e for e in evals if e['check'] > 0 and e['alpha'] > 0]
        best = max(passing, key=lambda e: e['reduction']) if passing else None
        rnd = dict(round=k, d_star=None if d_star is None else D[d_star]['id'], A=[dict(demo=positions[j]['demo_id'], t=positions[j]['t'],
                   loss=float(losses[j]), action=positions[j]['action']) for j in A],
                   mean_loss=float(losses.mean()), per_demo_loss={D[i]['id'] if args.K >= 2 else 'all': float(v) for i, v in per_demo.items()},
                   writer_prompt_chars=len(wprompt),
                   candidates=[dict(text=e['text'], check=e['check'], alpha=e['alpha'], loss_before=e['loss_before'],
                                    loss_after=e['loss_after'], reduction=e['reduction'], adopted=e is best) for e in evals])
        if best is None:
            rnd['stop'] = 'no candidate passed the check'
            record['rounds'].append(rnd)
            atomic_json(out_path, record)
            log(f'[{group}] round {k}: no candidate passed; stop')
            break
        rest = [j for j in range(n) if not sel[j]]
        q_rest = rows(policy, positions, rest, [best['text']], args.workers)
        h = h_matrix(P, base_rows, {**best['q_rows'], **q_rest})
        hs.append(h)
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

    F = P.scores(hs, alphas)
    a = np.array(alphas) if alphas else np.zeros(0)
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
    policy = Policy(llm, envmod, KV(args.out / 'cache.sqlite'))

    def log(msg):
        print(msg, flush=True)
        with open(args.out / 'log.txt', 'a') as f:
            f.write(f'{now()} {msg}\n')

    for g in groups:
        run_group(args, envmod, g, data['groups'][g], policy, log)


if __name__ == '__main__':
    main()
