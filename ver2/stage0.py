"""ver2 stage 0 (spec_ver2 6.1): checks on expert demonstrations before running episodes. No new episode is run.

Per group (ALFWorld task type / WebArena site), the demonstrations' transitions (s_t, a_t, s'_t) are the data:
  (0-a) residual loss   pi_theta's loss per token l_t / n_t on every transition; the highest-loss tokens with context
  (0-b) premise         candidate descriptions are written from the --m highest-loss transitions A; for each, the
                        world-model check (ver2 3.5) over transitions outside A and the action check (ver1 3.5, expert
                        actions, pi_theta without demonstrations) over steps outside A. Do sign and size go together?
  (0-c) gap             TaskLearner is run on the first half of the demonstrations (one demonstration = one 'trial');
                        on the transitions of the second half the token loss is compared for
                        (a) every adopted feedback in context, (b) ensemble alpha = 1, (c) boosted alphas.

  python ver2/stage0.py --env alfworld --demos data/alfworld_demos.json --n_demos 10 --port 8000 --out runs/v2/stage0
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ver2'))
from learner import TaskLearner  # noqa: E402
from boost import writer  # noqa: E402
from boost.core import Problem, group_mask, pad  # noqa: E402
from boost.envs import load as load_env  # noqa: E402
from boost.llm import LLM  # noqa: E402
from boost.models import Policy, WorldModel, lump, parallel_map  # noqa: E402
from boost.store import KV, atomic_json, now  # noqa: E402


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env', required=True, choices=('alfworld', 'webarena'))
    p.add_argument('--demos', type=Path, required=True)
    p.add_argument('--groups', default=None)
    p.add_argument('--n_demos', type=int, default=10)
    p.add_argument('--m', type=int, default=3)
    p.add_argument('--N', type=int, default=5)
    p.add_argument('--rounds_b', type=int, default=3, help='(0-b): writer calls per group (each yields N candidates)')
    p.add_argument('--T', type=int, default=5, help='(0-c): rounds per trial of the learner')
    p.add_argument('--topk', type=int, default=20)
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no_read_cache', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report', default='stage0.json', help='report file name in --out (per server: stage0_<server>.json)')
    args = p.parse_args()

    envmod = load_env(args.env)
    data = json.loads(args.demos.read_text())
    groups = args.groups.split(',') if args.groups else list(data['groups'])
    args.out.mkdir(parents=True, exist_ok=True)
    kv = KV(args.out / 'cache.sqlite')
    llm = LLM.from_port(args.port, read_cache=not args.no_read_cache)
    policy, wm = Policy(llm, envmod, kv), WorldModel(llm, envmod, kv, topk=args.topk)
    report = dict(version='ver2', stage=0, created_utc=now(), groups={})
    for g in groups:
        demos = data['groups'][g][:args.n_demos]
        steps = [(di, s, a, c, nxt) for di, d in enumerate(demos) for (s, a, c, nxt) in envmod.demo_steps(d)]
        targets = [envmod.wm_target(nxt) if hasattr(envmod, 'wm_target') else nxt for (_, _, _, _, nxt) in steps]

        # (0-a)
        base = parallel_map(lambda k: wm.base_classes(steps[k][1], steps[k][2], targets[k]), range(len(steps)), args.workers)
        per_tok = [float(-np.mean([r[y] for r, y in zip(b, yy)])) for (_, yy, b) in base]
        tok_losses = []
        for k, (cls, yy, b) in enumerate(base):
            ids = llm.tokenize(targets[k])
            for i, (r, y) in enumerate(zip(b, yy)):
                tok_losses.append((float(-r[y]), k, i, cls[i][y]))
        tok_losses.sort(reverse=True)
        worst = []
        for loss, k, i, tid in tok_losses[:30]:
            ids = llm.tokenize(targets[k])
            prefix = llm._post('/detokenize', dict(model=llm.model, tokens=ids[max(0, i - 8):i]))['prompt'] if i else ''
            tok = llm._post('/detokenize', dict(model=llm.model, tokens=[tid]))['prompt'] if tid != 151645 else '<|im_end|>'
            worst.append(dict(loss=loss, transition=k, position=i, context=prefix, token=tok))
        a_stats = dict(n_transitions=len(steps), mean_loss_per_token=float(np.mean(per_tok)),
                       quantiles=[float(x) for x in np.quantile(per_tok, [0.5, 0.75, 0.9, 0.99])], worst_tokens=worst)
        print(f"[{g}] (0-a) transitions={len(steps)} mean loss/token={a_stats['mean_loss_per_token']:.4f}", flush=True)

        # (0-b)
        P_wm_rows, P_y, P_group = [], [], []
        for k, (cls, yy, b) in enumerate(base):
            P_wm_rows += b
            P_y += yy
            P_group += [k] * len(b)
        bw, mw = pad(P_wm_rows)
        P_wm = Problem(bw, mw, P_y, P_group)
        span, pos = {}, 0
        for k, (_, _, b) in enumerate(base):
            span[k] = (pos, pos + len(b))
            pos += len(b)
        pol_base = parallel_map(lambda k: list(policy.log_probs(steps[k][1], steps[k][3], (), [[]])[0]), range(len(steps)), args.workers)
        bp, mp = pad(pol_base)
        P_pol = Problem(bp, mp, [steps[k][3].index(steps[k][2]) for k in range(len(steps))], list(range(len(steps))))
        order = sorted(range(len(steps)), key=lambda k: -per_tok[k])
        pairs = []
        for r in range(args.rounds_b):
            A = order[r * args.m:(r + 1) * args.m]
            if not A:
                break
            texts = [envmod.render_transition(steps[k][1], steps[k][2], targets[k]) for k in A]
            cands, _ = writer.write_candidates(llm, writer.v2_prompt(texts), args.N, 1.0,
                                               seed=random.Random(f'{args.seed}:{g}:b{r}').randrange(2 ** 31))
            outside = [k for k in range(len(steps)) if k not in A]
            for c in cands:
                q = parallel_map(lambda k: wm.teacher_rows(steps[k][1], steps[k][2], targets[k], base[k][0], [c]), outside, args.workers)
                h = np.zeros_like(P_wm.base)
                for k, rows in zip(outside, q):
                    lo, _ = span[k]
                    for i, row in enumerate(rows):
                        h[lo + i, :len(row)] = np.asarray(row) - np.asarray(base[k][2][i])
                h = P_wm.clean(h)
                chk_wm = P_wm.directional(P_wm.scores(), h, group_mask(P_wm.group, set(A)))
                qa = parallel_map(lambda k: list(policy.log_probs(steps[k][1], steps[k][3], (), [[c]])[0]), outside, args.workers)
                ha = np.zeros_like(P_pol.base)
                for k, row in zip(outside, qa):
                    ha[k, :len(row)] = np.asarray(row) - np.asarray(pol_base[k])
                chk_pol = P_pol.directional(P_pol.scores(), P_pol.clean(ha), group_mask(P_pol.group, set(A)))
                pairs.append(dict(text=c, A=A, check_world_model=chk_wm, check_action=chk_pol))
                print(f'[{g}] (0-b) wm={chk_wm:+.3f} action={chk_pol:+.3f} | {c[:80]!r}', flush=True)
        xs, ys = [x['check_world_model'] for x in pairs], [x['check_action'] for x in pairs]
        b_stats = dict(pairs=pairs, sign_agreement=float(np.mean([(x > 0) == (y > 0) for x, y in zip(xs, ys)])) if pairs else None,
                       spearman=spearman(xs, ys), pearson=float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 2 else None)
        print(f"[{g}] (0-b) sign agreement={b_stats['sign_agreement']} spearman={b_stats['spearman']}", flush=True)

        # (0-c)
        half = max(1, len(demos) // 2)
        learner = TaskLearner(envmod, policy, wm, m=args.m, N=args.N, T=args.T, seed=args.seed, workers=args.workers,
                              log=lambda s: print(f'[{g}] {s}', flush=True))
        for di in range(half):
            learner.after_trial(di + 1, [(steps[k][1], steps[k][2], targets[k]) for k in range(len(steps)) if steps[k][0] == di])
        held = [k for k in range(len(steps)) if steps[k][0] >= half]
        fbs = learner.feedbacks
        texts_all = [f['text'] for f in fbs if f['kind'] == 'record' or f['alpha'] > 0]

        def held_losses(k):
            cls, yy, b = base[k]
            s, a, t = steps[k][1], steps[k][2], targets[k]
            qs = [wm.teacher_rows(s, a, t, cls, [f['text']]) for f in fbs]
            ctx = wm.teacher_rows(s, a, t, cls, texts_all) if texts_all else b
            out = {}
            for name, alphas in (('b', [1.0] * len(fbs)), ('c', [f['alpha'] for f in fbs])):
                vals = []
                for i, y in enumerate(yy):  # positions have different class counts
                    F = np.asarray(b[i]) + sum(al * (np.asarray(q[i]) - np.asarray(b[i])) for al, q in zip(alphas, qs))
                    vals.append(-(F[y] - np.log(np.exp(F).sum())))
                out[name] = float(np.mean(vals))
            out['i'] = float(-np.mean([b[i][y] for i, y in enumerate(yy)]))
            out['a'] = float(-np.mean([ctx[i][y] for i, y in enumerate(yy)]))
            return out
        hl = parallel_map(held_losses, held, args.workers)
        c_stats = dict(n_fit_demos=half, n_held_transitions=len(held), n_feedbacks=len(fbs),
                       n_descriptions=sum(f['kind'] == 'description' for f in fbs), n_records=sum(f['kind'] == 'record' for f in fbs),
                       alphas=[f['alpha'] for f in fbs if f['kind'] == 'description'],
                       check_fail_rate=float(np.mean([not c['adopted'] for r in learner.rounds for rr in r['rounds']
                                                      for c in rr.get('candidates', [])] or [np.nan])),
                       held_loss_per_token={k: float(np.mean([x[k] for x in hl])) for k in ('i', 'a', 'b', 'c')} if hl else None,
                       feedbacks=fbs)
        print(f"[{g}] (0-c) held-out loss/token {c_stats['held_loss_per_token']}", flush=True)
        report['groups'][g] = {'0-a': a_stats, '0-b': b_stats, '0-c': c_stats}
        atomic_json(args.out / args.report, report)


if __name__ == '__main__':
    main()
