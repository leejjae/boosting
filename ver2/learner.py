"""ver2 learner: world-model boosting over the transitions of one task (spec_ver2 3.1-3.9, 3.11).

State kept per task (reset when the task changes, spec_ver2 7 'task 단위'):
  transitions  (state, action, target)   target = the environment's response text (ALFWorld: the observation;
                                         WebArena: what changed on the page)
  per transition: lumped class ids, y, log pi_theta rows (one row per token position)
  feedbacks    description (alpha boosted, may be re-fit) | record (alpha = 1, never re-fit)
               each with A (the transitions shown when it was written) and its teacher rows per transition

after_trial(new transitions)
  3.10-3   pi_theta and every existing feedback's teacher on the new transitions
  3.9      re-fit every description's alpha on the transitions outside its own A (others fixed)
  3.4-3.7  up to T rounds: A = the m transitions with the largest loss per token; the writer proposes N descriptions;
           keep those with sum_{(t,i), t not in A} [h_c(x, s'_ti) - E_{pi_{k-1}} h_c] > 0; alpha by line search;
           adopt the largest reduction of L_{\\A}; no candidate passes -> A becomes one observation record (alpha 1)
policy_scores(state, cands)  (3.8)
  log pi_k(a|s) = log pi_theta + sum_desc alpha_j (log q_j - log pi_theta) + (log q_rec - log pi_theta), where q_rec
  reads every record in one prompt (3.11: records all have alpha 1).
"""
import random
import time

import numpy as np

from boost import writer
from boost.core import Problem, ensemble_log_policy, group_mask, pad
from boost.models import parallel_map
from boost.store import now


class TaskLearner:
    def __init__(self, envmod, policy, wm, m=3, N=5, T=5, writer_temperature=1.0, refit=True, seed=0, workers=16,
                 min_token_loss=0.0, kinds='both', no_check=False, log=print):
        assert kinds in ('both', 'descriptions', 'records')
        self.kinds, self.no_check = kinds, no_check  # ablations 6.3: feedback kinds, adopt without the check
        self.env, self.policy, self.wm = envmod, policy, wm
        self.m, self.N, self.T, self.writer_temperature = m, N, T, writer_temperature
        self.refit, self.seed, self.workers, self.min_token_loss, self.log = refit, seed, workers, min_token_loss, log
        self.transitions, self.feedbacks, self.rounds = [], [], []
        self.cls, self.y, self.base = {}, {}, {}    # transition id -> class ids / y / lumped base rows
        self.rows = {}                              # (feedback id, transition id) -> lumped teacher rows

    # ---- persistence --------------------------------------------------------------------------------------------
    def to_dict(self):
        return dict(transitions=self.transitions, feedbacks=self.feedbacks, rounds=self.rounds)

    def load(self, d):
        """Restore after a crash; every forward is re-read from the KV cache."""
        self.transitions, self.feedbacks, self.rounds = d['transitions'], d['feedbacks'], d['rounds']
        ids = [t['id'] for t in self.transitions]
        self._base_for(ids)
        for f in self.feedbacks:
            self._teacher_for(f, ids)

    # ---- forwards -----------------------------------------------------------------------------------------------
    def _base_for(self, tids):
        todo = [t for t in tids if t not in self.base]

        def one(tid):
            tr = self.transitions[tid]
            return self.wm.base_classes(tr['state'], tr['action'], tr['target'])
        for tid, (c, y, b) in zip(todo, parallel_map(one, todo, self.workers)):
            self.cls[tid], self.y[tid], self.base[tid] = c, y, b

    def _teacher_for(self, f, tids, text=None):
        fid = f['id'] if f else None
        todo = [t for t in tids if (fid, t) not in self.rows]
        texts = [text if text is not None else f['text']]

        def one(tid):
            tr = self.transitions[tid]
            return self.wm.teacher_rows(tr['state'], tr['action'], tr['target'], self.cls[tid], texts)
        out = parallel_map(one, todo, self.workers)
        res = {}
        for tid, r in zip(todo, out):
            res[tid] = r
            if fid is not None:
                self.rows[(fid, tid)] = r
        return res

    # ---- the problem over token positions -------------------------------------------------------------------------
    def _problem(self):
        base_rows, y, group, self._span = [], [], [], {}
        for tr in self.transitions:
            tid = tr['id']
            self._span[tid] = (len(base_rows), len(base_rows) + len(self.base[tid]))
            base_rows += self.base[tid]
            y += self.y[tid]
            group += [tid] * len(self.base[tid])
        base, mask = pad(base_rows)
        return Problem(base, mask, y, group)

    def _h(self, P, rows_by_tid):
        h = np.zeros_like(P.base)
        for tid, rows in rows_by_tid.items():
            lo, hi = self._span[tid]
            b = self.base[tid]
            for i, r in enumerate(rows):
                h[lo + i, :len(r)] = np.asarray(r) - np.asarray(b[i])
        return P.clean(h)

    def _h_feedback(self, P, f):
        return self._h(P, {t['id']: self.rows[(f['id'], t['id'])] for t in self.transitions})

    def _transition_losses(self, P, F):
        l = P.losses(F)
        return {tid: (float(l[lo:hi].sum()), hi - lo) for tid, (lo, hi) in self._span.items()}

    # ---- after a trial ---------------------------------------------------------------------------------------------
    def after_trial(self, trial, new):
        """new: [(state, action, target)] of the finished trial (in order). Returns the round logs of this trial."""
        t0 = time.time()
        start = len(self.transitions)
        for k, (s, a, tgt) in enumerate(new):
            self.transitions.append(dict(id=start + k, trial=trial, t=k, state=s, action=a, target=tgt))
        new_ids = list(range(start, len(self.transitions)))
        self._base_for(new_ids)
        for f in self.feedbacks:
            self._teacher_for(f, new_ids)
        P = self._problem()
        hs = [self._h_feedback(P, f) for f in self.feedbacks]
        alphas = [f['alpha'] for f in self.feedbacks]
        trial_log = dict(trial=trial, n_transitions=len(self.transitions), new_transitions=len(new_ids), rounds=[])
        F0 = P.scores(hs, alphas)
        trial_log['token_loss_before'] = float(P.losses(F0).mean()) if len(P) else None

        # 3.9: re-fit the descriptions
        desc = [j for j, f in enumerate(self.feedbacks) if f['kind'] == 'description']
        if self.refit and desc:
            sels = [group_mask(P.group, set(f['A'])) for f in self.feedbacks]
            new_alphas = P.refit(hs, alphas, sels, desc)
            trial_log['refit'] = [dict(id=self.feedbacks[j]['id'], before=alphas[j], after=new_alphas[j]) for j in desc]
            alphas = new_alphas
            for f, a in zip(self.feedbacks, alphas):
                f['alpha'] = float(a)

        # 3.4-3.7 rounds
        for r in range(1, self.T + 1):
            F = P.scores(hs, alphas)
            tl = self._transition_losses(P, F)
            order = sorted(tl, key=lambda tid: -tl[tid][0] / max(tl[tid][1], 1))
            A = order[:self.m]
            top_tok = tl[A[0]][0] / max(tl[A[0]][1], 1) if A else 0.0
            rnd = dict(round=r, A=A, A_token_loss=[tl[t][0] / max(tl[t][1], 1) for t in A], mean_token_loss=float(P.losses(F).mean()))
            if not A or top_tok <= self.min_token_loss:
                rnd['stop'] = 'no transition with loss above the threshold'
                trial_log['rounds'].append(rnd)
                break
            sel = group_mask(P.group, set(A))
            outside = [t['id'] for t in self.transitions if t['id'] not in set(A)]
            texts = [self.env.render_transition(self.transitions[t]['state'], self.transitions[t]['action'],
                                                self.transitions[t]['target']) for t in A]
            seed = random.Random(f'{self.seed}:{trial}:{r}:{len(self.feedbacks)}').randrange(2 ** 31)
            if self.kinds == 'records':
                cands, wprompt = [], ''
            else:
                cands, wprompt = writer.write_candidates(self.policy.llm, writer.v2_prompt(texts), self.N, self.writer_temperature, seed=seed)
            evals = []
            for c in cands:
                rows = self._teacher_for(None, outside, text=c) if outside else {}
                h = self._h(P, rows)
                ev = P.evaluate_candidate(F, h, sel) if outside else dict(check=0.0, alpha=0.0, loss_before=0.0, loss_after=0.0, reduction=0.0)
                evals.append(dict(text=c, rows=rows, h=h, well_formed=writer.v2_well_formed(c), **ev))
                self.log(f"  trial {trial} round {r} cand check={ev['check']:+.3f} alpha={ev['alpha']:.3f} "
                         f"red={ev['reduction']:.3f} | {c[:90]!r}")
            passing = [e for e in evals if e['check'] > 0 and e['alpha'] > 0]
            best = max(passing, key=lambda e: e['reduction']) if passing else None
            if self.no_check and evals:  # ablation: adopt every candidate, each line-searched on top of the previous ones
                for e in sorted(evals, key=lambda e: -e['reduction']):
                    fid = f'f{len(self.feedbacks)}'
                    a = P.line_search(P.scores(hs, alphas), e['h'], sel)
                    f = dict(id=fid, kind='description', text=e['text'], alpha=float(a), A=A, trial=trial, round=r, no_check=True)
                    for tid, rows in e['rows'].items():
                        self.rows[(fid, tid)] = rows
                    self._teacher_for(f, A)
                    self.feedbacks.append(f)
                    hs.append(self._h_feedback(P, f))
                    alphas.append(f['alpha'])
                rnd.update(adopted='all', candidates=[dict(text=e['text'], check=e['check'], alpha=e['alpha'],
                                                           reduction=e['reduction']) for e in evals],
                           mean_token_loss_after=float(P.losses(P.scores(hs, alphas)).mean()))
                trial_log['rounds'].append(rnd)
                continue
            if best is None and self.kinds == 'descriptions':
                rnd['stop'] = 'no candidate passed (descriptions only: no record)'
                rnd['candidates'] = [dict(text=e['text'], check=e['check'], alpha=e['alpha'], reduction=e['reduction']) for e in evals]
                trial_log['rounds'].append(rnd)
                break
            fid = f'f{len(self.feedbacks)}'
            if best is not None:
                f = dict(id=fid, kind='description', text=best['text'], alpha=float(best['alpha']), A=A, trial=trial, round=r)
                for tid, rows in best['rows'].items():
                    self.rows[(fid, tid)] = rows
                self._teacher_for(f, A)
            else:
                lines = [self.env.record_line(self.transitions[t]['state'], self.transitions[t]['action'], self.transitions[t]['target'])
                         for t in A]
                f = dict(id=fid, kind='record', text=writer.record_text(lines), alpha=1.0, A=A, trial=trial, round=r)
                self._teacher_for(f, [t['id'] for t in self.transitions])
            self.feedbacks.append(f)
            hs.append(self._h_feedback(P, f))
            alphas.append(f['alpha'])
            rnd.update(writer_prompt_chars=len(wprompt), adopted=fid, adopted_kind=f['kind'], adopted_alpha=f['alpha'],
                       candidates=[dict(text=e['text'], check=e['check'], alpha=e['alpha'], reduction=e['reduction'],
                                        loss_before=e['loss_before'], loss_after=e['loss_after'], well_formed=e['well_formed'],
                                        adopted=e is best) for e in evals],
                       mean_token_loss_after=float(P.losses(P.scores(hs, alphas)).mean()))
            trial_log['rounds'].append(rnd)
            self.log(f"  trial {trial} round {r}: {f['kind']} alpha={f['alpha']:.3f} token loss "
                     f"{rnd['mean_token_loss']:.4f} -> {rnd['mean_token_loss_after']:.4f}")
        F = P.scores(hs, alphas)
        trial_log.update(token_loss_after=float(P.losses(F).mean()) if len(P) else None, seconds=round(time.time() - t0, 1),
                         feedbacks=[dict(id=f['id'], kind=f['kind'], alpha=f['alpha']) for f in self.feedbacks], completed_utc=now())
        self.rounds.append(trial_log)
        return trial_log

    # ---- acting (3.8) ----------------------------------------------------------------------------------------------
    def teacher_sets(self):
        desc = [f for f in self.feedbacks if f['kind'] == 'description' and f['alpha'] > 0]
        recs = [f for f in self.feedbacks if f['kind'] == 'record']
        sets = [[f['text']] for f in desc] + ([[f['text'] for f in recs]] if recs else [])
        alphas = [f['alpha'] for f in desc] + ([1.0] if recs else [])
        return sets, alphas

    def policy_scores(self, state, cands, demos=()):
        """(ensemble log pi_k over cands, log pi_theta over cands)."""
        sets, alphas = self.teacher_sets()
        lps = self.policy.log_probs(state, cands, demos, [[]] + sets)
        return ensemble_log_policy(lps[0], lps[1:], alphas), lps[0]
