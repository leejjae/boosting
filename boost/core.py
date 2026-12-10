"""Pure math of the boosting rounds: spec_ver1 3.2-3.7 + appendices A-C, spec_ver2 3.3-3.7, 3.9 + appendices A-C.

A *position* p is one classification example.
  ver1: one demonstration step; the classes are the actions selectable in that state; y = the expert action.
  ver2: one token position (t, i) of an environment response; the classes are a lumped vocabulary (top-k tokens of
        pi_theta, the observed token, and one 'other' class holding the rest of the mass); y = the observed token.
Arrays are padded to the widest position; padded classes have mask False and never receive probability.

  base[p, c]  log pi_theta(c | x_p), normalized over the valid classes of p        F_0 = base
  h[p, c]     log q(c | x_p) - log pi_theta(c | x_p)  (weak learner, 0 on padding)  F_k = F_{k-1} + alpha_k h_k
  y[p]        index of the correct class
  group[p]    the unit a round holds out: ver1 = demonstration (d*), or step for K = 1 (A); ver2 = transition (A)

Nothing here calls an LLM; every quantity is arithmetic on stored forward log-probs (spec_ver1 3.6 'LLM을 다시 부르지
않는다').
"""
import numpy as np


def masked_log_softmax(F, mask):
    F = np.where(mask, F, -np.inf)
    m = np.max(F, axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.log(np.sum(np.exp(F - m), axis=1, keepdims=True)) + m
    return np.where(mask, F - z, -np.inf)


def normalize(logps):
    """Renormalize a 1-D list of log-probs over its entries (log-sum-exp)."""
    a = np.asarray(logps, dtype=np.float64)
    m = np.max(a)
    if not np.isfinite(m):
        return np.full_like(a, -np.log(len(a)))
    return a - (m + np.log(np.sum(np.exp(a - m))))


def smooth(logps, eps):
    """log((1 - eps) p + eps / n) for a normalized 1-D list of log-probs p over n classes (eps = 0: unchanged).
    Mixing with the uniform distribution bounds every log-prob below by log(eps / n), so one step cannot hold an
    unbounded loss and h = log q - log pi_theta is bounded by log(n / eps)."""
    a = np.asarray(logps, dtype=np.float64)
    if not eps:
        return a
    return np.logaddexp(np.log1p(-eps) + a, np.log(eps / len(a)))


def cap_sum(alphas, cap):
    """The coefficients scaled so that their sum is at most `cap` (None or 0: unchanged). With cap = 1 the exponent of
    pi_theta in pi_k ∝ pi_theta^(1 - sum alpha) prod q_j^alpha_j is never negative."""
    alphas = [float(a) for a in alphas]
    s = sum(alphas)
    if not cap or s <= cap:
        return alphas
    return [a * cap / s for a in alphas]


class Problem:
    def __init__(self, base, mask, y, group):
        self.base = np.asarray(base, dtype=np.float64)
        self.mask = np.asarray(mask, dtype=bool)
        self.y = np.asarray(y, dtype=np.int64)
        self.group = np.asarray(group)
        assert self.base.shape == self.mask.shape and self.y.shape == (self.base.shape[0],)
        assert np.all(self.mask[np.arange(len(self.y)), self.y]), 'the correct class must be a valid class'
        self.base = np.where(self.mask, self.base, 0.0)
        self.rows = np.arange(len(self.y))

    def __len__(self):
        return len(self.y)

    # ---- the model -------------------------------------------------------------------------------------------
    def clean(self, h):
        h = np.asarray(h, dtype=np.float64)
        assert h.shape == self.base.shape
        return np.where(self.mask & np.isfinite(h), h, 0.0)

    def scores(self, hs=(), alphas=()):
        """F_k = log pi_theta + sum_j alpha_j h_j (spec 3.2 / 3.3)."""
        F = self.base.copy()
        for h, a in zip(hs, alphas):
            if a:
                F = F + a * h
        return F

    def log_probs(self, F):
        return masked_log_softmax(F, self.mask)

    def losses(self, F):
        """l_p = -log pi_k(y_p | x_p) per position."""
        return -self.log_probs(F)[self.rows, self.y]

    def gradient(self, F):
        """Appendix A: g_p(c) = 1[c = y_p] - pi_k(c | x_p)."""
        g = -np.exp(self.log_probs(F))
        g[self.rows, self.y] += 1.0
        return np.where(self.mask, g, 0.0)

    def top1(self, F):
        """1 where the correct class has the highest score."""
        Fm = np.where(self.mask, F, -np.inf)
        return (np.argmax(Fm, axis=1) == self.y).astype(np.float64)

    def wrong_argmax(self, F):
        """Per position, the index of the highest-scoring class other than the correct one (-1: the correct class is
        the only one). It is the class with the smallest gradient g_p(c) = -pi(c | x_p) (spec_boosting2 3.5 (2))."""
        Fm = np.where(self.mask, F, -np.inf)
        Fm[self.rows, self.y] = -np.inf
        j = np.argmax(Fm, axis=1)
        return np.where(np.isfinite(Fm[self.rows, j]), j, -1)

    # ---- check and line search (appendix B, C) --------------------------------------------------------------
    def directional(self, F, h, sel=None):
        """sum_p [h(x_p, y_p) - E_{c ~ pi(.|x_p)} h(x_p, c)] over the selected positions, pi = softmax(F).
        At F = F_{k-1} this is the check of spec 3.5 (= <g, h>); in general it is -dL/dalpha (appendix B)."""
        p = np.exp(self.log_probs(F))
        per = h[self.rows, self.y] - np.sum(np.where(self.mask, p * h, 0.0), axis=1)
        return float(np.sum(per if sel is None else per[sel]))

    def loss(self, F, sel=None):
        l = self.losses(F)
        return float(np.sum(l if sel is None else l[sel]))

    def line_search(self, F, h, sel=None, hi=1.0, iters=60, tol=1e-6):
        """alpha in [0, hi] with dL/dalpha = 0 (spec 3.6). L is convex in alpha (appendix C), so the root is unique;
        dL/dalpha(0) >= 0 -> 0 (the candidate fails the check), dL/dalpha(hi) <= 0 -> hi."""
        if self.directional(F, h, sel) <= 0:
            return 0.0
        if self.directional(F + hi * h, h, sel) >= 0:
            return hi
        lo, up = 0.0, hi
        for _ in range(iters):
            mid = 0.5 * (lo + up)
            if self.directional(F + mid * h, h, sel) > 0:
                lo = mid
            else:
                up = mid
            if up - lo < tol:
                break
        return 0.5 * (lo + up)

    def evaluate_candidate(self, F, h, sel, hi=1.0):
        """Check value, alpha and loss reduction on the selected positions for one candidate weak learner; top1 = how
        the candidate at its alpha moves the correct class into (fixed) or out of (broke) the first place there."""
        check = self.directional(F, h, sel)
        alpha = self.line_search(F, h, sel, hi=hi) if check > 0 else 0.0
        before = self.loss(F, sel)
        after = self.loss(F + alpha * h, sel) if alpha else before
        pick = slice(None) if sel is None else sel
        t0, t1 = self.top1(F)[pick] > 0, self.top1(F + alpha * h)[pick] > 0
        return dict(check=check, alpha=alpha, loss_before=before, loss_after=after, reduction=before - after,
                    top1=dict(fixed=int(np.sum(~t0 & t1)), broke=int(np.sum(t0 & ~t1)), of=int(len(t0))))

    def refit(self, hs, alphas, sels, which, hi=1.0, sweeps=1):
        """Coordinate re-line-search of the coefficients listed in `which` (spec_ver1 3.7, spec_ver2 3.9): each alpha_j
        is re-fit with the others fixed, on its own held-out selection sels[j]; the loss is jointly convex in the
        coefficients (spec_ver2 appendix C), so the sweep never increases it on the shared positions."""
        alphas = list(alphas)
        for _ in range(sweeps):
            for j in which:
                F_minus = self.scores(hs, [a if i != j else 0.0 for i, a in enumerate(alphas)])
                alphas[j] = self.line_search(F_minus, hs[j], sels[j], hi=hi)
        return alphas


def group_mask(groups, excluded):
    """Boolean selection of the positions whose group is NOT in `excluded`."""
    excluded = set(excluded)
    return np.array([g not in excluded for g in groups], dtype=bool)


def pad(rows, fill=0.0):
    """List of 1-D lists -> (array padded with `fill`, mask)."""
    width = max(len(r) for r in rows) if rows else 1
    out = np.full((len(rows), width), fill, dtype=np.float64)
    mask = np.zeros((len(rows), width), dtype=bool)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
        mask[i, :len(r)] = True
    return out, mask


def ensemble_log_policy(log_p, log_qs, alphas):
    """Action-time ensemble (spec_ver1 3.8, spec_ver2 3.8) over one candidate list:
    log pi_k(a|s) = log pi_theta(a|s) + sum_j alpha_j (log q_j(a|s) - log pi_theta(a|s)), renormalized."""
    lp = np.asarray(log_p, dtype=np.float64)
    F = lp.copy()
    for lq, a in zip(log_qs, alphas):
        if a:
            F = F + a * (np.asarray(lq, dtype=np.float64) - lp)
    return normalize(F)
