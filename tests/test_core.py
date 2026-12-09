"""Checks of boost/core.py against the worked example of spec_ver1 appendix B and the identities of appendices A-C."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.core import Problem, cap_sum, ensemble_log_policy, group_mask, normalize, pad, smooth  # noqa: E402
from boost.models import classes_from_base, lump  # noqa: E402


def example():
    """Appendix B: two steps outside d*, actions (open cabinet, open drawer, go to sink)."""
    base = np.log([[0.2, 0.5, 0.3], [0.3, 0.4, 0.3]])
    h = np.array([[1.0, -0.5, 0.0], [1.0, -0.5, 0.0]])
    return Problem(base, np.ones_like(base, bool), [0, 1], [0, 1]), h


class TestCore(unittest.TestCase):
    def test_check_value(self):
        P, h = example()
        F = P.scores()
        self.assertAlmostEqual(P.directional(F, h), 0.45, places=10)
        # <g, h> equals the check (appendix B step 9)
        self.assertAlmostEqual(float(np.sum(P.gradient(F) * h)), 0.45, places=10)

    def test_line_search_example(self):
        P, h = example()
        F = P.scores()
        self.assertAlmostEqual(P.directional(F + 0.5 * h, h), 0.06, delta=0.01)
        self.assertAlmostEqual(P.directional(F + 0.6 * h, h), -0.02, delta=0.01)
        a = P.line_search(F, h)
        self.assertAlmostEqual(a, 0.57, delta=0.01)
        r = P.evaluate_candidate(F, h, None)
        self.assertGreater(r['reduction'], 0)

    def test_derivative_matches_finite_difference(self):
        rng = np.random.default_rng(0)
        base = np.log(rng.dirichlet(np.ones(6), size=8))
        P = Problem(base, np.ones_like(base, bool), rng.integers(0, 6, 8), np.arange(8))
        h = rng.normal(size=base.shape)
        F = P.scores()
        for a in (0.0, 0.3, 0.9):
            eps = 1e-5
            fd = (P.loss(F + (a + eps) * h) - P.loss(F + (a - eps) * h)) / (2 * eps)
            self.assertAlmostEqual(-P.directional(F + a * h, h), fd, places=5)

    def test_padding_and_selection(self):
        base, mask = pad([list(normalize([0.0, 1.0])), list(normalize([0.0, 1.0, 2.0]))])
        P = Problem(base, mask, [0, 2], ['d0', 'd1'])
        h = P.clean(np.array([[1.0, 0.0, 99.0], [0.0, 0.0, 1.0]]))
        self.assertEqual(h[0, 2], 0.0)
        sel = group_mask(P.group, {'d0'})
        self.assertEqual(sel.tolist(), [False, True])
        self.assertGreater(P.line_search(P.scores(), h, sel), 0)

    def test_alpha_clipped_and_rejected(self):
        P, h = example()
        F = P.scores()
        self.assertEqual(P.line_search(F, -h), 0.0)  # fails the check
        self.assertEqual(P.line_search(F, 0.01 * h), 1.0)  # still descending at the upper bound

    def test_ensemble_alpha_one_is_teacher(self):
        lp, lq = normalize([0.0, 1.0, 2.0]), normalize([2.0, 0.0, 1.0])
        np.testing.assert_allclose(ensemble_log_policy(lp, [lq], [1.0]), lq)
        np.testing.assert_allclose(ensemble_log_policy(lp, [lq], [0.0]), lp)

    def test_refit_reduces_loss(self):
        rng = np.random.default_rng(1)
        base = np.log(rng.dirichlet(np.ones(4), size=20))
        P = Problem(base, np.ones_like(base, bool), rng.integers(0, 4, 20), np.arange(20))
        hs = [rng.normal(size=base.shape) for _ in range(3)]
        alphas = [1.0, 1.0, 1.0]
        before = P.loss(P.scores(hs, alphas))
        new = P.refit(hs, alphas, [None, None, None], [0, 1, 2], sweeps=3)
        self.assertLessEqual(P.loss(P.scores(hs, new)), before + 1e-9)


class TestLump(unittest.TestCase):
    def test_base_exact_and_teacher_imputed(self):
        base = dict(ids=[7], logprobs=[math.log(0.1)], topk=[{1: math.log(0.6), 2: math.log(0.2)}])
        cls, y = classes_from_base(base, k=2)
        self.assertEqual(cls, [[1, 2, 7]])
        self.assertEqual(y, [2])
        row = lump(base, cls)[0]
        np.testing.assert_allclose(np.exp(row), [0.6, 0.2, 0.1, 0.1], atol=1e-9)
        teacher = dict(ids=[7], logprobs=[math.log(0.5)], topk=[{1: math.log(0.3), 9: math.log(0.15)}])
        trow = np.exp(lump(teacher, cls)[0])
        self.assertAlmostEqual(float(trow.sum()), 1.0, places=9)
        self.assertGreater(trow[2], trow[0])  # the observed token is exact under the teacher


class TestVariants(unittest.TestCase):
    """--smooth (bounded log-probs), the top-1 count of a candidate (--adopt fix) and --alpha_sum_cap."""

    def test_smooth_is_a_mixture_with_the_uniform(self):
        lp = normalize([0.0, -40.0, -3.0, -1e9])
        np.testing.assert_array_equal(smooth(lp, 0.0), lp)
        s = smooth(lp, 0.05)
        self.assertAlmostEqual(float(np.exp(s).sum()), 1.0, places=12)
        np.testing.assert_allclose(np.exp(s), 0.95 * np.exp(lp) + 0.05 / 4, atol=1e-12)
        self.assertGreaterEqual(float(s.min()), math.log(0.05 / 4) - 1e-12)  # the floor
        self.assertEqual(int(np.argmax(s)), int(np.argmax(lp)))  # the order is kept: pi_theta's choice does not move

    def test_smooth_bounds_the_loss_and_h(self):
        n, eps = 20, 0.05
        base = smooth(normalize([0.0] + [-60.0] * (n - 1)), eps)  # one-hot on class 0
        q = smooth(normalize([-60.0, 0.0] + [-60.0] * (n - 2)), eps)  # one-hot on class 1
        bound = math.log(n / eps)
        self.assertLessEqual(float(np.max(np.abs(q - base))), bound)
        P = Problem(base[None], np.ones((1, n), bool), [1], [0])
        self.assertLessEqual(float(P.losses(P.scores())[0]), bound)

    def test_top1_counts(self):
        base = np.log([[0.6, 0.4], [0.6, 0.4], [0.4, 0.6]])  # y = 1, 0, 1: wrong, right, right
        P = Problem(base, np.ones_like(base, bool), [1, 0, 1], [0, 1, 2])
        h = np.array([[-2.0, 2.0], [-2.0, 2.0], [0.0, 0.0]])  # pushes class 1 on the first two steps
        r = P.evaluate_candidate(P.scores(), h, np.array([True, True, True]), hi=1.0)
        self.assertEqual(r['top1']['of'], 3)
        if r['alpha'] > 0.11:  # log(0.6/0.4)/4 = 0.101: past it both steps flip
            self.assertEqual((r['top1']['fixed'], r['top1']['broke']), (1, 1))
        r0 = P.evaluate_candidate(P.scores(), np.zeros_like(h), None)
        self.assertEqual((r0['top1']['fixed'], r0['top1']['broke'], r0['top1']['of']), (0, 0, 3))

    def test_cap_sum(self):
        self.assertEqual(cap_sum([0.2, 0.3], 1.0), [0.2, 0.3])
        self.assertEqual(cap_sum([1.0, 1.0], None), [1.0, 1.0])
        c = cap_sum([1.0, 1.0, 1.0, 0.666, 1.0], 1.0)
        self.assertAlmostEqual(sum(c), 1.0, places=12)
        self.assertAlmostEqual(c[3] / c[0], 0.666, places=12)  # the ratios are kept

    def test_capped_ensemble_never_takes_what_every_prompt_rejects(self):
        """sum alpha > 1 gives pi_theta a negative exponent: an action pi_theta rejects most can win although no
        teacher prefers it. With the sum capped at 1 the ensemble is a geometric mean and cannot do that."""
        lp = np.log([0.90, 0.0999, 0.0001])
        q1 = np.log([0.05, 0.90, 0.05])
        q2 = np.log([0.90, 0.05, 0.05])
        free = ensemble_log_policy(lp, [q1, q2], [1.0, 1.0])
        self.assertEqual(int(np.argmax(free)), 2)  # nobody's choice
        capped = ensemble_log_policy(lp, [q1, q2], cap_sum([1.0, 1.0], 1.0))
        self.assertIn(int(np.argmax(capped)), (0, 1))


if __name__ == '__main__':
    unittest.main()
