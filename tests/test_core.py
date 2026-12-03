"""Checks of boost/core.py against the worked example of spec_ver1 appendix B and the identities of appendices A-C."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from boost.core import Problem, ensemble_log_policy, group_mask, normalize, pad  # noqa: E402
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


if __name__ == '__main__':
    unittest.main()
