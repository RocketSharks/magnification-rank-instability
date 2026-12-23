"""Data-free tests for the standalone reference code."""

import unittest
from itertools import product

import numpy as np

from audit import (METRICS, auc_by_pattern, auc_endpoints, audit, bootstrap_audit,
                   compare_selection, inclusion_probabilities, independent_policy,
                   list_turnover, summarize)


class AuditTests(unittest.TestCase):
    def test_illustration(self):
        y, scores, q = [0, 1], [[.1, .8], [.2, .9]], [.5, .5]
        endpoints = auc_endpoints(auc_by_pattern(y, scores), q)
        self.assertEqual(endpoints, dict(worst=1., same=1., cross=.5, mixed=.75))
        metrics = audit(y, scores, q)
        self.assertEqual(metrics["strict_worsened"], .5)
        self.assertEqual(metrics["shared_control_strict_reversed"], 0.)

    def test_independent_policy(self):
        for k, expected in [(3, .84375), (4, .73828125)]:
            patterns, q = independent_policy(k, .75)
            self.assertEqual(len(q), 2**k - 1)
            self.assertEqual(patterns[0], (0,))
            self.assertAlmostEqual(q.sum(), 1.)
            self.assertAlmostEqual(q[:k].sum(), expected)
        self.assertIsNone(auc_endpoints([[.4, .5], [.5, .8]], [0., 1.])["cross"])

    def test_pair_states_and_control_by_enumeration(self):
        y, scores = np.array([1, 0, 1, 0]), np.array([[0, 2, 1], [1, 0, 2], [1, 1, 1], [1, 2, 0]])
        q = np.array([.23, .35, .42])
        got = audit(y, scores, q)
        same = q*q / (q@q)
        omega = 1 - q@q
        delta, up, down, ties, cp, ct = (0.,)*6
        for i, j in product([0, 2], [1, 3]):
            h = lambda s, t: int(scores[i,s] > scores[j,t]) + .5*int(scores[i,s] == scores[j,t])
            for r, s, t in product(range(3), repeat=3):
                if s == t:
                    continue
                a, b, w = h(r, r), h(s, t), same[r]*q[s]*q[t]/omega/4
                delta += (b-a)*w
                up += (a == 0 and b == 1)*w
                down += (a == 1 and b == 0)*w
                ties += (a != b and .5 in (a, b))*w
            for r, s in product(range(3), repeat=2):
                a, b, w = h(r, r), h(s, s), same[r]*same[s]/4
                cp += (abs(a-b) == 1.)*w
                ct += (abs(a-b) == .5)*w
        for name, expected in zip([METRICS[k] for k in (2, 3, 4, 5, 6, 7, 8, 9)],
                                  (delta, up, down, ties, up+down+ties, omega*delta, cp, ct), strict=True):
            self.assertAlmostEqual(got[name], expected)

    def test_bootstrap_fixed_fits_and_fold_validation(self):
        y = [0, 1, 0, 1]
        scores = np.array([[0, 2], [1, 3], [0, 2], [1, 3]])
        q = [.5, .5]
        folds = [(range(4), y, [scores, -scores]), (range(4, 8), y, [scores])]
        result = bootstrap_audit(folds, q, draws=500)
        self.assertLess(result["n_valid"], 500)
        for metric in METRICS:
            expected = (2*audit(y, scores, q)[metric] + audit(y, -scores, q)[metric])/3
            self.assertAlmostEqual(result["metrics"][metric]["estimate"], expected)
        with self.assertRaises(ValueError):
            bootstrap_audit([folds[0], folds[0]], q, draws=500)

    def test_selection_uses_development_and_lexical_tie(self):
        y, q = [0, 1], [.5, .5]
        dev = {"B": [[0, 0], [1, 1]], "A": [[0, 0], [1, 1]], "C": [[1, 1], [0, 0]]}
        test = {"A": dev["C"], "B": dev["B"], "C": dev["A"]}
        results = compare_selection(y, dev, y, test, q)
        for v in results.values():
            self.assertEqual(v["candidate"], "A")
            self.assertEqual(v["test_auc"]["mixed"], 0.)

    def test_redraw_decomposition_and_conditional_denominators(self):
        scores = [[.90, .75], [.60, .45], [.50, .80], [.70, .40]]
        y = [1, 1, 0, 0]
        q = [.5, .5]
        a = audit(y, scores, q)
        self.assertEqual(a["strict_improved"], .1875)
        self.assertEqual(a["strict_worsened"], .1875)
        self.assertEqual(a["conditional_correction"], .5)
        self.assertEqual(a["conditional_flip"], .3)
        self.assertEqual(a["cross_control_strict_reversed"], .125)
        self.assertEqual(a["redraw_mean"], .25)
        self.assertEqual(a["mean_squared_pair_shift"], .125)
        self.assertEqual(a["state_changed"], a["redraw_mean"] + a["mean_squared_pair_shift"])
        self.assertEqual(a["redraw_mean_bound"], .46875)
        self.assertAlmostEqual(a["redraw_fraction_of_bound"], 8/15)
        boot = bootstrap_audit([(range(4), y, [scores])], q, draws=200)
        points = {key: item["estimate"] for key, item in boot["metrics"].items()}
        self.assertEqual(summarize(points), a)

    def test_cross_redraw_by_enumeration(self):
        scores = np.array([[0, 4, 6], [2, 6, 3]])
        q = np.array([.2, .3, .5])
        cross = [(i, j) for i, j in product(range(3), repeat=2) if i != j]
        strict = tie = 0.
        for (i, j), (s, t) in product(cross, repeat=2):
            w = q[i]*q[j]*q[s]*q[t]/(1-q@q)**2
            first = np.sign(scores[0, i] - scores[1, j])
            second = np.sign(scores[0, s] - scores[1, t])
            strict += w*(first*second < 0)
            tie += w*(abs(first-second) == 1)
        result = audit([1, 0], scores, q)
        self.assertAlmostEqual(result["cross_control_strict_reversed"], strict)
        self.assertAlmostEqual(result["cross_control_tie_transitions"], tie)
        self.assertIsNone(result["mean_squared_pair_shift"])
        self.assertNotIn("conditional_flip", result)

    def test_list_turnover_by_enumeration(self):
        scores = np.array([[.9, .6], [.8, .6], [.4, .7], [.5, .1]])
        q = np.array([.25, .75])
        expected = np.zeros(4)
        for masks in product(range(2), repeat=4):
            row = scores[range(4), masks]
            cutoff = np.sort(row)[-3]
            selected = row > cutoff
            ties = row == cutoff
            membership = selected + ties*((3-selected.sum())/ties.sum())
            expected += np.prod(q[list(masks)])*membership
        np.testing.assert_allclose(inclusion_probabilities(scores, q, 3), expected)
        result = list_turnover(scores, q, .60)
        self.assertEqual(result["reviewed"], .75)
        self.assertAlmostEqual(result["turnover"], 1-expected@expected/3)
        self.assertEqual(list_turnover(scores, q, 1.)["turnover"], 0.)
        with self.assertRaises(ValueError):
            list_turnover(np.ones((4, 2)), q, .5)

    def test_undefined_ratios(self):
        a = audit([1, 0], [[3, 4], [1, 2]], [.5, .5])
        self.assertIsNone(a["conditional_correction"])
        self.assertIsNone(a["redraw_fraction_of_bound"])
        self.assertEqual(a["conditional_flip"], 0.)

    def test_perfect_ranking_across_all_subsets(self):
        for scales, dropout in product((3, 4), (.25, .50, .75, 1.)):
            _, q = independent_policy(scales, dropout)
            a = audit([1, 0], np.tile([[1], [0]], (1, len(q))), q)
            self.assertEqual(a["redraw_mean_bound"], 0.)
            self.assertEqual(a["mean_squared_pair_shift"], 0.)
            self.assertIsNone(a["redraw_fraction_of_bound"])
            self.assertIsNone(a["conditional_correction"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            audit([0, 1], [[0, 1], [1, 2]], [1, 0])
        with self.assertRaises(ValueError):
            audit([0, 0], [[0, 1], [1, 2]], [.5, .5])
        with self.assertRaises(ValueError):
            audit([0, 1], [[0, 1], [1, 2]], [.5, .7])


if __name__ == "__main__":
    unittest.main()
