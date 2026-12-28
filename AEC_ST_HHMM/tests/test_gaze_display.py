"""Regression tests for the parent display. No participant data or photos."""

import unittest
from itertools import product

import numpy as np

from analysis import gaze_parents as gaze
from analysis import gaze_layout as layout
from analysis import gaze_style as style


def model(span, offset):
    xy = np.array([[-span, 0.0], [0.0, 0.06], [span, -0.02]])
    return dict(
        initial=np.array([0.2, 0.5, 0.3]),
        transition=np.array([[0.484, 0.216, 0.300], [0.1, 0.7, 0.2], [0.1, 0.3, 0.6]])
        + np.array([[offset, -offset, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        means=xy,
        covariances=np.array([np.eye(2) * v for v in (0.002, 0.003, 0.004)]),
    )


def likelihood(hmm):
    """Direct Gaussian HMM likelihood for two synthetic observations."""

    def density(h, x):
        s = hmm["covariances"][h]
        d = np.array(x) - hmm["means"][h]
        return np.exp(-0.5 * d @ np.linalg.solve(s, d)) / (2 * np.pi * np.sqrt(np.linalg.det(s)))

    return sum(
        hmm["initial"][i]
        * density(i, [0.01, 0.04])
        * hmm["transition"][i, j]
        * density(j, [0.13, 0.03])
        for i, j in product(range(3), repeat=2)
    )


class DisplayTest(unittest.TestCase):
    def setUp(self):
        self.wide = model(0.28, 0.004)
        self.narrow = model(0.14, 0.0)
        self.c = np.array([[0.19, 0.81], [0.34, 0.66]])
        self.a = style.permute(self.wide, [2, 0, 1])
        self.b = style.permute(self.narrow, [1, 2, 0])
        self.view = gaze.prepare([self.a, self.b], self.c)

    def test_display_distance(self):
        view = gaze.prepare([self.b, self.a], self.c)
        self.assertEqual(view["fitted_ids"], (1, 2))
        left, right = map(gaze.separation, view["parents"])
        self.assertLess(left, right)
        x, y, z = self.narrow["means"]
        expected = sum(np.linalg.norm(v) for v in (x - y, x - z, y - z)) / 3
        self.assertAlmostEqual(left, expected)

    def test_animal_local_numbers(self):
        self.assertEqual(self.view["fitted_ids"], (2, 1))
        self.assertEqual(self.view["display_ids"], (1, 2))
        self.assertEqual(self.view["column_labels"], ("P1", "P2"))

    def test_columns_follow_display(self):
        np.testing.assert_array_equal(self.view["correspondence"], self.c[:, ::-1])
        np.testing.assert_array_equal(self.view["correspondence"].argmax(1), [0, 0])

    def test_match_first_and_permute_both_indices(self):
        self.assertEqual(self.view["state_orders"], ((2, 0, 1), (1, 2, 0)))
        for observed, original in zip(self.view["parents"], [self.narrow, self.wide]):
            for field in style.FIELDS:
                np.testing.assert_array_equal(observed[field], original[field])

    def test_right_minus_left(self):
        expected = 100 * (self.wide["transition"] - self.narrow["transition"])
        np.testing.assert_array_equal(gaze.transition_difference(self.view), expected)

    def test_round_last(self):
        # .488 and .484 display as .49 and .48. The true gain is 0.4 pp.
        self.assertAlmostEqual(gaze.transition_difference(self.view)[0, 0], 0.4)
        self.assertEqual(gaze.signed_values(self.view)[0, 0], 0)

    def test_two_sigma_axes(self):
        theta = 0.64
        v = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        w, h, angle = layout.ellipse_axes(v @ np.diag([0.04, 0.01]) @ v.T)
        np.testing.assert_allclose([w / 2, h / 2], [0.4, 0.2])
        self.assertAlmostEqual(abs(np.cos(np.radians(angle) - theta)), 1.0)
        self.assertEqual(layout.ARROW_MIN, 0.12)

    def test_tv_invariance(self):
        self.assertAlmostEqual(gaze.tv(self.view["correspondence"]), gaze.tv(self.c))

    def test_predictive_mixture_invariance(self):
        parents = [self.a, self.b]
        before = self.c @ [likelihood(m) for m in parents]
        view = gaze.prepare(parents, self.c)
        after = view["correspondence"] @ [likelihood(m) for m in view["parents"]]
        np.testing.assert_allclose(before, after, rtol=1e-13)
        np.testing.assert_array_equal(self.c, [[0.19, 0.81], [0.34, 0.66]])
        for src, dest in zip(parents, view["parents"][::-1]):
            for field in style.FIELDS:
                self.assertFalse(np.shares_memory(src[field], dest[field]))

    def test_repeated_order_is_stable(self):
        again = gaze.display_order(self.view)
        for field in ("fitted_ids", "state_orders", "display_ids", "column_labels"):
            self.assertEqual(again[field], self.view[field])
        np.testing.assert_array_equal(again["correspondence"], self.view["correspondence"])
        for a, b in zip(again["parents"], self.view["parents"]):
            for key in style.FIELDS:
                np.testing.assert_array_equal(a[key], b[key])

    def test_invalid_correspondence(self):
        with self.assertRaises(ValueError):
            gaze.prepare([self.a, self.b], np.array([[0.5, 0.6], [0.2, 0.8]]))
