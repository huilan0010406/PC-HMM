"""Verify gap-time likelihoods and the target-rate calibration."""
import itertools
import unittest

import numpy as np

from ..model.variational_hmm import BayesianGaussianHMM, collect_statistics
from ..simulation.targeted_revision_estimators import (
    calibrate_observation_intercept, masked_collect_statistics, masked_forward_backward,
)


class TestTargetedRevisionEstimators(unittest.TestCase):
    def setUp(self):
        self.posterior = BayesianGaussianHMM(np.array([4., 2.]), np.array([[8., 2.], [1., 6.]]),
            np.array([[-1.], [1.]]), np.array([4., 4.]), np.ones((2, 1, 1))/4, np.full(2, 4.))

    def test_forward_backward_keeps_gap_transitions(self):
        y = np.array([[-0.9], [np.nan], [1.2]])
        actual = masked_forward_backward(y, self.posterior)
        pi = self.posterior.expected_log_initial()
        a = self.posterior.expected_log_transition()
        emit = self.posterior.expected_log_emission(y[[0, 2]])
        paths = list(itertools.product((0, 1), repeat=3))
        weights = np.array([np.exp(pi[p[0]]+a[p[0],p[1]]+a[p[1],p[2]]+emit[0,p[0]]+emit[1,p[2]]) for p in paths])
        self.assertAlmostEqual(actual.log_likelihood, np.log(weights.sum()))
        expected = [sum(w for w,p in zip(weights,paths) if p[1]==k)/weights.sum() for k in range(2)]
        np.testing.assert_allclose(actual.gamma[1], expected)
        stats = masked_collect_statistics([y], self.posterior)
        self.assertAlmostEqual(stats.transitions.sum(), 2.)
        self.assertAlmostEqual(stats.occupancy.sum(), 2.)
        self.assertAlmostEqual(stats.initial.sum(), 1.)

    def test_fully_observed_path_matches_original(self):
        data = [np.array([[-0.9], [0.1], [1.2]])]
        actual = masked_collect_statistics(data, self.posterior)
        expected = collect_statistics(data, self.posterior)
        np.testing.assert_array_equal(actual.transitions, expected.transitions)
        np.testing.assert_array_equal(actual.first_moment, expected.first_moment)
        self.assertEqual(actual.weighted_log_likelihood, expected.weighted_log_likelihood)

    def test_calibration_has_common_expected_rate(self):
        states = np.array([0, 1, 1, 0, 0] * 12)
        for slope in (0, -1, -2):
            intercept = calibrate_observation_intercept(states, slope, .8)
            probs = 1/(1+np.exp(-(intercept+slope*(states==1))))
            self.assertAlmostEqual(probs.mean(), .8)
            if slope:
                self.assertLess(probs[states==1].mean(), probs[states==0].mean())


if __name__ == "__main__":
    unittest.main()
