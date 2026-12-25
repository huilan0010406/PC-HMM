import unittest

import numpy as np

from AEC_ST_HHMM.model.global_update import (
    update_global_clusters,
    update_source_allocations,
)
from AEC_ST_HHMM.model.hmm_update import GaussianHMM
from AEC_ST_HHMM.model.negative_transfer import compute_negative_transfer
from AEC_ST_HHMM.model.state_agreement import compute_state_agreement
from AEC_ST_HHMM.model.transfer_update import update_transfer_weight


class TransferModuleTests(unittest.TestCase):
    def setUp(self):
        self.model = GaussianHMM(
            np.array([0.5, 0.5]),
            np.array([[0.8, 0.2], [0.1, 0.9]]),
            np.array([[0.0], [2.0]]),
            np.array([[[1.0]], [[0.7]]]),
        )

    def test_identical_models_have_zero_penalty(self):
        penalty = compute_negative_transfer(self.model, self.model.copy())
        self.assertAlmostEqual(penalty, 0.0, places=9)

    def test_state_agreement_matches_formula(self):
        gamma = np.array([[0.9, 0.1], [0.2, 0.8]])
        expected = float(np.mean(np.sum(gamma * gamma, axis=1)))
        self.assertAlmostEqual(compute_state_agreement(gamma, gamma), expected)

    def test_variance_reduces_adjusted_evidence(self):
        stable = update_transfer_weight(4.0, [4.0, 4.0, 4.0])
        unstable = update_transfer_weight(4.0, [-8.0, 8.0, -8.0])
        self.assertGreater(stable.weight, unstable.weight)
        self.assertGreater(unstable.variance, stable.variance)

    def test_source_allocation_is_exact_convex_combination(self):
        global_q = np.array([[0.8, 0.2]])
        local_q = np.array([[[0.1, 0.9]]])
        weights = np.array([[0.25]])
        result = update_source_allocations(global_q, local_q, weights)
        np.testing.assert_allclose(result[0, 0], 0.25 * global_q[0] + 0.75 * local_q[0, 0])

    def test_missing_sources_do_not_enter_global_pool(self):
        source_q = np.array([[[0.9, 0.1]], [[0.0, 1.0]]])
        result = update_global_clusters(
            source_q,
            np.ones((2, 1)),
            np.array([[True], [False]]),
        )
        self.assertGreater(result[0, 0], result[0, 1])


if __name__ == "__main__":
    unittest.main()
