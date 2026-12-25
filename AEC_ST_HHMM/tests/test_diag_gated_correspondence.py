import unittest

import numpy as np

from AEC_ST_HHMM import AECSTHHMMConfig, fit_aec_st_hhmm
from AEC_ST_HHMM.model.diag_gated_correspondence import (
    DiagGatedDirectionalPosterior,
)
from AEC_ST_HHMM.simulation import make_scenario


class DiagGatedDirectionalTests(unittest.TestCase):
    def test_matrix_normalization_and_expected_log_shape(self):
        factor = DiagGatedDirectionalPosterior(2, 3)
        availability = np.array([[True, False, True], [True, True, False]])
        expected = factor.expected_log_correspondence(availability)
        self.assertEqual(expected.shape, (2, 3, 3, 3))
        self.assertTrue(np.all(np.isfinite(expected[availability])))
        np.testing.assert_allclose(factor.mean_matrix().sum(axis=2), 1.0)
        self.assertTrue(np.all(np.diagonal(factor.direction_mean, axis1=1, axis2=2) == 0))

    def test_diagonal_and_offdiagonal_evidence_update_distinct_components(self):
        factor = DiagGatedDirectionalPosterior(1, 3)
        availability = np.ones((1, 5), dtype=bool)
        diagonal = np.zeros((1, 5, 3, 3))
        diagonal[0, :, 0, 0] = 1.0
        factor.update_from_joint_responsibilities(diagonal, availability)
        high_reliability = float(factor.reliability_mean[0])
        self.assertGreater(high_reliability, 0.8)

        offdiagonal = np.zeros((1, 5, 3, 3))
        offdiagonal[0, :, 0, 2] = 1.0
        factor.update_from_joint_responsibilities(offdiagonal, availability)
        self.assertLess(float(factor.reliability_mean[0]), 0.8)
        self.assertGreater(float(factor.direction_mean[0, 0, 2]), 0.8)
        self.assertLess(float(factor.direction_mean[0, 0, 1]), 0.2)

    def test_two_cluster_direction_is_deterministic(self):
        factor = DiagGatedDirectionalPosterior(2, 2)
        direction = factor.direction_mean
        np.testing.assert_allclose(np.diagonal(direction, axis1=1, axis2=2), 0.0)
        np.testing.assert_allclose(direction.sum(axis=2), 1.0)
        self.assertTrue(np.all(np.isfinite(factor.expected_log_matrix())))

    def test_missing_cells_do_not_change_posterior_counts(self):
        factor = DiagGatedDirectionalPosterior(1, 3)
        availability = np.array([[True, False]])
        joint = np.zeros((1, 2, 3, 3))
        joint[0, 0, 0, 0] = 1.0
        joint[0, 1, 0, 2] = 100.0
        factor.update_from_joint_responsibilities(joint, availability)
        self.assertAlmostEqual(float(factor.reliability_a[0]), 9.0)
        self.assertAlmostEqual(float(factor.reliability_b[0]), 2.0)
        self.assertAlmostEqual(float(factor.directional_delta[0, 0, 2]), 0.3)

    def test_end_to_end_parent_child_vi_exposes_dg_posteriors(self):
        scenario = make_scenario(
            "mixed_length",
            n_subjects=8,
            n_sources=3,
            n_clusters=3,
            n_states=2,
            lengths=[14, 9, 5],
            missing_rate=0.2,
            random_state=107,
        )
        config = AECSTHHMMConfig(
            n_clusters=3,
            n_states=2,
            correspondence_structure="diag_gated_directional",
            max_iter=4,
            min_iter=2,
            initial_hmm_iterations=1,
            local_variational_iterations=1,
            consensus_anchor_strength=0.5,
            anchor_warm_start_iters=2,
            random_state=107,
        )
        result = fit_aec_st_hhmm(scenario.data, config)
        self.assertEqual(result.correspondence_mode, "adaptive_diag_gated_directional")
        self.assertEqual(result.reliability_mean.shape, (3,))
        self.assertEqual(result.directional_mean.shape, (3, 3, 3))
        np.testing.assert_allclose(result.correspondence_matrix.sum(axis=2), 1.0)
        self.assertTrue(np.all(np.isfinite(result.correspondence_matrix)))
        self.assertTrue(np.all(np.isfinite(result.correspondence_entry_variance)))
        self.assertTrue(np.all(np.isnan(result.transfer_weights[~result.availability])))


if __name__ == "__main__":
    unittest.main()
