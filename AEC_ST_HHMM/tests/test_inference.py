import unittest

import numpy as np

from AEC_ST_HHMM import AECSTHHMMConfig, fit_aec_st_hhmm
from AEC_ST_HHMM.evaluation import adjusted_rand_index
from AEC_ST_HHMM.simulation import make_scenario


class InferenceTests(unittest.TestCase):
    def test_fit_supports_mixed_lengths_and_missing_cells(self):
        scenario = make_scenario(
            "mixed_length",
            n_subjects=8,
            n_sources=3,
            lengths=[18, 10, 5],
            missing_rate=0.2,
            random_state=5,
        )
        config = AECSTHHMMConfig(
            n_clusters=2,
            n_states=2,
            max_iter=4,
            min_iter=2,
            initial_hmm_iterations=1,
            random_state=5,
        )
        result = fit_aec_st_hhmm(scenario.data, config)
        self.assertEqual(result.global_responsibilities.shape, (8, 2))
        self.assertEqual(result.source_responsibilities.shape, (3, 8, 2))
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            result.source_responsibilities[result.availability].sum(axis=1), 1.0
        )
        self.assertTrue(np.all(np.isnan(result.transfer_weights[~result.availability])))
        observed = result.transfer_weights[result.availability]
        self.assertTrue(np.all((observed >= 0.0) & (observed <= 1.0)))
        self.assertTrue(np.all(result.source_labels[~result.availability] == -1))

    def test_fixed_transfer_ablation_uses_exact_boundary_weights(self):
        scenario = make_scenario(
            "homogeneous",
            n_subjects=6,
            n_sources=2,
            lengths=[8, 8],
            random_state=13,
        )
        common = dict(
            n_clusters=2,
            n_states=2,
            max_iter=2,
            min_iter=1,
            initial_hmm_iterations=0,
            random_state=13,
        )
        full = fit_aec_st_hhmm(
            scenario.data,
            AECSTHHMMConfig(**common, transfer_mode="full"),
        )
        none = fit_aec_st_hhmm(
            scenario.data,
            AECSTHHMMConfig(**common, transfer_mode="none"),
        )
        np.testing.assert_allclose(full.transfer_weights[full.availability], 1.0)
        np.testing.assert_allclose(none.transfer_weights[none.availability], 0.0)

    def test_ari_is_label_permutation_invariant(self):
        truth = np.array([0, 0, 1, 1, 2, 2])
        prediction = np.array([2, 2, 0, 0, 1, 1])
        self.assertAlmostEqual(adjusted_rand_index(truth, prediction), 1.0)


if __name__ == "__main__":
    unittest.main()
