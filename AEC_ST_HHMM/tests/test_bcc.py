import unittest

import numpy as np

from AEC_ST_HHMM.baselines import (
    BCCConfig,
    bcc_adherence_probabilities,
    fit_bcc,
)
from AEC_ST_HHMM.simulation import make_scenario


class BCCHMMTests(unittest.TestCase):
    def test_adherence_probabilities_match_lock_dunson_model(self):
        probabilities = bcc_adherence_probabilities(3, 0.7)
        np.testing.assert_allclose(np.diag(probabilities), 0.7)
        np.testing.assert_allclose(
            probabilities[~np.eye(3, dtype=bool)],
            0.15,
        )
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)

    def test_fit_returns_consensus_local_allocations_and_adherence(self):
        scenario = make_scenario(
            "mixed_length",
            n_subjects=8,
            n_sources=3,
            lengths=[14, 9, 6],
            missing_rate=0.15,
            random_state=11,
        )
        result = fit_bcc(
            scenario.data,
            BCCConfig(
                n_clusters=2,
                n_states=2,
                max_iter=4,
                min_iter=2,
                initial_hmm_iterations=1,
                random_state=11,
            ),
        )
        self.assertEqual(result.global_responsibilities.shape, (8, 2))
        self.assertEqual(result.source_responsibilities.shape, (3, 8, 2))
        self.assertEqual(result.adherence.shape, (3,))
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            result.source_responsibilities[result.availability].sum(axis=1),
            1.0,
        )
        self.assertTrue(np.all((result.adherence >= 0.5) & (result.adherence <= 1.0)))
        self.assertTrue(np.all(result.source_labels[~result.availability] == -1))


if __name__ == "__main__":
    unittest.main()
