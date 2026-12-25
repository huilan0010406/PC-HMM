import unittest

import numpy as np

from AEC_ST_HHMM.baselines import (
    EMHMMCoClusteringConfig,
    fit_emhmm_coclustering,
)
from AEC_ST_HHMM.simulation import make_continuous_scenario


class EMHMMCoClusteringTests(unittest.TestCase):
    def test_shared_labels_and_missing_cells(self):
        scenario = make_continuous_scenario(
            "unequal_length_missing",
            n_subjects=9,
            n_sources=2,
            n_clusters=3,
            n_states=2,
            missing_rate=0.25,
            random_state=71,
        )
        config = EMHMMCoClusteringConfig(
            n_clusters=3,
            n_states=2,
            max_iter=3,
            min_iter=2,
            individual_hmm_iterations=2,
            representative_initial_iterations=2,
            virtual_sequences_per_cell=1,
            virtual_sequence_length=8,
            random_state=73,
        )
        result = fit_emhmm_coclustering(scenario.train_data, config)
        self.assertEqual(result.global_responsibilities.shape, (9, 3))
        self.assertEqual(result.source_responsibilities.shape, (2, 9, 3))
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        for source, subject in zip(*np.where(result.availability)):
            np.testing.assert_allclose(
                result.source_responsibilities[source, subject],
                result.global_responsibilities[subject],
            )
        self.assertTrue(np.all(result.source_labels[~result.availability] == -1))
        self.assertEqual(result.n_iter, len(result.delta_history))

    def test_reproducible_for_fixed_seed(self):
        scenario = make_continuous_scenario(
            "high_consensus",
            n_subjects=6,
            n_sources=2,
            n_clusters=2,
            n_states=1,
            random_state=79,
        )
        config = EMHMMCoClusteringConfig(
            n_clusters=2,
            n_states=1,
            max_iter=2,
            min_iter=2,
            individual_hmm_iterations=1,
            representative_initial_iterations=1,
            virtual_sequences_per_cell=1,
            virtual_sequence_length=6,
            random_state=83,
        )
        first = fit_emhmm_coclustering(scenario.train_data, config)
        second = fit_emhmm_coclustering(scenario.train_data, config)
        np.testing.assert_allclose(
            first.global_responsibilities, second.global_responsibilities
        )


if __name__ == "__main__":
    unittest.main()
