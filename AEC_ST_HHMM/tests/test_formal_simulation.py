import unittest

import numpy as np

from AEC_ST_HHMM.evaluation import correspondence_matrix_metrics, hmm_sskl
from AEC_ST_HHMM.simulation import make_continuous_scenario


class FormalSimulationTests(unittest.TestCase):
    def test_scenario_uses_source_correspondence_truth(self):
        scenario = make_continuous_scenario(
            "systematic_heterogeneity",
            n_subjects=9,
            n_sources=3,
            n_clusters=3,
            n_states=2,
            random_state=31,
        )
        self.assertEqual(scenario.true_correspondence_matrices.shape, (3, 3, 3))
        np.testing.assert_allclose(
            scenario.true_correspondence_matrices.sum(axis=2), 1.0
        )
        self.assertTrue(np.all(scenario.true_correspondence_matrices > 0.0))
        self.assertGreater(
            np.unique(np.round(scenario.true_correspondence_matrices, 6)).size,
            3,
        )
        self.assertFalse(hasattr(scenario, "negative_sources"))
        self.assertFalse(hasattr(scenario, "B"))
        self.assertEqual(scenario.train_lengths.shape, (3, 9))
        self.assertEqual(scenario.length_groups.shape, (3, 9))
        self.assertEqual(set(np.unique(scenario.length_groups)), {"short", "medium", "long"})
        self.assertGreater(scenario.true_child_strength, 0.0)
        self.assertFalse(
            np.allclose(
                scenario.child_models[0][0].means,
                scenario.source_models[0][scenario.source_labels[0, 0]].means,
            )
        )

    def test_reliability_heterogeneity_uses_symmetric_correspondence_truth(self):
        scenario = make_continuous_scenario(
            "reliability_heterogeneity",
            n_subjects=12,
            n_sources=3,
            n_clusters=3,
            n_states=2,
            random_state=41,
        )
        correspondence = scenario.true_correspondence_matrices
        self.assertEqual(correspondence.shape, (3, 3, 3))
        np.testing.assert_allclose(correspondence.sum(axis=2), 1.0)
        for source_matrix in correspondence:
            diagonal = np.diag(source_matrix)
            off_diagonal = source_matrix[~np.eye(3, dtype=bool)].reshape(3, 2)
            np.testing.assert_allclose(diagonal, diagonal[0])
            np.testing.assert_allclose(off_diagonal, off_diagonal[0, 0])
            self.assertGreater(diagonal[0], off_diagonal[0, 0])
        self.assertGreater(np.ptp(correspondence[:, 0, 0]), 0.0)
        self.assertGreater(scenario.true_child_strength, 0.0)

    def test_diag_gated_directional_truth_has_source_level_reliability(self):
        scenario = make_continuous_scenario(
            "diag_gated_directional",
            n_subjects=12,
            n_sources=3,
            n_clusters=3,
            n_states=2,
            missing_rate=0.20,
            random_state=51,
        )
        correspondence = scenario.true_correspondence_matrices
        np.testing.assert_allclose(correspondence.sum(axis=2), 1.0)
        for source_matrix in correspondence:
            diagonal = np.diag(source_matrix)
            np.testing.assert_allclose(diagonal, diagonal[0])
            off_diagonal = source_matrix[~np.eye(3, dtype=bool)].reshape(3, 2)
            self.assertTrue(np.all(np.max(off_diagonal, axis=1) > 4.0 * np.min(
                off_diagonal, axis=1
            )))
        self.assertTrue(np.any(~scenario.availability))

    def test_identical_hmms_have_zero_sskl(self):
        scenario = make_continuous_scenario(
            "high_consensus",
            n_subjects=6,
            n_sources=2,
            n_clusters=2,
            n_states=2,
            random_state=37,
        )
        model = scenario.source_models[0][0]
        self.assertAlmostEqual(hmm_sskl(model, model.copy()), 0.0, places=9)

    def test_correspondence_metrics_recover_exact_truth(self):
        truth = np.asarray([[[0.8, 0.2], [0.1, 0.9]]])
        labels = np.asarray([0, 0, 1, 1])
        source = labels[None, :]
        availability = np.ones((1, 4), dtype=bool)
        metrics = correspondence_matrix_metrics(
            truth.copy(), truth, labels, labels, source, source, availability
        )
        self.assertAlmostEqual(metrics["correspondence_mae"], 0.0)
        self.assertAlmostEqual(metrics["correspondence_rmse"], 0.0)


if __name__ == "__main__":
    unittest.main()
