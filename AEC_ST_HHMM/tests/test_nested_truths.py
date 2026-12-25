import unittest

import numpy as np

from AEC_ST_HHMM.simulation.continuous_scenarios import (
    make_continuous_scenario,
    matched_correspondence_truth,
)


def _model_arrays(models):
    return [
        np.concatenate(
            [
                model.initial.ravel(),
                model.transition.ravel(),
                model.means.ravel(),
                model.covariances.ravel(),
            ]
        )
        for source in models
        for model in source
    ]


class NestedTruthTests(unittest.TestCase):
    def test_truth_families_match_registered_constraints(self) -> None:
        t0 = matched_correspondence_truth("T0", 4, 3)
        np.testing.assert_array_equal(t0, np.repeat(np.eye(3)[None], 4, axis=0))

        t1 = matched_correspondence_truth("T1", 4, 3)
        for source in range(4):
            np.testing.assert_allclose(
                np.diagonal(t1[source]), np.diagonal(t1[source])[0]
            )
            for global_cluster in range(3):
                off = np.delete(t1[source, global_cluster], global_cluster)
                np.testing.assert_allclose(off, off[0])

        t2 = matched_correspondence_truth("T2", 4, 3)
        for source in range(4):
            self.assertGreater(np.ptp(np.diagonal(t2[source])), 0.30)
            for global_cluster in range(3):
                off = np.delete(t2[source, global_cluster], global_cluster)
                np.testing.assert_allclose(off, off[0])

        t3 = matched_correspondence_truth("T3", 4, 3)
        directional_rows = 0
        for source in range(4):
            for global_cluster in range(3):
                off = np.delete(t3[source, global_cluster], global_cluster)
                directional_rows += int(not np.allclose(off, off[0]))
        self.assertGreater(directional_rows, 0)

    def test_matched_truths_keep_noncorrespondence_dgp_fixed(self) -> None:
        scenarios = []
        for truth in ("T0", "T1", "T2", "T3"):
            scenarios.append(
                make_continuous_scenario(
                    "systematic_heterogeneity",
                    n_subjects=9,
                    n_sources=4,
                    n_clusters=3,
                    n_states=2,
                    dimension=2,
                    train_lengths=[6, 7, 8, 9],
                    test_lengths=[5, 5, 5, 5],
                    random_state=77,
                    correspondence_override=matched_correspondence_truth(
                        truth, 4, 3
                    ),
                    scenario_label=truth,
                )
            )
        reference = scenarios[0]
        for scenario in scenarios[1:]:
            np.testing.assert_array_equal(
                scenario.global_labels, reference.global_labels
            )
            np.testing.assert_array_equal(
                scenario.train_lengths, reference.train_lengths
            )
            np.testing.assert_array_equal(
                scenario.test_lengths, reference.test_lengths
            )
            np.testing.assert_array_equal(
                scenario.availability, reference.availability
            )
            np.testing.assert_allclose(
                scenario.source_discrepancy, reference.source_discrepancy
            )
            self.assertEqual(
                scenario.true_child_strength, reference.true_child_strength
            )
            for actual, expected in zip(
                _model_arrays([scenario.global_models]),
                _model_arrays([reference.global_models]),
            ):
                np.testing.assert_array_equal(actual, expected)
            for actual, expected in zip(
                _model_arrays(scenario.source_models),
                _model_arrays(reference.source_models),
            ):
                np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
