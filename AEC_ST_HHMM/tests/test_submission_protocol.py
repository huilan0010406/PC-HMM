from __future__ import annotations

import unittest
from dataclasses import asdict

import numpy as np

from AEC_ST_HHMM.simulation.continuous_scenarios import make_continuous_scenario
from AEC_ST_HHMM.simulation.submission_protocol import (
    DESIGN,
    MAIN_REPLICATIONS,
    build_submission_config,
    protocol_snapshot,
    with_transfer_mode,
)


class SubmissionProtocolTests(unittest.TestCase):
    def test_final_config_is_fully_frozen_at_ten_initial_iterations(self) -> None:
        first = asdict(build_submission_config(101))
        second = asdict(build_submission_config(202))
        self.assertEqual(first["initial_hmm_iterations"], 10)
        self.assertEqual(first["max_iter"], 150)
        self.assertEqual(first["correspondence_structure"], "full")
        self.assertEqual(first["parent_update_learning_rate"], 0.5)
        first.pop("random_state")
        second.pop("random_state")
        self.assertEqual(first, second)

    def test_transfer_ablation_only_changes_transfer_mode(self) -> None:
        base = build_submission_config(7)
        identity = with_transfer_mode(base, "full")
        independent = with_transfer_mode(base, "none")
        base_values = asdict(base)
        for candidate, expected in ((identity, "full"), (independent, "none")):
            values = asdict(candidate)
            self.assertEqual(values.pop("transfer_mode"), expected)
            base_copy = dict(base_values)
            base_copy.pop("transfer_mode")
            self.assertEqual(values, base_copy)

    def test_exact_homogeneous_is_a_pooling_favourable_control(self) -> None:
        scenario = make_continuous_scenario(
            "exact_homogeneous",
            n_subjects=int(DESIGN["subjects"]),
            n_sources=int(DESIGN["sources"]),
            n_clusters=int(DESIGN["clusters"]),
            n_states=int(DESIGN["states"]),
            dimension=int(DESIGN["dimension"]),
            random_state=11,
        )
        expected = np.repeat(
            np.eye(int(DESIGN["clusters"]))[None, :, :],
            int(DESIGN["sources"]),
            axis=0,
        )
        np.testing.assert_array_equal(scenario.true_correspondence_matrices, expected)
        np.testing.assert_array_equal(
            scenario.source_discrepancy,
            np.zeros(int(DESIGN["sources"])),
        )

    def test_snapshot_declares_confirmatory_extension(self) -> None:
        snapshot = protocol_snapshot()
        self.assertEqual(snapshot["main_replications"], MAIN_REPLICATIONS)
        self.assertEqual(snapshot["confirmatory_replications"], [201, 300])
        self.assertEqual(snapshot["model_config"]["initial_hmm_iterations"], 10)


if __name__ == "__main__":
    unittest.main()
