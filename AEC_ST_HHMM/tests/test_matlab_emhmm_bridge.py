from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from AEC_ST_HHMM.simulation.assemble_matlab_emhmm_comparison import (
    _validate_matlab_metadata,
)
from AEC_ST_HHMM.simulation.continuous_scenarios import (
    make_continuous_scenario,
)
from AEC_ST_HHMM.simulation.matlab_emhmm_bridge import load_matlab_result


def _hmm_payload(source: int, cluster: int) -> dict[str, object]:
    return {
        "source": source,
        "cluster": cluster,
        "initial": [0.6, 0.4],
        "transition": [[0.8, 0.2], [0.25, 0.75]],
        "states": [
            {"mean": [0.0, 0.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]},
            {"mean": [2.0, 2.0], "covariance": [[1.0, 0.0], [0.0, 1.0]]},
        ],
    }


class MatlabEmhmmBridgeTests(unittest.TestCase):
    def test_load_result_repeats_published_shared_allocation(self) -> None:
        scenario = make_continuous_scenario(
            "high_consensus",
            n_subjects=6,
            n_sources=2,
            n_clusters=3,
            n_states=2,
            dimension=2,
            random_state=17,
        )
        responsibilities = np.asarray(
            [
                [0.8, 0.1, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
                [0.7, 0.2, 0.1],
                [0.2, 0.7, 0.1],
                [0.2, 0.1, 0.7],
            ]
        )
        payload = {
            "success": True,
            "global_responsibilities": responsibilities.tolist(),
            "models": [
                _hmm_payload(source, cluster)
                for source in range(2)
                for cluster in range(3)
            ],
            "converged": True,
            "iterations": 9,
            "objective": -12.5,
        }
        result = load_matlab_result(payload, scenario)
        np.testing.assert_allclose(result.global_responsibilities, responsibilities)
        np.testing.assert_allclose(result.source_responsibilities[0], responsibilities)
        np.testing.assert_allclose(result.source_responsibilities[1], responsibilities)
        self.assertEqual(result.n_iter, 9)
        self.assertTrue(result.converged)

    def test_formal_metadata_requires_requested_vbhem_estimator(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for scenario in (
                "high_consensus",
                "systematic_heterogeneity",
                "unequal_length_missing",
            ):
                for replication in (1, 2):
                    payload = {
                        "success": True,
                        "individual_trials": 5,
                        "vbhem_trials": 5,
                        "vbhem_initmode": "vbh3m",
                        "individual_use_mex": False,
                        "vhem_initializer_use_mex": False,
                        "vbhem_use_mex": True,
                        "final_estimator": "vbhem_cocluster",
                        "backend": "MATLAB v0.80 vbhmm_learn_batch + vbhem_cocluster",
                        "runtime_seconds": float(replication),
                    }
                    path = output / f"{scenario}__rep{replication:03d}.json"
                    path.write_text(json.dumps(payload), encoding="utf-8")
            metadata = _validate_matlab_metadata(output, 2, 5, 5)
            self.assertEqual(metadata["completed"], 6)
            self.assertEqual(metadata["individual_trials"], 5)
            self.assertTrue(metadata["vbhem_use_mex"])
            self.assertEqual(metadata["final_estimator"], "vbhem_cocluster")

    def test_load_result_accepts_vbhem_pruned_single_state_model(self) -> None:
        scenario = make_continuous_scenario(
            "high_consensus",
            n_subjects=6,
            n_sources=2,
            n_clusters=3,
            n_states=2,
            dimension=2,
            random_state=19,
        )
        models = [
            _hmm_payload(source, cluster)
            for source in range(2)
            for cluster in range(3)
        ]
        models[0]["initial"] = 1.0
        models[0]["transition"] = 1.0
        models[0]["states"] = {
            "mean": [0.0, 0.0],
            "covariance": [[1.0, 0.0], [0.0, 1.0]],
        }
        payload = {
            "success": True,
            "global_responsibilities": np.full((6, 3), 1.0 / 3.0).tolist(),
            "models": models,
            "converged": True,
            "hit_max_iter": False,
            "iterations": 4,
            "objective": -10.0,
        }
        result = load_matlab_result(payload, scenario)
        self.assertEqual(result.source_models[0][0].n_states, 1)
        self.assertEqual(result.source_models[0][1].n_states, 2)


if __name__ == "__main__":
    unittest.main()
