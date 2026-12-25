import csv
import tempfile
import unittest
from pathlib import Path

from AEC_ST_HHMM.simulation.audit_convergence import _canonical_method
from AEC_ST_HHMM.simulation.run_formal_experiments import (
    SCENARIOS,
    _load_reusable_fullc_rows,
)


class FormalExperimentReuseTests(unittest.TestCase):
    def _write(self, directory: str, base_seed: int, *, bad_seed: bool = False) -> Path:
        path = Path(directory) / "main_raw.csv"
        rows = []
        for scenario_index, scenario in enumerate(SCENARIOS):
            seed = base_seed + 10000 * scenario_index + 1
            if bad_seed and scenario_index == 1:
                seed += 7
            rows.append(
                {
                    "phase": "main",
                    "scenario": scenario,
                    "replication": 1,
                    "seed": seed,
                    "method": "Full-C AEC-ST-HHMM",
                }
            )
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_complete_matched_seed_rows_are_reusable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, 1000)
            rows = _load_reusable_fullc_rows(path, 1, 1000)
        self.assertEqual(len(rows), 3)
        self.assertEqual(
            int(rows[("systematic_heterogeneity", 1)]["seed"]), 11001
        )

    def test_seed_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, 1000, bad_seed=True)
            with self.assertRaisesRegex(ValueError, "seed mismatch"):
                _load_reusable_fullc_rows(path, 1, 1000)

    def test_reused_fullc_names_share_one_convergence_audit_identity(self):
        expected = "Learned correspondence"
        self.assertEqual(_canonical_method("Full-C AEC-ST-HHMM"), expected)
        self.assertEqual(_canonical_method("Learned correspondence"), expected)
        self.assertEqual(_canonical_method("AEC-ST-HHMM"), expected)


if __name__ == "__main__":
    unittest.main()
