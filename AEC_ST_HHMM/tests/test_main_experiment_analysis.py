"""Tests for paired main-experiment validation and summaries."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from AEC_ST_HHMM.simulation.analyze_main_experiment import (
    COMPARATORS,
    PRIMARY_METHOD,
    SCENARIOS,
    monte_carlo_summary,
    paired_comparisons,
    validate_design,
)
from AEC_ST_HHMM.simulation.run_formal_experiments import _load_resume_rows


class MainExperimentAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows: list[dict[str, str]] = []
        for scenario in SCENARIOS:
            for replication in (1, 2):
                for method, offset in (
                    (PRIMARY_METHOD, 0.2),
                    (COMPARATORS[0], 0.0),
                    (COMPARATORS[1], -0.1),
                ):
                    self.rows.append(
                        {
                            "scenario": scenario,
                            "replication": str(replication),
                            "method": method,
                            "global_ari": str(0.5 + offset),
                            "mean_source_ari": str(0.6 + offset),
                            "test_pll": str(-3.0 + offset),
                            "source_sskl": str(1.0 - offset),
                        }
                    )

    def test_validate_complete_paired_design(self) -> None:
        self.assertEqual(validate_design(self.rows), 2)

    def test_paired_differences_respect_metric_direction(self) -> None:
        comparisons = paired_comparisons(
            self.rows, bootstrap_samples=100, random_state=7
        )
        self.assertEqual(len(comparisons), 24)
        for row in comparisons:
            self.assertEqual(row["wins"], 2)
            self.assertEqual(row["losses"], 0)
            self.assertIn("holm_adjusted_sign_pvalue", row)

    def test_monte_carlo_summary_reports_mcse(self) -> None:
        summary = monte_carlo_summary(self.rows, mcse_target=0.02)
        self.assertEqual(len(summary), 36)
        first = summary[0]
        self.assertEqual(first["n"], 2)
        self.assertAlmostEqual(first["mean"], 0.7)
        self.assertAlmostEqual(first["mcse"], 0.0)
        self.assertTrue(first["mcse_target_met"])

    def test_incomplete_pair_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_design(self.rows[:-1])

    def test_resume_accepts_only_complete_replications(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main_raw.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("phase", "scenario", "replication", "method"),
                )
                writer.writeheader()
                for method in (PRIMARY_METHOD, *COMPARATORS):
                    writer.writerow(
                        {
                            "phase": "main",
                            "scenario": SCENARIOS[0],
                            "replication": 1,
                            "method": method,
                        }
                    )
            rows, complete = _load_resume_rows(path, "main")
            self.assertEqual(len(rows), 3)
            self.assertEqual(complete, {(SCENARIOS[0], 1)})

    def test_resume_rejects_incomplete_replication(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "main_raw.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(
                    stream,
                    fieldnames=("phase", "scenario", "replication", "method"),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "phase": "main",
                        "scenario": SCENARIOS[0],
                        "replication": 1,
                        "method": PRIMARY_METHOD,
                    }
                )
            with self.assertRaises(ValueError):
                _load_resume_rows(path, "main")


if __name__ == "__main__":
    unittest.main()
