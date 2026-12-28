"""Paper reporting conventions for paired holdout scores and scene preferences."""

import unittest

import numpy as np

from AEC_ST_HHMM.real_data.analyze_peter_formal_submission import _summary_rows
from analysis.scene_preferences import summarize
from reproduce import read


class ReportingTest(unittest.TestCase):
    def test_paired_sd_and_order(self):
        data = read("eye/paired_replication_results.csv")
        results = _summary_rows(data[::-1])
        for r, expected in zip(
            results, [(1.618, 1.321, 0.297, 0.027), (1.600, 1.303, 0.298, 0.028)]
        ):
            fields = ["apc_mean", "matlab_vbhem_mean", "mean_difference", "sd_difference"]
            self.assertEqual(tuple(round(r[k], 3) for k in fields), expected)
            self.assertEqual(r["apc_wins"], 10)
            self.assertNotIn("ci_low", r)
        with self.assertRaises(ValueError):
            _summary_rows(data[1:] + [data[1]])

    def test_opposite_directions_and_ties(self):
        c = np.array([[0.2, 0.8], [0.9, 0.1]])
        result = summarize(
            {"m43.jpg": c, "n22.jpg": c[:, ::-1], "ambiguous": np.array([[0.5, 0.5], [0.1, 0.9]])},
            1,
        )
        self.assertEqual((result["different"], result["same"], result["tied"]), (2, 0, 1))
