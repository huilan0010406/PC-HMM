import unittest
from dataclasses import replace

import numpy as np

from AEC_ST_HHMM.model.inference import fit_aec_st_hhmm
from AEC_ST_HHMM.model.nested_correspondence import (
    ClusterAdherence,
    FullCorrespondence,
    IdentityCorrespondence,
    SourceAdherence,
)
from AEC_ST_HHMM.model.variational_inference import _structured_allocation_update
from AEC_ST_HHMM.simulation.continuous_scenarios import make_continuous_scenario
from AEC_ST_HHMM.simulation.submission_protocol import build_submission_config


class NestedCorrespondenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sources = 3
        self.clusters = 3
        self.availability = np.ones((self.sources, 7), dtype=bool)
        self.joint = np.zeros((self.sources, 7, self.clusters, self.clusters))
        for source in range(self.sources):
            for subject in range(7):
                matrix = np.arange(1, 10, dtype=float).reshape(3, 3)
                matrix = np.roll(matrix, source + subject, axis=1)
                self.joint[source, subject] = matrix / matrix.sum()

    def test_m0_is_exact_identity(self) -> None:
        model = IdentityCorrespondence(self.sources, self.clusters)
        expected = np.repeat(np.eye(self.clusters)[None], self.sources, axis=0)
        np.testing.assert_array_equal(model.expected_C(), expected)
        self.assertEqual(model.parameter_count(), 0)
        evidence = np.arange(
            self.sources * 7 * self.clusters, dtype=float
        ).reshape(self.sources, 7, self.clusters) / 20.0
        q_global, q_source, joint, _ = _structured_allocation_update(
            evidence,
            model.expected_log_C(self.availability),
            np.ones(self.clusters),
            self.availability,
        )
        for source, subject in zip(*np.where(self.availability)):
            np.testing.assert_array_equal(
                joint[source, subject][~np.eye(self.clusters, dtype=bool)],
                np.zeros(self.clusters * (self.clusters - 1)),
            )
            np.testing.assert_allclose(q_source[source, subject], q_global[subject])

    def test_m1_has_one_source_adherence_and_normalized_rows(self) -> None:
        model = SourceAdherence(self.sources, self.clusters)
        np.testing.assert_allclose(
            model.prior_beta,
            np.repeat([[3.0, 1.0]], self.sources, axis=0),
        )
        model.update(self.joint, self.availability)
        matrix = model.expected_C()
        for source in range(self.sources):
            diagonal = np.diagonal(matrix[source])
            np.testing.assert_allclose(diagonal, diagonal[0])
            for global_cluster in range(self.clusters):
                off = np.delete(matrix[source, global_cluster], global_cluster)
                np.testing.assert_allclose(off, off[0])
        np.testing.assert_allclose(matrix.sum(axis=2), 1.0)
        self.assertEqual(model.parameter_count(), self.sources)

    def test_m2_has_row_specific_adherence_and_tied_off_diagonals(self) -> None:
        model = ClusterAdherence(self.sources, self.clusters)
        custom = np.zeros_like(self.joint)
        custom[:, :, 0, 0] = 1.0
        custom[:, :, 1, 2] = 1.0
        custom[:, :, 2, 2] = 0.5
        custom[:, :, 2, 0] = 0.5
        model.update(custom, self.availability)
        matrix = model.expected_C()
        self.assertGreater(np.ptp(np.diagonal(matrix[0])), 0.05)
        for source in range(self.sources):
            for global_cluster in range(self.clusters):
                off = np.delete(matrix[source, global_cluster], global_cluster)
                np.testing.assert_allclose(off, off[0])
        np.testing.assert_allclose(matrix.sum(axis=2), 1.0)
        self.assertEqual(model.parameter_count(), self.sources * self.clusters)

    def test_m3_is_positive_normalized_and_directional(self) -> None:
        model = FullCorrespondence(self.sources, self.clusters)
        custom = np.zeros_like(self.joint)
        custom[:, :, 0, 0] = 0.4
        custom[:, :, 0, 1] = 0.5
        custom[:, :, 0, 2] = 0.1
        custom[:, :, 1, 1] = 1.0
        custom[:, :, 2, 2] = 1.0
        model.update(custom, self.availability)
        matrix = model.expected_C()
        self.assertTrue(np.all(matrix > 0.0))
        np.testing.assert_allclose(matrix.sum(axis=2), 1.0)
        self.assertNotAlmostEqual(matrix[0, 0, 1], matrix[0, 0, 2])

    def test_m1_is_nested_in_m2(self) -> None:
        m1 = SourceAdherence(self.sources, self.clusters)
        m2 = ClusterAdherence(self.sources, self.clusters)
        m1.posterior_beta = np.asarray([[8.0, 2.0], [6.0, 4.0], [7.0, 3.0]])
        m2.posterior_beta = np.repeat(
            m1.posterior_beta[:, None, :], self.clusters, axis=1
        )
        np.testing.assert_allclose(m1.expected_C(), m2.expected_C())

    def test_m2_is_nested_in_m3(self) -> None:
        m2 = ClusterAdherence(self.sources, self.clusters)
        m2.posterior_beta[:, :, 0] = np.asarray(
            [[9.0, 7.0, 5.0], [8.0, 6.0, 4.0], [7.0, 5.0, 3.0]]
        )
        m2.posterior_beta[:, :, 1] = 2.0
        implied = m2.expected_C()
        m3 = FullCorrespondence(self.sources, self.clusters)
        m3.posterior_alpha = 11.0 * implied
        np.testing.assert_allclose(m3.expected_C(), implied)

    def test_expected_logs_match_monte_carlo(self) -> None:
        rng = np.random.default_rng(991)
        m1 = SourceAdherence(1, self.clusters)
        beta_draws = rng.beta(3.0, 1.0, size=300_000)
        analytic = m1.expected_log_C(np.ones((1, 1), dtype=bool))[0, 0]
        self.assertAlmostEqual(analytic[0, 0], np.log(beta_draws).mean(), places=2)
        self.assertAlmostEqual(
            analytic[0, 1],
            (np.log1p(-beta_draws) - np.log(self.clusters - 1)).mean(),
            places=2,
        )
        m3 = FullCorrespondence(1, self.clusters)
        draws = rng.dirichlet([3.0, 0.5, 0.5], size=300_000)
        analytic_m3 = m3.expected_log_C(np.ones((1, 1), dtype=bool))[0, 0, 0]
        np.testing.assert_allclose(analytic_m3, np.log(draws).mean(axis=0), atol=1e-2)

    def test_structured_allocations_are_normalized(self) -> None:
        factor = ClusterAdherence(self.sources, self.clusters)
        evidence = np.arange(
            self.sources * 7 * self.clusters, dtype=float
        ).reshape(self.sources, 7, self.clusters) / 20.0
        q_global, q_source, joint, _ = _structured_allocation_update(
            evidence,
            factor.expected_log_C(self.availability),
            np.ones(self.clusters),
            self.availability,
        )
        np.testing.assert_allclose(q_global.sum(axis=1), 1.0)
        np.testing.assert_allclose(q_source[self.availability].sum(axis=1), 1.0)
        np.testing.assert_allclose(joint[self.availability].sum(axis=(1, 2)), 1.0)

    def test_missing_cell_has_no_count_or_child_candidate(self) -> None:
        availability = self.availability.copy()
        availability[0, 1] = False
        factor = ClusterAdherence(self.sources, self.clusters)
        with_missing_mass = self.joint.copy()
        with_missing_mass[0, 1] = 1000.0
        factor.update(with_missing_mass, availability)
        reference = ClusterAdherence(self.sources, self.clusters)
        zeroed = with_missing_mass.copy()
        zeroed[0, 1] = 0.0
        reference.update(zeroed, availability)
        np.testing.assert_allclose(factor.posterior_beta, reference.posterior_beta)

        evidence = np.zeros((self.sources, 7, self.clusters), dtype=float)
        altered = evidence.copy()
        altered[0, 1] = 1e6
        expected_log = factor.expected_log_C(availability)
        q_reference, _, _, _ = _structured_allocation_update(
            evidence, expected_log, np.ones(self.clusters), availability
        )
        q_altered, _, _, _ = _structured_allocation_update(
            altered, expected_log, np.ones(self.clusters), availability
        )
        np.testing.assert_array_equal(q_altered[1], q_reference[1])

        scenario = make_continuous_scenario(
            "unequal_length_missing",
            n_subjects=8,
            n_sources=2,
            n_clusters=2,
            n_states=2,
            train_lengths=[6, 7],
            test_lengths=[5, 5],
            missing_rate=0.4,
            random_state=22,
        )
        config = self._tiny_config(22, "M2", clusters=2)
        result = fit_aec_st_hhmm(scenario.train_data, config)
        for source, subject in zip(*np.where(~scenario.availability)):
            self.assertTrue(
                all(
                    candidate is None
                    for candidate in result.candidate_child_posteriors[source][subject]
                )
            )

    def _tiny_config(self, seed: int, mode: str, clusters: int = 3):
        return replace(
            build_submission_config(seed, n_clusters=clusters, n_states=2),
            correspondence_mode=mode,
            max_iter=2,
            min_iter=1,
            convergence_patience=1,
            initial_hmm_iterations=1,
            source_initialization_rounds=1,
            allocation_inner_iterations=2,
            consensus_anchor_decay_iterations=0,
            objective_tolerance=None,
            require_hard_label_stability=False,
            parent_tolerance=1.0,
            parent_proposal_rms_tolerance=None,
            parent_proposal_p99_tolerance=None,
        )

    def test_initialization_is_identical_across_nested_modes(self) -> None:
        scenario = make_continuous_scenario(
            "high_consensus",
            n_subjects=9,
            n_sources=2,
            n_clusters=3,
            n_states=2,
            train_lengths=[6, 7],
            test_lengths=[5, 5],
            random_state=123,
        )
        fits = [
            fit_aec_st_hhmm(scenario.train_data, self._tiny_config(123, mode))
            for mode in ("M0", "M1", "M2", "M3")
        ]
        invariant = (
            "data_checksum",
            "parent_hmm_checksum",
            "qG_checksum",
            "q_source_checksum",
            "local_model_checksum",
            "seed",
        )
        for field in invariant:
            self.assertEqual(
                len({fit.initialization_checksums[field] for fit in fits}), 1
            )
        self.assertEqual(
            len(
                {
                    fit.initialization_checksums["initial_expected_C_checksum"]
                    for fit in fits[1:]
                }
            ),
            1,
        )


if __name__ == "__main__":
    unittest.main()
