import unittest

import numpy as np

from AEC_ST_HHMM import AECSTHHMMConfig, fit_aec_st_hhmm
from AEC_ST_HHMM.evaluation import adjusted_rand_index
from AEC_ST_HHMM.model.cluster_matching import (
    best_cluster_permutation,
    best_responsibility_permutation,
    coassociation_consensus_allocations,
    joint_responsibility_alignment,
)
from AEC_ST_HHMM.model.global_update import update_exact_allocations
from AEC_ST_HHMM.model.hmm_update import GaussianHMM
from AEC_ST_HHMM.model.transfer_update import (
    compute_transfer_terms,
    initialize_hierarchical_transfer,
    propose_hierarchical_transfer_update,
)
from AEC_ST_HHMM.simulation import make_continuous_scenario
from AEC_ST_HHMM.simulation.oracle_gap_decomposition import (
    best_truth_mapping,
    shapley_gap_contributions,
)


class Version2InferenceTests(unittest.TestCase):
    def test_coassociation_consensus_is_label_permutation_invariant(self):
        first = np.eye(2)[np.array([0, 0, 1, 1, 0, 1])]
        second = first[:, ::-1]
        responsibilities = np.stack((first, second))
        availability = np.ones((2, first.shape[0]), dtype=bool)
        consensus = coassociation_consensus_allocations(
            responsibilities,
            availability,
            2,
            np.random.default_rng(7),
        )
        self.assertEqual(consensus.shape, first.shape)
        np.testing.assert_allclose(consensus.sum(axis=1), 1.0)
        self.assertAlmostEqual(
            adjusted_rand_index(
                np.argmax(first, axis=1), np.argmax(consensus, axis=1)
            ),
            1.0,
        )

    def test_oracle_gap_shapley_contributions_are_order_invariant(self):
        values = {
            (matching, transfer, hmm): (
                0.1
                + 0.2 * matching
                + 0.3 * transfer
                + 0.4 * hmm
                + 0.12 * matching * transfer
                - 0.06 * transfer * hmm
            )
            for matching in (0, 1)
            for transfer in (0, 1)
            for hmm in (0, 1)
        }
        contributions = shapley_gap_contributions(values)
        self.assertAlmostEqual(
            sum(contributions.values()), values[1, 1, 1] - values[0, 0, 0]
        )

    def test_truth_mapping_recovers_fitted_label_permutation(self):
        truth = np.array([0, 0, 1, 1, 2, 2])
        fitted = np.array([1, 1, 2, 2, 0, 0])
        self.assertEqual(best_truth_mapping(truth, fitted, 3), (2, 0, 1))

    def test_exact_allocation_matches_brute_force_enumeration(self):
        local_ll = np.log(
            np.array(
                [
                    [[0.8, 0.2]],
                    [[0.3, 0.7]],
                ]
            )
        )
        cluster_prior = np.array([0.6, 0.4])
        source_priors = np.array([[0.7, 0.3], [0.25, 0.75]])
        weights = np.array([[0.65], [0.4]])
        availability = np.ones((2, 1), dtype=bool)

        q_global, q_source, joint, log_evidence = update_exact_allocations(
            local_ll,
            cluster_prior,
            source_priors,
            weights,
            availability,
            clip=0.0,
        )

        brute = np.zeros((2, 2, 2))
        for g in range(2):
            for z0 in range(2):
                for z1 in range(2):
                    a0 = weights[0, 0] * (g == z0) + (1 - weights[0, 0]) * source_priors[0, z0]
                    a1 = weights[1, 0] * (g == z1) + (1 - weights[1, 0]) * source_priors[1, z1]
                    brute[g, z0, z1] = (
                        cluster_prior[g]
                        * a0
                        * np.exp(local_ll[0, 0, z0])
                        * a1
                        * np.exp(local_ll[1, 0, z1])
                    )
        evidence = brute.sum()
        posterior = brute / evidence
        expected_global = posterior.sum(axis=(1, 2))
        expected_source0 = posterior.sum(axis=(0, 2))
        expected_source1 = posterior.sum(axis=(0, 1))
        expected_joint0 = posterior.sum(axis=2)
        expected_joint1 = posterior.sum(axis=1)

        np.testing.assert_allclose(q_global[0], expected_global)
        np.testing.assert_allclose(q_source[0, 0], expected_source0)
        np.testing.assert_allclose(q_source[1, 0], expected_source1)
        np.testing.assert_allclose(joint[0, 0], expected_joint0)
        np.testing.assert_allclose(joint[1, 0], expected_joint1)
        self.assertAlmostEqual(log_evidence[0], np.log(evidence))

    def test_transfer_gradient_rewards_matching_allocations(self):
        global_ll = np.zeros((1, 1, 2))
        local_ll = np.zeros((1, 1, 2))
        source_priors = np.full((1, 2), 0.5)
        availability = np.ones((1, 1), dtype=bool)
        weights = np.full((1, 1), 0.5)

        matching = compute_transfer_terms(
            global_ll,
            local_ll,
            np.array([[0.99, 0.01]]),
            np.array([[[0.99, 0.01]]]),
            source_priors,
            weights,
            availability,
        )
        conflicting = compute_transfer_terms(
            global_ll,
            local_ll,
            np.array([[0.99, 0.01]]),
            np.array([[[0.01, 0.99]]]),
            source_priors,
            weights,
            availability,
        )
        self.assertGreater(matching.cell_gradient[0, 0], 0.0)
        self.assertLess(conflicting.cell_gradient[0, 0], 0.0)
        self.assertTrue(0.0 <= matching.cell_information[0, 0] <= 0.25)

    def test_transfer_evidence_does_not_use_raw_global_local_difference(self):
        common = dict(
            local_ll=np.array([[[-4.0, -8.0]]]),
            global_responsibilities=np.array([[0.8, 0.2]]),
            source_responsibilities=np.array([[[0.7, 0.3]]]),
            source_priors=np.full((1, 2), 0.5),
            transfer_weights=np.full((1, 1), 0.5),
            availability=np.ones((1, 1), dtype=bool),
        )
        first = compute_transfer_terms(
            global_ll=np.array([[[-1.0, -2.0]]]), **common
        )
        second = compute_transfer_terms(
            global_ll=np.array([[[-1000.0, 500.0]]]), **common
        )
        np.testing.assert_allclose(first.cell_gradient, second.cell_gradient)
        np.testing.assert_allclose(
            first.log_emission_mixture, second.log_emission_mixture
        )

    def test_hierarchical_update_centers_random_effects(self):
        state = initialize_hierarchical_transfer(3, 5, 0.5)
        proposal = propose_hierarchical_transfer_update(
            state,
            np.array(
                [
                    [0.2, 0.1, 0.0, -0.1, -0.2],
                    [0.1, 0.1, 0.1, 0.1, 0.1],
                    [-0.2, -0.1, 0.0, 0.1, 0.2],
                ]
            ),
            np.full((3, 5), 0.1),
            np.ones((3, 5), dtype=bool),
            learning_rate=0.5,
            max_step=0.5,
            intercept_mean=0.0,
            intercept_precision=0.25,
            source_precision=1.0,
            subject_precision=4.0,
        )
        self.assertAlmostEqual(float(np.mean(proposal.source_effects)), 0.0)
        self.assertAlmostEqual(float(np.mean(proposal.subject_effects)), 0.0)

    def test_discrepancy_covariate_has_identifiable_negative_effect(self):
        state = initialize_hierarchical_transfer(
            4, 3, 0.5, source_covariate=np.array([0.0, 1.0, 2.0, 3.0])
        )
        gradient = -np.repeat(state.source_covariate[:, None], 3, axis=1)
        proposal = propose_hierarchical_transfer_update(
            state,
            gradient,
            np.full((4, 3), 0.1),
            np.ones((4, 3), dtype=bool),
            learning_rate=0.5,
            max_step=0.5,
            intercept_mean=0.0,
            intercept_precision=0.25,
            source_precision=4.0,
            subject_precision=2.0,
            discrepancy_mean=0.0,
            discrepancy_precision=0.25,
        )
        self.assertLess(proposal.discrepancy_coefficient, 0.0)
        self.assertAlmostEqual(
            float(np.dot(proposal.source_effects, proposal.source_covariate)),
            0.0,
        )

    def test_cluster_matching_recovers_permutation(self):
        def model(location):
            return GaussianHMM(
                np.array([0.5, 0.5]),
                np.array([[0.9, 0.1], [0.1, 0.9]]),
                np.array([[location], [location + 1.0]]),
                np.array([[[0.5]], [[0.5]]]),
            )

        reference = [model(0.0), model(5.0), model(10.0)]
        candidate = [reference[2].copy(), reference[0].copy(), reference[1].copy()]
        self.assertEqual(best_cluster_permutation(reference, candidate), (1, 2, 0))

    def test_responsibility_matching_recovers_permutation_with_source_shift(self):
        reference = np.array(
            [
                [0.98, 0.01, 0.01],
                [0.96, 0.02, 0.02],
                [0.01, 0.97, 0.02],
                [0.02, 0.96, 0.02],
                [0.01, 0.02, 0.97],
                [0.02, 0.01, 0.97],
            ]
        )
        candidate = reference[:, [2, 0, 1]]
        self.assertEqual(
            best_responsibility_permutation(reference, candidate),
            (1, 2, 0),
        )

        third = reference[:, [1, 2, 0]]
        _, orders = joint_responsibility_alignment(
            np.stack((reference, candidate, third))
        )
        aligned = [
            matrix[:, order]
            for matrix, order in zip((reference, candidate, third), orders)
        ]
        np.testing.assert_allclose(aligned[0], aligned[1])
        np.testing.assert_allclose(aligned[0], aligned[2])

    def test_fitted_objective_is_monotone_and_hierarchy_is_exposed(self):
        scenario = make_continuous_scenario(
            "homogeneous",
            n_subjects=9,
            n_sources=3,
            n_clusters=3,
            n_states=2,
            random_state=73,
        )
        result = fit_aec_st_hhmm(
            scenario.train_data,
            AECSTHHMMConfig(
                n_clusters=3,
                n_states=2,
                max_iter=5,
                min_iter=2,
                initial_hmm_iterations=1,
                random_state=73,
            ),
        )
        differences = np.diff(result.objective_history)
        self.assertTrue(np.all(differences >= -1e-7))
        self.assertEqual(result.transfer_source_effects.shape, (3,))
        self.assertEqual(result.transfer_source_covariate.shape, (3,))
        self.assertEqual(result.transfer_subject_effects.shape, (9,))
        self.assertAlmostEqual(float(np.mean(result.transfer_source_effects)), 0.0)
        self.assertAlmostEqual(float(np.mean(result.transfer_subject_effects)), 0.0)


if __name__ == "__main__":
    unittest.main()
