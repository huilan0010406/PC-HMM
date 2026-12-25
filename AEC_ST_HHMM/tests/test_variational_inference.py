import unittest

import numpy as np

from AEC_ST_HHMM import AECSTHHMMConfig, fit_aec_st_hhmm
from AEC_ST_HHMM.model.hmm_update import GaussianHMM
from AEC_ST_HHMM.model.collapsed_consensus import collapsed_consensus_gibbs
from AEC_ST_HHMM.model.source_adherence_consensus import (
    fit_symmetric_adherence_consensus,
    fit_source_adherence_consensus,
)
from AEC_ST_HHMM.simulation import make_scenario
from AEC_ST_HHMM.model.variational_inference import (
    _adapt_parent_step,
    _blend_parent_posteriors,
    _parent_parameter_delta,
    _parent_proposal_block_summary,
    _variational_alignment_search,
)
from AEC_ST_HHMM.model.variational_correspondence import (
    correspondence_mean,
    correspondence_prior,
    leave_one_out_expected_log_correspondence,
    update_correspondence_dirichlet,
    update_hierarchical_correspondence_dirichlet,
)
from AEC_ST_HHMM.model.variational_hmm import (
    child_prior_from_parent,
    fit_local_child,
    posterior_from_model,
    posterior_predictive_forward_backward,
)


class VariationalInferenceTests(unittest.TestCase):
    def test_symmetric_adherence_has_one_continuous_reliability_per_source(self):
        sources, subjects, clusters = 3, 9, 3
        labels = np.arange(subjects) % clusters
        local = np.full((sources, subjects, clusters), -6.0)
        for source in range(sources):
            local[source, np.arange(subjects), labels] = 0.0
        availability = np.ones((sources, subjects), dtype=bool)
        initial = np.eye(clusters)[labels]
        result = fit_symmetric_adherence_consensus(
            local,
            availability,
            initial,
            np.repeat(initial[None, :, :], sources, axis=0),
            adherence_strength=4.0,
            initialization_restarts=3,
            random_state=12,
            max_iter=30,
        )
        np.testing.assert_allclose(result.correspondence_matrix.sum(axis=2), 1.0)
        for source in range(sources):
            diagonal = np.diag(result.correspondence_matrix[source])
            np.testing.assert_allclose(diagonal, diagonal[0])
            off = result.correspondence_matrix[source][
                ~np.eye(clusters, dtype=bool)
            ]
            np.testing.assert_allclose(off, off[0])

    def test_source_adherence_consensus_is_normalized(self):
        sources, subjects, clusters = 2, 6, 2
        labels = np.arange(subjects) % clusters
        local = np.full((sources, subjects, clusters), -4.0)
        for source in range(sources):
            local[source, np.arange(subjects), labels] = 0.0
        availability = np.ones((sources, subjects), dtype=bool)
        q_global = np.eye(clusters)[labels]
        q_source = np.repeat(q_global[None, :, :], sources, axis=0)
        joint = np.zeros((sources, subjects, clusters, clusters))
        for source in range(sources):
            for subject in range(subjects):
                joint[source, subject, labels[subject], labels[subject]] = 1.0
        result = fit_source_adherence_consensus(
            local,
            availability,
            q_global,
            q_source,
            joint,
            max_iter=20,
        )
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            result.source_responsibilities[availability].sum(axis=1), 1.0
        )
        np.testing.assert_allclose(result.correspondence_matrix.sum(axis=2), 1.0)
        self.assertTrue(np.all(result.adherence_beta > 0.0))

    def test_collapsed_consensus_returns_valid_joint_posterior(self):
        clusters = 2
        sources = 3
        subjects = 8
        global_labels = np.arange(subjects) % clusters
        source_labels = np.repeat(global_labels[None, :], sources, axis=0)
        local = np.full((sources, subjects, clusters), -8.0)
        for source in range(sources):
            local[source, np.arange(subjects), source_labels[source]] = 0.0
        availability = np.ones((sources, subjects), dtype=bool)
        initial_global = np.eye(clusters)[global_labels]
        initial_source = np.eye(clusters)[source_labels]
        result = collapsed_consensus_gibbs(
            local,
            availability,
            np.ones(clusters),
            correspondence_prior(sources, clusters, 4.0, 0.75),
            initial_global,
            initial_source,
            burn_in=10,
            samples=10,
            thinning=1,
            chains=2,
            random_state=8,
        )
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            result.source_responsibilities[availability].sum(axis=1), 1.0
        )
        for source, subject in zip(*np.where(availability)):
            np.testing.assert_allclose(
                result.joint_responsibilities[source, subject].sum(), 1.0
            )
        self.assertEqual(result.retained_samples, 20)
        self.assertTrue(np.all(np.diag(result.posterior_similarity) == 1.0))
        self.assertEqual(result.pear_global_labels.shape, (subjects,))
        self.assertEqual(result.marginal_global_labels.shape, (subjects,))

    def test_variational_alignment_uses_joint_objective_not_truth(self):
        local = np.array(
            [
                [[8.0, 0.0], [8.0, 0.0], [8.0, 0.0], [0.0, 8.0], [0.0, 8.0], [0.0, 8.0]],
                [[0.0, 8.0], [0.0, 8.0], [0.0, 8.0], [8.0, 0.0], [8.0, 0.0], [8.0, 0.0]],
            ]
        )
        orders, gain = _variational_alignment_search(
            local,
            correspondence_prior(2, 2, 12.0, 0.9),
            np.full((2, 2), 4.0),
            np.full(2, 4.0),
            np.ones((2, 6), dtype=bool),
            0,
            mode="adaptive",
            exact_search_limit=100,
            coordinate_rounds=2,
            objective_slack=1e-10,
        )
        self.assertEqual(orders, [(0, 1), (1, 0)])
        self.assertGreater(gain, 1.0)

    def test_correspondence_dirichlet_update_uses_joint_soft_counts(self):
        joint = np.zeros((1, 2, 2, 2))
        joint[0, 0, 0, 0] = 0.8
        joint[0, 0, 0, 1] = 0.2
        joint[0, 1, 1, 0] = 0.1
        joint[0, 1, 1, 1] = 0.9
        availability = np.ones((1, 2), dtype=bool)
        prior = correspondence_prior(1, 2, 2.0, 0.75)
        posterior = update_correspondence_dirichlet(
            prior, joint, availability
        )
        np.testing.assert_allclose(posterior, prior + joint.sum(axis=1))
        np.testing.assert_allclose(correspondence_mean(posterior).sum(axis=2), 1.0)

    def test_leave_one_out_correspondence_excludes_current_cell(self):
        prior = correspondence_prior(1, 2, 2.0, 0.75)
        joint = np.zeros((1, 2, 2, 2))
        joint[0, 0, 0, 0] = 1.0
        joint[0, 1, 1, 1] = 1.0
        availability = np.ones((1, 2), dtype=bool)
        expected = leave_one_out_expected_log_correspondence(
            prior, joint, availability
        )
        changed_first = joint.copy()
        changed_first[0, 0] = 0.0
        changed_first[0, 0, 0, 1] = 1.0
        changed = leave_one_out_expected_log_correspondence(
            prior, changed_first, availability
        )
        np.testing.assert_allclose(expected[0, 0], changed[0, 0])
        self.assertFalse(np.allclose(expected[0, 1], changed[0, 1]))

    def test_zero_shared_correspondence_strength_recovers_core_update(self):
        prior = correspondence_prior(2, 2, 3.0, 0.75)
        joint = np.zeros((2, 3, 2, 2))
        joint[0, 0, 0, 0] = 1.0
        joint[0, 1, 1, 1] = 1.0
        joint[1, 0, 0, 1] = 1.0
        availability = np.array([[True, True, False], [True, False, False]])
        ordinary = update_correspondence_dirichlet(prior, joint, availability)
        hierarchical, effective_prior = update_hierarchical_correspondence_dirichlet(
            prior, joint, availability, shared_strength=0.0
        )
        np.testing.assert_allclose(hierarchical, ordinary)
        np.testing.assert_allclose(effective_prior, prior)

    def test_child_individualization_increases_continuously_with_information(self):
        scenario = make_scenario(
            "homogeneous",
            n_subjects=6,
            n_sources=1,
            n_clusters=2,
            n_states=2,
            lengths=[100],
            random_state=19,
        )
        model = scenario.source_models[0][scenario.source_labels[0, 0]]
        parent = posterior_from_model(model, concentration=4.0, emission_strength=4.0)
        prior = child_prior_from_parent(parent, strength=8.0)
        sequence = scenario.data[0][0]
        short = fit_local_child([sequence[:8]], prior, n_iter=2)
        long = fit_local_child([sequence], prior, n_iter=2)
        self.assertAlmostEqual(float(prior.transition_alpha[0].sum()), 8.0)
        self.assertTrue(
            float(np.mean(long.emission_data_weight))
            > float(np.mean(short.emission_data_weight))
        )
        self.assertTrue(
            float(np.mean(long.transition_data_weight))
            > float(np.mean(short.transition_data_weight))
        )
        prediction = posterior_predictive_forward_backward(sequence[:10], long.posterior)
        self.assertTrue(np.isfinite(prediction.log_likelihood))

    def _fit(self, **overrides):
        scenario = make_scenario(
            "mixed_length",
            n_subjects=8,
            n_sources=3,
            n_clusters=2,
            n_states=2,
            lengths=[16, 9, 5],
            missing_rate=0.15,
            random_state=91,
        )
        values = dict(
            n_clusters=2,
            n_states=2,
            max_iter=3,
            min_iter=2,
            initial_hmm_iterations=1,
            local_variational_iterations=1,
            random_state=91,
        )
        values.update(overrides)
        return fit_aec_st_hhmm(scenario.data, AECSTHHMMConfig(**values))

    def test_joint_factor_has_correct_marginals_and_concordance(self):
        result = self._fit()
        self.assertEqual(result.inference_method, "variational")
        for source, subject in zip(*np.where(result.availability)):
            joint = result.joint_responsibilities[source, subject]
            np.testing.assert_allclose(joint.sum(axis=0), result.source_responsibilities[source, subject])
            np.testing.assert_allclose(joint.sum(axis=1), result.global_responsibilities[subject])
            self.assertAlmostEqual(
                result.consensus_probability[source, subject],
                float(np.trace(joint)),
            )

    def test_correspondence_uncertainty_and_children_are_exposed(self):
        result = self._fit()
        observed = result.availability
        self.assertTrue(np.all(result.transfer_weight_variance[observed] > 0.0))
        self.assertTrue(np.all(np.isnan(result.transfer_weight_variance[~observed])))
        self.assertEqual(result.correspondence_matrix.shape, (3, 2, 2))
        np.testing.assert_allclose(result.correspondence_matrix.sum(axis=2), 1.0)
        self.assertTrue(np.all(result.correspondence_entry_variance > 0.0))
        self.assertEqual(len(result.parent_posteriors), 3)
        for source, subject in zip(*np.where(observed)):
            self.assertIsNotNone(result.child_posteriors[source][subject])
            self.assertEqual(
                len(result.candidate_child_posteriors[source][subject]), 2
            )
            self.assertTrue(
                all(
                    candidate is not None
                    for candidate in result.candidate_child_posteriors[source][subject]
                )
            )

    def test_blockwise_convergence_histories_are_complete(self):
        result = self._fit(
            allocation_inner_iterations=3,
            allocation_inner_tolerance=1e-5,
            parent_update_learning_rate=0.5,
            parent_update_min_learning_rate=0.125,
            parent_update_adaptive=True,
        )
        histories = (
            result.global_delta_history,
            result.source_delta_history,
            result.correspondence_delta_history,
            result.parent_delta_history,
            result.parent_proposal_delta_history,
            result.global_rms_delta_history,
            result.source_rms_delta_history,
            result.correspondence_rms_delta_history,
            result.global_p99_delta_history,
            result.source_p99_delta_history,
            result.correspondence_p99_delta_history,
            result.global_label_changes_history,
            result.source_label_changes_history,
            result.relative_objective_delta_history,
            result.allocation_inner_iterations_history,
            result.allocation_inner_delta_history,
            result.parent_step_history,
        )
        self.assertTrue(all(len(history) == result.n_iter for history in histories))
        self.assertTrue(
            all(
                1 <= count <= result.config.allocation_inner_iterations
                for count in result.allocation_inner_iterations_history
            )
        )
        self.assertTrue(np.all(np.asarray(result.parent_delta_history) >= 0.0))
        self.assertTrue(
            np.all(np.asarray(result.parent_proposal_delta_history) >= 0.0)
        )
        for histories in (
            result.parent_proposal_block_rms_history,
            result.parent_proposal_block_p99_history,
        ):
            self.assertEqual(
                set(histories), {"initial", "transition", "mean", "covariance"}
            )
            self.assertTrue(
                all(len(history) == result.n_iter for history in histories.values())
            )
            self.assertTrue(
                all(np.all(np.asarray(history) >= 0.0) for history in histories.values())
            )
        self.assertTrue(
            np.all(
                np.asarray(result.parent_step_history)
                <= result.config.parent_update_learning_rate
            )
        )
        self.assertTrue(
            np.all(
                np.asarray(result.parent_step_history)
                >= result.config.parent_update_min_learning_rate
            )
        )
        summary = result.summary()
        self.assertIn("final_allocation_delta", summary)
        self.assertIn("final_parent_delta", summary)
        self.assertIn("final_parent_proposal_delta", summary)
        self.assertIn("final_parent_proposal_block_rms", summary)
        self.assertIn("final_parent_proposal_block_p99", summary)
        self.assertIn("final_parent_proposal_rms_max", summary)
        self.assertIn("final_parent_proposal_p99_max", summary)
        self.assertIn("final_relative_objective_delta", summary)

    def test_parent_posterior_damping_is_a_convex_update(self):
        scenario = make_scenario(
            "homogeneous",
            n_subjects=4,
            n_sources=1,
            n_clusters=2,
            n_states=2,
            lengths=[20],
            random_state=18,
        )
        current = posterior_from_model(
            scenario.source_models[0][0],
            concentration=4.0,
            emission_strength=4.0,
        )
        proposed = current.copy()
        proposed.mean = proposed.mean + 0.4
        proposed.initial_alpha = proposed.initial_alpha + 2.0
        blended = _blend_parent_posteriors([[current]], [[proposed]], 0.25)
        np.testing.assert_allclose(blended[0][0].mean, current.mean + 0.1)
        np.testing.assert_allclose(
            blended[0][0].initial_alpha,
            current.initial_alpha + 0.5,
        )
        self.assertGreater(
            _parent_parameter_delta([[current]], blended, min_covar=1e-3),
            0.0,
        )

    def test_standardized_parent_proposal_is_invariant_to_feature_scale(self):
        initial_old = np.array([0.65, 0.35])
        initial_new = np.array([0.61, 0.39])
        transition_old = np.array([[0.82, 0.18], [0.24, 0.76]])
        transition_new = np.array([[0.79, 0.21], [0.20, 0.80]])
        means_old = np.array([[-1.0, 0.5], [1.4, -0.3]])
        means_new = np.array([[-0.8, 0.3], [1.1, -0.1]])
        covariances_old = np.array(
            [[[1.2, 0.2], [0.2, 0.7]], [[0.9, -0.1], [-0.1, 1.4]]]
        )
        covariances_new = np.array(
            [[[1.0, 0.15], [0.15, 0.8]], [[1.1, -0.05], [-0.05, 1.2]]]
        )

        def make_posterior(initial, transition, means, covariances):
            return posterior_from_model(
                GaussianHMM(initial, transition, means, covariances),
                concentration=6.0,
                emission_strength=5.0,
                min_covar=1e-12,
            )

        old = make_posterior(
            initial_old, transition_old, means_old, covariances_old
        )
        new = make_posterior(
            initial_new, transition_new, means_new, covariances_new
        )
        scale = 10.0
        old_scaled = make_posterior(
            initial_old,
            transition_old,
            scale * means_old,
            scale**2 * covariances_old,
        )
        new_scaled = make_posterior(
            initial_new,
            transition_new,
            scale * means_new,
            scale**2 * covariances_new,
        )
        rms, p99 = _parent_proposal_block_summary([[old]], [[new]], 1e-12)
        scaled_rms, scaled_p99 = _parent_proposal_block_summary(
            [[old_scaled]], [[new_scaled]], 1e-12
        )
        for block in ("initial", "transition", "mean", "covariance"):
            self.assertAlmostEqual(rms[block], scaled_rms[block], places=10)
            self.assertAlmostEqual(p99[block], scaled_p99[block], places=10)

    def test_parent_proposal_block_tolerances_must_be_paired(self):
        with self.assertRaisesRegex(ValueError, "supplied together"):
            config = AECSTHHMMConfig(
                n_clusters=2,
                n_states=2,
                parent_proposal_rms_tolerance=0.01,
            )
            config.validate()

    def test_parent_step_shrinks_on_gradual_allocation_expansion(self):
        config = AECSTHHMMConfig(
            n_clusters=2,
            n_states=2,
            parent_update_learning_rate=0.5,
            parent_update_min_learning_rate=0.015625,
            parent_update_adaptive=True,
            parent_update_expansion_window=4,
        )
        expanded = _adapt_parent_step(
            0.125,
            [0.020, 0.022, 0.024, 0.026],
            config,
        )
        self.assertAlmostEqual(expanded, 0.0625)
        at_floor = _adapt_parent_step(
            0.02,
            [0.020, 0.022, 0.024, 0.026],
            config,
        )
        self.assertAlmostEqual(at_floor, config.parent_update_min_learning_rate)

    def test_blockwise_rule_does_not_use_single_entry_maximum_as_gate(self):
        result = self._fit(
            max_iter=4,
            min_iter=2,
            tolerance=1e-12,
            convergence_patience=1,
            consensus_anchor_strength=0.0,
            convergence_rule="blockwise",
            convergence_rms_tolerance=1.0,
            convergence_p99_tolerance=1.0,
            parent_tolerance=1.0,
            parent_proposal_rms_tolerance=1.0,
            parent_proposal_p99_tolerance=1.0,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.config.convergence_rule, "blockwise")
        self.assertGreater(result.delta_history[-1], result.config.tolerance)

    def test_staged_symmetric_api_returns_target_posterior(self):
        result = self._fit(
            correspondence_structure="symmetric",
            consensus_inference_mode="staged",
            consensus_anchor_strength=2.0,
            consensus_initialization_restarts=3,
            consensus_initialization_iterations=10,
        )
        self.assertEqual(result.correspondence_mode, "adaptive_symmetric_staged")
        np.testing.assert_allclose(result.correspondence_matrix.sum(axis=2), 1.0)
        self.assertGreater(result.staged_consensus_iterations, 0)
        self.assertTrue(np.isfinite(result.staged_consensus_objective))

    def test_prototype_stabilized_path_is_exposed_and_normalized(self):
        result = self._fit(
            cluster_alignment_method="prototype",
            consensus_anchor_strength=4.0,
        )
        np.testing.assert_allclose(result.global_responsibilities.sum(axis=1), 1.0)
        np.testing.assert_allclose(
            result.source_responsibilities[result.availability].sum(axis=1), 1.0
        )
        self.assertEqual(result.config.cluster_alignment_method, "prototype")
        self.assertEqual(result.summary()["cluster_alignment_method"], "prototype")
        self.assertEqual(result.summary()["consensus_anchor_strength"], 4.0)

    def test_fixed_boundaries_and_no_child_ablation_share_vi_path(self):
        full = self._fit(transfer_mode="full")
        none = self._fit(transfer_mode="none")
        no_child = self._fit(use_child_hmms=False)
        np.testing.assert_allclose(full.transfer_weights[full.availability], 1.0)
        np.testing.assert_allclose(none.transfer_weights[none.availability], 0.0)
        np.testing.assert_allclose(
            full.correspondence_matrix,
            np.repeat(np.eye(2)[None, :, :], 3, axis=0),
        )
        np.testing.assert_allclose(
            none.correspondence_matrix[:, 0, :],
            none.correspondence_matrix[:, 1, :],
        )
        self.assertGreater(
            float(np.nanmin(full.consensus_probability)), 0.999
        )
        np.testing.assert_allclose(
            none.global_responsibilities,
            np.repeat(none.global_responsibilities[:1], 8, axis=0),
            atol=1e-10,
        )
        self.assertEqual(no_child.inference_method, "variational")
        self.assertFalse(no_child.config.use_child_hmms)

    def test_no_transfer_convergence_does_not_depend_on_unidentified_global_block(self):
        result = self._fit(
            transfer_mode="none",
            max_iter=20,
            min_iter=2,
            tolerance=1e-2,
        )
        self.assertTrue(result.converged)
        self.assertLess(result.n_iter, result.config.max_iter)

    def test_legacy_map_requires_explicit_switch(self):
        result = self._fit(
            inference_method="map_legacy",
            max_iter=1,
            min_iter=1,
        )
        self.assertEqual(result.inference_method, "map_legacy")
        self.assertIsNone(result.transfer_weight_variance)


if __name__ == "__main__":
    unittest.main()
