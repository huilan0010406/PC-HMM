"""Scientific invariants of the new bounded reviewer experiments."""
import copy
import unittest

import numpy as np

from ..simulation.reviewer_revision_20261211 import (
    reference, captured_scenario, mask_scenario, signal_scenario,
    finalize_fixed_parents, _hash_array_collection,
)
from ..simulation.continuous_scenarios import make_continuous_scenario
from ..simulation.generate_hmm_data import generate_hmm_sequence
from ..model.inference import AECSTHHMMConfig, fit_aec_st_hhmm


class ReviewerDesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = reference(1)
        cls.base, cls.paths, cls.rng_states = captured_scenario(cls.row)

    def test_capture_preserves_actual_frozen_data_and_true_paths(self):
        for source, subject in [(0, 0), (3, 71)]:
            rng = np.random.default_rng()
            rng.bit_generator.state = self.rng_states[source, subject][0]
            y, x = generate_hmm_sequence(self.base.child_models[source][subject],
                                         int(self.base.train_lengths[source, subject]), rng)
            np.testing.assert_array_equal(y, self.base.train_data[source][subject])
            np.testing.assert_array_equal(x, self.paths[source, subject])

    def test_missingness_retains_cohort_and_fixed_target(self):
        original = _hash_array_collection(self.base.train_data)
        for name in ['mcar20', 'mcar40', 'source40', 'mnar40']:
            scenario, info = mask_scenario(self.base, self.paths, name, int(self.row['seed']))
            self.assertEqual(int((~scenario.availability).sum()), 58 if name == 'mcar20' else 115)
            self.assertTrue(np.all(scenario.availability.sum(axis=0) >= 1))
            self.assertTrue(np.all(scenario.availability.sum(axis=1) >= 3))
            self.assertTrue(all(scenario.train_data[s][i] is None for s,i in zip(*np.where(~scenario.availability))))
        self.assertEqual(original, _hash_array_collection(self.base.train_data))

    def test_mnar_uses_latent_state_signal(self):
        _, info = mask_scenario(self.base, self.paths, 'mnar40', int(self.row['seed']))
        self.assertGreater(info['state0_occupancy_missing'], info['state0_occupancy_observed'])

    def test_signal_arms_remove_only_the_specified_parent_signal(self):
        full = signal_scenario(self.base, 'both', int(self.row['seed']))
        emission = signal_scenario(self.base, 'emission_only', int(self.row['seed']))
        transition = signal_scenario(self.base, 'transition_only', int(self.row['seed']))
        for s in range(4):
            for k in range(3):
                np.testing.assert_allclose(full.source_models[s][k].initial, [.5,.5])
                np.testing.assert_allclose(np.array([.5,.5]) @ full.source_models[s][k].transition, [.5,.5])
                np.testing.assert_allclose(emission.source_models[s][k].transition, emission.source_models[s][0].transition)
                np.testing.assert_allclose(transition.source_models[s][k].means, transition.source_models[s][0].means)
                np.testing.assert_allclose(transition.source_models[s][k].covariances, transition.source_models[s][0].covariances)
            for i in [0,71]:
                np.testing.assert_array_equal(full.child_models[s][i].means, emission.child_models[s][i].means)
                np.testing.assert_array_equal(full.child_models[s][i].transition, transition.child_models[s][i].transition)
                np.testing.assert_array_equal(full.child_models[s][i].initial, transition.child_models[s][i].initial)
        np.testing.assert_array_equal(full.global_labels, self.base.global_labels)
        np.testing.assert_array_equal(full.source_labels, self.base.source_labels)

    def test_finalization_freezes_parents_and_normalizes_output(self):
        scenario = make_continuous_scenario('systematic_heterogeneity', n_subjects=9, n_sources=2,
            n_clusters=3,n_states=2,train_lengths=[6,6],test_lengths=[5,5],random_state=42)
        config = AECSTHHMMConfig(n_clusters=3,n_states=2,max_iter=3,min_iter=1,
            inference_method='variational',correspondence_mode='M3',initial_hmm_iterations=1,
            source_initialization_rounds=1,random_state=42)
        result = fit_aec_st_hhmm(scenario.train_data, config)
        before = _hash_array_collection(result.parent_posteriors)
        refreshed, diag = finalize_fixed_parents(result,scenario)
        self.assertEqual(before, _hash_array_collection(refreshed.parent_posteriors))
        np.testing.assert_allclose(refreshed.global_responsibilities.sum(axis=1),1)
        np.testing.assert_allclose(refreshed.correspondence_matrix.sum(axis=2),1)
        self.assertTrue(diag['parent_hash_unchanged'])
        for s,i in zip(*np.where(refreshed.availability)):
            k = int(np.argmax(refreshed.source_responsibilities[s,i]))
            np.testing.assert_array_equal(refreshed.child_posteriors[s][i].mean,
                                          refreshed.candidate_child_posteriors[s][i][k].posterior.mean)


if __name__ == '__main__':
    unittest.main()
