"""Targeted audit tests for the full-versus-scalar correspondence ablation."""

from __future__ import annotations

from itertools import product
from math import exp, lgamma, log
import unittest

import numpy as np

from AEC_ST_HHMM.model.forward_backward import logsumexp
from AEC_ST_HHMM.model.nested_correspondence import (
    FullCorrespondence,
    SourceAdherence,
)
from AEC_ST_HHMM.model.variational_hmm import (
    BayesianGaussianHMM,
    variational_forward_backward,
)
from AEC_ST_HHMM.model.variational_inference import _structured_allocation_update


class MinimalCorrespondenceAuditTests(unittest.TestCase):
    def test_scalar_counts_use_observed_cells_only(self) -> None:
        sources, subjects, clusters = 2, 5, 3
        availability = np.asarray(
            [[True, True, False, True, False], [True, False, True, True, True]],
            dtype=bool,
        )
        rng = np.random.default_rng(20260925)
        joint = rng.gamma(1.3, size=(sources, subjects, clusters, clusters))
        joint /= joint.sum(axis=(2, 3), keepdims=True)
        joint[~availability] = 1e6  # must not enter either soft count

        factor = SourceAdherence(sources, clusters)
        factor.update(joint, availability)
        increments = factor.posterior_beta - factor.prior_beta
        np.testing.assert_allclose(
            increments.sum(axis=1), availability.sum(axis=1), atol=1e-12
        )

        expected_diagonal = np.asarray(
            [
                sum(np.trace(joint[s, i]) for i in np.flatnonzero(availability[s]))
                for s in range(sources)
            ]
        )
        np.testing.assert_allclose(increments[:, 0], expected_diagonal, atol=1e-12)
        np.testing.assert_allclose(
            increments[:, 1], availability.sum(axis=1) - expected_diagonal, atol=1e-12
        )

    def test_scalar_mean_expected_log_and_extreme_counts_are_finite(self) -> None:
        clusters = 3
        availability = np.ones((1, 4), dtype=bool)
        cases = []
        cases.append(np.zeros((1, 4, clusters, clusters)))

        all_diagonal = np.zeros_like(cases[0])
        all_off_diagonal = np.zeros_like(cases[0])
        soft = np.zeros_like(cases[0])
        for subject in range(4):
            all_diagonal[0, subject, subject % clusters, subject % clusters] = 1.0
            global_cluster = subject % clusters
            all_off_diagonal[
                0, subject, global_cluster, (global_cluster + 1) % clusters
            ] = 1.0
            soft[0, subject] = np.arange(1, 10, dtype=float).reshape(3, 3)
            soft[0, subject] /= soft[0, subject].sum()
        cases.extend([all_diagonal, all_off_diagonal, soft])

        for index, joint in enumerate(cases):
            observed = np.zeros_like(availability) if index == 0 else availability
            factor = SourceAdherence(1, clusters)
            factor.update(joint, observed)
            self.assertTrue(np.all(np.isfinite(factor.expected_log_C(observed))))
            self.assertTrue(np.isfinite(factor.kl_to_prior()))
            np.testing.assert_allclose(factor.expected_C().sum(axis=2), 1.0)
            diagonal = np.diagonal(factor.expected_C()[0])
            np.testing.assert_allclose(diagonal, diagonal[0])
            for row in range(clusters):
                off = np.delete(factor.expected_C()[0, row], row)
                np.testing.assert_allclose(off, off[0])
            if index == 0:
                np.testing.assert_array_equal(factor.posterior_beta, factor.prior_beta)
                self.assertAlmostEqual(factor.kl_to_prior(), 0.0, places=12)

    def test_beta_kl_matches_independent_gauss_legendre_integral(self) -> None:
        factor = SourceAdherence(1, 3)
        factor.posterior_beta[0] = np.asarray([4.3, 2.7])
        analytic = factor.kl_to_prior()

        # Independent numerical integration of q(rho) log[q(rho)/p(rho)].
        nodes, weights = np.polynomial.legendre.leggauss(1200)
        rho = 0.5 * (nodes + 1.0)
        weights = 0.5 * weights
        a, b = factor.posterior_beta[0]
        a0, b0 = factor.prior_beta[0]
        log_b_q = lgamma(a) + lgamma(b) - lgamma(a + b)
        log_b_p = lgamma(a0) + lgamma(b0) - lgamma(a0 + b0)
        log_q = (a - 1.0) * np.log(rho) + (b - 1.0) * np.log1p(-rho) - log_b_q
        log_p = (a0 - 1.0) * np.log(rho) + (b0 - 1.0) * np.log1p(-rho) - log_b_p
        numeric = float(np.sum(weights * np.exp(log_q) * (log_q - log_p)))
        self.assertAlmostEqual(analytic, numeric, places=9)

    def test_uniform_correspondence_has_no_global_label_preference(self) -> None:
        sources, subjects, clusters = 3, 4, 3
        availability = np.ones((sources, subjects), dtype=bool)
        rng = np.random.default_rng(53)
        local_evidence = rng.normal(size=(sources, subjects, clusters))
        uniform_log_c = np.full(
            (sources, subjects, clusters, clusters), -log(clusters), dtype=float
        )
        q_global, _, _, _ = _structured_allocation_update(
            local_evidence,
            uniform_log_c,
            np.ones(clusters),
            availability,
        )
        np.testing.assert_allclose(
            q_global,
            np.full((subjects, clusters), 1.0 / clusters),
            atol=1e-12,
        )

    def test_full_branch_row_dirichlet_regression(self) -> None:
        factor = FullCorrespondence(2, 3)
        expected_prior = np.asarray([3.0, 0.5, 0.5])
        np.testing.assert_allclose(factor.prior_alpha[0, 0], expected_prior)
        joint = np.zeros((2, 2, 3, 3))
        joint[:, :, 0, 1] = 1.0
        availability = np.ones((2, 2), dtype=bool)
        factor.update(joint, availability)
        np.testing.assert_allclose(
            factor.posterior_alpha[:, 0, 1], factor.prior_alpha[:, 0, 1] + 2.0
        )
        np.testing.assert_allclose(factor.expected_C().sum(axis=2), 1.0)

    def test_path_entropy_is_implicit_in_variational_log_normalizer(self) -> None:
        posterior = BayesianGaussianHMM(
            initial_alpha=np.asarray([2.3, 4.1]),
            transition_alpha=np.asarray([[5.2, 1.7], [2.2, 3.3]]),
            mean=np.asarray([[-0.4], [0.8]]),
            beta=np.asarray([2.5, 3.2]),
            wishart_scale=np.asarray([[[0.7]], [[0.9]]]),
            degrees=np.asarray([5.5, 6.2]),
        )
        observations = np.asarray([[-0.2], [0.5], [1.1], [0.1]])
        fitted = variational_forward_backward(observations, posterior)
        log_initial = posterior.expected_log_initial()
        log_transition = posterior.expected_log_transition()
        log_emission = posterior.expected_log_emission(observations)

        paths = list(product(range(2), repeat=observations.shape[0]))
        log_weights = []
        for path in paths:
            value = log_initial[path[0]] + log_emission[0, path[0]]
            for time in range(1, len(path)):
                value += log_transition[path[time - 1], path[time]]
                value += log_emission[time, path[time]]
            log_weights.append(float(value))
        log_weights = np.asarray(log_weights)
        log_normalizer = float(logsumexp(log_weights))
        probabilities = np.exp(log_weights - log_normalizer)

        gamma = np.zeros_like(fitted.gamma)
        xi = np.zeros_like(fitted.xi)
        for probability, path in zip(probabilities, paths):
            for time, state in enumerate(path):
                gamma[time, state] += probability
            for time in range(len(path) - 1):
                xi[time, path[time], path[time + 1]] += probability

        path_entropy = -float(np.sum(probabilities * np.log(probabilities)))
        explicit_local_objective = float(probabilities @ log_weights) + path_entropy
        self.assertAlmostEqual(fitted.log_likelihood, log_normalizer, places=12)
        self.assertAlmostEqual(exp(fitted.log_likelihood - log_normalizer), 1.0, places=12)
        self.assertAlmostEqual(exp(explicit_local_objective - log_normalizer), 1.0, places=12)
        np.testing.assert_allclose(fitted.gamma, gamma, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(fitted.xi, xi, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
