"""Independent formula checks for the M0--M3 correspondence diagnostic.

These checks intentionally use scalar loops, finite differences, and explicit
state/path enumeration rather than the vectorised routines under test.
"""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from AEC_ST_HHMM.model.nested_correspondence import (
    ClusterAdherence,
    FullCorrespondence,
    IdentityCorrespondence,
    SourceAdherence,
)
from AEC_ST_HHMM.model.variational_hmm import (
    BayesianGaussianHMM,
    collect_statistics,
    fit_local_child,
    kl_divergence,
    variational_forward_backward,
)
from AEC_ST_HHMM.model.variational_inference import _structured_allocation_update


def _fd_digamma(x: float, step: float = 1e-5) -> float:
    """Derivative of log-Gamma, independent of the project digamma code."""

    return (math.lgamma(x + step) - math.lgamma(x - step)) / (2.0 * step)


def _independent_dirichlet_kl(alpha: np.ndarray, prior: np.ndarray) -> float:
    alpha = np.asarray(alpha, dtype=float)
    prior = np.asarray(prior, dtype=float)
    value = math.lgamma(float(alpha.sum())) - sum(map(math.lgamma, alpha))
    value -= math.lgamma(float(prior.sum())) - sum(map(math.lgamma, prior))
    value += sum(
        (float(a) - float(b))
        * (_fd_digamma(float(a)) - _fd_digamma(float(alpha.sum())))
        for a, b in zip(alpha, prior)
    )
    return value


def _logsumexp(values: np.ndarray) -> float:
    maximum = float(np.max(values))
    return maximum + math.log(float(np.exp(values - maximum).sum()))


class IndependentCorrespondenceFormulaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.s = 2
        self.n = 5
        self.k = 3
        self.availability = np.asarray(
            [[True, True, False, True, True], [True, False, True, True, True]]
        )
        global_labels = np.asarray([0, 1, 2, 1, 0])
        source_labels = np.asarray([[0, 2, 1, 1, 2], [1, 2, 2, 0, 0]])
        self.joint = np.zeros((self.s, self.n, self.k, self.k))
        for source in range(self.s):
            for subject in range(self.n):
                if self.availability[source, subject]:
                    self.joint[
                        source,
                        subject,
                        global_labels[subject],
                        source_labels[source, subject],
                    ] = 1.0

    def _loop_counts(self) -> np.ndarray:
        counts = np.zeros((self.s, self.k, self.k))
        for source in range(self.s):
            for subject in range(self.n):
                if not self.availability[source, subject]:
                    continue
                for global_cluster in range(self.k):
                    for source_cluster in range(self.k):
                        counts[source, global_cluster, source_cluster] += self.joint[
                            source, subject, global_cluster, source_cluster
                        ]
        return counts

    def test_exact_counts_and_conjugate_updates(self) -> None:
        counts = self._loop_counts()
        m1 = SourceAdherence(self.s, self.k)
        m2 = ClusterAdherence(self.s, self.k)
        m3 = FullCorrespondence(self.s, self.k)
        for model in (m1, m2, m3):
            model.update(self.joint, self.availability)

        expected_m1 = np.zeros((self.s, 2))
        expected_m2 = np.zeros((self.s, self.k, 2))
        for source in range(self.s):
            diagonal = sum(counts[source, row, row] for row in range(self.k))
            total = counts[source].sum()
            expected_m1[source] = [3.0 + diagonal, 1.0 + total - diagonal]
            for row in range(self.k):
                expected_m2[source, row] = [
                    3.0 + counts[source, row, row],
                    1.0 + counts[source, row].sum() - counts[source, row, row],
                ]
        np.testing.assert_allclose(m1.posterior_beta, expected_m1)
        np.testing.assert_allclose(m2.posterior_beta, expected_m2)
        np.testing.assert_allclose(m3.posterior_alpha, m3.prior_alpha + counts)

    def test_expected_log_is_not_log_posterior_mean(self) -> None:
        model = SourceAdherence(1, self.k)
        model.posterior_beta[0] = [5.5, 3.25]
        actual = model.expected_log_C(np.ones((1, 1), dtype=bool))[0, 0]
        total = 8.75
        expected_diag = _fd_digamma(5.5) - _fd_digamma(total)
        expected_off = _fd_digamma(3.25) - _fd_digamma(total) - math.log(2.0)
        self.assertAlmostEqual(actual[0, 0], expected_diag, places=7)
        self.assertAlmostEqual(actual[0, 1], expected_off, places=7)
        self.assertGreater(abs(actual[0, 0] - math.log(5.5 / total)), 1e-3)

    def test_kl_matches_independent_loggamma_derivative(self) -> None:
        m1 = SourceAdherence(1, self.k)
        m1.posterior_beta[0] = [8.25, 4.75]
        self.assertAlmostEqual(
            m1.kl_to_prior(),
            _independent_dirichlet_kl(m1.posterior_beta[0], m1.prior_beta[0]),
            places=6,
        )
        m3 = FullCorrespondence(1, self.k)
        m3.posterior_alpha[0] += np.asarray(
            [[2.0, 1.0, 4.0], [0.5, 3.0, 1.5], [2.0, 0.25, 4.0]]
        )
        expected = sum(
            _independent_dirichlet_kl(m3.posterior_alpha[0, row], m3.prior_alpha[0, row])
            for row in range(self.k)
        )
        self.assertAlmostEqual(m3.kl_to_prior(), expected, places=6)

    def test_m0_has_true_structural_zeros_and_m1_has_no_one_over_k_floor(self) -> None:
        m0 = IdentityCorrespondence(1, self.k)
        elog = m0.expected_log_C(np.ones((1, 1), dtype=bool))[0, 0]
        self.assertTrue(np.all(np.isneginf(elog[~np.eye(self.k, dtype=bool)])))
        m1 = SourceAdherence(1, self.k)
        adverse = np.zeros((1, 30, self.k, self.k))
        availability = np.ones((1, 30), dtype=bool)
        for subject in range(30):
            row = subject % self.k
            adverse[0, subject, row, (row + 1) % self.k] = 1.0
        m1.update(adverse, availability)
        rho = float(m1.expected_C()[0, 0, 0])
        self.assertLess(rho, 1.0 / self.k)

    def test_m2_and_m3_differ_only_when_offdiagonal_destinations_differ(self) -> None:
        m2 = ClusterAdherence(1, self.k)
        m3 = FullCorrespondence(1, self.k)
        joint = np.zeros((1, 12, self.k, self.k))
        availability = np.ones((1, 12), dtype=bool)
        for subject in range(12):
            joint[0, subject, 0, 1 if subject < 10 else 2] = 1.0
        m2.update(joint, availability)
        m3.update(joint, availability)
        self.assertAlmostEqual(m2.expected_C()[0, 0, 1], m2.expected_C()[0, 0, 2])
        self.assertGreater(m3.expected_C()[0, 0, 1], m3.expected_C()[0, 0, 2])

    def test_structured_allocation_matches_explicit_enumeration(self) -> None:
        local = np.asarray([[[0.2, -0.3]], [[-0.1, 0.4]]])
        availability = np.ones((2, 1), dtype=bool)
        log_c = np.log(
            np.asarray(
                [
                    [[[0.7, 0.3], [0.2, 0.8]]],
                    [[[0.6, 0.4], [0.1, 0.9]]],
                ]
            )
        )
        alpha = np.asarray([2.0, 1.0])
        qg, qz, joint, bound = _structured_allocation_update(
            local, log_c, alpha, availability
        )
        elog_pi = np.asarray(
            [_fd_digamma(2.0) - _fd_digamma(3.0), _fd_digamma(1.0) - _fd_digamma(3.0)]
        )
        states = []
        log_weights = []
        for g, z0, z1 in itertools.product(range(2), repeat=3):
            states.append((g, z0, z1))
            log_weights.append(
                elog_pi[g] + log_c[0, 0, g, z0] + local[0, 0, z0]
                + log_c[1, 0, g, z1] + local[1, 0, z1]
            )
        log_weights = np.asarray(log_weights)
        log_z = _logsumexp(log_weights)
        weights = np.exp(log_weights - log_z)
        qg_ref = np.zeros(2)
        qz_ref = np.zeros((2, 2))
        joint_ref = np.zeros((2, 2, 2))
        for weight, (g, z0, z1) in zip(weights, states):
            qg_ref[g] += weight
            qz_ref[0, z0] += weight
            qz_ref[1, z1] += weight
            joint_ref[0, g, z0] += weight
            joint_ref[1, g, z1] += weight
        np.testing.assert_allclose(qg[0], qg_ref, atol=2e-8)
        np.testing.assert_allclose(qz[:, 0], qz_ref, atol=2e-8)
        np.testing.assert_allclose(joint[:, 0], joint_ref, atol=2e-8)
        self.assertAlmostEqual(bound, log_z, places=7)


class IndependentHMMEnumerationTests(unittest.TestCase):
    def _posterior(self) -> BayesianGaussianHMM:
        return BayesianGaussianHMM(
            initial_alpha=np.asarray([3.0, 2.0]),
            transition_alpha=np.asarray([[4.0, 1.5], [1.25, 3.75]]),
            mean=np.asarray([[-0.5], [0.8]]),
            beta=np.asarray([2.5, 3.0]),
            wishart_scale=np.asarray([[[0.7]], [[0.9]]]),
            degrees=np.asarray([4.0, 5.0]),
        )

    def _enumerate(self, observations: np.ndarray, posterior: BayesianGaussianHMM):
        log_pi = posterior.expected_log_initial()
        log_a = posterior.expected_log_transition()
        log_b = posterior.expected_log_emission(observations)
        paths = list(itertools.product(range(2), repeat=len(observations)))
        log_weight = []
        for path in paths:
            value = log_pi[path[0]] + log_b[0, path[0]]
            for time in range(1, len(path)):
                value += log_a[path[time - 1], path[time]] + log_b[time, path[time]]
            log_weight.append(value)
        log_weight = np.asarray(log_weight)
        log_z = _logsumexp(log_weight)
        probability = np.exp(log_weight - log_z)
        gamma = np.zeros((len(observations), 2))
        xi = np.zeros((len(observations) - 1, 2, 2))
        for p, path in zip(probability, paths):
            for time, state in enumerate(path):
                gamma[time, state] += p
            for time in range(len(path) - 1):
                xi[time, path[time], path[time + 1]] += p
        entropy = -float(np.sum(probability * np.log(probability)))
        expected_log_potential = float(np.sum(probability * log_weight))
        return gamma, xi, log_z, entropy, expected_log_potential

    def test_forward_backward_and_path_entropy_match_enumeration(self) -> None:
        observations = np.asarray([[-0.7], [0.1], [1.0], [0.4]])
        posterior = self._posterior()
        gamma, xi, log_z, entropy, expected = self._enumerate(observations, posterior)
        actual = variational_forward_backward(observations, posterior)
        np.testing.assert_allclose(actual.gamma, gamma, atol=1e-11)
        np.testing.assert_allclose(actual.xi, xi, atol=1e-11)
        self.assertAlmostEqual(actual.log_likelihood, log_z, places=11)
        self.assertAlmostEqual(expected + entropy, log_z, places=11)

    def test_sufficient_statistics_match_enumerated_marginals(self) -> None:
        observations = np.asarray([[-0.7], [0.1], [1.0], [0.4]])
        posterior = self._posterior()
        gamma, xi, log_z, _, _ = self._enumerate(observations, posterior)
        stats = collect_statistics([observations], posterior)
        np.testing.assert_allclose(stats.initial, gamma[0], atol=1e-11)
        np.testing.assert_allclose(stats.transitions, xi.sum(axis=0), atol=1e-11)
        np.testing.assert_allclose(stats.occupancy, gamma.sum(axis=0), atol=1e-11)
        np.testing.assert_allclose(stats.first_moment, gamma.T @ observations, atol=1e-11)
        for state in range(2):
            expected_second = (observations * gamma[:, state, None]).T @ observations
            np.testing.assert_allclose(stats.second_moment[state], expected_second, atol=1e-11)
        self.assertAlmostEqual(stats.weighted_log_likelihood, log_z, places=11)

    def _independent_hmm_kl(self, posterior: BayesianGaussianHMM, prior: BayesianGaussianHMM) -> float:
        value = _independent_dirichlet_kl(posterior.initial_alpha, prior.initial_alpha)
        dimension = posterior.dimension
        for state in range(posterior.n_states):
            value += _independent_dirichlet_kl(posterior.transition_alpha[state], prior.transition_alpha[state])
            wq, wp = posterior.wishart_scale[state], prior.wishart_scale[state]
            nq, np_ = float(posterior.degrees[state]), float(prior.degrees[state])
            bq, bp = float(posterior.beta[state]), float(prior.beta[state])
            logdet_q = float(np.linalg.slogdet(wq)[1])
            logdet_p = float(np.linalg.slogdet(wp)[1])
            expected_logdet = sum(_fd_digamma((nq + 1.0 - index) / 2.0) for index in range(1, dimension + 1)) + dimension * math.log(2.0) + logdet_q
            def log_multi_gamma(x: float) -> float:
                return dimension * (dimension - 1) * math.log(math.pi) / 4.0 + sum(math.lgamma(x + (1.0 - index) / 2.0) for index in range(1, dimension + 1))
            log_z_q = nq * dimension * math.log(2.0) / 2.0 + nq * logdet_q / 2.0 + log_multi_gamma(nq / 2.0)
            log_z_p = np_ * dimension * math.log(2.0) / 2.0 + np_ * logdet_p / 2.0 + log_multi_gamma(np_ / 2.0)
            wishart = 0.5 * (nq - np_) * expected_logdet - 0.5 * nq * dimension + 0.5 * nq * np.trace(np.linalg.solve(wp, wq)) - log_z_q + log_z_p
            difference = posterior.mean[state] - prior.mean[state]
            normal = 0.5 * (dimension * (bp / bq - 1.0 + math.log(bq / bp)) + bp * nq * difference @ wq @ difference)
            value += max(float(wishart + normal), 0.0)
        return float(value)

    def test_local_evidence_is_log_normalizer_minus_parameter_kl(self) -> None:
        observations = np.asarray([[-0.7], [0.1], [1.0], [0.4]])
        prior = self._posterior()
        fit = fit_local_child([observations], prior, n_iter=2, min_covar=1e-5)
        _, _, log_z, _, _ = self._enumerate(observations, fit.posterior)
        self.assertAlmostEqual(fit.statistics.weighted_log_likelihood, log_z, places=10)
        independent_kl = self._independent_hmm_kl(fit.posterior, prior)
        self.assertAlmostEqual(kl_divergence(fit.posterior, prior), independent_kl, places=6)
        self.assertAlmostEqual(
            fit.evidence_lower_bound,
            log_z - independent_kl,
            places=6,
        )

    def test_hmm_state_permutation_preserves_log_normalizer(self) -> None:
        observations = np.asarray([[-0.7], [0.1], [1.0], [0.4]])
        original = self._posterior()
        order = np.asarray([1, 0])
        permuted = BayesianGaussianHMM(
            initial_alpha=original.initial_alpha[order],
            transition_alpha=original.transition_alpha[np.ix_(order, order)],
            mean=original.mean[order],
            beta=original.beta[order],
            wishart_scale=original.wishart_scale[order],
            degrees=original.degrees[order],
        )
        first = variational_forward_backward(observations, original)
        second = variational_forward_backward(observations, permuted)
        self.assertAlmostEqual(first.log_likelihood, second.log_likelihood, places=11)
        np.testing.assert_allclose(first.gamma[:, order], second.gamma, atol=1e-11)
        np.testing.assert_allclose(first.xi[:, order][:, :, order], second.xi, atol=1e-11)


if __name__ == "__main__":
    unittest.main()
