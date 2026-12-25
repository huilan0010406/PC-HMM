"""Adapters for the independent-child control and ignorable observation gaps.

Run the adapters in isolated worker processes. Temporary substitutions keep
the published estimator and its frozen source files intact.
"""
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from ..model import inference, variational_inference as vi, variational_hmm as vh
from ..model.hmm_update import initialize_hmm


def fit_independent_children(data, config):
    """Use the original allocation updates with one independent HMM per cell."""
    if (not config.use_child_hmms or config.correspondence_mode != "M3"
            or config.cross_source_parent_strength or config.variational_dynamic_alignment):
        raise ValueError("Independent-child control expects the frozen M3 settings")

    cached = None

    def independent_local(normalized, availability, parents, settings):
        nonlocal cached
        if cached is None:
            shape = (*availability.shape, settings.n_clusters)
            evidence = np.zeros(shape)
            candidates = [[None] * shape[1] for _ in range(shape[0])]
            H = settings.n_states
            for s, i in zip(*np.where(availability)):
                trials = normalized[s][i]
                rng = np.random.default_rng(np.random.SeedSequence(
                    [settings.random_state, 731, int(s), int(i)]))
                initial = initialize_hmm(trials, H, rng, settings.min_covar)
                d = initial.dimension
                # Proper, exchangeable prior with no fitted cross-cell inputs.
                degrees = np.full(H, d + 2.0)
                prior = vh.BayesianGaussianHMM(
                    np.ones(H), np.ones((H, H)), np.zeros((H, d)),
                    np.full(H, 0.01), np.repeat((np.eye(d)/(d+2))[None], H, axis=0),
                    degrees,
                )
                posterior = vh.posterior_from_model(initial, min_covar=settings.min_covar)
                statistics = vh.collect_statistics(trials, posterior)
                for _ in range(settings.local_variational_iterations):
                    posterior = vh.conjugate_update(prior, statistics, settings.min_covar)
                    statistics = vh.collect_statistics(trials, posterior)
                bound = statistics.weighted_log_likelihood - vh.kl_divergence(posterior, prior)
                transitions = statistics.transitions.sum(axis=1)
                fitted = vh.LocalChildFit(
                    posterior, statistics, float(bound),
                    statistics.effective_sequences/(H+statistics.effective_sequences),
                    transitions/(H+transitions),
                    statistics.occupancy/(prior.beta+statistics.occupancy),
                )
                evidence[s, i] = bound
                candidates[s][i] = [fitted] * settings.n_clusters
            for s, i in zip(*np.where(~availability)):
                candidates[s][i] = [None] * settings.n_clusters
            cached = evidence, candidates
        evidence, candidates = cached
        return evidence.copy(), candidates

    def inactive_parents(data, allocations, candidates, base, parents, config):
        # Parent objects survive as initializer placeholders internal to the runner.
        return parents

    with patch.object(vi, "_local_child_updates", independent_local), \
         patch.object(vi, "_update_parents", inactive_parents):
        result = inference.fit_aec_st_hhmm(data, config)
    evidence = result.local_evidence[result.availability]
    if not np.array_equal(evidence, np.broadcast_to(evidence[:, :1], evidence.shape)):
        raise RuntimeError("Independent-child evidence must be identical across groups")
    return result


def calibrate_observation_intercept(state_paths, slope, target):
    """Solve the mean Bernoulli probability equation for the observed-cell grid."""
    proportion = float(np.mean(state_paths == 1))
    low, high = -30., 30.
    for _ in range(60):
        mid = (low + high)/2
        prob_1 = 1/(1+np.exp(-mid))
        prob_2 = 1/(1+np.exp(-(mid+slope)))
        if (1-proportion)*prob_1 + proportion*prob_2 < target:
            low = mid
        else:
            high = mid
    return (low+high)/2


def mask_training_times(scenario, state_paths, seed, slope, target=0.8):
    cells = list(zip(*np.where(scenario.availability)))
    states = np.concatenate([state_paths[s, i] for s, i in cells])
    eta0 = calibrate_observation_intercept(states, slope, target)
    probabilities = 1/(1+np.exp(-(eta0+slope*(states == 1))))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261217, 2]))
    observed = rng.random(len(states)) < probabilities
    train = [list(source) for source in scenario.train_data]
    available = scenario.availability.copy()
    start = 0
    for s, i in cells:
        sequence = train[s][i].copy()
        keep = observed[start:start+len(sequence)]
        sequence[~keep] = np.nan
        train[s][i] = sequence if keep.any() else None
        available[s, i] = keep.any()
        start += len(sequence)
    return train, available, {
        "eta0": eta0, "eta1": slope, "target_rate_within_available_cells": target,
        "eligible_times": len(states), "observed_times": int(observed.sum()),
        "observed_rate": float(observed.mean()), "expected_observed_rate": float(probabilities.mean()),
        "state1_observed_rate": float(observed[states == 0].mean()),
        "state2_observed_rate": float(observed[states == 1].mean()),
        "fully_masked_cells": int((scenario.availability & ~available).sum()),
        "subjects_without_observed_cells": int((~available.any(axis=0)).sum()),
    }


class _ObservedPotentials:
    def __init__(self, posterior, observed):
        self.posterior = posterior
        self.observed = observed

    def expected_log_initial(self):
        return self.posterior.expected_log_initial()

    def expected_log_transition(self):
        return self.posterior.expected_log_transition()

    def expected_log_emission(self, sequence):
        output = np.zeros((len(sequence), self.posterior.n_states))
        output[self.observed] = self.posterior.expected_log_emission(sequence[self.observed])
        return output


_complete_forward_backward = vh.variational_forward_backward
_complete_statistics = vh.collect_statistics


def masked_forward_backward(sequence, posterior):
    observed = np.isfinite(sequence[:, 0])
    potentials = posterior if observed.all() else _ObservedPotentials(posterior, observed)
    return _complete_forward_backward(sequence, potentials)


def masked_collect_statistics(sequences, posterior, weights=None):
    if all(np.isfinite(x[:, 0]).all() for x in sequences):
        return _complete_statistics(sequences, posterior, weights)
    w = np.ones(len(sequences)) if weights is None else np.asarray(weights)
    H, d = posterior.n_states, posterior.dimension
    initial = np.zeros(H)
    transitions = np.zeros((H, H))
    occupancy = np.zeros(H)
    first = np.zeros((H, d))
    second = np.zeros((H, d, d))
    evidence = 0.
    for sequence, weight in zip(sequences, w):
        if weight <= vh._EPS:
            continue
        observed = np.isfinite(sequence[:, 0])
        fb = masked_forward_backward(sequence, posterior)
        initial += weight*fb.gamma[0]
        transitions += weight*fb.xi.sum(axis=0)
        y = sequence[observed]
        gamma = weight*fb.gamma[observed]
        occupancy += gamma.sum(axis=0)
        first += gamma.T @ y
        second += np.einsum("th,td,tf->hdf", gamma, y, y)
        evidence += weight*fb.log_likelihood
    return vh.HMMSufficientStatistics(
        initial, transitions, occupancy, first, second, float(evidence), float(w.sum())
    )


def fit_with_timepoint_gaps(data, availability, config):
    """Treat missing emissions as integrated out on the original time grid."""
    config.validate()
    if not config.use_child_hmms or config.consensus_inference_mode == "staged":
        raise ValueError("Timepoint adapter expects the original joint child-HMM path")
    normalized, fragments = [], []
    for source in data:
        normalized.append([])
        fragments.append([])
        for seq in source:
            if seq is None:
                normalized[-1].append([])
                fragments[-1].append([])
                continue
            observed = np.isfinite(seq).all(axis=1)
            if not ((np.isfinite(seq).all(axis=1) | np.isnan(seq).all(axis=1)).all() and observed.any()):
                raise ValueError("Each timepoint must be fully observed or fully missing")
            normalized[-1].append([seq])
            endpoints = np.flatnonzero(np.diff(np.r_[False, observed, False]))
            fragments[-1].append([seq[a:b] for a, b in endpoints.reshape(-1, 2)])
    # Use observed contiguous runs only in the existing initializer. Its
    # allocations, parents, and length weighting remain data-derived.
    finite, actual, _ = inference._normalize_data(fragments)
    if not np.array_equal(actual, availability):
        raise RuntimeError("Timepoint availability mismatch")
    initializer = inference._initialize_hierarchy

    def initialize_with_observed_runs(data, available, settings, rng, **kwargs):
        return initializer(finite, available, settings, rng, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(inference, "_initialize_hierarchy", initialize_with_observed_runs))
        stack.enter_context(patch.object(vh, "collect_statistics", masked_collect_statistics))
        stack.enter_context(patch.object(vh, "variational_forward_backward", masked_forward_backward))
        stack.enter_context(patch.object(vi, "variational_forward_backward", masked_forward_backward))
        return vi.fit_variational_aec_st_hhmm(normalized, actual, config)
