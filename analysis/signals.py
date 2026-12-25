"""Posterior predictive rescoring and truth decoding for Appendix D.2."""
import numpy as np
from AEC_ST_HHMM.evaluation import adjusted_rand_index
from AEC_ST_HHMM.model.forward_backward import forward_backward, logsumexp
from AEC_ST_HHMM.model.inference import _cell_to_trials

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def sequence_scores(trial, posterior):
    """Compare a Markov chain with independent hidden states of the same marginals."""
    start = posterior.initial_alpha / posterior.initial_alpha.sum()
    transition = posterior.transition_alpha / posterior.transition_alpha.sum(axis=1, keepdims=True)
    emissions = posterior.posterior_predictive_log_emission(trial)
    marginal = start.copy()
    forward = np.log(start) + emissions[0]
    log_transition = np.log(transition)
    independent = float(logsumexp(np.log(marginal) + emissions[0]))
    for values in emissions[1:]:
        marginal = marginal @ transition
        independent += float(logsumexp(np.log(marginal) + values))
        forward = logsumexp(forward[:, None] + log_transition, axis=0) + values
    return np.array([logsumexp(forward), independent])


def predictive_scores(scenario, result):
    totals = np.zeros(2)
    times = 0
    for source, subject in zip(*np.where(result.availability)):
        trials = _cell_to_trials(scenario.test_data[source][subject])
        candidates = result.candidate_child_posteriors[source][subject]
        weights = result.source_responsibilities[source, subject]
        log_weights = np.log(np.maximum(weights / weights.sum(), 1e-300))[:, None]
        scores = np.array([sum(sequence_scores(trial, fit.posterior) for trial in trials)
                           for fit in candidates])
        totals += logsumexp(log_weights + scores, axis=0)
        times += sum(len(trial) for trial in trials)
    return totals / times


def truth_decode(scenario, result):
    available = result.availability
    shape = result.source_responsibilities.shape
    logs = np.zeros(shape)
    for source, subject in zip(*np.where(available)):
        trials = _cell_to_trials(scenario.train_data[source][subject])
        logs[source, subject] = [sum(forward_backward(trial, model).log_likelihood for trial in trials)
                                 for model in scenario.source_models[source]]
    log_c = np.log(np.maximum(scenario.true_correspondence_matrices, 1e-300))
    log_local_joint = log_c[:, None, :, :] + logs[:, :, None, :]
    log_g_by_source = logsumexp(log_local_joint, axis=-1)
    log_g = np.sum(np.where(available[:, :, None], log_g_by_source, 0.0), axis=0)
    log_g -= logsumexp(log_g, axis=1)[:, None]
    log_z_given_g = log_local_joint - log_g_by_source[:, :, :, None]
    log_z = logsumexp(log_g[None, :, :, None] + log_z_given_g, axis=2)
    source_truth = scenario.source_labels
    return dict(
        plug_in_consensus_ari=adjusted_rand_index(scenario.global_labels, np.argmax(log_g, axis=1)),
        plug_in_joint_marginal_source_ari=float(np.mean([
            adjusted_rand_index(truth[mask], estimates[mask])
            for truth, estimates, mask in zip(source_truth, np.argmax(log_z, axis=2), available)
        ])),
        plug_in_parent_only_source_ari=float(np.mean([
            adjusted_rand_index(truth[mask], estimates[mask])
            for truth, estimates, mask in zip(source_truth, np.argmax(logs, axis=2), available)
        ])),
        fitted_local_evidence_source_ari=float(np.mean([
            adjusted_rand_index(truth[mask], estimates[mask])
            for truth, estimates, mask in zip(source_truth, np.argmax(result.local_evidence, axis=2), available)
        ])),
    )
