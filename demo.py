"""Tiny end-to-end synthetic smoke test. No human data and no formal fit."""
from dataclasses import replace
import numpy as np
from AEC_ST_HHMM import fit_apc_hmm
from AEC_ST_HHMM.simulation import make_continuous_scenario
from AEC_ST_HHMM.simulation.submission_protocol import build_submission_config


def run():
    sample = make_continuous_scenario("systematic_heterogeneity", n_subjects=12,
        n_sources=4, n_clusters=3, train_lengths=[10,15,20,25], random_state=4)
    # Keep the paper's hierarchical variational estimator. Shorten its iteration budget.
    config = replace(build_submission_config(4), correspondence_mode="M3",
                     max_iter=5, min_iter=2, initial_hmm_iterations=2,
                     source_initialization_rounds=1)
    fit = fit_apc_hmm(sample.train_data, config)
    for arr, expected in [(fit.global_responsibilities,(12,3)), (fit.correspondence_matrix,(4,3,3))]:
        if arr.shape != expected or not np.isfinite(arr).all() or arr.min() < 0:
            raise ValueError("Invalid probability array")
        np.testing.assert_allclose(arr.sum(axis=-1), 1.0, rtol=0, atol=1e-9)
    print("Synthetic example with a five-iteration cap. Use the full protocol for research.")
    print("Consensus posterior shape", fit.global_responsibilities.shape)
    print("First source correspondence matrix\n", np.round(fit.correspondence_matrix[0],4))
    print("PASS. All probabilities finite and normalized.")


if __name__ == "__main__":
    run()
