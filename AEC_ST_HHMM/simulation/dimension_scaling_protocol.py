"""Frozen protocol for model-dimension sensitivity and computational scaling.

This supplement is independent of the 900-dataset confirmatory comparison.
It changes neither the released APC-HMM implementation nor its optimization
settings.  The dimension study varies only the fitted K or H on paired data;
the scaling study varies one data-size factor at a time around one baseline.
"""

from __future__ import annotations

from dataclasses import asdict, replace

from .submission_protocol import build_submission_config


PROTOCOL_ID = "apc-hmm-dimension-scaling-v2-20260917"
MISSPECIFICATION_REPLICATIONS = 30
SCALING_REPLICATIONS = 5
MISSPECIFICATION_BASE_SEED = 67_000_000
SCALING_BASE_SEED = 68_000_000

TRUE_DESIGN = {
    "scenario": "systematic_heterogeneity",
    "subjects": 72,
    "sources": 4,
    "clusters": 3,
    "states": 2,
    "dimension": 2,
    "true_child_strength": 8.0,
}

# The correctly specified K3H2 fit appears once and is the paired reference
# for both the K and H contrasts.
DIMENSION_FITS = (
    {
        "name": "K2H2",
        "fitted_clusters": 2,
        "fitted_states": 2,
        "axis": "K",
        "level": 2,
    },
    {
        "name": "K3H2",
        "fitted_clusters": 3,
        "fitted_states": 2,
        "axis": "reference",
        "level": 3,
    },
    {
        "name": "K4H2",
        "fitted_clusters": 4,
        "fitted_states": 2,
        "axis": "K",
        "level": 4,
    },
    {
        "name": "K3H1",
        "fitted_clusters": 3,
        "fitted_states": 1,
        "axis": "H",
        "level": 1,
    },
    {
        "name": "K3H3",
        "fitted_clusters": 3,
        "fitted_states": 3,
        "axis": "H",
        "level": 3,
    },
)

SCALING_BASELINE = {
    "subjects": 48,
    "sources": 4,
    "train_length": 35,
}

# The baseline is stored once even though it belongs to all three axes.
SCALING_CONDITIONS = (
    {
        "name": "N24",
        "axis": "N",
        "level": 24,
        "subjects": 24,
        "sources": 4,
        "train_length": 35,
    },
    {
        "name": "N48_S4_T35",
        "axis": "baseline",
        "level": 1,
        "subjects": 48,
        "sources": 4,
        "train_length": 35,
    },
    {
        "name": "N72",
        "axis": "N",
        "level": 72,
        "subjects": 72,
        "sources": 4,
        "train_length": 35,
    },
    {
        "name": "S2",
        "axis": "S",
        "level": 2,
        "subjects": 48,
        "sources": 2,
        "train_length": 35,
    },
    {
        "name": "S6",
        "axis": "S",
        "level": 6,
        "subjects": 48,
        "sources": 6,
        "train_length": 35,
    },
    {
        "name": "T10",
        "axis": "T",
        "level": 10,
        "subjects": 48,
        "sources": 4,
        "train_length": 10,
    },
    {
        "name": "T70",
        "axis": "T",
        "level": 70,
        "subjects": 48,
        "sources": 4,
        "train_length": 70,
    },
)


def frozen_fit_config(random_state: int, n_clusters: int = 3, n_states: int = 2):
    """Return the current M3 configuration used in this supplement."""

    return replace(
        build_submission_config(
            random_state,
            n_clusters=n_clusters,
            n_states=n_states,
        ),
        correspondence_mode="M3",
        correspondence_structure="full",
        transfer_mode="adaptive",
    )


def protocol_snapshot() -> dict[str, object]:
    """Return the complete analysis plan with no result-dependent fields."""

    config = asdict(frozen_fit_config(MISSPECIFICATION_BASE_SEED))
    config["random_state"] = "dataset seed"
    return {
        "protocol_id": PROTOCOL_ID,
        "relationship_to_main_study": (
            "separate supplementary experiments; no main-study row is replaced"
        ),
        "misspecification": {
            "replications": MISSPECIFICATION_REPLICATIONS,
            "base_seed": MISSPECIFICATION_BASE_SEED,
            "true_design": TRUE_DESIGN,
            "paired_fits": DIMENSION_FITS,
            "primary_metrics": (
                "global_ari",
                "mean_source_ari",
                "heldout_log_predictive_density_per_time",
            ),
            "diagnostics": (
                "hard and posterior cluster occupancy",
                "posterior-weighted parent-state occupancy",
                "convergence",
                "iterations",
                "runtime",
                "all errors",
            ),
            "paired_reference": "K3H2",
            "interval": "paired replication bootstrap 95% interval",
        },
        "scaling": {
            "replications": SCALING_REPLICATIONS,
            "base_seed": SCALING_BASE_SEED,
            "scenario": "systematic_heterogeneity",
            "clusters": 3,
            "states": 2,
            "dimension": 2,
            "test_length": 20,
            "baseline": SCALING_BASELINE,
            "conditions": SCALING_CONDITIONS,
            "execution": (
                "one fresh worker and one active fit at a time; fit time excludes "
                "worker startup and data generation"
            ),
            "primary_metrics": (
                "fit wall-clock seconds",
                "fresh-process peak resident memory in MiB",
            ),
            "secondary_metrics": (
                "convergence",
                "iterations",
                "global_ari",
                "mean_source_ari",
                "heldout_log_predictive_density_per_time",
            ),
            "summary": "median [Q1,Q3] and descriptive log-log slope",
        },
        "model_config": config,
        "failure_policy": (
            "retain every error and every nonconverged fit; no outcome-dependent "
            "restart, exclusion, or replacement"
        ),
        "selection_policy": (
            "condition grid, replication counts, seeds, endpoints, and summaries "
            "are frozen before formal execution"
        ),
    }
