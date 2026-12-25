"""Frozen APC-HMM submission simulation protocol.

The constants in this module are the single source of truth for the final
simulation.  They deliberately separate the statistical model from the
computational protocol and prevent command-line defaults from drifting across
the main experiment, transfer ablation, trace audit, and sensitivity checks.
"""

from __future__ import annotations

from dataclasses import asdict, replace

from ..model.inference import AECSTHHMMConfig


PROTOCOL_ID = "apc-hmm-submission-v1-20260820"
MAIN_REPLICATIONS = 300
CONFIRMATORY_START = 201
MAIN_BASE_SEED = 62_000_000
SENSITIVITY_BASE_SEED = 63_000_000
MCSE_TARGET = 0.01

DESIGN = {
    "subjects": 72,
    "sources": 4,
    "clusters": 3,
    "states": 2,
    "dimension": 2,
    "scenarios": (
        "high_consensus",
        "systematic_heterogeneity",
        "unequal_length_missing",
    ),
}

MATLAB_VBHEM = {
    "individual_trials": 100,
    "vbhem_trials": 50,
    "vbhem_initmode": "vbh3m",
    "workers": 4,
    "final_estimator": "vbhem_cocluster",
}

SENSITIVITY_SETTINGS = (
    {
        "name": "exact_homogeneous",
        "scenario": "exact_homogeneous",
        "true_child_strength": 8.0,
        "fit_child_parent_strength": 8.0,
        "purpose": "pooling-favourable negative control with C_s=I",
    },
    {
        "name": "bcc_symmetric_reliability",
        "scenario": "reliability_heterogeneity",
        "true_child_strength": 8.0,
        "fit_child_parent_strength": 8.0,
        "purpose": "BCC-aligned symmetric adherence truth",
    },
    {
        "name": "kappa_truth_4_fit_8",
        "scenario": "systematic_heterogeneity",
        "true_child_strength": 4.0,
        "fit_child_parent_strength": 8.0,
        "purpose": "weaker true parent-child shrinkage than fitted",
    },
    {
        "name": "kappa_truth_16_fit_8",
        "scenario": "systematic_heterogeneity",
        "true_child_strength": 16.0,
        "fit_child_parent_strength": 8.0,
        "purpose": "stronger true parent-child shrinkage than fitted",
    },
)


def build_submission_config(
    random_state: int,
    *,
    n_clusters: int = 3,
    n_states: int = 2,
    transfer_mode: str = "adaptive",
    child_parent_strength: float = 8.0,
) -> AECSTHHMMConfig:
    """Return the frozen final variational-inference configuration."""

    return AECSTHHMMConfig(
        n_clusters=n_clusters,
        n_states=n_states,
        inference_method="variational",
        max_iter=150,
        min_iter=5,
        tolerance=1e-3,
        convergence_patience=5,
        initial_hmm_iterations=10,
        source_initialization_rounds=3,
        source_initialization_restarts=1,
        source_initialization_length_power=1.0,
        cluster_alignment_rounds=2,
        cluster_alignment_exact_limit=5000,
        cluster_alignment_method="prototype",
        variational_dynamic_alignment=False,
        consensus_initialization_restarts=1,
        consensus_initialization_iterations=20,
        consensus_inference_mode="joint",
        modular_consensus_iterations=20,
        consensus_anchor_method="mean_source",
        consensus_anchor_strength=4.0,
        consensus_anchor_decay_iterations=40,
        use_anchor_warm_start_only=False,
        anchor_warm_start_iters=20,
        likelihood_annealing_start=1.0,
        likelihood_annealing_iterations=0,
        hmm_iterations_per_step=1,
        allocation_inner_iterations=20,
        allocation_inner_tolerance=1e-4,
        parent_strength=0.0,
        use_child_hmms=True,
        child_parent_strength=child_parent_strength,
        parent_prior_strength=1.0,
        cross_source_parent_strength=0.0,
        local_variational_iterations=2,
        parent_update_learning_rate=0.5,
        parent_update_min_learning_rate=0.015625,
        parent_update_adaptive=False,
        parent_update_shrink=0.5,
        parent_update_growth=1.05,
        parent_update_instability_ratio=1.25,
        parent_update_expansion_window=4,
        objective_tolerance=5e-5,
        require_hard_label_stability=True,
        convergence_rule="blockwise",
        convergence_rms_tolerance=2e-3,
        convergence_p99_tolerance=1e-2,
        parent_tolerance=5e-3,
        parent_proposal_tolerance=None,
        parent_proposal_rms_tolerance=1e-2,
        parent_proposal_p99_tolerance=5e-2,
        cluster_concentration=1.0,
        source_concentration=1.0,
        correspondence_prior_strength=4.0,
        correspondence_prior_diagonal=0.75,
        correspondence_structure="full",
        reliability_prior_mean=0.8,
        reliability_prior_strength=10.0,
        offdiagonal_prior_concentration=0.3,
        correspondence_shared_strength=0.0,
        correspondence_leave_one_out=False,
        min_covar=1e-4,
        initial_transfer=0.5,
        transfer_learning_rate=0.75,
        transfer_max_step=0.75,
        transfer_inner_steps=3,
        transfer_intercept_mean=0.0,
        transfer_intercept_precision=0.25,
        transfer_discrepancy_mean=0.0,
        transfer_discrepancy_precision=0.25,
        transfer_source_precision=1.0,
        transfer_subject_precision=4.0,
        transfer_clip=1e-6,
        objective_slack=1e-8,
        transfer_mode=transfer_mode,
        random_state=random_state,
        verbose=False,
        history_length=10,
        evidence_weight=1.0,
        agreement_weight=1.0,
        penalty_weight=1.0,
        transfer_temperature=1.0,
    )


def protocol_snapshot(random_state: int = MAIN_BASE_SEED) -> dict[str, object]:
    """Serializable protocol record embedded in formal result manifests."""

    config = build_submission_config(random_state)
    return {
        "protocol_id": PROTOCOL_ID,
        "main_replications": MAIN_REPLICATIONS,
        "confirmatory_replications": [CONFIRMATORY_START, MAIN_REPLICATIONS],
        "main_base_seed": MAIN_BASE_SEED,
        "mcse_target": MCSE_TARGET,
        "design": DESIGN,
        "model_config": asdict(config),
        "matlab_vbhem": MATLAB_VBHEM,
        "sensitivity_base_seed": SENSITIVITY_BASE_SEED,
        "sensitivity_settings": SENSITIVITY_SETTINGS,
        "sskl_analysis": {
            "descriptive": "median [Q1, Q3]",
            "paired_effect": "median paired difference and paired SSKL ratio",
            "ratio_epsilon": 1e-8,
            "outlier_audit_thresholds": [10.0, 100.0],
        },
        "trace_selection": {
            "replications_per_scenario": 5,
            "rule": "first five formal replications; selected without outcomes",
        },
    }


def with_transfer_mode(
    config: AECSTHHMMConfig, transfer_mode: str
) -> AECSTHHMMConfig:
    """Create an exact-protocol transfer ablation configuration."""

    return replace(config, transfer_mode=transfer_mode)
