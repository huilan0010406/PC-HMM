"""AEC-ST-HHMM inference entry point.

The default Version-6 path is structured variational inference for a learned
diagonal-gated directional source correspondence factor and parent--child HMM
hierarchy. The old MAP
implementation remains as ``map_legacy`` solely for numerical reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations, product
from math import factorial
from typing import Any, Literal, Sequence

import numpy as np

from .cluster_matching import (
    align_source_collections,
    cell_temporal_features,
    coassociation_consensus_allocations,
    soft_kmeans_allocations,
)
from .forward_backward import forward_backward, logsumexp
from .global_update import (
    emission_component_weights,
    normalize_probabilities,
    observed_data_objective,
    update_cluster_prior,
    update_exact_allocations,
    update_source_priors,
    update_source_priors_from_transfer,
)
from .hmm_update import GaussianHMM, fit_hmm, update_hmm
from .negative_transfer import (
    best_state_permutation,
    compute_negative_transfer,
    reorder_hmm,
)
from .state_agreement import compute_state_agreement
from .transfer_update import (
    HierarchicalTransferState,
    TransferTerms,
    compute_transfer_terms,
    hierarchical_transfer_penalty,
    initialize_hierarchical_transfer,
    interpolate_transfer_state,
    propose_hierarchical_transfer_update,
)


CellData = np.ndarray | Sequence[np.ndarray] | None
_EPS = 1e-12


@dataclass
class AECSTHHMMConfig:
    """Configuration for :func:`fit_aec_st_hhmm`."""

    n_clusters: int
    n_states: int
    inference_method: Literal["variational", "map_legacy"] = "variational"
    max_iter: int = 100
    min_iter: int = 5
    tolerance: float = 1e-4
    convergence_patience: int = 2
    initial_hmm_iterations: int = 5
    source_initialization_rounds: int = 3
    source_initialization_restarts: int = 1
    # Power used to balance sequence lengths while estimating source-parent
    # prototypes during initialization.  Zero reproduces ordinary time-point
    # weighting; one gives every observed cell approximately equal total
    # weight, as appropriate for a parent--random-child hierarchy.
    source_initialization_length_power: float = 0.0
    cluster_alignment_rounds: int = 2
    cluster_alignment_exact_limit: int = 5000
    cluster_alignment_method: Literal["responsibility", "prototype"] = "responsibility"
    variational_dynamic_alignment: bool = False
    # Multi-start latent-class refinement of q(G) and q(C) while holding the
    # independently initialized source-HMM evidence fixed. This targets local
    # optima in heterogeneous sources without refitting the HMM hierarchy.
    consensus_initialization_restarts: int = 1
    consensus_initialization_iterations: int = 20
    consensus_inference_mode: Literal["joint", "modular", "staged"] = "joint"
    modular_consensus_iterations: int = 20
    consensus_anchor_method: Literal["mean_source", "coassociation"] = "mean_source"
    consensus_anchor_strength: float = 1.0
    consensus_anchor_decay_iterations: int = 0
    # The anchor resolves only the initial label mode.  In the default
    # diagonal-gated model it is exactly zero after this warm-start window.
    use_anchor_warm_start_only: bool = True
    anchor_warm_start_iters: int = 20
    likelihood_annealing_start: float = 1.0
    likelihood_annealing_iterations: int = 0
    hmm_iterations_per_step: int = 1
    # Maximum coordinate-ascent sweeps over q(G,Z), q(C), and mixture weights
    # while the local HMM evidence is held fixed.  Earlier VI code performed
    # only one q--C--q sweep, which could leave this block far from its fixed
    # point before the parent HMMs moved again.
    allocation_inner_iterations: int = 5
    allocation_inner_tolerance: float = 1e-4
    parent_strength: float = 0.0
    use_child_hmms: bool = True
    child_parent_strength: float = 8.0
    parent_prior_strength: float = 1.0
    # Empirical-Bayes pseudo-cell mass for adaptive shrinkage of aligned
    # source-parent HMMs toward a cross-source hyperprototype. Zero disables
    # this optional hierarchy; observations remain generated only by children.
    cross_source_parent_strength: float = 0.0
    local_variational_iterations: int = 2
    # Damping for the source-parent HMM moment update.  The adaptive option
    # reduces the step when the outer allocation change expands and slowly
    # restores it after contracting iterations.
    parent_update_learning_rate: float = 1.0
    parent_update_min_learning_rate: float = 0.0625
    parent_update_adaptive: bool = False
    parent_update_shrink: float = 0.5
    parent_update_growth: float = 1.05
    parent_update_instability_ratio: float = 1.25
    parent_update_expansion_window: int = 4
    # Optional additional publication-grade stopping checks.  ``None`` keeps
    # backward compatibility for callers that use allocation tolerance only.
    objective_tolerance: float | None = None
    require_hard_label_stability: bool = False
    # ``max`` preserves the historical rule.  ``blockwise`` is robust to a
    # vanishing fraction of boundary cells: every identifiable allocation
    # block must satisfy both RMS and 99th-percentile tolerances, while the
    # observed maximum remains available as a diagnostic.
    convergence_rule: Literal["max", "blockwise"] = "max"
    convergence_rms_tolerance: float = 2e-3
    convergence_p99_tolerance: float = 1e-2
    parent_tolerance: float | None = None
    # Optional fixed-point audit for the undamped parent proposal.  Unlike
    # ``parent_tolerance``, this residual cannot become artificially small
    # merely because adaptive damping has reduced the accepted step size.
    # ``None`` records the diagnostic without using it as a stopping gate.
    parent_proposal_tolerance: float | None = None
    # Scale-aware fixed-point audit for the undamped parent proposal.  The
    # residual is computed separately for initial probabilities, transition
    # probabilities, standardized emission means, and whitened covariances.
    # Both tolerances must be supplied together to activate the stopping gate.
    parent_proposal_rms_tolerance: float | None = None
    parent_proposal_p99_tolerance: float | None = None
    cluster_concentration: float = 1.0
    # Per-cluster Dirichlet parameter for the source marginal used only by the
    # row-independent (no-consensus) ablation and archived MAP code.
    source_concentration: float = 1.0
    # Every row C[s,g,:] has a Dirichlet prior with this total mass and prior
    # mean ``correspondence_prior_diagonal`` on C[s,g,g].
    correspondence_prior_strength: float = 4.0
    correspondence_prior_diagonal: float = 0.75
    # APC-HMM uses a full row-stochastic correspondence matrix by default so
    # each source can express cluster-specific, asymmetric deviations from the
    # global consensus.  symmetric and diag_gated_directional are structured
    # lower-dimensional alternatives for sensitivity analyses.
    correspondence_structure: Literal[
        "full", "symmetric", "diag_gated_directional"
    ] = "full"
    # Pre-specified nested correspondence ablation.  ``None`` preserves every
    # released/archived path; M0--M3 use one common structured-VI path and
    # differ only in p(Z_is | G_i).
    correspondence_mode: Literal["M0", "M1", "M2", "M3"] | None = None
    reliability_prior_mean: float = 0.80
    reliability_prior_strength: float = 10.0
    offdiagonal_prior_concentration: float = 0.30
    correspondence_shared_strength: float = 0.0
    correspondence_leave_one_out: bool = False
    min_covar: float = 1e-4
    initial_transfer: float = 0.5
    transfer_learning_rate: float = 0.75
    transfer_max_step: float = 0.75
    transfer_inner_steps: int = 3
    transfer_intercept_mean: float = 0.0
    transfer_intercept_precision: float = 0.25
    transfer_discrepancy_mean: float = 0.0
    transfer_discrepancy_precision: float = 0.25
    transfer_source_precision: float = 1.0
    transfer_subject_precision: float = 4.0
    transfer_clip: float = 1e-6
    objective_slack: float = 1e-8
    # Backward-compatible experiment names: adaptive learns C_s, full fixes
    # C_s=I, and none makes all rows identical so G is unidentified.
    transfer_mode: Literal["adaptive", "full", "none"] = "adaptive"
    random_state: int = 0
    verbose: bool = False

    # Version-1 compatibility settings.  They are accepted so archived calls
    # still construct a config, but version-2 inference never uses them.
    history_length: int = 10
    evidence_weight: float = 1.0
    agreement_weight: float = 1.0
    penalty_weight: float = 1.0
    transfer_temperature: float = 1.0

    def validate(self) -> None:
        if self.n_clusters < 1 or self.n_states < 1:
            raise ValueError("n_clusters and n_states must be positive")
        if self.inference_method not in {"variational", "map_legacy"}:
            raise ValueError("inference_method must be 'variational' or 'map_legacy'")
        if self.max_iter < 1 or self.min_iter < 1 or self.min_iter > self.max_iter:
            raise ValueError("iteration limits are invalid")
        if self.tolerance <= 0.0 or self.convergence_patience < 1:
            raise ValueError("tolerance and convergence_patience must be positive")
        if (
            self.initial_hmm_iterations < 0
            or self.source_initialization_rounds < 0
            or self.cluster_alignment_rounds < 0
        ):
            raise ValueError("initialization iteration counts must be nonnegative")
        if self.source_initialization_restarts < 1:
            raise ValueError("source_initialization_restarts must be positive")
        if not 0.0 <= self.source_initialization_length_power <= 1.0:
            raise ValueError(
                "source_initialization_length_power must lie in [0, 1]"
            )
        if self.cluster_alignment_exact_limit < 1:
            raise ValueError("cluster_alignment_exact_limit must be positive")
        if self.cluster_alignment_method not in {"responsibility", "prototype"}:
            raise ValueError(
                "cluster_alignment_method must be 'responsibility' or 'prototype'"
            )
        if (
            self.consensus_initialization_restarts < 1
            or self.consensus_initialization_iterations < 1
            or self.modular_consensus_iterations < 1
        ):
            raise ValueError(
                "consensus initialization restarts and iterations must be positive"
            )
        if self.consensus_inference_mode not in {"joint", "modular", "staged"}:
            raise ValueError(
                "consensus_inference_mode must be 'joint', 'modular', or 'staged'"
            )
        if self.consensus_anchor_method not in {"mean_source", "coassociation"}:
            raise ValueError(
                "consensus_anchor_method must be 'mean_source' or 'coassociation'"
            )
        if self.consensus_anchor_strength < 0.0:
            raise ValueError("consensus_anchor_strength must be nonnegative")
        if self.consensus_anchor_decay_iterations < 0:
            raise ValueError("consensus_anchor_decay_iterations must be nonnegative")
        if self.anchor_warm_start_iters < 0:
            raise ValueError("anchor_warm_start_iters must be nonnegative")
        if not 0.0 < self.likelihood_annealing_start <= 1.0:
            raise ValueError("likelihood_annealing_start must lie in (0, 1]")
        if self.likelihood_annealing_iterations < 0:
            raise ValueError("likelihood_annealing_iterations must be nonnegative")
        if self.hmm_iterations_per_step < 1 or self.allocation_inner_iterations < 1:
            raise ValueError("inner iteration counts must be positive")
        if self.allocation_inner_tolerance <= 0.0:
            raise ValueError("allocation_inner_tolerance must be positive")
        if self.parent_strength < 0.0:
            raise ValueError("parent_strength must be nonnegative")
        if self.child_parent_strength <= 0.0 or self.parent_prior_strength <= 0.0:
            raise ValueError("variational HMM prior strengths must be positive")
        if self.cross_source_parent_strength < 0.0:
            raise ValueError("cross_source_parent_strength must be nonnegative")
        if self.local_variational_iterations < 1:
            raise ValueError("local_variational_iterations must be positive")
        if not 0.0 < self.parent_update_learning_rate <= 1.0:
            raise ValueError("parent_update_learning_rate must lie in (0, 1]")
        if not 0.0 < self.parent_update_min_learning_rate <= self.parent_update_learning_rate:
            raise ValueError(
                "parent_update_min_learning_rate must lie in (0, parent_update_learning_rate]"
            )
        if not 0.0 < self.parent_update_shrink < 1.0:
            raise ValueError("parent_update_shrink must lie in (0, 1)")
        if self.parent_update_growth < 1.0:
            raise ValueError("parent_update_growth must be at least one")
        if self.parent_update_instability_ratio <= 1.0:
            raise ValueError("parent_update_instability_ratio must exceed one")
        if self.parent_update_expansion_window < 3:
            raise ValueError("parent_update_expansion_window must be at least three")
        if self.objective_tolerance is not None and self.objective_tolerance <= 0.0:
            raise ValueError("objective_tolerance must be positive when supplied")
        if self.convergence_rule not in {"max", "blockwise"}:
            raise ValueError("convergence_rule must be 'max' or 'blockwise'")
        if (
            self.convergence_rms_tolerance <= 0.0
            or self.convergence_p99_tolerance <= 0.0
        ):
            raise ValueError("blockwise convergence tolerances must be positive")
        if self.parent_tolerance is not None and self.parent_tolerance <= 0.0:
            raise ValueError("parent_tolerance must be positive when supplied")
        if (
            self.parent_proposal_tolerance is not None
            and self.parent_proposal_tolerance <= 0.0
        ):
            raise ValueError(
                "parent_proposal_tolerance must be positive when supplied"
            )
        proposal_block_tolerances = (
            self.parent_proposal_rms_tolerance,
            self.parent_proposal_p99_tolerance,
        )
        if any(value is not None for value in proposal_block_tolerances):
            if any(value is None for value in proposal_block_tolerances):
                raise ValueError(
                    "parent proposal RMS and p99 tolerances must be supplied together"
                )
            if any(float(value) <= 0.0 for value in proposal_block_tolerances):
                raise ValueError(
                    "parent proposal RMS and p99 tolerances must be positive"
                )
        if self.cluster_concentration <= 0.0 or self.source_concentration <= 0.0:
            raise ValueError("mixture concentrations must be positive")
        if self.correspondence_prior_strength <= 0.0:
            raise ValueError("correspondence_prior_strength must be positive")
        if self.correspondence_shared_strength < 0.0:
            raise ValueError("correspondence_shared_strength must be nonnegative")
        if not 0.0 < self.correspondence_prior_diagonal < 1.0:
            raise ValueError(
                "correspondence_prior_diagonal must lie strictly inside (0, 1)"
            )
        if self.correspondence_structure not in {
            "full",
            "symmetric",
            "diag_gated_directional",
        }:
            raise ValueError(
                "correspondence_structure must be 'full', 'symmetric', or "
                "'diag_gated_directional'"
            )
        if self.correspondence_mode not in {None, "M0", "M1", "M2", "M3"}:
            raise ValueError(
                "correspondence_mode must be None or one of M0, M1, M2, M3"
            )
        if self.correspondence_mode is not None:
            if self.transfer_mode != "adaptive":
                raise ValueError(
                    "nested correspondence modes require transfer_mode='adaptive'"
                )
            if self.consensus_inference_mode != "joint":
                raise ValueError(
                    "nested correspondence modes require joint consensus inference"
                )
            if self.correspondence_shared_strength != 0.0:
                raise ValueError(
                    "nested correspondence modes do not permit cross-source C shrinkage"
                )
            if self.correspondence_leave_one_out:
                raise ValueError(
                    "nested correspondence modes use the frozen non-collapsed update"
                )
        if not 0.0 < self.reliability_prior_mean < 1.0:
            raise ValueError("reliability_prior_mean must lie strictly inside (0, 1)")
        if self.reliability_prior_strength <= 0.0:
            raise ValueError("reliability_prior_strength must be positive")
        if self.offdiagonal_prior_concentration <= 0.0:
            raise ValueError("offdiagonal_prior_concentration must be positive")
        if (
            self.correspondence_structure == "symmetric"
            and self.consensus_inference_mode == "modular"
        ):
            raise ValueError(
                "symmetric correspondence does not support modular consensus inference"
            )
        if (
            self.correspondence_structure == "diag_gated_directional"
            and self.consensus_inference_mode == "modular"
        ):
            raise ValueError(
                "diag_gated_directional correspondence does not support modular "
                "consensus inference"
            )
        if (
            self.correspondence_structure == "diag_gated_directional"
            and self.correspondence_leave_one_out
        ):
            raise ValueError(
                "diag_gated_directional correspondence does not implement "
                "leave-one-out correspondence updates"
            )
        if (
            self.consensus_inference_mode == "staged"
            and self.correspondence_structure != "symmetric"
        ):
            raise ValueError(
                "staged consensus inference requires symmetric correspondence"
            )
        if self.min_covar <= 0.0:
            raise ValueError("min_covar must be positive")
        if not 0.0 < self.initial_transfer < 1.0:
            raise ValueError("initial_transfer must lie strictly inside (0, 1)")
        if self.transfer_learning_rate <= 0.0 or self.transfer_max_step <= 0.0:
            raise ValueError("transfer step controls must be positive")
        if self.transfer_inner_steps < 1:
            raise ValueError("transfer_inner_steps must be positive")
        precisions = (
            self.transfer_intercept_precision,
            self.transfer_discrepancy_precision,
            self.transfer_source_precision,
            self.transfer_subject_precision,
        )
        if any(value < 0.0 for value in precisions):
            raise ValueError("transfer precisions must be nonnegative")
        if not 0.0 < self.transfer_clip < 0.5:
            raise ValueError("transfer_clip must lie inside (0, 0.5)")
        if self.objective_slack < 0.0:
            raise ValueError("objective_slack must be nonnegative")
        if self.transfer_mode not in {"adaptive", "full", "none"}:
            raise ValueError("transfer_mode must be 'adaptive', 'full', or 'none'")


@dataclass
class AECSTHHMMResult:
    """Fitted hierarchy, responsibilities, diagnostics, and convergence state."""

    global_models: list[GaussianHMM]
    source_models: list[list[GaussianHMM]]
    global_responsibilities: np.ndarray
    source_responsibilities: np.ndarray
    initial_global_responsibilities: np.ndarray
    initial_source_responsibilities: np.ndarray
    local_allocations: np.ndarray
    cluster_prior: np.ndarray
    source_priors: np.ndarray
    transfer_weights: np.ndarray
    transfer_intercept: float
    transfer_discrepancy_coefficient: float
    transfer_source_covariate: np.ndarray
    transfer_source_effects: np.ndarray
    transfer_subject_effects: np.ndarray
    transfer_scores: np.ndarray
    emission_evidence: np.ndarray
    state_agreement: np.ndarray
    negative_transfer: np.ndarray
    evidence_variance: np.ndarray
    adjusted_evidence: np.ndarray
    availability: np.ndarray
    objective_history: list[float]
    delta_history: list[float]
    transfer_history: list[list[tuple[float, ...]]]
    accepted_transfer_steps: list[int]
    accepted_model_updates: list[bool]
    converged: bool
    n_iter: int
    initialization_reference_source: int
    initialization_cluster_orders: list[tuple[int, ...]]
    config: AECSTHHMMConfig = field(repr=False)
    inference_method: str = "map_legacy"
    consensus_probability: np.ndarray | None = None
    transfer_weight_variance: np.ndarray | None = None
    transfer_logit_mean: np.ndarray | None = None
    transfer_logit_variance: np.ndarray | None = None
    transfer_intercept_variance: float = 0.0
    transfer_source_variance: np.ndarray | None = None
    transfer_subject_variance: np.ndarray | None = None
    cluster_posterior_alpha: np.ndarray | None = None
    source_posterior_alpha: np.ndarray | None = None
    joint_responsibilities: np.ndarray | None = None
    parent_posteriors: Any = None
    child_posteriors: Any = None
    candidate_child_posteriors: Any = None
    child_models: Any = None
    child_initial_data_weight: np.ndarray | None = None
    child_transition_data_weight: np.ndarray | None = None
    child_emission_data_weight: np.ndarray | None = None
    local_evidence: np.ndarray | None = None
    raw_elbo_history: list[float] = field(default_factory=list)
    global_delta_history: list[float] = field(default_factory=list)
    source_delta_history: list[float] = field(default_factory=list)
    correspondence_delta_history: list[float] = field(default_factory=list)
    parent_delta_history: list[float] = field(default_factory=list)
    parent_proposal_delta_history: list[float] = field(default_factory=list)
    parent_proposal_block_rms_history: dict[str, list[float]] = field(
        default_factory=dict
    )
    parent_proposal_block_p99_history: dict[str, list[float]] = field(
        default_factory=dict
    )
    global_rms_delta_history: list[float] = field(default_factory=list)
    source_rms_delta_history: list[float] = field(default_factory=list)
    correspondence_rms_delta_history: list[float] = field(default_factory=list)
    global_p99_delta_history: list[float] = field(default_factory=list)
    source_p99_delta_history: list[float] = field(default_factory=list)
    correspondence_p99_delta_history: list[float] = field(default_factory=list)
    global_label_changes_history: list[int] = field(default_factory=list)
    source_label_changes_history: list[int] = field(default_factory=list)
    relative_objective_delta_history: list[float] = field(default_factory=list)
    allocation_inner_iterations_history: list[int] = field(default_factory=list)
    allocation_inner_delta_history: list[float] = field(default_factory=list)
    parent_step_history: list[float] = field(default_factory=list)
    alignment_objective_gain_history: list[float] = field(default_factory=list)
    alignment_changed_history: list[bool] = field(default_factory=list)
    correspondence_matrix: np.ndarray | None = None
    correspondence_posterior_alpha: np.ndarray | None = None
    correspondence_prior_alpha: np.ndarray | None = None
    correspondence_entry_variance: np.ndarray | None = None
    reliability_mean: np.ndarray | None = None
    reliability_posterior_a: np.ndarray | None = None
    reliability_posterior_b: np.ndarray | None = None
    directional_mean: np.ndarray | None = None
    directional_posterior_delta: np.ndarray | None = None
    correspondence_mode: str = "legacy_lambda"
    consensus_initialization_objectives: list[float] = field(default_factory=list)
    selected_consensus_initialization: int = 0
    staged_consensus_iterations: int = 0
    staged_consensus_objective: float = float("nan")
    correspondence_parameter_count: int = 0
    initialization_checksums: dict[str, str] = field(default_factory=dict)

    @property
    def global_labels(self) -> np.ndarray:
        return np.argmax(self.global_responsibilities, axis=1)

    @property
    def source_labels(self) -> np.ndarray:
        labels = np.argmax(self.source_responsibilities, axis=2).astype(int)
        labels[~self.availability] = -1
        return labels

    def summary(self) -> dict[str, Any]:
        output = {
            "version": 6 if self.inference_method == "variational" else 2,
            "inference_method": self.inference_method,
            "converged": self.converged,
            "n_iter": self.n_iter,
            "n_sources": int(self.availability.shape[0]),
            "n_subjects": int(self.availability.shape[1]),
            "n_clusters": self.config.n_clusters,
            "n_states": self.config.n_states,
            "mean_correspondence_diagonal": (
                float(
                    np.mean(
                        np.diagonal(
                            self.correspondence_matrix, axis1=1, axis2=2
                        )
                    )
                )
                if self.correspondence_matrix is not None
                else float("nan")
            ),
            "correspondence_mode": self.correspondence_mode,
            "correspondence_structure": self.config.correspondence_structure,
            "source_initialization_length_power": (
                self.config.source_initialization_length_power
            ),
            "cluster_alignment_method": self.config.cluster_alignment_method,
            "consensus_inference_mode": self.config.consensus_inference_mode,
            "consensus_anchor_method": self.config.consensus_anchor_method,
            "consensus_anchor_strength": self.config.consensus_anchor_strength,
            "consensus_anchor_decay_iterations": (
                self.config.consensus_anchor_decay_iterations
            ),
            "use_anchor_warm_start_only": self.config.use_anchor_warm_start_only,
            "anchor_warm_start_iters": self.config.anchor_warm_start_iters,
            "convergence_rule": self.config.convergence_rule,
            "convergence_rms_tolerance": (
                self.config.convergence_rms_tolerance
            ),
            "convergence_p99_tolerance": (
                self.config.convergence_p99_tolerance
            ),
            "parent_tolerance": self.config.parent_tolerance,
            "parent_update_learning_rate": (
                self.config.parent_update_learning_rate
            ),
            "parent_update_min_learning_rate": (
                self.config.parent_update_min_learning_rate
            ),
            "parent_update_adaptive": self.config.parent_update_adaptive,
            "parent_proposal_tolerance": (
                self.config.parent_proposal_tolerance
            ),
            "parent_proposal_rms_tolerance": (
                self.config.parent_proposal_rms_tolerance
            ),
            "parent_proposal_p99_tolerance": (
                self.config.parent_proposal_p99_tolerance
            ),
            "reliability_prior_mean": self.config.reliability_prior_mean,
            "reliability_prior_strength": self.config.reliability_prior_strength,
            "offdiagonal_prior_concentration": (
                self.config.offdiagonal_prior_concentration
            ),
            "likelihood_annealing_start": self.config.likelihood_annealing_start,
            "likelihood_annealing_iterations": (
                self.config.likelihood_annealing_iterations
            ),
            "consensus_initialization_restarts": len(
                self.consensus_initialization_objectives
            ),
            "selected_consensus_initialization": self.selected_consensus_initialization,
            "staged_consensus_iterations": self.staged_consensus_iterations,
            "staged_consensus_objective": self.staged_consensus_objective,
            "objective": float(self.objective_history[-1]),
            "accepted_model_update_rate": float(np.mean(self.accepted_model_updates)),
            "dynamic_alignment_updates": int(np.sum(self.alignment_changed_history)),
            "dynamic_alignment_objective_gain": float(
                np.sum(self.alignment_objective_gain_history)
            ),
        }
        if self.delta_history:
            output["final_allocation_delta"] = float(self.delta_history[-1])
        if self.parent_delta_history:
            output["final_parent_delta"] = float(self.parent_delta_history[-1])
        if self.parent_proposal_delta_history:
            output["final_parent_proposal_delta"] = float(
                self.parent_proposal_delta_history[-1]
            )
        if self.parent_proposal_block_rms_history:
            final_rms = {
                block: float(history[-1])
                for block, history in self.parent_proposal_block_rms_history.items()
            }
            output["final_parent_proposal_block_rms"] = final_rms
            output["final_parent_proposal_rms_max"] = max(final_rms.values())
        if self.parent_proposal_block_p99_history:
            final_p99 = {
                block: float(history[-1])
                for block, history in self.parent_proposal_block_p99_history.items()
            }
            output["final_parent_proposal_block_p99"] = final_p99
            output["final_parent_proposal_p99_max"] = max(final_p99.values())
        if self.relative_objective_delta_history:
            output["final_relative_objective_delta"] = float(
                self.relative_objective_delta_history[-1]
            )
        if self.parent_step_history:
            output["final_parent_step"] = float(self.parent_step_history[-1])
        if self.allocation_inner_delta_history:
            output["final_allocation_inner_delta"] = float(
                self.allocation_inner_delta_history[-1]
            )
        if self.inference_method != "variational":
            observed = self.transfer_weights[self.availability]
            output.update(
                mean_transfer_weight=float(np.mean(observed)),
                transfer_intercept=float(self.transfer_intercept),
                transfer_discrepancy_coefficient=float(
                    self.transfer_discrepancy_coefficient
                ),
            )
        if self.reliability_mean is not None:
            output["reliability_mean"] = self.reliability_mean.tolist()
        return output


def _cell_to_trials(cell: CellData) -> list[np.ndarray]:
    if cell is None:
        return []
    if isinstance(cell, np.ndarray):
        array = np.asarray(cell, dtype=float)
        if array.size == 0:
            return []
        if array.ndim == 2:
            trials = [array]
        elif array.ndim == 3:
            trials = [array[index] for index in range(array.shape[0])]
        else:
            raise ValueError("a data cell must be a 2-D sequence or 3-D stack of trials")
    else:
        values = list(cell)
        if not values:
            return []
        trials = [np.asarray(value, dtype=float) for value in values]
    if any(trial.ndim != 2 or trial.shape[0] == 0 for trial in trials):
        raise ValueError("every observed trial must be a non-empty (time, dimension) matrix")
    if any(not np.all(np.isfinite(trial)) for trial in trials):
        raise ValueError("observed sequences cannot contain NaN or infinite values")
    return trials


def _normalize_data(
    data: Sequence[Sequence[CellData]],
) -> tuple[list[list[list[np.ndarray]]], np.ndarray, int]:
    sources = [list(source) for source in data]
    if not sources:
        raise ValueError("data must contain at least one source")
    n_subjects = len(sources[0])
    if n_subjects == 0 or any(len(source) != n_subjects for source in sources):
        raise ValueError("data must be a rectangular source-by-subject collection")
    normalized = [[_cell_to_trials(cell) for cell in source] for source in sources]
    availability = np.array(
        [
            [bool(normalized[source][subject]) for subject in range(n_subjects)]
            for source in range(len(sources))
        ],
        dtype=bool,
    )
    if not availability.any():
        raise ValueError("data contains no observed sequence")
    if np.any(~availability.any(axis=0)):
        raise ValueError("every subject must be observed in at least one source")
    first = next(
        trial for source in normalized for subject in source for trial in subject
    )
    dimension = first.shape[1]
    for source in normalized:
        for trials in source:
            if any(trial.shape[1] != dimension for trial in trials):
                raise ValueError("all observations must have a common dimension")
    return normalized, availability, dimension


def _softmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    shifted = values - np.max(values)
    return normalize_probabilities(np.exp(shifted))


def _subject_features(data: list[list[list[np.ndarray]]]) -> np.ndarray:
    """Legacy pooled features used only by BCC and archived initializers."""

    n_subjects = len(data[0])
    dimension = next(
        trial.shape[1] for source in data for trials in source for trial in trials
    )
    features = np.empty((n_subjects, 2 * dimension), dtype=float)
    for subject in range(n_subjects):
        observations = [trial for source in data for trial in source[subject]]
        pooled = np.concatenate(observations, axis=0)
        features[subject] = np.concatenate((pooled.mean(axis=0), pooled.std(axis=0)))
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (features - features.mean(axis=0)) / scale


def _initialize_allocations(
    features: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Compatibility wrapper used by BCC."""

    return soft_kmeans_allocations(features, n_clusters, rng)


def _flatten_trials_with_cell_weights(
    data: list[list[list[np.ndarray]]],
    cell_weights: np.ndarray,
    source_index: int | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    sequences: list[np.ndarray] = []
    weights: list[float] = []
    source_indices = range(len(data)) if source_index is None else [source_index]
    for source in source_indices:
        for subject in range(len(data[source])):
            weight = (
                float(cell_weights[source, subject])
                if source_index is None
                else float(cell_weights[subject])
            )
            for trial in data[source][subject]:
                sequences.append(trial)
                weights.append(weight)
    return sequences, weights


def _source_log_likelihoods(
    data: list[list[list[np.ndarray]]],
    source: int,
    models: Sequence[GaussianHMM],
    subjects: np.ndarray,
) -> np.ndarray:
    output = np.empty((subjects.size, len(models)), dtype=float)
    for row, subject in enumerate(subjects):
        output[row] = [
            sum(
                forward_backward(trial, model).log_likelihood
                for trial in data[source][subject]
            )
            for model in models
        ]
    return output


def _initialize_hierarchy(
    data: list[list[list[np.ndarray]]],
    availability: np.ndarray,
    config: AECSTHHMMConfig,
    rng: np.random.Generator,
    *,
    fit_global_models: bool = True,
) -> tuple[
    list[GaussianHMM],
    list[list[GaussianHMM]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    list[tuple[int, ...]],
]:
    """Independently initialize sources, align clusters, then form globals."""

    n_sources, n_subjects = availability.shape
    source_responsibilities = np.zeros(
        (n_sources, n_subjects, config.n_clusters), dtype=float
    )
    source_models: list[list[GaussianHMM]] = []

    def length_balanced_weights(sequences: Sequence[np.ndarray]) -> list[float]:
        power = config.source_initialization_length_power
        if power <= 0.0:
            return [1.0 for _ in sequences]
        lengths = np.asarray([trial.shape[0] for trial in sequences], dtype=float)
        reference = float(np.exp(np.mean(np.log(np.maximum(lengths, 1.0)))))
        return list((reference / np.maximum(lengths, 1.0)) ** power)

    for source in range(n_sources):
        observed = np.flatnonzero(availability[source])
        if observed.size < config.n_clusters:
            raise ValueError(
                "each observed source must contain at least n_clusters subjects"
            )
        features = np.vstack(
            [cell_temporal_features(data[source][subject]) for subject in observed]
        )
        dimension = features.shape[1] // 4
        feature_weights = np.concatenate(
            (
                np.full(dimension, 4.0),
                np.full(dimension, 1.0),
                np.full(dimension, 0.5),
                np.full(dimension, 0.5),
            )
        )
        all_trials = [trial for subject in observed for trial in data[source][subject]]
        best_score = float("-inf")
        best_allocations = None
        best_models = None
        for _restart in range(config.source_initialization_restarts):
            allocations = soft_kmeans_allocations(
                features,
                config.n_clusters,
                rng,
                feature_weights=feature_weights,
            )
            labels = np.argmax(allocations, axis=1)
            models: list[GaussianHMM] = []
            for cluster in range(config.n_clusters):
                trials = [
                    trial
                    for label, subject in zip(labels, observed)
                    if label == cluster
                    for trial in data[source][subject]
                ]
                if not trials:
                    trials = all_trials
                models.append(
                    fit_hmm(
                        trials,
                        config.n_states,
                        rng,
                        weights=length_balanced_weights(trials),
                        n_iter=config.initial_hmm_iterations,
                        min_covar=config.min_covar,
                    )
                )

            for _ in range(config.source_initialization_rounds):
                ll = _source_log_likelihoods(data, source, models, observed)
                mixture = normalize_probabilities(
                    allocations.sum(axis=0) + config.source_concentration
                )
                allocations = np.vstack(
                    [
                        _softmax(np.log(np.maximum(mixture, _EPS)) + row)
                        for row in ll
                    ]
                )
                cell_weights = np.zeros((n_subjects, config.n_clusters))
                cell_weights[observed] = allocations
                for cluster in range(config.n_clusters):
                    sequences, weights = _flatten_trials_with_cell_weights(
                        data,
                        cell_weights[:, cluster],
                        source_index=source,
                    )
                    if sequences and np.sum(weights) > _EPS:
                        balance = length_balanced_weights(sequences)
                        weights = [
                            weight * factor
                            for weight, factor in zip(weights, balance)
                        ]
                        models[cluster], _ = update_hmm(
                            sequences,
                            models[cluster],
                            weights=weights,
                            min_covar=config.min_covar,
                        )

            ll = _source_log_likelihoods(data, source, models, observed)
            mixture = normalize_probabilities(
                allocations.sum(axis=0) + config.source_concentration
            )
            score = float(
                np.sum(
                    logsumexp(
                        ll + np.log(np.maximum(mixture, _EPS))[None, :],
                        axis=1,
                    )
                )
            )
            if score > best_score:
                best_score = score
                best_allocations = allocations.copy()
                best_models = [model.copy() for model in models]

        if best_allocations is None or best_models is None:
            raise RuntimeError("source initialization failed")
        source_responsibilities[source, observed] = best_allocations
        source_models.append(best_models)

    (
        source_models,
        source_responsibilities,
        reference_source,
        cluster_orders,
    ) = align_source_collections(
        source_models,
        source_responsibilities,
        method=config.cluster_alignment_method,
    )
    source_responsibilities[~availability] = 0.0

    if config.consensus_anchor_method == "coassociation":
        global_responsibilities = coassociation_consensus_allocations(
            source_responsibilities,
            availability,
            config.n_clusters,
            rng,
        )
    else:
        global_responsibilities = np.zeros((n_subjects, config.n_clusters))
        for subject in range(n_subjects):
            observed_sources = np.flatnonzero(availability[:, subject])
            global_responsibilities[subject] = normalize_probabilities(
                np.mean(
                    source_responsibilities[observed_sources, subject], axis=0
                )
            )

    global_models: list[GaussianHMM] = []
    for cluster in range(config.n_clusters):
        if fit_global_models:
            cell_weights = source_responsibilities[:, :, cluster]
            sequences, weights = _flatten_trials_with_cell_weights(data, cell_weights)
            global_models.append(
                fit_hmm(
                    sequences,
                    config.n_states,
                    rng,
                    weights=weights,
                    n_iter=config.initial_hmm_iterations,
                    min_covar=config.min_covar,
                )
            )
        else:
            # Version 3 has no global-HMM likelihood.  This placeholder is
            # returned only to keep the initializer's legacy tuple stable.
            global_models.append(source_models[reference_source][cluster].copy())

    cluster_prior = update_cluster_prior(
        global_responsibilities, config.cluster_concentration
    )
    source_priors = update_source_priors(
        source_responsibilities, availability, config.source_concentration
    )
    return (
        global_models,
        source_models,
        global_responsibilities,
        source_responsibilities,
        cluster_prior,
        source_priors,
        reference_source,
        cluster_orders,
    )


def _evaluate_models(
    data: list[list[list[np.ndarray]]],
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    availability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list, list]:
    n_sources, n_subjects = availability.shape
    n_clusters = len(global_models)
    global_ll = np.full((n_sources, n_subjects, n_clusters), -np.inf)
    local_ll = np.full_like(global_ll, -np.inf)
    global_gamma: list = [[None for _ in range(n_subjects)] for _ in range(n_sources)]
    local_gamma: list = [[None for _ in range(n_subjects)] for _ in range(n_sources)]
    for source in range(n_sources):
        for subject in np.flatnonzero(availability[source]):
            trials = data[source][subject]
            global_gamma[source][subject] = []
            local_gamma[source][subject] = []
            for cluster in range(n_clusters):
                global_posteriors = [
                    forward_backward(trial, global_models[cluster]) for trial in trials
                ]
                local_posteriors = [
                    forward_backward(trial, source_models[source][cluster])
                    for trial in trials
                ]
                global_ll[source, subject, cluster] = sum(
                    item.log_likelihood for item in global_posteriors
                )
                local_ll[source, subject, cluster] = sum(
                    item.log_likelihood for item in local_posteriors
                )
                global_gamma[source][subject].append(
                    [item.gamma for item in global_posteriors]
                )
                local_gamma[source][subject].append(
                    [item.gamma for item in local_posteriors]
                )
    return global_ll, local_ll, global_gamma, local_gamma


def _copy_model_collections(
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
) -> tuple[list[GaussianHMM], list[list[GaussianHMM]]]:
    return (
        [model.copy() for model in global_models],
        [[model.copy() for model in models] for models in source_models],
    )


def _update_models(
    data: list[list[list[np.ndarray]]],
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    global_weights: np.ndarray,
    source_weights: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    config: AECSTHHMMConfig,
) -> tuple[list[GaussianHMM], list[list[GaussianHMM]]]:
    new_global = [model.copy() for model in global_models]
    for cluster in range(config.n_clusters):
        sequences, weights = _flatten_trials_with_cell_weights(
            data, global_weights[:, :, cluster]
        )
        if sequences and np.sum(weights) > _EPS:
            for _ in range(config.hmm_iterations_per_step):
                new_global[cluster], _ = update_hmm(
                    sequences,
                    new_global[cluster],
                    weights=weights,
                    min_covar=config.min_covar,
                )

    new_source = [
        [model.copy() for model in models] for models in source_models
    ]
    for source in range(len(source_models)):
        observed = availability[source]
        mean_transfer = float(np.mean(transfer_weights[source, observed]))
        for cluster in range(config.n_clusters):
            sequences, weights = _flatten_trials_with_cell_weights(
                data, source_weights[source, :, cluster], source_index=source
            )
            if not sequences or np.sum(weights) <= _EPS:
                continue
            parent_order = best_state_permutation(
                new_source[source][cluster], new_global[cluster]
            )
            aligned_parent = reorder_hmm(new_global[cluster], parent_order)
            prior_strength = config.parent_strength * mean_transfer
            for _ in range(config.hmm_iterations_per_step):
                new_source[source][cluster], _ = update_hmm(
                    sequences,
                    new_source[source][cluster],
                    weights=weights,
                    prior=aligned_parent if prior_strength > 0.0 else None,
                    prior_strength=prior_strength,
                    min_covar=config.min_covar,
                )
    return new_global, new_source


def _parent_penalty(
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    strength: float,
) -> float:
    if strength <= 0.0:
        return 0.0
    value = 0.0
    for source, models in enumerate(source_models):
        observed = availability[source]
        mean_transfer = float(np.mean(transfer_weights[source, observed]))
        for cluster, model in enumerate(models):
            value += (
                strength
                * mean_transfer
                * compute_negative_transfer(model, global_models[cluster])
            )
    return float(value)


def _transfer_penalty(
    state: HierarchicalTransferState | None,
    config: AECSTHHMMConfig,
) -> float:
    if state is None:
        return 0.0
    return hierarchical_transfer_penalty(
        state,
        config.transfer_intercept_mean,
        config.transfer_intercept_precision,
        config.transfer_source_precision,
        config.transfer_subject_precision,
        config.transfer_discrepancy_mean,
        config.transfer_discrepancy_precision,
    )


def _source_discrepancy_covariate(
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
) -> np.ndarray:
    """Robust, standardized parent/child discrepancy for each source."""

    raw = np.empty(len(source_models), dtype=float)
    for source, models in enumerate(source_models):
        distances = [
            compute_negative_transfer(model, global_models[cluster])
            for cluster, model in enumerate(models)
        ]
        raw[source] = float(
            np.median(np.log1p(np.clip(distances, 0.0, 1e12)))
        )
    centered = raw - np.mean(raw)
    scale = float(np.std(centered))
    return centered / scale if scale > 1e-10 else np.zeros_like(centered)


def _objective(
    subject_log_evidence: np.ndarray,
    cluster_prior: np.ndarray,
    source_priors: np.ndarray,
    availability: np.ndarray,
    state: HierarchicalTransferState | None,
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    weights: np.ndarray,
    config: AECSTHHMMConfig,
) -> float:
    penalty = _transfer_penalty(state, config)
    penalty += _parent_penalty(
        global_models,
        source_models,
        weights,
        availability,
        config.parent_strength,
    )
    log_prior_regularizer = float(
        config.cluster_concentration
        * np.sum(np.log(np.maximum(cluster_prior, _EPS)))
        + config.source_concentration
        * np.sum(np.log(np.maximum(source_priors, _EPS)))
    )
    return observed_data_objective(
        subject_log_evidence,
        transfer_penalty=penalty,
        log_prior_regularizer=log_prior_regularizer,
    )


def _refine_cluster_alignment(
    source_models: list[list[GaussianHMM]],
    source_priors: np.ndarray,
    local_ll: np.ndarray,
    cluster_prior: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    reference_source: int,
    cluster_orders: list[tuple[int, ...]],
    state: HierarchicalTransferState | None,
    global_models: list[GaussianHMM],
    config: AECSTHHMMConfig,
) -> tuple[
    list[list[GaussianHMM]],
    np.ndarray,
    np.ndarray,
    list[tuple[int, ...]],
]:
    """Optimize source-cluster permutations against the observed objective."""

    if config.cluster_alignment_rounds == 0 or config.transfer_mode == "none":
        return source_models, source_priors, local_ll, cluster_orders
    if config.n_clusters > 6:
        return source_models, source_priors, local_ll, cluster_orders
    exact_clip = config.transfer_clip if config.transfer_mode == "adaptive" else 0.0
    all_orders = list(permutations(range(config.n_clusters)))
    identity = tuple(range(config.n_clusters))

    def candidate_values(orders: list[tuple[int, ...]]):
        candidate_ll = local_ll.copy()
        candidate_priors = source_priors.copy()
        candidate_models = list(source_models)
        for source, order in enumerate(orders):
            candidate_ll[source] = local_ll[source][:, order]
            candidate_priors[source] = source_priors[source, list(order)]
            candidate_models[source] = [
                source_models[source][index] for index in order
            ]
        _, _, _, candidate_log_evidence = update_exact_allocations(
            candidate_ll,
            cluster_prior,
            candidate_priors,
            np.where(availability, transfer_weights, 0.5),
            availability,
            clip=exact_clip,
        )
        candidate_objective = _objective(
            candidate_log_evidence,
            cluster_prior,
            candidate_priors,
            availability,
            state,
            global_models,
            candidate_models,
            transfer_weights,
            config,
        )
        return (
            candidate_objective,
            candidate_models,
            candidate_priors,
            candidate_ll,
        )

    search_size = factorial(config.n_clusters) ** max(0, len(source_models) - 1)
    if search_size <= config.cluster_alignment_exact_limit:
        free_sources = [
            source for source in range(len(source_models)) if source != reference_source
        ]
        best_orders = [identity for _ in source_models]
        best_values = candidate_values(best_orders)
        for choices in product(all_orders, repeat=len(free_sources)):
            orders = [identity for _ in source_models]
            for source, order in zip(free_sources, choices):
                orders[source] = order
            values = candidate_values(orders)
            if values[0] > best_values[0] + config.objective_slack:
                best_orders = orders
                best_values = values
        if any(order != identity for order in best_orders):
            _, source_models, source_priors, local_ll = best_values
            for source, order in enumerate(best_orders):
                previous = cluster_orders[source]
                cluster_orders[source] = tuple(
                    previous[index] for index in order
                )
        return source_models, source_priors, local_ll, cluster_orders

    for _ in range(config.cluster_alignment_rounds):
        changed = False
        for source in range(len(source_models)):
            if source == reference_source:
                continue
            _, _, _, base_log_evidence = update_exact_allocations(
                local_ll,
                cluster_prior,
                source_priors,
                np.where(availability, transfer_weights, 0.5),
                availability,
                clip=exact_clip,
            )
            base_objective = _objective(
                base_log_evidence,
                cluster_prior,
                source_priors,
                availability,
                state,
                global_models,
                source_models,
                transfer_weights,
                config,
            )
            chosen_order = identity
            chosen_objective = base_objective
            for order in all_orders:
                if order == identity:
                    continue
                candidate_ll = local_ll.copy()
                candidate_ll[source] = local_ll[source][:, order]
                candidate_priors = source_priors.copy()
                candidate_priors[source] = source_priors[source, list(order)]
                candidate_models = list(source_models)
                candidate_models[source] = [
                    source_models[source][index] for index in order
                ]
                _, _, _, candidate_log_evidence = update_exact_allocations(
                    candidate_ll,
                    cluster_prior,
                    candidate_priors,
                    np.where(availability, transfer_weights, 0.5),
                    availability,
                    clip=exact_clip,
                )
                candidate_objective = _objective(
                    candidate_log_evidence,
                    cluster_prior,
                    candidate_priors,
                    availability,
                    state,
                    global_models,
                    candidate_models,
                    transfer_weights,
                    config,
                )
                if candidate_objective > chosen_objective + config.objective_slack:
                    chosen_order = order
                    chosen_objective = candidate_objective
            if chosen_order != identity:
                source_models[source] = [
                    source_models[source][index] for index in chosen_order
                ]
                source_priors[source] = source_priors[source, list(chosen_order)]
                local_ll[source] = local_ll[source][:, chosen_order]
                previous = cluster_orders[source]
                cluster_orders[source] = tuple(
                    previous[index] for index in chosen_order
                )
                changed = True
        if not changed:
            break
    return source_models, source_priors, local_ll, cluster_orders


def _adaptive_transfer_step(
    state: HierarchicalTransferState,
    cluster_prior: np.ndarray,
    source_priors: np.ndarray,
    global_ll: np.ndarray,
    local_ll: np.ndarray,
    availability: np.ndarray,
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    config: AECSTHHMMConfig,
) -> tuple[
    HierarchicalTransferState,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    TransferTerms,
    np.ndarray,
    int,
]:
    accepted = 0
    for _ in range(config.transfer_inner_steps):
        weights = state.weights(availability)
        q_global, q_source, joint, log_evidence = update_exact_allocations(
            local_ll,
            cluster_prior,
            source_priors,
            np.where(availability, weights, 0.5),
            availability,
            clip=config.transfer_clip,
        )
        terms = compute_transfer_terms(
            global_ll,
            local_ll,
            q_global,
            q_source,
            source_priors,
            np.where(availability, weights, 0.5),
            availability,
            clip=config.transfer_clip,
            joint_responsibilities=joint,
        )
        base = _objective(
            log_evidence,
            cluster_prior,
            source_priors,
            availability,
            state,
            global_models,
            source_models,
            weights,
            config,
        )
        proposal = propose_hierarchical_transfer_update(
            state,
            terms.cell_gradient,
            terms.cell_information,
            availability,
            learning_rate=config.transfer_learning_rate,
            max_step=config.transfer_max_step,
            intercept_mean=config.transfer_intercept_mean,
            intercept_precision=config.transfer_intercept_precision,
            source_precision=config.transfer_source_precision,
            subject_precision=config.transfer_subject_precision,
            discrepancy_mean=config.transfer_discrepancy_mean,
            discrepancy_precision=config.transfer_discrepancy_precision,
        )
        chosen = None
        chosen_values = None
        for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
            candidate = interpolate_transfer_state(state, proposal, fraction)
            candidate_weights = candidate.weights(availability)
            candidate_q_global, candidate_q_source, candidate_joint, candidate_log_evidence = (
                update_exact_allocations(
                    local_ll,
                    cluster_prior,
                    source_priors,
                    np.where(availability, candidate_weights, 0.5),
                    availability,
                    clip=config.transfer_clip,
                )
            )
            candidate_terms = compute_transfer_terms(
                global_ll,
                local_ll,
                candidate_q_global,
                candidate_q_source,
                source_priors,
                np.where(availability, candidate_weights, 0.5),
                availability,
                clip=config.transfer_clip,
                joint_responsibilities=candidate_joint,
            )
            candidate_objective = _objective(
                candidate_log_evidence,
                cluster_prior,
                source_priors,
                availability,
                candidate,
                global_models,
                source_models,
                candidate_weights,
                config,
            )
            if candidate_objective + config.objective_slack >= base:
                chosen = candidate
                chosen_values = (
                    candidate_q_global,
                    candidate_q_source,
                    candidate_joint,
                    candidate_terms,
                    candidate_log_evidence,
                )
                break
        if chosen is None or chosen_values is None:
            break
        state = chosen
        q_global, q_source, joint, terms, log_evidence = chosen_values
        accepted += 1
    weights = state.weights(availability)
    q_global, q_source, joint, log_evidence = update_exact_allocations(
        local_ll,
        cluster_prior,
        source_priors,
        np.where(availability, weights, 0.5),
        availability,
        clip=config.transfer_clip,
    )
    terms = compute_transfer_terms(
        global_ll,
        local_ll,
        q_global,
        q_source,
        source_priors,
        np.where(availability, weights, 0.5),
        availability,
        clip=config.transfer_clip,
        joint_responsibilities=joint,
    )
    return state, q_global, q_source, joint, terms, log_evidence, accepted


def _fixed_terms(
    global_ll: np.ndarray,
    local_ll: np.ndarray,
    q_global: np.ndarray,
    q_source: np.ndarray,
    source_priors: np.ndarray,
    weights: np.ndarray,
    availability: np.ndarray,
    clip: float,
    joint_responsibilities: np.ndarray | None = None,
) -> TransferTerms:
    return compute_transfer_terms(
        global_ll,
        local_ll,
        q_global,
        q_source,
        source_priors,
        np.where(availability, weights, 0.5),
        availability,
        clip=clip,
        joint_responsibilities=joint_responsibilities,
    )


def _diagnostics(
    global_ll: np.ndarray,
    local_ll: np.ndarray,
    global_gamma: list,
    local_gamma: list,
    global_models: list[GaussianHMM],
    source_models: list[list[GaussianHMM]],
    q_global: np.ndarray,
    q_source: np.ndarray,
    terms: TransferTerms,
    availability: np.ndarray,
    joint_responsibilities: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    evidence = np.full(availability.shape, np.nan)
    agreement = np.full(availability.shape, np.nan)
    discrepancy = np.full(availability.shape, np.nan)
    standardized = np.full(availability.shape, np.nan)
    for source, subject in zip(*np.where(availability)):
        if joint_responsibilities is None:
            joint_q = (
                q_global[subject, :, None]
                * q_source[source, subject, None, :]
            )
        else:
            joint_q = joint_responsibilities[source, subject]
        evidence[source, subject] = float(
            np.sum(
                joint_q
                * (
                    global_ll[source, subject, :, None]
                    - local_ll[source, subject, None, :]
                )
            )
        )
        global_cluster = int(np.argmax(q_global[subject]))
        local_cluster = int(np.argmax(q_source[source, subject]))
        result = compute_negative_transfer(
            source_models[source][local_cluster],
            global_models[global_cluster],
            return_components=True,
        )
        discrepancy[source, subject] = result.total
        agreement[source, subject] = compute_state_agreement(
            global_gamma[source][subject][global_cluster],
            local_gamma[source][subject][local_cluster],
            local_state_order=result.state_order,
        )
        standardized[source, subject] = terms.cell_gradient[source, subject] / np.sqrt(
            terms.cell_information[source, subject] + 1e-6
        )
    return evidence, agreement, discrepancy, standardized


def fit_aec_st_hhmm(
    data: Sequence[Sequence[CellData]],
    config: AECSTHHMMConfig,
) -> AECSTHHMMResult:
    """Fit the variational partial-consensus HHMM (or archived MAP version)."""

    config.validate()
    normalized_data, availability, _ = _normalize_data(data)
    if config.inference_method == "variational":
        from .variational_inference import (
            fit_staged_variational_aec_st_hhmm,
            fit_variational_aec_st_hhmm,
        )

        if config.consensus_inference_mode == "staged":
            return fit_staged_variational_aec_st_hhmm(
                normalized_data, availability, config
            )
        return fit_variational_aec_st_hhmm(normalized_data, availability, config)
    n_sources, n_subjects = availability.shape
    rng = np.random.default_rng(config.random_state)
    (
        global_models,
        source_models,
        q_global,
        q_source,
        cluster_prior,
        source_priors,
        reference_source,
        cluster_orders,
    ) = _initialize_hierarchy(normalized_data, availability, config, rng)
    initial_q_global = q_global.copy()
    initial_q_source = q_source.copy()
    transfer_source_covariate = _source_discrepancy_covariate(
        global_models, source_models
    )

    transfer_state = (
        initialize_hierarchical_transfer(
            n_sources,
            n_subjects,
            config.initial_transfer,
            source_covariate=transfer_source_covariate,
        )
        if config.transfer_mode == "adaptive"
        else None
    )
    fixed_value = {"full": 1.0, "none": 0.0}.get(config.transfer_mode)
    objective_history: list[float] = []
    delta_history: list[float] = []
    accepted_transfer_steps: list[int] = []
    accepted_model_updates: list[bool] = []
    transfer_history: list[list[tuple[float, ...]]] = [
        [tuple() for _ in range(n_subjects)] for _ in range(n_sources)
    ]
    converged = False
    stable_iterations = 0

    for iteration in range(1, config.max_iter + 1):
        old_q_global = q_global.copy()
        old_q_source = q_source.copy()
        if transfer_state is None:
            old_weights = np.where(availability, float(fixed_value), np.nan)
        else:
            old_weights = transfer_state.weights(availability)

        global_ll, local_ll, _, _ = _evaluate_models(
            normalized_data, global_models, source_models, availability
        )
        source_models, source_priors, local_ll, cluster_orders = (
            _refine_cluster_alignment(
                source_models,
                source_priors,
                local_ll,
                cluster_prior,
                old_weights,
                availability,
                reference_source,
                cluster_orders,
                transfer_state,
                global_models,
                config,
            )
        )

        if config.transfer_mode == "adaptive":
            (
                transfer_state,
                q_global,
                q_source,
                joint_responsibilities,
                terms,
                log_evidence,
                accepted,
            ) = (
                _adaptive_transfer_step(
                    transfer_state,
                    cluster_prior,
                    source_priors,
                    global_ll,
                    local_ll,
                    availability,
                    global_models,
                    source_models,
                    config,
                )
            )
            transfer_weights = transfer_state.weights(availability)
        else:
            transfer_weights = np.where(
                availability,
                1.0 if config.transfer_mode == "full" else 0.0,
                np.nan,
            )
            q_global, q_source, joint_responsibilities, log_evidence = (
                update_exact_allocations(
                    local_ll,
                    cluster_prior,
                    source_priors,
                    np.where(availability, transfer_weights, 0.5),
                    availability,
                    clip=0.0,
                )
            )
            terms = _fixed_terms(
                global_ll,
                local_ll,
                q_global,
                q_source,
                source_priors,
                transfer_weights,
                availability,
                config.transfer_clip,
                joint_responsibilities,
            )
            accepted = 0
        accepted_transfer_steps.append(accepted)

        cluster_prior = update_cluster_prior(
            q_global, config.cluster_concentration
        )
        if config.transfer_mode == "adaptive":
            source_priors = update_source_priors_from_transfer(
                q_global,
                q_source,
                terms.allocation_transfer,
                availability,
                config.source_concentration,
                joint_responsibilities,
            )
        elif config.transfer_mode == "none":
            source_priors = update_source_priors(
                q_source, availability, config.source_concentration
            )

        exact_clip = config.transfer_clip if config.transfer_mode == "adaptive" else 0.0
        q_global, q_source, joint_responsibilities, log_evidence = (
            update_exact_allocations(
                local_ll,
                cluster_prior,
                source_priors,
                np.where(availability, transfer_weights, 0.5),
                availability,
                clip=exact_clip,
            )
        )
        terms = _fixed_terms(
            global_ll,
            local_ll,
            q_global,
            q_source,
            source_priors,
            transfer_weights,
            availability,
            config.transfer_clip,
            joint_responsibilities,
        )

        base_objective = _objective(
            log_evidence,
            cluster_prior,
            source_priors,
            availability,
            transfer_state,
            global_models,
            source_models,
            transfer_weights,
            config,
        )

        if config.transfer_mode == "full":
            global_component = np.repeat(
                q_global[None, :, :], n_sources, axis=0
            ) * availability[:, :, None]
            source_component = q_source.copy()
        elif config.transfer_mode == "none":
            global_component = np.zeros_like(global_ll)
            source_component = q_source.copy()
        else:
            global_component, source_component = emission_component_weights(
                q_global,
                q_source,
                terms.global_emission,
                availability,
                joint_responsibilities,
            )

        candidate_global, candidate_source = _update_models(
            normalized_data,
            global_models,
            source_models,
            global_component,
            source_component,
            np.where(availability, transfer_weights, 0.0),
            availability,
            config,
        )
        candidate_global_ll, candidate_local_ll, _, _ = _evaluate_models(
            normalized_data, candidate_global, candidate_source, availability
        )
        (
            candidate_q_global,
            candidate_q_source,
            candidate_joint,
            candidate_log_evidence,
        ) = update_exact_allocations(
            candidate_local_ll,
            cluster_prior,
            source_priors,
            np.where(availability, transfer_weights, 0.5),
            availability,
            clip=exact_clip,
        )
        candidate_terms = _fixed_terms(
            candidate_global_ll,
            candidate_local_ll,
            candidate_q_global,
            candidate_q_source,
            source_priors,
            transfer_weights,
            availability,
            config.transfer_clip,
            candidate_joint,
        )
        candidate_objective = _objective(
            candidate_log_evidence,
            cluster_prior,
            source_priors,
            availability,
            transfer_state,
            candidate_global,
            candidate_source,
            transfer_weights,
            config,
        )
        model_accepted = candidate_objective + config.objective_slack >= base_objective
        if model_accepted:
            global_models, source_models = candidate_global, candidate_source
            global_ll, local_ll, q_global, q_source = (
                candidate_global_ll,
                candidate_local_ll,
                candidate_q_global,
                candidate_q_source,
            )
            joint_responsibilities = candidate_joint
            log_evidence = candidate_log_evidence
            terms = candidate_terms
            current_objective = candidate_objective
        else:
            current_objective = base_objective
        accepted_model_updates.append(model_accepted)
        objective_history.append(float(current_objective))

        for source, subject in zip(*np.where(availability)):
            history = list(transfer_history[source][subject])
            history.append(float(transfer_weights[source, subject]))
            transfer_history[source][subject] = tuple(history[-10:])

        global_delta = float(np.max(np.abs(q_global - old_q_global)))
        source_delta = float(np.max(np.abs(q_source - old_q_source)))
        weight_delta = float(
            np.max(
                np.abs(
                    transfer_weights[availability] - old_weights[availability]
                )
            )
        )
        if len(objective_history) > 1:
            objective_delta = abs(objective_history[-1] - objective_history[-2]) / (
                1.0 + abs(objective_history[-2])
            )
        else:
            objective_delta = np.inf
        delta = max(global_delta, source_delta, weight_delta, float(objective_delta))
        delta_history.append(delta)
        if config.verbose:
            print(
                f"AEC-ST-HHMM-v2 iter={iteration:03d} "
                f"objective={current_objective:.6f} delta={delta:.3e} "
                f"mean_lambda={np.mean(transfer_weights[availability]):.3f} "
                f"transfer_steps={accepted} model_step={int(model_accepted)}"
            )
        if iteration >= config.min_iter and delta < config.tolerance:
            stable_iterations += 1
        else:
            stable_iterations = 0
        if stable_iterations >= config.convergence_patience:
            converged = True
            break

    global_ll, local_ll, global_gamma, local_gamma = _evaluate_models(
        normalized_data, global_models, source_models, availability
    )
    transfer_weights = (
        transfer_state.weights(availability)
        if transfer_state is not None
        else np.where(availability, float(fixed_value), np.nan)
    )
    exact_clip = config.transfer_clip if config.transfer_mode == "adaptive" else 0.0
    q_global, q_source, joint_responsibilities, _ = update_exact_allocations(
        local_ll,
        cluster_prior,
        source_priors,
        np.where(availability, transfer_weights, 0.5),
        availability,
        clip=exact_clip,
    )
    terms = _fixed_terms(
        global_ll,
        local_ll,
        q_global,
        q_source,
        source_priors,
        transfer_weights,
        availability,
        config.transfer_clip,
        joint_responsibilities,
    )
    evidence, agreement, discrepancy, standardized = _diagnostics(
        global_ll,
        local_ll,
        global_gamma,
        local_gamma,
        global_models,
        source_models,
        q_global,
        q_source,
        terms,
        availability,
        joint_responsibilities,
    )
    if transfer_state is None:
        transfer_intercept = float("inf") if config.transfer_mode == "full" else float("-inf")
        transfer_discrepancy_coefficient = 0.0
        transfer_source_effects = np.zeros(n_sources)
        transfer_subject_effects = np.zeros(n_subjects)
    else:
        transfer_intercept = transfer_state.intercept
        transfer_discrepancy_coefficient = transfer_state.discrepancy_coefficient
        transfer_source_effects = transfer_state.source_effects.copy()
        transfer_subject_effects = transfer_state.subject_effects.copy()

    return AECSTHHMMResult(
        global_models=global_models,
        source_models=source_models,
        global_responsibilities=q_global,
        source_responsibilities=q_source,
        initial_global_responsibilities=initial_q_global,
        initial_source_responsibilities=initial_q_source,
        local_allocations=q_source.copy(),
        cluster_prior=cluster_prior,
        source_priors=source_priors,
        transfer_weights=transfer_weights,
        transfer_intercept=transfer_intercept,
        transfer_discrepancy_coefficient=transfer_discrepancy_coefficient,
        transfer_source_covariate=transfer_source_covariate.copy(),
        transfer_source_effects=transfer_source_effects,
        transfer_subject_effects=transfer_subject_effects,
        transfer_scores=np.where(availability, terms.cell_gradient, np.nan),
        emission_evidence=evidence,
        state_agreement=agreement,
        negative_transfer=discrepancy,
        evidence_variance=np.where(availability, terms.cell_information, np.nan),
        adjusted_evidence=standardized,
        availability=availability,
        objective_history=objective_history,
        delta_history=delta_history,
        transfer_history=transfer_history,
        accepted_transfer_steps=accepted_transfer_steps,
        accepted_model_updates=accepted_model_updates,
        converged=converged,
        n_iter=iteration,
        initialization_reference_source=reference_source,
        initialization_cluster_orders=cluster_orders,
        config=config,
    )
