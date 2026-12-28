"""Run one extended APC-HMM complete-cell-holdout fit on Peter sources.

This is the single-method counterpart of ``run_peter_original_cell_holdout``.
It is used to extend the frozen APC-HMM optimization budget without rerunning
the DG sensitivity model.  Output fields intentionally match the archived
Full-C run so downstream paper analysis can switch directories unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..model.inference import AECSTHHMMConfig, fit_aec_st_hhmm
from .peter_natural_protocols import DEFAULT_DATA_DIR, load_stimulus_source_data
from .run_peter_original_cell_holdout import (
    masked_training_data,
    parent_predictive_by_subject,
)


METHOD = "Full-C"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_config(args: argparse.Namespace) -> AECSTHHMMConfig:
    return AECSTHHMMConfig(
        n_clusters=2,
        n_states=3,
        inference_method="variational",
        transfer_mode="adaptive",
        max_iter=args.max_iter,
        min_iter=5,
        tolerance=args.tolerance,
        convergence_patience=5,
        initial_hmm_iterations=args.initial_hmm_iterations,
        source_initialization_rounds=args.source_rounds,
        source_initialization_restarts=1,
        source_initialization_length_power=1.0,
        cluster_alignment_method="prototype",
        consensus_initialization_restarts=args.consensus_restarts,
        consensus_initialization_iterations=20,
        child_parent_strength=8.0,
        parent_prior_strength=1.0,
        local_variational_iterations=args.local_variational_iterations,
        hmm_iterations_per_step=1,
        allocation_inner_iterations=20,
        allocation_inner_tolerance=1e-4,
        parent_update_learning_rate=0.5,
        parent_update_min_learning_rate=0.015625,
        parent_update_adaptive=True,
        convergence_rule="blockwise",
        convergence_rms_tolerance=2e-3,
        convergence_p99_tolerance=1e-2,
        parent_tolerance=5e-3,
        objective_tolerance=5e-5,
        require_hard_label_stability=True,
        correspondence_structure="full",
        correspondence_prior_strength=4.0,
        correspondence_prior_diagonal=0.75,
        consensus_anchor_strength=4.0,
        use_anchor_warm_start_only=False,
        consensus_anchor_decay_iterations=40,
        min_covar=args.min_covar,
        random_state=args.fit_seed,
        verbose=args.verbose,
    )


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data, subjects, sources, lengths = load_stimulus_source_data(Path(args.data_dir).resolve())
    mask_path = Path(args.mask_file).resolve()
    with np.load(mask_path) as archive:
        mask = np.asarray(archive["mask"], dtype=bool)
    if mask.shape != lengths.shape or np.any(mask & ~np.isfinite(lengths)):
        raise ValueError("the supplied mask is incompatible with the Peter cell matrix")
    train = masked_training_data(data, mask)
    config = make_config(args)
    print(f"starting extended APC-HMM with max_iter={config.max_iter}", flush=True)
    started = time.perf_counter()
    result = fit_aec_st_hhmm(train, config)
    runtime = time.perf_counter() - started
    if getattr(args, "save_parents", False):
        # Optional private export in the same order as the new fit and its C matrices.
        arrays = {attr: np.array([[getattr(parent, attr) for parent in pair]
                                  for pair in result.source_models])
                  for attr in ("initial", "transition", "means", "covariances")}
        np.savez_compressed(output/"parents.npz", stimulus=np.asarray(sources, dtype=str),
                            correspondence=result.correspondence_matrix, **arrays)
    score, counts = parent_predictive_by_subject(result, data, mask)
    cluster_sizes = np.bincount(result.global_labels, minlength=2)
    method_row = {
        "method": METHOD,
        "parent_lpd_per_fixation": float(score.sum() / counts.sum()),
        "mean_max_global_posterior": float(np.max(result.global_responsibilities, axis=1).mean()),
        "global_cluster_sizes": "/".join(str(int(value)) for value in cluster_sizes),
        "mean_correspondence_diagonal": float(np.diagonal(result.correspondence_matrix, axis1=1, axis2=2).mean()),
        "mean_reliability": float("nan"),
        "converged": int(result.converged),
        "iterations": int(result.n_iter),
        "last_allocation_delta": float(result.delta_history[-1]),
        "last_parent_delta": float(result.parent_delta_history[-1]),
        "last_relative_objective_delta": float(
            result.relative_objective_delta_history[-1]
        ),
        "last_allocation_inner_delta": float(
            result.allocation_inner_delta_history[-1]
        ),
        "final_objective": float(result.objective_history[-1]),
        "final_raw_objective": float(result.raw_elbo_history[-1]),
        "runtime_seconds": runtime,
    }
    participant_rows = [
        {
            "subject_id": int(subject_id),
            "n_heldout_fixations": int(counts[index]),
            "full_c_lpd": float(score[index] / counts[index]),
        }
        for index, subject_id in enumerate(subjects)
    ]
    label_rows = [
        {
            "method": METHOD,
            "subject_id": int(subject_id),
            "global_label": int(result.global_labels[index]),
            "global_probability_cluster_0": float(result.global_responsibilities[index, 0]),
            "global_probability_cluster_1": float(result.global_responsibilities[index, 1]),
        }
        for index, subject_id in enumerate(subjects)
    ]
    correspondence_rows = [
        {
            "method": METHOD,
            "source": str(source_name),
            "global_cluster": global_cluster,
            "source_cluster": source_cluster,
            "posterior_mean": float(result.correspondence_matrix[source, global_cluster, source_cluster]),
        }
        for source, source_name in enumerate(sources)
        for global_cluster in range(2)
        for source_cluster in range(2)
    ]
    trace_rows = []
    for index, (bound, raw, delta) in enumerate(
        zip(result.objective_history, result.raw_elbo_history, result.delta_history)
    ):
        trace_rows.append(
            {
                "method": METHOD,
                "iteration": index + 1,
                "accepted_elbo_envelope": float(bound),
                "raw_elbo": float(raw),
                "allocation_delta": float(delta),
                "global_delta": float(result.global_delta_history[index]),
                "source_delta": float(result.source_delta_history[index]),
                "correspondence_delta": float(
                    result.correspondence_delta_history[index]
                ),
                "parent_delta": float(result.parent_delta_history[index]),
                "global_rms_delta": float(result.global_rms_delta_history[index]),
                "source_rms_delta": float(result.source_rms_delta_history[index]),
                "correspondence_rms_delta": float(
                    result.correspondence_rms_delta_history[index]
                ),
                "global_p99_delta": float(result.global_p99_delta_history[index]),
                "source_p99_delta": float(result.source_p99_delta_history[index]),
                "correspondence_p99_delta": float(
                    result.correspondence_p99_delta_history[index]
                ),
                "global_label_changes": int(
                    result.global_label_changes_history[index]
                ),
                "source_label_changes": int(
                    result.source_label_changes_history[index]
                ),
                "relative_objective_delta": float(
                    result.relative_objective_delta_history[index]
                ),
                "allocation_inner_iterations": int(
                    result.allocation_inner_iterations_history[index]
                ),
                "allocation_inner_delta": float(
                    result.allocation_inner_delta_history[index]
                ),
                "parent_step": float(result.parent_step_history[index]),
            }
        )
    metadata = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "mask_file": str(mask_path),
        "n_subjects": len(subjects),
        "n_sources": len(sources),
        "n_observed_cells": int(np.isfinite(lengths).sum()),
        "n_train_cells": int((np.isfinite(lengths) & ~mask).sum()),
        "n_test_cells": int(mask.sum()),
        "n_test_fixations": int(counts.sum()),
        "fit_seed": args.fit_seed,
    }
    _write_csv(output / "method_metrics.csv", [method_row])
    _write_csv(output / "participant_paired_metrics.csv", participant_rows)
    _write_csv(output / "labels.csv", label_rows)
    _write_csv(output / "correspondence.csv", correspondence_rows)
    _write_csv(output / "iteration_trace.csv", trace_rows)
    (output / "experiment_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "fit_configurations.json").write_text(json.dumps({METHOD: asdict(config)}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"completed APC-HMM: LPD/fixation={method_row['parent_lpd_per_fixation']:.6f}, "
        f"converged={result.converged}, iterations={result.n_iter}, "
        f"delta={method_row['last_allocation_delta']:.6g}, runtime={runtime:.1f}s",
        flush=True,
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--mask-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--fit-seed", type=int, default=20260815)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--initial-hmm-iterations", type=int, default=5)
    parser.add_argument("--source-rounds", type=int, default=3)
    parser.add_argument("--consensus-restarts", type=int, default=3)
    parser.add_argument("--local-variational-iterations", type=int, default=2)
    parser.add_argument("--min-covar", type=float, default=1e-4)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--save-parents", action="store_true", help="Private parent HMM export for the gaze illustration")
    return parser


if __name__ == "__main__":
    print(run(build_parser().parse_args()))
