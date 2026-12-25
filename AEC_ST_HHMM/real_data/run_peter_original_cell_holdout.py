"""Run Full-C and DG on original Peter sources using complete-cell holdout.

A source is one stimulus image, and a test item is an entire unobserved
participant--source scanpath. Prediction uses only fitted source-parent HMMs
plus q(G_i) from the participant's other observed sources.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..model.forward_backward import forward_backward, logsumexp
from ..model.inference import AECSTHHMMConfig, fit_aec_st_hhmm
from .peter_natural_protocols import (
    DEFAULT_DATA_DIR,
    cell_holdout_mask,
    load_stimulus_source_data,
)


METHODS = ("Full-C", "DG-AEC-ST-HHMM")


def make_config(method: str, seed: int, args: argparse.Namespace) -> AECSTHHMMConfig:
    common = dict(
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
        random_state=seed,
        verbose=args.verbose,
    )
    if method == "Full-C":
        return AECSTHHMMConfig(
            **common,
            correspondence_structure="full",
            correspondence_prior_strength=4.0,
            correspondence_prior_diagonal=0.75,
            consensus_anchor_strength=4.0,
            use_anchor_warm_start_only=False,
            consensus_anchor_decay_iterations=40,
        )
    if method == "DG-AEC-ST-HHMM":
        return AECSTHHMMConfig(
            **common,
            correspondence_structure="diag_gated_directional",
            reliability_prior_mean=0.80,
            reliability_prior_strength=10.0,
            offdiagonal_prior_concentration=0.30,
            consensus_anchor_strength=1.0,
            use_anchor_warm_start_only=False,
            consensus_anchor_decay_iterations=40,
        )
    raise ValueError(f"unknown method: {method}")


def masked_training_data(
    data: Sequence[Sequence[np.ndarray | None]], mask: np.ndarray
) -> list[list[np.ndarray | None]]:
    return [
        [
            None if mask[source, subject] else cell
            for subject, cell in enumerate(source_cells)
        ]
        for source, source_cells in enumerate(data)
    ]


def parent_predictive_by_subject(
    result: Any,
    data: Sequence[Sequence[np.ndarray | None]],
    test_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Score whole held-out cells from q(G), C, and source parent HMMs."""

    n_subjects = result.availability.shape[1]
    log_score = np.zeros(n_subjects, dtype=float)
    n_time = np.zeros(n_subjects, dtype=int)
    for source, subject in zip(*np.where(test_mask)):
        sequence = data[source][subject]
        if sequence is None:
            continue
        weights = result.global_responsibilities[subject] @ result.correspondence_matrix[source]
        weights = weights / weights.sum()
        per_cluster = np.asarray(
            [forward_backward(sequence, model).log_likelihood for model in result.source_models[source]],
            dtype=float,
        )
        log_score[subject] += float(
            logsumexp(np.log(np.maximum(weights, 1e-300)) + per_cluster)
        )
        n_time[subject] += len(sequence)
    if np.any(n_time == 0):
        raise ValueError("every participant needs at least one held-out cell")
    return log_score, n_time


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_report(
    output: Path,
    rows: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> None:
    indexed = {str(row["method"]): row for row in rows}
    difference = np.asarray([float(row["dg_minus_full_c_lpd"]) for row in paired])
    text = f"""# Original Peter sources: complete-cell-holdout experiment

## Technical summary

This is a matched complete-cell-holdout experiment on the original Peter
structure: 120 stimulus sources, one short scanpath per observed cell. A
seeded {metadata["cell_fraction"]:.0%} mask hides
{metadata["n_test_cells"]:,} complete participant--source sequences. Both
methods use exactly the same training cells and are scored by parent-predictive
log density per held-out fixation; higher is better.

| Method | Parent-predictive LPD / fixation | Cluster sizes | Final allocation delta | Strictly converged |
|---|---:|---:|---:|---|
| Full-C | {float(indexed["Full-C"]["parent_lpd_per_fixation"]):.5f} | {indexed["Full-C"]["global_cluster_sizes"]} | {float(indexed["Full-C"]["last_allocation_delta"]):.5f} | {indexed["Full-C"]["converged"]} |
| DG-AEC-ST-HHMM | {float(indexed["DG-AEC-ST-HHMM"]["parent_lpd_per_fixation"]):.5f} | {indexed["DG-AEC-ST-HHMM"]["global_cluster_sizes"]} | {float(indexed["DG-AEC-ST-HHMM"]["last_allocation_delta"]):.5f} | {indexed["DG-AEC-ST-HHMM"]["converged"]} |

The participant-equal DG minus Full-C difference is {difference.mean():.5f}
LPD/fixation. This is a predictive comparison, not a recovery-ARI result:
there are no verified global participant labels.

## Definition of the held-out score

For a held-out cell, no child HMM is learned. The model predicts the whole
scanpath with the source-parent mixture implied by the participant's global
posterior and the source correspondence matrix. This directly evaluates
information borrowing for a fully missing short cell.

## Required caution

A method that reaches its iteration limit without strict convergence cannot
support a definitive clustering conclusion. Read iteration_trace.csv,
labels.csv, and correspondence.csv with the score. In particular, a near-one
global posterior can represent a single-cluster collapse rather than a
meaningful consensus partition.
"""
    (output / "REPORT.md").write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data, subjects, sources, lengths = load_stimulus_source_data(Path(args.data_dir).resolve())
    mask = cell_holdout_mask(data, args.cell_fraction, args.mask_seed)
    train = masked_training_data(data, mask)
    rows: list[dict[str, Any]] = []
    paired_by_method: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    labels: list[dict[str, Any]] = []
    correspondence: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    configurations: dict[str, Any] = {}

    for method_index, method in enumerate(METHODS):
        config = make_config(method, args.fit_seed + method_index, args)
        configurations[method] = asdict(config)
        print(f"starting {method}", flush=True)
        started = time.perf_counter()
        result = fit_aec_st_hhmm(train, config)
        runtime = time.perf_counter() - started
        score, counts = parent_predictive_by_subject(result, data, mask)
        paired_by_method[method] = (score, counts)
        cluster_sizes = np.bincount(result.global_labels, minlength=config.n_clusters).tolist()
        rows.append(
            {
                "method": method,
                "parent_lpd_per_fixation": float(score.sum() / counts.sum()),
                "mean_max_global_posterior": float(np.max(result.global_responsibilities, axis=1).mean()),
                "global_cluster_sizes": "/".join(str(value) for value in cluster_sizes),
                "mean_correspondence_diagonal": float(np.diagonal(result.correspondence_matrix, axis1=1, axis2=2).mean()),
                "mean_reliability": float(result.reliability_mean.mean()) if result.reliability_mean is not None else float("nan"),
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
        )
        for index, (bound, raw, delta) in enumerate(
            zip(result.objective_history, result.raw_elbo_history, result.delta_history)
        ):
            traces.append(
                {
                    "method": method,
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
                    "global_rms_delta": float(
                        result.global_rms_delta_history[index]
                    ),
                    "source_rms_delta": float(
                        result.source_rms_delta_history[index]
                    ),
                    "correspondence_rms_delta": float(
                        result.correspondence_rms_delta_history[index]
                    ),
                    "global_p99_delta": float(
                        result.global_p99_delta_history[index]
                    ),
                    "source_p99_delta": float(
                        result.source_p99_delta_history[index]
                    ),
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
        for subject, subject_id in enumerate(subjects):
            labels.append(
                {
                    "method": method,
                    "subject_id": subject_id,
                    "global_label": int(result.global_labels[subject]),
                    "global_probability_cluster_0": float(result.global_responsibilities[subject, 0]),
                    "global_probability_cluster_1": float(result.global_responsibilities[subject, 1]),
                }
            )
        for source, source_name in enumerate(sources):
            for global_cluster in range(config.n_clusters):
                for source_cluster in range(config.n_clusters):
                    correspondence.append(
                        {
                            "method": method,
                            "source": source_name,
                            "global_cluster": global_cluster,
                            "source_cluster": source_cluster,
                            "posterior_mean": float(result.correspondence_matrix[source, global_cluster, source_cluster]),
                        }
                    )
        print(f"completed {method}", flush=True)

    full_score, full_n = paired_by_method["Full-C"]
    dg_score, dg_n = paired_by_method["DG-AEC-ST-HHMM"]
    if not np.array_equal(full_n, dg_n):
        raise RuntimeError("matched methods must have identical held-out counts")
    paired = [
        {
            "subject_id": subject,
            "n_heldout_fixations": int(full_n[index]),
            "full_c_lpd": float(full_score[index] / full_n[index]),
            "dg_lpd": float(dg_score[index] / dg_n[index]),
            "dg_minus_full_c_lpd": float(dg_score[index] / dg_n[index] - full_score[index] / full_n[index]),
        }
        for index, subject in enumerate(subjects)
    ]
    metadata = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "n_subjects": len(subjects),
        "n_sources": len(sources),
        "n_observed_cells": int(np.isfinite(lengths).sum()),
        "n_test_cells": int(mask.sum()),
        "n_train_cells": int((np.isfinite(lengths) & ~mask).sum()),
        "n_test_fixations": int(full_n.sum()),
        "cell_fraction": args.cell_fraction,
        "mask_seed": args.mask_seed,
        "fit_seed": args.fit_seed,
    }
    _write_csv(output / "method_metrics.csv", rows)
    _write_csv(output / "participant_paired_metrics.csv", paired)
    _write_csv(output / "labels.csv", labels)
    _write_csv(output / "correspondence.csv", correspondence)
    _write_csv(output / "iteration_trace.csv", traces)
    np.savez_compressed(output / "cell_holdout_mask.npz", mask=mask)
    (output / "experiment_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "fit_configurations.json").write_text(json.dumps(configurations, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_report(output, rows, paired, metadata)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cell-fraction", type=float, default=0.20)
    parser.add_argument("--mask-seed", type=int, default=20260814)
    parser.add_argument("--fit-seed", type=int, default=20260815)
    parser.add_argument("--max-iter", type=int, default=80)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--initial-hmm-iterations", type=int, default=5)
    parser.add_argument("--source-rounds", type=int, default=3)
    parser.add_argument("--consensus-restarts", type=int, default=3)
    parser.add_argument("--local-variational-iterations", type=int, default=2)
    parser.add_argument("--verbose", action="store_true")
    return parser


if __name__ == "__main__":
    print(run(build_parser().parse_args()))
