"""Factorial Oracle-gap decomposition for the unequal/missing scenario.

This is an evaluation-only diagnostic.  Simulation truth is never passed to
``fit_aec_st_hhmm``.  After fitting, the diagnostic crosses three binary
factors--cluster matching, transfer weights, and source-HMM parameters--and
uses Shapley values to avoid dependence on an arbitrary replacement order.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from itertools import permutations
from math import factorial
from pathlib import Path
from typing import Mapping

import numpy as np

from ..evaluation import adjusted_rand_index
from ..model.forward_backward import forward_backward
from ..model.global_update import update_exact_allocations
from ..model.hmm_update import GaussianHMM
from ..model.inference import AECSTHHMMConfig, _normalize_data, fit_aec_st_hhmm
from .continuous_scenarios import make_continuous_scenario


FactorKey = tuple[int, int, int]  # true matching, true lambda, true HMM
FACTOR_NAMES = ("matching", "transfer", "hmm")


def best_truth_mapping(
    true_labels: np.ndarray,
    fitted_labels: np.ndarray,
    n_clusters: int,
) -> tuple[int, ...]:
    """Map each fitted cluster index to a truth index for diagnostics only."""

    truth = np.asarray(true_labels, dtype=int)
    fitted = np.asarray(fitted_labels, dtype=int)
    if truth.shape != fitted.shape:
        raise ValueError("truth and fitted label arrays must have the same shape")
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    return max(
        permutations(range(n_clusters)),
        key=lambda mapping: int(
            np.sum(truth == np.asarray(mapping, dtype=int)[fitted])
        ),
    )


def shapley_gap_contributions(
    values: Mapping[FactorKey, float],
) -> dict[str, float]:
    """Shapley improvement from all-estimated ``(0,0,0)`` to all-true.

    The contributions sum exactly to ``values[(1,1,1)]-values[(0,0,0)]``.
    Negative values are possible when fixing one factor hurts in interaction
    with the remaining estimated factors.
    """

    expected = {
        (matching, transfer, hmm)
        for matching in (0, 1)
        for transfer in (0, 1)
        for hmm in (0, 1)
    }
    if set(values) != expected:
        raise ValueError("all eight factorial values are required")
    dimensions = 3
    output: dict[str, float] = {}
    for factor, name in enumerate(FACTOR_NAMES):
        contribution = 0.0
        other_factors = [index for index in range(dimensions) if index != factor]
        for mask in range(1 << len(other_factors)):
            base = [0, 0, 0]
            subset_size = 0
            for bit, index in enumerate(other_factors):
                if mask & (1 << bit):
                    base[index] = 1
                    subset_size += 1
            with_factor = base.copy()
            with_factor[factor] = 1
            coefficient = (
                factorial(subset_size)
                * factorial(dimensions - subset_size - 1)
                / factorial(dimensions)
            )
            contribution += coefficient * (
                float(values[tuple(with_factor)]) - float(values[tuple(base)])
            )
        output[name] = float(contribution)
    return output


def _source_log_likelihoods(
    data,
    model_collections: list[list[GaussianHMM]],
) -> tuple[np.ndarray, np.ndarray]:
    normalized, availability, _ = _normalize_data(data)
    sources, subjects = availability.shape
    clusters = len(model_collections[0])
    output = np.full((sources, subjects, clusters), -np.inf)
    for source in range(sources):
        for subject in np.flatnonzero(availability[source]):
            output[source, subject] = [
                sum(
                    forward_backward(trial, model).log_likelihood
                    for trial in normalized[source][subject]
                )
                for model in model_collections[source]
            ]
    return output, availability


def _models_for_factorial_cell(
    fitted_models: list[list[GaussianHMM]],
    true_models: list[list[GaussianHMM]],
    fitted_to_truth: list[tuple[int, ...]],
    *,
    true_matching: bool,
    true_hmm: bool,
) -> list[list[GaussianHMM]]:
    output: list[list[GaussianHMM]] = []
    for source, mapping in enumerate(fitted_to_truth):
        inverse = np.argsort(np.asarray(mapping, dtype=int))
        if true_hmm and true_matching:
            models = true_models[source]
        elif true_hmm:
            models = [true_models[source][truth_index] for truth_index in mapping]
        elif true_matching:
            models = [fitted_models[source][int(index)] for index in inverse]
        else:
            models = fitted_models[source]
        output.append([model.copy() for model in models])
    return output


def _global_ari_from_components(
    local_ll: np.ndarray,
    transfer_weights: np.ndarray,
    availability: np.ndarray,
    true_global_labels: np.ndarray,
    cluster_prior: np.ndarray | None = None,
    source_priors: np.ndarray | None = None,
) -> float:
    sources, _, clusters = local_ll.shape
    if cluster_prior is None:
        cluster_prior = np.full(clusters, 1.0 / clusters)
    if source_priors is None:
        source_priors = np.full((sources, clusters), 1.0 / clusters)
    q_global, _, _, _ = update_exact_allocations(
        local_ll,
        cluster_prior,
        source_priors,
        np.where(availability, transfer_weights, 0.5),
        availability,
        clip=1e-6,
    )
    return adjusted_rand_index(true_global_labels, np.argmax(q_global, axis=1))


def _safe_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if first.size < 2 or np.std(first) <= 1e-12 or np.std(second) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def decompose_replication(
    replication: int,
    seed: int,
    config: AECSTHHMMConfig,
    *,
    n_subjects: int,
    n_sources: int,
) -> dict[str, float | int]:
    scenario = make_continuous_scenario(
        "unequal_length_missing",
        n_subjects=n_subjects,
        n_sources=n_sources,
        n_clusters=config.n_clusters,
        n_states=config.n_states,
        dimension=2,
        random_state=seed,
    )
    fit = fit_aec_st_hhmm(scenario.train_data, config)
    fitted_to_truth: list[tuple[int, ...]] = []
    for source in range(n_sources):
        observed = scenario.availability[source]
        fitted_to_truth.append(
            best_truth_mapping(
                scenario.source_labels[source, observed],
                fit.source_labels[source, observed],
                config.n_clusters,
            )
        )

    likelihoods: dict[tuple[int, int], np.ndarray] = {}
    for true_matching in (0, 1):
        for true_hmm in (0, 1):
            models = _models_for_factorial_cell(
                fit.source_models,
                scenario.source_models,
                fitted_to_truth,
                true_matching=bool(true_matching),
                true_hmm=bool(true_hmm),
            )
            likelihoods[true_matching, true_hmm], availability = (
                _source_log_likelihoods(scenario.train_data, models)
            )

    values: dict[FactorKey, float] = {}
    for true_matching in (0, 1):
        for true_transfer in (0, 1):
            for true_hmm in (0, 1):
                weights = (
                    scenario.true_transfer_weights
                    if true_transfer
                    else fit.transfer_weights
                )
                values[true_matching, true_transfer, true_hmm] = (
                    _global_ari_from_components(
                        likelihoods[true_matching, true_hmm],
                        weights,
                        availability,
                        scenario.global_labels,
                    )
                )

    contributions = shapley_gap_contributions(values)
    fitted_ari = adjusted_rand_index(scenario.global_labels, fit.global_labels)
    learned_ari = values[0, 0, 0]
    oracle_ari = values[1, 1, 1]
    learned_ll = likelihoods[0, 0]
    fit_cluster_prior_only_ari = _global_ari_from_components(
        learned_ll,
        fit.transfer_weights,
        availability,
        scenario.global_labels,
        cluster_prior=fit.cluster_prior,
    )
    fit_source_priors_only_ari = _global_ari_from_components(
        learned_ll,
        fit.transfer_weights,
        availability,
        scenario.global_labels,
        source_priors=fit.source_priors,
    )
    fit_both_priors_ari = _global_ari_from_components(
        learned_ll,
        fit.transfer_weights,
        availability,
        scenario.global_labels,
        cluster_prior=fit.cluster_prior,
        source_priors=fit.source_priors,
    )
    alignment_consistency_values = []
    for first in range(n_sources):
        for second in range(first + 1, n_sources):
            alignment_consistency_values.extend(
                int(left == right)
                for left, right in zip(
                    fitted_to_truth[first], fitted_to_truth[second]
                )
            )
    observed = availability
    return {
        "replication": replication,
        "seed": seed,
        "fitted_global_ari": fitted_ari,
        "standardized_learned_ari": learned_ari,
        "fit_cluster_prior_only_ari": fit_cluster_prior_only_ari,
        "fit_source_priors_only_ari": fit_source_priors_only_ari,
        "fit_both_priors_ari": fit_both_priors_ari,
        "true_matching_only_ari": values[1, 0, 0],
        "true_transfer_only_ari": values[0, 1, 0],
        "true_hmm_only_ari": values[0, 0, 1],
        "true_matching_transfer_ari": values[1, 1, 0],
        "true_matching_hmm_ari": values[1, 0, 1],
        "true_transfer_hmm_ari": values[0, 1, 1],
        "oracle_global_ari": oracle_ari,
        "observed_oracle_gap": oracle_ari - fitted_ari,
        "standardized_oracle_gap": oracle_ari - learned_ari,
        "matching_contribution": contributions["matching"],
        "transfer_contribution": contributions["transfer"],
        "hmm_contribution": contributions["hmm"],
        "other_residual": learned_ari - fitted_ari,
        "alignment_consistency": float(np.mean(alignment_consistency_values)),
        "lambda_pearson": _safe_correlation(
            scenario.true_transfer_weights[observed],
            fit.transfer_weights[observed],
        ),
        "lambda_mae": float(
            np.mean(
                np.abs(
                    scenario.true_transfer_weights[observed]
                    - fit.transfer_weights[observed]
                )
            )
        ),
        "lambda_rmse": float(
            np.sqrt(
                np.mean(
                    (
                        scenario.true_transfer_weights[observed]
                        - fit.transfer_weights[observed]
                    )
                    ** 2
                )
            )
        ),
        "source_mean_lambda_pearson": _safe_correlation(
            np.asarray(
                [
                    np.mean(scenario.true_transfer_weights[source, observed[source]])
                    for source in range(n_sources)
                ]
            ),
            np.asarray(
                [
                    np.mean(fit.transfer_weights[source, observed[source]])
                    for source in range(n_sources)
                ]
            ),
        ),
        "subject_mean_lambda_pearson": _safe_correlation(
            np.asarray(
                [
                    np.mean(scenario.true_transfer_weights[observed[:, subject], subject])
                    for subject in range(n_subjects)
                ]
            ),
            np.asarray(
                [
                    np.mean(fit.transfer_weights[observed[:, subject], subject])
                    for subject in range(n_subjects)
                ]
            ),
        ),
        "mean_true_lambda": float(
            np.mean(scenario.true_transfer_weights[observed])
        ),
        "mean_estimated_lambda": float(np.mean(fit.transfer_weights[observed])),
        "converged": int(fit.converged),
    }


def _write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summary(rows: list[dict[str, float | int]]) -> list[dict[str, float | str]]:
    output: list[dict[str, float | str]] = []
    for field in rows[0]:
        if field in {"replication", "seed"}:
            continue
        values = np.asarray([row[field] for row in rows], dtype=float)
        output.append(
            {
                "metric": field,
                "mean": float(np.nanmean(values)),
                "sd": float(np.nanstd(values, ddof=1)) if values.size > 1 else float("nan"),
            }
        )
    return output


def _markdown(summary: list[dict[str, float | str]], replications: int) -> str:
    values = {str(row["metric"]): row for row in summary}

    def formatted(metric: str) -> str:
        row = values[metric]
        return f"{float(row['mean']):.3f} ({float(row['sd']):.3f})"

    lines = [
        "# Unequal/missing Oracle-gap decomposition",
        "",
        f"Values are mean (SD) over {replications} independent replications.",
        "Truth information is used only after fitting for counterfactual evaluation.",
        "",
        "## Counterfactual Global ARI",
        "",
        "| Configuration | Global ARI |",
        "|---|---:|",
        f"| Fitted AEC-ST-HHMM | {formatted('fitted_global_ari')} |",
        f"| Standardized all-estimated | {formatted('standardized_learned_ari')} |",
        f"| Estimated global prior only | {formatted('fit_cluster_prior_only_ari')} |",
        f"| Estimated source priors only | {formatted('fit_source_priors_only_ari')} |",
        f"| Both estimated priors | {formatted('fit_both_priors_ari')} |",
        f"| Fix true matching only | {formatted('true_matching_only_ari')} |",
        f"| Fix true transfer only | {formatted('true_transfer_only_ari')} |",
        f"| Fix true source HMM only | {formatted('true_hmm_only_ari')} |",
        f"| Fix true matching + transfer | {formatted('true_matching_transfer_ari')} |",
        f"| Fix true matching + source HMM | {formatted('true_matching_hmm_ari')} |",
        f"| Fix true transfer + source HMM | {formatted('true_transfer_hmm_ari')} |",
        f"| All three true (Oracle) | {formatted('oracle_global_ari')} |",
        "",
        "## Order-invariant Shapley decomposition",
        "",
        "Positive contribution means that replacing the estimated component by truth closes the ARI gap.",
        "",
        "| Component | ARI-gap contribution |",
        "|---|---:|",
        f"| Cluster matching | {formatted('matching_contribution')} |",
        f"| Transfer estimation | {formatted('transfer_contribution')} |",
        f"| Source-HMM estimation | {formatted('hmm_contribution')} |",
        f"| Other residual | {formatted('other_residual')} |",
        f"| Observed Oracle gap | {formatted('observed_oracle_gap')} |",
        "",
        "The three Shapley components sum to the standardized gap; adding the other residual gives the observed gap.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replications", type=int, default=5)
    parser.add_argument("--subjects", type=int, default=24)
    parser.add_argument("--sources", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--initial-hmm-iterations", type=int, default=3)
    parser.add_argument("--transfer-source-precision", type=float, default=1.0)
    parser.add_argument("--transfer-subject-precision", type=float, default=4.0)
    parser.add_argument("--transfer-discrepancy-precision", type=float, default=0.25)
    parser.add_argument("--cluster-concentration", type=float, default=1.0)
    parser.add_argument("--source-concentration", type=float, default=1.0)
    parser.add_argument("--base-seed", type=int, default=20260803)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    base_config = AECSTHHMMConfig(
        n_clusters=3,
        n_states=2,
        max_iter=args.max_iter,
        min_iter=4,
        tolerance=1e-3,
        initial_hmm_iterations=args.initial_hmm_iterations,
        transfer_source_precision=args.transfer_source_precision,
        transfer_subject_precision=args.transfer_subject_precision,
        transfer_discrepancy_precision=args.transfer_discrepancy_precision,
        cluster_concentration=args.cluster_concentration,
        source_concentration=args.source_concentration,
        random_state=args.base_seed,
    )
    rows = []
    for replication in range(1, args.replications + 1):
        seed = args.base_seed + 20_000 + replication
        print(
            f"oracle-gap scenario=unequal_length_missing "
            f"replication={replication}/{args.replications}",
            flush=True,
        )
        config = AECSTHHMMConfig(**{**asdict(base_config), "random_state": seed})
        rows.append(
            decompose_replication(
                replication,
                seed,
                config,
                n_subjects=args.subjects,
                n_sources=args.sources,
            )
        )
    summary = _summary(rows)
    _write_csv(rows, output_dir / "oracle_gap_raw.csv")
    _write_csv(summary, output_dir / "oracle_gap_summary.csv")
    (output_dir / "oracle_gap_table.md").write_text(
        _markdown(summary, args.replications), encoding="utf-8"
    )
    (output_dir / "oracle_gap_manifest.json").write_text(
        json.dumps(
            {
                "scenario": "unequal_length_missing",
                "replications": args.replications,
                "subjects": args.subjects,
                "sources": args.sources,
                "model_config": asdict(base_config),
                "factor_order": list(FACTOR_NAMES),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
