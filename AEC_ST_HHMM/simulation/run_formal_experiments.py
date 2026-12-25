"""Run reproducible main-comparison and correspondence-ablation experiments."""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import numpy as np

from ..baselines import fit_bcc, fit_emhmm_coclustering
from ..evaluation import (
    adjusted_rand_index,
    child_predictive_log_likelihood_per_time,
    correspondence_matrix_metrics,
    hmm_sskl,
    mean_source_sskl,
    predictive_log_likelihood_per_time,
)
from ..model.inference import AECSTHHMMConfig, fit_aec_st_hhmm
from .continuous_scenarios import make_continuous_scenario
from .submission_protocol import (
    DESIGN as SUBMISSION_DESIGN,
    MAIN_BASE_SEED,
    MAIN_REPLICATIONS,
    PROTOCOL_ID,
    build_submission_config,
    protocol_snapshot,
)


SCENARIOS = (
    "high_consensus",
    "systematic_heterogeneity",
    "unequal_length_missing",
)
RAW_FIELDS = (
    "phase",
    "scenario",
    "replication",
    "seed",
    "method",
    "global_ari",
    "label_oracle_global_ari",
    "global_ari_oracle_gap",
    "mean_source_ari",
    "test_pll",
    "test_pll_short",
    "test_pll_medium",
    "test_pll_long",
    "parent_test_pll",
    "parent_test_pll_short",
    "parent_test_pll_medium",
    "parent_test_pll_long",
    "child_gain_pll",
    "child_gain_pll_short",
    "child_gain_pll_medium",
    "child_gain_pll_long",
    "source_sskl",
    "child_sskl",
    "mean_child_emission_data_weight",
    "short_child_emission_data_weight",
    "medium_child_emission_data_weight",
    "long_child_emission_data_weight",
    "correspondence_mae",
    "correspondence_rmse",
    "mean_correspondence_diagonal",
    "mean_adherence",
    "truth_mean_correspondence_diagonal",
    "mean_source_discrepancy",
    "converged",
    "iterations",
    "final_delta",
    "tail_max_delta",
    "final_global_rms_delta",
    "final_source_rms_delta",
    "final_correspondence_rms_delta",
    "final_global_p99_delta",
    "final_source_p99_delta",
    "final_correspondence_p99_delta",
    "final_parent_delta",
    "final_parent_proposal_delta",
    "final_parent_proposal_rms_max",
    "final_parent_proposal_p99_max",
    "final_parent_proposal_initial_rms",
    "final_parent_proposal_transition_rms",
    "final_parent_proposal_mean_rms",
    "final_parent_proposal_covariance_rms",
    "final_parent_proposal_initial_p99",
    "final_parent_proposal_transition_p99",
    "final_parent_proposal_mean_p99",
    "final_parent_proposal_covariance_p99",
    "final_relative_objective_delta",
    "final_allocation_inner_delta",
    "final_global_label_changes",
    "final_source_label_changes",
    "final_parent_step",
    "runtime_seconds",
)
SUMMARY_METRICS = (
    "global_ari",
    "label_oracle_global_ari",
    "global_ari_oracle_gap",
    "mean_source_ari",
    "test_pll",
    "test_pll_short",
    "test_pll_medium",
    "test_pll_long",
    "parent_test_pll",
    "parent_test_pll_short",
    "parent_test_pll_medium",
    "parent_test_pll_long",
    "child_gain_pll",
    "child_gain_pll_short",
    "child_gain_pll_medium",
    "child_gain_pll_long",
    "source_sskl",
    "child_sskl",
    "mean_child_emission_data_weight",
    "short_child_emission_data_weight",
    "medium_child_emission_data_weight",
    "long_child_emission_data_weight",
    "correspondence_mae",
    "correspondence_rmse",
    "runtime_seconds",
    "converged",
)


def _nan() -> float:
    return float("nan")


def _last_history(result, name: str) -> float:
    history = getattr(result, name, None)
    return float(history[-1]) if history else _nan()


def _last_block_history(result, name: str, block: str) -> float:
    histories = getattr(result, name, None)
    if not histories or block not in histories or not histories[block]:
        return _nan()
    return float(histories[block][-1])


def _label_oracle_global_ari(scenario) -> float:
    """MAP recovery of G using sampled true Z and the generating C matrices.

    This is a truth-only evaluation reference, not an input to model fitting.
    It quantifies ambiguity in recovering the sampled global labels even after
    source-label estimation and correspondence estimation have been removed.
    """

    n_subjects = int(scenario.global_labels.size)
    n_clusters = int(scenario.true_correspondence_matrices.shape[1])
    log_score = np.zeros((n_subjects, n_clusters), dtype=float)
    for subject in range(n_subjects):
        for source in np.flatnonzero(scenario.availability[:, subject]):
            source_label = int(scenario.source_labels[source, subject])
            log_score[subject] += np.log(
                np.maximum(
                    scenario.true_correspondence_matrices[
                        source, :, source_label
                    ],
                    1e-12,
                )
            )
    prediction = np.argmax(log_score, axis=1)
    return adjusted_rand_index(scenario.global_labels, prediction)


def _evaluate_fit(
    phase: str,
    method: str,
    fit: Callable,
    scenario,
    config: AECSTHHMMConfig,
    replication: int,
    seed: int,
    global_identifiable: bool = True,
    return_result: bool = False,
):
    start = time.perf_counter()
    result = fit(scenario.train_data, config)
    runtime = time.perf_counter() - start
    source_ari = []
    for source in range(scenario.availability.shape[0]):
        observed = scenario.availability[source]
        source_ari.append(
            adjusted_rand_index(
                scenario.source_labels[source, observed],
                result.source_labels[source, observed],
            )
        )
    def prediction(mask: np.ndarray | None = None) -> float:
        if mask is not None and not np.any(result.availability & mask):
            return _nan()
        if getattr(result, "candidate_child_posteriors", None) is not None:
            return child_predictive_log_likelihood_per_time(
                scenario.test_data,
                result.candidate_child_posteriors,
                result.source_responsibilities,
                result.availability,
                config.min_covar,
                cell_mask=mask,
            )
        return predictive_log_likelihood_per_time(
            scenario.test_data,
            result.source_models,
            result.source_responsibilities,
            result.availability,
            cell_mask=mask,
        )

    def parent_prediction(mask: np.ndarray | None = None) -> float:
        if mask is not None and not np.any(result.availability & mask):
            return _nan()
        return predictive_log_likelihood_per_time(
            scenario.test_data,
            result.source_models,
            result.source_responsibilities,
            result.availability,
            cell_mask=mask,
        )

    masks = {
        "": None,
        "_short": scenario.length_groups == "short",
        "_medium": scenario.length_groups == "medium",
        "_long": scenario.length_groups == "long",
    }
    child_pll = {suffix: prediction(mask) for suffix, mask in masks.items()}
    has_child_predictive = getattr(result, "candidate_child_posteriors", None) is not None
    parent_pll = (
        {suffix: parent_prediction(mask) for suffix, mask in masks.items()}
        if has_child_predictive
        else child_pll.copy()
    )
    label_oracle_ari = _label_oracle_global_ari(scenario)
    global_ari = (
        adjusted_rand_index(scenario.global_labels, result.global_labels)
        if global_identifiable
        else _nan()
    )
    try:
        source_sskl = mean_source_sskl(
            result.source_models, scenario.source_models
        )
    except ValueError as error:
        # Parameter-aligned HMM SSKL is defined only when fitted and true
        # HMMs have the same hidden-state cardinality and observation
        # dimension. The released VBHEM code prunes empty states as part of
        # its documented post-processing. Mark that parameter metric missing;
        # predictive likelihood and clustering metrics remain well-defined.
        if "equal state counts and dimensions" not in str(error):
            raise
        source_sskl = _nan()

    row: dict[str, object] = {
        "phase": phase,
        "scenario": scenario.name,
        "replication": replication,
        "seed": seed,
        "method": method,
        "global_ari": global_ari,
        "label_oracle_global_ari": label_oracle_ari,
        "global_ari_oracle_gap": (
            label_oracle_ari - global_ari
            if np.isfinite(global_ari)
            else _nan()
        ),
        "mean_source_ari": float(np.mean(source_ari)),
        "test_pll": child_pll[""],
        "test_pll_short": child_pll["_short"],
        "test_pll_medium": child_pll["_medium"],
        "test_pll_long": child_pll["_long"],
        "parent_test_pll": parent_pll[""],
        "parent_test_pll_short": parent_pll["_short"],
        "parent_test_pll_medium": parent_pll["_medium"],
        "parent_test_pll_long": parent_pll["_long"],
        "child_gain_pll": child_pll[""] - parent_pll[""],
        "child_gain_pll_short": child_pll["_short"] - parent_pll["_short"],
        "child_gain_pll_medium": child_pll["_medium"] - parent_pll["_medium"],
        "child_gain_pll_long": child_pll["_long"] - parent_pll["_long"],
        "source_sskl": source_sskl,
        "child_sskl": _nan(),
        "mean_child_emission_data_weight": _nan(),
        "short_child_emission_data_weight": _nan(),
        "medium_child_emission_data_weight": _nan(),
        "long_child_emission_data_weight": _nan(),
        "correspondence_mae": _nan(),
        "correspondence_rmse": _nan(),
        "mean_correspondence_diagonal": _nan(),
        "mean_adherence": _nan(),
        "truth_mean_correspondence_diagonal": float(
            np.mean(
                np.diagonal(
                    scenario.true_correspondence_matrices, axis1=1, axis2=2
                )
            )
        ),
        "mean_source_discrepancy": float(np.mean(scenario.source_discrepancy)),
        "converged": float(result.converged),
        "iterations": int(result.n_iter),
        "final_delta": (
            float(result.delta_history[-1]) if result.delta_history else _nan()
        ),
        "tail_max_delta": (
            float(np.max(result.delta_history[-5:]))
            if result.delta_history
            else _nan()
        ),
        "final_global_rms_delta": _last_history(
            result, "global_rms_delta_history"
        ),
        "final_source_rms_delta": _last_history(
            result, "source_rms_delta_history"
        ),
        "final_correspondence_rms_delta": _last_history(
            result, "correspondence_rms_delta_history"
        ),
        "final_global_p99_delta": _last_history(
            result, "global_p99_delta_history"
        ),
        "final_source_p99_delta": _last_history(
            result, "source_p99_delta_history"
        ),
        "final_correspondence_p99_delta": _last_history(
            result, "correspondence_p99_delta_history"
        ),
        "final_parent_delta": _last_history(result, "parent_delta_history"),
        "final_parent_proposal_delta": _last_history(
            result, "parent_proposal_delta_history"
        ),
        "final_parent_proposal_rms_max": max(
            (
                _last_block_history(
                    result, "parent_proposal_block_rms_history", block
                )
                for block in ("initial", "transition", "mean", "covariance")
            ),
            default=_nan(),
        ),
        "final_parent_proposal_p99_max": max(
            (
                _last_block_history(
                    result, "parent_proposal_block_p99_history", block
                )
                for block in ("initial", "transition", "mean", "covariance")
            ),
            default=_nan(),
        ),
        **{
            f"final_parent_proposal_{block}_rms": _last_block_history(
                result, "parent_proposal_block_rms_history", block
            )
            for block in ("initial", "transition", "mean", "covariance")
        },
        **{
            f"final_parent_proposal_{block}_p99": _last_block_history(
                result, "parent_proposal_block_p99_history", block
            )
            for block in ("initial", "transition", "mean", "covariance")
        },
        "final_relative_objective_delta": _last_history(
            result, "relative_objective_delta_history"
        ),
        "final_allocation_inner_delta": _last_history(
            result, "allocation_inner_delta_history"
        ),
        "final_global_label_changes": _last_history(
            result, "global_label_changes_history"
        ),
        "final_source_label_changes": _last_history(
            result, "source_label_changes_history"
        ),
        "final_parent_step": _last_history(result, "parent_step_history"),
        "runtime_seconds": runtime,
    }
    if (
        global_identifiable
        and getattr(result, "correspondence_matrix", None) is not None
    ):
        row["mean_correspondence_diagonal"] = float(
            np.mean(
                np.diagonal(result.correspondence_matrix, axis1=1, axis2=2)
            )
        )
        row.update(
            correspondence_matrix_metrics(
                result.correspondence_matrix,
                scenario.true_correspondence_matrices,
                scenario.global_labels,
                result.global_labels,
                scenario.source_labels,
                result.source_labels,
                result.availability,
            )
        )
    if getattr(result, "child_models", None) is not None:
        child_errors = []
        for source, subject in zip(*np.where(result.availability)):
            child_errors.append(
                hmm_sskl(
                    result.child_models[source][subject],
                    scenario.child_models[source][subject],
                )
            )
        row["child_sskl"] = float(np.mean(child_errors))
    if getattr(result, "child_emission_data_weight", None) is not None:
        finite_count = np.sum(
            np.isfinite(result.child_emission_data_weight), axis=2
        )
        cell_weight = np.divide(
            np.nansum(result.child_emission_data_weight, axis=2),
            finite_count,
            out=np.full(result.availability.shape, np.nan),
            where=finite_count > 0,
        )
        row["mean_child_emission_data_weight"] = float(
            np.nanmean(cell_weight[result.availability])
        )
        for group in ("short", "medium", "long"):
            mask = result.availability & (scenario.length_groups == group)
            row[f"{group}_child_emission_data_weight"] = (
                float(np.nanmean(cell_weight[mask])) if np.any(mask) else _nan()
            )
    if hasattr(result, "adherence"):
        row["mean_adherence"] = float(np.mean(result.adherence))
    return (row, result) if return_result else row


def _write_raw(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _finite(values: list[object]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    return array[np.isfinite(array)]


def _aggregate(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["scenario"]), str(row["method"])), []).append(row)
    summary: list[dict[str, object]] = []
    for (scenario, method), group in groups.items():
        output: dict[str, object] = {
            "scenario": scenario,
            "method": method,
            "n": len(group),
        }
        for metric in SUMMARY_METRICS:
            values = _finite([row[metric] for row in group])
            output[f"{metric}_mean"] = float(np.mean(values)) if values.size else _nan()
            output[f"{metric}_sd"] = (
                float(np.std(values, ddof=1)) if values.size > 1 else _nan()
            )
        summary.append(output)
    scenario_order = {name: index for index, name in enumerate(SCENARIOS)}
    return sorted(summary, key=lambda row: (scenario_order[str(row["scenario"])], str(row["method"])))


def _write_summary_csv(summary: list[dict[str, object]], path: Path) -> None:
    fieldnames = list(summary[0])
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)


def _formatted(mean: object, sd: object) -> str:
    mean_value = float(mean)
    sd_value = float(sd)
    if not np.isfinite(mean_value):
        return "N/A"
    if not np.isfinite(sd_value):
        return f"{mean_value:.3f}"
    return f"{mean_value:.3f} ({sd_value:.3f})"


def _write_markdown(summary: list[dict[str, object]], phase: str, path: Path) -> None:
    lines = [
        f"# {phase.capitalize()} experiment results",
        "",
        "Values are mean (SD) across independent replications. Test PLL is normalized only for evaluation.",
        "",
        "The label oracle uses the sampled true source labels and generating C matrices only for evaluation; its gap separates label/correspondence estimation loss from ambiguity in G given Z.",
        "",
        "| Scenario | Method | N | Global ARI ↑ | Label-oracle Global ARI ↑ | Oracle gap ↓ | Mean Source ARI ↑ | Test PLL ↑ | Source HMM SSKL ↓ | C MAE ↓ | C RMSE ↓ | Convergence rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {scenario} | {method} | {n} | {global_ari} | {oracle_ari} | {oracle_gap} | {source_ari} | "
            "{test_pll} | {sskl} | {correspondence_mae} | {correspondence_rmse} | {convergence} |".format(
                scenario=row["scenario"],
                method=row["method"],
                n=row["n"],
                global_ari=_formatted(row["global_ari_mean"], row["global_ari_sd"]),
                oracle_ari=_formatted(
                    row["label_oracle_global_ari_mean"],
                    row["label_oracle_global_ari_sd"],
                ),
                oracle_gap=_formatted(
                    row["global_ari_oracle_gap_mean"],
                    row["global_ari_oracle_gap_sd"],
                ),
                source_ari=_formatted(
                    row["mean_source_ari_mean"], row["mean_source_ari_sd"]
                ),
                test_pll=_formatted(row["test_pll_mean"], row["test_pll_sd"]),
                sskl=_formatted(row["source_sskl_mean"], row["source_sskl_sd"]),
                correspondence_mae=_formatted(
                    row["correspondence_mae_mean"], row["correspondence_mae_sd"]
                ),
                correspondence_rmse=_formatted(
                    row["correspondence_rmse_mean"], row["correspondence_rmse_sd"]
                ),
                convergence=_formatted(row["converged_mean"], row["converged_sd"]),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_individualization_markdown(
    summary: list[dict[str, object]], phase: str, path: Path
) -> None:
    lines = [
        f"# {phase.capitalize()} length-adaptive individualization",
        "",
        "PLL is held-out log likelihood per time point. Data weights are posterior N/(kappa+N) emission information fractions.",
        "",
        "| Scenario | Method | Child PLL short | Child PLL medium | Child PLL long | Gain short | Gain medium | Gain long | Child SSKL | Weight short | Weight medium | Weight long |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            "| {scenario} | {method} | {short_pll} | {medium_pll} | {long_pll} | "
            "{short_gain} | {medium_gain} | {long_gain} | {child_sskl} | "
            "{short_weight} | {medium_weight} | {long_weight} |".format(
                scenario=row["scenario"],
                method=row["method"],
                short_pll=_formatted(row["test_pll_short_mean"], row["test_pll_short_sd"]),
                medium_pll=_formatted(row["test_pll_medium_mean"], row["test_pll_medium_sd"]),
                long_pll=_formatted(row["test_pll_long_mean"], row["test_pll_long_sd"]),
                short_gain=_formatted(
                    row["child_gain_pll_short_mean"], row["child_gain_pll_short_sd"]
                ),
                medium_gain=_formatted(
                    row["child_gain_pll_medium_mean"], row["child_gain_pll_medium_sd"]
                ),
                long_gain=_formatted(
                    row["child_gain_pll_long_mean"], row["child_gain_pll_long_sd"]
                ),
                child_sskl=_formatted(row["child_sskl_mean"], row["child_sskl_sd"]),
                short_weight=_formatted(
                    row["short_child_emission_data_weight_mean"],
                    row["short_child_emission_data_weight_sd"],
                ),
                medium_weight=_formatted(
                    row["medium_child_emission_data_weight_mean"],
                    row["medium_child_emission_data_weight_sd"],
                ),
                long_weight=_formatted(
                    row["long_child_emission_data_weight_mean"],
                    row["long_child_emission_data_weight_sd"],
                ),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_replication_task(task: tuple[object, ...]) -> list[dict[str, object]]:
    (
        phase,
        scenario_name,
        replication,
        seed,
        n_subjects,
        n_sources,
        n_clusters,
        n_states,
        dimension,
        config,
        reused_fullc_row,
        reused_main_comparator_rows,
    ) = task
    scenario = make_continuous_scenario(
        str(scenario_name),
        n_subjects=int(n_subjects),
        n_sources=int(n_sources),
        n_clusters=int(n_clusters),
        n_states=int(n_states),
        dimension=int(dimension),
        random_state=int(seed),
    )
    common_config = replace(config, random_state=int(seed))
    if phase == "main":
        methods = [("Full-C AEC-ST-HHMM", fit_aec_st_hhmm, common_config, True)]
        if reused_main_comparator_rows is None:
            methods.extend(
                [
                    ("BCC-HMM", fit_bcc, common_config, True),
                    (
                        "EMHMM with co-clustering",
                        fit_emhmm_coclustering,
                        common_config,
                        True,
                    ),
                ]
            )
    else:
        methods = [
            (
                "Identity correspondence",
                fit_aec_st_hhmm,
                replace(common_config, transfer_mode="full"),
                True,
            ),
            (
                "Independent sources",
                fit_aec_st_hhmm,
                replace(common_config, transfer_mode="none"),
                False,
            ),
        ]
        if reused_fullc_row is None:
            methods.insert(
                0,
                ("Learned correspondence", fit_aec_st_hhmm, common_config, True),
            )
    evaluated = [
        _evaluate_fit(
            str(phase),
            method,
            fit,
            scenario,
            method_config,
            int(replication),
            int(seed),
            global_identifiable,
        )
        for method, fit, method_config, global_identifiable in methods
    ]
    if reused_fullc_row is not None:
        reused = dict(reused_fullc_row)
        reused["phase"] = "ablation"
        reused["method"] = "Learned correspondence"
        evaluated.insert(0, reused)
    if reused_main_comparator_rows is not None:
        evaluated.extend(dict(row) for row in reused_main_comparator_rows)
    return evaluated


def _sort_rows(rows: list[dict[str, object]], phase: str) -> None:
    scenario_order = {name: index for index, name in enumerate(SCENARIOS)}
    method_names = (
        (
            "Full-C AEC-ST-HHMM",
            "BCC-HMM",
            "EMHMM with co-clustering",
        )
        if phase == "main"
        else (
            "Learned correspondence",
            "Identity correspondence",
            "Independent sources",
        )
    )
    method_order = {name: index for index, name in enumerate(method_names)}
    rows.sort(
        key=lambda row: (
            scenario_order[str(row["scenario"])],
            int(row["replication"]),
            method_order[str(row["method"])],
        )
    )


def _method_names(phase: str) -> tuple[str, ...]:
    if phase == "main":
        return (
            "Full-C AEC-ST-HHMM",
            "BCC-HMM",
            "EMHMM with co-clustering",
        )
    return (
        "Learned correspondence",
        "Identity correspondence",
        "Independent sources",
    )


def _load_resume_rows(
    path: Path, phase: str
) -> tuple[list[dict[str, object]], set[tuple[str, int]]]:
    if not path.exists():
        return [], set()
    with path.open(newline="", encoding="utf-8") as stream:
        rows: list[dict[str, object]] = list(csv.DictReader(stream))
    expected_methods = set(_method_names(phase))
    grouped: dict[tuple[str, int], set[str]] = {}
    seen_rows: set[tuple[str, int, str]] = set()
    for row in rows:
        if row.get("phase") != phase:
            raise ValueError(f"resume file contains phase={row.get('phase')!r}")
        scenario = str(row["scenario"])
        replication = int(row["replication"])
        method = str(row["method"])
        key = (scenario, replication, method)
        if key in seen_rows:
            raise ValueError(f"duplicate resume row: {key}")
        seen_rows.add(key)
        grouped.setdefault((scenario, replication), set()).add(method)
    incomplete = {
        key: methods for key, methods in grouped.items() if methods != expected_methods
    }
    if incomplete:
        raise ValueError(
            "resume file contains incomplete or unexpected method sets: "
            f"{incomplete}"
        )
    return rows, set(grouped)


def _load_reusable_fullc_rows(
    path: Path,
    expected_replications: int,
    expected_base_seed: int,
) -> dict[tuple[str, int], dict[str, object]]:
    """Load a complete matched-seed Full-C main run for ablation reuse."""

    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = {
        (str(row["scenario"]), int(row["replication"])): row
        for row in rows
        if row.get("phase") == "main"
        and row.get("method") == "Full-C AEC-ST-HHMM"
    }
    expected = {
        (scenario, replication)
        for scenario in SCENARIOS
        for replication in range(1, expected_replications + 1)
    }
    if set(selected) != expected:
        missing = sorted(expected - set(selected))[:5]
        extra = sorted(set(selected) - expected)[:5]
        raise ValueError(
            "reusable main Full-C rows are incomplete or unexpected: "
            f"missing={missing}, extra={extra}"
        )
    for scenario_index, scenario in enumerate(SCENARIOS):
        for replication in range(1, expected_replications + 1):
            expected_seed = expected_base_seed + 10000 * scenario_index + replication
            actual_seed = int(selected[(scenario, replication)]["seed"])
            if actual_seed != expected_seed:
                raise ValueError(
                    f"reusable Full-C seed mismatch for {scenario} replication "
                    f"{replication}: expected {expected_seed}, got {actual_seed}"
                )
    return selected


def _load_reusable_main_comparator_rows(
    path: Path,
    expected_replications: int,
    expected_base_seed: int,
) -> dict[tuple[str, int], list[dict[str, object]]]:
    """Load unchanged BCC/EMHMM rows so only APC-HMM needs refitting."""

    comparator_names = {"BCC-HMM", "EMHMM with co-clustering"}
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in rows:
        if row.get("phase") != "main" or row.get("method") not in comparator_names:
            continue
        scenario = str(row["scenario"])
        replication = int(row["replication"])
        # A larger frozen run is a valid reuse source for an earlier prefix.
        # Ignore rows outside the requested matched-seed experiment rather
        # than forcing a mechanically truncated copy of the raw CSV.
        if scenario not in SCENARIOS or not (1 <= replication <= expected_replications):
            continue
        key = (scenario, replication)
        selected.setdefault(key, []).append(row)
    expected = {
        (scenario, replication)
        for scenario in SCENARIOS
        for replication in range(1, expected_replications + 1)
    }
    if set(selected) != expected:
        raise ValueError("reusable main comparator rows are incomplete")
    for scenario_index, scenario in enumerate(SCENARIOS):
        for replication in range(1, expected_replications + 1):
            key = (scenario, replication)
            methods = {str(row["method"]) for row in selected[key]}
            if methods != comparator_names or len(selected[key]) != 2:
                raise ValueError(f"{key}: reusable comparator method set is invalid")
            expected_seed = expected_base_seed + 10000 * scenario_index + replication
            if any(int(row["seed"]) != expected_seed for row in selected[key]):
                raise ValueError(f"{key}: reusable comparator seed mismatch")
    return selected


def run(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    if args.jobs < 1:
        raise ValueError("jobs must be positive")
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.protocol == PROTOCOL_ID:
        expected_design = {
            "subjects": args.subjects,
            "sources": args.sources,
            "clusters": args.clusters,
            "states": args.states,
            "dimension": args.dimension,
        }
        frozen_design = {
            key: int(SUBMISSION_DESIGN[key]) for key in expected_design
        }
        if expected_design != frozen_design:
            raise ValueError(
                f"{PROTOCOL_ID} requires design={frozen_design}, "
                f"got {expected_design}"
            )
        if not args.pilot and args.replications != MAIN_REPLICATIONS:
            raise ValueError(
                f"{PROTOCOL_ID} formal runs require "
                f"replications={MAIN_REPLICATIONS}"
            )
        if args.seed != MAIN_BASE_SEED:
            raise ValueError(
                f"{PROTOCOL_ID} requires base seed {MAIN_BASE_SEED}"
            )
        config = build_submission_config(
            args.seed,
            n_clusters=args.clusters,
            n_states=args.states,
        )
    else:
        config = AECSTHHMMConfig(
            n_clusters=args.clusters,
            n_states=args.states,
            max_iter=args.max_iter,
            min_iter=min(args.min_iter, args.max_iter),
            tolerance=args.tolerance,
            min_covar=args.min_covar,
            initial_hmm_iterations=args.initial_hmm_iterations,
            hmm_iterations_per_step=args.hmm_iterations_per_step,
            allocation_inner_iterations=20,
            allocation_inner_tolerance=1e-4,
            parent_update_learning_rate=args.parent_update_learning_rate,
            parent_update_min_learning_rate=args.parent_update_min_learning_rate,
            parent_update_adaptive=args.parent_update_mode == "adaptive",
            parent_update_growth=args.parent_update_growth,
            convergence_rule="blockwise",
            convergence_rms_tolerance=2e-3,
            convergence_p99_tolerance=1e-2,
            parent_tolerance=5e-3,
            parent_proposal_tolerance=args.parent_proposal_tolerance,
            parent_proposal_rms_tolerance=args.parent_proposal_rms_tolerance,
            parent_proposal_p99_tolerance=args.parent_proposal_p99_tolerance,
            objective_tolerance=5e-5,
            require_hard_label_stability=True,
            convergence_patience=5,
            source_initialization_length_power=1.0,
            cluster_alignment_method="prototype",
            correspondence_structure="full",
            correspondence_prior_strength=4.0,
            correspondence_prior_diagonal=0.75,
            consensus_anchor_strength=4.0,
            use_anchor_warm_start_only=False,
            consensus_anchor_decay_iterations=40,
            random_state=args.seed,
        )
    reusable_fullc: dict[tuple[str, int], dict[str, object]] = {}
    if args.reuse_fullc_from_main:
        if args.phase != "ablation":
            raise ValueError("--reuse-fullc-from-main is valid only for ablation")
        reusable_fullc = _load_reusable_fullc_rows(
            Path(args.reuse_fullc_from_main).resolve(),
            args.replications,
            args.seed,
        )
    reusable_main_comparators: dict[
        tuple[str, int], list[dict[str, object]]
    ] = {}
    if args.reuse_main_comparators_from:
        if args.phase != "main":
            raise ValueError(
                "--reuse-main-comparators-from is valid only for the main phase"
            )
        reusable_main_comparators = _load_reusable_main_comparator_rows(
            Path(args.reuse_main_comparators_from).resolve(),
            args.replications,
            args.seed,
        )
    manifest = {
        "model_version": "APC-HMM (Full-C correspondence)",
        "protocol_id": args.protocol,
        "protocol_snapshot": (
            protocol_snapshot(args.seed) if args.protocol == PROTOCOL_ID else None
        ),
        "phase": args.phase,
        "replications": args.replications,
        "subjects": args.subjects,
        "sources": args.sources,
        "clusters": args.clusters,
        "states": args.states,
        "dimension": args.dimension,
        "base_seed": args.seed,
        "execution_jobs": args.jobs,
        "resume_enabled": bool(args.resume),
        "reused_fullc_from_main": (
            str(Path(args.reuse_fullc_from_main).resolve())
            if args.reuse_fullc_from_main
            else None
        ),
        "reused_main_comparators_from": (
            str(Path(args.reuse_main_comparators_from).resolve())
            if args.reuse_main_comparators_from
            else None
        ),
        "scenarios": SCENARIOS,
        "model_config": asdict(config),
        "emhmm_coclustering_adaptation": {
            "two_stage": True,
            "individual_hmms_fixed_during_coclustering": True,
            "hem_expectation": "3 virtual sequences of length 25 per observed cell",
            "shared_subject_allocation": True,
            "missing_cells": "omitted",
        },
        "status": "pilot" if args.pilot else "formal",
    }
    (output_dir / f"{args.phase}_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    tasks: list[tuple[object, ...]] = []
    for scenario_index, scenario_name in enumerate(SCENARIOS):
        for replication in range(1, args.replications + 1):
            seed = args.seed + 10000 * scenario_index + replication
            tasks.append(
                (
                    args.phase,
                    scenario_name,
                    replication,
                    seed,
                    args.subjects,
                    args.sources,
                    args.clusters,
                    args.states,
                    args.dimension,
                    config,
                    reusable_fullc.get((scenario_name, replication)),
                    reusable_main_comparators.get((scenario_name, replication)),
                )
            )

    raw_output_path = output_dir / f"{args.phase}_raw.csv"
    rows: list[dict[str, object]] = []
    completed_tasks: set[tuple[str, int]] = set()
    if args.resume:
        rows, completed_tasks = _load_resume_rows(raw_output_path, args.phase)
        tasks = [
            task
            for task in tasks
            if (str(task[1]), int(task[2])) not in completed_tasks
        ]
        print(
            f"[{args.phase}] resume loaded {len(completed_tasks)} completed "
            f"replications; {len(tasks)} remain",
            flush=True,
        )
    if args.jobs == 1:
        for task in tasks:
            print(
                f"[{args.phase}] scenario={task[1]} rep={task[2]}/{args.replications}",
                flush=True,
            )
            rows.extend(_run_replication_task(task))
            _sort_rows(rows, args.phase)
            _write_raw(rows, raw_output_path)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            pending = {executor.submit(_run_replication_task, task): task for task in tasks}
            for future in as_completed(pending):
                task = pending[future]
                rows.extend(future.result())
                _sort_rows(rows, args.phase)
                _write_raw(rows, raw_output_path)
                print(
                    f"[{args.phase}] completed scenario={task[1]} "
                    f"rep={task[2]}/{args.replications}",
                    flush=True,
                )

    summary = _aggregate(rows)
    raw_path = output_dir / f"{args.phase}_raw.csv"
    summary_path = output_dir / f"{args.phase}_summary.csv"
    markdown_path = output_dir / f"{args.phase}_table.md"
    _write_summary_csv(summary, summary_path)
    _write_markdown(summary, args.phase, markdown_path)
    _write_individualization_markdown(
        summary,
        args.phase,
        output_dir / f"{args.phase}_individualization_table.md",
    )
    return raw_path, summary_path, markdown_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("main", "ablation"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replications", type=int, default=5)
    parser.add_argument("--subjects", type=int, default=24)
    parser.add_argument("--sources", type=int, default=4)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--states", type=int, default=2)
    parser.add_argument("--dimension", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--min-iter", type=int, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--min-covar", type=float, default=1e-4)
    parser.add_argument(
        "--parent-proposal-tolerance",
        type=float,
        default=None,
        help=(
            "optional stopping threshold for the undamped parent proposal; "
            "omit during the diagnostic pilot to record its empirical scale"
        ),
    )
    parser.add_argument(
        "--parent-proposal-rms-tolerance",
        type=float,
        default=None,
        help="optional scale-aware RMS stopping threshold for every parent block",
    )
    parser.add_argument(
        "--parent-proposal-p99-tolerance",
        type=float,
        default=None,
        help="optional scale-aware p99 stopping threshold for every parent block",
    )
    parser.add_argument(
        "--parent-update-growth",
        type=float,
        default=1.05,
        help="multiplicative parent-step recovery factor after stable iterations",
    )
    parser.add_argument(
        "--parent-update-mode",
        choices=("adaptive", "fixed"),
        default="adaptive",
        help="use the historical adaptive damping or a fixed parent step",
    )
    parser.add_argument(
        "--parent-update-learning-rate", type=float, default=0.5
    )
    parser.add_argument(
        "--parent-update-min-learning-rate", type=float, default=0.015625
    )
    parser.add_argument("--initial-hmm-iterations", type=int, default=10)
    parser.add_argument("--hmm-iterations-per-step", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume from complete scenario/replication rows in the output CSV",
    )
    parser.add_argument(
        "--reuse-fullc-from-main",
        help=(
            "for ablation, reuse matched Full-C rows from a complete main_raw.csv "
            "and fit only identity/no-transfer variants"
        ),
    )
    parser.add_argument(
        "--reuse-main-comparators-from",
        help=(
            "for a main-phase APC inference rerun, reuse matched BCC/EMHMM "
            "rows from a complete main_raw.csv"
        ),
    )
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--protocol",
        choices=(PROTOCOL_ID,),
        help=(
            "apply the immutable submission configuration; formal runs then "
            "require its frozen design, 300 replications, and base seed"
        ),
    )
    return parser


if __name__ == "__main__":
    paths = run(build_parser().parse_args())
    print("\n".join(str(path) for path in paths))
