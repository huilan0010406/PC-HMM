"""Validate and summarize completed paired M0--M3 correspondence studies."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from .analyze_main_experiment import _bootstrap_interval, _exact_sign_pvalue
from .run_nested_correspondence_ablation import (
    EXISTING_SCENARIOS,
    MODELS,
    MODEL_LABELS,
    TRUTHS,
)


CONTRASTS = (
    ("M1-M0", "M1", "M0"),
    ("M2-M1", "M2", "M1"),
    ("M3-M2", "M3", "M2"),
    ("M3-M1", "M3", "M1"),
)
MEAN_METRICS = ("global_ari", "source_ari", "test_pll", "c_mae")
ALL_METRICS = (*MEAN_METRICS, "source_sskl")


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write(rows: list[dict[str, object]], path: Path) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_rows(
    rows: list[dict[str, str]], labels: tuple[str, ...]
) -> dict[str, object]:
    if not rows:
        raise ValueError("replication CSV is empty")
    duplicates: set[tuple[str, int, str]] = set()
    seen: set[tuple[str, int, str]] = set()
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in rows:
        key = (row["scenario"], int(row["rep"]), row["model"])
        if key in seen:
            duplicates.add(key)
        seen.add(key)
        grouped.setdefault((row["scenario"], int(row["rep"])), []).append(row)
    if duplicates:
        raise ValueError(f"duplicate rows: {sorted(duplicates)[:5]}")
    expected_labels = set(labels)
    if {row["scenario"] for row in rows} != expected_labels:
        raise ValueError("scenario/truth labels do not match the registered design")
    mismatched_mode_sets = []
    checksum_failures = []
    initial_c_failures = []
    seed_failures = []
    for key, group in grouped.items():
        if {row["model"] for row in group} != set(MODELS):
            mismatched_mode_sets.append(key)
            continue
        if len({int(row["seed"]) for row in group}) != 1:
            seed_failures.append(key)
        successful = [row for row in group if row["status"] == "success"]
        if len(successful) == len(MODELS):
            for field in (
                "data_checksum",
                "parent_hmm_checksum",
                "qG_checksum",
                "q_source_checksum",
                "local_model_checksum",
                "fit_seed_checksum",
            ):
                if len({row[field] for row in successful}) != 1:
                    checksum_failures.append((*key, field))
            if len(
                {
                    row["initial_expected_C_checksum"]
                    for row in successful
                    if row["model"] in {"M1", "M2", "M3"}
                }
            ) != 1:
                initial_c_failures.append(key)
    reps_by_label = {
        label: len({int(row["rep"]) for row in rows if row["scenario"] == label})
        for label in labels
    }
    problems = {
        "mode_set_failures": mismatched_mode_sets,
        "seed_failures": seed_failures,
        "checksum_failures": checksum_failures,
        "initial_C_failures": initial_c_failures,
    }
    if any(problems.values()):
        raise ValueError("paired-design validation failed: " + repr(problems))
    return {
        "replications_by_label": reps_by_label,
        "tasks": len(grouped),
        "rows": len(rows),
        "fit_failures": sum(row["status"] != "success" for row in rows),
        "nonconverged_successes": sum(
            row["status"] == "success" and int(row["converged"]) == 0
            for row in rows
        ),
        "checksum_failures": 0,
        "initial_C_failures": 0,
    }


def _finite(group: list[dict[str, str]], field: str) -> np.ndarray:
    values = []
    for row in group:
        if row["status"] != "success" or row[field] == "":
            continue
        value = float(row[field])
        if np.isfinite(value):
            values.append(value)
    return np.asarray(values, dtype=float)


def summarize(
    rows: list[dict[str, str]], labels: tuple[str, ...]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for label in labels:
        for model in MODELS:
            group = [
                row
                for row in rows
                if row["scenario"] == label and row["model"] == model
            ]
            record: dict[str, object] = {
                "scenario": label,
                "model": model,
                "model_label": MODEL_LABELS[model],
                "correspondence_parameters": int(group[0]["correspondence_parameters"]),
                "n_total": len(group),
                "n_success": sum(row["status"] == "success" for row in group),
                "n_failed": sum(row["status"] != "success" for row in group),
                "n_converged": sum(
                    row["status"] == "success" and int(row["converged"]) == 1
                    for row in group
                ),
                "convergence_rate": float(
                    np.mean(
                        [
                            row["status"] == "success"
                            and int(row["converged"]) == 1
                            for row in group
                        ]
                    )
                ),
                "failed_replications": _json_ids(
                    row for row in group if row["status"] != "success"
                ),
                "nonconverged_replications": _json_ids(
                    row
                    for row in group
                    if row["status"] == "success" and int(row["converged"]) == 0
                ),
            }
            for metric in MEAN_METRICS:
                values = _finite(group, metric)
                record[f"{metric}_n"] = int(values.size)
                record[f"{metric}_mean"] = (
                    float(np.mean(values)) if values.size else float("nan")
                )
                record[f"{metric}_sd"] = (
                    float(np.std(values, ddof=1))
                    if values.size > 1
                    else float("nan")
                )
            sskl = _finite(group, "source_sskl")
            record["source_sskl_n"] = int(sskl.size)
            record["source_sskl_median"] = (
                float(np.median(sskl)) if sskl.size else float("nan")
            )
            record["source_sskl_q1"] = (
                float(np.quantile(sskl, 0.25)) if sskl.size else float("nan")
            )
            record["source_sskl_q3"] = (
                float(np.quantile(sskl, 0.75)) if sskl.size else float("nan")
            )
            runtime = _finite(group, "runtime_sec")
            iterations = _finite(group, "iterations")
            record["runtime_sec_mean"] = float(np.mean(runtime))
            record["runtime_sec_sd"] = (
                float(np.std(runtime, ddof=1)) if runtime.size > 1 else float("nan")
            )
            record["runtime_sec_median"] = float(np.median(runtime))
            record["iterations_mean"] = float(np.mean(iterations))
            record["iterations_sd"] = (
                float(np.std(iterations, ddof=1))
                if iterations.size > 1
                else float("nan")
            )
            output.append(record)
    return output


def _json_ids(rows) -> str:
    return json.dumps([int(row["rep"]) for row in rows], separators=(",", ":"))


def _bootstrap_statistic(
    values: np.ndarray,
    statistic,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float]:
    estimates = np.empty(samples, dtype=float)
    chunk = max(1, min(10_000, 2_000_000 // max(values.size, 1)))
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        estimates[start:stop] = statistic(values[indices], axis=1)
    low, high = np.quantile(estimates, [0.025, 0.975])
    return float(low), float(high)


def paired_contrasts(
    rows: list[dict[str, str]],
    labels: tuple[str, ...],
    bootstrap_samples: int,
    random_state: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(random_state)
    output: list[dict[str, object]] = []
    for label in labels:
        lookup = {
            (int(row["rep"]), row["model"]): row
            for row in rows
            if row["scenario"] == label
        }
        reps = sorted({key[0] for key in lookup})
        for contrast, richer, simpler in CONTRASTS:
            for metric in ALL_METRICS:
                paired = []
                for rep in reps:
                    rich = lookup[(rep, richer)]
                    simple = lookup[(rep, simpler)]
                    if rich["status"] != "success" or simple["status"] != "success":
                        continue
                    try:
                        rich_value = float(rich[metric])
                        simple_value = float(simple[metric])
                    except (TypeError, ValueError):
                        continue
                    if not np.isfinite(rich_value) or not np.isfinite(simple_value):
                        continue
                    if metric in {"c_mae", "source_sskl"}:
                        paired.append(simple_value - rich_value)
                    else:
                        paired.append(rich_value - simple_value)
                benefit = np.asarray(paired, dtype=float)
                if not benefit.size:
                    continue
                wins = int(np.sum(benefit > 1e-12))
                losses = int(np.sum(benefit < -1e-12))
                ties = int(benefit.size - wins - losses)
                if metric == "source_sskl":
                    low, high = _bootstrap_statistic(
                        benefit, np.median, rng, bootstrap_samples
                    )
                    rich_values = np.asarray(
                        [
                            float(lookup[(rep, richer)][metric])
                            for rep in reps
                            if lookup[(rep, richer)]["status"] == "success"
                            and lookup[(rep, simpler)]["status"] == "success"
                            and lookup[(rep, richer)][metric] != ""
                            and lookup[(rep, simpler)][metric] != ""
                            and np.isfinite(float(lookup[(rep, richer)][metric]))
                            and np.isfinite(float(lookup[(rep, simpler)][metric]))
                        ]
                    )
                    simple_values = np.asarray(
                        [
                            float(lookup[(rep, simpler)][metric])
                            for rep in reps
                            if lookup[(rep, richer)]["status"] == "success"
                            and lookup[(rep, simpler)]["status"] == "success"
                            and lookup[(rep, richer)][metric] != ""
                            and lookup[(rep, simpler)][metric] != ""
                            and np.isfinite(float(lookup[(rep, richer)][metric]))
                            and np.isfinite(float(lookup[(rep, simpler)][metric]))
                        ]
                    )
                    ratio = rich_values / np.maximum(simple_values, 1e-12)
                    log_low, log_high = _bootstrap_statistic(
                        np.log(np.maximum(ratio, 1e-12)),
                        np.median,
                        rng,
                        bootstrap_samples,
                    )
                    estimate = float(np.median(benefit))
                    ratio_estimate = float(np.median(ratio))
                    ratio_low = math.exp(log_low)
                    ratio_high = math.exp(log_high)
                    statistic = "paired_median_benefit"
                else:
                    low, high = _bootstrap_interval(
                        benefit, rng, bootstrap_samples
                    )
                    estimate = float(np.mean(benefit))
                    ratio_estimate = ratio_low = ratio_high = float("nan")
                    statistic = "paired_mean_benefit"
                output.append(
                    {
                        "scenario": label,
                        "contrast": contrast,
                        "richer_model": richer,
                        "simpler_model": simpler,
                        "metric": metric,
                        "benefit_orientation": (
                            "simpler_minus_richer (positive favors richer)"
                            if metric in {"c_mae", "source_sskl"}
                            else "richer_minus_simpler (positive favors richer)"
                        ),
                        "statistic": statistic,
                        "n_pairs": int(benefit.size),
                        "estimate": estimate,
                        "bootstrap_ci_low": low,
                        "bootstrap_ci_high": high,
                        "win_rate": wins / benefit.size,
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "exact_sign_pvalue": _exact_sign_pvalue(wins, losses),
                        "holm_adjusted_sign_pvalue": float("nan"),
                        "paired_median_ratio_richer_over_simpler": ratio_estimate,
                        "paired_median_ratio_ci_low": ratio_low,
                        "paired_median_ratio_ci_high": ratio_high,
                    }
                )
    for metric in ALL_METRICS:
        identities = [index for index, row in enumerate(output) if row["metric"] == metric]
        ranked = sorted(
            identities, key=lambda index: float(output[index]["exact_sign_pvalue"])
        )
        running = 0.0
        adjusted: dict[int, float] = {}
        family_size = len(ranked)
        for rank, index in enumerate(ranked):
            value = min(
                1.0,
                float(output[index]["exact_sign_pvalue"]) * (family_size - rank),
            )
            running = max(running, value)
            adjusted[index] = running
        for index in identities:
            output[index]["holm_adjusted_sign_pvalue"] = adjusted[index]
    return output


def source_metrics(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    for row in rows:
        if row["status"] != "success" or not row["source_ari_by_source"]:
            continue
        for source, value in enumerate(json.loads(row["source_ari_by_source"]), 1):
            output.append(
                {
                    "study": row["study"],
                    "scenario": row["scenario"],
                    "rep": int(row["rep"]),
                    "seed": int(row["seed"]),
                    "model": row["model"],
                    "source": source,
                    "source_ari": float(value),
                }
            )
    return output


def _mean_sd(row: dict[str, object], metric: str) -> str:
    return f"{float(row[f'{metric}_mean']):.3f} ({float(row[f'{metric}_sd']):.3f})"


def _write_tables(
    existing_summary: list[dict[str, object]],
    existing_contrasts: list[dict[str, object]],
    output_root: Path,
) -> None:
    lines = [
        "# Table X. Nested correspondence ablation",
        "",
        "ARI, held-out PLL, and C-MAE are mean (SD); source-HMM SSKL is median [Q1, Q3].",
        "",
        "| Scenario | Model | Corr. parameters | Global ARI | Source ARI | PLL | C MAE | Source SSKL |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in existing_summary:
        lines.append(
            f"| {row['scenario']} | {row['model']} {row['model_label']} | "
            f"{row['correspondence_parameters']} | {_mean_sd(row, 'global_ari')} | "
            f"{_mean_sd(row, 'source_ari')} | {_mean_sd(row, 'test_pll')} | "
            f"{_mean_sd(row, 'c_mae')} | {float(row['source_sskl_median']):.3f} "
            f"[{float(row['source_sskl_q1']):.3f}, {float(row['source_sskl_q3']):.3f}] |"
        )
    (output_root / "nested_correspondence_table.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    selected = [row for row in existing_contrasts if row["metric"] in MEAN_METRICS]
    lookup: dict[tuple[str, str], dict[str, dict[str, object]]] = {}
    for row in selected:
        lookup.setdefault((str(row["scenario"]), str(row["contrast"])), {})[
            str(row["metric"])
        ] = row
    contrast_lines = [
        "# Incremental nested-correspondence contrasts",
        "",
        "Positive values favor the richer model; C recovery is simpler C-MAE minus richer C-MAE.",
        "",
        "| Scenario | Contrast | Δ Global ARI | Δ Source ARI | Δ PLL | Δ C recovery |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for (scenario, contrast), metrics in lookup.items():
        def cell(metric: str) -> str:
            row = metrics[metric]
            return (
                f"{float(row['estimate']):+.3f} "
                f"[{float(row['bootstrap_ci_low']):+.3f}, "
                f"{float(row['bootstrap_ci_high']):+.3f}]"
            )
        contrast_lines.append(
            f"| {scenario} | {contrast} | {cell('global_ari')} | "
            f"{cell('source_ari')} | {cell('test_pll')} | {cell('c_mae')} |"
        )
    (output_root / "nested_correspondence_incremental_table.md").write_text(
        "\n".join(contrast_lines) + "\n", encoding="utf-8"
    )


def run(args: argparse.Namespace) -> list[Path]:
    root = Path(args.output_root).resolve()
    results = root / "results"
    existing_path = results / "nested_correspondence_replications.csv"
    truth_path = results / "nested_truth_replications.csv"
    existing = _read(existing_path)
    truth = _read(truth_path)
    audit = {
        "existing": validate_rows(existing, EXISTING_SCENARIOS),
        "truth": validate_rows(truth, TRUTHS),
    }
    existing_summary = summarize(existing, EXISTING_SCENARIOS)
    truth_summary = summarize(truth, TRUTHS)
    existing_contrasts = paired_contrasts(
        existing,
        EXISTING_SCENARIOS,
        args.bootstrap_samples,
        args.seed,
    )
    truth_contrasts = paired_contrasts(
        truth,
        TRUTHS,
        args.bootstrap_samples,
        args.seed + 1,
    )
    outputs = [
        results / "nested_correspondence_summary.csv",
        results / "nested_correspondence_paired_contrasts.csv",
        results / "nested_truth_summary.csv",
        results / "nested_truth_paired_contrasts.csv",
        results / "nested_correspondence_source_metrics.csv",
        root / "nested_correspondence_validation.json",
    ]
    _write(existing_summary, outputs[0])
    _write(existing_contrasts, outputs[1])
    _write(truth_summary, outputs[2])
    _write(truth_contrasts, outputs[3])
    _write(source_metrics(existing) + source_metrics(truth), outputs[4])
    outputs[5].write_text(json.dumps(audit, indent=2), encoding="utf-8")
    _write_tables(existing_summary, existing_contrasts, root)
    outputs.extend(
        [
            root / "nested_correspondence_table.md",
            root / "nested_correspondence_incremental_table.md",
        ]
    )
    return outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20260908)
    return parser


if __name__ == "__main__":
    for path in run(build_parser().parse_args()):
        print(path)
