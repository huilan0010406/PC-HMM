"""Run the pre-specified paired M0--M3 APC-HMM correspondence ablation.

Each task generates one dataset exactly once and fits all four nested models.
Failures and non-convergence are retained.  Initialization checksums are
asserted before any task is committed to the replication CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..evaluation import (
    adjusted_rand_index,
    child_predictive_log_likelihood_per_time,
    correspondence_matrix_metrics,
    mean_source_sskl,
)
from ..evaluation.correspondence_metrics import align_correspondence_to_truth
from ..model.inference import fit_aec_st_hhmm
from .continuous_scenarios import (
    make_continuous_scenario,
    matched_correspondence_truth,
)
from .submission_protocol import (
    DESIGN,
    MAIN_BASE_SEED,
    PROTOCOL_ID as BASE_PROTOCOL_ID,
    build_submission_config,
)


PROTOCOL_ID = "apc-hmm-nested-correspondence-v1-20260908"
TRUTH_BASE_SEED = 64_000_000
MODELS = ("M0", "M1", "M2", "M3")
MODEL_LABELS = {
    "M0": "Complete consensus",
    "M1": "Source adherence",
    "M2": "Cluster-specific adherence",
    "M3": "Full directional correspondence",
}
EXISTING_SCENARIOS = (
    "high_consensus",
    "systematic_heterogeneity",
    "unequal_length_missing",
)
TRUTHS = ("T0", "T1", "T2", "T3")

FIELDS = (
    "study",
    "scenario",
    "rep",
    "seed",
    "model",
    "model_label",
    "correspondence_parameters",
    "global_ari",
    "source_ari",
    "source_ari_by_source",
    "test_pll",
    "source_sskl",
    "c_mae",
    "c_rmse",
    "converged",
    "iterations",
    "runtime_sec",
    "estimated_C",
    "aligned_estimated_C",
    "true_C",
    "global_cluster_sizes",
    "source_cluster_sizes",
    "final_objective",
    "max_allocation_change",
    "parent_change",
    "inner_residual",
    "data_checksum",
    "parent_hmm_checksum",
    "qG_checksum",
    "q_source_checksum",
    "local_model_checksum",
    "initial_expected_C_checksum",
    "fit_seed_checksum",
    "status",
    "error_type",
    "error_message",
    "traceback",
)


def _nan() -> float:
    return float("nan")


def _last(values: list[float] | None) -> float:
    return float(values[-1]) if values else _nan()


def _json(value: object) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(value, separators=(",", ":"), allow_nan=True)


def _cluster_sizes(labels: np.ndarray, n_clusters: int) -> list[int]:
    return np.bincount(np.asarray(labels, dtype=int), minlength=n_clusters).tolist()


def _source_cluster_sizes(
    labels: np.ndarray, availability: np.ndarray, n_clusters: int
) -> list[list[int]]:
    return [
        _cluster_sizes(labels[source, availability[source]], n_clusters)
        for source in range(availability.shape[0])
    ]


def _failure_row(
    study: str,
    label: str,
    rep: int,
    seed: int,
    mode: str,
    scenario,
    runtime: float,
    error: BaseException,
) -> dict[str, object]:
    return {
        **{field: "" for field in FIELDS},
        "study": study,
        "scenario": label,
        "rep": rep,
        "seed": seed,
        "model": mode,
        "model_label": MODEL_LABELS[mode],
        "correspondence_parameters": {
            "M0": 0,
            "M1": scenario.availability.shape[0],
            "M2": scenario.availability.shape[0]
            * scenario.true_correspondence_matrices.shape[1],
            "M3": scenario.availability.shape[0]
            * scenario.true_correspondence_matrices.shape[1]
            * (scenario.true_correspondence_matrices.shape[1] - 1),
        }[mode],
        "runtime_sec": runtime,
        "true_C": _json(scenario.true_correspondence_matrices),
        "converged": 0,
        "status": "error",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": traceback.format_exc(),
    }


def _success_row(
    study: str,
    label: str,
    rep: int,
    seed: int,
    mode: str,
    scenario,
    result,
    runtime: float,
) -> dict[str, object]:
    source_ari = []
    for source in range(scenario.availability.shape[0]):
        observed = scenario.availability[source]
        source_ari.append(
            adjusted_rand_index(
                scenario.source_labels[source, observed],
                result.source_labels[source, observed],
            )
        )
    test_pll = child_predictive_log_likelihood_per_time(
        scenario.test_data,
        result.candidate_child_posteriors,
        result.source_responsibilities,
        result.availability,
        result.config.min_covar,
    )
    source_sskl = mean_source_sskl(result.source_models, scenario.source_models)
    c_metrics = correspondence_matrix_metrics(
        result.correspondence_matrix,
        scenario.true_correspondence_matrices,
        scenario.global_labels,
        result.global_labels,
        scenario.source_labels,
        result.source_labels,
        result.availability,
    )
    aligned_c = align_correspondence_to_truth(
        result.correspondence_matrix,
        scenario.global_labels,
        result.global_labels,
        scenario.source_labels,
        result.source_labels,
        result.availability,
    )
    checksums = result.initialization_checksums
    return {
        "study": study,
        "scenario": label,
        "rep": rep,
        "seed": seed,
        "model": mode,
        "model_label": MODEL_LABELS[mode],
        "correspondence_parameters": result.correspondence_parameter_count,
        "global_ari": adjusted_rand_index(
            scenario.global_labels, result.global_labels
        ),
        "source_ari": float(np.mean(source_ari)),
        "source_ari_by_source": _json(source_ari),
        "test_pll": test_pll,
        "source_sskl": source_sskl,
        "c_mae": c_metrics["correspondence_mae"],
        "c_rmse": c_metrics["correspondence_rmse"],
        "converged": int(result.converged),
        "iterations": int(result.n_iter),
        "runtime_sec": runtime,
        "estimated_C": _json(result.correspondence_matrix),
        "aligned_estimated_C": _json(aligned_c),
        "true_C": _json(scenario.true_correspondence_matrices),
        "global_cluster_sizes": _json(
            _cluster_sizes(result.global_labels, result.config.n_clusters)
        ),
        "source_cluster_sizes": _json(
            _source_cluster_sizes(
                result.source_labels,
                result.availability,
                result.config.n_clusters,
            )
        ),
        "final_objective": _last(result.raw_elbo_history),
        "max_allocation_change": _last(result.delta_history),
        "parent_change": _last(result.parent_delta_history),
        "inner_residual": _last(result.allocation_inner_delta_history),
        "data_checksum": checksums["data_checksum"],
        "parent_hmm_checksum": checksums["parent_hmm_checksum"],
        "qG_checksum": checksums["qG_checksum"],
        "q_source_checksum": checksums["q_source_checksum"],
        "local_model_checksum": checksums["local_model_checksum"],
        "initial_expected_C_checksum": checksums[
            "initial_expected_C_checksum"
        ],
        "fit_seed_checksum": checksums["seed"],
        "status": "success",
        "error_type": "",
        "error_message": "",
        "traceback": "",
    }


def _assert_fair_initialization(rows: list[dict[str, object]]) -> None:
    successful = [row for row in rows if row["status"] == "success"]
    if len(successful) != len(MODELS):
        return
    invariant_fields = (
        "data_checksum",
        "parent_hmm_checksum",
        "qG_checksum",
        "q_source_checksum",
        "local_model_checksum",
        "fit_seed_checksum",
    )
    mismatches = {
        field: sorted({str(row[field]) for row in successful})
        for field in invariant_fields
        if len({str(row[field]) for row in successful}) != 1
    }
    adaptive_initial = {
        str(row["initial_expected_C_checksum"])
        for row in successful
        if row["model"] in {"M1", "M2", "M3"}
    }
    if len(adaptive_initial) != 1:
        mismatches["initial_expected_C_checksum_M1_M2_M3"] = sorted(
            adaptive_initial
        )
    if mismatches:
        raise RuntimeError(
            "M0--M3 initialization fairness assertion failed: "
            + json.dumps(mismatches, sort_keys=True)
        )


def _make_scenario(
    study: str,
    label: str,
    seed: int,
    n_subjects: int,
    n_sources: int,
    n_clusters: int,
    n_states: int,
    dimension: int,
):
    if study == "existing":
        return make_continuous_scenario(
            label,
            n_subjects=n_subjects,
            n_sources=n_sources,
            n_clusters=n_clusters,
            n_states=n_states,
            dimension=dimension,
            true_child_strength=8.0,
            random_state=seed,
        )
    truth = matched_correspondence_truth(label, n_sources, n_clusters)
    return make_continuous_scenario(
        "systematic_heterogeneity",
        n_subjects=n_subjects,
        n_sources=n_sources,
        n_clusters=n_clusters,
        n_states=n_states,
        dimension=dimension,
        true_child_strength=8.0,
        random_state=seed,
        correspondence_override=truth,
        scenario_label=label,
    )


def _run_task(task: tuple[object, ...]) -> list[dict[str, object]]:
    (
        study,
        label,
        rep,
        seed,
        n_subjects,
        n_sources,
        n_clusters,
        n_states,
        dimension,
        base_config,
    ) = task
    scenario = _make_scenario(
        str(study),
        str(label),
        int(seed),
        int(n_subjects),
        int(n_sources),
        int(n_clusters),
        int(n_states),
        int(dimension),
    )
    model_configs = [
        replace(
            base_config,
            correspondence_mode=mode,
            correspondence_structure="full",
            transfer_mode="adaptive",
            random_state=int(seed),
        )
        for mode in MODELS
    ]
    reference = asdict(model_configs[0])
    reference.pop("correspondence_mode")
    for config in model_configs[1:]:
        candidate = asdict(config)
        candidate.pop("correspondence_mode")
        if candidate != reference:
            raise RuntimeError("nested configs differ outside correspondence_mode")

    rows: list[dict[str, object]] = []
    for mode, config in zip(MODELS, model_configs):
        start = time.perf_counter()
        try:
            result = fit_aec_st_hhmm(scenario.train_data, config)
            runtime = time.perf_counter() - start
            rows.append(
                _success_row(
                    str(study),
                    str(label),
                    int(rep),
                    int(seed),
                    mode,
                    scenario,
                    result,
                    runtime,
                )
            )
        except Exception as error:  # failures are formal outcomes
            runtime = time.perf_counter() - start
            rows.append(
                _failure_row(
                    str(study),
                    str(label),
                    int(rep),
                    int(seed),
                    mode,
                    scenario,
                    runtime,
                    error,
                )
            )
    _assert_fair_initialization(rows)
    return rows


def _write_rows(rows: list[dict[str, object]], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _completed_tasks(rows: list[dict[str, object]]) -> set[tuple[str, int]]:
    grouped: dict[tuple[str, int], set[str]] = {}
    for row in rows:
        grouped.setdefault(
            (str(row["scenario"]), int(row["rep"])), set()
        ).add(str(row["model"]))
    incomplete = {
        key: modes for key, modes in grouped.items() if modes != set(MODELS)
    }
    if incomplete:
        raise ValueError(f"resume CSV has incomplete tasks: {incomplete}")
    return set(grouped)


def _sort_rows(rows: list[dict[str, object]], labels: tuple[str, ...]) -> None:
    label_order = {label: index for index, label in enumerate(labels)}
    model_order = {mode: index for index, mode in enumerate(MODELS)}
    rows.sort(
        key=lambda row: (
            label_order[str(row["scenario"])],
            int(row["rep"]),
            model_order[str(row["model"])],
        )
    )


def _tasks(args: argparse.Namespace, study: str) -> list[tuple[object, ...]]:
    labels = EXISTING_SCENARIOS if study == "existing" else TRUTHS
    config = build_submission_config(args.base_seed)
    tasks: list[tuple[object, ...]] = []
    for label_index, label in enumerate(labels):
        for rep in range(1, args.n_reps + 1):
            seed = (
                MAIN_BASE_SEED + 10_000 * label_index + rep
                if study == "existing"
                else TRUTH_BASE_SEED + rep
            )
            tasks.append(
                (
                    study,
                    label,
                    rep,
                    seed,
                    args.subjects,
                    args.sources,
                    args.clusters,
                    args.states,
                    args.dimension,
                    config,
                )
            )
    return tasks


def _run_study(args: argparse.Namespace, study: str, results_dir: Path) -> Path:
    labels = EXISTING_SCENARIOS if study == "existing" else TRUTHS
    filename = (
        "nested_correspondence_replications.csv"
        if study == "existing"
        else "nested_truth_replications.csv"
    )
    path = results_dir / filename
    rows = _read_rows(path) if args.resume else []
    completed = _completed_tasks(rows)
    tasks = [
        task
        for task in _tasks(args, study)
        if (str(task[1]), int(task[2])) not in completed
    ]
    print(
        f"[{study}] {len(completed)} complete tasks loaded; {len(tasks)} remain",
        flush=True,
    )
    if args.jobs == 1:
        for index, task in enumerate(tasks, 1):
            rows.extend(_run_task(task))
            _sort_rows(rows, labels)
            _write_rows(rows, path)
            print(
                f"[{study}] {index}/{len(tasks)} {task[1]} rep={task[2]}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            pending = {executor.submit(_run_task, task): task for task in tasks}
            for index, future in enumerate(as_completed(pending), 1):
                task = pending[future]
                rows.extend(future.result())
                _sort_rows(rows, labels)
                _write_rows(rows, path)
                print(
                    f"[{study}] {index}/{len(tasks)} {task[1]} rep={task[2]}",
                    flush=True,
                )
    return path


def run(args: argparse.Namespace) -> list[Path]:
    if args.n_reps < 1:
        raise ValueError("N_REPS must be positive")
    if args.formal and args.n_reps != 300:
        raise ValueError("formal nested protocol requires N_REPS=300")
    if args.formal and (
        args.subjects,
        args.sources,
        args.clusters,
        args.states,
        args.dimension,
        args.base_seed,
    ) != (72, 4, 3, 2, 2, MAIN_BASE_SEED):
        raise ValueError("formal nested protocol requires the frozen design and seed")
    output_root = Path(args.output_root).resolve()
    results_dir = output_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    studies = ("existing", "truth") if args.study == "all" else (args.study,)
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "base_protocol_id": BASE_PROTOCOL_ID,
        "status": "formal" if args.formal else "pilot",
        "n_reps": args.n_reps,
        "design": {
            "subjects": args.subjects,
            "sources": args.sources,
            "clusters": args.clusters,
            "states": args.states,
            "dimension": args.dimension,
        },
        "existing_base_seed": MAIN_BASE_SEED,
        "truth_base_seed": TRUTH_BASE_SEED,
        "models": MODEL_LABELS,
        "parameter_counts": {
            "M0": 0,
            "M1": args.sources,
            "M2": args.sources * args.clusters,
            "M3": args.sources * args.clusters * (args.clusters - 1),
        },
        "existing_scenarios": EXISTING_SCENARIOS,
        "matched_truths": TRUTHS,
        "base_model_config": asdict(build_submission_config(args.base_seed)),
        "only_allowed_config_difference": "correspondence_mode",
        "failure_policy": "retain all errors and non-converged fits",
        "execution": {
            "requested_study": args.study,
            "jobs": args.jobs,
            "resume": bool(args.resume),
        },
    }
    (output_root / "nested_correspondence_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return [_run_study(args, study, results_dir) for study in studies]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--study", choices=("existing", "truth", "all"), default="all")
    parser.add_argument("--n-reps", type=int, default=int(__import__("os").environ.get("N_REPS", "5")))
    parser.add_argument("--subjects", type=int, default=DESIGN["subjects"])
    parser.add_argument("--sources", type=int, default=DESIGN["sources"])
    parser.add_argument("--clusters", type=int, default=DESIGN["clusters"])
    parser.add_argument("--states", type=int, default=DESIGN["states"])
    parser.add_argument("--dimension", type=int, default=DESIGN["dimension"])
    parser.add_argument("--base-seed", type=int, default=MAIN_BASE_SEED)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--formal", action="store_true")
    return parser


if __name__ == "__main__":
    for output in run(build_parser().parse_args()):
        print(output)
