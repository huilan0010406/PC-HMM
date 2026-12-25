"""Run the frozen wrong-K/H and one-factor computational scaling supplement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import resource
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np

from ..evaluation import adjusted_rand_index, child_predictive_log_likelihood_per_time
from ..model.forward_backward import forward_backward
from ..model.inference import _cell_to_trials, fit_aec_st_hhmm
from .continuous_scenarios import make_continuous_scenario
from .dimension_scaling_protocol import (
    DIMENSION_FITS,
    MISSPECIFICATION_BASE_SEED,
    MISSPECIFICATION_REPLICATIONS,
    PROTOCOL_ID,
    SCALING_BASE_SEED,
    SCALING_CONDITIONS,
    SCALING_REPLICATIONS,
    TRUE_DESIGN,
    frozen_fit_config,
)


MISSPECIFICATION_FIELDS = (
    "study",
    "replication",
    "seed",
    "fit_name",
    "axis",
    "level",
    "true_clusters",
    "true_states",
    "fitted_clusters",
    "fitted_states",
    "global_ari",
    "mean_source_ari",
    "test_pll",
    "global_cluster_mass",
    "global_hard_cluster_counts",
    "source_cluster_mass",
    "source_hard_cluster_counts",
    "min_global_cluster_mass",
    "min_source_cluster_mass",
    "empty_global_clusters",
    "empty_source_clusters",
    "parent_state_occupancy",
    "min_parent_state_occupancy",
    "low_occupancy_states",
    "low_occupancy_parent_models",
    "converged",
    "iterations",
    "runtime_seconds",
    "final_objective",
    "final_allocation_change",
    "final_parent_change",
    "final_inner_residual",
    "data_checksum",
    "fit_data_checksum",
    "fit_seed_checksum",
    "status",
    "error_type",
    "error_message",
    "traceback",
)

SCALING_FIELDS = (
    "study",
    "replication",
    "seed",
    "condition",
    "axis",
    "level",
    "subjects",
    "sources",
    "train_length",
    "test_length",
    "observed_cells",
    "train_time_points",
    "test_time_points",
    "data_generation_seconds",
    "global_ari",
    "mean_source_ari",
    "test_pll",
    "converged",
    "iterations",
    "runtime_seconds",
    "peak_rss_mib",
    "final_objective",
    "final_allocation_change",
    "final_parent_change",
    "final_inner_residual",
    "data_checksum",
    "fit_data_checksum",
    "fit_seed_checksum",
    "status",
    "error_type",
    "error_message",
    "traceback",
)


def _json(value: object) -> str:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return json.dumps(value, separators=(",", ":"), allow_nan=True)


def _last(values: list[float] | None) -> float:
    return float(values[-1]) if values else float("nan")


def _peak_rss_mib() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Darwin reports bytes; Linux reports KiB.
    return raw / (1024.0**2) if sys.platform == "darwin" else raw / 1024.0


def _scenario_checksum(scenario) -> str:
    digest = hashlib.sha256()
    for name, collection in (
        ("train", scenario.train_data),
        ("test", scenario.test_data),
    ):
        digest.update(name.encode("ascii"))
        for source_index, source in enumerate(collection):
            for subject_index, cell in enumerate(source):
                digest.update(f"{source_index}:{subject_index}:".encode("ascii"))
                if cell is None:
                    digest.update(b"none")
                    continue
                for trial_index, trial in enumerate(_cell_to_trials(cell)):
                    array = np.ascontiguousarray(np.asarray(trial, dtype=np.float64))
                    digest.update(str(trial_index).encode("ascii"))
                    digest.update(str(array.shape).encode("ascii"))
                    digest.update(array.tobytes())
    for value in (
        scenario.global_labels,
        scenario.source_labels,
        scenario.availability,
        scenario.train_lengths,
        scenario.test_lengths,
        scenario.true_correspondence_matrices,
    ):
        array = np.ascontiguousarray(value)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def _source_ari(scenario, result) -> tuple[list[float], float]:
    values = []
    for source in range(scenario.availability.shape[0]):
        observed = scenario.availability[source]
        values.append(
            adjusted_rand_index(
                scenario.source_labels[source, observed],
                result.source_labels[source, observed],
            )
        )
    return values, float(np.mean(values))


def _cluster_occupancy(result) -> dict[str, object]:
    n_clusters = int(result.config.n_clusters)
    q_global = np.asarray(result.global_responsibilities, dtype=float)
    q_source = np.asarray(result.source_responsibilities, dtype=float)
    availability = np.asarray(result.availability, dtype=bool)
    global_mass = q_global.mean(axis=0)
    global_counts = np.bincount(result.global_labels, minlength=n_clusters)
    source_mass = []
    source_counts = []
    for source in range(availability.shape[0]):
        observed = availability[source]
        source_mass.append(q_source[source, observed].mean(axis=0))
        source_counts.append(
            np.bincount(
                result.source_labels[source, observed], minlength=n_clusters
            )
        )
    source_mass_array = np.asarray(source_mass, dtype=float)
    source_counts_array = np.asarray(source_counts, dtype=int)
    return {
        "global_cluster_mass": global_mass,
        "global_hard_cluster_counts": global_counts,
        "source_cluster_mass": source_mass_array,
        "source_hard_cluster_counts": source_counts_array,
        "min_global_cluster_mass": float(np.min(global_mass)),
        "min_source_cluster_mass": float(np.min(source_mass_array)),
        "empty_global_clusters": int(np.sum(global_counts == 0)),
        "empty_source_clusters": int(np.sum(source_counts_array == 0)),
    }


def _parent_state_occupancy(scenario, result) -> dict[str, object]:
    """Posterior state use under source-parent HMMs, weighted by q(Z)."""

    q_source = np.asarray(result.source_responsibilities, dtype=float)
    occupancy_rows = []
    low_parent_models = 0
    for source in range(result.availability.shape[0]):
        for cluster, model in enumerate(result.source_models[source]):
            occupancy = np.zeros(model.n_states, dtype=float)
            for subject in np.flatnonzero(result.availability[source]):
                weight = float(q_source[source, subject, cluster])
                if weight <= 0.0:
                    continue
                for trial in _cell_to_trials(scenario.train_data[source][subject]):
                    occupancy += weight * forward_backward(trial, model).gamma.sum(axis=0)
            if occupancy.sum() <= 0.0:
                share = np.zeros(model.n_states, dtype=float)
            else:
                share = occupancy / occupancy.sum()
            occupancy_rows.append(share)
            if np.any(share < 0.01):
                low_parent_models += 1
    occupancy_array = np.asarray(occupancy_rows, dtype=float)
    return {
        "parent_state_occupancy": occupancy_array,
        "min_parent_state_occupancy": float(np.min(occupancy_array)),
        "low_occupancy_states": int(np.sum(occupancy_array < 0.01)),
        "low_occupancy_parent_models": int(low_parent_models),
    }


def _fit_metrics(scenario, result) -> dict[str, object]:
    _, mean_source_ari = _source_ari(scenario, result)
    test_pll = child_predictive_log_likelihood_per_time(
        scenario.test_data,
        result.candidate_child_posteriors,
        result.source_responsibilities,
        result.availability,
        result.config.min_covar,
    )
    return {
        "global_ari": adjusted_rand_index(
            scenario.global_labels, result.global_labels
        ),
        "mean_source_ari": mean_source_ari,
        "test_pll": test_pll,
        "converged": int(result.converged),
        "iterations": int(result.n_iter),
        "final_objective": _last(result.raw_elbo_history),
        "final_allocation_change": _last(result.delta_history),
        "final_parent_change": _last(result.parent_delta_history),
        "final_inner_residual": _last(result.allocation_inner_delta_history),
        "fit_data_checksum": result.initialization_checksums.get(
            "data_checksum", ""
        ),
        "fit_seed_checksum": result.initialization_checksums.get("seed", ""),
    }


def _empty_row(fields: Iterable[str]) -> dict[str, object]:
    return {field: "" for field in fields}


def _misspecification_failure(
    replication: int,
    seed: int,
    spec: dict[str, object],
    checksum: str,
    runtime: float,
    error: BaseException,
) -> dict[str, object]:
    row = _empty_row(MISSPECIFICATION_FIELDS)
    row.update(
        {
            "study": "dimension_misspecification",
            "replication": replication,
            "seed": seed,
            "fit_name": spec["name"],
            "axis": spec["axis"],
            "level": spec["level"],
            "true_clusters": TRUE_DESIGN["clusters"],
            "true_states": TRUE_DESIGN["states"],
            "fitted_clusters": spec["fitted_clusters"],
            "fitted_states": spec["fitted_states"],
            "converged": 0,
            "runtime_seconds": runtime,
            "data_checksum": checksum,
            "status": "error",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
    )
    return row


def _run_misspecification_task(task: tuple[int, int]) -> list[dict[str, object]]:
    replication, seed = task
    scenario = make_continuous_scenario(
        str(TRUE_DESIGN["scenario"]),
        n_subjects=int(TRUE_DESIGN["subjects"]),
        n_sources=int(TRUE_DESIGN["sources"]),
        n_clusters=int(TRUE_DESIGN["clusters"]),
        n_states=int(TRUE_DESIGN["states"]),
        dimension=int(TRUE_DESIGN["dimension"]),
        true_child_strength=float(TRUE_DESIGN["true_child_strength"]),
        random_state=seed,
    )
    checksum = _scenario_checksum(scenario)
    rows = []
    for spec in DIMENSION_FITS:
        config = frozen_fit_config(
            seed,
            int(spec["fitted_clusters"]),
            int(spec["fitted_states"]),
        )
        start = time.perf_counter()
        try:
            result = fit_aec_st_hhmm(scenario.train_data, config)
            runtime = time.perf_counter() - start
            metrics = _fit_metrics(scenario, result)
            cluster_occupancy = _cluster_occupancy(result)
            state_occupancy = _parent_state_occupancy(scenario, result)
            row = _empty_row(MISSPECIFICATION_FIELDS)
            row.update(
                {
                    "study": "dimension_misspecification",
                    "replication": replication,
                    "seed": seed,
                    "fit_name": spec["name"],
                    "axis": spec["axis"],
                    "level": spec["level"],
                    "true_clusters": TRUE_DESIGN["clusters"],
                    "true_states": TRUE_DESIGN["states"],
                    "fitted_clusters": spec["fitted_clusters"],
                    "fitted_states": spec["fitted_states"],
                    **metrics,
                    "global_cluster_mass": _json(
                        cluster_occupancy["global_cluster_mass"]
                    ),
                    "global_hard_cluster_counts": _json(
                        cluster_occupancy["global_hard_cluster_counts"]
                    ),
                    "source_cluster_mass": _json(
                        cluster_occupancy["source_cluster_mass"]
                    ),
                    "source_hard_cluster_counts": _json(
                        cluster_occupancy["source_hard_cluster_counts"]
                    ),
                    "min_global_cluster_mass": cluster_occupancy[
                        "min_global_cluster_mass"
                    ],
                    "min_source_cluster_mass": cluster_occupancy[
                        "min_source_cluster_mass"
                    ],
                    "empty_global_clusters": cluster_occupancy[
                        "empty_global_clusters"
                    ],
                    "empty_source_clusters": cluster_occupancy[
                        "empty_source_clusters"
                    ],
                    "parent_state_occupancy": _json(
                        state_occupancy["parent_state_occupancy"]
                    ),
                    "min_parent_state_occupancy": state_occupancy[
                        "min_parent_state_occupancy"
                    ],
                    "low_occupancy_states": state_occupancy[
                        "low_occupancy_states"
                    ],
                    "low_occupancy_parent_models": state_occupancy[
                        "low_occupancy_parent_models"
                    ],
                    "runtime_seconds": runtime,
                    "data_checksum": checksum,
                    "status": "success",
                    "error_type": "",
                    "error_message": "",
                    "traceback": "",
                }
            )
            rows.append(row)
        except Exception as error:  # every formal failure is an outcome
            runtime = time.perf_counter() - start
            rows.append(
                _misspecification_failure(
                    replication, seed, spec, checksum, runtime, error
                )
            )
    return rows


def _scaling_failure(
    replication: int,
    seed: int,
    condition: dict[str, object],
    checksum: str,
    generation_seconds: float,
    runtime: float,
    error: BaseException,
) -> dict[str, object]:
    row = _empty_row(SCALING_FIELDS)
    row.update(
        {
            "study": "computational_scaling",
            "replication": replication,
            "seed": seed,
            "condition": condition["name"],
            "axis": condition["axis"],
            "level": condition["level"],
            "subjects": condition["subjects"],
            "sources": condition["sources"],
            "train_length": condition["train_length"],
            "test_length": 20,
            "observed_cells": int(condition["subjects"])
            * int(condition["sources"]),
            "train_time_points": int(condition["subjects"])
            * int(condition["sources"])
            * int(condition["train_length"]),
            "test_time_points": int(condition["subjects"])
            * int(condition["sources"])
            * 20,
            "data_generation_seconds": generation_seconds,
            "converged": 0,
            "runtime_seconds": runtime,
            "peak_rss_mib": _peak_rss_mib(),
            "data_checksum": checksum,
            "status": "error",
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
    )
    return row


def _run_scaling_task(
    task: tuple[int, int, dict[str, object]]
) -> dict[str, object]:
    replication, seed, condition = task
    generation_start = time.perf_counter()
    scenario = make_continuous_scenario(
        "systematic_heterogeneity",
        n_subjects=int(condition["subjects"]),
        n_sources=int(condition["sources"]),
        n_clusters=3,
        n_states=2,
        dimension=2,
        train_lengths=[int(condition["train_length"])]
        * int(condition["sources"]),
        test_lengths=[20] * int(condition["sources"]),
        missing_rate=0.0,
        true_child_strength=8.0,
        random_state=seed,
    )
    generation_seconds = time.perf_counter() - generation_start
    checksum = _scenario_checksum(scenario)
    config = frozen_fit_config(seed, 3, 2)
    start = time.perf_counter()
    try:
        result = fit_aec_st_hhmm(scenario.train_data, config)
        runtime = time.perf_counter() - start
        row = _empty_row(SCALING_FIELDS)
        row.update(
            {
                "study": "computational_scaling",
                "replication": replication,
                "seed": seed,
                "condition": condition["name"],
                "axis": condition["axis"],
                "level": condition["level"],
                "subjects": condition["subjects"],
                "sources": condition["sources"],
                "train_length": condition["train_length"],
                "test_length": 20,
                "observed_cells": int(np.sum(scenario.availability)),
                "train_time_points": int(
                    np.sum(scenario.train_lengths[scenario.availability])
                ),
                "test_time_points": int(
                    np.sum(scenario.test_lengths[scenario.availability])
                ),
                "data_generation_seconds": generation_seconds,
                **_fit_metrics(scenario, result),
                "runtime_seconds": runtime,
                "peak_rss_mib": _peak_rss_mib(),
                "data_checksum": checksum,
                "status": "success",
                "error_type": "",
                "error_message": "",
                "traceback": "",
            }
        )
        return row
    except Exception as error:  # every formal failure is an outcome
        runtime = time.perf_counter() - start
        return _scaling_failure(
            replication,
            seed,
            condition,
            checksum,
            generation_seconds,
            runtime,
            error,
        )


def _write_rows(path: Path, fields: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _read_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _run_misspecification(args: argparse.Namespace, output: Path) -> Path:
    raw_path = output / "dimension_misspecification_raw.csv"
    rows = _read_rows(raw_path) if args.resume else []
    expected_names = {str(spec["name"]) for spec in DIMENSION_FITS}
    grouped: dict[int, set[str]] = {}
    for row in rows:
        grouped.setdefault(int(row["replication"]), set()).add(str(row["fit_name"]))
    incomplete = {rep: names for rep, names in grouped.items() if names != expected_names}
    if incomplete:
        raise ValueError(f"resume file contains incomplete replications: {incomplete}")
    tasks = [
        (replication, args.seed + replication)
        for replication in range(1, args.replications + 1)
        if replication not in grouped
    ]
    fit_order = {str(spec["name"]): index for index, spec in enumerate(DIMENSION_FITS)}
    if args.jobs == 1:
        for task in tasks:
            rows.extend(_run_misspecification_task(task))
            rows.sort(key=lambda row: (int(row["replication"]), fit_order[str(row["fit_name"])]))
            _write_rows(raw_path, MISSPECIFICATION_FIELDS, rows)
            print(
                f"completed wrong-K/H replication={task[0]}/{args.replications}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(
            max_workers=args.jobs, max_tasks_per_child=1
        ) as executor:
            futures = {
                executor.submit(_run_misspecification_task, task): task
                for task in tasks
            }
            for future in as_completed(futures):
                rows.extend(future.result())
                rows.sort(
                    key=lambda row: (
                        int(row["replication"]),
                        fit_order[str(row["fit_name"])],
                    )
                )
                _write_rows(raw_path, MISSPECIFICATION_FIELDS, rows)
                task = futures[future]
                print(
                    f"completed wrong-K/H replication={task[0]}/{args.replications}",
                    flush=True,
                )
    return raw_path


def _run_scaling(args: argparse.Namespace, output: Path) -> Path:
    if args.jobs != 1 and not args.pilot:
        raise ValueError("formal scaling requires --jobs 1 to avoid CPU contention")
    raw_path = output / "computational_scaling_raw.csv"
    rows = _read_rows(raw_path) if args.resume else []
    completed = {
        (str(row["condition"]), int(row["replication"])) for row in rows
    }
    condition_order = {
        str(condition["name"]): index
        for index, condition in enumerate(SCALING_CONDITIONS)
    }
    tasks = [
        (replication, args.seed + replication, dict(condition))
        for replication in range(1, args.replications + 1)
        for condition in SCALING_CONDITIONS
        if (str(condition["name"]), replication) not in completed
    ]
    # A fresh worker for every fit makes peak RSS comparable.  Formal scaling
    # keeps only one active fit; runtime excludes worker startup.
    with ProcessPoolExecutor(
        max_workers=args.jobs, max_tasks_per_child=1
    ) as executor:
        futures = {executor.submit(_run_scaling_task, task): task for task in tasks}
        for future in as_completed(futures):
            rows.append(future.result())
            rows.sort(
                key=lambda row: (
                    int(row["replication"]),
                    condition_order[str(row["condition"])],
                )
            )
            _write_rows(raw_path, SCALING_FIELDS, rows)
            task = futures[future]
            print(
                "completed scaling condition={} replication={}/{}".format(
                    task[2]["name"], task[0], args.replications
                ),
                flush=True,
            )
    return raw_path


def run(args: argparse.Namespace) -> Path:
    if args.replications < 1 or args.jobs < 1:
        raise ValueError("replications and jobs must be positive")
    if not args.pilot:
        expected_reps = (
            MISSPECIFICATION_REPLICATIONS
            if args.study == "misspecification"
            else SCALING_REPLICATIONS
        )
        expected_seed = (
            MISSPECIFICATION_BASE_SEED
            if args.study == "misspecification"
            else SCALING_BASE_SEED
        )
        if args.replications != expected_reps or args.seed != expected_seed:
            raise ValueError(
                f"{PROTOCOL_ID} {args.study} requires replications={expected_reps} "
                f"and seed={expected_seed}"
            )
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.study == "misspecification":
        return _run_misspecification(args, output)
    return _run_scaling(args, output)


def build_parser() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--study", choices=("misspecification", "scaling"), required=True
    )
    parser.add_argument("--replications", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.replications is None:
        args.replications = (
            MISSPECIFICATION_REPLICATIONS
            if args.study == "misspecification"
            else SCALING_REPLICATIONS
        )
    if args.seed is None:
        args.seed = (
            MISSPECIFICATION_BASE_SEED
            if args.study == "misspecification"
            else SCALING_BASE_SEED
        )
    return args


if __name__ == "__main__":
    print(run(build_parser()))
