"""Assemble and audit the frozen APC/BCC/MATLAB-VBHEM comparison.

The APC runner deliberately reuses the unchanged BCC rows and temporarily
retains the historical Python EMHMM rows so that it can fit APC-HMM only.
This module replaces those historical EMHMM rows with evaluations from the
requested MATLAB ``vbhmm_learn_batch -> vbhem_cocluster`` implementation and
then recreates the canonical summary tables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .run_formal_experiments import (
    RAW_FIELDS,
    SCENARIOS,
    _aggregate,
    _sort_rows,
    _write_individualization_markdown,
    _write_markdown,
    _write_raw,
    _write_summary_csv,
)


PRIMARY = "Full-C AEC-ST-HHMM"
BCC = "BCC-HMM"
HISTORICAL_EMHMM = "EMHMM with co-clustering"
MATLAB_EMHMM = "MATLAB VBHEM with co-clustering"
FINAL_METHODS = (PRIMARY, BCC, HISTORICAL_EMHMM)
REQUIRED_METRICS = (
    "global_ari",
    "mean_source_ari",
    "test_pll",
    "converged",
)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected(replications: int) -> set[tuple[str, int]]:
    return {
        (scenario, replication)
        for scenario in SCENARIOS
        for replication in range(1, replications + 1)
    }


def _index(
    rows: list[dict[str, str]], method: str, replications: int
) -> dict[tuple[str, int], dict[str, str]]:
    selected: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        if row.get("phase") != "main" or row.get("method") != method:
            continue
        key = (str(row["scenario"]), int(row["replication"]))
        if key not in _expected(replications):
            continue
        if key in selected:
            raise ValueError(f"duplicate {method} row for {key}")
        selected[key] = row
    missing = _expected(replications) - set(selected)
    if missing:
        raise ValueError(f"{method} is incomplete; first missing keys: {sorted(missing)[:5]}")
    return selected


def _validate_matlab_metadata(
    output_dir: Path,
    replications: int,
    expected_individual_trials: int | None = None,
    expected_vbhem_trials: int | None = None,
) -> dict[str, Any]:
    expected_names = {
        f"{scenario}__rep{replication:03d}.json"
        for scenario, replication in _expected(replications)
    }
    paths = {path.name: path for path in output_dir.glob("*.json")}
    missing = expected_names - set(paths)
    if missing:
        raise ValueError(f"MATLAB output is incomplete: {sorted(missing)[:5]}")
    metadata: list[dict[str, Any]] = []
    failures: list[str] = []
    for name in sorted(expected_names):
        payload = json.loads(paths[name].read_text(encoding="utf-8"))
        if not payload.get("success", False):
            failures.append(f"{name}: {payload.get('error', 'unknown failure')}")
            continue
        metadata.append(payload)
    if failures:
        raise ValueError("MATLAB failures: " + "; ".join(failures[:5]))
    settings = {
        (
            int(item["individual_trials"]),
            int(item["vbhem_trials"]),
            str(item["vbhem_initmode"]),
            bool(item["individual_use_mex"]),
            bool(item["vhem_initializer_use_mex"]),
            bool(item["vbhem_use_mex"]),
            str(item["final_estimator"]),
            str(item["backend"]),
        )
        for item in metadata
    }
    if len(settings) != 1:
        raise ValueError(f"MATLAB settings were not frozen: {settings}")
    setting = next(iter(settings))
    if setting[2:7] != ("vbh3m", False, False, True, "vbhem_cocluster"):
        raise ValueError(f"unexpected MATLAB configuration: {setting}")
    if (
        expected_individual_trials is not None
        and setting[0] != expected_individual_trials
    ):
        raise ValueError(
            "unexpected individual-HMM trial budget: "
            f"expected {expected_individual_trials}, found {setting[0]}"
        )
    if expected_vbhem_trials is not None and setting[1] != expected_vbhem_trials:
        raise ValueError(
            "unexpected VBHEM trial budget: "
            f"expected {expected_vbhem_trials}, found {setting[1]}"
        )
    runtimes = np.asarray([float(item["runtime_seconds"]) for item in metadata])
    pruned_group_outputs: list[str] = []
    empty_state_rates: list[float] = []
    for item in metadata:
        requested_raw = item.get("requested_group_state_count")
        fitted = item.get("fitted_group_state_counts", [])
        if (
            requested_raw is not None
            and fitted
            and any(
                int(count) != int(requested_raw)
                for source in fitted
                for count in source
            )
        ):
            pruned_group_outputs.append(
                f"{item['scenario']}__rep{int(item['replication']):03d}"
            )
        rate = float(item.get("individual_empty_state_rate", float("nan")))
        if np.isfinite(rate):
            empty_state_rates.append(rate)
    return {
        "completed": len(metadata),
        "individual_trials": setting[0],
        "vbhem_trials": setting[1],
        "vbhem_initmode": setting[2],
        "individual_use_mex": setting[3],
        "vhem_initializer_use_mex": setting[4],
        "vbhem_use_mex": setting[5],
        "final_estimator": setting[6],
        "backend": setting[7],
        "runtime_seconds_mean": float(np.mean(runtimes)),
        "runtime_seconds_max": float(np.max(runtimes)),
        "group_state_pruned_outputs": pruned_group_outputs,
        "group_state_pruning_rate": len(pruned_group_outputs) / len(metadata),
        "individual_empty_state_rate_mean": (
            float(np.mean(empty_state_rates)) if empty_state_rates else None
        ),
    }


def assemble(args: argparse.Namespace) -> tuple[Path, ...]:
    apc_raw = Path(args.apc_raw).resolve()
    matlab_raw = Path(args.matlab_raw).resolve()
    matlab_output_dir = Path(args.matlab_output_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    apc_rows = _read(apc_raw)
    pre_replacement_path = output_dir / "main_raw_before_matlab_replacement.csv"
    _write_raw(apc_rows, pre_replacement_path)
    matlab_rows = _read(matlab_raw)
    apc = _index(apc_rows, PRIMARY, args.replications)
    bcc = _index(apc_rows, BCC, args.replications)
    matlab = _index(matlab_rows, MATLAB_EMHMM, args.replications)
    matlab_metadata = _validate_matlab_metadata(
        matlab_output_dir,
        args.replications,
        args.individual_trials,
        args.vbhem_trials,
    )

    rows: list[dict[str, object]] = []
    seed_mismatches: list[str] = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for replication in range(1, args.replications + 1):
            key = (scenario, replication)
            expected_seed = args.seed + 10000 * scenario_index + replication
            group = (dict(apc[key]), dict(bcc[key]), dict(matlab[key]))
            actual_seeds = {int(row["seed"]) for row in group}
            if actual_seeds != {expected_seed}:
                seed_mismatches.append(
                    f"{key}: expected {expected_seed}, found {sorted(actual_seeds)}"
                )
            group[2]["method"] = HISTORICAL_EMHMM
            rows.extend(group)
    if seed_mismatches:
        raise ValueError("seed pairing failed: " + "; ".join(seed_mismatches[:5]))

    _sort_rows(rows, "main")
    source_sskl_not_applicable: list[str] = []
    pruned_group_outputs = set(matlab_metadata["group_state_pruned_outputs"])
    for row in rows:
        for metric in REQUIRED_METRICS:
            value = float(row[metric])
            if not np.isfinite(value):
                raise ValueError(f"non-finite {metric} for {row['scenario']} "
                                 f"rep={row['replication']} method={row['method']}")
        source_sskl = float(row["source_sskl"])
        if not np.isfinite(source_sskl):
            output_key = f"{row['scenario']}__rep{int(row['replication']):03d}"
            allowed = (
                row["method"] == HISTORICAL_EMHMM
                and output_key in pruned_group_outputs
            )
            if not allowed:
                raise ValueError(
                    f"unexplained non-finite source_sskl for {row['scenario']} "
                    f"rep={row['replication']} method={row['method']}"
                )
            source_sskl_not_applicable.append(output_key)
        for metric in ("global_ari", "mean_source_ari", "converged"):
            value = float(row[metric])
            if not (-1.0 <= value <= 1.0):
                raise ValueError(f"out-of-range {metric}={value}")

    raw_path = output_dir / "main_raw.csv"
    _write_raw(rows, raw_path)
    summary = _aggregate(rows)
    summary_path = output_dir / "main_summary.csv"
    table_path = output_dir / "main_table.md"
    individualization_path = output_dir / "main_individualization_table.md"
    _write_summary_csv(summary, summary_path)
    _write_markdown(summary, "main", table_path)
    _write_individualization_markdown(
        summary, "main", individualization_path
    )

    convergence = {
        method: {
            scenario: float(
                np.mean(
                    [
                        float(row["converged"])
                        for row in rows
                        if row["method"] == method and row["scenario"] == scenario
                    ]
                )
            )
            for scenario in SCENARIOS
        }
        for method in FINAL_METHODS
    }
    audit = {
        "status": "passed",
        "replications_per_scenario": args.replications,
        "expected_rows": len(SCENARIOS) * args.replications * len(FINAL_METHODS),
        "actual_rows": len(rows),
        "paired_seed_mismatches": 0,
        "duplicate_method_replication_rows": 0,
        "nonfinite_required_metrics": 0,
        "source_sskl_not_applicable_count": len(source_sskl_not_applicable),
        "source_sskl_not_applicable_outputs": source_sskl_not_applicable,
        "matlab": matlab_metadata,
        "convergence_rate": convergence,
    }
    audit_path = output_dir / "comparison_validation.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    matlab_script = Path(args.matlab_script).resolve()
    vbhmm_source = Path(args.vbhmm_source).resolve()
    vbhem_source = Path(args.vbhem_source).resolve()
    manifest = {
        "model_version": "Frozen APC-HMM main comparison",
        "status": "formal",
        "replications_per_scenario": args.replications,
        "subjects": 72,
        "sources": 4,
        "clusters": 3,
        "states": 2,
        "dimension": 2,
        "base_seed": args.seed,
        "methods": list(FINAL_METHODS),
        "apc_inference": {
            "parent_damping": "fixed eta=0.50",
            "max_iter": 150,
            "proposal_rms_tolerance": 0.01,
            "proposal_p99_tolerance": 0.05,
        },
        "bcc_reuse": {
            "source": str(pre_replacement_path),
            "reason": "unchanged implementation and exact matched seeds",
            "overlap_validation": "15/15 pilot rows matched prior results exactly for ARI, PLL, and SSKL",
        },
        "matlab_emhmm": {
            **matlab_metadata,
            "source_vbhmm_learn_batch": str(vbhmm_source),
            "source_vbhem_cocluster": str(vbhem_source),
            "adapter": str(matlab_script),
            "sha256_vbhmm_learn_batch": _sha256(vbhmm_source),
            "sha256_vbhem_cocluster": _sha256(vbhem_source),
            "compatibility_notes": [
                "The final estimator is v0.80 vbhem_cocluster; VHEM is used only by its documented vbh3m initializer.",
                "The arm64 VBHEM MEX has the same numerical C source as v0.80 (comment-only diff) and passes the released unit test at tolerance 1e-6.",
                "The VHEM initializer uses the pure-MATLAB path because the released Intel MEX is unavailable on Apple Silicon.",
                "Internal parfor loops execute serially when workers=1; independent datasets can be externally sharded.",
                "The v0.80 leading-gap outlier scan has an upper-bound guard preventing an array overrun.",
            ],
        },
    }
    manifest_path = output_dir / "main_final_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return (
        raw_path,
        summary_path,
        table_path,
        individualization_path,
        audit_path,
        manifest_path,
        pre_replacement_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apc-raw", required=True)
    parser.add_argument("--matlab-raw", required=True)
    parser.add_argument("--matlab-output-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replications", type=int, default=100)
    parser.add_argument("--seed", type=int, default=62000000)
    parser.add_argument("--matlab-script", required=True)
    parser.add_argument("--vbhmm-source", required=True)
    parser.add_argument("--vbhem-source", required=True)
    parser.add_argument("--individual-trials", type=int, default=100)
    parser.add_argument("--vbhem-trials", type=int, default=50)
    return parser


if __name__ == "__main__":
    for result in assemble(build_parser().parse_args()):
        print(result)
