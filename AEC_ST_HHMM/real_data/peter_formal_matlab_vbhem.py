"""Export and evaluate frozen Peter tasks for original MATLAB v0.80 VBHEM.

The fitted model is produced by ``vbhmm_learn_batch -> vbhem_cocluster``.
Complete held-out cells are scored from the training-only global VBHEM
responsibilities and the source-specific group HMMs; no HMM is fitted to a
held-out scanpath.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..model.forward_backward import forward_backward, logsumexp
from ..model.hmm_update import GaussianHMM
from .peter_natural_protocols import DEFAULT_DATA_DIR, load_stimulus_source_data


PROTOCOL_ID = "peter-eye-case-v1-20260823"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_inputs(args: argparse.Namespace) -> Path:
    data, subjects, sources, lengths = load_stimulus_source_data(
        Path(args.data_dir).resolve()
    )
    masks_dir = Path(args.masks_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for replication in range(1, args.replications + 1):
        mask_path = masks_dir / f"mask_{replication:02d}.npz"
        with np.load(mask_path) as archive:
            mask = np.asarray(archive["mask"], dtype=bool)
            fit_seed = int(np.asarray(archive["fit_seed"]).item())
            mask_seed = int(np.asarray(archive["mask_seed"]).item())
        records: list[dict[str, Any]] = []
        training_sequences: list[np.ndarray] = []
        training_lengths: list[int] = []
        for source, subject in zip(*np.where(np.isfinite(lengths) & ~mask)):
            sequence = np.asarray(data[source][subject], dtype=float)
            records.append(
                {
                    "source": int(source),
                    "subject": int(subject),
                    "trial": 0,
                    "observations": sequence.tolist(),
                }
            )
            training_sequences.append(sequence)
            training_lengths.append(len(sequence))
        pooled = np.vstack(training_sequences)
        variance = np.maximum(np.var(pooled, axis=0), 1e-4)
        payload = {
            "schema_version": 1,
            "protocol_id": PROTOCOL_ID,
            "scenario": "Peter complete-cell holdout",
            "replication": replication,
            "seed": fit_seed,
            "mask_seed": mask_seed,
            "mask_sha256": _sha256(mask_path),
            "n_sources": len(sources),
            "n_subjects": len(subjects),
            "n_clusters": 2,
            "n_states": 3,
            "dimension": 2,
            "prior_mean": np.mean(pooled, axis=0).tolist(),
            "prior_precision": (1.0 / variance).tolist(),
            "virtual_length": int(round(float(np.median(training_lengths)))),
            "n_observed_cells": len(records),
            "trials": records,
        }
        path = output / f"peter__rep{replication:02d}.json"
        path.write_text(
            json.dumps(payload, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    return output


def _model_from_json(payload: dict[str, Any]) -> GaussianHMM:
    states = payload["states"]
    if isinstance(states, dict):
        states = [states]
    means = np.asarray([state["mean"] for state in states], dtype=float)
    covariances = np.asarray(
        [state["covariance"] for state in states], dtype=float
    )
    initial = np.atleast_1d(np.asarray(payload["initial"], dtype=float))
    transition = np.asarray(payload["transition"], dtype=float)
    if transition.ndim == 0:
        transition = transition.reshape(1, 1)
    return GaussianHMM(
        initial=initial,
        transition=transition,
        means=means,
        covariances=covariances,
    )


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate_outputs(args: argparse.Namespace) -> Path:
    data, subjects, _sources, lengths = load_stimulus_source_data(
        Path(args.data_dir).resolve()
    )
    masks_dir = Path(args.masks_dir).resolve()
    matlab_dir = Path(args.matlab_output_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    method_rows: list[dict[str, Any]] = []
    participant_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    for replication in range(1, args.replications + 1):
        result_path = matlab_dir / f"peter__rep{replication:02d}.json"
        if not result_path.exists():
            method_rows.append(
                {"replication": replication, "success": 0, "error": "missing output"}
            )
            continue
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        if not payload.get("success", False):
            method_rows.append(
                {
                    "replication": replication,
                    "success": 0,
                    "runtime_seconds": payload.get("runtime_seconds"),
                    "error": payload.get("error", "MATLAB failure"),
                }
            )
            continue
        mask_path = masks_dir / f"mask_{replication:02d}.npz"
        with np.load(mask_path) as archive:
            mask = np.asarray(archive["mask"], dtype=bool)
        q_global = np.maximum(
            np.asarray(payload["global_responsibilities"], dtype=float), 1e-300
        )
        q_global /= q_global.sum(axis=1, keepdims=True)
        models: list[list[GaussianHMM | None]] = [
            [None, None] for _ in range(lengths.shape[0])
        ]
        fitted_states: list[int] = []
        for model_payload in payload["models"]:
            source = int(model_payload["source"])
            cluster = int(model_payload["cluster"])
            model = _model_from_json(model_payload)
            models[source][cluster] = model
            fitted_states.append(len(model.initial))
        if any(model is None for pair in models for model in pair):
            raise ValueError(f"replication {replication} is missing a group HMM")
        log_scores = np.zeros(len(subjects), dtype=float)
        counts = np.zeros(len(subjects), dtype=int)
        for source, subject in zip(*np.where(mask)):
            sequence = data[source][subject]
            if sequence is None:
                continue
            cluster_ll = np.asarray(
                [
                    forward_backward(sequence, model).log_likelihood
                    for model in models[source]
                ],
                dtype=float,
            )
            log_scores[subject] += float(
                logsumexp(np.log(q_global[subject]) + cluster_ll)
            )
            counts[subject] += len(sequence)
        participant_lpd = log_scores / counts
        cluster_sizes = np.bincount(np.argmax(q_global, axis=1), minlength=2)
        method_rows.append(
            {
                "replication": replication,
                "success": 1,
                "participant_equal_lpd_per_fixation": float(participant_lpd.mean()),
                "pooled_lpd_per_fixation": float(log_scores.sum() / counts.sum()),
                "cluster_sizes": "/".join(str(int(value)) for value in cluster_sizes),
                "mean_max_global_posterior": float(q_global.max(axis=1).mean()),
                "converged": int(bool(payload.get("converged", False))),
                "iterations": int(payload.get("iterations", 0)),
                "objective": float(payload.get("objective", np.nan)),
                "runtime_seconds": float(payload.get("runtime_seconds", np.nan)),
                "individual_state_pruning_rate": float(
                    payload.get("individual_state_pruning_rate", np.nan)
                ),
                "group_state_pruning_rate": float(
                    np.mean(np.asarray(fitted_states) < 3)
                ),
            }
        )
        for subject_index, subject_id in enumerate(subjects):
            participant_rows.append(
                {
                    "replication": replication,
                    "subject_id": subject_id,
                    "n_heldout_fixations": int(counts[subject_index]),
                    "matlab_vbhem_lpd": float(participant_lpd[subject_index]),
                }
            )
            label_rows.append(
                {
                    "replication": replication,
                    "subject_id": subject_id,
                    "global_label": int(np.argmax(q_global[subject_index])),
                    "probability_cluster_0": float(q_global[subject_index, 0]),
                    "probability_cluster_1": float(q_global[subject_index, 1]),
                }
            )
    _write_csv(output / "method_metrics.csv", method_rows)
    _write_csv(output / "participant_metrics.csv", participant_rows)
    _write_csv(output / "labels.csv", label_rows)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export = subparsers.add_parser("export")
    export.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    export.add_argument("--masks-dir", required=True)
    export.add_argument("--output-dir", required=True)
    export.add_argument("--replications", type=int, default=10)
    export.set_defaults(function=export_inputs)
    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    evaluate.add_argument("--masks-dir", required=True)
    evaluate.add_argument("--matlab-output-dir", required=True)
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--replications", type=int, default=10)
    evaluate.set_defaults(function=evaluate_outputs)
    return parser


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    print(parsed.function(parsed))
