"""Execution functions for the time-mask and prior experiments. See supplement.py."""
import argparse
import csv
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from .reviewer_revision_20261211 import (
    ROOT, FORMAL, base_config, captured_scenario, digest, dump_state, write_json,
)
from .targeted_revision_estimators import (
    fit_independent_children, fit_with_timepoint_gaps, mask_training_times,
)
from ..evaluation import (
    adjusted_rand_index, child_predictive_log_likelihood_per_time,
    correspondence_matrix_metrics, mean_source_sskl,
)
from ..evaluation.sskl import hmm_sskl
from ..model.inference import fit_aec_st_hhmm
from ..model.variational_inference import _hash_array_collection


OUT = ROOT / "outputs/time_mask_and_prior"
PHASES = ("pooling", "mnar", "prior")
SLOPES = {"mcar": 0, "mnar_moderate": -1, "mnar_strong": -2}
PILOT_REPS = 3


def record_path(task):
    return OUT / task["phase"] / "records" / f"{task['arm']}__{task['rep']:03d}.json"


def evaluate(scenario, fitted, common_cells, arm, phase):
    if not (common_cells & fitted.availability).sum() == common_cells.sum():
        raise RuntimeError("A fitted model is missing a cell in the evaluation cohort")
    q = fitted.global_responsibilities
    z = fitted.source_responsibilities[fitted.availability]
    c = fitted.correspondence_matrix
    for probs in (q, z, c):
        if not np.isfinite(probs).all() or np.any(probs < 0) or not np.allclose(probs.sum(axis=-1), 1, atol=1e-8):
            raise RuntimeError("Invalid allocation probabilities")
    source_scores = [adjusted_rand_index(scenario.source_labels[s, mask], fitted.source_labels[s, mask])
                     for s, mask in enumerate(common_cells) if mask.any()]
    metrics = {
        "consensus_ari": adjusted_rand_index(scenario.global_labels, fitted.global_labels),
        "source_ari": float(np.mean(source_scores)),
        "test_lpd": child_predictive_log_likelihood_per_time(
            scenario.test_data, fitted.candidate_child_posteriors,
            fitted.source_responsibilities, fitted.availability, cell_mask=common_cells),
        "correspondence_mae": correspondence_matrix_metrics(
            c, scenario.true_correspondence_matrices, scenario.global_labels,
            fitted.global_labels, scenario.source_labels, fitted.source_labels,
            common_cells)["correspondence_mae"],
    }
    if phase != "mnar":
        metrics["child_sskl"] = float(np.mean([
            hmm_sskl(fitted.child_models[s][i], scenario.child_models[s][i])
            for s, i in zip(*np.where(common_cells))]))
        metrics["parent_sskl"] = None if arm == "independent_child" else mean_source_sskl(
            fitted.source_models, scenario.source_models)
    if any(v is not None and not np.isfinite(v) for v in metrics.values()):
        raise RuntimeError("Nonfinite primary metric")
    return metrics


def execute(task, row):
    phase, arm, seed = task["phase"], task["arm"], task["seed"]
    path = record_path(task)
    record = {**task, "source_data_checksum": row["data_checksum"], "status": "error"}
    started = time.perf_counter()
    fit_started = None
    try:
        scenario, states, _ = captured_scenario(row)
        config = base_config(seed)
        if phase == "prior":
            config = replace(config, child_parent_strength=float(arm.removeprefix("kappa")))
        record["config"] = asdict(config)
        record["test_checksum"] = _hash_array_collection(scenario.test_data)
        common = scenario.availability.copy()
        train = scenario.train_data
        availability = common.copy()
        if phase == "mnar":
            masked = {name: mask_training_times(scenario, states, seed, slope)
                      for name, slope in SLOPES.items()}
            for _, coverage, _ in masked.values():
                common &= coverage
            train, availability, details = masked[arm]
            record["mask"] = details
            record["condition_definition"] = "Pointwise training mask, likelihood ignores the mask process."
        elif arm == "independent_child":
            record["condition_definition"] = "Independent Normal-Wishart and uniform Dirichlet priors; inactive parent placeholders."
            record["independent_prior"] = {"beta": 0.01, "degrees": "d+2", "wishart_scale": "I/(d+2)",
                                            "emission_prior_mean": 0, "dirichlet_entries": 1,
                                            "child_initializer": "cell-only initialize_hmm, seed sequence (fit seed,731,source,subject)"}
        record["evaluation_cell_checksum"] = _hash_array_collection(common)
        record["evaluation_cells"] = int(common.sum())
        record["expected_fit_data_checksum"] = _hash_array_collection(
            ([[[] if x is None else [x] for x in s] for s in train], availability))
        fit_started = time.perf_counter()
        if phase == "mnar":
            fitted = fit_with_timepoint_gaps(train, availability, config)
        elif arm == "independent_child":
            fitted = fit_independent_children(train, config)
        else:
            fitted = fit_aec_st_hhmm(train, config)
        record["fit_seconds"] = time.perf_counter() - fit_started
        record["fit_data_checksum"] = fitted.initialization_checksums["data_checksum"]
        if record["fit_data_checksum"] != record["expected_fit_data_checksum"] or not np.array_equal(fitted.availability, availability):
            raise RuntimeError("Estimator did not use the expected data or availability mask")
        record["initialization_checksums"] = fitted.initialization_checksums
        record["converged"] = bool(fitted.converged)
        record["iterations"] = int(fitted.n_iter)
        record["metrics"] = evaluate(scenario, fitted, common, arm, phase)
        if arm == "pc_hmm":
            comparisons = {"consensus_ari": "global_ari", "source_ari": "source_ari",
                           "test_lpd": "test_pll", "parent_sskl": "source_sskl", "correspondence_mae": "c_mae"}
            record["reproduction_delta"] = {name: record["metrics"][name]-float(row[key]) for name,key in comparisons.items()}
            if any(abs(value)>1e-7 for value in record["reproduction_delta"].values()):
                raise RuntimeError(f"Baseline differs from the original M3 result: {record['reproduction_delta']}")
        if arm == "independent_child":
            record["max_group_local_evidence_spread"] = float(np.ptp(fitted.local_evidence[availability],axis=1).max())
            record["hard_consensus_groups"] = int(np.unique(fitted.global_labels).size)
        record["status"] = "success"
        record["total_seconds"] = time.perf_counter() - started
        dump_state(OUT / phase / "states" / (path.stem + ".pkl.gz"),
                   {"scenario": scenario, "training_input": train, "result": fitted,
                    "evaluation_cells": common, "record": record})
    except Exception as exc:
        record.update(status="error", error=str(exc), traceback=traceback.format_exc(),
                      total_seconds=time.perf_counter()-started)
        if fit_started is not None:
            record.setdefault("fit_seconds", time.perf_counter()-fit_started)
    write_json(path, record)
    return {k: record.get(k) for k in ("phase", "arm", "rep", "status", "fit_seconds", "iterations", "converged", "error")}
