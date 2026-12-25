"""Freeze the submission-grade Peter complete-cell holdout protocol.

This file creates data masks and an auditable manifest only.  It does not fit
or tune either model.  All masks are generated before any repeated-mask result
is inspected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from .peter_natural_protocols import (
    DEFAULT_DATA_DIR,
    cell_holdout_mask,
    load_stimulus_source_data,
)
from .run_peter_original_apc_only import make_config


PROTOCOL_ID = "peter-eye-case-v1-20260823"
MASK_SEEDS = tuple(range(20260814, 20260824))
FIT_SEEDS = tuple(range(20260815, 20260825))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _apc_config(seed: int) -> dict[str, Any]:
    args = SimpleNamespace(
        max_iter=300,
        tolerance=1e-3,
        initial_hmm_iterations=5,
        source_rounds=3,
        consensus_restarts=3,
        local_variational_iterations=2,
        min_covar=1e-4,
        fit_seed=seed,
        verbose=False,
    )
    return asdict(make_config(args))


def run(args: argparse.Namespace) -> Path:
    output = Path(args.output_dir).resolve()
    masks_dir = output / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir).resolve()
    data, subjects, sources, lengths = load_stimulus_source_data(data_dir)
    observed = np.isfinite(lengths)

    mask_entries: list[dict[str, Any]] = []
    for replication, (mask_seed, fit_seed) in enumerate(
        zip(MASK_SEEDS, FIT_SEEDS), start=1
    ):
        mask = cell_holdout_mask(data, 0.20, mask_seed)
        path = masks_dir / f"mask_{replication:02d}.npz"
        np.savez_compressed(
            path,
            mask=mask,
            mask_seed=np.asarray(mask_seed, dtype=np.int64),
            fit_seed=np.asarray(fit_seed, dtype=np.int64),
            source_names=np.asarray(sources, dtype=str),
            subject_ids=np.asarray(subjects, dtype=np.int64),
        )
        subject_train = (observed & ~mask).sum(axis=0)
        source_train = (observed & ~mask).sum(axis=1)
        mask_entries.append(
            {
                "replication": replication,
                "mask_seed": mask_seed,
                "fit_seed": fit_seed,
                "path": str(path),
                "sha256": _sha256(path),
                "test_cells": int(mask.sum()),
                "train_cells": int((observed & ~mask).sum()),
                "subject_train_min": int(subject_train.min()),
                "source_train_min": int(source_train.min()),
                "source_train_max": int(source_train.max()),
            }
        )

    workspace = Path(__file__).resolve().parents[2]
    hashed_sources = [
        data_dir / "fixations-new.xlsx",
        data_dir / "stimuli-info.xlsx",
        workspace / "AEC_ST_HHMM/model/inference.py",
        workspace / "AEC_ST_HHMM/real_data/run_peter_original_apc_only.py",
        workspace / "AEC_ST_HHMM/matlab/run_original_vbhem_batch.m",
        workspace / "emhmm-toolbox/src/hmm/vbhmm_learn_batch.m",
        workspace / "emhmm-toolbox/src/vbcocluster/vbhem_cocluster.m",
    ]
    # The comparator toolbox is optional for a PC-HMM-only run.
    hashed_sources = [p for p in hashed_sources if "emhmm-toolbox" not in p.parts or p.is_file()]
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "status": "frozen_before_repeated_mask_fitting",
        "natural_source_grain": "one of 120 stimulus images",
        "participants": len(subjects),
        "sources": len(sources),
        "observed_cells": int(observed.sum()),
        "structural_missing_cells": int(observed.size - observed.sum()),
        "primary_validation": {
            "design": "20% within-participant complete participant-source cell holdout",
            "replications": len(MASK_SEEDS),
            "primary_endpoint": "participant-equal held-out log predictive density per fixation",
            "secondary_endpoint": "pooled held-out log predictive density per fixation",
            "pairing": "identical mask and cleaned cell matrix for both methods",
        },
        "models": {
            "APC-HMM": {
                "runner": "AEC_ST_HHMM.real_data.run_peter_original_apc_only",
                "configuration_replication_1": _apc_config(FIT_SEEDS[0]),
                "seed_rule": "FIT_SEEDS[replication-1]",
            },
            "MATLAB-VBHEM": {
                "backend": "original MATLAB v0.80 vbhmm_learn_batch -> vbhem_cocluster",
                "forbidden_final_estimator": "vhem_cocluster",
                "clusters": 2,
                "states": 3,
                "individual_hmm_trials": 100,
                "vbhem_trials": 50,
                "vbhem_initmode": "vbh3m",
                "individual_hmm_max_iterations": 100,
                "vbhem_max_iterations": 500,
                "workers": 4,
                "seed_rule": "FIT_SEEDS[replication-1]",
                "heldout_scoring": "VBHEM global Z mixture over source-specific group HMM likelihoods",
            },
        },
        "failure_policy": "retain and report every failure, state-pruned fit, and nonconverged fit",
        "reuse_policy": "reuse only after exact mask, fit configuration, code, and raw-data hash audit",
        "mask_entries": mask_entries,
        "source_hashes": {str(path): _sha256(path) for path in hashed_sources},
    }
    manifest_path = output / "formal_protocol_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", required=True)
    return parser


if __name__ == "__main__":
    print(run(build_parser().parse_args()))
