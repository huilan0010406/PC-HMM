"""Validate and summarize ten completed pairs of authorized study fits."""
from __future__ import annotations
import argparse, csv, hashlib, json, math
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple
import numpy as np

PROTOCOL_ID = "peter-eye-case-v1-20260823"
ANALYSIS_SEED = 20260825
BOOTSTRAP_REPLICATES = 200000
APC_LABEL = "APC-HMM"
VBHEM_LABEL = "Original MATLAB VBHEM"



def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    fields: List[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _assert_finite(values: Iterable[Any], label: str) -> None:
    if not all(_finite(value) for value in values):
        raise ValueError("non-finite numeric value in {}".format(label))


def _bootstrap_mean_ci(
    values: np.ndarray,
    seed: int,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> Tuple[float, float]:
    values = np.asarray(values, dtype=float)
    _assert_finite(values, "bootstrap input")
    rng = np.random.RandomState(seed)
    sample = rng.choice(values, size=(replicates, len(values)), replace=True)
    means = sample.mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _exact_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, value) for value in range(0, min(wins, losses) + 1))
    return float(min(1.0, 2.0 * tail / (2.0 ** n)))


def _comb2(value: int) -> float:
    return value * (value - 1) / 2.0


def _adjusted_rand_index(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first)
    second = np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("label vectors have different shapes")
    first_values = np.unique(first)
    second_values = np.unique(second)
    table = np.zeros((len(first_values), len(second_values)), dtype=int)
    for i, first_value in enumerate(first_values):
        for j, second_value in enumerate(second_values):
            table[i, j] = int(np.sum((first == first_value) & (second == second_value)))
    pairs = _comb2(len(first))
    if pairs == 0:
        return 1.0
    sum_cells = float(sum(_comb2(int(value)) for value in table.ravel()))
    sum_rows = float(sum(_comb2(int(value)) for value in table.sum(axis=1)))
    sum_columns = float(sum(_comb2(int(value)) for value in table.sum(axis=0)))
    expected = sum_rows * sum_columns / pairs
    maximum = 0.5 * (sum_rows + sum_columns)
    denominator = maximum - expected
    if abs(denominator) < 1e-15:
        return 1.0
    return float((sum_cells - expected) / denominator)


def _best_binary_agreement(first: np.ndarray, second: np.ndarray) -> float:
    direct = float(np.mean(np.asarray(first) == np.asarray(second)))
    return max(direct, 1.0 - direct)



def _validate_probability_rows(matrix: np.ndarray, label: str) -> None:
    _assert_finite(matrix.ravel(), label)
    if np.any(matrix < -1e-12):
        raise ValueError("negative probability in {}".format(label))
    if not np.allclose(matrix.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("probability rows do not sum to one in {}".format(label))


def _validate_hmm(model: Dict[str, Any], label: str) -> int:
    states = model["states"]
    if isinstance(states, dict):
        states = [states]
    state_count = len(states)
    if state_count < 1 or state_count > 3:
        raise ValueError("invalid state count in {}".format(label))
    initial = np.atleast_1d(np.asarray(model["initial"], dtype=float))
    transition = np.asarray(model["transition"], dtype=float)
    if transition.ndim == 0:
        transition = transition.reshape(1, 1)
    if initial.shape != (state_count,) or transition.shape != (state_count, state_count):
        raise ValueError("inconsistent HMM dimensions in {}".format(label))
    _validate_probability_rows(initial.reshape(1, -1), label + " initial")
    _validate_probability_rows(transition, label + " transition")
    for index, state in enumerate(states):
        mean = np.asarray(state["mean"], dtype=float)
        covariance = np.asarray(state["covariance"], dtype=float)
        _assert_finite(mean.ravel(), label + " mean")
        _assert_finite(covariance.ravel(), label + " covariance")
        if mean.shape != (2,) or covariance.shape != (2, 2):
            raise ValueError("invalid Gaussian dimension in {} state {}".format(label, index))
        if np.min(np.linalg.eigvalsh(covariance)) <= 0.0:
            raise ValueError("non-positive covariance in {} state {}".format(label, index))
    return state_count


def _apc_replication(
    formal: Path,
    replication: int,
    mask_entry: Dict[str, Any],
) -> Dict[str, Any]:
    directory = formal / "apc" / "rep_{:02d}".format(replication)
    required = [
        "correspondence.csv",
        "experiment_metadata.json",
        "fit_configurations.json",
        "iteration_trace.csv",
        "labels.csv",
        "method_metrics.csv",
        "participant_paired_metrics.csv",
    ]
    missing = [name for name in required if not (directory / name).exists()]
    if missing:
        raise ValueError("APC replication {} missing {}".format(replication, missing))
    metadata = json.loads((directory / "experiment_metadata.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "fit_configurations.json").read_text(encoding="utf-8"))["Full-C"]
    expected_config = {
        "max_iter": 300,
        "tolerance": 0.001,
        "initial_hmm_iterations": 5,
        "source_initialization_rounds": 3,
        "consensus_initialization_restarts": 3,
        "local_variational_iterations": 2,
        "min_covar": 0.0001,
        "random_state": int(mask_entry["fit_seed"]),
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            raise ValueError("APC replication {} config mismatch for {}".format(replication, key))
    mask_path = formal / "masks" / "mask_{:02d}.npz".format(replication)
    if Path(metadata["mask_file"]).resolve() != mask_path.resolve():
        raise ValueError("APC replication {} mask path mismatch".format(replication))
    if int(metadata["fit_seed"]) != int(mask_entry["fit_seed"]):
        raise ValueError("APC replication {} fit seed mismatch".format(replication))
    for field, expected in (
        ("n_subjects", 61),
        ("n_sources", 120),
        ("n_observed_cells", 7311),
        ("n_train_cells", 5849),
        ("n_test_cells", 1462),
    ):
        if int(metadata[field]) != expected:
            raise ValueError("APC replication {} {} mismatch".format(replication, field))
    method_rows = _read_csv(directory / "method_metrics.csv")
    if len(method_rows) != 1:
        raise ValueError("APC replication {} has multiple method rows".format(replication))
    method = method_rows[0]
    if method["method"] != "Full-C" or int(method["converged"]) != 1:
        raise ValueError("APC replication {} failed or did not converge".format(replication))
    numeric_method = [
        field for field in method
        if field not in {"method", "global_cluster_sizes", "mean_reliability"}
    ]
    _assert_finite((method[field] for field in numeric_method), "APC method metrics")
    if method["mean_reliability"].lower() != "nan":
        raise ValueError("APC mean_reliability should be the declared inapplicable NaN")
    participant = _read_csv(directory / "participant_paired_metrics.csv")
    if len(participant) != 61 or len({row["subject_id"] for row in participant}) != 61:
        raise ValueError("APC replication {} participant table mismatch".format(replication))
    _assert_finite((row["full_c_lpd"] for row in participant), "APC participant LPD")
    counts = np.asarray([int(row["n_heldout_fixations"]) for row in participant], dtype=int)
    if np.any(counts <= 0) or int(counts.sum()) != int(metadata["n_test_fixations"]):
        raise ValueError("APC replication {} fixation counts mismatch".format(replication))
    labels = _read_csv(directory / "labels.csv")
    if len(labels) != 61:
        raise ValueError("APC replication {} label rows mismatch".format(replication))
    probabilities = np.asarray(
        [[float(row["global_probability_cluster_0"]), float(row["global_probability_cluster_1"])] for row in labels],
        dtype=float,
    )
    _validate_probability_rows(probabilities, "APC responsibilities")
    correspondence = _read_csv(directory / "correspondence.csv")
    if len(correspondence) != 480:
        raise ValueError("APC replication {} correspondence rows mismatch".format(replication))
    _assert_finite((row["posterior_mean"] for row in correspondence), "APC correspondence")
    correspondence_lookup: Dict[Tuple[str, str], float] = {}
    for row in correspondence:
        key = (row["source"], row["global_cluster"])
        correspondence_lookup[key] = correspondence_lookup.get(key, 0.0) + float(row["posterior_mean"])
    if len(correspondence_lookup) != 240 or not all(abs(value - 1.0) < 1e-8 for value in correspondence_lookup.values()):
        raise ValueError("APC replication {} correspondence normalization mismatch".format(replication))
    trace = _read_csv(directory / "iteration_trace.csv")
    if len(trace) != int(method["iterations"]):
        raise ValueError("APC replication {} trace length mismatch".format(replication))
    for trace_index, row in enumerate(trace):
        # The runner records +inf as the mathematically undefined relative
        # objective change at iteration 1.  It is a documented initialization
        # sentinel rather than a fitted quantity; every other trace value must
        # be finite.
        values = [
            value
            for key, value in row.items()
            if key != "method"
            and not (trace_index == 0 and key == "relative_objective_delta")
        ]
        _assert_finite(values, "APC iteration trace")
        if trace_index == 0 and row["relative_objective_delta"].lower() != "inf":
            raise ValueError("APC replication {} missing the expected iteration-1 relative-delta sentinel".format(replication))
    by_subject = {
        int(row["subject_id"]): {
            "n_heldout_fixations": int(row["n_heldout_fixations"]),
            "lpd": float(row["full_c_lpd"]),
        }
        for row in participant
    }
    label_by_subject = {int(row["subject_id"]): int(row["global_label"]) for row in labels}
    return {
        "participant_equal_lpd": float(np.mean([item["lpd"] for item in by_subject.values()])),
        "pooled_lpd": float(method["parent_lpd_per_fixation"]),
        "cluster_sizes": method["global_cluster_sizes"],
        "mean_max_posterior": float(method["mean_max_global_posterior"]),
        "converged": int(method["converged"]),
        "iterations": int(method["iterations"]),
        "runtime_seconds": float(method["runtime_seconds"]),
        "participant": by_subject,
        "labels": label_by_subject,
        "test_fixations": int(counts.sum()),
    }


def _matlab_replication(
    formal: Path,
    replication: int,
    mask_entry: Dict[str, Any],
    evaluation_metrics: Dict[int, Dict[str, str]],
    evaluation_participants: Dict[int, Dict[int, Dict[str, Any]]],
    evaluation_labels: Dict[int, Dict[int, int]],
) -> Dict[str, Any]:
    input_path = formal / "matlab_inputs" / "peter__rep{:02d}.json".format(replication)
    output_path = formal / "matlab_outputs" / "peter__rep{:02d}.json".format(replication)
    input_payload = json.loads(input_path.read_text(encoding="utf-8"))
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if input_payload.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("MATLAB replication {} protocol_id mismatch".format(replication))
    required_equal = {
        "scenario": "Peter complete-cell holdout",
        "replication": replication,
        "seed": int(mask_entry["fit_seed"]),
    }
    for key, expected in required_equal.items():
        if input_payload.get(key) != expected or payload.get(key) != expected:
            raise ValueError("MATLAB replication {} {} mismatch".format(replication, key))
    if int(input_payload["n_observed_cells"]) != 5849 or len(input_payload["trials"]) != 5849:
        raise ValueError("MATLAB replication {} training-cell count mismatch".format(replication))
    if input_payload["mask_sha256"] != mask_entry["sha256"]:
        raise ValueError("MATLAB replication {} mask hash mismatch".format(replication))
    if not payload.get("success", False):
        raise ValueError("MATLAB replication {} unsuccessful".format(replication))
    if payload.get("backend") != "MATLAB v0.80 vbhmm_learn_batch + vbhem_cocluster":
        raise ValueError("MATLAB replication {} backend mismatch".format(replication))
    if payload.get("final_estimator") != "vbhem_cocluster":
        raise ValueError("MATLAB replication {} final estimator mismatch".format(replication))
    if int(payload.get("individual_trials", -1)) != 100 or int(payload.get("vbhem_trials", -1)) != 50:
        raise ValueError("MATLAB replication {} trial budget mismatch".format(replication))
    q_global = np.asarray(payload["global_responsibilities"], dtype=float)
    if q_global.shape != (61, 2):
        raise ValueError("MATLAB replication {} responsibility shape mismatch".format(replication))
    _validate_probability_rows(q_global, "MATLAB responsibilities")
    models = payload["models"]
    if len(models) != 240:
        raise ValueError("MATLAB replication {} model count mismatch".format(replication))
    seen = set()
    fitted_counts = np.zeros((120, 2), dtype=int)
    for model in models:
        source = int(model["source"])
        cluster = int(model["cluster"])
        key = (source, cluster)
        if key in seen or source not in range(120) or cluster not in range(2):
            raise ValueError("MATLAB replication {} duplicate/invalid group HMM".format(replication))
        seen.add(key)
        fitted_counts[source, cluster] = _validate_hmm(model, "replication {} source {} cluster {}".format(replication, source, cluster))
    if seen != {(source, cluster) for source in range(120) for cluster in range(2)}:
        raise ValueError("MATLAB replication {} incomplete 120x2 HMM grid".format(replication))
    declared_counts = np.asarray(payload["fitted_group_state_counts"], dtype=int)
    if declared_counts.shape != (120, 2) or not np.array_equal(declared_counts, fitted_counts):
        raise ValueError("MATLAB replication {} fitted-state audit mismatch".format(replication))
    if np.min(fitted_counts) < 1 or np.max(fitted_counts) > 3:
        raise ValueError("MATLAB replication {} invalid group state count".format(replication))
    numeric = [
        payload.get("objective"),
        payload.get("runtime_seconds"),
        payload.get("individual_runtime_seconds"),
        payload.get("vbhem_runtime_seconds"),
    ]
    _assert_finite(numeric, "MATLAB fit summary")
    metric = evaluation_metrics[replication]
    participant = evaluation_participants[replication]
    labels = evaluation_labels[replication]
    if int(metric["success"]) != 1:
        raise ValueError("MATLAB replication {} evaluation unsuccessful".format(replication))
    if len(participant) != 61 or len(labels) != 61:
        raise ValueError("MATLAB replication {} evaluation row mismatch".format(replication))
    _assert_finite((row["lpd"] for row in participant.values()), "MATLAB participant LPD")
    counts = np.asarray([row["n_heldout_fixations"] for row in participant.values()], dtype=int)
    if np.any(counts <= 0):
        raise ValueError("MATLAB replication {} has empty participant score".format(replication))
    return {
        "participant_equal_lpd": float(metric["participant_equal_lpd_per_fixation"]),
        "pooled_lpd": float(metric["pooled_lpd_per_fixation"]),
        "cluster_sizes": metric["cluster_sizes"],
        "mean_max_posterior": float(metric["mean_max_global_posterior"]),
        "converged": int(metric["converged"]),
        "iterations": int(metric["iterations"]),
        "objective": float(metric["objective"]),
        "runtime_seconds": float(metric["runtime_seconds"]),
        "individual_state_pruning_rate": float(metric["individual_state_pruning_rate"]),
        "group_state_pruning_rate": float(metric["group_state_pruning_rate"]),
        "group_models_pruned": int(np.sum(fitted_counts < 3)),
        "group_states_pruned": int(np.sum(3 - fitted_counts)),
        "group_state_min": int(np.min(fitted_counts)),
        "group_state_max": int(np.max(fitted_counts)),
        "participant": participant,
        "labels": labels,
        "test_fixations": int(counts.sum()),
    }


def _evaluation_tables(formal: Path) -> Tuple[Dict[int, Dict[str, str]], Dict[int, Dict[int, Dict[str, Any]]], Dict[int, Dict[int, int]]]:
    evaluation = formal / "matlab_evaluation"
    metrics_rows = _read_csv(evaluation / "method_metrics.csv")
    participant_rows = _read_csv(evaluation / "participant_metrics.csv")
    label_rows = _read_csv(evaluation / "labels.csv")
    metrics = {int(row["replication"]): row for row in metrics_rows}
    participants: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for row in participant_rows:
        replication = int(row["replication"])
        participants.setdefault(replication, {})[int(row["subject_id"])] = {
            "n_heldout_fixations": int(row["n_heldout_fixations"]),
            "lpd": float(row["matlab_vbhem_lpd"]),
        }
    labels: Dict[int, Dict[int, int]] = {}
    for row in label_rows:
        replication = int(row["replication"])
        probabilities = np.asarray(
            [float(row["probability_cluster_0"]), float(row["probability_cluster_1"])],
            dtype=float,
        )
        _validate_probability_rows(probabilities.reshape(1, -1), "evaluated MATLAB responsibilities")
        labels.setdefault(replication, {})[int(row["subject_id"])] = int(row["global_label"])
    if set(metrics) != set(range(1, 11)) or set(participants) != set(range(1, 11)) or set(labels) != set(range(1, 11)):
        raise ValueError("MATLAB evaluation is incomplete")
    return metrics, participants, labels


def _mask_audit(formal: Path, manifest: Dict[str, Any]) -> None:
    for entry in manifest["mask_entries"]:
        replication = int(entry["replication"])
        path = formal / "masks" / "mask_{:02d}.npz".format(replication)
        if _sha256(path) != entry["sha256"]:
            raise ValueError("mask {} hash mismatch".format(replication))
        with np.load(path) as archive:
            mask = np.asarray(archive["mask"], dtype=bool)
            fit_seed = int(np.asarray(archive["fit_seed"]).item())
            mask_seed = int(np.asarray(archive["mask_seed"]).item())
        if mask.shape != (120, 61) or int(mask.sum()) != 1462:
            raise ValueError("mask {} dimensions/count mismatch".format(replication))
        if fit_seed != int(entry["fit_seed"]) or mask_seed != int(entry["mask_seed"]):
            raise ValueError("mask {} seed mismatch".format(replication))
        if int(entry["train_cells"]) != 5849 or int(entry["test_cells"]) != 1462:
            raise ValueError("manifest mask {} cell counts mismatch".format(replication))


def _source_hash_audit(manifest: Dict[str, Any]) -> None:
    for path_text, expected in manifest["source_hashes"].items():
        path = Path(path_text)
        if not path.exists() or _sha256(path) != expected:
            raise ValueError("frozen source hash mismatch: {}".format(path))



def _summary_rows(replication_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for index, endpoint in enumerate(("primary", "secondary")):
        apc_field = "apc_participant_equal_lpd" if endpoint == "primary" else "apc_pooled_lpd"
        matlab_field = "matlab_participant_equal_lpd" if endpoint == "primary" else "matlab_pooled_lpd"
        difference_field = "primary_difference" if endpoint == "primary" else "secondary_difference"
        apc = np.asarray([row[apc_field] for row in replication_rows], dtype=float)
        matlab = np.asarray([row[matlab_field] for row in replication_rows], dtype=float)
        difference = np.asarray([row[difference_field] for row in replication_rows], dtype=float)
        ci_low, ci_high = _bootstrap_mean_ci(difference, ANALYSIS_SEED + index)
        wins = int(np.sum(difference > 0))
        losses = int(np.sum(difference < 0))
        rows.append(
            {
                "endpoint": endpoint,
                "definition": "participant-equal held-out LPD/fixation" if endpoint == "primary" else "pooled held-out LPD/fixation",
                "n_paired_replications": len(difference),
                "apc_mean": float(apc.mean()),
                "apc_sd": float(apc.std(ddof=1)),
                "matlab_vbhem_mean": float(matlab.mean()),
                "matlab_vbhem_sd": float(matlab.std(ddof=1)),
                "mean_difference": float(difference.mean()),
                "ci_low": ci_low,
                "ci_high": ci_high,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": ANALYSIS_SEED + index,
                "apc_wins": wins,
                "matlab_vbhem_wins": losses,
                "ties": int(np.sum(difference == 0)),
                "exact_sign_p": _exact_sign_p(wins, losses),
            }
        )
    return rows


def _stability_rows(
    apc_labels: Dict[int, Dict[int, int]],
    matlab_labels: Dict[int, Dict[int, int]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    subjects = sorted(apc_labels[1])
    pair_rows: List[Dict[str, Any]] = []
    groups: List[Dict[str, Any]] = []
    for method, lookup in ((APC_LABEL, apc_labels), (VBHEM_LABEL, matlab_labels)):
        values: List[float] = []
        agreements: List[float] = []
        for first, second in combinations(range(1, 11), 2):
            first_labels = np.asarray([lookup[first][subject] for subject in subjects], dtype=int)
            second_labels = np.asarray([lookup[second][subject] for subject in subjects], dtype=int)
            ari = _adjusted_rand_index(first_labels, second_labels)
            agreement = _best_binary_agreement(first_labels, second_labels)
            values.append(ari)
            agreements.append(agreement)
            pair_rows.append(
                {
                    "comparison": method + " within-method cross-mask",
                    "replication_a": first,
                    "replication_b": second,
                    "ari": ari,
                    "best_label_aligned_agreement": agreement,
                }
            )
        groups.append({"label": method + "\nacross masks", "values": values})
    same_mask_values: List[float] = []
    same_mask_agreements: List[float] = []
    for replication in range(1, 11):
        first_labels = np.asarray([apc_labels[replication][subject] for subject in subjects], dtype=int)
        second_labels = np.asarray([matlab_labels[replication][subject] for subject in subjects], dtype=int)
        ari = _adjusted_rand_index(first_labels, second_labels)
        agreement = _best_binary_agreement(first_labels, second_labels)
        same_mask_values.append(ari)
        same_mask_agreements.append(agreement)
        pair_rows.append(
            {
                "comparison": "same-mask cross-method",
                "replication_a": replication,
                "replication_b": replication,
                "ari": ari,
                "best_label_aligned_agreement": agreement,
            }
        )
    groups.append({"label": "Same-mask\ncross-method", "values": same_mask_values})
    summary_rows: List[Dict[str, Any]] = []
    for group in groups:
        values = np.asarray(group["values"], dtype=float)
        comparison = group["label"].replace("\n", " ")
        matching = [row for row in pair_rows if (
            (comparison.startswith(APC_LABEL) and row["comparison"].startswith(APC_LABEL))
            or (comparison.startswith(VBHEM_LABEL) and row["comparison"].startswith(VBHEM_LABEL))
            or (comparison.startswith("Same-mask") and row["comparison"] == "same-mask cross-method")
        )]
        agreements = np.asarray([row["best_label_aligned_agreement"] for row in matching], dtype=float)
        summary_rows.append(
            {
                "comparison": comparison,
                "n_pairs": len(values),
                "mean_ari": float(values.mean()),
                "median_ari": float(np.median(values)),
                "q1_ari": float(np.percentile(values, 25)),
                "q3_ari": float(np.percentile(values, 75)),
                "min_ari": float(values.min()),
                "max_ari": float(values.max()),
                "mean_best_label_aligned_agreement": float(agreements.mean()),
            }
        )
    return pair_rows, summary_rows, groups



def build(formal: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = formal / "formal_protocol_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("protocol id mismatch")
    if int(manifest["participants"]) != 61 or int(manifest["sources"]) != 120 or int(manifest["observed_cells"]) != 7311:
        raise ValueError("frozen dataset dimensions mismatch")
    _mask_audit(formal, manifest)
    _source_hash_audit(manifest)
    evaluation_metrics, evaluation_participants, evaluation_labels = _evaluation_tables(formal)
    mask_lookup = {int(entry["replication"]): entry for entry in manifest["mask_entries"]}
    replication_rows: List[Dict[str, Any]] = []
    participant_rows: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []
    apc_labels: Dict[int, Dict[int, int]] = {}
    matlab_labels: Dict[int, Dict[int, int]] = {}
    for replication in range(1, 11):
        apc = _apc_replication(formal, replication, mask_lookup[replication])
        matlab = _matlab_replication(
            formal,
            replication,
            mask_lookup[replication],
            evaluation_metrics,
            evaluation_participants,
            evaluation_labels,
        )
        if apc["test_fixations"] != matlab["test_fixations"]:
            raise ValueError("replication {} total fixation denominator mismatch".format(replication))
        if set(apc["participant"]) != set(matlab["participant"]):
            raise ValueError("replication {} participant ids mismatch".format(replication))
        for subject in sorted(apc["participant"]):
            apc_row = apc["participant"][subject]
            matlab_row = matlab["participant"][subject]
            if apc_row["n_heldout_fixations"] != matlab_row["n_heldout_fixations"]:
                raise ValueError("replication {} subject {} fixation denominator mismatch".format(replication, subject))
            participant_rows.append(
                {
                    "replication": replication,
                    "subject_id": subject,
                    "n_heldout_fixations": apc_row["n_heldout_fixations"],
                    "apc_lpd": apc_row["lpd"],
                    "matlab_vbhem_lpd": matlab_row["lpd"],
                    "apc_minus_matlab_vbhem_lpd": apc_row["lpd"] - matlab_row["lpd"],
                }
            )
        replication_rows.append(
            {
                "replication": replication,
                "mask_seed": int(mask_lookup[replication]["mask_seed"]),
                "fit_seed": int(mask_lookup[replication]["fit_seed"]),
                "train_cells": 5849,
                "test_cells": 1462,
                "test_fixations": apc["test_fixations"],
                "apc_participant_equal_lpd": apc["participant_equal_lpd"],
                "matlab_participant_equal_lpd": matlab["participant_equal_lpd"],
                "primary_difference": apc["participant_equal_lpd"] - matlab["participant_equal_lpd"],
                "apc_pooled_lpd": apc["pooled_lpd"],
                "matlab_pooled_lpd": matlab["pooled_lpd"],
                "secondary_difference": apc["pooled_lpd"] - matlab["pooled_lpd"],
                "apc_cluster_sizes": apc["cluster_sizes"],
                "matlab_cluster_sizes": matlab["cluster_sizes"],
                "apc_mean_max_posterior": apc["mean_max_posterior"],
                "matlab_mean_max_posterior": matlab["mean_max_posterior"],
                "apc_converged": apc["converged"],
                "matlab_converged": matlab["converged"],
                "apc_iterations": apc["iterations"],
                "matlab_iterations": matlab["iterations"],
                "apc_runtime_seconds": apc["runtime_seconds"],
                "matlab_runtime_seconds": matlab["runtime_seconds"],
                "matlab_group_models_pruned": matlab["group_models_pruned"],
                "matlab_group_states_pruned": matlab["group_states_pruned"],
                "matlab_group_state_min": matlab["group_state_min"],
                "matlab_group_state_max": matlab["group_state_max"],
                "matlab_group_state_pruning_rate": matlab["group_state_pruning_rate"],
                "matlab_individual_state_pruning_rate": matlab["individual_state_pruning_rate"],
            }
        )
        audit_rows.append(
            {
                "replication": replication,
                "mask_sha256": mask_lookup[replication]["sha256"],
                "observed_cells": 7311,
                "train_cells": 5849,
                "test_cells": 1462,
                "test_fixations": apc["test_fixations"],
                "fixation_denominators_identical": 1,
                "apc_converged": apc["converged"],
                "apc_iterations": apc["iterations"],
                "matlab_converged": matlab["converged"],
                "matlab_iterations": matlab["iterations"],
                "matlab_complete_120x2_group_hmms": 1,
                "matlab_group_models_pruned": matlab["group_models_pruned"],
                "matlab_group_states_pruned": matlab["group_states_pruned"],
                "matlab_group_state_min": matlab["group_state_min"],
                "matlab_group_state_max": matlab["group_state_max"],
                "all_numeric_values_finite": 1,
            }
        )
        apc_labels[replication] = apc["labels"]
        matlab_labels[replication] = matlab["labels"]
    endpoint_rows = _summary_rows(replication_rows)
    stability_pairs, stability_summary, stability_groups = _stability_rows(apc_labels, matlab_labels)

    _write_csv(output/"paired_replication_results.csv", replication_rows)
    _write_csv(output/"endpoint_summary.csv",endpoint_rows)
    _write_csv(output/"label_stability_pairs.csv",stability_pairs)
    _write_csv(output/"label_stability_summary.csv",stability_summary)
    _write_csv(output/"convergence_pruning_audit.csv",audit_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args = parser.parse_args()
    build(args.formal_dir.resolve(),args.output_dir.resolve())
