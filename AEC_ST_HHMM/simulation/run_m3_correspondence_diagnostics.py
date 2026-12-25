"""Audit archived M0--M3 results and isolate the correspondence layer.

This command never fits an HMM.  It (i) verifies and re-summarises archived
replication rows, (ii) regenerates the frozen T3 datasets to recover the true
G/Z labels, (iii) performs conjugate known-label recovery, and (iv) fits an
independent categorical latent-class reference with Z observed and G latent.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..evaluation import adjusted_rand_index
from ..model.inference import _normalize_data
from ..model.variational_inference import _hash_array_collection
from .run_nested_correspondence_ablation import _make_scenario, TRUTH_BASE_SEED


MODELS = ("M0", "M1", "M2", "M3")
METRICS = ("global_ari", "source_ari", "test_pll", "c_mae")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty file: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _bootstrap_ci(values: np.ndarray, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    estimates = np.empty(samples)
    chunk = max(1, min(5000, 2_000_000 // len(values)))
    for start in range(0, samples, chunk):
        stop = min(samples, start + chunk)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        estimates[start:stop] = values[indices].mean(axis=1)
    return tuple(map(float, np.quantile(estimates, [0.025, 0.975])))


def _paired_recompute(
    rows: list[dict[str, str]], bootstrap: int, seed: int, study: str
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    scenarios = sorted({row["scenario"] for row in rows})
    for scenario_index, scenario in enumerate(scenarios):
        subset = [row for row in rows if row["scenario"] == scenario]
        lookup = {(int(row["rep"]), row["model"]): row for row in subset}
        reps = sorted({int(row["rep"]) for row in subset})
        for contrast_index, (contrast, left, right) in enumerate(
            (("M3-M1", "M3", "M1"), ("M3-M2", "M3", "M2"))
        ):
            for metric_index, metric in enumerate(METRICS):
                differences = []
                planned = 0
                for rep in reps:
                    if (rep, left) not in lookup or (rep, right) not in lookup:
                        continue
                    planned += 1
                    a, b = lookup[(rep, left)], lookup[(rep, right)]
                    if a["status"] != "success" or b["status"] != "success":
                        continue
                    try:
                        av, bv = float(a[metric]), float(b[metric])
                    except (TypeError, ValueError):
                        continue
                    if not (np.isfinite(av) and np.isfinite(bv)):
                        continue
                    differences.append((bv - av) if metric == "c_mae" else (av - bv))
                values = np.asarray(differences)
                derived_seed = seed + 1000 * scenario_index + 100 * contrast_index + metric_index
                low, high = _bootstrap_ci(values, bootstrap, derived_seed)
                tolerance = 1e-12
                output.append(
                    {
                        "study": study,
                        "scenario": scenario,
                        "contrast": contrast,
                        "metric": metric,
                        "orientation": "right_minus_left; positive favors left" if metric == "c_mae" else "left_minus_right; positive favors left",
                        "n_planned_pairs": planned,
                        "n_evaluable_pairs": len(values),
                        "mean_difference": float(values.mean()),
                        "mcse": float(values.std(ddof=1) / math.sqrt(len(values))),
                        "bootstrap_ci_low": low,
                        "bootstrap_ci_high": high,
                        "positive": int(np.sum(values > tolerance)),
                        "ties": int(np.sum(np.abs(values) <= tolerance)),
                        "negative": int(np.sum(values < -tolerance)),
                        "bootstrap_samples": bootstrap,
                        "bootstrap_seed": derived_seed,
                    }
                )
    return output


def _status_audit(rows: list[dict[str, str]], study: str) -> list[dict[str, object]]:
    output = []
    for scenario in sorted({row["scenario"] for row in rows}):
        for model in MODELS:
            group = [r for r in rows if r["scenario"] == scenario and r["model"] == model]
            output.append(
                {
                    "study": study,
                    "scenario": scenario,
                    "model": model,
                    "n_rows": len(group),
                    "n_numeric_failures": sum(r["status"] != "success" for r in group),
                    "n_valid_converged": sum(r["status"] == "success" and int(r["converged"]) == 1 for r in group),
                    "n_valid_nonconverged": sum(r["status"] == "success" and int(r["converged"]) == 0 for r in group),
                    "unique_data_checksums": len({r["data_checksum"] for r in group}),
                }
            )
    return output


def _posterior_means_known_labels(
    g: np.ndarray, z: np.ndarray, observed: np.ndarray, k: int
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    s, n = z.shape
    counts = np.zeros((s, k, k))
    row_counts = np.zeros((s, k))
    for source in range(s):
        for subject in range(n):
            if observed[source, subject]:
                counts[source, g[subject], z[source, subject]] += 1.0
                row_counts[source, g[subject]] += 1.0
    output = {"M0": np.repeat(np.eye(k)[None], s, axis=0)}
    m1 = np.empty((s, k, k))
    for source in range(s):
        diagonal = sum(counts[source, row, row] for row in range(k))
        total = counts[source].sum()
        rho = (3.0 + diagonal) / (4.0 + total)
        m1[source].fill((1.0 - rho) / (k - 1))
        np.fill_diagonal(m1[source], rho)
    output["M1"] = m1
    m2 = np.empty((s, k, k))
    for source in range(s):
        for row in range(k):
            diagonal = counts[source, row, row]
            total = counts[source, row].sum()
            rho = (3.0 + diagonal) / (4.0 + total)
            m2[source, row].fill((1.0 - rho) / (k - 1))
            m2[source, row, row] = rho
    output["M2"] = m2
    prior = np.full((s, k, k), 0.5)
    for source in range(s):
        np.fill_diagonal(prior[source], 3.0)
    alpha = prior + counts
    output["M3"] = alpha / alpha.sum(axis=2, keepdims=True)
    return output, row_counts


def _mae_parts(estimate: np.ndarray, truth: np.ndarray) -> tuple[float, float, float]:
    diagonal = np.eye(truth.shape[1], dtype=bool)[None]
    diagonal = np.broadcast_to(diagonal, truth.shape)
    error = np.abs(estimate - truth)
    return float(error.mean()), float(error[diagonal].mean()), float(error[~diagonal].mean())


def _fast_digamma(x: np.ndarray | float) -> np.ndarray:
    work = np.asarray(x, dtype=float).copy()
    out = np.zeros_like(work)
    mask = work < 8.0
    while np.any(mask):
        out[mask] -= 1.0 / work[mask]
        work[mask] += 1.0
        mask = work < 8.0
    inv = 1.0 / work
    inv2 = inv * inv
    return out + np.log(work) - 0.5 * inv - inv2 * (1 / 12 - inv2 * (1 / 120 - inv2 / 252))


def _elog(parameters: np.ndarray) -> np.ndarray:
    return _fast_digamma(parameters) - _fast_digamma(parameters.sum(axis=-1))[..., None]


def _dirichlet_kl(alpha: np.ndarray, prior: np.ndarray) -> float:
    alpha = np.asarray(alpha, dtype=float)
    prior = np.asarray(prior, dtype=float)
    value = math.lgamma(float(alpha.sum())) - sum(math.lgamma(float(x)) for x in alpha)
    value -= math.lgamma(float(prior.sum())) - sum(math.lgamma(float(x)) for x in prior)
    value += float(np.sum((alpha - prior) * (_fast_digamma(alpha) - _fast_digamma(alpha.sum()))))
    return value


def _c_from_counts(mode: str, counts: np.ndarray, regularized: bool) -> np.ndarray:
    s, k, _ = counts.shape
    if mode == "M0":
        return np.repeat(np.eye(k)[None], s, axis=0)
    if mode == "M1":
        result = np.empty_like(counts)
        for source in range(s):
            diag = np.trace(counts[source]) + (3.0 if regularized else 0.0)
            off = counts[source].sum() - np.trace(counts[source]) + (1.0 if regularized else 0.0)
            rho = diag / max(diag + off, 1e-15)
            result[source].fill((1.0 - rho) / (k - 1))
            np.fill_diagonal(result[source], rho)
        return result
    if mode == "M2":
        result = np.empty_like(counts)
        for source in range(s):
            for row in range(k):
                diag = counts[source, row, row] + (3.0 if regularized else 0.0)
                off = counts[source, row].sum() - counts[source, row, row] + (1.0 if regularized else 0.0)
                rho = diag / max(diag + off, 1e-15)
                result[source, row].fill((1.0 - rho) / (k - 1))
                result[source, row, row] = rho
        return result
    prior = np.full_like(counts, 0.5) if regularized else np.zeros_like(counts)
    if regularized:
        for source in range(s):
            np.fill_diagonal(prior[source], 3.0)
    alpha = counts + prior
    return alpha / np.maximum(alpha.sum(axis=2, keepdims=True), 1e-15)


def _observed_loglik(z: np.ndarray, observed: np.ndarray, omega: np.ndarray, c: np.ndarray) -> float:
    total = 0.0
    eps = 1e-300
    for subject in range(z.shape[1]):
        log_terms = np.log(np.maximum(omega, eps))
        for source in range(z.shape[0]):
            if observed[source, subject]:
                log_terms += np.log(np.maximum(c[source, :, z[source, subject]], eps))
        maximum = float(log_terms.max())
        total += maximum + math.log(float(np.exp(log_terms - maximum).sum()))
    return total


def _responsibilities(z: np.ndarray, observed: np.ndarray, log_omega: np.ndarray, log_c: np.ndarray) -> tuple[np.ndarray, float]:
    n, k = z.shape[1], len(log_omega)
    q = np.empty((n, k))
    normalization = 0.0
    for subject in range(n):
        values = log_omega.copy()
        for source in range(z.shape[0]):
            if observed[source, subject]:
                values += log_c[source, :, z[source, subject]]
        maximum = float(values.max())
        log_z = maximum + math.log(float(np.exp(values - maximum).sum()))
        q[subject] = np.exp(values - log_z)
        normalization += log_z
    return q, normalization


def _soft_counts(q: np.ndarray, z: np.ndarray, observed: np.ndarray) -> np.ndarray:
    s, n = z.shape
    k = q.shape[1]
    counts = np.zeros((s, k, k))
    for source in range(s):
        for subject in range(n):
            if observed[source, subject]:
                counts[source, :, z[source, subject]] += q[subject]
    return counts


def _fit_latent_mle(
    mode: str,
    z: np.ndarray,
    observed: np.ndarray,
    seed: int,
    embedded: tuple[np.ndarray, np.ndarray] | None = None,
    restarts: int = 12,
) -> dict[str, object]:
    n, k = z.shape[1], int(z.max()) + 1
    rng = np.random.default_rng(seed)
    initial_q = [rng.dirichlet(np.ones(k), size=n) for _ in range(restarts)]
    embedded_start_ll = float("nan")
    if embedded is not None:
        omega0, c0 = embedded
        q0, _ = _responsibilities(z, observed, np.log(np.maximum(omega0, 1e-300)), np.log(np.maximum(c0, 1e-300)))
        initial_q.insert(0, q0)
        embedded_start_ll = _observed_loglik(z, observed, omega0, c0)
    best = None
    for q in initial_q:
        previous = -np.inf
        for iteration in range(1, 501):
            omega = np.maximum(q.sum(axis=0), 1e-10)
            omega /= omega.sum()
            counts = _soft_counts(q, z, observed)
            c = np.maximum(_c_from_counts(mode, counts, False), 1e-12)
            c /= c.sum(axis=2, keepdims=True)
            q, _ = _responsibilities(z, observed, np.log(omega), np.log(c))
            likelihood = _observed_loglik(z, observed, omega, c)
            if likelihood + 1e-9 < previous:
                raise RuntimeError("independent MLE EM decreased observed likelihood")
            if abs(likelihood - previous) <= 1e-10 * (1.0 + abs(previous)):
                break
            previous = likelihood
        candidate = {"omega": omega, "C": c, "q": q, "objective": likelihood, "iterations": iteration}
        if best is None or likelihood > best["objective"]:
            best = candidate
    assert best is not None
    best["embedded_start_loglik"] = embedded_start_ll
    return best


def _fit_latent_vb(mode: str, z: np.ndarray, observed: np.ndarray, seed: int, restarts: int = 8) -> dict[str, object]:
    n, k = z.shape[1], int(z.max()) + 1
    s = z.shape[0]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        q = rng.dirichlet(np.ones(k), size=n)
        previous = -np.inf
        for iteration in range(1, 501):
            omega_prior = np.full(k, 1.0 / k)
            omega_alpha = omega_prior + q.sum(axis=0)
            counts = _soft_counts(q, z, observed)
            correspondence_kl = 0.0
            if mode == "M1":
                beta = np.empty((s, 2))
                for source in range(s):
                    diagonal = np.trace(counts[source])
                    beta[source] = [3.0 + diagonal, 1.0 + counts[source].sum() - diagonal]
                    correspondence_kl += _dirichlet_kl(beta[source], np.asarray([3.0, 1.0]))
                elog_c = np.empty((s, k, k))
                for source in range(s):
                    diagonal = _fast_digamma(beta[source, 0]) - _fast_digamma(beta[source].sum())
                    off = _fast_digamma(beta[source, 1]) - _fast_digamma(beta[source].sum()) - math.log(k - 1)
                    elog_c[source].fill(float(off))
                    np.fill_diagonal(elog_c[source], float(diagonal))
            elif mode == "M2":
                beta = np.empty((s, k, 2))
                elog_c = np.empty((s, k, k))
                for source in range(s):
                    for row in range(k):
                        diagonal_count = counts[source, row, row]
                        beta[source, row] = [3.0 + diagonal_count, 1.0 + counts[source, row].sum() - diagonal_count]
                        correspondence_kl += _dirichlet_kl(beta[source, row], np.asarray([3.0, 1.0]))
                        diagonal = _fast_digamma(beta[source, row, 0]) - _fast_digamma(beta[source, row].sum())
                        off = _fast_digamma(beta[source, row, 1]) - _fast_digamma(beta[source, row].sum()) - math.log(k - 1)
                        elog_c[source, row].fill(float(off))
                        elog_c[source, row, row] = float(diagonal)
            else:
                alpha = np.full((s, k, k), 0.5)
                for source in range(s):
                    np.fill_diagonal(alpha[source], 3.0)
                alpha += counts
                elog_c = _elog(alpha)
                for source in range(s):
                    for row in range(k):
                        prior_row = np.full(k, 0.5)
                        prior_row[row] = 3.0
                        correspondence_kl += _dirichlet_kl(alpha[source, row], prior_row)
            q, normalization = _responsibilities(z, observed, _elog(omega_alpha), elog_c)
            objective = normalization - _dirichlet_kl(omega_alpha, omega_prior) - correspondence_kl
            if abs(objective - previous) <= 1e-10 * (1.0 + abs(previous)):
                break
            previous = objective
        omega_alpha = np.full(k, 1.0 / k) + q.sum(axis=0)
        c = _c_from_counts(mode, _soft_counts(q, z, observed), True)
        omega = omega_alpha / omega_alpha.sum()
        observed_ll = _observed_loglik(z, observed, omega, c)
        candidate = {"omega": omega, "C": c, "q": q, "objective": objective, "observed_loglik": observed_ll, "iterations": iteration}
        if best is None or objective > best["objective"]:
            best = candidate
    assert best is not None
    return best


def _best_row_alignment(estimate: np.ndarray, truth: np.ndarray) -> np.ndarray:
    k = truth.shape[1]
    best, best_error = estimate, float("inf")
    for order in itertools.permutations(range(k)):
        candidate = estimate[:, order, :]
        error = float(np.abs(candidate - truth).mean())
        if error < best_error:
            best, best_error = candidate, error
    return best


def _t3_structure(truth: np.ndarray) -> dict[str, object]:
    s, k, _ = truth.shape
    equal_source = np.empty_like(truth)
    equal_row = np.empty_like(truth)
    for source in range(s):
        rho = float(np.diagonal(truth[source]).mean())
        equal_source[source].fill((1.0 - rho) / (k - 1))
        np.fill_diagonal(equal_source[source], rho)
        for row in range(k):
            rho_row = truth[source, row, row]
            equal_row[source, row].fill((1.0 - rho_row) / (k - 1))
            equal_row[source, row, row] = rho_row
    off_ratios = []
    for source in range(s):
        for row in range(k):
            off = np.delete(truth[source, row], row)
            off_ratios.append(float(off.max() / off.min()))
    return {
        "truth": truth.tolist(),
        "diagonal_min": float(np.diagonal(truth, axis1=1, axis2=2).min()),
        "diagonal_max": float(np.diagonal(truth, axis1=1, axis2=2).max()),
        "offdiagonal_max_to_min_ratio_min": min(off_ratios),
        "offdiagonal_max_to_min_ratio_max": max(off_ratios),
        "mae_to_best_M1_projection": float(np.abs(truth - equal_source).mean()),
        "mae_to_best_M2_projection": float(np.abs(truth - equal_row).mean()),
    }


def run(args: argparse.Namespace) -> list[Path]:
    archive = Path(args.archive).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_dir = archive / "results"
    existing_path = result_dir / "nested_correspondence_replications.csv"
    truth_path = result_dir / "nested_truth_replications.csv"
    manifest_path = archive / "nested_correspondence_final_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hash = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    hash_audit = []
    for relative, path in (("results/nested_correspondence_replications.csv", existing_path), ("results/nested_truth_replications.csv", truth_path)):
        actual = _sha256(path)
        hash_audit.append({"path": relative, "expected_sha256": expected_hash.get(relative, ""), "actual_sha256": actual, "match": actual == expected_hash.get(relative)})

    existing_rows, truth_rows = _read_csv(existing_path), _read_csv(truth_path)
    pairing_mismatches: list[dict[str, object]] = []
    for study_name, source_rows in (("existing", existing_rows), ("truth", truth_rows)):
        for scenario in sorted({row["scenario"] for row in source_rows}):
            reps = sorted({int(row["rep"]) for row in source_rows if row["scenario"] == scenario})
            for rep in reps:
                group = [row for row in source_rows if row["scenario"] == scenario and int(row["rep"]) == rep]
                for field in ("data_checksum", "parent_hmm_checksum", "qG_checksum", "q_source_checksum", "local_model_checksum", "fit_seed_checksum"):
                    values = {row[field] for row in group}
                    if len(values) != 1:
                        pairing_mismatches.append({"study": study_name, "scenario": scenario, "rep": rep, "field": field, "values": sorted(values)})
                adaptive_initial = {row["initial_expected_C_checksum"] for row in group if row["model"] in {"M1", "M2", "M3"}}
                if len(adaptive_initial) != 1:
                    pairing_mismatches.append({"study": study_name, "scenario": scenario, "rep": rep, "field": "initial_expected_C_checksum_M1_M2_M3", "values": sorted(adaptive_initial)})
    paired = _paired_recompute(existing_rows, args.bootstrap_samples, args.seed, "existing")
    paired += _paired_recompute(truth_rows, args.bootstrap_samples, args.seed + 1, "truth")
    statuses = _status_audit(existing_rows, "existing") + _status_audit(truth_rows, "truth")
    _write_csv(output / "existing_results_paired_recomputed.csv", paired)
    _write_csv(output / "existing_results_status_audit.csv", statuses)

    archived_t3 = {(int(row["rep"]), row["model"]): row for row in truth_rows if row["scenario"] == "T3"}
    known_rows: list[dict[str, object]] = []
    latent_rows: list[dict[str, object]] = []
    data_hash_mismatches = []
    m0_incompatible_subjects = 0
    m0_total_subjects = 0
    for rep in range(1, args.reps + 1):
        seed = TRUTH_BASE_SEED + rep
        scenario = _make_scenario("truth", "T3", seed, args.subjects, 4, 3, 2, 2)
        normalized_data, normalized_availability, _ = _normalize_data(
            scenario.train_data
        )
        current_hash = _hash_array_collection(
            (normalized_data, normalized_availability)
        )
        archived_hashes = {archived_t3[(rep, model)]["data_checksum"] for model in MODELS if (rep, model) in archived_t3}
        if archived_hashes != {current_hash}:
            data_hash_mismatches.append({"rep": rep, "seed": seed, "current": current_hash, "archived": sorted(archived_hashes)})
        estimates, row_counts = _posterior_means_known_labels(scenario.global_labels, scenario.source_labels, scenario.availability, 3)
        truth = scenario.true_correspondence_matrices
        for subject in range(args.subjects):
            observed_labels = [int(scenario.source_labels[source, subject]) for source in range(4) if scenario.availability[source, subject]]
            m0_total_subjects += 1
            m0_incompatible_subjects += int(len(set(observed_labels)) > 1)
        for mode, estimate in estimates.items():
            overall, diagonal, off = _mae_parts(estimate, truth)
            known_rows.append({"rep": rep, "seed": seed, "model": mode, "overall_mae": overall, "diagonal_mae": diagonal, "offdiagonal_mae": off, "row_count_min": float(row_counts.min()), "row_count_mean": float(row_counts.mean()), "row_count_max": float(row_counts.max()), "data_checksum": current_hash})

        mle_m1 = _fit_latent_mle("M1", scenario.source_labels, scenario.availability, seed + 100_000)
        fits = {"M1": mle_m1, "M2": _fit_latent_mle("M2", scenario.source_labels, scenario.availability, seed + 200_000)}
        fits["M3"] = _fit_latent_mle("M3", scenario.source_labels, scenario.availability, seed + 300_000, embedded=(mle_m1["omega"], mle_m1["C"]))
        for mode, fit in fits.items():
            aligned_c = _best_row_alignment(np.asarray(fit["C"]), truth)
            overall, diagonal, off = _mae_parts(aligned_c, truth)
            latent_rows.append({"rep": rep, "seed": seed, "estimator": "MLE", "model": mode, "global_ari": adjusted_rand_index(scenario.global_labels, np.asarray(fit["q"]).argmax(axis=1)), "observed_loglik": float(fit["objective"]), "optimization_objective": float(fit["objective"]), "iterations": int(fit["iterations"]), "overall_mae": overall, "diagonal_mae": diagonal, "offdiagonal_mae": off, "m3_embedded_m1_start_loglik": float(fit.get("embedded_start_loglik", float("nan"))), "m3_gain_over_embedded_start": float(fit["objective"] - fit.get("embedded_start_loglik", fit["objective"])) if mode == "M3" else float("nan")})
        for mode_index, mode in enumerate(("M1", "M2", "M3")):
            fit = _fit_latent_vb(mode, scenario.source_labels, scenario.availability, seed + 400_000 + 10_000 * mode_index)
            aligned_c = _best_row_alignment(np.asarray(fit["C"]), truth)
            overall, diagonal, off = _mae_parts(aligned_c, truth)
            latent_rows.append({"rep": rep, "seed": seed, "estimator": "prior_matched_VB", "model": mode, "global_ari": adjusted_rand_index(scenario.global_labels, np.asarray(fit["q"]).argmax(axis=1)), "observed_loglik": float(fit["observed_loglik"]), "optimization_objective": float(fit["objective"]), "iterations": int(fit["iterations"]), "overall_mae": overall, "diagonal_mae": diagonal, "offdiagonal_mae": off, "m3_embedded_m1_start_loglik": float("nan"), "m3_gain_over_embedded_start": float("nan")})
        if rep % 25 == 0 or rep == args.reps:
            print(f"true-label diagnostics {rep}/{args.reps}", flush=True)

    _write_csv(output / "known_GZ_conjugate_replications.csv", known_rows)
    _write_csv(output / "known_Z_latent_G_replications.csv", latent_rows)

    def summaries(rows: list[dict[str, object]], keys: tuple[str, ...], metrics: tuple[str, ...]) -> list[dict[str, object]]:
        output_rows = []
        groups = sorted({tuple(row[key] for key in keys) for row in rows})
        for group in groups:
            subset = [row for row in rows if tuple(row[key] for key in keys) == group]
            record = {key: value for key, value in zip(keys, group)}
            record["n"] = len(subset)
            for metric in metrics:
                values = np.asarray([float(row[metric]) for row in subset])
                finite = values[np.isfinite(values)]
                record[f"{metric}_mean"] = float(finite.mean()) if len(finite) else float("nan")
                record[f"{metric}_mcse"] = float(finite.std(ddof=1) / math.sqrt(len(finite))) if len(finite) > 1 else float("nan")
            output_rows.append(record)
        return output_rows

    known_summary = summaries(known_rows, ("model",), ("overall_mae", "diagonal_mae", "offdiagonal_mae"))
    latent_summary = summaries(latent_rows, ("estimator", "model"), ("global_ari", "observed_loglik", "overall_mae", "m3_gain_over_embedded_start"))
    _write_csv(output / "known_GZ_conjugate_summary.csv", known_summary)
    _write_csv(output / "known_Z_latent_G_summary.csv", latent_summary)

    diagnostic_contrasts: list[dict[str, object]] = []
    for other_index, other in enumerate(("M1", "M2")):
        known_lookup = {(int(row["rep"]), str(row["model"])): row for row in known_rows}
        for metric_index, metric in enumerate(("overall_mae", "diagonal_mae", "offdiagonal_mae")):
            values = np.asarray([float(known_lookup[(rep, other)][metric]) - float(known_lookup[(rep, "M3")][metric]) for rep in range(1, args.reps + 1)])
            low, high = _bootstrap_ci(values, args.bootstrap_samples, args.seed + 50_000 + 100 * other_index + metric_index)
            diagnostic_contrasts.append({"stage": "A_known_GZ", "estimator": "conjugate_posterior_mean", "contrast": f"M3-{other}", "metric": metric, "orientation": "other_minus_M3; positive favors M3", "n_pairs": len(values), "mean_difference": float(values.mean()), "mcse": float(values.std(ddof=1) / math.sqrt(len(values))), "bootstrap_ci_low": low, "bootstrap_ci_high": high, "positive": int(np.sum(values > 1e-12)), "ties": int(np.sum(np.abs(values) <= 1e-12)), "negative": int(np.sum(values < -1e-12))})
        for estimator_index, estimator in enumerate(("MLE", "prior_matched_VB")):
            latent_lookup = {(int(row["rep"]), str(row["model"])): row for row in latent_rows if row["estimator"] == estimator}
            for metric_index, metric in enumerate(("global_ari", "overall_mae", "observed_loglik")):
                values = np.asarray([((float(latent_lookup[(rep, other)][metric]) - float(latent_lookup[(rep, "M3")][metric])) if metric == "overall_mae" else (float(latent_lookup[(rep, "M3")][metric]) - float(latent_lookup[(rep, other)][metric]))) for rep in range(1, args.reps + 1)])
                low, high = _bootstrap_ci(values, args.bootstrap_samples, args.seed + 60_000 + 1000 * estimator_index + 100 * other_index + metric_index)
                diagnostic_contrasts.append({"stage": "B_known_Z_latent_G", "estimator": estimator, "contrast": f"M3-{other}", "metric": metric, "orientation": "other_minus_M3; positive favors M3" if metric == "overall_mae" else "M3_minus_other; positive favors M3", "n_pairs": len(values), "mean_difference": float(values.mean()), "mcse": float(values.std(ddof=1) / math.sqrt(len(values))), "bootstrap_ci_low": low, "bootstrap_ci_high": high, "positive": int(np.sum(values > 1e-12)), "ties": int(np.sum(np.abs(values) <= 1e-12)), "negative": int(np.sum(values < -1e-12))})
    _write_csv(output / "true_label_paired_contrasts.csv", diagnostic_contrasts)

    truth_matrix = _make_scenario("truth", "T3", TRUTH_BASE_SEED + 1, args.subjects, 4, 3, 2, 2).true_correspondence_matrices
    structure = _t3_structure(truth_matrix)
    (output / "t3_structure_audit.json").write_text(json.dumps(structure, indent=2), encoding="utf-8")
    package_root = Path(__file__).resolve().parents[1]
    source_files = (
        package_root / "model/nested_correspondence.py",
        package_root / "model/variational_hmm.py",
        package_root / "model/variational_inference.py",
        package_root / "simulation/continuous_scenarios.py",
        package_root / "simulation/submission_protocol.py",
        Path(__file__).resolve(),
        package_root / "tests/test_m3_correspondence_diagnostics.py",
    )
    audit = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "archived-result verification and true-label correspondence diagnostics only; no HMM fit",
        "python": sys.version,
        "platform": platform.platform(),
        "source_sha256": {str(path.relative_to(package_root)): _sha256(path) for path in source_files},
        "archive": str(archive),
        "hash_audit": hash_audit,
        "archive_pairing_mismatch_count": len(pairing_mismatches),
        "archive_pairing_mismatches": pairing_mismatches,
        "t3_reps": args.reps,
        "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_base_seed": args.seed,
        "regenerated_data_checksum_mismatch_count": len(data_hash_mismatches),
        "regenerated_data_checksum_mismatches": data_hash_mismatches,
        "m3_mle_embedded_start_violations": sum(float(row["m3_gain_over_embedded_start"]) < -1e-8 for row in latent_rows if row["estimator"] == "MLE" and row["model"] == "M3"),
        "m0_known_Z_structurally_incompatible_subjects": m0_incompatible_subjects,
        "m0_known_Z_total_subjects": m0_total_subjects,
        "limitations": ["The prior-matched latent-class diagnostic is an independent categorical VB reference, not the full HMM objective.", "True-label diagnostics locate an estimation stage but do not establish causality for the full joint fit."],
    }
    (output / "diagnostic_manifest.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return [output / name for name in ("existing_results_paired_recomputed.csv", "existing_results_status_audit.csv", "known_GZ_conjugate_replications.csv", "known_GZ_conjugate_summary.csv", "known_Z_latent_G_replications.csv", "known_Z_latent_G_summary.csv", "true_label_paired_contrasts.csv", "t3_structure_audit.json", "diagnostic_manifest.json")]


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default=str(root.parent / "reference/nested"))
    parser.add_argument("--output", default=str(root.parent / "outputs/controlled"))
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--subjects", type=int, default=72)
    parser.add_argument("--bootstrap-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20260908)
    return parser


if __name__ == "__main__":
    for artifact in run(build_parser().parse_args()):
        print(artifact)
