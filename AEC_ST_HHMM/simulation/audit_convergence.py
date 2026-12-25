"""Re-run unique nonconverged experiment fits with an extended iteration budget."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..baselines import fit_bcc, fit_emhmm_coclustering
from ..model.inference import AECSTHHMMConfig, fit_aec_st_hhmm
from .continuous_scenarios import make_continuous_scenario
from .run_formal_experiments import RAW_FIELDS, _evaluate_fit


COMPARISON_METRICS = ("global_ari", "mean_source_ari", "test_pll")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(row: dict[str, object], field: str) -> float:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _canonical_method(method: str) -> str:
    if method in {
        "AEC-ST-HHMM",
        "Full-C AEC-ST-HHMM",
        "Learned correspondence",
    }:
        return "Learned correspondence"
    return method


def _method_spec(method: str, config: AECSTHHMMConfig):
    if method == "Full-C AEC-ST-HHMM":
        return fit_aec_st_hhmm, config, True
    if method == "Learned correspondence":
        return fit_aec_st_hhmm, config, True
    if method == "Identity correspondence":
        return fit_aec_st_hhmm, replace(config, transfer_mode="full"), True
    if method == "Independent sources":
        return fit_aec_st_hhmm, replace(config, transfer_mode="none"), False
    if method == "No child HMM":
        return fit_aec_st_hhmm, replace(config, use_child_hmms=False), True
    if method == "BCC-HMM":
        return fit_bcc, config, True
    if method == "EMHMM with co-clustering":
        return fit_emhmm_coclustering, config, True
    raise ValueError(f"unsupported audit method: {method}")


def _write_markdown(rows: list[dict[str, object]], path: Path, max_iter: int) -> None:
    if not rows:
        path.write_text(
            "# Convergence audit\n\n"
            "All experiment fits met the prespecified tolerance; no extended-budget "
            "reruns were required.\n",
            encoding="utf-8",
        )
        return
    converged = sum(int(float(row["converged"])) for row in rows)
    finite_drifts = [
        abs(float(row[f"{metric}_change"]))
        for row in rows
        for metric in COMPARISON_METRICS
        if np.isfinite(float(row[f"{metric}_change"]))
    ]
    lines = [
        "# Convergence audit",
        "",
        f"Unique nonconverged experiment fits were restarted deterministically with max_iter={max_iter}.",
        f"Extended-budget convergence: {converged}/{len(rows)}.",
        (
            f"Maximum absolute change among Global ARI, Source ARI and test PLL: {max(finite_drifts):.6f}."
            if finite_drifts
            else "No finite comparison metrics were available."
        ),
        "",
        "| Scenario | Method | Rep | Old iter | New iter | Converged | Final delta | Tail max delta | Delta Global ARI | Delta Source ARI | Delta test PLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt(field: str) -> str:
            value = float(row[field])
            return "N/A" if not np.isfinite(value) else f"{value:.6f}"

        lines.append(
            f"| {row['scenario']} | {row['method']} | {row['replication']} | "
            f"{row['old_iterations']} | {row['iterations']} | {int(float(row['converged']))} | "
            f"{fmt('final_delta')} | {fmt('tail_max_delta')} | "
            f"{fmt('global_ari_change')} | {fmt('mean_source_ari_change')} | "
            f"{fmt('test_pll_change')} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def normalize_existing_audit(results_dir: Path, max_iter: int) -> tuple[Path, Path]:
    """Collapse legacy main/ablation aliases in an already written audit."""

    csv_path = results_dir / "convergence_audit.csv"
    rows = _read_csv(csv_path)
    unique: dict[tuple[str, int, str], dict[str, object]] = {}
    for row in rows:
        method = _canonical_method(str(row["method"]))
        key = (str(row["scenario"]), int(row["replication"]), method)
        normalized: dict[str, object] = dict(row)
        normalized["method"] = method
        if key in unique:
            unique[key]["duplicate_result_rows"] = max(
                int(float(unique[key].get("duplicate_result_rows", 1))),
                int(float(normalized.get("duplicate_result_rows", 1))),
                2,
            )
        else:
            unique[key] = normalized
    normalized_rows = [unique[key] for key in sorted(unique)]
    if rows:
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(normalized_rows)
    markdown_path = results_dir / "convergence_audit.md"
    _write_markdown(normalized_rows, markdown_path, max_iter)
    return csv_path, markdown_path


def run(results_dir: Path, max_iter: int) -> tuple[Path, Path]:
    main_rows = _read_csv(results_dir / "main_raw.csv")
    ablation_path = results_dir / "ablation_raw.csv"
    ablation_rows = _read_csv(ablation_path) if ablation_path.exists() else []
    failed = [
        row for row in main_rows + ablation_rows if _number(row, "converged") != 1.0
    ]
    unique: dict[tuple[str, int, str], dict[str, str]] = {}
    for row in failed:
        key = (
            row["scenario"],
            int(row["replication"]),
            _canonical_method(row["method"]),
        )
        unique.setdefault(key, row)

    manifest = json.loads((results_dir / "main_manifest.json").read_text(encoding="utf-8"))
    base_config = AECSTHHMMConfig(**manifest["model_config"])
    audited: list[dict[str, object]] = []
    for (scenario_name, replication, method), old in sorted(unique.items()):
        seed = int(old["seed"])
        scenario = make_continuous_scenario(
            scenario_name,
            n_subjects=int(manifest["subjects"]),
            n_sources=int(manifest["sources"]),
            n_clusters=int(manifest["clusters"]),
            n_states=int(manifest["states"]),
            dimension=int(manifest["dimension"]),
            random_state=seed,
        )
        config = replace(base_config, random_state=seed, max_iter=max_iter)
        fit, method_config, global_identifiable = _method_spec(method, config)
        print(
            f"[audit] scenario={scenario_name} rep={replication} method={method}",
            flush=True,
        )
        new = _evaluate_fit(
            "audit",
            method,
            fit,
            scenario,
            method_config,
            replication,
            seed,
            global_identifiable,
        )
        new["old_iterations"] = int(old["iterations"])
        new["duplicate_result_rows"] = sum(
            1
            for candidate in failed
            if candidate["scenario"] == scenario_name
            and int(candidate["replication"]) == replication
            and _canonical_method(candidate["method"]) == method
        )
        for metric in COMPARISON_METRICS:
            old_value = _number(old, metric)
            new_value = _number(new, metric)
            new[f"old_{metric}"] = old_value
            new[f"{metric}_change"] = (
                new_value - old_value
                if np.isfinite(old_value) and np.isfinite(new_value)
                else float("nan")
            )
        audited.append(new)

    extra_fields = [
        "old_iterations",
        "duplicate_result_rows",
        *[f"old_{metric}" for metric in COMPARISON_METRICS],
        *[f"{metric}_change" for metric in COMPARISON_METRICS],
    ]
    csv_path = results_dir / "convergence_audit.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(RAW_FIELDS) + extra_fields)
        writer.writeheader()
        writer.writerows(audited)
    markdown_path = results_dir / "convergence_audit.md"
    _write_markdown(audited, markdown_path, max_iter)
    return csv_path, markdown_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir")
    parser.add_argument("--max-iter", type=int, default=200)
    parser.add_argument(
        "--normalize-existing",
        action="store_true",
        help="deduplicate legacy Full-C/Learned aliases without refitting",
    )
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    results_dir = Path(args.results_dir).resolve()
    outputs = (
        normalize_existing_audit(results_dir, args.max_iter)
        if args.normalize_existing
        else run(results_dir, args.max_iter)
    )
    print("\n".join(str(path) for path in outputs))
