"""Run the pre-specified APC-HMM submission sensitivity experiment.

The four settings cover a pooling-favourable homogeneous control, a BCC-style
symmetric-reliability truth, and two parent-child shrinkage misspecifications.
Only APC-HMM and BCC-HMM are compared here; the original MATLAB VBHEM remains
the computationally expensive comparator in the 300-replication main study.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..baselines import fit_bcc
from ..model.inference import fit_aec_st_hhmm
from .continuous_scenarios import make_continuous_scenario
from .run_formal_experiments import RAW_FIELDS, _evaluate_fit
from .submission_protocol import (
    DESIGN,
    PROTOCOL_ID,
    SENSITIVITY_BASE_SEED,
    SENSITIVITY_SETTINGS,
    build_submission_config,
    protocol_snapshot,
)


METHODS = (
    ("Full-C AEC-ST-HHMM", fit_aec_st_hhmm),
    ("BCC-HMM", fit_bcc),
)
EXTRA_FIELDS = (
    "setting",
    "purpose",
    "true_child_strength",
    "fit_child_parent_strength",
)


def _task(task: tuple[int, int, int]) -> list[dict[str, object]]:
    setting_index, replication, seed = task
    setting = SENSITIVITY_SETTINGS[setting_index]
    scenario = make_continuous_scenario(
        str(setting["scenario"]),
        n_subjects=int(DESIGN["subjects"]),
        n_sources=int(DESIGN["sources"]),
        n_clusters=int(DESIGN["clusters"]),
        n_states=int(DESIGN["states"]),
        dimension=int(DESIGN["dimension"]),
        true_child_strength=float(setting["true_child_strength"]),
        random_state=seed,
    )
    config = build_submission_config(
        seed,
        child_parent_strength=float(setting["fit_child_parent_strength"]),
    )
    rows = []
    for method, fitter in METHODS:
        row = _evaluate_fit(
            "sensitivity",
            method,
            fitter,
            scenario,
            replace(config, random_state=seed),
            replication,
            seed,
            True,
        )
        row.update(
            {
                "setting": setting["name"],
                "purpose": setting["purpose"],
                "true_child_strength": setting["true_child_strength"],
                "fit_child_parent_strength": setting[
                    "fit_child_parent_strength"
                ],
            }
        )
        rows.append(row)
    return rows


def _write(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(*EXTRA_FIELDS, *RAW_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def _read(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for setting in SENSITIVITY_SETTINGS:
        for method, _ in METHODS:
            group = [
                row
                for row in rows
                if row["setting"] == setting["name"] and row["method"] == method
            ]
            result: dict[str, object] = {
                "setting": setting["name"],
                "purpose": setting["purpose"],
                "method": method,
                "n": len(group),
            }
            for metric in (
                "global_ari",
                "mean_source_ari",
                "test_pll",
                "source_sskl",
                "converged",
                "runtime_seconds",
            ):
                values = np.asarray(
                    [float(row[metric]) for row in group], dtype=float
                )
                values = values[np.isfinite(values)]
                result[f"{metric}_mean"] = float(np.mean(values))
                result[f"{metric}_sd"] = (
                    float(np.std(values, ddof=1))
                    if values.size > 1
                    else float("nan")
                )
                result[f"{metric}_median"] = float(np.median(values))
                result[f"{metric}_q1"] = float(np.quantile(values, 0.25))
                result[f"{metric}_q3"] = float(np.quantile(values, 0.75))
            output.append(result)
    return output


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict[str, object]], reps: int) -> None:
    lines = [
        "# Submission sensitivity experiment",
        "",
        f"Each setting contains {reps} paired replications. Global/Source ARI "
        "and held-out PLL are mean (SD); SSKL is median [Q1, Q3].",
        "",
        "| Setting | Method | Global ARI | Source ARI | Test PLL | Source SSKL | Conv. |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {setting} | {method} | {g:.3f} ({gs:.3f}) | {s:.3f} "
            "({ss:.3f}) | {p:.3f} ({ps:.3f}) | {k:.3f} [{q1:.3f}, "
            "{q3:.3f}] | {c:.3f} |".format(
                setting=row["setting"],
                method=row["method"],
                g=row["global_ari_mean"],
                gs=row["global_ari_sd"],
                s=row["mean_source_ari_mean"],
                ss=row["mean_source_ari_sd"],
                p=row["test_pll_mean"],
                ps=row["test_pll_sd"],
                k=row["source_sskl_median"],
                q1=row["source_sskl_q1"],
                q3=row["source_sskl_q3"],
                c=row["converged_mean"],
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    if args.replications < 1:
        raise ValueError("replications must be positive")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_path = output / "sensitivity_raw.csv"
    rows = _read(raw_path) if args.resume else []
    complete = {
        (str(row["setting"]), int(row["replication"]))
        for row in rows
        if sum(
            candidate["setting"] == row["setting"]
            and int(candidate["replication"]) == int(row["replication"])
            for candidate in rows
        )
        == len(METHODS)
    }
    tasks = []
    for setting_index, setting in enumerate(SENSITIVITY_SETTINGS):
        for replication in range(1, args.replications + 1):
            if (str(setting["name"]), replication) in complete:
                continue
            seed = args.seed + 10_000 * setting_index + replication
            tasks.append((setting_index, replication, seed))
    if args.jobs == 1:
        for task in tasks:
            rows.extend(_task(task))
            rows.sort(key=lambda row: (str(row["setting"]), int(row["replication"]), str(row["method"])))
            _write(raw_path, rows)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = {executor.submit(_task, task): task for task in tasks}
            for future in as_completed(futures):
                rows.extend(future.result())
                rows.sort(key=lambda row: (str(row["setting"]), int(row["replication"]), str(row["method"])))
                _write(raw_path, rows)
                task = futures[future]
                print(
                    f"completed sensitivity setting={task[0]} "
                    f"replication={task[1]}/{args.replications}",
                    flush=True,
                )
    summary = _summary(rows)
    summary_path = output / "sensitivity_summary.csv"
    report_path = output / "sensitivity_table.md"
    _write_summary(summary_path, summary)
    _write_markdown(report_path, summary, args.replications)
    manifest_path = output / "sensitivity_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "protocol_id": PROTOCOL_ID,
                "protocol_snapshot": protocol_snapshot(),
                "replications": args.replications,
                "base_seed": args.seed,
                "paired_methods": [method for method, _ in METHODS],
                "settings": SENSITIVITY_SETTINGS,
                "resume_enabled": bool(args.resume),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return raw_path, summary_path, report_path, manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--replications", type=int, default=30)
    parser.add_argument("--seed", type=int, default=SENSITIVITY_BASE_SEED)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    return parser


if __name__ == "__main__":
    print("\n".join(str(path) for path in run(build_parser().parse_args())))
