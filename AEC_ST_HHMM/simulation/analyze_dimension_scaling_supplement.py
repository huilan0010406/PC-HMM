"""Validate, summarize, and plot the frozen dimension/scaling supplement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .dimension_scaling_protocol import (
    DIMENSION_FITS,
    MISSPECIFICATION_BASE_SEED,
    MISSPECIFICATION_REPLICATIONS,
    PROTOCOL_ID,
    SCALING_BASE_SEED,
    SCALING_CONDITIONS,
    SCALING_REPLICATIONS,
    protocol_snapshot,
)


REFERENCE = "K3H2"
FIT_ORDER = tuple(str(spec["name"]) for spec in DIMENSION_FITS)
CONDITION_ORDER = tuple(str(item["name"]) for item in SCALING_CONDITIONS)
DISPLAY_NAMES = {
    "K2H2": r"$K=2,H=2$",
    "K3H2": r"$K=3,H=2$",
    "K4H2": r"$K=4,H=2$",
    "K3H1": r"$K=3,H=1$",
    "K3H3": r"$K=3,H=3$",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finite(rows: list[dict[str, str]], key: str) -> np.ndarray:
    values = np.asarray([float(row[key]) for row in rows], dtype=float)
    return values[np.isfinite(values)]


def _summary(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "mean": float("nan"),
            "sd": float("nan"),
            "median": float("nan"),
            "q1": float("nan"),
            "q3": float("nan"),
        }
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if values.size > 1 else float("nan"),
        "median": float(np.median(values)),
        "q1": float(np.quantile(values, 0.25)),
        "q3": float(np.quantile(values, 0.75)),
    }


def _bootstrap_mean_interval(
    values: np.ndarray, seed: int, draws: int = 10_000
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=float)
    chunk = 1000
    for start in range(0, draws, chunk):
        stop = min(draws, start + chunk)
        index = rng.integers(0, values.size, size=(stop - start, values.size))
        means[start:stop] = values[index].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_dimension(rows: list[dict[str, str]]) -> dict[str, object]:
    expected = MISSPECIFICATION_REPLICATIONS * len(FIT_ORDER)
    keys = [(int(row["replication"]), row["fit_name"]) for row in rows]
    errors = []
    if len(rows) != expected:
        errors.append(f"expected {expected} rows, found {len(rows)}")
    if len(keys) != len(set(keys)):
        errors.append("duplicate dimension rows")
    expected_keys = {
        (rep, name)
        for rep in range(1, MISSPECIFICATION_REPLICATIONS + 1)
        for name in FIT_ORDER
    }
    if set(keys) != expected_keys:
        errors.append("dimension replication/configuration grid is incomplete")
    checksum_mismatches = []
    fit_checksum_mismatches = []
    for rep in range(1, MISSPECIFICATION_REPLICATIONS + 1):
        group = [row for row in rows if int(row["replication"]) == rep]
        if {int(row["seed"]) for row in group} != {
            MISSPECIFICATION_BASE_SEED + rep
        }:
            errors.append(f"replication {rep}: seed mismatch")
        checksums = {row["data_checksum"] for row in group}
        if len(checksums) != 1:
            checksum_mismatches.append(rep)
        successful = [row for row in group if row["status"] == "success"]
        fit_checksums = {row["fit_data_checksum"] for row in successful}
        if len(fit_checksums) > 1:
            fit_checksum_mismatches.append(rep)
    if checksum_mismatches:
        errors.append(f"scenario checksum mismatch in replications {checksum_mismatches}")
    if fit_checksum_mismatches:
        errors.append(
            "fit training-data checksum mismatch in replications "
            f"{fit_checksum_mismatches}"
        )
    numeric = (
        "global_ari",
        "mean_source_ari",
        "test_pll",
        "min_global_cluster_mass",
        "min_source_cluster_mass",
        "min_parent_state_occupancy",
        "runtime_seconds",
    )
    nonfinite = []
    for row in rows:
        if row["status"] != "success":
            continue
        for key in numeric:
            if not np.isfinite(float(row[key])):
                nonfinite.append((int(row["replication"]), row["fit_name"], key))
    if nonfinite:
        errors.append(f"nonfinite successful dimension metrics: {nonfinite[:10]}")
    return {
        "status": "PASS" if not errors else "FAIL",
        "expected_rows": expected,
        "actual_rows": len(rows),
        "errors_retained": sum(row["status"] == "error" for row in rows),
        "nonconverged_retained": sum(
            row["status"] == "success" and int(row["converged"]) == 0
            for row in rows
        ),
        "scenario_checksum_mismatch_count": len(checksum_mismatches),
        "fit_data_checksum_mismatch_count": len(fit_checksum_mismatches),
        "issues": errors,
    }


def _validate_scaling(rows: list[dict[str, str]]) -> dict[str, object]:
    expected = SCALING_REPLICATIONS * len(CONDITION_ORDER)
    keys = [(row["condition"], int(row["replication"])) for row in rows]
    errors = []
    if len(rows) != expected:
        errors.append(f"expected {expected} rows, found {len(rows)}")
    if len(keys) != len(set(keys)):
        errors.append("duplicate scaling rows")
    expected_keys = {
        (name, rep)
        for name in CONDITION_ORDER
        for rep in range(1, SCALING_REPLICATIONS + 1)
    }
    if set(keys) != expected_keys:
        errors.append("scaling replication/condition grid is incomplete")
    condition_lookup = {str(item["name"]): item for item in SCALING_CONDITIONS}
    for row in rows:
        rep = int(row["replication"])
        if int(row["seed"]) != SCALING_BASE_SEED + rep:
            errors.append(f"{row['condition']} replication {rep}: seed mismatch")
        condition = condition_lookup[row["condition"]]
        for key in ("subjects", "sources", "train_length"):
            if int(row[key]) != int(condition[key]):
                errors.append(f"{row['condition']} replication {rep}: {key} mismatch")
        if row["status"] == "success":
            for key in (
                "runtime_seconds",
                "peak_rss_mib",
                "global_ari",
                "mean_source_ari",
                "test_pll",
            ):
                if not np.isfinite(float(row[key])):
                    errors.append(
                        f"{row['condition']} replication {rep}: nonfinite {key}"
                    )
    return {
        "status": "PASS" if not errors else "FAIL",
        "expected_rows": expected,
        "actual_rows": len(rows),
        "errors_retained": sum(row["status"] == "error" for row in rows),
        "nonconverged_retained": sum(
            row["status"] == "success" and int(row["converged"]) == 0
            for row in rows
        ),
        "serial_measurement": True,
        "fresh_worker_per_fit": True,
        "issues": errors,
    }


def _dimension_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    for name in FIT_ORDER:
        group = [row for row in rows if row["fit_name"] == name]
        success = [row for row in group if row["status"] == "success"]
        record: dict[str, object] = {
            "fit_name": name,
            "fitted_clusters": int(group[0]["fitted_clusters"]),
            "fitted_states": int(group[0]["fitted_states"]),
            "n_total": len(group),
            "n_success": len(success),
            "n_error": len(group) - len(success),
            "n_nonconverged": sum(int(row["converged"]) == 0 for row in success),
        }
        for metric in (
            "global_ari",
            "mean_source_ari",
            "test_pll",
            "min_global_cluster_mass",
            "min_source_cluster_mass",
            "min_parent_state_occupancy",
            "empty_global_clusters",
            "empty_source_clusters",
            "low_occupancy_states",
            "runtime_seconds",
            "iterations",
        ):
            summary = _summary(_finite(success, metric))
            for statistic, value in summary.items():
                record[f"{metric}_{statistic}"] = value
        record["convergence_rate"] = (
            float(np.mean([int(row["converged"]) for row in success]))
            if success
            else float("nan")
        )
        output.append(record)
    return output


def _paired_dimension_contrasts(
    rows: list[dict[str, str]], seed: int = 20260917
) -> list[dict[str, object]]:
    lookup = {
        (int(row["replication"]), row["fit_name"]): row for row in rows
    }
    output = []
    wrong = [name for name in FIT_ORDER if name != REFERENCE]
    metrics = (
        ("global_ari", True),
        ("mean_source_ari", True),
        ("test_pll", True),
        ("runtime_seconds", False),
    )
    for spec_index, name in enumerate(wrong):
        for metric_index, (metric, higher_is_better) in enumerate(metrics):
            delta = []
            for rep in range(1, MISSPECIFICATION_REPLICATIONS + 1):
                candidate = lookup[(rep, name)]
                reference = lookup[(rep, REFERENCE)]
                if candidate["status"] != "success" or reference["status"] != "success":
                    continue
                values = (float(candidate[metric]), float(reference[metric]))
                if np.all(np.isfinite(values)):
                    delta.append(values[0] - values[1])
            delta_array = np.asarray(delta, dtype=float)
            lower, upper = _bootstrap_mean_interval(
                delta_array, seed + 100 * spec_index + metric_index
            )
            favorable = delta_array > 0.0 if higher_is_better else delta_array < 0.0
            output.append(
                {
                    "fit_name": name,
                    "reference": REFERENCE,
                    "metric": metric,
                    "higher_is_better": int(higher_is_better),
                    "n_pairs": int(delta_array.size),
                    "mean_difference_wrong_minus_correct": float(
                        np.mean(delta_array)
                    ),
                    "bootstrap_95_lower": lower,
                    "bootstrap_95_upper": upper,
                    "wrong_fit_favorable_rate": float(np.mean(favorable)),
                }
            )
    return output


def _scaling_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output = []
    for name in CONDITION_ORDER:
        group = [row for row in rows if row["condition"] == name]
        success = [row for row in group if row["status"] == "success"]
        record: dict[str, object] = {
            "condition": name,
            "axis": group[0]["axis"],
            "level": int(group[0]["level"]),
            "subjects": int(group[0]["subjects"]),
            "sources": int(group[0]["sources"]),
            "train_length": int(group[0]["train_length"]),
            "train_time_points": int(group[0]["train_time_points"]),
            "n_total": len(group),
            "n_success": len(success),
            "n_error": len(group) - len(success),
            "n_nonconverged": sum(int(row["converged"]) == 0 for row in success),
        }
        for metric in (
            "runtime_seconds",
            "peak_rss_mib",
            "iterations",
            "global_ari",
            "mean_source_ari",
            "test_pll",
        ):
            summary = _summary(_finite(success, metric))
            for statistic, value in summary.items():
                record[f"{metric}_{statistic}"] = value
        record["convergence_rate"] = (
            float(np.mean([int(row["converged"]) for row in success]))
            if success
            else float("nan")
        )
        output.append(record)
    return output


def _axis_rows(summary: list[dict[str, object]], axis: str):
    baseline = next(row for row in summary if row["condition"] == "N48_S4_T35")
    if axis == "N":
        names = ("N24", "N48_S4_T35", "N72")
        level_key = "subjects"
    elif axis == "S":
        names = ("S2", "N48_S4_T35", "S6")
        level_key = "sources"
    else:
        names = ("T10", "N48_S4_T35", "T70")
        level_key = "train_length"
    lookup = {str(row["condition"]): row for row in summary}
    selected = [lookup[name] if name in lookup else baseline for name in names]
    levels = np.asarray([float(row[level_key]) for row in selected])
    return selected, levels


def _scaling_slopes(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for axis in ("N", "S", "T"):
        selected, levels = _axis_rows(summary, axis)
        record: dict[str, object] = {"axis": axis}
        for metric in ("runtime_seconds", "peak_rss_mib"):
            values = np.asarray(
                [float(row[f"{metric}_median"]) for row in selected]
            )
            slope, intercept = np.polyfit(np.log(levels), np.log(values), 1)
            record[f"{metric}_loglog_slope"] = float(slope)
            record[f"{metric}_loglog_intercept"] = float(intercept)
        output.append(record)
    return output


def _format_mean_sd(row: dict[str, object], metric: str, digits: int = 3) -> str:
    return f"{float(row[f'{metric}_mean']):.{digits}f} ({float(row[f'{metric}_sd']):.{digits}f})"


def _format_median_iqr(row: dict[str, object], metric: str, digits: int = 1) -> str:
    return (
        f"{float(row[f'{metric}_median']):.{digits}f} "
        f"[{float(row[f'{metric}_q1']):.{digits}f}, "
        f"{float(row[f'{metric}_q3']):.{digits}f}]"
    )


def _write_dimension_tex(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Sensitivity to fitted cluster and state counts under a true $K=3,H=2$ systematic-heterogeneity design. Values are mean (SD) over 30 paired datasets; all successful fits, including nonconverged fits, are retained. Held-out PLL is per time point.}",
        r"\label{tab:dimension-sensitivity}",
        r"\centering\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Fitted $(K,H)$ & Global ARI & Source ARI & Test PLL & Min. cluster mass & Min. state occupancy & Conv. \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            "{} & {} & {} & {} & {:.3f} & {:.3f} & {:.3f} \\\\".format(
                DISPLAY_NAMES[str(row["fit_name"])],
                _format_mean_sd(row, "global_ari"),
                _format_mean_sd(row, "mean_source_ari"),
                _format_mean_sd(row, "test_pll"),
                float(row["min_global_cluster_mass_mean"]),
                float(row["min_parent_state_occupancy_mean"]),
                float(row["convergence_rate"]),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_scaling_tex(path: Path, rows: list[dict[str, object]]) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Controlled one-factor computational scaling for current APC-HMM M3. Each condition has five serial fits in fresh worker processes. Runtime and peak resident memory are median [Q1,Q3].}",
        r"\label{tab:controlled-scaling}",
        r"\centering\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Condition & $N$ & $S$ & $T$ & Train points & Runtime (s) & Peak RSS (MiB) \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            "{} & {} & {} & {} & {} & {} & {} \\\\".format(
                row["condition"],
                row["subjects"],
                row["sources"],
                row["train_length"],
                row["train_time_points"],
                _format_median_iqr(row, "runtime_seconds", 1),
                _format_median_iqr(row, "peak_rss_mib", 1),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    dimension: list[dict[str, object]],
    contrasts: list[dict[str, object]],
    scaling: list[dict[str, object]],
    slopes: list[dict[str, object]],
    validation: dict[str, object],
) -> None:
    lines = [
        "# APC-HMM dimension sensitivity and computational scaling",
        "",
        f"Protocol: `{PROTOCOL_ID}`.",
        "",
        "## Wrong K/H sensitivity",
        "",
        "The true design has K=3 and H=2. The five fits use the same 30 paired datasets; only fitted K or H changes.",
        "",
        "| Fit | Global ARI | Source ARI | Test PLL | Min cluster mass | Min state occupancy | Conv. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dimension:
        lines.append(
            "| {fit} | {g} | {s} | {p} | {c:.3f} | {h:.3f} | {v:.3f} |".format(
                fit=row["fit_name"],
                g=_format_mean_sd(row, "global_ari"),
                s=_format_mean_sd(row, "mean_source_ari"),
                p=_format_mean_sd(row, "test_pll"),
                c=float(row["min_global_cluster_mass_mean"]),
                h=float(row["min_parent_state_occupancy_mean"]),
                v=float(row["convergence_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "Paired differences are wrong fit minus K3H2. Intervals are 10,000-draw paired-replication bootstrap intervals.",
            "",
            "| Fit | Metric | Mean difference | 95% interval | Wrong favorable |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in contrasts:
        if row["metric"] not in {"global_ari", "test_pll"}:
            continue
        lines.append(
            "| {fit} | {metric} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {rate:.3f} |".format(
                fit=row["fit_name"],
                metric=row["metric"],
                d=float(row["mean_difference_wrong_minus_correct"]),
                lo=float(row["bootstrap_95_lower"]),
                hi=float(row["bootstrap_95_upper"]),
                rate=float(row["wrong_fit_favorable_rate"]),
            )
        )
    lines.extend(
        [
            "",
            "## Controlled scaling",
            "",
            "One factor changes at a time around N=48, S=4, T=35. Formal timing is serial; every fit runs in a fresh worker so peak RSS is comparable.",
            "",
            "| Condition | N | S | T | Train points | Runtime, median [IQR] | Peak RSS MiB, median [IQR] | Conv. |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in scaling:
        lines.append(
            "| {condition} | {n} | {s} | {t} | {points} | {runtime} | {memory} | {conv:.3f} |".format(
                condition=row["condition"],
                n=row["subjects"],
                s=row["sources"],
                t=row["train_length"],
                points=row["train_time_points"],
                runtime=_format_median_iqr(row, "runtime_seconds", 1),
                memory=_format_median_iqr(row, "peak_rss_mib", 1),
                conv=float(row["convergence_rate"]),
            )
        )
    lines.extend(["", "Descriptive log-log slopes:", ""])
    for row in slopes:
        lines.append(
            "- {axis}: runtime {runtime:.3f}; peak RSS {memory:.3f}.".format(
                axis=row["axis"],
                runtime=float(row["runtime_seconds_loglog_slope"]),
                memory=float(row["peak_rss_mib_loglog_slope"]),
            )
        )
    lines.extend(
        [
            "",
            "## Audit",
            "",
            f"- Dimension validation: {validation['dimension']['status']}.",
            f"- Scaling validation: {validation['scaling']['status']}.",
            f"- Errors retained: {validation['dimension']['errors_retained'] + validation['scaling']['errors_retained']}.",
            f"- Nonconverged successful fits retained: {validation['dimension']['nonconverged_retained'] + validation['scaling']['nonconverged_retained']}.",
            "- No result was restarted, removed, or replaced on the basis of its outcome.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_dimension(
    path_pdf: Path,
    path_png: Path,
    raw: list[dict[str, str]],
    contrasts: list[dict[str, object]],
) -> None:
    import matplotlib.pyplot as plt

    colors = ["#5B8FF9", "#1F9D8A", "#A0D911", "#F6BD16", "#E8684A"]
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2))
    success = [row for row in raw if row["status"] == "success"]
    rng = np.random.default_rng(20260917)
    for axis, metric, title, ylabel in (
        (axes[0, 0], "global_ari", "A  Consensus recovery", "Global ARI"),
        (axes[0, 1], "test_pll", "B  Held-out prediction", "PLL per time point"),
    ):
        arrays = [
            np.asarray(
                [float(row[metric]) for row in success if row["fit_name"] == name]
            )
            for name in FIT_ORDER
        ]
        boxes = axis.boxplot(arrays, patch_artist=True, widths=0.56, showfliers=False)
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.32)
            patch.set_edgecolor(color)
        for index, (array, color) in enumerate(zip(arrays, colors), start=1):
            jitter = rng.uniform(-0.13, 0.13, size=array.size)
            axis.scatter(
                np.full(array.size, index) + jitter,
                array,
                s=12,
                color=color,
                alpha=0.55,
                linewidth=0,
            )
        axis.set_xticks(range(1, len(FIT_ORDER) + 1), FIT_ORDER)
        axis.set_ylabel(ylabel)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.grid(axis="y", color="#D9DEE7", linewidth=0.7, alpha=0.8)
    k_names = ("K2H2", "K3H2", "K4H2")
    k_values = [
        np.asarray(
            [
                float(row["min_global_cluster_mass"])
                for row in success
                if row["fit_name"] == name
            ]
        )
        for name in k_names
    ]
    axes[1, 0].boxplot(k_values, widths=0.55, showfliers=False)
    for index, array in enumerate(k_values, start=1):
        axes[1, 0].scatter(
            np.full(array.size, index) + rng.uniform(-0.10, 0.10, array.size),
            array,
            s=12,
            alpha=0.55,
            color=colors[index - 1],
            linewidth=0,
        )
    axes[1, 0].set_xticks((1, 2, 3), ("K=2", "K=3", "K=4"))
    axes[1, 0].set_ylabel("Minimum posterior cluster mass")
    axes[1, 0].set_title("C  Cluster occupancy", loc="left", fontweight="bold")
    axes[1, 0].grid(axis="y", color="#D9DEE7", linewidth=0.7, alpha=0.8)
    h_names = ("K3H1", "K3H2", "K3H3")
    h_values = [
        np.asarray(
            [
                float(row["min_parent_state_occupancy"])
                for row in success
                if row["fit_name"] == name
            ]
        )
        for name in h_names
    ]
    axes[1, 1].boxplot(h_values, widths=0.55, showfliers=False)
    for index, array in enumerate(h_values, start=1):
        axes[1, 1].scatter(
            np.full(array.size, index) + rng.uniform(-0.10, 0.10, array.size),
            array,
            s=12,
            alpha=0.55,
            color=colors[index + 1],
            linewidth=0,
        )
    axes[1, 1].set_xticks((1, 2, 3), ("H=1", "H=2", "H=3"))
    axes[1, 1].set_ylabel("Minimum parent-state occupancy")
    axes[1, 1].set_title("D  State occupancy", loc="left", fontweight="bold")
    axes[1, 1].grid(axis="y", color="#D9DEE7", linewidth=0.7, alpha=0.8)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_scaling(
    path_pdf: Path, path_png: Path, summary: list[dict[str, object]]
) -> None:
    import matplotlib.pyplot as plt

    colors = {"N": "#4C78A8", "S": "#F58518", "T": "#54A24B"}
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4))
    for column, axis_name in enumerate(("N", "S", "T")):
        selected, levels = _axis_rows(summary, axis_name)
        for row_index, (metric, ylabel) in enumerate(
            (("runtime_seconds", "Fit runtime (s)"), ("peak_rss_mib", "Peak RSS (MiB)"))
        ):
            axis = axes[row_index, column]
            median = np.asarray([float(row[f"{metric}_median"]) for row in selected])
            q1 = np.asarray([float(row[f"{metric}_q1"]) for row in selected])
            q3 = np.asarray([float(row[f"{metric}_q3"]) for row in selected])
            axis.plot(levels, median, marker="o", color=colors[axis_name], linewidth=2.0)
            axis.fill_between(levels, q1, q3, color=colors[axis_name], alpha=0.18)
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xticks(levels, [str(int(value)) for value in levels])
            axis.set_xlabel(axis_name)
            axis.set_ylabel(ylabel)
            panel = chr(ord("A") + row_index * 3 + column)
            axis.set_title(f"{panel}  Vary {axis_name}", loc="left", fontweight="bold")
            axis.grid(color="#D9DEE7", linewidth=0.7, alpha=0.8, which="both")
            axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path_pdf, bbox_inches="tight")
    fig.savefig(path_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze(args: argparse.Namespace) -> tuple[Path, ...]:
    input_dir = Path(args.input_dir).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dimension_raw_path = input_dir / "dimension_misspecification_raw.csv"
    scaling_raw_path = input_dir / "computational_scaling_raw.csv"
    dimension_raw = _read_csv(dimension_raw_path)
    scaling_raw = _read_csv(scaling_raw_path)
    validation = {
        "protocol_id": PROTOCOL_ID,
        "dimension": _validate_dimension(dimension_raw),
        "scaling": _validate_scaling(scaling_raw),
    }
    if any(validation[key]["status"] != "PASS" for key in ("dimension", "scaling")):
        raise RuntimeError(json.dumps(validation, indent=2))
    dimension = _dimension_summary(dimension_raw)
    contrasts = _paired_dimension_contrasts(dimension_raw)
    scaling = _scaling_summary(scaling_raw)
    slopes = _scaling_slopes(scaling)
    artifacts = {
        "dimension_summary": output / "dimension_misspecification_summary.csv",
        "dimension_contrasts": output / "dimension_misspecification_paired_contrasts.csv",
        "scaling_summary": output / "computational_scaling_summary.csv",
        "scaling_slopes": output / "computational_scaling_slopes.csv",
        "dimension_tex": output / "dimension_misspecification_table.tex",
        "scaling_tex": output / "computational_scaling_table.tex",
        "report": output / "DIMENSION_SCALING_REPORT.md",
        "validation": output / "dimension_scaling_validation.json",
        "dimension_pdf": output / "dimension_misspecification.pdf",
        "dimension_png": output / "dimension_misspecification.png",
        "scaling_pdf": output / "computational_scaling.pdf",
        "scaling_png": output / "computational_scaling.png",
    }
    _write_csv(artifacts["dimension_summary"], dimension)
    _write_csv(artifacts["dimension_contrasts"], contrasts)
    _write_csv(artifacts["scaling_summary"], scaling)
    _write_csv(artifacts["scaling_slopes"], slopes)
    _write_dimension_tex(artifacts["dimension_tex"], dimension)
    _write_scaling_tex(artifacts["scaling_tex"], scaling)
    _write_report(artifacts["report"], dimension, contrasts, scaling, slopes, validation)
    artifacts["validation"].write_text(
        json.dumps(validation, indent=2) + "\n", encoding="utf-8"
    )
    _plot_dimension(
        artifacts["dimension_pdf"], artifacts["dimension_png"], dimension_raw, contrasts
    )
    _plot_scaling(artifacts["scaling_pdf"], artifacts["scaling_png"], scaling)
    manifest_path = output / "dimension_scaling_final_manifest.json"
    manifest = {
        "protocol": protocol_snapshot(),
        "validation": validation,
        "input_files": {
            str(dimension_raw_path): _hash(dimension_raw_path),
            str(scaling_raw_path): _hash(scaling_raw_path),
        },
        "artifacts": {
            name: {"path": str(path), "sha256": _hash(path)}
            for name, path in artifacts.items()
        },
        "status": "PASS",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return (*artifacts.values(), manifest_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser


if __name__ == "__main__":
    print("\n".join(str(path) for path in analyze(build_parser().parse_args())))

