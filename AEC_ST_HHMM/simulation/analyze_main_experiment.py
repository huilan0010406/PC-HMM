"""Validate and summarize a completed main-comparison simulation run."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


PRIMARY_METHOD = "Full-C AEC-ST-HHMM"
COMPARATORS = ("BCC-HMM", "EMHMM with co-clustering")
SCENARIOS = (
    "high_consensus",
    "systematic_heterogeneity",
    "unequal_length_missing",
)
METRICS = {
    "global_ari": ("Global ARI", 1.0),
    "mean_source_ari": ("Mean Source ARI", 1.0),
    "test_pll": ("Held-out PLL", 1.0),
    "source_sskl": ("Source HMM SSKL", -1.0),
}


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _exact_sign_pvalue(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    lower = min(wins, losses)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _bootstrap_interval(
    differences: np.ndarray,
    rng: np.random.Generator,
    samples: int,
) -> tuple[float, float]:
    # Chunking keeps the analysis safe when publication runs contain 200--500
    # replications: a single samples x replications index matrix can otherwise
    # require close to a gigabyte.
    means = np.empty(samples, dtype=float)
    chunk_size = max(1, min(10_000, 2_000_000 // differences.size))
    for start in range(0, samples, chunk_size):
        stop = min(samples, start + chunk_size)
        indices = rng.integers(
            0, differences.size, size=(stop - start, differences.size)
        )
        means[start:stop] = np.mean(differences[indices], axis=1)
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))


def validate_design(rows: list[dict[str, str]]) -> int:
    if not rows:
        raise ValueError("main_raw.csv contains no results")
    expected_methods = {PRIMARY_METHOD, *COMPARATORS}
    replication_counts: set[int] = set()
    for scenario in SCENARIOS:
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        methods = {row["method"] for row in scenario_rows}
        if methods != expected_methods:
            raise ValueError(
                f"{scenario}: expected {sorted(expected_methods)}, got {sorted(methods)}"
            )
        keys = [(int(row["replication"]), row["method"]) for row in scenario_rows]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{scenario}: duplicate method/replication rows")
        replications = {int(row["replication"]) for row in scenario_rows}
        replication_counts.add(len(replications))
        for replication in replications:
            present = {
                row["method"]
                for row in scenario_rows
                if int(row["replication"]) == replication
            }
            if present != expected_methods:
                raise ValueError(
                    f"{scenario} replication {replication}: incomplete pairing"
                )
    if len(replication_counts) != 1:
        raise ValueError("scenarios have different replication counts")
    return replication_counts.pop()


def paired_comparisons(
    rows: list[dict[str, str]],
    bootstrap_samples: int,
    random_state: int,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(random_state)
    output: list[dict[str, object]] = []
    for scenario in SCENARIOS:
        scenario_rows = [row for row in rows if row["scenario"] == scenario]
        lookup = {
            (int(row["replication"]), row["method"]): row
            for row in scenario_rows
        }
        replications = sorted({key[0] for key in lookup})
        for metric, (label, direction) in METRICS.items():
            primary = np.asarray(
                [float(lookup[(rep, PRIMARY_METHOD)][metric]) for rep in replications]
            )
            for comparator in COMPARATORS:
                reference = np.asarray(
                    [float(lookup[(rep, comparator)][metric]) for rep in replications]
                )
                valid = np.isfinite(primary) & np.isfinite(reference)
                raw_difference = primary[valid] - reference[valid]
                benefit = direction * raw_difference
                ci_low, ci_high = _bootstrap_interval(
                    raw_difference, rng, bootstrap_samples
                )
                wins = int(np.sum(benefit > 1e-12))
                losses = int(np.sum(benefit < -1e-12))
                ties = int(benefit.size - wins - losses)
                output.append(
                    {
                        "scenario": scenario,
                        "metric": metric,
                        "metric_label": label,
                        "primary_method": PRIMARY_METHOD,
                        "comparator": comparator,
                        "n_pairs": int(benefit.size),
                        "primary_mean": float(np.mean(primary[valid])),
                        "comparator_mean": float(np.mean(reference[valid])),
                        "mean_difference_primary_minus_comparator": float(
                            np.mean(raw_difference)
                        ),
                        "bootstrap_ci_low": ci_low,
                        "bootstrap_ci_high": ci_high,
                        "wins": wins,
                        "ties": ties,
                        "losses": losses,
                        "exact_sign_pvalue": _exact_sign_pvalue(wins, losses),
                    }
                )
    for metric in METRICS:
        family = [row for row in output if row["metric"] == metric]
        ranked = sorted(
            enumerate(family), key=lambda item: float(item[1]["exact_sign_pvalue"])
        )
        running_max = 0.0
        adjusted_by_identity: dict[int, float] = {}
        family_size = len(family)
        for rank, (identity, row) in enumerate(ranked):
            adjusted = min(
                1.0,
                float(row["exact_sign_pvalue"]) * (family_size - rank),
            )
            running_max = max(running_max, adjusted)
            adjusted_by_identity[identity] = running_max
        for identity, row in enumerate(family):
            row["holm_adjusted_sign_pvalue"] = adjusted_by_identity[identity]
    return output


def _student_t_975(degrees_of_freedom: int) -> float:
    """Cornish-Fisher approximation to the 97.5% Student-t quantile."""

    if degrees_of_freedom <= 0:
        return float("nan")
    z = NormalDist().inv_cdf(0.975)
    df = float(degrees_of_freedom)
    return (
        z
        + (z**3 + z) / (4.0 * df)
        + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)
        + (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z)
        / (384.0 * df**3)
    )


def monte_carlo_summary(
    rows: list[dict[str, str]], mcse_target: float
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    methods = (PRIMARY_METHOD, *COMPARATORS)
    for scenario in SCENARIOS:
        for method in methods:
            group = [
                row
                for row in rows
                if row["scenario"] == scenario and row["method"] == method
            ]
            for metric, (label, _) in METRICS.items():
                values = np.asarray([float(row[metric]) for row in group], dtype=float)
                values = values[np.isfinite(values)]
                n = int(values.size)
                mean = float(np.mean(values))
                sd = float(np.std(values, ddof=1)) if n > 1 else float("nan")
                mcse = sd / math.sqrt(n) if n > 1 else float("nan")
                critical = _student_t_975(n - 1)
                output.append(
                    {
                        "scenario": scenario,
                        "method": method,
                        "metric": metric,
                        "metric_label": label,
                        "n": n,
                        "mean": mean,
                        "sd": sd,
                        "median": float(np.median(values)),
                        "q1": float(np.quantile(values, 0.25)),
                        "q3": float(np.quantile(values, 0.75)),
                        "mcse": mcse,
                        "mean_ci_low": mean - critical * mcse,
                        "mean_ci_high": mean + critical * mcse,
                        "mcse_target": mcse_target,
                        "mcse_target_met": bool(mcse <= mcse_target),
                    }
                )
    return output


def _write_csv(rows: list[dict[str, object]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(
    comparisons: list[dict[str, object]], replication_count: int, path: Path
) -> None:
    global_rows = [row for row in comparisons if row["metric"] == "global_ari"]
    lines = [
        "# Main simulation paired analysis",
        "",
        f"Each scenario contains {replication_count} paired, independently generated datasets. "
        "The table reports Full-C minus comparator Global ARI; positive differences favor Full-C.",
        "",
        "| Scenario | Comparator | Full-C mean | Comparator mean | Paired difference | Bootstrap 95% CI | W/T/L | Exact sign p | Holm p |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in global_rows:
        lines.append(
            "| {scenario} | {comparator} | {primary_mean:.3f} | "
            "{comparator_mean:.3f} | {difference:.3f} | [{low:.3f}, {high:.3f}] | "
            "{wins}/{ties}/{losses} | {pvalue:.2e} | {holm:.2e} |".format(
                scenario=row["scenario"],
                comparator=row["comparator"],
                primary_mean=row["primary_mean"],
                comparator_mean=row["comparator_mean"],
                difference=row["mean_difference_primary_minus_comparator"],
                low=row["bootstrap_ci_low"],
                high=row["bootstrap_ci_high"],
                wins=row["wins"],
                ties=row["ties"],
                losses=row["losses"],
                pvalue=row["exact_sign_pvalue"],
                holm=row["holm_adjusted_sign_pvalue"],
            )
        )
    lines.extend(
        [
            "",
            "The bootstrap interval quantifies uncertainty in the paired mean difference. "
            "Holm adjustment is applied within the six scenario-by-comparator tests for each metric.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mcse_markdown(rows: list[dict[str, object]], path: Path) -> None:
    selected = [row for row in rows if row["metric"] == "global_ari"]
    lines = [
        "# Main simulation Monte Carlo precision",
        "",
        "Intervals are Student-t approximations for the Monte Carlo mean across independently generated replications.",
        "",
        "| Scenario | Method | N | Mean | SD | MCSE | Mean 95% CI | Target met |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in selected:
        lines.append(
            "| {scenario} | {method} | {n} | {mean:.3f} | {sd:.3f} | "
            "{mcse:.4f} | [{low:.3f}, {high:.3f}] | {target} |".format(
                scenario=row["scenario"],
                method=row["method"],
                n=row["n"],
                mean=row["mean"],
                sd=row["sd"],
                mcse=row["mcse"],
                low=row["mean_ci_low"],
                high=row["mean_ci_high"],
                target="yes" if row["mcse_target_met"] else "no",
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _distribution(rows: list[dict[str, str]], field: str) -> np.ndarray:
    values = np.asarray([float(row[field]) for row in rows], dtype=float)
    return values[np.isfinite(values)]


def _mean_sd_text(values: np.ndarray) -> str:
    if not values.size:
        return "N/A"
    sd = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
    return f"{float(np.mean(values)):.3f} ({sd:.3f})"


def _median_iqr_text(values: np.ndarray) -> str:
    if not values.size:
        return "N/A"
    return (
        f"{float(np.median(values)):.3f} "
        f"[{float(np.quantile(values, 0.25)):.3f}, "
        f"{float(np.quantile(values, 0.75)):.3f}]"
    )


def _write_publication_markdown(
    rows: list[dict[str, str]], replication_count: int, path: Path
) -> None:
    lines = [
        "# Publication-scale main simulation results",
        "",
        f"Each scenario contains {replication_count} independent paired replications. "
        "ARI, oracle quantities, test PLL and correspondence errors are mean (SD). "
        "SSKL is median [Q1, Q3] because symmetric KL is unbounded and right-skewed.",
        "",
        "| Scenario | Method | Global ARI ↑ | Oracle ARI ↑ | Oracle gap ↓ | Source ARI ↑ | Test PLL ↑ | Source HMM SSKL ↓ | C MAE ↓ | C RMSE ↓ | Conv. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario in SCENARIOS:
        for method in (PRIMARY_METHOD, *COMPARATORS):
            group = [
                row
                for row in rows
                if row["scenario"] == scenario and row["method"] == method
            ]
            lines.append(
                "| {scenario} | {method} | {global_ari} | {oracle} | {gap} | "
                "{source_ari} | {pll} | {sskl} | {c_mae} | {c_rmse} | {conv} |".format(
                    scenario=scenario,
                    method=method,
                    global_ari=_mean_sd_text(_distribution(group, "global_ari")),
                    oracle=_mean_sd_text(
                        _distribution(group, "label_oracle_global_ari")
                    ),
                    gap=_mean_sd_text(
                        _distribution(group, "global_ari_oracle_gap")
                    ),
                    source_ari=_mean_sd_text(
                        _distribution(group, "mean_source_ari")
                    ),
                    pll=_mean_sd_text(_distribution(group, "test_pll")),
                    sskl=_median_iqr_text(_distribution(group, "source_sskl")),
                    c_mae=_mean_sd_text(_distribution(group, "correspondence_mae")),
                    c_rmse=_mean_sd_text(
                        _distribution(group, "correspondence_rmse")
                    ),
                    conv=f"{float(np.mean(_distribution(group, 'converged'))):.3f}",
                )
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path]:
    input_path = Path(args.input).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(input_path)
    replication_count = validate_design(rows)
    comparisons = paired_comparisons(
        rows,
        bootstrap_samples=args.bootstrap_samples,
        random_state=args.seed,
    )
    mcse_rows = monte_carlo_summary(rows, args.mcse_target)
    csv_path = output_dir / "main_paired_comparisons.csv"
    markdown_path = output_dir / "main_paired_analysis.md"
    mcse_csv_path = output_dir / "main_monte_carlo_summary.csv"
    mcse_markdown_path = output_dir / "main_monte_carlo_precision.md"
    publication_path = output_dir / "main_publication_table.md"
    _write_csv(comparisons, csv_path)
    _write_markdown(comparisons, replication_count, markdown_path)
    _write_csv(mcse_rows, mcse_csv_path)
    _write_mcse_markdown(mcse_rows, mcse_markdown_path)
    _write_publication_markdown(rows, replication_count, publication_path)
    return (
        csv_path,
        markdown_path,
        mcse_csv_path,
        mcse_markdown_path,
        publication_path,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument(
        "--mcse-target",
        type=float,
        default=0.01,
        help="pre-specified Monte Carlo precision target from the submission protocol",
    )
    return parser


if __name__ == "__main__":
    for result_path in run(build_parser().parse_args()):
        print(result_path)
