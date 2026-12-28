"""Rebuild the numerical figures from distributed tables. The diagram is typeset in TeX."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os
from pathlib import Path
from typing import Iterable, Sequence
ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
PACKAGE = ROOT / "outputs"
FIGURES = PACKAGE / "figures"
FIGURE_DATA = PACKAGE / "plot_data"
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE / ".mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch, Rectangle
import numpy as np
MAIN_RAW=REF / "main/main_raw.csv"
NESTED_SUMMARY=REF / "nested/results/nested_correspondence_summary.csv"
TRUTH_SUMMARY=REF / "nested/results/nested_truth_summary.csv"
TRUTH_PAIRS=REF / "nested/results/nested_truth_paired_contrasts.csv"
DIM_RAW=REF / "dimension/dimension_misspecification_raw.csv"
PETER_STABILITY=REF / "eye/label_stability_pairs.csv"
BLUE = "#2F6BDB"
ORANGE = "#D97706"
GREEN = "#138A72"
SLATE = "#687386"
PURPLE = "#8B5FBF"
INK = "#202631"
MUTED = "#5D6777"
GRID = "#DDE2E9"
PALE = "#EEF4FD"
STATE_COLOURS = ("#2F6BDB", "#D97706", "#138A72")

METHODS = (
    ("Full-C AEC-ST-HHMM", "PC-HMM", BLUE, "D"),
    ("BCC-HMM", "BCC-HMM", SLATE, "o"),
    ("EMHMM with co-clustering", "VBHEM with co-clustering", ORANGE, "s"),
)
SCENARIOS = (
    ("high_consensus", "High consensus"),
    ("systematic_heterogeneity", "Systematic heterogeneity"),
    ("unequal_length_missing", "Unequal length / missingness"),
)
ABLATIONS = (
    ("M0", "M0: complete consensus", SLATE, "o"),
    ("M1", "M1: same-hierarchy scalar correspondence", PURPLE, "s"),
    ("M2", "M2: group-specific adherence", GREEN, "^"),
    ("M3", "M3: full directional correspondence", BLUE, "D"),
)


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.edgecolor": INK,
            "axes.linewidth": 0.75,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def quiet(ax: plt.Axes, *, xgrid: bool = False, ygrid: bool = True) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.65, zorder=0)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.65, zorder=0)


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=10.5, pad=8)


def deterministic_offsets(ids: Sequence[int], width: float = 0.18) -> np.ndarray:
    """Fixed, zero-mean offsets keyed only by archived integer identifiers."""
    values = np.asarray(ids, dtype=int)
    lanes = ((values * 37 + 11) % 101) / 100.0 - 0.5
    return width * 2.0 * lanes


def tukey_box(
    ax: plt.Axes,
    values: np.ndarray,
    position: float,
    colour: str,
    width: float = 0.50,
) -> None:
    """Draw a conventional Tukey boxplot while retaining all raw points separately."""
    ax.boxplot(
        [values], positions=[position], widths=width, whis=1.5,
        patch_artist=True, showfliers=False, manage_ticks=False,
        boxprops={
            "facecolor": mpl.colors.to_rgba(colour, 0.20),
            "edgecolor": colour,
            "linewidth": 1.0,
            "zorder": 2,
        },
        medianprops={"color": colour, "linewidth": 1.5, "zorder": 3},
        whiskerprops={"color": colour, "linewidth": 0.9, "zorder": 2},
        capprops={"color": colour, "linewidth": 0.9, "zorder": 2},
    )
    ax.scatter(
        [position], [float(np.mean(values))], marker="D", s=35,
        facecolor="white", edgecolor=colour, lw=1.0, zorder=5,
    )


def save(fig: plt.Figure, stem: str, *, dpi: int = 320, diagnostic: bool = False) -> Path:
    folder = FIGURES / "diagnostics" if diagnostic else FIGURES
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{stem}.pdf"
    fig.savefig(output, bbox_inches="tight", pad_inches=0.04, dpi=dpi)
    plt.close(fig)
    return output


def write_plot_data(stem: str, records: Sequence[dict[str, object]]) -> Path:
    """Write the exact values used by one revised figure."""
    if not records:
        raise ValueError(f"No plot-data records supplied for {stem}")
    FIGURE_DATA.mkdir(parents=True, exist_ok=True)
    output = FIGURE_DATA / f"{stem}.csv"
    fieldnames = list(records[0])
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return output


def main_distribution() -> Path:
    data = rows(MAIN_RAW)
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 3.55), sharey=True)
    all_values = np.asarray([float(item["global_ari"]) for item in data], dtype=float)
    lower = min(-0.02, math.floor((float(np.min(all_values)) - 0.03) * 20) / 20)
    for index, ((scenario, title), ax) in enumerate(zip(SCENARIOS, axes)):
        ax.set_title(f"({chr(97 + index)})", loc="left", fontsize=10.5, pad=8)
        for method_index, (method, _, colour, _) in enumerate(METHODS):
            subset = sorted(
                [item for item in data if item["scenario"] == scenario and item["method"] == method],
                key=lambda item: int(item["replication"]),
            )
            values = np.asarray([float(item["global_ari"]) for item in subset])
            ids = [int(item["replication"]) for item in subset]
            position = method_index + 1
            ax.scatter(
                position + deterministic_offsets(ids, 0.16), values,
                s=6.5, color=colour, alpha=0.22, edgecolors="none", zorder=1,
            )
            tukey_box(ax, values, position, colour, width=0.50)
            nonconverged = [item for item in subset if float(item["converged"]) == 0.0]
            if nonconverged:
                nonconverged_ids = [int(item["replication"]) for item in nonconverged]
                nonconverged_values = np.asarray(
                    [float(item["global_ari"]) for item in nonconverged], dtype=float,
                )
                ax.scatter(
                    position + deterministic_offsets(nonconverged_ids, 0.16),
                    nonconverged_values,
                    marker="o", s=19, facecolors="white", edgecolors=colour,
                    linewidths=0.9, zorder=4,
                )
        ax.set_xticks([1, 2, 3], ["PC", "BCC", "VBHEM"], rotation=25, ha="right")
        ax.set_xlim(0.45, 3.55)
        ax.set_ylim(lower, 1.03)
        quiet(ax)
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Consensus ARI")
    legend = [
        Line2D([0], [0], marker=marker, color=colour, markerfacecolor=colour, lw=0,
               markersize=6.5, label=label)
        for _, label, colour, marker in METHODS
    ]
    legend.append(Line2D([0], [0], marker="D", color=INK, markerfacecolor="white", lw=0,
                         markersize=5.0, label="Mean"))
    fig.legend(handles=legend, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.09, right=0.995, top=0.92, bottom=0.27, wspace=0.13)
    return save(fig, "simulation_global_ari_distributions", diagnostic=True)


def nested_overview() -> Path:
    main_summary = rows(NESTED_SUMMARY)
    truth_summary = rows(TRUTH_SUMMARY)
    truth_pairs = rows(TRUTH_PAIRS)
    settings = [
        ("high_consensus", "High consensus", "Main scenarios", main_summary),
        ("systematic_heterogeneity", "Systematic heterogeneity", "Main scenarios", main_summary),
        ("unequal_length_missing", "Unequal length / missing", "Main scenarios", main_summary),
        ("T0", "T0: Complete consensus", "Mechanism controls", truth_summary),
        ("T1", "T1: Source-specific adherence", "Mechanism controls", truth_summary),
        ("T2", "T2: Group-specific adherence", "Mechanism controls", truth_summary),
        ("T3", "T3: Unrestricted correspondence", "Mechanism controls", truth_summary),
    ]

    absolute_records = []
    for scenario, label, group, source in settings:
        for model, model_label, _, _ in ABLATIONS:
            match = [item for item in source if item["scenario"] == scenario and item["model"] == model]
            if len(match) != 1:
                raise ValueError(f"Missing nested summary for {scenario}/{model}")
            absolute_records.append({
                "panel": "A-B", "record_type": "absolute_mean",
                "scenario_group": group, "scenario": scenario,
                "scenario_label": label, "comparison": model,
                "metric": "consensus_ari", "effect_orientation": "higher_is_better",
                "estimate": match[0]["global_ari_mean"], "ci_low": "", "ci_high": "",
                "n_pairs": match[0]["global_ari_n"],
                "interval_type": "none; panel shows archived means",
            })

    targeted_requests = [
        ("C", "T2", "M2-M1", "global_ari"),
        ("C", "T3", "M3-M2", "global_ari"),
        ("D", "T2", "M2-M1", "c_mae"),
        ("D", "T3", "M3-M2", "c_mae"),
    ]
    targeted_records = []
    for panel, scenario, contrast, metric in targeted_requests:
        match = [item for item in truth_pairs if item["scenario"] == scenario
                 and item["contrast"] == contrast and item["metric"] == metric]
        if len(match) != 1:
            raise ValueError(f"Missing targeted paired contrast for {scenario}/{contrast}/{metric}")
        item = match[0]
        # The archive key is always richer-simpler. The archived estimates and
        # endpoints are already oriented as benefits, including MAE reduction.
        richer, simpler = item["richer_model"], item["simpler_model"]
        orientation = "richer_minus_simpler" if metric == "global_ari" else "simpler_minus_richer"
        if contrast != f"{richer}-{simpler}" or item["benefit_orientation"].split()[0] != orientation:
            raise ValueError(f"Unexpected contrast orientation: {item}")
        first, second = (richer, simpler) if metric == "global_ari" else (simpler, richer)
        targeted_records.append({
            "panel": panel, "record_type": "paired_contrast",
            "scenario_group": "Generator-matched increments", "scenario": scenario,
            "scenario_label": f"{scenario}: {first} − {second}", "comparison": contrast,
            "metric": "consensus_ari_difference" if metric == "global_ari" else "correspondence_mae_reduction",
            "effect_orientation": (
                "more_flexible_minus_simpler; positive_favors_flexibility"
                if metric == "global_ari"
                else "simpler_minus_more_flexible; positive_favors_flexibility"
            ),
            "estimate": item["estimate"], "ci_low": item["bootstrap_ci_low"],
            "ci_high": item["bootstrap_ci_high"], "n_pairs": item["n_pairs"],
            "interval_type": "paired percentile-bootstrap 95% CI",
        })
    checks = {
        ("T2", "M2-M1", "consensus_ari_difference"): (0.066, 0.055, 0.077),
        ("T3", "M3-M2", "consensus_ari_difference"): (0.014, 0.002, 0.025),
        ("T2", "M2-M1", "correspondence_mae_reduction"): (0.042, 0.041, 0.044),
        ("T3", "M3-M2", "correspondence_mae_reduction"): (0.006, 0.004, 0.007),
    }
    for item in targeted_records:
        rounded = tuple(round(float(item[key]), 3) for key in ("estimate", "ci_low", "ci_high"))
        expected = checks[(item["scenario"], item["comparison"], item["metric"])]
        if rounded != expected:
            raise ValueError(f"Nested contrast does not match manuscript check: {item}")

    means = {(item["scenario"], item["comparison"]): float(item["estimate"])
             for item in absolute_records}
    if not all(means[(scenario, "M1")] > means[(scenario, "M3")]
               for scenario in ("high_consensus", "systematic_heterogeneity", "unequal_length_missing", "T3")):
        raise ValueError("Required M1-versus-M3 ordering is not present in archived means")
    if not means[("T3", "M1")] > means[("T3", "M3")] > means[("T3", "M2")]:
        raise ValueError("Required complete T3 ordering M1 > M3 > M2 is absent")
    truth_c_mae = {
        (item["scenario"], item["model"]): float(item["c_mae_mean"])
        for item in truth_summary
    }
    if not truth_c_mae[("T3", "M1")] < truth_c_mae[("T3", "M3")]:
        raise ValueError("Required unfavorable T3 correspondence-MAE ordering M1 < M3 is absent")
    for scenario, contrast in (("T2", "M2-M1"), ("T3", "M3-M2")):
        for metric in ("source_ari", "test_pll"):
            match = [item for item in truth_pairs if item["scenario"] == scenario
                     and item["contrast"] == contrast and item["metric"] == metric]
            if len(match) != 1:
                raise ValueError(f"Missing secondary contrast for {scenario}/{contrast}/{metric}")
            low = float(match[0]["bootstrap_ci_low"])
            high = float(match[0]["bootstrap_ci_high"])
            if not low <= 0.0 <= high:
                raise ValueError(
                    f"Expected interval spanning zero for {scenario}/{contrast}/{metric}, got [{low}, {high}]"
                )
    write_plot_data(
        "nested_correspondence_overview_data",
        absolute_records + targeted_records,
    )

    # Profile plots encode absolute means by position on a shared scale; the
    # two forest panels then separate clustering recovery from correspondence
    # recovery. This avoids asking readers to decode a heatmap and two metrics
    # on one effect axis.
    fig = plt.figure(figsize=(7.25, 6.05))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.24, 1.0], hspace=0.60, wspace=0.36)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    model_keys = [model for model, *_ in ABLATIONS]
    x = np.arange(len(model_keys), dtype=float)
    xlabels = ("M0\ncomplete", "M1\nscalar", "M2\ngroup", "M3\nfull")

    # Axes fractions preserve the final direct labels independently of the ARI scale.
    main_styles = (
        ("high_consensus", "High consensus", BLUE, "o", "-", (0.42883415433, 0.87893715199)),
        ("systematic_heterogeneity", "Heterogeneity", ORANGE, "s", (0, (5, 2)), (0.44760810069, 0.53192028156)),
        ("unequal_length_missing", "Unequal/missing", GREEN, "^", (0, (2, 2)), (0.41810618498, 0.21588706028)),
    )
    def profile_panel(ax: plt.Axes, profiles: Sequence[tuple], title: str,
                      *, matched_rings: bool = False) -> None:
        for scenario, label, colour, marker, linestyle, position in profiles:
            values = np.asarray([means[(scenario, model)] for model in model_keys])
            ax.plot(x, values, color=colour, marker=marker, linestyle=linestyle,
                    linewidth=1.55, markersize=5.8, markeredgecolor="white",
                    markeredgewidth=0.65, zorder=3)
            # Keep direct labels in the open space above or below each series.
            # The full width is then available for the four model tick labels.
            ax.text(*position, label, color=colour, fontsize=10.5,
                    transform=ax.transAxes, ha="left", va="baseline", zorder=6)
            if matched_rings:
                matched_index = int(scenario[1])
                ax.scatter(matched_index, values[matched_index], s=104,
                           facecolors="none", edgecolors=INK, linewidths=1.15,
                           zorder=5)
        ax.set_xticks(x, xlabels)
        ax.set_xlim(-0.25, 3.25)
        ax.set_ylim(0.28, 1.035)
        ax.set_xlabel("Fitted restriction (simpler  →  flexible)", fontsize=11.8)
        ax.set_title(title, loc="left", pad=8, fontsize=13.0)
        quiet(ax, ygrid=True)
        ax.tick_params(axis="x", length=0, labelsize=10.7, pad=5)
        ax.tick_params(axis="y", labelsize=10.8)

    profile_panel(ax_a, main_styles, "(a)  Main scenarios")
    ax_a.set_ylabel("Mean consensus ARI\n(higher is better)", fontsize=12.0)

    # Controls are shown as a grouped horizontal dot plot: rows identify the
    # generating mechanism and symbols identify the fitted restriction. This
    # prevents the four crossing profiles from becoming a spaghetti plot.
    control_rows = (
        ("T0", "T0\ncomplete"),
        ("T1", "T1\nscalar"),
        ("T2", "T2\ngroup"),
        ("T3", "T3\nfull"),
    )
    y_base = np.asarray([2.70, 1.80, 0.90, 0.0])
    # Separate fitted models vertically within each categorical truth row.
    # The larger spacing is purely visual and prevents nearly equal ARI values
    # from obscuring one another, especially under T0.
    model_offsets = {"M0": 0.30, "M1": 0.10, "M2": -0.10, "M3": -0.30}
    model_style = {
        model: (colour, marker) for model, _, colour, marker in ABLATIONS
    }
    for yy in y_base:
        ax_b.hlines(yy, 0.28, 1.02, color=GRID, linewidth=0.8, zorder=0)
    for row_index, (scenario, _) in enumerate(control_rows):
        for model in model_keys:
            value = means[(scenario, model)]
            colour, marker = model_style[model]
            point_y = y_base[row_index] + model_offsets[model]
            ax_b.scatter(
                value, point_y,
                s=46,
                marker=marker,
                color=colour,
                edgecolor="white",
                linewidth=0.65,
                zorder=3,
            )
    ax_b.set_yticks(y_base, [label for _, label in control_rows])
    ax_b.set_ylim(-0.42, 3.78)
    ax_b.set_xlim(0.28, 1.04)
    ax_b.set_xticks([0.3, 0.5, 0.7, 0.9, 1.0])
    ax_b.set_xlabel("Mean consensus ARI (higher is better)", fontsize=11.8)
    ax_b.set_title("(b)  Control scenarios", loc="left", pad=8, fontsize=13.0)
    ax_b.tick_params(axis="x", labelsize=10.6)
    ax_b.tick_params(axis="y", length=0, labelsize=9.7)
    quiet(ax_b, xgrid=True, ygrid=False)
    model_handles = [
        Line2D([0], [0], marker=marker, color=colour, markerfacecolor=colour,
               markeredgecolor="white", lw=0, markersize=6.5, label=model)
        for model, _, colour, marker in ABLATIONS
    ]
    ax_b.legend(handles=model_handles, frameon=False, ncol=4,
                loc="upper left", bbox_to_anchor=(0.01, 0.995),
                fontsize=9.5, handletextpad=0.25,
                columnspacing=0.70, borderaxespad=0.0)

    targeted_by_key = {
        (item["scenario"], item["metric"]): item for item in targeted_records
    }

    def effect_panel(ax: plt.Axes, metric: str, title: str, xlabel: str,
                     xlim: tuple[float, float], xticks: Sequence[float]) -> None:
        rows_to_plot = (
            ("T2", targeted_by_key[("T2", metric)]["scenario_label"], GREEN, "^"),
            ("T3", targeted_by_key[("T3", metric)]["scenario_label"], BLUE, "D"),
        )
        y = np.asarray([1.0, 0.0])
        for yy, (scenario, _, colour, marker) in zip(y, rows_to_plot):
            item = targeted_by_key[(scenario, metric)]
            estimate = float(item["estimate"])
            low = float(item["ci_low"])
            high = float(item["ci_high"])
            ax.errorbar(estimate, yy, xerr=[[estimate - low], [high - estimate]],
                        fmt=marker, color=colour, markerfacecolor=colour,
                        markeredgecolor=INK, markeredgewidth=0.5, markersize=6.5,
                        elinewidth=1.45, capsize=3.2, capthick=1.05, zorder=3)
            ax.text(0.98, yy + 0.22,
                    f"{estimate:+.3f} [{low:+.3f}, {high:+.3f}]",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10.7, ha="right", va="bottom", color=INK)
        ax.axvline(0, color=INK, lw=0.9, linestyle=(0, (3, 3)), zorder=1)
        ax.set_yticks(y, [label for _, label, _, _ in rows_to_plot])
        ax.set_ylim(-0.47, 1.47)
        ax.set_xlim(*xlim)
        ax.set_xticks(xticks)
        ax.set_xlabel(xlabel, fontsize=11.7)
        ax.set_title(title, loc="left", pad=8, fontsize=13.0)
        quiet(ax, xgrid=True, ygrid=False)
        ax.tick_params(axis="x", labelsize=10.6)
        ax.tick_params(axis="y", length=0, labelsize=10.8)

    effect_panel(
        ax_c, "consensus_ari_difference",
        "(c)  Consensus ARI effect",
        "Paired consensus ARI change\n(more flexible − simpler)",
        (-0.010, 0.090), (0.00, 0.02, 0.04, 0.06, 0.08),
    )
    effect_panel(
        ax_d, "correspondence_mae_reduction",
        "(d)  Correspondence MAE effect",
        "Paired correspondence MAE reduction\n(simpler − more flexible)",
        (-0.006, 0.052), (0.00, 0.01, 0.02, 0.03, 0.04, 0.05),
    )
    fig.subplots_adjust(left=0.105, right=0.99, top=0.98, bottom=0.11)
    return save(fig, "nested_correspondence_overview")


def _draw_distribution_panel(
    ax: plt.Axes,
    data: list[dict[str, str]],
    fits: Sequence[str],
    field: str,
    labels: Sequence[str],
    letter: str,
    title: str,
) -> None:
    panel_title(ax, letter, title)
    for index, fit in enumerate(fits, start=1):
        subset = sorted([item for item in data if item["fit_name"] == fit], key=lambda item: int(item["replication"]))
        values = np.asarray([float(item[field]) for item in subset])
        ids = [int(item["replication"]) for item in subset]
        colour = BLUE if fit == "K3H2" else SLATE
        if fit == "K3H2":
            ax.axvspan(index - 0.43, index + 0.43, color=PALE, zorder=0)
        ax.scatter(index + deterministic_offsets(ids, 0.13), values, s=8.5,
                   color=colour, alpha=0.38, edgecolors="none", zorder=1)
        tukey_box(ax, values, index, colour, width=0.46)
    ax.set_xticks(range(1, len(fits) + 1), labels)
    ax.set_xlim(0.48, len(fits) + 0.52)
    quiet(ax)
    ax.tick_params(axis="x", length=0)


def dimension_distribution() -> Path:
    data = rows(DIM_RAW)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.45))
    all_fits = ("K2H2", "K3H2", "K4H2", "K3H1", "K3H3")
    all_labels = ("(2,2)", "(3,2)", "(4,2)", "(3,1)", "(3,3)")
    _draw_distribution_panel(axes[0, 0], data, all_fits, "global_ari", all_labels,
                             "A", "Consensus ARI")
    _draw_distribution_panel(axes[0, 1], data, all_fits, "test_pll", all_labels,
                             "B", "Test log predictive likelihood")
    _draw_distribution_panel(axes[1, 0], data, ("K2H2", "K3H2", "K4H2"),
                             "min_global_cluster_mass", ("K=2", "K=3", "K=4"),
                             "C", "Minimum consensus-group mass (H=2)")
    _draw_distribution_panel(axes[1, 1], data, ("K3H1", "K3H2", "K3H3"),
                             "min_parent_state_occupancy", ("H=1", "H=2", "H=3"),
                             "D", "Minimum parent-state occupancy (K=3)")
    axes[0, 0].set_ylabel("Adjusted Rand index")
    axes[0, 1].set_ylabel("LPD / observation")
    axes[1, 0].set_ylabel("Minimum mass")
    axes[1, 1].set_ylabel("Minimum occupancy")
    fig.text(0.5, 0.018, "Fitted dimensions (K,H); pale blue marks the generating dimensions (3,2)",
             ha="center", fontsize=9.0, color=MUTED)
    fig.subplots_adjust(left=0.10, right=0.995, top=0.98, bottom=0.10, hspace=0.40, wspace=0.29)
    return save(fig, "dimension_misspecification", diagnostic=True)


def partition_stability() -> Path:
    data = rows(PETER_STABILITY)
    specifications = (
        ("PC-HMM, across holdout splits", "APC-HMM within-method cross-mask", BLUE),
        ("VBHEM with co-clustering\nacross holdout splits", "Original MATLAB VBHEM within-method cross-mask", ORANGE),
        ("PC-HMM vs VBHEM\nwith co-clustering, same split", "same-mask cross-method", PURPLE),
    )
    positions = (2.25, 1.25, 0.0)
    fig, ax = plt.subplots(figsize=(7.25, 2.65))
    for position, (_, comparison, colour) in zip(positions, specifications):
        values = np.asarray(
            [float(item["ari"]) for item in data if item["comparison"] == comparison],
            dtype=float,
        )
        if values.size != (10 if comparison == "same-mask cross-method" else 45) or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid stability values for {comparison}")
        low, q1, median, q3, high = np.quantile(values, (0, 0.25, 0.5, 0.75, 1))
        ax.hlines(position, low, high, color=colour, lw=1.5, zorder=2)
        ax.vlines((low, high), position - 0.09, position + 0.09,
                  color=colour, lw=1.2, zorder=2)
        ax.hlines(position, q1, q3, color=colour, lw=8.0, zorder=3)
        ax.scatter(median, position, marker="D", s=54, facecolor="white",
                   edgecolor=colour, linewidth=1.6, zorder=4)

    ax.axhline(0.60, color=GRID, lw=0.9)
    ax.set_yticks(positions, [item[0] for item in specifications])
    ax.set_xlim(0.40, 1.01)
    ax.set_xticks(np.arange(0.4, 1.01, 0.1))
    ax.set_ylim(-0.45, 2.70)
    ax.set_xlabel("Adjusted Rand index (ARI)", fontsize=11.5)
    ax.tick_params(axis="x", labelsize=10.8)
    ax.tick_params(axis="y", labelsize=10.8, length=0, pad=8)
    quiet(ax, xgrid=True, ygrid=False)
    fig.subplots_adjust(left=0.37, right=0.985, top=0.95, bottom=0.25)
    return save(fig, "peter_label_stability")


@mpl.rc_context()
def matrix_audit(frame):
    """Use the supplementary figure's own font and layout settings."""
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 13.5,
            "axes.labelsize": 15.0,
            "axes.titlesize": 14.5,
            "xtick.labelsize": 13.5,
            "ytick.labelsize": 13.5,
            "legend.fontsize": 13.0,
            "axes.titlepad": 8.0,
            "axes.labelpad": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#303030",
            "text.color": "#202020",
            "axes.labelcolor": "#202020",
            "xtick.color": "#202020",
            "ytick.color": "#202020",
        }
    )
    sub = sorted((row for row in frame if row["scenario"] == "systematic_heterogeneity"
                  and int(row["rep"]) == 1), key=lambda r: r["model"])
    if [r["model"] for r in sub] != ["M0", "M1", "M2", "M3"]:
        raise ValueError("Expected four aligned fits for replication 1")
    truth = np.asarray(json.loads(sub[0]["true_C"]), dtype=float)[0]
    matrices = [("Truth", truth)]
    for row in sub:
        matrices.append((row["model"], np.asarray(json.loads(row["aligned_estimated_C"]), dtype=float)[0]))
    fig = plt.figure(figsize=(7.1, 5.6))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.07], hspace=0.46, wspace=0.42)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[0, 2]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]
    fig.add_subplot(grid[1, 2]).axis("off")
    color_axis = fig.add_subplot(grid[:, 3])
    image = None
    for ax, (title, matrix) in zip(axes, matrices):
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="cividis")
        ax.set_title(title)
        ax.set_xticks(range(matrix.shape[1]), [f"Z{k+1}" for k in range(matrix.shape[1])])
        ax.set_yticks(range(matrix.shape[0]), [f"G{k+1}" for k in range(matrix.shape[0])])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                color = "white" if matrix[i, j] < 0.45 else "black"
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", color=color, fontsize=13.5)
    assert image is not None
    fig.colorbar(image, cax=color_axis, label="Probability")
    fig.suptitle("Fixed audit case: systematic heterogeneity, replication 1, source 1", fontsize=15.0)
    fig.subplots_adjust(left=0.075, right=0.93, top=0.88, bottom=0.10)
    FIGURES.mkdir(parents=True, exist_ok=True)
    output = FIGURES / "nested_correspondence_matrix_audit.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    return output

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", action="store_true",
                        help="Also draw the optional main and dimension distributions")
    args = parser.parse_args()
    style()
    for plot in (nested_overview, partition_stability):
        print(plot())
    print(matrix_audit(rows(REF / "nested/results/nested_correspondence_replications.csv")))
    if args.diagnostics:
        for plot in (main_distribution, dimension_distribution):
            print(plot())
