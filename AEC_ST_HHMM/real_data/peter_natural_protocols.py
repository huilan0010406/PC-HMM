"""Feasibility audit for evaluation protocols on the original Peter cell structure.

The source is one stimulus image, not the broader m/n image family.  Thus each
observed participant--source cell contains one short fixation sequence.  This
module evaluates three validation designs without changing that grain:

1. complete participant--source cell holdout;
2. contiguous suffix holdout within each scanpath;
3. subject bootstrap/multi-start stability.

It reports feasibility and the estimand of each design.  It deliberately does
not treat any ARI as recovery accuracy because the Peter data contain no
verified global participant labels.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np


import os
DEFAULT_DATA_DIR = Path(os.environ.get("PC_HMM_EYE_DIR", "private/eye"))


def _pandas() -> Any:
    import pandas as pd

    return pd


def load_stimulus_source_data(
    data_dir: Path,
) -> tuple[list[list[np.ndarray | None]], list[int], list[str], np.ndarray]:
    """Load 120 stimulus sources with one cleaned scanpath in every observed cell."""

    pd = _pandas()
    fixations = pd.read_excel(data_dir / "fixations-new.xlsx", sheet_name="fixations")
    boxes = pd.read_excel(data_dir / "stimuli-info.xlsx").set_index("StimuliID")[
        ["Xlo", "Xhi", "Ylo", "Yhi"]
    ]
    required = {"StimuliID", "TrialID", "SubjectID", "FixX", "FixY"}
    if not required.issubset(fixations.columns):
        raise ValueError("fixations workbook is missing required EMHMM columns")
    fixations = fixations.join(boxes, on="StimuliID", how="left")
    finite = np.isfinite(fixations["FixX"]) & np.isfinite(fixations["FixY"])
    in_box = (
        (fixations["FixX"] >= fixations["Xlo"])
        & (fixations["FixX"] <= fixations["Xhi"])
        & (fixations["FixY"] >= fixations["Ylo"])
        & (fixations["FixY"] <= fixations["Yhi"])
    )
    fixations = fixations.loc[finite & in_box].copy()
    if fixations[["Xlo", "Xhi", "Ylo", "Yhi"]].isna().any().any():
        raise ValueError("at least one stimulus is missing a valid-image box")
    fixations["x_scaled"] = (fixations["FixX"] - (fixations["Xlo"] + fixations["Xhi"]) / 2.0) / (
        fixations["Xhi"] - fixations["Xlo"]
    )
    fixations["y_scaled"] = (fixations["FixY"] - (fixations["Ylo"] + fixations["Yhi"]) / 2.0) / (
        fixations["Yhi"] - fixations["Ylo"]
    )

    subjects = sorted(int(value) for value in fixations["SubjectID"].unique())
    sources = [str(value) for value in pd.read_excel(data_dir / "stimuli-info.xlsx")["StimuliID"].tolist()]
    subject_to_index = {subject: index for index, subject in enumerate(subjects)}
    source_to_index = {source: index for index, source in enumerate(sources)}
    data: list[list[np.ndarray | None]] = [
        [None for _ in subjects] for _ in sources
    ]
    for (subject, source, trial), frame in fixations.groupby(
        ["SubjectID", "StimuliID", "TrialID"], sort=False
    ):
        source_index = source_to_index[str(source)]
        subject_index = subject_to_index[int(subject)]
        if data[source_index][subject_index] is not None:
            raise ValueError(
                "a participant--stimulus cell has more than one sequence; "
                "this audit expects the Peter original data grain"
            )
        sequence = frame[["x_scaled", "y_scaled"]].to_numpy(dtype=float)
        if sequence.size:
            data[source_index][subject_index] = sequence
    lengths = np.full((len(sources), len(subjects)), np.nan)
    for source in range(len(sources)):
        for subject in range(len(subjects)):
            if data[source][subject] is not None:
                lengths[source, subject] = len(data[source][subject])
    return data, subjects, sources, lengths


def cell_holdout_mask(
    data: Sequence[Sequence[np.ndarray | None]], fraction: float, seed: int
) -> np.ndarray:
    """Mask complete source cells within each participant, preserving other sources."""

    if not 0.0 < fraction < 0.5:
        raise ValueError("cell holdout fraction must lie in (0, 0.5)")
    n_sources, n_subjects = len(data), len(data[0])
    rng = np.random.default_rng(seed)
    mask = np.zeros((n_sources, n_subjects), dtype=bool)
    for subject in range(n_subjects):
        observed = np.array(
            [source for source in range(n_sources) if data[source][subject] is not None],
            dtype=int,
        )
        n_test = min(len(observed) - 1, max(1, round(fraction * len(observed))))
        selected = rng.choice(observed, size=n_test, replace=False)
        mask[selected, subject] = True
    return mask


def contiguous_tail_mask(
    lengths: np.ndarray,
    fraction: float,
    minimum_prefix: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Give an eligible cell a prefix train length and nonempty contiguous tail."""

    if minimum_prefix < 1:
        raise ValueError("minimum_prefix must be positive")
    train_length = np.zeros(lengths.shape, dtype=int)
    observed = np.isfinite(lengths)
    train_length[observed] = np.floor(
        (1.0 - fraction) * lengths[observed]
    ).astype(int)
    eligible = (
        np.isfinite(lengths)
        & (train_length >= minimum_prefix)
        & ((lengths - train_length) >= 1)
    )
    return eligible, train_length


def bootstrap_profile(
    n_subjects: int, n_replicates: int, seed: int
) -> dict[str, float]:
    """Profile the effective distinct-participant support of a subject bootstrap."""

    rng = np.random.default_rng(seed)
    distinct = []
    oob = []
    for _ in range(n_replicates):
        sample = rng.choice(n_subjects, size=n_subjects, replace=True)
        unique = len(set(sample.tolist()))
        distinct.append(unique)
        oob.append(n_subjects - unique)
    return {
        "replicates": int(n_replicates),
        "distinct_subjects_mean": float(np.mean(distinct)),
        "distinct_subjects_min": int(np.min(distinct)),
        "distinct_subjects_max": int(np.max(distinct)),
        "oob_subjects_mean": float(np.mean(oob)),
        "oob_subjects_min": int(np.min(oob)),
        "oob_subjects_max": int(np.max(oob)),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    """Create a compact protocol-role visual without a plotting dependency."""

    palette = {
        "Complete cell holdout": "#1f77b4",
        "Contiguous tail holdout": "#b27900",
        "Subject bootstrap / multistart": "#777777",
    }
    y_positions = [112, 194, 276]
    contents = []
    for row, y in zip(rows, y_positions):
        name = str(row["protocol"])
        contents.append(
            f'<circle cx="54" cy="{y}" r="11" fill="{palette[name]}"/>'
            f'<text x="80" y="{y-9}" font-size="16" font-family="Arial">{html.escape(name)}</text>'
            f'<text x="80" y="{y+14}" font-size="13" font-family="Arial">{html.escape(str(row["evaluates"]))}</text>'
            f'<text x="80" y="{y+36}" font-size="12" font-family="Arial">{html.escape(str(row["coverage"]))}</text>'
            f'<text x="560" y="{y+4}" text-anchor="middle" font-size="13" font-family="Arial">{html.escape(str(row["role"]))}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="760" height="325" viewBox="0 0 760 325">
<rect width="760" height="325" fill="white"/>
<text x="28" y="34" font-size="19" font-family="Arial">Original Peter data: what each validation protocol measures</text>
<text x="28" y="58" font-size="12" font-family="Arial">120 stimulus sources; one short scanpath per observed participant--source cell</text>
<line x1="28" y1="74" x2="732" y2="74" stroke="#d0d0d0"/>
<text x="560" y="93" text-anchor="middle" font-size="12" font-family="Arial">Recommended role</text>
{''.join(contents)}
</svg>'''
    path.write_text(svg, encoding="utf-8")


def _report(
    profile: dict[str, Any],
    rows: list[dict[str, Any]],
    output: Path,
    cell_fraction: float,
    tail_fraction: float,
    minimum_prefix: int,
) -> None:
    cell, tail, bootstrap_row = rows
    bootstrap = profile["bootstrap_profile"]
    text = f"""# Original Peter data: evaluation-protocol feasibility audit

## Technical summary

The natural source in this dataset is an individual stimulus image, so each
observed participant--source cell contains exactly one short scanpath. A
trial-level split is therefore invalid. On the actual cleaned data,
**complete cell holdout is the appropriate primary validation protocol**:
it directly evaluates prediction of a fully missing short cell from the
participant's other sources and the source-cluster parent HMM. Contiguous-tail
holdout is a useful secondary HMM-dynamics check. Subject bootstrap or
multi-start comparison is necessary for stability diagnostics but cannot be
the primary predictive comparison.

![Protocol roles](protocol_suitability.svg)

## The data support complete-cell holdout

There are {profile["n_cells"]:,} observed cells from {profile["n_subjects"]}
participants and {profile["n_sources"]} stimulus sources. Every source has
{profile["source_coverage_min"]}--{profile["source_coverage_max"]} observed
participants. In a seeded {cell_fraction:.0%} within-subject complete-cell
mask, each participant retains at least {cell["subject_train_min"]} observed
sources; every source retains {cell["source_train_min"]}--{cell["source_train_max"]}
training participants. Thus the parent HMM and correspondence structure can be
estimated without the masked participant--source sequence.

For a masked cell, fitting uses all unmasked cells. Prediction must combine
the fitted source-parent HMMs with the held-out participant's global posterior:

\\[
p(X_{{is}}\\mid X_{{i,-s}})
=\\sum_k\\left\\{{\\sum_g q(G_i=g)\\,E[C_{{s,gk}}]\\right\\}}
p(X_{{is}}\\mid \\mathcal M^{{p,s}}_k).
\\]

There is intentionally no child HMM for a completely unobserved test cell.
That is precisely the missing-cell transfer question.

## Tail holdout is secondary, not a transfer test

With a contiguous final {tail_fraction:.0%} tail and a minimum retained prefix
of {minimum_prefix} fixations, {tail["eligible_cells"]:,} cells
({tail["eligible_percent"]:.2f}%) are eligible. This is feasible because
scanpaths are mostly 7--20 fixations long, but it answers a narrower question:

\\[
p(Y_{{is,t+1:T}}\\mid Y_{{is,1:t}}).
\\]

It tests whether the parent--child HMM predicts later fixations given earlier
fixations in the *same* scanpath. It does not test prediction of a fully
missing cell and therefore does not directly validate cross-source borrowing.
Its likelihood should be conditional on the observed prefix; randomly
permuting or randomly holding out individual fixation points would be invalid.

## Bootstrap/multi-start checks stability, not predictive transfer

A participant bootstrap of 61 cases contains on average only
{bootstrap["distinct_subjects_mean"]:.1f} distinct participants and leaves
{bootstrap["oob_subjects_mean"]:.1f} participants out of bag. It can quantify
how much global labels or correspondence matrices change under participant
sampling. Multiple initializations on the fixed data separately diagnose local
optima. Neither creates an independent held-out cell, so neither should be
used as the main method-comparison score.

## Recommendation

Use the following order in the real-data study:

1. **Primary:** repeat complete-cell holdout 5--10 times with a fixed masking
   fraction, and compare Full-C and DG by held-out parent-predictive log
   density per fixation. Cluster labels remain exploratory unless stable.
2. **Secondary:** contiguous-tail conditional prediction, reported as evidence
   for temporal HMM fit rather than adaptive transfer.
3. **Robustness:** multi-start and participant-bootstrap/subsampling
   co-clustering stability, cluster-size checks, correspondence uncertainty,
   and convergence traces.

No recovery Global ARI should be reported: this dataset has no global
ground-truth labels. Split/bootstrapped ARI only measures agreement between
estimated partitions.

## Further questions

The present audit establishes data and estimand feasibility, not final model
superiority. A formal comparison still needs converged fits under the original
120-source representation. Because DG collapsed under the earlier two-source
coarsening, report cluster sizes and convergence diagnostics alongside every
predictive result rather than treating high posterior certainty as evidence.
"""
    (output / "REPORT.md").write_text(text, encoding="utf-8")


def audit(args: argparse.Namespace) -> Path:
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    data, subjects, sources, lengths = load_stimulus_source_data(Path(args.data_dir).resolve())
    observed = np.isfinite(lengths)
    cell_mask = cell_holdout_mask(data, args.cell_fraction, args.seed)
    source_train = observed.sum(axis=1) - cell_mask.sum(axis=1)
    subject_train = observed.sum(axis=0) - cell_mask.sum(axis=0)
    tail_eligible, train_lengths = contiguous_tail_mask(
        lengths, args.tail_fraction, args.minimum_prefix
    )
    boot = bootstrap_profile(len(subjects), args.bootstrap_replicates, args.seed + 1)
    profile = {
        "data_dir": str(Path(args.data_dir).resolve()),
        "n_subjects": len(subjects),
        "n_sources": len(sources),
        "n_cells": int(observed.sum()),
        "n_missing_cells": int(observed.size - observed.sum()),
        "source_coverage_min": int(observed.sum(axis=1).min()),
        "source_coverage_median": float(np.median(observed.sum(axis=1))),
        "source_coverage_max": int(observed.sum(axis=1).max()),
        "scanpath_length_quantiles": {
            str(key): float(value)
            for key, value in zip(
                (0.01, 0.05, 0.50, 0.95, 0.99),
                np.quantile(lengths[observed], (0.01, 0.05, 0.50, 0.95, 0.99)),
            )
        },
        "cell_holdout_fraction": args.cell_fraction,
        "tail_holdout_fraction": args.tail_fraction,
        "tail_minimum_prefix": args.minimum_prefix,
        "bootstrap_profile": boot,
    }
    rows = [
        {
            "protocol": "Complete cell holdout",
            "evaluates": "Cross-source transfer to a fully missing short cell",
            "coverage": f"{int(cell_mask.sum()):,} masked cells; {int((~cell_mask & observed).sum()):,} train cells",
            "eligible_cells": int(cell_mask.sum()),
            "eligible_percent": float(cell_mask.sum() / observed.sum() * 100.0),
            "source_train_min": int(source_train.min()),
            "source_train_median": float(np.median(source_train)),
            "source_train_max": int(source_train.max()),
            "subject_train_min": int(subject_train.min()),
            "role": "Primary",
        },
        {
            "protocol": "Contiguous tail holdout",
            "evaluates": "Conditional within-scanpath temporal prediction",
            "coverage": f"{int(tail_eligible.sum()):,} eligible cells; prefix then final suffix",
            "eligible_cells": int(tail_eligible.sum()),
            "eligible_percent": float(tail_eligible.sum() / observed.sum() * 100.0),
            "source_train_min": "all sources remain observed",
            "source_train_median": "all sources remain observed",
            "source_train_max": "all sources remain observed",
            "subject_train_min": int(observed.sum(axis=0).min()),
            "role": "Secondary",
        },
        {
            "protocol": "Subject bootstrap / multistart",
            "evaluates": "Sampling and optimization stability of estimated partitions",
            "coverage": f"{args.bootstrap_replicates} bootstrap plans; mean {boot['distinct_subjects_mean']:.1f} distinct subjects",
            "eligible_cells": int(observed.sum()),
            "eligible_percent": 100.0,
            "source_train_min": f"{boot['distinct_subjects_min']}--{boot['distinct_subjects_max']} distinct subjects",
            "source_train_median": f"mean {boot['distinct_subjects_mean']:.1f}",
            "source_train_max": f"OOB mean {boot['oob_subjects_mean']:.1f}",
            "subject_train_min": "not a predictive holdout",
            "role": "Robustness only",
        },
    ]
    _write_csv(output / "protocol_feasibility.csv", rows)
    (output / "data_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        output / "protocol_masks.npz",
        cell_holdout_mask=cell_mask,
        tail_eligible=tail_eligible,
        tail_train_lengths=train_lengths,
        source_names=np.asarray(sources, dtype=object),
        subject_ids=np.asarray(subjects, dtype=int),
    )
    _save_svg(output / "protocol_suitability.svg", rows)
    _report(
        profile, rows, output, args.cell_fraction, args.tail_fraction, args.minimum_prefix
    )
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cell-fraction", type=float, default=0.20)
    parser.add_argument("--tail-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-prefix", type=int, default=3)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260814)
    return parser


if __name__ == "__main__":
    print(audit(build_parser().parse_args()))
