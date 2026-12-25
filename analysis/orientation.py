"""Original spread-based orientation for the ten held-out fits."""
import numpy as np
import pandas as pd

def load_fixations(DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_excel(DATA / "fixations-new.xlsx", sheet_name="fixations")
    boxes = pd.read_excel(DATA / "stimuli-info.xlsx").set_index("StimuliID")
    fixation = raw.join(boxes[["Xlo", "Xhi", "Ylo", "Yhi"]], on="StimuliID", how="left")
    finite = np.isfinite(fixation.FixX) & np.isfinite(fixation.FixY)
    in_box = (
        (fixation.FixX >= fixation.Xlo)
        & (fixation.FixX <= fixation.Xhi)
        & (fixation.FixY >= fixation.Ylo)
        & (fixation.FixY <= fixation.Yhi)
    )
    fixation = fixation.loc[finite & in_box].copy()
    fixation["x_scaled"] = (
        fixation.FixX - (fixation.Xlo + fixation.Xhi) / 2
    ) / (fixation.Xhi - fixation.Xlo)
    fixation["y_scaled"] = (
        fixation.FixY - (fixation.Ylo + fixation.Yhi) / 2
    ) / (fixation.Yhi - fixation.Ylo)

    rows: list[dict[str, float | int]] = []
    for (subject, source, trial), frame in fixation.groupby(
        ["SubjectID", "StimuliID", "TrialID"], sort=False
    ):
        points = frame[["x_scaled", "y_scaled"]].to_numpy(float)
        spread = float(
            np.sqrt(np.sum((points - points.mean(axis=0)) ** 2, axis=1)).mean()
        )
        rows.append(
            {
                "Participant": int(subject),
                "StimuliID": str(source),
                "TrialID": int(trial),
                "spatial_spread": spread,
            }
        )
    cell_spread = pd.DataFrame(rows)
    participant_spread = (
        cell_spread.groupby("Participant", as_index=False).spatial_spread.mean()
    )
    return fixation, participant_spread


def orient_formal_labels(FORMAL, participant_spread: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    oriented: list[pd.DataFrame] = []
    audit: list[dict[str, float | int]] = []
    for rep_index, rep_dir in enumerate(sorted((FORMAL / "apc").glob("rep_*")), start=1):
        labels = pd.read_csv(rep_dir / "labels.csv").rename(
            columns={"subject_id": "Participant"}
        )
        labels = labels.loc[labels.method == "Full-C"].copy()
        joined = labels.merge(participant_spread, on="Participant", validate="one_to_one")
        cluster_spread = joined.groupby("global_label").spatial_spread.mean()
        explorative_raw_label = int(cluster_spread.idxmax())
        probability_column = f"global_probability_cluster_{explorative_raw_label}"
        joined["rep"] = rep_index
        joined["explorative_raw_label"] = explorative_raw_label
        joined["explorative_probability"] = joined[probability_column].astype(float)
        joined["strategy"] = np.where(
            joined.global_label == explorative_raw_label, "Explorative", "Focused"
        )
        oriented.append(
            joined[
                [
                    "rep",
                    "Participant",
                    "strategy",
                    "explorative_probability",
                    "explorative_raw_label",
                    "spatial_spread",
                ]
            ]
        )
        audit.append(
            {
                "rep": rep_index,
                "explorative_raw_label": explorative_raw_label,
                "explorative_n": int((joined.strategy == "Explorative").sum()),
                "focused_n": int((joined.strategy == "Focused").sum()),
                "explorative_mean_spread": float(
                    joined.loc[joined.strategy == "Explorative", "spatial_spread"].mean()
                ),
                "focused_mean_spread": float(
                    joined.loc[joined.strategy == "Focused", "spatial_spread"].mean()
                ),
            }
        )
    return pd.concat(oriented, ignore_index=True), pd.DataFrame(audit)


def build_consensus(oriented: pd.DataFrame) -> pd.DataFrame:
    hard = oriented.assign(vote=(oriented.strategy == "Explorative").astype(int))
    consensus = (
        hard.groupby("Participant", as_index=False)
        .agg(
            explorative_probability=("explorative_probability", "mean"),
            explorative_votes=("vote", "sum"),
            mean_spatial_spread=("spatial_spread", "mean"),
        )
        .sort_values("Participant")
    )
    consensus["strategy"] = np.where(
        consensus.explorative_probability >= 0.5, "Explorative", "Focused"
    )
    consensus["vote_agreement"] = np.maximum(
        consensus.explorative_votes, 10 - consensus.explorative_votes
    )
    return consensus


def orient(data, formal):
    _, spread = load_fixations(data)
    rows, _ = orient_formal_labels(formal,spread)
    result = rows.pivot(index="Participant",columns="rep",values="explorative_probability").sort_index()
    if result.shape!=(61,10) or result.isna().any().any():
        raise ValueError("Ten complete aligned fits are required")
    return result
