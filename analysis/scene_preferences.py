"""Summarize two-group preferences from local fitted correspondence matrices."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .gaze_parents import SCENES, tv


def load_split(path):
    scenes = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != "Full-C":
                continue
            name = row["source"]
            g, k = (int(row[x]) for x in ("global_cluster", "source_cluster"))
            m = scenes.setdefault(name, np.full((2, 2), np.nan))
            v = float(row["posterior_mean"])
            if g not in (0, 1) or k not in (0, 1) or not np.isnan(m[g, k]) or not 0 <= v <= 1:
                raise ValueError(f"Invalid or repeated matrix entry for {name}")
            m[g, k] = v
    if len(scenes) != 120:
        raise ValueError("Expected 120 complete scenes")
    for m in scenes.values():
        np.testing.assert_allclose(m.sum(axis=1), 1, atol=1e-12, rtol=0)
    return scenes


def summarize(scenes, split):
    c = np.stack(list(scenes.values()))
    tied = np.any(c[:, :, 0] == c[:, :, 1], axis=1)
    different = (np.argmax(c[:, 0, :], axis=1) != np.argmax(c[:, 1, :], axis=1)) & ~tied
    sign = (c[:, 0, 0] - 0.5) * (c[:, 1, 0] - 0.5)
    np.testing.assert_array_equal(different[~tied], sign[~tied] < 0)
    np.testing.assert_array_equal(~different[~tied], sign[~tied] > 0)
    reverse = c[:, :, ::-1].argmax(axis=2)
    np.testing.assert_array_equal(different, (reverse[:, 0] != reverse[:, 1]) & ~tied)
    distances = [tv(scenes[name]) for name, _ in SCENES]
    for name, _ in SCENES:
        m = scenes[name]
        np.testing.assert_allclose(tv(m), [tv(m[:, ::-1]), abs(m[0, 0] - m[1, 0])])
    return dict(
        split=split,
        scenes=len(c),
        different=int(different.sum()),
        same=int((~different & ~tied).sum()),
        tied=int(tied.sum()),
        vehicle_tv=distances[0],
        animal_tv=distances[1],
    )


def rows(formal):
    names = None
    for split in range(1, 11):
        scenes = load_split(formal / "apc" / f"rep_{split:02d}" / "correspondence.csv")
        if names is not None and set(scenes) != names:
            raise ValueError("Scene sets differ across splits")
        names = set(scenes)
        yield summarize(scenes, split)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, default=Path("private/results/scene_preferences.csv")
    )
    args = parser.parse_args()
    data = list(rows(args.formal))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, data[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(
        "Vehicle TV larger in",
        sum(d["vehicle_tv"] > d["animal_tv"] for d in data),
        "of",
        len(data),
        "splits for the selected scenes.",
    )
