"""Render the scene-specific parent HMMs from an authorized split-one export."""

import argparse
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from . import gaze_layout as base
from . import gaze_style as style

SCENES = (("m43.jpg", "Vehicle"), ("n22.jpg", "Animal"))


def separation(model):
    """Mean pairwise distance of state centers in normalized image coordinates."""
    return float(np.mean([np.linalg.norm(a - b) for a, b in combinations(model["means"], 2)]))


def tv(matrix):
    return float(np.abs(matrix[0] - matrix[1]).sum() / 2)


def transition_difference(case):
    left, right = case["parents"]
    return 100.0 * (right["transition"] - left["transition"])


def display_order(case):
    """Sort intact matched HMMs and columns together, retaining their provenance."""
    order = sorted(range(2), key=lambda i: separation(case["parents"][i]))
    out = dict(case)
    for field in ("parents", "fitted_ids", "state_orders"):
        out[field] = tuple(case[field][i] for i in order)
    out["correspondence"] = case["correspondence"][:, order]
    out["display_ids"] = (1, 2)
    out["column_labels"] = ("P1", "P2")
    return out


def prepare(parents, matrix):
    """First align states to fitted parent 1. Only then assign display numbers."""
    first, second = map(style.validate_model, parents)
    c = np.asarray(matrix, dtype=float)
    if (
        c.shape != (2, 2)
        or not np.isfinite(c).all()
        or (c < 0).any()
        or not np.allclose(c.sum(axis=1), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError("Expected two probability rows in the correspondence matrix")
    mu = first["means"]
    ref_order = tuple(np.lexsort((mu[:, 1], mu[:, 0])))
    ref = style.permute(first, ref_order)
    other_order = style.state_match(ref, second)
    other = style.permute(second, other_order)
    return display_order(
        dict(
            parents=(ref, other),
            correspondence=c,
            fitted_ids=(1, 2),
            state_orders=(ref_order, other_order),
        )
    )


def _permutation(indices):
    values = np.asarray(indices)
    if values.shape != (2,) or values.dtype.kind not in "iu" or sorted(values.tolist()) != [0, 1]:
        raise ValueError("Expected a zero-based permutation of two labels")
    return values


def cases(path):
    """Read fitted-order arrays once. Optional archive indices undo storage order."""
    selected = []
    with np.load(path, allow_pickle=False) as z:
        names = z["stimulus"].tolist()
        if len(set(names)) != len(names):
            raise ValueError("Duplicate stimulus names")
        rows = _permutation(z["archive_global_order"] if "archive_global_order" in z else [0, 1])
        for name, category in SCENES:
            i = names.index(name)
            cols = _permutation(
                z["archive_parent_order"][i] if "archive_parent_order" in z else [0, 1]
            )
            parents = [{k: z[k][i, j] for k in style.FIELDS} for j in cols]
            case = prepare(parents, z["correspondence"][i][np.ix_(rows, cols)])
            selected.append(dict(case, stimulus=name, category=category))
    return selected


def signed(value):
    return f"{value:+d}".replace("-", "−") if value else "0"


def signed_values(case):
    return np.rint(transition_difference(case)).astype(int)


def add_transition_contrast(fig, cases):
    from matplotlib import colormaps
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.patches import Rectangle

    layout = base.LAYOUTS["B"]
    cmap = colormaps["RdBu_r"]
    norm = Normalize(-25, 25)
    for row, case in enumerate(cases):
        _, y, _, _ = base.photo_bounds(layout, row, 0)
        ax = base.add_axes(fig, layout, 5.82, y - 1.28, 1.15, 1.03)
        exact = transition_difference(case)
        if np.max(np.abs(exact)) > norm.vmax:
            raise ValueError("Extend the contrast scale to cover the selected matrices.")
        shown = signed_values(case)
        ax.set(xlim=(-0.5, 2.5), ylim=(2.5, -0.5), xticks=range(3), yticks=range(3))
        ax.set_title(
            "Transition difference\nRight minus left (pp)", fontsize=9.4, weight="bold", pad=5
        )
        ax.set_xticklabels(base.STATES, fontsize=8.3)
        ax.set_yticklabels(base.STATES, fontsize=8.3)
        ax.xaxis.tick_top()
        for i, j in np.ndindex(3, 3):
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=cmap(norm(exact[i, j])),
                    edgecolor="white",
                    linewidth=1.1,
                )
            )
            ax.text(
                j,
                i,
                signed(shown[i, j]),
                ha="center",
                va="center",
                fontsize=9.2,
                color="white" if abs(exact[i, j]) >= 16 else base.INK,
            )
        ax.tick_params(length=0, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=base.add_axes(fig, layout, 5.82, 0.23, 1.15, 0.085),
        orientation="horizontal",
    )
    bar.set_ticks([-25, 0, 25], labels=["−25", "0", "+25"])
    bar.ax.tick_params(labelsize=8.3, length=2, pad=2)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_artists(fig, cases, images):
    """Check the actual axes before both exports, including all colour assignments."""
    from matplotlib import colors, colormaps
    from matplotlib.patches import Ellipse, FancyArrowPatch
    from matplotlib.colors import Normalize

    def panel(x, y):
        hits = [
            ax
            for ax in fig.axes
            if abs(ax.get_position().x0 * 7.25 - x) < 1.0e-6
            and abs(ax.get_position().y0 * 8.24 - y) < 1.0e-6
        ]
        check(len(hits) == 1, f"Ambiguous axes {x} {y}")
        return hits[0]

    def check_heat(ax, matrix, cmap, contrast=False):
        check(len(ax.patches) == len(ax.texts) == matrix.size, "Cell count")
        for rect, txt, v in zip(ax.patches, ax.texts, matrix.ravel()):
            np.testing.assert_allclose(rect.get_facecolor(), cmap(v), atol=1e-12)
            check(
                txt.get_text() == (signed(int(np.rint(v))) if contrast else f"{v:.2f}"),
                "Matrix value",
            )

    fig.canvas.draw()
    for r, case in enumerate(cases):
        for j, model in enumerate(case["parents"]):
            x, y, w, h = base.photo_bounds(base.LAYOUTS["B"], r, j)
            ax = images[r * 2 + j].axes
            check(ax == panel(x, y), "Photo position")
            check(
                [t.get_text() for t in ax.texts]
                == list(base.STATES) + [f"({'abcd'[r*2+j]}) Parent {case['display_ids'][j]}"],
                "Model ID or state label",
            )
            ell = [a for a in ax.patches if isinstance(a, Ellipse)]
            arr = [a for a in ax.patches if isinstance(a, FancyArrowPatch)]
            check(len(ell) == 6, "State ellipse count")
            for s in range(3):
                xy = model["means"][s]
                eig, basis = np.linalg.eigh(
                    (model["covariances"][s] + model["covariances"][s].T) / 2
                )
                for patch in ell[2 * s : 2 * s + 2]:
                    np.testing.assert_array_equal(patch.center, xy)
                    np.testing.assert_allclose(
                        [patch.width, patch.height], 4 * np.sqrt(eig[::-1]), rtol=1e-13, atol=1e-14
                    )
                    np.testing.assert_allclose(
                        patch.angle, np.degrees(np.arctan2(basis[1, -1], basis[0, -1]))
                    )
                    check(patch.get_clip_on(), "Keep the original axes clipping")
                np.testing.assert_array_equal(ax.get_xlim(), [-0.5, 0.5])
                np.testing.assert_array_equal(ax.get_ylim(), [0.5, -0.5])
                rgb = colors.to_rgb(base.COLOURS[s])
                np.testing.assert_allclose(ax.collections[s].get_offsets()[0], xy)
                np.testing.assert_allclose(ax.collections[s].get_facecolors()[0, :3], rgb)
                np.testing.assert_allclose(ax.texts[s].xy, xy)
                np.testing.assert_allclose(ax.texts[s].get_bbox_patch().get_facecolor()[:3], rgb)
                np.testing.assert_allclose(ell[2 * s + 1].get_edgecolor()[:3], rgb)
                np.testing.assert_allclose(ell[2 * s + 1].center, xy)
            expect = [
                (i, j)
                for i, j in permutations(range(3), 2)
                if model["transition"][i, j] >= base.ARROW_MIN
            ]
            check(len(arr) == len(expect), "Arrow count")
            for arrow, (i, k) in zip(arr, expect):
                np.testing.assert_allclose(arrow._posA_posB, model["means"][[i, k]])
                np.testing.assert_allclose(
                    arrow.get_edgecolor()[:3], colors.to_rgb(base.COLOURS[i])
                )
                np.testing.assert_allclose(
                    arrow.get_linewidth(), 0.7 + 1.9 * model["transition"][i, k]
                )
            for off, dy, key in ((0.58, 0.56, "initial"), (0.57, 1.50, "transition")):
                mat = panel(x + off, y - dy)
                check_heat(mat, model[key], colormaps["Blues"])
                for lab, col in zip(mat.get_xticklabels(), base.COLOURS):
                    check(lab.get_color() == col, "State colour")
        corr = panel(5.83, y + 0.45)
        check(
            tuple(t.get_text() for t in corr.get_xticklabels()) == case["column_labels"],
            "C columns",
        )
        check([t.get_text() for t in corr.get_yticklabels()] == ["G1", "G2"], "C rows")
        check_heat(corr, case["correspondence"], colormaps["Blues"])
        contrast = panel(5.82, y - 1.28)
        check(
            contrast.get_title() == "Transition difference\nRight minus left (pp)",
            "Contrast header",
        )
        check_heat(
            contrast,
            transition_difference(case),
            lambda v: colormaps["RdBu_r"](Normalize(-25, 25)(v)),
            True,
        )


def render(parameters, images, output, png=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = cases(parameters)
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "text.color": base.INK,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
        }
    ):
        fig, photos = base.draw_page(plt, images, selected, "B")
        try:
            add_transition_contrast(fig, selected)
            check_artists(fig, selected, photos)
            output.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(output)
            if png is not None:
                png.parent.mkdir(parents=True, exist_ok=True)
                for photo in photos:
                    photo.set_interpolation("antialiased")
                fig.savefig(png, dpi=600)
        finally:
            plt.close(fig)
    return selected


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parameters", type=Path, required=True)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("private/figures/figure4_parent_hmms_2sigma_scene_labels.pdf"),
    )
    ap.add_argument("--png", type=Path, help="Optional 600 dpi preview")
    args = ap.parse_args()
    if args.output.suffix.lower() != ".pdf" or (args.png and args.png.suffix.lower() != ".png"):
        ap.error("Use a PDF output and an optional PNG preview")
    for path in (args.output, args.png):
        if path is not None and path.exists():
            raise FileExistsError(path)
    for item in render(args.parameters, args.images, args.output, args.png):
        print(
            item["category"],
            "fitted IDs in display order",
            item["fitted_ids"],
            "TV",
            tv(item["correspondence"]),
        )
    print(args.output)


if __name__ == "__main__":
    main()
