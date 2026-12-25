"""Render the two previously selected stimuli using local, authorized input."""
import argparse
import os
from pathlib import Path
import numpy as np
from . import gaze_layout as base
from . import gaze_style as style

def signed(value):
    return f"{value:+d}".replace("-", "−") if value else "0"


def signed_values(case):
    p1, p2 = case["parents"]
    return np.rint((p2["transition"] - p1["transition"]) * 100).astype(int)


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
        first, second = case["parents"]
        exact = 100 * (second["transition"] - first["transition"])
        if np.max(np.abs(exact)) > norm.vmax:
            raise ValueError("Extend the contrast scale to cover the selected matrices.")
        shown = signed_values(case)
        ax.set(xlim=(-.5, 2.5), ylim=(2.5, -.5), xticks=range(3), yticks=range(3))
        ax.set_title("Transition difference\nP2 minus P1 (pp)", fontsize=9.4, weight="bold", pad=5)
        ax.set_xticklabels(base.STATES, fontsize=8.3)
        ax.set_yticklabels(base.STATES, fontsize=8.3)
        ax.xaxis.tick_top()
        for i, j in np.ndindex(3, 3):
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(norm(exact[i, j])),
                                   edgecolor="white", linewidth=1.1))
            ax.text(j, i, signed(shown[i, j]), ha="center", va="center", fontsize=9.2,
                    color="white" if abs(exact[i, j]) >= 16 else base.INK)
        ax.tick_params(length=0, pad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap),
                       cax=base.add_axes(fig, layout, 5.82, .23, 1.15, .085), orientation="horizontal")
    bar.set_ticks([-25, 0, 25], labels=["−25", "0", "+25"])
    bar.ax.tick_params(labelsize=8.3, length=2, pad=2)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")


def cases(path):
    selected = []
    with np.load(path, allow_pickle=False) as z:
        names = z["stimulus"].tolist()
        for name, category in [("m43.jpg", "Vehicle"), ("n22.jpg", "Animal")]:
            i = names.index(name)
            # A previously aligned export may carry separate group permutations.
            cols = z["archive_parent_order"][i] if "archive_parent_order" in z else [0,1]
            rows = z["archive_global_order"] if "archive_global_order" in z else [0,1]
            parents = [style.validate_model({key:z[key][i,k] for key in style.FIELDS}) for k in cols]
            means = parents[0]["means"]
            p1 = style.permute(parents[0], np.lexsort((means[:,1],means[:,0])))
            p2 = style.permute(parents[1], style.state_match(p1,parents[1]))
            margin = min(float(np.min(.5-abs(p["means"])-base.RADIUS *
                        np.sqrt(np.diagonal(p["covariances"],axis1=-1,axis2=-2)))) for p in (p1,p2))
            selected.append(dict(stimulus=name,category=category,parents=[p1,p2],
                              correspondence=z["correspondence"][i][np.ix_(rows,cols)],image_margin=margin))
    return selected


def render(parameters, images, output):
    output.parent.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR",str(output.parent/".mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":base.INK,
                         "pdf.fonttype":42,"figure.facecolor":"white"})
    chosen = cases(parameters)
    fig, _ = base.draw_page(plt, images, chosen, "B", show_filenames=False)
    add_transition_contrast(fig,chosen)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parameters",type=Path,required=True)
    ap.add_argument("--images",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path("private/figure6.pdf"))
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    render(args.parameters,args.images,args.output)
