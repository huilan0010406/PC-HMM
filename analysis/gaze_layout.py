from itertools import product, permutations, combinations
import numpy as np
from . import gaze_style as style
FIELDS = style.FIELDS
STATES = style.STATES
COLOURS = style.COLOURS
INK = style.INK
RADIUS = 2.0  # 1 - exp(-2) of a bivariate normal lies inside this contour.
ARROW_MIN = .12
LAYOUTS = {
    "A": {"size": (7.25, 8.35), "x": (.30, 4.30), "w": 2.65, "top": (8.12, 4.22), "photo_inset": .18},
    "B": {"size": (7.25, 8.24), "x": (.17, 2.82), "w": 2.51, "top": (8.02, 4.12)},
    "atlas": {"size": (7.25, 5.12), "x": (.17, 2.82), "w": 2.51, "top": (4.89,)},
}


def photo_bounds(layout, row, col):
    w = layout["w"]
    h = .75 * w
    return layout["x"][col], layout["top"][row] - layout.get("photo_inset", .26) - h, w, h


def add_axes(fig, layout, x, y, w, h):
    fw, fh = layout["size"]
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh])


def badge_offsets(means, width_points, height_points, limit):
    """Place the labels away from state centres and avoid overlap in point units."""
    centers = means * [width_points, -height_points] / (2 * limit)
    directions = np.array([(0, 22), (0, -22), (-23, 0), (23, 0),
                           (-20, 16), (-20, -16), (20, 16), (20, -16)])
    outward = centers - centers.mean(axis=0)
    norms = np.maximum(np.linalg.norm(outward, axis=1, keepdims=True), 1)
    direction_cost = -(outward / norms) @ (directions / np.linalg.norm(directions, axis=1, keepdims=True)).T
    points = centers[:, None, :] + directions
    bounds = np.asarray([width_points, height_points]) / 2
    assigned = points[:, :, None, :] - centers[None, None, :, :]
    on_centres = np.sum(np.all(np.abs(assigned) < [14, 10], axis=-1), axis=-1)
    outside = np.any(np.abs(points) + [13, 9] > bounds, axis=-1)
    title = ((points[:, :, 0] < -bounds[0] + 89) & (points[:, :, 1] > bounds[1] - 23))
    baseline = direction_cost + 6 * on_centres + 20 * (outside | title)

    def cost(choice):
        chosen = points[np.arange(3), choice, :]
        overlap = sum(np.all(np.abs(chosen[i] - chosen[j]) < [27, 18])
                      for i, j in combinations(range(3), 2))
        return 30 * overlap + baseline[np.arange(3), choice].sum()

    options = product(range(len(directions)), repeat=3)
    order = list(min(options, key=cost))
    return directions[order]


def ellipse_axes(covariance):
    """Full axis lengths in normalized coordinates and major-axis angle."""
    eig, basis = np.linalg.eigh((covariance + covariance.T) / 2)
    w, h = 2 * RADIUS * np.sqrt(eig[::-1])
    angle = np.degrees(np.arctan2(basis[1, -1], basis[0, -1]))
    return w, h, angle


def draw_photo(ax, photo, model, title, bounds, limit):
    from matplotlib import colors
    from matplotlib.patches import Ellipse, FancyArrowPatch

    background = ax.imshow(photo, extent=(-.5, .5, .5, -.5), origin="upper", interpolation="none")
    ax.set(xlim=(-limit, limit), ylim=(limit, -limit), xticks=[], yticks=[])
    ax.set_aspect(photo.shape[0] / photo.shape[1])
    means = model["means"]
    wp, hp = np.array(bounds[2:]) * 72
    for center, covariance, colour in zip(means, model["covariances"], COLOURS):
        w, h, angle = ellipse_axes(covariance)
        ax.add_patch(Ellipse(center, w, h, angle=angle, lw=3.0,
                             facecolor="none", edgecolor="white", zorder=2))
        ax.add_patch(Ellipse(center, w, h, angle=angle, lw=1.5,
                             facecolor=colors.to_rgba(colour, .14), edgecolor=colour, zorder=2))
    for origin, dest in permutations(range(3), 2):
        p = model["transition"][origin, dest]
        if p >= ARROW_MIN:
            distance = np.linalg.norm((means[origin] - means[dest]) * [wp, hp] / (2 * limit))
            shrink = min(10, distance * .20)
            ax.add_patch(FancyArrowPatch(
                means[origin], means[dest], connectionstyle=f"arc3,rad={.34 if {origin,dest}=={0,2} else .21}",
                arrowstyle="-|>", mutation_scale=9, shrinkA=shrink, shrinkB=shrink,
                lw=.7 + 1.9 * p, color=COLOURS[origin], alpha=.62 + .29 * p, zorder=3,
            ))
    offsets = badge_offsets(means, wp, hp, limit)
    for state, centre, colour, offset in zip(STATES, means, COLOURS, offsets):
        ax.scatter(*centre, s=24, color=colour, edgecolor="white", lw=.7, zorder=4)
        ax.annotate(state, centre, xytext=offset, textcoords="offset points", ha="center",
                    va="center", fontsize=9.8, weight="bold", color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=.16", facecolor=colour,
                              edgecolor="white", linewidth=1.1),
                    arrowprops=dict(arrowstyle="-", color=colour, lw=1.0, shrinkA=1, shrinkB=3))
    ax.text(.027, .963, title, transform=ax.transAxes, ha="left", va="top",
            fontsize=10.5, weight="bold", color=INK, zorder=8,
            bbox=dict(boxstyle="round,pad=.20", facecolor="white", edgecolor="none", alpha=.92))
    for spine in ax.spines.values():
        spine.set_visible(False)
    return background


def draw_correspondence(ax, values, cmap, column_labels):
    from matplotlib.patches import Rectangle

    ax.set(xlim=(-.5, 1.5), ylim=(1.5, -.5), xticks=(0, 1), yticks=(0, 1))
    ax.set_title("Correspondence", fontsize=10, weight="bold", pad=9)
    ax.set_xticklabels(column_labels, fontsize=10)
    ax.set_yticklabels(("G1", "G2"), fontsize=10)
    ax.xaxis.tick_top()
    for (i, j), p in np.ndenumerate(values):
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(p), edgecolor="white", lw=1.1))
        ax.text(j, i, f"{p:.2f}", ha="center", va="center", fontsize=10.6,
                color="white" if p > .6 else INK)
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_page(plt, root, cases, kind, footer=None, *, show_filenames=False):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    layout = LAYOUTS[kind]
    fig = plt.figure(figsize=layout["size"])
    cm = plt.get_cmap("Blues")
    fw, fh = layout["size"]
    image_artists = []
    for row, case in enumerate(cases):
        name = case["stimulus"]
        photo = plt.imread(root / name)
        title = f'{case["category"]} stimulus'
        if show_filenames:
            title += f" ({name})"
        fig.text(.5, layout["top"][row] / fh, title, ha="center", va="center", fontsize=11.8, weight="bold")
        for col, model in enumerate(case["parents"]):
            bounds = photo_bounds(layout, row, col)
            x, y, width, _ = bounds
            panel = "abcd"[2 * row + col]
            limit = .5  # Preserve the full image frame and clip at its boundary.
            image_artists.append(draw_photo(add_axes(fig, layout, *bounds), photo, model,
                                           f"({panel}) Parent {case['display_ids'][col]}", bounds, limit))
            left = .55 if kind == "A" else .58
            matrix_offset = .72 if kind == "A" else .57
            fig.text(x / fw, (y - .43) / fh, "Initial", fontsize=9.7, weight="bold", va="center")
            style.probability_panel(add_axes(fig, layout, x + left, y - .56, width - left, .25),
                                    model["initial"], cm, True)
            fig.text((x + .12) / fw, (y - 1.22) / fh, "Transition", rotation=90,
                     fontsize=9.7, weight="bold", va="center", ha="center")
            style.probability_panel(add_axes(fig, layout, x + matrix_offset, y - 1.50, width - matrix_offset,
                                             .72), model["transition"], cm)
        if kind != "A":
            _, y, _, _ = photo_bounds(layout, row, 0)
            draw_correspondence(add_axes(fig, layout, 5.83, y + .45, 1.14, .91), case["correspondence"], cm,
                                case["column_labels"])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cm),
                       cax=add_axes(fig, layout, 2.67, .23, 2.30, .085), orientation="horizontal")
    bar.set_ticks([0, .5, 1], labels=["0", "0.5", "1"])
    bar.ax.tick_params(labelsize=9.5, length=2, pad=2)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    fig.text(2.44 / fw, .273 / fh, "Probability", ha="right", va="center", fontsize=9.8)
    if footer:
        fig.text(.5, .71 / fh, footer, ha="center", va="center", fontsize=9.0, linespacing=1.45)
    return fig, image_artists
