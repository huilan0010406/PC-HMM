from itertools import product, permutations
import numpy as np
COLOURS = ("#2F6FD0", "#D97706", "#0D8F78")
INK = "#202936"
STATES = ("S1", "S2", "S3")
FIELDS = ("initial", "transition", "means", "covariances")
def permute(model, order):
    order = list(order)
    return {
        key: value[np.ix_(order, order)] if key == "transition" else value[order]
        for key, value in model.items()
    }


def validate_model(model):
    expected_shapes = ((3,), (3, 3), (3, 2), (3, 2, 2))
    arrays = {key: np.asarray(model[key], dtype=float) for key in FIELDS}
    for key, shape in zip(FIELDS, expected_shapes):
        if arrays[key].shape != shape or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid parent {key}")
    np.testing.assert_allclose(arrays["transition"].sum(axis=1), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays["initial"].sum(), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(arrays["covariances"], arrays["covariances"].swapaxes(1, 2))
    if (
        np.any(arrays["initial"] < 0)
        or np.any(arrays["transition"] < 0)
        or np.any(np.linalg.eigvalsh(arrays["covariances"]) <= 0)
    ):
        raise ValueError("Invalid probability or covariance in the archived parent.")
    return arrays


def state_match(reference, candidate):
    """Choose among all 3! permutations using Gaussian Bhattacharyya distance."""
    costs = np.empty((3, 3))
    for i, j in product(range(3), repeat=2):
        cov_a = reference["covariances"][i]
        cov_b = candidate["covariances"][j]
        pooled = (cov_a + cov_b) / 2
        delta = reference["means"][i] - candidate["means"][j]
        logdet = np.linalg.slogdet(pooled)[1]
        logdet -= (np.linalg.slogdet(cov_a)[1] + np.linalg.slogdet(cov_b)[1]) / 2
        costs[i, j] = delta @ np.linalg.solve(pooled, delta) / 8 + logdet / 2
    return min(permutations(range(3)), key=lambda order: costs[range(3), order].sum())


def probability_panel(ax, values, cmap, initial=False):
    from matplotlib.patches import Rectangle

    rows = np.asarray(values).reshape(-1, 3)
    for (i, j), probability in np.ndenumerate(rows):
        ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, facecolor=cmap(probability),
                               edgecolor="white", lw=1.2))
        ax.text(j, i, f"{probability:.2f}", ha="center", va="center",
                fontsize=10.2 if initial else 10.6, color="white" if probability > .6 else INK)
    ax.set(xlim=(-.5, 2.5), ylim=(len(rows) - .5, -.5), xticks=range(3),
           yticks=[] if initial else range(3))
    ax.set_xticklabels(STATES)
    if not initial:
        ax.set_yticklabels(STATES)
    ax.xaxis.tick_top()
    for labels in (ax.get_xticklabels(), ax.get_yticklabels()):
        for label, colour in zip(labels, COLOURS):
            label.set(color=colour, weight="bold", fontsize=9.8)
    ax.tick_params(length=0, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
