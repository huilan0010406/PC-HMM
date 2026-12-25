"""Original order, tails and random draws for Table 4."""
import math
import numpy as np

def cohen_d(first: np.ndarray, second: np.ndarray) -> float:
    pooled = math.sqrt(
        (
            (len(first) - 1) * float(np.var(first, ddof=1))
            + (len(second) - 1) * float(np.var(second, ddof=1))
        )
        / (len(first) + len(second) - 2)
    )
    return float((np.mean(first) - np.mean(second)) / pooled)


def bootstrap_effect_ci(
    first: np.ndarray, second: np.ndarray, seed: int, n_bootstrap: int = 20000
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    effects = np.empty(n_bootstrap, dtype=float)
    for index in range(n_bootstrap):
        effects[index] = cohen_d(
            rng.choice(first, size=len(first), replace=True),
            rng.choice(second, size=len(second), replace=True),
        )
    return tuple(float(value) for value in np.quantile(effects, [0.025, 0.975]))


def permutation_p(
    first: np.ndarray, second: np.ndarray, seed: int, n_permutations: int = 20000
) -> float:
    rng = np.random.default_rng(seed)
    observed = abs(float(first.mean() - second.mean()))
    pooled = np.concatenate([first, second])
    exceed = 0
    for _ in range(n_permutations):
        shuffled = rng.permutation(pooled)
        difference = abs(float(shuffled[: len(first)].mean() - shuffled[len(first) :].mean()))
        exceed += int(difference >= observed - 1e-15)
    return float((exceed + 1) / (n_permutations + 1))


def holm(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.zeros(len(p_values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, (len(p_values) - rank) * p_values[int(index)])
        running = max(running, value)
        adjusted[int(index)] = running
    return adjusted.tolist()
