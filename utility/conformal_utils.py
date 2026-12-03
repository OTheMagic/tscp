"""Finite-sample conformal ranks, numerical cutoffs, and score perturbations."""

import math
from fractions import Fraction
from typing import Optional

import numpy as np


def conformal_rank(n_samples: int, alpha: float) -> int:
    """Return ceil((n_samples + 1) * (1 - alpha)) using exact arithmetic.

    Interpret alpha through its decimal string representation, so 0.72 means
    exactly 18/25. Fraction inputs preserve an explicitly supplied rational
    probability. No decimal truncation or integer-boundary tolerance is used.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    alpha_exact = Fraction(str(alpha))
    return math.ceil((1 - alpha_exact) * (n_samples + 1))


def conformal_quantile(values, alpha: float, axis: Optional[int] = None):
    """
    Return the conformal empirical quantile, or +inf if the rank exceeds n.

    ``axis=None`` flattens the input; otherwise each slice along ``axis`` is
    calibrated separately. ``np.partition`` selects the order statistic
    without fully sorting the input. Equal scores keep the same numeric value.
    For randomized boundary acceptance, use
    ``utility.tie_breaking.conformal_quantile_pair``, which also returns a key.
    """
    values = np.asarray(values)
    if axis is None:
        values = values.reshape(-1)
        n_samples = values.size
        rank = conformal_rank(n_samples, alpha)
        if rank > n_samples:
            return np.inf
        return np.partition(values, rank - 1)[rank - 1]

    n_samples = values.shape[axis]
    rank = conformal_rank(n_samples, alpha)
    if rank > n_samples:
        out_shape = list(values.shape)
        out_shape.pop(axis)
        return np.full(out_shape, np.inf)

    partitioned = np.partition(values, rank - 1, axis=axis)
    return np.take(partitioned, rank - 1, axis=axis)


def add_jitter(values, random_state: Optional[int] = 42, scale: float = 1e-10):
    """Add independent ``scale * Uniform(0, 1)`` noise to each entry.

    A fixed integer ``random_state`` makes the perturbations reproducible.
    A local NumPy generator supplies the draws without modifying the input.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(random_state)
    return values + scale * rng.random(values.shape)
