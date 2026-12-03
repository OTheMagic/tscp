"""Score transformations and rectangular regions for signed residuals.

These helpers support GWC, Envelope, and TSCP by evaluating standardized
scores and converting their cutoffs to residual bounds.
``EnvelopeRegion`` adds GWC and Envelope diagnostics to ``Rectangle``.
"""
from dataclasses import dataclass, field

import numpy as np

from .rectangle import Rectangle


def score_at(t, mean, scale, n, z):
    """Evaluate a calibration residual's score at candidate residual ``z``.

    ``t`` is a calibration residual, ``mean`` and ``scale`` are its coordinate's
    calibration mean and standard deviation computed with ``ddof=0``, and
    ``n`` is the calibration sample size. Inputs broadcast according to NumPy
    rules. Infinite candidates use the limits for fixed finite ``t``.
    """
    t, z = np.broadcast_arrays(np.asarray(t, float), np.asarray(z, float))
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        delta = z - mean
        sigma = np.hypot(scale, delta / np.sqrt(n + 1))
        value = (t - mean) / sigma - (delta / sigma) / (n + 1)
    value = np.where(np.isposinf(z), -1 / np.sqrt(n + 1), value)
    return np.where(np.isneginf(z), 1 / np.sqrt(n + 1), value)


def interval_sup(t, mean, scale, n, lo, hi):
    """Maximize ``score_at(t, mean, scale, n, z)`` over ``lo <= z <= hi``.

    The interval endpoints and scale are scalar; ``t`` may contain several
    calibration residuals. Endpoints may be infinite. The maximum is taken
    over both endpoints and any interior stationary maximum.
    """
    t = np.asarray(t, float)
    if lo > hi or scale <= 0:
        raise ValueError("Require lo <= hi and positive scale.")
    result = np.maximum(score_at(t, mean, scale, n, lo),
                        score_at(t, mean, scale, n, hi))
    above = t > mean
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        critical = mean - scale * (scale / (t - mean))
        peak = np.hypot((t - mean) / scale, 1 / np.sqrt(n + 1))
    inside = above & (critical >= lo) & (critical <= hi)
    return np.where(inside, np.maximum(result, peak), result)


def link(q, mean, scale, n):
    """Invert ``score_at(z, mean, scale, n, z)`` for finite candidate ``z``.

    Return the candidate residual at scalar cutoff ``q``, broadcasting over
    ``mean`` and ``scale``. Cutoffs at or beyond the self-score's limiting
    values return negative or positive infinity.
    """
    mean, scale = np.asarray(mean, float), np.asarray(scale, float)
    limit = n / np.sqrt(n + 1)
    if q >= limit:
        return np.full(np.broadcast_shapes(mean.shape, scale.shape), np.inf)
    if q <= -limit:
        return np.full(np.broadcast_shapes(mean.shape, scale.shape), -np.inf)
    denom = np.sqrt((n - np.sqrt(n + 1) * q) * (n + np.sqrt(n + 1) * q))
    return mean + scale * q * (n + 1) / denom


@dataclass(init=False)
class EnvelopeRegion(Rectangle):
    """Shared rectangle geometry plus GWC/Envelope calibration diagnostics.

    ``gwc_upper`` and ``q_gwc`` store the global bounds and score cutoff.
    ``evaluations`` records regional search work, and ``fallback`` identifies
    a calibration condition that prevents refinement. Membership, emptiness,
    side lengths, volume, and intersection are implemented by ``Rectangle``.
    """

    lower: np.ndarray
    upper: np.ndarray
    gwc_upper: np.ndarray
    q_gwc: float
    # Declare a dataclass field for dataclasses.replace; attribute lookup uses
    # Rectangle.empty, which computes emptiness from the bounds and flags.
    empty: bool = field()
    evaluations: tuple = ()
    fallback: str = ""
    upper_closed: object = True
    gwc_upper_closed: object = True
    q_gwc_key: float = np.inf
    test_key: object = None

    def __init__(self, lower, upper, gwc_upper, q_gwc, empty=False,
                 evaluations=(), fallback="", upper_closed=True,
                 gwc_upper_closed=True, q_gwc_key=np.inf, test_key=None):
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        self.gwc_upper = np.asarray(gwc_upper, dtype=float)
        if (lower.ndim != 1 or upper.shape != lower.shape
                or self.gwc_upper.shape != lower.shape):
            raise ValueError("lower, upper, and gwc_upper must have the same (d,) shape")
        super().__init__(upper, lower, upper_closed=upper_closed,
                         allow_empty=True, empty=empty)
        self.q_gwc = q_gwc
        self.evaluations = evaluations
        self.fallback = fallback
        self.gwc_upper_closed = np.broadcast_to(
            np.asarray(gwc_upper_closed, dtype=bool), self.lower.shape
        ).copy()
        self.q_gwc_key = q_gwc_key
        self.test_key = test_key
