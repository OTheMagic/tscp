"""Transductively standardized conformal prediction.

Calibration scores are a finite array of shape (n, d), with n observations and
d targets. ``domain_lower`` specifies a fixed lower bound for each coordinate;
its default -inf allows all finite residuals, while zero restricts the fixed
domain to nonnegative residuals.

``TSCPCalibration`` computes score suprema over that domain, calibrates their
row maxima to obtain ``q_global``, and uses ``signed_geometry.link`` to obtain
the coarse upper bounds ``global_upper``. Default ``predict()`` refines the
box [domain_lower, global_upper] once and caches its final bounds.

``predict(lower=..., mode="adaptive")`` recomputes the coarse quantile on
[lower, +inf) and refines the resulting box [lower, global_upper]. Both bounds
can depend on the test input. Both modes share calibration statistics and
fixed-domain transformations. Calibration scores must lie in the fixed domain
but need not lie in the narrower domain supplied to an adaptive prediction.

Slabs partition the coarse box along one coordinate at a time. Interior
intervals are [lo, hi); the final interval includes hi. Regional suprema use
closed intervals because the score is continuous. The final rectangle has
closed bounds. ``full_cell=True`` evaluates the complete Cartesian partition
for verification; its number of cells grows exponentially with dimension.

If any calibration coordinate has ties, independent Uniform(0, jitter_scale)
perturbations are added to every entry before computing statistics and knots.
``scores`` exposes the prepared array, ``jittered`` records whether perturbation
was needed, and ``random_state`` controls the local generator. Already-distinct
scores are left unchanged. Membership methods never perturb test candidates.
This calibration-only preprocessing does not guarantee exchangeable tie
handling for discrete distributions. Such a scheme requires perturbing both
calibration and test residuals with a common prespecified independent noise law.
"""

from copy import deepcopy
from itertools import product

import numpy as np

from ..conformal_utils import conformal_rank
from ..rectangle import Rectangle
from ..signed_geometry import link, score_at


def _lower_vector(value, d, name):
    try:
        result = np.broadcast_to(np.asarray(value, dtype=float), (d,)).copy()
    except ValueError as exc:
        raise ValueError(f"{name} must be a scalar or a vector of length {d}") from exc
    if np.isnan(result).any() or np.isposinf(result).any():
        raise ValueError(f"{name} must be finite or -inf")
    return result


def _distinct(scores):
    return not np.any(np.diff(np.sort(scores, axis=0), axis=0) == 0)


def _prepare_scores(scores, jitter_scale, random_state):
    prepared = np.array(scores, dtype=float, copy=True)
    if (prepared.ndim != 2 or prepared.shape[0] < 2 or prepared.shape[1] < 1
            or not np.isfinite(prepared).all()):
        raise ValueError("scores must be a finite (n,d) array with n >= 2 and d >= 1")
    if not np.isscalar(jitter_scale) or not np.isfinite(jitter_scale) or jitter_scale < 0:
        raise ValueError("jitter_scale must be a finite nonnegative scalar")
    if _distinct(prepared):
        return prepared, False
    if jitter_scale == 0:
        raise ValueError("tied residuals require a positive jitter_scale")
    rng = np.random.default_rng(random_state)
    # Redraw the full independent noise array if rounding leaves an exact tie.
    for _ in range(16):
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = prepared + rng.uniform(0.0, jitter_scale, prepared.shape)
        if np.isfinite(candidate).all() and _distinct(candidate):
            return candidate, True
    raise ValueError("jitter_scale cannot resolve ties at this numeric scale; increase it")


class TSCPRegion(Rectangle):
    """A Rectangle carrying TSCP diagnostics; all geometry is inherited."""

    def __init__(self, lower, upper, global_upper, q_global, empty=False,
                 evaluations=(), full_cell=False, jittered=False, mode="fixed"):
        super().__init__(upper=upper, lower=lower, upper_closed=True,
                         allow_empty=True, empty=empty)
        self.global_upper = np.array(global_upper, dtype=float, copy=True)
        if self.global_upper.shape != self.upper.shape:
            raise ValueError("global_upper must match the rectangle's (d,) shape")
        self.q_global = q_global
        self.evaluations = tuple(evaluations)
        self.full_cell = full_cell
        self.jittered = jittered
        self.mode = mode
        # Empty predictions use -inf upper bounds in every coordinate.
        if self.empty:
            self.upper.fill(-np.inf)

    @property
    def gwc_upper(self):
        """Alias of global_upper matching EnvelopeRegion's bound diagnostics."""
        return self.global_upper

    @property
    def q_gwc(self):
        """Alias of q_global matching EnvelopeRegion's quantile diagnostics."""
        return self.q_global


class TSCPCalibration:
    """Fit reusable fixed-domain TSCP statistics and transformations.

    domain_lower is fixed independently of the calibration/test observations.
    Every calibration residual must be at least this bound in each coordinate.
    The default is -inf.
    predict() caches the final fixed prediction, separately for slab and
    full-cell calculations. Adaptive predict's lower is the test input's
    attainable lower bound and defines its own coarse calibration region.

    global_transform[i,j] is the supremum of ``signed_geometry.score_at`` for
    calibration score scores[i,j] as the candidate coordinate ranges from
    domain_lower[j] to infinity. The maximizing argument, stationary point,
    and peak are cached. Narrowing the candidate interval reuses the cached
    value whenever its maximizer lies inside the new interval. For each slab,
    the other coordinates range over the full coarse box being refined.
    """

    def __init__(self, scores, alpha=0.1, *, domain_lower=-np.inf,
                 random_state=42, jitter_scale=1e-10):
        self.scores, self.jittered = _prepare_scores(scores, jitter_scale, random_state)
        self.n, self.d = self.scores.shape
        self.rank = conformal_rank(self.n, alpha)
        self.alpha = alpha
        self.jitter_scale = float(jitter_scale)
        self.domain_lower = _lower_vector(domain_lower, self.d, "domain_lower")
        # Check unperturbed scores: noise can move a score across the domain bound.
        if np.any(np.asarray(scores, dtype=float) < self.domain_lower):
            raise ValueError("calibration residuals must belong to the fixed domain D")
        self.mean = self.scores.mean(axis=0)
        self.scale = self.scores.std(axis=0, ddof=0)
        if (not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all()
                or np.any(self.scale <= 0)):
            raise ValueError("calibration means/scales must be finite with positive scales")
        self.sorted = np.sort(self.scores, axis=0)
        self.limit = self.n / np.sqrt(self.n + 1)
        delta = self.scores - self.mean
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            self._critical = self.mean - self.scale * (self.scale / delta)
            self._peak = np.hypot(delta / self.scale, 1 / np.sqrt(self.n + 1))
        self._above_mean = delta > 0
        at_lower = score_at(self.scores, self.mean, self.scale, self.n, self.domain_lower)
        at_upper = np.full_like(self.scores, -1 / np.sqrt(self.n + 1))
        critical_inside = self._above_mean & (self._critical >= self.domain_lower)
        peaks = np.where(critical_inside, self._peak, -np.inf)
        choices = np.stack((at_lower, at_upper, peaks))
        selected = np.argmax(choices, axis=0)
        self.global_transform = choices.max(axis=0)
        self._maximizer = np.where(selected == 0, self.domain_lower,
                                  np.where(selected == 1, np.inf, self._critical))
        self.q_global = self._quantile(self.global_transform.max(axis=1))
        self.global_upper = link(self.q_global, self.mean, self.scale, self.n)
        self._fixed_predictions = {}
        # Read-only arrays protect cached transformations from in-place changes.
        for array in (self.scores, self.domain_lower, self.mean, self.scale,
                      self.sorted, self.global_transform, self.global_upper,
                      self._critical, self._peak, self._above_mean, self._maximizer):
            array.setflags(write=False)

    def _quantile(self, values):
        if self.rank > self.n:
            return np.inf
        # Linear-time selection avoids sorting all scores for each region.
        return float(np.partition(values, self.rank - 1)[self.rank - 1])

    def _self_scores(self, values):
        with np.errstate(invalid="ignore"):
            result = score_at(values, self.mean, self.scale, self.n, values)
        return np.where(np.isneginf(values), -self.limit,
                        np.where(np.isposinf(values), self.limit, result))

    def _self_score(self, value, j):
        if np.isneginf(value):
            return -self.limit
        if np.isposinf(value):
            return self.limit
        return float(score_at(value, self.mean[j], self.scale[j], self.n, value))

    def _interval_transform(self, j, lo, hi):
        """Score suprema for candidate coordinate j in [lo, hi], using the cache."""
        result = self.global_transform[:, j].copy()
        reuse = (self._maximizer[:, j] >= lo) & (self._maximizer[:, j] <= hi)
        changed = ~reuse
        if changed.any():
            t = self.scores[changed, j]
            endpoints = np.maximum(
                score_at(t, self.mean[j], self.scale[j], self.n, lo),
                score_at(t, self.mean[j], self.scale[j], self.n, hi),
            )
            critical = self._critical[changed, j]
            inside = self._above_mean[changed, j] & (critical >= lo) & (critical <= hi)
            result[changed] = np.where(
                inside, np.maximum(endpoints, self._peak[changed, j]), endpoints,
            )
        return result

    def _region(self, lower, upper, evaluations, full_cell, *, q_global,
                global_upper, mode, empty=False):
        return TSCPRegion(lower, upper, global_upper, q_global,
                          empty=empty, evaluations=tuple(evaluations),
                          full_cell=full_cell, jittered=self.jittered, mode=mode)

    def predict(self, lower=None, *, mode="fixed", full_cell=False, return_cells=False):
        """Produce a closed residual rectangle using fixed or adaptive TSCP.

        Fixed mode (default) refines [domain_lower, global_upper] once and
        reuses its final bounds. lower must be omitted or equal domain_lower;
        input-dependent attainable bounds belong in adaptive mode, or in the
        subsequent outcome-space intersection. Returned objects are copies,
        so modifying one prediction cannot corrupt the cached fixed result.

        Adaptive mode uses the supplied lower, defaulting to domain_lower. It computes
        a new coarse quantile on [lower, +inf), obtains its own global_upper,
        then partitions and refines [lower, global_upper]. The returned
        region's q_global/global_upper describe that input-specific domain;
        this calibration object's fixed-domain quantities are never overwritten.

        full_cell=False uses the O(d n^2) slab enclosure; True enumerates the
        full Cartesian partition for verification. Both use the same prepared
        scores. Fixed results are cached separately for the two backends.

        return_cells returns (region, diagnostics). Slab diagnostics are a
        list per coordinate; full-cell diagnostics are a flat list. Their
        upper_closed field describes partition intervals, not final bounds.
        Requesting diagnostics after a bounds-only call performs one further
        calculation to collect them, then caches them too.
        """
        if mode not in ("fixed", "adaptive"):
            raise ValueError("mode must be 'fixed' or 'adaptive'")
        lower = self.domain_lower.copy() if lower is None else _lower_vector(
            lower, self.d, "lower")
        if np.any(lower < self.domain_lower):
            raise ValueError("lower must lie within the fixed domain D")
        if mode == "fixed":
            if not np.array_equal(lower, self.domain_lower):
                raise ValueError("input-dependent lower bounds require mode='adaptive'")
            cached = self._fixed_predictions.get(bool(full_cell))
            if cached is not None and (not return_cells or cached[1] is not None):
                region, records = deepcopy(cached)
                return (region, records) if return_cells else region
            result = self._refine(lower, self.global_upper, self.q_global,
                                  mode, full_cell, return_cells)
            region, records = result if return_cells else (result, None)
            self._fixed_predictions[bool(full_cell)] = deepcopy((region, records))
            return result

        if self.rank > self.n or np.array_equal(lower, self.domain_lower):
            q_global, global_upper = self.q_global, self.global_upper
        else:
            transforms = np.column_stack([
                self._interval_transform(j, lower[j], np.inf) for j in range(self.d)
            ])
            q_global = self._quantile(transforms.max(axis=1))
            global_upper = link(q_global, self.mean, self.scale, self.n)
        return self._refine(lower, global_upper, q_global, mode, full_cell, return_cells)

    def _refine(self, lower, global_upper, q_global, mode, full_cell, return_cells):
        """Partition [lower, global_upper] and enclose its accepted regions."""
        records = [] if full_cell else [[] for _ in range(self.d)]
        zero_evaluations = (0,) if full_cell else (0,) * self.d
        if self.rank > self.n:
            region = self._region(lower, np.full(self.d, np.inf), zero_evaluations,
                                  full_cell, q_global=q_global,
                                  global_upper=global_upper, mode=mode)
            return (region, records) if return_cells else region
        floors = self._self_scores(lower)
        upper = global_upper.copy()
        # Preserve a lower endpoint accepted by score_at when link rounds below it.
        accepted = np.isfinite(lower) & (q_global >= floors)
        upper = np.where(accepted, np.maximum(upper, lower), upper)
        if (q_global <= -self.limit or np.any(q_global < floors)
                or np.any(upper < lower)):
            region = self._region(lower, np.full(self.d, -np.inf), zero_evaluations,
                                  full_cell, q_global=q_global,
                                  global_upper=global_upper, mode=mode, empty=True)
            return (region, records) if return_cells else region
        knots = []
        for j in range(self.d):
            interior = self.sorted[:, j]
            interior = interior[(interior > lower[j]) & (interior < upper[j])]
            knots.append(np.concatenate(([lower[j]], interior, [upper[j]])))
        if full_cell:
            return self._predict_full(lower, knots, return_cells, q_global=q_global,
                                      global_upper=global_upper, mode=mode)

        transforms = np.column_stack([
            self._interval_transform(j, lower[j], upper[j]) for j in range(self.d)
        ])
        left = np.maximum.accumulate(transforms, axis=1)
        right = np.maximum.accumulate(transforms[:, ::-1], axis=1)[:, ::-1]
        floor_left = np.maximum.accumulate(floors)
        floor_right = np.maximum.accumulate(floors[::-1])[::-1]
        bounds = np.full(self.d, -np.inf)
        evaluations = []
        for j, points in enumerate(knots):
            other = np.full(self.n, -np.inf)
            other_floor = -self.limit
            if j:
                other = np.maximum(other, left[:, j - 1])
                other_floor = max(other_floor, floor_left[j - 1])
            if j + 1 < self.d:
                other = np.maximum(other, right[:, j + 1])
                other_floor = max(other_floor, floor_right[j + 1])
            count = 0
            for k in range(len(points) - 2, -1, -1):
                lo, hi = points[k:k + 2]
                last = k == len(points) - 2
                active = self._interval_transform(j, lo, hi)
                q = self._quantile(np.maximum(active, other))
                # Monotonicity of the link lets one cached scalar check all
                # off-coordinate lower bounds, avoiding O(d) work per slab.
                required = max(other_floor, self._self_score(lo, j))
                survives = bool(q > -self.limit and q >= required
                                and (lo < hi or (last and np.isfinite(lo))))
                bound = min(hi, float(link(q, self.mean[j], self.scale[j], self.n)))
                if survives and np.isfinite(lo):
                    bound = max(lo, bound)
                count += 1
                if return_cells:
                    records[j].append(dict(k=k, lo=float(lo), hi=float(hi),
                                           upper_closed=last, q=q, bound=bound,
                                           survives=survives))
                if survives:
                    bounds[j] = bound
                    break
            evaluations.append(count)
            if return_cells:
                records[j].reverse()
        region = self._region(lower, bounds, evaluations, False, q_global=q_global,
                              global_upper=global_upper, mode=mode)
        return (region, records) if return_cells else region

    def _predict_full(self, lower, knots, return_cells, *, q_global, global_upper, mode):
        """Calibrate every Cartesian cell and enclose its accepted portion."""
        transforms = [
            [self._interval_transform(j, lo, hi) for lo, hi in zip(points[:-1], points[1:])]
            for j, points in enumerate(knots)
        ]
        bounds = np.full(self.d, -np.inf)
        records, count = [], 0
        for indices in product(*(range(len(points) - 1) for points in knots)):
            lo = np.array([knots[j][k] for j, k in enumerate(indices)])
            hi = np.array([knots[j][k + 1] for j, k in enumerate(indices)])
            closed = np.array([k == len(knots[j]) - 2 for j, k in enumerate(indices)])
            values = np.maximum.reduce([transforms[j][k] for j, k in enumerate(indices)])
            q = self._quantile(values)
            floor = self._self_scores(lo)
            survives = bool(q > -self.limit and np.all(q >= floor)
                            and np.all((lo < hi) | (closed & np.isfinite(lo))))
            cell_upper = np.minimum(hi, link(q, self.mean, self.scale, self.n))
            accepted = np.isfinite(lo) & (q >= floor)
            cell_upper = np.where(accepted, np.maximum(cell_upper, lo), cell_upper)
            if survives:
                bounds = np.maximum(bounds, cell_upper)
            count += 1
            if return_cells:
                records.append(dict(indices=indices, lo=lo, hi=hi, upper_closed=closed,
                                    q=q, bound=cell_upper, survives=survives))
        region = self._region(lower, bounds, (count,), True, q_global=q_global,
                              global_upper=global_upper, mode=mode)
        return (region, records) if return_cells else region


def tscp_prediction(scores, alpha=0.1, lower=None, *, domain_lower=-np.inf, mode="fixed",
                    full_cell=False, return_cells=False, random_state=42,
                    jitter_scale=1e-10):
    """One-shot TSCP; retain TSCPCalibration to reuse the final fixed bounds.

    Default: fixed TSCP on R^d, for either signed or absolute residuals.
    Fixed nonnegative domain: tscp_prediction(scores, alpha, domain_lower=0).
    Adaptive signed CQR: tscp_prediction(scores, alpha, lower=-width/2,
                                        mode="adaptive").
    Adaptive absolute residuals: lower=0 and mode="adaptive".
    full_cell=True selects the exhaustive verification benchmark.
    """
    return TSCPCalibration(scores, alpha, domain_lower=domain_lower,
                           random_state=random_state, jitter_scale=jitter_scale).predict(
                                lower, mode=mode, full_cell=full_cell,
                                return_cells=return_cells)


__all__ = ["TSCPCalibration", "TSCPRegion", "tscp_prediction"]
