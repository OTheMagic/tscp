"""Signed-error rectangular shape templates following Tumu et al. (2024).

Source: https://github.com/nandantumu/conformal_region_designer, commit
47ff4f5183b3a4299c8ee554feb03980c1461b36.  The KDE, density-grid selection,
mean-shift clustering and per-shape score normalization follow the author's
implementation. Inputs are signed prediction errors. A kernel density estimate
selects grid points, mean-shift clustering groups them into rectangular
templates, and a separate calibration split sets their expansion or contraction.
Defaults are grid_size=20 and aspect_floor=.05. Clustering uses one job.
Calibration uses the exact finite-sample conformal rank, and volume calculation
accounts for overlap between rectangles.

Portions adapted under the MIT License:
Copyright (c) 2023 Renukanandan Tumu, Matthew Cleaveland
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright
notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.cluster import MeanShift, estimate_bandwidth
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KernelDensity

from ..tie_breaking import conformal_quantile_pair, draw_keys, lex_le


UPSTREAM_COMMIT = "47ff4f5183b3a4299c8ee554feb03980c1461b36"


def _interval_union_length(lower, upper):
    """Lebesgue measure of a finite collection of closed intervals."""
    if len(lower) == 0:
        return 0.0
    order = np.argsort(lower, kind="stable")
    left, right = float(lower[order[0]]), float(upper[order[0]])
    total = 0.0
    for index in order[1:]:
        if lower[index] <= right:
            right = max(right, float(upper[index]))
        else:
            total += right - left
            left, right = float(lower[index]), float(upper[index])
    return float(total + right - left)


def box_union_volume(lower, upper):
    """Exact sweep integration of axis-aligned boxes in one to three dimensions.

    Degenerate or empty boxes have zero volume. After discarding these boxes,
    any infinite bound yields infinite volume. Finite boxes are integrated
    exactly, including overlaps.
    """
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    if lower.ndim != 2 or lower.shape != upper.shape:
        raise ValueError("box bounds must be matching (components, dimension) arrays")
    if not 1 <= lower.shape[1] <= 3:
        raise ValueError("exact template union volume supports dimensions 1, 2, 3")
    if np.any(np.isnan(lower)) or np.any(np.isnan(upper)):
        raise ValueError("box bounds cannot contain NaN")
    keep = np.all(upper > lower, axis=1)
    lower, upper = lower[keep], upper[keep]
    if not len(lower):
        return 0.0
    if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
        return np.inf
    if lower.shape[1] == 1:
        return _interval_union_length(lower[:, 0], upper[:, 0])
    knots = np.unique(np.r_[lower[:, 0], upper[:, 0]])
    volume = 0.0
    for left, right in zip(knots[:-1], knots[1:]):
        active = (lower[:, 0] <= left) & (upper[:, 0] >= right)
        if np.any(active):
            volume += (right - left) * box_union_volume(lower[active, 1:], upper[active, 1:])
    return float(volume)


@dataclass
class ShapeTemplateRegion:
    """Union of calibrated rectangles in signed prediction-error space.

    To obtain outcome-space rectangles, callers add the point prediction to
    every component's lower and upper bounds.

    ``coordinate_lengths`` measures the projection of the actual union onto
    each coordinate; ``enclosure_lengths`` also includes gaps between projected
    intervals. ``contains`` evaluates the calibrated scalar score so
    randomized boundary ties agree exactly with the conformal decision.
    """

    lower: np.ndarray
    upper: np.ndarray
    template_lower: np.ndarray
    template_upper: np.ndarray
    aspect: np.ndarray
    normalization: np.ndarray
    cutoff: float
    cutoff_key: float
    test_key: float
    timings: dict
    diagnostics: dict

    def scores(self, signed_errors):
        errors = np.asarray(signed_errors, float)
        if errors.ndim == 1:
            errors = errors[None, :]
        if errors.ndim != 2 or errors.shape[1] != self.template_lower.shape[1]:
            raise ValueError("signed errors have the wrong dimension")
        component_scores = np.max(
            np.maximum(errors[None, :, :] - self.template_upper[:, None, :],
                       self.template_lower[:, None, :] - errors[None, :, :])
            * self.aspect[:, None, :], axis=2,
        ) * self.normalization[:, None]
        return np.min(component_scores, axis=0)

    def contains(self, signed_errors, *, test_keys=None):
        scores = self.scores(signed_errors)
        keys = self.test_key if test_keys is None else test_keys
        return lex_le(scores, keys, self.cutoff, self.cutoff_key)

    def contain_points(self, signed_errors):
        return self.contains(signed_errors)

    def volume(self):
        return box_union_volume(self.lower, self.upper)

    @property
    def coordinate_lengths(self):
        valid = np.all(self.upper >= self.lower, axis=1)
        if not np.any(valid):
            return np.zeros(self.lower.shape[1])
        return np.array([
            _interval_union_length(self.lower[valid, j], self.upper[valid, j])
            for j in range(self.lower.shape[1])
        ])

    @property
    def enclosure_lengths(self):
        valid = np.all(self.upper >= self.lower, axis=1)
        if not np.any(valid):
            return np.zeros(self.lower.shape[1])
        return np.max(self.upper[valid], axis=0) - np.min(self.lower[valid], axis=0)


def tumu_prediction(signed_errors, alpha=0.1, random_state=42, *,
                    grid_size=20, aspect_floor=0.05,
                    scalar_keys=None, test_key=None):
    """Fit on half the signed errors and conformalize on the other half.

    The first half has floor(n/2) rows.
    Density weights are computed from log densities relative to their maximum
    and normalized to sum to one. The constant grid cell volume cancels.
    ``timings`` separates geometry fit and conformal calibration. Region-volume
    evaluation is intentionally a separate call, so callers can time it too.
    """
    start = perf_counter()
    errors = np.asarray(signed_errors, float)
    if errors.ndim != 2 or errors.shape[1] not in (2, 3):
        raise ValueError("shape-template baseline expects signed (n,2) or (n,3) errors")
    if len(errors) < 4 or np.any(~np.isfinite(errors)):
        raise ValueError("need at least four finite signed-error rows")
    if not 0 < alpha < 1 or not 0 < aspect_floor <= 1 or int(grid_size) < 2:
        raise ValueError("invalid alpha, aspect floor or grid size")
    n, dimension = errors.shape
    first, second = train_test_split(np.arange(n), test_size=0.5,
                                     random_state=random_state)
    fit_errors = errors[first]
    rng = np.random.default_rng(random_state)
    all_keys = draw_keys((n,), rng, scalar_keys)
    candidate_key = float(draw_keys((), rng, test_key))
    bandwidth = len(first) ** (-1.0 / (dimension + 4))
    kde = KernelDensity(bandwidth=bandwidth, kernel="gaussian").fit(fit_errors)
    iqr = np.quantile(fit_errors, 0.75, axis=0) - np.quantile(fit_errors, 0.25, axis=0)
    grid_lower = np.min(fit_errors, axis=0) - iqr
    grid_upper = np.max(fit_errors, axis=0) + iqr
    if np.any(grid_upper <= grid_lower):
        raise ValueError("density geometry has a constant coordinate")
    grid = np.array(np.meshgrid(*[
        np.linspace(grid_lower[j], grid_upper[j], int(grid_size))
        for j in range(dimension)
    ])).reshape(dimension, -1).T
    log_density = kde.score_samples(grid)
    order = np.argsort(log_density)[::-1]
    weights = np.exp(log_density[order] - np.max(log_density))
    cumulative = np.cumsum(weights)
    cumulative /= cumulative[-1]
    count = int(np.argmax(cumulative >= 1.0 - alpha)) + 1
    density_points = grid[order[:count]]
    density_done = perf_counter()
    clustering_bandwidth = max(float(estimate_bandwidth(density_points)), 0.01)
    clustering = MeanShift(bandwidth=clustering_bandwidth, n_jobs=1).fit(density_points)
    cluster_done = perf_counter()
    clusters = [density_points[clustering.labels_ == label]
                for label in range(len(clustering.cluster_centers_))]
    lower = np.array([np.min(cluster, axis=0) for cluster in clusters])
    upper = np.array([np.max(cluster, axis=0) for cluster in clusters])
    widths = upper - lower
    maximum = np.max(widths, axis=1, keepdims=True)
    aspect = np.divide(widths, maximum, out=np.ones_like(widths), where=maximum > 0)
    aspect = np.maximum(aspect, float(aspect_floor))
    fit_scores = np.max(np.maximum(fit_errors[None, :, :] - upper[:, None, :],
                                   lower[:, None, :] - fit_errors[None, :, :])
                        * aspect[:, None, :], axis=2)
    normalization = 1.0 / (1e-8 + np.quantile(fit_scores, 1.0 - alpha, axis=1)
                           - np.min(fit_scores, axis=1))
    fit_done = perf_counter()
    cal_errors = errors[second]
    cal_scores = np.max(np.maximum(cal_errors[None, :, :] - upper[:, None, :],
                                   lower[:, None, :] - cal_errors[None, :, :])
                        * aspect[:, None, :], axis=2) * normalization[:, None]
    cutoff, cutoff_key = conformal_quantile_pair(np.min(cal_scores, axis=0),
                                                all_keys[second], alpha)
    # This is the exact inverse of score=max_j(aspect_j*edge_distance_j)*normalization.
    inflation = cutoff / (normalization[:, None] * aspect)
    result_lower, result_upper = lower - inflation, upper + inflation
    done = perf_counter()
    return ShapeTemplateRegion(
        result_lower, result_upper, lower, upper, aspect, normalization,
        float(cutoff), float(cutoff_key), candidate_key,
        {"density_seconds": density_done - start,
         "clustering_seconds": cluster_done - density_done,
         "shape_score_seconds": fit_done - cluster_done,
         "template_fit_seconds": fit_done - start,
         "conformal_seconds": done - fit_done,
         "construction_seconds": done - start},
        {"dimension": dimension, "n_template": len(first), "n_calibration": len(second),
         "grid_size_per_axis": int(grid_size), "grid_point_count": len(grid),
         "retained_density_points": count, "component_count": len(clusters),
         "kde_bandwidth": bandwidth, "clustering_bandwidth": clustering_bandwidth,
         "aspect_floor": float(aspect_floor), "upstream_commit": UPSTREAM_COMMIT},
    )
