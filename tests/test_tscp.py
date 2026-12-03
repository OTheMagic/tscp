"""Independent numerical reference checks for TSCP.

The reference computes augmented sample statistics directly, inverts scores
numerically, and enumerates Cartesian cells. These calculations provide an
independent check of TSCPCalibration's cached transformations and slab search.
"""
import itertools
import math
import unittest
from fractions import Fraction
from unittest.mock import patch

import numpy as np

from utility.methods.tscp import TSCPCalibration, tscp_prediction
from utility.rectangle import Rectangle


def _augmented_score(column, candidate, value):
    if np.isneginf(candidate):
        return 1 / math.sqrt(len(column) + 1)
    if np.isposinf(candidate):
        return -1 / math.sqrt(len(column) + 1)
    augmented = np.append(column, candidate)
    return float((value - augmented.mean()) / augmented.std(ddof=1))


def _reference_transform(scores, lower, upper):
    result = np.empty_like(scores)
    for j, column in enumerate(scores.T):
        mean, variance = column.mean(), column.var(ddof=0)
        for i, value in enumerate(column):
            candidates = [lower[j], upper[j]]
            if value > mean:
                stationary = mean - variance / (value - mean)
                if lower[j] <= stationary <= upper[j]:
                    candidates.append(stationary)
            result[i, j] = max(_augmented_score(column, z, value) for z in candidates)
    return result


def _reference_quantile(values, alpha):
    rank = math.ceil((len(values) + 1) * (1 - Fraction(str(alpha))))
    return np.inf if rank > len(values) else float(sorted(values)[rank - 1])


def _reference_inverse(scores, quantile):
    """Numerically invert the increasing self-score in standardized units."""
    n = len(scores)
    limit = n / math.sqrt(n + 1)
    if quantile >= limit:
        return np.full(scores.shape[1], np.inf)
    if quantile <= -limit:
        return np.full(scores.shape[1], -np.inf)

    def self_score(delta):
        return (n / (n + 1)) * delta / math.hypot(1, delta / math.sqrt(n + 1))

    lo, hi = -1., 1.
    while self_score(lo) > quantile:
        lo *= 2
    while self_score(hi) < quantile:
        hi *= 2
    for _ in range(80):
        mid = (lo + hi) / 2
        if self_score(mid) <= quantile:
            lo = mid
        else:
            hi = mid
    return scores.mean(axis=0) + scores.std(axis=0) * ((lo + hi) / 2)


def _reference_full_cells(scores, alpha, domain_lower, lower):
    """Enumerate full cells using direct augmented statistics and numerical inversion."""
    d = scores.shape[1]
    domain_lower = np.broadcast_to(domain_lower, (d,))
    lower = np.broadcast_to(lower, (d,))
    global_transform = _reference_transform(scores, domain_lower, np.full(d, np.inf))
    q_global = _reference_quantile(global_transform.max(axis=1), alpha)
    global_upper = _reference_inverse(scores, q_global)
    bounds = np.full(d, -np.inf)
    if np.any(global_upper < lower):
        return bounds, global_upper, q_global, global_transform
    intervals = []
    for j in range(d):
        interior = sorted(x for x in scores[:, j] if lower[j] < x < global_upper[j])
        edges = [lower[j], *interior, global_upper[j]]
        intervals.append([(edges[k], edges[k + 1], k == len(edges) - 2)
                          for k in range(len(edges) - 1)])
    for cell in itertools.product(*intervals):
        lo = np.array([interval[0] for interval in cell])
        hi = np.array([interval[1] for interval in cell])
        closed = np.array([interval[2] for interval in cell])
        if np.any((lo == hi) & ~closed):
            continue
        q = _reference_quantile(_reference_transform(scores, lo, hi).max(axis=1), alpha)
        candidate = np.minimum(hi, _reference_inverse(scores, q))
        # Equality at a calibration breakpoint can differ by a few ulps when
        # recomputing augmented statistics. Check self-scores before rounding
        # a numerically accepted lower endpoint back onto the closed boundary.
        feasible = True
        for j in range(d):
            if np.isfinite(lo[j]):
                self_score = _augmented_score(scores[:, j], lo[j], lo[j])
                feasible &= self_score <= q + 2e-13
                if self_score <= q + 2e-13:
                    candidate[j] = max(candidate[j], lo[j])
            else:
                feasible &= not np.isneginf(candidate[j])
        if feasible:
            bounds = np.maximum(bounds, candidate)
    return bounds, global_upper, q_global, global_transform


class TSCPReferenceChecks(unittest.TestCase):
    def assertBoundsEqual(self, actual, expected):
        np.testing.assert_allclose(actual, expected, atol=3e-11, rtol=3e-11)

    def test_global_transform_matches_direct_augmented_statistics(self):
        rng = np.random.default_rng(197)
        for domain in (0., -np.inf):
            scores = rng.uniform(.02, 3., (7, 3)) if domain == 0 else rng.normal(size=(7, 3))
            cal = TSCPCalibration(scores, .3, domain_lower=domain)
            expected = _reference_transform(scores, np.full(3, domain), np.full(3, np.inf))
            self.assertBoundsEqual(cal.global_transform, expected)
            q = _reference_quantile(expected.max(axis=1), .3)
            self.assertAlmostEqual(cal.q_global, q, places=13)
            self.assertBoundsEqual(cal.global_upper, _reference_inverse(scores, q))

    def test_signed_slab_must_be_feasible_in_every_coordinate(self):
        scores = np.array([[-.1, -.6], [.9, -.9], [.7, .9], [-1., -.8], [.3, -.2]])
        cal = TSCPCalibration(scores, .5, domain_lower=-np.inf)
        expected, *_ = _reference_full_cells(scores, .5, [-.5, -.1], [-.5, -.1])
        np.testing.assert_allclose(expected, [-.1, -.0451989356], atol=5e-10, rtol=0.)
        self.assertBoundsEqual(cal.predict([-.5, -.1], mode="adaptive").upper, expected)
        self.assertBoundsEqual(cal.predict([-.5, -.1], mode="adaptive", full_cell=True).upper,
                               expected)

    def test_random_small_slab_and_full_cell_agree_with_reference(self):
        rng = np.random.default_rng(61841)
        for d, domain, repeats in ((1, 0., 3), (2, 0., 10), (2, -np.inf, 12),
                                   (3, -np.inf, 5)):
            for repetition in range(repeats):
                n = 5
                scores = rng.uniform(.02, 3., (n, d)) if domain == 0 else rng.normal(size=(n, d))
                lower = np.zeros(d) if domain == 0 else rng.uniform(-1.7, -.02, size=d)
                alpha = [.25, .5, .7][repetition % 3]
                with self.subTest(d=d, domain=domain, repetition=repetition, alpha=alpha):
                    cal = TSCPCalibration(scores, alpha, domain_lower=domain)
                    for mode in ("fixed", "adaptive"):
                        actual_lower = np.full(d, domain) if mode == "fixed" else lower
                        expected, global_upper, q, _ = _reference_full_cells(
                            scores, alpha, actual_lower, actual_lower)
                        for full_cell in (False, True):
                            actual = cal.predict(actual_lower, mode=mode, full_cell=full_cell)
                            self.assertBoundsEqual(actual.upper, expected)
                            self.assertBoundsEqual(actual.global_upper, global_upper)
                            self.assertAlmostEqual(actual.q_global, q, places=12)
                            self.assertEqual(actual.mode, mode)
                            self.assertEqual(actual.empty, bool(np.any(np.isneginf(expected))))

    def test_adaptive_domain_reuses_fixed_cache_but_recomputes_coarse_bounds(self):
        scores = np.array([[-2., -.2], [-1., -1.2], [.5, .8], [1., -.7], [3., 2.]])
        cal = TSCPCalibration(scores, .5)
        transform = cal.global_transform
        stored = transform.copy()
        upper, q = cal.global_upper.copy(), cal.q_global
        for lower in ([-2., -1.], [-.3, -.1], [-1., -.5]):
            result = cal.predict(lower, mode="adaptive")
            expected, adaptive_upper, adaptive_q, _ = _reference_full_cells(scores, .5, lower, lower)
            self.assertBoundsEqual(result.upper, expected)
            self.assertBoundsEqual(result.global_upper, adaptive_upper)
            self.assertAlmostEqual(result.q_global, adaptive_q, places=13)
            np.testing.assert_array_equal(cal.global_upper, upper)
            self.assertEqual(cal.q_global, q)
            self.assertIs(cal.global_transform, transform)
            np.testing.assert_array_equal(cal.global_transform, stored)

    def test_adaptive_lower_changes_both_coarse_and_final_bounds(self):
        scores = np.array([[-.1, -.6], [.9, -.9], [.7, .9], [-1., -.8], [.3, -.2]])
        cal = TSCPCalibration(scores, .5)
        narrow = cal.predict([-.5, -.1], mode="adaptive")
        wide = cal.predict([-1.5, -.5], mode="adaptive")
        self.assertNotAlmostEqual(narrow.q_global, wide.q_global)
        self.assertFalse(np.allclose(narrow.global_upper, wide.global_upper))
        self.assertFalse(np.allclose(narrow.upper, wide.upper))
        # Test-specific attainable domains need not contain calibration residuals.
        self.assertTrue(np.any(scores < narrow.lower))

    def test_fixed_default_has_infinite_lower_and_caches_each_backend(self):
        scores = np.array([[-.1, -.6], [.9, -.9], [.7, .9], [-1., -.8], [.3, -.2]])
        cal = TSCPCalibration(scores, .5)
        np.testing.assert_array_equal(cal.domain_lower, [-np.inf, -np.inf])
        expected, *_ = _reference_full_cells(scores, .5, -np.inf, -np.inf)
        with patch.object(cal, "_interval_transform", wraps=cal._interval_transform) as transform:
            for full_cell in (False, True):
                before = transform.call_count
                first = cal.predict(full_cell=full_cell)
                self.assertGreater(transform.call_count, before)
                count = transform.call_count
                repeated = cal.predict(full_cell=full_cell)
                self.assertEqual(transform.call_count, count)
                self.assertBoundsEqual(first.upper, expected)
                self.assertBoundsEqual(repeated.upper, expected)
                self.assertEqual(first.mode, "fixed")
                np.testing.assert_array_equal(first.lower, [-np.inf, -np.inf])
                self.assertIsNot(first, repeated)
                first.upper[:] = 123.
                first.global_upper[:] = 456.
                first.lower[:] = -789.
                clean = cal.predict(full_cell=full_cell)
                self.assertBoundsEqual(clean.upper, expected)
                np.testing.assert_array_equal(clean.global_upper, cal.global_upper)
                np.testing.assert_array_equal(clean.lower, [-np.inf, -np.inf])

    def test_fixed_diagnostics_are_cached_and_defensively_copied(self):
        scores = np.array([[-.1, -.6], [.9, -.9], [.7, .9], [-1., -.8], [.3, -.2]])
        for full_cell in (False, True):
            cal = TSCPCalibration(scores, .5)
            cal.predict(full_cell=full_cell)
            with patch.object(cal, "_interval_transform", wraps=cal._interval_transform) as transform:
                first, records = cal.predict(full_cell=full_cell, return_cells=True)
                count = transform.call_count
                repeated, clean_records = cal.predict(full_cell=full_cell, return_cells=True)
                self.assertEqual(transform.call_count, count)
                self.assertIsNot(first, repeated)
                self.assertIsNot(records, clean_records)
                if full_cell:
                    original_lo = clean_records[0]["lo"].copy()
                    records[0]["lo"][:] = 123.
                    records[0]["q"] = 456.
                    _, final_records = cal.predict(full_cell=True, return_cells=True)
                    np.testing.assert_array_equal(final_records[0]["lo"], original_lo)
                    self.assertEqual(final_records[0]["q"], clean_records[0]["q"])
                else:
                    original_q = clean_records[0][0]["q"]
                    records[0][0]["q"] = 456.
                    records[0].clear()
                    _, final_records = cal.predict(return_cells=True)
                    self.assertEqual(final_records[0][0]["q"], original_q)
                self.assertEqual(transform.call_count, count)

    def test_final_prediction_boundaries_are_closed(self):
        region = tscp_prediction(np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]]),
                                 .5, domain_lower=0.)
        self.assertIsInstance(region, Rectangle)
        self.assertFalse(hasattr(region, "fallback"))
        self.assertFalse(region.empty)
        self.assertTrue(np.all(region.upper_closed))
        self.assertTrue(region.contains(region.lower))
        self.assertTrue(region.contains(region.upper))
        outside = region.upper.copy()
        outside[0] = np.nextafter(outside[0], np.inf)
        np.testing.assert_array_equal(region.contain_points([region.lower, region.upper, outside]),
                                      [True, True, False])

    def test_partition_uses_distinct_interior_residuals_and_final_closed_interval(self):
        scores = np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]])
        cal = TSCPCalibration(scores, .5)
        lower = np.array([.1, .2])
        adaptive = cal.predict(lower, mode="adaptive")
        expected_intervals = []
        for j in range(2):
            interior = sorted(x for x in scores[:, j] if lower[j] < x < adaptive.global_upper[j])
            edges = [lower[j], *interior, adaptive.global_upper[j]]
            expected_intervals.append([(edges[k], edges[k + 1], k == len(edges) - 2)
                                       for k in range(len(edges) - 1)])
        _, full = cal.predict(lower, mode="adaptive", full_cell=True, return_cells=True)
        self.assertEqual(len(full), math.prod(len(x) for x in expected_intervals))
        for record in full:
            for j, index in enumerate(record["indices"]):
                expected = expected_intervals[j][index]
                self.assertEqual(record["lo"][j], expected[0])
                self.assertEqual(record["hi"][j], expected[1])
                self.assertEqual(record["upper_closed"][j], expected[2])
        region, slabs = cal.predict(lower, mode="adaptive", return_cells=True)
        self.assertTrue(np.all(region.upper_closed))
        for j, records in enumerate(slabs):
            for record in records:
                expected = expected_intervals[j][record["k"]]
                self.assertEqual((record["lo"], record["hi"], record["upper_closed"]), expected)

    def test_empty_initial_domain_is_empty_with_both_searches(self):
        cal = TSCPCalibration(np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]]), .5)
        for full_cell in (False, True):
            result = cal.predict(cal.global_upper + 1, mode="adaptive", full_cell=full_cell)
            self.assertTrue(result.empty)
            self.assertTrue(np.all(np.isneginf(result.upper)))
            self.assertFalse(result.contains(cal.global_upper + 1))

    def test_infinite_rank_returns_entire_attainable_domain(self):
        scores = np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]])
        for domain, lower in ((0., [.1, .2]), (-np.inf, [-np.inf, -.2])):
            cal = TSCPCalibration(scores, .1, domain_lower=domain)
            self.assertTrue(np.isposinf(cal.q_global))
            for mode in ("fixed", "adaptive"):
                actual_lower = np.full(2, domain) if mode == "fixed" else lower
                for full_cell in (False, True):
                    result = cal.predict(actual_lower, mode=mode, full_cell=full_cell)
                    self.assertIsInstance(result, Rectangle)
                    self.assertFalse(hasattr(result, "fallback"))
                    self.assertFalse(result.empty)
                    self.assertTrue(np.all(np.isposinf(result.upper)))
                    np.testing.assert_array_equal(result.lower, actual_lower)
                    self.assertTrue(np.all(result.upper_closed))
                    self.assertTrue(result.contains([1e10, 1e10]))
                    self.assertFalse(result.contains([1., actual_lower[1] - 1.]))
                    self.assertFalse(result.contains([np.inf, 1.]))
                self.assertTrue(cal.predict(actual_lower, mode=mode).same_as(
                    cal.predict(actual_lower, mode=mode, full_cell=True)))

    def test_ties_are_broken_reproducibly_without_mutating_input(self):
        scores = np.array([[0., 1.], [0., 1.], [.3, 1.], [.7, 2.]])
        original = scores.copy()
        cal = TSCPCalibration(scores, .5, random_state=293, jitter_scale=1e-9)
        same = TSCPCalibration(scores, .5, random_state=293, jitter_scale=1e-9)
        different = TSCPCalibration(scores, .5, random_state=294, jitter_scale=1e-9)
        np.testing.assert_array_equal(scores, original)
        np.testing.assert_array_equal(cal.scores, same.scores)
        self.assertFalse(np.array_equal(cal.scores, different.scores))
        self.assertTrue(np.all(cal.scores > scores))
        self.assertTrue(np.all(cal.scores - scores <= 1.001e-9))
        for column in cal.scores.T:
            self.assertEqual(len(np.unique(column)), len(column))
        self.assertBoundsEqual(cal.predict().upper, cal.predict(full_cell=True).upper)

    def test_distinct_inputs_are_not_perturbed(self):
        scores = np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]])
        cal = TSCPCalibration(scores, .5, random_state=4)
        np.testing.assert_array_equal(cal.scores, scores)
        scores[0, 0] = 100.
        self.assertEqual(cal.scores[0, 0], .1)

    def test_one_shot_matches_reusable_calibration(self):
        scores = np.array([[-2., -.2], [-1., -1.2], [.5, .8], [1., -.7], [3., 2.]])
        cal = TSCPCalibration(scores, .5, domain_lower=-np.inf)
        for mode in ("fixed", "adaptive"):
            lower = None if mode == "fixed" else [-.7, -.1]
            for full_cell in (False, True):
                actual = tscp_prediction(scores, .5, lower, mode=mode, full_cell=full_cell)
                expected = cal.predict(lower, mode=mode, full_cell=full_cell)
                np.testing.assert_array_equal(actual.upper, expected.upper)
                np.testing.assert_array_equal(actual.lower, expected.lower)
                self.assertEqual(actual.mode, mode)

    def test_input_validation(self):
        for scores in ([], [[1., 2.]], np.empty((2, 0)), [1., 2.],
                       [[1.], [np.nan]], [[1.], [np.inf]]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                TSCPCalibration(scores)
        scores = np.array([[.1, .3], [.5, .2], [1., .8]])
        for alpha in (0., 1., -.1, 1.1, np.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                TSCPCalibration(scores, alpha)
        with self.assertRaises(ValueError):
            TSCPCalibration([[-1.], [1.]], domain_lower=0.)
        cal = TSCPCalibration(scores, .5, domain_lower=0.)
        for lower in ([-1., 0.], [0., np.inf], [0., np.nan], [0., 0., 0.]):
            with self.subTest(lower=lower), self.assertRaises(ValueError):
                cal.predict(lower, mode="adaptive")
        for mode in ("unknown", None):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                cal.predict(mode=mode)
        with self.assertRaisesRegex(ValueError, "adaptive"):
            cal.predict([.1, .2])
        np.testing.assert_array_equal(cal.predict(0.).upper, cal.predict().upper)


class TSCPWrapperChecks(unittest.TestCase):
    def setUp(self):
        try:
            from utility.experiments import apply_absolute_method, apply_quantile_method
        except ModuleNotFoundError as error:
            self.skipTest(f"Experiment dependency unavailable: {error.name}")
        self.apply_absolute = apply_absolute_method
        self.apply_quantile = apply_quantile_method

    def test_absolute_wrapper_calls_canonical_tscp(self):
        from utility.methods.tscp import TSCPRegion
        scores = np.array([[.1, .3], [.5, .2], [1., .8], [2., 1.7]])
        for mode in ("fixed", "adaptive"):
            expected = tscp_prediction(scores, .5, mode=mode,
                                       lower=0. if mode == "adaptive" else None)
            for full_cell in (False, True):
                with patch.object(TSCPCalibration, "_refine", autospec=True,
                                  side_effect=TSCPCalibration._refine) as refined:
                    actual = self.apply_absolute(scores, method="TSCP", alpha=.5, n_test=3,
                                                 full_cell=full_cell, tscp_mode=mode)
                self.assertEqual(refined.call_count, 1)
                np.testing.assert_allclose(actual["adjustments"], np.tile(expected.upper, (3, 1)))
                self.assertTrue(np.all(actual["upper_closed"]))
                self.assertTrue(all(isinstance(region, TSCPRegion) for region in actual["objects"]))
                self.assertTrue(all(region.mode == mode for region in actual["objects"]))

    def test_quantile_wrapper_fixed_reuse_and_adaptive_test_domains(self):
        from utility.methods.tscp import TSCPRegion
        scores = np.array([[-.1, -.6], [.9, -.9], [.7, .9], [-1., -.8], [.3, -.2]])
        lengths = np.array([[1., .2], [3., 1.]])
        calibration = TSCPCalibration(scores, .5, domain_lower=-np.inf)
        for mode in ("fixed", "adaptive"):
            expected = ([calibration.predict()] * len(lengths) if mode == "fixed" else
                        [calibration.predict(-row / 2, mode="adaptive") for row in lengths])
            for name in ("TSCP", "tscp_signed"):
                for full_cell in (False, True):
                    with patch.object(TSCPCalibration, "_refine", autospec=True,
                                      side_effect=TSCPCalibration._refine) as refined:
                        actual = self.apply_quantile(scores, np.full_like(scores, 4.), lengths,
                                                     method=name, alpha=.5, full_cell=full_cell,
                                                     tscp_mode=mode)
                    self.assertEqual(refined.call_count, 1 if mode == "fixed" else len(lengths))
                    np.testing.assert_allclose(actual["adjustments"], [x.upper for x in expected])
                    self.assertTrue(np.all(actual["upper_closed"]))
                    for region, reference in zip(actual["objects"], expected):
                        self.assertIsInstance(region, TSCPRegion)
                        self.assertEqual(region.mode, mode)
                        np.testing.assert_array_equal(region.lower, reference.lower)
                        np.testing.assert_array_equal(region.global_upper, reference.global_upper)

    def test_quantile_fixed_outcome_empty_depends_on_test_width(self):
        scores = np.array([[-2.], [-1.7], [-1.4], [-1.1], [-.8]])
        result = self.apply_quantile(scores, np.full_like(scores, 5.), [[.2], [10.]],
                                     method="TSCP", alpha=.5)
        np.testing.assert_array_equal(result["adjustments"][0], result["adjustments"][1])
        np.testing.assert_array_equal(result["empty"], [True, False])
        self.assertTrue(all(region.mode == "fixed" and not region.empty
                            for region in result["objects"]))
        self.assertTrue(all(np.all(np.isneginf(region.lower)) for region in result["objects"]))


if __name__ == "__main__":
    unittest.main()
