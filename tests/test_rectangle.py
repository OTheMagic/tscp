"""Shared prediction-region geometry checks."""
from dataclasses import replace

import unittest

import numpy as np

from utility import methods
from utility.rectangle import Rectangle
from utility.signed_geometry import EnvelopeRegion


class RectangleChecks(unittest.TestCase):
    def test_closed_and_open_faces_include_only_real_points(self):
        region = Rectangle([1., 2.], [-1., 0.], upper_closed=[True, False])
        points = [[-1., 0.], [1., 1.], [1., 2.], [-2., 1.], [np.nan, 1.]]
        expected = [True, True, False, False, False]
        np.testing.assert_array_equal(region.contain_points(points), expected)
        for point, accepted in zip(points, expected):
            self.assertEqual(region.contains(point), accepted)
        np.testing.assert_array_equal(region.length_along_dimensions(), [2., 2.])
        self.assertEqual(region.volume(), 4.)

    def test_unbounded_faces_reject_infinite_candidates(self):
        region = Rectangle([np.inf, 1.], -np.inf)
        points = [[1e300, -1e300], [0., 1.], [np.inf, 0.],
                  [-np.inf, 0.], [0., np.inf], [0., np.nan]]
        expected = [True, True, False, False, False, False]
        np.testing.assert_array_equal(region.contain_points(points), expected)
        self.assertTrue(np.isposinf(region.volume()))
        for point, accepted in zip(points, expected):
            self.assertEqual(region.contains(point), accepted)

    def test_empty_representations_have_consistent_geometry(self):
        regions = [
            Rectangle([-1., np.inf], [0., -np.inf], allow_empty=True),
            Rectangle([0., np.inf], [0., -np.inf], upper_closed=[False, True]),
            Rectangle([-np.inf, np.inf], -np.inf, allow_empty=True),
            Rectangle([1., np.inf], [-1., -np.inf], empty=True),
        ]
        full = Rectangle([np.inf, np.inf], -np.inf)
        for region in regions:
            with self.subTest(lower=region.lower, upper=region.upper):
                self.assertTrue(region.empty)
                self.assertFalse(region.contains([0., 0.]))
                self.assertFalse(region.contain_points([[0., 0.], [1., 1.]]).any())
                np.testing.assert_array_equal(region.length_along_dimensions(), [0., 0.])
                self.assertEqual(region.volume(), 0.)
                self.assertIsNone(region.intersection(full))
                self.assertFalse(full.intersects(region))

    def test_closed_singleton_with_unbounded_other_axis_has_zero_volume(self):
        region = Rectangle([0., np.inf], [0., -np.inf])
        self.assertFalse(region.empty)
        self.assertTrue(region.contains([0., 1e100]))
        self.assertEqual(region.volume(), 0.)

    def test_single_and_multiaxis_batch_membership(self):
        region = Rectangle([1., 2.])
        self.assertTrue(region.contain_points([.5, 1.]))
        points = np.array([[[0., 0.], [2., 1.]], [[1., 2.], [.5, 3.]]])
        np.testing.assert_array_equal(region.contain_points(points),
                                      [[True, False], [True, False]])
        self.assertEqual(region.contain_points(np.empty((0, 2))).shape, (0,))
        self.assertEqual(region.contain_points(np.empty((2, 0, 2))).shape, (2, 0))
        for wrong in (1., [1.], [[1.]], np.ones((3, 4, 1))):
            with self.subTest(shape=np.shape(wrong)), self.assertRaises(ValueError):
                region.contain_points(wrong)
        with self.assertRaises(ValueError):
            region.contains([[.5, 1.]])

    def test_intersection_preserves_the_active_upper_faces(self):
        first = Rectangle([2., 5.], [0., 0.], upper_closed=[False, True])
        second = Rectangle([3., 4.], [1., -1.], upper_closed=[True, False])
        overlap = first.intersection(second)
        np.testing.assert_array_equal(overlap.lower, [1., 0.])
        np.testing.assert_array_equal(overlap.upper, [2., 4.])
        np.testing.assert_array_equal(overlap.upper_closed, [False, False])
        self.assertTrue(overlap.contains([1., 0.]))
        self.assertFalse(overlap.contains([2., 3.]))
        self.assertTrue(overlap.same_as(second.intersection(first)))
        open_touch = Rectangle([1.], upper_closed=False)
        touching = Rectangle([2.], [1.])
        self.assertIsNone(open_touch.intersection(touching))
        closed_touch = Rectangle([1.]).intersection(touching)
        self.assertFalse(closed_touch.empty)
        self.assertTrue(closed_touch.contains([1.]))
        equal_upper = Rectangle([1.]).intersection(Rectangle([1.], upper_closed=False))
        self.assertFalse(equal_upper.upper_closed[0])

    def test_bound_updates_recompute_geometric_emptiness_and_keep_closure(self):
        region = Rectangle([2., 3.], upper_closed=[False, True])
        region.update_upper(0., index=0)
        self.assertTrue(region.empty)
        region.update_lower(-1., index=0)
        self.assertFalse(region.empty)
        np.testing.assert_array_equal(region.upper_closed, [False, True])
        region.update_upper([2., 3.])
        region.update_lower([0., 1.])
        self.assertTrue(region.contains([1., 3.]))
        self.assertFalse(region.contains([2., 3.]))
        forced = Rectangle([1.], empty=True)
        forced.update_upper([2.])
        forced.update_lower([-1.])
        self.assertTrue(forced.empty)
        with self.assertRaises(ValueError):
            region.update_upper([1.])
        with self.assertRaises(ValueError):
            region.update_lower([1.])

    def test_same_as_distinguishes_closure_and_explicit_empty_state(self):
        self.assertTrue(Rectangle([1.]).same_as(Rectangle([1. + 1e-10])))
        self.assertFalse(Rectangle([1.]).same_as(Rectangle([1.], upper_closed=False)))
        self.assertFalse(Rectangle([1.]).same_as(Rectangle([1.], empty=True)))
        self.assertTrue(Rectangle([np.inf], -np.inf).same_as(Rectangle([np.inf], -np.inf)))

    def test_invalid_shapes_bounds_and_default_inversion_rejection(self):
        for upper in (1., [], [[1.]], [np.nan]):
            with self.subTest(upper=upper), self.assertRaises(ValueError):
                Rectangle(upper)
        for lower in (np.inf, np.nan, [0., 1.], [[0.]]):
            with self.subTest(lower=lower), self.assertRaises(ValueError):
                Rectangle([1.], lower)
        with self.assertRaises(ValueError):
            Rectangle([1.], [2.])
        with self.assertRaises(ValueError):
            Rectangle([1.], upper_closed=[True, False])


class MethodRectangleChecks(unittest.TestCase):
    def test_single_region_methods_share_rectangle_geometry(self):
        scores = np.arange(1., 9.)[:, None] * [1., 2.]
        cases = [
            (methods.unscaled_prediction, ()),
            (methods.empirical_copula_prediction, ()),
            (methods.data_spliting_CHR_prediction, ()),
            (methods.gwc_prediction, ()),
            (methods.envelope_prediction, ()),
            (methods.tscp_prediction, ()),
            (methods.bonferroni_prediction, ()),
            (methods.naive_prediction, ()),
            (methods.data_splitting_oracle_prediction, (0., 1.)),
            (methods.data_splitting_standardized_prediction, ()),
        ]
        for predict, args in cases:
            with self.subTest(method=predict.__name__):
                region = predict(scores, *args, alpha=.5)
                self.assertIsInstance(region, Rectangle)
                points = np.array([[0., 0.], [1e10, 1e10]])
                np.testing.assert_array_equal(region.contain_points(points),
                                              [region.contains(point) for point in points])

    def test_signed_region_retains_diagnostics_and_explicit_empty(self):
        region = EnvelopeRegion([-np.inf], [np.inf], [np.inf], np.inf,
                                empty=True, fallback="existing_diagnostic")
        self.assertIsInstance(region, Rectangle)
        self.assertTrue(region.empty)
        self.assertEqual(region.fallback, "existing_diagnostic")
        self.assertFalse(region.contains([0.]))

    def test_signed_region_supports_existing_dataclass_replacement(self):
        region = EnvelopeRegion([0.], [1.], [2.], .5,
                                upper_closed=False, test_key=.2)
        copied = replace(region, lower=np.array([-.5]), test_key=.3)
        self.assertIsInstance(copied, Rectangle)
        self.assertFalse(copied.empty)
        self.assertTrue(copied.contains([-.5]))
        self.assertFalse(copied.contains([1.]))
        self.assertEqual(copied.test_key, .3)
        self.assertEqual(region.test_key, .2)
        np.testing.assert_array_equal(region.lower, [0.])
        np.testing.assert_array_equal(copied.gwc_upper, [2.])
        self.assertEqual(copied.q_gwc, .5)
        forced = replace(region, empty=True)
        self.assertTrue(forced.empty)
        self.assertTrue(replace(forced, test_key=.4).empty)
        self.assertFalse(replace(forced, empty=False).empty)

    def test_cqhr_keeps_multiple_test_input_adjustments(self):
        scores = np.array([[1., 1.], [-1., -3.], [3., 2.]])
        result = methods.cqhr_adjustments(scores, [[2., 4.], [4., 2.], [2., 2.]],
                                          [[2., 6.], [4., 2.]], .5)
        self.assertEqual(result.adjustments.shape, (2, 2))
        self.assertEqual(result.contains(np.zeros((2, 2))).shape, (2,))


if __name__ == "__main__":
    unittest.main()
