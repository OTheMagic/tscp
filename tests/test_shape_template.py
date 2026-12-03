"""Shape-template geometry and score-inversion checks using explicit boxes."""
import unittest
import numpy as np

from utility.methods.shape_template import ShapeTemplateRegion, box_union_volume


class TemplateGeometryChecks(unittest.TestCase):
    def test_overlap_volume_2d_and_3d(self):
        for d in (2, 3):
            lo = np.array([[0] * d, [1] * d], float)
            hi = lo + 2
            self.assertEqual(box_union_volume(lo, hi), 2 * 2 ** d - 1)
            self.assertEqual(box_union_volume(np.r_[lo, lo], np.r_[hi, hi]), 2 * 2 ** d - 1)

    def test_empty_and_unbounded(self):
        self.assertEqual(box_union_volume(np.array([[1, 0]]), np.array([[0, 1]])), 0)
        self.assertEqual(box_union_volume(np.full((1, 3), -np.inf), np.full((1, 3), np.inf)), np.inf)

    def test_score_inverse_anisotropy_and_negative_cutoff(self):
        lo = np.array([[-2., -1.], [2., 1.]])
        hi = np.array([[1., 2.], [4., 5.]])
        aspect = np.array([[1., .05], [.5, 1.]])
        norm = np.array([.2, .4])
        x = np.random.default_rng(5).normal(size=(1000, 2)) * 5
        for cutoff in (-.05, 0., .3):
            inflation = cutoff / (norm[:, None] * aspect)
            r = ShapeTemplateRegion(lo-inflation, hi+inflation, lo, hi, aspect,
                                    norm, cutoff, .5, .2, {}, {})
            direct = np.any(np.all((x[None] >= r.lower[:, None]) &
                                   (x[None] <= r.upper[:, None]), axis=2), axis=0)
            np.testing.assert_array_equal(r.contains(x), direct)

    def test_projection_omits_gap(self):
        lo = np.array([[0., 0.], [4., 0.]])
        hi = np.array([[1., 1.], [5., 1.]])
        r = ShapeTemplateRegion(lo, hi, lo, hi, np.ones((2, 2)), np.ones(2),
                                0., .5, .2, {}, {})
        np.testing.assert_array_equal(r.coordinate_lengths, [2., 1.])
        np.testing.assert_array_equal(r.enclosure_lengths, [5., 1.])


if __name__ == "__main__":
    unittest.main()
