"""Finite wide clusters must not be cut by single-reference minimum images."""
import unittest
import numpy as np
from scipy.spatial.distance import pdist
from savi.interface import _minimum_span_unwrap, _cluster_spans_pbc, _pbc_unwrap_cluster, _pbc_restore_cluster


class PeriodicClusterTests(unittest.TestCase):
    def test_wide_interior_cluster_is_unchanged(self):
        points = np.column_stack([np.linspace(29.4373,116.196,90), np.full(90,60.), np.full(90,60.)])
        box = [145.5992]*3
        self.assertGreater(np.ptp(points[:,0]), box[0]/2)
        np.testing.assert_array_equal(_minimum_span_unwrap(points, box), points)

    def test_true_boundary_crossing_is_unwrapped_and_order_independent(self):
        points = np.array([[98.,20.,30.], [99.,20.,30.], [0.,20.,30.], [1.,20.,30.], [2.,20.,30.]])
        result = _minimum_span_unwrap(points, [100.]*3)
        self.assertAlmostEqual(np.ptp(result[:,0]), 4.)
        order = np.array([2,4,0,3,1])
        reordered = _minimum_span_unwrap(points[order], [100.]*3)[np.argsort(order)]
        np.testing.assert_allclose(result, reordered)
        np.testing.assert_allclose((result-points)/100., np.round((result-points)/100.))

    def test_translating_a_wide_cluster_through_the_box_preserves_geometry(self):
        original = np.column_stack([np.linspace(20.,100.,81), np.linspace(30.,50.,81), np.full(81,40.)])
        translated = (original + [70.,0.,0.]) % 120.
        result = _minimum_span_unwrap(translated, [120.]*3)
        self.assertGreater(np.ptp(result[:,0]), 60.)
        np.testing.assert_allclose(pdist(result), pdist(original), atol=1e-10)

    def test_detection_and_restore_preserve_coordinate_metadata(self):
        coords = [[98.,20.,30.,1,1,1], [0.,20.,30.,1,1,1], [2.,20.,30.,1,1,1]]
        cascade = dict(box=[100.]*3, clusters={'1':[0,1,2]}, coords=[p.copy() for p in coords], eigen_features={'1':{'coords':[p[:3] for p in coords]}})
        self.assertTrue(_cluster_spans_pbc(cascade,'1'))
        saved = _pbc_unwrap_cluster(cascade,'1')
        self.assertAlmostEqual(np.ptp(np.array(cascade['coords'])[:,0]),4.)
        _pbc_restore_cluster(cascade,'1',saved)
        self.assertEqual(cascade['coords'],coords)
        self.assertEqual(cascade['eigen_features']['1']['coords'],[p[:3] for p in coords])
