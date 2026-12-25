import unittest
import numpy as np
from scipy.spatial.distance import pdist
from savi.utils import project_onto_plane

class ProjectionRobustness(unittest.TestCase):
    def test_signed_axes_and_near_axial_normals_are_finite(self):
        for normal in [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[-1,1e-14,0]]:
            n=np.array(normal,dtype=float);n/=np.linalg.norm(n)
            p=np.array([[1.,2.,3.],[4.,-3.,2.],[-2.,4.,5.]])
            p-=np.outer(p@n,n)
            q=project_onto_plane(p,n,[0,0,0])
            self.assertTrue(np.isfinite(q).all())
            np.testing.assert_allclose(pdist(q),pdist(p),atol=1e-10)
    def test_invalid_normals_fail_explicitly(self):
        for normal in [[0,0,0],[float('nan'),0,1],[1,2]]:
            with self.assertRaises(ValueError):project_onto_plane(np.zeros((3,3)),normal,[0,0,0])
    def test_extreme_normal_scales_preserve_projection(self):
        points=np.array([[1.,2.,3.],[2.,4.,5.],[3.,-2.,1.]])
        expected=project_onto_plane(points,[-1,0,0],[0,0,0])
        for scale in [1e-300,1e300]:
            actual=project_onto_plane(points,[-scale,0,0],[0,0,0])
            np.testing.assert_allclose(actual,expected)
