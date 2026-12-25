"""A filled component must not collapse when its rim is alpha-filtered twice."""
import unittest
import numpy as np
from savi.contour_geometry import stable_alpha_shape, geometric_boundary_mask, component_alpha_shape, contour_consistency


class ComponentAlphaTests(unittest.TestCase):
    def test_large_filled_component_recovers_its_source_coverage(self):
        grid=np.stack(np.meshgrid(np.arange(-50,51,2.8),np.arange(-50,51,2.8)),axis=-1).reshape(-1,2)
        source=grid[np.linalg.norm(grid,axis=1)<50]
        mask,_=geometric_boundary_mask(np.column_stack([np.zeros(len(source)),source]),.03)
        rim=source[mask];shape,info=component_alpha_shape(rim,source,.03)
        self.assertEqual(info['before']['status'],'warning')
        self.assertTrue(info['reconstructed_from_component'])
        check=contour_consistency(source,np.array(shape.exterior.coords))
        self.assertEqual(check['status'],'ok')
        self.assertGreater(check['source_coverage'],.99)
        self.assertGreater(shape.area,7000.)
        self.assertGreater(shape.exterior.length,290.)

    def test_valid_small_rim_is_unchanged(self):
        source=np.array([[0,0],[10,0],[10,10],[0,10],[5,5]],float)
        rim=source[:4];old=stable_alpha_shape(rim,.03);new,info=component_alpha_shape(rim,source,.03)
        self.assertFalse(info['reconstructed_from_component'])
        self.assertEqual(old.wkb,new.wkb)

    def test_concavity_is_retained_and_disconnected_support_is_not_bridged(self):
        grid=np.stack(np.meshgrid(np.arange(0,31,2),np.arange(0,31,2)),axis=-1).reshape(-1,2)
        source=grid[(grid[:,0]<8)|(grid[:,1]<8)]
        # An incomplete, locally valid patch should be retried with the whole L.
        patch=np.array([[0,0],[4,0],[4,4],[0,4]],float)
        shape,info=component_alpha_shape(patch,source,.2)
        self.assertTrue(info['reconstructed_from_component'])
        self.assertLess(shape.area,700.)
        self.assertFalse(shape.covers(__import__('shapely').geometry.Point(20,20)))
        disconnected=np.r_[source,source+[80,0]]
        shape,info=component_alpha_shape(patch,disconnected,.2)
        self.assertFalse(info['reconstructed_from_component'])
        self.assertEqual(info['reason'],'component_alpha_geometry_unresolved')
