import unittest
import numpy as np
from savi.crystal_physics import create_crystal_physics, get_crystal_physics, _crystal_physics_cache


class HCPMetricParameters(unittest.TestCase):
    def setUp(self):
        _crystal_physics_cache.clear()

    def test_measured_c_changes_model_and_cache_identity(self):
        first=get_crystal_physics(dict(structure='hcp',lat_param=3.,lat_c=4.5))
        second=get_crystal_physics(dict(structure='hcp',lat_param=3.,lat_c=6.))
        self.assertEqual((first.a,first.c),(3.,4.5))
        self.assertEqual((second.a,second.c),(3.,6.))
        self.assertIsNot(first,second)
        self.assertIs(first,get_crystal_physics(dict(structure='hcp',lat_param=3.,lat_c=4.5)))

    def test_nested_metric_precedence_and_cache_basal_parameter(self):
        common=dict(structure='hcp',lat_param=3.,lat_c=8.)
        first=get_crystal_physics(dict(common,lattice_params=dict(a=4.,c=5.)))
        second=get_crystal_physics(dict(common,lattice_params=dict(a=6.,c=5.)))
        self.assertEqual((first.a,first.c),(4.,5.))
        self.assertEqual((second.a,second.c),(6.,5.))
        self.assertIsNot(first,second)

    def test_missing_or_sentinel_c_preserves_fallback_and_cubic_ignores_it(self):
        for c in [None,-1.,float('nan')]:
            model=create_crystal_physics(dict(structure='hcp',lat_param=3.,lat_c=c))
            self.assertAlmostEqual(model.c,3*np.sqrt(8/3))
        for structure in ['bcc','fcc']:
            first=get_crystal_physics(dict(structure=structure,lat_param=3.,lat_c=4.5))
            second=get_crystal_physics(dict(structure=structure,lat_param=3.,lat_c=6.))
            self.assertIs(first,second)
            self.assertEqual(first.c,3.)

    def test_supplied_hcp_frame_cannot_reuse_previous_global_metric(self):
        from savi.lines_misc import set_crystal_physics, get_current_crystal_physics
        first=dict(structure='hcp',lat_param=3.,lat_c=4.5)
        second=dict(structure='hcp',lat_param=3.,lat_c=6.)
        set_crystal_physics(first)
        self.assertEqual(get_current_crystal_physics(second).c,6.)
        self.assertEqual(get_current_crystal_physics(first).c,4.5)
