import math
import unittest

from savi.burgers_magnitude import _magnitude_for_candidate
from savi.crystal_constants import HCP_BURGERS_TYPES
from savi.crystal_physics import CrystalPhysics


class MeasuredHCPMagnitude(unittest.TestCase):
    def test_c_plus_a_uses_measured_periods_even_if_orientation_model_is_ideal(self):
        model = CrystalPhysics('hcp', dict(a=3., c=math.sqrt(8/3)*3.))
        candidate = next(c for c in HCP_BURGERS_TYPES if c['type']=='1/3<11-23>')
        self.assertAlmostEqual(_magnitude_for_candidate(candidate, model,
                                dict(structure='hcp', lat_param=3., lat_c=4.)), 5.)
        self.assertAlmostEqual(_magnitude_for_candidate(candidate, model,
                                dict(structure='hcp', lat_param=3., lat_c=6.)), math.sqrt(45))

    def test_explicit_nested_periods_take_priority_and_missing_c_keeps_model_fallback(self):
        model = CrystalPhysics('hcp', dict(a=3., c=5.))
        candidate = next(c for c in HCP_BURGERS_TYPES if c['type']=='1/3<11-23>')
        self.assertAlmostEqual(_magnitude_for_candidate(candidate, model,
            dict(lat_param=3., lat_c=6., lattice_params=dict(a=4., c=3.))), 5.)
        self.assertAlmostEqual(_magnitude_for_candidate(candidate, model,
                                dict(lat_param=3., lat_c=-1.)), math.sqrt(34))


if __name__ == '__main__':
    unittest.main()
