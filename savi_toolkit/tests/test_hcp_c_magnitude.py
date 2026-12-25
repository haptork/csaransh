import unittest

import numpy as np
from savi.burgers_magnitude import infer_burgers
from savi.lines_misc import set_crystal_physics


class PureCRepeatTests(unittest.TestCase):
    def test_pure_c_reports_frame_repeat_even_with_nonideal_axial_ratio(self):
        for c in (5.1677, 5.1867):
            frame = {'structure': 'hcp', 'lat_param': 3.2341, 'lat_c': c}
            set_crystal_physics(frame)
            result = infer_burgers([], [], {}, [0, 0, 0, 1], frame)
            assert result['burgers_type'] == '<0001>'
            assert result['burgers_magnitude'] == c
        fallback = dict(frame, lat_c=-1)
        assert np.isclose(infer_burgers([], [], {}, [0, 0, 0, 1], fallback)['burgers_magnitude'],
                          frame['lat_param'] * np.sqrt(8/3))
