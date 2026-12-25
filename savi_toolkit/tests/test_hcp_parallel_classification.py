"""The parallel-axis optimization preserves every classification matrix."""
import unittest
from unittest.mock import patch

import numpy as np

from savi import lines_misc
from savi.geo import Line, Point


class ParallelClassification(unittest.TestCase):
    def test_equal_scalar_matrices_with_reversed_axes_and_distinct_raw_angles(self):
        points = []
        lines = []
        for i in range(65):
            r = np.array([i % 3, i // 8, i % 8], float)
            direction = -1 if i % 2 else 1
            axis = Line(Point(r), Point(r + [direction, 0, 0]))
            tangent = Line(Point(r), Point(r + [direction, (i % 3)*.08, 0]))
            points.extend([list(r), list(r + [.2, 0, 0]), list(r + [.4, 0, 0])])
            indices = list(range(3*i, 3*i+3))
            lines.append(dict(id=i, points=indices, mainPoints=indices, eq=tangent, isVac=1,
                              subLine=None, forceAlign=dict(eq=axis, err=[True, 0],
                              structure='hcp', burgers_family='a')))
        cascade = dict(structure='hcp', lat_param=3.2, lat_c=5.1, coords=points,
                       clusters={'1': list(range(len(points)))})
        with patch.object(lines_misc, '_parallel_hcp_pairs', return_value=None):
            reference = lines_misc.cookLineAttrs(cascade, '1', lines, [], 68)
        result = lines_misc.cookLineAttrs(cascade, '1', lines, [], 68)
        self.assertEqual(result['adjacencyLineType'].format, 'csr')
        for key, a in reference.items():
            b = result[key]
            if hasattr(a, 'toarray'):
                a, b = a.toarray(), b.toarray()
            np.testing.assert_array_equal(a, b, err_msg=key)
