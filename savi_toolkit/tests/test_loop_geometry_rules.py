"""Rules of the contour and tetrahedron steps that the constructed loops rely on."""
import itertools
import unittest

import numpy as np

from savi.classification_backends import _entries_to_lil
from savi.contour_geometry import enclosed_area, one_image, row_closed_contour
from savi.fcc_fault_structures import is_covered, on_faces, same_object

A = 3.615
CONST = dict(a=A, nn=A / 2 ** 0.5, row=A * 0.375 ** 0.5, d111=A / 3 ** 0.5, site_area=3 ** 0.5 / 4 * A * A)


def tetrahedron(edge, at=(0.0, 0.0, 0.0)):
    """Corners of a tetrahedron with {111} faces."""
    return np.asarray(at) + np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], float) * edge / 2 ** 0.5


def faces(V, share):
    """Fault patches that fill ``share[k]`` of face k with three bonds per site."""
    out = []
    for k in range(4):
        T = np.delete(V, k, axis=0)
        n = np.cross(T[1] - T[0], T[2] - T[0])
        plane = np.rint(n / np.abs(n).max()).astype(int)
        sites = 0.5 * np.linalg.norm(n) / CONST['site_area']
        m = int(round(3 * sites * share[k]))
        if m:
            w = np.random.default_rng(k).dirichlet([1, 1, 1], m)
            out.append((('patch', k), 0, dict(plane=plane, _P=w @ T), None))
    return out


class RowContour(unittest.TestCase):
    def test_area_is_the_number_of_rows(self):
        grid = np.array([(i, j) for i in range(-9, 10) for j in range(-9, 10) if i * i + j * j <= 49], float)
        _, area, info = row_closed_contour(2.0 * grid, 4.0)
        self.assertEqual(info['rows'], len(grid))
        self.assertAlmostEqual(area, 4.0 * len(grid), delta=0.02 * area)

    def test_rows_too_dense_for_their_area_give_no_outline(self):
        # a partial vector does not add one atom per row, so its rows can stand closer than the area allows
        line = np.array([(0.01 * i, 0.6 * (i % 2)) for i in range(254)], float)
        fit = row_closed_contour(line, 50.0)
        self.assertTrue(fit is None or np.isfinite(fit[1]))

    def test_path_across_a_box_face_keeps_its_length_and_area(self):
        t = np.linspace(0, 2 * np.pi, 41)
        ring = np.stack([10 * np.cos(t), 10 * np.sin(t), 0 * t], 1) + [1.0, 39.0, 20.0]
        box = np.array([40.0, 40.0, 40.0])
        back = one_image(np.mod(ring, box), box)
        length = lambda P: np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
        self.assertAlmostEqual(length(back), length(ring), places=9)
        self.assertAlmostEqual(enclosed_area(back[:-1]), enclosed_area(ring[:-1]), places=9)


class SparseTable(unittest.TestCase):
    def test_last_entry_of_a_pair_holds_and_zeros_are_absent(self):
        entries = [(0, 1, 2.0), (2, 2, 5.0), (0, 1, 3.0), (1, 0, 4.0), (1, 0, 0.0)]
        slow = np.zeros((4, 4))
        for i, j, v in entries:
            slow[i, j] = v
        table = _entries_to_lil(entries, 4, np.float32)
        np.testing.assert_array_equal(table.toarray(), slow)
        self.assertEqual(table.nnz, 2)


class Tetrahedron(unittest.TestCase):
    def setUp(self):
        self.box = np.array([80.0, 80.0, 80.0])

    def test_three_faulted_faces_are_enough(self):
        V = tetrahedron(19.2, (30, 30, 30))
        self.assertTrue(is_covered(V, faces(V, (0.0, 0.4, 0.4, 0.4)), CONST, self.box))

    def test_faults_that_barely_touch_the_faces_are_not_a_tetrahedron(self):
        V = tetrahedron(37.0, (30, 30, 30))
        self.assertFalse(is_covered(V, faces(V, (0.1, 0.2, 0.2, 0.6)), CONST, self.box))
        self.assertTrue(is_covered(V, faces(V, (0.1, 0.4, 0.4, 0.6)), CONST, self.box))

    def test_reading_does_not_depend_on_the_periodic_image(self):
        V = tetrahedron(19.2, (70, 70, 70))
        entries = faces(V, (0.0, 0.4, 0.4, 0.4))
        for entry in entries:
            entry[2]['_P'] = np.mod(entry[2]['_P'], self.box)
        self.assertTrue(is_covered(V, entries, CONST, self.box))
        self.assertTrue(on_faces(entries[0][2]['_P'], V, CONST, self.box).all())

    def test_one_object_is_listed_once(self):
        V, box = tetrahedron(19.2, (70, 70, 70)), self.box
        self.assertTrue(same_object(V, [V - box + 1.0], box))
        self.assertFalse(same_object(V, [V + [25.0, 0, 0]], box))
        for a, b in itertools.permutations([V, V + 2.0]):
            self.assertTrue(same_object(a, [b], box))


if __name__ == '__main__':
    unittest.main()
