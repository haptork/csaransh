"""FCC: a loop whose lines lie along <100> on a {111} habit is named by a vector that conserves
matter on that plane (savi.burgers_magnitude.infer_burgers)."""
import sys
import unittest
from pathlib import Path

TK = Path(__file__).resolve().parents[1]
sys.path.append(str(TK / 'anuvikar'))

from savi.burgers_magnitude import infer_burgers

FRAME = dict(structure='fcc', lat_param=3.615)


class DumbbellLinesOn111(unittest.TestCase):
    def test_100_lines_on_111_are_not_a_hirth_loop(self):
        # one layer of point defects on {111} needs b.n = a/sqrt3; 1/3<100> gives a third of that
        r = infer_burgers([], [], dict(family='{111}'), [0, 0, 1], FRAME)
        self.assertEqual(r['burgers_type'], 'undetermined')
        self.assertEqual(r['line_axis_indices'], [0, 0, 1])
        self.assertEqual(set(r['burgers_candidates']), {'1/3<111>', '1/2<110>'})
        self.assertIn('conserve matter', r['burgers_note'])
        self.assertNotIn('burgers_magnitude', r)

    def test_other_habits_and_other_lines_are_as_before(self):
        self.assertEqual(infer_burgers([], [], dict(family='{110}'), [1, 0, 0], FRAME)['burgers_type'], '1/3<100>')
        self.assertEqual(infer_burgers([], [], {}, [0, 0, 1], FRAME)['burgers_type'], '1/3<100>')
        r = infer_burgers([], [], dict(family='{111}'), [1, 1, 0], FRAME)
        self.assertEqual(r['burgers_type'], '1/2<110>')
        self.assertNotIn('burgers_note', r)
        self.assertEqual(infer_burgers([], [], dict(family='{111}'), [1, 1, 1], FRAME)['burgers_type'], '1/3<111>')


if __name__ == '__main__':
    unittest.main()
