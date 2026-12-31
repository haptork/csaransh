"""The order of the defects in the file and the position of the box must not enter the analysis."""
import unittest

import numpy as np

from savi.composite_caps import _member_groups
from savi.interface import order_cluster_members


def frame(shift=(0, 0, 0), permutation=None):
    """Forty dumbbells (site, two atoms) and ten vacancies of one cluster, as AnuVikar lists them."""
    rng = np.random.default_rng(5)
    box = np.array([40.0, 44.0, 50.0])
    sites = np.unique(rng.integers(0, 9, (80, 3)), axis=0)[:50] * 1.7
    groups = [[s, s + [0.4, 0.3, 0.8], s - [0.4, 0.3, 0.8]] if k < 40 else [s] for k, s in enumerate(sites)]
    order = np.arange(50) if permutation is None else np.r_[permutation, np.arange(40, 50)]
    groups = [groups[k] for k in order]
    x = np.mod(np.concatenate(groups) + shift, box)
    ends = np.cumsum([len(g) for g in groups[:40]]).tolist()
    label = [(int(k), m) for k, g in zip(order, groups) for m in range(len(g))]
    return dict(coords=[[*p, 1, 1, 1] for p in x], co_defects=ends, box=box.tolist(),
                clusters={'1': list(range(len(x)))}), label


class MemberOrder(unittest.TestCase):
    def ordered(self, *a):
        cascade, label = frame(*a)
        order_cluster_members(cascade)
        return cascade, [label[i] for i in cascade['clusters']['1']]

    def test_file_order_and_box_position_do_not_matter(self):
        _, reference = self.ordered()
        rng = np.random.default_rng(1)
        for shift in ((0, 0, 0), (30, 0, 0), (33, 36, 41)):
            _, moved = self.ordered(shift, rng.permutation(40))
            self.assertEqual(moved, reference)

    def test_atoms_of_a_dumbbell_stay_together(self):
        _, members = self.ordered((33, 36, 41))
        for k in range(40):
            i = members.index((k, 0))
            self.assertEqual(members[i:i + 3], [(k, 0), (k, 1), (k, 2)])

    def test_composite_reading_follows_the_members(self):
        cascade, members = self.ordered((0, 0, 0), np.arange(40)[::-1])
        groups = _member_groups(np.asarray(cascade['co_defects']), np.asarray(cascade['clusters']['1']))
        self.assertEqual([39 - g for g in groups], [k for k, m in members if m == 0 and k < 40])


if __name__ == '__main__':
    unittest.main()
