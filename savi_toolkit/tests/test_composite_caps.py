import unittest
import numpy as np

from savi.composite_caps import cap_test, pair_caps

A, C = 3.2340552785223102, 5.16765012726139
SITE = np.sqrt(3) / 2 * A * A


def basal_disc(radius):
    """Basal lattice sites (one layer) inside a disc."""
    a1, a2 = np.array([A, 0, 0]), np.array([A / 2, A * np.sqrt(3) / 2, 0])
    n = int(radius / A) + 2
    pts = [i * a1 + j * a2 for i in range(-n, n + 1) for j in range(-n, n + 1)]
    return np.array([p for p in pts if np.linalg.norm(p) <= radius])


def caps(radius, b, shift=np.zeros(3)):
    """Two Omega = pi caps of a basal loop of radius R: z = +-h(rho), sheared along b."""
    D = basal_disc(radius)
    rho = np.linalg.norm(D[:, :2], axis=1)
    apex = radius / np.sqrt(3)
    h = apex * np.sqrt(np.clip(1 - (rho / radius) ** 2, 0, 1)) * 0.6 + 0.4 * apex
    bz = b / b[2]
    top = D + np.outer(h, bz)
    bot = D - np.outer(h, bz) + shift
    return top, bot


class CapTest(unittest.TestCase):
    b = np.array([A, 0, C]) / np.linalg.norm([A, 0, C])

    def test_two_facing_caps_are_one_loop(self):
        top, bot = caps(15.0, self.b)
        ok, rec = cap_test([(top, len(top)), (bot, len(bot))], self.b, SITE)
        self.assertTrue(ok, rec['reasons'])
        self.assertGreater(rec['iou'], 0.9)
        self.assertLess(max(rec['content_top'], rec['content_bottom']), 1.5)
        self.assertTrue(0.5 <= rec['apex_ratio'] <= 2.0)

    def test_side_by_side_loops_are_not_paired(self):
        top, bot = caps(12.0, self.b, shift=np.array([0, 40.0, 0]))
        ok, rec = cap_test([(top, len(top)), (bot, len(bot))], self.b, SITE)
        self.assertFalse(ok)
        self.assertIn('footprints_do_not_overlap', rec['reasons'])

    def test_full_content_sheets_are_not_caps(self):
        top, bot = caps(12.0, self.b)
        ok, rec = cap_test([(top, 2 * len(top)), (bot, 2 * len(bot))], self.b, SITE)
        self.assertFalse(ok)
        self.assertIn('not_half_content', rec['reasons'])

    def test_pair_caps_groups_broken_cap(self):
        top, bot = caps(15.0, self.b)
        left = top[:, 0] < 0
        pieces = [dict(key='t1', n=int(left.sum()), sites=top[left]),
                  dict(key='t2', n=int((~left).sum()), sites=top[~left]),
                  dict(key='b', n=len(bot), sites=bot)]
        groups, rejected = pair_caps(pieces, self.b, SITE)
        self.assertEqual(len(groups), 1)
        self.assertEqual(sorted(groups[0]['top'] + groups[0]['bottom']), ['b', 't1', 't2'])


if __name__ == '__main__':
    unittest.main()


class FamilyGroups(unittest.TestCase):
    """Step 3: decide site-contiguous non-basal groups (pair / lens / resultant)."""

    def setUp(self):
        from savi.parent_directions import hcp_table
        self.t = hcp_table(A, C)
        self.b = self.t.unit('<c+a>_0')

    def test_two_caps_with_ambiguous_resultant_pair_by_geometry(self):
        from savi.composite_caps import decide_family_groups, resultant_margin
        top, bot = caps(15.0, self.b)
        # members read all over the place: resultant between c and c+a_0
        mix = ['<20-23>_1', '<20-23>_6', '<20-23>_4']   # resultant 13.5 deg from c, 21 from c+a_0
        names_t = mix * (len(top) // 3) + mix[:len(top) % 3]
        names_b = list(names_t[:len(bot)])
        r = resultant_margin(self.t, names_t + names_b)
        self.assertFalse(r['decisive'])
        groups = [dict(key=0, sites=top, names=names_t, n=len(top)),
                  dict(key=1, sites=bot, names=names_b, n=len(bot))]
        dec = decide_family_groups(groups, self.t, SITE)
        self.assertEqual(len(dec), 1)
        self.assertEqual(dec[0]['route'], 'pair')
        # geometry pairs the caps along c+a_0 (contour); it no longer labels:
        # E3 of this mix is between c and c+a -> transformed c-type object
        self.assertEqual(dec[0]['geometry_b'], '<c+a>_0')
        self.assertEqual(dec[0]['projection_b'], '<c+a>_0')
        self.assertEqual(dec[0]['reading']['kind'], 'transformed')
        self.assertEqual(dec[0]['b'], '<c>')

    def test_one_contiguous_lens_is_split_and_kept_whole(self):
        from savi.composite_caps import decide_family_groups
        top, bot = caps(15.0, self.b)
        P = np.vstack([top, bot])
        names = ['<20-23>_1', '<20-23>_6'] * (len(P) // 2) + ['<20-23>_1'] * (len(P) % 2)
        pool = (P, np.tile(1.5 * self.b, (len(P), 1)))      # pair field along c+a_0
        dec = decide_family_groups([dict(key=0, sites=P, names=names, n=len(P))], self.t, SITE,
                                   pool=pool, attach_radius=3 * 3.18)
        self.assertEqual(len(dec), 1)
        self.assertEqual(dec[0]['route'], 'lens')
        self.assertEqual(dec[0]['reading']['kind'], 'standard')
        self.assertEqual(dec[0]['b'], '<c+a>_0')

    def test_flat_sheet_with_decisive_resultant(self):
        from savi.composite_caps import decide_family_groups
        D = basal_disc(12.0)
        names = ['<20-23>_1', '<20-23>_4'] * (len(D) // 2) + ['<20-23>_1'] * (len(D) % 2)
        dec = decide_family_groups([dict(key=0, sites=D, names=names, n=len(D))], self.t, SITE)
        self.assertEqual([d['route'] for d in dec], ['resultant'])
        self.assertEqual(dec[0]['b'], '<c>')

    def test_flat_sheet_with_ambiguous_resultant_falls_back(self):
        from savi.composite_caps import decide_family_groups
        D = basal_disc(12.0)
        names = (['<20-23>_1'] * 3 + ['<20-23>_4']) * (len(D) // 4) + ['<20-23>_1'] * (len(D) % 4)
        dec = decide_family_groups([dict(key=0, sites=D, names=names, n=len(D))], self.t, SITE)
        self.assertEqual(dec, [])
