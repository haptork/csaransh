import unittest
import numpy as np

from savi.parent_directions import (
    hcp_table, HALF_STEP_4IDX, TRANSLATION_4IDX, vec4, parent_table, has_parent_table,
    FCC_DUMBBELL_411, FCC_411_PARENT, FCC_PARENT_111,
)
from savi.crystal_physics import CrystalPhysics
from savi.utils import get_hcp_direction_family
from savi.burgers_magnitude import _family_from_indices

A, C = 3.2340552785223102, 5.16765012726139
H = ['<20-23>_%d' % k for k in range(1, 7)]       # azimuth 30, 90, ..., 330
CA = ['<c+a>_%d' % k for k in range(6)]            # azimuth 0, 60, ..., 300


class HalfStepAlgebra(unittest.TestCase):
    def setUp(self):
        self.t = hcp_table(A, C)

    def test_half_step_geometry(self):
        for k, name in enumerate(H):
            v = self.t.variants[name]
            self.assertAlmostEqual(np.linalg.norm(v[:2]), A / np.sqrt(3), places=9)
            self.assertAlmostEqual(v[2], C / 2, places=9)
            self.assertAlmostEqual(np.degrees(np.arctan2(v[1], v[0])) % 360, 30 + 60 * k, places=6)

    def test_adjacent_half_steps_add_to_c_plus_a_and_opposite_to_c(self):
        for k in range(6):
            h, hp = self.t.variants[H[k]], self.t.variants[H[(k - 1) % 6]]
            np.testing.assert_allclose(h + hp, self.t.parents[CA[k]], atol=1e-9)
            np.testing.assert_allclose(h + self.t.variants[H[(k + 3) % 6]], self.t.parents['<c>'], atol=1e-9)

    def test_parent_sets(self):
        for k in range(6):
            self.assertEqual(self.t.parent_set(H[k]), {CA[k], CA[(k + 1) % 6], '<c>'})
        for p in CA + ['<c>']:
            self.assertEqual(self.t.parent_set(p), {p})
        self.assertEqual(self.t.parent_set(None), frozenset())
        self.assertEqual(self.t.parent_set('<a>_1'), frozenset())

    def test_shared_parent(self):
        t = self.t
        self.assertEqual(t.shared_parent(H[0], H[5]), CA[0])      # adjacent -> their c+a
        self.assertEqual(t.shared_parent(H[0], H[1]), CA[1])
        self.assertEqual(t.shared_parent(H[0], H[3]), '<c>')      # opposite -> c
        self.assertEqual(t.shared_parent(H[0], H[2]), '<c>')      # same sublattice parity -> c
        self.assertEqual(t.shared_parent(H[0], CA[1]), CA[1])
        self.assertEqual(t.shared_parent(H[0], '<c>'), '<c>')
        self.assertIsNone(t.shared_parent(H[0], CA[3]))
        self.assertIsNone(t.shared_parent(CA[0], CA[1]))          # straight rows never mix
        self.assertIsNone(t.shared_parent(CA[0], '<c>'))

    def test_shared_parent_edges_measure_about_shared_parent(self):
        t = self.t
        h0, h5 = t.variants[H[0]], t.variants[H[5]]
        # A zigzag c+a_0 row: sites s, s+h5, s+h5+h0, ... alternate the two variants.
        sites = [np.zeros(3), h5, h5 + h0, 2 * h5 + h0]
        names = [H[0], H[5], H[0], H[5]]
        box = [0, 0, 0]
        ii, jj, rr = t.shared_parent_edges(names, sites, box, dist_thresh=1.0)
        self.assertEqual(set(rr), {CA[0]})
        self.assertEqual(len(ii), 4)                 # every h0-h5 pair on the row
        # About its own half-step axis the neighbour is ~1.9 A off: not parallel.
        u = h0 / np.linalg.norm(h0)
        self.assertGreater(np.linalg.norm(np.cross(sites[1] - sites[0], u)), 1.0)
        # A row displaced laterally by a basal a is not joined.
        far = [s + np.array([0, A * np.sqrt(3), 0]) if i % 2 else s for i, s in enumerate(sites)]
        ii, _, _ = t.shared_parent_edges(names, far, box, dist_thresh=1.0)
        self.assertEqual(len(ii), 0)
        # Identical readings are left to the strict test.
        ii, _, _ = t.shared_parent_edges([H[0]] * 4, sites, box, dist_thresh=5.0)
        self.assertEqual(len(ii), 0)


class ResultantRule(unittest.TestCase):
    def setUp(self):
        self.t = hcp_table(A, C)

    def test_adjacent_pair_gives_c_plus_a(self):
        r = self.t.resultant([H[0]] * 23 + [H[5]] * 40 + [CA[1]] * 9 + [CA[5]] * 8)
        self.assertEqual(r['label'], CA[0])
        self.assertEqual(r['indices'], (2, -1, -1, 3))
        self.assertEqual(r['burgers_type'], '1/3<11-23>')
        self.assertEqual(r['rule'], 'nearest_parent')
        self.assertLess(r['angle_deg'], 6)
        self.assertEqual(r['variant_counts'][H[5]], 40)

    def test_opposite_pair_and_threefold_mix_give_c(self):
        self.assertEqual(self.t.resultant([H[0], H[3]] * 10)['label'], '<c>')
        r = self.t.resultant([H[0], H[2], H[4]] * 7)
        self.assertEqual(r['label'], '<c>')
        self.assertEqual(r['burgers_family'], '<c>')
        self.assertLess(r['angle_deg'], 1e-6)

    def test_pure_variant_is_frank_partial(self):
        r = self.t.resultant([H[2]] * 40 + [H[1]] * 2)
        self.assertEqual(r['rule'], 'pure_variant')
        self.assertEqual(r['label'], H[2])
        self.assertEqual(r['burgers_type'], '1/6<20-23>')
        self.assertEqual(r['burgers_family'], '<c/2+p>')
        self.assertGreaterEqual(r['purity'], 0.85)

    def test_impure_majority_is_not_a_partial(self):
        r = self.t.resultant([H[0]] * 70 + [H[5]] * 30)
        self.assertEqual(r['rule'], 'nearest_parent')
        self.assertEqual(r['label'], CA[0])

    def test_straight_directions_resolve_to_themselves(self):
        for p in CA + ['<c>']:
            r = self.t.resultant([p] * 5)
            self.assertEqual(r['label'], p)
            self.assertEqual(r['indices'], TRANSLATION_4IDX[p])


class ParentComponents(unittest.TestCase):
    def setUp(self):
        self.t = hcp_table(A, C)

    def _resolve(self, names, sites, strict, thr=4.86):
        shared = self.t.shared_parent_edges(names, sites, [0, 0, 0], thr)
        return self.t.parent_components(names, strict, shared, min_size=4)

    def test_two_variant_sheet_is_one_c_plus_a_component(self):
        h0, h5 = self.t.variants[H[0]], self.t.variants[H[5]]
        sites, names = [], []
        for row in range(3):                          # three parallel zigzag rows
            off = np.array([0, A * np.sqrt(3) * row, 0])
            for step in range(4):
                sites.append(off + step * (h0 + h5)); names.append(H[0])
                sites.append(off + step * (h0 + h5) + h5); names.append(H[5])
        strict = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names)) if names[i] == names[j]]
        comps = self._resolve(names, sites, strict)
        self.assertEqual(len(comps), 1)
        self.assertEqual(len(comps[0]['members']), 24)
        self.assertEqual(comps[0]['resultant']['label'], CA[0])

    def test_bridging_primitive_of_another_parent_cannot_fuse(self):
        h0, h5 = self.t.variants[H[0]], self.t.variants[H[5]]
        sheet = [(np.zeros(3) + k * (h0 + h5), H[0]) for k in range(4)] + \
                [(k * (h0 + h5) + h5, H[5]) for k in range(4)]
        # a second, laterally displaced c+a_0 sheet, joined only through an h_1
        # primitive that shares c+a_1/c with h_0 but not c+a_0
        shift = np.array([0, 3 * A * np.sqrt(3), 0])
        other = [(p + shift, n) for p, n in sheet]
        bridge = [(shift / 2, H[1])]
        sites = [p for p, _ in sheet + bridge + other]
        names = [n for _, n in sheet + bridge + other]
        strict = []                                   # no identical-reading edges across sheets
        comps = self._resolve(names, sites, strict, thr=6.0)
        sizes = sorted(len(c['members']) for c in comps)
        self.assertEqual(sizes, [8, 8])
        self.assertTrue(all(c['resultant']['label'] == CA[0] for c in comps))
        self.assertTrue(all(8 not in c['members'] for c in comps))

    def test_straight_component_is_the_strict_component(self):
        names = [CA[2]] * 5
        sites = [k * self.t.parents[CA[2]] for k in range(5)]
        strict = [(k, k + 1) for k in range(4)]
        comps = self._resolve(names, sites, strict)
        self.assertEqual(len(comps), 1)
        self.assertEqual(sorted(comps[0]['members']), list(range(5)))
        self.assertEqual(sorted(map(tuple, comps[0]['edges'])), strict)


class TableWiring(unittest.TestCase):
    def test_half_steps_in_hcp_direction_set_and_families(self):
        cp = CrystalPhysics('hcp', {'a': A, 'c': C})
        for name, idx in HALF_STEP_4IDX.items():
            self.assertEqual(cp._std_dirs_4idx[name], idx)
            self.assertEqual(get_hcp_direction_family(idx), '<c/2+p>')
            self.assertEqual(_family_from_indices(idx), '<c/2+p>')
            m = cp.match_direction(vec4(idx, A, C) + np.array([0.05, -0.03, 0.02]))
            self.assertEqual(m['name'], name)
        self.assertEqual(get_hcp_direction_family((2, -1, -1, 3)), '<c+a>')
        self.assertEqual(get_hcp_direction_family((1, 0, -1, 2)), '<c+a>')
        self.assertEqual(get_hcp_direction_family((0, 0, 0, 1)), '<c>')

    def test_no_table_for_bcc(self):
        self.assertFalse(has_parent_table('bcc'))
        self.assertTrue(has_parent_table('fcc'))
        self.assertIsNone(parent_table(CrystalPhysics('bcc', 3.165)))
        self.assertIsNotNone(parent_table(CrystalPhysics('hcp', {'a': A, 'c': C})))
        self.assertTrue(parent_table(CrystalPhysics('hcp', {'a': A, 'c': C})).zigzag_rows)

    def test_bcc_direction_set_has_no_411(self):
        cp = CrystalPhysics('bcc', 3.165)
        self.assertFalse(any(k.startswith('<411>') for k in cp._std_dirs_3idx))
        m = cp.match_direction(np.array([4.0, 1.0, 1.0]), tolerance_deg=18)
        self.assertNotEqual(m['family'], '<411>')


A_CU = 3.61492506588808


class FccFrankTable(unittest.TestCase):
    """FCC: 1/6<411> Frank-loop dumbbells are variants of one 1/3<111> parent."""

    def setUp(self):
        self.cp = CrystalPhysics('fcc', A_CU)
        self.t = parent_table(self.cp)

    def test_table_shape(self):
        self.assertEqual(len(self.t.variants), 12)
        self.assertEqual(len(self.t.parents), 4)
        self.assertFalse(self.t.zigzag_rows)
        for v in FCC_DUMBBELL_411:
            self.assertEqual(len(self.t.parent_set(v)), 1)
        self.assertEqual(set(FCC_411_PARENT.values()), set(FCC_PARENT_111))

    def test_variant_geometry_and_sum(self):
        for p, idx in FCC_PARENT_111.items():
            vs = [v for v in FCC_DUMBBELL_411 if FCC_411_PARENT[v] == p]
            self.assertEqual(len(vs), 3)
            pu = np.asarray(idx, float) / np.sqrt(3)
            for v in vs:
                vec = self.t.variants[v]
                self.assertAlmostEqual(np.linalg.norm(vec), A_CU / np.sqrt(2), places=9)   # one nn bond
                ang = np.degrees(np.arccos(abs(vec @ pu) / np.linalg.norm(vec)))
                self.assertAlmostEqual(ang, 35.264, places=2)
                # 1/6<411> = 1/3<111> + an in-plane 1/6<112>
                inpl = vec - self.t.parents[p] * np.sign(vec @ pu)
                self.assertAlmostEqual(inpl @ pu, 0.0, places=9)
                self.assertAlmostEqual(np.linalg.norm(inpl), A_CU / np.sqrt(6), places=9)
            total = sum(self.t.variants[v] * np.sign(self.t.variants[v] @ pu) for v in vs)
            np.testing.assert_allclose(total, 3 * self.t.parents[p] * np.sign(self.t.parents[p] @ pu), atol=1e-9)

    def test_each_411_belongs_to_nearest_111_only(self):
        for v, p in FCC_411_PARENT.items():
            u = self.t.unit(v)
            angs = {q: np.degrees(np.arccos(abs(u @ self.t.unit(q)))) for q in FCC_PARENT_111}
            self.assertEqual(min(angs, key=angs.get), p)
            self.assertTrue(all(a > 55 for q, a in angs.items() if q != p))

    def test_snapping_fcc_only(self):
        for name, idx in FCC_DUMBBELL_411.items():
            self.assertEqual(self.cp._std_dirs_3idx[name], idx)
            m = self.cp.match_direction(np.asarray(idx, float) + np.array([0.08, -0.05, 0.03]), tolerance_deg=18)
            self.assertEqual(m['name'], name)
        # <110>, <100>, <112> dumbbells keep their reading
        for d, fam in (((1, 1, 0), '<110>'), ((1, 0, 0), '<100>'), ((1, 1, 2), '<112>')):
            self.assertEqual(self.cp.match_direction(np.asarray(d, float))['family'], fam)

    def test_411_snap_tolerance(self):
        from savi.parent_directions import FCC_411_SNAP_TOL_DEG
        v = np.array([4.0, 1.0, 1.0]) / np.sqrt(18)
        w = np.array([2.0, 2.0, -1.0]) / 3.0
        w = w - (w @ v) * v; w /= np.linalg.norm(w)
        for ang, expect in ((FCC_411_SNAP_TOL_DEG - 1, True), (FCC_411_SNAP_TOL_DEG + 3, False)):
            d = np.cos(np.radians(ang)) * v + np.sin(np.radians(ang)) * w
            m = self.cp.match_direction(d, tolerance_deg=18)
            self.assertEqual(m['family'] == '<411>', expect, (ang, m))

    def test_three_variant_disc_is_one_frank_component(self):
        # three domains of a {111} disc, each of one <411> variant (as measured
        # on F02_Frank_I_d5.0); identical readings joined by the strict test
        p = '<111>_1'
        vs = [v for v in FCC_DUMBBELL_411 if FCC_411_PARENT[v] == p]
        n = self.t.unit(p)
        e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        sites, names = [], []
        nn = A_CU / np.sqrt(2)
        for i in range(-4, 5):
            for j in range(-4, 5):
                x = nn * (i * e1 + j * (0.5 * e1 + np.sqrt(3) / 2 * e2))
                if np.linalg.norm(x) > 4.2 * nn:
                    continue
                az = np.degrees(np.arctan2(x @ e2, x @ e1)) % 360
                sites.append(x); names.append(vs[int(az // 120) % 3])
        thr = nn * 1.2
        strict = [(i, j) for i in range(len(names)) for j in range(i + 1, len(names))
                  if names[i] == names[j] and np.linalg.norm(np.cross(sites[i] - sites[j], self.t.unit(names[i]))) < thr]
        shared = self.t.shared_parent_edges(names, sites, [0, 0, 0], thr)
        comps = self.t.parent_components(names, strict, shared, min_size=4)
        self.assertEqual(len(comps), 1)
        self.assertEqual(len(comps[0]['members']), len(names))
        res = comps[0]['resultant']
        self.assertEqual(res['label'], p)
        self.assertEqual(res['rule'], 'nearest_parent')
        self.assertEqual(res['burgers_type'], '1/3<111>')
        self.assertEqual(res['indices'], (1, 1, 1))

    def test_variants_of_different_parents_never_join(self):
        a = next(v for v in FCC_DUMBBELL_411 if FCC_411_PARENT[v] == '<111>_1')
        b = next(v for v in FCC_DUMBBELL_411 if FCC_411_PARENT[v] == '<111>_2')
        self.assertIsNone(self.t.shared_parent(a, b))
        i, j, r = self.t.shared_parent_edges([a, b], [np.zeros(3), np.array([0.1, 0, 0])], [0, 0, 0], 3.0)
        self.assertEqual(i, [])

    def _disc(self, pick):
        """Sites of a {111} disc around <111>_1, reading pick(azimuth)."""
        p = '<111>_1'
        n = self.t.unit(p)
        e1 = np.cross(n, [1, 0, 0]); e1 /= np.linalg.norm(e1); e2 = np.cross(n, e1)
        nn = A_CU / np.sqrt(2)
        sites, names = [], []
        for i in range(-4, 5):
            for j in range(-4, 5):
                x = nn * (i * e1 + j * (0.5 * e1 + np.sqrt(3) / 2 * e2))
                if np.linalg.norm(x) <= 4.2 * nn:
                    sites.append(x); names.append(pick(np.degrees(np.arctan2(x @ e2, x @ e1)) % 360))
        return names, np.array(sites), nn * self.t.shared_edge_scale

    def test_single_variant_is_not_promoted(self):
        # one <411> variant alone is no Frank evidence: not promoted, so the
        # caller restores the line's legacy reading
        names, sites, thr = self._disc(lambda az: '<411>_1')
        promoted, recs = self.t.promote_variants(names, sites, [0, 0, 0], thr)
        self.assertEqual(promoted, set())
        self.assertEqual(len(recs), 1)
        self.assertFalse(recs[0]['promoted'])
        self.assertAlmostEqual(recs[0]['angle_deg'], 35.26, places=1)

    def test_three_variant_disc_is_promoted(self):
        vs = ['<411>_1', '<411>_2', '<411>_3']
        names, sites, thr = self._disc(lambda az: vs[int(az // 120) % 3])
        promoted, recs = self.t.promote_variants(names, sites, [0, 0, 0], thr)
        self.assertEqual(promoted, set(range(len(names))))
        self.assertTrue(recs[0]['promoted'])
        self.assertEqual(recs[0]['n_variants'], 3)

    def test_two_variant_limits(self):
        from savi.parent_directions import FCC_PROMOTE_MAX_ANGLE_DEG
        p = '<111>_1'
        vs = [v for v in FCC_DUMBBELL_411 if FCC_411_PARENT[v] == p]
        two = self.t.resultant([vs[0], vs[1]] * 3)            # 19.47 deg: promoted
        self.assertAlmostEqual(two['angle_deg'], 19.47, places=1)
        self.assertLess(two['angle_deg'], FCC_PROMOTE_MAX_ANGLE_DEG)
        skew = self.t.resultant([vs[0]] * 6 + [vs[1]] * 2)    # 25.1 deg: not promoted
        self.assertGreater(skew['angle_deg'], FCC_PROMOTE_MAX_ANGLE_DEG)

    def test_legacy_reading_attached_to_411_lines(self):
        from savi.lines_misc import forceAlign, set_crystal_physics
        from savi.geo import Line, Point
        set_crystal_physics({'structure': 'fcc', 'lat_param': A_CU})
        cas = {'structure': 'fcc', 'lat_param': A_CU}
        fa = forceAlign(Line(Point(np.zeros(3)), Point(np.array([4.0, 1.0, 1.1]))), cas)
        self.assertTrue(str(fa.get('matched_direction')).startswith('<411>'))
        self.assertIn('legacy', fa)
        self.assertFalse(str(fa['legacy'].get('matched_direction')).startswith('<411>'))

    def test_family_map_for_cubic_parent(self):
        from savi.samuh import apply_parent_resultant
        res = {}
        apply_parent_resultant(res, self.t.resultant(['<411>_1', '<411>_2', '<411>_3']))
        self.assertEqual(res['family_code'], 3)            # FAMILY_MAP_CUBIC['111']
        self.assertEqual(res['burgers_family'], '111')
        self.assertEqual(res['orient_full'], (1, 1, 1))


if __name__ == '__main__':
    unittest.main()
