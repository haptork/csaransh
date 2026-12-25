"""Composite objects (relaxed transformed HCP loops): reading rule, conservative filter, rim, gating."""
import unittest
import numpy as np

from savi.parent_directions import hcp_table
from savi import composite_caps as CC
from savi.interface import _composites_for_cluster, analyze_loop_lengths

A, C = 3.2340552785223102, 5.16765012726139
H = [np.r_[A / np.sqrt(3) * np.cos(np.radians(30 + 60 * k)), A / np.sqrt(3) * np.sin(np.radians(30 + 60 * k)), C / 2]
     for k in range(6)]


def disc(r_cells=3):
    """Triangular-lattice points of a hexagonal disc (one basal layer)."""
    out = []
    for i in range(-r_cells, r_cells + 1):
        for j in range(-r_cells, r_cells + 1):
            if abs(i) <= r_cells and abs(j) <= r_cells and abs(i + j) <= r_cells:
                out.append((i * A + j * A / 2, j * A * np.sqrt(3) / 2))
    return np.array(out)


def obj(groups):
    """groups: list of (xy array, z, axis). One interstitial per site."""
    S, AX = [], []
    for xy, z, ax in groups:
        for p in xy:
            S.append([p[0], p[1], z])
            AX.append(ax)
    n = len(S)
    return dict(sites=np.array(S, float), axes=np.array(AX, float), n_int=np.ones(n, int),
                vac=np.zeros(n, bool))


def classes(J):
    out = {}
    for ce in J['cells'].values():
        k = CC.cell_class(ce['key'])
        out[k] = out.get(k, 0) + 1
    return out


class ReadingRule(unittest.TestCase):
    def test_two_caps_of_one_c_plus_a_row_set_give_c_plus_a(self):
        F = disc(3)
        T = H[0] + H[5]                       # c + a_0
        zt, zb = 10 * C / 2, 1 * C / 2
        z0 = 0.5 * (zt + zb)
        top = F + T[:2] * (zt - z0) / T[2]
        bot = F + T[:2] * (zb - z0) / T[2]
        J = CC.jump_cells(obj([(top, zt, H[0]), (bot, zb, H[5])]), A, C)
        self.assertEqual(classes(J), {'c+a': len(F)})

    def test_same_variant_over_same_variant_is_one_row_translation(self):
        # each cap alternates h0 / h5 by layer (the CG50 structure): stacking bond vectors would
        # give h0 + h0 = c + 2p; the cell rule gives c + a_0 because each defect carries T/2
        F = disc(3)
        T = H[0] + H[5]
        layers = [(12, H[0]), (11, H[5]), (2, H[0]), (1, H[5])]
        z0 = np.median([z for z, _ in layers]) * C / 2
        half = F[:, 0] >= 0
        groups = []
        for (L_, ax), part in zip(layers, (half, ~half, ~half, half)):
            z = L_ * C / 2
            groups.append((F[part] + T[:2] * (z - z0) / T[2], z, ax))
        J = CC.jump_cells(obj(groups), A, C)
        self.assertEqual(set(classes(J)), {'c+a'})

    def test_single_variant_sheet_is_half_type(self):
        J = CC.jump_cells(obj([(disc(3), 5 * C / 2, H[2])]), A, C)
        self.assertEqual(classes(J), {'half': len(disc(3))})
        self.assertTrue(all(ce['reading'] == 'h2' for ce in J['cells'].values()))

    def test_straight_c_dumbbells_in_two_layers_give_c(self):
        F = disc(2)
        J = CC.jump_cells(obj([(F, 4 * C / 2, [0, 0, 1.0]), (F, 6 * C / 2, [0, 0, 1.0])]), A, C)
        self.assertEqual(classes(J), {'c': len(F)})

    def test_a_and_unreadable_dumbbells_are_counted_not_in_content(self):
        F = disc(2)
        o = obj([(F, 5 * C / 2, H[1]), (F[:4] + [0.3, 0.2], 7 * C / 2, [1.0, 0, 0]),
                 (F[:3] + [0.1, 0.4], 9 * C / 2, [1.0, 1.0, 1.0])])
        J = CC.jump_cells(o, A, C)
        self.assertEqual(J['counts']['a_dumbbells'], 4)
        self.assertEqual(J['counts']['unreadable'], 3)
        self.assertEqual(J['counts']['in_content'], len(F))


class ConservativeFilter(unittest.TestCase):
    def test_small_and_unquantised_patches_are_unresolved_not_repainted(self):
        F = disc(3)
        small = disc(3)[:3] + [8 * A, 0]          # a 3-cell single-variant patch next to the sheet
        J = CC.jump_cells(obj([(F, 5 * C / 2, H[2]), (small, 5 * C / 2, H[4])]), A, C)
        before = {k: ce['key'] for k, ce in J['cells'].items()}
        lab = CC.cell_labels(J['cells'], J['L'], min_cells=6)
        self.assertEqual({k: ce['key'] for k, ce in J['cells'].items()}, before)    # content untouched
        self.assertEqual(sum(1 for v in lab.values() if v == 'unresolved'), 3)
        self.assertEqual(sum(1 for v in lab.values() if v == 'half'), len(F))
        nz = sum(ce['key'][0] for ce in J['cells'].values())
        self.assertEqual(nz, len(F) + 3)                                             # all content kept

    def test_min_cells_is_a_parameter(self):
        J = CC.jump_cells(obj([(disc(1), 5 * C / 2, H[2])]), A, C)                   # 7 cells
        self.assertEqual(set(CC.cell_labels(J['cells'], J['L'], min_cells=6).values()), {'half'})
        self.assertEqual(set(CC.cell_labels(J['cells'], J['L'], min_cells=8).values()), {'unresolved'})


def cascade_with(groups, cid='1'):
    """A minimal cascade: AnuVikar-style site + two-atom groups for every interstitial."""
    coords, ends, rows = [], [], []
    for xy, z, ax in groups:
        u = np.asarray(ax, float) / np.linalg.norm(ax) * 1.2
        for p in xy:
            s = [p[0], p[1], z]
            rows.append(len(coords))
            coords.append(s + [0])
            coords.append(list(np.add(s, -u)) + [1])
            coords.append(list(np.add(s, u)) + [1])
            ends.append(len(coords))
    return dict(coords=coords, co_defects=ends, clusters={cid: list(range(len(coords)))}, box=[200.0, 200.0, 200.0],
                structure='hcp'), rows


class Gating(unittest.TestCase):
    def setUp(self):
        self.table = hcp_table(A, C)
        F = disc(3)
        T = H[0] + H[5]
        zt, zb = 10 * C / 2, 1 * C / 2
        z0 = 0.5 * (zt + zb)
        self.cascade, rows = cascade_with([(F + T[:2] * (zt - z0) / T[2], zt, H[0]),
                                           (F + T[:2] * (zb - z0) / T[2], zb, H[5])])
        self.rows = [r for r in range(len(self.cascade['coords']))]

    def loop(self, kind, label, loop_type='interstitial', size=74):
        return dict(burgers_reading=dict(kind=kind), burgers_type=label, loop_type=loop_type,
                    component_size=size, coord_indices=self.rows, points=np.zeros((4, 3)), length=10.0,
                    loop_index=0)

    def test_standard_and_vacancy_loops_untouched(self):
        for lp in (self.loop('standard', '1/3<11-23>'), self.loop('transformed', '||#', loop_type='vacancy'),
                   self.loop('undetermined', 'undetermined')):
            keep = {k: (v.copy() if hasattr(v, 'copy') else v) for k, v in lp.items()}
            _composites_for_cluster('1', self.cascade, {'1': [lp]}, self.table)
            self.assertEqual(set(lp), set(keep))
            self.assertEqual(lp['burgers_type'], keep['burgers_type'])

    def test_transformed_loop_becomes_composite_with_basal_outline(self):
        lp = self.loop('transformed', CC.TRANSFORMED_LABEL)
        _composites_for_cluster('1', self.cascade, {'1': [lp]}, self.table)
        rec = lp['composite']
        self.assertEqual(lp['burgers_type'], '||#')
        self.assertEqual(lp['burgers_name'], 'composite segment / loop')
        self.assertEqual(rec['class_shares'], {'c+a': 1.0})
        self.assertEqual(len(rec['segments']), 1)
        self.assertTrue(rec['segments'][0]['closed'])
        self.assertTrue(rec['segments'][0]['name'].startswith('<c+a>'))
        self.assertTrue(np.allclose(np.asarray(lp['points'])[:, 2], rec['z0']))       # drawn on the basal plane
        self.assertIn('not a decomposition', rec['statement'])
        self.assertEqual(rec['content']['N'], 74)

    def test_small_a_loop_inside_is_a_child_and_not_counted(self):
        lp = self.loop('transformed', CC.TRANSFORMED_LABEL)
        a_rows = self.rows[:9]                       # three groups inside the footprint
        child = dict(burgers_type='1/3<11-20>', loop_type='interstitial', component_size=3, coord_indices=a_rows,
                     points=np.zeros((3, 3)), length=5.0, loop_index=1)
        big_a = dict(child, component_size=40, loop_index=2)
        loops = {'1': [lp, child, big_a]}
        _composites_for_cluster('1', self.cascade, loops, self.table)
        self.assertIn('composite_child', child)
        self.assertNotIn('composite_child', big_a)
        self.assertEqual(len(lp['composite']['children']), 1)
        st = analyze_loop_lengths(dict(loops=loops))
        self.assertEqual(st['total_loops'], 2)
        self.assertEqual(st['composite_children'], 1)

    def test_outline_is_closed_and_is_the_one_length_source(self):
        lp = self.loop('transformed', CC.TRANSFORMED_LABEL)
        _composites_for_cluster('1', self.cascade, {'1': [lp]}, self.table)
        rec = lp['composite']
        P = np.asarray(lp['points'])
        self.assertTrue(np.allclose(P[0], P[-1]))                                   # closed like every loop
        self.assertAlmostEqual(lp['length'], rec['rim_length'], places=9)
        self.assertAlmostEqual(sum(s['length'] for s in rec['segments']), rec['rim_length'], places=6)
        per = float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1)))
        self.assertAlmostEqual(per, lp['length'], places=6)                          # same formula as loops
        self.assertIn('nz_hist', rec['unresolved'])
        self.assertIn('defects', rec['unresolved'])

    def test_object_longer_than_half_the_box_is_unwrapped(self):
        F = disc(3)
        T = H[0] + H[5]
        zt, zb = 10 * C / 2, 1 * C / 2
        z0 = 0.5 * (zt + zb)
        cas, _ = cascade_with([(F + T[:2] * (zt - z0) / T[2], zt, H[0]), (F + T[:2] * (zb - z0) / T[2], zb, H[5])])
        cas['box'] = [30.0, 200.0, 200.0]           # object ~ 22 A wide in x: more than half of 30 A
        lp = dict(self.loop('transformed', CC.TRANSFORMED_LABEL), coord_indices=list(range(len(cas['coords']))))
        _composites_for_cluster('1', cas, {'1': [lp]}, self.table)
        self.assertEqual(lp['composite']['class_shares'], {'c+a': 1.0})

    def test_json_export_children_are_loops_with_parent_reference(self):
        from savi.cascade_to_json import extract_loops
        lp = self.loop('transformed', CC.TRANSFORMED_LABEL)
        child = dict(burgers_type='1/3<11-20>', loop_type='interstitial', component_size=3,
                     coord_indices=self.rows[:9], points=np.zeros((3, 3)), length=5.0, loop_index=1)
        loops = {'1': [lp, child]}
        _composites_for_cluster('1', self.cascade, loops, self.table)
        out = extract_loops(dict(loops=loops, structure='hcp'))
        self.assertEqual(len(out), 2)                                   # child stays an ordinary loop
        comp = next(l for l in out if 'composite' in l)
        ch = next(l for l in out if l.get('isChild'))
        self.assertEqual(ch['parentComposite'], comp['compositeId'])
        self.assertEqual(comp['composite']['children'], ['1:1'])
        self.assertEqual(comp['burgersType'], '||#')
        self.assertNotIn('childLoops', comp['composite'])               # one source of truth

    def test_pyramidal_fitted_cap_pair_keeps_its_reading_on_its_own_plane(self):
        lp = dict(self.loop('transformed', CC.TRANSFORMED_LABEL), habit_plane=dict(indices=(1, 0, -1, 1),
                                                                                   family='{10-11}'))
        _composites_for_cluster('1', self.cascade, {'1': [lp]}, self.table)
        rec = lp['composite']
        self.assertEqual(rec['drawn_on'], 'own plane')
        self.assertEqual(rec['plane']['indices'], [1, 0, -1, 1])
        self.assertEqual(rec['plane']['family'], '{10-11}')
        n = np.asarray(rec['plane']['normal'])
        P = np.asarray(lp['points'])
        self.assertLess(np.max(np.abs((P - rec["plane"]["origin"]) @ n)), 1e-3)       # on the fitted plane (origin stored to 1e-4)
        self.assertTrue(np.allclose(P[0], P[-1]))
        self.assertEqual(rec['class_shares'], {'c+a': 1.0})                         # basal cell reading kept
        self.assertTrue(all(s['cls'] == 'c+a' for s in rec['segments']))
        self.assertAlmostEqual(sum(s['length'] for s in rec['segments']), lp['length'], places=6)
        self.assertAlmostEqual(rec['plane']['from_c_deg'], 61.6, delta=0.5)

    def test_basal_selection_projects_transformed_loop_to_footprint(self):
        lp = dict(self.loop('transformed', CC.TRANSFORMED_LABEL),
                  habit_plane=dict(indices=(1, 0, -1, 1), family='{10-11}'))
        _composites_for_cluster('1', self.cascade, {'1': [lp]}, self.table, composite_plane='basal')
        rec = lp['composite']
        self.assertEqual(rec['plane']['indices'], [0, 0, 0, 1])
        self.assertEqual(rec['plane']['family'], '{0001}')
        self.assertTrue(np.allclose(np.asarray(lp['points'])[:, 2], rec['z0']))
        self.assertEqual(rec['pre_composite']['habit_plane']['family'], '{10-11}')
        self.assertEqual(lp['habit_plane']['type'], 'composite_basal_footprint')

    def test_degenerate_basal_outline_returns_no_footprint(self):
        outline, area, _ = CC.composite_outline(np.array([[0, 0], [1, 0], [2, 0], [3, 0]]), 0.001, -0.2)
        self.assertIsNone(outline)
        self.assertEqual(area, 0.0)

    def test_prism_fitted_object_is_drawn_on_its_own_plane(self):
        n = CC._hcp_plane_normal((1, 0, -1, 0), A, C)
        e1, e2 = CC._basis(n)
        pts = [e1 * i * A + e2 * j * C / 2 for i in range(-4, 5) for j in range(-5, 6)]
        cas, _ = cascade_with([(np.array([p[:2]]), p[2] + 50.0, H[1]) for p in pts])
        lp = dict(self.loop('transformed', CC.TRANSFORMED_LABEL), coord_indices=list(range(len(cas['coords']))),
                  habit_plane=dict(indices=(1, 0, -1, 0)))
        _composites_for_cluster('1', cas, {'1': [lp]}, self.table)
        rec = lp['composite']
        self.assertEqual(rec['drawn_on'], 'own plane')
        self.assertEqual(rec['plane']['indices'], [1, 0, -1, 0])
        P = np.asarray(lp['points'])
        self.assertTrue(np.allclose(P[0], P[-1]))
        self.assertLess(np.max(np.abs((P - rec['plane']['origin']) @ n)), 1e-6)    # on the plane
        self.assertEqual([s['cls'] for s in rec['segments']], ['unresolved'])
        self.assertIsNone(rec['class_shares'])                                     # no basal cell reading
        self.assertEqual(lp['habit_plane']['type'], 'composite_own_plane')
        self.assertIn('thinnest_from_c_deg', rec['plane_diagnostics'])
        lp_basal = dict(self.loop('transformed', CC.TRANSFORMED_LABEL),
                        habit_plane=dict(indices=(1, 0, -1, 0)))
        _composites_for_cluster('1', self.cascade, {'1': [lp_basal]}, self.table, composite_plane='basal')
        basal_rec = lp_basal['composite']
        self.assertIsNone(basal_rec['class_shares'])
        self.assertEqual([s['cls'] for s in basal_rec['segments']], ['unresolved'])

    def test_no_child_key_in_stats_without_children(self):
        st = analyze_loop_lengths(dict(loops={'1': [dict(length=3.0)]}))
        self.assertNotIn('composite_children', st)


if __name__ == '__main__':
    unittest.main()


def vacancy_cascade(registry=True, n_vac=20, n_pairs=60, cid='1'):
    """Vacancies + displaced pairs in a compact block; registry pairs: in-plane a/sqrt3, family by layer parity."""
    rng = np.random.default_rng(3)
    coords, ends = [], []
    p = A / np.sqrt(3)
    for i in range(n_vac):
        coords.append([50 + (i % 5) * A, 50 + (i // 5) * A, 50.0, 0])
        ends.append(len(coords))
    for j in range(n_pairs):
        lay = j % 6
        s = [50 + (j % 7) * A, 50 + (j // 7 % 5) * A, 50.0 + lay * C / 2]
        if registry:
            az = np.radians(30 + 120 * (j % 3) + 60 * (lay % 2))
            d = [p * np.cos(az), p * np.sin(az), 0.0]
        else:
            d = list(rng.normal(0, 1.0, 3))
        coords.append(s + [0])
        coords.append(list(np.add(s, d)) + [1])
        ends.append(len(coords))
    return dict(coords=coords, co_defects=ends, clusters={cid: list(range(len(coords)))}, box=[200.0, 200.0, 200.0],
                structure='hcp', lat_param=A, lat_c=C)


class VacancyComposites(unittest.TestCase):
    def test_registry_region_gives_one_vacancy_composite(self):
        from savi.interface import _vacancy_composites
        cas = vacancy_cascade()
        loops = {}
        _vacancy_composites(cas, loops)
        lps = loops.get('1', [])
        self.assertEqual(len(lps), 1)
        lp = lps[0]
        self.assertEqual(lp['loop_type'], 'vacancy')
        self.assertEqual(lp['burgers_type'], '||#')
        rec = lp['composite']
        self.assertEqual(rec['content']['net_vacancies'], 20)
        self.assertEqual(rec['registry']['registry_share'], 1.0)
        self.assertEqual(rec['registry']['parity_coherence'], 1.0)
        self.assertIn('No single Burgers vector', rec['statement'])
        P = np.asarray(lp['points'])
        self.assertTrue(np.allclose(P[0], P[-1]))

    def test_basal_selection_projects_vacancy_region(self):
        from savi.interface import _vacancy_composites
        loops = {}
        _vacancy_composites(vacancy_cascade(), loops, composite_plane='basal')
        lp = loops['1'][0]
        rec = lp['composite']
        self.assertEqual(rec['plane']['indices'], [0, 0, 0, 1])
        self.assertEqual(rec['plane']['family'], '{0001}')
        self.assertIn('indices', rec['fitted_plane'])
        self.assertTrue(np.allclose(np.asarray(lp['points'])[:, 2], rec['plane']['origin'][2]))
        self.assertEqual(lp['habit_plane']['type'], 'composite_basal_footprint')
        self.assertGreater(rec['content']['layers_removed'], 0)

    def test_no_composite_without_registry_pairs_or_with_a_real_loop(self):
        from savi.interface import _vacancy_composites
        loops = {}
        _vacancy_composites(vacancy_cascade(registry=False), loops)
        self.assertEqual(loops, {})
        cas = vacancy_cascade()
        loops = {'1': [dict(component_size=200, loop_type='vacancy', burgers_type='<0001>')]}
        _vacancy_composites(cas, loops)
        self.assertEqual(len(loops['1']), 1)                       # a clean loop stays as it is

    def test_not_vacancy_dominated_gives_nothing(self):
        from savi.interface import _vacancy_composites
        loops = {}
        _vacancy_composites(vacancy_cascade(n_vac=2), loops)       # net vacancies below the loop minimum
        self.assertEqual(loops, {})


class VacancyNextToInterstitialLoop(unittest.TestCase):
    def test_registry_region_linked_to_an_interstitial_loop_is_not_a_vacancy_composite(self):
        from savi.interface import _vacancy_composites
        cas = vacancy_cascade()
        site_row = len(cas['coords']) - 2                    # a registry-pair site of the region
        loops = {'9': [dict(loop_type='interstitial', component_size=50, coord_indices=[site_row])]}
        _vacancy_composites(cas, loops)
        self.assertNotIn('1', loops)
