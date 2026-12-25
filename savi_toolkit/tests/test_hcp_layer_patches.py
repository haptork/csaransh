"""One basal layer or two (hcp_layer_patches): bond levels of half-step readings in basal columns.

A reading sits on a bond between two basal layers. One extra layer: two bond levels c/2 apart. Two extra
layers: three bond levels spanning c."""
import collections
import copy
import math
import unittest
from types import SimpleNamespace

import numpy as np

from savi import hcp_layer_patches as hlp
from savi.parent_directions import HALF_STEP_BURGERS_TYPE, hcp_table

A, C = 3.2340552785223102, 5.16765012726139
TABLE = hcp_table(A, C)
BOX = [200.0, 200.0, 200.0]
H = C / 2          # one bond level to the next


def _sites(xy_list, z):
    return [[x, y, z] for x, y in xy_list]


def _disc(cx, cy, r_cells):
    out = []
    for i in range(-r_cells, r_cells + 1):
        for j in range(-r_cells, r_cells + 1):
            if abs(i + j) <= r_cells:
                out.append((cx + i * A + j * A / 2, cy + j * A * math.sqrt(3) / 2))
    return out


def cascade(sheets, loop_type='interstitial', burgers_type='1/3<11-23>', label='<c+a>_0', offset=(0.0, 0.0, 0.0),
            outline=None):
    """sheets: list of (variant name, list of (x, y), z). One two-site line per reading, along its half-step.
    One contour over all lines (coord_indices = every site). outline: (x0, y0, x1, y1, z), the contour drawn as
    that rectangle (closed, wrapped into the box like a saved contour); default: three of the sites."""
    coords, lines, local = [], [], []
    off = np.asarray(offset, float)
    for name, xy, z in sheets:
        h = TABLE.variants[name] if name in TABLE.variants else TABLE.parents[name]
        t = h / np.linalg.norm(h)
        for x, y in xy:
            p0 = (np.array([x, y, z]) + off) % BOX
            p1 = (p0 + 0.5 * h) % BOX
            i0 = len(coords)
            coords += [[*p0, 1, 1], [*p1, 1, 1]]
            local += [i0, i0 + 1]
            li = [len(local) - 2, len(local) - 1]
            eq = SimpleNamespace(r=p0, t=t)
            lines.append(dict(points=li, forceAlign=dict(eq=eq, err=(True,), matched_direction=name), defectCount=1, eq=eq))
    points = coords[:3]
    if outline is not None:
        x0, y0, x1, y1, z = outline
        R = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [x0, y0, z]], float)
        R = np.vstack([np.linspace(R[i], R[i + 1], 9)[:-1] for i in range(4)] + [R[:1]])
        points = ((R + off) % BOX).tolist()
    loop = dict(loop_index=0, coord_indices=list(range(len(coords))), burgers_type=burgers_type, loop_type=loop_type,
                parent_resultant=dict(label=label, rule='nearest_parent'), length=99.0, points=points)
    casc = dict(structure='hcp', box=BOX, coords=coords, clusters={'7': local}, lines={'7': dict(lines=lines)},
                loops={'7': [loop]}, lat_param=A, lat_c=C)
    return casc, loop


def fake_builder(calls):
    def build(cid, lines, name, loop_type):
        calls.append((cid, name, len(lines), loop_type))
        return dict(points=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], length=10.0 * len(lines), burgers_type='orientation-only',
                    coord_indices=[])
    return build


class ColumnStack(unittest.TestCase):
    def _decide(self, c, loop, loop_type='interstitial'):
        r = hlp.cluster_readings(c, '7', TABLE)
        return hlp.decide(hlp.contour_readings(loop, r), r, TABLE, np.array(BOX), loop_type)

    def test_c_axis_from_the_table(self):
        self.assertAlmostEqual(hlp.c_axis(TABLE), C, places=9)

    def test_one_layer_patches_side_by_side(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 100.0 + H)])
        d = self._decide(c, loop)
        self.assertEqual(d['verdict'], 'one_layer')
        self.assertLessEqual(d['stack'], hlp.STACK_ONE)
        self.assertEqual(sorted(d['patches']), ['<20-23>_1', '<20-23>_6'])

    def test_both_bonds_of_one_layer_are_one_layer(self):
        """A relaxed one-layer loop reads its half-step on the bond below AND above the extra layer: two levels
        c/2 apart over the same area. That is one layer, and one patch."""
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.3, 100.2, 2), 100.0 + H)])
        d = self._decide(c, loop)
        self.assertEqual(d['verdict'], 'one_layer')
        self.assertEqual(d['stack'], 0.0)
        self.assertGreaterEqual(d['stack_half'], 0.9)
        self.assertEqual(d['patches'], ['<20-23>_1'])

    def test_three_bond_levels_are_two_layers(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.5, 100.3, 2), 100.0 + H),
                           ('<20-23>_6', _disc(100.2, 100.1, 2), 100.0 + 2 * H)])
        d = self._decide(c, loop)
        self.assertEqual(d['verdict'], 'two_layer')
        self.assertGreaterEqual(d['stack'], hlp.STACK_TWO)

    def test_partner_in_another_contour_counts(self):
        """The third bond level that the contour partition put into another contour still makes it two-layer."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_6', _disc(100.4, 100.2, 2), 100.0 + 2 * H)])
        n = len(_disc(100, 100, 2))
        loop['coord_indices'] = list(range(2 * n))           # the contour holds only the lower sheet
        self.assertEqual(self._decide(c, loop)['verdict'], 'two_layer')

    def test_far_partner_does_not_count(self):
        """Another sheet two or more layers further up the same column is another loop, not the second layer."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.4, 100.2, 2), 100.0 + 6 * H)])
        n = len(_disc(100, 100, 2))
        loop['coord_indices'] = list(range(2 * n))
        d = self._decide(c, loop)
        self.assertEqual(d['stack'], 0.0)
        self.assertEqual(d['stack_any'], 1.0)
        self.assertEqual(d['verdict'], 'one_layer')

    def test_periodic_boundary(self):
        """The same two-layer object across the periodic boundary reads the same."""
        sheets = [('<20-23>_6', _disc(0.5, 100, 2), 100.0), ('<20-23>_1', _disc(1.0, 100.3, 2), 100.0 + H),
                  ('<20-23>_6', _disc(0.7, 100.1, 2), 100.0 + 2 * H)]
        c, loop = cascade(sheets)
        self.assertEqual(self._decide(c, loop)['verdict'], 'two_layer')
        c, loop = cascade([('<20-23>_6', _disc(0.5, 100, 2), 199.0), ('<20-23>_6', _disc(0.7, 100.1, 2), 199.0 + H)])
        self.assertEqual(self._decide(c, loop)['patches'], ['<20-23>_6'])     # both bonds join across z = 0

    def test_vacancy_contour_is_not_tested(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 3), 100.0)], loop_type='vacancy')
        self.assertEqual(self._decide(c, loop, 'vacancy')['verdict'], 'not_tested_vacancy')

    def _three_levels(self, atoms, label='<c+a>_0'):
        """Readings on three bond levels in the same columns (an inclined one-layer staircase reads so, and a
        two-layer loop does), on a contour of 20 A x 20 A in the basal plane that holds ``atoms`` interstitials."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.5, 100.3, 2), 100.0 + H),
                           ('<20-23>_6', _disc(100.2, 100.1, 2), 100.0 + 2 * H)], label=label,
                          outline=(90.0, 90.0, 110.0, 110.0, 100.0 + H))
        loop['n_sia'] = atoms
        r = hlp.cluster_readings(c, '7', TABLE)
        budget = hlp.atom_budget(loop, TABLE, np.array(BOX))
        return hlp.decide(hlp.contour_readings(loop, r), r, TABLE, np.array(BOX), 'interstitial', budget), budget

    def test_atom_budget_counts_the_atoms_of_one_and_of_two_layers(self):
        omega = math.sqrt(3) * A * A * C / 4
        _, budget = self._three_levels(85)
        self.assertAlmostEqual(budget['two_layers'], 400.0 * C / omega, delta=0.1)        # b = c + a on a basal contour
        self.assertAlmostEqual(budget['one_layer'], 400.0 * C / 2 / omega, delta=0.1)
        self.assertEqual(budget['atoms'], 85)

    def test_a_contour_that_holds_the_atoms_of_two_layers_stays_two_layer(self):
        d, _ = self._three_levels(85)
        self.assertEqual((d['verdict'], d['rule']), ('two_layer', 'c_partner'))

    def test_a_contour_that_holds_the_atoms_of_one_layer_is_one_layer(self):
        """An inclined one-layer loop passes the column test; its atoms are those of one layer."""
        d, _ = self._three_levels(40)
        self.assertGreaterEqual(d['stack'], hlp.STACK_TWO)
        self.assertEqual((d['verdict'], d['rule']), ('one_layer', 'atom_budget'))

    def test_the_budget_on_a_steep_contour(self):
        """Counts within a quarter of each other cannot choose: only under half the two-layer count rules the
        reading out. Counts well apart choose by the nearer one, also where the one-layer count is the larger
        (a contour in a plane that holds its c+a vector has a two-layer count of zero)."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.5, 100.3, 2), 100.0 + H),
                           ('<20-23>_6', _disc(100.2, 100.1, 2), 100.0 + 2 * H)],
                          outline=(90.0, 90.0, 110.0, 110.0, 100.0 + H))
        r = hlp.cluster_readings(c, '7', TABLE)
        m = hlp.contour_readings(loop, r)
        for atoms, two, one, verdict in ((50, 60.0, 66.0, 'two_layer'), (29, 60.0, 66.0, 'one_layer'),
                                         (61, 60.0, 90.0, 'two_layer'), (80, 60.0, 90.0, 'one_layer'),
                                         (51, 0.0, 45.0, 'one_layer'), (55, 60.0, 30.0, 'two_layer'),
                                         (44, 60.0, 30.0, 'one_layer')):
            d = hlp.decide(m, r, TABLE, np.array(BOX), 'interstitial', dict(atoms=atoms, two_layers=two, one_layer=one))
            self.assertEqual(d['verdict'], verdict, (atoms, two, one))

    def test_fragmented_patches_name_the_half_step_when_the_atoms_rule_out_two_layers(self):
        """One patch of three readings among scattered single readings: under half of the readings are in patches.
        Without a budget the contour keeps its label; with too few atoms for that label it takes the patch's."""
        far = [(100 + 20 * i, 140.0) for i in range(5)]
        sheets = [('<20-23>_1', _disc(100, 100, 0) + [(100 + A, 100.0), (100 + A / 2, 100 + A * math.sqrt(3) / 2)], 100.0),
                  ('<20-23>_1', far, 100.0)]
        c, loop = cascade(sheets, outline=(90.0, 90.0, 110.0, 110.0, 100.0))
        r = hlp.cluster_readings(c, '7', TABLE)
        m = hlp.contour_readings(loop, r)
        self.assertEqual(hlp.decide(m, r, TABLE, np.array(BOX))['verdict'], 'one_layer_fragmented')
        d = hlp.decide(m, r, TABLE, np.array(BOX), 'interstitial', dict(atoms=20, two_layers=88.0, one_layer=44.0))
        self.assertEqual((d['verdict'], d['rule'], d['patches']), ('one_layer', 'atom_budget', ['<20-23>_1']))
        d = hlp.decide(m, r, TABLE, np.array(BOX), 'interstitial', dict(atoms=80, two_layers=88.0, one_layer=44.0))
        self.assertEqual(d['verdict'], 'one_layer_fragmented')

    def test_no_budget_without_a_full_parent_label(self):
        d, budget = self._three_levels(40, label=None)
        self.assertIsNone(budget)
        self.assertEqual(d['verdict'], 'two_layer')

    def test_same_class_on_two_planes_is_two_patches(self):
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100, 100, 2), 100.0 + 8 * H)])
        d = self._decide(c, loop)
        self.assertEqual(d['patches'], ['<20-23>_1', '<20-23>_1'])
        zs = sorted(p['z'] for p in d['patch_parts'])
        self.assertAlmostEqual(zs[1] - zs[0], 8 * H, places=1)

    def test_scattered_readings_are_fragmented(self):
        xy = [(110 + 20 * i, 110 + 20 * j) for i in range(4) for j in range(3)]   # one reading per spot, 20 A apart
        c, loop = cascade([('<20-23>_1', xy, 100.0), ('<20-23>_2', _disc(60, 60, 1), 100.0)])
        d = self._decide(c, loop)
        self.assertEqual(d['verdict'], 'one_layer_fragmented')

    def test_parent_dominated_contour_is_not_tested(self):
        c, loop = cascade([('<c+a>_0', _disc(100, 100, 2), 100.0)])
        r = hlp.cluster_readings(c, '7', TABLE)
        self.assertEqual(hlp.decide(hlp.contour_readings(loop, r), r, TABLE)['verdict'], 'not_half_step_dominated')


class PatchesMode(unittest.TestCase):
    """SPLIT_MODE 'patches' (version 2.1): each patch of a one-layer contour becomes its own contour."""

    def setUp(self):
        self._mode = hlp.SPLIT_MODE
        hlp.SPLIT_MODE = 'patches'

    def tearDown(self):
        hlp.SPLIT_MODE = self._mode

    def test_split_two_patches_and_undo(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)])
        before = copy.deepcopy(c['loops'])
        calls = []
        s = hlp.apply_layer_patches(c, fake_builder(calls), TABLE)
        self.assertEqual(sorted(x[1] for x in calls), ['<20-23>_1', '<20-23>_6'])
        group = c['loops']['7']
        self.assertEqual(len(group), 2)
        self.assertTrue(all(l['burgers_type'] == HALF_STEP_BURGERS_TYPE for l in group))
        self.assertEqual({l['parent_resultant']['label'] for l in group}, {'<20-23>_1', '<20-23>_6'})
        self.assertEqual({l['layer_patch']['replaced'] for l in group}, {'7:0'})
        self.assertIn('7:0', s['replaced'])
        self.assertTrue(hlp.undo_layer_patches(c))
        self.assertNotIn('hcp_layer_patches', c)
        self.assertEqual(len(c['loops']['7']), 1)
        self.assertEqual(c['loops']['7'][0]['burgers_type'], before['7'][0]['burgers_type'])
        self.assertNotIn('layer_patches', c['loops']['7'][0])

    def test_failed_patch_build_keeps_contour(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)])
        s = hlp.apply_layer_patches(c, lambda *a: None, TABLE)
        self.assertEqual(c['loops']['7'], [loop])
        self.assertEqual(loop['burgers_type'], '1/3<11-23>')
        self.assertEqual(s['decisions'][0]['action'], 'patch_build_failed')

    def test_builder_exception_keeps_contour(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)])

        def boom(*a):
            raise ValueError('hull failed')
        s = hlp.apply_layer_patches(c, boom, TABLE)
        self.assertEqual(c['loops']['7'], [loop])
        self.assertEqual(s['decisions'][0]['action'], 'patch_build_failed')
        self.assertIn('hull failed', s['decisions'][0]['build_error'])

    def test_children_follow_the_nearest_patch(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)])
        child = dict(loop_index=1, burgers_type='1/3<11-20>', coord_indices=[],
                     composite_child=dict(parent_composite='7:0', parent_loop_index=0, centroid=[118.0, 100.0, 102.6]))
        c['loops']['7'].append(child)

        def build(cid, lines, name, loop_type):
            x = 100.0 if name == '<20-23>_6' else 118.0
            return dict(points=[[x, 100, 100], [x + 1, 100, 100], [x, 101, 100]], length=5.0, coord_indices=[])
        hlp.apply_layer_patches(c, build, TABLE)
        tgt = [l for l in c['loops']['7'] if (l.get('parent_resultant') or {}).get('label') == '<20-23>_1'][0]
        self.assertEqual(child['composite_child']['parent_loop_index'], tgt['loop_index'])
        hlp.undo_layer_patches(c)
        self.assertEqual(child['composite_child']['parent_composite'], '7:0')
        self.assertEqual(c['loops']['7'][0], loop)


class Apply(unittest.TestCase):
    def test_single_patch_is_relabelled_in_place(self):
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 3), 100.0)], burgers_type='||#', label='<c>')
        loop['composite'] = dict(id='7:0')
        calls = []
        hlp.apply_layer_patches(c, fake_builder(calls), TABLE)
        self.assertEqual(calls, [])
        lp = c['loops']['7'][0]
        self.assertIs(lp, loop)
        self.assertEqual(lp['burgers_type'], HALF_STEP_BURGERS_TYPE)
        self.assertEqual(lp['parent_resultant']['label'], '<20-23>_1')
        self.assertNotIn('composite', lp)
        self.assertEqual(lp['layer_patch']['replaced_composite'], dict(id='7:0'))
        hlp.undo_layer_patches(c)
        self.assertEqual(lp['burgers_type'], '||#')
        self.assertEqual(lp['composite'], dict(id='7:0'))
        self.assertNotIn('layer_patch', lp)

    def test_two_layer_contour_unchanged(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(100.5, 100.3, 2), 100.0 + H),
                           ('<20-23>_6', _disc(100.2, 100.1, 2), 100.0 + 2 * H)])
        before = copy.deepcopy(loop)
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(loop['burgers_type'], before['burgers_type'])
        self.assertEqual(loop['layer_patches']['verdict'], 'two_layer')
        self.assertEqual(len(c['loops']['7']), 1)

    def test_vacancy_contour_unchanged(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)],
                          loop_type='vacancy')
        before = copy.deepcopy(loop)
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(c['loops']['7'], [loop])
        self.assertEqual(loop['burgers_type'], before['burgers_type'])
        self.assertEqual(loop['layer_patches']['verdict'], 'not_tested_vacancy')
        self.assertEqual(s['relabelled'], {})
        self.assertEqual(s['replaced'], {})

    def test_decisions_are_plain_data(self):
        """The record keeps no working lists (they would bloat the pickle and the JSON export)."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)])
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        for d in s['decisions']:
            self.assertFalse(any(k.startswith('_') for k in d))
        for lp in c['loops']['7']:
            self.assertFalse(any(k.startswith('_') for k in lp.get('layer_patches') or {}))

    def test_a_loops_and_children_are_not_tested(self):
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 102.6)],
                          burgers_type='1/3<11-20>')
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(s['decisions'], [])
        self.assertNotIn('layer_patches', loop)



def _family(seg):
    """The family the viewer and Studio count for a saved segment (compositeSegmentFamily / rim_family)."""
    if seg['cls'] == 'half' and (seg['name'].startswith('Frank 1/6[') or '1/6<20-23>' in seg['name']):
        return 'c/2+p'
    return 'Unassigned' if seg['cls'] == 'unresolved' else seg['cls']


def _two_domains(offset=(0.0, 0.0, 0.0), right='<20-23>_1'):
    """One extra layer: c/2+p at 330 deg on the left, `right` on the right, one outline around both."""
    return cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), (right, _disc(118, 100, 2), 100.0)],
                   offset=offset, outline=(92.0, 93.0, 126.0, 107.0, 100.5))


def _two_domains_far_edge():
    """The same two domains in an outline whose lower edge lies far from every reading (y = 80)."""
    return cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 100.0)],
                   outline=(92.0, 80.0, 126.0, 107.0, 100.5))


class Domains(unittest.TestCase):
    """Version 2.2: a one-layer contour with two half-step classes keeps its outline as one composite; the rim
    carries each domain's half-step, the division between them the difference of the two."""

    def test_one_outline_two_rims_and_a_p_division(self):
        c, loop = _two_domains()
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(c['loops']['7'], [loop])                         # no new contours
        self.assertEqual(loop['burgers_type'], '||#')
        rec = loop['composite']
        self.assertEqual(rec['source'], 'layer_patch_domains')
        self.assertEqual(rec['id'], '7:0')
        self.assertEqual(s['decisions'][0]['action'], 'domains')
        rims = [x for x in rec['segments'] if x['role'] == 'rim']
        divs = [x for x in rec['segments'] if x['role'] == 'division']
        self.assertEqual(sorted(x['name'] for x in rims), ['Frank 1/6[2-203]', 'Frank 1/6[20-23]'])
        self.assertTrue(all(_family(x) == 'c/2+p' for x in rims))
        self.assertAlmostEqual(sum(x['length'] for x in rims), 2 * (34 + 14), places=6)   # the outline, once
        self.assertEqual(len(divs), 1)
        d = divs[0]
        self.assertEqual((d['cls'], _family(d)), ('p', 'p'))
        self.assertEqual(d['halves'], ['<20-23>_1', '<20-23>_6'])
        self.assertAlmostEqual(np.linalg.norm(d['b_standard']), A / math.sqrt(3), places=3)
        self.assertEqual(d['b_standard_mb'], '1/3[01-10]')
        X = np.asarray(d['points'])
        self.assertTrue(np.all(np.abs(X[:, 0] - 109.0) <= 1.5), X[:, 0])  # midway between the two domains
        self.assertAlmostEqual(d['length'], 14.0, delta=1.0)              # across the outline, rim to rim
        self.assertGreaterEqual(d['robust_class'], 0.7)
        self.assertFalse(any(x.get('extended') or x.get('carried') for x in rec['segments']))   # all of it read
        self.assertNotIn('burgers_magnitude', loop)

    def test_undo_restores_the_contour_exactly(self):
        c, loop = _two_domains()
        loop['burgers_magnitude'] = 6.13
        loop['composite'] = dict(id='7:0', children=['7:4'])
        before = copy.deepcopy(loop)
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(loop['composite']['children'], ['7:4'])         # the old composite's children stay
        self.assertEqual(loop['layer_patch']['replaced_composite'], dict(id='7:0', children=['7:4']))
        self.assertTrue(hlp.undo_layer_patches(c))
        self.assertEqual(loop, before)

    def test_120_degrees_apart_is_an_a_division(self):
        c, loop = _two_domains(right='<20-23>_2')                         # 330 deg and 90 deg
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        divs = [x for x in loop['composite']['segments'] if x['role'] == 'division']
        self.assertEqual([x['cls'] for x in divs], ['a'])
        self.assertAlmostEqual(np.linalg.norm(divs[0]['b_standard']), A, places=3)

    def test_across_the_periodic_boundary(self):
        """The same object straddling x = 0: same segments and lengths, points in the box like the contour's."""
        c0, l0 = _two_domains()
        c1, l1 = _two_domains(offset=(-109.0, 0.0, 0.0))
        for c in (c0, c1):
            hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        for a_, b_ in zip(l0['composite']['segments'], l1['composite']['segments']):
            self.assertEqual((a_['role'], a_['cls'], a_['name']), (b_['role'], b_['cls'], b_['name']))
            self.assertAlmostEqual(a_['length'], b_['length'], places=6)
            P = np.asarray(b_['points'])
            self.assertTrue(np.all((P >= 0) & (P < np.asarray(BOX))))

    def test_one_class_on_two_planes_is_relabelled(self):
        """Patches of one half-step class: one loop, no node, one Burgers vector along the whole contour."""
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 2), 100.0), ('<20-23>_1', _disc(118, 100, 2), 100.0 + 4 * H)],
                          outline=(92.0, 93.0, 126.0, 107.0, 105.0))
        loop['burgers_magnitude'], loop['burgers_confidence'] = 6.13, 0.8
        before = copy.deepcopy(loop)
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(s['decisions'][0]['action'], 'relabelled')
        self.assertEqual(s['decisions'][0]['n_patches'], 2)
        self.assertEqual(loop['burgers_type'], HALF_STEP_BURGERS_TYPE)
        self.assertAlmostEqual(loop['burgers_magnitude'], float(np.linalg.norm(TABLE.variants['<20-23>_1'])))
        self.assertNotIn('burgers_confidence', loop)                       # it was the old label's
        hlp.undo_layer_patches(c)
        self.assertEqual(loop, before)

    def test_division_runs_on_to_the_rim(self):
        """2.3: the lower edge lies far from every reading. The division between the two domains runs on through the
        unread area to that edge, and the edge changes half-step where it meets it: no rim stays unassigned."""
        c, loop = _two_domains_far_edge()
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        rec = loop['composite']
        rims = [x for x in rec['segments'] if x['role'] == 'rim']
        divs = [x for x in rec['segments'] if x['role'] == 'division']
        self.assertFalse(any(x['cls'] == 'unresolved' for x in rims))
        self.assertEqual(rec['unresolved_rim']['length'], 0)
        self.assertTrue(all(_family(x) == 'c/2+p' for x in rims))
        self.assertAlmostEqual(sum(x['length'] for x in rims), 2 * (34 + 27), places=6)   # the outline, once
        self.assertEqual({x['cls'] for x in divs}, {'p'})
        X = np.vstack([np.asarray(x['points']) for x in divs])
        self.assertTrue(np.all(np.abs(X[:, 0] - 109.0) <= 1.5), X[:, 0])  # midway between the two domains
        self.assertAlmostEqual(X[:, 1].max(), 107.0, delta=0.5)           # from the upper edge
        self.assertAlmostEqual(X[:, 1].min(), 80.0, delta=0.5)            # down to the lower edge
        self.assertAlmostEqual(sum(x['length'] for x in divs), 27.0, delta=1.5)
        ext = [x for x in divs if x.get('extended')]
        self.assertTrue(ext)
        self.assertTrue(all(x['robust_class'] is None and x['name'].endswith('extended through unread area')
                            for x in ext))
        self.assertTrue(all(x['robust_class'] >= 0.7 for x in divs if not x.get('extended')))
        self.assertLess(max(np.asarray(x['points'])[:, 1].min() for x in divs if not x.get('extended')), 95.0)
        # the lower edge: c/2+p at 330 deg up to the division, c/2+p at 30 deg after it
        low = collections.defaultdict(list)
        for x in rims:
            P = np.asarray(x['points'])
            low[x['half_step']] += P[np.abs(P[:, 1] - 80.0) < 1e-6, 0].tolist()
        node = X[np.argmin(X[:, 1]), 0]
        self.assertAlmostEqual(max(low['<20-23>_6']), node, delta=2.2)    # half an outline step (4.25 A)
        self.assertAlmostEqual(min(low['<20-23>_1']), node, delta=2.2)
        self.assertTrue(all(x.get('extended') and x['robust_class'] is None for x in rims
                            if np.all(np.asarray(x['points'])[:, 1] < 86.0)))
        self.assertGreater(rec['unresolved_rim']['extended'], 0)

    def test_without_extension_unread_rim_stays_unassigned(self):
        """EXTEND_TO_RIM False is version 2.2: rim with no patch reading in reach between two different half-steps
        stays unassigned, and the division stops where the readings stop."""
        saved = hlp.EXTEND_TO_RIM
        hlp.EXTEND_TO_RIM = False
        try:
            c, loop = _two_domains_far_edge()
            hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        finally:
            hlp.EXTEND_TO_RIM = saved
        rec = loop['composite']
        rims = [x for x in rec['segments'] if x['role'] == 'rim']
        self.assertTrue(any(x['cls'] == 'unresolved' for x in rims))        # under the two domains: no node known
        self.assertGreater(rec['unresolved_rim']['length'], 0)
        self.assertFalse(any(x.get('extended') for x in rec['segments']))
        self.assertFalse(rec['partition']['extend_to_rim'])
        X = np.vstack([np.asarray(x['points']) for x in rec['segments'] if x['role'] == 'division'])
        self.assertGreater(X[:, 1].min(), 85.0)

    def test_extension_stays_inside_the_outline(self):
        """Unread area goes to the nearest domain measured inside the outline. In a U, the top of the left arm lies
        nearer, in a straight line across the notch, to the domain of the right arm; inside the outline it lies
        nearer to the domain below it, so it keeps that half-step and no division crosses the arm."""
        x0, y0, z = 85.0, 85.0, 100.0
        right = [(x0 + 25, y0 + y) for y in (6, 14, 22, 30)]
        c, loop = cascade([('<20-23>_6', _disc(x0 + 5, y0 + 3, 1), z)] +
                          [('<20-23>_1', _disc(x, y, 1), z) for x, y in right])
        U = np.array([(0, 0), (30, 0), (30, 40), (20, 40), (20, 10), (10, 10), (10, 40), (0, 40), (0, 0)], float)
        pts = []
        for a, b in zip(U[:-1], U[1:]):
            m = max(1, int(np.ceil(np.linalg.norm(b - a) / 2.0)))
            pts += [a + (b - a) * s / m for s in range(m)]
        pts.append(U[0])
        loop['points'] = [[x0 + x, y0 + y, z + 0.5] for x, y in pts]
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        self.assertEqual(s['decisions'][0]['action'], 'domains')
        segs = loop['composite']['segments']
        top = [x for x in segs if x['role'] == 'rim' and
               np.any((np.asarray(x['points'])[:, 0] < x0 + 10.5) & (np.asarray(x['points'])[:, 1] > y0 + 39.5))]
        self.assertTrue(top)
        self.assertTrue(all(x['half_step'] == '<20-23>_6' for x in top), [x['name'] for x in top])
        for x in segs:
            if x['role'] == 'division':
                P = np.asarray(x['points'])
                self.assertFalse(np.any((P[:, 0] < x0 + 10) & (P[:, 1] > y0 + 16)), x['name'])

    def test_unread_rim_between_one_half_step_is_carried(self):
        """A rim stretch with no patch reading in reach, nearest to the domain on both its sides, keeps that
        half-step: no division meets it, so no node lies there."""
        c, loop = cascade([('<20-23>_6', _disc(100, 100, 2), 100.0), ('<20-23>_6', _disc(100, 118, 2), 100.0),
                           ('<20-23>_1', _disc(118, 109, 2), 100.0)], outline=(80.0, 93.0, 126.0, 125.0, 100.5))
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        rec = loop['composite']
        carried = [x for x in rec['segments'] if x.get('carried')]
        self.assertTrue(carried)
        self.assertTrue(all(x['half_step'] == '<20-23>_6' and _family(x) == 'c/2+p' and x['robust_class'] is None
                            for x in carried))
        self.assertAlmostEqual(rec['unresolved_rim']['carried'], sum(x['length'] for x in carried), places=2)

    def test_domains_touching_at_a_corner_only(self):
        """Two domains that meet only at a raster corner share no line; shapely can return that contact with an
        empty piece, which once failed the whole partition (125keV.99 257:0)."""
        img = np.array([[0, -1, 1, 1], [2, 2, 2, 2], [2, -1, -1, 0], [0, 2, 2, 0]])
        O2 = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], float)
        out = hlp._divisions(img, np.zeros(2), 1.0, 3, O2)
        self.assertEqual({(i, j) for i, j, _, _ in out}, {(0, 2), (1, 2)})

    def test_records_are_plain_data(self):
        import json
        c, loop = _two_domains()
        s = hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        json.dumps(loop['composite'])
        json.dumps(s['decisions'])

    def test_perfect_only_view_keeps_the_composite(self):
        from savi.hcp_composite_field import report_composites
        c, loop = _two_domains()
        hlp.apply_layer_patches(c, fake_builder([]), TABLE)
        segs = copy.deepcopy(loop['composite']['segments'])
        c['hcp_parent_field'] = dict(status='measured', objects=[])
        report_composites(c, False)
        self.assertEqual(loop['burgers_type'], '||#')
        self.assertEqual(loop['composite']['segments'], segs)
        self.assertEqual([o['kind'] for o in c['hcp_loop_analysis']['composites']], ['composite'])


class PerfectModeLabel(unittest.TestCase):
    """A one-layer patch keeps its c/2+p label in a perfect-only view; other fractional contours do not."""

    def test_perfect_only_view_keeps_layer_patch_half_step(self):
        from savi.hcp_composite_field import report_composites
        patch = dict(loop_index=0, burgers_type=HALF_STEP_BURGERS_TYPE, burgers_vector=[1, 0, 0],
                     layer_patch=dict(role='patch', half_step='<20-23>_1'))
        plain = dict(loop_index=1, burgers_type=HALF_STEP_BURGERS_TYPE, burgers_vector=[1, 0, 0])
        c = dict(loops={'5': [patch, plain]}, box=[50.0, 50.0, 50.0], lat_param=3.2, lat_c=5.2,
                 hcp_parent_field=dict(status='measured', objects=[]))
        report_composites(c, False)
        self.assertEqual(c['loops']['5'][0]['burgers_type'], HALF_STEP_BURGERS_TYPE)
        self.assertEqual(c['loops']['5'][0]['burgers_vector'], [1, 0, 0])
        self.assertEqual(c['loops']['5'][1]['burgers_type'], 'undetermined')
        self.assertEqual(c['loops']['5'][1]['burgers_method'], 'fractional_content_outside_mode')
        c2 = dict(loops={'5': [dict(patch)]}, box=[50.0, 50.0, 50.0], lat_param=3.2, lat_c=5.2,
                  hcp_parent_field=dict(status='measured', objects=[]))
        report_composites(c2, True)
        self.assertEqual(c2['loops']['5'][0]['burgers_type'], HALF_STEP_BURGERS_TYPE)


class PatchPlaneCentre(unittest.TestCase):
    """The contour code keeps the periodic image of a patch outline nearest the plane centre. With the centre at
    x = y = 0, every patch beyond half the box was drawn one box length away from its own sites."""

    def test_basal_habit_passes_through_the_centre(self):
        h = hlp.basal_habit([400.0, 700.0, 12.5])
        np.testing.assert_allclose(h['center'], [400.0, 700.0, 12.5])
        np.testing.assert_allclose(h['normal'], [0.0, 0.0, 1.0])

    def test_builder_plane_lies_on_the_patch(self):
        from unittest import mock
        import savi.interface as itf
        got = {}

        def capture(cid, lines, border, *a, **k):
            got['center'] = np.asarray(k['habit_plane_override']['center'], float)

        sites = [[80.0 + i, 90.0, 40.0, 1] for i in range(6)]           # beyond half the box in x and y
        cascade = dict(box=[100.0, 100.0, 100.0], clusters={'7': list(range(6))}, coords=copy.deepcopy(sites))
        lines = [dict(points=[i]) for i in range(6)]
        with mock.patch.object(itf, 'process_hull_and_loops', capture), \
                mock.patch.object(itf, '_component_border_mask', lambda *a, **k: ([True] * 6, None)), \
                mock.patch.object(itf, '_component_size_for_loop', lambda *a: 6):
            itf.layer_patch_builder(cascade, 3.3, None, None)('7', lines, '<20-23>_1', 'interstitial')
        np.testing.assert_allclose(got['center'], [82.5, 90.0, 40.0])
        self.assertEqual(cascade['coords'], sites)                        # coordinates untouched



class Sheets(unittest.TestCase):
    """2.4: one-layer patches on sheets far apart in height are separate contours, each at its own height."""

    def test_sheets_split_at_a_gap_only(self):
        comps = [dict(half_step='<20-23>_1', z=z, n=5, idx=[]) for z in (100.0, 100 + H, 100 + 2 * C, 100 + 5 * C)]
        groups = hlp.sheets(comps, C)
        self.assertEqual([[p['z'] for p in g] for g in groups], [[100.0, 100 + H, 100 + 2 * C], [100 + 5 * C]])
        self.assertEqual(len(hlp.sheets(comps[:3], C)), 1)              # steps of c/2 and 2c: one inclined sheet

    def test_two_sheets_become_two_contours_and_undo(self):
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 2), 100.0), ('<20-23>_4', _disc(108, 100, 2), 100.0 + 3 * C)],
                          outline=(92.0, 93.0, 116.0, 107.0, 107.0))
        before = copy.deepcopy(loop)
        calls = []
        s = hlp.apply_layer_patches(c, fake_builder(calls), TABLE)
        dec = s['decisions'][0]
        self.assertEqual(dec['action'], 'sheets')
        self.assertEqual(sorted(name for _, name, _, _ in calls), ['<20-23>_1', '<20-23>_4'])
        new = c['loops']['7']
        self.assertEqual(len(new), 2)
        self.assertNotIn(loop, new)
        for lp in new:
            self.assertEqual(lp['layer_patch']['role'], 'patch')
            self.assertEqual(lp['layer_patch']['sheet']['of'], 2)
        self.assertGreater(abs(dec['sheet_z'][1] - dec['sheet_z'][0]), 2.5 * C)
        self.assertTrue(hlp.undo_layer_patches(c))
        self.assertEqual(c['loops']['7'], [before])

    def test_a_sheet_that_cannot_be_drawn_keeps_the_one_plane_reading(self):
        c, loop = cascade([('<20-23>_1', _disc(100, 100, 2), 100.0), ('<20-23>_4', _disc(108, 100, 2), 100.0 + 3 * C)],
                          outline=(92.0, 93.0, 116.0, 107.0, 107.0))
        s = hlp.apply_layer_patches(c, lambda *a: None, TABLE)
        dec = s['decisions'][0]
        self.assertIn('sheet_error', dec)
        self.assertEqual(dec['action'], 'domains')
        self.assertEqual(c['loops']['7'], [loop])


if __name__ == '__main__':
    unittest.main()
