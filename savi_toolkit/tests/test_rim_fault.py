"""Fault content on the glide-plane sides of a perfect FCC loop: the SAVI stage on
synthetic jumps, and AnuVikar's raw ``fault_jumps`` on a sheared disc."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

TK = Path(__file__).resolve().parents[1]
sys.path.append(str(TK / 'anuvikar'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from savi.rim_fault import attach_rim_fault_content
from test_fault_patches import _library, sheared_disc, run, A, BP

NN, D111 = A / np.sqrt(2), A / np.sqrt(3)
SITE = np.sqrt(3) * A * A / 4
N = np.array([1, -1, 1])                     # glide plane, contains b = a/2 [110]
T = np.cross(N / np.sqrt(3), np.array([1, 1, 0]) / np.sqrt(2))   # in-plane, across b
UP = [np.array(o) for o in ((1, 0, 1), (0, -1, 1), (1, -1, 0))]  # bond offsets with o.n = +2


def loop(points, **extra):
    lp = dict(burgers_type='1/2<110>', orient_full=np.array([1, 1, 0]), points=np.asarray(points, float),
              component_size=30, loop_type='interstitial')
    lp.update(extra)
    return lp


def cascade(jumps, lp, box=80.0):
    return dict(structure='fcc', lat_param=A, box=[box] * 3, loops={1: [lp]}, fault_jumps=[list(map(float, j)) for j in jumps])


def strip(centre, J, n_sites=4, flip=False):
    """Bonds across one (1-11) layer pair along [110] through ``centre``: three per site."""
    out = []
    for s in range(n_sites):
        site = np.asarray(centre, float) + (s - (n_sites - 1) / 2) * NN * np.array([1, 1, 0]) / np.sqrt(2)
        for o in UP:
            mid = site + 0.25 * A * o
            out.append(np.r_[mid, -o, -np.asarray(J)] if flip else np.r_[mid, o, J])
    return out


def square(centre, half=6.0):
    """A closed contour through ``centre`` whose rim the strips sit on."""
    c = np.asarray(centre, float)
    u, v = np.array([1, 1, 0]) / np.sqrt(2), np.array([0, 0, 1.0])
    return [c + half * (su * u + sv * v) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


class RimPartition(unittest.TestCase):
    """Where the rim of a perfect loop is split and where it is compact (``_rim_partition``)."""
    rim = np.array([[0., 0, 0], [12, 0, 0], [12, 6, 0], [0, 6, 0], [0, 0, 0]])   # 36 cells of one nn
    box = np.full(3, 80.)

    @staticmethod
    def side(sites, step, state='spread', extra=()):
        """Three bonds a site, one site a cell, on the first edge; ``extra`` are (position, fraction)."""
        P = [[x + .5, .1 * k, 0.] for x in sites for k in (-1, 0, 1)] + [list(p) for p, _ in extra]
        return dict(state=state, plane=[1, -1, 1], _P=np.array(P, float),
                    _jt=np.array([step] * (3 * len(sites)) + [value for _, value in extra], float))

    @staticmethod
    def core(skip=()):
        """The bonds of a core all round the rim: three on each glide plane in every cell."""
        mid = ([[x + .5, 0, 0] for x in range(12)] + [[12, y + .5, 0] for y in range(6)] +
               [[11.5 - x, 6, 0] for x in range(12)] + [[0, 5.5 - y, 0] for y in range(6)])
        M = np.array([m for k, m in enumerate(mid) if k not in skip] * 3, float)
        return [([1, -1, 1], M), ([-1, 1, 1], M)]

    def read(self, *sides, shift=None, core=None):
        from savi.rim_fault import _rim_partition
        rim, core = self.rim, self.core() if core is None else core
        if shift is not None:
            rim = (rim + shift) % self.box
            core = [(plane, (M + shift) % self.box) for plane, M in core]
            for sd in sides:
                sd['_P'] = (sd['_P'] + shift) % self.box
        return _rim_partition(rim, self.box, dict(nn=1.), list(sides), core)

    def test_a_side_is_split_over_the_cells_that_hold_its_row_of_fault(self):
        sd = self.side(range(3, 9), .9)
        runs, summary = self.read(sd)
        span, = sd['rim_spans']
        self.assertEqual(span['cells'], 6)
        np.testing.assert_allclose(span['points'], [[3, 0, 0], [9, 0, 0]], atol=1e-9)
        self.assertAlmostEqual(span['width_rows'], .9)
        run, = runs
        self.assertEqual((run['cells'], len(run['points'])), (30, 31))
        self.assertAlmostEqual(run['length'] + summary['split_length'], 36.)
        self.assertEqual((summary['overlap_length'], summary['unread_length'], summary['nodes']), (0., 0., []))
        self.assertEqual(run['min_bonds'], 6)

    def test_a_stretch_without_the_bonds_of_a_core_is_not_read_as_compact(self):
        from savi.rim_fault import COMPACT_MIN_BONDS
        self.assertEqual(COMPACT_MIN_BONDS, 6)
        # cells 14 to 20 hold no bonds: the contour has left the dislocation line there
        runs, summary = self.read(self.side(range(3, 9), .9), core=self.core(skip=range(14, 21)))
        self.assertEqual(sorted(r['cells'] for r in runs), [5, 18])     # cells 9 to 13, and 21 round to 2
        self.assertAlmostEqual(summary['unread_length'], 7.)
        self.assertAlmostEqual(summary['compact_length'], 23.)
        one_plane = [self.core()[0]]                                    # three bonds a cell: half a core
        self.assertEqual(self.read(self.side(range(3, 9), .9), core=one_plane)[0], [])

    def test_single_bonds_thrown_by_temperature_do_not_split_a_compact_stretch(self):
        from savi.rim_fault import CLEAN_ALPHA
        thrown = [((12., y, 0.), v) for y, v in ((1.5, .8), (2.5, -.7), (3.5, .6), (4.5, -.8))]
        self.assertTrue(all(abs(v) >= CLEAN_ALPHA for _, v in thrown))   # each alone reads as a fault bond
        calm, noisy = self.side(range(3, 9), .9), self.side(range(3, 9), .9, extra=thrown)
        self.assertEqual(self.read(calm)[0], self.read(noisy)[0])
        self.assertEqual(noisy['rim_spans'], calm['rim_spans'])

    def test_each_split_span_gets_its_two_partials_from_its_own_bonds(self):
        # sites 2-9 on the first edge, ribbon bonds 1.5 rows either side of the rim (rows of 1), on a
        # glide plane that holds the rim and the ribbon (here the plane of the rim, normal z)
        def ribbon():
            sd = self.side(range(2, 10), 1.0)
            sd['_P'][:, 1] = np.tile([-1.5, 0.0, 1.5], 8)
            sd['plane'] = [0.0, 0.0, np.sqrt(3.0)]
            return sd
        sd = ribbon()
        from savi.rim_fault import _rim_partition
        runs, summary = _rim_partition(self.rim, self.box, dict(nn=1., row=1.), [sd], self.core())
        span, = sd['rim_spans']
        a, b = (np.asarray(p['points']) for p in span['partials'])
        np.testing.assert_allclose(a[[0, -1]], b[[0, -1]])                  # both leave and rejoin the rim
        np.testing.assert_allclose(a[[0, -1]], span['points'])
        inner = slice(2, -2)                                                   # away from the smoothed ends
        np.testing.assert_allclose(sorted([a[inner, 1].mean(), b[inner, 1].mean()]), [-2.0, 2.0], atol=1e-9)
        self.assertAlmostEqual(summary['partial_length'], sum(p['length'] for p in span['partials']))
        self.assertGreater(summary['partial_length'], 2 * span['length'])    # they bow out of the rim
        # bonds below half a Shockley step do not place a partial
        sd = ribbon()
        sd['_jt'][sd['_P'][:, 1] > 1] = 0.4
        _rim_partition(self.rim, self.box, dict(nn=1., row=1.), [sd], self.core())
        a, b = (np.asarray(p['points']) for p in sd['rim_spans'][0]['partials'])
        self.assertAlmostEqual(max(a[inner, 1].mean(), b[inner, 1].mean()), 0.5)
        # without a row spacing the partials are not read
        sd = self.side(range(2, 10), 1.0)
        self.read(sd)
        self.assertNotIn('partials', sd['rim_spans'][0])

    def test_the_rim_is_one_connected_partition(self):
        # two sides on different planes that overlap at a corner, a node and an unread stretch:
        # every cell has one owner, and every piece starts where the one before it ends
        a = self.side(range(1, 7), 1.0)
        b = self.side(range(5, 10), 1.0)
        b['plane'] = [-1, 1, 1]
        b['_jt'][b['_P'][:, 0] < 7] = 2.0                  # b's ribbon is the wider one on the shared cells
        core = self.core(skip=range(20, 24))               # no core bonds on four cells of the far edge
        runs, summary = self.read(a, b, core=core)
        pieces = [r['points'] for r in runs] + [u['points'] for u in summary['unread']] + \
                 [sp['line'] for sd in (a, b) for sp in sd['rim_spans']]
        ends = [np.asarray(p[k], float) for p in pieces for k in (0, -1)]
        for e in ends:
            self.assertEqual(sum(np.linalg.norm(e - f) < 1e-9 for f in ends), 2)
        total = sum(r['length'] for r in runs) + summary['unread_length'] + summary['split_length']
        self.assertAlmostEqual(total, 36.0)
        self.assertGreater(summary['contested_length'], 0)
        self.assertEqual((a['rim_spans'][0]['end'] <= b['rim_spans'][0]['start'] + 1e-9), True)

    def test_a_side_below_one_row_ends_at_half_its_own_width(self):
        sd = self.side(range(3, 11), .4)
        runs, _ = self.read(sd)
        self.assertEqual([s['cells'] for s in sd['rim_spans']], [8])
        self.assertAlmostEqual(sd['rim_floor_rows'], .2)
        self.assertEqual(runs[0]['cells'], 28)

    def test_a_wide_ribbon_ends_where_less_than_one_row_is_left(self):
        from savi.rim_fault import FAULT_STEP
        # three rows wide over cells 3 to 8, then one row in cell 9 and half a row in cell 10
        sd = self.side(range(3, 9), 3., extra=[((9.5, 0., 0.), 3.), ((10.5, 0., 0.), 1.5)])
        self.read(sd)
        self.assertEqual(sd['rim_floor_rows'], FAULT_STEP)
        # read over three cells: 1.5 rows at cell 9 and 0.5 at cell 10, where the ribbon ends; at its
        # sharp other end the reading of cell 2 is one row, so that end is carried one cell out
        span, = sd['rim_spans']
        np.testing.assert_allclose(span['points'], [[2, 0, 0], [10, 0, 0]], atol=1e-9)

    def test_one_compact_cell_between_two_sides_is_a_node(self):
        a, b = self.side(range(2, 6), .9), self.side(range(7, 11), .9)
        runs, summary = self.read(a, b)
        self.assertEqual([r['cells'] for r in runs], [27])
        self.assertEqual([n['cells'] for n in summary['nodes']], [1])
        # the node is shared at its middle: the two split stretches meet there
        np.testing.assert_allclose(summary['nodes'][0]['point'], [6.5, 0, 0], atol=1e-9)
        np.testing.assert_allclose(a['rim_spans'][0]['points'][1], [6.5, 0, 0], atol=1e-9)
        np.testing.assert_allclose(b['rim_spans'][0]['points'][0], [6.5, 0, 0], atol=1e-9)
        self.assertAlmostEqual(summary['compact_length'], 27.)

    def test_compact_sides_and_a_rim_split_all_round_give_no_segment(self):
        runs, summary = self.read(self.side(range(3, 9), .9, state='compact'))
        self.assertEqual(runs, [])
        self.assertAlmostEqual(summary['compact_length'], 36.)
        around = dict(state='spread', plane=[1, -1, 1], _jt=np.full(36, 2.7),
                      _P=np.array([[x + .5, 0, 0] for x in range(12)] + [[12, y + .5, 0] for y in range(6)] +
                                  [[x + .5, 6, 0] for x in range(12)] + [[0, y + .5, 0] for y in range(6)], float))
        runs, summary = self.read(around)
        self.assertEqual((runs, summary['compact_length']), ([], 0.))
        self.assertAlmostEqual(summary['split_length'], 36.)

    def test_bond_order_and_periodic_image_do_not_matter(self):
        first = self.side(range(3, 9), .9)
        runs, summary = self.read(first)
        again = self.side(range(3, 9), .9)
        again['_P'], again['_jt'] = again['_P'][::-1], again['_jt'][::-1]
        moved, moved_summary = self.read(again, shift=np.array([75., 78., 0.]))
        self.assertEqual([r['cells'] for r in moved], [r['cells'] for r in runs])
        self.assertEqual([s['cells'] for s in again['rim_spans']], [s['cells'] for s in first['rim_spans']])
        self.assertAlmostEqual(moved_summary['split_length'], summary['split_length'])

    def test_the_stage_reports_the_compact_rim_of_a_loop(self):
        centre = np.array([40.0, 40.0, 40.0])
        low, high = centre - 6.0 * np.array([0, 0, 1.0]), centre + 6.0 * np.array([0, 0, 1.0])
        fault = strip(low, A / 6 * np.array([1, 2, 1]))
        c = cascade(fault, loop(square(centre)))
        summ = attach_rim_fault_content(c)
        rec = c['loops'][1][0]['glide_sides']
        split, = [s for s in rec['sides'] if s['state'] == 'spread']
        span, = split['rim_spans']
        cell = rec['rim_partition']['cell_length']
        self.assertLessEqual(abs(span['length'] - 4 * NN), cell + 1e-9)
        # nothing but the fault was measured: the rest of the contour is not called compact
        self.assertEqual(rec['compact_runs'], [])
        self.assertAlmostEqual(rec['rim_partition']['unread_length'] + span['length'], 48.0, places=6)
        self.assertNotIn('compact_rim', summ)
        # a core on the opposite side: jumps along b, two sites of bonds in every cell
        along_b = 0.9 * A / 4 * np.array([1, 1, 0])
        core = strip(high, along_b) + strip(high + 0.1 * np.array([1, 1, 0]) / np.sqrt(2), along_b)
        c = cascade(fault + core, loop(square(centre)))
        summ = attach_rim_fault_content(c)
        rec = c['loops'][1][0]['glide_sides']
        run, = rec['compact_runs']
        self.assertEqual(len(run['points']), run['cells'] + 1)
        self.assertGreaterEqual(run['min_bonds'], 6)
        self.assertLessEqual(abs(run['length'] - 4 * NN), cell + 1e-9)
        self.assertLess(abs(np.mean(run['points'], axis=0) - high).max(), cell)
        self.assertEqual(summ['compact_rim']['segments'], 1)
        self.assertAlmostEqual(summ['compact_rim']['length'], run['length'])
        self.assertTrue(all('_P' not in s for s in rec['sides']))


class RimFaultStage(unittest.TestCase):
    centre = np.array([40.0, 40.0, 40.0])
    low = centre - 6.0 * np.array([0, 0, 1.0])     # the two sides along [110]
    high = centre + 6.0 * np.array([0, 0, 1.0])
    shockley = A / 6 * np.array([1, 2, 1])          # in (1-11); b - v = a/6 [2 1 -1]

    def sides(self, c):
        return list(c['loops'][1][0]['glide_sides']['sides'])

    def test_full_fault_strip_is_one_site_per_three_bonds(self):
        c = cascade(strip(self.low, self.shockley), loop(square(self.centre)))
        summ = attach_rim_fault_content(c)
        s = [x for x in self.sides(c) if x['plane'] == [1, -1, 1] and x['n_bonds']]
        self.assertEqual(len(s), 1)
        self.assertAlmostEqual(s[0]['fault_content'], 4 * SITE, places=6)
        self.assertAlmostEqual(s[0]['transverse_fraction']['max'], 1.0, places=6)
        self.assertAlmostEqual(s[0]['coherence'], 1.0, places=9)
        self.assertEqual(s[0]['state'], 'spread')
        self.assertEqual(s[0]['leading_partial'], [1, 2, 1])
        self.assertEqual(s[0]['trailing_partial'], [2, 1, -1])
        self.assertEqual(c['loops'][1][0]['glide_sides']['state'], 'spread')
        self.assertEqual((summ['n_loops'], summ['n_sides'], summ['spread']), (1, 4, 1))

    def test_compact_core_carries_no_fault(self):
        along_b = 0.9 * A / 4 * np.array([1, 1, 0])
        c = cascade(strip(self.low, along_b), loop(square(self.centre)))
        attach_rim_fault_content(c)
        self.assertTrue(all(x['state'] == 'compact' for x in self.sides(c)))
        self.assertAlmostEqual(c['loops'][1][0]['glide_sides']['fault_content_total'], 0.0, places=6)
        self.assertEqual(c['loops'][1][0]['glide_sides']['state'], 'compact')

    def test_less_than_one_site_is_compact(self):
        weak = A / 4 * np.array([1, 1, 0]) + 0.2 * (A / (2 * np.sqrt(6))) * T
        c = cascade(strip(self.low, weak, n_sites=1), loop(square(self.centre)))
        attach_rim_fault_content(c)
        s = [x for x in self.sides(c) if x['n_bonds']][0]
        self.assertAlmostEqual(s['fault_content'], 0.2 * SITE, places=6)
        self.assertEqual(s['state'], 'compact')

    def test_one_faulted_site_counts_at_the_measured_fault_step(self):
        # a faulted bond carries 0.84 to 0.92 of the nominal step in these crystals: one site at 0.9
        # is one faulted site; one site at 0.6 is not
        for frac, state in ((0.9, 'spread'), (0.6, 'compact')):
            J = A / 4 * np.array([1, 1, 0]) + frac * (A / (2 * np.sqrt(6))) * T
            c = cascade(strip(self.low, J, n_sites=1), loop(square(self.centre)))
            attach_rim_fault_content(c)
            s = [x for x in self.sides(c) if x['n_bonds']][0]
            self.assertAlmostEqual(s['fault_content'], frac * SITE, places=6)
            self.assertEqual(s['state'], state)

    def test_bond_direction_does_not_matter(self):
        a = cascade(strip(self.low, self.shockley), loop(square(self.centre)))
        b = cascade(strip(self.low, self.shockley, flip=True), loop(square(self.centre)))
        attach_rim_fault_content(a), attach_rim_fault_content(b)
        for x, y in zip(self.sides(a), self.sides(b)):
            self.assertAlmostEqual(x['fault_content'], y['fault_content'], places=9)
            self.assertEqual(x['leading_partial'], y['leading_partial'])

    def test_two_ends_are_two_sides(self):
        c = cascade(strip(self.low, self.shockley) + strip(self.high, self.shockley, n_sites=3), loop(square(self.centre)))
        attach_rim_fault_content(c)
        s = {x['end']: x for x in self.sides(c) if x['plane'] == [1, -1, 1]}
        self.assertAlmostEqual(s['lower']['fault_content'] + s['upper']['fault_content'], 7 * SITE, places=6)
        self.assertEqual({round(s['lower']['fault_content'] / SITE), round(s['upper']['fault_content'] / SITE)}, {3, 4})

    def test_far_jumps_are_not_counted(self):
        c = cascade(strip(self.centre + np.array([0, 0, 30.0]), self.shockley), loop(square(self.centre)))
        attach_rim_fault_content(c)
        g = c['loops'][1][0]['glide_sides']
        self.assertEqual((g['status'], g['n_rim_bonds'], g['state']), ('no_jumps', 0, 'compact'))
        self.assertEqual(len(g['sides']), 4)

    def test_disconnected_strips_keep_their_own_partial(self):
        direction = np.array([1., 1., 0.]) / np.sqrt(2.)
        centre = self.low
        js = strip(centre - 4*NN*direction, self.shockley, n_sites=2)
        # Subtracting the parent Burgers vector leaves the same transverse
        # sense, but the two disconnected components have different local jumps.
        js += strip(centre + 4*NN*direction, self.shockley - A/2*np.array([1,1,0]), n_sites=2)
        c = cascade(js, loop(square(self.centre, half=10.0)))
        attach_rim_fault_content(c)
        parts = [p for side in self.sides(c) for p in side.get('junction_strips', [])]
        self.assertEqual({tuple(p['leading_partial']) for p in parts}, {(1,2,1), (-2,-1,1)})
        self.assertEqual(sorted(p['n_bonds'] for p in parts), [6, 6])

    def test_diffuse_lobes_do_not_become_independent_junction_strips(self):
        direction = np.array([1., 1., 0.]) / np.sqrt(2.)
        J = A / 4 * np.array([1.,1.,0.]) + .3 * A/(2*np.sqrt(6)) * T
        js = strip(self.low - 4*NN*direction, J, n_sites=4) + strip(self.low + 4*NN*direction, J, n_sites=4)
        c = cascade(js, loop(square(self.centre, half=10.0)))
        attach_rim_fault_content(c)
        self.assertFalse(any(side.get('junction_strips') for side in self.sides(c)))
        self.assertTrue(any(side['state'] == 'spread' for side in self.sides(c)))

    def test_accepted_patch_makes_the_side_a_ribbon(self):
        js = strip(self.low, self.shockley)
        mids = np.array([j[:3] for j in js])
        lp = loop(square(self.centre), ribbons=[dict(patch_index=7, plane=[1, -1, 1], points=mids)])
        c = cascade(js, lp)
        attach_rim_fault_content(c)
        s = [x for x in self.sides(c) if x['n_bonds']][0]
        self.assertEqual((s['state'], s['ribbon_patch']), ('ribbon', 7))
        self.assertEqual(c['loops'][1][0]['glide_sides']['state'], 'dissociated')

    def test_nothing_added_without_jumps_or_for_other_loops(self):
        c = cascade([], loop(square(self.centre)))
        del c['fault_jumps']
        self.assertEqual(attach_rim_fault_content(c)['n_loops'], 0)
        self.assertNotIn('glide_sides', c['loops'][1][0])
        other = loop(square(self.centre), burgers_type='1/3<100>', orient_full=np.array([1, 0, 0]))
        c = cascade(strip(self.low, self.shockley), other)
        self.assertEqual(attach_rim_fault_content(c)['n_loops'], 0)
        self.assertNotIn('glide_sides', other)
        # Frank loops of either sign get their sides (tests in test_rim_fault_objects)
        frank = loop(square(self.centre), burgers_type='1/3<111>', orient_full=np.array([1, 1, 1]))
        c = cascade(strip(self.low, self.shockley), frank)
        self.assertEqual(attach_rim_fault_content(c)['n_loops'], 1)
        self.assertEqual(frank['glide_sides']['kind'], 'frank')


@unittest.skipIf(_library() is None, 'AnuVikar library with pyProcessFileFault not built')
class RawJumps(unittest.TestCase):
    def test_sheared_disc_jumps(self):
        lib = _library()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'disc.dump'
            sheared_disc(path, shear=0.5)
            on = run(path, lib, fault_patch_stream=True, fault_unit_mode=1, fault_min_units=6)
            off = run(path, lib)
        self.assertNotIn('fault_jumps', off)
        J = np.array(on['fault_jumps'], float)
        self.assertEqual(J.shape[1], 9)
        field = on['fcc_displacement_field']
        sites, ends = np.asarray(field['sites']), np.asarray(field['endpoints'])
        self.assertEqual(ends.shape, (len(J), 2))
        self.assertTrue(((ends >= 0) & (ends < len(sites))).all())
        np.testing.assert_allclose(sites[ends[:, 1], 3:] - sites[ends[:, 0], 3:], J[:, 6:9], rtol=0, atol=.0002)
        self.assertNotIn('fcc_displacement_field', off)
        mag = np.linalg.norm(J[:, 6:9], axis=1)
        self.assertGreaterEqual(mag.min(), on['fault_stream']['t_low'] - 1e-3)
        self.assertTrue((np.abs(J[:, 3:6]).sum(1) == 2).all())             # nearest-neighbour offsets
        # every accepted unit is one of the raw jumps, with the full Shockley step
        mids = {tuple(np.round(u[4:7], 2)) for p in on['fault_patches'] for u in p['units']}
        raw = {tuple(np.round(j[:3], 2)): m for j, m in zip(J, mag)}
        self.assertTrue(mids)
        self.assertTrue(mids <= set(raw))
        self.assertTrue(all(abs(raw[m] / BP - 1.0) < 0.3 for m in mids))
        # the jumps are unique bonds
        self.assertEqual(len({(tuple(np.round(j[:3], 2))) for j in J}), len(J))




class RimCellOwner(unittest.TestCase):
    def test_cell_owner_does_not_depend_on_the_last_bits(self):
        """Two sides equally wide in a cell: the first side owns it, whichever way rounding fell."""
        from savi.rim_fault import _cell_owner
        w = 0.322560219067218
        assert _cell_owner([0, 3], [w, w]) == 0
        assert _cell_owner([0, 3], [w, np.nextafter(w, 1.0)]) == 0
        assert _cell_owner([0, 3], [np.nextafter(w, 0.0), w]) == 0
        assert _cell_owner([1, 2], [0.2325, w]) == 2          # a wider ribbon still wins
        assert _cell_owner([1, 2], [w + 1e-6, w]) == 1


if __name__ == '__main__':
    unittest.main()
