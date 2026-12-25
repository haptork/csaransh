"""Enclosed translation on the habit fitted to the measured population (rim.habit).

The basal disc keeps its rule; the fitted habit supplies a supported translation only where the
basal disc is unresolved or absent, with every outer sector agreeing, a lattice or faulted-loop
class, the population's sign along the habit normal and inner readings that differ by at most
one partial.
"""
from copy import deepcopy
import unittest

import numpy as np

from savi.hcp_native_partials import _parent_winding, _habit_reading


def habit(vector, normal=(0, 0, 1), inner=None, sectors=8):
    sector = [inner, None, None, list(vector), list(vector)]
    rows = [deepcopy(sector) for _ in range(sectors)]
    return dict(normal=list(normal), major_axis=[1, 0, 0], semi_axes_A=[20., 16.], radius_A=17.9,
                probe_radius_A=17.9, tilt_deg=0., thickness_sd_A=3., sector_vectors_sixths=rows)


def record(vector=None, basal_vector=None, interstitials=159, vacancies=0, basal_disc=True, **kw):
    basal = [[None, None, None, list(basal_vector), list(basal_vector)] if basal_vector else
             [None] * 5 for _ in range(8)] if basal_disc else []
    rim = dict(cluster_id=1, center_A=[0, 0, 0], radius_A=17.8, vacancies=vacancies,
               interstitials=interstitials, basal_disc=basal_disc, sector_vectors_sixths=basal)
    if vector is not None:
        rim['habit'] = habit(vector, **kw)
    return dict(basal_parent_winding=dict(status='evaluated', rims=[rim]))


class HabitWinding(unittest.TestCase):
    def test_families_on_the_fitted_habit(self):
        tilted = (0.055, -0.493, 0.868)
        for v, fam, n in (([0, 0, 6], 'c', (0, 0, 1)), ([6, 0, 6], 'c+a', tilted), ([-3, -1, 3], 'c/2+p', tilted),
                          ([0, 0, 3], 'c/2', (0, 0, 1)), ([-6, 0, 0], 'a', (-1, 0, 0)), ([3, 1, 6], 'c+p', tilted)):
            r = _parent_winding(record(v, normal=n))['rims'][0]
            self.assertEqual((r['status'], r['family'], r['geometry'], r['vector_sixths']),
                             ('supported_enclosed_translation', fam, 'fitted_habit', v), v)
            self.assertEqual(r['basal_reason'], 'incomplete_outer_coverage')

    def test_population_sign_along_the_normal(self):
        # interstitial with the vacancy sense, and a vacancy with the interstitial sense, abstain
        r = _parent_winding(record([0, 0, -6]))['rims'][0]
        self.assertEqual(r['habit']['reason'], 'translation_sign_or_habit_differs_from_population')
        r = _parent_winding(record([0, 0, 6], interstitials=0, vacancies=40))['rims'][0]
        self.assertEqual(r['status'], 'unresolved')
        self.assertEqual(_parent_winding(record([0, 0, -6], interstitials=0, vacancies=40))['rims'][0]['family'], 'c')
        # a shear loop (b in the habit plane) carries no population: abstain
        r = _parent_winding(record([-6, 0, 0], normal=(0, 0, 1)))['rims'][0]
        self.assertEqual(r['status'], 'unresolved')

    def test_coverage_consistency_and_class(self):
        data = record([-3, -1, 3], normal=(0.055, -0.493, 0.868))
        sectors = data['basal_parent_winding']['rims'][0]['habit']['sector_vectors_sixths']
        sectors[1][4] = None
        self.assertEqual(_habit_reading(data['basal_parent_winding']['rims'][0])['reason'], 'incomplete_outer_coverage')
        sectors[1][4] = [0, 0, 3]
        self.assertEqual(_habit_reading(data['basal_parent_winding']['rims'][0])['reason'], 'differing_outer_vectors')
        self.assertEqual(_parent_winding(record([2, 0, 3]))['rims'][0]['habit']['reason'], 'no_enclosure_family')

    def test_inner_readings_one_partial_apart(self):
        # c/2+p outside, c/2 inside: the inner contour encloses one partial of a dissociated rim
        r = _parent_winding(record([-3, -1, 3], normal=(0.055, -0.493, 0.868), inner=[0, 0, 3]))['rims'][0]
        self.assertEqual(r['status'], 'supported_enclosed_translation')
        self.assertEqual(len(r['habit']['dissociated_inner_readings']), 8)
        # c/2-p inside c/2+p differs by 2p (not one partial): unresolved
        r = _parent_winding(record([-3, -1, 3], normal=(0.055, -0.493, 0.868), inner=[3, 1, 3]))['rims'][0]
        self.assertEqual(r['habit']['reason'], 'distinct_inner_translation')
        # zero inside is not a different translation
        self.assertEqual(_parent_winding(record([0, 0, 6], inner=[0, 0, 0]))['rims'][0]['status'],
                         'supported_enclosed_translation')

    def test_basal_disc_decides_first_and_replay_is_stable(self):
        data = record([0, 0, 6], basal_vector=[0, 0, 6])
        r = _parent_winding(data)['rims'][0]
        self.assertEqual((r['geometry'], r['family']), ('basal_disc', 'c'))
        self.assertNotIn('basal_reason', r)
        # a supported basal reading is kept even when the habit disagrees
        data = record([-3, -1, 3], basal_vector=[0, 0, 6], normal=(0.055, -0.493, 0.868))
        r = _parent_winding(data)['rims'][0]
        self.assertEqual((r['geometry'], r['family'], r['habit']['family']), ('basal_disc', 'c', 'c/2+p'))
        for d in (data, record([-6, 0, 0], normal=(-1, 0, 0), basal_disc=False)):
            original = deepcopy(d)
            evaluated = _parent_winding(d)
            self.assertEqual(d, original)
            self.assertEqual(_parent_winding({'basal_parent_winding': evaluated}), evaluated)

    def test_population_must_close(self):
        # ellipse 20 x 16 A, c along the normal: pi*20*16*c / (a*sqrt3a*c/4) = 222 sites (Zr MA3 cell)
        unit = (3.2340552785, 3.2340552785 * 3 ** .5, 5.16765012726)
        for n_sites, status in ((222, 'supported_enclosed_translation'), (160, 'supported_enclosed_translation'),
                                (100, 'unresolved'), (400, 'unresolved')):
            r = _parent_winding(record([0, 0, 6], interstitials=n_sites), unit)['rims'][0]
            self.assertEqual(r['status'], status, n_sites)
            self.assertAlmostEqual(r['habit']['population_closure']['expected'], 222.0, delta=1)
        # a c/2 reading on a two-layer vacancy population (half the sites it needs) abstains
        r = _parent_winding(record([0, 0, -3], interstitials=0, vacancies=222), unit)['rims'][0]
        self.assertEqual(r['habit']['reason'], 'population_does_not_close')
        # the unit is kept with the evaluated record, so a replay without it decides the same way
        evaluated = _parent_winding(record([0, 0, 6], interstitials=100), unit)
        self.assertEqual(_parent_winding({'basal_parent_winding': evaluated}), evaluated)

    def _prism_record(self, vacancies=215, tracks=True):
        data = record([0, -2, 0], interstitials=0, vacancies=vacancies, normal=(0, 1, 0))
        data['basal_parent_winding']['rims'][0]['habit'].update(semi_axes_A=[24.2, 23.6], tilt_deg=90.,
                                                                center_A=[40., 45., 36.], major_axis=[1, 0, 0])
        # native first-prism tracks of the same cluster: variant 0, sign -1 -> (0, -sqrt3 a/2, 0)
        data['prismatic'] = dict(tracks=[dict(variant=0, sign=-1, acceptance='field_measured', cluster=1)] if tracks else [])
        return data

    def test_first_prism_half_period_alias(self):
        # 1/2<10-10> along a prism normal reads as the a/sqrt3 alias (0,-2,0). The parent is inferred only with
        # an independent local first-prism winding of that vector and a population that closes with sqrt3 a/2
        # and not with a/sqrt3 (215 sites expected for 1/2<10-10>, 143 for a/sqrt3)
        unit = (3.2340552785, 3.2340552785 * 3 ** .5, 5.16765012726)
        r = _parent_winding(self._prism_record(), unit)['rims'][0]
        self.assertEqual((r['status'], r['family']), ('supported_enclosed_translation', 'prism'))
        h = r['habit']
        self.assertEqual((h['alias'], h['vector_sixths'], h['first_prism_tracks']), ('half_period_first_prism', [0, -2, 0], [0]))
        np.testing.assert_allclose(h['inferred_parent']['burgers_vector_A'], [0, -2.801, 0], atol=1e-3)
        self.assertAlmostEqual(h['alias_closures']['first_prism']['ratio'], 1.0, delta=.02)
        self.assertAlmostEqual(h['alias_closures']['a_over_sqrt3']['ratio'], 1.5, delta=.03)
        # a replay keeps the stored track support
        evaluated = _parent_winding(self._prism_record(), unit)
        self.assertEqual(_parent_winding({'basal_parent_winding': evaluated}, unit), evaluated)
        # no local first-prism winding: the alias stays unresolved
        self.assertEqual(_parent_winding(self._prism_record(tracks=False), unit)['rims'][0]['habit']['reason'],
                         'alias_without_local_first_prism_winding')
        # a population that closes with both magnitudes (176 sites: 0.82 and 1.23) is ambiguous
        self.assertEqual(_parent_winding(self._prism_record(vacancies=176), unit)['rims'][0]['habit']['reason'],
                         'alias_ambiguous_or_not_closing')
        # the same reading on a basal habit, or not along the normal, has no family
        for normal, tilt in (((0, 0, 1), 0.), ((1, 0, 0), 90.)):
            d = self._prism_record(); d['basal_parent_winding']['rims'][0]['habit'].update(normal=list(normal), tilt_deg=tilt)
            self.assertEqual(_parent_winding(d, unit)['rims'][0]['habit']['reason'], 'no_enclosure_family')

    def test_first_prism_track_corroborated_by_its_enclosure(self):
        from savi.hcp_patch_spans import corroborate
        unit = (3.2340552785, 3.2340552785 * 3 ** .5, 5.16765012726)
        analysis = dict(basal_parent_winding=_parent_winding(self._prism_record(), unit))
        # the ellipse in the x-z plane about (40,45,36): a side near x = 40 + 24.2 cos(t), z = 36 + 23.6 sin(t)
        t = np.linspace(-1., 1., 12)
        side = np.column_stack([40 + 24.2 * np.cos(t), 45 + 0 * t, 36 + 23.6 * np.sin(t)]).tolist()
        far = (np.asarray(side) + [0, 15, 0]).tolist()
        touch = [side[5], side[6]] + (np.asarray(side[6:]) + [0, 15, 0]).tolist()   # meets the rim at one point
        def branch(points, b):
            return dict(family='prismatic_partial', cluster_id=1, points=points, burgers_vector=b, line_id=0)
        analysis['branches'] = [branch(side, [0, 2.801, 0]), branch(far, [0, 2.801, 0]), branch(side, [2.43, 1.4, 0]),
                                branch(touch, [0, 2.801, 0])]
        corroborate(analysis, dict(objects=[]), np.array([80., 90., 72.]), unit[0])
        got = [b['corroboration']['status'] for b in analysis['branches']]
        self.assertEqual(got, ['supported', 'unresolved', 'unresolved', 'unresolved'])
        self.assertEqual(analysis['branches'][0]['corroboration']['method'], 'first_prism_enclosure')

    def test_basal_partial_pair_on_an_a_loop_enclosure(self):
        from savi.hcp_patch_spans import corroborate
        a, c = 3.2340552785, 5.16765012726
        box = np.array([80., 90., 72.])
        p1, p2 = [a / 2, a / 2 / 3 ** .5, 0], [a / 2, -a / 2 / 3 ** .5, 0]
        def rim(center=(40, 45, 36), normal=(1, 0, 0), major=(0, 1, 0), semi=(24., 20.)):
            return dict(cluster_id=1, status='supported_enclosed_translation', geometry='fitted_habit', center_A=list(center),
                        vector_sixths=[6, 0, 0], habit=dict(center_A=list(center), normal=list(normal), major_axis=list(major),
                                                            semi_axes_A=list(semi)))
        def line(x, z=55., y0=37., y1=53.):
            y = np.linspace(y0, y1, 9)
            return np.column_stack([x + 0 * y, y, z + 0 * y])
        def branch(points, b, i, axis=1, reverse=False):
            P = np.asarray(points, float)
            if reverse:   # the same line stored with the opposite sense
                P, b = P[::-1], [-x for x in b]
            return dict(family='basal_partial', cluster_id=1, points=P.tolist(), burgers_vector=list(b), scan_axis=axis, line_id=i,
                        field_verification=dict(status='supported', stretches=[dict(first_index=0, last_index=len(P) - 1)]))
        def run(branches, r=None, order=1):
            analysis = dict(basal_parent_winding=dict(rims=[r or rim()]), branches=branches[::order])
            corroborate(analysis, dict(objects=[]), box, a, c)
            got = {b['line_id']: b['corroboration'] for b in analysis['branches']}
            return [got[i].get('method') if got[i]['status'] == 'supported' else got[i].get('reason') for i in sorted(got)]
        S = 'dissociated_pair_on_enclosure'
        # two basal partials 9 A apart on one basal sheet across the rim, vectors adding to the enclosed <a>
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), p2, 1)]), [S, S])
        # the same with one line stored in the opposite sense, and with the branch order reversed
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), p2, 1, reverse=True)], order=-1), [S, S])
        # sum not the enclosed vector (the reversed line keeps its vector: a different physical statement)
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5)[::-1], p2, 1)]), [None, None])
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), [-p2[0], -p2[1], 0], 1)]), [None, None])
        # too far apart, different scan axes
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(62.), p2, 1)]), [None, None])
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), p2, 1, axis=0)]), [None, None])
        # compatible vectors and spacing, but on parallel basal sheets one c/2 apart
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5, z=55. - c / 2), p2, 1)]), [None, None])
        # compatible vectors and spacing, but on opposite sides of a small rim in its basal plane
        small = rim(center=(40, 45, 55), normal=(0, 0, 1), major=(1, 0, 0), semi=(6., 6.))
        self.assertEqual(run([branch(line(35.5, y0=41, y1=49), p1, 0), branch(line(44.5, y0=41, y1=49), p2, 1)], r=small), [None, None])
        # across a periodic cell face: normal to the separation (x), and along the lines (y)
        rx = rim(center=(79, 45, 36))
        self.assertEqual(run([branch(line(74.5), p1, 0), branch(line(83.5 - 80.), p2, 1)], r=rx), [S, S])
        ry = rim(center=(40, 88, 36))
        wrapped = line(44.5, y0=80, y1=96); wrapped[:, 1] = np.mod(wrapped[:, 1], 90.)
        self.assertEqual(run([branch(line(35.5, y0=80, y1=96), p1, 0), branch(wrapped, p2, 1)], r=ry), [S, S])
        # a competing third branch: a twin of the partner is a tie, so nothing is promoted
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), p2, 1), branch(line(44.7), p2, 2)]),
                         ['ambiguous_partner', None, None])
        # a competitor on another basal sheet is excluded, and the pair stands
        self.assertEqual(run([branch(line(35.5), p1, 0), branch(line(44.5), p2, 1), branch(line(44.5, z=55. - c / 2), p2, 2)]),
                         [S, S, None])

    def test_pair_geometry_helpers(self):
        from savi.hcp_patch_spans import _ring_arc, _axial_step
        # an elongated ellipse (semi-axes 40 and 10 A): 10 degrees span 1.75-1.9 A at the long-axis end
        # and about 7 A at the short-axis end (2a = 6.47 A lies between)
        t = np.linspace(0, 2 * np.pi, 361)[:-1]
        arc = _ring_arc(np.column_stack([40 * np.cos(t), 10 * np.sin(t), 0 * t]))
        self.assertTrue(1.7 < arc(355, 5) < 1.9)
        self.assertTrue(6.8 < arc(85, 95) < 7.1)
        self.assertAlmostEqual(arc(10, 350), arc(350, 10))
        # axial spacing across a periodic face: y = 88, 0, 2 in a 90 A cell is 2 A apart, not 45
        box = np.array([80., 90., 72.])
        self.assertAlmostEqual(_axial_step(np.array([[0, 88., 0], [0, 0., 0], [0, 2., 0]]), 1, box, 3.234), 2.)

    def test_short_wrapped_partner_does_not_stretch_the_match(self):
        from savi.hcp_patch_spans import corroborate
        a, c = 3.2340552785, 5.16765012726
        box = np.array([80., 90., 72.])
        rim = dict(cluster_id=1, status='supported_enclosed_translation', geometry='fitted_habit', center_A=[40, 88, 36],
                   vector_sixths=[6, 0, 0], habit=dict(center_A=[40, 88, 36], normal=[1, 0, 0], major_axis=[0, 1, 0],
                                                       semi_axes_A=[24., 20.]))
        def branch(P, b, i):
            P = np.asarray(P, float)
            return dict(family='basal_partial', cluster_id=1, points=P.tolist(), burgers_vector=list(b), scan_axis=1, line_id=i,
                        field_verification=dict(status='supported', stretches=[dict(first_index=0, last_index=len(P) - 1)]))
        y = np.linspace(80, 96, 9)
        long = np.column_stack([35.5 + 0 * y, y, 55 + 0 * y])
        short = [[44.5, 88., 55.], [44.5, 0., 55.]]          # 2 A long, stored across the y face
        p1, p2 = [a / 2, a / 2 / 3 ** .5, 0], [a / 2, -a / 2 / 3 ** .5, 0]
        analysis = dict(basal_parent_winding=dict(rims=[rim]), branches=[branch(long, p1, 0), branch(short, p2, 1)])
        corroborate(analysis, dict(objects=[]), box, a, c)
        # only the ~2 A where the lines run side by side can pair: shorter than 2a, so nothing is supported
        self.assertEqual([b['corroboration']['status'] for b in analysis['branches']], ['unresolved', 'unresolved'])

    def test_a_line_found_by_two_scan_axes_is_kept_once(self):
        from savi.hcp_native_partials import _count_once
        box = np.array([80., 90., 72.])
        def track(P, axis, b=(0, 0, 2.58), kind='c/2'):
            P = np.asarray(P, float); n = len(P)
            return dict(points=P.tolist(), axis=axis, b=list(b), kind=kind, span_A=1., direct_vectors_sixths=[[i] for i in range(n)],
                        amplitude_min=list(range(n)), step_max=list(range(n)), radii_a=[1.25] * n, support_distance_A=[0.] * n)
        s = np.linspace(0, 20, 21)
        line30 = np.column_stack([10 + s * np.cos(np.pi / 6), 10 + s * np.sin(np.pi / 6), 30 + 0 * s])
        # a 30-degree line found by both scans: the x scan is better aligned and keeps it all
        out, n = _count_once([track(line30, 0), track(line30, 1)], box, lambda t: t['kind'])
        self.assertEqual(([t['axis'] for t in out], n), ([0], 21))
        # a 45-degree line: a tie, the lower axis keeps it
        line45 = np.column_stack([10 + s, 10 + s, 30 + 0 * s]) / 2 ** .5 + [3, 3, 9]
        out, _ = _count_once([track(line45, 1), track(line45, 0)], box, lambda t: t['kind'])
        self.assertEqual([t['axis'] for t in out], [0])
        # the y track extends past the shared stretch: it keeps its own run, every per-point array sliced alike
        longer = np.vstack([line30, line30[-1] + np.column_stack([0 * s[1:], s[1:], 0 * s[1:]])])
        out, _ = _count_once([track(line30, 0), track(longer, 1)], box, lambda t: t['kind'])
        y = [t for t in out if t['axis'] == 1][0]
        self.assertEqual(len(y['points']), len(y['direct_vectors_sixths']))
        self.assertEqual(y['counted_once']['kept'][1], len(longer) - 1)
        self.assertTrue(np.allclose(y['points'][-1], longer[-1]))
        # the same line stored with the opposite vector sign (opposite sense) is the same line: kept once
        out, n = _count_once([track(line30, 0), track(line30, 1, b=(0, 0, -2.58))], box, lambda t: t['kind'])
        self.assertEqual(([t['axis'] for t in out], n), ([0], 21))
        # distinct traces of the same vector are never trimmed: a perpendicular crossing, and oblique near-passes
        # at 20 and 10 degrees (one across the periodic face), which come within 1.5 A only near the crossing point
        c0 = np.array([40., 45., 30.]); u = np.linspace(-10, 10, 21)
        x_line = c0 + np.column_stack([u, 0 * u, 0 * u])
        for ang, shift in ((90, 0.), (20, 0.), (10, 0.), (10, 40.)):
            a = np.radians(ang); other = c0 + np.column_stack([u * np.cos(a), u * np.sin(a), 0 * u])
            P0, P1 = x_line + [shift, 0, 0], other + [shift, 0, 0]
            P0[:, 0] %= box[0]; P1[:, 0] %= box[0]
            out, n = _count_once([track(P0, 0), track(P1, 1)], box, lambda t: t['kind'])
            self.assertEqual((len(out), n), (2, 0), f'{ang} degrees, shift {shift}')
        # a copy across the periodic face, staggered along the line by the other scan's grid (0.3 A) and 0.2 A
        # across it, is one line: kept once
        wrapped = x_line + [40, 0, 0]; wrapped[:, 0] %= box[0]
        copy = x_line + [40.3, .2, 0]; copy[:, 0] %= box[0]
        out, n = _count_once([track(wrapped, 0), track(copy, 1)], box, lambda t: t['kind'])
        self.assertEqual(([t['axis'] for t in out], n), ([0], 21))
        # input order is not a measurement: two traces of one curved arc, sampled at 1.0 and 0.7 A by the two
        # scans and offset along the line, plus a third same-vector track crossing them, give the same kept
        # geometry and the same source ownership in every input order
        th1 = np.arange(0, np.pi / 2, 1.0 / 25); th2 = np.arange(.013, np.pi / 2, .7 / 25)
        arc1 = np.column_stack([40 + 25 * np.cos(th1), 45 + 25 * np.sin(th1), 30 + 0 * th1])
        arc2 = np.column_stack([40 + 25 * np.cos(th2), 45 + 25 * np.sin(th2), 30 + 0 * th2]) + [0, 0, .1]
        cross = np.column_stack([40 + 25 * np.cos(np.pi / 4) + 0 * u, 45 + 25 * np.sin(np.pi / 4) + u, 30 + 0 * u])
        base = [dict(track(arc1, 0), tag='x-arc'), dict(track(arc2, 1), tag='y-arc'), dict(track(cross, 1), tag='y-cross')]
        def kept(order):
            out, n = _count_once(order, box, lambda t: t['kind'])
            return n, sorted((t['tag'], tuple(np.round(np.asarray(t['points']), 6).ravel())) for t in out)
        ref = kept(base)
        self.assertGreater(ref[0], 0)
        for perm in ([2, 1, 0], [1, 0, 2], [1, 2, 0], [0, 2, 1]):
            self.assertEqual(kept([base[i] for i in perm]), ref)
        self.assertIn('y-cross', [k for k, _ in ref[1]])
        # a different vector, a different family or another place: both kept
        for other in (track(line30, 1, b=(1.6, .9, 2.58)), track(line30, 1, kind='c/2+p'), track(line30 + [0, 0, 5], 1)):
            out, n = _count_once([track(line30, 0), other], box, lambda t: t['kind'])
            self.assertEqual((len(out), n), (2, 0))

    @staticmethod
    def _track(P, axis, b=(0, 0, 2.58), kind='c/2', **kw):
        P = np.asarray(P, float); n = len(P)
        return dict(points=P.tolist(), axis=axis, b=list(b), kind=kind, span_A=1., direct_vectors_sixths=[[i] for i in range(n)],
                    amplitude_min=list(range(n)), step_max=list(range(n)), radii_a=[1.25] * n, support_distance_A=[0.] * n, **kw)

    def test_given_up_stretch_names_each_partner(self):
        from savi.hcp_native_partials import _count_once
        box = np.array([80., 90., 72.])
        s = np.linspace(0, 20, 21)
        line30 = np.column_stack([10 + s * np.cos(np.pi / 6), 10 + s * np.sin(np.pi / 6), 30 + 0 * s])
        longer = np.vstack([line30, line30[-1] + np.column_stack([0 * s[1:], s[1:], 0 * s[1:]])])
        # the y track's 30-degree stretch is traced by two x tracks in turn: one contiguous given-up stretch,
        # split where the owner changes; a point both partners trace names both. Owners index the input list.
        def given(B, C, order):
            base = [dict(B, tag='B'), dict(C, tag='C'), self._track(longer, 1, tag='A')]
            cands = [base[i] for i in order]
            out, n = _count_once(cands, box, lambda t: t['kind'])
            a = [t for t in out if t['tag'] == 'A']
            self.assertEqual((n, len(a), a[0]['counted_once']['kept']), (20, 1, [20, 40]))
            return [(g['first'], g['last'], sorted(cands[o]['tag'] for o in g['owners'])) for g in a[0]['counted_once']['given_up']]
        B, C = self._track(line30[:11], 0), self._track(line30[10:], 0)       # share point 10
        for order in ([0, 1, 2], [2, 1, 0], [1, 2, 0]):
            self.assertEqual(given(B, C, order), [(0, 9, ['B']), (10, 10, ['B', 'C']), (11, 19, ['C'])])
        # without a shared point: two intervals, one per partner
        self.assertEqual(given(B, self._track(line30[11:], 0), [0, 1, 2]), [(0, 10, ['B']), (11, 19, ['C'])])

    def test_trimmed_pieces_keep_their_provenance_in_the_record(self):
        import json
        from savi.hcp_native_partials import analyze_native_partials
        box = np.array([80., 90., 72.]); unit = [3.234, 5.6015, 5.1677]
        s = np.linspace(0, 20, 21)
        line30 = np.column_stack([10 + s * np.cos(np.pi / 6), 10 + s * np.sin(np.pi / 6), 30 + 0 * s])
        longer = np.vstack([line30, line30[-1] + np.column_stack([0 * s[1:], s[1:], 0 * s[1:]])])
        def cand(P, axis):
            t = self._track(P, axis, b=(0, 0, unit[2] / 2), w=[0, 0, 0, 0, 0, 3], acceptance='field_measured', cluster=1)
            t['direct_vectors_sixths'] = [[[0, 0, 3]] * 4 for _ in P]
            return t
        empty = dict(candidates=[], records_per_setting=[])
        field = dict(status='evaluated', lengths=box.tolist(), box_min=[0., 0., 0.], unit=unit, mode='windows', windows=[],
                     iterations=1, box_grid_points=1, phase_grid_points_evaluated=4, prismatic_grid_points_evaluated=0,
                     margin_A=0., timing={}, seconds=0., basal=empty,
                     axial=dict(candidates=[cand(line30, 0), cand(longer, 1)], records_per_setting=[]),
                     prismatic=dict(tracks=[], stable_tracks=0, variants=[]), basal_stacking=dict(patches=[]))
        # the regular entry point, then what a saved record holds
        result = json.loads(json.dumps(analyze_native_partials({}, field)))
        half = [b for b in result['branches'] if b['family'] == 'c/2']
        self.assertEqual([b['scan_axis'] for b in half], [0, 1])
        self.assertNotIn('counted_once', half[0])
        prov = half[1]['counted_once']
        self.assertEqual((prov['source_track'], prov['kept'], prov['given_up']),
                         (1, [20, 40], [dict(first=0, last=19, owners=[0])]))
        pre = result['accepted_tracks_pre_trim']['axial'][prov['source_track']]
        self.assertTrue(np.allclose(np.asarray(pre['points'])[20:], half[1]['points']))
        self.assertEqual(result['counted_once']['axial_points_given_up'], 20)

    def test_not_a_basal_disc(self):
        r = _parent_winding(record(None, basal_disc=False))['rims'][0]
        self.assertEqual((r['status'], r['reason']), ('unresolved', 'not_a_basal_disc'))
        r = _parent_winding(record([-6, 0, 0], normal=(-1, 0, 0), basal_disc=False))['rims'][0]
        self.assertEqual((r['family'], r['basal_reason']), ('a', 'not_a_basal_disc'))


if __name__ == '__main__':
    unittest.main()
