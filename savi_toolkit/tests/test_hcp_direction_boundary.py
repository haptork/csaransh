"""Fitted direction boundary of a basal HCP composite: a display annotation from the saved SIA axes."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from savi.hcp_direction_boundary import direction_boundary, half_step_interfaces, _table, _votes, _contact_runs, _interface_length, DOM_PAIR
from savi.parent_directions import hcp_table

A = 3.2340552785223102
TILT = math.radians(35.8)                                        # 1/6<20-23> from c


def cascade(azimuth_of, kappa=4.0, r_cells=5, seed=3, tilt=TILT, from_c=0.0):
    """A hexagonal basal disc of interstitial lines; azimuth_of(x, y) gives each axis's in-plane direction (deg)."""
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(-r_cells, r_cells + 1):
        for j in range(-r_cells, r_cells + 1):
            if abs(i + j) > r_cells:
                continue
            x, y = i * A + j * A / 2, j * A * math.sqrt(3) / 2
            az = math.radians(azimuth_of(x, y)) + rng.vonmises(0, kappa)
            t = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
            t *= rng.choice([-1, 1])                             # saved axes are undirected
            r = np.array([x, y, 50.0])
            # 'isVac' on a saved line is its triad alignment grade (0, 1, 2): lines of every grade are used
            lines.append(dict(eq=SimpleNamespace(r=r - t, r2=r + t, t=t), isVac=len(lines) % 3, defectCount=1))
    R = (r_cells + 0.6) * A
    rim = [[R * math.cos(a), R * math.sin(a), 50.0] for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    loop = dict(burgers_type='||#', points=rim, length=2 * math.pi * R,
                composite=dict(plane=dict(from_c_deg=from_c, normal=[0, 0, 1], origin=[0, 0, 50.0])))
    return dict(lines={'1': dict(lines=lines)}, loops={'1': [loop]}), loop


C = 1.598 * A
TAB = hcp_table(A, C)
H30, H90, H150, H210, H270, H330 = ('<20-23>_%d' % k for k in range(1, 7))   # half-step c/2+p at its azimuth


def field(reading_of, r_cells=6, seed=3, kappa=30.0, z_of=None, extra=()):
    """A basal disc of saved lines carrying snapped readings: reading_of(x, y, rng) names each line's variant."""
    rng = np.random.default_rng(seed)
    lines = []
    sites = [(i * A + j * A / 2, j * A * math.sqrt(3) / 2) for i in range(-r_cells, r_cells + 1)
             for j in range(-r_cells, r_cells + 1) if abs(i + j) <= r_cells]
    for x, y, *z in [s + (50.0,) for s in sites] + list(extra):
        nm = reading_of(x, y, rng)
        v = TAB.variants.get(nm, TAB.parents.get(nm))
        v = v / np.linalg.norm(v)
        az, tilt = math.atan2(v[1], v[0]) + rng.vonmises(0, kappa), math.acos(v[2])
        t = np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)]) * rng.choice([-1, 1])
        r = np.array([x, y, z[0] if z else 50.0])
        eq = SimpleNamespace(r=r - t, r2=r + t, t=t)
        lines.append(dict(eq=eq, isVac=0, defectCount=1, forceAlign=dict(eq=eq, err=(True, 0.1), matched_direction=nm)))
    R = (r_cells + 0.6) * A
    rim = [[R * math.cos(a), R * math.sin(a), 50.0] for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
    loop = dict(burgers_type='||#', points=rim, length=2 * math.pi * R, loop_index=0, orient=0,
                composite=dict(plane=dict(from_c_deg=0.0, normal=[0, 0, 1], origin=[0, 0, 50.0])))
    return dict(lines={'1': dict(lines=lines)}, loops={'1': [loop]}, lat_param=A, lat_c=C, structure='hcp'), loop


class DirectionBoundary(unittest.TestCase):
    def test_two_opposed_domains_give_a_boundary_near_the_division(self):
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0)
        b = direction_boundary(c, '1', loop)
        self.assertEqual(b['verdict'], 'boundary')
        (x0, y0, z0), (x1, y1, z1) = b['points']
        slope = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
        self.assertLess(min(slope, 180 - slope), 15)                                # near horizontal
        self.assertLess(abs((y0 + y1) / 2 - 5.0), 3.0)
        self.assertEqual(z0, 50.0)
        self.assertGreater(b['direction_change_deg'], 150)
        self.assertLess(b['step_over_linear'], 0.8)
        self.assertLessEqual(max(b['end_spread68']), 8.0)

    def test_it_is_an_annotation_without_a_vector_or_a_count(self):
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0)
        b = direction_boundary(c, '1', loop)
        self.assertIs(b['counted'], False)
        self.assertEqual(b['axes'], 91)                                            # every saved line, whatever its grade
        self.assertIsNone(b['burgers'])
        self.assertNotIn('b_measured', b)

    def test_one_direction_gives_no_boundary(self):
        for seed in range(4):
            c, loop = cascade(lambda x, y: 220.0, kappa=1.5, seed=seed)
            self.assertEqual(direction_boundary(c, '1', loop)['verdict'], 'no boundary')

    def test_the_result_is_reproducible(self):
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0, kappa=1.5)
        self.assertEqual(direction_boundary(c, '1', loop), direction_boundary(c, '1', loop))

    def test_scope_is_basal_composites_with_an_in_plane_field(self):
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0, from_c=30.0)
        self.assertIsNone(direction_boundary(c, '1', loop))                       # non-basal plane: not tested
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0)
        self.assertIsNone(direction_boundary(c, '1', dict(loop, burgers_type='<0001>')))   # an ordinary contour
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0, tilt=math.radians(5))
        b = direction_boundary(c, '1', loop)                                      # axes along c carry no in-plane field
        self.assertEqual(b['verdict'], 'not applicable')
        self.assertNotIn('points', b)

    def test_export_attaches_the_record_to_the_composite(self):
        from savi.cascade_to_json import extract_loops
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0)
        loop.update(loop_index=0, orient=0)
        out = extract_loops(dict(c, structure='hcp'))
        self.assertEqual(out[0]['composite']['directionBoundary']['verdict'], 'boundary')



class StepAcrossTheBoundary(unittest.TestCase):
    def test_half_steps_120_deg_apart_give_an_a_step_supported_along_the_division(self):
        c, loop = field(lambda x, y, rng: H90 if y > 0 else H330)
        b = direction_boundary(c, '1', loop)
        self.assertEqual(b['verdict'], 'boundary')
        st = b['step']
        self.assertEqual((st['family'], st['name'], st['azimuth_deg']), ('a', '1/3<11-20>', 120.0))
        self.assertAlmostEqual(float(np.linalg.norm(st['vector'])), A, places=3)
        self.assertEqual(st['vector'][2], 0.0)                                       # c/2 cancels
        self.assertEqual({s['half'] for s in st['sides']}, {H90, H330})
        self.assertGreater(st['supported']['length'], 0.6 * b['length'])
        self.assertIs(b['counted'], False)
        self.assertIsNone(b['burgers'])                                              # a step, not a circuit

    def test_half_steps_60_deg_apart_give_a_p_step(self):
        c, loop = field(lambda x, y, rng: H90 if y > 0 else H30)
        st = direction_boundary(c, '1', loop)['step']
        self.assertEqual((st['family'], st['name'], st['azimuth_deg']), ('p', '1/3<1-100>', 150.0))
        self.assertAlmostEqual(float(np.linalg.norm(st['vector'])), A / math.sqrt(3), places=3)

    def test_opposite_half_steps_are_no_single_line(self):
        c, loop = field(lambda x, y, rng: H30 if y > 0 else H210)
        st = direction_boundary(c, '1', loop)['step']
        self.assertIsNone(st['family'])
        self.assertIn('no single line', st['reason'])
        self.assertNotIn('supported', st)

    def test_support_stops_where_one_side_is_mixed(self):
        mixed = [H30, H90, H150, H210, H270, H330]
        c, loop = field(lambda x, y, rng: H90 if y > 0 else H330 if x > -MIXED_X else mixed[rng.integers(6)])
        b = direction_boundary(c, '1', loop)
        self.assertEqual(b['verdict'], 'boundary')
        sup = b['step']['supported']
        xs = sorted(p[0] for p in sup['points'])
        self.assertGreater(xs[0], -MIXED_X - 4.0)                                    # stops within a window of the mixed patch
        self.assertLess(sup['length'], 0.85 * b['length'])

    def test_a_zigzag_row_votes_half_for_each_of_its_half_steps(self):
        _tab, _a, _c, votes = _table(dict(lat_param=A, lat_c=C))
        self.assertEqual(dict(_votes(['<c+a>_5'], votes)), {H270: 0.5, H330: 0.5})      # (c+a) at 300 deg
        self.assertEqual(dict(_votes([H90, None, '<c>'], votes)), {H90: 1.0})

    def test_a_side_without_a_stable_reading_gives_no_step(self):
        c, loop = cascade(lambda x, y: 40.0 if y > 5.0 else 220.0)                    # no saved readings, no lattice
        st = direction_boundary(c, '1', loop)['step']
        self.assertIsNone(st['family'])


class HalfStepInterfaces(unittest.TestCase):
    def test_three_domains_give_an_a_and_a_p_interface(self):
        c, loop = field(lambda x, y, rng: H90 if y > 4 else H330 if y > -6 else H270)
        found = half_step_interfaces(c, '1', loop)
        got = sorted((q['family'], q['azimuth_deg'], tuple(sorted(q['halves']))) for q in found)
        self.assertEqual(got, [('a', 120.0, (H90, H330)), ('p', 30.0, (H270, H330))])
        for q in found:
            self.assertIs(q['counted'], False)
            self.assertLessEqual(q['p'], 0.01)
            self.assertGreater(q['length'], 4 * A)
            ends = np.array(q['points'])[:, 1]
            self.assertLess(abs(ends.mean() - (4 if q['family'] == 'a' else -6)), 3.0)

    def test_domains_stacked_a_layer_apart_have_no_interface(self):
        top = [(x, y, 50.0 + C) for x, y, _ in [(i * A + j * A / 2 + A / 2, j * A * math.sqrt(3) / 2, 0)
                                               for i in range(-4, 5) for j in range(-4, 5) if abs(i + j) <= 4]]
        c, loop = field(lambda x, y, rng: H90, extra=top)
        for ln, (x, y, z) in zip(c['lines']['1']['lines'][-len(top):], top):     # the upper sheet reads 330
            ln['forceAlign']['matched_direction'] = H330
        self.assertEqual(half_step_interfaces(c, '1', loop), [])

    def test_contacts_separated_by_a_gap_are_two_pieces_not_one_line(self):
        rng = np.random.default_rng(0)
        near = [np.array([x, 0.3 * rng.standard_normal(), 50.0]) for x in np.linspace(0, 4, 4)]
        far = [p + np.array([25.0, 0, 0]) for p in near]                     # two 4 A groups, 21 A apart
        M3 = np.array(near + far)
        runs = _contact_runs(M3, DOM_PAIR * A)
        self.assertEqual(sorted(len(r) for r in runs), [4, 4])
        for r in runs:
            self.assertLess(_interface_length(M3[r, :2])[0], 5.0)
        self.assertGreater(_interface_length(M3[:, :2])[0], 28.0)            # the span a single line would claim

    def test_one_domain_has_no_interface_and_scope_is_basal(self):
        c, loop = field(lambda x, y, rng: H90)
        self.assertEqual(half_step_interfaces(c, '1', loop), [])
        loop['composite']['plane']['from_c_deg'] = 30.0
        self.assertIsNone(half_step_interfaces(c, '1', loop))

    def test_export_attaches_the_interfaces_to_the_composite(self):
        from savi.cascade_to_json import extract_loops
        c, loop = field(lambda x, y, rng: H90 if y > 4 else H330 if y > -6 else H270)
        out = extract_loops(c)
        comp = out[0]['composite']
        self.assertEqual(sorted(q['family'] for q in comp['halfStepInterfaces']), ['a', 'p'])
        self.assertEqual(comp['directionBoundary']['step']['family'], 'a')


MIXED_X = 8.0


if __name__ == '__main__':
    unittest.main()
