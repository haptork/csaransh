"""Three fault sheets joined by resolved stair-rods around one apex (savi.fcc_fault_structures)."""
import copy
import unittest

import numpy as np

from savi.rim_fault import _junctions
from savi.fcc_fault_structures import three_face_structures

A = 3.615
NN, D111 = A / np.sqrt(2), A / np.sqrt(3)
CONST = dict(a=A, nn=NN, d111=D111, e=A / (2 * np.sqrt(6)), bp=A / np.sqrt(6), half_b=A / (2 * np.sqrt(2)),
             site_area=np.sqrt(3) * A * A / 4, row=A * np.sqrt(6) / 4)
BOX = np.array([200.0, 200.0, 200.0])
APEX = np.array([100.0, 100.0, 100.0])
# Thompson tetrahedron with apex D: the faces through D and the edge directions DA, DB, DC
EDGE = {k: np.array(v, float) / np.sqrt(2) for k, v in dict(A=(0, 1, 1), B=(1, 0, 1), C=(1, 1, 0)).items()}
FACES = dict(a=((-1, 1, 1), 'BC', (2, 1, 1)), b=((1, -1, 1), 'AC', (1, 2, 1)), c=((1, 1, -1), 'AB', (1, 1, 2)))


def faces(apex=APEX, rows=4, amp=None, keys='abc'):
    """Strips on the faces through the apex, each filling the sector between its two edges: bond
    midpoints at half-integer steps along both edges, out to `rows` steps from the apex."""
    amp = amp or {}
    out = []
    for k, key in enumerate(keys):
        plane, (e1, e2), J = FACES[key]
        P = np.array([apex + (u + 0.5) * NN * EDGE[e1] + (v + 0.5) * NN * EDGE[e2]
                      for u in range(rows) for v in range(rows - u) for _ in range(3)])
        sd = dict(plane=list(plane), state='strip', _P=P, _jt=np.full(len(P), amp.get(key, 1.0)), _J6=np.array(J))
        out.append((('strip', k), 0, sd, np.zeros(3)))
    return out


def defects(apex=APEX):
    """Six vacancies on a layer just past the faces, one interstitial far away, one dead pair."""
    axis = np.ones(3) / np.sqrt(3)
    base = apex + 5.0 * D111 * axis
    rows = [[*(base + 0.4 * NN * (i * EDGE['A'] - k * EDGE['B'])) % BOX, 0, 0, 1] for i in range(3) for k in range(2)]
    rows.append([*(apex + 40.0), 1, 0, 1])
    rows.append([*(base % BOX), 0, 0, 0])            # recombined: not a surviving vacancy
    return rows


class ThreeFaces(unittest.TestCase):
    def structures(self, entries, coords=None):
        junctions = _junctions(entries, CONST, BOX)
        for j in junctions:
            j.setdefault('kind', 'meeting')
        return junctions, three_face_structures(junctions, entries, CONST, BOX, coords)

    def test_three_faces_and_three_stair_rods_are_one_structure(self):
        junctions, (s,) = self.structures(faces(), defects())
        self.assertEqual(sorted((j['type'], j['state']) for j in junctions), [('1/6<110>', 'junction')] * 3)
        self.assertEqual((s['kind'], sorted(s['sheets']), sorted(s['lines'])), ('three_face', [('strip', k) for k in range(3)], [0, 1, 2]))
        np.testing.assert_allclose(s['apex'], APEX, atol=1e-9)
        self.assertEqual(s['axis'], [1, 1, 1])
        # the outermost bonds of each face are four steps from the apex along its edges, and one
        # step along an edge is one {111} layer down the axis
        np.testing.assert_allclose(s['face_reach_layers'], [4.0] * 3, atol=1e-9)
        self.assertAlmostEqual(s['height_layers'], 4.0)
        self.assertAlmostEqual(s['predicted_base']['edge_nn'], 4.0)
        corners = np.array(s['predicted_base']['corners'])
        np.testing.assert_allclose((corners - APEX) @ np.ones(3) / np.sqrt(3) / D111, [4.0] * 3, atol=1e-9)
        expected = np.array([APEX + 4.0 * NN * EDGE[name] for name in 'ABC'])   # each corner lies on an edge from the apex
        np.testing.assert_allclose(sorted(corners.round(9).tolist()), sorted(expected.round(9).tolist()), atol=1e-8)
        self.assertEqual((s['vacancies'], s['interstitials']), (6, 0))
        self.assertEqual(s['fault_bonds'], 90)

    def test_sites_exactly_on_the_bounds_are_counted_whatever_the_last_bits(self):
        # Lattice sites lie at whole and half layers from the apex and the faces, so the bounds of the
        # count sit on sites: one exactly half a layer outside a face and one exactly two layers past
        # the reach of the faces are both counted, with last-bit noise in every position and in a
        # cell whose lattice differs from the nominal one by ten parts per million either way.
        axis = np.ones(3) / np.sqrt(3)
        normal = np.array(FACES['a'][0], float) / np.sqrt(3)
        inside = APEX + 3.0 * D111 * axis
        depth = (inside - APEX) @ normal
        on_face_bound = inside - normal * (depth + np.sign(depth) * 0.5 * D111)
        on_height_bound = APEX + 6.0 * D111 * axis
        past_face_bound = inside - normal * (depth + np.sign(depth) * 0.6 * D111)
        counts = set()
        for scale, noise in ((1.0, 0.0), (1.0, 1.0), (1.0, 3.0), (1.0 + 1e-5, 0.0), (1.0 - 1e-5, 0.0)):
            move = lambda P: ((np.asarray(P, float) + noise * BOX) - noise * BOX) * scale
            entries = [(key, i, dict(sd, _P=move(sd['_P'])), b) for key, i, sd, b in faces()]
            rows = defects() + [[*on_face_bound, 0, 0, 1], [*on_height_bound, 0, 0, 1], [*past_face_bound, 0, 0, 1]]
            rows = [[*move(r[:3]), *r[3:]] for r in rows]
            junctions = _junctions(entries, CONST, BOX * scale)
            for j in junctions:
                j.setdefault('kind', 'meeting')
            s, = three_face_structures(junctions, entries, CONST, BOX * scale, rows)
            counts.add((s['vacancies'], s['interstitials']))
        self.assertEqual(counts, {(8, 0)})

    def test_without_defect_positions_no_counts_are_invented(self):
        _, (s,) = self.structures(faces())
        self.assertNotIn('vacancies', s)
        self.assertNotIn('interstitials', s)

    def test_a_line_that_is_not_resolved_leaves_no_structure(self):
        # face b carries 0.3 of a step on every bond: its two lines are not resolved lines
        junctions, found = self.structures(faces(amp=dict(b=0.3)), defects())
        self.assertEqual(sum(j['state'] == 'junction' for j in junctions), 1)
        self.assertEqual(found, [])

    def test_two_faces_are_not_a_structure(self):
        self.assertEqual(self.structures(faces(keys='ab'))[1], [])

    def test_a_further_sheet_attached_is_another_object(self):
        # a strip on the fourth plane (111) that meets face c along the base edge AB
        entries = faces()
        along = (EDGE['C'] - EDGE['B']) / np.linalg.norm(EDGE['C'] - EDGE['B'])
        across = np.cross(np.ones(3) / np.sqrt(3), along)
        P = np.array([APEX + 4.0 * NN * EDGE['B'] + (t + 0.5) * NN * along + (0.43 + 0.866 * r) * NN * across
                      for t in range(4) for r in range(2) for _ in range(3)])
        entries.append((('strip', 3), 0, dict(plane=[1, 1, 1], state='strip', _P=P, _jt=np.ones(len(P)), _J6=np.array([1, 1, -2])), np.zeros(3)))
        junctions, found = self.structures(entries)
        self.assertEqual(len([j for j in junctions if j['state'] in ('junction', 'inferred', 'provisional')]), 4)
        self.assertEqual(found, [])

    def test_a_side_of_a_loop_is_not_a_free_face(self):
        entries = faces()
        entries[0] = (('7', 0),) + entries[0][1:]
        self.assertEqual(self.structures(entries)[1], [])

    def test_bonds_of_one_face_wrap_across_the_boundary(self):
        original = faces(rows=6)
        lines, (expected,) = self.structures(original, defects())
        for shift in (np.array([-109.0275, 0, 0]), np.array([-109.0275] * 3)):
            with self.subTest(shift=shift.tolist()):
                entries = [(k, i, dict(sd, _P=(sd['_P'] + shift) % BOX), b)
                           for k, i, sd, b in original]
                self.assertGreater(np.ptp(entries[0][2]['_P'][:, 0]), BOX[0] / 2)
                coords = [[*((np.array(row[:3]) + shift) % BOX), *row[3:]] for row in defects()]
                # Exercise both the plane fit given known edges and the junction finder itself.
                from_edges = three_face_structures(lines, entries, CONST, BOX, coords)
                replay_lines, from_bonds = self.structures(entries, coords)
                self.assertEqual([(j['type'], j['state']) for j in replay_lines],
                                 [(j['type'], j['state']) for j in lines])
                for result in (from_edges, from_bonds):
                    self.assertEqual(len(result), 1)
                    actual = result[0]
                    for key in ('sheets', 'lines', 'axis', 'fault_bonds', 'vacancies', 'interstitials'):
                        self.assertEqual(actual[key], expected[key])
                    np.testing.assert_allclose(actual['face_reach_layers'], expected['face_reach_layers'])
                    self.assertAlmostEqual(actual['height_layers'], expected['height_layers'])
                    self.assertAlmostEqual(actual['predicted_base']['edge_nn'], expected['predicted_base']['edge_nn'])
                    for key in ('apex', 'predicted_base'):
                        a, b = actual[key], expected[key]
                        if key == 'predicted_base':
                            a, b = a['corners'], b['corners']
                        delta = np.asarray(a) - np.asarray(b) - shift
                        np.testing.assert_allclose(delta - BOX * np.rint(delta / BOX), 0, atol=1e-9)

    def test_faces_stored_in_different_periodic_images(self):
        entries = faces()
        for (key, _, sd, _), shift in zip(entries, ([0, 0, 0], [BOX[0], 0, 0], [0, -BOX[1], BOX[2]])):
            sd['_P'] = sd['_P'] + np.array(shift)
        _, (s,) = self.structures(entries, defects())
        np.testing.assert_allclose((np.array(s['apex']) - APEX + BOX / 2) % BOX - BOX / 2, 0, atol=1e-9)
        self.assertEqual((s['vacancies'], s['interstitials']), (6, 0))
        self.assertAlmostEqual(s['height_layers'], 4.0)


if __name__ == '__main__':
    unittest.main()


def base_layer(layers, n=6):
    """n surviving vacancies on the {111} layer `layers` layers below the apex, one nn apart in it."""
    axis = np.ones(3) / np.sqrt(3)
    u, w = (EDGE['A'] - EDGE['B']), (EDGE['A'] + EDGE['B'] - 2 * EDGE['C']) / np.sqrt(3)
    base = APEX + layers * D111 * axis
    return [[*(base + NN * (i * u + k * w)), 0, 0, 1] for i in (-1, 0, 1) for k in (0, 1)][:n]


class Closure(unittest.TestCase):
    """The fourth face of a three-face structure, measured: a closed stacking-fault tetrahedron."""

    def structure(self, entries, coords=None, extra=()):
        junctions = _junctions(entries, CONST, BOX)
        for j in junctions:
            j.setdefault('kind', 'meeting')
        s, = three_face_structures(junctions, list(entries) + list(extra), CONST, BOX, coords)
        return s

    def test_a_vacancy_layer_past_the_faces_closes_the_tetrahedron(self):
        s = self.structure(faces(), base_layer(5.0))
        cl = s['closure']
        self.assertEqual((cl['state'], cl['frank_a6'], cl['base']['source']), ('closed', [2, 2, 2], 'vacancy_layer'))
        self.assertAlmostEqual(cl['base']['height_layers'], 5.0)
        self.assertEqual(cl['base']['vacancies'], 6)
        base = [e for e in cl['edges'] if e['kind'] == 'base']
        upper = [e for e in cl['edges'] if e['kind'] == 'upper']
        self.assertEqual((len(base), len(upper)), (3, 3))
        self.assertEqual({e['type'] for e in cl['edges']}, {'1/6<110>'})
        # each base edge is b_F minus the partial of its face, and lies on the base layer
        for e in base:
            v = np.array(FACES['abc'[e['face']]][2])
            np.testing.assert_array_equal(np.add(e['burgers_a6'], v), [2, 2, 2])
            np.testing.assert_allclose((np.array(e['points']) - APEX) @ np.ones(3) / np.sqrt(3) / D111, [5.0, 5.0], atol=1e-9)
            self.assertAlmostEqual(e['length'], 5.0 * NN)          # one step along an edge is one layer down
        self.assertEqual(len(cl['vertices']), 4)

    def test_the_base_is_read_locally(self):
        # (from the reviewer) a denser vacancy layer further out does not hide the base next to the
        # faces; it is only noted
        far = base_layer(8.0)
        far.append([*(np.array(far[-1][:3]) + NN * (EDGE['A'] - EDGE['B'])), 0, 0, 1])
        self.assertEqual(self.structure(faces(), far)['closure']['state'], 'open')
        cl = self.structure(faces(), base_layer(5.0) + far)['closure']
        self.assertEqual((cl['state'], cl['base']['height_layers'], cl['base']['vacancies']), ('closed', 5.0, 6))
        self.assertEqual(cl['base']['denser_layers_outside'], [dict(height_layers=8.0, vacancies=7)])

    def test_patches_on_two_layers_give_the_nearer_base_not_their_mean(self):
        axis = np.ones(3) / np.sqrt(3)

        def patch(k, height):
            centre = APEX + height * D111 * axis + 0.3 * NN * (EDGE['A'] + EDGE['B'] - 2 * EDGE['C'])
            P = np.array([centre + 0.3 * NN * (i * EDGE['A'] - j * EDGE['B']) for i in range(2) for j in range(2) for _ in range(3)])
            return (('patch', k), 0, dict(plane=[1, 1, 1], state='patch', _P=P, _jt=np.ones(len(P)), _J6=np.array([1, 1, -2])), np.zeros(3))
        cl = self.structure(faces(), None, [patch(9, 5.5), patch(10, 6.5)])['closure']
        self.assertEqual((cl['state'], cl['base']['height_layers'], cl['base']['patches']), ('closed', 5.0, [9]))
        self.assertEqual(cl['base']['other_patch_layers'], [dict(patch=10, height_layers=6.0)])

    def test_without_a_measured_base_the_structure_stays_open(self):
        self.assertEqual(self.structure(faces())['closure']['state'], 'open')
        self.assertEqual(self.structure(faces())['closure']['reason'], 'no_measured_base')
        # vacancies among the faces, or far past them, or too few, are no base
        for rows in (base_layer(2.0), base_layer(8.0), base_layer(5.0, n=5), defects()):
            self.assertEqual(self.structure(faces(), rows)['closure']['state'], 'open')

    def test_partials_of_no_single_frank_vector_do_not_close(self):
        # face a carries the other sense: a - b and a - c are no longer stair-rods of one b_F
        entries = faces()
        entries[0][2]['_J6'] = -entries[0][2]['_J6']
        junctions = _junctions(entries, CONST, BOX)
        for j in junctions:
            j.setdefault('kind', 'meeting')
        found = three_face_structures(junctions, entries, CONST, BOX, base_layer(5.0))
        self.assertTrue(all(s['closure']['state'] == 'open' for s in found))

    def test_a_fault_patch_on_the_fourth_plane_is_a_measured_base(self):
        axis = np.ones(3) / np.sqrt(3)
        centre = APEX + 5.5 * D111 * axis + 0.3 * NN * (EDGE['A'] + EDGE['B'] - 2 * EDGE['C'])
        P = np.array([centre + 0.3 * NN * (i * EDGE['A'] - k * EDGE['B']) for i in range(2) for k in range(2) for _ in range(3)])
        patch = (('patch', 9), 0, dict(plane=[1, 1, 1], state='patch', _P=P, _jt=np.ones(len(P)), _J6=np.array([1, 1, -2])), np.zeros(3))
        cl = self.structure(faces(), None, [patch])['closure']
        self.assertEqual((cl['state'], cl['base']['source'], cl['base']['patches']), ('closed', 'fault_patch', [9]))
        self.assertAlmostEqual(cl['base']['height_layers'], 5.0)


class ClosureStage(unittest.TestCase):
    """The rim stage turns a closed structure into a tetrahedron: its faces carry no Shockley line."""

    def test_faces_and_base_edges_of_a_closed_structure(self):
        from unittest.mock import patch
        import savi.fcc_fault_structures as fs
        from savi.rim_fault import attach_rim_fault_content
        entries = faces()
        junctions = _junctions(entries, CONST, BOX)
        for j in junctions:
            j.setdefault('kind', 'meeting')
        s, = three_face_structures(junctions, entries, CONST, BOX, base_layer(5.0))
        s = dict(s, sheets=[('patch', 0), ('patch', 1), ('patch', 2)])
        s['closure']['base']['patches'] = [3]
        twin = dict(s, fault_bonds=s['fault_bonds'] - 1, closure=dict(s['closure'], base=dict(s['closure']['base'], patches=[4])),
                    sheets=[('patch', 5), ('patch', 1), ('patch', 2)])
        loops = [dict(burgers_type='1/6<112>', fault=dict(patch_index=k), points=np.zeros((3, 3)), length=10.0) for k in range(7)]
        c = dict(structure='fcc', lat_param=A, box=BOX.tolist(), loops={'shockley': loops},
                 fault_jumps=[[150.0, 150.0, 150.0, 1, 1, 0, 0.0, 0.0, 0.0]],
                 shockley_faults=[dict(patch_index=k, role='free_loop', plane=[1, 1, 1], variant=[1, 1, -2], parent=None)
                                  for k in range(7)])
        with patch.object(fs, 'three_face_structures', lambda *a, **k: copy.deepcopy([twin, s])):
            summ = attach_rim_fault_content(c)
        tet, = c['fault_tetrahedra']
        self.assertEqual((tet['source'], tet['state'], tet['structure']), ('three_face', 'closed', 1))
        self.assertEqual(tet['face_patches'], [0, 1, 2, 3, 4, 5])
        self.assertEqual(c['fault_structures'][0]['closure']['state'], 'same_object')
        self.assertEqual([f['role'] for f in c['shockley_faults']], ['tetrahedron_face'] * 6 + ['free_loop'])
        self.assertEqual([bool(lp.get('composite_child')) for lp in loops], [True] * 6 + [False])
        # its six edges are counted once each, as edges of the tetrahedron
        edges = [j for j in c['rim_junctions'] if j.get('kind') == 'tetrahedron_edge']
        self.assertEqual(sorted(j['edge'] for j in edges), ['base'] * 3 + ['upper'] * 3)
        # no measured line lies along these edges in this staged record: support 0, and still six
        # junctions with the full model length (support is a reading, not a gate)
        self.assertEqual({j['supported_fraction'] for j in edges}, {0.0})
        self.assertEqual(summ['junctions'], {'1/6<110>': 6})
        self.assertAlmostEqual(summ['junction_length']['1/6<110>'], 6 * 5.0 * NN)
        te = summ['tetrahedron_edges']['1/6<110>']
        self.assertEqual((te['edges'], te['near_measured_length']), (6, 0.0))
        self.assertAlmostEqual(te['remainder'], 6 * 5.0 * NN)
        self.assertEqual(summ['tetrahedra'], 1)
        # two records whose bases are coplanar but share no site are two objects (from the reviewer)
        apart = dict(s, fault_bonds=s['fault_bonds'] - 1,
                     closure=dict(s['closure'], base=dict(s['closure']['base'], patches=[4],
                                  site_positions=(np.asarray(s['closure']['base']['site_positions']) + 40.0).tolist())),
                     sheets=[('patch', 5), ('patch', 1), ('patch', 2)])
        c2 = dict(structure='fcc', lat_param=A, box=BOX.tolist(), loops={'shockley': copy.deepcopy(loops)},
                  fault_jumps=[[150.0, 150.0, 150.0, 1, 1, 0, 0.0, 0.0, 0.0]],
                  shockley_faults=[dict(patch_index=k, role='free_loop', plane=[1, 1, 1], variant=[1, 1, -2], parent=None)
                                   for k in range(7)])
        with patch.object(fs, 'three_face_structures', lambda *a, **k: copy.deepcopy([apart, s])):
            attach_rim_fault_content(c2)
        self.assertEqual(len(c2['fault_tetrahedra']), 2)
        self.assertEqual([st['closure']['state'] for st in c2['fault_structures']], ['closed', 'closed'])
        # the stage can run again on its own output
        with patch.object(fs, 'three_face_structures', lambda *a, **k: copy.deepcopy([twin, s])):
            attach_rim_fault_content(c)
        self.assertEqual([f['role'] for f in c['shockley_faults']], ['tetrahedron_face'] * 6 + ['free_loop'])
        self.assertEqual(len(c['fault_tetrahedra']), 1)


class FacesInPieces(unittest.TestCase):
    """A tetrahedron whose faces were read as several patches each (plane_face_structures)."""

    def pieces(self, shift_layer=None):
        """Each face of `faces(rows=6)` cut in two patches across its sector; the second piece of
        each face carries a lattice-equivalent form of the partial (it differs by a 1/2<110>)."""
        other = dict(a=(-1, -2, 1), b=(-2, -1, 1), c=(-2, 1, -1))
        out = []
        for k, (key, idx, sd, b) in enumerate(faces(rows=6)):
            P = sd['_P']
            name = 'abc'[k]
            plane = np.array(FACES[name][0], float) / np.sqrt(3)
            u = (P - APEX) @ EDGE[FACES[name][1][0]]
            cut = u < np.median(u)
            for m, part in enumerate((cut, ~cut)):
                Q = P[part].copy()
                if shift_layer == name and m == 1:
                    Q = Q + 2 * D111 * plane                     # the second piece two layers off its face
                J = np.array(FACES[name][2] if m == 0 else other[name])
                out.append((('patch', 2 * k + m), 0, dict(plane=list(FACES[name][0]), state='patch', _P=Q,
                                                          _jt=np.ones(len(Q)), _J6=J), np.zeros(3)))
        return out

    def test_faces_in_pieces_close_on_a_measured_base(self):
        from savi.fcc_fault_structures import plane_face_structures
        s, = plane_face_structures(self.pieces(), set(), base_layer(7.0), CONST, BOX)
        self.assertEqual((s['kind'], s['closure']['state'], s['closure']['base']['source']), ('plane_faces', 'closed', 'vacancy_layer'))
        self.assertEqual(sorted(len(f) for f in s['faces']), [2, 2, 2])
        self.assertEqual(s['closure']['frank_a6'], [2, 2, 2])
        self.assertEqual({e['type'] for e in s['closure']['edges']}, {'1/6<110>'})
        np.testing.assert_allclose(s['apex'], APEX, atol=1e-6)

    def test_a_patch_on_another_layer_is_no_part_of_a_face(self):
        from savi.fcc_fault_structures import plane_face_structures
        # the half of face b that stays on its layer closes it; the half two layers off belongs to something else
        s, = plane_face_structures(self.pieces(shift_layer='b'), set(), base_layer(7.0), CONST, BOX)
        self.assertEqual(sorted(len(f) for f in s['faces']), [1, 2, 2])
        self.assertNotIn(('patch', 3), [k for f in s['faces'] for k in f])
        # with a few bonds left on its layer the face is open, and so is the object
        few = self.pieces(shift_layer='b')
        few[2][2].update(_P=few[2][2]['_P'][:4], _jt=np.ones(4))
        self.assertEqual(plane_face_structures(few, set(), base_layer(7.0), CONST, BOX), [])

    def test_no_measured_base_is_no_tetrahedron(self):
        from savi.fcc_fault_structures import plane_face_structures
        self.assertEqual(plane_face_structures(self.pieces(), set(), None, CONST, BOX), [])
        # patches already in a structure are not read again
        taken = {(('patch', k), 0) for k in range(6)}
        self.assertEqual(plane_face_structures(self.pieces(), taken, base_layer(7.0), CONST, BOX), [])
