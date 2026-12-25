"""Signed FCC disregistry, missing evidence, and periodic/cubic covariance."""
import itertools
import unittest
import numpy as np

from savi.fcc_rim_registry import _require_line_extent, _sample, qualify, support

A = 3.6
BOX = np.full(3, 15*A)
CENTER = BOX/2
AXIS = np.array([1., -1., 0.])/np.sqrt(2)
PLANES = np.array([[1, 1, 1], [1, 1, -1]])


def field(rays=(1, -1)):
    rows = []
    for ray, normal in zip(rays, PLANES):
        transverse = np.cross(AXIS, normal)/np.sqrt(3)
        mid = CENTER + ray*transverse*A*np.sqrt(6)/4
        for sign in (-1, 1):
            rows.append([*mid, *(normal*sign), 0.])
    return np.asarray(rows)


def sample(rows):
    return _sample(CENTER, AXIS, PLANES, rows, BOX, A)


class StackingRegistry(unittest.TestCase):
    def test_unique_signed_residual_and_symmetry(self):
        for rays, expected in [((1, -1), [0,0,-2]), ((1, 1), [1,1,0])]:
            for perm in itertools.permutations(range(3)):
                for signs in itertools.product((-1, 1), repeat=3):
                    rotation = np.eye(3, dtype=int)[list(perm)] * signs
                    if np.linalg.det(rotation) < 0:
                        continue
                    rows = field(rays)
                    rows[:, :3] = ((rows[:,:3]-CENTER)@rotation + .1) % BOX
                    rows[:, 3:6] = rows[:, 3:6]@rotation
                    rec = _sample(np.full(3,.1), AXIS@rotation, PLANES@rotation, rows[::-1], BOX, A)
                    np.testing.assert_equal(rec['burgers_a6'], expected@rotation)

    def test_abstain_on_competition_and_incomplete_signatures(self):
        rows = field()
        second_layer = rows[:2].copy()
        second_layer[:,:3] += PLANES[0]*A/3
        for data in (None, rows[:3], np.vstack((rows, field((-1, -1))[:2])),
                     np.vstack((rows, second_layer))):
            self.assertIsNone(sample(data)['burgers_a6'])

    def test_isolated_and_opposite_signed_stations_do_not_establish_extent(self):
        stations = [dict(burgers_a6=b) for b in ([0,0,2], [0,0,2], None, [0,0,2], [0,0,-2])]
        _require_line_extent(stations)
        self.assertEqual([s['burgers_a6'] for s in stations], [[0,0,2],[0,0,2],None,None,None])

    def test_historical_atom_crop_cannot_assign_a_vector(self):
        cascade = dict(fcc_rim_atom_field=dict(positions=[CENTER.tolist()]))
        lp = dict(loop_type='interstitial', orient_full=PLANES[0], glide_sides=dict(sides=[]))
        edge = dict(kind='frank_edge', loops=[('1',0)], sides=[dict(plane=PLANES[1])],
                    line_direction=AXIS.tolist(), points=[CENTER, CENTER+AXIS*A], length=A, burgers_a6=[1,1,0])
        j, = qualify(cascade, [('frank','1',0,lp,None,None)], [edge], BOX, A)
        self.assertIsNone(j['burgers_a6'])
        self.assertEqual(j['state'], 'unresolved')
        self.assertEqual(j['registry']['stations'][0]['reason'], 'registry_unavailable')
        self.assertNotIn('fcc_rim_atom_field', cascade)


def meeting(burgers, rays=(1, 1), strips=3, placed=(True, True)):
    """A junction record between two strips, named from their jumps, with its strips on the given sides."""
    sides = []
    for ray, normal, known in zip(rays, PLANES, placed):
        transverse = np.cross(AXIS, normal)/np.sqrt(3)
        sides.append(dict(plane=normal.tolist(),
                          strip_centroid=(CENTER + ray*transverse*A*np.sqrt(6)/2).tolist() if known else None))
    return dict(sides=sides, line_direction=[1, -1, 0], position=CENTER.tolist(), length=A, n_strips=strips,
                burgers_a6=list(burgers), type='named from the jumps', state='junction')


class SupportOnJumpNamedLines(unittest.TestCase):
    def note(self, edge, rows):
        before = {k: edge[k] for k in ('burgers_a6', 'type', 'state')}
        counts = support(dict(fcc_stacking_registry=np.asarray(rows).reshape(-1, 7).tolist()), [], [edge], BOX, A)
        self.assertEqual({k: edge[k] for k in before}, before)   # a note never changes the name
        return edge['stacking_support'], counts

    def test_same_vector_up_to_line_sense(self):
        for burgers in ([1, 1, 0], [-1, -1, 0]):
            note, counts = self.note(meeting(burgers), field((1, 1)))
            self.assertEqual((note['reading'], counts), ('same', {'same': 1}))
            self.assertEqual(note['stations_on_these_faults'], 1)

    def test_lattice_translation_is_the_same_class_and_another_class_differs(self):
        self.assertEqual(self.note(meeting([0, 3, 1], rays=(1, -1)), field((1, -1)))[0]['reading'], 'same_class')
        note, _ = self.note(meeting([0, 0, 2]), field((1, 1)))
        self.assertEqual((note['reading'], note['burgers_a6']), ('differs', [1, 1, 0]))

    def test_reading_on_the_other_side_belongs_to_other_strips(self):
        # the registry sees faults ending on (+, +); this record's second strip lies on the - side
        note, _ = self.note(meeting([0, 0, 2], rays=(1, -1)), field((1, 1)))
        self.assertEqual((note['reading'], note['stations_read'], note['stations_on_these_faults']),
                         ('other_strips', 1, 0))

    def test_patch_without_position_on_a_crowded_line_is_unattributed(self):
        self.assertEqual(self.note(meeting([1, 1, 0], placed=(True, False)), field((1, 1)))[0]['reading'],
                         'unattributed')
        self.assertEqual(self.note(meeting([1, 1, 0], strips=2, placed=(True, False)), field((1, 1)))[0]['reading'],
                         'same')

    def test_narrow_faults_are_silent_and_a_record_without_registry_gets_no_note(self):
        self.assertEqual(self.note(meeting([1, 1, 0]), np.zeros((0, 7)))[0]['reading'], 'silent')
        self.assertEqual(self.note(meeting([1, 1, 0]), field((1, 1))[:3])[0]['reading'], 'silent')
        edge = meeting([1, 1, 0])
        self.assertEqual(support({}, [], [edge], BOX, A), {})
        self.assertNotIn('stacking_support', edge)

    def test_registry_intervals_preserve_gaps_and_original_extent(self):
        from savi.fcc_rim_registry import _station_spans
        centers = [CENTER + k*AXIS*A for k in range(5)]
        spans = _station_spans([0, 1, 4], centers, AXIS, A)
        self.assertEqual([(v['first_station'], v['last_station']) for v in spans], [(0, 1), (4, 4)])
        np.testing.assert_allclose([np.linalg.norm(np.diff(v['points'], axis=0)) for v in spans], [2*A, A])
        edge = dict(meeting([1,1,0]), state='inferred')
        support(dict(fcc_stacking_registry=field().tolist()), [], [edge], BOX, A)
        self.assertNotIn('estimated_spans', edge['stacking_support'])  # different vector
        support(dict(fcc_stacking_registry=field((1,1)).tolist()), [], [edge], BOX, A)
        self.assertAlmostEqual(edge['stacking_support']['estimated_length'], A)
        self.assertNotIn('resolved_points', edge)

    def test_registry_restores_a_provisional_junction_and_silence_leaves_it(self):
        # the jump rule found fault bonds on one strip only; the registry reads both faults
        for state, label in (('provisional', 'one_strip_only'), ('inferred', 'integrated_only')):
            edge = dict(meeting([1, 1, 0]), state=state, local_support=label)
            counts = support(dict(fcc_stacking_registry=field((1, 1)).tolist()), [], [edge], BOX, A)
            self.assertEqual((edge['state'], edge['local_support'], counts),
                             ('junction', 'stacking_registry', {'same': 1}))
        for rows in (np.zeros((0, 7)), field((1, -1))):               # silent, or another vector: no name
            edge = dict(meeting([1, 1, 0], rays=(1, -1) if len(rows) else (1, 1)),
                        state='provisional', local_support='one_strip_only')
            counts = support(dict(fcc_stacking_registry=np.asarray(rows).reshape(-1, 7).tolist()), [], [edge], BOX, A)
            self.assertEqual((edge['state'], edge['local_support'], counts), ('provisional', 'one_strip_only', {}))

    def test_split_vacancy_frank_edge_and_registry_named_edges(self):
        lp = dict(loop_type='vacancy', orient_full=(PLANES[0]/np.sqrt(3)).tolist())
        edge = dict(kind='frank_edge', loops=[('1', 0)], sides=[dict(plane=PLANES[1].tolist())],
                    line_direction=[1, -1, 0], points=[(CENTER - AXIS*A/2).tolist(), (CENTER + AXIS*A/2).tolist()],
                    position=CENTER.tolist(), length=A, burgers_a6=[1, 1, 0], type='1/6<110>', state='junction')
        named = dict(edge, registry=dict(method='two_terminating_faults'))
        counts = support(dict(fcc_stacking_registry=field((1, 1)).tolist()),
                         [('frank', '1', 0, lp, None, None)], [edge, named], BOX, A)
        self.assertEqual((edge['stacking_support']['reading'], counts), ('same', {'same': 1}))
        self.assertNotIn('stacking_support', named)   # the registry already names this one

